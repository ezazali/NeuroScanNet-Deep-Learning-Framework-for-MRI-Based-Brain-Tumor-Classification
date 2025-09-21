import os
import warnings
 
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split, Subset
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from PIL import Image

# -------- device --------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True

# -------- (helper blocks and NovelMultiscaleCNN kept identical to yours) --------
class ConvBNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride,
                              padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class ConvBNLeaky(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, alpha=0.1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride,
                              padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.leaky = nn.LeakyReLU(alpha, inplace=True)

    def forward(self, x):
        return self.leaky(self.bn(self.conv(x)))

class FireModule(nn.Module):
    def __init__(self, in_channels, squeeze_filters=16, expand1x1=64, expand3x3=64):
        super().__init__()
        self.squeeze = nn.Sequential(
            nn.Conv2d(in_channels, squeeze_filters, 1, bias=False),
            nn.BatchNorm2d(squeeze_filters),
            nn.ReLU(inplace=True)
        )

        self.expand1x1 = nn.Sequential(
            nn.Conv2d(squeeze_filters, expand1x1, 1, bias=False),
            nn.BatchNorm2d(expand1x1),
            nn.ReLU(inplace=True)
        )

        self.expand3x3 = nn.Sequential(
            nn.Conv2d(squeeze_filters, expand3x3, 3, padding=1, bias=False),
            nn.BatchNorm2d(expand3x3),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        squeeze = self.squeeze(x)
        e1 = self.expand1x1(squeeze)
        e3 = self.expand3x3(squeeze)
        return torch.cat([e1, e3], dim=1)

class DenseBlock(nn.Module):
    def __init__(self, in_channels, num_layers=3, growth_rate=16):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            layer_in_channels = in_channels + i * growth_rate
            self.layers.append(nn.Sequential(
                nn.BatchNorm2d(layer_in_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(layer_in_channels, growth_rate, 3, padding=1, bias=False)
            ))

    def forward(self, x):
        concat_feat = x
        for layer in self.layers:
            new_feat = layer(concat_feat)
            concat_feat = torch.cat([concat_feat, new_feat], dim=1)
        return concat_feat

class NovelMultiscaleCNN(nn.Module):
    def __init__(self, input_shape=(3, 224, 224), num_classes=4, dropout_rate=0.5):
        super().__init__()

        # First conv
        self.first_conv = nn.Sequential(
            nn.Conv2d(3, 32, 5, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )

        # Next conv + MaxPool
        self.second_conv = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2)
        )

        # Feature map generation
        self.feature_conv = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.1, inplace=True)
        )

        # Multi-scale parallel ways
        self.way1_dense = DenseBlock(128, num_layers=3, growth_rate=16)
        self.way1_conv = ConvBNReLU(128 + 3 * 16, 32)
        self.way1_dropout = nn.Dropout(dropout_rate)

        self.way2_bottleneck = ConvBNReLU(128, 64, 1, 0)
        self.way2_mid1 = ConvBNReLU(64, 128)
        self.way2_mid2 = ConvBNReLU(128, 256, 1, 0)

        self.way3_fire = FireModule(128, squeeze_filters=32, expand1x1=64, expand3x3=64)

        self.way4_conv = ConvBNReLU(128, 64)
        self.way4_depthwise = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1, groups=64, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.way4_pointwise = ConvBNReLU(64, 64, 1, 0)

        # Final conv after concatenation (32 + 256 + 128 + 64 = 480)
        self.final_conv = ConvBNReLU(480, 32, 7, 3)

        # Classification head
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.first_conv(x)
        x = self.second_conv(x)
        feature_map = self.feature_conv(x)

        way1 = self.way1_dense(feature_map)
        way1 = self.way1_conv(way1)
        way1 = self.way1_dropout(way1)

        way2 = self.way2_bottleneck(feature_map)
        way2 = self.way2_mid1(way2)
        way2 = self.way2_mid2(way2)

        way3 = self.way3_fire(feature_map)

        way4 = self.way4_conv(feature_map)
        way4 = self.way4_depthwise(way4)
        way4 = self.way4_pointwise(way4)

        concat = torch.cat([way1, way2, way3, way4], dim=1)
        concat = self.final_conv(concat)
        out = self.gap(concat)
        out = self.classifier(out)
        return out

# -------- data loaders (fixed) --------
def create_data_loaders(data_path, batch_size=8, image_size=224, val_fraction=0.15, random_seed=42):
    """
    Expected structure:
        data_path/
            Training/   (class folders)
            Testing/    (class folders)
    This function:
    - Builds stratified train/val split from Training/
    - Applies train_transform to train, test_transform to val and test
    """
    train_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    test_transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_root = os.path.join(data_path, 'Training')
    test_root = os.path.join(data_path, 'Testing')

    # load a 'full' ImageFolder to get file ordering and targets (no transform)
    full_dataset = ImageFolder(train_root, transform=None)
    if len(full_dataset) == 0:
        raise RuntimeError("No images found in Training folder. Check path and folder structure.")

    # gather labels for stratified split
    labels = np.array([s[1] for s in full_dataset.samples])

    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=random_seed)
    train_idx, val_idx = next(sss.split(np.zeros(len(labels)), labels))

    # create two ImageFolder instances with different transforms but same samples ordering
    train_dataset = ImageFolder(train_root, transform=train_transform)
    val_dataset = ImageFolder(train_root, transform=test_transform)

    # wrap as subsets so transforms apply correctly
    train_subset = Subset(train_dataset, train_idx.tolist())
    val_subset = Subset(val_dataset, val_idx.tolist())

    # build test dataset
    test_dataset = ImageFolder(test_root, transform=test_transform)
    if len(test_dataset) == 0:
        print("Warning: Testing folder is empty or not found. Evaluation will fail if test set is missing.")

    # Sanity: ensure class ordering matches across datasets
    if hasattr(train_dataset, 'classes') and hasattr(test_dataset, 'classes'):
        if train_dataset.classes != test_dataset.classes:
            print("Warning: class name ordering differs between Training and Testing folders.")
        else:
            print(f"Classes: {train_dataset.classes}")
 

    # choose class names from train_dataset (they are sorted alphabetically by ImageFolder)
    class_names = train_dataset.classes
    return train_loader, val_loader, test_loader, class_names

# -------- Early stopping (unchanged but robust save) --------
class EarlyStopping:
    def __init__(self, patience=7, min_delta=0, restore_best_weights=True, best_model_path='best_brain_tumor_model.pth'):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss = None
        self.counter = 0
        self.best_weights = None
        self.best_model_path = best_model_path

    def __call__(self, val_loss, model):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.save_checkpoint(model)
        elif val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            self.save_checkpoint(model)
        else:
            self.counter += 1

        if self.counter >= self.patience:
            if self.restore_best_weights and self.best_weights is not None:
                model.load_state_dict(self.best_weights)
            return True
        return False

    def save_checkpoint(self, model):
        self.best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        try:
            torch.save(self.best_weights, self.best_model_path)
        except Exception as e:
            print(f"Warning: could not save best model to disk: {e}")

# -------- training loop (unchanged) --------
def train_model(model, train_loader, val_loader, num_epochs=100, lr=1e-3):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.5)
    early_stopping = EarlyStopping(patience=10, min_delta=0.001)

    train_losses, val_losses, train_accuracies, val_accuracies = [], [], [], []

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            total_train += labels.size(0)
            correct_train += (preds == labels).sum().item()
        train_loss = running_loss / max(1, len(train_loader))
        train_acc = 100.0 * correct_train / max(1, total_train)

        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                total_val += labels.size(0)
                correct_val += (preds == labels).sum().item()
        val_loss = val_loss / max(1, len(val_loader))
        val_acc = 100.0 * correct_val / max(1, total_val)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)

        print(f"Epoch [{epoch+1}/{num_epochs}]  Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.2f}%  "
              f"Val Loss: {val_loss:.4f}  Val Acc: {val_acc:.2f}%")
        scheduler.step(val_loss)

        if early_stopping(val_loss, model):
            print(f"Early stopping triggered at epoch {epoch+1}. Best val loss: {early_stopping.best_loss:.4f}")
            break

    if early_stopping.best_weights is not None:
        try:
            torch.save(early_stopping.best_weights, 'best_brain_tumor_model.pth')
        except Exception as e:
            print(f"Warning: couldn't save best weights to file: {e}")

    return train_losses, val_losses, train_accuracies, val_accuracies

# -------- evaluation (unchanged) --------
def evaluate_model(model, test_loader, class_names):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)

    print("\n=== Evaluation Metrics ===")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print("\n=== Classification Report ===")
    print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0))

    return all_labels, all_preds, accuracy, precision, recall, f1

# -------- plotting utilities (unchanged) --------
def plot_confusion_matrix(y_true, y_pred, class_names):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.show()

def plot_training_history(train_losses, val_losses, train_accuracies, val_accuracies):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    ax1.plot(train_losses, label='Training Loss')
    ax1.plot(val_losses, label='Validation Loss')
    ax1.set_title('Model Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)
    ax2.plot(train_accuracies, label='Training Accuracy')
    ax2.plot(val_accuracies, label='Validation Accuracy')
    ax2.set_title('Model Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True)
    plt.tight_layout()
    plt.show()

# -------- load-best helper (robust) --------
def load_best_weights_if_available(model, path='best_brain_tumor_model.pth'):
    if not os.path.exists(path):
        print(f"No best-weights file found at '{path}'. Evaluating with current model state.")
        return False
    try:
        state = torch.load(path, map_location=device)
        # If it's already a state_dict mapping param->tensor
        if isinstance(state, dict) and all(isinstance(v, torch.Tensor) for v in state.values()):
            try:
                model.load_state_dict(state)
                print(f"Loaded best weights from '{path}' (direct state_dict).")
                return True
            except Exception:
                # try popular wrappers:
                for key in ('state_dict', 'model_state_dict', 'best_weights'):
                    if key in state:
                        try:
                            model.load_state_dict(state[key])
                            print(f"Loaded best weights from '{path}' (found under key '{key}').")
                            return True
                        except Exception:
                            continue
                # try cleaning 'module.' prefix
                try:
                    cleaned = {k.replace('module.', ''): v for k, v in state.items()}
                    model.load_state_dict(cleaned)
                    print(f"Loaded best weights from '{path}' after cleaning module prefixes.")
                    return True
                except Exception as e:
                    print(f"Could not load weights from '{path}': {e}")
                    return False
        else:
            print(f"Unrecognized file format in '{path}'. Skipping load.")
            return False
    except Exception as e:
        print(f"Failed to load '{path}': {e}")
        return False

# -------- main pipeline (same logic but uses fixed create_data_loaders) --------
def main(data_path):
    print("Loading and preprocessing data...")
    train_loader, val_loader, test_loader, class_names = create_data_loaders(data_path, batch_size=8, image_size=224)
    print(f"Classes: {class_names}")
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Test samples: {len(test_loader.dataset)}")

    model = NovelMultiscaleCNN(input_shape=(3, 224, 224), num_classes=len(class_names))
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model created with {total_params} parameters")

    print("\nStarting training...")
    train_losses, val_losses, train_accuracies, val_accuracies = train_model(model, train_loader, val_loader, num_epochs=100)

    try:
        torch.save(model.state_dict(), 'brain_tumor_classifier_final.pth')
        print("Final model saved as 'brain_tumor_classifier_final.pth'")
    except Exception as e:
        print(f"Warning: could not save final model: {e}")

    loaded = load_best_weights_if_available(model, path='best_brain_tumor_model.pth')
    if not loaded:
        print("Proceeding to evaluation with the current model state (no best-weights loaded).")
    else:
        print("Best-weights loaded successfully; evaluating the best model.")

    print("\nEvaluating model on test set...")
    y_true, y_pred, accuracy, precision, recall, f1 = evaluate_model(model, test_loader, class_names)

    print("\nGenerating visualizations...")
    plot_training_history(train_losses, val_losses, train_accuracies, val_accuracies)
    plot_confusion_matrix(y_true, y_pred, class_names)

    return model, (accuracy, precision, recall, f1)

if __name__ == "__main__":
    data_path = r"c:\Users\aipmu\OneDrive\Desktop\Brain Tumor Classification"

    if not os.path.isdir(data_path):
        raise RuntimeError(f"Dataset path not found: {data_path}")

    model, metrics = main(data_path)
    print(f"\nFinal Results:")
    print(f"Accuracy: {metrics[0]:.4f}")
    print(f"Precision: {metrics[1]:.4f}")
    print(f"Recall: {metrics[2]:.4f}")
    print(f"F1-Score: {metrics[3]:.4f}")

