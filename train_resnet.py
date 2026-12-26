
import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# =====================================
# 1. DEVICE
# =====================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)

# =====================================
# 2. DATASET PATHS
# =====================================

train_dir = "dataset/split/train"
val_dir = "dataset/split/validation"

if not os.path.isdir(train_dir):
    raise FileNotFoundError("Training dataset folder not found!")

if not os.path.isdir(val_dir):
    raise FileNotFoundError("Validation dataset folder not found!")

# =====================================
# 3. IMAGE TRANSFORMATIONS
# =====================================

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(
        brightness=0.2,
        contrast=0.2,
        saturation=0.2
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# =====================================
# 4. LOAD DATASET
# =====================================

train_dataset = datasets.ImageFolder(
    train_dir,
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    val_dir,
    transform=val_transform
)

classes = train_dataset.classes

print("Classes:", classes)
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))

if train_dataset.classes != val_dataset.classes:
    raise ValueError("Training and validation classes do not match!")

# =====================================
# 5. DATA LOADERS
# =====================================

train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

# =====================================
# 6. LOAD PRETRAINED RESNET18
# =====================================

print("Loading pretrained ResNet18...")

weights = models.ResNet18_Weights.DEFAULT

model = models.resnet18(weights=weights)

# Freeze pretrained feature layers
for parameter in model.parameters():
    parameter.requires_grad = False

# Replace final classification layer
number_of_features = model.fc.in_features

model.fc = nn.Linear(
    number_of_features,
    len(classes)
)

model = model.to(device)

# =====================================
# 7. LOSS AND OPTIMIZER
# =====================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.fc.parameters(),
    lr=0.001
)

# =====================================
# 8. TRAINING
# =====================================

epochs = 5

best_accuracy = 0.0
best_weights = copy.deepcopy(model.state_dict())

for epoch in range(epochs):

    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_accuracy = 100 * correct / total

    # =================================
    # VALIDATION
    # =================================

    model.eval()

    val_correct = 0
    val_total = 0
    val_loss = 0.0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    val_accuracy = 100 * val_correct / val_total

    print(f"\nEpoch [{epoch + 1}/{epochs}]")
    print(f"Training Loss: {running_loss / len(train_loader):.4f}")
    print(f"Training Accuracy: {train_accuracy:.2f}%")
    print(f"Validation Loss: {val_loss / len(val_loader):.4f}")
    print(f"Validation Accuracy: {val_accuracy:.2f}%")

    if val_accuracy > best_accuracy:

        best_accuracy = val_accuracy

        best_weights = copy.deepcopy(model.state_dict())

# =====================================
# 9. SAVE BEST MODEL
# =====================================

model.load_state_dict(best_weights)

os.makedirs("models", exist_ok=True)

torch.save({
    "model_state_dict": model.state_dict(),
    "classes": classes
}, "models/ecosort_resnet18.pth")

print("\nTraining completed!")
print(f"Best Validation Accuracy: {best_accuracy:.2f}%")
print("Model saved: models/ecosort_resnet18.pth")
