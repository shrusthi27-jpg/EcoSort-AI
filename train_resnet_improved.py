
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader, WeightedRandomSampler

from pathlib import Path
from collections import Counter


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

TRAIN_DIR = BASE_DIR / "dataset" / "split" / "train"
VALID_DIR = BASE_DIR / "dataset" / "split" / "validation"

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

SAVE_PATH = MODEL_DIR / "ecosort_resnet18_improved.pth"


# ==========================================
# 2. TRAINING SETTINGS
# ==========================================

BATCH_SIZE = 8
EPOCHS = 15

LEARNING_RATE_BACKBONE = 0.0001
LEARNING_RATE_CLASSIFIER = 0.0005

PATIENCE = 4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", DEVICE)


# ==========================================
# 3. CHECK DATASET
# ==========================================

if not TRAIN_DIR.exists():
    raise FileNotFoundError(
        f"Training dataset not found: {TRAIN_DIR}"
    )

if not VALID_DIR.exists():
    raise FileNotFoundError(
        f"Validation dataset not found: {VALID_DIR}"
    )


# ==========================================
# 4. IMAGE TRANSFORMATIONS
# ==========================================

train_transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.RandomHorizontalFlip(),

    transforms.RandomRotation(15),

    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.15
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


validation_transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


# ==========================================
# 5. LOAD DATASET
# ==========================================

train_dataset = datasets.ImageFolder(
    TRAIN_DIR,
    transform=train_transform
)

validation_dataset = datasets.ImageFolder(
    VALID_DIR,
    transform=validation_transform
)

classes = train_dataset.classes

print("\nWaste Categories:")

for category in classes:
    print(category)

if train_dataset.classes != validation_dataset.classes:
    raise ValueError(
        "Training and validation categories do not match."
    )

print("\nTraining images:", len(train_dataset))
print("Validation images:", len(validation_dataset))


# ==========================================
# 6. BALANCE TRAINING CLASSES
# ==========================================

class_counts = Counter(train_dataset.targets)

print("\nImages per category:")

for class_index, category in enumerate(classes):
    print(category, ":", class_counts[class_index])

sample_weights = [
    1.0 / class_counts[label]
    for label in train_dataset.targets
]

sampler = WeightedRandomSampler(
    weights=sample_weights,
    num_samples=len(sample_weights),
    replacement=True
)


# ==========================================
# 7. CREATE DATA LOADERS
# ==========================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    sampler=sampler,
    num_workers=0
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ==========================================
# 8. LOAD PRETRAINED RESNET18
# ==========================================

print("\nLoading pretrained ResNet18...")

try:

    model = models.resnet18(
        weights=models.ResNet18_Weights.DEFAULT
    )

except Exception as error:

    raise RuntimeError(
        "Could not load pretrained ResNet18 weights. "
        "Check your internet connection and try again."
    ) from error


# ==========================================
# 9. FINE-TUNE MODEL LAYERS
# ==========================================

# Freeze all original layers first

for parameter in model.parameters():
    parameter.requires_grad = False


# Unfreeze final convolutional block

for parameter in model.layer4.parameters():
    parameter.requires_grad = True


# Replace final classifier

number_of_features = model.fc.in_features

model.fc = nn.Linear(
    number_of_features,
    len(classes)
)

model = model.to(DEVICE)


# ==========================================
# 10. LOSS AND OPTIMIZER
# ==========================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.AdamW([

    {
        "params": model.layer4.parameters(),
        "lr": LEARNING_RATE_BACKBONE
    },

    {
        "params": model.fc.parameters(),
        "lr": LEARNING_RATE_CLASSIFIER
    }

], weight_decay=0.0001)


scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=2
)


# ==========================================
# 11. TRAINING FUNCTION
# ==========================================

def train_one_epoch():

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * images.size(0)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    average_loss = total_loss / total
    accuracy = 100 * correct / total

    return average_loss, accuracy


# ==========================================
# 12. VALIDATION FUNCTION
# ==========================================

def validate_model():

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in validation_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    average_loss = total_loss / total
    accuracy = 100 * correct / total

    return average_loss, accuracy


# ==========================================
# 13. TRAINING LOOP
# ==========================================

best_accuracy = 0.0
epochs_without_improvement = 0

print("\nStarting improved ResNet18 training...\n")

for epoch in range(EPOCHS):

    train_loss, train_accuracy = train_one_epoch()

    validation_loss, validation_accuracy = validate_model()

    scheduler.step(validation_accuracy)

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    print(
        f"Training Loss: {train_loss:.4f}"
    )

    print(
        f"Training Accuracy: {train_accuracy:.2f}%"
    )

    print(
        f"Validation Loss: {validation_loss:.4f}"
    )

    print(
        f"Validation Accuracy: {validation_accuracy:.2f}%"
    )

    # Save the best validation model

    if validation_accuracy > best_accuracy:

        best_accuracy = validation_accuracy

        epochs_without_improvement = 0

        torch.save({

            "model_state_dict": model.state_dict(),

            "classes": classes,

            "best_validation_accuracy": best_accuracy,

            "epoch": epoch + 1

        }, SAVE_PATH)

        print("\nBest model saved successfully!")

    else:

        epochs_without_improvement += 1

    # Early stopping

    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping activated.")

        break


# ==========================================
# 14. TRAINING COMPLETED
# ==========================================

print("\n===================================")

print("IMPROVED RESNET18 TRAINING COMPLETE")

print("===================================")

print(
    f"Best Validation Accuracy: {best_accuracy:.2f}%"
)

print(
    f"Improved Model Saved At: {SAVE_PATH}"
)
