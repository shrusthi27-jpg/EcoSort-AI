  
import torch
import torch.nn as nn

import matplotlib.pyplot as plt
import pandas as pd

from pathlib import Path
from torchvision import models, transforms, datasets
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


# ==========================================
# 1. PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

TEST_DIR = BASE_DIR / "dataset" / "split" / "test"

MODEL_PATH = (
    BASE_DIR / "models" /
    "ecosort_resnet18_improved.pth"
)

REPORT_PATH = BASE_DIR / "improved_model_report.csv"

MATRIX_PATH = BASE_DIR / "improved_confusion_matrix.png"


# ==========================================
# 2. DEVICE
# ==========================================

DEVICE = torch.device("cpu")

print("Evaluation device:", DEVICE)


# ==========================================
# 3. CHECK FILES
# ==========================================

if not TEST_DIR.exists():
    raise FileNotFoundError(
        f"Test dataset not found: {TEST_DIR}"
    )

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Improved model not found: {MODEL_PATH}"
    )


# ==========================================
# 4. IMAGE TRANSFORMATION
# ==========================================

test_transform = transforms.Compose([

    transforms.Resize((224, 224)),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

])


# ==========================================
# 5. LOAD TEST DATASET
# ==========================================

test_dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=test_transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

classes = test_dataset.classes

print("\nTest Categories:")

for category in classes:
    print(category)

print("\nTotal test images:", len(test_dataset))


# ==========================================
# 6. LOAD IMPROVED MODEL
# ==========================================

print("\nLoading improved ResNet18...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

saved_classes = checkpoint["classes"]

if saved_classes != classes:
    raise ValueError(
        "Model classes and test dataset classes do not match."
    )

model = models.resnet18(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    len(classes)
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model = model.to(DEVICE)

model.eval()

print("Improved model loaded successfully!")


# ==========================================
# 7. TEST MODEL
# ==========================================

actual_labels = []
predicted_labels = []

print("\nEvaluating model on test dataset...")

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        actual_labels.extend(
            labels.tolist()
        )

        predicted_labels.extend(
            predictions.cpu().tolist()
        )


# ==========================================
# 8. ACCURACY
# ==========================================

accuracy = accuracy_score(
    actual_labels,
    predicted_labels
) * 100

print("\n===================================")
print("IMPROVED MODEL TEST RESULTS")
print("===================================")

print(f"\nTest Accuracy: {accuracy:.2f}%")

print(
    f"Correct Predictions: "
    f"{sum(a == p for a, p in zip(actual_labels, predicted_labels))}"
)

print(
    f"Total Test Images: {len(actual_labels)}"
)


# ==========================================
# 9. PRECISION, RECALL AND F1 SCORE
# ==========================================

report = classification_report(
    actual_labels,
    predicted_labels,
    labels=list(range(len(classes))),
    target_names=classes,
    output_dict=True,
    zero_division=0
)

print("\nClassification Report:")

print(
    classification_report(
        actual_labels,
        predicted_labels,
        labels=list(range(len(classes))),
        target_names=classes,
        zero_division=0
    )
)


# ==========================================
# 10. SAVE CLASSIFICATION REPORT
# ==========================================

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(REPORT_PATH)

print("\nClassification report saved:")
print(REPORT_PATH)


# ==========================================
# 11. CONFUSION MATRIX
# ==========================================

matrix = confusion_matrix(
    actual_labels,
    predicted_labels,
    labels=list(range(len(classes)))
)

display = ConfusionMatrixDisplay(
    confusion_matrix=matrix,
    display_labels=classes
)

fig, ax = plt.subplots(figsize=(9, 7))

display.plot(
    ax=ax,
    cmap="Greens",
    values_format="d",
    xticks_rotation=45
)

plt.title("EcoSort AI - Improved ResNet18 Confusion Matrix")

plt.tight_layout()

plt.savefig(
    MATRIX_PATH,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nConfusion matrix saved:")
print(MATRIX_PATH)


# ==========================================
# 12. FINAL SUMMARY
# ==========================================

print("\n===================================")
print("EVALUATION COMPLETED")
print("===================================")

print(f"Test Accuracy: {accuracy:.2f}%")

print("Model:", MODEL_PATH.name)

print("Report:", REPORT_PATH.name)

print("Confusion Matrix:", MATRIX_PATH.name)
