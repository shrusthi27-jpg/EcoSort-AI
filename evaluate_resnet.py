
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# 1. Select device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)

# 2. Test image transformation
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

# 3. Load test dataset
test_dataset = datasets.ImageFolder(
    "dataset/split/test",
    transform=test_transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

classes = test_dataset.classes

print("Test images:", len(test_dataset))
print("Classes:", classes)

# 4. Load trained ResNet18 model
checkpoint = torch.load(
    "models/ecosort_resnet18.pth",
    map_location=device,
    weights_only=True
)

if checkpoint["classes"] != classes:
    raise ValueError("Dataset classes do not match model classes!")

model = models.resnet18(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    len(classes)
)

model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()

# 5. Evaluate model
correct = 0
total = 0

# Rows = actual classes, columns = predicted classes
confusion = [
    [0 for _ in classes]
    for _ in classes
]

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        for actual, prediction in zip(labels, predicted):
            confusion[actual.item()][prediction.item()] += 1

# 6. Calculate accuracy
accuracy = 100 * correct / total

print("\n========== TEST RESULTS ==========")
print(f"Correct predictions: {correct}")
print(f"Total test images: {total}")
print(f"Test Accuracy: {accuracy:.2f}%")

# 7. Display confusion matrix
print("\n========== CONFUSION MATRIX ==========")

print("Actual / Predicted")

print("       " + " ".join(
    f"{name[:5]:>7}" for name in classes
))

for name, row in zip(classes, confusion):
    print(f"{name[:7]:7}", end=" ")

    for value in row:
        print(f"{value:7}", end="")

    print()

# 8. Display class-wise accuracy
print("\n========== CLASS-WISE ACCURACY ==========")

for i, name in enumerate(classes):

    class_total = sum(confusion[i])
    class_correct = confusion[i][i]

    if class_total > 0:
        class_accuracy = 100 * class_correct / class_total
    else:
        class_accuracy = 0

    print(
        f"{name.title()}: "
        f"{class_accuracy:.2f}% "
        f"({class_correct}/{class_total})"
    )

print("\nEvaluation completed successfully!")
