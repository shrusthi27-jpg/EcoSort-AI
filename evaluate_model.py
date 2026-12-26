
import torch
import torch.nn as nn

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from sklearn.metrics import classification_report, confusion_matrix

# 1. Device
device = torch.device("cpu")

# 2. Image transformation
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

# 3. Load test dataset
test_data = datasets.ImageFolder(
    "dataset/split/test",
    transform=transform
)

test_loader = DataLoader(
    test_data,
    batch_size=16,
    shuffle=False
)

# 4. Define the same CNN architecture
class EcoSortCNN(nn.Module):

    def __init__(self, num_classes):
        super(EcoSortCNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# 5. Load trained model
checkpoint = torch.load(
    "models/ecosort_model.pth",
    map_location=device,
    weights_only=True
)

classes = checkpoint["classes"]

model = EcoSortCNN(len(classes)).to(device)

model.load_state_dict(checkpoint["model_state_dict"])

model.eval()

# 6. Make predictions
all_predictions = []
all_labels = []

correct = 0
total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        all_predictions.extend(predicted.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

# 7. Calculate accuracy
accuracy = 100 * correct / total

print("\nECOSORT AI TEST RESULTS")
print("------------------------------")
print("Total test images:", total)
print("Correct predictions:", correct)
print("Incorrect predictions:", total - correct)
print(f"Test Accuracy: {accuracy:.2f}%")

# 8. Classification report
print("\nCLASSIFICATION REPORT")

print(classification_report(
    all_labels,
    all_predictions,
    labels=list(range(len(classes))),
    target_names=classes,
    zero_division=0
))

# 9. Confusion matrix
print("\nCONFUSION MATRIX")

print(confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(len(classes)))
))

print("\nModel evaluation completed!")
