
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import os

# 1. Check device
device = torch.device("cpu")
print("Using device:", device)

# 2. Image transformations
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

# 3. Load datasets
train_data = datasets.ImageFolder(
    "dataset/split/train",
    transform=transform
)

val_data = datasets.ImageFolder(
    "dataset/split/validation",
    transform=transform
)

train_loader = DataLoader(
    train_data,
    batch_size=16,
    shuffle=True
)

val_loader = DataLoader(
    val_data,
    batch_size=16,
    shuffle=False
)

print("Classes:", train_data.classes)
print("Training images:", len(train_data))
print("Validation images:", len(val_data))

# 4. Create CNN model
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


# 5. Initialize model
model = EcoSortCNN(
    num_classes=len(train_data.classes)
).to(device)

# 6. Loss and optimizer
criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.001
)

# 7. Train model
epochs = 5

for epoch in range(epochs):

    model.train()

    running_loss = 0

    for images, labels in train_loader:

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item()

    # Validation
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)

            correct += (predicted == labels).sum().item()

    accuracy = 100 * correct / total

    print(
        f"Epoch [{epoch+1}/{epochs}] "
        f"Loss: {running_loss/len(train_loader):.4f} "
        f"Validation Accuracy: {accuracy:.2f}%"
    )

# 8. Save trained model
os.makedirs("models", exist_ok=True)

torch.save({
    "model_state_dict": model.state_dict(),
    "classes": train_data.classes
}, "models/ecosort_model.pth")

print("Model trained and saved successfully!")
