
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import train_test_split
from collections import Counter

# 1. Dataset location
dataset_path = "dataset/dataset-resized"

# 2. Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 3. Load dataset
dataset = datasets.ImageFolder(
    root=dataset_path,
    transform=transform
)

print("Waste categories:", dataset.classes)
print("Total images:", len(dataset))

# 4. Get image labels
indices = list(range(len(dataset)))
labels = dataset.targets

# 5. Split: 70% training, 15% validation, 15% testing
train_indices, temp_indices = train_test_split(
    indices,
    test_size=0.30,
    random_state=42,
    stratify=labels
)

temp_labels = [labels[i] for i in temp_indices]

val_indices, test_indices = train_test_split(
    temp_indices,
    test_size=0.50,
    random_state=42,
    stratify=temp_labels
)

# 6. Create subsets
train_data = Subset(dataset, train_indices)
val_data = Subset(dataset, val_indices)
test_data = Subset(dataset, test_indices)

# 7. Create data loaders
train_loader = DataLoader(
    train_data, batch_size=32, shuffle=True, num_workers=0
)

val_loader = DataLoader(
    val_data, batch_size=32, shuffle=False, num_workers=0
)

test_loader = DataLoader(
    test_data, batch_size=32, shuffle=False, num_workers=0
)

# 8. Display split information
print("\nDATASET SPLITTING RESULTS")
print("-------------------------")
print("Training images:", len(train_data))
print("Validation images:", len(val_data))
print("Testing images:", len(test_data))

# 9. Check one training batch
images, labels_batch = next(iter(train_loader))

print("\nIMAGE PREPROCESSING RESULTS")
print("Image batch shape:", images.shape)
print("Label batch shape:", labels_batch.shape)

print("\nDataset preprocessing completed successfully!")
