
import os

# Dataset location
dataset_path = "dataset/dataset-resized"

# Waste categories
categories = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

print("=" * 45)
print("       ECOSORT AI - DATASET ANALYSIS")
print("=" * 45)

total_images = 0

for category in categories:

    folder_path = os.path.join(dataset_path, category)

    if os.path.exists(folder_path):

        images = [
            file for file in os.listdir(folder_path)
            if file.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        count = len(images)
        total_images += count

        print(f"{category.capitalize():15} : {count} images")

    else:
        print(f"{category.capitalize():15} : Folder not found!")

print("-" * 45)
print("Total images:", total_images)
print("-" * 45)

if total_images > 0:
    print("Dataset is ready for further analysis!")
else:
    print("Please check your dataset folder location.")
