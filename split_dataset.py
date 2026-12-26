
import os
import random
import shutil
from pathlib import Path

# Dataset location
SOURCE_DIR = Path("dataset/dataset-resized")
OUTPUT_DIR = Path("dataset/split")

# Dataset categories
categories = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

random.seed(42)

# Split percentages
train_ratio = 0.70
val_ratio = 0.15

for category in categories:

    source_folder = SOURCE_DIR / category

    images = [
        file for file in source_folder.iterdir()
        if file.is_file() and file.suffix.lower()
        in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
    ]

    random.shuffle(images)

    total = len(images)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    train_images = images[:train_end]
    val_images = images[train_end:val_end]
    test_images = images[val_end:]

    splits = {
        "train": train_images,
        "validation": val_images,
        "test": test_images
    }

    for split_name, files in splits.items():

        destination = OUTPUT_DIR / split_name / category
        destination.mkdir(parents=True, exist_ok=True)

        for file in files:
            shutil.copy2(
                file,
                destination / file.name
            )

    print(f"{category}:")
    print("Training:", len(train_images))
    print("Validation:", len(val_images))
    print("Testing:", len(test_images))
    print("----------------------")

print("Dataset splitting completed successfully!")
