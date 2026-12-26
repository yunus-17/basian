import os
import shutil
import random

# ==========================================================
# CHANGE THESE TWO PATHS ONLY
# ==========================================================

SOURCE_DIR = r"D:\gallstone\archive (2)\Gallblader Diseases Dataset"

OUTPUT_DIR = r"D:\Gallstone_YOLO11_Project\dataset_safe"

# ==========================================================

TRAIN_RATIO = 0.70
VALID_RATIO = 0.15
TEST_RATIO = 0.15

random.seed(42)

# Folder names AFTER RENAMING
CLASSES = [
    "Gallstones",
    "Cholecystitis",
    "Perforation",
    "Polyps",
    "Adenomyomatosis",
    "Carcinoma",
    "Wall_Thickening"
]

# ----------------------------------------------------------

for split in ["train", "val", "test"]:
    for cls in CLASSES:
        os.makedirs(os.path.join(OUTPUT_DIR, split, cls), exist_ok=True)

print("\nSplitting Dataset...\n")

for cls in CLASSES:

    outer_folder = os.path.join(SOURCE_DIR, cls)

    if not os.path.exists(outer_folder):
        print(f"Folder not found : {cls}")
        continue

    # Detect nested folder automatically
    subfolders = [
        f for f in os.listdir(outer_folder)
        if os.path.isdir(os.path.join(outer_folder, f))
    ]

    if len(subfolders) == 1:
        image_folder = os.path.join(outer_folder, subfolders[0])
    else:
        image_folder = outer_folder

    images = [
        img for img in os.listdir(image_folder)
        if img.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    total = len(images)

    print(f"{cls} --> {total} images found")

    random.shuffle(images)

    train_end = int(total * TRAIN_RATIO)
    valid_end = train_end + int(total * VALID_RATIO)

    train_imgs = images[:train_end]
    val_imgs = images[train_end:valid_end]
    test_imgs = images[valid_end:]

    # ---------------- Train ----------------

    for img in train_imgs:
        shutil.copy2(
            os.path.join(image_folder, img),
            os.path.join(OUTPUT_DIR, "train", cls, img)
        )

    # ---------------- Validation ----------------

    for img in val_imgs:
        shutil.copy2(
            os.path.join(image_folder, img),
            os.path.join(OUTPUT_DIR, "val", cls, img)
        )

    # ---------------- Test ----------------

    for img in test_imgs:
        shutil.copy2(
            os.path.join(image_folder, img),
            os.path.join(OUTPUT_DIR, "test", cls, img)
        )

    print(f"Completed : {cls}")

print("\n====================================")
print("Dataset Split Successfully!")
print("====================================")