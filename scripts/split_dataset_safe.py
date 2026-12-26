import hashlib
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

# -------------------------------------------------------------------
# Safe split script for the existing gallstone dataset layout
# -------------------------------------------------------------------
# The legacy input dataset has this structure:
#   dataset/train/ClassName/...
#   dataset/valid/ClassName/...
#   dataset/test/ClassName/...
#
# This script rebuilds a safer dataset at dataset_safe/ using these rules:
#   1) remove exact duplicates globally
#   2) keep all images from the same patient/source group together
#   3) randomize patient groups before assignment
#   4) do not overwrite the original dataset
# -------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Intentional: this script reads the legacy split to rebuild dataset_safe.
SOURCE_DIR = PROJECT_ROOT / "dataset"
OUTPUT_DIR = PROJECT_ROOT / "dataset_safe"

CLASSES = [
    "Adenomyomatosis",
    "Carcinoma",
    "Cholecystitis",
    "Gallstones",
    "Perforation",
    "Polyps",
    "Wall_Thickening",
]

TRAIN_RATIO = 0.70
VALID_RATIO = 0.15
TEST_RATIO = 0.15

random.seed(42)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def patient_group_name(filename: str) -> str:
    """Extract the patient/source group from names like a1 (1).jpg or g32 (105).jpg."""
    stem = Path(filename).stem
    match = re.match(r"^([A-Za-z]+\d+)", stem)
    if match:
        return match.group(1).lower()
    return stem.lower()


def gather_images_for_class(cls: str) -> list[Path]:
    images: list[Path] = []
    for split in ["train", "valid", "test"]:
        class_dir = SOURCE_DIR / split / cls
        if not class_dir.exists():
            continue
        for p in class_dir.iterdir():
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                images.append(p)
    return images


def remove_exact_duplicates(images: list[Path]) -> list[Path]:
    seen: dict[str, Path] = {}
    kept: list[Path] = []
    for img in sorted(images, key=lambda x: x.name.lower()):
        sha = file_sha256(img)
        if sha in seen:
            print(f"Exact duplicate removed: {img} (same as {seen[sha]})")
            continue
        seen[sha] = img
        kept.append(img)
    return kept


def split_groups_by_patient(images: list[Path]) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = defaultdict(list)
    for img in images:
        key = patient_group_name(img.name)
        groups[key].append(img)
    return groups


def assign_patient_groups(group_names: list[str]) -> dict[str, list[str]]:
    total_groups = len(group_names)
    train_end = int(total_groups * TRAIN_RATIO)
    valid_end = train_end + int(total_groups * VALID_RATIO)

    assignment = {"train": [], "val": [], "test": []}
    for idx, group_name in enumerate(group_names):
        if idx < train_end:
            assignment["train"].append(group_name)
        elif idx < valid_end:
            assignment["val"].append(group_name)
        else:
            assignment["test"].append(group_name)

    return assignment


def copy_group_images(class_name: str, split: str, image_paths: list[Path]) -> None:
    target_dir = OUTPUT_DIR / split / class_name
    target_dir.mkdir(parents=True, exist_ok=True)
    for img in image_paths:
        shutil.copy2(img, target_dir / img.name)


if __name__ == "__main__":
    if OUTPUT_DIR.exists():
        print(f"Removing previous output folder: {OUTPUT_DIR}")
        shutil.rmtree(OUTPUT_DIR)

    for split in ["train", "val", "test"]:
        for cls in CLASSES:
            (OUTPUT_DIR / split / cls).mkdir(parents=True, exist_ok=True)

    print("\nStarting safe dataset rebuild...\n")

    for cls in CLASSES:
        all_images = gather_images_for_class(cls)
        if not all_images:
            print(f"No images found for class: {cls}")
            continue

        unique_images = remove_exact_duplicates(all_images)
        patient_groups = split_groups_by_patient(unique_images)
        group_names = sorted(patient_groups.keys())
        random.shuffle(group_names)
        assignment = assign_patient_groups(group_names)

        print(f"Class: {cls}")
        print(f"  Unique images kept: {len(unique_images)}")
        print(f"  Patient groups: {len(group_names)}")
        print(f"  Train groups: {len(assignment['train'])}")
        print(f"  Val groups: {len(assignment['val'])}")
        print(f"  Test groups: {len(assignment['test'])}")

        for split_name in ["train", "val", "test"]:
            chosen_images: list[Path] = []
            for group_name in assignment[split_name]:
                chosen_images.extend(patient_groups[group_name])
            copy_group_images(cls, split_name, chosen_images)

        print(f"  Finished class: {cls}\n")

    print("\n====================================")
    print("Safe dataset rebuild completed")
    print(f"Output folder: {OUTPUT_DIR}")
    print("====================================")
