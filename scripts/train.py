from pathlib import Path
import time

from ultralytics import YOLO


# ==============================
# PROJECT PATHS
# ==============================

ROOT_DIR = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT_DIR / "dataset_safe"
RESULTS_DIR = ROOT_DIR / "results"
CLASS_NAMES = {
    "Adenomyomatosis",
    "Carcinoma",
    "Cholecystitis",
    "Gallstones",
    "Perforation",
    "Polyps",
    "Wall_Thickening",
}


# ==============================
# CHECK DATASET
# ==============================

def has_images(folder: Path) -> bool:
    if not folder.exists():
        return False

    extensions = {".jpg", ".jpeg", ".png"}

    return any(
        file.suffix.lower() in extensions
        for file in folder.rglob("*")
        if file.is_file()
    )


def require_dataset() -> None:
    train_dir = DATASET_DIR / "train"
    val_dir = DATASET_DIR / "val"
    test_dir = DATASET_DIR / "test"

    for split_name, split_dir in [
        ("train", train_dir),
        ("val", val_dir),
        ("test", test_dir),
    ]:

        if not has_images(split_dir):
            raise FileNotFoundError(
                f"No images found in {split_name}: {split_dir}"
            )

        found_classes = {
            folder.name for folder in split_dir.iterdir() if folder.is_dir()
        }
        if found_classes != CLASS_NAMES:
            raise ValueError(
                f"Unexpected classes in {split_name}: "
                f"expected {sorted(CLASS_NAMES)}, found {sorted(found_classes)}"
            )

        print(f"{split_name} dataset found: {split_dir}")


# ==============================
# MAIN
# ==============================

require_dataset()

print("\nLoading YOLO11n classification model...")

model = YOLO("yolo11n-cls.pt")


print("\nStarting training...")

start_time = time.time()

model.train(
    data=str(DATASET_DIR),
    epochs=10,
    imgsz=224,
    batch=16,
    project=str(RESULTS_DIR),
    name="baseline_safe",
    exist_ok=True
)

training_time = time.time() - start_time


# ==============================
# LOAD BEST MODEL
# ==============================

best_model_path = (
    RESULTS_DIR
    / "baseline_safe"
    / "weights"
    / "best.pt"
)

print("\nBest model:")
print(best_model_path)

best_model = YOLO(str(best_model_path))


# ==============================
# VALIDATION
# ==============================

print("\nEvaluating validation set...")

val_metrics = best_model.val(
    data=str(DATASET_DIR),
    split="val"
)

print("\nValidation Results")
print("------------------")
print(f"Validation Top-1 Accuracy: {val_metrics.top1:.4f}")
print(f"Validation Top-5 Accuracy: {val_metrics.top5:.4f}")


# ==============================
# FINAL TEST
# ==============================

print("\nEvaluating test set...")

test_metrics = best_model.val(
    data=str(DATASET_DIR),
    split="test"
)

print("\nTest Results")
print("------------")
print(f"Test Top-1 Accuracy: {test_metrics.top1:.4f}")
print(f"Test Top-5 Accuracy: {test_metrics.top5:.4f}")


# ==============================
# TRAINING TIME
# ==============================

print("\nTraining Time")
print("-------------")
print(f"{training_time / 60:.2f} minutes")