from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO


ROOT_DIR = Path(__file__).resolve().parents[1]
SOURCE_DATASET = ROOT_DIR / "dataset_safe"
EXPERIMENT_DIR = ROOT_DIR / "results" / "class_aware_yolo11n"
EXPERIMENT_DATASET = EXPERIMENT_DIR / "data"
CLASS_NAMES = [
    "Adenomyomatosis",
    "Carcinoma",
    "Cholecystitis",
    "Gallstones",
    "Perforation",
    "Polyps",
    "Wall_Thickening",
]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
BASELINE_TOP1 = 0.4899
BASELINE_TOP5 = 0.9780


def image_files(folder: Path) -> list[Path]:
    return sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def verify_split(split: str) -> dict[str, int]:
    split_dir = SOURCE_DATASET / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Missing source split: {split_dir}")

    found_classes = sorted(path.name for path in split_dir.iterdir() if path.is_dir())
    if found_classes != sorted(CLASS_NAMES):
        raise ValueError(f"Unexpected classes in {split_dir}: {found_classes}")

    counts = {}
    for class_name in CLASS_NAMES:
        count = len(image_files(split_dir / class_name))
        if count == 0:
            raise ValueError(f"No images found in {split_dir / class_name}")
        counts[class_name] = count
    return counts


def copy_unchanged_split(split: str) -> None:
    source_split = SOURCE_DATASET / split
    target_split = EXPERIMENT_DATASET / split
    for class_name in CLASS_NAMES:
        target_class = target_split / class_name
        target_class.mkdir(parents=True, exist_ok=True)
        for source_file in image_files(source_split / class_name):
            shutil.copy2(source_file, target_class / source_file.name)


def build_balanced_dataset(train_counts: dict[str, int]) -> int:
    target_count = max(train_counts.values())
    train_target = EXPERIMENT_DATASET / "train"
    total_files = 0

    for class_name in CLASS_NAMES:
        source_files = image_files(SOURCE_DATASET / "train" / class_name)
        target_class = train_target / class_name
        target_class.mkdir(parents=True, exist_ok=True)

        for source_file in source_files:
            shutil.copy2(source_file, target_class / source_file.name)

        for copy_index in range(len(source_files), target_count):
            source_file = source_files[copy_index % len(source_files)]
            target_name = f"{source_file.stem}__balance_{copy_index:04d}{source_file.suffix.lower()}"
            shutil.copy2(source_file, target_class / target_name)

        total_files += target_count

    print(f"Balanced training count per class: {target_count}")
    print(f"Balanced training image count: {total_files}")
    return target_count


def format_metrics(metrics, class_names: list[str]) -> tuple[list[dict[str, object]], np.ndarray]:
    matrix = np.asarray(metrics.confusion_matrix.matrix, dtype=int)
    if matrix.shape != (len(class_names), len(class_names)):
        raise ValueError(f"Unexpected confusion matrix shape: {matrix.shape}")

    rows = []
    for index, class_name in enumerate(class_names):
        true_positive = int(matrix[index, index])
        predicted_total = int(matrix[index, :].sum())
        actual_total = int(matrix[:, index].sum())
        false_positive = predicted_total - true_positive
        false_negative = actual_total - true_positive
        precision = true_positive / predicted_total if predicted_total else 0.0
        recall = true_positive / actual_total if actual_total else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        errors = matrix[index, :].copy()
        errors[index] = 0
        main_confusion_index = int(errors.argmax()) if errors.any() else index
        rows.append({
            "class_name": class_name,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "main_confusion": class_names[main_confusion_index],
            "tp": true_positive,
            "fp": false_positive,
            "fn": false_negative,
        })
    return rows, matrix


def write_report(
    train_counts: dict[str, int],
    balanced_count: int,
    training_time_minutes: float,
    val_metrics,
    test_metrics,
    val_rows: list[dict[str, object]],
    test_rows: list[dict[str, object]],
    test_matrix: np.ndarray,
) -> None:
    report_path = EXPERIMENT_DIR / "experiment_report.md"
    test_top1 = float(test_metrics.top1)
    test_top5 = float(test_metrics.top5)
    val_top1 = float(val_metrics.top1)
    val_top5 = float(val_metrics.top5)
    delta = test_top1 - BASELINE_TOP1
    outcome = "improved" if delta > 0 else "worsened" if delta < 0 else "matched"
    confusion_path = EXPERIMENT_DIR / "test_evaluation" / "confusion_matrix.png"

    lines = [
        "# Class-Aware YOLO11n Experiment Report",
        "",
        "## Baseline results",
        "",
        "- Model: YOLO11n-cls",
        "- Dataset: `D:\\Gallstone_YOLO11_Project\\dataset_safe`",
        "- Baseline test Top-1: 48.99%",
        "- Baseline test Top-5: 97.80%",
        "- Baseline settings: 10 epochs, imgsz=224, batch=16",
        "",
        "## Method used",
        "",
        "Ultralytics 8.4.98 does not expose a supported class-weighted classification loss or weighted sampler parameter. This experiment used deterministic experiment-local oversampling: every training class was copied to the largest original training-class count. The original dataset was not modified. Validation and test images were copied unchanged only into the experiment data directory and were not used for training or balancing.",
        "",
        "Original training counts:",
        "",
        "| Class | Images | Balanced images |",
        "|---|---:|---:|",
    ]
    lines.extend(f"| {name} | {train_counts[name]} | {balanced_count} |" for name in CLASS_NAMES)
    lines.extend([
        "",
        "## Training settings",
        "",
        "- Model: `yolo11n-cls.pt`",
        "- Task: classification",
        "- Epochs: 20",
        "- Image size: 224",
        "- Batch size: 16",
        "- Training data: `results/class_aware_yolo11n/data/train`",
        "- Validation data: `results/class_aware_yolo11n/data/val`",
        "- Test data: `results/class_aware_yolo11n/data/test`",
        f"- Training time: {training_time_minutes:.2f} minutes",
        "",
        "## Validation results",
        "",
        f"- Top-1: {val_top1 * 100:.2f}%",
        f"- Top-5: {val_top5 * 100:.2f}%",
        "",
        "| Class | Precision | Recall | F1 | Main Confusion |",
        "|---|---:|---:|---:|---|",
    ])
    lines.extend(
        f"| {row['class_name']} | {float(row['precision']) * 100:.2f}% | {float(row['recall']) * 100:.2f}% | {float(row['f1']) * 100:.2f}% | {row['main_confusion']} |"
        for row in val_rows
    )
    lines.extend([
        "",
        "## Test results",
        "",
        f"- Top-1: {test_top1 * 100:.2f}%",
        f"- Top-5: {test_top5 * 100:.2f}%",
        "",
        "| Class | Precision | Recall | F1 | Main Confusion |",
        "|---|---:|---:|---:|---|",
    ])
    lines.extend(
        f"| {row['class_name']} | {float(row['precision']) * 100:.2f}% | {float(row['recall']) * 100:.2f}% | {float(row['f1']) * 100:.2f}% | {row['main_confusion']} |"
        for row in test_rows
    )
    lines.extend([
        "",
        f"Test confusion matrix: `{confusion_path}`",
        "",
        "## Comparison with baseline",
        "",
        f"- Test Top-1 change: {delta * 100:+.2f} percentage points ({BASELINE_TOP1 * 100:.2f}% -> {test_top1 * 100:.2f}%).",
        f"- Test Top-5 change: {(test_top5 - BASELINE_TOP5) * 100:+.2f} percentage points ({BASELINE_TOP5 * 100:.2f}% -> {test_top5 * 100:.2f}%).",
        f"- Overall result: class-aware training {outcome} Top-1 performance relative to the original baseline.",
        "",
        "The experiment does not claim a target accuracy. The result is judged only against the saved baseline and the separate untouched test evaluation.",
        "",
    ])
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report written to: {report_path}")


def main() -> None:
    if EXPERIMENT_DIR.exists():
        raise FileExistsError(f"Experiment directory already exists: {EXPERIMENT_DIR}")

    source_counts = {split: verify_split(split) for split in ("train", "val", "test")}
    EXPERIMENT_DATASET.mkdir(parents=True, exist_ok=False)
    balanced_count = build_balanced_dataset(source_counts["train"])
    copy_unchanged_split("val")
    copy_unchanged_split("test")

    model = YOLO(str(ROOT_DIR / "yolo11n-cls.pt"))
    training_start = time.perf_counter()
    model.train(
        data=str(EXPERIMENT_DATASET),
        epochs=20,
        imgsz=224,
        batch=16,
        project=str(EXPERIMENT_DIR),
        name="train",
        exist_ok=False,
    )
    training_time_minutes = (time.perf_counter() - training_start) / 60

    best_model_path = EXPERIMENT_DIR / "train" / "weights" / "best.pt"
    if not best_model_path.exists():
        raise FileNotFoundError(f"Best checkpoint not found: {best_model_path}")

    best_model = YOLO(str(best_model_path))
    val_metrics = best_model.val(
        data=str(EXPERIMENT_DATASET),
        split="val",
        project=str(EXPERIMENT_DIR),
        name="val_evaluation",
        exist_ok=True,
        plots=True,
    )
    test_metrics = best_model.val(
        data=str(EXPERIMENT_DATASET),
        split="test",
        project=str(EXPERIMENT_DIR),
        name="test_evaluation",
        exist_ok=True,
        plots=True,
    )
    val_rows, _ = format_metrics(val_metrics, CLASS_NAMES)
    test_rows, test_matrix = format_metrics(test_metrics, CLASS_NAMES)
    write_report(
        source_counts["train"],
        balanced_count,
        training_time_minutes,
        val_metrics,
        test_metrics,
        val_rows,
        test_rows,
        test_matrix,
    )
    print(f"Best checkpoint: {best_model_path}")
    print(f"Validation Top-1: {float(val_metrics.top1):.4f}")
    print(f"Validation Top-5: {float(val_metrics.top5):.4f}")
    print(f"Test Top-1: {float(test_metrics.top1):.4f}")
    print(f"Test Top-5: {float(test_metrics.top5):.4f}")
    print(f"Training time (minutes): {training_time_minutes:.2f}")


if __name__ == "__main__":
    main()
