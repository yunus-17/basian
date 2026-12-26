from __future__ import annotations

import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from ultralytics import YOLO


ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT_DIR / "dataset_safe"
OUTPUT_DIR = ROOT_DIR / "results" / "baseline_test_evaluation"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
CLASS_NAMES = [
    "Adenomyomatosis",
    "Carcinoma",
    "Cholecystitis",
    "Gallstones",
    "Perforation",
    "Polyps",
    "Wall_Thickening",
]

EXPERIMENTS = {
    "YOLO11n": ROOT_DIR / "results" / "phase1_yolo_comparison" / "yolo11n_safe_10epochs",
    "YOLO11s": ROOT_DIR / "results" / "phase1_yolo_comparison" / "yolo11s_10epochs",
    "YOLO11m": ROOT_DIR / "results" / "phase1_yolo_comparison" / "yolo11m_10epochs",
}


def count_test_images() -> int:
    return sum(
        1
        for path in (DATASET_DIR / "test").rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def training_time_minutes(experiment_dir: Path) -> float:
    results_path = experiment_dir / "results.csv"
    with results_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    return float(rows[-1]["time"]) / 60.0


def save_confusion_matrix(matrix: np.ndarray, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(10, 8))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=np.arange(len(CLASS_NAMES)),
        yticks=np.arange(len(CLASS_NAMES)),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        ylabel="True class",
        xlabel="Predicted class",
        title="Test confusion matrix",
    )
    axis.tick_params(axis="x", rotation=45)
    threshold = matrix.max() / 2.0 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(
                column,
                row,
                int(matrix[row, column]),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
            )
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)


def evaluate_model(model_name: str, experiment_dir: Path, test_images: int) -> dict[str, object]:
    checkpoint = experiment_dir / "weights" / "best.pt"
    args_path = experiment_dir / "args.yaml"
    with args_path.open(encoding="utf-8") as file:
        training_args = yaml.safe_load(file)

    model_output_dir = OUTPUT_DIR / model_name
    model_output_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(checkpoint))
    start_time = time.perf_counter()
    metrics = model.val(
        data=str(DATASET_DIR),
        split="test",
        project=str(OUTPUT_DIR),
        name=model_name,
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    evaluation_time = time.perf_counter() - start_time

    matrix = np.asarray(metrics.confusion_matrix.matrix, dtype=int)
    if matrix.shape != (len(CLASS_NAMES), len(CLASS_NAMES)):
        raise ValueError(f"Unexpected confusion matrix shape for {model_name}: {matrix.shape}")

    save_confusion_matrix(matrix, model_output_dir / "confusion_matrix.png")

    per_class_path = model_output_dir / "per_class_metrics.csv"
    with per_class_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["class", "true_images", "predicted_images", "precision", "recall", "f1"])
        for index, class_name in enumerate(CLASS_NAMES):
            true_images = int(matrix[:, index].sum())
            predicted_images = int(matrix[index, :].sum())
            true_positive = int(matrix[index, index])
            precision = true_positive / predicted_images if predicted_images else 0.0
            recall = true_positive / true_images if true_images else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            writer.writerow([class_name, true_images, predicted_images, precision, recall, f1])

    summary = {
        "model": model_name,
        "checkpoint": str(checkpoint),
        "test_images": test_images,
        "top1_accuracy": float(metrics.top1),
        "top5_accuracy": float(metrics.top5),
        "training_time": training_time_minutes(experiment_dir),
        "test_evaluation_time": evaluation_time,
        "epochs": training_args.get("epochs"),
        "imgsz": training_args.get("imgsz"),
        "batch": training_args.get("batch"),
        "optimizer": training_args.get("optimizer"),
        "lr0": training_args.get("lr0"),
        "momentum": training_args.get("momentum"),
        "weight_decay": training_args.get("weight_decay"),
        "dataset": training_args.get("data"),
    }
    with (model_output_dir / "test_summary.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(summary, file, sort_keys=False)
    return summary


def main() -> None:
    test_images = count_test_images()
    if test_images == 0:
        raise FileNotFoundError(f"No test images found in {DATASET_DIR / 'test'}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summaries = [
        evaluate_model(model_name, experiment_dir, test_images)
        for model_name, experiment_dir in EXPERIMENTS.items()
    ]

    comparison_path = ROOT_DIR / "results" / "baseline_test_comparison.csv"
    fields = [
        "model",
        "checkpoint",
        "test_images",
        "top1_accuracy",
        "top5_accuracy",
        "training_time",
        "test_evaluation_time",
    ]
    with comparison_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: summary[field] for field in fields} for summary in summaries)

    print("\nBASELINE TEST EVALUATION")
    print("========================")
    for summary in summaries:
        print(f"\n{summary['model']}:")
        print(f"Top-1: {summary['top1_accuracy']:.6f}")
        print(f"Top-5: {summary['top5_accuracy']:.6f}")
    print(f"\nComparison: {comparison_path}")


if __name__ == "__main__":
    main()