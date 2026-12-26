from __future__ import annotations

import csv
import logging
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT_DIR / "dataset_safe"
EXPERIMENT_DIR = ROOT_DIR / "results" / "research_speckle_reduction_yolo11n_10epochs"
CHECKPOINT = EXPERIMENT_DIR / "weights" / "best.pt"
OUTPUT_DIR = EXPERIMENT_DIR / "test_evaluation"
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
BASELINE_TOP1 = 0.489937
BASELINE_TOP5 = 0.977987


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("evaluate_speckle_reduction_test")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    formatter = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    handler = logging.StreamHandler(sys.__stdout__)
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger


def count_test_images() -> int:
    return sum(
        1
        for path in (DATASET_DIR / "test").rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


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
        title="Speckle Reduction Model Test Confusion Matrix",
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


def main() -> None:
    logger = setup_logger()

    if not CHECKPOINT.is_file():
        logger.error(f"Checkpoint not found at {CHECKPOINT}.")
        sys.exit(1)

    test_images = count_test_images()
    if test_images != 1590:
        logger.warning(f"Expected 1,590 test images, found {test_images} in {DATASET_DIR / 'test'}")

    logger.info("==================================================")
    logger.info("FINAL UNTOUCHED TEST EVALUATION: SPECKLE REDUCTION")
    logger.info("==================================================")
    logger.info(f"Model Checkpoint: {CHECKPOINT}")
    logger.info(f"Test Dataset Path: {DATASET_DIR / 'test'}")
    logger.info(f"Total Test Images: {test_images}")
    logger.info(f"Official Baseline Top-1: {BASELINE_TOP1:.6f} ({BASELINE_TOP1 * 100:.2f}%)")
    logger.info(f"Official Baseline Top-5: {BASELINE_TOP5:.6f} ({BASELINE_TOP5 * 100:.2f}%)")
    logger.info("==================================================")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(CHECKPOINT))
    start_time = time.perf_counter()
    metrics = model.val(
        data=str(DATASET_DIR),
        split="test",
        project=str(OUTPUT_DIR.parent),
        name=OUTPUT_DIR.name,
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    evaluation_time = time.perf_counter() - start_time

    top1 = float(metrics.top1)
    top5 = float(metrics.top5)
    improved_baseline = top1 > BASELINE_TOP1

    matrix = np.asarray(metrics.confusion_matrix.matrix, dtype=int)
    if matrix.shape == (len(CLASS_NAMES), len(CLASS_NAMES)):
        save_confusion_matrix(matrix, OUTPUT_DIR / "confusion_matrix.png")
        np.savetxt(OUTPUT_DIR / "confusion_matrix.csv", matrix, fmt="%d", delimiter=",")

    per_class_metrics = []
    per_class_path = OUTPUT_DIR / "per_class_metrics.csv"
    with per_class_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["class", "true_images", "predicted_images", "precision", "recall", "f1"])
        for index, class_name in enumerate(CLASS_NAMES):
            true_images = int(matrix[:, index].sum()) if matrix.shape == (len(CLASS_NAMES), len(CLASS_NAMES)) else 0
            predicted_images = int(matrix[index, :].sum()) if matrix.shape == (len(CLASS_NAMES), len(CLASS_NAMES)) else 0
            true_positive = int(matrix[index, index]) if matrix.shape == (len(CLASS_NAMES), len(CLASS_NAMES)) else 0
            precision = true_positive / predicted_images if predicted_images else 0.0
            recall = true_positive / true_images if true_images else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            row = [class_name, true_images, predicted_images, precision, recall, f1]
            writer.writerow(row)
            per_class_metrics.append(dict(zip(["class", "true_images", "predicted_images", "precision", "recall", "f1"], row)))

    summary = {
        "model": "YOLO11n (Paper-Inspired Speckle Reduction)",
        "checkpoint": str(CHECKPOINT),
        "test_images": test_images,
        "test_top1_accuracy": top1,
        "test_top5_accuracy": top5,
        "baseline_top1_accuracy": BASELINE_TOP1,
        "baseline_top5_accuracy": BASELINE_TOP5,
        "improved_baseline": improved_baseline,
        "test_evaluation_time_sec": evaluation_time,
        "per_class_metrics": per_class_metrics,
    }

    with (OUTPUT_DIR / "test_summary.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(summary, file, sort_keys=False)

    logger.info("\n==================================================")
    logger.info("FINAL UNTOUCHED TEST RESULTS: SPECKLE REDUCTION")
    logger.info("==================================================")
    logger.info(f"Test Top-1 Accuracy: {top1:.6f} ({top1 * 100:.2f}%)")
    logger.info(f"Test Top-5 Accuracy: {top5:.6f} ({top5 * 100:.2f}%)")
    logger.info(f"Official Baseline Top-1: {BASELINE_TOP1:.6f} ({BASELINE_TOP1 * 100:.2f}%)")
    logger.info(f"Comparison Result: {'IMPROVED BASELINE' if improved_baseline else 'DID NOT IMPROVE BASELINE'}")
    logger.info("--------------------------------------------------")
    logger.info(f"{'Class':<20} | {'True':<6} | {'Pred':<6} | {'Prec':<7} | {'Rec':<7} | {'F1':<7}")
    logger.info("--------------------------------------------------")
    for item in per_class_metrics:
        logger.info(
            f"{item['class']:<20} | {item['true_images']:<6} | {item['predicted_images']:<6} | "
            f"{item['precision']:<7.4f} | {item['recall']:<7.4f} | {item['f1']:<7.4f}"
        )
    logger.info("==================================================")
    logger.info(f"Confusion Matrix PNG saved to: {OUTPUT_DIR / 'confusion_matrix.png'}")
    logger.info(f"Per-Class Metrics CSV saved to: {OUTPUT_DIR / 'per_class_metrics.csv'}")
    logger.info(f"Test Summary YAML saved to: {OUTPUT_DIR / 'test_summary.yaml'}")


if __name__ == "__main__":
    main()
