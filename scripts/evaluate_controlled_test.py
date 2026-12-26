from __future__ import annotations

import json
from pathlib import Path

from ultralytics import YOLO


ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT_DIR / "dataset_safe"
EXPERIMENT_DIR = ROOT_DIR / "results" / "research_speckle_reduction_yolo11n_controlled_10epochs"
CHECKPOINT = EXPERIMENT_DIR / "weights" / "best.pt"
EXPECTED_TEST_IMAGES = 1590
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def main() -> None:
    test_dir = DATASET_DIR / "test"
    test_images = sum(
        1 for path in test_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if test_images != EXPECTED_TEST_IMAGES:
        raise RuntimeError(f"Expected {EXPECTED_TEST_IMAGES} test images, found {test_images}")
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {CHECKPOINT}")
    metrics = YOLO(str(CHECKPOINT)).val(
        data=str(DATASET_DIR),
        split="test",
        imgsz=224,
        batch=16,
        plots=True,
        project=str(EXPERIMENT_DIR),
        name="test_evaluation",
        exist_ok=False,
        verbose=False,
    )
    summary = {
        "checkpoint": str(CHECKPOINT),
        "dataset": str(DATASET_DIR),
        "split": "test",
        "test_images": test_images,
        "top1_accuracy": float(metrics.top1),
        "top5_accuracy": float(metrics.top5),
    }
    (EXPERIMENT_DIR / "test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Test images: {test_images}")
    print(f"Test Top-1: {metrics.top1:.6f}")
    print(f"Test Top-5: {metrics.top5:.6f}")


if __name__ == "__main__":
    main()