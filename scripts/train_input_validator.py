"""
Train Input Validator: YOLO11n binary classifier for Gallbladder Ultrasound vs Irrelevant.

This trains a SEPARATE, INDEPENDENT YOLO11n classification model as a binary
input validator. It does NOT modify or replace the existing 7-class disease classifier.

Architecture: YOLO11n-cls (same lightweight backbone as the disease classifier)
Task: Binary classification (gallbladder_ultrasound vs irrelevant)
Dataset: validator_dataset/ (created by prepare_validator_dataset.py)

IMPORTANT:
  - Does NOT use the test set (1,590 images remain untouched).
  - Does NOT modify any existing model checkpoints.
  - Saves validator checkpoint to results/input_validator/weights/best.pt

Usage:
    python scripts/train_input_validator.py
"""

from __future__ import annotations

import json
from pathlib import Path

from ultralytics import YOLO

# ==============================================================================
# Configuration
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VALIDATOR_DATASET = PROJECT_ROOT / "validator_dataset"
OUTPUT_DIR = PROJECT_ROOT / "results" / "input_validator"
PRETRAINED_CHECKPOINT = PROJECT_ROOT / "yolo11n-cls.pt"

# Training hyperparameters (lightweight, CPU-friendly)
EPOCHS = 10
BATCH_SIZE = 16
IMG_SIZE = 224
OPTIMIZER = "AdamW"
SEED = 42


def main():
    print("=" * 60)
    print("INPUT VALIDATOR TRAINING")
    print("=" * 60)

    # Verify dataset exists
    train_dir = VALIDATOR_DATASET / "train"
    val_dir = VALIDATOR_DATASET / "val"

    if not train_dir.is_dir():
        print(f"\nERROR: Training data not found at {train_dir}")
        print("Run prepare_validator_dataset.py first.")
        return

    # Count images
    train_pos = len(list((train_dir / "gallbladder_ultrasound").glob("*")))
    train_neg = len(list((train_dir / "irrelevant").glob("*")))
    val_pos = len(list((val_dir / "gallbladder_ultrasound").glob("*")))
    val_neg = len(list((val_dir / "irrelevant").glob("*")))

    print(f"\nDataset summary:")
    print(f"  Train: {train_pos} gallbladder_ultrasound + {train_neg} irrelevant = {train_pos + train_neg}")
    print(f"  Val:   {val_pos} gallbladder_ultrasound + {val_neg} irrelevant = {val_pos + val_neg}")

    if train_neg == 0:
        print("\nERROR: No negative/irrelevant training images found!")
        print("The validator requires both positive and negative examples.")
        return

    # Verify pretrained checkpoint
    if not PRETRAINED_CHECKPOINT.is_file():
        print(f"\nERROR: Pretrained YOLO11n-cls checkpoint not found at {PRETRAINED_CHECKPOINT}")
        return

    print(f"\nPretrained checkpoint: {PRETRAINED_CHECKPOINT}")
    print(f"Output directory: {OUTPUT_DIR}")

    # Train the validator
    print(f"\nStarting YOLO11n binary classification training...")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Image size: {IMG_SIZE}")
    print(f"  Optimizer: {OPTIMIZER}")
    print(f"  Seed: {SEED}")

    model = YOLO(str(PRETRAINED_CHECKPOINT))

    results = model.train(
        data=str(VALIDATOR_DATASET),
        epochs=EPOCHS,
        batch=BATCH_SIZE,
        imgsz=IMG_SIZE,
        optimizer=OPTIMIZER,
        seed=SEED,
        project=str(OUTPUT_DIR.parent),
        name=OUTPUT_DIR.name,
        exist_ok=True,
        verbose=True,
        patience=5,
    )

    # Save training config
    config = {
        "architecture": "YOLO11n-cls",
        "task": "binary_classification",
        "classes": ["gallbladder_ultrasound", "irrelevant"],
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "img_size": IMG_SIZE,
        "optimizer": OPTIMIZER,
        "seed": SEED,
        "train_positive": train_pos,
        "train_negative": train_neg,
        "val_positive": val_pos,
        "val_negative": val_neg,
        "pretrained_from": str(PRETRAINED_CHECKPOINT),
        "checkpoint_path": str(OUTPUT_DIR / "weights" / "best.pt"),
        "note": "Independent binary validator. Does NOT replace the 7-class disease classifier.",
    }

    config_path = OUTPUT_DIR / "validator_config.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)

    print(f"\nTraining config saved to: {config_path}")

    # Check if best.pt was created
    best_pt = OUTPUT_DIR / "weights" / "best.pt"
    if best_pt.is_file():
        print(f"\nValidator checkpoint saved: {best_pt}")
        print(f"  Size: {best_pt.stat().st_size / 1024 / 1024:.1f} MB")
    else:
        print(f"\nWARNING: best.pt not found at expected location: {best_pt}")
        # Check alternative locations
        for pt_file in OUTPUT_DIR.rglob("best.pt"):
            print(f"  Found at: {pt_file}")

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print("\nNext steps:")
    print("  1. Run: python scripts/evaluate_input_validator.py")
    print("  2. Review validator metrics")
    print("  3. Launch GUI: streamlit run app.py")


if __name__ == "__main__":
    main()
