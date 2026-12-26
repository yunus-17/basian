"""
Evaluate Input Validator on the validation set.

Reports:
  - Accuracy, Precision, Recall, F1
  - Confusion matrix
  - False acceptance count (irrelevant accepted as gallbladder)
  - False rejection count (gallbladder rejected as irrelevant)
  - Optimal threshold selection from validation data ONLY

IMPORTANT:
  - Does NOT use the disease-classification test set.
  - Threshold is selected ONLY from validator validation data.

Usage:
    python scripts/evaluate_input_validator.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from ultralytics import YOLO

# ==============================================================================
# Configuration
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VALIDATOR_DATASET = PROJECT_ROOT / "validator_dataset"
VALIDATOR_CHECKPOINT = PROJECT_ROOT / "results" / "input_validator" / "weights" / "best.pt"
OUTPUT_DIR = PROJECT_ROOT / "results" / "input_validator"


def load_validation_images() -> tuple[list[Path], list[int]]:
    """Load validation image paths and labels.
    
    Returns:
        paths: list of image file paths
        labels: list of integer labels (0 = gallbladder_ultrasound, 1 = irrelevant)
    """
    val_dir = VALIDATOR_DATASET / "val"
    paths = []
    labels = []

    # Class 0: gallbladder_ultrasound
    gb_dir = val_dir / "gallbladder_ultrasound"
    if gb_dir.is_dir():
        for img_path in sorted(gb_dir.glob("*")):
            if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                paths.append(img_path)
                labels.append(0)

    # Class 1: irrelevant
    irr_dir = val_dir / "irrelevant"
    if irr_dir.is_dir():
        for img_path in sorted(irr_dir.glob("*")):
            if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                paths.append(img_path)
                labels.append(1)

    return paths, labels


def main():
    print("=" * 60)
    print("INPUT VALIDATOR EVALUATION")
    print("=" * 60)

    # Check checkpoint
    if not VALIDATOR_CHECKPOINT.is_file():
        print(f"\nERROR: Validator checkpoint not found at {VALIDATOR_CHECKPOINT}")
        print("Run train_input_validator.py first.")
        return

    # Load model
    print(f"\nLoading validator model from: {VALIDATOR_CHECKPOINT}")
    model = YOLO(str(VALIDATOR_CHECKPOINT))

    # Get class names from model
    model_classes = model.names
    print(f"Model classes: {model_classes}")

    # Load validation data
    print("\nLoading validation images...")
    paths, true_labels = load_validation_images()
    print(f"  Total validation images: {len(paths)}")
    print(f"  Gallbladder ultrasound (class 0): {true_labels.count(0)}")
    print(f"  Irrelevant (class 1): {true_labels.count(1)}")

    if len(paths) == 0:
        print("\nERROR: No validation images found!")
        return

    # Run inference on all validation images
    print("\nRunning inference on validation set...")
    pred_labels = []
    pred_confidences = []
    gb_confidences = []  # Confidence for gallbladder_ultrasound class

    # Determine which class index is which
    # YOLO assigns class indices alphabetically by folder name
    # gallbladder_ultrasound (0) and irrelevant (1) - alphabetical order
    gb_class_idx = None
    irr_class_idx = None
    for idx, name in model_classes.items():
        if "gallbladder" in name.lower():
            gb_class_idx = idx
        elif "irrelevant" in name.lower():
            irr_class_idx = idx

    if gb_class_idx is None or irr_class_idx is None:
        print(f"\nWARNING: Could not map class names. Model classes: {model_classes}")
        print("Assuming class 0 = gallbladder_ultrasound, class 1 = irrelevant")
        gb_class_idx = 0
        irr_class_idx = 1

    print(f"  gallbladder_ultrasound -> model class index {gb_class_idx}")
    print(f"  irrelevant -> model class index {irr_class_idx}")

    for i, img_path in enumerate(paths):
        try:
            results = model(str(img_path), verbose=False)[0]
            probs = results.probs.data.cpu().numpy()

            pred_idx = int(np.argmax(probs))
            pred_conf = float(probs[pred_idx])
            gb_conf = float(probs[gb_class_idx])

            # Map model prediction to our label space
            if pred_idx == gb_class_idx:
                pred_label = 0  # gallbladder_ultrasound
            else:
                pred_label = 1  # irrelevant

            pred_labels.append(pred_label)
            pred_confidences.append(pred_conf)
            gb_confidences.append(gb_conf)

        except Exception as e:
            print(f"  ERROR processing {img_path}: {e}")
            pred_labels.append(-1)
            pred_confidences.append(0.0)
            gb_confidences.append(0.0)

        if (i + 1) % 100 == 0:
            print(f"  Processed {i + 1}/{len(paths)}...")

    print(f"  Inference complete.")

    # Filter out errors
    valid_mask = [p != -1 for p in pred_labels]
    true_filtered = [t for t, v in zip(true_labels, valid_mask) if v]
    pred_filtered = [p for p, v in zip(pred_labels, valid_mask) if v]
    conf_filtered = [c for c, v in zip(pred_confidences, valid_mask) if v]
    gb_conf_filtered = [c for c, v in zip(gb_confidences, valid_mask) if v]

    # Compute metrics
    print("\n" + "=" * 60)
    print("VALIDATION METRICS")
    print("=" * 60)

    acc = accuracy_score(true_filtered, pred_filtered)
    prec = precision_score(true_filtered, pred_filtered, pos_label=0, zero_division=0)
    rec = recall_score(true_filtered, pred_filtered, pos_label=0, zero_division=0)
    f1 = f1_score(true_filtered, pred_filtered, pos_label=0, zero_division=0)

    print(f"\n  Accuracy:  {acc:.4f} ({acc * 100:.2f}%)")
    print(f"  Precision: {prec:.4f} ({prec * 100:.2f}%)")
    print(f"  Recall:    {rec:.4f} ({rec * 100:.2f}%)")
    print(f"  F1 Score:  {f1:.4f} ({f1 * 100:.2f}%)")

    # Confusion Matrix
    cm = confusion_matrix(true_filtered, pred_filtered, labels=[0, 1])
    print(f"\n  Confusion Matrix:")
    print(f"                        Predicted")
    print(f"                    GB_US    Irrelevant")
    print(f"  Actual GB_US     {cm[0][0]:5d}     {cm[0][1]:5d}")
    print(f"  Actual Irrelevant{cm[1][0]:5d}     {cm[1][1]:5d}")

    # False acceptance and false rejection
    false_acceptance = cm[1][0]  # Irrelevant predicted as gallbladder
    false_rejection = cm[0][1]   # Gallbladder predicted as irrelevant

    print(f"\n  False Acceptance (irrelevant accepted as GB ultrasound): {false_acceptance}")
    print(f"  False Rejection  (GB ultrasound rejected as irrelevant): {false_rejection}")

    # Full classification report
    print("\n  Classification Report:")
    class_names = ["gallbladder_ultrasound", "irrelevant"]
    report = classification_report(true_filtered, pred_filtered, target_names=class_names)
    print(report)

    # ==============================================================================
    # THRESHOLD SELECTION (from validation data ONLY)
    # ==============================================================================
    print("=" * 60)
    print("THRESHOLD SELECTION (Validation Data Only)")
    print("=" * 60)

    # Find the threshold that maximizes F1 on the validation set
    # We use the gallbladder confidence score
    best_threshold = 0.5
    best_f1 = 0.0

    thresholds = np.arange(0.30, 0.95, 0.01)
    for thresh in thresholds:
        thresh_preds = []
        for gb_c in gb_conf_filtered:
            if gb_c >= thresh:
                thresh_preds.append(0)  # Accept as gallbladder
            else:
                thresh_preds.append(1)  # Reject as irrelevant

        t_f1 = f1_score(true_filtered, thresh_preds, pos_label=0, zero_division=0)
        if t_f1 > best_f1:
            best_f1 = t_f1
            best_threshold = float(thresh)

    print(f"\n  Best threshold (gallbladder confidence): {best_threshold:.2f}")
    print(f"  Best F1 at threshold: {best_f1:.4f}")

    # Re-evaluate at best threshold
    thresh_preds = []
    for gb_c in gb_conf_filtered:
        if gb_c >= best_threshold:
            thresh_preds.append(0)
        else:
            thresh_preds.append(1)

    thresh_cm = confusion_matrix(true_filtered, thresh_preds, labels=[0, 1])
    thresh_acc = accuracy_score(true_filtered, thresh_preds)
    thresh_fa = thresh_cm[1][0]
    thresh_fr = thresh_cm[0][1]

    print(f"\n  Metrics at threshold = {best_threshold:.2f}:")
    print(f"    Accuracy: {thresh_acc:.4f}")
    print(f"    False Acceptance: {thresh_fa}")
    print(f"    False Rejection:  {thresh_fr}")

    # Save evaluation results
    eval_results = {
        "validation_images": len(paths),
        "gallbladder_ultrasound_count": true_labels.count(0),
        "irrelevant_count": true_labels.count(1),
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1_score": float(f1),
        "confusion_matrix": cm.tolist(),
        "false_acceptance": int(false_acceptance),
        "false_rejection": int(false_rejection),
        "selected_threshold": float(best_threshold),
        "threshold_f1": float(best_f1),
        "threshold_false_acceptance": int(thresh_fa),
        "threshold_false_rejection": int(thresh_fr),
        "threshold_accuracy": float(thresh_acc),
        "threshold_selection_method": "Maximize F1 on validation set only (no test data used)",
        "note": "All metrics computed on validator validation set ONLY. Disease test set (1,590 images) was NOT used.",
    }

    eval_path = OUTPUT_DIR / "validator_evaluation.json"
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    with open(eval_path, "w") as f:
        json.dump(eval_results, f, indent=2)

    print(f"\n  Evaluation results saved to: {eval_path}")

    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
