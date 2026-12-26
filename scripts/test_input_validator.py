"""
Test Input Validator with manual test images.

Creates synthetic test images of various types and runs the validator
to verify it correctly rejects irrelevant images and accepts gallbladder ultrasound.

This uses a SEPARATE set of images not used in training or validation.

Usage:
    python scripts/test_input_validator.py
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO

# ==============================================================================
# Configuration
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VALIDATOR_CHECKPOINT = PROJECT_ROOT / "results" / "input_validator" / "weights" / "best.pt"
VALIDATOR_EVAL_PATH = PROJECT_ROOT / "results" / "input_validator" / "validator_evaluation.json"
DISEASE_CHECKPOINT = PROJECT_ROOT / "results" / "phase1_yolo_comparison" / "yolo11n_safe_10epochs" / "weights" / "best.pt"
TEST_IMAGES_DIR = PROJECT_ROOT / "results" / "input_validator" / "manual_test_images"
TEST_DIR = PROJECT_ROOT / "dataset_safe" / "test"

DISEASE_CLASS_NAMES = [
    "Adenomyomatosis", "Carcinoma", "Cholecystitis",
    "Gallstones", "Perforation", "Polyps", "Wall_Thickening",
]


def create_test_images(output_dir: Path):
    """Create a set of diverse test images for manual validation testing."""
    output_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(99)
    np.random.seed(99)
    size = (224, 224)
    test_images = {}

    # A. Genuine gallbladder ultrasound images (from test set - just for testing the validator)
    # We take a few test images to verify the validator accepts them
    # NOTE: These are NOT used for training/tuning - only for manual functional testing
    gb_test_images = []
    for cls_name in DISEASE_CLASS_NAMES:
        cls_dir = TEST_DIR / cls_name
        if cls_dir.is_dir():
            imgs = sorted(cls_dir.glob("*"))
            if imgs:
                gb_test_images.append(imgs[0])
                if len(imgs) > 1:
                    gb_test_images.append(imgs[1])
            if len(gb_test_images) >= 4:
                break

    for i, src in enumerate(gb_test_images[:4]):
        dst = output_dir / f"genuine_ultrasound_{i + 1}{src.suffix}"
        shutil.copy2(src, dst)
        test_images[dst.name] = {"category": "Genuine Gallbladder Ultrasound", "expected": "ACCEPT"}

    # B. Nature/landscape image (green gradient with texture)
    arr = np.zeros((224, 224, 3), dtype=np.uint8)
    for y in range(224):
        for x in range(224):
            arr[y, x] = [50 + y // 3, 100 + (224 - y) // 2, 30 + x // 5]
    img = Image.fromarray(arr)
    img.save(output_dir / "nature_landscape.jpg")
    test_images["nature_landscape.jpg"] = {"category": "Nature/Landscape", "expected": "REJECT"}

    # C. Car-like image (rectangular shapes, bright colors)
    img = Image.new("RGB", size, (180, 180, 180))
    draw = ImageDraw.Draw(img)
    draw.rectangle([30, 80, 194, 160], fill=(200, 50, 50))
    draw.rectangle([50, 50, 174, 90], fill=(150, 30, 30))
    draw.ellipse([50, 140, 90, 180], fill=(30, 30, 30))
    draw.ellipse([140, 140, 180, 180], fill=(30, 30, 30))
    img.save(output_dir / "car_drawing.jpg")
    test_images["car_drawing.jpg"] = {"category": "Car/Vehicle", "expected": "REJECT"}

    # D. Person-like image (skin-toned oval on background)
    img = Image.new("RGB", size, (100, 150, 200))
    draw = ImageDraw.Draw(img)
    draw.ellipse([70, 20, 154, 120], fill=(220, 180, 150))
    draw.rectangle([90, 120, 134, 210], fill=(50, 50, 150))
    img.save(output_dir / "person_figure.jpg")
    test_images["person_figure.jpg"] = {"category": "Person/People", "expected": "REJECT"}

    # E. Animal-like image (simple cat face)
    img = Image.new("RGB", size, (50, 120, 50))
    draw = ImageDraw.Draw(img)
    draw.ellipse([60, 60, 164, 164], fill=(200, 160, 100))
    draw.ellipse([80, 85, 100, 105], fill=(50, 50, 50))
    draw.ellipse([124, 85, 144, 105], fill=(50, 50, 50))
    draw.polygon([(70, 60), (90, 30), (100, 60)], fill=(200, 160, 100))
    draw.polygon([(154, 60), (134, 30), (124, 60)], fill=(200, 160, 100))
    img.save(output_dir / "animal_drawing.jpg")
    test_images["animal_drawing.jpg"] = {"category": "Animal", "expected": "REJECT"}

    # F. Building image (geometric architectural pattern)
    img = Image.new("RGB", size, (135, 206, 235))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 80, 100, 224], fill=(160, 140, 120))
    draw.rectangle([120, 50, 200, 224], fill=(140, 120, 100))
    for wy in range(90, 220, 25):
        draw.rectangle([50, wy, 65, wy + 15], fill=(200, 220, 255))
        draw.rectangle([75, wy, 90, wy + 15], fill=(200, 220, 255))
    img.save(output_dir / "building_drawing.jpg")
    test_images["building_drawing.jpg"] = {"category": "Building", "expected": "REJECT"}

    # G. Random photograph (colorful noise)
    arr = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
    img = Image.fromarray(arr)
    img.save(output_dir / "random_noise.jpg")
    test_images["random_noise.jpg"] = {"category": "Random Photograph/Noise", "expected": "REJECT"}

    # H. Screenshot-like (text on white background)
    img = Image.new("RGB", size, (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((20, 20), "File  Edit  View  Help", fill=(0, 0, 0))
    draw.rectangle([10, 40, 214, 42], fill=(200, 200, 200))
    draw.text((20, 50), "Lorem ipsum dolor sit", fill=(50, 50, 50))
    draw.text((20, 70), "amet consectetur", fill=(50, 50, 50))
    draw.text((20, 90), "adipiscing elit.", fill=(50, 50, 50))
    img.save(output_dir / "screenshot_text.jpg")
    test_images["screenshot_text.jpg"] = {"category": "Screenshot/Text", "expected": "REJECT"}

    # I. Solid black image
    img = Image.new("RGB", size, (0, 0, 0))
    img.save(output_dir / "solid_black.jpg")
    test_images["solid_black.jpg"] = {"category": "Solid Color", "expected": "REJECT"}

    # J. Bright colorful gradient
    arr = np.zeros((224, 224, 3), dtype=np.uint8)
    for y in range(224):
        for x in range(224):
            arr[y, x] = [int(x / 224 * 255), int(y / 224 * 255), 128]
    img = Image.fromarray(arr)
    img.save(output_dir / "color_gradient.jpg")
    test_images["color_gradient.jpg"] = {"category": "Color Gradient", "expected": "REJECT"}

    return test_images


def main():
    print("=" * 60)
    print("INPUT VALIDATOR MANUAL TESTING")
    print("=" * 60)

    # Check checkpoints
    if not VALIDATOR_CHECKPOINT.is_file():
        print(f"\nERROR: Validator checkpoint not found at {VALIDATOR_CHECKPOINT}")
        return

    if not DISEASE_CHECKPOINT.is_file():
        print(f"\nERROR: Disease classifier checkpoint not found at {DISEASE_CHECKPOINT}")
        return

    # Load threshold
    threshold = 0.5
    if VALIDATOR_EVAL_PATH.is_file():
        with open(VALIDATOR_EVAL_PATH) as f:
            eval_data = json.load(f)
            threshold = eval_data.get("selected_threshold", 0.5)
    print(f"\nUsing validator threshold: {threshold:.2f}")

    # Create test images
    print("\nCreating test images...")
    test_images = create_test_images(TEST_IMAGES_DIR)
    print(f"  Created {len(test_images)} test images in {TEST_IMAGES_DIR}")

    # Load models
    print("\nLoading validator model...")
    validator = YOLO(str(VALIDATOR_CHECKPOINT))
    validator_classes = validator.names

    gb_class_idx = None
    irr_class_idx = None
    for idx, name in validator_classes.items():
        if "gallbladder" in name.lower():
            gb_class_idx = idx
        elif "irrelevant" in name.lower():
            irr_class_idx = idx

    if gb_class_idx is None:
        gb_class_idx = 0
    if irr_class_idx is None:
        irr_class_idx = 1

    print("Loading disease classifier model...")
    disease_model = YOLO(str(DISEASE_CHECKPOINT))

    # Run tests
    print("\n" + "=" * 60)
    print("TEST RESULTS")
    print("=" * 60)

    results_log = []
    correct = 0
    total = 0

    for filename, info in test_images.items():
        img_path = TEST_IMAGES_DIR / filename
        if not img_path.is_file():
            print(f"\n  SKIP: {filename} not found")
            continue

        total += 1

        # Run validator
        val_results = validator(str(img_path), verbose=False)[0]
        val_probs = val_results.probs.data.cpu().numpy()
        gb_conf = float(val_probs[gb_class_idx])
        irr_conf = float(val_probs[irr_class_idx])

        # Determine acceptance
        if gb_conf >= threshold:
            validator_decision = "ACCEPT"
            validator_label = "Gallbladder Ultrasound"
            validator_confidence = gb_conf
        else:
            validator_decision = "REJECT"
            validator_label = "Irrelevant Image"
            validator_confidence = irr_conf

        # Run disease classifier only if accepted
        yolo_prediction = "N/A (rejected)"
        yolo_confidence = 0.0
        if validator_decision == "ACCEPT":
            dis_results = disease_model(str(img_path), verbose=False)[0]
            dis_probs = dis_results.probs.data.cpu().numpy()
            top_idx = int(np.argmax(dis_probs))
            yolo_prediction = DISEASE_CLASS_NAMES[top_idx]
            yolo_confidence = float(dis_probs[top_idx]) * 100

        # Check correctness
        is_correct = (validator_decision == info["expected"])
        if is_correct:
            correct += 1
        status = "PASS" if is_correct else "FAIL"

        result = {
            "filename": filename,
            "category": info["category"],
            "expected": info["expected"],
            "validator_decision": validator_decision,
            "validator_label": validator_label,
            "validator_confidence": f"{validator_confidence * 100:.1f}%",
            "yolo_prediction": yolo_prediction,
            "yolo_confidence": f"{yolo_confidence:.1f}%" if yolo_confidence > 0 else "N/A",
            "status": status,
        }
        results_log.append(result)

        print(f"\n  [{status}] {filename}")
        print(f"    Category: {info['category']}")
        print(f"    Expected: {info['expected']}")
        print(f"    Validator: {validator_decision} ({validator_label} - {validator_confidence * 100:.1f}%)")
        if validator_decision == "ACCEPT":
            print(f"    YOLO11 Prediction: {yolo_prediction} ({yolo_confidence:.1f}%)")

    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    print(f"\n  Total tests: {total}")
    print(f"  Passed: {correct}")
    print(f"  Failed: {total - correct}")
    print(f"  Pass rate: {correct / max(total, 1) * 100:.1f}%")

    # Count by category
    accepts = sum(1 for r in results_log if r["validator_decision"] == "ACCEPT")
    rejects = sum(1 for r in results_log if r["validator_decision"] == "REJECT")
    false_accepts = sum(1 for r in results_log if r["expected"] == "REJECT" and r["validator_decision"] == "ACCEPT")
    false_rejects = sum(1 for r in results_log if r["expected"] == "ACCEPT" and r["validator_decision"] == "REJECT")

    print(f"\n  Accepted: {accepts}")
    print(f"  Rejected: {rejects}")
    print(f"  False Accepts (irrelevant passed): {false_accepts}")
    print(f"  False Rejects (genuine rejected): {false_rejects}")

    # Save results
    results_path = PROJECT_ROOT / "results" / "input_validator" / "manual_test_results.json"
    with open(results_path, "w") as f:
        json.dump({
            "total": total,
            "passed": correct,
            "failed": total - correct,
            "pass_rate": correct / max(total, 1),
            "threshold_used": threshold,
            "false_accepts": false_accepts,
            "false_rejects": false_rejects,
            "results": results_log,
        }, f, indent=2)
    print(f"\n  Results saved to: {results_path}")

    if false_accepts > 0:
        print(f"\n  WARNING: {false_accepts} irrelevant image(s) were incorrectly accepted.")
        print("  This is reported honestly. The validator's effectiveness depends on")
        print("  the diversity and realism of the negative training data.")


if __name__ == "__main__":
    main()
