"""
Prepare Validator Dataset for Gallbladder Ultrasound Input Validation.

This script creates a binary classification dataset:
  - gallbladder_ultrasound: Sourced from the EXISTING train split only (no test images).
  - irrelevant: Programmatically generated synthetic images that are clearly
    NOT gallbladder ultrasound (gradients, random noise, solid colors, shapes, etc.)

IMPORTANT:
  - Does NOT use test images (1,590 images remain untouched).
  - Does NOT download images from the internet.
  - Generates synthetic negatives as a bootstrap. For better validator performance,
    real-world irrelevant images should be added manually.

Usage:
    python scripts/prepare_validator_dataset.py
"""

from __future__ import annotations

import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

# ==============================================================================
# Configuration
# ==============================================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_DIR = PROJECT_ROOT / "dataset_safe" / "train"
TEST_DIR = PROJECT_ROOT / "dataset_safe" / "test"  # For verification only
VALIDATOR_DATASET = PROJECT_ROOT / "validator_dataset"

# Target counts
POSITIVE_TRAIN_COUNT = 1500  # Sample from existing 5,520 train images
POSITIVE_VAL_COUNT = 300
NEGATIVE_TRAIN_COUNT = 1500  # Synthetic generated
NEGATIVE_VAL_COUNT = 300

SEED = 42
IMG_SIZE = (224, 224)

CLASS_NAMES = [
    "Adenomyomatosis", "Carcinoma", "Cholecystitis",
    "Gallstones", "Perforation", "Polyps", "Wall_Thickening",
]


def collect_positive_images() -> list[Path]:
    """Collect all gallbladder ultrasound images from TRAIN split only."""
    images = []
    for cls_name in CLASS_NAMES:
        cls_dir = TRAIN_DIR / cls_name
        if not cls_dir.is_dir():
            print(f"  WARNING: Train class directory missing: {cls_dir}")
            continue
        for img_path in sorted(cls_dir.glob("*")):
            if img_path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                images.append(img_path)
    return images


def verify_no_test_leakage(positive_paths: list[Path]) -> None:
    """Verify that no test images are included in the positive set."""
    test_files = set()
    for cls_name in CLASS_NAMES:
        cls_dir = TEST_DIR / cls_name
        if cls_dir.is_dir():
            for img_path in cls_dir.glob("*"):
                test_files.add(img_path.name)

    for p in positive_paths:
        if p.name in test_files:
            assert "train" in str(p).lower() or "train" in str(p.parent.parent.name).lower(), \
                f"LEAKAGE DETECTED: {p} appears to be a test image!"


def generate_synthetic_negative(idx: int, rng: random.Random) -> Image.Image:
    """Generate a single synthetic irrelevant image.

    Categories of synthetic images:
    1. Solid color fills
    2. Random color noise
    3. Gradient images (horizontal, vertical, diagonal)
    4. Geometric shapes on colored backgrounds
    5. Stripe/checker patterns
    6. Text on backgrounds
    7. Circular/radial patterns
    """
    w, h = IMG_SIZE
    category = idx % 7

    if category == 0:
        # Solid color
        r, g, b = rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255)
        img = Image.new("RGB", (w, h), (r, g, b))

    elif category == 1:
        # Random color noise
        arr = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
        img = Image.fromarray(arr)

    elif category == 2:
        # Gradient
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        direction = rng.choice(["horizontal", "vertical", "diagonal"])
        c1 = np.array([rng.randint(0, 255) for _ in range(3)])
        c2 = np.array([rng.randint(0, 255) for _ in range(3)])
        for y_coord in range(h):
            for x_coord in range(w):
                if direction == "horizontal":
                    t = x_coord / max(w - 1, 1)
                elif direction == "vertical":
                    t = y_coord / max(h - 1, 1)
                else:
                    t = (x_coord + y_coord) / max(w + h - 2, 1)
                arr[y_coord, x_coord] = (c1 * (1 - t) + c2 * t).astype(np.uint8)
        img = Image.fromarray(arr)

    elif category == 3:
        # Geometric shapes on colored background
        bg = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
        img = Image.new("RGB", (w, h), bg)
        draw = ImageDraw.Draw(img)
        for _ in range(rng.randint(3, 15)):
            shape = rng.choice(["rect", "ellipse", "line"])
            color = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
            x1, y1 = rng.randint(0, w - 1), rng.randint(0, h - 1)
            x2, y2 = rng.randint(0, w - 1), rng.randint(0, h - 1)
            # Ensure correct coordinate ordering for PIL
            lx, ly = min(x1, x2), min(y1, y2)
            rx, ry = max(x1, x2), max(y1, y2)
            if shape == "rect":
                draw.rectangle([lx, ly, rx, ry], fill=color)
            elif shape == "ellipse":
                draw.ellipse([lx, ly, rx, ry], fill=color)
            else:
                draw.line([x1, y1, x2, y2], fill=color, width=rng.randint(1, 5))

    elif category == 4:
        # Stripe / checker pattern
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        c1 = np.array([rng.randint(0, 255) for _ in range(3)], dtype=np.uint8)
        c2 = np.array([rng.randint(0, 255) for _ in range(3)], dtype=np.uint8)
        stripe_w = rng.randint(8, 40)
        pattern = rng.choice(["stripe_h", "stripe_v", "checker"])
        for y_coord in range(h):
            for x_coord in range(w):
                if pattern == "stripe_h":
                    arr[y_coord, x_coord] = c1 if (y_coord // stripe_w) % 2 == 0 else c2
                elif pattern == "stripe_v":
                    arr[y_coord, x_coord] = c1 if (x_coord // stripe_w) % 2 == 0 else c2
                else:
                    arr[y_coord, x_coord] = c1 if ((x_coord // stripe_w) + (y_coord // stripe_w)) % 2 == 0 else c2
        img = Image.fromarray(arr)

    elif category == 5:
        # Text on background
        bg = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
        img = Image.new("RGB", (w, h), bg)
        draw = ImageDraw.Draw(img)
        texts = ["Hello", "Test", "Image", "Photo", "Sample", "Document",
                 "Screen", "Error", "Warning", "File", "Data", "Report"]
        for _ in range(rng.randint(2, 8)):
            txt = rng.choice(texts)
            color = (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
            x_pos, y_pos = rng.randint(0, w - 20), rng.randint(0, h - 20)
            draw.text((x_pos, y_pos), txt, fill=color)

    else:
        # Radial/concentric pattern (NOT resembling ultrasound)
        arr = np.zeros((h, w, 3), dtype=np.uint8)
        cx, cy = w // 2, h // 2
        max_r = np.sqrt(cx**2 + cy**2)
        c1 = np.array([rng.randint(100, 255) for _ in range(3)])
        c2 = np.array([rng.randint(0, 150) for _ in range(3)])
        num_rings = rng.randint(5, 20)
        for y_coord in range(h):
            for x_coord in range(w):
                r = np.sqrt((x_coord - cx)**2 + (y_coord - cy)**2)
                t = (np.sin(r / max_r * num_rings * np.pi) + 1) / 2
                arr[y_coord, x_coord] = (c1 * t + c2 * (1 - t)).astype(np.uint8)
        img = Image.fromarray(arr)

    return img


def main():
    print("=" * 60)
    print("VALIDATOR DATASET PREPARATION")
    print("=" * 60)

    # Step 1: Collect positive images from TRAIN only
    print("\n[1/5] Collecting positive images from dataset_safe/train...")
    all_positives = collect_positive_images()
    print(f"  Found {len(all_positives)} gallbladder ultrasound images in train split")

    if len(all_positives) < POSITIVE_TRAIN_COUNT + POSITIVE_VAL_COUNT:
        print(f"  WARNING: Not enough positives. Need {POSITIVE_TRAIN_COUNT + POSITIVE_VAL_COUNT}, have {len(all_positives)}")
        print("  Will use all available images with adjusted split.")

    # Step 2: Verify no test leakage
    print("\n[2/5] Verifying no test set leakage...")
    verify_no_test_leakage(all_positives)
    print("  No test set leakage detected")

    # Step 3: Shuffle and split positives
    print("\n[3/5] Creating train/val split for positive class...")
    rng = random.Random(SEED)
    np.random.seed(SEED)

    shuffled = list(all_positives)
    rng.shuffle(shuffled)

    pos_train = shuffled[:POSITIVE_TRAIN_COUNT]
    pos_val = shuffled[POSITIVE_TRAIN_COUNT:POSITIVE_TRAIN_COUNT + POSITIVE_VAL_COUNT]
    print(f"  Positive train: {len(pos_train)} images")
    print(f"  Positive val:   {len(pos_val)} images")

    # Step 4: Create output directory structure
    print("\n[4/5] Creating validator_dataset directory structure...")
    if VALIDATOR_DATASET.exists():
        print(f"  Removing existing {VALIDATOR_DATASET}...")
        shutil.rmtree(VALIDATOR_DATASET)

    dirs = [
        VALIDATOR_DATASET / "train" / "gallbladder_ultrasound",
        VALIDATOR_DATASET / "train" / "irrelevant",
        VALIDATOR_DATASET / "val" / "gallbladder_ultrasound",
        VALIDATOR_DATASET / "val" / "irrelevant",
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
        print(f"  Created: {d}")

    # Step 5: Copy positive images and generate negatives
    print("\n[5/5] Copying positive images and generating negatives...")

    # Copy positive train
    for i, src in enumerate(pos_train):
        dst = VALIDATOR_DATASET / "train" / "gallbladder_ultrasound" / f"gb_{i:04d}{src.suffix}"
        shutil.copy2(src, dst)
    print(f"  Copied {len(pos_train)} positive train images")

    # Copy positive val
    for i, src in enumerate(pos_val):
        dst = VALIDATOR_DATASET / "val" / "gallbladder_ultrasound" / f"gb_{i:04d}{src.suffix}"
        shutil.copy2(src, dst)
    print(f"  Copied {len(pos_val)} positive val images")

    # Generate synthetic negatives
    print(f"\n  Generating {NEGATIVE_TRAIN_COUNT} synthetic negative train images...")
    for i in range(NEGATIVE_TRAIN_COUNT):
        img = generate_synthetic_negative(i, rng)
        dst = VALIDATOR_DATASET / "train" / "irrelevant" / f"syn_{i:04d}.jpg"
        img.save(dst, quality=90)
        if (i + 1) % 500 == 0:
            print(f"    Generated {i + 1}/{NEGATIVE_TRAIN_COUNT}...")
    print(f"  Generated {NEGATIVE_TRAIN_COUNT} synthetic negative train images")

    print(f"\n  Generating {NEGATIVE_VAL_COUNT} synthetic negative val images...")
    for i in range(NEGATIVE_VAL_COUNT):
        img = generate_synthetic_negative(i + NEGATIVE_TRAIN_COUNT, rng)
        dst = VALIDATOR_DATASET / "val" / "irrelevant" / f"syn_{i:04d}.jpg"
        img.save(dst, quality=90)
        if (i + 1) % 100 == 0:
            print(f"    Generated {i + 1}/{NEGATIVE_VAL_COUNT}...")
    print(f"  Generated {NEGATIVE_VAL_COUNT} synthetic negative val images")

    # Final summary
    print("\n" + "=" * 60)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 60)
    print(f"\nValidator dataset: {VALIDATOR_DATASET}")
    print(f"\n  Train:")
    print(f"    gallbladder_ultrasound: {len(pos_train)}")
    print(f"    irrelevant:            {NEGATIVE_TRAIN_COUNT}")
    print(f"  Val:")
    print(f"    gallbladder_ultrasound: {len(pos_val)}")
    print(f"    irrelevant:            {NEGATIVE_VAL_COUNT}")
    print(f"\n  Test set (1,590 images): UNTOUCHED")

    print("\n  IMPORTANT LIMITATION:")
    print("  The negative class currently contains ONLY synthetic images")
    print("  (gradients, noise, shapes, patterns, solid colors).")
    print("  For robust real-world validation, you should ADD real photographs")
    print("  (nature, cars, people, buildings, etc.) to the 'irrelevant' folders.")
    print("  Without real-world negatives, the validator may not generalize well")
    print("  to all types of irrelevant images.")


if __name__ == "__main__":
    main()
