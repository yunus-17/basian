from __future__ import annotations

import argparse
import hashlib
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.datasets import ImageFolder

from ultralytics import YOLO
from ultralytics.data import build_dataloader
from ultralytics.data.augment import classify_augmentations, classify_transforms
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.models.yolo.classify import ClassificationTrainer

try:
    from .ultrasound_augmentations import BilateralSpeckleReduction, apply_bilateral_filter_once
except ImportError:
    from ultrasound_augmentations import BilateralSpeckleReduction, apply_bilateral_filter_once


ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT_DIR / "dataset_safe"
OUTPUT_DIR = ROOT_DIR / "results" / "research_speckle_reduction_yolo11n_10epochs"
MODEL_PATH = ROOT_DIR / "yolo11n-cls.pt"
BASELINE_DIR = ROOT_DIR / "results" / "phase1_yolo_comparison" / "yolo11n_safe_10epochs"
SEED = 0
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class ExperimentClassificationDataset(Dataset):
    """ImageFolder dataset with no cache writes and train-only custom augmentation."""

    def __init__(self, root: str, args, augment: bool, prefix: str = "") -> None:
        self.base = ImageFolder(root=root)
        self.samples = self.base.samples
        self.root = self.base.root
        self.prefix = prefix
        self.augment = augment
        if augment:
            transforms = classify_augmentations(
                size=args.imgsz,
                scale=(1.0 - args.scale, 1.0),
                hflip=args.fliplr,
                vflip=args.flipud,
                erasing=args.erasing,
                auto_augment=args.auto_augment,
                hsv_h=args.hsv_h,
                hsv_s=args.hsv_s,
                hsv_v=args.hsv_v,
            )
            transforms.transforms.insert(
                1,
                BilateralSpeckleReduction(
                    probability=0.5,
                    sigma_spatial_min=0.1,
                    sigma_spatial_max=2.0,
                    sigma_color_min=0.0,
                    sigma_color_max=1.0,
                ),
            )
            self.torch_transforms = transforms
        else:
            self.torch_transforms = classify_transforms(size=args.imgsz)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        image_path, class_index = self.samples[index]
        image = self.base.loader(image_path)
        return {"img": self.torch_transforms(image), "cls": class_index}

    def __len__(self) -> int:
        return len(self.samples)


class SpeckleReductionClassificationTrainer(ClassificationTrainer):
    """Ultralytics classification trainer with a train-only bilateral transform."""

    def build_dataset(self, img_path: str, mode: str = "train", batch=None):
        return ExperimentClassificationDataset(
            root=img_path,
            args=self.args,
            augment=mode == "train",
            prefix=mode,
        )


def set_seed() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def image_hashes(folder: Path) -> dict[str, str]:
    hashes = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file():
            hashes[str(path.relative_to(ROOT_DIR))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def check_dataset_layout() -> None:
    for split in ("train", "val", "test"):
        split_dir = DATASET_DIR / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing dataset split: {split_dir}")
        if not any(path.suffix.lower() in IMAGE_EXTENSIONS for path in split_dir.rglob("*")):
            raise FileNotFoundError(f"No images found in: {split_dir}")


def dry_run() -> None:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Output directory already exists: {OUTPUT_DIR}")
    if BASELINE_DIR.exists() is False:
        raise FileNotFoundError(f"Baseline directory missing: {BASELINE_DIR}")

    check_dataset_layout()
    before_hashes = image_hashes(DATASET_DIR)
    baseline_hashes = image_hashes(BASELINE_DIR)

    train_image = next(path for path in sorted((DATASET_DIR / "train").rglob("*")) if path.suffix.lower() in IMAGE_EXTENSIONS)
    with Image.open(train_image) as image:
        filtered = apply_bilateral_filter_once(image)
        if filtered.size != image.size:
            raise AssertionError("Bilateral filter changed image dimensions")
        if filtered.mode != "RGB":
            raise AssertionError(f"Unexpected output mode: {filtered.mode}")
        values = np.asarray(filtered)
        if values.dtype != np.uint8 or values.min() < 0 or values.max() > 255:
            raise AssertionError("Bilateral filter output is outside uint8 image range")

    class Args:
        imgsz = 224
        scale = 0.5
        fliplr = 0.5
        flipud = 0.0
        erasing = 0.4
        auto_augment = "randaugment"
        hsv_h = 0.015
        hsv_s = 0.7
        hsv_v = 0.4

    train_dataset = ExperimentClassificationDataset(str(DATASET_DIR / "train"), Args(), augment=True, prefix="train")
    val_dataset = ExperimentClassificationDataset(str(DATASET_DIR / "val"), Args(), augment=False, prefix="val")
    test_dataset = ExperimentClassificationDataset(str(DATASET_DIR / "test"), Args(), augment=False, prefix="test")
    if not train_dataset.augment:
        raise AssertionError("Training augmentation is disabled")
    if val_dataset.augment or test_dataset.augment:
        raise AssertionError("Validation/test augmentation is enabled")
    if len(train_dataset) == 0 or len(val_dataset) == 0 or len(test_dataset) == 0:
        raise AssertionError("One or more experiment datasets are empty")

    if image_hashes(DATASET_DIR) != before_hashes:
        raise AssertionError("dataset_safe changed during dry-run")
    if image_hashes(BASELINE_DIR) != baseline_hashes:
        raise AssertionError("Existing baseline changed during dry-run")

    print("DRY RUN PASSED")
    print(f"Training transform enabled: {train_dataset.augment}")
    print(f"Validation transform enabled: {val_dataset.augment}")
    print(f"Test transform enabled: {test_dataset.augment}")
    print(f"Sample image: {train_image}")
    print(f"Expected output directory is new: {OUTPUT_DIR}")
    print("dataset_safe unchanged: True")
    print("Existing baseline unchanged: True")


def train() -> None:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT_DIR}")
    set_seed()
    model = YOLO(str(MODEL_PATH))
    model.train(
        data=str(DATASET_DIR),
        epochs=10,
        imgsz=224,
        batch=16,
        optimizer="auto",
        lr0=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        seed=SEED,
        deterministic=True,
        project=str(ROOT_DIR / "results"),
        name=OUTPUT_DIR.name,
        exist_ok=False,
        trainer=SpeckleReductionClassificationTrainer,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    if args.dry_run == args.train:
        parser.error("Use exactly one of --dry-run or --train")
    if args.dry_run:
        dry_run()
    else:
        train()


if __name__ == "__main__":
    main()