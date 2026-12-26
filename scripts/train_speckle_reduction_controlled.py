from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.datasets import ImageFolder

from ultralytics import YOLO
from ultralytics.data.augment import classify_augmentations, classify_transforms
from ultralytics.models.yolo.classify import ClassificationTrainer

try:
    from .ultrasound_augmentations import BilateralSpeckleReduction, apply_bilateral_filter_once
except ImportError:
    from ultrasound_augmentations import BilateralSpeckleReduction, apply_bilateral_filter_once


ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT_DIR / "dataset_safe"
OUTPUT_DIR = ROOT_DIR / "results" / "research_speckle_reduction_yolo11n_controlled_10epochs"
MODEL_PATH = ROOT_DIR / "yolo11n-cls.pt"
SEED = 0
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

EPOCHS = 10
IMGSZ = 224
BATCH = 16
OPTIMIZER = "AdamW"
EFFECTIVE_LR0 = 0.000909
EFFECTIVE_MOMENTUM = 0.9
WEIGHT_DECAY = 0.0005
SPECKLE_CONFIG = {
    "probability": 0.5,
    "sigma_spatial_min": 0.1,
    "sigma_spatial_max": 2.0,
    "sigma_color_min": 0.0,
    "sigma_color_max": 1.0,
}


class ExperimentClassificationDataset(Dataset):
    def __init__(self, root: str, args, augment: bool) -> None:
        self.base = ImageFolder(root=root)
        self.samples = self.base.samples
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
            transforms.transforms.insert(1, BilateralSpeckleReduction(**SPECKLE_CONFIG))
            self.torch_transforms = transforms
        else:
            self.torch_transforms = classify_transforms(size=args.imgsz)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        image_path, class_index = self.samples[index]
        image = self.base.loader(image_path)
        return {"img": self.torch_transforms(image), "cls": class_index}

    def __len__(self) -> int:
        return len(self.samples)


class ControlledClassificationTrainer(ClassificationTrainer):
    def build_dataset(self, img_path: str, mode: str = "train", batch=None):
        return ExperimentClassificationDataset(
            root=img_path,
            args=self.args,
            augment=mode == "train",
        )


def settings() -> dict[str, object]:
    return {
        "model": str(MODEL_PATH),
        "dataset": str(DATASET_DIR),
        "epochs": EPOCHS,
        "imgsz": IMGSZ,
        "batch": BATCH,
        "optimizer": OPTIMIZER,
        "lr0_effective": EFFECTIVE_LR0,
        "momentum_effective": EFFECTIVE_MOMENTUM,
        "weight_decay": WEIGHT_DECAY,
        "seed": SEED,
        "deterministic": True,
        "validation_split": "val",
        "test_evaluated_during_training": False,
        "classes": CLASS_NAMES,
        "speckle_reduction": SPECKLE_CONFIG,
        "output_directory": str(OUTPUT_DIR),
        "baseline_nominal_config": {
            "optimizer": "auto",
            "lr0": 0.01,
            "momentum": 0.937,
            "weight_decay": WEIGHT_DECAY,
        },
    }


def image_paths(folder: Path) -> list[Path]:
    return sorted(
        path for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def dataset_counts() -> dict[str, int]:
    return {split: len(image_paths(DATASET_DIR / split)) for split in ("train", "val", "test")}


def dataset_hash() -> str:
    digest = hashlib.sha256()
    for path in image_paths(DATASET_DIR):
        digest.update(str(path.relative_to(DATASET_DIR)).encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def check_dataset() -> dict[str, int]:
    counts = dataset_counts()
    for split in ("train", "val", "test"):
        split_dir = DATASET_DIR / split
        if not split_dir.is_dir() or counts[split] == 0:
            raise FileNotFoundError(f"Missing or empty dataset split: {split_dir}")
        found_classes = sorted(path.name for path in split_dir.iterdir() if path.is_dir())
        if found_classes != sorted(CLASS_NAMES):
            raise ValueError(f"Unexpected classes in {split}: {found_classes}")
    return counts


def print_safety_checks(counts: dict[str, int]) -> None:
    print("CONTROLLED EXPERIMENT SAFETY CHECKS")
    print(f"dataset path: {DATASET_DIR}")
    print(f"train images: {counts['train']}")
    print(f"val images: {counts['val']}")
    print(f"test images: {counts['test']}")
    print(f"class names: {', '.join(CLASS_NAMES)}")
    print(f"optimizer: {OPTIMIZER}")
    print(f"lr0: {EFFECTIVE_LR0}")
    print(f"momentum: {EFFECTIVE_MOMENTUM}")
    print(f"weight_decay: {WEIGHT_DECAY}")
    print(f"epochs: {EPOCHS}")
    print(f"imgsz: {IMGSZ}")
    print(f"batch: {BATCH}")
    print(f"seed: {SEED}")
    print(f"speckle probability: {SPECKLE_CONFIG['probability']}")
    print(f"output directory: {OUTPUT_DIR}")


def dry_run() -> None:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT_DIR}")
    counts = check_dataset()
    before_hash = dataset_hash()
    sample = Image.open(image_paths(DATASET_DIR / "train")[0])
    original_size = sample.size
    filtered = apply_bilateral_filter_once(sample)
    sample.close()
    if filtered.size != original_size or filtered.mode != "RGB":
        raise AssertionError("Bilateral filter did not preserve image shape and RGB mode")
    print_safety_checks(counts)
    print("training augmentation: enabled")
    print("validation augmentation: disabled")
    print("test augmentation: disabled")
    if dataset_hash() != before_hash:
        raise AssertionError("dataset_safe changed during dry run")
    print("DRY RUN PASSED; no training started")


def set_seed() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def train() -> None:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT_DIR}")
    counts = check_dataset()
    print_safety_checks(counts)
    set_seed()
    model = YOLO(str(MODEL_PATH))
    model.train(
        data=str(DATASET_DIR),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        optimizer=OPTIMIZER,
        lr0=EFFECTIVE_LR0,
        momentum=EFFECTIVE_MOMENTUM,
        weight_decay=WEIGHT_DECAY,
        seed=SEED,
        deterministic=True,
        val=True,
        split="val",
        project=str(ROOT_DIR / "results"),
        name=OUTPUT_DIR.name,
        exist_ok=False,
        trainer=ControlledClassificationTrainer,
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = settings()
    summary["image_counts"] = counts
    summary["dataset_sha256_after_training"] = dataset_hash()
    (OUTPUT_DIR / "controlled_experiment_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (OUTPUT_DIR / "augmentation_config.json").write_text(
        json.dumps(SPECKLE_CONFIG, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    if args.dry_run == args.train:
        parser.error("Use exactly one of --dry-run or --train")
    dry_run() if args.dry_run else train()


if __name__ == "__main__":
    main()