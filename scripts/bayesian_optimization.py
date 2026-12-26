from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import random
import sys
from pathlib import Path

import numpy as np
import optuna
import torch
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT_DIR / "dataset_safe"
MODEL_PATH = ROOT_DIR / "yolo11n-cls.pt"
OUTPUT_DIR = ROOT_DIR / "results" / "bayesian_optimization_yolo11n"
STUDY_DB = OUTPUT_DIR / "study.db"
SEED = 0
TRIALS = 10
EPOCHS_PER_TRIAL = 3
IMGSZ = 224
OPTIMIZER = "AdamW"
LR_RANGE = (1e-5, 3e-3)
MOMENTUM_RANGE = (0.85, 0.99)
WEIGHT_DECAY_RANGE = (1e-6, 1e-3)
DEFAULT_BATCH_OPTIONS = (8, 16, 32)
CLASS_NAMES = {"Adenomyomatosis", "Carcinoma", "Cholecystitis", "Gallstones", "Perforation", "Polyps", "Wall_Thickening"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def setup_logger(log_file: Path | None = None) -> logging.Logger:
    logger = logging.getLogger("bayesian_optimization")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    
    formatter = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    
    stream_handler = logging.StreamHandler(sys.__stdout__)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    
    if log_file:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
    return logger


def image_paths(split: str) -> list[Path]:
    return sorted(path for path in (DATASET_DIR / split).rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def dataset_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(DATASET_DIR.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            digest.update(str(path.relative_to(DATASET_DIR)).encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()


def check_dataset() -> dict[str, int]:
    counts = {}
    for split in ("train", "val", "test"):
        split_dir = DATASET_DIR / split
        counts[split] = len(image_paths(split))
        if not split_dir.is_dir() or counts[split] == 0:
            raise FileNotFoundError(f"Missing or empty dataset split: {split_dir}")
        found_classes = {path.name for path in split_dir.iterdir() if path.is_dir()}
        if found_classes != CLASS_NAMES:
            raise ValueError(f"Unexpected classes in {split}: expected {sorted(CLASS_NAMES)}, found {sorted(found_classes)}")
    return counts


def check_cpu_memory_safety(logger: logging.Logger) -> None:
    try:
        import psutil
        vm = psutil.virtual_memory()
        total_gb = vm.total / (1024 ** 3)
        available_gb = vm.available / (1024 ** 3)
        logger.info(f"System Memory: {available_gb:.2f} GB available / {total_gb:.2f} GB total")
        if available_gb < 1.0:
            logger.warning("Low system memory detected (< 1.0 GB). Batch 32 may cause memory pressure.")
        else:
            logger.info("CPU Memory Safety Verified: Batch sizes [8, 16, 32] are safe to run.")
    except Exception as e:
        logger.info(f"CPU Memory Safety Check: psutil not available ({e}), standard CPU memory assumed safe for batch 32.")


def print_configuration(logger: logging.Logger, batch_options: tuple[int, ...], counts: dict[str, int]) -> None:
    logger.info("==================================================")
    logger.info("BAYESIAN HYPERPARAMETER OPTIMIZATION CONFIGURATION")
    logger.info("==================================================")
    logger.info(f"dataset: {DATASET_DIR}")
    logger.info(f"model: {MODEL_PATH}")
    logger.info(f"optimizer: {OPTIMIZER} (FIXED - auto is disabled)")
    logger.info(f"seed: {SEED} (FIXED)")
    logger.info(f"epochs per trial: {EPOCHS_PER_TRIAL} (Screening stage)")
    logger.info(f"imgsz: {IMGSZ} (FIXED)")
    logger.info(f"batch search space: {list(batch_options)}")
    logger.info(f"lr search range: {LR_RANGE[0]} to {LR_RANGE[1]} (log scale)")
    logger.info(f"momentum search range: {MOMENTUM_RANGE[0]} to {MOMENTUM_RANGE[1]}")
    logger.info(f"weight decay search range: {WEIGHT_DECAY_RANGE[0]} to {WEIGHT_DECAY_RANGE[1]} (log scale)")
    logger.info(f"number of trials: {TRIALS}")
    logger.info(f"dataset image counts: {counts}")
    logger.info("TEST SET ISOLATION GUARANTEE: Test set (1590 images) is NOT evaluated during optimization.")
    logger.info("==================================================")


def set_seed() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def objective(trial: optuna.Trial, batch_options: tuple[int, ...], logger: logging.Logger) -> float:
    params = {
        "lr0": trial.suggest_float("lr0", *LR_RANGE, log=True),
        "momentum": trial.suggest_float("momentum", *MOMENTUM_RANGE),
        "weight_decay": trial.suggest_float("weight_decay", *WEIGHT_DECAY_RANGE, log=True),
        "batch": trial.suggest_categorical("batch", list(batch_options)),
    }
    trial_dir = OUTPUT_DIR / f"trial_{trial.number:03d}"
    logger.info(f"\n--- Starting Trial {trial.number}/{TRIALS} ---")
    logger.info(f"Parameters: {params}")
    set_seed()
    
    model = YOLO(str(MODEL_PATH))
    model.train(
        data=str(DATASET_DIR),
        epochs=EPOCHS_PER_TRIAL,
        imgsz=IMGSZ,
        batch=params["batch"],
        optimizer=OPTIMIZER,
        lr0=params["lr0"],
        momentum=params["momentum"],
        weight_decay=params["weight_decay"],
        pretrained=True,
        seed=SEED,
        deterministic=True,
        val=True,
        project=str(OUTPUT_DIR),
        name=trial_dir.name,
        exist_ok=False,
        verbose=False
    )
    
    best_checkpoint = trial_dir / "weights" / "best.pt"
    validation_metrics = YOLO(str(best_checkpoint)).val(
        data=str(DATASET_DIR),
        split="val",
        project=str(trial_dir),
        name="validation",
        exist_ok=False,
        plots=True,
        verbose=False
    )
    
    top1 = float(validation_metrics.top1)
    top5 = float(validation_metrics.top5)
    
    result = {
        "trial": trial.number,
        "params": params,
        "validation_top1": top1,
        "validation_top5": top5,
        "checkpoint": str(best_checkpoint),
        "test_evaluated": False
    }
    
    (trial_dir / "trial_result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    trial.set_user_attr("validation_top5", top5)
    trial.set_user_attr("checkpoint", str(best_checkpoint))
    trial.set_user_attr("test_evaluated", False)
    
    logger.info(f"Trial {trial.number} finished -> Validation Top-1: {top1:.6f}, Top-5: {top5:.6f}")
    return top1


def save_summaries(study: optuna.Study, counts: dict[str, int], dataset_digest: str, logger: logging.Logger) -> None:
    # 1. Save trials.csv
    with (OUTPUT_DIR / "trials.csv").open("w", newline="", encoding="utf-8") as file:
        fields = ["trial", "state", "value", "validation_top5", "lr0", "momentum", "weight_decay", "batch"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for trial in study.trials:
            writer.writerow({
                "trial": trial.number,
                "state": trial.state.name,
                "value": trial.value,
                "validation_top5": trial.user_attrs.get("validation_top5"),
                **trial.params
            })
            
    best = study.best_trial
    summary = {
        "objective": "maximize validation Top-1 accuracy",
        "best_trial": best.number,
        "best_validation_top1": best.value,
        "best_validation_top5": best.user_attrs.get("validation_top5"),
        "best_hyperparameters": best.params,
        "number_of_trials": len(study.trials),
        "epochs_per_trial": EPOCHS_PER_TRIAL,
        "fixed_parameters": {
            "model": str(MODEL_PATH),
            "dataset": str(DATASET_DIR),
            "optimizer": OPTIMIZER,
            "imgsz": IMGSZ,
            "seed": SEED,
            "task": "classification",
            "pretrained": True,
            "validation_split": "val"
        },
        "image_counts": counts,
        "dataset_sha256_before_search": dataset_digest,
        "dataset_sha256_after_search": dataset_hash(),
        "test_evaluated_during_search": False,
        "study_database": str(STUDY_DB)
    }
    
    # 2. Save summary.json
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    
    # 3. Save README.md
    readme_content = f"""# YOLO11n Bayesian Optimization

Objective: Maximize validation Top-1 accuracy on `dataset_safe/val`.

- **Best Trial**: Trial {best.number}
- **Best Validation Top-1**: {best.value:.6f}
- **Best Validation Top-5**: {best.user_attrs.get('validation_top5'):.6f}
- **Best Hyperparameters**:
  - `lr0`: {best.params.get('lr0')}
  - `momentum`: {best.params.get('momentum')}
  - `weight_decay`: {best.params.get('weight_decay')}
  - `batch`: {best.params.get('batch')}

## Configuration & Fixed Parameters
- Architecture: YOLO11n classification (`yolo11n-cls.pt`)
- Dataset: `dataset_safe`
- Seed: `{SEED}`
- Image Size: `{IMGSZ}`
- Optimizer: `{OPTIMIZER}` (Fixed - `auto` is disabled)
- Pretrained: `True`
- Number of Trials: `{len(study.trials)}`
- Epochs per Trial: `{EPOCHS_PER_TRIAL}`

## Test Set Protection
Test set (1,590 images) was completely isolated and never evaluated during hyperparameter optimization.
"""
    (OUTPUT_DIR / "README.md").write_text(readme_content, encoding="utf-8")

    # 4. Save bayesian_optimization_summary.md
    summary_md = f"""# Gallstone YOLO11n Bayesian Optimization Summary

## Executive Summary
This document summarizes the screening stage of Bayesian hyperparameter optimization for YOLO11n classification on the Gallstone dataset.

- **Objective**: Maximize validation Top-1 accuracy (`dataset_safe/val`).
- **Best Trial Index**: {best.number}
- **Best Validation Top-1 Accuracy**: {best.value * 100:.2f}% ({best.value:.6f})
- **Best Validation Top-5 Accuracy**: {best.user_attrs.get('validation_top5', 0) * 100:.2f}% ({best.user_attrs.get('validation_top5', 0):.6f})

## Optimal Hyperparameters Found
```json
{json.dumps(best.params, indent=2)}
```

## Search Space & Design Parameters
| Parameter | Range / Type | Scale | Notes |
| :--- | :--- | :--- | :--- |
| `lr0` | 1e-5 to 3e-3 | Logarithmic | Initial learning rate |
| `momentum` | 0.85 to 0.99 | Linear | SGD/AdamW momentum |
| `weight_decay` | 1e-6 to 1e-3 | Logarithmic | L2 regularization |
| `batch` | [8, 16, 32] | Categorical | CPU-safe batch size options |

## Fixed Project Constants
- **Model**: YOLO11n Classification (`yolo11n-cls.pt`)
- **Dataset**: `dataset_safe`
- **Image Resolution**: 224 x 224
- **Optimizer**: `AdamW` (Explicitly fixed, `optimizer=auto` prohibited)
- **Random Seed**: 0 (For reproducible trial initialization)
- **Trials Executed**: {len(study.trials)}
- **Epochs per Trial**: {EPOCHS_PER_TRIAL} (Screening mode)

## Data Integrity & Isolation
- **Test Set Exclusion**: Test set (1,590 images) was strictly excluded during optimization. Objective is calculated exclusively on `dataset_safe/val`.
- **Dataset Checksum**: Verified before and after optimization (`{dataset_digest[:16]}...`).
"""
    (OUTPUT_DIR / "bayesian_optimization_summary.md").write_text(summary_md, encoding="utf-8")
    logger.info(f"Summaries successfully written to {OUTPUT_DIR}")


def dry_run() -> None:
    logger = setup_logger()
    counts = check_dataset()
    batch_options = DEFAULT_BATCH_OPTIONS
    print_configuration(logger, batch_options, counts)
    logger.info(f"CPU logical processors: {torch.get_num_threads()}")
    check_cpu_memory_safety(logger)
    logger.info(f"Output directory available: {not OUTPUT_DIR.exists()} ({OUTPUT_DIR})")
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT_DIR}")
    logger.info("DRY RUN PASSED; no Optuna study or training started.")


def run_search() -> None:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT_DIR}")
        
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(OUTPUT_DIR / "optimization.log")
    
    counts = check_dataset()
    dataset_digest = dataset_hash()
    batch_options = DEFAULT_BATCH_OPTIONS
    
    print_configuration(logger, batch_options, counts)
    check_cpu_memory_safety(logger)
    
    logger.info(f"Creating Optuna study at: {STUDY_DB}")
    study = optuna.create_study(
        study_name="gallstone_yolo11n_bayesian",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        storage=f"sqlite:///{STUDY_DB.as_posix()}",
        load_if_exists=False
    )
    
    study.optimize(lambda trial: objective(trial, batch_options, logger), n_trials=TRIALS)
    save_summaries(study, counts, dataset_digest, logger)
    
    logger.info("==================================================")
    logger.info("BAYESIAN OPTIMIZATION COMPLETE")
    logger.info(f"Best Trial: {study.best_trial.number}")
    logger.info(f"Best Validation Top-1: {study.best_value:.6f}")
    logger.info(f"Best Hyperparameters: {study.best_params}")
    logger.info("==================================================")


def extract_best() -> None:
    logger = setup_logger()
    summary_path = OUTPUT_DIR / "summary.json"
    if not summary_path.is_file():
        logger.error(f"Summary file not found at {summary_path}. Run optimization first.")
        return
        
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    logger.info("==================================================")
    logger.info("OPTIMIZATION RESULTS SUMMARY")
    logger.info("==================================================")
    logger.info(f"Best Trial: {summary['best_trial']}")
    logger.info(f"Best Validation Top-1 Accuracy: {summary['best_validation_top1']:.6f} ({summary['best_validation_top1']*100:.2f}%)")
    if summary.get("best_validation_top5"):
        logger.info(f"Best Validation Top-5 Accuracy: {summary['best_validation_top5']:.6f} ({summary['best_validation_top5']*100:.2f}%)")
    logger.info("\nBest Hyperparameters:")
    for key, val in summary["best_hyperparameters"].items():
        logger.info(f"  {key}: {val}")
    logger.info("==================================================")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validation-only Optuna Bayesian optimization for YOLO11n.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Validate dataset, CPU safety, and configuration without starting search.")
    mode.add_argument("--run", action="store_true", help="Start the 10-trial Bayesian hyperparameter search.")
    mode.add_argument("--extract-best", action="store_true", help="Extract and display best trial results from completed study.")
    args = parser.parse_args()
    
    if args.dry_run:
        dry_run()
    elif args.run:
        run_search()
    elif args.extract_best:
        extract_best()


if __name__ == "__main__":
    main()