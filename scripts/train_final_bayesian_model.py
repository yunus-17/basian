from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = ROOT_DIR / "dataset_safe"
MODEL_PATH = ROOT_DIR / "yolo11n-cls.pt"
BAYESIAN_SUMMARY = ROOT_DIR / "results" / "bayesian_optimization_yolo11n" / "summary.json"
OUTPUT_DIR = ROOT_DIR / "results" / "final_bayesian_yolo11n_10epochs"
SEED = 0
IMGSZ = 224
EPOCHS = 10
OPTIMIZER = "AdamW"


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("train_final_bayesian")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    formatter = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    handler = logging.StreamHandler(sys.__stdout__)
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    return logger


def main() -> None:
    parser = argparse.ArgumentParser(description="Train final YOLO11n model using best Bayesian hyperparameters.")
    parser.add_argument("--lr0", type=float, help="Override learning rate")
    parser.add_argument("--momentum", type=float, help="Override momentum")
    parser.add_argument("--weight-decay", type=float, help="Override weight decay")
    parser.add_argument("--batch", type=int, help="Override batch size")
    args = parser.parse_args()

    logger = setup_logger()

    # Load best params from Bayesian optimization if available
    if BAYESIAN_SUMMARY.is_file():
        summary = json.loads(BAYESIAN_SUMMARY.read_text(encoding="utf-8"))
        best_params = summary.get("best_hyperparameters", {})
        logger.info(f"Loaded best hyperparameters from {BAYESIAN_SUMMARY}")
    else:
        best_params = {}
        logger.warning(f"Bayesian summary not found at {BAYESIAN_SUMMARY}. Using defaults/overrides.")

    lr0 = args.lr0 if args.lr0 is not None else best_params.get("lr0", 0.000909)
    momentum = args.momentum if args.momentum is not None else best_params.get("momentum", 0.9)
    weight_decay = args.weight_decay if args.weight_decay is not None else best_params.get("weight_decay", 0.0005)
    batch = args.batch if args.batch is not None else best_params.get("batch", 16)

    logger.info("==================================================")
    logger.info("FINAL MODEL TRAINING (BAYESIAN OPTIMIZED CONFIG)")
    logger.info("==================================================")
    logger.info(f"Model: {MODEL_PATH}")
    logger.info(f"Dataset: {DATASET_DIR}")
    logger.info(f"Epochs: {EPOCHS}")
    logger.info(f"Image Size: {IMGSZ}")
    logger.info(f"Optimizer: {OPTIMIZER}")
    logger.info(f"Seed: {SEED}")
    logger.info(f"Hyperparameters: lr0={lr0}, momentum={momentum}, weight_decay={weight_decay}, batch={batch}")
    logger.info("==================================================")

    model = YOLO(str(MODEL_PATH))

    start_time = time.time()
    model.train(
        data=str(DATASET_DIR),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=batch,
        optimizer=OPTIMIZER,
        lr0=lr0,
        momentum=momentum,
        weight_decay=weight_decay,
        pretrained=True,
        seed=SEED,
        deterministic=True,
        project=str(OUTPUT_DIR.parent),
        name=OUTPUT_DIR.name,
        exist_ok=True,
        verbose=True,
    )
    elapsed_minutes = (time.time() - start_time) / 60.0

    best_checkpoint = OUTPUT_DIR / "weights" / "best.pt"
    logger.info(f"\nTraining completed in {elapsed_minutes:.2f} minutes.")
    logger.info(f"Best Model Checkpoint: {best_checkpoint}")


if __name__ == "__main__":
    main()
