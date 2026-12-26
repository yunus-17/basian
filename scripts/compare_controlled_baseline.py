from __future__ import annotations

import json
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
SUMMARY = ROOT_DIR / "results" / "research_speckle_reduction_yolo11n_controlled_10epochs" / "test_summary.json"
BASELINE_TOP1 = 0.489937
BASELINE_TOP5 = 0.977987


def change(value: float, baseline: float) -> tuple[float, float]:
    absolute = value - baseline
    relative = absolute / baseline
    return absolute, relative


def main() -> None:
    result = json.loads(SUMMARY.read_text(encoding="utf-8"))
    top1_absolute, top1_relative = change(result["top1_accuracy"], BASELINE_TOP1)
    top5_absolute, top5_relative = change(result["top5_accuracy"], BASELINE_TOP5)
    print(f"Controlled Top-1: {result['top1_accuracy']:.6f}")
    print(f"Top-1 absolute change: {top1_absolute:+.6f}")
    print(f"Top-1 relative change: {top1_relative:+.2%}")
    print(f"Controlled Top-5: {result['top5_accuracy']:.6f}")
    print(f"Top-5 absolute change: {top5_absolute:+.6f}")
    print(f"Top-5 relative change: {top5_relative:+.2%}")


if __name__ == "__main__":
    main()