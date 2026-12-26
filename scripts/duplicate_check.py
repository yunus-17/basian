"""
Duplicate and leakage checker for image classification datasets.

Checks performed:
1) Exact duplicates across train/valid/test using SHA256 file hash.
2) Optional visual-duplicate candidates across splits using perceptual dHash.

Usage examples:
    python scripts/duplicate_check.py
    python scripts/duplicate_check.py --dataset D:\\Gallstone_YOLO11_Project\\dataset
    python scripts/duplicate_check.py --near-threshold 2
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class ImageRecord:
    split: str
    class_name: str
    path: Path
    sha256: str
    dhash: Optional[int]


def parse_args() -> argparse.Namespace:
    default_dataset = Path(__file__).resolve().parents[1] / "dataset_safe"
    default_report_dir = Path(__file__).resolve().parents[1] / "results" / "diagnostics"

    parser = argparse.ArgumentParser(description="Check dataset leakage across train/val/test splits.")
    parser.add_argument("--dataset", type=Path, default=default_dataset, help="Path to dataset root")
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=default_report_dir,
        help="Folder where CSV reports are saved",
    )
    parser.add_argument(
        "--near-threshold",
        type=int,
        default=0,
        help="Hamming distance threshold for visual duplicate candidates (0 disables near-match scan).",
    )
    parser.add_argument(
        "--max-near-pairs",
        type=int,
        default=30000,
        help="Safety cap for the number of near-duplicate pairs written.",
    )
    return parser.parse_args()


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def iter_split_images(dataset_root: Path) -> Iterable[Tuple[str, str, Path]]:
    for split in SPLITS:
        split_dir = dataset_root / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Missing split folder: {split_dir}")

        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            class_name = class_dir.name
            for path in class_dir.rglob("*"):
                if path.is_file() and is_image(path):
                    yield split, class_name, path


def file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def compute_dhash_64(path: Path) -> Optional[int]:
    try:
        from PIL import Image
    except Exception:
        return None

    try:
        with Image.open(path) as img:
            img = img.convert("L").resize((9, 8))
            pixels = list(img.getdata())
    except Exception:
        return None

    # Compare adjacent pixels row-wise to produce 64-bit dHash.
    bits = 0
    bit_index = 0
    for row in range(8):
        row_start = row * 9
        for col in range(8):
            left_val = pixels[row_start + col]
            right_val = pixels[row_start + col + 1]
            if left_val > right_val:
                bits |= 1 << bit_index
            bit_index += 1
    return bits


def hamming_distance_64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def scan_dataset(dataset_root: Path) -> List[ImageRecord]:
    records: List[ImageRecord] = []
    for split, class_name, path in iter_split_images(dataset_root):
        sha = file_sha256(path)
        dh = compute_dhash_64(path)
        records.append(ImageRecord(split=split, class_name=class_name, path=path, sha256=sha, dhash=dh))
    return records


def find_exact_cross_split_duplicates(records: List[ImageRecord]) -> List[List[ImageRecord]]:
    by_sha: Dict[str, List[ImageRecord]] = defaultdict(list)
    for rec in records:
        by_sha[rec.sha256].append(rec)

    groups: List[List[ImageRecord]] = []
    for group in by_sha.values():
        split_set = {g.split for g in group}
        if len(group) > 1 and len(split_set) > 1:
            groups.append(group)
    return groups


def find_visual_duplicate_candidates(
    records: List[ImageRecord],
    near_threshold: int,
    max_pairs: int,
) -> List[Tuple[ImageRecord, ImageRecord, int]]:
    if near_threshold <= 0:
        return []

    valid_records = [r for r in records if r.dhash is not None]
    if not valid_records:
        return []

    # Prefix bucketing limits pair checks while retaining most similar hashes.
    buckets: Dict[int, List[ImageRecord]] = defaultdict(list)
    for rec in valid_records:
        key = rec.dhash >> 48
        buckets[key].append(rec)

    results: List[Tuple[ImageRecord, ImageRecord, int]] = []
    for bucket_records in buckets.values():
        if len(bucket_records) < 2:
            continue
        for a, b in itertools.combinations(bucket_records, 2):
            if a.split == b.split:
                continue
            if a.sha256 == b.sha256:
                continue
            dist = hamming_distance_64(a.dhash, b.dhash)  # type: ignore[arg-type]
            if dist <= near_threshold:
                results.append((a, b, dist))
                if len(results) >= max_pairs:
                    return results
    return results


def write_exact_report(path: Path, groups: List[List[ImageRecord]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["group_id", "sha256", "split", "class", "image_path"])
        for idx, group in enumerate(groups, start=1):
            sha = group[0].sha256
            for rec in group:
                writer.writerow([idx, sha, rec.split, rec.class_name, str(rec.path)])


def write_near_report(path: Path, pairs: List[Tuple[ImageRecord, ImageRecord, int]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "split_a",
                "class_a",
                "path_a",
                "split_b",
                "class_b",
                "path_b",
                "hamming_distance",
            ]
        )
        for a, b, dist in pairs:
            writer.writerow([a.split, a.class_name, str(a.path), b.split, b.class_name, str(b.path), dist])


def print_dataset_summary(records: List[ImageRecord]) -> None:
    split_counts = defaultdict(int)
    class_counts = defaultdict(int)
    for rec in records:
        split_counts[rec.split] += 1
        class_counts[(rec.split, rec.class_name)] += 1

    print("\n[Dataset Summary]")
    total = sum(split_counts.values())
    print(f"Total images scanned: {total}")
    for split in SPLITS:
        print(f"  {split}: {split_counts[split]}")


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset.resolve()
    report_dir = args.report_dir.resolve()
    report_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Duplicate / Leakage Check")
    print("=" * 70)
    print(f"Dataset root : {dataset_root}")
    print(f"Report folder: {report_dir}")
    print(f"Near threshold: {args.near_threshold}")

    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset folder not found: {dataset_root}")

    records = scan_dataset(dataset_root)
    print_dataset_summary(records)

    exact_groups = find_exact_cross_split_duplicates(records)
    exact_report = report_dir / "exact_cross_split_duplicates.csv"
    write_exact_report(exact_report, exact_groups)

    print("\n[Exact Duplicate Check]")
    print(f"Cross-split duplicate groups: {len(exact_groups)}")
    if exact_groups:
        total_rows = sum(len(g) for g in exact_groups)
        print(f"Total images involved: {total_rows}")
        print(f"Details saved to: {exact_report}")
    else:
        print("No exact duplicate files found across train/valid/test.")

    near_pairs = find_visual_duplicate_candidates(records, args.near_threshold, args.max_near_pairs)
    near_report = report_dir / "near_cross_split_candidates.csv"
    write_near_report(near_report, near_pairs)

    print("\n[Visual Duplicate Candidate Check]")
    if args.near_threshold <= 0:
        print("Skipped (set --near-threshold >= 1 to enable).")
    else:
        print(f"Cross-split candidate pairs found: {len(near_pairs)}")
        print(f"Details saved to: {near_report}")
        print("Note: visual candidates are not guaranteed leakage; they need manual review.")

    print("\nDone.")


if __name__ == "__main__":
    main()
