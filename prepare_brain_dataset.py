#!/usr/bin/env python3
"""
Prepare local brain MRI splits from `raw/<class_name>/` image folders.

**Binary** (2 folders): `raw/yes`, `raw/no`

**Multi-class** (typical public dataset): `raw/glioma`, `raw/meningioma`, `raw/pituitary`, `raw/no_tumor`
(or any folder names you choose — one folder per class).

Output:
  <root>/train/<class>/
  <root>/val/<class>/
  <root>/test/<class>/

Default root: data/brain_tumor
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".pgm", ".ppm"}


def list_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in VALID_EXTS])


def discover_raw_classes(raw_root: Path) -> list[str]:
    if not raw_root.is_dir():
        return []
    return sorted([p.name for p in raw_root.iterdir() if p.is_dir()])


def ensure_split_dirs(base: Path, classes: list[str]) -> None:
    for split in ("train", "val", "test"):
        for cls in classes:
            (base / split / cls).mkdir(parents=True, exist_ok=True)


def clear_split_dirs(base: Path) -> None:
    for split in ("train", "val", "test"):
        d = base / split
        if d.exists():
            shutil.rmtree(d)


def split_counts(n: int, train_ratio: float, val_ratio: float) -> tuple[int, int, int]:
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    n_test = n - n_train - n_val
    return n_train, n_val, n_test


def copy_group(files: list[Path], dest: Path) -> None:
    for i, src in enumerate(files, start=1):
        out = dest / f"{src.stem}_{i:04d}{src.suffix.lower()}"
        shutil.copy2(src, out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare train/val/test splits for local brain MRI dataset")
    parser.add_argument("--root", type=Path, default=Path("data/brain_tumor"))
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-per-class", type=int, default=10)
    args = parser.parse_args()

    root = args.root.resolve()
    raw_root = root / "raw"
    classes = discover_raw_classes(raw_root)

    if len(classes) < 2:
        raise SystemExit(
            "Need at least 2 class folders under\n"
            f"  {raw_root}\n\n"
            "Examples:\n"
            "  Binary: raw/yes, raw/no\n"
            "  Multi-class: raw/glioma, raw/meningioma, raw/pituitary, raw/no_tumor\n"
        )

    if args.train_ratio <= 0 or args.val_ratio < 0 or (args.train_ratio + args.val_ratio) >= 1:
        raise SystemExit("Invalid ratios: require train_ratio > 0, val_ratio >= 0, and train_ratio + val_ratio < 1")

    per_class: dict[str, list[Path]] = {}
    for cls in classes:
        files = list_images(raw_root / cls)
        per_class[cls] = files
        if len(files) < args.min_per_class:
            raise SystemExit(
                f"Not enough images in {raw_root / cls}: found {len(files)}, "
                f"need at least {args.min_per_class} (or lower --min-per-class)."
            )

    rng = random.Random(args.seed)
    clear_split_dirs(root)
    ensure_split_dirs(root, classes)

    for cls in classes:
        files = list(per_class[cls])
        rng.shuffle(files)
        n_train, n_val, n_test = split_counts(len(files), args.train_ratio, args.val_ratio)
        train_files = files[:n_train]
        val_files = files[n_train : n_train + n_val]
        test_files = files[n_train + n_val :]

        copy_group(train_files, root / "train" / cls)
        copy_group(val_files, root / "val" / cls)
        copy_group(test_files, root / "test" / cls)

        print(f"{cls}: train={len(train_files)} val={len(val_files)} test={len(test_files)}")

    print("\nDataset prepared successfully.")
    print(f"Root: {root}")
    print("Classes: " + ", ".join(classes))
    print("Next: python3 train.py --body Brain --epochs 15 --subset 10000")
    print("Then: python3 evaluate.py --body Brain")


if __name__ == "__main__":
    main()
