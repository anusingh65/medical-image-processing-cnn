"""
Local datasets for the project (non-MedMNIST).

Brain MRI route uses ImageFolder under `data/brain_tumor/`:

**Binary** (2 folders), e.g. `train/yes`, `train/no`, or flat `yes/`, `no/`.

**Multi-class** (3+ folders), e.g. `train/glioma`, `train/meningioma`, `train/pituitary`,
`train/no_tumor` (common public dataset layout).

Layouts:

  data/brain_tumor/
    train/<class_a>, train/<class_b>, ...
    val/...   (optional)
    test/...  (optional)

OR (single pool, auto-split):

  data/brain_tumor/<class_a>/
  data/brain_tumor/<class_b>/
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset
from torchvision.datasets import ImageFolder


@dataclass(frozen=True)
class TumorSplits:
    train: torch.utils.data.Dataset
    val: torch.utils.data.Dataset
    test: torch.utils.data.Dataset


def _seeded_split_indices(n: int, seed: int = 42) -> tuple[list[int], list[int], list[int]]:
    rng = np.random.default_rng(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_train = int(0.8 * n)
    n_val = int(0.1 * n)
    train_idx = idx[:n_train].tolist()
    val_idx = idx[n_train : n_train + n_val].tolist()
    test_idx = idx[n_train + n_val :].tolist()
    return train_idx, val_idx, test_idx


def load_brain_tumor_splits(root: Path, transform) -> TumorSplits:
    """
    Load train/val/test for the Brain route (binary or multi-class folder layout).
    Class names are folder names under `train/` (or top-level if no `train/`).
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(
            "Brain dataset folder not found.\n\n"
            f"Expected under:\n  {root}\n\n"
            "Option A (recommended):\n"
            "  data/brain_tumor/train/<class_name>/   (one folder per class)\n"
            "  data/brain_tumor/val/<class_name>/     (optional)\n"
            "  data/brain_tumor/test/<class_name>/    (optional)\n\n"
            "Option B (simple — auto split):\n"
            "  data/brain_tumor/<class_name>/\n"
        )
    if root.is_dir():
        has_any_subdir = any(p.is_dir() for p in root.iterdir())
        if not has_any_subdir:
            raise FileNotFoundError(
                "Brain dataset folder is empty (no class folders found).\n\n"
                f"Add subfolders under:\n  {root}\n\n"
                "Examples:\n"
                "  - Binary: train/yes, train/no\n"
                "  - Multi-class: train/glioma, train/meningioma, train/pituitary, train/no_tumor\n"
            )

    split_train = root / "train"
    split_val = root / "val"
    split_test = root / "test"

    if split_train.is_dir():
        train_ds = ImageFolder(str(split_train), transform=transform)
        if len(train_ds.classes) < 2:
            raise RuntimeError(
                f"Need at least 2 classes in {split_train}, found: {train_ds.classes}. "
                "Add one subfolder per class (e.g. glioma/, meningioma/, ...)."
            )
        if split_val.is_dir() and split_test.is_dir():
            val_ds = ImageFolder(str(split_val), transform=transform)
            test_ds = ImageFolder(str(split_test), transform=transform)
            return TumorSplits(train=train_ds, val=val_ds, test=test_ds)

        tr, va, te = _seeded_split_indices(len(train_ds), seed=42)
        return TumorSplits(
            train=Subset(train_ds, tr),
            val=Subset(train_ds, va),
            test=Subset(train_ds, te),
        )

    flat_ds = ImageFolder(str(root), transform=transform)
    if len(flat_ds.classes) < 2:
        raise RuntimeError(
            f"Need at least 2 classes under {root}, found: {flat_ds.classes}. "
            "Add one subfolder per class."
        )
    tr, va, te = _seeded_split_indices(len(flat_ds), seed=42)
    return TumorSplits(
        train=Subset(flat_ds, tr),
        val=Subset(flat_ds, va),
        test=Subset(flat_ds, te),
    )


def dataset_class_names(train_ds: torch.utils.data.Dataset) -> list[str]:
    """Class names from ImageFolder or Subset(ImageFolder)."""
    if isinstance(train_ds, Subset):
        return list(train_ds.dataset.classes)
    return list(train_ds.classes)
