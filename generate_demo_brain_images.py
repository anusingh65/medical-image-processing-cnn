#!/usr/bin/env python3
"""
Synthetic placeholder images for the Brain pipeline only.

Not real MRI — for coursework / UI testing. Replace with real labeled data when available.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate demo images under data/brain_tumor/raw/<class>/")
    parser.add_argument("--root", type=Path, default=Path("data/brain_tumor/raw"))
    parser.add_argument(
        "--classes",
        nargs="*",
        default=["glioma", "meningioma", "pituitary", "no_tumor"],
        help="Class folder names to fill",
    )
    parser.add_argument("--count", type=int, default=15, help="Images per class (>= prepare --min-per-class)")
    parser.add_argument("--size", type=int, default=128, help="Square side length in pixels")
    args = parser.parse_args()

    root = args.root.resolve()
    for j, cls in enumerate(args.classes):
        d = root / cls
        d.mkdir(parents=True, exist_ok=True)
        seed = (hash(cls) % (2**31)) + j * 9973
        rng = np.random.default_rng(seed)
        # Slightly different color bias per class so a CNN can learn *something* (still not clinical).
        tint = np.array(
            [
                [200, 90, 90],
                [90, 140, 200],
                [120, 200, 120],
                [160, 160, 180],
            ][j % 4],
            dtype=np.float32,
        )
        for i in range(args.count):
            noise = rng.uniform(0, 55, size=(args.size, args.size, 3))
            img = np.clip(noise + tint, 0, 255).astype(np.uint8)
            # Soft "blob" so it is not pure noise
            yy, xx = np.ogrid[: args.size, : args.size]
            cx, cy = rng.uniform(40, max(41.0, args.size - 40), size=2)
            r = rng.uniform(15, 35)
            blob = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r**2))
            img = np.clip(img.astype(np.float32) * (0.65 + 0.35 * blob[..., None]), 0, 255).astype(np.uint8)
            Image.fromarray(img).save(d / f"demo_{i:03d}.png")

    print(f"Wrote ~{args.count} PNGs per class under:\n  {root}")
    print("Next: python3 prepare_brain_dataset.py --min-per-class 10")


if __name__ == "__main__":
    main()
