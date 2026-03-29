"""Plot training/validation loss from CSV written by train.py."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import BODY_PARTS, CHECKPOINT_DIR, PROJECT_ROOT

REPORTS_DIR = PROJECT_ROOT / "reports"


def plot_csv(csv_path: Path, out_png: Path) -> None:
    df = pd.read_csv(csv_path)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(df["epoch"], df["train_loss"], label="train_loss", marker="o")
    ax.plot(df["epoch"], df["val_loss"], label="val_loss", marker="s")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(csv_path.stem)
    ax.legend()
    ax.grid(True, alpha=0.3)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"Saved {out_png}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--body", type=str, choices=list(BODY_PARTS.keys()))
    p.add_argument("--all", action="store_true")
    args = p.parse_args()

    log_dir = CHECKPOINT_DIR / "logs"
    if args.all:
        for cfg in BODY_PARTS.values():
            stem = Path(cfg["checkpoint"]).stem
            c = log_dir / f"{stem}_history.csv"
            if c.is_file():
                plot_csv(c, REPORTS_DIR / f"training_curve_{stem}.png")
    elif args.body:
        cfg = BODY_PARTS[args.body]
        stem = Path(cfg["checkpoint"]).stem
        c = log_dir / f"{stem}_history.csv"
        if not c.is_file():
            raise SystemExit(f"Missing {c} — run train.py first.")
        plot_csv(c, REPORTS_DIR / f"training_curve_{args.body.lower()}.png")
    else:
        p.error("Use --body Chest/Brain or --all")


if __name__ == "__main__":
    main()
