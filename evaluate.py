"""
Evaluate saved checkpoints on MedMNIST **test** split: AUC/ACC (MedMNIST Evaluator) + confusion matrices (single-label).

  python3 evaluate.py --body Chest
  python3 evaluate.py --body Brain
  python3 evaluate.py --all
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from medmnist import Evaluator
from sklearn.metrics import confusion_matrix, roc_auc_score

from config import BODY_PARTS, CHECKPOINT_DIR, PROJECT_ROOT
from inference import load_model
from train import DEFAULT_ROOT, get_test_loader, label_names

REPORTS_DIR = PROJECT_ROOT / "reports"


@torch.no_grad()
def collect_labels(loader) -> np.ndarray:
    ys: list[np.ndarray] = []
    for _x, y in loader:
        ys.append(y.numpy().reshape(-1))
    return np.concatenate(ys, axis=0).astype(np.int64)


@torch.no_grad()
def collect_scores(model, loader, device: torch.device, multi_label: bool) -> np.ndarray:
    model.eval()
    chunks: list[np.ndarray] = []
    for x, _y in loader:
        x = x.to(device)
        logits = model(x)
        if multi_label:
            p = torch.sigmoid(logits).cpu().numpy()
        else:
            p = F.softmax(logits, dim=1).cpu().numpy()
        chunks.append(p)
    return np.concatenate(chunks, axis=0)


def plot_confusion(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    out_path: Path,
    title: str,
    figsize: tuple[float, float] = (8, 6),
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True",
        xlabel="Predicted",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def _brain_local_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    n_classes = y_score.shape[1]
    if n_classes < 2 or len(y_true) == 0:
        return 0.0
    if len(np.unique(y_true)) < 2:
        return 0.0
    try:
        if n_classes == 2:
            return float(roc_auc_score(y_true, y_score[:, 1]))
        return float(
            roc_auc_score(
                y_true,
                y_score,
                multi_class="ovr",
                average="macro",
                labels=np.arange(n_classes),
            )
        )
    except ValueError:
        return 0.0


def write_teacher_metrics_summary() -> Path:
    """Single file with Chest + Brain metrics for coursework hand-in."""
    lines: list[str] = [
        "Test-set metrics (run: python3 evaluate.py --all)",
        "",
        "Educational demo only — not for clinical use.",
        "",
    ]
    for name in ("chest", "brain"):
        p = REPORTS_DIR / f"metrics_{name}.txt"
        if p.is_file():
            lines.append(f"--- {p.name} ---")
            lines.append(p.read_text(encoding="utf-8").strip())
            lines.append("")
    out = REPORTS_DIR / "teacher_metrics_summary.txt"
    out.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    return out


def evaluate_one(body: str, device: torch.device, batch_size: int) -> None:
    cfg = BODY_PARTS[body]
    ckpt_path = CHECKPOINT_DIR / cfg["checkpoint"]
    if not ckpt_path.is_file():
        print(f"Skip {body}: missing {ckpt_path}")
        return

    loader, multi_label, key = get_test_loader(body, DEFAULT_ROOT, batch_size)
    model, ckpt = load_model(body, device)
    y_score = collect_scores(model, loader, device, multi_label)

    if key == "brain_tumor_local":
        y_true = collect_labels(loader)
        y_pred = np.argmax(y_score, axis=1)
        acc = float((y_true == y_pred).mean())
        auc = _brain_local_auc(y_true, y_score)
        names = list(ckpt.get("label_names") or ["class_0"])
        n_cls = int(y_score.shape[1])
        print(
            f"{body} ({key})  test  AUC(macro_ovr)={auc:.4f}  ACC={acc:.4f}  "
            f"n_classes={n_cls}  (n={len(y_true)})"
        )

        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        txt_path = REPORTS_DIR / f"metrics_{body.lower()}.txt"
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(
                f"body_part={body}\nflag={key}\nn_classes={n_cls}\n"
                f"classes={','.join(names)}\nAUC={auc:.6f}\nACC={acc:.6f}\nn_test={len(y_true)}\n"
            )
        print(f"Wrote {txt_path}")

        png_path = REPORTS_DIR / f"confusion_{body.lower()}.png"
        fs = (10, 8) if len(names) > 4 else (8, 6)
        plot_confusion(
            y_true,
            y_pred,
            names,
            png_path,
            title=f"{body} local test confusion (argmax)",
            figsize=fs,
        )
        print(f"Wrote {png_path}")
        return

    evaluator = Evaluator(key, "test", root=DEFAULT_ROOT)
    metrics = evaluator.evaluate(y_score)
    print(f"{body} ({key})  test  AUC={metrics.AUC:.4f}  ACC={metrics.ACC:.4f}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    txt_path = REPORTS_DIR / f"metrics_{body.lower()}.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(f"body_part={body}\nflag={key}\nAUC={metrics.AUC:.6f}\nACC={metrics.ACC:.6f}\n")
    print(f"Wrote {txt_path}")

    if not multi_label:
        y_true = np.asarray(evaluator.labels).squeeze()
        if y_true.ndim > 1:
            y_true = np.argmax(y_true, axis=1)
        y_true = y_true.astype(np.int64)
        y_pred = np.argmax(y_score, axis=1)
        names = label_names(key)
        png_path = REPORTS_DIR / f"confusion_{body.lower()}.png"
        plot_confusion(
            y_true,
            y_pred,
            names,
            png_path,
            title=f"{body} test confusion (argmax)",
        )
        print(f"Wrote {png_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--body", type=str, choices=list(BODY_PARTS.keys()))
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    os.makedirs(DEFAULT_ROOT, exist_ok=True)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    if args.all:
        for b in BODY_PARTS:
            evaluate_one(b, device, args.batch_size)
        summary_path = write_teacher_metrics_summary()
        print(f"Wrote {summary_path}")
    elif args.body:
        evaluate_one(args.body, device, args.batch_size)
    else:
        parser.error("Pass --body Chest/Brain or --all")


if __name__ == "__main__":
    main()
