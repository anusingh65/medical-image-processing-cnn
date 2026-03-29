"""
Train CNN checkpoints for MedMNIST routes.

This project scope is only:
  - Chest (PneumoniaMNIST: normal vs pneumonia)
  - Brain (local ImageFolder: binary or multi-class brain MRI slices)

Examples:
  python3 train.py --body Chest --epochs 3 --subset 10000
  python3 train.py --body Brain --epochs 10 --subset 10000
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import csv

import numpy as np
import torch
import torch.nn as nn
from medmnist import INFO
from medmnist.dataset import PneumoniaMNIST
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from config import BODY_PARTS, CHECKPOINT_DIR
from models_net import Small3DCNN, build_resnet2d
from datasets_local import dataset_class_names, load_brain_tumor_splits

DEFAULT_ROOT = os.path.expanduser("~/.medmnist")


def should_download(root: str, flag: str, size_flag: str = "") -> bool:
    """Only fetch from Zenodo when the npz file is not already on disk."""
    return not os.path.isfile(os.path.join(root, f"{flag}{size_flag}.npz"))


def label_names(dataset_key: str) -> list[str]:
    lab = INFO[dataset_key]["label"]
    return [lab[str(i)] for i in range(len(lab))]


def train_loop(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    multi_label: bool,
) -> float:
    model.train()
    total_loss = 0.0
    n = 0
    for x, y in loader:
        x = x.to(device)
        if multi_label:
            y = y.to(device).float()
        else:
            y = y.to(device).long().view(-1)
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * x.size(0)
        n += x.size(0)
    return total_loss / max(n, 1)


@torch.no_grad()
def eval_loop(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    multi_label: bool,
) -> float:
    model.eval()
    total_loss = 0.0
    n = 0
    for x, y in loader:
        x = x.to(device)
        if multi_label:
            y = y.to(device).float()
        else:
            y = y.to(device).long().view(-1)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += loss.item() * x.size(0)
        n += x.size(0)
    return total_loss / max(n, 1)


def build_loaders_chest(root: str, batch_size: int):
    tfm = transforms.Compose([transforms.ToTensor()])
    dl = should_download(root, PneumoniaMNIST.flag)
    train_ds = PneumoniaMNIST(split="train", download=dl, root=root, as_rgb=False, transform=tfm)
    val_ds = PneumoniaMNIST(split="val", download=dl, root=root, as_rgb=False, transform=tfm)
    return train_ds, val_ds


def build_loaders_3d(root: str, batch_size: int, cls):
    tfm = transforms.Lambda(lambda a: torch.from_numpy(np.asarray(a, dtype=np.float32)))
    dl = should_download(root, cls.flag)
    train_ds = cls(split="train", download=dl, root=root, as_rgb=False, transform=tfm)
    val_ds = cls(split="val", download=dl, root=root, as_rgb=False, transform=tfm)
    return train_ds, val_ds


def build_loaders_brain_tumor(batch_size: int):
    # Typical ImageNet-style input for ResNet
    tfm = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ]
    )
    root = Path(__file__).resolve().parent / "data" / "brain_tumor"
    splits = load_brain_tumor_splits(root, transform=tfm)
    return splits.train, splits.val


def get_test_loader(body_part: str, root: str, batch_size: int) -> tuple[DataLoader, bool, str]:
    """Test split DataLoader and (multi_label flag, dataset key). Used by evaluate.py."""
    cfg = BODY_PARTS[body_part]
    key = cfg["dataset"]
    multi_label = cfg["multi_label"]

    if key == "pneumoniamnist":
        tfm = transforms.Compose([transforms.ToTensor()])
        dl = should_download(root, PneumoniaMNIST.flag)
        ds = PneumoniaMNIST(split="test", download=dl, root=root, as_rgb=False, transform=tfm)
    elif key == "brain_tumor_local":
        tfm = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
            ]
        )
        local_root = Path(__file__).resolve().parent / "data" / "brain_tumor"
        splits = load_brain_tumor_splits(local_root, transform=tfm)
        ds = splits.test
    else:
        raise ValueError(key)

    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=False)
    return loader, multi_label, key


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--body", type=str, required=True, choices=list(BODY_PARTS.keys()))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument(
        "--subset",
        type=int,
        default=0,
        help=(
            "Effective number of training samples per epoch. "
            "If N < dataset_size, we take first N samples; if N > dataset_size, we repeat samples."
        ),
    )
    args = parser.parse_args()

    os.makedirs(DEFAULT_ROOT, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    cfg = BODY_PARTS[args.body]
    key = cfg["dataset"]
    multi_label = cfg["multi_label"]
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    if key == "pneumoniamnist":
        info = INFO[key]
        train_ds, val_ds = build_loaders_chest(DEFAULT_ROOT, args.batch_size)
        n_classes = len(info["label"])
        n_ch = 1
        model = build_resnet2d(n_classes, n_ch, multi_label=False).to(device)
        criterion = nn.CrossEntropyLoss()
    elif key == "brain_tumor_local":
        train_ds, val_ds = build_loaders_brain_tumor(args.batch_size)
        names = dataset_class_names(train_ds)
        n_classes = len(names)
        n_ch = 3
        model = build_resnet2d(n_classes, n_ch, multi_label=False).to(device)
        criterion = nn.CrossEntropyLoss()
    else:
        raise SystemExit(f"Unsupported dataset key: {key}")

    if args.subset and args.subset > 0:
        n_eff = int(args.subset)
        if n_eff <= len(train_ds):
            train_ds = Subset(train_ds, list(range(n_eff)))
        else:
            # Repeat samples so the DataLoader yields ~n_eff items per epoch.
            # This satisfies "train 10000 images" but note they are repeated if dataset is smaller.
            idx = [i % len(train_ds) for i in range(n_eff)]
            train_ds = Subset(train_ds, idx)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=False
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    out_path = CHECKPOINT_DIR / cfg["checkpoint"]
    if key != "brain_tumor_local":
        names = label_names(key)

    log_dir = CHECKPOINT_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_csv = log_dir / f"{Path(cfg['checkpoint']).stem}_history.csv"
    history_rows: list[list[float | int]] = []

    for epoch in range(1, args.epochs + 1):
        tr = train_loop(model, train_loader, optimizer, criterion, device, multi_label)
        va = eval_loop(model, val_loader, criterion, device, multi_label)
        print(f"epoch {epoch}/{args.epochs}  train_loss={tr:.4f}  val_loss={va:.4f}")
        history_rows.append([epoch, tr, va])

    with open(log_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "train_loss", "val_loss"])
        w.writerows(history_rows)
    print(f"Training curve CSV: {log_csv}")

    torch.save(
        {
            "state_dict": model.state_dict(),
            "body_part": args.body,
            "dataset_key": key,
            "multi_label": multi_label,
            "label_names": names,
            "n_channels": n_ch,
            "n_classes": n_classes,
            "is_3d": key.endswith("3d"),
            "input_size": 224 if key == "brain_tumor_local" else 28,
        },
        out_path,
    )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
