"""Load checkpoints and run prediction on a user image."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from config import BODY_PARTS, CHECKPOINT_DIR
from models_net import Small3DCNN, build_resnet2d


def load_model(body_part: str, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    cfg = BODY_PARTS[body_part]
    path = CHECKPOINT_DIR / cfg["checkpoint"]
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {path}. Run train.py for this body part first.")

    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    multi_label = ckpt["multi_label"]
    n_ch = ckpt["n_channels"]
    n_classes = ckpt["n_classes"]
    is_3d = ckpt["is_3d"]

    if is_3d:
        model = Small3DCNN(n_ch, n_classes)
    else:
        model = build_resnet2d(n_classes, n_ch, multi_label=multi_label)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


def preprocess_upload(pil: Image.Image, body_part: str) -> torch.Tensor:
    """Convert user image to tensor matching MedMNIST preprocessing."""
    if body_part == "Chest":
        img = pil.convert("L").resize((28, 28))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).unsqueeze(0)
        return t.unsqueeze(0)

    if body_part == "Brain":
        img = pil.convert("RGB").resize((224, 224))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1)
        return t.unsqueeze(0)

    raise ValueError(f"Unsupported route for preprocessing: {body_part}. Expected Chest or Brain.")


@torch.no_grad()
def predict_image(model: torch.nn.Module, batch: torch.Tensor, ckpt: dict[str, Any], device: torch.device):
    batch = batch.to(device)
    logits = model(batch)
    multi_label = ckpt["multi_label"]
    names: list[str] = ckpt["label_names"]

    if multi_label:
        probs = torch.sigmoid(logits[0]).cpu().numpy()
        all_predictions = [(names[i], float(probs[i])) for i in range(len(names))]
        order = np.argsort(-probs)
        # Lower threshold so more labels are shown as "detected" in this demo.
        out = [(names[i], float(probs[i])) for i in order if probs[i] >= 0.2]
        if not out:
            order = np.argsort(-probs)
            out = [(names[i], float(probs[i])) for i in order[:6]]
        return {
            "mode": "multi_label",
            "predictions": out,
            "all_predictions": all_predictions,
        }
    probs = F.softmax(logits, dim=1)[0].cpu().numpy()
    order = np.argsort(-probs)
    pairs = [(names[i], float(probs[i])) for i in order]
    return {
        "mode": "single_label",
        "predictions": pairs,
        "all_predictions": pairs,
    }
