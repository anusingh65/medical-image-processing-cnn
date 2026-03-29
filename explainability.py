"""
Grad-CAM style explanations for the demo models.

This is for educational visualization only (not clinical interpretation).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch import nn


@dataclass
class ExplanationResult:
    cam_2d: np.ndarray  # (H, W) in [0,1]
    peak_xy: tuple[int, int]  # (x, y) in cam coordinates


def _normalize_cam(cam: np.ndarray) -> np.ndarray:
    cam = cam.astype(np.float32)
    cam_min = float(cam.min()) if cam.size else 0.0
    cam_max = float(cam.max()) if cam.size else 1.0
    if cam_max - cam_min < 1e-8:
        return np.zeros_like(cam, dtype=np.float32)
    return (cam - cam_min) / (cam_max - cam_min)


def _overlay_heatmap_with_arrows(
    base: Image.Image,
    cam_2d: np.ndarray,
    *,
    color: tuple[int, int, int],
    alpha: float = 0.45,
    title: str = "",
) -> Image.Image:
    """Overlay a heatmap and draw a single arrow to the peak location."""
    if base.mode != "RGB":
        base = base.convert("RGB")

    w, h = base.size
    cam = cam_2d
    cam_h, cam_w = cam.shape[:2]
    # Resize heatmap to display size
    cam_img = Image.fromarray((cam * 255).astype(np.uint8), mode="L").resize((w, h))
    cam_resized = np.asarray(cam_img).astype(np.float32) / 255.0

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    overlay_pixels = overlay.load()
    for yy in range(h):
        for xx in range(w):
            a = float(cam_resized[yy, xx]) * alpha
            overlay_pixels[xx, yy] = (color[0], color[1], color[2], int(255 * a))

    out = base.convert("RGBA")
    out = Image.alpha_composite(out, overlay)
    out_rgb = out.convert("RGB")

    # Arrow to peak
    peak_yx = np.unravel_index(int(cam.argmax()), cam.shape)
    py, px = int(peak_yx[0]), int(peak_yx[1])
    # Map peak from cam coords to display coords
    end_x = int(px / max(cam_w - 1, 1) * (w - 1))
    end_y = int(py / max(cam_h - 1, 1) * (h - 1))
    start_x = w // 2
    start_y = h // 2

    draw = ImageDraw.Draw(out_rgb)
    draw.line([start_x, start_y, end_x, end_y], fill=color, width=4)

    # Arrow head
    head_len = 18
    dx = end_x - start_x
    dy = end_y - start_y
    norm = (dx * dx + dy * dy) ** 0.5 + 1e-8
    ux, uy = dx / norm, dy / norm
    # Perpendicular vector
    pxv, pyv = -uy, ux
    p1 = (end_x - int(head_len * ux) + int(head_len * 0.35 * pxv), end_y - int(head_len * uy) + int(head_len * 0.35 * pyv))
    p2 = (end_x - int(head_len * ux) - int(head_len * 0.35 * pxv), end_y - int(head_len * uy) - int(head_len * 0.35 * pyv))
    draw.polygon([p1, (end_x, end_y), p2], fill=color)

    if title:
        draw.rectangle([0, 0, min(w, 340), 28], fill=(0, 0, 0, 140))
        draw.text((10, 6), title, fill=(255, 255, 255))

    return out_rgb


@torch.no_grad()
def _find_peak(cam: torch.Tensor) -> tuple[int, int]:
    # cam is (H,W) or (D,H,W) — we only use (H,W) here
    cam2 = cam
    if cam2.ndim != 2:
        raise ValueError("Expected 2D cam for _find_peak")
    idx = int(cam2.argmax().item())
    y = idx // cam2.shape[1]
    x = idx % cam2.shape[1]
    return x, y


class GradCAM2D:
    """Grad-CAM for 2D feature maps."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer

        self._activations: Optional[torch.Tensor] = None
        self._grads: Optional[torch.Tensor] = None

        def fwd_hook(_m, _inp, out):
            self._activations = out

        def bwd_hook(_m, _grad_in, grad_out):
            # grad_out[0] is gradient wrt output of target_layer
            self._grads = grad_out[0]

        self.target_layer.register_forward_hook(fwd_hook)
        self.target_layer.register_full_backward_hook(bwd_hook)

    def __call__(self, x: torch.Tensor, class_idx: int) -> ExplanationResult:
        self.model.zero_grad(set_to_none=True)
        self._activations = None
        self._grads = None

        logits = self.model(x)  # (1, C)
        score = logits[0, class_idx]
        score.backward(retain_graph=False)

        assert self._activations is not None
        assert self._grads is not None

        activ = self._activations  # (1,C,H,W)
        grads = self._grads  # (1,C,H,W)

        weights = grads.mean(dim=(2, 3), keepdim=True)  # (1,C,1,1)
        cam = (weights * activ).sum(dim=1)  # (1,H,W)
        cam = F.relu(cam)
        cam = cam[0]

        cam_np = cam.detach().cpu().numpy()
        cam_np = _normalize_cam(cam_np)
        x_peak, y_peak = _find_peak(cam[None, ...][0])
        return ExplanationResult(cam_2d=cam_np, peak_xy=(x_peak, y_peak))


class GradCAM3D:
    """Grad-CAM for 3D feature maps (collapsed to 2D for display)."""

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self._activations: Optional[torch.Tensor] = None
        self._grads: Optional[torch.Tensor] = None

        def fwd_hook(_m, _inp, out):
            self._activations = out

        def bwd_hook(_m, _grad_in, grad_out):
            self._grads = grad_out[0]

        self.target_layer.register_forward_hook(fwd_hook)
        self.target_layer.register_full_backward_hook(bwd_hook)

    def __call__(self, x: torch.Tensor, class_idx: int) -> ExplanationResult:
        self.model.zero_grad(set_to_none=True)
        self._activations = None
        self._grads = None

        logits = self.model(x)  # (1, C)
        score = logits[0, class_idx]
        score.backward(retain_graph=False)

        assert self._activations is not None
        assert self._grads is not None

        activ = self._activations  # (1,C,D,H,W)
        grads = self._grads  # (1,C,D,H,W)

        weights = grads.mean(dim=(2, 3, 4), keepdim=True)  # (1,C,1,1,1)
        cam3 = (weights * activ).sum(dim=1)  # (1,D,H,W)
        cam3 = F.relu(cam3)
        cam3 = cam3[0]

        # Collapse depth to 2D for display
        cam2 = cam3.max(dim=0).values  # (H,W)
        cam_np = cam2.detach().cpu().numpy()
        cam_np = _normalize_cam(cam_np)
        x_peak, y_peak = _find_peak(cam2)
        return ExplanationResult(cam_2d=cam_np, peak_xy=(x_peak, y_peak))


def _get_last_conv2d_resnet(model: nn.Module) -> nn.Module:
    # Use layer3 for better spatial resolution on 28x28 inputs.
    if hasattr(model, "layer3"):
        return model.layer3
    raise ValueError("Expected a ResNet-like model with layer3")


def _get_last_conv3d_small3d(model: nn.Module) -> nn.Module:
    last = None
    for m in getattr(model, "features", model).modules():
        if isinstance(m, nn.Conv3d):
            last = m
    if last is None:
        raise ValueError("Could not find Conv3d layer in 3D model")
    return last


def explain_and_overlay(
    *,
    model: nn.Module,
    ckpt: dict,
    body_part: str,
    input_tensor: torch.Tensor,
    display_pil: Image.Image,
    target_indices: list[int],
    colors: list[tuple[int, int, int]],
) -> Image.Image:
    """
    Create one overlay image by applying CAM for each target index in order.
    For each class we draw an arrow with that class color.
    """
    device = next(model.parameters()).device
    x = input_tensor.to(device)

    # Work on a copy
    out = display_pil.convert("RGB")

    if body_part == "Chest" or body_part == "Brain":
        target_layer = _get_last_conv2d_resnet(model)
        camper = GradCAM2D(model, target_layer)
    else:
        raise ValueError(body_part)

    for j, class_idx in enumerate(target_indices):
        color = colors[j % len(colors)]
        exp = camper(x, class_idx=int(class_idx))
        label_name = ckpt["label_names"][class_idx] if "label_names" in ckpt else str(class_idx)
        title = str(label_name)
        out = _overlay_heatmap_with_arrows(
            out,
            exp.cam_2d,
            color=color,
            alpha=0.38,
            title=title,
        )

    return out

