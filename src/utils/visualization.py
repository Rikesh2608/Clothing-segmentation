"""Visualization utilities for segmentation examples.

Used both during training (periodic qualitative checks) and by
src/segmentation/evaluate.py to dump a fixed set of validation examples.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm as mpl_cm


def _color_palette(num_classes: int) -> np.ndarray:
    """Deterministic, visually distinct colors per class id."""
    colormap = mpl_cm.get_cmap("tab20", num_classes)
    colors = (np.array([colormap(i)[:3] for i in range(num_classes)]) * 255).astype(np.uint8)
    return colors


def mask_to_rgb(mask: np.ndarray, palette: np.ndarray, ignore_index: int = 255) -> np.ndarray:
    h, w = mask.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    valid = mask != ignore_index
    rgb[valid] = palette[mask[valid] % len(palette)]
    return rgb


def overlay_mask(image: np.ndarray, mask_rgb: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    return (image.astype(np.float32) * (1 - alpha) + mask_rgb.astype(np.float32) * alpha).astype(np.uint8)


def save_prediction_grid(
    image: np.ndarray,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    num_classes: int,
    out_path: str | Path,
    ignore_index: int = 255,
    title: Optional[str] = None,
) -> None:
    """Save a 1x4 figure: original | GT mask | predicted mask | overlay."""
    palette = _color_palette(num_classes)
    gt_rgb = mask_to_rgb(gt_mask, palette, ignore_index)
    pred_rgb = mask_to_rgb(pred_mask, palette, ignore_index)
    overlay = overlay_mask(image, pred_rgb)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, img, name in zip(
        axes, [image, gt_rgb, pred_rgb, overlay],
        ["Original", "Ground Truth", "Prediction", "Overlay"],
    ):
        ax.imshow(img)
        ax.set_title(name)
        ax.axis("off")
    if title:
        fig.suptitle(title)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def save_loss_curve(train_losses: list[float], val_losses: list[float], out_path: str | Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(train_losses, label="train loss")
    ax.plot(val_losses, label="val loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.legend()
    ax.set_title("Training / Validation Loss")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
