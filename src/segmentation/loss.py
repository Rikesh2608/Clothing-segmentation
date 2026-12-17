"""Combined Cross-Entropy + Dice loss for imbalanced multi-class
segmentation: Loss = ce_weight * CE + dice_weight * Dice.

Both weights are configurable via config.yaml's `loss` section rather than
hard-coded, since the right balance is dataset-dependent.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    def __init__(self, num_classes: int, ignore_index: int = 255, eps: float = 1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits: (N, C, H, W), targets: (N, H, W)
        valid = (targets != self.ignore_index)
        targets_clamped = targets.clone()
        targets_clamped[~valid] = 0  # placeholder; excluded via `valid` mask below

        probs = F.softmax(logits, dim=1)
        targets_onehot = F.one_hot(targets_clamped, num_classes=self.num_classes)
        targets_onehot = targets_onehot.permute(0, 3, 1, 2).float()  # (N, C, H, W)

        valid_mask = valid.unsqueeze(1).float()  # (N, 1, H, W)
        probs = probs * valid_mask
        targets_onehot = targets_onehot * valid_mask

        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets_onehot, dims)
        cardinality = torch.sum(probs + targets_onehot, dims)
        dice_per_class = (2.0 * intersection + self.eps) / (cardinality + self.eps)

        return 1.0 - dice_per_class.mean()


class SegmentationLoss(nn.Module):
    def __init__(
        self,
        num_classes: int,
        ce_weight: float = 1.0,
        dice_weight: float = 1.0,
        ignore_index: int = 255,
        class_weights: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(weight=class_weights, ignore_index=ignore_index)
        self.dice = DiceLoss(num_classes=num_classes, ignore_index=ignore_index)
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor):
        ce_loss = self.ce(logits, targets)
        dice_loss = self.dice(logits, targets)
        total = self.ce_weight * ce_loss + self.dice_weight * dice_loss
        return total, {"ce": ce_loss.item(), "dice": dice_loss.item(), "total": total.item()}


def build_loss(cfg, class_weights: Optional[torch.Tensor] = None) -> SegmentationLoss:
    loss_cfg = cfg.raw["loss"]
    return SegmentationLoss(
        num_classes=cfg.raw["dataset"]["num_classes"],
        ce_weight=loss_cfg["ce_weight"],
        dice_weight=loss_cfg["dice_weight"],
        ignore_index=cfg.raw["dataset"]["ignore_index"],
        class_weights=class_weights,
    )
