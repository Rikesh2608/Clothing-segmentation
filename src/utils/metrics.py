"""Segmentation evaluation metrics.

All metrics are accumulated via a running confusion matrix so they can be
computed incrementally over a full validation/test set without holding all
predictions in memory. Classes absent from a given batch simply contribute
zero to that row/column of the confusion matrix instead of corrupting the
aggregate metric (this is why we accumulate a confusion matrix rather than
averaging per-image IoU, which would be undefined/NaN for absent classes).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import numpy as np
import torch


class ConfusionMatrixMeter:
    """Accumulates a (num_classes x num_classes) confusion matrix across
    batches, then derives IoU / Dice / precision / recall / pixel accuracy.
    """

    def __init__(self, num_classes: int, ignore_index: int = 255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.matrix = np.zeros((num_classes, num_classes), dtype=np.int64)

    def reset(self) -> None:
        self.matrix.fill(0)

    @torch.no_grad()
    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        """
        Args:
            preds: (N, H, W) predicted class ids (argmax already applied).
            targets: (N, H, W) ground-truth class ids.
        """
        preds_np = preds.detach().cpu().numpy().reshape(-1)
        targets_np = targets.detach().cpu().numpy().reshape(-1)

        valid = targets_np != self.ignore_index
        preds_np = preds_np[valid]
        targets_np = targets_np[valid]

        # Clip any out-of-range predictions defensively (shouldn't happen,
        # but a bad checkpoint/class mismatch should not crash evaluation).
        keep = (preds_np >= 0) & (preds_np < self.num_classes) & \
               (targets_np >= 0) & (targets_np < self.num_classes)
        preds_np = preds_np[keep]
        targets_np = targets_np[keep]

        idx = targets_np.astype(np.int64) * self.num_classes + preds_np.astype(np.int64)
        counts = np.bincount(idx, minlength=self.num_classes ** 2)
        self.matrix += counts.reshape(self.num_classes, self.num_classes)

    def compute(self, class_names: Optional[list[str]] = None) -> "SegmentationMetrics":
        cm = self.matrix.astype(np.float64)
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        support = cm.sum(axis=1)  # ground-truth pixel count per class

        present = support > 0  # classes that actually appear in GT

        with np.errstate(divide="ignore", invalid="ignore"):
            iou = tp / (tp + fp + fn)
            dice = (2 * tp) / (2 * tp + fp + fn)
            precision = tp / (tp + fp)
            recall = tp / (tp + fn)

        # Only average over classes present in the evaluated set, so an
        # entirely-absent class doesn't drag the mean down as 0/0->nan or 0.
        mean_iou = float(np.nanmean(np.where(present, iou, np.nan)))
        mean_dice = float(np.nanmean(np.where(present, dice, np.nan)))
        pixel_acc = float(tp.sum() / max(cm.sum(), 1.0))

        names = class_names or [str(i) for i in range(self.num_classes)]
        per_class = {}
        for i, name in enumerate(names):
            per_class[name] = {
                "iou": None if not present[i] else round(float(iou[i]), 6),
                "dice": None if not present[i] else round(float(dice[i]), 6),
                "precision": None if not present[i] else round(float(precision[i]), 6),
                "recall": None if not present[i] else round(float(recall[i]), 6),
                "support_pixels": int(support[i]),
            }

        return SegmentationMetrics(
            mean_iou=mean_iou,
            mean_dice=mean_dice,
            pixel_accuracy=pixel_acc,
            per_class=per_class,
        )


@dataclass
class SegmentationMetrics:
    mean_iou: float
    mean_dice: float
    pixel_accuracy: float
    per_class: dict

    def save_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(
                {
                    "mean_iou": self.mean_iou,
                    "mean_dice": self.mean_dice,
                    "pixel_accuracy": self.pixel_accuracy,
                    "per_class": self.per_class,
                },
                f,
                indent=2,
            )

    def save_per_class_csv(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            f.write("class_name,iou,dice,precision,recall,support_pixels\n")
            for name, m in self.per_class.items():
                f.write(
                    f"{name},{m['iou']},{m['dice']},{m['precision']},"
                    f"{m['recall']},{m['support_pixels']}\n"
                )
