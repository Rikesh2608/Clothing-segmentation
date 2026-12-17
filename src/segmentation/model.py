"""SegFormer-B2 semantic segmentation model, built on the real
`transformers.SegformerForSemanticSegmentation` API.

We initialize from a pretrained SegFormer-B2 checkpoint (backbone weights
transfer) and let `from_pretrained(..., num_labels=..., ignore_mismatched_sizes=True)`
re-initialize the final classifier head to match our dataset's class count,
since the pretrained head was trained on a different label space (ADE20K).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation


class SegFormerB2(nn.Module):
    def __init__(
        self,
        num_classes: int,
        pretrained_checkpoint: str = "nvidia/segformer-b2-finetuned-ade-512-512",
        image_size: int = 512,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.image_size = image_size

        self.model = SegformerForSemanticSegmentation.from_pretrained(
            pretrained_checkpoint,
            num_labels=num_classes,
            ignore_mismatched_sizes=True,
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pixel_values: (N, 3, H, W) already normalized with ImageNet
                mean/std (see src/dataset/transforms.py).
        Returns:
            logits: (N, num_classes, H, W) — upsampled to input resolution.
                SegFormer's decode head natively outputs at 1/4 resolution;
                we bilinear-upsample logits back to (H, W) for pixel-wise
                loss/metric computation.
        """
        outputs = self.model(pixel_values=pixel_values)
        logits = outputs.logits  # (N, num_classes, H/4, W/4)
        logits = F.interpolate(
            logits, size=pixel_values.shape[-2:], mode="bilinear", align_corners=False
        )
        return logits

    @torch.inference_mode()
    def predict(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Convenience method for inference: returns (N, H, W) class ids."""
        self.eval()
        logits = self.forward(pixel_values)
        return logits.argmax(dim=1)


def build_model(cfg) -> SegFormerB2:
    return SegFormerB2(
        num_classes=cfg.raw["dataset"]["num_classes"],
        pretrained_checkpoint=cfg.raw["model"]["pretrained_checkpoint"],
        image_size=cfg.image_size,
    )
