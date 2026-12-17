"""DINOv2 ViT-S/14 feature extractor, used as a frozen (not fine-tuned)
backbone for clothing-crop embeddings.

Loads the real pretrained model via `torch.hub.load('facebookresearch/dinov2', ...)`,
which requires internet access on first run (weights are cached locally
afterwards under `~/.cache/torch/hub`). On Kaggle, enable "Internet: On"
in notebook settings for this to work.

DINOv2 uses a patch size of 14, so input images must have height/width
divisible by 14. We resize crops to 224x224 (= 16x16 patches) by default,
which is standard for ViT-S/14 and keeps inference fast/cheap on a T4.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DINOV2_IMAGENET_MEAN = (0.485, 0.456, 0.406)
DINOV2_IMAGENET_STD = (0.229, 0.224, 0.225)


class DINOv2FeatureExtractor:
    def __init__(
        self,
        model_name: str = "dinov2_vits14",
        image_size: int = 224,
        device: Optional[torch.device] = None,
        use_mixed_precision: bool = True,
    ):
        if image_size % 14 != 0:
            raise ValueError(
                f"DINOv2 ViT-S/14 requires image_size divisible by 14, got {image_size}"
            )
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.image_size = image_size
        self.use_mixed_precision = use_mixed_precision and self.device.type == "cuda"

        self.model: nn.Module = torch.hub.load("facebookresearch/dinov2", model_name)
        self.model.eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.embedding_dim = self.model.embed_dim  # 384 for ViT-S/14

    def _preprocess_batch(self, images_rgb: list[np.ndarray]) -> torch.Tensor:
        """Resize + normalize a list of HWC uint8 RGB arrays into a single
        (N, 3, image_size, image_size) float tensor."""
        import cv2

        mean = np.array(DINOV2_IMAGENET_MEAN, dtype=np.float32)
        std = np.array(DINOV2_IMAGENET_STD, dtype=np.float32)

        batch = np.zeros((len(images_rgb), self.image_size, self.image_size, 3), dtype=np.float32)
        for i, img in enumerate(images_rgb):
            resized = cv2.resize(img, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
            batch[i] = (resized.astype(np.float32) / 255.0 - mean) / std

        tensor = torch.from_numpy(batch.transpose(0, 3, 1, 2))  # (N, 3, H, W)
        return tensor

    @torch.inference_mode()
    def extract(self, images_rgb: list[np.ndarray], batch_size: int = 32) -> np.ndarray:
        """Batched feature extraction with L2-normalized output.

        Args:
            images_rgb: list of HWC uint8 RGB crops (any size; resized internally).
            batch_size: DINOv2 ViT-S/14 forward passes are batched — never
                looped one image at a time.
        Returns:
            (N, embedding_dim) float32 L2-normalized embeddings.
        """
        if len(images_rgb) == 0:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        all_embeddings = []
        for start in range(0, len(images_rgb), batch_size):
            chunk = images_rgb[start:start + batch_size]
            tensor = self._preprocess_batch(chunk).to(self.device, non_blocking=True)

            with torch.autocast(device_type="cuda", enabled=self.use_mixed_precision):
                features = self.model(tensor)  # (B, embed_dim) — CLS token pooled output

            features = F.normalize(features.float(), p=2, dim=1)
            all_embeddings.append(features.cpu().numpy())

        return np.concatenate(all_embeddings, axis=0).astype(np.float32)


def build_feature_extractor(cfg) -> DINOv2FeatureExtractor:
    retrieval_cfg = cfg.raw.get("retrieval", {})
    return DINOv2FeatureExtractor(
        model_name=retrieval_cfg.get("model", "dinov2_vits14"),
        image_size=retrieval_cfg.get("image_size", 224),
        use_mixed_precision=True,
    )
