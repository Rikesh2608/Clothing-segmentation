"""Extract individual clothing crops from a predicted (or ground-truth)
semantic segmentation mask.

For each clothing class present in the mask (excluding background):
  1. build a binary mask for that class
  2. find its bounding box (with configurable padding)
  3. crop the image to that bounding box
  4. apply the binary mask (zero out background pixels) so DINOv2 later
     sees mostly-garment pixels, not surrounding context
  5. return the crop plus metadata (class id/name, confidence, bbox)

A class can appear as more than one disconnected region in an image (e.g.
two shoes) — each connected component is extracted as its own crop so
retrieval treats "left shoe" and "right shoe" as separate query items.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class ClothingCrop:
    class_id: int
    class_name: str
    bbox: tuple[int, int, int, int]  # x_min, y_min, x_max, y_max (padded, clipped)
    image_crop: np.ndarray           # (h, w, 3) RGB, background zeroed out
    mask_crop: np.ndarray            # (h, w) binary mask, same size as image_crop
    confidence: Optional[float] = None
    pixel_area: int = 0


def extract_clothing_crops(
    image_rgb: np.ndarray,
    pred_mask: np.ndarray,
    class_names: list[str],
    background_id: int = 0,
    padding: int = 12,
    min_area_px: int = 400,
    probs: Optional[np.ndarray] = None,  # (num_classes, H, W) softmax probs, optional
) -> list[ClothingCrop]:
    """
    Args:
        image_rgb: (H, W, 3) uint8 RGB image, same resolution as pred_mask.
        pred_mask: (H, W) predicted class ids.
        class_names: index -> class name (index == mask class id).
        padding: pixels of context added around each bounding box.
        min_area_px: connected components smaller than this are discarded
            as noise rather than genuine garments.
        probs: optional per-pixel class probabilities, used to report a
            mean confidence per extracted region.
    """
    h, w = pred_mask.shape
    crops: list[ClothingCrop] = []

    class_ids = [c for c in np.unique(pred_mask) if c != background_id and c < len(class_names)]

    for class_id in class_ids:
        binary = (pred_mask == class_id).astype(np.uint8)
        num_labels, labels_im = cv2.connectedComponents(binary, connectivity=8)

        for comp_id in range(1, num_labels):
            component = (labels_im == comp_id)
            area = int(component.sum())
            if area < min_area_px:
                continue

            ys, xs = np.where(component)
            x_min, x_max = int(xs.min()), int(xs.max())
            y_min, y_max = int(ys.min()), int(ys.max())

            x_min = max(0, x_min - padding)
            y_min = max(0, y_min - padding)
            x_max = min(w - 1, x_max + padding)
            y_max = min(h - 1, y_max + padding)

            image_crop = image_rgb[y_min:y_max + 1, x_min:x_max + 1].copy()
            mask_crop = component[y_min:y_max + 1, x_min:x_max + 1].astype(np.uint8)

            # Zero out background within the crop while retaining the
            # padded context around the garment's silhouette edges.
            dilated_mask = cv2.dilate(mask_crop, np.ones((5, 5), np.uint8), iterations=2)
            masked_image = image_crop.copy()
            masked_image[dilated_mask == 0] = 0

            confidence = None
            if probs is not None:
                class_probs = probs[class_id][component]
                confidence = float(class_probs.mean()) if class_probs.size > 0 else None

            crops.append(
                ClothingCrop(
                    class_id=int(class_id),
                    class_name=class_names[class_id],
                    bbox=(x_min, y_min, x_max, y_max),
                    image_crop=masked_image,
                    mask_crop=mask_crop,
                    confidence=confidence,
                    pixel_area=area,
                )
            )

    return crops
