"""PyTorch Dataset over the *prepared* data produced by scripts/prepare_dataset.py
and scripts/generate_masks.py — NOT the raw iMaterialist CSV.

Expected on-disk layout (see paths.* in config.yaml):

    data/images/<image_id>.jpg
    data/masks/<image_id>.png          # single-channel, pixel value == mask class id
    data/splits/train.txt              # one image_id per line
    data/splits/val.txt
    data/splits/test.txt
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np
from torch.utils.data import Dataset


class ClothingSegmentationDataset(Dataset):
    def __init__(
        self,
        images_dir: str | Path,
        masks_dir: str | Path,
        split_file: str | Path,
        transforms: Optional[Callable] = None,
    ):
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.transforms = transforms

        split_file = Path(split_file)
        if not split_file.exists():
            raise FileNotFoundError(
                f"Split file not found: {split_file}. Run scripts/create_split.py first."
            )
        with open(split_file, "r") as f:
            self.image_ids = [line.strip() for line in f if line.strip()]

        if len(self.image_ids) == 0:
            raise ValueError(f"Split file {split_file} is empty.")

        self._validate_first_item()

    def _validate_first_item(self) -> None:
        """Fail fast with a clear message instead of an opaque error deep
        inside a DataLoader worker on the first __getitem__ call."""
        img_id = self.image_ids[0]
        img_path = self._image_path(img_id)
        mask_path = self._mask_path(img_id)
        if not img_path.exists():
            raise FileNotFoundError(
                f"Missing image for id '{img_id}': {img_path}. "
                "Did scripts/prepare_dataset.py run successfully?"
            )
        if not mask_path.exists():
            raise FileNotFoundError(
                f"Missing mask for id '{img_id}': {mask_path}. "
                "Did scripts/generate_masks.py run successfully?"
            )

    def _image_path(self, image_id: str) -> Path:
        return self.images_dir / f"{image_id}.jpg"

    def _mask_path(self, image_id: str) -> Path:
        return self.masks_dir / f"{image_id}.png"

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int):
        image_id = self.image_ids[idx]
        img_path = self._image_path(image_id)
        mask_path = self._mask_path(image_id)

        image = cv2.imread(str(img_path))
        if image is None:
            raise IOError(f"Failed to read (possibly corrupt) image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise IOError(f"Failed to read (possibly corrupt) mask: {mask_path}")

        if self.transforms is not None:
            out = self.transforms(image=image, mask=mask)
            image, mask = out["image"], out["mask"]
        else:
            image = np.transpose(image, (2, 0, 1))

        return {
            "image": image,
            "mask": mask.long() if hasattr(mask, "long") else mask.astype(np.int64),
            "image_id": image_id,
        }
