"""Image + mask transforms built on Albumentations.

Every spatial transform is applied jointly to (image, mask) via
Albumentations' `image`/`mask` targets, which keeps them pixel-aligned.
Masks always use nearest-neighbor interpolation so class ids are never
blended/interpolated into invalid fractional values.
"""
from __future__ import annotations

import albumentations as A
from albumentations.pytorch import ToTensorV2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_train_transforms(cfg) -> A.Compose:
    aug = cfg["augmentation"]
    size = cfg.image_size

    return A.Compose(
        [
            A.RandomResizedCrop(
                size=(size, size),
                scale=tuple(aug["random_resize_crop_scale"]) if aug["random_resize_crop"] else (1.0, 1.0),
                interpolation=1,          # bilinear for the image
                mask_interpolation=0,     # nearest-neighbor for the mask
                p=1.0 if aug["random_resize_crop"] else 0.0,
            ),
            A.Resize(size, size, interpolation=1, mask_interpolation=0),
            A.HorizontalFlip(p=aug["horizontal_flip_p"]),
            A.Rotate(
                limit=aug["rotation_limit_deg"],
                interpolation=1,
                mask_interpolation=0,
                border_mode=0,
                p=0.5,
            ),
            A.RandomBrightnessContrast(p=aug["brightness_contrast_p"]),
            A.ColorJitter(p=aug["color_jitter_p"]),
            A.GaussNoise(p=aug["gaussian_noise_p"]),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )


def build_eval_transforms(cfg) -> A.Compose:
    size = cfg.image_size
    return A.Compose(
        [
            A.Resize(size, size, interpolation=1, mask_interpolation=0),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )
