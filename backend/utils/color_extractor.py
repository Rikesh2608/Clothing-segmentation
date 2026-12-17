"""Extract dominant colors and color names from segmented garment crops."""
from __future__ import annotations

import cv2
import numpy as np

# Standard fashion reference color palette with human-readable names
COLOR_NAMES = [
    ((0, 0, 0), "Black"),
    ((25, 25, 25), "Jet Black"),
    ((55, 55, 55), "Charcoal"),
    ((128, 128, 128), "Grey"),
    ((192, 192, 192), "Silver"),
    ((245, 245, 245), "White"),
    ((245, 235, 220), "Cream / Ivory"),
    ((210, 180, 140), "Tan / Camel"),
    ((150, 110, 80), "Brown"),
    ((90, 50, 30), "Dark Brown"),
    ((128, 0, 0), "Maroon / Burgundy"),
    ((180, 20, 30), "Crimson / Red"),
    ((230, 80, 80), "Coral / Salmon"),
    ((240, 140, 160), "Rose Pink"),
    ((255, 182, 193), "Blush Pink"),
    ((255, 140, 0), "Orange"),
    ((240, 200, 70), "Gold / Mustard"),
    ((255, 235, 100), "Yellow"),
    ((30, 80, 40), "Forest Green"),
    ((85, 107, 47), "Olive Green"),
    ((60, 179, 113), "Emerald Green"),
    ((152, 251, 152), "Mint Green"),
    ((20, 30, 65), "Midnight Navy"),
    ((30, 58, 138), "Navy Blue"),
    ((40, 100, 200), "Royal Blue"),
    ((100, 149, 237), "Cornflower Blue"),
    ((135, 206, 235), "Sky Blue"),
    ((75, 0, 130), "Indigo"),
    ((106, 90, 205), "Slate Blue"),
    ((128, 0, 128), "Purple / Plum"),
    ((186, 85, 211), "Orchid / Violet"),
    ((230, 230, 250), "Lavender"),
]


def _rgb_to_color_name(rgb: tuple[int, int, int]) -> str:
    """Find closest named color using Euclidean distance in RGB."""
    best_dist = float("inf")
    best_name = "Grey"
    for ref_rgb, name in COLOR_NAMES:
        dist = sum((a - b) ** 2 for a, b in zip(rgb, ref_rgb))
        if dist < best_dist:
            best_dist = dist
            best_name = name
    return best_name


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


def extract_dominant_colors(
    image_rgb: np.ndarray,
    mask: np.ndarray | None = None,
    num_colors: int = 3,
) -> list[dict]:
    """Extract dominant colors from an isolated garment crop.

    Args:
        image_rgb: (H, W, 3) uint8 image crop.
        mask: optional (H, W) binary mask. If None, non-zero pixels are used.
        num_colors: number of dominant color clusters to return.

    Returns:
        list of {"hex": "#1e3a8a", "name": "Navy Blue", "percent": 65, "rgb": [30, 58, 138]}
    """
    if image_rgb is None or image_rgb.size == 0:
        return []

    if mask is not None:
        pixels = image_rgb[mask > 0]
    else:
        # Background is masked with black (0, 0, 0)
        fg_mask = (image_rgb.sum(axis=2) > 15)
        pixels = image_rgb[fg_mask]

    if len(pixels) < 50:
        # Not enough pixels; sample whole image
        pixels = image_rgb.reshape(-1, 3)

    pixels = pixels.astype(np.float32)
    k = min(num_colors, max(1, len(pixels) // 50))

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 0.2)
    try:
        _, labels, centers = cv2.kmeans(
            pixels, k, None, criteria, 5, cv2.KMEANS_PP_CENTERS
        )
    except cv2.error:
        # Fallback to mean color
        mean_rgb = tuple(int(c) for c in pixels.mean(axis=0))
        return [{
            "hex": _rgb_to_hex(mean_rgb),
            "name": _rgb_to_color_name(mean_rgb),
            "percent": 100,
            "rgb": list(mean_rgb),
        }]

    counts = np.bincount(labels.flatten())
    total = len(labels)

    # Sort clusters by frequency descending
    sorted_indices = np.argsort(-counts)

    results = []
    for idx in sorted_indices:
        count = counts[idx]
        percent = int(round((count / total) * 100))
        if percent < 5:  # skip minor artifacts
            continue
        center = centers[idx].clip(0, 255).astype(int)
        rgb_tuple = (int(center[0]), int(center[1]), int(center[2]))
        results.append({
            "hex": _rgb_to_hex(rgb_tuple),
            "name": _rgb_to_color_name(rgb_tuple),
            "percent": percent,
            "rgb": list(rgb_tuple),
        })

    return results

