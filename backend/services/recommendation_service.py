"""Cross-category 'Complete the Look' outfit recommendation engine."""
from __future__ import annotations

from collections import defaultdict
from typing import Optional


# Canonical styling pairings for fashion ensembles
STYLE_RULES = {
    "jacket": ["pants", "shirt, blouse", "shoe", "tie"],
    "coat": ["sweater", "pants", "scarf", "shoe"],
    "sweater": ["pants", "skirt", "shoe", "bag, wallet"],
    "cardigan": ["top, t-shirt, sweatshirt", "pants", "skirt", "shoe"],
    "shirt, blouse": ["pants", "skirt", "jacket", "tie"],
    "top, t-shirt, sweatshirt": ["shorts", "pants", "shoe"],
    "vest": ["shirt, blouse", "pants", "tie"],
    "pants": ["shirt, blouse", "jacket", "sweater", "shoe", "belt"],
    "shorts": ["top, t-shirt, sweatshirt", "shoe", "glasses"],
    "skirt": ["top, t-shirt, sweatshirt", "sweater", "shoe", "bag, wallet"],
    "dress": ["shoe", "bag, wallet", "glasses", "belt"],
    "jumpsuit": ["shoe", "bag, wallet", "belt"],
}


class OutfitRecommender:
    def __init__(self, metadata: list[dict]):
        self.metadata = metadata
        self.outfit_groups = defaultdict(list)
        # Group catalog crops by their source image (outfit)
        for idx, item in enumerate(metadata):
            img_path = item.get("image_path")
            if img_path:
                self.outfit_groups[img_path].append((idx, item["class_name"]))

        # Compute empirical co-occurrence counts
        self.co_occurrence = defaultdict(lambda: defaultdict(int))
        for img_path, items in self.outfit_groups.items():
            classes = set(c for _, c in items)
            for c1 in classes:
                for c2 in classes:
                    if c1 != c2:
                        self.co_occurrence[c1][c2] += 1

    def get_complementary_categories(self, category: str, top_n: int = 3) -> list[str]:
        """Find the top complementary categories that complete an outfit with this garment."""
        # Check domain style rules first
        rule_cats = STYLE_RULES.get(category, [])
        if rule_cats:
            return rule_cats[:top_n]

        # Fallback to empirical co-occurrence
        if category in self.co_occurrence:
            sorted_cats = sorted(
                self.co_occurrence[category].items(), key=lambda x: x[1], reverse=True
            )
            return [cat for cat, _ in sorted_cats[:top_n]]

        return ["pants", "shoe", "bag, wallet"]

