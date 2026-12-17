"""Label mapping for the iMaterialist Fashion 2020 / FGVC7 dataset.

The dataset ships a `label_descriptions.json` file with this real structure
(verified against the FGVC7 Kaggle competition data):

{
  "info": {...},
  "categories": [
    {"id": 0, "name": "shirt, blouse", "supercategory": "upperbody", "level": 2},
    {"id": 1, "name": "top, t-shirt, sweatshirt", "supercategory": "upperbody", "level": 2},
    ...
    {"id": 45, "name": "sequin", "supercategory": "closure/decoration", "level": 2}
  ],
  "attributes": [
    {"id": 0, "name": "no closure", "supercategory": "closure", "level": 2},
    ...
  ]
}

There are 46 top-level clothing/accessory *categories* (ids 0-45) and a
separate, much larger set of *attributes* (color/material/silhouette/etc.)
that apply on top of a category. Phase 1 (semantic segmentation) uses only
`categories` — attributes are for a later attribute-extraction stage and
are intentionally NOT collapsed into the segmentation classes here.

Class id 0 in our *semantic mask* output is reserved for "background"
(pixels with no garment annotation). Dataset category ids therefore shift
by +1 when written into the mask: mask_class_id = category_id + 1.
This mapping is configurable/inspectable via `LabelMap`, not hard-coded
in multiple places.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


BACKGROUND_NAME = "background"
BACKGROUND_MASK_ID = 0


@dataclass
class LabelMap:
    # category_id (as it appears in train.csv's ClassId column, 0-indexed)
    # -> human readable name
    category_id_to_name: dict[int, str]
    # category_id -> mask_class_id (category_id + 1, background = 0)
    category_id_to_mask_id: dict[int, int]
    mask_id_to_name: dict[int, str]

    @property
    def num_classes(self) -> int:
        # +1 for background
        return len(self.category_id_to_name) + 1

    @property
    def class_names(self) -> list[str]:
        """Ordered list of class names indexed by mask_class_id."""
        names = [BACKGROUND_NAME] * self.num_classes
        for cat_id, mask_id in self.category_id_to_mask_id.items():
            names[mask_id] = self.category_id_to_name[cat_id]
        return names

    def to_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(
                {
                    "num_classes": self.num_classes,
                    "class_names": self.class_names,
                    "category_id_to_mask_id": self.category_id_to_mask_id,
                },
                f,
                indent=2,
            )


def load_label_map(label_descriptions_path: str | Path) -> LabelMap:
    """Parse the real label_descriptions.json shipped with the dataset.

    Raises a clear error if the expected 'categories' key/schema is not
    present, rather than silently falling back to invented labels.
    """
    path = Path(label_descriptions_path)
    if not path.exists():
        raise FileNotFoundError(
            f"label_descriptions.json not found at {path}. "
            "Set paths.dataset_root / paths.label_descriptions correctly "
            "in config.yaml, or pass --dataset_root."
        )

    with open(path, "r") as f:
        data = json.load(f)

    if "categories" not in data:
        raise ValueError(
            f"{path} does not contain a 'categories' key. This does not "
            "look like the iMaterialist Fashion 2020 label_descriptions.json "
            "— refusing to invent a label schema. Inspect the file manually."
        )

    category_id_to_name: dict[int, str] = {}
    for cat in data["categories"]:
        if "id" not in cat or "name" not in cat:
            raise ValueError(f"Malformed category entry (missing id/name): {cat}")
        category_id_to_name[int(cat["id"])] = str(cat["name"])

    category_id_to_mask_id = {
        cat_id: cat_id + 1 for cat_id in category_id_to_name.keys()
    }
    mask_id_to_name = {BACKGROUND_MASK_ID: BACKGROUND_NAME}
    for cat_id, mask_id in category_id_to_mask_id.items():
        mask_id_to_name[mask_id] = category_id_to_name[cat_id]

    return LabelMap(
        category_id_to_name=category_id_to_name,
        category_id_to_mask_id=category_id_to_mask_id,
        mask_id_to_name=mask_id_to_name,
    )
