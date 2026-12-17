"""Spatial hierarchy and parent-child association between main garments and sub-parts."""
from __future__ import annotations

SUB_PARTS_CLASSES = {
    "collar", "lapel", "pocket", "sleeve", "neckline",
    "epaulette", "hood", "zipper", "buckle", "bow",
    "flower", "fringe", "ribbon", "rivet", "ruffle", "sequin", "tassel",
}

MAIN_GARMENTS = {
    "jacket", "coat", "cape", "shirt, blouse", "top, t-shirt, sweatshirt",
    "sweater", "cardigan", "vest", "dress", "jumpsuit", "pants", "shorts", "skirt",
}


def _box_containment(child_box: tuple[int, int, int, int], parent_box: tuple[int, int, int, int]) -> float:
    """Calculate the ratio of child_box area that falls inside parent_box."""
    cx1, cy1, cx2, cy2 = child_box
    px1, py1, px2, py2 = parent_box

    ix1 = max(cx1, px1)
    iy1 = max(cy1, py1)
    ix2 = min(cx2, px2)
    iy2 = min(cy2, py2)

    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    intersection_area = (ix2 - ix1) * (iy2 - iy1)
    child_area = max(1, (cx2 - cx1) * (cy2 - cy1))
    return float(intersection_area / child_area)


def associate_garment_hierarchy(items: list[dict]) -> list[dict]:
    """Link sub-parts (collars, lapels, sleeves, pockets) to parent garments.

    Modifies items in-place (and returns them) adding:
      - 'parent_crop_id': id of parent garment (if item is a sub-part)
      - 'sub_parts': list of detected sub-components (if item is a main garment)
    """
    main_items = [it for it in items if it.get("class_name") in MAIN_GARMENTS]
    sub_items = [it for it in items if it.get("class_name") in SUB_PARTS_CLASSES]

    for it in items:
        it["sub_parts"] = []
        it["parent_crop_id"] = None

    for sub in sub_items:
        best_overlap = 0.0
        best_parent = None
        for main in main_items:
            overlap = _box_containment(sub["bbox"], main["bbox"])
            if overlap > best_overlap and overlap >= 0.40:
                best_overlap = overlap
                best_parent = main

        if best_parent is not None:
            sub["parent_crop_id"] = best_parent["crop_id"]
            best_parent["sub_parts"].append({
                "crop_id": sub["crop_id"],
                "class_name": sub["class_name"],
                "confidence": sub.get("confidence"),
            })

    return items

