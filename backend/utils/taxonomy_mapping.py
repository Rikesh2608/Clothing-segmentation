"""Virtual Taxonomy Mapping for iMaterialist FGVC7 46-Class Ontology.

Consolidates 46 fine-grained apparel classes into 17 intuitive, balanced
macro-categories for e-commerce and visual search without requiring model
retraining.

Key Capabilities:
1. Zero-retraining ontology reduction (46 classes -> 17 macro categories, a 63% reduction).
2. Bi-directional mapping (raw <-> consolidated).
3. Softmax probability aggregation across synonymous classes (e.g. shirt + t-shirt).
4. Super-category hierarchical groupings for faceted discovery.
"""
from __future__ import annotations

from typing import Optional
import numpy as np


# Definition of the 17 Consolidated Categories
CONSOLIDATED_TAXONOMY: dict[str, dict] = {
    "Tops & Shirts": {
        "id": "tops_and_shirts",
        "name": "Tops & Shirts",
        "supercategory": "Upper Body Garments",
        "icon": "👔",
        "description": "Button-down shirts, blouses, t-shirts, tops, and casual sweatshirts.",
        "members": ["shirt, blouse", "top, t-shirt, sweatshirt"],
    },
    "Sweaters & Knitwear": {
        "id": "sweaters_and_knitwear",
        "name": "Sweaters & Knitwear",
        "supercategory": "Upper Body Garments",
        "icon": "🧶",
        "description": "Knit pullovers, sweaters, cardigans, and woollen tops.",
        "members": ["sweater", "cardigan"],
    },
    "Jackets & Outerwear": {
        "id": "jackets_and_outerwear",
        "name": "Jackets & Outerwear",
        "supercategory": "Outerwear & Layers",
        "icon": "🧥",
        "description": "Tailored blazers, jackets, utility vests, winter coats, and capes.",
        "members": ["jacket", "vest", "coat", "cape"],
    },
    "Dresses & Jumpsuits": {
        "id": "dresses_and_jumpsuits",
        "name": "Dresses & Jumpsuits",
        "supercategory": "Full Body Garments",
        "icon": "👗",
        "description": "One-piece dresses, gowns, and full jumpsuits/rompers.",
        "members": ["dress", "jumpsuit"],
    },
    "Pants & Trousers": {
        "id": "pants_and_trousers",
        "name": "Pants & Trousers",
        "supercategory": "Lower Body Garments",
        "icon": "👖",
        "description": "Denim jeans, tailored trousers, chinos, and sweatpants.",
        "members": ["pants"],
    },
    "Shorts": {
        "id": "shorts",
        "name": "Shorts",
        "supercategory": "Lower Body Garments",
        "icon": "🩳",
        "description": "Casual, athletic, and tailored shorts.",
        "members": ["shorts"],
    },
    "Skirts": {
        "id": "skirts",
        "name": "Skirts",
        "supercategory": "Lower Body Garments",
        "icon": "💃",
        "description": "Mini, midi, pleated, and maxi skirts.",
        "members": ["skirt"],
    },
    "Footwear": {
        "id": "footwear",
        "name": "Footwear",
        "supercategory": "Footwear & Legs",
        "icon": "👞",
        "description": "Leather shoes, dress shoes, sneakers, boots, and sandals.",
        "members": ["shoe"],
    },
    "Hosiery & Socks": {
        "id": "hosiery_and_socks",
        "name": "Hosiery & Socks",
        "supercategory": "Footwear & Legs",
        "icon": "🧦",
        "description": "Crew/ankle socks, sheer tights, stockings, and leg warmers.",
        "members": ["sock", "tights, stockings", "leg warmer"],
    },
    "Bags & Wallets": {
        "id": "bags_and_wallets",
        "name": "Bags & Wallets",
        "supercategory": "Accessories & Carries",
        "icon": "👜",
        "description": "Handbags, shoulder bags, totes, clutches, and wallets.",
        "members": ["bag, wallet"],
    },
    "Headwear & Eyewear": {
        "id": "headwear_and_eyewear",
        "name": "Headwear & Eyewear",
        "supercategory": "Head & Face",
        "icon": "👒",
        "description": "Hats, caps, sunglasses, spectacles, headbands, and hair accessories.",
        "members": ["hat", "glasses", "headband, head covering, hair accessory"],
    },
    "Neckwear & Scarves": {
        "id": "neckwear_and_scarves",
        "name": "Neckwear & Scarves",
        "supercategory": "Neck & Chest",
        "icon": "🧣",
        "description": "Neckties, bowties, winter scarves, and silk bandanas.",
        "members": ["tie", "scarf"],
    },
    "Belts & Handwear": {
        "id": "belts_and_handwear",
        "name": "Belts & Handwear",
        "supercategory": "Small Accessories",
        "icon": "⌚",
        "description": "Waist belts, leather/knit gloves, wristwatches, and umbrellas.",
        "members": ["belt", "glove", "watch", "umbrella"],
    },
    "Collars & Necklines": {
        "id": "collars_and_necklines",
        "name": "Collars & Necklines",
        "supercategory": "Garment Sub-Parts",
        "icon": "✂️",
        "description": "Shirt collars, suit lapels, decorative necklines, and attached hoods.",
        "members": ["collar", "lapel", "neckline", "hood"],
    },
    "Sleeves & Pockets": {
        "id": "sleeves_and_pockets",
        "name": "Sleeves & Pockets",
        "supercategory": "Garment Sub-Parts",
        "icon": "🪡",
        "description": "Garment sleeves, patch/welt pockets, and shoulder epaulettes.",
        "members": ["sleeve", "pocket", "epaulette"],
    },
    "Closures & Fasteners": {
        "id": "closures_and_fasteners",
        "name": "Closures & Fasteners",
        "supercategory": "Hardware & Closures",
        "icon": "🔗",
        "description": "Functional zippers and belt/strap buckles.",
        "members": ["zipper", "buckle"],
    },
    "Trims & Embellishments": {
        "id": "trims_and_embellishments",
        "name": "Trims & Embellishments",
        "supercategory": "Decorative Details",
        "icon": "✨",
        "description": "Decorative appliques, beads, bows, ribbon fringes, rivets, ruffles, sequins, and tassels.",
        "members": [
            "applique", "bead", "bow", "flower", "fringe",
            "ribbon", "rivet", "ruffle", "sequin", "tassel",
        ],
    },
}

# Inverted mapping: raw FGVC7 class name -> consolidated category name
RAW_TO_CONSOLIDATED: dict[str, str] = {}
for cat_name, info in CONSOLIDATED_TAXONOMY.items():
    for member in info["members"]:
        RAW_TO_CONSOLIDATED[member] = cat_name

# Handle background
RAW_TO_CONSOLIDATED["background"] = "Background"


def map_raw_to_consolidated(raw_class: str) -> str:
    """Map a raw FGVC7 class string to its consolidated category name."""
    if not raw_class:
        return "Unknown"
    return RAW_TO_CONSOLIDATED.get(raw_class.strip(), raw_class)


def get_member_classes(category_name: str) -> list[str]:
    """Return all raw FGVC7 classes belonging to a consolidated or raw category.

    If category_name is consolidated (e.g. 'Tops & Shirts'), returns
    ['shirt, blouse', 'top, t-shirt, sweatshirt'].
    If category_name is already a raw class (e.g. 'pants'), returns ['pants'].
    """
    if category_name in CONSOLIDATED_TAXONOMY:
        return list(CONSOLIDATED_TAXONOMY[category_name]["members"])
    return [category_name]


def is_consolidated(category_name: str) -> bool:
    """Check if the given category string corresponds to a consolidated category."""
    return category_name in CONSOLIDATED_TAXONOMY


def get_all_consolidated_categories() -> list[str]:
    """Return list of all 17 consolidated category names."""
    return list(CONSOLIDATED_TAXONOMY.keys())


def aggregate_probabilities(
    probs: np.ndarray,
    class_names: list[str],
) -> dict[str, float]:
    """Aggregate per-pixel or per-crop softmax probabilities across member classes.

    Args:
        probs: 1D array of class probabilities (length == len(class_names))
        class_names: List of class names ordered by class index

    Returns:
        dict mapping consolidated_category -> summed probability
    """
    aggregated: dict[str, float] = {cat: 0.0 for cat in CONSOLIDATED_TAXONOMY.keys()}

    for p, name in zip(probs, class_names):
        if name == "background":
            continue
        c_cat = map_raw_to_consolidated(name)
        if c_cat in aggregated:
            aggregated[c_cat] += float(p)

    return {k: round(v, 4) for k, v in aggregated.items()}


def compute_consolidated_confidence(
    crop_mask: np.ndarray,
    crop_bbox: tuple[int, int, int, int],
    probs: np.ndarray,
    class_names: list[str],
    consolidated_cat: str,
) -> float:
    """Compute the aggregated probability of the macro category within the crop mask.

    Aggregates probability mass across synonymous/member classes (e.g. shirt + t-shirt)
    to eliminate false uncertainty caused by fine-grained class splitting.
    """
    members = set(get_member_classes(consolidated_cat))
    member_indices = [i for i, name in enumerate(class_names) if name in members]
    if not member_indices or probs is None:
        return 0.0

    x1, y1, x2, y2 = crop_bbox
    # probs shape: (num_classes, H, W)
    crop_probs = probs[member_indices, y1:y2, x1:x2]
    if crop_mask.shape != crop_probs.shape[1:]:
        import cv2
        crop_mask = cv2.resize(crop_mask.astype(np.uint8), (crop_probs.shape[2], crop_probs.shape[1])) > 0

    summed_per_pixel = crop_probs[:, crop_mask].sum(axis=0)
    if len(summed_per_pixel) == 0:
        return 0.0
    return round(float(summed_per_pixel.mean()), 4)


def get_taxonomy_overview(catalog_counts: Optional[dict[str, int]] = None) -> dict:
    """Produce a complete JSON-serializable overview of the virtual taxonomy.

    Includes supercategories, icons, member counts, and optional catalog statistics.
    """
    categories = []
    total_raw_mapped = 0

    for name, info in CONSOLIDATED_TAXONOMY.items():
        member_list = info["members"]
        total_raw_mapped += len(member_list)

        cat_total_items = 0
        member_stats = []
        for m in member_list:
            cnt = catalog_counts.get(m, 0) if catalog_counts else 0
            cat_total_items += cnt
            member_stats.append({"name": m, "item_count": cnt})

        categories.append({
            "id": info["id"],
            "name": name,
            "supercategory": info["supercategory"],
            "icon": info["icon"],
            "description": info["description"],
            "member_count": len(member_list),
            "members": member_stats if catalog_counts else member_list,
            "total_items": cat_total_items,
        })

    # Group by supercategory
    supercategories: dict[str, list[dict]] = {}
    for c in categories:
        sc = c["supercategory"]
        if sc not in supercategories:
            supercategories[sc] = []
        supercategories[sc].append(c)

    return {
        "total_raw_classes": total_raw_mapped,
        "total_consolidated_categories": len(CONSOLIDATED_TAXONOMY),
        "reduction_percentage": round((1.0 - (len(CONSOLIDATED_TAXONOMY) / total_raw_mapped)) * 100, 1),
        "categories": categories,
        "supercategories": supercategories,
    }
