"""
configs/food_classes.py
Single source of truth for the 20 trained food classes, index mappings,
and food-name aliases bridging checkpoint labels to USDA nutrition keys.

Ordering matches logs/class_to_idx.json and the trained weights in
models/best_model.pth (alphabetical order produced by
FoodDataset / prepare_food101.py).

NOTE: Class index 4 is "donut" (singular), whereas the official Food-101
dataset folder and USDA nutrition table use "donuts" (plural). As a result,
index 4 received no positive training examples in the existing checkpoint
(see audit report). FOOD_NAME_ALIASES maps "donut" -> "donuts" for nutrition
and portion lookups without altering the trained model weights or DB schema.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

# Exact training order verified against logs/class_to_idx.json and
# empirical inference on models/best_model.pth.
SELECTED_CLASSES: List[str] = [
    "apple_pie",                # 0
    "caesar_salad",             # 1
    "cheesecake",               # 2
    "chicken_wings",            # 3
    "donut",                    # 4  (see NOTE above)
    "french_fries",             # 5
    "fried_rice",               # 6
    "grilled_cheese_sandwich",  # 7
    "hamburger",                # 8
    "hot_dog",                  # 9
    "ice_cream",                # 10
    "omelette",                 # 11
    "pancakes",                 # 12
    "pizza",                    # 13
    "ramen",                    # 14
    "spaghetti_bolognese",      # 15
    "steak",                    # 16
    "sushi",                    # 17
    "tacos",                    # 18
    "waffles",                  # 19
]

# Explicit single-source-of-truth mappings
CLASS_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(SELECTED_CLASSES)}
IDX_TO_CLASS: Dict[int, str] = {idx: name for idx, name in enumerate(SELECTED_CLASSES)}
MODEL_CLASS_NAMES: List[str] = list(SELECTED_CLASSES)

# Alias map for nutrition & portion lookup (preserves 101-row USDA schema)
FOOD_NAME_ALIASES: Dict[str, str] = {
    "donut": "donuts",
}


def normalize_food_name(food_name: str) -> str:
    """Resolve known class-name aliases to canonical FOOD_NUTRITION keys."""
    if not food_name:
        return food_name
    key = food_name.strip().lower().replace(" ", "_")
    return FOOD_NAME_ALIASES.get(key, key)


def load_class_mapping(mapping_path: Optional[Path] = None) -> Tuple[List[str], Dict[str, int]]:
    """
    Load and validate the class mapping JSON saved during training.
    Falls back to the verified SELECTED_CLASSES ordering if missing/invalid.
    """
    if mapping_path is None:
        from configs.config import LOGS_DIR
        mapping_path = LOGS_DIR / "class_to_idx.json"

    mapping_path = Path(mapping_path)
    if mapping_path.exists():
        try:
            with open(mapping_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            if isinstance(raw, dict) and raw:
                pairs = sorted(raw.items(), key=lambda x: int(x[1]))
                indices = [int(v) for _, v in pairs]
                if indices == list(range(len(pairs))):
                    class_names = [str(k) for k, _ in pairs]
                    class_to_idx = {str(k): int(v) for k, v in pairs}
                    return class_names, class_to_idx
            log.warning(
                f"[Classes] Invalid mapping format in {mapping_path}; "
                "falling back to configs.food_classes.SELECTED_CLASSES."
            )
        except Exception as e:
            log.warning(
                f"[Classes] Failed to read {mapping_path}: {e}; "
                "falling back to configs.food_classes.SELECTED_CLASSES."
            )

    return list(SELECTED_CLASSES), dict(CLASS_TO_IDX)
