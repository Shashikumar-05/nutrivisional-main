from pathlib import Path
import shutil
import random
import json

from configs.config import RAW_DATA_DIR, PROCESSED_DIR
from configs.food_classes import SELECTED_CLASSES, CLASS_TO_IDX

# =========================
# CONFIGURATION
# =========================
RAW_ROOT = RAW_DATA_DIR / "food-101"
OUTPUT_ROOT = PROCESSED_DIR

VAL_SPLIT = 0.15
RANDOM_SEED = 42

random.seed(RANDOM_SEED)

# =========================
# PATHS
# =========================
IMAGES_DIR = RAW_ROOT / "images"
META_DIR = RAW_ROOT / "meta"

TRAIN_TXT = META_DIR / "train.txt"
TEST_TXT = META_DIR / "test.txt"

# =========================
# HELPERS
# =========================
def read_split_file(path):
    with open(path, "r") as f:
        return [line.strip() for line in f.readlines()]


def ensure_dir(path):
    path.mkdir(parents=True, exist_ok=True)


def copy_image(rel_path, split):
    cls = rel_path.split("/")[0]
    img_name = rel_path.split("/")[1] + ".jpg"

    src = IMAGES_DIR / f"{rel_path}.jpg"
    dst = OUTPUT_ROOT / split / cls / img_name

    ensure_dir(dst.parent)
    shutil.copy2(src, dst)


# =========================
# MAIN
# =========================
print("Preparing Food-101 subset...")

# Clean previous processed dataset
if OUTPUT_ROOT.exists():
    shutil.rmtree(OUTPUT_ROOT)

ensure_dir(OUTPUT_ROOT)

# Read official splits
train_items = read_split_file(TRAIN_TXT)
test_items = read_split_file(TEST_TXT)

# Filter selected classes
selected_set = set(SELECTED_CLASSES)
train_items = [x for x in train_items if x.split("/")[0] in selected_set]
test_items = [x for x in test_items if x.split("/")[0] in selected_set]

missing_train = sorted(selected_set - {x.split("/")[0] for x in train_items})
if missing_train:
    print(f"WARNING: Classes missing from train.txt (0 images matched): {missing_train}")

# Group training items by class
grouped = {}
for item in train_items:
    cls = item.split("/")[0]
    grouped.setdefault(cls, []).append(item)

# Create train/val split
final_train = []
final_val = []

for cls, items in grouped.items():
    random.shuffle(items)
    n_val = max(1, int(len(items) * VAL_SPLIT))
    final_val.extend(items[:n_val])
    final_train.extend(items[n_val:])

# Copy files
for item in final_train:
    copy_image(item, "train")

for item in final_val:
    copy_image(item, "val")

for item in test_items:
    copy_image(item, "test")

# Save class mapping (single source of truth)
class_to_idx = dict(CLASS_TO_IDX)
with open(OUTPUT_ROOT / "class_to_idx.json", "w") as f:
    json.dump(class_to_idx, f, indent=2)

# Summary
print("\nDataset prepared successfully!")
print(f"Classes: {len(SELECTED_CLASSES)}")
print(f"Train images: {len(final_train)}")
print(f"Validation images: {len(final_val)}")
print(f"Test images: {len(test_items)}")
print(f"Saved to: {OUTPUT_ROOT}")