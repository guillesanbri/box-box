"""Build RefDrone items.

Input:  data/raw/refdrone/RefDrone_{train,val,test}_mdetr.json   (HF sunzc-sunny/RefDrone)
        data/raw/visdrone/VisDrone2019-DET-{train,val,test-dev}/images/   (VisDrone2019-DET)
Output: splits/refdrone/{train,val,test}_all.jsonl   every expression, all its target boxes
        splits/refdrone/val_single.jsonl             single-target expressions, one per image

Usage: uv run scripts/prepare_refdrone.py
"""

import collections
import json
import random
from pathlib import Path

from PIL import Image

from boxbox.boxes import size_bucket
from boxbox.data import IMAGE_DIRS

RAW_DIR = Path("data/raw/refdrone")
OUT_DIR = Path("splits/refdrone")
VISDRONE_FOLDER = {"train": "VisDrone2019-DET-train", "val": "VisDrone2019-DET-val", "test": "VisDrone2019-DET-test-dev"}
SEED = 0
# VisDrone category ids, as used in the annotations' category_id (as strings).
# The "categories" list inside the RefDrone json is numbered from 0 and does not match them.
VISDRONE_CATEGORIES = {1: "pedestrian", 2: "people", 3: "bicycle", 4: "car", 5: "van", 6: "truck",
                       7: "tricycle", 8: "awning-tricycle", 9: "bus", 10: "motor", 11: "others"}


def read_split(split):
    data = json.loads((RAW_DIR / f"RefDrone_{split}_mdetr.json").read_text())
    targets = collections.defaultdict(list)
    for ann in data["annotations"]:
        if not ann["empty"]:
            targets[ann["image_id"]].append(ann)

    items = []
    for entry in data["images"]:
        anns = targets[entry["id"]]
        boxes = [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]
                 for a in anns]  # [x, y, w, h] -> [x1, y1, x2, y2]
        items.append({
            "id": f"refdrone_{split}_{entry['id']}",
            "dataset": "refdrone",
            "image": f"{VISDRONE_FOLDER[split]}/images/{entry['file_name']}",
            "width": entry["width"],
            "height": entry["height"],
            "expression": entry["caption"].strip(),
            "categories": [VISDRONE_CATEGORIES[int(a["category_id"])] for a in anns],
            "boxes": boxes,  # pixels, [x1, y1, x2, y2]; empty list = no target
        })
    return items


def check_images(items):
    """Every image exists and has the size the annotation says."""
    sizes = {}
    for it in items:
        if it["image"] not in sizes:
            sizes[it["image"]] = Image.open(IMAGE_DIRS["refdrone"] / it["image"]).size
        assert sizes[it["image"]] == (it["width"], it["height"]), it["image"]
    return len(sizes)


def to_single_target(item):
    """The single-target item format used by the v0 harness: one 'box' and its size bucket."""
    single = {k: v for k, v in item.items() if k not in ("boxes", "categories")}
    single["category"] = item["categories"][0]
    single["box"] = item["boxes"][0]
    single["size"] = size_bucket(item["boxes"][0])
    return single


def write_jsonl(path, items):
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_split = {}
    for split in ("train", "val", "test"):
        items = read_split(split)
        n_images = check_images(items)
        n_targets = collections.Counter(min(len(it["boxes"]), 2) for it in items)
        print(f"{split}: {len(items)} expressions over {n_images} images (all found, sizes match); "
              f"no target {n_targets[0]}, one {n_targets[1]}, several {n_targets[2]}")
        write_jsonl(OUT_DIR / f"{split}_all.jsonl", items)
        by_split[split] = items

    sequences = {s: {Path(it["image"]).name.split("_")[0] for it in items} for s, items in by_split.items()}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        print(f"VisDrone sequences shared {a}-{b}: {len(sequences[a] & sequences[b])}")

    rng = random.Random(SEED)
    per_image = collections.defaultdict(list)
    for it in by_split["val"]:
        if len(it["boxes"]) == 1:
            per_image[it["image"]].append(it)
    val_single = sorted((to_single_target(rng.choice(per_image[img])) for img in sorted(per_image)),
                        key=lambda it: it["id"])
    write_jsonl(OUT_DIR / "val_single.jsonl", val_single)
    sizes = collections.Counter(it["size"] for it in val_single)
    print(f"val_single: {len(val_single)} items, sizes {dict(sizes)}")


if __name__ == "__main__":
    main()
