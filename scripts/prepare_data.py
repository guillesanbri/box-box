"""Build the DIOR-RSVG splits.

Input:  data/raw/dior_rsvg/Annotations/*.xml and the official {train,val,test}.txt
Output: splits/images_{train,val,test}.txt   one image filename per line
        splits/{train,val,test}_all.jsonl    every expression of those images
        splits/train_3k.jsonl, val_300.jsonl, test_1k.jsonl

Usage: uv run scripts/prepare_data.py
"""

import collections
import json
import random
import xml.etree.ElementTree as ET
from pathlib import Path

from boxbox.boxes import size_bucket

RAW_DIR = Path("data/raw/dior_rsvg")
OUT_DIR = Path("splits")
SEED = 0
IMAGE_FRACTIONS = {"train": 0.7, "val": 0.1, "test": 0.2}
SUBSETS = {"train_3k": ("train", 3000), "val_300": ("val", 300), "test_1k": ("test", 1000)}


def read_items():
    """One item per <object>. Item id = '<image stem>_<object index>'."""
    items = []
    for xml_path in sorted((RAW_DIR / "Annotations").glob("*.xml")):
        root = ET.parse(xml_path).getroot()
        image = root.find("filename").text
        width = int(root.find("size/width").text)
        height = int(root.find("size/height").text)
        for k, obj in enumerate(root.findall("object")):
            b = obj.find("bndbox")
            box = [int(float(b.find(t).text)) for t in ("xmin", "ymin", "xmax", "ymax")]
            items.append({
                "id": f"{Path(image).stem}_{k}",
                "dataset": "dior_rsvg",
                "image": image,
                "width": width,
                "height": height,
                "expression": obj.find("description").text.strip(),
                "category": obj.find("name").text,
                "box": box,  # pixels, [x1, y1, x2, y2]
                "size": size_bucket(box),
            })
    return items


def official_split_shared_images(items):
    """Number of images the official split shares between each pair of splits.

    The official .txt files are indices into the items in the order read_items() returns them.
    """
    images = {}
    for name in ("train", "val", "test"):
        idx = [int(x) for x in (RAW_DIR / f"{name}.txt").read_text().split()]
        images[name] = {items[i]["image"] for i in idx}
    return {
        f"{a}-{b}": len(images[a] & images[b])
        for a, b in [("train", "val"), ("train", "test"), ("val", "test")]
    }


def remove_duplicates(items):
    """Drop every item whose (image, expression) pair appears more than once."""
    counts = collections.Counter((it["image"], it["expression"].lower()) for it in items)
    kept = [it for it in items if counts[(it["image"], it["expression"].lower())] == 1]
    return kept, len(items) - len(kept)


def split_images(items, rng):
    images = sorted(set(it["image"] for it in items))
    rng.shuffle(images)
    n_train = round(IMAGE_FRACTIONS["train"] * len(images))
    n_val = round(IMAGE_FRACTIONS["val"] * len(images))
    return {
        "train": sorted(images[:n_train]),
        "val": sorted(images[n_train:n_train + n_val]),
        "test": sorted(images[n_train + n_val:]),
    }


def balanced_subset(items, n, rng):
    """n items: one third per size bucket, at most one item per image."""
    remaining = {"small": n // 3, "medium": n // 3, "large": n - 2 * (n // 3)}
    candidates = list(items)
    rng.shuffle(candidates)
    chosen, used_images = [], set()
    for it in candidates:
        if remaining[it["size"]] > 0 and it["image"] not in used_images:
            chosen.append(it)
            used_images.add(it["image"])
            remaining[it["size"]] -= 1
    assert len(chosen) == n, f"not enough items: {remaining}"
    return sorted(chosen, key=lambda it: it["id"])


def write_jsonl(path, items):
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")


def size_report(items):
    counts = collections.Counter(it["size"] for it in items)
    return ", ".join(f"{s} {counts[s] / len(items):.0%}" for s in ("small", "medium", "large"))


def main():
    items = read_items()
    print(f"Read {len(items)} items from {len(set(it['image'] for it in items))} images")
    print("Official split, shared images:", official_split_shared_images(items))

    items, n_dup = remove_duplicates(items)
    print(f"Removed {n_dup} items with a duplicated (image, expression) pair")
    print("Target sizes (all items):", size_report(items))

    rng = random.Random(SEED)
    OUT_DIR.mkdir(exist_ok=True)
    by_split = {}
    for name, imgs in split_images(items, rng).items():
        img_set = set(imgs)
        by_split[name] = [it for it in items if it["image"] in img_set]
        (OUT_DIR / f"images_{name}.txt").write_text("\n".join(imgs) + "\n")
        write_jsonl(OUT_DIR / f"{name}_all.jsonl", by_split[name])
        print(f"{name}: {len(imgs)} images, {len(by_split[name])} items")

    for subset, (split, n) in SUBSETS.items():
        chosen = balanced_subset(by_split[split], n, rng)
        write_jsonl(OUT_DIR / f"{subset}.jsonl", chosen)
        print(f"{subset}: {len(chosen)} items ({size_report(chosen)})")


if __name__ == "__main__":
    main()
