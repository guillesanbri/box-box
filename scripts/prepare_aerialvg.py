"""Build the AerialVG splits.

Input:  data/raw/aerialvg/annotation/vg_{train,val,test}_odvg.jsonl   (HF IPEC-COMMUNITY/AerialVG, gated)
        data/raw/visdrone/VisDrone2019-DET-*/images/                    (the images are VisDrone frames)
Output: splits/aerialvg/groups_{train,val,test}.txt   VisDrone groups (sequence ids) per split
        splits/aerialvg/{train,val,test}_all.jsonl    every caption of those groups
        splits/aerialvg/train_3k.jsonl, val_300.jsonl, test_1k.jsonl

The official AerialVG files are pooled and re-split by VisDrone group (the first
part of the VisDrone file name): images of one group show the same place.

Usage: uv run scripts/prepare_aerialvg.py
"""

import collections
import json
import random
from pathlib import Path

from PIL import Image

from boxbox.boxes import size_bucket
from boxbox.data import IMAGE_DIRS

RAW_DIR = Path("data/raw/aerialvg/annotation")
OUT_DIR = Path("splits/aerialvg")
SEED = 0
GROUP_FRACTIONS = {"train": 0.7, "val": 0.1, "test": 0.2}  # target share of images per split
SUBSETS = {"train_3k": ("train", 3000), "val_300": ("val", 300), "test_1k": ("test", 1000)}
MAX_PER_IMAGE = 2  # captions per image in a subset (test has only 979 images for test_1k)


def find_visdrone_images():
    """VisDrone file name -> path relative to the VisDrone directory."""
    paths = {}
    for path in IMAGE_DIRS["aerialvg"].glob("VisDrone2019-DET-*/images/*.jpg"):
        paths[path.name] = str(path.relative_to(IMAGE_DIRS["aerialvg"]))
    return paths


def read_items(visdrone_paths):
    rows = [json.loads(line) for split in ("train", "val", "test")
            for line in open(RAW_DIR / f"vg_{split}_odvg.jsonl")]
    items = []
    for row in rows:
        visdrone_name = row["filename"].split("_", 1)[1]  # "<index>_<VisDrone name>"
        target, *references = row["grounding"]["regions"]
        box = [round(v, 1) for v in target["bbox"]]
        items.append({
            "dataset": "aerialvg",
            "image": visdrone_paths[visdrone_name],
            "aerialvg_file": row["filename"],
            "group": visdrone_name.split("_")[0],
            "width": row["width"],
            "height": row["height"],
            "expression": row["grounding"]["caption"].strip(),
            "target_phrase": target["phrase"],
            "references": [{"phrase": r["phrase"], "relation": r.get("realation"),
                            "box": [round(v, 1) for v in r["bbox"]]} for r in references],
            "box": box,  # pixels, [x1, y1, x2, y2]
            "size": size_bucket(box),
        })
    return items


def drop_wrong_sizes(items):
    """Drop images whose size in the annotation differs from the real image."""
    real = {}
    for it in items:
        if it["image"] not in real:
            real[it["image"]] = Image.open(IMAGE_DIRS["aerialvg"] / it["image"]).size
    wrong = {img for img, size in real.items()
             if any(size != (it["width"], it["height"]) for it in items if it["image"] == img)}
    return [it for it in items if it["image"] not in wrong], wrong


def drop_duplicates(items):
    """Drop every (image, caption) pair that appears more than once (same text, different targets)."""
    counts = collections.Counter((it["image"], it["expression"].lower()) for it in items)
    kept = [it for it in items if counts[(it["image"], it["expression"].lower())] == 1]
    return kept, len(items) - len(kept)


def add_ids(items):
    """Id = '<VisDrone image stem>_<k>', k = position of the caption among the image's captions (sorted)."""
    items.sort(key=lambda it: (it["image"], it["expression"]))
    counter = collections.Counter()
    for it in items:
        stem = Path(it["image"]).stem
        it["id"] = f"{stem}_{counter[stem]}"
        counter[stem] += 1
    return [{"id": it["id"], **{k: v for k, v in it.items() if k != "id"}} for it in items]


def split_groups(items, rng):
    """Largest groups first, each into the split that is furthest below its target share of images."""
    images = collections.defaultdict(set)
    for it in items:
        images[it["group"]].add(it["image"])
    groups = sorted(images)
    rng.shuffle(groups)  # random order among groups of equal size
    groups.sort(key=lambda g: len(images[g]), reverse=True)
    total = sum(len(v) for v in images.values())
    assigned = {split: [] for split in GROUP_FRACTIONS}
    count = {split: 0 for split in GROUP_FRACTIONS}
    for g in groups:
        split = max(GROUP_FRACTIONS, key=lambda s: GROUP_FRACTIONS[s] * total - count[s])
        assigned[split].append(g)
        count[split] += len(images[g])
    return assigned


def balanced_subset(items, n, rng):
    """n items: one third per size bucket, at most MAX_PER_IMAGE items per image."""
    remaining = {"small": n // 3, "medium": n // 3, "large": n - 2 * (n // 3)}
    candidates = list(items)
    rng.shuffle(candidates)
    chosen, per_image = [], collections.Counter()
    for it in candidates:
        if remaining[it["size"]] > 0 and per_image[it["image"]] < MAX_PER_IMAGE:
            chosen.append(it)
            per_image[it["image"]] += 1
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
    items = read_items(find_visdrone_images())
    print(f"Read {len(items)} captions from {len(set(it['image'] for it in items))} images")
    items, wrong = drop_wrong_sizes(items)
    print(f"Dropped images whose annotated size is wrong: {sorted(wrong)}")
    items, n_dup = drop_duplicates(items)
    print(f"Dropped {n_dup} captions whose (image, caption) pair appears more than once")
    items = add_ids(items)
    print(f"Kept {len(items)} captions. Target sizes: {size_report(items)}")

    rng = random.Random(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    by_split = {}
    for split, groups in split_groups(items, rng).items():
        group_set = set(groups)
        by_split[split] = [it for it in items if it["group"] in group_set]
        n_images = len({it["image"] for it in by_split[split]})
        group_sizes = collections.Counter(it["group"] for it in by_split[split])
        biggest = max(group_sizes.values()) / len(by_split[split])
        (OUT_DIR / f"groups_{split}.txt").write_text("\n".join(sorted(groups)) + "\n")
        write_jsonl(OUT_DIR / f"{split}_all.jsonl", by_split[split])
        print(f"{split}: {len(groups)} groups, {n_images} images, {len(by_split[split])} captions "
              f"(largest group = {biggest:.0%} of the captions)")

    for subset, (split, n) in SUBSETS.items():
        chosen = balanced_subset(by_split[split], n, rng)
        write_jsonl(OUT_DIR / f"{subset}.jsonl", chosen)
        print(f"{subset}: {len(chosen)} items ({size_report(chosen)})")


if __name__ == "__main__":
    main()
