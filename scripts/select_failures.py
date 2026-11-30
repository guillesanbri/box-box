"""Write the items of a split that a run got wrong (IoU < 0.5) to a new split file.

Every item of the split must have a record in the run, so an unfinished run is not
used by mistake.

Usage:
  uv run scripts/select_failures.py --split splits/aerialvg/train_3k.jsonl \
      --run runs/aerialvg_train_3k/pass1/qwen3.8-27b_single_thinking-on_seed-0.jsonl \
      --out runs/aerialvg_train_3k/pass1/failed_items.jsonl
"""

import argparse
import json

from boxbox.data import load_items


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    items = load_items(args.split)
    iou = {r["id"]: r["iou"] for r in load_items(args.run)}
    missing = [it["id"] for it in items if it["id"] not in iou]
    if missing:
        raise SystemExit(f"{len(missing)} items of {args.split} have no record in {args.run}")

    failed = [it for it in items if iou[it["id"]] < 0.5]
    with open(args.out, "w") as f:
        for it in failed:
            f.write(json.dumps(it) + "\n")
    print(f"{len(failed)} of {len(items)} items failed (IoU < 0.5), written to {args.out}")


if __name__ == "__main__":
    main()
