"""Write splits/aerialvg/train_300.jsonl: 300 items of train_3k (the SFT train items),
balanced by size like val_300. Scoring a fine-tuned model on it and on val_300 shows how
much of its gain is memorization of the train items.

Usage:
  uv run scripts/make_train_subset.py
"""

import argparse
import json
import random
from pathlib import Path

from boxbox.data import load_items
from prepare_aerialvg import balanced_subset, write_jsonl  # scripts/prepare_aerialvg.py


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, default=Path("splits/aerialvg/train_3k.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("splits/aerialvg/train_300.jsonl"))
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    items = balanced_subset(load_items(args.split), args.n, random.Random(args.seed))
    write_jsonl(args.out, items)
    sizes = {s: sum(it["size"] == s for it in items) for s in ["small", "medium", "large"]}
    print(f"{len(items)} items -> {args.out} {json.dumps(sizes)}")


if __name__ == "__main__":
    main()
