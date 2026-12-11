"""Write splits/aerialvg/train_zoom_both_kinds.jsonl: the train_3k items that have both a
clean and a repaired zoom episode (see boxbox/sft/zoom_data.py). Training on these items
once with each kind compares the two kinds on the same items.

Usage:
  uv run scripts/make_zoom_ablation_items.py
"""

import argparse
import json
from pathlib import Path

from boxbox.data import load_items
from boxbox.sft.zoom_data import load_zoom_traces
from prepare_aerialvg import write_jsonl  # scripts/prepare_aerialvg.py


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, default=Path("splits/aerialvg/train_3k.jsonl"))
    parser.add_argument("--traces", type=Path, default=Path("runs/aerialvg_train_3k"))
    parser.add_argument("--teacher", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--total-tokens-cap", type=int, default=8192)  # as in configs/zoom/
    parser.add_argument("--out", type=Path, default=Path("splits/aerialvg/train_zoom_both_kinds.jsonl"))
    args = parser.parse_args()

    clean = load_zoom_traces(args.traces, args.teacher, args.total_tokens_cap, kinds=("clean",))
    repaired = load_zoom_traces(args.traces, args.teacher, args.total_tokens_cap, kinds=("repaired",))
    both = {t["id"] for t in clean} & {t["id"] for t in repaired}

    items = [item for item in load_items(args.split) if item["id"] in both]
    write_jsonl(args.out, items)
    sizes = {s: sum(it["size"] == s for it in items) for s in ["small", "medium", "large"]}
    print(f"{len(items)} items -> {args.out} {json.dumps(sizes)}")


if __name__ == "__main__":
    main()
