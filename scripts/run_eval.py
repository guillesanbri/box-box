"""Run a grounding evaluation against an OpenAI-compatible server.

--tools none: single turn, no tools (boxbox/single_turn.py)
--tools zoom: multi-turn episode with the zoom tool (boxbox/agent.py)

Writes one JSON line per item to --out. If --out already exists, items that are
already in it are skipped, so an interrupted run can be resumed.

Usage:
  uv run scripts/run_eval.py --model Qwen/Qwen3.5-2B --thinking off --tools none \
      --split splits/val_300.jsonl --out runs/val_300/qwen3.5-2b_single_thinking-off.jsonl
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import OpenAI

from boxbox import agent, single_turn
from boxbox.data import load_items
from boxbox.metrics import SIZES


def first_per_bucket(items, n):
    """The first n // 3 items of each size bucket (keeps the subset size-balanced)."""
    per_bucket = n // 3
    return [it for size in SIZES for it in [x for x in items if x["size"] == size][:per_bucket]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--thinking", choices=["on", "off"], required=True)
    parser.add_argument("--tools", choices=["none", "zoom"], required=True)
    parser.add_argument("--drop-thinking", action="store_true",
                        help="multi-turn only: do not put earlier turns' thinking back in the context")
    parser.add_argument("--split", default="splits/val_300.jsonl")
    parser.add_argument("--out", required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--limit", type=int, help="use only this many items, the same number per size bucket")
    parser.add_argument("--concurrency", type=int, default=32, help="requests in flight at once")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "xhigh"],
                        help="Qwen3.8 only; not set = the model's default")
    args = parser.parse_args()

    items = load_items(args.split)
    if args.limit:
        items = first_per_bucket(items, args.limit)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.open()}
    todo = [it for it in items if it["id"] not in done]
    print(f"{len(items)} items, {len(done)} already in {out}, running {len(todo)}")

    client = OpenAI(base_url=args.base_url, api_key="unused", timeout=3600, max_retries=0)
    thinking = args.thinking == "on"

    def run(item):
        if args.tools == "none":
            return single_turn.run_item(client, args.model, item, thinking, args.seed, args.reasoning_effort)
        return agent.run_item(client, args.model, item, thinking, args.seed, args.reasoning_effort,
                              keep_thinking=not args.drop_thinking)

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool, out.open("a") as f:
        futures = [pool.submit(run, it) for it in todo]
        for i, future in enumerate(as_completed(futures), 1):
            record = future.result()
            f.write(json.dumps(record) + "\n")
            f.flush()
            zooms = f' zooms={record["n_zooms"]}' if "n_zooms" in record else ""
            print(f'[{i}/{len(todo)}] {record["id"]:>9} {record["size"]:>6} iou={record["iou"]:.2f}'
                  f' failure={record["failure"]}{zooms} tokens={record["completion_tokens"]} {record["seconds"]}s')


if __name__ == "__main__":
    main()
