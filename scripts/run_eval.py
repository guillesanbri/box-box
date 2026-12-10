"""Run a referring expression comprehension (REC) evaluation against an OpenAI-compatible server.

--tools none: single turn, no tools (boxbox/single_turn.py)
--tools zoom: multi-turn episode with the zoom tool (boxbox/agent.py)

Writes one JSON line per item to --out. If --out already exists, items that are
already in it are skipped, so an interrupted run can be resumed.

A request that fails (server error, timeout, lost connection) is written as a
record with failure "request_error" and the error message; the other items keep
running. On the next run with the same --out, those items are run again.

Usage:
  uv run scripts/run_eval.py --model Qwen/Qwen3.5-2B --thinking off --tools none \
      --split splits/val_300.jsonl --out runs/val_300/qwen3.5-2b_single_thinking-off.jsonl

A fine-tuned checkpoint (a folder served with scripts/serve_vllm.sh; served under its path),
with its base model's sampling settings:
  uv run scripts/run_eval.py --model runs/sft/RUN/checkpoints/step-N --sampling-model Qwen/Qwen3.5-0.8B \
      --thinking on --tools none --split splits/aerialvg/val_300.jsonl --out runs/sft/RUN/eval/step-N_val_300.jsonl

Through OpenRouter (models in boxbox.models.OPENROUTER_MODELS), with the key in OPENAI_API_KEY:
  OPENAI_API_KEY=... uv run scripts/run_eval.py --model qwen/qwen3.8-flash --thinking on --tools zoom \
      --base-url https://openrouter.ai/api/v1 --split splits/aerialvg/val_300.jsonl --out ...
"""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from openai import APIError, OpenAI

from boxbox import agent, single_turn
from boxbox.data import load_items
from boxbox.metrics import SIZES


def first_per_bucket(items, n):
    """The first n // 3 items of each size bucket (keeps the subset size-balanced)."""
    per_bucket = n // 3
    return [it for size in SIZES for it in [x for x in items if x["size"] == size][:per_bucket]]


def request_error_record(item, args, error):
    """The record for an item whose request failed: no answer, IoU 0, and the error message."""
    record = {
        "id": item["id"],
        "dataset": item["dataset"],
        "image": item["image"],
        "expression": item["expression"],
        "size": item["size"],
        "label_box": item["box"],
        "model": args.model,
        "thinking": args.thinking == "on",
        "seed": args.seed,
        "error": f"{type(error).__name__}: {error}",
        "content": None,
        "completion_tokens": 0,
        "seconds": None,
        "pred_box": None,
        "iou": 0.0,
        "failure": "request_error",
    }
    if args.tools == "zoom":
        record["n_zooms"] = 0
    return record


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
    parser.add_argument("--sampling-model",
                        help="use this model's sampling settings (for a fine-tuned checkpoint, its base model); "
                             "single turn only")
    args = parser.parse_args()
    if args.sampling_model and args.tools != "none":
        parser.error("--sampling-model is only supported with --tools none")

    items = load_items(args.split)
    if args.limit:
        items = first_per_bucket(items, args.limit)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    records = [json.loads(line) for line in out.open()] if out.exists() else []
    kept = [r for r in records if r["failure"] != "request_error"]
    if len(kept) < len(records):
        print(f"{len(records) - len(kept)} items in {out} had a request error: removing them to run them again")
        out.write_text("".join(json.dumps(r) + "\n" for r in kept))
    done = {r["id"] for r in kept}
    todo = [it for it in items if it["id"] not in done]
    print(f"{len(items)} items, {len(done)} already in {out}, running {len(todo)}")

    # our vLLM server needs no key; for an API, pass it in OPENAI_API_KEY
    client = OpenAI(base_url=args.base_url, api_key=os.environ.get("OPENAI_API_KEY", "unused"), timeout=5400, max_retries=0)
    thinking = args.thinking == "on"

    def run(item):
        try:
            if args.tools == "none":
                return single_turn.run_item(client, args.model, item, thinking, args.seed, args.reasoning_effort,
                                            args.sampling_model)
            return agent.run_item(client, args.model, item, thinking, args.seed, args.reasoning_effort,
                                  keep_thinking=not args.drop_thinking)
        except APIError as error:
            return request_error_record(item, args, error)

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool, out.open("a") as f:
        futures = [pool.submit(run, it) for it in todo]
        for i, future in enumerate(as_completed(futures), 1):
            record = future.result()
            f.write(json.dumps(record) + "\n")
            f.flush()
            zooms = f' zooms={record["n_zooms"]}' if "n_zooms" in record else ""
            print(f'[{i}/{len(todo)}] {record["id"]:>9} {record["size"]:>6} iou={record["iou"]:.2f}'
                  f' failure={record["failure"]}{zooms} tokens={record["completion_tokens"]} {record["seconds"]}s')
            if record["failure"] == "request_error":
                print(f'    {record["error"]}')


if __name__ == "__main__":
    main()
