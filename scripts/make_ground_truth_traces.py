"""Write "traces" made from the dataset labels instead of a teacher: no reasoning,
and the answer is the label box, in the format the teacher answers in.

They have the fields the SFT data loading uses, in a file named like a teacher's
thinking-off run (ground-truth_single_thinking-off.jsonl), so an SFT config trains on
them with `teacher: "ground-truth"`, `thinking: false` and the folder as train_traces /
val_traces. Thinking off: the prompt ends with an empty think block, and the model
learns to answer directly. That is the baseline without a teacher: does the teacher's
reasoning add anything over the labels?

prompt_tokens are copied from the teacher's records of the same item (same prompt and
image), completion_tokens are counted with the tokenizer: the SFT data loading uses them
for its length caps and for sorting batches by length.

Usage:
  # every item of the split
  uv run scripts/make_ground_truth_traces.py --split splits/aerialvg/train_3k.jsonl \
      --teacher-traces runs/aerialvg_train_3k --out runs/ground_truth/aerialvg_train_3k_all
  # only the items the teacher has a valid trace for (same items as the teacher's SFT data)
  uv run scripts/make_ground_truth_traces.py --split splits/aerialvg/train_3k.jsonl \
      --teacher-traces runs/aerialvg_train_3k --out runs/ground_truth/aerialvg_train_3k_traced --items traced
  # only the items without one (to train on teacher traces + labels for the rest)
  uv run scripts/make_ground_truth_traces.py --split splits/aerialvg/train_3k.jsonl \
      --teacher-traces runs/aerialvg_train_3k --out runs/ground_truth/aerialvg_train_3k_untraced --items untraced
"""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from boxbox.boxes import MODEL_SCALE
from boxbox.data import load_items
from boxbox.sft.data import load_valid_single_pass_traces
from boxbox.single_turn import prompt_for


def label_answer(item):
    """The label box in model coordinates (0..1000, integers), written like the teacher's answers."""
    x1, y1, x2, y2 = item["box"]
    sx, sy = MODEL_SCALE / item["width"], MODEL_SCALE / item["height"]
    box = [round(x1 * sx), round(y1 * sy), round(x2 * sx), round(y2 * sy)]
    entry = json.dumps({"bbox_2d": box, "label": item["expression"]})
    return f"```json\n[\n\t{entry}\n]\n```"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--teacher-traces", type=Path, required=True, help="folder with the teacher's records")
    parser.add_argument("--teacher", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--out", type=Path, required=True, help="folder to write the traces file to")
    parser.add_argument("--items", choices=["all", "traced", "untraced"], default="all",
                        help="every item, or only the items with / without a valid teacher trace (within the caps below)")
    parser.add_argument("--completion-tokens-cap", type=int, default=2000)
    parser.add_argument("--total-tokens-cap", type=int, default=4000)
    parser.add_argument("--tokenizer", default="Qwen/Qwen3.5-0.8B")
    args = parser.parse_args()

    items = load_items(args.split)
    teacher_name = args.teacher.lower().split("/")[-1]
    teacher_records = [
        json.loads(line)
        for f in sorted(args.teacher_traces.rglob(f"{teacher_name}_single_thinking-on*.jsonl"))
        for line in f.open()
    ]
    prompt_tokens = {r["id"]: r["prompt_tokens"] for r in teacher_records if r.get("prompt_tokens")}

    if args.items != "all":
        valid = load_valid_single_pass_traces(
            args.teacher_traces, args.teacher, args.completion_tokens_cap, args.total_tokens_cap
        )
        traced_ids = {t["id"] for t in valid}
        if args.items == "traced":
            items = [it for it in items if it["id"] in traced_ids]
        else:
            items = [it for it in items if it["id"] not in traced_ids]

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / "ground-truth_single_thinking-off.jsonl"
    with out_file.open("w") as f:
        for item in items:
            content = label_answer(item)
            record = {
                "id": item["id"],
                "dataset": item["dataset"],
                "image": item["image"],
                "expression": item["expression"],
                "size": item["size"],
                "label_box": item["box"],
                "model": "ground-truth",
                "thinking": False,
                "prompt": prompt_for(item),
                "reasoning": "",
                "content": content,
                "prompt_tokens": prompt_tokens[item["id"]],
                "completion_tokens": len(tokenizer(content)["input_ids"]),
                "iou": 1.0,
                "failure": None,
            }
            f.write(json.dumps(record) + "\n")
    print(f"{len(items)} items -> {out_file}")


if __name__ == "__main__":
    main()
