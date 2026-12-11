"""Score a model on the general benchmarks from scripts/prepare_general_benchmarks.py,
against an OpenAI-compatible server: does SFT on grounding break other abilities?

  mmstar    multiple choice: the option letter in the answer (A-D)
  ocrbench  a label answer appears in the answer (lowercase; spaces removed for the
            handwritten maths items), OCRBench's own rule
  pope      the first "yes" / "no" in the answer; also reports how often it says "yes"
  gsm8k     the last \\boxed{...} (else the last number) equals the label number

Only the answer is scored, not the thinking, but both share the max_tokens budget: an
answer cut off by it (finish_reason "length") counts as wrong. The untuned models think
past the default 8,192 tokens on most GSM8K items, so compare at a larger --max-tokens. The summary also
counts "box answers": answers with a grounding box ("bbox_2d") instead of an answer to the
question, the way a model fine-tuned on grounding can forget the other tasks. The prompts are
short instructions in the usual style for each benchmark, not the official harnesses':
the numbers are for comparing models on the same items, not for leaderboards.

Writes one JSON line per item to <out-dir>/<benchmark>.jsonl, with "correct" (0 / 1): the
paired test works on them (uv run scripts/compare_runs.py A.jsonl B.jsonl). A benchmark
whose file is already complete, without request errors, is skipped.

Usage (a fine-tuned checkpoint, served with scripts/serve_vllm.sh):
  uv run scripts/run_general_eval.py --model runs/sft/RUN/checkpoints/step-N --sampling-model Qwen/Qwen3.5-0.8B \
      --thinking on --out-dir runs/sft/RUN/general/step-N_thinking-on
"""

import argparse
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from openai import APIError, OpenAI
from PIL import Image

from boxbox.data import image_to_data_url
from boxbox.models import MAX_TOKENS, chat, mode_name, request_seed

BENCHMARKS = ["mmstar", "ocrbench", "pope", "gsm8k"]

INSTRUCTIONS = {
    "mmstar": "Answer with the option's letter from the given choices directly.",
    "ocrbench": "Answer the question using a single word or phrase.",
    "pope": "Answer the question using a single word or phrase.",
    "gsm8k": "Please reason step by step, and put your final answer within \\boxed{}.",
}


def build_messages(item, data_dir):
    text = item["question"] + "\n" + INSTRUCTIONS[item["benchmark"]]
    if item["image"] is None:
        return [{"role": "user", "content": text}]
    image = Image.open(data_dir / item["benchmark"] / item["image"]).convert("RGB")
    return [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": image_to_data_url(image)}},
            {"type": "text", "text": text},
        ],
    }]


def option_letter(answer):
    """A letter at the start ("B", "(B)", "B. ..." but not "A cat ..."), else the last standalone A-D."""
    start = re.match(r"\s*\(?([A-D])(?:[).:,]|\s*$)", answer)
    if start:
        return start.group(1)
    letters = re.findall(r"\b([A-D])\b", answer)
    return letters[-1] if letters else None


def yes_or_no(answer):
    found = re.search(r"\b(yes|no)\b", answer.lower())
    return found.group(1) if found else None


def final_number(answer):
    """The number in the last \\boxed{...}, else the last number in the answer."""
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", answer)
    text = boxed[-1] if boxed else answer
    numbers = re.findall(r"-?\d[\d,]*\.?\d*", text)
    if not numbers:
        return None
    return float(numbers[-1].replace(",", "").rstrip("."))


def score(item, answer):
    """(prediction, correct) for one answer."""
    benchmark = item["benchmark"]
    if benchmark == "mmstar":
        prediction = option_letter(answer)
        return prediction, prediction == item["answers"][0]
    if benchmark == "ocrbench":
        prediction = answer.strip().lower()
        labels = [str(label).strip().lower() for label in item["answers"]]
        if item["category"] == "Handwritten Mathematical Expression Recognition":
            prediction = prediction.replace(" ", "")
            labels = [label.replace(" ", "") for label in labels]
        return answer.strip(), any(label in prediction for label in labels)
    if benchmark == "pope":
        prediction = yes_or_no(answer)
        return prediction, prediction == item["answers"][0]
    prediction = final_number(answer)
    return prediction, prediction is not None and abs(prediction - float(item["answers"][0].replace(",", ""))) < 1e-6


def run_item(client, args, item, data_dir):
    mode = mode_name(args.thinking == "on")
    max_tokens = args.max_tokens or MAX_TOKENS[mode]
    record = {"id": item["id"], "benchmark": item["benchmark"], "category": item["category"],
              "question": item["question"], "answers": item["answers"], "model": args.model,
              "thinking": args.thinking == "on", "seed": args.seed, "max_tokens": max_tokens}
    start = time.time()
    try:
        response = chat(client, args.model, build_messages(item, data_dir), args.thinking == "on",
                        request_seed(args.seed, f"{item['benchmark']}/{item['id']}"), max_tokens,
                        sampling_model=args.sampling_model)
    except APIError as error:
        return {**record, "error": f"{type(error).__name__}: {error}", "content": None, "prediction": None,
                "correct": 0, "failure": "request_error"}
    choice = response.choices[0]
    content = choice.message.content or ""
    prediction, correct = score(item, content)
    failure = None
    if choice.finish_reason == "length":
        failure, correct = "truncated", False
    return {**record, "reasoning": getattr(choice.message, "reasoning", None), "content": content,
            "finish_reason": choice.finish_reason, "completion_tokens": response.usage.completion_tokens,
            "seconds": round(time.time() - start, 2), "prediction": prediction, "correct": int(correct),
            "failure": failure}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--sampling-model", help="use this model's sampling settings (for a checkpoint, its base model)")
    parser.add_argument("--thinking", choices=["on", "off"], required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--benchmarks", nargs="+", choices=BENCHMARKS, default=BENCHMARKS)
    parser.add_argument("--data-dir", type=Path, default=Path("data/general"))
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--max-tokens", type=int,
                        help="thinking + answer token limit (default: boxbox.models.MAX_TOKENS, 8,192 on / 1,024 off); "
                             "a long-thinking model needs more to reach its answer (prompt + this <= the server's max model len)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="unused", timeout=5400, max_retries=0)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for benchmark in args.benchmarks:
        items = [{**json.loads(line), "benchmark": benchmark}
                 for line in (args.data_dir / benchmark / "items.jsonl").open()]
        out = args.out_dir / f"{benchmark}.jsonl"
        if out.exists():
            records = [json.loads(line) for line in out.open()]
            if len(records) == len(items) and not any(r["failure"] == "request_error" for r in records):
                print(f"{benchmark}: already scored in {out}")
                continue
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            records = list(pool.map(lambda item: run_item(client, args, item, args.data_dir), items))
        out.write_text("".join(json.dumps(r) + "\n" for r in records))

        n = len(records)
        line = (f"{benchmark}: accuracy {sum(r['correct'] for r in records) / n:.3f} ({n} items), "
                f"truncated {sum(r['failure'] == 'truncated' for r in records)}, "
                f"request errors {sum(r['failure'] == 'request_error' for r in records)}, "
                f"box answers {sum('bbox_2d' in (r['content'] or '') for r in records)}")
        if benchmark == "pope":
            line += (f", says yes {sum(r['prediction'] == 'yes' for r in records) / n:.3f} "
                     f"(labels: {sum(r['answers'][0] == 'yes' for r in records) / n:.3f})")
        print(line)


if __name__ == "__main__":
    main()
