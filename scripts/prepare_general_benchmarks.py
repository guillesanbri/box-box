"""Write fixed 300-item subsets of four general benchmarks, to check that SFT does not
break what the model could do before (scripts/run_general_eval.py scores them).

  mmstar    Lin-Chen/MMStar                general image understanding, multiple choice (A-D)
  ocrbench  echo840/OCRBench               reading text in images, short answers
  pope      lmms-lab/POPE (adversarial)    "Is there a <object> in the image?", yes / no
  gsm8k     openai/gsm8k (main, test)      grade-school maths, text only, a number

The same items for every model (random sample, seed 0). Output, per benchmark:
data/general/<name>/items.jsonl and data/general/<name>/images/<id>.png.

The files are parquet: run it once with pyarrow added for this command only:
  uv run --with pyarrow scripts/prepare_general_benchmarks.py
"""

import argparse
import io
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

SOURCES = {
    "mmstar": ("Lin-Chen/MMStar", "mmstar.parquet"),
    "ocrbench": ("echo840/OCRBench", "data/test-00000-of-00001.parquet"),
    "pope": ("lmms-lab/POPE", "Full/adversarial-00000-of-00001.parquet"),
    "gsm8k": ("openai/gsm8k", "main/test-00000-of-00001.parquet"),
}


def to_item(name, i, row):
    """(item without the image, image bytes or None) for one row of a benchmark."""
    if name == "mmstar":
        item = {"id": str(row["index"]), "question": row["question"], "answers": [row["answer"]],
                "category": row["category"]}
        return item, row["image"]
    if name == "ocrbench":
        item = {"id": str(i), "question": row["question"], "answers": row["answer"],
                "category": row["question_type"]}
        return item, row["image"]["bytes"]
    if name == "pope":
        item = {"id": str(row["question_id"]), "question": row["question"], "answers": [row["answer"]],
                "category": row["category"]}
        return item, row["image"]["bytes"]
    # gsm8k: the solution ends with "#### <number>"
    item = {"id": str(i), "question": row["question"], "answers": [row["answer"].split("####")[-1].strip()],
            "category": "math"}
    return item, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/general"))
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    for name, (repo, filename) in SOURCES.items():
        rows = pq.read_table(hf_hub_download(repo, filename, repo_type="dataset")).to_pylist()
        indices = sorted(random.Random(args.seed).sample(range(len(rows)), args.n))
        out_dir = args.out / name
        (out_dir / "images").mkdir(parents=True, exist_ok=True)
        with (out_dir / "items.jsonl").open("w") as f:
            for i in indices:
                item, image_bytes = to_item(name, i, rows[i])
                item["image"] = None
                if image_bytes is not None:
                    item["image"] = f"images/{item['id']}.png"
                    Image.open(io.BytesIO(image_bytes)).convert("RGB").save(out_dir / item["image"])
                f.write(json.dumps(item) + "\n")
        print(f"{name}: {len(indices)} of {len(rows)} items -> {out_dir}")


if __name__ == "__main__":
    main()
