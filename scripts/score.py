"""Print a markdown table of metrics for one or more run files.

Usage: uv run scripts/score.py runs/val_300/*.jsonl
"""

import argparse
import json
from pathlib import Path

from boxbox.metrics import SIZES, summarize


def fmt(value):
    return "-" if value is None else f"{value:.3f}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()

    header = (["run", "n", "Acc@0.5", "mAcc", "mIoU", "center dist"] + [f"Acc@0.5 {s}" for s in SIZES]
              + ["failures", "mean tokens", "zoom rate", "mean zooms", "Acc@0.5 zoomed / not"])
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for path in args.runs:
        records = [json.loads(line) for line in open(path)]
        s = summarize(records)
        overall = s["overall"]
        row = [Path(path).stem, str(overall["n"]), fmt(overall["acc50"]), fmt(overall["macc"]),
               fmt(overall["mean_iou"]), fmt(overall["center_dist"])]
        row += [fmt(s[size]["acc50"]) for size in SIZES]
        row += [", ".join(f"{k} {v}" for k, v in s["failures"].items()) or "-", f'{s["mean_completion_tokens"]:.0f}']
        if "zoom_rate" in s:
            row += [fmt(s["zoom_rate"]), f'{s["mean_zooms"]:.2f}',
                    f'{fmt(s["zoomed"]["acc50"])} / {fmt(s["not_zoomed"]["acc50"])}']
        else:
            row += ["-", "-", "-"]
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
