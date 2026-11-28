"""Plot items with the label box and each run's predicted box.

One PNG per item: the full image and a zoomed view around the label, with the
expression as the title and each run's IoU (or failure) in the legend.
Answers with several boxes (failure "multiple_boxes") are drawn dashed, all of them.
Only items present in every given run are plotted.
For the steps of multi-turn runs, see scripts/plot_trajectory.py.

Usage:
  uv run scripts/plot_predictions.py runs/val_300/qwen3.5-0.8b_single_thinking-off.jsonl \
      runs/val_300/qwen3.5-2b_single_thinking-off.jsonl --n 6 --out runs/plots
  uv run scripts/plot_predictions.py RUN [RUN ...] --ids 00338_5 01327_2
"""

import argparse
import json
import random
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from boxbox.answers import parse_boxes  # noqa: E402
from boxbox.boxes import model_to_pixels  # noqa: E402
from boxbox.data import load_image  # noqa: E402
from boxbox.plotting import (LABEL_COLOR, LABEL_LEGEND_COLOR, PAGE_COLOR, SERIES_COLORS,  # noqa: E402
                             TEXT_COLOR, draw_box, zoom_window)


def legend_text(name, record):
    if record["failure"]:
        return f"{name}: {record['failure']} (IoU 0)"
    return f"{name}: IoU {record['iou']:.2f}"


def plot_item(item_records, run_names, out_path):
    first = item_records[0]
    image = load_image(first)
    width, height = image.size

    fig, axes = plt.subplots(1, 2, figsize=(11, 6.2), facecolor=PAGE_COLOR)
    left, top, right, bottom = zoom_window(first["label_box"], width, height)
    for ax, (xlim, ylim, title) in zip(axes, [((0, width), (height, 0), "full image"),
                                              ((left, right), (bottom, top), "zoom around the label")]):
        ax.imshow(image)
        draw_box(ax, first["label_box"], LABEL_COLOR, dashed=True)
        for record, color in zip(item_records, SERIES_COLORS):
            if record["pred_box"]:
                draw_box(ax, record["pred_box"], color)
            elif record["failure"] == "multiple_boxes":
                for box in parse_boxes(record["content"]):
                    draw_box(ax, model_to_pixels(box, [0, 0, width, height]), color, dashed=True)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=10, color=TEXT_COLOR)
        ax.axis("off")

    expression = "\n".join(textwrap.wrap(f'"{first["expression"]}"', 90))
    fig.suptitle(f"{expression}\n{first['id']} · {first['size']} target", fontsize=12, color=TEXT_COLOR)

    handles = [Line2D([], [], color=LABEL_LEGEND_COLOR, linestyle="--", linewidth=2, label="label (ground truth, white)")]
    handles += [Line2D([], [], color=color, linewidth=3, label=legend_text(name, record))
                for name, record, color in zip(run_names, item_records, SERIES_COLORS)]
    fig.legend(handles=handles, loc="lower center", ncol=1, fontsize=9, frameon=False, labelcolor=TEXT_COLOR)

    fig.tight_layout(rect=(0, 0.04 + 0.035 * len(handles), 1, 0.95))
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="run files (.jsonl); colors follow this order")
    parser.add_argument("--ids", nargs="*", help="item ids to plot (default: a random sample)")
    parser.add_argument("--n", type=int, default=6, help="number of random items when --ids is not given")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="runs/plots")
    args = parser.parse_args()
    assert len(args.runs) <= len(SERIES_COLORS), f"at most {len(SERIES_COLORS)} runs"

    runs = [{r["id"]: r for r in map(json.loads, open(path))} for path in args.runs]
    run_names = [Path(path).stem for path in args.runs]
    common_ids = sorted(set.intersection(*(set(run) for run in runs)))
    ids = args.ids or random.Random(args.seed).sample(common_ids, min(args.n, len(common_ids)))

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for item_id in ids:
        out_path = out_dir / f"{item_id}.png"
        plot_item([run[item_id] for run in runs], run_names, out_path)
        print(out_path)


if __name__ == "__main__":
    main()
