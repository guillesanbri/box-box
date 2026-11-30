"""Plot the steps of multi-turn (tool) episodes from one run file.

One PNG per item. Top row: one panel per view the model saw (view 0 = full image,
then each zoomed view, re-created exactly as the model got it). Every panel uses
original-image pixel coordinates, so the label (white, dashed), the final
prediction and the zoom regions line up across panels.
Bottom: what happened on each turn (start of the thinking, tool calls and their
results, final answer).

Usage:
  uv run scripts/plot_trajectory.py runs/val_300/qwen3.5-2b_zoom_thinking-off.jsonl --n 6 --out runs/plots/traj
  uv run scripts/plot_trajectory.py RUN --ids 00067_0 02430_0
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

from boxbox.data import load_image  # noqa: E402
from boxbox.plotting import (LABEL_COLOR, LABEL_LEGEND_COLOR, PAGE_COLOR, SERIES_COLORS,  # noqa: E402
                             TEXT_COLOR, draw_box)
from boxbox.zoom import crop_view  # noqa: E402

PREDICTION_COLOR = SERIES_COLORS[0]
VIEW_COLORS = SERIES_COLORS[1:]  # view 1, view 2, ...
THINKING_CHARS = 350  # characters of each turn's thinking shown in the text


def shorten(text, n):
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[:n] + " …"


def turn_lines(record):
    """Text lines describing each turn."""
    lines = []
    for k, turn in enumerate(record["turns"], 1):
        if turn["reasoning"]:
            lines.append(f"Turn {k} thinking: {shorten(turn['reasoning'], THINKING_CHARS)}")
        if turn["content"]:
            lines.append(f"Turn {k} says: {shorten(turn['content'], 250)}")
        for i, call in enumerate(turn["tool_calls"]):
            result = turn["tool_results"][i] if i < len(turn["tool_results"]) else "(ends the episode)"
            lines.append(f"Turn {k} calls {call['name']}({call['arguments']}) → {result}")
        if turn["finish_reason"] == "length":
            lines.append(f"Turn {k}: hit the token limit")
    outcome = f"failure: {record['failure']}" if record["failure"] else f"IoU {record['iou']:.2f}"
    lines.append(f"Result: {outcome} (answer in view {record['answer_view']})")
    return lines


def plot_item(record, out_path):
    image = load_image(record)
    views = record["views"]
    n = len(views)

    fig = plt.figure(figsize=(5.2 * max(n, 2), 9.5), facecolor=PAGE_COLOR)
    grid = fig.add_gridspec(2, n, height_ratios=[5, 3])
    for v, region in enumerate(views):
        ax = fig.add_subplot(grid[0, v])
        x1, y1, x2, y2 = region
        shown = image if v == 0 else crop_view(image, region)  # what the model saw for this view
        ax.imshow(shown, extent=(x1, x2, y2, y1))  # placed in original-image pixel coordinates
        draw_box(ax, record["label_box"], LABEL_COLOR, dashed=True)
        if record["pred_box"]:
            draw_box(ax, record["pred_box"], PREDICTION_COLOR)
        if v == 0:
            for k, zoomed in enumerate(views[1:], 1):
                draw_box(ax, zoomed, VIEW_COLORS[(k - 1) % len(VIEW_COLORS)], text=f"view {k}")
        ax.set_xlim(x1, x2)
        ax.set_ylim(y2, y1)
        title = "view 0: full image" if v == 0 else f"view {v}: zoom ({x2 - x1:.0f}x{y2 - y1:.0f} px of the original)"
        ax.set_title(title, fontsize=10, color=TEXT_COLOR)
        ax.axis("off")

    text_ax = fig.add_subplot(grid[1, :])
    text_ax.axis("off")
    wrapped = [textwrap.fill(line, 60 * max(n, 2), subsequent_indent="    ") for line in turn_lines(record)]
    text_ax.text(0, 1, "\n".join(wrapped), fontsize=8.5, color=TEXT_COLOR, va="top", ha="left", family="monospace")

    expression = "\n".join(textwrap.wrap(f'"{record["expression"]}"', 90))
    thinking = "thinking on" if record["thinking"] else "thinking off"
    fig.suptitle(f"{expression}\n{record['id']} · {record['size']} target · {record['model']} · {thinking}",
                 fontsize=12, color=TEXT_COLOR)
    handles = [Line2D([], [], color=LABEL_LEGEND_COLOR, linestyle="--", linewidth=2, label="label (white)"),
               Line2D([], [], color=PREDICTION_COLOR, linewidth=3, label="final prediction")]
    fig.legend(handles=handles, loc="upper right", fontsize=9, frameon=False, labelcolor=TEXT_COLOR)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", help="a multi-turn run file (.jsonl)")
    parser.add_argument("--ids", nargs="*", help="item ids to plot (default: a random sample)")
    parser.add_argument("--n", type=int, default=6, help="number of random items when --ids is not given")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="runs/plots/trajectories")
    args = parser.parse_args()

    records = {r["id"]: r for r in map(json.loads, open(args.run))}
    ids = args.ids or random.Random(args.seed).sample(sorted(records), min(args.n, len(records)))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for item_id in ids:
        out_path = out_dir / f"{item_id}.png"
        plot_item(records[item_id], out_path)
        print(out_path)


if __name__ == "__main__":
    main()
