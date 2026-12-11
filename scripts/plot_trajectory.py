"""Plot the steps of multi-turn (tool) episodes from one run file.

One PNG per item (see boxbox.plotting.plot_trajectory). Top row: one panel per view the
model saw (view 0 = full image, then each zoomed view, re-created exactly as the model got
it). Every panel uses original-image pixel coordinates, so the label (white, dashed), the
final prediction and the zoom regions line up across panels.
Bottom: what happened on each turn (start of the thinking, tool calls and their results,
final answer).

Usage:
  uv run scripts/plot_trajectory.py runs/val_300/qwen3.5-2b_zoom_thinking-off.jsonl --n 6 --out runs/plots/traj
  uv run scripts/plot_trajectory.py RUN --ids 00067_0 02430_0
"""

import argparse
import json
import random
from pathlib import Path

from boxbox.plotting import plot_trajectory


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
        plot_trajectory(records[item_id], out_path)
        print(out_path)


if __name__ == "__main__":
    main()
