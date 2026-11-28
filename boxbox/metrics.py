"""Aggregate metrics over the records of a run."""

import collections
from statistics import mean

SIZES = ("small", "medium", "large")


def summarize(records):
    """Acc@0.5 and mean IoU, overall and per size bucket, plus failure counts and tokens."""
    def scores(rs):
        if not rs:
            return {"n": 0, "acc50": None, "mean_iou": None}
        return {
            "n": len(rs),
            "acc50": mean(r["iou"] >= 0.5 for r in rs),
            "mean_iou": mean(r["iou"] for r in rs),
        }

    summary = {
        "overall": scores(records),
        **{size: scores([r for r in records if r["size"] == size]) for size in SIZES},
        "failures": dict(collections.Counter(r["failure"] for r in records if r["failure"])),
        "mean_completion_tokens": mean(r["completion_tokens"] for r in records),
    }
    if all("n_zooms" in r for r in records):  # multi-turn runs
        zoomed = [r for r in records if r["n_zooms"] > 0]
        summary["zoom_rate"] = len(zoomed) / len(records)
        summary["mean_zooms"] = mean(r["n_zooms"] for r in records)
        summary["zoomed"] = scores(zoomed)
        summary["not_zoomed"] = scores([r for r in records if r["n_zooms"] == 0])
    return summary
