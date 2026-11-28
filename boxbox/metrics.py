"""Aggregate metrics over the records of a run.

Headline: Acc@0.5 and mAcc. Error analysis: mean IoU and center distance.
"""

import collections
from statistics import mean

from boxbox.boxes import center_distance
from boxbox.data import image_size

SIZES = ("small", "medium", "large")
IOU_THRESHOLDS = [round(0.5 + 0.05 * i, 2) for i in range(10)]  # 0.50, 0.55, ..., 0.95


def accuracy(records, threshold):
    """Share of items whose answer has IoU >= threshold (a failed answer has IoU 0)."""
    return mean(r["iou"] >= threshold for r in records)


def normalized_center_distance(record):
    """Distance between predicted and label box centers, as a fraction of the image diagonal."""
    width, height = image_size(record)
    return center_distance(record["pred_box"], record["label_box"]) / (width ** 2 + height ** 2) ** 0.5


def scores(records):
    """The four box metrics over a list of records.

    - acc50: accuracy at IoU 0.5.
    - macc: accuracy averaged over the IoU thresholds 0.50:0.05:0.95.
    - mean_iou: mean IoU over all items (a failed answer counts as 0).
    - center_dist: mean center distance over the items that have a predicted box
      (a failed answer has no box, so it has no distance; the failures are counted separately).
    """
    if not records:
        return {"n": 0, "acc50": None, "macc": None, "mean_iou": None, "center_dist": None}
    with_box = [r for r in records if r["pred_box"] is not None]
    return {
        "n": len(records),
        "acc50": accuracy(records, 0.5),
        "macc": mean(accuracy(records, t) for t in IOU_THRESHOLDS),
        "mean_iou": mean(r["iou"] for r in records),
        "center_dist": mean(normalized_center_distance(r) for r in with_box) if with_box else None,
    }


def summarize(records):
    """The box metrics overall and per size bucket, plus failure counts and tokens."""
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
