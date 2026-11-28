"""Reading boxes out of model text and grading them against the label."""

import re

from boxbox.boxes import clip_and_order, iou, model_to_pixels

NUMBER = r"(-?\d+(?:\.\d+)?)"
FOUR_NUMBERS = re.compile(r"\[\s*" + r"\s*,\s*".join([NUMBER] * 4) + r"\s*\]")


def parse_boxes(text):
    """All [a, b, c, d] lists of four numbers in the text, in order of appearance."""
    return [[float(v) for v in match] for match in FOUR_NUMBERS.findall(text or "")]


VIEW = re.compile(r'"view"\s*:\s*(\d+)')


def parse_view(text):
    """The view number of an answer like [{"bbox_2d": [...], "view": 2}]; 0 if not given."""
    match = VIEW.search(text or "")
    return int(match.group(1)) if match else 0


def grade(text, finish_reason, item, region=None):
    """Grade a final answer for a single-target item.

    The answer must contain exactly one box, in model coordinates (0..1000)
    over `region` (pixels of the original image; default: the full image).
    Returns {"pred_box": pixels or None, "iou": float, "failure": None or a reason}.
    """
    if finish_reason == "length":
        return {"pred_box": None, "iou": 0.0, "failure": "truncated"}
    boxes = parse_boxes(text)
    if not boxes:
        return {"pred_box": None, "iou": 0.0, "failure": "no_box"}
    if len(boxes) > 1:
        return {"pred_box": None, "iou": 0.0, "failure": "multiple_boxes"}
    region = region or [0, 0, item["width"], item["height"]]
    pred = clip_and_order(model_to_pixels(boxes[0], region), item["width"], item["height"])
    return {"pred_box": pred, "iou": iou(pred, item["box"]), "failure": None}
