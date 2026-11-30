"""Reading boxes out of model text and grading them against the label."""

import re

from boxbox.boxes import clip_and_order, iou, model_to_pixels

NUMBER = r"(-?\d+(?:\.\d+)?)"
FOUR_NUMBERS = re.compile(r"\[\s*" + r"\s*,\s*".join([NUMBER] * 4) + r"\s*\]")
BBOX_2D_ENTRY = re.compile(r'"bbox_2d"\s*:\s*' + FOUR_NUMBERS.pattern)


def parse_boxes(text):
    """The boxes of an answer, in order of appearance.

    If the text has "bbox_2d": [...] entries (the answer format we ask for), only those
    count, and boxes written in the sentences around them are ignored. Otherwise, every
    [a, b, c, d] list of four numbers counts.
    """
    text = text or ""
    matches = BBOX_2D_ENTRY.findall(text) or FOUR_NUMBERS.findall(text)
    return [[float(v) for v in match] for match in matches]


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
    return grade_box(boxes[0], item, region)


def grade_box(box, item, region=None):
    """Grade one box in model coordinates (0..1000) over `region` (default: the full image)."""
    region = region or [0, 0, item["width"], item["height"]]
    pred = clip_and_order(model_to_pixels(box, region), item["width"], item["height"])
    return {"pred_box": pred, "iou": iou(pred, item["box"]), "failure": None}
