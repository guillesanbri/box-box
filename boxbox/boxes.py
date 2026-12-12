"""Box helpers. All boxes are [x1, y1, x2, y2].

Two coordinate systems:
- pixels of the original image (dataset labels),
- model coordinates: 0..1000 on both axes over the image the model sees.
"""

MODEL_SCALE = 1000

SMALL_MAX_AREA = 32 * 32
MEDIUM_MAX_AREA = 96 * 96


def area(box):
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = area([ix1, iy1, ix2, iy2])
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def recall(box, label):
    """Share of the label box that `box` covers (1 for any box that contains it)."""
    ix1, iy1 = max(box[0], label[0]), max(box[1], label[1])
    ix2, iy2 = min(box[2], label[2]), min(box[3], label[3])
    return area([ix1, iy1, ix2, iy2]) / area(label) if area(label) > 0 else 0.0


def center_distance(a, b):
    """Distance between the two box centers, in the boxes' units (pixels for us)."""
    ax, ay = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def size_bucket(box):
    """'small' / 'medium' / 'large' from the box area in original-image pixels."""
    a = area(box)
    if a < SMALL_MAX_AREA:
        return "small"
    if a < MEDIUM_MAX_AREA:
        return "medium"
    return "large"


def model_to_pixels(box, region):
    """Map a box in model coordinates over `region` to original-image pixels.

    `region` is the part of the original image the model was shown, in pixels.
    For the full image it is [0, 0, width, height].
    """
    rx1, ry1, rx2, ry2 = region
    sx = (rx2 - rx1) / MODEL_SCALE
    sy = (ry2 - ry1) / MODEL_SCALE
    x1, y1, x2, y2 = box
    return [rx1 + x1 * sx, ry1 + y1 * sy, rx1 + x2 * sx, ry1 + y2 * sy]


def clip_and_order(box, width, height):
    """Swap corners if needed and clip to [0, width] x [0, height]."""
    x1, x2 = sorted([box[0], box[2]])
    y1, y2 = sorted([box[1], box[3]])
    return [
        min(max(x1, 0), width),
        min(max(y1, 0), height),
        min(max(x2, 0), width),
        min(max(y2, 0), height),
    ]
