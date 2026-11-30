"""The zoom tool: views, regions and crops.

A view is an image shown to the model. View 0 is the full image; each zoom adds a
view. We keep, for every view, its region of the original image in pixels.
"""

from boxbox.boxes import clip_and_order, model_to_pixels

VIEW_MAX_SIDE = 800  # every zoomed view is resized so its longer side has this many pixels
MIN_CROP_SIDE = 128  # pixels of the original image
# A smaller region is grown around its center to MIN_CROP_SIDE (True) or rejected with an error (False).
EXPAND_SMALL_REGIONS = True

ZOOM_TOOL = {
    "type": "function",
    "function": {
        "name": "zoom",
        "description": "Zoom into a region of a view to see it in more detail. "
                       "Returns a new view showing that region at higher resolution. "
                       f"A region smaller than {MIN_CROP_SIDE} pixels of the original image per side "
                       "is expanded around its center to that size.",
        "parameters": {
            "type": "object",
            "properties": {
                "view": {"type": "integer", "description": "The view to zoom into (0 is the full image)."},
                "bbox_2d": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Region to zoom into, [x1, y1, x2, y2] in the 0-1000 coordinates of that view, "
                                   "for example [100, 200, 400, 500].",
                },
            },
            "required": ["view", "bbox_2d"],
        },
    },
}

ARGUMENTS_HELP = ("zoom takes two arguments: 'view' (an integer) and 'bbox_2d' "
                  "(a list of four numbers, for example [100, 200, 400, 500]).")


def check_argument_names(args):
    """An error message if the zoom call has arguments other than view and bbox_2d, else None."""
    unknown = [name for name in args if name not in ("view", "bbox_2d")]
    if unknown:
        return f"Error: unknown argument '{unknown[0]}'. " + ARGUMENTS_HELP
    return None


def expand_side(a, b, limit):
    """Grow the interval [a, b] around its center to MIN_CROP_SIDE, kept inside [0, limit]."""
    if b - a >= MIN_CROP_SIDE:
        return a, b
    side = min(MIN_CROP_SIDE, limit)
    center = (a + b) / 2
    a = min(max(center - side / 2, 0), limit - side)  # shift inwards at the image border
    return a, a + side


def zoom_region(views, view, bbox_2d, width, height):
    """Region of the original image (pixels) for a zoom request, or an error message.

    `views` is the list of regions of the views so far.
    Returns (region, None, expanded) or (None, error, False); `expanded` says whether a
    region smaller than MIN_CROP_SIDE was grown to it.
    """
    if not isinstance(view, int) or not 0 <= view < len(views):
        return None, f"Error: view {view} does not exist. Available views: 0 to {len(views) - 1}.", False
    if not (isinstance(bbox_2d, list) and len(bbox_2d) == 4 and all(isinstance(v, (int, float)) for v in bbox_2d)):
        return None, "Error: bbox_2d must be a list of four numbers [x1, y1, x2, y2], for example [100, 200, 400, 500].", False
    x1, y1, x2, y2 = clip_and_order(model_to_pixels(bbox_2d, views[view]), width, height)
    if x2 - x1 >= MIN_CROP_SIDE and y2 - y1 >= MIN_CROP_SIDE:
        return [x1, y1, x2, y2], None, False
    if not EXPAND_SMALL_REGIONS:
        return None, f"Error: the region is too small (at least {MIN_CROP_SIDE} pixels of the original image per side).", False
    x1, x2 = expand_side(x1, x2, width)
    y1, y2 = expand_side(y1, y2, height)
    return [x1, y1, x2, y2], None, True


def crop_view(image, region):
    """Crop the original image to `region` and resize it so its longer side is VIEW_MAX_SIDE."""
    x1, y1, x2, y2 = region
    crop = image.crop((round(x1), round(y1), round(x2), round(y2)))
    scale = VIEW_MAX_SIDE / max(crop.size)
    return crop.resize((round(crop.size[0] * scale), round(crop.size[1] * scale)))
