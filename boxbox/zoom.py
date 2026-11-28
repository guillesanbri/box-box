"""The zoom tool: views, regions and crops.

A view is an image shown to the model. View 0 is the full image; each zoom adds a
view. We keep, for every view, its region of the original image in pixels.
"""

from boxbox.boxes import clip_and_order, model_to_pixels

VIEW_MAX_SIDE = 800  # every zoomed view is resized so its longer side has this many pixels
MIN_CROP_SIDE = 32  # pixels of the original image

ZOOM_TOOL = {
    "type": "function",
    "function": {
        "name": "zoom",
        "description": "Zoom into a region of a view to see it in more detail. "
                       "Returns a new view showing that region at higher resolution.",
        "parameters": {
            "type": "object",
            "properties": {
                "view": {"type": "integer", "description": "The view to zoom into (0 is the full image)."},
                "bbox_2d": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Region to zoom into, [x1, y1, x2, y2] in the 0-1000 coordinates of that view.",
                },
            },
            "required": ["view", "bbox_2d"],
        },
    },
}


def zoom_region(views, view, bbox_2d, width, height):
    """Region of the original image (pixels) for a zoom request, or an error message.

    `views` is the list of regions of the views so far.
    Returns (region, None) or (None, error).
    """
    if not isinstance(view, int) or not 0 <= view < len(views):
        return None, f"Error: view {view} does not exist. Available views: 0 to {len(views) - 1}."
    if not (isinstance(bbox_2d, list) and len(bbox_2d) == 4 and all(isinstance(v, (int, float)) for v in bbox_2d)):
        return None, "Error: bbox_2d must be a list of four numbers [x1, y1, x2, y2]."
    region = clip_and_order(model_to_pixels(bbox_2d, views[view]), width, height)
    if region[2] - region[0] < MIN_CROP_SIDE or region[3] - region[1] < MIN_CROP_SIDE:
        return None, f"Error: the region is too small (at least {MIN_CROP_SIDE} pixels of the original image per side)."
    return region, None


def crop_view(image, region):
    """Crop the original image to `region` and resize it so its longer side is VIEW_MAX_SIDE."""
    x1, y1, x2, y2 = region
    crop = image.crop((round(x1), round(y1), round(x2), round(y2)))
    scale = VIEW_MAX_SIDE / max(crop.size)
    return crop.resize((round(crop.size[0] * scale), round(crop.size[1] * scale)))
