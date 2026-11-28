"""Loading split items and their images."""

import base64
import io
import json
from pathlib import Path

from PIL import Image

# item["image"] is a path relative to its dataset's directory.
IMAGE_DIRS = {
    "dior_rsvg": Path("data/raw/dior_rsvg/JPEGImages"),
    "refdrone": Path("data/raw/visdrone"),
    "aerialvg": Path("data/raw/visdrone"),
}


def load_items(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def load_image(item):
    return Image.open(IMAGE_DIRS[item["dataset"]] / item["image"]).convert("RGB")


def image_size(item):
    """(width, height) of the item's original image, read from the file header only."""
    with Image.open(IMAGE_DIRS[item["dataset"]] / item["image"]) as image:
        return image.size


def image_to_data_url(image):
    """Encode a PIL image as a PNG data URL, the format the OpenAI API accepts for images."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
