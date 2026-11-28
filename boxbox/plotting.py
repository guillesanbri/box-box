"""Shared drawing helpers for the plot scripts."""

from matplotlib.patches import Rectangle

# Categorical palette (fixed order) from the dataviz skill, validated for color-vision deficiencies.
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
LABEL_COLOR = "#ffffff"
LABEL_LEGEND_COLOR = "#8a8984"  # the white label is drawn gray in legends (white is invisible on the page)
OUTLINE_COLOR = "#0b0b0b"
TEXT_COLOR = "#0b0b0b"
PAGE_COLOR = "#fcfcfb"
MIN_ZOOM_SIDE = 160  # pixels of the original image shown in the zoomed view, at least


def draw_box(ax, box, color, dashed=False, text=None):
    """A box with a thin dark outline under it, so it stays visible on any background."""
    x1, y1, x2, y2 = box
    for edge, width, style in ((OUTLINE_COLOR, 3.5, "-"), (color, 2.0, "--" if dashed else "-")):
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                               edgecolor=edge, linewidth=width, linestyle=style))
    if text:
        ax.text(x1, y1, text, fontsize=8, color=TEXT_COLOR, va="bottom", ha="left",
                bbox={"facecolor": color, "edgecolor": "none", "pad": 1.5})


def zoom_window(box, width, height):
    """A square window around the box: 3x its longest side, at least MIN_ZOOM_SIDE px."""
    x1, y1, x2, y2 = box
    side = max(3 * max(x2 - x1, y2 - y1), MIN_ZOOM_SIDE)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left = min(max(cx - side / 2, 0), max(width - side, 0))
    top = min(max(cy - side / 2, 0), max(height - side, 0))
    return left, top, min(left + side, width), min(top + side, height)
