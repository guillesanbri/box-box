"""Shared drawing helpers for the plot scripts."""

import textwrap

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from boxbox.data import load_image
from boxbox.zoom import crop_view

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


# ---------- the steps of one multi-turn (zoom) episode ----------
PREDICTION_COLOR = SERIES_COLORS[0]
VIEW_COLORS = SERIES_COLORS[1:]  # view 1, view 2, ...
THINKING_CHARS = 350  # characters of each turn's thinking shown in the text


def shorten(text, n):
    text = " ".join((text or "").split())
    return text if len(text) <= n else text[:n] + " …"


def turn_lines(record):
    """Text lines describing each turn."""
    lines = []
    for k, turn in enumerate(record["turns"], 1):
        if turn["reasoning"]:
            lines.append(f"Turn {k} thinking: {shorten(turn['reasoning'], THINKING_CHARS)}")
        if turn["content"]:
            lines.append(f"Turn {k} says: {shorten(turn['content'], 250)}")
        for i, call in enumerate(turn["tool_calls"]):
            result = turn["tool_results"][i] if i < len(turn["tool_results"]) else "(ends the episode)"
            lines.append(f"Turn {k} calls {call['name']}({call['arguments']}) → {result}")
        if turn["finish_reason"] == "length":
            lines.append(f"Turn {k}: hit the token limit")
    outcome = f"failure: {record['failure']}" if record["failure"] else f"IoU {record['iou']:.2f}"
    lines.append(f"Result: {outcome} (answer in view {record['answer_view']})")
    return lines


def plot_trajectory(record, out_path):
    """One PNG for one episode. Top row: one panel per view the model saw (view 0 = full
    image, then each zoomed view, re-created exactly as the model got it). Every panel uses
    original-image pixel coordinates, so the label (white, dashed), the final prediction
    and the zoom regions line up across panels.
    Bottom: what happened on each turn (start of the thinking, tool calls and their
    results, final answer).
    A Figure without pyplot: no global state, so it also works from a training script."""
    image = load_image(record)
    views = record["views"]
    n = len(views)

    fig = Figure(figsize=(5.2 * max(n, 2), 9.5), facecolor=PAGE_COLOR)
    grid = fig.add_gridspec(2, n, height_ratios=[5, 3])
    for v, region in enumerate(views):
        ax = fig.add_subplot(grid[0, v])
        x1, y1, x2, y2 = region
        shown = image if v == 0 else crop_view(image, region)  # what the model saw for this view
        ax.imshow(shown, extent=(x1, x2, y2, y1))  # placed in original-image pixel coordinates
        draw_box(ax, record["label_box"], LABEL_COLOR, dashed=True)
        if record["pred_box"]:
            draw_box(ax, record["pred_box"], PREDICTION_COLOR)
        if v == 0:
            for k, zoomed in enumerate(views[1:], 1):
                draw_box(ax, zoomed, VIEW_COLORS[(k - 1) % len(VIEW_COLORS)], text=f"view {k}")
        ax.set_xlim(x1, x2)
        ax.set_ylim(y2, y1)
        title = "view 0: full image" if v == 0 else f"view {v}: zoom ({x2 - x1:.0f}x{y2 - y1:.0f} px of the original)"
        ax.set_title(title, fontsize=10, color=TEXT_COLOR)
        ax.axis("off")

    text_ax = fig.add_subplot(grid[1, :])
    text_ax.axis("off")
    wrapped = [textwrap.fill(line, 60 * max(n, 2), subsequent_indent="    ") for line in turn_lines(record)]
    text_ax.text(0, 1, "\n".join(wrapped), fontsize=8.5, color=TEXT_COLOR, va="top", ha="left", family="monospace")

    expression = "\n".join(textwrap.wrap(f'"{record["expression"]}"', 90))
    thinking = "thinking on" if record["thinking"] else "thinking off"
    fig.suptitle(f"{expression}\n{record['id']} · {record['size']} target · {record['model']} · {thinking}",
                 fontsize=12, color=TEXT_COLOR)
    handles = [Line2D([], [], color=LABEL_LEGEND_COLOR, linestyle="--", linewidth=2, label="label (white)"),
               Line2D([], [], color=PREDICTION_COLOR, linewidth=3, label="final prediction")]
    fig.legend(handles=handles, loc="upper right", fontsize=9, frameon=False, labelcolor=TEXT_COLOR)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=100)
