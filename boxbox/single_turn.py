"""Single-turn grounding: one image, one question, one answer. No tools."""

import time

from boxbox.answers import grade
from boxbox.data import image_to_data_url, load_image
from boxbox.models import MAX_TOKENS, SAMPLING, chat, mode_name

PROMPT = (
    'Locate "{expression}" in the image. '
    'Output its bounding box in JSON format: [{{"bbox_2d": [x1, y1, x2, y2], "label": "..."}}]'
)


def build_messages(image, expression):
    return [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": image_to_data_url(image)}},
            {"type": "text", "text": PROMPT.format(expression=expression)},
        ],
    }]


def run_item(client, model, item, thinking, seed, reasoning_effort=None):
    """Ask the model once and grade the answer. Returns one record (a dict) for the run file."""
    mode = mode_name(thinking)
    start = time.time()
    response = chat(client, model, build_messages(load_image(item), item["expression"]),
                    thinking, seed, MAX_TOKENS[mode], reasoning_effort)
    seconds = time.time() - start

    choice = response.choices[0]
    content = choice.message.content
    return {
        "id": item["id"],
        "dataset": item["dataset"],
        "image": item["image"],
        "expression": item["expression"],
        "size": item["size"],
        "label_box": item["box"],
        "model": model,
        "thinking": thinking,
        "reasoning_effort": reasoning_effort,
        "prompt": PROMPT.format(expression=item["expression"]),
        "sampling": SAMPLING[model][mode],
        "max_tokens": MAX_TOKENS[mode],
        "seed": seed,
        "reasoning": getattr(choice.message, "reasoning", None),
        "content": content,
        "finish_reason": choice.finish_reason,
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
        "seconds": round(seconds, 2),
        **grade(content, choice.finish_reason, item),
    }
