"""Single-turn REC: one image, one referring expression, one answer. No tools."""

import time

from boxbox.answers import grade
from boxbox.data import image_to_data_url, load_image
from boxbox.models import MAX_TOKENS, SAMPLING, chat, mode_name, request_seed

# What to locate, per dataset. Shared by the single-turn and the tool (agent) prompts.
# AerialVG captions describe the target and other objects around it; only the main one is the answer.
TASKS = {
    "dior_rsvg": 'Locate "{expression}" in the image.',
    "refdrone": 'Locate "{expression}" in the image.',
    "aerialvg": 'Locate the main object described in "{expression}" '
                "(the other objects in the description only help you identify it).",
}

ANSWER_FORMAT = 'Output its bounding box in JSON format: [{"bbox_2d": [x1, y1, x2, y2], "label": "..."}]'


def task_sentence(item):
    return TASKS[item["dataset"]].format(expression=item["expression"])


def prompt_for(item):
    return task_sentence(item) + " " + ANSWER_FORMAT


def build_messages(image, prompt):
    return [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": image_to_data_url(image)}},
            {"type": "text", "text": prompt},
        ],
    }]


def run_item(client, model, item, thinking, seed, reasoning_effort=None, sampling_model=None):
    """Ask the model once and grade the answer. Returns one record (a dict) for the run file."""
    mode = mode_name(thinking)
    start = time.time()
    response = chat(client, model, build_messages(load_image(item), prompt_for(item)),
                    thinking, request_seed(seed, item["id"]), MAX_TOKENS[mode], reasoning_effort,
                    sampling_model=sampling_model)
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
        "prompt": prompt_for(item),
        "sampling": SAMPLING[sampling_model or model][mode],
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
