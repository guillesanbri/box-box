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


def run_item(client, model, item, thinking, seed, reasoning_effort=None, sampling_model=None,
             max_tokens_per_turn=None, return_token_ids=False, sampling=None):
    """Ask the model once and grade the answer. Returns one record (a dict) for the run file.

    max_tokens_per_turn, sampling: instead of the thinking mode's / the model's (named as in
    agent.run_item).
    return_token_ids: our vLLM server only (RL); the record also gets "prompt_token_ids",
    "token_ids" and "logprobs", as each turn of agent.run_item."""
    mode = mode_name(thinking)
    max_tokens = max_tokens_per_turn or MAX_TOKENS[mode]
    start = time.time()
    response = chat(client, model, build_messages(load_image(item), prompt_for(item)),
                    thinking, request_seed(seed, item["id"]), max_tokens, reasoning_effort,
                    sampling_model=sampling_model, return_token_ids=return_token_ids, sampling=sampling)
    seconds = time.time() - start

    choice = response.choices[0]
    content = choice.message.content
    tokens = {}
    if return_token_ids:
        tokens = {
            "prompt_token_ids": response.model_extra["prompt_token_ids"],
            "token_ids": choice.model_extra["token_ids"],
            "logprobs": [token.logprob for token in choice.logprobs.content],
        }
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
        "sampling": sampling or SAMPLING[sampling_model or model][mode],
        "max_tokens": max_tokens,
        "seed": seed,
        "reasoning": getattr(choice.message, "reasoning", None),
        "content": content,
        "finish_reason": choice.finish_reason,
        "prompt_tokens": response.usage.prompt_tokens,
        "completion_tokens": response.usage.completion_tokens,
        "seconds": round(seconds, 2),
        **grade(content, choice.finish_reason, item),
        **tokens,
    }


def as_episode(record):
    """A single-turn record with the fields of a zoom episode (agent.run_item): one turn, the
    full image as the only view, no zooms. The RL loop and the plots then take both kinds."""
    turn = {k: record[k] for k in ("reasoning", "content", "finish_reason", "prompt_tokens", "completion_tokens")}
    turn.update(tool_calls=[], tool_results=[])
    record = dict(record)
    for key in ("prompt_token_ids", "token_ids", "logprobs"):
        if key in record:
            turn[key] = record.pop(key)
    image = load_image(record)
    return dict(record, turns=[turn], views=[[0, 0, image.width, image.height]], n_zooms=0, answer_view=0)
