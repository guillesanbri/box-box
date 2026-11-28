"""Multi-turn grounding with tools (zoom).

An episode: the model sees the full image (view 0) and the question. On each turn
it either calls a tool or answers. The last turn cannot call tools, so every
episode ends with an answer (or a failure). The whole conversation, including the
thinking of earlier turns, stays in context unless keep_thinking is False.
"""

import json
import time

from boxbox.answers import grade, parse_view
from boxbox.data import image_to_data_url, load_image
from boxbox.models import MAX_MODEL_LEN, MAX_TOKENS, SAMPLING, chat, mode_name
from boxbox.single_turn import task_sentence
from boxbox.zoom import ZOOM_TOOL, crop_view, zoom_region

MAX_TURNS = 3
CONTEXT_MARGIN = 2048  # tokens kept free for the next tool result (text + one image)

TOOL_INSTRUCTIONS = (
    "Before answering, you can use the zoom tool to look at a region in more detail. "
    "Every image you see is a view: view 0 is the full image, and each zoom returns a new view. "
    f"You can zoom at most {MAX_TURNS - 1} times."
)
ANSWER_FORMAT = ('Output the final bounding box in JSON format: '
                 '[{"bbox_2d": [x1, y1, x2, y2], "view": <view number>, "label": "..."}], '
                 "with the coordinates relative to that view.")


def prompt_for(item):
    """The task sentence (per dataset, shared with single-turn), then the tool instructions and answer format."""
    return " ".join([task_sentence(item), TOOL_INSTRUCTIONS, ANSWER_FORMAT])


def build_first_message(image, prompt):
    return {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": image_to_data_url(image)}},
            {"type": "text", "text": prompt},
        ],
    }


LAST_ZOOM_NOTE = " You cannot zoom anymore: give your final answer."


def run_zoom(arguments, views, image):
    """Execute one zoom call. Returns the tool message content (text, plus the new view on success)."""
    try:
        args = json.loads(arguments)
        region, error = zoom_region(views, args.get("view"), args.get("bbox_2d"), image.width, image.height)
    except (json.JSONDecodeError, AttributeError):
        region, error = None, "Error: the arguments must be a JSON object with 'view' and 'bbox_2d'."
    if error:
        return [{"type": "text", "text": error}]
    views.append(region)
    return [{"type": "image_url", "image_url": {"url": image_to_data_url(crop_view(image, region))}},
            {"type": "text", "text": f"View {len(views) - 1}: the requested region of view {args['view']}."}]


def run_item(client, model, item, thinking, seed, reasoning_effort=None, keep_thinking=True):
    """Run one episode and grade the final answer. Returns one record (a dict) for the run file."""
    mode = mode_name(thinking)
    image = load_image(item)
    views = [[0, 0, image.width, image.height]]  # regions of the original image, in pixels
    messages = [build_first_message(image, prompt_for(item))]
    turns = []
    final_text, failure = None, None
    used_tokens = 0
    start = time.time()

    for turn_index in range(MAX_TURNS):
        last_turn = turn_index == MAX_TURNS - 1
        max_tokens = min(MAX_TOKENS[mode], MAX_MODEL_LEN - used_tokens - CONTEXT_MARGIN)
        if max_tokens < 256:
            failure = "context_full"
            break
        response = chat(client, model, messages, thinking, seed, max_tokens, reasoning_effort,
                        tools=[ZOOM_TOOL], tool_choice="none" if last_turn else "auto")
        choice = response.choices[0]
        message = choice.message
        tool_calls = message.tool_calls or []
        turn = {
            "reasoning": getattr(message, "reasoning", None),
            "content": message.content,
            "tool_calls": [{"name": c.function.name, "arguments": c.function.arguments} for c in tool_calls],
            "tool_results": [],
            "finish_reason": choice.finish_reason,
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
        }
        turns.append(turn)
        used_tokens = response.usage.prompt_tokens + response.usage.completion_tokens

        if choice.finish_reason == "length":
            failure = "truncated"
            break
        if not tool_calls or last_turn:
            final_text = message.content
            break

        assistant = {
            "role": "assistant",
            "content": message.content or "",
            "tool_calls": [{"id": c.id, "type": "function",
                            "function": {"name": c.function.name, "arguments": c.function.arguments}}
                           for c in tool_calls],
        }
        if keep_thinking and turn["reasoning"]:
            assistant["reasoning"] = turn["reasoning"]  # vLLM's input field for earlier thinking
        messages.append(assistant)
        for i, call in enumerate(tool_calls):
            if call.function.name != "zoom":
                content = [{"type": "text", "text": f"Error: unknown tool '{call.function.name}'."}]
            elif i > 0:
                content = [{"type": "text", "text": "Error: only one zoom per turn."}]
            else:
                content = run_zoom(call.function.arguments, views, image)
            if turn_index == MAX_TURNS - 2:  # the next turn is the last one
                content[-1]["text"] += LAST_ZOOM_NOTE
            turn["tool_results"].append(next(part["text"] for part in content if part["type"] == "text"))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": content})

    seconds = time.time() - start
    answer_view = None
    if failure:
        result = {"pred_box": None, "iou": 0.0, "failure": failure}
    elif final_text and "<tool_call>" in final_text:
        result = {"pred_box": None, "iou": 0.0, "failure": "tool_call_instead_of_answer"}
    else:
        answer_view = parse_view(final_text)
        if answer_view >= len(views):
            result = {"pred_box": None, "iou": 0.0, "failure": "invalid_view"}
        else:
            result = grade(final_text, "stop", item, region=views[answer_view])

    return {
        "id": item["id"],
        "dataset": item["dataset"],
        "image": item["image"],
        "expression": item["expression"],
        "size": item["size"],
        "label_box": item["box"],
        "model": model,
        "thinking": thinking,
        "keep_thinking": keep_thinking,
        "reasoning_effort": reasoning_effort,
        "tools": ["zoom"],
        "max_turns": MAX_TURNS,
        "prompt": prompt_for(item),
        "sampling": SAMPLING[model][mode],
        "seed": seed,
        "turns": turns,
        "views": views,
        "n_zooms": len(views) - 1,
        "answer_view": answer_view,
        "content": final_text,
        "completion_tokens": sum(t["completion_tokens"] for t in turns),
        "seconds": round(seconds, 2),
        **result,
    }
