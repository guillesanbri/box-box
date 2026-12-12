"""Multi-turn REC with tools (zoom, answer).

An episode: the model sees the full image (view 0) and the question. On each turn
it calls a tool: zoom (returns a new view) or answer (ends the episode). Before the
last turn, a user message asks for the final answer; a zoom on the last turn is a
failure. Both tools are offered on every turn, so every turn's prompt starts with
the previous one (prefix cache). The whole conversation, including the thinking of
earlier turns, stays in context unless keep_thinking is False.
"""

import json
import time

from boxbox.answers import grade, grade_box, parse_view
from boxbox.data import image_to_data_url, load_image
from boxbox.models import MAX_MODEL_LEN, MAX_TOKENS, SAMPLING, chat, mode_name, request_seed
from boxbox.single_turn import task_sentence
from boxbox import zoom
from boxbox.zoom import ZOOM_TOOL, check_argument_names, crop_view, zoom_region

MAX_TURNS = 3
CONTEXT_MARGIN = 2048  # tokens kept free for the next tool result (text + one image)

ANSWER_TOOL = {
    "type": "function",
    "function": {
        "name": "answer",
        "description": "Give your final answer and end the episode: the bounding box of the main object.",
        "parameters": {
            "type": "object",
            "properties": {
                "view": {"type": "integer", "description": "The view the box is in (0 is the full image)."},
                "bbox_2d": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "[x1, y1, x2, y2] in the 0-1000 coordinates of that view, "
                                   "for example [100, 200, 400, 500].",
                },
            },
            "required": ["view", "bbox_2d"],
        },
    },
}
TOOLS = [ZOOM_TOOL, ANSWER_TOOL]

TOOL_INSTRUCTIONS = (
    "Before answering, you can use the zoom tool to look at a region in more detail. "
    "Every image you see is a view: view 0 is the full image, and each zoom returns a new view. "
    f"You can zoom at most {MAX_TURNS - 1} times. "
    "Give your final answer with the answer tool, in the coordinates of one view."
)


def prompt_for(item):
    """The task sentence (per dataset, shared with single-turn), then the tool instructions."""
    return " ".join([task_sentence(item), TOOL_INSTRUCTIONS])


def build_first_message(image, prompt):
    return {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": image_to_data_url(image)}},
            {"type": "text", "text": prompt},
        ],
    }


# Sent as a user message before the last turn. The tools stay in the request (and so in the
# system prompt), so every turn's prompt starts with the previous one.
FINAL_ANSWER_REQUEST = "You cannot zoom anymore. Give your final answer now with the answer tool."


# text of a successful zoom's result, and of one whose region was expanded to the minimum size
VIEW_RESULT = "View {new}: the requested region of view {parent}."
VIEW_RESULT_EXPANDED = ("View {new}: the requested region of view {parent}, expanded around its center "
                        "to the minimum size ({side} pixels of the original image per side).")


def run_zoom(arguments, views, image):
    """Execute one zoom call. Returns the tool message content (text, plus the new view on success)."""
    try:
        args = json.loads(arguments)
        error = check_argument_names(args)
        if not error:
            region, error, expanded = zoom_region(views, args.get("view"), args.get("bbox_2d"),
                                                  image.width, image.height)
    except (json.JSONDecodeError, AttributeError, TypeError):
        region, error = None, "Error: the arguments must be a JSON object with 'view' and 'bbox_2d'."
    if error:
        return [{"type": "text", "text": error}]
    views.append(region)
    text = VIEW_RESULT_EXPANDED if expanded else VIEW_RESULT
    return [{"type": "image_url", "image_url": {"url": image_to_data_url(crop_view(image, region))}},
            {"type": "text", "text": text.format(new=len(views) - 1, parent=args["view"], side=zoom.MIN_CROP_SIDE)}]


def grade_episode(final_text, answer_arguments, failure, views, item):
    """Grade the end of an episode. `failure` is set if the episode ended without an answer.

    The answer is the answer tool's arguments if it was called, else the text of the last turn.
    Returns (answer_view, {"pred_box", "iou", "failure"}).
    """
    if failure:
        return None, {"pred_box": None, "iou": 0.0, "failure": failure}
    if answer_arguments is not None:
        try:
            args = json.loads(answer_arguments)
            view, box = args["view"], args["bbox_2d"]
        except (json.JSONDecodeError, KeyError, TypeError):
            return None, {"pred_box": None, "iou": 0.0, "failure": "invalid_answer"}
        if not (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)):
            return None, {"pred_box": None, "iou": 0.0, "failure": "invalid_answer"}
        if not isinstance(view, int) or not 0 <= view < len(views):
            return view, {"pred_box": None, "iou": 0.0, "failure": "invalid_view"}
        return view, grade_box(box, item, region=views[view])
    if final_text and "<tool_call>" in final_text:
        return None, {"pred_box": None, "iou": 0.0, "failure": "tool_call_instead_of_answer"}
    answer_view = parse_view(final_text)
    if answer_view >= len(views):
        return answer_view, {"pred_box": None, "iou": 0.0, "failure": "invalid_view"}
    return answer_view, grade(final_text, "stop", item, region=views[answer_view])


def run_item(client, model, item, thinking, seed, reasoning_effort=None, keep_thinking=True, sampling_model=None,
             max_tokens_per_turn=None, return_token_ids=False, sampling=None):
    """Run one episode and grade the final answer. Returns one record (a dict) for the run file.

    sampling_model: take the sampling settings of this model instead (for a fine-tuned
    checkpoint, its base model).
    max_tokens_per_turn: instead of MAX_TOKENS of the thinking mode.
    return_token_ids: our vLLM server only (RL); each turn also gets "prompt_token_ids"
    (the whole context the turn was sampled from), "token_ids" (the sampled tokens) and
    "logprobs" (the server's logprob of each sampled token).
    sampling: sampling settings instead of the model's (see models.chat)."""
    mode = mode_name(thinking)
    image = load_image(item)
    views = [[0, 0, image.width, image.height]]  # regions of the original image, in pixels
    messages = [build_first_message(image, prompt_for(item))]
    turns = []
    final_text, answer_arguments, failure = None, None, None
    used_tokens = 0
    start = time.time()

    for turn_index in range(MAX_TURNS):
        last_turn = turn_index == MAX_TURNS - 1
        max_tokens = min(max_tokens_per_turn or MAX_TOKENS[mode], MAX_MODEL_LEN - used_tokens - CONTEXT_MARGIN)
        if max_tokens < 256:
            failure = "context_full"
            break
        response = chat(client, model, messages, thinking, request_seed(seed, item["id"], turn_index),
                        max_tokens, reasoning_effort,
                        tools=TOOLS, tool_choice="auto", sampling_model=sampling_model,
                        return_token_ids=return_token_ids, sampling=sampling)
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
        if return_token_ids:
            turn["prompt_token_ids"] = response.model_extra["prompt_token_ids"]
            turn["token_ids"] = choice.model_extra["token_ids"]
            turn["logprobs"] = [token.logprob for token in choice.logprobs.content]
        turns.append(turn)
        used_tokens = response.usage.prompt_tokens + response.usage.completion_tokens

        if choice.finish_reason == "length":
            failure = "truncated"
            break
        answer_calls = [c for c in tool_calls if c.function.name == "answer"]
        if answer_calls:
            answer_arguments = answer_calls[0].function.arguments
            break
        if not tool_calls:  # an answer written as text
            final_text = message.content
            break
        if last_turn:
            failure = "tool_call_instead_of_answer"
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
            turn["tool_results"].append(next(part["text"] for part in content if part["type"] == "text"))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
        if turn_index == MAX_TURNS - 2:  # the next turn is the last one
            messages.append({"role": "user", "content": FINAL_ANSWER_REQUEST})

    seconds = time.time() - start
    answer_view, result = grade_episode(final_text, answer_arguments, failure, views, item)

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
        "tools": [tool["function"]["name"] for tool in TOOLS],
        "max_turns": MAX_TURNS,
        "prompt": prompt_for(item),
        "final_answer_request": FINAL_ANSWER_REQUEST,  # user message before the last turn
        "sampling": sampling or SAMPLING[sampling_model or model][mode],
        "seed": seed,
        "turns": turns,
        "views": views,
        "n_zooms": len(views) - 1,
        "answer_view": answer_view,
        "content": final_text,
        "answer_arguments": answer_arguments,
        "completion_tokens": sum(t["completion_tokens"] for t in turns),
        "seconds": round(seconds, 2),
        **result,
    }
