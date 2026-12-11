"""Multi-turn (zoom) episodes for SFT.

An episode of the zoom harness (boxbox/agent.py) is rebuilt as the chat messages the
model saw: the full image (view 0) and the prompt; for each turn, the assistant's
thinking and tool call, then the tool's result (a zoomed view and a text, or an error
text); and the final-answer request (a user message) before the last turn.

Training sequences: the chat template keeps an assistant turn's thinking only while no
user message comes after it. So at the last turn of a 3-turn episode (after the
final-answer request) the model saw the earlier turns without their thinking. Every
assistant turn is trained in the context it was generated in: a turn whose context
starts with the previous turn's sequence continues that sequence, otherwise it starts
a new one. The loss is on the assistant turns only.
"""

import json
import re
from pathlib import Path

import torch

from boxbox.agent import MAX_TURNS, TOOLS
from boxbox.sft.image_cache import image_cache_path, view_image

# A repairable episode: the first zoom used the argument 'bbox' instead of 'bbox_2d', and the
# next turn made the same zoom with 'bbox_2d'.
REPAIRABLE_ERROR = "Error: unknown argument 'bbox'."
# An answer written after the final-answer request that refers to it: it contradicts the
# repaired episode, where the model could still zoom.
NO_MORE_ZOOM = re.compile(r"(cannot|can.t|no more|not allowed to|unable to) zoom|final answer now|zoom anymore", re.I)


def is_error(result):
    return result.startswith("Error")


def kind_of(trace):
    """"clean" (no tool error), "repairable" (see repair) or None (anything else)."""
    turns = trace["turns"]
    errors = [r for turn in turns for r in turn["tool_results"] if is_error(r)]
    if not errors:
        return "clean"
    if len(turns) != 3 or len(errors) != 1 or len(turns[0]["tool_results"]) != 1:
        return None
    if not turns[0]["tool_results"][0].startswith(REPAIRABLE_ERROR) or not turns[1]["tool_results"]:
        return None
    if is_error(turns[1]["tool_results"][0]) or NO_MORE_ZOOM.search(turns[2]["reasoning"] or ""):
        return None
    try:
        failed = json.loads(turns[0]["tool_calls"][0]["arguments"])
        retried = json.loads(turns[1]["tool_calls"][0]["arguments"])
        failed_box = failed["bbox"] if isinstance(failed["bbox"], list) else json.loads(failed["bbox"])
    except (json.JSONDecodeError, KeyError, TypeError, IndexError):
        return None
    same_zoom = failed_box == retried.get("bbox_2d") and failed.get("view") == retried.get("view")
    return "repairable" if same_zoom else None


def repair(trace):
    """The episode without the failed zoom: turn 0's thinking with turn 1's call (the same
    zoom, with the right argument name), then the answer turn. The answer turn is the
    teacher's, generated after the final-answer request (not part of the repaired episode)."""
    failed, retried, answer = trace["turns"]
    zoom_turn = dict(retried, reasoning=failed["reasoning"], content=failed["content"],
                     prompt_tokens=failed["prompt_tokens"], completion_tokens=failed["completion_tokens"])
    return dict(trace, turns=[zoom_turn, answer], repaired=True)


def load_zoom_traces(data_dir: Path, teacher: str, total_len_cap: int = -1, kinds=("clean", "repaired"),
                     items_file=None, iou_thr: float = 0.5):
    """One episode per item from the zoom runs of a teacher (thinking on) in data_dir:
    a right one (IoU >= iou_thr) of the first kind in `kinds` that the item has
    ("clean" or "repaired"), the first one in file order (sorted file names).

    total_len_cap: max tokens of the last turn (the teacher's prompt + completion
    counts; a repaired episode is a little shorter). -1 = no cap.
    items_file: a jsonl with an "id" per line: only these items.
    """
    teacher = teacher.lower().split("/")[-1]
    files = sorted(data_dir.rglob(f"{teacher}_zoom_thinking-on*.jsonl"))
    items = {json.loads(line)["id"] for line in open(items_file)} if items_file else None
    found = {}  # (item id, kind) -> the first trace
    for f in files:
        print(f)
        for line in open(f):
            trace = json.loads(line)
            if items is not None and trace["id"] not in items:
                continue
            if trace["failure"] or (trace["iou"] or 0) < iou_thr:
                continue
            last = trace["turns"][-1]
            if total_len_cap != -1 and last["prompt_tokens"] + last["completion_tokens"] > total_len_cap:
                continue
            kind = {"clean": "clean", "repairable": "repaired"}.get(kind_of(trace))
            if kind in kinds and (trace["id"], kind) not in found:
                found[trace["id"], kind] = trace if kind == "clean" else repair(trace)
    traces = []
    for item_id in sorted({item_id for item_id, _ in found}):
        kind = next(k for k in kinds if (item_id, k) in found)
        traces.append(found[item_id, kind])
    n_repaired = sum(t.get("repaired", False) for t in traces)
    print(f"[{data_dir.name}] {len(traces)} zoom episodes ({n_repaired} repaired)")
    return traces


def episode_messages(trace):
    """The chat messages of an episode as the harness sent them (images as placeholders),
    and the region of each image, in order of appearance (None = the full image)."""
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": trace["prompt"]}]}]
    regions = [None]
    turns = trace["turns"]
    for i, turn in enumerate(turns):
        messages.append({
            "role": "assistant",
            "content": turn["content"] or "",
            "reasoning_content": turn["reasoning"] or "",
            "tool_calls": [{"type": "function", "function": {"name": c["name"], "arguments": json.loads(c["arguments"])}}
                           for c in turn["tool_calls"]],
        })
        if i == len(turns) - 1:
            break
        for result in turn["tool_results"]:
            if is_error(result):
                content = [{"type": "text", "text": result}]
            else:
                content = [{"type": "image"}, {"type": "text", "text": result}]
                regions.append(trace["views"][len(regions)])
            messages.append({"role": "tool", "content": content})
        if i == MAX_TURNS - 2:  # the harness asks for the final answer before the last turn
            messages.append({"role": "user", "content": trace["final_answer_request"]})
    return messages, regions


def episode_images(trace):
    """(trace, region) of every image of an episode, for the image cache."""
    return [(trace, region) for region in episode_messages(trace)[1]]


class ZoomDataset:
    """Items are (features, labels), one per training sequence (see the module docstring).
    With image_cache_dir (see image_cache.py), the features have the cached
    "image_embeds" instead of "pixel_values"."""

    def __init__(self, traces, processor, image_cache_dir=None):
        self.processor = processor
        self.image_cache_dir = image_cache_dir
        self.pad_token_id = processor.tokenizer.pad_token_id
        # one dict per sequence: the trace, the regions of its episode's images, the
        # sequence's text, the (prompt, prompt + turn) texts of its trained turns, and
        # an approximate length (the teacher's token count at its last turn)
        self.sequences = []
        for trace in traces:
            messages, regions = episode_messages(trace)
            assistant_indices = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
            sequence = None
            for turn, i in zip(trace["turns"], assistant_indices):
                prompt = self.render(messages[:i], generation_prompt=True)
                full = self.render(messages[: i + 1], generation_prompt=False)
                assert full.startswith(prompt), "a turn's rendering doesn't start with its prompt"
                length = turn["prompt_tokens"] + turn["completion_tokens"]
                if sequence is not None and prompt.startswith(sequence["text"]):
                    sequence["text"] = full
                    sequence["turns"].append((prompt, full))
                    sequence["approx_length"] = length
                else:
                    sequence = {"trace": trace, "regions": regions, "text": full,
                                "turns": [(prompt, full)], "approx_length": length}
                    self.sequences.append(sequence)

    def render(self, messages, generation_prompt):
        return self.processor.apply_chat_template(
            messages, tools=TOOLS, add_generation_prompt=generation_prompt, enable_thinking=True
        )

    def __len__(self):
        return len(self.sequences)

    def approx_length(self, index):
        return self.sequences[index]["approx_length"]

    def expand_image_tokens(self, text, image_grid_thw):
        """Repeat each image's placeholder token as the processor does: one per 2x2 merged
        patches of that image (its row of image_grid_thw, in order)."""
        image_token = self.processor.image_token
        merge_length = self.processor.image_processor.merge_size**2
        parts = text.split(image_token)
        expanded = parts[0]
        for grid, part in zip(image_grid_thw, parts[1:]):
            expanded += image_token * (grid.prod().item() // merge_length) + part
        return expanded

    def token_count(self, text, image_grid_thw):
        return len(self.processor.tokenizer(self.expand_image_tokens(text, image_grid_thw))["input_ids"])

    def __getitem__(self, index):
        sequence = self.sequences[index]
        trace, text = sequence["trace"], sequence["text"]
        regions = sequence["regions"][: text.count(self.processor.image_token)]

        if self.image_cache_dir is None:
            images = [view_image(trace, region) for region in regions]
            batch_features = self.processor(text=text, images=images, return_tensors="pt")
        else:
            # as in SinglePassDataset: the cached ViT outputs, and the processor's text part
            cached = [torch.load(image_cache_path(self.image_cache_dir, trace, r)) for r in regions]
            image_grid_thw = torch.cat([c["image_grid_thw"] for c in cached])
            batch_features = dict(self.processor.tokenizer(
                self.expand_image_tokens(text, image_grid_thw), return_tensors="pt"))
            batch_features["mm_token_type_ids"] = torch.tensor(
                self.processor.create_mm_token_type_ids(batch_features["input_ids"])
            )
            batch_features["image_embeds"] = torch.cat([c["image_embeds"] for c in cached])
            batch_features["image_grid_thw"] = image_grid_thw

        features = {
            k: (v[0] if k not in ("pixel_values", "image_embeds", "image_grid_thw") else v)
            for k, v in batch_features.items()
        }
        input_ids = features["input_ids"]

        # labels: only the trained turns' tokens (their thinking, tool call and <|im_end|>)
        labels = torch.full_like(input_ids, -100)
        for prompt, full in sequence["turns"]:
            start = self.token_count(prompt, features["image_grid_thw"])
            end = self.token_count(full, features["image_grid_thw"])
            assert torch.equal(
                self.processor.tokenizer(self.expand_image_tokens(full, features["image_grid_thw"]),
                                         return_tensors="pt")["input_ids"][0],
                input_ids[:end],
            ), "a turn's tokens are not a prefix of the sequence's tokens."
            labels[start:end] = input_ids[start:end]
        return features, labels
