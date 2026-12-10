"""Data-related utils for SFT."""

import json
import math
import queue
import random
import threading
from pathlib import Path

import torch
import torch.nn.functional as F

from boxbox.data import load_image
from boxbox.sft.image_cache import image_cache_path


def load_valid_single_pass_traces(
    data_dir: Path,
    teacher: str,
    completion_len_cap: int = -1,
    total_len_cap: int = -1,
    iou_thr: float = 0.5,
    thinking: bool = True,
):
    """
    Loads all valid single passes traces for a teacher model and a split.
    Valid traces are those where there is a valid output bbox with iou >= iou_thr.

    Args:
        data_dir: Path to the directory holding the relevant traces jsonl files.
        teacher: HF-style name of the teacher. i.e. "Qwen/Qwen3.8-27B".
        completion_len_cap: Max completion tokens in the valid traces.
                            Mainly used for trace quality purposes. Defaults to -1 (disabled).
        total_len_cap: Max total tokens (prompt + completion) in the valid traces.
                       Mainly used for memory limiting purposes. Defaults to -1 (disabled).
                       Both caps use the teacher's token counts from the records. The
                       student's sequences are ~42 tokens shorter (the teacher's template
                       adds a 43-token system prompt; the student's adds the closing
                       <|im_end|> to the completion), so the caps are slightly conservative.
        iou_thr: Threshold to consider a model detection as valid. Defaults to 0.5.
        thinking: Load the thinking-on traces (default) or the thinking-off ones.

    Returns:
        Return a list of dictionaries containing valid traces from a single-pass
        run.
    """
    valid_traces = []
    teacher = teacher.lower().split("/")[-1]
    mode = "thinking-on" if thinking else "thinking-off"
    files = sorted(data_dir.rglob(f"{teacher}_single_{mode}*.jsonl"))
    for f in files:
        print(f)
        with open(f) as fo:
            responses = [json.loads(l) for l in fo.readlines()]
            for response in responses:
                # TODO: maybe interesting to filter better boxes (i.e. higher iou)
                under_completion_budget = (
                    completion_len_cap == -1
                    or response.get("completion_tokens", float("inf"))
                    <= completion_len_cap
                )
                under_total_budget = (
                    total_len_cap == -1
                    or (
                        response.get("prompt_tokens", float("inf"))
                        + response.get("completion_tokens", float("inf"))
                    )
                    <= total_len_cap
                )
                if (
                    response.get("iou", 0.0) >= iou_thr
                    and under_completion_budget
                    and under_total_budget
                ):
                    valid_traces.append(response)
    print(f"[{data_dir.name}] Num. of valid traces: {len(valid_traces)}")
    # print(f"[{split}] Num. of unique images: {len(set(t["image"] for t in valid_traces))}")
    return valid_traces


class SinglePassDataset:
    """
    Items are (features, labels). With image_cache_dir (see image_cache.py),
    the features have the cached "image_embeds" instead of "pixel_values", and
    the image isn't loaded or processed.
    """

    def __init__(self, traces, processor, image_cache_dir=None):
        self.traces = traces
        self.num_traces = len(traces)
        self.processor = processor
        self.image_cache_dir = image_cache_dir
        self.pad_token_id = processor.tokenizer.pad_token_id

    def __len__(self):
        return self.num_traces

    def approx_length(self, index):
        """Sequence length of an item without making it: the teacher's token
        counts, which are the student's length + 42 (its system prompt)."""
        trace = self.traces[index]
        return trace["prompt_tokens"] + trace["completion_tokens"]

    def expand_image_token(self, text, image_grid_thw):
        """Repeat the image placeholder token as the processor does: one per
        2x2 merged patches (image_grid_thw.prod() // 4). Those positions get
        the ViT's output instead of a text embedding."""
        merge_length = self.processor.image_processor.merge_size**2
        num_image_tokens = image_grid_thw[0].prod().item() // merge_length
        image_token = self.processor.image_token
        return text.replace(image_token, image_token * num_image_tokens)

    def __getitem__(self, index):
        trace = self.traces[index]
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": trace["prompt"]},
                ],
            },
            {
                "role": "assistant",
                "reasoning_content": trace["reasoning"],
                "content": trace["content"],
            },
        ]

        # apply_chat_template with tokenize=False returns text.
        # Thinking off (traces without reasoning): the prompt ends with an empty
        # "<think>\n\n</think>\n\n", so only the answer is trained on.
        thinking = trace["thinking"]
        # the text we have to mask during SFT
        rendered_prompt_only = self.processor.apply_chat_template(
            [messages[0]], add_generation_prompt=True, enable_thinking=thinking
        )
        # the text we pass to the model
        rendered_text = self.processor.apply_chat_template(messages, enable_thinking=thinking)

        if self.image_cache_dir is None:
            # the tokens get placeholder tokens for what will be image tokens
            # which are embedded with a ViT and not the text embedding layer.
            img = load_image(trace)
            batch_features = self.processor(
                text=rendered_text, images=[img], return_tensors="pt"
            )
        else:
            # The image isn't needed: the cache has the ViT's output and the
            # grid. We do the processor's text part ourselves (the processor
            # refuses image tokens without images): tokenize the expanded text
            # and mark the image tokens in mm_token_type_ids.
            cached = torch.load(image_cache_path(self.image_cache_dir, trace))
            expanded_text = self.expand_image_token(rendered_text, cached["image_grid_thw"])
            batch_features = dict(self.processor.tokenizer(expanded_text, return_tensors="pt"))
            batch_features["mm_token_type_ids"] = torch.tensor(
                self.processor.create_mm_token_type_ids(batch_features["input_ids"])
            )
            batch_features["image_embeds"] = cached["image_embeds"]
            batch_features["image_grid_thw"] = cached["image_grid_thw"]

        features = {
            k: (v[0] if k not in ("pixel_values", "image_embeds", "image_grid_thw") else v)
            for k, v in batch_features.items()
        }

        # The prompt-only tokens, to know how many to mask. Processing the image
        # again would only tell us how many placeholder tokens it takes, so we
        # expand the placeholder and only tokenize the text.
        prompt_only_expanded = self.expand_image_token(
            rendered_prompt_only, features["image_grid_thw"]
        )
        input_ids_to_mask = self.processor.tokenizer(
            prompt_only_expanded, return_tensors="pt"
        )["input_ids"][0]

        # build the labels: prompt and image tokens shouldn't be learned
        labels = features["input_ids"].clone()
        input_ids = features["input_ids"]

        num_masked_toks = len(input_ids_to_mask)
        assert torch.equal(
            input_ids_to_mask,
            input_ids[:num_masked_toks],
        ), "mismatch in the tokens to be masked."
        labels[:num_masked_toks] = -100

        return features, labels


def collate(input_list, pad_token_id):

    batch_input_ids = []
    batch_attention_mask = []
    batch_mm_token_type_ids = []
    batch_labels = []
    batch_images = []
    batch_image_grid_thw = []

    # the images are either pixels (for the ViT) or cached ViT outputs; both
    # are concatenated along the first dim (patches or image tokens)
    image_key = "image_embeds" if "image_embeds" in input_list[0][0] else "pixel_values"
    max_len = max(f_l[0]["input_ids"].shape[0] for f_l in input_list)
    # Pad to a multiple of 8: torch.compile makes a separate graph for lengths
    # that are and aren't multiples of 8, so this halves the graphs to compile.
    max_len = math.ceil(max_len / 8) * 8

    # iterate over (features, labels)
    for fs, ls in input_list:
        to_pad_right = (0, max_len - len(fs["input_ids"]))

        padded_in_ids = F.pad(fs["input_ids"], to_pad_right, value=pad_token_id)
        batch_input_ids.append(padded_in_ids)

        padded_ls = F.pad(ls, to_pad_right, value=-100)
        batch_labels.append(padded_ls)

        padded_am = F.pad(fs["attention_mask"], to_pad_right, value=0)
        batch_attention_mask.append(padded_am)

        padded_mmttids = F.pad(fs["mm_token_type_ids"], to_pad_right, value=0)
        batch_mm_token_type_ids.append(padded_mmttids)

        batch_images.append(fs[image_key])
        batch_image_grid_thw.append(fs["image_grid_thw"])

    return {
        "input_ids": torch.stack(batch_input_ids, dim=0),
        "attention_mask": torch.stack(batch_attention_mask, dim=0),
        "mm_token_type_ids": torch.stack(batch_mm_token_type_ids, dim=0),
        image_key: torch.cat(batch_images, dim=0),
        "image_grid_thw": torch.cat(batch_image_grid_thw, dim=0),
    }, torch.stack(batch_labels, dim=0)


# TODO: Add distributed dataloaders
class SinglePassDataloader:
    """
    Stateful dataloader: get_batch() returns the next batch and moves forward.
    When the remaining items can't fill a batch, they are dropped and a new
    epoch starts. With shuffle=True, each epoch visits the items in a new
    random order, seeded with the string "{seed}-{epoch}".

    With sort_group_size, each group of sort_group_size consecutive items of
    that order is sorted by length (longest first), so a batch gets items of
    similar length and needs less padding. A group is still the same set of
    items: with sort_group_size = bs * grad_accum_steps, an optimizer step
    trains on the same sequences as without sorting (while the groups line up
    with the steps: an epoch that starts inside a step shifts them).
    """

    def __init__(self, dataset, bs, collate_fn, shuffle=False, seed=0, sort_group_size=None):
        self.dataset = dataset
        self.bs = bs
        self.collate_fn = collate_fn
        self.shuffle = shuffle
        self.seed = seed
        self.sort_group_size = sort_group_size
        self.current_index = 0
        self.epoch = 0
        self.steps_per_epoch = len(dataset) // bs
        self.update_order()

    def update_order(self):
        """Set the order in which the dataset items are visited in self.epoch."""
        self.order = list(range(len(self.dataset)))
        if self.shuffle:
            random.Random(f"{self.seed}-{self.epoch}").shuffle(self.order)
        if self.sort_group_size is not None:
            n = self.sort_group_size
            groups = [self.order[i : i + n] for i in range(0, len(self.order), n)]
            self.order = [
                index
                for group in groups
                for index in sorted(group, key=self.dataset.approx_length, reverse=True)
            ]

    def get_batch(self):
        features_labels = [
            self.dataset[self.order[i]]
            for i in range(self.current_index, self.current_index + self.bs)
        ]

        self.current_index += self.bs

        if self.current_index + self.bs > len(self.dataset):
            self.current_index = 0
            self.epoch += 1
            self.update_order()

        return self.collate_fn(features_labels, self.dataset.pad_token_id)


class Prefetcher:
    """
    Makes the next batches of a dataloader in a background thread, while the
    main thread trains on the current ones. get_batch() returns the batches in
    the same order as dataloader.get_batch() would.

    The thread keeps up to `size` batches ready, so the dataloader's state
    (current_index, epoch) is up to `size` batches ahead of the batches
    returned. self.epoch is the epoch progress at the last batch returned.
    """

    def __init__(self, dataloader, size):
        self.dataloader = dataloader
        self.queue = queue.Queue(maxsize=size)
        self.epoch = 0.0
        self.stopped = threading.Event()
        # daemon: the thread doesn't keep the process alive at the end
        self.thread = threading.Thread(target=self.fill_queue, daemon=True)
        self.thread.start()

    def fill_queue(self):
        dl = self.dataloader
        try:
            while not self.stopped.is_set():
                batch = dl.get_batch()
                epoch = dl.epoch + dl.current_index / len(dl.dataset)
                # wait while the queue is full, checking every second whether to stop
                while not self.stopped.is_set():
                    try:
                        self.queue.put((batch, epoch), timeout=1)
                        break
                    except queue.Full:
                        pass
        except Exception as e:
            # hand the error to the main thread, which would otherwise wait forever
            self.queue.put((e, None))

    def close(self):
        """Stop the thread (at the end of training)."""
        self.stopped.set()
        self.thread.join()

    def get_batch(self):
        batch, epoch = self.queue.get()
        if isinstance(batch, Exception):
            raise batch
        self.epoch = epoch
        return batch
