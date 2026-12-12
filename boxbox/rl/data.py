"""Training sequences from RL rollouts (zoom episodes sampled by our vLLM server).

The sequences are built from the token ids vLLM saw and sampled (each turn of the
record has "prompt_token_ids" and "token_ids", see agent.run_item), not by rendering
the episode's text again: the loss is then on exactly the sampled tokens, including
truncated turns, which the chat template would close with tokens never sampled.

As in SFT (boxbox/sft/zoom_data.py), a turn whose prompt starts with the previous
turn's prompt + sampled tokens continues that sequence; otherwise (the earlier
thinking dropped after the final-answer request) it starts a new one.
"""

import torch

from boxbox.sft.image_cache import view_image


def episode_sequences(record):
    """[(token ids, [(start, end) of each sampled span], the server's logprobs of the
    sampled tokens in order)] of an episode."""
    sequences = []
    for turn in record["turns"]:
        prompt, sampled, logprobs = turn["prompt_token_ids"], turn["token_ids"], turn["logprobs"]
        assert len(logprobs) == len(sampled), "one logprob per sampled token"
        span = (len(prompt), len(prompt) + len(sampled))
        if sequences and prompt[: len(sequences[-1][0])] == sequences[-1][0]:
            _, spans, earlier_logprobs = sequences[-1]
            sequences[-1] = (prompt + sampled, spans + [span], earlier_logprobs + logprobs)
        else:
            sequences.append((prompt + sampled, [span], logprobs))
    return sequences


def episode_regions(record):
    """The region of every image of the episode, in order (None = the full image)."""
    return [None] + record["views"][1:]


def sequence_features(record, ids, processor):
    """Model inputs of one sequence: its token ids and the pixels of its images (the
    first n images of the episode, n = the image placeholders in the sequence)."""
    vision_start = processor.tokenizer.convert_tokens_to_ids("<|vision_start|>")
    n_images = ids.count(vision_start)
    images = [view_image(record, region) for region in episode_regions(record)[:n_images]]
    image_inputs = processor.image_processor(images=images, return_tensors="pt")
    # every image's placeholder count must match its grid, as vLLM expanded it
    image_pad = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
    expected = (image_inputs["image_grid_thw"].prod(dim=1) // processor.image_processor.merge_size**2).sum()
    assert ids.count(image_pad) == expected, "image placeholders don't match the image grids"
    input_ids = torch.tensor(ids)
    return {
        "input_ids": input_ids,
        "attention_mask": torch.ones_like(input_ids),
        "mm_token_type_ids": torch.tensor(processor.create_mm_token_type_ids([ids])[0]),
        "pixel_values": image_inputs["pixel_values"],
        "image_grid_thw": image_inputs["image_grid_thw"],
    }


def sampled_mask(length, spans):
    """Bool tensor, True at the positions of sampled tokens."""
    mask = torch.zeros(length, dtype=torch.bool)
    for start, end in spans:
        mask[start:end] = True
    return mask
