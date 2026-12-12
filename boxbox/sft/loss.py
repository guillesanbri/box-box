"""Cross-entropy over the trained tokens of a batch (SFT, and RL with an advantage weight)."""

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers.modeling_outputs import BaseModelOutputWithPooling


def trained_tokens(labels):
    """Number of tokens the loss is computed on.

    Position t predicts token t + 1, so the targets are labels[:, 1:].
    """
    return (labels[:, 1:] != -100).sum().item()


def summed_loss(model, inputs, labels, chunk_tokens=0):
    """Sum of the cross-entropy over the trained tokens of a batch."""
    return token_losses(model, inputs, labels, chunk_tokens).sum()


def token_losses(model, inputs, labels, chunk_tokens=0):
    """The cross-entropy of each trained token of a batch (N,), in the order of the
    batch's positions (-log p of each trained token).

    The logits are computed only at the trained positions. Logits for
    every position of a long sequence take several GiB. With chunk_tokens > 0,
    they are computed in chunks of that many tokens (less memory, more compute).
    """
    inputs = dict(inputs)
    # The batches are padded on the right, and the model is causal: a real
    # token only sees the tokens before it, all real, so it doesn't need the
    # padding mask (the padding's outputs are never trained on). With a padding
    # mask, attention leaves the flash kernel for a ~10x slower masked one.
    inputs.pop("attention_mask")
    if "image_embeds" in inputs:
        # cached ViT outputs: the model takes them instead of running the ViT
        image_embeds = inputs.pop("image_embeds")
        inputs["mm_encoder_outputs"] = {
            "image": BaseModelOutputWithPooling(pooler_output=(image_embeds,))
        }
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        # use_cache=False: in eval mode (validation) the model would build a
        # KV cache, which only generation needs
        output = model.model(**inputs, use_cache=False)  # last_hidden_state -> B, T, H
        mask = labels[:, 1:] != -100
        selected_hs = output.last_hidden_state[:, :-1][mask]  # N, H
        targets = labels[:, 1:][mask]  # N
        if chunk_tokens == 0:
            return chunk_losses(model.lm_head, selected_hs, targets)
        # In chunks of tokens, each chunk checkpointed: the backward recomputes one
        # chunk's logits at a time instead of keeping all of them from the forward.
        losses = []
        for start in range(0, len(targets), chunk_tokens):
            end = start + chunk_tokens
            losses.append(checkpoint(
                chunk_losses,
                model.lm_head,
                selected_hs[start:end],
                targets[start:end],
                use_reentrant=False,
            ))
        return torch.cat(losses)


def chunk_losses(lm_head, hidden_states, targets):
    """The cross-entropy of each token of a chunk."""
    logits = lm_head(hidden_states)  # N, Vocab
    return F.cross_entropy(logits, targets, reduction="none")
