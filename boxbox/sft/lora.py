"""LoRA: train a low-rank update of frozen linear layers.

A linear layer y = W x becomes y = W x + (alpha / rank) * B A x, with W frozen
and only A (rank x in) and B (out x rank) trained. B starts at zero, so training
starts from the base model.
"""

import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    """A frozen nn.Linear plus a trainable low-rank update."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.scale = alpha / rank
        # fp32 master weights for the trained part, whatever the base's dtype
        # (bf16); under autocast the matmuls run in bf16 anyway
        device = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=device, dtype=torch.float32))
        # the same init as nn.Linear's weight
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A.T @ self.lora_B.T) * self.scale

    def merged_weight(self):
        """W + (alpha / rank) * B A, in the base's dtype."""
        delta = (self.lora_B @ self.lora_A) * self.scale
        return (self.base.weight.float() + delta).to(self.base.weight.dtype)


def add_lora(module: nn.Module, targets: list[str], rank: int, alpha: float) -> int:
    """Replace every nn.Linear inside module whose name ends with one of targets
    (e.g. "q_proj") by a LoRALinear. Returns the number of layers replaced."""
    to_replace = [
        (name, child)
        for name, child in module.named_modules()
        if isinstance(child, nn.Linear) and name.split(".")[-1] in targets
    ]
    for name, child in to_replace:
        parent_name, _, child_name = name.rpartition(".")
        parent = module.get_submodule(parent_name)
        setattr(parent, child_name, LoRALinear(child, rank, alpha))
    return len(to_replace)


@torch.no_grad()
def merged_state_dict(model: nn.Module) -> dict:
    """The model's state dict with every LoRA update merged into its base weight,
    under the names of the model without LoRA (a plain checkpoint, e.g. for vLLM)."""
    state_dict = model.state_dict()
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            del state_dict[f"{name}.lora_A"], state_dict[f"{name}.lora_B"]
            del state_dict[f"{name}.base.weight"]
            state_dict[f"{name}.weight"] = module.merged_weight()
            if module.base.bias is not None:
                state_dict[f"{name}.bias"] = state_dict.pop(f"{name}.base.bias")
    return state_dict
