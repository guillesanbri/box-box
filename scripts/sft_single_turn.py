"""Fine-tune a model using traces from a single-pass run of a bigger model.

With `episodes: zoom` in the config, the traces are zoom episodes instead (one
or more assistant turns with zoom calls, then the answer). An episode becomes
one or two training sequences: see boxbox/sft/zoom_data.py.

Usage:
  uv run scripts/sft_single_turn.py --config configs/debug.yaml

Several configs run one after the other, each its own run (and wandb run):
  uv run scripts/sft_single_turn.py --config configs/sweep/*.yaml
  # every config once per seed (overrides the config's seed)
  uv run scripts/sft_single_turn.py --config configs/sweep/a.yaml configs/sweep/b.yaml --seeds 1 2

Writes to runs/sft/<config name>_<date-time>/:
  config.yaml    a copy of the config
  metrics.jsonl  one line per optimizer step (train loss, lr, grad norm, ...)
                 and one per validation (val loss)
  checkpoints/step-<N>/  the model and processor every save_every optimizer
                         steps and at the end of training

With cache_image_embeddings, the frozen ViT's outputs are saved to
runs/image_embeddings/<student>/ by the first run (~5 GB for the 0.8B on the
AerialVG traces) and reused by the next ones.

Speed measurement (same config, so the same first steps and data every time):
  uv run scripts/sft_single_turn.py --config configs/debug.yaml --profile

  Runs PROFILE_WARMUP_STEPS + PROFILE_TIMED_STEPS + PROFILE_TRACED_STEPS optimizer
  steps, without validation or checkpoint, and writes to
  runs/profiling/<config name>_<date-time>_<commit>/:
    metrics.jsonl          one line per step, as in training
    trace.json.gz          torch.profiler trace of the traced steps (open in ui.perfetto.dev)
    ops_by_gpu_time.txt    operators sorted by GPU time, over the traced steps
    ops_by_cpu_time.txt    operators sorted by CPU time, over the traced steps
    summary.json           speed over the timed steps, versions, commit

  CPU flamegraph of the same run (py-spy samples the Python stacks from outside;
  --nonblocking so it doesn't pause the process):
    uvx py-spy record --nonblocking -o flame.svg -- .venv/bin/python \
        scripts/sft_single_turn.py --config configs/debug.yaml --profile

TODO: improve the speed (list in TODO.md)
TODO: look into the grad clipping value. With grad_clip 1.0 the grad norm is ~5,
      so every step is clipped; a higher value (e.g. ~10) would only catch spikes.
"""

import argparse
import gc
import json
import math
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

# The CUDA allocator grows its memory segments instead of only making new
# fixed-size ones: less fragmentation with sequences of varying lengths.
# Set before torch starts using CUDA.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
import transformers
import wandb
from torch.utils.checkpoint import checkpoint
import yaml
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.modeling_outputs import BaseModelOutputWithPooling

from boxbox.sft.data import (
    load_valid_single_pass_traces,
    Prefetcher,
    SinglePassDataloader,
    SinglePassDataset,
    collate,
)
from boxbox.sft.image_cache import build_image_cache
from boxbox.sft.lora import add_lora, merged_state_dict
from boxbox.sft.zoom_data import ZoomDataset, episode_images, load_zoom_traces
from boxbox.sft.profiling import git_commit, gpu_busy_seconds

# --profile: skip the first steps and the traced steps.
PROFILE_WARMUP_STEPS = 3
PROFILE_TIMED_STEPS = 15
PROFILE_TRACED_STEPS = 1  # one step of the debug config is a ~370 MB trace


def trained_tokens(labels):
    """Number of tokens the loss is computed on.

    Position t predicts token t + 1, so the targets are labels[:, 1:].
    """
    return (labels[:, 1:] != -100).sum().item()


def summed_loss(model, inputs, labels, chunk_tokens=0):
    """Sum of the cross-entropy over the trained tokens of a batch.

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
            return chunk_loss(model.lm_head, selected_hs, targets)
        # In chunks of tokens, each chunk checkpointed: the backward recomputes one
        # chunk's logits at a time instead of keeping all of them from the forward.
        loss = 0.0
        for start in range(0, len(targets), chunk_tokens):
            end = start + chunk_tokens
            loss = loss + checkpoint(
                chunk_loss,
                model.lm_head,
                selected_hs[start:end],
                targets[start:end],
                use_reentrant=False,
            )
        return loss


def chunk_loss(lm_head, hidden_states, targets):
    """Sum of the cross-entropy of a chunk of tokens."""
    logits = lm_head(hidden_states)  # N, Vocab
    return F.cross_entropy(logits, targets, reduction="sum")


def lr_at(step, cfg, total_steps):
    """Linear warmup from 0 to cfg["lr"] over cfg["warmup_steps"] steps, then cosine decay to 0."""
    if step < cfg["warmup_steps"]:
        return cfg["lr"] * (step + 1) / cfg["warmup_steps"]
    progress = (step - cfg["warmup_steps"]) / (total_steps - cfg["warmup_steps"])
    return cfg["lr"] * 0.5 * (1 + math.cos(math.pi * progress))


@torch.inference_mode()
@torch.compiler.set_stance("force_eager")
def validation_loss(model, dataset, bs, device, chunk_tokens=0):
    """Mean cross-entropy per trained token over the whole dataset, in order.

    Per token (not per sequence), the same normalization as the training loss.
    Runs eagerly even with compile_layers: the compiled graphs are for the
    training mode, and eval mode would compile its own for a few seconds of
    validation.
    """
    model.eval()
    loss_sum = 0.0
    n_tokens = 0
    for start in range(0, len(dataset), bs):
        batch = [dataset[i] for i in range(start, min(start + bs, len(dataset)))]
        inputs, labels = collate(batch, dataset.pad_token_id)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        labels = labels.to(device)
        loss_sum += summed_loss(model, inputs, labels, chunk_tokens).item()
        n_tokens += trained_tokens(labels)
    model.train()
    return loss_sum / n_tokens


def main(config_yaml: Path, profile: bool, seed: int | None = None):

    # load config file
    with open(config_yaml) as fo:
        cfg = yaml.safe_load(fo)
    if seed is not None:
        cfg["seed"] = seed

    print(cfg)

    torch.manual_seed(cfg["seed"])
    # peak_mem_gib is per run (several configs run in one process)
    torch.cuda.reset_peak_memory_stats()

    device = "cuda"
    assert torch.cuda.is_available(), "CUDA is not available in the machine."

    # load the model in FP32 when doing Full LM FT, BF16 for LoRA
    assert cfg["sft"] in ["full_lm", "lora"], "train regime must be full_lm or lora"
    load_dtype = torch.float32 if cfg["sft"] == "full_lm" else torch.bfloat16
    model = AutoModelForImageTextToText.from_pretrained(
        cfg["student"], dtype=load_dtype, device_map=device
    )
    processor = AutoProcessor.from_pretrained(cfg["student"])

    # output folder (one per run)
    project_dir = Path(__file__).resolve().parent.parent
    seed_suffix = f"_seed-{seed}" if seed is not None else ""
    run_name = f"{config_yaml.stem}{seed_suffix}_{time.strftime('%Y%m%d-%H%M%S')}"
    if profile:
        commit = git_commit(project_dir)
        out_dir = project_dir / "runs" / "profiling" / f"{run_name}_{commit}"
    else:
        out_dir = project_dir / "runs" / "sft" / run_name
    out_dir.mkdir(parents=True)
    if seed is None:
        shutil.copy(config_yaml, out_dir / "config.yaml")
    else:
        # the config as run, with the seed from --seeds (without the file's comments)
        (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    metrics_file = open(out_dir / "metrics.jsonl", "w")
    print(f"Writing to {out_dir}")

    # wandb, also with the config. Not while profiling.
    if cfg["wandb_project"] and not profile:
        wandb_run = wandb.init(
            project=cfg["wandb_project"], name=run_name, config=cfg, dir=out_dir
        )
    else:
        wandb_run = None

    def log(record):
        """Print a record, append it to metrics.jsonl and send it to wandb."""
        print(" | ".join(f"{k}: {v}" for k, v in record.items()), flush=True)
        metrics_file.write(json.dumps(record) + "\n")
        metrics_file.flush()
        if wandb_run is not None:
            values = {k: v for k, v in record.items() if k != "step"}
            wandb_run.log(values, step=record["step"])

    # load traces, create datasets and dataloaders
    # episodes: "single" (single-turn traces, the default) or "zoom" (multi-turn
    # episodes with the zoom tool, see boxbox/sft/zoom_data.py)
    if cfg.get("episodes", "single") == "zoom":
        train_traces = load_zoom_traces(
            data_dir=project_dir / cfg["train_traces"],
            teacher=cfg["teacher"],
            total_len_cap=cfg["train_total_tokens_cap"],
            kinds=cfg["zoom_kinds"],
            items_file=project_dir / cfg["train_items"] if cfg.get("train_items") else None,
        )
        # the same val episodes for every zoom run, whatever its train kinds
        val_traces = load_zoom_traces(
            data_dir=project_dir / cfg["val_traces"],
            teacher=cfg["teacher"],
            total_len_cap=cfg["val_total_tokens_cap"],
            kinds=("clean", "repaired"),
        )
        images = [image for trace in train_traces + val_traces for image in episode_images(trace)]
        Dataset = ZoomDataset
    else:
        train_traces = load_valid_single_pass_traces(
            data_dir=project_dir / cfg["train_traces"],
            teacher=cfg["teacher"],
            completion_len_cap=cfg["train_completion_tokens_cap"],
            total_len_cap=cfg["train_total_tokens_cap"],
            thinking=cfg.get("thinking", True),
        )
        # optional second source of train traces, e.g. labels (thinking off) for the
        # items the teacher has no trace for
        if cfg.get("extra_train_traces"):
            train_traces += load_valid_single_pass_traces(
                data_dir=project_dir / cfg["extra_train_traces"],
                teacher=cfg["extra_train_teacher"],
                completion_len_cap=cfg["train_completion_tokens_cap"],
                total_len_cap=cfg["train_total_tokens_cap"],
                thinking=cfg["extra_train_thinking"],
            )
        val_traces = load_valid_single_pass_traces(
            data_dir=project_dir / cfg["val_traces"],
            teacher=cfg["teacher"],
            completion_len_cap=cfg["val_completion_tokens_cap"],
            total_len_cap=cfg["val_total_tokens_cap"],
            thinking=cfg.get("thinking", True),
        )
        images = [(trace, None) for trace in train_traces + val_traces]  # full images only
        Dataset = SinglePassDataset

    # The ViT is frozen, so its outputs can be computed once and reused, one
    # cache per student model (shared by all runs).
    if cfg["cache_image_embeddings"]:
        image_cache_dir = project_dir / "runs" / "image_embeddings" / cfg["student"]
        start = time.time()
        build_image_cache(model, processor, images, image_cache_dir)
        print(f"Image cache ready in {time.time() - start:.0f} s")
    else:
        image_cache_dir = None

    train_ds = Dataset(train_traces, processor, image_cache_dir)
    # sort the items of each step by length: less padding in the micro-batches
    train_dl = SinglePassDataloader(
        train_ds,
        bs=cfg["train_bs"],
        collate_fn=collate,
        shuffle=True,
        seed=cfg["seed"],
        sort_group_size=cfg["train_bs"] * cfg["grad_accum_steps"],
    )
    # The train batches are made in a background thread (Prefetcher below). The
    # tokenizers aren't documented as thread-safe (some calls raise "Already
    # borrowed" when used from two threads), so validation gets its own processor.
    val_ds = Dataset(val_traces, AutoProcessor.from_pretrained(cfg["student"]), image_cache_dir)

    # Prepare model for training
    model.train()
    if cfg["sft"] == "lora":
        # only the LoRA updates of the LM decoder layers are trained
        model.requires_grad_(False)
        n_lora = add_lora(
            model.model.language_model.layers,
            cfg["lora_targets"],
            cfg["lora_rank"],
            cfg["lora_alpha"],
        )
        print(f"LoRA on {n_lora} linear layers")
    # every_n_layers also counts the ViT's blocks. The frozen ViT keeps no
    # activations for the backward, so checkpointing changes nothing.
    every_n_layers = cfg["activation_checkpointing_every_n_layers"]
    if every_n_layers > 0:
        model.activation_checkpointing_enable(every_n_layers=every_n_layers)
    model.config.use_cache = False  # disable KV cache during training

    if cfg["compile_layers"]:
        # Compile each LM decoder layer (fuses the elementwise ops). dynamic=True:
        # the sequence length changes every micro-batch, so the graphs are not
        # specialized to one length.
        # The kernels package sets and restores a context variable inside each
        # layer's forward. Under activation checkpointing, dynamo refuses side
        # effects that the backward's recompute would replay, unless told it can
        # skip them: setting and restoring leaves nothing to replay.
        torch._dynamo.config.skip_fwd_side_effects_in_bwd_under_checkpoint = True
        for layer in model.model.language_model.layers:
            layer.compile(dynamic=True)
    model.model.visual.requires_grad_(False)  # freeze the image backbone

    # optimize only the trainable parameters.
    # no weight decay on 1-D tensors (norm weights, biases, A_log, dt_bias)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {n_trainable / 1e6:.1f}M / {n_total / 1e6:.1f}M")
    optim = torch.optim.AdamW(
        [
            {
                "params": [p for p in trainable if p.ndim >= 2],
                "weight_decay": cfg["weight_decay"],
            },
            {"params": [p for p in trainable if p.ndim < 2], "weight_decay": 0.0},
        ],
        lr=cfg["lr"],
        fused=True,
    )

    # one optimizer step = grad_accum_steps micro-batches of train_bs sequences.
    # The run is counted in optimizer steps; an epoch boundary can fall inside a step.
    accum = cfg["grad_accum_steps"]
    total_steps = cfg["epochs"] * train_dl.steps_per_epoch // accum
    print(
        f"{len(train_traces)} train traces ({len(train_ds)} sequences), "
        f"{len(val_traces)} val traces ({len(val_ds)} sequences). "
        f"{cfg['train_bs'] * accum} sequences per step, {total_steps} steps "
        f"({cfg['epochs']} epochs)."
    )

    # make the next step's micro-batches while the GPU trains on the current ones
    train_batches = Prefetcher(train_dl, size=accum)

    if profile:
        total_steps = PROFILE_WARMUP_STEPS + PROFILE_TIMED_STEPS + PROFILE_TRACED_STEPS
        first_traced_step = PROFILE_WARMUP_STEPS + PROFILE_TIMED_STEPS
        print(f"Profiling: {total_steps} steps, no validation, no checkpoint.")
        profiler = torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        )
        timed_records = []
        traced_seconds = 0.0
    else:
        log(
            {
                "step": 0,
                "epoch": 0.0,
                "val_loss": round(
                    validation_loss(
                        model, val_ds, cfg["val_bs"], device, cfg["loss_chunk_tokens"]
                    ),
                    4,
                ),
            }
        )

    for step in range(total_steps):

        if profile and step == first_traced_step:
            profiler.start()

        start = time.time()
        lr = lr_at(step, cfg, total_steps)
        for group in optim.param_groups:
            group["lr"] = lr

        # Get all the micro-batches of the step first. The loss is the mean over
        # every trained token of the step, so we need the token count of the whole
        # step before the first backward. With the prefetcher, data_seconds is
        # only the time spent waiting for batches that aren't ready yet.
        micro_batches = [train_batches.get_batch() for _ in range(accum)]
        n_tokens = sum(trained_tokens(labels) for _, labels in micro_batches)
        # share of the positions that are padding (computed, then thrown away)
        n_positions = sum(
            inputs["attention_mask"].numel() for inputs, _ in micro_batches
        )
        n_padding = n_positions - sum(
            inputs["attention_mask"].sum().item() for inputs, _ in micro_batches
        )
        data_seconds = time.time() - start

        optim.zero_grad()  # restart grads
        loss_sum = 0.0
        for inputs, labels in micro_batches:
            inputs = {k: v.to(device) for k, v in inputs.items()}
            labels = labels.to(device)
            loss = (
                summed_loss(model, inputs, labels, cfg["loss_chunk_tokens"]) / n_tokens
            )
            loss.backward()  # gradients add up over the micro-batches
            loss_sum += loss.item()

        # clip_grad_norm_ returns the norm before clipping
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, cfg["grad_clip"])
        optim.step()

        # CUDA runs asynchronously: wait for the GPU so the step time includes
        # the optimizer step's GPU work.
        torch.cuda.synchronize()
        seconds = time.time() - start
        epoch = train_batches.epoch
        record = {
            "step": step + 1,
            "epoch": round(epoch, 3),
            "loss": round(loss_sum, 4),
            "lr": float(f"{lr:.3g}"),
            "grad_norm": round(grad_norm.item(), 3),
            "tokens": n_tokens,
            "padding": round(n_padding / n_positions, 3),
            "seconds": round(seconds, 2),
            "data_seconds": round(data_seconds, 2),
            "tokens_per_s": round(n_tokens / seconds),
            "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        }
        log(record)

        if profile:
            if PROFILE_WARMUP_STEPS <= step < first_traced_step:
                timed_records.append(record)
            elif step >= first_traced_step:
                traced_seconds += seconds
            continue  # no validation while profiling

        if (step + 1) % cfg["val_every"] == 0 or step + 1 == total_steps:
            val_loss = validation_loss(
                model, val_ds, cfg["val_bs"], device, cfg["loss_chunk_tokens"]
            )
            log(
                {
                    "step": step + 1,
                    "epoch": round(epoch, 3),
                    "val_loss": round(val_loss, 4),
                }
            )

        if (
            cfg["save_every"] > 0 and (step + 1) % cfg["save_every"] == 0
        ) or step + 1 == total_steps:
            checkpoint_dir = out_dir / "checkpoints" / f"step-{step + 1}"
            # The weights are saved in the training dtype (fp32 for full_lm).
            # LoRA: the updates merged into the bf16 base weights, a plain model.
            if cfg["sft"] == "lora":
                model.save_pretrained(
                    checkpoint_dir, state_dict=merged_state_dict(model)
                )
            else:
                model.save_pretrained(checkpoint_dir)
            processor.save_pretrained(checkpoint_dir)
            print(f"Saved a checkpoint to {checkpoint_dir}", flush=True)

    train_batches.close()

    if profile:
        profiler.stop()
        metrics_file.close()
        # a path ending in .gz is written gzipped
        profiler.export_chrome_trace(str(out_dir / "trace.json.gz"))
        for sort_by, name in [
            ("self_cuda_time_total", "ops_by_gpu_time.txt"),
            ("self_cpu_time_total", "ops_by_cpu_time.txt"),
        ]:
            table = profiler.key_averages().table(sort_by=sort_by, row_limit=50)
            (out_dir / name).write_text(table)

        seconds = sum(r["seconds"] for r in timed_records)
        summary = {
            "commit": commit,
            "config": config_yaml.name,
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "timed_steps": [timed_records[0]["step"], timed_records[-1]["step"]],
            "seconds_per_step": round(seconds / len(timed_records), 3),
            "data_seconds_per_step": round(
                sum(r["data_seconds"] for r in timed_records) / len(timed_records), 3
            ),
            "tokens_per_s": round(sum(r["tokens"] for r in timed_records) / seconds),
            "padding": round(
                sum(r["padding"] for r in timed_records) / len(timed_records), 3
            ),
            "peak_mem_gib": timed_records[-1]["peak_mem_gib"],
            # share of the traced steps' time in which the GPU was working
            # (the profiler adds some CPU overhead, so this is a lower bound)
            "traced_gpu_busy_fraction": round(
                gpu_busy_seconds(profiler) / traced_seconds, 3
            ),
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
        return

    metrics_file.close()
    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        nargs="+",
        metavar="YAML_FILE",
        help="one or more configs, run one after the other",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="measure the speed over a few steps instead of training (see the docstring)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="run every config once per seed, overriding the config's seed (run names get _seed-N)",
    )
    args = parser.parse_args()

    failed = []
    for config_yaml in args.config:
        for seed in args.seeds or [None]:
            try:
                main(config_yaml=config_yaml, profile=args.profile, seed=seed)
            except Exception:
                # a failed run (e.g. out of memory) doesn't stop the next ones
                traceback.print_exc()
                failed.append(f"{config_yaml} (seed {seed})" if seed is not None else str(config_yaml))
                if wandb.run is not None:
                    wandb.finish(exit_code=1)
            # Before the next run: drop the compiled graphs, then free the
            # GPU memory.
            torch._dynamo.reset()
            gc.collect()
            torch.cuda.empty_cache()

    if failed:
        sys.exit(f"Failed runs: {', '.join(failed)}")
