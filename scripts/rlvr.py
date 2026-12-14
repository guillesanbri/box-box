"""RLVR: GRPO-style, fully on-policy, on an SFT model.

harness: "zoom" (default), multi-turn episodes with the zoom tool (boxbox/agent.py), or
"single_turn", one answer without tools (boxbox/single_turn.py), to see what RL does without
the zoom. The init checkpoint must be trained for the same harness.

finetune: "lora" (a fresh LoRA on the LM decoder layers, bf16 base weights) or "full_lm"
(every LM weight, in fp32; the ViT stays frozen), as in scripts/sft_single_turn.py.

Each step:
  1. rollouts: items_per_step train items x samples_per_item episodes, sampled by a vLLM
     server (started by this script) with the current policy, keeping the token ids vLLM
     saw and sampled and their logprobs.
     Sampled with rollout_sampling: plain sampling (temperature 1, no top-k / top-p), so
     the tokens come from the distribution the loss trains (validation keeps the eval
     sampling, to compare with the evals)
  2. reward per episode (0 if the episode failed), minus zoom_cost per zoom:
     reward "iou": the IoU of the final box; "acc": 1 if that IoU >= 0.5 (the eval metric);
     "recall": the share of the label box it covers, which a box over the whole image
     maximizes (to provoke reward hacking on purpose)
  3. advantage: reward - the mean reward of the item's samples (optionally divided by
     their std). Items whose samples all have the same reward give no signal: dropped.
  4. one optimizer step: loss = sum over every sampled token of
     advantage x cross-entropy, divided by the number of sampled tokens of the step.
     The policy that sampled is the one being trained (one step per batch), so there is
     no importance ratio and no clipping.
  5. the policy is saved in bf16 (LoRA: merged into the base weights) and the vLLM server
     reloads it in place

Logged per step, among others: sampled_nll (mean -log p of the sampled tokens, by the
trainer: an estimate of the policy's entropy) and logprob_gap (mean |log p trainer -
log p vLLM| of the sampled tokens: how far the served policy is from the trained one).

Usage (vllm in its own environment, see cloud/README.md):
  uv run scripts/rlvr.py --config configs/rl/smoke.yaml
  uv run scripts/rlvr.py --config configs/rl/zoom_lora_0.8b.yaml --steps 10   # a timing run
  uv run scripts/rlvr.py --config configs/rl/zoom_lora_0.8b.yaml --start-step 50 \
      --init-checkpoint runs/rl/<run>/checkpoints/step-50   # continue a run
  CUDA_VISIBLE_DEVICES=1 uv run scripts/rlvr.py --config ... --port 8001   # one run per GPU

Writes to runs/rl/<config name>_<date-time>/:
  config.yaml, metrics.jsonl (one line per step, one per validation)
  rollouts/step-N.jsonl   every episode of the step, with its reward and advantage
  eval/step-N_val_300[_zoom]_thinking-on.jsonl   validation episodes
  eval/plots/step-N/<id>.png   the episodes of val_plots fixed val items, as plot_trajectory.py draws them
  policy/                 the current policy (bf16, LoRA merged), served by vLLM
  checkpoints/step-N/     copies of policy/ every save_every steps and at the end
  vllm.log
"""

import argparse
import json
import os
import random
import shutil
import signal
import statistics
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import wandb
import yaml
from openai import OpenAI
from transformers import AutoModelForImageTextToText, AutoProcessor

from boxbox import agent, single_turn
from boxbox.boxes import recall
from boxbox.data import load_items
from boxbox.plotting import plot_trajectory
from boxbox.rl.data import episode_sequences, sampled_mask, sequence_features
from boxbox.sft.lora import add_lora, merged_state_dict
from boxbox.sft.loss import token_losses

# ---------- the vLLM server ----------
def start_server(policy_dir, cfg, log_file, port):
    """Serve the policy; the dev mode enables the endpoints for the weight reload."""
    env = dict(os.environ, PORT=str(port), VLLM_SERVER_DEV_MODE="1",
               GPU_MEMORY_UTILIZATION=str(cfg["vllm_gpu_memory_utilization"]))
    if cfg.get("vllm_bin"):
        env["PATH"] = f"{Path(cfg['vllm_bin']).resolve()}:{env['PATH']}"
    server = subprocess.Popen(
        ["bash", "scripts/serve_vllm.sh", str(policy_dir), "--dtype", "bfloat16"],
        env=env, stdout=open(log_file, "w"), stderr=subprocess.STDOUT, start_new_session=True,
    )
    start = time.time()
    while time.time() - start < 1800:
        if server.poll() is not None:
            raise RuntimeError(f"the vLLM server exited with code {server.returncode} (see {log_file})")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5)
            return server
        except OSError:
            time.sleep(5)
    raise TimeoutError("the vLLM server didn't answer within 30 min")


def stop_server(server):
    """Stop the server and the processes it started (it runs in its own process group)."""
    os.killpg(server.pid, signal.SIGTERM)
    try:
        server.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(server.pid, signal.SIGKILL)
        server.wait()


def post(port, path, body):
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=600) as response:
        return response.read()


def reload_policy(port, policy_dir):
    """The server reloads the weights from policy_dir in place, then drops its caches
    (computed with the old weights). The worker's reload clears only the worker's side of
    the image caches; the engine still lists images as cached ("Encoder cache miss" on the
    next request with a seen image), so both image caches are reset through the engine."""
    post(port, "/collective_rpc", {"method": "reload_weights", "kwargs": {"weights_path": str(policy_dir)}})
    post(port, "/reset_encoder_cache", {})
    post(port, "/reset_mm_cache", {})
    post(port, "/reset_prefix_cache", {})


# ---------- rollouts and rewards ----------
def run_episodes(client, policy, jobs, cfg, **kwargs):
    """Run (item, seed) jobs in parallel in the config's harness. Returns the records in job order."""
    def run(job):
        item, seed = job
        if cfg["harness"] == "single_turn":
            return single_turn.as_episode(single_turn.run_item(client, policy, item, True, seed,
                                                               sampling_model=cfg["student"], **kwargs))
        return agent.run_item(client, policy, item, True, seed, sampling_model=cfg["student"], **kwargs)

    with ThreadPoolExecutor(cfg["rollout_concurrency"]) as pool:
        return list(pool.map(run, jobs))


def reward(record, cfg):
    """IoU of the final box ("iou"), 1 if it is >= 0.5 ("acc"), or the share of the label
    box it covers ("recall"); 0 if the episode failed. Minus zoom_cost per zoom."""
    iou = record["iou"] or 0.0
    if cfg["reward"] == "iou":
        score = iou
    elif cfg["reward"] == "acc":
        score = float(iou >= 0.5)
    elif cfg["reward"] == "recall":
        score = recall(record["pred_box"], record["label_box"]) if record["pred_box"] else 0.0
    else:
        raise ValueError(f"unknown reward: {cfg['reward']}")
    return score - cfg["zoom_cost"] * record["n_zooms"]


def add_advantages(records, cfg):
    """Sets record["reward"] and record["advantage"] (None for an item whose samples all
    have the same reward). Records are grouped by item id."""
    groups = {}
    for record in records:
        record["reward"] = reward(record, cfg)
        groups.setdefault(record["id"], []).append(record)
    for group in groups.values():
        rewards = [r["reward"] for r in group]
        mean, std = statistics.mean(rewards), statistics.pstdev(rewards)
        for record in group:
            if std == 0:
                record["advantage"] = None
            elif cfg["advantage_std_normalization"]:
                record["advantage"] = (record["reward"] - mean) / std
            else:
                record["advantage"] = record["reward"] - mean


def write_records(path, records):
    """Records without the token ids and logprobs (large, and only needed for training)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for record in records:
            turns = [{k: v for k, v in t.items() if k not in ("prompt_token_ids", "token_ids", "logprobs")}
                     for t in record["turns"]]
            f.write(json.dumps(dict(record, turns=turns)) + "\n")


def accuracy(records):
    return sum((r["iou"] or 0) >= 0.5 for r in records) / len(records)


def main(config_yaml: Path, steps: int | None = None, start_step: int = 0, init_checkpoint: str | None = None,
         port: int = 8000):
    with open(config_yaml) as fo:
        cfg = yaml.safe_load(fo)
    if steps is not None:
        cfg["steps"] = steps  # e.g. a short timing run of the real config
    if init_checkpoint is not None:
        cfg["init_checkpoint"] = init_checkpoint  # e.g. a checkpoint of an earlier RL run, to continue it
    cfg["start_step"] = start_step
    cfg.setdefault("harness", "zoom")
    assert cfg["harness"] in ["zoom", "single_turn"], "harness must be zoom or single_turn"
    print(cfg)
    torch.manual_seed(cfg["seed"])
    device = "cuda"
    project_dir = Path(__file__).resolve().parent.parent
    os.chdir(project_dir)  # serve_vllm.sh and the splits are relative to it

    run_name = f"{config_yaml.stem}_{time.strftime('%Y%m%d-%H%M%S')}"
    out_dir = project_dir / "runs" / "rl" / run_name
    out_dir.mkdir(parents=True)
    # the config as run (with --steps), without the file's comments
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    metrics_file = open(out_dir / "metrics.jsonl", "w")
    print(f"Writing to {out_dir}")
    wandb_run = wandb.init(project=cfg["wandb_project"], name=run_name, config=cfg, dir=out_dir) \
        if cfg["wandb_project"] else None

    def log(record):
        """Print a record, append it to metrics.jsonl and send it to wandb."""
        print(" | ".join(f"{k}: {v}" for k, v in record.items()), flush=True)
        metrics_file.write(json.dumps(record) + "\n")
        metrics_file.flush()
        if wandb_run is not None:
            wandb_run.log({k: v for k, v in record.items() if k != "step"}, step=record["step"])

    # The policy starts as the SFT model; vLLM serves it from policy/ and reloads it
    # from there after every step. vLLM starts first: it sizes its memory from what's free.
    policy_dir = out_dir / "policy"
    shutil.copytree(project_dir / cfg["init_checkpoint"], policy_dir)
    server = start_server(policy_dir, cfg, out_dir / "vllm.log", port)
    # retries: a request can fail on a dropped connection (128 at once); a retry has the same seed
    client = OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="unused", timeout=3600, max_retries=3)
    policy = str(policy_dir)  # the served model's name

    try:
        # as in scripts/sft_single_turn.py: fp32 weights for full_lm (bf16 can't hold
        # updates this small), bf16 base weights for LoRA
        assert cfg["finetune"] in ["full_lm", "lora"], "finetune must be full_lm or lora"
        load_dtype = torch.float32 if cfg["finetune"] == "full_lm" else torch.bfloat16
        model = AutoModelForImageTextToText.from_pretrained(policy_dir, dtype=load_dtype, device_map=device)
        processor = AutoProcessor.from_pretrained(cfg["student"])
        model.train()
        if cfg["finetune"] == "lora":
            model.requires_grad_(False)
            n_lora = add_lora(model.model.language_model.layers, cfg["lora_targets"], cfg["lora_rank"],
                              cfg["lora_alpha"])
            print(f"LoRA on {n_lora} linear layers")
        model.model.visual.requires_grad_(False)  # the ViT stays frozen
        if cfg["activation_checkpointing_every_n_layers"] > 0:
            model.activation_checkpointing_enable(every_n_layers=cfg["activation_checkpointing_every_n_layers"])
        model.config.use_cache = False
        if cfg["compile_layers"]:
            # as in scripts/sft_single_turn.py
            torch._dynamo.config.skip_fwd_side_effects_in_bwd_under_checkpoint = True
            for layer in model.model.language_model.layers:
                layer.compile(dynamic=True)
        trainable = [p for p in model.parameters() if p.requires_grad]
        print(f"Trainable params: {sum(p.numel() for p in trainable) / 1e6:.1f}M")
        optim = torch.optim.AdamW(trainable, lr=cfg["lr"], weight_decay=cfg["weight_decay"], fused=True)

        # train items in a shuffled order, cycled; val items in file order
        train_items = load_items(cfg["train_items"])
        random.Random(cfg["seed"]).shuffle(train_items)
        val_items = load_items(cfg["val_items"])[: cfg.get("val_limit")]
        # the same val items are plotted at every validation, to follow them over the steps
        plot_ids = {item["id"] for item in random.Random(cfg["seed"]).sample(val_items, cfg["val_plots"])}

        def validate(step):
            """The current policy on the val items, as the evals run (default turn limit, seed 0)."""
            start = time.time()
            records = run_episodes(client, policy, [(item, 0) for item in val_items], cfg)
            harness = "_zoom" if cfg["harness"] == "zoom" else ""  # as eval_checkpoints.py
            write_records(out_dir / "eval" / f"step-{step}_val_300{harness}_thinking-on.jsonl", records)
            plot_dir = out_dir / "eval" / "plots" / f"step-{step}"
            plot_dir.mkdir(parents=True)
            for record in records:
                if record["id"] in plot_ids:
                    plot_trajectory(dict(record, model=f"RL step {step}"), plot_dir / f"{record['id']}.png")
            log({"step": step, "val_acc": round(accuracy(records), 4),
                 "val_reward": round(statistics.mean(reward(r, cfg) for r in records), 4),
                 "val_seconds": round(time.time() - start, 1)})

        if cfg["val_every"] > 0:
            validate(start_step)

        # Continuing a run (start_step > 0, init_checkpoint = its merged checkpoint): the
        # items, seeds and step numbers go on from start_step; the LoRA and the optimizer
        # start fresh on the merged weights (with a new warmup).
        for step in range(start_step, cfg["steps"]):
            start = time.time()
            # 1-3. rollouts, rewards, advantages
            first = step * cfg["items_per_step"]
            items = [train_items[i % len(train_items)] for i in range(first, first + cfg["items_per_step"])]
            jobs = [(item, cfg["seed"] * 1_000_000 + step * 1_000 + k)
                    for item in items for k in range(cfg["samples_per_item"])]
            records = run_episodes(client, policy, jobs, cfg, max_tokens_per_turn=cfg["max_tokens_per_turn"],
                                   return_token_ids=True, sampling=cfg["rollout_sampling"])
            add_advantages(records, cfg)
            write_records(out_dir / "rollouts" / f"step-{step + 1}.jsonl", records)
            rollout_seconds = time.time() - start

            # 4. one optimizer step over every sampled token of the items with a signal
            start = time.time()
            sequences = [(record, ids, spans, logprobs) for record in records if record["advantage"] is not None
                         for ids, spans, logprobs in episode_sequences(record)]
            n_tokens = sum(end - begin for _, _, spans, _ in sequences for begin, end in spans)
            warmup = min(1.0, (step - start_step + 1) / cfg["warmup_steps"]) if cfg["warmup_steps"] else 1.0
            lr = cfg["lr"] * warmup
            for group in optim.param_groups:
                group["lr"] = lr
            optim.zero_grad()
            loss_sum = 0.0
            nll_sum = 0.0  # -log p of the sampled tokens (trainer): their mean estimates the entropy
            logprob_gap_sum = 0.0  # |log p trainer - log p vLLM| of the sampled tokens
            for record, ids, spans, vllm_logprobs in sequences:
                features = sequence_features(record, ids, processor)
                inputs = {k: v.unsqueeze(0) if k in ("input_ids", "attention_mask", "mm_token_type_ids") else v
                          for k, v in features.items()}
                inputs = {k: v.to(device) for k, v in inputs.items()}
                labels = torch.where(sampled_mask(len(ids), spans), torch.tensor(ids), -100).unsqueeze(0).to(device)
                nll = token_losses(model, inputs, labels, cfg["loss_chunk_tokens"])
                loss = record["advantage"] * nll.sum() / n_tokens
                loss.backward()  # gradients add up over the sequences
                loss_sum += loss.item()
                nll_sum += nll.sum().item()
                vllm_nll = -torch.tensor(vllm_logprobs, device=device)
                logprob_gap_sum += (nll.detach() - vllm_nll).abs().sum().item()
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, cfg["grad_clip"]).item() if sequences else 0.0
            if sequences:
                optim.step()
            torch.cuda.synchronize()
            train_seconds = time.time() - start

            # 5. the new policy to vLLM
            start = time.time()
            if sequences:
                if cfg["finetune"] == "lora":
                    state_dict = merged_state_dict(model)  # bf16, as the base weights
                else:
                    state_dict = {name: weight.to(torch.bfloat16) for name, weight in model.state_dict().items()}
                model.save_pretrained(policy_dir, state_dict=state_dict)
                # vLLM's reload needs ~1.5 GB free on the GPU: hand back the trainer's
                # cached blocks (full_lm leaves too little otherwise)
                del state_dict
                torch.cuda.empty_cache()
                reload_policy(port, policy_dir)
            sync_seconds = time.time() - start

            failures = [r["failure"] for r in records if r["failure"]]
            log({
                "step": step + 1,
                "reward": round(statistics.mean(r["reward"] for r in records), 4),
                "iou": round(statistics.mean(r["iou"] or 0 for r in records), 4),
                "acc": round(accuracy(records), 4),
                "zooms": round(statistics.mean(r["n_zooms"] for r in records), 3),
                "failed": round(len(failures) / len(records), 3),
                "truncated": round(failures.count("truncated") / len(records), 3),
                "completion_tokens": round(statistics.mean(r["completion_tokens"] for r in records)),
                "items_with_signal": len({r["id"] for r in records if r["advantage"] is not None}),
                "sequences": len(sequences),
                "tokens": n_tokens,
                "sampled_nll": round(nll_sum / n_tokens, 4) if n_tokens else None,
                "logprob_gap": round(logprob_gap_sum / n_tokens, 4) if n_tokens else None,
                "loss": round(loss_sum, 5),
                "grad_norm": round(grad_norm, 4),
                "lr": float(f"{lr:.3g}"),
                "rollout_seconds": round(rollout_seconds, 1),
                "train_seconds": round(train_seconds, 1),
                "sync_seconds": round(sync_seconds, 1),
                "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            })

            if cfg["val_every"] > 0 and ((step + 1) % cfg["val_every"] == 0 or step + 1 == cfg["steps"]):
                validate(step + 1)
            if (cfg["save_every"] > 0 and (step + 1) % cfg["save_every"] == 0) or step + 1 == cfg["steps"]:
                shutil.copytree(policy_dir, out_dir / "checkpoints" / f"step-{step + 1}")
    finally:
        stop_server(server)
        metrics_file.close()
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--steps", type=int, help="override the config's steps (e.g. a short timing run)")
    parser.add_argument("--start-step", type=int, default=0,
                        help="continue a run from this step (with --init-checkpoint = its checkpoint of that step)")
    parser.add_argument("--init-checkpoint", help="override the config's init_checkpoint")
    parser.add_argument("--port", type=int, default=8000,
                        help="port of this run's vLLM server (several runs on one machine: one port each)")
    args = parser.parse_args()
    main(args.config, args.steps, args.start_step, args.init_checkpoint, args.port)
