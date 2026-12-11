"""RLVR in the zoom harness: GRPO-style, fully on-policy, a fresh LoRA on an SFT model.

Each step:
  1. rollouts: items_per_step train items x samples_per_item episodes, sampled by a vLLM
     server (started by this script) with the current policy, in the zoom harness
     (boxbox/agent.py), keeping the token ids vLLM saw and sampled
  2. reward per episode: IoU of the final box (0 if the episode failed) - zoom_cost per zoom
  3. advantage: reward - the mean reward of the item's samples (optionally divided by
     their std). Items whose samples all have the same reward give no signal: dropped.
  4. one optimizer step on the LoRA: loss = sum over every sampled token of
     advantage x cross-entropy, divided by the number of sampled tokens of the step.
     The policy that sampled is the one being trained (one step per batch), so there is
     no importance ratio and no clipping.
  5. the merged policy is saved and the vLLM server reloads it in place

Usage (vllm in its own environment, see cloud/README.md):
  uv run scripts/rlvr.py --config configs/rl/smoke.yaml
  uv run scripts/rlvr.py --config configs/rl/zoom_lora_0.8b.yaml --steps 10   # a timing run

Writes to runs/rl/<config name>_<date-time>/:
  config.yaml, metrics.jsonl (one line per step, one per validation)
  rollouts/step-N.jsonl   every episode of the step, with its reward and advantage
  eval/step-N_val_300_zoom_thinking-on.jsonl   validation episodes
  eval/plots/step-N/<id>.png   the episodes of val_plots fixed val items, as plot_trajectory.py draws them
  policy/                 the current policy (merged), served by vLLM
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

from boxbox import agent
from boxbox.data import load_items
from boxbox.plotting import plot_trajectory
from boxbox.rl.data import episode_sequences, sampled_mask, sequence_features
from boxbox.sft.lora import add_lora, merged_state_dict
from boxbox.sft.loss import summed_loss

PORT = 8000


# ---------- the vLLM server ----------
def start_server(policy_dir, cfg, log_file):
    """Serve the policy; the dev mode enables the endpoints for the weight reload."""
    env = dict(os.environ, PORT=str(PORT), VLLM_SERVER_DEV_MODE="1",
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
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/v1/models", timeout=5)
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


def post(path, body):
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(request, timeout=600) as response:
        return response.read()


def reload_policy(policy_dir):
    """The server reloads the weights from policy_dir in place, then drops its caches
    (computed with the old weights). The worker's reload clears only the worker's side of
    the image caches; the engine still lists images as cached ("Encoder cache miss" on the
    next request with a seen image), so both image caches are reset through the engine."""
    post("/collective_rpc", {"method": "reload_weights", "kwargs": {"weights_path": str(policy_dir)}})
    post("/reset_encoder_cache", {})
    post("/reset_mm_cache", {})
    post("/reset_prefix_cache", {})


# ---------- rollouts and rewards ----------
def run_episodes(client, policy, jobs, cfg, **kwargs):
    """Run (item, seed) jobs in parallel in the zoom harness. Returns the records in job order."""
    def run(job):
        item, seed = job
        return agent.run_item(client, policy, item, True, seed, sampling_model=cfg["student"], **kwargs)

    with ThreadPoolExecutor(cfg["rollout_concurrency"]) as pool:
        return list(pool.map(run, jobs))


def reward(record, cfg):
    """IoU of the final box (0 if the episode failed) - zoom_cost per zoom."""
    return (record["iou"] or 0.0) - cfg["zoom_cost"] * record["n_zooms"]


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
    """Records without the token ids (large, and only needed for training)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for record in records:
            turns = [{k: v for k, v in t.items() if k not in ("prompt_token_ids", "token_ids")}
                     for t in record["turns"]]
            f.write(json.dumps(dict(record, turns=turns)) + "\n")


def accuracy(records):
    return sum((r["iou"] or 0) >= 0.5 for r in records) / len(records)


def main(config_yaml: Path, steps: int | None = None):
    with open(config_yaml) as fo:
        cfg = yaml.safe_load(fo)
    if steps is not None:
        cfg["steps"] = steps  # e.g. a short timing run of the real config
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
    server = start_server(policy_dir, cfg, out_dir / "vllm.log")
    client = OpenAI(base_url=f"http://127.0.0.1:{PORT}/v1", api_key="unused", timeout=3600, max_retries=0)
    policy = str(policy_dir)  # the served model's name

    try:
        model = AutoModelForImageTextToText.from_pretrained(policy_dir, dtype=torch.bfloat16, device_map=device)
        processor = AutoProcessor.from_pretrained(cfg["student"])
        model.train()
        model.requires_grad_(False)
        n_lora = add_lora(model.model.language_model.layers, cfg["lora_targets"], cfg["lora_rank"], cfg["lora_alpha"])
        print(f"LoRA on {n_lora} linear layers")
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
            write_records(out_dir / "eval" / f"step-{step}_val_300_zoom_thinking-on.jsonl", records)
            plot_dir = out_dir / "eval" / "plots" / f"step-{step}"
            plot_dir.mkdir(parents=True)
            for record in records:
                if record["id"] in plot_ids:
                    plot_trajectory(dict(record, model=f"RL step {step}"), plot_dir / f"{record['id']}.png")
            log({"step": step, "val_acc": round(accuracy(records), 4),
                 "val_reward": round(statistics.mean(reward(r, cfg) for r in records), 4),
                 "val_seconds": round(time.time() - start, 1)})

        if cfg["val_every"] > 0:
            validate(0)

        for step in range(cfg["steps"]):
            start = time.time()
            # 1-3. rollouts, rewards, advantages
            first = step * cfg["items_per_step"]
            items = [train_items[i % len(train_items)] for i in range(first, first + cfg["items_per_step"])]
            jobs = [(item, cfg["seed"] * 1_000_000 + step * 1_000 + k)
                    for item in items for k in range(cfg["samples_per_item"])]
            records = run_episodes(client, policy, jobs, cfg, max_tokens_per_turn=cfg["max_tokens_per_turn"],
                                   return_token_ids=True)
            add_advantages(records, cfg)
            write_records(out_dir / "rollouts" / f"step-{step + 1}.jsonl", records)
            rollout_seconds = time.time() - start

            # 4. one optimizer step over every sampled token of the items with a signal
            start = time.time()
            sequences = [(record, ids, spans) for record in records if record["advantage"] is not None
                         for ids, spans in episode_sequences(record)]
            n_tokens = sum(end - begin for _, _, spans in sequences for begin, end in spans)
            lr = cfg["lr"] * min(1.0, (step + 1) / cfg["warmup_steps"]) if cfg["warmup_steps"] else cfg["lr"]
            for group in optim.param_groups:
                group["lr"] = lr
            optim.zero_grad()
            loss_sum = 0.0
            for record, ids, spans in sequences:
                features = sequence_features(record, ids, processor)
                inputs = {k: v.unsqueeze(0) if k in ("input_ids", "attention_mask", "mm_token_type_ids") else v
                          for k, v in features.items()}
                inputs = {k: v.to(device) for k, v in inputs.items()}
                labels = torch.where(sampled_mask(len(ids), spans), torch.tensor(ids), -100).unsqueeze(0).to(device)
                loss = record["advantage"] * summed_loss(model, inputs, labels, cfg["loss_chunk_tokens"]) / n_tokens
                loss.backward()  # gradients add up over the sequences
                loss_sum += loss.item()
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, cfg["grad_clip"]).item() if sequences else 0.0
            if sequences:
                optim.step()
            torch.cuda.synchronize()
            train_seconds = time.time() - start

            # 5. the new policy to vLLM
            start = time.time()
            if sequences:
                model.save_pretrained(policy_dir, state_dict=merged_state_dict(model))
                reload_policy(policy_dir)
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
    args = parser.parse_args()
    main(args.config, args.steps)
