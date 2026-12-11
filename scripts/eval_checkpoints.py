"""Score the checkpoints of SFT runs on a split, with a vLLM server on this machine.

For each runs/sft/<run>/checkpoints/step-N/ without a complete result: start
scripts/serve_vllm.sh on it, wait until the server answers, run scripts/run_eval.py
(single turn, or the zoom harness for runs trained on zoom episodes; thinking on or off as
in the run's config; the sampling settings of the run's student) and stop the server. One checkpoint at a time; run it when the GPU is free (after training).

Results: runs/sft/<run>/eval/step-N_<split name>[_zoom]_thinking-<on|off>.jsonl (score them with
scripts/score.py). Run it again to resume: complete results are skipped, and run_eval
reruns the items that had a request error.

Usage (vllm in its own environment, see cloud/README.md):
  uv run scripts/eval_checkpoints.py runs/sft/RUN_A runs/sft/RUN_B --vllm-bin .venv-vllm/bin
"""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import yaml

from boxbox.data import load_items


def complete(result_file, n_items):
    """True if the result file has every item and no request errors."""
    if not result_file.exists():
        return False
    records = [json.loads(line) for line in result_file.open()]
    return len(records) == n_items and not any(r["failure"] == "request_error" for r in records)


def wait_for_server(port, server, timeout=1800):
    """Wait until the server lists its models. Raises if it exits or takes too long."""
    start = time.time()
    while time.time() - start < timeout:
        if server.poll() is not None:
            raise RuntimeError(f"the vLLM server exited with code {server.returncode}")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5)
            return
        except OSError:
            time.sleep(5)
    raise TimeoutError(f"the vLLM server didn't answer within {timeout} s")


def stop_server(server):
    """Stop the server and the processes it started (it runs in its own process group)."""
    os.killpg(server.pid, signal.SIGTERM)
    try:
        server.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(server.pid, signal.SIGKILL)
        server.wait()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path, help="run folders, e.g. runs/sft/RUN")
    parser.add_argument("--split", type=Path, default=Path("splits/aerialvg/val_300.jsonl"))
    parser.add_argument("--vllm-bin", type=Path, help="folder with the vllm command, if it's not on PATH")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--concurrency", type=int, default=64)
    args = parser.parse_args()

    n_items = len(load_items(args.split))
    env = dict(os.environ, PORT=str(args.port))
    if args.vllm_bin:
        env["PATH"] = f"{args.vllm_bin.resolve()}:{env['PATH']}"

    for run in args.runs:
        cfg = yaml.safe_load((run / "config.yaml").open())
        student = cfg["student"]
        # scored in the mode it was trained in (traces without reasoning: thinking off)
        thinking = "on" if cfg.get("thinking", True) else "off"
        # and in the harness it was trained on: zoom episodes → the zoom harness
        tools = "zoom" if cfg.get("episodes", "single") == "zoom" else "none"
        harness = "_zoom" if tools == "zoom" else ""
        checkpoints = sorted((run / "checkpoints").glob("step-*"), key=lambda p: int(p.name.split("-")[1]))
        for checkpoint in checkpoints:
            result = run / "eval" / f"{checkpoint.name}_{args.split.stem}{harness}_thinking-{thinking}.jsonl"
            if complete(result, n_items):
                print(f"{checkpoint}: already scored")
                continue

            log_file = run / "eval" / f"{checkpoint.name}_vllm.log"
            log_file.parent.mkdir(parents=True, exist_ok=True)
            print(f"{checkpoint}: starting vLLM (log in {log_file})", flush=True)
            # bfloat16: full-FT checkpoints are saved in fp32, served like the base model
            server = subprocess.Popen(
                ["bash", "scripts/serve_vllm.sh", str(checkpoint), "--dtype", "bfloat16"],
                env=env, stdout=log_file.open("w"), stderr=subprocess.STDOUT, start_new_session=True,
            )
            try:
                wait_for_server(args.port, server)
                subprocess.run(
                    # sys.executable: this environment's python (--vllm-bin puts another one on PATH)
                    [sys.executable, "scripts/run_eval.py", "--model", str(checkpoint), "--sampling-model", student,
                     "--thinking", thinking, "--tools", tools, "--split", str(args.split),
                     "--base-url", f"http://127.0.0.1:{args.port}/v1", "--concurrency", str(args.concurrency),
                     "--out", str(result)],
                    check=True,
                )
            finally:
                stop_server(server)

            records = [json.loads(line) for line in result.open()]
            accuracy = sum(r["iou"] >= 0.5 for r in records) / len(records)
            print(f"{checkpoint}: Acc@0.5 {accuracy:.3f} over {len(records)} items", flush=True)


if __name__ == "__main__":
    main()
