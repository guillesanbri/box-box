#!/usr/bin/env bash
# On the GPU machine, in the project folder, once: uv, the project's environment,
# vLLM in an environment of its own (it pins its own torch), and the student models.
set -euo pipefail
source cloud/.env
export HF_TOKEN

if ! command -v uv > /dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

uv sync
uv venv --python 3.12 .venv-vllm
uv pip install --python .venv-vllm/bin/python vllm==0.35.0  # the version scripts/rlvr.py's weight reload was tested on

uv run hf download Qwen/Qwen3.5-0.8B
uv run hf download Qwen/Qwen3.5-2B

nvidia-smi
df -h .
