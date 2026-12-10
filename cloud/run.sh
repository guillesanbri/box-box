#!/usr/bin/env bash
# On the GPU machine, in the project folder: train the given configs one after the
# other, then score every checkpoint in runs/sft/ on val_300 (already scored ones
# are skipped). Runs in the background and keeps running after the SSH session
# ends.
#
# Usage: cloud/run.sh configs/cloud/a.yaml configs/cloud/b.yaml
# Follow: tail -f runs/cloud.log
set -euo pipefail
source cloud/.env
export WANDB_API_KEY HF_TOKEN
export PATH="$HOME/.local/bin:$PATH"

# ";" and not "&&": score the checkpoints even if a config failed
nohup bash -c "uv run scripts/sft_single_turn.py --config $*; \
    uv run scripts/eval_checkpoints.py runs/sft/* --vllm-bin .venv-vllm/bin" \
    > runs/cloud.log 2>&1 &
echo "Started. Follow with: tail -f runs/cloud.log"
