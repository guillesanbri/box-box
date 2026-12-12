#!/usr/bin/env bash
# From this machine, in the project folder: copy the SFT and RL runs back into runs/
# (configs, metrics, rollouts, eval results, wandb files, logs). Checkpoints only with
# --checkpoints (2-9 GB each). Run it again to get what's new, also while runs are going.
#
# Usage: cloud/pull.sh [--checkpoints] [host]   (host: instead of cloud/.env's CLOUD_HOST)
set -euo pipefail
source cloud/.env

# policy/: the weights an RL run is serving, the same as its last checkpoint at the end
exclude=(--exclude "policy/" --exclude "checkpoints/")
if [ "${1:-}" = "--checkpoints" ]; then
    exclude=(--exclude "policy/")
    shift
fi
CLOUD_HOST="${1:-$CLOUD_HOST}"

# --ignore-missing-args: a machine may have only SFT or only RL runs
remote="$CLOUD_HOST:$CLOUD_DIR/runs"
rsync -a --info=progress2 --ignore-missing-args "${exclude[@]}" \
    "$remote/sft" "$remote/cloud.log" "$remote/rl" "$remote/rl_logs" runs/
