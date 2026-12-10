#!/usr/bin/env bash
# From this machine, in the project folder: copy the runs back into runs/sft/
# (configs, metrics, eval results, wandb files) and the log. Checkpoints only with
# --checkpoints (3-9 GB each).
#
# Usage: cloud/pull.sh [--checkpoints]
set -euo pipefail
source cloud/.env

exclude=(--exclude "checkpoints/")
if [ "${1:-}" = "--checkpoints" ]; then
    exclude=()
fi
rsync -a --info=progress2 "${exclude[@]}" "$CLOUD_HOST:$CLOUD_DIR/runs/sft/" runs/sft/
rsync -a "$CLOUD_HOST:$CLOUD_DIR/runs/cloud.log" runs/cloud.log
