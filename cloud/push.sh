#!/usr/bin/env bash
# From this machine, in the project folder: copy what the runs need to the GPU
# machine. The code (the files git tracks, as they are in the working tree),
# cloud/.env, the VisDrone images, the teacher traces, the ground-truth traces and the
# RL runs' starting checkpoint.
# Run it again after changing code or configs (rsync only sends what changed).
# Usage: cloud/push.sh [host]   (host: instead of cloud/.env's CLOUD_HOST, e.g. an ssh alias)
set -euo pipefail
source cloud/.env
CLOUD_HOST="${1:-$CLOUD_HOST}"

ssh "$CLOUD_HOST" "mkdir -p $CLOUD_DIR/cloud $CLOUD_DIR/data/raw $CLOUD_DIR/runs/ground_truth"
git ls-files -z | rsync -a --from0 --files-from=- ./ "$CLOUD_HOST:$CLOUD_DIR/"
rsync -a cloud/.env "$CLOUD_HOST:$CLOUD_DIR/cloud/.env"
rsync -a --info=progress2 data/raw/visdrone "$CLOUD_HOST:$CLOUD_DIR/data/raw/"
rsync -a --info=progress2 runs/aerialvg_train_3k runs/aerialvg_val_300 "$CLOUD_HOST:$CLOUD_DIR/runs/"
rsync -a --info=progress2 runs/ground_truth/aerialvg_train_3k_all runs/ground_truth/aerialvg_val_300 "$CLOUD_HOST:$CLOUD_DIR/runs/ground_truth/"
# init_checkpoint of configs/rl/*.yaml (-R: the same path there)
rsync -a -R --info=progress2 runs/sft/zoom_lora_0.8b_lr5e-4_r16_20261211-163438/checkpoints/step-617 "$CLOUD_HOST:$CLOUD_DIR/"
