#!/usr/bin/env bash
# From this machine, in the project folder: copy what the runs need to the GPU
# machine. The code (the files git tracks, as they are in the working tree),
# cloud/.env, the VisDrone images, the teacher traces and the ground-truth traces.
# Run it again after changing code or configs (rsync only sends what changed).
set -euo pipefail
source cloud/.env

ssh "$CLOUD_HOST" "mkdir -p $CLOUD_DIR/cloud $CLOUD_DIR/data/raw $CLOUD_DIR/runs/ground_truth"
git ls-files -z | rsync -a --from0 --files-from=- ./ "$CLOUD_HOST:$CLOUD_DIR/"
rsync -a cloud/.env "$CLOUD_HOST:$CLOUD_DIR/cloud/.env"
rsync -a --info=progress2 data/raw/visdrone "$CLOUD_HOST:$CLOUD_DIR/data/raw/"
rsync -a --info=progress2 runs/aerialvg_train_3k runs/aerialvg_val_300 "$CLOUD_HOST:$CLOUD_DIR/runs/"
rsync -a --info=progress2 runs/ground_truth/aerialvg_train_3k_all runs/ground_truth/aerialvg_val_300 "$CLOUD_HOST:$CLOUD_DIR/runs/ground_truth/"
