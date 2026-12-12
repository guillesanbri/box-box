# Running the SFT experiments on a cloud GPU

Any Linux machine with an NVIDIA GPU that you can reach with SSH (key login) and
rsync. The 2B full fine-tune needs ~30 GiB for the weights, gradients and AdamW
states alone, so an A100/H100 with 40 GB or more. Disk: ~10 GB for the data and
environments, plus 1.7-9 GB per checkpoint (~50 GB is comfortable for a few runs).

The NVIDIA driver must support the CUDA version of the torch build in `uv.lock`
(check with `nvidia-smi` after `cloud/setup.sh`).

## 1. Fill the env file (on this machine)

```bash
cp cloud/env.example cloud/.env
# edit cloud/.env: CLOUD_HOST (user@ip), CLOUD_DIR, WANDB_API_KEY, HF_TOKEN (optional)
```

## 2. Copy the code and data, set up the machine

```bash
cloud/push.sh                                         # code, cloud/.env, images (1.9 GB), traces
ssh <CLOUD_HOST> 'cd <CLOUD_DIR> && cloud/setup.sh'   # uv, environments, models (once)
```

## 3. Train and score

```bash
ssh <CLOUD_HOST> 'cd <CLOUD_DIR> && cloud/run.sh configs/cloud/*.yaml'
ssh <CLOUD_HOST> 'tail -f <CLOUD_DIR>/runs/cloud.log'   # follow (Ctrl+C stops following only)
```

`cloud/run.sh` trains the configs one after the other (`scripts/sft_single_turn.py`),
then serves every checkpoint with vLLM and scores it on val_300
(`scripts/eval_checkpoints.py`). The first run of each student also builds its
image-embedding cache (a few minutes). The training curves are on wandb while it runs.

## 4. Copy the results back (on this machine)

```bash
cloud/pull.sh                  # SFT and RL runs: configs, metrics, rollouts, eval results, wandb files
cloud/pull.sh --checkpoints    # the same plus the checkpoints
uv run scripts/score.py runs/sft/*/eval/*.jsonl
```

Then shut the machine down: the runs are only on its disk until pulled.
