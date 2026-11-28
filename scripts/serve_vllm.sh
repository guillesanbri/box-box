#!/usr/bin/env bash
# Start an OpenAI-compatible vLLM server for one model.
#
# Usage:   scripts/serve_vllm.sh MODEL [EXTRA VLLM ARGS...]
# Example: scripts/serve_vllm.sh Qwen/Qwen3.5-2B
#          scripts/serve_vllm.sh Qwen/Qwen3.5-122B-A10B-GPTQ-Int4 --quantization moe_wna16
#
# Optional environment variables:
#   HOST (default 127.0.0.1), PORT (default 8000)
#   GPU_MEMORY_UTILIZATION (default 0.85)
#   MAX_MODEL_LEN (default 32768)
set -euo pipefail

MODEL="$1"
shift
EXTRA_ARGS=("$@")
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"

exec vllm serve "$MODEL" \
    --host "$HOST" \
    --port "$PORT" \
    --served-model-name "$MODEL" \
    --max-model-len "$MAX_MODEL_LEN" \
    --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
    --reasoning-parser qwen3 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --limit-mm-per-prompt '{"image": 4}' \
    "${EXTRA_ARGS[@]}"
