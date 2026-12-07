#!/usr/bin/env bash
# Start the local VLM server used by `python -m dsqvla.inference --task ...`.
# Usage: dsqvla/serve_vlm.sh [model] [port]   (defaults: Qwen/Qwen3-VL-4B-Instruct, 8000)
# Needs ~10.5 GB of GPU memory with the 4B model; stop it with Ctrl+C.
set -euo pipefail
MODEL="${1:-Qwen/Qwen3-VL-4B-Instruct}"
PORT="${2:-8000}"
VLLM="${VLLM:-$HOME/.venvs/dsqvla-vlm/bin/vllm}"
exec "$VLLM" serve "$MODEL" --host 127.0.0.1 --port "$PORT" \
    --max-model-len 4096 --max-num-seqs 1 --gpu-memory-utilization "${GPU_UTIL:-0.85}" \
    --limit-mm-per-prompt '{"image": 2}' --generation-config vllm \
    --mm-processor-kwargs '{"max_pixels": 307200}'   # 640x480 camera frames; keeps memory low
