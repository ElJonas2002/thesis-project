#!/usr/bin/env bash
# Start the local VLM server used by `python -m dsqvla.inference --task ...`.
# Usage: dsqvla/serve_vlm.sh [model] [port]   (defaults: Qwen/Qwen3-VL-4B-Instruct, 8000)
# The default model is pinned to one Hugging Face revision so results stay reproducible;
# REVISION=<commit> overrides it (and is required to pin any other model).
# Needs ~10.5 GB of GPU memory with the 4B model; stop it with Ctrl+C.
set -euo pipefail
DEFAULT_MODEL=Qwen/Qwen3-VL-4B-Instruct
DEFAULT_REVISION=ebb281ec70b05090aa6165b016eac8ec08e71b17
MODEL="${1:-$DEFAULT_MODEL}"
PORT="${2:-8000}"
if [[ "$MODEL" == "$DEFAULT_MODEL" ]]; then
    REVISION="${REVISION:-$DEFAULT_REVISION}"
fi
VLLM="${VLLM:-$HOME/.venvs/dsqvla-vlm/bin/vllm}"
exec "$VLLM" serve "$MODEL" ${REVISION:+--revision "$REVISION"} --host 127.0.0.1 --port "$PORT" \
    --max-model-len 4096 --max-num-seqs 1 --gpu-memory-utilization "${GPU_UTIL:-0.85}" \
    --limit-mm-per-prompt '{"image": 2}' --generation-config vllm \
    --mm-processor-kwargs '{"max_pixels": 307200}'   # 640x480 camera frames; keeps memory low
