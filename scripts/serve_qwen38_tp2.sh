#!/bin/bash
# Serve the MAIN model (Qwen3.8-27B, AWQ 4-bit with an MTP head) across two GPUs
# with tensor parallelism 2, in Docker, with image input.
#
# Container: qwen38-tp2   Endpoint: http://127.0.0.1:8000/v1 (loopback only)
#
# Env overrides (all optional):
#   MODELS_DIR     folder that holds your model folders        (default: $HOME/models)
#   MODEL_PATH     the model folder to serve                   (default: $MODELS_DIR/<see below>)
#   PORT, MAX_MODEL_LEN, GPU_UTIL, IMAGE, CONTAINER_NAME, HF_CACHE, SERVED_NAME
#   MM_LIMIT       JSON, max images/videos per prompt          (default {"image":4,"video":1})
#   ENFORCE_EAGER=1   turn CUDA graphs off (use if graph capture fails on your image)
#   NCCL_P2P_DISABLE=1   if your two cards cannot do peer-to-peer
#   SPEC_CONFIG    JSON for --speculative-config (default: MTP, 3 draft tokens; "none" to disable)
#   HF_TOKEN       only needed if you download gated models through the container; never put it in a file

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LOG_DIR="$PROJECT_ROOT/logs"
mkdir -p "$LOG_DIR"

MODELS_DIR="${MODELS_DIR:-$HOME/models}"
# A checkpoint that ships MTP (multi-token prediction) weights is required for the default SPEC_CONFIG.
# For a checkpoint without MTP weights use: SPEC_CONFIG=none
MODEL_PATH="${MODEL_PATH:-$MODELS_DIR/Huihui-Qwen3.8-27B-abliterated-AWQ-MTP}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
# 0.88 of each 24 GB card. Leaves ~2.9 GB per card for the desktop and small helper apps.
# (0.92 worked on a clean pair; the right number depends on what else uses the cards.)
GPU_UTIL="${GPU_UTIL:-0.88}"
IMAGE="${IMAGE:-vllm/vllm-openai:v0.33.0}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen38-tp2}"
HF_CACHE="${HF_CACHE:-$MODELS_DIR}"
SERVED_NAME="${SERVED_NAME:-Qwen/Qwen3.8-27B}"
DEFAULT_MM_LIMIT='{"image":4,"video":1}'
MM_LIMIT="${MM_LIMIT:-$DEFAULT_MM_LIMIT}"
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-}"
# MTP speculative decoding with 3 draft tokens: 80.4 vs 57.9 tok/s in our Oct 2026 test (mean accepted length ~2.5).
DEFAULT_SPEC='{"method":"mtp","num_speculative_tokens":3}'
SPEC_CONFIG="${SPEC_CONFIG:-$DEFAULT_SPEC}"
[[ "$SPEC_CONFIG" == "none" ]] && SPEC_CONFIG=""

[[ "${1:-}" == "-h" || "${1:-}" == "--help" ]] && {
    echo "Usage: $0   (TP=2 on GPUs 0,1; MAX_MODEL_LEN=$MAX_MODEL_LEN GPU_UTIL=$GPU_UTIL PORT=$PORT)"
    exit 0
}

if [[ ! -d "$MODEL_PATH" ]]; then
    echo "Error: model not found at $MODEL_PATH (set MODELS_DIR or MODEL_PATH)" >&2
    exit 1
fi

# Only one server owns the port. This removes and recreates the container.
docker rm -f "$CONTAINER_NAME" 2>/dev/null || true
sleep 2

for gpu in 0 1; do
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$gpu" 2>/dev/null | tr -d ' ')
    if [[ -n "${USED:-}" && "$USED" -gt 4000 ]]; then
        echo "WARNING: GPU $gpu has ~${USED} MiB in use; startup may fail at GPU_UTIL=$GPU_UTIL" >&2
    fi
done

EXTRA_ARGS=()
[[ "$ENFORCE_EAGER" == "1" ]] && EXTRA_ARGS+=(--enforce-eager)
[[ -n "$SPEC_CONFIG" ]] && EXTRA_ARGS+=(--speculative-config "$SPEC_CONFIG")
EXTRA_ENV=()
[[ -n "$NCCL_P2P_DISABLE" ]] && EXTRA_ENV+=(-e "NCCL_P2P_DISABLE=$NCCL_P2P_DISABLE")
# Pass HF_TOKEN through only if you already exported it in your shell (value is never written to disk here).
[[ -n "${HF_TOKEN:-}" ]] && EXTRA_ENV+=(-e HF_TOKEN)

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOG_DIR/qwen38_tp2_${TIMESTAMP}.log"

echo "Starting $CONTAINER_NAME"
echo "  bind=127.0.0.1:$PORT  gpus=0,1  tp=2  max-model-len=$MAX_MODEL_LEN  util=$GPU_UTIL"
echo "  mm-limit=$MM_LIMIT  enforce-eager=$ENFORCE_EAGER  image=$IMAGE"
echo "  speculative-config=${SPEC_CONFIG:-off}"
echo "  log=$LOG_FILE"

docker run -d --gpus '"device=0,1"' \
  --name "$CONTAINER_NAME" \
  --restart unless-stopped \
  --ipc=host \
  --security-opt label=disable \
  -p "127.0.0.1:${PORT}:8000" \
  -v "${MODEL_PATH}:/model:ro" \
  -v "${HF_CACHE}:/root/.cache/huggingface" \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e VLLM_NO_USAGE_STATS=1 \
  -e DO_NOT_TRACK=1 \
  -e HF_HUB_DISABLE_TELEMETRY=1 \
  -e PYTORCH_ALLOC_CONF=expandable_segments:True \
  ${EXTRA_ENV[@]+"${EXTRA_ENV[@]}"} \
  "$IMAGE" \
  /model \
  --served-model-name "$SERVED_NAME" \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size 2 \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --kv-cache-dtype fp8 \
  --limit-mm-per-prompt "$MM_LIMIT" \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --disable-custom-all-reduce \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
  > /dev/null

nohup docker logs -f "$CONTAINER_NAME" > "$LOG_FILE" 2>&1 &

echo "PID=$(docker inspect -f '{{.State.Pid}}' "$CONTAINER_NAME")"
echo "PORT=$PORT"
echo "LOG=$LOG_FILE"
echo "CONTAINER=$CONTAINER_NAME"
echo "INFO: Waiting for 'Application startup complete' (about 3 minutes on our cards)..."
