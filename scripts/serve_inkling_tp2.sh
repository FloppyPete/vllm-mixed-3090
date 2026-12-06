#!/bin/bash
# Serve the REVIEWER model (Inkling-2-Mini) across the same two GPUs (TP=2).
# Used by the second-model review (see docs/second-model-review.md and reviewer-swap/).
#
# Safety: this script refuses to start while the main container (qwen38-tp2) is running,
# and it never stops or removes it. Stop the main container first (docker stop only).
# No --restart policy on purpose: after a reboot the reviewer must not come up in the main model's place.
#
# Image: a vLLM nightly build that includes Ampere support for this model. Replace IMAGE with whatever
# build works for you. Ampere uses a BF16 KV cache for this model, so there is no --kv-cache-dtype fp8 here.
#
# Env overrides: MODELS_DIR, MODEL_PATH, PORT, MAX_MODEL_LEN, GPU_UTIL, IMAGE, CONTAINER_NAME,
#   MAIN_CONTAINER, HF_CACHE, MM_LIMIT, MAX_NUM_SEQS, ENFORCE_EAGER=1, NCCL_P2P_DISABLE=1,
#   SPEC_CONFIG (default: DSpark, 7 draft tokens; "none" to disable)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
LOG_DIR="$PROJECT_ROOT/logs"
mkdir -p "$LOG_DIR"

MODELS_DIR="${MODELS_DIR:-$HOME/models}"
MODEL_PATH="${MODEL_PATH:-$MODELS_DIR/Inkling-2-Mini}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
GPU_UTIL="${GPU_UTIL:-0.88}"
IMAGE="${IMAGE:-vllm-openai:inkling-test}"      # local tag; we pointed it at vllm/vllm-openai:nightly
CONTAINER_NAME="${CONTAINER_NAME:-inkling-tp2}"
MAIN_CONTAINER="${MAIN_CONTAINER:-qwen38-tp2}"
HF_CACHE="${HF_CACHE:-$MODELS_DIR}"
SERVED_NAME="${SERVED_NAME:-thinkingmachines/Inkling-2-Mini}"
DEFAULT_MM_LIMIT='{"image":0}'
MM_LIMIT="${MM_LIMIT:-$DEFAULT_MM_LIMIT}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-64}"
ENFORCE_EAGER="${ENFORCE_EAGER:-0}"
NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-}"
DEFAULT_SPEC='{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
SPEC_CONFIG="${SPEC_CONFIG:-$DEFAULT_SPEC}"
[[ "$SPEC_CONFIG" == "none" ]] && SPEC_CONFIG=""

[[ "${1:-}" == "-h" || "${1:-}" == "--help" ]] && {
    echo "Usage: $0   (TP=2 on GPUs 0,1; MAX_MODEL_LEN=$MAX_MODEL_LEN GPU_UTIL=$GPU_UTIL PORT=$PORT)"
    echo "Refuses to start if $MAIN_CONTAINER is running. Does not stop it."
    exit 0
}

if [[ ! -d "$MODEL_PATH" ]]; then
    echo "Error: model not found at $MODEL_PATH (set MODELS_DIR or MODEL_PATH)" >&2
    exit 1
fi
if [[ ! -f "$MODEL_PATH/mtp.safetensors" && -n "$SPEC_CONFIG" ]]; then
    echo "Error: $MODEL_PATH/mtp.safetensors is missing (the DSpark drafter). Set SPEC_CONFIG=none to run without it." >&2
    exit 1
fi

if docker ps --format '{{.Names}}' | grep -qx "$MAIN_CONTAINER"; then
    echo "Error: $MAIN_CONTAINER is running. Stop it first (docker stop only), then rerun." >&2
    exit 1
fi
if ss -lnt '( sport = :'"$PORT"' )' 2>/dev/null | grep -q ":${PORT}"; then
    echo "Error: port $PORT is still in use. Will not start." >&2
    ss -lntp | grep ":${PORT}" || true
    exit 1
fi
if docker ps --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
    echo "Error: $CONTAINER_NAME is already running. This script will not replace it automatically." >&2
    exit 1
fi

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
[[ -n "${HF_TOKEN:-}" ]] && EXTRA_ENV+=(-e HF_TOKEN)

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOG_DIR/inkling_tp2_${TIMESTAMP}.log"

echo "Starting $CONTAINER_NAME"
echo "  bind=127.0.0.1:$PORT  gpus=0,1  tp=2  max-model-len=$MAX_MODEL_LEN  util=$GPU_UTIL"
echo "  mm-limit=$MM_LIMIT  max-num-seqs=$MAX_NUM_SEQS  enforce-eager=$ENFORCE_EAGER  image=$IMAGE"
echo "  speculative-config=${SPEC_CONFIG:-off}  (no fp8 KV; Ampere uses BF16)"
echo "  log=$LOG_FILE"

docker run -d --gpus '"device=0,1"' \
  --name "$CONTAINER_NAME" \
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
  --max-num-seqs "$MAX_NUM_SEQS" \
  --limit-mm-per-prompt "$MM_LIMIT" \
  --reasoning-parser inkling \
  --enable-auto-tool-choice \
  --tool-call-parser inkling \
  --enable-prefix-caching \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
  > /dev/null

nohup docker logs -f "$CONTAINER_NAME" > "$LOG_FILE" 2>&1 &

echo "PID=$(docker inspect -f '{{.State.Pid}}' "$CONTAINER_NAME")"
echo "PORT=$PORT"
echo "LOG=$LOG_FILE"
echo "CONTAINER=$CONTAINER_NAME"
echo "INFO: Waiting for 'Application startup complete' (about 4 minutes on our cards)..."
