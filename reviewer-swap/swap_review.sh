#!/bin/bash
# Second-model review on one pair of GPUs: stop the main model, load a different "reviewer" model,
# let it read a folder of logs, then put the main model back and prove it is healthy.
#
#   swap_review.sh plan        print what would happen; touches nothing (the default thing to try first)
#   swap_review.sh run --yes   do it for real
#   swap_review.sh watchdog    safety net for a timer: if the main model is not healthy, restore it
#   swap_review.sh status      show what is serving and which containers exist
#
# Everything is local. The only network calls go to the vLLM endpoint on 127.0.0.1.
#
# Safety rules, in the script itself:
#   * It never runs `docker rm`, `kill`, `prune`, or removes any file or model. Containers are only
#     stopped and started, so the main container is always still there to restart.
#   * The main model is restored on every exit path (success, failure, Ctrl-C, SIGTERM), via a trap.
#   * It will not take the main model down unless the main model is healthy now, the log folder has files,
#     and (if WINDOW_END is set) it is not already past the end of the allowed window.
#   * One run at a time (flock).
#
# Exit codes: 0 reviewed and restored | 2 skipped (a precondition failed, nothing was touched)
#             3 reviewer never became healthy, main restored | 4 review failed, main restored
#             5 MAIN RESTORE FAILED (main model is down; see STATE_DIR/RESTORE_FAILED)
#
# Settings (env; defaults match the serve scripts in ../scripts):
#   BASE_URL            http://127.0.0.1:8000/v1
#   MAIN_CONTAINER      qwen38-tp2            MAIN_MODEL      Qwen/Qwen3.8-27B
#   REVIEWER_CONTAINER  inkling-tp2           REVIEWER_MODEL  thinkingmachines/Inkling-2-Mini
#   REVIEWER_SERVE      ../scripts/serve_inkling_tp2.sh (used only if the reviewer container does not exist yet)
#   REVIEW_LOGS         folder of logs to review (required)     REVIEW_OUT   folder for findings (required)
#   REVIEWER_LOAD_TIMEOUT_S 540   MAIN_LOAD_TIMEOUT_S 600   REVIEW_BUDGET_S 3000   RESTORE_DEADLINE_S 2100
#   WINDOW_END          optional HH:MM local time; do not START the reviewer after this (e.g. 01:15)
#   STATE_DIR           $HOME/.local/state/review-swap

set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BASE_URL="${BASE_URL:-http://127.0.0.1:8000/v1}"; BASE_URL="${BASE_URL%/}"
MAIN_CONTAINER="${MAIN_CONTAINER:-qwen38-tp2}"
MAIN_MODEL="${MAIN_MODEL:-Qwen/Qwen3.8-27B}"
REVIEWER_CONTAINER="${REVIEWER_CONTAINER:-inkling-tp2}"
REVIEWER_MODEL="${REVIEWER_MODEL:-thinkingmachines/Inkling-2-Mini}"
REVIEWER_SERVE="${REVIEWER_SERVE:-$HERE/../scripts/serve_inkling_tp2.sh}"
REVIEW_LOGS="${REVIEW_LOGS:-}"
REVIEW_OUT="${REVIEW_OUT:-}"
REVIEWER_LOAD_TIMEOUT_S="${REVIEWER_LOAD_TIMEOUT_S:-540}"
MAIN_LOAD_TIMEOUT_S="${MAIN_LOAD_TIMEOUT_S:-600}"
REVIEW_BUDGET_S="${REVIEW_BUDGET_S:-3000}"
RESTORE_DEADLINE_S="${RESTORE_DEADLINE_S:-2100}"
WINDOW_END="${WINDOW_END:-}"
STATE_DIR="${STATE_DIR:-$HOME/.local/state/review-swap}"
mkdir -p "$STATE_DIR"
LOG_FILE="$STATE_DIR/swap.log"

log() { local l; l="$(date '+%Y-%m-%d %H:%M:%S %Z') $*"; echo "$l"; echo "$l" >> "$LOG_FILE"; }

# The only docker entry point. Refuses anything that could delete or kill.
dk() {
  case "${1:-}" in rm|kill|prune|system|volume|image|network|rmi) log "REFUSING docker $1"; return 99;; esac
  docker "$@"
}

container_state() { docker inspect -f '{{.State.Status}}' "$1" 2>/dev/null || echo absent; }

served_ids() {
  curl -sf --max-time 8 "$BASE_URL/models" 2>/dev/null |
    python3 -c 'import sys,json; print("\n".join(m["id"] for m in json.load(sys.stdin).get("data",[])))' 2>/dev/null
}

# Healthy = /models lists the model AND a tiny completion returns a normal answer.
healthy() {
  local model="$1" tries="${2:-1}" i
  for ((i=1; i<=tries; i++)); do
    if served_ids | grep -qx "$model"; then
      if curl -sf --max-time 90 "$BASE_URL/chat/completions" -H 'Content-Type: application/json' \
           -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}],\"max_tokens\":4,\"temperature\":0}" 2>/dev/null |
         python3 -c 'import sys,json; sys.exit(0 if json.load(sys.stdin).get("choices") else 1)' 2>/dev/null; then
        return 0
      fi
    fi
    ((i<tries)) && sleep 5
  done
  return 1
}

wait_served() {  # model timeout_s
  local model="$1" limit="$2" t0=$SECONDS
  while ((SECONDS - t0 < limit)); do
    served_ids | grep -qx "$model" && return 0
    sleep 5
  done
  return 1
}

SWAPPED=0
restore_main() {  # stop reviewer, start main, wait until healthy; keeps trying until the deadline
  local why="${1:-done}" t0=$SECONDS
  log "restore: starting ($why)"
  while ((SECONDS - t0 < RESTORE_DEADLINE_S)); do
    [[ "$(container_state "$REVIEWER_CONTAINER")" == running ]] && dk stop "$REVIEWER_CONTAINER" >/dev/null 2>&1
    if [[ "$(container_state "$MAIN_CONTAINER")" != running ]]; then
      dk start "$MAIN_CONTAINER" >/dev/null 2>&1 || log "restore: docker start $MAIN_CONTAINER failed; will retry"
    fi
    if wait_served "$MAIN_MODEL" "$MAIN_LOAD_TIMEOUT_S" && healthy "$MAIN_MODEL" 3; then
      log "restore: main model healthy after $((SECONDS - t0))s"
      rm -f "$STATE_DIR/RESTORE_FAILED"
      return 0
    fi
    log "restore: main not healthy yet; retrying"
    sleep 10
  done
  log "restore: FAILED after ${RESTORE_DEADLINE_S}s. MAIN MODEL IS DOWN. Run: $0 watchdog"
  echo "main model not restored $(date -Is)" > "$STATE_DIR/RESTORE_FAILED"
  return 1
}

on_exit() {
  local rc=$?
  if ((SWAPPED == 1)); then
    SWAPPED=0
    if ! restore_main "exit trap (rc=$rc)"; then exit 5; fi
  fi
  exit "$rc"
}

past_window_end() {
  [[ -z "$WINDOW_END" ]] && return 1
  [[ "$(date +%H:%M)" > "$WINDOW_END" ]]
}

preflight() {  # prints a reason and returns 1 if it is not safe to start
  [[ -n "$REVIEW_LOGS" && -d "$REVIEW_LOGS" ]] || { echo "REVIEW_LOGS is not a folder"; return 1; }
  [[ -n "$REVIEW_OUT" ]] || { echo "REVIEW_OUT is not set"; return 1; }
  find "$REVIEW_LOGS" -type f \( -name '*.log' -o -name '*.txt' -o -name '*.jsonl' \) | grep -q . ||
    { echo "no log files in $REVIEW_LOGS: nothing to review, so the main model stays up"; return 1; }
  [[ "$(container_state "$MAIN_CONTAINER")" == running ]] || { echo "$MAIN_CONTAINER is not running"; return 1; }
  healthy "$MAIN_MODEL" 3 || { echo "main model is not healthy right now; not swapping"; return 1; }
  past_window_end && { echo "past WINDOW_END=$WINDOW_END; not starting the reviewer"; return 1; }
  if [[ "$(container_state "$REVIEWER_CONTAINER")" == absent && ! -x "$REVIEWER_SERVE" ]]; then
    echo "no reviewer container and no serve script at $REVIEWER_SERVE"; return 1
  fi
  return 0
}

cmd_plan() {
  echo "PLAN (nothing will be touched):"
  echo " 1. check: main model healthy, logs present in '${REVIEW_LOGS:-<unset>}', window ok"
  echo " 2. docker stop $MAIN_CONTAINER            (main model goes offline here)"
  echo " 3. start reviewer ($REVIEWER_CONTAINER) and wait up to ${REVIEWER_LOAD_TIMEOUT_S}s for $REVIEWER_MODEL"
  echo " 4. review_logs.py over the logs, budget ${REVIEW_BUDGET_S}s, findings -> '${REVIEW_OUT:-<unset>}'"
  echo " 5. docker stop $REVIEWER_CONTAINER; docker start $MAIN_CONTAINER; wait for $MAIN_MODEL; health check"
  echo " 6. if anything fails in 2-4, jump to 5. If 5 fails it retries for ${RESTORE_DEADLINE_S}s, then exits 5."
  if reason="$(preflight)"; then echo "PRECHECK: would pass"; else echo "PRECHECK: would SKIP: $reason"; fi
}

cmd_status() {
  echo "served: $(served_ids | tr '\n' ' ')"
  for c in "$MAIN_CONTAINER" "$REVIEWER_CONTAINER"; do echo "$c: $(container_state "$c")"; done
  [[ -f "$STATE_DIR/RESTORE_FAILED" ]] && echo "WARNING: $(cat "$STATE_DIR/RESTORE_FAILED")"
  tail -n 5 "$LOG_FILE" 2>/dev/null
}

cmd_run() {
  [[ "${1:-}" == "--yes" ]] || { echo "refusing to run without --yes (try: $0 plan)"; return 2; }
  exec 9>"$STATE_DIR/swap.lock"
  flock -n 9 || { log "another swap is running; exiting"; return 2; }
  local reason; reason="$(preflight)" || { log "skip: $reason"; return 2; }

  trap on_exit EXIT
  trap 'exit 130' INT; trap 'exit 143' TERM
  log "swap: stopping $MAIN_CONTAINER"
  SWAPPED=1                                  # from here on, the trap restores the main model
  dk stop "$MAIN_CONTAINER" >/dev/null 2>&1 || { log "could not stop main"; return 4; }

  if [[ "$(container_state "$REVIEWER_CONTAINER")" == absent ]]; then
    log "swap: creating reviewer via $REVIEWER_SERVE"; "$REVIEWER_SERVE" >/dev/null 2>&1 || { log "reviewer serve script failed"; return 3; }
  else
    dk start "$REVIEWER_CONTAINER" >/dev/null 2>&1 || { log "reviewer start failed"; return 3; }
  fi
  wait_served "$REVIEWER_MODEL" "$REVIEWER_LOAD_TIMEOUT_S" && healthy "$REVIEWER_MODEL" 3 ||
    { log "reviewer never became healthy"; return 3; }
  log "swap: reviewer healthy; reviewing $REVIEW_LOGS"
  timeout "$REVIEW_BUDGET_S" python3 "$HERE/review_logs.py" --logs "$REVIEW_LOGS" --out "$REVIEW_OUT" \
      --model "$REVIEWER_MODEL" --url "$BASE_URL" || { log "review failed or ran out of time"; return 4; }
  log "swap: review finished"
  return 0   # the EXIT trap does the restore and health check
}

cmd_watchdog() {
  log "watchdog: fired"
  if healthy "$MAIN_MODEL" 3 && [[ "$(container_state "$REVIEWER_CONTAINER")" != running ]]; then
    log "watchdog: no-op, main model healthy"; return 0
  fi
  restore_main "watchdog" || return 5
}

case "${1:-}" in
  plan) cmd_plan ;;
  run) shift; cmd_run "$@" ;;
  watchdog) cmd_watchdog ;;
  status) cmd_status ;;
  *) sed -n 2,8p "$0"; exit 2 ;;
esac
