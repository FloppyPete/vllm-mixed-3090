#!/bin/bash
# No GPU, no real docker: runs swap_review.sh against a fake docker and a fake vLLM endpoint on a spare port.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"; ROOT="$HERE/.."
T="$(mktemp -d)"; PORT="${TEST_PORT:-18080}"
export FAKE_DOCKER_DIR="$T/docker"; mkdir -p "$FAKE_DOCKER_DIR" "$T/bin" "$T/logs" "$T/out"
cp "$HERE/fake_docker" "$T/bin/docker"; chmod +x "$T/bin/docker"
export PATH="$T/bin:$PATH" BASE_URL="http://127.0.0.1:$PORT/v1" STATE_DIR="$T/state"
export MAIN_CONTAINER=main-c MAIN_MODEL=main-m REVIEWER_CONTAINER=rev-c REVIEWER_MODEL=rev-m
export REVIEW_LOGS="$T/logs" REVIEW_OUT="$T/out" REVIEWER_LOAD_TIMEOUT_S=8 MAIN_LOAD_TIMEOUT_S=8 RESTORE_DEADLINE_S=30
echo main-m > "$FAKE_DOCKER_DIR/model_main-c"; echo rev-m > "$FAKE_DOCKER_DIR/model_rev-c"
python3 "$HERE/mock_vllm.py" "$PORT" "$FAKE_DOCKER_DIR" & SRV=$!
trap 'kill $SRV 2>/dev/null; rm -rf "$T"' EXIT
sleep 1; fail=0
ok() { if [[ "$2" == "$3" ]]; then echo "PASS $1"; else echo "FAIL $1 (got '$2', want '$3')"; fail=1; fi; }
reset() { echo running > "$FAKE_DOCKER_DIR/c_main-c"; cp "$FAKE_DOCKER_DIR/model_main-c" "$FAKE_DOCKER_DIR/served_main-c"
          echo exited > "$FAKE_DOCKER_DIR/c_rev-c"; rm -f "$FAKE_DOCKER_DIR/served_rev-c" "$STATE_DIR"/RESTORE_FAILED; }
state() { echo "main=$(cat "$FAKE_DOCKER_DIR/c_main-c") rev=$(cat "$FAKE_DOCKER_DIR/c_rev-c") served=$(ls "$FAKE_DOCKER_DIR" | grep -c '^served_main')"; }

reset; echo "x ERROR disk full y" > "$T/logs/a.log"
"$ROOT/reviewer-swap/swap_review.sh" plan >/dev/null; ok "plan touches nothing" "$(state)" "main=running rev=exited served=1"

"$ROOT/reviewer-swap/swap_review.sh" run >/dev/null; ok "run without --yes refuses (exit 2)" "$?" "2"

"$ROOT/reviewer-swap/swap_review.sh" run --yes >/dev/null; rc=$?
ok "happy path exit 0" "$rc" "0"; ok "happy path main restored" "$(state)" "main=running rev=exited served=1"
n=$(python3 -c 'import json,glob; d=json.load(open(sorted(glob.glob("'"$T"'/out/findings-*.json"))[-1])); print(len(d["findings"]), d["findings"][0]["title"])')
ok "invented quote dropped, real one kept" "$n" "1 real"

reset; FAKE_FAIL_START=rev-c "$ROOT/reviewer-swap/swap_review.sh" run --yes >/dev/null; rc=$?
ok "reviewer fails to start: exit 3" "$rc" "3"; ok "reviewer fails: main restored" "$(state)" "main=running rev=exited served=1"

reset; rm "$T/logs/a.log"; "$ROOT/reviewer-swap/swap_review.sh" run --yes >/dev/null; rc=$?
ok "no logs: skipped (exit 2)" "$rc" "2"; ok "no logs: main never touched" "$(state)" "main=running rev=exited served=1"

reset; echo "ERROR disk full" > "$T/logs/a.log"; echo exited > "$FAKE_DOCKER_DIR/c_main-c"; rm -f "$FAKE_DOCKER_DIR/served_main-c"
"$ROOT/reviewer-swap/swap_review.sh" run --yes >/dev/null; ok "main already down: refuses to swap (exit 2)" "$?" "2"
"$ROOT/reviewer-swap/swap_review.sh" watchdog >/dev/null; ok "watchdog restores a down main" "$(state)" "main=running rev=exited served=1"
"$ROOT/reviewer-swap/swap_review.sh" watchdog >/dev/null; ok "watchdog no-op when healthy (exit 0)" "$?" "0"

REVIEW_LOGS="$T/logs" ALLOW_REMOTE= python3 "$ROOT/reviewer-swap/review_logs.py" --logs "$T/logs" --out "$T/out" --url http://example.com/v1 >/dev/null 2>&1
ok "review_logs refuses non-loopback URL" "$?" "1"
exit $fail
