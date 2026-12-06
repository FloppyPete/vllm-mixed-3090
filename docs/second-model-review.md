# The second-model review ("double check")

This setup runs **Watson**, my private local AI assistant. Watson answers with one main model all week. Once a week a
**different** model reads Watson's own logs and writes down what it thinks went wrong. This page explains the pattern and
how to run it. Everything stays on the machine. Nothing leaves the house.

## Which models

- Watson's day-to-day model is a community build of Qwen3.8-27B: Huihui-Qwen3.8-27B-abliterated-AWQ-MTP.
- The weekly reviewer is **official** Inkling-2-Mini.
- A separate speed test on 2026-12-04 used a community **Unbound** build of Inkling-2-Mini. That test is in `bench/head-to-head/`.
  The weekly review does not use the Unbound build.

## The idea

- The main model is good at the daily work but can repeat its own blind spots when asked to check itself.
- A second model with a different training history is more likely to notice something the first one missed or invented.
- Our two 24 GB cards cannot hold both models at once, so the reviewer takes over the same cards for a short time.
- The reviewer only *reads* Watson's logs and *writes findings*. It does not change Watson, its settings or its files.
  A person decides what to do with the findings.

## The window

Ours: Saturday night. A timer starts at 11:50 PM and the review window is midnight to 2 AM, when nobody is using Watson.
A separate hard-restore timer fires at 1:45 AM and brings the main model back if it is not already healthy.
The pattern does not need those exact times. What matters is: a quiet window, a "do not start after" time, and an independent restore timer.

## The steps (what `reviewer-swap/swap_review.sh run --yes` does)

1. **Check before touching anything.** The main model must be healthy right now, the log folder must contain files,
   and it must not be past `WINDOW_END`. If a check fails, it exits with code 2 and the main model is never stopped.
2. **Stop the main model** with `docker stop` (never `docker rm`; the container stays so it can be started again).
3. **Start the reviewer** (`docker start` if its container exists, otherwise its serve script) and wait up to 9 minutes for it to
   list itself on `/v1/models` and answer a tiny test question.
4. **Review.** `review_logs.py` reads each log in chunks and asks the reviewer two things, in two steps:
   first to think it through, then to return only a JSON list of findings. Each finding must quote the log word for word.
   The script checks every quote against the log and drops findings whose quote is not really there.
   Findings are written to a new file in the output folder. The logs are never modified.
5. **Restore the main model.** Stop the reviewer, start the main model, wait for it to be served, and run the same health check
   (model listed, tiny completion works, three tries).

## Failure behaviour

| What goes wrong | What happens |
|---|---|
| Pre-checks fail (no logs, main unhealthy, too late) | Nothing is touched. Exit 2. |
| Reviewer fails to start or never gets healthy | Main model is restored. Exit 3. |
| Review crashes or runs past its time budget (50 min default) | Main model is restored. Exit 4. |
| You press Ctrl-C or the job is killed (SIGINT/SIGTERM) | An exit trap restores the main model. |
| Main model does not come back on the first try | Keeps retrying (stop reviewer, start main, wait) for up to 35 min. If it still fails: writes `RESTORE_FAILED` in the state folder, exits 5. |
| The whole script dies without running its trap (power cut, `kill -9`) | The independent watchdog timer runs `swap_review.sh watchdog` at the hard-restore time: no-op if the main model is healthy, otherwise restores it. |
| Two runs at once | The second exits immediately (file lock). |

Also: the main container is created with `--restart unless-stopped`, and the reviewer has **no** restart policy, so a reboot
in the middle of a review brings the main model back, not the reviewer.

## Trying it safely

```bash
export REVIEW_LOGS=$HOME/assistant-logs REVIEW_OUT=$HOME/review-findings
./reviewer-swap/swap_review.sh plan      # prints the plan and whether the pre-checks would pass; touches nothing
./reviewer-swap/swap_review.sh status    # what is being served, container states
bash tests/test_swap_with_fake_docker.sh # runs the whole flow against a fake Docker and a fake endpoint
./reviewer-swap/swap_review.sh run --yes # the real thing: the main model goes offline for roughly 10-20 minutes
```

Example systemd timers are in `reviewer-swap/systemd-examples/`. Edit the paths before enabling them.

## What it costs

- The main model is offline while the swap runs. In our real setup, cold starts are about 3 minutes (main) and 90 seconds to 4 minutes
  (reviewer, depending on whether its files are in the disk cache). Our first scheduled run (night of 2026-12-05 to 12-06) kept the main model
  offline for about 16 minutes: roughly 1.5 minutes to load the reviewer, about 12 minutes of review, about 3 minutes to restore.
- Anything that calls the main model during that time, including Watson, gets errors, so pick a time when nothing important does.

## How our real setup is wired

In our case Watson runs on a different computer from the GPUs. Watson decides when to review and asks the GPU machine to swap
by writing small "start" and "restore" request files; a watcher on the GPU machine does the Docker work and writes back "ready"
and "restored" files. That keeps the Docker control on the machine that owns the GPUs. `swap_review.sh` here is the simpler
single-machine version of the same idea. You can trigger it from whatever scheduler you like.

## Limits

- We have not yet measured how *good* the reviewer's findings are compared to a ground truth. Treat them as leads to check.
- Verbatim-quote checking removes invented evidence, not wrong conclusions.
- Whether a "different" model is different *enough* is a judgment call. Pick a reviewer from a different family than the main model.
