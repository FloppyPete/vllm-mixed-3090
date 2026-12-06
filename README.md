# vllm-mixed-3090

A home setup for running a 27-billion-parameter AI model fully on your own machine, split across **two different graphics cards**
(an RTX 3090 Ti and an RTX 3090, 24 GB each), using [vLLM](https://github.com/vllm-project/vllm) in Docker.

On this mixed pair it has measured **73.1 tokens/s** on a single stream, **239.3 tokens/s** with four requests at once, and **128K** context
(2026-11-12 two-card run, MTP on; details in [`bench/2026-11-12-two-cards-vs-one.md`](bench/2026-11-12-two-cards-vs-one.md)).

This is what runs **Watson**, my private local AI assistant. Once a week a second, different model reviews Watson's own logs,
locally, with nothing leaving the house.

This is a record of what we run and what we measured, not a polished product. Numbers are from our own machine on the dates shown.
Your cards, drivers and vLLM version may behave differently.

Also public: the [slim harness that runs Watson](https://github.com/FloppyPete/watson-slim-harness) and a short
[write-up of how the Grok Bot agents are organized](https://github.com/FloppyPete/grokbot-operating-model).

## What's in here

| Path | What it is |
|---|---|
| `scripts/serve_qwen38_tp2.sh` | Starts the main model (Huihui abliterated Qwen3.8-27B) on both cards in Docker |
| `scripts/serve_inkling_tp2.sh` | Starts the weekly reviewer (official Inkling-2-Mini) on the same two cards; refuses to start while the main model is running |
| `scripts/bench_speed.py` | Single-stream speed test (tokens per second, time to first token) |
| `bench/` | Speed tests: many requests at once, very long prompts, and the main-vs-reviewer head-to-head |
| `reviewer-swap/` | The second-model review: swap script, review script, example timers |
| `docs/second-model-review.md` | The review pattern explained in full |
| `tests/` | A test of the swap script that needs no GPU and no real Docker |

## The models we run

- **Main model** (day-to-day, and what Watson talks to): a community build of Qwen3.8-27B called Huihui-Qwen3.8-27B-abliterated-AWQ-MTP.
  It is a 4-bit AWQ checkpoint with an MTP (multi-token prediction) head. We serve it as `Qwen/Qwen3.8-27B`.
  Abliterated here means refusal training is reduced. A standing goal in our notes is uncensored local models where possible,
  so the assistant is less likely to refuse ordinary requests; everything stays local.
- **Weekly reviewer:** official Inkling-2-Mini, served as `thinkingmachines/Inkling-2-Mini`.
- **Head-to-head test only (2026-12-04):** a community "Unbound" build of Inkling-2-Mini, same size and config as the official weights.
  The weekly review does **not** use this build. Details are in `bench/head-to-head/`.

## The hardware

- GPU 0: RTX 3090 Ti, 24 GB. GPU 1: RTX 3090, 24 GB. Two different cards, **no NVLink bridge**: they talk over PCIe.
- Ubuntu, Docker with the NVIDIA container toolkit, image `vllm/vllm-openai:v0.33.0`.
- GPU 0 also runs the desktop (the session, a browser, remote desktop, and similar). These cards do not currently run a speech model:
  a dictation client still runs on the machine, but it does not load a model on the GPUs. `GPU_UTIL` 0.88 leaves headroom for the desktop.

## Versions and card topology (checked 2026-12-06)

| | |
|---|---|
| NVIDIA driver | 595.99.02 |
| CUDA, as reported by `nvidia-smi` on the host | 13.2 (the newest CUDA this driver supports) |
| CUDA inside the vLLM container | 13.0.2 (`nvcc` 13.0.88); PyTorch `2.14.0+cu130` (built against CUDA 13.0) |
| Docker | 29.1.3 (client and server) |
| vLLM image | `vllm/vllm-openai:v0.33.0` (vLLM 0.33.0, image git commit `4ba787ec9959e566d3b587a796dff07673324da5`) |

`nvidia-smi topo -m` (no host name in the output). `NODE` means the two cards share a NUMA node and talk over PCIe, not NVLink:

```
        GPU0    GPU1    CPU Affinity    NUMA Affinity    GPU NUMA ID
GPU0     X      NODE    0-47            0                N/A
GPU1    NODE     X      0-47            0                N/A
```

## Why vLLM, and why in Docker

- **vLLM** gives an OpenAI-style API on `127.0.0.1`, so any local tool that speaks that API can use it, and it supports the speed tricks below.
- **Docker** because the image ships matching CUDA, PyTorch and vLLM. In our history, a plain Python install could not load newer model
  types, and building vLLM from source crashed the machine twice. Pulling a different image tag is also the easy way to try a newer vLLM.
- The server listens on **loopback only** (`127.0.0.1`). vLLM has no login on its API, so if you ever expose it to other machines,
  put an authenticating proxy in front.

## Why two cards (tensor parallel 2)

A 4-bit 27B model fits on one 24 GB card, but with compromises. Measured on 2026-11-12, same model, same settings otherwise:

| | Two cards (TP2) | One card (best we could fit) |
|---|---|---|
| Speed, one request | 73.1 tokens/s | 31.7 (39.5 on the cleaner card) |
| Speed, 4 requests at once (total) | 239.3 tokens/s | 110.9 (137.2) |
| First token after a 32.7K-token prompt | 22.3 s | 41.6 s (33.8 s) |
| Longest context | 131,072 | 98,304 (131,072 on the cleaner card) |
| Speed-up trick (MTP) | on | would not fit |
| Image input | on | off |

On one card we tried many combinations to fit MTP at 128K and none fit; we were short by roughly 0.3 GB.
Full notes: `bench/2026-11-12-two-cards-vs-one.md`.

## The tuned settings, in plain English

From `scripts/serve_qwen38_tp2.sh`. Everything can be overridden with an environment variable.

| Setting | Value | What it does |
|---|---|---|
| `--tensor-parallel-size 2` | both cards | Splits every layer of the model across the two cards so they work together. |
| Weights | AWQ 4-bit | The model's numbers stored in 4 bits instead of 16: about 18 GB instead of about 54 GB. Small quality cost, big memory saving. |
| `--max-model-len` / `MAX_MODEL_LEN` | 131072 | The longest conversation the server accepts: 128K tokens (roughly 100,000 words). |
| `GPU_UTIL` (`--gpu-memory-utilization`) | **0.88** | How much of each card vLLM is allowed to take. 0.88 of 24 GB leaves about 2.9 GB per card for the desktop and other apps. 0.92 worked when the cards were otherwise idle; higher values crashed on the first big request in our one-card tests. Lower this if you see out-of-memory errors. |
| `--kv-cache-dtype fp8` | fp8 | Stores the model's "short-term memory" of the conversation in 8 bits, so about twice as much conversation fits. |
| Speculative decoding: MTP | 3 draft tokens | The model has a small extra head that guesses the next 3 words; the main model checks all 3 at once. Right guesses are free speed. In our October test: 57.9 to 80.4 tokens/s (+39%) on one prompt set. Needs a checkpoint that includes the MTP weights. Gains vary with the text. |
| `--enable-prefix-caching` | on | Reuses work when many requests start with the same text (system prompts, long shared history). We saw 72-86% cache hits with an assistant workload. |
| `--enable-chunked-prefill` | on | Reads long prompts in slices so one huge prompt does not freeze other requests. |
| `--disable-custom-all-reduce` | on | Turns off vLLM's own card-to-card sync kernel and uses the standard NCCL path. We keep it off for stability on a PCIe-only pair; we did not benchmark it on versus off. |
| `--reasoning-parser qwen3`, `--tool-call-parser qwen3_coder`, `--enable-auto-tool-choice` | on | Separates the model's thinking from its answer, and turns its tool requests into proper API tool calls. |
| `--limit-mm-per-prompt` | 4 images, 1 video | Caps pictures per request so image input cannot eat all the memory. |
| `--ipc=host` | on | Shared memory between the two card workers. Tensor parallel needs it in Docker. |
| `PYTORCH_ALLOC_CONF=expandable_segments:True` | on | Reduces memory fragmentation on the cards. |
| `CUDA_DEVICE_ORDER=PCI_BUS_ID` | on | Keeps GPU numbers the same as `nvidia-smi` shows. |
| `--restart unless-stopped` | main model only | The main model comes back after a crash or reboot, unless you stopped it on purpose. |
| `VLLM_NO_USAGE_STATS`, `DO_NOT_TRACK`, `HF_HUB_DISABLE_TELEMETRY` | 1 | Turn off usage reporting. |

Honesty notes: speed differences under about 10% are noise (two identical runs differed by 6%).
CUDA graphs were off at first because capture failed on an earlier image; they work on the current one (`ENFORCE_EAGER=1` turns them off).

## Quick start

```bash
export MODELS_DIR=$HOME/models          # a folder that contains the model folder
./scripts/serve_qwen38_tp2.sh           # about 3 minutes to load
curl -s http://127.0.0.1:8000/v1/models
python3 scripts/bench_speed.py          # optional speed test
```

The script removes and recreates its own container (`docker rm -f qwen38-tp2`), so do not reuse that container name for something else.
No secrets are stored in this repo. If you need a Hugging Face token, export `HF_TOKEN` in your shell; the scripts pass it through
without writing it anywhere.

## Main model vs reviewer model (head-to-head)

On 2026-12-04 we ran six small prompts through both models, one at a time:
the Unbound Inkling build finished all six in about 24 s, the Huihui Qwen build in about 63 s, and both passed all six automatic checks.
This test used the community **Unbound** build of Inkling-2-Mini, not the official weights that the weekly review uses.
Per-prompt numbers, caveats and the test script: `bench/head-to-head/`. This is a speed-and-basics check on six prompts, not a quality ranking.

## The second-model review ("double check")

The idea: Watson, my private local AI assistant, talks to the main model all week. Once a week, in a quiet window
(ours is Saturday night, midnight to 2 AM), we **stop the main model, load official Inkling-2-Mini on the same two cards,
and let it read Watson's own logs** looking for (a) things in the setup that could be better and (b) mistakes the main
model made. Then the main model comes back. The logs never leave the house.

- Why a different model: a model reviewing its own mistakes tends to share its own blind spots.
- Why swap instead of running both: two big models do not fit in 48 GB at once, and this keeps the setup to a single pair of cards.
- Why it is safe to automate: the main model is restored on every exit path, there is an independent hard-restore timer, and the script
  refuses to start unless the main model is healthy and there is something to review.
- Everything is local: the review script talks only to `127.0.0.1` and refuses any other address.

Details, the schedule, failure behaviour and how to try it with `plan` (which touches nothing): [`docs/second-model-review.md`](docs/second-model-review.md).

## Limits and open items

- Tested on one machine with these two cards. Not tested on other GPUs.
- The review pattern's scripts are tested with a fake Docker (`tests/`), and the real swap has been run on our hardware, but we have not
  yet measured how *good* the reviewer's findings are against a ground truth. Treat its output as leads to check, not verdicts.
- The reviewer's findings must quote the log verbatim and are checked against the text, which removes invented evidence but not wrong conclusions.

## License

MIT. See `LICENSE`.
