# Qwen3.8-27B (AWQ 4-bit with MTP): two cards vs one card, 2026-11-12

Thinking was left at the server default (on). Temperature 0. Decode runs were forced to exactly 500 tokens.
Each prompt had a unique prefix so there were no cache hits. Script: `bench_concurrency_and_long_prompt.py`.

| | Two cards (TP2) | One card, final (RTX 3090 Ti, GPU 0) | Change |
|---|---|---|---|
| Single-request speed (median of 3) | 73.1 tok/s | 31.7 tok/s | -57% |
| 4 requests at once (total) | 239.3 tok/s | 110.9 tok/s | -54% |
| First token, short prompt | 0.13 s | 0.14 s | about the same |
| First token, 32.7K-token prompt | 22.3 s | 41.6 s | 1.9x slower |
| First token, 94.3K-token prompt | not run | 144 s | works |
| Max context | 131,072 | 98,304 | -25% |
| MTP speculative decoding | on | **off** | |
| Image input | on (4 per prompt) | **off** (`--language-model-only`) | |

## Single-card attempts (the 3090 Ti also runs the desktop, which already used about 1.3 GB of it)
- 0.95 memory utilization is refused: only 21.84 of 23.55 GiB is free at startup. Later runs used 0.925 or 0.927.
- MTP + vision at 131K: out of memory while loading weights. The MTP head allocates its own 2.37 GiB output layer.
- MTP without vision: same out-of-memory error.
- No MTP, no vision, 131K, CUDA graphs: weights took 17.12 GiB. Out of memory while profiling the CUDA graphs.
- Same, eager mode: KV cache 3.4 GiB but 4.31 GiB needed for 131K. vLLM's estimated maximum was 101,920.
- Smaller batch sizes: KV cache 4.02-4.04 GiB, estimated maximum 122,304.
- KV size forced to 131K: started, then ran out of memory on the first request.
- Eager at 118K: started, but only about 16 tok/s and ran out of memory on a 32K prompt.
- Full compile + CUDA graphs: room for only about 26K-39K context.
- Decode-only CUDA graphs, no torch.compile, 64K: works. 31.9 tok/s, 111.8 tok/s with 4 at once.
- **Final: same, at 98,304.** KV pool 105,427 tokens. A 94,313-token prompt served fine.

## Update: one card at 128K on a clean card (the RTX 3090, GPU 1, after moving other apps off it)
Same config as the 96K run, at 131072 with gpu-memory-utilization 0.97. KV pool: 136,897 tokens.

| | Two cards (TP2) | 3090 Ti, 96K | **3090, 128K** |
|---|---|---|---|
| Single-request speed | 73.1 tok/s | 31.7 | **39.5** (-46% vs two cards, +24% vs the 3090 Ti) |
| 4 requests at once | 239.3 tok/s | 110.9 | **137.2** (-43% vs two cards) |
| First token, short prompt | 0.13 s | 0.14 | 0.13 |
| First token, 32.7K prompt | 22.3 s | 41.6 | 33.8 |
| Long prompt | n/a | 94.3K: 144 s | **122.4K: 176 s, OK** |

The 3090 came out faster than the 3090 Ti, most likely because the Ti also drives the desktop and other apps.

## Update: speed boost (MTP) back on at 131072 on one card. None fit
Every attempt was text-only. The model with MTP loads at 17.91 GiB (without: 17.12), and the draft layer adds KV cache:
131K needs 4.73-5.03 GiB of KV, not 4.31.

| Attempt | KV available | Needed | Short by | vLLM's max context |
|---|---|---|---|---|
| MTP3 + full compile/graphs, util 0.98 | 2.12 GiB | 5.03 | 2.91 GiB | 40,000 |
| MTP3 + light graphs, 0.98 | 4.35 | 5.03 | 0.68 | 108,800 |
| MTP1 + light graphs, 2 seqs, 0.985 | 4.66 | 4.73 | 0.07 | 128,304 |
| same, util 0.988 (the most the card allows) | 4.73 | 4.73 | started | 131,072, then crashed out of memory on the first request |
| MTP1, 1 seq, graph size 1, 0.985 | 4.67 | 4.73 | 0.06 | 128,304 |

Real shortfall: about 0.1 GiB on paper, about 0.3 GiB in practice (an unprofiled workspace buffer).
MTP does not fit at 131072 on a 24 GB card.
