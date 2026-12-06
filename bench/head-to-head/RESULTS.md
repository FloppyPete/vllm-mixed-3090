# Main model vs reviewer model: head-to-head, 2026-12-04

Six small prompts, run one at a time against the same local vLLM endpoint, same sampling for both models:
temperature 0.6, top_p 1.0, seed 1234, each model's default thinking mode (on), max_tokens 8192.
The prompts and the automatic graders are in `h2h.py`. Raw numbers (no model text) are in `results-summary.json`.

- **Main:** Qwen3.8-27B (AWQ 4-bit with MTP head), TP=2, fp8 KV cache, 131072 context, MTP with 3 draft tokens.
- **Reviewer:** Inkling-2-Mini (a community "Unbound" build with the same size and config as the official weights),
  TP=2, BF16 KV cache, 65536 context, DSpark with 7 draft tokens.

| Prompt | What it checks | Qwen decode tok/s | Inkling decode tok/s | Both passed? |
|---|---|---|---|---|
| a_tool | calls two tools correctly in one turn | 145.7 | 310.5 | yes |
| b_code | writes a function that passes 5 unit tests | 117.4 | 194.6 | yes |
| c_math | pipe-and-drain word problem (answer 2 h 36 min) | 130.3 | 194.7 | yes* |
| d_summary | 3-bullet summary of a 2,770-token incident report | 114.0 | 189.8 | yes |
| e_format | exact 4-line output format | 123.9 | 246.5 | yes |
| f_long | ~600-word story | 124.5 | 99.6 | yes |

Time to finish all six prompts, one after another: Qwen about 63 s, Inkling about 24 s.
Qwen "thought" for far longer on the story prompt (6,002 tokens vs 1,021), which is most of that gap.

How to read this:
- It is **six prompts, one run each, one stream at a time**. It shows speed and basic competence, not which model is smarter.
- Decode speed with speculative decoding depends on how predictable the text is, so it moves a lot between prompts.
- *The math answer was graded with a LaTeX-aware pattern because both models wrote the answer in LaTeX.
- An earlier Qwen pass with `max_tokens` 4096 failed the story prompt: its thinking used the whole budget and left no answer. Hence 8192.
- Inkling's very first run after loading (cold) is in `results-summary.json` as `inkling_cold_run1`; the slowest first-token times
  (2.6-3.0 s on a_tool, b_code, d_summary) are warm-up. The table uses the second (warm) run.
- Switching models is not free: with Qwen offline, the whole test took about 8 min 20 s from stopping Qwen to Qwen answering again.
  Cold starts on our cards: Qwen about 3 min, Inkling about 3 min 45 s.
