#!/usr/bin/env python3
"""Single-stream speed benchmark for the local vLLM server (stdlib only).

Runs a fixed set of prompts at temperature 0 with exactly N output tokens
(min_tokens = max_tokens), streaming, and reports time-to-first-token and
decode tokens/s per prompt. Usage:
  python3 scripts/bench_speed.py [--url http://127.0.0.1:8000/v1] [--tokens 500] [--repeats 2] [--json out.json]
"""
import argparse, json, statistics, time, urllib.request

PROMPTS = {
    "chat": "I'm planning a weekend trip to Lisbon in late October. Suggest a relaxed two-day itinerary with food, a museum, and a walk by the river, and explain why each stop is worth it.",
    "code": "Write a complete Python module that implements an LRU cache class with get, put, delete and resize methods, type hints, docstrings, and a set of pytest unit tests covering edge cases.",
    "long": "Explain in detail how a modern CPU executes instructions: pipelining, branch prediction, out-of-order execution, caches, and speculative execution, including the security issues that came from it.",
}


def model_id(url):
    with urllib.request.urlopen(url + "/models", timeout=10) as r:
        return json.load(r)["data"][0]["id"]


def run(url, model, prompt, tokens):
    body = {
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": tokens, "min_tokens": tokens, "seed": 0,
        "stream": True, "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(url + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); ttft = None; usage = None
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                if ttft is None and (d.get("content") or d.get("reasoning_content") or d.get("reasoning")):
                    ttft = time.perf_counter() - t0
    total = time.perf_counter() - t0
    n = usage["completion_tokens"] if usage else tokens
    return {"ttft_s": ttft, "total_s": total, "tokens": n,
            "decode_tok_s": (n - 1) / (total - ttft) if ttft else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--tokens", type=int, default=500)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--label", default="")
    ap.add_argument("--json")
    a = ap.parse_args()
    model = model_id(a.url)
    run(a.url, model, "Say hi.", 16)  # warm-up
    results = {}
    for name, p in PROMPTS.items():
        rs = [run(a.url, model, p, a.tokens) for _ in range(a.repeats)]
        results[name] = {
            "decode_tok_s": statistics.mean(r["decode_tok_s"] for r in rs),
            "ttft_s": statistics.mean(r["ttft_s"] for r in rs),
            "tokens": rs[0]["tokens"], "runs": rs}
        print(f"{a.label:12} {name:5} decode {results[name]['decode_tok_s']:6.1f} tok/s  ttft {results[name]['ttft_s']*1000:6.0f} ms  ({results[name]['tokens']} tok)")
    overall = statistics.mean(v["decode_tok_s"] for v in results.values())
    print(f"{a.label:12} mean  decode {overall:6.1f} tok/s")
    if a.json:
        json.dump({"label": a.label, "model": model, "tokens": a.tokens, "results": results,
                   "mean_decode_tok_s": overall}, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
