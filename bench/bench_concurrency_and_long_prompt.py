#!/usr/bin/env python3
"""Speed bench for local vLLM (stdlib only). Thinking left at server default (on) for every run.
Each prompt gets a unique nonce prefix so prefix caching can't skew TTFT."""
import argparse, json, statistics, time, urllib.request, random, threading, uuid

URL = "http://127.0.0.1:8000/v1"
DECODE_PROMPT = "Explain in detail how a modern CPU executes instructions: pipelining, branch prediction, out-of-order execution, caches, and speculative execution, including the security issues that came from it."
WORDS = ("river mountain engine signal garden copper winter library harbor violet circuit lantern meadow orbit "
         "canyon pepper marble thunder falcon velvet compass glacier ember saddle quartz tunnel willow anchor").split()

def model_id():
    with urllib.request.urlopen(URL + "/models", timeout=10) as r:
        return json.load(r)["data"][0]["id"]

def filler(n_tokens, seed):
    rnd = random.Random(seed)
    # ~1.3 tokens per word roughly; numbered sentences
    out = []; i = 0
    while len(out) < int(n_tokens / 1.35):
        i += 1
        out += [f"{i}."] + [rnd.choice(WORDS) for _ in range(11)]
    return " ".join(out)

def run(model, prompt, tokens, min_tokens=True):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "max_tokens": tokens, "seed": 0,
            "stream": True, "stream_options": {"include_usage": True}}
    if min_tokens: body["min_tokens"] = tokens
    req = urllib.request.Request(URL + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter(); ttft = None; usage = None
    with urllib.request.urlopen(req, timeout=1800) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]": continue
            ev = json.loads(line[5:])
            if ev.get("usage"): usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                if ttft is None and (d.get("content") or d.get("reasoning_content") or d.get("reasoning")):
                    ttft = time.perf_counter() - t0
    total = time.perf_counter() - t0
    n = usage["completion_tokens"] if usage else tokens
    return {"ttft_s": round(ttft, 3) if ttft else None, "total_s": round(total, 3), "completion_tokens": n,
            "prompt_tokens": usage["prompt_tokens"] if usage else None,
            "decode_tok_s": round((n - 1) / (total - ttft), 2) if ttft else None}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--long-tokens", type=int, nargs="*", default=[30000])
    ap.add_argument("--json")
    a = ap.parse_args()
    m = model_id(); R = {"label": a.label, "model": m, "thinking": "server default (on, qwen3 reasoning parser)",
                         "time": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    run(m, "Say hi.", 16, False)
    dec = [run(m, f"[{uuid.uuid4().hex}] " + DECODE_PROMPT, 500) for _ in range(3)]
    R["decode_500"] = dec; R["decode_median_tok_s"] = statistics.median(x["decode_tok_s"] for x in dec)
    print("decode", R["decode_median_tok_s"], flush=True)
    sh = [run(m, f"[{uuid.uuid4().hex}] Say hi in one word.", 8, False) for _ in range(3)]
    R["ttft_short"] = sh; R["ttft_short_median_s"] = statistics.median(x["ttft_s"] for x in sh)
    print("ttft short", R["ttft_short_median_s"], flush=True)
    R["long"] = []
    for L in a.long_tokens:
        p = f"[{uuid.uuid4().hex}] Read the numbered word list below, then answer: what is the first word of sentence 3?\n\n" + filler(L, L)
        try:
            r = run(m, p, 64, False); r["target"] = L
        except Exception as e:
            r = {"target": L, "error": repr(e)}
        R["long"].append(r); print("long", r, flush=True)
    res = [None] * 4
    def w(i): res[i] = run(m, f"[{uuid.uuid4().hex}] " + DECODE_PROMPT, 500)
    t0 = time.perf_counter(); th = [threading.Thread(target=w, args=(i,)) for i in range(4)]
    [t.start() for t in th]; [t.join() for t in th]; wall = time.perf_counter() - t0
    R["concurrent4"] = {"runs": res, "wall_s": round(wall, 2),
                        "aggregate_tok_s": round(sum(x["completion_tokens"] for x in res) / wall, 2),
                        "per_stream_median_tok_s": statistics.median(x["decode_tok_s"] for x in res)}
    print("conc4", R["concurrent4"]["aggregate_tok_s"], flush=True)
    if a.json: json.dump(R, open(a.json, "w"), indent=2)

if __name__ == "__main__": main()
