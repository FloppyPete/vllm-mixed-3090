#!/usr/bin/env python3
"""Second-model review over a folder of text logs. Stdlib only. Read-only on the logs.

Talks ONLY to a local OpenAI-compatible vLLM endpoint (default http://127.0.0.1:8000/v1) and refuses any
non-loopback URL unless you set ALLOW_REMOTE=1. Nothing is sent anywhere else.

Two phases per chunk, which worked better for us than asking for JSON straight away:
  1. ANALYSIS: the reviewer reads the log and thinks out loud (no final list yet).
  2. WRITE-UP: the reviewer returns ONLY a JSON object {"findings": [...]}.
Every finding must quote the log verbatim. Quotes are checked against the text; a finding whose quote
does not appear in the log is dropped (this removes most invented evidence).

Usage:
  review_logs.py --logs /path/to/logs --out /path/to/findings [--model NAME] [--url URL]
Env: REVIEW_BASE_URL, REVIEW_MODEL, REVIEW_CHUNK_CHARS (default 60000), REVIEW_MAX_FILES (default 50)
Exit code: 0 = review finished (even with zero findings), 1 = could not reach/complete the review.
"""
import argparse, json, os, re, sys, time, urllib.parse, urllib.request
from pathlib import Path

ANALYSIS_PROMPT = (
    "You are reviewing a raw log from a local AI assistant. Read it carefully. Look for (a) things in the "
    "assistant's setup that could be improved (tools, routing, prompts, settings) and (b) mistakes the main "
    "model made: things it missed, invented, or handled poorly. Do not propose or make edits. "
    "Think first; do not write the final list yet."
)
WRITEUP_PROMPT = (
    'Using your analysis, write ONLY a JSON object with a "findings" array. Each finding has: '
    'kind ("setup" or "model_mistake"), title, summary, score (1-5), and evidence: an array of '
    '{"quote": "<span copied verbatim from the log>"}. Quotes must appear verbatim in the log. '
    'If you have nothing solid, return {"findings": []}. No markdown, no commentary, JSON only.'
)


def base_url(arg):
    url = (arg or os.environ.get("REVIEW_BASE_URL") or "http://127.0.0.1:8000/v1").rstrip("/")
    host = urllib.parse.urlparse(url).hostname
    if host not in ("127.0.0.1", "localhost", "::1") and os.environ.get("ALLOW_REMOTE") != "1":
        sys.exit(f"refusing non-loopback endpoint {host!r} (set ALLOW_REMOTE=1 if you really mean it)")
    return url


def post(url, payload, timeout=1800):
    req = urllib.request.Request(url + "/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)["choices"][0]["message"]


def chunks(text, size):
    for i in range(0, len(text), size):
        yield text[i:i + size]


def review_chunk(url, model, name, text):
    sys_msg = {"role": "system", "content": ANALYSIS_PROMPT}
    log_msg = {"role": "user", "content": f"LOG FILE: {name}\n\n{text}"}
    a = post(url, {"model": model, "messages": [sys_msg, log_msg], "temperature": 0.6, "max_tokens": 8192})
    analysis = a.get("content") or a.get("reasoning_content") or ""
    msgs = [sys_msg, log_msg, {"role": "assistant", "content": analysis}, {"role": "user", "content": WRITEUP_PROMPT}]
    w = post(url, {"model": model, "messages": msgs, "temperature": 0.2, "max_tokens": 4096})
    raw = (w.get("content") or "").strip()
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        findings = json.loads(m.group(0)).get("findings", []) if m else []
    except json.JSONDecodeError:
        return [], "writeup was not valid JSON"
    kept, dropped = [], 0
    for f in findings:
        quotes = [e.get("quote", "") for e in f.get("evidence", []) if isinstance(e, dict)]
        if quotes and all(q and q in text for q in quotes):
            f["source_file"] = name
            kept.append(f)
        else:
            dropped += 1
    return kept, f"{len(kept)} kept, {dropped} dropped (quote not found in log)"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", required=True, help="folder of *.log / *.txt / *.jsonl files (read-only)")
    ap.add_argument("--out", required=True, help="folder to write findings-<timestamp>.json into")
    ap.add_argument("--model", default=os.environ.get("REVIEW_MODEL", "thinkingmachines/Inkling-2-Mini"))
    ap.add_argument("--url", default=None)
    a = ap.parse_args()
    url = base_url(a.url)
    size = int(os.environ.get("REVIEW_CHUNK_CHARS", "60000"))
    max_files = int(os.environ.get("REVIEW_MAX_FILES", "50"))
    files = sorted(p for p in Path(a.logs).rglob("*") if p.is_file() and p.suffix in (".log", ".txt", ".jsonl"))
    files = files[-max_files:]
    if not files:
        print("no log files found; nothing to review", file=sys.stderr)
        return 1
    all_findings, problems = [], []
    for p in files:
        text = p.read_text(errors="replace")
        for i, part in enumerate(chunks(text, size)):
            label = f"{p.name}#{i}"
            try:
                found, note = review_chunk(url, a.model, label, part)
                all_findings += found
                print(f"{label}: {note}", flush=True)
            except Exception as exc:  # network error, timeout, bad response
                problems.append(f"{label}: {exc.__class__.__name__}: {exc}")
                print(f"{label}: FAILED {exc}", file=sys.stderr, flush=True)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dest = out / f"findings-{time.strftime('%Y%m%d-%H%M%S')}.json"
    dest.write_text(json.dumps({"model": a.model, "files": [str(p.name) for p in files],
                                "findings": all_findings, "problems": problems}, indent=1))
    print(f"wrote {dest} ({len(all_findings)} findings, {len(problems)} problems)")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
