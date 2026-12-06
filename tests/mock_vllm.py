#!/usr/bin/env python3
"""Tiny fake vLLM endpoint for testing swap_review.sh without a GPU. Serves whatever models the fake
docker (tests/fake_docker) marked as running. Usage: mock_vllm.py <port> <state_dir>"""
import json, sys, glob, os
from http.server import BaseHTTPRequestHandler, HTTPServer
PORT, STATE = int(sys.argv[1]), sys.argv[2]

def served():
    out = []
    for f in glob.glob(os.path.join(STATE, "served_*")):
        out.append(open(f).read().strip())
    return out

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, obj, code=200):
        b = json.dumps(obj).encode(); self.send_response(code)
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        self._send({"data": [{"id": m} for m in served()]})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body["model"] not in served(): return self._send({"error": "no such model"}, 404)
        last = body["messages"][-1]["content"]
        if last.startswith("Using your analysis"):
            content = json.dumps({"findings": [
                {"kind": "setup", "title": "real", "summary": "s", "score": 3, "evidence": [{"quote": "ERROR disk full"}]},
                {"kind": "model_mistake", "title": "invented", "summary": "s", "score": 3, "evidence": [{"quote": "this text is not in the log"}]}]})
        else:
            content = "analysis text"
        self._send({"choices": [{"message": {"role": "assistant", "content": content}}]})
HTTPServer(("127.0.0.1", PORT), H).serve_forever()
