"""Local HTTP server for the fine-tuned policy, with micro-batching so that several simulators can share one GPU.

    python -m g1_office_vln_vla.vla_policy.serve --adapter runs/lora0 --port 8011

The simulators (which may live in another Python environment, e.g. Habitat) call it through RemotePolicy in client.py.
"""

from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from g1_office_vln_vla.vla_policy.modeling import DEFAULT_MODEL, encode, load_model, load_processor


class Batcher(threading.Thread):
    def __init__(self, model, proc, max_batch: int = 16, wait_ms: float = 60.0) -> None:
        super().__init__(daemon=True)
        self.model, self.proc, self.max, self.wait = model, proc, max_batch, wait_ms / 1000
        self.q: queue.Queue = queue.Queue()
        self.calls, self.batches, self.busy_s = 0, 0, 0.0

    def ask(self, messages, prefix: str = "") -> str:
        slot = {"messages": messages, "prefix": prefix, "done": threading.Event()}
        self.q.put(slot)
        slot["done"].wait(120)
        if "text" not in slot:
            raise RuntimeError(slot.get("error", "timeout"))
        return slot["text"]

    def run(self) -> None:
        while True:
            batch = [self.q.get()]
            end = time.time() + self.wait
            while len(batch) < self.max and time.time() < end:
                try:
                    batch.append(self.q.get(timeout=max(0.0, end - time.time())))
                except queue.Empty:
                    break
            t = time.time()
            try:
                enc = encode(self.proc, [(b["messages"], False) for b in batch], False, [b["prefix"] for b in batch]).to(self.model.device)
                with torch.inference_mode():
                    out = self.model.generate(**enc, max_new_tokens=14, do_sample=False)
                for b, s in zip(batch, self.proc.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
                    b["text"] = b["prefix"] + s.strip()
            except Exception as e:                                       # report to the caller instead of hanging it
                for b in batch:
                    b["error"] = f"{type(e).__name__}: {e}"
            self.calls += len(batch); self.batches += 1; self.busy_s += time.time() - t
            for b in batch:
                b["done"].set()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter")
    ap.add_argument("--port", type=int, default=8011)
    ap.add_argument("--no-4bit", action="store_true")
    a = ap.parse_args()
    proc = load_processor(a.model)
    model = load_model(a.model, a.adapter, not a.no_4bit).eval()
    if a.adapter and a.no_4bit:
        model = model.merge_and_unload()                                 # no LoRA branch to compute at inference
    model.config.use_cache = True
    batcher = Batcher(model, proc)
    batcher.start()

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(200, dict(ok=True, adapter=a.adapter, calls=batcher.calls, ms_per_call=round(1000 * batcher.busy_s / max(1, batcher.calls), 1),
                                 mean_batch=round(batcher.calls / max(1, batcher.batches), 1)))

        def do_POST(self):
            msg = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                self._send(200, dict(text=batcher.ask(msg["messages"], msg.get("prefix", ""))))
            except RuntimeError as e:
                self._send(500, dict(error=str(e)))

        def log_message(self, *args):
            pass
    print("policy server ready", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
