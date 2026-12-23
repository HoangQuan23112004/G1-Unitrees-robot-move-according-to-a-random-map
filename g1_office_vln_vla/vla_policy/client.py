"""Client side of serve.py. Standard library only, so it also runs in the Habitat environment (Python 3.9)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request


class RemotePolicy:
    def __init__(self, url: str = "http://127.0.0.1:8011", timeout: float = 120.0) -> None:
        self.url, self.timeout = url, timeout

    def __call__(self, messages, prefix: str = "") -> str:
        req = urllib.request.Request(self.url, json.dumps(dict(messages=messages, prefix=prefix)).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())["text"]

    def status(self) -> dict:
        with urllib.request.urlopen(self.url, timeout=5) as r:
            return json.loads(r.read())

    def wait_ready(self, seconds: float = 900.0) -> "RemotePolicy":
        end = time.time() + seconds
        while time.time() < end:
            try:
                self.status()
                return self
            except (urllib.error.URLError, OSError):
                time.sleep(2)
        raise TimeoutError(f"no policy server at {self.url}")
