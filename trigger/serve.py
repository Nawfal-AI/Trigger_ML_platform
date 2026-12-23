"""HTTP serving of the production model (standard library only)."""
import json
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from . import drift
from .data import CLASSES, N_FEATURES
from .model import load, softmax
from .quantize import logits_fixed
from .registry import Registry


class Service:
    def __init__(self, registry):
        reg = Registry(registry)
        self.version = reg.production()
        if not self.version:
            raise SystemExit("no production model; run: python -m trigger run")
        self.params = load(reg.model_path(self.version))
        d = np.load(reg.root / self.version / "stats.npz")
        self.mean, self.std = d["mean"], d["std"]
        self.ref = drift.reference(d["x_train"])
        self.window = deque(maxlen=2000)
        self.lock = threading.Lock()
        self.requests = self.errors = 0
        self.seconds = 0.0

    def predict(self, features):
        t = time.perf_counter()
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != N_FEATURES or not 0 < len(x) <= 1024 \
                or not np.isfinite(x).all():
            raise ValueError("expected 1 to 1024 rows of 16 finite numbers")
        x = (x - self.mean) / self.std
        p = softmax(logits_fixed(self.params, x))
        with self.lock:
            self.window.extend(x)
            self.requests += 1
            self.seconds += time.perf_counter() - t
        return {"version": self.version,
                "classes": [CLASSES[i] for i in p.argmax(1)],
                "probabilities": p.round(4).tolist()}

    def metrics(self):
        with self.lock:
            rows = np.array(self.window)
            n, e, s = self.requests, self.errors, self.seconds
        score = drift.psi(self.ref, rows) if len(rows) >= 500 else 0.0
        return (f"trigger_requests_total {n}\ntrigger_errors_total {e}\n"
                f"trigger_predict_seconds_sum {s:.6f}\n"
                f"trigger_predict_seconds_count {n}\n"
                f"trigger_input_psi {score:.4f}\n")


def make_server(service, host="127.0.0.1", port=8000):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, body, kind="application/json"):
            data = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/ready":
                self.reply(200, json.dumps({"version": service.version}))
            elif self.path == "/metrics":
                self.reply(200, service.metrics(), "text/plain")
            else:
                self.reply(404, "{}")

        def do_POST(self):
            if self.path != "/predict":
                return self.reply(404, "{}")
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 1_000_000:
                    raise ValueError("bad body size")
                body = json.loads(self.rfile.read(size))
                self.reply(200, json.dumps(service.predict(body["features"])))
            except (ValueError, KeyError, TypeError) as exc:
                with service.lock:
                    service.errors += 1
                self.reply(400, json.dumps({"error": str(exc)}))

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer((host, port), Handler)
