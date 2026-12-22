"""Closed-loop load test: python -m trigger.loadtest --url http://127.0.0.1:8000"""
import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from .data import synthetic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--requests", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--shift", type=float, default=0.0, help="inject input drift")
    a = ap.parse_args()
    rows = synthetic(1000, seed=5)[0] + a.shift
    bodies = [json.dumps({"features": [r.tolist()]}).encode() for r in rows]

    def one(i):
        t = time.perf_counter()
        req = urllib.request.Request(a.url + "/predict", bodies[i % len(bodies)])
        try:
            urllib.request.urlopen(req, timeout=10).read()
            return (time.perf_counter() - t) * 1000, False
        except OSError:
            return (time.perf_counter() - t) * 1000, True

    start = time.perf_counter()
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, range(a.requests)))
    ms = sorted(r[0] for r in res)
    print(json.dumps({"requests": len(res), "errors": sum(r[1] for r in res),
                      "rps": round(len(res) / (time.perf_counter() - start)),
                      "p50_ms": round(ms[len(ms) // 2], 2),
                      "p99_ms": round(ms[int(len(ms) * 0.99)], 2)}))


if __name__ == "__main__":
    main()
