"""data -> train -> evaluate -> quantise -> C++ parity -> register -> gate."""
import json
from pathlib import Path

import numpy as np

from . import cpp_emit, data, model
from .metrics import evaluate
from .quantize import logits_fixed
from .registry import Registry

SCAN = [(8, 4), (10, 4), (12, 5), (16, 6), (18, 8)]


def run(source="synthetic", epochs=15, out="artifacts", registry="registry",
        weights=None, seed=0):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    d = data.prepare(source, seed, out / "data.npz")
    params = model.load(weights) if weights else model.train(
        d["x_train"], d["y_train"], epochs, seed=seed)
    model.save(params, out / "model.npz")
    # Precision is chosen on validation; test is used for the reported figures.
    scan = [{"width": w, "integer": i, **evaluate(
        logits_fixed(params, d["x_val"], w, i), d["y_val"])} for w, i in SCAN]
    meta = {
        "source": source, "epochs": None if weights else epochs, "seed": seed,
        "external_weights": bool(weights),
        "float": evaluate(model.forward(params, d["x_test"]), d["y_test"]),
        "fixed": evaluate(logits_fixed(params, d["x_test"]), d["y_test"]),
        "precision_scan_validation": scan,
        "cpp": cpp_emit.verify(params, d["x_test"][:2000], out),
    }
    reg = Registry(registry)
    version = reg.register(out / "model.npz", meta)
    # Each version keeps its own input statistics, so a later run cannot change them.
    np.savez(reg.root / version / "stats.npz", mean=d["mean"], std=d["std"],
             x_train=d["x_train"][:20000])
    failures = reg.promote(version)
    report = {"version": version, "promoted": not failures, "failures": failures, **meta}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report
