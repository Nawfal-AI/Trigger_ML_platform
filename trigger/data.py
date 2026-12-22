"""Jet data: the public hls4ml LHC jet set (OpenML) or a synthetic stand-in."""
import subprocess
from pathlib import Path

import numpy as np

CLASSES = ["g", "q", "w", "z", "t"]
SIGNAL = [2, 3, 4]  # W, Z, top
N_FEATURES = 16
ROWS = 830000
URL = "https://data.openml.org/datasets/0004/42468/dataset_42468.pq"
CACHE = Path("data_cache/dataset_42468.pq")


def synthetic(n=20000, seed=0):
    """Toy data for tests and CI. It is NOT physics; never quote its scores."""
    centres = np.random.default_rng(123).normal(0, 1.2, (5, N_FEATURES))
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 5, n)
    x = centres[y] + rng.normal(0, 1.6, (n, N_FEATURES))
    x[:, 0] += 0.3 * x[:, 1] * x[:, 2]
    return x.astype(np.float32), y.astype(np.int64)


def download(url=URL, path=CACHE):
    """Fetch the dataset once with curl, resuming after an interrupted transfer."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        subprocess.run(["curl", "-L", "--fail", "--retry", "5", "--retry-all-errors",
                        "-C", "-", "-o", str(part), url], check=True)
        part.rename(path)
    return path


def openml():
    """Read the Parquet copy of OpenML dataset 42468 (hls4ml_lhc_jets_hlf)."""
    import pandas as pd
    frame = pd.read_parquet(download())
    if len(frame) != ROWS:
        raise ValueError(f"expected {ROWS} rows, got {len(frame)}: delete {CACHE} and retry")
    target = frame.pop("class").astype(str).to_numpy()
    features = frame.to_numpy(dtype=np.float32)
    if features.shape[1] != N_FEATURES:
        raise ValueError(f"expected {N_FEATURES} features, got {features.shape[1]}")
    names = sorted(set(target))
    order = {c: next(n for n in names if str(n).lower().lstrip("j_").startswith(c))
             for c in CLASSES}
    y = np.zeros(len(target), dtype=np.int64)
    for i, c in enumerate(CLASSES):
        y[target == order[c]] = i
    return features, y


def prepare(source="synthetic", seed=0, path=None):
    """Split 60/20/20 and standardise with training statistics only."""
    x, y = openml() if source == "openml" else synthetic(seed=seed)
    idx = np.random.default_rng(seed).permutation(len(y))
    a, b = int(0.6 * len(y)), int(0.8 * len(y))
    tr, va, te = idx[:a], idx[a:b], idx[b:]
    mean, std = x[tr].mean(0), x[tr].std(0) + 1e-8
    x = (x - mean) / std
    out = dict(x_train=x[tr], y_train=y[tr], x_val=x[va], y_val=y[va],
               x_test=x[te], y_test=y[te], mean=mean, std=std,
               source=np.array(source))
    if path:
        np.savez_compressed(path, **out)
    return out
