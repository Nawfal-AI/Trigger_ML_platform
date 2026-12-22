"""Population Stability Index on standardised inputs."""
import numpy as np


def reference(x, bins=10):
    edges = np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1], axis=0).T
    return edges, _shares(x, edges)


def _shares(x, edges):
    bins = edges.shape[1] + 1
    out = np.array([np.bincount(np.searchsorted(e, x[:, i]), minlength=bins)
                    for i, e in enumerate(edges)]) / len(x)
    return np.clip(out, 1e-4, None)


def psi(ref, x):
    edges, expected = ref
    actual = _shares(x, edges)
    return float(((actual - expected) * np.log(actual / expected)).sum(1).max())
