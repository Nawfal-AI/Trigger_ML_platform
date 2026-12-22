"""Bit-exact fixed-point inference, like ap_fixed<W, I> (truncate, saturate)."""
import numpy as np


def frac_bits(width, integer):
    return width - integer


def to_fixed(a, width, integer):
    lim = 1 << (width - 1)
    q = np.floor(np.asarray(a, dtype=np.float64) * (1 << frac_bits(width, integer)))
    return np.clip(q, -lim, lim - 1).astype(np.int64)


def forward_fixed(params, x, width=16, integer=6):
    f = frac_bits(width, integer)
    lim = 1 << (width - 1)
    h = to_fixed(x, width, integer)
    for i, (w, b) in enumerate(params):
        acc = h @ to_fixed(w, width, integer) + (to_fixed(b, width, integer) << f)
        h = np.clip(acc >> f, -lim, lim - 1)
        if i < len(params) - 1:
            h = np.maximum(h, 0)
    return h


def logits_fixed(params, x, width=16, integer=6):
    return forward_fixed(params, x, width, integer) / (1 << frac_bits(width, integer))
