"""Trigger-style metrics."""
import numpy as np

from .data import SIGNAL
from .model import softmax


def evaluate(logits, y, background_accept=0.10):
    """Signal efficiency at a fixed background acceptance (a rate budget)."""
    score = softmax(np.asarray(logits, dtype=np.float64))[:, SIGNAL].sum(1)
    is_signal = np.isin(y, SIGNAL)
    cut = np.quantile(score[~is_signal], 1 - background_accept)
    return {
        "accuracy": float((logits.argmax(1) == y).mean()),
        "signal_efficiency": float((score[is_signal] > cut).mean()),
        "background_acceptance": float((score[~is_signal] > cut).mean()),
    }
