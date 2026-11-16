"""NumPy equivalents of the tiny `samplings` package used by MelodyT5."""

from __future__ import annotations

import numpy as np


def top_k_sampling(probs, top_k: int = 0, return_probs: bool = False):
    values = _normalized(probs)
    if 0 < top_k < values.size:
        kept = np.argpartition(values, -top_k)[-top_k:]
        mask = np.zeros_like(values, dtype=bool)
        mask[kept] = True
        values = np.where(mask, values, 0.0)
        values = _normalized(values)
    return values if return_probs else int(np.random.choice(values.size, p=values))


def top_p_sampling(probs, top_p: float = 1.0, return_probs: bool = False):
    values = _normalized(probs)
    if 0.0 < top_p < 1.0:
        order = np.argsort(values)[::-1]
        cumulative = np.cumsum(values[order])
        keep_count = max(1, int(np.searchsorted(cumulative, top_p, side="left")) + 1)
        mask = np.zeros_like(values, dtype=bool)
        mask[order[:keep_count]] = True
        values = np.where(mask, values, 0.0)
        values = _normalized(values)
    return values if return_probs else int(np.random.choice(values.size, p=values))


def temperature_sampling(probs, temperature: float = 1.0, seed: int | None = None):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    values = _normalized(probs)
    logits = np.log(np.clip(values, 1e-12, None)) / temperature
    logits -= logits.max()
    adjusted = _normalized(np.exp(logits))
    return int(np.random.default_rng(seed).choice(adjusted.size, p=adjusted))


def _normalized(probs):
    values = np.asarray(probs, dtype=np.float64).reshape(-1)
    values = np.clip(values, 0.0, None)
    total = values.sum()
    if not np.isfinite(total) or total <= 0:
        return np.full(values.shape, 1.0 / values.size)
    return values / total
