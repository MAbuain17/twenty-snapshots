"""Check paired replay inputs before calling the frozen scoring code."""

import numpy as np

from .evaluate import paired_block_bootstrap


def checked_bootstrap(baseline, candidate, masks, *, block_s=30.0, dt_s=0.1,
                      n_draws=2000, seed=20261224):
    """Allow different phase counts, but require the same walks and valid instants."""
    if not baseline or set(baseline) != set(candidate) or not set(baseline).issubset(masks):
        raise ValueError("Paired comparisons require identical walks and a mask for each")
    if not (np.isfinite(block_s) and np.isfinite(dt_s) and block_s > 0 and dt_s > 0):
        raise ValueError("Block length and sample interval must be finite and positive")
    if not isinstance(n_draws, (int, np.integer)) or n_draws < 1:
        raise ValueError("Expected a positive number of bootstrap draws")
    for walk in baseline:
        valid = np.asarray(masks[walk], dtype=bool)
        if valid.ndim != 1 or not valid.any() or not len(baseline[walk]) or not len(candidate[walk]):
            raise ValueError(f"{walk}: need a valid time grid and runs from both methods")
        for runs in (baseline[walk], candidate[walk]):
            for run in runs:
                errors = np.asarray(run, dtype=float)
                if errors.shape != valid.shape or not np.isfinite(errors[valid]).all():
                    raise ValueError(f"{walk}: every run needs finite errors on the same valid grid")
    return paired_block_bootstrap(baseline, candidate, masks, block_s, dt_s, n_draws, seed)
