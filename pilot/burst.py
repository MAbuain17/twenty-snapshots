"""Compare single profiles and causal 200 ms averages using identical folds."""

import sys
import json
from pathlib import Path
import numpy as np
import h5py
from sklearn.neighbors import KNeighborsRegressor


def compare(root):
    with h5py.File(root / "training.h5") as f:
        a = f["ds"][:]
    t = a["timestamp"] - a["timestamp"][0]
    grid = np.arange(0.5, t[-1], 0.5)
    idx = np.searchsorted(t, grid, side="right") - 1
    power = (a["cir"] ** 2).sum(axis=1)
    y = a["reference"][idx]
    out = {}
    for length in [1, 5, 10, 20]:
        avg = power[idx[:, None] - np.arange(length)].mean(axis=1)
        x = np.sqrt(avg).reshape(len(y), -1)
        errors = np.zeros(len(y))
        for block in np.array_split(np.arange(len(grid)), 4):
            fit = (grid < grid[block[0]] - 10) | (grid > grid[block[-1]] + 10)
            m = KNeighborsRegressor(
                n_neighbors=5, weights="distance", algorithm="brute"
            ).fit(x[fit], y[fit])
            errors[block] = np.linalg.norm(m.predict(x[block]) - y[block], axis=1)
        out[length] = dict(
            n=len(errors),
            median_m=float(np.median(errors)),
            p95_m=float(np.quantile(errors, 0.95)),
            over5_pct=float(100 * np.mean(errors > 5)),
        )
    return out


if __name__ == "__main__":
    print(
        json.dumps(
            compare(Path(sys.argv[1] if len(sys.argv) > 1 else "data")), indent=2
        )
    )
