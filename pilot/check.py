"""Verify source files and run a training-only radio diagnostic. Python 3.12."""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import h5py
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

BASE = "https://www.iis.fraunhofer.de/content/dam/iis/de/doc/lv/positioning/ipin2025/"
FILES = {"training": 2, "test_1": 3, "test_2": 3, "test_3": 1}
HERE = Path(__file__).resolve().parent


def audit(root):
    expected = json.loads((HERE / "sha256.json").read_text())
    records = {}
    for key, version in FILES.items():
        path = root / (key + ".h5")
        if not path.exists():
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(f"{BASE}{key}%20({version}).h5", tmp)
            if (
                hashlib.file_digest(tmp.open("rb"), "sha256").hexdigest()
                != expected[key]
            ):
                raise ValueError(f"Verify {tmp} against the source before proceeding")
            tmp.replace(path)
        with path.open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == expected[key]
        with h5py.File(path) as f:
            a = f["ds"][:]
        dt = np.diff(a["timestamp"])
        assert np.all(dt > 0) and all(np.isfinite(a[k]).all() for k in a.dtype.names)
        records[key] = dict(
            rows=len(a),
            seconds=round(float(dt.sum()), 2),
            median_ms=round(float(np.median(dt) * 1000), 2),
            max_ms=round(float(dt.max() * 1000), 2),
            zero_cir_pct=np.round(
                100 * (a["cir"] == 0).all(axis=(1, 3)).mean(axis=0), 3
            ).tolist(),
            suspect_quaternions=int(
                (abs(np.linalg.norm(a["quat"], axis=1) - 1) > 0.05).sum()
            ),
        )
    return records


def probe(root):
    # Never open trial files here. No recurrent state or inertial features.
    with h5py.File(root / "training.h5") as f:
        a = f["ds"][:]
    times = a["timestamp"] - a["timestamp"][0]
    grid = np.arange(0, times[-1], 0.5)
    a = a[np.searchsorted(times, grid, side="right") - 1]
    power = (a["cir"] ** 2).sum(axis=1)
    x = np.log1p(1e4 * power).reshape(len(a), -1)
    y = a["reference"]
    errors = np.zeros(len(grid))
    for block in np.array_split(np.arange(len(grid)), 4):
        fit = (grid < grid[block[0]] - 10) | (grid > grid[block[-1]] + 10)
        model = ExtraTreesRegressor(
            n_estimators=64,
            min_samples_leaf=2,
            max_features=0.5,
            random_state=42,
            n_jobs=3,
        )
        model.fit(x[fit], y[fit])
        errors[block] = np.linalg.norm(model.predict(x[block]) - y[block], axis=1)
    return dict(
        n=len(errors),
        median_m=float(np.median(errors)),
        p95_m=float(np.quantile(errors, 0.95)),
        under2_pct=float(100 * np.mean(errors < 2)),
        over5_pct=float(100 * np.mean(errors > 5)),
    )


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
    root.mkdir(exist_ok=True, parents=True)
    result = dict(audit=audit(root), training_only=probe(root))
    print(json.dumps(result, indent=2))
