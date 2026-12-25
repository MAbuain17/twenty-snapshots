"""Stage 04b: freeze calibrated tracker, baselines, models, feature order, and SHA-256 manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import platform
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from twenty.policies import FEATURE_NAMES, MOTION_FEATURE_INDICES, RADIO_FEATURE_INDICES


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--dev-dir", type=Path, default=Path("runs/dev"))
    parser.add_argument("--out", type=Path, default=Path("runs/locked"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cal_blob = pickle.loads((args.dev_dir / "dev_calibration.pkl").read_bytes())
    base_dev = json.loads((args.dev_dir / "baselines_dev.json").read_text(encoding="utf-8"))
    learned_dev = json.loads((args.dev_dir / "learned_dev.json").read_text(encoding="utf-8"))
    model_blob = pickle.loads((args.dev_dir / "learned_models.pkl").read_bytes())

    args.out.mkdir(parents=True, exist_ok=True)
    bundle_path = args.out / "frozen_bundle.pkl"
    radio_masked = bool(cfg["radio"]["masked"])
    bundle = {
        "config": cfg,
        "train_centroid": cal_blob["train_centroid"],
        "motion_params": cal_blob["motion_params"],
        "filter_params": cal_blob["filter_params"],
        "radio_masked": radio_masked,
        "banks_primary": cal_blob.get("banks_primary", cal_blob["banks_masked"] if radio_masked else cal_blob["banks_unmasked"]),
        "calibrator_primary": cal_blob.get("calibrator_primary", cal_blob["calibrator_masked"] if radio_masked else cal_blob["calibrator_unmasked"]),
        "motion_thresholds": {int(k): float(v) for k, v in base_dev["motion_thresholds"].items()},
        "cov_thresholds": {int(k): float(v) for k, v in base_dev["cov_thresholds"].items()},
        "best_periodic": base_dev["best_periodic"],
        "best_motion_percentile": int(base_dev["best_motion_percentile"]),
        "best_cov_percentile": int(base_dev["best_cov_percentile"]),
        "best_heuristic": base_dev["best_heuristic"],
        "strongest_baseline": base_dev["strongest_baseline"],
        "models": model_blob["models"],
        "selected_lambda": float(learned_dev["selected_lambda"]),
        "feature_names": list(FEATURE_NAMES),
        "motion_feature_indices": list(MOTION_FEATURE_INDICES),
        "radio_feature_indices": list(RADIO_FEATURE_INDICES),
    }
    tmp = bundle_path.with_suffix(".pkl.tmp")
    with tmp.open("wb") as fh:
        pickle.dump(bundle, fh, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(bundle_path)

    # Hash core source files, config, and frozen bundle
    src_files = sorted(Path("src/twenty").glob("*.py"))
    src_hashes = {str(p): _sha256(p) for p in src_files}
    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "python": platform.python_version(),
        "seed": int(cfg["seed"]),
        "bootstrap_seed": int(cfg["bootstrap_seed"]),
        "bootstrap_draws": int(cfg["bootstrap_draws"]),
        "random_policy_seeds": list(cfg["random_policy_seeds"]),
        "block_offsets_s": list(cfg["clock"]["block_offsets_s"]),
        "budgets": cfg["budgets"],
        "feature_names": list(FEATURE_NAMES),
        "motion_feature_indices": list(MOTION_FEATURE_INDICES),
        "radio_feature_indices": list(RADIO_FEATURE_INDICES),
        "best_periodic": base_dev["best_periodic"],
        "best_motion_percentile": int(base_dev["best_motion_percentile"]),
        "best_cov_percentile": int(base_dev["best_cov_percentile"]),
        "best_heuristic": base_dev["best_heuristic"],
        "strongest_baseline": base_dev["strongest_baseline"],
        "selected_lambda": float(learned_dev["selected_lambda"]),
        "motion_params": cal_blob["motion_params"].to_dict(),
        "filter_params": cal_blob["filter_params"].to_dict(),
        "motion_thresholds": base_dev["motion_thresholds"],
        "cov_thresholds": base_dev["cov_thresholds"],
        "config_sha256": _sha256(args.config),
        "frozen_bundle_sha256": _sha256(bundle_path),
        "source_sha256": src_hashes,
        "test_outcomes_inspected_before_freeze": False,
    }
    manifest_path = args.out / "manifest.json"
    tmp_m = manifest_path.with_suffix(".json.tmp")
    tmp_m.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp_m.replace(manifest_path)

    print(f"[Freeze] Locked manifest written to {manifest_path}")
    print(f"  strongest_baseline={manifest['strongest_baseline']} | selected_lambda={manifest['selected_lambda']:.4f}")
    print(f"  frozen_bundle_sha256={manifest['frozen_bundle_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
