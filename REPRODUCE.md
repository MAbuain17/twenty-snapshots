# Reproducing Twenty Snapshots

## 1. Environment

- Python `3.12` on CPU (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` for deterministic BLAS tie behavior).
- `ffmpeg` (`>= 6.0`) required only for `make demo`.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r pilot/requirements.txt scipy matplotlib pandas pillow pyyaml
python -m pip install --no-build-isolation -e . --no-deps
```

## 2. Dataset Retrieval (Not Bundled)

Raw Fraunhofer IIS IPIN 2025 Track 7 HDF5 recordings are excluded from this repository and archive. Running `make audit` downloads all four files directly from Fraunhofer IIS into `data/` and verifies their SHA-256 digests against `pilot/sha256.json`:

| File | URL | SHA-256 |
| --- | --- | --- |
| `training.h5` | `https://www.iis.fraunhofer.de/content/dam/iis/de/doc/lv/positioning/ipin2025/training%20(2).h5` | `6517482fb92420712203c2b79298299800ef77a40df8e12e8cac518cadca719b` |
| `test_1.h5` | `https://www.iis.fraunhofer.de/content/dam/iis/de/doc/lv/positioning/ipin2025/test_1%20(3).h5` | `fe7d6d9558e055205d1f5e55b27307daa05faafeb8fce70d78a16bb89b7e77b5` |
| `test_2.h5` | `https://www.iis.fraunhofer.de/content/dam/iis/de/doc/lv/positioning/ipin2025/test_2%20(3).h5` | `20a78f0f0cce17576ca7316fa01b2f6e798148c36d9299e093e0c087e52e100c` |
| `test_3.h5` | `https://www.iis.fraunhofer.de/content/dam/iis/de/doc/lv/positioning/ipin2025/test_3%20(1).h5` | `a7d2d4f38527ef8fef786fe1708c64cbcbde721a20efc1085218bdadc7aa9281` |

Dataset license: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

## 3. Pipeline Commands

```sh
# 1. Verify dataset hashes and reproduce the training-only pilot
make pilot

# 2. Run all unit, budget, causality, leakage, and scoring tests
make test

# 3. Calibrate shared tracker (Q1-Q3), select baselines & train HistGBR (Q4 dev only)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 make develop

# 4. Freeze configuration, models, banks, and SHA-256 manifest before testing
make freeze

# 5. Verify manifest hashes and evaluate locked trials (test_1, test_2, separate test_3)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 make evaluate

# 6. Generate 6 showcase PNGs + 6 IEEE 300-DPI figures from locked results
make report

# 7. Render silent 60 s 1080p MP4 replay, preview GIF, and static fallback
make demo
```

To reproduce all locked results, figures, and video from an existing frozen manifest without re-fitting hyperparameters:

```sh
make reproduce
```

## 4. Verifying Archive Integrity

```sh
sha256sum -c SHA256SUMS
```

Every deterministic CSV/JSON output matches on clean rerun (excluding wall-clock `elapsed_s` fields).
