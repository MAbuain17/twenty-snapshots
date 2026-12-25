"""Build SHA256SUMS and package the local deliverable ZIP excluding raw data and caches."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import zipfile
from pathlib import Path

EXCLUDE_DIRS = {"data", ".venv", ".git", "__pycache__", ".pytest_cache", "build", "dist"}
EXCLUDE_SUFFIXES = {".h5", ".hdf5", ".part", ".pyc", ".pyo", ".zip", ".mp4"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _should_include(rel: Path) -> bool:
    if any(part in EXCLUDE_DIRS for part in rel.parts):
        return False
    if rel.name.endswith(".egg-info") or any(part.endswith(".egg-info") for part in rel.parts):
        return False
    if rel.suffix.lower() in EXCLUDE_SUFFIXES:
        return False
    # Exclude heavy intermediate dev pickles/gz except compact locked metadata and results
    if rel.parts[:2] == ("runs", "dev") and rel.suffix in {".pkl", ".npz", ".gz"}:
        return False
    if rel.parts[:2] == ("runs", "locked") and (rel.name == "frozen_bundle.pkl" or rel.name.startswith("part_")):
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--zip-out", type=Path, default=Path("../Twenty-Snapshots-Project.zip"))
    parser.add_argument("--mp4-out", type=Path, default=Path("../Twenty-Snapshots-Replay.mp4"))
    args = parser.parse_args()

    root = args.root.resolve()
    files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and _should_include(p.relative_to(root)) and p.name != "SHA256SUMS"
    )

    sums_lines = [f"{_sha256(p)}  {p.relative_to(root).as_posix()}" for p in files]
    sums_path = root / "SHA256SUMS"
    sums_path.write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
    files.append(sums_path)

    zip_path = args.zip_out.resolve()
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in files:
            arcname = f"twenty-snapshots/{p.relative_to(root).as_posix()}"
            zf.write(p, arcname=arcname)

    src_mp4 = root / "docs" / "video" / "replay.mp4"
    mp4_copied = False
    if src_mp4.exists():
        shutil.copy2(src_mp4, args.mp4_out.resolve())
        mp4_copied = True

    print(f"[Package] Wrote {len(files)} files to {zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB)")
    print(f"[Package] SHA256SUMS entries: {len(sums_lines)}")
    if mp4_copied:
        dst = args.mp4_out.resolve()
        print(f"[Package] Copied standalone MP4 to {dst} ({dst.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
