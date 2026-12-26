"""Verify the frozen R38 comparison geometry release before loading either V4 DiT.

The private receipt binds the approved run, trainer, source manifest, held-out
fold, sequence prior, four checkpoints and reports. The latter include the
two fresh base fits used to initialize the inpainting fits. Check once before
generation. A retrain needs its own review and pin, even with the same seed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

_PROJECT = Path(__file__).resolve().parents[2]
_SEAL_SHA256 = "9642aac7116d5f20f3bc79ec29687492c3763bccaadf55892ec13f52e1d8fdc8"


def _pinned_json(path: Path, expected: str) -> dict[str, Any]:
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"unapproved layout lineage record: {path.name}")
    return json.loads(payload)


def _verify_files(folder: Path, pins: dict[str, str]) -> None:
    for name, expected in pins.items():
        path = folder / name
        with path.open("rb") as stream:
            observed = hashlib.file_digest(stream, "sha256").hexdigest()
        if observed != expected:
            raise ValueError(f"layout ancestry mismatch: {path.name}")


def verify_fit(root: Path) -> dict[str, Any]:
    """Check the local ancestry directory and return its exact trained/fit.json.

    This authenticates artifact identity. See the exposure audit before
    interpreting the historical silver-label and template-family dependencies.
    """
    seal = _pinned_json(root / "seal.json", _SEAL_SHA256)
    fit = _pinned_json(root / "trained/fit.json", seal["fit_sha256"])
    data = root / "dataset"
    manifest = _pinned_json(data / "manifest.json", fit["manifest_sha256"])

    # Authenticate metadata first. Only the reviewed receipts can name files,
    # including the private donor bank recorded under its absolute local path.
    _verify_files(root, seal["run_scripts"])
    _verify_files(_PROJECT, seal["training_module"])
    _verify_files(root, fit["outputs"])
    _verify_files(data, manifest["outputs"])
    _verify_files(_PROJECT, manifest["inputs"])
    for stage in fit["stages"]:
        _verify_files(_PROJECT, {stage["input"]: stage["historical_config_sha"]})
    return fit
