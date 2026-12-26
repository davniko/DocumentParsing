"""The release guard must reject a substituted model before any checkpoint is loaded."""

import hashlib
import json
from pathlib import Path

import pytest

from scripts.r38_baseline import ancestry


def _pin(path: Path, content: object) -> str:
    payload = json.dumps(content).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


@pytest.fixture
def release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    project = tmp_path / "project"
    root = tmp_path / "ancestry"
    monkeypatch.setattr(ancestry, "_PROJECT", project)
    bank = tmp_path / "bank.jsonl"
    manifest = {
        "inputs": {
            "splits.jsonl": _pin(project / "splits.jsonl", "split"),
            str(bank): _pin(bank, "bank"),
        },
        "outputs": {
            "membership.jsonl": _pin(root / "dataset/membership.jsonl", "train"),
            "prior.json": _pin(root / "dataset/prior.json", "prior"),
        },
    }
    fit = {
        "manifest_sha256": _pin(root / "dataset/manifest.json", manifest),
        "outputs": {
            f"{phase}/{kind}.pt": _pin(root / phase / f"{kind}.pt", [phase, kind])
            for phase in ("base", "trained")
            for kind in ("cover", "continuation")
        },
        "stages": [
            {
                "input": "historical.json",
                "historical_config_sha": _pin(project / "historical.json", "recipe"),
            }
        ],
    }
    seal = {
        "fit_sha256": _pin(root / "trained/fit.json", fit),
        "run_scripts": {"train.py": _pin(root / "train.py", "runner")},
        "training_module": {"flow.py": _pin(project / "flow.py", "model")},
    }
    monkeypatch.setattr(ancestry, "_SEAL_SHA256", _pin(root / "seal.json", seal))
    return root


def test_verify_fit_preserves_receipt(release: Path) -> None:
    assert ancestry.verify_fit(release) == json.loads((release / "trained/fit.json").read_bytes())


@pytest.mark.parametrize(
    "relative",
    [
        "seal.json",
        "trained/fit.json",
        "dataset/manifest.json",
        "dataset/prior.json",
        "dataset/membership.jsonl",
        "base/cover.pt",
        "base/continuation.pt",
        "trained/cover.pt",
        "trained/continuation.pt",
        "train.py",
        "../project/flow.py",
        "../project/historical.json",
        "../project/splits.jsonl",
        "../bank.jsonl",
    ],
)
def test_verify_fit_rejects_drift(release: Path, relative: str) -> None:
    (release / relative).write_bytes(b"changed")
    with pytest.raises(ValueError, match=r"layout (ancestry|lineage)"):
        ancestry.verify_fit(release)


def test_verify_fit_rejects_resigned_outputs(release: Path) -> None:
    # Updating hashes adjacent to changed weights must not be enough.
    fit_path = release / "trained/fit.json"
    fit = json.loads(fit_path.read_bytes())
    fit["outputs"]["trained/cover.pt"] = _pin(release / "trained/cover.pt", "other")
    seal_path = release / "seal.json"
    seal = json.loads(seal_path.read_bytes())
    seal["fit_sha256"] = _pin(fit_path, fit)
    _pin(seal_path, seal)
    with pytest.raises(ValueError, match=r"record: seal\.json"):
        ancestry.verify_fit(release)


def test_verify_fit_rejects_incomplete_fit(release: Path) -> None:
    (release / "base/continuation.pt").unlink()
    with pytest.raises(FileNotFoundError):
        ancestry.verify_fit(release)
