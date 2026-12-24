"""A dataset and every shard it consumes survive subsequent builder invocations."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
from test_r37_shard_recipe import _SINGLE, FakeBatch, _cli
from test_r37_shard_recipe import batch as batch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_r35_donor_free_dataset as builder

MANIFEST = "dataset-manifest.json"
SHARD = "sft_train_shard_00"
SHARED = ("--keep-shard-binaries", "--shards-dir")


def _snapshot(directory: Path) -> dict[Path, tuple[int, bytes]]:
    return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in directory.rglob("*") if p.is_file()}


@pytest.mark.parametrize("extra", [(), _SINGLE, ("--sft-clean-target", "0")])
def test_fresh_output_cannot_refresh_published_shared_shards(
    tmp_path: Path, batch: FakeBatch, extra: tuple[str, ...]
) -> None:
    shared = tmp_path / "shared"
    _cli(tmp_path, *SHARED, str(shared))
    frozen = _snapshot(tmp_path)
    with pytest.raises(ValueError, match="published receipts"):
        _cli(
            tmp_path,
            *SHARED,
            str(shared),
            "--out-dir",
            str(tmp_path / "fresh"),
            "--force-refresh-shard",
            *extra,
        )
    assert _snapshot(tmp_path) == frozen
    assert len(batch.commands) == 4


def test_verified_shared_shards_can_feed_another_publication(
    tmp_path: Path, batch: FakeBatch
) -> None:
    shared = tmp_path / "shared"
    _cli(tmp_path, *SHARED, str(shared))
    frozen = _snapshot(shared)
    alias = tmp_path / "shared-alias"
    alias.symlink_to(shared, target_is_directory=True)
    fresh = tmp_path / "fresh"
    flags = (*SHARED, str(alias), "--out-dir", str(fresh))
    _cli(tmp_path, *flags, *_SINGLE)
    _cli(tmp_path, *flags)
    _cli(tmp_path, *flags)
    assert len(batch.commands) == 4
    assert _snapshot(shared) == frozen
    original = json.loads((tmp_path / "build" / MANIFEST).read_bytes())
    second = json.loads((fresh / MANIFEST).read_bytes())
    for split in ("sft_train", "rl_train"):
        assert second["files"][split]["sha256"] == original["files"][split]["sha256"]


@pytest.mark.parametrize("damage", ["missing", "changed", "whole_shard", "lost_pin"])
def test_single_shard_never_regenerates_published_evidence(
    tmp_path: Path, batch: FakeBatch, damage: str
) -> None:
    shared = tmp_path / "shared"
    _cli(tmp_path, *SHARED, str(shared))
    root = shared / SHARD
    marker = root / "shard_done.json"
    extra: tuple[str, ...] = ("--out-dir", str(tmp_path / "fresh"))
    if damage == "whole_shard":
        root.rename(shared / "displaced")
    elif damage == "changed":
        marker.write_bytes(b"{}")
    else:
        marker.unlink()
        if damage == "lost_pin":
            # A local publication retains its own independent copy of the marker hash.
            builder._shard_pin(root).unlink()
            extra = ()
    frozen = _snapshot(tmp_path)
    with pytest.raises(ValueError, match="Published shard mismatch"):
        _cli(tmp_path, *SHARED, str(shared), *_SINGLE, *extra)
    assert _snapshot(tmp_path) == frozen
    assert len(batch.commands) == 4


def test_individual_symlink_cannot_bypass_shared_root_protection(
    tmp_path: Path, batch: FakeBatch
) -> None:
    shared = tmp_path / "shared"
    _cli(tmp_path, *SHARED, str(shared))
    (shared / SHARD / "shard_done.json").unlink()
    alias = tmp_path / "alias"
    alias.mkdir()
    (alias / SHARD).symlink_to(shared / SHARD, target_is_directory=True)
    with pytest.raises(ValueError, match="individual shards"):
        _cli(tmp_path, *SHARED, str(alias), *_SINGLE, "--out-dir", str(tmp_path / "fresh"))
    assert len(batch.commands) == 4


def test_publication_interruption_resumes_without_regeneration(
    tmp_path: Path, batch: FakeBatch, monkeypatch: pytest.MonkeyPatch
) -> None:
    shared = tmp_path / "shared"
    with monkeypatch.context() as mp:
        mp.setattr(builder, "atomic_publish_json", Mock(side_effect=OSError("interrupted")))
        with pytest.raises(OSError, match="interrupted"):
            _cli(tmp_path, *SHARED, str(shared))
    assert not (tmp_path / "build" / MANIFEST).exists()
    frozen = _snapshot(shared)
    _cli(tmp_path, *SHARED, str(shared))
    assert (tmp_path / "build" / MANIFEST).is_file()
    assert _snapshot(shared) == frozen
    assert len(batch.commands) == 4


def test_pilot_cannot_replace_production_output(tmp_path: Path, batch: FakeBatch) -> None:
    _cli(tmp_path)
    out = tmp_path / "build"
    frozen = _snapshot(out)
    with pytest.raises(ValueError, match="different dataset"):
        _cli(tmp_path, "--dry-run-from-pilot", str(out / "_shards" / SHARD))
    assert _snapshot(out) == frozen
    assert len(batch.commands) == 4


def test_pilot_preserves_dangling_output_links(tmp_path: Path) -> None:
    link = tmp_path / "rl-donor-free-train.jsonl"
    link.symlink_to(tmp_path / "missing")
    with pytest.raises(ValueError, match="symbolic link"):
        builder.run_dry_run_from_pilot(
            pilot_dir=tmp_path,
            out_dir=tmp_path,
            val_path=tmp_path / "validation",
            sft_clean_target=1,
            rl_clean_target=1,
        )
    assert link.is_symlink()


def test_identical_pilot_resume_preserves_files_and_rejects_conflicts(
    tmp_path: Path, batch: FakeBatch
) -> None:
    _cli(tmp_path, *_SINGLE)
    pilot = tmp_path / "build" / "_shards" / SHARD
    out = tmp_path / "pilot"
    flags = ("--out-dir", str(out), "--dry-run-from-pilot", str(pilot))
    _cli(tmp_path, *flags)
    frozen = _snapshot(out)
    _cli(tmp_path, *flags)
    assert _snapshot(out) == frozen
    changed = out / "rl-donor-free-train.jsonl"
    changed.write_bytes(b"prior data\n")
    tampered = _snapshot(out)
    with pytest.raises(ValueError, match="Publication mismatch"):
        _cli(tmp_path, *flags)
    assert _snapshot(out) == tampered
    (out / MANIFEST).unlink()
    with pytest.raises(ValueError, match="Publication mismatch"):
        _cli(tmp_path, *flags)
    assert changed.read_bytes() == b"prior data\n"
    assert len(batch.commands) == 2


@pytest.mark.parametrize("flag", [_SINGLE, ("--force-refresh-shard",), ("--emit-sft-config", "x")])
def test_pilot_rejects_incompatible_production_actions(
    tmp_path: Path, batch: FakeBatch, flag: tuple[str, ...]
) -> None:
    with pytest.raises(SystemExit) as exc:
        _cli(tmp_path, "--dry-run-from-pilot", str(tmp_path), *flag)
    assert exc.value.code == 2
    assert not batch.commands


@pytest.mark.parametrize(("sft", "rl"), [(-1, 2), (1, -1), (0, 0)])
def test_invalid_pilot_target_fails_before_io(tmp_path: Path, sft: int, rl: int) -> None:
    with pytest.raises(ValueError, match="Dry-run targets"):
        builder.run_dry_run_from_pilot(
            pilot_dir=tmp_path,
            out_dir=tmp_path,
            val_path=tmp_path / "missing",
            sft_clean_target=sft,
            rl_clean_target=rl,
        )
