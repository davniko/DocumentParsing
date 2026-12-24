"""Check the continuation import on a tiny checkpoint with the same optimizer contract."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from document_ocr.hashing import canonical_json_sha256, sha256_file
from scripts import r37_schedulefree_state as parent


def test_wrong_state_is_not_loaded(tmp_path: Path) -> None:
    (tmp_path / "optimizer.pt").write_bytes(b"not the checkpoint")
    with pytest.raises(ValueError, match="SHA-256"):
        parent.restore_parent_optimizer(None, None, tmp_path)


def _small(monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, dict[str, Any]]:
    import torch
    from schedulefree import AdamWScheduleFree

    model = torch.nn.Linear(2, 2)
    optimizer = AdamWScheduleFree(model.parameters(), lr=0.001, warmup_steps=40)
    monkeypatch.setattr(parent, "_ORDER_SHA256", canonical_json_sha256([["weight", "bias"]]))
    optimizer.train()
    for _ in range(parent.STEP):
        for p in model.parameters():
            p.grad = torch.ones_like(p)
        optimizer.step()
    optimizer.eval()
    return optimizer, model, optimizer.state_dict()


def test_restore_correct_eval_state_and_return_to_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch
    from schedulefree import AdamWScheduleFree

    _, model, saved = _small(monkeypatch)
    target = tmp_path / "optimizer.pt"
    torch.save(saved, target)
    monkeypatch.setattr(parent, "OPTIMIZER_SHA256", sha256_file(target))
    dest = AdamWScheduleFree(model.parameters(), lr=0.001, warmup_steps=40)
    parent.restore_parent_optimizer(dest, model, tmp_path)
    assert dest.param_groups[0]["k"] == parent.STEP
    assert not dest.param_groups[0]["train_mode"]
    x = model.weight.detach().clone()
    dest.train()
    torch.testing.assert_close(model.weight, torch.lerp(x, saved["state"][0]["z"], 0.1))
    dest.eval()
    torch.testing.assert_close(model.weight, x)
    dest.train()
    dest.step()
    assert dest.param_groups[0]["k"] == parent.STEP + 1


@pytest.mark.parametrize(
    "damage", ["order", "missing", "mode", "id", "group", "shape", "variance", "bad_z"]
)
def test_state_validation_rejects_mismapping(monkeypatch: pytest.MonkeyPatch, damage: str) -> None:
    optimizer, model, saved = _small(monkeypatch)
    group = saved["param_groups"][0]
    state = saved["state"][0]
    if damage == "order":
        optimizer.param_groups[0]["params"].reverse()
    elif damage == "missing":
        del saved["state"][1]
    elif damage == "mode":
        group["train_mode"] = True
    elif damage == "id":
        group["params"].reverse()
    elif damage == "group":
        group["warmup_steps"] = 2
    elif damage == "shape":
        state["z"] = state["z"][:1]
    elif damage == "variance":
        state["exp_avg_sq"].fill_(-1)
    else:
        state["z"].fill_(float("nan"))
    with pytest.raises(ValueError):
        parent._validate(optimizer, model, saved)
