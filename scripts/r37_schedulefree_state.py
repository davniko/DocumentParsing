"""Restore only the optimizer paired with the pinned v3+ step-65 evaluation weights."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

from document_ocr.atomic import read_regular_file_bytes
from document_ocr.hashing import canonical_json_sha256, sha256_bytes

OPTIMIZER_SHA256 = "bc70bc7e9abc65626e321dab3805028957037fdf55de26cce99dd1d27f9811e8"
# The optimizer stores positional IDs. Reconstructed independently using the
# original SpatialOptimizerMixin order and Trainer decay-name selection.
_ORDER_SHA256 = "c2a8574ad250bfad888d667464b8f478e4ebdc9d4fac2c483b222d3185d7e5b5"
STEP = 65


def _validate(optimizer: Any, model: Any, saved: dict[str, Any]) -> None:
    import torch

    names = {id(p): n for n, p in model.named_parameters() if p.requires_grad}
    order = [[names[id(p)] for p in group["params"]] for group in optimizer.param_groups]
    if len(names) != sum(map(len, order)) or canonical_json_sha256(order) != _ORDER_SHA256:
        raise ValueError("Optimizer parameter order differs from the step-65 parent")
    if set(saved) != {"state", "param_groups"} or set(saved["state"]) != set(range(len(names))):
        raise ValueError("Incomplete optimizer inventory")
    pos = 0
    for live, previous in zip(optimizer.param_groups, saved["param_groups"], strict=True):
        if (
            previous["k"] != STEP
            or previous["train_mode"] is not False
            or previous["lr_max"] != live["lr"]
            or previous["scheduled_lr"] != live["lr"]
            or previous["weight_sum"] <= 0
            or any(
                live[k] != previous[k]
                for k in (
                    "lr",
                    "weight_decay",
                    "betas",
                    "eps",
                    "r",
                    "warmup_steps",
                    "foreach",
                    "weight_lr_power",
                )
            )
        ):
            raise ValueError("Parent schedule-free optimizer configuration differs")
        for p, index in zip(live["params"], previous["params"], strict=True):
            state = saved["state"][index]
            if index != pos or set(state) != {"z", "exp_avg_sq"}:
                raise ValueError("Optimizer IDs or moment inventory changed")
            if any(
                t.dtype != p.dtype or t.shape != p.shape or not torch.isfinite(t).all()
                for t in state.values()
            ) or torch.any(state["exp_avg_sq"] < 0):
                raise ValueError("Incompatible or invalid optimizer tensor")
            pos += 1


def restore_parent_optimizer(optimizer: Any, model: Any, parent: Path) -> None:
    """Load at x (evaluation weights). Caller then transitions once to training y."""
    import torch

    payload = read_regular_file_bytes(parent / "optimizer.pt")
    if sha256_bytes(payload) != OPTIMIZER_SHA256:
        raise ValueError("Unexpected step-65 optimizer SHA-256")
    saved = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    del payload
    _validate(optimizer, model, saved)
    optimizer.load_state_dict(saved)
    if any(g["k"] != STEP or g["train_mode"] is not False for g in optimizer.param_groups):
        raise ValueError("Failed to restore the parent evaluation state")
