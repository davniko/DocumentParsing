"""Unit tests for formalized SFT-anchored RL task-vector merge utilities."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from safetensors.torch import load_file

from scripts.evaluate_r34_rl_merge import (
    build_merged_tensors,
    compute_slerp_coefficients,
    compute_task_vector_geometry,
    export_merged_checkpoint,
)


def test_slerp_coefficients_preserve_geodesic_radius() -> None:
    """Orthogonal equal-norm task vectors get exact 1/sqrt(2) weights; collinear get 0.5/0.5."""

    a_orth, b_orth = compute_slerp_coefficients(1.0, 1.0, 0.0, t=0.5)
    assert math.isclose(a_orth, math.sqrt(0.5), rel_tol=1e-6)
    assert math.isclose(b_orth, math.sqrt(0.5), rel_tol=1e-6)

    a_col, b_col = compute_slerp_coefficients(1.0, 1.0, 0.999999, t=0.5)
    assert math.isclose(a_col, 0.5, abs_tol=1e-3)
    assert math.isclose(b_col, 0.5, abs_tol=1e-3)

    # Unequal norms with cos=0.25 must yield merged norm == (1-t)*n1 + t*n2 AND equal alphas at t=0.5.
    n1, n2, c = 0.05, 0.03, 0.25
    a_u, b_u = compute_slerp_coefficients(n1, n2, c, t=0.5)
    merged_norm = math.sqrt((a_u * n1) ** 2 + (b_u * n2) ** 2 + 2 * a_u * b_u * n1 * n2 * c)
    assert math.isclose(merged_norm, 0.5 * (n1 + n2), rel_tol=1e-5)
    assert math.isclose(a_u, b_u, rel_tol=1e-6)

    # Legacy unit-SLERP mode still preserves radius when explicitly requested.
    a_leg, b_leg = compute_slerp_coefficients(n1, n2, c, t=0.5, norm_balanced=False)
    leg_norm = math.sqrt((a_leg * n1) ** 2 + (b_leg * n2) ** 2 + 2 * a_leg * b_leg * n1 * n2 * c)
    assert math.isclose(leg_norm, 0.5 * (n1 + n2), rel_tol=1e-5)
    assert b_leg > a_leg  # Unit-SLERP amplifies shorter-norm vector.


def test_geometry_and_export_roundtrip(tmp_path: Path) -> None:
    """Verify LoRA/spatial geometry, BA cross-term error, and standalone sidecar export."""

    a0 = torch.eye(4, 4, dtype=torch.float32)
    b0 = torch.eye(4, 4, dtype=torch.float32)
    sp0 = torch.zeros(4, 4, dtype=torch.float32)

    eps = 1.0 / 1024.0  # Exact in IEEE-754 float32 so (a0 + eps) - a0 has zero rounding drift.
    da1 = torch.full((4, 4), eps)
    db1 = torch.full((4, 4), eps)
    da2 = torch.full((4, 4), eps)
    db2 = torch.full((4, 4), -eps)

    key_a = "base_model.model.model.decoder.layers.0.self_attn.q_proj.lora_A.weight"
    key_b = "base_model.model.model.decoder.layers.0.self_attn.q_proj.lora_B.weight"
    key_sp = "base_model.model.model.encoder.text_model.spatial_encoder.out_proj.weight"

    w0 = {key_a: a0, key_b: b0, key_sp: sp0}
    w1 = {key_a: a0 + da1, key_b: b0 + db1, key_sp: sp0 + torch.ones(4, 4) * 0.01}
    w2 = {key_a: a0 + da2, key_b: b0 + db2, key_sp: sp0 + torch.ones(4, 4) * 0.01}

    geom = compute_task_vector_geometry(w0, w1, w2)
    assert math.isclose(geom.lora_cosine, 0.0, abs_tol=1e-6)
    assert math.isclose(geom.spatial_cosine, 1.0, abs_tol=1e-6)
    assert geom.cross_term_rel_error_pct < 1.0

    merged, norm_l, norm_s = build_merged_tensors(w0, w1, w2, alpha_a=0.7, alpha_b=0.7)
    assert norm_l > 0.0
    assert norm_s > 0.0

    adapter_cfg = tmp_path / "adapter_config.json"
    adapter_cfg.write_text('{"r": 64}\n', encoding="utf-8")
    sp_src = tmp_path / "sft-spatial"
    sp_src.mkdir()
    (sp_src / "spatial_encoder_config.json").write_text('{"hidden_size": 4}\n', encoding="utf-8")

    out_dir = tmp_path / "exported"
    export_merged_checkpoint(
        output_dir=out_dir,
        merged_weights=merged,
        original_dtypes={k: v.dtype for k, v in w0.items()},
        adapter_config_src=adapter_cfg,
        sft_spatial_dir=sp_src,
        report={"ok": True},
    )
    reloaded = load_file(str(out_dir / "adapter_model.safetensors"))
    reloaded_sp = load_file(str(out_dir / "spatial-encoder/spatial_encoder.safetensors"))
    assert torch.allclose(reloaded[key_sp], reloaded_sp["out_proj.weight"])
    assert (out_dir / "merge-report.json").is_file()
