"""Regression tests for the observed table constraints and latent flow endpoints."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from document_ocr.synthesis.flow_v8.compiler import load_compiled_v8_split
from document_ocr.synthesis.flow_v8.flow_model import (
    SubtreeFlowDiTConfig,
    SubtreeGuillotineFlowDiT,
    compute_flow_v8_losses,
)
from document_ocr.synthesis.flow_v8.grammar import (
    DecodedTopology,
    decode_tokens_to_topology,
    encode_record_to_tokens,
    resolve_count,
)
from document_ocr.synthesis.flow_v8.schema import (
    TABLE_SLOTS,
    GuillotineNode,
    TableGapInterval,
    TableTrackEvidence,
)
from document_ocr.synthesis.flow_v8.table_codec import (
    decode_column_widths_clr_torch,
    sample_table_path_endpoint,
    table_path_bounds,
)
from document_ocr.synthesis.flow_v8.trainer import (
    _pack_table_supervision,
    pack_records_to_gpu_dataset,
    pack_topologies_to_inference_batch,
)


def _track() -> TableTrackEvidence:
    # The second boundary is uncertain. Its gap overlaps the measured first cut.
    return TableTrackEvidence(
        name="cargo",
        owner_header_id="H",
        owner_body_id="B",
        owner_x1=0.0,
        owner_x2=1.0,
        exact_count=4,
        lower_bound_count=None,
        slot_used=(True,) * 4 + (False,) * 3,
        slot_used_mask=(True,) * 7,
        x_starts=(0.02, 0.42, None, 0.77, None, None, None),
        x_start_mask=(True, True, False, True, False, False, False),
        first_col_inset_rel=0.02,
        first_col_inset_mask=True,
        interior_cuts_rel=(0.42, None, 0.77, None, None, None),
        interior_cut_mask=(True, False, True, False, False, False),
        header_dividers=(False, True, None, True, None, None, None),
        body_dividers=(False, False, None, True, None, None, None),
        header_divider_mask=(True, True, False, True, False, False, False),
        body_divider_mask=(True, True, False, True, False, False, False),
        gap_intervals=(TableGapInterval(2, 0.32, 0.56, 0.32, 0.56, True),),
        proposal_x_starts=(0.02, 0.42, None, 0.77),
        proposal_col_count=4,
        attr_groups_agreed=True,
    )


def _pack(track):
    return _pack_table_supervision(track, resolve_count(track))


def _bounds(rows):
    return table_path_bounds(
        **{
            key: np.stack([r[key] for r in rows])
            for key in (
                "col_mask",
                "cut_target",
                "cut_mask",
                "gap_lo",
                "gap_hi",
                "gap_mask",
                "inset_mask",
            )
        },
        inset=np.array([r["track_target"][-1] for r in rows]),
    )


def test_known_unknown_and_absent_controls_share_an_unambiguous_code():
    proto = DecodedTopology(
        page_role="cover_bl",
        form_style=None,
        has_freight_grid=None,
        density_bucket="sparse",
        cargo_cols=None,
        freight_cols=None,
        tree=GuillotineNode(kind="leaf", leaf_idx=0, role="cargo_canvas"),
        leaf_roles=("cargo_canvas",),
    )
    counts = [None, 0, 1, 2, TABLE_SLOTS]
    batch, _ = pack_topologies_to_inference_batch(
        [replace(proto, cargo_cols=k, freight_cols=k) for k in counts], device="cpu"
    )
    for name in ("cargo", "freight"):
        assert batch[f"{name}_col_ctrl_id"].tolist() == [0, 1, 2, 3, TABLE_SLOTS + 1]
        assert batch[f"{name}_col_mask"].sum(1).tolist() == [0, 0, 0, 2, TABLE_SLOTS]
    for k in (-1, True, 8, 2.4):
        with pytest.raises(ValueError, match="Unsupported column"):
            pack_topologies_to_inference_batch([replace(proto, cargo_cols=k)], device="cpu")
    with pytest.raises(ValueError, match="absence"):
        pack_topologies_to_inference_batch(
            [replace(proto, freight_cols=2, has_freight_grid=False)], device="cpu"
        )


def test_complete_prefix_is_not_a_measured_terminal_width():
    base = replace(
        _track(),
        interior_cut_mask=(True, True, True, False, False, False),
        interior_cuts_rel=(0.42, 0.51, 0.77, None, None, None),
    )
    censored = replace(
        base,
        exact_count=None,
        lower_bound_count=4,
        slot_used=(True,) * 4 + (None,) * 3,
        slot_used_mask=(True,) * 4 + (False,) * 3,
    )
    for rec in (censored, replace(censored, lower_bound_count=None)):
        p = _pack(rec)
        assert p["exact_cnt"] == -1 and p["lb_cnt"] == (rec.lower_bound_count or -1)
        assert p["cut_mask"].sum() == 3 and p["col_mask"].sum() == 4
        assert not p["clr_sup_mask"].any()
    for rec in (base, replace(censored, corroborated_count=4)):
        p = _pack(rec)
        assert p["clr_sup_mask"].sum() == 4
        if rec is not base:
            assert p["exact_cnt"] == -1 and p["lb_cnt"] == 4
    # True absence can still carry a different level of proof from a request.
    absent = replace(censored, lower_bound_count=None)
    for certified in (False, True):
        row = _pack_table_supervision(
            absent, resolve_count(absent, absent=True, absence_certified=certified)
        )
        assert row["ctrl_id"] == 1 and row["exact_cnt"] == (0 if certified else -1)
        assert not row["col_mask"].any() and not row["div_mask"].any()


def test_latent_path_preserves_points_intervals_padding_and_masks():
    p = _pack(_track())
    assert p["gap_mask"].sum() == 1 and p["cut_mask"].sum() == 2
    assert not p["clr_sup_mask"].any()
    blank = _pack(replace(_track(), first_col_inset_mask=False))
    absent = _pack(replace(_track(), exact_count=0))
    rows = [p, blank, absent] * 64
    bounds = torch.from_numpy(_bounds(rows))
    cm, values, sup, im = [
        torch.from_numpy(np.stack([r[k] for r in rows]))
        for k in ("col_mask", "track_target", "clr_sup_mask", "inset_mask")
    ]
    # Storage behind every false target mask is deliberately invalid.
    values[:, :-1][~sup] = torch.nan
    values[:, -1][~im] = torch.nan

    def draw(seed):
        return sample_table_path_endpoint(
            bounds, cm, values, sup, im, generator=torch.Generator().manual_seed(seed)
        )

    y = draw(404)
    assert torch.equal(y, draw(404)) and not torch.equal(y, draw(405))
    widths, cuts = decode_column_widths_clr_torch(y[:, :-1], cm)
    active = cm.any(1)
    assert torch.isfinite(y).all() and (widths[cm] > 0).all()
    assert (y[~active] == 0).all() and (y[:, :-1][~cm] == 0).all()
    assert torch.allclose(cuts[active, 0], torch.full_like(cuts[active, 0], 0.42), atol=1e-6)
    assert torch.allclose(cuts[active, 2], torch.full_like(cuts[active, 2], 0.77), atol=1e-6)
    middle = cuts[active, 1]
    assert (middle > 0.42).all() and (middle <= 0.560001).all() and middle.std() > 0.0
    assert (y[im, -1] == 0.02).all()
    assert y[1::3, -1].std() > 0 and (y[1::3, -1] <= widths[1::3, 0]).all()


def test_missing_cut_bounds_reject_contradictions_instead_of_clipping():
    p = _pack(_track())
    p["gap_hi"][1] = 0.39
    with pytest.raises(ValueError, match="No ordered"):
        _bounds([p])
    p = _pack(_track())
    p["track_target"][-1] = 0.45
    with pytest.raises(ValueError, match="No ordered"):
        _bounds([p])
    p = _pack(_track())
    p["gap_lo"][1] = -0.2
    with pytest.raises(ValueError, match="Invalid heading"):
        _bounds([p])
    p = _pack(_track())
    p["gap_mask"][0] = True
    with pytest.raises(ValueError, match="Conflicting"):
        _bounds([p])
    p = _pack(_track())
    p["col_mask"][1] = False
    with pytest.raises(ValueError, match="Non-contiguous"):
        _bounds([p])


def test_table_path_round_trip_and_masked_gradient_on_frozen_compiled_records():
    root = Path("artifacts/flow_v8/dataset_r38_v8_3")
    if not (root / "manifest.json").is_file():
        pytest.skip("Compiled v8.3 data absent")
    rows = load_compiled_v8_split(root, "val")[:12]
    topologies = [decode_tokens_to_topology(encode_record_to_tokens(r)) for r in rows]
    replay, _ = pack_topologies_to_inference_batch(topologies, device="cpu")
    batch = pack_records_to_gpu_dataset(
        rows, device="cpu", max_nodes=replay["node_mask"].shape[1]
    ).tensors
    for name, expected in replay.items():
        assert torch.equal(batch[name], expected), name
    modified = {k: v.clone() for k, v in batch.items()}
    for key, mask in (
        ("v2_border_target", "v2_border_mask"),
        ("v2_caption_h_target", "v2_caption_h_mask"),
        ("node_box_target", "leaf_node_mask"),
        ("sidebar_yspan_target", "sidebar_side_target"),
    ):
        modified[key][batch[mask] == 0] = torch.nan
    modified["node_clr_target"][batch["node_parent"] < 0] = torch.nan
    for p in ("cargo", "freight"):
        values = modified[f"{p}_track_target"]
        values[:, :-1][~batch[f"{p}_clr_supervise_mask"]] = torch.nan
        values[:, -1][~batch[f"{p}_inset_mask"]] = torch.nan
        for key, mask in [
            ("cut_target", "cut_mask"),
            ("gap_lo", "gap_mask"),
            ("gap_hi", "gap_mask"),
            ("div_target", "div_mask"),
        ]:
            modified[f"{p}_{key}"][~batch[f"{p}_{mask}"]] = torch.nan
    model = SubtreeGuillotineFlowDiT(
        SubtreeFlowDiTConfig(
            d_model=32, n_heads=2, d_ff=64, n_layers=1, dropout=0.0, self_cond_prob=1.0
        )
    )
    results = []
    for b in (batch, modified):
        model.zero_grad(set_to_none=True)
        loss, _ = compute_flow_v8_losses(model, b, rng_generator=torch.Generator().manual_seed(17))
        assert torch.isfinite(loss)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        grad = model.cargo_clr_vel_head[-1].weight.grad
        assert grad is not None and grad.abs().sum() > 0
        results.append(
            (loss.item(), [p.grad.clone() for p in model.parameters() if p.grad is not None])
        )
    (loss_a, grads_a), (loss_b, grads_b) = results
    assert loss_a == loss_b
    assert all(torch.equal(a, b) for a, b in zip(grads_a, grads_b, strict=True))


def test_anchor_masks_remain_independent_of_placement_chrome_and_each_other():
    root = Path("artifacts/flow_v8/dataset_r38_v8_3")
    if not (root / "manifest.json").is_file():
        pytest.skip("Compiled v8.3 data absent")
    record = load_compiled_v8_split(root, "val")[0]

    def amend(anchor, source):
        leaf = replace(
            record.leaves[0],
            caption_anchor=anchor,
            caption_anchor_source=source,
            v2_placement_granted=False,
            v2_chrome_granted=False,
        )
        return replace(record, leaves=(leaf, *record.leaves[1:]))

    rows = [
        amend("center", "v1_top_center"),
        amend("left", "v1_inline_left_mixed"),
        amend("center", "paired_geometry"),
        amend("left", "paired_geometry_dissent"),
        amend(None, "conflict_region"),
    ]
    b = pack_records_to_gpu_dataset(rows, device="cpu").tensors
    mask = b["node_leaf_idx"] == 0
    assert b["confirmed_anchor_mask"][mask].tolist() == [True, True, False, False, False]
    assert b["confirmed_anchor_target"][mask].tolist() == [True, False, False, False, False]
    assert b["inferred_anchor_mask"][mask].tolist() == [False, False, True, True, False]
    assert b["inferred_anchor_target"][mask].tolist() == [False, False, True, False, False]
    assert b["inferred_anchor_dissent"][mask].tolist() == [False, False, False, True, False]
    assert not (b["inferred_anchor_mask"] & b["confirmed_anchor_mask"]).any()
    assert not (b["confirmed_anchor_mask"] & ~b["leaf_node_mask"]).any()
    assert not b["v2_placement_mask"][mask].any() and not b["v2_chrome_mask"][mask].any()
    for bad in (
        amend("left", "v1_top_center"),
        amend(None, "paired_geometry"),
        amend("center", "conflict_region"),
    ):
        with pytest.raises(ValueError, match="anchor"):
            pack_records_to_gpu_dataset([bad], device="cpu")
