"""Targeted unit tests for Flow V8 Stages 0A, 0B, and 0C invariants and bug-fix guards."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from document_ocr.synthesis.flow_v8.compiler import (
    CASCADE_TIERS,
    _build_raw_guillotine,
)
from document_ocr.synthesis.flow_v8.evaluate import (
    compute_directed_contact_f1,
    evaluate_group_paired_auc,
    extract_16d_geometry_features,
    extract_18d_layout_features,
    summarize_paired_crn_control,
)
from document_ocr.synthesis.flow_v8.flow_model import _safe_frame_from_global
from document_ocr.synthesis.flow_v8.renderer import (
    RenderPageBlueprint,
    RenderRegionSpec,
    build_unified_table_column_plan,
    render_v8_page,
    sample_carrier_identity,
    sample_synthetic_shipment,
)
from document_ocr.synthesis.flow_v8.schema import (
    GuillotineNode,
    OverlayItem,
    RegionEvidence,
)
from document_ocr.synthesis.flow_v8.table_codec import (
    absolute_starts_to_owner_relative,
    censored_count_nll,
    decode_column_widths_clr,
    decode_column_widths_clr_torch,
    encode_column_widths_clr,
    interior_cuts_rel_to_widths,
    interval_hinge_loss,
    verify_table_roundtrip_single,
    widths_to_interior_cuts_rel,
)
from document_ocr.synthesis.flow_v8.tree_codec import (
    canonicalize_tree,
    decode_proportions_clr,
    decode_proportions_slack,
    encode_proportions_clr,
    encode_proportions_slack,
    flatten_tree_unbounded,
    resolve_tree_boxes,
    snap_guillotine_spines,
    vectorized_guillotine_walk,
    verify_tree_roundtrip_single,
)
from document_ocr.synthesis.vector_pdf.metrics import (
    compute_single_pad_line_capacity,
    estimate_cell_capacity,
    fit_text_into_box,
)
from document_ocr.synthesis.vector_pdf.schema import (
    PageGeometryValidationError,
    VectorPageSpec,
    VectorTextLine,
    validate_page_geometry,
)


def test_canonicalize_tree_is_lossless_within_1e12() -> None:
    """Flattening nested same-axis V(V(...), ...) and H(H(...), ...) preserves every leaf box."""
    nested = GuillotineNode(
        kind="V",
        ratios=(0.6, 0.4),
        children=(
            GuillotineNode(
                kind="V",
                ratios=(0.25, 0.75),
                children=(
                    GuillotineNode(kind="leaf", leaf_idx=0, role="shipper"),
                    GuillotineNode(
                        kind="H",
                        ratios=(0.5, 0.5),
                        children=(
                            GuillotineNode(kind="leaf", leaf_idx=1, role="consignee"),
                            GuillotineNode(
                                kind="H",
                                ratios=(0.4, 0.6),
                                children=(
                                    GuillotineNode(kind="spacer"),
                                    GuillotineNode(kind="leaf", leaf_idx=2, role="bl_number"),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
            GuillotineNode(kind="leaf", leaf_idx=3, role="cargo_canvas"),
        ),
    )
    frame = (0.04, 0.05, 0.96, 0.94)
    raw_boxes = resolve_tree_boxes(nested, frame)
    canon = canonicalize_tree(nested)
    assert canon.kind == "V"
    assert len(canon.children) == 3  # Nested V flattened!
    canon_boxes = resolve_tree_boxes(canon, frame)
    for idx in range(4):
        for a, b in zip(raw_boxes[idx], canon_boxes[idx], strict=True):
            assert abs(a - b) <= 1e-12


def test_clr_proportion_and_slack_codecs_are_exact_inverses() -> None:
    """Reversible CLR & slack codecs roundtrip without any arbitrary floor distortion."""
    # Includes narrow < 6% shares that V8b's old floor corrupted!
    ratios = [0.021, 0.038, 0.541, 0.045, 0.355]
    z = encode_proportions_clr(ratios)
    rec = decode_proportions_clr(z)
    assert np.max(np.abs(rec - np.asarray(ratios))) < 1e-12

    mins = [0.01, 0.01, 0.10, 0.01, 0.05]
    z_s = encode_proportions_slack(ratios, mins)
    rec_s = decode_proportions_slack(z_s, mins)
    assert np.max(np.abs(rec_s - np.asarray(ratios))) < 1e-12

    # Violating mins must fail loudly, never silently clamp
    with pytest.raises(ValueError, match="violate min_shares"):
        encode_proportions_slack([0.005, 0.995], [0.01, 0.01])


def test_unbounded_sibling_order_and_depth_zero_aliasing() -> None:
    """Branches with >16 children (e.g. 22) and depth >7 (e.g. 10) must NEVER alias or overlap."""
    # Build 22 horizontal leaves under one V root -> sibling positions 0..21
    wide_ratios = tuple(1.0 / 22.0 for _ in range(22))
    wide_children = tuple(GuillotineNode(kind="leaf", leaf_idx=i, role=f"r{i}") for i in range(22))
    wide_tree = GuillotineNode(kind="V", ratios=wide_ratios, children=wide_children)
    flat = flatten_tree_unbounded(wide_tree)
    assert flat.max_branching == 22
    assert int(flat.node_sib_pos.max()) == 21
    drift, boxes = verify_tree_roundtrip_single(wide_tree, (0.03, 0.03, 0.97, 0.97), atol=1e-5)
    assert drift <= 1e-5
    assert len(boxes) == 22

    # Build alternating V/H chain of depth 10 (> old depth clamp 7!)
    deep: GuillotineNode = GuillotineNode(kind="leaf", leaf_idx=0, role="deep_leaf")
    for lvl in range(10):
        axis = "V" if lvl % 2 == 0 else "H"
        deep = GuillotineNode(
            kind=axis,
            ratios=(0.25, 0.75),
            children=(GuillotineNode(kind="leaf", leaf_idx=lvl + 1, role=f"l{lvl}"), deep),
        )
    flat_d = flatten_tree_unbounded(deep)
    assert flat_d.max_depth == 10
    drift_d, boxes_d = verify_tree_roundtrip_single(deep, (0.04, 0.04, 0.96, 0.96), atol=1e-5)
    assert drift_d <= 1e-5
    assert len(boxes_d) == 11


def test_table_width_codec_preserves_narrow_freight_columns_and_losses() -> None:
    """Table codec roundtrips <6% freight columns to <=1e-5 with censored/interval losses."""
    # Real 6-col freight with narrow 3.2% currency column
    cuts_rel = [0.36, 0.48, 0.60, 0.632, 0.815]
    drift = verify_table_roundtrip_single(cuts_rel, atol=1e-5)
    assert drift <= 1e-5

    widths = interior_cuts_rel_to_widths(cuts_rel)
    assert abs(float(widths[3]) - 0.032) < 1e-9
    back = widths_to_interior_cuts_rel(decode_column_widths_clr(encode_column_widths_clr(widths)))
    assert np.max(np.abs(back - np.asarray(cuts_rel))) < 1e-12

    # Separate first-column inset from interior cuts
    inset, interior = absolute_starts_to_owner_relative([0.07, 0.30, 0.70], 0.05, 0.95)
    assert abs(inset - (0.02 / 0.90)) < 1e-9
    assert len(interior) == 2

    # PyTorch batched decode must not NaN on all-False rows
    logits = torch.randn(3, 7, requires_grad=True)
    mask = torch.tensor(
        [
            [True, True, True, True, False, False, False],
            [False, False, False, False, False, False, False],
            [True, True, False, False, False, False, False],
        ]
    )
    w_t, c_t = decode_column_widths_clr_torch(logits, mask)
    loss = w_t.sum() + c_t.sum()
    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()

    # Interval hinge loss: zero strictly inside [lo, hi], positive outside
    pred = torch.tensor([[0.25, 0.65]], requires_grad=True)
    lo = torch.tensor([[0.20, 0.50]])
    hi = torch.tensor([[0.30, 0.60]])
    imask = torch.tensor([[True, True]])
    iloss = interval_hinge_loss(pred, lo, hi, imask)
    assert abs(float(iloss.item()) - 0.025) < 1e-6  # (0.0 + 0.05) / 2

    # Censored count NLL: exact count, lower bound >= 4, and unobserved row
    clogits = torch.zeros((3, 8), requires_grad=True)  # uniform log_p = -log(8)
    exact = torch.tensor([5, -1, -1], dtype=torch.long)
    lb = torch.tensor([-1, 4, -1], dtype=torch.long)  # P(K >= 4) = 4/8 = 0.5 -> -log(0.5)
    cnll = censored_count_nll(clogits, exact, lb)
    expected = 0.5 * (float(np.log(8.0)) + float(np.log(2.0)))
    assert abs(float(cnll.item()) - expected) < 1e-5
    cnll.backward()
    assert clogits.grad is not None
    assert torch.allclose(clogits.grad[2], torch.zeros(8))  # Unobserved row has ZERO gradient!


def test_single_padding_capacity_rescues_real_tight_fields_and_forbids_atomic_slicing() -> None:
    """Single-padding capacity admits tight real fields while blocking silent atomic slicing."""
    # Real tight single-line field: usable height = 9.5 pt (after caption), width = 95 pt
    # Legacy double-padded helper rejected it (9.5 - 3.0 = 6.5 < 9.0 -> 0 lines)!
    old_lines, _ = estimate_cell_capacity(95.0, 9.5, font_size_pt=7.2, pad_x_pt=2.0, pad_y_pt=1.5)
    assert old_lines == 0

    new_lines = compute_single_pad_line_capacity(95.0, 9.5, font_size_pt=7.2)
    assert new_lines == 1

    fit_ok = fit_text_into_box(
        "NHML48291044", 95.0, 9.5, font_family="Courier-Bold", font_size_pt=7.2, atomic_tokens=True
    )
    assert fit_ok.fit_ok
    assert fit_ok.lines == ("NHML48291044",)

    # Impossibly narrow box for an atomic B/L number MUST NOT silently slice the token!
    fit_fail = fit_text_into_box(
        "NHML48291044", 16.0, 12.0, font_family="Courier-Bold", font_size_pt=7.2, atomic_tokens=True
    )
    assert not fit_fail.fit_ok
    assert fit_fail.horizontal_overflow
    assert fit_fail.unbreakable_token_failed
    assert fit_fail.lines == ("NHML48291044",)  # Intact, never truncated to "NHML"


def test_rotated_sidebar_ink_bounds_validation_catches_cargo_collision() -> None:
    """Rotated 90-deg text extending past its box into another text line must fail loudly."""
    # Reproduces `notice-before18.png`: short vertical box + long rotated string with Tz=False
    colliding_page = VectorPageSpec(
        text_lines=(
            VectorTextLine(
                text="CARGO DESCRIPTION LINE INSIDE CANVAS",
                x1=0.05,
                y1=0.50,
                x2=0.45,
                y2=0.52,
                font_size_pt=7.0,
                match_box_width_tz=False,
            ),
            VectorTextLine(
                text="LONG ROTATED SIDEBAR NOTICE THAT SHOOTS STRAIGHT UP INTO THE CARGO CANVAS",
                x1=0.06,
                y1=0.72,
                x2=0.08,
                y2=0.80,
                font_size_pt=6.0,
                rotated_ccw_90=True,
                match_box_width_tz=False,
            ),
        )
    )
    with pytest.raises(PageGeometryValidationError, match="Overlapping text lines"):
        validate_page_geometry(colliding_page)


def test_unified_table_plan_and_coherent_carrier_rendering() -> None:
    """Unified TableColumnPlan aligns title+body (incl. 3-col col-0 & 6-col Tare/HM) & carrier."""
    # 3-column cargo where col 0 is widest -> combined marks_packages_description
    plan3 = build_unified_table_column_plan(
        "cargo", 0.04, 0.96, [0.58, 0.78], first_col_inset_rel=0.015
    )
    assert plan3.n_columns == 3
    assert plan3.columns[0].semantic_function == "marks_packages_description"
    assert "DESCRIPTION" in plan3.columns[0].title
    assert abs(plan3.first_col_inset_norm - 0.015 * 0.92) < 1e-9

    # 6-column standard cargo: tare_weight between gross_weight and measurement (ZERO fake TYPE!)
    plan6_tare = build_unified_table_column_plan(
        "cargo", 0.04, 0.96, [0.20, 0.30, 0.64, 0.76, 0.88]
    )
    assert [c.semantic_function for c in plan6_tare.columns] == [
        "marks_and_container",
        "packages",
        "description",
        "gross_weight",
        "tare_weight",
        "measurement",
    ]
    assert all("TYPE" not in c.title.upper() for c in plan6_tare.columns)

    # 6-column narrow col 2 (< 0.055): hm_flag column before description
    plan6_hm = build_unified_table_column_plan("cargo", 0.04, 0.96, [0.20, 0.30, 0.34, 0.72, 0.86])
    assert [c.semantic_function for c in plan6_hm.columns] == [
        "marks_and_container",
        "packages",
        "hm_flag",
        "description",
        "gross_weight",
        "measurement",
    ]

    carrier = sample_carrier_identity(0)
    shipment = sample_synthetic_shipment(0, carrier, party_stress_mode=False)

    # Render a clean mini cover with an explicit left margin sidebar overlay
    dummy_ev = RegionEvidence(
        region_id="OV1",
        box=(0.005, 0.25, 0.025, 0.85),
        proposal_box=(0.005, 0.25, 0.025, 0.85),
        semantic_role="margin_sidebar",
        proposal_role="margin_sidebar",
        role_family=None,
        region_kind="margin_sidebar",
        proposal_kind="margin_sidebar",
        kind_family=None,
        caption_placement="rotated_sidebar",
        static_chrome_kind="rotated_legal",
        n_static_lines_bucket="1",
        orientation="rotated_ccw_90",
        caption_h_norm=None,
        print_present=True,
        borders=(False, False, False, False),
        proposal_borders=(False, False, False, False),
        v2_box_mask=(True, True, True, True),
        v2_allocated_mask=(False, False, False, False),
        v2_border_mask=(True, True, True, True),
        v2_role_granted=True,
        v2_kind_granted=True,
        v2_chrome_granted=True,
        v2_placement_granted=True,
        v2_caption_h_granted=False,
        v2_line_bucket_granted=True,
        v2_orientation_granted=True,
        v2_print_present_granted=True,
        reader_pair_role_agreed=True,
        reader_pair_kind_agreed=True,
        reader_explicit_role_conflict=False,
        reader_explicit_kind_conflict=False,
        reader_adverse_instance=False,
        attr_adverse_basis=False,
    )
    bp = RenderPageBlueprint(
        page_id="test_cover",
        page_role="cover_bl",
        form_style="full_ruled",
        has_freight_grid=True,
        aspect_ratio=595.28 / 841.89,
        frame=(0.05, 0.04, 0.96, 0.95),
        regions=(
            RenderRegionSpec(
                "R1",
                "brand_logo",
                "brand_header",
                (0.50, 0.04, 0.96, 0.10),
                (True, True, True, True),
            ),
            RenderRegionSpec(
                "R2", "shipper", "party_box", (0.05, 0.04, 0.50, 0.18), (True, True, True, True)
            ),
            RenderRegionSpec(
                "R3", "bl_number", "ref_box", (0.50, 0.10, 0.96, 0.14), (True, True, True, True)
            ),
            RenderRegionSpec(
                "R4", "consignee", "party_box", (0.05, 0.18, 0.50, 0.32), (True, True, True, True)
            ),
            RenderRegionSpec(
                "R5",
                "cargo_header",
                "cargo_header",
                (0.05, 0.35, 0.96, 0.39),
                (True, True, True, True),
            ),
            RenderRegionSpec(
                "R6",
                "cargo_canvas",
                "cargo_canvas",
                (0.05, 0.39, 0.96, 0.68),
                (True, True, True, True),
            ),
            RenderRegionSpec(
                "R7",
                "freight_charges",
                "freight_table",
                (0.05, 0.68, 0.96, 0.85),
                (True, True, True, True),
            ),
        ),
        overlays=(
            OverlayItem(
                "OV1",
                "margin_sidebar",
                (0.005, 0.25, 0.025, 0.85),
                "rotated_ccw_90",
                "left",
                dummy_ev,
            ),
        ),
        cargo_plan=build_unified_table_column_plan("cargo", 0.05, 0.96, [0.22, 0.34, 0.72, 0.86]),
        freight_plan=build_unified_table_column_plan(
            "freight", 0.05, 0.96, [0.42, 0.56, 0.70, 0.85]
        ),
    )
    bundle = render_v8_page(bp, carrier, shipment, validate=True)
    assert bundle.carrier_contradictions == 0
    assert bundle.sidebar_count == 1
    assert bundle.atomic_token_failures == 0
    assert bundle.refused_too_small == 0

    # Regression guard: dual left sidebars + secondary narrow cargo_canvas cell must NOT overlap!
    bp_dual = RenderPageBlueprint(
        page_id="test_dual_sidebar_and_cargo",
        page_role="cover_bl",
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=595.28 / 841.89,
        frame=(0.05, 0.04, 0.96, 0.95),
        regions=(
            RenderRegionSpec(
                "R5", "cargo_header", "cargo_header", (0.05, 0.35, 0.96, 0.39), (True,) * 4
            ),
            RenderRegionSpec(
                "R6", "cargo_canvas", "cargo_canvas", (0.05, 0.39, 0.96, 0.68), (True,) * 4
            ),
            RenderRegionSpec(
                "R7", "legal_prose", "legal_clause", (0.05, 0.68, 0.70, 0.76), (True,) * 4
            ),
            RenderRegionSpec(
                "R8", "cargo_canvas", "cargo_canvas", (0.70, 0.68, 0.96, 0.76), (True,) * 4
            ),
        ),
        overlays=(
            OverlayItem(
                "OV1",
                "margin_sidebar",
                (0.005, 0.08, 0.025, 0.44),
                "rotated_ccw_90",
                "left",
                dummy_ev,
            ),
            OverlayItem(
                "OV2",
                "margin_sidebar",
                (0.005, 0.30, 0.025, 0.90),
                "rotated_ccw_90",
                "left",
                dummy_ev,
            ),
        ),
        cargo_plan=build_unified_table_column_plan("cargo", 0.05, 0.96, [0.22, 0.34, 0.72, 0.86]),
        freight_plan=None,
    )
    bundle_dual = render_v8_page(bp_dual, carrier, shipment, validate=True)
    assert bundle_dual.sidebar_count == 1
    assert bundle_dual.carrier_contradictions == 0


def test_group_paired_auc_is_exact_half_on_identical_copies_and_contact_f1() -> None:
    """Calibrated group-paired 18-D AUC MUST score 0.500 on identical copies."""
    rng = np.random.default_rng(42)
    feats = rng.normal(size=(60, 18))
    groups = [f"grp_{i // 3}" for i in range(60)]
    res_same = evaluate_group_paired_auc(feats, groups, feats.copy(), paired=True)
    assert abs(res_same["auc"] - 0.500) <= 1e-4

    # Clearly shifted synthetic features should separate cleanly (> 0.90)
    shifted = feats + 1.5
    res_diff = evaluate_group_paired_auc(feats, groups, shifted, paired=True)
    assert res_diff["auc"] > 0.95

    # Directed Contact F1 exact match == 1.0
    boxes = [(0.05, 0.05, 0.50, 0.20), (0.50, 0.05, 0.95, 0.20), (0.05, 0.20, 0.95, 0.60)]
    roles = ["shipper", "bl_number", "cargo_canvas"]
    cf1 = compute_directed_contact_f1(boxes, roles, boxes, roles)
    assert cf1["overall"] == 1.0
    assert cf1["core"] == 1.0

    # Paired CRN summary
    crn = summarize_paired_crn_control([0.1, 0.2, 0.15, 0.25], [0.8, 0.7, 0.9, 0.85])
    assert crn["pct_right_direction"] == 1.0
    assert crn["mean_paired_delta"] > 0.5

    # 18-D extractor sanity
    f18 = extract_18d_layout_features(boxes, [(True, True, True, True)] * 3)
    assert f18.shape == (18,) and np.all(np.isfinite(f18))


def test_v8_1_short_frame_gradient_and_snap_invariants() -> None:
    """Flow V8.1: preserve short feasible frames (<0.55) with non-zero grad & snap invariants."""
    # 1. Short frame fy2=0.38 must NOT clamp to 0.55 and MUST preserve non-zero gradient!
    g = torch.tensor([[0.0, 0.04, 0.05, 0.96, 0.38]], dtype=torch.float32, requires_grad=True)
    fr = _safe_frame_from_global(g)
    assert abs(float(fr[0, 3].item()) - 0.38) < 1e-6
    fr.sum().backward()
    assert g.grad is not None and float(g.grad[0, 4].item()) == 1.0

    # 2. Near-edge inner parent H(..., spacer) separated by a 0.00005 right-edge thin leaf must
    # NOT absorb into frame_x2 and penetrate the neighboring right-edge leaf!
    near_edge_tree = GuillotineNode(
        kind="H",
        ratios=(0.99994, 0.00006),
        children=(
            GuillotineNode(
                kind="H",
                ratios=(0.97, 0.03),
                children=(
                    GuillotineNode(kind="leaf", leaf_idx=0, role="shipper"),
                    GuillotineNode(kind="spacer"),
                ),
            ),
            GuillotineNode(kind="leaf", leaf_idx=1, role="bl_number"),
        ),
    )
    flat = flatten_tree_unbounded(near_edge_tree)
    n_nodes = len(flat.node_kind)
    walked = vectorized_guillotine_walk(
        torch.from_numpy(flat.node_kind).unsqueeze(0),
        torch.from_numpy(flat.node_parent).unsqueeze(0),
        torch.from_numpy(flat.node_sib_pos).unsqueeze(0),
        torch.from_numpy(flat.node_depth).unsqueeze(0),
        torch.ones((1, n_nodes), dtype=torch.bool),
        torch.from_numpy(flat.node_clr_logit).unsqueeze(0),
        torch.tensor([[0.0, 0.0, 1.0, 1.0]], dtype=torch.float32),
    )[0].numpy()
    snapped = snap_guillotine_spines(flat, walked, tol_x=0.028, outer_spacer_tol_x=0.045)
    # Leaf 0 (shipper) must stay strictly left of Leaf 1 (bl_number) -> zero penetration!
    i0 = int(np.where(flat.node_leaf_idx == 0)[0][0])
    i1 = int(np.where(flat.node_leaf_idx == 1)[0][0])
    assert snapped[i0, 2] <= snapped[i1, 0] + 1e-7

    # 3. Nested subtree min_dim guard: rescaling a parent must NEVER shrink a >=0.012 leaf <0.012!
    nested_min_tree = GuillotineNode(
        kind="V",
        ratios=(0.5, 0.5),
        children=(
            GuillotineNode(
                kind="H",
                ratios=(0.50, 0.50),
                children=(
                    GuillotineNode(
                        kind="H",
                        ratios=(0.025, 0.975),  # 0.025 * 0.50 = 0.0125 >= 0.012
                        children=(
                            GuillotineNode(kind="leaf", leaf_idx=0, role="scac_code"),
                            GuillotineNode(kind="leaf", leaf_idx=1, role="shipper"),
                        ),
                    ),
                    GuillotineNode(kind="leaf", leaf_idx=2, role="bl_number"),
                ),
            ),
            GuillotineNode(
                kind="H",
                ratios=(0.48, 0.52),  # pulls 0.50 -> 0.49; 0.0125 * 0.49/0.50 = 0.01225 still ok
                children=(
                    GuillotineNode(kind="leaf", leaf_idx=3, role="consignee"),
                    GuillotineNode(kind="leaf", leaf_idx=4, role="notify"),
                ),
            ),
        ),
    )
    flat2 = flatten_tree_unbounded(nested_min_tree)
    n2 = len(flat2.node_kind)
    walked2 = vectorized_guillotine_walk(
        torch.from_numpy(flat2.node_kind).unsqueeze(0),
        torch.from_numpy(flat2.node_parent).unsqueeze(0),
        torch.from_numpy(flat2.node_sib_pos).unsqueeze(0),
        torch.from_numpy(flat2.node_depth).unsqueeze(0),
        torch.ones((1, n2), dtype=torch.bool),
        torch.from_numpy(flat2.node_clr_logit).unsqueeze(0),
        torch.tensor([[0.0, 0.0, 1.0, 1.0]], dtype=torch.float32),
    )[0].numpy()
    snapped2 = snap_guillotine_spines(flat2, walked2, tol_x=0.03, min_dim=0.0124)
    scac_idx = int(np.where(flat2.node_leaf_idx == 0)[0][0])
    assert (snapped2[scac_idx, 2] - snapped2[scac_idx, 0]) >= 0.0124 - 1e-9


def test_v8_2_compiler_decoupled_cascade_and_16d_evaluator_border_masks() -> None:
    """Flow V8.3: coarse-grid-first cascade preserves V8.0 trees, merges slivers, masks borders."""
    assert all(sp >= 0.014 for _tol, sp in CASCADE_TIERS)
    assert CASCADE_TIERS[0][0] == 0.012
    assert CASCADE_TIERS[-1][0] == 0.003

    # Leading 0.004 empty strip before first box MUST merge into first box (zero leading SPACER!)
    boxes_arr = np.array(
        [[0.04, 0.044, 0.96, 0.45], [0.04, 0.45, 0.96, 0.90]],
        dtype=np.float64,
    )
    tree = _build_raw_guillotine(
        boxes_arr,
        [0, 1],
        (0.04, 0.04, 0.96, 0.90),
        ["R0", "R1"],
        ["shipper", "cargo_canvas"],
        tol=0.003,
        min_spacer=0.014,
    )
    assert tree is not None and tree.kind == "V"
    assert all(ch.kind != "spacer" for ch in tree.children)

    # Masked `None` borders must NOT coerce to 0.0 when observed borders are True; 16D == [:16]
    sample_boxes = [(0.05, 0.05, 0.50, 0.20), (0.50, 0.05, 0.95, 0.20)]
    f18_obs = extract_18d_layout_features(
        sample_boxes,
        [(True, True, None, None), (None, True, True, None)],
    )
    f16 = extract_16d_geometry_features(sample_boxes)
    assert f16.shape == (16,)
    assert np.allclose(f16, f18_obs[:16])
    assert f18_obs[16] == 1.0 and f18_obs[17] == 1.0
