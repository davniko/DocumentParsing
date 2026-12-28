"""Unit tests for Stage 3: spine alignment polish, multi-page packets, and R35 Clerk writer."""

from __future__ import annotations

import copy
import random
import re
from typing import Any

import numpy as np

from document_ocr.synthesis.direct_layout.html_realizer import (
    _SIZE_TYPE_WEIGHTED_SURFACES,
    _format_eq_size_prefix_token,
)
from document_ocr.synthesis.direct_layout.r35_llm_linguistics import (
    R35LinguisticOutput,
    apply_r35_linguistic_output,
)
from document_ocr.synthesis.direct_layout.r35_scenario_sampler import sample_r35_document_spec
from document_ocr.synthesis.flow_v8.clerk import (
    _C0_ISO_DISTRACTOR_LABELS,
    _COMPACT_SIZE_TYPE_MAP,
    _apply_doc_casing,
    _build_dense_tc_paragraphs,
    _prepare_container_rows,
    _sample_doc_formatting_style,
    clerk_fill_r35_packet,
)
from document_ocr.synthesis.flow_v8.evidence_gate import (
    _size_type_witness_in_text,
    audit_r35_post_ocr_evidence,
)
from document_ocr.synthesis.flow_v8.grammar import (
    BOS_ID,
    CLOSE_ID,
    EOS_ID,
    OPEN_V_ID,
    TOKEN_TO_ID,
    CanonicalTreeSyntaxFSM,
    DecodedTopology,
    validate_generated_topology,
)
from document_ocr.synthesis.flow_v8.packets import (
    MultiPagePacketBlueprint,
    build_packet_request_from_r35,
    carrier_identity_from_r35_scenario,
)
from document_ocr.synthesis.flow_v8.renderer import (
    RenderPageBlueprint,
    RenderRegionSpec,
    build_unified_table_column_plan,
)
from document_ocr.synthesis.flow_v8.schema import (
    GuillotineNode,
    TableColumnPlan,
    TableColumnSpec,
)
from document_ocr.synthesis.flow_v8.tree_codec import (
    NODE_KIND_LEAF,
    NODE_KIND_SPACER,
    canonicalize_tree,
    flatten_tree_unbounded,
    resolve_tree_boxes,
    snap_guillotine_spines,
)
from document_ocr.synthesis.vector_pdf._font_widths import estimate_text_width_pt
from document_ocr.synthesis.vector_pdf.renderer import render_vector_document_pdf_bytes
from document_ocr.synthesis.vector_pdf.schema import VectorDocumentSpec, validate_page_geometry


def _synthetic_cover_blueprint(
    *,
    page_id: str = "test_cov",
    form_style: str = "full_ruled",
    has_freight_grid: bool = True,
    cargo_h: float = 0.30,
) -> RenderPageBlueprint:
    """Deterministic valid cover blueprint with standard maritime compartments."""
    y_cargo_top = 0.44
    y_cargo_bot = y_cargo_top + cargo_h
    regions = (
        RenderRegionSpec(
            "R01", "shipper", "field_box", (0.04, 0.05, 0.50, 0.17), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R02", "brand_logo", "brand_logo", (0.50, 0.05, 0.74, 0.11), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R03",
            "document_title",
            "document_title",
            (0.74, 0.05, 0.96, 0.11),
            (True, True, True, True),
        ),
        RenderRegionSpec(
            "R04", "bl_number", "field_box", (0.50, 0.11, 0.74, 0.17), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R05", "booking_ref", "field_box", (0.74, 0.11, 0.96, 0.17), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R06", "consignee", "field_box", (0.04, 0.17, 0.50, 0.27), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R07", "export_refs", "field_box", (0.50, 0.17, 0.96, 0.27), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R08", "notify", "field_box", (0.04, 0.27, 0.50, 0.36), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R09",
            "carrier_header_info",
            "carrier_header",
            (0.50, 0.27, 0.96, 0.36),
            (True, True, True, True),
        ),
        RenderRegionSpec(
            "R10", "vessel_voyage", "field_box", (0.04, 0.36, 0.35, 0.41), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R11", "port_loading", "field_box", (0.35, 0.36, 0.65, 0.41), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R12", "port_discharge", "field_box", (0.65, 0.36, 0.96, 0.41), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R13",
            "cargo_header",
            "table_header",
            (0.04, 0.41, 0.96, y_cargo_top),
            (True, True, True, True),
        ),
        RenderRegionSpec(
            "R14",
            "cargo_canvas",
            "cargo_canvas",
            (0.04, y_cargo_top, 0.96, y_cargo_bot),
            (True, True, True, True),
        ),
        RenderRegionSpec(
            "R15",
            "freight_charges",
            "freight_table" if has_freight_grid else "freight_panel",
            (0.04, y_cargo_bot, 0.50, 0.85),
            (True, True, True, True),
        ),
        RenderRegionSpec(
            "R16",
            "freight_payable",
            "field_box",
            (0.50, y_cargo_bot, 0.96, y_cargo_bot + 0.05),
            (True, True, True, True),
        ),
        RenderRegionSpec(
            "R17",
            "issue_place_date",
            "field_box",
            (0.50, y_cargo_bot + 0.05, 0.74, 0.85),
            (True, True, True, True),
        ),
        RenderRegionSpec(
            "R18",
            "num_originals",
            "field_box",
            (0.74, y_cargo_bot + 0.05, 0.96, 0.85),
            (True, True, True, True),
        ),
        RenderRegionSpec(
            "R19", "legal_prose", "legal_prose", (0.04, 0.85, 0.62, 0.95), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R20", "signature", "field_box", (0.62, 0.85, 0.86, 0.95), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R21", "page_number", "field_box", (0.86, 0.85, 0.96, 0.95), (True, True, True, True)
        ),
    )
    cargo_plan = build_unified_table_column_plan("cargo", 0.04, 0.96, [0.22, 0.34, 0.74, 0.87])
    freight_plan = (
        build_unified_table_column_plan("freight", 0.04, 0.50, [0.46, 0.65, 0.83])
        if has_freight_grid
        else None
    )
    return RenderPageBlueprint(
        page_id=page_id,
        page_role="cover_bl",
        form_style=form_style,
        has_freight_grid=has_freight_grid,
        aspect_ratio=595.28 / 841.89,
        frame=(0.04, 0.05, 0.96, 0.95),
        regions=regions,
        overlays=(),
        cargo_plan=cargo_plan,
        freight_plan=freight_plan,
    )


def _synthetic_rider_blueprint(page_id: str = "test_rider") -> RenderPageBlueprint:
    regions = (
        RenderRegionSpec(
            "RR1",
            "document_title",
            "document_title",
            (0.04, 0.05, 0.64, 0.10),
            (True, True, True, True),
        ),
        RenderRegionSpec(
            "RR2", "bl_number", "field_box", (0.64, 0.05, 0.86, 0.10), (True, True, True, True)
        ),
        RenderRegionSpec(
            "RR3", "page_number", "field_box", (0.86, 0.05, 0.96, 0.10), (True, True, True, True)
        ),
        RenderRegionSpec(
            "RR4",
            "cargo_header",
            "table_header",
            (0.04, 0.10, 0.96, 0.13),
            (True, True, True, True),
        ),
        RenderRegionSpec(
            "RR5",
            "cargo_canvas",
            "cargo_canvas",
            (0.04, 0.13, 0.96, 0.94),
            (True, True, True, True),
        ),
    )
    cargo_plan = build_unified_table_column_plan("cargo", 0.04, 0.96, [0.26, 0.42, 0.78])
    return RenderPageBlueprint(
        page_id=page_id,
        page_role="continuation_rider",
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=595.28 / 841.89,
        frame=(0.04, 0.05, 0.96, 0.94),
        regions=regions,
        overlays=(),
        cargo_plan=cargo_plan,
        freight_plan=None,
    )


def _synthetic_legal_blueprint(page_id: str = "test_legal") -> RenderPageBlueprint:
    regions = (
        RenderRegionSpec(
            "RL0",
            "document_title",
            "document_title",
            (0.04, 0.04, 0.84, 0.08),
            (False, False, False, False),
        ),
        RenderRegionSpec(
            "RLP",
            "page_number",
            "field_box",
            (0.84, 0.04, 0.96, 0.08),
            (False, False, False, False),
        ),
        RenderRegionSpec(
            "RL1",
            "legal_col_1",
            "legal_prose",
            (0.04, 0.09, 0.34, 0.95),
            (False, False, False, False),
        ),
        RenderRegionSpec(
            "RL2",
            "legal_col_2",
            "legal_prose",
            (0.35, 0.09, 0.65, 0.95),
            (False, False, False, False),
        ),
        RenderRegionSpec(
            "RL3",
            "legal_col_3",
            "legal_prose",
            (0.66, 0.09, 0.96, 0.95),
            (False, False, False, False),
        ),
    )
    return RenderPageBlueprint(
        page_id=page_id,
        page_role="legal_terms",
        form_style="borderless_overlay",
        has_freight_grid=False,
        aspect_ratio=595.28 / 841.89,
        frame=(0.04, 0.04, 0.96, 0.95),
        regions=regions,
        overlays=(),
        cargo_plan=None,
        freight_plan=None,
    )


def test_snap_guillotine_spines_aligns_bands_with_zero_overlaps() -> None:
    """Nearby vertical splits across sibling bands must align while preserving zero overlaps."""
    row1 = GuillotineNode(
        kind="H",
        ratios=(0.49, 0.51),
        children=(
            GuillotineNode(kind="leaf", leaf_idx=0, role="shipper"),
            GuillotineNode(kind="leaf", leaf_idx=1, role="bl_number"),
        ),
    )
    row2 = GuillotineNode(
        kind="H",
        ratios=(0.51, 0.49),
        children=(
            GuillotineNode(kind="leaf", leaf_idx=2, role="consignee"),
            GuillotineNode(kind="leaf", leaf_idx=3, role="export_refs"),
        ),
    )
    root = canonicalize_tree(GuillotineNode(kind="V", ratios=(0.5, 0.5), children=(row1, row2)))
    flat = flatten_tree_unbounded(root)
    frame = (0.04, 0.05, 0.96, 0.95)
    resolved = resolve_tree_boxes(root, frame)

    # Populate all-node boxes array
    boxes = np.zeros((len(flat.node_kind), 4), dtype=np.float64)
    boxes[0] = frame
    boxes[1] = (0.04, 0.05, 0.96, 0.50)
    boxes[2] = (0.04, 0.50, 0.96, 0.95)
    for idx in range(len(flat.node_kind)):
        if flat.node_kind[idx] == NODE_KIND_LEAF:
            boxes[idx] = resolved[int(flat.node_leaf_idx[idx])]

    snapped = snap_guillotine_spines(flat, boxes, tol_x=0.03)
    leaf_boxes = [
        tuple(float(v) for v in snapped[i])
        for i in range(len(flat.node_kind))
        if flat.node_kind[i] == NODE_KIND_LEAF
    ]
    # Vertical spine between leaf 0/1 and leaf 2/3 must now match identically!
    assert abs(leaf_boxes[0][2] - leaf_boxes[2][2]) < 1e-6
    assert abs(leaf_boxes[1][0] - leaf_boxes[3][0]) < 1e-6
    # Zero overlaps across all pairs
    for i in range(len(leaf_boxes)):
        ax1, ay1, ax2, ay2 = leaf_boxes[i]
        assert ax2 > ax1 and ay2 > ay1
        for j in range(i + 1, len(leaf_boxes)):
            bx1, by1, bx2, by2 = leaf_boxes[j]
            assert not (
                min(ax2, bx2) - max(ax1, bx1) > 1e-5 and min(ay2, by2) - max(ay1, by1) > 1e-5
            )


def test_clerk_overflow_spawns_riders_and_conserves_all_facts() -> None:
    """Multi-container overflow must dynamically spawn continuation riders with 0 dropped facts."""
    # Seed 303 has 8 containers — tighten cover cargo height to force dynamic multi-page spill!
    _, scen, meta = sample_r35_document_spec(seed=303)
    target = scen["target"]
    opts = scen["render_options"]
    assert len(target.get("containerInformation") or []) >= 6

    carrier = carrier_identity_from_r35_scenario(target, opts, meta, seed=303)
    packet = MultiPagePacketBlueprint(
        packet_id="pkt_303",
        carrier=carrier,
        form_style="full_ruled",
        has_freight_grid=True,
        aspect_ratio=595.28 / 841.89,
        topology_mode="mode_a_lm",
        cover=_synthetic_cover_blueprint(cargo_h=0.14),
        riders=(),
        legal_page=_synthetic_legal_blueprint(),
    )

    bundle = clerk_fill_r35_packet(
        packet,
        target,
        opts,
        meta,
        document_id="doc_test_303",
        seed=303,
        extra_rider_factory=lambda pkt, sd: _synthetic_rider_blueprint(f"dyn_{sd}"),
        validate=True,
    )
    assert bundle.overflow_riders_added >= 1
    assert bundle.pages_rendered >= 3  # cover + >=1 rider + legal_terms
    assert bundle.conservation.conservation_ok, (
        f"Missing facts: {bundle.conservation.missing_facts}"
    )
    assert bundle.carrier_contradictions == 0

    # Verify synchronized page counters across every page (zero duplicate `PAGE PAGE`)!
    total = bundle.pages_rendered
    for idx, pg in enumerate(bundle.document_spec.pages):
        validate_page_geometry(pg, check_text_overlaps=True, check_horizontal_ink_bounds=True)
        line_texts = [ln.text.strip() for ln in pg.text_lines]
        assert (
            f"PAGE {idx + 1} OF {total}" in line_texts or f"{idx + 1} OF {total}" in line_texts
        ), line_texts

    # Verify PDF bytes compile cleanly
    pdf_bytes = render_vector_document_pdf_bytes(bundle.document_spec)
    assert pdf_bytes.startswith(b"%PDF-") and len(pdf_bytes) > 3000


def test_clerk_unbranded_and_negotiable_invariants() -> None:
    """Verify carrierName=None emits zero carrier leaks and negotiable TO ORDER behaves cleanly."""
    _, scen, meta = sample_r35_document_spec(seed=101)
    target = dict(scen["target"])
    target["transport"] = {k: v for k, v in target["transport"].items() if k != "carrierName"}
    target["negotiability"] = "negotiable"
    target["documentType"] = "BILL_OF_LADING"
    opts = dict(scen["render_options"])
    opts["bare_to_order_consignee"] = True
    target["parties"] = {k: v for k, v in target["parties"].items() if k != "consignee"}

    carrier = carrier_identity_from_r35_scenario(target, opts, meta, seed=101)
    assert carrier.is_unbranded is True
    packet = MultiPagePacketBlueprint(
        packet_id="pkt_unbranded",
        carrier=carrier,
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=595.28 / 841.89,
        topology_mode="mode_a_lm",
        cover=_synthetic_cover_blueprint(has_freight_grid=False),
        riders=(_synthetic_rider_blueprint(),),
        legal_page=None,
    )
    bundle = clerk_fill_r35_packet(
        packet,
        target,
        opts,
        meta,
        document_id="doc_test_unbranded",
        seed=101,
        extra_rider_factory=lambda pkt, sd: _synthetic_rider_blueprint(f"dyn_{sd}"),
        validate=True,
    )
    assert bundle.carrier_contradictions == 0
    assert bundle.conservation.conservation_ok, f"Missing: {bundle.conservation.missing_facts}"
    p0_text = "\n".join(ln.text for ln in bundle.document_spec.pages[0].text_lines)
    assert "TO ORDER" in p0_text
    assert "VANGUARD NAVIGATION" not in p0_text


def _vector_doc_to_pages_dict(doc: VectorDocumentSpec) -> dict[str, list[dict[str, object]]]:
    """Convert rendered `VectorDocumentSpec` text lines directly into normalized `pages` dict."""
    pages_out: list[dict[str, object]] = []
    for p_idx, pg in enumerate(doc.pages):
        regs = [
            {
                "index": r_i,
                "text": ln.text,
                "box": [float(ln.x1), float(ln.y1), float(ln.x2), float(ln.y2)],
            }
            for r_i, ln in enumerate(pg.text_lines)
            if ln.text.strip()
        ]
        pages_out.append(
            {
                "index": p_idx,
                "width": float(pg.page_width_pt),
                "height": float(pg.page_width_pt / pg.aspect_ratio),
                "regions": regs,
            }
        )
    return {"pages": pages_out}


def test_times_font_widths_reflect_exact_standard14_advances() -> None:
    """R2: Times-Bold/Times-Roman must use exact Standard-14 tables (no Helvetica 0.94 shrink)."""
    wide_str = "COMBINED TRANSPORT BILL OF LADING WWW MMM 888999"
    tb_w = estimate_text_width_pt(wide_str, "Times-Bold", 10.0)
    tr_w = estimate_text_width_pt(wide_str, "Times-Roman", 10.0)
    hb_w = estimate_text_width_pt(wide_str, "Helvetica-Bold", 10.0)
    # Times-Bold wide uppercase W/M glyphs exceed naive 0.94*Helvetica-Bold scaling!
    assert tb_w > hb_w * 0.96
    assert tb_w > tr_w


def test_spine_snap_absorbs_tiny_outer_spacers() -> None:
    """Tiny outer horizontal spacer slivers (`<= 0.045`) must flush-clamp with 0 overlaps."""
    row1 = GuillotineNode(
        kind="H",
        ratios=(0.50, 0.50),
        children=(
            GuillotineNode(kind="leaf", leaf_idx=0, role="shipper"),
            GuillotineNode(kind="leaf", leaf_idx=1, role="bl_number"),
        ),
    )
    row2 = GuillotineNode(
        kind="H",
        ratios=(0.48, 0.49, 0.03),
        children=(
            GuillotineNode(kind="leaf", leaf_idx=2, role="consignee"),
            GuillotineNode(kind="leaf", leaf_idx=3, role="export_refs"),
            GuillotineNode(kind="spacer"),
        ),
    )
    root = canonicalize_tree(GuillotineNode(kind="V", ratios=(0.5, 0.5), children=(row1, row2)))
    flat = flatten_tree_unbounded(root)
    frame = (0.04, 0.05, 0.96, 0.95)
    resolved = resolve_tree_boxes(root, frame)
    boxes = np.zeros((len(flat.node_kind), 4), dtype=np.float64)
    # Populate pre-order node boxes (`root=0, row1=1, l0=2, l1=3, row2=4, l2=5, l3=6, spacer=7`)
    boxes[0] = frame
    h_nodes = [i for i in range(len(flat.node_kind)) if int(flat.node_kind[i]) == 2]
    boxes[h_nodes[0]] = (0.04, 0.05, 0.96, 0.50)
    boxes[h_nodes[1]] = (0.04, 0.50, 0.96, 0.95)
    for idx in range(len(flat.node_kind)):
        if flat.node_kind[idx] == NODE_KIND_LEAF:
            boxes[idx] = resolved[int(flat.node_leaf_idx[idx])]
        elif flat.node_kind[idx] == NODE_KIND_SPACER:
            boxes[idx] = (0.9324, 0.50, 0.96, 0.95)

    snapped = snap_guillotine_spines(flat, boxes, tol_x=0.03, outer_spacer_tol_x=0.045)
    # Leaf 3 (`export_refs`) must now reach the exact frame right edge `0.96`!
    leaf3_idx = next(
        i
        for i in range(len(flat.node_kind))
        if flat.node_kind[i] == NODE_KIND_LEAF and int(flat.node_leaf_idx[i]) == 3
    )
    assert abs(float(snapped[leaf3_idx, 2]) - 0.96) < 1e-6


def test_grammar_fsm_eos_and_freight_owner_validation() -> None:
    """Syntax FSM must stop after `<EOS>` and validator must reject ownerless freight grids."""
    fsm = CanonicalTreeSyntaxFSM(page_role="cover_bl", has_freight_grid=False)
    seq = [
        BOS_ID,
        TOKEN_TO_ID["PR:cover_bl"],
        TOKEN_TO_ID["STYLE:full_ruled"],
        TOKEN_TO_ID["FRGRID:0"],
        TOKEN_TO_ID["DENS:sparse"],
        TOKEN_TO_ID["CCOL:5"],
        TOKEN_TO_ID["FCOL:0"],
        OPEN_V_ID,
        TOKEN_TO_ID["LEAF:shipper"],
        TOKEN_TO_ID["LEAF:cargo_canvas"],
        CLOSE_ID,
        EOS_ID,
    ]
    for tok in seq:
        assert tok in fsm.allowed_next_tokens()
        fsm.step_token(tok)
    assert fsm.eos_seen is True
    assert fsm.allowed_next_tokens() == []

    root = GuillotineNode(
        kind="V",
        ratios=(0.25, 0.25, 0.25, 0.25),
        children=(
            GuillotineNode(kind="leaf", leaf_idx=0, role="shipper"),
            GuillotineNode(kind="leaf", leaf_idx=1, role="consignee"),
            GuillotineNode(kind="leaf", leaf_idx=2, role="bl_number"),
            GuillotineNode(kind="leaf", leaf_idx=3, role="cargo_canvas"),
        ),
    )
    topo_bad = DecodedTopology(
        page_role="cover_bl",
        form_style="full_ruled",
        has_freight_grid=True,
        density_bucket="medium",
        cargo_cols=5,
        freight_cols=4,
        tree=root,
        leaf_roles=("shipper", "consignee", "bl_number", "cargo_canvas"),
    )
    ok_bad, reasons_bad = validate_generated_topology(topo_bad)
    assert not ok_bad
    assert "missing_freight_charges_owner_when_grid_true" in reasons_bad


def test_service_mode_counterfactual_sensitivity_five_modes() -> None:
    """C1: Five distinct top-level `serviceMode` targets produce 5 distinct PDFs & pass Gate-0."""
    _, scen, meta = sample_r35_document_spec(seed=404)
    modes = [
        {
            "loadMode": "FULL_CONTAINER_LOAD",
            "originHandover": "CONTAINER_YARD",
            "destinationHandover": "CONTAINER_YARD",
        },
        {
            "loadMode": "LESS_THAN_CONTAINER_LOAD",
            "originHandover": "CONTAINER_FREIGHT_STATION",
            "destinationHandover": "CONTAINER_FREIGHT_STATION",
        },
        {
            "loadMode": "FCL_TO_LCL",
            "originHandover": "CONTAINER_YARD",
            "destinationHandover": "CONTAINER_FREIGHT_STATION",
        },
        {
            "loadMode": "LCL_TO_FCL",
            "originHandover": "DOOR",
            "destinationHandover": "CONTAINER_YARD",
        },
        {"loadMode": "BREAKBULK", "originHandover": "PORT", "destinationHandover": "PORT"},
    ]
    rendered_texts: list[str] = []
    for sm in modes:
        t = dict(scen["target"])
        t["serviceMode"] = sm
        carrier = carrier_identity_from_r35_scenario(t, scen["render_options"], meta, seed=404)
        pkt = MultiPagePacketBlueprint(
            packet_id="pkt_sm",
            carrier=carrier,
            form_style="full_ruled",
            has_freight_grid=False,
            aspect_ratio=595.28 / 841.89,
            topology_mode="mode_a_lm",
            cover=_synthetic_cover_blueprint(has_freight_grid=False),
            riders=(_synthetic_rider_blueprint(),),
            legal_page=None,
        )
        bundle = clerk_fill_r35_packet(
            pkt,
            t,
            scen["render_options"],
            meta,
            document_id="doc_sm",
            seed=404,
            extra_rider_factory=lambda p, sd: _synthetic_rider_blueprint(f"dyn_{sd}"),
            validate=True,
        )
        assert bundle.conservation.conservation_ok, bundle.conservation.missing_facts
        pages_dict = _vector_doc_to_pages_dict(bundle.document_spec)
        ev_fails = audit_r35_post_ocr_evidence(bundle.target, pages_dict)
        assert ev_fails == [], f"Unexpected Gate-0 failures for {sm}: {ev_fails}"
        rendered_texts.append(
            "\n".join(ln.text for pg in bundle.document_spec.pages for ln in pg.text_lines)
        )
    assert len(set(rendered_texts)) == 5


def test_bare_under_hdr_emits_header_unit_or_inline_fallback() -> None:
    """C7: `bare_under_hdr` must emit matching header unit tag OR fall back to inline units."""
    _, scen, meta = sample_r35_document_spec(seed=505)
    for unit_name, expected_tag in (("metric_tonne", "MT"), ("pound", "LBS"), ("kilogram", "KGS")):
        t = dict(scen["target"])
        g0 = dict(t["goodsItemDetails"][0])
        g0["grossWeight"] = {"value": 18450.5, "unit": unit_name}
        g0["netWeight"] = {"value": 16200.0, "unit": unit_name}
        t["goodsItemDetails"] = [g0, *t["goodsItemDetails"][1:]]
        opts = dict(scen["render_options"])
        opts["measure_surface_style"] = "bare_under_hdr"
        carrier = carrier_identity_from_r35_scenario(t, opts, meta, seed=505)

        # Case 1: With cargo_header -> header carries `(MT)` / `(LBS)` / `(KGS)` and Gate-0 passes
        pkt_hdr = MultiPagePacketBlueprint(
            packet_id="pkt_hdr",
            carrier=carrier,
            form_style="full_ruled",
            has_freight_grid=False,
            aspect_ratio=595.28 / 841.89,
            topology_mode="mode_a_lm",
            cover=_synthetic_cover_blueprint(has_freight_grid=False),
            riders=(_synthetic_rider_blueprint(),),
            legal_page=None,
        )
        b_hdr = clerk_fill_r35_packet(
            pkt_hdr,
            t,
            opts,
            meta,
            document_id="doc_hdr",
            seed=505,
            extra_rider_factory=lambda p, sd: _synthetic_rider_blueprint(f"dyn_{sd}"),
            validate=True,
        )
        p0_all = "\n".join(ln.text for ln in b_hdr.document_spec.pages[0].text_lines)
        assert f"({expected_tag})" in p0_all
        assert (
            audit_r35_post_ocr_evidence(
                b_hdr.target, _vector_doc_to_pages_dict(b_hdr.document_spec)
            )
            == []
        )

        # Case 2: Cover WITHOUT cargo_header -> MUST emit inline unit (zero unitless bare weight!)
        cov_no_hdr = _synthetic_cover_blueprint(has_freight_grid=False)
        cov_no_hdr = RenderPageBlueprint(
            page_id="cov_no_hdr",
            page_role=cov_no_hdr.page_role,
            form_style=cov_no_hdr.form_style,
            has_freight_grid=cov_no_hdr.has_freight_grid,
            aspect_ratio=cov_no_hdr.aspect_ratio,
            frame=cov_no_hdr.frame,
            regions=tuple(r for r in cov_no_hdr.regions if r.role != "cargo_header"),
            overlays=(),
            cargo_plan=cov_no_hdr.cargo_plan,
            freight_plan=None,
        )
        pkt_no_hdr = MultiPagePacketBlueprint(
            packet_id="pkt_no_hdr",
            carrier=carrier,
            form_style="full_ruled",
            has_freight_grid=False,
            aspect_ratio=595.28 / 841.89,
            topology_mode="mode_a_lm",
            cover=cov_no_hdr,
            riders=(_synthetic_rider_blueprint(),),
            legal_page=None,
        )
        b_no_hdr = clerk_fill_r35_packet(
            pkt_no_hdr,
            t,
            opts,
            meta,
            document_id="doc_no_hdr",
            seed=505,
            extra_rider_factory=lambda p, sd: _synthetic_rider_blueprint(f"dyn_{sd}"),
            validate=True,
        )
        assert (
            audit_r35_post_ocr_evidence(
                b_no_hdr.target, _vector_doc_to_pages_dict(b_no_hdr.document_spec)
            )
            == []
        )


def test_six_column_size_type_and_per_ctr_measures() -> None:
    """C8 & C9: 6-col split & dedicated-type plans emit sizeType 1x and render per_ctr_measures."""
    _, scen, meta = sample_r35_document_spec(seed=303)
    t = dict(scen["target"])
    ctrs = list(t["containerInformation"])[:3]
    t["containerInformation"] = ctrs
    opts = dict(scen["render_options"])
    opts["per_ctr_measures"] = {
        str(ctrs[0]["equipmentIdentifier"]): {
            "grossWeight": {"value": 11234.5, "unit": "kilogram"},
            "volume": {"value": 24.75, "unit": "cubic_metre"},
        }
    }
    carrier = carrier_identity_from_r35_scenario(t, opts, meta, seed=303)

    # 6-col split (container_id + seal_number + packages + description + gross_weight + measurement)
    plan_split6 = build_unified_table_column_plan(
        "cargo", 0.04, 0.96, [0.18, 0.30, 0.42, 0.72, 0.86]
    )
    assert any(c.semantic_function == "container_id" for c in plan_split6.columns)

    # 6-col with explicit `equipment_type` column
    plan_eqtype6 = TableColumnPlan(
        table_name="cargo",
        owner_x1=0.04,
        owner_x2=0.96,
        first_col_inset_norm=0.004,
        columns=(
            TableColumnSpec(0, "container_id", "CONTAINER NO.", 0.04, 0.18, "left", False, False),
            TableColumnSpec(1, "equipment_type", "SIZE/TYPE", 0.18, 0.28, "left", True, True),
            TableColumnSpec(2, "seal_number", "SEAL NO.", 0.28, 0.40, "left", True, True),
            TableColumnSpec(3, "description", "DESCRIPTION", 0.40, 0.72, "left", True, True),
            TableColumnSpec(4, "gross_weight", "GROSS WT", 0.72, 0.85, "right", True, True),
            TableColumnSpec(5, "measurement", "MEAS", 0.85, 0.96, "right", True, True),
        ),
    )

    for plan in (plan_split6, plan_eqtype6):
        base_cov = _synthetic_cover_blueprint(has_freight_grid=False, cargo_h=0.34)
        cov = RenderPageBlueprint(
            page_id="cov_6c",
            page_role=base_cov.page_role,
            form_style=base_cov.form_style,
            has_freight_grid=False,
            aspect_ratio=base_cov.aspect_ratio,
            frame=base_cov.frame,
            regions=base_cov.regions,
            overlays=(),
            cargo_plan=plan,
            freight_plan=None,
        )
        pkt = MultiPagePacketBlueprint(
            packet_id="pkt_6c",
            carrier=carrier,
            form_style="full_ruled",
            has_freight_grid=False,
            aspect_ratio=595.28 / 841.89,
            topology_mode="mode_a_lm",
            cover=cov,
            riders=(_synthetic_rider_blueprint(),),
            legal_page=None,
        )
        bundle = clerk_fill_r35_packet(
            pkt,
            t,
            opts,
            meta,
            document_id="doc_6c",
            seed=303,
            extra_rider_factory=lambda p, sd: _synthetic_rider_blueprint(f"dyn_{sd}"),
            validate=True,
        )
        assert bundle.conservation.conservation_ok, bundle.conservation.missing_facts
        all_txt = "\n".join(ln.text for pg in bundle.document_spec.pages for ln in pg.text_lines)
        assert "11,234.5" in all_txt or "11234.5" in all_txt
        assert "24.75" in all_txt
        assert (
            audit_r35_post_ocr_evidence(
                bundle.target, _vector_doc_to_pages_dict(bundle.document_spec)
            )
            == []
        )


def test_freight_grid_no_prepaid_fabrication_when_arrangement_absent() -> None:
    """C10: Freight grid with `paymentArrangement=None` must NEVER fabricate PREPAID charges."""
    _, scen, meta = sample_r35_document_spec(seed=606)
    t = dict(scen["target"])
    t["freight"] = {"paymentPlace": {"name": "ROTTERDAM"}}
    carrier = carrier_identity_from_r35_scenario(t, scen["render_options"], meta, seed=606)
    pkt = MultiPagePacketBlueprint(
        packet_id="pkt_frt_none",
        carrier=carrier,
        form_style="full_ruled",
        has_freight_grid=True,
        aspect_ratio=595.28 / 841.89,
        topology_mode="mode_a_lm",
        cover=_synthetic_cover_blueprint(has_freight_grid=True),
        riders=(),
        legal_page=None,
    )
    bundle = clerk_fill_r35_packet(
        pkt,
        t,
        scen["render_options"],
        meta,
        document_id="doc_frt_none",
        seed=606,
        extra_rider_factory=lambda p, sd: _synthetic_rider_blueprint(f"dyn_{sd}"),
        validate=True,
    )
    ev_fails = audit_r35_post_ocr_evidence(
        bundle.target, _vector_doc_to_pages_dict(bundle.document_spec)
    )
    assert ev_fails == [], ev_fails


def test_deferred_page_counter_and_zero_progress_rider_guard() -> None:
    """R3: Dropped riders must leave zero stale wrapped counters; empty riders must never loop."""
    _, scen, meta = sample_r35_document_spec(seed=101)
    t = dict(scen["target"])
    # Make scenario tiny (1 container) so planned rider is dropped cleanly
    t["containerInformation"] = list(t.get("containerInformation") or [])[:1]
    opts = dict(scen["render_options"])
    opts["delivery_agent_on_rider"] = False
    opts["party_id_mentions"] = {}
    carrier = carrier_identity_from_r35_scenario(t, opts, meta, seed=101)

    # Narrow page_number slot on cover (width 0.06) that previously wrapped `PAGE 1` / `OF 2`!
    base_cov = _synthetic_cover_blueprint(has_freight_grid=False, cargo_h=0.34)
    # Give service mode its own slot. Without it this shipment needs a genuine
    # continuation for that value alone, so the drop-rider path never runs.
    narrow_regs = (
        *(
            RenderRegionSpec(r.region_id, r.role, r.region_kind, (0.90, 0.85, 0.96, 0.95), r.borders)
            if r.role == "page_number"
            else r
            for r in base_cov.regions
            if r.role != "export_refs"
        ),
        RenderRegionSpec(
            "R07", "export_refs", "field_box", (0.50, 0.17, 0.96, 0.22), (True,) * 4
        ),
        RenderRegionSpec(
            "R22", "movement_or_service_type", "field_box", (0.50, 0.22, 0.96, 0.27), (True,) * 4
        ),
    )
    cov_narrow = RenderPageBlueprint(
        page_id="cov_narrow_pn",
        page_role=base_cov.page_role,
        form_style=base_cov.form_style,
        has_freight_grid=False,
        aspect_ratio=base_cov.aspect_ratio,
        frame=base_cov.frame,
        regions=narrow_regs,
        overlays=(),
        cargo_plan=base_cov.cargo_plan,
        freight_plan=None,
    )
    pkt = MultiPagePacketBlueprint(
        packet_id="pkt_drop_rider",
        carrier=carrier,
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=595.28 / 841.89,
        topology_mode="mode_a_lm",
        cover=cov_narrow,
        riders=(_synthetic_rider_blueprint(),),
        legal_page=None,
    )
    bundle = clerk_fill_r35_packet(
        pkt, t, opts, meta, document_id="doc_pn", seed=101, validate=True
    )
    assert bundle.pages_rendered == 1
    p0_lines = [ln.text for ln in bundle.document_spec.pages[0].text_lines]
    assert all("OF 2" not in ln for ln in p0_lines)
    assert (
        audit_r35_post_ocr_evidence(bundle.target, _vector_doc_to_pages_dict(bundle.document_spec))
        == []
    )

    # Zero-progress rider guard: planned rider has NO cargo_canvas -> must NOT emit blank rider!
    _, scen303, meta303 = sample_r35_document_spec(seed=303)
    c303 = carrier_identity_from_r35_scenario(
        scen303["target"], scen303["render_options"], meta303, seed=303
    )
    broken_rider = RenderPageBlueprint(
        page_id="broken_rider",
        page_role="continuation_rider",
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=595.28 / 841.89,
        frame=(0.04, 0.05, 0.96, 0.94),
        regions=(
            RenderRegionSpec(
                "BR1",
                "document_title",
                "document_title",
                (0.04, 0.05, 0.96, 0.12),
                (True, True, True, True),
            ),
        ),
        overlays=(),
        cargo_plan=None,
        freight_plan=None,
    )
    pkt_broken = MultiPagePacketBlueprint(
        packet_id="pkt_broken_rider",
        carrier=c303,
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=595.28 / 841.89,
        topology_mode="mode_a_lm",
        cover=_synthetic_cover_blueprint(has_freight_grid=False, cargo_h=0.12),
        riders=(broken_rider,),
        legal_page=None,
    )
    b_broken = clerk_fill_r35_packet(
        pkt_broken,
        scen303["target"],
        scen303["render_options"],
        meta303,
        document_id="doc_broken",
        seed=303,
        extra_rider_factory=None,
        validate=True,
    )
    assert b_broken.pages_rendered == 1  # Never emitted the zero-progress blank rider!
    assert not b_broken.conservation.conservation_ok  # Loudly flagged unplaced overflow!


def test_phantom_brand_mention_prevented_on_tiny_brand_box() -> None:
    """C6: Tiny unrenderable `brand_logo` box must NOT emit a phantom `carrierName` mention."""
    _, scen, meta = sample_r35_document_spec(seed=707)
    t = dict(scen["target"])
    tr = dict(t["transport"])
    tr["carrierName"] = "MERIDIAN GLOBAL MARITIME LINES"
    t["transport"] = tr
    carrier = carrier_identity_from_r35_scenario(t, scen["render_options"], meta, seed=707)
    base_cov = _synthetic_cover_blueprint(has_freight_grid=False)
    # Keep tiny unrenderable brand_logo (0.04x0.008) & remove carrier_header_info and signature
    mod_regs = []
    for r in base_cov.regions:
        if r.role in ("carrier_header_info", "signature"):
            continue
        if r.role == "brand_logo":
            mod_regs.append(
                RenderRegionSpec(
                    r.region_id, r.role, r.region_kind, (0.50, 0.05, 0.54, 0.058), r.borders
                )
            )
        else:
            mod_regs.append(r)
    cov = RenderPageBlueprint(
        page_id="cov_tiny_brand",
        page_role=base_cov.page_role,
        form_style=base_cov.form_style,
        has_freight_grid=False,
        aspect_ratio=base_cov.aspect_ratio,
        frame=base_cov.frame,
        regions=tuple(mod_regs),
        overlays=(),
        cargo_plan=base_cov.cargo_plan,
        freight_plan=None,
    )
    pkt = MultiPagePacketBlueprint(
        packet_id="pkt_tiny_brand",
        carrier=carrier,
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=595.28 / 841.89,
        topology_mode="mode_a_lm",
        cover=cov,
        riders=(_synthetic_rider_blueprint(),),
        legal_page=None,
    )
    bundle = clerk_fill_r35_packet(
        pkt,
        t,
        scen["render_options"],
        meta,
        document_id="doc_tiny_brand",
        seed=707,
        extra_rider_factory=lambda p, sd: _synthetic_rider_blueprint(f"dyn_{sd}"),
        validate=True,
    )
    assert bundle.conservation.conservation_ok
    p0_txt = "\n".join(ln.text for ln in bundle.document_spec.pages[0].text_lines)
    assert "MERIDIAN GLOBAL MARITIME LINES" in p0_txt


def test_gate0_evidence_adversarial_corruption_challenge_100_cases() -> None:
    """R4: Clean upgraded docs must pass 100%, while 100/100 adversarial corruptions must fail."""
    clean_bundles: list[tuple[dict[str, object], dict[str, list[dict[str, object]]]]] = []
    for idx in range(20):
        sd = 9100 + idx * 13
        _, scen, meta = sample_r35_document_spec(seed=sd)
        t = dict(scen["target"])
        # Ensure every test case exercises serviceMode, originals, weight, container, and party IDs
        t["serviceMode"] = {
            "loadMode": "FULL_CONTAINER_LOAD",
            "originHandover": "CONTAINER_YARD",
            "destinationHandover": "DOOR",
        }
        t["numberOfOriginals"] = 3
        carrier = carrier_identity_from_r35_scenario(t, scen["render_options"], meta, seed=sd)
        pkt = MultiPagePacketBlueprint(
            packet_id=f"pkt_adv_{idx}",
            carrier=carrier,
            form_style="full_ruled",
            has_freight_grid=(t.get("freight") is not None),
            aspect_ratio=595.28 / 841.89,
            topology_mode="mode_a_lm",
            cover=_synthetic_cover_blueprint(has_freight_grid=(t.get("freight") is not None)),
            riders=(_synthetic_rider_blueprint(),),
            legal_page=None,
        )
        bundle = clerk_fill_r35_packet(
            pkt,
            t,
            scen["render_options"],
            meta,
            document_id=f"doc_adv_{idx}",
            seed=sd,
            extra_rider_factory=lambda p, s: _synthetic_rider_blueprint(f"dyn_{s}"),
            validate=True,
        )
        assert bundle.conservation.conservation_ok, bundle.conservation.missing_facts
        pages_d = _vector_doc_to_pages_dict(bundle.document_spec)
        fails = audit_r35_post_ocr_evidence(bundle.target, pages_d)
        assert fails == [], f"Clean doc {idx} failed Gate-0: {fails}"
        clean_bundles.append((bundle.target, pages_d))

    # Inject 5 adversarial corruptions per doc = 100 total corruptions; ALL 100 MUST BE CAUGHT!
    caught = 0
    total = 0
    for target_clean, pages_clean in clean_bundles:
        # 1. Tamper serviceMode -> LCL / CFS-CFS (never rendered in doc!)
        t1 = dict(target_clean)
        t1["serviceMode"] = {
            "loadMode": "LESS_THAN_CONTAINER_LOAD",
            "originHandover": "CONTAINER_FREIGHT_STATION",
            "destinationHandover": "CONTAINER_FREIGHT_STATION",
        }
        total += 1
        if audit_r35_post_ocr_evidence(t1, pages_clean):
            caught += 1

        # 2. Tamper numberOfOriginals -> 0 (while cover says THREE / 3!)
        t2 = dict(target_clean)
        t2["numberOfOriginals"] = 0
        total += 1
        if audit_r35_post_ocr_evidence(t2, pages_clean):
            caught += 1

        # 3. Strip all weight units (including glued `14250KGS` / `28.0MT` / `23243LB`!)
        _strip_wt_re = re.compile(
            r"(?:\b|(?<=\d))(?:KGS?|M\.?T\.?|MT|TONNES?|TONS?|TON|LBS?|LB|POUNDS?|KILOGRAMS?)\b",
            re.IGNORECASE,
        )
        p3 = {
            "pages": [
                {
                    **pg,
                    "regions": [
                        {
                            **r,
                            "text": _strip_wt_re.sub("", str(r["text"])),
                        }
                        for r in pg["regions"]
                    ],
                }
                for pg in pages_clean["pages"]
            ]
        }
        total += 1
        if audit_r35_post_ocr_evidence(target_clean, p3):
            caught += 1
        else:
            raise AssertionError(
                f"Missed corruption #3 (bare weight) on {target_clean.get('goodsItemDetails')}"
            )

        # 4. Corrupt container typeCategory -> PRESSURIZED_TANK (while doc has DRY/REEFER!)
        t4 = dict(target_clean)
        ctrs4 = list(t4.get("containerInformation") or [])  # type: ignore[arg-type]
        if ctrs4:
            c0 = dict(ctrs4[0])
            c0["typeCategory"] = "PRESSURIZED_TANK"
            t4["containerInformation"] = [c0, *ctrs4[1:]]
        else:
            t4["containerInformation"] = [
                {
                    "equipmentIdentifier": "MSKU9999999",
                    "sizeCategory": "TWENTY_FOOT_STANDARD_HEIGHT",
                    "typeCategory": "PRESSURIZED_TANK",
                }
            ]
        total += 1
        if audit_r35_post_ocr_evidence(t4, pages_clean):
            caught += 1
        else:
            raise AssertionError(
                f"Missed corruption #4 (sizeType) on {t4.get('containerInformation')}"
            )

        # 5. Inject stale wrapped `PAGE 1` + `OF 9` counter OR swapped shipper ID prefix
        p5_pages = [
            {
                **pg,
                "regions": [
                    *pg["regions"],
                    {"index": 9998, "text": "PAGE 1", "box": [0.90, 0.90, 0.95, 0.92]},
                    {"index": 9999, "text": "OF 9", "box": [0.90, 0.92, 0.95, 0.94]},
                ]
                if pi == 0
                else list(pg["regions"]),
            }
            for pi, pg in enumerate(pages_clean["pages"])
        ]
        total += 1
        if audit_r35_post_ocr_evidence(target_clean, {"pages": p5_pages}):
            caught += 1

    assert total == 100
    assert caught == 100, f"Only caught {caught}/100 adversarial corruptions!"


def test_party_id_role_swap_caught_and_master_bl_originals_overflow() -> None:
    """C5, C11, C12, R4: Verify MASTER_BILL_OF_LADING title, originals overflow & swap catch."""
    _, scen, meta = sample_r35_document_spec(seed=808)
    t = dict(scen["target"])
    t["documentType"] = "MASTER_BILL_OF_LADING"
    t["numberOfOriginals"] = 3
    pts = dict(t["parties"])
    sh = dict(pts["shipper"])
    sh["partyIdentifiers"] = [{"identifierType": "VALUE_ADDED_TAX_NUMBER", "value": "DE998877665"}]
    pts["shipper"] = sh
    t["parties"] = pts
    opts = dict(scen["render_options"])
    opts["party_id_mentions"] = {"shipper": ["CARGO_BODY"]}
    carrier = carrier_identity_from_r35_scenario(t, opts, meta, seed=808)

    # Remove `num_originals` box from cover -> must spill explicitly with FactMention!
    base_cov = _synthetic_cover_blueprint(has_freight_grid=False)
    cov_no_orig = RenderPageBlueprint(
        page_id="cov_no_orig",
        page_role=base_cov.page_role,
        form_style=base_cov.form_style,
        has_freight_grid=False,
        aspect_ratio=base_cov.aspect_ratio,
        frame=base_cov.frame,
        regions=tuple(r for r in base_cov.regions if r.role != "num_originals"),
        overlays=(),
        cargo_plan=base_cov.cargo_plan,
        freight_plan=None,
    )
    pkt = MultiPagePacketBlueprint(
        packet_id="pkt_mbl",
        carrier=carrier,
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=595.28 / 841.89,
        topology_mode="mode_a_lm",
        cover=cov_no_orig,
        riders=(_synthetic_rider_blueprint(),),
        legal_page=None,
    )
    bundle = clerk_fill_r35_packet(
        pkt,
        t,
        opts,
        meta,
        document_id="doc_mbl",
        seed=808,
        extra_rider_factory=lambda p, sd: _synthetic_rider_blueprint(f"dyn_{sd}"),
        validate=True,
    )
    assert bundle.conservation.conservation_ok, bundle.conservation.missing_facts
    p0_txt = " ".join(ln.text for ln in bundle.document_spec.pages[0].text_lines)
    assert "MASTER BILL OF LADING" in " ".join(p0_txt.upper().split())
    pages_d = _vector_doc_to_pages_dict(bundle.document_spec)
    assert audit_r35_post_ocr_evidence(bundle.target, pages_d) == []

    # Swap shipper ID line prefix to CONSIGNEE -> Gate-0 MUST catch `party_id_role_swap`!
    swapped_pages = {
        "pages": [
            {
                **pg,
                "regions": [
                    {**r, "text": "CONSIGNEE VAT: DE998877665"}
                    if "DE998877665" in str(r["text"])
                    else r
                    for r in pg["regions"]
                ],
            }
            for pg in pages_d["pages"]
        ]
    }
    swap_fails = audit_r35_post_ocr_evidence(bundle.target, swapped_pages)
    assert any(f.startswith("party_id_role_swap:") for f in swap_fails), swap_fails


def test_phase2b_dg_packing_group_and_zero_raw_enum_leaks() -> None:
    """Phase 2b: HIGH/MEDIUM/LOW_DANGER map to I/II/III with zero raw enum tokens across docs."""
    raw_enum_re = re.compile(
        r"\b(?:HIGH_DANGER|MEDIUM_DANGER|LOW_DANGER|GROUP_I|GROUP_II|GROUP_III|"
        r"FORTY_FOOT|TWENTY_FOOT|GENERAL_PURPOSE|FULL_CONTAINER_LOAD|CONTAINER_YARD|"
        r"FREE_IN|FREE_OUT|PAYABLE_ELSEWHERE|THIRD_PARTY)\b"
    )
    for pg_enum, expected_rom in (
        ("HIGH_DANGER", "PG I"),
        ("MEDIUM_DANGER", "PG II"),
        ("LOW_DANGER", "PG III"),
    ):
        _, scen, meta = sample_r35_document_spec(seed=1414)
        t = dict(scen["target"])
        g0 = dict(t["goodsItemDetails"][0])
        g0["dangerousGoods"] = [
            {
                "unNumber": "1993",
                "hazardCategory": "CLASS_3",
                "packingGroupCategory": pg_enum,
                "properShippingName": "FLAMMABLE LIQUID, N.O.S.",
            }
        ]
        t["goodsItemDetails"] = [g0, *t["goodsItemDetails"][1:]]
        carrier = carrier_identity_from_r35_scenario(t, scen["render_options"], meta, seed=1414)
        pkt = MultiPagePacketBlueprint(
            packet_id=f"pkt_dg_{pg_enum}",
            carrier=carrier,
            form_style="full_ruled",
            has_freight_grid=False,
            aspect_ratio=595.28 / 841.89,
            topology_mode="mode_a_lm",
            cover=_synthetic_cover_blueprint(has_freight_grid=False),
            riders=(_synthetic_rider_blueprint(),),
            legal_page=None,
        )
        bundle = clerk_fill_r35_packet(
            pkt,
            t,
            scen["render_options"],
            meta,
            document_id=f"doc_dg_{pg_enum}",
            seed=1414,
            extra_rider_factory=lambda p, sd: _synthetic_rider_blueprint(f"dyn_{sd}"),
            validate=True,
        )
        full_txt = "\n".join(ln.text for pg in bundle.document_spec.pages for ln in pg.text_lines)
        assert expected_rom in full_txt
        assert raw_enum_re.search(full_txt) is None, (
            f"Raw enum leaked: {raw_enum_re.findall(full_txt)}"
        )


def test_phase2b_narrow_atomic_columns_and_unbroken_service_mode_and_notify_importer() -> None:
    """Phase 2b: Narrow TYPE/WEIGHT columns never split mid-token; FREE_IN/CY stays single-line."""
    _, scen, meta = sample_r35_document_spec(seed=2025)
    t = dict(scen["target"])
    t["serviceMode"] = {
        "originHandover": "FREE_IN",
        "destinationHandover": "CONTAINER_YARD",
    }
    g0 = dict(t["goodsItemDetails"][0])
    g0["grossWeight"] = {"value": 161657.0, "unit": "kilogram"}
    t["goodsItemDetails"] = [g0, *t["goodsItemDetails"][1:]]
    t["containerInformation"] = [
        {
            "equipmentIdentifier": "VECU9089050",
            "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
            "typeCategory": "GENERAL_PURPOSE",
            "seals": [{"sealNumber": "MF8438157"}],
        }
    ]
    # Non-bank consignee + notify party with in-box IMPORTER_EXPORTER_REGISTRATION_NUMBER
    pts = dict(t["parties"])
    pts["consignee"] = {
        "name": "GULF HORIZON PETROCHEMICALS FZE",
        "addressLine": "JEBEL ALI FREE ZONE, DUBAI, UAE",
        "country": "UNITED ARAB EMIRATES",
    }
    pts["notifyParties"] = [
        {
            "name": "AL RAWDA MARINE EST.",
            "addressLine": "PLOT 152, AL AIN, UAE",
            "country": "UNITED ARAB EMIRATES",
            "partyIdentifiers": [
                {
                    "identifierType": "IMPORTER_EXPORTER_REGISTRATION_NUMBER",
                    "value": "AE96860698",
                }
            ],
        }
    ]
    t["parties"] = pts
    opts = dict(scen["render_options"])
    opts["party_id_mentions"] = {"notifyParties": ["PARTY_BOX"]}
    opts["measure_surface_style"] = "space"

    # Build a cover with a narrow 6-col table (5.5% TYPE col, 6.0% GROSS WEIGHT col)
    base_cov = _synthetic_cover_blueprint(has_freight_grid=False)
    narrow_plan = build_unified_table_column_plan(
        "cargo", 0.04, 0.96, [0.18, 0.28, 0.72, 0.78, 0.86]
    )
    cov_narrow = RenderPageBlueprint(
        page_id="cov_narrow",
        page_role=base_cov.page_role,
        form_style=base_cov.form_style,
        has_freight_grid=False,
        aspect_ratio=base_cov.aspect_ratio,
        frame=base_cov.frame,
        regions=base_cov.regions,
        overlays=(),
        cargo_plan=narrow_plan,
        freight_plan=None,
    )
    carrier = carrier_identity_from_r35_scenario(t, opts, meta, seed=2025)
    pkt = MultiPagePacketBlueprint(
        packet_id="pkt_narrow",
        carrier=carrier,
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=595.28 / 841.89,
        topology_mode="mode_a_lm",
        cover=cov_narrow,
        riders=(_synthetic_rider_blueprint(),),
        legal_page=None,
    )
    bundle = clerk_fill_r35_packet(
        pkt,
        t,
        opts,
        meta,
        document_id="doc_narrow",
        seed=2025,
        extra_rider_factory=lambda p, sd: _synthetic_rider_blueprint(f"dyn_{sd}"),
        validate=True,
    )
    assert bundle.conservation.conservation_ok, bundle.conservation.missing_facts
    pages_d = _vector_doc_to_pages_dict(bundle.document_spec)
    assert audit_r35_post_ocr_evidence(bundle.target, pages_d) == []

    # Verify shipper with IMPORTER prefix STILL fails Gate-0!
    bad_pages = {
        "pages": [
            {
                **pg,
                "regions": [
                    *pg["regions"],
                    {
                        "index": 9990,
                        "text": "IMPORTER REG. NO.: SHP999111",
                        "box": [0.1, 0.5, 0.4, 0.52],
                    },
                ]
                if pi == 0
                else list(pg["regions"]),
            }
            for pi, pg in enumerate(pages_d["pages"])
        ]
    }
    t_bad = dict(bundle.target)
    pts_bad = dict(t_bad["parties"])
    sh_bad = dict(pts_bad["shipper"])
    sh_bad["partyIdentifiers"] = [
        {"identifierType": "IMPORTER_EXPORTER_REGISTRATION_NUMBER", "value": "SHP999111"}
    ]
    pts_bad["shipper"] = sh_bad
    t_bad["parties"] = pts_bad
    bad_fails = audit_r35_post_ocr_evidence(t_bad, bad_pages)
    assert any(f.startswith("party_id_role_swap:shipper[0]") for f in bad_fails), bad_fails


def test_phase2b_duplex_dense_legal_rider_occupancy_and_packet_builder() -> None:
    """Phase 2b: Duplex [cover, legal, rider, legal], dense T&C, 40-80% rider & page_bucket."""
    # Verify build_packet_request_from_r35 spans 1..5 pages across realistic scenarios
    page_counts: set[int] = set()
    for i in range(40):
        cond, sc, rm = sample_r35_document_spec(seed=5000 + i * 19)
        req = build_packet_request_from_r35(
            packet_id=f"req_{i}",
            condition=cond,
            target=sc["target"],
            render_options=sc["render_options"],
            render_meta=rm,
            seed=5000 + i * 19,
        )
        page_counts.add(1 + req.n_riders + req.effective_n_legal())
    assert {1, 2, 3}.issubset(page_counts), f"Expected 1,2,3+ page requests, got {page_counts}"

    # Verify duplex 4-page packet [cover, legal_1, rider, legal_2] renders cleanly with dense T&C
    # and rider middle-band (40-80%) occupancy!
    _, scen, meta = sample_r35_document_spec(seed=303)
    t = dict(scen["target"])
    carrier = carrier_identity_from_r35_scenario(t, scen["render_options"], meta, seed=303)
    pkt = MultiPagePacketBlueprint(
        packet_id="pkt_duplex4",
        carrier=carrier,
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=595.28 / 841.89,
        topology_mode="mode_a_lm",
        cover=_synthetic_cover_blueprint(has_freight_grid=False),
        riders=(_synthetic_rider_blueprint("r1"),),
        legal_page=_synthetic_legal_blueprint("leg1"),
        extra_legal_pages=(_synthetic_legal_blueprint("leg2"),),
        duplex_legal_after_cover=True,
        populate_planned_riders=True,
    )
    bundle = clerk_fill_r35_packet(
        pkt,
        t,
        scen["render_options"],
        meta,
        document_id="doc_duplex4",
        seed=303,
        extra_rider_factory=lambda p, sd: _synthetic_rider_blueprint(f"dyn_{sd}"),
        validate=True,
    )
    assert bundle.conservation.conservation_ok, bundle.conservation.missing_facts
    assert bundle.pages_rendered >= 4
    roles = [pg.page_role for pg in bundle.document_spec.pages]
    assert roles[0] == "cover_bl"
    assert roles[1] == "legal_terms"
    assert roles[2] == "continuation_rider"
    assert roles[3] == "legal_terms"
    # Legal sheet must carry authentic dense/medium multi-clause volume (>= 7,000 chars)
    leg1_chars = sum(len(ln.text) for ln in bundle.document_spec.pages[1].text_lines)
    assert leg1_chars >= 7000, f"Expected rich reverse T&C page, got only {leg1_chars} chars"
    # Rider page must populate the 40-80% middle vertical band!
    rider_pg = bundle.document_spec.pages[2]
    mid_lines = [
        ln
        for ln in rider_pg.text_lines
        if 0.40 <= 0.5 * (ln.y1 + ln.y2) <= 0.80 and ln.text.strip()
    ]
    assert len(mid_lines) >= 3, f"Rider middle 40-80% band sparse: {len(mid_lines)} lines"
    pages_d = _vector_doc_to_pages_dict(bundle.document_spec)
    assert audit_r35_post_ocr_evidence(bundle.target, pages_d) == []


def test_phase2c_within_doc_clerk_consistency_and_column_aligned_rider_and_no_page_dup() -> None:
    """Clerk locks size/seal/unit/decimal style per doc, aligns rider tables & avoids PAGE PAGE."""
    _, scen, meta = sample_r35_document_spec(seed=4141)
    t = dict(scen["target"])
    # Build 5 identical 40'HC containers with whole-number weights & unowned seals
    t["containerInformation"] = [
        {
            "equipmentIdentifier": eq_id,
            "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
            "typeCategory": "GENERAL_PURPOSE",
            "seals": [{"sealNumber": f"SL70000{i}"}],
        }
        for i, eq_id in enumerate(
            ("MSCU1234561", "MSCU1234562", "MSCU1234563", "MSCU1234564", "MSCU1234565")
        )
    ]
    g0 = dict(t["goodsItemDetails"][0])
    g0["description"] = (
        "INDUSTRIAL ELECTRO-MECHANICAL COMPRESSOR ASSEMBLIES AND SPARE PARTS "
        "PACKED IN EXPORT-GRADE FUMIGATED WOODEN CRATES PER PROFORMA INVOICE 2026-9910 "
        "INCLUDING MOUNTING BRACKETS, CONTROL PANELS AND CALIBRATION CERTIFICATES"
    )
    g0["grossWeight"] = {"value": 100000.0, "unit": "kilogram"}
    g0["volume"] = {"value": 150.0, "unit": "cubic_metre"}
    g0["numberAndTypeOfPackages"] = [
        {"packageQuantity": 550, "packageFamily": "CRATE", "packageMaterial": "WOOD"}
    ]
    g0["splitGoodsPlacement"] = [
        {"equipmentIdentifier": c["equipmentIdentifier"], "packageQuantity": 100 + i * 5}
        for i, c in enumerate(t["containerInformation"])
    ]
    t["goodsItemDetails"] = [g0]
    opts = dict(scen["render_options"])
    opts["measure_surface_style"] = "space"
    opts["per_ctr_measures"] = {
        c["equipmentIdentifier"]: {
            "grossWeight": {"value": 20000.0 + i * 100.0, "unit": "kilogram"},
            "volume": {"value": 30.0, "unit": "cubic_metre"},
        }
        for i, c in enumerate(t["containerInformation"])
    }
    # Force an ordinary consignee with a notify party ID to verify zero `NOTIFY` prefix shortcut!
    pts = dict(t["parties"])
    pts["consignee"] = {
        "name": "NORDIC ENGINEERING GMBH",
        "addressLine": "HAFENSTRASSE 12, HAMBURG, GERMANY",
        "country": "GERMANY",
    }
    pts["notifyParties"] = [
        {
            "name": "HANSEATIC LOGISTICS AG",
            "addressLine": "SPEICHERSTADT 4, HAMBURG, GERMANY",
            "country": "GERMANY",
            "partyIdentifiers": [
                {"identifierType": "VALUE_ADDED_TAX_NUMBER", "value": "DE298811223"}
            ],
        }
    ]
    t["parties"] = pts
    opts["party_id_mentions"] = {"notifyParties": ["CARGO_BODY"]}

    carrier = carrier_identity_from_r35_scenario(t, opts, meta, seed=4141)
    pkt = MultiPagePacketBlueprint(
        packet_id="pkt_consistency",
        carrier=carrier,
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=595.28 / 841.89,
        topology_mode="mode_a_lm",
        cover=_synthetic_cover_blueprint(has_freight_grid=False),
        riders=(_synthetic_rider_blueprint("r_cons"),),
        legal_page=None,
        populate_planned_riders=True,
    )
    bundle = clerk_fill_r35_packet(
        pkt,
        t,
        opts,
        meta,
        document_id="doc_consistency",
        seed=4141,
        extra_rider_factory=lambda p, sd: _synthetic_rider_blueprint(f"dyn_{sd}"),
        validate=True,
    )
    assert bundle.conservation.conservation_ok, bundle.conservation.missing_facts
    pages_d = _vector_doc_to_pages_dict(bundle.document_spec)
    assert audit_r35_post_ocr_evidence(bundle.target, pages_d) == []

    # 1. Zero duplicate `PAGE PAGE` across all pages!
    for pg in bundle.document_spec.pages:
        joined = " ".join(ln.text.strip() for ln in pg.text_lines)
        assert not re.search(r"\bPAGE\s+PAGE\s+\d+\s+OF\s+\d+", joined, re.I), joined

    # 2. Zero `NOTIFY` prefix before notify VAT ID on ordinary-consignee bill!
    all_lines = [ln.text for pg in bundle.document_spec.pages for ln in pg.text_lines]
    vat_lines = [ln for ln in all_lines if "DE298811223" in ln]
    assert vat_lines, "Expected notify VAT ID to render"
    assert not any("NOTIFY" in ln.upper() for ln in vat_lines), vat_lines

    # 3. Within-document consistency: all 5 identical 40'HC rows share ONE size/type surface,
    #    ONE unowned seal prefix, and ONE weight unit surface!
    doc_style = _sample_doc_formatting_style(random.Random(4141), "space")
    rows = _prepare_container_rows(t, opts, random.Random(4141), doc_style=doc_style)
    assert len({r.size_type_str for r in rows}) == 1, [r.size_type_str for r in rows]
    assert len({r.seal_lines[0].replace(f"SL70000{r.ctr_idx}", "") for r in rows}) == 1
    wt_units = {r.gross_str.split()[-1] for r in rows}
    assert len(wt_units) == 1, wt_units
    wt_has_dec = {"." in r.gross_str for r in rows}
    assert len(wt_has_dec) == 1, [r.gross_str for r in rows]


def test_phase2c_render_options_desc_rider_split_and_cross_page_repeat() -> None:
    """Honors desc_on_rider_only, desc_split_p0_rider, and cross_page_ctr_repeat cleanly."""
    _, scen, meta = sample_r35_document_spec(seed=5252)
    base_t = dict(scen["target"])
    g0 = dict(base_t["goodsItemDetails"][0])
    g0["description"] = "PRECISION HYDRAULIC VALVES; STAINLESS MANIFOLDS; PRESSURE GAUGES; SEALS"
    base_t["goodsItemDetails"] = [g0]
    base_t["containerInformation"] = [
        {
            "equipmentIdentifier": "TCNU7654321",
            "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
            "typeCategory": "GENERAL_PURPOSE",
            "seals": [{"sealNumber": "AB112233"}],
        },
        {
            "equipmentIdentifier": "TCNU7654322",
            "sizeCategory": "TWENTY_FOOT_STANDARD_HEIGHT",
            "typeCategory": "GENERAL_PURPOSE",
            "seals": [{"sealNumber": "AB445566"}],
        },
    ]
    g0["numberAndTypeOfPackages"] = [
        {"packageQuantity": 205, "packageFamily": "CARTON", "packageMaterial": "CARDBOARD"}
    ]
    g0["splitGoodsPlacement"] = [
        {"equipmentIdentifier": "TCNU7654321", "packageQuantity": 120},
        {"equipmentIdentifier": "TCNU7654322", "packageQuantity": 85},
    ]

    # Case 1: desc_on_rider_only + cross_page_ctr_repeat
    opts1 = {
        **scen["render_options"],
        "desc_on_rider_only": True,
        "desc_split_p0_rider": False,
        "cross_page_ctr_repeat": True,
    }
    carrier = carrier_identity_from_r35_scenario(base_t, opts1, meta, seed=5252)
    pkt = MultiPagePacketBlueprint(
        packet_id="pkt_ro1",
        carrier=carrier,
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=595.28 / 841.89,
        topology_mode="mode_a_lm",
        cover=_synthetic_cover_blueprint(has_freight_grid=False),
        riders=(_synthetic_rider_blueprint("r_ro1"),),
        legal_page=None,
        populate_planned_riders=True,
    )
    b1 = clerk_fill_r35_packet(
        pkt,
        base_t,
        opts1,
        meta,
        document_id="doc_ro1",
        seed=5252,
        extra_rider_factory=lambda p, sd: _synthetic_rider_blueprint(f"dyn_{sd}"),
        validate=True,
    )
    assert b1.conservation.conservation_ok, b1.conservation.missing_facts
    assert b1.pages_rendered >= 2
    p0_txt = " ".join(ln.text for ln in b1.document_spec.pages[0].text_lines)
    p1_txt = " ".join(ln.text for ln in b1.document_spec.pages[1].text_lines)
    assert "PRECISION HYDRAULIC VALVES" not in p0_txt
    assert "PRECISION HYDRAULIC VALVES" in p1_txt
    # Repetition must preserve the entire ID, including its check digit.
    # Presentation may separate the prefix, serial and check digit.
    repeated_id = re.compile(r"\bTCNU[ -]?765432[ -]?1\b")
    for pg in b1.document_spec.pages[:2]:
        assert any(repeated_id.search(ln.text) for ln in pg.text_lines)
    assert audit_r35_post_ocr_evidence(b1.target, _vector_doc_to_pages_dict(b1.document_spec)) == []

    # Case 2: desc_split_p0_rider with disjoint_verbatim_segments
    opts2 = {
        **scen["render_options"],
        "desc_on_rider_only": False,
        "desc_split_p0_rider": True,
        "cross_page_ctr_repeat": False,
    }
    b2 = clerk_fill_r35_packet(
        pkt,
        base_t,
        opts2,
        meta,
        document_id="doc_ro2",
        seed=5253,
        extra_rider_factory=lambda p, sd: _synthetic_rider_blueprint(f"dyn_{sd}"),
        validate=True,
    )
    assert b2.conservation.conservation_ok, b2.conservation.missing_facts
    assert "goodsItemDetails[0].description" in b2.disjoint_verbatim_segments
    p0_2 = " ".join(ln.text for ln in b2.document_spec.pages[0].text_lines)
    p1_2 = " ".join(ln.text for ln in b2.document_spec.pages[1].text_lines)
    assert "PRECISION HYDRAULIC VALVES" in p0_2
    assert "PRESSURE GAUGES" in p1_2
    assert audit_r35_post_ocr_evidence(b2.target, _vector_doc_to_pages_dict(b2.document_spec)) == []


def test_phase2c_evidence_gate_catches_all_six_relational_and_numeric_adversarial_swaps() -> None:
    """Hardened Gate-0 rejects swapped seals, qty, sizeType, pid type, originals 1-of-3 & gross."""
    pages_clean = {
        "pages": [
            {
                "index": 0,
                "width": 1000.0,
                "height": 1400.0,
                "regions": [
                    {"index": 0, "text": "SHIPPER", "box": [0.05, 0.05, 0.45, 0.06]},
                    {"index": 14, "text": "ACME EXPORT", "box": [0.05, 0.061, 0.45, 0.078]},
                    {"index": 1, "text": "VAT NO.: DE111222333", "box": [0.05, 0.08, 0.45, 0.10]},
                    {"index": 2, "text": "CRN: HRB998877", "box": [0.05, 0.11, 0.45, 0.13]},
                    {"index": 3, "text": "NO. OF ORIGINAL B/LS", "box": [0.55, 0.05, 0.85, 0.07]},
                    {"index": 4, "text": "1 OF 3", "box": [0.55, 0.08, 0.70, 0.10]},
                    {
                        "index": 5,
                        "text": "GROSS WEIGHT: 25,400.00 KGS",
                        "box": [0.65, 0.20, 0.92, 0.22],
                    },
                    {"index": 6, "text": "MSCU1111111 40'HC", "box": [0.05, 0.40, 0.30, 0.42]},
                    {"index": 7, "text": "SEAL: SAAA111", "box": [0.32, 0.40, 0.50, 0.42]},
                    {"index": 8, "text": "120 CARTONS", "box": [0.52, 0.40, 0.70, 0.42]},
                    {"index": 9, "text": "MSCU2222222 20'GP", "box": [0.05, 0.50, 0.30, 0.52]},
                    {"index": 10, "text": "SEAL: SBBB222", "box": [0.32, 0.50, 0.50, 0.52]},
                    {"index": 11, "text": "85 CARTONS", "box": [0.52, 0.50, 0.70, 0.52]},
                    {"index": 12, "text": "PAGE", "box": [0.85, 0.02, 0.95, 0.04]},
                    {"index": 13, "text": "1 OF 1", "box": [0.85, 0.04, 0.95, 0.06]},
                ],
            }
        ]
    }
    target_clean: dict[str, Any] = {
        "numberOfOriginals": 3,
        "parties": {
            "shipper": {
                "name": "ACME EXPORT",
                "partyIdentifiers": [
                    {"identifierType": "VALUE_ADDED_TAX_NUMBER", "value": "DE111222333"},
                    {"identifierType": "COMMERCIAL_REGISTRATION_NUMBER", "value": "HRB998877"},
                ],
            }
        },
        "containerInformation": [
            {
                "equipmentIdentifier": "MSCU1111111",
                "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                "typeCategory": "GENERAL_PURPOSE",
                "seals": [{"sealNumber": "SAAA111"}],
            },
            {
                "equipmentIdentifier": "MSCU2222222",
                "sizeCategory": "TWENTY_FOOT_STANDARD_HEIGHT",
                "typeCategory": "GENERAL_PURPOSE",
                "seals": [{"sealNumber": "SBBB222"}],
            },
        ],
        "goodsItemDetails": [
            {
                "grossWeight": {"value": 25400.0, "unit": "kilogram"},
                "splitGoodsPlacement": [
                    {"equipmentIdentifier": "MSCU1111111", "packageQuantity": 120},
                    {"equipmentIdentifier": "MSCU2222222", "packageQuantity": 85},
                ],
            }
        ],
    }
    assert audit_r35_post_ocr_evidence(target_clean, pages_clean) == []

    # 1. Swapped seals across containers -> rejected!
    t1 = copy.deepcopy(target_clean)
    t1["containerInformation"][0]["seals"], t1["containerInformation"][1]["seals"] = (
        t1["containerInformation"][1]["seals"],
        t1["containerInformation"][0]["seals"],
    )
    assert any(
        "container_seal_row_mismatch" in f for f in audit_r35_post_ocr_evidence(t1, pages_clean)
    )

    # 2. Swapped splitGoodsPlacement packageQuantity -> rejected!
    t2 = copy.deepcopy(target_clean)
    t2["goodsItemDetails"][0]["splitGoodsPlacement"][0]["packageQuantity"] = 85
    t2["goodsItemDetails"][0]["splitGoodsPlacement"][1]["packageQuantity"] = 120
    assert any(
        "container_qty_row_mismatch" in f for f in audit_r35_post_ocr_evidence(t2, pages_clean)
    )

    # 3. Swapped sizeCategory across containers -> rejected!
    t3 = copy.deepcopy(target_clean)
    t3["containerInformation"][0]["sizeCategory"] = "TWENTY_FOOT_STANDARD_HEIGHT"
    t3["containerInformation"][1]["sizeCategory"] = "FORTY_FOOT_HIGH_CUBE"
    assert any(
        "container_sizeType_row_mismatch" in f for f in audit_r35_post_ocr_evidence(t3, pages_clean)
    )

    # 4. Swapped within-party identifierType -> rejected!
    t4 = copy.deepcopy(target_clean)
    t4["parties"]["shipper"]["partyIdentifiers"][0]["identifierType"] = (
        "COMMERCIAL_REGISTRATION_NUMBER"
    )
    t4["parties"]["shipper"]["partyIdentifiers"][1]["identifierType"] = "VALUE_ADDED_TAX_NUMBER"
    assert any("party_id_type_mismatch" in f for f in audit_r35_post_ocr_evidence(t4, pages_clean))

    # 5. numberOfOriginals 3 -> 1 on "1 OF 3" -> rejected!
    t5 = copy.deepcopy(target_clean)
    t5["numberOfOriginals"] = 1
    assert any("numberOfOriginals" in f for f in audit_r35_post_ocr_evidence(t5, pages_clean))

    # 6. Corrupted grossWeight value -> rejected!
    t6 = copy.deepcopy(target_clean)
    t6["goodsItemDetails"][0]["grossWeight"]["value"] = 35400.0
    assert any("measure_unit_missing" in f for f in audit_r35_post_ocr_evidence(t6, pages_clean))

    # 7. Stale captioned `"PAGE"` + `"1 OF 2"` on a 1-page doc -> rejected!
    bad_pg = copy.deepcopy(pages_clean)
    bad_pg["pages"][0]["regions"][-1]["text"] = "1 OF 2"
    assert any(
        "stale_page_counter_captioned" in f
        for f in audit_r35_post_ocr_evidence(target_clean, bad_pg)
    )


def test_clerk_v3_genuine_split_equipment_and_casing() -> None:
    """Clerk-v3: genuine split places distinct IDs on cover + rider and preserves acronyms."""
    assert (
        _apply_doc_casing("PORT OF LOADING (FCL CY/CY)", "title") == "Port of Loading (FCL CY/CY)"
    )
    assert _apply_doc_casing("GROSS WEIGHT (KGS)", "sentence") == "Gross weight (KGS)"

    # Build a 6-container scenario with planned rider across seeds and confirm genuine_split occurs
    split_hits = 0
    for sd in range(1200, 1240):
        _, scen, meta = sample_r35_document_spec(seed=sd)
        t = copy.deepcopy(scen["target"])
        base_ctrs = list(t.get("containerInformation") or [])
        if len(base_ctrs) < 6:
            # Construct 6 valid distinct ISO containers
            ids = [
                "ABCD1000010",
                "ABCD1000026",
                "ABCD1000031",
                "ABCD1000047",
                "ABCD1000052",
                "ABCD1000068",
            ]
            t["containerInformation"] = [
                {
                    "equipmentIdentifier": eid,
                    "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                    "typeCategory": "GENERAL_PURPOSE",
                    "seals": [{"sealNumber": f"SL{i:05d}"}],
                }
                for i, eid in enumerate(ids)
            ]
            t["goodsItemDetails"][0]["splitGoodsPlacement"] = [
                {"equipmentIdentifier": eid, "packageQuantity": 100 + i * 10}
                for i, eid in enumerate(ids)
            ]
        opts = dict(scen["render_options"])
        opts["cross_page_ctr_repeat"] = False
        opts["keep_3_5_ctrs_on_p0"] = False
        carrier = carrier_identity_from_r35_scenario(t, opts, meta, seed=sd)
        pkt = MultiPagePacketBlueprint(
            packet_id=f"pkt_split_{sd}",
            carrier=carrier,
            form_style="full_ruled",
            has_freight_grid=False,
            aspect_ratio=595.28 / 841.89,
            topology_mode="mode_a_lm",
            cover=_synthetic_cover_blueprint(has_freight_grid=False, cargo_h=0.22),
            riders=(_synthetic_rider_blueprint(),),
            legal_page=None,
            populate_planned_riders=True,
        )
        bundle = clerk_fill_r35_packet(
            pkt,
            t,
            opts,
            meta,
            document_id=f"doc_split_{sd}",
            seed=sd,
            extra_rider_factory=lambda p, s: _synthetic_rider_blueprint(f"dyn_{s}"),
            validate=True,
        )
        assert bundle.conservation.conservation_ok, bundle.conservation.missing_facts
        if bundle.clerk_meta.get("equipment_disclosure_mode") == "genuine_split":
            assert bundle.pages_rendered >= 2
            p0_alnum = re.sub(
                r"[^A-Z0-9]",
                "",
                " ".join(ln.text for ln in bundle.document_spec.pages[0].text_lines).upper(),
            )
            later_alnum = re.sub(
                r"[^A-Z0-9]",
                "",
                " ".join(
                    ln.text for pg in bundle.document_spec.pages[1:] for ln in pg.text_lines
                ).upper(),
            )
            all_ids = [
                re.sub(r"[^A-Z0-9]", "", str(c["equipmentIdentifier"]).upper())
                for c in bundle.target["containerInformation"]
            ]
            only_cover = [eid for eid in all_ids if eid in p0_alnum and eid not in later_alnum]
            only_later = [eid for eid in all_ids if eid in later_alnum and eid not in p0_alnum]
            assert only_cover and only_later, (only_cover, only_later)
            split_hits += 1
            if split_hits >= 4:
                break
    assert split_hits >= 4


def test_clerk_v3_carrier_placement_styles_and_inline_signature() -> None:
    """Clerk-v3: honor carrier placement styles and inline CARRIER attribution cue."""
    _, scen, meta = sample_r35_document_spec(seed=4401)
    legal_name = "NORDIC HORIZON MARITIME LINES PTE. LTD."
    inline_hits = 0
    for style_idx, style in enumerate(
        ("signature_only", "brand_logo_plus_sig_legal", "header_only", "header_and_sig")
    ):
        for sub_sd in range(6):
            sd = 4400 + style_idx * 100 + sub_sd
            t = copy.deepcopy(scen["target"])
            t["transport"]["carrierName"] = legal_name
            opts = dict(scen["render_options"])
            opts["unbranded_logo_only"] = False
            opts["carrier_placement_style"] = style
            opts["carrier_in_signature_only"] = style == "signature_only"
            carrier = carrier_identity_from_r35_scenario(t, opts, meta, seed=sd)
            if style == "signature_only":
                assert carrier.short_brand == ""
            elif style == "brand_logo_plus_sig_legal":
                assert carrier.short_brand and carrier.short_brand.upper() != legal_name.upper()
            pkt = MultiPagePacketBlueprint(
                packet_id=f"pkt_car_{style}_{sd}",
                carrier=carrier,
                form_style="full_ruled",
                has_freight_grid=False,
                aspect_ratio=595.28 / 841.89,
                topology_mode="mode_a_lm",
                cover=_synthetic_cover_blueprint(has_freight_grid=False),
                riders=(_synthetic_rider_blueprint(),),
                legal_page=None,
            )
            bundle = clerk_fill_r35_packet(
                pkt,
                t,
                opts,
                meta,
                document_id=f"doc_car_{style}_{sd}",
                seed=sd,
                extra_rider_factory=lambda p, s: _synthetic_rider_blueprint(f"dyn_{s}"),
                validate=True,
            )
            assert bundle.conservation.conservation_ok, bundle.conservation.missing_facts
            p0_lines = bundle.document_spec.pages[0].text_lines
            top_txt = " ".join(ln.text for ln in p0_lines if 0.5 * (ln.y1 + ln.y2) < 0.30).upper()
            if style == "signature_only":
                assert legal_name not in top_txt
            for ln in p0_lines:
                if (
                    0.5 * (ln.y1 + ln.y2) > 0.65
                    and legal_name in ln.text.upper()
                    and "CARRIER" in ln.text.upper()
                ):
                    inline_hits += 1
                    break
    assert inline_hits >= 6


def test_evidence_gate_v3_mutation_controls() -> None:
    """Gate-0 v3: reject port swap, party swap, final-digit weight edit, and grid header flip."""
    pages_clean = {
        "pages": [
            {
                "width": 1000,
                "height": 1400,
                "regions": [
                    {"index": 0, "text": "SHIPPER / EXPORTER", "box": [0.05, 0.05, 0.45, 0.07]},
                    {
                        "index": 1,
                        "text": "AURORA TEXTILES EXPORT LTD",
                        "box": [0.05, 0.075, 0.45, 0.10],
                    },
                    {"index": 2, "text": "CONSIGNEE", "box": [0.05, 0.16, 0.45, 0.18]},
                    {
                        "index": 3,
                        "text": "CRESCENT GULF TRADING LLC",
                        "box": [0.05, 0.185, 0.45, 0.21],
                    },
                    {"index": 4, "text": "PORT OF LOADING", "box": [0.05, 0.30, 0.35, 0.32]},
                    {"index": 5, "text": "CHITTAGONG", "box": [0.05, 0.325, 0.30, 0.345]},
                    {"index": 6, "text": "PORT OF DISCHARGE", "box": [0.40, 0.30, 0.72, 0.32]},
                    {"index": 7, "text": "JEBEL ALI", "box": [0.40, 0.325, 0.65, 0.345]},
                    {
                        "index": 8,
                        "text": "GROSS WT: 13,906.45 KGS",
                        "box": [0.65, 0.45, 0.92, 0.47],
                    },
                    {"index": 9, "text": "PREPAID", "box": [0.55, 0.70, 0.70, 0.72]},
                    {"index": 10, "text": "COLLECT", "box": [0.75, 0.70, 0.90, 0.72]},
                    {"index": 11, "text": "2,450.00", "box": [0.55, 0.74, 0.70, 0.76]},
                ],
            }
        ]
    }
    target_clean: dict[str, Any] = {
        "parties": {
            "shipper": {"name": "AURORA TEXTILES EXPORT LTD"},
            "consignee": {"name": "CRESCENT GULF TRADING LLC"},
        },
        "route": {
            "portOfLoading": {"name": "CHITTAGONG"},
            "portOfDischarge": {"name": "JEBEL ALI"},
        },
        "freight": {"paymentArrangement": "prepaid"},
        "goodsItemDetails": [{"grossWeight": {"value": 13906.45, "unit": "kilogram"}}],
    }
    assert audit_r35_post_ocr_evidence(target_clean, pages_clean) == []

    # 1. POL <-> POD swap -> rejected!
    t_port = copy.deepcopy(target_clean)
    t_port["route"]["portOfLoading"]["name"] = "JEBEL ALI"
    t_port["route"]["portOfDischarge"]["name"] = "CHITTAGONG"
    assert any("port_role_swap" in f for f in audit_r35_post_ocr_evidence(t_port, pages_clean))

    # 2. Shipper <-> Consignee swap -> rejected!
    t_pty = copy.deepcopy(target_clean)
    t_pty["parties"]["shipper"]["name"] = "CRESCENT GULF TRADING LLC"
    t_pty["parties"]["consignee"]["name"] = "AURORA TEXTILES EXPORT LTD"
    assert any("party_role_swap" in f for f in audit_r35_post_ocr_evidence(t_pty, pages_clean))

    # 3. Single final-digit OCR mutation on gross weight (`13,906.45` -> `13,906.49`) -> rejected!
    p_dig = copy.deepcopy(pages_clean)
    p_dig["pages"][0]["regions"][8]["text"] = "GROSS WT: 13,906.49 KGS"
    assert any(
        "measure_unit_missing" in f for f in audit_r35_post_ocr_evidence(target_clean, p_dig)
    )

    # 4. Swapped PREPAID <-> COLLECT column headers -> rejected!
    p_grid = copy.deepcopy(pages_clean)
    p_grid["pages"][0]["regions"][9]["text"] = "COLLECT"
    p_grid["pages"][0]["regions"][10]["text"] = "PREPAID"
    assert any(
        "freight_grid_column_contradiction" in f
        for f in audit_r35_post_ocr_evidence(target_clean, p_grid)
    )


def test_v8_2_linguistics_and_clerk_never_leak_omitted_description() -> None:
    """Omitted description (`description=None`) clears `goods_description_lines` & prints none."""
    _, scen, meta = sample_r35_document_spec(seed=6101)
    scen_null = copy.deepcopy(scen)
    scen_null["target"]["goodsItemDetails"][0]["description"] = None
    ling = R35LinguisticOutput(
        carrierName=None,
        goodsDescriptionLines=["PHANTOM LEAKED BALL BEARINGS", "SHOULD NEVER APPEAR"],
        marksAndNumbers=None,
        handlingInstructions=None,
        parties=[],
    )
    merged = apply_r35_linguistic_output(scen_null, meta, ling, doc_seed=6101)
    assert merged["target"]["goodsItemDetails"][0]["description"] is None
    assert merged["render_options"]["goods_description_lines"] == []

    # Even if stale cached `render_options` carries `goods_description_lines`, Clerk blocks it!
    stale_opts = {
        **merged["render_options"],
        "goods_description_lines": ["STALE CACHE LEAKED DESCRIPTION TEXT"],
    }
    carrier = carrier_identity_from_r35_scenario(merged["target"], stale_opts, meta, seed=6101)
    pkt = MultiPagePacketBlueprint(
        packet_id="pkt_null_desc",
        carrier=carrier,
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=595.28 / 841.89,
        topology_mode="mode_a_lm",
        cover=_synthetic_cover_blueprint(has_freight_grid=False),
        riders=(_synthetic_rider_blueprint(),),
        legal_page=None,
    )
    bundle = clerk_fill_r35_packet(
        pkt,
        merged["target"],
        stale_opts,
        meta,
        document_id="doc_null_desc",
        seed=6101,
        extra_rider_factory=lambda p, s: _synthetic_rider_blueprint(f"dyn_{s}"),
        validate=True,
    )
    all_txt = " ".join(ln.text for pg in bundle.document_spec.pages for ln in pg.text_lines).upper()
    assert "STALE CACHE LEAKED" not in all_txt
    assert (
        audit_r35_post_ocr_evidence(bundle.target, _vector_doc_to_pages_dict(bundle.document_spec))
        == []
    )


def test_clerk_v4_six_col_table_preserves_marks_and_dedups_brand_logo() -> None:
    """Clerk-v4: 6-col tables keep vertical marks (zero slash-join) & dedup duplicate logos."""
    _, scen, meta = sample_r35_document_spec(seed=6202)
    t = copy.deepcopy(scen["target"])
    t["transport"]["carrierName"] = "PALK BAY CONTAINER SHIPPING PVT LTD"
    g0 = t["goodsItemDetails"][0]
    g0["marksAndNumbers"] = [
        "PORT OF HAMBURG",
        "ORDER REF 2026-8812",
        "LOT 14 PALLETIZED",
        "MADE IN GERMANY",
    ]
    opts = {
        **scen["render_options"],
        "unbranded_logo_only": False,
        "carrier_placement_style": "header_only",
        "marks_on_rider": False,
        "marks_in_desc_col": False,
    }
    carrier = carrier_identity_from_r35_scenario(t, opts, meta, seed=6202)
    base_cov = _synthetic_cover_blueprint(has_freight_grid=False)
    # Build a 6-col cargo plan (`container_id|seal_number|packages|description|weight|meas`)
    six_col_plan = build_unified_table_column_plan(
        "cargo", 0.04, 0.96, [0.22, 0.34, 0.44, 0.72, 0.84]
    )
    # Inject TWO duplicate `brand_logo` boxes alongside existing `brand_logo`!
    extra_logos = [
        RenderRegionSpec(
            "R_DUP_LOGO1",
            "brand_logo",
            "brand_logo",
            (0.50, 0.005, 0.74, 0.045),
            (False, False, False, False),
        ),
        RenderRegionSpec(
            "R_DUP_LOGO2",
            "brand_logo",
            "brand_logo",
            (0.75, 0.005, 0.95, 0.045),
            (False, False, False, False),
        ),
    ]
    cov_6 = RenderPageBlueprint(
        page_id="cov_6col",
        page_role="cover_bl",
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=base_cov.aspect_ratio,
        frame=base_cov.frame,
        regions=(*base_cov.regions, *extra_logos),
        overlays=base_cov.overlays,
        cargo_plan=six_col_plan,
        freight_plan=None,
    )
    pkt = MultiPagePacketBlueprint(
        packet_id="pkt_6col",
        carrier=carrier,
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=595.28 / 841.89,
        topology_mode="mode_a_lm",
        cover=cov_6,
        riders=(_synthetic_rider_blueprint(),),
        legal_page=None,
    )
    bundle = clerk_fill_r35_packet(
        pkt,
        t,
        opts,
        meta,
        document_id="doc_6col",
        seed=6202,
        extra_rider_factory=lambda p, s: _synthetic_rider_blueprint(f"dyn_{s}"),
        validate=True,
    )
    assert bundle.conservation.conservation_ok, bundle.conservation.missing_facts
    # Verify brand logo rendered at most ONCE across all `brand_logo` region_ids!
    logo_rids = {
        ln.region_id
        for ln in bundle.document_spec.pages[0].text_lines
        if ln.region_id in ("R02", "R_DUP_LOGO1", "R_DUP_LOGO2")
    }
    assert len(logo_rids) <= 1, logo_rids
    # Verify marks were NEVER slash-joined into a single line!
    p0_lines = [ln.text for ln in bundle.document_spec.pages[0].text_lines]
    assert not any(" / ORDER REF 2026-8812" in ln for ln in p0_lines), p0_lines
    assert (
        audit_r35_post_ocr_evidence(bundle.target, _vector_doc_to_pages_dict(bundle.document_spec))
        == []
    )


def test_clerk_v4_late_totals_non_literal_net_weight_and_render_options() -> None:
    """Clerk-v4 exercises late-only totals, varied net-weight cues, marks_on_rider & distractors."""
    late_hits = 0
    non_lit_nw_hits = 0
    marks_rider_hits = 0
    exp_ctry_hits = 0
    for sd in range(6300, 6324):
        _, scen, meta = sample_r35_document_spec(seed=sd)
        t = copy.deepcopy(scen["target"])
        g0 = t["goodsItemDetails"][0]
        if not t.get("containerInformation"):
            t["containerInformation"] = [
                {
                    "equipmentIdentifier": "MSCU7000015",
                    "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                    "typeCategory": "GENERAL_PURPOSE",
                    "seals": [{"sealNumber": "SL881122"}],
                }
            ]
        # A supplied container ledger can be the sole witness to gross mass.
        # Keep its sampled total and use a smaller net figure in the same unit.
        if ledger := scen["render_options"].get("per_ctr_measures"):
            gross = g0["grossWeight"]
            assert all(row["grossWeight"]["unit"] == gross["unit"] for row in ledger.values())
            assert sum(row["grossWeight"]["value"] for row in ledger.values()) == gross["value"]
            g0["netWeight"] = {
                "value": round(gross["value"] * 0.9, 3),
                "unit": gross["unit"],
            }
        else:
            g0["grossWeight"] = {"value": 24500.0, "unit": "kilogram"}
            g0["netWeight"] = {"value": 21200.0, "unit": "kilogram"}
        g0["marksAndNumbers"] = ["ORDER ALPHA 101", "DEST PORT ROTTERDAM"]
        opts = {
            **scen["render_options"],
            "exporter_country_distractor": "GERMANY",
            "exporter_country_code_distractor": "DE",
            "non_pid_reference_distractors": ["PO NO: PO-2026-771"],
            "cargo_boilerplate_hdr": True,
            "marks_on_rider": (sd % 2 == 0),
        }
        carrier = carrier_identity_from_r35_scenario(t, opts, meta, seed=sd)
        pkt = MultiPagePacketBlueprint(
            packet_id=f"pkt_v4_{sd}",
            carrier=carrier,
            form_style="full_ruled",
            has_freight_grid=False,
            aspect_ratio=595.28 / 841.89,
            topology_mode="mode_a_lm",
            cover=_synthetic_cover_blueprint(has_freight_grid=False),
            riders=(_synthetic_rider_blueprint(),),
            legal_page=None,
            populate_planned_riders=True,
        )
        bundle = clerk_fill_r35_packet(
            pkt,
            t,
            opts,
            meta,
            document_id=f"doc_v4_{sd}",
            seed=sd,
            extra_rider_factory=lambda p, s: _synthetic_rider_blueprint(f"dyn_{s}"),
            validate=True,
        )
        assert bundle.conservation.conservation_ok, bundle.conservation.missing_facts
        assert (
            audit_r35_post_ocr_evidence(
                bundle.target, _vector_doc_to_pages_dict(bundle.document_spec)
            )
            == []
        )
        if bundle.clerk_meta.get("totals_placement_mode") == "late_only":
            late_hits += 1
        if bundle.clerk_meta.get("net_wt_style") in (
            "inline_abbrev",
            "two_line",
            "after_ctrs",
            "rider",
        ):
            non_lit_nw_hits += 1
        if bundle.clerk_meta.get("marks_on_rider"):
            marks_rider_hits += 1
        if bundle.clerk_meta.get("exporter_country_rendered"):
            exp_ctry_hits += 1

    assert late_hits >= 4, f"Expected late_only totals diversity, got {late_hits}/24"
    assert non_lit_nw_hits >= 8, (
        f"Expected non-literal net weight diversity, got {non_lit_nw_hits}/24"
    )
    assert marks_rider_hits >= 6, f"Expected marks_on_rider activation, got {marks_rider_hits}/24"
    assert exp_ctry_hits == 24


def test_gate0_v31_closes_all_audited_blind_spots_and_equipment_regex_sync() -> None:
    """Gate-0 v3.1: 100% equipment surface sync, 0 HC<->Std spoofs, and all blind-spot catches."""
    # 1. Exhaustive equipment regex sync & HC<->Standard non-spoof
    rng = random.Random(77)
    for (sz, tp), weighted in _SIZE_TYPE_WEIGHTED_SURFACES.items():
        for surf, _ in weighted:
            assert _size_type_witness_in_text(sz, tp, surf), (sz, tp, surf)
            if sz and "HIGH_CUBE" in sz:
                assert not _size_type_witness_in_text(
                    sz.replace("HIGH_CUBE", "STANDARD_HEIGHT"), tp, surf
                ), (sz, tp, surf)
            if sz and "STANDARD_HEIGHT" in sz:
                assert not _size_type_witness_in_text(
                    sz.replace("STANDARD_HEIGHT", "HIGH_CUBE"), tp, surf
                ), (sz, tp, surf)
        for _ in range(8):
            tok = _format_eq_size_prefix_token({"sizeCategory": sz, "typeCategory": tp}, rng)
            if tok and not tok.endswith("'"):
                assert _size_type_witness_in_text(sz, tp, f"{tok}-MSKU1234567"), (sz, tp, tok)
    for (sz, tp), csurf in _COMPACT_SIZE_TYPE_MAP.items():
        assert _size_type_witness_in_text(sz, tp, csurf), (sz, tp, csurf)
    assert _COMPACT_SIZE_TYPE_MAP[("FORTY_FOOT_HIGH_CUBE", "INSULATED")] != "40'HI"

    # 2. European decimal comma truncation (`1234,01 KG` must NOT match integer `1234`)
    pg_eu = {
        "pages": [
            {
                "width": 1000,
                "height": 1400,
                "regions": [
                    {"index": 0, "text": "GROSS WEIGHT: 1234,01 KG", "box": [0.6, 0.4, 0.9, 0.42]},
                    {"index": 1, "text": "N.W.: 1100,00 KG", "box": [0.6, 0.44, 0.9, 0.46]},
                    {"index": 2, "text": "ORDER ALPHA BETA", "box": [0.05, 0.4, 0.25, 0.42]},
                    {"index": 3, "text": "205 CARTONS", "box": [0.28, 0.4, 0.40, 0.42]},
                    {"index": 4, "text": "MSCU1111111 40 DRY 9'6", "box": [0.05, 0.50, 0.30, 0.52]},
                    {"index": 5, "text": "120 CARTONS", "box": [0.35, 0.50, 0.50, 0.52]},
                    {"index": 6, "text": "MSCU2222222 40 DRY 9'6", "box": [0.05, 0.58, 0.30, 0.60]},
                    {"index": 7, "text": "85 CARTONS", "box": [0.35, 0.58, 0.50, 0.60]},
                    {"index": 8, "text": "SHIPPER", "box": [0.05, 0.05, 0.40, 0.07]},
                    {"index": 9, "text": "ALPHA EXPORT GMBH", "box": [0.05, 0.08, 0.40, 0.10]},
                    {
                        "index": 10,
                        "text": "RINGSTRASSE 44 HAMBURG",
                        "box": [0.05, 0.11, 0.40, 0.13],
                    },
                    {"index": 11, "text": "VAT: DE999111222", "box": [0.05, 0.135, 0.40, 0.15]},
                    {"index": 12, "text": "CONSIGNEE", "box": [0.05, 0.18, 0.40, 0.20]},
                    {"index": 13, "text": "OMEGA IMPORT LLC", "box": [0.05, 0.21, 0.40, 0.23]},
                    {"index": 14, "text": "AL QUOZ DUBAI UAE", "box": [0.05, 0.24, 0.40, 0.26]},
                    {"index": 15, "text": "TRN: 100555888999", "box": [0.05, 0.265, 0.40, 0.28]},
                ],
            }
        ]
    }
    tgt_ok: dict[str, Any] = {
        "parties": {
            "shipper": {
                "name": "ALPHA EXPORT GMBH",
                "addressLine": "RINGSTRASSE 44 HAMBURG",
                "partyIdentifiers": [
                    {"identifierType": "VALUE_ADDED_TAX_NUMBER", "value": "DE999111222"}
                ],
            },
            "consignee": {
                "name": "OMEGA IMPORT LLC",
                "addressLine": "AL QUOZ DUBAI UAE",
                "partyIdentifiers": [
                    {"identifierType": "TAX_REGISTRATION_NUMBER", "value": "100555888999"}
                ],
            },
        },
        "containerInformation": [
            {
                "equipmentIdentifier": "MSCU1111111",
                "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                "typeCategory": "GENERAL_PURPOSE",
            },
            {
                "equipmentIdentifier": "MSCU2222222",
                "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                "typeCategory": "GENERAL_PURPOSE",
            },
        ],
        "goodsItemDetails": [
            {
                "grossWeight": {"value": 1234.01, "unit": "kilogram"},
                "netWeight": {"value": 1100.0, "unit": "kilogram"},
                "marksAndNumbers": ["ORDER ALPHA BETA"],
                "numberAndTypeOfPackages": [{"packageQuantity": 205, "typeOfPackages": "CARTONS"}],
                "splitGoodsPlacement": [
                    {"equipmentIdentifier": "MSCU1111111", "packageQuantity": 120},
                    {"equipmentIdentifier": "MSCU2222222", "packageQuantity": 85},
                ],
            }
        ],
    }
    assert audit_r35_post_ocr_evidence(tgt_ok, pg_eu) == []

    # Euro comma truncation (`1234.01 -> 1234`) -> REJECTED!
    t_eu = copy.deepcopy(tgt_ok)
    t_eu["goodsItemDetails"][0]["grossWeight"]["value"] = 1234
    assert audit_r35_post_ocr_evidence(t_eu, pg_eu)

    # HC -> Standard downgrade on `40 DRY 9'6` -> REJECTED!
    t_hc = copy.deepcopy(tgt_ok)
    t_hc["containerInformation"][0]["sizeCategory"] = "FORTY_FOOT_STANDARD_HEIGHT"
    assert audit_r35_post_ocr_evidence(t_hc, pg_eu)

    # Aggregate-vs-split pkg swap (`205 -> 120`) -> REJECTED!
    t_agg = copy.deepcopy(tgt_ok)
    t_agg["goodsItemDetails"][0]["numberAndTypeOfPackages"][0]["packageQuantity"] = 120
    assert any(
        "package_aggregate_split_mismatch" in f for f in audit_r35_post_ocr_evidence(t_agg, pg_eu)
    )

    # +1 pkg mutation (`205 -> 206`) -> REJECTED!
    t_p1 = copy.deepcopy(tgt_ok)
    t_p1["goodsItemDetails"][0]["numberAndTypeOfPackages"][0]["packageQuantity"] = 206
    assert any("package_qty_unwitnessed" in f for f in audit_r35_post_ocr_evidence(t_p1, pg_eu))

    # Same-unit gross <-> net swap -> REJECTED!
    t_gn = copy.deepcopy(tgt_ok)
    t_gn["goodsItemDetails"][0]["grossWeight"], t_gn["goodsItemDetails"][0]["netWeight"] = (
        t_gn["goodsItemDetails"][0]["netWeight"],
        t_gn["goodsItemDetails"][0]["grossWeight"],
    )
    assert any(
        "net_exceeds_gross" in f or "net_weight_cue_missing" in f
        for f in audit_r35_post_ocr_evidence(t_gn, pg_eu)
    )

    # Address-only swap -> REJECTED!
    t_ad = copy.deepcopy(tgt_ok)
    t_ad["parties"]["shipper"]["addressLine"], t_ad["parties"]["consignee"]["addressLine"] = (
        t_ad["parties"]["consignee"]["addressLine"],
        t_ad["parties"]["shipper"]["addressLine"],
    )
    assert any("party_address_swap" in f for f in audit_r35_post_ocr_evidence(t_ad, pg_eu))

    # Ownerless party-ID box swap -> REJECTED!
    t_id = copy.deepcopy(tgt_ok)
    (
        t_id["parties"]["shipper"]["partyIdentifiers"],
        t_id["parties"]["consignee"]["partyIdentifiers"],
    ) = (
        t_id["parties"]["consignee"]["partyIdentifiers"],
        t_id["parties"]["shipper"]["partyIdentifiers"],
    )
    assert any("party_id_box_swap" in f for f in audit_r35_post_ocr_evidence(t_id, pg_eu))

    # Reversed-word marks -> REJECTED!
    t_mk = copy.deepcopy(tgt_ok)
    t_mk["goodsItemDetails"][0]["marksAndNumbers"] = ["BETA ALPHA ORDER"]
    assert any("marks_span_missing" in f for f in audit_r35_post_ocr_evidence(t_mk, pg_eu))


def test_gate0_v32_closes_all_six_remaining_audit_blind_spots() -> None:
    """Gate-0 v3.2: singleton splits/nesting, BL<->booking swap, cue, SCAC §17.4, ACID §17.3."""
    pg_single = {
        "pages": [
            {
                "width": 1000,
                "height": 1400,
                "regions": [
                    {"index": 0, "text": "B/L NO.", "box": [0.55, 0.05, 0.72, 0.07]},
                    {"index": 1, "text": "MAEU7788990011", "box": [0.55, 0.075, 0.75, 0.095]},
                    {"index": 2, "text": "BOOKING NO.", "box": [0.76, 0.05, 0.94, 0.07]},
                    {"index": 3, "text": "BKRA44556677", "box": [0.76, 0.075, 0.94, 0.095]},
                    {"index": 12, "text": "SHIPPER", "box": [0.05, 0.10, 0.4, 0.12]},
                    {"index": 13, "text": "NORDIC EXPORT GMBH", "box": [0.05, 0.13, 0.4, 0.15]},
                    {"index": 14, "text": "CONSIGNEE", "box": [0.05, 0.19, 0.4, 0.21]},
                    {"index": 15, "text": "CAIRO IMPORTS SAE", "box": [0.05, 0.22, 0.4, 0.24]},
                    {
                        "index": 4,
                        "text": "GROSS WEIGHT: 18500.00 KG",
                        "box": [0.60, 0.40, 0.90, 0.42],
                    },
                    {"index": 5, "text": "MSCU7001122 40'HC", "box": [0.05, 0.44, 0.30, 0.46]},
                    {"index": 6, "text": "12 PALLETS", "box": [0.34, 0.44, 0.48, 0.46]},
                    {"index": 7, "text": "CONTAINING 240 CARTONS", "box": [0.34, 0.56, 0.58, 0.58]},
                    {
                        "index": 8,
                        "text": "ACID NO: 4128895032026120001",
                        "box": [0.05, 0.62, 0.45, 0.64],
                    },
                    {
                        "index": 9,
                        "text": "FOREIGN EXPORTER REGISTRATION",
                        "box": [0.05, 0.66, 0.35, 0.68],
                    },
                    {"index": 10, "text": "TYPE: VAT", "box": [0.05, 0.685, 0.20, 0.70]},
                    {
                        "index": 11,
                        "text": "FOREIGN EXPORTER ID: DE887766554",
                        "box": [0.05, 0.705, 0.38, 0.72],
                    },
                ],
            }
        ]
    }
    tgt_single: dict[str, Any] = {
        "billOfLadingNumber": "MAEU7788990011",
        "bookingNumber": "BKRA44556677",
        "transport": {},
        "parties": {
            "shipper": {
                "name": "NORDIC EXPORT GMBH",
                "partyIdentifiers": [
                    {"identifierType": "VALUE_ADDED_TAX_NUMBER", "value": "DE887766554"}
                ],
            },
            "consignee": {"name": "CAIRO IMPORTS SAE", "partyIdentifiers": []},
        },
        "containerInformation": [
            {
                "equipmentIdentifier": "MSCU7001122",
                "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                "typeCategory": "GENERAL_PURPOSE",
            }
        ],
        "goodsItemDetails": [
            {
                "grossWeight": {"value": 18500.0, "unit": "kilogram"},
                "numberAndTypeOfPackages": [
                    {"packageQuantity": 12, "typeOfPackages": "PALLETS"},
                    {"packageQuantity": 240, "typeOfPackages": "CARTONS"},
                ],
                "splitGoodsPlacement": [
                    {"equipmentIdentifier": "MSCU7001122", "packageQuantity": 12}
                ],
            }
        ],
    }
    # Clean doc (incl. wrapped 2-line `FOREIGN EXPORTER REGISTRATION\nTYPE: VAT`) passes!
    assert audit_r35_post_ocr_evidence(tgt_single, pg_single) == []

    # 1. Singleton unprinted splitGoodsPlacement (+11111) -> REJECTED!
    t1 = copy.deepcopy(tgt_single)
    t1["goodsItemDetails"][0]["splitGoodsPlacement"][0]["packageQuantity"] = 11123
    f1 = audit_r35_post_ocr_evidence(t1, pg_single)
    assert any("package_aggregate_split_mismatch" in f for f in f1)
    assert any("container_qty_row_mismatch" in f for f in f1)

    # 2. Singleton nested-package level swap (12 -> 240) -> REJECTED!
    t2 = copy.deepcopy(tgt_single)
    t2["goodsItemDetails"][0]["splitGoodsPlacement"][0]["packageQuantity"] = 240
    assert any(
        "container_qty_row_mismatch" in f for f in audit_r35_post_ocr_evidence(t2, pg_single)
    )

    # 3. B/L <-> Booking swap -> REJECTED!
    t3 = copy.deepcopy(tgt_single)
    t3["billOfLadingNumber"], t3["bookingNumber"] = "BKRA44556677", "MAEU7788990011"
    assert any("bl_booking_swap" in f for f in audit_r35_post_ocr_evidence(t3, pg_single))

    # 4. False B/L copied into bookingNumber on a doc with NO booking cue -> REJECTED!
    pg_no_bk = copy.deepcopy(pg_single)
    pg_no_bk["pages"][0]["regions"] = [
        r for r in pg_no_bk["pages"][0]["regions"] if r["index"] not in (2, 3)
    ]
    t4 = copy.deepcopy(tgt_single)
    t4["bookingNumber"] = "MAEU7788990011"
    assert any("booking_cue_missing" in f for f in audit_r35_post_ocr_evidence(t4, pg_no_bk))

    # 5. False 4-letter B/L prefix as SCAC with no independent witness (§17.4) -> REJECTED!
    t5 = copy.deepcopy(tgt_single)
    t5["transport"]["carrierCode"] = "MAEU"
    assert any("carrier_scac_heading_missing" in f for f in audit_r35_post_ocr_evidence(t5, pg_single))

    # 6. Consignee ID grounded ONLY inside 19-digit Egypt ACID (§17.3) -> REJECTED!
    t6 = copy.deepcopy(tgt_single)
    t6["parties"]["consignee"]["partyIdentifiers"] = [
        {"identifierType": "TAX_IDENTIFICATION_NUMBER", "value": "412889503"}
    ]
    assert any("party_id_missing" in f for f in audit_r35_post_ocr_evidence(t6, pg_single))


def test_clerk_v5_fixes_distractor_label_and_dense_tc_uniqueness() -> None:
    """Clerk-v5 removes BOOKING REF. distractor and eliminates duplicate dense T&C clauses."""
    assert all("BOOKING" not in lbl.upper() for lbl in _C0_ISO_DISTRACTOR_LABELS)
    for sd in range(12):
        paras = _build_dense_tc_paragraphs(random.Random(sd), dense=True)
        assert 11 <= len(paras) <= 15
        # Zero duplicate article bodies/topics on any reverse T&C page!
        bodies = [p.split(". ", 1)[-1] for p in paras]
        assert len(bodies) == len(set(bodies))
