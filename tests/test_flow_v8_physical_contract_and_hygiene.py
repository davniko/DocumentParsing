"""Comprehensive unit & adversarial regression suite for Flow V8 Steps 1-2 repairs.

Covers every verified defect from the reconciled audits:
- Layer-0 physical/semantic coherence (D1, D2, D3, D4, WinAnsi zero-`?`, aligner `Al/AI`).
- Reproducibility (`PinnedFlowBundle`, isolated `derive_sub_rng`, `PacketDispositionTrace`).
- Clerk hygiene (`FreightLedger` D5, mixed-additive packages D5b, occurrence-keyed left booking,
  SCAC heading, transshipmentPort caption, Sea Waybill micro-legal safety, `>=5.8pt` cover legal
  floor, continuation banner vs vertical dividers, 68-HS-code splitting, `case219` RNG invariance).
- Physical Form Contract (`solve_shared_x_boundaries` with `RealVal #39/#64` open-side preservation
  vs `RealVal #45` ruled alignment, `cargo_header <-> cargo_canvas` tie, `repair_starved_vertical_bands`
  zero-touch on healthy layouts, `resolve_page_border_segments` single-owner & `semi_ruled_horiz`,
  `audit_cover_hard_invariants` allowing `RealVal #15` adjacent freight/originals).
- Upgraded Gate-0 (`evidence_gate.py`) across all `reader.md`, `parties.md`, `semantics.md`, and
  `pair.md` adversarial mutations plus positive retention (`B/N`, heading-less legal backs).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from document_ocr.synthesis.direct_layout.html_realizer import _format_party_id_line
from document_ocr.synthesis.direct_layout.post_ocr_align import _token_sim
from document_ocr.synthesis.direct_layout.r35_llm_linguistics import (
    PROMPT_VERSION,
    R35LinguisticOutput,
    R35LinguisticRequest,
    validate_r35_linguistic_output,
)
from document_ocr.synthesis.direct_layout.r35_scenario_sampler import (
    load_carrier_phrase_bank,
    sample_r35_document_spec,
)
from document_ocr.synthesis.flow_v8.clerk import (
    _build_r35_freight_rows,
    _CargoLineItem,
    _pack_cargo_items_into_canvas,
    _prepare_container_rows,
    clerk_fill_r35_packet,
)
from document_ocr.synthesis.flow_v8.evidence_gate import (
    _is_legal_page,
    audit_r35_post_ocr_evidence,
)
from document_ocr.synthesis.flow_v8.packets import (
    MultiPagePacketBlueprint,
    audit_cover_hard_invariants,
    carrier_identity_from_r35_scenario,
)
from document_ocr.synthesis.flow_v8.physical_form import (
    build_freight_table_plan_v2,
    repair_starved_vertical_bands,
    resolve_page_border_segments,
    solve_shared_x_boundaries,
)
from document_ocr.synthesis.flow_v8.renderer import (
    RenderPageBlueprint,
    RenderRegionSpec,
    build_unified_table_column_plan,
)
from document_ocr.synthesis.flow_v8.repro import (
    derive_sub_rng,
    resolve_pinned_flow_bundle,
)
from document_ocr.synthesis.flow_v8.schema import BoxTuple, GuillotineNode
from document_ocr.synthesis.flow_v8.stationery import (
    CarrierStationeryProfile,
    format_non_formulaic_admin_lines,
    load_stationery_bank,
    sample_default_stationery_profile,
    sample_from_stationery_bank,
)
from document_ocr.synthesis.flow_v8.stationery_bank import (
    CARGO_COLUMN_FUNCTIONS,
    CORE_CAPTION_ROLES,
    FREIGHT_COLUMN_FUNCTIONS,
    compute_profile_prose_jaccard,
    mine_clean_real_train_idioms,
    validate_and_parse_stationery_profile,
)
from document_ocr.synthesis.flow_v8.tree_codec import (
    canonicalize_tree,
    flatten_tree_unbounded,
    resolve_tree_boxes,
)
from document_ocr.synthesis.vector_pdf.renderer import (
    encode_pdf_winansi_literal,
    is_winansi_encodable,
    normalize_target_winansi,
    normalize_winansi_text,
)
from document_ocr.synthesis.vector_pdf.schema import (
    PageGeometryValidationError,
    RegionBorders,
    VectorPageSpec,
    VectorRect,
    VectorTextLine,
    validate_page_geometry,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Layer-0 Fixes (D1, D2, D3, D4, Aligner)
# ---------------------------------------------------------------------------


def test_winansi_fails_loudly_and_normalizes_losslessly() -> None:
    assert not is_winansi_encodable("İSTANBUL ŞİRKETİ")
    with pytest.raises(ValueError, match="non-WinAnsi"):
        encode_pdf_winansi_literal("İSTANBUL ŞİRKETİ")

    norm = normalize_winansi_text("İSTANBUL ŞİRKETİ — ŁÓDŹ MÜLLER café 40°C")
    assert norm == "ISTANBUL SIRKETI - LÓDZ MÜLLER café 40°C"
    assert is_winansi_encodable(norm)
    encoded = encode_pdf_winansi_literal(norm)
    assert b"?" not in encoded

    nested = normalize_target_winansi({"parties": {"shipper": {"name": "GÜNEŞ LOJİSTİK A.Ş."}}})
    assert nested["parties"]["shipper"]["name"] == "GÜNES LOJISTIK A.S."


def test_aligner_confusable_short_party_prefix_tokens() -> None:
    assert _token_sim("Al", "AI") >= 0.90
    assert _token_sim("El", "E1") >= 0.90
    assert _token_sim("Al-Futtaim", "Al-Futtaim") == 1.0


def test_llm_linguistics_v17_rejects_unauthorized_packaging_material() -> None:
    assert PROMPT_VERSION == "r35_llm_ling_v17"
    req = R35LinguisticRequest(
        docSeed=123,
        corridor="global_maritime",
        originCountry="GERMANY",
        originPort="HAMBURG",
        destinationCountry="UNITED ARAB EMIRATES",
        destinationPort="JEBEL ALI",
        hsCodes=["340290"],
        ukgtConcept="INDUSTRIAL CLEANING AGENTS",
        regime="standard",
        packageSummary="100 DRUMS",
        primaryPackageFamily="DRUM",
        descriptionStyle="concise_commercial",
        descriptionCasing="UPPER",
        includeQuoteOrInchSpec=False,
        includeIntrinsicPkg=True,
        parties=[],
        marksMode="none",
        marksArchetype="none",
        marksLineCount=0,
        allowOriginMark=False,
        handlingCount=0,
        generateCarrierName=False,
        carrierTier="regional",
        carrierHqCity="HAMBURG",
        carrierHqCountry="GERMANY",
        carrierCasing="UPPER",
    )
    out = R35LinguisticOutput(
        goodsDescriptionLines=["INDUSTRIAL CLEANING SOLUTION IN 200L STEEL DRUMS"],
        carrierName=None,
        parties=[],
        marksAndNumbers=None,
        handlingInstructions=None,
    )
    _, errs = validate_r35_linguistic_output(req, out)
    assert any("unauthorized packaging material" in e for e in errs)

    ok_out = R35LinguisticOutput(
        goodsDescriptionLines=["INDUSTRIAL CLEANING SOLUTION IN 200L DRUMS"],
        carrierName=None,
        parties=[],
        marksAndNumbers=None,
        handlingInstructions=None,
    )
    _, ok_errs = validate_r35_linguistic_output(req, ok_out)
    assert not any("unauthorized packaging material" in e for e in ok_errs)


def test_sampler_d1_d2_physical_and_port_consistency() -> None:
    pb = load_carrier_phrase_bank()
    repeated_same = 0
    repeated_total = 0
    for sd in range(910001, 910081):
        _cond, scen, _rmeta = sample_r35_document_spec(seed=sd, phrase_bank=pb)
        tgt = scen["target"]
        goods0 = (tgt.get("goodsItemDetails") or [{}])[0]
        ctrs = tgt.get("containerInformation") or []
        # Never place non-liquid / dry machinery in a PRESSURIZED_TANK!
        desc_u = str(goods0.get("description") or "").upper()
        for c in ctrs:
            if c.get("typeCategory") == "PRESSURIZED_TANK":
                assert not any(
                    w in desc_u
                    for w in ("TURBINE", "EXCAVATOR", "TRANSFORMER", "GARMENT", "FURNITURE")
                )
        # Never pair drums + rolls on equal unquantified secondary packaging
        pkgs = goods0.get("numberAndTypeOfPackages") or []
        fams = {str(p.get("packageFamily") or "") for p in pkgs}
        assert not ({"DRUM", "ROLL"} <= fams)
        # Check repeated placeOfReceipt/portOfLoading consistency
        rt = tgt.get("route") or {}
        por = rt.get("placeOfReceipt") or {}
        pol = rt.get("portOfLoading") or {}
        if por.get("name") and pol.get("name"):
            p1 = str(por["name"]).split(",")[0].strip().upper()
            p2 = str(pol["name"]).split(",")[0].strip().upper()
            if p1 == p2:
                repeated_total += 1
                if str(por["name"]) == str(pol["name"]):
                    repeated_same += 1
    if repeated_total >= 5:
        assert repeated_same / repeated_total >= 0.85


# ---------------------------------------------------------------------------
# 2. Reproducibility & Pinned Bundles
# ---------------------------------------------------------------------------


def test_pinned_bundle_forbids_partial_mixing_and_verifies_hashes() -> None:
    with pytest.raises(ValueError, match="partial"):
        resolve_pinned_flow_bundle(
            topo_lm_path=REPO_ROOT / "artifacts/flow_v8/stage1_topo_lm_v8_3/best_topo_lm.pt",
            repo_root=REPO_ROOT,
        )
    with pytest.raises(ValueError, match="Partial"):
        resolve_pinned_flow_bundle(
            bundle_version="v8.3",
            topo_lm_path=REPO_ROOT / "artifacts/flow_v8/stage1_topo_lm/best_topo_lm.pt",
            repo_root=REPO_ROOT,
        )
    b80 = resolve_pinned_flow_bundle(bundle_version="v8.0", repo_root=REPO_ROOT)
    b83 = resolve_pinned_flow_bundle(bundle_version="v8.3", repo_root=REPO_ROOT)
    assert b80.topo_lm_sha256 != b83.topo_lm_sha256
    assert b80.flow_dit_sha256 != b83.flow_dit_sha256
    assert b80.dataset_manifest_sha256 != b83.dataset_manifest_sha256


def test_derive_sub_rng_isolation() -> None:
    r1 = derive_sub_rng(42, "page_cargo", 0, 0)
    r2 = derive_sub_rng(42, "page_cargo", 0, 0)
    r_other = derive_sub_rng(42, "page_chrome", 0, 0)
    assert r1.random() == r2.random()
    assert derive_sub_rng(42, "page_cargo", 0, 0).random() != r_other.random()


# ---------------------------------------------------------------------------
# 3. Clerk Hygiene (D5 FreightLedger, D5b Mixed Packages, Double Prefix, Banner, Bleed)
# ---------------------------------------------------------------------------


def test_freight_ledger_matches_actual_containers_and_exact_arithmetic() -> None:
    target = {
        "freight": {"paymentArrangement": "prepaid"},
        "containerInformation": [
            {
                "equipmentIdentifier": "MSCU1234567",
                "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                "typeCategory": "GENERAL_PURPOSE",
            },
            {
                "equipmentIdentifier": "MSCU2345678",
                "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                "typeCategory": "GENERAL_PURPOSE",
            },
        ],
    }
    for sd in range(50):
        rows = _build_r35_freight_rows(target, random.Random(sd))
        assert rows[-1][0] == "TOT"
        tot_printed = float(rows[-1][5].replace(",", ""))
        running = 0.0
        assert rows[-1].rated_quantity == ""
        for code, _desc, basis, rate_s, _curr, prep_s, coll_s, billed_qty in rows[:-1]:
            assert basis != "20'GP", f"Contradictory 20'GP basis on 40'HC shipment: {rows}"
            assert coll_s == ""
            rate = float(rate_s.replace(",", ""))
            ext = float(prep_s.replace(",", ""))
            expected_qty = 1 if basis in ("B/L", "BL", "LUMP SUM") else 2
            assert billed_qty == str(expected_qty)
            assert abs(rate * expected_qty - ext) < 1e-4, (
                f"Bad arithmetic on {code} ({basis}): {rate}*{expected_qty} != {ext}"
            )
            running += ext
        assert abs(running - tot_printed) < 1e-4


def test_mixed_additive_packages_use_neutral_generic_unit_on_container_rows() -> None:
    target = {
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
                "numberAndTypeOfPackages": [
                    {"packageQuantity": 120, "packageFamily": "CARTON"},
                    {"packageQuantity": 40, "packageFamily": "DRUM"},
                ],
                "splitGoodsPlacement": [
                    {"equipmentIdentifier": "MSCU1111111", "packageQuantity": 80},
                    {"equipmentIdentifier": "MSCU2222222", "packageQuantity": 80},
                ],
            }
        ],
    }
    rows = _prepare_container_rows(target, {}, random.Random(7))
    assert len(rows) == 2
    for row in rows:
        assert "CARTON" not in row.pkg_str.upper()
        assert "CTN" not in row.pkg_str.upper()
        assert "80" in row.pkg_str


def test_double_prefix_shipper_id_fixed() -> None:
    for sd in range(60):
        line = _format_party_id_line(
            {"identifierType": "IMPORTER_EXPORTER_REGISTRATION_NUMBER", "value": "EXP991122"},
            "EGYPT",
            "SHIPPER",
            random.Random(sd),
            role_key="shipper",
        )
        assert "SHIPPER SHIPPER" not in line.upper()


def test_vertical_dividers_never_cross_continuation_banner() -> None:
    reg = RenderRegionSpec(
        region_id="R_CARGO",
        role="cargo_canvas",
        region_kind="cargo_table",
        box=(0.05, 0.48, 0.95, 0.635),
        borders=(True, True, True, True),
    )
    plan = build_unified_table_column_plan("cargo", 0.05, 0.95, [0.22, 0.34, 0.74, 0.87])
    carrier = carrier_identity_from_r35_scenario(
        {"transport": {"carrierName": "NORDIC LINE"}}, {}, {}, seed=1
    )
    # Create 12 container rows so they overflow a shallow 0.14 canvas and trigger continuation banner
    items = [
        _CargoLineItem(
            kind="container_row",
            col_values={
                "marks_and_container": f"NHML{1000000 + i}",
                "packages": "100 CTNS",
                "description": f"CARGO ITEM LINE {i}",
                "gross_weight": "10,000 KGS",
                "measurement": "25.00 CBM",
            },
            full_lines=(f"NHML{1000000 + i} 100 CTNS 10,000 KGS 25.00 CBM",),
            fact_paths=(),
        )
        for i in range(12)
    ]
    lines, rules, _mentions, rem = _pack_cargo_items_into_canvas(
        items,
        reg,
        plan,
        carrier,
        595.28,
        841.89,
        0,
        border_weight="thin",
        stroke_rgb=(0.18, 0.18, 0.18),
        entry_rgb=(0.04, 0.04, 0.04),
        fs_nom=8.5,
        line_pitch_mult=1.22,
        row_gap_pt=4.0,
        has_more_pages_hint=True,
    )
    assert len(rem) > 0
    banner = [ln for ln in lines if "CONTINUED ON ATTACHED SHEET" in ln.text]
    assert len(banner) == 1
    banner_y1 = banner[0].y1
    for r in rules:
        if abs(r.x1 - r.x2) < 1e-4:  # vertical divider
            assert r.y2 <= banner_y1, f"Vertical divider y2={r.y2} crossed banner y1={banner_y1}!"


def test_validate_page_geometry_catches_horizontal_box_bleed() -> None:
    spec = VectorPageSpec(
        aspect_ratio=0.707,
        page_width_pt=595.28,
        rects=(
            VectorRect(
                x1=0.05,
                y1=0.10,
                x2=0.25,
                y2=0.14,
                borders=RegionBorders("thin", "thin", "thin", "thin"),
            ),
        ),
        rules=(),
        text_lines=(
            VectorTextLine(
                text="THIS VERY LONG UNCOMPRESSED STRING BLEEDS RIGHT OUTSIDE THE COMPARTMENT WALL",
                x1=0.055,
                y1=0.11,
                x2=0.245,
                y2=0.125,
                font_family="Helvetica",
                font_size_pt=9.0,
                match_box_width_tz=False,
                explicit_tz_pct=100.0,
            ),
        ),
    )
    with pytest.raises(PageGeometryValidationError, match="bleeds outside compartment"):
        validate_page_geometry(spec, check_horizontal_ink_bounds=True)


def test_stationery_default_profile_eliminates_regex_giveaways() -> None:
    carrier = carrier_identity_from_r35_scenario(
        {"transport": {"carrierName": "NORDIC LINE"}}, {}, {}, seed=99
    )
    for sd in range(40):
        prof = sample_default_stationery_profile(
            sd, carrier=carrier, form_style="full_ruled", is_sea_waybill=True
        )
        # Sea waybill micro-notices & clauses must NEVER demand paper original surrender
        for txt in (*prof.cover_legal_clauses, *prof.micro_legal_notices):
            assert "ONE ORIGINAL BILL OF LADING" not in txt.upper()
            assert "SURRENDER OF ONE" not in txt.upper()
        for role in ("export_refs", "other_ref_box", "service_contract"):
            adm = "\n".join(
                format_non_formulaic_admin_lines(
                    prof, carrier=carrier, rng=random.Random(sd), slot_role=role
                )
            )
            assert "FILE NO.:" not in adm
            assert "DOC REF:" not in adm
            assert "SC-" not in adm


# ---------------------------------------------------------------------------
# 4. Physical Form Contract (Shared X, Open Semi-Ruled Preservation, Vertical Repair, Strokes)
# ---------------------------------------------------------------------------


def _build_stepped_cover_tree() -> tuple[GuillotineNode, list[str], BoxTuple]:
    """Build a cover tree with stepped party right edges (0.50 vs 0.54 vs 0.48) & mismatched cargo header."""
    # Band 0: shipper (0.50) | bl_number (0.50)
    # Band 1: consignee (0.54) | export_refs (0.46)
    # Band 2: notify (0.48) | forwarding_agent (0.52)
    # Band 3: port_loading (0.50) | port_discharge (0.50)
    # Band 4: spacer (0.04) | cargo_header (0.96)
    # Band 5: cargo_canvas (1.00)
    # Band 6: freight_payable (0.50) | signature (0.50)
    roles = [
        "shipper",
        "bl_number",
        "consignee",
        "export_refs",
        "notify",
        "forwarding_agent",
        "port_loading",
        "port_discharge",
        "cargo_header",
        "cargo_canvas",
        "freight_payable",
        "signature",
    ]
    tree = canonicalize_tree(
        GuillotineNode(
            kind="V",
            ratios=(0.12, 0.12, 0.12, 0.06, 0.03, 0.35, 0.20),
            children=(
                GuillotineNode(
                    kind="H",
                    ratios=(0.50, 0.50),
                    children=(
                        GuillotineNode(kind="leaf", leaf_idx=0, region_id="R0", role="shipper"),
                        GuillotineNode(kind="leaf", leaf_idx=1, region_id="R1", role="bl_number"),
                    ),
                ),
                GuillotineNode(
                    kind="H",
                    ratios=(0.54, 0.46),
                    children=(
                        GuillotineNode(kind="leaf", leaf_idx=2, region_id="R2", role="consignee"),
                        GuillotineNode(kind="leaf", leaf_idx=3, region_id="R3", role="export_refs"),
                    ),
                ),
                GuillotineNode(
                    kind="H",
                    ratios=(0.48, 0.52),
                    children=(
                        GuillotineNode(kind="leaf", leaf_idx=4, region_id="R4", role="notify"),
                        GuillotineNode(
                            kind="leaf", leaf_idx=5, region_id="R5", role="forwarding_agent"
                        ),
                    ),
                ),
                GuillotineNode(
                    kind="H",
                    ratios=(0.50, 0.50),
                    children=(
                        GuillotineNode(
                            kind="leaf", leaf_idx=6, region_id="R6", role="port_loading"
                        ),
                        GuillotineNode(
                            kind="leaf", leaf_idx=7, region_id="R7", role="port_discharge"
                        ),
                    ),
                ),
                GuillotineNode(
                    kind="H",
                    ratios=(0.04, 0.96),
                    children=(
                        GuillotineNode(kind="spacer"),
                        GuillotineNode(
                            kind="leaf", leaf_idx=8, region_id="R8", role="cargo_header"
                        ),
                    ),
                ),
                GuillotineNode(kind="leaf", leaf_idx=9, region_id="R9", role="cargo_canvas"),
                GuillotineNode(
                    kind="H",
                    ratios=(0.50, 0.50),
                    children=(
                        GuillotineNode(
                            kind="leaf", leaf_idx=10, region_id="R10", role="freight_payable"
                        ),
                        GuillotineNode(kind="leaf", leaf_idx=11, region_id="R11", role="signature"),
                    ),
                ),
            ),
        )
    )
    return tree, roles, (0.04, 0.04, 0.96, 0.96)


def _node_boxes_from_tree(tree: GuillotineNode, frame: BoxTuple) -> tuple[Any, np.ndarray]:
    flat = flatten_tree_unbounded(tree)
    leaf_boxes = resolve_tree_boxes(tree, frame)
    n = len(flat.node_kind)
    boxes = np.zeros((n, 4), dtype=np.float64)
    # Resolve all internal + leaf + spacer boxes cleanly via walk
    boxes[0] = frame
    children: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        p = int(flat.node_parent[i])
        if p >= 0:
            children[p].append(i)
    for p in range(n):
        children[p].sort(key=lambda idx: int(flat.node_sib_pos[idx]))
        if not children[p]:
            continue
        px1, py1, px2, py2 = boxes[p]
        ratios = [float(flat.node_ratio[c]) for c in children[p]]
        tot = sum(ratios)
        cur = py1 if int(flat.node_kind[p]) == 1 else px1
        span = (py2 - py1) if int(flat.node_kind[p]) == 1 else (px2 - px1)
        for k, c in enumerate(children[p]):
            nxt = (
                (py2 if int(flat.node_kind[p]) == 1 else px2)
                if k == len(children[p]) - 1
                else cur + (ratios[k] / tot) * span
            )
            if int(flat.node_kind[p]) == 1:
                boxes[c] = (px1, cur, px2, nxt)
            else:
                boxes[c] = (cur, py1, nxt, py2)
            cur = nxt
    assert len(leaf_boxes) > 0
    return flat, boxes


def test_shared_x_solver_snaps_full_ruled_and_preserves_open_semi_ruled() -> None:
    tree, roles, frame = _build_stepped_cover_tree()
    flat, raw_boxes = _node_boxes_from_tree(tree, frame)

    # 1. Under `full_ruled`: shipper/consignee/notify right walls MUST snap to one spine AND
    #    cargo_header must absorb the 4% outer spacer to match cargo_canvas!
    solved_full = solve_shared_x_boundaries(
        flat, raw_boxes, roles, border_probs=None, form_style="full_ruled"
    )
    leaf_by_role = {
        roles[int(flat.node_leaf_idx[i])]: solved_full[i]
        for i in range(len(flat.node_kind))
        if int(flat.node_kind[i]) == 3
    }
    assert abs(leaf_by_role["shipper"][2] - leaf_by_role["consignee"][2]) < 1e-4
    assert abs(leaf_by_role["consignee"][2] - leaf_by_role["notify"][2]) < 1e-4
    assert abs(leaf_by_role["cargo_header"][0] - leaf_by_role["cargo_canvas"][0]) < 1e-4
    assert abs(leaf_by_role["cargo_header"][2] - leaf_by_role["cargo_canvas"][2]) < 1e-4

    # 2. Under `semi_ruled_horiz` with NO bordered right wall (RealVal #39/#64):
    #    party right walls MUST stay untouched while cargo_header still ties cleanly!
    zero_bprobs = np.zeros((len(flat.node_kind), 4), dtype=np.float64)
    solved_semi = solve_shared_x_boundaries(
        flat, raw_boxes, roles, border_probs=zero_bprobs, form_style="semi_ruled_horiz"
    )
    semi_by_role = {
        roles[int(flat.node_leaf_idx[i])]: solved_semi[i]
        for i in range(len(flat.node_kind))
        if int(flat.node_kind[i]) == 3
    }
    raw_by_role = {
        roles[int(flat.node_leaf_idx[i])]: raw_boxes[i]
        for i in range(len(flat.node_kind))
        if int(flat.node_kind[i]) == 3
    }
    assert abs(semi_by_role["consignee"][2] - raw_by_role["consignee"][2]) < 1e-6
    assert abs(semi_by_role["notify"][2] - raw_by_role["notify"][2]) < 1e-6
    assert abs(semi_by_role["cargo_header"][0] - semi_by_role["cargo_canvas"][0]) < 1e-4


def test_vertical_capacity_repair_untouches_healthy_and_rescues_starved() -> None:
    tree, roles, frame = _build_stepped_cover_tree()
    flat, healthy_boxes = _node_boxes_from_tree(tree, frame)
    repaired_healthy = repair_starved_vertical_bands(
        flat, healthy_boxes, roles, page_role="cover_bl", has_freight_grid=False
    )
    assert np.allclose(repaired_healthy, healthy_boxes, atol=1e-7)

    # Now starve `bl_number` band down to 0.008 while adding a 0.06 sibling spacer
    starved_tree = canonicalize_tree(
        GuillotineNode(
            kind="V",
            ratios=(0.008, 0.06, 0.30, 0.632),
            children=(
                GuillotineNode(kind="leaf", leaf_idx=0, region_id="R0", role="bl_number"),
                GuillotineNode(kind="spacer"),
                GuillotineNode(kind="leaf", leaf_idx=1, region_id="R1", role="shipper"),
                GuillotineNode(kind="leaf", leaf_idx=2, region_id="R2", role="cargo_canvas"),
            ),
        )
    )
    fl_s, bx_s = _node_boxes_from_tree(starved_tree, (0.04, 0.04, 0.96, 0.96))
    rep_s = repair_starved_vertical_bands(
        fl_s, bx_s, ["bl_number", "shipper", "cargo_canvas"], page_role="cover_bl"
    )
    bl_idx = next(i for i in range(len(fl_s.node_kind)) if int(fl_s.node_leaf_idx[i]) == 0)
    assert (rep_s[bl_idx, 3] - rep_s[bl_idx, 1]) >= 0.016

    # Negative control: compact real cargo_canvas (0.125) and tiny [OCCUPIED_UNKNOWN] (0.008)
    # MUST remain 100% untouched (IoU == 1.0)!
    compact_real = canonicalize_tree(
        GuillotineNode(
            kind="V",
            ratios=(0.018, 0.008, 0.055, 0.125, 0.794),
            children=(
                GuillotineNode(kind="leaf", leaf_idx=0, region_id="R0", role="bl_number"),
                GuillotineNode(kind="leaf", leaf_idx=1, region_id="R1", role="[OCCUPIED_UNKNOWN]"),
                GuillotineNode(kind="leaf", leaf_idx=2, region_id="R2", role="shipper"),
                GuillotineNode(kind="leaf", leaf_idx=3, region_id="R3", role="cargo_canvas"),
                GuillotineNode(kind="leaf", leaf_idx=4, region_id="R4", role="legal_prose"),
            ),
        )
    )
    fl_c, bx_c = _node_boxes_from_tree(compact_real, (0.04, 0.04, 0.96, 0.96))
    rep_c = repair_starved_vertical_bands(
        fl_c,
        bx_c,
        ["bl_number", "[OCCUPIED_UNKNOWN]", "shipper", "cargo_canvas", "legal_prose"],
        page_role="cover_bl",
        has_freight_grid=False,
    )
    assert np.allclose(rep_c, bx_c, atol=1e-7)


def test_single_owner_strokes_semi_ruled_open_sides_and_realval15_coherence() -> None:
    regions = (
        RenderRegionSpec(
            "R0", "shipper", "party_box", (0.05, 0.05, 0.50, 0.16), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R1", "bl_number", "field_box", (0.50, 0.05, 0.95, 0.16), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R2", "consignee", "party_box", (0.05, 0.16, 0.50, 0.27), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R3", "notify", "party_box", (0.05, 0.27, 0.50, 0.38), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R4", "port_loading", "field_box", (0.05, 0.38, 0.50, 0.43), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R5", "port_discharge", "field_box", (0.50, 0.38, 0.95, 0.43), (True, True, True, True)
        ),
        # RealVal #15 exception: `freight_payable` ends RIGHT AT `cargo_y` (`0.48`)!
        RenderRegionSpec(
            "R6", "freight_payable", "field_box", (0.05, 0.43, 0.50, 0.48), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R7", "cargo_header", "table_header", (0.05, 0.48, 0.95, 0.52), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R8", "cargo_canvas", "cargo_table", (0.05, 0.52, 0.95, 0.85), (True, True, True, True)
        ),
    )
    bp = RenderPageBlueprint(
        page_id="test_p0",
        page_role="cover_bl",
        form_style="semi_ruled_horiz",
        has_freight_grid=False,
        aspect_ratio=0.707,
        frame=(0.05, 0.05, 0.95, 0.85),
        regions=regions,
        overlays=(),
        cargo_plan=build_unified_table_column_plan("cargo", 0.05, 0.95, [0.22, 0.35, 0.75, 0.87]),
        freight_plan=None,
    )
    # RealVal #15 exception MUST pass hard invariants!
    assert audit_cover_hard_invariants(bp) == []

    # Under `semi_ruled_horiz` with no freight grid: ZERO vertical box walls emitted!
    semi_rules = resolve_page_border_segments(
        regions,
        frame=bp.frame,
        form_style="semi_ruled_horiz",
        has_freight_grid=False,
        border_weight="thin",
    )
    h_rules = [r for r in semi_rules if abs(r.y1 - r.y2) < 1e-4]
    v_rules = [r for r in semi_rules if abs(r.x1 - r.x2) < 1e-4]
    assert len(h_rules) >= 5
    assert len(v_rules) == 0


def test_multi_order_freight_plan_variants() -> None:
    p0 = build_freight_table_plan_v2(0.05, 0.95, [0.35, 0.50, 0.65, 0.82], schema_variant=0)
    p1 = build_freight_table_plan_v2(0.05, 0.95, [0.35, 0.50, 0.65, 0.82], schema_variant=1)
    assert [c.semantic_function for c in p0.columns] == [
        "charge_description",
        "basis",
        "rate",
        "prepaid",
        "collect",
    ]
    assert [c.semantic_function for c in p1.columns] == [
        "charge_description",
        "rate",
        "basis",
        "prepaid",
        "collect",
    ]


# ---------------------------------------------------------------------------
# 5. Upgraded Gate-0 Adversarial & Positive-Retention Suite (`evidence_gate.py`)
# ---------------------------------------------------------------------------


def _mk_page(lines: list[tuple[str, tuple[float, float, float, float]]]) -> dict[str, Any]:
    return {
        "index": 0,
        "width": 1000.0,
        "height": 1414.0,
        "regions": [{"index": i, "text": t, "box": list(b)} for i, (t, b) in enumerate(lines)],
    }


def _baseline_valid_target_and_pages() -> tuple[dict[str, Any], dict[str, Any]]:
    target: dict[str, Any] = {
        "billOfLadingNumber": "NHML88442211",
        "bookingNumber": "BK991122",
        "documentType": "BILL_OF_LADING",
        "negotiability": "negotiable",
        "numberOfOriginals": 3,
        "issueDate": "2026-04-10",
        "shippedOnBoardDate": "2026-04-08",
        "transport": {
            "carrierName": "NORDIC HORIZON LINE",
            "carrierCode": "NHML",
            "vesselName": "BALTIC STAR",
            "voyageNumber": "412E",
        },
        "route": {
            "portOfLoading": {"name": "HAMBURG"},
            "portOfDischarge": {"name": "JEBEL ALI"},
        },
        "parties": {
            "shipper": {
                "name": "RHINE VALVES GMBH",
                "addressLine": "14 HARBOUR ROAD HAMBURG, GERMANY",
                "country": "GERMANY",
                "contactDetails": {"phoneNumbers": ["+49 40 5551234"]},
                "partyIdentifiers": [
                    {"identifierType": "VALUE_ADDED_TAX_NUMBER", "value": "DE294810539"}
                ],
            },
            "consignee": {
                "name": "GULF FLOW TRADING LLC",
                "addressLine": "PLOT 18 AL QUOZ DUBAI, UNITED ARAB EMIRATES",
                "country": "UNITED ARAB EMIRATES",
            },
        },
        "containerInformation": [
            {
                "equipmentIdentifier": "NHMU1234567",
                "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                "typeCategory": "GENERAL_PURPOSE",
                "seals": [{"sealNumber": "SL998877"}],
            }
        ],
        "goodsItemDetails": [
            {
                "description": "INDUSTRIAL BRASS VALVES",
                "numberAndTypeOfPackages": [{"packageQuantity": 200, "packageFamily": "CASK"}],
                "grossWeight": {"value": 12400.0, "unit": "kilogram"},
                "splitGoodsPlacement": [
                    {"equipmentIdentifier": "NHMU1234567", "packageQuantity": 200}
                ],
            }
        ],
    }
    cover_lines = [
        ("SHIPPER", (0.05, 0.06, 0.30, 0.08)),
        ("RHINE VALVES GMBH", (0.05, 0.085, 0.40, 0.10)),
        ("14 HARBOUR ROAD HAMBURG, GERMANY", (0.05, 0.105, 0.42, 0.12)),
        ("VAT: DE294810539  TEL: +49 40 5551234", (0.05, 0.125, 0.42, 0.14)),
        ("CONSIGNEE", (0.05, 0.17, 0.30, 0.19)),
        ("GULF FLOW TRADING LLC", (0.05, 0.195, 0.40, 0.21)),
        ("PLOT 18 AL QUOZ DUBAI, UNITED ARAB EMIRATES", (0.05, 0.215, 0.44, 0.23)),
        ("B/L NO.", (0.55, 0.06, 0.70, 0.08)),
        ("NHML88442211", (0.55, 0.085, 0.78, 0.105)),
        ("B/N", (0.55, 0.12, 0.65, 0.135)),
        ("BK991122", (0.55, 0.14, 0.75, 0.155)),
        ("SCAC", (0.80, 0.12, 0.88, 0.135)),
        ("NHML", (0.80, 0.14, 0.90, 0.155)),
        ("OCEAN VESSEL", (0.05, 0.38, 0.25, 0.395)),
        ("BALTIC STAR / 412E", (0.05, 0.40, 0.35, 0.415)),
        ("PORT OF LOADING", (0.05, 0.43, 0.28, 0.445)),
        ("HAMBURG", (0.05, 0.45, 0.25, 0.465)),
        ("PORT OF DISCHARGE", (0.52, 0.43, 0.78, 0.445)),
        ("JEBEL ALI", (0.52, 0.45, 0.72, 0.465)),
        ("NHMU1234567 40'HC SEAL: SL998877 200 CASKS 12,400.00 KGS", (0.05, 0.55, 0.92, 0.57)),
        ("INDUSTRIAL BRASS VALVES", (0.35, 0.58, 0.70, 0.60)),
        ("NO. OF ORIGINAL B/L", (0.05, 0.82, 0.28, 0.835)),
        ("THREE (3)", (0.05, 0.84, 0.20, 0.855)),
        ("SHIPPED ON BOARD", (0.05, 0.87, 0.28, 0.885)),
        ("08 APR 2026", (0.05, 0.89, 0.22, 0.905)),
        ("DATE OF ISSUE", (0.55, 0.87, 0.75, 0.885)),
        ("10 APR 2026", (0.55, 0.89, 0.72, 0.905)),
    ]
    return target, {"pages": [_mk_page(cover_lines)]}


def test_evidence_gate_accepts_valid_bn_and_detects_headingless_legal_page() -> None:
    tgt, pages = _baseline_valid_target_and_pages()
    assert audit_r35_post_ocr_evidence(tgt, pages) == []

    # Heading-less dense numbered legal back page MUST be detected as legal!
    legal_clauses = [
        (
            f"{i}. CLAUSE {i} MARITIME LIABILITY. Carrier liability under Hague-Visby and York-Antwerp "
            "General Average rules applies to every package or container received from Shipper in "
            "apparent good order and condition subject to Carrier Tariff and Himalaya protection.",
            (0.05, 0.05 + i * 0.06, 0.95, 0.09 + i * 0.06),
        )
        for i in range(1, 13)
    ]
    assert _is_legal_page(legal_clauses)

    # A continuation rider containing an ISO 6346 container ID must NEVER be skipped as legal!
    rider_lines = [*legal_clauses, ("NHMU1234567 40'HC 100 CTNS", (0.05, 0.85, 0.80, 0.88))]
    assert not _is_legal_page(rider_lines)


def test_evidence_gate_adversarial_mutations_all_caught() -> None:
    # 1. Bare uncaptioned SCAC (`2/44`, `31/31`)
    tgt, pages = _baseline_valid_target_and_pages()
    pages["pages"][0]["regions"] = [r for r in pages["pages"][0]["regions"] if r["text"] != "SCAC"]
    errs = audit_r35_post_ocr_evidence(tgt, pages)
    assert any("carrier_scac_heading_missing" in e for e in errs)

    # 2. False booking with unrelated cue (`46/46`)
    tgt, pages = _baseline_valid_target_and_pages()
    tgt["bookingNumber"] = "ZZZ99999"
    pages["pages"][0]["regions"].append(
        {"index": 99, "text": "REMARKS: ZZZ99999", "box": [0.35, 0.65, 0.60, 0.67]}
    )
    errs = audit_r35_post_ocr_evidence(tgt, pages)
    assert any("booking_not_in_owned_slot" in e for e in errs)

    # 3. Date swap (`issueDate` <-> `shippedOnBoardDate`: `61/61`)
    tgt, pages = _baseline_valid_target_and_pages()
    tgt["issueDate"], tgt["shippedOnBoardDate"] = tgt["shippedOnBoardDate"], tgt["issueDate"]
    errs = audit_r35_post_ocr_evidence(tgt, pages)
    assert any("shippedOnBoardDate_cue_missing" in e or "issueDate_swapped" in e for e in errs)

    # 4. `issueDate` only on INVOICE line (`35/35`)
    tgt, pages = _baseline_valid_target_and_pages()
    for r in pages["pages"][0]["regions"]:
        if r["text"] == "10 APR 2026":
            r["text"] = "INVOICE DATE: 10 APR 2026"
    errs = audit_r35_post_ocr_evidence(tgt, pages)
    assert any("issueDate_only_on_invoice_line" in e for e in errs)

    # 5. Package family literal miss (`CASK` `90/90`)
    tgt, pages = _baseline_valid_target_and_pages()
    for r in pages["pages"][0]["regions"]:
        if "200 CASKS" in r["text"]:
            r["text"] = r["text"].replace("200 CASKS", "200 PKGS")
    errs = audit_r35_post_ocr_evidence(tgt, pages)
    assert any("package_family_unwitnessed" in e for e in errs)

    # 6. Omitted `STEEL DRUMS` packaging material (`17/17`)
    tgt, pages = _baseline_valid_target_and_pages()
    pages["pages"][0]["regions"].append(
        {"index": 99, "text": "PACKED IN 200 STEEL DRUMS", "box": [0.35, 0.63, 0.70, 0.65]}
    )
    errs = audit_r35_post_ocr_evidence(tgt, pages)
    assert any("omitted_package_material_printed" in e for e in errs)

    # 7. Omitted seal in container row (`124/124`)
    tgt, pages = _baseline_valid_target_and_pages()
    pages["pages"][0]["regions"].append(
        {"index": 99, "text": "SEAL: EXTRA99881", "box": [0.05, 0.575, 0.30, 0.59]}
    )
    errs = audit_r35_post_ocr_evidence(tgt, pages)
    assert any("omitted_seal_printed" in e for e in errs)

    # 8. Omitted party ID in consignee box (`124/124`)
    tgt, pages = _baseline_valid_target_and_pages()
    pages["pages"][0]["regions"].append(
        {"index": 99, "text": "TRN: 100452988100003", "box": [0.05, 0.235, 0.35, 0.25]}
    )
    errs = audit_r35_post_ocr_evidence(tgt, pages)
    assert any("omitted_party_id_printed:consignee" in e for e in errs)

    # 9. Party country stripped (`94/94`)
    tgt, pages = _baseline_valid_target_and_pages()
    for r in pages["pages"][0]["regions"]:
        r["text"] = r["text"].replace("GERMANY", "EU")
    errs = audit_r35_post_ocr_evidence(tgt, pages)
    assert any("party_country_missing:shipper" in e for e in errs)

    # 10. Reefer setpoint missing (`9/9`)
    tgt, pages = _baseline_valid_target_and_pages()
    tgt["containerInformation"][0]["temperatureSetpoint"] = {"value": -18.0, "unit": "celsius"}
    errs = audit_r35_post_ocr_evidence(tgt, pages)
    assert any("reefer_setpoint_unwitnessed" in e for e in errs)


def test_clerk_end_to_end_68_hs_codes_and_case219_rng_invariance() -> None:
    """Verify 68-HS-code splitting succeeds AND changing cover box geometry does not shift cargo RNG."""
    pb = load_carrier_phrase_bank()
    _cond, scen, rmeta = sample_r35_document_spec(seed=920005, phrase_bank=pb)
    tgt = dict(scen["target"])
    goods0 = dict(tgt["goodsItemDetails"][0])
    goods0["hsCodes"] = [f"85{i:04d}" for i in range(1, 69)]
    tgt["goodsItemDetails"] = [goods0]

    carrier = carrier_identity_from_r35_scenario(tgt, scen["render_options"], rmeta, seed=920005)
    cover_regions = (
        RenderRegionSpec(
            "R0", "shipper", "party_box", (0.04, 0.04, 0.50, 0.16), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R1", "bl_number", "field_box", (0.50, 0.04, 0.96, 0.10), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R2", "booking_ref", "field_box", (0.50, 0.10, 0.96, 0.16), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R3", "consignee", "party_box", (0.04, 0.16, 0.50, 0.28), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R4", "export_refs", "field_box", (0.50, 0.16, 0.96, 0.28), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R5", "notify", "party_box", (0.04, 0.28, 0.50, 0.38), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R6", "delivery_agent", "party_box", (0.50, 0.28, 0.96, 0.38), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R7", "vessel_voyage", "field_box", (0.04, 0.38, 0.50, 0.42), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R8", "port_loading", "field_box", (0.50, 0.38, 0.96, 0.42), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R9", "port_discharge", "field_box", (0.04, 0.42, 0.50, 0.46), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R10", "place_delivery", "field_box", (0.50, 0.42, 0.96, 0.46), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R11",
            "cargo_header",
            "table_header",
            (0.04, 0.46, 0.96, 0.50),
            (True, True, True, True),
        ),
        RenderRegionSpec(
            "R12", "cargo_canvas", "cargo_table", (0.04, 0.50, 0.96, 0.80), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R13",
            "freight_payable",
            "field_box",
            (0.04, 0.80, 0.50, 0.86),
            (True, True, True, True),
        ),
        RenderRegionSpec(
            "R14", "num_originals", "field_box", (0.50, 0.80, 0.96, 0.86), (True, True, True, True)
        ),
        RenderRegionSpec(
            "R15",
            "issue_place_date",
            "field_box",
            (0.04, 0.86, 0.50, 0.94),
            (True, True, True, True),
        ),
        RenderRegionSpec(
            "R16", "signature", "field_box", (0.50, 0.86, 0.96, 0.94), (True, True, True, True)
        ),
    )
    rider_bp = RenderPageBlueprint(
        page_id="rider",
        page_role="continuation_rider",
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=0.707,
        frame=(0.04, 0.04, 0.96, 0.94),
        regions=(
            RenderRegionSpec(
                "RR0",
                "document_title",
                "static_header",
                (0.04, 0.04, 0.65, 0.09),
                (True, True, True, True),
            ),
            RenderRegionSpec(
                "RR1", "bl_number", "field_box", (0.65, 0.04, 0.96, 0.09), (True, True, True, True)
            ),
            RenderRegionSpec(
                "RR2",
                "cargo_header",
                "table_header",
                (0.04, 0.09, 0.96, 0.13),
                (True, True, True, True),
            ),
            RenderRegionSpec(
                "RR3",
                "cargo_canvas",
                "cargo_table",
                (0.04, 0.13, 0.96, 0.94),
                (True, True, True, True),
            ),
        ),
        overlays=(),
        cargo_plan=build_unified_table_column_plan("cargo", 0.04, 0.96, [0.22, 0.34, 0.74, 0.87]),
        freight_plan=None,
    )
    cover_bp = RenderPageBlueprint(
        page_id="cover",
        page_role="cover_bl",
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=0.707,
        frame=(0.04, 0.04, 0.96, 0.94),
        regions=cover_regions,
        overlays=(),
        cargo_plan=build_unified_table_column_plan("cargo", 0.04, 0.96, [0.22, 0.34, 0.74, 0.87]),
        freight_plan=None,
    )
    pkt = MultiPagePacketBlueprint(
        packet_id="test_hs68",
        carrier=carrier,
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=0.707,
        topology_mode="mode_a_lm",
        cover=cover_bp,
        riders=(rider_bp,),
    )
    bundle = clerk_fill_r35_packet(
        pkt,
        tgt,
        scen["render_options"],
        rmeta,
        document_id="test_hs68",
        seed=920005,
        extra_rider_factory=lambda _p, _sd: rider_bp,
        validate=True,
    )
    assert bundle.conservation.conservation_ok, (
        f"Missing facts: {bundle.conservation.missing_facts}"
    )
    assert bundle.pages_rendered >= 1

    # Verify `case219` RNG invariance: shifting `export_refs` box width slightly MUST leave
    # cargo text line y-coordinates inside the unchanged `cargo_canvas` 100% identical!
    cover_regions_shifted = tuple(
        RenderRegionSpec(
            r.region_id,
            r.role,
            r.region_kind,
            (0.52, r.box[1], r.box[2], r.box[3]) if r.region_id == "R4" else r.box,
            r.borders,
        )
        for r in cover_regions
    )
    pkt2 = MultiPagePacketBlueprint(
        packet_id="test_hs68_shifted",
        carrier=carrier,
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=0.707,
        topology_mode="mode_a_lm",
        cover=RenderPageBlueprint(
            page_id="cover",
            page_role="cover_bl",
            form_style="full_ruled",
            has_freight_grid=False,
            aspect_ratio=0.707,
            frame=(0.04, 0.04, 0.96, 0.94),
            regions=cover_regions_shifted,
            overlays=(),
            cargo_plan=cover_bp.cargo_plan,
            freight_plan=None,
        ),
        riders=(rider_bp,),
    )
    bundle2 = clerk_fill_r35_packet(
        pkt2,
        tgt,
        scen["render_options"],
        rmeta,
        document_id="test_hs68_shifted",
        seed=920005,
        extra_rider_factory=lambda _p, _sd: rider_bp,
        validate=True,
    )
    cargo_ys_1 = [
        (ln.text, round(ln.y1, 5))
        for ln in bundle.document_spec.pages[0].text_lines
        if ln.region_id == "R12"
    ]
    cargo_ys_2 = [
        (ln.text, round(ln.y1, 5))
        for ln in bundle2.document_spec.pages[0].text_lines
        if ln.region_id == "R12"
    ]
    assert cargo_ys_1 == cargo_ys_2


# ---------------------------------------------------------------------------
# 6. Layer 1C Arm 2+ Stationery Bank Contract, Anti-Leakage & Dual Captions
# ---------------------------------------------------------------------------


def _make_valid_arm2plus_payload(*, is_sea_waybill: bool = False) -> dict[str, Any]:
    role_caps = {r: r.replace("_", " ").title() for r in CORE_CAPTION_ROLES}
    role_caps["other_ref_box"] = "Export References"
    role_caps["other_route_box"] = "Domestic Routing / Export Instructions"
    role_caps["consignee"] = (
        "Consignee (Non-Negotiable)"
        if is_sea_waybill
        else 'Consignee (Not negotiable unless consigned "To Order")'
    )
    role_caps["bl_number"] = "Sea Waybill No." if is_sea_waybill else "Bill of Lading No."
    role_caps["pre_carriage"] = "Pre-Carriage by*"
    role_caps["place_receipt"] = "Place of Receipt*"
    role_caps["place_delivery"] = "Place of Delivery*"
    role_caps["final_dest"] = "Final Destination*"
    role_caps["num_originals"] = "Number of Original Bills of Lading"
    short_caps = {r: role_caps[r][:18].strip() for r in CORE_CAPTION_ROLES}
    short_caps["consignee"] = "Consignee"
    short_caps["other_ref_box"] = "Export Ref."
    short_caps["other_route_box"] = "Routing Instr."
    short_caps["num_originals"] = "No. of Orig. B/L"
    short_caps["place_delivery"] = "Place of Delivery*"
    return {
        "caption_casing": "mixed_sentence",
        "use_numbered_boxes": False,
        "title_subtitle": (
            "Non-Negotiable Sea Waybill for Combined Transport"
            if is_sea_waybill
            else 'For "Port-to-Port" or "Combined Transport"'
        ),
        "multimodal_asterisk_footnote": "*Applicable only when used as a Multimodal Transport document.",
        "admin_ref_style": "shipment_ref",
        "role_captions": role_caps,
        "short_role_captions": short_caps,
        "cargo_column_titles": {fn: fn.replace("_", " ").title() for fn in CARGO_COLUMN_FUNCTIONS},
        "freight_column_titles": {
            fn: fn.replace("_", " ").title() for fn in FREIGHT_COLUMN_FUNCTIONS
        },
        "middle_particulars_clause": "Above particulars as declared by Shipper without verification by Carrier.",
        "cargo_footer_clauses": [
            "Shipper warrants that all weight, measurement, and VGM declarations furnished to Carrier are accurate.",
            "Demurrage and detention charges accrue after expiry of tariff free time at destination port.",
        ],
        "cover_legal_clauses": [
            "Received by the Carrier in apparent good order and condition subject to all terms printed on reverse.",
            (
                "Delivery of the Goods shall be made to the named Consignee upon proof of identity without surrender of any original."
                if is_sea_waybill
                else "In witness whereof the Carrier has signed the number of original Bills of Lading stated on the face hereof."
            ),
        ],
        "extra_cover_clauses": [
            "Merchant shall indemnify Carrier against customs penalties caused by inaccurate particulars.",
            "Empty containers must be returned clean and undamaged to the designated depot.",
            "Carrier reserves liberty to transship or substitute vessels in accordance with its tariff.",
            "All claims for loss or damage must be notified in writing within the statutory period.",
        ],
        "micro_legal_notices": [
            "Subject to Carrier standard terms and conditions of carriage.",
            "Carrier tariff terms are incorporated herein by reference.",
        ],
    }


def test_stationery_bank_validation_blocks_leaks_tells_and_swb_contradictions(
    tmp_path: Path,
) -> None:
    # 1. Valid BL and SWB profiles parse cleanly and round-trip through JSONL bank
    bl_payload = _make_valid_arm2plus_payload(is_sea_waybill=False)
    swb_payload = _make_valid_arm2plus_payload(is_sea_waybill=True)
    bl_prof, bl_errs = validate_and_parse_stationery_profile(
        bl_payload,
        profile_id="test_bl_01",
        carrier_tier="large_carrier",
        is_sea_waybill=False,
        provenance="test",
        expected_numbered_boxes=False,
        expected_multimodal_asterisks=True,
        expected_quoted_qualifiers=True,
    )
    swb_prof, swb_errs = validate_and_parse_stationery_profile(
        swb_payload,
        profile_id="test_swb_01",
        carrier_tier="nvocc",
        is_sea_waybill=True,
        provenance="test",
        expected_numbered_boxes=False,
        expected_multimodal_asterisks=True,
        expected_quoted_qualifiers=False,
    )
    assert not bl_errs and bl_prof is not None
    assert not swb_errs and swb_prof is not None
    assert bl_prof.caption_for_role("consignee", "CONSIGNEE", compact=True) == "Consignee"
    assert '"To Order"' in bl_prof.caption_for_role("consignee", "CONSIGNEE", compact=False)

    bank_p = tmp_path / "bank.jsonl"
    bank_p.write_text(
        json.dumps(bl_prof.to_dict()) + "\n" + json.dumps(swb_prof.to_dict()) + "\n",
        encoding="utf-8",
    )
    loaded = load_stationery_bank(bank_p)
    assert len(loaded) == 2
    assert loaded[0].short_role_captions is not None
    assert loaded[0].short_role_captions["num_originals"] == "No. of Orig. B/L"

    pb = load_carrier_phrase_bank()
    _cond, scen, rmeta = sample_r35_document_spec(seed=930011, phrase_bank=pb)
    carrier = carrier_identity_from_r35_scenario(
        scen["target"], scen["render_options"], rmeta, seed=930011
    )
    picked_swb = sample_from_stationery_bank(
        loaded, 42, carrier=carrier, form_style="full_ruled", is_sea_waybill=True
    )
    assert picked_swb.is_sea_waybill is True
    assert picked_swb.profile_id == "test_swb_01"

    # 2. Reject literal schema-name tells ("Other Reference", "Other Routing")
    bad_other = _make_valid_arm2plus_payload(is_sea_waybill=False)
    bad_other["role_captions"]["other_ref_box"] = "Other Reference"
    bad_other["role_captions"]["other_route_box"] = "Other Routing"
    _, errs_other = validate_and_parse_stationery_profile(
        bad_other,
        profile_id="bad_other",
        carrier_tier="regional",
        is_sea_waybill=False,
        provenance="test",
    )
    assert len(errs_other) >= 2 and any("banned cue" in e for e in errs_other)

    # 3. Reject real carrier / city leaks
    bad_leak = _make_valid_arm2plus_payload(is_sea_waybill=False)
    bad_leak["cover_legal_clauses"][0] = "Disputes shall be decided in Hamburg under Maersk terms."
    _, errs_leak = validate_and_parse_stationery_profile(
        bad_leak,
        profile_id="bad_leak",
        carrier_tier="large_carrier",
        is_sea_waybill=False,
        provenance="test",
    )
    assert any("carrier leak" in e or "forbidden entity" in e for e in errs_leak)

    # 4. Reject box number > 16 and non-matching short num_originals
    bad_orig = _make_valid_arm2plus_payload(is_sea_waybill=False)
    bad_orig["use_numbered_boxes"] = True
    bad_orig["role_captions"]["num_originals"] = "30. NUMBER OF ORIGINALS ISSUED"
    bad_orig["short_role_captions"]["num_originals"] = "Originals"
    _, errs_orig = validate_and_parse_stationery_profile(
        bad_orig,
        profile_id="bad_orig",
        carrier_tier="boutique",
        is_sea_waybill=False,
        provenance="test",
    )
    assert any("exceeds allowed 1..16" in e for e in errs_orig)
    assert any("short.num_originals" in e for e in errs_orig)

    # 5. Reject SWB negotiability contradiction and hardcoded original counts
    bad_swb = _make_valid_arm2plus_payload(is_sea_waybill=True)
    bad_swb["role_captions"]["consignee"] = 'Consignee (Not negotiable unless consigned "To Order")'
    bad_swb["cover_legal_clauses"][1] = "Carrier has signed three original bills of lading."
    _, errs_swb = validate_and_parse_stationery_profile(
        bad_swb,
        profile_id="bad_swb",
        carrier_tier="nvocc",
        is_sea_waybill=True,
        provenance="test",
    )
    assert any("SWB negotiability" in e for e in errs_swb)
    assert any("hardcoded original" in e for e in errs_swb)

    # 6. Reject over-long strings instead of silently truncating mid-word, plus address/exporter/No:/short-* rules!
    bad_len = _make_valid_arm2plus_payload(is_sea_waybill=False)
    bad_len["title_subtitle"] = "PORT-TO-PORT OR COMBINED TRANSPORT BILL OF LADING " * 3
    bad_len["role_captions"]["consignee"] = "Consignee (Complete name and address)"
    bad_len["role_captions"]["shipper"] = "Shipper / Exporter"
    bad_len["role_captions"]["booking_ref"] = "BOOKING NO:"
    for mr in ("pre_carriage", "place_receipt", "place_delivery", "final_dest"):
        bad_len["short_role_captions"][mr] = bad_len["short_role_captions"][mr].replace("*", "")
    _, errs_len = validate_and_parse_stationery_profile(
        bad_len,
        profile_id="bad_len",
        carrier_tier="large_carrier",
        is_sea_waybill=False,
        provenance="test",
        expected_multimodal_asterisks=True,
        expected_allow_address_parenthetical=False,
        expected_allow_exporter=False,
    )
    assert any("title_subtitle exceeds" in e for e in errs_len)
    assert any("allow_address_parenthetical" in e for e in errs_len)
    assert any("allow_exporter_in_shipper" in e for e in errs_len)
    assert any("synthetic '.:' or 'No:'" in e for e in errs_len)
    assert any("short_role_captions multimodal" in e for e in errs_len)

    # 7. Gate-0 legal boilerplate allows neutral surrender prose while still rejecting contradictions!
    def _mk_pages(lines: list[tuple[str, tuple[float, float, float, float]]]) -> list[Any]:
        regs = [
            SimpleNamespace(
                text=t,
                bbox=SimpleNamespace(x0=b[0], y0=b[1], x1=b[2], y1=b[3]),
            )
            for t, b in lines
        ]
        return [SimpleNamespace(width=1000.0, height=1400.0, regions=regs)]

    neutral_pages = _mk_pages(
        [
            ("No. of Orig. B/L", (620.0, 1080.0, 740.0, 1100.0)),
            ("3/3", (620.0, 1105.0, 680.0, 1125.0)),
            (
                "This Bill of Lading is issued in the number of originals stated on the face hereof; "
                "one original must be surrendered to the Carrier.",
                (40.0, 1200.0, 600.0, 1240.0),
            ),
        ]
    )
    fails_ok = audit_r35_post_ocr_evidence({"numberOfOriginals": 3}, neutral_pages)
    assert not any("numberOfOriginals" in f for f in fails_ok), f"Unexpected fails: {fails_ok}"

    contradict_pages = _mk_pages(
        [
            ("No. of Orig. B/L", (620.0, 1080.0, 740.0, 1100.0)),
            ("1/1", (620.0, 1105.0, 680.0, 1125.0)),
        ]
    )
    fails_bad = audit_r35_post_ocr_evidence({"numberOfOriginals": 3}, contradict_pages)
    assert any("numberOfOriginals_contradiction" in f for f in fails_bad)

    # 8. Anti-leakage guard on idiom miner + Jaccard sanity
    with pytest.raises(ValueError, match="Anti-leakage"):
        mine_clean_real_train_idioms(Path("validation-r35.jsonl"))
    assert compute_profile_prose_jaccard(frozenset({"a", "b"}), frozenset({"a", "b"})) == 1.0
    assert compute_profile_prose_jaccard(frozenset({"a"}), frozenset({"b"})) == 0.0


def test_dual_caption_and_cargo_footer_render_on_blank_and_filled() -> None:
    pb = load_carrier_phrase_bank()
    _cond, scen, rmeta = sample_r35_document_spec(seed=930025, phrase_bank=pb)
    tgt = dict(scen["target"])
    tgt["documentType"] = "BILL_OF_LADING"
    # Keep 1 container + short description so `cargo_canvas` has guaranteed bottom whitespace
    if tgt.get("containerInformation"):
        tgt["containerInformation"] = list(tgt["containerInformation"])[:1]
    if tgt.get("goodsItemDetails"):
        g0 = dict(tgt["goodsItemDetails"][0])
        g0["description"] = "ELECTRONIC SWITCHGEAR ASSEMBLIES"
        g0.pop("splitGoodsPlacement", None)
        g0.pop("hsCodes", None)
        g0.pop("handlingInstructions", None)
        tgt["goodsItemDetails"] = [g0]
    if isinstance(tgt.get("parties"), dict):
        pts = dict(tgt["parties"])
        pts.pop("deliveryAgent", None)
        pts.pop("forwardingAgent", None)
        tgt["parties"] = pts
    if isinstance(tgt.get("route"), dict):
        rt = dict(tgt["route"])
        rt.pop("placeOfReceipt", None)
        rt.pop("finalDestination", None)
        tgt["route"] = rt
    carrier = carrier_identity_from_r35_scenario(tgt, scen["render_options"], rmeta, seed=930025)
    payload_dual = _make_valid_arm2plus_payload(is_sea_waybill=False)
    payload_dual["cargo_column_titles"]["description"] = "Kind of Pkgs; Particulars"
    payload_dual["cargo_column_titles"]["measurement"] = "Shipper Volume"
    payload_dual["cargo_column_titles"]["gross_weight"] = "Gross Weight (kg)"
    prof, errs = validate_and_parse_stationery_profile(
        payload_dual,
        profile_id="test_dual_render",
        carrier_tier="large_carrier",
        is_sea_waybill=False,
        provenance="test",
    )
    assert not errs and prof is not None
    assert isinstance(prof, CarrierStationeryProfile)

    # Deliberately narrow `num_originals` (75pt) and wide `cargo_canvas` to exercise both
    # compact `short_role_captions` fallback and lower-cargo preprinted clauses + `*` footnote!
    b_all = (True, True, True, True)
    cover_regions = (
        RenderRegionSpec("R0", "document_title", "text_cell", (0.50, 0.04, 0.96, 0.11), b_all),
        RenderRegionSpec("R1", "shipper", "text_cell", (0.04, 0.04, 0.50, 0.16), b_all),
        RenderRegionSpec("R2", "consignee", "text_cell", (0.04, 0.16, 0.50, 0.28), b_all),
        RenderRegionSpec("R3", "notify", "text_cell", (0.04, 0.28, 0.50, 0.37), b_all),
        RenderRegionSpec("R4", "bl_number", "text_cell", (0.50, 0.11, 0.96, 0.17), b_all),
        RenderRegionSpec("R5", "export_refs", "text_cell", (0.50, 0.17, 0.96, 0.28), b_all),
        RenderRegionSpec("R6", "vessel_voyage", "text_cell", (0.04, 0.37, 0.50, 0.43), b_all),
        RenderRegionSpec("R7", "port_loading", "text_cell", (0.50, 0.28, 0.96, 0.34), b_all),
        RenderRegionSpec("R8", "port_discharge", "text_cell", (0.50, 0.34, 0.96, 0.40), b_all),
        RenderRegionSpec("R9", "place_delivery", "text_cell", (0.50, 0.40, 0.96, 0.46), b_all),
        RenderRegionSpec("R10", "cargo_header", "table_header", (0.04, 0.46, 0.96, 0.50), b_all),
        RenderRegionSpec("R11", "cargo_canvas", "table_body", (0.04, 0.50, 0.96, 0.78), b_all),
        RenderRegionSpec("R12", "legal_prose", "text_cell", (0.04, 0.78, 0.62, 0.91), b_all),
        RenderRegionSpec("R13", "num_originals", "text_cell", (0.62, 0.78, 0.75, 0.84), b_all),
        RenderRegionSpec("R14", "issue_place_date", "text_cell", (0.75, 0.78, 0.96, 0.84), b_all),
        RenderRegionSpec("R15", "signature", "text_cell", (0.62, 0.84, 0.96, 0.91), b_all),
    )
    cover_bp = RenderPageBlueprint(
        page_id="cover",
        page_role="cover_bl",
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=0.707,
        frame=(0.04, 0.04, 0.96, 0.91),
        regions=cover_regions,
        overlays=(),
        cargo_plan=build_unified_table_column_plan("cargo", 0.04, 0.96, [0.22, 0.34, 0.74, 0.87]),
        freight_plan=None,
    )
    pkt = MultiPagePacketBlueprint(
        packet_id="test_dual_render",
        carrier=carrier,
        form_style="full_ruled",
        has_freight_grid=False,
        aspect_ratio=0.707,
        topology_mode="mode_a_lm",
        cover=cover_bp,
        riders=(),
    )
    ropts = dict(scen["render_options"])
    ropts["cargo_boilerplate_hdr"] = True
    bundle = clerk_fill_r35_packet(
        pkt,
        tgt,
        ropts,
        rmeta,
        document_id="test_dual_render",
        seed=930025,
        validate=True,
        stationery_profile=prof,
    )
    blank_texts = [ln.text for ln in bundle.blank_document_spec.pages[0].text_lines]
    joined_blank = " ".join(blank_texts)
    filled_joined = " ".join(ln.text for ln in bundle.document_spec.pages[0].text_lines)
    assert "No. of Orig. B/L" in joined_blank, (
        f"Expected compact short_role_caption in narrow R13, got: {blank_texts}"
    )
    assert "*Applicable only when used as a Multimodal Transport document." in joined_blank
    assert 'For "Port-to-Port" or "Combined Transport"' in joined_blank
    assert "VGM declarations" in joined_blank or "Demurrage and detention" in joined_blank
    # Verify stationery cargo column titles are NEVER shadowed AND `(kg)` never doubles into `(kg) (KGS)`!
    assert "Kind of Pkgs; Particulars" in joined_blank
    assert "Shipper Volume" in joined_blank
    assert "(kg) (KGS)" not in joined_blank
    # Verify stationery middle_particulars_clause is NOT shadowed by cargo_boilerplate_hdr!
    assert "Above particulars as declared by Shipper without verification by Carrier." in filled_joined
    # Verify non-formulaic admin lines never emit `OUR REF.` spam or `FILE NO.:`
    admin_sample = [
        format_non_formulaic_admin_lines(prof, carrier=carrier, rng=random.Random(i), slot_role="export_refs")
        for i in range(40)
    ]
    flat_admin = "\n".join(ln for lines in admin_sample for ln in lines)
    assert "FILE NO.:" not in flat_admin and "DOC REF:" not in flat_admin
    assert "OUR REF." not in flat_admin
