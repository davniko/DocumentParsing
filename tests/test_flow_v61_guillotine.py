"""Unit tests for Flow v6.1 Recursive Guillotine Partition schema and invariants."""

from __future__ import annotations

import html
import json
import random
import re
from pathlib import Path

import pytest

from document_ocr.synthesis.flow_v6.guillotine_schema import (
    GuillotineDocumentRecord,
    GuillotineFlatNode,
    GuillotineGlobalFrame,
    GuillotinePageRecord,
    log_weights_to_ratios,
    normalize_aspect,
    normalize_cap_font_pt,
    normalize_font_pt,
    normalize_lh,
    normalize_log_weight,
    normalize_pad_x,
    normalize_pad_y,
    ratios_to_centered_log_weights,
    resolve_flat_tree_boxes,
    verify_guillotine_partition_invariants,
)
from document_ocr.synthesis.flow_v6.planner_6a_v61 import CompositionalGuillotinePlanner6A
from document_ocr.synthesis.flow_v6.renderer_6c_v61 import render_guillotine_document_html
from document_ocr.synthesis.flow_v6.schema import StyleContext, encode_text_demand
from document_ocr.synthesis.flow_v6.surface_profile import DocSurfaceProfile


def test_centered_log_weight_roundtrip_and_zero_mean() -> None:
    ratios = [0.15, 0.35, 0.50]
    zs = ratios_to_centered_log_weights(ratios)
    assert abs(sum(zs)) < 1e-6
    recovered = log_weights_to_ratios(zs, min_ratio=0.0)
    for a, b in zip(ratios, recovered, strict=True):
        assert abs(a - b) < 1e-5


def test_resolve_flat_tree_exact_shared_walls_and_zero_overlap() -> None:
    dem = encode_text_demand(total_chars=80, max_word_em=6.0, total_advance_em=45.0, digit_chars=5)
    frame = GuillotineGlobalFrame(
        aspect_norm=normalize_aspect(0.707),
        frame_x1=0.04,
        frame_y1=0.03,
        frame_x2=0.96,
        frame_y2=0.95,
        outer_border_w_norm=0.5,
        header_scale_norm=0.5,
        base_pad_norm=0.4,
    )
    z_top, z_bot = ratios_to_centered_log_weights([0.40, 0.60])
    z_l, z_r = ratios_to_centered_log_weights([0.48, 0.52])

    def _nd(
        kind: str, parent: int, depth: int, sib: int, zone: str, role: str, z: float
    ) -> GuillotineFlatNode:
        return GuillotineFlatNode(
            node_kind=kind,
            parent_idx=parent,
            depth=depth,
            sibling_pos=sib,
            zone_type=zone,
            leaf_role=role,
            border_style="full_box",
            demand=dem,
            log_weight_norm=normalize_log_weight(z),
            body_font_pt_norm=normalize_font_pt(8.5),
            caption_font_pt_norm=normalize_cap_font_pt(5.8),
            line_height_norm=normalize_lh(1.16),
            pad_x_norm=normalize_pad_x(3.0),
            pad_y_norm=normalize_pad_y(2.0),
            align_center=0.0,
            align_right=0.0,
        )

    nodes = (
        _nd("vstack", -1, 0, 0, "root", "none", 0.0),
        _nd("hstack", 0, 1, 0, "upper", "none", z_top),
        _nd("leaf", 1, 2, 0, "upper_left", "shipper", z_l),
        _nd("leaf", 1, 2, 1, "upper_right", "bl_number", z_r),
        _nd("leaf", 0, 1, 1, "cargo", "cargo_col_description", z_bot),
    )
    boxes = resolve_flat_tree_boxes(frame, nodes)
    inv = verify_guillotine_partition_invariants(frame, nodes)
    assert inv["max_overlap"] == 0.0
    assert inv["area_ratio"] == pytest.approx(1.0, abs=1e-6)
    # Exact floating-point shared wall between shipper (idx 2) and bl_number (idx 3)
    assert boxes[2][2] == boxes[3][0]
    # Exact shared horizontal seam between upper row (idx 1) and cargo (idx 4)
    assert boxes[1][3] == boxes[4][1]
    assert boxes[2][1] == boxes[3][1] and boxes[2][3] == boxes[3][3]

    # Serialization roundtrip
    pg = GuillotinePageRecord(
        page_index=0,
        total_pages=1,
        page_archetype="cover_p0",
        page_functions=("cover_header", "parties", "cargo_table"),
        global_frame=frame,
        nodes=nodes,
    )
    pg2 = GuillotinePageRecord.from_dict(pg.to_dict())
    assert len(pg2.nodes) == len(pg.nodes)
    assert pg2.nodes[2].leaf_role == "shipper"


def test_stage6a_planner_and_stage6c_renderer_end_to_end_coverage() -> None:
    """Verify compositional planning + CSS-Flex rendering preserve every required R35 fact."""
    from document_ocr.synthesis.direct_layout.html_realizer import load_carrier_phrase_bank
    from document_ocr.synthesis.direct_layout.r35_scenario_sampler import sample_r35_document_spec

    corpus_p = Path("artifacts/flow-v61-guillotine-data/flow_v61_val_docs.jsonl")
    if not corpus_p.exists():
        pytest.skip("Flow v6.1 corpus not built on disk")

    docs = [
        GuillotineDocumentRecord.from_dict(json.loads(line))
        for line in corpus_p.open("r", encoding="utf-8")
        if line.strip()
    ]
    planner = CompositionalGuillotinePlanner6A.fit(docs)
    pb = load_carrier_phrase_bank()

    # Check 24 diverse shipments covering alloc strips, rider-only, and zero-container
    alloc_styles_seen: set[str] = set()
    for idx in range(24):
        seed = 77000 + idx * 19
        cond, scenario, _meta = sample_r35_document_spec(seed=seed, phrase_bank=pb)
        target = scenario["target"]
        style = StyleContext(
            form_style=cond.form_style,
            carrier_tier=cond.carrier_tier,
            document_type="BILL_OF_LADING",
            negotiability=cond.negotiability,
            has_logo=True,
            has_stamp=True,
        )
        plan = planner.plan_document(target=target, style=style, seed=seed)
        for pg in plan.pages:
            inv = verify_guillotine_partition_invariants(pg.global_frame, pg.nodes)
            assert inv["max_overlap"] == 0.0
            assert inv["area_ratio"] == pytest.approx(1.0, abs=1e-5)

        html_out, meta = render_guillotine_document_html(plan=plan, target=target, seed=seed)
        assert "<!-- FLOW_V61_GUILLOTINE_RENDERER -->" in html_out
        assert meta["total_pages"] == len(plan.pages)
        assert "40'DV OT" not in html_out
        assert "20'DV OT" not in html_out
        alloc_styles_seen.add(str(meta["p0_alloc_style"]))

        # Required identifiers, parties, containers & seals must appear verbatim
        unesc_html = html.unescape(html_out)
        bl_no = target.get("billOfLadingNumber")
        if bl_no:
            assert bl_no in unesc_html
        for pkey in ("shipper", "consignee", "deliveryAgent", "forwardingAgent"):
            po = (target.get("parties") or {}).get(pkey)
            if isinstance(po, dict) and po.get("name"):
                assert po["name"] in unesc_html
        for ctr in target.get("containerInformation") or []:
            if isinstance(ctr, dict) and ctr.get("equipmentIdentifier"):
                assert ctr["equipmentIdentifier"] in unesc_html
            for sl in ctr.get("seals") or []:
                if isinstance(sl, dict) and sl.get("sealNumber"):
                    assert str(sl["sealNumber"]) in unesc_html
        if meta["p0_alloc_style"] in ("alloc_slash", "alloc_table"):
            assert "data-node='equipment_alloc_strip'" in html_out
        if not (target.get("containerInformation") or []):
            visible_text = re.sub(r"<[^>]+>", " ", unesc_html).upper()
            stripped = visible_text
            cn = str((target.get("transport") or {}).get("carrierName") or "").upper()
            if cn:
                stripped = stripped.replace(cn, "")
            for loc in (target.get("route") or {}).values():
                if isinstance(loc, dict) and loc.get("name"):
                    stripped = stripped.replace(str(loc["name"]).upper(), "")
            assert "CONTAINER" not in stripped

    assert len(alloc_styles_seen) >= 2


def test_doc_surface_profile_intra_doc_consistency_and_cross_doc_diversity() -> None:
    """Within one document, repeating fields stay uniform; across documents, full diversity holds."""
    p0_seal_prefixes: set[str] = set()
    p0_eq_40hc: set[str] = set()
    p0_kg_units: set[str] = set()
    p0_pkg_forms: set[str] = set()
    p0_country_forms: set[str] = set()

    ctr_40hc = {"sizeCategory": "FORTY_FOOT_HIGH_CUBE", "typeCategory": "GENERAL_PURPOSE"}
    ctr_20gp = {"sizeCategory": "TWENTY_FOOT_STANDARD_HEIGHT", "typeCategory": "GENERAL_PURPOSE"}
    pkg_ctn = {"packageQuantity": 1200, "packageFamily": "CARTON"}

    for seed in range(100):
        surf = DocSurfaceProfile.sample(random.Random(9000 + seed))

        # 1. Neutral seals on Page 0 must share one exact prefix across all containers
        seal_renders = [
            surf.format_seal_html({"sealNumber": f"SL00{i}", "sealingParty": None})
            for i in range(6)
        ]
        prefixes = {s.split(f"SL00{i}")[0] for i, s in enumerate(seal_renders)}
        assert len(prefixes) == 1
        p0_seal_prefixes.add(next(iter(prefixes)))

        # 2. Owned seals for same sealingParty share one exact caption within doc
        owned_renders = [
            surf.format_seal_html({"sealNumber": f"OW{i}", "sealingParty": "SHIPPER"})
            for i in range(4)
        ]
        owned_pfxs = {s.split(f"OW{i}")[0] for i, s in enumerate(owned_renders)}
        assert len(owned_pfxs) == 1

        # 3. Identical equipment category renders identically across all containers on P0
        eqs_40 = {surf.format_eq_size_type(ctr_40hc) for _ in range(5)}
        assert len(eqs_40) == 1
        eq_40_val = next(iter(eqs_40))
        eq_20_val = surf.format_eq_size_type(ctr_20gp)
        assert eq_40_val != eq_20_val
        p0_eq_40hc.add(eq_40_val)

        # 4. Units & decimals stay identical across calls AND never round away 3rd decimal digits
        w1 = surf.format_measure({"value": 25000.0, "unit": "kilogram"})
        w2 = surf.format_measure({"value": 12500.5, "unit": "kilogram"})
        assert w1.split()[-1] == w2.split()[-1]
        p0_kg_units.add(w1.split()[-1])
        v3 = surf.format_measure({"value": 7.938, "unit": "cubic_metre"})
        assert v3.startswith("7.938 ")

        # 5. Phone label stays identical within the same party role
        assert surf.tel_label_for_party("shipper") == surf.tel_label_for_party("shipper")

        # 6. Packages & countries stay consistent within doc
        pk1 = surf.format_package_surface(pkg_ctn)
        pk2 = surf.format_package_surface(pkg_ctn)
        assert pk1 == pk2
        p0_pkg_forms.add(pk1)
        cty1 = surf.format_country("UNITED ARAB EMIRATES", "JEBEL ALI")
        cty2 = surf.format_country("UNITED ARAB EMIRATES", "PORT RASHID")
        assert cty1 == cty2
        p0_country_forms.add(cty1)

    # Cross-document diversity must remain rich across 100 docs
    assert len(p0_seal_prefixes) >= 4
    assert len(p0_eq_40hc) >= 5
    assert p0_kg_units == {"KGS", "KG", "KGM"}
    assert len(p0_pkg_forms) >= 3
    assert len(p0_country_forms) >= 3


def test_renderer_6c_negotiable_consignee_and_empty_notify() -> None:
    """Negotiable B/Ls must render TO ORDER / TO ORDER OF wording; empty notify stays blank."""
    corpus_p = Path("artifacts/flow-v61-guillotine-data/flow_v61_val_docs.jsonl")
    if not corpus_p.exists():
        pytest.skip("Flow v6.1 corpus not built on disk")
    docs = [
        GuillotineDocumentRecord.from_dict(json.loads(line))
        for line in corpus_p.open("r", encoding="utf-8")
        if line.strip()
    ]
    planner = CompositionalGuillotinePlanner6A.fit(docs)
    base_target = {
        "documentType": "BILL_OF_LADING",
        "billOfLadingNumber": "NEG123456789",
        "negotiability": "negotiable",
        "parties": {
            "shipper": {"name": "ALPHA EXPORTS LTD", "addressLine": "1 HARBOUR RD, SINGAPORE"},
            "consignee": {"name": "GULF TRADE BANK PJSC", "addressLine": "SHEIKH ZAYED RD, DUBAI"},
        },
        "transport": {"carrierName": "TEST LINE", "vesselName": "MV TEST", "voyageNumber": "101E"},
        "route": {"portOfLoading": {"name": "SINGAPORE"}, "portOfDischarge": {"name": "JEBEL ALI"}},
        "goodsItemDetails": [
            {
                "description": "INDUSTRIAL PUMPS",
                "numberAndTypeOfPackages": [{"packageQuantity": 10, "packageFamily": "PALLET"}],
                "grossWeight": {"value": 5000.0, "unit": "kilogram"},
            }
        ],
    }
    style = StyleContext(form_style="ruled_grid", carrier_tier="major_liner", document_type="BILL_OF_LADING", negotiability="negotiable")

    # 1. Negotiable with named consignee -> MUST include TO ORDER OF / TO THE ORDER OF, AND empty notify must NOT print SAME AS CONSIGNEE
    plan = planner.plan_document(target=base_target, style=style, seed=701)
    html_named, _ = render_guillotine_document_html(plan=plan, target=base_target, seed=701)
    plain_named = re.sub(r"<[^>]+>", " ", html.unescape(html_named)).upper()
    assert ("TO ORDER OF" in plain_named) or ("TO THE ORDER OF" in plain_named)
    assert "GULF TRADE BANK PJSC" in plain_named
    assert "SAME AS CONSIGNEE" not in plain_named

    # 2. Negotiable with no named consignee -> MUST print bare TO ORDER
    bare_target = {**base_target, "parties": {"shipper": base_target["parties"]["shipper"]}}
    html_bare, _ = render_guillotine_document_html(plan=plan, target=bare_target, seed=702)
    plain_bare = re.sub(r"<[^>]+>", " ", html.unescape(html_bare)).upper()
    assert "TO ORDER" in plain_bare
    assert "SAME AS CONSIGNEE" not in plain_bare

    # 3. Straight non_negotiable -> MUST NOT prepend TO ORDER OF before named consignee
    straight_target = {**base_target, "negotiability": "non_negotiable"}
    html_str, _ = render_guillotine_document_html(plan=plan, target=straight_target, seed=703)
    plain_str = re.sub(r"<[^>]+>", " ", html.unescape(html_str)).upper()
    assert "TO ORDER OF GULF TRADE" not in plain_str
    assert "TO THE ORDER OF GULF TRADE" not in plain_str


def test_clerk_canvas_renderer_all_archetypes_and_invariants() -> None:
    """Automated varied Clerk-Canvas renderer exercises all archetypes cleanly with R35 fidelity."""
    from document_ocr.synthesis.direct_layout.html_realizer import load_carrier_phrase_bank
    from document_ocr.synthesis.direct_layout.r35_scenario_sampler import sample_r35_document_spec
    from document_ocr.synthesis.flow_v6.clerk_canvas_renderer import (
        render_clerk_canvas_document_html,
    )

    corpus_p = Path("artifacts/flow-v61-guillotine-data/flow_v61_val_docs.jsonl")
    if not corpus_p.exists():
        pytest.skip("Flow v6.1 corpus not built on disk")
    docs = [
        GuillotineDocumentRecord.from_dict(json.loads(line))
        for line in corpus_p.open("r", encoding="utf-8")
        if line.strip()
    ]
    planner = CompositionalGuillotinePlanner6A.fit(docs)
    pb = load_carrier_phrase_bank()
    archetypes_seen: set[str] = set()
    pid_modes_seen: set[str] = set()

    for idx in range(36):
        sd = 88000 + idx * 13
        cond, scen, _ = sample_r35_document_spec(seed=sd, phrase_bank=pb)
        tgt = scen["target"]
        style = StyleContext(
            form_style=cond.form_style,
            carrier_tier=cond.carrier_tier,
            document_type="BILL_OF_LADING",
            negotiability=cond.negotiability,
            has_logo=True,
            has_stamp=True,
        )
        plan = planner.plan_document(target=tgt, style=style, seed=sd)
        html_out, meta = render_clerk_canvas_document_html(plan=plan, target=tgt, seed=sd)
        html_blank, _ = render_clerk_canvas_document_html(plan=plan, target=tgt, seed=sd, blank_only=True)
        assert "<!-- FLOW_V61_CLERK_CANVAS_RENDERER -->" in html_out
        assert ".g-slot { flex:0 0 auto; min-width:0; min-height:0; overflow:hidden; }" in html_out
        assert re.findall(r"class='g-slot' style='[^']+'", html_blank) == re.findall(
            r"class='g-slot' style='[^']+'", html_out
        )
        assert meta["total_pages"] == len(plan.pages)
        archetypes_seen.add(str(meta["clerk_archetype"]))
        pid_modes_seen.add(str(meta["pid_placement"]))

        plain = re.sub(r"<[^>]+>", " ", html.unescape(html_out))
        if tgt.get("billOfLadingNumber"):
            assert str(tgt["billOfLadingNumber"]) in plain
        for ctr in tgt.get("containerInformation") or []:
            if isinstance(ctr, dict) and ctr.get("equipmentIdentifier"):
                assert str(ctr["equipmentIdentifier"]) in plain
            for sl in ctr.get("seals") or []:
                if isinstance(sl, dict) and sl.get("sealNumber"):
                    assert str(sl["sealNumber"]) in plain
        for pkey in ("shipper", "consignee", "deliveryAgent", "forwardingAgent", "consolidator"):
            po = (tgt.get("parties") or {}).get(pkey)
            if isinstance(po, dict) and po.get("name"):
                assert str(po["name"]) in plain
        if tgt.get("negotiability") == "negotiable":
            assert "TO ORDER" in plain.upper() or "TO THE ORDER" in plain.upper()
        if not (tgt.get("containerInformation") or []):
            assert meta["clerk_archetype"] == "breakbulk_open"
            stripped = plain.upper()
            cn = str((tgt.get("transport") or {}).get("carrierName") or "").upper()
            if cn:
                stripped = stripped.replace(cn, "")
            for loc in (tgt.get("route") or {}).values():
                if isinstance(loc, dict) and loc.get("name"):
                    stripped = stripped.replace(str(loc["name"]).upper(), "")
            assert "CONTAINER" not in stripped

    assert len(archetypes_seen) >= 6, f"Expected >=6 clerk archetypes, got {archetypes_seen}"
    assert len(pid_modes_seen) >= 3, f"Expected >=3 party-ID placement modes, got {pid_modes_seen}"



