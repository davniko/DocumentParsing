"""Fictitious first sheet and later identity checks. No corpus, ledger or API."""

from copy import deepcopy
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from scripts.r38_refine import maritime as gate
from scripts.r38_supervision.store import PARENT, encode, sha

_KEY = ("face", 0)
_NEXT = ("face", 1)


def _fixture(monkeypatch, tmp_path, lane="development"):
    # Eight independently bounded physical cells. Use different crop bytes
    # so transposed IDs or one swapped crop are independently detectable.
    field = [
        ("document_title", "Multimodal Transport Bill of Lading", None),
        ("port_loading", "Port of loading", "Westport"),
        ("port_discharge", "Port of discharge", "Eastport"),
        ("vessel_voyage", "Ocean vessel", "MV Example"),
        ("shipper", "Shipper", "Test sender"),
        ("consignee", "Consignee", "Test receiver"),
        ("cargo_canvas", "Cargo", "Test cargo"),
        ("bl_number", "Bill reference", "Test bill"),
    ]
    grey = np.arange(160 * 200, dtype=np.uint8).reshape((160, 200))
    path = tmp_path / "raster.png"
    assert cv2.imwrite(str(path), grey)
    raster = sha(path.read_bytes())
    lines, sections, regions, spans, owners, reads, pieces, crops = ([] for _ in range(8))
    boxes = {}
    for j, (name, title, value) in enumerate(field):
        rid = f"R{j}"
        boxes[rid] = [0, j / 8, 1, (j + 1) / 8]
        if j < 4:
            crops.append(
                dict(
                    region_id=rid,
                    proposed_role=name,
                    crop_hw=[20, 200],
                    gray_sha256=sha(grey[j * 20 : j * 20 + 20].tobytes()),
                )
            )
        region = dict(
            id=rid,
            semantic_role=name,
            static_line_ids=[],
            clerk_line_ids=[],
            unresolved_line_ids=[],
            mixed_line_ids=[],
            ownership_confidence_mask={},
            box_norm_canonical=boxes[rid],
        )
        regions.append(region)
        sections.append(
            dict(
                region_id=rid,
                canonical_mask="proposed",
                fields={"semantic_role": "matched_proposal"},
            )
        )
        reads.append(dict(id=rid, semantic_role=name, instance="primary", peer=None))
        for kind, text in (("fixed", title), ("entry", value)):
            if not text:
                continue
            idx = len(lines)
            field_key = "clerk_line_ids" if kind == "entry" else "static_line_ids"
            region[field_key].append(idx)
            region["ownership_confidence_mask"][str(idx)] = "proposed"
            y = j * 20 + (11 if kind == "entry" else 1)
            box = [3, y, 193, y + 8]
            lines.append(
                dict(
                    box_raw=box,
                    box_deskewed=box,
                    native_idx=idx,
                    text=text,
                    conf=1.0,
                    detection_index=idx,
                    polygon_raw=[],
                )
            )
            part = dict(start=0, end=len(text), kind=kind, region_id=rid)
            pieces.append(dict(native_idx=idx, spans=[part]))
            spans.append(
                dict(
                    native_idx=idx,
                    start=0,
                    end=len(text),
                    first=dict(part, mask="proposed"),
                    second=part,
                    placement_status="matched_proposal",
                    ownership_status="matched_proposal",
                    reasons=[],
                )
            )
            owners.append(dict(native_idx=idx, layout_supported=True, **part))
    key = dict(sha256=_KEY[0], page_index=0)
    src = dict(
        pdf_id="test",
        page_index=0,
        n_pages=1,
        source_sha256="face",
        source_page_index=0,
        split="train",
        use="bill",
        role="F",
        raster_only=False,
        raster_sha256=raster,
        width_raw=200,
        height_raw=160,
        deskew_wh=[200, 160],
        training_approved=False,
    )
    page = dict(
        src,
        ocr_lines=lines,
        page_sha256="native",
        ocr_pipeline="test",
        clockwise_degrees=0,
        effective_dpi=200,
        raster_renderer="test",
        raster_pdf_rotation=0,
    )
    native = gate.controls._raw_hash(page)
    ref = dict(key, logical_index=0, pdf_id="test", record_sha256=native, raster_sha256=raster)
    split = dict(split="train", isolation_group_id="iso", split_group_id="shipment")
    group = dict(
        key,
        **split,
        role="F",
        owner=list(_KEY),
        use="bill",
        training_approved=False,
        development_eligible=lane == "development",
        disposition="development" if lane == "development" else "boundary_review",
    )
    member = dict(
        group,
        logical_index=0,
        pdf_id="test",
        raster_sha256=raster,
        raster_only=False,
        annotation_lane=lane,
        annotation_holds=[],
        shipment_boundaries=[],
        limited_review_eligible=False,
        annotation_eligible=True,
        transfer_approved=False,
    )
    p = dict(
        src,
        native_ref=ref,
        split_binding=group,
        stratum="extension" if lane == "development" else lane,
        regions=regions,
        review_reasons=[],
        stage_status="needs_review",
        page_role="cover_bl",
        optical_skew_deg=0,
        deskew_applied=False,
        deskew_fill_bgr=None,
        deskew_M_fwd=[[1, 0, 0], [0, 1, 0]],
        deskew_M_inv=[[1, 0, 0], [0, 1, 0]],
        masks={"controls": {"transport": "proposed", "page_role": "proposed"}},
        reader_evidence={
            t: dict(line_ids=[0], observation="visible") for t in ("transport", "page_role")
        },
        attempts=[dict(call_id=2, response_sha256="main")],
        reader_errors=[],
        transport="other",
        diagnostics={"conflicting_native_ids": []},
    )
    digest = p["proposal_sha256"] = sha(encode(p))
    region = dict(key, proposal_sha256=digest)
    review = dict(
        call_id=4,
        status="answered",
        errors=[],
        training_approved=False,
        response_sha256="second",
        binding=dict(region, raster=raster, selection=PARENT, task="cell_review"),
        decisions=dict(page_role="cover_bl", regions=reads, ownership=pieces),
    )
    refs = dict(
        region,
        **split,
        native_record_sha256=native,
        arm=lane,
        call_id=4,
        review_sha256=sha(encode(review)),
    )
    m = dict(
        region,
        training_approved=False,
        targeted=None,
        comparison_derivation=None,
        typography={"lines": []},
        variation={"evidence": []},
        allocation={"after": {"polygon_center_outside": [], "substantial_overlap_pairs": []}},
        semantic=dict(
            page_role={"status": "matched_proposal"}, regions=sections, refs=refs, spans=spans
        ),
    )
    limits = ["non_ocean_review"]
    if lane == "known_form":
        limits.append("disposition:boundary_review")
    face = dict(
        page_index=0,
        source_sha256="face",
        source_page_index=0,
        role="F",
        local_role="cover_bl",
        stage_status="needs_review",
        page_role="cover_bl",
        pair_role=None,
        pair_call_id=None,
        artwork="primary",
        role_support="cited_face",
        identity_support="cover",
        reasons=[],
        bill_field_citations=[1],
        incomplete_bill_field=False,
        same_shipment=None,
        local_line_ids=[0],
        relationship=None,
        proposal_sha256=digest,
    )
    packet = dict(
        pdf_id="test",
        split="train",
        use="bill",
        restrictions=limits,
        training_approved=False,
        identity_certified=False,
        pages=[face],
        disposition=group["disposition"],
        scope=group["disposition"],
    )
    bill = dict(
        reasons=[],
        historical_path_supported=True,
        visibility=True,
        packet_role="cited_face",
        packet_identity="cover",
    )
    link = dict(
        region,
        limits=limits,
        loss_mask=False,
        training_approved=False,
        reuse_approved=False,
        owner=list(_KEY),
        role="F",
        bill=bill,
    )
    o = dict(
        region,
        training_approved=False,
        annotation_lane=lane,
        packet=link,
        scope=gate.page_scope.analyze(p, packet, link),
        screen=dict(blocks=["scope_or_transport"], boxes=boxes),
        local={"owners": {"spans": owners}},
    )
    row = dict(
        region,
        **split,
        role="F",
        logical_index=0,
        route="review",
        blocks=list(gate._BLOCKS),
        training_approved=False,
        target=None,
        review_call_id=4,
        transfer_approved=False,
        native_record_sha256=native,
        annotation_holds=[],
        raster_sha256=raster,
        use="bill",
        annotation_lane=lane,
        source_decision="bill_measured",
        measurement={"sha256": sha(encode(m))},
        observation={"sha256": sha(encode(o))},
    )
    receipt = dict(
        region,
        selection=PARENT,
        raster_sha256=raster,
        native_record_sha256=native,
        first_call_id=2,
        first_response_sha256="main",
        source="ai_visual_crops",
        visible=dict(
            bill_or_waybill_heading=True,
            named_vessel=True,
            entered_loading=True,
            entered_discharge=True,
        ),
        crops=crops,
        training_approved=False,
        identity_certified=False,
        reuse_approved=False,
    )
    monkeypatch.setattr(gate, "ROOT", tmp_path)
    monkeypatch.setattr(gate, "VISUAL", sha(encode(receipt)))
    (tmp_path / "maritime_review.jsonl").write_bytes(encode(receipt))
    db = SimpleNamespace(
        pages={_KEY: ref}, selected={_KEY: dict(key, raster_sha256=raster, raster_path=path)}
    )
    corpus = SimpleNamespace(db=db, page=lambda _: page, pilot={}, groups={_KEY: group})
    members = {_KEY: member}
    plan = SimpleNamespace(corpus=corpus, authority=members, guard=lambda k: members[k])
    source = SimpleNamespace(
        members=members, plan=plan, proposals={_KEY: p}, checks={_KEY: review}, focus={}, pairs={}
    )
    inputs = SimpleNamespace(s=source, packets={"test": packet})
    return (p, m, o, row, page, packet, review), inputs


@pytest.mark.parametrize("lane", ["development", "known_form"])
def test_local_evidence_only(monkeypatch, tmp_path, lane):
    args, inputs = _fixture(monkeypatch, tmp_path, lane)
    before = encode(args)
    proof = gate.analyze(*args, inputs=inputs)
    assert proof["remove_blocks"] == ["page_scope_unresolved", "scope_or_transport"]
    assert proof["resolved_role"] is None and not any(proof[k] for k in gate._DENY)
    assert proof["annotation_lane"] == lane
    assert proof["evidence"]["witness_regions"] == ["R0", "R1", "R2", "R3"]
    assert gate.survives(proof, {"R9"}) and not gate.survives(proof, {"R2"})
    assert b"Eastport" not in encode(proof)
    gate.validate(*args, proof, inputs=inputs)
    assert encode(args) == before
    proof["evidence"]["review_call_id"] = 20
    with pytest.raises(ValueError):
        gate.validate(*args, proof, inputs=inputs)
    proof["conditioning_allowed"] = True
    with pytest.raises(ValueError):
        gate.survives(proof, set())
    assert gate in gate.modules()


@pytest.mark.parametrize(
    ("position", "change"),
    [
        (3, {"annotation_lane": "sparse_review"}),
        (3, {"annotation_holds": ["protected"]}),
        (3, {"route": "measurements"}),
        (3, {"target": {}}),
        (3, {"transfer_approved": True}),
        (3, {"role": "R"}),
        (3, {"source_decision": "visible_print_only"}),
        (3, {"blocks": [*gate._BLOCKS, "page_role_evidence"]}),
        (0, {"reader_errors": ["reader_failed"]}),
        (0, {"stratum": "exposed"}),
        (0, {"transport": "road"}),
        (0, {"transport": "air"}),
        (0, {"transport": "ocean"}),
        (0, {"review_reasons": ["non_ocean_ocr_cue"]}),
        (1, {"comparison_derivation": {"reason": "unverified"}}),
        (6, {"decisions": None}),
        (6, {"errors": ["failed"]}),
        (6, {"status": "incomplete"}),
    ],
)
def test_parent_holds_and_scope_remain(monkeypatch, tmp_path, position, change):
    args, inputs = _fixture(monkeypatch, tmp_path)
    args[position].update(change)
    assert gate.analyze(*args, inputs=inputs) is None
    assert gate.analyze(*args[:-1], None, inputs=inputs) is None


@pytest.mark.parametrize(
    "problem",
    [
        "raster",
        "receipt",
        "native",
        "review",
        "proposal",
        "measurement",
        "member",
        "ledger",
        "owner",
    ],
)
def test_detachment_fails(monkeypatch, tmp_path, problem):
    args, inputs = _fixture(monkeypatch, tmp_path)
    p, m, o, row, page, _, review = args
    if problem == "raster":
        (tmp_path / "raster.png").write_bytes(b"changed")
    elif problem == "receipt":
        (tmp_path / "maritime_review.jsonl").write_bytes(b"changed")
    elif problem == "native":
        page["ocr_lines"][1]["text"] = "wrong"
    elif problem == "review":
        review["response_sha256"] = "wrong"
    elif problem == "proposal":
        p["regions"][1]["semantic_role"] = "other_route_box"
    elif problem == "measurement":
        m["typography"]["lines"].append(dict(native_idx=1, pdf_status="text_disagrees"))
    elif problem == "member":
        inputs.s.members[_KEY]["shipment_boundaries"] = ["held"]
    elif problem == "ledger":
        row["review_call_id"] = 10
    else:
        o["packet"]["owner"] = ["other", 1]
    with pytest.raises(ValueError):
        gate.analyze(*args, inputs=inputs)


@pytest.mark.parametrize(
    "problem",
    [
        "caption",
        "missing_entry",
        "moved",
        "mixed",
        "repeat",
        "pdf",
        "overlap",
        "wrong_owner",
        "disagree",
        "conflict",
        "relabel",
        "title",
        "line",
    ],
)
def test_route_witnesses_are_indispensable(monkeypatch, tmp_path, problem):
    args, _ = _fixture(monkeypatch, tmp_path)
    p, m, o, _, page, _, review = args
    decisions = review["decisions"]
    if problem == "caption":
        page["ocr_lines"][1]["text"] = "Place of delivery"
    elif problem == "missing_entry":
        page["ocr_lines"][2]["text"] = "123"
    elif problem == "moved":
        page["ocr_lines"][2]["box_deskewed"] = [300, 500, 700, 1100]
    elif problem == "mixed":
        p["regions"][3]["mixed_line_ids"] = [6]
        p["regions"][3]["clerk_line_ids"] = []
    elif problem == "repeat":
        decisions["regions"][3]["instance"] = "repeat"
    elif problem == "pdf":
        m["typography"]["lines"].append(dict(native_idx=2, pdf_status="text_disagrees"))
    elif problem == "overlap":
        m["allocation"]["after"]["substantial_overlap_pairs"] = [["R0", "R1"]]
    elif problem == "wrong_owner":
        o["local"]["owners"]["spans"][2]["region_id"] = "R3"
    elif problem == "disagree":
        decisions["ownership"][2]["spans"] = []
    elif problem == "conflict":
        page["ocr_lines"][2]["text"] = page["ocr_lines"][4]["text"]
    elif problem == "relabel":
        decisions["regions"][4]["semantic_role"] = "notify"
    elif problem == "title":
        page["ocr_lines"][0]["text"] = "Instructions for shipment"
    else:
        m["semantic"]["spans"][2]["start"] = 1
    assert gate._anchors(p, m, o, page, decisions) is None


def test_later_competing_claims_veto_only(monkeypatch, tmp_path):
    args, inputs = _fixture(monkeypatch, tmp_path)
    p, _, o, _, _, packet, review = args
    s = inputs.s
    for reason in ("competing_owner_or_path", "different_bill_citation", "packet_conflict"):
        o["packet"]["bill"]["reasons"] = [reason]
        assert not gate._packet(s, p, o, packet)
    o["packet"]["bill"]["reasons"] = []
    for reason in (
        "competing_bill_values",
        "partial_reads",
        "reader_failed",
        "exposed",
        "repeated_raster",
    ):
        assert not gate._packet(
            s, p, o, dict(packet, restrictions=[*packet["restrictions"], reason])
        )
    alias = dict(role="L", stage_status="sequence_only", artwork="repeat")
    assert gate._later(s, _KEY, alias)
    assert not gate._later(s, _KEY, dict(alias, artwork="reserved"))
    assert not gate._later(s, _KEY, dict(alias, role="R"))
    s.members[_NEXT] = dict(s.members[_KEY], role="R", page_index=1, logical_index=1)
    q = s.proposals[_NEXT] = dict(
        p,
        role="R",
        source_page_index=1,
        page_index=1,
        transport="ocean",
        native_ref=dict(p["native_ref"], page_index=1, logical_index=1),
        page_role="hybrid_rider",
        sequence_check={"call_id": 7},
    )
    s.pairs[_NEXT] = dict(
        status="answered",
        errors=[],
        call_id=7,
        binding=dict(sha256=_NEXT[0], page_index=1, first_page=list(_KEY)),
        parsed=dict(
            page_role="continuation_rider", same_shipment=True, relationship="continuation"
        ),
    )
    sheet = dict(
        artwork="primary",
        source_sha256=_NEXT[0],
        source_page_index=1,
        page_index=1,
        role="R",
        local_role="hybrid_rider",
        pair_role="continuation_rider",
        proposal_sha256=p["proposal_sha256"],
        identity_support="bill_field_match",
        same_shipment=True,
        relationship="continuation",
        pair_call_id=7,
        reasons=[],
    )
    assert gate._later(s, _KEY, sheet)
    for reason in (
        dict(identity_support="conflict"),
        dict(same_shipment=False),
        dict(relationship="repeat"),
        dict(identity_support="claim_only"),
        dict(reasons=["no_distinct_body_entry"]),
    ):
        assert not gate._later(s, _KEY, dict(sheet, **reason))
    for mode in ("air", "road", "other"):
        q["transport"] = mode
        assert not gate._later(s, _KEY, sheet)
    q["transport"] = "ocean"
    s.checks[_NEXT] = deepcopy(review)
    s.checks[_NEXT]["binding"]["page_index"] = 1
    assert not gate._later(s, _KEY, sheet)
    s.checks.clear()
    s.members[_NEXT]["split_group_id"] = "changed"
    with pytest.raises(ValueError):
        gate._later(s, _KEY, sheet)


def test_receipt_must_be_present_bound_and_affirmative(monkeypatch, tmp_path):
    import json

    args, inputs = _fixture(monkeypatch, tmp_path)
    path = tmp_path / "maritime_review.jsonl"
    record = json.loads(path.read_bytes())

    def bind(rows):
        raw = b"".join(encode(r) for r in rows)
        path.write_bytes(raw)
        monkeypatch.setattr(gate, "VISUAL", sha(raw))
        return gate.analyze(*args, inputs=inputs)

    assert bind([]) is None
    assert bind([dict(record, proposal_sha256="superseded")]) is None
    assert bind([dict(record, visible=dict(record["visible"], entered_loading=False))]) is None
    with pytest.raises(ValueError):
        bind([dict(record, first_response_sha256="changed")])
    with pytest.raises(ValueError):
        bind([record, record])
    record["crops"][1]["gray_sha256"] = "changed"
    with pytest.raises(ValueError):
        bind([record])


def test_later_terms_legal_reverse_cannot_carry_conflicting_content(monkeypatch, tmp_path):
    args, inputs = _fixture(monkeypatch, tmp_path)
    p = args[0]
    s = inputs.s
    s.members[_NEXT] = dict(s.members[_KEY], role="L", page_index=1, logical_index=1)
    s.proposals[_NEXT] = dict(
        p,
        role="L",
        source_page_index=1,
        page_index=1,
        transport=None,
        native_ref=dict(p["native_ref"], page_index=1, logical_index=1),
        page_role="legal_terms",
        sequence_check={"call_id": 7},
    )
    s.pairs[_NEXT] = dict(
        status="answered",
        errors=[],
        call_id=7,
        binding=dict(sha256=_NEXT[0], page_index=1, first_page=list(_KEY)),
        parsed=dict(page_role="legal_terms", same_shipment=None, relationship="other"),
    )
    sheet = dict(
        artwork="primary",
        source_sha256=_NEXT[0],
        source_page_index=1,
        page_index=1,
        role="L",
        local_role="legal_terms",
        pair_role="legal_terms",
        proposal_sha256=p["proposal_sha256"],
        identity_support="unresolved",
        same_shipment=None,
        relationship="other",
        pair_call_id=7,
        reasons=[],
    )
    assert gate._later(s, _KEY, sheet)
    assert not gate._later(s, _KEY, dict(sheet, reasons=["entered_cargo_on_terms"]))
    s.pairs[_NEXT]["errors"].append("failed")
    assert not gate._later(s, _KEY, sheet)
