"""Positive-only controls on sealed synthetic observations."""

from copy import deepcopy

import pytest
from test_r38_attribute_identity import _fixture
from test_r38_local_controls import _freight
from test_r38_rule_audit import _sign

from scripts.r38_refine import allocation_controls as ac
from scripts.r38_refine import local_controls, masks, screen
from scripts.r38_supervision.store import encode, sha


def _case(*, local=False):
    p, m, o, page, packet, data, review = _freight(cited=(0, 1, 2))
    b = p["split_binding"]
    groups = dict(split_group_id="shipment", isolation_group_id="form")
    b.update(groups)
    _sign(p)
    anchor = dict(
        sha256=b["sha256"], page_index=b["page_index"], proposal_sha256=p["proposal_sha256"]
    )
    o.update(
        physical_replay=None,
        recovery=None,
        alternate=None,
        packet=anchor,
        font=anchor,
        pdf_id=p["pdf_id"],
        logical_index=p["page_index"],
    )
    gate = o["screen"]
    gate.update(
        anchor,
        role=p["role"],
        annotation_lane=o["annotation_lane"],
        training_approved=False,
        **groups,
    )
    for r in (
        m,
        m["rules"],
        m["ink"],
        m["allocation"],
        m["semantic"]["refs"],
        o,
        o["local"]["rules"],
        o["local"]["opens"],
        o["local"]["columns"],
        o["local"]["controls"],
        packet["pages"][0],
    ):
        r["proposal_sha256"] = p["proposal_sha256"]
    m["allocation"]["ink_sha256"] = sha(encode(m["ink"]))
    m["semantic"]["refs"].update(groups, arm=o["annotation_lane"], split=b["split"])
    boxes, defects = screen.geometry(p, m["allocation"])
    gate.update(
        boxes=boxes, blocks=sorted(defects | set(gate["cardinality"]["blockers"])), warnings=[]
    )
    o["scope"].update(
        annotation_lane=o["annotation_lane"],
        training_approved=False,
        reuse_approved=False,
        warnings=[],
    )
    o["local"]["more"] = dict(review_reasons=[], regions=[dict(edges={})])
    o["local"]["rules"]["review_reasons"] = []
    row = dict(
        anchor,
        **groups,
        use="bill",
        annotation_lane=o["annotation_lane"],
        role=p["role"],
        split=p["split"],
        source_decision="bill_measured",
        logical_index=p["page_index"],
        pdf_id=p["pdf_id"],
        raster_sha256=p["raster_sha256"],
        native_record_sha256=p["native_ref"]["record_sha256"],
        alternate_sha256=None,
        annotation_holds=[],
        attribute_call_id=None,
        route="review" if local else "measurements",
        blocks=["isolated"] if local else [],
        target=None if local else {"file": "base"},
        training_approved=False,
        clerk_approved=False,
        transfer_approved=False,
        packet_inheritance_approved=False,
        caption_reuse_approved=False,
        unmasked_training_approved=False,
        unseen_evaluation_approved=False,
    )
    proof = None
    if local:
        controls = local_controls.analyze(
            p, m, o, page, packet, data, None, excluded=(), tracks=(), alternate=None
        )
        local_controls.apply(data, controls)
        proof = dict(
            target_sha256=sha(encode(data)),
            controls=controls,
            erased=[],
            erased_tracks=[],
            alternate_sha256=None,
            masked_role=False,
        )
    return p, m, o, row, data, proof, review, page


def test_replay_does_not_change_any_mask_or_issue_any_approvals():
    args = _case()
    before = deepcopy(args)
    result = ac.analyze(*args)
    assert args == before
    assert ac in ac.modules()
    assert result == dict(
        has_freight_table=dict(
            value=True,
            reason="verified_printed_charge_columns",
            evidence=dict(
                region="R01", header_lines=[0, 1, 2], slots=[0, 1], ignored_auxiliary_ids=[]
            ),
        )
    )
    assert ac.analyze(*_case(local=True)) == {}


def test_scope_and_integrity():
    args = _case()
    for change in (
        dict(annotation_lane="sparse_review"),
        dict(annotation_holds=["protected"]),
        dict(transfer_approved=True),
        dict(isolation_group_id="other"),
        dict(role="L"),
        dict(split="validation"),
        dict(training_approved=True),
        dict(route="review"),
        dict(blocks=["physical_conflict"]),
        dict(attribute_call_id=88),
    ):
        altered = deepcopy(args)
        altered[3].update(change)
        with pytest.raises(ValueError):
            ac.analyze(*altered)
    args[-1]["ocr_lines"][0]["text"] = "Changed"
    with pytest.raises(ValueError, match="Detached native"):
        ac.analyze(*args)
    args = _case(local=True)
    args[5]["target_sha256"] = "bad"
    with pytest.raises(ValueError, match="altered local"):
        ac.analyze(*args)


def test_quarantine_and_review_holds():
    for field in ("masked_role", "alternate_sha256", "function"):
        args = _case(local=True)
        args[5][field] = True
        assert ac.analyze(*args) == {}
    args = _case()
    p, _, _, row, *_ = args
    row["attribute_call_id"] = 81
    review = dict(
        call_id=81,
        binding=dict(p["native_ref"], proposal_sha256=p["proposal_sha256"]),
        training_approved=False,
        errors=["failed"],
        decisions=None,
    )
    assert ac.analyze(*args[:6], review, args[-1]) == {}
    row["alternate_sha256"] = "moved"
    row["attribute_call_id"] = None
    assert ac.analyze(*args) == {}


def _grid(monkeypatch, n=3):
    p = dict(regions=[])
    rows = {}
    m = dict(rules=dict(regions=[]))
    physical = dict(regions=[])
    extra = dict(regions=[])
    for iy in range(n):
        for ix in range(n):
            rid = f"R{len(rows) + 1:02d}"
            box = [100 + 200 * k for k in (ix, iy, ix + 1, iy + 1)]
            values = {k: x / 1000 for k, x in zip(masks.XY, box, strict=True)}
            rows[rid] = dict(values=values)
            p["regions"].append(
                dict(
                    id=rid,
                    edge_details={
                        side: dict(status="observed", canonical_px=x)
                        for side, x in zip(masks.SIDES, box, strict=True)
                    },
                )
            )
            edges = {
                side: dict(
                    coordinate_norm=x / 1000,
                    center_px=x,
                    weight=None,
                    weight_mask=False,
                    coordinate_mask=True,
                    status="paired_raster",
                    proof={},
                )
                for side, x in zip(masks.SIDES, box, strict=True)
            }
            physical["regions"].append(dict(id=rid, edges=edges))
            extra["regions"].append(
                dict(id=rid, edges={s: dict(coordinate_mask=False) for s in masks.SIDES})
            )
            m["rules"]["regions"].append(
                dict(
                    edges={
                        side: dict(span_px=box[1 - j % 2 :: 2])
                        for j, side in enumerate(masks.SIDES)
                    }
                )
            )
    o = dict(local=dict(rules=physical, more=extra))
    monkeypatch.setattr(ac.verified_rules, "analyze", lambda *_: physical)
    return p, m, o, None, rows


def test_a_grid_is_not_one_cross_or_many_isolated_frames(monkeypatch):
    assert not ac._grid(*_grid(monkeypatch, n=2), set(), None)
    args = _grid(monkeypatch)
    assert ac._grid(*args, set(), dict(form_cells=["R01"])) == dict(
        cells=list(args[4]), denominator=9, shared_x_px=[300, 500], shared_y_px=[300, 500]
    )
    assert not ac._grid(*args, set(), dict(form_cells=[]))
    assert not ac._grid(*args, set(list(args[4])[:5]), None)
    # Same vertical x and different y ranges cannot establish opposed edges.
    for i, r in enumerate(args[1]["rules"]["regions"]):
        span = [100 * i, 100 * (i + 1)]
        for side in ("left", "right"):
            r["edges"][side]["span_px"] = span
    assert not ac._grid(*args, set(), None)


def test_masked_and_supplemental_cuts(monkeypatch):
    args = _grid(monkeypatch)
    p, _, o, _, rows = args
    for i in [0, 3, 6]:
        r = o["local"]["rules"]["regions"][i]
        old = r["edges"]["right"]
        o["local"]["more"]["regions"][i]["edges"]["right"] = dict(old, status="cross_section")
        r["edges"]["right"] = dict(status="unknown")
    assert ac._grid(*args, set(), None)
    for i in [0, 3, 6]:
        rows[p["regions"][i]["id"]]["values"]["x2"] = None
    assert not ac._grid(*args, set(), None)
    rows["R01"]["values"]["x2"] = 0.4
    with pytest.raises(ValueError, match="Misplaced physical edge"):
        ac._grid(*args, set(), None)


def test_one_column_or_a_disputed_anchor_cannot_prove_presence():
    p, m, o, page, _, data, _ = _freight(cited=(0, 1, 2))
    rows = {"R01": data["regions"][0]}

    def read(unsafe=(), clean=(0, 1, 2)):
        return ac._freight(p, m, o, page, rows, set(unsafe), {0, 1, 2}, set(clean), data, None)

    assert read()
    assert not read(["R01"])
    assert not read(clean=[0, 1])
    p["reader_evidence"]["has_freight_table"]["line_ids"] = [1]
    assert not read()
    p["reader_evidence"]["has_freight_table"]["line_ids"] = [0, 1, 2]
    p["freight_columns"].pop()
    p["regions"][0]["table_column_headers"].pop()
    o["local"]["columns"]["tables"]["freight"]["slots"][1]["used"] = None
    assert not read()


def _route(title="Non-Negotiable Waybill"):
    p, m, o, _, page = _fixture(title=title)
    p["negotiability"] = "non_negotiable"
    p["masks"]["controls"]["negotiability"] = "proposed"
    p["reader_evidence"].update(
        doc_type=dict(line_ids=[1], observation="Document title"),
        negotiability=dict(line_ids=[1], observation="Non-negotiable"),
        transport=dict(line_ids=[3, 5, 7], observation="Ocean carriage"),
    )
    rows = {"R02": dict(values=dict(semantic_role="document_title", region_kind="brand_header"))}
    for i, name in enumerate(("port_loading", "port_discharge", "vessel_only")):
        j = i * 2 + 3
        rid = f"R{3 + i:02d}"
        p["regions"].append(
            dict(
                id=rid,
                semantic_role=name,
                static_line_ids=[j],
                clerk_line_ids=[j + 1],
                unresolved_line_ids=[],
                mixed_line_ids=[],
            )
        )
        rows[rid] = dict(values=dict(semantic_role=name, region_kind="route_box"))
        for idx, kind in ((j, "fixed"), (j + 1, "entry")):
            page["ocr_lines"].append(dict(native_idx=idx, text=name if kind == "fixed" else "Test"))
            owner = dict(kind=kind, region_id=rid)
            m["semantic"]["spans"].append(dict(native_idx=idx, first=owner, second=owner.copy()))
    return p, m, o, page, rows, set(), set(range(9))


def test_exact_pdf_title_sea_mode_and_independent_entries_required():
    args = _route()
    assert ac._waybill(*args)["title_line"] == 1
    assert ac._waybill(*_route("Waybill")) is None
    for i in [3, 4, 5, 6, 7, 8]:
        altered = deepcopy(args)
        altered[6].remove(i)
        assert not ac._waybill(*altered)
    altered = deepcopy(args)
    altered[5].add("R03")
    assert not ac._waybill(*altered)
    altered = deepcopy(args)
    altered[1]["semantic"]["spans"][-1]["second"]["kind"] = "fixed"
    assert not ac._waybill(*altered)
    altered = deepcopy(args)
    altered[1]["typography"]["pdf_source"] = "raster"
    assert not ac._waybill(*altered)
    altered = deepcopy(args)
    altered[0]["negotiability"] = "negotiable"
    assert not ac._waybill(*altered)
    args[3]["ocr_lines"].append(dict(native_idx=9, text="MULTIMODAL TRANSPORT DOCUMENT"))
    assert not ac._waybill(*args)


def _signed():
    legal, alias = next(iter(ac.principal._OPERATORS.items()))
    texts = [f"Signed for the Carrier {legal}", alias]
    rows = {}
    cells = []
    typed = []
    spans = []
    owners = []
    for j, (role, box, kind) in enumerate(
        [("signature", "execution_box", "fixed"), ("brand_logo", "brand_header", "issuer")]
    ):
        rid = f"R0{j + 1}"
        rows[rid] = dict(values=dict(semantic_role=role, region_kind=box, orientation="horizontal"))
        cells.append(dict(id=rid, semantic_role=role, static_line_ids=[j]))
        basis = dict(native_idx=j, region_id=rid, start=0, end=len(texts[j]), proof_indices=[])
        spans.append(
            dict(
                basis,
                first=dict(kind="fixed", mask="proposed", region_id=rid),
                second=dict(kind=kind, region_id=rid),
                placement_status="matched_proposal",
                status="matched_proposal",
            )
        )
        owners.append(dict(basis, semantic_index=j, kind=kind, layout_supported=True, reasons=[]))
        extent = [0, len(texts[j])]
        typed.append(
            dict(
                id=rid,
                native_idx=j,
                axis_status="pdf_direction",
                pdf_direction="horizontal",
                pdf_status="exact_sequence",
                runs=[dict(span=extent)],
                pieces=[dict(kind="fixed", span=extent, pdf_box_status="observed")],
            )
        )
    page = dict(ocr_lines=[dict(text=v, native_idx=j) for j, v in enumerate(texts)])
    proposal = dict(
        role="F",
        page_index=0,
        page_role="cover_bl",
        doc_type="SWB",
        regions=cells,
        reader_evidence=dict(carrier_tier=dict(line_ids=[0, 1], observation="Two citations")),
        masks=dict(controls=dict(carrier_tier="proposed")),
    )
    measurement = dict(semantic=dict(spans=spans), typography=dict(pdf_source="pdf", lines=typed))
    observation = dict(local=dict(owners=dict(spans=owners)))
    return proposal, measurement, observation, page, rows, set(), {0, 1}, None


def test_separate_printed_principal_and_logo_must_coincide():
    args = _signed()
    before = deepcopy(args)
    evidence = ac._signed(*args)
    assert args == before
    assert evidence == dict(
        signature=dict(region="R01", native_idx=0, span_index=0),
        brand_logo=dict(region="R02", native_idx=1, span_index=1),
        registry="declared_principal_unctad_2026_ii4",
    )
    decision = dict(
        doc_type="SWB",
        carrier_ids=[],
        regions=[dict(id="R01", basis="mixed"), dict(id="R02", basis="issuer")],
    )
    assert ac._signed(*args[:-1], decision) == evidence
    decision["regions"][0]["basis"] = "dynamic"
    assert not ac._signed(*args[:-1], decision)
    for i in [0, 1]:
        trial = deepcopy(args)
        trial[6].remove(i)
        assert not ac._signed(*trial)
        trial = deepcopy(args)
        trial[0]["reader_evidence"]["carrier_tier"]["line_ids"] = [i]
        assert not ac._signed(*trial)
        trial = deepcopy(args)
        trial[1]["semantic"]["spans"][i]["second"] = None
        assert not ac._signed(*trial)
        trial = deepcopy(args)
        trial[5].add(f"R0{i + 1}")
        assert not ac._signed(*trial)
    args[1]["typography"]["lines"][0]["pdf_status"] = "no_candidates"
    assert not ac._signed(*args)


def test_agent_logo_or_unregistered_vessel_does_not_establish_principal():
    p, m, o, page, rows, unsafe, clean, d = _signed()
    lines = page["ocr_lines"]
    original = lines[0]["text"]
    for s in [
        "Agent for the carrier",
        "Signed by shipping agent",
        original + " as agent",
        "Signed for the Carrier Example",
        original.replace("Carrier", "Vessel"),
    ]:
        lines[0]["text"] = s
        assert not ac._signed(p, m, o, page, rows, unsafe, clean, d)
    lines[0]["text"] = original
    lines.append(dict(text="Carrier: Other"))
    assert not ac._signed(p, m, o, page, rows, unsafe, clean, d)
    lines.pop()
    lines[1]["text"] = "Other"
    assert not ac._signed(p, m, o, page, rows, unsafe, clean, d)
