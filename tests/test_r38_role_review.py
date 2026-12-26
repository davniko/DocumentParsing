"""Synthetic, fully offline controls for the disputed-role shortlist."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from scripts.r38_refine import role_review as rr


def _line(text, role, kind="static", center=(0.5, 0.5)):
    return rr._Line(text, role, kind, (0, 0, 10, 10), center, True)


def test_native_partition_and_frame():
    region = dict(
        static_line_ids=[0],
        mixed_line_ids=[],
        unresolved_line_ids=[],
        clerk_line_ids=[],
        semantic_role="shipper",
        ownership_confidence_mask={"0": "proposed"},
    )
    line = dict(native_idx=0, box_raw=[1, 5, 8, 20], box_deskewed=[0, 0, 10, 20], text="A")
    page = dict(deskew_wh=[20, 80], ocr_lines=[line])
    got = rr._lines(dict(regions=[region]), page)[0]
    assert got.center == (0.25, 0.125) and got.box == (1, 5, 8, 20)
    with pytest.raises(ValueError, match="Detached"):
        rr._lines(dict(regions=[region, region]), page)
    with pytest.raises(ValueError, match="Incomplete"):
        rr._lines(dict(regions=[]), page)


def test_legal_accounts_for_all_content_with_distinct_group_witnesses():
    p = dict(page_index=1, n_pages=2, cargo_logical_records=[], unresolved_record_line_ids=[])
    first = {0: _line("SHEET 1 OF 2", "page_number"), 1: _line("entry", "bl_number", "clerk")}
    face = dict(page_index=0, n_pages=2)
    lines = {
        0: _line("SHEET 2 OF 2", "cargo_canvas", "unresolved"),
        1: first[1],
        2: _line("abc", "legal_col_1"),
        3: _line("def", "legal_col_2"),
    }
    group = {"other": ("peer", 1, 2)}
    peers = {("abc", "legal_col_1"): group, ("def", "legal_col_2"): group}
    proof = rr._legal(p, lines, face, first, peers)
    assert proof["ordinal"] == [0, 0] and proof["repeated"] == [[1, 1]]
    assert len(proof["printed_columns"]) == 2
    for changed in (
        {4: _line("new", "delivery_agent", "clerk")},
        {4: first[1]},
        {2: replace(lines[2], kind="clerk")},
        {3: replace(lines[3], text="different")},
        {1: replace(lines[1], role="booking_ref")},
        {0: replace(lines[0], text="SHEET 2 OF 2 cargo")},
        {0: replace(lines[0], text="SHEET 2 OF 3")},
        {3: replace(lines[3], proposed=False)},
    ):
        assert rr._legal(p, lines | changed, face, first, peers) is None
    assert rr._legal(p, lines, face, first, {}) is None
    assert rr._legal(dict(p, unresolved_record_line_ids=[0]), lines, face, first, peers) is None
    assert rr._legal(dict(p, cargo_logical_records=[{}]), lines, face, first, peers) is None


def _anchors():
    roles = [
        "shipper",
        "consignee",
        "notify",
        "port_loading",
        "signature",
        "vessel_only",
        "shipper",
    ]
    return {i: _line(str(i), role, "static" if i < 5 else "clerk") for i, role in enumerate(roles)}


def test_hybrid_exact_static_and_entered_lines_need_whole_new_cited_record():
    face = dict(width_raw=100, height_raw=100)
    p = dict(
        **face,
        cargo_logical_records=[dict(line_ids=[7, 8], record_type="goods_item")],
        masks=dict(cargo_logical_records=["proposed"]),
    )
    first = _anchors()
    lines = first | {
        7: _line("aa-bb", "cargo_canvas", "clerk"),
        8: _line("cc", "cargo_canvas", "clerk"),
    }
    page = dict(changed_entry_line_ids=[7, 8], later_line_ids=[8], pair_role="hybrid_rider")
    got = rr._rider(p, lines, face, first, page, ["123"])
    assert got["cited"] == [8] and got["whole_records"] == [0]
    assert got["identical_anchors"] == [[i, i] for i in first]
    assert rr._rider(p, lines, face, first, page, [rr._compact("AA BB")]) is None
    assert rr._rider(p, lines, face, first, dict(page, later_line_ids=[1]), ["123"]) is None
    assert rr._rider(p, lines, face, first, dict(page, changed_entry_line_ids=[8]), ["123"]) is None
    assert rr._rider(p, lines, dict(face, height_raw=120), first, page, ["123"]) is None
    p["masks"]["cargo_logical_records"] = ["unresolved"]
    assert rr._rider(p, lines, face, first, page, ["123"]) is None
    assert rr._hybrid(lines | {7: first[0]}, first) is None
    assert rr._hybrid(lines | {1: replace(first[1], box=(1, 3, 7, 9))}, first) is None
    assert rr._hybrid(lines | {6: replace(first[6], proposed=False)}, first) is None


def test_schedule_requires_separate_fresh_entries_where_party_boxes_were():
    def region(role, a, b):
        return dict(semantic_role=role, box_norm_canonical=(0, a, 1, b))

    face = dict(
        regions=[
            region("shipper", 0, 0.1),
            region("consignee", 0.1, 0.2),
            region("notify", 0.2, 0.3),
        ]
    )
    p = dict(regions=[region("cargo_canvas", 0.09, 0.9)])
    lines = {
        0: _line("a", "cargo_canvas", "clerk", (0.25, 0.15)),
        1: _line("b", "cargo_canvas", "clerk", (0.25, 0.25)),
    }
    assert rr._schedule(p, lines, face, {0, 1})["displaced"] == {"consignee": [0], "notify": [1]}
    assert rr._schedule(p, lines, face, {0}) is None
    assert rr._schedule(p, lines, face, set()) is None
    p["regions"].append(region("notify", 0.7, 0.8))
    assert rr._schedule(p, lines, face, {0, 1}) is None


def test_packet_confirmation_requires_entered_exclusive_bills():
    bill = dict(
        candidate=True,
        reasons=[],
        visibility=True,
        historical_path_supported=True,
        face=[dict(entered=True)],
        page=[dict(entered=True)],
    )
    page = dict(
        identity_support="bill_field_match",
        same_shipment=True,
        relationship="continuation",
        pair_role="continuation_rider",
        first_line_ids=[1],
        later_line_ids=[2],
        reference=dict(kind="bill", first=dict(entered=True), later=dict(entered=True)),
    )
    assert rr._linked(dict(role="R"), page, bill)
    assert not rr._linked(dict(role="R"), dict(page, same_shipment=None), bill)
    assert not rr._linked(dict(role="R"), dict(page, relationship="repeat"), bill)
    assert not rr._linked(dict(role="R"), page, dict(bill, page=[dict(entered=False)]))
    p = dict(role="L")
    terms = dict(page, relationship="other", pair_role="legal_terms")
    assert not rr._linked(p, terms, bill)
    bill.update(candidate=False, reasons=["terms"])
    assert rr._linked(p, terms, bill)
    bill["reasons"].append("competing_owner_or_path")
    assert not rr._linked(p, terms, bill)


def test_no_cross_boundary_or_exposed_observations():
    k = ("mock", 0)
    m = dict(
        sha256=k[0],
        page_index=0,
        annotation_lane="known_form",
        annotation_eligible=True,
        role="R",
        use="bill",
        training_approved=False,
        transfer_approved=False,
        shipment_boundaries=[],
        annotation_holds=[],
    )
    p = dict(
        role="R",
        use="bill",
        training_approved=False,
        transport="ocean",
        native_ref=m,
        masks=dict(controls=dict(page_role="proposed", transport="proposed")),
        reader_errors=[],
        stratum="known_form",
    )
    visited = []
    s = SimpleNamespace(
        proposals={k: p}, members={k: m}, plan=SimpleNamespace(guard=visited.append)
    )
    packet = dict(restrictions=["disposition:boundary_review"])
    assert rr._eligible(s, k, packet)
    assert not rr._eligible(s, k, dict(restrictions=["competing_bill_values"]))
    p["stratum"] = "exposed"
    assert not rr._eligible(s, k, packet)
    p["stratum"] = "known_form"
    m["annotation_lane"] = "sparse_review"
    assert not rr._eligible(s, k, packet)
    m["annotation_eligible"] = False
    assert not rr._eligible(s, k, packet)
    assert visited == [k]


def test_shortlist_keeps_dispute_and_blocks_only_with_independent_peers(monkeypatch):
    f, k, peer = ("document", 0), ("document", 1), ("second", 1)
    m = {
        key: dict(
            sha256=key[0],
            page_index=key[1],
            annotation_lane="development",
            annotation_eligible=True,
            pdf_id=key[0],
            split="train",
            split_group_id=key[0],
            isolation_group_id="family",
            owner=[key[0], 0],
            role="L" if key[1] else "F",
            use="bill",
            training_approved=False,
            transfer_approved=False,
            shipment_boundaries=[],
            annotation_holds=[],
        )
        for key in (f, k, peer)
    }
    proposals = {
        key: dict(
            role=row["role"],
            pdf_id=row["pdf_id"],
            native_ref=row,
            training_approved=False,
            use="bill",
            stratum="extension",
            page_index=key[1],
            n_pages=2,
            page_role="continuation_rider" if key[1] else "cover_bl",
            reader_errors=[],
            proposal_sha256="proposal",
            raster_sha256="image" + str(key[1]),
            transport="ocean",
            masks=dict(controls=dict(page_role="proposed", transport="proposed")),
            unresolved_record_line_ids=[],
            cargo_logical_records=[],
            regions=[dict(semantic_role="legal_col_1"), dict(semantic_role="legal_col_2")],
        )
        for key, row in m.items()
    }
    native = {
        f: {0: _line("PAGE 1 OF 2", "page_number"), 1: _line("ref", "bl_number", "clerk")},
        k: {
            0: _line("PAGE 2 OF 2", "page_number"),
            1: _line("ref", "bl_number", "clerk"),
            2: _line("text_a", "legal_col_1"),
            3: _line("text_b", "legal_col_2"),
        },
    }
    native[peer] = native[k]
    bill = dict(
        candidate=False,
        reasons=["terms"],
        visibility=True,
        historical_path_supported=True,
        face=[dict(entered=True)],
        page=[dict(entered=True)],
    )
    pair = dict(
        pair_call_id=3,
        identity_support="bill_field_match",
        same_shipment=True,
        relationship="other",
        pair_role="legal_terms",
        first_line_ids=[1],
        later_line_ids=[2],
        reference=dict(kind="bill", first=dict(entered=True), later=dict(entered=True)),
    )
    packet = dict(restrictions=[], pages=[{}, pair])
    cell = dict(second=None, status="candidate")
    guarded = []
    s = SimpleNamespace(
        plan=SimpleNamespace(guard=guarded.append),
        members=m,
        proposals=proposals,
        pairs={},
        docs={},
        work=[k, peer, f],
        ev=SimpleNamespace(corpus=SimpleNamespace(page=native.__getitem__)),
        checks={},
    )
    inputs = SimpleNamespace(
        s=s,
        packets={f[0]: packet, peer[0]: packet},
        measurements=lambda: [(k, dict(semantic=dict(page_role=cell)))],
    )
    monkeypatch.setattr(rr.verified_packet, "analyze", lambda *a, **kw: ({k: dict(bill=bill)}, {}))
    monkeypatch.setattr(rr.page_scope, "analyze", lambda *a: dict(blocks=["mis_staged_page"]))
    monkeypatch.setattr(rr.screen, "screen", lambda *a: dict(blocks=["page_role_evidence", "bow"]))
    monkeypatch.setattr(rr, "_lines", lambda p, n: n)
    row = rr.candidates(inputs)[k]
    assert set(guarded) == set(m)
    assert row["candidate_role"] == "legal_terms" and row["local_role"] == "continuation_rider"
    assert row["other_blocks"] == ["bow"] and not row["cell_reviewed"]
    assert not any(
        row[v]
        for v in (
            "loss_mask",
            "training_approved",
            "transfer_approved",
            "identity_certified",
            "reuse_approved",
        )
    )
    assert "text_a" not in repr(row)
    s.checks[k] = {}
    cell.update(second="hybrid_rider", status="disputed")
    reviewed = rr.candidates(inputs)[k]
    assert reviewed["cell_reviewed"] and reviewed["cell_role"] == "hybrid_rider"
    m[peer]["isolation_group_id"] = "other"
    assert rr.candidates(inputs) == {}
    m[peer].update(isolation_group_id="family", split_group_id=k[0])
    assert rr.candidates(inputs) == {}
    m[peer].update(split_group_id=peer[0], split="expansion")
    assert rr.candidates(inputs) == {}
