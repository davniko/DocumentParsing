"""Synthetic controls for partial page-role evidence. No live assets."""

from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_r38_packet import _VALUE
from test_r38_page_scope import _sample

from scripts.r38_refine import page_resolution as pr
from scripts.r38_refine import page_scope
from scripts.r38_refine.role_review import _Line
from scripts.r38_supervision.store import address, encode

F, R, L = ("file", 7), ("file", 8), ("file", 9)


def _line(text, role, kind="static", y=0.5):
    return _Line(text, role, kind, (0, 0, 20, 20), (0.5, y), True)


def _region(role, top=0, bottom=1):
    return dict(semantic_role=role, box_norm_canonical=[0, top, 1, bottom])


def _case(monkeypatch):
    _, props, pairs, observe = _sample(monkeypatch, "FR")
    for q in props:
        q["diagnostics"] = {"conflicting_native_ids": []}
        for r in q["regions"]:
            r["box_norm_canonical"] = [0, 0, 1, 1]
    pairs[0]["parsed"].update(page_role="hybrid_rider", later_line_ids=[1, 3])
    p, pk, link = observe(1)
    members = {
        address(v["native_ref"]): dict(
            v["split_binding"],
            annotation_eligible=True,
            annotation_lane="development",
            transfer_approved=False,
            limited_review_eligible=False,
            shipment_boundaries=[],
            annotation_holds=[],
        )
        for v in props
    }
    sheets = {
        z: {
            1: _line("BL: " + _VALUE, "bl_number", "mixed"),
            2: _line("repeated", "cargo_canvas", "clerk"),
            3: _line("first" if z == F else "distinct", "cargo_canvas", "clerk"),
        }
        for z in [F, R]
    }
    monkeypatch.setattr(pr, "_native", lambda s, k: sheets[k])
    s = SimpleNamespace(
        proposals=dict(zip([F, R], props, strict=True)),
        members=members,
        plan=SimpleNamespace(guard=members.__getitem__),
        work=[F, R],
    )
    inputs = SimpleNamespace(s=s, packets={p["pdf_id"]: pk})
    index = pr._Index(inputs, {})
    meta = dict(
        sha256=R[0],
        page_index=R[1],
        logical_index=1,
        annotation_lane="development",
        pdf_id=p["pdf_id"],
        proposal_sha256=p["proposal_sha256"],
        training_approved=False,
    )
    m = dict(
        **meta,
        semantic=dict(
            page_role=dict(first=p["page_role"], second=None, status="candidate"),
            refs=dict(native_record_sha256=p["native_ref"]["record_sha256"]),
            regions=[],
            records=[],
        ),
        variation=dict(evidence=[]),
        typography=dict(lines=[]),
    )
    o = dict(
        **meta,
        reuse_approved=False,
        screen=dict(**meta, blocks=["page_role_evidence", "bow"]),
        font=meta,
        scope=page_scope.analyze(p, pk, link),
        packet=link,
        local=dict(
            owners=dict(
                spans=[
                    dict(
                        native_idx=3,
                        kind="unresolved",
                        layout_supported=False,
                        reasons=["no_fine_class"],
                    )
                ]
            )
        ),
    )
    return inputs, index, m, o, sheets


def test_positive_continuation_does_not_invent_subtype_or_clear_other_blocks(monkeypatch):
    x, index, m, o, _ = _case(monkeypatch)
    old = deepcopy((m, o, x.s.proposals))
    result = pr.resolve(x, R, m, o, index=index)
    assert result["function"] == "continuation" and result["resolved_role"] is None
    assert result["remove_blocks"] == ["page_role_evidence", "page_scope_unresolved"]
    assert result["conflicts"] == ["continuation_rider", "hybrid_rider"]
    assert result["evidence"]["paired_body"] == [3]
    assert not any(
        result[key]
        for key in (
            "training_approved",
            "transfer_approved",
            "reuse_approved",
            "identity_certified",
            "loss_mask",
        )
    )
    assert old == (m, o, x.s.proposals)
    assert _VALUE.encode() not in encode(result)
    assert b"distinct" not in encode(result)


@pytest.mark.parametrize(
    "negative",
    [
        "wrap",
        "unreadable",
        "opposing_role",
        "stationery",
        "reassigned",
        "incomplete",
        "alternate_owner",
        "clause",
        "abstention",
        "different_mode",
    ],
)
def test_no_cargo_inference_from_unresolved_or_repeated_print(monkeypatch, negative):
    x, index, m, o, native = _case(monkeypatch)
    if negative == "wrap":
        native[F][3] = replace(native[F][3], text="Dis Tinct")
    elif negative == "unreadable":
        m["typography"]["lines"].append(dict(native_idx=3, pdf_status="text_disagrees"))
    elif negative == "opposing_role":
        m["semantic"]["page_role"].update(second="legal_terms", status="disputed")
    elif negative == "stationery":
        m["variation"]["evidence"] = [dict(native_idx=3, peer_group_counts={"repeated_print": 2})]
    elif negative == "reassigned":
        o["local"]["owners"]["spans"][0]["reasons"] = ["disputed_cell"]
    elif negative == "incomplete":
        o["packet"]["earlier_body_observed"] = False
    elif negative == "alternate_owner":
        o["packet"]["bill"]["reasons"] = ["competing_owner_or_path"]
    elif negative == "clause":
        m["semantic"]["records"] = [
            dict(second=dict(record_type="clause"), spans=[dict(native_idx=3)])
        ]
    elif negative == "abstention":
        m["semantic"]["page_role"]["status"] = "unresolved"
    else:
        x.s.proposals[F]["transport"] = "road"
    assert pr.resolve(x, R, m, o, index=index) is None


@pytest.mark.parametrize(
    "fault", ["index", "scope", "group", "link", "proposal", "held", "limited", "approval"]
)
def test_detached_or_unapproved_scope_fails_closed(monkeypatch, fault):
    x, index, m, o, _ = _case(monkeypatch)
    if fault == "index":
        index = pr._Index(object(), {})
    elif fault == "scope":
        o["scope"]["blocks"] = []
    elif fault == "group":
        x.s.members[F]["owner"] = ["other", 0]
    elif fault == "link":
        o["packet"]["proposal_sha256"] = "wrong"
    elif fault == "proposal":
        x.s.proposals[R]["diagnostics"]["conflicting_native_ids"] = [1]
    elif fault == "held":
        x.s.members[R]["annotation_holds"].append("validation")
    elif fault == "limited":
        x.s.members[R]["limited_review_eligible"] = True
    else:
        o["training_approved"] = True
    with pytest.raises(ValueError):
        pr.resolve(x, R, m, o, index=index)


def test_historical_and_new_bill_evidence_are_distinct(monkeypatch):
    x, _, _, o, _ = _case(monkeypatch)
    page = next(iter(x.packets.values()))["pages"][1]
    bill = o["packet"]["bill"]
    p = x.s.proposals[R]
    assert pr._identity(p, page, bill)
    partial = dict(page, identity_support="entered_reference")
    assert pr._identity(p, partial, bill)
    archive_free = dict(bill, reasons=["no_single_start_target"])
    assert not pr._identity(p, page, archive_free)
    p["split"] = "expansion"
    assert pr._identity(p, page, archive_free)
    assert not pr._identity(p, partial, archive_free)
    bill["page"][0]["end"] -= 1
    assert not pr._identity(p, partial, bill)
    page["reference"]["first"]["full_entry"] = False
    assert not pr._identity(p, page, archive_free)


def test_role_needs_corroboration_beyond_repeated_header_labels(monkeypatch):
    x, _, m, o, native = _case(monkeypatch)
    face, p = x.s.proposals[F], x.s.proposals[R]
    first, lines = native[F], native[R]
    fields = ["port_loading", "port_discharge", "vessel_only", "signature"]
    for i, role in enumerate(fields, start=5):
        face["regions"].append(_region(role))
        p["regions"].append(_region(role))
        first[i] = lines[i] = _line(f"label-{i}", role)
    assert pr._structure(p, lines, face, first, {3}) == (None, {})
    for i, role in enumerate(fields[:-1], start=10):
        first[i] = lines[i] = _line(f"entered-{i}", role, "clerk")
    tag, witness = pr._structure(p, lines, face, first, {3})
    assert tag == "hybrid_rider" and witness["retained"] == "route"
    page = next(iter(x.packets.values()))["pages"][1]
    assert pr._rider(p, m, o, page, lines, face, [first])[1] == tag
    m["semantic"]["page_role"].update(second="continuation_rider", status="matched_proposal")
    assert pr._rider(p, m, o, page, lines, face, [first])[1] is None
    first[10] = replace(first[10], text="different")
    assert pr._structure(p, lines, face, first, {3}) == (None, {})


def test_displaced_header_needs_actual_entries_and_confirmation(monkeypatch):
    x, _, m, o, native = _case(monkeypatch)
    face, p = x.s.proposals[F], x.s.proposals[R]
    first, lines = native[F], native[R]
    face["regions"].extend(
        [_region("shipper", 0, 0.1), _region("consignee", 0.1, 0.2), _region("notify", 0.2, 0.3)]
    )
    page = next(iter(x.packets.values()))["pages"][1]
    page.update(changed_entry_line_ids=[2, 3], pair_role="continuation_rider")
    lines[2] = _line("changed", "cargo_canvas", "clerk", 0.15)
    lines[3] = _line("further", "cargo_canvas", "clerk", 0.25)
    o["local"]["owners"]["spans"].append(
        dict(native_idx=2, kind="entry", layout_supported=True, reasons=[])
    )
    # A missing direction does not make the visible entry disappear.
    p["masks"]["cargo_logical_records"][0] = "unresolved"
    p["cargo_logical_records"][0]["continuation"] = None
    assert pr._structure(p, lines, face, first, {3}) == (None, {})
    assert pr._rider(p, m, o, page, lines, face, [first])[1] is None
    m["semantic"]["page_role"].update(second="continuation_rider", status="matched_proposal")
    outcome = pr._rider(p, m, o, page, lines, face, [first])
    assert outcome[:2] == ("continuation", "continuation_rider")
    assert outcome[2]["structure"]["displaced"] == {"consignee": [2], "notify": [3]}
    p["regions"].append(_region("port_loading"))
    assert pr._rider(p, m, o, page, lines, face, [first])[1] is None


def _terms_case(monkeypatch):
    sheets = [
        {
            0: _line(f"PAGE {j + 1} OF 3", "cargo_canvas", "clerk"),
            1: _line("ABC", "bl_number", "clerk"),
        }
        for j in range(3)
    ]
    sheets[1][2] = sheets[2][2] = _line("Added text", "cargo_canvas", "clerk")
    sheets[2].update({3: _line("conditions", "legal_col_1"), 4: _line("liability", "legal_col_2")})
    p = dict(
        page_index=2,
        n_pages=3,
        pdf_id="doc",
        page_role="hybrid_rider",
        unresolved_record_line_ids=[0],
        cargo_logical_records=[dict(record_type="clause", line_ids=[2])],
    )
    s = SimpleNamespace(
        checks={},
        proposals={
            F: dict(page_index=0, n_pages=3),
            R: dict(page_index=1, n_pages=3, role="R", proposal_sha256="prior"),
            L: p,
        },
    )
    idref = dict(entered=True, full_entry=True, semantic_role="bl_number", line_id=1, span=[0, 3])
    during = dict(
        role="R",
        reference=dict(kind="bill", first=idref, later=idref),
        same_shipment=True,
        identity_support="bill_field_match",
        first_line_ids=[1],
        later_line_ids=[1],
    )
    index = pr._Index(SimpleNamespace(s=s, packets={"doc": dict(pages=[{}, during])}), {})
    page = dict(
        reasons=[pr._ALARM],
        pair_role="hybrid_rider",
        relationship="continuation",
        later_line_ids=[2],
    )
    m = dict(semantic=dict(page_role=dict(second=None), records=[]))
    o = dict(scope=dict(blocks=[pr._ALARM]), local=dict(owners=dict(spans=[])))
    support = set()

    def peer(index, k, value, lines, marker, columns):
        return dict(matches=sorted(marker | columns)) if marker | columns <= support else None

    monkeypatch.setattr(pr, "_peer", peer)
    return (index, L, p, m, o, page, [F, R, L], sheets[-1], sheets[:-1], "ABC"), support


def test_terms_distinguishes_alarm_only_from_a_full_sheet(monkeypatch):
    args, support = _terms_case(monkeypatch)
    assert pr._terms(*args) is None
    support.add(2)
    assert pr._terms(*args)[:2] == (None, None)
    support.update((3, 4))
    assert pr._terms(*args)[:2] == ("terms", "legal_terms")
    # An additional uncited entry is still evidence against a pure legal sheet.
    args[7][5] = _line("extra", "freight_charges", "clerk")
    assert pr._terms(*args)[:2] == (None, None)
    del args[7][5]
    args[3]["semantic"]["page_role"]["second"] = "hybrid_rider"
    assert pr._terms(*args)[:2] == (None, None)


@pytest.mark.parametrize(
    "negative", ["numeric", "changed", "entry", "ordinal", "cargo", "secondary", "uncited"]
)
def test_repeated_text_alone_is_not_terms_proof(monkeypatch, negative):
    args, support = _terms_case(monkeypatch)
    support.update((2, 3, 4))
    _, _, p, m, o, page, _, lines, prior, _ = args
    if negative == "numeric":
        prior[-1][2] = lines[2] = replace(lines[2], text="Charge 123")
    elif negative == "changed":
        prior[-1][2] = replace(lines[2], text="something else")
    elif negative == "entry":
        o["local"]["owners"]["spans"].append(dict(kind="entry", native_idx=2))
    elif negative == "ordinal":
        lines[0] = replace(lines[0], text="PAGE 3 OF 4")
    elif negative == "cargo":
        p["cargo_logical_records"][0]["record_type"] = "goods_item"
    elif negative == "secondary":
        m["semantic"]["records"].append(dict(second=dict(record_type="container_row")))
    else:
        page["later_line_ids"] = [1]
        assert pr._terms(*args)[:2] == (None, None)
        return
    assert pr._terms(*args) is None


def test_prior_notice_requires_full_fine_span(monkeypatch):
    args, _ = _terms_case(monkeypatch)
    record = dict(
        binding=dict(sha256=R[0], page_index=R[1], proposal_sha256="prior"),
        training_approved=False,
        call_id=42,
        decisions=dict(
            ownership=[dict(native_idx=2, spans=[dict(start=0, end=10, kind="notice")])]
        ),
    )
    args[0].inputs.s.checks[R] = record
    assert pr._terms(*args)[2]["notice_call_id"] == 42
    record["decisions"]["ownership"][0]["spans"][0]["end"] = 9
    assert pr._terms(*args) is None
    record["binding"]["proposal_sha256"] = "stale"
    with pytest.raises(ValueError, match="Detached notice"):
        pr._terms(*args)


def _peer_case(monkeypatch):
    a, b = L, ("peer", 7)
    both = (a, b)
    members = {
        k: dict(
            sha256=k[0],
            page_index=k[1],
            role="L",
            use="bill",
            annotation_eligible=True,
            annotation_lane="development",
            split="train",
            split_group_id=k[0],
            isolation_group_id="family",
            shipment_boundaries=[],
            annotation_holds=[],
            training_approved=False,
            transfer_approved=False,
            limited_review_eligible=False,
        )
        for k in both
    }
    props = {
        k: dict(
            role="L",
            page_index=1,
            pdf_id=k[0],
            native_ref=members[k],
            proposal_sha256="prop",
            training_approved=False,
            raster_only=False,
            split="train",
            use="bill",
            source_sha256=k[0],
            source_page_index=k[1],
            reader_errors=[],
            stratum="new",
            transport="ocean",
        )
        for k in both
    }
    s = SimpleNamespace(
        proposals=props,
        work=list(both),
        members=members,
        peers={k: dict(shipment_splits=["train"]) for k in both},
        plan=SimpleNamespace(guard=members.__getitem__),
    )
    ref = dict(entered=True, full_entry=True, semantic_role="bl_number", line_id=0, span=[0, 3])
    page = dict(
        reference=dict(kind="bill", first=ref, later=ref),
        same_shipment=True,
        identity_support="bill_field_match",
        first_line_ids=[0],
        later_line_ids=[0],
    )
    inputs = SimpleNamespace(s=s, packets={b[0]: dict(pages=[{}, page], restrictions=[])})
    pair = dict(
        left=list(a),
        right=list(b),
        training_approved=False,
        transfer_approved=False,
        lines=dict(repeated_print=[[1, 10]], repeated_caption_candidate=[[2, 11]]),
    )
    monkeypatch.setattr(pr.acquire, "pinned", lambda *_: dict(files={"pairs.jsonl": "hash"}))
    monkeypatch.setattr(pr, "read_checked", lambda *_: encode(pair))
    return inputs, a, b, pair


def test_exact_print_needs_one_distinct_verified_source(monkeypatch):
    inputs, a, b, _ = _peer_case(monkeypatch)
    index = pr.prepare(inputs)
    assert index.print_pairs[b] == [(a, {10: 1, 11: 2})]
    lines = {1: _line("conditions", "legal_col_1"), 2: _line("liabilities", "legal_col_2")}
    peer = {0: _line("ABC", "bl_number", "clerk"), 10: lines[1], 11: lines[2]}
    monkeypatch.setattr(pr, "_native", lambda *_: peer)
    assert pr._peer(index, a, "ABC", lines, set(), {1, 2}) is None
    assert pr._peer(index, a, "DEF", lines, set(), {1, 2, 3}) is None
    witness = pr._peer(index, a, "DEF", lines, set(), {1, 2})
    assert witness["matches"] == [[1, 10], [2, 11]]
    peer[11] = replace(lines[2], kind="clerk")
    assert pr._peer(index, a, "DEF", lines, set(), {1, 2}) is None
    peer[11] = replace(lines[2], box=(1, 1, 20, 20))
    with pytest.raises(ValueError, match="Unreproducible"):
        pr._peer(index, a, "DEF", lines, set(), {1, 2})
    inputs.s.proposals[b]["stratum"] = "exposed"
    assert not pr.prepare(inputs).print_pairs


@pytest.mark.parametrize("negative", ["duplicate", "family", "shipment", "boundary", "trust"])
def test_terms_recurrence_cannot_cross_groups_or_permissions(monkeypatch, negative):
    inputs, a, b, pair = _peer_case(monkeypatch)
    if negative == "duplicate":
        pair["lines"]["repeated_print"].append([2, 12])
    elif negative == "family":
        inputs.s.members[b]["isolation_group_id"] = "elsewhere"
    elif negative == "shipment":
        inputs.s.members[b]["split_group_id"] = inputs.s.members[a]["split_group_id"]
    elif negative == "boundary":
        inputs.s.peers[b]["shipment_splits"].append("validation")
    else:
        pair["transfer_approved"] = True
    with pytest.raises(ValueError, match=r"Ambiguous printed line map|Invalid terms comparison"):
        pr.prepare(inputs)
