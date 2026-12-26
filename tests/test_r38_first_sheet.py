"""Fabricated two-page source with a disputed face. No ledger or corpus."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.r38_refine import first_sheet as fs
from scripts.r38_refine import (
    local_certificate_audit as audit,
)
from scripts.r38_refine import (
    local_decision as writer,
)
from scripts.r38_refine import (
    page_scope,
)
from scripts.r38_supervision.store import encode, sha

F, R = ("test", 0), ("test", 1)
_REF = "AA0001"


def _source(monkeypatch, tmp_path, **override):
    starts = [dict(page_index=0, use="bill")]
    data = dict(
        sha256=F[0],
        pages=2,
        starts=starts,
        primary=[*starts, dict(page_index=1, use="bill")],
        repeats=[],
        reserved=[],
        historical_removal=None,
        training_approved=False,
    )
    data.update(override)
    raw = encode(data)
    meta = encode(dict(files={"sources.jsonl": sha(raw)}))
    (tmp_path / "sources.jsonl").write_bytes(raw)
    (tmp_path / "summary.json").write_bytes(meta)
    monkeypatch.setattr(fs, "SELECTION", tmp_path)
    monkeypatch.setattr(fs, "PARENT", sha(meta))


def _case(monkeypatch, tmp_path, *, split="train", lane="development"):
    _source(monkeypatch, tmp_path)
    pages = {}
    proposals = {}
    members = {}
    records = []
    disposition = "development" if lane == "development" else "boundary_review"
    columns = [
        "bl_number",
        "page_number",
        "shipper",
        "consignee",
        "notify",
        "document_title",
        "cargo_canvas",
        "port_loading",
        "issue_place_date",
    ]
    for key in [F, R]:
        j = key[1]
        letter = "F" if not j else "R"
        role = "hybrid_rider" if j else "cover_bl"
        base = dict(
            source_sha256=key[0],
            source_page_index=j,
            pdf_id="doc",
            role=letter,
            training_approved=False,
            raster_only=False,
            page_index=j,
            n_pages=2,
            split=split,
            use="bill",
            raster_sha256="raster" + str(j),
        )
        lines = []
        regions = []
        order = columns if not j else [*columns[:2], "cargo_canvas"]
        for i, name in enumerate(order):
            text = _REF if not i else f"Page {j + 1} OF 2" if i == 1 else f"Caption {i}"
            box = [2, 2 + i * 10, 50, 6 + i * 10]
            lines.append(
                dict(
                    box_raw=box,
                    box_deskewed=box,
                    native_idx=i,
                    conf=1.0,
                    detection_index=i,
                    polygon_raw=[],
                    text=text,
                )
            )
            regions.append(
                dict(
                    id=f"c{i}",
                    semantic_role=name,
                    region_kind="field",
                    static_line_ids=[i] if i > 1 else [],
                    clerk_line_ids=[i] if i <= 1 else [],
                    mixed_line_ids=[],
                    unresolved_line_ids=[],
                    ownership_confidence_mask={str(i): "proposed"},
                )
            )
        raw = pages[key] = dict(
            base,
            page_sha256="page",
            ocr_pipeline="native",
            clockwise_degrees=0,
            effective_dpi=200,
            raster_renderer="test",
            raster_pdf_rotation=0,
            width_raw=100,
            height_raw=100,
            deskew_wh=[100, 100],
            ocr_lines=lines,
        )
        native = dict(
            sha256=key[0],
            page_index=j,
            logical_index=j,
            pdf_id="doc",
            record_sha256=fs.controls._raw_hash(raw),
            raster_sha256=base["raster_sha256"],
        )
        binding = dict(
            sha256=key[0],
            page_index=j,
            role=letter,
            disposition=disposition,
            split=split,
            use="bill",
            training_approved=False,
            split_group_id="g",
            isolation_group_id="f",
            development_eligible=lane == "development",
            owner=list(F),
        )
        members[key] = dict(
            binding,
            annotation_lane=lane,
            pdf_id="doc",
            logical_index=j,
            annotation_eligible=True,
            transfer_approved=False,
            limited_review_eligible=False,
            complete_primary_sequence=True,
            source_concerns=[],
            shipment_boundaries=[],
            annotation_holds=[],
        )
        evidence = {
            name: dict(line_ids=[0], observation="cited") for name in ("page_role", "transport")
        }
        p = proposals[key] = dict(
            base,
            regions=regions,
            reader_errors=[],
            reader_evidence=evidence,
            masks=dict(controls=dict(page_role="proposed", transport="proposed")),
            stratum="comparison",
            stage_status="needs_review",
            page_role=role,
            transport="ocean",
            native_ref=native,
            split_binding=binding,
            diagnostics=dict(conflicting_native_ids=[]),
            review_reasons=[],
        )
        p["proposal_sha256"] = sha(encode(p))
        claim = dict(region_id="c0", line_id=0, span=[0, len(_REF)])
        end = dict(claim, entered=True, full_entry=True, semantic_role="bl_number")
        records.append(
            dict(
                base,
                local_role=role,
                page_role=role,
                pair_call_id=5 if j else None,
                role_support="cited_rider" if j else "cited_face",
                identity_support="bill_field_match" if j else "cover",
                proposal_sha256=p["proposal_sha256"],
                local_line_ids=[0],
                first_line_ids=[0],
                later_line_ids=[0],
                incomplete_bill_field=False,
                bill_field_citations=[claim],
                artwork="primary",
                stage_status=p["stage_status"],
                reasons=[],
                pair_role=role if j else None,
                relationship="continuation" if j else None,
                same_shipment=True if j else None,
                reference=dict(kind="bill", first=end, later=end.copy()) if j else None,
            )
        )
    review = dict(
        binding=dict(sha256=F[0], page_index=0, proposal_sha256=proposals[F]["proposal_sha256"]),
        decisions=dict(page_role="hybrid_rider"),
        training_approved=False,
    )
    s = SimpleNamespace(
        checks={F: review},
        proposals=proposals,
        members=members,
        plan=SimpleNamespace(guard=members.__getitem__),
        ev=SimpleNamespace(corpus=SimpleNamespace(page=pages.__getitem__)),
    )
    limits = [] if lane == "development" else ["disposition:boundary_review"]
    doc = dict(
        restrictions=limits,
        disposition=disposition,
        scope=disposition,
        pages=records,
        use="bill",
        split=split,
        pdf_id="doc",
        training_approved=False,
        identity_certified=False,
    )
    p = proposals[F]
    inputs = SimpleNamespace(s=s, packets={"doc": doc})
    header = dict(
        sha256=F[0],
        page_index=0,
        pdf_id="doc",
        logical_index=0,
        proposal_sha256=p["proposal_sha256"],
        annotation_lane=lane,
        training_approved=False,
    )
    locs = [dict(entered=True, native_idx=0, start=0, end=len(_REF))]
    bill = dict(
        reasons=[] if split == "train" else ["no_single_start_target"],
        packet_identity="cover",
        packet_role="cited_face",
        face=locs,
        page=locs,
        visibility=True,
        historical_path_supported=split == "train",
    )
    link = dict(
        header,
        owner=list(F),
        role="F",
        limits=limits,
        bill=bill,
        loss_mask=False,
        reuse_approved=False,
    )
    owners = [
        dict(
            native_idx=0,
            kind="entry",
            layout_supported=True,
            region_id="c0",
            start=0,
            end=len(_REF),
            reasons=[],
        ),
        dict(native_idx=1, kind="counter", reasons=[]),
    ]
    sem = [
        dict(
            first=r,
            second=dict(r, instance="primary", peer=None),
            fields=dict(semantic_role="matched_proposal", region_kind="matched_proposal"),
            region_id=r["id"],
        )
        for r in p["regions"]
    ]
    m = dict(
        header,
        comparison_derivation=None,
        semantic=dict(
            regions=sem,
            refs=dict(
                native_record_sha256=p["native_ref"]["record_sha256"],
                review_sha256=sha(encode(review)),
            ),
            page_role=dict(status="disputed", first=p["page_role"], second="hybrid_rider"),
        ),
        targeted=None,
        typography=dict(lines=[dict(native_idx=i, pdf_status="no_candidates") for i in [0, 1]]),
    )
    o = dict(
        header,
        reuse_approved=False,
        font=header,
        scope=page_scope.analyze(p, doc, link),
        packet=link,
        screen=dict(header, blocks=["page_role_evidence", "unresolved_type_cap"]),
        local=dict(owners=dict(spans=owners)),
    )
    cells = dict(
        unknown_slots=[],
        blocked_regions=[],
        blockers=[],
        training_approved=False,
        reuse_approved=False,
    )
    return inputs, m, o, cells, pages, doc


@pytest.mark.parametrize(("split", "lane"), [("train", "development"), ("expansion", "known_form")])
def test_first_position_keeps_all_conditions_and_packet_permissions_unknown(
    monkeypatch, tmp_path, split, lane
):
    inputs, m, o, cells, pages, doc = _case(monkeypatch, tmp_path, split=split, lane=lane)
    doc["pages"][1]["reasons"] = ["entered_cargo_on_terms"]
    p = inputs.s.proposals[F]
    prior = deepcopy((p, m, o, cells, pages, doc))
    witness = fs.resolve(inputs, F, m, o, cells=cells)
    fs.validate(inputs, F, m, o, cells, witness)
    assert writer.function(p, o, witness) == (None, {"page_role_evidence"})
    proof = {"cells": cells}
    issues = {"page_role_evidence", "unresolved_type_cap"}
    assert audit._role(inputs, None, F, p, m, o, issues, proof) == (None, {"page_role_evidence"})
    assert proof["function"] == witness and witness["conflicts"] == ["cover_bl", "hybrid_rider"]
    assert witness["resolved_role"] is None and not any(witness[k] for k in fs._NO_AUTHORITY)
    assert _REF.encode() not in encode(witness)
    assert (p, m, o, cells, pages, doc) == prior
    assert issues == {"page_role_evidence", "unresolved_type_cap"}


@pytest.mark.parametrize("negative", ["repeat", "reserved", "partial", "two_starts", "selection"])
def test_source_range_must_be_whole_and_unique(monkeypatch, tmp_path, negative):
    inputs, m, o, cells, _, _ = _case(monkeypatch, tmp_path)
    assert fs.resolve(inputs, F, m, o, cells=cells)
    if negative == "selection":
        (tmp_path / "sources.jsonl").write_bytes(b"")
        with pytest.raises(ValueError):
            fs.resolve(inputs, F, m, o, cells=cells)
        return
    _source(
        monkeypatch,
        tmp_path,
        **{
            "repeat": dict(repeats=[1]),
            "reserved": dict(reserved=[1]),
            "partial": dict(pages=3),
            "two_starts": dict(starts=[dict(page_index=i, use="bill") for i in (0, 1)]),
        }[negative],
    )
    assert fs.resolve(inputs, F, m, o, cells=cells) is None


@pytest.mark.parametrize(
    "reason",
    [
        "non_ocean",
        "counter_disputed",
        "counter_absent",
        "slot",
        "unknown",
        "block",
        "not_hybrid",
        "opposing_owner",
        "pdf",
        "cargo_alarm",
        "marker",
        "incomplete",
        "role",
        "blind",
        "other",
        "held_link",
        "sibling_copy",
        "sibling_failure",
        "anchor",
        "no_proposal",
        "wrong_id",
    ],
)
def test_local_role_is_not_overridden_on_uncertainty(monkeypatch, tmp_path, reason):
    inputs, m, o, cells, _, doc = _case(monkeypatch, tmp_path)
    p = inputs.s.proposals[F]
    q = doc["pages"][1]
    if reason == "non_ocean":
        doc["restrictions"].append("non_ocean_review")
        o["scope"] = page_scope.analyze(p, doc, o["packet"])
    elif reason == "counter_disputed":
        o["local"]["owners"]["spans"][1]["reasons"] = ["entry_conflict"]
    elif reason == "counter_absent":
        del o["local"]["owners"]["spans"][1]
    elif reason == "slot":
        cells["blocked_regions"].append("c6")
    elif reason == "unknown":
        cells["unknown_slots"].append("c0")
    elif reason == "block":
        cells["blockers"].append("unresolved_core/shipper")
    elif reason == "not_hybrid":
        m["semantic"]["page_role"]["second"] = "legal_terms"
    elif reason == "opposing_owner":
        o["packet"]["bill"]["reasons"] = ["competing_owner_or_path"]
    elif reason == "pdf":
        m["typography"]["lines"][0]["pdf_status"] = "text_disagrees"
    elif reason == "cargo_alarm":
        o["screen"]["blocks"].append("entered_cargo_on_terms")
    elif reason == "marker":
        q["same_shipment"] = False
    elif reason == "incomplete":
        inputs.s.members[R]["complete_primary_sequence"] = False
    elif reason == "role":
        q["pair_role"] = "cover_bl"
    elif reason == "other":
        q["relationship"] = "other"
    elif reason == "blind":
        inputs.s.checks[R] = dict(
            binding=dict(sha256=R[0], page_index=1, proposal_sha256=q["proposal_sha256"]),
            decisions=dict(page_role="other"),
            training_approved=False,
        )
    elif reason == "held_link":
        q["reference"]["first"]["entered"] = False
    elif reason == "sibling_copy":
        q["reasons"].append("possible_copy")
    elif reason == "sibling_failure":
        q["identity_support"] = "unresolved"
    elif reason == "anchor":
        m["semantic"]["regions"][3]["fields"]["region_kind"] = "disputed"
    elif reason == "no_proposal":
        del inputs.s.proposals[R]
    else:
        q["reference"]["later"]["span"] = [0, 3]
    assert fs.resolve(inputs, F, m, o, cells=cells) is None


@pytest.mark.parametrize(
    "counter",
    [
        [],
        ["Page 1 of 1"],
        ["sheet 2 of 2"],
        ["Copy Page 1 of 2"],
        ["Page 1 of 2", "Sheet 2 of 2"],
        ["Page 1 of 2"] * 2,
    ],
)
def test_ordinal_is_exact_and_unique(counter):
    p = dict(page_index=0, n_pages=2)
    lines = {i: SimpleNamespace(text=t) for i, t in enumerate(counter)}
    assert fs._counter(p, lines) is None


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("split", "validation"),
        ("annotation_lane", "sparse_review"),
        ("annotation_eligible", False),
        ("shipment_boundaries", ["held"]),
        ("split_group_id", "other"),
        ("owner", list(R)),
        ("annotation_holds", ["exposed"]),
        ("transfer_approved", True),
        ("training_approved", True),
    ],
)
def test_detached_or_restricted_sibling_is_fatal(monkeypatch, tmp_path, name, bad):
    inputs, m, o, cells, _, _ = _case(monkeypatch, tmp_path)
    inputs.s.members[R][name] = bad
    with pytest.raises(ValueError):
        fs.resolve(inputs, F, m, o, cells=cells)


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("ordinal", 0),
        ("span", [1, 6]),
        ("native_sha256", "wrong"),
        ("pair_call_id", 3),
        ("bill_region", "c2"),
        ("page_index", 0),
    ],
)
def test_reviewer_rejects_altered_citations(monkeypatch, tmp_path, field, replacement):
    inputs, m, o, cells, _, _ = _case(monkeypatch, tmp_path)
    proof = fs.resolve(inputs, F, m, o, cells=cells)
    proof["evidence"]["sequence"][1][field] = replacement
    with pytest.raises(ValueError):
        fs.validate(inputs, F, m, o, cells, proof)


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("resolved_role", "cover_bl"),
        ("transfer_approved", True),
        ("identity_certified", True),
        ("remove_blocks", ["page_role_evidence", "mis_staged_page"]),
        ("conflicts", []),
    ],
)
def test_no_conditional_authority_or_blanket_removal(monkeypatch, tmp_path, field, replacement):
    inputs, m, o, cells, _, _ = _case(monkeypatch, tmp_path)
    proof = fs.resolve(inputs, F, m, o, cells=cells)
    proof[field] = replacement
    with pytest.raises(ValueError):
        fs.validate(inputs, F, m, o, cells, proof)
    with pytest.raises(ValueError):
        writer.function(inputs.s.proposals[F], o, proof)


def test_pdf_confirmation_cannot_override_entry_conflict(monkeypatch, tmp_path):
    inputs, m, o, cells, _, _ = _case(monkeypatch, tmp_path)
    m["typography"]["lines"][1]["pdf_status"] = "exact_sequence"
    counter = o["local"]["owners"]["spans"][1]
    counter["reasons"] = ["unresolved_reader"]
    proof = fs.resolve(inputs, F, m, o, cells=cells)
    fs.validate(inputs, F, m, o, cells, proof)
    counter["reasons"] = ["competing_entry"]
    assert fs.resolve(inputs, F, m, o, cells=cells) is None
    with pytest.raises(ValueError):
        fs.validate(inputs, F, m, o, cells, proof)


def test_original_and_adjudicated_read_are_individually_bound(monkeypatch, tmp_path):
    inputs, m, o, cells, _, _ = _case(monkeypatch, tmp_path)
    r = inputs.s.checks[F]
    r["decisions"] = None
    with pytest.raises(ValueError):
        fs.resolve(inputs, F, m, o, cells=cells)
    m["comparison_derivation"] = dict(
        reason="same_whole_line_abstained_twice",
        original_review_sha256=sha(encode(r)),
        training_approved=False,
    )
    proof = fs.resolve(inputs, F, m, o, cells=cells)
    fs.validate(inputs, F, m, o, cells, proof)
    m["comparison_derivation"]["original_review_sha256"] = "wrong"
    with pytest.raises(ValueError):
        fs.resolve(inputs, F, m, o, cells=cells)
