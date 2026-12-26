"""Offline synthetic checks. No real artifacts, ledger, or calls."""

from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import pytest
from test_r38_packet import _EQUIPMENT, _VALUE, _packet, _seal

from document_ocr.label_schemas.mpci_bill_of_lading import iso6346_expected_check_digit
from scripts.r38_refine import verified_packet as vp
from scripts.r38_refine import verified_packet_history as vh
from scripts.r38_supervision.store import PARENT, address, encode, sha

_FACE, _RID = ("file", 7), ("file", 8)
_BODY = "TSTU987654"
_SECOND = _BODY + str(iso6346_expected_check_digit(_BODY))
_SEAL = "FICTIVE-SL"


def _claims():
    return {
        _VALUE: [vh.Claim(_FACE, "bill", None, "billOfLadingNumber", "r27", True)],
        _EQUIPMENT: [vh.Claim(_FACE, "equipment", 0, "unit.0", "r27", True)],
        _SEAL: [vh.Claim(_FACE, "seal", 0, "seal.0", "r27", True)],
    }


def _case(monkeypatch, roles="FRL"):
    args = _packet(roles)
    doc, proposals, pairs, native = args
    refs = {}
    selected = {}
    groups = {}
    for j, p in enumerate(proposals):
        k = vp._origin(p)
        p["attempts"] = [
            dict(
                call_id=100 + j,
                training_approved=False,
                status="answered",
                binding=dict(
                    sha256=k[0], page_index=k[1], selection=PARENT, raster=p["raster_sha256"]
                ),
            )
        ]
        refs[k] = p["native_ref"]
        selected[k] = dict(group_id="selection")
        groups[k] = p["split_binding"]
    native[_RID]["ocr_lines"][3]["text"] = _SEAL
    db = SimpleNamespace(get=native.__getitem__, pages=refs, selected=selected)
    plan = SimpleNamespace(
        pages=set(native),
        guard=lambda k: None,
        corpus=SimpleNamespace(db=db, groups=groups),
        authority={
            k: dict(**g, annotation_eligible=True, transfer_approved=False)
            for k, g in groups.items()
        },
    )
    claims = _claims()

    def load(faces):
        assert faces == {_FACE: "selection"}
        return claims

    monkeypatch.setattr(vh, "load", load)

    def run(*, docs=True):
        _seal(*args)
        return vp.analyze(
            plan,
            {vp._origin(p): p for p in proposals},
            {address(r["binding"]): r for r in pairs},
            docs={doc["pdf_id"]: doc} if docs else None,
        )

    return args, plan, claims, run


def test_native_exact_offsets_and_independent_masks(monkeypatch):
    args, _, _, run = _case(monkeypatch)
    pages, counts = run()
    assert counts["cover_exclusive_terms_hits"] == 1
    assert counts["rider_proposed"] == counts["row_proposed"] == 1
    assert pages[_RID]["bill"]["page"] == [
        dict(native_idx=1, start=4, end=4 + len(_VALUE), entered=True, record_index=None)
    ]
    (row,) = pages[_RID]["rows"]
    assert row["record_index"] == row["unit_index"] == 0 and row["candidate"]
    assert row["record_mask"] == row["mask"] == "proposed"
    assert pages[_RID]["repeats"][0]["candidate"] and not pages[_RID]["additional_rows"]
    assert pages[_RID]["repeats"][0]["previous"] == list(_FACE)
    terms = pages["file", 9]["bill"]
    assert terms["visibility"] and not terms["candidate"] and "terms" in terms["reasons"]
    for item in pages.values():
        assert item["loss_mask"] is item["training_approved"] is item["reuse_approved"] is False
        assert item["continuation_mask"] == "unresolved"
        assert all(t not in encode(item).decode() for t in (_EQUIPMENT, _VALUE, _SEAL))
    pristine = deepcopy(args)
    monkeypatch.setattr(vp.documents, "assemble", lambda *a: [args[0]])
    assert (pages, counts) == run(docs=False) and args == pristine
    assert vp in vp.modules() and vh in vp.modules()


def test_multiple_ordinal_paths_and_overlapping_owner_veto(monkeypatch):
    _, _, claims, run = _case(monkeypatch)
    claims[_VALUE].append(vh.Claim(_FACE, "seal", 0, "other", "r27", True))
    pages, counts = run()
    assert "cover_exclusive_covers" not in counts
    b = pages[_RID]["bill"]
    assert b["visibility"] and not b["candidate"] and "competing_owner_or_path" in b["reasons"]
    assert not pages[_RID]["rows"][0]["candidate"]


def test_bill_number_elsewhere_does_not_override_disagreeing_cited_field(monkeypatch):
    (_, _, _, native), _, claims, run = _case(monkeypatch)
    other = "OTHER-REFERENCE"
    native[_FACE]["ocr_lines"][3]["text"] = other
    claims[other] = claims.pop(_VALUE)
    pages, _ = run()
    b = pages[_FACE]["bill"]
    assert b["visibility"] and not b["candidate"] and "different_bill_citation" in b["reasons"]


def test_cover_exclusion_controls_do_not_derive_from_rider_observations():
    other = ("other", 1)
    members = {
        _FACE: dict(owner=_FACE, role="F"),
        _RID: dict(owner=_FACE, role="R"),
        other: dict(owner=("other", 0), role="R"),
    }
    hits = {_VALUE: set(members)}
    for include_face in (False, True):
        totals = Counter()
        if include_face:
            members["other", 0] = dict(owner=("other", 0), role="F")
            hits[_VALUE].add(("other", 0))
        vp._bill_controls(members, {_FACE: {_VALUE: []}}, hits, _claims(), totals)
        assert totals["raw_other_rider_trials"] == totals["raw_other_rider_hits"] == 1
        assert totals["cover_exclusive_other_rider_trials"] == int(not include_face)
        assert totals["cover_exclusive_other_rider_hits"] == int(not include_face)


@pytest.mark.parametrize("where", ["foreign", "crossed", "multiple", "missing", "unsupported"])
def test_independent_associations_and_conflicts(monkeypatch, where):
    (_, proposals, _, native), _, claims, run = _case(monkeypatch)
    if where == "missing":
        native[_RID]["ocr_lines"][3]["text"] = "ß" + _SEAL
    elif where == "unsupported":
        claims[_SEAL][0] = claims[_SEAL][0]._replace(supported=False)
    elif where == "crossed":
        p = proposals[1]
        p["cargo_logical_records"][0]["line_ids"] = [2]
        p["cargo_logical_records"].append(
            dict(record_type="goods_item", line_ids=[3], continuation="none")
        )
        p["masks"]["cargo_logical_records"].append("proposed")
    else:
        claims["SIMULATED"] = [vh.Claim(_FACE, "seal", 1, "seal.1", "r27", True)]
        native[_RID]["ocr_lines"][3]["text"] += " SIMULATED"
        if where == "multiple":
            native[_RID]["ocr_lines"][2]["text"] += " / " + _SECOND
            claims[_SECOND] = [vh.Claim(_FACE, "equipment", 1, "unit.1", "r27", True)]
    pages, counts = run()
    rows = pages[_RID]["rows"]
    assert not counts["row_proposed"] and not counts["row_candidates"]
    if where == "missing":
        assert not rows
    elif where == "unsupported":
        assert "unsupported_historical_path" in rows[0]["reasons"]
    elif where == "crossed":
        assert rows[0]["record_index"] is None and "no_shared_record" in rows[0]["reasons"]
    elif where == "multiple":
        assert counts["swapped_same_record"] == counts["swapped_trials"] == 2
        assert counts["swapped_one_unit"] == counts["same_unit_one_unit"] == 0
        assert all("multiple_units" in r["reasons"] for r in rows)
    else:
        assert "foreign_seal_in_record" in rows[0]["reasons"]


@pytest.mark.parametrize("field", ["role", "line", "record", "type", "unpaired", "conflict"])
def test_candidate_does_not_override_packet_or_reader_masks(monkeypatch, field):
    (_, p, pairs, native), _, _, run = _case(monkeypatch)
    native[_FACE]["ocr_lines"][2]["text"] = _SECOND
    if field == "line":
        p[1]["regions"][1]["ownership_confidence_mask"]["2"] = "unresolved"
    elif field == "record":
        p[1]["masks"]["cargo_logical_records"][0] = "unresolved"
    elif field == "type":
        p[1]["cargo_logical_records"][0]["record_type"] = "goods_item"
    elif field == "unpaired":
        del p[1]["sequence_check"]
        pairs.pop(0)
    elif field == "conflict":
        pairs[0]["parsed"]["relationship"] = "repeat"
    else:
        pairs[0]["parsed"]["page_role"] = "hybrid_rider"
    pages, counts = run()
    sheet = pages[_RID]
    assert not counts["row_proposed"] and not sheet["repeats"]
    assert sheet["bill"]["visibility"]
    if field == "conflict":
        assert not counts["rider_candidate"] and not sheet["additional_rows"]
    else:
        assert sheet["rows"][0]["candidate"] and sheet["additional_rows"] == [0]
        assert counts["additional_records"] == 1
        if field in ("unpaired", "role"):
            assert sheet["bill"]["mask"] == "unresolved"


@pytest.mark.parametrize(
    "fault", ["digest", "unpaid", "pending", "wrong", "missing", "withheld", "denied"]
)
def test_closed_scope_and_native_binding(monkeypatch, fault):
    (_, p, _, native), plan, _, run = _case(monkeypatch)
    if fault == "digest":
        altered = deepcopy(native)
        altered[_RID]["ocr_lines"][1]["text"] = "wrong"
        plan.corpus.db.get = altered.__getitem__
    elif fault == "unpaid":
        p[1]["attempts"] = []
    elif fault == "pending":
        p[1]["attempts"][0]["status"] = "pending"
    elif fault == "wrong":
        p[1]["attempts"][0]["binding"]["page_index"] = 7
    elif fault == "missing":
        del p[1]["sequence_check"]
    elif fault == "denied":
        plan.authority[_RID]["annotation_eligible"] = False
    elif fault == "withheld":
        plan.authority[_RID]["split"] = "val"
    with pytest.raises(ValueError):
        run()


def test_matching_keeps_case_punctuation_boundaries_and_exact_iso_content():
    trie = vp._trie([_VALUE, _EQUIPMENT, _SEAL])
    line = f"★ {_VALUE} - {_EQUIPMENT}/{_SECOND} {_VALUE.lower()} {_VALUE}9"
    result = list(vp._matches(line, trie))
    assert Counter(t for t, i, j in result) == {_VALUE: 1, _EQUIPMENT: 1, _SECOND: 1}
    assert all(line[i:j] == t for t, i, j in result)
    bad = _EQUIPMENT[:-1] + str((int(_EQUIPMENT[-1]) + 1) % 10)
    assert not vp._iso(bad) and not vp._iso("²" * 11)


def test_partial_predecessor_cannot_establish_first_occurrence(monkeypatch):
    (doc, p, pairs, native), _, _, run = _case(monkeypatch, roles="FRR")
    native[_FACE]["ocr_lines"][2]["text"] = _SECOND
    native["file", 9]["ocr_lines"][3]["text"] = _SEAL
    doc["pages"][1].update(proposal_sha256=None, controls={}, stage_status="unrequested")
    doc["n_proposals"] -= 1
    p.pop(1)
    pairs.pop(0)
    pages, counts = run()
    later = pages["file", 9]
    assert not later["earlier_body_observed"] and not later["additional_rows"]
    assert later["rows"][0]["candidate"] and counts["additional_records"] == 0


def test_history_scope_controls_and_exact_unedited_values(monkeypatch, tmp_path):
    row = dict(
        sha256="file",
        version="r34_anonymized",
        split="train",
        group_id="g",
        training_approved=False,
        loss_mask=False,
    )
    src = dict(row, starts=[7], proof=dict(r27_line=2), source_document_id="a")
    target = dict(
        billOfLadingNumber=_VALUE,
        containerInformation=[dict(equipmentIdentifier=_EQUIPMENT, sealNumbers=[_SEAL])],
    )
    wire = b"unselected\n" + encode(dict(documentId="a", target=target))
    path = tmp_path / "before.jsonl"
    path.write_bytes(wire)
    meta = dict(use="review_after_blind_read_only", files={})
    monkeypatch.setattr(vh.controls, "HISTORY_PIN", sha(encode(meta)))
    monkeypatch.setattr(vh.history, "BEFORE", path)
    monkeypatch.setitem(vh.history.PINS, path, sha(wire))
    monkeypatch.setattr(vh.store, "manifest", lambda *a: meta)
    fields = [
        dict(
            row,
            path="billOfLadingNumber",
            kind="bill",
            proposed_start=7,
            status="proposal",
            reasons=[],
            corroborated_control=True,
        )
    ]
    monkeypatch.setattr(
        vh.store, "table", lambda _d, n, _f: [src] if n == "sources.jsonl" else fields
    )
    assert not vh.load({})
    result = vh.load({_FACE: "g"})
    assert result[_VALUE][0].version == "r27" and result[_VALUE][0].supported
    assert result[_EQUIPMENT][0].unit == result[_SEAL][0].unit == 0
    assert not result[_SEAL][0].supported
    src["starts"] = [7, 10]
    assert not vh.load({_FACE: "g"})
    src["starts"] = [7]
    with pytest.raises(ValueError, match="outside selected"):
        vh.load({_FACE: "other"})
    path.write_bytes(wire + b"extra\n")
    with pytest.raises(ValueError, match="truncated history"):
        vh.load({_FACE: "g"})


def test_exact_silver_line_identity_and_version(monkeypatch, tmp_path):
    path = tmp_path / "r34v2_silver_labels.jsonl"
    line = encode(
        dict(
            pdf_id="pdf_file",
            source_document_id="pdf_file",
            parse_ok=True,
            loop_stopped=False,
            target=dict(billOfLadingNumber=_VALUE),
        )
    )
    path.write_bytes(line)
    ref = dict(file=str(path), line=1, line_sha256=sha(line), file_sha256=sha(line))
    row = dict(
        version="r34v2_silver",
        legacy_grade="r34v2_silver",
        source_document_id="pdf_file",
        staged_sha256="file",
        target_ref=ref,
    )
    assert list(vh._targets({"original": row})) == [("original", dict(billOfLadingNumber=_VALUE))]
    ref["line_sha256"] = "changed"
    with pytest.raises(ValueError, match="silver target"):
        list(vh._targets({"original": row}))
