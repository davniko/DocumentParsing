"""Synthetic, fully cited packet examples. No corpus files or network required."""

from copy import deepcopy

import pytest

from document_ocr.label_schemas.mpci_bill_of_lading import iso6346_expected_check_digit
from scripts.r38_refine.packet import analyze
from scripts.r38_supervision.store import PARENT, encode, sha

_BODY = "TSTU123456"
_EQUIPMENT = _BODY + str(iso6346_expected_check_digit(_BODY))
_VALUE = "REFERENCE-X"


def _region(name, role, clerk=(), mixed=()):
    return dict(
        id=name,
        semantic_role=role,
        clerk_line_ids=list(clerk),
        static_line_ids=[],
        unresolved_line_ids=[],
        mixed_line_ids=list(mixed),
        mixed_line_splits=[
            dict(
                line_id=i,
                static_text="BL:",
                clerk_text=_VALUE,
                static_span=[0, 3],
                clerk_span=[4, 4 + len(_VALUE)],
            )
            for i in mixed
        ],
        ownership_confidence_mask={str(i): "proposed" for i in (*clerk, *mixed)},
    )


def _seal(doc, proposals, pairs, native):
    pair_rows = iter(pairs)
    for p in proposals:
        j = p["page_index"]
        m = doc["pages"][j]
        if j and "sequence_check" in p:
            pair = next(pair_rows)
            p["sequence_check"].update(call_id=pair["call_id"], evidence_sha256=sha(encode(pair)))
        key = p["source_sha256"], p["source_page_index"]
        m["native_record_sha256"] = p["native_ref"]["record_sha256"] = sha(encode(native[key]))
        m["proposal_sha256"] = p["proposal_sha256"] = sha(
            encode({k: v for k, v in p.items() if k != "proposal_sha256"})
        )


def _packet(
    roles="FR",
    *,
    disposition="development",
    use="bill",
    exposed=False,
    equipment=_EQUIPMENT,
    identical=False,
):
    """Source starts at physical page 7. 'S' is withheld legal artwork."""
    split = dict(
        disposition=disposition,
        development_eligible=disposition == "development",
        training_approved=False,
        split_group_id="g",
        isolation_group_id="u",
        owner=["file", 7],
        use=use,
        split="train",
    )
    doc = dict(
        **split,
        pdf_id="file.7",
        source_sha256="file",
        pages=[],
        review_reasons=[],
        n_occurrences=len(roles),
        n_primary=len(roles) - roles.count("S"),
        n_proposals=len(roles) - roles.count("S"),
        sequence_observed=True,
    )
    native, proposals, pairs = {}, [], []
    for j, role in enumerate(roles):
        i = 7 + j
        member = dict(
            source_sha256="file",
            source_page_index=i,
            page_index=j,
            role="L" if role == "S" else role,
            artwork="primary",
            controls={},
        )
        doc["pages"].append(member)
        if role == "S":
            member.update(artwork="reserved", stage_status="sequence_only", proposal_sha256=None)
            continue
        local = {"F": "cover_bl", "R": "continuation_rider", "L": "legal_terms"}[role]
        raster = f"raster-{j}"
        base = dict(
            source_sha256="file",
            source_page_index=i,
            page_index=j,
            pdf_id="file.7",
            n_pages=len(roles),
            role=role,
            raster_sha256=raster,
            training_approved=False,
            split="train",
            use=use,
        )
        ref = dict(
            sha256="file", page_index=i, logical_index=j, pdf_id="file.7", raster_sha256=raster
        )
        entry = "BL: " + _VALUE
        lines = ["", entry]
        region = _region("A", "bl_number", mixed=[1])
        surfaces = [region]
        records = []
        if role != "L":
            lines.extend([equipment, "payload-" + str(0 if identical else j)])
            surfaces.append(_region("B", "cargo_canvas", clerk=[2, 3]))
            direction = "to_next" if not j else ("from_previous" if j == len(roles) - 1 else "both")
            records.append(
                dict(record_type="container_row", line_ids=[2, 3], continuation=direction)
            )
        native["file", i] = dict(
            **base, ocr_lines=[dict(native_idx=k, text=t) for k, t in enumerate(lines)]
        )
        member.update(
            raster_sha256=raster,
            stage_status="needs_review",
            controls=dict(page_role=dict(value=local, line_ids=[1], mask="proposed")),
        )
        p = dict(
            **base,
            native_ref=ref,
            stratum="exposed" if exposed else "comparison",
            split_binding=dict(**split, role=role, sha256="file", page_index=i),
            reader_errors=[],
            stage_status="needs_review",
            page_role=local,
            reader_evidence=dict(page_role=dict(observation="Observation", line_ids=[1])),
            regions=surfaces,
            cargo_logical_records=records,
            unresolved_record_line_ids=[],
            masks=dict(
                cargo_logical_records=["proposed"] * len(records),
                controls=dict(page_role="proposed"),
            ),
        )
        proposals.append(p)
        if j:
            p["sequence_check"] = {}
            repeated = dict(
                kind="bill",
                text=_VALUE,
                first_id=1,
                later_id=1,
                first_span=[4, len(entry)],
                later_span=[4, len(entry)],
            )
            data = dict(
                page_role=local,
                same_shipment=True,
                first_line_ids=[1],
                later_line_ids=[1],
                observation="Comparison",
                repeated_reference=repeated,
                relationship="other" if role == "L" else "continuation",
            )
            binding = dict(
                first_page=["file", 7, "raster-0"],
                sha256="file",
                page_index=i,
                raster=raster,
                selection=PARENT,
                attempt=4,
                task="recheck",
            )
            pairs.append(
                dict(
                    binding=binding,
                    call_id=j,
                    errors=[],
                    status="answered",
                    training_approved=False,
                    parsed=data,
                    diagnostics=dict(exact_reference=True),
                )
            )
    args = doc, proposals, pairs, native
    _seal(*args)
    return args


def _run(args):
    return analyze(*args[:3], native_pages=args[3])


def test_native_replay_only_returns_citations_and_reciprocal_record_proposals():
    args = _packet("FRR")
    pristine = deepcopy(args)
    out = _run(args)
    assert args == pristine and out == _run(args)
    assert out["sequence_supported"] and not out["identity_certified"]
    assert not out["training_approved"]
    assert [p["source_page_index"] for p in out["pages"]] == [7, 8, 9]
    assert out["pages"][1]["reference"]["first"]["full_entry"]
    assert out["pages"][1]["identity_support"] == "bill_field_match"
    assert out["pages"][1]["bill_field_citations"] == [
        dict(region_id="A", line_id=1, span=[4, 4 + len(_VALUE)])
    ]
    assert [(x["source"], x["target"], x["status"]) for x in out["record_links"]] == [
        ([0, 0], [1, 0], "proposed"),
        ([1, 0], [2, 0], "proposed"),
    ]
    assert out["unresolved_endpoints"] == []
    for text in (_EQUIPMENT, _VALUE, "payload-", "Comparison", "Observation"):
        assert text not in encode(out).decode()
    receipt = analyze(*args[:3])
    assert receipt["restrictions"] == ["receipts_only"]
    assert not receipt["record_links"] and not receipt["sequence_supported"]
    assert receipt["pages"][1]["identity_support"] == "receipt_only"


@pytest.mark.parametrize("change", ["duplicate", "same", "checksum", "goods", "mask", "one_sided"])
def test_same_bill_and_record_directions_alone_never_join_rows(change):
    wrong = _BODY + str((int(_EQUIPMENT[-1]) + 1) % 10)
    args = _packet(
        equipment=wrong if change == "checksum" else _EQUIPMENT, identical=change == "same"
    )
    _, proposals, _, native = args
    p = proposals[1]
    if change == "duplicate":
        native["file", 8]["ocr_lines"][3]["text"] = "Repeated " + _EQUIPMENT
    elif change == "goods":
        p["cargo_logical_records"][0]["record_type"] = "goods_item"
    elif change == "mask":
        p["regions"][1]["ownership_confidence_mask"]["2"] = "unresolved"
    elif change == "one_sided":
        p["cargo_logical_records"][0]["continuation"] = "none"
    _seal(*args)
    out = _run(args)
    assert out["sequence_supported"] is (change != "same")
    assert out["record_links"] == []
    assert len(out["unresolved_endpoints"]) == (1 if change == "one_sided" else 2)
    assert out["records_claiming_none"] == (1 if change == "one_sided" else 0)


def test_changed_page_number_cannot_turn_copy_into_continuation():
    args = _packet(identical=True)
    _, proposals, _, native = args
    native["file", 8]["ocr_lines"].append(dict(native_idx=4, text="Page 2"))
    proposals[1]["regions"].append(_region("P", "page_number", clerk=[4]))
    _seal(*args)
    out = _run(args)
    assert "no_distinct_body_entry" in out["pages"][1]["reasons"]
    assert not out["record_links"] and not out["sequence_supported"]


def test_external_rider_has_role_evidence_but_no_assumed_adjacent_records():
    args = _packet()
    doc, proposals, pairs, native = args
    native["annex", 0] = native.pop(("file", 8))
    for row in (doc["pages"][1], proposals[1], native["annex", 0]):
        row.update(source_sha256="annex", source_page_index=0)
    for row in (proposals[1]["split_binding"], proposals[1]["native_ref"], pairs[0]["binding"]):
        row.update(sha256="annex", page_index=0)
    _seal(*args)
    out = _run(args)
    assert out["sequence_supported"] and not out["record_links"]
    assert out["pages"][1]["source_page_index"] == 0


@pytest.mark.parametrize("failure", ["failed", "missing", "uncited", "cover"])
def test_rejected_missing_or_uncited_comparison_is_not_a_positive_match(failure):
    args = _packet()
    doc, proposals, pairs, _ = args
    if failure == "failed":
        pairs[0].update(parsed=None, diagnostics={}, errors=["rejected"])
    elif failure == "missing":
        del proposals[1]["sequence_check"]
        pairs.clear()
    elif failure == "uncited":
        proposals[1]["reader_evidence"]["page_role"]["line_ids"] = []
        doc["pages"][1]["controls"]["page_role"]["line_ids"] = []
    else:
        proposals[0].update(
            reader_errors=["timeout"],
            reader_evidence=None,
            regions=None,
            stage_status="reader_failed",
            page_role=None,
            cargo_logical_records=None,
            unresolved_record_line_ids=None,
        )
        doc["pages"][0].update(stage_status="reader_failed", controls={})
    _seal(*args)
    out = _run(args)
    assert not out["sequence_supported"] and not out["record_links"]
    assert None in out["page_role_sequence"]


def test_direction_unknown_and_unassigned_lines_are_preserved():
    args = _packet()
    p = args[1][1]
    p["cargo_logical_records"][0].update(continuation=None, line_ids=[2])
    p["masks"]["cargo_logical_records"][0] = "unresolved"
    p["unresolved_record_line_ids"] = [3]
    _seal(*args)
    out = _run(args)
    assert out["unresolved_record_lines"] == [dict(page_index=1, line_ids=[3])]
    assert [r["reason"] for r in out["unresolved_endpoints"]] == [
        "no_reciprocal_endpoint",
        "direction_unknown",
    ]


@pytest.mark.parametrize(
    ("params", "limit"),
    [
        (dict(disposition="boundary_review"), "disposition:boundary_review"),
        (dict(exposed=True), "exposed"),
        (dict(use="local"), "restricted_use:local"),
        (dict(use="fixed"), "restricted_use:fixed"),
        (dict(roles="FRS"), "sequence_only"),
    ],
)
def test_restricted_packets_keep_local_citations_without_sequence_release(params, limit):
    out = _run(_packet(**params))
    assert limit in out["restrictions"]
    assert out["pages"][1]["reference"]["later"]["line_id"] == 1
    assert not out["record_links"] and not out["sequence_supported"]
    if out["use"] != "bill":
        assert out["page_role_sequence"] is None
    if limit == "sequence_only":
        assert out["pages"][2]["page_role"] is None


def test_partial_reads_do_not_fill_missing_pages():
    args = _packet("FRR")
    doc, proposals, pairs, _ = args
    doc["pages"][2].update(proposal_sha256=None, controls={}, stage_status="unrequested")
    doc["n_proposals"] -= 1
    proposals.pop()
    pairs.pop()
    out = _run(args)
    assert out["restrictions"] == ["partial_reads"]
    assert not out["record_links"] and out["pages"][2]["reasons"][0] == "unrequested"
    assert out["pages"][1]["page_role"] == "continuation_rider"


def test_generic_terms_have_role_without_identity_and_never_bridge_records():
    args = _packet("FLR")
    pair = args[2][0]
    pair["parsed"].update(repeated_reference=None, same_shipment=None)
    pair["diagnostics"]["exact_reference"] = False
    _seal(*args)
    out = _run(args)
    assert out["sequence_supported"] and out["pages"][1]["identity_support"] == "unresolved"
    assert out["pages"][1]["page_role"] == "legal_terms" and not out["record_links"]


@pytest.mark.parametrize(
    ("role", "relationship", "expected"),
    [
        ("hybrid_rider", "continuation", "rider_subtype_disputed"),
        ("cover_bl", "repeat", "conflict"),
        ("legal_terms", "other", "conflict"),
    ],
)
def test_unsupported_subtype_or_repeat_never_becomes_a_rider(role, relationship, expected):
    args = _packet()
    args[2][0]["parsed"].update(page_role=role, relationship=relationship)
    _seal(*args)
    out = _run(args)
    assert out["pages"][1]["role_support"] == expected
    assert out["page_role_sequence"][1] is None
    assert not out["record_links"] and not out["sequence_supported"]


def test_competing_bill_evidence_overrides_positive_pair_claim():
    args = _packet()
    _, proposals, _, native = args
    # A second typed number conflicts with the exact reference cited by both reads.
    native["file", 8]["ocr_lines"].append(dict(native_idx=4, text="REFERENCE-Y"))
    proposals[1]["regions"].append(_region("C", "bl_number", clerk=[4]))
    _seal(*args)
    out = _run(args)
    assert "competing_bill_values" in out["restrictions"]
    assert out["pages"][1]["identity_support"] == "conflict"
    assert not out["record_links"] and not out["sequence_supported"]


@pytest.mark.parametrize(
    "case",
    [
        "blank",
        "duplicate",
        "span",
        "mixed",
        "role",
        "proposal",
        "raster",
        "native",
        "pair",
        "cross_owner",
        "wrong_order",
        "missing_native",
        "missing_receipt",
        "cross_split",
        "cargo",
    ],
)
def test_tampering_is_not_treated_as_an_abstention(case):
    args = _packet("FRR")
    doc, proposals, pairs, native = args
    p = proposals[1]
    pair = pairs[0]
    if case == "blank":
        pair["parsed"]["later_line_ids"] = [0, 1]
    elif case == "duplicate":
        pair["parsed"]["first_line_ids"] = [1, 1]
    elif case == "span":
        pair["parsed"]["repeated_reference"]["first_span"] = [3, 3 + len(_VALUE)]
    elif case == "mixed":
        p["regions"][0]["mixed_line_splits"][0]["clerk_span"][0] += 1
    elif case == "role":
        doc["pages"][1]["controls"]["page_role"]["value"] = "cover_bl"
    elif case == "raster":
        pair["binding"]["first_page"][2] = "foreign"
    elif case == "cross_owner":
        p["split_binding"]["owner"] = ["file", 0]
    elif case == "cross_split":
        p["split_binding"]["split_group_id"] = "other"
    elif case == "cargo":
        p["cargo_logical_records"][0]["line_ids"].append(1)
    _seal(*args)
    if case == "proposal":
        p["stratum"] = "changed"
    elif case == "pair":
        pair["parsed"]["relationship"] = "other"
    elif case == "native":
        native["file", 8]["ocr_lines"][1]["text"] = "changed"
    elif case == "wrong_order":
        pairs.reverse()
    elif case == "missing_native":
        del native["file", 8]
    elif case == "missing_receipt":
        pairs.pop()
    with pytest.raises(ValueError):
        _run(args)
