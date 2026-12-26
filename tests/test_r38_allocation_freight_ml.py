"""Freight absence is independent of payment terms and generic cell kind."""

from copy import deepcopy

import pytest
from test_r38_allocation_absence import _payment, _terms
from test_r38_allocation_inventory import _local
from test_r38_layout_targets import put

from scripts.r38_refine import allocation_absence as strict_pass
from scripts.r38_refine import allocation_freight_ml as ml
from scripts.r38_refine import masks
from scripts.r38_supervision.store import encode


def _broad():
    args = _payment()
    r = args[0]["regions"][0]
    r["region_kind"] = "freight_table"
    args[1]["semantic"]["regions"][0]["first"]["region_kind"] = "freight_table"
    put(args[4]["regions"][0], region_kind="freight_table")
    return args


def _vote(args, *, strict=None, merged=None):
    if strict is None:
        strict = strict_pass.analyze(*args)
    if merged is None:
        merged = deepcopy(args[4])
    before = encode([args, strict, merged])
    v = ml.analyze(*args, strict=strict, merged=merged)
    assert before == encode([args, strict, merged])
    assert set(v) == {"accepted", "reason", "evidence"}
    assert b"redacted" not in encode(v)
    return v


def _neutral():
    return dict(tables=dict(freight=dict(start=None)), has_freight_table=None)


def test_joint_absence_keeps_broad_payment_kind_identifiable():
    args = _broad()
    assert strict_pass.analyze(*args)["has_freight_table"] is None
    v = _vote(args)
    assert v == dict(
        accepted=True,
        reason="paired_no_charge_schedule",
        evidence=dict(
            paired_cells=2,
            native_lines=4,
            line_ids=[0],
            payment_ids=["R01"],
            broad_payment_kind_ids=["R01"],
            blind_negative=False,
            visual_only_first=False,
        ),
    )
    assert ml in ml.modules()


def test_never_double_claim_prior_negatives():
    args = _payment()
    assert strict_pass.analyze(*args)["has_freight_table"] is False
    assert _vote(args)["reason"] == "already_observed"


def test_visual_only_negative_requires_affirmative_first_answer():
    args = _terms()
    args[0]["reader_evidence"]["has_freight_table"]["line_ids"] = []
    args[1]["semantic"]["refs"]["proof_spans"] = [{}]
    v = _vote(args)
    assert v["accepted"] and v["evidence"]["visual_only_first"]
    args[0]["has_freight_table"] = None
    assert not _vote(args)["accepted"]


def _charter(vertical):
    args = _broad()
    p, m, o, _, d, _, _, page = args
    r = p["regions"][1]
    r.update(
        static_line_ids=[2, 3],
        clerk_line_ids=[],
        semantic_role="freight_payable",
        region_kind="freight_table",
    )
    for reading in m["semantic"]["regions"][1]["first"], m["semantic"]["regions"][1]["second"]:
        reading.update(semantic_role="freight_payable", region_kind="freight_table")
    m["semantic"]["regions"][1]["second"].update(instance="distinct", peer="R01")
    m["semantic"]["spans"][3]["second"]["kind"] = "fixed"
    put(d["regions"][1], semantic_role="freight_payable", region_kind="freight_table")
    if vertical:
        box = [0.1, 0.7, 0.4, 1.0]
        o["screen"]["boxes"]["R02"] = box
        put(d["regions"][1], **dict(zip(masks.XY, box, strict=True)))
        for j, t in enumerate(page["ocr_lines"][2:]):
            t["box_deskewed"] = [11, 71 + j * 12, 32, 80 + j * 12]
    return args


@pytest.mark.parametrize("vertical", [False, True])
def test_two_stacked_payment_notes_are_distinct_from_parallel_columns(vertical):
    args = _charter(vertical)
    v = _vote(args)
    assert v["accepted"] is vertical
    if vertical:
        assert v["evidence"]["payment_ids"] == ["R01", "R02"]
    else:
        assert v["reason"] == "possible_charge_series"


@pytest.mark.parametrize(
    "damage",
    [
        "missing",
        "extra",
        "unknown",
        "tariff",
        "charge",
        "freight_totals",
        "conflict",
        "kind",
        "unlabelled_charge",
        "empty",
        "duplicate",
        "value_split",
        "pixel",
        "internal",
        "zero_column",
        "wrong_stamp",
        "no_false",
        "no_witness",
        "unknown_cite",
        "badge",
        "owner",
        "incomplete",
        "off_sheet",
        "hidden",
        "block",
        "quarantine",
        "masked",
        "unresolved",
        "moved",
        "targeted",
        "order",
        "prior_slot",
        "prior_control",
        "prior_proof",
        "unknown_sheet",
        "changed_role",
        "foreign",
        "tampered",
        "sparse",
        "hold",
        "absent_blank",
        "wrong_text_kind",
        "wrong_cell",
        "hidden_cell",
        "missing_blind",
        "invalid_blind",
        "blind_positive",
        "blind_extra",
        "blind_compound",
        "uncertain_blind",
        "blind_abstain",
        "invented_heading",
        "missing_receipt",
    ],
)
def test_negative_controls(damage):
    args = _broad()
    p, m, o, row, d, _, _, page = args
    r = p["regions"][0]
    sem = m["semantic"]
    q = sem["regions"][0]["second"]
    merged = deepcopy(d)
    strict = _neutral()
    if damage == "missing":
        q["instance"] = "fragment"
    if damage == "extra":
        q["instance"] = "artifact"
    if damage == "unknown":
        q["semantic_role"] = None
    if damage == "tariff":
        p["regions"][1]["semantic_role"] = "container_schedule_band"
        sem["regions"][1]["first"]["semantic_role"] = "container_schedule_band"
        sem["regions"][1]["second"].update(
            semantic_role="other_static_box", region_kind="freight_table"
        )
    if damage == "charge":
        q["semantic_role"] = "freight_charges"
    if damage == "freight_totals":
        q["semantic_role"] = "freight_totals"
    if damage == "conflict":
        q["semantic_role"] = "declared_value"
    if damage == "kind":
        q["instance"] = "compound"
    if damage == "unlabelled_charge":
        r["static_chrome_kind"] = "freight_col_hdrs"
    if damage == "empty":
        r["clerk_line_ids"], r["static_line_ids"] = [], [0, 1]
    if damage == "duplicate":
        sem["spans"].append(deepcopy(sem["spans"][1]))
    if damage == "value_split":
        r["unresolved_line_ids"], r["clerk_line_ids"] = [1], []
    if damage == "pixel":
        p["pixel_audit"]["table_evidence"]["freight"] = [{}]
    if damage == "internal":
        p["pixel_audit"]["internal_header_rules"]["freight"] = True
    if damage == "zero_column":
        p["freight_columns"] = None
    if damage == "wrong_stamp":
        p["masks"]["controls"]["has_freight_table"] = "withheld"
    if damage == "no_false":
        p["has_freight_table"] = True
    if damage == "no_witness":
        p["reader_evidence"]["has_freight_table"] = None
    if damage == "unknown_cite":
        p["reader_evidence"]["has_freight_table"]["line_ids"] = [9]
    if damage == "badge":
        put(merged["regions"][1], static_chrome_kind="freight_col_hdrs")
    if damage == "owner":
        sem["spans"][1]["second"]["region_id"] = "R02"
    if damage == "incomplete":
        o["screen"]["cardinality"]["unresolved_instances"] = ["R02"]
    if damage == "off_sheet":
        page["ocr_lines"][1]["box_deskewed"] = [45, 5, 50, 10]
    if damage == "hidden":
        m["rules"]["rectangles"].append(
            dict(
                box_px=[85, 15, 99, 65],
                native_centers=[],
                envelope_intersections=[],
                all_pdf_corroborated=False,
            )
        )
        o["local"]["rules"]["rectangles"].append(
            dict(
                index=0,
                edges={s: dict(coordinate_mask=True, status="paired_raster") for s in masks.SIDES},
            )
        )
    if damage == "block":
        _local(args, cells=dict(localized_objections=["compound"]), masked_role=False)
    if damage == "quarantine":
        _local(args, cells={}, erased_tracks=["freight"], masked_role=False)
    if damage == "masked":
        _local(args, cells={}, masked_role=True)
    if damage == "unresolved":
        p["diagnostics"]["conflicting_native_ids"] = [1]
    if damage == "moved":
        sem["spans"][3]["placement_status"] = "disputed"
    if damage == "targeted":
        m.update(targeted={"regions": []})
    if damage == "order":
        merged["region_order"].reverse()
    if damage == "prior_slot":
        put(merged["tables"]["freight"][0], used=True)
    if damage == "prior_control":
        put(merged["conditioning"], has_freight_table=False)
    if damage == "prior_proof":
        strict["tables"]["freight"]["start"] = 0
    if damage == "unknown_sheet":
        put(merged["conditioning"], page_role=None)
    if damage == "changed_role":
        sem["page_role"]["second"] = "legal_terms"
    if damage == "foreign":
        row["split"] = "val"
    if damage == "tampered":
        o["proposal_sha256"] = "9" * 64
    if damage == "sparse":
        p["stratum"] = "sparse_review"
    if damage == "hold":
        row["annotation_holds"] = ["scope"]
    if damage == "absent_blank":
        page["ocr_lines"][1]["text"] = " "
    if damage == "wrong_text_kind":
        sem["spans"][1]["second"]["kind"] = "fixed"
    if damage == "wrong_cell":
        sem["regions"][1]["first"]["semantic_role"] = "delivery_agent"
    if damage == "hidden_cell":
        merged["regions"][1] = merged["regions"][4]
    if "blind" in damage:
        claim = {"blind_positive": True, "blind_abstain": None}.get(damage, False)
        basis = {"blind_extra": "extra", "blind_compound": "compound"}.get(damage, "mixed")
        missing = {"missing_blind": [{}], "uncertain_blind": None}.get(damage, [])
        decision = dict(
            missing=missing,
            has_freight_table=claim,
            tables={n: dict(present=claim, groups=[]) for n in masks.TABLES},
            regions=[dict(basis=basis, id=r["id"]) for r in p["regions"]],
        )
        row["attribute_call_id"] = 84
        args[6] = dict(
            call_id=84, training_approved=False, binding=dict(row), errors=[], decisions=decision
        )
        if damage == "invalid_blind":
            args[6].update(errors=["invalid"], decisions=None)
    if damage == "invented_heading":
        put(merged["regions"][1], semantic_role="freight_charges")
    if damage == "missing_receipt":
        row["attribute_call_id"] = 94
    if damage in {
        "order",
        "foreign",
        "tampered",
        "sparse",
        "hold",
        "absent_blank",
        "wrong_cell",
        "unknown_cite",
        "missing_receipt",
    }:
        with pytest.raises(ValueError):
            _vote(args, strict=strict, merged=merged)
        return
    assert not _vote(args, strict=strict, merged=merged)["accepted"]


def test_mixed_payment_never_accepted_as_fixed_or_uncertain():
    args = _broad()
    p, m, _, _, d, _, _, page = args
    native = {i: t["box_deskewed"] for i, t in enumerate(page["ocr_lines"])}
    atoms = {s["native_idx"]: [s] for s in m["semantic"]["spans"]}
    base = p["regions"][0], d["regions"][0]["values"], [10, 10, 40, 70], atoms, native, []
    cell = dict(static_chrome_kind="caption_only", basis="mixed")
    assert ml._payment(*base, cell)
    assert not ml._payment(*base, dict(cell, basis="fixed"))
    assert not ml._payment(*base, dict(cell, static_chrome_kind=None))
    native[1] = native[0]
    assert not ml._payment(*base, cell)


@pytest.mark.parametrize(
    "detail",
    [
        "no_placement",
        "payment_chrome",
        "value_before",
        "repeated_payment",
        "two_captions",
        "parallel",
        "native_gap",
        "erased",
        "page_hold",
        "hidden_role",
        "receipt",
        "empty_kind",
        "entry_reject",
    ],
)
def test_additional_vetoes(detail):
    args = _charter(True)
    p, m, _, _, _, _, _, page = args
    if detail == "no_placement":
        m["semantic"]["spans"][1]["second"] = None
    if detail == "payment_chrome":
        p["regions"][0]["static_chrome_kind"] = "freight_col_hdrs"
    if detail == "value_before":
        page["ocr_lines"][1]["box_deskewed"] = [11, 11, 13, 13]
    if detail == "repeated_payment":
        p["regions"][1].update(static_line_ids=[2], clerk_line_ids=[3])
        m["semantic"]["spans"][3]["second"]["kind"] = "entry"
    if detail == "two_captions":
        page["ocr_lines"][3]["box_deskewed"] = [33, 83, 39, 92]
    if detail == "parallel":
        p["regions"][0]["orientation"] = "rotated_90"
    if detail == "native_gap":
        p["regions"][1]["table_columns_resolved"] = False
    if detail == "erased":
        _local(args, cells={}, erased=["R02"], masked_role=False)
    if detail == "page_hold":
        _local(args, cells={"page_objections": ["compound"]}, masked_role=False)
    if detail == "hidden_role":
        _local(args, cells={}, function=True, masked_role=False)
    if detail == "receipt":
        _local(args, cells={}, secondary={}, masked_role=False)
    if detail == "empty_kind":
        m["semantic"]["spans"][0]["first"]["mask"] = "withheld"
    if detail == "entry_reject":
        p["regions"][1]["mixed_line_ids"], p["regions"][1]["static_line_ids"] = [2], [3]
    assert not _vote(args, strict=_neutral())["accepted"]


def test_no_payment_cell_is_not_a_blanket_negative():
    args = _terms()
    p, m, _, _, _, _, _, _ = args
    p["reader_evidence"]["has_freight_table"]["line_ids"] = []
    assert _vote(args, strict=_neutral())["accepted"]
    m["semantic"]["regions"][0]["second"]["semantic_role"] = None
    assert not _vote(args, strict=_neutral())["accepted"]
