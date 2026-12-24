from __future__ import annotations

import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from document_ocr.hashing import canonical_json_sha256, sha256_bytes
from document_ocr.synthesis.evidence import single_item_link_error
from document_ocr.training.tasks import get_training_task

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from audit_r35_sft_batch import audit_shard
from build_r35_donor_free_dataset import R35_TASK_NAME, _normalize_clean_r35_record
from r37_acceptance import InvalidPages, Policy, assess_record, eligibility_receipt

TASK = get_training_task(R35_TASK_NAME)
A = "MSCU1234566"
B = "TGHU2345689"
RAW_TEXT = f"B/L NO: BL123\nDESCRIPTION OF GOODS: BOLTS\n{A} 8 CARTONS\n{B} 13 CARTONS"


def _record() -> dict[str, Any]:
    """Two printed containers and one consolidated cargo item."""
    return {
        "documentId": "attempt",
        "joinedRawText": "stale text",
        "joinedRawTextSha256": "stale hash",
        "pages": [
            {
                "index": 0,
                "height": 1000,
                "width": 1000,
                "regions": [
                    {"index": i, "text": text, "score": 0.99, "box": [0, i * 20, 200, i * 20 + 15]}
                    for i, text in enumerate(RAW_TEXT.splitlines())
                ],
            }
        ],
        "target": {
            "negotiability": None,
            "billOfLadingNumber": "BL123",
            "containerInformation": [{"equipmentIdentifier": A}, {"equipmentIdentifier": B}],
            "goodsItemDetails": [
                {
                    "description": "BOLTS",
                    "splitGoodsPlacement": [
                        {"equipmentIdentifier": A, "packageQuantity": 8},
                        {"equipmentIdentifier": B, "packageQuantity": 13},
                    ],
                }
            ],
        },
    }


def _assemble(
    raw: dict[str, Any], *, policy: Policy = Policy.CURRENT
) -> tuple[dict[str, Any] | None, str | None]:
    return _normalize_clean_r35_record(
        raw,
        split="sft_train",
        shard_name="shard",
        r35_task=TASK,
        policy=policy,
    )


@pytest.mark.parametrize(
    ("case", "error"),
    [("drop_last", "missing_link"), ("drop_all", "missing_link"), ("repeat", "duplicate_link")],
)
def test_current_rejects_link_errors_accepted_by_archive(case: str, error: str) -> None:
    raw = _record()
    item = raw["target"]["goodsItemDetails"][0]
    links = item["splitGoodsPlacement"]
    if case == "drop_last":
        links.pop()
    elif case == "drop_all":
        del item["splitGoodsPlacement"]
    else:
        links[1]["equipmentIdentifier"] = A  # Also omits B. Duplicate takes precedence.
    original = deepcopy(raw)
    assert single_item_link_error(raw["target"]) == error
    rejection = assess_record(raw, TASK)
    assert rejection.record is rejection.leaf_checks is None
    assert rejection.reason == f"allocation:{error}"
    assert _assemble(raw) == (None, rejection.reason)
    archived = assess_record(raw, TASK, policy=Policy.ARCHIVED)
    published, reason = _assemble(raw, policy=Policy.ARCHIVED)
    assert archived.record is not None and published is not None
    assert archived.reason is reason is None
    assert published["target"] == archived.record["target"] == raw["target"]
    assert raw == original


@pytest.mark.parametrize(
    "case", ["complete", "reordered", "multiple_items", "no_goods", "no_containers", "swap_counts"]
)
def test_link_check_has_only_single_item_structural_scope(case: str) -> None:
    raw = _record()
    target = raw["target"]
    goods = target["goodsItemDetails"]
    links = goods[0]["splitGoodsPlacement"]
    if case == "reordered":
        links.reverse()
    elif case == "multiple_items":
        goods.append({"splitGoodsPlacement": [links.pop()]})
    elif case == "no_goods":
        del target["goodsItemDetails"]
    elif case == "no_containers":
        del target["containerInformation"], goods[0]["splitGoodsPlacement"]
        del raw["pages"][0]["regions"][2:]
    elif case == "swap_counts":
        # The structural predicate makes no claim about correctly attributed counts.
        links[0]["packageQuantity"], links[1]["packageQuantity"] = 13, 8
    assert single_item_link_error(target) is None
    current = assess_record(raw, TASK)
    assert current == assess_record(raw, TASK, policy=Policy.ARCHIVED)
    assert current.record is not None and current.reason is None
    assert current.record["target"] == target
    assert current.leaf_checks and not current.leaf_checks["missed"]


@pytest.mark.parametrize("policy", list(Policy))
def test_unknown_parent_fails_schema_before_structural_rejection(policy: Policy) -> None:
    raw = _record()
    raw["target"]["containerInformation"].pop()
    assert single_item_link_error(raw["target"]) == "unknown_parent"
    message = "splitGoodsPlacement references absent containerInformation"
    with pytest.raises(ValidationError, match=message):
        assess_record(raw, TASK, policy=policy)
    with pytest.raises(ValidationError, match=message):
        _assemble(raw, policy=policy)


@pytest.mark.parametrize("policy", list(Policy))
def test_duplicate_parent_is_a_schema_failure_under_both_policies(policy: Policy) -> None:
    raw = _record()
    raw["target"]["containerInformation"].append({"equipmentIdentifier": A})
    with pytest.raises(ValidationError, match="equipment identifiers must be unique"):
        assess_record(raw, TASK, policy=policy)


def test_verbatim_mismatch_rejected_before_leaf_checks() -> None:
    raw = _record()
    raw["target"]["goodsItemDetails"][0]["description"] = "BALL BEARINGS"
    decision = assess_record(raw, TASK)
    assert decision.record is decision.leaf_checks is None
    assert decision.reason == "gate0_miss:verbatim_mismatch:goodsItemDetails"
    assert _assemble(raw) == (None, decision.reason)


def test_current_receipt_uses_aligned_target_and_rebuilt_text() -> None:
    raw = _record()
    raw["target"]["goodsItemDetails"][0]["description"] = "Bolts Valves"
    path = "goodsItemDetails[0].description"
    raw["html_meta"] = {"disjoint_verbatim_segments": {path: ["Bolts", "Valves"]}}
    absent = assess_record(raw, TASK)
    assert absent.reason == "gate0_miss:disjoint_unaligned:goodsItemDetails"
    assert absent.record is absent.leaf_checks is None
    raw["pages"][0]["regions"].append(
        {"index": 4, "text": "VALVES", "score": 0.99, "box": [0, 80, 200, 95]}
    )
    original = deepcopy(raw)
    decision = assess_record(raw, TASK)
    assembled, reason = _assemble(raw)
    assert decision.record is not None and assembled is not None
    assert raw == original
    assert decision.record["target"] == assembled["target"]
    assert assembled["target"]["goodsItemDetails"][0]["description"] == "BOLTS VALVES"
    assert assembled["html_meta"]["disjoint_verbatim_segments"][path] == ["BOLTS", "VALVES"]
    joined = f"--- PAGE 1 ---\n{RAW_TEXT}\nVALVES"
    assert assembled["joinedRawText"] == joined
    assert assembled["joinedRawTextSha256"] == sha256_bytes(joined.encode())
    assert eligibility_receipt(assembled, reason) == {
        "policy": Policy.CURRENT.value,
        "eligible": True,
        "reason": None,
        "target_sha256": canonical_json_sha256(assembled["target"]),
    }
    assert canonical_json_sha256(raw["target"]) != canonical_json_sha256(assembled["target"])


def test_standalone_audit_and_assembly_agree_before_selection(tmp_path: Path) -> None:
    clean, missing, leaf_miss, malformed, invalid_pages = rows = [_record() for _ in range(5)]
    for i, row in enumerate(rows):
        row["documentId"] = f"attempt_{i}"
    missing["target"]["goodsItemDetails"][0]["splitGoodsPlacement"].pop()
    leaf_miss["target"]["billOfLadingNumber"] = "OTHER01"
    malformed["target"]["containerInformation"].pop()
    invalid_pages["pages"][0]["regions"][0]["index"] = 1
    val = tmp_path / "validation.jsonl"
    val.write_bytes(b"")
    (tmp_path / "batch_records.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    report = audit_shard(tmp_path, val_path=val, extra_val_paths=[])
    assert report["assembly_policy"] == Policy.CURRENT.value
    assert report["verdict"] == "FAIL"
    counts = report["counts"]
    assert counts["raw_docs"] == len(rows)
    assert counts["clean_docs"] == counts["rejected_before_leaf_checks"] == 1
    assert counts["schema_errors"] == counts["paddle_errors"] == 1
    decisions = report["decisions"]
    assert [entry["documentId"] for entry in decisions] == [r["documentId"] for r in rows]
    for row, entry, reason in zip(
        (clean, missing, leaf_miss),
        decisions[:3],
        (None, "allocation:missing_link", "gate0_miss:billOfLadingNumber"),
        strict=True,
    ):
        # Invoke assembly with its own default policy, not one passed in by the test.
        record, rejection = _normalize_clean_r35_record(
            row, split="sft_train", shard_name="shard", r35_task=TASK
        )
        assert rejection == reason
        assert entry["eligibility"] == eligibility_receipt(record, rejection)
        if rejection:
            assert entry["eligibility"]["target_sha256"] is None
    for row, entry, error in zip(
        (malformed, invalid_pages), decisions[3:], (ValidationError, InvalidPages), strict=True
    ):
        assert entry["error_type"] == error.__name__
        assert "eligibility" not in entry
        with pytest.raises(error):
            _assemble(row)


def test_broken_inputs_cannot_request_archived_behavior_or_a_success_receipt() -> None:
    raw = _record()
    # Raw strings must never silently pass the enum identity test and bypass current checks.
    policy: Any = Policy.ARCHIVED.value
    with pytest.raises(ValueError, match="explicit assembly policy"):
        assess_record(raw, TASK, policy=policy)
    with pytest.raises(ValueError, match="disposition"):
        eligibility_receipt(None, None)
    with pytest.raises(ValueError, match="disposition"):
        eligibility_receipt(raw, "allocation:missing_link")
    raw["pages"] = []
    with pytest.raises(InvalidPages, match="missing non-empty"):
        assess_record(raw, TASK)


def test_no_marks_is_a_real_ocr_observation_not_an_automatic_match() -> None:
    raw = _record()
    raw["target"]["goodsItemDetails"][0]["marksAndNumbers"] = ["N/M"]
    region = raw["pages"][0]["regions"][0]
    region["text"] += " IN/MASS"
    assert assess_record(raw, TASK).reason == "gate0_miss:unsupported_no_marks"
    assert assess_record(raw, TASK, policy=Policy.ARCHIVED).record is not None
    region["text"] += " N/M"
    assert assess_record(raw, TASK).record is not None


def test_forensics_resolves_registry_once_for_whole_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from document_ocr.synthesis.country_presentations import Registry
    from document_ocr.synthesis.direct_layout import pretrain_validation as forensic

    loads = []
    original = Registry.load

    def counted(root: Path) -> Any:
        loads.append(root)
        return original(root)

    monkeypatch.setattr(Registry, "load", counted)
    raw = _record()
    result = forensic.run_forensic_purity_audit([raw, {**raw, "documentId": "two"}])
    assert len(loads) == 1
    assert result


def _requirements(*, jinja: bool) -> dict[str, Any]:
    return {
        "continuation_proposals": [],
        "continuation_retired": [],
        "continuation_archetypes": [],
        "continuation_assignments": [],
        "cover_equipment_proposed": 2,
        "cover_equipment_rows": 2,
        "cross_page_ctr_repeat": False,
        "scenario_conflicts": [],
        "fit_protocol": 1,
        "total_pages": 1 if jinja else 2,
        "structural_engine": "jinja_pool" if jinja else "flow_boxed_liner",
        "page_w_mm": 254,
        "page_h_mm": 381,
    }


def _jinja() -> dict[str, Any]:
    base = {
        "root_px": [10, 10, 950, 1430],
        "text_rects": 2,
        "hidden_nodes": 0,
        "clipped_x": 0,
        "clipped_y": 0,
        "clipped_clauses": 0,
        "clipped_stamp": 0,
    }
    return {
        "schema_version": 1,
        "index": 0,
        "width_px": 960,
        "height_px": 1440,
        "requested": dict(base, row_gap="0px", base_pt=9),
        "constrained": {
            "writable_px": base["root_px"],
            "zoom": 1,
            "stamp": None,
            "row_gap": "0px",
            "reflowed_flex_items": 0,
            "wrapped_table_cells": 0,
        },
        "realized": dict(
            base, outside_page=0, decorative_bleed=0, tilted_sheet_px=base["root_px"], sections=[]
        ),
        "violations": [],
    }


def _continuation() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "index": 1,
        "width_px": 960,
        "height_px": 1440,
        "requested": [0.1, 0.1, 0.9, 0.9],
        "constrained": [0.1, 0.1, 0.9, 0.9],
        "realized": [0.1, 0.1, 0.9, 0.9],
        "displacement": [0, 0, 0, 0],
        "body": [0.1, 0.2, 0.9, 0.7],
        "footer": [0.1, 0.7, 0.9, 0.8],
        "signature": True,
        "text_nodes": 3,
        "outside_nodes": 1,
        "frame_overhang_nodes": 1,
        "violations": ["text_outside_printable_sheet_or_hidden"],
    }


def _boxed() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "index": 0,
        "width_px": 960,
        "height_px": 1440,
        "requested": {"text_rects": 3, "clipped": 1, "hidden_nodes": 0},
        "realized": {"text_rects": 3, "clipped": 0, "hidden_nodes": 0},
        "violations": [],
    }


def test_boxed_cover_rejects_only_unresolved_attempts(tmp_path: Path) -> None:
    from document_ocr.synthesis.evidence.fit import fit_summary

    rows = []
    expected = []
    for i, (rects, clipped, hidden, violations) in enumerate(
        [
            (3, 0, 0, []),
            (3, 1, 0, ["clipped_text"]),
            (0, 0, 2, ["empty_boxed_cover", "hidden_text"]),
            (3, 0, 1, ["hidden_text"]),
            # Keep the mixed batch at the independent 85% clean-yield floor.
            *[(2, 0, 0, [])] * 16,
        ]
    ):
        meta = dict(_requirements(jinja=False), boxed_fit_protocol=1, total_pages=1)
        report = dict(_boxed(), violations=violations)
        report["realized"].update(text_rects=rects, clipped=clipped, hidden_nodes=hidden)
        meta["layout_fit"] = fit_summary(meta, [{"source": "chromium_pdf", "boxed_fit": report}])
        row = dict(_record(), documentId=f"attempt_{i}", html_meta=meta)
        reason = "physical_fit:boxed_fit:page:0" if violations else None
        assembled, rejection = _assemble(row)
        assert rejection == reason and (assembled is None) == bool(violations)
        rows.append(row)
        expected.append(eligibility_receipt(assembled, reason))
    val = tmp_path / "validation.jsonl"
    val.write_bytes(b"")
    (tmp_path / "batch_records.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )
    audit = audit_shard(tmp_path, val_path=val, extra_val_paths=[])
    assert [entry["eligibility"] for entry in audit["decisions"]] == expected
    assert audit["counts"]["clean_docs"] == 17
    assert audit["hard_failures"] == []


def test_boxed_measurement_is_declared_and_cover_only() -> None:
    from document_ocr.synthesis.evidence.fit import fit_rejection, fit_summary

    meta = _requirements(jinja=False)
    frames: list[dict[str, Any]] = [
        {"source": "chromium_pdf"},
        {"source": "chromium_pdf", "continuation_fit": _continuation()},
    ]
    # Archived unmarked covers have no measurement. The rider still counts.
    rider = fit_summary(meta, frames)
    frames[0]["boxed_fit"] = _boxed()
    with pytest.raises(ValueError, match="membership"):
        fit_summary(meta, frames)
    meta.update(boxed_fit_protocol=1)
    results = fit_summary(meta, frames)
    assert results == [{"kind": "boxed_fit", "index": 0, "violations": []}, *rider]
    meta["layout_fit"] = results
    assert fit_rejection(meta, 2) == "physical_fit:continuation_fit:page:1"
    frames[1]["boxed_fit"] = frames[0].pop("boxed_fit")
    with pytest.raises(ValueError, match=r"membership.*page 0"):
        fit_summary(meta, frames)
    frames[0]["boxed_fit"] = _boxed()
    with pytest.raises(ValueError, match=r"membership.*page 1"):
        fit_summary(meta, frames)
    with pytest.raises(ValueError, match="Missing physical"):
        fit_rejection({"boxed_fit_protocol": 1}, 1)


@pytest.mark.parametrize(
    "damage",
    [
        {"boxed_fit_protocol": True},
        {"boxed_fit_protocol": None},
        {"boxed_fit_protocol": 2},
        {"structural_engine": "jinja_pool"},
        {"structural_engine": "preprinted_form_overlay"},
    ],
)
def test_invalid_boxed_declaration(damage: dict[str, Any]) -> None:
    from document_ocr.synthesis.evidence.fit import validate_fit_requirements

    meta = dict(_requirements(jinja=False), boxed_fit_protocol=1)
    with pytest.raises(ValueError, match="Invalid physical fit requirements"):
        validate_fit_requirements(meta | damage)


@pytest.mark.parametrize(
    "damage",
    [
        {"requested": None},
        {"requested": {"text_rects": 1, "clipped": 2, "hidden_nodes": 0}},
        {"realized": {"text_rects": 1, "clipped": True, "hidden_nodes": 0}},
        {"realized": {"text_rects": 1, "clipped": 0, "hidden_nodes": -1}},
        {"realized": {"text_rects": 1, "clipped": 0}},
        {"realized": {"text_rects": 1, "clipped": 0, "hidden_nodes": 0, "extra": 0}},
        {"realized": {"text_rects": 0, "clipped": 0, "hidden_nodes": 0}},
        {"realized": {"text_rects": 1, "clipped": 0, "hidden_nodes": 1}},
        {"realized": {"text_rects": 1, "clipped": 1, "hidden_nodes": 0}},
        {"violations": ["clipped_text"]},
        {"violations": ["hidden_text", "hidden_text"]},
        {"violations": ["clipped_x"]},
    ],
)
def test_invalid_boxed_measurement_is_an_error(damage: dict[str, Any]) -> None:
    from document_ocr.synthesis.evidence.fit import fit_summary

    meta = dict(_requirements(jinja=False), boxed_fit_protocol=1, total_pages=1)
    with pytest.raises(ValueError):
        fit_summary(meta, [{"source": "chromium_pdf", "boxed_fit": _boxed() | damage}])


def test_measured_fit_controls_rejection_in_audit_and_assembly() -> None:
    from document_ocr.synthesis.evidence.fit import fit_summary

    raw = _record()
    meta = _requirements(jinja=True)
    raw["html_meta"] = meta
    with pytest.raises(ValueError, match="Missing physical"):
        _assemble(raw)
    report = _jinja()
    frame = {"source": "chromium_pdf", "jinja_fit": report}
    meta["layout_fit"] = fit_summary(meta, [frame])
    clean, reason = _assemble(raw)
    assert clean is not None and not reason
    assert clean["target"] == _record()["target"] and "layout_fit" not in clean["joinedRawText"]
    report["violations"].append("clipped_y")
    assert not meta["layout_fit"][0]["violations"]
    with pytest.raises(ValueError, match="Inconsistent Jinja"):
        fit_summary(meta, [frame])
    report["realized"]["clipped_y"] = 1
    meta["layout_fit"] = fit_summary(meta, [frame])
    rejection = "physical_fit:jinja_fit:page:0"
    assert assess_record(raw, TASK).reason == rejection
    assert _assemble(raw) == (None, rejection)
    assert _assemble(raw, policy=Policy.ARCHIVED)[0] is not None
    meta["layout_fit"] = fit_summary(meta, [{"source": "reused_png"}])
    assert _assemble(raw) == (None, rejection)


@pytest.mark.parametrize("damage", ["missing", "extra", "type", "scheme", "page", "blank"])
def test_require_indexed_continuation_observation(damage: str) -> None:
    from document_ocr.synthesis.evidence.fit import fit_rejection, fit_summary

    meta = _requirements(jinja=False)
    receipt = _continuation()
    frames: list[dict[str, Any]] = [
        {"source": "chromium_pdf"},
        {"source": "chromium_pdf", "continuation_fit": receipt},
    ]
    meta["layout_fit"] = fit_summary(meta, frames)
    assert fit_rejection(meta, 2) == "physical_fit:continuation_fit:page:1"
    if damage == "missing":
        del frames[1]["continuation_fit"]
    elif damage == "extra":
        frames[0]["continuation_fit"] = receipt
    elif damage == "type":
        receipt["violations"] = "clipped"
    elif damage == "scheme":
        receipt["schema_version"] = True
    elif damage == "page":
        receipt["index"] = 0
    else:
        receipt["violations"] = [" "]
    with pytest.raises(ValueError):
        fit_summary(meta, frames)


@pytest.mark.parametrize("engine", ["jinja_pol", True, None, ""])
def test_bad_engine_cannot_suppress_first_page_inspection(engine: Any) -> None:
    from document_ocr.synthesis.evidence.fit import fit_rejection, fit_summary

    meta = dict(_requirements(jinja=True), structural_engine=engine, layout_fit=[])
    with pytest.raises(ValueError, match="requirements"):
        fit_summary(meta, [{"source": "chromium_pdf"}])
    with pytest.raises(ValueError, match="requirements"):
        fit_rejection(meta, 1)


@pytest.mark.parametrize(
    "damage",
    [
        "minimal",
        "width",
        "height",
        "nan",
        "empty",
        "counter",
        "hidden",
        "stamp",
        "zoom",
        "bad_stamp",
        "bad_section",
        "missing_stage",
        "wrong_source",
        "repeated_reason",
    ],
)
def test_contradictory_jinja_success_is_invalid(damage: str) -> None:
    from document_ocr.synthesis.evidence.fit import fit_summary

    report = _jinja()
    if damage == "minimal":
        report = {"schema_version": 1, "index": 0, "violations": []}
    elif damage == "width":
        report["width_px"] += 1
    elif damage == "height":
        report["height_px"] = True
    elif damage == "nan":
        report["realized"]["root_px"][2] = float("nan")
    elif damage == "empty":
        report["realized"]["text_rects"] = 0
    elif damage == "counter":
        report["realized"]["clipped_x"] = 1
    elif damage == "hidden":
        report["realized"]["hidden_nodes"] = True
    elif damage == "stamp":
        report["violations"] = ["stamp_no_space"]
    elif damage == "bad_stamp":
        report["constrained"]["stamp"] = {}
    elif damage == "bad_section":
        report["realized"]["sections"] = [{}]
    elif damage == "missing_stage":
        del report["requested"]
    elif damage == "wrong_source":
        report["violations"] = ["no physical fit observation on reused PNG"]
    elif damage == "repeated_reason":
        report["violations"] = ["clipped_y", "clipped_y"]
        report["realized"]["clipped_y"] = 1
    else:
        report["constrained"]["zoom"] = -1
    with pytest.raises(ValueError):
        fit_summary(_requirements(jinja=True), [{"source": "chromium_pdf", "jinja_fit": report}])


@pytest.mark.parametrize(
    "damage",
    [
        {"text_nodes": 0},
        {"outside_nodes": 1},
        {"displacement": [0, 0, 1, 0]},
        {"footer": None},
        {"body": [0.1, 0.2, 0.9, 0.8]},
        {"body": [0.1, 0.2, 0.95, 0.7]},
        {"violations": ["clipped_y"]},
    ],
)
def test_contradictory_continuation_success_is_invalid(damage: dict[str, Any]) -> None:
    from document_ocr.synthesis.evidence.fit import fit_rejection, fit_summary

    meta = _requirements(jinja=False)
    report = dict(_continuation(), outside_nodes=0, violations=[])
    frames: list[dict[str, Any]] = [
        {"source": "chromium_pdf"},
        {"source": "chromium_pdf", "continuation_fit": report},
    ]
    # Frame overhang remains diagnostic when the sheet contains the ink.
    meta["layout_fit"] = fit_summary(meta, frames)
    assert fit_rejection(meta, 2) is None
    report.update(damage)
    with pytest.raises(ValueError):
        fit_summary(meta, frames)


def test_measurement_distinguishes_infeasibility_from_malformed_input() -> None:
    from document_ocr.synthesis.evidence.fit import fit_rejection, fit_summary

    report = dict(
        _continuation(),
        outside_nodes=0,
        body=[0.1, 0.2, 0.9, 0.72],
        violations=["body_footer_overlap"],
    )
    frames: list[dict[str, Any]] = [
        {"source": "chromium_pdf"},
        {"source": "chromium_pdf", "continuation_fit": report},
    ]
    meta = _requirements(jinja=False)
    meta["layout_fit"] = fit_summary(meta, frames)
    assert fit_rejection(meta, 2) == "physical_fit:continuation_fit:page:1"
    with pytest.raises(ValueError, match="page count"):
        fit_rejection(meta, 1)
    meta["layout_fit"][0]["kind"] = "jinja_fit"
    with pytest.raises(ValueError, match="Unexpected fit"):
        fit_rejection(meta, 2)
    frames[0]["source"] = "unverified"
    with pytest.raises(ValueError, match="Unknown fit source"):
        fit_summary(meta, frames)


@pytest.mark.parametrize("role", ["tabular_ctr_cargo", "container_list", "goods_desc_cont"])
@pytest.mark.parametrize("assigned", [0, 1])
def test_requested_equipment_sheet_needs_content(role: str, assigned: int) -> None:
    raw = _record()
    raw["pages"].append({**raw["pages"][0], "index": 1})
    meta = _requirements(jinja=False)
    meta.update(
        continuation_proposals=[role],
        cover_equipment_rows=2 - assigned,
        continuation_archetypes=[role],
        continuation_assignments=[
            {"proposed_page": 1, "equipment_rows": assigned, "spillover_lines": 2}
        ],
        layout_fit=[{"index": 1, "kind": "continuation_fit", "violations": []}],
    )
    raw["html_meta"] = meta
    result = assess_record(raw, TASK)
    if not assigned and role != "goods_desc_cont":
        assert result.reason == "empty_equipment_manifest:page:1"
        assert _assemble(raw) == (None, result.reason)
    else:
        assert result.record is not None
    meta["continuation_assignments"][0]["proposed_page"] = 0
    with pytest.raises(ValueError, match="assignment"):
        assess_record(raw, TASK)
    del meta["continuation_assignments"]
    with pytest.raises(ValueError, match="assignment"):
        assess_record(raw, TASK)


def test_source_conflict_with_verified_fit_blocks_selection() -> None:
    raw = _record()
    meta = _requirements(jinja=True)
    raw["html_meta"] = meta
    meta["layout_fit"] = [{"index": 0, "kind": "jinja_fit", "violations": []}]
    assert assess_record(raw, TASK).record
    meta["scenario_conflicts"] = ["conflicting_metric", "another_conflict"]
    result = assess_record(raw, TASK)
    assert result.record is None and result.reason == "scenario_conflict:conflicting_metric"
    assert _assemble(raw) == (None, result.reason)
    del meta["scenario_conflicts"]
    with pytest.raises(ValueError, match="scenario conflict"):
        assess_record(raw, TASK)


def test_impossible_row_blocks_assembly_even_with_a_plausible_total() -> None:
    raw = _record()
    meta = _requirements(jinja=True)
    raw["html_meta"] = meta
    meta["layout_fit"] = [{"index": 0, "kind": "jinja_fit", "violations": []}]
    meta["authored_conflicts"] = []
    assert assess_record(raw, TASK).record
    meta["authored_conflicts"] = ["row_gross_exceeds_vgm"]
    assert _assemble(raw) == (None, "authored_conflict:row_gross_exceeds_vgm")
    for bad in [None, "", [""]]:
        meta["authored_conflicts"] = bad
        with pytest.raises(ValueError, match="authored conflict"):
            assess_record(raw, TASK)


def test_assignment_conserves_equipment_and_respects_page_functions() -> None:
    from r37_acceptance import _assignment_rejection

    roles = ["container_list", "legal_terms", "tabular_ctr_cargo", "freight_schedule"]
    meta = dict(
        _requirements(jinja=False),
        continuation_proposals=[*roles, "container_list"],
        continuation_retired=[{"proposed_page": 5, "reason": "insufficient_equipment"}],
        continuation_archetypes=roles,
        cover_equipment_rows=0,
        continuation_assignments=[
            {"proposed_page": i, "equipment_rows": n, "spillover_lines": int(i == 4)}
            for i, n in enumerate((1, 0, 1, 0), 1)
        ],
    )
    assert _assignment_rejection(meta, 5, 2) is None
    meta.update(cover_equipment_rows=1, cross_page_ctr_repeat=True)
    assert _assignment_rejection(meta, 5, 2) is None
    for i, key, value, reason in [
        (0, "equipment_rows", 2, "Incomplete"),
        (0, "equipment_rows", True, "Invalid"),
        (1, "equipment_rows", 1, "page role"),
        (1, "spillover_lines", 1, "spill"),
        (0, "spillover_lines", 1, "spill"),
        (2, "proposed_page", 5, "Invalid"),
    ]:
        invalid = deepcopy(meta)
        invalid["continuation_assignments"][i][key] = value
        with pytest.raises(ValueError, match=reason):
            _assignment_rejection(invalid, 5, 2)
    meta["continuation_retired"][0]["proposed_page"] = 1
    with pytest.raises(ValueError, match="retired"):
        _assignment_rejection(meta, 5, 2)


@pytest.mark.parametrize("count,reason", [(0, "no_equipment"), (3, "reserved_on_cover")])
def test_unfillable_assignment_may_retire_whole_manifest(count: int, reason: str) -> None:
    from r37_acceptance import _assignment_rejection

    meta = dict(
        _requirements(jinja=True),
        continuation_proposals=["container_list"],
        continuation_retired=[{"proposed_page": 1, "reason": reason}],
        cover_equipment_proposed=count,
        cover_equipment_rows=count,
    )
    assert _assignment_rejection(meta, 1, count) is None
    with pytest.raises(ValueError, match=r"retirement|retired"):
        _assignment_rejection(meta, 1, count + 1)
