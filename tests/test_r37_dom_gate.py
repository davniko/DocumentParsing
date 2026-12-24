"""Integrity and geometric vetoes for the pinned ordinary-batch pilot."""

import json
from pathlib import Path

import pytest

from document_ocr.hashing import canonical_json_sha256, sha256_file
from scripts import r37_dom_evidence as evidence
from scripts import r37_dom_gate as gate


def _case() -> tuple[gate.Data, gate.Data, gate.Data]:
    grade = {"capture_sha256": "capture", "generation_sha256": "generation", "documentId": "bill"}
    raw = {"index": 0, "width": 200, "height": 200, "regions": []}
    record = {
        "documentId": "bill",
        "pages": [raw],
        "html_meta": {
            "structural_engine": "test",
            "jinja_template_id": "example",
            "continuation_archetypes": [],
        },
    }
    style = {
        "visibility": "visible",
        "color": "black",
        "opacity": "1",
        "zoom": "1",
        "overflow-x": "visible",
        "overflow-y": "visible",
        "transform": "none",
        "clip-path": "none",
    }
    box = [1, 2, 20, 30]
    page = dict(
        index=0,
        width=100,
        height=100,
        archetype="cover",
        page_sha256=canonical_json_sha256(raw),
        frame={"raster_size": [200, 200]},
        raster_sha256="hash",
        replay_raster_sha256="hash",
        raster_match=True,
        fit_match=True,
        frame_match=True,
        verified=True,
        nodes=[dict(id=2, parent=1, text="Ab", raw="Ab", unboxed=False)],
        containers=[dict(id=1, parent=None, style=style, classes=["page"], fragments=[])],
        lines=[
            dict(
                key="0.0",
                parent=1,
                node=2,
                text="Ab",
                box=box,
                start=0,
                end=2,
                visible_box=box,
                flags=[],
            )
        ],
    )
    dom = dict(
        **grade,
        schema_version=1,
        pages=[page],
        structural_engine="test",
        jinja_template_id="example",
        record_sha256=canonical_json_sha256(record),
    )
    return grade, record, dom


def test_veto_all_pages_and_recompute_clipping() -> None:
    grade, raw, dom = _case()
    assert gate.require_no_clip(grade, raw, dom) == []
    p = dom["pages"][0]
    p.update(verified=False, fit_match=False)
    assert gate.require_no_clip(grade, raw, dom) == ["dom:unverified"]
    line = p["lines"][0]
    line.update(
        box=[120, 40, 130, 60], visible_box=None, flags=["clipped_x", "no_area", "outside_page"]
    )
    assert gate.require_no_clip(grade, raw, dom) == [
        "dom:clipped_x",
        "dom:no_area",
        "dom:outside_page",
        "dom:unverified",
    ]
    line["flags"] = []
    with pytest.raises(ValueError, match="geometry"):
        gate.require_no_clip(grade, raw, dom)


@pytest.mark.parametrize("key", ["documentId", "generation_sha256", "capture_sha256"])
def test_grade_identity(key: str) -> None:
    grade, raw, dom = _case()
    grade[key] = "other"
    with pytest.raises(ValueError, match="graded capture"):
        gate.require_no_clip(grade, raw, dom)


@pytest.mark.parametrize(
    "key", ["record", "page", "hash", "status", "text", "ancestry", "inventory", "index"]
)
def test_reject_inconsistent_receipt(key: str) -> None:
    grade, raw, dom = _case()
    p = dom["pages"][0]
    if key == "record":
        raw["changed"] = True
    elif key == "page":
        p["page_sha256"] = "other"
    elif key == "hash":
        p["replay_raster_sha256"] = "other"
    elif key == "status":
        p["verified"] = False
    elif key == "text":
        p["nodes"][0]["text"] = "AB"
    elif key == "ancestry":
        p["containers"][0]["parent"] = 1
    elif key == "index":
        p["index"] = 1
    else:
        p["lines"] = []
    with pytest.raises(ValueError):
        gate.require_no_clip(grade, raw, dom)


def test_pinned_summary_and_stream(tmp_path: Path) -> None:
    *_, row = _case()
    receipts = tmp_path / "receipts.jsonl"
    summary = tmp_path / "summary.json"
    receipts.write_text(json.dumps(row) + "\n")
    body = {
        "schema_version": 1,
        "code_sha256": sha256_file(Path(evidence.__file__)),
        "receipt_sha256": sha256_file(receipts),
        "totals": {"bills": 1, "pages": 1, "verified_pages": 1},
    }
    summary.write_text(json.dumps(body))
    pin = sha256_file(summary)
    assert list(gate.read_verified(tmp_path, pin)) == [row]
    body["code_sha256"] = "a" * 64
    summary.write_text(json.dumps(body))
    pin = sha256_file(summary)
    assert list(gate.read_verified(tmp_path, pin)) == [row]
    assert list(gate.read_verified(tmp_path, pin, capture_code_sha256="a" * 64)) == [row]
    with pytest.raises(ValueError, match="implementation"):
        list(gate.read_verified(tmp_path, pin, capture_code_sha256="b" * 64))
    with pytest.raises(ValueError, match="summary"):
        list(gate.read_verified(tmp_path, "wrong"))
    receipts.write_text(receipts.read_text() * 2)
    with pytest.raises(ValueError, match="digest"):
        next(gate.read_verified(tmp_path, pin))
    body["receipt_sha256"] = sha256_file(receipts)
    summary.write_text(json.dumps(body))
    with pytest.raises(ValueError, match="repeated"):
        list(gate.read_verified(tmp_path, sha256_file(summary)))
