"""Contract checks for fixed preprints, native OCR identity, and answer integrity."""

from __future__ import annotations

import json
import random
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from document_ocr.synthesis.direct_layout.post_ocr_align import FieldAlignmentEvent
from document_ocr.synthesis.flow_v8.clerk import (
    _fill_notice_box,
    _page_notices,
    _reserve_cargo_legend,
)
from document_ocr.synthesis.flow_v8.print_receipt import changed_answers, intent_digest
from document_ocr.synthesis.flow_v8.renderer import RenderRegionSpec
from scripts import audit_flow_v8_evidence as challenge
from scripts import build_flow_v8_stage3_dataset as builder


def _region():
    return RenderRegionSpec(
        "r1", "cargo_canvas", "cargo_table", (0.04, 0.44, 0.96, 0.78), (True,) * 4
    )


def test_whole_bottom_legend_or_no_reservation():
    region = _region()
    short = "Particulars as declared by the shipper."
    long = "Oversized declaration. " * 600
    space, lines = _reserve_cargo_legend(region, [long, short], 595, 842, "Helvetica")
    assert [ln.text for ln in lines] == [short]
    assert space.box[:3] == region.box[:3]
    assert space.box[3] < lines[0].y1 < lines[0].y2 < region.box[3]
    assert _reserve_cargo_legend(region, [long], 595, 842, "Helvetica") == (region, [])
    small = replace(region, box=(0.04, 0.44, 0.96, 0.545))
    assert _reserve_cargo_legend(small, [short], 595, 842, "Helvetica") == (small, [])


def test_notice_options_consumed_once_and_only_when_printed():
    small = replace(_region(), box=(0.05, 0.5, 0.5, 0.515))
    profile = SimpleNamespace(
        cover_legal_clauses=("Too long. " * 120, "Execution.", "Another term."),
        micro_legal_notices=("Short receipt.", "Signed."),
        extra_cover_clauses=("ANOTHER TERM!",),
    )
    pending = _page_notices(profile, random.Random(1), cover=True)
    assert len(pending) == 3
    assert not _fill_notice_box(
        pending,
        replace(small, box=(0.05, 0.5, 0.5, 0.501)),
        595,
        842,
        "Helvetica",
        6,
        dense=True,
        columns=1,
    )
    assert len(pending) == 3
    lines = _fill_notice_box(pending, small, 595, 842, "Helvetica", 6, dense=True, columns=1)
    assert [x.text for x in lines] == ["Short receipt."]
    rest = _fill_notice_box(pending, _region(), 595, 842, "Helvetica", 6, dense=False, columns=2)
    assert len(rest) == 2 and rest[0].text == "Execution."
    assert not pending


def test_receipt_allows_only_recorded_owner_and_value():
    intended = {
        "parties": {"shipper": {"name": "A A"}},
        "containerInformation": [{"seals": [{"sealNumber": "S"}]}],
    }
    aligned = deepcopy(intended)
    aligned["parties"]["shipper"]["name"] = "AA"
    event = FieldAlignmentEvent("parties.shipper.name", "aligned", "A A", "AA", 1.0, 0.9)
    assert changed_answers(intended, aligned, [event]) == []
    with pytest.raises(ValueError, match="unbound"):
        changed_answers(intended, aligned, [replace(event, before="wrong")])
    del aligned["containerInformation"][0]["seals"]
    assert "containerInformation[0].seals[0].sealNumber" in changed_answers(
        intended, aligned, [event]
    )
    assert changed_answers({"value": False}, {"value": 0}, []) == ["value"]
    assert intent_digest("id", intended) != intent_digest("id", aligned)
    assert intent_digest("id", intended) == intent_digest("id", dict(reversed(intended.items())))


def test_cache_bound_to_rendered_image(tmp_path):
    image = tmp_path / "page"
    image.write_bytes(b"sample")
    digest = builder._sha256_file(image)
    info = dict(width=10, height=20, page_index=0, png_path=str(image), png_sha256=digest)
    rows = [dict(documentId="doc", rendered_pages=[info])]
    opts = SimpleNamespace(ocr_workers=1, device="cpu")
    cache = tmp_path / "raw_ocr_pages.jsonl"
    record = dict(
        doc_id="doc", png_sha256=digest, page=dict(index=0, width=10, height=20, regions=[])
    )
    line = json.dumps(record) + "\n"
    cache.write_text(line)
    found, elapsed = builder._run_ocr_stream_to_disk(tmp_path, rows, opts)
    assert found["doc"][0] == record["page"] and elapsed == 0
    with pytest.raises(FileExistsError):
        builder.run_phase_generate(SimpleNamespace(out_dir=tmp_path))
    cache.write_text(line * 2)
    with pytest.raises(ValueError, match="duplicate"):
        builder._run_ocr_stream_to_disk(tmp_path, rows, opts)
    cache.write_text(line.replace(digest, "different"))
    with pytest.raises(ValueError, match="stale"):
        builder._run_ocr_stream_to_disk(tmp_path, rows, opts)
    cache.unlink()
    image.write_bytes(b"other")
    with pytest.raises(ValueError, match="changed"):
        builder._run_ocr_stream_to_disk(tmp_path, rows, opts)
    with pytest.raises(ValueError, match="unbound"):
        builder._image_index(rows * 2)


def test_evidence_challenge_requires_controls_and_rejects_empty_pages(tmp_path, monkeypatch):
    for name in ("generated_manifest", "flow_v8_r35_train"):
        (tmp_path / f"{name}.jsonl").write_text("")
    with pytest.raises(ValueError, match="No controls"):
        challenge.audit(tmp_path)

    def rejected(*, target, pages_obj):
        assert target == {"x": 1} and pages_obj == "p"
        return ["empty_pages"]

    monkeypatch.setattr(challenge, "audit_r35_post_ocr_evidence", rejected)
    with pytest.raises(ValueError, match="Refusing to score"):
        challenge._evidence({"x": 1}, "p")


def test_mutations_delete_optional_keys_without_changing_original():
    obj = {
        "parties": {"shipper": {"partyIdentifiers": [{"value": "M"}]}},
        "goodsItemDetails": [{}],
        "containerInformation": [{"seals": [{"sealNumber": "S"}]}],
        "transport": {"vesselName": "VESSEL"},
    }
    original = deepcopy(obj)
    changes = dict(challenge.mutations(obj, ""))
    assert obj == original and "booking" not in changes
    assert "seals" not in changes["seal"]["containerInformation"][0]
    assert "partyIdentifiers" not in changes["party_id"]["parties"]["shipper"]
    assert "vesselName" not in changes["vessel"]["transport"]
