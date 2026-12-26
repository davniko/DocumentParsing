"""Synthetic private-side tests. Do not rely on an installed private corpus."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.r38_supervision import controls, reader
from scripts.r38_supervision.store import encode, sha

KEY = ("digest", 4)


def _page():
    page = dict(
        pdf_id="digest.4",
        page_index=0,
        n_pages=1,
        source_sha256="digest",
        source_page_index=4,
        raster_sha256="raster",
        page_sha256="receipt",
        ocr_pipeline="ocr",
        clockwise_degrees=0,
        raster_only=False,
        width_raw=300,
        height_raw=500,
        effective_dpi=120,
        raster_renderer="test",
        raster_pdf_rotation=0,
        role="F",
        use="bill",
        split="train",
        training_approved=False,
        ocr_lines=[],
    )
    for i, text in enumerate(["", "  B/L: x٢β33 ", "x٢β33"]):
        page["ocr_lines"].append(
            dict(
                native_idx=i,
                text=text,
                box_raw=[10, 20 * i, 80, 20 * i + 10],
                polygon_raw=[],
                detection_index=i,
                conf=0.98,
            )
        )
    return page


def _data(page):
    base = dict(
        sha256=KEY[0],
        split="train",
        group_id="group",
        version="r34_anonymized",
        training_approved=False,
        loss_mask=False,
    )
    owner = ["digest", 4]
    origins = [
        dict(
            edit_index=i,
            owner=owner,
            spans=[dict(page_index=4, native_idx=idx, start=lo, end=lo + 5)],
        )
        for i, (idx, lo) in enumerate([(1, 7), (2, 0), (2, 0)])
    ]
    claim = dict(
        **base,
        corroborated_control=True,
        proposed_start=4,
        status="proposal",
        r27_same_path="agrees",
        reasons=[],
        kind="bill",
        path="billOfLadingNumber",
        occurrences=origins,
    )
    tables = dict(
        identifiers=[claim, dict(corroborated_control=False), dict(version="r34v2_silver")],
        sources=[dict(**base, starts=[4])],
        edits=[{**base, **deepcopy(x)} for x in origins],
    )
    db = SimpleNamespace(
        selected={
            KEY: dict(
                owner=owner,
                role="F",
                use="bill",
                artwork="primary",
                group_id="group",
                split="train",
            )
        },
        pages={KEY: dict(pdf_id="digest.4", logical_index=0, record_sha256=sha(encode(page)))},
    )
    return db, tables


@pytest.fixture
def ready(monkeypatch, tmp_path):
    page = _page()
    db, tables = _data(page)
    info = dict(
        use="review_after_blind_read_only",
        files={},
        counts={"gold/train/bill": {"corroborated": 1}},
    )
    monkeypatch.setattr(controls.native, "NativeIndex", lambda: db)
    monkeypatch.setattr(controls.native, "OUT", tmp_path)
    (tmp_path / "summary.json").write_bytes(b"pinned")
    monkeypatch.setattr(controls, "NATIVE_PIN", sha(b"pinned"))
    monkeypatch.setattr(controls, "HISTORY_PIN", sha(encode(info)))
    monkeypatch.setattr(controls.store, "manifest", lambda *a: info)
    monkeypatch.setattr(controls.store, "table", lambda root, n, pins: tables[n.split(".")[0]])
    c = controls.Controls()
    page["deskew_wh"] = [300, 500]
    for line in page["ocr_lines"]:
        line["box_deskewed"] = line["box_raw"][:]
    return c, page


def _region(i, role, **assignments):
    region = dict(
        id=f"R{i:02d}",
        region_kind="ref_box",
        semantic_role=role,
        orientation="horizontal",
        box_1000=[0, 100 * i, 900, 100 * i + 90],
        borders=dict(top=False, left=False, bottom=False, right=False),
        static_chrome_kind="none",
        caption_placement="none",
        static_line_ids=[],
        clerk_line_ids=[],
        mixed_line_ids=[],
        mixed_line_splits=[],
        unresolved_line_ids=[],
        table_column_headers=[],
        table_columns_resolved=True,
    )
    region.update(assignments)
    return region


def _observation():
    fields = dict.fromkeys(reader.Observation.model_fields["evidence"].annotation.model_fields)
    fields["page_role"] = "cover_bl"
    evidence = dict.fromkeys(fields)
    evidence["page_role"] = dict(line_ids=[1], observation="Reference")
    body = _region(
        1,
        "bl_number",
        mixed_line_ids=[1],
        mixed_line_splits=[dict(line_id=1, static_text="B/L:", clerk_text="x٢β33")],
    )
    repeat = _region(2, "other_ref_box", clerk_line_ids=[2])
    return dict(
        **fields,
        evidence=evidence,
        regions=[body, repeat],
        visual_defects=[],
        cargo_logical_records=[],
        unresolved_record_line_ids=[],
    )


def test_real_reader_handoff_repeats_and_unicode(ready):
    c, page = ready
    expected = dict(native_idx=2, start=0, end=5, text="x٢β33")
    entries = c.spans(KEY, page)
    assert entries == [dict(native_idx=1, start=7, end=12, text="x٢β33"), expected, expected]
    obs = _observation()
    result = reader.validate_response(page, obs, reasoning_tokens=10, verified_spans=entries)
    assert not result["errors"]
    parsed = result["parsed"]
    before = deepcopy(parsed)
    assert c.issues(KEY, page, parsed) == []
    assert parsed == before
    parsed["regions"][0]["semantic_role"] = "booking_ref"
    assert c.issues(KEY, page, parsed) == ["control_bill_without_bl_role"]
    parsed["regions"][0]["mixed_line_splits"][0]["clerk_span"] = [1, 4]
    assert "control_outside_clerk=1" in c.issues(KEY, page, parsed)


def test_independent_ownership_and_mixed_checks(ready):
    c, page = ready
    obs = _observation()
    obs["regions"][0]["mixed_line_splits"][0].update(static_text="x٢β33", clerk_text="B/L:")
    obs["regions"][1].update(static_line_ids=[2], clerk_line_ids=[])
    result = reader.validate_response(
        page, obs, reasoning_tokens=10, verified_spans=c.spans(KEY, page)
    )
    assert not result["errors"]
    assert result["diagnostics"]["conflicting_native_ids"] == [1, 2]
    parsed = result["parsed"]
    assert c.issues(KEY, page, parsed) == ["control_outside_clerk=1", "control_outside_clerk=2"]
    parsed["regions"][1].update(static_line_ids=[], unresolved_line_ids=[2])
    assert "control_owner_unresolved=2" in c.issues(KEY, page, parsed)
    parsed["regions"][1]["static_line_ids"] = [2]
    assert "control_owner_count=2" in c.issues(KEY, page, parsed)


@pytest.mark.parametrize("change", ["logical", "digest", "order", "split", "text", "box", "owner"])
def test_exact_native_binding(ready, change):
    c, page = ready
    if change == "logical":
        page["page_index"] = 4
    if change == "digest":
        page["page_sha256"] = "wrong"
    if change == "order":
        page["ocr_lines"].reverse()
    if change == "split":
        page["split"] = "val"
    if change == "text":
        page["ocr_lines"][1]["text"] = "  B/L: other "
    if change == "box":
        page["ocr_lines"][1]["box_raw"][0] = 9
    if change == "owner":
        page["pdf_id"] = "digest.1"
    with pytest.raises(ValueError):
        c.spans(KEY, page)


@pytest.mark.parametrize(
    "change", ["ownership", "permissions", "false_grade", "wrong_edit", "split"]
)
def test_corrupt_link(change):
    db, tables = _data(_page())
    if change == "ownership":
        db.selected[KEY]["owner"] = ["digest", 3]
    if change == "permissions":
        db.selected[KEY]["use"] = "local"
    if change == "false_grade":
        tables["identifiers"][0]["version"] = "r34v2_silver"
    if change == "wrong_edit":
        tables["edits"][0]["spans"][0]["start"] = 0
    if change == "split":
        tables["edits"][0]["split"] = "val"
    with pytest.raises(ValueError):
        controls._locations(db, **tables)


def test_rider_repetition_without_dedicated_cell(ready):
    c, page = ready
    page["role"] = "R"
    c._pages[KEY]["record_sha256"] = controls._raw_hash(page)
    parsed = {"regions": [_region(1, "cargo_canvas", clerk_line_ids=[1, 2])]}
    assert not c.issues(KEY, page, parsed)
    c._locations = {}
    assert c.spans(KEY, page) == []
    assert c.issues(KEY, page, parsed) == []
    with pytest.raises(ValueError):
        c.spans(("digest", 0), page)


def test_control_receipt_required(ready, monkeypatch):
    monkeypatch.setattr(controls, "NATIVE_PIN", "other")
    with pytest.raises(ValueError, match="Unexpected controls release"):
        controls.Controls()
