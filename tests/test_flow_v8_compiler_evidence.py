"""Regression cases for Stage B slot identity and independently bound evidence."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from document_ocr.synthesis.flow_v8.compiler import (
    _bound_pages,
    _extract_table_track,
    _index_jsonl_by_physical_address,
    compile_r38_flow_v8_dataset,
    load_compiled_v8_split,
)
from document_ocr.synthesis.flow_v8.renderer import RenderRegionSpec, _plan_from_table_evidence
from document_ocr.synthesis.flow_v8.schema import CompiledPageRecord, TableTrackEvidence

BOX = (0.1, 0.2, 0.9, 0.3)


def inputs():
    proposal = {
        "proposal_sha256": "proposal",
        "regions": [{"id": "hdr", "table_column_headers": [[1], [2], [3]]}],
        "cargo_columns": [
            {"k": 0, "x_start": 0.12},
            {"k": 1, "x_start": None},
            {"k": 2, "x_start": 0.74},
        ],
        "deskew_wh": [1000, 1000],
        "pixel_audit": {
            "table_evidence": {"cargo": [{"k": 1, "header": {"search_px": [298, 402]}}]}
        },
    }
    decision = {
        "region_id": "hdr",
        "groups": [[1], [2], [3]],
        "headings": True,
        "present": True,
    }
    attrs = {
        "binding": {"proposal_sha256": "proposal"},
        "decisions": {"tables": {"cargo": decision}},
    }
    owners = {
        "hdr": SimpleNamespace(
            semantic_role="cargo_header", v2_role_granted=True, box=BOX, region_id="hdr"
        )
    }
    native = {1: "Description", 2: "Gross weight", 3: "Measurement"}
    return proposal, attrs, owners, native


def evidence(used=()):
    return {
        "targets": {
            "tables": {
                "cargo": [{"mask": {"used": True}, "values": {"used": value}} for value in used]
            }
        }
    }


def plan(track):
    region = RenderRegionSpec("hdr", "cargo_header", "cargo_header", BOX, (True,) * 4)
    return _plan_from_table_evidence("cargo", track, [region], "full_ruled")


def test_nullable_slot_and_censored_prefix_are_independent_of_heading_count() -> None:
    prop, *args = inputs()
    track = _extract_table_track("cargo", prop, evidence([True]), *args)
    assert track.proposal_x_starts == (0.12, None, 0.74)
    assert track.proposal_col_count == track.corroborated_count == track.supported_count == 3
    assert track.exact_count is None and track.lower_bound_count == 1
    assert track.semantic_order == ("description", "gross_weight", "measurement")
    assert not any(track.interior_cut_mask)
    (gap,) = track.gap_intervals
    assert gap.attr_agreed
    assert (gap.owner_rel_lo, gap.owner_rel_hi) == pytest.approx((0.25, 0.375))
    assert TableTrackEvidence.from_dict(track.to_dict()).to_dict() == track.to_dict()
    columns = plan(track).columns
    assert [c.semantic_function for c in columns] == list(track.semantic_order)
    assert [c.x_left for c in columns] == pytest.approx([0.1, 0.35, 0.74])
    assert plan(replace(track, gap_intervals=())) is None
    assert plan(replace(track, proposal_x_starts=(0.12, None, 0.25))) is None


@pytest.mark.parametrize(
    ("field", "conflict"),
    [
        ("region_id", "another"),
        ("present", False),
        ("headings", None),
        ("groups", [[1], [3], [2]]),
        ("groups", [[1], [2], []]),
        ("groups", [[1], [2]]),
    ],
)
def test_incompatible_review_cannot_unlock_count_or_intervals(field, conflict) -> None:
    prop, attrs, *args = inputs()
    attrs["decisions"]["tables"]["cargo"][field] = conflict
    track = _extract_table_track("cargo", prop, None, attrs, *args)
    assert track.supported_count is None and track.semantic_order is None
    assert not track.attr_groups_agreed and not track.gap_intervals[0].attr_agreed
    assert plan(track) is None


@pytest.mark.parametrize("reason", ["duplicate", "missing", "binding", "no_second_read"])
def test_witnesses_require_independent_agreement_and_resolved_ocr(reason) -> None:
    prop, attrs, owners, native = inputs()
    if reason == "duplicate":
        prop["regions"][0]["table_column_headers"][1] = [1]
        attrs["decisions"]["tables"]["cargo"]["groups"][1] = [1]
    elif reason == "missing":
        del native[1]
    elif reason == "binding":
        attrs["binding"]["proposal_sha256"] = "other"
    else:
        attrs = None
    track = _extract_table_track("cargo", prop, None, attrs, owners, native)
    assert track.supported_count is None and track.semantic_order is None


@pytest.mark.parametrize(
    ("flags", "terminal", "lower", "agreement"),
    [
        ([False], 0, None, None),
        ([True, False], 1, None, None),
        ([True, True, True, False], 3, None, 3),
        ([True] * 4, None, 4, None),
        ([True] * 7, None, 7, None),
    ],
)
def test_contradictory_count_and_overflow(flags, terminal, lower, agreement) -> None:
    prop, *args = inputs()
    track = _extract_table_track("cargo", prop, evidence(flags), *args)
    assert track.exact_count == terminal
    assert track.lower_bound_count == lower
    assert track.corroborated_count == agreement
    assert track.supported_count == terminal
    if terminal == 0:
        assert plan(track) is None


def test_unknown_heading_keeps_count_but_withholds_semantics() -> None:
    prop, attrs, owners, native = inputs()
    native[2] = "unknown"
    track = _extract_table_track("cargo", prop, None, attrs, owners, native)
    assert track.supported_count == 3 and track.semantic_order is None
    with pytest.raises(ValueError, match="matching length"):
        replace(track, semantic_order=("gross_weight",))
    with pytest.raises(ValueError, match="Corroborated heading count"):
        replace(track, exact_count=2)
    with pytest.raises(ValueError, match="indexed slots"):
        replace(track, proposal_col_count=2)
    prop["cargo_columns"][1]["k"] = 2
    with pytest.raises(ValueError, match="contiguous index order"):
        _extract_table_track("cargo", prop, None, attrs, owners, native)


def test_native_record_binding_and_output_directory_guards(tmp_path) -> None:
    addr = ("source", 4)
    row = {"sha256": "source", "page_index": 4, "logical_index": 2, "pdf_id": "bill"}
    page = {
        "source_sha256": "source",
        "source_page_index": 4,
        "page_index": 2,
        "raster_sha256": "image",
    }
    raw = json.dumps(page).encode()
    (tmp_path / "blocks").write_bytes(b"prev" + raw + b"next")
    ref = {
        **row,
        "offset": 4,
        "length": len(raw),
        "file": "blocks",
        "record_sha256": hashlib.sha256(raw).hexdigest(),
        "raster_sha256": "image",
    }
    proposal = {**page, "native_ref": ref}
    line = json.dumps(proposal).encode() + b"\n"
    path = tmp_path / "proposals"
    path.write_bytes(line)
    index = _index_jsonl_by_physical_address(path, "native_ref", {addr})
    assert list(_bound_pages([row], index, tmp_path)) == [(row, proposal, page)]
    assert list(_bound_pages([row], {}, tmp_path)) == [(row, None, None)]
    with pytest.raises(ValueError, match="does not match"):
        list(_bound_pages([{**row, "logical_index": 0}], {addr: line}, tmp_path))
    (tmp_path / "blocks").write_bytes(b"prev" + raw[::-1])
    with pytest.raises(ValueError, match="digest mismatch"):
        list(_bound_pages([row], {addr: line}, tmp_path))
    path.write_bytes(line * 2)
    with pytest.raises(ValueError, match="Duplicate physical address"):
        _index_jsonl_by_physical_address(path, "native_ref", {addr})
    with pytest.raises(FileExistsError, match="new or empty directory"):
        compile_r38_flow_v8_dataset(output_dir=tmp_path)
    assert path.read_bytes() == line * 2
    with pytest.raises(ValueError, match="Unrecognized Flow V8 protocol"):
        CompiledPageRecord.from_dict({"protocol": "unknown"})


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (b"", "Manifest row count mismatch"),
        (b'{"protocol":"other","assigned_split":"train"}', "Mixed protocol"),
        (b'{"protocol":"base","assigned_split":"val"}', "Mixed protocol"),
    ],
)
def test_verified_bytes_also_require_correct_protocol_and_partition(tmp_path, raw, message) -> None:
    fname = "train_pages.jsonl"
    (tmp_path / fname).write_bytes(raw)
    manifest = {
        "protocol": "base_v8_1_cascade",
        "files": {fname: {"sha256": hashlib.sha256(raw).hexdigest(), "rows": 1}},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_compiled_v8_split(tmp_path, "train")
    (tmp_path / fname).write_bytes(raw + b"\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_compiled_v8_split(tmp_path, "train")
