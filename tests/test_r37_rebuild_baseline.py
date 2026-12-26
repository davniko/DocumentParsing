"""Regression cases for archiving the original R37 training inputs."""

from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import pytest

from scripts.r37_rebuild import baseline as archive


def write_records(root: Path, rel: Path, *records: archive.Row) -> None:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"".join(archive.encode(r) for r in records))


def links(counts: list[int], intended: list[int]) -> list[archive.Row]:
    return [
        {"compiled_index": i, "tree_regions": counts[p], "ocr_regions": counts[i]}
        for i, p in enumerate(intended)
    ]


def observations(counts: list[int]) -> list[archive.Row]:
    return [{"original_index": i, "nonblank": count} for i, count in enumerate(counts)]


@pytest.mark.parametrize(
    ("counts", "intended", "quarantine"),
    [
        ([4, 3], [0, 1], set()),
        ([13, 9, 8, 15], [0, 2, 3], {1}),
        ([13, 1, 8, 15], [0, 2, 3], set()),
        ([13, 9, 9, 9], [0, 2], {1, 3}),
        ([13, 9, 9], [0], {1, 2}),
    ],
)
def test_ordinal_survival_including_equal_counts(
    counts: list[int], intended: list[int], quarantine: set[int]
) -> None:
    refs = links(counts, intended)
    assert archive.bind_pages(refs, observations(counts), quarantine) == intended
    for i, ref in enumerate(refs):
        assert ref["original_index"] == intended[i]
        assert ref["attached_ocr_index"] == i
        assert ref["quarantined"] == (intended[i] != i)
        assert ref["attached_ocr_was_quarantined"] == (i in quarantine)


@pytest.mark.parametrize(
    ("counts", "quarantine"),
    [
        ([3, 6], set()),
        ([4, 2], set()),
        ([5, 5], {0}),
        ([4, 7], {2}),
    ],
)
def test_invalid_cover_count_or_quarantine(counts: list[int], quarantine: set[int]) -> None:
    with pytest.raises(ValueError):
        archive.bind_pages(links(counts, [0, 1]), observations(counts), quarantine)


def test_tampered_mapping_is_rejected_without_repair() -> None:
    refs = links([7, 3, 7], [0, 2])
    raw = observations([7, 3, 7])
    intended = archive.bind_pages(refs, raw, {1})
    bill = {
        "pages": intended,
        "quarantined": True,
        "observations_by_page": raw,
        "page_links": refs,
        "excluded_by_ledger": [1],
    }
    archive.check_links(bill)
    refs[1]["attached_ocr_index"] = 2
    with pytest.raises(ValueError, match="binding"):
        archive.check_links(bill)
    assert refs[1]["attached_ocr_index"] == 2
    refs[1]["ocr_regions"] = 7
    with pytest.raises(ValueError, match="count"):
        archive.check_links(bill)


def test_target_precedence_and_legacy_source_preservation(tmp_path: Path) -> None:
    old = Path("legacy.jsonl")
    write_records(tmp_path, archive.GOLD, {"sourceDocumentId": "source", "target": {}})
    write_records(
        tmp_path,
        archive.PARENT,
        {"documentId": "source", "status": "ok"},
        {"documentId": "supplement", "status": "failed"},
    )
    write_records(
        tmp_path,
        old,
        {"documentId": "staged", "target": {}},
        {"pdf_id": "legacy", "target": {}},
        {"pdf_id": "supplement", "target": {}},
    )
    write_records(
        tmp_path,
        archive.SILVER,
        {"pdf_id": "legacy", "parse_ok": False, "target": {}},
        {"pdf_id": "supplement", "parse_ok": True, "target": {}},
    )
    labels = archive.label_sources(tmp_path, [old, archive.SILVER])
    prime = archive.resolve_label(labels, "staged", "source")
    assert prime["label_source"] == "gold_real"
    assert prime["candidate_parent_ref"]["line"] == 1
    assert archive.resolve_label(labels, "legacy", "legacy")["target_ref"] == {
        "file": "legacy.jsonl",
        "line": 2,
    }
    assert archive.resolve_label(labels, "supplement", "supplement")["target_ref"] == {
        "file": archive.SILVER.as_posix(),
        "line": 2,
    }
    assert archive.resolve_label(labels, "missing", "missing")["label_source"] == "none"


def test_verify_tree_and_clerk_alignment(tmp_path: Path) -> None:
    labels: dict[str, dict[str, archive.Row]] = {"gold": {}, "silver": {}, "parent": {}}
    source = {
        "pdf_id": "pdf_" + "1" * 64,
        "source_document_id": "source",
        "split": "val",
        "style": {},
    }
    tree = {"page_index": 0, "total_pages": 1, "n_regions_total": 4, "page_archetype": "cover_p0"}
    write_records(
        tmp_path,
        archive.FLOW / "flow_v61_val_docs.jsonl",
        {**source, "family_group_id": "family", "pages": [tree]},
    )
    write_records(tmp_path, archive.FLOW / "flow_v61_val_pages.jsonl", {"style": {}, "page": tree})
    compiled = archive.DECOUPLED / "decoupled_val_pages.jsonl"
    row = {
        **source,
        "page_index": 0,
        "total_pages": 1,
        "guillotine_page": tree,
        "label_source": "none",
        "clerk_style": {"mode": "example"},
        "clerk_blocks": [],
        "meta": {
            "n_ocr_regions": 4,
            "n_clerk_typed_lines": 1,
            "n_blank_form_lines": 3,
            "n_active_clerk_blocks": 0,
        },
    }
    write_records(tmp_path, compiled, row)
    (bill,) = archive.stored_bills(tmp_path, "val", labels)
    assert bill["page_links"][0]["stage2a_cover"]
    assert not bill["page_links"][0]["stage2b_positive"]
    change: archive.Row
    for change in (
        {"split": "train"},
        {"page_index": 1},
        {"guillotine_page": {}},
        {"label_source": "gold_real"},
        {"clerk_style": {}},
        {"clerk_blocks": [{}]},
    ):
        write_records(tmp_path, compiled, {**row, **change})
        with pytest.raises(ValueError, match="mismatch"):
            list(archive.stored_bills(tmp_path, "val", labels))
    write_records(tmp_path, compiled, row, row)
    with pytest.raises(ValueError, match="Trailing"):
        list(archive.stored_bills(tmp_path, "val", labels))


def test_corrupt_native_receipt_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(archive, "ROOT", tmp_path)
    pdf = "pdf_" + "a" * 64
    rel = Path("native") / pdf / "1/123/native.json"
    receipt = Path("pages") / pdf / "000001.json"
    native = b'{"version":1}'
    (tmp_path / rel).parent.mkdir(parents=True)
    (tmp_path / rel).write_bytes(native)
    row = {
        "source_sha256": "a" * 64,
        "document_id": pdf,
        "page_index": 0,
        "result": {
            "native_path": rel.as_posix(),
            "native_sha256": archive.digest(native),
            "coordinate_image_sha256": "b" * 64,
            "lines": [{"text": " ", "bbox": [0, 0, 1, 1]}],
        },
    }
    write_records(tmp_path, receipt, row)
    frame = {
        "receipt_sha256": archive.file_digest(tmp_path / receipt),
        "page_index": 0,
        "native_sha256": archive.digest(native),
        "raster_sha256": "b" * 64,
        "recognized_lines": 1,
    }
    members: dict[str, bytes] = {}
    result = archive.load_receipt(Path("."), pdf, 0, frame, members)
    assert result["nonblank"] == 0 and members[rel.as_posix()] == native
    (tmp_path / rel).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Native OCR"):
        archive.load_receipt(Path("."), pdf, 0, frame, {})
    row["page_index"] = 1
    write_records(tmp_path, receipt, row)
    with pytest.raises(ValueError, match="ordinal"):
        archive.load_receipt(Path("."), pdf, 0, frame, {})


def test_changed_zip_member_fails_verification(tmp_path: Path) -> None:
    write_records(
        tmp_path,
        Path("index.jsonl"),
        {
            "location": "pages-train.zip",
            "source": "receipt.json",
            "sha256": archive.digest(b"expected"),
        },
    )
    with ZipFile(tmp_path / "pages-train.zip", "w") as archive_file:
        archive_file.writestr("receipt.json", b"incorrect")
    with pytest.raises(ValueError, match="ZIP entry"):
        archive.verify(tmp_path)


def test_failed_build_never_publishes_or_overwrites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(dest: Path) -> None:
        (dest / "partial").write_bytes(b"partial bytes")
        raise ValueError("unverified")

    monkeypatch.setattr(archive, "build", fail)
    target = tmp_path / "baseline"
    with pytest.raises(ValueError, match="unverified"):
        archive.publish(target)
    assert list(tmp_path.iterdir()) == []
    target.mkdir()
    (target / "existing").write_bytes(b"unchanged")
    with pytest.raises(FileNotFoundError):
        archive.publish(target)
    assert (target / "existing").read_bytes() == b"unchanged"
