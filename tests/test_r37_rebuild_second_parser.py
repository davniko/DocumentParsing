"""Cross-parser tests on generated documents, with no corpus dependency."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path

import pypdf
import pytest
from pypdf.generic import DictionaryObject, NameObject, NumberObject

from scripts.r37_rebuild import second_parser as parser


def rotated_pdf() -> bytes:
    buffer = io.BytesIO()
    with pypdf.PdfWriter() as writer:
        angles = [0, 90, 180, 270, 360, -90]
        for angle in angles:
            page = writer.add_blank_page(width=100, height=100)
            page[NameObject("/Rotate")] = NumberObject(angle)
        pages = writer.root_object["/Pages"]
        assert isinstance(pages, DictionaryObject)
        # Some real sources use a legal indirect scalar for the page count.
        pages[NameObject("/Count")] = writer._add_object(NumberObject(len(angles)))
        writer.write(buffer)
    return buffer.getvalue()


def source(data: bytes) -> parser.Row:
    return {
        "path": "unused.pdf",
        "sha256": parser.sha(data),
        "size": len(data),
        "pool": "local",
        "cohort": "other",
        "declared_counts": [],
        "manifest_pages": 6,
        "observed_rotations": [0, 90, 180, 270, 0, 270],
    }


def test_full_rotations_indirect_count_and_unknown_history(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = rotated_pdf()
    monkeypatch.setattr(Path, "read_bytes", lambda self: raw)
    record = parser.audit(source(raw))
    assert record["hold"] is False
    assert record["pdfium"]["rotations"] == record["pypdf"]["rotations"]
    assert record["pypdf"]["raw_rotations"] == [0, 90, 180, 270, 360, -90]
    assert all(type(a) is int for a in record["pypdf"]["raw_rotations"])
    assert record["pypdf"]["root_count"] == 6
    assert parser.summarize([record])["no_declaration"] == 1
    with pytest.raises(ValueError, match="bytes changed"):
        parser.audit({**source(raw), "sha256": "0" * 64})


def test_damage_detected_even_when_primary_recovers() -> None:
    raw = rotated_pdf()
    for payload, expected in (
        (raw[: raw.rfind(b"%%EOF")], "missing_eof"),
        (raw + b"startxref\n42\n", "incomplete_revision"),
    ):
        result = parser.read_primary(payload)
        assert result["pages"] == 6
        reasons = parser.decision(
            source(payload), result, parser.read_secondary(payload), parser.trailer(payload)
        )
        assert expected in reasons
    assert parser.trailer(raw + b"\0 \n")["suffix_nonpadding_bytes"] == 0
    assert parser.trailer(raw + b"tail")["suffix_nonpadding_bytes"] == 4


def test_broken_pdf_held_by_both_parsers() -> None:
    raw = b"invalid"
    reasons = parser.decision(
        source(raw), parser.read_primary(raw), parser.read_secondary(raw), parser.trailer(raw)
    )
    assert {"pypdf_error", "pdfium_error", "missing_eof"} <= set(reasons)


@pytest.mark.parametrize("angle", [45, 360.0, False, None])
def test_bad_rotation(angle: int) -> None:
    with pytest.raises(ValueError, match="rotation"):
        parser.normalized(angle)


def test_separate_count_and_rotation_disagreements() -> None:
    raw = rotated_pdf()
    item = source(raw)
    end = parser.trailer(raw)
    primary = parser.read_primary(raw)
    secondary = parser.read_secondary(raw)
    primary["rotations"][0] = 90
    secondary["rotations"][3] = 0
    assert set(parser.decision(item, primary, secondary, end)) == {
        "pdfium_observation_conflict",
        "pypdf_rotation_conflict",
    }
    primary["rotations"][0] = 0
    item["declared_counts"] = [6, 8]
    secondary.update(root_count=8, pages=4)
    assert set(parser.decision(item, primary, secondary, end)) == {
        "historical_count_conflict",
        "page_tree_count_conflict",
        "pypdf_count_conflict",
    }
    secondary.update(root_count=6, pages=6, rotations=primary["rotations"])
    secondary["warnings"] = {"truncated": 1}
    item["declared_counts"] = []
    assert parser.decision(item, primary, secondary, end) == ["parser_truncation_warning"]


def test_parser_failure_classified_and_dependency_error_aborts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logger = logging.getLogger("pypdf")
    old = (list(logger.handlers), logger.propagate)
    error: Exception = pypdf.errors.PdfReadError("Could not read Boolean object")

    def failing_reader(*args: object, **kwargs: object) -> None:
        raise error

    monkeypatch.setattr(pypdf, "PdfReader", failing_reader)
    assert parser.read_secondary(b"")["detail"] == "invalid_boolean"
    error = pypdf.errors.DependencyError("Missing cryptography")
    with pytest.raises(pypdf.errors.DependencyError):
        parser.read_secondary(b"")
    assert old == (logger.handlers, logger.propagate)


def encoded(value: object) -> bytes:
    return json.dumps(value).encode() + b"\n"


def test_duplicate_or_invalid_catalog_rejected() -> None:
    history = {"catalog_document_id": "a", "initial": {"document_page_count": 1}, "final": None}
    with pytest.raises(ValueError, match="Duplicate"):
        parser.catalog_pages(encoded(history) * 2)
    with pytest.raises(ValueError, match="Invalid"):
        parser.catalog_pages(encoded({**history, "final": {"document_page_count": False}}))


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("ok", ""),
        ("duplicate", "Repeated original"),
        ("stale", "Wrong local page receipt"),
        ("page_duplicate", "Missing or out-of-order"),
        ("page_missing", "Incomplete"),
        ("orphan", "Unlinked"),
        ("path_escape", "Unexpected source path"),
        ("bad_catalog", "catalog changed"),
    ],
)
def test_manifest_boundaries(case: str, message: str, monkeypatch: pytest.MonkeyPatch) -> None:
    history = encoded(
        {
            "catalog_document_id": "a",
            "initial": {"document_page_count": 3},
            "final": {"document_page_count": 2},
        }
    )
    files = {
        parser.CATALOG: history,
        parser.INVENTORY: encoded(
            {"cat_digest": "" if case == "bad_catalog" else parser.sha(history)}
        ),
    }
    for pool in ("local", "upstream"):
        root = parser.DATA / pool
        orig = root / "originals" / "generated.pdf"
        path = "../bad" if case == "path_escape" else str(orig.relative_to(parser.ROOT))
        manifest = encoded(
            {
                "sha256": pool,
                "size": 10,
                "path": path,
                "cohort": "other",
                "format": "pdf",
                "pages": 2,
                "historical_labels": ["a"],
            }
        ) + encoded({"sha256": pool + "_image", "format": "png"})
        if case == "duplicate":
            manifest *= 2
        pages = encoded({"sha256": pool, "page_index": 0, "rotation": 0})
        if case != "page_missing":
            pages += encoded(
                {"sha256": pool, "page_index": 0 if case == "page_duplicate" else 1, "rotation": 90}
            )
        pages += encoded({"sha256": pool + "_image", "page_index": 0})
        if case == "orphan":
            pages += encoded({"sha256": "orphan", "page_index": 0, "rotation": 0})
        files[root / "manifest.jsonl"] = manifest
        files[root / "pages.jsonl"] = pages
        files[root / "pages.json"] = encoded(
            {
                "manifest_sha256": parser.sha(manifest),
                "pages_sha256": "" if case == "stale" else parser.sha(pages),
            }
        )

    def data(path: Path) -> bytes:
        return files[path]

    monkeypatch.setattr(Path, "read_bytes", data)
    if message:
        with pytest.raises(ValueError, match=message):
            parser.load_inputs()
    else:
        selected, receipts = parser.load_inputs()
        assert [x["sha256"] for x in selected] == ["local", "upstream"]
        assert selected[1]["declared_counts"] == [2, 3]
        assert selected[0]["observed_rotations"] == [0, 90]
        assert receipts["catalog_sha256"] == parser.sha(history)
