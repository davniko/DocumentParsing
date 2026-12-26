"""Synthetic, anonymous fixtures for history provenance and exclusion checks."""

import json
from copy import deepcopy
from zipfile import ZipFile

import pytest

from scripts.r38_supervision import history as h
from scripts.r38_supervision import history_evidence as e


def page(i, text, *, role="F", start=0, view="native_exact"):
    return {
        "page_index": i,
        "width": 200,
        "height": 100,
        "role": role,
        "owner": ["f", start],
        "view": view,
        "lines": [
            {"index": 0, "text": "", "bbox": [1, 2, 3, 4]},
            {"index": 1, "text": text, "bbox": [10, 20, 100, 30]},
        ],
    }


def native_case():
    pages = {
        0: page(0, "ab"),
        1: page(1, "cd", role="R"),
        2: page(2, "ab", role="L"),
        3: page(3, "ef", role="R"),
    }
    original = [e.snapshot(p) for p in pages.values()]
    fingerprint = e.native_fingerprint(original)
    native = {"pages": original, "nativeFingerprint": fingerprint, "documentId": "test"}

    def edit(key, replacement, *indices):
        return {
            "owner": key,
            "text": replacement,
            "spans": [
                {
                    "page": i,
                    "region": 1,
                    "expected": pages[i]["lines"][1]["text"],
                    "start": 0,
                    "end": 2,
                }
                for i in indices
            ],
        }

    proof = {
        "documentId": "test",
        "sourceFingerprint": fingerprint,
        "proof": [
            edit("plan:1", "XX-99", 0, 1),
            edit("plan:2", "YY-88", 2, 1),
            edit("plan:3", "XX-99", 0, 3),
        ],
    }
    del pages[3]
    return pages, native, proof


def test_full_edited_span_or_no_location():
    pages, native, proof = native_case()
    edits, replacements, support = e.proof_occurrences(pages, native, proof)
    assert len(edits) == 1
    assert [s["page_index"] for s in edits[0]["spans"]] == [0, 1]
    assert support["unselected_spans"] == support["legal_spans"] == 1
    assert support["excluded_edits"] == 2
    assert replacements["YY88"] == [("ABCD", None)]
    # An out-of-scope conflicting value blocks uniqueness without giving a location.
    (row,) = e.gold_proposals({"billOfLadingNumber": "xx99"}, {}, replacements)
    assert row["status"] == "ambiguous_original"
    assert len(row["occurrences"]) == 1
    assert row["proposed_start"] is None


@pytest.mark.parametrize("change", ["text", "box", "line", "fingerprint", "scope", "end", "sha"])
def test_native_tamper(change):
    pages, native, proof = native_case()
    if change == "text":
        pages[0]["lines"][0]["text"] = " "
    elif change == "box":
        pages[0]["lines"][1]["bbox"] = [5, 5, 6, 6]
    elif change == "line":
        pages[1]["lines"].reverse()
    elif change == "fingerprint":
        proof["sourceFingerprint"] = "other"
    elif change == "scope":
        proof["proof"][2]["spans"][1]["expected"] = "zz"
    elif change == "end":
        proof["proof"][0]["spans"][0]["end"] = 100
    else:
        proof["documentId"] = "another"
    with pytest.raises(ValueError):
        e.proof_occurrences(pages, native, proof)


def test_repeated_values_and_same_path_agreement():
    target = {
        "billOfLadingNumber": "B-234",
        "containerInformation": [
            {"equipmentIdentifier": "X-234", "sealNumbers": ["Y-789"]},
            {"equipmentIdentifier": "Z-345", "sealNumbers": ["Y789"]},
        ],
    }
    old = {
        "billOfLadingNumber": "AA-55",
        "containerInformation": [
            {"equipmentIdentifier": "CC-66", "sealNumbers": ["DD-77"]},
            {"equipmentIdentifier": "BB-22", "sealNumbers": ["DD-77"]},
        ],
    }
    loc = {"owner": ["f", 0]}
    rows = e.gold_proposals(
        target,
        old,
        {
            "B234": [("AA55", loc), ("AA55", loc)],
            "Y789": [("DD77", loc)],
            "X234": [("BB22", loc)],
            "Z345": [("CC66", loc)],
        },
    )
    assert len(rows[0]["occurrences"]) == 2 and rows[0]["corroborated_control"]
    assert [r["r27_same_path"] for r in rows[1::2]] == ["disagrees", "disagrees"]
    for r in rows[2::2]:
        assert r["reasons"] == ["duplicate_target_value"] and r["proposed_start"] is None
    assert not any(r["corroborated_control"] for r in rows[1:])


@pytest.mark.parametrize(
    ("value", "replacement", "status"),
    [
        ("A", [("abcd", None)], "short_target"),
        ("ABCD", [], "missing_edit"),
        ("ABCD", [("AB", None)], "short_original"),
        ("ABCD", [("ABCD", None)], "outside_scope"),
        ("ABCD", [("ABCD", {"owner": ["s", 0]}), ("ABCD", {"owner": ["s", 1]})], "ambiguous_start"),
    ],
)
def test_incomplete_inversion(value, replacement, status):
    (row,) = e.gold_proposals({"billOfLadingNumber": value}, {}, {value: replacement})
    assert row["status"] == status and row["proposed_start"] is None


def test_silver_native_offsets_and_untrusted_embedded_view():
    pages = {3: page(3, "😀: A\u2013b 12 / AB-12", start=3)}
    target = {"billOfLadingNumber": "Ab12"}
    (row,) = e.silver_proposals(target, pages, [3])
    assert row["proposed_start"] == 3
    assert [r["spans"][0] for r in row["occurrences"]] == [
        {"page_index": 3, "native_idx": 1, "start": 3, "end": 9},
        {"page_index": 3, "native_idx": 1, "start": 12, "end": 17},
    ]
    assert e.silver_view(pages[3], None) == "no_attached_ocr"
    assert e.silver_view(pages[3], {}) == "page_not_attached"
    snapshot = e.snapshot(pages[3])
    assert e.silver_view(pages[3], {3: snapshot}) == "native_exact"
    snapshot["regions"].pop(0)
    assert e.silver_view(pages[3], {3: snapshot}) == "same_nonblank_text_boxes"
    snapshot["regions"][0]["text"] = "entirely different"
    pages[3]["view"] = e.silver_view(pages[3], {3: snapshot})
    (row,) = e.silver_proposals(target, pages, [3])
    assert row["proposed_start"] is None


def test_silver_ambiguous_starts_and_excluded_terms():
    target = {
        "billOfLadingNumber": "xx99",
        "containerInformation": [{"equipmentIdentifier": "abcd", "sealNumbers": ["mn-33", "qq11"]}],
    }
    pages = {
        0: page(0, "xx99"),
        1: page(1, "ABCD", start=1),
        2: page(2, "QDmn33", role="R", start=1),
        3: page(3, "QQ11", role="L", start=1),
    }
    rows = e.silver_proposals(target, pages, [0, 1])
    assert rows[0]["proposed_start"] == 0
    assert rows[1]["reasons"] == ["bill_anchor_conflict"]
    assert rows[2]["reasons"] == ["embedded_or_conflicting_view"]
    assert rows[3]["legal_hits"] == 1 and not rows[3]["occurrences"]
    pages[1] = page(1, "XX99 ABCD", start=1)
    rows = e.silver_proposals(target, pages, [0, 1])
    assert all(r["proposed_start"] is None for r in rows)
    assert rows[0]["reasons"] == ["ambiguous_start"]
    assert rows[1]["reasons"] == ["no_unambiguous_bill_anchor"]
    with pytest.raises(ValueError):
        e.silver_proposals(target, pages, [0])


def test_silver_invalid_unicode_projection():
    # An ASCII S can match the second half of an uppercase ß expansion.
    (row,) = e.silver_proposals({"billOfLadingNumber": "S123"}, {0: page(0, "ß123")}, [0])
    assert row["unmappable_hits"] == 1 and row["proposed_start"] is None


def test_version_and_source_binding():
    base = {
        "target_ref": {"file": "r34v2_silver_labels.jsonl"},
        "source_document_id": "pdf_x",
        "staged_sha256": "x",
        "label_source": "r34v2_silver",
    }
    record = {
        "target": {},
        "pdf_id": "pdf_x",
        "source_document_id": "pdf_x",
        "parse_ok": True,
        "loop_stopped": False,
    }
    assert h.target_version(base, record) == "r34v2_silver"
    for change in ({"source_document_id": "pdf_y"}, {"loop_stopped": True}, {"parse_ok": False}):
        with pytest.raises(ValueError):
            h.target_version(base, record | change)
    with pytest.raises(ValueError):
        h.target_version(base | {"staged_sha256": "y"}, record)


@pytest.mark.parametrize("mutate", ["owner", "split", "use", "target"])
def test_original_selection_only(monkeypatch, mutate):
    baseline = {
        "sha256": "f",
        "split": "train",
        "label_source": "none",
        "family_group_id": "family",
    }
    member = {
        "sha256": "f",
        "page_index": 3,
        "artwork": "primary",
        "role": "F",
        "owner": ["f", 3],
        "training_approved": False,
        "split": "train",
        "use": "bill",
    }
    bill = {
        **member,
        "family_group_id": "family",
        "group_id": "group",
        "legacy_source_grade": "none",
        "occurrences": [member, {"artwork": "repeat"}, {"artwork": "reserved"}],
    }
    primary = {**member, "raster_only": False}
    tables = {
        "train_bills.jsonl": [bill],
        "train_pages.jsonl": [primary, {"use": "local"}],
        "val_bills.jsonl": [],
        "val_pages.jsonl": [],
    }
    monkeypatch.setattr(
        h,
        "pinned",
        lambda path: h.encode(baseline if path.name == "manifest.jsonl" else {"files": {}}),
    )
    monkeypatch.setattr(h.store, "table", lambda root, name, files: tables[name])
    assert h.load_scope()["f"]["starts"] == [3]
    if mutate == "owner":
        primary["owner"] = ["f", 0]
    if mutate == "split":
        baseline["split"] = "val"
    if mutate == "target":
        bill["legacy_source_grade"] = "gold_real"
    if mutate == "use":
        primary["use"] = "local"
    with pytest.raises(ValueError):
        h.load_scope()


def test_staged_ocr_requires_original_ordinal_and_digest(tmp_path):
    obs = page(1, "line")
    receipt = {
        "source_sha256": "staged",
        "document_id": "pdf_staged",
        "page_index": 1,
        "raster": {"raster_sha256": "render"},
        "result": obs,
    }
    baseline = {
        "archive": "archive.zip",
        "split": "val",
        "sha256": "original",
        "staged_sha256": "staged",
        "observations_by_page": [{"receipt": "compact"}, {"receipt": "original"}],
    }
    payload = h.encode(receipt)
    meta = {
        "archive": str(h.BASE / "archive.zip"),
        "path": "original",
        "page_index": 1,
        "page_sha256": h.sha(payload),
        "raster_sha256": "render",
        "owner": ["original", 1],
        "role": "F",
        "clockwise_degrees": 0,
        "nonblank_lines": 1,
    }
    with ZipFile(tmp_path / "archive.zip", "w") as archive:
        archive.writestr("original", payload)
        archive.writestr("compact", payload)
    with ZipFile(tmp_path / "archive.zip") as archive:
        assert h.page_ocr(meta, baseline, {"val": archive})["page_index"] == 1
        for update in ({"path": "compact"}, {"page_sha256": "bad"}, {"raster_sha256": "bad"}):
            with pytest.raises(ValueError):
                h.page_ocr(meta | update, baseline, {"val": archive})
        with pytest.raises(ValueError):
            h.page_ocr(meta, baseline | {"staged_sha256": "original"}, {"val": archive})


def test_release_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(h, "BASE", tmp_path)
    for split in ("train", "val"):
        with ZipFile(tmp_path / f"pages-{split}.zip", "w"):
            pass
    folder = tmp_path / "history"

    def records(archives, counts):
        for key in h.TABLES:
            yield key, {"kind": key}

    def interrupted(archives, counts):
        yield from records(archives, counts)
        raise ValueError("unverified proofs")

    monkeypatch.setattr(h, "collect", interrupted)
    with pytest.raises(ValueError, match="unverified"):
        h.run("build", folder)
    assert not folder.exists()
    monkeypatch.setattr(h, "collect", records)
    result = h.run("build", folder)
    assert result == h.run("verify", folder) == h.run("build", folder)
    table = folder / "sources.jsonl"
    original = table.read_bytes()
    table.write_bytes(original + b"{}\n")
    with pytest.raises(ValueError, match="Trailing"):
        h.run("verify", folder)
    forged = deepcopy(result)
    table.write_bytes(b"{}\n")
    forged["files"][table.name] = h.sha(table.read_bytes())
    (folder / "summary.json").write_text(json.dumps(forged))
    with pytest.raises(ValueError, match="Changed sources"):
        h.run("build", folder)
    table.write_bytes(original)
    with pytest.raises(ValueError, match="summary"):
        h.run("verify", folder)
    (folder / "unknown").touch()
    with pytest.raises(ValueError, match="incomplete"):
        h.run("verify", folder)
