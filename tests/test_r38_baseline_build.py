"""Small synthetic fixtures for the comparison assembler."""

import hashlib
import json

import pytest

from scripts.r38_baseline import build as b


def _entry(name, parent=None):
    row = {
        "documentId": name,
        "sourceDocumentId": "source",
        "joinedRawText": name,
        "joinedRawTextSha256": hashlib.sha256(name.encode()).hexdigest(),
        "pages": [],
        "target": {"billOfLadingNumber": name},
        "private": "do not export",
    }
    if parent:
        row.update(parentDocumentId=parent, layoutId="layout")
    return ("fresh" if parent else "native", row)


_BANK = {"source": {"split_group_id": "group"}}


def test_ext_omission_cannot_hide_equipment_or_booking():
    target = {"bookingNumber": "Ab-1", "containerInformation": [{"equipmentIdentifier": "C.02"}]}
    assert b._shipment_keys(target) == b._shipment_keys(
        {"bookingNumber": "ab1", "containerInformation": [{"equipmentIdentifier": "C02"}]}
    )
    assert {k for k, _ in b._shipment_keys(target)} == {"equipment", "booking"}
    with pytest.raises(ValueError, match="missing training bill"):
        b._shipment_keys(target, training=True)


def test_separated_lineage_and_reproducible_mix(tmp_path, monkeypatch):
    entries = [_entry("N1"), _entry("M2", "N2")]
    monkeypatch.setattr(b, "QUOTA", {"native": 1, "fresh": 1})
    results = []
    for i, items in enumerate((entries, entries[::-1])):
        out = tmp_path / str(i)
        out.mkdir()
        train, keys, info = b._write_mix(items, _BANK, out)
        assert info["maxPerParent"] == 2 and len(keys) == 2
        lineage = out / "lineage.jsonl"
        results.append((train.read_bytes(), lineage.read_bytes()))
        for raw, meta in zip(
            train.read_bytes().splitlines(keepends=True), b.rows(lineage), strict=True
        ):
            assert hashlib.sha256(raw).hexdigest() == meta["rowSha256"]
            row = json.loads(raw)
            assert tuple(row) == b._FIELDS and row["documentId"] == meta["documentId"]
            assert meta["contentSource"] in {"N1", "N2"}
            assert meta["shipmentGroup"] == "group"
        assert not (out / "packets.tmp").exists()
    assert results[0] == results[1]


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        ([_entry("N1"), _entry("M2", "N1")], "reused shipment"),
        ([_entry("N1")], "branch quotas"),
        ([_entry("N1"), _entry("M2", "N2"), _entry("M3", "N2")], "reused shipment"),
    ],
)
def test_parent_and_quota_rejection(tmp_path, entries, message):
    with pytest.raises(ValueError, match=message):
        b._write_mix(entries, _BANK, tmp_path)
    assert not (tmp_path / "train.jsonl").exists()


def test_input_hash_and_duplicate_decisions(tmp_path):
    p = tmp_path / "manifest"
    p.write_text('{"id":"a"}\n')
    digest = b.digest(p)
    b.verify(p, digest)
    q = tmp_path / "redirect"
    q.symlink_to(p)
    with pytest.raises(ValueError, match="input drift"):
        b.verify(q, digest)
    p.write_text(p.read_text() * 2)
    with pytest.raises(ValueError, match="input drift"):
        b.verify(p, digest)
    with pytest.raises(ValueError, match="invalid identifier"):
        b._records(p, "id")


def test_replay_not_accepted_under_another_allocation(monkeypatch):
    _, r = _entry("N1")

    class Task:
        def serialize_target(self, t):
            return json.dumps(t)

    monkeypatch.setattr(b, "task", Task)
    monkeypatch.setattr(b, "check", lambda row: {"drift": True})
    monkeypatch.setattr(b, "adjudicate", lambda row, checks, review: (checks, None))
    d = dict(
        allocation="native",
        sourceDocumentId="source",
        joinedRawTextSha256=r["joinedRawTextSha256"],
        targetSha256=hashlib.sha256(json.dumps(r["target"]).encode()).hexdigest(),
    )
    with pytest.raises(ValueError, match="unapproved replay"):
        b._validate_replay(r, d, "reserve")
    with pytest.raises(ValueError, match="replay gate drift"):
        b._validate_replay(r, d, "native")
    r["target"]["billOfLadingNumber"] = "N2"
    with pytest.raises(ValueError, match="unapproved replay"):
        b._validate_replay(r, d, "native")


def test_placement_bound_to_own_receipt(monkeypatch):
    _, row = _entry("F1", "S1")
    monkeypatch.setattr(b, "check", lambda r: {"location": 3})

    class Task:
        def serialize_target(self, t):
            return json.dumps(t)

    monkeypatch.setattr(b, "task", Task)
    monkeypatch.setattr(b, "adjudicate", lambda r, f, o: ([], [f]))
    d = dict(
        allocation="reserve",
        sourceDocumentId="source",
        documentId="S1",
        joinedRawTextSha256=row["joinedRawTextSha256"],
        targetSha256=hashlib.sha256(json.dumps(row["target"]).encode()).hexdigest(),
        receipts=[{"location": 1}],
    )
    proof = {**d, "proofs": [{"location": 3}], "parentDocumentId": "S1"}
    b._validate_replay(row, d, "reserve", placed=proof)
    for k, v in (
        ("parentDocumentId", "other"),
        ("proofs", d["receipts"]),
        ("targetSha256", "wrong"),
    ):
        with pytest.raises(ValueError, match="placement evidence"):
            b._validate_replay(row, d, "reserve", placed={**proof, k: v})


def test_replay_rejects_modified_manifest(tmp_path):
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="input drift"):
        b.eligible(tmp_path)
    (tmp_path / "summary.json").write_text("{}")
    with pytest.raises(ValueError, match="input drift"):
        b._layout_receipts(tmp_path, tmp_path, tmp_path, tmp_path)
