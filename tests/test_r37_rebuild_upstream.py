"""Offline R37 acquisition and source reconciliation controls."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import astuple, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from botocore.exceptions import ClientError
from PIL import Image

from scripts.r37_rebuild import upstream as up

NOW = datetime(2026, 12, 22, tzinfo=UTC)
RAW = up.PREFIX + "OLD-dataset/01_raw/doc-classification-data (processing)/blc/img/"


def source(name: str, data: bytes = b"abc") -> up.Object:
    tag = hashlib.md5(data, usedforsecurity=False).hexdigest()
    return up.Object(name, len(data), tag, NOW.isoformat(), "STANDARD")


def response(obj: up.Object, data: bytes) -> dict:
    return {
        "ContentLength": obj.size,
        "ETag": f'"{obj.etag}"',
        "LastModified": NOW,
        "Body": io.BytesIO(data),
    }


def item(obj: up.Object) -> dict:
    return {
        "Key": obj.key,
        "Size": obj.size,
        "ETag": f'"{obj.etag}"',
        "LastModified": NOW,
        "StorageClass": "STANDARD",
    }


def test_paginated_listing_joins_prefixes_and_root_in_key_order():
    client = Mock()
    client.get_bucket_versioning.return_value = {}
    root = source("root.txt")
    first, second, other = source(up.PREFIX + "1.pdf"), source(up.PREFIX + "2.pdf"), source("z/3")

    def paginate(*, Bucket, Delimiter=None, Prefix=None):
        assert Bucket == up.BUCKET
        if Delimiter == "/":
            yield {"CommonPrefixes": [{"Prefix": up.PREFIX}], "Contents": [item(root)]}
            yield {"CommonPrefixes": [{"Prefix": "z/"}]}
        elif Prefix == up.PREFIX:
            yield {"Contents": [item(first)]}
            yield {"Contents": [item(second)]}
        else:
            assert Prefix == "z/"
            yield {"Contents": [item(other)]}

    client.get_paginator.return_value.paginate.side_effect = paginate
    stats, retained = up.inventory(client, 2)
    assert retained == [first, second]
    assert stats == {
        "objects": 4,
        "by_prefix": {"data-processing": 2, "z": 1},
        "sha256_listing": up.sha(up.encode([astuple(x) for x in (first, second, root, other)])),
    }
    with pytest.raises(up.AcquisitionError, match="listing changed"):
        up.validate_listing(stats, retained)
    with pytest.raises(up.AcquisitionError, match="repeated data-processing"):
        up.validate_listing({k: up.audit_reference("s3.json")[k] for k in stats}, [first, first])


def test_bucket_version_change_requires_new_snapshot():
    client = Mock()
    client.get_bucket_versioning.return_value = {"Status": "Enabled"}
    with pytest.raises(up.AcquisitionError, match="versioning changed"):
        up.inventory(client, 1)
    client.get_paginator.assert_not_called()


def catalog() -> dict:
    return {
        "catalog_document_id": "source-1",
        "document_filename": "full-uuid.pdf",
        "initial": {"dummy": {"is_dummy": False}, "document_page_count": 1},
        "status": "retained_final",
        "final": {"final_classification_label": "blc"},
        "s3_source_aliases": [],
        "local_snapshot_aliases": [],
    }


def test_exact_name_handles_mirrors_and_rejects_uuid_and_byte_collisions():
    doc = catalog()
    one = source("path/full-uuid.pdf")
    mirror = source("stage/full-uuid.pdf")
    wrong = source("other/wrong-uuid.pdf")
    links = up.index_catalog([doc], {x.key: x for x in [one, mirror, wrong]}, {})
    assert set(links) == {one.key, mirror.key}
    assert links[one.key] == links[mirror.key]
    assert links[one.key][0]["recovered_by_exact_name"]
    with pytest.raises(up.AcquisitionError, match="Missing catalog"):
        up.index_catalog([doc], {wrong.key: wrong}, {})
    with pytest.raises(up.AcquisitionError, match="Conflicting"):
        up.index_catalog([doc], {one.key: one, mirror.key: replace(mirror, size=4)}, {})
    doc["local_snapshot_aliases"] = [{"snapshot_record": {"source_sha256": "different"}}]
    with pytest.raises(up.AcquisitionError, match="Local catalog"):
        up.index_catalog([doc], {one.key: one}, {one.signature: "observed"})


@pytest.mark.parametrize("change", ["tag", "body", "truncated", "long", "size", "time", "version"])
def test_failed_conditional_integrity_never_publishes(change, tmp_path):
    obj = source("sensitive.pdf")
    payload = {"truncated": b"a", "long": b"abcd", "body": b"xyz"}.get(change, b"abc")
    result = response(obj, payload)
    result.update(
        {
            "tag": {"ETag": "new"},
            "size": {"ContentLength": 4},
            "time": {"LastModified": NOW + timedelta(days=1)},
            "version": {"VersionId": "changed"},
        }.get(change, {})
    )
    client = Mock()
    client.get_object.return_value = result
    with pytest.raises(up.AcquisitionError) as caught:
        up.cache_one(client, obj, tmp_path)
    assert result["Body"].closed
    assert obj.key not in str(caught.value)
    assert not list(tmp_path.iterdir())


def test_precondition_failure_not_retried_without_condition(tmp_path):
    obj = source("sensitive.pdf")
    client = Mock()
    client.get_object.side_effect = ClientError(
        {"Error": {"Code": "PreconditionFailed", "Message": obj.key}}, "GetObject"
    )
    with pytest.raises(up.AcquisitionError) as caught:
        up.cache_one(client, obj, tmp_path)
    assert obj.key not in str(caught.value)
    client.get_object.assert_called_once_with(
        Bucket=up.BUCKET, Key=obj.key, IfMatch=f'"{obj.etag}"'
    )


def test_shared_aliases_and_resume_guard_against_tampering(tmp_path):
    a = source("private/one")
    b = source("private/two")
    client = Mock()
    client.get_object.side_effect = lambda **kw: response(a, b"abc")
    found, stats = up.acquire(client, [a, b], tmp_path, 2)
    assert stats["reads"] == 2
    assert found[a.key] == found[b.key] == (up.sha(b"abc"), "bin")
    assert len(list((tmp_path / "originals").iterdir())) == 1
    assert len(list((tmp_path / "receipts").iterdir())) == 2
    again, stats = up.acquire(None, [a, b], tmp_path, 2)
    assert stats["reads"] == 0 and again == found
    with pytest.raises(up.AcquisitionError, match="different object"):
        up.cache_one(None, replace(a, modified="changed"), tmp_path)
    next((tmp_path / "originals").iterdir()).write_bytes(b"bad")
    with pytest.raises(up.AcquisitionError, match="Corrupt local"):
        up.cache_one(None, a, tmp_path)


def test_interrupted_receipt_can_be_reacquired(tmp_path):
    obj = source("private/key")
    client = Mock()
    client.get_object.side_effect = lambda **kw: response(obj, b"abc")
    publish = up.atomic_publish_bytes

    def interrupt(path, payload):
        if path.parent.name == "receipts":
            raise OSError("interrupted")
        return publish(path, payload)

    with patch.object(up, "atomic_publish_bytes", side_effect=interrupt), pytest.raises(OSError):
        up.cache_one(client, obj, tmp_path)
    with pytest.raises(up.AcquisitionError, match="Missing receipt"):
        up.cache_one(None, obj, tmp_path)
    assert up.cache_one(client, obj, tmp_path) == (up.sha(b"abc"), "bin", True)
    assert len(list((tmp_path / "originals").iterdir())) == 1


def test_file_types_and_single_and_multiframe_images(tmp_path):
    img = Image.new("RGB", (21, 23), "white")
    for fmt in ["jpg", "png", "pdf"]:
        p = tmp_path / f"img.{fmt}"
        img.save(p)
        assert up.payload_suffix(p.read_bytes()) == fmt
        assert up.inspect_source(p) == ("pdf" if fmt == "pdf" else "image", 1, None)
    p = tmp_path / "img.tiff"
    img.save(p, save_all=True, append_images=[img])
    assert up.inspect_source(p) == ("image", 2, None)
    p = tmp_path / "image.jpg"
    p.write_bytes(b"invalid")
    fmt, n, reason = up.inspect_source(p)
    assert (fmt, n) == ("unreadable", 0) and reason.startswith("image_decode")
    x = tmp_path / "office.xlsx"
    with zipfile.ZipFile(x, "w") as archive:
        archive.writestr("[Content_Types].xml", "")
    with pytest.raises(up.AcquisitionError, match="non-workbook"):
        up.inspect_source(x)
    with zipfile.ZipFile(x, "a") as archive:
        archive.writestr("xl/workbook.xml", "")
    assert up.inspect_source(x) == ("spreadsheet", 0, "workbook_excluded")


def test_manifest_distinguishes_misnamed_pdf_and_scaled_aliases(tmp_path, monkeypatch):
    monkeypatch.setattr(up, "ROOT", tmp_path)
    a = source(RAW + "incorrect.pdf", b"123")
    b = source(RAW + "scaled/mirror1.jpg")
    c = source(RAW + "scaled/mirror2.jpg")
    groups = up.SourcePlan([a], [b, c], {}, {}, set())
    cached = {a.key: ("first", "jpg"), b.key: ("second", "jpg"), c.key: ("second", "jpg")}
    with patch.object(up, "inspect_source", return_value=("image", 1, None)):
        rows = up.build_manifest(groups, cached, tmp_path, 2)
        assert rows[0]["cohort"] == "other" and rows[0]["format"] == "image"
        assert rows[0]["blind_rank_zero_based"] == 0
        assert rows[1]["scaled"] and rows[1]["cohort"] == "image"
        assert len(rows[1]["aliases"]) == 2 and rows[1]["blind_rank_zero_based"] is None
        groups.local.add("first")
        with pytest.raises(up.AcquisitionError, match="already exists"):
            up.build_manifest(groups, cached, tmp_path, 2)


def test_comparison_rejects_incomplete_page_index(tmp_path: Path):
    manifest = up.encode({"sha256": "example", "pages": 2}) + b"\n"
    pages = up.encode({"sha256": "example", "page_index": 0}) + b"\n"
    (tmp_path / "manifest.jsonl").write_bytes(manifest)
    (tmp_path / "pages.jsonl").write_bytes(pages)
    (tmp_path / "pages.json").write_text(
        json.dumps({"manifest_sha256": up.sha(manifest), "pages_sha256": up.sha(pages)})
    )
    with pytest.raises(up.AcquisitionError, match="Incomplete"):
        up.page_index(tmp_path)


def test_neighbor_search_excludes_self_and_tracks_identity():
    query = {"sha256": "one", "dhash": "0f", "page_index": 0, "pixel_sha256": "x"}
    peer = dict(query, sha256="two", dhash="0b", pixel_sha256="y")
    other = dict(peer, sha256="three", dhash="a0")
    assert up.nearest_dhash(query, [query, peer, other]) == {
        "bits": 1,
        "sha256": "two",
        "page_index": 0,
        "exact_pixels": False,
    }
