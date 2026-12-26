"""Reconcile and materialize the pinned R37 upstream source delta, without importing labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import astuple, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import boto3
import numpy as np
import pypdfium2 as pdfium
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError
from PIL import Image, ImageOps, ImageSequence

from document_ocr.atomic import atomic_publish_bytes, read_regular_file_bytes

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "docs/r37-v62-data-audit-20261222"
OUT = ROOT / "data/corpora/r37-generator-rebuild-20261222/upstream"
CATALOG = ROOT / "data/catalogs/classification-catalog-d52a5273b036"
BUCKET = "runpod-mpci-docparsing-workspace"
PREFIX = "data-processing/"
REGION = "us-east-1"
# The full bucket digest and counts come from the audit. This release adds two narrower
# pins for local replay without requesting other repositories' listings.
PREFIX_DIGEST = "e2ef140bb3a469b7b2bec8aeec5fee2f6aa236d504990e65995e63ea83e6df6b"
MANIFEST_DIGEST = "6a86e6319fc52f827d13daf98787e8f68be9dc0c138a9e879a05e69903761012"
WORKERS = 12
Row = dict[str, Any]


class AcquisitionError(RuntimeError):
    """A missing or inconsistent source invalidates the release."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AcquisitionError(message)


def encode(value: Any) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode("ascii")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class Object:
    key: str
    size: int
    etag: str
    modified: str
    storage: str

    @property
    def key_id(self) -> str:
        return sha(self.key.encode())

    @property
    def signature(self) -> tuple[int, str]:
        return self.size, self.etag

    @property
    def name(self) -> PurePosixPath:
        return PurePosixPath(self.key)


def _row(item: Row) -> tuple[str, int, str, str, str]:
    return (
        item["Key"],
        item["Size"],
        item["ETag"].strip('"'),
        item["LastModified"].isoformat(),
        item["StorageClass"],
    )


def client_s3(workers: int) -> Any:
    return boto3.client(
        "s3",
        region_name=REGION,
        config=Config(
            max_pool_connections=workers,
            retries={"mode": "standard", "total_max_attempts": 5},
        ),
    )


def inventory(client: Any, workers: int) -> tuple[Row, list[Object]]:
    """Read disjoint root prefixes in parallel, then digest in S3 key order."""
    status = client.get_bucket_versioning(Bucket=BUCKET)
    require("Status" not in status, "Bucket versioning changed since the audit")
    roots: list[str] = []
    objects = []
    for page in client.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Delimiter="/"):
        roots.extend(r["Prefix"] for r in page.get("CommonPrefixes", []))
        objects.extend((_row(i)[0], encode(_row(i))) for i in page.get("Contents", []))
    require(len(roots) == len(set(roots)), "Duplicated S3 root prefix")
    require(len(objects) == len({o[0] for o in objects}), "Duplicated S3 root object")

    def get_prefix(prefix: str) -> tuple[str, int, bytes, list[Object]]:
        content = bytearray()
        previous = ""
        keep = []
        count = 0
        pages = client.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix)
        for part in pages:
            for item in part.get("Contents", []):
                values = _row(item)
                key = values[0]
                require(key.startswith(prefix) and key > previous, "S3 listing order changed")
                previous = key
                if count:
                    content.extend(b",")
                content.extend(encode(values))
                count += 1
                if prefix == PREFIX:
                    keep.append(Object(*values))
        require(count > 0, "A root prefix disappeared mid-listing")
        return prefix, count, bytes(content), keep

    by_prefix = {}
    kept = []
    total = len(objects)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for name, count, encoded, keep in pool.map(get_prefix, sorted(roots)):
            total += count
            by_prefix[name.rstrip("/")] = count
            objects.append((name, encoded))
            kept.extend(keep)
    digest = hashlib.sha256(b"[")
    for pos, (_, values) in enumerate(sorted(objects)):
        if pos:
            digest.update(b",")
        digest.update(values)
    digest.update(b"]")
    return {
        "objects": total,
        "sha256_listing": digest.hexdigest(),
        "by_prefix": by_prefix,
    }, kept


def _records(path: Path, expected_digest: str) -> list[Row]:
    require(file_sha(path) == expected_digest, f"Local source pin changed for {path.name}")
    with path.open("rb") as stream:
        return [json.loads(line) for line in stream]


def source_inputs() -> tuple[list[Row], dict[str, Row], dict[tuple[int, str], str]]:
    pins = audit_reference("inventory.json")
    catalog = _records(CATALOG / "catalog.jsonl", pins["cat_digest"])
    raw = _records(CATALOG / "raw-inventory.jsonl", pins["raw_digest"])
    raw_by_key = {r["source_key"]: r for r in raw}
    require(len(raw_by_key) == len(raw), "Duplicate raw inventory key")
    signatures: dict[tuple[int, str], str] = {}
    seen = 0
    for name, digest in pins["manifests"].items():
        for row in _records(ROOT / "data/snapshots" / name / "manifest.jsonl", digest):
            sig = (row["source_size_bytes"], row["source_etag"].strip('"'))
            content = row["source_sha256"]
            require(signatures.setdefault(sig, content) == content, "Ambiguous local signature")
            seen += 1
    require(seen == pins["snapshot_aliases"], "Wrong source snapshot row count")
    require(len(set(signatures.values())) == pins["snapshot_unique"], "Snapshot set changed")
    return catalog, raw_by_key, signatures


def source_lane(key: str) -> str:
    if key.startswith("data-processing/NEW-dataset/dataset_aci_blc_new_batch_2026-02-16/01_calib/"):
        return "calib"
    if key.startswith("data-processing/tmp/aci_blc_new_stage_raw/"):
        return "stage"
    if key.startswith("data-processing/OLD-dataset/01_raw/fiata/"):
        return "fiata"
    if key.startswith(
        ("data-processing/OLD-dataset/01_raw/", "data-processing/NEW-dataset/01_raw/")
    ):
        return "raw"
    raise AcquisitionError("Unexpected source prefix")


def historical_class(doc: Row) -> str:
    if doc["status"] == "never_classified":
        return "never_classified"
    if doc["initial"]["dummy"]["is_dummy"]:
        return "dummy"
    if doc["status"] == "retained_final":
        return str(doc["final"]["final_classification_label"])
    return str(doc["status"])


def index_catalog(
    catalog: list[Row],
    sources: dict[str, Object],
    local: dict[tuple[int, str], str],
) -> dict[str, list[Row]]:
    """Resolve missing mappings by exact basename; keep mirror provenance and conflicting flags."""
    by_name: dict[str, list[str]] = {}
    for key, obj in sources.items():
        by_name.setdefault(obj.name.name, []).append(key)
    by_key: dict[str, list[Row]] = {}
    for row in catalog:
        keys = [v["source_key"] for v in row["s3_source_aliases"]]
        recovered = not keys
        if recovered:
            keys = by_name.get(row["document_filename"], [])
        require(bool(keys) and all(k in sources for k in keys), "Missing catalog mapping")
        signatures = {sources[k].signature for k in keys}
        require(len(signatures) == 1, "Conflicting catalog alias signatures")
        linked = {x["snapshot_record"]["source_sha256"] for x in row["local_snapshot_aliases"]}
        if linked:
            require(linked == {local.get(next(iter(signatures)))}, "Local catalog mismatch")
        for key in keys:
            require(sources[key].name.name == row["document_filename"], "Alias name conflict")
            by_key.setdefault(key, []).append(
                {
                    "catalog_id": row["catalog_document_id"],
                    "history": historical_class(row),
                    "recovered_by_exact_name": recovered,
                    "declared_pages": (row["initial"] or {}).get("document_page_count"),
                }
            )
    return by_key


def audit_reference(name: str) -> Row:
    pins = json.loads((AUDIT / "pins.json").read_bytes())["aggregate_sha256"]
    path = AUDIT / name
    require(file_sha(path) == pins[name], f"Audit reference changed: {name}")
    return dict(json.loads(path.read_bytes()))


def validate_listing(fresh: Row, objects: list[Object]) -> None:
    audit = audit_reference("s3.json")
    require(
        fresh == {k: audit[k] for k in ("objects", "by_prefix", "sha256_listing")},
        "S3 listing changed. Reconcile this inventory before acquiring files",
    )
    require(
        len(objects) == len({o.key for o in objects}) == audit["by_prefix"]["data-processing"],
        "Unexpected or repeated data-processing object",
    )
    # Pin the project sublisting independently, so a saved index cannot be swapped on resume.
    require(
        sha(object_index(objects)) == PREFIX_DIGEST,
        "Source sublisting does not match the reviewed snapshot",
    )


def object_index(objects: list[Object]) -> bytes:
    return b"".join(encode(astuple(i)) + b"\n" for i in objects)


@dataclass
class SourcePlan:
    candidates: list[Object]
    scaled: list[Object]
    links: dict[str, list[Row]]
    represented: dict[str, str]
    local: set[str]


def reconcile(objects: list[Object]) -> SourcePlan:
    catalog, raw, local = source_inputs()
    audit = audit_reference("s3.json")
    pdf: dict[str, Object] = {}
    standalone = []
    scaled = []
    suffixes: Counter[str] = Counter()
    for obj in objects:
        if obj.name.name.startswith("._"):
            continue
        suffix = obj.name.suffix.lower()
        if suffix == ".pdf":
            pdf[obj.key] = obj
        elif obj.key.startswith(
            (PREFIX + "OLD-dataset/01_raw/", PREFIX + "NEW-dataset/01_raw/")
        ) and suffix in (".tiff", ".jpg", ".gif", ".png", ".xlsx"):
            suffixes[suffix] += 1
            if suffix != ".xlsx":
                (scaled if obj.name.parent.name == "scaled" else standalone).append(obj)
    require(suffixes == audit["suffixes"], "Raw image and spreadsheet totals differ")
    require(Counter(source_lane(k) for k in pdf) == audit["main_pdf"], "PDF lane drift")
    require(set(raw) == {k for k in pdf if source_lane(k) == "raw"}, "Raw key set mismatch")
    for key, row in raw.items():
        obj = pdf[key]
        require(
            row["source_bucket"] == BUCKET
            and obj.signature == (row["source_size_bytes"], row["source_etag"].strip('"'))
            and obj.modified == row["source_last_modified"]
            and obj.storage == row["source_storage_class"],
            f"Historical raw metadata changed for {obj.key_id}",
        )
    links = index_catalog(catalog, pdf, local)
    present = {k: local[o.signature] for k, o in pdf.items() if o.signature in local}
    delta = [o for k, o in pdf.items() if k not in present]
    require(len(delta) == audit["reads"], "PDF candidate count changed")
    require(len(standalone) == audit["image_novel"] and len(scaled) == 178, "Image scope drift")
    require(Counter(o.name.parts[4] for o in standalone) == audit["imaged"], "Image mix changed")
    return SourcePlan(delta + standalone, scaled, links, present, set(local.values()))


def fetch_body(client: Any, source: Object) -> bytes:
    """Bound the read by the audited size. Never materialize SDK paths on the local filesystem."""
    try:
        response = client.get_object(Bucket=BUCKET, Key=source.key, IfMatch=f'"{source.etag}"')
        with closing(response["Body"]) as stream:
            require(
                response["ContentLength"] == source.size
                and response["ETag"].strip('"') == source.etag
                and response["LastModified"].isoformat() == source.modified
                and response.get("VersionId") in (None, "null"),
                f"Conditional read returned changed object {source.key_id}",
            )
            data = stream.read(source.size + 1)
    except (BotoCoreError, ClientError, OSError) as exc:
        # Keep customer keys in the access-controlled index, never in the progress log.
        raise AcquisitionError(f"Read failed for {source.key_id} ({type(exc).__name__})") from None
    require(len(data) == source.size, f"Unexpected length for {source.key_id}")
    # All selected ETags on this snapshot were plain MD5. SHA-256 determines content identity.
    require(
        hashlib.md5(data, usedforsecurity=False).hexdigest() == source.etag,
        f"Snapshot checksum failed for {source.key_id}",
    )
    return data


def payload_suffix(data: bytes) -> str:
    if data.startswith(b"PK\x03\x04"):
        return "xlsx"
    if data.startswith(b"\xff\xd8"):
        return "jpg"
    if data.startswith(b"\x89PNG"):
        return "png"
    if data.startswith((b"II*\0", b"MM\0*")):
        return "tiff"
    if data.startswith(b"GIF8"):
        return "gif"
    if b"%PDF-" in data[:1024]:
        return "pdf"
    return "bin"


def cache_one(client: Any, source: Object, root: Path) -> tuple[str, str, bool]:
    """Publish a verified blob before its key receipt. An interrupted read leaves no receipt."""
    location = root / "receipts" / (source.key_id + ".json")
    expected = sha(encode(astuple(source)))
    if location.exists():
        rec = json.loads(read_regular_file_bytes(location))
        require(rec["listing_row_sha256"] == expected, "Receipt points to a different object")
        digest, ext = rec["sha256"], rec["extension"]
        require(
            len(digest) == 64
            and all(c in "0123456789abcdef" for c in digest)
            and ext in {"xlsx", "pdf", "jpg", "png", "tiff", "gif", "bin"},
            "Invalid local blob locator",
        )
        blob = root / "originals" / f"{digest}.{ext}"
        raw = read_regular_file_bytes(blob)
        require(
            len(raw) == source.size
            and sha(raw) == digest
            and hashlib.md5(raw, usedforsecurity=False).hexdigest() == source.etag
            and payload_suffix(raw) == ext,
            f"Corrupt local object {source.key_id}",
        )
        return digest, ext, False
    require(client is not None, f"Missing receipt for {source.key_id}")
    data = fetch_body(client, source)
    digest, ext = sha(data), payload_suffix(data)
    blob = root / "originals" / f"{digest}.{ext}"
    atomic_publish_bytes(blob, data)
    require(file_sha(blob) == digest, f"Post-write mismatch for {source.key_id}")
    atomic_publish_bytes(
        location, encode({"sha256": digest, "extension": ext, "listing_row_sha256": expected})
    )
    return digest, ext, True


def acquire(
    client: Any, objects: list[Object], root: Path, workers: int
) -> tuple[dict[str, tuple[str, str]], Row]:
    started = time.monotonic()

    def one(o: Object) -> tuple[str, str, bool]:
        return cache_one(client, o, root)

    by_key = {}
    reads = transferred = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for obj, (digest, ext, downloaded) in zip(objects, pool.map(one, objects), strict=True):
            require(obj.key not in by_key, "Repeated acquisition key")
            by_key[obj.key] = (digest, ext)
            if downloaded:
                reads += 1
                transferred += obj.size
    return by_key, dict(
        objects=len(objects),
        reads=reads,
        bytes=transferred,
        seconds=round(time.monotonic() - started, 3),
    )


def pinned_inventory(root: Path) -> list[Object]:
    fresh = json.loads((root / "listing.json").read_bytes())
    objects = [
        Object(*json.loads(line))
        for line in (root / "prefix-index.jsonl").read_bytes().splitlines()
    ]
    validate_listing(fresh, objects)
    return objects


def inspect_source(path: Path) -> tuple[str, int, str | None]:
    """Force actual frame decoding. Keep known source failures in the inventory as holds."""
    if path.suffix == ".xlsx":
        with zipfile.ZipFile(path) as workbook:
            names = set(workbook.namelist())
            require(
                {"[Content_Types].xml", "xl/workbook.xml"} <= names,
                "Unexpected non-workbook ZIP payload",
            )
        return "spreadsheet", 0, "workbook_excluded"
    if path.suffix == ".pdf":
        with pdfium.PdfDocument(path) as doc:
            count = len(doc)
            require(count > 0, "Empty PDF")
        return "pdf", count, None
    with path.open("rb") as stream:
        try:
            with Image.open(stream) as image:
                count = 0
                for frame in ImageSequence.Iterator(image):
                    frame.load()
                    count += 1
                require(count > 0, "No readable image frames")
        except OSError as error:
            if error.errno is not None:
                raise
            return "unreadable", 0, f"image_decode_{type(error).__name__}"
    return "image", count, None


def build_manifest(
    plan: SourcePlan,
    cached: dict[str, tuple[str, str]],
    root: Path,
    workers: int,
) -> list[Row]:
    """Join all aliases on actual bytes before any historical status influences triage."""
    grouped: dict[str, list[Object]] = {}
    for obj in plan.candidates + plan.scaled:
        digest, _ = cached[obj.key]
        require(digest not in plan.local, "Acquired source already exists in local snapshot")
        grouped.setdefault(digest, []).append(obj)

    def form_row(digest: str) -> Row:
        aliases = grouped[digest]
        source = aliases[0]
        ext = cached[source.key][1]
        scaled = source.name.parent.name == "scaled"
        is_image = source.name.suffix.lower() != ".pdf"
        lanes = {source_lane(o.key) for o in aliases}
        require(
            all(
                (o.name.suffix.lower() != ".pdf") == is_image
                and (o.name.parent.name == "scaled") == scaled
                for o in aliases
            ),
            "Cross-format alias requires adjudication",
        )
        if "stage" in lanes:
            require(lanes == {"stage", "calib"}, "Unexpected staging alias")
        lane = "image" if is_image else "calib" if "calib" in lanes else source_lane(source.key)
        records = {c["catalog_id"]: c for o in aliases for c in plan.links.get(o.key, [])}
        history = {k: c["history"] for k, c in records.items()}
        classes = set(history.values())
        if is_image:
            cohort = "image"
        elif classes & {"blc", "swb"}:
            cohort = "maritime"
        elif "dummy" in classes:
            cohort = "dummy"
        else:
            cohort = "other"
        path = root / "originals" / f"{digest}.{ext}"
        fmt, count, hold = inspect_source(path)
        if any(c["recovered_by_exact_name"] for c in records.values()):
            require(
                all(c["declared_pages"] == count for c in records.values()),
                "Newly linked source disagrees with catalog page count",
            )
        return {
            "sha256": digest,
            "path": path.relative_to(ROOT).as_posix(),
            "size": source.size,
            "format": fmt,
            "pages": count,
            "hold": hold,
            "cohort": cohort,
            "queue": cohort,
            "lane": lane,
            "scaled": scaled,
            "aliases": sorted(o.key_id for o in aliases),
            "historical_labels": history,
            "historical_conflict": len(classes) > 1,
            "image_directory": source.name.parts[4] if is_image else None,
            "blind_order_key": None
            if scaled
            else source.key_id
            if is_image
            else sha(("auditAWS" + digest).encode()),
        }

    # PDFium calls stay serialized. Independent image decoders can run concurrently.
    serial, parallel = [], []
    for digest, aliases in grouped.items():
        ext = cached[aliases[0].key][1]
        (serial if ext in ("pdf", "xlsx") else parallel).append(digest)
    with ThreadPoolExecutor(max_workers=min(workers, 4)) as pool:
        images = pool.map(form_row, parallel)
        rows = [form_row(digest) for digest in serial] + list(images)
    ranks: Counter[str] = Counter()
    for row in sorted(rows, key=lambda x: x["blind_order_key"] or ""):
        if row["scaled"]:
            row["blind_rank_zero_based"] = None
            continue
        lane = "images" if row["lane"] == "image" else "pdf_suffix"
        row["blind_rank_zero_based"] = ranks[lane]
        ranks[lane] += 1
    return sorted(rows, key=lambda row: row["sha256"])


def validate_manifest(rows: list[Row]) -> Row:
    audit = audit_reference("s3.json")
    pdf_rows = [r for r in rows if r["lane"] != "image"]
    images = [r for r in rows if r["lane"] == "image" and not r["scaled"]]
    variants = [r for r in rows if r["scaled"]]
    require(
        len(variants) == 177
        and all(
            r["cohort"] == "image" and r["format"] == "image" and r["pages"] == 1 for r in variants
        )
        and sum(len(r["aliases"]) for r in variants) == 178,
        "Unexpected scaled lane",
    )
    require(len({r["sha256"] for r in rows}) == len(rows), "Repeated original")
    for group, expected in [
        (pdf_rows, audit["novel"]),
        ([r for r in pdf_rows if r["cohort"] == "maritime"], audit["maritime"]),
        *[
            ([r for r in pdf_rows if r["lane"] == lane], values)
            for lane, values in audit["lanes"].items()
        ],
    ]:
        require(
            len(group) == expected["files"]
            and sum(r["size"] for r in group) == expected["bytes"]
            and sum(r["pages"] for r in group if r["format"] == "pdf") == expected["pages"]
            and sum(r["format"] != "pdf" for r in group) == expected["pdfium_error"],
            "Audited file, byte or page totals changed",
        )
    require(
        len(images) == audit["image_novel"]
        and sum(r["format"] == "unreadable" for r in images) == audit["image_errors"],
        "Unexpected standalone image results",
    )
    require(
        Counter(r["format"] for r in rows)
        == {"pdf": 482, "image": 368, "unreadable": 1, "spreadsheet": 2},
        "Unexpected decoded formats",
    )
    require(
        Counter(r["cohort"] for r in rows)
        == {"maritime": 123, "dummy": 191, "other": 174, "image": 365},
        "Unexpected historical distribution",
    )
    return {
        "scaled": len(variants),
        "cohorts": dict(Counter(r["cohort"] for r in rows)),
        "formats": dict(Counter(r["format"] for r in rows)),
        "files": len(rows),
        "pages": sum(r["pages"] for r in rows),
        "bytes": sum(r["size"] for r in rows),
        "conflicting_history": sum(r["historical_conflict"] for r in rows),
        "held": sum(bool(r["hold"]) for r in rows),
    }


def publish(
    root: Path,
    plan: SourcePlan,
    cached: dict[str, tuple[str, str]],
    rows: list[Row],
    *,
    verify_only: bool = False,
) -> Row:
    summary = validate_manifest(rows)
    aliases = {}
    for row in rows:
        for key_id in row["aliases"]:
            require(key_id not in aliases, "Alias assigned more than once")
            aliases[key_id] = row["sha256"]
    require(
        aliases == {sha(k.encode()): v[0] for k, v in cached.items()}, "Lost acquisition lineage"
    )
    catalog: dict[str, set[str]] = {}
    for key, links in plan.links.items():
        identity = plan.represented[key] if key in plan.represented else cached[key][0]
        for link in links:
            catalog.setdefault(link["catalog_id"], set()).add(identity)
    require(
        len(catalog) == 4035 and all(len(s) == 1 for s in catalog.values()),
        "Catalog does not resolve uniquely",
    )
    payload = b"".join(encode(r) + b"\n" for r in rows)
    require(sha(payload) == MANIFEST_DIGEST, "Reconstructed source manifest differs from release")
    # Private key hashes link provenance to the frozen, restricted source index.
    lineage = b"".join(
        encode(
            {
                "key_sha256": sha(k.encode()),
                "matched_sha256": plan.represented[k] if k in plan.represented else cached[k][0],
                "evidence": "snapshot_size_etag"
                if k in plan.represented
                else "conditional_get_sha256",
                "catalog_links": plan.links.get(k, []),
            }
        )
        + b"\n"
        for k in sorted([*plan.represented, *cached])
    )
    summary.update(
        bucket=BUCKET,
        region=REGION,
        catalog_rows=len(catalog),
        listing_sha256=audit_reference("s3.json")["sha256_listing"],
        prefix_index_sha256=file_sha(root / "prefix-index.jsonl"),
        lineage_sha256=sha(lineage),
        manifest_sha256=sha(payload),
        represented_by_metadata=len(plan.represented),
        verified_source_keys=len(cached),
        blind_decisions="aggregate_only_no_per_item_labels",
    )
    for name, data in (
        ("lineage.jsonl", lineage),
        ("acquisition.json", encode(summary) + b"\n"),
        ("manifest.jsonl", payload),
    ):
        if verify_only:
            require(read_regular_file_bytes(root / name) == data, f"Inconsistent {name}")
        else:
            atomic_publish_bytes(root / name, data)
    return summary


def page_index(root: Path) -> tuple[dict[str, Row], list[Row]]:
    info = json.loads((root / "pages.json").read_bytes())
    documents = _records(root / "manifest.jsonl", info["manifest_sha256"])
    pages = _records(root / "pages.jsonl", info["pages_sha256"])
    by_id = {r["sha256"]: r for r in documents}
    expected = {(r["sha256"], i) for r in documents for i in range(r["pages"])}
    actual = {(r["sha256"], r["page_index"]) for r in pages}
    require(
        len(by_id) == len(documents) and len(actual) == len(pages) and actual == expected,
        "Incomplete or repeated source page in comparison index",
    )
    return by_id, pages


def nearest_dhash(page: Row, candidates: list[Row]) -> Row:
    """Return a review link only. Shared printing can dominate the hash."""
    source = int(page["dhash"], 16)
    distance, doc, idx, exact = min(
        (
            (source ^ int(c["dhash"], 16)).bit_count(),
            c["sha256"],
            c["page_index"],
            c["pixel_sha256"] == page["pixel_sha256"],
        )
        for c in candidates
        if c["sha256"] != page["sha256"]
    )
    return {"bits": distance, "sha256": doc, "page_index": idx, "exact_pixels": exact}


def image_thumbnail(row: Row) -> np.ndarray:
    path = ROOT / row["path"]
    require(file_sha(path) == row["sha256"], "Image bytes changed")
    with Image.open(path) as src:
        ImageOps.exif_transpose(src, in_place=True)
        image = src.convert("L")
        small = image.resize((128, 128), Image.Resampling.LANCZOS)
        vector = np.asarray(small, dtype=np.float64).ravel()
    vector -= vector.mean()
    magnitude = float(np.linalg.norm(vector))
    require(magnitude > 0, "Undefined image correlation for blank frame")
    return vector / magnitude


def compare_scaled(root: Path, workers: int) -> Row:
    local, local_pages = page_index(root.parent / "local")
    incoming, incoming_pages = page_index(root)
    require(not local.keys() & incoming.keys(), "Upstream content is already represented locally")
    sources = {**local, **incoming}
    pages = [*local_pages, *incoming_pages]
    scaled = [p for p in pages if sources[p["sha256"]].get("scaled", False)]
    pdfs = [p for p in pages if sources[p["sha256"]]["format"] == "pdf"]
    other = [
        p
        for p in pages
        if sources[p["sha256"]]["format"] == "image" and not sources[p["sha256"]]["scaled"]
    ]
    require(len(scaled) + len(other) + len(pdfs) == len(pages), "Unexpected comparison page type")
    with ThreadPoolExecutor(max_workers=min(workers, 4)) as pool:
        thumbnails = np.stack(
            list(pool.map(image_thumbnail, [sources[p["sha256"]] for p in [*scaled, *other]]))
        )
    sims = thumbnails[: len(scaled)] @ thumbnails[len(scaled) :].T
    nearest = sims.argmax(axis=1)
    reverse = sims.argmax(axis=0)
    results = []
    for i, query in enumerate(scaled):
        j = nearest[i]
        results.append(
            {
                "sha256": query["sha256"],
                "page_index": query["page_index"],
                "nearest_pdf": nearest_dhash(query, pdfs),
                "nearest_other_image": nearest_dhash(query, other),
                "nearest_scaled": nearest_dhash(query, scaled),
                "nearest_other_image_correlation": {
                    "sha256": other[j]["sha256"],
                    "page_index": other[j]["page_index"],
                    "correlation": round(float(sims[i, j]), 6),
                    "mutual": bool(reverse[j] == i),
                },
            }
        )
    output = b"".join(encode(r) + b"\n" for r in results)
    atomic_publish_bytes(root / "scaled-neighbors.jsonl", output)
    summary = {
        "pdf_pages": len(pdfs),
        "other_images": len(other),
        "scaled": len(scaled),
        "nearest_other_median_correlation": round(float(np.median(sims.max(axis=1))), 6),
        "mutual_nearest_other_images": sum(
            r["nearest_other_image_correlation"]["mutual"] for r in results
        ),
        "sha256": sha(output),
        "local_pages": file_sha(root.parent / "local/pages.jsonl"),
        "upstream_pages": file_sha(root / "pages.jsonl"),
        "exact_other_pixels": sum(
            r["nearest_pdf"]["exact_pixels"] or r["nearest_other_image"]["exact_pixels"]
            for r in results
        ),
        "role": "diagnostic_neighbors_only",
    }
    atomic_publish_bytes(root / "scaled-neighbors.json", encode(summary) + b"\n")
    return summary


def run(command: str, workers: int) -> Row:
    """The verify operation makes no AWS requests and publishes no artifacts."""
    require(workers > 0, "Workers must be positive")
    require(command in {"collect", "verify", "compare-scaled"}, "Unknown acquisition action")
    if command == "compare-scaled":
        return compare_scaled(OUT, workers)
    start = time.monotonic()
    client = None
    if command == "collect":
        client = client_s3(workers)
        fresh, objects = inventory(client, workers)
        validate_listing(fresh, objects)
        atomic_publish_bytes(OUT / "listing.json", encode(fresh))
        atomic_publish_bytes(OUT / "prefix-index.jsonl", object_index(objects))
    else:
        objects = pinned_inventory(OUT)
    listing = time.monotonic()
    plan = reconcile(objects)
    ready = time.monotonic()
    cached, stats = acquire(client, plan.candidates + plan.scaled, OUT, workers)
    saved = time.monotonic()
    rows = build_manifest(plan, cached, OUT, workers)
    summary = publish(OUT, plan, cached, rows, verify_only=command == "verify")
    return {
        "summary": summary,
        "transfer": stats,
        "command": command,
        "listing_seconds": round(listing - start, 3),
        "reconciliation_seconds": round(ready - listing, 3),
        "decode_and_validation_seconds": round(time.monotonic() - saved, 3),
        "total_seconds": round(time.monotonic() - start, 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("collect", "verify", "compare-scaled"))
    parser.add_argument("--workers", type=int, default=WORKERS)
    args = parser.parse_args()
    print(json.dumps(run(args.command, args.workers), sort_keys=True, indent=2))
