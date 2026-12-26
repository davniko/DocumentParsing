"""Cross-check every original PDF against two page readers and historical counts.

Run from the repository root with both the dev and train dependencies available
(pypdf, pypdfium2 and cryptography). No document is repaired or rewritten.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pypdf
import pypdfium2 as pdfium

from document_ocr.atomic import atomic_publish_bytes, atomic_publish_json

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/corpora/r37-generator-rebuild-20261222"
CATALOG = ROOT / "data/catalogs/classification-catalog-d52a5273b036/catalog.jsonl"
INVENTORY = ROOT / "docs/r37-v62-data-audit-20261222/inventory.json"
Row = dict[str, Any]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def require(check: bool, message: str) -> None:
    if not check:
        raise ValueError(message)


def catalog_pages(payload: bytes) -> dict[str, list[int]]:
    result: dict[str, list[int]] = {}
    for line in payload.splitlines():
        item = json.loads(line)
        key = item["catalog_document_id"]
        require(key not in result, "Duplicate historical identity")
        counts = set()
        for stage in ("initial", "final"):
            if item[stage] is not None:
                count = item[stage]["document_page_count"]
                require(type(count) is int and count > 0, "Invalid historical count")
                counts.add(count)
        result[key] = sorted(counts)
    return result


def normalized(angle: int) -> int:
    if type(angle) is not int or angle % 90:
        raise ValueError("Invalid rotation")
    return angle % 360


def load_inputs() -> tuple[list[Row], Row]:
    raw_catalog = CATALOG.read_bytes()
    require(
        sha(raw_catalog) == json.loads(INVENTORY.read_bytes())["cat_digest"],
        "Classification catalog changed",
    )
    declared = catalog_pages(raw_catalog)
    inputs: Row = {"catalog_sha256": sha(raw_catalog)}
    selected = []
    observed: set[str] = set()
    for pool in ("local", "upstream"):
        root = DATA / pool
        manifest = (root / "manifest.jsonl").read_bytes()
        page_data = (root / "pages.jsonl").read_bytes()
        receipt = json.loads((root / "pages.json").read_bytes())
        require(
            sha(manifest) == receipt["manifest_sha256"]
            and sha(page_data) == receipt["pages_sha256"],
            f"Wrong {pool} page receipt",
        )
        inputs[pool] = {"manifest_sha256": sha(manifest), "pages_sha256": sha(page_data)}
        rotations: dict[str, list[int]] = {}
        for page in page_data.splitlines():
            pg = json.loads(page)
            if "rotation" not in pg:
                continue  # Non-PDF image frames have no PDF rotation.
            ordered = rotations.setdefault(pg["sha256"], [])
            require(pg["page_index"] == len(ordered), "Missing or out-of-order PDF page")
            ordered.append(normalized(pg["rotation"]))
        for line in manifest.splitlines():
            source = json.loads(line)
            digest = source["sha256"]
            require(digest not in observed, "Repeated original in inventory")
            observed.add(digest)
            if source["format"] != "pdf":
                continue
            path = Path(source["path"])
            require(
                not path.is_absolute()
                and ".." not in path.parts
                and (ROOT / path).is_relative_to(root / "originals"),
                "Unexpected source path",
            )
            stored = rotations.pop(digest)
            require(len(stored) == source["pages"] > 0, "Incomplete PDFium observation sequence")
            # A missing declaration is unknown. All linked aliases must resolve.
            counts = {n for key in source["historical_labels"] for n in declared[key]}
            selected.append(
                {
                    "pool": pool,
                    "cohort": source["cohort"],
                    "sha256": digest,
                    "path": source["path"],
                    "size": source["size"],
                    "declared_counts": sorted(counts),
                    "manifest_pages": source["pages"],
                    "observed_rotations": stored,
                }
            )
        require(not rotations, f"Unlinked {pool} PDF observations")
    require(bool(selected), "No PDF originals supplied")
    return selected, inputs


class WarningCounts(logging.Handler):
    """Count recovery diagnostics without retaining potentially private PDF text."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.counts: Counter[str] = Counter()

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage().casefold()
        for tag in ("truncated", "eof", "xref", "multiple", "object"):
            if tag in message:
                self.counts[tag] += 1
                return
        self.counts["other"] += 1


def read_secondary(raw: bytes) -> Row:
    logger = logging.getLogger("pypdf")
    counter = WarningCounts()
    previous = logger.propagate
    logger.addHandler(counter)
    logger.propagate = False
    result: Row = {}
    try:
        # Count actual traversed leaves independently of the page tree's declared Count.
        with pypdf.PdfReader(io.BytesIO(raw), strict=False) as reader:
            result["encrypted"] = reader.is_encrypted
            page_tree = reader.root_object["/Pages"]
            if not isinstance(page_tree, dict):
                raise ValueError("Invalid page tree")
            # PDF dictionary indexing resolves an indirect scalar. get() can return
            # the reference itself, including on valid multi-page originals.
            root_count = page_tree["/Count"] if "/Count" in page_tree else None  # noqa: SIM401
            result["root_count"] = int(root_count) if isinstance(root_count, int) else None
            rotations = []
            for page in reader.pages:
                # NumberObject retains a live reader and cannot cross a process boundary.
                angle = page.rotation
                require(isinstance(angle, int) and not isinstance(angle, bool), "Invalid /Rotate")
                rotations.append(int(angle))
            result["raw_rotations"] = rotations
            result["pages"] = len(rotations)
            result["rotations"] = [normalized(angle) for angle in rotations]
    except pypdf.errors.DependencyError:
        # A missing AES provider is a broken environment, never a document hold.
        raise
    except (pypdf.errors.PyPdfError, ValueError, KeyError, RecursionError, EOFError) as error:
        result["error"] = type(error).__name__
        if str(error) == "Could not read Boolean object":
            result["detail"] = "invalid_boolean"
    finally:
        logger.removeHandler(counter)
        logger.propagate = previous
        result["warnings"] = dict(counter.counts)
    return result


def read_primary(raw: bytes) -> Row:
    rotations: list[int] = []
    try:
        with pdfium.PdfDocument(raw) as document:
            for index in range(len(document)):
                page = document[index]
                try:
                    rotations.append(normalized(page.get_rotation()))
                finally:
                    page.close()
    except (pdfium.PdfiumError, ValueError) as error:
        return {"error": type(error).__name__, "partial_rotations": rotations}
    return {"pages": len(rotations), "rotations": rotations}


def trailer(raw: bytes) -> Row:
    last = raw.rfind(b"%%EOF")
    # Trailing padding and unrelated suffixes alone do not prove a missing revision.
    suffix = raw[last + 5 :] if last >= 0 else b""
    return {
        "eof_present": last >= 0,
        "newer_startxref": last >= 0 and raw.rfind(b"startxref") > last,
        "suffix_nonpadding_bytes": len(suffix.strip(b"\0\t\n\f\r ")),
    }


def decision(source: Row, primary: Row, secondary: Row, end: Row) -> list[str]:
    reasons = []
    if not end["eof_present"]:
        reasons.append("missing_eof")
    if end["newer_startxref"]:
        reasons.append("incomplete_revision")
    if "truncated" in secondary["warnings"]:
        reasons.append("parser_truncation_warning")
    if any(n != source["manifest_pages"] for n in source["declared_counts"]):
        reasons.append("historical_count_conflict")
    if "error" in primary:
        reasons.append("pdfium_error")
    elif primary["rotations"] != source["observed_rotations"]:
        reasons.append("pdfium_observation_conflict")
    if "error" in secondary:
        reasons.append("pypdf_error")
    else:
        if secondary["root_count"] != secondary["pages"]:
            reasons.append("page_tree_count_conflict")
        if secondary["pages"] != source["manifest_pages"]:
            reasons.append("pypdf_count_conflict")
        elif secondary["rotations"] != source["observed_rotations"]:
            reasons.append("pypdf_rotation_conflict")
    return reasons


def audit(source: Row) -> Row:
    raw = (ROOT / source["path"]).read_bytes()
    require(
        len(raw) == source["size"] and sha(raw) == source["sha256"], "Original PDF bytes changed"
    )
    primary = read_primary(raw)
    secondary = read_secondary(raw)
    end = trailer(raw)
    reasons = decision(source, primary, secondary, end)
    record = {k: v for k, v in source.items() if k not in ("path", "size")}
    return {
        **record,
        "pdfium": primary,
        "pypdf": secondary,
        "trailer": end,
        "hold": bool(reasons),
        "reasons": reasons,
    }


def summarize(results: list[Row]) -> Row:
    return {
        "pdfs": len(results),
        "pages": sum(r["manifest_pages"] for r in results),
        "no_declaration": sum(not r["declared_counts"] for r in results),
        "holds": sum(r["hold"] for r in results),
        "hold_reasons": dict(Counter(reason for r in results for reason in r["reasons"])),
        "holds_by_cohort": dict(Counter(r["cohort"] for r in results if r["hold"])),
        "pypdf_warning_documents": sum(bool(r["pypdf"]["warnings"]) for r in results),
        "nonpadding_suffix": sum(r["trailer"]["suffix_nonpadding_bytes"] > 0 for r in results),
    }


def run(workers: int) -> Row:
    sources, inputs = load_inputs()
    versions = {name: version(name) for name in ("pypdf", "pypdfium2", "cryptography")}
    versions["pdfium"] = str(pdfium.PDFIUM_INFO)
    # PDFium work must be process-isolated. One task validates one entire original.
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(audit, sources, chunksize=8))
    require(
        [r["sha256"] for r in results] == [r["sha256"] for r in sources],
        "Unexpected output coverage",
    )
    output = DATA / "parser"
    payload = b"".join(
        (json.dumps(r, sort_keys=True, allow_nan=False) + "\n").encode() for r in results
    )
    metadata = {
        "versions": versions,
        "inputs": inputs,
        "manifest_sha256": sha(payload),
        "total": summarize(results),
        "by_pool": {
            p: summarize([r for r in results if r["pool"] == p]) for p in ("local", "upstream")
        },
    }
    atomic_publish_bytes(output / "manifest.jsonl", payload)
    require(
        sha((output / "manifest.jsonl").read_bytes()) == metadata["manifest_sha256"],
        "Published manifest mismatch",
    )
    atomic_publish_json(output / "summary.json", metadata)
    return metadata


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, required=True)
    print(json.dumps(run(parser.parse_args().workers), indent=2))
