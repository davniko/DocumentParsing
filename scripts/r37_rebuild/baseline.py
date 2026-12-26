"""Freeze the audited R37 processed baseline without promoting or repairing its labels.

Run with python -m scripts.r37_rebuild.baseline. Re-running verifies an existing
snapshot. The archive is private and intentionally includes the historical bad
joins and the complete dependency files, including rows outside this cohort.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import shutil
import tempfile
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path
from typing import Any
from zipfile import ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/corpora/r37-generator-rebuild-20261222/baseline"
PINS = ROOT / "docs/r37-v62-data-audit-20261222/pins.json"
STRUCT = Path("artifacts/r37-structure-20261220")
FLOW = Path("artifacts/flow-v61-guillotine-data")
CLERK = Path("artifacts/flow-v61-clerk-v2-data")
DECOUPLED = Path("artifacts/flow-v62-decoupled-data")
OCR = Path("artifacts/paddle-ocr")
CACHES = {
    "filtered": OCR / "filtered-bl-swb-max5-1918-ppocr6-v1",
    "untapped": OCR / "untapped-bl-swb-v4-clipped5-ppocr6-v1",
    "new297": OCR / "catalog-new296-clipped4-ppocr6-v1",
}
ADDITIONS = CLERK / "new297_guillotine_train_docs.jsonl"
SCREEN = CACHES["new297"] / "firewall_audit.json"
SOURCES = STRUCT / "sources.json"
GROUPS = STRUCT / "ledger/groups.json"
GOLD = Path("data/curated/mpci-bl-r34-paddle-spatial-v1/real-train.jsonl")
PARENT = Path("artifacts/r34-field-labeling/parent-707-labels.jsonl")
SILVER = CLERK / "r34v2_silver_labels.jsonl"
TAIL = Path("artifacts/macro-layout-flow-v4/tail-recovery")
SPLITS = ("train", "val")
# Eight concurrent independent receipt reads improved the local WSL probe.
# Bound outstanding results so an early slow document cannot buffer the full corpus.
WORKERS = 8
Row = dict[str, Any]


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pdf_hash(pdf_id: str) -> str:
    require(bool(re.fullmatch(r"pdf_[0-9a-f]{64}", pdf_id)), "Invalid PDF identity")
    return pdf_id[4:]


def encode(record: Row) -> bytes:
    return (
        json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode()


def rows(path: Path) -> Iterator[Row]:
    with path.open("rb") as stream:
        for line in stream:
            yield json.loads(line)


def unique(records: list[Row], key: str) -> dict[str, Row]:
    result = {r[key]: r for r in records}
    require(len(records) == len(result), f"Duplicate {key} in source table")
    return result


def silver_files(pins: dict[str, str]) -> list[Path]:
    # Preserve the exact lookup order of compile_decoupled_block_corpus.
    tail = sorted(Path(k) for k in pins if Path(k).parent == TAIL and "silver" in Path(k).name)
    require(
        tail == sorted(p.relative_to(ROOT) for p in (ROOT / TAIL).glob("*silver*.jsonl")),
        "Silver dependency list changed since the audit",
    )
    return [
        *tail,
        Path("artifacts/macro-layout-flow-v4/untapped-silver-r33.jsonl"),
        Path("artifacts/macro-layout-pilot-v1/silver-mining-885.jsonl"),
        SILVER,
    ]


def inputs(silver: list[Path]) -> list[Path]:
    paths = [
        SOURCES,
        GROUPS,
        SCREEN,
        GOLD,
        PARENT,
        *silver,
        ADDITIONS,
        STRUCT / "detections/pages.jsonl",
        STRUCT / "tables/pages.jsonl",
        Path("artifacts/r37-generator-data-20261220/dataset/private.json"),
        Path("artifacts/macro-layout-flow-v5/page0-blueprints-v4.jsonl"),
        FLOW / "flow_v61_manifest.json",
        CLERK / "clerk_v2_corpus_audit.json",
        DECOUPLED / "decoupled_corpus_audit.json",
    ]
    for split in SPLITS:
        paths.extend(
            [
                FLOW / f"flow_v61_{split}_docs.jsonl",
                FLOW / f"flow_v61_{split}_pages.jsonl",
                CLERK / f"clerk_atom_sequences_v2_{split}.jsonl",
                CLERK / f"clerk_gpt_v2_{split}_pages.jsonl",
                DECOUPLED / f"decoupled_{split}_pages.jsonl",
            ]
        )
    return sorted(paths)


def archive_inputs(dest: Path, pins: dict[str, str], silver: list[Path]) -> list[Row]:
    def copy(path: Path) -> Row:
        src = ROOT / path
        out = dest / "files" / path
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out)
        # Compare separate reads. Archived files unpinned by the original audit
        # are explicitly identified as observed on this run.
        sha = file_digest(out)
        require(sha == file_digest(src), f"Source changed while copying {path}")
        name = path.as_posix()
        if name in pins:
            require(sha == pins[name], f"Audit digest mismatch for {path}")
        return {
            "source": name,
            "bytes": out.stat().st_size,
            "sha256": sha,
            "audit_pinned": name in pins,
            "location": "files",
        }

    with ThreadPoolExecutor(WORKERS) as pool:
        return list(pool.map(copy, inputs(silver)))


def label_sources(files: Path, silver: list[Path]) -> dict[str, dict[str, Row]]:
    """Index the winning file and line per lookup key, without copying target text."""
    result: dict[str, dict[str, Row]] = {"gold": {}, "silver": {}, "parent": {}}
    for path in [GOLD, PARENT, *silver]:
        for line, row in enumerate(rows(files / path), start=1):
            ref = {"file": path.as_posix(), "line": line}
            if path == PARENT:
                if row["status"] == "ok" and row.get("documentId"):
                    result["parent"][row["documentId"]] = ref
                continue
            if not isinstance(row.get("target"), dict):
                continue
            if path == SILVER and not row["parse_ok"]:
                continue
            if path == GOLD:
                bank, keys = "gold", ["documentId", "sourceDocumentId"]
            elif path == SILVER:
                bank, keys = "silver", ["pdf_id"]
            else:
                bank, keys = "silver", ["pdf_id", "documentId", "sourceDocumentId"]
            for key in keys:
                if row.get(key):
                    result[bank][row[key]] = ref
    return result


def resolve_label(labels: dict[str, dict[str, Row]], pdf: str, src: str) -> Row:
    gold = labels["gold"].get(src) or labels["gold"].get(pdf)
    silver = labels["silver"].get(pdf)
    parent = labels["parent"].get(src) or labels["parent"].get(pdf)
    return {
        "label_source": "gold_real" if gold else "r34v2_silver" if silver else "none",
        "target_ref": gold or silver,
        # A parent hit only makes fields candidates for filling missing values.
        "candidate_parent_ref": parent if gold or silver else None,
    }


def stored_bills(files: Path, split: str, labels: dict[str, dict[str, Row]]) -> Iterator[Row]:
    """Cross-check the serialized trees inside each compiled row before indexing it."""
    flat_path = FLOW / f"flow_v61_{split}_pages.jsonl"
    v3_path = DECOUPLED / f"decoupled_{split}_pages.jsonl"
    flat = enumerate(rows(files / flat_path), start=1)
    v3 = enumerate(rows(files / v3_path), start=1)
    docs = [FLOW / f"flow_v61_{split}_docs.jsonl"]
    if split == "train":
        docs.append(ADDITIONS)
    for path in docs:
        for line, doc in enumerate(rows(files / path), start=1):
            pdf = doc["pdf_id"]
            staged = pdf_hash(pdf)
            src = doc["source_document_id"]
            label = resolve_label(labels, pdf, src)
            require(doc["split"] == split and bool(doc["pages"]), "Wrong split or empty bill")
            pages = []
            for i, tree in enumerate(doc["pages"]):
                require(
                    tree["page_index"] == i and tree["total_pages"] == len(doc["pages"]),
                    "Invalid tree sequence",
                )
                flat_ref = None
                if path != ADDITIONS:
                    item = next(flat, None)
                    if item is None or item[1] != {"page": tree, "style": doc["style"]}:
                        raise ValueError(f"1A page mismatch at {split} document line {line}")
                    flat_ref = {"file": flat_path.as_posix(), "line": item[0]}
                entry = next(v3, None)
                if entry is None:
                    raise ValueError("Missing compiled page")
                n, row = entry
                require(
                    row["pdf_id"] == pdf
                    and row["source_document_id"] == src
                    and row["split"] == split
                    and row["page_index"] == i
                    and row["guillotine_page"] == tree
                    and row["style"] == doc["style"]
                    and row["total_pages"] == len(doc["pages"])
                    and row["label_source"] == label["label_source"],
                    f"V3 page or source mismatch at {split} line {n}",
                )
                meta = row["meta"]
                require(
                    bool(row["clerk_style"])
                    and len(row["clerk_blocks"]) == meta["n_active_clerk_blocks"]
                    and meta["n_ocr_regions"]
                    == meta["n_blank_form_lines"] + meta["n_clerk_typed_lines"],
                    f"Clerk mismatch at {split} line {n}",
                )
                pages.append(
                    {
                        "compiled_index": i,
                        "tree_regions": tree["n_regions_total"],
                        "ocr_regions": meta["n_ocr_regions"],
                        "archetype": tree["page_archetype"],
                        "stage1a": flat_ref,
                        "stage2a_cover": i == 0,
                        "stage2b_positive": bool(row["clerk_blocks"]),
                        "decoupled": {"file": v3_path.as_posix(), "line": n},
                    }
                )
            yield {
                "staged_sha256": staged,
                "split": split,
                "source_document_id": src,
                "tree_ref": {"file": path.as_posix(), "line": line},
                "family_group_id": doc["family_group_id"],
                "page_links": pages,
                "cohort": "new297" if path == ADDITIONS else "core",
                **label,
            }
    require(next(flat, None) is None and next(v3, None) is None, "Trailing page records")


def bind_pages(links: list[Row], receipts: list[Row], quarantine: set[int]) -> list[int]:
    """Retain the actual erroneous mappings. Never pair original ordinal N with compact N."""
    require(all(0 <= i < len(receipts) for i in quarantine), "Invalid quarantine index")
    intended = [
        i
        for i, r in enumerate(receipts)
        if i not in quarantine and r["nonblank"] >= (4 if i == 0 else 3)
    ]
    require(
        len(links) == len(intended) and bool(intended) and intended[0] == 0,
        "Retained ordinals do not explain compiled sequence",
    )
    for compact, orig in enumerate(intended):
        link = links[compact]
        require(
            link["compiled_index"] == compact
            and link["tree_regions"] == receipts[orig]["nonblank"]
            and link["ocr_regions"] == receipts[compact]["nonblank"],
            "Unexpected tree or attached OCR count",
        )
        link.update(
            original_index=orig,
            attached_ocr_index=compact,
            attached_ocr_was_quarantined=compact in quarantine,
            quarantined=orig != compact,
        )
        if orig != compact:
            link["quarantine_reason"] = "ocr_join_uses_compacted_index"
    return intended


def load_receipt(base: Path, pdf: str, i: int, frame: Row | None, members: dict[str, bytes]) -> Row:
    path = base / "pages" / pdf / f"{i + 1:06}.json"
    raw = (ROOT / path).read_bytes()
    members[path.as_posix()] = raw
    receipt = json.loads(raw)
    require(receipt["page_index"] == i, "Incorrect OCR ordinal")
    data = receipt["result"]
    lines = data["lines"]
    require(all(len(line["bbox"]) == 4 for line in lines), "Invalid OCR box")
    nonblank = sum(bool(line["text"].strip()) for line in lines)
    info = {"original_index": i, "receipt": path.as_posix(), "nonblank": nonblank}
    if frame is None:
        raster_hash = receipt["raster_sha256"]
        require(bool(re.fullmatch(r"[a-f0-9]{64}", raster_hash)), "Missing raster hash")
        return {**info, "raster_sha256": raster_hash}
    require(
        frame["receipt_sha256"] == digest(raw)
        and frame["page_index"] == i
        and receipt["source_sha256"] == pdf_hash(pdf)
        and receipt["document_id"] == pdf
        and data["native_sha256"] == frame["native_sha256"]
        and data["coordinate_image_sha256"] == frame["raster_sha256"]
        and len(lines) == frame["recognized_lines"],
        "OCR receipt lineage mismatch",
    )
    rel = Path(data["native_path"])
    require(
        len(rel.parts) == 5
        and rel.parts[:3] == ("native", pdf, str(i + 1))
        and rel.parts[3].isdigit()
        and rel.name == "native.json",
        "Invalid native path",
    )
    path = base / rel
    native = (ROOT / path).read_bytes()
    require(digest(native) == frame["native_sha256"], "Native OCR digest mismatch")
    members[path.as_posix()] = native
    return {**info, "native": path.as_posix(), "raster_sha256": frame["raster_sha256"]}


def observe(
    bill: Row, sources: dict[str, Row], groups: dict[str, Row], extra: dict[str, Row]
) -> tuple[Row, dict[str, bytes]]:
    staged = bill["staged_sha256"]
    pdf = f"pdf_{staged}"
    members: dict[str, bytes] = {}
    if bill["cohort"] == "new297":
        record = extra[pdf]
        require(
            staged == record["sha256"] and pdf == bill["source_document_id"],
            "Supplementary source mismatch",
        )
        sha = staged
        quarantine: set[int] = set()
        raw = [
            load_receipt(CACHES["new297"], pdf, i, None, members)
            for i in range(record["active_pages"])
        ]
    else:
        source = sources[pdf]
        require(
            source["source_document_id"] == bill["source_document_id"], "Unexpected source alias"
        )
        sha = pdf_hash(source["original_pdf_id"])
        path = STRUCT / "ledger/observations" / staged[:2] / f"{staged}.json.gz"
        obs_bytes = (ROOT / path).read_bytes()
        members[path.as_posix()] = obs_bytes
        obs = json.loads(gzip.decompress(obs_bytes))
        require(
            obs["lineage"] == {k: v for k, v in source.items() if k != "pages"},
            "Incorrect observation lineage",
        )
        bill.update(observations=path.as_posix(), tree_label_source=source["label_source"])
        base = CACHES[source["corpus"]]
        quarantine = set(groups[pdf]["quarantined_pages"])
        raw = []
        # The saved ledger and source frames are independently tied to an original prefix.
        for i, (pg, frame) in enumerate(zip(obs["pages"], source["pages"], strict=True)):
            require(
                pg["original_page_index"] == i
                and all(frame[k] == v for k, v in pg["frame"].items()),
                "Ledger frame mismatch",
            )
            receipt = load_receipt(base, pdf, i, frame, members)
            require(
                receipt["nonblank"] == sum(not line["blank"] for line in pg["regions"]),
                "Receipt and ledger disagree",
            )
            raw.append(receipt)
    pages = bind_pages(bill["page_links"], raw, quarantine)
    bill.update(
        sha256=sha,
        pages=pages,
        observations_by_page=raw,
        excluded_by_ledger=sorted(quarantine),
        quarantined=any(p["quarantined"] for p in bill["page_links"]),
        archive=f"pages-{bill['split']}.zip",
    )
    return bill, members


def build(dest: Path) -> None:
    pins = json.loads(PINS.read_bytes())["repository_sha256"]
    silver = silver_files(pins)
    index = archive_inputs(dest, pins, silver)
    files = dest / "files"
    labels = label_sources(files, silver)
    sources = unique(json.loads((files / SOURCES).read_bytes())["documents"], "staged_pdf_id")
    groups = json.loads((files / GROUPS).read_bytes())["documents"]
    extra = unique(json.loads((files / SCREEN).read_bytes())["kept"], "pdf_id")

    def collect(row: Row) -> tuple[Row, dict[str, bytes]]:
        return observe(row, sources, groups, extra)

    with ThreadPoolExecutor(WORKERS) as pool, (dest / "manifest.jsonl").open("xb") as manifest:
        for split in SPLITS:
            with ZipFile(dest / f"pages-{split}.zip", "x") as archive:
                for batch in batched(stored_bills(files, split, labels), WORKERS * 2):
                    for bill, members in pool.map(collect, batch):
                        for name, data in members.items():
                            # Stable ZIP_STORED entries, one writer, no extraction of long paths.
                            archive.writestr(ZipInfo(name), data)
                            index.append(
                                {
                                    "source": name,
                                    "sha256": digest(data),
                                    "bytes": len(data),
                                    "location": bill["archive"],
                                }
                            )
                        manifest.write(encode(bill))
    (dest / "index.jsonl").write_bytes(b"".join(encode(r) for r in index))
    summary = verify(dest)
    (dest / "summary.json").write_bytes(encode(summary))


def check_links(bill: Row) -> None:
    """Reconstruct intended ordinals without mutating the manifest being checked."""
    links = [dict(link) for link in bill["page_links"]]
    observations = bill["observations_by_page"]
    require(
        [r["original_index"] for r in observations] == list(range(len(observations))),
        "Invalid observation order",
    )
    intended = bind_pages(links, observations, set(bill["excluded_by_ledger"]))
    require(
        intended == bill["pages"] and links == bill["page_links"],
        "Manifest original ordinal or OCR binding mismatch",
    )
    require(
        bill["quarantined"] == any(p["quarantined"] for p in links), "Manifest quarantine mismatch"
    )


def check_population(bills: list[Row]) -> Row:
    unique(bills, "sha256")
    unique(bills, "staged_sha256")
    result = {}
    for split in SPLITS:
        split_rows = [b for b in bills if b["split"] == split]
        counts: Counter[str] = Counter()
        for bill in split_rows:
            check_links(bill)
            counts["bills"] += 1
            counts["quarantined_bills"] += bill["quarantined"]
            for link in bill["page_links"]:
                counts["pages"] += 1
                counts["quarantined_pages"] += link["quarantined"]
                counts["stage1a_pages"] += link["stage1a"] is not None
                counts["clerk_positive_pages"] += link["stage2b_positive"]
                counts["quarantined_ocr_reads"] += link["attached_ocr_was_quarantined"]
        result[split] = dict(counts)
    # This is a fixed historical snapshot. A different cohort must be audited separately.
    for split, expected in (
        ("train", (1557, 2975, 2831, 12, 13, 10)),
        ("val", (169, 253, 253, 2, 2, 2)),
    ):
        keys = (
            "bills",
            "pages",
            "stage1a_pages",
            "quarantined_bills",
            "quarantined_pages",
            "quarantined_ocr_reads",
        )
        require(tuple(result[split][k] for k in keys) == expected, "Audited population changed")
    require(len(bills) == 1726, "Unexpected split in manifest")
    return result


def verify(dest: Path) -> Row:
    """Re-read archived bytes, including every individual OCR and observation payload."""
    members = unique(list(rows(dest / "index.jsonl")), "source")
    archives = ("pages-train.zip", "pages-val.zip")
    for name in archives:
        with ZipFile(dest / name) as archive:
            items = [k for k, v in members.items() if v["location"] == name]
            require(archive.namelist() == items, "Archive membership or order changed")
            for key in items:
                require(digest(archive.read(key)) == members[key]["sha256"], "ZIP entry changed")
    for key, entry in members.items():
        if entry["location"] not in archives:
            require(
                entry["location"] == "files"
                and not Path(key).is_absolute()
                and ".." not in Path(key).parts,
                "Unknown archive location",
            )
            require(file_digest(dest / "files" / key) == entry["sha256"], "Archived file changed")
    return {
        "splits": check_population(list(rows(dest / "manifest.jsonl"))),
        "files": len(members),
        "source_bytes": sum(entry["bytes"] for entry in members.values()),
        "checksums": {
            n: file_digest(dest / n) for n in ("index.jsonl", "manifest.jsonl", *archives)
        },
        "status": "archive_only",
    }


def publish(out: Path) -> Row:
    if out.exists():
        existing = json.loads((out / "summary.json").read_bytes())
        checked = verify(out)
        require(existing == checked, "Snapshot integrity failure")
        return checked
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix=".baseline-", dir=out.parent) as tmp:
        release = Path(tmp) / "baseline"
        release.mkdir()
        build(release)
        release.rename(out)
    report: Row = json.loads((out / "summary.json").read_bytes())
    return report


if __name__ == "__main__":
    print(json.dumps(publish(OUT), indent=2))
