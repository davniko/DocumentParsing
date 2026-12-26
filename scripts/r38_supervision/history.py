"""Reproduce the private R38 historical location side tables.

Run python -m scripts.r38_supervision.history build or verify. Both modes
replay the pinned inputs. Repeated builds verify an existing immutable release.
No labels are emitted for training or for a blind reader.

sources.jsonl has one row per selected historical file. Its starts are original
bill-start ordinals and target_ref.line is one-based. pages[].page_sha256 pins
the original OCR payload. A missing target or field never proves absence.

identifiers.jsonl has one row per historical bill number, equipment or seal
path. Each occurrence has an owner [sha256, original bill start] and spans
on (sha256, page_index) in native/pages.jsonl, i.e. (source_sha256,
source_page_index) in a native observation. native_idx indexes the original
OCR line. [start, end) slices Unicode code points in that line. Candidates with
conflicting occurrences retain the alternatives for review. proposed_start is
a nullable location hint. Only corroborated_control marks same-path R27
agreement without competing R34 paths, still subject to ownership review.

edits.jsonl retains in-scope replacement occurrences keyed by sha256 and
zero-based edit_index into the proof file. proof_owner is the privacy edit's
identifier, not the semantic owner of any shipment fact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

from document_ocr.atomic import read_regular_file_bytes
from scripts.r38_supervision import history_evidence, store
from scripts.r38_supervision.history_evidence import (
    Row,
    gold_proposals,
    proof_occurrences,
    silver_proposals,
    silver_view,
)
from scripts.r38_supervision.store import check as require
from scripts.r38_supervision.store import encode, sha

ROOT = Path(__file__).resolve().parents[2]
BASE = store.SOURCE / "baseline"
SELECTION = store.SELECTION
OUT = store.ROOT / "history"
PLAN = Path("docs/analysis/r30-full-rebase-20261102/plan.json")
BEFORE = Path("docs/analysis/r27-real-anonymization-20261016/before/real-train.jsonl")
R30 = Path("artifacts/paddle-migration/r30-full-rebase-20261102")
PILOT = R30.parent / "r30-pilot-20261102"
PINS = {
    SELECTION / "summary.json": store.PARENT,
    BASE / "manifest.jsonl": "a4ce24bbaacefdc096b785eaf27997e3872baf58ca3dfb3cb9010431bc993746",
    BASE / "index.jsonl": "025b9f2163a0f176b8e8539e2fd8001ce34a2daf9ed7c4640b1a5febfa7f8c58",
    PLAN: "86a2a80120076a68a39399e30fbcc6c1dbedc03d7342fb1c7e17f24c311b9162",
    BEFORE: "a11f784fa8ee96d57d73f584a4714fc4a38204455b0e7577212103ba704ccc0b",
}
# The rebase plan pins its native files, but predates the individual reviews.
# Bind the latter separately with sha256sum format, sorted by relative path.
PROOFS_SHA256 = "afcef91f36c2e7b5c6b08d0dec836848e06e01b096f2229400149e91fe8a6c12"
TABLES = ("sources", "identifiers", "edits")
VERSIONS = {
    "real-train.jsonl": "r34_anonymized",
    "r34v2_silver_labels.jsonl": "r34v2_silver",
    "silver-mining-885.jsonl": "r33_mining",
    "untapped-silver-r33.jsonl": "r33_untapped",
    "recovered-relaxed-silver-v4.jsonl": "r33_relaxed",
    "v3-tail-promoted-silver.jsonl": "r33_tail_v3",
    "v4-tail-promoted-silver.jsonl": "r33_tail_v4",
}


def pinned(path: Path) -> bytes:
    return store.read_checked(ROOT / path, PINS[path])


def index(rows, field):
    result = {}
    for row in rows:
        key = row[field]
        require(key not in result, "Duplicate historical identity or ordinal")
        result[key] = row
    return result


def load_scope() -> dict[str, Row]:
    files = json.loads(pinned(SELECTION / "summary.json"))["files"]
    baseline = index(map(json.loads, pinned(BASE / "manifest.jsonl").splitlines()), "sha256")
    sources = {}
    expected = {}
    for split in ("train", "val"):
        for b in store.table(SELECTION, f"{split}_bills.jsonl", files):
            s, start = b["sha256"], b["page_index"]
            original = baseline[s]
            row = sources.setdefault(
                s,
                {
                    "sha256": s,
                    "split": split,
                    "group_id": b["group_id"],
                    "family_group_id": b["family_group_id"],
                    "starts": [],
                    "pages": {},
                    "baseline": original,
                },
            )
            require(
                b["split"] == original["split"] == row["split"] == split
                and b["use"] == "bill"
                and not b["training_approved"]
                and b["group_id"] == row["group_id"]
                and b["family_group_id"] == original["family_group_id"]
                and b["legacy_source_grade"] == original["label_source"]
                and start not in row["starts"],
                "Bill identity, permission or split mismatch",
            )
            row["starts"].append(start)
            for occ in b["occurrences"]:
                if occ["artwork"] != "primary":
                    require(occ["artwork"] in ("repeat", "reserved"), "Unknown occurrence")
                    continue
                key = s, occ["page_index"]
                require(
                    key not in expected
                    and occ["owner"] == [s, start]
                    and occ["sha256"] == s
                    and occ["role"] in ("F", "R", "L")
                    and (occ["role"] == "F") == (key[1] == start),
                    "Unowned or overlapping evidence page",
                )
                expected[key] = occ
        for p in store.table(SELECTION, f"{split}_pages.jsonl", files):
            if p["use"] != "bill":
                continue
            s, i = p["sha256"], p["page_index"]
            occ = expected.pop((s, i), None)
            require(
                occ is not None
                and all(p[k] == v for k, v in occ.items())
                and p["split"] == split
                and not p["raster_only"]
                and not p["training_approved"],
                "Page selection mismatch",
            )
            sources[s]["pages"][i] = p
    require(not expected, "Missing primary pages")
    for row in sources.values():
        row["starts"].sort()
        require(all(i in row["pages"] for i in row["starts"]), "Missing selected face")
    return sources


def page_ocr(meta: Row, base: Row, archives: dict[str, ZipFile]) -> Row:
    idx = meta["page_index"]
    if meta["archive"]:
        require(
            meta["archive"] == (BASE / base["archive"]).as_posix()
            and base["observations_by_page"][idx]["receipt"] == meta["path"],
            "Incorrect archived OCR reference",
        )
        blob = archives[base["split"]].read(meta["path"])
    else:
        blob = read_regular_file_bytes(ROOT / meta["path"])
    require(sha(blob) == meta["page_sha256"], "Historical OCR receipt digest mismatch")
    data = json.loads(blob)
    if meta["archive"]:
        require(
            data["source_sha256"] == base["staged_sha256"]
            and data["document_id"] == "pdf_" + base["staged_sha256"],
            "Unexpected staged PDF identity",
        )
    else:
        require(data["sha256"] == base["sha256"], "Unexpected original PDF identity")
    result = data["result"]
    lines = result["lines"]
    require(
        data["page_index"] == idx
        and data["raster"]["raster_sha256"] == meta["raster_sha256"]
        and result["width"] > 0
        and result["height"] > 0
        and len({r["index"] for r in lines}) == len(lines)
        and all(type(r["index"]) is int and r["index"] >= 0 and len(r["bbox"]) == 4 for r in lines)
        and sum(bool(r["text"].strip()) for r in lines) == meta["nonblank_lines"],
        "Malformed native OCR receipt",
    )
    return {
        "page_index": idx,
        "role": meta["role"],
        "owner": meta["owner"],
        "page_sha256": meta["page_sha256"],
        "clockwise_degrees": meta["clockwise_degrees"],
        "width": result["width"],
        "height": result["height"],
        "lines": lines,
    }


def target_version(base: Row, record: Row) -> str:
    version = VERSIONS[Path(base["target_ref"]["file"]).name]
    key = base["source_document_id"]
    require(isinstance(record["target"], dict), "Missing historical target")
    if version == "r34_anonymized":
        require(
            base["label_source"] == "gold_real"
            and record["documentId"] == key
            and record["sourceDocumentId"] == key,
            "R34 identity mismatch",
        )
    else:
        require(
            base["label_source"] == "r34v2_silver" and key == "pdf_" + base["staged_sha256"],
            "Silver target does not belong to staged document",
        )
        if version == "r34v2_silver":
            require(
                record["pdf_id"] == record["source_document_id"] == key
                and record["parse_ok"] is True
                and record["loop_stopped"] is False,
                "Invalid R34v2 source or decoding failure",
            )
        else:
            relaxed = version == "r33_relaxed"
            require(
                record["documentId"] == key
                and (relaxed or record["sourceDocumentId"] == key)
                and record["labelSource"] == ("silver_r33_relaxed" if relaxed else "silver_r33"),
                "Older silver identity or version mismatch",
            )
    return version


def targets(sources: dict[str, Row]) -> Iterator[tuple[Row, Row | None, str, Row | None]]:
    """Resolve the actual winning row once. Digest failures prevent publication."""
    manifest = {
        r["source"]: r["sha256"]
        for r in map(json.loads, pinned(BASE / "index.jsonl").splitlines())
        if r["location"] == "files"
    }
    refs = defaultdict(dict)
    for s, row in sorted(sources.items()):
        base = row["baseline"]
        ref = base["target_ref"]
        if ref is None:
            require(base["label_source"] == "none", "Unresolved historical target")
            yield row, None, "none", None
            continue
        file, line = ref["file"], ref["line"]
        require(file in manifest and line not in refs[file], "Unpinned or reused label line")
        refs[file][line] = s
    for name, pending in sorted(refs.items()):
        h = hashlib.sha256()
        with (ROOT / BASE / "files" / name).open("rb") as stream:
            for i, blob in enumerate(stream, 1):
                h.update(blob)
                if i not in pending:
                    continue
                row = sources[pending.pop(i)]
                rec = json.loads(blob)
                version = target_version(row["baseline"], rec)
                yield (
                    row,
                    rec,
                    version,
                    {
                        "file": (BASE / "files" / name).as_posix(),
                        "file_sha256": manifest[name],
                        "line": i,
                        "line_sha256": sha(blob),
                    },
                )
        require(not pending and h.hexdigest() == manifest[name], "Stale target source or row")


def proof_source(source: Row, plan: Row, before: Row, hashes: dict[str, str]) -> tuple:
    doc = source["baseline"]["source_document_id"]
    entry = plan[doc]
    path = R30 / "sources" / f"{doc}.json"
    require(entry["path"] == path.as_posix(), "Unexpected rebase source reference")
    native = json.loads(store.read_checked(ROOT / path, entry["sha256"]))
    require(
        native["documentId"] == doc
        and native["split"] == "real-train"
        and native["source"]["source_sha256"] == source["sha256"]
        and len(source["starts"]) == 1,
        "Original source mismatch",
    )
    folder = PILOT / "privacy-proposals" if entry["pilotImported"] else R30 / "staged-real"
    proof_path = (folder / f"{doc}.json").as_posix()
    require(proof_path not in hashes, "Reused historical proof")
    blob = read_regular_file_bytes(ROOT / proof_path)
    proof = json.loads(blob)
    hashes[proof_path] = sha(blob)
    prior = before[doc]
    return (
        native,
        proof,
        prior["target"],
        {
            "native_path": entry["path"],
            "native_sha256": entry["sha256"],
            "native_fingerprint": native["nativeFingerprint"],
            "proof_path": proof_path,
            "proof_sha256": hashes[proof_path],
            "proof_status": proof["status"],
            "pilot_imported": entry["pilotImported"],
            "r27_line": prior["line"],
        },
    )


def account(counts, split, version, rows):
    family = "gold" if version == "r34_anonymized" else "silver"
    for r in rows:
        key = f"{family}/{split}/{r['kind']}"
        totals = counts[key]
        totals["paths"] += 1
        totals["occurrences"] += len(r["occurrences"])
        totals["linked"] += int(r["proposed_start"] is not None)
        totals["status/" + r["status"]] += 1
        for reason in r["reasons"]:
            totals["reason/" + reason] += 1
        if family == "gold":
            totals["corroborated"] += int(r["corroborated_control"])
            totals["r27/" + r["r27_same_path"]] += 1
        else:
            totals["located"] += int(
                bool(r["occurrences"] or r["legal_hits"] or r["unmappable_hits"])
            )
            totals["legal_hits"] += r["legal_hits"]
            totals["unmappable_hits"] += r["unmappable_hits"]


def collect(archives: dict[str, ZipFile], counts) -> Iterator[tuple[str, Row]]:
    sources = load_scope()
    plan = index(
        (r for r in json.loads(pinned(PLAN))["sources"] if r["split"] == "real-train"), "id"
    )
    before = index(
        (dict(json.loads(line), line=i) for i, line in enumerate(pinned(BEFORE).splitlines(), 1)),
        "documentId",
    )
    hashes = {}
    for source, record, version, ref in targets(sources):
        base = source["baseline"]
        split = source["split"]
        starts = source["starts"]
        pages = {i: page_ocr(m, base, archives) for i, m in sorted(source["pages"].items())}
        identity = {
            "sha256": source["sha256"],
            "split": split,
            "group_id": source["group_id"],
            "version": version,
            "training_approved": False,
            "loss_mask": False,
        }
        edits = []
        evidence = None
        target = record["target"] if record is not None else {}
        counts["sources/" + split][version] += 1
        counts["starts/" + split][version] += len(starts)
        for k, v in target.items():
            if v is not None:
                counts["populated/" + version][k] += 1
        if version == "r34_anonymized":
            native, proof, old, evidence = proof_source(source, plan, before, hashes)
            edits, replacements, support = proof_occurrences(pages, native, proof)
            evidence["coverage"] = dict(support)
            counts["proof/" + split].update(support)
            for page in pages.values():
                page["view"] = "r30_native_exact"
                counts["proof/" + split]["regions"] += len(page["lines"])
                counts["proof/" + split]["nonblank"] += sum(
                    bool(line["text"].strip()) for line in page["lines"]
                )
            proposals = gold_proposals(target, old, replacements)
        elif record is not None:
            attached = index(record["pages"], "index") if "pages" in record else None
            for page in pages.values():
                page["view"] = silver_view(page, attached)
            proposals = silver_proposals(target, pages, starts)
            if len(starts) > 1:
                bill = next((p for p in proposals if p["kind"] == "bill"), None)
                n = len({o["owner"][1] for o in bill["occurrences"]}) if bill else 0
                counts["silver_multiple_starts"][
                    "none" if not n else "one" if n == 1 else "many"
                ] += 1
        else:
            for page in pages.values():
                page["view"] = "no_target"
            proposals = []
        counts["views/" + version].update(p["view"] for p in pages.values())
        account(counts, split, version, proposals)
        yield (
            "sources",
            {
                **identity,
                "family_group_id": source["family_group_id"],
                "source_document_id": base["source_document_id"],
                "staged_sha256": base["staged_sha256"],
                "starts": starts,
                "legacy_grade": base["label_source"],
                "target_ref": ref,
                "proof": evidence,
                "scope": "file" if record is not None else "no_historical_target",
                "populated_fields": sorted(k for k, v in target.items() if v is not None),
                "pages": [
                    {k: v for k, v in page.items() if k != "lines"} for page in pages.values()
                ],
                "edit_count": len(edits),
                "identifier_count": len(proposals),
            },
        )
        for edit in edits:
            yield "edits", {**identity, **edit}
        for proposal in proposals:
            yield "identifiers", {**identity, **proposal}
    text = "".join(f"{h}  {path}\n" for path, h in sorted(hashes.items()))
    require(sha(text.encode()) == PROOFS_SHA256, "Historical proof files changed")


def replay(folder: Path, *, verify: bool) -> Row:
    """Compare every byte on verification, independent of the stored totals."""
    modules = (sys.modules[__name__], history_evidence)
    code = store.code(*modules)
    counts = defaultdict(Counter)
    digests = {name: hashlib.sha256() for name in TABLES}
    if verify:
        expected = {name + ".jsonl" for name in TABLES} | {"summary.json"}
        require(
            not folder.is_symlink()
            and folder.is_dir()
            and {p.name for p in folder.iterdir()} == expected
            and all((folder / f).is_file() and not (folder / f).is_symlink() for f in expected),
            "Unexpected or incomplete historical release",
        )
    with ExitStack() as stack:
        archives = {
            k: stack.enter_context(ZipFile(ROOT / BASE / f"pages-{k}.zip"))
            for k in ("train", "val")
        }
        files = {
            name: stack.enter_context((folder / f"{name}.jsonl").open("rb" if verify else "xb"))
            for name in TABLES
        }
        for key, row in collect(archives, counts):
            payload = encode(row)
            if verify:
                require(files[key].read(len(payload)) == payload, f"Changed {key} evidence")
            else:
                files[key].write(payload)
            digests[key].update(payload)
            counts["rows"][key] += 1
        if verify:
            require(not any(f.read(1) for f in files.values()), "Trailing historical records")
    require(code == store.code(*modules), "History implementation changed during replay")
    summary = {
        "format": "r38-history-v1",
        "use": "review_after_blind_read_only",
        "training_approved": False,
        "missing_fields_are_negative": False,
        "address": ["sha256", "page_index", "native_idx", "start", "end"],
        "offsets": "zero_based_half_open_unicode_code_points",
        "inputs": {p.as_posix(): h for p, h in PINS.items()},
        "proof_set_sha256": PROOFS_SHA256,
        "selection_sha256": store.PARENT,
        "code": code,
        "files": {name + ".jsonl": h.hexdigest() for name, h in digests.items()},
        "counts": dict(counts),
    }
    summary_path = folder / "summary.json"
    if verify:
        require(summary_path.read_bytes() == encode(summary), "Changed history summary")
    else:
        with summary_path.open("xb") as stream:
            stream.write(encode(summary))
    return summary


def run(mode: str, folder: Path = OUT) -> Row:
    require(mode in ("build", "verify"), "Invalid historical evidence command")
    require(not folder.is_symlink(), "Invalid historical output path")
    if mode == "verify" or folder.exists():
        return replay(folder, verify=True)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".history-") as tmp:
        staging = Path(tmp)
        summary = replay(staging, verify=False)
        require(not folder.exists(), "Historical evidence published concurrently")
        staging.rename(folder)
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    result = run(parser.parse_args().mode)
    print(json.dumps({"receipt": sha(encode(result)), "counts": result["counts"]}, sort_keys=True))
