"""Apply the approved decisions to the frozen archive before reconstructing bills."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

from document_ocr.atomic import atomic_publish_bytes, json_artifact_bytes
from scripts.r37_rebuild.local import ROOT, lines, verified
from scripts.r37_rebuild.triage import digest, unique_sources
from scripts.r37_rebuild.verify import require

SCOPE = ROOT / "scope_audit"
RESOLUTION = ROOT / "resolution"
READINGS = ROOT / "quality_readings"
OUTPUT = ROOT / "quality"
# These are the reviewed, user-approved releases. A new snapshot needs its own decisions.
SCOPE_HASH = "07df02880f8b7c774642e296533131f75efd86deb507d8839bd90bba8d80a9d0"
RESOLUTION_HASH = "e0374c370dfbb09e592af86d32f5ae0106b91a362cd3dcf4b8c654351042fb5f"


def load(path, expected):
    return [json.loads(line) for line in verified(path, expected).splitlines()]


def inputs():
    scope = json.loads(verified(SCOPE / "receipt.json", SCOPE_HASH))
    review = json.loads(verified(RESOLUTION / "summary.json", RESOLUTION_HASH))
    tables = {}
    for folder, pins in [(RESOLUTION, review["files"]), (SCOPE, scope["outputs"])]:
        for name, pin in pins.items():
            tables[Path(name).stem] = load(folder / name, pin)
    for name in ("local", "baseline"):
        path = ROOT / name / "manifest.jsonl"
        tables[name] = unique_sources(load(path, scope["inputs"][str(path)]))
    for name in ("history", "decisions", "historical_checks"):
        tables[name] = unique_sources(tables[name])
    return tables


def apply_scope(tables):
    """Match the original identity AND its compiled aliases. Fail on any lost decision."""
    history, archive = tables["history"], tables["baseline"]
    decisions = tables["decisions"]
    require(history.keys() == archive.keys(), "Historical population drift")
    require(decisions.keys() <= history.keys(), "Unknown source in exclusion list")
    require(not decisions.keys() & tables["historical_checks"].keys(), "Contradictory queues")
    sources = {}
    family_splits = {}
    forbidden = set()
    for s, d in decisions.items():
        b = archive[s]
        require(
            all(d[k] == b[k] for k in ("sha256", "split", "staged_sha256", "source_document_id"))
            and d["recommendation"]
            in {"exclude_out_of_scope", "exclude_test", "withhold_conflicting_issuance"}
            and d["original_path"] == history[s]["original"]
            and d["split"] == history[s]["split"] == tables["local"][s]["cohort"]
            and d["original_path"] == tables["local"][s]["path"]
            and d["training_approved"] is False,
            "Decision cannot be bound to archived identity",
        )
        forbidden.update((s, b["staged_sha256"], b["source_document_id"]))
    for s in sorted(history.keys() - decisions.keys()):
        old, b, raw = history[s], archive[s], tables["local"][s]
        require(
            b["split"] == old["split"] == raw["cohort"]
            and old["split"] in {"train", "val"}
            and old["original"] == raw["path"]
            and old["training_approved"] is False
            and b["family_group_id"] == old["family_group_id"]
            and family_splits.setdefault(b["family_group_id"], b["split"]) == b["split"]
            and not forbidden.intersection((s, b["staged_sha256"], b["source_document_id"])),
            "Split, alias or family conflict",
        )
        sources[s] = dict(
            sha256=s,
            split=b["split"],
            source=old["original"],
            pages=raw["pages"],
            family_group_id=b["family_group_id"],
            priority=s in tables["historical_checks"],
            training_approved=False,
        )
    return sources


def filter_tables(tables, sources):
    removed = tables["decisions"]
    require(
        Counter(r["recommendation"] for r in removed.values())
        == {"exclude_out_of_scope": 39, "exclude_test": 10, "withhold_conflicting_issuance": 1}
        and Counter(r["split"] for r in sources.values()) == {"train": 1513, "val": 163}
        and len(tables["historical_checks"]) == 333,
        "Approved scope has changed",
    )
    decisions = [
        {k: r[k] for k in ("sha256", "split", "kind", "recommendation", "check_replacement")}
        for _, r in sorted(removed.items())
    ]
    return {"filtered_sources": list(sources.values()), "removed": decisions}


def write_release(mode, folder, tables, metadata):
    """Publish immutable tables and the receipt last. Verify by byte comparison."""
    require(mode in {"dry", "publish", "verify"}, "Unknown publication mode")
    checks = {}
    for name, data in tables.items():
        path = folder / f"{name}.jsonl"
        payload = lines(data)
        checks[path.name] = hashlib.sha256(payload).hexdigest()
        if mode == "publish":
            atomic_publish_bytes(path, payload)
        if mode != "dry":
            require(digest(path) == checks[path.name], f"Table mismatch at {path}")
    receipt = json_artifact_bytes({**metadata, "files": checks})
    path = folder / "summary.json"
    if mode == "publish":
        atomic_publish_bytes(path, receipt)
    if mode != "dry":
        require(path.read_bytes() == receipt, "Changed quality receipt")
    return checks
