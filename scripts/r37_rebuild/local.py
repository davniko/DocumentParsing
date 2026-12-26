"""Reconcile the audited V6.2 snapshot, freeze original bytes and assign source roles."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from document_ocr.atomic import atomic_publish_bytes, atomic_publish_json
from document_ocr.synthesis.flow_v6.corpus_compiler import build_leak_free_split_plan

ROOT = Path("data/corpora/r37-generator-rebuild-20261222")
AUDIT = Path("docs/r37-v62-data-audit-20261222")
CATALOG = "data/catalogs/classification-catalog-d52a5273b036/catalog.jsonl"
LEDGER = "artifacts/r37-structure-20261220"
FILTER = "data/corpora/paddle-bl-swb-filtered-max5/selection.json"
UNTAPPED = "data/corpora/paddle-bl-swb-untapped-v4-clipped5/selection-v4.json"
NEW = "artifacts/paddle-ocr/catalog-new296-clipped4-ppocr6-v1/firewall_audit.json"
OLD = "artifacts/macro-layout-flow-v4/post-ocr-firewall-audit-v4.json"
REVIEW = frozenset({"maritime", "dummy", "other", "image"})


def lines(rows):
    return b"".join(
        (json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode() for row in rows
    )


def verified(path, digest):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"source digest mismatch at {path}")
    return data


def register(mapping, key, value):
    if mapping.setdefault(key, value) != value:
        raise ValueError(f"Conflicting mapping for {key}")


def inventory():
    pins = json.loads((AUDIT / "pins.json").read_bytes())["repository_sha256"]
    follow = json.loads((AUDIT / "pilot-pins.json").read_bytes())
    pins.update(follow["repository_sha256_changed"])
    pins.update(json.loads((AUDIT / "post-pilot-counts.json").read_bytes())["other_inputs"])
    used = {}

    def read(key):
        used[key] = pins[key]
        payload = verified(key, pins[key])
        if key.endswith(".jsonl"):
            return [json.loads(line) for line in payload.splitlines()]
        return json.loads(payload)

    sources = read(f"{LEDGER}/sources.json")
    plan = build_leak_free_split_plan(
        read(f"{LEDGER}/ledger/groups.json"),
        read("artifacts/r37-generator-data-20261220/dataset/private.json"),
    )
    aliases = defaultdict(dict)
    labels = defaultdict(dict)
    counts = {}
    for row in read(CATALOG):
        label = (row["final"] or {}).get("final_classification_label") or row["status"]
        if row["dropped_report"] and row["dropped_report"]["values"]["reason"] == "Dummy document":
            label = "dummy"
        for a in row["local_snapshot_aliases"]:
            rec = a["snapshot_record"]
            sha = rec["source_sha256"]
            rel = Path(rec["snapshot_relative_path"])
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError("Invalid snapshot path")
            path = Path("data/snapshots") / Path(a["snapshot_root"]).name / rel
            register(aliases[sha], str(path), rec["source_size_bytes"])
            register(labels[sha], row["catalog_document_id"], label)
            register(counts, sha, rec["actual_page_count"])
    # Resolve ALL staged identities, including the five controls absent by direct digest.
    original = {"pdf_" + key: key for key in aliases}
    for d in read(UNTAPPED)["documents"]:
        register(original, "pdf_" + d["staged_sha256"], d["original_sha256"])
    base = {}
    for d in sources["documents"]:
        stage = d["staged_pdf_id"]
        digest = d["original_pdf_id"].removeprefix("pdf_")
        if original[stage] != digest:
            raise ValueError("Staging lineage changed")
        register(base, digest, stage)
    roles = {}
    for panel in sources["protected_panels"].values():
        for stage in panel.values():
            register(roles, original[stage], "protected")
    for group, role in [(plan.held_out_docs, "held"), (plan.hard_excluded_docs, "hard")]:
        for stage in group:
            register(roles, original[stage], role)
    for split in ("train", "val"):
        for d in read(f"artifacts/flow-v62-decoupled-data/decoupled_{split}_pages.jsonl"):
            if d["page_index"] == 0:
                register(roles, original[d["pdf_id"]], split)

    filtered = read(FILTER)
    legacy = {d["source_sha256"] for d in filtered["documents"]}
    old_flags = {d["source_sha256"]: d["reasons"] for d in filtered["excluded"]}
    new = read(NEW)
    kept = {d["sha256"] for d in new["kept"]}
    reasons = {original[d["pdf_id"]]: d["reason"] for d in read(OLD)["excluded_details"]}
    later = {original[d["pdf_id"]]: d["reason"] for d in new["dropped"]}
    rows = []
    for sha, paths in sorted(aliases.items()):
        classes = set(labels[sha].values())
        if sha in roles:
            cohort = roles[sha]
        elif classes & {"blc", "swb"}:
            cohort = "maritime"
        else:
            cohort = "dummy" if "dummy" in classes else "other"
        queue = cohort
        if cohort == "maritime":
            if sha in legacy and sha not in base:
                queue = "legacy"
            elif sha in base:
                if 0 not in plan.doc_quarantined_pages[base[sha]]:
                    raise ValueError("Unexpected missing base source")
                queue = "quarantine"
            elif sha in kept:
                queue = "noanswer"
            elif sha in later:
                queue = "newtemplate" if later[sha].startswith("template_leak") else "sparse"
            else:
                queue = "oldtemplate" if reasons[sha].startswith("template_leak") else "sparse"
        if len(set(paths.values())) != 1:
            raise ValueError("Inconsistent original lengths")
        path = ROOT / "local" / "originals" / cohort / (sha + ".pdf")
        rows.append(
            dict(
                sha256=sha,
                path=str(path),
                format="pdf",
                pages=counts[sha],
                size=next(iter(paths.values())),
                cohort=cohort,
                queue=queue,
                aliases=sorted(paths),
                historical_labels=labels[sha],
                filtered_reasons=old_flags.get(sha),
                v4_reason=reasons.get(sha),
                new297_reason=later.get(sha),
            )
        )
    # These are controls for this specific audited snapshot, never admission quotas.
    expected = json.loads((AUDIT / "post-pilot-counts.json").read_bytes())["groups"]["files"]
    expected.update(train=1557, val=169, held=164, protected=351, dummy=166, other=334)
    actual = Counter(r["queue"] for r in rows)
    if actual != expected or sum(r["pages"] for r in rows) != 7787:
        raise ValueError(f"Snapshot changed, audit required: {actual}")
    return rows, used


def copy_original(row):
    for name in row["aliases"]:
        data = verified(name, row["sha256"])
        if len(data) != row["size"]:
            raise ValueError("Source size changed")
    target = Path(row["path"])
    if not target.exists():
        atomic_publish_bytes(target, data)
    verified(target, row["sha256"])


def main():
    os.umask(0o077)
    rows, inputs = inventory()
    print(Counter(r["queue"] for r in rows), flush=True)
    # Copy the processed originals first. No staged/clipped version replaces a source.
    with ThreadPoolExecutor(8) as pool:
        for i, _ in enumerate(
            pool.map(copy_original, sorted(rows, key=lambda r: r["cohort"] in REVIEW)), 1
        ):
            if i % 500 == 0:
                print(i, flush=True)
    out = ROOT / "local"
    atomic_publish_json(out / "inputs.json", inputs)
    atomic_publish_bytes(out / "manifest.jsonl", lines(rows))


if __name__ == "__main__":
    main()
