"""Publish a page-role training view of Stage B via python -m scripts.compile_flow_v8_stage_c.

The only mutable training field is page_role_proposal. Unresolved later sheets
remain addressable in Stage B and in the disposition ledger.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic_core import from_json, to_json

from scripts.r38_supervision.sequence_reader import _span

Row = dict[str, Any]
STAGE_B = Path("artifacts/flow_v8/dataset_r38_stage_b")
STAGE_C = STAGE_B.with_name("dataset_r38_stage_c")
CORPUS = Path("data/corpora/r38-flow-v7-20261223")
B_MANIFEST = "44adb7d14b8a774e3e9ebe19e35ad0b936290e0fb0c93d4eacd8dd34f1cc5a64"
INDEX = "ml-release-12823-v2/index.jsonl"
PAGES = "extraction-12823/pages.jsonl"
PAIRS = "extraction-12823/pairs.jsonl"
CELLS = "extraction-12823/cell_reviews.jsonl"
VISUAL = "review-12823-v2/pages.jsonl"
EVIDENCE = {
    INDEX: "02db335f364eb5943e6c6831dd6f09f2c9ffb37e33bd45f6f47021e0d531ceb3",
    PAGES: "be126ac41b88a365f9bd4cc1651d12eff1bd76f05fac9375a648ac7db210c2de",
    PAIRS: "1a55258246f106c74f952bb5a12fdf8309eeaf0640122ec49b17b3eda648581a",
    CELLS: "5bddf5e700e59fd4df81eb03758bf5d026a443d7b1e11210032c09de68e678b3",
    VISUAL: "497dc67eb589f835d1f3d32ef59c14607c4b4265609bf335c722096350cdad9a",
}
RIDER_FUNCTIONS = {"hybrid_rider": "extended", "continuation_rider": "schedule"}


def _key(source: str, physical: int) -> str:
    return hashlib.sha256(f"{source}:{physical}".encode()).hexdigest()[:16]


def _verified_rows(path: Path, expected: str) -> Iterator[tuple[bytes, Row]]:
    digest = hashlib.sha256()
    with path.open("rb", buffering=1024 * 1024) as stream:
        for line in stream:
            digest.update(line)
            yield line, from_json(line, cache_strings="keys")
    if digest.hexdigest() != expected:
        raise ValueError(f"Unverified Stage C input {path.name}")


def _index(root: Path, filename: str) -> dict[str, Row]:
    result = {}
    for _, row in _verified_rows(root / filename, EVIDENCE[filename]):
        b = row.get("binding", row)
        key = _key(b["sha256"], b["page_index"])
        if key in result:
            raise ValueError(f"Repeated page in {filename}")
        # A cell review includes every region and its evidence. Persist only the
        # independent page decision and binding needed by this projection.
        if filename == CELLS and row["decisions"] is not None:
            row = {"binding": b, "decisions": {"page_role": row["decisions"]["page_role"]}}
        result[key] = row
    return result


def _native(root: Path, page: Row) -> dict[int, str]:
    ref = page["native_ref"]
    name = Path(ref["file"])
    if name.is_absolute() or ".." in name.parts:
        raise ValueError("Invalid native observation path")
    with (root / "native" / name).open("rb") as stream:
        stream.seek(ref["offset"])
        data = stream.read(ref["length"])
    if len(data) != ref["length"] or hashlib.sha256(data).hexdigest() != ref["record_sha256"]:
        raise ValueError("Native observation digest mismatch")
    obs = from_json(data)
    if (
        obs["raster_sha256"] != ref["raster_sha256"]
        or obs["source_sha256"] != page["sha256"]
        or obs["source_page_index"] != page["page_index"]
        or obs["page_index"] != ref["logical_index"]
        or obs["pdf_id"] != ref["pdf_id"]
    ):
        raise ValueError("Native observation address mismatch")
    lines = {line["native_idx"]: line["text"] for line in obs["ocr_lines"]}
    if len(lines) != len(obs["ocr_lines"]):
        raise ValueError("Repeated native OCR index")
    return lines


def _verify_reference(root: Path, first: Row, later: Row, pair: Row) -> None:
    ref = pair["repeated_reference"]
    for side, page in (("first", first), ("later", later)):
        lines = _native(root, page)
        ids = pair[f"{side}_line_ids"]
        i = ref[f"{side}_id"]
        if (
            i not in ids
            or not set(ids) <= lines.keys()
            or _span(lines[i], ref["text"]) != ref[f"{side}_span"]
        ):
            raise ValueError("Pair citations or exact shared reference failed replay")


def _bind_page(record: Row, page: Row, index: Row) -> None:
    ref = page["native_ref"]
    if (
        any(
            page[k] != index[k]
            for k in (
                "sha256",
                "page_index",
                "role",
                "proposal_sha256",
                "split_group_id",
                "isolation_group_id",
            )
        )
        or any(
            record[k] != index[k]
            for k in (
                "logical_index",
                "split_group_id",
                "isolation_group_id",
            )
        )
        or any(ref[k] != index[k] for k in ("sha256", "page_index", "logical_index", "pdf_id"))
        or record["staged_role"] != index["role"]
    ):
        raise ValueError("Stage B page register conflict")


def _bind_pair(pages: dict[str, Row], page: Row, witness: Row) -> Row:
    b = witness["binding"]
    sha, ix, raster = b["first_page"]
    first = pages[_key(sha, ix)]
    if (
        witness["status"] != "answered"
        or witness["errors"]
        or first["role"] != "F"
        or first["native_ref"]["logical_index"] != 0
        or page["native_ref"]["logical_index"] <= 0
        or first["native_ref"]["raster_sha256"] != raster
        or page["native_ref"]["raster_sha256"] != b["raster"]
        or page["native_ref"]["pdf_id"] != first["native_ref"]["pdf_id"]
        or any(first[k] != page[k] for k in ("split_group_id", "isolation_group_id"))
    ):
        raise ValueError("Unbound or conflicting first/later pair")
    return first


def _shape(record: Row) -> str:
    # Follow the same priority as CompiledLeaf.structural_role.
    roles = set()
    for leaf in record["leaves"]:
        if leaf["v2_role_granted"] and leaf["semantic_role"] is not None:
            roles.add(leaf["semantic_role"])
        elif not (leaf["reader_explicit_role_conflict"] or leaf["reader_adverse_instance"]):
            roles.add(leaf["proposal_role"])
    if not roles.intersection({"cargo_canvas", "container_schedule_band"}):
        return "no_supported_body"
    if {"shipper", "notify", "consignee"} <= roles:
        return "retained_parties"
    if {"port_loading", "port_discharge"} <= roles and roles.intersection(
        {"vessel_voyage", "vessel_only", "voyage_only"}
    ):
        return "retained_route"
    return "reduced_body"


def _resolution(
    previous: str,
    pair: Row | None,
    cell: str | None,
    visual: tuple[str | None, str | None],
    shape: str,
) -> tuple[str | None, str]:
    """Route only positive subtype evidence. Never infer a subtype from a staging code."""
    if not pair or pair["page_role"] not in RIDER_FUNCTIONS:
        return None, "no_paired_rider"
    candidate = pair["page_role"]
    if pair["relationship"] != "continuation" or pair["same_shipment"] is not True:
        return None, "no_shared_continuation"
    if not pair["repeated_reference"]:
        return None, "no_exact_reference"
    if cell not in (None, candidate):
        return None, "cell_disagrees"
    aligned = visual == (candidate, RIDER_FUNCTIONS[candidate])
    if visual != (None, None) and not aligned:
        return None, "visual_disagrees"
    if shape == "no_supported_body" or (
        (shape == "reduced_body") != (candidate == "continuation_rider")
    ):
        return None, "structural_disagreement"
    if previous != "cover_bl" and (
        previous not in RIDER_FUNCTIONS or cell != candidate or not aligned
    ):
        return None, "no_unanimous_subtype_change"
    return candidate, "corroborated_continuation"


def _review(record: Row, page: Row, reviews: dict[str, Row], cells: dict[str, Row]):
    key = record["page_key"]
    visual = (None, None)
    if key in reviews:
        v = reviews[key]
        if (
            v["proposal_sha256"] != page["proposal_sha256"]
            or v["native_record_sha256"] != page["native_ref"]["record_sha256"]
            or v["raster_sha256"] != page["native_ref"]["raster_sha256"]
            or v["first"]["status"] != "answered"
            or v["second"]["status"] != "answered"
        ):
            raise ValueError("Visual role review conflict")
        visual = (v["first"]["answer"]["role"], v["second"]["answer"]["function"])
    cell = None
    if key in cells:
        w = cells[key]
        b = w["binding"]
        if b["proposal_sha256"] != page["proposal_sha256"] or (
            b["raster"] != page["native_ref"]["raster_sha256"]
        ):
            raise ValueError("Cell review conflict")
        if w["decisions"] is not None:
            cell = w["decisions"]["page_role"]
    return cell, visual


def _decide(record: Row, evidence: dict[str, dict[str, Row]], root: Path) -> Row:
    index, pages = evidence[INDEX], evidence[PAGES]
    pairs, cells, reviews = evidence[PAIRS], evidence[CELLS], evidence[VISUAL]
    k = record["page_key"]
    page = pages[k]
    _bind_page(record, page, index[k])
    cell, visual = _review(record, page, reviews, cells)
    witness = pairs.get(k)
    pair = witness["parsed"] if witness else None
    paired = pair["page_role"] if pair else None
    old = record["page_role_v2"] or record["page_role_proposal"]
    shape = _shape(record)
    destination = old
    if record["staged_role"] == "F":
        if old != "cover_bl" or record["logical_index"] != 0:
            raise ValueError("Unexpected Stage B front")
        why = "preserved_front"
    elif record["page_role_v2"] is not None:
        if old == "cover_bl":
            raise ValueError("Secondary page with granted cover role needs review")
        why = "preserved_grant"
    elif old is None:
        why = "no_observed_role"
    elif old != "cover_bl" and paired == old:
        why = "pair_agrees"
    else:
        candidate, why = _resolution(old, pair, cell, visual, shape)
        if candidate:
            first = _bind_pair(pages, page, witness)
            _verify_reference(root, first, page, pair)
            destination = candidate
        elif old == "cover_bl":
            destination = None
    return {
        "page_key": k,
        "split": record["assigned_split"],
        "stage": record["staged_role"],
        "original_proposal": record["page_role_proposal"],
        "granted_role": record["page_role_v2"],
        "pair_role": paired,
        "cell_role": cell,
        "visual_roles": list(visual),
        "body_evidence": shape,
        "action": "quarantine"
        if destination is None
        else "retain"
        if destination == old
        else "repair",
        "destination": destination,
        "reason": why,
    }


def _emit(source: Path, root: Path, out: Path) -> Row:
    raw = (source / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != B_MANIFEST:
        raise ValueError("Expected the frozen Stage B manifest")
    parent = from_json(raw)
    evidence = {k: _index(root, k) for k in EVIDENCE}
    counts = Counter()
    roles = Counter()
    overlays = Counter()
    seen = set()
    clusters = Counter()
    keys = ("isolation_group_id", "split_group_id")
    groups = {s: {k: set() for k in keys} for s in ("train", "val")}
    files = {}
    disposition = {}
    audit_path = out / "page_roles.jsonl"
    with audit_path.open("xb", buffering=1024 * 1024) as audit:
        for split in groups:
            filename = f"{split}_pages.jsonl"
            expected = parent["files"][filename]
            written = 0
            tally = Counter()
            digest = hashlib.sha256()
            with (out / filename).open("xb", buffering=1024 * 1024) as output:
                for ordinal, (line, r) in enumerate(
                    _verified_rows(source / filename, expected["sha256"])
                ):
                    if r["assigned_split"] != split or r["page_key"] in seen:
                        raise ValueError("Unexpected or duplicate Stage B split membership")
                    seen.add(r["page_key"])
                    receipt = _decide(r, evidence, root)
                    action = receipt["action"]
                    tally[action] += 1
                    receipt["source_row"] = ordinal
                    receipt["output_row"] = None if action == "quarantine" else written
                    audit.write(to_json(receipt) + b"\n")
                    if action == "quarantine":
                        continue
                    if action == "repair":
                        r["page_role_proposal"] = receipt["destination"]
                        line = to_json(r) + b"\n"
                    output.write(line)
                    digest.update(line)
                    written += 1
                    for k in keys:
                        groups[split][k].add(r[k])
                    if split == "train":
                        clusters[r["visual_cluster_id"]] += 1
                    roles[receipt["destination"]] += 1
                    counts["total_leaves"] += len(r["leaves"])
                    counts[r["staged_role"]] += 1
                    counts[f"covers_{split}"] += r["staged_role"] == "F"
                    overlays.update(x["role"] for x in r["overlays"])
            if (
                tally.total() != expected["rows"]
                or counts[f"covers_{split}"] != parent["compiled_counts"][f"covers_{split}"]
            ):
                raise ValueError("Stage B count or front identity mismatch")
            files[filename] = {"rows": written, "sha256": digest.hexdigest()}
            disposition[split] = dict(tally)
    if any(groups["train"][k] & groups["val"][k] for k in keys):
        raise ValueError("Shipment or isolation group overlap")
    manifest = {
        "protocol": parent["protocol"],
        "view": "stage_c_paired_page_roles_v1",
        "parent_manifest_sha256": B_MANIFEST,
        "parent_files": parent["files"],
        "v2_summary_sha256": parent["v2_summary_sha256"],
        "evidence_sha256": EVIDENCE,
        "files": files,
        "role_audit": {
            "file": audit_path.name,
            "sha256": hashlib.sha256(audit_path.read_bytes()).hexdigest(),
            "rows": len(seen),
            "dispositions": disposition,
            "changed_field": "page_role_proposal",
            "quarantine_source": "Stage B, source_row is zero based within split",
        },
        "compiled_counts": {
            "total_pages": sum(r["rows"] for r in files.values()),
            "train_pages": files["train_pages.jsonl"]["rows"],
            "val_pages": files["val_pages.jsonl"]["rows"],
            "covers_total": counts["F"],
            "covers_train": counts["covers_train"],
            "covers_val": counts["covers_val"],
            "riders_compiled": counts["R"],
            "legal_compiled": counts["L"],
            "overlay_roles": dict(overlays),
            "by_effective_page_role": dict(roles),
            "total_leaves": counts["total_leaves"],
        },
        "split_integrity": {
            "iso_group_overlap": 0,
            "shipment_group_overlap": 0,
            **{split: {k: len(groups[split][k]) for k in keys} for split in groups},
        },
        "visual_clusters": {
            "policy": "Frozen Stage B cluster IDs and per-page sampling weights. "
            "The sampler renormalizes over retained training rows.",
            "stage_b_clusters": parent["visual_clusters"]["n_train_clusters"],
            "retained_train_clusters": len(clusters),
            "largest_cluster": max(clusters.values()),
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def compile_stage_c(source: Path = STAGE_B, root: Path = CORPUS, output: Path = STAGE_C) -> Row:
    """Verify all inputs and build atomically in a new directory."""
    if output.exists():
        raise FileExistsError(f"Destination already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp) / "candidate"
        target.mkdir()
        manifest = _emit(source, root, target)
        target.rename(output)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=STAGE_B)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--output", type=Path, default=STAGE_C)
    args = parser.parse_args()
    print(json.dumps(compile_stage_c(args.source, args.corpus, args.output), indent=2))
