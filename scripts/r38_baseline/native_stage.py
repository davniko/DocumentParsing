"""Generate private R35 candidates and a separate, auditable disposition for each native child."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

from document_ocr.labeling_agents import r35_validation_gold as validation
from document_ocr.spatial_inputs.paddle import pages_from_record
from document_ocr.synthesis.direct_layout.post_ocr_align import (
    audit_r35_verbatim_and_contradictions,
)
from document_ocr.synthesis.evidence.plausibility import plausibility_findings
from document_ocr.synthesis.flow_v8.evidence_gate import audit_r35_post_ocr_evidence
from document_ocr.synthesis.paddle_validation import check_synthetic_relations
from scripts.r38_baseline.native_projection import (
    Hold,
    bind_form,
    bind_locations,
    bind_marks,
    bind_placement,
    check_destination,
    migrate,
    task,
)
from scripts.r38_baseline.native_render import digest, rows, write
from scripts.r38_baseline.native_rider import row_net_witness


@lru_cache(maxsize=1)
def _registry():
    return validation.CountryRegistry.load(
        Path.cwd(), expected_sha256=validation.DEFAULT_MANIFEST_SHA256
    )


def check(record):
    """Report each diagnostic separately. A usable target is not a training admission."""
    pages = pages_from_record(record)
    target = record["target"]
    _, findings = validation.run_r35_deterministic_gate(
        target, record["joinedRawText"], country_registry=_registry()
    )
    return {
        "errors": [[x.code, x.path] for x in findings if x.severity == "error"],
        "warnings": [[x.code, x.path] for x in findings if x.severity != "error"],
        "evidence": audit_r35_post_ocr_evidence(target, pages),
        "verbatim": audit_r35_verbatim_and_contradictions(target, pages),
        "plausibility": [str(x) for x in plausibility_findings(target)],
    }


def _lookup(path, key="sourceDocumentId"):
    out = {}
    for entry in rows(path):
        k = entry[key]
        if k in out:
            raise ValueError("duplicate source binding")
        out[k] = entry
    return out


def reflow_conflicts(replay, overprints):
    """Audit the final rectangles of neighbouring entries, including very unequal widths.

    An 80% vertical overlap samples the same baseline. Covering a fifth of
    the narrower line on that baseline caught shifted, adjacent printed
    values on the native panel, including quantity and voyage suffixes
    invisible to a union-area threshold. Preserve legal watermark overprints.
    """
    conflicts = []
    edits = {span["page"] for owner in replay["proof"] for span in owner["spans"]}
    geometries = replay["geometry"]["pages"]
    covered = {g["page"] for g in geometries}
    if len(covered) != len(geometries) or edits - covered:
        raise ValueError("unaccounted edited page")
    # Unchanged terms sheets commonly do not have a reflow ledger.
    for geometry in geometries:
        page = replay["pages"][geometry["page"]]
        if page["index"] != geometry["page"]:
            raise ValueError("reflow page changed")
        fragments = {
            (tuple(part["box"]), part["text"]): block["owner"]
            for block in geometry["blocks"]
            for part in block["physicalFragments"]
        }
        live = []
        for region in sorted(page["regions"], key=lambda z: z["box"][1]):
            left, top, right, bottom = region["box"]
            owner = fragments.get((tuple(region["box"]), region["text"]))
            live = [item for item in live if item[0]["box"][3] > top]
            for prev, other in live:
                if owner == other:
                    continue
                if owner is None or other is None:
                    label = region["text"] if owner is None else prev["text"]
                    fingerprint = hashlib.sha256(label.encode()).hexdigest()
                    if [page["index"], fingerprint] in overprints:
                        continue
                x, y, u, v = prev["box"]
                width = (min(u, right) - max(left, x)) / min(u - x, right - left)
                height = (min(v, bottom) - top) / min(v - y, bottom - top)
                if height >= 0.80 and width >= 0.20:
                    conflicts.append(
                        {
                            "page": page["index"],
                            "regions": [prev["index"], region["index"]],
                            "horizontal": width,
                            "vertical": height,
                            "bothOwned": owner is not None and other is not None,
                        }
                    )
            live.append((region, owner))
    return conflicts


def _family(args):
    archive, output, path, form, marks, placements, locations, expected, pins = args
    panel_path = archive / "panel" / (path.stem + ".json")
    for location in (path, panel_path):
        if digest(location) != pins[location.relative_to(archive).as_posix()]:
            raise ValueError("native archive digest changed")
    panel = json.loads(panel_path.read_bytes())
    seen = set()
    passed = 0
    with (
        (output / "readbacks" / path.name).open("x", encoding="utf-8") as audit,
        (output / "candidates" / path.name).open("x", encoding="utf-8") as out,
    ):
        for replay in rows(path):
            src = replay["sourceDocumentId"]
            doc = replay["documentId"]
            if src != path.stem:
                raise ValueError("wrong source in replay archive")
            if doc in seen:
                raise ValueError("duplicate replay ID")
            seen.add(doc)
            raw = replay["joinedRawText"]
            raw_hash = hashlib.sha256(raw.encode()).hexdigest()
            trace = dict(
                documentId=doc,
                sourceDocumentId=src,
                sourceFingerprint=replay["sourceFingerprint"],
                joinedRawTextSha256=raw_hash,
                renderFingerprint=replay["fingerprint"],
                changes=[],
            )
            edits = trace["changes"]
            try:
                t = migrate(replay, edits)
                placement_review = placements.pop(doc, None)
                bind_locations(t, replay, locations.pop(doc, []), trace)
                check_destination(replay)
                bind_form(t, replay, panel, form, edits)
                bind_placement(t, replay, placement_review, trace)
                bind_marks(t, replay, panel, marks, edits)
                net_review = row_net_witness(t, replay["pages"])
                if net_review:
                    trace["riderReview"] = net_review
                    del t["goodsItemDetails"][0]["netWeight"]
                    edits.append(("omit_unprinted_rider_net_total", len(net_review["rows"])))
            except Hold as exc:
                write(audit, {**trace, "hold": str(exc)})
                continue
            try:
                t = task().canonicalize(t)
                check_synthetic_relations(t)
            except ValueError as exc:
                write(audit, {**trace, "hold": str(exc).splitlines()[0]})
                continue
            record = dict(
                documentId=doc,
                sourceDocumentId=src,
                joinedRawText=raw,
                joinedRawTextSha256=raw_hash,
                pages=replay["pages"],
                target=t,
            )
            trace["diagnostics"] = check(record)
            trace["reflowConflicts"] = reflow_conflicts(replay, marks["reviewedOverprints"])
            trace["targetSha256"] = hashlib.sha256(task().serialize_target(t).encode()).hexdigest()
            write(audit, trace)
            write(out, record)
            passed += 1
    if placements or locations:
        raise ValueError("unmatched source reviews")
    if len(seen) != expected:
        raise ValueError("incomplete replay archive")
    return path.stem, passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--forms", required=True, type=Path)
    parser.add_argument("--marks", required=True, type=Path)
    parser.add_argument("--placements", required=True, type=Path)
    parser.add_argument("--locations", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    ns = parser.parse_args()
    forms = _lookup(ns.forms)
    marks = _lookup(ns.marks)
    placements = {}
    for doc, entry in _lookup(ns.placements, "documentId").items():
        placements.setdefault(entry["sourceDocumentId"], {})[doc] = entry
    locations = {}
    for entry in rows(ns.locations):
        locations.setdefault(entry["sourceDocumentId"], {}).setdefault(
            entry["documentId"], []
        ).append(entry)
    ns.output.mkdir(mode=0o700)
    for sub in ("readbacks", "candidates"):
        (ns.output / sub).mkdir(mode=0o700)
    paths = sorted((ns.archive / "replays").glob("*.jsonl"))
    if not paths:
        raise ValueError("empty replay archive")
    family_ids = {p.stem for p in paths}
    archive = json.loads((ns.archive / "manifest.json").read_bytes())
    if set(archive["families"]) != family_ids:
        raise ValueError("replay archive missing a parent")
    if (
        set(forms) != family_ids
        or set(marks) != family_ids
        or (placements.keys() | locations.keys()) - family_ids
    ):
        raise ValueError("bindings do not match the replay bank")
    with ProcessPoolExecutor(max_workers=ns.workers) as proc:
        counts = dict(
            proc.map(
                _family,
                (
                    (
                        ns.archive,
                        ns.output,
                        p,
                        forms[p.stem],
                        marks[p.stem],
                        placements.get(p.stem, {}),
                        locations.get(p.stem, {}),
                        archive["families"][p.stem],
                        {key: pin for key, pin in archive["files"].items() if p.stem in key},
                    )
                    for p in paths
                ),
            )
        )
    manifest = dict(
        families=counts,
        files={
            path.relative_to(ns.output).as_posix(): digest(path)
            for sub in ("readbacks", "candidates")
            for path in sorted((ns.output / sub).glob("*.jsonl"))
        },
        projected=sum(counts.values()),
        sourceManifest=digest(ns.archive / "manifest.json"),
        forms=digest(ns.forms),
        marks=digest(ns.marks),
        placements=digest(ns.placements),
        locations=digest(ns.locations),
    )
    (ns.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(manifest["projected"], "projected", sum(bool(v) for v in counts.values()), "families")


if __name__ == "__main__":
    main()
