"""Publish or replay the R37 source review. No split reassignment or trainer export."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from scripts.r37_quality import evidence, observations, project, scope
from scripts.r37_rebuild.local import lines
from scripts.r37_rebuild.triage import address, digest, key_index
from scripts.r37_rebuild.verify import require

# The readings are private case evidence. Never re-use them against a different population.
READING_HASH = "a27de314c687cf135f746a4c48ba85182a3d175cd4392a9815bbcd9a846f3d69"


def read_evidence():
    paths = sorted(scope.READINGS.glob("*.jsonl"))
    pins = [(p.name, digest(p)) for p in paths]
    require(hashlib.sha256(lines(pins)).hexdigest() == READING_HASH, "Review set has changed")
    return {Path(name).stem: scope.load(scope.READINGS / name, pin) for name, pin in pins}


def proposals(tables):
    previous = key_index(tables["refinement"])
    booking = {
        tuple(r["check_replacement"]): s
        for s, r in tables["decisions"].items()
        if r["check_replacement"]
    }
    faces = key_index(tables["faces"])
    require(
        len(booking) == 2
        and booking.keys() == {k for k, r in faces.items() if r["scope"] == "archived_booking"}
        and not booking.keys() & previous.keys(),
        "Invalid booking repair set",
    )
    for k, s in booking.items():
        d = tables["decisions"][s]
        require(
            d["kind"] == "booking"
            and d["split"] == "train"
            and set(faces[k]["adjudication"]["members"]) == {s, k[0]},
            "Unlinked amendment",
        )
    return previous | {k: faces[k] for k in sorted(booking)}


def expansion_ledger(tables, result, reviews):
    proposed = key_index(r for r in result["bills"] if r["split"] == "expansion")
    for r in tables["faces"]:
        k = address(r)
        item = proposed.get(k)
        yield dict(
            sha256=k[0],
            page_index=k[1],
            prior_scope=r["scope"],
            queue=item["queue"] if item else "outside",
            review=reviews["expansion"].get(k) if item else reviews["withheld"].get(k),
            restricted_review=reviews["restricted"].get(k),
            role_review=reviews["overrides"].get(k),
            training_approved=False,
        )


def reference_only(tables, reviews):
    """Keep limited structural evidence discoverable outside all positive queues."""
    for r in tables["forms"]:
        s, i = address(r["page"])
        yield dict(sha256=s, indices=[i], origin="blank", training_approved=False)
    for r in tables["faces"]:
        note = reviews["withheld"].get(address(r))
        if note and note["decision"] == "structure":
            yield dict(
                sha256=r["sha256"], indices=r["indices"], origin="withheld", training_approved=False
            )
    for s, r in reviews["integrity"].items():
        if r["decision"] == "structure":
            yield dict(
                sha256=s,
                indices=list(range(tables["local"][s]["pages"])),
                origin="historical",
                training_approved=False,
            )


def build():
    tables = scope.inputs()
    sources = scope.apply_scope(tables)
    result = scope.filter_tables(tables, sources)
    expansion = proposals(tables)
    reviews = evidence.panels(tables, sources, expansion, read_evidence())
    components = list(
        evidence.groups(
            tables, reviews["identity"], reviews["aliases"], reviews["restricted"], reviews["links"]
        )
    )
    pages = observations.observations(tables, sources, reviews, expansion)
    result.update(project.project(tables, sources, pages, reviews, components, expansion))
    result["pages"] = [pages[k] for k in sorted(pages)]
    result["expansion"] = list(expansion_ledger(tables, result, reviews))
    result["exceptions"] = list(reviews["exceptions"].values())
    result["aliases"] = list(reviews["aliases"].values())
    result["limitations"] = list(reviews["numbering"].values())
    result["reference_only"] = list(reference_only(tables, reviews))
    result["additional_links"] = reviews["links"]
    require(
        len(result["expansion"]) == 747
        and sum(r["queue"] == "outside" for r in result["expansion"]) == 39,
        "Face inventory drift",
    )
    return result


def code():
    return {str(p): digest(p) for p in sorted(Path("scripts/r37_quality").glob("*.py"))}


def run(mode):
    before = code()
    result = build()
    require(code() == before, "Changed implementation during execution")
    metadata = dict(
        scope_sha256=scope.SCOPE_HASH,
        resolution_sha256=scope.RESOLUTION_HASH,
        observations_sha256=observations.OCR_HASH,
        readings_sha256=READING_HASH,
        code=before,
        counts=project.counts(result),
    )
    scope.write_release(mode, scope.OUTPUT, result, metadata)
    print(json.dumps(metadata["counts"], sort_keys=True))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dry", "verify", "publish"), nargs="?", default="dry")
    run(parser.parse_args().mode)
