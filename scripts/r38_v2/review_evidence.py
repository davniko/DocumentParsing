"""Authenticated review inputs for local decisions on occupied V2 regions.

Each row binds the exact pre-review region values to the original proposal
and raster, two blinded visual judgements and the archived receipt(s).
The raw panels and responses stay in the private audit checkpoint.
"""

import json
from collections import defaultdict
from functools import lru_cache

from scripts.r38_supervision.store import ROOT, address, check, encode, read_checked, sha

from . import contract as c

DIRECTORY = ROOT / "review-12823-v2"


@lru_cache(maxsize=3)
def _load(task, digest):
    pages = defaultdict(dict)
    seen = set()
    for line in read_checked(DIRECTORY / f"{task}.jsonl", digest).splitlines():
        r = json.loads(line)
        slots = pages[address(r)]
        check(r["rid"] not in slots and r["case"] not in seen, "Duplicate review")
        seen.add(r["case"])
        slots[r["rid"]] = r
    return dict(pages)


def observations(page, targets, task, digest):
    rows = _load(task, digest).get(page.key)
    if not rows:
        return
    slots = dict(zip(targets["region_order"], targets["regions"], strict=True))
    check(rows.keys() <= slots.keys(), "Detached review region")
    for rid, evidence in rows.items():
        values = slots[rid]["values"]
        check(
            page.manifest["raster_sha256"] == evidence["raster_sha256"]
            and page.manifest["proposal_sha256"] == evidence["proposal_sha256"]
            and sha(encode(values)) == evidence["slot_sha256"]
            and len(evidence["visual"]) == 2,
            "Unbound review crop or changed initial target",
        )
        yield evidence, values


def receipt(evidence):
    return dict(case=evidence["case"], review_sha256=sha(encode(evidence)))


def bound(page, rid, witness, task, digest):
    row = _load(task, digest)[page.key][rid]
    check(
        witness["case"] == row["case"]
        and witness["review_sha256"] == sha(encode(row))
        and row["raster_sha256"] == page.manifest["raster_sha256"]
        and row["proposal_sha256"] == page.manifest["proposal_sha256"],
        "Changed visual review reference",
    )
    return row


def paired(page, rid):
    """Match the named region in both upstream inventories, independent of slot order."""
    semantic = page.measurement["semantic"]
    first = next(r for r in page.proposal["regions"] if r["id"] == rid)
    review = next(r for r in semantic["regions"] if r["region_id"] == rid)
    check(all(first[k] == review["first"][k] for k in c.TYPES), "Changed initial type")
    return first, review


def isolated(observation, semantic, rid):
    """Exclude unresolved identities, contested assignments and adverse history."""
    for key in ("cell_history", "attribute_history"):
        history = observation.get(key)
        if history and (
            rid in history["blocked_regions"]
            or rid in history.get("withheld_fields", {})
            or any(rid in v.get("center_objections", {}) for v in history["attempts"])
        ):
            return False
    second = semantic["second"]
    return not (
        not second
        or second["instance"] not in ("primary", "distinct")
        or semantic["canonical_mask"] != "proposed"
        or rid in observation["screen"]["cardinality"]["unresolved_instances"]
    )


def assigned(spans, rid):
    seen = False
    for s in spans:
        primary = s["first"]["region_id"] == rid
        secondary = bool(s["second"]) and s["second"]["region_id"] == rid
        if primary or secondary:
            if not (primary and secondary and s["placement_status"] == "matched_proposal"):
                return False
            seen = True
    return seen
