"""Individually typed, already positioned fields reviewed in two visual contexts.

Use the original pair for attribution. A disputed classification is not
grounds to change identity, scope, placement or the number of printed units.
"""

from collections import Counter

from scripts.r38_refine import masks
from scripts.r38_supervision.reader_schema import REPEATABLE
from scripts.r38_supervision.store import check

from . import contract as c
from . import review_evidence as evidence
from .claims import Claim
from .freight_review import PURPOSES

DIGEST = "f67f0fad8de3aa9502c80cbe8b42fe7a3eb7ee2eccdfebba03c8b58168b0e025"

# These objections involve evidence the focused question actually reacquires.
# A local crop cannot override an assignment, PDF, ownership or source objection.
_REVIEWABLE = {
    "absent_or_ambiguous_title",
    "attribute_inventory",
    "category_dispute",
    "linked_distinct_group",
    "no_single_caption",
    "possible_combined_field",
    "table_actor",
}
_TABLES = {"cargo_header", "cargo_canvas", "container_band", "freight_table"}
_KEYS = ("semantic_role", "region_kind")


def _paid(a):
    if a and a["unit"] == "single" and a["basis"] in ("caption", "drawing"):
        return (a["r"], a["k"])
    return None


def _visual(v):
    if v["single"]:
        return tuple(v[k] for k in _KEYS)
    return None


def _corroborated(row):
    """Require the same blinded positive control to work in both views."""
    a, b = row["visual"]
    pair = _visual(a)
    if (
        not pair
        or pair != _visual(b)
        or any(x not in c.REGION[k] for k, x in zip(_KEYS, pair, strict=True))
    ):
        return None
    prior = row["prior"]
    if prior and (
        _paid(prior["pilot"]) != pair or any(_visual(prior[v]) != pair for v in ("A", "B"))
    ):
        return None
    good = []
    for view in ("local", "context"):
        reading = row["answers"][view]
        if reading["status"] != "answered" or _paid(reading["answer"]) != pair:
            return None
        good.append(
            {
                x["rid"]
                for x in reading["controls"]
                if x["rid"] != row["rid"]
                and x["expected"][1] != "freight_table"
                and _paid(x["answer"]) == tuple(x["expected"])
            }
        )
    shared = sorted(good[0] & good[1])
    if not shared:
        return None
    return pair, shared


def _attributed(page, rid, pair):
    first, review = evidence.paired(page, rid)
    if (
        page.manifest["role"] != "F"
        or page.manifest["prior_reader_block"]
        or page.manifest["benchmark24_block"]
        or not first["static_line_ids"]
        or first["unresolved_line_ids"]
        or not evidence.isolated(page.observation, review, rid)
        or not evidence.assigned(page.measurement["semantic"]["spans"], rid)
        or set(page.ml_trace["diagnostics"].get("type_veto", {}).get(rid, ())) - _REVIEWABLE
    ):
        return False
    fixed = {
        span["native_idx"]
        for span in page.measurement["semantic"]["spans"]
        if span["first"]["region_id"] == rid
        and span["first"]["kind"] == span["second"]["kind"] == "fixed"
    }
    if not set(first["static_line_ids"]) <= fixed:
        return False
    # At least one complete original attribution must support the reading.
    return any(tuple(r[k] for k in _KEYS) == pair for r in (first, review["second"]))


def _compatible(values, pair):
    role, kind = pair
    if kind in _TABLES or role in {"cargo_header", "cargo_canvas", "freight_charges"}:
        return False
    # A payment cell with an undetermined structural family belongs to the
    # dedicated freight review. Preserve independently known field-box parents.
    if role in PURPOSES and not values["kind_family"]:
        return False
    if any(values[k] is None for k in masks.XY):
        return False
    if any(values[k] not in (None, x) for k, x in zip(_KEYS, pair, strict=True)):
        return False
    return all(
        values[parent] in (None, lookup.get(value))
        for (_, parent, lookup), value in zip(c.FAMILIES, pair, strict=True)
    )


def claims(page, targets):
    pending = {}
    counts = Counter(token["values"]["semantic_role"] for token in targets["regions"])
    for row, v in evidence.observations(page, targets, "local", DIGEST):
        decision = _corroborated(row)
        if not decision:
            continue
        pair, controls = decision
        rid = row["rid"]
        if not _compatible(v, pair) or not _attributed(page, rid, pair):
            continue
        if not v["semantic_role"]:
            counts[pair[0]] += 1
        pending[rid] = row, v, pair, controls
    for rid, (row, v, pair, controls) in pending.items():
        if counts[pair[0]] != 1 and pair[0] not in REPEATABLE:
            continue
        for key, value in zip(_KEYS, pair, strict=True):
            if v[key] is None:
                yield Claim(
                    ("region", rid, key),
                    value,
                    "focused_field",
                    dict(**evidence.receipt(row), controls=controls),
                )


def verify(page, targets, event):
    _, rid, key = event["path"]
    w = event["witness"]
    row = evidence.bound(page, rid, w, "local", DIGEST)
    slot = targets["regions"][targets["region_order"].index(rid)]["values"]
    pair = tuple(slot[k] for k in _KEYS)
    controls = {
        ctrl["rid"]: tuple(ctrl["expected"]) for ctrl in row["answers"]["local"]["controls"]
    }
    for ref in w["controls"]:
        match = targets["regions"][targets["region_order"].index(ref)]["values"]
        check(tuple(match[k] for k in _KEYS) == controls[ref], "Changed blind control")
    check(
        _corroborated(row) == (pair, w["controls"])
        and _compatible(slot, pair)
        and _attributed(page, rid, pair)
        and slot[key] == event["after"]
        and (
            pair[0] in REPEATABLE
            or sum(t["values"]["semantic_role"] == pair[0] for t in targets["regions"]) == 1
        ),
        "Unsupported local field",
    )
