"""Restricted structural parents and visible print observations for V2.

Read only the authenticated V1 evidence. No cell here may confirm another
cell, promote an instance, authorize reuse or supply a missing child label.
"""

from __future__ import annotations

from collections import defaultdict

from scripts.r38_supervision import projection
from scripts.r38_supervision.store import address, check

from .claims import Claim
from .contract import KIND_FAMILY, ROLE_FAMILY
from .printing_geometry import Placement

_PROBLEMS = {"compound", "fragment", "extra"}
_LOCATION = ("x1", "y1", "x2", "y2")


def _families(rid, values, read):
    """Two distinct children, same parent. A null is never a family vote."""
    if read["first_same_role"] or read["second_same_role"]:
        return
    for name, child, companion, families in (
        ("role_family", "semantic_role", "region_kind", ROLE_FAMILY),
        ("kind_family", "region_kind", "semantic_role", KIND_FAMILY),
    ):
        a, b = read["first"], read["second"]
        if (
            values[child] is None
            and values[companion] is not None
            and a[companion] == b[companion] == values[companion]
            and a[child] != b[child]
            and a[child] in families
            and families.get(b[child]) == families[a[child]]
        ):
            yield Claim(
                ("region", rid, name),
                families[a[child]],
                "shared_" + name,
                dict(children=[a[child], b[child]], companion=values[companion]),
            )


def _attributes(page):
    record = page.attribute
    check(
        (record["call_id"] if record else None) == page.manifest["attribute_call_id"],
        "Detached print review",
    )
    if not record or record["decisions"] is None:
        return {}
    rows = record["decisions"]["regions"]
    reviews = {r["id"]: r for r in rows}
    check(
        not record["errors"]
        and address(record["binding"]) == page.key
        and record["binding"]["proposal_sha256"] == page.proposal["proposal_sha256"]
        and len(rows) == len(reviews)
        and reviews.keys() == set(page.ml["targets"]["region_order"]),
        "Detached print citations",
    )
    return reviews


def _objections(page):
    o = page.observation
    affected = set()
    for key in ("cell_history", "attribute_history"):
        history = o.get(key)
        if history:
            affected.update(history["blocked_regions"])
            affected.update(history.get("withheld_fields", {}))
            for attempt in history["attempts"]:
                affected.update(attempt.get("center_objections", {}))
    if page.local_index["scope"] == "local":
        cells = page.local_trace["proof"]["cells"]
        affected.update(k for k, reasons in cells["reasons"].items() if reasons)
    return affected


def _assignments(semantic, owners, affected):
    """Reject disputed sources and receivers. Family votes need assignment
    agreement, whereas new print evidence additionally needs fine ownership.
    """
    spans = semantic["spans"]
    used = set()
    for s in spans:
        rid, second = s["first"]["region_id"], s["second"]
        if not second or second["region_id"] != rid or s["placement_status"] != "matched_proposal":
            affected.add(rid)
            if second:
                affected.add(second["region_id"])
    assigned = defaultdict(lambda: defaultdict(set))
    uncertain = set()
    for atom in owners["spans"]:
        idx = atom["semantic_index"]
        rid, i = atom["region_id"], atom["native_idx"]
        s = spans[idx]
        check(
            idx >= 0
            and s["first"]["region_id"] == rid
            and s["native_idx"] == i
            and s["start"] <= atom["start"] < atom["end"] <= s["end"],
            "Detached print ownership",
        )
        used.add(idx)
        assigned[rid][atom["kind"]].add(i)
        if atom["reasons"] or not atom["layout_supported"] or atom["kind"] == "unresolved":
            uncertain.add(rid)
    check(len(used) == len(spans), "Incomplete semantic partition")
    return assigned, uncertain


def _presence(region, values, attribute, groups, caption):
    """Positive evidence only. A graphic, count absence or OCR silence cannot
    refute visible print. Only V1's own supported none supplies a negative.
    """
    rid = region["id"]
    bucket = values["n_static_lines_bucket"]
    path = ("region", rid, "print_present")
    if values["static_chrome_kind"] is not None:
        kind = values["static_chrome_kind"]
        check(bucket is None or (bucket == "0") == (kind == "none"), "Conflicting print count")
        return Claim(path, kind != "none", "observed_chrome", dict(kind=kind))
    if (
        bucket in (None, "0")
        or not groups
        or not attribute
        or attribute["basis"] not in ("fixed", "mixed", "issuer")
        or "none" in (region["static_chrome_kind"], attribute["static_chrome_kind"])
    ):
        return None
    fixed = groups.get("fixed", set()) | groups.get("issuer", set())
    cited = fixed.intersection(attribute["line_ids"])
    if not cited:
        return None
    check(
        caption["masks"]["n_static_lines_bucket"]
        and caption["n_static_lines_bucket"] == bucket == projection._bucket(len(fixed))
        and fixed == set(caption["stationery_line_ids"]),
        "Detached static line count",
    )
    return Claim(
        path,
        True,
        "witnessed_stationery",
        dict(bucket=bucket, cited_id=min(cited), basis=attribute["basis"]),
    )


def claims(page):
    """Yield sparse, independent changes to the coarse view, never to V1."""
    ml, p, m, o = page.ml, page.proposal, page.measurement, page.observation
    check(
        ml is not None
        and ml["field_supervision_approved"] is True
        and ml["training_approved"] is False
        and address(ml) == address(m) == address(o) == page.key
        and p["proposal_sha256"]
        == ml["proposal_sha256"]
        == m["proposal_sha256"]
        == o["proposal_sha256"],
        "Unbound print source",
    )
    target = ml["targets"]
    sem, owners = m["semantic"], o["local"]["owners"]
    attrs = _attributes(page)
    affected = _objections(page)
    assigned, uncertain = _assignments(sem, owners, affected)
    geometry = Placement(page)
    scoped = not o["scope"]["blocks"] and not m["targeted"]
    # ML region order names the occupied prefix, not the order of the
    # proposal. Keep unobserved suffix slots out of the evidence join.
    order = target["region_order"]
    slots = {key: target["regions"][i] for i, key in enumerate(order)}
    regions = {r["id"]: r for r in p["regions"]}
    reads = {r["region_id"]: r for r in sem["regions"]}
    captions = {r["region_id"]: r for r in owners["captions"]}
    check(
        len(order)
        == len(slots)
        == len(p["regions"])
        == len(sem["regions"])
        == len(owners["captions"])
        and slots.keys() == regions.keys() == reads.keys() == captions.keys(),
        "Incomplete print evidence join",
    )
    for rid, slot in slots.items():
        r, read, caption = regions[rid], reads[rid], captions[rid]
        v = slot["values"]
        check(
            all(read["first"][k] == r[k] for k in read["first"])
            and all(slot["mask"][k] is (x is not None) for k, x in v.items()),
            "Detached V1 print token",
        )
        if not any(slot["mask"].values()):
            continue
        a = attrs.get(rid)
        groups = assigned.get(rid) if rid not in affected else None
        reliable = groups if rid not in uncertain and not caption.get("incoming_disputes") else None
        presence = _presence(r, v, a, reliable, caption)
        if presence:
            yield presence
        second = read["second"]
        if (
            not scoped
            or not groups
            or not second
            or second["instance"] != "primary"
            or second["peer"] is not None
            or (a and a["basis"] in _PROBLEMS)
            or not all(v[k] is not None for k in _LOCATION)
        ):
            continue
        yield from _families(rid, v, read)
        if reliable:
            placement = geometry.claim(r, v, reliable, a)
            if placement:
                yield placement
