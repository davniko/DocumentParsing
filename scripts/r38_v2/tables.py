"""Scoped V2 observations on existing authenticated, issued V1 anchors.

A reader's omission never implies an unused column. An explicit terminal
decision needs two complete header inventories. Divider evidence is local
to a single segment. In particular slot zero carries no divider label.
"""

from __future__ import annotations

from scripts.r38_refine import (
    allocation_absence,
    allocation_captions,
    allocation_support,
    attribute_tables,
    attribute_targets,
    masks,
    track_scope,
    verified_columns,
)
from scripts.r38_supervision.store import address, check, encode, sha

from . import tables_header, tables_physical
from .claims import Claim


def _suffix(name, slots, source, p, m, d, cells):
    if slots[-1]["values"]["used"] is not None:
        return []
    vote = allocation_absence._closed(name, slots, source, p, m, d, cells)
    if vote["reason"] != "two_complete_header_inventories":
        return []
    start = vote["start"]
    check(
        1 < start < masks.TRACK_COUNT
        and start == len(vote["evidence"]["groups"])
        and all(not any(s["mask"].values()) for s in slots[start:]),
        "Ambiguous terminal inventory",
    )
    return [
        Claim(
            ("table", name, str(j), "used"), False, "complete_header_inventories", vote["evidence"]
        )
        for j in range(start, masks.TRACK_COUNT)
    ]


def _anchors(page, name, source, proof, d, cells, frame):
    p, m = page.proposal, page.measurement
    hs, bs = attribute_tables._anchors(p, name)
    direct = d["tables"][name]
    if (
        len(hs) != 1
        or len(bs) != int(name == "cargo")
        or direct["present"] is not True
        or direct["headings"] is not True
        or not attribute_tables._matches(hs[0], direct)
        or attribute_tables._conflicts(p, name, hs, bs, d["tables"], cells, source)
    ):
        return None
    ids = {r["id"] for r in hs + bs}
    actors, links, owners = track_scope._links(p, m, d)
    if (
        ids != {source["header_id"], source["body_id"]}
        or actors[name] != ids
        or not ids <= frame.eligible
        or not ids <= frame.centers.keys()
        or any(links[rid] - {rid} for rid in ids)
        or any(owners[i] not in ids for i in direct["line_ids"])
        or any(ids & peers for t, peers in actors.items() if t != name)
        or (
            proof
            and (
                name in proof["erased_tracks"]
                or ids.intersection(proof["erased"])
                or proof["tables"]["tracks"][name]["blocked"]
            )
        )
    ):
        return None
    for data in (page.local["targets"], page.ml["targets"]):
        for r in hs + bs:
            token = data["regions"][data["region_order"].index(r["id"])]["values"]
            if (
                token["semantic_role"] != r["semantic_role"]
                or token["region_kind"] != r["region_kind"]
            ):
                return None
    return verified_columns._bounds(m, page.native, hs[0])


def _ordinary(sight, name, source, proof, d, frame, pairs, freight):
    page = sight.page
    p, m = page.proposal, page.measurement
    cells = {r["id"]: r for r in d["regions"]}
    bounds = _anchors(page, name, source, proof, d, cells, frame)
    if bounds is None:
        return []
    slots = page.local["targets"]["tables"][name]
    active = page.ml["targets"]["tables"][name]
    count = sum(s["used"] is True for s in source["slots"])
    check(
        slots[:count] == masks.table(source)[:count]
        and count == sum(s["values"]["used"] is True for s in active)
        and all(
            active[j]["values"][field] == value
            for j, slot in enumerate(slots[:count])
            for field, value in slot["values"].items()
            if value is not None
        ),
        "Changed positive column prefix",
    )
    flags = page.ml["divider_present"][name]
    result = []
    if name == "freight":
        observations, competing = freight
        result = [c for c in observations if c.value is not None]
        if competing:
            return result
    elif p["role"] == "R":
        result = tables_physical.ticks(sight, pairs, flags, active, bounds)
    if active[-1]["values"]["used"] is None:
        result.extend(_suffix(name, slots, source, p, m, d, cells))
    return result


def _eligible(page, proof):
    p, m, o = page.proposal, page.measurement, page.observation
    if (
        m["targeted"]
        or (proof or page.manifest)["alternate_sha256"]
        or (o["alternate"] and o["alternate"]["changes"])
        or "restricted" in page.allocation_trace
        or not page.cell
        or page.cell["errors"]
        or not page.attribute
        or page.attribute["errors"]
    ):
        return False
    refs = m["semantic"]["refs"]
    check(
        address(page.cell["binding"]) == address(refs) == page.key
        and page.cell["call_id"] == refs["call_id"] == page.manifest["review_call_id"]
        and page.cell["binding"]["proposal_sha256"] == p["proposal_sha256"]
        and sha(encode(page.cell)) == refs["review_sha256"],
        "Detached table review",
    )
    return True


def claims(page):
    """Emit only deltas relative to this page's authenticated parent fields."""
    if page.ml is None or page.manifest["role"] not in ("F", "R"):
        return []
    check(
        page.key == address(page.manifest) == address(page.ml)
        and page.manifest["use"] == "bill"
        and not page.manifest["annotation_holds"]
        and page.manifest["annotation_lane"] in ("development", "known_form")
        and page.manifest["split"] in ("train", "expansion")
        and page.ml["field_supervision_approved"] is True
        and page.ml["training_approved"] is page.manifest["transfer_approved"] is False,
        "Unauthorized V2 table source",
    )
    issued = page.ml["targets"]["tables"]
    names = [name for name in ("cargo", "freight") if issued[name][0]["values"]["used"] is True]
    if not names and (page.local_index["scope"] != "local" or page.manifest["role"] != "F"):
        return []
    proof = page.local_trace["proof"] if page.local_trace else None
    typed = bool(proof and proof.get("cargo_components"))
    if not names and not typed:
        return []
    p, m, o = page.proposal, page.measurement, page.observation
    allocation_captions._issued(
        p, m, o, page.manifest, page.local["targets"], proof, page.native, page.attribute
    )
    check(
        p["role"] == page.native["role"] == page.manifest["role"]
        and p["stratum"] not in ("sparse_review", "exposed")
        and o["local"]["columns"]["proposal_sha256"] == p["proposal_sha256"],
        "Detached V2 column source",
    )
    sight = tables_physical.Sight(page)
    sources = o["local"]["columns"]["tables"]
    pairs = {name: list(tables_physical.gaps(p, m, name, sources[name])) for name in names}
    # The adverse test is independent of permission to *add* any fields.
    changes = tables_physical.challenge(sight, "cargo", pairs["cargo"]) if "cargo" in pairs else []
    cargo_dispute = bool(changes)
    freight = None
    if "freight" in pairs:
        headers, _ = attribute_tables._anchors(p, "freight")
        check(len(headers) == 1, "Ambiguous parent freight header")
        freight = tables_physical.freight(
            sight,
            pairs["freight"],
            page.ml["divider_present"]["freight"],
            verified_columns._bounds(m, page.native, headers[0]),
        )
        changes.extend(c for c in freight[0] if c.value is None)
    if not _eligible(page, proof):
        return changes
    d, blocks, warnings = attribute_targets.decide(p, o, page.attribute)
    if typed:
        check(not names, "Typed cargo exception overlaps a published track")
        source = sources["cargo"]
        if source["status"] == "supported_groups" and not source["reasons"]:
            return tables_header.prefix(sight, proof, source, d)
        return []
    if (
        blocks
        or warnings
        or not attribute_tables._intact(d)
        or (
            proof
            and (
                "maritime" in proof
                or proof["cells"].keys() & {"localized_objections", "page_objections"}
            )
        )
    ):
        return changes
    frame = allocation_support.prepare(
        p, m, o, page.manifest, page.local["targets"], proof, page.native
    )
    for name in names:
        source = sources[name]
        if source["status"] != "supported_groups" or source["reasons"]:
            continue
        if name == "cargo" and cargo_dispute:
            continue
        changes.extend(_ordinary(sight, name, source, proof, d, frame, pairs[name], freight))
    return changes
