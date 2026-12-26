"""Confirm one occupied cargo heading and its writing body, on an eligible cover.

An unmarked crop enumerates both native partitions independently. A second
read challenges the marked rectangles and their OCR assignments. The two
reads use the same model. Their agreement cannot resolve an equipment
schedule, conflicting placement, or an unsupported wall by itself. Keep
print, content, track grouping, border presence and page controls separate.
"""

import json
from functools import lru_cache
from weakref import ref

import numpy as np

from scripts.r38_refine import (
    allocation_support,
    attribute_tables,
    defect_scope,
    independent_boxes,
    local_isolation,
    masks,
    ml_boxes,
    track_scope,
    verified_rules,
)
from scripts.r38_supervision.store import address, check, encode, read_checked, sha

from . import cargo, review_evidence
from .claims import Claim

DIGEST = "94aa3c5c7fcf0974a3669fcd8d54da66a9b57ea8b54a1a59d277fd8d2a4cd312"
RULE = "cargo_pair_review"
_FIELDS = (*cargo._FIELDS, *masks.XY)
_PINS = ("proposal_sha256", "raster_sha256", "native_record_sha256")


@lru_cache(maxsize=1)
def _load():
    pages, seen, calls = {}, set(), set()
    for line in read_checked(review_evidence.DIRECTORY / "cargo.jsonl", DIGEST).splitlines():
        r = json.loads(line)
        key = address(r)
        check(
            key not in pages
            and r["case"] not in seen
            and r["header"] != r["body"]
            and r["before"].keys() == {r["header"], r["body"]}
            and type(r["control"]) is bool
            and r["visual_check"] in ("unchecked", "ambiguous_panel", "uncertain_extent", "clear"),
            "Duplicate or malformed cargo pair",
        )
        pages[key] = r
        seen.add(r["case"])
        for read in (r["A"], r["B"]):
            check(
                read["serial"] not in calls
                and all(len(bytes.fromhex(read[k])) == 32 for k in ("request_sha256", "digest")),
                "Detached cargo read",
            )
            calls.add(read["serial"])
        check(r["A"]["request_sha256"] != r["B"]["request_sha256"], "Repeated cargo read")
    return pages


def _agreement(r):
    a, b = r["A"]["answer"], r["B"]["answer"]
    if (
        r["control"]
        or r["visual_check"] not in ("clear", "uncertain_extent")
        or not a
        or not b
        or a["layout"] != "single_pair"
        or not a["split"] == b["separator"] in ("space", "rule")
        or b["orange"] != "goods_writing_area"
        or b["blue"] != "goods_heading"
        or b["membership"] != "both_exact"
        or b["allocation"] != "both_complete"
        or not a["heading"]
        or not a["body"]
        or any(type(i) is not int or i < 0 for i in a["heading"] + a["body"])
    ):
        return None
    return a


def _unopposed(page, pair):
    p, m, o = page.proposal, page.measurement, page.observation
    proof = page.local_trace["proof"]
    cells = proof["cells"]
    track = proof["tables"]["tracks"]["cargo"]
    if (
        p["page_role"] != "cover_bl"
        or p["transport"] != "ocean"
        or p["reader_errors"]
        or p["stratum"] in {"exposed", "sparse_review"}
        or not defect_scope._UNSAFE.isdisjoint(page.manifest["warnings"])
        or o["scope"]["blocks"]
        or o["scope"]["page_role"] != "cover_bl"
        or m["semantic"]["page_role"]["status"] != "matched_proposal"
        or m["targeted"]
        or m["comparison_derivation"]
        or proof["alternate_sha256"]
        or (o["alternate"] and o["alternate"]["changes"])
        or cells["blockers"]
        or any(
            pair.intersection(cells[k])
            for k in ("unknown_slots", "disputed_roles", "disputed_kinds")
        )
        or any(set(cells["reasons"].get(i, ())) - {"compound", "dependent_role"} for i in pair)
        or track["header_geometry"] != "single_header"
        or track["repetitions"]
        or set(track["region_ids"]) != pair
        or track["source_warnings"]
        or set(track["diagnostics"]) - {"reader_unresolved_grouping"}
        or set(track["source_reasons"]) - {"cargo_structure_unresolved"}
        or set(track["observation_reasons"])
        - {"unresolved_source_table", "ungrouped_header_row_ink"}
        or set(track["attribute_conflicts"]) - {"defective_anchor", "different_groups"}
        or pair.intersection(o["screen"]["cardinality"]["unresolved_instances"])
        or any(
            not v or v["status"] != "answered" or v["errors"] or not v["decisions"]
            for v in (page.cell, page.attribute)
        )
        or page.cell["decisions"]["page_role"] != "cover_bl"
        or page.attribute["decisions"]["missing"] != []
        or not cargo._history(o, page.cell, page.attribute, pair)
    ):
        return False
    check(
        all(
            address(v["binding"]) == page.key
            and v["binding"]["proposal_sha256"] == p["proposal_sha256"]
            for v in (page.cell, page.attribute)
        )
        and m["semantic"]["refs"]["review_sha256"] == sha(encode(page.cell))
        and m["semantic"]["refs"]["call_id"] == page.cell["call_id"],
        "Changed original cargo decisions",
    )
    return True


def _anchors(page, base, pair, a):
    """Only placement is required for every line. Fixed heading and entered
    body anchors need independent, affirmative evidence for their function.
    """
    p, m = page.proposal, page.measurement
    d = page.attribute["decisions"]
    h, b = pair
    ids = set(pair)
    actors, links, _ = track_scope._links(p, m, d)
    loc, disputes = allocation_support._placements(m, base)
    if actors["cargo"] != ids or ids.intersection(disputes):
        return None
    semantic = {q["region_id"]: q for q in m["semantic"]["regions"]}
    direct = {q["id"]: q for q in d["regions"]}
    for key, role, native in zip(pair, cargo._ROLES, (a["heading"], a["body"]), strict=True):
        r, s = base.regions[base.index[key]], semantic[key]
        if (
            loc.get(key) != sorted(native)
            or links[key] - {key}
            or s["first_same_role"]
            or s["second_same_role"]
            or s["canonical_slot"] is None
            or not s["second"]
            or s["second"]["instance"] != "primary"
            or s["second"]["peer"]
            or any(
                s["fields"][f] != "matched_proposal" or r[f] != role or s["second"][f] != role
                for f in cargo._FIELDS
            )
            or not set(direct[key]["line_ids"]) <= set(native)
        ):
            return None
    head, body = set(a["heading"]), set(a["body"])
    both = head | body
    t = d["tables"]["cargo"]
    groups = {i for group in t["groups"] or () for i in group}
    if (
        head & body
        or not both.isdisjoint(p["diagnostics"]["conflicting_native_ids"])
        or any(i in both for k, v in direct.items() if k not in ids for i in v["line_ids"])
        or direct[h]["basis"] not in ("fixed", "compound")
        or direct[h]["static_chrome_kind"] not in (None, "cargo_col_hdrs")
        or direct[b]["basis"] not in ("entry_only", "dynamic", "mixed", "compound")
        or t["headings"] is not True
        or t["present"] is not True
        or t["region_id"] != h
        or not groups
        or not groups <= head
        or not set(t["line_ids"]) <= both
        or any(
            ids & actors[name]
            or (claim["present"] is not False and both.intersection(claim["line_ids"]))
            for name, claim in d["tables"].items()
            if name != "cargo"
        )
    ):
        return None
    # A compound objection about the cargo panel calls for matching prior
    # column citations in addition to the fresh assignment and extent checks.
    header = base.regions[base.index[h]]
    if any(direct[k]["basis"] == "compound" for k in pair) and not attribute_tables._matches(
        header, t
    ):
        return None
    entries = set()
    for atom in m["semantic"]["spans"]:
        i = atom["native_idx"]
        if i not in both:
            continue
        category = "fixed" if i in head else "entry"
        agreed = (
            atom["ownership_status"] == "matched_proposal"
            and atom["first"]["kind"] == atom["second"]["kind"] == category
        )
        if i in head and not agreed:
            return None
        if i in body and agreed:
            entries.add(i)
    titles = groups.intersection(set(t["line_ids"]) | set(direct[h]["line_ids"]))
    cited = entries.intersection(set(t["line_ids"]) | set(direct[b]["line_ids"]))
    if not titles or not cited:
        return None
    return dict(heading_id=min(titles), entry_id=min(cited))


def _inner_rule(edge, band, j):
    """Two distinct horizontal rules can close one area and open another.
    Only the inward rule may support an allocation, and only if its own
    independently measured peak is bound to the same unique PDF object.
    """
    paths = band["paths"]
    if (
        j not in (1, 3)
        or edge["status"] != "observed"
        or band["status"] != "multiple_bands"
        or band["pdf_status"] != "multiple_declarations"
        or edge["measured_px"] != edge["canonical_px"]
        or len(paths) != 2
        or len(edge.get("vector_matches", ())) != 1
        or not verified_rules._eligible(band, edge["span_px"])
        or any(not p["width_px"] or len(p["witnesses"]) != 1 for p in paths)
        or len({tuple(p["witnesses"][0]["object_id"]) for p in paths}) != 2
    ):
        return False
    inside, outside = sorted(paths, key=lambda p: p["center_px"], reverse=j == 1)
    return (
        abs(inside["center_px"] - edge["canonical_px"]) <= verified_rules._PIXEL
        and verified_rules._match_path(edge, inside, {})
        and abs(inside["center_px"] - outside["center_px"])
        > (inside["width_px"] + outside["width_px"]) / 2
    )


def _sides(base, indices, m, o):
    """No moved edge, borrowed wall, ambiguous peak or competing declaration."""
    extra = {}
    for j in indices:
        r = base.regions[j]
        for k, side in enumerate(masks.SIDES):
            edge = r["edge_details"][side]
            obs = o["local"]["rules"]["regions"][j]["edges"][side]
            band = m["rules"]["regions"][j]["edges"][side]
            if "shared_wall" in obs["proof"] or "vector_conflict" in edge:
                return None
            clear = band["status"] == "weak_or_open" and not band["paths"]
            if edge["status"] == "no_supported_rule" and clear:
                continue
            if edge["status"] != "observed":
                return None
            x, y = base.rects[j, k], edge["measured_px"]
            paired = obs["status"] in ("pdf_and_raster", "paired_raster") and obs["center_px"] == x
            if x == y and (clear or paired):
                continue
            if j == indices[1] and k == 3 and _inner_rule(edge, band, k):
                extra["closing_rule_px"] = float(x)
                continue
            # Only the two witnessed members can participate in alignment.
            n = base.extent[k]
            if (
                not paired
                or abs(x - y) > min(verified_rules._PIXEL, verified_rules._SHARED * n)
                or not all(verified_rules._positive(band, {}, n, z, edge)["mask"] for z in (x, y))
            ):
                return None
    return extra


def _separator(base, indices, m, o, split):
    first, second = indices
    h, b = base.rects[indices]
    if h[3] != b[1] or max(h[0], b[0]) >= min(h[2], b[2]):
        return False
    for j, side in ((first, "bottom"), (second, "top")):
        edge = base.regions[j]["edge_details"][side]
        obs = o["local"]["rules"]["regions"][j]["edges"][side]
        band = m["rules"]["regions"][j]["edges"][side]
        if "shared_wall" in obs["proof"] or "vector_conflict" in edge:
            return False
        if split == "rule":
            if (
                edge["status"] != "observed"
                or obs["center_px"] != h[3]
                or obs["status"] not in ("pdf_and_raster", "paired_raster")
            ):
                return False
        elif (
            edge["status"] != "no_supported_rule"
            or band["status"] != "weak_or_open"
            or band["paths"]
        ):
            return False
    # A disputed external allocation need not erase both types. The actual
    # separator must still clear all OCR and all detector polygons.
    return all(
        boxes[base.own[first], 3].max() < h[3] < boxes[base.own[second], 1].min()
        for boxes in (base.boxes, base.poly)
    )


def _physical(base, m, o, pair, split):
    indices = [base.index[k] for k in pair]
    if (
        set(pair).intersection(m["allocation"]["allocation_px"])
        or not _separator(base, indices, m, o, split)
        or any(local_isolation._alignment(base, base.index.keys() - set(pair)))
    ):
        return None
    final = local_isolation._post(base, m["allocation"], o["screen"])
    boxes = np.array([o["screen"]["boxes"][rid] for rid in base.index])
    if not cargo._separate(base, pair, np.stack((base.rects, final))) or any(
        base.regions[j]["box_norm_canonical"] != boxes[j].tolist()
        or any(
            "vector_conflict" in e or e["status"] in ("ownership_conflict", "centre_conflict")
            for e in base.regions[j]["edge_details"].values()
        )
        for j in indices
    ):
        return None
    sides = _sides(base, indices, m, o)
    refs = ml_boxes._compartments(m, base.extent)
    if sides is not None and all(
        independent_boxes._isolated(base, j, boxes, refs) for j in indices
    ):
        return dict(grant="allocation", **sides)
    return dict(grant="types")


def _proven(page, r):
    check(
        address(r) == page.key and all(page.manifest[k] == r[k] for k in _PINS),
        "Cargo evidence outside its authenticated scope",
    )
    a = _agreement(r)
    if a is None:
        return None
    check(
        cargo._scope(page) and "restricted" not in page.ml_trace["diagnostics"],
        "Restricted cargo source",
    )
    pair = (r["header"], r["body"])
    if not _unopposed(page, set(pair)):
        return None
    p, m, o = page.proposal, page.measurement, page.observation
    track_scope._bind(p, m, o)
    base = local_isolation._bind(p, m, o, page.native)
    check(list(base.index) == page.ml["targets"]["region_order"], "Changed cargo inventory")
    anchors = _anchors(page, base, pair, a)
    if not anchors:
        return None
    physical = _physical(base, m, o, pair, a["split"])
    if not physical:
        return None
    # A separate visual check can veto a merged panel, or the boundaries
    # alone. It never supplies agreement or repairs another reader's IDs.
    if r["visual_check"] == "uncertain_extent":
        physical = dict(grant="types")
    return dict(
        **review_evidence.receipt(r),
        header=pair[0],
        body=pair[1],
        separator=a["split"],
        **anchors,
        **physical,
    )


def _values(page, targets, r, proof):
    slots = dict(zip(targets["region_order"], targets["regions"], strict=True))
    pair = (r["header"], r["body"])
    boxes = page.observation["screen"]["boxes"]
    check(list(slots) == page.ml["targets"]["region_order"], "Changed cargo region order")
    if any(
        v["values"]["semantic_role"] in cargo._ROLES or v["values"]["region_kind"] in cargo._ROLES
        for key, v in slots.items()
        if key not in pair
    ):
        return None
    # These are negative checks only. An issued track or column can never
    # establish an actor, membership or a wall.
    cols = [c["values"] for c in targets["tables"]["cargo"]]
    if cols[0]["used"] is False or any(
        c["x_start"] is not None and not boxes[key][0] <= c["x_start"] < boxes[key][2]
        for c in cols
        for key in pair
    ):
        return None
    proposed = {}
    for key, role in zip(pair, cargo._ROLES, strict=True):
        values = {k: role for k in cargo._FIELDS}
        if proof["grant"] == "allocation":
            values.update(zip(masks.XY, boxes[key], strict=True))
        for field, value in values.items():
            previous = r["before"][key][field]
            if previous is not None and previous != value:
                return None
            proposed["region", key, field] = value
    return proposed


def claims(page, targets):
    """Add missing types, and only independently supported allocations."""
    r = _load().get(page.key)
    if r is None or r["control"]:
        return ()
    proof = _proven(page, r)
    if proof is None:
        return ()
    values = _values(page, targets, r, proof)
    if not values:
        return ()
    result = []
    for path, value in values.items():
        _, key, field = path
        slot = targets["regions"][targets["region_order"].index(key)]
        check(slot["values"][field] == r["before"][key][field], "Changed pre-review cargo target")
        limit = targets["bounds"].get(key, {}).get(field)
        if limit is not None:
            check(
                value <= limit if field in ("x1", "y1") else value >= limit,
                "Cargo position violates native bound",
            )
        if slot["values"][field] is None:
            result.append(Claim(path, value, RULE, proof))
    return tuple(result)


@lru_cache(maxsize=1)
def _recheck(handle):
    # A read-only source Page is unique to this pass. Share its physical
    # replay only across the consecutive events of that one page.
    # Do not keep the parent source and all of its indices alive.
    page = handle()
    return _proven(page, _load()[page.key])


def verify(page, targets, event):
    """Rebind each event and the entire pair to the paid evidence at readback."""
    r = _load()[page.key]
    proof = _recheck(ref(page))
    check(proof and proof == event["witness"], "Unsupported cargo review")
    values = _values(page, targets, r, proof)
    path = tuple(event["path"])
    check(
        values
        and path in values
        and event["provider"] == "cargo_review"
        and event["rule"] == RULE
        and event["before"] is r["before"][path[1]][path[2]] is None
        and event["after"] == values[path]
        and all(
            targets["regions"][targets["region_order"].index(key)]["values"][field] == value
            for (_, key, field), value in values.items()
        ),
        "Partial or changed cargo pair",
    )
