"""Prioritize blind questions on audited local cells.

Count missing print fields that could pass the current direct-attribute
witnesses with perfect local agreement. This is a per-field upper bound
conditional on the existing isolation, proposal and geometry. Independent
cells may not admit a joint answer. The bound excludes page and table
controls, contradictions, withdrawals and vetoes. A zero is still a valid
question. No response or training target is inferred or persisted here.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from fractions import Fraction

from scripts.r38_supervision.store import address, check, encode, sha

from . import attribute_chrome as ch
from . import attributes, local_targets, priorities, recheck


def _pending(p, o, data, proof):
    # The caller already checked the target digest and every token against
    # the certified archive. Use the actual slot order, never proposal order.
    order = data["region_order"]
    excluded = set(proof["erased"])
    wall = proof.get("wall")
    joint = wall and wall["resolved"]
    alt = wall["alternate"] if joint else o["alternate"]
    moved = alt if alt and alt["changes"] else None
    check(
        proof["alternate_sha256"] == (moved["observation_sha256"] if moved else None)
        and (not joint or (moved and moved["mechanism"] == "joint_drawn_wall")),
        "Detached local alternate",
    )
    if moved:
        touched = {x["region_id"] for x in moved["changes"]}
        check(
            moved["proposal_sha256"] == p["proposal_sha256"]
            and moved["observation_sha256"]
            == sha(encode({k: v for k, v in moved.items() if k != "observation_sha256"}))
            and moved["invalidations"]["regions"]
            == {rid: list(local_targets.PRINT) for rid in touched},
            "Changed alternate print exclusions",
        )
        excluded.update(touched)
    masks = {rid: data["regions"][i]["mask"] for i, rid in enumerate(order)}
    check(
        len(masks) == len(order) == len(p["regions"])
        and masks.keys() == {r["id"] for r in p["regions"]}
        and excluded <= masks.keys()
        and all(not masks[rid][field] for rid in excluded for field in local_targets.PRINT),
        "Detached or live excluded print slot",
    )
    return {
        r["id"]: want
        for r in p["regions"]
        if r["id"] not in excluded
        and r[ch._KIND] not in (None, "none")
        and (
            want := {
                f
                for f in local_targets.PRINT
                if not masks[r["id"]][f] and r[f] not in (None, "none")
            }
        )
    }


def _possible_kind(m, p, r, lines, boxes, parts, fixed, page):
    # _kind's citation conditions are monotone on valid local IDs. Testing
    # the maximal admissible set covers every smaller subset, including a
    # mixed line that supports both the caption and a value. Assume agreement
    # on this cell's table groups independently of other cells on the page.
    rect = [x * d for x, d in zip(r["box_norm_canonical"], page["deskew_wh"] * 2, strict=True)]
    cites = [j for j in parts if attributes._cited([j], lines, rect)]
    tables = {
        name: dict(headings=True, region_id=r["id"], groups=r["table_column_headers"])
        for name in attributes._ANCHOR
    }
    for basis in ("mixed", "fixed", "issuer"):
        kind = ch._kind(m, p, r, dict(line_ids=cites, basis=basis), tables, boxes, parts, fixed)
        if kind:
            # Successful bases for a given region all return the same kind.
            return kind
    return None


def possibilities(p, m, o, data, proof, page):
    """Use only the authenticated, pre-answer state from conditional_questions."""
    gate = o["screen"]
    owners = o["local"]["owners"]
    check(
        address(o) == address(m) == address(gate)
        and o["proposal_sha256"] == gate["proposal_sha256"] == p["proposal_sha256"]
        and o["annotation_lane"] == m["annotation_lane"] == gate["annotation_lane"]
        and gate["boxes"] == ch.screen.geometry(p, m["allocation"])[0]
        and gate["training_approved"]
        is o["training_approved"]
        is o["reuse_approved"]
        is owners["training_approved"]
        is owners["reuse_approved"]
        is False,
        "Detached attribute source",
    )
    pending = _pending(p, o, data, proof)
    if not pending:
        return frozenset()
    ch.verified_style._bind(m, p, page)
    lines = {x["native_idx"]: x for x in page["ocr_lines"]}
    indices = ch.verified_columns._atoms(m, owners, page)
    partition = ch.typography._ownership(page["ocr_lines"], p["regions"])
    typed = {t["native_idx"]: t for t in m["typography"]["lines"]}
    _, raw, centers = ch.extents._geometry(page)
    check(
        len(typed) == len(m["typography"]["lines"])
        and typed.keys() == indices.keys() == partition.keys()
        and all(
            typed[j]["polygon_box_px"] == raw[j].tolist() and typed[j]["id"] == r["id"]
            for j, (r, _) in partition.items()
        ),
        "Detached print geometry",
    )
    atoms = defaultdict(list)
    for atom in owners["spans"]:
        check(atom["region_id"] == typed[atom["native_idx"]]["id"], "Moved print owner")
        atoms[atom["region_id"]].append(atom)
    variable = {x["native_idx"] for x in m["variation"]["flags"]}
    variable.update(x["native_idx"] for x in m["variation"]["evidence"] if x["counters"])
    focus = {x["region_id"]: x for x in m["targeted"]["regions"]} if m["targeted"] else {}
    members = {}
    if any(q["second"] and q["second"]["instance"] == "distinct" for q in m["semantic"]["regions"]):
        groups = ch.distinct_groups.evidence(m, p, gate, owners, o["alternate"])
        members = ch.distinct_groups.bound(groups, m, p)
    possible = set()
    for r, sem, caption in zip(
        p["regions"], m["semantic"]["regions"], owners["captions"], strict=True
    ):
        rid = r["id"]
        if rid not in pending or not ch._cell(
            r, r, sem, caption, focus.get(rid), gate["cardinality"], members.get(rid)
        ):
            continue
        parts = ch._parts(m, atoms[rid], partition, variable)
        if not parts:
            continue
        bounds = ch.verified_columns._bounds(m, page, r)
        x, y, u, v = bounds
        if not (
            0 <= x < u <= page["deskew_wh"][0]
            and 0 <= y < v <= page["deskew_wh"][1]
            and all(x <= centers[j, 0] <= u and y <= centers[j, 1] <= v for j in parts)
        ):
            continue
        fixed = sorted(r["static_line_ids"] + r["mixed_line_ids"])
        boxes = {j: typed[j]["polygon_box_px"] for j in parts}
        kind = _possible_kind(m, p, r, lines, boxes, parts, fixed, page)
        if not kind:
            continue
        if ch._KIND in pending[rid]:
            possible.add((rid, ch._KIND))
        if ch._PLACE in pending[rid] and ch._location(
            r, bounds, boxes, fixed, parts, page, typed, kind
        ):
            possible.add((rid, ch._PLACE))
    return frozenset(possible)


def rank(entries):
    """Alternate positive lanes, then preserve the stratified zero controls.

    Within a lane the next page from a family competes on possible gains
    divided by one plus the number already selected from that family. Since
    each family's raw scores descend, its discounted scores strictly descend
    too. A single presort suffices and exact fractions avoid rounding ties.
    """
    lanes = defaultdict(list)
    groups = {}
    counts = Counter()
    scores = {}
    fields = Counter()
    zeros = []
    for row, hits in sorted(
        entries, key=lambda e: (-len(e[1]), sha(encode(address(e[0]))), address(e[0]))
    ):
        lane = row["annotation_lane"]
        group = row["isolation_group_id"]
        key = address(row)
        check(
            key not in scores
            and lane in recheck.LANES
            and group
            and groups.setdefault(group, lane) == lane
            and all(f in local_targets.PRINT for _, f in hits),
            "Repeated or invalid local question",
        )
        scores[key] = len(hits)
        if not hits:
            zeros.append(row)
            continue
        fields.update(f for _, f in hits)
        prior = counts[group]
        # Stable sort retains the authenticated address tie break above.
        lanes[lane].append((-Fraction(len(hits), prior + 1), prior, row))
        counts[group] += 1
    pools = [deque(sorted(lanes[lane], key=lambda t: t[:2])) for lane in sorted(lanes)]
    ranked = []
    while any(pools):
        for pool in pools:
            if pool:
                ranked.append(pool.popleft()[2])
    ranked.extend(priorities.rank(zeros))
    check(
        len(ranked) == len(scores) and {address(r) for r in ranked} == scores.keys(),
        "Lost local question",
    )
    return ranked, dict(
        positive_pages=sum(counts.values()),
        zero_pages=len(zeros),
        positive_groups=len(counts),
        all_groups=len(groups),
        upper_bound=sum(scores.values()),
        by_field={k: fields[k] for k in local_targets.PRINT},
        upper_bound_by_local_rank=[scores[address(r)] for r in ranked],
    )
