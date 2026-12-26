"""Supplement two region heads from a blind attribute reading and native print.

The attribute reader sees the original rectangles and no other proposal fields.
Its citations are representative, not a second partition. In particular a
mixed citation can include a complete value. Test the first partition against
the new citations and the independent span, variation and geometry evidence.
No new fine owner, count, text, absence, permission or page decision follows.

Caller supplies a hash-verified observation and the decisions from a replayed
attribute review. A categorical proposal requires the two explicit readings
to agree. A conflict names a head to withhold even if previously supported.
An unsupported proposal (None) by itself does not invalidate existing evidence.
"""

from __future__ import annotations

import sys
from collections import defaultdict

from scripts.r38_supervision import extents
from scripts.r38_supervision.store import address, check, encode

from . import (
    attributes,
    distinct_groups,
    rejected_attributes,
    screen,
    typography,
    verified_chrome,
    verified_columns,
    verified_style,
)

_KIND = "static_chrome_kind"
_PLACE = "caption_placement"


def modules():
    return [
        sys.modules[__name__],
        attributes,
        *distinct_groups.modules(),
        extents,
        rejected_attributes,
        screen,
        typography,
        verified_chrome,
        verified_columns,
        verified_style,
    ]


def _conflicts(r, answer):
    basis = answer["basis"]
    if basis in attributes._PROBLEMS:
        return {_KIND, _PLACE}
    bad = {k for k in (_KIND, _PLACE) if attributes._comparison(r[k], answer[k]) == "disagree"}
    # A null alone is an abstention. "Dynamic only" is a positive denial of
    # stationary print, and a visible label contradicts an earlier zero.
    if basis == "dynamic" and r[_KIND] not in (None, "none"):
        bad.add(_KIND)
    if basis in ("fixed", "mixed", "issuer", "graphic") and r[_KIND] == "none":
        bad.add(_KIND)
    return bad


def _parts(m, atoms, partition, uncertain):
    """Validate all fragments. A missing fine class alone cannot veto a
    coarse, separately observed cell property. It remains unresolved in A4.
    """
    parts = defaultdict(list)
    for atom in atoms:
        j = atom["native_idx"]
        span = m["semantic"]["spans"][atom["semantic_index"]]
        first = span["first"]
        if (
            j in uncertain
            or first["mask"] != "proposed"
            or set(span["reasons"]) - verified_chrome._ANCILLARY
        ):
            return None
        # A mixed line has exact native offsets. Do not divide a box in
        # proportion to character counts, or treat its cited entry as fixed.
        selected = [
            "entry" if kind == "entered" else kind
            for (a, b), kind in partition[j][1]
            if a <= atom["start"] < atom["end"] <= b
        ]
        check(
            selected == [first["kind"]] and atom["proof_indices"] == span["proof_indices"],
            "Detached attribute line partition",
        )
        kind = first["kind"]
        if kind == "fixed" and atom["proof_indices"]:
            return None
        if atom["layout_supported"] and not atom["reasons"]:
            kind = atom["kind"]
            if not (
                kind in verified_chrome._STATIONERY
                if first["kind"] == "fixed"
                else kind in {"entry", "counter", "status", "notice"}
            ):
                return None
            second = span["second"]
            if second and (second["kind"] != kind or second["region_id"] != atom["region_id"]):
                return None
        elif not (
            atom["reasons"] == ["no_fine_class"]
            and atom["kind"] == "unresolved"
            and atom["layout_supported"] is False
            and span["second"] is None
            and atom["focus_index"] is None
        ):
            return None
        parts[j].append(dict(start=atom["start"], end=atom["end"], kind=kind))
    return parts


def _kind(m, p, r, answer, tables, boxes, parts, fixed):
    basis = answer["basis"]
    cited = set(answer["line_ids"])
    kinds = {piece["kind"] for row in parts.values() for piece in row}
    if not cited <= parts.keys() or not cited.intersection(fixed):
        return None
    if basis == "mixed":
        entered = set(r["mixed_line_ids"] + r["clerk_line_ids"])
        if not (cited & entered and set(fixed) <= cited):
            return None
    elif basis not in ("fixed", "issuer") or not kinds <= verified_chrome._STATIONERY:
        return None
    if r[_KIND] == "brand_chrome":
        if (
            basis == "issuer"
            and r["region_kind"] == "brand_header"
            and r["semantic_role"] in {"brand_logo", "carrier_header_info"}
        ):
            return "paired_issuer_header"
        return None
    if basis == "issuer":
        return None
    if r[_KIND] in ("cargo_col_hdrs", "freight_col_hdrs"):
        track = next(
            (name for name, role in attributes._ANCHOR.items() if role == r["semantic_role"]), None
        )
        if track is None:
            return None
        t = tables[track]
        if not (
            t["headings"] is True
            and t["region_id"] == r["id"]
            and t["groups"] == r["table_column_headers"]
        ):
            return None
    return verified_chrome._kind(m, p, r, kinds, boxes, fixed)


def _location(r, bounds, boxes, fixed, parts, page, typed, kind):
    location = verified_chrome._placement(r, bounds, boxes, fixed, parts, page, typed, kind)
    if location or kind != "field_stationery" or r[_PLACE] != "top_left" or len(fixed) != 1:
        return location
    # A long heading can cross the vertical centreline. With *two direct*
    # top-left readings allow a left-biased footprint, only when its centre
    # and the region centre differ by more than their combined pixel rounding.
    # Adjacent detection envelopes may touch or overlap, but neither midpoint
    # may enter the other row. This supports an ordinal location, not margins.
    j = fixed[0]
    if j in r["mixed_line_ids"] or r["orientation"] != "horizontal":
        return None
    x, y, u, v = bounds
    left, top, right, bottom = boxes[j]
    mid = (top + bottom) / 2
    if (
        mid < (y + v) / 2
        and (left + right) / 2 + 1 < (x + u) / 2
        and all(
            mid < boxes[i][1] and bottom < (boxes[i][1] + boxes[i][3]) / 2 for i in parts if i != j
        )
    ):
        return "paired_upper_left_centers"
    return None


def _cell(r, a, sem, caption, focus, card, group):
    rid = r["id"]
    fields = verified_chrome._FIELDS
    check(
        rid == a["id"] == sem["region_id"] == caption["region_id"]
        and all(r[k] == sem["first"][k] for k in fields),
        "Moved attribute region",
    )
    second = sem["second"]
    return (
        r["orientation"] is not None
        and caption["orientation"] == r["orientation"]
        and not caption.get("incoming_disputes")
        and (group is not None or not set(sem["reasons"]) - verified_chrome._ANCILLARY)
        and rid not in card["unknown_slots"]
        and (
            not second
            or (
                (group is not None or second["instance"] == "primary")
                and all(r[k] == second[k] for k in fields)
            )
        )
        and (
            not focus
            or (
                focus["semantic_role"]["status"] in {"not_requested", "compatible"}
                and (not focus["focus"] or focus["focus"]["relation"] == "alone")
            )
        )
    )


def analyze(p, m, row, decision, page):
    """Return one entry per original region, keyed in proposal order. See module contract."""
    verified_style._bind(m, p, page)
    wire = {k: v for k, v in decision.items() if k != "has_freight_table"}
    validated = attributes.validate(page, p, encode(wire).decode())["decisions"]
    check(
        validated is not None and encode(validated) == encode(decision),
        "Invalid attribute decision",
    )
    gate = row["screen"]
    owners = row["local"]["owners"]
    check(
        address(row) == address(m) == address(gate)
        and row["proposal_sha256"] == gate["proposal_sha256"] == p["proposal_sha256"]
        and row["annotation_lane"] == m["annotation_lane"] == gate["annotation_lane"]
        and gate["boxes"] == screen.geometry(p, m["allocation"])[0]
        and gate["training_approved"]
        is row["training_approved"]
        is row["reuse_approved"]
        is owners["training_approved"]
        is owners["reuse_approved"]
        is False,
        "Detached or restricted attribute observation",
    )
    indices = verified_columns._atoms(m, owners, page)
    partition = typography._ownership(page["ocr_lines"], p["regions"])
    typed = {t["native_idx"]: t for t in m["typography"]["lines"]}
    _, raw_boxes, centers = extents._geometry(page)
    check(
        len(typed) == len(m["typography"]["lines"])
        and typed.keys() == indices.keys() == partition.keys()
        and all(
            typed[j]["polygon_box_px"] == raw_boxes[j].tolist() and typed[j]["id"] == r["id"]
            for j, (r, _) in partition.items()
        ),
        "Detached attribute geometry",
    )
    by_cell = defaultdict(list)
    for atom in owners["spans"]:
        check(atom["region_id"] == typed[atom["native_idx"]]["id"], "Moved attribute owner")
        by_cell[atom["region_id"]].append(atom)
    uncertain = {x["native_idx"] for x in m["variation"]["flags"]}
    uncertain.update(x["native_idx"] for x in m["variation"]["evidence"] if x["counters"])
    focus = {x["region_id"]: x for x in m["targeted"]["regions"]} if m["targeted"] else {}
    members = {}
    if any(q["second"] and q["second"]["instance"] == "distinct" for q in m["semantic"]["regions"]):
        groups = distinct_groups.evidence(m, p, gate, owners, row["alternate"])
        members = distinct_groups.bound(groups, m, p)
    result = {}
    centered = rejected_attributes.centered(row)
    cells = zip(
        p["regions"],
        validated["regions"],
        m["semantic"]["regions"],
        owners["captions"],
        strict=True,
    )
    for i, (r, a, sem, caption) in enumerate(cells):
        rid = r["id"]
        conflicts = _conflicts(r, a)
        proof = dict(
            region_index=i,
            cited_ids=a["line_ids"].copy(),
            label_ids=[],
            kind_basis=None,
            placement_basis=None,
        )
        out = result[rid] = dict(
            static_chrome_kind=None,
            caption_placement=None,
            conflicts=sorted(conflicts),
            proof=proof,
        )
        group = members.get(rid)
        if not _cell(r, a, sem, caption, focus.get(rid), gate["cardinality"], group):
            continue
        if _KIND in conflicts or r[_KIND] in (None, "none") or a[_KIND] != r[_KIND]:
            continue
        parts = _parts(m, by_cell[rid], partition, uncertain)
        if not parts:
            continue
        bounds = verified_columns._bounds(m, page, r)
        x, y, u, v = bounds
        if not (
            0 <= x < u <= page["deskew_wh"][0]
            and 0 <= y < v <= page["deskew_wh"][1]
            and all(x <= centers[j, 0] <= u and y <= centers[j, 1] <= v for j in parts)
        ):
            continue
        fixed = sorted(r["static_line_ids"] + r["mixed_line_ids"])
        boxes = {j: typed[j]["polygon_box_px"] for j in parts}
        basis = _kind(m, p, r, a, validated["tables"], boxes, parts, fixed)
        if not basis:
            continue
        proof.update(label_ids=sorted(set(fixed).intersection(a["line_ids"])), kind_basis=basis)
        if group is not None:
            proof["distinct_group"] = group.proof()
        out[_KIND] = r[_KIND]
        if r[_PLACE] == a[_PLACE] and a[_PLACE] not in (None, "none"):
            location = _location(r, bounds, boxes, fixed, parts, page, typed, basis)
            if location and rid in centered:
                # The two current readers agree. A corroborated earlier reading
                # removes only the marginal extension to a left-biased center.
                check(location == "paired_upper_left_centers", "Detached marginal placement")
                proof["placement_abstention"] = "prior_center_objection"
            elif location:
                proof["placement_basis"] = location
                out[_PLACE] = r[_PLACE]
    return result
