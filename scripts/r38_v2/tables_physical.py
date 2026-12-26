"""Geometric corroboration for the masked V2 column view.

The directional search picks one peak. Its agreement with a local dark-run
profile does not exclude a second rule elsewhere between the same headings.
Keep that wider countercheck separate from the original observations.
"""

from __future__ import annotations

from functools import cached_property

import cv2

from scripts.r38_refine import allocation_support, masks, ml_columns, rule_audit, track_scope
from scripts.r38_supervision.store import check

from .claims import Claim


class Sight:
    """One lazy upright image per page, including for a negative challenge."""

    def __init__(self, page):
        self.page = page

    @cached_property
    def gray(self):
        image = self.page.image
        allocation_support.bind_image(image, self.page.native, self.page.measurement)
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def profile(gray, gap, span):
    """Cover every pixel center in the true OCR gap with the original verifier."""
    a, b = gap
    h, w = gray.shape
    check(0 <= a < b <= w and 0 <= span[0] < span[1] <= h, "Invalid table gap or span")
    return rule_audit._profile(gray, 0, (a + b) / 2, span, radius=(b - a) / (2 * w))


def matches(gray, gap, band, span, bounds):
    a, b = gap
    x, y, u, v = bounds
    return (
        x <= a < band[0] < band[1] < b <= u
        and y <= span[0] < span[1] <= v
        and profile(gray, gap, span).get("band_px") == band
    )


def gaps(p, m, name, source):
    """Bind the complete physical prefix and all intervals, never a clipped table."""
    track_scope._positive(name, p, m, source)
    slots = [s for s in source["slots"] if s["used"] is True]
    raw = p["pixel_audit"]["table_evidence"][name]
    check(
        0 < len(slots) <= masks.TRACK_COUNT and len(raw) + 1 == len(slots), "Wrong table gap count"
    )
    for j, evidence in enumerate(raw, 1):
        a, b = slots[j - 1]["box_px"][2], slots[j]["box_px"][0]
        check(
            j == evidence["k"] == slots[j]["k"]
            and a < b
            and all(
                "search_px" not in evidence[side]
                or evidence[side]["search_px"] == [round(a - 2, 3), round(b + 2, 3)]
                for side in ("header", "body")
            ),
            "Detached physical column gap",
        )
        yield slots[j], evidence, (a, b)


def challenge(sight, name, pairs):
    """Withdraw a previously granted binary divider and its ambiguous start.

    This challenges only the issued directional + local raster grant. A
    separate declaration, isolated header or PDF-intervention witness has
    its own span and authority. No occupancy, body absence or table count
    is inferred by losing a coordinate.
    """
    ml = sight.page.ml
    flags = ml["divider_present"][name]
    active = ml["targets"]["tables"][name]
    prior = sight.page.ml_trace["observations"]
    if not prior:
        return []
    original = [e for e in prior["columns"].get("drawn", []) if e["source"] == "paired_raster"]
    drawn = {(e["k"], e["field"]): e for e in original}
    check(len(drawn) == len(original), "Duplicate inherited divider")
    changes = []
    for slot, raw, gap in pairs:
        j = slot["k"]
        if not any((j, k) in drawn for k in masks.DIVIDERS):
            continue
        witnesses = []
        for e in ml_columns._paired(slot, raw, gap, sight.page.proposal["deskew_wh"][0]):
            field, w = e["field"], e["evidence"]
            if (j, field) not in drawn:
                continue
            check(
                drawn.pop((j, field)) == e
                and flags[j][field] is True
                and active[j]["values"][field] is None
                and active[j]["values"]["used"] is True
                and active[j]["values"]["x_start"] == slot["x_start"],
                "Detached inherited divider",
            )
            wide = profile(sight.gray, gap, w["span_px"])
            if wide["status"] != "multiple_bands":
                continue
            witnesses.append(
                dict(
                    gap_px=list(gap),
                    segment=w["segment"],
                    span_px=w["span_px"],
                    selected_px=w["band_px"],
                    full_gap=wide,
                )
            )
        if witnesses:
            prefix = ("table", name, str(j))
            for key in ["x_start", *(w["segment"] for w in witnesses)]:
                changes.append(
                    Claim((*prefix, key), None, "competing_column_rules", dict(bands=witnesses))
                )
    check(not drawn, "Unbound inherited divider")
    return changes


def _interference(sight, slot, gap, competing):
    """Challenge a measured position only on two distinct physical objections.

    A strong full-page streak at exactly the selected start is poor evidence
    for a table-specific divider if its own gap contains a competing rule.
    Never substitute the other rule or interpret a streak as proof of absence.
    """
    x = slot["x_start"]
    h, w = sight.gray.shape
    full = rule_audit._profile(sight.gray, 0, x * w, [0, h])
    if full["status"] != "dark_band" or not full["band_px"][0] <= x * w <= full["band_px"][1]:
        return None
    j = slot["k"]
    active = sight.page.ml["targets"]["tables"]["freight"][j]["values"]
    check(active["used"] is True and active["x_start"] == x, "Detached competing freight start")
    return Claim(
        ("table", "freight", str(j), "x_start"),
        None,
        "competing_rule_and_full_page_streak",
        dict(gap_px=list(gap), competing=competing, full_page=full),
    )


def freight(sight, pairs, flags, bounds):
    """Only add a positive segment at a known start inside the combined cell."""
    changes = []
    competing = False
    width = sight.page.proposal["deskew_wh"][0]
    for slot, raw, gap in pairs:
        votes = []
        disputes = []
        for e in ml_columns._paired(slot, raw, gap, width):
            j, field, w = e["k"], e["field"], e["evidence"]
            if flags[j][field] is not None:
                continue
            span = w["span_px"]
            wide = profile(sight.gray, gap, span)
            if wide["status"] == "multiple_bands":
                competing = True
                disputes.append(dict(segment=w["segment"], full_gap=wide))
            # Requiring containment makes the authenticated span and its
            # intersection with the active freight box identical.
            x, y, u, v = bounds
            if (
                x <= gap[0] < gap[1] <= u
                and y <= span[0] < span[1] <= v
                and wide.get("band_px") == w["band_px"]
            ):
                votes.append(
                    Claim(
                        ("table", "freight", str(j), w["segment"]),
                        True,
                        "single_freight_rule",
                        dict(gap_px=list(gap), bounds_px=bounds, **w),
                    )
                )
        adverse = _interference(sight, slot, gap, disputes) if disputes else None
        if adverse:
            changes.append(adverse)
        else:
            changes.extend(votes)
    return changes, competing


def ticks(sight, pairs, flags, active, bounds):
    """A PDF header tick must disappear when only its own paths are removed."""
    page = sight.page
    p = page.proposal
    items = []
    for slot, raw, gap in pairs:
        j = slot["k"]
        if active[j]["values"]["x_start"] is None and flags[j]["hdr_left_divider"] is None:
            item = ml_columns._tick(slot, raw, gap, p)
            if item:
                items.append(item)
    if not items:
        return []
    gray = sight.gray
    starts = ml_columns._starts(
        p,
        page.native,
        page.image,
        gray,
        page.source.vec.get(page.key),
        page.source.db.selected[page.key],
        items,
    )
    gaps_by_k = {item["k"]: item["gap"] for item in items}
    changes = []
    for start in starts:
        j = start["k"]
        w = start["evidence"]
        gap = gaps_by_k[j]
        if not matches(gray, gap, w["band_px"], w["span_px"], bounds):
            continue
        witness = dict(gap_px=list(gap), bounds_px=bounds, **w)
        for key, value in (("x_start", start["x_start"]), ("header", True)):
            changes.append(
                Claim(("table", "cargo", str(j), key), value, "isolated_pdf_header_tick", witness)
            )
    return changes
