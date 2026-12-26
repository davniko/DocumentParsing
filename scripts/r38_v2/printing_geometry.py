"""Ordinal print layout relative to the original and the issued allocation.

The OCR envelope and transformed detector polygon both have to support a
relation. These are measurements of the same detections, not two readers.
No inference about margins, unfilled fields or printable strings is made.
"""

from __future__ import annotations

import math
from functools import cached_property

from scripts.r38_refine import verified_chrome
from scripts.r38_supervision import extents
from scripts.r38_supervision.store import check

from .claims import Claim

_ABOVE = {"top_center", "top_left"}
_PROSE = "full_cell_prose"
_INLINE = "inline_left"
_XY = ("x1", "y1", "x2", "y2")


def _relation(bounds, fixed, entries):
    """Return no evidence on a spill. A wide label needn't be left-aligned."""
    x, y, u, v = bounds
    if not all(x <= a < c <= u and y <= b < d <= v for a, b, c, d in (*fixed, *entries)):
        return None
    cx, cy = (x + u) / 2, (y + v) / 2
    if len(fixed) == 1 and entries:
        title = fixed[0]
        if title[3] <= cy and all(title[3] <= r[1] for r in entries):
            return "above"
        # A visible side-by-side pair refutes "above". This does not certify
        # a particular fine placement, or an entire line as a writing area.
        if any(verified_chrome._inline(title, r) for r in entries):
            return "beside"
    elif len(fixed) > 1 and not entries:
        central = [row for row in fixed if row[0] < cx < row[2]]
        if any(r[3] <= cy for r in central) and any(r[1] >= cy for r in central):
            return "full_panel"
        if all(r[3] <= cy for r in fixed) or all(r[1] >= cy for r in fixed):
            return "single_half"
    return None


class Placement:
    """Lazy native replay shared by all eligible cells of one verified page."""

    def __init__(self, page):
        self.page = page

    @cached_property
    def _frames(self):
        page = self.page.native
        m = self.page.measurement
        check(
            (page["source_sha256"], page["source_page_index"]) == self.page.key
            and page["deskew_wh"] == m["style"]["deskew_wh"],
            "Detached caption frame",
        )
        native, polygons, _ = extents._geometry(page)
        measurements = m["typography"]["lines"]
        typed = {t["native_idx"]: t for t in measurements}
        check(len(typed) == len(measurements), "Repeated typography line")
        return native.tolist(), polygons.tolist(), typed

    def _measure(self, rid, values, fixed, entries):
        native, polygons, typed = self._frames
        wh = self.page.native["deskew_wh"] * 2
        original = self.page.observation["screen"]["boxes"][rid]
        before = [x * d for x, d in zip(original, wh, strict=True)]
        after = [values[k] * d for k, d in zip(_XY, wh, strict=True)]
        allocated = self.page.measurement["allocation"]["allocation_px"].get(rid)
        # Match layout_targets.side's normalized tolerance for a round trip
        # through pixel units. No tolerance enters the containment tests.
        if allocated and any(
            not math.isclose(x / d, y, rel_tol=0, abs_tol=1e-12)
            for x, d, y in zip(allocated, wh, original, strict=True)
        ):
            return None
        for i in (*fixed, *entries):
            check(i >= 0 and typed[i]["polygon_box_px"] == polygons[i], "Detached print polygon")
            if typed[i]["pdf_status"] == "text_disagrees":
                return None
        results = {
            _relation(bounds, [view[i] for i in fixed], [view[i] for i in entries])
            for bounds in (before, after)
            for view in (native, polygons)
        }
        if len(results) != 1 or None in results:
            return None
        return dict(
            observed=results.pop(),
            fixed_ids=sorted(fixed),
            entry_ids=sorted(entries),
            original_px=before,
            issued_px=after,
            pdf_exact_fixed=all(typed[i]["pdf_status"] == "exact_sequence" for i in fixed),
        )

    def claim(self, region, values, groups, attribute):
        """Check adverse evidence even if there is no second placement vote."""
        rid = region["id"]
        existing = values["caption_placement"]
        printed = values["static_chrome_kind"]
        if (
            values["orientation"] != "horizontal"
            or region["mixed_line_ids"]
            or region["unresolved_line_ids"]
            or set(groups) - {"fixed", "entry"}
        ):
            return None
        fixed, entries = groups["fixed"], groups["entry"]
        if (
            not fixed
            or not fixed.isdisjoint(entries)
            or fixed != set(region["static_line_ids"])
            or entries != set(region["clerk_line_ids"])
        ):
            return None
        field = (
            values["semantic_role"] is not None
            and values["region_kind"] in verified_chrome._FIELD_BOXES
            and printed == "caption_only"
            and values["n_static_lines_bucket"] == "1"
            and len(fixed) == 1
            and bool(entries)
        )
        panel = (
            values["region_kind"] == "legal_clause"
            and len(fixed) > 1
            and not entries
            and printed in (None, "legal_prose")
            and values["n_static_lines_bucket"] is not None
        )
        if not (field or panel):
            return None
        relation = self._measure(rid, values, fixed, entries)
        if not relation:
            return None
        observed = relation["observed"]
        path = ("region", rid, "caption_placement")
        if existing is not None:
            if (
                (existing in _ABOVE and observed == "beside")
                or (existing == _INLINE and observed == "above")
                or (existing == _PROSE and observed == "single_half")
            ):
                return Claim(path, None, "opposed_print_geometry", dict(relation, prior=existing))
            return None
        if not attribute:
            return None
        votes = [region["caption_placement"], attribute["caption_placement"]]
        cited = set(attribute["line_ids"])
        if not cited or not cited <= fixed | entries or not fixed & cited:
            return None
        if field:
            if (
                observed != "above"
                or attribute["basis"] not in ("mixed", "fixed")
                or any(x["static_chrome_kind"] != "caption_only" for x in (region, attribute))
                or not set(votes) <= _ABOVE
            ):
                return None
            rule = "caption_above_entries"
        else:
            if (
                observed != "full_panel"
                or attribute["basis"] != "fixed"
                or any(x["static_chrome_kind"] != "legal_prose" for x in (region, attribute))
                or votes != [_PROSE, _PROSE]
            ):
                return None
            rule = "fixed_multiline_panel"
        return Claim(path, observed, rule, dict(relation, readings=votes))
