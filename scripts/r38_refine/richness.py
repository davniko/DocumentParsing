"""Descriptive coverage of issued Flow observations, by sheet and by class.

One add per source sheet in one authenticated release. Pass the original
dataset manifest row even when a review yielded a conditional local target.
Only aggregate counts leave this module. The caller verifies release hashes,
scope and field provenance. These diagnostics grant no training permission.
"""

from __future__ import annotations

import sys
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import accumulate
from statistics import median

from scripts.r38_supervision.store import address, check

from . import masks

_ROUTES = {"review": "local", "measurements": "base", "joint": "base"}
_SIDES = tuple("border_" + s for s in masks.SIDES)
_TYPED = ("semantic_role", "region_kind")
_TYPED_BOX = (*_TYPED, *masks.XY)
_COMPOSITES = {
    "typed": _TYPED,
    "box": masks.XY,
    "typed_box": _TYPED_BOX,
    "typed_box_print": (*_TYPED_BOX, "static_chrome_kind", "caption_placement"),
    "all_borders": _SIDES,
}
_NO_WEIGHT = tuple(k for k in masks.REGION if k not in _SIDES)
_KNOBS = tuple("control/" + k for k in masks.CONDITION)


def modules():
    return [sys.modules[__name__], masks]


def _schema():
    fields = {
        **{"control/" + k: r for k, r in masks.CONDITION.items()},
        **{"page/" + k: r for k, r in masks.PAGE.items()},
        **{"region/" + k: r for k, r in masks.REGION.items()},
        **{"region/" + k: None for k in _COMPOSITES},
        **{"region/border_present_" + k: bool for k in masks.SIDES},
        "region/borders": masks.RULES,
        "region/border_present": bool,
        "region/all_border_present": None,
        "region/complete": None,
        "region/complete_binary": None,
        "region/known_heads": None,
    }
    for name in masks.TABLES:
        prefix = name + "/"
        fields.update({prefix + k: r for k, r in masks.COLUMN.items()})
        fields.update({prefix + f"slot{i}_used": bool for i in range(masks.TRACK_COUNT)})
        fields[prefix + "closed_width"] = set(map(str, range(masks.TRACK_COUNT + 1)))
        fields[prefix + "x_start_on_used"] = None
        for key in masks.DIVIDERS:
            fields[prefix + "internal_" + key] = masks.RULES
    return {
        label: ("False", "True") if r is bool else tuple(sorted(r)) if isinstance(r, set) else ()
        for label, r in fields.items()
    }


_SCHEMA = _schema()


def _positions(row, data, drawn):
    key = address(row)
    check(
        type(key[0]) is str
        and key[0]
        and type(key[1]) is int
        and key[1] >= 0
        and all(type(row[k]) is str and row[k] for k in ("pdf_id", "isolation_group_id"))
        and row["role"] in ("F", "R", "L")
        and row["route"] in _ROUTES,
        "Invalid richness address or route",
    )
    masks.validate(data)
    ids = data["region_order"]
    check(isinstance(drawn, dict) and drawn.keys() <= set(ids), "Unknown drawn-side owner")
    for rid, sides in drawn.items():
        check(
            isinstance(sides, dict) and sides and sides.keys() <= set(masks.SIDES),
            "Unknown or empty drawn-side evidence",
        )
        flags = data["regions"][ids.index(rid)]["mask"]
        for side, positive in sides.items():
            check(
                positive is True
                and flags[masks.XY[masks.SIDES.index(side)]]
                and not flags["border_" + side],
                "Unsupported or double-counted drawn side",
            )
    return key


def _sheet(data, drawn):
    """Count once before stratifying. Null, False, 'none' and '[UNUSED]' differ."""
    known = Counter()
    classes = Counter()
    totals = {}
    order = data["region_order"]
    n = len(order)
    active = 0

    def observe(label, value):
        if value is not None:
            known[label] += 1
            if _SCHEMA[label]:
                classes[label, str(value)] += 1

    for prefix, key in (("control/", "conditioning"), ("page/", "page")):
        for field, v in data[key]["values"].items():
            totals[prefix + field] = (1, 1)
            observe(prefix + field, v)
    for i, rid in enumerate(order):
        slot = data["regions"][i]
        flags = slot["mask"]
        if not any(flags.values()):
            continue
        active += 1
        values = slot["values"]
        for field, v in values.items():
            observe("region/" + field, v)
        for tag, keys in _COMPOSITES.items():
            known["region/" + tag] += all(flags[k] for k in keys)
        known["region/known_heads"] += sum(flags.values())
        known["region/complete"] += all(flags.values())
        sides = 0
        for side, k in zip(masks.SIDES, _SIDES, strict=True):
            weight = values[k]
            if weight is not None:
                observe("region/borders", weight)
                present = weight != "none"
            elif rid in drawn and side in drawn[rid]:
                present = True
            else:
                continue
            observe("region/border_present_" + side, present)
            observe("region/border_present", present)
            sides += 1
        known["region/all_border_present"] += sides == len(_SIDES)
        known["region/complete_binary"] += sides == len(_SIDES) and all(
            flags[k] for k in _NO_WEIGHT
        )

    for label in _SCHEMA:
        if label.startswith("region/"):
            size = 1
            if label in ("region/borders", "region/border_present"):
                size = len(_SIDES)
            elif label == "region/known_heads":
                size = len(masks.REGION)
            totals[label] = (size * n, size * active)
    for name, slots in data["tables"].items():
        prefix = name + "/"
        width = len(slots)
        used = 0
        for key in masks.COLUMN:
            totals[prefix + key] = (width, width)
        for i, token in enumerate(slots):
            v = token["values"]
            for key, value in v.items():
                observe(prefix + key, value)
            label = prefix + f"slot{i}_used"
            totals[label] = (1, 1)
            observe(label, v["used"])
            if v["used"] is not True:
                continue
            used += 1
            observe(prefix + "x_start_on_used", v["x_start"])
            if i:
                for key in masks.DIVIDERS:
                    observe(prefix + "internal_" + key, v[key])
        totals[prefix + "x_start_on_used"] = (used, used)
        internal = max(0, used - 1)
        for key in masks.DIVIDERS:
            totals[prefix + "internal_" + key] = (internal, internal)
        totals[prefix + "closed_width"] = (1, 1)
        if known[prefix + "used"] == width:
            observe(prefix + "closed_width", str(used))
    check(totals.keys() == _SCHEMA.keys(), "Incomplete head census")
    return n, active, known, totals, classes


def _concentration(counts):
    total = sum(counts)
    return dict(
        largest_share=max(counts) / total if total else None,
        effective_count=total * total / sum(v * v for v in counts) if total else None,
    )


class _Support:
    def __init__(self):
        self.bills = set()
        self.pages = 0
        self.groups = Counter()

    def add(self, bill, group, n):
        self.bills.add(bill)
        self.pages += 1
        self.groups[group] += n

    def report(self):
        c = _concentration(self.groups.values())
        return dict(
            supported=self.groups.total(),
            pages=self.pages,
            bills=len(self.bills),
            isolation_groups=len(self.groups),
            largest_group_share=c["largest_share"],
            effective_groups=c["effective_count"],
        )


def _fractions(records, column):
    """An empty denominator has no per-sheet rate and never counts as a zero."""
    frequencies = {}
    zero = full = ge80 = gt85 = total = supported = skipped = 0
    for triple, pages in records.items():
        n, d = triple[0], triple[column]
        check(0 <= n <= d, "Invalid per-sheet denominator")
        if not d:
            skipped += pages
            continue
        total += d * pages
        supported += n * pages
        frequencies[n, d] = frequencies.get((n, d), 0) + pages
        zero += pages * (n == 0)
        full += pages * (n == d)
        ge80 += pages * (5 * n >= 4 * d)
        gt85 += pages * (20 * n > 17 * d)
    eligible = sum(frequencies.values())
    mid = None
    if eligible:
        # Keep integer ratios through the even-sheet midpoint. Averaging
        # 0.8 and 0.9 as floats would incorrectly clear the strict 85% test.
        # Denominators are at most 52 * 16. Distinct fractions are at
        # least 1 / 832**2 apart so a float sort key preserves their order.
        pairs = sorted(frequencies, key=lambda p: p[0] / p[1])
        ends = list(accumulate(frequencies[key] for key in pairs))
        a, b = pairs[bisect_right(ends, (eligible - 1) // 2)]
        c, d = pairs[bisect_right(ends, eligible // 2)]
        mid = (a * d + c * b) / (2 * b * d)
    return dict(
        candidates=total,
        masked=total - supported,
        pooled_fraction=supported / total if total else None,
        eligible_pages=eligible,
        not_applicable_pages=skipped,
        median_fraction=mid,
        sheet_histogram={f"{n}/{d}": pages for (n, d), pages in sorted(frequencies.items())},
        zero=zero,
        at_least_80_pct=ge80,
        above_85_pct=gt85,
        complete=full,
    )


def _shape(counts):
    return dict(
        total=sum(v * n for v, n in counts.items()),
        median=median(counts.elements()),
        histogram={str(v): n for v, n in sorted(counts.items())},
    )


class _Cut:
    def __init__(self):
        self.pages = _Support()
        self.proposed = Counter()
        self.active = Counter()
        self.drawn = Counter()
        self.observed = defaultdict(_Support)
        self.records = defaultdict(Counter)

    def add(self, bill, group, extra, proposed, active, known, totals, classes):
        self.pages.add(bill, group, 1)
        self.proposed[proposed] += 1
        self.active[active] += 1
        self.drawn[extra] += 1
        for label, (n, a) in totals.items():
            hits = known[label]
            self.records[label][hits, n, a] += 1
            if hits:
                self.observed[label].add(bill, group, hits)
        for key, n in classes.items():
            self.observed[key].add(bill, group, n)

    def _field(self, label):
        records = self.records[label]
        counts = Counter()
        for (n, _, _), pages in records.items():
            counts[n] += pages
        out = self.observed[label].report()
        out.update(proposed=_fractions(records, 1), known_per_sheet=_shape(counts))
        check(
            out["supported"] == out["known_per_sheet"]["total"]
            and counts.total() == self.pages.pages,
            "Incomplete sheet count",
        )
        if label.startswith("region/"):
            out["active"] = _fractions(records, 2)
        classes = _SCHEMA[label]
        if classes:
            support = {k: self.observed[label, k].report() for k in classes}
            hist = {k: r["supported"] for k, r in support.items()}
            check(sum(hist.values()) == out["supported"], "Unknown or dropped class")
            c = _concentration(hist.values())
            found = sum(v > 0 for v in hist.values())
            out.update(
                class_histogram=hist,
                class_support=support,
                distinct_classes=found,
                largest_class_share=c["largest_share"],
                effective_classes=c["effective_count"],
                multiclass=found >= 2,
                unsupported_classes=[k for k, v in hist.items() if not v],
                single_group_classes=[k for k, r in support.items() if r["isolation_groups"] == 1],
            )
        return out

    def report(self):
        f = {label: self._field(label) for label in _SCHEMA}
        page = self.pages.report()
        del page["supported"]
        gates = {}
        for population in ("proposed", "active"):
            mid = f["region/box"][population]["median_fraction"]
            gates[population + "_median_box_above_85_pct"] = mid > 0.85 if mid is not None else None
        for label in _KNOBS:
            summary = f[label]
            gates[label] = dict(
                multiclass=summary["multiclass"],
                every_class=not summary["unsupported_classes"],
                every_class_multiple_groups=not (
                    summary["unsupported_classes"] or summary["single_group_classes"]
                ),
            )
        extra = _shape(self.drawn)
        check(
            f["region/border_present"]["supported"]
            == f["region/borders"]["supported"] + extra["total"],
            "Binary side census mismatch",
        )
        return dict(
            **page,
            proposed=_shape(self.proposed),
            active=_shape(self.active),
            supplementary_drawn=extra,
            fields=f,
            gates=gates,
        )


class Richness:
    """Issue-only counts, partitioned by original sheet role and local versus base route."""

    def __init__(self):
        self._seen = set()
        self._cuts = defaultdict(_Cut)

    def add(self, row, data, drawn):
        key = _positions(row, data, drawn)
        check(key not in self._seen, "Duplicate richness sheet")
        scope = _ROUTES[row["route"]]
        role = row["role"]
        args = _sheet(data, drawn)
        extra = sum(map(len, drawn.values()))
        for cut in ("all", role, scope, role + "/" + scope):
            self._cuts[cut].add(row["pdf_id"], row["isolation_group_id"], extra, *args)
        self._seen.add(key)

    def report(self):
        return dict(
            breakdown={cut: bucket.report() for cut, bucket in sorted(self._cuts.items())},
            notes=[
                "Each authenticated sheet is counted once. Base means measurements or joint. "
                "Local means a held sheet with an issued subset. F, R and L are source roles.",
                "Proposed includes every named region, even fully erased ones. Active excludes "
                "fully masked regions. Neither counts unnamed padding.",
                "Fraction medians weight sheets equally. Pooled fractions weight opportunities. "
                "Sheet histograms give exact known/eligible counts, omitting zero denominators. "
                "Known count histograms include all sheets.",
                "Binary border presence pools explicit none, categorical strokes and "
                "supplementary drawn positives. The all_border_present field measures knowledge "
                "of all four binary states, including absence. Complete requires the original "
                "16 heads. Complete_binary replaces fine weights with binary observations.",
                "Table denominators include all seven slots. Slot zero records column occupancy. "
                "Closed width requires all seven states. Conditional x_start uses observed "
                "occupied slots. Internal divider counts also exclude column zero.",
                "Effective counts are inverse sums of squared shares. Group concentration uses "
                "isolation groups weighted by occurrences, with sheet weights for the sheet "
                "population.",
                "Gates are diagnostics. Interpret class support within each source role. "
                "Multiple groups and class presence cannot establish balance, correctness, "
                "transfer or permission. No balance threshold was supplied.",
            ],
            training_approved=False,
        )
