"""Audit positive and negative supervision separately, after all selection.

A head can have many true masks but no class variation, or many pages all
from one layout family. Report each denominator explicitly. A missing class
never means that the class is absent from the source population.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

from scripts.r38_supervision.store import check

from . import masks


def _tokens(d):
    yield "page", d["page"], masks.PAGE
    yield "control", d["conditioning"], masks.CONDITION
    for r in d["regions"][: len(d["region_order"])]:
        yield "region", r, masks.REGION
    for name in masks.TABLES:
        for t in d["tables"][name]:
            yield name, t, masks.COLUMN


class Coverage:
    def __init__(self):
        self.populations = defaultdict(Counter)
        self.pages = defaultdict(Counter)
        self.values = defaultdict(Counter)
        self.ranges = {}
        self.groups = defaultdict(Counter)
        self.bills = defaultdict(set)
        self.flagged_groups = defaultdict(set)
        self.axes = {}
        self.heads = {}

    def _index(self, kind, schema):
        """Index each token schema once, retaining the type for positive/negative counts."""
        self.heads[kind] = []
        for key, rule in schema.items():
            label = kind + "/" + key
            self.axes[label] = (kind, rule)
            self.heads[kind].append((key, label, rule is bool or isinstance(rule, set)))

    def add(self, r, payload):
        arm = r["annotation_lane"]
        scope = (arm, r["role"])
        cuts = ("all", arm, r["role"], "/".join(scope), r["split"], r["route"])
        check(len(set(cuts)) == len(cuts), "Colliding coverage strata")
        check((r["target"] is None) == (payload is None), "Detached coverage payload")
        flagged = payload is not None and (r["prior_reader_block"] or r["benchmark24_block"])
        for cut in cuts:
            c = self.populations[cut]
            c["seen"] += 1
            c["route/" + r["route"]] += 1
            c.update("blocks/" + k for k in r["blocks"])
            c.update("gaps/" + k for k in r["joint_gaps"] or ())
            if payload is not None:
                c["payloads"] += 1
                c["cell_reviews"] += int(r["review_call_id"] is not None)
                c["attribute_reviews"] += int(r["attribute_call_id"] is not None)
                if flagged:
                    c["flagged_payloads"] += 1
                    self.flagged_groups[cut].add(r["isolation_group_id"])
        if payload is None:
            return
        d = payload["targets"]
        totals = Counter()
        observed = Counter()
        for kind, token, schema in _tokens(d):
            totals[kind] += 1
            if kind not in self.heads:
                self._index(kind, schema)
            for key, label, categorical in self.heads[kind]:
                v = token["values"][key]
                if v is None:
                    continue
                observed[label] += 1
                if categorical:
                    self.values[label][str(v)] += 1
                else:
                    lo, hi = self.ranges.get(label, (v, v))
                    self.ranges[label] = (min(lo, v), max(hi, v))
        for cut in cuts:
            c = self.populations[cut]
            c.update(totals)
            c["padding_masked"] += masks.REGION_COUNT - totals["region"]
            self.pages[cut].update(observed.keys())
            for label, n in observed.items():
                self.groups[cut, label][r["isolation_group_id"]] += n
                self.bills[cut, label].add(r["pdf_id"])

    def report(self):
        breakdown = {}
        for cut, c in sorted(self.populations.items()):
            fields = {}
            for label, (kind, rule) in sorted(self.axes.items()):
                groups = self.groups[cut, label]
                n = groups.total()
                counts = list(groups.values())
                out = dict(
                    candidates=c[kind],
                    supported=n,
                    masked=c[kind] - n,
                    pages=self.pages[cut][label],
                    bills=len(self.bills[cut, label]),
                    isolation_groups=len(counts),
                    largest_group_share=max(counts) / n if n else None,
                    effective_groups=n * n / sum(v * v for v in counts) if n else None,
                )
                check(0 <= out["pages"] <= n <= c[kind], "Coverage overflow")
                if cut == "all":
                    if rule is bool or isinstance(rule, set):
                        classes = ("False", "True") if rule is bool else sorted(rule)
                        hist = {v: self.values[label][v] for v in classes}
                        check(sum(hist.values()) == n, "Unaccounted class")
                        out["class_histogram"] = hist
                        out["distinct_classes"] = sum(bool(v) for v in hist.values())
                        # False at a page control is negative evidence, not an unused slot.
                        negative = hist["False"] if rule is bool else hist.get("[UNUSED]", 0)
                        out["unused"] = negative if kind in masks.TABLES else 0
                        out["negative_support"] = negative
                        out["positive_support"] = n - negative
                    elif n:
                        lo, hi = self.ranges[label]
                        check(math.isfinite(lo) and math.isfinite(hi), "Bad range")
                        out.update(minimum=lo, maximum=hi)
                fields[label] = out
            pages = dict(
                c,
                flagged_payloads=c["flagged_payloads"],
                flagged_groups=len(self.flagged_groups[cut]),
            )
            breakdown[cut] = dict(pages=pages, fields=fields)
        return dict(
            breakdown=breakdown,
            notes=[
                "Page populations cover only attempted bills, including hard review.",
                "Field denominators use only emitted payloads and represented region slots.",
                "Flagged payloads have either the prior reader or benchmark block. Flagged "
                "groups are distinct isolation groups among those payloads in each cut.",
                "Each track has seven slots. Observed [UNUSED] is explicit negative evidence.",
                "For categorical heads negative support counts False or [UNUSED]. Positive "
                "support counts the other observed classes, including literal none. Unused "
                "counts only inactive table positions, never a false freight control.",
                "Effective groups measure inverse concentration by isolation group.",
                "A masked item carries no training signal. Approval is separate from coverage.",
            ],
            training_approved=False,
        )
