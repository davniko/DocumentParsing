"""Semantic table evidence and joint inference over order and normalized widths.

Only explicit, recognizable heading cues can grant a semantic function. An
unresolved group masks the *whole order*, while allowing independent count
and geometry evidence to remain available to the compiler.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from math import dist, isfinite, log
from statistics import median
from typing import Literal

from document_ocr.synthesis.flow_v8.schema import (
    TABLE_SLOTS,
    CompiledPageRecord,
    TableColumnPlan,
    TableColumnSpec,
    TextAlign,
)

_FREIGHT = {
    "CODE": "charge_code",
    "ITEMNO": "charge_code",
    "CHARGE": "charge_description",
    "CHARGES": "charge_description",
    "CHG": "charge_description",
    "DESCRIPTION": "charge_description",
    "TARIFFITEM": "charge_description",
    "DESCRIPTIONOFCHARGES": "charge_description",
    "CHARGESINCLUDINGFREIGHT": "charge_description",
    "FREIGHTANDCHARGES": "charge_description",
    "OCEANFREIGHTANDCHARGES": "charge_description",
    "FREIGHTCHARGES": "charge_description",
    "BASIS": "basis",
    "UNIT": "basis",
    "PER": "basis",
    "FREIGHTEDAS": "basis",
    "RATE": "rate",
    "CURRENCY": "currency",
    "CURR": "currency",
    "PREPAID": "prepaid",
    "PPD": "prepaid",
    "COLLECT": "collect",
    "AMOUNT": "amount",
    "QUANTITY": "rated_quantity",
    "QTY": "rated_quantity",
    "REVENUETONS": "rated_quantity",
    "RTONS": "rated_quantity",
}


def _cargo_role(s: str) -> str | None:
    if s == "TYPEOFCONTAINER":
        return "equipment_type"
    if s == "HM":
        return "hm_flag"
    if re.fullmatch(r"TARE(?:WEIGHT|WT)?(?:KGS?)?", s):
        return "tare_weight"
    if "NETWEIGHT" in s:
        return None
    weight = "WEIGHT" in s or "GROSSWT" in s or "GRWT" in s
    volume = "MEASUREMENT" in s or "VOLUME" in s
    description = "DESCRIPTION" in s
    marks = "MARKS" in s or "MKSNOS" in s
    if weight or volume:
        if description or marks or "TARE" in s:
            return None
        if weight and volume:
            return "weight_and_measurement"
        return "gross_weight" if weight else "measurement"
    if description:
        if marks or "CONTAINERNO" in s:
            return "marks_packages_description"
        return "description"
    if "PACKAGES" in s or "PKGS" in s or s in {"QUANTITY", "QUANTITYFORCUSTOMSDECLARATIONONLY"}:
        return "packages" if not marks else None
    if marks or ("CONTAINER" in s and "SEAL" in s):
        return "marks_and_container"
    if re.fullmatch(r"CONTAINER(?:NO|NUMBER)S?", s):
        return "container_id"
    if re.fullmatch(r"SEAL(?:NO|NUMBER)S?", s):
        return "seal_number"
    return None


def parse_heading_order(table_name: str, headings: Sequence[str]) -> tuple[str, ...] | None:
    """Map corroborated groups in document order. Never infer a missing label by width."""
    if table_name not in ("cargo", "freight"):
        raise ValueError(f"Unknown table track {table_name!r}")
    if not 1 <= len(headings) <= TABLE_SLOTS:
        return None
    labels = [re.sub("[^A-Z0-9]", "", text.upper()).lstrip("0123456789") for text in headings]
    order: list[str] = []
    for label in labels:
        # Only interpret the billing quantity in the presence of the distinct
        # unit column. The generated bill supplies its own quantity and unit.
        if table_name == "cargo":
            role = _cargo_role(label)
        elif label == "RATEDAS" and "PER" in labels:
            role = "rated_quantity"
        else:
            role = _FREIGHT.get(label)
        if role is None or role in order:
            return None
        order.append(role)
    return tuple(order)


_CARGO_TITLES = {
    "marks_and_container": ("CONTAINER / SEAL", "left"),
    "marks_packages_description": ("MARKS, PKGS & DESCRIPTION OF GOODS", "left"),
    "packages": ("NO. OF PKGS", "left"),
    "description": ("DESCRIPTION OF GOODS", "left"),
    "hm_flag": ("HM", "center"),
    "tare_weight": ("TARE WEIGHT", "right"),
    "gross_weight": ("GROSS WEIGHT", "right"),
    "measurement": ("MEASUREMENT", "right"),
    "weight_and_measurement": ("GROSS WT / MEAS", "right"),
    "container_id": ("CONTAINER NO.", "left"),
    "seal_number": ("SEAL NO.", "left"),
    "equipment_type": ("TYPE", "left"),
}
_FREIGHT_TITLES = {
    "charge_code": ("CODE", "left"),
    "charge_description": ("CHARGE", "left"),
    "rated_quantity": ("QTY", "right"),
    "rate": ("RATE", "right"),
    "basis": ("BASIS", "center"),
    "currency": ("CURR", "center"),
    "amount": ("AMOUNT", "right"),
    "prepaid": ("PREPAID", "right"),
    "collect": ("COLLECT", "right"),
}


def _widths(cuts: Sequence[float]) -> tuple[float, ...]:
    edges = (0.0, *cuts, 1.0)
    widths = tuple(b - a for a, b in pairwise(edges))
    if len(widths) > TABLE_SLOTS or not all(w > 0 for w in widths):
        raise ValueError(
            f"Expected ordered interior cuts for at most {TABLE_SLOTS} columns, got {cuts}"
        )
    return widths


def _clr(widths: Sequence[float]) -> tuple[float, ...]:
    logged = [log(w) for w in widths]
    mean = sum(logged) / len(logged)
    return tuple(x - mean for x in logged)


@dataclass(frozen=True, slots=True)
class _Pattern:
    order: tuple[str, ...]
    center: tuple[float, ...]
    groups: int
    prior: float


@dataclass(frozen=True, slots=True)
class TableOrderPrior:
    """Group-balanced order prototypes in the same CLR space used by Flow."""

    patterns: tuple[tuple[str, int, tuple[_Pattern, ...]], ...] = ()

    def select(self, name: str, cuts: Sequence[float]) -> tuple[tuple[str, ...] | None, str, int]:
        widths = _widths(cuts)
        for table, k, choices in self.patterns:
            if table == name and k == len(widths):
                sample = _clr(widths)
                pattern = min(choices, key=lambda p: dist(sample, p.center) ** 2 - p.prior)
                return pattern.order, "train_heading_clr", pattern.groups
        return None, ("authored_no_supported_order" if self.patterns else "authored_no_profile"), 0


def _usable(name: str, order: tuple[str, ...]) -> bool:
    # Preserve a writer for every mandatory disclosure. Source tracks lacking
    # these roles are valid observations but cannot safely replace our grid.
    cols = set(order)
    if name == "freight":
        return {"charge_description", "prepaid", "collect"} <= cols and (
            "rated_quantity" not in cols or {"rate", "basis"} <= cols
        )
    return (
        bool({"marks_packages_description", "description"} & cols)
        and ("weight_and_measurement" in cols or {"gross_weight", "measurement"} <= cols)
        and bool({"marks_packages_description", "marks_and_container", "container_id"} & cols)
    )


def _median(vectors: Sequence[tuple[float, ...]]) -> tuple[float, ...]:
    return tuple(median(col) for col in zip(*vectors, strict=True))


def fit_table_order_prior(records: Sequence[CompiledPageRecord]) -> TableOrderPrior:
    """Fit on complete indexed proposals anchored by corroborated train cover headings.

    Proposal starts are proxies for relative widths, never proof of a physical
    divider. Require independent replication across distinct isolation groups.
    """
    by_track = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for rec in records:
        if rec.assigned_split != "train" or rec.staged_role != "F":
            continue
        for t in (rec.cargo_table, rec.freight_table):
            k = t.corroborated_count
            order = t.semantic_order
            if (
                not order
                or len(order) != k
                or t.supported_count != k
                or not _usable(t.name, order)
                or not t.attr_groups_agreed
                or t.owner_x1 is None
                or t.owner_x2 is None
                or t.owner_x2 <= t.owner_x1
            ):
                continue
            starts = t.proposal_x_starts
            if len(starts) != k or any(v is None for v in starts[1:]):
                continue
            span = t.owner_x2 - t.owner_x1
            cuts = tuple((s - t.owner_x1) / span for s in starts[1:] if s is not None)
            if not all(a < b for a, b in zip((0.0, *cuts), (*cuts, 1.0), strict=True)):
                continue
            by_track[t.name, k][order][rec.isolation_group_id].append(_clr(_widths(cuts)))
    patterns = []
    for (name, k), orders in sorted(by_track.items()):
        centers = []
        error = 0.0
        count = 0
        for order, groups in sorted(orders.items()):
            if len(groups) < 2:
                continue
            reps = [_median(g) for g in groups.values()]
            center = _median(reps)
            error += sum(dist(v, center) ** 2 for v in reps)
            count += len(reps)
            centers.append((order, center, len(reps)))
        if centers:
            # Isotropic nearest-centroid discriminant with empirical group
            # frequencies. The k-part composition has k-1 free coordinates.
            variance = error / (count * (k - 1))
            candidates = tuple(
                _Pattern(order, center, n, 2 * variance * log(n)) for order, center, n in centers
            )
            patterns.append((name, k, candidates))
    return TableOrderPrior(tuple(patterns))


def bind_columns(
    name: Literal["cargo", "freight"],
    owner_x1: float,
    owner_x2: float,
    cuts: Sequence[float],
    *,
    inset: float,
    header: Sequence[bool] | None,
    body: Sequence[bool] | None,
    authored: Callable[[Sequence[float]], list[tuple[str, str, TextAlign]]],
    semantic_order: Sequence[str] | None,
    order_prior: TableOrderPrior | None,
) -> TableColumnPlan:
    """Bind roles once, without reordering, dropping or merging any supplied cut."""
    span = owner_x2 - owner_x1
    if not (isfinite(span) and span > 0 and isfinite(inset) and inset >= 0):
        raise ValueError(f"Invalid table owner or inset {name}: {owner_x1}, {owner_x2}, {inset}")
    widths = _widths(cuts)
    if any(v is not None and len(v) != len(cuts) for v in (header, body)):
        raise ValueError("Divider count does not match interior cuts")
    source = "authored"
    support = 0
    if order_prior is not None:
        if semantic_order is not None:
            raise ValueError("Observed headings and inferred order are mutually exclusive")
        semantic_order, source, support = order_prior.select(name, cuts)
    elif semantic_order is not None:
        source = "observed_heading"
    if semantic_order is None:
        meta = authored(widths)
    else:
        titles = _CARGO_TITLES if name == "cargo" else _FREIGHT_TITLES
        if (
            len(semantic_order) != len(widths)
            or len(set(semantic_order)) != len(widths)
            or any(fn not in titles for fn in semantic_order)
        ):
            raise ValueError(
                f"Invalid {name} column order for {len(widths)} columns: {semantic_order}"
            )
        meta = [(fn, *titles[fn]) for fn in semantic_order]
    edges = (owner_x1, *(owner_x1 + c * span for c in cuts), owner_x2)
    cols = tuple(
        TableColumnSpec(
            i,
            fn,
            title,
            edges[i],
            edges[i + 1],
            align,
            i > 0 and (header is None or bool(header[i - 1])),
            i > 0 and (body is None or bool(body[i - 1])),
        )
        for i, (fn, title, align) in enumerate(meta)
    )
    return TableColumnPlan(name, owner_x1, owner_x2, min(inset, 0.15) * span, cols, source, support)
