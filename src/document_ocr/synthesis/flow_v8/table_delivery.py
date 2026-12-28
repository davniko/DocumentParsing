"""Measure-aware table headings and physically deliverable ocean freight ledgers."""

from __future__ import annotations

import math
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache
from typing import Any, NamedTuple

from document_ocr.synthesis.direct_layout.r35_loads import KG_PER_POUND
from document_ocr.synthesis.flow_v8.schema import BoxTuple, TableColumnPlan
from document_ocr.synthesis.vector_pdf.metrics import (
    DEFAULT_LINE_PITCH_RATIO,
    FIRST_LINE_GLYPH_RATIO,
    OPTICAL_CLEARANCE_PT,
    estimate_text_width_pt,
    fit_horizontal_scale_tz,
)
from document_ocr.synthesis.vector_pdf.schema import PdfFontFamily, VectorTextLine

_WEIGHT_TAGS = {"kilogram": "KGS", "metric_tonne": "MT", "pound": "LBS"}
_VOLUME_TAGS = {"cubic_metre": "CBM", "cubic_foot": "CFT"}
_UNIT_WORDS = {
    "kilogram": r"KGS?|KILOGRAMS?",
    "metric_tonne": r"M\.?T\.?|(?:METRIC\s+)?TON(?:NE)?S?",
    "pound": r"LBS?|POUNDS?",
    "cubic_metre": r"CBM|M[3³]|CUBIC\s+MET(?:RE|ER)S?",
    "cubic_foot": r"CFT|FT[3³]|CUBIC\s+(?:FEET|FOOT)",
}
_UNIT = re.compile(
    r"(?<!\w)(?:" + "|".join(f"(?P<{k}>{v})" for k, v in _UNIT_WORDS.items()) + r")(?!\w)",
    re.IGNORECASE,
)


def inline_unit_headings(form_id: str) -> tuple[bool, bool]:
    """Whether an inline-unit form also names weight and volume units in the header.

    Joint counts in 349 R34 training covers with both recognizable headings
    and a measure with an inline unit. For the measurement protocol see the
    R38 stationery fixes report. A particular carrier form keeps its convention.
    """
    return random.Random(f"unit-headings/{form_id}").choices(
        ((False, False), (True, True), (True, False), (False, True)),
        weights=(294, 42, 11, 2),
    )[0]


def cargo_titles_with_units(
    titles: Mapping[str, str],
    weight_unit: str,
    volume_unit: str,
    *,
    need_units: bool,
    inline_preferences: tuple[bool, bool] = (False, False),
) -> dict[str, str]:
    """Preserve authored wording when compatible. Reconcile dimensions independently.

    A combined heading can already specify just one dimension. A different weight
    or volume must never inherit that unit or suppress its own required suffix.
    """
    result = dict(titles)
    for role, units in (
        ("gross_weight", (weight_unit,)),
        ("measurement", (volume_unit,)),
        ("weight_and_measurement", (weight_unit, volume_unit)),
    ):
        if role not in result:
            continue
        original = result[role]
        existing = [m.lastgroup for m in _UNIT.finditer(original)]
        tags = {**_WEIGHT_TAGS, **_VOLUME_TAGS}
        active = [u for u in units if u in tags]
        if not existing and not need_units:
            # Optional annotations never license bare entries. Only decorate
            # known dimensions, leaving the other half of a mixed title alone.
            active = [u for u in active if inline_preferences[0 if u in _WEIGHT_TAGS else 1]]
            if not active:
                continue
        if existing == active:
            continue
        # Only replace an existing annotation if there is a specific conflicting
        # unit to correct or the declared wording is incomplete for bare cells.
        if existing and not need_units and all(u in active for u in existing):
            continue
        text = _UNIT.sub("", original)
        text = re.sub(r"\(\s*[/,]*\s*\)|\[\s*[/,]*\s*\]", "", text)
        text = " ".join(text.split()).strip(" /,")
        if not text:
            raise ValueError(f"{role}: removing units would erase the title")
        suffix = "/".join(tags[u] for u in active)
        result[role] = f"{text} ({suffix})" if suffix else text
    return result


def confirmed_header_units(
    printed: Mapping[str, str], weight_unit: str, volume_unit: str
) -> tuple[str, str]:
    """Return permission for bare body values solely from the final typeset headings."""

    def proved(role: str, unit: str, family: Mapping[str, str]) -> str:
        title = printed.get(role) or printed.get("weight_and_measurement", "")
        found = {m.lastgroup for m in _UNIT.finditer(title) if m.lastgroup in family}
        return unit if found == {unit} else ""

    return proved("gross_weight", weight_unit, _WEIGHT_TAGS), proved(
        "measurement", volume_unit, _VOLUME_TAGS
    )


class FreightRow(NamedTuple):
    code: str
    description: str
    basis: str
    rate: str
    currency: str
    prepaid: str
    collect: str
    rated_quantity: str

    def cells(self) -> dict[str, str]:
        return {
            "charge_code": self.code,
            "charge_description": self.description,
            "basis_or_rate": "/".join(v for v in (self.rate, self.basis) if v),
            "basis": self.basis,
            "rate": self.rate,
            "rated_quantity": self.rated_quantity,
            "currency": self.currency,
            "prepaid": self.prepaid,
            "collect": self.collect,
            "amount": self.prepaid or self.collect,
        }

    @property
    def amount(self) -> Decimal:
        return Decimal((self.prepaid or self.collect).replace(",", ""))


_CENT = Decimal("0.01")
# Both conversions are exact, from the international pound and foot.
_TONNES = {
    "kilogram": Decimal("0.001"),
    "metric_tonne": Decimal(1),
    "pound": Decimal(str(KG_PER_POUND)) / 1000,
}
_CUBIC_METRES = {"cubic_metre": Decimal(1), "cubic_foot": Decimal("0.3048") ** 3}


def _measured_quantity(
    goods: Sequence[Mapping[str, Any]], field: str, factors: Mapping[str, Decimal]
) -> Decimal | None:
    """A shipment-wide unit rate requires a complete quantity for every cargo item."""
    if not goods:
        return None
    qty = Decimal(0)
    for item in goods:
        measure = item.get(field)
        if not measure:
            return None
        if measure.get("unit") not in factors or measure.get("value") is None:
            raise ValueError(f"Incomplete or unsupported freight measure for {field}")
        value = Decimal(str(measure["value"]))
        if not value.is_finite() or value <= 0:
            raise ValueError(f"Invalid freight quantity for {field}")
        qty += value * factors[measure["unit"]]
    return qty


def freight_rows(
    target: Mapping[str, Any],
    rng: random.Random,
    equipment_labels: Sequence[str],
    *,
    reserve_only: bool = False,
) -> list[FreightRow]:
    """Emit a rate, its exact physical basis and a cent-rounded extension per line."""
    arrangement = str((target.get("freight") or {}).get("paymentArrangement") or "").strip().lower()
    if not reserve_only and arrangement not in ("prepaid", "collect"):
        # A third-party or undisclosed settlement does not authorize either
        # monetary side. Keep the form and leave its ledger blank.
        return []
    currency = rng.choice(("USD", "EUR"))
    count = len(equipment_labels)
    if count:
        labels = set(equipment_labels)
        choices = ["PER CNTR", "PER BOX", "PER UNIT", "UNIT", "LUMP SUM"]
        if len(labels) == 1 and "PER CNTR" not in labels:
            choices = [
                equipment_labels[0],
                equipment_labels[0],
                "PER BOX",
                "PER UNIT",
                "PER CNTR",
                "UNIT",
                "LUMP SUM",
            ]
        basis = rng.choice(choices)
        qty = Decimal(1 if basis == "LUMP SUM" else count)
    else:
        goods = target.get("goodsItemDetails") or []
        mass = _measured_quantity(goods, "grossWeight", _TONNES)
        volume = _measured_quantity(goods, "volume", _CUBIC_METRES)
        measures = [("LUMP SUM", Decimal(1))]
        if mass is not None:
            measures.append(("MT", mass))
        if volume is not None:
            measures.append(("CBM", volume))
        basis, qty = rng.choice(measures)

    # The non-container draw is a shipment budget. Derive and round its
    # published unit rate first, then price the exact measured cargo quantity.
    ofs = rng.randint(950, 3200) * (count if count >= 2 and qty == 1 else 1)
    charges = [
        ("OFT", "OCEAN FREIGHT", basis, qty, ofs),
        ("BAF", "BUNKER ADJUSTMENT FACTOR", basis, qty, rng.randint(120, 460)),
        ("THC", "TERMINAL HANDLING CHARGE", basis, qty, rng.randint(145, 320)),
        ("ISPS", "PORT SECURITY SURCHARGE", basis, qty, rng.choice((18, 22, 25, 30))),
    ]
    if count:
        charges.append(
            ("SEAL", "CONTAINER SEAL FEE", "PER CNTR", Decimal(count), rng.choice((12, 15, 18, 20)))
        )
    doc_fee = rng.choice((55, 65, 75, 85))
    charges = charges[: rng.randint(3, len(charges))]
    charges.append(("DOC", "DOCUMENTATION FEE", "B/L", Decimal(1), doc_fee))

    def entry(
        code: str, desc: str, label: str, rate: str, amount: Decimal, billed_qty: str
    ) -> FreightRow:
        money = f"{amount:,.2f}"
        # A capacity probe represents both possible placements of the same
        # quoted amount. Such rows must never become document entries.
        return FreightRow(
            code,
            desc,
            label,
            rate,
            currency,
            money if reserve_only or arrangement == "prepaid" else "",
            money if reserve_only or arrangement == "collect" else "",
            billed_qty,
        )

    rows = []
    total = Decimal(0)
    for code, desc, label, quantity, budget in charges:
        raw = Decimal(budget)
        if label in ("MT", "CBM"):
            raw /= quantity
        rate = raw.quantize(_CENT, rounding=ROUND_HALF_UP)
        if rate <= 0:
            raise ValueError("The published unit rate would round to zero")
        extension = (rate * quantity).quantize(_CENT, rounding=ROUND_HALF_UP)
        rows.append(
            entry(code, desc, label, f"{rate:,.2f}", extension, format(quantity.normalize(), "f"))
        )
        total += extension
    rows.append(entry("TOT", "TOTAL FREIGHT & CHARGES", "", "", total, ""))
    return rows


# Use the same lower bounds and optical padding as the vector clerk.
TABLE_MIN_FONT_PT = 4.6
HEADER_SIDE_PADDING_PT = 2.0
HEADER_VERTICAL_PADDING_PT = 1.2
FREIGHT_SIDE_PADDING_PT = 2.4
FREIGHT_VERTICAL_PADDING_PT = 1.6
FREIGHT_MIN_TZ = 75.0
HEADER_MIN_TZ = 72.0
CARGO_SIDE_PADDING_PT = 2.4
CARGO_FLAG_MIN_FONT_PT = 5.0
CARGO_FLAG_MIN_TZ = 72.0


@lru_cache(maxsize=128)
def cargo_title_width_pt(title: str) -> float:
    """Minimum width to keep every word of the compact title intact.

    No carrier is selected at proposal time. Reserve the wider of the two
    caption faces used by the packet generator, at the renderer's minimum
    legible settings. The final typesetter also checks the actual height.
    """
    token = max(
        estimate_text_width_pt(word, font, TABLE_MIN_FONT_PT)
        for word in title.split()
        for font in ("Helvetica-Bold", "Times-Bold")
    )
    return 2 * HEADER_SIDE_PADDING_PT + max(0.9 * TABLE_MIN_FONT_PT, token * HEADER_MIN_TZ / 100)


# The hazardous goods column may contain either an X or DG. Reserve the wider
# mark in each available entry face, independent of the actual shipment.
_FLAG_WIDTH_PT = 2 * CARGO_SIDE_PADDING_PT + max(
    estimate_text_width_pt("DG", font, CARGO_FLAG_MIN_FONT_PT) * CARGO_FLAG_MIN_TZ / 100
    for font in ("Helvetica", "Times-Roman", "Courier")
)


def fit_cargo_columns(plan: TableColumnPlan, page_width_pt: float = 595.28) -> TableColumnPlan:
    """Keep generated narrow tracks printable without changing order or function.

    This is a proposal operation only. Clipped or disconnected headers still
    have to pass the independent intersection test against the actual header.
    If no feasible allocation exists leave the proposal intact for rejection.
    """
    if plan.table_name != "cargo":
        raise ValueError("Expected a cargo table")
    required = [
        (
            max(
                cargo_title_width_pt(c.title),
                _FLAG_WIDTH_PT if c.semantic_function == "hm_flag" else 0.0,
            )
            + 0.01
        )
        / page_width_pt
        for c in plan.columns
    ]
    widths = [c.x_right - c.x_left for c in plan.columns]
    if all(w >= m for w, m in zip(widths, required, strict=True)):
        return plan
    slack = plan.owner_x2 - plan.owner_x1 - sum(required)
    if slack < 0:
        return plan
    return _redistribute(
        plan,
        widths,
        required,
        slack,
        plan.first_col_inset_norm,
        CARGO_SIDE_PADDING_PT / page_width_pt,
    )


@dataclass(frozen=True, slots=True)
class FreightLayout:
    plan: TableColumnPlan
    rows: tuple[FreightRow, ...]
    header_height_pt: float
    row_pitch_pt: float
    font_pt: float
    disclosure: str
    side_padding_pt: float


def _fit_rows(rows: Sequence[FreightRow], capacity: int) -> tuple[tuple[FreightRow, ...], str]:
    """Group consecutive charges only when the page cannot show every detail.

    Preserve the exact published total. The grouped item is a per-bill charge,
    never a unit rate derived by adding rates with different bases.
    """
    if not rows:
        return (), "settlement_not_disclosed"
    total = rows[-1]
    if total.code != "TOT" or total.amount != sum(row.amount for row in rows[:-1]):
        raise ValueError("Freight ledger does not reconcile to a terminal total")
    if capacity >= len(rows):
        return tuple(rows), "itemized"
    if capacity < 1:
        raise ValueError("Freight grid has no space for a readable total")
    if capacity == 1:
        return (total,), "total_only"
    keep = capacity - 2
    amount = f"{sum(row.amount for row in rows[keep:-1]):,.2f}"
    group = FreightRow(
        "OTH" if keep else "ALL",
        "OTHER CHARGES" if keep else "ALL-IN FREIGHT",
        "B/L",
        amount,
        total.currency,
        amount if total.prepaid else "",
        amount if total.collect else "",
        "1",
    )
    return (*rows[:keep], group, total), "grouped"


def _fit_columns(
    plan: TableColumnPlan,
    rows: Sequence[FreightRow],
    page_width_pt: float,
    entry_font: PdfFontFamily,
    caption_font: PdfFontFamily,
) -> tuple[TableColumnPlan, float]:
    """Reserve readable single-line widths, retaining all original cuts when feasible.

    First reclaim unused indent. If a column is still too narrow, take space from
    its siblings in proportion to their available slack, preserving the outer box,
    order, roles and divider flags. The result owns both headers and entries.
    """
    body = [row.cells() for row in rows]
    required = []
    widths = []
    for col in plan.columns:
        fn = col.semantic_function
        # The ability to occupy either side is a property of the blank form.
        # The selected side must never be recoverable from a shifted divider.
        capacity_key = "amount" if fn in ("prepaid", "collect") else fn
        # The compact plan title must fit even when a longer authored title wraps.
        header_pt = (
            estimate_text_width_pt(col.title, caption_font, TABLE_MIN_FONT_PT) * HEADER_MIN_TZ / 100
        )
        cell_pt = (
            max(
                (
                    estimate_text_width_pt(mapping[capacity_key], entry_font, TABLE_MIN_FONT_PT)
                    for mapping in body
                ),
                default=0.0,
            )
            * FREIGHT_MIN_TZ
            / 100
        )
        usable = max(header_pt, cell_pt, 0.9 * TABLE_MIN_FONT_PT)
        # Reserve one PDF coordinate step for normalized-coordinate round trips.
        required.append((usable + 0.01 + 2 * FREIGHT_SIDE_PADDING_PT) / page_width_pt)
        widths.append(col.x_right - col.x_left)

    available = plan.owner_x2 - plan.owner_x1
    slack = available - sum(required)
    padding_pt = FREIGHT_SIDE_PADDING_PT
    if slack < 0:
        # Keep the ordinary entry gutter wherever possible. In a tight grid
        # align body insets to the existing header clearance before rejecting
        # the grid. Text, minimum type size and compression are unchanged.
        padding_pt = HEADER_SIDE_PADDING_PT
        reclaimed = 2 * (FREIGHT_SIDE_PADDING_PT - padding_pt) / page_width_pt
        required = [w - reclaimed for w in required]
        slack = available - sum(required)
    if slack < 0:
        raise ValueError(
            f"Freight grid cannot fit readable columns by {-slack * page_width_pt:.2f} pt"
        )
    padded = padding_pt / page_width_pt
    inset = max(padded, min(plan.first_col_inset_norm, padded + max(0.0, widths[0] - required[0])))
    if all(w >= r for w, r in zip(widths, required, strict=True)):
        if inset == plan.first_col_inset_norm:
            return plan, padding_pt
        return replace(plan, first_col_inset_norm=inset), padding_pt

    return _redistribute(plan, widths, required, slack, inset, padded), padding_pt


def _redistribute(
    plan: TableColumnPlan,
    widths: Sequence[float],
    required: Sequence[float],
    slack: float,
    inset: float,
    padded: float,
) -> TableColumnPlan:
    """Borrow a proportional share of each donor's spare width, preserving the outer box."""
    excess = [max(0.0, w - r) for w, r in zip(widths, required, strict=True)]
    scale = slack / sum(excess)
    inset = min(inset, padded + excess[0] * scale)
    edge = plan.owner_x1
    cols = []
    for col, minimum, extra in zip(plan.columns, required, excess, strict=True):
        right = (
            plan.owner_x2 if col.col_id == plan.n_columns - 1 else edge + minimum + extra * scale
        )
        cols.append(replace(col, x_left=edge, x_right=right))
        edge = right
    return replace(plan, first_col_inset_norm=inset, columns=tuple(cols))


def plan_freight_layout(
    plan: TableColumnPlan,
    rows: Sequence[FreightRow],
    *,
    page_width_pt: float,
    page_height_pt: float,
    height_pt: float,
    nominal_font_pt: float,
    reservation: Sequence[FreightRow] = (),
    entry_font: PdfFontFamily,
    caption_font: PdfFontFamily,
) -> FreightLayout:
    """Reserve the header, then allocate complete rows before drawing anything."""
    if plan.table_name != "freight":
        raise ValueError("Expected a freight table")
    roles = {c.semantic_function for c in plan.columns}
    if "charge_description" not in roles or not (
        {"prepaid", "collect"} <= roles or "amount" in roles
    ):
        raise ValueError("Freight grid must have a charge description and a settlement column")
    min_header = (
        TABLE_MIN_FONT_PT * FIRST_LINE_GLYPH_RATIO
        + OPTICAL_CLEARANCE_PT
        + 2 * HEADER_VERTICAL_PADDING_PT
    )
    desired_header = max(min_header, min(height_pt * 0.26, page_height_pt * 0.022))
    min_pitch = TABLE_MIN_FONT_PT * DEFAULT_LINE_PITCH_RATIO
    inner_h = height_pt - 2 * FREIGHT_VERTICAL_PADDING_PT
    capacity = int((inner_h - min_header) // min_pitch)
    if capacity < 1:
        raise ValueError("Freight area is too short for a header and one line")
    if reservation and rows:
        raise ValueError("Provide either declared charges or a sizing reservation")
    if any(row.prepaid and row.collect for row in rows):
        raise ValueError("A two-sided sizing reservation cannot be printed")
    visible, disclosure = _fit_rows(rows or reservation, capacity)
    count = max(1, len(visible))
    header = min(desired_header, inner_h - count * min_pitch)
    pitch = min((inner_h - header) / count, nominal_font_pt * DEFAULT_LINE_PITCH_RATIO)
    font = max(TABLE_MIN_FONT_PT, pitch / DEFAULT_LINE_PITCH_RATIO)
    fitted, padding = _fit_columns(plan, visible, page_width_pt, entry_font, caption_font)
    if reservation:
        return FreightLayout(fitted, (), header, pitch, font, "settlement_not_disclosed", padding)
    return FreightLayout(fitted, visible, header, pitch, font, disclosure, padding)


def freight_entry_lines(
    layout: FreightLayout,
    *,
    box: BoxTuple,
    region_id: str,
    page_width_pt: float,
    page_height_pt: float,
    entry_font: PdfFontFamily,
    color_rgb: tuple[float, float, float],
) -> list[VectorTextLine]:
    """Typeset a complete ledger using AFM single-line widths.

    The general paragraph fitter prefers wrapping to horizontal compression.
    Ledger cells are single lines by construction, including multiword labels.
    """
    lines = []
    top = box[1] + (layout.header_height_pt + FREIGHT_VERTICAL_PADDING_PT) / page_height_pt
    pad_x = layout.side_padding_pt / page_width_pt
    for row in layout.rows:
        cells = row.cells()
        for col in layout.plan.columns:
            text = cells[col.semantic_function]
            if not text:
                continue
            left = col.x_left + (layout.plan.first_col_inset_norm if col.col_id == 0 else pad_x)
            right = col.x_right - pad_x
            width = (right - left) * page_width_pt
            em = estimate_text_width_pt(text, entry_font, 1.0)
            # The writer rounds Tf to two decimals. Quantize before computing Tz
            # to prevent the serialized advance from exceeding a tight cell.
            max_fs = min(layout.font_pt, width * 100 / (em * FREIGHT_MIN_TZ))
            # One ulp prevents the exact 4.60 pt minimum becoming 4.59 (4.6 * 100).
            fs = math.floor(math.nextafter(max_fs * 100, math.inf)) / 100
            natural = estimate_text_width_pt(text, entry_font, fs)
            tz = fit_horizontal_scale_tz(width, natural)
            bottom = top + 0.94 * fs / page_height_pt
            if (
                fs < TABLE_MIN_FONT_PT
                or tz < FREIGHT_MIN_TZ
                or natural * tz / 100 > width + 1e-6
                or bottom > box[3]
            ):
                raise ValueError(
                    f"{region_id}: freight cell failed {row.code}/{col.semantic_function}"
                )
            lines.append(
                VectorTextLine(
                    text=text,
                    x1=left,
                    y1=top,
                    x2=right,
                    y2=bottom,
                    font_family=entry_font,
                    font_size_pt=fs,
                    align=col.align,
                    color_rgb=color_rgb,
                    explicit_tz_pct=tz,
                    region_id=region_id,
                )
            )
        top += layout.row_pitch_pt / page_height_pt
    return lines
