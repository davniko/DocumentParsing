"""Track 2 Pilot: Parametric Maritime B/L Direct-OCR Grid Grammar.

Synthesizes novel multi-page `OcrLayoutBlueprint` templates directly in OCR coordinate space
(zero PDF rendering, zero logos/pixels) across 6 realistic B/L layout archetypes that directly
cover real-world generalization frontiers:
  - `classic_2col_carrier`: Traditional 2-column ocean liner form (parties left, header/refs right)
  - `compact_forwarder_hbl`: Single-page compact forwarder/NVOCC house B/L (dominant unseen cohort!)
  - `grid_2x2_uncued_parties`: 2x2 side-by-side party blocks with minimal/absent role captions
  - `blank_seal_numeric_table`: Dense 6-col cargo table with blank seals next to numeric distractors
  - `breakbulk_zero_container`: Zero-container breakbulk / Ro-Ro / LCL layout
  - `multipage_rider_5plus`: 2-3 page heavy multi-container split-goods rider attachment

Populates non-target clutter from the anonymized real `BoilerplateBank` to match the real
82-92% non-target region ratio while preserving 100% deterministic R33 target grounding.
"""

from __future__ import annotations

import copy
import random
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from document_ocr.spatial_inputs.paddle_layout_jitter import PaddleLayoutJitterPolicy
from document_ocr.synthesis.direct_layout.blueprint import (
    OcrLayoutBlueprint,
    OcrPageSpec,
    OcrTableColumnSpec,
    OcrZoneSpec,
    realize_blueprint,
)
from document_ocr.synthesis.direct_layout.boilerplate_bank import BoilerplateBank
from document_ocr.synthesis.direct_layout.ocr_noise import PaddleOcrBoxNoisePolicy

ARCHETYPES: tuple[str, ...] = (
    "classic_2col_carrier",
    "compact_forwarder_hbl",
    "grid_2x2_uncued_parties",
    "blank_seal_numeric_table",
    "breakbulk_zero_container",
    "multipage_rider_5plus",
)

_SIZE_DISPLAY: dict[str, tuple[str, ...]] = {
    "TWENTY_FOOT_STANDARD_HEIGHT": ("20'DC", "20GP", "20' DRY", "1x20'"),
    "TWENTY_FOOT_HIGH_CUBE": ("20'HC", "20HC"),
    "FORTY_FOOT_STANDARD_HEIGHT": ("40'DC", "40GP", "40' DRY"),
    "FORTY_FOOT_HIGH_CUBE": ("40'HC", "40HQ", "40' HIGH CUBE", "40H"),
    "FORTY_FIVE_FOOT_HIGH_CUBE": ("45'HC", "45HC"),
}

_UNIT_DISPLAY: dict[str, tuple[str, ...]] = {
    "kilogram": ("KGS", "KG", "KGS."),
    "pound": ("LBS", "LB"),
    "metric_ton": ("MT", "MTONS"),
    "cubic_metre": ("CBM", "M3"),
    "cubic_foot": ("CFT",),
}

_PKG_DISPLAY: dict[str, str] = {
    "PACKAGE_BAG": "BAGS",
    "PACKAGE_CARTON": "CARTONS",
    "PACKAGE_PALLET": "PALLETS",
    "PACKAGE_DRUM": "DRUMS",
    "PACKAGE_CRATE": "CRATES",
    "PACKAGE_CASE": "CASES",
    "PACKAGE_BOX": "BOXES",
    "PACKAGE_ROLL": "ROLLS",
    "PACKAGE_BUNDLE": "BUNDLES",
    "PACKAGE_PACKAGE": "PACKAGES",
    "PACKAGE_PIECE": "PIECES",
}


class ParametricBlueprintConfig(BaseModel):
    """Controls parametric B/L layout diversity and realistic boilerplate density."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int = 3421
    uncued_party_prob: float = Field(default=0.22, ge=0.0, le=1.0)
    left_or_center_bl_prob: float = Field(default=0.18, ge=0.0, le=1.0)
    blank_seal_column_prob: float = Field(default=0.30, ge=0.0, le=1.0)
    target_boilerplate_lines_min: int = Field(default=48, ge=10, le=200)
    target_boilerplate_lines_max: int = Field(default=105, ge=20, le=260)


def _format_party_lines(party: dict[str, Any] | None) -> list[str]:
    if not isinstance(party, dict):
        return []
    lines: list[str] = []
    if party.get("name"):
        lines.append(str(party["name"]))
    if party.get("addressLine"):
        lines.append(str(party["addressLine"]))
    loc_parts = [str(party[k]) for k in ("city", "state", "postalCode", "country") if party.get(k)]
    if loc_parts:
        lines.append(", ".join(loc_parts))
    contact = party.get("contactDetails")
    if isinstance(contact, dict):
        if contact.get("contactName"):
            lines.append(f"ATTN: {contact['contactName']}")
        for ph in contact.get("phoneNumbers") or []:
            lines.append(f"TEL: {ph}")
        for em in contact.get("emailAddresses") or []:
            lines.append(f"EMAIL: {em}")
    return lines


def _pick(rng: random.Random, pool: tuple[str, ...], fallback: str) -> str:
    return rng.choice(pool) if pool else fallback


def _pick_many(rng: random.Random, pool: tuple[str, ...], count: int, fallback: str) -> list[str]:
    if not pool:
        return [fallback] * count
    return [rng.choice(pool) for _ in range(count)]


def _fmt_measure(m: dict[str, Any] | None, rng: random.Random) -> str:
    if not isinstance(m, dict) or m.get("value") is None:
        return ""
    val = float(m["value"])
    unit = _pick(rng, _UNIT_DISPLAY.get(str(m.get("unit", "")), ("KGS",)), "KGS")
    if abs(val - round(val)) < 1e-6:
        s = f"{round(val):,}"
    else:
        s = f"{val:,.3f}".rstrip("0").rstrip(".")
    return f"{s} {unit}"


def _build_cargo_columns_and_rows(
    *,
    target: dict[str, Any],
    rng: random.Random,
    archetype: str,
    x_left: float,
    x_right: float,
) -> tuple[tuple[OcrTableColumnSpec, ...], tuple[tuple[str, ...], ...], list[dict[str, Any]]]:
    """Build permuted 4-6 column cargo table + overflow containers for rider pages."""

    containers = list(target.get("containerInformation") or [])
    goods_list = list(target.get("goodsItemDetails") or [])
    width = x_right - x_left

    # Split containers to page-2 rider on multipage_rider_5plus or >= 4 containers.
    page1_ctrs = containers
    rider_ctrs: list[dict[str, Any]] = []
    if len(containers) >= 4 or (archetype == "multipage_rider_5plus" and len(containers) >= 2):
        keep = 2 if len(containers) >= 4 else 1
        page1_ctrs = containers[:keep]
        rider_ctrs = containers[keep:]

    # Choose column archetype (randomized order & count, 4-6 columns!)
    col_variant = rng.choice(["std_5col", "seal_beside_wt_6col", "compact_4col", "goods_left_5col"])
    if archetype == "blank_seal_numeric_table":
        col_variant = "seal_beside_wt_6col"
    elif archetype == "breakbulk_zero_container" or not containers:
        col_variant = "compact_4col"

    if col_variant == "seal_beside_wt_6col":
        specs_raw = [
            ("marks", "MARKS & NOS.", 0.14, "left"),
            ("ctr", "CONTAINER NO.", 0.16, "left"),
            ("pkgs", "NO. OF PKGS", 0.10, "right"),
            ("goods", "DESCRIPTION OF PACKAGES AND GOODS", 0.30, "left"),
            ("seal", "SEAL NO.", 0.13, "left"),
            ("weight", "GROSS WT / MEAS.", 0.17, "right"),
        ]
    elif col_variant == "goods_left_5col":
        specs_raw = [
            ("ctr", "CONTAINER / SEAL", 0.19, "left"),
            ("goods", "DESCRIPTION OF GOODS", 0.37, "left"),
            ("pkgs", "PACKAGES", 0.14, "right"),
            ("weight", "GROSS WEIGHT", 0.16, "right"),
            ("vol", "MEASUREMENT", 0.14, "right"),
        ]
    elif col_variant == "compact_4col":
        specs_raw = [
            ("marks", "MARKS & NUMBERS", 0.18, "left"),
            ("pkgs", "PKGS", 0.14, "right"),
            ("goods", "DESCRIPTION OF GOODS", 0.44, "left"),
            ("weight", "GROSS WT / VOL", 0.24, "right"),
        ]
    else:
        specs_raw = [
            ("ctr", "CONTAINER & SEAL NO.", 0.22, "left"),
            ("pkgs", "NO. & KIND OF PKGS", 0.15, "left"),
            ("goods", "DESCRIPTION OF PACKAGES AND GOODS", 0.35, "left"),
            ("weight", "GROSS WEIGHT", 0.15, "right"),
            ("vol", "MEASUREMENT", 0.13, "right"),
        ]

    cols: list[OcrTableColumnSpec] = []
    cx = x_left
    for name, hdr, frac, align in specs_raw:
        cw = width * frac
        cols.append(
            OcrTableColumnSpec(
                name=name,
                header_text=hdr,
                x1=round(cx, 4),
                x2=round(min(x_right, cx + cw - 0.006), 4),
                align=align,  # type: ignore[arg-type]
            )
        )
        cx += cw

    # Build realistic rows mapping containers + goods into the chosen columns
    n_rows = max(len(page1_ctrs), len(goods_list), 1)
    rows: list[tuple[str, ...]] = []
    for r_i in range(n_rows):
        ctr = page1_ctrs[r_i] if r_i < len(page1_ctrs) else None
        g = goods_list[r_i] if r_i < len(goods_list) else None

        ctr_id = str(ctr["equipmentIdentifier"]) if ctr else ""
        size_lbl = (
            _pick(rng, _SIZE_DISPLAY.get(str(ctr.get("sizeCategory", "")), ("40'HC",)), "40'HC")
            if ctr
            else ""
        )
        seals = list(ctr.get("sealNumbers") or []) if ctr else []
        seal_str = ", ".join(str(s) for s in seals)

        pkg_parts = []
        if g:
            for p in g.get("numberAndTypeOfPackages") or []:
                qty = p.get("packageQuantity")
                cat = _PKG_DISPLAY.get(str(p.get("typeCategory", "")), "PACKAGES")
                if qty is not None:
                    pkg_parts.append(f"{qty} {cat}")
        pkg_str = ", ".join(pkg_parts)
        desc_str = str(g.get("description") or "") if g else ""
        hs_codes = list(g.get("harmonizedSystemCodes") or []) if g else []
        if hs_codes:
            desc_str = f"{desc_str} HS CODE: {', '.join(str(h) for h in hs_codes)}".strip()
        gw_str = _fmt_measure(g.get("grossWeight"), rng) if g else ""
        vol_str = _fmt_measure(g.get("volume"), rng) if g else ""

        row_cells: list[str] = []
        for col in cols:
            if col.name == "marks":
                if col_variant == "compact_4col" and ctr_id:
                    parts = [
                        p for p in (ctr_id, size_lbl, f"SEAL:{seal_str}" if seal_str else "") if p
                    ]
                    row_cells.append(" / ".join(parts))
                else:
                    row_cells.append(
                        "N/M" if r_i == 0 else (f"LOT {r_i + 1}" if rng.random() < 0.5 else "")
                    )
            elif col.name == "ctr":
                if col_variant == "seal_beside_wt_6col":
                    row_cells.append(f"{ctr_id} {size_lbl}".strip())
                else:
                    parts = [
                        p for p in (ctr_id, size_lbl, f"SEAL: {seal_str}" if seal_str else "") if p
                    ]
                    row_cells.append(" / ".join(parts))
            elif col.name == "seal":
                # Keep blank when container has no seals (next to numeric distractors).
                row_cells.append(seal_str if seal_str else "")
            elif col.name == "pkgs":
                row_cells.append(pkg_str)
            elif col.name == "goods":
                row_cells.append(desc_str)
            elif col.name == "weight":
                if col_variant in {"seal_beside_wt_6col", "compact_4col"}:
                    row_cells.append(" / ".join(p for p in (gw_str, vol_str) if p))
                else:
                    row_cells.append(gw_str)
            elif col.name == "vol":
                row_cells.append(vol_str)
            else:
                row_cells.append("")
        rows.append(tuple(row_cells))

    if rider_ctrs:
        # Add realistic continuation notice in goods column
        cont_row = [
            "*** CONTINUED ON ATTACHED RIDER PAGE ***" if col.name == "goods" else ""
            for col in cols
        ]
        rows.append(tuple(cont_row))

    return tuple(cols), tuple(rows), rider_ctrs


def generate_parametric_sample(
    *,
    target: dict[str, Any],
    document_id: str,
    boilerplate_bank: BoilerplateBank,
    config: ParametricBlueprintConfig,
    archetype: str | None = None,
    ocr_noise_policy: PaddleOcrBoxNoisePolicy | None = None,
    jitter_policy: PaddleLayoutJitterPolicy | None = None,
) -> dict[str, Any]:
    """Generate a Gate-0-verified synthetic B/L directly from the parametric grid grammar."""

    rng = random.Random(f"parametric_bl_v1:{config.seed}:{document_id}")
    chosen_arch = archetype or rng.choice(ARCHETYPES)
    clean_target = copy.deepcopy(target)
    if "documentPatch" in clean_target:
        clean_target = clean_target["documentPatch"]

    # Adjust archetype cleanly if target has 0 containers or >= 4 containers.
    ctrs = clean_target.get("containerInformation") or []
    if not ctrs and chosen_arch == "multipage_rider_5plus":
        chosen_arch = "breakbulk_zero_container"

    margin_l = rng.uniform(0.028, 0.068)
    margin_r = rng.uniform(0.935, 0.974)
    mid_x = rng.uniform(0.465, 0.555)
    # Calibrate base_h directly to real-train median box_h_p50 = 0.0095!
    base_h = rng.uniform(0.0086, 0.0112)
    uncued = chosen_arch == "grid_2x2_uncued_parties" or rng.random() < config.uncued_party_prob

    p0_zones: list[OcrZoneSpec] = []

    # 1. Title + B/L Number Header (including left/center B/L variants!)
    bl_num = str(clean_target.get("billOfLadingNumber") or "")
    neg = str(clean_target.get("negotiability") or "non_negotiable")
    title_str = (
        "SEA WAYBILL - NON-NEGOTIABLE"
        if neg == "non_negotiable" and rng.random() < 0.45
        else _pick(rng, boilerplate_bank.titles, "BILL OF LADING FOR COMBINED TRANSPORT")
    )
    bl_left_or_center = rng.random() < config.left_or_center_bl_prob
    if bl_left_or_center:
        p0_zones.append(
            OcrZoneSpec(
                zone_id="bl_header",
                zone_type="header_bl",
                x1=margin_l,
                y1=0.025,
                x2=mid_x - 0.01,
                y2=0.072,
                caption="B/L NO.:",
                inline_caption=True,
                line_height_norm=base_h * 1.15,
                lines=(bl_num, f"BOOKING REF: BK{rng.randint(1000000, 9999999)}"),
            )
        )
        p0_zones.append(
            OcrZoneSpec(
                zone_id="doc_title",
                zone_type="title",
                x1=mid_x + 0.01,
                y1=0.025,
                x2=margin_r,
                y2=0.072,
                line_height_norm=base_h * 1.32,
                lines=(title_str,),
            )
        )
    else:
        p0_zones.append(
            OcrZoneSpec(
                zone_id="doc_title",
                zone_type="title",
                x1=margin_l,
                y1=0.024,
                x2=mid_x + 0.05,
                y2=0.068,
                line_height_norm=base_h * 1.30,
                lines=(title_str,),
            )
        )
        p0_zones.append(
            OcrZoneSpec(
                zone_id="bl_header",
                zone_type="header_bl",
                x1=mid_x + 0.08,
                y1=0.024,
                x2=margin_r,
                y2=0.085,
                caption="B/L NO.",
                inline_caption=rng.random() < 0.5,
                line_height_norm=base_h * 1.12,
                lines=(
                    bl_num,
                    f"EXPORT REF: REF-{rng.randint(100000, 999999)}",
                    _pick(rng, boilerplate_bank.stamps, "NON-NEGOTIABLE COPY"),
                ),
            )
        )

    # 1b. Realistic carrier mini-reference strip (adds x1 sub-column diversity & page-0 density).
    ref_x_starts = sorted(
        [round(margin_l + (margin_r - margin_l) * f, 4) for f in (0.52, 0.67, 0.81)]
    )
    if not bl_left_or_center:
        for r_idx, rx in enumerate(ref_x_starts):
            rx_end = ref_x_starts[r_idx + 1] - 0.008 if r_idx + 1 < len(ref_x_starts) else margin_r
            ref_lbl = rng.choice(
                ["BOOKING NO.", "SERVICE CONTRACT", "CARRIER REF", "FMC NO.", "EXPORT REF"]
            )
            p0_zones.append(
                OcrZoneSpec(
                    zone_id=f"mini_ref_{r_idx}",
                    zone_type="boilerplate",
                    x1=rx,
                    y1=0.068,
                    x2=round(rx_end, 4),
                    y2=0.092,
                    caption=ref_lbl,
                    line_height_norm=base_h * 0.82,
                    lines=(f"REF{rng.randint(10000, 99999)}",),
                )
            )

    # 2. Party Blocks (3 distinct topological arrangements!)
    parties = clean_target.get("parties") or {}
    shipper_lines = tuple(_format_party_lines(parties.get("shipper")))
    consignee_lines = tuple(_format_party_lines(parties.get("consignee")))
    notify_list = [p for p in (parties.get("notifyParties") or []) if isinstance(p, dict)]
    notify_lines_list: list[str] = []
    for n_item in notify_list:
        if n_item.get("sameAs") and not n_item.get("name"):
            notify_lines_list.append("SAME AS CONSIGNEE")
        else:
            notify_lines_list.extend(_format_party_lines(n_item))
    notify_lines = tuple(notify_lines_list)
    agent_lines = tuple(_format_party_lines(parties.get("deliveryAgent")))

    cap_ship = (
        None if uncued else _pick(rng, ("SHIPPER / EXPORTER", "SHIPPER", "2. EXPORTER"), "SHIPPER")
    )
    cap_cons = (
        None
        if uncued
        else _pick(
            rng,
            ("CONSIGNEE", "CONSIGNEE (NOT NEGOTIABLE UNLESS TO ORDER)", "3. CONSIGNEE"),
            "CONSIGNEE",
        )
    )
    cap_noti = (
        None
        if uncued
        else _pick(
            rng,
            ("NOTIFY PARTY", "4. NOTIFY ADDRESS", "NOTIFY PARTY (NO CLAIM SHALL ATTACH)"),
            "NOTIFY PARTY",
        )
    )
    cap_agent = (
        None
        if uncued
        else _pick(
            rng, ("FOR DELIVERY OF GOODS PLEASE APPLY TO:", "DELIVERY AGENT"), "DELIVERY AGENT"
        )
    )

    if chosen_arch == "grid_2x2_uncued_parties":
        # 2x2 grid: Shipper top-left, Consignee top-right, Notify mid-left, Agent/Clauses mid-right
        p0_zones.extend(
            [
                OcrZoneSpec(
                    zone_id="shipper",
                    zone_type="party_shipper",
                    x1=margin_l,
                    y1=0.080,
                    x2=mid_x - 0.015,
                    y2=0.175,
                    caption=cap_ship,
                    line_height_norm=base_h,
                    lines=shipper_lines,
                ),
                OcrZoneSpec(
                    zone_id="consignee",
                    zone_type="party_consignee",
                    x1=mid_x + 0.015,
                    y1=0.080,
                    x2=margin_r,
                    y2=0.175,
                    caption=cap_cons,
                    line_height_norm=base_h,
                    lines=consignee_lines,
                ),
                OcrZoneSpec(
                    zone_id="notify",
                    zone_type="party_notify",
                    x1=margin_l,
                    y1=0.180,
                    x2=mid_x - 0.015,
                    y2=0.275,
                    caption=cap_noti,
                    line_height_norm=base_h,
                    lines=notify_lines or ("SAME AS CONSIGNEE",),
                ),
                OcrZoneSpec(
                    zone_id="upper_right_box",
                    zone_type="party_delivery_agent" if agent_lines else "legal_clause",
                    x1=mid_x + 0.015,
                    y1=0.180,
                    x2=margin_r,
                    y2=0.275,
                    caption=cap_agent if agent_lines else "EXPORT INSTRUCTIONS / CLAUSES",
                    line_height_norm=base_h * 0.92,
                    lines=agent_lines
                    or tuple(
                        _pick_many(
                            rng,
                            boilerplate_bank.legal_clauses,
                            5,
                            "RECEIVED BY THE CARRIER IN APPARENT GOOD ORDER",
                        )
                    ),
                ),
            ]
        )
        route_y1 = 0.282
    else:
        # Classic 2-col: parties stacked on left, legal + refs + agent on right.
        p0_zones.extend(
            [
                OcrZoneSpec(
                    zone_id="shipper",
                    zone_type="party_shipper",
                    x1=margin_l,
                    y1=0.075,
                    x2=mid_x - 0.015,
                    y2=0.155,
                    caption=cap_ship,
                    line_height_norm=base_h,
                    lines=shipper_lines,
                ),
                OcrZoneSpec(
                    zone_id="consignee",
                    zone_type="party_consignee",
                    x1=margin_l,
                    y1=0.160,
                    x2=mid_x - 0.015,
                    y2=0.238,
                    caption=cap_cons,
                    line_height_norm=base_h,
                    lines=consignee_lines,
                ),
                OcrZoneSpec(
                    zone_id="notify",
                    zone_type="party_notify",
                    x1=margin_l,
                    y1=0.243,
                    x2=mid_x - 0.015,
                    y2=0.315,
                    caption=cap_noti,
                    line_height_norm=base_h,
                    lines=notify_lines or ("SAME AS CONSIGNEE",),
                ),
                OcrZoneSpec(
                    zone_id="right_legal_block",
                    zone_type="legal_clause",
                    x1=mid_x + 0.015,
                    y1=0.092,
                    x2=margin_r,
                    y2=0.228,
                    line_height_norm=base_h * 0.85,
                    lines=tuple(
                        _pick_many(
                            rng,
                            boilerplate_bank.legal_clauses,
                            rng.randint(6, 10),
                            "RECEIVED BY THE CARRIER IN APPARENT GOOD ORDER AND CONDITION",
                        )
                    ),
                ),
                OcrZoneSpec(
                    zone_id="right_agent_or_refs",
                    zone_type="party_delivery_agent" if agent_lines else "boilerplate",
                    x1=mid_x + 0.015,
                    y1=0.234,
                    x2=margin_r,
                    y2=0.315,
                    caption=cap_agent if agent_lines else "ROUTING & FORWARDING REFERENCES",
                    line_height_norm=base_h * 0.90,
                    lines=agent_lines
                    or tuple(
                        _pick_many(
                            rng,
                            boilerplate_bank.freight_distractors
                            + boilerplate_bank.misc_boilerplate,
                            4,
                            "CY/CY - SHIPPER'S LOAD, STOW AND COUNT",
                        )
                    ),
                ),
            ]
        )
        route_y1 = 0.320

    # 3. Routing & Vessel Grid (2x3 or 3x2 grid)
    route = clean_target.get("route") or {}
    transport = clean_target.get("transport") or {}
    route_items: list[tuple[str, str]] = [
        (
            "OCEAN VESSEL / VOYAGE",
            f"{transport.get('vesselName') or ''} {transport.get('voyageNumber') or ''}".strip(),
        ),
        ("PORT OF LOADING", str((route.get("portOfLoading") or {}).get("name") or "")),
        ("PORT OF DISCHARGE", str((route.get("portOfDischarge") or {}).get("name") or "")),
        ("PLACE OF RECEIPT", str((route.get("placeOfReceipt") or {}).get("name") or "")),
        ("PLACE OF DELIVERY", str((route.get("placeOfDelivery") or {}).get("name") or "")),
        ("SERVICE / MOVEMENT", _pick(rng, boilerplate_bank.freight_distractors, "CY/CY FCL/FCL")),
    ]
    n_rcols = 3 if rng.random() < 0.6 else 2
    col_w = (margin_r - margin_l) / n_rcols
    row_h = 0.038
    for idx, (rcap, rval) in enumerate(route_items):
        rr, cc = divmod(idx, n_rcols)
        rx1 = margin_l + cc * col_w
        rx2 = rx1 + col_w - 0.008
        ry1 = route_y1 + rr * row_h
        p0_zones.append(
            OcrZoneSpec(
                zone_id=f"route_{idx}",
                zone_type="route_cell",
                x1=round(rx1, 4),
                y1=round(ry1, 4),
                x2=round(min(margin_r, rx2), 4),
                y2=round(ry1 + row_h - 0.004, 4),
                caption=rcap,
                line_height_norm=base_h * 0.94,
                lines=(rval,) if rval else ("",),
            )
        )

    cargo_y1 = route_y1 + ((len(route_items) + n_rcols - 1) // n_rcols) * row_h + 0.008
    # Full-width particulars banner
    p0_zones.append(
        OcrZoneSpec(
            zone_id="particulars_banner",
            zone_type="boilerplate",
            x1=margin_l,
            y1=round(cargo_y1, 4),
            x2=margin_r,
            y2=round(cargo_y1 + 0.018, 4),
            line_height_norm=base_h * 0.88,
            lines=("PARTICULARS FURNISHED BY SHIPPER - NOT CHECKED BY CARRIER",),
        )
    )
    cargo_y1 += 0.020
    cargo_y2 = 0.725 if chosen_arch != "compact_forwarder_hbl" else 0.760

    # 4. Cargo & Container Table Zone
    cols, rows, rider_ctrs = _build_cargo_columns_and_rows(
        target=clean_target,
        rng=rng,
        archetype=chosen_arch,
        x_left=margin_l,
        x_right=margin_r,
    )
    p0_zones.append(
        OcrZoneSpec(
            zone_id="cargo_table",
            zone_type="cargo_table",
            x1=round(margin_l, 4),
            y1=round(cargo_y1, 4),
            x2=round(margin_r, 4),
            y2=round(cargo_y2, 4),
            line_height_norm=base_h,
            columns=cols,
            table_rows=rows,
        )
    )

    # 5. Footer: freight distractor table (left) + issue/on-board dates (right) + legal bottom.
    freight_cols = (
        OcrTableColumnSpec(
            name="chg",
            header_text="FREIGHT & CHARGES",
            x1=round(margin_l, 4),
            x2=round(margin_l + 0.24, 4),
        ),
        OcrTableColumnSpec(
            name="basis",
            header_text="BASIS",
            x1=round(margin_l + 0.25, 4),
            x2=round(margin_l + 0.34, 4),
            align="right",
        ),
        OcrTableColumnSpec(
            name="prepaid",
            header_text="PREPAID",
            x1=round(margin_l + 0.35, 4),
            x2=round(mid_x - 0.01, 4),
            align="right",
        ),
    )
    freight_rows = tuple(
        (
            _pick(rng, boilerplate_bank.freight_distractors, "OCEAN FREIGHT"),
            rng.choice(["PER CTR", "LUMP SUM", "W/M"]),
            rng.choice(["PREPAID", "AS ARRANGED", "COLLECT"]),
        )
        for _ in range(rng.randint(3, 5))
    )
    p0_zones.append(
        OcrZoneSpec(
            zone_id="freight_distractor_table",
            zone_type="freight_distractor",
            x1=round(margin_l, 4),
            y1=round(cargo_y2 + 0.008, 4),
            x2=round(mid_x - 0.01, 4),
            y2=0.875,
            line_height_norm=base_h * 0.86,
            columns=freight_cols,
            table_rows=freight_rows,
        )
    )

    footer_lines: list[str] = []
    if clean_target.get("shippedOnBoardDate"):
        footer_lines.append(f"SHIPPED ON BOARD DATE: {clean_target['shippedOnBoardDate']}")
    if isinstance(clean_target.get("placeOfIssue"), dict) and clean_target["placeOfIssue"].get(
        "name"
    ):
        footer_lines.append(f"PLACE OF ISSUE: {clean_target['placeOfIssue']['name']}")
    if clean_target.get("issueDate"):
        footer_lines.append(f"DATE OF ISSUE: {clean_target['issueDate']}")
    footer_lines.extend(
        _pick_many(rng, boilerplate_bank.legal_clauses, 3, "SIGNED AS AGENT FOR THE CARRIER")
    )
    p0_zones.append(
        OcrZoneSpec(
            zone_id="footer_issue",
            zone_type="footer_issue",
            x1=round(mid_x + 0.01, 4),
            y1=round(cargo_y2 + 0.008, 4),
            x2=round(margin_r, 4),
            y2=0.875,
            caption="PLACE AND DATE OF ISSUE / SIGNATURE",
            line_height_norm=base_h * 0.90,
            lines=tuple(footer_lines),
        )
    )

    # Bottom legal boilerplate band to match real 82-92% non-target density
    p0_zones.append(
        OcrZoneSpec(
            zone_id="bottom_legal_clauses",
            zone_type="legal_clause",
            x1=round(margin_l, 4),
            y1=0.880,
            x2=round(margin_r, 4),
            y2=0.968,
            line_height_norm=base_h * 0.80,
            lines=tuple(
                _pick_many(
                    rng,
                    boilerplate_bank.legal_clauses + boilerplate_bank.misc_boilerplate,
                    rng.randint(5, 8),
                    "IN WITNESS WHEREOF THE CARRIER HAS SIGNED THIS BILL OF LADING",
                )
            ),
        )
    )

    pages: list[OcrPageSpec] = [OcrPageSpec(page_index=0, zones=tuple(p0_zones))]

    # 6. Multi-page Attachment / Rider Page(s) — matching real 68.2% multi-page B/L distribution!
    want_page2 = bool(rider_ctrs) or (
        chosen_arch != "compact_forwarder_hbl" and rng.random() < 0.55
    )
    if want_page2:
        p1_zones: list[OcrZoneSpec] = [
            OcrZoneSpec(
                zone_id="p1_header",
                zone_type="header_bl",
                x1=round(margin_l, 4),
                y1=0.030,
                x2=round(margin_r, 4),
                y2=0.085,
                line_height_norm=base_h * 1.05,
                lines=(
                    f"ATTACHED RIDER SHEET - B/L NO.: {bl_num}",
                    f"PAGE 2 OF 2  |  VESSEL: {transport.get('vesselName') or ''}",
                ),
            )
        ]
        if rider_ctrs:
            rcols = (
                OcrTableColumnSpec(
                    name="ctr",
                    header_text="CONTAINER NO.",
                    x1=round(margin_l, 4),
                    x2=round(margin_l + 0.22, 4),
                ),
                OcrTableColumnSpec(
                    name="type",
                    header_text="SIZE/TYPE",
                    x1=round(margin_l + 0.23, 4),
                    x2=round(margin_l + 0.38, 4),
                ),
                OcrTableColumnSpec(
                    name="seal",
                    header_text="SEAL NO.",
                    x1=round(margin_l + 0.39, 4),
                    x2=round(margin_l + 0.58, 4),
                ),
                OcrTableColumnSpec(
                    name="remarks",
                    header_text="CARGO / REMARKS",
                    x1=round(margin_l + 0.59, 4),
                    x2=round(margin_r, 4),
                ),
            )
            rrows = tuple(
                (
                    str(c["equipmentIdentifier"]),
                    _pick(
                        rng, _SIZE_DISPLAY.get(str(c.get("sizeCategory", "")), ("40'HC",)), "40'HC"
                    ),
                    ", ".join(str(s) for s in (c.get("sealNumbers") or [])),
                    "SHIPPER'S LOAD, STOW AND COUNT",
                )
                for c in rider_ctrs
            )
            p1_zones.append(
                OcrZoneSpec(
                    zone_id="p1_container_rider",
                    zone_type="container_rider",
                    x1=round(margin_l, 4),
                    y1=0.105,
                    x2=round(margin_r, 4),
                    y2=0.580,
                    line_height_norm=base_h,
                    columns=rcols,
                    table_rows=rrows,
                )
            )
            clause_y1 = 0.600
        else:
            clause_y1 = 0.110

        # Standard carrier Terms & Conditions continuation page (very common on real 2-page B/Ls!)
        p1_zones.append(
            OcrZoneSpec(
                zone_id="p1_terms_left",
                zone_type="legal_clause",
                x1=round(margin_l, 4),
                y1=clause_y1,
                x2=round(mid_x - 0.015, 4),
                y2=0.920,
                caption="STANDARD TERMS AND CONDITIONS OF CARRIAGE",
                line_height_norm=base_h * 0.82,
                lines=tuple(
                    _pick_many(
                        rng,
                        boilerplate_bank.legal_clauses + boilerplate_bank.misc_boilerplate,
                        rng.randint(14, 24),
                        "THE CARRIER SHALL NOT BE LIABLE FOR CONSEQUENTIAL LOSS OR DELAY",
                    )
                ),
            )
        )
        p1_zones.append(
            OcrZoneSpec(
                zone_id="p1_terms_right",
                zone_type="legal_clause",
                x1=round(mid_x + 0.015, 4),
                y1=clause_y1,
                x2=round(margin_r, 4),
                y2=0.920,
                line_height_norm=base_h * 0.82,
                lines=tuple(
                    _pick_many(
                        rng,
                        boilerplate_bank.legal_clauses + boilerplate_bank.freight_distractors,
                        rng.randint(14, 24),
                        "FREIGHT AND CHARGES PAYABLE IN FULL WITHOUT DEDUCTION",
                    )
                ),
            )
        )
        pages.append(OcrPageSpec(page_index=1, zones=tuple(p1_zones)))

    blueprint = OcrLayoutBlueprint(
        archetype=chosen_arch,
        generator="parametric_grammar_v1",
        document_id=document_id,
        pages=tuple(pages),
    )
    return realize_blueprint(
        blueprint,
        target=clean_target,
        ocr_noise_policy=ocr_noise_policy,
        jitter_policy=jitter_policy,
    )
