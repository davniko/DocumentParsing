"""Deterministic 2ms Pre-Render R35 Fact-Conservation, Consistency & Policy Auditor.

Audits any `ClerkExecutionPlan` against `(BlankFormSummary, R35Target)` BEFORE PDF rasterization
or OCR. Serves two roles:
  1. Runtime self-repair gate (`dspy.Refine` / bounded retry) catching missing or hallucinated facts.
  2. Rich textual diagnostic feedback channel for DSPy `GEPA` reflective instruction evolution.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from document_ocr.synthesis.direct_layout.r35_llm_linguistics import _FORBIDDEN_BRAND_PATTERNS
from document_ocr.synthesis.flow_v8.clerk_v2.schema import (
    AuditIssue,
    AuditReport,
    BlankFormSummary,
    ClerkExecutionPlan,
    ClerkPersona,
)
from document_ocr.synthesis.flow_v8.evidence_gate import (
    _BOOKING_CUE_RE,
    _COUNTRY_ALIAS_PATTERNS,
    _COUNTRY_CODES,
    _EXPLICIT_SEAL_SCAN_RE,
    _HANDOVER_TOKEN_PATTERNS,
    _ISSUE_DATE_CUE_RE,
    _LOAD_MODE_PATTERNS,
    _NET_WT_CUE_RE,
    _ORIG_BRACKET_RE,
    _ORIG_CAPTION_RE,
    _ORIG_CELL,
    _ORIG_INLINE,
    _PKG_FAMILY_WITNESS_RE,
    _PKG_MATERIAL_WITNESS_RE,
    _POD_CAPTION_RE,
    _POL_CAPTION_RE,
    _SOB_CUE_RE,
    _UNIT_REGEX,
    _count_surface,
    _declared_counts,
    _infer_explicit_pid_types,
    _line_has_exact_measure,
    _size_type_witness_in_text,
)
from document_ocr.synthesis.vector_pdf.renderer import is_winansi_encodable

_NO_DOT_COLON_RE = re.compile(r"\bNO\.:", re.IGNORECASE)
_SCHEMA_JARGON_RE = re.compile(
    r"\b(?:ORIGIN\s+HANDOVER|DESTINATION\s+HANDOVER|SPLIT\s+GOODS|STANDARD\s+HEIGHT|"
    r"GENERAL\s+PURPOSE|FULL\s+CONTAINER\s+LOAD|LESS\s+THAN\s+CONTAINER\s+LOAD|"
    r"IMPORTER/EXPORTER\s+REGISTRATION|PAYMENT\s+ARRANGEMENT|PACKAGE\s+FAMILY|"
    r"SEALING\s+PARTY|HIGH\s+DANGER|MEDIUM\s+DANGER|LOW\s+DANGER)\b",
    re.IGNORECASE,
)
_TO_ORDER_RE = re.compile(r"\bTO\s+(?:THE\s+)?ORDER\b", re.IGNORECASE)
_SURRENDER_ORIG_RE = re.compile(
    r"\b(?:SURRENDER\s+(?:ONE|1)\s+ORIGINAL|UPON\s+SURRENDER\s+OF\s+(?:ONE|THE)\s+ORIGINAL)\b",
    re.IGNORECASE,
)
_PREPAID_RE = re.compile(r"\b(?:FREIGHT\s+)?PREPAID\b", re.IGNORECASE)
_COLLECT_RE = re.compile(r"\b(?:FREIGHT\s+)?COLLECT\b", re.IGNORECASE)

# Explicit package material words that MUST NOT be injected when R35 `packageMaterial` is null
_MATERIAL_WORD_RE: dict[str, re.Pattern[str]] = {
    "WOOD": re.compile(r"\b(?:WOODEN|WOOD|TIMBER)\s+(?:PALLET|BOX|BOXES|CRATE|CRATES|CASE|CASES|DRUM|DRUMS)\b", re.I),
    "PLASTIC": re.compile(r"\b(?:PLASTIC|HDPE|POLYETHYLENE)\s+(?:DRUM|DRUMS|BAG|BAGS|PALLET|PALLETS|PAIL|PAILS|JERRICAN|JERRICANS|CAN|CANS|TANK|IBC)\b", re.I),
    "STEEL": re.compile(r"\b(?:STEEL|IRON)\s+(?:DRUM|DRUMS|COIL|CRATE|CRATES|CASE|CASES|BOX|BOXES|CYLINDER|CYLINDERS)\b", re.I),
    "METAL": re.compile(r"\bMETAL\s+(?:DRUM|DRUMS|BOX|BOXES|CASE|CASES|CAN|CANS|CRATE|CRATES)\b", re.I),
    "PAPER": re.compile(r"\b(?:PAPER|KRAFT)\s+(?:BAG|BAGS|SACK|SACKS|DRUM|DRUMS|ROLL|ROLLS)\b", re.I),
    "CARDBOARD": re.compile(r"\b(?:CARDBOARD|CORRUGATED)\s+(?:BOX|BOXES|CARTON|CARTONS|CASE|CASES)\b", re.I),
    "FIBREBOARD": re.compile(r"\bFIBRE?BOARD\s+(?:BOX|BOXES|CARTON|CARTONS|DRUM|DRUMS)\b", re.I),
    "PLYWOOD": re.compile(r"\bPLYWOOD\s+(?:CASE|CASES|BOX|BOXES|CRATE|CRATES|PALLET|PALLETS)\b", re.I),
    "TEXTILE": re.compile(r"\b(?:WOVEN|JUTE|TEXTILE|POLYPROPYLENE)\s+(?:BAG|BAGS|SACK|SACKS)\b", re.I),
    "GLASS": re.compile(r"\bGLASS\s+(?:BOTTLE|BOTTLES|CARBOY|JAR|JARS)\b", re.I),
}

# Explicit sealingParty attributions that MUST NOT be invented when `sealingParty` is null
_SEALING_PARTY_RE = re.compile(
    r"\b(?:CARRIER|SHIPPER|LINE|CUSTOMS|AGENT|TERMINAL|VETERINARY|INSPECTION)\s+SEAL\b",
    re.IGNORECASE,
)

# Physical UN/EDIFACT SG14 HAN phrases that MUST NOT be invented when `handlingInstructions` is null
_HANDLING_INSTR_RE = re.compile(
    r"\b(?:HANDLE\s+WITH\s+CARE|FRAGILE|NON[\s-]?STACKABLE|DO\s+NOT\s+STACK|KEEP\s+DRY|"
    r"NO\s+HOOKS|STOW\s+(?:ON|UNDER)\s+DECK|KEEP\s+AWAY\s+FROM\s+HEAT|THIS\s+SIDE\s+UP)\b",
    re.IGNORECASE,
)

# Package family canonical stem matchers
_PKG_FAMILY_STEMS: dict[str, tuple[str, ...]] = {
    "PACKAGE": ("PACKAGE", "PKG", "PKGS", "PACK", "COLLI", "COLLIE"),
    "PALLET": ("PALLET", "PLT", "PLTS"),
    "CARTON": ("CARTON", "CTN", "CTNS"),
    "BAG": ("BAG", "BAGS", "BG", "BGS"),
    "DRUM": ("DRUM", "DRUMS", "DRM", "DRMS"),
    "PIECE": ("PIECE", "PIECES", "PCS", "PC"),
    "BOX": ("BOX", "BOXES", "BX", "BXS"),
    "ROLL": ("ROLL", "ROLLS", "RL", "RLS"),
    "BUNDLE": ("BUNDLE", "BUNDLES", "BDL", "BDLS"),
    "UNIT": ("UNIT", "UNITS", "UNT", "UNTS"),
    "UNPACKAGED": ("UNPACKAGED", "LOOSE", "UNPACKED"),
    "CASE": ("CASE", "CASES", "CS", "CSE"),
    "INTERMEDIATE_BULK_CONTAINER": ("IBC", "IBCS", "INTERMEDIATE BULK", "TOTE"),
    "BALE": ("BALE", "BALES", "BL", "BLS"),
    "BULK": ("BULK",),
    "VEHICLE": ("VEHICLE", "VEHICLES", "CAR", "TRUCK", "AUTO", "UNIT"),
    "REEL": ("REEL", "REELS", "SPOOL", "SPOOLS"),
    "CRATE": ("CRATE", "CRATES", "CRT", "CRTS"),
    "LOT": ("LOT", "LOTS"),
    "SET": ("SET", "SETS"),
    "FLEXITANK": ("FLEXITANK", "FLEXI TANK", "FLEXI-TANK"),
    "FLEXIBAG": ("FLEXIBAG", "FLEXI BAG", "FLEXI-BAG"),
    "COIL": ("COIL", "COILS"),
    "SKID": ("SKID", "SKIDS"),
    "SACK": ("SACK", "SACKS"),
    "SLAB": ("SLAB", "SLABS"),
    "BLOCK": ("BLOCK", "BLOCKS"),
    "OCTABIN": ("OCTABIN", "OCTABINS"),
    "BIN": ("BIN", "BINS"),
    "RACK": ("RACK", "RACKS"),
    "TANK": ("TANK", "TANKS", "ISO TANK"),
    "BARREL": ("BARREL", "BARRELS", "BBL"),
    "BOTTLE": ("BOTTLE", "BOTTLES"),
    "BUCKET": ("BUCKET", "BUCKETS", "PAIL", "PAILS"),
    "CAN": ("CAN", "CANS"),
    "CASK": ("CASK", "CASKS"),
    "CYLINDER": ("CYLINDER", "CYLINDERS", "CYL"),
    "INGOT": ("INGOT", "INGOTS"),
    "JERRICAN": ("JERRICAN", "JERRICANS", "JERRYCAN", "JERRYCANS"),
    "PARCEL": ("PARCEL", "PARCELS"),
    "SHEET": ("SHEET", "SHEETS"),
    "TRAY": ("TRAY", "TRAYS"),
    "TUBE": ("TUBE", "TUBES"),
}

_MONTH_ABBRS: tuple[str, ...] = (
    "", "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC",
)
_MONTH_FULL: tuple[str, ...] = (
    "", "JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE",
    "JULY", "AUGUST", "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER",
)


def _norm_alnum(text: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "", text.upper())


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text.upper()).strip()


def _date_present(iso_date: str, corpus_upper: str) -> bool:
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", iso_date.strip())
    if not m:
        return iso_date.upper() in corpus_upper
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (1 <= mo <= 12 and 1 <= d <= 31):
        return iso_date.upper() in corpus_upper
    yy = f"{y % 100:02d}"
    mon = _MONTH_ABBRS[mo]
    mon_full = _MONTH_FULL[mo]
    d_pad = f"{d:02d}"
    d_plain = str(d)
    mo_pad = f"{mo:02d}"
    candidates = (
        f"{y}-{mo_pad}-{d_pad}",
        f"{y}.{mo_pad}.{d_pad}",
        f"{y}/{mo_pad}/{d_pad}",
        f"{y}/{mo}/{d}",
        f"{d_pad}/{mo_pad}/{y}",
        f"{d_plain}/{mo}/{y}",
        f"{d_pad}/{mo_pad}/{yy}",
        f"{d_pad}.{mo_pad}.{y}",
        f"{d_plain}.{mo}.{y}",
        f"{d_pad}.{mo_pad}.{yy}",
        f"{d_pad}-{mo_pad}-{y}",
        f"{d_pad}-{mo_pad}-{yy}",
        f"{mo_pad}/{d_pad}/{y}",
        f"{mo}/{d_plain}/{y}",
        f"{mo_pad}-{d_pad}-{y}",
        f"{d_pad} {mon} {y}",
        f"{d_plain} {mon} {y}",
        f"{d_pad}.{mon}.{y}",
        f"{d_pad}-{mon}-{y}",
        f"{d_pad}-{mon}-{yy}",
        f"{d_plain}-{mon}-{yy}",
        f"{d_pad} {mon} {yy}",
        f"{d_plain} {mon} {yy}",
        f"{d_pad} {mon}. {y}",
        f"{mon} {d_pad}, {y}",
        f"{mon} {d_plain}, {y}",
        f"{mon}. {d_pad}, {y}",
        f"{mon}. {d_plain}, {y}",
        f"{mon} {d_pad} {y}",
        f"{mon} {d_plain} {y}",
        f"{mon}-{d_pad}-{y}",
        f"{d_pad} {mon_full} {y}",
        f"{d_plain} {mon_full} {y}",
        f"{d_pad}-{mon_full}-{y}",
        f"{mon_full} {d_pad}, {y}",
        f"{mon_full} {d_plain}, {y}",
        f"{mon_full} {d_pad} {y}",
        f"{d_pad}{mon}{y}",
        f"{d_pad}{mon}{yy}",
        f"{y}{mo_pad}{d_pad}",
    )
    compact = re.sub(r"\s+", " ", corpus_upper)
    return any(cand in compact for cand in candidates)


def _numeric_value_present(val: float, corpus: str) -> bool:
    """Check whether numeric `val` appears formatted as int or 1-3 decimal places (with/without commas)."""
    if not math.isfinite(val):
        return False
    # Match space-separated thousands (e.g. "14 250.500"), US ("14,250.50"), EU ("14.250,50"), and plain numbers
    space_nums = re.findall(r"\b\d{1,3}(?: \d{3})+(?:[.,]\d+)?\b", corpus)
    plain_nums = re.findall(r"\d[\d,.]*\d|\d", corpus)
    nums = space_nums + plain_nums
    for raw in nums:
        raw_nospace = raw.replace(" ", "")
        cleaned_candidates = []
        if "," in raw_nospace and "." in raw_nospace:
            if raw_nospace.rfind(",") > raw_nospace.rfind("."):
                cleaned_candidates.append(raw_nospace.replace(".", "").replace(",", "."))
            else:
                cleaned_candidates.append(raw_nospace.replace(",", ""))
        elif "," in raw_nospace:
            parts = raw_nospace.split(",")
            if len(parts[-1]) in (1, 2) and len(parts) == 2:
                cleaned_candidates.append(raw_nospace.replace(",", "."))
            cleaned_candidates.append(raw_nospace.replace(",", ""))
        else:
            cleaned_candidates.append(raw_nospace)
        for c in cleaned_candidates:
            try:
                parsed = float(c)
            except ValueError:
                continue
            if abs(parsed - val) <= max(0.05, 0.002 * abs(val)):
                return True
    return False


def _container_foot_length(size_cat: str) -> str:
    su = size_cat.upper()
    if "FORTY_FIVE" in su or "45" in su:
        return "45"
    if "FORTY" in su or "40" in su:
        return "40"
    if "TWENTY" in su or "20" in su:
        return "20"
    return ""


def extract_container_parts_from_target(
    container: Mapping[str, Any],
    plan: ClerkExecutionPlan,
    placement_qty: int | None = None,
    pkg_noun: str = "PKGS",
) -> tuple[str, str, tuple[str, ...], str, tuple[str, ...]]:
    """Extract lossless convention-matched container parts `(cid, size_type, seals, pkg_text, remarks)`.

    Shared by both single-line formatting (`format_container_row_from_target`) and multi-column
    rider/manifest cell rendering in `executor.py`.
    """
    conv = plan.clerk_convention
    cid = str(container.get("equipmentIdentifier") or "").strip().upper()
    size_cat = str(container.get("sizeCategory") or "")
    type_cat = str(container.get("typeCategory") or "")
    type_desc = str(container.get("typeDescription") or "")

    # Map size/type cleanly per locked convention — strictly compliant with Gate-0 `_size_type_witness_in_text`
    ft = _container_foot_length(size_cat)
    is_hc = "HIGH_CUBE" in size_cat or "HC" in size_cat or "HQ" in size_cat
    is_rt = "REFRIGERATED_AND_HEATED" in type_cat
    is_rf = (not is_rt) and ("REEFER" in type_cat or "REFRIG" in type_cat)
    is_ot = "OPEN_TOP" in type_cat
    is_pf = "PLATFORM_FIXED" in type_cat
    is_pc = "PLATFORM_COLLAPSIBLE" in type_cat
    is_fr = (not is_pf) and (not is_pc) and ("FLAT_RACK" in type_cat or "PLATFORM" in type_cat)
    is_tk = "TANK" in type_cat
    is_bk = "DRY_BULK" in type_cat
    is_vh = "VENTILATED" in type_cat
    is_hi = "INSULATED" in type_cat

    if type_desc:
        sz_str = type_desc
    elif ft:
        if is_rt:
            sz_str = f"{ft}'RT"
        elif is_rf:
            sz_str = f"{ft}'RH" if is_hc else f"{ft}'RF"
        elif is_ot:
            sz_str = f"{ft}'OT"
        elif is_pf:
            sz_str = f"{ft}'PF"
        elif is_pc:
            sz_str = f"{ft}'CFR"
        elif is_fr:
            sz_str = f"{ft}'FR"
        elif is_tk:
            sz_str = f"{ft}'TK"
        elif is_bk:
            sz_str = f"{ft}'BK"
        elif is_vh:
            sz_str = f"{ft}'VH"
        elif is_hi:
            sz_str = f"{ft}'HC HI" if is_hc else f"{ft}'HI"
        elif is_hc:
            sz_map = {
                "40HC": f"{ft}'HC",
                "40_HIGH_CUBE": f"{ft}' HIGH CUBE",
                "40FT_HC": f"{ft}'HC",
                "40_DRY_9_6": f"{ft}' DRY 9'6",
                "40GP_40HQ": f"{ft}HQ",
            }
            sz_str = sz_map.get(conv.container_size_style, f"{ft}'HC")
        else:
            sz_map_gp = {
                "40HC": f"{ft}'GP",
                "40_HIGH_CUBE": f"{ft}' STANDARD",
                "40FT_HC": f"{ft}'GP",
                "40_DRY_9_6": f"{ft}' DRY 8'6",
                "40GP_40HQ": f"{ft}GP",
            }
            sz_str = sz_map_gp.get(conv.container_size_style, f"{ft}'GP")
    else:
        sz_str = ""

    seal_strs: list[str] = []
    for sl in container.get("seals") or []:
        if not isinstance(sl, Mapping):
            continue
        sn = str(sl.get("sealNumber") or "").strip()
        sp = sl.get("sealingParty")
        if not sn:
            continue
        if sp:
            sp_lbl = str(sp).replace("_", " ").title().upper()
            seal_strs.append(f"{sp_lbl} SEAL {sn}")
        elif conv.seal_label_style == "SL_COLON":
            seal_strs.append(f"SL:{sn}")
        elif conv.seal_label_style == "SEAL_NO":
            seal_strs.append(f"SEAL NO {sn}")
        elif conv.seal_label_style == "SEAL_COLON":
            seal_strs.append(f"SEAL:{sn}")
        elif conv.seal_label_style == "SLASH_BARE":
            seal_strs.append(f"/ {sn}")
        else:
            seal_strs.append(sn)

    pkg_str = f"{placement_qty} {pkg_noun}" if placement_qty is not None else ""

    remarks: list[str] = []
    vgm = container.get("verifiedGrossMass")
    if isinstance(vgm, Mapping) and vgm.get("value") is not None:
        raw_u = str(vgm.get("unit") or "kilogram").lower()
        u_str = "LBS" if "pound" in raw_u or "lb" in raw_u else ("MT" if "tonne" in raw_u else "KGS")
        remarks.append(f"VGM {vgm['value']} {u_str}")

    temp = container.get("temperatureSetpoint")
    if isinstance(temp, Mapping) and temp.get("value") is not None:
        unit_s = "C" if "C" in str(temp.get("unit") or "C").upper() else "F"
        remarks.append(f"TEMP {temp['value']} DEG {unit_s}")

    return cid, sz_str, tuple(seal_strs), pkg_str, tuple(remarks)


def format_container_row_from_target(
    container: Mapping[str, Any],
    plan: ClerkExecutionPlan,
    placement_qty: int | None = None,
    pkg_noun: str = "PKGS",
) -> str:
    """Lossless deterministic container line formatter shared by Auditor and Vector Executor."""
    cid, sz_str, seal_strs, pkg_str, remarks = extract_container_parts_from_target(
        container,
        plan,
        placement_qty=placement_qty,
        pkg_noun=pkg_noun,
    )
    parts: list[str] = [cid]
    if sz_str:
        parts.append(sz_str)
    if seal_strs:
        parts.append(" ".join(seal_strs))
    if pkg_str:
        parts.append(pkg_str)
    parts.extend(remarks)
    return "  ".join(p for p in parts if p)


def collect_plan_rendered_lines(
    plan: ClerkExecutionPlan,
    r35_target: Mapping[str, Any] | None = None,
) -> list[str]:
    """Collect every text line that the Vector Executor will emit for `plan` (including equipment tables)."""
    lines: list[str] = []
    for ce in plan.cover_entries:
        lines.extend(ce.lines)
    containers = list((r35_target or {}).get("containerInformation") or [])
    placements: dict[str, int] = {}
    for g in (r35_target or {}).get("goodsItemDetails") or []:
        for pl in g.get("splitGoodsPlacement") or []:
            eid = str(pl.get("equipmentIdentifier") or "").upper()
            if eid and pl.get("packageQuantity") is not None:
                placements[eid] = int(pl["packageQuantity"])

    for blk in plan.cargo_blocks:
        if blk.layout_mode == "columnar_row":
            for cc in blk.column_cells:
                lines.extend(cc.lines)
        elif blk.layout_mode == "span_band":
            lines.extend(blk.span_lines)
        elif blk.layout_mode == "equipment_table" and blk.equipment_table is not None:
            et = blk.equipment_table
            if et.header_line:
                lines.append(et.header_line)
            idxs = et.container_indices or list(range(len(containers)))
            for ci in idxs:
                if 0 <= ci < len(containers):
                    c = containers[ci]
                    eid = str(c.get("equipmentIdentifier") or "").upper()
                    lines.append(format_container_row_from_target(c, plan, placements.get(eid)))
    lines.extend(plan.freight_plan.summary_lines)
    for row in plan.freight_plan.rows:
        lines.append(
            f"{row.charge_description} {row.basis} {row.rate:.2f} {row.qty:g} "
            f"{row.currency} {row.amount:.2f} {row.pay_mode}"
        )
    # Include rider containers if routed to rider
    if plan.rider_plan.rider_container_indices and containers:
        for ci in plan.rider_plan.rider_container_indices:
            if 0 <= ci < len(containers):
                c = containers[ci]
                eid = str(c.get("equipmentIdentifier") or "").upper()
                lines.append(format_container_row_from_target(c, plan, placements.get(eid)))
    lines.extend(plan.rider_plan.rider_extra_clauses)
    for st in plan.free_stamps:
        lines.append(st.text)
    return lines


def audit_clerk_plan(
    plan: ClerkExecutionPlan,
    blank_form: BlankFormSummary,
    r35_target: Mapping[str, Any],
    *,
    allow_real_brands: bool = False,
    private_terms: Sequence[str] | set[str] | None = None,
    persona: ClerkPersona | None = None,
) -> AuditReport:
    """Run deterministic 2ms pre-render audit of a `ClerkExecutionPlan` against R35 & policy rules."""
    issues: list[AuditIssue] = []

    def add_err(code: str, path: str, msg: str) -> None:
        issues.append(AuditIssue(code=code, severity="error", field_path=path, message=msg))

    def add_warn(code: str, path: str, msg: str) -> None:
        issues.append(AuditIssue(code=code, severity="warning", field_path=path, message=msg))

    # 1. Structural & Region Validity
    valid_rids = {r.region_id for r in blank_form.regions}
    seen_rids: set[str] = set()
    for ce in plan.cover_entries:
        if ce.region_id not in valid_rids:
            add_err(
                "INVALID_REGION_ID",
                f"cover_entries.{ce.region_id}",
                f"Region '{ce.region_id}' does not exist in BlankFormSummary.regions ({sorted(valid_rids)[:8]}).",
            )
        elif ce.region_id in seen_rids:
            add_err(
                "DUPLICATE_REGION_ID",
                f"cover_entries.{ce.region_id}",
                f"Region '{ce.region_id}' was assigned multiple times; emit each region_id at most once.",
            )
        seen_rids.add(ce.region_id)

    n_cols = max(1, len(blank_form.cargo_columns))
    col_hint_by_idx = {c.col_idx: c.role_hint for c in blank_form.cargo_columns}
    has_desc_col = any(h == "description" for h in col_hint_by_idx.values())
    has_numeric_col = any(
        h in ("gross_weight", "net_weight", "tare_weight", "measurement")
        for h in col_hint_by_idx.values()
    )
    _measure_cue_re = re.compile(
        r"(?:\d[\d.,]*\s*(?:KGS?|KG|MT|M\.?T\.?|TONS?|TONNES?|LBS?|CBM|M3|CFT|CU\.?\s*FT)|"
        r"\b(?:GROSS|NET|NETT|TARE|VGM|WEIGHT|WT\.?|MEAS(?:UREMENT)?|VOLUME|TOTAL|N/?A)\b)",
        re.IGNORECASE,
    )
    for bi, blk in enumerate(plan.cargo_blocks):
        if blk.layout_mode == "columnar_row":
            for cc in blk.column_cells:
                if cc.col_idx >= n_cols:
                    add_err(
                        "INVALID_COL_IDX",
                        f"cargo_blocks[{bi}].col_{cc.col_idx}",
                        f"col_idx={cc.col_idx} exceeds cover cargo_columns count ({n_cols}).",
                    )
                    continue
                chint = col_hint_by_idx.get(cc.col_idx, "")
                if (
                    not allow_real_brands
                    and has_desc_col
                    and has_numeric_col
                    and chint in ("gross_weight", "net_weight", "tare_weight", "measurement")
                ):
                    for ln in cc.lines:
                        alpha_words = re.findall(r"[A-Za-z]{3,}", ln)
                        if len(alpha_words) >= 4 and not _measure_cue_re.search(ln):
                            add_err(
                                "CARGO_COLUMN_ROLE_MISMATCH",
                                f"cargo_blocks[{bi}].col_{cc.col_idx}",
                                f"Narrative goods description '{ln[:48]}' was placed in numeric '{chint}' column {cc.col_idx} instead of the description column.",
                            )
                            break
        elif blk.layout_mode == "span_band" and blk.span_col_end is not None and blk.span_col_end >= n_cols:
            add_err(
                "INVALID_SPAN_COL",
                f"cargo_blocks[{bi}]",
                f"span_col_end={blk.span_col_end} exceeds cover cargo_columns count ({n_cols}).",
            )

    all_lines = collect_plan_rendered_lines(plan, r35_target)
    corpus_raw = "\n".join(all_lines)
    corpus_upper = corpus_raw.upper()
    corpus_alnum = _norm_alnum(corpus_raw)

    # 2. Hygiene, WinAnsi, Synthetic Tells, Real-Carrier & Private-Leak Firewall
    target_str = str(r35_target)
    bad_winansi = [
        ln
        for ln in all_lines
        if not is_winansi_encodable(ln)
        and (not allow_real_brands or any((not is_winansi_encodable(ch)) and ch not in target_str for ch in ln))
    ]
    if bad_winansi:
        add_err(
            "WINANSI_UNENCODABLE",
            "text_hygiene",
            f"{len(bad_winansi)} line(s) contain non-WinAnsi characters that would render as '?' in PDF.",
        )

    no_dot_hits = _NO_DOT_COLON_RE.findall(corpus_raw)
    if no_dot_hits:
        add_warn(
            "SYNTHETIC_NO_DOT_COLON_TELL",
            "text_hygiene",
            f"Found '{no_dot_hits[0]}' ({len(no_dot_hits)}x); real clerks rarely use 'NO.:'. Use 'NO.', 'NO:', or bare label.",
        )

    jargon_hits = _SCHEMA_JARGON_RE.findall(corpus_raw)
    if jargon_hits:
        add_err(
            "SCHEMA_JARGON_LEAK",
            "surface_realism",
            f"Raw JSON schema enum/key phrase '{jargon_hits[0]}' printed verbatim! "
            "Translate ALL schema enums into authentic maritime abbreviations "
            "(e.g. 'FCL CY/CY', '20'GP', '40'HC', 'IEC:', 'VAT:', 'TIN:', 'PG I/II/III') - NEVER copy raw schema names.",
        )

    if not allow_real_brands:
        for pat in _FORBIDDEN_BRAND_PATTERNS:
            m = pat.search(corpus_raw)
            if m:
                add_err(
                    "FORBIDDEN_REAL_BRAND",
                    "privacy_policy",
                    f"Real carrier/forwarder brand '{m.group(0)}' leaked into synthetic plan.",
                )
                break

    if private_terms:
        for term in private_terms:
            if len(term) >= 8 and term.upper() in corpus_upper:
                add_err(
                    "PRIVATE_ENTITY_LEAK",
                    "privacy_policy",
                    "Private real-document entity leaked into plan.",
                )
                break

    # 3. Complete R35 Fact Conservation Checks
    checks_total = 0
    checks_hit = 0

    def _require_alnum(val: Any, code: str, path: str, label: str) -> None:
        nonlocal checks_total, checks_hit
        if val is None or not str(val).strip():
            return
        checks_total += 1
        needle = _norm_alnum(str(val))
        if needle and needle in corpus_alnum:
            checks_hit += 1
        else:
            add_err(code, path, f"Mandatory R35 {label} '{val}' is missing from the ClerkExecutionPlan.")

    _require_alnum(r35_target.get("billOfLadingNumber"), "MISSING_BL_NUMBER", "billOfLadingNumber", "billOfLadingNumber")
    _require_alnum(r35_target.get("originalBillOfLadingNumber"), "MISSING_ORIG_BL", "originalBillOfLadingNumber", "originalBillOfLadingNumber")
    _require_alnum(r35_target.get("masterBillOfLadingNumber"), "MISSING_MASTER_BL", "masterBillOfLadingNumber", "masterBillOfLadingNumber")
    _require_alnum(r35_target.get("bookingNumber"), "MISSING_BOOKING_NO", "bookingNumber", "bookingNumber")

    # Booking cue + owned slot + nested-booking standalone check (Gate-0 v4 parity!)
    bl_norm_chk = _norm_alnum(str(r35_target.get("billOfLadingNumber") or ""))
    bk_norm_chk = _norm_alnum(str(r35_target.get("bookingNumber") or ""))
    reg_map_top = {r.region_id: r for r in blank_form.regions}
    if bk_norm_chk and len(bk_norm_chk) >= 4 and not allow_real_brands:
        checks_total += 1
        bk_box_hit = any(
            ce.lines
            and (r_obj := reg_map_top.get(ce.region_id)) is not None
            and (r_obj.semantic_role == "booking_ref" or bool(_BOOKING_CUE_RE.search(r_obj.caption or "")))
            and bk_norm_chk in _norm_alnum(" ".join(ce.lines))
            for ce in plan.cover_entries
        )
        bk_inline_hit = any(
            bool(_BOOKING_CUE_RE.search(ln))
            and bk_norm_chk in _norm_alnum(ln[_BOOKING_CUE_RE.search(ln).end() :])  # type: ignore[union-attr]
            for ln in all_lines
        )
        if bk_box_hit or bk_inline_hit:
            checks_hit += 1
        else:
            add_err(
                "MISSING_BOOKING_CUE",
                "bookingNumber",
                f"bookingNumber '{r35_target.get('bookingNumber')}' must appear inside a booking_ref box or on a line prefixed with 'BOOKING NO: {r35_target.get('bookingNumber')}'.",
            )
        if bl_norm_chk and bl_norm_chk != bk_norm_chk and bk_norm_chk in bl_norm_chk:
            checks_total += 1
            standalone_bk = any(
                bk_norm_chk in _norm_alnum(ln).replace(bl_norm_chk, "")
                for ln in all_lines
            )
            if standalone_bk:
                checks_hit += 1
            else:
                add_err(
                    "NESTED_BOOKING_NOT_STANDALONE",
                    "bookingNumber",
                    f"bookingNumber '{r35_target.get('bookingNumber')}' is nested inside B/L number; print it standalone as 'BOOKING NO: {r35_target.get('bookingNumber')}' on its own line.",
                )

    # Document type & negotiability policy
    doc_type = str(r35_target.get("documentType") or "BILL_OF_LADING")
    negotiability = str(r35_target.get("negotiability") or "").lower()
    if doc_type == "SEA_WAYBILL":
        if _TO_ORDER_RE.search(corpus_raw):
            add_err(
                "SWB_NEGOTIABILITY_LEAK",
                "documentType",
                "SEA_WAYBILL must NEVER contain 'TO ORDER' negotiability language.",
            )
        if _SURRENDER_ORIG_RE.search(corpus_raw):
            add_err(
                "SWB_SURRENDER_LEAK",
                "documentType",
                "SEA_WAYBILL must NEVER contain 'surrender one original' negotiable surrender phrasing.",
            )
    if negotiability == "negotiable":
        checks_total += 1
        if _TO_ORDER_RE.search(corpus_raw):
            checks_hit += 1
        else:
            add_err(
                "MISSING_NEGOTIABLE_ORDER",
                "negotiability",
                "Target has negotiability='NEGOTIABLE', so consignee must include 'TO ORDER' wording.",
            )

    # Transport
    transport = r35_target.get("transport") or {}
    if isinstance(transport, Mapping):
        _require_alnum(transport.get("vesselName"), "MISSING_VESSEL", "transport.vesselName", "vesselName")
        if not str(transport.get("vesselName") or "").strip() and not allow_real_brands:
            voy_norm_t = _norm_alnum(str(transport.get("voyageNumber") or ""))
            for ce in plan.cover_entries:
                r_obj = reg_map_top.get(ce.region_id)
                if r_obj is not None and r_obj.semantic_role in ("vessel_voyage", "vessel_only") and ce.lines:
                    val_n = _norm_alnum(" ".join(ce.lines))
                    if val_n and val_n != voy_norm_t:
                        add_err(
                            "UNAUTHORIZED_VESSEL_NAME",
                            "transport.vesselName",
                            "transport.vesselName is null; leave vessel_only/vessel_voyage box empty (do not invent a vessel name).",
                        )
                        break
        _require_alnum(transport.get("voyageNumber"), "MISSING_VOYAGE", "transport.voyageNumber", "voyageNumber")
        _require_alnum(transport.get("vesselImoNumber"), "MISSING_IMO", "transport.vesselImoNumber", "vesselImoNumber")
        _require_alnum(transport.get("carrierCode"), "MISSING_SCAC", "transport.carrierCode", "carrierCode")
        scac_val = str(transport.get("carrierCode") or "").strip().upper()
        if len(scac_val) >= 2 and scac_val.isalpha() and not allow_real_brands:
            checks_total += 1
            reg_map_sc = {r.region_id: r for r in blank_form.regions}
            scac_box_hit = any(
                ce.lines
                and (r_obj := reg_map_sc.get(ce.region_id)) is not None
                and (r_obj.semantic_role == "scac_code" or bool(re.search(r"\bSCAC\b", r_obj.caption or "", re.I)))
                for ce in plan.cover_entries
            )
            if scac_box_hit or re.search(r"\bSCAC(?:\s*CODE)?\b", corpus_raw, re.I):
                checks_hit += 1
            else:
                add_err(
                    "MISSING_SCAC_CUE",
                    "transport.carrierCode",
                    f"carrierCode '{scac_val}' requires an explicit 'SCAC:' label (or populated SCAC box) to satisfy Gate-0 evidence.",
                )
        # Check vessel prefix convention fidelity
        vname = str(transport.get("vesselName") or "").strip()
        if (
            vname
            and plan.clerk_convention.vessel_prefix_style == "bare"
            and re.search(r"\bM\s*[/.]?\s*V\.?\s+" + re.escape(vname[:8]), corpus_raw, re.I)
        ):
                add_warn(
                    "VESSEL_PREFIX_MISMATCH",
                    "transport.vesselName",
                    "clerk_convention.vessel_prefix_style='bare', but 'M/V' prefix was printed before vesselName.",
                )

    # Service Mode (top-level `serviceMode` — exact Gate-0 parity!)
    sm_obj = r35_target.get("serviceMode")
    if isinstance(sm_obj, Mapping) and not allow_real_brands:
        lm = str(sm_obj.get("loadMode") or "").strip()
        if lm and lm in _LOAD_MODE_PATTERNS:
            checks_total += 1
            if _LOAD_MODE_PATTERNS[lm].search(corpus_raw):
                checks_hit += 1
            else:
                add_err(
                    "MISSING_SERVICE_MODE",
                    "serviceMode.loadMode",
                    f"serviceMode.loadMode='{lm}' missing (print authentic shorthand e.g. 'FCL' or 'LCL').",
                )
        o_h = str(sm_obj.get("originHandover") or "").strip()
        d_h = str(sm_obj.get("destinationHandover") or "").strip()
        if o_h and d_h and o_h in _HANDOVER_TOKEN_PATTERNS and d_h in _HANDOVER_TOKEN_PATTERNS:
            checks_total += 1
            pair_re = re.compile(
                rf"\b{_HANDOVER_TOKEN_PATTERNS[o_h]}\s*(?:[/\-]|TO|\s+)\s*{_HANDOVER_TOKEN_PATTERNS[d_h]}\b",
                re.IGNORECASE,
            )
            if pair_re.search(corpus_raw):
                checks_hit += 1
            else:
                add_err(
                    "MISSING_SERVICE_MODE",
                    "serviceMode",
                    f"serviceMode handover '{o_h}->{d_h}' missing (print authentic pair e.g. 'CY/CY', 'CY/CFS', 'PORT/DOOR', 'CY/RAMP').",
                )

    # Route
    route = r35_target.get("route") or {}
    if isinstance(route, Mapping):
        for rkey in (
            "placeOfReceipt",
            "portOfLoading",
            "transshipmentPort",
            "portOfDischarge",
            "placeOfDelivery",
            "finalDestination",
        ):
            loc = route.get(rkey)
            if isinstance(loc, Mapping) and loc.get("name"):
                _require_alnum(loc["name"], f"MISSING_{rkey.upper()}", f"route.{rkey}.name", rkey)
        if not allow_real_brands:
            pol_o = route.get("portOfLoading")
            pod_o = route.get("portOfDischarge")
            pol_n = _norm_alnum(str(pol_o.get("name") or "")) if isinstance(pol_o, Mapping) else ""
            pod_n = _norm_alnum(str(pod_o.get("name") or "")) if isinstance(pod_o, Mapping) else ""
            if (
                len(pol_n) >= 3
                and len(pod_n) >= 3
                and pol_n != pod_n
                and pol_n not in pod_n
                and pod_n not in pol_n
            ):
                for ce in plan.cover_entries:
                    if not ce.lines:
                        continue
                    r_obj = reg_map_top.get(ce.region_id)
                    if r_obj is None:
                        continue
                    ce_n = _norm_alnum(" ".join(ce.lines))
                    cap_s = r_obj.caption or ""
                    is_pol_box = r_obj.semantic_role == "port_loading" or (
                        bool(_POL_CAPTION_RE.search(cap_s)) and not bool(_POD_CAPTION_RE.search(cap_s))
                    )
                    is_pod_box = r_obj.semantic_role == "port_discharge" or (
                        bool(_POD_CAPTION_RE.search(cap_s)) and not bool(_POL_CAPTION_RE.search(cap_s))
                    )
                    if is_pol_box and pod_n in ce_n and pol_n not in ce_n:
                        add_err(
                            "PORT_ROLE_SWAP",
                            f"cover_entries.{ce.region_id}",
                            f"port_loading box '{ce.region_id}' contains portOfDischarge instead of portOfLoading.",
                        )
                    elif is_pod_box and pol_n in ce_n and pod_n not in ce_n:
                        add_err(
                            "PORT_ROLE_SWAP",
                            f"cover_entries.{ce.region_id}",
                            f"port_discharge box '{ce.region_id}' contains portOfLoading instead of portOfDischarge.",
                        )

    # Parties & PartyIdentifiers (owner-local country & contact verification!)
    parties = r35_target.get("parties") or {}
    if isinstance(parties, Mapping):
        _party_semantic_roles: dict[str, tuple[str, ...]] = {
            "shipper": ("shipper",),
            "consignee": ("consignee",),
            "notifyParties[0]": ("notify", "notify_party"),
            "notifyParties[1]": ("also_notify", "notify_party_2", "notify", "notify_party"),
            "forwardingAgent": ("forwarding_agent",),
            "deliveryAgent": ("delivery_agent",),
            "consolidator": ("forwarding_agent", "delivery_agent"),
        }

        # Collect cargo/rider lines separately so owner-local checks NEVER bleed across adjacent cover party boxes!
        cargo_only_lines: list[str] = []
        for blk in plan.cargo_blocks:
            if blk.layout_mode == "columnar_row":
                for cc in blk.column_cells:
                    cargo_only_lines.extend(cc.lines)
            elif blk.layout_mode == "span_band":
                cargo_only_lines.extend(blk.span_lines)
        _any_party_heading_re = re.compile(
            r"^\s*(?:SHIPPER|CONSIGNEE|NOTIFY\s*PARTY|ALSO\s+NOTIFY|2ND\s+NOTIFY|SECOND\s+NOTIFY|"
            r"DELIVERY\s+AGENT|FOR\s+DELIVERY|FORWARDING\s+AGENT|CONSOLIDATOR)\b",
            re.IGNORECASE,
        )

        def _owner_local_lines(role_key: str, party: Mapping[str, Any]) -> list[str]:
            """Collect lines belonging specifically to `role_key` so another party cannot falsely witness country/phone."""
            local: list[str] = []
            match_roles = set(_party_semantic_roles.get(role_key, ()))
            for ce in plan.cover_entries:
                if not ce.lines:
                    continue
                r_obj = reg_map_top.get(ce.region_id)
                if r_obj is not None and r_obj.semantic_role in match_roles:
                    local.extend(ce.lines)
            # Also include any cargo/rider lines referencing this party's name or explicit role label
            pname_n = _norm_alnum(str(party.get("name") or ""))
            name_key = pname_n[: min(12, len(pname_n))] if len(pname_n) >= 6 else ""
            role_cue = {
                "deliveryAgent": re.compile(r"\b(?:DELIVERY\s+AGENT|FOR\s+DELIVERY|APPLY\s+TO|DESTINATION\s+AGENT)\b", re.I),
                "forwardingAgent": re.compile(r"\b(?:FORWARDING\s+AGENT|FORWARDER|FMC)\b", re.I),
                "consolidator": re.compile(r"\bCONSOLIDATOR\b", re.I),
                "notifyParties[0]": re.compile(r"\bNOTIFY\b", re.I),
                "notifyParties[1]": re.compile(r"\b(?:ALSO\s+NOTIFY|2ND\s+NOTIFY|SECOND\s+NOTIFY)\b", re.I),
            }.get(role_key)
            for li, ln in enumerate(cargo_only_lines):
                if (name_key and name_key in _norm_alnum(ln)) or (role_cue is not None and role_cue.search(ln)):
                    local.append(ln)
                    for lj in range(li + 1, min(len(cargo_only_lines), li + 6)):
                        if _any_party_heading_re.search(cargo_only_lines[lj]):
                            break
                        local.append(cargo_only_lines[lj])
            return local if local else list(all_lines)

        def _check_party(party: Mapping[str, Any], path: str, role_key: str) -> None:
            nonlocal checks_total, checks_hit
            if party.get("sameAs"):
                checks_total += 1
                if re.search(
                    r"\b(?:SAME\s+AS|AS\s+ABOVE|AS\s+CONSIGNEE|AS\s+SHIPPER|SEE\s+CONSIGNEE|SAME\s+CONSIGNEE)\b",
                    corpus_raw,
                    re.I,
                ):
                    checks_hit += 1
                else:
                    add_err("MISSING_SAME_AS", f"{path}.sameAs", f"Party {path} requires explicit 'SAME AS {party['sameAs'].upper()}' wording.")
            if party.get("name"):
                _require_alnum(party["name"], "MISSING_PARTY_NAME", f"{path}.name", f"{path} name")
            if party.get("addressLine"):
                # Verify at least 60% of substantial address tokens appear
                checks_total += 1
                addr_toks = [t for t in re.findall(r"[A-Z0-9]{3,}", str(party["addressLine"]).upper())]
                if not addr_toks or sum(1 for t in addr_toks if t in corpus_upper) / len(addr_toks) >= 0.60:
                    checks_hit += 1
                else:
                    add_err("MISSING_PARTY_ADDRESS", f"{path}.addressLine", f"Address for {path} is incomplete or missing.")
            local_ls = _owner_local_lines(role_key, party)
            local_raw = "\n".join(local_ls)
            local_alnum = _norm_alnum(local_raw)
            if not allow_real_brands and not party.get("sameAs") and party.get("country"):
                c_up = str(party["country"]).strip().upper()
                addr_u = str(party.get("addressLine") or "").upper()
                aliases = _COUNTRY_ALIAS_PATTERNS.get(c_up, (c_up,))
                iso_code = _COUNTRY_CODES.get(c_up)
                addr_aliases = [
                    a for a in aliases if addr_u and re.search(rf"(?<![A-Z]){re.escape(a)}(?![A-Z])", addr_u)
                ]
                c_ok = False
                if addr_aliases:
                    c_ok = any(_norm_alnum(a) in local_alnum for a in addr_aliases)
                elif addr_u and iso_code:
                    addr_no_po = (
                        re.sub(r"\s*\(P\.?\s*O\.?\s*BOX\s*\d+\)\s*$", "", addr_u)
                        if "BOX" in addr_u
                        else addr_u
                    )
                    if re.search(rf"(?<![A-Z]){iso_code}[.\s,)]*$", addr_no_po):
                        tail = " ".join(addr_no_po.split()[-2:])
                        c_ok = _norm_alnum(tail) in local_alnum
                    else:
                        c_ok = any(len(a) > 2 and _norm_alnum(a) in local_alnum for a in aliases)
                else:
                    c_ok = any(len(a) > 2 and _norm_alnum(a) in local_alnum for a in aliases)
                checks_total += 1
                if c_ok:
                    checks_hit += 1
                else:
                    exp_lbl = addr_aliases[0] if addr_aliases else c_up
                    add_err(
                        "MISSING_PARTY_COUNTRY",
                        f"{path}.country",
                        f"Country '{exp_lbl}' for {path} is missing or abbreviated in {path}'s own lines; preserve '{exp_lbl}' verbatim as in addressLine (never shorten e.g. 'UNITED ARAB EMIRATES' to 'UAE').",
                    )
            cd_o = party.get("contactDetails")
            if isinstance(cd_o, Mapping) and not allow_real_brands:
                local_digits = re.sub(r"\D+", "", local_raw)
                for phi, ph_val in enumerate(cd_o.get("phoneNumbers") or []):
                    ph_digits = re.sub(r"\D+", "", str(ph_val or ""))
                    if len(ph_digits) >= 7:
                        checks_total += 1
                        if ph_digits[-7:] in local_digits:
                            checks_hit += 1
                        else:
                            add_err(
                                "MISSING_PARTY_PHONE",
                                f"{path}.contactDetails.phoneNumbers[{phi}]",
                                f"Phone number '{ph_val}' for {path} is missing from {path}'s own lines.",
                            )
                for ei, em_val in enumerate(cd_o.get("emailAddresses") or []):
                    em_n = _norm_alnum(str(em_val or ""))
                    if len(em_n) >= 6:
                        checks_total += 1
                        if em_n in local_alnum:
                            checks_hit += 1
                        else:
                            add_err(
                                "MISSING_PARTY_EMAIL",
                                f"{path}.contactDetails.emailAddresses[{ei}]",
                                f"Email '{em_val}' for {path} is missing from {path}'s own lines.",
                            )
            for pi in party.get("partyIdentifiers") or []:
                if isinstance(pi, Mapping) and pi.get("value"):
                    val_str = str(pi["value"]).strip()
                    _require_alnum(val_str, "MISSING_PARTY_ID", f"{path}.partyIdentifiers", f"{path} identifier")
                    exp_type = str(pi.get("identifierType") or "").strip()
                    if exp_type and not allow_real_brands:
                        val_norm = _norm_alnum(val_str)
                        matched_lines = [ln for ln in all_lines if val_norm and val_norm in _norm_alnum(ln)]
                        inferred_sets = []
                        for mln in matched_lines:
                            pos = mln.upper().find(val_str[: min(5, len(val_str))].upper())
                            pref = mln[:pos] if pos >= 0 else mln
                            inferred_sets.append(_infer_explicit_pid_types(pref))
                        if inferred_sets and all(bool(s) for s in inferred_sets) and not any(exp_type in s for s in inferred_sets):
                            add_err(
                                "PARTY_ID_TYPE_MISMATCH",
                                f"{path}.partyIdentifiers",
                                f"Identifier '{val_str}' has type {exp_type} but was labeled as {sorted(inferred_sets[0])}; use matching label (e.g. TRN: for TAX_REGISTRATION_NUMBER, VAT: for VALUE_ADDED_TAX_NUMBER, TIN:/TAX ID: for TAX_IDENTIFICATION_NUMBER, CRN: for COMMERCIAL_REGISTRATION_NUMBER).",
                            )

        for prole in ("shipper", "consignee", "forwardingAgent", "deliveryAgent", "consolidator"):
            pobj = parties.get(prole)
            if isinstance(pobj, Mapping):
                _check_party(pobj, f"parties.{prole}", prole)
        for ni, nobj in enumerate(parties.get("notifyParties") or []):
            if isinstance(nobj, Mapping):
                _check_party(nobj, f"parties.notifyParties[{ni}]", f"notifyParties[{ni}]")

        # Cross-party ID role-swap guard (exact Gate-0 v4 parity: NEVER put two parties' IDs on one line!)
        if not allow_real_brands:
            def _canon_pid_owner(rk_name: str) -> str:
                if rk_name.startswith("notify"):
                    return "notify"
                return rk_name if rk_name in ("shipper", "consignee") else "agent"

            pid_owners: dict[str, set[str]] = {}
            all_party_objs: list[tuple[str, Mapping[str, Any]]] = []
            for prole in ("shipper", "consignee", "forwardingAgent", "deliveryAgent", "consolidator"):
                pobj = parties.get(prole)
                if isinstance(pobj, Mapping):
                    all_party_objs.append((prole, pobj))
            for ni, nobj in enumerate(parties.get("notifyParties") or []):
                if isinstance(nobj, Mapping):
                    all_party_objs.append((f"notifyParties[{ni}]", nobj))
            for rk_n, pobj in all_party_objs:
                ow = _canon_pid_owner(rk_n)
                for pi in pobj.get("partyIdentifiers") or []:
                    if isinstance(pi, Mapping) and pi.get("value"):
                        vn = _norm_alnum(str(pi["value"]))
                        if vn:
                            pid_owners.setdefault(vn, set()).add(ow)
            cng_obj_p = parties.get("consignee")
            cng_is_to_p = bool(
                not isinstance(cng_obj_p, Mapping)
                or not str(cng_obj_p.get("name") or "").strip()
                or any(bw in str(cng_obj_p.get("name") or "").upper() for bw in ("BANK", "TO ORDER", "TO THE ORDER"))
            )
            for vn, valid_ows in pid_owners.items():
                if len(vn) < 4:
                    continue
                for mln in all_lines:
                    if vn not in _norm_alnum(mln):
                        continue
                    up = mln.strip().upper()
                    bad_pref = bool(
                        (re.match(r"^(?:SHIPPER|EXPORTER|FOREIGN\s+EXPORTER)\b", up) and "shipper" not in valid_ows)
                        or (re.match(r"^CONSIGNEE\b", up) and "consignee" not in valid_ows)
                        or (re.match(r"^NOTIFY(?:\s+PARTY)?\b", up) and "notify" not in valid_ows)
                        or (
                            re.match(r"^(?:LOCAL\s+IMPORTER|EGYPTIAN\s+IMPORTER)\b", up)
                            and not ("consignee" in valid_ows or ("notify" in valid_ows and cng_is_to_p))
                        )
                        or (re.match(r"^IMPORTER\b", up) and "consignee" not in valid_ows and "notify" not in valid_ows)
                    )
                    if bad_pref:
                        add_err(
                            "PARTY_ID_ROLE_SWAP",
                            "parties.partyIdentifiers",
                            f"Line '{mln[:60]}' prefixes party ID owned by {sorted(valid_ows)} with another party's role! Put EACH party's tax/IEC/VAT/TIN ID on its OWN separate line.",
                        )
                        break

    # Dates & Place of Issue & Originals
    reg_by_id = {r.region_id: r for r in blank_form.regions}
    for dkey in ("issueDate", "shippedOnBoardDate"):
        dval = r35_target.get(dkey)
        if isinstance(dval, str) and dval.strip():
            checks_total += 1
            if _date_present(dval, corpus_upper):
                checks_hit += 1
            else:
                add_err(f"MISSING_{dkey.upper()}", dkey, f"Date {dkey}='{dval}' not found in any valid date format.")

    sob_val = r35_target.get("shippedOnBoardDate")
    if isinstance(sob_val, str) and sob_val.strip() and not allow_real_brands:
        checks_total += 1
        sob_box_populated = any(
            ce.lines
            and (r_obj := reg_by_id.get(ce.region_id)) is not None
            and (r_obj.semantic_role == "on_board_date" or bool(_SOB_CUE_RE.search(r_obj.caption or "")))
            for ce in plan.cover_entries
        )
        if sob_box_populated or bool(_SOB_CUE_RE.search(corpus_raw)):
            checks_hit += 1
        else:
            add_err(
                "MISSING_SOB_CUE",
                "shippedOnBoardDate",
                f"shippedOnBoardDate='{sob_val}' requires an explicit 'SHIPPED ON BOARD' / 'ON BOARD' cue (or populated on_board_date box).",
            )

    iss_val = r35_target.get("issueDate")
    if (
        isinstance(iss_val, str)
        and iss_val.strip()
        and isinstance(sob_val, str)
        and sob_val.strip()
        and iss_val.strip() != sob_val.strip()
        and not allow_real_brands
    ):
        checks_total += 1
        iss_box_cued = any(
            ce.lines
            and (r_obj := reg_by_id.get(ce.region_id)) is not None
            and bool(_ISSUE_DATE_CUE_RE.search(r_obj.caption or ""))
            and _date_present(iss_val, " ".join(ce.lines).upper())
            for ce in plan.cover_entries
        )
        iss_inline_cued = any(
            _date_present(iss_val, ln.upper())
            and bool(_ISSUE_DATE_CUE_RE.search(ln))
            and not bool(_SOB_CUE_RE.search(ln))
            for ln in all_lines
        )
        if iss_box_cued or iss_inline_cued:
            checks_hit += 1
        else:
            add_err(
                "MISSING_ISSUE_DATE_CUE",
                "issueDate",
                f"issueDate='{iss_val}' differs from shippedOnBoardDate='{sob_val}', but no cover box caption explicitly matches 'DATE OF ISSUE'. Prefix issueDate explicitly as 'DATE OF ISSUE: {iss_val}' so Gate-0 separates it from Shipped on Board.",
            )

    n_orig = r35_target.get("numberOfOriginals")
    if n_orig is not None and not allow_real_brands:
        checks_total += 1
        n_int = int(n_orig)
        orig_words = {0: "ZERO", 1: "ONE", 2: "TWO", 3: "THREE", 4: "FOUR", 5: "FIVE"}
        w_tok = orig_words.get(n_int, str(n_int))
        declared_orig: set[int] = set()
        zero_slash_bad = False

        # 1. Strict Gate-0 parity inside a dedicated `num_originals` box (`_ORIG_CAPTION_RE` + `_ORIG_CELL.fullmatch`)
        for ce in plan.cover_entries:
            if not ce.lines:
                continue
            r_obj = reg_by_id.get(ce.region_id)
            if r_obj is None or not (r_obj.semantic_role == "num_originals" or bool(_ORIG_CAPTION_RE.search(r_obj.caption or ""))):
                continue
            cell_raw = " ".join(ce.lines).strip()
            if n_int == 0 and "0/0" in cell_raw:
                zero_slash_bad = True
                continue
            cell_s = _count_surface(cell_raw)
            m_cell = _ORIG_CELL.fullmatch(cell_s)
            if m_cell is not None:
                declared_orig.update(_declared_counts(m_cell))
            else:
                for cap in _ORIG_CAPTION_RE.finditer(cell_s):
                    m_inl = _ORIG_INLINE.match(cell_s[cap.end() :])
                    if m_inl is not None:
                        declared_orig.update(_declared_counts(m_inl))

        # 2. Strict Gate-0 parity on inline lines (`_ORIG_CAPTION_RE` immediately followed by `_ORIG_INLINE`, or `_ORIG_BRACKET_RE`)
        for ln in all_lines:
            if n_int == 0 and "0/0" in ln:
                zero_slash_bad = True
                continue
            ln_s = _count_surface(ln.strip())
            if m_br := _ORIG_BRACKET_RE.fullmatch(ln_s):
                declared_orig.add(int(m_br[1]))
            elif "ORIG" in ln_s.upper() or "NEGOTIABLE" in ln_s.upper():
                for cap in _ORIG_CAPTION_RE.finditer(ln_s):
                    if m_inl := _ORIG_INLINE.match(ln_s[cap.end() :]):
                        declared_orig.update(_declared_counts(m_inl))

        # 3. Standalone double-spelled cell (`THREE (3)` / `ZERO (0)`)
        if not declared_orig:
            for ln in all_lines:
                ln_s = _count_surface(ln.strip())
                m_c = _ORIG_CELL.fullmatch(ln_s)
                if m_c is not None and (m_c["word"] or (m_c["total"] and m_c["total"].isalpha())):
                    declared_orig.update(_declared_counts(m_c))

        if declared_orig == {n_int} and not zero_slash_bad:
            checks_hit += 1
        else:
            add_err(
                "MISSING_NUM_ORIGINALS",
                "numberOfOriginals",
                f"numberOfOriginals={n_int} failed strict Gate-0 witness (found={sorted(declared_orig)}). "
                f"Print strictly '{w_tok} ({n_int})' inside the num_originals box OR 'NUMBER OF ORIGINALS: {w_tok} ({n_int})' inline (NEVER '0/0', 'Zero (Sea Waybill)', 'Three(3))', or bare 'THREE ORIGINALS').",
            )

    poi = r35_target.get("placeOfIssue")
    poi_name = poi.get("name") if isinstance(poi, Mapping) else poi
    _require_alnum(poi_name, "MISSING_PLACE_OF_ISSUE", "placeOfIssue", "placeOfIssue")

    # Containers, Seals & Zero Invented SealingParty
    containers = r35_target.get("containerInformation") or []
    any_target_sealing_party = False
    target_sizes: set[str] = set()
    for ci, ctr in enumerate(containers):
        if not isinstance(ctr, Mapping):
            continue
        _require_alnum(ctr.get("equipmentIdentifier"), "MISSING_CONTAINER_ID", f"containerInformation[{ci}]", "container ID")
        s_cat = str(ctr.get("sizeCategory") or "").strip() or None
        t_cat = str(ctr.get("typeCategory") or "").strip() or None
        if s_cat:
            target_sizes.add(s_cat)
        if (s_cat or t_cat) and not allow_real_brands:
            checks_total += 1
            if any(_size_type_witness_in_text(s_cat, t_cat, ln) for ln in all_lines):
                checks_hit += 1
            else:
                add_err(
                    "MISSING_CONTAINER_SIZE_TYPE",
                    f"containerInformation[{ci}]",
                    f"Container {ctr.get('equipmentIdentifier')} size/type ({s_cat}/{t_cat}) missing atomic single-line shorthand (use e.g. 20'GP, 40'GP, 40'HC, 20'RF, 40'RF, 40'RH, 40'OT — NEVER split size and type with slashes or across lines).",
                )
        for si, sl in enumerate(ctr.get("seals") or []):
            if isinstance(sl, Mapping):
                _require_alnum(sl.get("sealNumber"), "MISSING_SEAL_NUMBER", f"containerInformation[{ci}].seals[{si}]", "sealNumber")
                if sl.get("sealingParty") is not None:
                    any_target_sealing_party = True
        vgm = ctr.get("verifiedGrossMass")
        if isinstance(vgm, Mapping) and vgm.get("value") is not None:
            checks_total += 1
            if _numeric_value_present(float(vgm["value"]), corpus_raw):
                checks_hit += 1
            else:
                add_err("MISSING_VGM", f"containerInformation[{ci}].verifiedGrossMass", f"VGM {vgm['value']} missing.")
            v_unit = str(vgm.get("unit") or "").strip().lower()
            if v_unit in _UNIT_REGEX and not allow_real_brands:
                checks_total += 1
                v_u_re = _UNIT_REGEX[v_unit]
                vgm_inline_ok = any(
                    _line_has_exact_measure(ln, float(vgm["value"])) and bool(v_u_re.search(ln))
                    for ln in all_lines
                )
                if vgm_inline_ok:
                    checks_hit += 1
                else:
                    add_err(
                        "MISSING_MEASURE_UNIT",
                        f"containerInformation[{ci}].verifiedGrossMass",
                        f"VGM {vgm['value']} requires explicit matching unit '{v_unit}' (e.g. KGS / MT / LBS) on the same line.",
                    )
        temp = ctr.get("temperatureSetpoint")
        if isinstance(temp, Mapping) and temp.get("value") is not None:
            checks_total += 1
            if _numeric_value_present(float(temp["value"]), corpus_raw):
                checks_hit += 1
            else:
                add_err("MISSING_TEMP_SETPOINT", f"containerInformation[{ci}].temperatureSetpoint", f"Reefer temperature {temp['value']} missing.")

    if not allow_real_brands:
        all_target_seals_norm = {
            _norm_alnum(str(sl.get("sealNumber") or ""))
            for c in containers
            if isinstance(c, Mapping)
            for sl in (c.get("seals") or [])
            if isinstance(sl, Mapping) and sl.get("sealNumber")
        }
        known_non_seal_norms = {
            _norm_alnum(str(r35_target.get("billOfLadingNumber") or "")),
            _norm_alnum(str(r35_target.get("bookingNumber") or "")),
            *(
                _norm_alnum(str(c.get("equipmentIdentifier") or ""))
                for c in containers
                if isinstance(c, Mapping) and c.get("equipmentIdentifier")
            ),
        }
        seal_stop_words = frozenset(
            {"NUMBER", "CARRIER", "SHIPPER", "CUSTOMS", "SEALED", "INTACT", "BROKEN", "UNKNOWN", "ATTACHED"}
        )
        for ln in all_lines:
            for m_sl in _EXPLICIT_SEAL_SCAN_RE.finditer(ln):
                cand_raw = m_sl.group(1).strip().upper()
                cand_norm = _norm_alnum(cand_raw)
                if (
                    len(cand_norm) < 5
                    or cand_raw in seal_stop_words
                    or not any(ch.isdigit() for ch in cand_norm)
                    or cand_norm in known_non_seal_norms
                ):
                    continue
                if cand_norm not in all_target_seals_norm:
                    add_err(
                        "OMITTED_SEAL_PRINTED",
                        "containerInformation.seals",
                        f"Printed unauthorized/altered seal '{cand_raw}' not present in containerInformation[].seals; emit ONLY exact seal numbers from r35_target_json.",
                    )
                    break

    if containers and not any_target_sealing_party:
        m_sp = _SEALING_PARTY_RE.search(corpus_raw)
        if m_sp:
            add_err(
                "UNAUTHORIZED_SEALING_PARTY",
                "containerInformation.seals",
                f"Invented sealing party phrase '{m_sp.group(0)}' when all target seals have sealingParty=null.",
            )

    # Goods Items: packages, zero invented packageMaterial, HS codes, weights, volumes, marks, DG, zero invented handlingInstructions
    goods_list = r35_target.get("goodsItemDetails") or []
    allowed_materials: set[str] = set()
    any_target_handling = False
    for gi, g in enumerate(goods_list):
        if not isinstance(g, Mapping):
            continue
        if g.get("description"):
            checks_total += 1
            desc_words = [w for w in re.findall(r"[A-Z0-9]{4,}", str(g["description"]).upper())]
            if not desc_words or sum(1 for w in desc_words if w in corpus_upper) / len(desc_words) >= 0.65:
                checks_hit += 1
            else:
                add_err("MISSING_GOODS_DESC", f"goodsItemDetails[{gi}].description", "Goods description is missing or overly altered/truncated.")
        for hs in g.get("hsCodes") or []:
            _require_alnum(hs, "MISSING_HS_CODE", f"goodsItemDetails[{gi}].hsCodes", "HS code")
        for mk in g.get("marksAndNumbers") or []:
            if str(mk).strip().upper() in ("N/M", "NO MARKS"):
                checks_total += 1
                if re.search(r"\bN\s*/\s*M\b|\bNO\s+MARKS?\b", corpus_upper):
                    checks_hit += 1
                else:
                    add_err("MISSING_MARKS", f"goodsItemDetails[{gi}].marksAndNumbers", f"Explicit mark '{mk}' missing.")
            else:
                _require_alnum(mk, "MISSING_MARKS", f"goodsItemDetails[{gi}].marksAndNumbers", "shipping mark")

        for pi, pkg in enumerate(g.get("numberAndTypeOfPackages") or []):
            if not isinstance(pkg, Mapping):
                continue
            if pkg.get("packageQuantity") is not None:
                checks_total += 1
                if _numeric_value_present(float(pkg["packageQuantity"]), corpus_raw):
                    checks_hit += 1
                else:
                    add_err("MISSING_PKG_QTY", f"goodsItemDetails[{gi}].numberAndTypeOfPackages[{pi}]", f"Package quantity {pkg['packageQuantity']} missing.")
            pfam = pkg.get("packageFamily")
            if pfam:
                checks_total += 1
                stems = (
                    (str(pkg.get("typeOfPackages") or "").upper(),)
                    if pfam == "OTHER_PACKAGE_TYPE"
                    else _PKG_FAMILY_STEMS.get(str(pfam), (str(pfam),))
                )
                if any(st and st in corpus_upper for st in stems):
                    checks_hit += 1
                else:
                    add_err("MISSING_PKG_FAMILY", f"goodsItemDetails[{gi}].numberAndTypeOfPackages[{pi}]", f"Package family '{pfam}' missing.")
            if pkg.get("packageMaterial"):
                pm_u = str(pkg["packageMaterial"]).strip().upper()
                allowed_materials.add(pm_u)
                if not allow_real_brands:
                    checks_total += 1
                    pm_re = _PKG_MATERIAL_WITNESS_RE.get(pm_u)
                    pf_u = str(pfam or "").strip().upper()
                    fam_re = _PKG_FAMILY_WITNESS_RE.get(pf_u)
                    if pf_u == "OTHER_PACKAGE_TYPE" and pkg.get("typeOfPackages"):
                        fam_re = re.compile(r"\b" + re.escape(str(pkg["typeOfPackages"])) + r"S?\b", re.I)
                    # Exact Gate-0 `_material_witness` adjacency: material word MUST immediately precede package noun!
                    mat_adj_ok = pm_re is None
                    if not mat_adj_ok and pm_re is not None:
                        for ln in all_lines:
                            for hit in pm_re.finditer(ln):
                                tail = ln[hit.end() :].lstrip(" -")
                                if fam_re is None or fam_re.match(tail):
                                    mat_adj_ok = True
                                    break
                            if mat_adj_ok:
                                break
                    if mat_adj_ok:
                        checks_hit += 1
                    else:
                        add_err(
                            "MISSING_PACKAGE_MATERIAL",
                            f"goodsItemDetails[{gi}].numberAndTypeOfPackages[{pi}]",
                            f"Explicit packageMaterial='{pm_u}' must appear IMMEDIATELY BEFORE the package noun '{pf_u}' (e.g. WOODEN PALLETS / FIBREBOARD CARTONS / STEEL DRUMS).",
                        )

        # Bind column-header units strictly by measurement family (weight cols vs measurement cols — never cross-pooled!)
        wt_hdr_units: set[str] = set()
        vol_hdr_units: set[str] = set()
        for col in blank_form.cargo_columns:
            ch_txt = col.header_text or ""
            is_wt_col = col.role_hint in ("gross_weight", "net_weight", "tare_weight") or bool(
                re.search(r"\b(?:WEIGHT|WT)\b", ch_txt, re.I)
            )
            is_vol_col = col.role_hint == "measurement" or bool(
                re.search(r"\b(?:MEAS|VOLUME|CBM|CFT)\b", ch_txt, re.I)
            )
            for u_k, u_re in _UNIT_REGEX.items():
                if not u_re.search(ch_txt):
                    continue
                if u_k in ("kilogram", "metric_tonne", "pound") and is_wt_col:
                    wt_hdr_units.add(u_k)
                elif u_k in ("cubic_metre", "cubic_foot") and is_vol_col:
                    vol_hdr_units.add(u_k)

        for mkey in ("grossWeight", "netWeight", "volume"):
            mobj = g.get(mkey)
            if isinstance(mobj, Mapping) and mobj.get("value") is not None:
                mval = float(mobj["value"])
                checks_total += 1
                if _numeric_value_present(mval, corpus_raw):
                    checks_hit += 1
                else:
                    add_err(f"MISSING_{mkey.upper()}", f"goodsItemDetails[{gi}].{mkey}", f"{mkey} value {mobj['value']} missing.")
                m_unit = str(mobj.get("unit") or "").strip().lower()
                if m_unit in _UNIT_REGEX and not allow_real_brands:
                    checks_total += 1
                    req_inl = mkey == "netWeight"
                    u_re = _UNIT_REGEX[m_unit]
                    fam_hdr_ok = (m_unit in vol_hdr_units) if mkey == "volume" else (m_unit in wt_hdr_units)
                    # Require exact value + matching unit on the SAME line (never borrow a conflicting next line!)
                    same_line_unit = any(
                        _line_has_exact_measure(ln, mval) and bool(u_re.search(ln))
                        for ln in all_lines
                    )
                    bare_val_present = any(_line_has_exact_measure(ln, mval) for ln in all_lines)
                    # Also ensure bare value is not contradicted by an explicit wrong unit on its own line
                    wrong_unit_only = bare_val_present and not same_line_unit and all(
                        any(
                            other_re.search(ln)
                            for other_u, other_re in _UNIT_REGEX.items()
                            if other_u != m_unit
                        )
                        for ln in all_lines
                        if _line_has_exact_measure(ln, mval)
                    )
                    if same_line_unit or (not req_inl and fam_hdr_ok and bare_val_present and not wrong_unit_only):
                        checks_hit += 1
                    else:
                        add_err(
                            "MISSING_MEASURE_UNIT",
                            f"goodsItemDetails[{gi}].{mkey}",
                            f"{mkey}={mobj['value']} requires explicit matching unit '{m_unit}' (e.g. KGS for kilogram, MT for metric_tonne, LBS for pound, CBM/M3 for cubic_metre, CFT for cubic_foot) next to the value.",
                        )
                if mkey == "netWeight" and not allow_real_brands:
                    checks_total += 1
                    nw_cue_hit = any(
                        _line_has_exact_measure(ln, mval)
                        and (bool(_NET_WT_CUE_RE.search(ln)) or (li > 0 and bool(_NET_WT_CUE_RE.search(all_lines[li - 1]))))
                        for li, ln in enumerate(all_lines)
                    )
                    if nw_cue_hit:
                        checks_hit += 1
                    else:
                        add_err(
                            "MISSING_NET_WEIGHT_CUE",
                            f"goodsItemDetails[{gi}].netWeight",
                            f"netWeight={mobj['value']} requires an explicit 'NET WT:' or 'N.W.:' cue on the same line (never bare 'NET ' before digits).",
                        )

        for di, dg in enumerate(g.get("dangerousGoods") or []):
            if not isinstance(dg, Mapping):
                continue
            if dg.get("unNumber"):
                _require_alnum(dg["unNumber"], "MISSING_DG_UN", f"goodsItemDetails[{gi}].dangerousGoods[{di}]", "DG UN number")
            fp = dg.get("flashPoint")
            if isinstance(fp, Mapping) and fp.get("value") is not None:
                checks_total += 1
                if _numeric_value_present(float(fp["value"]), corpus_raw):
                    checks_hit += 1
                else:
                    add_err("MISSING_DG_FLASHPOINT", f"goodsItemDetails[{gi}].dangerousGoods[{di}].flashPoint", f"DG flash point {fp['value']} missing.")

        if g.get("handlingInstructions"):
            any_target_handling = True
            for hi in g["handlingInstructions"]:
                _require_alnum(hi, "MISSING_HANDLING_INSTR", f"goodsItemDetails[{gi}].handlingInstructions", "handlingInstruction")

        # Per-container splitGoodsPlacement row-association check (Gate-0 parity!)
        if not allow_real_brands:
            for pl in g.get("splitGoodsPlacement") or []:
                if isinstance(pl, Mapping) and pl.get("equipmentIdentifier") and pl.get("packageQuantity") is not None:
                    eid_n = _norm_alnum(str(pl["equipmentIdentifier"]))
                    q_int = int(pl["packageQuantity"])
                    checks_total += 1
                    q_re = re.compile(rf"(?<![0-9.,]){re.escape(str(q_int))}(?![0-9.,])")
                    row_ok = any(
                        eid_n in _norm_alnum(ln) and q_re.search(ln.replace(",", ""))
                        for ln in all_lines
                    )
                    if row_ok:
                        checks_hit += 1
                    else:
                        add_err(
                            "CONTAINER_QTY_ROW_MISMATCH",
                            f"goodsItemDetails[{gi}].splitGoodsPlacement",
                            f"Container '{pl['equipmentIdentifier']}' requires its package quantity '{q_int}' printed on the SAME row (prefer layout_mode='equipment_table' with include_packages=True).",
                        )

    # Guard against unauthorized packageMaterial injection (caught in Layer 1C audit case 35!)
    if goods_list:
        for mat_name, pat in _MATERIAL_WORD_RE.items():
            if mat_name not in allowed_materials:
                m_mat = pat.search(corpus_raw)
                if m_mat:
                    # Only flag if the material word wasn't already literally inside the R35 description!
                    desc_all = " ".join(str(g.get("description") or "") for g in goods_list)
                    if not pat.search(desc_all):
                        add_err(
                            "UNAUTHORIZED_PACKAGE_MATERIAL",
                            "goodsItemDetails.numberAndTypeOfPackages",
                            f"Injected unauthorized package material '{m_mat.group(0)}' when packageMaterial is null.",
                        )
                        break

    if goods_list and not any_target_handling:
        m_hi = _HANDLING_INSTR_RE.search(corpus_raw)
        if m_hi:
            desc_all = " ".join(str(g.get("description") or "") for g in goods_list)
            if not _HANDLING_INSTR_RE.search(desc_all):
                add_err(
                    "UNAUTHORIZED_HANDLING_INSTRUCTION",
                    "goodsItemDetails.handlingInstructions",
                    f"Injected unauthorized SG14 HAN instruction '{m_hi.group(0)}' when handlingInstructions is null.",
                )

    # 4. Freight Terms, Payment Place & Ledger Arithmetic / Basis Consistency
    freight = r35_target.get("freight") or {}
    pay_arr = str(freight.get("paymentArrangement") or "").upper() if isinstance(freight, Mapping) else ""
    if isinstance(freight, Mapping) and isinstance(freight.get("paymentPlace"), Mapping) and freight["paymentPlace"].get("name"):
        _require_alnum(
            freight["paymentPlace"]["name"],
            "MISSING_FREIGHT_PAYMENT_PLACE",
            "freight.paymentPlace",
            "freight.paymentPlace",
        )
    if (
        persona is not None
        and persona.freight_ledger_mode == "ledger"
        and blank_form.freight_region_id
        and len(blank_form.freight_columns) >= 3
        and pay_arr in ("PREPAID", "COLLECT")
        and not allow_real_brands
        and (plan.freight_plan.mode != "ledger" or len(plan.freight_plan.rows) < 2)
    ):
        add_err(
            "MISSING_REQUESTED_FREIGHT_LEDGER",
            "freight_plan",
            f"persona.freight_ledger_mode='ledger' on a monetary freight grid requires freight_plan.mode='ledger' with 2-4 itemized maritime charge rows (all pay_mode='{pay_arr}').",
        )
    if pay_arr == "PREPAID":
        checks_total += 1
        if _PREPAID_RE.search(corpus_raw):
            checks_hit += 1
        else:
            add_err("MISSING_FREIGHT_PREPAID", "freight.paymentArrangement", "Target freight is PREPAID but 'PREPAID' is missing.")
        for st in plan.free_stamps:
            if _COLLECT_RE.search(st.text) and not _PREPAID_RE.search(st.text):
                add_err("FREIGHT_STAMP_CONTRADICTION", "free_stamps", f"Stamp '{st.text}' contradicts PREPAID target.")
    elif pay_arr == "COLLECT":
        checks_total += 1
        if _COLLECT_RE.search(corpus_raw):
            checks_hit += 1
        else:
            add_err("MISSING_FREIGHT_COLLECT", "freight.paymentArrangement", "Target freight is COLLECT but 'COLLECT' is missing.")
        for st in plan.free_stamps:
            if _PREPAID_RE.search(st.text) and not _COLLECT_RE.search(st.text):
                add_err("FREIGHT_STAMP_CONTRADICTION", "free_stamps", f"Stamp '{st.text}' contradicts COLLECT target.")

    for ri, frow in enumerate(plan.freight_plan.rows):
        expected_amt = round(frow.rate * frow.qty, 2)
        if abs(frow.amount - expected_amt) > 0.05:
            add_err(
                "FREIGHT_ARITHMETIC_ERROR",
                f"freight_plan.rows[{ri}]",
                f"rate ({frow.rate}) * qty ({frow.qty}) = {expected_amt:.2f} != amount ({frow.amount:.2f}).",
            )
        basis_u = frow.basis.upper()
        if any(k in basis_u for k in ("LUMP", "PER BL", "B/L", "DOC")) and abs(frow.qty - 1.0) > 1e-6:
            add_err(
                "FREIGHT_LUMPSUM_QTY",
                f"freight_plan.rows[{ri}]",
                f"Basis '{frow.basis}' must have qty=1, got qty={frow.qty}.",
            )
        if target_sizes:
            target_fts = {_container_foot_length(s) for s in target_sizes}
            if "20" in basis_u and "20" not in target_fts:
                add_err(
                    "FREIGHT_SIZE_MISMATCH",
                    f"freight_plan.rows[{ri}]",
                    f"Freight basis '{frow.basis}' cites 20ft but shipment has no 20ft containers.",
                )
            if "40" in basis_u and "40" not in target_fts:
                add_err(
                    "FREIGHT_SIZE_MISMATCH",
                    f"freight_plan.rows[{ri}]",
                    f"Freight basis '{frow.basis}' cites 40ft but shipment has no 40ft containers.",
                )

    error_count = sum(1 for i in issues if i.severity == "error")
    warning_count = sum(1 for i in issues if i.severity == "warning")
    fact_recall = (checks_hit / checks_total) if checks_total > 0 else 1.0
    return AuditReport(
        passed=(error_count == 0),
        error_count=error_count,
        warning_count=warning_count,
        fact_recall=round(fact_recall, 4),
        issues=issues,
    )
