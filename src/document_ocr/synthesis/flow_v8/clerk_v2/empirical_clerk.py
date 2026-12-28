"""Upgraded $0 Empirical Layer 2B Clerk emitting `ClerkExecutionPlan`.

Directly encodes all 8 empirical findings from our 75,202-line real clerk audit:
  1. Calibrated genuine empty-box rates (`declared_value`, `freight_charges`, unused route boxes).
  2. `inline_beside_caption` on compact header boxes + realistic `left`/`center`/`right` align.
  3. 2D cargo geometry: `columnar_row` goods + lossless `equipment_table` + `span_band` clauses +
     ~22% `bottom_pinned` summary/freight bands.
  4. Fit-first 1-page packing (`target ~35%` 1p, `~55%` cover-only multi-ctr).
  5. Multi-slot/rider repetition (`bl_number`, `vessel/voyage`, `ports`, `signature`).
  6. 98.1% bare vessel names, `42/32/26` party tax/VAT ID zone placement, zero `NO.:` tell,
     consistent within-document container sizes, dates, weights, and volumes.
  7. Authentic non-target upper-right commercial refs and policy-safe cargo operational remarks.

Serves as our zero-API-cost baseline arm in Stage 2.3 alongside Zero-Shot DeepSeek and DSPy-GEPA DeepSeek.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from datetime import date
from typing import Any

from document_ocr.synthesis.flow_v8.clerk_v2.schema import (
    AnchorMode,
    BlankFormSummary,
    CargoBlock,
    CargoBottomPinMode,
    CellEntry,
    ClerkConvention,
    ClerkExecutionPlan,
    ClerkPersona,
    ColumnCell,
    EquipmentTableSpec,
    FreeStamp,
    FreightLedgerMode,
    FreightPlan,
    FreightRow,
    RiderDisclosureMode,
    RiderPlan,
    TextAlign,
)
from document_ocr.synthesis.flow_v8.evidence_gate import _ISSUE_DATE_CUE_RE

_MONTHS = ("", "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")


def sample_calibrated_persona(
    r35_target: Mapping[str, Any],
    *,
    seed: int,
    has_freight_grid: bool = False,
) -> ClerkPersona:
    """Sample a stratified `ClerkPersona` directly from measured real-train empirical priors."""
    rng = random.Random(seed ^ 0x243F6A88)
    doc_type = str(r35_target.get("documentType") or "BILL_OF_LADING")
    n_ctrs = len(r35_target.get("containerInformation") or [])

    # Real-600: 98.1% bare vessel!
    vessel_prefix = "mv_prefix" if rng.random() < 0.02 else "bare"
    casing = rng.choices(["ALL_CAPS", "TITLE_MIXED", "MIXED_NORMAL"], weights=[0.84, 0.11, 0.05], k=1)[0]
    date_style = rng.choices(
        ["DD_MMM_YYYY", "YYYY_MM_DD", "DD_MON_YY", "MON_DD_YYYY", "DD_SLASH_MM_SLASH_YYYY"],
        weights=[0.42, 0.20, 0.16, 0.12, 0.10],
        k=1,
    )[0]
    weight_style = rng.choices(
        ["KGS_COMMA_DEC", "KGS_COMMA_INT", "KG_PLAIN", "KGS_SPACE"],
        weights=[0.48, 0.18, 0.20, 0.14],
        k=1,
    )[0]
    volume_style = rng.choices(
        ["CBM_3DEC", "CBM_2DEC", "M3_3DEC", "M3_2DEC"],
        weights=[0.45, 0.30, 0.15, 0.10],
        k=1,
    )[0]
    size_style = rng.choices(
        ["40HC", "40_HIGH_CUBE", "40FT_HC", "40_DRY_9_6", "40GP_40HQ"],
        weights=[0.35, 0.18, 0.17, 0.10, 0.20],
        k=1,
    )[0]
    seal_style = rng.choices(
        ["SEAL_COLON", "SL_COLON", "SEAL_NO", "SLASH_BARE", "BARE"],
        weights=[0.30, 0.15, 0.18, 0.22, 0.15],
        k=1,
    )[0]
    port_style = rng.choices(
        ["same_line_comma", "same_line_space", "port_only", "two_lines"],
        weights=[0.52, 0.26, 0.12, 0.10],
        k=1,
    )[0]
    if doc_type == "SEA_WAYBILL":
        orig_style = "ZERO_SWB"
    else:
        orig_style = rng.choices(
            ["THREE_WORDS_DIGITS", "THREE_WORDS", "DIGIT_ONLY", "THREE_SLASH_THREE"],
            weights=[0.45, 0.20, 0.20, 0.15],
            k=1,
        )[0]
    # Real-600 exact party tax/VAT ID split: 41.6% cargo_only, 32.3% party_box_only, 26.1% both!
    party_id_mode = rng.choices(
        ["cargo_only", "party_box_only", "both"],
        weights=[0.42, 0.32, 0.26],
        k=1,
    )[0]
    # Real extraction-12823: 21.4% clear bottom-pinned cargo block!
    bottom_pin: CargoBottomPinMode = rng.choices(
        ["none", "totals_and_terms", "freight_and_agent", "stamps_and_remarks"],
        weights=[0.76, 0.12, 0.07, 0.05],
        k=1,
    )[0]  # type: ignore[assignment]
    # Calibrated against Real-Train-600 (1-cargo-page: 0c=69%, 1c=36%, 2-3c=21%, 4+c=6-9%) + ~20% reverse legal pages
    if n_ctrs <= 1:
        disc_mode: RiderDisclosureMode = "cover_only"
        prefer_1p = rng.random() < 0.55
    elif n_ctrs <= 3:
        disc_mode = rng.choices(
            ["cover_only", "rider_only", "genuine_split", "cover_preview_plus_rider"],
            weights=[0.35, 0.35, 0.22, 0.08],
            k=1,
        )[0]  # type: ignore[assignment]
        prefer_1p = disc_mode == "cover_only"
    else:
        disc_mode = rng.choices(
            ["rider_only", "genuine_split", "cover_preview_plus_rider", "cover_only"],
            weights=[0.45, 0.35, 0.15, 0.05],
            k=1,
        )[0]  # type: ignore[assignment]
        prefer_1p = False

    verbosity = rng.choices(["terse", "standard", "detailed"], weights=[0.24, 0.52, 0.24], k=1)[0]
    erp = rng.choices(
        ["compact_erp", "standard_carrier", "dense_forwarder", "minimalist_line", "detailed_nvocc"],
        weights=[0.20, 0.32, 0.20, 0.14, 0.14],
        k=1,
    )[0]
    freight_ledger_mode: FreightLedgerMode = (
        "ledger" if (has_freight_grid and rng.random() < 0.20) else "text_or_empty"
    )
    return ClerkPersona(
        erp_profile=erp,  # type: ignore[arg-type]
        casing_style=casing,  # type: ignore[arg-type]
        vessel_prefix_style=vessel_prefix,  # type: ignore[arg-type]
        date_style=date_style,  # type: ignore[arg-type]
        weight_style=weight_style,  # type: ignore[arg-type]
        volume_style=volume_style,  # type: ignore[arg-type]
        container_size_style=size_style,  # type: ignore[arg-type]
        seal_label_style=seal_style,  # type: ignore[arg-type]
        port_country_style=port_style,  # type: ignore[arg-type]
        originals_style=orig_style,  # type: ignore[arg-type]
        party_id_placement=party_id_mode,  # type: ignore[arg-type]
        cargo_bottom_pin_mode=bottom_pin,
        prefer_single_page=prefer_1p,
        rider_disclosure_mode=disc_mode,
        operational_verbosity=verbosity,  # type: ignore[arg-type]
        freight_ledger_mode=freight_ledger_mode,
    )


def _fmt_date(iso: str, style: str) -> str:
    try:
        dt = date.fromisoformat(iso.strip())
    except ValueError:
        return iso
    mon = _MONTHS[dt.month]
    if style == "YYYY_MM_DD":
        return f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}"
    if style == "DD_MON_YY":
        return f"{dt.day:02d}-{mon}-{dt.year % 100:02d}"
    if style == "MON_DD_YYYY":
        return f"{mon} {dt.day:02d}, {dt.year:04d}"
    if style == "DD_SLASH_MM_SLASH_YYYY":
        return f"{dt.day:02d}/{dt.month:02d}/{dt.year:04d}"
    return f"{dt.day:02d} {mon} {dt.year:04d}"


def _fmt_weight(val: float, unit: str, style: str) -> str:
    low = (unit or "kilogram").lower()
    u = "LBS" if ("pound" in low or "lb" in low) else ("MT" if ("tonne" in low or low == "mt") else "KGS")
    if style == "KGS_COMMA_INT" and abs(val - round(val)) < 0.005:
        return f"{round(val):,} {u}"
    if style == "KG_PLAIN":
        return f"{val:.2f} {'LB' if u == 'LBS' else ('MT' if u == 'MT' else 'KG')}"
    if style == "KGS_SPACE":
        return f"{val:,.3f} {u}"
    return f"{val:,.2f} {u}"


def _fmt_volume(val: float, unit: str, style: str) -> str:
    low = (unit or "cubic_metre").lower()
    if "foot" in low or "cft" in low or "ft" in low:
        return f"{val:.2f} CFT" if "2DEC" in style else f"{val:.3f} CFT"
    if style == "CBM_2DEC":
        return f"{val:.2f} CBM"
    if style == "M3_3DEC":
        return f"{val:.3f} M3"
    if style == "M3_2DEC":
        return f"{val:.2f} M3"
    return f"{val:.3f} CBM"


def _fmt_location(loc: Mapping[str, Any] | None, style: str) -> list[str]:
    if not isinstance(loc, Mapping) or not loc.get("name"):
        return []
    name = str(loc["name"]).strip()
    country = str(loc.get("country") or "").strip()
    if not country or style == "port_only" or country.upper() in name.upper():
        return [name]
    if style == "two_lines":
        return [name, country]
    if style == "same_line_space":
        return [f"{name} {country}"]
    return [f"{name}, {country}"]


def _fmt_party_lines(
    party: Mapping[str, Any] | None,
    *,
    include_ids: bool,
    negotiable_consignee: bool = False,
) -> tuple[list[str], list[str]]:
    """Format one R35 party into `(box_lines, extracted_id_lines)`."""
    if not isinstance(party, Mapping):
        return [], []
    lines: list[str] = []
    id_lines: list[str] = []
    if negotiable_consignee:
        lines.append("TO THE ORDER OF")
    if party.get("sameAs"):
        lines.append(f"SAME AS {str(party['sameAs']).upper()}")
    if party.get("name"):
        lines.append(str(party["name"]).strip())
    addr_s = str(party.get("addressLine") or "").strip()
    ctry_s = str(party.get("country") or "").strip()
    if addr_s:
        lines.append(addr_s)
        if ctry_s and ctry_s.upper() not in addr_s.upper():
            lines.append(ctry_s)
    elif ctry_s:
        lines.append(ctry_s)
    cd = party.get("contactDetails")
    if isinstance(cd, Mapping):
        if cd.get("contactName"):
            lines.append(f"ATTN: {cd['contactName']}")
        for ph in (cd.get("phoneNumbers") or [])[:3]:
            lines.append(f"TEL: {ph}")
        for fx in (cd.get("faxNumbers") or [])[:2]:
            lines.append(f"FAX: {fx}")
        for em in (cd.get("emailAddresses") or [])[:2]:
            lines.append(f"EMAIL: {em}")
        for wb in (cd.get("websiteUrls") or [])[:1]:
            lines.append(f"WEB: {wb}")
    for pi in party.get("partyIdentifiers") or []:
        if isinstance(pi, Mapping) and pi.get("value"):
            itype = str(pi.get("identifierType") or "TAX_ID")
            short_lbl = {
                "VALUE_ADDED_TAX_NUMBER": "VAT",
                "TAX_REGISTRATION_NUMBER": "TRN",
                "TAX_IDENTIFICATION_NUMBER": "TAX ID",
                "UNIFIED_SOCIAL_CREDIT_CODE": "USCI",
                "ECONOMIC_OPERATOR_REGISTRATION_NUMBER": "EORI",
                "IMPORTER_EXPORTER_REGISTRATION_NUMBER": "IEC",
                "COMMERCIAL_REGISTRATION_NUMBER": "CRN",
            }.get(itype, "ID")
            s = f"{short_lbl}: {pi['value']}"
            id_lines.append(s)
            if include_ids:
                lines.append(s)
    return lines, id_lines


def build_empirical_clerk_plan(
    blank: BlankFormSummary,
    r35_target: Mapping[str, Any],
    persona: ClerkPersona,
    *,
    seed: int = 0,
) -> ClerkExecutionPlan:
    """Deterministic, zero-API-cost Upgraded Empirical Layer 2B Clerk emitting `ClerkExecutionPlan`."""
    rng = random.Random(seed ^ 0x8F1BBCDC)
    conv = ClerkConvention(
        casing_style=persona.casing_style,
        vessel_prefix_style=persona.vessel_prefix_style,
        date_style=persona.date_style,
        weight_style=persona.weight_style,
        volume_style=persona.volume_style,
        container_size_style=persona.container_size_style,
        seal_label_style=persona.seal_label_style,
        port_country_style=persona.port_country_style,
        originals_style=persona.originals_style,
        party_id_placement=persona.party_id_placement,
    )

    parties = r35_target.get("parties") or {}
    transport = r35_target.get("transport") or {}
    route = r35_target.get("route") or {}
    freight = r35_target.get("freight") or {}
    service_mode = r35_target.get("serviceMode") or {}
    containers = list(r35_target.get("containerInformation") or [])
    goods_list = list(r35_target.get("goodsItemDetails") or [])
    is_neg = str(r35_target.get("negotiability") or "").lower() == "negotiable"
    doc_type = str(r35_target.get("documentType") or "BILL_OF_LADING")

    include_id_in_party = persona.party_id_placement in ("party_box_only", "both")
    include_id_in_cargo = persona.party_id_placement in ("cargo_only", "both")
    cargo_party_id_lines: list[str] = []

    def _party_for(role_key: str, label: str, neg: bool = False) -> list[str]:
        pobj = parties.get(role_key) if isinstance(parties, Mapping) else None
        if role_key == "notify" and isinstance(parties, Mapping):
            nps = parties.get("notifyParties") or []
            pobj = nps[0] if nps else None
        elif role_key == "also_notify" and isinstance(parties, Mapping):
            nps = parties.get("notifyParties") or []
            pobj = nps[1] if len(nps) > 1 else None
        plines, ids = _fmt_party_lines(pobj, include_ids=include_id_in_party, negotiable_consignee=neg)
        if include_id_in_cargo and ids:
            for idl in ids:
                cargo_party_id_lines.append(f"{label} {idl}")
        return plines

    shipper_lines = _party_for("shipper", "SHIPPER")
    consignee_lines = _party_for("consignee", "CONSIGNEE", neg=is_neg)
    notify_lines = _party_for("notify", "NOTIFY")
    also_notify_lines = _party_for("also_notify", "2ND NOTIFY")
    fwd_lines = _party_for("forwardingAgent", "FORWARDER")
    deliv_agent_lines = _party_for("deliveryAgent", "DELIVERY AGENT")
    consol_lines = _party_for("consolidator", "CONSOLIDATOR")

    # Vessel & Voyage (98.1% bare vessel!)
    vname = str(transport.get("vesselName") or "").strip() if isinstance(transport, Mapping) else ""
    voy = str(transport.get("voyageNumber") or "").strip() if isinstance(transport, Mapping) else ""
    imo = str(transport.get("vesselImoNumber") or "").strip() if isinstance(transport, Mapping) else ""
    scac = str(transport.get("carrierCode") or "").strip() if isinstance(transport, Mapping) else ""
    v_display = f"M/V {vname}" if (vname and conv.vessel_prefix_style == "mv_prefix") else vname
    vv_combined = f"{v_display} / {voy}".strip(" /") if (v_display or voy) else ""

    bl_no = str(r35_target.get("billOfLadingNumber") or "").strip()
    bk_no = str(r35_target.get("bookingNumber") or "").strip()
    orig_bl = str(r35_target.get("originalBillOfLadingNumber") or "").strip()
    mbl_no = str(r35_target.get("masterBillOfLadingNumber") or "").strip()

    issue_date_raw = str(r35_target.get("issueDate") or "").strip()
    ob_date_raw = str(r35_target.get("shippedOnBoardDate") or "").strip()
    poi_raw = r35_target.get("placeOfIssue")
    issue_place = (
        str(poi_raw.get("name") or "").strip()
        if isinstance(poi_raw, Mapping)
        else str(poi_raw or "").strip()
    )
    issue_date_str = _fmt_date(issue_date_raw, conv.date_style) if issue_date_raw else ""
    ob_date_str = _fmt_date(ob_date_raw, conv.date_style) if ob_date_raw else ""

    num_orig = r35_target.get("numberOfOriginals")
    orig_str = ""
    if doc_type == "SEA_WAYBILL":
        orig_str = "ZERO (0)" if num_orig == 0 else ""
    elif num_orig is not None:
        n_int = int(num_orig)
        words = {0: "ZERO", 1: "ONE", 2: "TWO", 3: "THREE", 4: "FOUR", 5: "FIVE"}.get(n_int, str(n_int))
        if n_int == 0:
            orig_str = "ZERO (0)"
        elif conv.originals_style == "THREE_WORDS_DIGITS":
            orig_str = f"{words} ({n_int})"
        elif conv.originals_style == "THREE_WORDS":
            orig_str = words
        elif conv.originals_style == "THREE_SLASH_THREE":
            orig_str = f"{n_int}/{n_int}"
        else:
            orig_str = str(n_int)

    pay_arr = str(freight.get("paymentArrangement") or "").upper() if isinstance(freight, Mapping) else ""
    pay_place = ""
    if isinstance(freight, Mapping) and isinstance(freight.get("paymentPlace"), Mapping):
        pay_place = str(freight["paymentPlace"].get("name") or "").strip()

    _load_abbr = {
        "FULL_CONTAINER_LOAD": "FCL",
        "LESS_THAN_CONTAINER_LOAD": "LCL",
        "FCL_TO_LCL": "FCL/LCL",
        "LCL_TO_FCL": "LCL/FCL",
        "BREAKBULK": "BREAKBULK",
    }
    _ho_abbr = {
        "CONTAINER_YARD": "CY",
        "CONTAINER_FREIGHT_STATION": "CFS",
        "DOOR": "DOOR",
        "PORT": "PORT",
        "PIER": "PIER",
        "RAIL_RAMP": "RAMP",
        "FREE_IN": "FI",
        "FREE_OUT": "FO",
    }
    sm_parts = []
    if isinstance(service_mode, Mapping):
        if service_mode.get("loadMode"):
            lm_v = str(service_mode["loadMode"])
            sm_parts.append(_load_abbr.get(lm_v, lm_v))
        if service_mode.get("originHandover") and service_mode.get("destinationHandover"):
            oh = _ho_abbr.get(str(service_mode["originHandover"]), str(service_mode["originHandover"]))
            dh = _ho_abbr.get(str(service_mode["destinationHandover"]), str(service_mode["destinationHandover"]))
            sm_parts.append(f"{oh}/{dh}")
    sm_str = " ".join(sm_parts)

    # Track which mandatory facts got placed in dedicated cover boxes so nothing is dropped!
    placed_roles: set[str] = set()
    cover_entries: list[CellEntry] = []

    for reg in blank.regions:
        role = reg.semantic_role
        lines: list[str] = []
        anchor: AnchorMode = "inline_beside_caption" if (reg.allows_inline_beside_caption and rng.random() < 0.30) else "below_caption"
        align: TextAlign = "left"

        if role == "shipper" and shipper_lines:
            lines = shipper_lines
            placed_roles.add("shipper")
        elif role == "consignee" and consignee_lines:
            lines = consignee_lines
            placed_roles.add("consignee")
        elif role == "notify" and notify_lines:
            lines = notify_lines
            placed_roles.add("notify")
        elif role == "also_notify" and also_notify_lines:
            lines = also_notify_lines
            placed_roles.add("also_notify")
        elif role == "forwarding_agent" and fwd_lines:
            lines = fwd_lines
            placed_roles.add("forwarding_agent")
        elif role == "delivery_agent" and deliv_agent_lines:
            lines = deliv_agent_lines
            placed_roles.add("delivery_agent")
        elif role == "bl_number" and bl_no:
            lines = [bl_no]
            align = rng.choices(["left", "center", "right"], weights=[0.55, 0.25, 0.20], k=1)[0]
            placed_roles.add("bl_number")
        elif role == "booking_ref" and bk_no:
            lines = [bk_no]
            placed_roles.add("booking_ref")
        elif role == "export_refs":
            if bk_no and "booking_ref" not in placed_roles:
                lines.append(f"BKG REF: {bk_no}")
                placed_roles.add("booking_ref")
            if mbl_no:
                lines.append(f"MBL: {mbl_no}")
                placed_roles.add("master_bl")
            if orig_bl:
                lines.append(f"ORIG BL: {orig_bl}")
                placed_roles.add("orig_bl")
            if not lines and persona.operational_verbosity != "terse":
                # Authentic upper-right commercial reference to balance R/L density
                lines = [f"EXP REF: EX-{rng.randint(100400, 989999)}"]
        elif role == "scac_code" and scac:
            lines = [scac]
            placed_roles.add("scac_code")
        elif role == "vessel_voyage" and vv_combined:
            lines = [vv_combined] + ([f"IMO {imo}"] if imo else [])
            placed_roles.update({"vessel", "voyage", "imo"})
        elif role == "vessel_only" and v_display:
            lines = [v_display] + ([f"IMO {imo}"] if imo else [])
            placed_roles.update({"vessel", "imo"})
        elif role == "voyage_only" and voy:
            lines = [voy]
            placed_roles.add("voyage")
        elif role == "place_receipt":
            lines = _fmt_location(route.get("placeOfReceipt"), conv.port_country_style) if isinstance(route, Mapping) else []
            if lines:
                placed_roles.add("place_receipt")
        elif role == "port_loading":
            lines = _fmt_location(route.get("portOfLoading"), conv.port_country_style) if isinstance(route, Mapping) else []
            if lines:
                placed_roles.add("port_loading")
        elif role == "port_discharge":
            lines = _fmt_location(route.get("portOfDischarge"), conv.port_country_style) if isinstance(route, Mapping) else []
            if lines:
                placed_roles.add("port_discharge")
        elif role == "place_delivery":
            lines = _fmt_location(route.get("placeOfDelivery"), conv.port_country_style) if isinstance(route, Mapping) else []
            if lines:
                placed_roles.add("place_delivery")
        elif role == "final_dest":
            lines = _fmt_location(route.get("finalDestination"), conv.port_country_style) if isinstance(route, Mapping) else []
            if lines:
                placed_roles.add("final_dest")
        elif role == "movement_or_service_type" and sm_str:
            lines = [sm_str]
            placed_roles.add("service_mode")
        elif role == "num_originals" and orig_str:
            lines = [orig_str]
            placed_roles.add("num_originals")
        elif role == "freight_payable":
            if pay_place:
                lines = [pay_place]
                placed_roles.add("freight_payment_place")
            elif pay_arr:
                lines = [f"FREIGHT {pay_arr}"]
                placed_roles.add("freight_arr")
        elif role == "issue_place_date":
            need_iss_cue = bool(
                issue_date_str
                and ob_date_str
                and issue_date_raw != ob_date_raw
                and not _ISSUE_DATE_CUE_RE.search(reg.caption or "")
            )
            if issue_place and issue_date_str:
                lines = [f"{issue_place}, DATE OF ISSUE: {issue_date_str}" if need_iss_cue else f"{issue_place}, {issue_date_str}"]
            elif issue_place:
                lines = [issue_place]
            elif issue_date_str:
                lines = [f"DATE OF ISSUE: {issue_date_str}" if need_iss_cue else issue_date_str]
            if issue_place:
                placed_roles.add("issue_place")
            if issue_date_str:
                placed_roles.add("issue_date")
        elif role in ("place_issue", "place_of_issue") and issue_place:
            lines = [issue_place]
            placed_roles.add("issue_place")
        elif role in ("issue_date", "date_of_issue") and issue_date_str:
            need_iss_cue = bool(
                ob_date_str
                and issue_date_raw != ob_date_raw
                and not _ISSUE_DATE_CUE_RE.search(reg.caption or "")
            )
            lines = [f"DATE OF ISSUE: {issue_date_str}" if need_iss_cue else issue_date_str]
            placed_roles.add("issue_date")
        elif role == "on_board_date" and ob_date_str:
            lines = [f"SHIPPED ON BOARD {ob_date_str}"]
            placed_roles.add("on_board_date")
        elif role == "signature":
            if issue_place and issue_date_str and "issue_date" not in placed_roles:
                need_iss_cue = bool(ob_date_str and issue_date_raw != ob_date_raw)
                lines = [f"{issue_place} / DATE OF ISSUE: {issue_date_str}" if need_iss_cue else f"{issue_place} / {issue_date_str}"]
                placed_roles.update({"issue_place", "issue_date"})
            elif rng.random() < 0.70:
                lines = ["AS AGENT FOR THE CARRIER"]
        elif role in ("declared_value", "other_ref_box", "consignee_ref", "service_contract", "pre_carriage"):
            # Genuine empty boxes matching real-world rates!
            if role == "other_ref_box" and bk_no and "booking_ref" not in placed_roles:
                lines = [f"BOOKING: {bk_no}"]
                placed_roles.add("booking_ref")
            elif role == "other_ref_box" and deliv_agent_lines and "delivery_agent" not in placed_roles:
                lines = ["FOR DELIVERY APPLY TO:", *deliv_agent_lines]
                placed_roles.add("delivery_agent")
            else:
                lines = []

        cover_entries.append(
            CellEntry(
                region_id=reg.region_id,
                lines=lines,
                anchor_mode=anchor if lines else "below_caption",
                align=align,
            )
        )

    # Build 2D Cargo Blocks using exact cargo_columns!
    n_cols = max(1, len(blank.cargo_columns))
    col_by_hint: dict[str, int] = {}
    for c in blank.cargo_columns:
        if c.role_hint not in col_by_hint:
            col_by_hint[c.role_hint] = c.col_idx
    marks_col = col_by_hint.get("marks", 0)
    desc_col = col_by_hint.get("description", min(2, n_cols - 1))
    pkgs_col = col_by_hint.get("packages", desc_col)
    wt_col = col_by_hint.get("gross_weight", max(0, n_cols - 2))
    vol_col = col_by_hint.get("measurement", n_cols - 1)

    cargo_blocks: list[CargoBlock] = []

    # 1. Primary goods_item columnar_row(s)
    for g in goods_list:
        if not isinstance(g, Mapping):
            continue
        m_lines = [str(m) for m in (g.get("marksAndNumbers") or [])]
        p_lines: list[str] = []
        for pk in g.get("numberAndTypeOfPackages") or []:
            if isinstance(pk, Mapping):
                qty = pk.get("packageQuantity")
                fam = str(pk.get("typeOfPackages") or pk.get("packageFamily") or "PKGS").replace("_", " ")
                mat = str(pk.get("packageMaterial") or "").replace("_", " ")
                parts = [str(qty) if qty is not None else "", mat, fam]
                p_lines.append(" ".join(x for x in parts if x))

        d_lines: list[str] = []
        if persona.operational_verbosity != "terse":
            d_lines.append(rng.choice(["SHIPPER'S LOAD, STOW AND COUNT", "SAID TO CONTAIN (S.T.C.)", "SHIPPER'S LOAD AND COUNT"]))
        if g.get("description"):
            d_lines.append(str(g["description"]).strip())
        if g.get("hsCodes"):
            d_lines.append("HS CODE: " + ", ".join(str(h) for h in g["hsCodes"]))
        orig_obj = g.get("origin")
        if isinstance(orig_obj, Mapping) and orig_obj.get("name"):
            d_lines.append(f"COUNTRY OF ORIGIN: {orig_obj['name']}")
        for dg in g.get("dangerousGoods") or []:
            if isinstance(dg, Mapping):
                dg_bits = []
                if dg.get("unNumber"):
                    dg_bits.append(f"UN {dg['unNumber']}")
                if dg.get("hazardCategory"):
                    dg_bits.append(f"CLASS {dg['hazardCategory']}")
                if dg.get("packingGroupCategory"):
                    pg_map = {"HIGH_DANGER": "I", "MEDIUM_DANGER": "II", "LOW_DANGER": "III"}
                    pg_s = pg_map.get(str(dg["packingGroupCategory"]).upper(), str(dg["packingGroupCategory"]))
                    dg_bits.append(f"PG {pg_s}")
                fp = dg.get("flashPoint")
                if isinstance(fp, Mapping) and fp.get("value") is not None:
                    dg_bits.append(f"FLASH POINT {fp['value']} C")
                if dg_bits:
                    d_lines.append("IMDG: " + " / ".join(dg_bits))
        for hi in g.get("handlingInstructions") or []:
            d_lines.append(str(hi))

        w_lines: list[str] = []
        gw = g.get("grossWeight")
        if isinstance(gw, Mapping) and gw.get("value") is not None:
            w_lines.append(_fmt_weight(float(gw["value"]), str(gw.get("unit") or "KGS"), conv.weight_style))
        nw = g.get("netWeight")
        if isinstance(nw, Mapping) and nw.get("value") is not None:
            # Place NET WT on a single unwrapped line in description column so narrow weight columns never split cue from value!
            d_lines.append("NET WT: " + _fmt_weight(float(nw["value"]), str(nw.get("unit") or "KGS"), conv.weight_style))

        v_lines: list[str] = []
        vol = g.get("volume")
        if isinstance(vol, Mapping) and vol.get("value") is not None:
            v_lines.append(_fmt_volume(float(vol["value"]), str(vol.get("unit") or "CBM"), conv.volume_style))

        col_buckets: dict[int, list[str]] = {}
        for ci, ls in ((marks_col, m_lines), (pkgs_col, p_lines), (desc_col, d_lines), (wt_col, w_lines), (vol_col, v_lines)):
            if ls:
                col_buckets.setdefault(ci, []).extend(ls)
        col_cells = [
            ColumnCell(
                col_idx=ci,
                lines=ls,
                align="right" if ci in (wt_col, vol_col) and ci != desc_col else "left",
            )
            for ci, ls in sorted(col_buckets.items())
        ]
        if col_cells:
            cargo_blocks.append(
                CargoBlock(
                    record_type="goods_item",
                    layout_mode="columnar_row",
                    vertical_anchor="top_flow",
                    column_cells=col_cells,
                )
            )

    # 2. Catch any mandatory facts whose dedicated cover box didn't exist on this blank form!
    fallback_clauses: list[str] = []
    if bl_no and "bl_number" not in placed_roles:
        fallback_clauses.append(f"B/L NUMBER: {bl_no}")
    if bk_no and "booking_ref" not in placed_roles:
        fallback_clauses.append(f"BOOKING REF: {bk_no}")
    if mbl_no and "master_bl" not in placed_roles:
        fallback_clauses.append(f"MASTER B/L: {mbl_no}")
    if orig_bl and "orig_bl" not in placed_roles:
        fallback_clauses.append(f"ORIGINAL B/L: {orig_bl}")
    if vv_combined and "vessel" not in placed_roles:
        fallback_clauses.append(f"VESSEL/VOYAGE: {vv_combined}")
    elif voy and "voyage" not in placed_roles:
        fallback_clauses.append(f"VOYAGE: {voy}")
    if imo and "imo" not in placed_roles:
        fallback_clauses.append(f"IMO: {imo}")
    if scac and "scac_code" not in placed_roles:
        fallback_clauses.append(f"SCAC: {scac}")
    if isinstance(route, Mapping):
        for rkey, rrole, rlbl in (
            ("placeOfReceipt", "place_receipt", "PLACE OF RECEIPT"),
            ("portOfLoading", "port_loading", "PORT OF LOADING"),
            ("transshipmentPort", "transshipment", "TRANSSHIPMENT VIA"),
            ("portOfDischarge", "port_discharge", "PORT OF DISCHARGE"),
            ("placeOfDelivery", "place_delivery", "PLACE OF DELIVERY"),
            ("finalDestination", "final_dest", "FINAL DESTINATION"),
        ):
            if rrole not in placed_roles and isinstance(route.get(rkey), Mapping) and route[rkey].get("name"):
                fallback_clauses.append(f"{rlbl}: {' '.join(_fmt_location(route[rkey], conv.port_country_style))}")
    if sm_str and "service_mode" not in placed_roles:
        fallback_clauses.append(f"SERVICE MODE: {sm_str}")
    if ob_date_str and "on_board_date" not in placed_roles:
        fallback_clauses.append(f"CLEAN SHIPPED ON BOARD {ob_date_str}")
    if issue_place and "issue_place" not in placed_roles:
        fallback_clauses.append(f"PLACE OF ISSUE: {issue_place}")
    if issue_date_str and "issue_date" not in placed_roles:
        fallback_clauses.append(f"DATE OF ISSUE: {issue_date_str}")
    if also_notify_lines and "also_notify" not in placed_roles:
        fallback_clauses.append("ALSO NOTIFY: " + ", ".join(also_notify_lines))
    if fwd_lines and "forwarding_agent" not in placed_roles:
        fallback_clauses.append("FORWARDING AGENT: " + ", ".join(fwd_lines))
    if deliv_agent_lines and "delivery_agent" not in placed_roles:
        fallback_clauses.append("FOR DELIVERY APPLY TO: " + ", ".join(deliv_agent_lines))
    if consol_lines:
        fallback_clauses.append("CONSOLIDATOR: " + ", ".join(consol_lines))
    if pay_place and "freight_payment_place" not in placed_roles:
        fallback_clauses.append(f"FREIGHT PAYABLE AT: {pay_place}")
    fallback_clauses.extend(cargo_party_id_lines)

    # 3. Equipment distribution across cover vs rider (lossless `equipment_table`!)
    cover_ctrs: list[int] = []
    rider_ctrs: list[int] = []
    n_c = len(containers)
    if n_c > 0:
        if persona.rider_disclosure_mode == "cover_only" or n_c == 1:
            cover_ctrs = list(range(n_c))
        elif persona.rider_disclosure_mode == "rider_only":
            rider_ctrs = list(range(n_c))
        elif persona.rider_disclosure_mode == "genuine_split" and n_c >= 2:
            split_at = max(1, min(2, n_c // 2))
            cover_ctrs = list(range(split_at))
            rider_ctrs = list(range(split_at, n_c))
        else:
            cover_ctrs = list(range(min(2, n_c)))
            rider_ctrs = list(range(n_c))

    if cover_ctrs:
        cargo_blocks.append(
            CargoBlock(
                record_type="equipment_table",
                layout_mode="equipment_table",
                vertical_anchor="top_flow",
                gap_lines_before=1,
                equipment_table=EquipmentTableSpec(
                    header_line="CONTAINER / SIZE / SEAL / PKGS" if n_c >= 2 else "",
                    span_col_start=0,
                    span_col_end=n_cols - 1,
                    container_indices=cover_ctrs,
                    include_totals_row=(len(cover_ctrs) >= 2 and not rider_ctrs),
                ),
            )
        )

    if fallback_clauses:
        cargo_blocks.append(
            CargoBlock(
                record_type="clause",
                layout_mode="span_band",
                vertical_anchor="top_flow",
                gap_lines_before=1,
                span_col_start=0,
                span_col_end=n_cols - 1,
                span_lines=fallback_clauses,
            )
        )

    # 4. Bottom-pinned summary / freight / operational band (~24% real rate!)
    summary_lines: list[str] = []
    if pay_arr:
        summary_lines.append(f"OCEAN FREIGHT {pay_arr}")
    if orig_str and "num_originals" not in placed_roles:
        summary_lines.append(f"NUMBER OF ORIGINALS: {orig_str}")
    if persona.operational_verbosity == "detailed":
        summary_lines.append("14 DAYS COMBINED FREE DEMURRAGE AND DETENTION AT DESTINATION")
    if summary_lines:
        cargo_blocks.append(
            CargoBlock(
                record_type="summary",
                layout_mode="span_band",
                vertical_anchor="bottom_pinned" if persona.cargo_bottom_pin_mode != "none" else "top_flow",
                gap_lines_before=1,
                span_col_start=0,
                span_col_end=n_cols - 1,
                span_lines=summary_lines,
            )
        )

    if not cargo_blocks:
        cargo_blocks.append(
            CargoBlock(
                record_type="clause",
                layout_mode="span_band",
                vertical_anchor="top_flow",
                span_col_start=0,
                span_col_end=n_cols - 1,
                span_lines=["SHIPPER'S LOAD, STOW AND COUNT"],
            )
        )

    # 5. Freight compartment (~20% itemized ledger when monetary grid exists, else ~39% text_only / ~61% empty!)
    if blank.freight_region_id and pay_arr:
        pay_mode_v = "COLLECT" if pay_arr == "COLLECT" else "PREPAID"
        if persona.freight_ledger_mode == "ledger" and len(blank.freight_columns) >= 3:
            qty_c = float(max(1, len(containers)))
            first_sz = str(containers[0].get("sizeCategory") or "") if containers else ""
            basis_c = "40'HC" if "FORTY" in first_sz.upper() else ("20'GP" if "TWENTY" in first_sz.upper() else "PER BL")
            if basis_c == "PER BL":
                qty_c = 1.0
            of_rate = float(rng.choice([1450.0, 1850.0, 2200.0, 2650.0]))
            thc_rate = float(rng.choice([185.0, 210.0, 245.0]))
            doc_rate = float(rng.choice([55.0, 75.0, 95.0]))
            freight_plan = FreightPlan(
                mode="ledger",
                rows=[
                    FreightRow(
                        charge_description="OCEAN FREIGHT",
                        basis=basis_c,
                        rate=of_rate,
                        qty=qty_c,
                        currency="USD",
                        amount=round(of_rate * qty_c, 2),
                        pay_mode=pay_mode_v,  # type: ignore[arg-type]
                    ),
                    FreightRow(
                        charge_description="TERMINAL HANDLING CHARGE",
                        basis=basis_c,
                        rate=thc_rate,
                        qty=qty_c,
                        currency="USD",
                        amount=round(thc_rate * qty_c, 2),
                        pay_mode=pay_mode_v,  # type: ignore[arg-type]
                    ),
                    FreightRow(
                        charge_description="DOCUMENTATION FEE",
                        basis="PER BL",
                        rate=doc_rate,
                        qty=1.0,
                        currency="USD",
                        amount=doc_rate,
                        pay_mode=pay_mode_v,  # type: ignore[arg-type]
                    ),
                ],
                summary_lines=[f"FREIGHT {pay_mode_v}"],
            )
        elif rng.random() < 0.39:
            freight_plan = FreightPlan(mode="text_only", summary_lines=[f"FREIGHT {pay_mode_v}"])
        else:
            freight_plan = FreightPlan(mode="empty")
    else:
        freight_plan = FreightPlan(mode="empty")

    rider_plan = RiderPlan(
        disclosure_mode=persona.rider_disclosure_mode if rider_ctrs else "cover_only",
        cover_container_indices=cover_ctrs,
        rider_container_indices=rider_ctrs,
        repeat_header_roles=["bl_number", "page_number", "vessel_voyage", "port_loading", "port_discharge", "signature"],
        cover_continuation_notice="CONTINUED ON ATTACHED RIDER SHEET",
    )

    stamps: list[FreeStamp] = []
    if pay_arr and rng.random() < 0.30:
        stamps.append(FreeStamp(text=f"FREIGHT {pay_arr}", zone="cargo_lower_right", boxed=True))

    return ClerkExecutionPlan(
        clerk_convention=conv,
        cover_entries=cover_entries,
        cargo_blocks=cargo_blocks,
        freight_plan=freight_plan,
        rider_plan=rider_plan,
        free_stamps=stamps,
    )
