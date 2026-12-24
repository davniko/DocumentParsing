"""Automated Varied Native Flow v6.1 Blank-Form + Open-Canvas Clerk Renderer.

Decouples synthetic Bill of Lading realization into two physically faithful layers
driven by the empirical distributions measured on our `1,468` leak-free real B/Ls:

  1. **Layer 1 — Blank Carrier / NVOCC Form (Native Flow v6.1 Guillotine Tree):**
     Walks Flow v6.1 (`best_ep = 700`)'s generated Guillotine leaf tree directly
     (`upper_left`, `upper_right`, `route`, `cargo`, `mid_freight`, `footer`) with
     tiny pre-printed captions (`5.2-6.0pt`), authentic carrier legal receipt /
     disclaimer / jurisdiction prose, optional rotated margin text, and ~21% empty
     optional boxes.
  2. **Layer 2 — Automated Varied Open-Canvas Clerk Overlay:**
     Selects an shipment-appropriate clerk archetype from **8 distinct real-world
     styles** (`edi_80col_mono`, `open_canvas_mid_table`, `bottom_slash_strip`,
     `maersk_space_strip`, `sparse_vrules_overlay`, `left_col_stacked`,
     `rider_summary_cover`, `breakbulk_open`) plus orthogonal real-data-calibrated
     micro-placement axes:
       - Party VAT/TRN/TIN placement (`inline_below`, `in_cargo`, `top_right`,
         `bottom_right`, `both`)
       - `FREIGHT PREPAID/COLLECT` band (`80%` loose in cargo vs `20%` footer box)
       - `SHIPPED ON BOARD` placement (`62%` footer, `34%` floating/border-crossing
         in cargo, `4%` upper)
       - Contrasting clerk font (`monospace`, `sans_bold`, `sans_reg`, `serif`)
       - Strict `DocSurfaceProfile` intra-doc uniformity & R35 negotiability rules.
"""

from __future__ import annotations

import html
import random
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from document_ocr.synthesis.direct_layout.html_realizer import (
    V30_DG_HC_MAP,
    _wrap_address_lines,
)
from document_ocr.synthesis.direct_layout.open_vocab_entities import (
    compose_particulars_disclaimer,
    compose_witness_clause,
    sample_modular_legal_clauses,
)
from document_ocr.synthesis.direct_layout.seal_ownership import owned_caption
from document_ocr.synthesis.flow_v6.bounds import FLOW_V6_FIT_MARKER
from document_ocr.synthesis.flow_v6.guillotine_schema import (
    HEADER_SCALE_MAX,
    HEADER_SCALE_MIN,
    OUTER_BORDER_MAX,
    OUTER_BORDER_MIN,
    GuillotineFlatNode,
    GuillotinePageRecord,
    denormalize_log_weight,
    log_weights_to_ratios,
    resolve_flat_tree_boxes,
)
from document_ocr.synthesis.flow_v6.planner_6a_v61 import PlannedGuillotineDocument
from document_ocr.synthesis.flow_v6.renderer_6c_v61 import (
    _CARGO_COL_HDRS,
    _CARRIER_HQ_LINES,
    _P0_BOX_NUMS,
    _PARTY_CAPS,
    _build_cargo_party_id_lines,
)
from document_ocr.synthesis.flow_v6.surface_profile import DocSurfaceProfile

CLERK_ARCHETYPES: tuple[str, ...] = (
    "edi_80col_mono",
    "open_canvas_mid_table",
    "bottom_slash_strip",
    "maersk_space_strip",
    "sparse_vrules_overlay",
    "left_col_stacked",
    "rider_summary_cover",
    "breakbulk_open",
)

_CLERK_PALETTES: tuple[dict[str, str], ...] = (
    {
        "name": "classic_black",
        "border": "#1e293b",
        "cap": "#334155",
        "accent": "#0f172a",
        "hdr_bg": "#f8fafc",
        "form_font": "'Liberation Sans', Arial, sans-serif",
    },
    {
        "name": "teal_liner",
        "border": "#2b7a78",
        "cap": "#1e6563",
        "accent": "#175957",
        "hdr_bg": "#f2f9f9",
        "form_font": "'Liberation Sans', Arial, sans-serif",
    },
    {
        "name": "navy_ocean",
        "border": "#1e3a5f",
        "cap": "#1e3a5f",
        "accent": "#0f294a",
        "hdr_bg": "#f1f5f9",
        "form_font": "'Liberation Sans', Arial, sans-serif",
    },
    {
        "name": "slate_editorial",
        "border": "#374151",
        "cap": "#4b5563",
        "accent": "#111827",
        "hdr_bg": "#f9fafb",
        "form_font": "'Liberation Serif', Georgia, serif",
    },
    {
        "name": "blue_digital",
        "border": "#1d4ed8",
        "cap": "#1e40af",
        "accent": "#1e3a8a",
        "hdr_bg": "#eff6ff",
        "form_font": "'DejaVu Sans', 'Liberation Sans', sans-serif",
    },
    {
        "name": "charcoal_swiss",
        "border": "#27272a",
        "cap": "#3f3f46",
        "accent": "#18181b",
        "hdr_bg": "#f4f4f5",
        "form_font": "'Liberation Sans', Helvetica, sans-serif",
    },
)

_CLERK_TYPED_FONTS: tuple[tuple[str, str, str], ...] = (
    ("mono_bold", "'Liberation Mono', 'Courier New', monospace", "700"),
    ("sans_bold", "'Liberation Sans', Arial, sans-serif", "700"),
    ("sans_reg", "'Liberation Sans', Arial, sans-serif", "400"),
    ("serif_reg", "'Liberation Serif', Georgia, serif", "400"),
)

_COMMERCIAL_CLAUSES_CONTAINER: tuple[str, ...] = (
    "SAID TO CONTAIN",
    "SHIPPER'S LOAD, STOW AND COUNT",
    "PARTICULARS FURNISHED BY SHIPPER",
    "14 DAYS COMBINED FREE DEMURRAGE & DETENTION AT DESTINATION",
    "ALL DESTINATION THC / LOCAL CHARGES FOR CONSIGNEE'S ACCOUNT",
    "CLEAN ON BOARD",
    "CARRIER NOT RESPONSIBLE FOR WEIGHT, QUALITY OR CONTENTS",
    "CONTAINER(S) TO BE RETURNED EMPTY & CLEAN TO CARRIER DEPOT",
)

_COMMERCIAL_CLAUSES_BREAKBULK: tuple[str, ...] = (
    "SAID BY SHIPPER TO CONTAIN",
    "SHIPPER'S WEIGHT, MEASURE AND COUNT",
    "PARTICULARS FURNISHED BY SHIPPER",
    "ALL DESTINATION PORT & HANDLING CHARGES FOR RECEIVER'S ACCOUNT",
    "CLEAN ON BOARD",
    "CARGO STOWED UNDER DECK SUBJECT TO CARRIER OPTION",
)

_RIDER_DEFERRAL_PHRASES: tuple[str, ...] = (
    "*** SEE ATTACHED CONTAINER & EQUIPMENT RIDER SHEET ***",
    "CONTAINER & SEAL PARTICULARS AS PER ATTACHED LIST",
    "EQUIPMENT ALLOCATION CONTINUED ON ATTACHED SHEET",
    "FOR FULL CONTAINER / SEAL DETAILS REFER TO ATTACHED RIDER",
)

_JURISDICTION_CLAUSES: tuple[str, ...] = (
    (
        "JURISDICTION AND LAW: The contract evidenced by or contained in this Bill of Lading "
        "shall be governed by maritime law and any claim or dispute arising hereunder shall be "
        "determined solely in the courts at the Carrier's principal place of business."
    ),
    (
        "CARRIER'S RESPONSIBILITY: Where the stage of carriage where loss or damage occurred "
        "cannot be proved, Carrier liability shall be governed by the Hague-Visby Rules as "
        "incorporated in the Terms and Conditions on the reverse side hereof."
    ),
    (
        "MERCHANT'S WARRANTY: The Merchant warrants that all marks, numbers, quantities, "
        "weights, measurements, and HS codes furnished in writing are accurate and complete."
    ),
)

_ROTATED_MARGIN_LINES: tuple[str, ...] = (
    "FORM BL-2024-REV4 - SUBJECT TO CARRIER STANDARD TERMS AND CONDITIONS ON REVERSE",
    "CARRIER HEAD OFFICE - MARITIME REGISTRATION & PORT DOCUMENTATION CONTROL COPY",
    "COMBINED TRANSPORT OR PORT TO PORT SHIPMENT - ELECTRONICALLY ISSUED DOCUMENT",
)

_MONTHS_SHORT = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_MONTHS_LONG = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)


def _esc(val: Any) -> str:
    return html.escape(str(val or "").strip(), quote=True)


def _fmt_date(iso_s: Any, style: str) -> str:
    s = str(iso_s or "").strip()
    parts = s.split("-")
    if len(parts) != 3 or not all(p.isdigit() for p in parts):
        return s
    y, m, d = int(parts[0]), int(parts[1]), int(parts[2])
    if not (1 <= m <= 12 and 1 <= d <= 31):
        return s
    if style == "dmy_slash":
        return f"{d:02d}/{m:02d}/{y:04d}"
    if style == "dmy_dot":
        return f"{d:02d}.{m:02d}.{y:04d}"
    if style == "d_mon_y":
        return f"{d:02d} {_MONTHS_LONG[m - 1]} {y:04d}"
    if style == "mon_d_y":
        return f"{_MONTHS_SHORT[m - 1]}-{d:02d}-{y:04d}"
    if style == "d_mon_short":
        return f"{d:02d}.{_MONTHS_SHORT[m - 1].upper()}.{y:04d}"
    return s


@dataclass(frozen=True, slots=True)
class ClerkStylePlan:
    """Coherent document-level clerking decisions sampled appropriately per shipment."""

    archetype: str
    palette: dict[str, str]
    typed_font_name: str
    typed_font_css: str
    typed_weight: str
    pid_placement: str  # "inline_below" | "in_cargo" | "top_right" | "bottom_right" | "both"
    freight_in_cargo: bool
    sob_in_cargo: bool
    sob_crosses_rule: bool
    say_crosses_rule: bool
    numbered_captions: bool
    has_rotated_margin: bool
    date_style: str
    rider_is_slash: bool
    cargo_gap_px: int
    split_top_right: bool
    inline_route_kv: bool
    detailed_freight_rows: bool
    base_typed_pt: float
    base_cap_pt: float


def sample_clerk_style_plan(
    *,
    plan: PlannedGuillotineDocument,
    target: Mapping[str, Any],
    rng: random.Random,
    archetype_override: str | None = None,
) -> ClerkStylePlan:
    """Sample a coherent, shipment-appropriate clerking plan calibrated to Real-1,468."""
    all_ctrs = [c for c in (target.get("containerInformation") or []) if isinstance(c, Mapping)]
    has_ctrs = bool(all_ctrs)
    has_rider_pages = any(
        pg.page_archetype in ("rider_table", "rider_inline") for pg in plan.pages[1:]
    )
    n_p0_ctrs = 0 if (has_rider_pages and plan.n_ctrs_on_p0 == 0) else min(len(all_ctrs), max(1, plan.n_ctrs_on_p0))

    if archetype_override is not None:
        archetype = archetype_override
    elif not has_ctrs:
        archetype = "breakbulk_open"
    elif has_rider_pages and plan.n_ctrs_on_p0 == 0:
        archetype = "rider_summary_cover"
    elif n_p0_ctrs > 5:
        archetype = rng.choices(
            ("bottom_slash_strip", "maersk_space_strip", "left_col_stacked"),
            weights=(0.45, 0.30, 0.25),
            k=1,
        )[0]
    else:
        # Calibrated across all 6 P0 containerized clerk styles (appropriate to form_style)
        fstyle = plan.style.form_style
        if fstyle == "open_text":
            cands = (
                "maersk_space_strip",
                "open_canvas_mid_table",
                "bottom_slash_strip",
                "edi_80col_mono",
            )
            wts = (0.36, 0.26, 0.26, 0.12)
        elif fstyle == "semi_ruled":
            cands = (
                "bottom_slash_strip",
                "open_canvas_mid_table",
                "maersk_space_strip",
                "sparse_vrules_overlay",
                "left_col_stacked",
                "edi_80col_mono",
            )
            wts = (0.28, 0.20, 0.18, 0.14, 0.12, 0.08)
        else:  # ruled_grid
            cands = (
                "edi_80col_mono",
                "bottom_slash_strip",
                "sparse_vrules_overlay",
                "left_col_stacked",
                "open_canvas_mid_table",
                "maersk_space_strip",
            )
            wts = (0.24, 0.22, 0.20, 0.18, 0.10, 0.06)
        archetype = rng.choices(cands, weights=wts, k=1)[0]

    # Pick palette & contrasting clerk font coherently with archetype
    if archetype == "maersk_space_strip":
        palette = rng.choice((_CLERK_PALETTES[4], _CLERK_PALETTES[2], _CLERK_PALETTES[5]))
    elif archetype == "open_canvas_mid_table":
        palette = rng.choice((_CLERK_PALETTES[1], _CLERK_PALETTES[2], _CLERK_PALETTES[0]))
    else:
        palette = rng.choice(_CLERK_PALETTES)

    if archetype == "edi_80col_mono":
        tf_name, tf_css, tf_wt = _CLERK_TYPED_FONTS[0]
    elif archetype == "sparse_vrules_overlay":
        tf_name, tf_css, tf_wt = rng.choice((_CLERK_TYPED_FONTS[3], _CLERK_TYPED_FONTS[2], _CLERK_TYPED_FONTS[0]))
    elif archetype == "maersk_space_strip":
        tf_name, tf_css, tf_wt = rng.choice((_CLERK_TYPED_FONTS[2], _CLERK_TYPED_FONTS[1]))
    else:
        tf_name, tf_css, tf_wt = rng.choices(
            _CLERK_TYPED_FONTS, weights=(0.28, 0.30, 0.28, 0.14), k=1
        )[0]

    # Orthogonal real-data-calibrated micro-placement decisions (from Real-1,468 + Real-149)
    pid_placement = rng.choices(
        ("inline_below", "in_cargo", "top_right", "bottom_right", "both"),
        weights=(0.44, 0.34, 0.07, 0.07, 0.08),
        k=1,
    )[0]
    freight_in_cargo = rng.random() < 0.78
    sob_in_cargo = bool(target.get("shippedOnBoardDate")) and (rng.random() < 0.38)
    sob_crosses_rule = sob_in_cargo and archetype in ("sparse_vrules_overlay", "rider_summary_cover") and (rng.random() < 0.75)
    say_crosses_rule = archetype in ("sparse_vrules_overlay", "rider_summary_cover") and (rng.random() < 0.70)
    numbered_captions = rng.random() < 0.30
    has_rotated_margin = rng.random() < 0.15
    date_style = rng.choice(("iso", "dmy_slash", "dmy_dot", "d_mon_y", "mon_d_y", "d_mon_short"))
    rider_is_slash = rng.random() < 0.25
    cargo_gap_px = rng.choice((12, 18, 26, 34, 44))
    # Calibrated to Real-149 spatial benchmarks:
    # - ~55% split wide P0 top-right header/B/L boxes (guarded by width >= 0.36) so top-right
    #   x >= 0.70 stays natural (~0.042 density) without overcrowding y = 0..16%!
    # - ~45% use inline `Label: Value` in route cells; ~65% split wide footer legal to bottom-right!
    # - Real-149 median OCR box height corresponds to ~8.3-9.2pt typed body & ~5.8-6.4pt captions
    split_top_right = rng.random() < 0.55
    inline_route_kv = rng.random() < 0.45
    detailed_freight_rows = rng.random() < 0.30
    base_typed_pt = round(rng.uniform(8.3, 9.2), 2)
    base_cap_pt = round(rng.uniform(5.8, 6.4), 2)

    return ClerkStylePlan(
        archetype=archetype,
        palette=palette,
        typed_font_name=tf_name,
        typed_font_css=tf_css,
        typed_weight=tf_wt,
        pid_placement=pid_placement,
        freight_in_cargo=freight_in_cargo,
        sob_in_cargo=sob_in_cargo,
        sob_crosses_rule=sob_crosses_rule,
        say_crosses_rule=say_crosses_rule,
        numbered_captions=numbered_captions,
        has_rotated_margin=has_rotated_margin,
        date_style=date_style,
        rider_is_slash=rider_is_slash,
        cargo_gap_px=cargo_gap_px,
        split_top_right=split_top_right,
        inline_route_kv=inline_route_kv,
        detailed_freight_rows=detailed_freight_rows,
        base_typed_pt=base_typed_pt,
        base_cap_pt=base_cap_pt,
    )


def render_clerk_canvas_document_html(
    *,
    plan: PlannedGuillotineDocument,
    target: Mapping[str, Any],
    seed: int = 42,
    blank_only: bool = False,
    archetype_override: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Render a Flow v6.1 Guillotine document via the 2-layer Blank-Form + Automated Clerk engine."""
    rng = random.Random(seed)
    surf = DocSurfaceProfile.sample(rng)
    cplan = sample_clerk_style_plan(
        plan=plan, target=target, rng=rng, archetype_override=archetype_override
    )

    pal = cplan.palette
    border_c = pal["border"]
    cap_c = pal["cap"]
    accent_c = pal["accent"]
    hdr_bg = pal["hdr_bg"]
    form_font = pal["form_font"]
    typed_font = cplan.typed_font_css
    typed_wt = cplan.typed_weight
    tp = cplan.base_typed_pt
    cp = cplan.base_cap_pt

    pts = target.get("parties") or {}
    tr = target.get("transport") or {}
    rt = target.get("route") or {}
    fr = target.get("freight") or {}
    goods = [g for g in (target.get("goodsItemDetails") or []) if isinstance(g, Mapping)]
    all_ctrs = [c for c in (target.get("containerInformation") or []) if isinstance(c, Mapping)]
    has_ctrs = bool(all_ctrs)
    doc_t_raw = str(target.get("documentType") or "BILL_OF_LADING")
    neg_raw = str(target.get("negotiability") or "non_negotiable")
    num_orig_raw = target.get("numberOfOriginals")

    # Determine container assignment per page
    rider_pages = [
        pg.page_index
        for pg in plan.pages[1:]
        if pg.page_archetype in ("rider_table", "rider_inline")
    ]
    n_p0 = len(all_ctrs) if not rider_pages else min(len(all_ctrs), plan.n_ctrs_on_p0)
    if cplan.archetype == "rider_summary_cover" and rider_pages:
        n_p0 = 0
    p0_ctrs = all_ctrs[:n_p0]
    rem_ctrs = all_ctrs[n_p0:]

    def _ctrs_for_page(p_idx: int) -> list[Mapping[str, Any]]:
        if p_idx == 0:
            return p0_ctrs
        if p_idx not in rider_pages or not rem_ctrs:
            return []
        rpos = rider_pages.index(p_idx)
        n_r = len(rider_pages)
        per = (len(rem_ctrs) + n_r - 1) // n_r
        return rem_ctrs[rpos * per : (rpos + 1) * per]

    split_qty_by_ctr: dict[str, int] = {}
    for g in goods:
        for sp in g.get("splitGoodsPlacement") or []:
            if isinstance(sp, Mapping) and sp.get("equipmentIdentifier") and sp.get("packageQuantity") is not None:
                split_qty_by_ctr[str(sp["equipmentIdentifier"]).strip()] = int(sp["packageQuantity"])

    # Primary package formatter for per-container splits
    primary_pkg_tmpl: Mapping[str, Any] = (
        goods[0]["numberAndTypeOfPackages"][0]
        if (goods and goods[0].get("numberAndTypeOfPackages"))
        else {"packageFamily": "PACKAGE"}
    )

    def _pkg_for_qty(qty: int) -> str:
        return surf.format_package_surface({**primary_pkg_tmpl, "packageQuantity": qty})

    # Pre-format goods totals consistently via DocSurfaceProfile
    pkg_lines_all: list[str] = []
    wt_lines_all: list[str] = []
    vol_lines_all: list[str] = []
    for g in goods:
        for pk in g.get("numberAndTypeOfPackages") or []:
            if isinstance(pk, Mapping):
                if pk.get("packageFamily"):
                    pkg_lines_all.append(_esc(surf.format_package_surface(pk)))
                else:
                    pkg_lines_all.append(
                        f"{_esc(pk.get('packageQuantity', ''))} {_esc(pk.get('typeOfPackages') or '')}".strip()
                    )
        gw = surf.format_measure(g.get("grossWeight"))
        if gw:
            wt_lines_all.append(_esc(gw))
        nw = surf.format_measure(g.get("netWeight"))
        if nw:
            wt_lines_all.append(f"NET: {_esc(nw)}")
        vl = surf.format_measure(g.get("volume"))
        if vl:
            vol_lines_all.append(_esc(vl))

    # Proportional per-container weight/volume breakdown strictly summing to shipment total
    per_ctr_wt: dict[str, str] = {}
    per_ctr_vol: dict[str, str] = {}
    if all_ctrs and goods:
        gw_o = goods[0].get("grossWeight")
        vl_o = goods[0].get("volume")
        tot_q = sum(split_qty_by_ctr.get(str(c.get("equipmentIdentifier") or "").strip(), 1) for c in all_ctrs) or len(all_ctrs)
        if isinstance(gw_o, Mapping) and gw_o.get("value") is not None:
            tot_w = float(gw_o["value"])
            rem_w = tot_w
            for i_c, c in enumerate(all_ctrs):
                eid = str(c.get("equipmentIdentifier") or "").strip()
                q_c = split_qty_by_ctr.get(eid, 1)
                w_c = round(rem_w, 2) if i_c == len(all_ctrs) - 1 else round(tot_w * (q_c / tot_q), 2)
                rem_w -= w_c
                per_ctr_wt[eid] = surf.format_measure({"value": max(0.01, w_c), "unit": gw_o["unit"]})
        if isinstance(vl_o, Mapping) and vl_o.get("value") is not None:
            tot_v = float(vl_o["value"])
            rem_v = tot_v
            for i_c, c in enumerate(all_ctrs):
                eid = str(c.get("equipmentIdentifier") or "").strip()
                q_c = split_qty_by_ctr.get(eid, 1)
                v_c = round(rem_v, 2) if i_c == len(all_ctrs) - 1 else round(tot_v * (q_c / tot_q), 2)
                rem_v -= v_c
                per_ctr_vol[eid] = surf.format_measure({"value": max(0.01, v_c), "unit": vl_o["unit"]})

    # Legal boilerplate pool
    legal_clauses = sample_modular_legal_clauses(
        rng,
        count=110,
        is_waybill=(doc_t_raw == "SEA_WAYBILL"),
        is_negotiable=(neg_raw == "negotiable"),
        has_containers=has_ctrs,
    )
    legal_cursor = [0]

    def _next_legal(k: int = 1) -> list[dict[str, str]]:
        out = [legal_clauses[(legal_cursor[0] + j) % len(legal_clauses)] for j in range(k)]
        legal_cursor[0] += k
        return out

    # Cargo-body party IDs when `pid_placement` includes cargo
    ids_in_party_box = cplan.pid_placement in ("inline_below", "top_right", "bottom_right", "both")
    ids_in_cargo = cplan.pid_placement in ("in_cargo", "both")
    cargo_pid_lines = _build_cargo_party_id_lines(target, surf, rng) if ids_in_cargo else []

    # Shared carrier HQ & commercial clause lines (coherent with has_ctrs & sealingParty!)
    hq_pool = _CARRIER_HQ_LINES if has_ctrs else tuple(
        pair for pair in _CARRIER_HQ_LINES if "CONTAINER" not in f"{pair[0]} {pair[1]}".upper()
    )
    hq_a, hq_b = rng.choice(hq_pool or _CARRIER_HQ_LINES)
    jurisdiction_txt = rng.choice(_JURISDICTION_CLAUSES)
    rot_margin_txt = rng.choice(_ROTATED_MARGIN_LINES)
    # Never emit "SHIPPER'S LOAD, STOW AND COUNT" when any container has unattributed seal (`sealingParty=None`)
    # wait: "STOW AND COUNT" without "SEAL" is safe under seal_ownership! Keep strictly seal-neutral!
    comm_pool = _COMMERCIAL_CLAUSES_CONTAINER if has_ctrs else _COMMERCIAL_CLAUSES_BREAKBULK
    chosen_comm = rng.sample(comm_pool, k=min(3, len(comm_pool)))
    fake_ref_lines = [
        f"ORDER NO. {rng.randint(100000, 999999)}",
        f"INVOICE NO. INV-{rng.randint(2023, 2026)}-{rng.randint(1000, 9999)}",
    ]
    include_fake_refs = rng.random() < 0.55

    # Track required Page-0 roles so no target fact is ever dropped across ANY Flow tree
    p0_roles_present = {nd.leaf_role for nd in plan.pages[0].nodes if nd.node_kind == "leaf"}
    da_rendered = [False]
    fa_rendered = [False]
    cons_rendered = [False]
    notify_rendered = [False]
    booking_rendered = [False]
    dates_rendered = [False]
    freight_rendered = [False]
    vessel_rendered = [False]
    por_rendered = [False]
    pdel_rendered = [False]
    show_hdr_sub = rng.random() < 0.35
    show_hdr_hq = rng.random() < 0.35
    split_footer_lr = rng.random() < 0.68
    split_freight_lr = rng.random() < 0.50
    sep_char = "•" if rng.random() < 0.60 else "-"
    deg_sym = "°" if rng.random() < 0.65 else "DEG "

    def _format_service_mode_str() -> str:
        sm = target.get("serviceMode")
        if not isinstance(sm, Mapping):
            return ""
        lm = str(sm.get("loadMode") or "")
        lm_s = "FCL/FCL" if lm == "FULL_CONTAINER_LOAD" else ("LCL/LCL" if lm == "LESS_THAN_CONTAINER_LOAD" else lm.replace("_", " "))
        rec = str(sm.get("receiptStage") or "")
        dlv = str(sm.get("deliveryStage") or "")
        st_s = f"{rec}/{dlv}" if (rec and dlv) else (rec or dlv)
        return f"{lm_s} - {st_s}" if (lm_s and st_s) else (lm_s or st_s)

    sm_str = _format_service_mode_str()

    # Check if all seals share one explicit sealingParty for mid-canvas table column header
    def _seal_col_header(ctrs: list[Mapping[str, Any]]) -> str:
        parties = {
            str(s["sealingParty"])
            for c in ctrs
            for s in (c.get("seals") or [])
            if isinstance(s, Mapping) and s.get("sealingParty")
        }
        if len(parties) == 1:
            sp = next(iter(parties))
            return {
                "SHIPPER": "Shipper's Seal",
                "CARRIER": "Carrier Seal",
                "CUSTOMS": "Customs Seal",
                "TERMINAL_OR_AGENT": "Agent Seal",
                "INSPECTION_AGENCY": "Inspection Seal",
            }.get(sp, "Seal No.")
        return "Seal No."

    def _party_body_and_corner(role_k: str, party: Any, emit_ids: bool, *, is_consignee: bool = False) -> tuple[str, str]:
        """Return `(top_right_corner_html, body_html)` supporting authentic corner VAT micro-placement."""
        if blank_only:
            return "", ""
        lines: list[str] = []
        corner_tr = ""
        corner_br = ""
        has_party = isinstance(party, Mapping) and bool(party)

        if is_consignee and neg_raw == "negotiable":
            cng_nm_u = str(party.get("name") or "").upper() if has_party else ""
            if not has_party or not cng_nm_u.strip():
                return "", "<div class='clk-typed'><span class='clk-name'>TO ORDER</span></div>"
            if "ORDER" not in cng_nm_u:
                to_pref = rng.choice(("TO ORDER OF", "TO THE ORDER OF"))
                if rng.random() < 0.50:
                    lines.append(f"<span class='clk-name'>{to_pref} {_esc(party['name'])}</span>")
                else:
                    lines.append(f"<span class='clk-name'>{to_pref}</span>")
                    lines.append(f"<span class='clk-name'>{_esc(party['name'])}</span>")
            else:
                lines.append(f"<span class='clk-name'>{_esc(party['name'])}</span>")
        elif has_party and party.get("name"):
            lines.append(f"<span class='clk-name'>{_esc(party['name'])}</span>")

        if not has_party:
            return "", ""

        if party.get("addressLine"):
            for al in _wrap_address_lines(str(party["addressLine"]), max_line_chars=56):
                lines.append(_esc(al))

        if emit_ids:
            pc = str(party.get("country") or "")
            pids = [p for p in (party.get("partyIdentifiers") or []) if isinstance(p, Mapping) and p.get("value")]
            for i_p, pid in enumerate(pids):
                rv = str(pid["value"]).strip()
                fmt = surf.format_party_id_line(pid, pc, "", role_key=role_k) if pid.get("identifierType") else f"ID: {rv}"
                if rv and rv in fmt and len(rv) <= 38:
                    pfx, sfx = fmt.split(rv, 1)
                    id_h = f"{_esc(pfx)}<span class='v6-nowrap'>{_esc(rv)}</span>{_esc(sfx)}"
                else:
                    id_h = _esc(fmt)
                # Corner micro-placement on first ID when enabled for Shipper/Consignee/Notify!
                if i_p == 0 and role_k in ("shipper", "consignee", "notify") and cplan.pid_placement == "top_right":
                    corner_tr = f"<span class='clk-corner-tr'>{id_h}</span>"
                elif i_p == 0 and role_k in ("shipper", "consignee") and cplan.pid_placement == "bottom_right":
                    corner_br = f"<div class='clk-corner-br'>{id_h}</div>"
                else:
                    lines.append(id_h)

        cd = party.get("contactDetails") or {}
        if isinstance(cd, Mapping):
            tel_lbl = surf.tel_label_for_party(role_k)
            if cd.get("contactName"):
                lines.append(f"{surf.doc_attn_lbl} {_esc(cd['contactName'])}")
            for ph in cd.get("phoneNumbers") or []:
                lines.append(f"{tel_lbl} <span class='v6-nowrap'>{_esc(ph)}</span>")
            for em in cd.get("emailAddresses") or []:
                lines.append(f"{surf.doc_email_lbl} {_esc(em)}")
            for wb in cd.get("websiteUrls") or []:
                lines.append(_esc(wb))

        body = f"<div class='clk-typed'>{'<br/>'.join(lines)}</div>{corner_br}" if (lines or corner_br) else ""
        return corner_tr, body

    def _build_goods_narrative_lines(*, include_marks: bool = False) -> list[str]:
        out: list[str] = []
        if include_marks:
            m_all = [str(m) for g in goods for m in (g.get("marksAndNumbers") or []) if m]
            if m_all:
                out.append(f"MARKS: {', '.join(_esc(m) for m in m_all)}")
        for g in goods:
            if g.get("description"):
                out.append(f"<span class='clk-name'>{_esc(g['description'])}</span>")
            hs_l = [str(h) for h in (g.get("hsCodes") or []) if h]
            if hs_l:
                hs_f = ", ".join(f"<span class='v6-nowrap'>{_esc(surf.format_hs_code(h))}</span>" for h in hs_l)
                out.append(f"{_esc(surf.hs_lbl)} {hs_f}")
            ori = g.get("origin")
            if isinstance(ori, Mapping) and (ori.get("name") or ori.get("identifier")):
                o_bits = [b for b in (ori.get("name"), ori.get("identifier")) if b]
                out.append(f"ORIGIN: {_esc(' / '.join(str(x) for x in o_bits))}")
            for dg in g.get("dangerousGoods") or []:
                if isinstance(dg, Mapping):
                    dg_bits: list[str] = []
                    if dg.get("unNumber"):
                        dg_bits.append(f"UN {_esc(dg['unNumber'])}")
                    if dg.get("hazardCategory"):
                        dg_bits.append(f"IMDG CLASS {V30_DG_HC_MAP.get(str(dg['hazardCategory']), str(dg['hazardCategory']))}")
                    pg_m = {"GREAT_DANGER": "PG I", "MEDIUM_DANGER": "PG II", "MINOR_DANGER": "PG III"}
                    if dg.get("packingGroupCategory"):
                        dg_bits.append(pg_m.get(str(dg["packingGroupCategory"]), str(dg["packingGroupCategory"])))
                    fp = dg.get("flashPoint")
                    if isinstance(fp, Mapping) and isinstance(fp.get("temperature"), Mapping) and fp["temperature"].get("value") is not None:
                        tu = "C" if str(fp["temperature"].get("unit") or "C").lower().startswith("c") else "F"
                        dg_bits.append(f"FLASHPOINT {_esc(fp['temperature']['value'])} {tu}")
                    if dg_bits:
                        out.append(f"<span class='clk-name'>{' / '.join(dg_bits)}</span>")
            for hi in g.get("handlingInstructions") or []:
                out.append(f"HANDLING: {_esc(hi)}")
        for c in p0_ctrs:
            ts = c.get("temperatureSetpoint")
            if isinstance(ts, Mapping) and ts.get("value") is not None:
                tu = f"{deg_sym}C" if str(ts.get("unit") or "C").lower().startswith("c") else f"{deg_sym}F"
                out.append(f"<span class='clk-name'>SET TEMPERATURE: {_esc(ts['value'])} {tu} (REEFER)</span>")
                break
        # Emit any required party / route fact omitted by this sampled Flow tree!
        if pts.get("notifyParties") and "notify" not in p0_roles_present and not notify_rendered[0]:
            notify_rendered[0] = True
            for np_f in pts["notifyParties"]:
                if isinstance(np_f, Mapping):
                    if np_f.get("sameAs") and not np_f.get("name"):
                        out.append("NOTIFY PARTY: SAME AS CONSIGNEE")
                    else:
                        _, nb_f = _party_body_and_corner("notify", np_f, True)
                        if nb_f:
                            out.append(f"NOTIFY PARTY: {nb_f}")
        if pts.get("consolidator") and not cons_rendered[0] and "consolidator" not in p0_roles_present and "export_refs_aux" not in p0_roles_present and "carrier_notice_aux" not in p0_roles_present:
            cons_rendered[0] = True
            _, cb_f = _party_body_and_corner("consolidator", pts["consolidator"], True)
            if cb_f:
                out.append(f"CONSOLIDATOR: {cb_f}")
        if rt.get("placeOfReceipt") and "place_of_receipt" not in p0_roles_present and not por_rendered[0]:
            por_rendered[0] = True
            out.append(f"PLACE OF RECEIPT: {_esc(surf.format_location(rt['placeOfReceipt']))}")
        if (rt.get("placeOfDelivery") or rt.get("finalDestination")) and "place_of_delivery" not in p0_roles_present and not pdel_rendered[0]:
            pdel_rendered[0] = True
            if rt.get("placeOfDelivery"):
                out.append(f"PLACE OF DELIVERY: {_esc(surf.format_location(rt['placeOfDelivery']))}")
            if rt.get("finalDestination"):
                out.append(f"FINAL DESTINATION: {_esc(surf.format_location(rt['finalDestination']))}")
        if rt.get("transshipmentPort") and "port_of_discharge" not in p0_roles_present:
            out.append(f"TRANSSHIPMENT PORT: {_esc(surf.format_location(rt['transshipmentPort']))}")
        if not vessel_rendered[0] and "vessel_voyage" not in p0_roles_present and "port_of_loading" not in p0_roles_present:
            v_fb = " / ".join(str(x) for x in (tr.get("vesselName"), tr.get("voyageNumber")) if x)
            if v_fb:
                vessel_rendered[0] = True
                out.append(f"OCEAN VESSEL / VOYAGE: {_esc(v_fb)}")
        out.extend(cargo_pid_lines)
        return out

    def _build_lower_cargo_commercial_lines() -> list[str]:
        """Commercial references & standard shipper clauses placed mid-lower in cargo canvas."""
        out_c: list[str] = []
        if include_fake_refs:
            out_c.extend(_esc(r_l) for r_l in fake_ref_lines)
        out_c.extend(_esc(cl) for cl in chosen_comm[:3])
        return out_c

    def _say_line() -> str:
        if has_ctrs:
            sz0 = surf.format_eq_size_type(all_ctrs[0])
            return f"SAY: {len(all_ctrs)} ({sz0}) CONTAINER(S) ONLY - {chosen_comm[0]}"
        pk0 = pkg_lines_all[0] if pkg_lines_all else "CARGO AS ABOVE"
        return f"SAY: {pk0} ONLY - {chosen_comm[0]}"

    def _loose_freight_sob_lines() -> list[str]:
        out: list[str] = []
        if cplan.sob_in_cargo and target.get("shippedOnBoardDate") and not cplan.sob_crosses_rule:
            dates_rendered[0] = True
            v_str = " / ".join(str(x) for x in (tr.get("vesselName"), tr.get("voyageNumber")) if x)
            out.append(
                f"<span class='clk-name'>SHIPPED ON BOARD:</span> "
                f"<span class='v6-nowrap'>{_esc(_fmt_date(target['shippedOnBoardDate'], cplan.date_style))}</span>"
                + (f" &nbsp; {_esc(v_str)}" if v_str else "")
            )
        if cplan.freight_in_cargo:
            arr = str(fr.get("paymentArrangement") or "").replace("_", " ").upper()
            fpl = surf.format_location(fr.get("paymentPlace"))
            if arr or fpl:
                freight_rendered[0] = True
                f_bit = f"FREIGHT {arr}" if arr else ""
                p_bit = f"PAYABLE AT {fpl.upper()}" if fpl else ""
                wb_bit = " &nbsp;&nbsp; Sea Waybill" if doc_t_raw == "SEA_WAYBILL" else ""
                out.append(f"<span class='clk-name'>{_esc(' - '.join(b for b in (f_bit, p_bit) if b))}</span>{wb_bit}")
        return out

    def _render_cargo_canvas(
        col_nodes: list[GuillotineFlatNode],
        ratios: list[float],
        pg_ctrs: list[Mapping[str, Any]],
    ) -> str:
        # Column header strip strictly obeying Flow v6.1's exact learned column ratios!
        hdr_spans: list[str] = []
        for nd, frac in zip(col_nodes, ratios, strict=True):
            rl = nd.leaf_role
            if not has_ctrs and rl in ("cargo_col_marks", "cargo_col_container", "cargo_col_seal"):
                lbl = "MARKS &amp; NOS."
            else:
                lbl = rng.choice(_CARGO_COL_HDRS.get(rl, ("PARTICULARS",)))
            hdr_spans.append(f"<span style='width:{frac * 100:.4f}%;'>{lbl}</span>")

        arch = cplan.archetype
        show_vrules = arch in ("sparse_vrules_overlay", "left_col_stacked", "rider_summary_cover")
        vrules_html = ""
        if show_vrules:
            acc = 0.0
            r_spans: list[str] = []
            for frac in ratios[:-1]:
                acc += frac * 100.0
                r_spans.append(f"<span style='left:{acc:.4f}%;'></span>")
            vrules_html = f"<div class='f-cargo-vrules'>{''.join(r_spans)}</div>"

        if blank_only:
            return (
                f"<div class='f-cargo-open' {FLOW_V6_FIT_MARKER} data-node='cargo_canvas'>"
                f"<div class='f-cargo-hdr'>{''.join(hdr_spans)}</div>"
                f"<div class='f-cargo-canvas'>{vrules_html}</div></div>"
            )

        marks_all = [str(m) for g in goods for m in (g.get("marksAndNumbers") or []) if m]
        desc_top_lines = _build_goods_narrative_lines(include_marks=False)
        lower_comm_lines = _build_lower_cargo_commercial_lines()
        desc_lines = desc_top_lines + lower_comm_lines
        # Spaced description column for vertical-rule / stacked / rider / breakbulk styles
        # (mirrors Real-149's authentic mid-lower cargo reference & clause band at y=58-68%)
        desc_spaced_html = "<br/>".join(desc_top_lines) + (
            f"<div style='margin-top:{cplan.cargo_gap_px}px;'>{'<br/>'.join(lower_comm_lines)}</div>"
            if lower_comm_lines
            else ""
        )
        loose_bot = _loose_freight_sob_lines()

        # Build column content strictly in Flow v6.1's exact left-to-right column order
        # so typed content ALWAYS aligns beneath the exact Flow column header above it!
        def _aligned_flex_row(
            *,
            marks_html: str,
            pkgs_html: str,
            desc_html: str,
            wt_html: str,
            vol_html: str,
            ctr_html: str = "",
            seal_html: str = "",
            cls_name: str = "clk-flex-top",
        ) -> str:
            divs: list[str] = []
            used_marks = used_pkgs = used_desc = used_wt = used_vol = False
            for nd, frac in zip(col_nodes, ratios, strict=True):
                rl = nd.leaf_role
                cell_h = "&nbsp;"
                align_s = ""
                if rl == "cargo_col_marks" and not used_marks:
                    cell_h = marks_html or "&nbsp;"
                    used_marks = True
                elif rl == "cargo_col_container":
                    cell_h = ctr_html or (marks_html if not used_marks else "&nbsp;")
                    if not ctr_html and not used_marks:
                        used_marks = True
                elif rl == "cargo_col_seal":
                    cell_h = seal_html or "&nbsp;"
                elif rl == "cargo_col_packages" and not used_pkgs:
                    cell_h = pkgs_html or "&nbsp;"
                    used_pkgs = True
                elif rl == "cargo_col_description" and not used_desc:
                    cell_h = desc_html or "&nbsp;"
                    used_desc = True
                elif rl == "cargo_col_weight" and not used_wt:
                    cell_h = wt_html or "&nbsp;"
                    align_s = "text-align:right;"
                    used_wt = True
                elif rl == "cargo_col_measurement" and not used_vol:
                    cell_h = vol_html or "&nbsp;"
                    align_s = "text-align:right;"
                    used_vol = True
                divs.append(
                    f"<div style='width:{frac * 100:.4f}%;padding:0 4px;{align_s}'>{cell_h}</div>"
                )
            # Guarantee no summary column is ever dropped if a Flow tree omitted a column role
            missing_tail: list[str] = []
            if not used_pkgs and pkgs_html:
                missing_tail.append(pkgs_html)
            if not used_wt and wt_html:
                missing_tail.append(f"GROSS: {wt_html}")
            if not used_vol and vol_html:
                missing_tail.append(f"VOL: {vol_html}")
            if missing_tail and divs:
                divs[-1] = divs[-1][:-6] + f"<div style='margin-top:4px;'>{'<br/>'.join(missing_tail)}</div></div>"
            return f"<div class='{cls_name}'>{''.join(divs)}</div>"

        # ---- Archetype 1: 80-Column Monospace EDI Line-Printer Buffer ----
        if arch == "edi_80col_mono":
            g0 = goods[0] if goods else {}
            gw_o = g0.get("grossWeight")
            vl_o = g0.get("volume")
            gw_s = surf.format_measure(gw_o) if gw_o else ""
            vl_s = surf.format_measure(vl_o) if vl_o else ""
            gw_n, gw_u = (gw_s.rsplit(" ", 1) if " " in gw_s else (gw_s, ""))
            vl_n, vl_u = (vl_s.rsplit(" ", 1) if " " in vl_s else (vl_s, ""))
            buf: list[str] = []
            if has_ctrs:
                buf.append(f"{'':20s}{len(all_ctrs)} CNTRS")
            p0_pk = pkg_lines_all[0] if pkg_lines_all else ""
            buf.append(f"{'':20s}{html.unescape(p0_pk):<32s}{gw_n:>14s}{vl_n:>12s}")
            if gw_u or vl_u:
                buf.append(f"{'':52s}{gw_u:>14s}{vl_u:>12s}")
            for dl in _wrap_address_lines(str(g0.get("description") or ""), max_line_chars=44):
                buf.append(f"{'':20s}{dl}")
            for h_c in (g0.get("hsCodes") or []):
                buf.append(f"{'':20s}{surf.hs_lbl} {surf.format_hs_code(str(h_c))}")
            for g_i in goods:
                for pk_ex in (g_i.get("numberAndTypeOfPackages") or [])[1:]:
                    if isinstance(pk_ex, Mapping) and pk_ex.get("packageFamily"):
                        buf.append(f"{'':20s}{surf.format_package_surface(pk_ex)}")
                if g_i.get("netWeight"):
                    buf.append(f"{'':20s}NET WEIGHT: {surf.format_measure(g_i['netWeight'])}")
                ori_e = g_i.get("origin")
                if isinstance(ori_e, Mapping) and (ori_e.get("name") or ori_e.get("identifier")):
                    buf.append(f"{'':20s}ORIGIN: {' / '.join(str(x) for x in (ori_e.get('name'), ori_e.get('identifier')) if x)}")
                for hi_e in g_i.get("handlingInstructions") or []:
                    buf.append(f"{'':20s}HANDLING: {hi_e}")
                for dg in g_i.get("dangerousGoods") or []:
                    if isinstance(dg, Mapping):
                        dg_b = [f"UN {dg.get('unNumber', '')}"]
                        if dg.get("hazardCategory"):
                            dg_b.append(f"IMDG CLASS {V30_DG_HC_MAP.get(str(dg['hazardCategory']), '')}")
                        pg_m = {"GREAT_DANGER": "PG I", "MEDIUM_DANGER": "PG II", "MINOR_DANGER": "PG III"}
                        if dg.get("packingGroupCategory"):
                            dg_b.append(pg_m.get(str(dg["packingGroupCategory"]), ""))
                        fp_e = dg.get("flashPoint")
                        if isinstance(fp_e, Mapping) and isinstance(fp_e.get("temperature"), Mapping) and fp_e["temperature"].get("value") is not None:
                            tu_e = "C" if str(fp_e["temperature"].get("unit") or "C").lower().startswith("c") else "F"
                            dg_b.append(f"FLASHPOINT {fp_e['temperature']['value']} {tu_e}")
                        buf.append(f"{'':20s}{' / '.join(x for x in dg_b if x)}")
            if marks_all:
                buf.append(f"MARKS & NOS: {', '.join(marks_all[:3])}")
            # Place cargo party IDs & omitted route/party fallbacks BEFORE container list so dense EDI never clips them!
            if cargo_pid_lines:
                for pl in cargo_pid_lines:
                    buf.append(html.unescape(pl.replace("<span class='v6-nowrap' style='font-size:0.92em;'>", "").replace("</span>", "")))
            if rt.get("placeOfReceipt") and "place_of_receipt" not in p0_roles_present and not por_rendered[0]:
                por_rendered[0] = True
                buf.append(f"PLACE OF RECEIPT : {surf.format_location(rt['placeOfReceipt'])}")
            if (rt.get("placeOfDelivery") or rt.get("finalDestination")) and "place_of_delivery" not in p0_roles_present and not pdel_rendered[0]:
                pdel_rendered[0] = True
                if rt.get("placeOfDelivery"):
                    buf.append(f"PLACE OF DELIVERY : {surf.format_location(rt['placeOfDelivery'])}")
                if rt.get("finalDestination"):
                    buf.append(f"FINAL DESTINATION : {surf.format_location(rt['finalDestination'])}")
            if pts.get("notifyParties") and "notify" not in p0_roles_present and not notify_rendered[0]:
                notify_rendered[0] = True
                for np_e in pts["notifyParties"]:
                    if isinstance(np_e, Mapping) and np_e.get("name"):
                        buf.append(f"NOTIFY : {np_e['name']}")
                        if np_e.get("addressLine"):
                            buf.append(f"         {np_e['addressLine']}")
            if pts.get("consolidator") and not cons_rendered[0] and "consolidator" not in p0_roles_present:
                cons_rendered[0] = True
                buf.append(f"CONSOLIDATOR : {pts['consolidator'].get('name', '')}")
                if pts["consolidator"].get("addressLine"):
                    buf.append(f"               {pts['consolidator']['addressLine']}")
            buf.append("")
            for c in pg_ctrs:
                eid = str(c.get("equipmentIdentifier") or "").strip()
                sz = surf.format_eq_size_type(c)
                q_c = split_qty_by_ctr.get(eid)
                q_s = f"SLAC* {_pkg_for_qty(q_c)}" if q_c is not None else ""
                cw_s = per_ctr_wt.get(eid, "")
                cv_s = per_ctr_vol.get(eid, "")
                cw_n, cw_u = (cw_s.rsplit(" ", 1) if " " in cw_s else (cw_s, ""))
                cv_n, cv_u = (cv_s.rsplit(" ", 1) if " " in cv_s else (cv_s, ""))
                buf.append(f"{eid} {sz:<11s} {q_s:<25s}{cw_n:>12s}{cv_n:>11s}")
                for sl in c.get("seals") or []:
                    if isinstance(sl, Mapping) and sl.get("sealNumber"):
                        sp = sl.get("sealingParty")
                        if sp:
                            sp_k = str(sp)
                            if sp_k not in surf.owned_seal_cache:
                                surf.owned_seal_cache[sp_k] = owned_caption(sp_k, rng)
                            cap_s, sep_s, _ = surf.owned_seal_cache[sp_k]
                            s_ln = f"{cap_s}{sep_s}{sl['sealNumber']}"
                        else:
                            s_ln = f"SEAL : {sl['sealNumber']}"
                        buf.append(f"{s_ln:<49s}{cw_u:>12s}{cv_u:>11s}")
                        cw_u, cv_u = "", ""
                if c.get("verifiedGrossMass"):
                    buf.append(f"VGM : {surf.format_measure(c['verifiedGrossMass'])}")
                if c.get("temperatureSetpoint"):
                    ts = c["temperatureSetpoint"]
                    buf.append(f"SET TEMPERATURE : {ts['value']} DEG {'C' if str(ts.get('unit','C')).lower().startswith('c') else 'F'}")
            buf.append("")
            for cl in chosen_comm[:3]:
                buf.append(f"{'':8s}{cl}")
            if include_fake_refs:
                for rf_l in fake_ref_lines:
                    buf.append(f"{'':8s}{rf_l}")
            if cplan.freight_in_cargo:
                arr = str(fr.get("paymentArrangement") or "").replace("_", " ").upper()
                fpl_e = surf.format_location(fr.get("paymentPlace"))
                if arr or fpl_e:
                    freight_rendered[0] = True
                    f_parts = [p for p in (f"FREIGHT {arr}" if arr else "", f"PAYABLE AT {fpl_e.upper()}" if fpl_e else "") if p]
                    buf.append(" - ".join(f_parts))
            if cplan.sob_in_cargo and target.get("shippedOnBoardDate"):
                dates_rendered[0] = True
                buf.append(f"SHIPPED ON BOARD: {_fmt_date(target['shippedOnBoardDate'], cplan.date_style)}")
            body_html = f"<pre class='clk-edi-pre'>{_esc(chr(10).join(buf))}</pre>"

        # ---- Archetype 2: Open Cargo Canvas + Independent Mid-Canvas Allocation Table ----
        elif arch == "open_canvas_mid_table":
            top_row = _aligned_flex_row(
                marks_html="<br/>".join(_esc(m) for m in marks_all),
                pkgs_html="<br/>".join(pkg_lines_all),
                desc_html="<br/>".join(desc_lines),
                wt_html="<br/>".join(wt_lines_all),
                vol_html="<br/>".join(vol_lines_all),
            )
            seal_hdr = _seal_col_header(pg_ctrs)
            t_rows: list[str] = []
            for c in pg_ctrs:
                eid = str(c.get("equipmentIdentifier") or "").strip()
                sz = surf.format_eq_size_type(c)
                sls = "<br/>".join(
                    surf.format_seal_html(s, in_dedicated_col=(not s.get("sealingParty")))
                    for s in (c.get("seals") or [])
                    if isinstance(s, Mapping) and s.get("sealNumber")
                )
                q_c = split_qty_by_ctr.get(eid)
                q_s = _pkg_for_qty(q_c) if q_c is not None else ""
                vgm_s = f"<br/>VGM: {_esc(surf.format_measure(c['verifiedGrossMass']))}" if c.get("verifiedGrossMass") else ""
                t_rows.append(
                    f"<tr><td><span class='v6-nowrap'>{_esc(eid)}</span></td><td>{sls}</td>"
                    f"<td><span class='v6-nowrap'>{_esc(sz)}</span></td>"
                    f"<td style='text-align:right;'>{_esc(per_ctr_wt.get(eid, ''))}{vgm_s}</td>"
                    f"<td style='text-align:right;'>{_esc(per_ctr_vol.get(eid, ''))}</td>"
                    f"<td>{_esc(q_s)}</td><td>{_esc(sm_str or 'FCL/FCL')}</td></tr>"
                )
            mid_tbl = (
                f"<div class='clk-mid-wrap' style='margin-top:{cplan.cargo_gap_px}px;'>"
                f"<table class='clk-mid-tbl'><thead><tr><th>Container</th><th>{_esc(seal_hdr)}</th>"
                "<th>Type</th><th style='text-align:right;'>Weight</th><th style='text-align:right;'>Volume</th>"
                f"<th>Packages</th><th>Mode</th></tr></thead><tbody>{''.join(t_rows)}</tbody></table></div>"
            ) if t_rows else ""
            bot_div = f"<div class='clk-bot-stamps'>{'<br/>'.join([*loose_bot, _esc(_say_line())])}</div>"
            body_html = f"<div class='clk-open-wrap'>{top_row}{mid_tbl}{bot_div}</div>"

        # ---- Archetype 3 & 4: Lower-Canvas Uniform Slash Strip OR Maersk Space Strip ----
        elif arch in ("bottom_slash_strip", "maersk_space_strip"):
            top_row = _aligned_flex_row(
                marks_html="<br/>".join(_esc(m) for m in marks_all),
                pkgs_html="<br/>".join(pkg_lines_all),
                desc_html="<br/>".join(desc_lines),
                wt_html="<br/>".join(wt_lines_all),
                vol_html="<br/>".join(vol_lines_all),
            )
            strip_rows: list[str] = []
            if arch == "bottom_slash_strip":
                if pg_ctrs and rng.random() < 0.45:
                    strip_rows.append(
                        f"<div class='f-cap' style='margin-bottom:2px;'>CONTAINER NO. / SIZE-TYPE / {_esc(_seal_col_header(pg_ctrs).upper())} / PACKAGES / WEIGHT</div>"
                    )
                for c in pg_ctrs:
                    eid = str(c.get("equipmentIdentifier") or "").strip()
                    sz = surf.format_eq_size_type(c)
                    sls = " / ".join(
                        surf.format_seal_html(s) for s in (c.get("seals") or []) if isinstance(s, Mapping) and s.get("sealNumber")
                    )
                    q_c = split_qty_by_ctr.get(eid)
                    bits = [f"<span class='clk-name v6-nowrap'>{_esc(eid)}</span>", f"<span class='v6-nowrap'>{_esc(sz)}</span>"]
                    if sls:
                        bits.append(sls)
                    if q_c is not None:
                        bits.append(_esc(_pkg_for_qty(q_c)))
                    if per_ctr_wt.get(eid):
                        bits.append(_esc(per_ctr_wt[eid]))
                    if c.get("verifiedGrossMass"):
                        bits.append(f"VGM: {_esc(surf.format_measure(c['verifiedGrossMass']))}")
                    strip_rows.append(f"<div>{' / '.join(bits)}</div>")
            else:  # maersk_space_strip: crisp space-aligned tabular equipment lines
                if pg_ctrs:
                    strip_rows.append(
                        "<table class='clk-space-tbl'><thead><tr>"
                        "<th>Container No.</th><th>Seal No.</th><th>Size/Type</th><th>Packages</th>"
                        "<th style='text-align:right;'>Gross Weight</th><th style='text-align:right;'>Volume</th>"
                        "</tr></thead><tbody>"
                    )
                    for c in pg_ctrs:
                        eid = str(c.get("equipmentIdentifier") or "").strip()
                        sz = surf.format_eq_size_type(c)
                        sls = " ".join(
                            surf.format_seal_html(s, in_dedicated_col=(not s.get("sealingParty")))
                            for s in (c.get("seals") or [])
                            if isinstance(s, Mapping) and s.get("sealNumber")
                        )
                        q_c = split_qty_by_ctr.get(eid)
                        vgm_m = f"<br/>VGM: {_esc(surf.format_measure(c['verifiedGrossMass']))}" if c.get("verifiedGrossMass") else ""
                        strip_rows.append(
                            f"<tr><td class='clk-name'><span class='v6-nowrap'>{_esc(eid)}</span></td>"
                            f"<td>{sls}</td><td><span class='v6-nowrap'>{_esc(sz)}</span></td>"
                            f"<td>{_esc(_pkg_for_qty(q_c)) if q_c is not None else ''}</td>"
                            f"<td style='text-align:right;'>{_esc(per_ctr_wt.get(eid, ''))}{vgm_m}</td>"
                            f"<td style='text-align:right;'>{_esc(per_ctr_vol.get(eid, ''))}</td></tr>"
                        )
                    strip_rows.append("</tbody></table>")
            mid_strip = (
                f"<div class='clk-strip-block' style='margin-top:{cplan.cargo_gap_px}px;'>{''.join(strip_rows)}</div>"
            ) if strip_rows else ""
            bot_div = f"<div class='clk-bot-stamps'>{'<br/>'.join([*loose_bot, _esc(_say_line())])}</div>"
            body_html = f"<div class='clk-open-wrap'>{top_row}{mid_strip}{bot_div}</div>"

        # ---- Archetype 5 & 7: Sparse Vertical-Rule Overlay + Border-Crossing Stamps (+ Rider Ref) ----
        elif arch in ("sparse_vrules_overlay", "rider_summary_cover"):
            left_lines: list[str] = []
            if sm_str:
                left_lines.append(f"<div style='margin-bottom:6px;'>{_esc(sm_str)}</div>")
            if arch == "rider_summary_cover" and rider_pages:
                left_lines.append(f"<div class='clk-name' style='margin-bottom:8px;'>{_esc(rng.choice(_RIDER_DEFERRAL_PHRASES))}</div>")
            else:
                for c in pg_ctrs:
                    eid = str(c.get("equipmentIdentifier") or "").strip()
                    sz = surf.format_eq_size_type(c)
                    sls = "<br/>".join(surf.format_seal_html(s) for s in (c.get("seals") or []) if isinstance(s, Mapping) and s.get("sealNumber"))
                    q_c = split_qty_by_ctr.get(eid)
                    blk = [f"<span class='clk-name v6-nowrap'>{_esc(eid)}</span>", f"<span class='v6-nowrap'>{_esc(sz)}</span>"]
                    if sls:
                        blk.append(sls)
                    if q_c is not None:
                        blk.append(_esc(_pkg_for_qty(q_c)))
                    if c.get("verifiedGrossMass"):
                        blk.append(f"VGM: {_esc(surf.format_measure(c['verifiedGrossMass']))}")
                    left_lines.append(f"<div style='margin-bottom:5px;'>{'<br/>'.join(blk)}</div>")
            if marks_all:
                left_lines.append(f"<div style='margin-top:{cplan.cargo_gap_px}px;'>SHIPPING MARKS:<br/>{'<br/>'.join(_esc(m) for m in marks_all)}</div>")
            if doc_t_raw == "SEA_WAYBILL":
                left_lines.append("<div class='clk-name' style='margin-top:12px;'>EXPRESS RELEASE</div>")

            # Synced 100% to Flow's exact column order & widths!
            cols_html = _aligned_flex_row(
                marks_html="".join(left_lines),
                pkgs_html="<br/>".join(pkg_lines_all),
                desc_html=desc_spaced_html,
                wt_html="<br/>".join(wt_lines_all),
                vol_html="<br/>".join(vol_lines_all),
                cls_name="clk-rl-cols",
            )
            cross_html = ""
            if cplan.sob_crosses_rule and target.get("shippedOnBoardDate"):
                dates_rendered[0] = True
                v_str = " / ".join(str(x) for x in (tr.get("vesselName"), tr.get("voyageNumber")) if x)
                pol_s = surf.format_location(rt.get("portOfLoading"))
                cross_html += (
                    "<div class='clk-cross-sob'>"
                    "<div class='clk-name'>SHIPPED ON BOARD</div>"
                    f"<div>{_esc(v_str)}</div><div>{_esc(pol_s)}</div>"
                    f"<div class='v6-nowrap'>{_esc(_fmt_date(target['shippedOnBoardDate'], cplan.date_style))}</div></div>"
                )
            if cplan.say_crosses_rule:
                extra_f = f"<br/>{' | '.join(loose_bot)}" if loose_bot else ""
                cross_html += f"<div class='clk-cross-say'>{_esc(_say_line())}{extra_f}</div>"
            elif loose_bot:
                cross_html += f"<div class='clk-cross-say'>{'<br/>'.join(loose_bot)}</div>"
            body_html = f"{cols_html}{cross_html}"

        # ---- Archetype 6: Classic Left-Col Stacked Containers + Right-Col Stacked Per-Ctr Weights ----
        elif arch == "left_col_stacked":
            left_blk: list[str] = []
            wt_blk: list[str] = []
            vol_blk: list[str] = []
            for c in pg_ctrs:
                eid = str(c.get("equipmentIdentifier") or "").strip()
                sz = surf.format_eq_size_type(c)
                sls = "<br/>".join(surf.format_seal_html(s) for s in (c.get("seals") or []) if isinstance(s, Mapping) and s.get("sealNumber"))
                q_c = split_qty_by_ctr.get(eid)
                bits = [f"<span class='clk-name v6-nowrap'>{_esc(eid)}</span> / <span class='v6-nowrap'>{_esc(sz)}</span>"]
                if sls:
                    bits.append(sls)
                if q_c is not None:
                    bits.append(_esc(_pkg_for_qty(q_c)))
                if c.get("verifiedGrossMass"):
                    bits.append(f"VGM: {_esc(surf.format_measure(c['verifiedGrossMass']))}")
                left_blk.append(f"<div style='margin-bottom:5px;'>{'<br/>'.join(bits)}</div>")
                if len(pg_ctrs) >= 2 and per_ctr_wt.get(eid):
                    wt_blk.append(f"<div>{_esc(per_ctr_wt[eid])}</div>")
                if len(pg_ctrs) >= 2 and per_ctr_vol.get(eid):
                    vol_blk.append(f"<div>{_esc(per_ctr_vol[eid])}</div>")
            if marks_all:
                left_blk.append(f"<div style='margin-top:8px;'>{'<br/>'.join(_esc(m) for m in marks_all)}</div>")
            if len(pg_ctrs) >= 2 and wt_blk:
                wt_blk.append("<div class='f-cap' style='margin-top:6px;'>TOTAL:</div>")
            wt_blk.extend(f"<div class='clk-name'>{w}</div>" for w in wt_lines_all)
            if len(pg_ctrs) >= 2 and vol_blk:
                vol_blk.append("<div class='f-cap' style='margin-top:6px;'>TOTAL:</div>")
            vol_blk.extend(f"<div class='clk-name'>{v}</div>" for v in vol_lines_all)
            desc_all_html = (
                desc_spaced_html
                + (f"<div style='margin-top:{max(12, cplan.cargo_gap_px // 2)}px;'>{'<br/>'.join(loose_bot)}</div>" if loose_bot else "")
                + f"<div style='margin-top:8px;'>{_esc(_say_line())}</div>"
            )
            body_html = _aligned_flex_row(
                marks_html="".join(left_blk),
                pkgs_html="<br/>".join(pkg_lines_all),
                desc_html=desc_all_html,
                wt_html="".join(wt_blk),
                vol_html="".join(vol_blk),
                cls_name="clk-rl-cols",
            )

        # ---- Archetype 8: Breakbulk / Ro-Ro 0-Container Open Canvas ----
        else:
            top_row = _aligned_flex_row(
                marks_html="<br/>".join(_esc(m) for m in marks_all) or "AS ADDRESSED",
                pkgs_html="<br/>".join(pkg_lines_all),
                desc_html=desc_spaced_html,
                wt_html="<br/>".join(wt_lines_all),
                vol_html="<br/>".join(vol_lines_all),
            )
            mid_bb = f"<div style='margin-top:{cplan.cargo_gap_px}px;' class='clk-typed'>BREAKBULK / CONVENTIONAL CARGO - SHIPPER'S WEIGHT &amp; COUNT</div>"
            bot_div = f"<div class='clk-bot-stamps'>{'<br/>'.join([*loose_bot, _esc(_say_line())])}</div>"
            body_html = f"<div class='clk-open-wrap'>{top_row}{mid_bb}{bot_div}</div>"

        # Optional lower-right floating SOB stamp (matching Real-149's y=66-75%, x=66-75% density!)
        float_sob_html = ""
        if (
            arch in ("open_canvas_mid_table", "bottom_slash_strip", "maersk_space_strip", "sparse_vrules_overlay", "rider_summary_cover")
            and cplan.sob_in_cargo
            and target.get("shippedOnBoardDate")
            and not dates_rendered[0]
            and rng.random() < 0.55
        ):
            dates_rendered[0] = True
            v_sob = " / ".join(str(x) for x in (tr.get("vesselName"), tr.get("voyageNumber")) if x)
            pol_sob = surf.format_location(rt.get("portOfLoading"))
            float_sob_html = (
                "<div class='clk-cross-sob'>"
                "<div class='clk-name'>SHIPPED ON BOARD</div>"
                + (f"<div>{_esc(v_sob)}</div>" if v_sob else "")
                + (f"<div>{_esc(pol_sob)}</div>" if pol_sob else "")
                + f"<div class='v6-nowrap'>{_esc(_fmt_date(target['shippedOnBoardDate'], cplan.date_style))}</div></div>"
            )

        return (
            "<div class='f-cargo-open'>"
            f"<div class='f-cargo-hdr'>{''.join(hdr_spans)}</div>"
            f"<div class='f-cargo-canvas' {FLOW_V6_FIT_MARKER} data-node='cargo_canvas' style='font-size:{tp:.2f}pt;line-height:1.18;'>{vrules_html}{body_html}{float_sob_html}</div></div>"
        )

    page_w_mm = 210.0
    first_aspect = plan.pages[0].global_frame.aspect_ratio()
    page_h_mm = round(page_w_mm / max(0.62, min(0.82, first_aspect)), 1)
    total_pages = len(plan.pages)

    def _render_page(pg: GuillotinePageRecord) -> str:
        p_idx = pg.page_index
        gf = pg.global_frame
        hdr_scale = HEADER_SCALE_MIN + gf.header_scale_norm * (HEADER_SCALE_MAX - HEADER_SCALE_MIN)
        outer_bw = OUTER_BORDER_MIN + gf.outer_border_w_norm * (OUTER_BORDER_MAX - OUTER_BORDER_MIN)
        pg_ctrs = _ctrs_for_page(p_idx)
        node_boxes = resolve_flat_tree_boxes(pg.global_frame, pg.nodes)

        children_by_p: dict[int, list[int]] = {}
        for ni, nd in enumerate(pg.nodes):
            if nd.parent_idx >= 0:
                children_by_p.setdefault(nd.parent_idx, []).append(ni)
        for ch_l in children_by_p.values():
            ch_l.sort(key=lambda ci: pg.nodes[ci].sibling_pos)

        def _cap(role: str, text: str) -> str:
            pfx = f"({_P0_BOX_NUMS[role]}) " if (p_idx == 0 and cplan.numbered_captions and role in _P0_BOX_NUMS) else ""
            return f"<div class='f-cap'>{pfx}{text}</div>"

        def _typed(inner: str) -> str:
            return "" if (blank_only or not inner) else f"<div class='clk-typed'>{inner}</div>"

        def _leaf_inner(nd: GuillotineFlatNode, idx_n: int) -> str:
            r = nd.leaf_role
            bx1, _by1, bx2, _by2 = node_boxes[idx_n]
            box_w = max(0.0, bx2 - bx1)
            if r == "header_banner":
                cn = str(tr.get("carrierName") or "").strip()
                cc = str(tr.get("carrierCode") or "").strip()
                dt = doc_t_raw.replace("_", " ")
                st = (
                    "NON-NEGOTIABLE"
                    if (neg_raw == "non_negotiable" or doc_t_raw == "SEA_WAYBILL")
                    else rng.choice(("ORIGINAL", "COPY NON-NEGOTIABLE", "NEGOTIABLE"))
                )
                t_em = round(min(1.42 if len(cn) > 22 else 1.65, max(1.15, 1.12 * hdr_scale)), 2)
                title_txt = f"{_esc(cn)} ({_esc(cc)})" if (cn and cc) else (_esc(cn) if cn else _esc(dt))
                sub_h = f"<div class='f-doc-sub'>{_esc(dt)}</div>" if (cn and show_hdr_sub) else ""
                hq_h = f"<div class='f-hq'>{_esc(hq_a)} {sep_char} {_esc(hq_b)}</div>" if show_hdr_hq else ""
                if p_idx == 0 and cplan.split_top_right and box_w >= 0.38:
                    # Clean 2-column carrier header (logo left | compact stamp & page right — ZERO overcrowding!)
                    return (
                        "<div class='f-hdr-split'>"
                        f"<div class='f-hdr-left'><div class='f-logo' style='font-size:{t_em:.2f}em;'>{title_txt}</div>"
                        f"{sub_h}{hq_h}</div>"
                        "<div class='f-hdr-right'>"
                        f"<div><span class='f-stamp'>{_esc(st)}</span></div>"
                        f"<div class='f-cap' style='margin-top:2px;'>PAGE: {'' if blank_only else f'<span class=\"clk-typed\">1 / {total_pages}</span>'}</div>"
                        "</div></div>"
                    )
                return (
                    f"<div class='f-title-row'><span class='f-logo' style='font-size:{t_em:.2f}em;'>{title_txt}</span>"
                    f"<span class='f-stamp'>{_esc(st)}</span></div>{sub_h}{hq_h}"
                )
            if r == "bl_number":
                bl_val = "" if blank_only else str(target.get("billOfLadingNumber") or "")
                bkg_val = ""
                if not blank_only and p_idx == 0 and "booking_export_ref" not in p0_roles_present and not booking_rendered[0]:
                    booking_rendered[0] = True
                    bkg_val = str(target.get("bookingNumber") or "")
                if p_idx == 0 and cplan.split_top_right and box_w >= 0.36:
                    # Width-guarded 2-column split: left = Export/Booking Ref (clean!), right (x>=72%) = B/L No.
                    left_bits = ["<div class='f-cap'>BOOKING / EXPORT REF.</div>"]
                    if not blank_only:
                        if bkg_val:
                            left_bits.append(f"<div class='clk-typed clk-name'><span class='v6-nowrap'>{_esc(bkg_val)}</span></div>")
                        if target.get("masterBillOfLadingNumber"):
                            left_bits.append(f"<div class='clk-typed'>MBL: <span class='v6-nowrap'>{_esc(target['masterBillOfLadingNumber'])}</span></div>")
                    right_bits = [f"{_cap(r, 'BILL OF LADING NO.')}"]
                    if bl_val:
                        right_bits.append(f"<div class='clk-typed f-bl-hi'><span class='v6-nowrap'>{_esc(bl_val)}</span></div>")
                    if not blank_only and target.get("documentNumber"):
                        right_bits.append(f"<div class='clk-typed'>DOC: <span class='v6-nowrap'>{_esc(target['documentNumber'])}</span></div>")
                    return (
                        "<div class='f-sub-h2'>"
                        f"<div class='f-sub-c1'>{''.join(left_bits)}</div>"
                        f"<div class='f-sub-c2'>{''.join(right_bits)}</div></div>"
                    )
                out = [_cap(r, "BILL OF LADING NO.")]
                if not blank_only:
                    if bl_val:
                        out.append(f"<div class='clk-typed f-bl-hi'><span class='v6-nowrap'>{_esc(bl_val)}</span></div>")
                    if target.get("documentNumber"):
                        out.append(f"<div class='clk-typed'>DOC: <span class='v6-nowrap'>{_esc(target['documentNumber'])}</span></div>")
                    if bkg_val:
                        out.append(f"<div class='clk-typed'>BKG: <span class='v6-nowrap'>{_esc(bkg_val)}</span></div>")
                    if target.get("masterBillOfLadingNumber"):
                        out.append(f"<div class='clk-typed'>MBL: <span class='v6-nowrap'>{_esc(target['masterBillOfLadingNumber'])}</span></div>")
                return "".join(out)
            if r == "booking_export_ref":
                booking_rendered[0] = True
                out = [_cap(r, "BOOKING NO. / EXPORT REFERENCES")]
                if not blank_only:
                    if target.get("bookingNumber"):
                        out.append(f"<div class='clk-typed clk-name'><span class='v6-nowrap'>{_esc(target['bookingNumber'])}</span></div>")
                    if target.get("masterBillOfLadingNumber"):
                        out.append(f"<div class='clk-typed'>MBL: <span class='v6-nowrap'>{_esc(target['masterBillOfLadingNumber'])}</span></div>")
                    if target.get("originalBillOfLadingNumber"):
                        out.append(f"<div class='clk-typed'>OBL: <span class='v6-nowrap'>{_esc(target['originalBillOfLadingNumber'])}</span></div>")
                return "".join(out)
            if r == "shipper":
                tr_h, body = _party_body_and_corner("shipper", pts.get("shipper"), ids_in_party_box)
                cap_h = f"<div class='f-cap-row'>{_cap(r, rng.choice(_PARTY_CAPS['shipper']))}{tr_h}</div>" if tr_h else _cap(r, rng.choice(_PARTY_CAPS["shipper"]))
                return cap_h + body
            if r == "consignee":
                tr_h, body = _party_body_and_corner("consignee", pts.get("consignee"), ids_in_party_box, is_consignee=True)
                cap_h = f"<div class='f-cap-row'>{_cap(r, rng.choice(_PARTY_CAPS['consignee']))}{tr_h}</div>" if tr_h else _cap(r, rng.choice(_PARTY_CAPS["consignee"]))
                return cap_h + body
            if r == "notify":
                notify_rendered[0] = True
                notifies = [p for p in (pts.get("notifyParties") or []) if isinstance(p, Mapping)]
                if not notifies:
                    return _cap(r, rng.choice(_PARTY_CAPS["notify"]))  # Authentically blank when absent!
                first_np = notifies[0]
                if first_np.get("sameAs") and not first_np.get("name"):
                    return _cap(r, rng.choice(_PARTY_CAPS["notify"])) + _typed("SAME AS CONSIGNEE")
                tr_h, body0 = _party_body_and_corner("notify", first_np, ids_in_party_box)
                extra = []
                for np_ex in notifies[1:]:
                    _, b_ex = _party_body_and_corner("notify", np_ex, ids_in_party_box)
                    if b_ex:
                        extra.append(b_ex)
                cap_h = f"<div class='f-cap-row'>{_cap(r, rng.choice(_PARTY_CAPS['notify']))}{tr_h}</div>" if tr_h else _cap(r, rng.choice(_PARTY_CAPS["notify"]))
                return cap_h + body0 + "".join(extra)
            if r == "delivery_agent":
                da_rendered[0] = True
                da = pts.get("deliveryAgent")
                if not da:
                    return _cap(r, rng.choice(_PARTY_CAPS["delivery_agent"]))
                _, body = _party_body_and_corner("deliveryAgent", da, True)
                return _cap(r, rng.choice(_PARTY_CAPS["delivery_agent"])) + body
            if r == "forwarding_agent":
                fa_rendered[0] = True
                fa = pts.get("forwardingAgent")
                if not fa:
                    return _cap(r, rng.choice(_PARTY_CAPS["forwarding_agent"]))
                _, body = _party_body_and_corner("forwardingAgent", fa, True)
                return _cap(r, rng.choice(_PARTY_CAPS["forwarding_agent"])) + body
            if r == "consolidator":
                cons_rendered[0] = True
                cs = pts.get("consolidator")
                if not cs:
                    return _cap(r, rng.choice(_PARTY_CAPS["consolidator"]))
                _, body = _party_body_and_corner("consolidator", cs, True)
                return _cap(r, rng.choice(_PARTY_CAPS["consolidator"])) + body
            if r == "export_refs_aux":
                if pts.get("forwardingAgent") and not fa_rendered[0]:
                    fa_rendered[0] = True
                    _, body = _party_body_and_corner("forwardingAgent", pts["forwardingAgent"], True)
                    return _cap("forwarding_agent", rng.choice(_PARTY_CAPS["forwarding_agent"])) + body
                if pts.get("consolidator") and not cons_rendered[0]:
                    cons_rendered[0] = True
                    _, body = _party_body_and_corner("consolidator", pts["consolidator"], True)
                    return _cap("consolidator", rng.choice(_PARTY_CAPS["consolidator"])) + body
                # Authentically blank Export References box (~78%, matching ABC & Hapag-Lloyd!)
                if rng.random() < 0.78:
                    return _cap(r, "EXPORT REFERENCES / POINT &amp; COUNTRY OF ORIGIN")
                cl = _next_legal(1)[0]
                return _cap(r, "CARRIER CLAUSE &amp; EXPORT INSTRUCTIONS") + f"<div class='f-preprint-legal'>{_esc(str(cl['body'])[:180])}</div>"
            if r == "carrier_notice_aux":
                if pts.get("deliveryAgent") and not da_rendered[0]:
                    da_rendered[0] = True
                    _, body = _party_body_and_corner("deliveryAgent", pts["deliveryAgent"], True)
                    return _cap("delivery_agent", rng.choice(_PARTY_CAPS["delivery_agent"])) + body
                if pts.get("consolidator") and not cons_rendered[0]:
                    cons_rendered[0] = True
                    _, body = _party_body_and_corner("consolidator", pts["consolidator"], True)
                    return _cap("consolidator", rng.choice(_PARTY_CAPS["consolidator"])) + body
                disc = compose_particulars_disclaimer(rng, has_containers=has_ctrs)
                cl = _next_legal(1)[0]
                return (
                    _cap(r, "CARRIER RECEIPT &amp; NOTICE")
                    + f"<div class='f-preprint-legal'>{_esc(disc)} {_esc(str(cl['body'])[:220])}</div>"
                )
            if r == "pre_carriage":
                return _cap(r, "PRE-CARRIAGE BY")  # Authentically empty pre-carriage box
            if r == "place_of_receipt":
                por_rendered[0] = True
                val_s = _esc(surf.format_location(rt.get("placeOfReceipt")))
                if cplan.inline_route_kv:
                    val_span = "" if (blank_only or not val_s) else f"<span class='clk-typed'>{val_s}</span>"
                    return f"<div class='f-inl-kv'><span class='f-cap-inl'>PLACE OF RECEIPT:</span>{val_span}</div>"
                return _cap(r, "PLACE OF RECEIPT") + _typed(val_s)
            if r == "vessel_voyage":
                vessel_rendered[0] = True
                v_bits = [str(x) for x in (tr.get("vesselName"), tr.get("voyageNumber")) if x]
                imo = f" / IMO {tr['vesselImoNumber']}" if tr.get("vesselImoNumber") else ""
                extras: list[str] = []
                if p_idx == 0 and "port_of_loading" not in p0_roles_present and rt.get("portOfLoading"):
                    extras.append(f"POL: {_esc(surf.format_location(rt['portOfLoading']))}")
                if p_idx == 0 and "port_of_discharge" not in p0_roles_present and rt.get("portOfDischarge"):
                    extras.append(f"POD: {_esc(surf.format_location(rt['portOfDischarge']))}")
                if p_idx == 0 and "service_mode_aux" not in p0_roles_present and sm_str:
                    extras.append(f"MODE: {_esc(sm_str)}")
                v_line = f"<span class='clk-name'>{_esc(' / '.join(v_bits) + imo)}</span>" if (v_bits or imo) else ""
                if cplan.inline_route_kv and not extras:
                    val_span = "" if (blank_only or not v_line) else f"<span class='clk-typed'>{v_line}</span>"
                    return f"<div class='f-inl-kv'><span class='f-cap-inl'>VESSEL / VOYAGE:</span>{val_span}</div>"
                return _cap(r, "OCEAN VESSEL / VOYAGE NO.") + _typed("<br/>".join([b for b in (v_line, *extras) if b]))
            if r == "port_of_loading":
                pol_bits = [f"<span class='clk-name'>{_esc(surf.format_location(rt.get('portOfLoading')))}</span>"]
                if p_idx == 0 and "vessel_voyage" not in p0_roles_present and not vessel_rendered[0]:
                    v_fb = " / ".join(str(x) for x in (tr.get("vesselName"), tr.get("voyageNumber")) if x)
                    if v_fb:
                        vessel_rendered[0] = True
                        pol_bits.append(f"VESSEL: {_esc(v_fb)}")
                if cplan.inline_route_kv and len(pol_bits) == 1:
                    val_span = "" if blank_only else f"<span class='clk-typed'>{pol_bits[0]}</span>"
                    return f"<div class='f-inl-kv'><span class='f-cap-inl'>PORT OF LOADING:</span>{val_span}</div>"
                return _cap(r, "PORT OF LOADING") + _typed("<br/>".join(b for b in pol_bits if b))
            if r == "port_of_discharge":
                pod_s = surf.format_location(rt.get("portOfDischarge"))
                ts_s = surf.format_location(rt.get("transshipmentPort"))
                bits = [f"<span class='clk-name'>{_esc(pod_s)}</span>"] if pod_s else []
                if ts_s:
                    bits.append(f"T/S: {_esc(ts_s)}")
                if cplan.inline_route_kv and len(bits) <= 1:
                    val_span = "" if (blank_only or not bits) else f"<span class='clk-typed'>{bits[0]}</span>"
                    return f"<div class='f-inl-kv'><span class='f-cap-inl'>PORT OF DISCHARGE:</span>{val_span}</div>"
                return _cap(r, "PORT OF DISCHARGE") + _typed("<br/>".join(bits))
            if r == "place_of_delivery":
                pdel_rendered[0] = True
                pdl = surf.format_location(rt.get("placeOfDelivery"))
                fd = surf.format_location(rt.get("finalDestination"))
                bits = [f"<span class='clk-name'>{_esc(pdl)}</span>"] if pdl else []
                if fd and fd.upper() != pdl.upper():
                    bits.append(f"FINAL DEST: {_esc(fd)}")
                return _cap(r, "PLACE OF DELIVERY") + _typed("<br/>".join(bits))
            if r == "service_mode_aux":
                return _cap(r, "TYPE OF MOVEMENT") + _typed(_esc(sm_str))
            if r == "cargo_totals_bar":
                if blank_only:
                    return "<div class='clk-tot-bar'><span class='f-cap'>TOTAL CONTAINERS / PACKAGES / WEIGHT / MEASUREMENT</span></div>"
                t_bits: list[str] = []
                if has_ctrs:
                    t_bits.append(f"TOTAL: {len(all_ctrs)} CONTAINER(S)")
                if pkg_lines_all:
                    t_bits.append(pkg_lines_all[0])
                if wt_lines_all:
                    t_bits.append(f"GROSS: {wt_lines_all[0]}")
                if vol_lines_all:
                    t_bits.append(f"VOL: {vol_lines_all[0]}")
                return f"<div class='clk-tot-bar'>{''.join(f'<span>{b}</span>' for b in t_bits)}</div>"
            if r == "freight_table_band":
                arr_u = str(fr.get("paymentArrangement") or "").replace("_", " ").upper()
                pp_v = "" if (blank_only or cplan.freight_in_cargo or arr_u != "PREPAID") else "PREPAID"
                cc_v = "" if (blank_only or cplan.freight_in_cargo or arr_u != "COLLECT") else "COLLECT"
                if pp_v or cc_v:
                    freight_rendered[0] = True
                if p_idx == 0 and split_freight_lr and box_w >= 0.68:
                    # Authentic ABC / Hapag-Lloyd 2-column split: left = Freight table, right (x>=50%) = Carrier Receipt!
                    f_rows_s = [
                        ("OCEAN FREIGHT" if (pp_v or cc_v) else "&nbsp;", pp_v or "&nbsp;", cc_v or "&nbsp;"),
                        ("&nbsp;", "&nbsp;", "&nbsp;"),
                    ]
                    tb_s = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in f_rows_s)
                    disc_f = compose_particulars_disclaimer(rng, has_containers=has_ctrs)
                    return (
                        "<div class='f-sub-h2'>"
                        "<div style='width:44%;height:100%;'>"
                        "<table class='f-empty-frt'><thead><tr>"
                        "<th style='width:46%;'>FREIGHT &amp; CHARGES</th><th style='width:27%;'>PREPAID</th>"
                        f"<th style='width:27%;'>COLLECT</th></tr></thead><tbody>{tb_s}</tbody></table></div>"
                        f"<div class='f-sub-c2' style='width:56%;padding:2.5px 5px;'><div class='f-preprint-legal'>{_esc(disc_f)}</div></div></div>"
                    )
                if cplan.detailed_freight_rows:
                    f_rows = [
                        ("OCEAN FREIGHT", pp_v or "&nbsp;", cc_v or "&nbsp;"),
                        ("LOCAL / DESTINATION CHARGES", "&nbsp;", "&nbsp;"),
                        ("TOTAL FREIGHT &amp; CHARGES", pp_v or "&nbsp;", cc_v or "&nbsp;"),
                    ]
                else:
                    f_rows = [
                        ("OCEAN FREIGHT" if (pp_v or cc_v) else "&nbsp;", pp_v or "&nbsp;", cc_v or "&nbsp;"),
                        ("&nbsp;", "&nbsp;", "&nbsp;"),
                    ]
                tbody_h = "".join(
                    f"<tr><td>{lbl}</td><td>&nbsp;</td><td>&nbsp;</td><td>&nbsp;</td><td>{p_c}</td><td>{c_c}</td></tr>"
                    for lbl, p_c, c_c in f_rows
                )
                return (
                    "<table class='f-empty-frt'><thead><tr>"
                    "<th style='width:34%;'>FREIGHT &amp; CHARGES</th><th style='width:14%;'>REVENUE TONS</th>"
                    "<th style='width:12%;'>RATE</th><th style='width:12%;'>PER</th>"
                    "<th style='width:14%;'>PREPAID</th><th style='width:14%;'>COLLECT</th></tr></thead>"
                    f"<tbody>{tbody_h}</tbody></table>"
                )
            if r == "freight_payable_at":
                fpl = surf.format_location(fr.get("paymentPlace"))
                extra_f = ""
                if p_idx == 0 and "freight_table_band" not in p0_roles_present and cplan.detailed_freight_rows:
                    extra_f = (
                        "<div class='f-mini-frt'>"
                        "<span>FREIGHT &amp; CHARGES</span><span>RATE</span><span>PREPAID</span><span>COLLECT</span>"
                        "</div>"
                        "<div class='f-preprint-legal' style='margin-top:2px;'>DECLARED VALUE (SEE CLAUSE 7): NIL</div>"
                    )
                return _cap(r, "FREIGHT PAYABLE AT") + _typed(_esc(fpl)) + extra_f
            if r == "freight_terms":
                arr_u = str(fr.get("paymentArrangement") or "").replace("_", " ").upper()
                if cplan.freight_in_cargo and freight_rendered[0]:
                    return _cap(r, "FREIGHT &amp; CHARGES")
                if arr_u:
                    freight_rendered[0] = True
                return _cap(r, "FREIGHT TERMS") + _typed(f"FREIGHT {_esc(arr_u)}" if arr_u else "")
            if r == "place_of_issue":
                return _cap(r, "PLACE OF ISSUE") + _typed(_esc(surf.format_location(target.get("placeOfIssue"))))
            if r == "date_of_issue":
                dates_rendered[0] = True
                return _cap(r, "DATE OF ISSUE") + _typed(f"<span class='v6-nowrap'>{_esc(_fmt_date(target.get('issueDate'), cplan.date_style))}</span>")
            if r == "shipped_on_board":
                if cplan.sob_in_cargo and dates_rendered[0]:
                    return _cap(r, "SHIPPED ON BOARD DATE")
                return _cap(r, "SHIPPED ON BOARD DATE") + _typed(f"<span class='v6-nowrap'>{_esc(_fmt_date(target.get('shippedOnBoardDate'), cplan.date_style))}</span>")
            if r == "num_originals":
                return _cap(r, "NO. OF ORIGINAL B(S)/L") + _typed(_esc(num_orig_raw) if num_orig_raw is not None else "")
            if r == "place_and_date_combined":
                dates_rendered[0] = True
                if blank_only:
                    return _cap(r, "PLACE AND DATE OF ISSUE")
                bits: list[str] = []
                poi = surf.format_location(target.get("placeOfIssue"))
                if poi:
                    bits.append(f"<span class='clk-name'>{_esc(poi)}</span>")
                if target.get("issueDate"):
                    bits.append(f"ISSUED: <span class='v6-nowrap'>{_esc(_fmt_date(target['issueDate'], cplan.date_style))}</span>")
                if target.get("shippedOnBoardDate") and not cplan.sob_in_cargo:
                    bits.append(f"SHIPPED ON BOARD: <span class='v6-nowrap'>{_esc(_fmt_date(target['shippedOnBoardDate'], cplan.date_style))}</span>")
                if num_orig_raw is not None and str(num_orig_raw).strip():
                    bits.append(f"ORIGINAL B(S)/L: {_esc(num_orig_raw)}")
                return _cap(r, "PLACE AND DATE OF ISSUE") + _typed("<br/>".join(bits))
            if r == "witness_legal_footer":
                extra_h = []
                if p_idx == 0 and pts.get("deliveryAgent") and not da_rendered[0]:
                    da_rendered[0] = True
                    _, body = _party_body_and_corner("deliveryAgent", pts["deliveryAgent"], True)
                    extra_h.append(_cap("delivery_agent", "FOR DELIVERY OF GOODS PLEASE APPLY TO") + body)
                wit = compose_witness_clause(
                    rng,
                    doc_type=doc_t_raw,
                    neg=neg_raw,
                    num_orig=num_orig_raw if isinstance(num_orig_raw, int) else None,
                    has_containers=has_ctrs,
                )
                if p_idx == 0 and split_footer_lr and box_w >= 0.68 and not extra_h:
                    # Authentic 2-column footer: Left = Jurisdiction & Declared Value, Right (x>=50%) = Witness & Receipt!
                    return (
                        "<div class='f-sub-h2'>"
                        "<div class='f-sub-c1' style='width:44%;'>"
                        "<div class='f-cap'>JURISDICTION &amp; DECLARED VALUE</div>"
                        f"<div class='f-preprint-legal'>{_esc(jurisdiction_txt)}</div></div>"
                        "<div class='f-sub-c2' style='width:56%;'>"
                        f"<div class='f-preprint-legal'>{_esc(wit)}</div></div></div>"
                    )
                return (
                    f"{''.join(extra_h)}"
                    f"<div class='f-preprint-legal'>{_esc(wit)}</div>"
                    f"<div class='f-preprint-legal' style='margin-top:2px;'>{_esc(jurisdiction_txt)}</div>"
                )
            if r == "signature_stamp":
                cn = str(tr.get("carrierName") or "").strip().upper()
                poi = surf.format_location(target.get("placeOfIssue"))
                sub_bits = []
                if not dates_rendered[0] and target.get("issueDate"):
                    dates_rendered[0] = True
                    sub_bits.append(f"DATE: <span class='v6-nowrap'>{_esc(_fmt_date(target['issueDate'], cplan.date_style))}</span>")
                if not cplan.sob_in_cargo and "shipped_on_board" not in p0_roles_present and "place_and_date_combined" not in p0_roles_present and target.get("shippedOnBoardDate"):
                    sub_bits.append(f"SOB: <span class='v6-nowrap'>{_esc(_fmt_date(target['shippedOnBoardDate'], cplan.date_style))}</span>")
                if "num_originals" not in p0_roles_present and "place_and_date_combined" not in p0_roles_present and num_orig_raw is not None:
                    sub_bits.append(f"ORIG: {_esc(num_orig_raw)}")
                if not freight_rendered[0] and fr.get("paymentArrangement"):
                    freight_rendered[0] = True
                    sub_bits.append(f"FREIGHT {_esc(str(fr['paymentArrangement']).replace('_', ' ').upper())}")
                if "freight_payable_at" not in p0_roles_present and fr.get("paymentPlace") and not cplan.freight_in_cargo:
                    fpl = surf.format_location(fr.get("paymentPlace"))
                    if fpl:
                        sub_bits.append(f"PAYABLE AT {_esc(fpl)}")
                return (
                    _cap(r, "SIGNED ON BEHALF OF THE CARRIER")
                    + _typed(
                        f"<div class='clk-name' style='margin-top:3px;'>{_esc(cn or 'AS AGENT FOR THE CARRIER')}</div>"
                        + (f"<div style='font-size:0.86em;'>{_esc(poi)}</div>" if poi else "")
                        + "<div style='font-size:0.82em;'>AS AGENT FOR THE CARRIER</div>"
                        + (f"<div style='font-size:0.86em;'>{' | '.join(sub_bits)}</div>" if sub_bits else "")
                    )
                    + f"<div class='f-sig-line'>AUTHORIZED SIGNATURE &amp; STAMP {sep_char} {_esc(hq_a)}</div>"
                )
            if r == "bottom_terms_bar":
                bl_s = str(target.get("billOfLadingNumber") or "")
                return (
                    "<div class='f-bot-line'>"
                    f"<span>TERMS AND CONDITIONS CONTINUED ON REVERSE HEREOF {sep_char} SUBJECT TO CARRIER TARIFF</span>"
                    f"<span>{'' if blank_only else f'B/L {_esc(bl_s)} | '}PAGE {p_idx + 1} OF {total_pages}</span></div>"
                )
            if r == "cont_header_banner":
                cn = str(tr.get("carrierName") or "").strip()
                kind_lbl = "TERMS AND CONDITIONS OF CARRIAGE" if pg.page_archetype == "legal_terms" else "ATTACHED CONTAINER &amp; CARGO RIDER"
                bl_s = str(target.get("billOfLadingNumber") or "")
                return (
                    f"<div class='f-title-row'><span class='f-logo' style='font-size:10.5pt;'>{_esc(cn or 'CARRIER')} - {kind_lbl}</span>"
                    f"<span class='f-cap'>{'' if blank_only else f'B/L {_esc(bl_s)} | '}PAGE {p_idx + 1} OF {total_pages}</span></div>"
                )
            if r == "cont_legal_col":
                n_lcols = max(1, sum(1 for n in pg.nodes if n.leaf_role == "cont_legal_col"))
                cls_col = _next_legal(22 if n_lcols <= 2 else 16)
                return "".join(f"<div class='g-tc-h'>{_esc(c['heading'])}</div><div class='g-tc-p'>{_esc(c['body'])}</div>" for c in cls_col)
            if r == "cont_footer_bar":
                bl_s = str(target.get("billOfLadingNumber") or "")
                return (
                    "<div class='f-bot-line'><span>ALL TERMS AND CONDITIONS OF ORIGINAL BILL OF LADING APPLY HERETO</span>"
                    f"<span>{'' if blank_only else f'B/L {_esc(bl_s)} | '}PAGE {p_idx + 1} OF {total_pages}</span></div>"
                )
            return ""

        def _render_rider_body_html() -> str:
            if cplan.rider_is_slash:
                r_lines: list[str] = []
                if not blank_only:
                    for c in pg_ctrs:
                        eid = str(c.get("equipmentIdentifier") or "").strip()
                        sz = surf.format_eq_size_type(c, on_rider=True)
                        sls = " / ".join(surf.format_seal_html(s, on_rider=True) for s in (c.get("seals") or []) if isinstance(s, Mapping) and s.get("sealNumber"))
                        q_c = split_qty_by_ctr.get(eid)
                        bits = [f"<span class='clk-name v6-nowrap'>{_esc(eid)}</span>", f"<span class='v6-nowrap'>{_esc(sz)}</span>"]
                        if sls:
                            bits.append(sls)
                        if q_c is not None:
                            bits.append(_esc(_pkg_for_qty(q_c)))
                        if per_ctr_wt.get(eid):
                            bits.append(_esc(per_ctr_wt[eid]))
                        if c.get("verifiedGrossMass"):
                            bits.append(f"VGM: {_esc(surf.format_measure(c['verifiedGrossMass']))}")
                        if c.get("temperatureSetpoint"):
                            ts_r = c["temperatureSetpoint"]
                            bits.append(f"SET TEMP: {_esc(ts_r['value'])} {'C' if str(ts_r.get('unit','C')).lower().startswith('c') else 'F'}")
                        r_lines.append(f"<div style='margin-bottom:4px;'>{' / '.join(bits)}</div>")
                return (
                    f"<div class='g-leaf f-box' {FLOW_V6_FIT_MARKER} data-node='rider_slash_body' style='width:100%;height:100%;padding:6px 8px;font-size:{tp:.2f}pt;line-height:1.18;'>"
                    f"<div class='f-cap' style='margin-bottom:5px;'>CONTAINER NO. / SIZE-TYPE / {_esc(_seal_col_header(pg_ctrs).upper())} / PACKAGES / GROSS WEIGHT</div>"
                    f"<div class='clk-typed'>{''.join(r_lines)}</div></div>"
                )
            rows_r: list[str] = []
            if not blank_only:
                g_short = str(goods[0].get("description") or "")[:60] if goods else ""
                for c in pg_ctrs:
                    eid = str(c.get("equipmentIdentifier") or "").strip()
                    sz = surf.format_eq_size_type(c, on_rider=True)
                    sls = "<br/>".join(
                        surf.format_seal_html(s, on_rider=True, in_dedicated_col=(not s.get("sealingParty")))
                        for s in (c.get("seals") or [])
                        if isinstance(s, Mapping) and s.get("sealNumber")
                    )
                    q_c = split_qty_by_ctr.get(eid)
                    vgm_r = f"<br/>VGM: {_esc(surf.format_measure(c['verifiedGrossMass']))}" if c.get("verifiedGrossMass") else ""
                    ts_r_s = ""
                    if c.get("temperatureSetpoint"):
                        ts_r = c["temperatureSetpoint"]
                        ts_r_s = f"<br/>TEMP: {_esc(ts_r['value'])} {'C' if str(ts_r.get('unit','C')).lower().startswith('c') else 'F'}"
                    rows_r.append(
                        f"<tr><td class='clk-name'><span class='v6-nowrap'>{_esc(eid)}</span></td>"
                        f"<td><span class='v6-nowrap'>{_esc(sz)}</span></td><td>{sls}</td>"
                        f"<td>{_esc(_pkg_for_qty(q_c)) if q_c is not None else ''}</td>"
                        f"<td style='text-align:right;'>{_esc(per_ctr_wt.get(eid, ''))}{vgm_r}</td>"
                        f"<td>{_esc(g_short)}{ts_r_s}</td></tr>"
                    )
            return (
                f"<div class='g-leaf f-box' {FLOW_V6_FIT_MARKER} data-node='rider_tbl_body' style='width:100%;height:100%;padding:0;font-size:{tp:.2f}pt;line-height:1.16;'>"
                f"<table class='clk-rider-tbl'><thead><tr><th style='width:18%;'>Container No.</th>"
                f"<th style='width:13%;'>Size / Type</th><th style='width:18%;'>{_esc(_seal_col_header(pg_ctrs))}</th>"
                "<th style='width:13%;'>Packages</th><th style='width:13%;text-align:right;'>Weight</th>"
                f"<th style='width:25%;'>Commodity</th></tr></thead><tbody>{''.join(rows_r)}</tbody></table></div>"
            )

        def _emit_node(idx_n: int, is_root: bool = False) -> str:
            nd = pg.nodes[idx_n]
            if nd.node_kind == "leaf":
                # Direct rider leaf (when Flow 6A emits a single `cont_body` / `rider_body` leaf!)
                if (
                    p_idx > 0
                    and pg.page_archetype in ("rider_table", "rider_inline")
                    and (nd.zone_type == "cont_body" or nd.leaf_role in ("cont_rider_body", "cargo_col_description"))
                ):
                    return _render_rider_body_html()
                if nd.leaf_role in ("bottom_terms_bar", "cont_footer_bar", "cont_legal_col"):
                    cls_b = "g-leaf"
                    pad = "padding:4px 7px;" if nd.leaf_role == "cont_legal_col" else "padding:1px 4px;"
                elif nd.leaf_role in ("freight_table_band", "cargo_totals_bar"):
                    cls_b = "g-leaf f-box"
                    pad = "padding:0;"
                else:
                    cls_b = "g-leaf f-box"
                    pad = "padding:2.5px 4.5px;"
                return (
                    f"<div class='{cls_b}' {FLOW_V6_FIT_MARKER} data-node='{nd.leaf_role}' "
                    f"style='width:100%;height:100%;font-size:{tp:.2f}pt;line-height:1.16;{pad}'>{_leaf_inner(nd, idx_n)}</div>"
                )

            ch_idxs = children_by_p.get(idx_n, [])
            ratios = log_weights_to_ratios(
                [denormalize_log_weight(pg.nodes[ci].log_weight_norm) for ci in ch_idxs], min_ratio=0.025
            )

            # Page 0 Cargo HStack -> Exact Flow ratios + Varied Automated Clerk Canvas!
            if (
                p_idx == 0
                and nd.zone_type == "cargo"
                and nd.node_kind == "hstack"
                and ch_idxs
                and all(pg.nodes[ci].leaf_role.startswith("cargo_col_") for ci in ch_idxs)
            ):
                return _render_cargo_canvas([pg.nodes[ci] for ci in ch_idxs], ratios, pg_ctrs)

            # Continuation Rider body (alternating tabular vs slash list!)
            if (
                p_idx > 0
                and pg.page_archetype in ("rider_table", "rider_inline")
                and nd.zone_type == "cont_body"
                and nd.node_kind == "hstack"
                and ch_idxs
                and all(pg.nodes[ci].leaf_role.startswith("cargo_col_") for ci in ch_idxs)
            ):
                return _render_rider_body_html()

            cls_dir = "g-vstack" if nd.node_kind == "vstack" else "g-hstack"
            slots_html = []
            for ci, frac in zip(ch_idxs, ratios, strict=True):
                dim = f"height:{frac * 100:.4f}%;width:100%;" if nd.node_kind == "vstack" else f"width:{frac * 100:.4f}%;height:100%;"
                slots_html.append(f"<div class='g-slot' style='{dim}'>{_emit_node(ci)}</div>")
            root_b = f"border:{max(0.65, outer_bw):.2f}px solid {border_c};" if (is_root and cplan.archetype != "maersk_space_strip") else ""
            return f"<div class='{cls_dir}' style='width:100%;height:100%;{root_b}'>{''.join(slots_html)}</div>"

        # Follow Flow v6.1's natural frame spread (calibrated to Real-149 min_x1=0.046 & max_y2=0.948!)
        fx1 = max(3.6, min(8.2, gf.frame_x1 * 100.0 + 0.8))
        fy1 = max(2.2, min(4.8, gf.frame_y1 * 100.0))
        fx2 = min(97.0, max(91.5, gf.frame_x2 * 100.0))
        fy2 = min(97.2, max(89.5, gf.frame_y2 * 100.0))
        frame_css = f"left:{fx1:.3f}%;top:{fy1:.3f}%;width:{fx2 - fx1:.3f}%;height:{fy2 - fy1:.3f}%;"
        rot_div = f"<div class='f-rot-margin'>{_esc(rot_margin_txt)}</div>" if (p_idx == 0 and cplan.has_rotated_margin) else ""
        return f"<section class='g-page' data-page='{p_idx}'>{rot_div}<div class='g-frame' style='{frame_css}'>{_emit_node(0, is_root=True)}</div></section>"

    pages_html = [_render_page(pg) for pg in plan.pages]
    box_border_css = (
        f"border-top:0.55px solid {border_c};"
        if cplan.archetype == "maersk_space_strip"
        else f"box-shadow:inset 0 0 0 0.5px {border_c};"
    )
    cap_em = round(cp / tp, 3)
    leg_em = round(max(5.2, cp - 0.6) / tp, 3)
    doc_html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'/><style>"
        f"@page {{ size: {page_w_mm:.1f}mm {page_h_mm:.1f}mm; margin: 0; }}"
        "* { box-sizing: border-box; }"
        "html,body { margin:0; padding:0; background:#fff; color:#111; }"
        f"body {{ font-family: {form_font}; }}"
        f".g-page {{ position:relative; width:{page_w_mm:.1f}mm; height:{page_h_mm:.1f}mm; page-break-after:always; overflow:hidden; }}"
        ".g-page:last-child { page-break-after:auto; }"
        ".g-frame { position:absolute; }"
        ".g-vstack { display:flex; flex-direction:column; }"
        ".g-hstack { display:flex; flex-direction:row; }"
        ".g-slot { flex:0 0 auto; min-width:0; min-height:0; overflow:hidden; }"
        ".g-leaf { position:relative; overflow:hidden; overflow-wrap:normal; }"
        ".v6-nowrap { white-space:nowrap; }"
        f".f-box {{ {box_border_css} }}"
        f".f-cap {{ font-size:{cap_em:.3f}em; font-weight:700; color:{cap_c}; line-height:1.06; margin-bottom:2px; }}"
        f".f-cap-inl {{ font-size:{cap_em:.3f}em; font-weight:700; color:{cap_c}; margin-right:6px; white-space:nowrap; }}"
        ".f-inl-kv { display:flex; align-items:baseline; flex-wrap:wrap; gap:3px; padding-top:2px; }"
        ".f-hdr-split { display:flex; justify-content:space-between; align-items:flex-start; gap:6px; width:100%; height:100%; }"
        ".f-hdr-left { width:62%; }"
        f".f-hdr-right {{ width:36%; border-left:0.5px solid {border_c}; padding-left:5px; text-align:left; }}"
        ".f-sub-h2 { display:flex; width:100%; height:100%; }"
        ".f-sub-c1 { width:48%; padding-right:4px; }"
        f".f-sub-c2 {{ width:52%; border-left:0.5px solid {border_c}; padding-left:5px; }}"
        f".f-mini-frt {{ display:flex; justify-content:space-between; border-top:0.5px solid {border_c}; border-bottom:0.5px solid {border_c}; margin-top:4px; padding:1.5px 2px; font-size:{leg_em:.3f}em; font-weight:700; color:{cap_c}; }}"
        ".f-cap-row { display:flex; justify-content:space-between; align-items:baseline; gap:6px; margin-bottom:2px; }"
        f".clk-corner-tr {{ font-family:{typed_font}; font-size:0.92em; font-weight:700; color:#111; white-space:nowrap; }}"
        f".clk-corner-br {{ position:absolute; right:5px; bottom:3px; font-family:{typed_font}; font-size:0.92em; font-weight:700; color:#111; white-space:nowrap; background:rgba(255,255,255,0.88); padding-left:4px; }}"
        ".f-title-row { display:flex; justify-content:space-between; align-items:center; gap:5px; }"
        f".f-logo {{ font-weight:700; color:{accent_c}; line-height:1.03; letter-spacing:0.015em; }}"
        f".f-stamp {{ font-weight:700; font-size:{round((cp + 1.2) / tp, 3):.3f}em; border:1.1px solid {accent_c}; color:{accent_c}; padding:1px 4px; white-space:nowrap; }}"
        f".f-doc-sub {{ font-size:{cap_em:.3f}em; font-weight:700; color:{cap_c}; margin-top:1px; }}"
        f".f-hq {{ font-size:{leg_em:.3f}em; color:{cap_c}; margin-top:1.5px; }}"
        f".f-preprint-legal {{ font-size:{leg_em:.3f}em; line-height:1.08; color:{cap_c}; text-align:justify; }}"
        f".f-sig-line {{ position:absolute; left:4.5px; right:4.5px; bottom:2.5px; border-top:0.5px solid {border_c}; padding-top:1.5px; font-size:{leg_em:.3f}em; color:{cap_c}; }}"
        f".f-rot-margin {{ position:absolute; left:1.1%; top:46%; transform:rotate(-90deg) translateX(-50%); transform-origin:left top; font-size:{max(5.3, cp - 0.5):.2f}pt; color:{cap_c}; white-space:nowrap; }}"
        f".clk-typed {{ font-family:{typed_font}; font-size:1em; font-weight:{typed_wt}; line-height:1.18; color:#111; }}"
        ".clk-name { font-weight:700; }"
        ".f-bl-hi { font-size:1.18em; font-weight:700; }"
        f".f-cargo-open {{ width:100%; height:100%; {box_border_css} display:flex; flex-direction:column; }}"
        f".f-cargo-hdr {{ display:flex; width:100%; border-bottom:0.8px solid {border_c}; background:{hdr_bg}; font-size:{cp:.2f}pt; font-weight:700; color:{cap_c}; }}"
        f".f-cargo-hdr > span {{ padding:2.5px 4px; border-right:0.5px solid {border_c}; }}"
        ".f-cargo-hdr > span:last-child { border-right:none; }"
        ".f-cargo-canvas { position:relative; flex:1 1 auto; width:100%; padding:5px 6px; overflow:hidden; }"
        ".f-cargo-vrules { position:absolute; inset:0; pointer-events:none; }"
        f".f-cargo-vrules > span {{ position:absolute; top:0; bottom:0; width:0; border-left:0.5px solid {border_c}; }}"
        f".clk-edi-pre {{ margin:0; font-family:{typed_font}; font-size:0.86em; font-weight:700; line-height:1.20; white-space:pre; color:#111; }}"
        ".clk-open-wrap { display:flex; flex-direction:column; justify-content:space-between; height:100%; }"
        f".clk-flex-top {{ display:flex; width:100%; font-family:{typed_font}; font-size:0.94em; font-weight:{typed_wt}; line-height:1.18; color:#111; }}"
        ".clk-flex-top > div { padding-right:5px; }"
        ".clk-mid-wrap { width:100%; }"
        f".clk-mid-tbl {{ width:100%; border-collapse:collapse; font-family:{typed_font}; font-size:0.91em; color:#111; }}"
        ".clk-mid-tbl th { text-align:left; font-weight:400; font-size:0.96em; padding:1.5px 4px 2.5px 0; border-bottom:0.45px solid #cbd5e1; }"
        ".clk-mid-tbl td { font-weight:700; padding:2px 4px 1.5px 0; vertical-align:top; }"
        f".clk-space-tbl {{ width:100%; border-collapse:collapse; font-family:{typed_font}; font-size:0.91em; color:#111; }}"
        f".clk-space-tbl th {{ text-align:left; font-family:{form_font}; font-size:{cap_em:.3f}em; font-weight:700; color:{cap_c}; padding:1.5px 4px 2px 0; border-bottom:0.5px solid {border_c}; }}"
        ".clk-space-tbl td { padding:2px 4px 1.5px 0; vertical-align:top; }"
        f".clk-strip-block {{ font-family:{typed_font}; font-size:0.92em; font-weight:{typed_wt}; line-height:1.24; color:#111; }}"
        f".clk-bot-stamps {{ font-family:{typed_font}; font-size:0.93em; line-height:1.21; color:#111; padding-top:4px; }}"
        f".clk-rl-cols {{ position:relative; z-index:2; display:flex; width:100%; font-family:{typed_font}; font-size:0.94em; font-weight:{typed_wt}; line-height:1.18; color:#111; }}"
        f".clk-cross-sob {{ position:absolute; z-index:3; left:63%; bottom:16%; font-family:{typed_font}; font-size:0.93em; line-height:1.18; color:#111; background:rgba(255,255,255,0.78); padding:2px 5px; }}"
        f".clk-cross-say {{ position:absolute; z-index:3; left:18%; right:8%; bottom:3%; text-align:center; font-family:{typed_font}; font-size:0.90em; line-height:1.18; color:#111; background:rgba(255,255,255,0.82); padding:2px 5px; }}"
        f".clk-tot-bar {{ display:flex; justify-content:space-between; align-items:center; width:100%; height:100%; padding:1px 5px; font-family:{typed_font}; font-size:0.93em; font-weight:700; background:{hdr_bg}; }}"
        ".f-empty-frt { width:100%; height:100%; border-collapse:collapse; table-layout:fixed; }"
        f".f-empty-frt th {{ font-size:{leg_em:.3f}em; font-weight:700; color:{cap_c}; border-bottom:0.55px solid {border_c}; border-right:0.5px solid {border_c}; padding:1.5px 3px; text-align:left; }}"
        f".f-empty-frt td {{ font-family:{typed_font}; font-size:0.88em; font-weight:{typed_wt}; border-right:0.5px solid {border_c}; border-bottom:0.35px solid #cbd5e1; padding:1.5px 4px; vertical-align:top; }}"
        ".f-empty-frt th:last-child, .f-empty-frt td:last-child { border-right:none; }"
        f".clk-rider-tbl {{ width:100%; border-collapse:collapse; font-family:{typed_font}; font-size:0.93em; }}"
        f".clk-rider-tbl th {{ font-family:{form_font}; font-size:{cap_em:.3f}em; font-weight:700; color:{cap_c}; background:{hdr_bg}; border:0.5px solid {border_c}; padding:2.5px 4px; text-align:left; text-transform:uppercase; }}"
        f".clk-rider-tbl td {{ border:0.45px solid {border_c}; padding:3px 4px; vertical-align:top; font-weight:{typed_wt}; }}"
        ".g-tc-h { font-size:0.70em; font-weight:700; line-height:1.12; margin-top:2.2px; margin-bottom:0.6px; color:#111; }"
        ".g-tc-p { font-size:0.62em; line-height:1.08; margin-bottom:1.8px; text-align:justify; color:#222; }"
        f".f-bot-line {{ display:flex; justify-content:space-between; align-items:center; width:100%; height:100%; font-size:{leg_em:.3f}em; font-weight:700; color:{cap_c}; }}"
        "</style></head><body><!-- FLOW_V61_CLERK_CANVAS_RENDERER -->"
        f"{''.join(pages_html)}</body></html>"
    )
    meta = {
        "clerk_archetype": cplan.archetype,
        "palette": pal["name"],
        "typed_font": cplan.typed_font_name,
        "pid_placement": cplan.pid_placement,
        "freight_in_cargo": cplan.freight_in_cargo,
        "sob_in_cargo": cplan.sob_in_cargo,
        "sob_crosses_rule": cplan.sob_crosses_rule,
        "has_rotated_margin": cplan.has_rotated_margin,
        "total_pages": total_pages,
        "native_flow_p0_leaves": len([n for n in plan.pages[0].nodes if n.node_kind == "leaf"]),
    }
    return doc_html, meta
