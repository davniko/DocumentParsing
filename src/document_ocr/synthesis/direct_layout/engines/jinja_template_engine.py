"""Engine 6: Modular Donor-Free Jinja2 HTML+CSS Template Pool (`jinja_template_engine`).

Renders Page 0 from a curated, strictly validated pool of structurally orthogonal,
100% donor-free Jinja2 `.html.j2` maritime B/L templates (`data/synthesis/v33_template_pool/validated/`),
all consuming the exact same immutable `Page0ContentBundle` and `PhysicalSheetFrame`
as Engines 1-4.

Guarantees enforced centrally by this engine (never delegated to ad-hoc template logic):
  1. Single-print `deliveryAgent` invariant (0.0% double-print, 0.0% omission):
     `parties.delivery_agent.present` is True if and only if `deliveryAgent` exists,
     is not placed on the rider, and was not already injected into `desc_col` (`mid_cargo`).
  2. Strict HTML auto-escaping (`autoescape=True`) with `markupsafe.Markup` exclusively
     for pre-sanitized `*_html` fragments + `jinja2.StrictUndefined` so any broken
     template variable fails loudly instead of silently dropping fields.
  3. Physical print margins and a versioned request to measure and fit the live
     Chromium page. The capture receipt records remaining infeasibility.
  4. Dynamic typography/density budget (`typo`) calibrated to actual wrapped party,
     cargo, freight, and delivery-agent line counts.
"""

from __future__ import annotations

import html as html_lib
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from jinja2 import Environment, StrictUndefined, Template
from markupsafe import Markup

from document_ocr.synthesis.direct_layout.engines.bundle import Page0ContentBundle
from document_ocr.synthesis.direct_layout.engines.flow_template_compiler import (
    score_template_blueprint_affinity,
    summarize_flow_blueprint,
)
from document_ocr.synthesis.direct_layout.engines.physical_effects import (
    build_authentic_lower_clauses_html,
    build_cargo_corner_stamp_html,
    build_diagonal_watermark_html,
    build_full_width_freight_table_html,
    build_scanner_artifact_strip_html,
    build_tiled_diagonal_watermark_html,
    build_varied_freight_block_html,
    clip_concise_legal_paragraphs,
    estimate_wrapped_cargo_lines,
    estimate_wrapped_party_lines,
    filter_short_export_refs,
    sample_physical_sheet_frame,
)

from document_ocr.synthesis.direct_layout.jinja_bounds import JINJA_MARKER, MIN_BASE_PT
from document_ocr.synthesis.direct_layout.macro_layout.schema import MacroLayoutBlueprint

_REPO_ROOT = Path(__file__).resolve().parents[5]
DEFAULT_TEMPLATE_POOL_DIR = _REPO_ROOT / "data" / "synthesis" / "v33_template_pool" / "validated"

_STYLE_BLOCK_RE = re.compile(r"<style\b[^>]*>(.*?)</style>", re.IGNORECASE | re.DOTALL)


@dataclass(frozen=True, slots=True)
class JinjaTemplateEntry:
    """Loaded, pre-compiled donor-free Page-0 Jinja2 template with validated metadata."""

    template_id: str
    path: Path
    archetype: str
    form_style: str
    da_zone: str
    weight: float
    compiled: Template
    meta: Mapping[str, Any]


_JINJA_ENV = Environment(
    autoescape=True,
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
)

_POOL_CACHE: dict[Path, tuple[JinjaTemplateEntry, ...]] = {}


def _esc(text: str) -> str:
    return html_lib.escape(str(text), quote=True)


def _nw(text: str) -> str:
    return f'<span class="nw">{_esc(text)}</span>'


def _rt_html(lines: tuple[str, ...]) -> Markup:
    non_empty = [x for x in lines if str(x).strip()]
    if not non_empty:
        return Markup("&nbsp;")
    return Markup(
        "<br/>".join(
            f"<b>{_esc(x)}</b>" if idx == 0 else _esc(x) for idx, x in enumerate(non_empty)
        )
    )


def _join_loc_plain(lines: tuple[str, ...]) -> str:
    parts = [str(x).strip() for x in lines if str(x).strip()]
    return ", ".join(parts)


def clear_jinja_template_pool_cache() -> None:
    """Clear the in-process compiled template cache (e.g., after generating a new pool)."""
    _POOL_CACHE.clear()


def load_jinja_template_pool(
    pool_dir: Path | None = None,
) -> tuple[JinjaTemplateEntry, ...]:
    """Load and compile all validated `.html.j2` templates from `pool_dir` cleanly."""
    resolved = (pool_dir or DEFAULT_TEMPLATE_POOL_DIR).resolve()
    cached = _POOL_CACHE.get(resolved)
    if cached is not None:
        return cached
    if not resolved.exists():
        return ()

    entries: list[JinjaTemplateEntry] = []
    for tpl_path in sorted(resolved.glob("*.html.j2")):
        tid = tpl_path.name[: -len(".html.j2")]
        meta_path = resolved / f"{tid}.meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Validated Jinja2 template {tpl_path} is missing required metadata sidecar {meta_path}"
            )
        meta_obj = json.loads(meta_path.read_text(encoding="utf-8"))
        if not meta_obj.get("validated", False):
            continue
        source = tpl_path.read_text(encoding="utf-8")
        compiled = _JINJA_ENV.from_string(source)
        entries.append(
            JinjaTemplateEntry(
                template_id=tid,
                path=tpl_path,
                archetype=str(meta_obj.get("archetype") or "custom"),
                form_style=str(meta_obj.get("form_style") or "semi_ruled"),
                da_zone=str(meta_obj.get("da_zone") or "upper_right"),
                weight=float(meta_obj.get("weight", 1.0)),
                compiled=compiled,
                meta=meta_obj,
            )
        )
    out = tuple(entries)
    _POOL_CACHE[resolved] = out
    return out


def select_jinja_template(
    *,
    form_style: str,
    rng: random.Random,
    explicit_template_id: str = "",
    pool_dir: Path | None = None,
    page0: MacroLayoutBlueprint | None = None,
) -> JinjaTemplateEntry:
    """Select a validated donor-free Jinja2 template steered gently by Flow-v5 geometry."""
    pool = load_jinja_template_pool(pool_dir)
    if not pool:
        raise RuntimeError(
            f"No validated Jinja2 templates available in {(pool_dir or DEFAULT_TEMPLATE_POOL_DIR).resolve()}"
        )
    if explicit_template_id:
        for entry in pool:
            if entry.template_id == explicit_template_id:
                return entry
        raise KeyError(
            f"Requested Jinja2 template_id={explicit_template_id!r} not found in validated pool "
            f"({[e.template_id for e in pool]})"
        )
    if page0 is not None:
        bp_summary = summarize_flow_blueprint(page0)
        weights = [
            max(
                0.05,
                entry.weight
                * score_template_blueprint_affinity(page0, entry.meta, bp_summary=bp_summary),
            )
            for entry in pool
        ]
    else:
        # Mild 1.6x preference to matching Flow `form_style` while keeping ALL templates active
        weights = [
            max(0.05, entry.weight * (1.6 if entry.form_style == form_style else 1.0))
            for entry in pool
        ]
    return rng.choices(pool, weights=weights, k=1)[0]


def build_jinja_page0_context(
    b: Page0ContentBundle,
    rng: random.Random,
    *,
    template_meta: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build the strictly escaped, policy-coherent Jinja2 template context from `Page0ContentBundle`.

    Returns `(template_context, sheet_wrapper_info)`.
    """
    sheet = sample_physical_sheet_frame(
        page_w_mm=b.page_w_mm,
        page_h_mm=b.page_h_mm,
        hull_x1=b.hull_x1,
        hull_x2=b.hull_x2,
        hull_y1=b.hull_y1,
        hull_y2=b.hull_y2,
        scan_profile=b.scan_profile,
        rng=rng,
    )

    is_mono = "Mono" in b.data_font or "Courier" in b.data_font
    # Physically calibrated Page-0 vertical line occupancy (avoids overcounting side-by-side columns
    # or double-counting mid_cargo DA which is already embedded inside b.cargo_col_specs!).
    n_party_lines = int(
        round(
            0.68
            * estimate_wrapped_party_lines(
                b.shipper_plain, b.consignee_plain, b.notify_plain, chars_per_line=44
            )
        )
    )
    n_alloc_lines = len(b.bottom_alloc_rows) + (1 if b.bottom_alloc_header else 0)
    n_cargo_lines = (
        int(round(0.78 * estimate_wrapped_cargo_lines(b.cargo_col_specs, is_mono=is_mono)))
        + n_alloc_lines
    )
    da_in_layout = bool(
        b.delivery_html
        and (not b.delivery_agent_on_rider)
        and b.delivery_agent_placement != "mid_cargo"
    )
    n_da_lines = (
        estimate_wrapped_party_lines(b.delivery_plain, chars_per_line=38) + 1
        if da_in_layout
        else 0
    )
    n_fwd_lines = (
        estimate_wrapped_party_lines(b.forwarding_plain, chars_per_line=38) + 1
        if b.forwarding_html
        else 0
    )
    n_n2_lines = (
        estimate_wrapped_party_lines(b.notify2_plain, chars_per_line=38) + 1
        if (b.notify2_html and b.notify2_in_upper)
        else 0
    )
    n_frt_rows = min(4 if n_cargo_lines <= 22 else 3, len(b.freight_charge_rows))
    if n_cargo_lines > 30:
        n_frt_rows = min(n_frt_rows, 2)

    total_est = (
        n_party_lines
        + n_cargo_lines
        + n_frt_rows
        + int(round(0.55 * max(n_da_lines, n_fwd_lines + n_n2_lines)))
        + 10
    )
    # Decouple legal/disclaimer clause selection strictly from deliveryAgent line count
    # (eliminates the 0.787-0.884 AUC DA-presence boilerplate shortcut!).
    clause_est = n_party_lines + n_cargo_lines + n_frt_rows + 10

    if total_est <= 40:
        base_pt = round(rng.uniform(8.1, 9.1), 2)
        cargo_pt = round(rng.uniform(7.7, 8.7), 2)
        cap_pt = round(rng.uniform(5.7, 6.4), 2)
        body_lh = round(rng.uniform(1.25, 1.36), 2)
        cargo_lh = round(rng.uniform(1.23, 1.34), 2)
        cell_pad_v = round(rng.uniform(3.2, 5.4), 1)
    elif total_est <= 54:
        base_pt = round(rng.uniform(7.2, 8.1), 2)
        cargo_pt = round(rng.uniform(6.9, 7.8), 2)
        cap_pt = round(rng.uniform(5.4, 6.0), 2)
        body_lh = round(rng.uniform(1.18, 1.28), 2)
        cargo_lh = round(rng.uniform(1.17, 1.26), 2)
        cell_pad_v = round(rng.uniform(1.8, 3.4), 1)
    else:
        base_pt = round(rng.uniform(MIN_BASE_PT, 6.8), 2)
        cargo_pt = round(rng.uniform(5.7, 6.5), 2)
        cap_pt = round(rng.uniform(4.9, 5.4), 2)
        body_lh = round(rng.uniform(1.12, 1.18), 2)
        cargo_lh = round(rng.uniform(1.11, 1.17), 2)
        cell_pad_v = round(rng.uniform(0.9, 1.4), 1)

    micro_pt = round(max(5.1, cap_pt - 0.30), 2)
    title_pt = round(rng.uniform(14.0, 20.5), 1)
    wm_pt = round(rng.uniform(19.0, 26.0), 1)
    bl_pt = round(min(11.0, max(7.6, base_pt + rng.uniform(1.0, 1.9))), 2)
    scan_kern_css = (
        f"letter-spacing:{b.tight_scan_kerning_px:.2f}px;"
        if b.tight_scan_kerning_px != 0.0
        else ""
    )

    # Carrier wordmark & subtitle
    wordmark_text = ""
    if not b.hide_carrier_in_hdr and b.show_giant_wordmark and b.disp_carrier:
        wm_words = [w for w in b.disp_carrier.split() if w]
        wordmark_text = (
            wm_words[0].upper()[:14]
            if (wm_words and len(wm_words[0]) >= 3 and rng.random() < 0.60)
            else "".join(w[0] for w in wm_words[:3]).upper()[:6]
        ) or "LINE"
    sub_carrier = (
        f"{b.disp_carrier} | {b.status_badge}"
        if (b.disp_carrier and b.status_badge)
        else (b.disp_carrier or b.status_badge or "PORT TO PORT OR COMBINED TRANSPORT")
    )

    # Route & transport (respecting separate_vessel_voyage and top-header voyage placement!)
    use_ded_ts = bool(b.transshipment_dedicated_cell and b.transshipment_str)
    voy_in_header = bool(b.voyage_in_top_left_header or b.voyage_in_top_right_header)
    omit_voy_in_vsl = bool(b.separate_vessel_voyage or voy_in_header)
    if omit_voy_in_vsl:
        vsl_lines = tuple(
            x
            for x in (
                b.vessel_display,
                b.imo_or_ref_line,
                f"TRANSSHIPMENT: {b.transshipment_str}"
                if (b.transshipment_str and not use_ded_ts)
                else "",
            )
            if x
        )
    else:
        vsl_lines = b.vessel_plain
    if b.imo_or_ref_line and not any(b.imo_or_ref_line in s for s in vsl_lines):
        vsl_lines = (*vsl_lines, b.imo_or_ref_line)
    voy_in_route = bool(b.voyage_display and b.separate_vessel_voyage and not voy_in_header)
    if b.transshipment_str and (not use_ded_ts) and not any(b.transshipment_str in s for s in vsl_lines):
        vsl_lines = (*vsl_lines, f"TRANSSHIPMENT: {b.transshipment_str}")

    # Cargo columns
    right_align_nums = rng.random() < 0.70
    n_cols = len(b.cargo_col_specs)
    num_start = 2 if n_cols == 3 else n_cols - 2
    cargo_columns: list[dict[str, Any]] = []
    for idx_c, ((hdr_lbl, w_pct), (ls, _)) in enumerate(
        zip(b.cargo_hdr_cols, b.cargo_col_specs, strict=True)
    ):
        is_num = idx_c >= num_start
        cargo_columns.append(
            {
                "header_html": Markup(hdr_lbl),
                "width_pct": round(float(w_pct), 2),
                "body_html": Markup("<br/>".join(ls)) if ls else Markup("&nbsp;"),
                "align": "right" if (right_align_nums and is_num) else "left",
                "is_num": is_num,
            }
        )

    alloc_strip_html = ""
    if b.bottom_alloc_rows:
        hdr_div = (
            f'<div class="jt-cap" style="margin-bottom:1.5px;">{_esc(b.bottom_alloc_header)}</div>'
            if b.bottom_alloc_header
            else ""
        )
        rows_div = "<br/>".join(b.bottom_alloc_rows)
        # Allow floating unruled container rows (~55% borderless when unheaded) matching real OCR scans!
        alloc_border = (
            f"border-top:0.5px solid {b.border_color};"
            if (b.bottom_alloc_header or rng.random() < 0.45)
            else ""
        )
        alloc_lpad = 4 if b.bottom_alloc_header else rng.choice([2, 4, 8, 14])
        alloc_strip_html = (
            f'<div class="jt-alloc" style="width:100%;text-align:left;padding:3px 4px 3px {alloc_lpad}px;'
            f'{alloc_border}font-family:{b.data_font};'
            f'font-size:{max(5.8, cargo_pt - 0.4):.2f}pt;line-height:1.22;">'
            f"{hdr_div}{rows_div}</div>"
        )

    totals_html = ""
    if b.show_totals_bar and b.totals_bar_cells:
        tot_inner = " &nbsp;|&nbsp; ".join(f"<b>{_esc(x)}</b>" for x in b.totals_bar_cells)
        tot_align = rng.choice(["left", "center", "center", "right"])
        totals_html = f'<div class="jt-tot" style="text-align:{tot_align};width:100%;">{tot_inner}</div>'
    elif b.totals_line_text:
        tot_align = rng.choice(["left", "center", "center", "right"])
        totals_html = f'<div class="jt-tot" style="text-align:{tot_align};width:100%;">{_esc(b.totals_line_text)}</div>'
    if alloc_strip_html:
        totals_html = alloc_strip_html + totals_html

    cargo_stamp_html = build_cargo_corner_stamp_html(
        doc_type=b.doc_type,
        neg=b.negotiability,
        num_orig=b.num_orig,
        frt_arr=b.freight_arr,
        carrier_code=b.carrier_code or None,
        n_cargo_lines=n_cargo_lines,
        rng=rng,
        bare_waybill=b.bare_waybill,
    )

    # Freight blocks (varied table / prose / checkbox / full-width — strictly independent of DA!)
    use_full_width_frt = bool(
        (not b.freight_checkbox_mode) and clause_est <= 46 and rng.random() < 0.30
    )
    if use_full_width_frt:
        freight_block_html = build_full_width_freight_table_html(
            freight_arr=b.freight_arr,
            freight_place=b.freight_place,
            freight_charge_rows=b.freight_charge_rows,
            n_frt_rows=min(3, n_frt_rows),
            table_cls="jt-frt-tbl",
            rng=rng,
            freight_cargo_only=b.freight_cargo_only,
        )
    else:
        freight_block_html = build_varied_freight_block_html(
            freight_arr=b.freight_arr,
            freight_place=b.freight_place,
            freight_checkbox_mode=b.freight_checkbox_mode,
            freight_charge_rows=b.freight_charge_rows,
            n_frt_rows=n_frt_rows,
            table_cls="jt-frt-tbl",
            cap_cls="jt-cap",
            micro_cls="jt-micro",
            rng=rng,
            freight_cargo_only=b.freight_cargo_only,
        )

    # The realizer omits cargo-only payment terms from freight_lines.
    # The same summary can still carry the movement selected for the footer.
    freight_summary_html = (
        "<br/>".join(
            f"<b>{_esc(x)}</b>" if (i == 0 and b.use_bare_frt_place) else _esc(x)
            for i, x in enumerate(b.freight_lines[:3])
        )
        if b.freight_lines
        else "&nbsp;"
    )

    # Lower clauses: decoupled from deliveryAgent presence (gated only on DA-independent clause_est + coin flip)
    if use_full_width_frt or clause_est > 44 or rng.random() < 0.35:
        lower_clauses_html = ""
    else:
        concise_lc_pool = [
            "RECEIVED by the Carrier from the Shipper in apparent good order and condition unless otherwise noted herein, to be transported subject to the terms and conditions on the reverse side hereof.",
            "ABOVE PARTICULARS AS DECLARED BY SHIPPER. Carrier has not checked the weight, measure, quantity, quality, contents, or value of goods packed inside sealed containers.",
            "FREIGHT AND CHARGES are earned upon receipt of Goods by the Carrier and shall be paid in full without offset. Carrier has a lien on the Goods for all freight, demurrage, and port charges.",
            "APPLICABLE LAW & JURISDICTION: Except as otherwise compulsorily provided by Hague-Visby Rules or local statute, disputes under this contract of carriage shall be governed by maritime law.",
        ]
        lc_txt = rng.choice(concise_lc_pool)
        lower_clauses_html = (
            f'<div class="jt-lc" style="font-size:{max(5.3, cap_pt - 0.15):.2f}pt;line-height:1.18;'
            f'color:{b.caption_color};border-top:0.5px solid {b.border_color};padding:2px 2px 1px 2px;">'
            f"{_esc(lc_txt)}</div>"
        )

    # Issue place / Issue date / Shipped on Board: 4-way authentic liner contrast
    # (PDI | SOB, SOB | PDI, Place+SOB | Date of Issue, Place | Date of Issue + SOB)
    sob_in_footer = bool(b.sob_date_str and not b.sob_only_in_cargo)
    if b.combined_place_date_issue and b.place_of_issue_str and b.issue_date_str:
        if sob_in_footer and b.reversed_sob_above_issue:
            pdi_cap = rng.choice(["SHIPPED ON BOARD DATE", "LADEN ON BOARD", "ON BOARD DATE"])
            pdi_html = f"<b>{_nw(b.sob_date_str)}</b>"
            date_cap = "PLACE AND DATE OF ISSUE"
            date_html = f"<b>{_esc(b.place_of_issue_str)}, {_nw(b.issue_date_str)}</b>"
        else:
            pdi_cap = "PLACE AND DATE OF ISSUE"
            pdi_html = f"<b>{_esc(b.place_of_issue_str)}, {_nw(b.issue_date_str)}</b>"
            date_cap = rng.choice(["SHIPPED ON BOARD", "SHIPPED ON BOARD DATE", "LADEN ON BOARD"])
            date_html = f"<b>{_nw(b.sob_date_str)}</b>" if sob_in_footer else "&nbsp;"
    elif b.place_of_issue_str and b.issue_date_str:
        if sob_in_footer and b.reversed_sob_above_issue:
            pdi_cap = rng.choice(["PLACE OF ISSUE", "ISSUED AT"])
            pdi_html = (
                f"<b>{_esc(b.place_of_issue_str)}</b><br/>"
                f'<span class="jt-cap-inl">SHIPPED ON BOARD DATE:</span> <b>{_nw(b.sob_date_str)}</b>'
            )
            date_cap = rng.choice(["DATE OF ISSUE", "DATED", "ISSUED ON"])
            date_html = f"<b>{_nw(b.issue_date_str)}</b>"
        else:
            pdi_cap = rng.choice(["PLACE OF ISSUE", "ISSUED AT", "PLACE OF B/L ISSUE"])
            pdi_html = f"<b>{_esc(b.place_of_issue_str)}</b>"
            date_cap = rng.choice(["DATE OF ISSUE", "DATED", "ISSUED ON"])
            if sob_in_footer:
                date_html = (
                    f"<b>{_nw(b.issue_date_str)}</b><br/>"
                    f'<span class="jt-cap-inl">SHIPPED ON BOARD:</span> <b>{_nw(b.sob_date_str)}</b>'
                )
            else:
                date_html = f"<b>{_nw(b.issue_date_str)}</b>"
    else:
        if b.issue_date_str and sob_in_footer and not b.place_of_issue_str:
            if b.reversed_sob_above_issue:
                pdi_cap = "SHIPPED ON BOARD DATE"
                pdi_html = f"<b>{_nw(b.sob_date_str)}</b>"
                date_cap = "DATE OF ISSUE"
                date_html = f"<b>{_nw(b.issue_date_str)}</b>"
            else:
                pdi_cap = "DATE OF ISSUE"
                pdi_html = f"<b>{_nw(b.issue_date_str)}</b>"
                date_cap = "SHIPPED ON BOARD"
                date_html = f"<b>{_nw(b.sob_date_str)}</b>"
        else:
            pdi_cap = rng.choice(["PLACE OF ISSUE", "ISSUED AT"])
            pdi_html = f"<b>{_esc(b.place_of_issue_str)}</b>" if b.place_of_issue_str else "&nbsp;"
            if b.issue_date_str and sob_in_footer:
                date_cap = "DATE OF ISSUE"
                date_html = (
                    f"<b>{_nw(b.issue_date_str)}</b><br/>"
                    f'<span class="jt-cap-inl">SHIPPED ON BOARD:</span> <b>{_nw(b.sob_date_str)}</b>'
                )
            elif b.issue_date_str:
                date_cap = "DATE OF ISSUE"
                date_html = f"<b>{_nw(b.issue_date_str)}</b>"
            elif sob_in_footer:
                date_cap = "SHIPPED ON BOARD"
                date_html = f"<b>{_nw(b.sob_date_str)}</b>"
            else:
                date_cap = "LADEN ON BOARD"
                date_html = "&nbsp;"

    originals_cap = b.originals_cap or (
        "NUMBER OF ORIGINAL WAYBILLS"
        if b.doc_type == "SEA_WAYBILL"
        else "NUMBER OF ORIGINAL BILLS OF LADING"
    )
    originals_html = (
        f"<b>{_esc(b.originals_str)}</b>"
        if b.originals_str
        else ("WAYBILL - NON-NEGOTIABLE" if b.doc_type == "SEA_WAYBILL" else "&nbsp;")
    )

    # Upper legal paragraphs (4-6 wide lines in y=[0.15..0.35], decoupled from DA line count)
    ul_max_chars = 440 if clause_est <= 42 else (280 if clause_est <= 50 else 170)
    concise_legals = clip_concise_legal_paragraphs(b.upper_legal_paragraphs, max_chars=ul_max_chars)
    upper_legal_html = "<br/>".join(_esc(p) for p in concise_legals) if concise_legals else ""

    # Enriched mid-cargo particulars & carriage disclaimer — strictly independent of DA presence!
    mid_disclaimer_text = b.mid_disclaimer
    k_ex = (
        rng.choice([1, 2])
        if clause_est <= 38
        else (rng.choice([0, 1]) if clause_est <= 46 else 0)
    )
    if k_ex > 0:
        # Cargo notices must also work on express releases and waybills.
        # Only the document-specific witness can impose surrender of an original.
        extra_clauses = [
            "Above particulars as declared by Shipper, but without responsibility of or representation by Carrier.",
            "Shipper's load, stow, weight and count. Said to contain.",
            "All terminal handling, storage, demurrage, and detention charges at discharge port are for Consignee's account.",
            "The terms of carriage are incorporated herein and available from any Carrier office.",
            "Empty containers are to be returned clean, dry and undamaged within allowed free time at destination.",
            "The Carrier may open any container or package to inspect, weigh and measure the Goods.",
        ]
        picked = rng.sample(extra_clauses, k=k_ex)
        if mid_disclaimer_text.isupper():
            picked = [clause.upper() for clause in picked]
        mid_disclaimer_text = " ".join(x for x in (mid_disclaimer_text, *picked) if x)

    # Corporate footer & Carrier Office negative contrast block (mutually exclusive with DA!)
    show_carrier_office = bool(
        (not da_in_layout)
        and (not b.delivery_html)
        and b.carrier_office_distractor_lines
        and rng.random() < 0.70
    )
    co_html = (
        "<br/>".join(
            f"<b>{_esc(ln)}</b>" if i == 0 else _esc(ln)
            for i, ln in enumerate(b.carrier_office_distractor_lines)
        )
        if show_carrier_office
        else ""
    )
    corp_bits = list(b.footer_corporate_lines[:2])
    if b.footer_carrier_contact:
        corp_bits.append(b.footer_carrier_contact)
    if corp_bits:
        corp_align = rng.choice(["left", "center", "center", "right"])
        corporate_html = (
            f'<div class="jt-corp" style="text-align:{corp_align};width:100%;">'
            + "<br/>".join(_esc(x) for x in corp_bits)
            + "</div>"
        )
    else:
        corporate_html = ""

    form_ver_text = b.form_version_footer or (
        rng.choice(
            [
                "*APPLICABLE ONLY WHEN THIS DOCUMENT IS USED AS A COMBINED TRANSPORT BILL OF LADING",
                "TERMS AND CONDITIONS CONTINUED ON REVERSE SIDE",
                (
                    "NON-NEGOTIABLE WAYBILL - CARRIER STANDARD TERMS APPLY"
                    if b.bare_waybill
                    else "NON-NEGOTIABLE SEA WAYBILL - CMI UNIFORM RULES APPLY"
                )
                if b.doc_type == "SEA_WAYBILL"
                else "CARRIER STANDARD FORM - SUBJECT TO REVERSE CONDITIONS",
            ]
        )
        if clause_est <= 64 and rng.random() < 0.85
        else ""
    )

    short_refs = filter_short_export_refs(b.export_ref_lines)
    orig_upper_cap = (
        "ORIGIN CODE / COUNTRY OF ORIGIN"
        if b.goods_origin_id
        else "POINT AND COUNTRY OF ORIGIN OF GOODS"
    )
    n2_cap = rng.choice(["2ND NOTIFY PARTY", "ALSO NOTIFY PARTY", "SECOND NOTIFY PARTY"])

    ctx: dict[str, Any] = {
        "typo": {
            "base_pt": base_pt,
            "cargo_pt": cargo_pt,
            "cap_pt": cap_pt,
            "micro_pt": micro_pt,
            "title_pt": title_pt,
            "wm_pt": wm_pt,
            "bl_pt": bl_pt,
            "body_lh": body_lh,
            "cargo_lh": cargo_lh,
            "cell_pad_v": cell_pad_v,
            "body_font": Markup(b.body_font),
            "data_font": Markup(b.data_font),
            "title_font": Markup(b.title_font),
            "accent_color": b.accent_color,
            "border_color": b.border_color,
            "header_bg": b.header_bg,
            "caption_color": b.caption_color,
            "border_width_px": b.border_width_px,
            "banner_inverted": b.banner_inverted,
            "scan_kern_css": Markup(scan_kern_css),
            "total_est": total_est,
            "is_dense": clause_est > 50,
            "is_very_dense": clause_est > 60,
        },
        "doc": {
            "title_text": b.title_text,
            "doc_type": b.doc_type,
            "negotiability": b.negotiability,
            "bare_waybill": b.bare_waybill,
            "carrier_name": b.carrier_name,
            "disp_carrier": b.disp_carrier,
            "hide_carrier_in_hdr": b.hide_carrier_in_hdr,
            "status_badge": b.status_badge,
            "sub_carrier": sub_carrier,
            "carrier_hq_line": b.carrier_hq_line if not b.hide_carrier_in_hdr else "",
            "wordmark_text": wordmark_text,
            "bl_num": b.bl_num,
            "bl_cap": b.bl_cap,
            "master_bl": b.master_bl or "",
            "orig_bl_num": b.orig_bl_num or "",
            "booking_num": b.booking_num or "",
            "bkg_cap": b.bkg_cap,
            "booking_before_bl": b.booking_before_bl,
            "carrier_code": b.carrier_code or "",
            "carrier_code_html": Markup(b.carrier_code_html) if b.carrier_code_html else Markup(""),
            "export_ref_cap": b.export_ref_cap,
            "export_ref_lines": short_refs[:3],
            "service_mode_str": b.service_mode_str,
            "service_mode_upper": b.service_mode_str if b.service_mode_placement == "upper" else "",
            "service_mode_footer": b.service_mode_str if b.service_mode_placement == "footer" else "",
            "voyage_in_top_left": bool(b.voyage_in_top_left_header and b.voyage_display),
            "voyage_in_top_right": bool(b.voyage_in_top_right_header and b.voyage_display),
            "voyage_cap": b.voyage_cap,
            "voyage_display": b.voyage_display,
            "p0_page_tag": b.p0_page_tag,
            "form_version_footer": form_ver_text,
            "total_pages": b.total_pages,
        },
        "parties": {
            "shipper": {
                "cap": b.shipper_cap,
                "html": Markup("<br/>".join(b.shipper_html)) if b.shipper_html else Markup("&nbsp;"),
                "present": bool(b.shipper_html),
            },
            "consignee": {
                "cap": b.consignee_cap,
                "html": Markup("<br/>".join(b.consignee_html)) if b.consignee_html else Markup("&nbsp;"),
                "present": bool(b.consignee_html),
            },
            "notify": {
                "cap": b.notify_cap,
                "html": Markup("<br/>".join(b.notify_html)) if b.notify_html else Markup("&nbsp;"),
                "present": bool(b.notify_html),
            },
            "notify2_upper": {
                "cap": n2_cap,
                "html": Markup("<br/>".join(b.notify2_html)) if (b.notify2_html and b.notify2_in_upper) else Markup(""),
                "present": bool(b.notify2_html and b.notify2_in_upper),
            },
            "forwarding": {
                "cap": b.forwarding_cap,
                "html": Markup("<br/>".join(b.forwarding_html)) if b.forwarding_html else Markup("&nbsp;"),
                "present": bool(b.forwarding_html),
                "show_empty_box": bool(b.empty_forwarding_box and not b.forwarding_html),
            },
            "delivery_agent": {
                "cap": b.delivery_cap,
                "html": Markup("<br/>".join(b.delivery_html)) if da_in_layout else Markup("&nbsp;"),
                "present": da_in_layout,
                "show_empty_box": bool(b.empty_delivery_box and not b.delivery_html),
            },
            "carrier_office": {
                "cap": b.carrier_office_distractor_cap or "CARRIER ORIGIN OFFICE",
                "html": Markup(co_html),
                "present": show_carrier_office,
            },
        },
        "route": {
            "pre_carriage": {
                "cap": b.pre_carriage_cap,
                "html": _rt_html(b.pre_carriage_lines),
                "text": _join_loc_plain(b.pre_carriage_lines),
            },
            "place_of_receipt": {
                "cap": b.place_of_receipt_cap,
                "html": _rt_html(b.place_of_receipt_lines),
                "text": _join_loc_plain(b.place_of_receipt_lines),
            },
            "vessel": {
                "cap": b.vessel_cap,
                "html": _rt_html(vsl_lines),
                "text": " ".join(vsl_lines),
            },
            "voyage": {
                "cap": b.voyage_cap,
                "html": Markup(f"<b>{_nw(b.voyage_display)}</b>") if voy_in_route else Markup("&nbsp;"),
                "text": b.voyage_display if voy_in_route else "",
                "show_in_route": voy_in_route,
            },
            "pol": {
                "cap": b.pol_cap,
                "html": _rt_html(b.pol_lines),
                "text": _join_loc_plain(b.pol_lines),
            },
            "pod": {
                "cap": b.pod_cap,
                "html": _rt_html(b.pod_lines),
                "text": _join_loc_plain(b.pod_lines),
            },
            "place_of_delivery": {
                "cap": b.place_of_delivery_cap,
                "html": _rt_html(b.place_of_delivery_lines),
                "text": _join_loc_plain(b.place_of_delivery_lines),
            },
            "transshipment": {
                "cap": "TRANSSHIPMENT PORT",
                "html": Markup(f"<b>{_esc(b.transshipment_str)}</b>") if use_ded_ts else Markup(""),
                "text": b.transshipment_str if use_ded_ts else "",
                "present": use_ded_ts,
            },
            "origin_upper": {
                "cap": orig_upper_cap,
                "html": Markup(f"<b>{_esc(b.goods_origin_name)}</b>")
                if (b.goods_origin_name and b.origin_placement == "upper_box")
                else Markup(""),
                "present": bool(b.goods_origin_name and b.origin_placement == "upper_box"),
            },
        },
        "cargo": {
            "columns": cargo_columns,
            "n_cols": n_cols,
            "totals_html": Markup(totals_html),
            "mid_disclaimer": mid_disclaimer_text,
            "stamp_html": Markup(cargo_stamp_html),
        },
        "footer": {
            "upper_legal_cap": b.upper_legal_cap,
            "upper_legal_html": Markup(upper_legal_html),
            "lower_clauses_html": Markup(lower_clauses_html),
            "use_full_width_frt": use_full_width_frt,
            "freight_block_html": Markup(freight_block_html),
            "freight_cap": b.freight_cap,
            "freight_summary_html": Markup(freight_summary_html),
            "empty_payable_at_caption": b.empty_payable_at_caption,
            "originals_cap": originals_cap,
            "originals_html": Markup(originals_html),
            "combined_pdi": bool(b.combined_place_date_issue and b.place_of_issue_str and b.issue_date_str),
            "pdi_cap": pdi_cap,
            "pdi_html": Markup(pdi_html),
            "date_cap": date_cap,
            "date_html": Markup(date_html),
            "place_of_issue_str": b.place_of_issue_str,
            "issue_date_str": b.issue_date_str,
            "sob_date_str": b.sob_date_str if sob_in_footer else "",
            "witness_clause": b.witness_clause,
            "sig_cap": b.sig_cap,
            "sig_html": (
                Markup(
                    f'<span class="jt-sig" style="display:block;text-align:{rng.choice(["left", "center", "left", "right"])};">'
                    + "<br/>".join(b.sig_lines_html)
                    + "</span>"
                )
                if b.sig_lines_html
                else Markup('<span class="jt-sig">&nbsp;</span>')
            ),
            "corporate_html": Markup(corporate_html),
        },
        "template_meta": dict(template_meta or {}),
    }

    wm_tiled = build_tiled_diagonal_watermark_html(
        carrier_token=b.disp_carrier or b.carrier_name,
        doc_type=b.doc_type,
        neg=b.negotiability,
        num_orig=b.num_orig,
        scan_profile=b.scan_profile,
        rng=rng,
        bare_waybill=b.bare_waybill,
    )
    wm_diag = (
        wm_tiled
        if wm_tiled
        else build_diagonal_watermark_html(
            doc_type=b.doc_type,
            neg=b.negotiability,
            num_orig=b.num_orig,
            rng=rng,
            bare_waybill=b.bare_waybill,
        )
    )
    scan_strip = build_scanner_artifact_strip_html(scan_profile=b.scan_profile, rng=rng)
    wrapper = {
        "sheet": sheet,
        "wm_diag_html": wm_diag,
        "rotated_margin_html": b.rotated_margin_html,
        "scan_strip_html": scan_strip,
        "total_est": total_est,
        "n_da_lines": n_da_lines,
    }
    return ctx, wrapper


def render_jinja_template_source(
    template: Template,
    b: Page0ContentBundle,
    rng: random.Random,
    *,
    template_meta: Mapping[str, Any] | None = None,
) -> tuple[str, str]:
    """Render an already-compiled Jinja2 template into `(page0_div_html, engine_scoped_css)`.

    Separates any `<style>...</style>` blocks from the template body so CSS lands cleanly
    inside `<head><style>` while inner HTML is wrapped inside the first `.page` / `.jt-sheet`.
    """
    ctx, wrap = build_jinja_page0_context(b, rng, template_meta=template_meta)
    raw_rendered = template.render(**ctx)

    styles: list[str] = []

    def _grab_style(m: re.Match[str]) -> str:
        styles.append(m.group(1).strip())
        return ""

    inner_html = _STYLE_BLOCK_RE.sub(_grab_style, raw_rendered).strip()
    if not inner_html:
        raise ValueError("Jinja2 template rendered empty HTML body")

    sheet = wrap["sheet"]
    tilt_css = f"transform:rotate({sheet.tilt_deg:.2f}deg);" if sheet.tilt_deg != 0.0 else ""
    typo = ctx["typo"]
    base_css = f"""
.jt-sheet {{
  position: absolute;
  left: {sheet.margin_left_mm:.2f}mm; top: {sheet.margin_top_mm:.2f}mm;
  width: {sheet.content_w_mm:.2f}mm; height: {sheet.content_h_mm:.2f}mm;
  display: flex; flex-direction: column;
  overflow: hidden; font-family: {typo['body_font']}; font-size: {typo['base_pt']:.2f}pt;
  line-height: {typo['body_lh']:.2f}; color: #111111; z-index: 1; {tilt_css}
}}
.jt-cap {{ font-size: {typo['cap_pt']:.2f}pt; font-weight: 700; color: {typo['caption_color']}; line-height: 1.08; }}
.jt-cap-inl {{ font-size: {typo['cap_pt']:.2f}pt; font-weight: 700; color: {typo['caption_color']}; }}
.jt-micro {{ font-size: {typo['micro_pt']:.2f}pt; line-height: 1.18; color: #262626; }}
.jt-frt-tbl {{ width: 100%; border-collapse: collapse; font-size: {max(5.5, typo['cap_pt'] - 0.1):.2f}pt; }}
.jt-frt-tbl th {{
  background: {typo['header_bg']}; color: {typo['caption_color']}; text-align: left;
  padding: 1.6px 3px; border: 0.5px solid {typo['border_color']}; font-weight: 700;
}}
.jt-frt-tbl td {{
  padding: 1.5px 3px; border: 0.45px solid {typo['border_color']}; color: #1f2937;
}}
.jt-sheet .cargo-hi {{ font-weight: 700; color: #000000; }}
.jt-sheet .cargo-lo {{ font-size: {max(5.3, typo['cargo_pt'] - 0.5):.2f}pt; color: #222222; }}
"""
    # Proposed spacing. The print pass measures line boxes and can reclaim gaps.
    t_est = int(wrap.get("total_est", 50))
    n_da_l = int(wrap.get("n_da_lines", 0))
    rhythm_css = ""
    if t_est <= 52 and n_da_l <= 7:
        r_roll = rng.random()
        if r_roll < 0.48:
            # Natural proportional mid-page footer (footer lands across y=0.62..0.88 matching REAL-749 y=[0.6..0.8] peak!)
            min_h_pct = rng.randint(74, 86)
            rgap_px = rng.randint(3, 8)
            rhythm_css = (
                f"\n.jt-sheet > div[class$='-wrap'] {{\n"
                f"  height: auto !important;\n"
                f"  min-height: {min_h_pct}% !important;\n"
                f"  max-height: 100% !important;\n"
                f"  justify-content: space-between !important;\n"
                f"  row-gap: {rgap_px}px;\n"
                f"}}\n"
                f".jt-sheet > div[class$='-wrap'] > * {{ flex-grow: 0 !important; }}\n"
            )
        elif r_roll < 0.85:
            # Spaced full-page proportional rhythm (upper/route/cargo breathe naturally into y=0.45..0.72!)
            rgap_px = rng.randint(4, 9)
            rhythm_css = (
                f"\n.jt-sheet > div[class$='-wrap'] {{\n"
                f"  height: 100% !important;\n"
                f"  justify-content: space-between !important;\n"
                f"  row-gap: {rgap_px}px;\n"
                f"}}\n"
                f".jt-sheet > div[class$='-wrap'] > * {{ flex-grow: 0 !important; }}\n"
            )
    combined_css = base_css + "\n" + "\n".join(styles) + rhythm_css
    page_html = (
        f'<div class="page">'
        f"{wrap['wm_diag_html']}{wrap['rotated_margin_html']}"
        f'<div class="jt-sheet" {JINJA_MARKER}>{inner_html}</div>'
        f"{wrap['scan_strip_html']}"
        f"</div>"
    )
    return page_html, combined_css


def render_jinja_pool_page0(
    b: Page0ContentBundle,
    rng: random.Random,
    *,
    explicit_template_id: str = "",
    pool_dir: Path | None = None,
) -> tuple[str, str, str]:
    """Select and render a validated donor-free Jinja2 template.

    Returns `(page0_div_html, engine_scoped_css, template_id)`.
    """
    entry = select_jinja_template(
        form_style=b.page0.condition.form_style,
        rng=rng,
        explicit_template_id=explicit_template_id,
        pool_dir=pool_dir,
        page0=b.page0,
    )
    page_html, css = render_jinja_template_source(
        entry.compiled,
        b,
        rng,
        template_meta=entry.meta,
    )
    return page_html, css, entry.template_id
