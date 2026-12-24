"""Engine 4: Borderless / Freeform Forwarder, NVOCC & Congenbill Bulk/Charter (`open_boutique_bulk`).

Models independent freight forwarders, house B/Ls, express sea waybills, and Congenbill /
charterparty bulk B/Ls that use clean letterheads, horizontal hairline dividers, inline
`Label: Value` flex rows, wide unruled prose cargo sections, varied `deliveryAgent`
placements (top/mid/bottom), optional authentic international/bilingual captions, and
right-aligned signature/issue blocks (`R0 C10` + `R9-10 C8-10`).
"""

from __future__ import annotations

import html as html_lib
import random

from document_ocr.synthesis.direct_layout.engines.bundle import Page0ContentBundle
from document_ocr.synthesis.direct_layout.engines.physical_effects import (
    INTL_CAPTIONS,
    build_authentic_lower_clauses_html,
    build_cargo_corner_stamp_html,
    build_diagonal_watermark_html,
    build_full_width_freight_table_html,
    build_scanner_artifact_strip_html,
    build_varied_freight_block_html,
    clip_concise_legal_paragraphs,
    estimate_wrapped_cargo_lines,
    estimate_wrapped_party_lines,
    filter_short_export_refs,
    sample_physical_sheet_frame,
)


def _esc(text: str) -> str:
    return html_lib.escape(str(text), quote=True)


def _nw(text: str) -> str:
    return f'<span class="nw">{_esc(text)}</span>'


def render_open_boutique_page0(
    b: Page0ContentBundle,
    rng: random.Random,
) -> tuple[str, str]:
    """Render Page 0 as a borderless / hairline-rule forwarder, NVOCC, or bulk/charter B/L."""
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

    use_intl_caps = b.use_non_ascii_glyphs and rng.random() < 0.34
    is_charter_style = (b.all_ctrs_count == 0 and rng.random() < 0.65) or rng.random() < 0.20

    def _cap(key: str, default: str) -> str:
        if use_intl_caps and key in INTL_CAPTIONS and rng.random() < 0.65:
            return rng.choice(INTL_CAPTIONS[key])
        return default

    # Adaptive scale & authentic REAL-749 vertical band sizing using WRAPPED line counts!
    n_cargo = estimate_wrapped_cargo_lines(b.cargo_col_specs, is_mono=("Mono" in b.data_font or "Courier" in b.data_font)) + len(b.bottom_alloc_rows) + (1 if b.bottom_alloc_header else 0)
    n_party = estimate_wrapped_party_lines(b.shipper_plain, b.consignee_plain, b.notify_plain, chars_per_line=38)
    n_da_ftr = (
        estimate_wrapped_party_lines(b.delivery_plain, chars_per_line=34) + 3
        if (b.delivery_html and b.delivery_agent_placement == "footer" and not b.delivery_agent_on_rider)
        else 0
    )
    total_est = n_cargo + n_party + n_da_ftr + 14
    use_full_width_frt_footer = bool(
        (not b.freight_checkbox_mode) and total_est <= 46 and n_da_ftr == 0 and rng.random() < 0.30
    )
    if total_est <= 44 and n_da_ftr == 0:
        base_pt = round(rng.uniform(8.2, 9.4), 2)
        cg_pt = round(rng.uniform(7.7, 8.8), 2)
        cap_pt = round(rng.uniform(5.4, 6.2), 2)
        body_lh = round(rng.uniform(1.22, 1.40), 2)
        sec_gap = round(rng.uniform(4.2, 6.4), 1)
        party_blk_min_h = round(rng.uniform(10.0, 14.0), 1)
        cargo_min_h = 0.0
    elif total_est <= 56:
        base_pt = round(rng.uniform(7.0, 7.9), 2)
        cg_pt = round(rng.uniform(6.6, 7.5), 2)
        cap_pt = round(rng.uniform(5.2, 5.8), 2)
        body_lh = round(rng.uniform(1.18, 1.30), 2)
        sec_gap = round(rng.uniform(2.8, 4.2), 1)
        party_blk_min_h = 0.0
        cargo_min_h = 0.0
    else:
        base_pt = round(rng.uniform(5.8, 6.6), 2)
        cg_pt = round(rng.uniform(5.5, 6.3), 2)
        cap_pt = round(rng.uniform(4.9, 5.5), 2)
        body_lh = round(rng.uniform(1.14, 1.20), 2)
        sec_gap = 1.8
        party_blk_min_h = 0.0
        cargo_min_h = 0.0
    split_kv = rng.random() < 0.72
    center_cg_th = rng.random() < 0.52
    col_l_pct = round(rng.uniform(41.0, 59.0), 1)
    col_r_pct = round(96.0 - col_l_pct, 1)
    if rng.random() < 0.55:
        ftr_l_pct = round(rng.choice([rng.uniform(34.0, 41.5), rng.uniform(54.5, 62.0)]), 1)
    else:
        ftr_l_pct = round(rng.uniform(42.5, 53.5), 1)
    ftr_r_pct = round(96.0 - ftr_l_pct, 1)
    use_4col_issue_strip = rng.random() < 0.55
    stretch_cargo_flex = total_est <= 64 and rng.random() < 0.90
    brand_pt = round(rng.uniform(20.0, 27.5), 1)
    title_pt = round(rng.uniform(14.5, 22.0), 1)
    scan_kern_css = f"letter-spacing:{b.tight_scan_kerning_px:.2f}px;" if b.tight_scan_kerning_px != 0.0 else ""

    # 1. Letterhead Band: Bold left carrier identity + right-aligned B/L No. / Booking / SCAC / Page (`R0 C10`!)
    carrier_top = (
        f'<div class="ob-brand">{_esc(b.disp_carrier)}</div>'
        if (b.disp_carrier and not b.hide_carrier_in_hdr)
        else ""
    )
    hq_sub = (
        f'<div class="ob-hq">{_esc(b.carrier_hq_line)}</div>'
        if (b.carrier_hq_line and not b.hide_carrier_in_hdr)
        else ""
    )
    badge_html = (
        f'<span class="ob-badge">{_esc(b.status_badge)}</span>' if b.status_badge else ""
    )

    kv_cls = "ob-kv ob-kv-split" if split_kv else "ob-kv"
    tr_meta_lines: list[str] = [
        f'<div class="{kv_cls}"><span class="ob-lbl">{_esc(b.bl_cap)}:</span> <b class="ob-bl">{_nw(b.bl_num)}</b></div>'
    ]
    if b.booking_num:
        tr_meta_lines.append(
            f'<div class="{kv_cls}"><span class="ob-lbl">{_esc(b.bkg_cap)}:</span> <b>{_nw(b.booking_num)}</b></div>'
        )
    if b.master_bl:
        tr_meta_lines.append(
            f'<div class="{kv_cls}"><span class="ob-lbl">Master B/L:</span> <span>{_nw(b.master_bl)}</span></div>'
        )
    if b.orig_bl_num:
        tr_meta_lines.append(
            f'<div class="{kv_cls}"><span class="ob-lbl">Orig. B/L:</span> <span>{_nw(b.orig_bl_num)}</span></div>'
        )
    if b.carrier_code_html:
        tr_meta_lines.append(f'<div class="ob-kv">{b.carrier_code_html}</div>')
    if b.voyage_in_top_right_header and b.voyage_display:
        tr_meta_lines.append(
            f'<div class="{kv_cls}"><span class="ob-lbl">{_esc(b.voyage_cap)}:</span> <b>{_nw(b.voyage_display)}</b></div>'
        )
    if b.p0_page_tag:
        tr_meta_lines.append(f'<div class="ob-kv ob-pg">{_esc(b.p0_page_tag)}</div>')

    top_left_voy_html = (
        f'<div class="ob-tl-voy"><span class="ob-lbl">{_esc(b.voyage_cap)}:</span> <b>{_nw(b.voyage_display)}</b></div>'
        if (b.voyage_in_top_left_header and b.voyage_display)
        else ""
    )
    header_html = f"""
    {top_left_voy_html}
    <div class="ob-hdr">
      <div class="ob-hdr-l">
        {carrier_top}
        <div class="ob-title">{_esc(b.title_text)} {badge_html}</div>
        {hq_sub}
      </div>
      <div class="ob-hdr-r">
        {"".join(tr_meta_lines)}
      </div>
    </div>
    """

    # 2. Borderless 2-Column Parties + Right-Side Export Ref / Delivery Agent / Legal Receipt Notice
    da_upper = False
    right_blocks: list[str] = []
    short_refs = filter_short_export_refs(b.export_ref_lines)
    if short_refs or (b.service_mode_str and b.service_mode_placement == "upper"):
        ref_ls = [_esc(x) for x in short_refs[:2]]
        if b.service_mode_str and b.service_mode_placement == "upper":
            ref_ls.append(_esc(b.service_mode_str))
        right_blocks.append(
            f'<div class="ob-blk"><div class="ob-cap">{_esc(b.export_ref_cap)}</div>'
            f'<div class="ob-val">{"<br/>".join(ref_ls)}</div></div>'
        )
    if b.forwarding_html:
        right_blocks.append(
            f'<div class="ob-blk"><div class="ob-cap">{_esc(b.forwarding_cap)}</div>'
            f'<div class="ob-val">{"<br/>".join(b.forwarding_html)}</div></div>'
        )
    elif b.empty_forwarding_box:
        right_blocks.append(
            f'<div class="ob-blk"><div class="ob-cap">{_esc(b.forwarding_cap)}</div>'
            f'<div class="ob-val">&nbsp;</div></div>'
        )
    if b.delivery_html and b.delivery_agent_placement == "upper" and not b.delivery_agent_on_rider:
        da_upper = True
        right_blocks.append(
            f'<div class="ob-blk"><div class="ob-cap">{_esc(_cap("delivery_agent", b.delivery_cap))}</div>'
            f'<div class="ob-val">{"<br/>".join(b.delivery_html)}</div></div>'
        )
    if b.goods_origin_name and b.origin_placement == "upper_box":
        orig_ob_cap = "ORIGIN CODE / COUNTRY OF ORIGIN" if b.goods_origin_id else "COUNTRY OF ORIGIN"
        right_blocks.append(
            f'<div class="ob-blk"><div class="ob-cap">{orig_ob_cap}</div>'
            f'<div class="ob-val"><b>{_esc(b.goods_origin_name)}</b></div></div>'
        )
    if b.notify2_html and b.notify2_in_upper:
        n2_ob_cap = rng.choice(["2ND NOTIFY PARTY", "ALSO NOTIFY PARTY", "SECOND NOTIFY PARTY"])
        right_blocks.append(
            f'<div class="ob-blk"><div class="ob-cap">{_esc(n2_ob_cap)}</div>'
            f'<div class="ob-val">{"<br/>".join(b.notify2_html)}</div></div>'
        )
    co_placed_upper = False
    if (
        not da_upper
        and not b.delivery_html
        and b.carrier_office_distractor_lines
        and rng.random() < 0.65
    ):
        co_placed_upper = True
        co_oh = [
            f"<b>{_esc(ln)}</b>" if idx_c == 0 else _esc(ln)
            for idx_c, ln in enumerate(b.carrier_office_distractor_lines)
        ]
        right_blocks.append(
            f'<div class="ob-blk"><div class="ob-cap">{_esc(b.carrier_office_distractor_cap or "CARRIER ORIGIN OFFICE")}</div>'
            f'<div class="ob-micro">{"<br/>".join(co_oh)}</div></div>'
        )
    # Concise right-half carrier receipt & non-negotiability notice (4-6 lines)
    concise_legals = clip_concise_legal_paragraphs(b.upper_legal_paragraphs, max_chars=340)
    if concise_legals:
        right_blocks.append(
            f'<div class="ob-blk"><div class="ob-cap">{_esc(b.upper_legal_cap)}</div>'
            f'<div class="ob-micro">{"<br/>".join(_esc(p) for p in concise_legals)}</div></div>'
        )

    parties_html = f"""
    <div class="ob-two-col">
      <div class="ob-col-l">
        <div class="ob-blk">
          <div class="ob-cap">{_esc(_cap("shipper", b.shipper_cap))}</div>
          <div class="ob-val">{"<br/>".join(b.shipper_html)}</div>
        </div>
        <div class="ob-blk">
          <div class="ob-cap">{_esc(_cap("consignee", b.consignee_cap))}</div>
          <div class="ob-val">{"<br/>".join(b.consignee_html)}</div>
        </div>
        <div class="ob-blk">
          <div class="ob-cap">{_esc(_cap("notify", b.notify_cap))}</div>
          <div class="ob-val">{"<br/>".join(b.notify_html) if b.notify_html else "&nbsp;"}</div>
        </div>
      </div>
      <div class="ob-col-r">
        {"".join(right_blocks)}
      </div>
    </div>
    """

    # 3. Inline Borderless Route Strip (2-col or 3-col flex grid with clean hairline bottom rule -> y ~ 0.28-0.38!)
    def _join_loc(lines: tuple[str, ...]) -> str:
        parts = [x.strip() for x in lines if x.strip()]
        return ", ".join(parts) if parts else ""

    # Honor `b.vessel_plain` separator (preserves REAL-149 space-only dominance over hardcoded "/")
    use_ded_ts = bool(b.transshipment_dedicated_cell and b.transshipment_str)
    if b.voyage_in_top_right_header or b.voyage_in_top_left_header:
        vsl_joined = b.vessel_display
    elif b.vessel_plain:
        vsl_joined = b.vessel_plain[0]
    else:
        vsl_joined = " ".join(x for x in (b.vessel_display, b.voyage_display) if x)
    if b.imo_or_ref_line and b.imo_or_ref_line not in vsl_joined:
        vsl_joined = f"{vsl_joined} ({b.imo_or_ref_line})" if vsl_joined else b.imo_or_ref_line
    if b.transshipment_str and (not use_ded_ts) and b.transshipment_str not in vsl_joined:
        vsl_joined = f"{vsl_joined} | T/S: {b.transshipment_str}" if vsl_joined else f"T/S: {b.transshipment_str}"

    route_items: list[tuple[str, str]] = [
        (_cap("vessel", b.vessel_cap), vsl_joined),
        (_cap("pol", b.pol_cap), _join_loc(b.pol_lines)),
        (_cap("pod", b.pod_cap), _join_loc(b.pod_lines)),
    ]
    if use_ded_ts:
        route_items.append(("TRANSSHIPMENT PORT", b.transshipment_str))
    if _join_loc(b.place_of_receipt_lines):
        route_items.append((b.place_of_receipt_cap, _join_loc(b.place_of_receipt_lines)))
    if _join_loc(b.place_of_delivery_lines):
        route_items.append((_cap("delivery", b.place_of_delivery_cap), _join_loc(b.place_of_delivery_lines)))
    if _join_loc(b.pre_carriage_lines):
        route_items.append((b.pre_carriage_cap, _join_loc(b.pre_carriage_lines)))

    # Render as clean inline key-value grid (3 columns on wide forms, 2 columns on charter forms)
    grid_cols = 2 if is_charter_style else 3
    route_cells = "".join(
        f'<div class="ob-rt-cell"><span class="ob-cap">{_esc(lbl)}</span><br/><b>{_esc(val) if val else "&nbsp;"}</b></div>'
        for lbl, val in route_items
    )
    route_html = f'<div class="ob-rt-grid" style="grid-template-columns:repeat({grid_cols},1fr);">{route_cells}</div>'

    # 4. Wide Borderless Cargo Section: multi-col OR full-width banded cargo (~24%)
    n_cols = len(b.cargo_col_specs)
    right_align_nums = rng.random() < 0.74
    num_start = 2 if n_cols == 3 else n_cols - 2
    desc_idx = 1 if n_cols == 3 else (3 if n_cols == 6 else 2)
    use_banded_cargo = bool(
        n_cols in (3, 5, 6)
        and total_est <= 64
        and desc_idx < n_cols
        and rng.random() < 0.09
    )
    if use_banded_cargo:
        other_idxs = [i for i in range(n_cols) if i != desc_idx]
        other_raw_w = [b.cargo_hdr_cols[i][1] for i in other_idxs]
        other_sum = max(sum(other_raw_w), 1.0)
        band_ws = [100.0 * w / other_sum for w in other_raw_w]
        n_tbl_cols = len(other_idxs)
        cg_cols_def = "".join(f'<col style="width:{w:.2f}%;"/>' for w in band_ws)
        cg_ths = "".join(
            f'<th class="ob-cg-th" style="text-align:{"center" if center_cg_th else ("right" if (right_align_nums and orig_i >= num_start) else "left")};">'
            f"{b.cargo_hdr_cols[orig_i][0]}</th>"
            for orig_i in other_idxs
        )
        top_tds = "".join(
            f'<td class="ob-cg-td" style="text-align:{"right" if (right_align_nums and orig_i >= num_start) else "left"};">'
            + ("<br/>".join(b.cargo_col_specs[orig_i][0]) if b.cargo_col_specs[orig_i][0] else "&nbsp;")
            + "</td>"
            for orig_i in other_idxs
        )
        desc_hdr_lbl = b.cargo_hdr_cols[desc_idx][0]
        desc_body_html = "<br/>".join(b.cargo_col_specs[desc_idx][0]) if b.cargo_col_specs[desc_idx][0] else "&nbsp;"
        cg_body_rows_html = (
            f"<tr>{top_tds}</tr>"
            f'<tr class="ob-cg-body-row"><td colspan="{n_tbl_cols}" class="ob-cg-td" '
            f'style="border-top:0.6px solid {b.border_color};padding-top:3px;">'
            f'<div class="ob-cap">{desc_hdr_lbl}</div>{desc_body_html}</td></tr>'
        )
    else:
        cg_cols_def = "".join(f'<col style="width:{w:.2f}%;"/>' for _, w in b.cargo_hdr_cols)
        cg_ths = "".join(
            f'<th class="ob-cg-th" style="text-align:{"center" if center_cg_th else ("right" if (right_align_nums and i >= num_start) else "left")};">{lbl}</th>'
            for i, (lbl, _) in enumerate(b.cargo_hdr_cols)
        )
        cg_tds = "".join(
            f'<td class="ob-cg-td" style="text-align:{"right" if (right_align_nums and i >= num_start) else "left"};">'
            + ("<br/>".join(ls) if ls else "&nbsp;")
            + "</td>"
            for i, (ls, _) in enumerate(b.cargo_col_specs)
        )
        cg_body_rows_html = f'<tr class="ob-cg-body-row">{cg_tds}</tr>'
    alloc_strip = ""
    if b.bottom_alloc_rows:
        ah_o = f'<div class="ob-cap" style="margin-bottom:1.5px;">{_esc(b.bottom_alloc_header)}</div>' if b.bottom_alloc_header else ""
        alloc_strip = (
            f'<div style="padding:3px 4px;border-top:0.6px solid {b.border_color};font-family:{b.data_font};'
            f'font-size:0.92em;line-height:1.24;text-align:left;">{ah_o}{"<br/>".join(b.bottom_alloc_rows)}</div>'
        )
    tot_strip = ""
    if b.show_totals_bar and b.totals_bar_cells:
        tot_strip = (
            '<div class="ob-tot">'
            + " &nbsp;&nbsp;|&nbsp;&nbsp; ".join(f"<b>{_esc(x)}</b>" for x in b.totals_bar_cells)
            + "</div>"
        )
    elif b.totals_line_text:
        tot_strip = f'<div class="ob-tot">{_esc(b.totals_line_text)}</div>'
    tot_strip = alloc_strip + tot_strip

    cargo_stamp_html = build_cargo_corner_stamp_html(
        doc_type=b.doc_type,
        neg=b.negotiability,
        num_orig=b.num_orig,
        frt_arr=b.freight_arr,
        carrier_code=b.carrier_code or None,
        n_cargo_lines=n_cargo,
        rng=rng,
        bare_waybill=b.bare_waybill,
    )
    cargo_html = f"""
    <div class="ob-cargo-wrap">
      <table class="ob-cg-tbl">
        <colgroup>{cg_cols_def}</colgroup>
        <thead><tr>{cg_ths}</tr></thead>
        <tbody>{cg_body_rows_html}</tbody>
      </table>
      {cargo_stamp_html}
    </div>
    {tot_strip}
    <div class="ob-disc">{_esc(b.mid_disclaimer)}</div>
    """

    # Authentic lower-body clauses (skip when full_width_frt_footer already fills lower band -> zero overflow!)
    lower_clauses_html = (
        ""
        if (use_full_width_frt_footer or total_est > 44)
        else build_authentic_lower_clauses_html(
            doc_type=b.doc_type,
            total_est=total_est + 6,
            border_color=b.border_color,
            caption_color=b.caption_color,
            font_pt=max(5.2, cap_pt - 0.2),
            rng=rng,
            bare_waybill=b.bare_waybill,
        )
    )

    # 5. Open Bottom Band (varied freight block + optional 4-col issue/date strip -> boosts x1_column_bins!)
    left_bot: list[str] = []
    if b.delivery_html and (not da_upper) and b.delivery_agent_placement == "footer" and not b.delivery_agent_on_rider:
        left_bot.append(
            f'<div class="ob-blk"><div class="ob-cap">{_esc(_cap("delivery_agent", b.delivery_cap))}</div>'
            f'<div class="ob-val">{"<br/>".join(b.delivery_html)}</div></div>'
        )
    elif (not b.delivery_html) and (not co_placed_upper) and b.carrier_office_distractor_lines:
        co_bh = [
            f"<b>{_esc(ln)}</b>" if idx_c == 0 else _esc(ln)
            for idx_c, ln in enumerate(b.carrier_office_distractor_lines)
        ]
        left_bot.append(
            f'<div class="ob-blk"><div class="ob-cap">{_esc(b.carrier_office_distractor_cap or "ISSUING BRANCH")}</div>'
            f'<div class="ob-micro">{"<br/>".join(co_bh)}</div></div>'
        )
    full_width_frt_html = ""
    if use_full_width_frt_footer:
        full_width_frt_html = build_full_width_freight_table_html(
            freight_arr=b.freight_arr,
            freight_place=b.freight_place,
            freight_charge_rows=b.freight_charge_rows,
            n_frt_rows=min(3, len(b.freight_charge_rows)),
            table_cls="ob-frt-mini",
            rng=rng,
        )
        frt_block = ""
    else:
        frt_block = build_varied_freight_block_html(
            freight_arr=b.freight_arr,
            freight_place=b.freight_place,
            freight_checkbox_mode=b.freight_checkbox_mode,
            freight_charge_rows=b.freight_charge_rows,
            n_frt_rows=min(3 if total_est > 44 else 4, len(b.freight_charge_rows)),
            table_cls="ob-frt-mini",
            cap_cls="ob-cap",
            micro_cls="ob-micro",
            rng=rng,
        )
    frt_hdr_summary = ""
    if b.empty_payable_at_caption or (b.freight_lines and not b.freight_checkbox_mode):
        frt_cap_div = f'<div class="ob-cap">{_esc(b.freight_cap)}</div>'
        frt_val_div = (
            f'<div class="ob-val" style="margin-bottom:2px;">{" &nbsp;|&nbsp; ".join(_esc(x) for x in b.freight_lines[:2])}</div>'
            if b.freight_lines
            else '<div class="ob-val">&nbsp;</div>'
        )
        frt_hdr_summary = frt_cap_div + frt_val_div
    if frt_hdr_summary or frt_block:
        left_bot.append(f'<div class="ob-blk">{frt_hdr_summary}{frt_block}</div>')
    if b.footer_corporate_lines or b.footer_carrier_contact:
        corp = list(b.footer_corporate_lines[:2])
        if b.footer_carrier_contact:
            corp.append(b.footer_carrier_contact)
        left_bot.append(f'<div class="ob-micro">{"<br/>".join(_esc(x) for x in corp)}</div>')

    issue_strip_html = ""
    right_bot: list[str] = []
    right_bot.append(f'<div class="ob-micro" style="margin-bottom:3px;">{_esc(b.witness_clause)}</div>')
    orig_lbl_eff = b.originals_cap or ("Number of Original Waybills" if b.doc_type == "SEA_WAYBILL" else "Number of Original Bills of Lading")
    if use_4col_issue_strip:
        if b.combined_place_date_issue and b.place_of_issue_str and b.issue_date_str:
            strip_cells = [
                (_cap("issue", "Place and Date of Issue"), f"{b.place_of_issue_str}, {b.issue_date_str}"),
                ("Shipped on Board", (b.sob_date_str or "") if not b.sob_only_in_cargo else ""),
                (orig_lbl_eff, b.originals_str or ""),
            ]
        else:
            strip_cells = [
                (_cap("issue", "Place of Issue"), b.place_of_issue_str or ""),
                ("Date of Issue", b.issue_date_str or ""),
                ("Shipped on Board", (b.sob_date_str or "") if not b.sob_only_in_cargo else ""),
                (orig_lbl_eff, b.originals_str or ""),
            ]
        issue_strip_html = (
            '<div class="ob-issue-strip">'
            + "".join(
                f'<div class="ob-is-cell"><div class="ob-cap">{_esc(lbl)}</div>'
                f'<div class="ob-val"><b>{_esc(val) if val else "&nbsp;"}</b></div></div>'
                for lbl, val in strip_cells
            )
            + "</div>"
        )
    else:
        if b.originals_str:
            right_bot.append(f'<div class="{kv_cls}"><span class="ob-lbl">{_esc(orig_lbl_eff)}:</span> <b>{_esc(b.originals_str)}</b></div>')
        if b.combined_place_date_issue and b.place_of_issue_str and b.issue_date_str:
            right_bot.append(
                f'<div class="{kv_cls}"><span class="ob-lbl">{_esc(_cap("issue", "Place and Date of Issue"))}:</span> '
                f"<b>{_esc(b.place_of_issue_str)}, {_nw(b.issue_date_str)}</b></div>"
            )
        else:
            if b.place_of_issue_str:
                right_bot.append(
                    f'<div class="{kv_cls}"><span class="ob-lbl">{_esc(_cap("issue", "Place of Issue"))}:</span> '
                    f"<b>{_esc(b.place_of_issue_str)}</b></div>"
                )
            if b.issue_date_str:
                right_bot.append(
                    f'<div class="{kv_cls}"><span class="ob-lbl">{rng.choice(["Date of Issue", "Dated", "Issued On"])}:</span> '
                    f"<b>{_nw(b.issue_date_str)}</b></div>"
                )
        if b.sob_date_str and not b.sob_only_in_cargo:
            right_bot.append(f'<div class="{kv_cls}"><span class="ob-lbl">Shipped on Board:</span> <b>{_nw(b.sob_date_str)}</b></div>')
    right_bot.append(
        f'<div class="ob-sig"><div class="ob-cap">{_esc(b.sig_cap)}</div>'
        f'<div class="ob-val">{"<br/>".join(b.sig_lines_html)}</div></div>'
    )

    footer_html = f"""
    {f'<div class="ob-lower-cl">{full_width_frt_html}</div>' if full_width_frt_html else ''}
    {issue_strip_html}
    <div class="ob-ftr">
      <div class="ob-ftr-l">{"".join(left_bot)}</div>
      <div class="ob-ftr-r">{"".join(right_bot)}</div>
    </div>
    """

    wm_diag = build_diagonal_watermark_html(
        doc_type=b.doc_type, neg=b.negotiability, num_orig=b.num_orig, rng=rng, bare_waybill=b.bare_waybill
    )
    scan_strip = build_scanner_artifact_strip_html(scan_profile=b.scan_profile, rng=rng)
    tilt_css = f"transform:rotate({sheet.tilt_deg:.2f}deg);" if sheet.tilt_deg != 0.0 else ""
    form_ver_text = b.form_version_footer or (
        rng.choice(
            [
                "*APPLICABLE ONLY WHEN THIS DOCUMENT IS USED AS A COMBINED TRANSPORT BILL OF LADING",
                "CARRIER STANDARD TRADING CONDITIONS INCORPORATED BY REFERENCE",
                (
                    "NON-NEGOTIABLE WAYBILL - EXPRESS RELEASE"
                    if b.bare_waybill
                    else "NON-NEGOTIABLE SEA WAYBILL - EXPRESS RELEASE"
                )
                if b.doc_type == "SEA_WAYBILL"
                else "ISSUED SUBJECT TO REVERSE TERMS AND CONDITIONS",
            ]
        )
        if total_est <= 68 and rng.random() < 0.93
        else ""
    )
    fver_push = "margin-top:auto;" if (total_est <= 66 and rng.random() < 0.90) else "margin-top:3px;"
    form_ver_html = (
        f'<div class="ob-fver" style="{fver_push}">{_esc(form_ver_text)}</div>' if form_ver_text else ""
    )

    css = f"""
.ob-sheet {{
  position: absolute;
  left: {sheet.margin_left_mm:.2f}mm; top: {sheet.margin_top_mm:.2f}mm;
  width: {sheet.content_w_mm:.2f}mm; height: {sheet.content_h_mm:.2f}mm;
  display: flex; flex-direction: column;
  overflow: hidden; font-family: {b.body_font}; font-size: {base_pt:.2f}pt;
  line-height: {body_lh:.2f}; color: #111111; z-index: 1; {tilt_css}
}}
.ob-tl-voy {{ flex: 0 0 auto; font-family: {b.data_font}; font-size: {max(7.2, base_pt - 0.5):.2f}pt; margin-bottom: 2px; }}
.ob-hdr, .ob-two-col, .ob-rt-grid, .ob-tot, .ob-disc, .ob-lower-cl, .ob-issue-strip, .ob-ftr, .ob-fver {{ flex: 0 0 auto; }}
.ob-col-l .ob-blk {{ min-height: {party_blk_min_h:.1f}mm; }}
.ob-cargo-wrap {{
  flex: {"1 0 auto" if stretch_cargo_flex else "0 0 auto"}; position: relative;
  display: flex; flex-direction: column;
}}
.ob-issue-strip {{
  display: grid; grid-template-columns: 27% 21% 24% 28%; gap: 6px;
  border-top: 0.7px solid {b.border_color}; border-bottom: 0.7px solid {b.border_color};
  padding: 3px 2px; margin-top: 3px;
}}
.ob-is-cell {{ overflow-wrap: break-word; }}
.ob-hdr {{
  display: flex; justify-content: space-between; align-items: flex-start; gap: 10px;
  border-bottom: 1.6px solid {b.accent_color}; padding-bottom: 4px; margin-bottom: {sec_gap:.1f}px;
}}
.ob-hdr-l {{ flex: 1 1 56%; }}
.ob-hdr-r {{ flex: 0 0 42%; text-align: right; }}
.ob-brand {{ font-family: {b.title_font}; font-size: {brand_pt:.1f}pt; font-weight: 900; color: {b.accent_color}; line-height: 1.05; }}
.ob-title {{ font-family: {b.title_font}; font-size: {title_pt:.1f}pt; font-weight: 800; color: #111; margin-top: 1px; }}
.ob-badge {{
  display: inline-block; font-size: 6.4pt; font-weight: 700; color: {b.accent_color};
  border: 0.8px solid {b.accent_color}; padding: 0.5px 4px; margin-left: 5px; vertical-align: middle;
}}
.ob-hq {{ font-size: 5.6pt; color: #475569; margin-top: 1.5px; }}
.ob-kv {{ font-family: {b.data_font}; font-size: {base_pt:.2f}pt; line-height: {body_lh:.2f}; }}
.ob-kv-split {{ display: flex; justify-content: space-between; align-items: baseline; gap: 8px; text-align: left; }}
.ob-bl {{ font-size: {min(12.6, base_pt + 2.4):.2f}pt; color: #000; }}
.ob-lbl {{ font-family: {b.body_font}; font-size: {cap_pt:.2f}pt; font-weight: 700; color: {b.caption_color}; }}
.ob-pg {{ font-size: 6.0pt; color: #475569; }}
.ob-two-col {{
  display: flex; gap: 4%; border-bottom: 0.8px solid {b.border_color};
  padding-bottom: {sec_gap:.1f}px; margin-bottom: {sec_gap:.1f}px;
}}
.ob-col-l {{ flex: 1 1 {col_l_pct:.1f}%; }}
.ob-col-r {{ flex: 1 1 {col_r_pct:.1f}%; }}
.ob-blk {{ margin-bottom: {max(3.0, sec_gap - 1.0):.1f}px; }}
.ob-cap {{ font-size: {cap_pt:.2f}pt; font-weight: 700; color: {b.caption_color}; letter-spacing: 0.25px; line-height: 1.10; }}
.ob-val {{ font-family: {b.data_font}; font-size: {base_pt:.2f}pt; line-height: {body_lh:.2f}; overflow-wrap: break-word; word-break: normal; {scan_kern_css} }}
.ob-micro {{ font-size: {max(4.5, cap_pt - 0.45):.2f}pt; line-height: 1.18; color: #334155; }}
.ob-rt-grid {{
  display: grid; gap: 3px 10px; border-bottom: 1.0px solid {b.accent_color};
  padding-bottom: {sec_gap:.1f}px; margin-bottom: {sec_gap:.1f}px;
}}
.ob-rt-cell {{ font-family: {b.data_font}; font-size: {base_pt:.2f}pt; line-height: {body_lh:.2f}; }}
.ob-cg-tbl {{ width: 100%; border-collapse: collapse; table-layout: fixed; flex: 0 1 auto; }}
.ob-cg-body-row {{ height: auto; }}
.ob-cg-th {{
  font-size: {cap_pt:.2f}pt; font-weight: 700; color: {b.caption_color};
  border-bottom: 1.0px solid {b.accent_color}; padding: 2.5px 4px; text-align: left;
}}
.ob-cg-td {{
  font-family: {b.data_font}; font-size: {cg_pt:.2f}pt; line-height: {body_lh:.2f};
  padding: 4px 5px; vertical-align: top; border-bottom: 0.8px solid {b.border_color};
  overflow: hidden; overflow-wrap: break-word; word-break: normal; {scan_kern_css}
}}
.ob-cg-td .cargo-hi {{ font-weight: 700; color: #000; }}
.ob-cg-td .cargo-lo {{ font-size: {max(5.6, cg_pt - 0.5):.2f}pt; color: #222; }}
.ob-tot {{ font-family: {b.data_font}; font-size: {max(6.4, cg_pt - 0.2):.2f}pt; padding: 2.5px 4px; border-bottom: 0.6px solid {b.border_color}; }}
.ob-disc {{ font-size: {max(4.8, cap_pt - 0.45):.2f}pt; line-height: 1.18; color: #334155; padding: 3px 0; border-bottom: 0.8px solid {b.border_color}; }}
.ob-ftr {{ display: flex; gap: 4%; margin-top: {sec_gap:.1f}px; align-items: flex-start; }}
.ob-ftr-l {{ flex: 1 1 {ftr_l_pct:.1f}%; min-width: 0; }}
.ob-ftr-r {{ flex: 1 1 {ftr_r_pct:.1f}%; min-width: 0; }}
.ob-frt-mini {{ width: 100%; border-collapse: collapse; font-size: {max(5.0, cap_pt - 0.3):.2f}pt; margin-top: 2px; }}
.ob-frt-mini th {{ border-bottom: 0.7px solid {b.border_color}; color: {b.caption_color}; text-align: left; padding: 1.5px 3px; }}
.ob-frt-mini td {{ border-bottom: 0.4px solid #e2e8f0; padding: 1.5px 3px; }}
.ob-sig {{ margin-top: 5px; border-top: 0.7px solid {b.border_color}; padding-top: 3px; padding-left: {"10%" if rng.random() < 0.45 else "0"}; box-sizing: border-box; overflow-wrap: break-word; }}
.ob-fver {{ font-size: 5.0pt; color: #64748b; margin-top: 3px; }}
"""

    lower_cl_wrap = f'<div class="ob-lower-cl">{lower_clauses_html}</div>' if lower_clauses_html else ""
    page_html = (
        f'<div class="page">'
        f"{wm_diag}{b.rotated_margin_html}"
        f'<div class="ob-sheet">'
        f"{header_html}{parties_html}{route_html}{cargo_html}"
        f"{lower_cl_wrap}"
        f"{footer_html}{form_ver_html}"
        f"</div>"
        f"{scan_strip}"
        f"</div>"
    )
    return page_html, css
