"""Engine 2: Native Flowing HTML `<table>` / CSS Grid ERP Liner Export (`flowing_html_table`).

Replaces fixed absolute-positioned 21-slot boxes with true flowing HTML tables mirroring
modern multinational liner PDF exports (Maersk, Hapag-Lloyd, MSC, CMA CGM, ONE, COSCO,
Evergreen, Yang Ming):
  - Upper party + right-rail carrier/legal receipt `<table>` whose rows expand organically
    with actual party text (zero artificial chasms, zero bottom-line clipping).
  - Compact 2-row x 2/4-col Route `<table>` (including CMA 4-col empty-outer & MSC IMO
    paradigms) so cargo begins naturally at `y ~ 0.31-0.41` (matching REAL-749 `p50=0.391`).
  - Flowing Cargo `<table>` (`3-col`, `5-col`, or `6-col`) honoring Flow `cargo_columns`
    proportions + full-width left-anchored totals/particulars disclaimer (`R7-8 C1-3`).
  - Full 2-column split liner footer (`x=0.03..0.97`): left 4-7 row Freight & Charges table
    (matching REAL-749 `regions_p0 ~ 115-140` & `same_line_rate ~ 0.43-0.50`) + right-side
    `Freight Payable At / Originals / Place & Date of Issue / Signature` spanning `col 8-10`.
"""

from __future__ import annotations

import html as html_lib
import random

from document_ocr.synthesis.direct_layout.engines.bundle import Page0ContentBundle
from document_ocr.synthesis.direct_layout.engines.physical_effects import (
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


def _est_cargo_lines(b: Page0ContentBundle) -> int:
    max_l = 0
    for ls, w_pct in b.cargo_col_specs:
        cpl = max(12, int((w_pct / 100.0) * 86))
        tot = 0
        for item in ls:
            plain = item
            # Strip simple inline tags for height estimate
            while "<" in plain and ">" in plain:
                a = plain.find("<")
                c = plain.find(">", a)
                if c < 0:
                    break
                plain = plain[:a] + plain[c + 1 :]
            tot += max(1, (len(plain) + cpl - 1) // cpl)
        max_l = max(max_l, tot)
    return max_l


def render_flowing_html_table_page0(
    b: Page0ContentBundle,
    rng: random.Random,
) -> tuple[str, str]:
    """Render Page 0 as a genuine native HTML `<table>` ERP liner export.

    Returns `(page0_div_html, engine_scoped_css)`.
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

    # Choose authentic liner table sub-variant (affects rules, header split, route layout, footer split)
    variant = rng.choices(
        ("classic_erp_grid", "modern_hrule_liner", "cma_4col_route", "compact_dense_manifest"),
        weights=(0.34, 0.30, 0.18, 0.18),
        k=1,
    )[0]
    hrule_only = variant == "modern_hrule_liner"
    use_cma_route = variant == "cma_4col_route"

    # Estimate vertical density accurately (wrapped party/cargo lines + footer DA) so Page 0 NEVER clips!
    n_party_lines = estimate_wrapped_party_lines(b.shipper_plain, b.consignee_plain, b.notify_plain, chars_per_line=38)
    n_cargo_lines = estimate_wrapped_cargo_lines(b.cargo_col_specs, is_mono=("Mono" in b.data_font or "Courier" in b.data_font)) + len(b.bottom_alloc_rows) + (1 if b.bottom_alloc_header else 0)
    n_da_ftr = (
        estimate_wrapped_party_lines(b.delivery_plain, chars_per_line=32) + 3
        if (b.delivery_html and b.delivery_agent_placement == "footer" and not b.delivery_agent_on_rider)
        else 0
    )
    n_frt_rows = min(
        5 if variant == "compact_dense_manifest" else rng.randint(3, 5),
        len(b.freight_charge_rows),
    )
    if n_cargo_lines > 20 or n_da_ftr > 0:
        n_frt_rows = min(n_frt_rows, 3)
    if n_cargo_lines > 28 or n_da_ftr >= 7:
        n_frt_rows = min(n_frt_rows, 2)

    total_est = n_party_lines + n_cargo_lines + n_frt_rows + n_da_ftr + 14
    if total_est <= 44 and n_da_ftr == 0:
        base_pt = round(rng.uniform(8.4, 9.6), 2)
        cargo_pt = round(rng.uniform(8.0, 9.0), 2)
        cap_pt = round(rng.uniform(5.3, 6.0), 2)
        body_lh = round(rng.uniform(1.24, 1.40), 2)
        cargo_lh = round(rng.uniform(1.24, 1.40), 2)
        cell_pad_v = round(rng.uniform(2.2, 3.6), 1)
        party_min_h = round(rng.uniform(10.5, 14.5), 1)
        route_min_h = round(rng.uniform(6.8, 9.0), 1)
        cargo_min_h = 0.0
        sig_min_h = round(rng.uniform(13.0, 18.0), 1)
    elif total_est <= 57:
        base_pt = round(rng.uniform(7.2, 8.1), 2)
        cargo_pt = round(rng.uniform(6.8, 7.7), 2)
        cap_pt = round(rng.uniform(5.1, 5.8), 2)
        body_lh = round(rng.uniform(1.18, 1.28), 2)
        cargo_lh = round(rng.uniform(1.18, 1.28), 2)
        cell_pad_v = round(rng.uniform(1.4, 2.1), 1)
        party_min_h = 0.0
        route_min_h = 0.0
        cargo_min_h = 0.0
        sig_min_h = 0.0
    else:
        base_pt = round(rng.uniform(6.0, 6.8), 2)
        cargo_pt = round(rng.uniform(5.7, 6.4), 2)
        cap_pt = round(rng.uniform(4.9, 5.5), 2)
        body_lh = round(rng.uniform(1.13, 1.19), 2)
        cargo_lh = round(rng.uniform(1.13, 1.19), 2)
        cell_pad_v = 1.0
        party_min_h = 0.0
        route_min_h = 0.0
        cargo_min_h = 0.0
        sig_min_h = 0.0

    # Authentic left/right splits + randomized non-50/50 footer & full-width stacked freight option
    left_w = round(rng.uniform(44.5, 56.0), 1)
    right_w = round(100.0 - left_w, 1)
    use_full_width_frt_footer = bool(
        (not b.freight_checkbox_mode) and total_est <= 50 and n_da_ftr == 0 and rng.random() < 0.34
    )
    if rng.random() < 0.65:
        ftr_left_w = round(rng.choice([rng.uniform(35.0, 42.5), rng.uniform(56.5, 64.5)]), 1)
    else:
        ftr_left_w = round(rng.uniform(43.5, 55.5), 1)
    ftr_right_w = round(100.0 - ftr_left_w, 1)
    bl_sub_w = rng.choice([42, 48, 54, 60])
    bkg_sub_w = 100 - bl_sub_w
    use_3col_hdr_meta = bool(right_w >= 46.0 and len(b.bl_num) <= 12 and rng.random() < 0.34)
    ftr_r_sub1_w = rng.choice([36, 44, 52, 58])
    ftr_r_sub2_w = 100 - ftr_r_sub1_w
    ftr_kv_right_mode = rng.random() < 0.48
    sig_split_right = rng.random() < 0.62
    stretch_cargo_flex = total_est <= 60 and rng.random() < 0.90
    center_hdr = rng.random() < 0.42
    center_cg_th = rng.random() < 0.58
    split_bl_kv = rng.random() < 0.48
    title_pt = round(rng.uniform(16.5, 23.5), 1)
    wm_pt = round(rng.uniform(22.0, 29.5), 1)
    bl_cell_w_mm = sheet.content_w_mm * (right_w / 100.0) * (0.42 if use_3col_hdr_meta else (bl_sub_w / 100.0)) - 3.5
    bl_len_cap = bl_cell_w_mm / max(1.0, len(b.bl_num) * 0.66 * 0.3528) if b.bl_num else 14.4
    bl_pt_cap = min(9.4 if use_3col_hdr_meta else 14.4, max(6.8, bl_len_cap))
    bl_pt = round(min(bl_pt_cap, base_pt + rng.uniform(2.0, 3.5)), 2)
    scan_kern_css = f"letter-spacing:{b.tight_scan_kerning_px:.2f}px;" if b.tight_scan_kerning_px != 0.0 else ""

    # Top-right header block: Carrier wordmark/title + B/L No + Booking + SCAC
    bl_align = "right" if rng.random() < 0.55 else "left"
    wm_html = ""
    if not b.hide_carrier_in_hdr and b.show_giant_wordmark and b.disp_carrier:
        wm_words = [w for w in b.disp_carrier.split() if w]
        wm_txt = (
            wm_words[0].upper()[:9]
            if (wm_words and len(wm_words[0]) >= 3 and rng.random() < 0.60)
            else "".join(w[0] for w in wm_words[:3]).upper()[:6]
        ) or "LINE"
        wm_col = "#ffffff" if b.banner_inverted else b.accent_color
        wm_html = (
            f'<div class="ft-wm" style="color:{wm_col};font-family:{b.title_font};">'
            f"{_esc(wm_txt)}</div>"
        )
    sub_carrier = (
        f"{b.disp_carrier} | {b.status_badge}"
        if (b.disp_carrier and b.status_badge)
        else (b.disp_carrier or b.status_badge or "COMBINED TRANSPORT OR PORT TO PORT")
    )
    hdr_cls = "ft-banner-inv" if b.banner_inverted else "ft-banner-plain"
    pg_tag_html = (
        f'<div class="ft-pgtag">{_esc(b.p0_page_tag)}</div>' if b.p0_page_tag else ""
    )

    bl_extra_bits: list[str] = []
    if b.master_bl:
        bl_extra_bits.append(f'<div class="ft-sub">Master B/L: {_nw(b.master_bl)}</div>')
    if b.orig_bl_num:
        bl_extra_bits.append(f'<div class="ft-sub">Orig. B/L: {_nw(b.orig_bl_num)}</div>')
    if b.carrier_code_html:
        bl_extra_bits.append(f'<div class="ft-sub">{b.carrier_code_html}</div>')
    if b.voyage_in_top_right_header and b.voyage_display:
        bl_extra_bits.append(
            f'<div class="ft-sub"><span class="ft-cap-inl">{_esc(b.voyage_cap)}:</span> '
            f"<b>{_nw(b.voyage_display)}</b></div>"
        )

    bkg_cell_lines: list[str] = []
    if b.booking_num:
        bkg_cell_lines.append(f"<b>{_nw(b.booking_num)}</b>")
    short_refs = filter_short_export_refs(b.export_ref_lines)
    if short_refs:
        bkg_cell_lines.extend(_esc(x) for x in short_refs[:2])
    if b.service_mode_str and b.service_mode_placement == "upper":
        bkg_cell_lines.append(_esc(b.service_mode_str))
    if not bkg_cell_lines:
        bkg_cell_lines.append("&nbsp;")

    # Upper-right middle blocks: Forwarding Agent / Delivery Agent / Carrier HQ / Dense Legal Receipt Prose!
    # Placing dense 5-8 line carrier receipt prose across the right half (x=0.50..0.96, w~0.44)
    # directly restores REAL-749's `R3 C8-10` occupancy AND `box_w_p90 ~ 0.42`!
    right_mid_rows: list[str] = []
    if b.forwarding_html:
        right_mid_rows.append(
            f'<div class="ft-subcell"><div class="ft-cap">{_esc(b.forwarding_cap)}</div>'
            f'<div class="ft-val">{"<br/>".join(b.forwarding_html)}</div></div>'
        )
    elif b.empty_forwarding_box:
        right_mid_rows.append(
            f'<div class="ft-subcell"><div class="ft-cap">{_esc(b.forwarding_cap)}</div>'
            f'<div class="ft-val">&nbsp;</div></div>'
        )

    da_placed_upper = False
    if b.delivery_html and b.delivery_agent_placement == "upper" and not b.delivery_agent_on_rider:
        da_placed_upper = True
        right_mid_rows.append(
            f'<div class="ft-subcell"><div class="ft-cap">{_esc(b.delivery_cap)}</div>'
            f'<div class="ft-val">{"<br/>".join(b.delivery_html)}</div></div>'
        )
    elif b.empty_delivery_box and not b.delivery_html:
        right_mid_rows.append(
            f'<div class="ft-subcell"><div class="ft-cap">{_esc(b.delivery_cap)}</div>'
            f'<div class="ft-val">&nbsp;</div></div>'
        )

    if b.goods_origin_name and b.origin_placement == "upper_box":
        orig_u_cap = "ORIGIN CODE / COUNTRY OF ORIGIN" if b.goods_origin_id else "POINT AND COUNTRY OF ORIGIN OF GOODS"
        right_mid_rows.append(
            f'<div class="ft-subcell"><div class="ft-cap">{orig_u_cap}</div>'
            f'<div class="ft-val"><b>{_esc(b.goods_origin_name)}</b></div></div>'
        )
    if b.notify2_html and b.notify2_in_upper:
        n2_u_cap = rng.choice(["2ND NOTIFY PARTY", "ALSO NOTIFY PARTY", "SECOND NOTIFY PARTY"])
        right_mid_rows.append(
            f'<div class="ft-subcell"><div class="ft-cap">{_esc(n2_u_cap)}</div>'
            f'<div class="ft-val">{"<br/>".join(b.notify2_html)}</div></div>'
        )

    # Explicit multi-line non-target Carrier Local Office / Origin Branch / Booking Desk negative contrast block!
    co_placed_upper = False
    if (
        not da_placed_upper
        and not b.delivery_html
        and b.carrier_office_distractor_lines
        and rng.random() < 0.65
    ):
        co_placed_upper = True
        co_h = [
            f"<b>{_esc(ln)}</b>" if idx_c == 0 else _esc(ln)
            for idx_c, ln in enumerate(b.carrier_office_distractor_lines)
        ]
        right_mid_rows.append(
            f'<div class="ft-subcell"><div class="ft-cap">{_esc(b.carrier_office_distractor_cap or "CARRIER ORIGIN OFFICE")}</div>'
            f'<div class="ft-micro">{"<br/>".join(co_h)}</div></div>'
        )

    # Include concise authentic upper-right legal/receipt notice (4-6 lines, matching real Maersk/MSC/CMA forms)
    concise_legals = clip_concise_legal_paragraphs(b.upper_legal_paragraphs, max_chars=340)
    if concise_legals:
        legal_html = "<br/>".join(_esc(p) for p in concise_legals)
        right_mid_rows.append(
            f'<div class="ft-subcell ft-legal-ur"><div class="ft-cap">{_esc(b.upper_legal_cap)}</div>'
            f'<div class="ft-micro">{legal_html}</div></div>'
        )
    if (
        not da_placed_upper
        and not co_placed_upper
        and not b.delivery_html
        and b.carrier_name
        and not b.hide_carrier_in_hdr
        and b.carrier_placement_style not in ("signature_only", "header_only")
        and b.carrier_hq_line
        and rng.random() < 0.12
    ):
        right_mid_rows.append(
            f'<div class="ft-subcell"><div class="ft-cap">CARRIER HEADQUARTERS</div>'
            f'<div class="ft-micro"><b>{_esc(b.carrier_name)}</b><br/>{_esc(b.carrier_hq_line)}</div></div>'
        )

    # Optional CMA-style top-LEFT VOYAGE NUMBER bar directly above Shipper (`x < 0.30, y < 0.06`!)
    top_left_voy_html = (
        f'<div class="ft-tl-voy"><span class="ft-cap-inl">{_esc(b.voyage_cap)}:</span> '
        f'<b>{_nw(b.voyage_display)}</b></div>'
        if (b.voyage_in_top_left_header and b.voyage_display)
        else ""
    )

    # Left party rows (Shipper -> Consignee -> Notify)
    notify_html_str = "<br/>".join(b.notify_html) if b.notify_html else "&nbsp;"
    hdr_title_align = "text-align:center;" if center_hdr else ""
    if split_bl_kv:
        bl_inner_html = (
            f'<div class="ft-kv-row"><span class="ft-cap">{_esc(b.bl_cap)}</span>'
            f'<span class="ft-blno">{_nw(b.bl_num)}</span></div>'
            + "".join(bl_extra_bits)
        )
    else:
        bl_inner_html = (
            f'<div class="ft-cap">{_esc(b.bl_cap)}</div>'
            f'<div class="ft-blno">{_nw(b.bl_num)}</div>'
            + "".join(bl_extra_bits)
        )
    if use_3col_hdr_meta:
        ref_extra_col = [f'<div class="ft-sub">{_esc(x)}</div>' for x in short_refs[:2]]
        if b.service_mode_str and b.service_mode_placement == "upper":
            ref_extra_col.append(f'<div class="ft-sub">{_esc(b.service_mode_str)}</div>')
        if b.p0_page_tag:
            ref_extra_col.append(f'<div class="ft-sub">{_esc(b.p0_page_tag)}</div>')
        bl_td_3c = f"""
              <td class="ft-in-td" style="width:42%;text-align:{bl_align if not split_bl_kv else 'left'};">
                {bl_inner_html}
              </td>"""
        bkg_td_3c = f"""
              <td class="ft-in-td" style="width:32%;">
                <div class="ft-cap">{_esc(b.bkg_cap)}</div>
                <div class="ft-val">{f"<b>{_nw(b.booking_num)}</b>" if b.booking_num else "&nbsp;"}</div>
              </td>"""
        ref_td_3c = f"""
              <td class="ft-in-td" style="width:26%;text-align:right;">
                <div class="ft-cap">EXPORT REF.</div>
                <div class="ft-val">{"".join(ref_extra_col) if ref_extra_col else "&nbsp;"}</div>
              </td>"""
        hdr_meta_tr = (
            f"<tr>{bkg_td_3c}{bl_td_3c}{ref_td_3c}</tr>"
            if b.booking_before_bl
            else f"<tr>{bl_td_3c}{bkg_td_3c}{ref_td_3c}</tr>"
        )
    else:
        bl_td_2c = f"""
              <td class="ft-in-td" style="width:{bl_sub_w}%;text-align:{bl_align if not split_bl_kv else 'left'};">
                {bl_inner_html}
              </td>"""
        bkg_td_2c = f"""
              <td class="ft-in-td" style="width:{bkg_sub_w}%;">
                <div class="ft-cap">{_esc(b.bkg_cap)}</div>
                <div class="ft-val">{"<br/>".join(bkg_cell_lines)}</div>
              </td>"""
        hdr_meta_tr = (
            f"<tr>{bkg_td_2c}{bl_td_2c}</tr>"
            if b.booking_before_bl
            else f"<tr>{bl_td_2c}{bkg_td_2c}</tr>"
        )
    top_table_html = f"""
    {top_left_voy_html}
    <table class="ft-tbl ft-top">
      <colgroup><col style="width:{left_w:.1f}%;"/><col style="width:{right_w:.1f}%;"/></colgroup>
      <tr>
        <td class="ft-cell" rowspan="2">
          <div class="ft-cap">{_esc(b.shipper_cap)}</div>
          <div class="ft-val">{"<br/>".join(b.shipper_html)}</div>
        </td>
        <td class="ft-cell {hdr_cls}" style="padding:3px 6px;">
          <div class="ft-hdr-flex">
            {wm_html}
            <div style="flex:1;min-width:0;{hdr_title_align}">
              <div class="ft-title" style="font-family:{b.title_font};">{_esc(b.title_text)}</div>
              <div class="ft-sub-brand">{_esc(sub_carrier)}</div>
            </div>
            {pg_tag_html}
          </div>
        </td>
      </tr>
      <tr>
        <td class="ft-cell" style="padding:0;">
          <table class="ft-inner-2">
            {hdr_meta_tr}
          </table>
        </td>
      </tr>
      <tr>
        <td class="ft-cell">
          <div class="ft-cap">{_esc(b.consignee_cap)}</div>
          <div class="ft-val">{"<br/>".join(b.consignee_html)}</div>
        </td>
        <td class="ft-cell" rowspan="2" style="padding:0;vertical-align:top;">
          {"".join(right_mid_rows) if right_mid_rows else '<div class="ft-subcell">&nbsp;</div>'}
        </td>
      </tr>
      <tr>
        <td class="ft-cell">
          <div class="ft-cap">{_esc(b.notify_cap)}</div>
          <div class="ft-val">{notify_html_str}</div>
        </td>
      </tr>
    </table>
    """

    # Compact Route & Transport Table (finishes cleanly at y ~ 0.31-0.41!)
    def _rt_val(lines: tuple[str, ...]) -> str:
        non_e = [x for x in lines if x.strip()]
        if not non_e:
            return "&nbsp;"
        return "<br/>".join(
            f"<b>{_esc(x)}</b>" if idx == 0 else _esc(x) for idx, x in enumerate(non_e)
        )

    use_ded_ts = bool(b.transshipment_dedicated_cell and b.transshipment_str)
    omit_voy_in_vsl = bool(b.separate_vessel_voyage or b.voyage_in_top_right_header or b.voyage_in_top_left_header)
    vsl_lines_render = (
        tuple(
            x
            for x in (
                b.vessel_display,
                b.imo_or_ref_line,
                f"TRANSSHIPMENT: {b.transshipment_str}" if (b.transshipment_str and not use_ded_ts) else "",
            )
            if x
        )
        if omit_voy_in_vsl
        else b.vessel_plain
    )
    pre_c_cap_eff = "TRANSSHIPMENT PORT" if (use_ded_ts and not any(x.strip() for x in b.pre_carriage_lines)) else b.pre_carriage_cap
    pre_c_lines_eff = (b.transshipment_str,) if (use_ded_ts and not any(x.strip() for x in b.pre_carriage_lines)) else b.pre_carriage_lines
    ts_row_extra = (
        f'<tr><td class="ft-cell" colspan="4"><div class="ft-cap">TRANSSHIPMENT PORT</div><div class="ft-val"><b>{_esc(b.transshipment_str)}</b></div></td></tr>'
        if (use_ded_ts and any(x.strip() for x in b.pre_carriage_lines))
        else ""
    )

    if use_cma_route:
        # Authentic CMA CGM 4-column route grid:
        #   50%: Exact CMA CGM row-2 4-col (`VESSEL | PORT OF LOADING | PORT OF DISCHARGE | FINAL PLACE OF DELIVERY*`)
        #        teaching the model zero Vessel->POL->POD->PlaceOfDelivery column shift!
        #   50%: Evergreen/liner 4-col (`Pre-Carriage | Receipt | Vessel | Voyage` / `POL | POD | Delivery`)
        use_cma_vsl_pol_pod_del = bool(
            (b.voyage_in_top_left_header or b.voyage_in_top_right_header or not b.separate_vessel_voyage)
            and rng.random() < 0.55
        )
        if use_cma_vsl_pol_pod_del:
            cma_frt_pay = _esc(b.freight_place) if b.freight_place else (f"FREIGHT {_esc(b.freight_arr)}" if b.freight_arr else "&nbsp;")
            cma_orig_hdr = b.originals_cap or ("NUMBER OF ORIGINAL WAYBILLS" if b.doc_type == "SEA_WAYBILL" else "NUMBER OF ORIGINAL BILLS OF LADING")
            cma_orig_val = _esc(b.originals_str) if b.originals_str else ("ZERO (0)" if b.doc_type == "SEA_WAYBILL" else "&nbsp;")
            route_table_html = f"""
            <table class="ft-tbl ft-route">
              <colgroup>
                <col style="width:24%;"/><col style="width:26%;"/><col style="width:25%;"/><col style="width:25%;"/>
              </colgroup>
              <tr>
                <td class="ft-cell"><div class="ft-cap">{_esc(pre_c_cap_eff)}</div><div class="ft-val">{_rt_val(pre_c_lines_eff)}</div></td>
                <td class="ft-cell"><div class="ft-cap">{_esc(b.place_of_receipt_cap)}</div><div class="ft-val">{_rt_val(b.place_of_receipt_lines)}</div></td>
                <td class="ft-cell"><div class="ft-cap">FREIGHT TO BE PAID AT</div><div class="ft-val"><b>{cma_frt_pay}</b></div></td>
                <td class="ft-cell"><div class="ft-cap">{cma_orig_hdr}</div><div class="ft-val"><b>{cma_orig_val}</b></div></td>
              </tr>
              <tr>
                <td class="ft-cell"><div class="ft-cap">VESSEL</div><div class="ft-val">{_rt_val(vsl_lines_render)}</div></td>
                <td class="ft-cell"><div class="ft-cap">{_esc(b.pol_cap)}</div><div class="ft-val">{_rt_val(b.pol_lines)}</div></td>
                <td class="ft-cell"><div class="ft-cap">{_esc(b.pod_cap)}</div><div class="ft-val">{_rt_val(b.pod_lines)}</div></td>
                <td class="ft-cell"><div class="ft-cap">{_esc(b.place_of_delivery_cap)}</div><div class="ft-val">{_rt_val(b.place_of_delivery_lines)}</div></td>
              </tr>
              {ts_row_extra}
            </table>
            """
        else:
            cma_ts_in_col4 = bool(use_ded_ts and (b.voyage_in_top_left_header or b.voyage_in_top_right_header) and any(x.strip() for x in b.pre_carriage_lines))
            cma_voy_cell = (
                f'<td class="ft-cell"><div class="ft-cap">TRANSSHIPMENT PORT</div><div class="ft-val"><b>{_esc(b.transshipment_str)}</b></div></td>'
                if cma_ts_in_col4
                else f'<td class="ft-cell"><div class="ft-cap">{_esc(b.voyage_cap)}</div><div class="ft-val">{f"<b>{_nw(b.voyage_display)}</b>" if (b.voyage_display and not b.voyage_in_top_left_header and not b.voyage_in_top_right_header) else "&nbsp;"}</div></td>'
            )
            cma_ts_extra = "" if cma_ts_in_col4 else ts_row_extra
            route_table_html = f"""
            <table class="ft-tbl ft-route">
              <colgroup>
                <col style="width:22%;"/><col style="width:27%;"/><col style="width:27%;"/><col style="width:24%;"/>
              </colgroup>
              <tr>
                <td class="ft-cell"><div class="ft-cap">{_esc(pre_c_cap_eff)}</div><div class="ft-val">{_rt_val(pre_c_lines_eff)}</div></td>
                <td class="ft-cell"><div class="ft-cap">{_esc(b.place_of_receipt_cap)}</div><div class="ft-val">{_rt_val(b.place_of_receipt_lines)}</div></td>
                <td class="ft-cell"><div class="ft-cap">{_esc(b.vessel_cap)}</div><div class="ft-val">{_rt_val(vsl_lines_render)}</div></td>
                {cma_voy_cell}
              </tr>
              <tr>
                <td class="ft-cell" colspan="2"><div class="ft-cap">{_esc(b.pol_cap)}</div><div class="ft-val">{_rt_val(b.pol_lines)}</div></td>
                <td class="ft-cell"><div class="ft-cap">{_esc(b.pod_cap)}</div><div class="ft-val">{_rt_val(b.pod_lines)}</div></td>
                <td class="ft-cell"><div class="ft-cap">{_esc(b.place_of_delivery_cap)}</div><div class="ft-val">{_rt_val(b.place_of_delivery_lines)}</div></td>
              </tr>
              {cma_ts_extra}
            </table>
            """
    elif b.separate_vessel_voyage and not b.voyage_in_top_right_header and not b.voyage_in_top_left_header and b.voyage_display:
        route_table_html = f"""
        <table class="ft-tbl ft-route">
          <colgroup><col style="width:27%;"/><col style="width:21%;"/><col style="width:27%;"/><col style="width:25%;"/></colgroup>
          <tr>
            <td class="ft-cell" colspan="2"><div class="ft-cap">{_esc(pre_c_cap_eff)}</div><div class="ft-val">{_rt_val(pre_c_lines_eff)}</div></td>
            <td class="ft-cell" colspan="2"><div class="ft-cap">{_esc(b.place_of_receipt_cap)}</div><div class="ft-val">{_rt_val(b.place_of_receipt_lines)}</div></td>
          </tr>
          <tr>
            <td class="ft-cell"><div class="ft-cap">{_esc(b.vessel_cap)}</div><div class="ft-val">{_rt_val(vsl_lines_render)}</div></td>
            <td class="ft-cell"><div class="ft-cap">{_esc(b.voyage_cap)}</div><div class="ft-val"><b>{_nw(b.voyage_display)}</b></div></td>
            <td class="ft-cell" colspan="2"><div class="ft-cap">{_esc(b.pol_cap)}</div><div class="ft-val">{_rt_val(b.pol_lines)}</div></td>
          </tr>
          <tr>
            <td class="ft-cell" colspan="2"><div class="ft-cap">{_esc(b.pod_cap)}</div><div class="ft-val">{_rt_val(b.pod_lines)}</div></td>
            <td class="ft-cell" colspan="2"><div class="ft-cap">{_esc(b.place_of_delivery_cap)}</div><div class="ft-val">{_rt_val(b.place_of_delivery_lines)}</div></td>
          </tr>
          {ts_row_extra}
        </table>
        """
    else:
        route_table_html = f"""
        <table class="ft-tbl ft-route">
          <colgroup><col style="width:{left_w:.1f}%;"/><col style="width:{right_w:.1f}%;"/></colgroup>
          <tr>
            <td class="ft-cell" style="padding:0;">
              <table class="ft-inner-2">
                <tr>
                  <td class="ft-in-td" style="width:45%;"><div class="ft-cap">{_esc(pre_c_cap_eff)}</div><div class="ft-val">{_rt_val(pre_c_lines_eff)}</div></td>
                  <td class="ft-in-td" style="width:55%;"><div class="ft-cap">{_esc(b.place_of_receipt_cap)}</div><div class="ft-val">{_rt_val(b.place_of_receipt_lines)}</div></td>
                </tr>
              </table>
            </td>
            <td class="ft-cell"><div class="ft-cap">{_esc(b.pol_cap)}</div><div class="ft-val">{_rt_val(b.pol_lines)}</div></td>
          </tr>
          <tr>
            <td class="ft-cell"><div class="ft-cap">{_esc(b.vessel_cap)}</div><div class="ft-val">{_rt_val(vsl_lines_render)}</div></td>
            <td class="ft-cell" style="padding:0;">
              <table class="ft-inner-2">
                <tr>
                  <td class="ft-in-td" style="width:52%;"><div class="ft-cap">{_esc(b.pod_cap)}</div><div class="ft-val">{_rt_val(b.pod_lines)}</div></td>
                  <td class="ft-in-td" style="width:48%;"><div class="ft-cap">{_esc(b.place_of_delivery_cap)}</div><div class="ft-val">{_rt_val(b.place_of_delivery_lines)}</div></td>
                </tr>
              </table>
            </td>
          </tr>
          {f'<tr><td class="ft-cell" colspan="2"><div class="ft-cap">TRANSSHIPMENT PORT</div><div class="ft-val"><b>{_esc(b.transshipment_str)}</b></div></td></tr>' if (use_ded_ts and any(x.strip() for x in b.pre_carriage_lines)) else ''}
        </table>
        """

    # Flowing Cargo Table: either standard multi-column OR Maersk/Hapag full-width banded cargo (~22%)
    right_align_nums = rng.random() < 0.72
    n_cols = len(b.cargo_col_specs)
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
            f'<th class="ft-cg-th" style="text-align:{"center" if center_cg_th else ("right" if (right_align_nums and orig_i >= num_start) else "left")};">'
            f"{b.cargo_hdr_cols[orig_i][0]}</th>"
            for orig_i in other_idxs
        )
        top_tds = "".join(
            f'<td class="ft-cg-td" style="text-align:{"right" if (right_align_nums and orig_i >= num_start) else "left"};">'
            + ("<br/>".join(b.cargo_col_specs[orig_i][0]) if b.cargo_col_specs[orig_i][0] else "&nbsp;")
            + "</td>"
            for orig_i in other_idxs
        )
        desc_hdr_lbl = b.cargo_hdr_cols[desc_idx][0]
        desc_body_html = "<br/>".join(b.cargo_col_specs[desc_idx][0]) if b.cargo_col_specs[desc_idx][0] else "&nbsp;"
        cargo_body_rows_html = (
            f"<tr>{top_tds}</tr>"
            f'<tr class="ft-cg-body-row"><td colspan="{n_tbl_cols}" class="ft-cg-td" '
            f'style="border-top:{max(0.55, b.border_width_px):.2f}px solid {b.border_color};padding-top:3px;">'
            f'<div class="ft-cap" style="margin-bottom:2px;">{desc_hdr_lbl}</div>'
            f"{desc_body_html}</td></tr>"
        )
    else:
        n_tbl_cols = n_cols
        cg_cols_def = "".join(f'<col style="width:{w:.2f}%;"/>' for _, w in b.cargo_hdr_cols)
        cg_ths = "".join(
            f'<th class="ft-cg-th" style="text-align:{"center" if center_cg_th else ("right" if (right_align_nums and i >= num_start) else "left")};">{lbl}</th>'
            for i, (lbl, _) in enumerate(b.cargo_hdr_cols)
        )
        cg_tds = "".join(
            f'<td class="ft-cg-td" style="text-align:{"right" if (right_align_nums and i >= num_start) else "left"};">'
            + ("<br/>".join(ls) if ls else "&nbsp;")
            + "</td>"
            for i, (ls, _) in enumerate(b.cargo_col_specs)
        )
        cargo_body_rows_html = f'<tr class="ft-cg-body-row">{cg_tds}</tr>'

    alloc_row_html = ""
    if b.bottom_alloc_rows:
        ah_h = f'<div class="ft-cap" style="margin-bottom:1.5px;">{_esc(b.bottom_alloc_header)}</div>' if b.bottom_alloc_header else ""
        alloc_row_html = (
            f'<tr><td colspan="{n_tbl_cols}" style="padding:3px 5px;border-top:0.6px solid {b.border_color};'
            f'font-family:{b.data_font};font-size:0.92em;line-height:1.24;text-align:left;">'
            f'{ah_h}{"<br/>".join(b.bottom_alloc_rows)}</td></tr>'
        )
    totals_row_html = ""
    if b.show_totals_bar and b.totals_bar_cells:
        totals_row_html = (
            f'<tr><td colspan="{n_tbl_cols}" class="ft-tot-bar">'
            + " &nbsp;&nbsp;|&nbsp;&nbsp; ".join(f"<b>{_esc(x)}</b>" for x in b.totals_bar_cells)
            + "</td></tr>"
        )
    elif b.totals_line_text:
        totals_row_html = (
            f'<tr><td colspan="{n_tbl_cols}" class="ft-tot-bar">{_esc(b.totals_line_text)}</td></tr>'
        )
    totals_row_html = alloc_row_html + totals_row_html

    # Full-width left-anchored disclaimer row (`R7-8 C1-3` + `box_w_p90` boost!)
    disc_row_html = (
        f'<tr><td colspan="{n_tbl_cols}" class="ft-disc">{_esc(b.mid_disclaimer)}</td></tr>'
        if b.mid_disclaimer
        else ""
    )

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
    cargo_table_html = f"""
    <div class="ft-cargo-wrap">
      <table class="ft-tbl ft-cargo">
        <colgroup>{cg_cols_def}</colgroup>
        <thead><tr>{cg_ths}</tr></thead>
        <tbody>
          {cargo_body_rows_html}
          {totals_row_html}
          {disc_row_html}
        </tbody>
      </table>
      {cargo_stamp_html}
    </div>
    """

    # Authentic lower-body clauses (skip when full_width_frt_footer already fills lower band -> zero overflow!)
    lower_clauses_html = (
        ""
        if (use_full_width_frt_footer or total_est > 52)
        else build_authentic_lower_clauses_html(
            doc_type=b.doc_type,
            total_est=total_est,
            border_color=b.border_color,
            caption_color=b.caption_color,
            font_pt=max(5.2, cap_pt - 0.1),
            rng=rng,
            bare_waybill=b.bare_waybill,
        )
    )

    # Full-width stacked freight table (~34%) OR 2-column split liner footer (`x = 0.03..0.97`):
    full_width_frt_html = ""
    if use_full_width_frt_footer:
        full_width_frt_html = build_full_width_freight_table_html(
            freight_arr=b.freight_arr,
            freight_place=b.freight_place,
            freight_charge_rows=b.freight_charge_rows,
            n_frt_rows=min(3, n_frt_rows),
            table_cls="ft-frt-tbl",
            rng=rng,
        )
        frt_tbl_html = ""
    else:
        frt_tbl_html = build_varied_freight_block_html(
            freight_arr=b.freight_arr,
            freight_place=b.freight_place,
            freight_checkbox_mode=b.freight_checkbox_mode,
            freight_charge_rows=b.freight_charge_rows,
            n_frt_rows=n_frt_rows,
            table_cls="ft-frt-tbl",
            cap_cls="ft-cap",
            micro_cls="ft-micro",
            rng=rng,
        )

    # Left footer optional bottom block (Delivery Agent if footer-placed, else Carrier Office negative / Freight Summary)
    left_ftr_extra = ""
    if b.delivery_html and (not da_placed_upper) and b.delivery_agent_placement == "footer" and not b.delivery_agent_on_rider:
        left_ftr_extra = (
            f'<div class="ft-subcell" style="margin-top:2px;"><div class="ft-cap">{_esc(b.delivery_cap)}</div>'
            f'<div class="ft-val">{"<br/>".join(b.delivery_html)}</div></div>'
        )
    elif (not b.delivery_html) and (not co_placed_upper) and b.carrier_office_distractor_lines:
        co_fh = [
            f"<b>{_esc(ln)}</b>" if idx_c == 0 else _esc(ln)
            for idx_c, ln in enumerate(b.carrier_office_distractor_lines)
        ]
        if b.footer_carrier_contact:
            co_fh.append(_esc(b.footer_carrier_contact))
        left_ftr_extra = (
            f'<div class="ft-subcell" style="margin-top:2px;"><div class="ft-cap">{_esc(b.carrier_office_distractor_cap or "ISSUING BRANCH")}</div>'
            f'<div class="ft-micro">{"<br/>".join(co_fh)}</div></div>'
        )
    elif b.footer_corporate_lines or b.footer_carrier_contact:
        corp_bits = list(b.footer_corporate_lines[:2])
        if b.footer_carrier_contact:
            corp_bits.append(b.footer_carrier_contact)
        left_ftr_extra = (
            f'<div class="ft-subcell ft-micro" style="margin-top:2px;">{"<br/>".join(_esc(x) for x in corp_bits)}</div>'
        )

    # Right footer sub-table spanning `x = 0.50..0.97` (`R9-10 C8-10` BULLSEYE!)
    pay_val_html = (
        "<br/>".join(
            f"<b>{_esc(x)}</b>" if (i == 0 and b.use_bare_frt_place) else _esc(x)
            for i, x in enumerate(b.freight_lines[:3])
        )
        if b.freight_lines
        else "&nbsp;"
    )
    orig_cap = b.originals_cap or ("NUMBER OF ORIGINAL WAYBILLS" if b.doc_type == "SEA_WAYBILL" else "NUMBER OF ORIGINAL BILLS OF LADING")
    orig_val = f"<b>{_esc(b.originals_str)}</b>" if b.originals_str else (
        "WAYBILL / NON-NEGOTIABLE" if b.doc_type == "SEA_WAYBILL" else "&nbsp;"
    )

    sob_in_ftr = bool(b.sob_date_str and not b.sob_only_in_cargo)
    if b.combined_place_date_issue and b.place_of_issue_str and b.issue_date_str:
        if sob_in_ftr and b.reversed_sob_above_issue:
            pdi_cap = rng.choice(["SHIPPED ON BOARD DATE", "LADEN ON BOARD", "ON BOARD DATE"])
            pdi_val = f"<b>{_nw(b.sob_date_str)}</b>"
            sob_cell_html = (
                f'<div class="ft-cap">PLACE AND DATE OF ISSUE</div>'
                f'<div class="ft-val"><b>{_esc(b.place_of_issue_str)}, {_nw(b.issue_date_str)}</b></div>'
            )
        else:
            pdi_cap = "PLACE AND DATE OF ISSUE"
            pdi_val = f"<b>{_esc(b.place_of_issue_str)}, {_nw(b.issue_date_str)}</b>"
            sob_cell_html = (
                f'<div class="ft-cap">SHIPPED ON BOARD</div><div class="ft-val"><b>{_nw(b.sob_date_str)}</b></div>'
                if sob_in_ftr
                else '<div class="ft-cap">SHIPPED ON BOARD</div><div class="ft-val">&nbsp;</div>'
            )
    elif b.place_of_issue_str and b.issue_date_str:
        iss_lbl = rng.choice(["DATE OF ISSUE", "DATED", "ISSUED ON"])
        if sob_in_ftr and b.reversed_sob_above_issue:
            pdi_cap = rng.choice(["PLACE OF ISSUE", "ISSUED AT"])
            pdi_val = (
                f"<b>{_esc(b.place_of_issue_str)}</b>"
                f'<div class="ft-cap" style="margin-top:2px;">SHIPPED ON BOARD DATE</div>'
                f'<div class="ft-val"><b>{_nw(b.sob_date_str)}</b></div>'
            )
            sob_cell_html = f'<div class="ft-cap">{iss_lbl}</div><div class="ft-val"><b>{_nw(b.issue_date_str)}</b></div>'
        else:
            pdi_cap = rng.choice(["PLACE OF ISSUE", "ISSUED AT", "PLACE OF B/L ISSUE"])
            pdi_val = f"<b>{_esc(b.place_of_issue_str)}</b>"
            if sob_in_ftr:
                sob_cell_html = (
                    f'<div class="ft-cap">{iss_lbl}</div><div class="ft-val"><b>{_nw(b.issue_date_str)}</b></div>'
                    f'<div class="ft-cap" style="margin-top:2px;">SHIPPED ON BOARD</div><div class="ft-val"><b>{_nw(b.sob_date_str)}</b></div>'
                )
            else:
                sob_cell_html = f'<div class="ft-cap">{iss_lbl}</div><div class="ft-val"><b>{_nw(b.issue_date_str)}</b></div>'
    else:
        pdi_cap = rng.choice(["PLACE OF ISSUE", "ISSUED AT"])
        pdi_val = f"<b>{_esc(b.place_of_issue_str)}</b>" if b.place_of_issue_str else "&nbsp;"
        if b.issue_date_str and sob_in_ftr:
            if b.reversed_sob_above_issue and not b.place_of_issue_str:
                pdi_cap = "SHIPPED ON BOARD DATE"
                pdi_val = f"<b>{_nw(b.sob_date_str)}</b>"
                sob_cell_html = f'<div class="ft-cap">DATE OF ISSUE</div><div class="ft-val"><b>{_nw(b.issue_date_str)}</b></div>'
            else:
                sob_cell_html = (
                    f'<div class="ft-cap">DATE OF ISSUE</div><div class="ft-val"><b>{_nw(b.issue_date_str)}</b></div>'
                    f'<div class="ft-cap" style="margin-top:2px;">SHIPPED ON BOARD</div><div class="ft-val"><b>{_nw(b.sob_date_str)}</b></div>'
                )
        elif b.issue_date_str:
            sob_cell_html = f'<div class="ft-cap">DATE OF ISSUE</div><div class="ft-val"><b>{_nw(b.issue_date_str)}</b></div>'
        elif sob_in_ftr:
            sob_cell_html = f'<div class="ft-cap">SHIPPED ON BOARD</div><div class="ft-val"><b>{_nw(b.sob_date_str)}</b></div>'
        else:
            sob_cell_html = '<div class="ft-cap">LADEN ON BOARD</div><div class="ft-val">&nbsp;</div>'

    # Right footer sub-table: decoupled split + label-left/value-right OR 2-cell right-shifted signature
    # (drives authentic REAL c08-10 occupancy and breaks c06 artificial vertical wall!)
    if ftr_kv_right_mode:
        sig_row_html = f"""
            <tr>
              <td class="ft-in-td ft-sig-td" style="width:42%;vertical-align:top;">
                <div class="ft-micro">{_esc(b.witness_clause)}</div>
              </td>
              <td class="ft-in-td ft-sig-td" style="width:58%;vertical-align:top;">
                <div class="ft-cap">{_esc(b.sig_cap)}</div>
                <div class="ft-val">{"<br/>".join(b.sig_lines_html)}</div>
              </td>
            </tr>"""
        right_ftr_inner = f"""
          <table class="ft-inner-2">
            <tr>
              <td class="ft-in-td" colspan="2">
                <div class="ft-kv-row"><span class="ft-cap">{_esc(b.freight_cap)}</span><span class="ft-val" style="text-align:right;">{pay_val_html}</span></div>
              </td>
            </tr>
            <tr>
              <td class="ft-in-td" colspan="2">
                <div class="ft-kv-row"><span class="ft-cap">{_esc(orig_cap)}</span><span class="ft-val" style="text-align:right;">{orig_val}</span></div>
              </td>
            </tr>
            <tr>
              <td class="ft-in-td" style="width:{ftr_r_sub1_w}%;">
                <div class="ft-cap">{_esc(pdi_cap)}</div>
                <div class="ft-val">{pdi_val}</div>
              </td>
              <td class="ft-in-td" style="width:{ftr_r_sub2_w}%;text-align:right;">
                {sob_cell_html}
              </td>
            </tr>
            {sig_row_html}
          </table>"""
    else:
        if sig_split_right:
            sig_row_html = f"""
            <tr>
              <td class="ft-in-td ft-sig-td" style="width:{ftr_r_sub1_w}%;">
                <div class="ft-micro">{_esc(b.witness_clause)}</div>
              </td>
              <td class="ft-in-td ft-sig-td" style="width:{ftr_r_sub2_w}%;">
                <div class="ft-cap">{_esc(b.sig_cap)}</div>
                <div class="ft-val">{"<br/>".join(b.sig_lines_html)}</div>
              </td>
            </tr>"""
        else:
            sig_row_html = f"""
            <tr>
              <td class="ft-in-td ft-sig-td" colspan="2">
                <div class="ft-micro" style="margin-bottom:2px;">{_esc(b.witness_clause)}</div>
                <div style="padding-left:22%;">
                  <div class="ft-cap">{_esc(b.sig_cap)}</div>
                  <div class="ft-val">{"<br/>".join(b.sig_lines_html)}</div>
                </div>
              </td>
            </tr>"""
        right_ftr_inner = f"""
          <table class="ft-inner-2">
            <tr>
              <td class="ft-in-td" style="width:{ftr_r_sub1_w}%;">
                <div class="ft-cap">{_esc(b.freight_cap)}</div>
                <div class="ft-val">{pay_val_html}</div>
              </td>
              <td class="ft-in-td" style="width:{ftr_r_sub2_w}%;">
                <div class="ft-cap">{_esc(orig_cap)}</div>
                <div class="ft-val">{orig_val}</div>
              </td>
            </tr>
            <tr>
              <td class="ft-in-td">
                <div class="ft-cap">{_esc(pdi_cap)}</div>
                <div class="ft-val">{pdi_val}</div>
              </td>
              <td class="ft-in-td">
                {sob_cell_html}
              </td>
            </tr>
            {sig_row_html}
          </table>"""

    if use_full_width_frt_footer and not left_ftr_extra:
        left_ftr_extra = f'<div class="ft-micro">{_esc(b.witness_clause)}</div>'
    footer_table_html = f"""
    {f'<div class="ft-lower-cl">{full_width_frt_html}</div>' if full_width_frt_html else ''}
    <table class="ft-tbl ft-footer">
      <colgroup><col style="width:{ftr_left_w:.1f}%;"/><col style="width:{ftr_right_w:.1f}%;"/></colgroup>
      <tr>
        <td class="ft-cell" style="vertical-align:top;padding:2px 3px;">
          {frt_tbl_html}
          {left_ftr_extra}
        </td>
        <td class="ft-cell" style="padding:0;vertical-align:top;">
          {right_ftr_inner}
        </td>
      </tr>
    </table>
    """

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
                else "ORIGINAL BILL OF LADING FORM - UN LAYOUT KEY",
            ]
        )
        if total_est <= 68 and rng.random() < 0.93
        else ""
    )
    fver_push = "margin-top:auto;" if (total_est <= 66 and rng.random() < 0.90) else "margin-top:3px;"
    form_ver_html = (
        f'<div class="ft-form-ver" style="{fver_push}">{_esc(form_ver_text)}</div>'
        if form_ver_text
        else ""
    )
    wm_diag = build_diagonal_watermark_html(
        doc_type=b.doc_type, neg=b.negotiability, num_orig=b.num_orig, rng=rng, bare_waybill=b.bare_waybill
    )
    scan_strip = build_scanner_artifact_strip_html(scan_profile=b.scan_profile, rng=rng)
    tilt_css = f"transform:rotate({sheet.tilt_deg:.2f}deg);" if sheet.tilt_deg != 0.0 else ""

    cell_border = (
        f"border-bottom:{b.border_width_px:.2f}px solid {b.border_color};border-left:none;border-right:none;border-top:none;"
        if hrule_only
        else f"border:{b.border_width_px:.2f}px solid {b.border_color};"
    )
    cg_vrule = (
        f"border-right:{b.border_width_px:.2f}px solid {b.border_color};"
        if not hrule_only
        else "border-right:none;"
    )

    css = f"""
.ft-sheet {{
  position: absolute;
  left: {sheet.margin_left_mm:.2f}mm; top: {sheet.margin_top_mm:.2f}mm;
  width: {sheet.content_w_mm:.2f}mm; height: {sheet.content_h_mm:.2f}mm;
  display: flex; flex-direction: column;
  overflow: hidden; font-family: {b.body_font}; font-size: {base_pt:.2f}pt;
  line-height: {body_lh:.2f}; color: #111111; z-index: 1; {tilt_css}
}}
.ft-tl-voy {{
  flex: 0 0 auto; width: 32%; font-family: {b.data_font}; font-size: {max(7.2, base_pt - 0.5):.2f}pt;
  line-height: 1.15; padding: 1.5px 4px; border: {b.border_width_px:.2f}px solid {b.border_color};
  border-bottom: none; background: {b.header_bg};
}}
.ft-top, .ft-route, .ft-lower-cl, .ft-footer, .ft-form-ver {{ flex: 0 0 auto; }}
.ft-top td.ft-cell {{ height: {party_min_h:.1f}mm; }}
.ft-route td.ft-cell {{ height: {route_min_h:.1f}mm; }}
.ft-cargo-wrap {{
  flex: {"1 0 auto" if stretch_cargo_flex else "0 0 auto"}; position: relative;
  display: flex; flex-direction: column;
}}
.ft-tbl {{ width: 100%; border-collapse: collapse; table-layout: fixed; margin-bottom: 1.5px; }}
.ft-cargo {{ flex: 0 1 auto; margin-top: 2px; }}
.ft-cg-body-row {{ height: auto; }}
.ft-sig-td {{ height: {sig_min_h:.1f}mm; }}
.ft-kv-row {{ display: flex; justify-content: space-between; align-items: baseline; gap: 6px; }}
.ft-cell {{ {cell_border} padding: {cell_pad_v:.1f}px 4.5px; vertical-align: top; overflow-wrap: break-word; word-break: normal; }}
.ft-inner-2 {{ width: 100%; border-collapse: collapse; table-layout: fixed; }}
.ft-in-td {{ {cell_border} padding: {cell_pad_v:.1f}px 4px; vertical-align: top; overflow: hidden; overflow-wrap: break-word; }}
.ft-subcell {{ border-bottom: {max(0.45, b.border_width_px):.2f}px solid {b.border_color}; padding: {cell_pad_v:.1f}px 4.5px; }}
.ft-subcell:last-child {{ border-bottom: none; }}
.ft-cap {{ font-size: {cap_pt:.2f}pt; font-weight: 700; color: {b.caption_color}; letter-spacing: 0.15px; line-height: 1.10; margin-bottom: 1.4px; }}
.ft-cap-inl {{ font-size: {cap_pt:.2f}pt; font-weight: 700; color: {b.caption_color}; }}
.ft-val {{ font-family: {b.data_font}; font-size: {base_pt:.2f}pt; line-height: {body_lh:.2f}; color: #111111; {scan_kern_css} }}
.ft-sub {{ font-family: {b.data_font}; font-size: {max(5.8, base_pt - 1.2):.2f}pt; line-height: {max(1.16, body_lh - 0.04):.2f}; margin-top: 1px; }}
.ft-micro {{ font-family: {b.body_font}; font-size: {max(5.3, cap_pt - 0.3):.2f}pt; line-height: 1.20; color: #262626; }}
.ft-banner-inv {{ background: {b.accent_color}; color: #ffffff; }}
.ft-banner-inv .ft-sub-brand, .ft-banner-inv .ft-pgtag {{ color: #e2e8f0; }}
.ft-banner-plain {{ background: {b.header_bg}; color: {b.accent_color}; border-bottom: 1.4px solid {b.accent_color}; }}
.ft-hdr-flex {{ display: flex; align-items: center; gap: 6px; }}
.ft-wm {{ font-size: {wm_pt:.1f}pt; font-weight: 900; letter-spacing: 1px; line-height: 0.95; flex: 0 0 auto; }}
.ft-title {{ font-size: {title_pt:.1f}pt; font-weight: 800; line-height: 1.05; }}
.ft-sub-brand {{ font-size: 6.4pt; font-weight: 600; margin-top: 1px; }}
.ft-pgtag {{ font-size: 6.0pt; font-weight: 700; white-space: nowrap; align-self: flex-start; }}
.ft-blno {{ font-family: {b.data_font}; font-size: {bl_pt:.2f}pt; font-weight: 800; color: #000; }}
.ft-cg-th {{
  background: {b.header_bg}; color: {b.caption_color}; font-size: {cap_pt:.2f}pt;
  font-weight: 700; padding: 2.5px 4px; border-top: 1.0px solid {b.accent_color};
  border-bottom: 1.0px solid {b.accent_color}; {cg_vrule} vertical-align: middle;
}}
.ft-cg-th:last-child, .ft-cg-td:last-child {{ border-right: none; }}
.ft-cg-td {{
  font-family: {b.data_font}; font-size: {cargo_pt:.2f}pt; line-height: {cargo_lh:.2f};
  padding: 3.5px 5.5px; vertical-align: top; {cg_vrule} border-bottom: {b.border_width_px:.2f}px solid {b.border_color};
  overflow: hidden; overflow-wrap: break-word; word-break: normal; {scan_kern_css}
}}
.ft-cg-td .cargo-hi {{ font-weight: 700; color: #000000; }}
.ft-cg-td .cargo-lo {{ font-size: {max(5.5, cargo_pt - 0.5):.2f}pt; color: #222222; }}
.ft-tot-bar {{
  background: {b.header_bg}; font-family: {b.data_font}; font-size: {max(6.2, cargo_pt - 0.3):.2f}pt;
  padding: 2.2px 5px; border-bottom: {b.border_width_px:.2f}px solid {b.border_color};
}}
.ft-disc {{
  font-size: {max(5.2, cap_pt - 0.2):.2f}pt; line-height: 1.20; color: #262626;
  padding: 2.2px 4px; border-bottom: {b.border_width_px:.2f}px solid {b.border_color};
}}
.ft-frt-tbl {{ width: 100%; border-collapse: collapse; font-size: {max(5.8, cap_pt - 0.1):.2f}pt; }}
.ft-frt-tbl th {{
  background: {b.header_bg}; color: {b.caption_color}; text-align: left;
  padding: 1.8px 3px; border: 0.5px solid {b.border_color}; font-weight: 700;
}}
.ft-frt-tbl td {{
  padding: 1.6px 3px; border: 0.45px solid {b.border_color}; color: #1f2937;
}}
.ft-form-ver {{ font-size: 5.2pt; color: #555555; margin-top: 2px; text-align: left; }}
"""

    lower_cl_wrap = f'<div class="ft-lower-cl">{lower_clauses_html}</div>' if lower_clauses_html else ""
    page_html = (
        f'<div class="page">'
        f"{wm_diag}{b.rotated_margin_html}"
        f'<div class="ft-sheet">'
        f"{top_table_html}{route_table_html}{cargo_table_html}"
        f"{lower_cl_wrap}"
        f"{footer_table_html}{form_ver_html}"
        f"</div>"
        f"{scan_strip}"
        f"</div>"
    )
    return page_html, css
