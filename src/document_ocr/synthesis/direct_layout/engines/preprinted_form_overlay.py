"""Engine 3: Pre-Printed UNLK Stationery + Independent Monospace ERP Overlay (`preprinted_form_overlay`).

Models real legacy dot-matrix / laser-printed maritime stationery where a pre-printed ruled
form (`5.0-6.0pt` fine sans/serif captions, muted ink borders, pre-printed legal prose &
rotated vertical margin code) receives a separate fixed-pitch monospace data layer
(`Liberation Mono` / `Courier 10 Pitch` `8.2-9.6pt`) shifted by a coherent per-document
printer alignment offset (`dx`, `dy`):
  - Naturally generates REAL-749's `dh_prev` (`5.2pt` pre-printed captions beside `9.2pt`
    typed monospace values), `row_ymid_diff`, `partial_v_rate`, `XXXX` empty-cell masks,
    and right-side pre-printed footer panels (`R9-10 C8-10`).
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


def render_preprinted_overlay_page0(
    b: Page0ContentBundle,
    rng: random.Random,
) -> tuple[str, str]:
    """Render Page 0 as a two-layer pre-printed form + drifted monospace typed ERP overlay."""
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

    # Authentic pre-printed form ink color (muted navy, slate, forest green, dark charcoal, or burgundy)
    form_ink = rng.choice(["#1e3a5f", "#274046", "#374151", "#14532d", "#4c1d24", "#1f2937"])
    mono_font = rng.choice(
        [
            "'Liberation Mono', 'Courier 10 Pitch', monospace",
            "'Courier 10 Pitch', 'Nimbus Mono PS', monospace",
            "'Nimbus Mono PS', 'Liberation Mono', monospace",
        ]
    )

    # Coherent per-document printer alignment drift + wide decoupled top/footer splits (breaks c06 wall!)
    drift_x_mm = round(rng.uniform(0.4, 4.6), 2)
    drift_y_mm = round(rng.uniform(0.0, 2.4), 2)
    drift_x_rt = round(max(0.0, drift_x_mm + rng.uniform(-1.2, 2.4)), 2)
    drift_x_ftr = round(max(0.0, drift_x_mm + rng.uniform(-1.0, 2.8)), 2)
    left_w = round(rng.uniform(44.5, 56.0), 1)
    right_w = round(100.0 - left_w, 1)
    if rng.random() < 0.55:
        ftr_left_w = round(rng.choice([rng.uniform(35.0, 42.5), rng.uniform(56.5, 63.5)]), 1)
    else:
        ftr_left_w = round(rng.uniform(43.5, 55.0), 1)
    ftr_right_w = round(100.0 - ftr_left_w, 1)
    bl_sub_w = rng.choice([40, 48, 54, 62])
    bkg_sub_w = 100 - bl_sub_w
    ftr_r_sub1_w = rng.choice([36, 44, 52, 58])
    ftr_r_sub2_w = 100 - ftr_r_sub1_w
    sig_split_right = rng.random() < 0.64
    center_cg_th = rng.random() < 0.65
    right_align_nums = rng.random() < 0.78

    # Adaptive font & authentic form-box vertical sizing using WRAPPED line counts so monospace NEVER clips!
    n_cargo = estimate_wrapped_cargo_lines(b.cargo_col_specs, is_mono=True) + len(b.bottom_alloc_rows) + (1 if b.bottom_alloc_header else 0)
    n_party = estimate_wrapped_party_lines(b.shipper_plain, b.consignee_plain, b.notify_plain, chars_per_line=34)
    n_da_ftr = (
        estimate_wrapped_party_lines(b.delivery_plain, chars_per_line=30) + 3
        if (b.delivery_html and b.delivery_agent_placement == "footer" and not b.delivery_agent_on_rider)
        else 0
    )
    total_est = n_cargo + n_party + n_da_ftr + 14
    use_full_width_frt_footer = bool(
        (not b.freight_checkbox_mode) and total_est <= 48 and n_da_ftr == 0 and rng.random() < 0.32
    )
    if total_est <= 42 and n_da_ftr == 0:
        typed_pt = round(rng.uniform(8.4, 9.5), 2)
        cg_pt = round(rng.uniform(7.8, 8.8), 2)
        typed_lh = round(rng.uniform(1.22, 1.38), 2)
        n_frt = min(3, len(b.freight_charge_rows))
        party_min_h = round(rng.uniform(10.0, 13.5), 1)
        route_min_h = round(rng.uniform(6.2, 8.2), 1)
        cargo_min_h = 0.0
        sig_min_h = round(rng.uniform(12.0, 16.5), 1)
    elif total_est <= 54:
        typed_pt = round(rng.uniform(7.1, 8.0), 2)
        cg_pt = round(rng.uniform(6.6, 7.4), 2)
        typed_lh = round(rng.uniform(1.15, 1.25), 2)
        n_frt = min(2, len(b.freight_charge_rows))
        party_min_h = 0.0
        route_min_h = 0.0
        cargo_min_h = 0.0
        sig_min_h = 0.0
    else:
        typed_pt = round(rng.uniform(6.0, 6.8), 2)
        cg_pt = round(rng.uniform(5.7, 6.3), 2)
        typed_lh = round(rng.uniform(1.12, 1.17), 2)
        n_frt = min(2, len(b.freight_charge_rows))
        party_min_h = 0.0
        route_min_h = 0.0
        cargo_min_h = 0.0
        sig_min_h = 0.0
    cap_pt = round(rng.uniform(5.2, 5.9), 2)
    hdr_title_pt = round(rng.uniform(18.5, 24.5), 1)
    stretch_cargo_flex = total_est <= 64 and rng.random() < 0.90
    scan_kern_css = f"letter-spacing:{b.tight_scan_kerning_px:.2f}px;" if b.tight_scan_kerning_px != 0.0 else ""

    def _typed_box(lines_html: list[str], extra_cls: str = "") -> str:
        body = "<br/>".join(lines_html) if lines_html else "&nbsp;"
        return f'<div class="po-typed {extra_cls}">{body}</div>'

    def _rt_typed(lines: tuple[str, ...], mask_slot: str) -> str:
        non_e = [x for x in lines if x.strip()]
        if not non_e:
            if mask_slot in b.blank_route_mask_slots or rng.random() < 0.22:
                return _typed_box([rng.choice(["XXXXXXXX", "******", "------"])])
            return '<div class="po-typed">&nbsp;</div>'
        return _typed_box([_esc(x) for x in non_e])

    # Pre-printed right-column header + legal/agent panels
    bl_bits = [f"<b>{_nw(b.bl_num)}</b>"]
    if b.master_bl:
        bl_bits.append(f"MBL: {_nw(b.master_bl)}")
    if b.orig_bl_num:
        bl_bits.append(f"ORIG B/L: {_nw(b.orig_bl_num)}")
    if b.carrier_code_html:
        bl_bits.append(b.carrier_code_html)
    if b.voyage_in_top_right_header and b.voyage_display:
        bl_bits.append(f"VOY: {_nw(b.voyage_display)}")

    bkg_bits = ([f"<b>{_nw(b.booking_num)}</b>"] if b.booking_num else []) + [
        _esc(x) for x in filter_short_export_refs(b.export_ref_lines)[:2]
    ]
    if b.service_mode_str and b.service_mode_placement == "upper":
        bkg_bits.append(_esc(b.service_mode_str))

    right_panels: list[str] = []
    if b.forwarding_html:
        right_panels.append(
            f'<div class="po-sub"><div class="po-cap">{_esc(b.forwarding_cap)}</div>'
            f'{_typed_box(list(b.forwarding_html))}</div>'
        )
    elif b.empty_forwarding_box:
        right_panels.append(
            f'<div class="po-sub"><div class="po-cap">{_esc(b.forwarding_cap)}</div>'
            f'<div class="po-typed">&nbsp;</div></div>'
        )
    da_upper = False
    if b.delivery_html and b.delivery_agent_placement == "upper" and not b.delivery_agent_on_rider:
        da_upper = True
        right_panels.append(
            f'<div class="po-sub"><div class="po-cap">{_esc(b.delivery_cap)}</div>'
            f'{_typed_box(list(b.delivery_html))}</div>'
        )
    elif b.empty_delivery_box and not b.delivery_html:
        right_panels.append(
            f'<div class="po-sub"><div class="po-cap">{_esc(b.delivery_cap)}</div>'
            f'<div class="po-typed">&nbsp;</div></div>'
        )
    if b.goods_origin_name and b.origin_placement == "upper_box":
        orig_p_cap = "ORIGIN CODE / COUNTRY OF ORIGIN" if b.goods_origin_id else "POINT AND COUNTRY OF ORIGIN"
        right_panels.append(
            f'<div class="po-sub"><div class="po-cap">{orig_p_cap}</div>'
            f'{_typed_box([_esc(b.goods_origin_name)])}</div>'
        )
    if b.notify2_html and b.notify2_in_upper:
        n2_p_cap = rng.choice(["2ND NOTIFY PARTY", "ALSO NOTIFY PARTY", "SECOND NOTIFY PARTY"])
        right_panels.append(
            f'<div class="po-sub"><div class="po-cap">{_esc(n2_p_cap)}</div>'
            f'{_typed_box(list(b.notify2_html))}</div>'
        )
    co_placed_upper = False
    if (
        not da_upper
        and not b.delivery_html
        and b.carrier_office_distractor_lines
        and rng.random() < 0.65
    ):
        co_placed_upper = True
        right_panels.append(
            f'<div class="po-sub"><div class="po-cap">{_esc(b.carrier_office_distractor_cap or "CARRIER ORIGIN OFFICE")}</div>'
            f'<div class="po-preprint-legal">{"<br/>".join(_esc(x) for x in b.carrier_office_distractor_lines)}</div></div>'
        )
    # Concise pre-printed right-side carrier receipt / jurisdiction legal block (4-6 lines)
    concise_legals = clip_concise_legal_paragraphs(b.upper_legal_paragraphs, max_chars=330)
    if concise_legals:
        right_panels.append(
            f'<div class="po-sub"><div class="po-cap">{_esc(b.upper_legal_cap)}</div>'
            f'<div class="po-preprint-legal">{"<br/>".join(_esc(p) for p in concise_legals)}</div></div>'
        )

    carrier_hdr_sub = (
        f"{b.disp_carrier} - {b.status_badge}"
        if (b.disp_carrier and b.status_badge)
        else (b.disp_carrier or b.status_badge or "BILL OF LADING FOR COMBINED TRANSPORT OR PORT TO PORT SHIPMENT")
    )

    use_ded_ts = bool(b.transshipment_dedicated_cell and b.transshipment_str)
    omit_voy_in_vsl = bool(b.separate_vessel_voyage or b.voyage_in_top_right_header or b.voyage_in_top_left_header)
    vsl_render = (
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
    top_left_voy_html = (
        f'<div class="po-tl-voy"><span class="po-cap">{_esc(b.voyage_cap)}:</span> '
        f'<span class="po-typed" style="display:inline;margin:0 0 0 3px;"><b>{_nw(b.voyage_display)}</b></span></div>'
        if (b.voyage_in_top_left_header and b.voyage_display)
        else ""
    )

    # Cargo columns: standard multi-col OR full-width banded cargo (~20%)
    n_cols = len(b.cargo_col_specs)
    num_start = 2 if n_cols == 3 else n_cols - 2
    desc_idx = 1 if n_cols == 3 else (3 if n_cols == 6 else 2)
    use_banded_cargo = bool(
        n_cols in (3, 5, 6)
        and total_est <= 64
        and desc_idx < n_cols
        and rng.random() < 0.08
    )
    if use_banded_cargo:
        other_idxs = [i for i in range(n_cols) if i != desc_idx]
        other_raw_w = [b.cargo_hdr_cols[i][1] for i in other_idxs]
        other_sum = max(sum(other_raw_w), 1.0)
        band_ws = [100.0 * w / other_sum for w in other_raw_w]
        n_tbl_cols = len(other_idxs)
        cg_cols_def = "".join(f'<col style="width:{w:.2f}%;"/>' for w in band_ws)
        cg_ths = "".join(
            f'<th class="po-cg-th" style="text-align:{"center" if center_cg_th else ("right" if (right_align_nums and orig_i >= num_start) else "left")};">'
            f"{b.cargo_hdr_cols[orig_i][0]}</th>"
            for orig_i in other_idxs
        )
        top_tds = "".join(
            f'<td class="po-cg-td" style="text-align:{"right" if (right_align_nums and orig_i >= num_start) else "left"};">'
            f'{_typed_box(list(b.cargo_col_specs[orig_i][0]), "po-cg-typed-r" if (right_align_nums and orig_i >= num_start) else "po-cg-typed")}</td>'
            for orig_i in other_idxs
        )
        desc_hdr_lbl = b.cargo_hdr_cols[desc_idx][0]
        cg_body_rows_html = (
            f"<tr>{top_tds}</tr>"
            f'<tr class="po-cg-body-row"><td colspan="{n_tbl_cols}" class="po-cg-td" '
            f'style="border-top:0.7px solid {form_ink};padding-top:3px;">'
            f'<div class="po-cap">{desc_hdr_lbl}</div>'
            f'{_typed_box(list(b.cargo_col_specs[desc_idx][0]), "po-cg-typed")}</td></tr>'
        )
    else:
        n_tbl_cols = n_cols
        cg_cols_def = "".join(f'<col style="width:{w:.2f}%;"/>' for _, w in b.cargo_hdr_cols)
        cg_ths = "".join(
            f'<th class="po-cg-th" style="text-align:{"center" if center_cg_th else ("right" if (right_align_nums and i >= num_start) else "left")};">{lbl}</th>'
            for i, (lbl, _) in enumerate(b.cargo_hdr_cols)
        )
        cg_tds = "".join(
            f'<td class="po-cg-td" style="text-align:{"right" if (right_align_nums and i >= num_start) else "left"};">'
            f'{_typed_box(list(ls), "po-cg-typed-r" if (right_align_nums and i >= num_start) else "po-cg-typed")}</td>'
            for i, (ls, _) in enumerate(b.cargo_col_specs)
        )
        cg_body_rows_html = f'<tr class="po-cg-body-row">{cg_tds}</tr>'

    alloc_row_p = ""
    if b.bottom_alloc_rows:
        ah_p = f'<div class="po-cap" style="margin-bottom:1.5px;">{_esc(b.bottom_alloc_header)}</div>' if b.bottom_alloc_header else ""
        alloc_row_p = (
            f'<tr><td colspan="{n_tbl_cols}" style="padding:3px 5px;border-top:0.6px solid {form_ink};'
            f'font-family:{b.data_font};font-size:0.92em;line-height:1.24;text-align:left;">'
            f'{ah_p}{"<br/>".join(b.bottom_alloc_rows)}</td></tr>'
        )
    tot_row = ""
    if b.show_totals_bar and b.totals_bar_cells:
        tot_row = (
            f'<tr><td colspan="{n_tbl_cols}" class="po-tot">'
            + " &nbsp;&nbsp; ".join(_esc(x) for x in b.totals_bar_cells)
            + "</td></tr>"
        )
    elif b.totals_line_text:
        tot_row = f'<tr><td colspan="{n_tbl_cols}" class="po-tot">{_esc(b.totals_line_text)}</td></tr>'
    tot_row = alloc_row_p + tot_row

    # Authentic pre-printed lower clauses (skip when full_width_frt_footer already fills lower band -> zero overflow!)
    lower_clauses_html = (
        ""
        if (use_full_width_frt_footer or total_est > 50)
        else build_authentic_lower_clauses_html(
            doc_type=b.doc_type,
            total_est=total_est,
            border_color=form_ink,
            caption_color=form_ink,
            font_pt=max(5.1, cap_pt - 0.15),
            rng=rng,
            bare_waybill=b.bare_waybill,
        )
    )

    # Full-width stacked freight table (~32%) OR left-footer varied freight panel
    full_width_frt_html = ""
    if use_full_width_frt_footer:
        full_width_frt_html = build_full_width_freight_table_html(
            freight_arr=b.freight_arr,
            freight_place=b.freight_place,
            freight_charge_rows=b.freight_charge_rows,
            n_frt_rows=n_frt,
            table_cls="po-frt-tbl",
            rng=rng,
        )
        left_frt_html = ""
    else:
        left_frt_html = build_varied_freight_block_html(
            freight_arr=b.freight_arr,
            freight_place=b.freight_place,
            freight_checkbox_mode=b.freight_checkbox_mode,
            freight_charge_rows=b.freight_charge_rows,
            n_frt_rows=n_frt,
            table_cls="po-frt-tbl",
            cap_cls="po-cap",
            micro_cls="po-preprint-legal",
            rng=rng,
        )

    if b.delivery_html and (not da_upper) and b.delivery_agent_placement == "footer" and not b.delivery_agent_on_rider:
        left_frt_html += (
            f'<div class="po-sub" style="margin-top:2px;"><div class="po-cap">{_esc(b.delivery_cap)}</div>'
            f'{_typed_box(list(b.delivery_html))}</div>'
        )
    elif (not b.delivery_html) and (not co_placed_upper) and b.carrier_office_distractor_lines:
        co_p_lines = list(b.carrier_office_distractor_lines)
        if b.footer_carrier_contact:
            co_p_lines.append(b.footer_carrier_contact)
        left_frt_html += (
            f'<div class="po-sub" style="margin-top:2px;"><div class="po-cap">{_esc(b.carrier_office_distractor_cap or "ISSUING BRANCH")}</div>'
            f'<div class="po-preprint-legal">{"<br/>".join(_esc(x) for x in co_p_lines)}</div></div>'
        )
    elif b.footer_corporate_lines or b.footer_carrier_contact:
        corp_bits = list(b.footer_corporate_lines[:2])
        if b.footer_carrier_contact:
            corp_bits.append(b.footer_carrier_contact)
        left_frt_html += (
            f'<div class="po-sub po-preprint-legal" style="margin-top:2px;">'
            f'{"<br/>".join(_esc(x) for x in corp_bits)}</div>'
        )

    if use_full_width_frt_footer and not left_frt_html:
        left_frt_html = f'<div class="po-preprint-legal">{_esc(b.witness_clause)}</div>'
    pay_typed = _typed_box([_esc(x) for x in b.freight_lines[:3]]) if b.freight_lines else '<div class="po-typed">&nbsp;</div>'
    orig_cap = b.originals_cap or ("NUMBER OF ORIGINAL WAYBILLS" if b.doc_type == "SEA_WAYBILL" else "NUMBER OF ORIGINAL BILLS OF LADING")
    orig_typed = _typed_box([_esc(b.originals_str)]) if b.originals_str else '<div class="po-typed">&nbsp;</div>'

    sob_in_po = bool(b.sob_date_str and not b.sob_only_in_cargo)
    if b.combined_place_date_issue and b.place_of_issue_str and b.issue_date_str:
        if sob_in_po and b.reversed_sob_above_issue:
            pdi_cap = rng.choice(["SHIPPED ON BOARD DATE", "LADEN ON BOARD"])
            pdi_typed = _typed_box([_nw(b.sob_date_str)])
            date_cap = "PLACE AND DATE OF ISSUE"
            date_typed = _typed_box([f"{_esc(b.place_of_issue_str)}  {_nw(b.issue_date_str)}"])
        else:
            pdi_cap = "PLACE AND DATE OF ISSUE"
            pdi_typed = _typed_box([f"{_esc(b.place_of_issue_str)}  {_nw(b.issue_date_str)}"])
            date_cap = "SHIPPED ON BOARD"
            date_typed = _typed_box([_nw(b.sob_date_str)]) if sob_in_po else '<div class="po-typed">&nbsp;</div>'
    elif b.place_of_issue_str and b.issue_date_str:
        if sob_in_po and b.reversed_sob_above_issue:
            pdi_cap = rng.choice(["PLACE OF ISSUE", "ISSUED AT"])
            pdi_typed = _typed_box([_esc(b.place_of_issue_str), f"ON BOARD: {_nw(b.sob_date_str)}"])
            date_cap = rng.choice(["DATE OF ISSUE", "DATED"])
            date_typed = _typed_box([_nw(b.issue_date_str)])
        else:
            pdi_cap = rng.choice(["PLACE OF ISSUE", "ISSUED AT"])
            pdi_typed = _typed_box([_esc(b.place_of_issue_str)])
            date_cap = rng.choice(["DATE OF ISSUE", "DATED"])
            d_bits = [_nw(b.issue_date_str)]
            if sob_in_po:
                d_bits.append(f"ON BOARD: {_nw(b.sob_date_str)}")
            date_typed = _typed_box(d_bits)
    else:
        pdi_cap = "PLACE OF ISSUE"
        pdi_typed = _typed_box([_esc(b.place_of_issue_str)]) if b.place_of_issue_str else '<div class="po-typed">&nbsp;</div>'
        if b.issue_date_str:
            date_cap = "DATE OF ISSUE"
            d_bits = [_nw(b.issue_date_str)]
            if sob_in_po:
                d_bits.append(f"ON BOARD: {_nw(b.sob_date_str)}")
        else:
            date_cap = "SHIPPED ON BOARD"
            d_bits = [_nw(b.sob_date_str)] if sob_in_po else []
        date_typed = _typed_box(d_bits)

    # Honor shared Flow `rotated_margin_html` without over-emitting (small 4% stationery print-code tail)
    rot_html = b.rotated_margin_html
    if not rot_html and rng.random() < 0.04:
        fcode = rng.choice(
            [
                "FORM BL-UNLK-2024 - TERMS AND CONDITIONS PRINTED ON REVERSE",
                "BIMCO / UN LAYOUT KEY - ORIGINAL BILL OF LADING FORM"
                if b.doc_type != "SEA_WAYBILL"
                else ("NON-NEGOTIABLE WAYBILL FORM REV.04" if b.bare_waybill else "NON-NEGOTIABLE SEA WAYBILL FORM REV.04"),
                "PRINT CODE: ERP-MAR-8812 / SUBJECT TO CARRIER CONDITIONS",
            ]
        )
        rot_html = (
            f'<div class="rot-margin" style="position:absolute;left:0.8%;top:28%;'
            f'writing-mode:vertical-rl;transform:rotate(180deg);font-size:5.8pt;color:{form_ink};'
            f'letter-spacing:0.3px;white-space:nowrap;opacity:0.82;">{_esc(fcode)}</div>'
        )

    wm_diag = build_diagonal_watermark_html(
        doc_type=b.doc_type, neg=b.negotiability, num_orig=b.num_orig, rng=rng, bare_waybill=b.bare_waybill
    )
    scan_strip = build_scanner_artifact_strip_html(scan_profile=b.scan_profile, rng=rng)
    tilt_css = f"transform:rotate({sheet.tilt_deg:.2f}deg);" if sheet.tilt_deg != 0.0 else ""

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

    css = f"""
.po-sheet {{
  position: absolute;
  left: {sheet.margin_left_mm:.2f}mm; top: {sheet.margin_top_mm:.2f}mm;
  width: {sheet.content_w_mm:.2f}mm; height: {sheet.content_h_mm:.2f}mm;
  display: flex; flex-direction: column;
  overflow: hidden; font-family: Liberation Sans, sans-serif; color: {form_ink};
  z-index: 1; {tilt_css}
}}
.po-tl-voy {{
  flex: 0 0 auto; width: 32%; border: 0.7px solid {form_ink}; border-bottom: none;
  padding: 1.5px 4px; background: #fafafa;
}}
.po-top-tbl, .po-rt-tbl, .po-lower-cl, .po-ftr-tbl {{ flex: 0 0 auto; }}
.po-top-tbl td.po-td {{ height: {party_min_h:.1f}mm; }}
.po-rt-tbl td.po-td {{ height: {route_min_h:.1f}mm; }}
.po-cargo-wrap {{
  flex: {"1 0 auto" if stretch_cargo_flex else "0 0 auto"}; position: relative;
  display: flex; flex-direction: column;
}}
.po-tbl {{ width: 100%; border-collapse: collapse; table-layout: fixed; }}
.po-cg-tbl {{ flex: 0 1 auto; }}
.po-cg-body-row {{ height: auto; }}
.po-sig-td {{ height: {sig_min_h:.1f}mm; }}
.po-td {{ border: 0.7px solid {form_ink}; padding: 1.8px 3.5px; vertical-align: top; overflow: hidden; }}
.po-inner {{ width: 100%; border-collapse: collapse; table-layout: fixed; }}
.po-in {{ border: 0.65px solid {form_ink}; padding: 1.8px 3.5px; vertical-align: top; }}
.po-sub {{ border-bottom: 0.65px solid {form_ink}; padding: 1.8px 3.5px; }}
.po-sub:last-child {{ border-bottom: none; }}
.po-cap {{ font-size: {cap_pt:.2f}pt; font-weight: 700; color: {form_ink}; letter-spacing: 0.2px; line-height: 1.08; }}
.po-preprint-legal {{ font-size: {max(5.2, cap_pt - 0.35):.2f}pt; line-height: 1.18; color: {form_ink}; margin-top: 1px; }}
.po-hdr-title {{ font-size: {hdr_title_pt:.1f}pt; font-weight: 900; color: {form_ink}; letter-spacing: 0.5px; line-height: 1.05; }}
.po-hdr-sub {{ font-size: 6.2pt; font-weight: 600; color: {form_ink}; margin-top: 1px; }}
.po-typed {{
  font-family: {mono_font}; font-size: {typed_pt:.2f}pt; line-height: {typed_lh:.2f}; color: #0a0a0a;
  margin-left: {max(0.0, drift_x_mm):.2f}mm; margin-top: {max(0.2, 0.5 + drift_y_mm * 0.4):.2f}mm;
  overflow-wrap: break-word; word-break: normal; {scan_kern_css}
}}
.po-rt-tbl .po-typed {{ margin-left: {drift_x_rt:.2f}mm; }}
.po-ftr-tbl .po-typed {{ margin-left: {drift_x_ftr:.2f}mm; }}
.po-cg-th {{
  font-size: {cap_pt:.2f}pt; font-weight: 700; color: {form_ink};
  padding: 2px 3px; border: 0.7px solid {form_ink}; background: #fafafa;
}}
.po-cg-td {{
  border-left: 0.65px solid {form_ink}; border-right: 0.65px solid {form_ink};
  border-bottom: 0.7px solid {form_ink}; padding: 2.5px 4px; vertical-align: top; overflow: hidden;
}}
.po-cg-typed {{ font-size: {cg_pt:.2f}pt; line-height: {typed_lh:.2f}; margin-left: {max(0.0, drift_x_mm * 0.6):.2f}mm; {scan_kern_css} }}
.po-cg-typed-r {{ font-size: {cg_pt:.2f}pt; line-height: {typed_lh:.2f}; margin-left: 0; margin-right: 0.6mm; {scan_kern_css} }}
.po-tot {{
  font-family: {mono_font}; font-size: {max(6.2, cg_pt - 0.2):.2f}pt; font-weight: 700; color: #000;
  border: 0.7px solid {form_ink}; padding: 2px 4px;
}}
.po-frt-tbl {{ width: 100%; border-collapse: collapse; font-size: {max(5.6, cap_pt - 0.2):.2f}pt; }}
.po-frt-tbl th {{ border: 0.5px solid {form_ink}; color: {form_ink}; padding: 1.4px 2.5px; text-align: left; }}
.po-frt-tbl td {{ border: 0.45px solid {form_ink}; font-family: {mono_font}; color: #111; padding: 1.4px 2.5px; }}
"""

    # Multi-column route grid (4 columns -> diverse x1 seams matching real UNLK preprinted stationery!)
    w_rt1 = round(rng.uniform(20.0, 26.0), 1)
    w_rt2 = round(max(18.0, min(32.0, left_w - w_rt1)), 1)
    max_rt3 = max(21.0, min(27.0, 100.0 - w_rt1 - w_rt2 - 20.0))
    w_rt3 = round(rng.uniform(20.0, max_rt3), 1)
    w_rt4 = round(100.0 - w_rt1 - w_rt2 - w_rt3, 1)
    ts_row_po = (
        f'<tr><td class="po-td" colspan="4"><div class="po-cap">TRANSSHIPMENT PORT</div>{_typed_box([_esc(b.transshipment_str)])}</td></tr>'
        if (use_ded_ts and any(x.strip() for x in b.pre_carriage_lines))
        else ""
    )
    if b.separate_vessel_voyage and not b.voyage_in_top_right_header and not b.voyage_in_top_left_header and b.voyage_display:
        route_tbl_html = f"""
        <table class="po-tbl po-rt-tbl" style="margin-top:-0.7px;">
          <colgroup><col style="width:{w_rt1:.1f}%;"/><col style="width:{w_rt2:.1f}%;"/><col style="width:{w_rt3:.1f}%;"/><col style="width:{w_rt4:.1f}%;"/></colgroup>
          <tr>
            <td class="po-td"><div class="po-cap">{_esc(pre_c_cap_eff)}</div>{_rt_typed(pre_c_lines_eff, "pre_carriage")}</td>
            <td class="po-td"><div class="po-cap">{_esc(b.place_of_receipt_cap)}</div>{_rt_typed(b.place_of_receipt_lines, "place_of_receipt")}</td>
            <td class="po-td"><div class="po-cap">{_esc(b.vessel_cap)}</div>{_rt_typed(vsl_render, "vessel")}</td>
            <td class="po-td"><div class="po-cap">{_esc(b.voyage_cap)}</div>{_typed_box([_nw(b.voyage_display)])}</td>
          </tr>
          <tr>
            <td class="po-td" colspan="2"><div class="po-cap">{_esc(b.pol_cap)}</div>{_rt_typed(b.pol_lines, "pol")}</td>
            <td class="po-td"><div class="po-cap">{_esc(b.pod_cap)}</div>{_rt_typed(b.pod_lines, "pod")}</td>
            <td class="po-td"><div class="po-cap">{_esc(b.place_of_delivery_cap)}</div>{_rt_typed(b.place_of_delivery_lines, "place_of_delivery")}</td>
          </tr>
          {ts_row_po}
        </table>
        """
    else:
        route_tbl_html = f"""
        <table class="po-tbl po-rt-tbl" style="margin-top:-0.7px;">
          <colgroup><col style="width:{w_rt1:.1f}%;"/><col style="width:{w_rt2:.1f}%;"/><col style="width:{w_rt3:.1f}%;"/><col style="width:{w_rt4:.1f}%;"/></colgroup>
          <tr>
            <td class="po-td"><div class="po-cap">{_esc(pre_c_cap_eff)}</div>{_rt_typed(pre_c_lines_eff, "pre_carriage")}</td>
            <td class="po-td"><div class="po-cap">{_esc(b.place_of_receipt_cap)}</div>{_rt_typed(b.place_of_receipt_lines, "place_of_receipt")}</td>
            <td class="po-td" colspan="2"><div class="po-cap">{_esc(b.pol_cap)}</div>{_rt_typed(b.pol_lines, "pol")}</td>
          </tr>
          <tr>
            <td class="po-td" colspan="2"><div class="po-cap">{_esc(b.vessel_cap)}</div>{_rt_typed(vsl_render, "vessel")}</td>
            <td class="po-td"><div class="po-cap">{_esc(b.pod_cap)}</div>{_rt_typed(b.pod_lines, "pod")}</td>
            <td class="po-td"><div class="po-cap">{_esc(b.place_of_delivery_cap)}</div>{_rt_typed(b.place_of_delivery_lines, "place_of_delivery")}</td>
          </tr>
          {ts_row_po}
        </table>
        """

    if sig_split_right:
        po_sig_tr = f"""
                <tr>
                  <td class="po-in po-sig-td" style="width:{ftr_r_sub1_w}%;">
                    <div class="po-preprint-legal">{_esc(b.witness_clause)}</div>
                  </td>
                  <td class="po-in po-sig-td" style="width:{ftr_r_sub2_w}%;">
                    <div class="po-cap">{_esc(b.sig_cap)}</div>
                    {_typed_box(list(b.sig_lines_html))}
                  </td>
                </tr>"""
    else:
        po_sig_tr = f"""
                <tr>
                  <td class="po-in po-sig-td" colspan="2">
                    <div class="po-preprint-legal">{_esc(b.witness_clause)}</div>
                    <div style="padding-left:20%;">
                      <div class="po-cap" style="margin-top:2px;">{_esc(b.sig_cap)}</div>
                      {_typed_box(list(b.sig_lines_html))}
                    </div>
                  </td>
                </tr>"""

    hdr_center_style = "text-align:center;flex:1;" if rng.random() < 0.55 else "flex:1;"
    page_html = f"""
    <div class="page">
      {wm_diag}{rot_html}
      <div class="po-sheet">
        {top_left_voy_html}
        <table class="po-tbl po-top-tbl">
          <colgroup><col style="width:{left_w:.1f}%;"/><col style="width:{right_w:.1f}%;"/></colgroup>
          <tr>
            <td class="po-td" rowspan="2">
              <div class="po-cap">{_esc(b.shipper_cap)}</div>
              {_typed_box(list(b.shipper_html))}
            </td>
            <td class="po-td" style="padding:3px 5px;">
              <div style="display:flex;justify-content:space-between;align-items:flex-start;">
                <div style="{hdr_center_style}">
                  <div class="po-hdr-title">{_esc(b.title_text)}</div>
                  <div class="po-hdr-sub">{_esc(carrier_hdr_sub)}</div>
                </div>
                <div class="po-cap">{_esc(b.p0_page_tag)}</div>
              </div>
            </td>
          </tr>
          <tr>
            <td class="po-td" style="padding:0;">
              <table class="po-inner"><tr>
                {f'<td class="po-in" style="width:{bkg_sub_w}%;"><div class="po-cap">{_esc(b.bkg_cap)}</div>{_typed_box(bkg_bits)}</td><td class="po-in" style="width:{bl_sub_w}%;"><div class="po-cap">{_esc(b.bl_cap)}</div>{_typed_box(bl_bits)}</td>' if b.booking_before_bl else f'<td class="po-in" style="width:{bl_sub_w}%;"><div class="po-cap">{_esc(b.bl_cap)}</div>{_typed_box(bl_bits)}</td><td class="po-in" style="width:{bkg_sub_w}%;"><div class="po-cap">{_esc(b.bkg_cap)}</div>{_typed_box(bkg_bits)}</td>'}
              </tr></table>
            </td>
          </tr>
          <tr>
            <td class="po-td">
              <div class="po-cap">{_esc(b.consignee_cap)}</div>
              {_typed_box(list(b.consignee_html))}
            </td>
            <td class="po-td" rowspan="2" style="padding:0;">
              {"".join(right_panels) if right_panels else '<div class="po-sub">&nbsp;</div>'}
            </td>
          </tr>
          <tr>
            <td class="po-td">
              <div class="po-cap">{_esc(b.notify_cap)}</div>
              {_typed_box(list(b.notify_html))}
            </td>
          </tr>
        </table>
        {route_tbl_html}
        <div class="po-cargo-wrap">
          <table class="po-tbl po-cg-tbl" style="margin-top:-0.7px;">
            <colgroup>{cg_cols_def}</colgroup>
            <thead><tr>{cg_ths}</tr></thead>
            <tbody>
              {cg_body_rows_html}
              {tot_row}
              <tr><td colspan="{n_tbl_cols}" class="po-td"><div class="po-preprint-legal">{_esc(b.mid_disclaimer)}</div></td></tr>
            </tbody>
          </table>
          {cargo_stamp_html}
        </div>
        {f'<div class="po-lower-cl">{lower_clauses_html}</div>' if lower_clauses_html else ''}
        {f'<div class="po-lower-cl" style="margin-top:-0.7px;">{full_width_frt_html}</div>' if full_width_frt_html else ''}
        <table class="po-tbl po-ftr-tbl" style="margin-top:-0.7px;">
          <colgroup><col style="width:{ftr_left_w:.1f}%;"/><col style="width:{ftr_right_w:.1f}%;"/></colgroup>
          <tr>
            <td class="po-td" style="padding:2px 3px;">{left_frt_html}</td>
            <td class="po-td" style="padding:0;">
              <table class="po-inner">
                <tr>
                  <td class="po-in" style="width:{ftr_r_sub1_w}%;"><div class="po-cap">{_esc(b.freight_cap)}</div>{pay_typed}</td>
                  <td class="po-in" style="width:{ftr_r_sub2_w}%;"><div class="po-cap">{_esc(orig_cap)}</div>{orig_typed}</td>
                </tr>
                <tr>
                  <td class="po-in"><div class="po-cap">{_esc(pdi_cap)}</div>{pdi_typed}</td>
                  <td class="po-in"><div class="po-cap">{_esc(date_cap)}</div>{date_typed}</td>
                </tr>
                {po_sig_tr}
              </table>
            </td>
          </tr>
        </table>
        {f'<div style="font-size:4.9pt;color:{form_ink};{"margin-top:auto;" if (total_est <= 66 and rng.random() < 0.90) else "margin-top:3px;"}">*APPLICABLE ONLY WHEN THIS DOCUMENT IS USED AS A COMBINED TRANSPORT BILL OF LADING - UN LAYOUT KEY</div>' if total_est <= 68 else ''}
      </div>
      {scan_strip}
    </div>
    """
    return page_html, css
