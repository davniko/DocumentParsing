"""Read-only adapter converting Flow V8.3 + Layer 1C synthetic blueprints into `BlankPageGeometry` & `BlankFormSummary`.

Enables the exact same `ClerkExecutionPlan` + `Pre-Render Auditor` + `Calibrated Vector Executor`
stack to operate seamlessly on BOTH real `extraction-12823` blanks and fresh Flow V8.3 + Layer 1C
synthetic forms without touching any Layer 1C module.
"""

from __future__ import annotations

from collections.abc import Mapping

from document_ocr.synthesis.flow_v8.clerk_v2.real_projector import (
    _INLINE_ELIGIBLE_ROLES,
    _STATIC_ONLY_ROLES,
    BlankColumnGeom,
    BlankPageGeometry,
    BlankRegionGeom,
    StaticTextSpan,
    _infer_col_role_hint,
    _normalize_doc_type,
    _normalize_form_style,
    _zone_tag,
)
from document_ocr.synthesis.flow_v8.clerk_v2.schema import (
    BlankCargoColumn,
    BlankFormRegion,
    BlankFormSummary,
)
from document_ocr.synthesis.flow_v8.packets import MultiPagePacketBlueprint
from document_ocr.synthesis.flow_v8.physical_form import primary_cargo_region
from document_ocr.synthesis.flow_v8.renderer import RenderPageBlueprint, freight_grid_owner
from document_ocr.synthesis.flow_v8.stationery import CarrierStationeryProfile
from document_ocr.synthesis.vector_pdf._font_widths import estimate_text_width_pt
from document_ocr.synthesis.vector_pdf.metrics import fit_text_into_box
from document_ocr.synthesis.vector_pdf.schema import (
    BorderWeight,
    RegionBorders,
    VectorPageSpec,
    VectorTextLine,
)

_EXPLICIT_CARGO_FUNCTION_MAP: Mapping[str, str] = {
    "marks_and_container": "marks",
    "marks_packages_description": "description",
    "packages": "packages",
    "description": "description",
    "gross_weight": "gross_weight",
    "tare_weight": "tare_weight",
    "net_weight": "net_weight",
    "measurement": "measurement",
    "weight_and_measurement": "gross_weight",
    "container_id": "container",
    "seal_number": "seal",
    "equipment_type": "equipment_type",
    "hm_flag": "hm_flag",
}


def _cargo_role_hint_from_plan_col(
    semantic_function: str | None,
    title: str,
    col_idx: int,
    n_cols: int,
) -> str:
    """Preserve explicit `TableColumnPlan.semantic_function` first (never override with surface title)."""
    fn = str(semantic_function or "").strip().lower()
    if fn in _EXPLICIT_CARGO_FUNCTION_MAP:
        return _EXPLICIT_CARGO_FUNCTION_MAP[fn]
    return _infer_col_role_hint(title or fn, col_idx, n_cols)

_DOC_TYPE_TITLES: Mapping[str, str] = {
    "BILL_OF_LADING": "BILL OF LADING",
    "SEA_WAYBILL": "SEA WAYBILL",
    "HOUSE_BILL_OF_LADING": "HOUSE BILL OF LADING",
    "MASTER_BILL_OF_LADING": "OCEAN BILL OF LADING",
    "MULTIMODAL_TRANSPORT_DOCUMENT": "MULTIMODAL TRANSPORT BILL OF LADING",
}


def _borders_for_synth_region(
    raw_borders: tuple[bool, bool, bool, bool],
    form_style: str,
) -> RegionBorders:
    left_b, top_b, right_b, bot_b = raw_borders
    if form_style == "borderless":
        return RegionBorders()
    if form_style == "semi_ruled":
        return RegionBorders(
            top="thin" if top_b else "none",
            bottom="thin" if bot_b else "none",
        )
    w: BorderWeight = "thin"
    return RegionBorders(
        left=w if left_b else "none",
        top=w if top_b else "none",
        right=w if right_b else "none",
        bottom=w if bot_b else "none",
    )


def build_synthetic_blank_from_packet(
    packet: MultiPagePacketBlueprint,
    *,
    doc_type: str = "BILL_OF_LADING",
    stationery: CarrierStationeryProfile | None = None,
    page_width_pt: float = 595.28,
) -> tuple[BlankPageGeometry, BlankFormSummary]:
    """Convert a Flow V8.3 `MultiPagePacketBlueprint` + Layer 1C stationery into Clerk v2 blank contracts."""
    cover = packet.cover
    aspect_ratio = float(cover.aspect_ratio or (595.28 / 841.89))
    page_h_pt = page_width_pt / aspect_ratio
    form_style = _normalize_form_style(cover.form_style or packet.form_style)
    norm_doc_type = _normalize_doc_type(doc_type)
    carrier = packet.carrier

    primary_cargo = primary_cargo_region(cover.regions)
    cargo_rid = primary_cargo.region_id if primary_cargo is not None else None

    blank_regions: list[BlankRegionGeom] = []
    summary_regions: list[BlankFormRegion] = []
    freight_rid: str | None = None
    freight_cols: list[str] = []

    box_counter = 0
    seen_brand_roles: set[str] = set()
    legal_clause_idx = 0
    for reg in cover.regions:
        x0, y0, x1, y1 = [float(v) for v in reg.box]
        if x1 - x0 < 0.015 or y1 - y0 < 0.008:
            continue
        rid = str(reg.region_id)
        role = str(reg.role)
        borders = _borders_for_synth_region(reg.borders, form_style)
        box_w_pt = max(14.0, (x1 - x0) * page_width_pt - 6.0)
        box_h_pt = max(9.0, (y1 - y0) * page_h_pt)

        is_cargo = rid == cargo_rid or role == "cargo_canvas"
        is_freight = role in ("freight_charges", "freight_table", "freight_panel")
        is_fillable = (role not in _STATIC_ONLY_ROLES) and (not is_cargo) and (not is_freight)
        if is_freight and freight_rid is None:
            freight_rid = rid

        static_spans: list[StaticTextSpan] = []
        caption_txt = ""

        # Populate realistic static furniture from Layer 1C stationery + carrier identity!
        if role == "document_title":
            title_txt = _DOC_TYPE_TITLES.get(norm_doc_type, "BILL OF LADING")
            fit_t = fit_text_into_box(
                title_txt,
                box_w_pt,
                max(10.0, box_h_pt * 0.55),
                font_family="Helvetica-Bold",
                font_size_pt=11.5,
                min_font_size_pt=7.0,
            )
            th = (fit_t.used_font_size_pt * 1.12) / page_h_pt
            cy = y0 + 2.5 / page_h_pt
            for tln in fit_t.lines[:2]:
                if cy + th > y1 - 1.5 / page_h_pt:
                    break
                static_spans.append(StaticTextSpan(text=tln, box=(x0 + 0.004, cy, x1 - 0.004, cy + th), region_id=rid, bold=True))
                cy += th + 1.0 / page_h_pt
            if stationery and stationery.title_subtitle and (y1 - cy) * page_h_pt >= 7.0:
                fit_sub = fit_text_into_box(
                    stationery.title_subtitle[:100],
                    box_w_pt,
                    max(6.5, (y1 - cy) * page_h_pt - 1.5),
                    font_family="Helvetica",
                    font_size_pt=6.4,
                    min_font_size_pt=5.0,
                )
                sub_h = (fit_sub.used_font_size_pt * 1.12) / page_h_pt
                for sln in fit_sub.lines[:2]:
                    if cy + sub_h > y1 - 1.0 / page_h_pt:
                        break
                    static_spans.append(StaticTextSpan(text=sln, box=(x0 + 0.004, cy, x1 - 0.004, cy + sub_h), region_id=rid, bold=False))
                    cy += sub_h + 0.6 / page_h_pt
            caption_txt = title_txt
        elif role in ("brand_logo", "carrier_header_info"):
            # Never duplicate carrier banner across side-by-side brand/header slots; fit strictly inside [x0, x1]
            if role in seen_brand_roles:
                h_lines: list[tuple[str, bool, float]] = []
            elif role == "carrier_header_info" and "brand_logo" in seen_brand_roles:
                h_lines = [(ln, False, 6.2) for ln in (carrier.hq_line1, carrier.hq_line2) if ln]
            else:
                h_lines = [(carrier.carrier_name, True, 9.2)]
                if box_h_pt >= 20.0 and carrier.hq_line1:
                    h_lines.append((carrier.hq_line1, False, 6.2))
                if box_h_pt >= 30.0 and carrier.hq_line2:
                    h_lines.append((carrier.hq_line2, False, 6.0))
            seen_brand_roles.add(role)
            cy = y0 + 2.0 / page_h_pt
            for hl, is_b, base_fs in h_lines:
                rem_h = max(6.0, (y1 - cy) * page_h_pt - 1.5)
                if rem_h < 5.5:
                    break
                fit_h = fit_text_into_box(
                    hl,
                    box_w_pt,
                    rem_h,
                    font_family="Helvetica-Bold" if is_b else "Helvetica",
                    font_size_pt=base_fs,
                    min_font_size_pt=5.0,
                )
                lh = (fit_h.used_font_size_pt * 1.12) / page_h_pt
                for wln in fit_h.lines[:2]:
                    if cy + lh > y1 - 1.0 / page_h_pt:
                        break
                    static_spans.append(StaticTextSpan(text=wln, box=(x0 + 0.004, cy, x1 - 0.004, cy + lh), region_id=rid, bold=is_b))
                    cy += lh + 0.8 / page_h_pt
            caption_txt = carrier.carrier_name
        elif role in (
            "legal_prose",
            "legal_col_1",
            "legal_col_2",
            "legal_col_3",
            "legal_clause",
            "legal_clauses",
            "received_clause",
            "carrier_receipt",
            "witness_clause",
            "terms_conditions",
            "terms_clause",
            "boilerplate_clause",
            "legal_notice",
        ):
            # Populate real multi-paragraph Layer 1C legal boilerplate at crisp micro-legal scale (restores h02 & lower-page density!)
            fallback_clauses = (
                "RECEIVED by the Carrier from the Shipper in apparent good order and condition unless otherwise indicated herein, "
                "the Goods, or the container(s) or package(s) said to contain the cargo herein mentioned, to be carried subject to all "
                "the terms and conditions provided for on the face and back of this Bill of Lading by the vessel named herein or any "
                "substitute at the Carrier's option and/or other means of transport, from the place of receipt or the port of loading "
                "to the port of discharge or the place of delivery shown herein and there to be delivered unto order or assigns.",
                "IN WITNESS WHEREOF the number of original Bills of Lading stated on the face hereof have been signed, all of this "
                "tenor and date, one of which being accomplished, the others to stand void. In accepting this Bill of Lading the "
                "Merchant expressly accepts and agrees to all its stipulations, exceptions and conditions whether written, printed, "
                "stamped or otherwise incorporated, as fully as if signed by the Merchant, any local custom or privilege to the contrary "
                "notwithstanding.",
                "CARRIER'S LIABILITY AND LIMITATION: Neither the Carrier nor the Vessel shall be liable for any loss or damage to "
                "the Goods occurring before loading onto or after discharge from the Vessel unless mandatorily applicable law provides "
                "otherwise. Particulars above furnished by Shipper; weight, measure, marks, numbers, quality, contents and value unknown "
                "to Carrier. Freight and all charges shall be deemed fully earned on receipt of the Goods by the Carrier.",
            )
            pool = (
                list(stationery.cover_legal_clauses)
                if (stationery and stationery.cover_legal_clauses)
                else list(fallback_clauses)
            )
            # Combine multiple clauses when box is tall so tall legal columns fill realistically like real B/Ls
            approx_lines = max(1, int((box_h_pt - 3.0) / 6.2))
            approx_chars = max(120, int((box_w_pt / 3.0) * approx_lines))
            chunks: list[str] = []
            tot_c = 0
            for step in range(max(1, min(len(pool), 4))):
                c_txt = str(pool[(legal_clause_idx + step) % len(pool)]).strip()
                if c_txt:
                    chunks.append(c_txt)
                    tot_c += len(c_txt)
                    if tot_c >= approx_chars:
                        break
            legal_clause_idx += 1
            clause_txt = " ".join(chunks) if chunks else fallback_clauses[0]
            if box_h_pt >= 10.0:
                target_fs = 5.4 if box_h_pt >= 36.0 else 5.2
                fit = fit_text_into_box(
                    clause_txt,
                    box_w_pt,
                    max(9.0, box_h_pt - 3.0),
                    font_family="Helvetica",
                    font_size_pt=target_fs,
                    min_font_size_pt=4.7,
                )
                lh = (fit.used_font_size_pt * 1.08) / page_h_pt
                pitch = (fit.used_font_size_pt * 1.14) / page_h_pt
                cy = y0 + 1.8 / page_h_pt
                for ln in fit.lines:
                    if cy + lh > y1 - 1.2 / page_h_pt:
                        break
                    static_spans.append(StaticTextSpan(text=ln, box=(x0 + 0.004, cy, x1 - 0.004, cy + lh), region_id=rid))
                    cy += pitch
            caption_txt = clause_txt[:90]
        elif role == "container_schedule_band":
            # Pure structural band — never print literal role name as a fake caption
            caption_txt = ""
        elif role in ("other_static_box", "footer_static", "page_footer", "form_code"):
            notice = (
                stationery.micro_legal_notices[0]
                if (stationery and stationery.micro_legal_notices)
                else carrier.form_rev_code
            )
            if notice and box_h_pt >= 8.0:
                fit_n = fit_text_into_box(
                    notice[:110],
                    box_w_pt,
                    max(7.0, box_h_pt - 2.0),
                    font_family="Helvetica",
                    font_size_pt=5.4,
                    min_font_size_pt=4.7,
                )
                nh = (fit_n.used_font_size_pt * 1.10) / page_h_pt
                cy = y0 + 1.6 / page_h_pt
                for nln in fit_n.lines[:2]:
                    if cy + nh > y1 - 1.0 / page_h_pt:
                        break
                    static_spans.append(StaticTextSpan(text=nln, box=(x0 + 0.004, cy, x1 - 0.004, cy + nh), region_id=rid))
                    cy += nh + 0.5 / page_h_pt
                caption_txt = notice[:85]
        elif role == "cargo_header" and cover.cargo_plan is not None:
            for col in cover.cargo_plan.columns:
                c_title = ""
                if stationery and stationery.cargo_column_titles:
                    c_title = str(stationery.cargo_column_titles.get(col.semantic_function) or col.title or "")
                else:
                    c_title = str(col.title or "")
                if c_title:
                    cx0 = max(x0, col.x_left) + 0.003
                    cx1 = min(x1, col.x_right) - 0.003
                    cw_pt = max(16.0, (cx1 - cx0) * page_width_pt)
                    fit_c = fit_text_into_box(
                        c_title[:56],
                        cw_pt,
                        max(8.0, box_h_pt - 2.0),
                        font_family="Helvetica-Bold",
                        font_size_pt=6.0,
                        min_font_size_pt=4.8,
                    )
                    ch = (fit_c.used_font_size_pt * 1.10) / page_h_pt
                    cy = y0 + 1.8 / page_h_pt
                    for cln in fit_c.lines[:2]:
                        if cy + ch > y1 - 1.0 / page_h_pt:
                            break
                        static_spans.append(
                            StaticTextSpan(text=cln, box=(cx0, cy, cx1, cy + ch), region_id=rid, bold=True)
                        )
                        cy += ch + 0.5 / page_h_pt
            caption_txt = "CARGO HEADER"
        elif is_fillable or is_freight:
            cap_key = "bl_number_swb" if (role == "bl_number" and norm_doc_type == "SEA_WAYBILL") else role
            compact_box = box_w_pt < 130.0 or box_h_pt < 26.0
            cap = (
                stationery.caption_for_role(cap_key, role.replace("_", " ").upper(), region_id=rid, compact=compact_box)
                if stationery is not None
                else role.replace("_", " ").upper()
            ) or role.replace("_", " ").upper()
            if stationery and stationery.use_numbered_boxes and is_fillable:
                box_counter += 1
                cap = f"{box_counter}. {cap}"
            cap_fs = 6.2
            cap_h_norm = (cap_fs * 1.15) / page_h_pt
            cap_w_norm = min(x1 - x0 - 0.008, (len(cap) * 3.8 + 4.0) / page_width_pt)
            static_spans.append(
                StaticTextSpan(
                    text=cap[:90],
                    box=(x0 + 0.004, y0 + 2.0 / page_h_pt, x0 + 0.004 + max(0.02, cap_w_norm), min(y1 - 2.0 / page_h_pt, y0 + 2.0 / page_h_pt + cap_h_norm)),
                    region_id=rid,
                    bold=True,
                )
            )
            caption_txt = cap[:90]

        cap_bot = max((sp.box[3] for sp in static_spans), default=y0)
        cap_right = max((sp.box[2] for sp in static_spans), default=x0)
        allows_inline = bool(role in _INLINE_ELIGIBLE_ROLES or (box_h_pt <= 28.0 and caption_txt))

        blank_regions.append(
            BlankRegionGeom(
                region_id=rid,
                semantic_role=role,
                box=(x0, y0, x1, y1),
                borders=borders,
                caption_text=caption_txt,
                static_spans=tuple(static_spans),
                caption_bottom_y=min(y1, max(y0, cap_bot)),
                caption_right_x=min(x1, max(x0, cap_right)),
                is_fillable=is_fillable,
                allows_inline_beside_caption=allows_inline,
            )
        )

        if is_fillable:
            w_chars = max(4, int(box_w_pt / 4.5))
            m_lines = max(1, int(max(9.0, box_h_pt - 8.5) / 9.4))
            summary_regions.append(
                BlankFormRegion(
                    region_id=rid,
                    semantic_role=role,
                    caption=caption_txt,
                    zone=_zone_tag((x0, y0, x1, y1)),
                    width_chars=w_chars,
                    max_lines=m_lines,
                    has_box_borders=borders.any_drawn(),
                    allows_inline_beside_caption=allows_inline,
                )
            )

    # Cargo column geometry from Flow V8.3 `cover.cargo_plan`
    col_geoms: list[BlankColumnGeom] = []
    col_summaries: list[BlankCargoColumn] = []
    if cover.cargo_plan is not None and cover.cargo_plan.columns:
        for ci, col in enumerate(cover.cargo_plan.columns):
            title = (
                str(stationery.cargo_column_titles.get(col.semantic_function) or col.title or "")
                if (stationery and stationery.cargo_column_titles)
                else str(col.title or "")
            )
            hint = _cargo_role_hint_from_plan_col(
                col.semantic_function,
                title,
                ci,
                len(cover.cargo_plan.columns),
            )
            has_div = bool(col.body_divider_left and col.body_divider_left != "none")
            col_geoms.append(
                BlankColumnGeom(
                    col_idx=ci,
                    x0=float(col.x_left),
                    x1=float(col.x_right),
                    header_text=title[:60],
                    role_hint=hint,
                    has_left_divider=has_div,
                )
            )
            col_summaries.append(
                BlankCargoColumn(
                    col_idx=ci,
                    header_text=title[:60],
                    role_hint=hint,
                    width_chars=max(4, int(((col.x_right - col.x_left) * page_width_pt - 5.0) / 4.5)),
                    has_left_divider=has_div,
                )
            )
    elif primary_cargo is not None:
        cx0, _cy0, cx1, _cy1 = primary_cargo.box
        col_geoms.append(BlankColumnGeom(0, cx0, cx1, "PARTICULARS", "description", False))
        col_summaries.append(
            BlankCargoColumn(
                col_idx=0,
                header_text="PARTICULARS",
                role_hint="description",
                width_chars=max(20, int(((cx1 - cx0) * page_width_pt - 6.0) / 4.5)),
                has_left_divider=False,
            )
        )

    if cover.freight_plan is not None and cover.freight_plan.columns:
        freight_cols = [str(c.title or c.semantic_function)[:28] for c in cover.freight_plan.columns]

    freight_col_geoms: list[BlankColumnGeom] = []
    if cover.freight_plan is not None and cover.freight_plan.columns:
        for fci, fcol in enumerate(cover.freight_plan.columns):
            freight_col_geoms.append(
                BlankColumnGeom(
                    col_idx=fci,
                    x0=float(fcol.x_left),
                    x1=float(fcol.x_right),
                    header_text=str(fcol.title or fcol.semantic_function)[:28],
                    role_hint=str(fcol.semantic_function or "other").strip().lower(),
                    has_left_divider=bool(fcol.body_divider_left and fcol.body_divider_left != "none"),
                )
            )

    cargo_h_pt = (
        ((primary_cargo.box[3] - primary_cargo.box[1]) * page_h_pt)
        if primary_cargo is not None
        else 260.0
    )
    cargo_max_lines = max(8, int((cargo_h_pt - 4.0) / 9.4))

    geom = BlankPageGeometry(
        page_id=str(cover.page_id),
        aspect_ratio=aspect_ratio,
        form_style=form_style,
        page_role="cover_bl",
        regions=tuple(blank_regions),
        cargo_region_id=cargo_rid,
        cargo_columns=tuple(col_geoms),
        freight_region_id=freight_rid,
        freight_columns=tuple(freight_cols),
        page_width_pt=page_width_pt,
        freight_column_geoms=tuple(freight_col_geoms),
    )
    summary = BlankFormSummary(
        form_id=str(cover.page_id),
        form_style=form_style,
        doc_type_expected=norm_doc_type,
        aspect_ratio=round(aspect_ratio, 4),
        regions=summary_regions,
        cargo_region_id=cargo_rid or "cargo_canvas",
        cargo_columns=col_summaries,
        cargo_max_lines=cargo_max_lines,
        freight_region_id=freight_rid,
        freight_columns=freight_cols,
        supports_rider_pages=True,
    )
    return geom, summary


def build_layer1c_rider_blank_geometry(
    rider_bp: RenderPageBlueprint,
    blank_page: VectorPageSpec,
    *,
    form_style_fallback: str = "full_ruled",
) -> BlankPageGeometry:
    """Wrap one Layer 1C / Flow V8.3 blank rider `(RenderPageBlueprint, VectorPageSpec)` into `BlankPageGeometry`.

    Preserves 100% of Layer 1C's verbatim rider chrome (carrier logo/header, titles, boxes,
    borders, measured captions, and Flow V8.3 rider `cargo_plan` column layout) while exposing
    fillable header slots (`bl_number`, `vessel_voyage`, `vessel_only`, `voyage_only`,
    `port_loading`, `port_discharge`, `place_delivery`, `num_originals`, `page_number`,
    `signature`) and exact cargo columns to `execute_clerk_plan`.
    """
    aspect_ratio = float(blank_page.aspect_ratio or rider_bp.aspect_ratio or (595.28 / 841.89))
    page_width_pt = float(blank_page.page_width_pt or 595.28)
    page_h_pt = page_width_pt / aspect_ratio
    form_style = _normalize_form_style(rider_bp.form_style or form_style_fallback)

    primary_cargo = primary_cargo_region(rider_bp.regions)
    cargo_rid = primary_cargo.region_id if primary_cargo is not None else None

    lines_by_rid: dict[str, list[VectorTextLine]] = {}
    unassigned: list[VectorTextLine] = []
    known_rids = {str(r.region_id) for r in rider_bp.regions}
    for ln in blank_page.text_lines:
        rid_ln = str(ln.region_id or "")
        if rid_ln in known_rids:
            lines_by_rid.setdefault(rid_ln, []).append(ln)
        else:
            unassigned.append(ln)

    blank_regions: list[BlankRegionGeom] = []
    cargo_reserved_top_y: float | None = None
    cargo_reserved_bot_y: float | None = None
    for reg in rider_bp.regions:
        x0, y0, x1, y1 = [float(v) for v in reg.box]
        if x1 - x0 < 0.015 or y1 - y0 < 0.008 or reg.role == "SPACER":
            continue
        rid = str(reg.region_id)
        role = str(reg.role)
        borders = _borders_for_synth_region(reg.borders, form_style)
        box_h_pt = max(9.0, (y1 - y0) * page_h_pt)
        is_cargo = rid == cargo_rid or role == "cargo_canvas"
        is_fillable = (role not in _STATIC_ONLY_ROLES) and (not is_cargo)

        reg_vlines = list(lines_by_rid.get(rid) or [])
        if not reg_vlines and unassigned:
            for uln in unassigned:
                if uln.rotated_ccw_90:
                    continue
                ux = 0.5 * (uln.x1 + uln.x2)
                uy = 0.5 * (uln.y1 + uln.y2)
                if x0 - 0.002 <= ux <= x1 + 0.002 and y0 - 0.002 <= uy <= y1 + 0.002:
                    reg_vlines.append(uln)
        static_spans = tuple(
            StaticTextSpan(
                text=str(ln.text),
                box=(float(ln.x1), float(ln.y1), float(ln.x2), float(ln.y2)),
                region_id=rid,
                bold=("Bold" in str(ln.font_family)),
            )
            for ln in reg_vlines
            if not ln.rotated_ccw_90
        )
        if is_cargo and static_spans:
            mid_y = 0.5 * (y0 + y1)
            top_sp = [sp for sp in static_spans if 0.5 * (sp.box[1] + sp.box[3]) < mid_y]
            bot_sp = [sp for sp in static_spans if 0.5 * (sp.box[1] + sp.box[3]) >= mid_y]
            if top_sp:
                cargo_reserved_top_y = max(sp.box[3] for sp in top_sp)
            if bot_sp:
                cargo_reserved_bot_y = min(sp.box[1] for sp in bot_sp)

        caption_txt = " ".join(sp.text.strip() for sp in static_spans if sp.text.strip())[:100]
        cap_bot = max((sp.box[3] for sp in static_spans), default=y0)
        cap_right = max(
            (
                min(
                    float(ln.x2),
                    float(ln.x1)
                    + (
                        estimate_text_width_pt(str(ln.text), ln.font_family, float(ln.font_size_pt))
                        * (float(ln.explicit_tz_pct or 100.0) / 100.0)
                    )
                    / page_width_pt,
                )
                for ln in reg_vlines
                if not ln.rotated_ccw_90 and str(ln.text).strip()
            ),
            default=x0,
        )
        cap_is_centered = any(ln.align == "center" for ln in reg_vlines if not ln.rotated_ccw_90)
        allows_inline = bool(
            (not cap_is_centered)
            and bool(static_spans)
            and (role in _INLINE_ELIGIBLE_ROLES or box_h_pt <= 28.0)
            and ((x1 - cap_right) * page_width_pt >= 34.0)
        )
        blank_regions.append(
            BlankRegionGeom(
                region_id=rid,
                semantic_role=role,
                box=(x0, y0, x1, y1),
                borders=borders,
                caption_text=caption_txt,
                static_spans=static_spans,
                caption_bottom_y=min(y1, max(y0, cap_bot)),
                caption_right_x=min(x1, max(x0, cap_right)),
                is_fillable=is_fillable,
                allows_inline_beside_caption=allows_inline,
            )
        )

    cargo_hdr_lines = [
        ln
        for ln in blank_page.text_lines
        if (not ln.rotated_ccw_90)
        and any(r.region_id == ln.region_id and r.role == "cargo_header" for r in rider_bp.regions)
    ]
    col_geoms: list[BlankColumnGeom] = []
    if rider_bp.cargo_plan is not None and rider_bp.cargo_plan.columns:
        n_rcols = len(rider_bp.cargo_plan.columns)
        for ci, col in enumerate(rider_bp.cargo_plan.columns):
            cx_l, cx_r = float(col.x_left), float(col.x_right)
            col_w = cx_r - cx_l
            matched_hdr = [
                ln.text.strip()
                for ln in cargo_hdr_lines
                if cx_l - 0.008 <= 0.5 * (ln.x1 + ln.x2) <= cx_r + 0.008
                and (n_rcols == 1 or (float(ln.x2) - float(ln.x1)) <= col_w + 0.035)
            ]
            printed_title = " ".join(matched_hdr) if matched_hdr else str(col.title or "")
            hint = _cargo_role_hint_from_plan_col(
                col.semantic_function,
                printed_title,
                ci,
                len(rider_bp.cargo_plan.columns),
            )
            has_div = bool(col.body_divider_left and col.body_divider_left != "none")
            col_geoms.append(
                BlankColumnGeom(
                    col_idx=ci,
                    x0=cx_l,
                    x1=cx_r,
                    header_text=printed_title[:60],
                    role_hint=hint,
                    has_left_divider=has_div,
                )
            )
    elif primary_cargo is not None:
        cx0, _cy0, cx1, _cy1 = primary_cargo.box
        col_geoms.append(BlankColumnGeom(0, cx0, cx1, "PARTICULARS", "description", False))

    return BlankPageGeometry(
        page_id=str(rider_bp.page_id),
        aspect_ratio=aspect_ratio,
        form_style=form_style,
        page_role=str(rider_bp.page_role or "continuation_rider"),
        regions=tuple(blank_regions),
        cargo_region_id=cargo_rid,
        cargo_columns=tuple(col_geoms),
        freight_region_id=None,
        freight_columns=(),
        page_width_pt=page_width_pt,
        prebuilt_blank_page=blank_page,
        cargo_reserved_top_y=cargo_reserved_top_y,
        cargo_reserved_bot_y=cargo_reserved_bot_y,
    )


def build_synthetic_blank_from_layer1c(
    packet: MultiPagePacketBlueprint,
    blank_page: VectorPageSpec,
    *,
    doc_type: str = "BILL_OF_LADING",
    legal_pages: tuple[VectorPageSpec, ...] = (),
    rider_pages: tuple[tuple[RenderPageBlueprint, VectorPageSpec], ...] = (),
) -> tuple[BlankPageGeometry, BlankFormSummary]:
    """Wrap Layer 1C's verbatim polished `blank_document_spec.pages[0]` into Clerk v2 blank contracts.

    Preserves 100% of Layer 1C's exact static paper chrome (measured `printed_type.py` headings,
    `caption_anchor.py` alignments, tinted header bars, single-owner borders, `clause_policy.py`
    legal clauses & reserved cargo legends, `table_delivery.py` cargo/freight headers & vertical
    dividers, and rotated margin sidebars) while exposing exact measured free geometry to our
    Layer 2 Clerk and Calibrated Vector Executor.
    """
    cover = packet.cover
    aspect_ratio = float(blank_page.aspect_ratio or cover.aspect_ratio or (595.28 / 841.89))
    page_width_pt = float(blank_page.page_width_pt or 595.28)
    page_h_pt = page_width_pt / aspect_ratio
    form_style = _normalize_form_style(cover.form_style or packet.form_style)
    norm_doc_type = _normalize_doc_type(doc_type)

    primary_cargo = primary_cargo_region(cover.regions)
    cargo_rid = primary_cargo.region_id if primary_cargo is not None else None

    # Index verbatim Layer 1C static text lines by region_id (falling back to spatial containment)
    lines_by_rid: dict[str, list[VectorTextLine]] = {}
    unassigned_lines: list[VectorTextLine] = []
    known_rids = {str(r.region_id) for r in cover.regions}
    for ln in blank_page.text_lines:
        rid_ln = str(ln.region_id or "")
        if rid_ln in known_rids:
            lines_by_rid.setdefault(rid_ln, []).append(ln)
        else:
            unassigned_lines.append(ln)

    blank_regions: list[BlankRegionGeom] = []
    summary_regions: list[BlankFormRegion] = []
    # Bind authoritative monetary grid owner identically to `renderer.freight_grid_owner` (zero owner drift!)
    authoritative_freight = freight_grid_owner(
        cover.regions,
        physical_contract=True,
        plan=cover.freight_plan,
    )
    freight_rid: str | None = str(authoritative_freight.region_id) if authoritative_freight is not None else None
    if freight_rid is None:
        fallback_frt = next(
            (r for r in cover.regions if str(r.role) in ("freight_charges", "freight_table", "freight_panel")),
            None,
        )
        if fallback_frt is not None:
            freight_rid = str(fallback_frt.region_id)
    cargo_reserved_top_y: float | None = None
    cargo_reserved_bot_y: float | None = None

    for reg in cover.regions:
        x0, y0, x1, y1 = [float(v) for v in reg.box]
        if x1 - x0 < 0.015 or y1 - y0 < 0.008:
            continue
        rid = str(reg.region_id)
        role = str(reg.role)
        borders = _borders_for_synth_region(reg.borders, form_style)
        box_w_pt = max(14.0, (x1 - x0) * page_width_pt - 6.0)
        box_h_pt = max(9.0, (y1 - y0) * page_h_pt)

        is_cargo = rid == cargo_rid or role == "cargo_canvas"
        is_freight_owner = rid == freight_rid
        is_fillable = (role not in _STATIC_ONLY_ROLES) and (not is_cargo) and (not is_freight_owner)

        # Gather exact Layer 1C printed static lines belonging to this region
        reg_vlines = list(lines_by_rid.get(rid) or [])
        if not reg_vlines and unassigned_lines:
            for uln in unassigned_lines:
                if uln.rotated_ccw_90:
                    continue
                ux = 0.5 * (uln.x1 + uln.x2)
                uy = 0.5 * (uln.y1 + uln.y2)
                if x0 - 0.002 <= ux <= x1 + 0.002 and y0 - 0.002 <= uy <= y1 + 0.002:
                    reg_vlines.append(uln)

        static_spans = tuple(
            StaticTextSpan(
                text=str(ln.text),
                box=(float(ln.x1), float(ln.y1), float(ln.x2), float(ln.y2)),
                region_id=rid,
                bold=("Bold" in str(ln.font_family)),
            )
            for ln in reg_vlines
            if not ln.rotated_ccw_90
        )

        # Track reserved top/bottom preprinted legends inside `cargo_canvas`
        if is_cargo and static_spans:
            mid_y = 0.5 * (y0 + y1)
            top_sp = [sp for sp in static_spans if 0.5 * (sp.box[1] + sp.box[3]) < mid_y]
            bot_sp = [sp for sp in static_spans if 0.5 * (sp.box[1] + sp.box[3]) >= mid_y]
            if top_sp:
                cargo_reserved_top_y = max(sp.box[3] for sp in top_sp)
            if bot_sp:
                cargo_reserved_bot_y = min(sp.box[1] for sp in bot_sp)

        # Measure exact caption bounds & actual printed glyph advance directly from Layer 1C's printed text
        caption_txt = " ".join(sp.text.strip() for sp in static_spans if sp.text.strip())[:100]
        cap_bot = max((sp.box[3] for sp in static_spans), default=y0)
        cap_right = max(
            (
                min(
                    float(ln.x2),
                    float(ln.x1)
                    + (
                        estimate_text_width_pt(str(ln.text), ln.font_family, float(ln.font_size_pt))
                        * (float(ln.explicit_tz_pct or 100.0) / 100.0)
                    )
                    / page_width_pt,
                )
                for ln in reg_vlines
                if not ln.rotated_ccw_90 and str(ln.text).strip()
            ),
            default=x0,
        )
        # If Layer 1C centered the caption (caption_anchor.py), never place inline text colliding beside it!
        cap_is_centered = any(ln.align == "center" for ln in reg_vlines if not ln.rotated_ccw_90)
        if not cap_is_centered and static_spans:
            min_sx = min(sp.box[0] for sp in static_spans)
            if (min_sx - x0) > 0.22 * (x1 - x0):
                cap_is_centered = True

        # Check horizontal header divider rule strictly INSIDE upper freight header band (never matching
        # the compartment's bottom border y1 or a neighbor's rule below -> prevents zero usable depth!)
        if is_freight_owner:
            max_hdr_y = min(y0 + 0.045, y1 - 0.014)
            for rl in blank_page.rules:
                if (
                    abs(rl.y1 - rl.y2) < 0.002
                    and y0 + 0.004 < rl.y1 < max_hdr_y
                    and rl.x1 <= x0 + 0.02
                    and rl.x2 >= x1 - 0.02
                ):
                    cap_bot = max(cap_bot, float(rl.y1))

        allows_inline = bool(
            (not cap_is_centered)
            and bool(static_spans)
            and (role in _INLINE_ELIGIBLE_ROLES or box_h_pt <= 28.0)
            and ((x1 - cap_right) * page_width_pt >= 34.0)
        )

        blank_regions.append(
            BlankRegionGeom(
                region_id=rid,
                semantic_role=role,
                box=(x0, y0, x1, y1),
                borders=borders,
                caption_text=caption_txt,
                static_spans=static_spans,
                caption_bottom_y=min(y1, max(y0, cap_bot)),
                caption_right_x=min(x1, max(x0, cap_right)),
                is_fillable=is_fillable,
                allows_inline_beside_caption=allows_inline,
            )
        )

        if is_fillable:
            w_chars = max(4, int(box_w_pt / 4.5))
            usable_h = max(9.0, (y1 - min(y1, max(y0, cap_bot))) * page_h_pt)
            m_lines = max(1, int(usable_h / 9.4))
            summary_regions.append(
                BlankFormRegion(
                    region_id=rid,
                    semantic_role=role,
                    caption=caption_txt,
                    zone=_zone_tag((x0, y0, x1, y1)),
                    width_chars=w_chars,
                    max_lines=m_lines,
                    has_box_borders=borders.any_drawn(),
                    allows_inline_beside_caption=allows_inline,
                )
            )

    # Extract cargo columns using explicit `col.semantic_function` AND actual Layer 1C printed headings!
    cargo_hdr_lines = [
        ln
        for ln in blank_page.text_lines
        if (not ln.rotated_ccw_90)
        and any(r.region_id == ln.region_id and r.role == "cargo_header" for r in cover.regions)
    ]
    col_geoms: list[BlankColumnGeom] = []
    col_summaries: list[BlankCargoColumn] = []
    if cover.cargo_plan is not None and cover.cargo_plan.columns:
        n_ccols = len(cover.cargo_plan.columns)
        for ci, col in enumerate(cover.cargo_plan.columns):
            cx_l, cx_r = float(col.x_left), float(col.x_right)
            col_w = cx_r - cx_l
            # Exclude full-width spanning notices (e.g. 'PARTICULARS FURNISHED BY SHIPPER') from per-column titles!
            matched_hdr = [
                ln.text.strip()
                for ln in cargo_hdr_lines
                if cx_l - 0.008 <= 0.5 * (ln.x1 + ln.x2) <= cx_r + 0.008
                and (n_ccols == 1 or (float(ln.x2) - float(ln.x1)) <= col_w + 0.035)
            ]
            printed_title = " ".join(matched_hdr) if matched_hdr else str(col.title or "")
            hint = _cargo_role_hint_from_plan_col(
                col.semantic_function,
                printed_title,
                ci,
                len(cover.cargo_plan.columns),
            )
            has_div = bool(col.body_divider_left and col.body_divider_left != "none")
            col_geoms.append(
                BlankColumnGeom(
                    col_idx=ci,
                    x0=cx_l,
                    x1=cx_r,
                    header_text=printed_title[:60],
                    role_hint=hint,
                    has_left_divider=has_div,
                )
            )
            col_summaries.append(
                BlankCargoColumn(
                    col_idx=ci,
                    header_text=printed_title[:60],
                    role_hint=hint,
                    width_chars=max(4, int(((cx_r - cx_l) * page_width_pt - 5.0) / 4.5)),
                    has_left_divider=has_div,
                )
            )
    elif primary_cargo is not None:
        cx0, _cy0, cx1, _cy1 = primary_cargo.box
        col_geoms.append(BlankColumnGeom(0, cx0, cx1, "PARTICULARS", "description", False))
        col_summaries.append(
            BlankCargoColumn(
                col_idx=0,
                header_text="PARTICULARS",
                role_hint="description",
                width_chars=max(20, int(((cx1 - cx0) * page_width_pt - 6.0) / 4.5)),
                has_left_divider=False,
            )
        )

    # Extract freight columns snapped to Layer 1C's actual drawn vertical freight grid walls!
    freight_cols: list[str] = []
    freight_col_geoms: list[BlankColumnGeom] = []
    if freight_rid is not None and cover.freight_plan is not None and cover.freight_plan.columns:
        freg_obj = next((r for r in blank_regions if r.region_id == freight_rid), None)
        fx0, fy0, fx1, fy1 = freg_obj.box if freg_obj is not None else (0.04, 0.72, 0.96, 0.88)
        # Discover exact interior vertical freight column dividers drawn by Layer 1C `plan_freight_layout`
        v_cuts = sorted(
            {
                round(float(rl.x1), 5)
                for rl in blank_page.rules
                if abs(rl.x1 - rl.x2) < 0.002
                and fx0 + 0.008 < rl.x1 < fx1 - 0.008
                and rl.y1 >= fy0 - 0.003
                and rl.y2 <= fy1 + 0.003
                and (rl.y2 - rl.y1) >= 0.35 * (fy1 - fy0)
            }
        )
        # Merge near-duplicate x cuts within 0.004
        merged_cuts: list[float] = []
        for c in v_cuts:
            if not merged_cuts or c - merged_cuts[-1] > 0.004:
                merged_cuts.append(c)

        plan_fcols = list(cover.freight_plan.columns)
        if len(merged_cuts) == len(plan_fcols) - 1:
            edges = [fx0, *merged_cuts, fx1]
        else:
            edges = [float(plan_fcols[0].x_left)] + [float(c.x_right) for c in plan_fcols]

        f_hdr_lines = [
            ln
            for ln in blank_page.text_lines
            if ln.region_id == freight_rid and not ln.rotated_ccw_90
        ]
        for fci, fcol in enumerate(plan_fcols):
            lx0, lx1 = float(edges[fci]), float(edges[fci + 1])
            matched_fh = [
                ln.text.strip()
                for ln in f_hdr_lines
                if lx0 - 0.006 <= 0.5 * (ln.x1 + ln.x2) <= lx1 + 0.006
            ]
            ftitle = " ".join(matched_fh) if matched_fh else str(fcol.title or fcol.semantic_function)
            freight_cols.append(ftitle[:28])
            freight_col_geoms.append(
                BlankColumnGeom(
                    col_idx=fci,
                    x0=lx0,
                    x1=lx1,
                    header_text=ftitle[:28],
                    role_hint=str(fcol.semantic_function or "other").strip().lower(),
                    has_left_divider=(fci > 0),
                )
            )

    if primary_cargo is not None:
        c_top = cargo_reserved_top_y if cargo_reserved_top_y is not None else primary_cargo.box[1]
        c_bot = cargo_reserved_bot_y if cargo_reserved_bot_y is not None else primary_cargo.box[3]
        cargo_h_pt = max(60.0, (c_bot - c_top) * page_h_pt)
    else:
        cargo_h_pt = 260.0
    cargo_max_lines = max(8, int((cargo_h_pt - 4.0) / 10.0))

    prebuilt_riders = tuple(
        build_layer1c_rider_blank_geometry(rbp, rbsp, form_style_fallback=form_style)
        for rbp, rbsp in rider_pages
    )

    geom = BlankPageGeometry(
        page_id=str(cover.page_id),
        aspect_ratio=aspect_ratio,
        form_style=form_style,
        page_role="cover_bl",
        regions=tuple(blank_regions),
        cargo_region_id=cargo_rid,
        cargo_columns=tuple(col_geoms),
        freight_region_id=freight_rid,
        freight_columns=tuple(freight_cols),
        page_width_pt=page_width_pt,
        prebuilt_blank_page=blank_page,
        cargo_reserved_top_y=cargo_reserved_top_y,
        cargo_reserved_bot_y=cargo_reserved_bot_y,
        freight_column_geoms=tuple(freight_col_geoms),
        prebuilt_legal_pages=tuple(legal_pages),
        duplex_legal_after_cover=bool(packet.duplex_legal_after_cover),
        prebuilt_rider_geometries=prebuilt_riders,
    )
    summary = BlankFormSummary(
        form_id=str(cover.page_id),
        form_style=form_style,
        doc_type_expected=norm_doc_type,
        aspect_ratio=round(aspect_ratio, 4),
        regions=summary_regions,
        cargo_region_id=cargo_rid or "cargo_canvas",
        cargo_columns=col_summaries,
        cargo_max_lines=cargo_max_lines,
        freight_region_id=freight_rid,
        freight_columns=freight_cols,
        supports_rider_pages=True,
    )
    return geom, summary
