"""Stage 6C (v6.1): Pure Obedient Multi-Page CSS-Flex Guillotine Renderer.

Renders ANY `GuillotinePageRecord` sequence (Page 0 cover + Continuation sheets `p1..pN`)
directly into print-grade HTML+CSS using nested `.g-vstack` / `.g-hstack` Flexbox containers
obeying the exact learned split ratios (`softmax(log_weight)`), borders, per-leaf font sizes
(`>= 5.2 pt` legibility floor), padding, and alignment — with ZERO hardcoded carrier Jinja
templates and ZERO floating `position: absolute` coordinate drift.

Reuses 100% of our canonical Step-A-verified and `V6_0006`-fixed content formatters from
`html_realizer.py` and `open_vocab_entities.py` (DRY).
"""

from __future__ import annotations

import html
import random
from collections.abc import Mapping
from typing import Any

from document_ocr.synthesis.direct_layout.html_realizer import (
    THEMES,
    V30_DG_HC_MAP,
    HtmlTheme,
    _wrap_address_lines,
)
from document_ocr.synthesis.direct_layout.open_vocab_entities import (
    PROCEDURAL_FREIGHT_CHARGE_ITEMS,
    compose_particulars_disclaimer,
    compose_witness_clause,
    sample_modular_legal_clauses,
)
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
)
from document_ocr.synthesis.flow_v6.planner_6a_v61 import PlannedGuillotineDocument
from document_ocr.synthesis.flow_v6.surface_profile import DocSurfaceProfile

_THEMES_BY_STYLE: dict[str, tuple[HtmlTheme, ...]] = {
    style: tuple(t for t in THEMES.values() if t.form_style == style)
    for style in ("ruled_grid", "semi_ruled", "open_text")
}
_ALL_THEMES: tuple[HtmlTheme, ...] = tuple(THEMES.values())

_P0_BOX_NUMS: dict[str, str] = {
    "shipper": "1",
    "consignee": "2",
    "notify": "3",
    "bl_number": "4",
    "booking_export_ref": "5",
    "forwarding_agent": "6",
    "delivery_agent": "7",
    "pre_carriage": "8",
    "place_of_receipt": "9",
    "vessel_voyage": "10",
    "port_of_loading": "11",
    "port_of_discharge": "12",
    "place_of_delivery": "13",
    "freight_payable_at": "14",
    "place_of_issue": "15",
    "place_and_date_combined": "15",
}

_PARTY_CAPS: dict[str, tuple[str, ...]] = {
    "shipper": ("SHIPPER", "SHIPPER / EXPORTER", "EXPORTER", "SHIPPER (NAME AND ADDRESS)"),
    "consignee": (
        "CONSIGNEE",
        "CONSIGNEE (NOT NEGOTIABLE UNLESS CONSIGNED TO ORDER)",
        "CONSIGNEE (IF TO ORDER SO INDICATE)",
    ),
    "notify": (
        "NOTIFY PARTY",
        "NOTIFY ADDRESS",
        "NOTIFY PARTY (NO CLAIM SHALL ATTACH FOR FAILURE TO NOTIFY)",
    ),
    "delivery_agent": (
        "DELIVERY AGENT",
        "FOR DELIVERY OF GOODS PLEASE APPLY TO",
        "DESTINATION AGENT",
        "PORT OF DISCHARGE AGENT",
    ),
    "forwarding_agent": (
        "FORWARDING AGENT",
        "FORWARDING AGENT - REFERENCES",
        "EXPORT FORWARDER",
    ),
    "consolidator": ("CONSOLIDATOR", "CONSOLIDATION AGENT"),
}

_CARGO_COL_HDRS: dict[str, tuple[str, ...]] = {
    "cargo_col_marks": ("MARKS &amp; NOS.", "MARKS AND NUMBERS", "MARKS &amp; NOS. / CONTAINER NO."),
    "cargo_col_container": ("CONTAINER NO.", "EQUIPMENT NO.", "CONTAINER / SEAL NO."),
    "cargo_col_seal": ("SEAL NO.", "SEAL NUMBER", "SEALS"),
    "cargo_col_packages": ("PKGS", "NO. OF PKGS", "PACKAGES"),
    "cargo_col_description": (
        "DESCRIPTION OF PACKAGES AND GOODS",
        "DESCRIPTION OF GOODS",
        "PARTICULARS FURNISHED BY SHIPPER",
    ),
    "cargo_col_weight": ("GROSS WEIGHT", "WEIGHT (KGS)", "WEIGHT"),
    "cargo_col_measurement": ("MEAS.", "VOLUME", "CBM", "MEAS. (CBM)"),
    "cargo_col_other": ("REMARKS", "REF.", "TARIFF"),
}

_CARRIER_HQ_LINES: tuple[tuple[str, str], ...] = (
    ("GLOBAL MARITIME SERVICES", "PORT OPERATIONS CENTER | TEL: +44 20 7946 0192"),
    ("INTERNATIONAL CONTAINER LINE", "CUSTOMER SERVICE | WWW.MARITIME-CARGO-LINE.COM"),
    ("OCEAN FREIGHT HEAD OFFICE", "DOCUMENTATION DESK | DOCS@OCEAN-LINER-OPS.COM"),
    ("MARITIME LOGISTICS DIVISION", "HEADQUARTERS | REG. NO. 884210-B | ISO 9001"),
    ("LINER SHIPPING SERVICES", "BILL OF LADING DEPT. | 24/7 CARGO TRACKING PORTAL"),
)


def _esc(val: Any) -> str:
    return html.escape(str(val or "").strip(), quote=True)


def _is_bank_or_to_order(party: Mapping[str, Any] | None) -> bool:
    if not isinstance(party, Mapping):
        return True
    nm = str(party.get("name") or "").upper()
    return (not nm.strip()) or any(w in nm for w in ("TO ORDER", "TO THE ORDER", "BANK"))


def _build_cargo_party_id_lines(
    target: Mapping[str, Any], surf: DocSurfaceProfile, rng: random.Random
) -> list[str]:
    pts = target.get("parties") or {}
    cng = pts.get("consignee")
    cng_to_order = _is_bank_or_to_order(cng)
    out: list[str] = []
    specs: list[tuple[str, Mapping[str, Any] | None, str]] = [
        ("shipper", pts.get("shipper"), rng.choice(("EXPORTER", "FOREIGN EXPORTER", "SHIPPER"))),
        ("consignee", cng, rng.choice(("IMPORTER", "CONSIGNEE", "LOCAL IMPORTER"))),
    ]
    notifies = [p for p in (pts.get("notifyParties") or []) if isinstance(p, Mapping)]
    if notifies:
        n_pfx = rng.choice(
            ("IMPORTER", "LOCAL IMPORTER", "NOTIFY PARTY")
            if cng_to_order
            else ("NOTIFY PARTY", "NOTIFY")
        )
        specs.append(("notifyParties", notifies[0], n_pfx))
    for role_k, p_obj, role_pfx in specs:
        if not isinstance(p_obj, Mapping):
            continue
        pc = str(p_obj.get("country") or "")
        for pid in p_obj.get("partyIdentifiers") or []:
            if isinstance(pid, Mapping) and pid.get("value") and pid.get("identifierType"):
                raw_v = str(pid["value"]).strip()
                formatted = surf.format_party_id_line(pid, pc, role_pfx, role_key=role_k)
                if raw_v and raw_v in formatted and len(raw_v) <= 38:
                    pfx, sfx = formatted.split(raw_v, 1)
                    out.append(
                        f"{_esc(pfx)}<span class='v6-nowrap' style='font-size:0.92em;'>{_esc(raw_v)}</span>{_esc(sfx)}"
                    )
                else:
                    out.append(_esc(formatted))
    return out


def render_guillotine_document_html(
    *,
    plan: PlannedGuillotineDocument,
    target: Mapping[str, Any],
    seed: int = 42,
    theme: HtmlTheme | None = None,
) -> tuple[str, dict[str, Any]]:
    """Render a complete multi-page Flow v6.1 Guillotine Partition document to print-ready HTML+CSS."""
    rng = random.Random(int(seed))
    style_themes = _THEMES_BY_STYLE.get(plan.style.form_style) or _ALL_THEMES
    chosen_theme = theme or rng.choice(style_themes)

    pts = target.get("parties") or {}
    tr = target.get("transport") or {}
    rt = target.get("route") or {}
    goods = [g for g in (target.get("goodsItemDetails") or []) if isinstance(g, Mapping)]
    ctrs = [c for c in (target.get("containerInformation") or []) if isinstance(c, Mapping)]
    frt = target.get("freight") or {}
    has_ctrs = bool(ctrs)

    # Document-consistent surface profile sampled ONCE per document (fixes intra-doc mixing!)
    surf = DocSurfaceProfile.sample(rng)
    # Calibrate non-ASCII typography separators (`•` / `—`) to ~35% of docs matching Real-149 `non_ascii_frac ~ 0.015`
    use_unicode_sep = rng.random() < 0.36
    sep_dot = " &bull; " if use_unicode_sep else " | "
    sep_dash = " &mdash; " if use_unicode_sep else " - "
    hq_pool = [
        h for h in _CARRIER_HQ_LINES if has_ctrs or "CONTAINER" not in h[0].upper()
    ] or list(_CARRIER_HQ_LINES)
    hq_a, hq_b = rng.choice(hq_pool)
    if use_unicode_sep:
        hq_b = hq_b.replace(" | ", " &bull; ")
    show_rot_margin = rng.random() < 0.16
    show_p0_bot_strip = rng.random() < 0.40
    compact_kv = rng.random() < 0.60
    compact_tot = rng.random() < 0.50
    num_cap_sep = rng.choice((". ", " "))
    form_rev = f"FORM {rng.choice(('BL', 'SWB', 'MT', 'UN'))}-{rng.randint(10, 99)}/{rng.randint(21, 26)}"

    # Real-calibrated party-ID placement (26% box-only, 44% cargo-only, 30% both)
    cargo_id_lines = _build_cargo_party_id_lines(target, surf, rng)
    pid_roll = rng.random()
    if cargo_id_lines:
        ids_in_box = pid_roll < 0.26 or pid_roll >= 0.70
        ids_in_cargo = pid_roll >= 0.26
    else:
        ids_in_box, ids_in_cargo = True, False
    emitted_cargo_ids = [False]

    # Container split quantities & primary package noun (doc-consistent abbreviation!)
    split_qty_by_ctr: dict[str, int] = {}
    for g in goods:
        for sp in g.get("splitGoodsPlacement") or []:
            if isinstance(sp, Mapping) and sp.get("equipmentIdentifier") and sp.get("packageQuantity") is not None:
                split_qty_by_ctr[str(sp["equipmentIdentifier"]).strip()] = int(sp["packageQuantity"])

    primary_pkg_noun = ""
    for g in goods:
        for pk in g.get("numberAndTypeOfPackages") or []:
            if isinstance(pk, Mapping):
                if pk.get("packageFamily"):
                    primary_pkg_noun = surf.format_package_surface({**pk, "packageQuantity": None})
                else:
                    primary_pkg_noun = str(pk.get("typeOfPackages") or pk.get("typeCategory") or "").strip()
                if primary_pkg_noun:
                    break
        if primary_pkg_noun:
            break

    # Pre-sample unique container-aware legal clauses drawn strictly without replacement
    doc_t_raw = str(target.get("documentType") or "BILL_OF_LADING")
    neg_raw = str(target.get("negotiability") or "non_negotiable")
    num_orig_raw = target.get("numberOfOriginals")
    legal_clauses = sample_modular_legal_clauses(
        rng,
        count=110,
        is_waybill=(doc_t_raw == "SEA_WAYBILL"),
        is_negotiable=(neg_raw == "negotiable"),
        has_containers=has_ctrs,
    )
    legal_cursor = [0]

    def _next_legal(k: int = 1) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        for _ in range(k):
            out.append(legal_clauses[legal_cursor[0] % len(legal_clauses)])
            legal_cursor[0] += 1
        return out

    # Track whether every required party/freight/date role on Page 0 has been rendered
    p0_roles_present = {
        nd.leaf_role for nd in plan.pages[0].nodes if nd.node_kind == "leaf"
    }
    da_rendered = [False]
    fa_rendered = [False]
    consolidator_rendered = [False]
    booking_rendered = [False]
    freight_terms_rendered = [False]
    dates_rendered = [False]

    def _party_body(role_k: str, party: Any, emit_ids: bool) -> str:
        if not isinstance(party, Mapping) or not party:
            return ""
        lines: list[str] = []
        if party.get("name"):
            lines.append(f"<strong>{_esc(party['name'])}</strong>")
        if party.get("addressLine"):
            # Let address lines span natural Guillotine cell width (avoid artificial 42-char chopping!)
            for al in _wrap_address_lines(str(party["addressLine"]), max_line_chars=66):
                lines.append(_esc(al))
        if emit_ids:
            pc = str(party.get("country") or "")
            for pid in party.get("partyIdentifiers") or []:
                if isinstance(pid, Mapping) and pid.get("value"):
                    raw_val = str(pid["value"]).strip()
                    if pid.get("identifierType"):
                        id_str = surf.format_party_id_line(pid, pc, "", role_key=role_k)
                        # Keep UUID / registration ID tokens unbroken on one line so OCR reads verbatim!
                        if raw_val and raw_val in id_str and len(raw_val) <= 38:
                            pfx, sfx = id_str.split(raw_val, 1)
                            lines.append(
                                f"{_esc(pfx)}<span class='v6-nowrap' style='font-size:0.92em;'>{_esc(raw_val)}</span>{_esc(sfx)}"
                            )
                        else:
                            lines.append(_esc(id_str))
                    else:
                        lines.append(f"ID: <span class='v6-nowrap'>{_esc(raw_val)}</span>")
        cd = party.get("contactDetails") or {}
        if isinstance(cd, Mapping):
            tel_lbl = surf.tel_label_for_party(role_k)
            if cd.get("contactName"):
                lines.append(f"{surf.doc_attn_lbl} {_esc(cd['contactName'])}")
            for ph in cd.get("phoneNumbers") or []:
                lines.append(f"{tel_lbl} {_esc(ph)}")
            for em in cd.get("emailAddresses") or []:
                lines.append(f"{surf.doc_email_lbl} {_esc(em)}")
            for wb in cd.get("websiteUrls") or []:
                lines.append(_esc(wb))
        return "<br/>".join(lines)

    # Pre-format goods summary strings once so P0 totals & columns agree verbatim!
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
                        f"{_esc(pk.get('packageQuantity', ''))} {_esc(pk.get('typeOfPackages') or pk.get('typeCategory') or '')}".strip()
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

    # Count rider pages so containers partition evenly across multi-page riders
    rider_page_idxs = [
        pg.page_index
        for pg in plan.pages[1:]
        if pg.page_archetype in ("rider_table", "rider_inline")
    ]

    def _ctrs_for_page(page_idx: int) -> list[Mapping[str, Any]]:
        if not ctrs:
            return []
        if page_idx == 0:
            return ctrs[: plan.n_ctrs_on_p0] if rider_page_idxs else ctrs
        if page_idx not in rider_page_idxs:
            return []
        r_pos = rider_page_idxs.index(page_idx)
        n_rp = len(rider_page_idxs)
        chunk = (len(ctrs) + n_rp - 1) // n_rp
        return ctrs[r_pos * chunk : (r_pos + 1) * chunk]

    # Decide Page-0 container presentation style (`alloc_slash` / `alloc_table` below-cargo strip vs column)
    p0_ctrs_list = _ctrs_for_page(0)
    p0_children_map: dict[int, list[int]] = {}
    for idx_n, nd_n in enumerate(plan.pages[0].nodes):
        if nd_n.parent_idx >= 0:
            p0_children_map.setdefault(nd_n.parent_idx, []).append(idx_n)
    has_p0_cargo_hstack = any(
        nd_n.zone_type == "cargo"
        and nd_n.node_kind == "hstack"
        and p0_children_map.get(idx_n)
        and all(plan.pages[0].nodes[ci].leaf_role.startswith("cargo_col_") for ci in p0_children_map[idx_n])
        for idx_n, nd_n in enumerate(plan.pages[0].nodes)
    )
    if p0_ctrs_list:
        if len(p0_ctrs_list) <= 6 and has_p0_cargo_hstack:
            p0_alloc_style = rng.choices(
                ("alloc_slash", "alloc_table", "col_slash", "col_stack"),
                weights=(0.18, 0.16, 0.24, 0.42),
                k=1,
            )[0]
        else:
            p0_alloc_style = rng.choices(("col_slash", "col_stack"), weights=(0.36, 0.64), k=1)[0]
    else:
        p0_alloc_style = "none"
    p0_alloc_strip_active = p0_alloc_style in ("alloc_slash", "alloc_table")

    def _render_container_block(
        c: Mapping[str, Any],
        *,
        inline_seals: bool,
        wide: bool,
        include_qty: bool = True,
        include_vgm: bool = True,
        on_rider: bool = False,
        slash_compact: bool = False,
    ) -> str:
        eid_raw = str(c.get("equipmentIdentifier") or "").strip()
        eid_h = f"<strong class='v6-nowrap'>{_esc(eid_raw)}</strong>"
        sz_tp = _esc(surf.format_eq_size_type(c, on_rider=on_rider))
        q_c = split_qty_by_ctr.get(eid_raw) if include_qty else None
        qty_h = f"{q_c} {_esc(primary_pkg_noun)}".strip() if q_c is not None else ""
        seals_h = (
            [
                surf.format_seal_html(sl, on_rider=on_rider)
                for sl in (c.get("seals") or [])
                if isinstance(sl, Mapping) and sl.get("sealNumber")
            ]
            if inline_seals
            else []
        )
        vgm_s = surf.format_measure(c.get("verifiedGrossMass")) if include_vgm else ""
        tset = c.get("temperatureSetpoint")
        temp_h = ""
        if isinstance(tset, Mapping) and tset.get("value") is not None:
            u_t = "°C" if str(tset.get("unit") or "C").lower().startswith("c") else "°F"
            temp_h = f"SET TEMP: {_esc(tset['value'])}{u_t}"

        if wide:
            segs = [eid_h]
            if sz_tp:
                segs.append(f"<span class='v6-nowrap'>{sz_tp}</span>")
            if seals_h:
                segs.append(" / ".join(seals_h))
            if qty_h:
                segs.append(qty_h)
            if vgm_s:
                segs.append(f"VGM: {_esc(vgm_s)}")
            if temp_h:
                segs.append(temp_h)
            return f"<div class='g-ctr-row'>{' / '.join(segs)}</div>"
        if slash_compact:
            # Compact `/`-delimited column entry matching Real 1 (Cordelia: `BEAU6440431 / 231449`)
            head_bits = [eid_h]
            if sz_tp:
                head_bits.append(f"<span class='v6-nowrap'>{sz_tp}</span>")
            lines = [" / ".join(head_bits)]
            if seals_h:
                lines.append(" / ".join(seals_h))
            tail_bits = [b for b in (qty_h, (f"VGM: {_esc(vgm_s)}" if vgm_s else ""), temp_h) if b]
            if tail_bits:
                lines.append(" / ".join(tail_bits))
            return f"<div class='g-ctr-blk'>{'<br/>'.join(lines)}</div>"
        # Put equipment ID on its own uncluttered line so monospace fonts never clip it horizontally!
        lines = [eid_h]
        if sz_tp:
            lines.append(f"<span class='v6-nowrap'>{sz_tp}</span>")
        if qty_h:
            lines.append(qty_h)
        lines.extend(seals_h)
        if vgm_s:
            lines.append(f"VGM: {_esc(vgm_s)}")
        if temp_h:
            lines.append(temp_h)
        return f"<div class='g-ctr-blk'>{'<br/>'.join(lines)}</div>"

    def _render_p0_alloc_strip_html(
        ctrs_p0: list[Mapping[str, Any]], *, body_pt: float, cap_pt: float
    ) -> str:
        """Render an authentic below-cargo horizontal container allocation strip (slash or sub-table)."""
        f_pt = min(7.6, max(5.6, body_pt * 0.92))
        c_pt = max(4.8, cap_pt * 0.92)
        if p0_alloc_style == "alloc_slash":
            hdr_lbl = rng.choice(
                (
                    "CONTAINER NO. / SIZE / SEAL / PACKAGES / WEIGHT",
                    "EQUIPMENT &amp; SEAL ALLOCATION DETAILS",
                    "CONTAINER DETAILS (ID / TYPE / SEAL)",
                )
            )
            rows_h = [
                _render_container_block(c, inline_seals=True, wide=True, on_rider=False)
                for c in ctrs_p0
            ]
            return (
                f"<div class='g-leaf g-alloc-strip' {FLOW_V6_FIT_MARKER} data-node='equipment_alloc_strip' "
                f"style='width:100%;height:100%;font-size:{f_pt:.2f}pt;line-height:1.14;padding:2px 4px;'>"
                f"<div class='g-alloc-hdr' style='font-size:{c_pt:.2f}pt;'>{hdr_lbl}</div>"
                f"<div class='g-val'>{''.join(rows_h)}</div></div>"
            )
        # Compact aligned horizontal sub-table matching Real 2 (M&J), Real 4 (NVO), Real 5 (Spirit)
        has_any_vgm = any(
            isinstance(c.get("verifiedGrossMass"), Mapping) and c["verifiedGrossMass"].get("value") is not None
            for c in ctrs_p0
        )
        has_any_temp = any(
            isinstance(c.get("temperatureSetpoint"), Mapping) and c["temperatureSetpoint"].get("value") is not None
            for c in ctrs_p0
        )
        has_any_qty = any(
            str(c.get("equipmentIdentifier") or "").strip() in split_qty_by_ctr for c in ctrs_p0
        )
        hdrs = ["CONTAINER NO. / SIZE", "SEAL NO."]
        if has_any_qty:
            hdrs.append("PACKAGES")
        if has_any_vgm:
            hdrs.append("VGM / WEIGHT")
        if has_any_temp:
            hdrs.append("SET TEMP")
        ths = "".join(f"<th style='font-size:{c_pt:.2f}pt;'>{h}</th>" for h in hdrs)
        trs: list[str] = []
        for c in ctrs_p0:
            eid_raw = str(c.get("equipmentIdentifier") or "").strip()
            sz_tp = surf.format_eq_size_type(c, on_rider=False)
            ctr_cell = (
                f"<strong class='v6-nowrap'>{_esc(eid_raw)}</strong> / <span class='v6-nowrap'>{_esc(sz_tp)}</span>"
                if sz_tp
                else f"<strong class='v6-nowrap'>{_esc(eid_raw)}</strong>"
            )
            sls = [
                surf.format_seal_html(sl, on_rider=False, in_dedicated_col=True)
                for sl in (c.get("seals") or [])
                if isinstance(sl, Mapping) and sl.get("sealNumber")
            ]
            tds = [f"<td>{ctr_cell}</td>", f"<td>{' / '.join(sls) if sls else '&nbsp;'}</td>"]
            if has_any_qty:
                q_c = split_qty_by_ctr.get(eid_raw)
                tds.append(f"<td>{f'{q_c} {_esc(primary_pkg_noun)}'.strip() if q_c is not None else '&nbsp;'}</td>")
            if has_any_vgm:
                vgm_s = surf.format_measure(c.get("verifiedGrossMass"))
                tds.append(f"<td class='g-num'>{_esc(vgm_s) if vgm_s else '&nbsp;'}</td>")
            if has_any_temp:
                tset = c.get("temperatureSetpoint")
                t_s = (
                    f"{_esc(tset['value'])}{'°C' if str(tset.get('unit') or 'C').lower().startswith('c') else '°F'}"
                    if (isinstance(tset, Mapping) and tset.get("value") is not None)
                    else "&nbsp;"
                )
                tds.append(f"<td>{t_s}</td>")
            trs.append(f"<tr>{''.join(tds)}</tr>")
        return (
            f"<div class='g-leaf g-alloc-strip' {FLOW_V6_FIT_MARKER} data-node='equipment_alloc_strip' "
            f"style='width:100%;height:100%;font-size:{f_pt:.2f}pt;line-height:1.12;padding:2px 4px;'>"
            f"<table class='g-alloc-tbl'><thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table></div>"
        )

    # Build HTML for every page
    page_w_mm = 210.0
    first_aspect = plan.pages[0].global_frame.aspect_ratio()
    page_h_mm = round(page_w_mm / max(0.60, min(0.84, first_aspect)), 1)
    total_pages = len(plan.pages)
    def _render_single_page(pg: GuillotinePageRecord) -> str:
        p_idx = pg.page_index
        gf = pg.global_frame
        hdr_scale = HEADER_SCALE_MIN + gf.header_scale_norm * (HEADER_SCALE_MAX - HEADER_SCALE_MIN)
        outer_bw = OUTER_BORDER_MIN + gf.outer_border_w_norm * (OUTER_BORDER_MAX - OUTER_BORDER_MIN)
        pg_ctrs = _ctrs_for_page(p_idx)
        pg_leaf_roles = {n.leaf_role for n in pg.nodes if n.node_kind == "leaf"}
        has_dedicated_ctr_col = "cargo_col_container" in pg_leaf_roles
        has_dedicated_seal_col = "cargo_col_seal" in pg_leaf_roles

        # Pre-index children per parent in sibling order
        children_by_p: dict[int, list[int]] = {}
        for idx, nd in enumerate(pg.nodes):
            if nd.parent_idx >= 0:
                children_by_p.setdefault(nd.parent_idx, []).append(idx)
        for ch_l in children_by_p.values():
            ch_l.sort(key=lambda ci: pg.nodes[ci].sibling_pos)

        def _cap_div(nd: GuillotineFlatNode, text: str) -> str:
            cap_pt = max(4.8, nd.caption_font_pt() * 0.92)
            pfx = (
                f"{_P0_BOX_NUMS[nd.leaf_role]}{num_cap_sep}"
                if (p_idx == 0 and chosen_theme.numbered_captions and nd.leaf_role in _P0_BOX_NUMS)
                else ""
            )
            return f"<div class='g-cap' style='font-size:{cap_pt:.2f}pt;'>{pfx}{text}</div>"

        kv_cls = "g-kv g-kv-compact" if compact_kv else "g-kv"

        def _leaf_inner(nd: GuillotineFlatNode) -> str:
            r = nd.leaf_role
            if r == "header_banner":
                cn = str(tr.get("carrierName") or "").strip()
                cc = str(tr.get("carrierCode") or "").strip()
                dt = doc_t_raw.replace("_", " ")
                st = (
                    "NON-NEGOTIABLE"
                    if (neg_raw == "non_negotiable" or dt == "SEA WAYBILL")
                    else rng.choice(("ORIGINAL", "COPY NON-NEGOTIABLE", "NEGOTIABLE"))
                )
                # Realistic large carrier banner scaling (`13-21pt` before autofit) matching Real-149 `dh_prev_abs_mean`
                t_em = min(2.08, max(1.42, hdr_scale * 1.18))
                align_c = " g-center" if nd.text_align() == "center" else ""
                title_txt = f"{_esc(cn)} ({_esc(cc)})" if (cn and cc) else (_esc(cn) if cn else _esc(dt))
                sub_html = f"<div class='g-sub{align_c}'>{_esc(dt)}</div>" if cn else ""
                return (
                    f"<div class='g-title-row{align_c}'>"
                    f"<span class='g-title' style='font-size:{t_em:.2f}em;'>{title_txt}</span>"
                    f"<span class='g-stamp'>{_esc(st)}</span></div>"
                    f"{sub_html}"
                    f"<div class='g-hq{align_c}'>{hq_a}{sep_dot}{hq_b}</div>"
                )
            if r == "bl_number":
                rows: list[str] = []
                bl_lbl = rng.choice(("BILL OF LADING NO.", "B/L NO.", "B/L NUMBER"))
                cap_pt = max(4.8, nd.caption_font_pt() * 0.92)
                if target.get("billOfLadingNumber"):
                    if nd.kv_inline:
                        rows.append(
                            f"<div class='{kv_cls}'><span class='g-cap-inl' style='font-size:{cap_pt:.2f}pt;'>{bl_lbl}</span>"
                            f"<strong class='v6-nowrap g-val-hi'>{_esc(target['billOfLadingNumber'])}</strong></div>"
                        )
                    else:
                        rows.append(
                            f"{_cap_div(nd, bl_lbl)}<div class='g-val-hi'><strong class='v6-nowrap'>{_esc(target['billOfLadingNumber'])}</strong></div>"
                        )
                if target.get("documentNumber"):
                    rows.append(
                        f"<div class='{kv_cls}'><span class='g-cap-inl' style='font-size:{cap_pt:.2f}pt;'>DOC NO.</span>"
                        f"<span class='v6-nowrap'>{_esc(target['documentNumber'])}</span></div>"
                    )
                # Ensure booking/master/original B/L always appear on Page 0 even if no separate booking cell exists!
                if p_idx == 0 and "booking_export_ref" not in p0_roles_present and not booking_rendered[0]:
                    booking_rendered[0] = True
                    if target.get("bookingNumber"):
                        rows.append(
                            f"<div class='{kv_cls}'><span class='g-cap-inl' style='font-size:{cap_pt:.2f}pt;'>BOOKING NO.</span>"
                            f"<strong class='v6-nowrap'>{_esc(target['bookingNumber'])}</strong></div>"
                        )
                    if target.get("masterBillOfLadingNumber"):
                        rows.append(
                            f"<div class='{kv_cls}'><span class='g-cap-inl' style='font-size:{cap_pt:.2f}pt;'>MASTER B/L</span>"
                            f"<span class='v6-nowrap'>{_esc(target['masterBillOfLadingNumber'])}</span></div>"
                        )
                    if target.get("originalBillOfLadingNumber"):
                        rows.append(
                            f"<div class='{kv_cls}'><span class='g-cap-inl' style='font-size:{cap_pt:.2f}pt;'>ORIGINAL B/L</span>"
                            f"<span class='v6-nowrap'>{_esc(target['originalBillOfLadingNumber'])}</span></div>"
                        )
                return "".join(rows) or _cap_div(nd, bl_lbl)
            if r == "booking_export_ref":
                booking_rendered[0] = True
                rows = []
                cap_pt = max(4.8, nd.caption_font_pt() * 0.92)
                if target.get("bookingNumber"):
                    rows.append(
                        f"<div class='{kv_cls}'><span class='g-cap-inl' style='font-size:{cap_pt:.2f}pt;'>BOOKING NO.</span>"
                        f"<strong class='v6-nowrap'>{_esc(target['bookingNumber'])}</strong></div>"
                    )
                if target.get("masterBillOfLadingNumber"):
                    rows.append(
                        f"<div class='{kv_cls}'><span class='g-cap-inl' style='font-size:{cap_pt:.2f}pt;'>MASTER B/L</span>"
                        f"<span class='v6-nowrap'>{_esc(target['masterBillOfLadingNumber'])}</span></div>"
                    )
                if target.get("originalBillOfLadingNumber"):
                    rows.append(
                        f"<div class='{kv_cls}'><span class='g-cap-inl' style='font-size:{cap_pt:.2f}pt;'>ORIGINAL B/L</span>"
                        f"<span class='v6-nowrap'>{_esc(target['originalBillOfLadingNumber'])}</span></div>"
                    )
                if not rows:
                    rows.append(
                        f"{_cap_div(nd, 'EXPORT REFERENCES')}<div class='g-val'>REF. AS PER BOOKING CONFIRMATION</div>"
                    )
                return "".join(rows)
            if r == "shipper":
                return f"{_cap_div(nd, rng.choice(_PARTY_CAPS['shipper']))}<div class='g-val'>{_party_body('shipper', pts.get('shipper'), ids_in_box)}</div>"
            if r == "consignee":
                cng_obj = pts.get("consignee")
                cng_body = _party_body("consignee", cng_obj, ids_in_box)
                if neg_raw == "negotiable":
                    cng_nm_u = str(cng_obj.get("name") or "").upper() if isinstance(cng_obj, Mapping) else ""
                    if not cng_body:
                        cng_body = "<strong>TO ORDER</strong>"
                    elif "ORDER" not in cng_nm_u:
                        to_pref = rng.choice(("TO ORDER OF", "TO THE ORDER OF"))
                        if rng.random() < 0.50:
                            cng_body = f"<strong>{to_pref}</strong> " + cng_body
                        else:
                            cng_body = f"<strong>{to_pref}</strong><br/>" + cng_body
                return f"{_cap_div(nd, rng.choice(_PARTY_CAPS['consignee']))}<div class='g-val'>{cng_body or '&nbsp;'}</div>"
            if r == "notify":
                notifies = [p for p in (pts.get("notifyParties") or []) if isinstance(p, Mapping)]
                if not notifies:
                    return f"{_cap_div(nd, rng.choice(_PARTY_CAPS['notify']))}<div class='g-val'>&nbsp;</div>"
                bits = [
                    "SAME AS CONSIGNEE" if (np_o.get("sameAs") and not np_o.get("name")) else _party_body("notify", np_o, ids_in_box)
                    for np_o in notifies
                ]
                return f"{_cap_div(nd, rng.choice(_PARTY_CAPS['notify']))}<div class='g-val'>{'<br/>'.join(bits)}</div>"
            if r == "delivery_agent":
                da_rendered[0] = True
                da = pts.get("deliveryAgent")
                if da:
                    return f"{_cap_div(nd, rng.choice(_PARTY_CAPS['delivery_agent']))}<div class='g-val'>{_party_body('deliveryAgent', da, True)}</div>"
                return f"{_cap_div(nd, rng.choice(_PARTY_CAPS['delivery_agent']))}<div class='g-val'>&nbsp;</div>"
            if r == "forwarding_agent":
                fa_rendered[0] = True
                fa = pts.get("forwardingAgent")
                if fa:
                    return f"{_cap_div(nd, rng.choice(_PARTY_CAPS['forwarding_agent']))}<div class='g-val'>{_party_body('forwardingAgent', fa, True)}</div>"
                return f"{_cap_div(nd, rng.choice(_PARTY_CAPS['forwarding_agent']))}<div class='g-val'>&nbsp;</div>"
            if r == "consolidator":
                consolidator_rendered[0] = True
                cs = pts.get("consolidator")
                return f"{_cap_div(nd, rng.choice(_PARTY_CAPS['consolidator']))}<div class='g-val'>{_party_body('consolidator', cs, True)}</div>"
            if r == "export_refs_aux":
                # Guarantee forwardingAgent or consolidator never gets dropped if absent from template!
                if pts.get("forwardingAgent") and not fa_rendered[0]:
                    fa_rendered[0] = True
                    return f"{_cap_div(nd, rng.choice(_PARTY_CAPS['forwarding_agent']))}<div class='g-val'>{_party_body('forwardingAgent', pts.get('forwardingAgent'), True)}</div>"
                if pts.get("consolidator") and not consolidator_rendered[0]:
                    consolidator_rendered[0] = True
                    return f"{_cap_div(nd, rng.choice(_PARTY_CAPS['consolidator']))}<div class='g-val'>{_party_body('consolidator', pts.get('consolidator'), True)}</div>"
                cl = _next_legal(1)[0]
                body_s = str(cl["body"])
                if len(body_s) > 175:
                    cut = body_s.rfind(".", 80, 185)
                    body_s = body_s[: cut + 1] if cut > 0 else body_s[:175].rsplit(" ", 1)[0] + "."
                return f"{_cap_div(nd, 'EXPORT REFERENCES / INSTRUCTIONS')}<div class='g-legal'>{_esc(body_s)}</div>"
            if r == "carrier_notice_aux":
                if pts.get("deliveryAgent") and not da_rendered[0]:
                    da_rendered[0] = True
                    return f"{_cap_div(nd, rng.choice(_PARTY_CAPS['delivery_agent']))}<div class='g-val'>{_party_body('deliveryAgent', pts.get('deliveryAgent'), True)}</div>"
                if pts.get("consolidator") and not consolidator_rendered[0]:
                    consolidator_rendered[0] = True
                    return f"{_cap_div(nd, rng.choice(_PARTY_CAPS['consolidator']))}<div class='g-val'>{_party_body('consolidator', pts.get('consolidator'), True)}</div>"
                disc = compose_particulars_disclaimer(rng, has_containers=has_ctrs)
                return f"{_cap_div(nd, 'CARRIER RECEIPT &amp; NOTICE')}<div class='g-legal'>{_esc(disc)}</div>"
            if r == "pre_carriage":
                return f"{_cap_div(nd, 'PRE-CARRIAGE BY')}<div class='g-val'>&nbsp;</div>"
            if r == "place_of_receipt":
                return f"{_cap_div(nd, 'PLACE OF RECEIPT')}<div class='g-val'>{_esc(surf.format_location(rt.get('placeOfReceipt')))}</div>"
            if r == "vessel_voyage":
                v_bits = [str(x) for x in (tr.get("vesselName"), tr.get("voyageNumber")) if x]
                imo = f" / IMO {tr['vesselImoNumber']}" if tr.get("vesselImoNumber") else ""
                extra_v: list[str] = []
                if p_idx == 0 and "port_of_loading" not in p0_roles_present and rt.get("portOfLoading"):
                    extra_v.append(f"<span class='g-k'>POL:</span> {_esc(surf.format_location(rt.get('portOfLoading')))}")
                if p_idx == 0 and "port_of_discharge" not in p0_roles_present and rt.get("portOfDischarge"):
                    extra_v.append(f"<span class='g-k'>POD:</span> {_esc(surf.format_location(rt.get('portOfDischarge')))}")
                if p_idx == 0 and "service_mode_aux" not in p0_roles_present and isinstance(target.get("serviceMode"), Mapping):
                    sm = target["serviceMode"]
                    sm_txt = " / ".join(str(sm[k]).replace("_", "/") for k in ("loadMode", "movementType") if sm.get(k))
                    if sm_txt:
                        extra_v.append(f"<span class='g-k'>SERVICE:</span> {_esc(sm_txt)}")
                if p_idx == 0 and "transshipment_aux" not in p0_roles_present and rt.get("transshipmentPort"):
                    ts_s = surf.format_location(rt.get("transshipmentPort"))
                    if ts_s:
                        extra_v.append(f"<span class='g-k'>TRANSSHIPMENT:</span> {_esc(ts_s)}")
                sub_v = ("<br/>" + "<br/>".join(extra_v)) if extra_v else ""
                return f"{_cap_div(nd, rng.choice(('OCEAN VESSEL / VOYAGE NO.', 'VESSEL AND VOYAGE')))}<div class='g-val'><strong>{_esc(' '.join(v_bits))}{_esc(imo)}</strong>{sub_v}</div>"
            if r == "port_of_loading":
                extra_l_bits: list[str] = []
                if p_idx == 0 and "vessel_voyage" not in p0_roles_present:
                    v_bits = [str(x) for x in (tr.get("vesselName"), tr.get("voyageNumber")) if x]
                    if v_bits:
                        imo = f" / IMO {tr['vesselImoNumber']}" if tr.get("vesselImoNumber") else ""
                        extra_l_bits.append(f"<span class='g-k'>VESSEL:</span> {_esc(' '.join(v_bits))}{_esc(imo)}")
                if p_idx == 0 and "place_of_receipt" not in p0_roles_present and rt.get("placeOfReceipt"):
                    por_s = surf.format_location(rt.get("placeOfReceipt"))
                    if por_s:
                        extra_l_bits.append(f"<span class='g-k'>RECEIPT:</span> {_esc(por_s)}")
                extra_l = ("<br/>" + "<br/>".join(extra_l_bits)) if extra_l_bits else ""
                return f"{_cap_div(nd, 'PORT OF LOADING')}<div class='g-val'><strong>{_esc(surf.format_location(rt.get('portOfLoading')))}</strong>{extra_l}</div>"
            if r == "port_of_discharge":
                extra_d: list[str] = []
                if p_idx == 0 and "place_of_delivery" not in p0_roles_present and rt.get("placeOfDelivery"):
                    pod_d = surf.format_location(rt.get("placeOfDelivery"))
                    if pod_d:
                        extra_d.append(f"<span class='g-k'>DELIVERY:</span> {_esc(pod_d)}")
                if p_idx == 0 and "place_of_delivery" not in p0_roles_present and "final_destination_aux" not in p0_roles_present and rt.get("finalDestination"):
                    fd_s = surf.format_location(rt.get("finalDestination"))
                    if fd_s:
                        extra_d.append(f"<span class='g-k'>FINAL DEST:</span> {_esc(fd_s)}")
                sub_d = ("<br/>" + "<br/>".join(extra_d)) if extra_d else ""
                return f"{_cap_div(nd, 'PORT OF DISCHARGE')}<div class='g-val'><strong>{_esc(surf.format_location(rt.get('portOfDischarge')))}</strong>{sub_d}</div>"
            if r == "place_of_delivery":
                extra_pd = ""
                if p_idx == 0 and "final_destination_aux" not in p0_roles_present and rt.get("finalDestination"):
                    fd_s = surf.format_location(rt.get("finalDestination"))
                    if fd_s:
                        extra_pd = f"<br/><span class='g-k'>FINAL DEST:</span> {_esc(fd_s)}"
                return f"{_cap_div(nd, 'PLACE OF DELIVERY')}<div class='g-val'>{_esc(surf.format_location(rt.get('placeOfDelivery')))}{extra_pd}</div>"
            if r == "final_destination_aux":
                return f"{_cap_div(nd, 'FINAL DESTINATION (FOR MERCHANT REF.)')}<div class='g-val'>{_esc(surf.format_location(rt.get('finalDestination')))}</div>"
            if r == "service_mode_aux":
                sm = target.get("serviceMode")
                sm_txt = (
                    " / ".join(str(sm[k]).replace("_", "/") for k in ("loadMode", "movementType") if sm.get(k))
                    if isinstance(sm, Mapping)
                    else ""
                )
                return f"{_cap_div(nd, 'TYPE OF MOVEMENT / SERVICE')}<div class='g-val'>{_esc(sm_txt)}</div>"
            if r == "transshipment_aux":
                return f"{_cap_div(nd, 'TRANSSHIPMENT / ONWARD ROUTING')}<div class='g-val'>{_esc(surf.format_location(rt.get('transshipmentPort')))}</div>"

            # --- CARGO & RIDER TABLE COLUMNS (First-class Guillotine HStack Leaves!) ---
            if r.startswith("cargo_col_"):
                raw_hdrs = _CARGO_COL_HDRS.get(r, ("PARTICULARS",))
                if not has_ctrs:
                    safe_hdrs = tuple(
                        h
                        for h in raw_hdrs
                        if not any(w in h.upper() for w in ("CONTAINER", "EQUIPMENT", "SEAL"))
                    )
                    raw_hdrs = safe_hdrs or ("MARKS &amp; NOS.",)
                hdr_txt = rng.choice(raw_hdrs)
                th_html = f"<div class='g-col-th' style='font-size:{max(4.8, nd.caption_font_pt() * 0.92):.2f}pt;'>{hdr_txt}</div>"
                body_parts: list[str] = []
                has_pkg_col = "cargo_col_packages" in pg_leaf_roles
                has_wt_col = "cargo_col_weight" in pg_leaf_roles
                has_vol_col = "cargo_col_measurement" in pg_leaf_roles
                has_marks_col = "cargo_col_marks" in pg_leaf_roles
                ctrs_in_below_strip = (p_idx == 0) and p0_alloc_strip_active
                use_col_slash = (p_idx == 0) and (p0_alloc_style == "col_slash")
                if r == "cargo_col_container":
                    if ctrs_in_below_strip:
                        body_parts.append("<div class='g-legal'>SEE SCHEDULE BELOW</div>")
                    else:
                        for c in pg_ctrs:
                            body_parts.append(
                                _render_container_block(
                                    c,
                                    inline_seals=(not has_dedicated_seal_col),
                                    wide=False,
                                    include_qty=(p_idx == 0 or not has_pkg_col),
                                    include_vgm=(p_idx == 0 or not has_wt_col),
                                    on_rider=(p_idx > 0),
                                    slash_compact=use_col_slash,
                                )
                            )
                    if p_idx == 0 and not has_marks_col:
                        for g in goods:
                            for m in g.get("marksAndNumbers") or []:
                                if str(m).strip():
                                    body_parts.append(f"<div class='v6-mk'>{_esc(m)}</div>")
                elif r == "cargo_col_seal":
                    if ctrs_in_below_strip:
                        body_parts.append("<div class='g-legal'>AS BELOW</div>")
                    else:
                        for c in pg_ctrs:
                            sls = [
                                surf.format_seal_html(sl, on_rider=(p_idx > 0), in_dedicated_col=True)
                                for sl in (c.get("seals") or [])
                                if isinstance(sl, Mapping) and sl.get("sealNumber")
                            ]
                            body_parts.append(f"<div class='g-ctr-blk'>{'<br/>'.join(sls) if sls else '&nbsp;'}</div>")
                elif r == "cargo_col_marks":
                    if (not has_dedicated_ctr_col) and (not ctrs_in_below_strip):
                        for c in pg_ctrs:
                            body_parts.append(
                                _render_container_block(
                                    c,
                                    inline_seals=(not has_dedicated_seal_col),
                                    wide=False,
                                    include_qty=(p_idx == 0 or not has_pkg_col),
                                    include_vgm=(p_idx == 0 or not has_wt_col),
                                    on_rider=(p_idx > 0),
                                    slash_compact=use_col_slash,
                                )
                            )
                    if p_idx == 0:
                        for g in goods:
                            for m in g.get("marksAndNumbers") or []:
                                if str(m).strip():
                                    body_parts.append(f"<div class='v6-mk'>{_esc(m)}</div>")
                        if ctrs_in_below_strip and not body_parts:
                            body_parts.append("<div class='g-legal'>N/M</div>")
                elif r == "cargo_col_packages":
                    if p_idx == 0:
                        body_parts.append("<br/>".join(pkg_lines_all))
                    else:
                        for c in pg_ctrs:
                            q_c = split_qty_by_ctr.get(str(c.get("equipmentIdentifier") or "").strip())
                            body_parts.append(f"<div class='g-ctr-blk'>{q_c} {_esc(primary_pkg_noun)}</div>" if q_c is not None else "<div class='g-ctr-blk'>&nbsp;</div>")
                elif r == "cargo_col_description":
                    if p_idx == 0:
                        d_lines: list[str] = []
                        has_any_marks = any(bool(g.get("marksAndNumbers")) for g in goods)
                        # Guarantee zero silent drops if an unseen ceiling/TATR table lacked marks/pkgs/weight/vol/container cols
                        if pg_ctrs and (not ctrs_in_below_strip) and (not has_dedicated_ctr_col) and (not has_marks_col):
                            for c in pg_ctrs:
                                d_lines.append(_render_container_block(c, inline_seals=(not has_dedicated_seal_col), wide=True))
                        if (not has_marks_col) and (not has_dedicated_ctr_col):
                            for g in goods:
                                for m in g.get("marksAndNumbers") or []:
                                    if str(m).strip():
                                        d_lines.append(f"MARKS: {_esc(m)}")
                        if not has_pkg_col and pkg_lines_all:
                            d_lines.append(f"PACKAGES: {', '.join(pkg_lines_all)}")
                        if not has_wt_col and wt_lines_all:
                            d_lines.append(f"WEIGHT: {', '.join(wt_lines_all)}")
                        if not has_vol_col and not has_wt_col and vol_lines_all:
                            d_lines.append(f"MEASUREMENT: {', '.join(vol_lines_all)}")
                        for g in goods:
                            if g.get("description"):
                                d_lines.append(_esc(g["description"]))
                            hs_list = [
                                str(h).strip()
                                for h in (g.get("harmonizedSystemCodes") or g.get("hsCodes") or [])
                                if str(h).strip()
                            ]
                            if hs_list:
                                fmt_codes = [
                                    f"<span class='v6-nowrap'>{_esc(surf.format_hs_code(h))}</span>"
                                    for h in hs_list
                                ]
                                if len(fmt_codes) == 1 or surf.hs_inline_multi:
                                    d_lines.append(f"{_esc(surf.hs_lbl)} {', '.join(fmt_codes)}")
                                else:
                                    d_lines.extend(f"{_esc(surf.hs_lbl)} {fc}" for fc in fmt_codes)
                            orig = g.get("origin")
                            if isinstance(orig, Mapping) and (orig.get("name") or orig.get("identifier")):
                                d_lines.append(f"ORIGIN: {_esc(orig.get('name') or orig.get('identifier'))}")
                            dg_raw = g.get("dangerousGoods")
                            dg_items = (
                                [dg_raw]
                                if isinstance(dg_raw, Mapping)
                                else ([d for d in dg_raw if isinstance(d, Mapping)] if isinstance(dg_raw, list) else [])
                            )
                            _pg_map = {"HIGH_DANGER": "I", "MEDIUM_DANGER": "II", "LOW_DANGER": "III"}
                            for dg in dg_items:
                                dg_bits: list[str] = []
                                if dg.get("unNumber"):
                                    dg_bits.append(f"UN {dg['unNumber']}")
                                hc = dg.get("hazardClass") or V30_DG_HC_MAP.get(str(dg.get("hazardCategory") or ""), "")
                                if hc:
                                    dg_bits.append(f"IMDG CLASS {hc}")
                                sub_hcs = [
                                    V30_DG_HC_MAP.get(str(sh), str(sh))
                                    for sh in (dg.get("subsidiaryHazardCategories") or [])
                                    if sh
                                ]
                                if sub_hcs:
                                    dg_bits.append(f"SUB RISK {', '.join(sub_hcs)}")
                                pg_val = dg.get("packingGroup") or _pg_map.get(str(dg.get("packingGroupCategory") or ""), "")
                                if pg_val:
                                    dg_bits.append(f"PG {pg_val}")
                                fp = dg.get("flashPoint")
                                if isinstance(fp, Mapping) and fp.get("value") is not None:
                                    u_fp = "C" if str(fp.get("unit") or "").lower().startswith("c") else "F"
                                    dg_bits.append(f"FLASH POINT {fp['value']} DEG {u_fp}")
                                if dg_bits:
                                    d_lines.append(_esc("DANGEROUS GOODS: " + " / ".join(dg_bits)))
                            for hi in g.get("handlingInstructions") or []:
                                d_lines.append(_esc(hi))
                        if ids_in_cargo and cargo_id_lines and not emitted_cargo_ids[0]:
                            d_lines.extend(cargo_id_lines)
                            emitted_cargo_ids[0] = True
                        if (not has_any_marks) and rng.random() < 0.16:
                            inv_n = f"{rng.choice(('PI', 'INV', 'LC'))}{rng.randint(100400, 999899)}"
                            pod_u = str((rt.get("portOfDischarge") or {}).get("name") or "PORT").upper()
                            d_lines.append(
                                _esc(
                                    rng.choice(
                                        (
                                            f"AS PER PROFORMA INVOICE NO. {inv_n}",
                                            f"INCOTERMS 2020: CIF {pod_u}",
                                            f"DOCUMENTARY CREDIT NUMBER {inv_n}-XL",
                                        )
                                    )
                                )
                            )
                        if rider_page_idxs:
                            d_lines.append(
                                _esc(
                                    rng.choice(
                                        (
                                            "CONTAINER DETAILS CONTINUED ON ATTACHED RIDER SHEET",
                                            "FULL EQUIPMENT SCHEDULE ATTACHED ON FOLLOWING PAGE(S)",
                                            "SEE CONTINUATION SHEET FOR COMPLETE CONTAINER LIST",
                                        )
                                    )
                                )
                            )
                        d_lines.append(
                            f"<div class='g-legal' style='margin-top:4px;'>{_esc(compose_particulars_disclaimer(rng, has_containers=has_ctrs))}</div>"
                        )
                        body_parts.append("<br/>".join(d_lines))
                    else:
                        # Continuation rider description column: repeat short cargo summary cleanly
                        g_desc = str(goods[0].get("description") or "SHIPPER'S LOAD, STOW AND COUNT") if goods else ""
                        body_parts.append(f"<div class='g-legal'>{_esc(g_desc[:140])}</div>")
                        if pg_ctrs and (not has_dedicated_ctr_col) and (not has_marks_col):
                            for c in pg_ctrs:
                                body_parts.append(
                                    _render_container_block(
                                        c,
                                        inline_seals=(not has_dedicated_seal_col),
                                        wide=True,
                                        include_qty=(not has_pkg_col),
                                        include_vgm=(not has_wt_col),
                                        on_rider=True,
                                    )
                                )
                elif r == "cargo_col_weight":
                    if p_idx == 0:
                        wt_out = list(wt_lines_all)
                        if not has_vol_col and vol_lines_all:
                            wt_out.extend(f"VOL: {v}" for v in vol_lines_all)
                        body_parts.append("<br/>".join(wt_out))
                    else:
                        for c in pg_ctrs:
                            vgm_s = surf.format_measure(c.get("verifiedGrossMass"))
                            body_parts.append(f"<div class='g-ctr-blk'>{_esc(vgm_s) if vgm_s else '&nbsp;'}</div>")
                elif r == "cargo_col_measurement":
                    if p_idx == 0:
                        body_parts.append("<br/>".join(vol_lines_all))
                    else:
                        body_parts.append("&nbsp;")
                else:
                    # `cargo_col_other` — authentic non-target tariff/customs reference or container column
                    if not has_dedicated_ctr_col and pg_ctrs and p_idx > 0:
                        for c in pg_ctrs:
                            body_parts.append(_render_container_block(c, inline_seals=True, wide=False, on_rider=True))
                    else:
                        body_parts.append("<div class='g-legal'>SHIPPER'S LOAD &amp; COUNT</div>")
                return f"{th_html}<div class='g-col-td'>{''.join(body_parts)}</div>"

            if r == "cargo_totals_bar":
                tot_ctr = f"TOTAL: {len(ctrs)} CONTAINER(S)" if ctrs else "TOTAL PARTICULARS AS DECLARED"
                # Only emit package/weight/volume totals when exact (1 goods item or consistent sum) — never contradict!
                tot_pkg = pkg_lines_all[0] if len(pkg_lines_all) == 1 else ""
                tot_wt = wt_lines_all[0] if (len(goods) == 1 and wt_lines_all) else ""
                tot_vol = vol_lines_all[0] if (len(goods) == 1 and vol_lines_all) else ""
                spans = [f"<span><strong>{_esc(tot_ctr)}</strong></span>"]
                if tot_pkg:
                    spans.append(f"<span>SAY TOTAL: <strong>{tot_pkg}</strong></span>")
                if tot_wt:
                    spans.append(f"<span><strong>{tot_wt}</strong></span>")
                if tot_vol:
                    spans.append(f"<span><strong>{tot_vol}</strong></span>")
                tot_cls = "g-tot-bar g-tot-compact" if compact_tot else "g-tot-bar"
                return f"<div class='{tot_cls}'>{''.join(spans)}</div>"
            if r == "freight_table_band":
                arr_u = str(frt.get("paymentArrangement") or "").strip().upper()
                frt_pool = [
                    f
                    for f in PROCEDURAL_FREIGHT_CHARGE_ITEMS
                    if has_ctrs
                    or (
                        str(f.get("basis") or "").upper() != "CNTR"
                        and not any(
                            kw in str(f.get("description") or "").upper()
                            for kw in ("CONTAINER", "CNTR", "FCL", "SEAL", "VGM", "EMPTY EQUIPMENT")
                        )
                    )
                ]
                # Prevent conflicting `(LCL)` + `(FCL)` charge lines on the same bill
                sm_obj = target.get("serviceMode") or {}
                lm_u = str(sm_obj.get("loadMode") or "").upper() if isinstance(sm_obj, Mapping) else ""
                forbid_kw = "(FCL)" if "LESS" in lm_u or "LCL" in lm_u else ("(LCL)" if has_ctrs else "")
                if forbid_kw:
                    frt_pool = [f for f in frt_pool if forbid_kw not in str(f.get("description") or "").upper()] or frt_pool
                frt_style = rng.choices(("mid_4col", "full_5col", "full_6col"), weights=(0.25, 0.30, 0.45), k=1)[0]
                n_rows_f = rng.choice((2, 3))
                chosen = rng.sample(frt_pool or list(PROCEDURAL_FREIGHT_CHARGE_ITEMS), k=n_rows_f)
                if frt_style == "mid_4col":
                    rows_h = ["<tr><th style='width:42%;'>CHARGES DESCRIPTION</th><th>BASIS</th><th class='g-num'>PREPAID</th><th class='g-num'>COLLECT</th></tr>"]
                    for idx_f, fi in enumerate(chosen):
                        pp = "FREIGHT PREPAID" if (idx_f == 0 and arr_u == "PREPAID") else ""
                        cc_s = "FREIGHT COLLECT" if (idx_f == 0 and arr_u == "COLLECT") else ""
                        rows_h.append(f"<tr><td>{_esc(fi['description'])}</td><td>{_esc(fi['basis'])}</td><td class='g-num'>{pp}</td><td class='g-num'>{cc_s}</td></tr>")
                elif frt_style == "full_5col":
                    rows_h = ["<tr><th style='width:36%;'>FREIGHT &amp; CHARGES</th><th>RATE</th><th>PER</th><th class='g-num'>PREPAID</th><th class='g-num'>COLLECT</th></tr>"]
                    for idx_f, fi in enumerate(chosen):
                        pp = "FREIGHT PREPAID" if (idx_f == 0 and arr_u == "PREPAID") else ""
                        cc_s = "FREIGHT COLLECT" if (idx_f == 0 and arr_u == "COLLECT") else ""
                        rows_h.append(f"<tr><td>{_esc(fi['description'])}</td><td>AS ARRANGED</td><td>{_esc(fi['basis'])}</td><td class='g-num'>{pp}</td><td class='g-num'>{cc_s}</td></tr>")
                else:
                    rows_h = [
                        "<tr><th>FREIGHT &amp; CHARGES</th><th>REVENUE TONS</th><th>RATE</th><th>PER</th><th class='g-num'>PREPAID</th><th class='g-num'>COLLECT</th></tr>"
                    ]
                    for idx_f, fi in enumerate(chosen):
                        pp = "FREIGHT PREPAID" if (idx_f == 0 and arr_u == "PREPAID") else ""
                        cc_s = "FREIGHT COLLECT" if (idx_f == 0 and arr_u == "COLLECT") else ""
                        rows_h.append(
                            f"<tr><td>{_esc(fi['description'])}</td><td>&nbsp;</td><td>AS ARRANGED</td>"
                            f"<td>{_esc(fi['basis'])}</td><td class='g-num'>{pp}</td><td class='g-num'>{cc_s}</td></tr>"
                        )
                return f"<table class='g-frt-tbl'>{''.join(rows_h)}</table>"
            if r == "freight_payable_at":
                pp_s = surf.format_location(frt.get("paymentPlace"))
                return f"{_cap_div(nd, 'FREIGHT PAYABLE AT')}<div class='g-val'><strong>{_esc(pp_s)}</strong></div>"
            if r == "freight_terms_cell":
                freight_terms_rendered[0] = True
                arr_u = str(frt.get("paymentArrangement") or "").strip().upper()
                return f"{_cap_div(nd, 'FREIGHT TERMS')}<div class='g-val'><strong>{('FREIGHT ' + _esc(arr_u)) if arr_u else ''}</strong></div>"
            if r == "place_of_issue":
                return f"{_cap_div(nd, 'PLACE OF ISSUE')}<div class='g-val'><strong>{_esc(surf.format_location(target.get('placeOfIssue')))}</strong></div>"
            if r == "date_of_issue":
                dates_rendered[0] = True
                return f"{_cap_div(nd, 'DATE OF ISSUE')}<div class='g-val'><strong class='v6-nowrap'>{_esc(target.get('issueDate'))}</strong></div>"
            if r == "shipped_on_board":
                return f"{_cap_div(nd, 'SHIPPED ON BOARD DATE')}<div class='g-val'><span class='v6-nowrap'>{_esc(target.get('shippedOnBoardDate'))}</span></div>"
            if r == "num_originals":
                no_s = str(num_orig_raw) if num_orig_raw is not None else ""
                return f"{_cap_div(nd, 'NO. OF ORIGINAL B/LS')}<div class='g-val'><strong>{_esc(no_s)}</strong></div>"
            if r == "place_and_date_combined":
                dates_rendered[0] = True
                rows = []
                poi = surf.format_location(target.get("placeOfIssue"))
                if poi:
                    rows.append(f"<span class='g-k'>PLACE OF ISSUE:</span> {_esc(poi)}")
                if target.get("issueDate"):
                    rows.append(f"<span class='g-k'>DATE OF ISSUE:</span> <span class='v6-nowrap'>{_esc(target['issueDate'])}</span>")
                if target.get("shippedOnBoardDate"):
                    rows.append(f"<span class='g-k'>SHIPPED ON BOARD:</span> <span class='v6-nowrap'>{_esc(target['shippedOnBoardDate'])}</span>")
                if num_orig_raw is not None and str(num_orig_raw).strip() != "":
                    rows.append(f"<span class='g-k'>NO. OF ORIGINALS:</span> {_esc(num_orig_raw)}")
                return f"{_cap_div(nd, 'PLACE AND DATE OF ISSUE')}<div class='g-val'>{'<br/>'.join(rows)}</div>"
            if r == "witness_legal_footer":
                extra_p: list[str] = []
                if p_idx == 0 and pts.get("deliveryAgent") and not da_rendered[0]:
                    da_rendered[0] = True
                    extra_p.append(f"<div class='g-val'><span class='g-k'>DELIVERY AGENT:</span> {_party_body('deliveryAgent', pts.get('deliveryAgent'), True)}</div>")
                if p_idx == 0 and pts.get("forwardingAgent") and not fa_rendered[0]:
                    fa_rendered[0] = True
                    extra_p.append(f"<div class='g-val'><span class='g-k'>FORWARDING AGENT:</span> {_party_body('forwardingAgent', pts.get('forwardingAgent'), True)}</div>")
                if p_idx == 0 and pts.get("consolidator") and not consolidator_rendered[0]:
                    consolidator_rendered[0] = True
                    extra_p.append(f"<div class='g-val'><span class='g-k'>CONSOLIDATOR:</span> {_party_body('consolidator', pts.get('consolidator'), True)}</div>")
                wit = compose_witness_clause(
                    rng,
                    doc_type=doc_t_raw,
                    neg=neg_raw,
                    num_orig=num_orig_raw if isinstance(num_orig_raw, int) else None,
                    has_containers=has_ctrs,
                )
                return f"{''.join(extra_p)}<div class='g-legal'>{_esc(wit)}</div>"
            if r == "signature_stamp":
                cn = str(tr.get("carrierName") or "").strip()
                sig = f"SIGNED FOR AND ON BEHALF OF {_esc(cn)}" if cn else "SIGNED FOR THE CARRIER / AS AGENT"
                return f"{_cap_div(nd, 'SIGNED FOR THE CARRIER')}<div class='g-sig'><strong>{sig}</strong></div>"
            if r == "bottom_terms_bar":
                cl_pair = _next_legal(2)
                txt_l = " ".join(f"{c['heading']} {c['body']}" for c in cl_pair)[:320]
                bl_s = str(target.get("billOfLadingNumber") or "")
                return (
                    f"<div class='g-bot-bar'><span class='g-bot-txt'>{_esc(txt_l)}</span>"
                    f"<span class='g-pg-code'>{_esc(form_rev)}{sep_dot}B/L {_esc(bl_s)}{sep_dot}PAGE {p_idx + 1} OF {total_pages}</span></div>"
                )
            # --- CONTINUATION PAGE ROLES ---
            if r == "cont_header_banner":
                cn = str(tr.get("carrierName") or "").strip()
                kind_lbl = (
                    "TERMS AND CONDITIONS OF CARRIAGE"
                    if pg.page_archetype == "legal_terms"
                    else "ATTACHED RIDER / CONTINUATION SHEET"
                )
                hdr_line = f"{_esc(cn)}{sep_dash}{kind_lbl}" if cn else kind_lbl
                return (
                    f"<div class='g-title' style='font-size:1.14em;'>{hdr_line}</div>"
                    f"<div class='g-hq'>PAGE {p_idx + 1} OF {total_pages}{sep_dot}{_esc(form_rev)}</div>"
                )
            if r == "cont_rider_inline":
                g_desc = str(goods[0].get("description") or "") if goods else ""
                intro_h = (
                    f"<div class='g-legal' style='margin-bottom:5px;'>"
                    f"<strong>VESSEL / VOYAGE:</strong> {_esc(tr.get('vesselName') or '')} {_esc(tr.get('voyageNumber') or '')} &nbsp;|&nbsp; "
                    f"<strong>POL:</strong> {_esc(surf.format_location(rt.get('portOfLoading')))} &nbsp;|&nbsp; "
                    f"<strong>POD:</strong> {_esc(surf.format_location(rt.get('portOfDischarge')))}"
                    f"{('<br/><strong>CARGO SUMMARY:</strong> ' + _esc(g_desc[:180])) if g_desc else ''}"
                    f"</div>"
                )
                blocks = [
                    _render_container_block(c, inline_seals=True, wide=True, on_rider=True) for c in pg_ctrs
                ]
                blocks.append(
                    f"<div class='g-legal' style='margin-top:6px;'>{_esc(compose_particulars_disclaimer(rng, has_containers=has_ctrs))}</div>"
                )
                return f"{_cap_div(nd, 'EQUIPMENT &amp; CARGO ALLOCATION SCHEDULE')}{intro_h}<div class='g-val'>{''.join(blocks)}</div>"
            if r == "cont_legal_col":
                # Fill ~85-92% of reverse-side T&C column height matching Real-149 `max_pg_kchars ~ 6.67`
                n_lcols = max(1, sum(1 for n in pg.nodes if n.leaf_role == "cont_legal_col"))
                n_cls = 25 if n_lcols <= 2 else 17
                cls_col = _next_legal(n_cls)
                block_hdr = (p_idx % 2 == 1)
                if block_hdr:
                    paras = [
                        f"<div class='g-tc-h'>{_esc(c['heading'])}</div><div class='g-tc-p'>{_esc(c['body'])}</div>"
                        for c in cls_col
                    ]
                else:
                    paras = [
                        f"<div class='g-tc-p'><strong>{_esc(c['heading'])}</strong> {_esc(c['body'])}</div>"
                        for c in cls_col
                    ]
                return "".join(paras)
            if r == "cont_footer_bar":
                bl_s = str(target.get("billOfLadingNumber") or "")
                return (
                    f"<div class='g-bot-bar'><span class='g-bot-txt'>ALL TERMS AND CONDITIONS OF THE BILL OF LADING APPLY HERETO.</span>"
                    f"<span class='g-pg-code'>B/L {_esc(bl_s)} | PAGE {p_idx + 1} OF {total_pages}</span></div>"
                )
            return ""

        def _emit_node(idx: int, is_root: bool = False) -> str:
            nd = pg.nodes[idx]
            if nd.node_kind == "leaf":
                px = nd.pad_x_px()
                py = nd.pad_y_px()
                pad_css = (
                    "padding:0;"
                    if (nd.leaf_role.startswith("cargo_col_") or nd.leaf_role == "freight_table_band")
                    else (
                        "padding:4px 10px;"
                        if nd.leaf_role == "cont_legal_col"
                        else f"padding:{py:.1f}px {px:.1f}px;"
                    )
                )
                if nd.border_style == "full_box":
                    b_css = f"box-shadow:inset 0 0 0 0.45px {chosen_theme.border_color};"
                elif nd.border_style == "top_bottom":
                    b_css = f"border-top:0.65px solid {chosen_theme.border_color};border-bottom:0.65px solid {chosen_theme.border_color};"
                elif nd.border_style == "left_rule":
                    b_css = f"border-left:0.8px solid {chosen_theme.border_color};"
                else:
                    b_css = ""
                f_pt = max(5.2, nd.body_font_pt())
                lh = nd.line_height()
                align = nd.text_align()
                return (
                    f"<div class='g-leaf' {FLOW_V6_FIT_MARKER} data-node='{nd.leaf_role}' "
                    f"style='width:100%;height:100%;font-size:{f_pt:.2f}pt;line-height:{lh:.2f};"
                    f"text-align:{align};{pad_css}{b_css}'>{_leaf_inner(nd)}</div>"
                )

            ch_idxs = children_by_p.get(idx, [])
            z_vals = [denormalize_log_weight(pg.nodes[ci].log_weight_norm) for ci in ch_idxs]
            ratios = log_weights_to_ratios(z_vals, min_ratio=0.025)

            # Row-synchronized HTML `<table>` for `rider_table` continuation bodies obeying the
            # EXACT Flow-predicted `<colgroup>` widths (eliminates vertical drift across columns!)
            if (
                p_idx > 0
                and pg.page_archetype == "rider_table"
                and nd.zone_type == "cont_body"
                and nd.node_kind == "hstack"
                and ch_idxs
                and all(pg.nodes[ci].leaf_role.startswith("cargo_col_") for ci in ch_idxs)
            ):
                col_nodes = [pg.nodes[ci] for ci in ch_idxs]
                col_roles = [cn.leaf_role for cn in col_nodes]
                r_has_seal = "cargo_col_seal" in col_roles
                r_has_pkg = "cargo_col_packages" in col_roles
                r_has_wt = "cargo_col_weight" in col_roles
                r_has_ctr = "cargo_col_container" in col_roles
                r_has_marks = "cargo_col_marks" in col_roles
                # Guarantee equipmentIdentifier ALWAYS has a column (fallback to col 0 if neither ctr nor marks)
                ctr_col_i = (
                    col_roles.index("cargo_col_container")
                    if r_has_ctr
                    else (col_roles.index("cargo_col_marks") if r_has_marks else 0)
                )
                colgroup_h = "".join(f"<col style='width:{frac * 100.0:.4f}%;'/>" for frac in ratios)
                ths_h: list[str] = []
                for ci_t, cn in enumerate(col_nodes):
                    raw_h = (
                        _CARGO_COL_HDRS["cargo_col_container"]
                        if (ci_t == ctr_col_i and not r_has_ctr and not r_has_marks)
                        else _CARGO_COL_HDRS.get(cn.leaf_role, ("PARTICULARS",))
                    )
                    ths_h.append(
                        f"<th style='font-size:{cn.caption_font_pt():.2f}pt;text-align:{cn.text_align()};'>{rng.choice(raw_h)}</th>"
                    )
                trs_h: list[str] = []
                g_short = str(goods[0].get("description") or "SHIPPER'S LOAD, STOW AND COUNT")[:95] if goods else ""
                for row_i, c in enumerate(pg_ctrs):
                    eid_raw = str(c.get("equipmentIdentifier") or "").strip()
                    sz_tp = _esc(surf.format_eq_size_type(c, on_rider=True))
                    q_c = split_qty_by_ctr.get(eid_raw)
                    sls = [
                        surf.format_seal_html(sl, on_rider=True, in_dedicated_col=True)
                        for sl in (c.get("seals") or [])
                        if isinstance(sl, Mapping) and sl.get("sealNumber")
                    ]
                    vgm_s = surf.format_measure(c.get("verifiedGrossMass"))
                    tset = c.get("temperatureSetpoint")
                    temp_h = (
                        f"SET TEMP: {_esc(tset['value'])}{'°C' if str(tset.get('unit') or 'C').lower().startswith('c') else '°F'}"
                        if (isinstance(tset, Mapping) and tset.get("value") is not None)
                        else ""
                    )
                    tds_h: list[str] = []
                    for ci_t, cn in enumerate(col_nodes):
                        cr = cn.leaf_role
                        al = cn.text_align()
                        if ci_t == ctr_col_i:
                            cell = _render_container_block(
                                c,
                                inline_seals=(not r_has_seal),
                                wide=False,
                                include_qty=(not r_has_pkg),
                                include_vgm=(not r_has_wt),
                                on_rider=True,
                            )
                        elif cr == "cargo_col_seal":
                            cell = "<br/>".join(sls) if sls else "&nbsp;"
                        elif cr == "cargo_col_packages":
                            cell = f"{q_c} {_esc(primary_pkg_noun)}".strip() if q_c is not None else "&nbsp;"
                        elif cr == "cargo_col_description":
                            bits = [sz_tp] if sz_tp else []
                            if temp_h:
                                bits.append(temp_h)
                            if row_i == 0 and g_short:
                                bits.insert(0, _esc(g_short))
                            cell = "<br/>".join(bits) or "&nbsp;"
                        elif cr == "cargo_col_weight":
                            cell = _esc(vgm_s) if vgm_s else "&nbsp;"
                        elif cr == "cargo_col_measurement":
                            cell = "&nbsp;"
                        else:
                            cell = "SLAC" if row_i == 0 else "&nbsp;"
                        tds_h.append(f"<td style='text-align:{al};'>{cell}</td>")
                    trs_h.append(f"<tr>{''.join(tds_h)}</tr>")
                f_pt = min(7.4, max(5.6, col_nodes[0].body_font_pt()))
                return (
                    f"<div class='g-leaf' {FLOW_V6_FIT_MARKER} data-node='rider_table_body' "
                    f"style='width:100%;height:100%;font-size:{f_pt:.2f}pt;line-height:1.14;'>"
                    f"<table class='g-rider-tbl'><colgroup>{colgroup_h}</colgroup>"
                    f"<thead><tr>{''.join(ths_h)}</tr></thead>"
                    f"<tbody>{''.join(trs_h)}</tbody></table></div>"
                )

            cls_dir = "g-vstack" if nd.node_kind == "vstack" else "g-hstack"
            slots_html: list[str] = []
            for ci, frac in zip(ch_idxs, ratios, strict=True):
                pct = frac * 100.0
                dim = f"height:{pct:.4f}%;width:100%;" if nd.node_kind == "vstack" else f"width:{pct:.4f}%;height:100%;"
                slots_html.append(f"<div class='g-slot' style='{dim}'>{_emit_node(ci)}</div>")
            root_b = (
                f"border:{max(0.6, outer_bw):.2f}px solid {chosen_theme.border_color};"
                if (is_root and outer_bw > 0.15)
                else ""
            )
            inner_grid = f"<div class='{cls_dir}' style='width:100%;height:100%;{root_b}'>{''.join(slots_html)}</div>"
            # Below-cargo horizontal container allocation strip (`alloc_slash` / `alloc_table`) inside exact cargo zone!
            if (
                p_idx == 0
                and p0_alloc_strip_active
                and pg_ctrs
                and nd.zone_type == "cargo"
                and nd.node_kind == "hstack"
                and ch_idxs
                and all(pg.nodes[ci].leaf_role.startswith("cargo_col_") for ci in ch_idxs)
            ):
                strip_pct = 34.0 if len(pg_ctrs) <= 2 else (40.0 if len(pg_ctrs) <= 4 else 46.0)
                top_pct = 100.0 - strip_pct
                ref_nd = pg.nodes[ch_idxs[0]]
                strip_html = _render_p0_alloc_strip_html(
                    pg_ctrs, body_pt=ref_nd.body_font_pt(), cap_pt=ref_nd.caption_font_pt()
                )
                return (
                    "<div class='g-vstack' style='width:100%;height:100%;'>"
                    f"<div class='g-slot' style='height:{top_pct:.2f}%;width:100%;'>{inner_grid}</div>"
                    f"<div class='g-slot' style='height:{strip_pct:.2f}%;width:100%;'>{strip_html}</div>"
                    "</div>"
                )
            return inner_grid

        frame_css = (
            f"left:{gf.frame_x1 * 100:.3f}%;top:{gf.frame_y1 * 100:.3f}%;"
            f"width:{(gf.frame_x2 - gf.frame_x1) * 100:.3f}%;height:{(gf.frame_y2 - gf.frame_y1) * 100:.3f}%;"
        )
        rot_html = (
            f"<div class='g-rot-margin'>{_esc(form_rev)}{sep_dot}PRINTED ELECTRONICALLY{sep_dot}{hq_a}</div>"
            if (show_rot_margin and p_idx == 0)
            else ""
        )
        # Authentic bottom page code on ~40% of Page-0s lacking `bottom_terms_bar` (avoids row-11 double spike!)
        p0_bot_strip = ""
        if p_idx == 0 and show_p0_bot_strip and "bottom_terms_bar" not in pg_leaf_roles:
            bl_s = str(target.get("billOfLadingNumber") or "")
            p0_bot_strip = (
                f"<div class='g-frame-foot' style='left:{gf.frame_x1 * 100:.3f}%;"
                f"width:{(gf.frame_x2 - gf.frame_x1) * 100:.3f}%;top:{min(96.8, gf.frame_y2 * 100 + 0.35):.3f}%;'>"
                f"<span>{_esc(form_rev)}{sep_dot}ALL TERMS ON REVERSE APPLY</span>"
                f"<span>B/L {_esc(bl_s)}{sep_dot}PAGE 1 OF {total_pages}</span></div>"
            )
        return (
            f"<section class='g-page' data-page='{p_idx}'>"
            f"{rot_html}<div class='g-frame' style='{frame_css}'>{_emit_node(0, is_root=True)}</div>"
            f"{p0_bot_strip}</section>"
        )

    pages_html = [_render_single_page(pg) for pg in plan.pages]

    doc_html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'/>"
        "<style>"
        f"@page {{ size: {page_w_mm:.1f}mm {page_h_mm:.1f}mm; margin: 0; }}"
        "html,body { margin:0; padding:0; background:#fff; color:#111; }"
        f"body {{ font-family: {chosen_theme.body_font}; }}"
        f".g-page {{ position:relative; width:{page_w_mm:.1f}mm; height:{page_h_mm:.1f}mm; page-break-after:always; overflow:hidden; box-sizing:border-box; }}"
        ".g-page:last-child { page-break-after:auto; }"
        ".g-frame { position:absolute; box-sizing:border-box; }"
        ".g-vstack { display:flex; flex-direction:column; box-sizing:border-box; }"
        ".g-hstack { display:flex; flex-direction:row; box-sizing:border-box; }"
        ".g-slot { flex:0 0 auto; min-width:0; min-height:0; box-sizing:border-box; overflow:hidden; }"
        ".g-leaf { box-sizing:border-box; overflow:hidden; overflow-wrap:normal; }"
        f".g-cap {{ font-weight:700; line-height:1.05; color:{chosen_theme.caption_color}; letter-spacing:0.02em; margin-bottom:1.5px; text-transform:uppercase; }}"
        f".g-cap-inl {{ font-weight:700; color:{chosen_theme.caption_color}; text-transform:uppercase; margin-right:4px; }}"
        f".g-val {{ font-family:{chosen_theme.data_font}; }}"
        f".g-val-hi {{ font-family:{chosen_theme.data_font}; font-size:1.12em; }}"
        ".g-kv { display:flex; justify-content:space-between; align-items:baseline; gap:4px; }"
        ".g-kv-compact { justify-content:flex-start; gap:5px; }"
        ".g-center { text-align:center; justify-content:center; }"
        ".g-num { text-align:right; }"
        ".g-k { font-weight:700; font-size:0.86em; }"
        ".v6-nowrap, .nw { white-space:nowrap; }"
        ".v6-mk { margin:0; padding:0; }"
        ".g-title-row { display:flex; justify-content:space-between; align-items:center; gap:4px; }"
        f".g-title {{ font-family:{chosen_theme.title_font}; font-weight:700; color:{chosen_theme.accent_color}; line-height:1.04; }}"
        ".g-sub { font-weight:700; font-size:1.06em; letter-spacing:0.03em; }"
        ".g-hq { font-size:max(5.2pt, 0.64em); color:#333; margin-top:1px; }"
        f".g-stamp {{ font-weight:700; font-size:max(6.8pt, 1.02em); border:1.25px solid {chosen_theme.accent_color}; color:{chosen_theme.accent_color}; padding:1px 5px; white-space:nowrap; }}"
        ".g-legal { font-size:max(5.2pt, 0.78em); line-height:1.10; color:#222; }"
        ".g-tc-h { font-size:6.20pt; font-weight:700; line-height:1.12; margin-top:2.5px; margin-bottom:0.8px; color:#111; }"
        ".g-tc-p { font-size:5.20pt; line-height:1.09; margin-bottom:2.0px; text-align:justify; color:#222; }"
        ".g-sig { margin-top:6px; border-top:0.7px solid #333; padding-top:2px; font-size:max(5.4pt, 0.85em); }"
        ".g-ctr-blk { margin-bottom:3px; }"
        ".g-ctr-row { margin-bottom:1.5px; }"
        f".g-alloc-strip {{ border-top:0.7px solid {chosen_theme.border_color}; background:#fff; }}"
        f".g-alloc-hdr {{ font-weight:700; color:{chosen_theme.caption_color}; text-transform:uppercase; margin-bottom:2px; letter-spacing:0.02em; }}"
        f".g-alloc-tbl {{ width:100%; border-collapse:collapse; table-layout:auto; font-family:{chosen_theme.data_font}; }}"
        f".g-alloc-tbl th {{ text-align:left; font-weight:700; color:{chosen_theme.caption_color}; border-bottom:0.6px solid {chosen_theme.border_color}; padding:1px 3px; text-transform:uppercase; }}"
        ".g-alloc-tbl td { padding:1.5px 3px; vertical-align:top; }"
        f".g-col-th {{ background:{chosen_theme.header_bg}; border-bottom:0.75px solid {chosen_theme.border_color}; font-weight:700; padding:2px 3px; text-transform:uppercase; color:{chosen_theme.caption_color}; min-height:18px; display:flex; align-items:center; line-height:1.04; }}"
        f".g-col-td {{ padding:3px 4px; font-family:{chosen_theme.data_font}; }}"
        f".g-rider-tbl {{ width:100%; border-collapse:collapse; table-layout:auto; font-family:{chosen_theme.data_font}; }}"
        f".g-rider-tbl th {{ background:{chosen_theme.header_bg}; border:0.5px solid {chosen_theme.border_color}; padding:2px 3px; text-transform:uppercase; font-weight:700; color:{chosen_theme.caption_color}; }}"
        f".g-rider-tbl td {{ border:0.45px solid {chosen_theme.border_color}; padding:2px 3px; vertical-align:top; overflow:visible; }}"
        f".g-tot-bar {{ display:flex; justify-content:space-between; align-items:center; width:100%; height:100%; padding:1px 5px; box-sizing:border-box; background:{chosen_theme.header_bg}; font-family:{chosen_theme.data_font}; }}"
        ".g-tot-compact { justify-content:flex-start; gap:14px; }"
        ".g-frt-tbl { width:100%; height:100%; border-collapse:collapse; table-layout:fixed; font-size:max(5.2pt, 0.86em); }"
        f".g-frt-tbl th, .g-frt-tbl td {{ border:0.5px solid {chosen_theme.border_color}; padding:1px 3px; text-align:left; }}"
        f".g-frt-tbl th {{ background:{chosen_theme.header_bg}; font-size:max(5.0pt, 0.76em); font-weight:700; }}"
        ".g-bot-bar { display:flex; justify-content:space-between; align-items:flex-end; gap:8px; height:100%; padding-top:1px; }"
        ".g-bot-txt { font-size:max(5.2pt, 0.84em); line-height:1.08; color:#222; flex:1 1 auto; }"
        ".g-pg-code { font-size:max(5.2pt, 0.88em); font-weight:700; white-space:nowrap; color:#333; }"
        ".g-frame-foot { position:absolute; display:flex; justify-content:space-between; font-size:5.4pt; font-weight:700; color:#333; }"
        ".g-rot-margin { position:absolute; left:4.5mm; top:50%; transform:rotate(-90deg) translateX(-50%); transform-origin:left top; font-size:5.4pt; color:#555; white-space:nowrap; letter-spacing:0.04em; }"
        "</style></head><body>"
        "<!-- FLOW_V61_GUILLOTINE_RENDERER -->"
        f"{''.join(pages_html)}"
        "</body></html>"
    )
    meta = {
        "structural_engine": "flow_v61_guillotine",
        "theme_name": chosen_theme.name,
        "total_pages": total_pages,
        "page_w_mm": page_w_mm,
        "page_h_mm": page_h_mm,
        "form_style": plan.style.form_style,
        "carrier_tier": plan.style.carrier_tier,
        "container_presentation": plan.container_presentation,
        "p0_alloc_style": p0_alloc_style,
        "compositional_mix": plan.compositional_mix,
        "ids_in_box": ids_in_box,
        "ids_in_cargo": ids_in_cargo,
        "surface_profile": {
            "kg_unit": surf.unit_surfaces.get("kilogram"),
            "vol_unit": surf.unit_surfaces.get("cubic_metre"),
            "measure_decimals": surf.measure_decimals,
            "country_mode": surf.country_mode,
            "pkg_abbreviated": surf.pkg_abbreviated,
            "hs_lbl": surf.hs_lbl,
            "hs_style": surf.hs_style,
            "share_tel_across_parties": surf.share_tel_across_parties,
            "rider_eq_shift": surf.rider_eq_shift,
        },
    }
    return doc_html, meta
