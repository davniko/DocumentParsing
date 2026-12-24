"""Stage 3 Calibrated Block Realizer for Decoupled Blank-Form + BlockClerkFlow.

Renders any `(GuillotinePageRecord, LeafCaptionBlock[], MacroStaticBlock[], ClerkStylePlan, ClerkBlockSpec[])`
into an absolute-positioned print-ready HTML document with:
  1. Empirically calibrated Chromium -> PP-OCRv6 affine font sizing (`ppocr6_box_h_to_font_pt`),
     plus multi-line anti-merge air-gap clamping (`font_pt <= pitch_pt * 0.78`).
  2. Strict separation between Blank-Form Static Furniture (`BLANK_FORM`) and Clerk-Typed
     Shipment Blocks (`CLERK_BLOCK`) — zero word-salad confetti, zero raw HTML tag leaks,
     zero multi-seal collisions, and 100% verbatim R35 target preservation.
  3. Authentic support for all 5 maritime container presentation styles (`column_aligned`,
     `open_canvas_mid_table`, `edi_80col_mono`, `hapag_stacked_ctr`, `inline_slash`) plus
     Page 1+ rider continuation tables and 2/3-column reverse Terms & Conditions sheets.
"""

from __future__ import annotations

import collections
import html
import random
from collections.abc import Mapping, Sequence
from typing import Any

from document_ocr.synthesis.direct_layout.open_vocab_entities import (
    compose_particulars_disclaimer,
    compose_witness_clause,
    sample_modular_legal_clauses,
)
from document_ocr.synthesis.flow_v6.clerk_autofit_js import CLERK_FREE_AUTOFIT_JS
from document_ocr.synthesis.flow_v6.clerk_canvas_renderer import _CLERK_PALETTES
from document_ocr.synthesis.flow_v6.clerk_free_canvas_realizer import (
    _CAPTION_BY_GROUP_TAG,
    _doc_title_for_target,
)
from document_ocr.synthesis.flow_v6.decoupled_block_schema import (
    CELL_LOCKED_CLERK_ROLES,
    ClerkBlockSpec,
    ClerkStylePlan,
    LeafCaptionBlock,
    MacroStaticBlock,
    ppocr6_box_h_to_font_pt,
)
from document_ocr.synthesis.flow_v6.guillotine_schema import (
    OUTER_BORDER_MAX,
    OUTER_BORDER_MIN,
    GuillotinePageRecord,
    resolve_flat_tree_boxes,
)
from document_ocr.synthesis.flow_v6.renderer_6c_v61 import _CARRIER_HQ_LINES
from document_ocr.synthesis.flow_v6.schema import StyleContext

__all__ = ["CLERK_FREE_AUTOFIT_JS", "render_decoupled_block_document_html"]

_TYPED_FONT_MAP: dict[str, tuple[str, str]] = {
    "sans_reg": ("Arial, 'Liberation Sans', sans-serif", "400"),
    "sans_med": ("'Liberation Sans', Helvetica, Arial, sans-serif", "600"),
    "mono_edi": ("'Liberation Mono', 'Courier New', monospace", "600"),
    "serif": ("'Liberation Serif', Georgia, serif", "400"),
}

_EXTRA_LEAF_CAPTIONS: dict[str, tuple[str, ...]] = {
    "header_banner": ("CARRIER / DOCUMENT REFERENCE", "OCEAN CARRIER", "DOCUMENT REFERENCE"),
    "equipment_alloc_strip": ("CONTAINER / EQUIPMENT DETAILS", "EQUIPMENT ALLOCATION SUMMARY"),
    "bottom_terms_bar": ("TERMS AND CONDITIONS CONTINUED ON REVERSE",),
}

_CTR_COL_HEADERS: dict[str, str] = {
    "id": "CONTAINER NO.",
    "size": "TYPE",
    "seal": "SEAL NO.",
    "alloc": "PACKAGES",
    "vgm": "VGM",
    "temp": "TEMP",
}
_CTR_COL_WEIGHTS: dict[str, float] = {
    "id": 1.15,
    "size": 0.68,
    "seal": 1.15,
    "alloc": 1.25,
    "vgm": 0.85,
    "temp": 0.72,
}
_CTR_FLOW_COL_PREFS: dict[str, tuple[str, ...]] = {
    "id": ("cargo_col_container", "cargo_col_marks"),
    "seal": ("cargo_col_seal", "cargo_col_marks", "cargo_col_other"),
    "alloc": ("cargo_col_packages", "cargo_col_description", "cargo_col_weight"),
    "size": ("cargo_col_description", "cargo_col_other", "cargo_col_packages"),
    "vgm": ("cargo_col_weight", "cargo_col_measurement", "cargo_col_other"),
    "temp": ("cargo_col_measurement", "cargo_col_other", "cargo_col_description"),
}


def _esc(val: Any) -> str:
    return html.escape(str(val or "").strip(), quote=True)


def _wrap_text_to_chars(text: str, max_chars: int) -> list[str]:
    """Word-boundary wrap `text` cleanly into lines of at most `max_chars` characters."""
    s = " ".join(str(text or "").split())
    if not s:
        return []
    cap = max(12, int(max_chars))
    if len(s) <= cap:
        return [s]
    words = s.split(" ")
    out: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for wd in words:
        add = len(wd) + (1 if cur else 0)
        if cur and cur_len + add > cap:
            out.append(" ".join(cur))
            cur = [wd]
            cur_len = len(wd)
        else:
            cur.append(wd)
            cur_len += add
    if cur:
        out.append(" ".join(cur))
    return out


def _next_stream_chunk(stream: str, cursor: list[int], target_chars: int) -> str:
    n = len(stream)
    if n == 0:
        return ""
    want = max(14, min(145, int(target_chars)))
    pos = cursor[0] % n
    while pos < n and stream[pos] == " ":
        pos += 1
    if pos >= n:
        pos = 0
    end = min(n, pos + want)
    if end < n and stream[end] != " ":
        sp = stream.rfind(" ", pos + 8, end)
        if sp != -1:
            end = sp
        else:
            nxt = stream.find(" ", end)
            end = n if nxt == -1 else min(n, nxt)
    chunk = stream[pos:end].strip()
    cursor[0] = (end + 1) % n
    return chunk


def _parse_container_rows(payload_items: Sequence[tuple[str, str]]) -> list[dict[str, str]]:
    """Group `(c{i}:{field}, text)` payload items back into ordered per-container dicts."""
    by_ci: dict[int, dict[str, str]] = collections.defaultdict(dict)
    for key, val in payload_items:
        if key.startswith("c") and ":" in key:
            c_part, f_part = key.split(":", 1)
            try:
                ci = int(c_part[1:])
            except ValueError:
                ci = 0
            if f_part in by_ci[ci] and by_ci[ci][f_part]:
                by_ci[ci][f_part] = f"{by_ci[ci][f_part]} / {val}"
            else:
                by_ci[ci][f_part] = val
    return [by_ci[k] for k in sorted(by_ci.keys())]


def render_decoupled_block_document_html(
    *,
    style: StyleContext,
    pages_data: Sequence[
        tuple[
            GuillotinePageRecord,
            Sequence[LeafCaptionBlock],
            Sequence[MacroStaticBlock],
            Sequence[ClerkBlockSpec],
        ]
    ],
    clerk_style: ClerkStylePlan,
    target: Mapping[str, Any],
    seed: int = 42,
    blank_only: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Render a multi-page Decoupled Blank-Form + BlockClerkFlow document to print-ready HTML."""
    rng = random.Random(seed)
    pal = rng.choice(_CLERK_PALETTES)
    form_font = pal["form_font"]
    border_c = pal["border"]
    cap_c = pal["cap"]
    accent_c = pal["accent"]
    tf_css, tf_wt = _TYPED_FONT_MAP.get(clerk_style.clerk_font_family, _TYPED_FONT_MAP["sans_reg"])

    has_ctrs = bool(target.get("containerInformation"))
    doc_t_raw = str(target.get("documentType") or "BILL_OF_LADING")
    neg_raw = str(target.get("negotiability") or "non_negotiable")
    num_orig_raw = target.get("numberOfOriginals")
    doc_title = _doc_title_for_target(target, rng)

    hq_pool = _CARRIER_HQ_LINES if has_ctrs else tuple(
        pair for pair in _CARRIER_HQ_LINES if "CONTAINER" not in f"{pair[0]} {pair[1]}".upper()
    )
    hq_a, hq_b = rng.choice(hq_pool or _CARRIER_HQ_LINES)

    legal_clauses = sample_modular_legal_clauses(
        rng,
        count=140,
        is_waybill=(doc_t_raw == "SEA_WAYBILL"),
        is_negotiable=(neg_raw == "negotiable"),
        has_containers=has_ctrs,
    )
    wit = compose_witness_clause(
        rng,
        doc_type=doc_t_raw,
        neg=neg_raw,
        num_orig=num_orig_raw if isinstance(num_orig_raw, int) else None,
        has_containers=has_ctrs,
    )
    disc = compose_particulars_disclaimer(rng, has_containers=has_ctrs)
    legal_stream = " ".join(
        " ".join(str(x).split())
        for x in [wit, disc, *(str(cl.get("body") or "") for cl in legal_clauses)]
        if str(x).strip()
    )
    legal_cursor = [0]

    page_w_mm = 210.0
    first_aspect = pages_data[0][0].global_frame.aspect_ratio() if pages_data else 0.707
    page_h_mm = round(page_w_mm / max(0.62, min(0.82, first_aspect)), 1)
    page_w_pt = page_w_mm * (72.0 / 25.4)
    page_h_pt = page_h_mm * (72.0 / 25.4)
    total_pages = len(pages_data)

    def _render_blank_form(
        g_pg: GuillotinePageRecord,
        leaf_caps: Sequence[LeafCaptionBlock],
        macro_blks: Sequence[MacroStaticBlock],
    ) -> tuple[str, list[tuple[float, float, float, float, str]]]:
        gf = g_pg.global_frame
        outer_bw = max(0.65, OUTER_BORDER_MIN + gf.outer_border_w_norm * (OUTER_BORDER_MAX - OUTER_BORDER_MIN))
        resolved = resolve_flat_tree_boxes(gf, g_pg.nodes)
        fstyle = style.form_style
        divs: list[str] = []
        obstacles: list[tuple[float, float, float, float, str]] = []

        # 1. Outer frame & cell walls from Stage 1A Flow v6.1
        if fstyle != "open_text":
            divs.append(
                f'<div class="cf-wall" style="left:{gf.frame_x1*100:.3f}%;top:{gf.frame_y1*100:.3f}%;'
                f'width:{(gf.frame_x2-gf.frame_x1)*100:.3f}%;height:{(gf.frame_y2-gf.frame_y1)*100:.3f}%;'
                f'border:{outer_bw:.2f}px solid {border_c};"></div>'
            )
        for ni, nd in enumerate(g_pg.nodes):
            if nd.node_kind != "leaf":
                continue
            if nd.leaf_role in ("bottom_terms_bar", "cont_footer_bar", "cont_legal_col"):
                continue
            x1, y1, x2, y2 = resolved[ni]
            if fstyle == "open_text":
                b_css = f"border-top:0.55px solid {border_c};"
            elif fstyle == "semi_ruled" and nd.zone_type == "cargo":
                b_css = f"border-top:0.7px solid {border_c};border-bottom:0.55px solid {border_c};"
            else:
                b_css = f"box-shadow:inset 0 0 0 0.5px {border_c};"
            divs.append(
                f'<div class="cf-wall" style="left:{x1*100:.3f}%;top:{y1*100:.3f}%;'
                f'width:{max(0.0, x2-x1)*100:.3f}%;height:{max(0.0, y2-y1)*100:.3f}%;{b_css}"></div>'
            )

        # Precompute authentic Stage 1A band anchor bounds directly from the Guillotine leaves
        cargo_ys = [resolved[ni][1] for ni, nd in enumerate(g_pg.nodes) if nd.node_kind == "leaf" and nd.zone_type == "cargo"]
        cargo_top_y = min(cargo_ys) if cargo_ys else 0.42
        frame_x1 = float(gf.frame_x1)
        frame_x2 = float(gf.frame_x2)
        frame_y2 = float(gf.frame_y2)

        def _blank_overlaps(bx1: float, by1: float, bx2: float, by2: float, *, pad_x: float = 0.004, pad_y: float = 0.002) -> tuple[float, float, float, float] | None:
            for ox1, oy1, ox2, oy2, _ok in obstacles:
                if min(bx2 + pad_x, ox2) > max(bx1 - pad_x, ox1) and min(by2 + pad_y, oy2) > max(by1 - pad_y, oy1):
                    return (ox1, oy1, ox2, oy2)
            return None

        def _nudge_blank_y(bx1: float, by1: float, bw: float, bh: float, *, max_y2: float = 0.985) -> float:
            y = by1
            for _ in range(10):
                hit = _blank_overlaps(bx1, y, bx1 + bw, y + bh)
                if hit is None:
                    break
                nxt = hit[3] + 0.0035
                if nxt + bh <= max_y2:
                    y = nxt
                else:
                    break
            return y

        # 2. Leaf-Anchored Captions from Stage 1B (snapped cleanly to cell left edges & shared wall rows!)
        cap_entries: list[tuple[LeafCaptionBlock, tuple[float, float, float, float], float, float]] = []
        for cap in leaf_caps:
            if not cap.exists or cap.leaf_idx < 0 or cap.leaf_idx >= len(resolved):
                continue
            lr = cap.leaf_role
            if lr not in _CAPTION_BY_GROUP_TAG and lr not in _EXTRA_LEAF_CAPTIONS:
                continue
            lx1, ly1, lx2, ly2 = resolved[cap.leaf_idx]
            lw, lh = max(0.02, lx2 - lx1), max(0.012, ly2 - ly1)
            # Snap left-aligned captions crisply to the leaf's left padding edge (eliminates sloppy x1 scatter!)
            raw_cx1 = lx1 + min(0.24, cap.dx_rel) * lw
            cx1 = (lx1 + 0.005) if (cap.align == "left" and (cap.dx_rel <= 0.28 or raw_cx1 - lx1 <= 0.045)) else raw_cx1
            cy1 = ly1 + min(0.12, cap.dy_rel) * lh
            cap_entries.append((cap, (lx1, ly1, lx2, ly2), cx1, cy1))

        # Group captions whose parent leaves share a top horizontal wall (|ly1_a - ly1_b| <= 0.008) -> unified cy1
        wall_row_cy: dict[int, float] = {}
        wall_rows: list[list[int]] = []
        for idx_c, (_cap, lbx, _cx1, _cy1) in enumerate(cap_entries):
            placed_rw = False
            for rw in wall_rows:
                ref_ly1 = cap_entries[rw[0]][1][1]
                if abs(lbx[1] - ref_ly1) <= 0.008:
                    rw.append(idx_c)
                    placed_rw = True
                    break
            if not placed_rw:
                wall_rows.append([idx_c])
        for rw in wall_rows:
            if len(rw) >= 2:
                med_cy = sorted(cap_entries[i][3] for i in rw)[len(rw) // 2]
                for i in rw:
                    wall_row_cy[i] = med_cy

        for idx_c, (cap, (lx1, ly1, lx2, ly2), cx1, cy1_raw) in enumerate(cap_entries):
            lr = cap.leaf_role
            lw, lh = max(0.02, lx2 - lx1), max(0.012, ly2 - ly1)
            cy1 = max(ly1 + 0.001, min(ly2 - cap.font_h, wall_row_cy.get(idx_c, cy1_raw)))
            # Give captions full non-clipping leaf width so labels never truncate mid-word!
            max_cw = max(0.035, lx2 - cx1 - 0.003)
            cw = max_cw if cap.n_lines == 1 else max(0.035, min(max_cw, max(cap.w_rel * lw, lw * 0.88)))
            pitch_n = cap.font_h * max(1.14, cap.pitch_ratio)
            f_pt = ppocr6_box_h_to_font_pt(
                cap.font_h, page_h_pt, pitch_norm=pitch_n, is_multiline=(cap.n_lines >= 2), min_pt=4.6, max_pt=8.2
            )
            if not has_ctrs and lr == "cargo_col_marks":
                raw_txt = "Marks & Numbers"
            elif not has_ctrs and lr == "cargo_totals_bar":
                raw_txt = "Carrier's Receipt — Total Packages"
            elif lr in _CAPTION_BY_GROUP_TAG:
                raw_txt = rng.choice(_CAPTION_BY_GROUP_TAG[lr])
            else:
                raw_txt = rng.choice(_EXTRA_LEAF_CAPTIONS[lr])
            if cap.caption_style == "numbered_prefix" and cap.caption_number > 0 and not raw_txt[0].isdigit():
                raw_txt = f"{cap.caption_number}. {raw_txt}"
            is_bold = lr.startswith("cargo_col_") or cap.caption_style == "upper_bold"
            if is_bold:
                raw_txt = raw_txt.upper()
            fw = "700" if is_bold else "600"
            cpl = max(14, int((cw * page_w_pt) / max(2.2, f_pt * 0.50)))
            wrapped = _wrap_text_to_chars(raw_txt, cpl)[: max(1, cap.n_lines)]
            last_cy2 = cy1
            for j, wline in enumerate(wrapped):
                yj = cy1 + j * pitch_n
                if yj + cap.font_h > ly2 + 0.004:
                    break
                last_cy2 = yj + cap.font_h
                divs.append(
                    f'<div class="cf-line" data-clk-fit="1" data-layer="BLANK_FORM_STATIC" data-caption="1" '
                    f'style="left:{cx1*100:.3f}%;top:{yj*100:.3f}%;width:{cw*100:.3f}%;height:{cap.font_h*100:.3f}%;'
                    f'font-family:{form_font};font-size:{f_pt}pt;font-weight:{fw};color:{cap_c};'
                    f'text-align:{cap.align};overflow:hidden;">{_esc(wline)}</div>'
                )
            if last_cy2 > cy1:
                obstacles.append((cx1, cy1, cx1 + cw, last_cy2, "caption"))

        # 3. Macro Static Furniture Blocks from Stage 1B (strictly non-overlapping with captions & aligned to Stage 1A bands!)
        for mb in macro_blks:
            if not mb.exists:
                continue
            r_k = mb.role
            if mb.is_rotated or r_k == "rotated_margin":
                # Keep rotated form code strictly outside the outer frame margin (NEVER cutting across interior cells!)
                f_pt = ppocr6_box_h_to_font_pt(mb.w, page_w_pt, min_pt=4.4, max_pt=6.4)
                rot_x1 = max(0.006, frame_x1 - 0.016) if mb.x1 < 0.50 else min(0.986, frame_x2 + 0.005)
                rot_txt = "FORM BL-2025-REV4 — SUBJECT TO CARRIER TERMS AND CONDITIONS ON REVERSE"
                divs.append(
                    f'<div class="cf-line cf-rot" data-clk-fit="1" data-layer="BLANK_FORM_STATIC" data-rotated="1" '
                    f'style="left:{rot_x1*100:.3f}%;top:{min(0.96, max(0.62, mb.y1 + mb.h))*100:.3f}%;'
                    f'font-family:{form_font};font-size:{f_pt}pt;color:{cap_c};">{_esc(rot_txt)}</div>'
                )
                continue

            pitch_n = mb.font_h * max(1.14, mb.pitch_ratio)
            if r_k == "header_title":
                f_pt = ppocr6_box_h_to_font_pt(mb.font_h, page_h_pt, min_pt=8.5, max_pt=14.0)
                t_txt = (
                    doc_title
                    if g_pg.page_index == 0
                    else f"{doc_title} — ATTACHMENT / CONTINUATION (PAGE {g_pg.page_index + 1} OF {total_pages})"
                )
                tw = max(mb.w, min(frame_x2 - mb.x1 - 0.004, 0.42))
                ty = _nudge_blank_y(mb.x1, mb.y1, tw, max(mb.h, mb.font_h), max_y2=0.16)
                divs.append(
                    f'<div class="cf-line" data-clk-fit="1" data-layer="BLANK_FORM_STATIC" data-caption="1" '
                    f'style="left:{mb.x1*100:.3f}%;top:{ty*100:.3f}%;width:{tw*100:.3f}%;height:{max(mb.h, mb.font_h)*100:.3f}%;'
                    f'font-family:{form_font};font-size:{f_pt}pt;font-weight:700;color:{accent_c};'
                    f'text-align:{mb.align};overflow:hidden;">{_esc(t_txt)}</div>'
                )
                obstacles.append((mb.x1, ty, mb.x1 + tw, ty + max(mb.h, mb.font_h), "macro"))
            elif r_k == "header_aux_meta":
                f_pt = ppocr6_box_h_to_font_pt(mb.font_h, page_h_pt, min_pt=4.8, max_pt=7.0)
                cc_s = str((target.get("transport") or {}).get("carrierCode") or "").strip()
                meta_chips = [
                    "ORIGINAL" if neg_raw == "negotiable" else "NON-NEGOTIABLE",
                    f"PAGE {g_pg.page_index + 1} OF {total_pages}",
                    f"SCAC: {cc_s}" if cc_s else "PORT-TO-PORT / COMBINED TRANSPORT",
                    f"RIDER PAGES: {max(0, total_pages - 1)}",
                ]
                n_ch = min(len(meta_chips), max(2, int(max(mb.w, 0.28) / 0.16)))
                col_w = max(0.28, mb.w) / n_ch
                for j in range(n_ch):
                    cx1 = min(frame_x2 - 0.08, max(frame_x1 + 0.005, mb.x1 + j * col_w))
                    cw_c = max(0.06, min(frame_x2 - cx1 - 0.004, col_w - 0.006))
                    if _blank_overlaps(cx1, mb.y1, cx1 + cw_c, mb.y1 + mb.font_h) is not None:
                        continue
                    divs.append(
                        f'<div class="cf-line" data-clk-fit="1" data-layer="BLANK_FORM_STATIC" data-caption="1" '
                        f'style="left:{cx1*100:.3f}%;top:{mb.y1*100:.3f}%;width:{cw_c*100:.3f}%;height:{mb.font_h*100:.3f}%;'
                        f'font-family:{form_font};font-size:{f_pt}pt;font-weight:600;color:{cap_c};'
                        f'text-align:left;overflow:hidden;">{_esc(meta_chips[j])}</div>'
                    )
                    obstacles.append((cx1, mb.y1, cx1 + cw_c, mb.y1 + mb.font_h, "caption"))
            elif r_k == "route_aux_captions":
                f_pt = ppocr6_box_h_to_font_pt(mb.font_h, page_h_pt, min_pt=4.6, max_pt=6.6)
                rt_aux = ("PRE-CARRIAGE BY*", "LOADING PIER / TERMINAL", "SERVICE CONTRACT NO.", "EXPORT REFERENCES")
                n_ch = min(len(rt_aux), max(2, int(max(mb.w, 0.34) / 0.18)))
                col_w = max(0.34, mb.w) / n_ch
                for j in range(n_ch):
                    cx1 = min(frame_x2 - 0.10, max(frame_x1 + 0.005, mb.x1 + j * col_w))
                    cw_c = max(0.08, min(frame_x2 - cx1 - 0.004, col_w - 0.006))
                    # Only emit secondary route caption if it doesn't collide with an existing primary route caption!
                    if _blank_overlaps(cx1, mb.y1, cx1 + cw_c, mb.y1 + mb.font_h) is not None:
                        continue
                    divs.append(
                        f'<div class="cf-line" data-clk-fit="1" data-layer="BLANK_FORM_STATIC" data-caption="1" '
                        f'style="left:{cx1*100:.3f}%;top:{mb.y1*100:.3f}%;width:{cw_c*100:.3f}%;height:{mb.font_h*100:.3f}%;'
                        f'font-family:{form_font};font-size:{f_pt}pt;font-weight:600;color:{cap_c};'
                        f'text-align:left;overflow:hidden;">{rt_aux[j]}</div>'
                    )
                    obstacles.append((cx1, mb.y1, cx1 + cw_c, mb.y1 + mb.font_h, "caption"))
            elif r_k == "carrier_brand_hq":
                f_pt = ppocr6_box_h_to_font_pt(mb.font_h, page_h_pt, pitch_norm=pitch_n, is_multiline=(mb.n_lines >= 2), min_pt=4.6, max_pt=9.2)
                hq_lines = [hq_a, hq_b, f"PAGE {g_pg.page_index + 1} OF {total_pages}"][: max(1, mb.n_lines)]
                hq_h = (len(hq_lines) - 1) * pitch_n + mb.font_h
                hq_y0 = _nudge_blank_y(mb.x1, mb.y1, mb.w, hq_h, max_y2=0.22)
                last_hy = hq_y0
                for j, hl in enumerate(hq_lines):
                    yj = hq_y0 + j * pitch_n
                    last_hy = yj + mb.font_h
                    divs.append(
                        f'<div class="cf-line" data-clk-fit="1" data-layer="BLANK_FORM_STATIC" '
                        f'style="left:{mb.x1*100:.3f}%;top:{yj*100:.3f}%;width:{mb.w*100:.3f}%;height:{mb.font_h*100:.3f}%;'
                        f'font-family:{form_font};font-size:{f_pt}pt;font-weight:{700 if j == 0 else 400};color:{cap_c};'
                        f'text-align:{mb.align};overflow:hidden;">{_esc(hl)}</div>'
                    )
                if last_hy > hq_y0:
                    obstacles.append((mb.x1, hq_y0, mb.x1 + mb.w, last_hy, "macro"))
            elif r_k == "cargo_particulars_banner":
                # Place particulars banner cleanly AT/just inside cargo top (NEVER colliding into route band above!)
                f_pt = ppocr6_box_h_to_font_pt(mb.font_h, page_h_pt, min_pt=4.6, max_pt=6.2)
                p_txt = "PARTICULARS FURNISHED BY SHIPPER — CARRIER NOT RESPONSIBLE FOR WEIGHT OR CONTENTS"
                bx1_p = max(frame_x1 + 0.01, min(0.18, mb.x1))
                bw_p = min(frame_x2 - bx1_p - 0.01, max(0.70, mb.w))
                by1_p = cargo_top_y - mb.font_h - 0.002
                if by1_p >= 0.36 and _blank_overlaps(bx1_p, by1_p, bx1_p + bw_p, by1_p + mb.font_h) is None:
                    divs.append(
                        f'<div class="cf-line" data-clk-fit="1" data-layer="BLANK_FORM_STATIC" data-caption="1" '
                        f'style="left:{bx1_p*100:.3f}%;top:{by1_p*100:.3f}%;width:{bw_p*100:.3f}%;height:{mb.font_h*100:.3f}%;'
                        f'font-family:{form_font};font-size:{f_pt}pt;font-weight:700;color:{cap_c};'
                        f'text-align:center;overflow:hidden;">{_esc(p_txt)}</div>'
                    )
                    obstacles.append((bx1_p, by1_p, bx1_p + bw_p, by1_p + mb.font_h, "caption"))
            elif r_k in (
                "upper_right_legal",
                "bottom_left_legal",
                "bottom_right_legal",
                "mid_full_receipt_strip",
                "cont_legal_col_0",
                "cont_legal_col_1",
                "cont_legal_col_2",
            ):
                leg_pr = min(1.34, max(1.14, mb.pitch_ratio))
                leg_fh = min(0.0080, max(0.0056, mb.font_h))
                leg_pitch = leg_fh * leg_pr
                f_pt = ppocr6_box_h_to_font_pt(leg_fh, page_h_pt, pitch_norm=leg_pitch, is_multiline=True, min_pt=4.3, max_pt=6.3)
                # Preserve Stage 1B's learned pure-OT-CFM coordinates & diversity (only enforce minimal readability & physical bounds!)
                lx1_m = max(frame_x1 + 0.005, min(frame_x2 - 0.16, mb.x1))
                lw_m = max(0.24 if not r_k.startswith("cont_legal_col_") else 0.25, min(frame_x2 - lx1_m - 0.005, mb.w))
                ly1_m = mb.y1
                if r_k == "upper_right_legal":
                    lx1_m = max(0.47, lx1_m)
                    lw_m = min(frame_x2 - lx1_m - 0.005, max(0.30, mb.w))
                elif r_k == "bottom_left_legal":
                    lw_m = min(0.56 - lx1_m, max(0.26, mb.w))
                elif r_k == "bottom_right_legal":
                    lx1_m = max(0.45, lx1_m)
                    lw_m = min(frame_x2 - lx1_m - 0.005, max(0.28, mb.w))
                max_y_lim = 0.37 if r_k == "upper_right_legal" else min(0.982, max(0.960, frame_y2 + 0.015))
                ly1_m = _nudge_blank_y(lx1_m, ly1_m, lw_m, leg_pitch * 2.0, max_y2=max_y_lim)
                if r_k.startswith("cont_legal_col_"):
                    # Dense authentic reverse Terms & Conditions sheet (~45-58 lines per column, matching real ~6k-char T&C pages!)
                    max_avail_h = max(mb.h, min(0.945 - ly1_m, leg_pitch * max(mb.n_lines, 48)))
                    n_fit = max(35, min(62, int(max_avail_h / max(0.0055, leg_pitch)) + 1))
                else:
                    max_avail_h = min(max_y_lim - ly1_m, max(mb.h, leg_pitch * max(mb.n_lines, 3)))
                    n_fit = max(2, min(max(mb.n_lines, 3), int(max(0.012, max_avail_h) / max(0.0055, leg_pitch)) + 1))
                cpl = max(22, int((lw_m * page_w_pt) / max(2.2, f_pt * 0.56)))
                last_ly = ly1_m
                for j in range(n_fit):
                    yj = ly1_m + j * leg_pitch
                    if yj + leg_fh > min(max_y_lim, ly1_m + max_avail_h + 0.005):
                        break
                    if _blank_overlaps(lx1_m, yj, lx1_m + lw_m, yj + leg_fh, pad_y=0.0005) is not None:
                        continue
                    chunk = _next_stream_chunk(legal_stream, legal_cursor, cpl)
                    if not chunk:
                        break
                    last_ly = yj + leg_fh
                    divs.append(
                        f'<div class="cf-line" data-clk-fit="1" data-layer="BLANK_FORM_STATIC" data-legal="1" '
                        f'style="left:{lx1_m*100:.3f}%;top:{yj*100:.3f}%;width:{lw_m*100:.3f}%;height:{leg_fh*100:.3f}%;'
                        f'font-family:{form_font};font-size:{f_pt}pt;font-weight:400;color:{cap_c};'
                        f'text-align:left;overflow:hidden;">{_esc(chunk)}</div>'
                    )
                if last_ly > ly1_m:
                    obstacles.append((lx1_m, ly1_m, lx1_m + lw_m, last_ly, "macro"))
            elif r_k == "freight_header_block":
                f_pt = ppocr6_box_h_to_font_pt(mb.font_h, page_h_pt, min_pt=4.6, max_pt=7.0)
                fx_m = max(frame_x1 + 0.005, min(frame_x2 - 0.36, mb.x1))
                ft_w = max(0.36, min(frame_x2 - fx_m - 0.005, max(mb.w, 0.44)))
                fy_m = _nudge_blank_y(fx_m, max(0.67, mb.y1), ft_w, 0.036, max_y2=0.92)
                ft_cols = (
                    ("FREIGHT & CHARGES", 0.0, 0.38),
                    ("BASIS", 0.38, 0.14),
                    ("RATE", 0.52, 0.14),
                    ("PREPAID", 0.66, 0.17),
                    ("COLLECT", 0.83, 0.17),
                )
                for lbl, f0, fw_f in ft_cols:
                    cx1 = fx_m + ft_w * f0
                    cw_c = max(0.035, min(frame_x2 - cx1 - 0.004, ft_w * fw_f - 0.004))
                    divs.append(
                        f'<div class="cf-line" data-clk-fit="1" data-layer="BLANK_FORM_STATIC" data-caption="1" '
                        f'style="left:{cx1*100:.3f}%;top:{fy_m*100:.3f}%;width:{cw_c*100:.3f}%;height:{mb.font_h*100:.3f}%;'
                        f'font-family:{form_font};font-size:{f_pt}pt;font-weight:700;color:{cap_c};'
                        f'text-align:left;overflow:hidden;">{lbl}</div>'
                    )
                last_fy = fy_m + mb.font_h
                if not blank_only and g_pg.page_index == 0:
                    fr_arr = str((target.get("freight") or {}).get("paymentArrangement") or "").strip().lower()
                    if fr_arr in ("prepaid", "collect"):
                        row_y = fy_m + max(0.013, mb.font_h * 1.45)
                        f_row_pt = max(5.8, min(7.0, f_pt * 1.05))
                        p_col = 3 if fr_arr == "prepaid" else 4
                        fr_rows = [
                            ("OCEAN FREIGHT", "AS ARRANGED", "AS AGREED", fr_arr.upper()),
                            ("DOCUMENTATION / B/L FEE", "PER B/L", "AS AGREED", fr_arr.upper()),
                        ]
                        for r_i, (desc_f, bas_f, rt_f, term_f) in enumerate(fr_rows):
                            ry = row_y + r_i * 0.0135
                            if ry + 0.010 > 0.945 or _blank_overlaps(fx_m, ry, fx_m + ft_w, ry + mb.font_h) is not None:
                                break
                            cells_r = [(0, desc_f), (1, bas_f), (2, rt_f), (p_col, term_f)]
                            for ci_f, txt_f in cells_r:
                                f0_c, fw_c = ft_cols[ci_f][1], ft_cols[ci_f][2]
                                cx1_c = fx_m + ft_w * f0_c
                                cw_c = max(0.04, min(frame_x2 - cx1_c - 0.004, ft_w * fw_c - 0.004))
                                divs.append(
                                    f'<div class="cf-line" data-clk-fit="1" data-layer="CLERK_AUXILIARY_TYPED" '
                                    f'style="left:{cx1_c*100:.3f}%;top:{ry*100:.3f}%;width:{cw_c*100:.3f}%;height:{mb.font_h*100:.3f}%;'
                                    f'font-family:{tf_css};font-size:{f_row_pt:.2f}pt;font-weight:{tf_wt};color:#111;'
                                    f'text-align:left;overflow:hidden;">{_esc(txt_f)}</div>'
                                )
                            last_fy = ry + mb.font_h
                obstacles.append((fx_m, fy_m, min(frame_x2, fx_m + ft_w), last_fy, "macro"))
            elif r_k == "footer_aux_captions":
                f_pt = ppocr6_box_h_to_font_pt(mb.font_h, page_h_pt, min_pt=4.5, max_pt=6.5)
                aux_rows = [
                    ("PREPAID AT", "PAYABLE AT", "EXCHANGE RATE", "SHIPPER'S DECLARED VALUE"),
                    ("TOTAL PREPAID", "TOTAL COLLECT", "DATED AT", "AUTHORIZED SIGNATURE"),
                ]
                n_aux_r = 2 if (mb.h >= 0.032 or mb.n_lines >= 2) else 1
                row_step = max(0.026, min(0.060, mb.h * 0.65))
                fy_a0 = max(0.70, mb.y1)
                for r_i in range(n_aux_r):
                    ry = fy_a0 + r_i * row_step
                    if ry + mb.font_h > 0.972:
                        break
                    lbls = aux_rows[r_i]
                    fw_a = max(0.36, min(frame_x2 - max(frame_x1 + 0.006, mb.x1), mb.w))
                    n_cols = min(len(lbls), max(2, int(fw_a / 0.16)))
                    col_w = fw_a / max(1, n_cols)
                    for j in range(n_cols):
                        cx1 = min(frame_x2 - 0.06, max(frame_x1 + 0.006, mb.x1 + j * col_w))
                        cw_c = max(0.05, min(frame_x2 - cx1 - 0.004, col_w - 0.006))
                        if _blank_overlaps(cx1, ry, cx1 + cw_c, ry + mb.font_h) is not None:
                            continue
                        divs.append(
                            f'<div class="cf-line" data-clk-fit="1" data-layer="BLANK_FORM_STATIC" data-caption="1" '
                            f'style="left:{cx1*100:.3f}%;top:{ry*100:.3f}%;width:{cw_c*100:.3f}%;height:{mb.font_h*100:.3f}%;'
                            f'font-family:{form_font};font-size:{f_pt}pt;font-weight:600;color:{cap_c};'
                            f'text-align:left;overflow:hidden;">{_esc(lbls[j])}</div>'
                        )
                        obstacles.append((cx1, ry, cx1 + cw_c, ry + mb.font_h, "caption"))
            elif r_k == "signature_furniture":
                f_pt = ppocr6_box_h_to_font_pt(mb.font_h, page_h_pt, pitch_norm=pitch_n, is_multiline=(mb.n_lines >= 2), min_pt=4.6, max_pt=7.0)
                sig_lines = ("SIGNED ON BEHALF OF THE CARRIER", hq_a, "AS AGENT FOR THE CARRIER — AUTHORIZED SIGNATURE")[: max(1, mb.n_lines)]
                sig_h = (len(sig_lines) - 1) * pitch_n + mb.font_h
                sx1_m = max(0.45, mb.x1)
                sw_m = max(0.24, min(frame_x2 - sx1_m - 0.006, mb.w))
                sy0_m = _nudge_blank_y(sx1_m, max(0.76, mb.y1), sw_m, sig_h, max_y2=0.978)
                last_sy = sy0_m
                for j, sl_t in enumerate(sig_lines):
                    yj = sy0_m + j * pitch_n
                    if yj + mb.font_h > 0.985:
                        break
                    last_sy = yj + mb.font_h
                    divs.append(
                        f'<div class="cf-line" data-clk-fit="1" data-layer="BLANK_FORM_STATIC" '
                        f'style="left:{sx1_m*100:.3f}%;top:{yj*100:.3f}%;width:{sw_m*100:.3f}%;height:{mb.font_h*100:.3f}%;'
                        f'font-family:{form_font};font-size:{f_pt}pt;font-weight:{600 if j == 0 else 400};color:{cap_c};'
                        f'text-align:{mb.align};overflow:hidden;">{_esc(sl_t)}</div>'
                    )
                if last_sy > sy0_m:
                    obstacles.append((sx1_m, sy0_m, sx1_m + sw_m, last_sy, "macro"))
            elif r_k == "bottom_terms_bar":
                f_pt = ppocr6_box_h_to_font_pt(mb.font_h, page_h_pt, min_pt=4.5, max_pt=6.6)
                bt_txt = f"TERMS AND CONDITIONS CONTINUED ON REVERSE — PAGE {g_pg.page_index + 1} OF {total_pages}"
                by_t = max(0.945, min(0.976, mb.y1))
                bx_t = max(frame_x1 + 0.005, min(0.55, mb.x1))
                bw_t = min(frame_x2 - bx_t, max(0.40, mb.w))
                divs.append(
                    f'<div class="cf-line" data-clk-fit="1" data-layer="BLANK_FORM_STATIC" '
                    f'style="left:{bx_t*100:.3f}%;top:{by_t*100:.3f}%;width:{bw_t*100:.3f}%;height:{mb.font_h*100:.3f}%;'
                    f'font-family:{form_font};font-size:{f_pt}pt;font-weight:400;color:{cap_c};'
                    f'text-align:{mb.align};overflow:hidden;">{_esc(bt_txt)}</div>'
                )
        return "".join(divs), obstacles

    def _render_clerk_blocks(
        g_pg: GuillotinePageRecord,
        clerk_blks: Sequence[ClerkBlockSpec],
        bg_obstacles: Sequence[tuple[float, float, float, float, str]],
    ) -> str:
        if blank_only:
            return ""
        gf = g_pg.global_frame
        fx1_min = max(0.022, float(gf.frame_x1) + 0.005)
        fx2_max = min(0.982, float(gf.frame_x2) - 0.005)
        fy2_max = min(0.982, float(gf.frame_y2) - 0.006)
        resolved = resolve_flat_tree_boxes(gf, g_pg.nodes)
        cargo_col_bands: dict[str, tuple[float, float]] = {
            nd.leaf_role: (resolved[ni][0], resolved[ni][2])
            for ni, nd in enumerate(g_pg.nodes)
            if nd.node_kind == "leaf" and nd.leaf_role.startswith("cargo_col_")
        }
        divs: list[str] = []
        occupied: list[tuple[float, float, float, float, str]] = list(bg_obstacles)

        def _resolve_ink_collisions(
            bx1: float,
            by1: float,
            bw: float,
            bh: float,
            *,
            cell_lock_x: tuple[float, float] | None = None,
            min_sep: float = 0.0040,
        ) -> tuple[float, float, float]:
            """Physical ink-on-paper non-overlap guard.

            CRITICAL INVARIANTS:
              1. NEVER kicks a Clerk block horizontally across a cell wall over a `caption` obstacle —
                 clerk entries ALWAYS step cleanly BELOW their own header caption!
              2. Strict `-0.010` horizontal clearance prevents adjacent tokens (`SURAT` + `Nov-12-2026`)
                 from touching and merging in PP-OCRv6 detection!
              3. Cell-locked roles stay inside `[cell_lock_x[0], cell_lock_x[1]]` horizontally.
            """
            lo_x = max(fx1_min, cell_lock_x[0]) if cell_lock_x is not None else fx1_min
            hi_x = min(fx2_max, cell_lock_x[1]) if cell_lock_x is not None else fx2_max
            x1 = max(lo_x, min(max(lo_x, hi_x - 0.040), bx1))
            w = max(0.040, min(hi_x - x1, bw))
            y1 = max(0.012, min(fy2_max - min(bh, 0.02), by1))
            for _ in range(20):
                hit = None
                for ox1, oy1, ox2, oy2, ok in occupied:
                    x_ov = min(x1 + w, ox2) - max(x1, ox1)
                    y_ov = min(y1 + bh, oy2) - max(y1, oy1)
                    # Require >= 0.010 horizontal breathing gap between non-caption text blocks!
                    x_thresh = 0.002 if ok == "caption" else -0.010
                    if x_ov > x_thresh and y_ov > -0.0015:
                        hit = (ox1, oy1, ox2, oy2, ok)
                        break
                if hit is None:
                    break
                ox1, oy1, ox2, oy2, ok = hit
                # Only attempt a horizontal right-shift for free (non-cell-locked) blocks hitting a narrow non-caption sibling!
                if (
                    cell_lock_x is None
                    and ok != "caption"
                    and abs(y1 - oy1) <= 0.012
                    and (ox2 - ox1) <= 0.30
                    and ox2 + 0.014 + min(w, 0.14) <= hi_x
                    and x1 >= ox1 - 0.015
                ):
                    x1 = ox2 + 0.014
                    w = min(w, hi_x - x1)
                elif oy2 + min_sep + bh <= fy2_max:
                    y1 = oy2 + min_sep
                elif cell_lock_x is None and x1 >= 0.45 and fx1_min + min(w, 0.36) < ox1 - 0.012:
                    # Crowded bottom-right footer -> step cleanly across to left half instead of overwriting ink!
                    x1 = fx1_min + 0.006
                    w = min(w, max(0.18, ox1 - x1 - 0.012))
                elif cell_lock_x is None and x1 < 0.45 and 0.52 + min(w, 0.36) <= hi_x and ox2 + 0.012 < 0.52:
                    x1 = 0.52
                    w = min(w, hi_x - x1)
                elif oy1 - min_sep - bh >= 0.014:
                    y1 = oy1 - min_sep - bh
                else:
                    y1 = max(0.014, min(fy2_max - bh, oy1 - min_sep - bh))
                    break
            return x1, y1, w

        # Place blocks top-to-bottom AND snap horizontally adjacent sibling Clerk blocks on the same row
        # (|y1_a - y1_b| <= 0.014, non-overlapping in x) to a crisp shared typewriter baseline!
        ordered_blks = sorted((b for b in clerk_blks if b.payload_items), key=lambda b: (b.y1, b.x1))
        row_snap_y: dict[int, float] = {}
        row_grps: list[list[int]] = []
        for idx_b, b in enumerate(ordered_blks):
            if b.role == "container_manifest_block":
                continue
            placed_g = False
            for grp in row_grps:
                ref_b = ordered_blks[grp[0]]
                if abs(b.y1 - ref_b.y1) <= 0.014 and all(
                    (b.x1 >= ordered_blks[j].x1 + ordered_blks[j].w - 0.01 or ordered_blks[j].x1 >= b.x1 + b.w - 0.01)
                    for j in grp
                ):
                    grp.append(idx_b)
                    placed_g = True
                    break
            if not placed_g:
                row_grps.append([idx_b])
        for grp in row_grps:
            if len(grp) >= 2:
                med_y = sorted(ordered_blks[i].y1 for i in grp)[len(grp) // 2]
                for i in grp:
                    row_snap_y[i] = med_y

        for idx_b, blk in enumerate(ordered_blks):
            blk_y1_use = row_snap_y.get(idx_b, blk.y1)
            pitch_n = blk.font_h * min(1.55, max(1.18, blk.pitch_ratio))
            is_ml = blk.n_lines >= 2 or len(blk.payload_items) >= 2
            f_pt = ppocr6_box_h_to_font_pt(
                blk.font_h,
                page_h_pt,
                pitch_norm=pitch_n,
                is_multiline=is_ml,
                min_pt=6.8 if blk.role != "container_manifest_block" else 6.5,
                max_pt=11.5 if blk.role == "carrier_name" else 9.4,
            )

            # A. Dedicated Container Manifest Block (all 5 authentic maritime layouts!)
            if blk.role == "container_manifest_block":
                ctrs = _parse_container_rows(blk.payload_items)
                if not ctrs:
                    continue
                mode = "column_aligned" if g_pg.page_index > 0 else clerk_style.cargo_layout_mode
                use_mono = mode == "edi_80col_mono" or clerk_style.clerk_font_family == "mono_edi"
                c_ff = "'Liberation Mono', 'Courier New', monospace" if use_mono else tf_css
                cols_present = [k for k in ("id", "size", "seal", "alloc", "vgm", "temp") if any(k in r for r in ctrs)]

                est_rows = len(ctrs) * (2 if mode == "hapag_stacked_ctr" else 1) + (1 if mode in ("column_aligned", "open_canvas_mid_table", "edi_80col_mono") else 0)
                est_h = est_rows * pitch_n + blk.font_h
                # Check collision on the FULL expanded container table width so columns NEVER overwrite goods_desc/marks!
                req_ctr_w = (
                    max(blk.w, min(fx2_max - fx1_min, 0.76))
                    if mode in ("column_aligned", "open_canvas_mid_table", "edi_80col_mono")
                    else max(blk.w, 0.42)
                )
                req_ctr_x1 = min(blk.x1, max(fx1_min, fx2_max - req_ctr_w))
                cx0, cy0, cw0 = _resolve_ink_collisions(req_ctr_x1, blk.y1, req_ctr_w, est_h)

                if mode == "hapag_stacked_ctr":
                    cur_y = cy0
                    for c_row in ctrs:
                        ln1 = "  ".join(v for k in ("id", "size", "alloc") if (v := c_row.get(k)))
                        ln2 = "  ".join(v for k in ("seal", "vgm", "temp") if (v := c_row.get(k)))
                        for j_sub, ltxt in enumerate(x for x in (ln1, ln2) if x):
                            divs.append(
                                f'<div class="cf-line" data-clk-fit="1" data-layer="GROUNDED_TARGET_ATOM" '
                                f'style="left:{cx0*100:.3f}%;top:{cur_y*100:.3f}%;width:{cw0*100:.3f}%;height:{blk.font_h*100:.3f}%;'
                                f'font-family:{c_ff};font-size:{f_pt}pt;font-weight:{700 if j_sub == 0 else tf_wt};color:#111;'
                                f'text-align:left;overflow:visible;">{_esc(ltxt)}</div>'
                            )
                            cur_y += pitch_n
                        cur_y += pitch_n * 0.25
                    occupied.append((cx0, cy0, cx0 + cw0, cur_y, "clerk"))
                    continue

                if mode == "inline_slash":
                    cur_y = cy0
                    for c_row in ctrs:
                        parts = [c_row[k] for k in cols_present if k in c_row]
                        chunks: list[str] = []
                        cur_p: list[str] = []
                        for p in parts:
                            if cur_p and len(" / ".join([*cur_p, p])) > 58:
                                chunks.append(" / ".join(cur_p))
                                cur_p = [p]
                            else:
                                cur_p.append(p)
                        if cur_p:
                            chunks.append(" / ".join(cur_p))
                        for j_sub, ch_txt in enumerate(chunks):
                            divs.append(
                                f'<div class="cf-line" data-clk-fit="1" data-layer="GROUNDED_TARGET_ATOM" '
                                f'style="left:{cx0*100:.3f}%;top:{cur_y*100:.3f}%;width:{cw0*100:.3f}%;height:{blk.font_h*100:.3f}%;'
                                f'font-family:{c_ff};font-size:{f_pt}pt;font-weight:{700 if j_sub == 0 else tf_wt};color:#111;'
                                f'text-align:left;overflow:visible;">{_esc(ch_txt)}</div>'
                            )
                            cur_y += pitch_n
                    occupied.append((cx0, cy0, cx0 + cw0, cur_y, "clerk"))
                    continue

                col_tracks: dict[str, tuple[float, float]] = {}
                use_native = (
                    mode in ("column_aligned", "rider_deferred")
                    and "cargo_col_container" in cargo_col_bands
                    and len(cargo_col_bands) >= len(cols_present)
                )
                if use_native:
                    used_r: set[str] = set()
                    all_lr = sorted(cargo_col_bands.items(), key=lambda kv: kv[1][0])
                    assign_ord = sorted(cols_present, key=lambda k: {"id": 0, "seal": 1, "alloc": 2, "vgm": 3, "size": 4, "temp": 5}.get(k, 9))
                    for ck in assign_ord:
                        chosen = next((p for p in _CTR_FLOW_COL_PREFS.get(ck, ()) if p in cargo_col_bands and p not in used_r), None)
                        if chosen is None:
                            chosen = next((rk for rk, _ in all_lr if rk not in used_r), None)
                        if chosen is not None:
                            used_r.add(chosen)
                            bx1_c, bx2_c = cargo_col_bands[chosen]
                            col_tracks[ck] = (bx1_c + 0.004, max(0.04, bx2_c - bx1_c - 0.008))
                    # Reject native tracks if any assigned column is too narrow (< 0.09) to avoid autofit crush!
                    if any(t[1] < 0.09 for t in col_tracks.values()):
                        col_tracks = {}
                        use_native = False
                if len(col_tracks) < len(cols_present):
                    col_tracks = {}
                    cw_tbl = max(cw0, min(fx2_max - cx0, 0.78))
                    tot_w = sum(_CTR_COL_WEIGHTS.get(k, 1.0) for k in cols_present) or 1.0
                    cx_cur = cx0
                    for ck in cols_present:
                        cw_k = cw_tbl * (_CTR_COL_WEIGHTS.get(ck, 1.0) / tot_w)
                        col_tracks[ck] = (cx_cur, max(0.06, cw_k - 0.006))
                        cx_cur += cw_k

                cur_y = cy0
                if not use_native and len(cols_present) >= 2:
                    hdr_pt = max(5.2, min(6.6, f_pt * 0.85))
                    for ck in cols_present:
                        cx1_c, cw_c = col_tracks[ck]
                        divs.append(
                            f'<div class="cf-line" data-clk-fit="1" data-layer="BLANK_FORM_STATIC" data-caption="1" '
                            f'style="left:{cx1_c*100:.3f}%;top:{cur_y*100:.3f}%;width:{cw_c*100:.3f}%;height:{blk.font_h*100:.3f}%;'
                            f'font-family:{form_font};font-size:{hdr_pt:.2f}pt;font-weight:700;color:{cap_c};'
                            f'border-bottom:0.5px solid {border_c};text-align:left;overflow:hidden;">{_CTR_COL_HEADERS[ck]}</div>'
                        )
                    cur_y += max(pitch_n, 0.0125)

                for c_row in ctrs:
                    for ck in cols_present:
                        val = c_row.get(ck)
                        if not val:
                            continue
                        cx1_c, cw_c = col_tracks[ck]
                        fw_c = "700" if ck == "id" else tf_wt
                        divs.append(
                            f'<div class="cf-line" data-clk-fit="1" data-layer="GROUNDED_TARGET_ATOM" '
                            f'style="left:{cx1_c*100:.3f}%;top:{cur_y*100:.3f}%;width:{cw_c*100:.3f}%;height:{blk.font_h*100:.3f}%;'
                            f'font-family:{c_ff};font-size:{f_pt}pt;font-weight:{fw_c};color:#111;'
                            f'text-align:left;overflow:visible;">{_esc(val)}</div>'
                        )
                    cur_y += pitch_n
                min_cx = min(t[0] for t in col_tracks.values())
                max_cx = max(t[0] + t[1] for t in col_tracks.values())
                occupied.append((min_cx, cy0, max_cx, cur_y, "clerk"))
                continue

            # B. General Coherent Aligned Clerk Blocks (Parties, Goods, Refs, Route, Execution, Remarks)
            # Keep cell-locked blocks strictly within their own Stage 1A leaf cell horizontally AND give them
            # full available cell width so long vessel/port/address lines never get autofit-crushed!
            hb_w = blk.home_box[2] - blk.home_box[0]
            hb_h = blk.home_box[3] - blk.home_box[1]
            is_locked_cell = blk.role in CELL_LOCKED_CLERK_ROLES and hb_w < 0.78 and hb_h < 0.72
            cell_lock_x = (blk.home_box[0] + 0.004, blk.home_box[2] - 0.004) if is_locked_cell else None
            # Snap left-aligned cell-locked blocks cleanly to cell left padding when close (reduces x1_column_bins!)
            blk_x1_use = (
                (blk.home_box[0] + 0.006)
                if (is_locked_cell and blk.align == "left" and abs(blk.x1 - blk.home_box[0]) <= 0.045)
                else blk.x1
            )
            avail_right = (cell_lock_x[1] - blk_x1_use) if cell_lock_x is not None else (fx2_max - blk_x1_use)
            bx_w_eff = max(0.06, min(avail_right, max(blk.w, avail_right * 0.96 if is_locked_cell else blk.w)))

            # Single-line atomic fields (dates, ports, vessels, B/L no) MUST NOT wrap across 2 lines (prevents splitting dates!)
            _no_wrap_roles = {
                "bl_number", "booking_no", "vessel_voyage_block", "vessel_only_block", "voyage_only_block",
                "place_receipt_block", "port_loading_block", "port_discharge_block", "sob_stamp_block",
                "freight_terms_block", "freight_place_block", "issue_combined_block", "issue_place_block",
                "issue_date_block", "num_originals_block", "service_mode_block",
            }
            cpl = max(14, int((bx_w_eff * page_w_pt) / max(2.2, f_pt * 0.56)))
            render_lines: list[tuple[str, bool]] = []
            for k_sub, val in blk.payload_items:
                is_b = (
                    k_sub in ("name", "bl_number", "carrier_name", "also_notify")
                    or blk.role in ("bl_number", "carrier_name", "freight_terms_block")
                )
                if blk.role not in _no_wrap_roles and (k_sub in ("addr", "desc", "marks", "dg") or len(val) > int(cpl * 1.04)):
                    for wl in _wrap_text_to_chars(val, cpl):
                        render_lines.append((wl, is_b))
                else:
                    render_lines.append((val, is_b))

            # Estimate TRUE physical ink width (critical for `overflow:visible` non-overlap tracking!)
            max_line_chars = max((len(t) for t, _ in render_lines), default=4)
            est_ink_w = (max_line_chars * f_pt * 0.58) / page_w_pt
            # For unwrapped single-line roles (e.g., SOB date, Issue Place+Date), widen box cleanly to fit!
            if blk.role in _no_wrap_roles:
                bx_w_eff = max(bx_w_eff, min(avail_right if is_locked_cell else (fx2_max - blk_x1_use), est_ink_w + 0.012))

            eff_pitch = pitch_n
            if len(render_lines) > 1 and blk.h > 0.02:
                need_h = (len(render_lines) - 1) * eff_pitch + blk.font_h
                if need_h > blk.h + 0.012:
                    # NEVER compress vertical pitch below 1.18 * font_h (guarantees >= 22% PP-OCRv6 air gap!)
                    eff_pitch = max(blk.font_h * 1.18, (blk.h + 0.010 - blk.font_h) / (len(render_lines) - 1))
                    f_pt = max(6.6, min(f_pt, round(eff_pitch * page_h_pt * 0.78, 2)))
            actual_h = (len(render_lines) - 1) * eff_pitch + blk.font_h
            occ_w_req = max(bx_w_eff, min(fx2_max - blk_x1_use, est_ink_w + 0.008))
            px1_r, py1_r, pw_r = _resolve_ink_collisions(
                blk_x1_use, blk_y1_use, occ_w_req, actual_h, cell_lock_x=cell_lock_x
            )

            is_remarks = blk.role.startswith("cargo_remarks_")
            lyr_attr = "CLERK_AUXILIARY_TYPED" if is_remarks else "GROUNDED_TARGET_ATOM"
            col_hex = accent_c if blk.role == "carrier_name" else "#111"
            ff_blk = form_font if blk.role == "carrier_name" else tf_css

            last_by2 = py1_r
            for j, (ltxt, is_b) in enumerate(render_lines):
                yj = py1_r + j * eff_pitch
                if yj + blk.font_h > 0.992:
                    break
                last_by2 = yj + blk.font_h
                fw = "700" if is_b else tf_wt
                ovf = "overflow:visible;" if lyr_attr == "GROUNDED_TARGET_ATOM" else "overflow:hidden;"
                divs.append(
                    f'<div class="cf-line" data-clk-fit="1" data-layer="{lyr_attr}" '
                    f'style="left:{px1_r*100:.3f}%;top:{yj*100:.3f}%;width:{pw_r*100:.3f}%;height:{blk.font_h*100:.3f}%;'
                    f'font-family:{ff_blk};font-size:{f_pt}pt;font-weight:{fw};color:{col_hex};'
                    f'text-align:{blk.align};{ovf}">{_esc(ltxt)}</div>'
                )
            if last_by2 > py1_r:
                # Register the TRUE rendered horizontal footprint (prevents overflow:visible collisions!)
                true_x2 = min(fx2_max, px1_r + max(pw_r, est_ink_w))
                occupied.append((px1_r, py1_r, true_x2, last_by2, "clerk"))

        # Authentic target-consistent Cargo Totals / Page Summary strip inside `cargo_totals_bar` leaf (when present on P0)
        if g_pg.page_index == 0:
            for ni, nd in enumerate(g_pg.nodes):
                if nd.node_kind == "leaf" and nd.leaf_role == "cargo_totals_bar":
                    tx1, ty1, tx2, ty2 = resolved[ni]
                    if ty2 - ty1 >= 0.022 and tx2 - tx1 >= 0.45:
                        ctrs_all = target.get("containerInformation") or []
                        t_chips = [
                            f"TOTAL CONTAINERS: {len(ctrs_all)}" if ctrs_all else "CARRIER RECEIPT: CARGO AS DECLARED",
                            f"PAGE 1 OF {total_pages}",
                            "ORIGINAL" if neg_raw == "negotiable" else "NON-NEGOTIABLE COPY",
                        ]
                        ty_r = max(ty1 + 0.011, min(ty2 - 0.012, ty1 + (ty2 - ty1) * 0.46))
                        cw_t = (tx2 - tx1 - 0.012) / len(t_chips)
                        for j, ch_s in enumerate(t_chips):
                            cx_t = tx1 + 0.006 + j * cw_t
                            hit_t = any(
                                min(cx_t + cw_t - 0.006, ox2) > max(cx_t, ox1)
                                and min(ty_r + 0.010, oy2) > max(ty_r, oy1)
                                for ox1, oy1, ox2, oy2, _ in occupied
                            )
                            if hit_t:
                                continue
                            divs.append(
                                f'<div class="cf-line" data-clk-fit="1" data-layer="CLERK_AUXILIARY_TYPED" '
                                f'style="left:{cx_t*100:.3f}%;top:{ty_r*100:.3f}%;width:{max(0.06, cw_t - 0.008)*100:.3f}%;height:0.950%;'
                                f'font-family:{tf_css};font-size:6.8pt;font-weight:{tf_wt};color:#111;'
                                f'text-align:left;overflow:hidden;">{_esc(ch_s)}</div>'
                            )
                    break
        return "".join(divs)

    pages_html: list[str] = []
    for g_pg, lcaps, mblks, cblks in pages_data:
        bg, bg_obs = _render_blank_form(g_pg, lcaps, mblks)
        fg = _render_clerk_blocks(g_pg, cblks, bg_obs)
        pages_html.append(f"<section class='cf-page' data-page='{g_pg.page_index}'>{bg}{fg}</section>")

    doc_html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'/><style>"
        f"@page {{ size: {page_w_mm:.1f}mm {page_h_mm:.1f}mm; margin: 0; }}"
        "* { box-sizing: border-box; }"
        "html,body { margin:0; padding:0; background:#fff; color:#111; }"
        f"body {{ font-family: {form_font}; }}"
        f".cf-page {{ position:relative; width:{page_w_mm:.1f}mm; height:{page_h_mm:.1f}mm; page-break-after:always; overflow:hidden; }}"
        ".cf-page:last-child { page-break-after:auto; }"
        ".cf-wall { position:absolute; pointer-events:none; }"
        ".cf-line { position:absolute; line-height:1.06; white-space:nowrap; overflow:visible; }"
        ".cf-rot { transform:rotate(-90deg); transform-origin:left top; white-space:nowrap; }"
        "</style></head><body><!-- FLOW_V62_DECOUPLED_BLOCK_REALIZER -->"
        f"{''.join(pages_html)}</body></html>"
    )
    meta = {
        "renderer": "decoupled_block_realizer_v1",
        "palette": pal["name"],
        "clerk_style": clerk_style.to_dict(),
        "total_pages": total_pages,
    }
    return doc_html, meta
