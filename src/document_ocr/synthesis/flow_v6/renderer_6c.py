"""Stage 6C: Thin Obedient Flow v6 HTML/CSS Renderer (Zero Layout Overrides).

Takes a Stage 6A `DocumentPresentationPlan` + Stage 6B `FlowV6DiT` continuous outputs
`(global_frame, elements)` + a shipment `target` dict and emits crisp, print-ready
multi-page HTML+CSS directly honoring the learned coordinates, parent-relative table
column geometry, font sizes (`>= 5.2 pt` floor), line heights, alignment, and borders.

Design invariants:
  1. Never overrides learned coordinates with hardcoded grid templates.
  2. Minimal deterministic post-ODE track snapping (`snap_shared_tracks`) + 2D sibling
     non-overlap projection (`project_sibling_non_overlap`) ONLY when raw ODE boxes
     drift off shared tracks or collide (preserves parent containment and table columns).
  3. 100% verbatim leaf rendering for every present R35 shipment fact group, reusing
     the canonical `direct_layout` themes, UNLK caption banks, party-ID/address/seal/
     package formatters, and container-aware legal clause builders (DRY).
  4. Emits `FLOW_V6_FIT_MARKER` (`data-v6-fit="1"`) + `FLOW_V6_FIT_JS` so headless
     Chromium measures exact physical DOM clip/overflow rates with zero silent drops.
  5. Leaves legacy Jinja and `html_realizer.py` completely untouched as control.
"""

from __future__ import annotations

import html
import math
import random
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from document_ocr.synthesis.direct_layout.html_realizer import (
    THEMES,
    V30_DG_HC_MAP,
    HtmlTheme,
    _format_country_surface,
    _format_eq_size_type,
    _format_hs_surface,
    _format_party_id_line,
    _format_pkg_surface,
    _format_seal_html,
    _wrap_address_lines,
)
from document_ocr.synthesis.direct_layout.open_vocab_entities import (
    PROCEDURAL_FREIGHT_CHARGE_ITEMS,
    compose_particulars_disclaimer,
    compose_witness_clause,
    sample_modular_legal_clauses,
)
from document_ocr.synthesis.flow_v6.bounds import FLOW_V6_FIT_MARKER
from document_ocr.synthesis.flow_v6.planner_6a import DocumentPresentationPlan, PlannedElementSpec
from document_ocr.synthesis.flow_v6.schema import (
    denormalize_aspect,
    denormalize_font_pt,
    denormalize_line_height,
)

_THEMES_BY_STYLE: dict[str, tuple[HtmlTheme, ...]] = {
    style: tuple(t for t in THEMES.values() if t.form_style == style)
    for style in ("ruled_grid", "semi_ruled", "open_text")
}
_ALL_THEMES: tuple[HtmlTheme, ...] = tuple(THEMES.values())

_UNIT_SURFACES: dict[str, tuple[str, ...]] = {
    "kilogram": ("KGS", "KG", "KGM"),
    "metric_tonne": ("MT", "MTS"),
    "pound": ("LBS", "LB"),
    "cubic_metre": ("CBM", "M3", "MTQ"),
}

_PARTY_CAPTIONS: dict[str, tuple[str, ...]] = {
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
    "deliveryAgent": (
        "DELIVERY AGENT",
        "FOR DELIVERY OF GOODS PLEASE APPLY TO",
        "DESTINATION AGENT",
        "PORT OF DISCHARGE AGENT",
    ),
    "forwardingAgent": (
        "FORWARDING AGENT",
        "FORWARDING AGENT - REFERENCES",
        "EXPORT FORWARDER",
    ),
    "consolidator": ("CONSOLIDATOR", "CONSOLIDATION AGENT"),
}

_TABLE_HDR_VARIANTS: dict[str, tuple[str, ...]] = {
    "marks": ("MARKS & NUMBERS", "MARKS AND NOS.", "MARKS & NOS."),
    "packages": ("NO. OF PKGS", "NO. & KIND OF PACKAGES", "PACKAGES"),
    "description": (
        "DESCRIPTION OF PACKAGES AND GOODS",
        "DESCRIPTION OF GOODS",
        "PARTICULARS FURNISHED BY SHIPPER",
    ),
    "weight": ("GROSS WEIGHT", "GROSS WEIGHT (KGS)", "WEIGHT"),
    "measurement": ("MEASUREMENT", "MEASUREMENT (CBM)", "VOLUME"),
    "container_id": ("CONTAINER NO.", "CONTAINER / SEAL NO.", "EQUIPMENT NO."),
    "seal": ("SEAL NO.", "SEAL NUMBER", "SEALS"),
    "other": ("PARTICULARS", "REMARKS"),
}

_DEFAULT_LEGAL_PARAGRAPHS: tuple[str, ...] = (
    "RECEIVED by the Carrier from the Shipper in apparent good order and condition unless "
    "otherwise indicated herein, the Goods, or the packages said to contain "
    "the cargo herein mentioned, to be carried subject to all terms and conditions hereof.",
    "In witness whereof the number of original Bills of Lading stated herein have been signed, "
    "all of this tenor and date, one of which being accomplished the others to stand void. "
    "Merchant's attention is drawn to the law, jurisdiction, and liability clauses.",
    "SHIPPER'S LOAD, STOW, WEIGHT AND COUNT. Carrier has not checked the contents, weight, "
    "quantity, quality, or condition of the goods and assumes no liability for discrepancies therein.",
    "Freight and charges payable in accordance with tariff and booking confirmation. General "
    "Average shall be adjusted, stated and settled according to York-Antwerp Rules.",
)


@dataclass(frozen=True)
class RealizedBox:
    """Resolved box in parent-relative `[x1, y1, x2, y2]` inside `[0, 1]` plus typography."""

    x1: float
    y1: float
    x2: float
    y2: float
    font_pt: float
    line_height: float
    pad_px: float
    text_align: str


def _cont_vec_to_box(vec: np.ndarray) -> RealizedBox:
    cx, cy, w, h = (
        float(vec[0]),
        float(vec[1]),
        max(0.02, float(vec[2])),
        max(0.015, float(vec[3])),
    )
    x1 = max(0.0, min(1.0 - 0.02, cx - 0.5 * w))
    y1 = max(0.0, min(1.0 - 0.015, cy - 0.5 * h))
    x2 = min(1.0, max(x1 + 0.02, cx + 0.5 * w))
    y2 = min(1.0, max(y1 + 0.015, cy + 0.5 * h))
    font_pt = denormalize_font_pt(float(vec[4]))
    lh = denormalize_line_height(float(vec[5]))
    pad_px = 1.0 + max(0.0, min(1.0, float(vec[6]))) * 4.0
    al, ac, ar = float(vec[7]), float(vec[8]), float(vec[9])
    if ar > al and ar >= ac:
        align = "right"
    elif ac > al and ac > ar:
        align = "center"
    else:
        align = "left"
    return RealizedBox(
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        font_pt=font_pt,
        line_height=lh,
        pad_px=pad_px,
        text_align=align,
    )


def snap_shared_tracks(
    boxes: list[RealizedBox],
    elements: tuple[PlannedElementSpec, ...] | list[PlannedElementSpec],
    *,
    top_level_snap_tol: float = 0.045,
) -> list[RealizedBox]:
    """Snap ODE-jittered shared column tracks cleanly without overriding learned macro layout.

    1. Inside every `cargo_table` parent (`parent_idx >= 0`), align `cargo_col_header` and
       `cargo_col_body` pairs on the same `track_x_group` to exact shared `[x1, x2]`, and
       ensure adjacent columns partition `[0, 1]` horizontally without colliding.
    2. For top-level siblings (`parent_idx == -1`) sharing `track_x_group`, gently pull
       near-aligned left edges (`|x1 - mean_x1| <= top_level_snap_tol`) onto a crisp shared
       vertical grid line while preserving box widths.
    """
    cur = list(boxes)

    # 1. Table child columns: pair header + body by (parent_idx, track_x_group)
    table_children: dict[int, dict[int, list[int]]] = {}
    for idx, el in enumerate(elements):
        if el.parent_idx >= 0:
            table_children.setdefault(el.parent_idx, {}).setdefault(el.track_x_group, []).append(
                idx
            )

    for _p_idx, col_groups in table_children.items():
        # Order columns left-to-right by their learned mean center x (preserves Flow ordering)
        ordered_tracks = sorted(
            col_groups.keys(),
            key=lambda trk: float(
                np.mean([(cur[i].x1 + cur[i].x2) * 0.5 for i in col_groups[trk]])
            ),
        )
        # Compute clean non-overlapping column x-intervals proportional to learned widths
        raw_ws: list[float] = []
        for trk in ordered_tracks:
            idxs = col_groups[trk]
            w_mean = float(np.mean([max(0.05, cur[i].x2 - cur[i].x1) for i in idxs]))
            # Guarantee marks/description columns get healthy share if ODE squeezed them narrowly
            roles = {elements[i].column_role for i in idxs}
            if "description" in roles:
                w_mean = max(w_mean, 0.34)
            elif "marks" in roles:
                w_mean = max(w_mean, 0.14)
            elif "container_id" in roles:
                w_mean = max(w_mean, 0.16)
            else:
                w_mean = max(w_mean, 0.10)
            raw_ws.append(w_mean)
        tot_w = sum(raw_ws) or 1.0
        col_spans: dict[int, tuple[float, float]] = {}
        x_cursor = 0.0
        for trk, rw in zip(ordered_tracks, raw_ws, strict=True):
            frac = rw / tot_w
            x2_next = min(1.0, x_cursor + frac)
            col_spans[trk] = (x_cursor, x2_next)
            x_cursor = x2_next
        if ordered_tracks:
            last_trk = ordered_tracks[-1]
            col_spans[last_trk] = (col_spans[last_trk][0], 1.0)

        # Shared header bottom edge across all columns of this table (room for 2-line headers)
        hdr_y2s = [
            cur[i].y2
            for idxs in col_groups.values()
            for i in idxs
            if elements[i].node_type == "cargo_col_header"
        ]
        hdr_h = (
            max(0.095, min(0.15, float(np.median(hdr_y2s))))
            if hdr_y2s
            else 0.10
        )
        for trk, idxs in col_groups.items():
            cx1, cx2 = col_spans[trk]
            for i in idxs:
                b = cur[i]
                if elements[i].node_type == "cargo_col_header":
                    cur[i] = RealizedBox(
                        cx1, 0.0, cx2, hdr_h, b.font_pt, b.line_height, b.pad_px, b.text_align
                    )
                else:
                    cur[i] = RealizedBox(
                        cx1,
                        hdr_h,
                        cx2,
                        1.0,
                        b.font_pt,
                        b.line_height,
                        b.pad_px,
                        b.text_align,
                    )

    # 2. Top-level siblings sharing track_x_group: crisp left-edge snap within tolerance
    top_tracks: dict[int, list[int]] = {}
    for idx, el in enumerate(elements):
        if el.parent_idx < 0:
            top_tracks.setdefault(el.track_x_group, []).append(idx)
    for idxs in top_tracks.values():
        if len(idxs) < 2:
            continue
        med_x1 = float(np.median([cur[i].x1 for i in idxs]))
        for i in idxs:
            b = cur[i]
            if abs(b.x1 - med_x1) <= top_level_snap_tol:
                w = b.x2 - b.x1
                nx1 = max(0.0, min(1.0 - 0.02, med_x1))
                nx2 = min(1.0, max(nx1 + 0.02, nx1 + w))
                cur[i] = RealizedBox(
                    nx1, b.y1, nx2, b.y2, b.font_pt, b.line_height, b.pad_px, b.text_align
                )

    return cur


_TAG_BREAK_RE = re.compile(r"<br\s*/?>|</div>|</tr>", re.I)
_TAG_STRIP_RE = re.compile(r"<[^>]+>")


def _measure_html_content_lines(html_snippet: str) -> tuple[list[str], int]:
    """Extract rendered plain-text lines and longest-word length from an HTML snippet."""
    raw = _TAG_BREAK_RE.sub("\n", html_snippet)
    raw = re.sub(r"</t[hd]>\s*<t[hd][^>]*>", " | ", raw, flags=re.I)
    plain = html.unescape(_TAG_STRIP_RE.sub("", raw))
    lines = [ln.strip() for ln in plain.splitlines() if ln.strip()]
    max_word = max((len(w) for ln in lines for w in ln.split()), default=0)
    return lines, max_word


def _estimate_needed_height_pt(lines: list[str], box_w_pt: float, font_pt: float, lh: float) -> float:
    if not lines:
        return font_pt * lh + 4.0
    eff_w = max(24.0, box_w_pt - 6.0)
    chars_per_line = max(6.0, eff_w / (font_pt * 0.57))
    tot_lines = 0
    for ln in lines:
        tot_lines += max(1, math.ceil(len(ln) / chars_per_line))
    return tot_lines * font_pt * lh + 5.0


def _fit_boxes_and_min_heights(
    boxes: list[RealizedBox],
    elements: tuple[PlannedElementSpec, ...] | list[PlannedElementSpec],
    rendered_html: list[str],
    *,
    frame_w_pt: float,
    frame_h_pt: float,
) -> tuple[list[RealizedBox], list[float]]:
    """Enforce degenerate-sliver floor + choose legible font_pt in [5.2, bx.font_pt] per box.

    Never overrides non-degenerate Flow v6 coordinates; ONLY rescues physically unprintable
    slivers (e.g. w < 0.09) and picks a crisp typography size inside [5.2 pt, learned_pt]
    so every box fits cleanly without clipping.
    """
    out: list[RealizedBox] = []
    min_hs: list[float] = []
    for i, (el, bx) in enumerate(zip(elements, boxes, strict=True)):
        if el.parent_idx >= 0:
            # Child table column: fit font inside parent's real table dimensions
            parent_bx = boxes[el.parent_idx]
            pw_pt = max(40.0, (parent_bx.x2 - parent_bx.x1) * frame_w_pt)
            ph_pt = max(40.0, (parent_bx.y2 - parent_bx.y1) * frame_h_pt)
            cw_pt = max(24.0, (bx.x2 - bx.x1) * pw_pt)
            ch_pt = max(10.0, (bx.y2 - bx.y1) * ph_pt)
            lines, _ = _measure_html_content_lines(rendered_html[i])
            cap_pt = 7.4 if el.node_type == "cargo_col_header" else 8.4
            f_pt = min(bx.font_pt, cap_pt)
            lh = min(bx.line_height, 1.18)
            while f_pt > 5.25 and _estimate_needed_height_pt(lines, cw_pt, f_pt, lh) > ch_pt:
                f_pt = max(5.2, f_pt - 0.3)
                lh = max(1.06, lh - 0.02)
            out.append(
                RealizedBox(
                    bx.x1, bx.y1, bx.x2, bx.y2, f_pt, lh, min(bx.pad_px, 2.0), bx.text_align
                )
            )
            min_hs.append(bx.y2 - bx.y1)
            continue

        if el.node_type == "cargo_table":
            out.append(bx)
            min_hs.append(max(0.22, bx.y2 - bx.y1))
            continue

        lines, max_word = _measure_html_content_lines(rendered_html[i])
        # Degenerate-sliver rescue ONLY if Flow predicted an impossibly narrow strip
        x1, y1, x2, y2 = bx.x1, bx.y1, bx.x2, bx.y2
        w_cur = x2 - x1
        min_w_pt = max(62.0, min(140.0, max_word * 5.2 * 0.62 + 12.0))
        min_w_frac = min(0.45, min_w_pt / max(frame_w_pt, 100.0))
        if lines and w_cur < min_w_frac:
            cx = 0.5 * (x1 + x2)
            x1 = max(0.0, min(1.0 - min_w_frac, cx - 0.5 * min_w_frac))
            x2 = min(1.0, x1 + min_w_frac)

        w_pt = (x2 - x1) * frame_w_pt
        h_pt = (y2 - y1) * frame_h_pt
        cap_pt = (
            10.5
            if el.node_type == "header_banner"
            else (7.2 if el.node_type == "legal_filler_block" else 9.0)
        )
        # Account for internal multi-column grids/tables needing slightly more vertical breathing room
        is_grid = "v6-exec-grid" in rendered_html[i]
        is_mini_tbl = "v6-mini-tbl" in rendered_html[i]
        eff_w_pt = (0.48 * w_pt) if is_grid else (0.82 * w_pt if is_mini_tbl else w_pt)
        eff_lines = lines[: max(1, (len(lines) + 1) // 2)] if is_grid else lines
        pad_extra_pt = 6.0 if is_mini_tbl else 0.0
        f_pt = min(bx.font_pt, cap_pt)
        lh = min(bx.line_height, 1.22)
        while (
            f_pt > 5.25
            and (_estimate_needed_height_pt(eff_lines, eff_w_pt, f_pt, lh) + pad_extra_pt) > h_pt
        ):
            f_pt = max(5.2, f_pt - 0.3)
            lh = max(1.06, lh - 0.02)

        req_h_52 = (
            _estimate_needed_height_pt(eff_lines, eff_w_pt, 5.2, 1.08) + pad_extra_pt
        ) / max(frame_h_pt, 100.0)
        req_h_52 = min(0.35, max(0.020, req_h_52))
        if (y2 - y1) < req_h_52:
            y2 = min(1.0, y1 + req_h_52)
            if (y2 - y1) < req_h_52:
                y1 = max(0.0, y2 - req_h_52)

        out.append(
            RealizedBox(
                x1, y1, x2, y2, f_pt, lh, min(bx.pad_px, 2.2), bx.text_align
            )
        )
        min_hs.append(req_h_52)
    return out, min_hs


def project_sibling_non_overlap(
    boxes: list[RealizedBox],
    parent_idxs: list[int],
    *,
    min_heights: list[float] | None = None,
    max_iters: int = 16,
    min_gap: float = 0.004,
) -> list[RealizedBox]:
    """Minimal 2D push-apart resolving sibling overlaps while preserving table columns & content heights."""
    cur = list(boxes)
    groups: dict[int, list[int]] = {}
    for idx, p_idx in enumerate(parent_idxs):
        groups.setdefault(p_idx, []).append(idx)

    for _ in range(max_iters):
        moved = False
        for p_idx, members in groups.items():
            if p_idx >= 0:
                continue  # Table columns already partitioned cleanly in `snap_shared_tracks`
            ordered = sorted(members, key=lambda i: (cur[i].y1, cur[i].x1))
            for a_pos in range(len(ordered)):
                i = ordered[a_pos]
                bi = cur[i]
                for b_pos in range(a_pos + 1, len(ordered)):
                    j = ordered[b_pos]
                    bj = cur[j]
                    x_ov = min(bi.x2, bj.x2) - max(bi.x1, bj.x1)
                    y_ov = min(bi.y2, bj.y2) - max(bi.y1, bj.y1)
                    if x_ov <= 0.012 or y_ov <= 0.002:
                        continue
                    # Resolve along the axis of smaller overlap (side-by-side vs stacked)
                    min_w = min(bi.x2 - bi.x1, bj.x2 - bj.x1)
                    min_h = min(bi.y2 - bi.y1, bj.y2 - bj.y1)
                    if (x_ov / max(min_w, 1e-4)) < (y_ov / max(min_h, 1e-4)) and (
                        abs(bi.x1 - bj.x1) > 0.14
                    ):
                        left_i, right_i = (i, j) if bi.x1 <= bj.x1 else (j, i)
                        bl, br = cur[left_i], cur[right_i]
                        mid_x = 0.5 * (bl.x2 + br.x1)
                        new_lx2 = max(bl.x1 + 0.12, mid_x - 0.5 * min_gap)
                        new_rx1 = min(br.x2 - 0.12, new_lx2 + min_gap)
                        if new_rx1 > new_lx2:
                            cur[left_i] = RealizedBox(
                                bl.x1,
                                bl.y1,
                                new_lx2,
                                bl.y2,
                                bl.font_pt,
                                bl.line_height,
                                bl.pad_px,
                                bl.text_align,
                            )
                            cur[right_i] = RealizedBox(
                                new_rx1,
                                br.y1,
                                br.x2,
                                br.y2,
                                br.font_pt,
                                br.line_height,
                                br.pad_px,
                                br.text_align,
                            )
                            bi = cur[i]
                            moved = True
                            continue
                    # Vertical separation protecting each box's minimum content height
                    push = (bi.y2 - bj.y1) + min_gap
                    if push > 0.0:
                        req_hi = min_heights[i] if min_heights is not None else 0.025
                        req_hj = min_heights[j] if min_heights is not None else 0.025
                        spare_i = max(0.0, (bi.y2 - bi.y1) - req_hi)
                        trim = min(0.55 * push, spare_i)
                        new_bi_y2 = bi.y2 - trim
                        new_bj_y1 = min(1.0 - req_hj, new_bi_y2 + min_gap)
                        new_bj_y2 = min(
                            1.0, max(new_bj_y1 + req_hj, bj.y2 + max(0.0, new_bj_y1 - bj.y1))
                        )
                        cur[i] = RealizedBox(
                            bi.x1,
                            bi.y1,
                            bi.x2,
                            new_bi_y2,
                            bi.font_pt,
                            bi.line_height,
                            bi.pad_px,
                            bi.text_align,
                        )
                        cur[j] = RealizedBox(
                            bj.x1,
                            new_bj_y1,
                            bj.x2,
                            new_bj_y2,
                            bj.font_pt,
                            bj.line_height,
                            bj.pad_px,
                            bj.text_align,
                        )
                        bi = cur[i]
                        moved = True
        if not moved:
            break
    return cur


def _esc(val: Any) -> str:
    return html.escape(str(val or "").strip(), quote=True)


def _format_unit(unit_raw: Any, rng: random.Random) -> str:
    u = str(unit_raw or "").strip()
    if not u:
        return "KGS"
    opts = _UNIT_SURFACES.get(u.lower())
    if opts:
        return rng.choice(opts)
    return u


def _format_measure_v6(measure: Mapping[str, Any] | None, rng: random.Random) -> str:
    if not isinstance(measure, Mapping) or measure.get("value") is None:
        return ""
    val = measure["value"]
    unit_raw = str(measure.get("unit") or "").strip()
    unit_s = _format_unit(unit_raw, rng)
    if isinstance(val, float) and unit_raw.lower() in _UNIT_SURFACES:
        val_s = f"{val:,.3f}" if abs(val - round(val)) > 1e-6 else f"{val:,.2f}"
    else:
        val_s = str(val)
    return f"{val_s} {unit_s}".strip()


def _format_location_v6(loc: Mapping[str, Any] | None, rng: random.Random) -> str:
    if not isinstance(loc, Mapping):
        return ""
    nm = str(loc.get("name") or "").strip()
    cty = str(loc.get("country") or "").strip()
    if nm and cty:
        c_surf = _format_country_surface(cty, nm, rng)
        return f"{nm}, {c_surf}" if c_surf.upper() not in nm.upper() else nm
    return nm or cty


def _is_bank_or_to_order(party: Mapping[str, Any] | None) -> bool:
    if not isinstance(party, Mapping):
        return True
    nm = str(party.get("name") or "").upper()
    return (not nm.strip()) or any(
        w in nm for w in ("TO ORDER", "TO THE ORDER", "BANK")
    )


def _format_party_html(
    role_key: str,
    party: Mapping[str, Any] | None,
    *,
    rng: random.Random,
    emit_ids_in_box: bool = True,
    title_override: str | None = None,
) -> str:
    if not isinstance(party, Mapping) or not party:
        return ""
    cap_pool = _PARTY_CAPTIONS.get(role_key, (role_key.upper(),))
    title = title_override or rng.choice(cap_pool)
    lines: list[str] = []
    if party.get("name"):
        lines.append(f"<strong>{_esc(party['name'])}</strong>")
    if party.get("addressLine"):
        for a_ln in _wrap_address_lines(str(party["addressLine"]), max_line_chars=42):
            lines.append(_esc(a_ln))
    if emit_ids_in_box:
        p_country = str(party.get("country") or "")
        for pid in party.get("partyIdentifiers") or []:
            if isinstance(pid, Mapping) and pid.get("value"):
                if pid.get("identifierType"):
                    lines.append(
                        _esc(_format_party_id_line(pid, p_country, "", rng, role_key=role_key))
                    )
                else:
                    ptype = str(pid.get("type") or "ID").replace("_", " ")
                    lines.append(f"{_esc(ptype)}: {_esc(pid['value'])}")
    cd = party.get("contactDetails") or {}
    if isinstance(cd, Mapping):
        if cd.get("contactName"):
            cn_lbl = rng.choice(("ATTN:", "CONTACT:", "PIC:"))
            lines.append(f"{cn_lbl} {_esc(cd['contactName'])}")
        for ph in cd.get("phoneNumbers") or []:
            ph_lbl = rng.choice(("TEL:", "PHONE:", "T:"))
            lines.append(f"{ph_lbl} {_esc(ph)}")
        for em in cd.get("emailAddresses") or []:
            em_lbl = rng.choice(("EMAIL:", "E-MAIL:", "MAIL:"))
            lines.append(f"{em_lbl} {_esc(em)}")
        for wb in cd.get("websiteUrls") or []:
            lines.append(_esc(wb))
    if not lines:
        return ""
    return (
        f"<div class='v6-cap'>{_esc(title)}</div><div class='v6-body'>{'<br/>'.join(lines)}</div>"
    )


def _build_cargo_party_id_lines(
    target: Mapping[str, Any],
    *,
    rng: random.Random,
) -> list[str]:
    """Emit authentic cargo-body IMPORTER / EXPORTER tax ID declarations (respecting TO_ORDER -> notify)."""
    pts = target.get("parties") or {}
    cng = pts.get("consignee")
    cng_is_to_order = _is_bank_or_to_order(cng)
    out: list[str] = []
    role_specs: list[tuple[str, Mapping[str, Any] | None, tuple[str, ...]]] = [
        ("shipper", pts.get("shipper"), ("EXPORTER", "FOREIGN EXPORTER", "SHIPPER")),
        ("consignee", cng, ("IMPORTER", "CONSIGNEE", "LOCAL IMPORTER")),
    ]
    notifies = [p for p in (pts.get("notifyParties") or []) if isinstance(p, Mapping)]
    if notifies:
        n_pfx = (
            ("IMPORTER", "LOCAL IMPORTER", "NOTIFY PARTY")
            if cng_is_to_order
            else ("NOTIFY PARTY", "NOTIFY")
        )
        role_specs.append(("notifyParties", notifies[0], n_pfx))

    for role_key, p_obj, pfxs in role_specs:
        if not isinstance(p_obj, Mapping):
            continue
        p_c = str(p_obj.get("country") or "")
        for pid in p_obj.get("partyIdentifiers") or []:
            if isinstance(pid, Mapping) and pid.get("value") and pid.get("identifierType"):
                pfx = rng.choice(pfxs)
                out.append(
                    _esc(_format_party_id_line(pid, p_c, pfx, rng, role_key=role_key))
                )
    return out


def _enforce_p0_semantic_order(
    boxes: list[RealizedBox],
    elements: tuple[PlannedElementSpec, ...] | list[PlannedElementSpec],
) -> list[RealizedBox]:
    """Repair rare ODE vertical-order inversions on Page 0 without overriding Flow widths/tracks.

    Specifically:
      1. Keep `party_shipper` above `party_consignee` and `party_consignee` above `party_notify`.
      2. Keep `transport_cell` and `route_cell` above `cargo_table` (never floating below cargo!).
    """
    cur = list(boxes)

    def _find_first(nt: str) -> int | None:
        for i, el in enumerate(elements):
            if el.parent_idx < 0 and el.node_type == nt:
                return i
        return None

    # 1. Shipper -> Consignee -> Notify vertical monotonicity
    party_order = [idx for nt in ("party_shipper", "party_consignee", "party_notify") if (idx := _find_first(nt)) is not None]
    for k in range(len(party_order) - 1):
        ia, ib = party_order[k], party_order[k + 1]
        ba, bb = cur[ia], cur[ib]
        if ba.y1 > bb.y1:
            ha, hb = ba.y2 - ba.y1, bb.y2 - bb.y1
            top_y = bb.y1
            cur[ia] = RealizedBox(ba.x1, top_y, ba.x2, min(1.0, top_y + ha), ba.font_pt, ba.line_height, ba.pad_px, ba.text_align)
            ny_b = min(1.0 - hb, top_y + ha + 0.004)
            cur[ib] = RealizedBox(bb.x1, ny_b, bb.x2, min(1.0, ny_b + hb), bb.font_pt, bb.line_height, bb.pad_px, bb.text_align)

    # 2. Route & Transport strictly above cargo_table
    tbl_i = _find_first("cargo_table")
    if tbl_i is not None:
        tbl_y1 = cur[tbl_i].y1
        for i, el in enumerate(elements):
            if el.parent_idx < 0 and el.node_type in ("route_cell", "transport_cell"):
                b = cur[i]
                if b.y1 >= tbl_y1 - 0.005:
                    h = min(0.075, b.y2 - b.y1)
                    ny1 = max(0.24, tbl_y1 - h - 0.006)
                    cur[i] = RealizedBox(b.x1, ny1, b.x2, ny1 + h, b.font_pt, b.line_height, b.pad_px, b.text_align)
    return cur


def _render_fact_refs_html(
    el: PlannedElementSpec,
    target: Mapping[str, Any],
    *,
    rng: random.Random,
    legal_pool: tuple[str, ...],
    legal_cursor: list[int],
    ids_in_box: bool,
    ids_in_cargo: bool,
    cargo_id_lines: list[str],
    emitted_cargo_ids: list[bool],
    box_w_frac: float = 0.50,
    hs_label: str = "HS CODE:",
    hs_style: str = "plain",
) -> str:
    """Render exact verbatim R35 shipment content for every `fact_group_refs` on `el`."""
    if el.node_type == "cargo_col_header":
        variants = _TABLE_HDR_VARIANTS.get(el.column_role, ("PARTICULARS",))
        return f"<div class='v6-th'>{_esc(rng.choice(variants))}</div>"

    if el.node_type == "legal_filler_block" and not el.fact_group_refs:
        # Draw clauses strictly WITHOUT replacement across the document so clauses never duplicate!
        n_cl = 3 if el.total_chars >= 450 else (2 if el.total_chars >= 260 else 1)
        chosen_cl: list[str] = []
        for _ in range(n_cl):
            idx_c = legal_cursor[0] % max(1, len(legal_pool))
            legal_cursor[0] += 1
            chosen_cl.append(legal_pool[idx_c])
        return "<div class='v6-legal'>" + "<br/>".join(_esc(c) for c in chosen_cl) + "</div>"

    if el.node_type == "footer_exec_block" and not el.fact_group_refs:
        # Witness & carrier execution signature block opposite dates/place-of-issue
        doc_t = str(target.get("documentType") or "BILL_OF_LADING")
        neg = str(target.get("negotiability") or "non_negotiable")
        num_orig = target.get("numberOfOriginals")
        wit = compose_witness_clause(
            rng,
            doc_type=doc_t,
            neg=neg,
            num_orig=num_orig if isinstance(num_orig, int) else None,
            has_containers=bool(target.get("containerInformation")),
        )
        c_nm = str((target.get("transport") or {}).get("carrierName") or "").strip()
        sig_line = (
            f"<strong>SIGNED FOR AND ON BEHALF OF {_esc(c_nm)}</strong>"
            if c_nm
            else "<strong>SIGNED FOR THE CARRIER / AS AGENT</strong>"
        )
        return f"<div class='v6-legal'>{_esc(wit)}</div><div class='v6-sig'>{sig_line}</div>"

    if el.node_type == "header_banner" and not el.fact_group_refs:
        bl = target.get("billOfLadingNumber") or target.get("documentNumber") or ""
        return f"<div class='v6-hdr'>CONTINUATION SHEET &mdash; B/L NO. {_esc(bl)}</div>"

    pts = target.get("parties") or {}
    tr = target.get("transport") or {}
    rt = target.get("route") or {}
    goods = [g for g in (target.get("goodsItemDetails") or []) if isinstance(g, Mapping)]
    ctrs = [c for c in (target.get("containerInformation") or []) if isinstance(c, Mapping)]
    split_qty_by_ctr: dict[str, int] = {}
    for g in goods:
        for sp in g.get("splitGoodsPlacement") or []:
            if isinstance(sp, Mapping) and sp.get("equipmentIdentifier") and sp.get("packageQuantity") is not None:
                split_qty_by_ctr[str(sp["equipmentIdentifier"]).strip()] = int(sp["packageQuantity"])

    # Primary package noun for allocation labels
    primary_pkg_noun: str = ""
    for g in goods:
        for pk in g.get("numberAndTypeOfPackages") or []:
            if isinstance(pk, Mapping):
                if pk.get("packageFamily"):
                    _, verb = _format_pkg_surface({**pk, "packageQuantity": None}, rng)
                    primary_pkg_noun = verb.strip()
                else:
                    primary_pkg_noun = str(pk.get("typeOfPackages") or pk.get("typeCategory") or "").strip()
                if primary_pkg_noun:
                    break
        if primary_pkg_noun:
            break

    parts: list[str] = []

    for ref in el.fact_group_refs:
        if ref == "header_banner":
            # Strict contradiction guard: NEVER invent a carrier name when carrierName is None!
            c_name = str(tr.get("carrierName") or "").strip()
            c_code = str(tr.get("carrierCode") or "").strip()
            doc_t = str(target.get("documentType") or "BILL_OF_LADING").replace("_", " ")
            neg = str(target.get("negotiability") or "").lower()
            stamp_txt = (
                "NON-NEGOTIABLE"
                if (neg == "non_negotiable" or doc_t == "SEA WAYBILL")
                else rng.choice(("ORIGINAL", "COPY NON-NEGOTIABLE", ""))
            )
            stamp_html = (
                f"<span class='v6-stamp'>{_esc(stamp_txt)}</span>"
                if stamp_txt and rng.random() < 0.65
                else ""
            )
            if c_name:
                code_tag = f" ({_esc(c_code)})" if c_code else ""
                parts.append(
                    f"<div class='v6-title-row'><span class='v6-title'>{_esc(c_name)}{code_tag}</span>{stamp_html}</div>"
                    f"<div class='v6-subtitle'>{_esc(doc_t)}</div>"
                )
            else:
                parts.append(
                    f"<div class='v6-title-row'><span class='v6-title'>{_esc(doc_t)}</span>{stamp_html}</div>"
                )
        elif ref == "id_refs":
            rows = []
            for key, lbl in (
                ("billOfLadingNumber", rng.choice(("B/L NO.", "BILL OF LADING NO.", "B/L NUMBER"))),
                ("documentNumber", "DOCUMENT NO."),
                ("bookingNumber", rng.choice(("BOOKING NO.", "BKG NO.", "BOOKING REF."))),
                ("masterBillOfLadingNumber", "MASTER B/L"),
                ("originalBillOfLadingNumber", "ORIGINAL B/L"),
            ):
                if target.get(key):
                    rows.append(
                        f"<span class='v6-k'>{lbl}:</span> <strong>{_esc(target[key])}</strong>"
                    )
            sm = target.get("serviceMode")
            if isinstance(sm, Mapping) and (sm.get("loadMode") or sm.get("movementType")):
                sm_txt = " / ".join(
                    str(sm[k]).replace("_", "/")
                    for k in ("loadMode", "movementType")
                    if sm.get(k)
                )
                if sm_txt:
                    rows.append(f"<span class='v6-k'>SERVICE:</span> {_esc(sm_txt)}")
            parts.append("<br/>".join(rows))
        elif ref == "party_shipper":
            parts.append(_format_party_html("shipper", pts.get("shipper"), rng=rng, emit_ids_in_box=ids_in_box))
        elif ref == "party_consignee":
            parts.append(_format_party_html("consignee", pts.get("consignee"), rng=rng, emit_ids_in_box=ids_in_box))
        elif ref == "party_notify":
            notifies = [p for p in (pts.get("notifyParties") or []) if isinstance(p, Mapping)]
            for idx_n, np_obj in enumerate(notifies):
                lbl = None if idx_n == 0 else f"ALSO NOTIFY ({idx_n + 1})"
                if np_obj.get("sameAs") and not np_obj.get("name"):
                    cap = lbl or rng.choice(_PARTY_CAPTIONS["notify"])
                    parts.append(
                        f"<div class='v6-cap'>{_esc(cap)}</div>"
                        "<div class='v6-body'>SAME AS CONSIGNEE</div>"
                    )
                else:
                    parts.append(
                        _format_party_html(
                            "notify",
                            np_obj,
                            rng=rng,
                            emit_ids_in_box=ids_in_box,
                            title_override=lbl,
                        )
                    )
        elif ref == "party_delivery_agent":
            parts.append(
                _format_party_html("deliveryAgent", pts.get("deliveryAgent"), rng=rng, emit_ids_in_box=True)
            )
        elif ref == "party_forwarding_agent":
            parts.append(
                _format_party_html("forwardingAgent", pts.get("forwardingAgent"), rng=rng, emit_ids_in_box=True)
            )
        elif ref == "party_consolidator":
            parts.append(
                _format_party_html("consolidator", pts.get("consolidator"), rng=rng, emit_ids_in_box=True)
            )
        elif ref == "transport":
            t_rows = []
            if tr.get("vesselName"):
                t_rows.append(
                    f"<span class='v6-k'>{rng.choice(('OCEAN VESSEL', 'VESSEL'))}:</span> {_esc(tr['vesselName'])}"
                )
            if tr.get("voyageNumber"):
                t_rows.append(
                    f"<span class='v6-k'>{rng.choice(('VOYAGE NO.', 'VOY.'))}:</span> {_esc(tr['voyageNumber'])}"
                )
            if tr.get("vesselImoNumber"):
                t_rows.append(f"<span class='v6-k'>IMO NO.:</span> {_esc(tr['vesselImoNumber'])}")
            parts.append("<br/>".join(t_rows))
        elif ref in ("route", "route_origin", "route_dest"):
            if ref == "route_origin":
                rt_keys = (
                    ("placeOfReceipt", "PLACE OF RECEIPT"),
                    ("portOfLoading", "PORT OF LOADING"),
                    ("transshipmentPort", "TRANSSHIPMENT"),
                )
            elif ref == "route_dest":
                rt_keys = (
                    ("portOfDischarge", "PORT OF DISCHARGE"),
                    ("placeOfDelivery", "PLACE OF DELIVERY"),
                    ("finalDestination", "FINAL DESTINATION"),
                )
            else:
                rt_keys = (
                    ("placeOfReceipt", "PLACE OF RECEIPT"),
                    ("portOfLoading", "PORT OF LOADING"),
                    ("portOfDischarge", "PORT OF DISCHARGE"),
                    ("placeOfDelivery", "PLACE OF DELIVERY"),
                    ("finalDestination", "FINAL DESTINATION"),
                    ("transshipmentPort", "TRANSSHIPMENT"),
                )
            r_rows = []
            for key, lbl in rt_keys:
                loc_str = _format_location_v6(rt.get(key), rng)
                if loc_str:
                    r_rows.append(f"<span class='v6-k'>{lbl}:</span> {_esc(loc_str)}")
            parts.append("<br/>".join(r_rows))
        elif ref == "cargo_marks":
            mk_divs = [
                f"<div class='v6-mk'>{_esc(m)}</div>"
                for g in goods
                for m in (g.get("marksAndNumbers") or [])
                if str(m).strip()
            ]
            parts.append("".join(mk_divs))
        elif ref == "cargo_packages":
            pk_lines = []
            for g in goods:
                for pk in g.get("numberAndTypeOfPackages") or []:
                    if isinstance(pk, Mapping):
                        if pk.get("packageFamily"):
                            _, verb = _format_pkg_surface(pk, rng)
                            pk_lines.append(_esc(verb))
                        else:
                            qty = pk.get("packageQuantity", "")
                            typ = pk.get("typeOfPackages") or pk.get("typeCategory") or ""
                            pk_lines.append(f"{_esc(qty)} {_esc(typ)}".strip())
            parts.append("<br/>".join(pk_lines))
        elif ref == "cargo_description":
            d_lines = []
            has_any_marks = any(bool(g.get("marksAndNumbers")) for g in goods)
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
                        f"<span class='v6-nowrap'>{_esc(_format_hs_surface(h, style=hs_style))}</span>"
                        for h in hs_list
                    ]
                    if len(fmt_codes) == 1 or rng.random() < 0.78:
                        d_lines.append(f"{_esc(hs_label)} {', '.join(fmt_codes)}")
                    else:
                        for fc in fmt_codes:
                            d_lines.append(f"{_esc(hs_label)} {fc}")
                orig = g.get("origin")
                if isinstance(orig, Mapping) and (orig.get("name") or orig.get("identifier")):
                    d_lines.append(f"ORIGIN: {_esc(orig.get('name') or orig.get('identifier'))}")
                dg = g.get("dangerousGoods")
                if isinstance(dg, Mapping) and dg:
                    dg_bits: list[str] = []
                    if dg.get("unNumber"):
                        dg_bits.append(f"UN {dg['unNumber']}")
                    hc = dg.get("hazardClass") or V30_DG_HC_MAP.get(str(dg.get("hazardCategory") or ""), "")
                    if hc:
                        dg_bits.append(f"IMDG CLASS {hc}")
                    if dg.get("packingGroup"):
                        dg_bits.append(f"PG {dg['packingGroup']}")
                    fp = dg.get("flashPoint")
                    if isinstance(fp, Mapping) and fp.get("value") is not None:
                        u_fp = "C" if str(fp.get("unit") or "").lower().startswith("c") else "F"
                        dg_bits.append(f"FLASH POINT {fp['value']} DEG {u_fp}")
                    if dg_bits:
                        d_lines.append(_esc("DANGEROUS GOODS: " + " / ".join(dg_bits)))
                for hi in g.get("handlingInstructions") or []:
                    d_lines.append(_esc(hi))
            # Emit cargo-body party ID declarations once per document when selected
            if ids_in_cargo and cargo_id_lines and not emitted_cargo_ids[0]:
                d_lines.extend(cargo_id_lines)
                emitted_cargo_ids[0] = True
            # Hard-negative commercial reference on ~16% of 0-marks bills (matches Step A calibration)
            if (not has_any_marks) and rng.random() < 0.16:
                inv_num = f"{rng.choice(('PI', 'INV', 'LC'))}{rng.randint(100400, 999899)}"
                pod_u = str((rt.get("portOfDischarge") or {}).get("name") or "PORT").upper()
                d_lines.append(
                    _esc(
                        rng.choice(
                            (
                                f"AS PER PROFORMA INVOICE NO. {inv_num}",
                                f"INCOTERMS 2020: CIF {pod_u}",
                                f"DOCUMENTARY CREDIT NUMBER {inv_num}-XL",
                            )
                        )
                    )
                )
            parts.append("<br/>".join(d_lines))
        elif ref == "cargo_weight":
            w_lines = []
            for g in goods:
                gw_s = _format_measure_v6(g.get("grossWeight"), rng)
                if gw_s:
                    w_lines.append(_esc(gw_s))
                nw_s = _format_measure_v6(g.get("netWeight"), rng)
                if nw_s:
                    w_lines.append(f"NET: {_esc(nw_s)}")
            parts.append("<br/>".join(w_lines))
        elif ref == "cargo_measurement":
            m_lines = []
            for g in goods:
                vol_s = _format_measure_v6(g.get("volume"), rng)
                if vol_s:
                    m_lines.append(_esc(vol_s))
            parts.append("<br/>".join(m_lines))
        elif ref == "containers":
            inline_seals = "seals" in el.fact_group_refs
            narrow_col = box_w_frac < 0.34
            c_blocks: list[str] = []
            for c in ctrs:
                eid_raw = str(c.get("equipmentIdentifier") or "").strip()
                eid_html = f"<strong class='v6-nowrap'>{_esc(eid_raw)}</strong>"
                sz_tp = _esc(_format_eq_size_type(c, rng))
                q_c = split_qty_by_ctr.get(eid_raw)
                qty_html = (
                    f"{q_c} {_esc(primary_pkg_noun)}".strip() if q_c is not None else ""
                )
                seal_items: list[str] = []
                if inline_seals:
                    for sl in c.get("seals") or []:
                        if isinstance(sl, Mapping) and sl.get("sealNumber"):
                            seal_items.append(_format_seal_html(sl, rng))
                vgm_s = _format_measure_v6(c.get("verifiedGrossMass"), rng)
                tset = c.get("temperatureSetpoint")
                temp_html = ""
                if isinstance(tset, Mapping) and tset.get("value") is not None:
                    u_t = "C" if str(tset.get("unit") or "C").lower().startswith("c") else "F"
                    temp_html = f"SET TEMP: {_esc(tset['value'])} {u_t}"

                if narrow_col:
                    # Real B/L narrow equipment column: clean stacked lines per container!
                    sub_lines: list[str] = [
                        f"{eid_html} <span class='v6-nowrap'>{sz_tp}</span>".strip()
                        if sz_tp
                        else eid_html
                    ]
                    if qty_html:
                        sub_lines.append(qty_html)
                    sub_lines.extend(seal_items)
                    if vgm_s:
                        sub_lines.append(f"VGM: {_esc(vgm_s)}")
                    if temp_html:
                        sub_lines.append(temp_html)
                    c_blocks.append(f"<div class='v6-ctr-blk'>{'<br/>'.join(sub_lines)}</div>")
                else:
                    seg_bits = [eid_html]
                    if sz_tp:
                        seg_bits.append(f"<span class='v6-nowrap'>{sz_tp}</span>")
                    if qty_html:
                        seg_bits.append(qty_html)
                    if seal_items:
                        seg_bits.append(" / ".join(seal_items))
                    if vgm_s:
                        seg_bits.append(f"VGM: {_esc(vgm_s)}")
                    if temp_html:
                        seg_bits.append(temp_html)
                    c_blocks.append(
                        f"<div class='v6-ctr-row'>{' / '.join(b for b in seg_bits if b)}</div>"
                    )
            parts.append("".join(c_blocks))
        elif ref == "seals":
            if "containers" in el.fact_group_refs:
                continue  # Already paired inline on each container's exact row!
            s_lines = []
            for c in ctrs:
                seals_c = [sl for sl in (c.get("seals") or []) if isinstance(sl, Mapping) and sl.get("sealNumber")]
                if seals_c:
                    formatted = [_format_seal_html(sl, rng) for sl in seals_c]
                    s_lines.append(" / ".join(formatted))
            parts.append("<br/>".join(s_lines))
        elif ref == "freight":
            frt = target.get("freight") or {}
            if isinstance(frt, Mapping):
                arr_u = str(frt.get("paymentArrangement") or "").strip().upper()
                pp_s = _format_location_v6(frt.get("paymentPlace"), rng)
                frt_pool = [
                    f
                    for f in PROCEDURAL_FREIGHT_CHARGE_ITEMS
                    if bool(ctrs)
                    or (
                        str(f.get("basis") or "").upper() != "CNTR"
                        and not any(
                            kw in str(f.get("description") or "").upper()
                            for kw in ("CONTAINER", "CNTR", "FCL", "SEAL", "VGM", "EMPTY EQUIPMENT")
                        )
                    )
                ]
                chosen_items = rng.sample(frt_pool or list(PROCEDURAL_FREIGHT_CHARGE_ITEMS), k=2)
                hdr_bits = []
                if arr_u:
                    hdr_bits.append(f"<strong>FREIGHT {_esc(arr_u)}</strong>")
                if pp_s:
                    hdr_bits.append(f"PAYABLE AT: {_esc(pp_s)}")
                if box_w_frac >= 0.36:
                    tbl_rows = [
                        "<tr><th>FREIGHT &amp; CHARGES</th><th>BASIS</th><th>PREPAID</th><th>COLLECT</th></tr>"
                    ]
                    for idx_f, fi in enumerate(chosen_items):
                        p_cell = "PREPAID" if (idx_f == 0 and arr_u == "PREPAID") else ""
                        c_cell = "COLLECT" if (idx_f == 0 and arr_u == "COLLECT") else ""
                        tbl_rows.append(
                            f"<tr><td>{_esc(fi['description'])}</td><td>{_esc(fi['basis'])}</td>"
                            f"<td>{p_cell}</td><td>{c_cell}</td></tr>"
                        )
                    parts.append(
                        f"<table class='v6-mini-tbl'>{''.join(tbl_rows)}</table>"
                        + (
                            f"<div class='v6-frt-line'>{' &nbsp;|&nbsp; '.join(hdr_bits)}</div>"
                            if hdr_bits
                            else ""
                        )
                    )
                elif box_w_frac >= 0.24:
                    tbl_rows = ["<tr><th>FREIGHT &amp; CHARGES</th><th>TERMS</th></tr>"]
                    for idx_f, fi in enumerate(chosen_items):
                        t_cell = arr_u if (idx_f == 0 and arr_u) else ""
                        tbl_rows.append(
                            f"<tr><td>{_esc(fi['description'])}</td><td>{t_cell}</td></tr>"
                        )
                    parts.append(
                        f"<table class='v6-mini-tbl'>{''.join(tbl_rows)}</table>"
                        + (
                            f"<div class='v6-frt-line'>{' &nbsp;|&nbsp; '.join(hdr_bits)}</div>"
                            if hdr_bits
                            else ""
                        )
                    )
                else:
                    f_lines = [
                        "<div class='v6-cap'>FREIGHT &amp; CHARGES</div>",
                        *hdr_bits,
                        _esc(chosen_items[0]["description"]),
                    ]
                    parts.append("<br/>".join(ln for ln in f_lines if ln))
        elif ref == "footer_exec":
            # Use 2-column grid only when box is wide enough; always nowrap ISO dates so PP-OCRv6 reads them intact!
            cells: list[str] = []
            poi_s = _format_location_v6(target.get("placeOfIssue"), rng)
            if poi_s:
                cells.append(f"<div><span class='v6-k'>PLACE OF ISSUE:</span> {_esc(poi_s)}</div>")
            if target.get("issueDate"):
                cells.append(
                    f"<div><span class='v6-k'>DATE OF ISSUE:</span> "
                    f"<span class='v6-nowrap'>{_esc(target['issueDate'])}</span></div>"
                )
            if target.get("shippedOnBoardDate"):
                cells.append(
                    f"<div><span class='v6-k'>SHIPPED ON BOARD:</span> "
                    f"<span class='v6-nowrap'>{_esc(target['shippedOnBoardDate'])}</span></div>"
                )
            if target.get("numberOfOriginals") is not None:
                cells.append(
                    f"<div><span class='v6-k'>NO. OF ORIGINALS:</span> {_esc(target['numberOfOriginals'])}</div>"
                )
            if target.get("negotiability"):
                cells.append(f"<div>{_esc(str(target['negotiability']).replace('_', ' ').upper())}</div>")
            if not cells:
                parts.append("SIGNED FOR THE CARRIER")
            elif box_w_frac >= 0.38:
                parts.append(f"<div class='v6-exec-grid'>{''.join(cells)}</div>")
            else:
                parts.append("".join(cells))

    return "<div class='v6-stack'>" + "".join(f"<div>{p}</div>" for p in parts if p) + "</div>"


def _border_css(border_style: str, border_color: str) -> str:
    if border_style == "full_box":
        return f"border: 0.75px solid {border_color};"
    if border_style == "top_bottom":
        return f"border-top: 0.75px solid {border_color}; border-bottom: 0.75px solid {border_color};"
    if border_style == "left_rule":
        return f"border-left: 1px solid {border_color};"
    return "border: none;"


def _build_dynamic_legal_pool(
    target: Mapping[str, Any],
    rng: random.Random,
    custom_pool: tuple[str, ...] | None,
) -> tuple[str, ...]:
    if custom_pool is not None:
        return custom_pool
    has_ctrs = bool(target.get("containerInformation"))
    doc_t = str(target.get("documentType") or "BILL_OF_LADING")
    neg = str(target.get("negotiability") or "non_negotiable")
    num_orig = target.get("numberOfOriginals")
    pool: list[str] = [
        compose_particulars_disclaimer(rng, has_containers=has_ctrs),
        compose_witness_clause(
            rng,
            doc_type=doc_t,
            neg=neg,
            num_orig=num_orig if isinstance(num_orig, int) else None,
            has_containers=has_ctrs,
        ),
    ]
    for cl in sample_modular_legal_clauses(
        rng,
        count=24,
        is_waybill=(doc_t == "SEA_WAYBILL"),
        is_negotiable=(neg == "negotiable"),
        has_containers=has_ctrs,
    ):
        pool.append(f"{cl['heading']}: {cl['body']}")
    return tuple(pool) if pool else _DEFAULT_LEGAL_PARAGRAPHS


def render_flow_v6_document_html(
    *,
    plan: DocumentPresentationPlan,
    page_globals: list[np.ndarray],
    page_elements: list[np.ndarray],
    target: Mapping[str, Any],
    seed: int = 42,
    legal_pool: tuple[str, ...] | None = None,
    theme: HtmlTheme | None = None,
    enable_track_snap: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Render a multi-page Flow v6 realized layout into print-grade HTML+CSS."""
    if len(page_globals) != len(plan.pages) or len(page_elements) != len(plan.pages):
        raise ValueError("Mismatch between Stage 6A plan page count and Stage 6B realized tensors")

    rng = random.Random(int(seed))
    style_themes = _THEMES_BY_STYLE.get(plan.style.form_style) or _ALL_THEMES
    chosen_theme = theme or rng.choice(style_themes)
    eff_legal_pool = _build_dynamic_legal_pool(target, rng, legal_pool)

    # Real-calibrated party-ID placement (~26% box-only, ~44% cargo-only, ~30% both)
    pid_place_roll = rng.random()
    cargo_id_lines = _build_cargo_party_id_lines(target, rng=rng)
    has_desc_block = any(
        "cargo_description" in el.fact_group_refs
        for pg in plan.pages
        for el in pg.elements
    )
    if cargo_id_lines and has_desc_block:
        if pid_place_roll < 0.26:
            ids_in_box, ids_in_cargo = True, False
        elif pid_place_roll < 0.70:
            ids_in_box, ids_in_cargo = False, True
        else:
            ids_in_box, ids_in_cargo = True, True
    else:
        ids_in_box, ids_in_cargo = True, False
    emitted_cargo_ids = [False]
    legal_cursor = [0]
    # Document-consistent HS code caption & notation (never switches mid-document)
    doc_hs_label = rng.choice(("HS CODE:", "H.S. CODE:", "H.S.CODE:", "HS:", "HS NO:"))
    doc_hs_style = rng.choices(("plain", "dotted", "spaced"), weights=(0.68, 0.24, 0.08), k=1)[0]

    page_w_mm = 210.0
    first_aspect = denormalize_aspect(float(page_globals[0][0]))
    page_h_mm = round(page_w_mm / max(first_aspect, 0.55), 1)

    pages_html: list[str] = []
    for p_idx, (pg_spec, g_vec, e_mat) in enumerate(
        zip(plan.pages, page_globals, page_elements, strict=True)
    ):
        fx1, fy1, fx2, fy2 = (
            float(g_vec[1]),
            float(g_vec[2]),
            float(g_vec[3]),
            float(g_vec[4]),
        )
        # Ensure sensible printable ink bounds
        fx1 = max(0.025, min(0.10, fx1))
        fy1 = max(0.025, min(0.10, fy1))
        fx2 = min(0.975, max(fx1 + 0.65, fx2))
        fy2 = min(0.975, max(fy1 + 0.65, fy2))

        raw_boxes = [_cont_vec_to_box(e_mat[i]) for i in range(len(pg_spec.elements))]
        if p_idx == 0:
            raw_boxes = _enforce_p0_semantic_order(raw_boxes, pg_spec.elements)
        snapped_boxes = (
            snap_shared_tracks(raw_boxes, pg_spec.elements) if enable_track_snap else raw_boxes
        )
        # Render HTML strings once per element so box typography & sliver guards use exact text
        rendered_html: list[str] = [
            ""
            if el.node_type == "cargo_table"
            else _render_fact_refs_html(
                el,
                target,
                rng=rng,
                legal_pool=eff_legal_pool,
                legal_cursor=legal_cursor,
                ids_in_box=ids_in_box,
                ids_in_cargo=ids_in_cargo,
                cargo_id_lines=cargo_id_lines,
                emitted_cargo_ids=emitted_cargo_ids,
                box_w_frac=max(0.05, snapped_boxes[i].x2 - snapped_boxes[i].x1),
                hs_label=doc_hs_label,
                hs_style=doc_hs_style,
            )
            for i, el in enumerate(pg_spec.elements)
        ]
        frame_w_pt = (fx2 - fx1) * page_w_mm * 2.83465
        frame_h_pt = (fy2 - fy1) * page_h_mm * 2.83465
        fitted_boxes, min_hs = _fit_boxes_and_min_heights(
            snapped_boxes,
            pg_spec.elements,
            rendered_html,
            frame_w_pt=frame_w_pt,
            frame_h_pt=frame_h_pt,
        )
        parent_idxs = [el.parent_idx for el in pg_spec.elements]
        proj_boxes = project_sibling_non_overlap(fitted_boxes, parent_idxs, min_heights=min_hs)

        children_by_parent: dict[int, list[int]] = {}
        for i, el in enumerate(pg_spec.elements):
            if el.parent_idx >= 0:
                children_by_parent.setdefault(el.parent_idx, []).append(i)

        blocks_html: list[str] = []
        for i, (el, bx) in enumerate(zip(pg_spec.elements, proj_boxes, strict=True)):
            if el.parent_idx >= 0:
                continue
            style_css = (
                f"left:{bx.x1 * 100:.3f}%;top:{bx.y1 * 100:.3f}%;"
                f"width:{(bx.x2 - bx.x1) * 100:.3f}%;height:{(bx.y2 - bx.y1) * 100:.3f}%;"
                f"font-size:{bx.font_pt:.2f}pt;line-height:{bx.line_height:.2f};"
                f"padding:{bx.pad_px:.1f}px;text-align:{bx.text_align};"
                f"{_border_css(el.border_style, chosen_theme.border_color)}"
            )
            child_idxs = children_by_parent.get(i, [])
            if child_idxs:
                inner_parts: list[str] = []
                for ci in child_idxs:
                    cel = pg_spec.elements[ci]
                    cbx = proj_boxes[ci]
                    cw = (cbx.x2 - cbx.x1) * 100
                    ch = (cbx.y2 - cbx.y1) * 100
                    hdr_bg = (
                        f"background:{chosen_theme.header_bg};"
                        if cel.node_type == "cargo_col_header"
                        else ""
                    )
                    c_css = (
                        f"left:{cbx.x1 * 100:.3f}%;top:{cbx.y1 * 100:.3f}%;"
                        f"width:{cw:.3f}%;height:{ch:.3f}%;"
                        f"font-size:{cbx.font_pt:.2f}pt;line-height:{cbx.line_height:.2f};"
                        f"padding:{cbx.pad_px:.1f}px;text-align:{cbx.text_align};"
                        f"{hdr_bg}{_border_css(cel.border_style, chosen_theme.border_color)}"
                    )
                    inner_parts.append(
                        f"<div class='v6-node v6-child' {FLOW_V6_FIT_MARKER} "
                        f"data-node='{cel.node_type}' data-col='{cel.column_role}' "
                        f"style='{c_css}'>{rendered_html[ci]}</div>"
                    )
                blocks_html.append(
                    f"<div class='v6-node v6-table' data-node='{el.node_type}' "
                    f"style='{style_css}'>{''.join(inner_parts)}</div>"
                )
            else:
                blocks_html.append(
                    f"<div class='v6-node' {FLOW_V6_FIT_MARKER} data-node='{el.node_type}' "
                    f"style='{style_css}'>{rendered_html[i]}</div>"
                )

        frame_border = (
            f"border:{chosen_theme.border_width_px:.2f}px solid {chosen_theme.border_color};"
            if (chosen_theme.show_page_frame and p_idx == 0)
            else ""
        )
        frame_css = (
            f"left:{fx1 * 100:.3f}%;top:{fy1 * 100:.3f}%;"
            f"width:{(fx2 - fx1) * 100:.3f}%;height:{(fy2 - fy1) * 100:.3f}%;{frame_border}"
        )
        pages_html.append(
            f"<section class='v6-page' data-page='{p_idx}'>"
            f"<div class='v6-frame' style='{frame_css}'>{''.join(blocks_html)}</div>"
            f"</section>"
        )

    doc_html = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'/>"
        "<style>"
        f"@page {{ size: {page_w_mm:.1f}mm {page_h_mm:.1f}mm; margin: 0; }}"
        "html, body { margin: 0; padding: 0; background: #fff; color: #111; }"
        f"body {{ font-family: {chosen_theme.body_font}; }}"
        f".v6-page {{ position: relative; width: {page_w_mm:.1f}mm; height: {page_h_mm:.1f}mm; "
        "page-break-after: always; overflow: hidden; box-sizing: border-box; }"
        ".v6-page:last-child { page-break-after: auto; }"
        ".v6-frame { position: absolute; box-sizing: border-box; }"
        ".v6-node { position: absolute; box-sizing: border-box; overflow: hidden; "
        "overflow-wrap: anywhere; word-break: break-word; }"
        f".v6-cap, .v6-th {{ font-weight: 700; font-size: max(5.2pt, 0.80em); color: {chosen_theme.caption_color}; "
        "letter-spacing: 0.02em; margin-bottom: 1px; }"
        f".v6-body, .v6-stack {{ font-family: {chosen_theme.data_font}; }}"
        ".v6-title-row { display: flex; justify-content: space-between; align-items: baseline; gap: 4px; }"
        f".v6-title {{ font-family: {chosen_theme.title_font}; font-weight: 700; font-size: 1.24em; color: {chosen_theme.accent_color}; }}"
        ".v6-subtitle { font-weight: 700; font-size: 0.96em; letter-spacing: 0.03em; }"
        f".v6-stamp {{ font-weight: 700; font-size: max(5.2pt, 0.82em); border: 1px solid {chosen_theme.accent_color}; "
        f"color: {chosen_theme.accent_color}; padding: 0.5px 3px; white-space: nowrap; }}"
        ".v6-k { font-weight: 600; font-size: max(5.2pt, 0.88em); }"
        ".v6-nowrap { white-space: nowrap; }"
        ".v6-mk { margin: 0; padding: 0; }"
        ".v6-ctr-blk { margin-bottom: 3px; }"
        ".v6-ctr-blk:last-child { margin-bottom: 0; }"
        ".v6-ctr-row { margin-bottom: 1px; }"
        ".v6-legal { font-size: max(5.2pt, 0.88em); color: #222; }"
        ".v6-sig { margin-top: 3px; border-top: 0.6px solid #444; padding-top: 2px; font-size: 0.90em; }"
        ".v6-mini-tbl { width: 100%; border-collapse: collapse; font-size: max(5.2pt, 0.90em); }"
        f".v6-mini-tbl th, .v6-mini-tbl td {{ border: 0.5px solid {chosen_theme.border_color}; padding: 1px 2px; text-align: left; }}"
        f".v6-mini-tbl th {{ background: {chosen_theme.header_bg}; font-size: max(5.2pt, 0.92em); }}"
        ".v6-frt-line { margin-top: 2px; font-size: 0.94em; }"
        ".v6-exec-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 2px 6px; }"
        "</style></head><body>"
        "<!-- FLOW_V6_OBEDIENT_RENDERER -->"
        f"{''.join(pages_html)}"
        "</body></html>"
    )
    meta = {
        "structural_engine": "flow_v6_obedient",
        "theme_name": chosen_theme.name,
        "total_pages": len(plan.pages),
        "page_w_mm": page_w_mm,
        "page_h_mm": page_h_mm,
        "form_style": plan.style.form_style,
        "carrier_tier": plan.style.carrier_tier,
        "container_presentation": plan.container_presentation,
        "prototype_pdf_id": plan.prototype_pdf_id,
        "ids_in_box": ids_in_box,
        "ids_in_cargo": ids_in_cargo,
        "track_snap_enabled": enable_track_snap,
    }
    return doc_html, meta
