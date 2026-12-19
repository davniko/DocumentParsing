"""Flow-Conditioned Offline Jinja2 Template Compiler (Amortized Two-Stage Coarse-to-Fine).

Bridges continuous Stage-1 `MacroLayoutFlow` (Flow-v5) blueprints directly into our
100%-Gate-0-validated offline Jinja2 template pool (`jinja_template_engine`):

  1. Coherence filter (`is_coherent_flow_blueprint`): rejects rare ODE outliers
     (e.g., inverted route/footer bands or missing cargo zones) before authoring.
  2. Deterministic geometric feature extraction (`summarize_flow_blueprint`): extracts
     exact column splits (`gutter_x`), vertical band seams (`seam_y`, `footer_y`),
     header/DA/route/footer topology, cargo sub-grid ratios, typography scale ratios,
     and a compact 2D ASCII wireframe directly from the 21 fine Flow-v5 slots.
  3. Stratified furthest-point selector (`select_diverse_flow_blueprints`): selects `K`
     maximally orthogonal Flow-v5 blueprints across `(form_style, carrier_tier, da_zone,
     header_pos)` regimes so every compiled template adds genuine structural novelty.
  4. Blueprint-to-Prompt serializer (`compile_blueprint_to_brief`): emits an explicit,
     unambiguous structural specification for offline Jinja2 compilation — zero manual
     brief writing, zero real donors, and directly portable to future document types.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from document_ocr.synthesis.direct_layout.flow_typography import prepare_page0_flow_slots
from document_ocr.synthesis.direct_layout.macro_layout.schema import (
    FINE_FOOTER_SLOTS,
    FINE_ROUTE_SLOTS,
    FINE_SLOT_NAMES,
    MacroLayoutBlueprint,
    MacroZoneBox,
)

_BOOKING_ORDER_MODES: tuple[str, ...] = (
    "dynamic_flag",
    "booking_left",
    "bl_left",
    "booking_above",
)

_ASCII_SLOT_CODES: tuple[tuple[str, str], ...] = (
    ("header_banner", "HD"),
    ("bl_number", "BL"),
    ("booking_export_ref", "BK"),
    ("shipper", "SH"),
    ("consignee", "CN"),
    ("notify", "NP"),
    ("forwarding_agent", "FW"),
    ("delivery_agent", "DA"),
    ("pre_carriage", "PC"),
    ("place_of_receipt", "PR"),
    ("vessel_voyage", "VV"),
    ("port_of_loading", "PL"),
    ("port_of_discharge", "PD"),
    ("place_of_delivery", "DL"),
    ("cargo_header", "CH"),
    ("cargo_body", "CB"),
    ("freight_terms", "FR"),
    ("declared_totals", "TT"),
    ("place_of_issue", "PI"),
    ("issue_sob_date", "DT"),
    ("signature_stamp", "SG"),
)


@dataclass(frozen=True, slots=True)
class FlowBlueprintSummary:
    """Compact deterministic structural summary of a coherent Flow-v5 Page-0 blueprint."""

    blueprint_id: str
    carrier_tier: str
    form_style: str
    container_bucket: str
    page_bucket: str
    header_pos: str
    da_zone: str
    bl_pos: str
    gutter_x: float
    seam_y: float
    footer_y: float
    route_rows: int
    freight_width: float
    freight_left_x1: float
    signature_above_freight: bool
    footer_inverted_sig_left: bool
    bl_font_large: bool
    cargo_col_pcts: tuple[int, int, int, int, int]
    has_vertical_rules: bool
    has_horizontal_rules: bool
    n_present_slots: int
    booking_order_mode: str
    geom_vector: tuple[float, ...]

    def to_meta_dict(self) -> dict[str, Any]:
        """Serialize summary metadata for `.meta.json` sidecar storage."""
        d = asdict(self)
        d["cargo_col_pcts"] = list(self.cargo_col_pcts)
        d["geom_vector"] = [round(v, 4) for v in self.geom_vector]
        return d


@dataclass(frozen=True, slots=True)
class FlowCompiledBrief:
    """Self-contained structural specification ready for offline Jinja2 authoring."""

    template_id: str
    archetype: str
    form_style: str
    da_zone: str
    brief: str
    summary: FlowBlueprintSummary
    ascii_wireframe: str


def is_coherent_flow_blueprint(
    bp: MacroLayoutBlueprint,
    *,
    min_present_slots: int = 11,
) -> tuple[bool, str]:
    """Validate that a sampled Flow-v5 blueprint has clean, non-inverted macro geometry."""
    slots = prepare_page0_flow_slots(bp)
    present_names = [sn for sn in FINE_SLOT_NAMES if slots.get(sn) and slots[sn].present]
    if len(present_names) < min_present_slots:
        return False, f"too_few_slots({len(present_names)}<{min_present_slots})"

    sh = slots.get("shipper")
    cn = slots.get("consignee")
    ch = slots.get("cargo_header")
    cb = slots.get("cargo_body")
    bl = slots.get("bl_number")

    for req_name, req_box in (
        ("shipper", sh),
        ("consignee", cn),
        ("cargo_header", ch),
        ("cargo_body", cb),
        ("bl_number", bl),
    ):
        if req_box is None or not req_box.present:
            return False, f"missing_required_slot({req_name})"

    assert sh is not None and cn is not None and ch is not None and cb is not None and bl is not None

    if not (0.24 <= ch.y1 <= 0.56):
        return False, f"cargo_header_y1_oob({ch.y1:.3f})"
    if (cb.y2 - cb.y1) < 0.17:
        return False, f"cargo_body_too_short({cb.y2 - cb.y1:.3f})"
    if (cb.x2 - cb.x1) < 0.72:
        return False, f"cargo_body_too_narrow({cb.x2 - cb.x1:.3f})"
    if sh.y2 > ch.y1 + 0.02 or cn.y2 > ch.y1 + 0.02:
        return False, "party_below_cargo_header"
    if bl.y1 > 0.35:
        return False, f"bl_number_too_low({bl.y1:.3f})"

    # Route slots must stay strictly in the upper-mid route band (no ODE teleport into top header)
    n_route = 0
    for rn in FINE_ROUTE_SLOTS:
        rb = slots.get(rn)
        if rb is not None and rb.present:
            n_route += 1
            if rb.y1 < max(0.18, sh.y1 + 0.08):
                return False, f"route_slot_teleported_top({rn}:y1={rb.y1:.3f})"
            if rb.y1 > ch.y1 + 0.02:
                return False, f"route_slot_below_cargo({rn}:y1={rb.y1:.3f})"
    if n_route < 3:
        return False, f"too_few_route_slots({n_route})"

    # Footer slots must sit strictly below cargo start
    n_footer = 0
    for fn in FINE_FOOTER_SLOTS:
        fb = slots.get(fn)
        if fb is not None and fb.present:
            n_footer += 1
            if fb.y1 < cb.y1 + 0.14:
                return False, f"footer_slot_above_cargo({fn}:y1={fb.y1:.3f})"
    if n_footer < 2:
        return False, f"too_few_footer_slots({n_footer})"

    return True, "ok"


def _classify_header_pos(slots: Mapping[str, MacroZoneBox]) -> str:
    hb = slots.get("header_banner")
    if hb is None or not hb.present:
        return "top_right"
    if (hb.x2 - hb.x1) >= 0.68:
        return "full_top"
    cx = 0.5 * (hb.x1 + hb.x2)
    if cx < 0.48:
        return "top_left"
    return "top_right"


def _classify_da_zone(bp: MacroLayoutBlueprint, slots: Mapping[str, MacroZoneBox]) -> str:
    """Resolve canonical `da_zone` from explicit Flow DA box, aux hint, or geometry."""
    da = slots.get("delivery_agent")
    if da is not None and da.present:
        if da.y1 < 0.44:
            return "upper_right" if da.x1 >= 0.40 else "upper_left"
        if da.y1 < 0.68:
            return "mid_band"
        return "footer_left" if da.x1 < 0.44 else "footer_right"

    aux_da = str(bp.aux_slots.delivery_agent_placement or "").strip().lower()
    if aux_da == "right_upper":
        return "upper_right"
    if aux_da == "right_mid":
        return "mid_band"
    if aux_da == "footer":
        ft = slots.get("freight_terms")
        if ft is not None and ft.present and ft.x1 >= 0.42:
            return "footer_left"
        return "footer_right"

    # Deterministic geometry-derived fallback when Flow sampled an absent-DA doc
    ft = slots.get("freight_terms")
    if ft is not None and ft.present and (ft.x2 - ft.x1) < 0.52:
        return "footer_left" if ft.x1 >= 0.40 else "footer_right"
    if bp.row_hints.gutter_x <= 0.48:
        return "upper_right"
    return "footer_left" if bp.condition.carrier_tier == "forwarder_hbl" else "upper_right"


def _normalize_cargo_pcts(bp: MacroLayoutBlueprint) -> tuple[int, int, int, int, int]:
    cc = bp.cargo_columns
    raw = [
        max(0.05, float(cc.marks_x2 - cc.marks_x1)),
        max(0.04, float(cc.pkgs_x2 - cc.pkgs_x1)),
        max(0.15, float(cc.desc_x2 - cc.desc_x1)),
        max(0.06, float(cc.weight_x2 - cc.weight_x1)),
        max(0.05, float(cc.volume_x2 - cc.volume_x1)),
    ]
    tot = sum(raw)
    pcts = [max(6, int(round(100.0 * w / tot))) for w in raw]
    diff = 100 - sum(pcts)
    pcts[2] = max(20, pcts[2] + diff)
    return (pcts[0], pcts[1], pcts[2], pcts[3], pcts[4])


def _count_route_rows(slots: Mapping[str, MacroZoneBox]) -> int:
    ys = sorted(
        slots[rn].y1
        for rn in FINE_ROUTE_SLOTS
        if slots.get(rn) is not None and slots[rn].present
    )
    if not ys:
        return 2
    clusters: list[float] = [ys[0]]
    for y in ys[1:]:
        if y - clusters[-1] >= 0.042:
            clusters.append(y)
    return max(1, min(3, len(clusters)))


def render_blueprint_ascii_wireframe(
    bp: MacroLayoutBlueprint,
    *,
    rows: int = 16,
    cols: int = 36,
) -> str:
    """Render a compact 2D ASCII wireframe directly from the 21 Flow-v5 fine slots."""
    slots = prepare_page0_flow_slots(bp)
    grid = [["." for _ in range(cols)] for _ in range(rows)]
    # Paint larger background zones first, then smaller specific cells on top
    ordered: list[tuple[float, str, MacroZoneBox]] = []
    for sn, code in _ASCII_SLOT_CODES:
        sb = slots.get(sn)
        if sb is not None and sb.present:
            area = max(1e-5, (sb.x2 - sb.x1) * (sb.y2 - sb.y1))
            ordered.append((area, code, sb))
    ordered.sort(key=lambda item: item[0], reverse=True)

    for _area, code, sb in ordered:
        c1 = max(0, min(cols - 2, int(round(sb.x1 * cols))))
        c2 = max(c1 + 2, min(cols, int(round(sb.x2 * cols))))
        r1 = max(0, min(rows - 1, int(round(sb.y1 * rows))))
        r2 = max(r1 + 1, min(rows, int(round(sb.y2 * rows))))
        rm = (r1 + r2 - 1) // 2
        cm = max(c1, min(c2 - 2, (c1 + c2 - 2) // 2))
        for r in range(r1, r2):
            for c in range(c1, c2):
                if r in (r1, r2 - 1) and c in (c1, c2 - 1):
                    grid[r][c] = "+"
                elif r in (r1, r2 - 1):
                    grid[r][c] = "-"
                elif c in (c1, c2 - 1):
                    grid[r][c] = "|"
                else:
                    grid[r][c] = " "
        grid[rm][cm] = code[0]
        if cm + 1 < cols:
            grid[rm][cm + 1] = code[1]

    return "\n".join("".join(line) for line in grid)


def summarize_flow_blueprint(
    bp: MacroLayoutBlueprint,
    *,
    booking_order_mode: str = "",
) -> FlowBlueprintSummary:
    """Extract a deterministic structural summary + feature vector from a Flow-v5 blueprint."""
    slots = prepare_page0_flow_slots(bp)
    present_slots = [sn for sn in FINE_SLOT_NAMES if slots.get(sn) and slots[sn].present]

    header_pos = _classify_header_pos(slots)
    da_zone = _classify_da_zone(bp, slots)

    bl = slots.get("bl_number")
    if bl is not None and bl.present:
        bl_pos = "top_right" if bl.x1 >= 0.45 else ("top_left" if bl.x2 <= 0.55 else "wide")
        bl_fh = float(bl.font_height_norm)
    else:
        bl_pos = "top_right"
        bl_fh = 0.012
    body_fh = float(slots["shipper"].font_height_norm) if slots.get("shipper") and slots["shipper"].present else 0.011
    bl_font_large = bl_fh >= max(0.014, body_fh * 1.18)

    gutter_x = float(np.clip(bp.row_hints.gutter_x, 0.36, 0.64))
    ch = slots.get("cargo_header")
    cb = slots.get("cargo_body")
    seam_y = float(np.clip(ch.y1 if (ch and ch.present) else bp.row_hints.seam_y, 0.28, 0.54))
    footer_y = float(np.clip(cb.y2 if (cb and cb.present) else bp.row_hints.footer_y, 0.68, 0.90))
    route_rows = _count_route_rows(slots)

    ft = slots.get("freight_terms")
    sg = slots.get("signature_stamp")
    freight_width = float(np.clip((ft.x2 - ft.x1) if (ft and ft.present) else 0.50, 0.24, 1.0))
    freight_left_x1 = float(np.clip(ft.x1 if (ft and ft.present) else 0.02, 0.0, 0.70))
    signature_above_freight = bool(
        ft is not None and sg is not None and ft.present and sg.present and (sg.y1 + 0.015 < ft.y1)
    )
    footer_inverted_sig_left = bool(
        sg is not None
        and sg.present
        and (0.5 * (sg.x1 + sg.x2) < 0.46)
        and (ft is None or not ft.present or 0.5 * (ft.x1 + ft.x2) > 0.50)
    )

    cargo_pcts = _normalize_cargo_pcts(bp)

    if not booking_order_mode:
        # Deterministic rotation keyed on blueprint_id + geometry so pool has balanced Booking/BL order
        h_val = sum((i + 1) * ord(ch_i) for i, ch_i in enumerate(bp.blueprint_id))
        booking_order_mode = _BOOKING_ORDER_MODES[h_val % len(_BOOKING_ORDER_MODES)]

    # Compact 32-D normalized geometric vector for furthest-point diversity selection & soft-matching
    hdr_oh = [1.0 if header_pos == m else 0.0 for m in ("full_top", "top_left", "top_right")]
    style_oh = [1.0 if bp.condition.form_style == m else 0.0 for m in ("ruled_grid", "semi_ruled", "open_text")]
    tier_oh = [1.0 if bp.condition.carrier_tier == m else 0.0 for m in ("major_liner", "regional_liner", "forwarder_hbl")]
    da_oh = [
        1.0 if da_zone == m else 0.0
        for m in ("upper_right", "footer_left", "footer_right", "mid_band", "upper_left", "sidebar")
    ]
    key_coords: list[float] = []
    for kslot in ("header_banner", "bl_number", "shipper", "consignee", "vessel_voyage", "freight_terms", "signature_stamp"):
        sb = slots.get(kslot)
        if sb is not None and sb.present:
            key_coords.extend([0.5 * (sb.x1 + sb.x2), 0.5 * (sb.y1 + sb.y2)])
        else:
            key_coords.extend([0.5, 0.5])

    geom_vec = tuple(
        [
            *hdr_oh,
            *style_oh,
            *tier_oh,
            *da_oh,
            gutter_x * 2.0,
            seam_y * 2.0,
            footer_y * 2.0,
            route_rows / 3.0,
            freight_width * 1.5,
            freight_left_x1 * 1.5,
            1.0 if signature_above_freight else 0.0,
            1.0 if footer_inverted_sig_left else 0.0,
            1.0 if bl_font_large else 0.0,
            *[p / 50.0 for p in cargo_pcts],
            *key_coords,
        ]
    )

    return FlowBlueprintSummary(
        blueprint_id=bp.blueprint_id,
        carrier_tier=str(bp.condition.carrier_tier),
        form_style=str(bp.condition.form_style),
        container_bucket=str(bp.condition.container_bucket),
        page_bucket=str(bp.condition.page_bucket),
        header_pos=header_pos,
        da_zone=da_zone,
        bl_pos=bl_pos,
        gutter_x=round(gutter_x, 3),
        seam_y=round(seam_y, 3),
        footer_y=round(footer_y, 3),
        route_rows=route_rows,
        freight_width=round(freight_width, 3),
        freight_left_x1=round(freight_left_x1, 3),
        signature_above_freight=signature_above_freight,
        footer_inverted_sig_left=footer_inverted_sig_left,
        bl_font_large=bl_font_large,
        cargo_col_pcts=cargo_pcts,
        has_vertical_rules=bool(bp.cargo_columns.has_vertical_rules),
        has_horizontal_rules=bool(bp.cargo_columns.has_horizontal_rules),
        n_present_slots=len(present_slots),
        booking_order_mode=booking_order_mode,
        geom_vector=geom_vec,
    )


def select_diverse_flow_blueprints(
    blueprints: Sequence[MacroLayoutBlueprint],
    *,
    target_count: int,
    style_quotas: Mapping[str, float] | None = None,
    min_present_slots: int = 11,
    seed_vectors: Sequence[Sequence[float]] | None = None,
) -> list[tuple[MacroLayoutBlueprint, FlowBlueprintSummary]]:
    """Select `target_count` coherent, maximally orthogonal Flow-v5 blueprints.

    Uses stratified greedy furthest-point sampling across `(form_style)` quotas so
    `open_text`, `semi_ruled`, and `ruled_grid` all achieve balanced structural coverage
    while maximizing 32-D geometric & topological spread inside every stratum.
    """
    if target_count <= 0:
        return []

    coherent: list[tuple[MacroLayoutBlueprint, FlowBlueprintSummary]] = []
    for bp in blueprints:
        ok, _reason = is_coherent_flow_blueprint(bp, min_present_slots=min_present_slots)
        if ok:
            coherent.append((bp, summarize_flow_blueprint(bp)))

    if not coherent:
        raise RuntimeError(
            f"Zero coherent Flow-v5 blueprints found out of {len(blueprints)} candidates "
            f"(min_present_slots={min_present_slots})."
        )

    quotas = dict(
        style_quotas
        or {
            "ruled_grid": 0.42,
            "semi_ruled": 0.34,
            "open_text": 0.24,
        }
    )
    by_style: dict[str, list[int]] = {"ruled_grid": [], "semi_ruled": [], "open_text": []}
    for idx, (_bp, sm) in enumerate(coherent):
        by_style.setdefault(sm.form_style, []).append(idx)

    # Compute integer per-style budgets
    raw_targets: dict[str, int] = {}
    for st, frac in quotas.items():
        avail = len(by_style.get(st, []))
        raw_targets[st] = min(avail, max(1 if avail > 0 else 0, int(round(target_count * frac))))

    # Rebalance remaining slots proportionally if any stratum ran short or rounded off
    total_alloc = sum(raw_targets.values())
    style_order = ["ruled_grid", "semi_ruled", "open_text"]
    while total_alloc < min(target_count, len(coherent)):
        progressed = False
        for st in style_order:
            if raw_targets.get(st, 0) < len(by_style.get(st, [])):
                raw_targets[st] = raw_targets.get(st, 0) + 1
                total_alloc += 1
                progressed = True
                if total_alloc >= min(target_count, len(coherent)):
                    break
        if not progressed:
            break
    while total_alloc > target_count:
        widest = max(style_order, key=lambda s: raw_targets.get(s, 0))
        if raw_targets[widest] <= 1:
            break
        raw_targets[widest] -= 1
        total_alloc -= 1

    vecs = np.array([sm.geom_vector for _bp, sm in coherent], dtype=np.float64)
    seed_arr: np.ndarray | None = None
    if seed_vectors:
        valid_seeds = [v for v in seed_vectors if len(v) == vecs.shape[1]]
        if valid_seeds:
            seed_arr = np.array(valid_seeds, dtype=np.float64)
    chosen_global: list[int] = []

    # Round-robin across styles, always selecting the candidate maximizing min L2 distance
    # to ALL already-chosen blueprints AND any pre-existing validated Flow template vectors!
    style_counts = {st: 0 for st in style_order}
    da_zone_counts: dict[str, int] = {}

    while len(chosen_global) < min(target_count, len(coherent)):
        progressed = False
        for st in style_order:
            if style_counts[st] >= raw_targets.get(st, 0):
                continue
            pool_idxs = [i for i in by_style.get(st, []) if i not in chosen_global]
            if not pool_idxs:
                continue
            if not chosen_global and seed_arr is None:
                # Seed with the candidate richest in present slots near the stratum medoid
                best_i = max(pool_idxs, key=lambda i: coherent[i][1].n_present_slots)
            else:
                ref_blocks = []
                if seed_arr is not None:
                    ref_blocks.append(seed_arr)
                if chosen_global:
                    ref_blocks.append(vecs[chosen_global])
                chosen_arr = np.vstack(ref_blocks)
                best_i = pool_idxs[0]
                best_score = -1.0
                for cand_i in pool_idxs:
                    d_min = float(np.min(np.linalg.norm(chosen_arr - vecs[cand_i], axis=1)))
                    # Mild diversity bonus for underrepresented DA zones and header positions
                    sm_c = coherent[cand_i][1]
                    da_pen = 1.0 / (1.0 + 0.08 * da_zone_counts.get(sm_c.da_zone, 0))
                    score = d_min * da_pen
                    if score > best_score:
                        best_score = score
                        best_i = cand_i
            chosen_global.append(best_i)
            style_counts[st] += 1
            sm_sel = coherent[best_i][1]
            da_zone_counts[sm_sel.da_zone] = da_zone_counts.get(sm_sel.da_zone, 0) + 1
            progressed = True
            if len(chosen_global) >= min(target_count, len(coherent)):
                break
        if not progressed:
            break

    # Assign balanced booking_order_mode cleanly across the selected sequence
    out: list[tuple[MacroLayoutBlueprint, FlowBlueprintSummary]] = []
    for k_idx, g_idx in enumerate(chosen_global):
        bp_sel = coherent[g_idx][0]
        # 40% dynamic_flag, 25% booking_left, 20% bl_left, 15% booking_above
        mod20 = k_idx % 20
        if mod20 < 8:
            b_mode = "dynamic_flag"
        elif mod20 < 13:
            b_mode = "booking_left"
        elif mod20 < 17:
            b_mode = "bl_left"
        else:
            b_mode = "booking_above"
        out.append((bp_sel, summarize_flow_blueprint(bp_sel, booking_order_mode=b_mode)))
    return out


def _describe_route_topology(slots: Mapping[str, MacroZoneBox], route_rows: int) -> str:
    present_route = [
        (rn, slots[rn])
        for rn in FINE_ROUTE_SLOTS
        if slots.get(rn) is not None and slots[rn].present
    ]
    present_route.sort(key=lambda pair: (round(pair[1].y1, 2), pair[1].x1))
    slot_summary = ", ".join(
        f"{rn} (x={int(round(b.x1*100))}-{int(round(b.x2*100))}%, y={int(round(b.y1*100))}%)"
        for rn, b in present_route
    )
    if route_rows == 1:
        layout_hint = "SINGLE-ROW COMPACT MULTI-COLUMN ROUTE STRIP (all 6 route cells + optional voyage/transshipment in 1 tight horizontal band)"
    elif route_rows == 3:
        layout_hint = "3-ROW STAGGERED ROUTE BLOCK (Row 1: Pre-Carriage | Place of Receipt; Row 2: Vessel & Voyage | POL; Row 3: POD | Place of Delivery + Transshipment)"
    else:
        layout_hint = "2-ROW ROUTE GRID matching the Flow-v5 slot x-spans below (Row 1: Pre-Carriage, Receipt, Vessel/Voyage; Row 2: POL, POD, Delivery + Transshipment)"
    return f"{layout_hint}. Flow-sampled route coordinates: {slot_summary}."


def _describe_footer_topology(summary: FlowBlueprintSummary, slots: Mapping[str, MacroZoneBox]) -> str:
    ft = slots.get("freight_terms")
    pi = slots.get("place_of_issue")
    dt = slots.get("issue_sob_date")
    sg = slots.get("signature_stamp")
    parts: list[str] = []
    if summary.freight_width >= 0.72:
        parts.append(
            "FULL-WIDTH STACKED FREIGHT TABLE BAND (`footer.freight_block_html` spanning 100% width) above a 2-column or 3-column lower issue/date/signature strip"
        )
    elif summary.footer_inverted_sig_left:
        parts.append(
            "INVERTED FOOTER SPLIT: Signature + Witness + `pdi`/`date` + Originals on the LEFT (~46%), "
            "Freight block + Freight Payable At on the RIGHT (~54%)."
        )
    elif summary.freight_left_x1 >= 0.40:
        left_pct = int(round(max(36.0, min(60.0, summary.freight_left_x1 * 100.0))))
        right_pct = 100 - left_pct
        parts.append(
            f"RIGHT-HAND FREIGHT FOOTER ({left_pct}% LEFT | {right_pct}% RIGHT): "
            "Left = Originals + `pdi` + `date` + Witness (+ Delivery Agent if `da_zone==footer_left`); "
            "Right = Freight block + Freight Payable At stacked with Signature (+ Delivery Agent if `da_zone==footer_right`)."
        )
    elif summary.signature_above_freight:
        parts.append(
            "STAGGERED UPPER-SIGNATURE FOOTER: Top band splits Witness + Signature (right) alongside Originals + `pdi`/`date` (left), "
            "over a lower Freight block + Freight Payable At + corporate strip."
        )
    else:
        left_pct = int(round(max(36.0, min(64.0, summary.freight_width * 100.0))))
        right_pct = 100 - left_pct
        parts.append(
            f"ASYMMETRIC 2-COLUMN FOOTER ({left_pct}% LEFT | {right_pct}% RIGHT): Left = Freight block + Freight Payable At (+ Delivery Agent if `da_zone==footer_left`); Right = Originals + `pdi` + `date` + Witness + Signature (+ Delivery Agent if `da_zone==footer_right`)."
        )

    coords = []
    for lbl, sb in (("freight", ft), ("place_of_issue", pi), ("issue_sob_date", dt), ("signature", sg)):
        if sb is not None and sb.present:
            coords.append(f"{lbl}=x[{int(round(sb.x1*100))}-{int(round(sb.x2*100))}%, y={int(round(sb.y1*100))}%]")
    if coords:
        parts.append("Flow-sampled footer zones: " + ", ".join(coords) + ".")
    return " ".join(parts)


def _describe_booking_order(mode: str) -> str:
    if mode == "dynamic_flag":
        return "DYNAMIC Booking/B/L ordering honoring `{% if doc.booking_before_bl %}` (render Booking before/left-of B/L when True, B/L before/left-of Booking when False)"
    if mode == "booking_left":
        return "STATIC side-by-side ID cells with BOOKING NO. ON THE LEFT and B/L NO. ON THE RIGHT"
    if mode == "bl_left":
        return "STATIC side-by-side ID cells with B/L NO. ON THE LEFT and BOOKING NO. ON THE RIGHT"
    return "STATIC vertical ID stack with BOOKING NO. ABOVE B/L NO."


def compile_blueprint_to_brief(
    bp: MacroLayoutBlueprint,
    *,
    template_id: str,
    summary: FlowBlueprintSummary | None = None,
) -> FlowCompiledBrief:
    """Compile a coherent Flow-v5 `MacroLayoutBlueprint` into an offline Jinja2 authoring brief."""
    sm = summary or summarize_flow_blueprint(bp)
    slots = prepare_page0_flow_slots(bp)
    wireframe = render_blueprint_ascii_wireframe(bp)

    left_pct = int(round(sm.gutter_x * 100))
    right_pct = 100 - left_pct
    bl_style = "prominent large bold B/L number" if sm.bl_font_large else "clean medium-weight tabular B/L number"

    if sm.header_pos == "full_top":
        hdr_desc = (
            f"FULL-WIDTH TOP LETTERHEAD BAR (Carrier wordmark + subtitle LEFT, bold Document Title + status badge CENTER, "
            f"B/L & Booking IDs + SCAC + Master/Orig + top-left/top-right voyage + page tag RIGHT; {bl_style}). "
            f"Below header: Asymmetric 2-column Party zone ({left_pct}% LEFT: Shipper -> Consignee -> Notify | "
            f"{right_pct}% RIGHT: Export Refs, Forwarding Agent, Notify2, Upper Origin, Upper Legal"
            f"{', Delivery Agent / Carrier Office' if sm.da_zone == 'upper_right' else ''})."
        )
    elif sm.header_pos == "top_left":
        hdr_desc = (
            f"TOP-LEFT CARRIER LETTERHEAD & TITLE ({left_pct}% LEFT) beside TOP-RIGHT B/L & BOOKING META PANEL ({right_pct}% RIGHT, {bl_style}, "
            f"holding B/L No, Booking No, SCAC, Master/Orig, Export Refs, top-right voyage). "
            f"Below header band: {left_pct}%/{right_pct}% Party Grid (Shipper -> Consignee -> Notify on LEFT"
            f"{' + Delivery Agent / Carrier Office' if sm.da_zone == 'upper_left' else ''}; "
            f"Forwarding Agent + Notify2 + Upper Origin + Upper Legal"
            f"{' + Delivery Agent / Carrier Office' if sm.da_zone == 'upper_right' else ''} on RIGHT)."
        )
    else:
        hdr_desc = (
            f"CLASSIC UNLK ASYMMETRIC SPLIT ({left_pct}% LEFT | {right_pct}% RIGHT): "
            f"LEFT column stacks Shipper -> Consignee -> Notify; "
            f"RIGHT column starts at the very top with Carrier Wordmark + Document Title + status badge, "
            f"then B/L & Booking IDs ({bl_style}) + SCAC + Master/Orig + Export Refs, "
            f"then Forwarding Agent + Notify2 + Upper Origin + Upper Legal"
            f"{' + Delivery Agent / Carrier Office' if sm.da_zone == 'upper_right' else ''}."
        )

    if sm.da_zone == "mid_band":
        da_note = "Place `parties.delivery_agent` (or `parties.carrier_office`) in a dedicated FULL-WIDTH MID-BAND horizontal strip between the parties and the route/cargo block."
    elif sm.da_zone == "sidebar":
        da_note = "Place `parties.delivery_agent` (or `parties.carrier_office`) inside the dedicated right-hand reference/agency rail."
    elif sm.da_zone == "footer_left":
        da_note = "Place `parties.delivery_agent` (or `parties.carrier_office`) ONCE inside the LEFT footer column."
    elif sm.da_zone == "footer_right":
        da_note = "Place `parties.delivery_agent` (or `parties.carrier_office`) ONCE inside the RIGHT footer column."
    elif sm.da_zone == "upper_left":
        da_note = "Place `parties.delivery_agent` (or `parties.carrier_office`) ONCE in the upper-left party/agency stack."
    else:
        da_note = "Place `parties.delivery_agent` (or `parties.carrier_office`) ONCE in the upper-right agency box."

    if sm.form_style == "ruled_grid":
        border_desc = "CRISP RULED BOX GRID (1px solid `typo.border_color` outer frame + horizontal/vertical cell borders; clean shaded `typo.header_bg` cargo header band with dark text)."
    elif sm.form_style == "open_text":
        border_desc = "BORDERLESS / OPEN-TEXT MODERN ERP FORM (zero vertical box walls; use subtle horizontal section hairlines or light accent top-rules, generous whitespace, dark bold micro-captions)."
    else:
        border_desc = "SEMI-RULED HYBRID MARITIME FORM (clean outer frame or horizontal section dividers only; minimal vertical dividers except inside the route strip and cargo header)."

    route_desc = _describe_route_topology(slots, sm.route_rows)
    footer_desc = _describe_footer_topology(sm, slots)
    bkg_desc = _describe_booking_order(sm.booking_order_mode)
    c_rules = "full vertical + horizontal grid rules" if sm.has_vertical_rules else "clean horizontal header/row rules only (no vertical column walls)"

    brief_text = (
        f"FLOW-V5 DERIVED MARITIME B/L LAYOUT (tier={sm.carrier_tier}, style={sm.form_style}, "
        f"gutter={left_pct}/{right_pct}%, cargo_seam={int(round(sm.seam_y*100))}%, footer_seam={int(round(sm.footer_y*100))}%):\n"
        f"1. VISUAL GRAMMAR: {border_desc}\n"
        f"2. UPPER HEADER & PARTIES: {hdr_desc}\n"
        f"3. BOOKING vs B/L ORDER: {bkg_desc}. Always render `doc.voyage_in_top_left` / `doc.voyage_in_top_right` when True.\n"
        f"4. DELIVERY AGENT PLACEMENT: {da_note}\n"
        f"5. ROUTE BAND: {route_desc}\n"
        f"6. CARGO TABLE: Iterate `cargo.columns` with {c_rules} (Flow target col proportions roughly {sm.cargo_col_pcts}%), plus `cargo.totals_html`, `cargo.mid_disclaimer`, and `cargo.stamp_html`.\n"
        f"7. FOOTER BAND: {footer_desc} Include `footer.lower_clauses_html` (when `not typo.is_dense`) and `footer.corporate_html` (when `not typo.is_very_dense`).\n"
        f"8. FLOW-V5 2D MACRO WIREFRAME (HD=Header, BL=B/L, BK=Booking/Refs, SH=Shipper, CN=Consignee, NP=Notify, FW=Fwd, DA=DelAgent, PC/PR/VV/PL/PD/DL=Route, CH/CB=Cargo, FR=Freight, PI/DT=Issue/Date, SG=Signature):\n"
        f"{wireframe}"
    )

    archetype = f"flow_{sm.carrier_tier}_{sm.header_pos}_r{sm.route_rows}_{sm.da_zone}"
    return FlowCompiledBrief(
        template_id=template_id,
        archetype=archetype,
        form_style=sm.form_style,
        da_zone=sm.da_zone,
        brief=brief_text,
        summary=sm,
        ascii_wireframe=wireframe,
    )


def score_template_blueprint_affinity(
    bp: MacroLayoutBlueprint,
    template_meta: Mapping[str, Any],
    *,
    bp_summary: FlowBlueprintSummary | None = None,
) -> float:
    """Compute a smooth, centered affinity multiplier `[0.70, 2.00]` between a Flow-v5 blueprint and a template.

    Allows runtime `select_jinja_template` to let Stage-1 Flow-v5 steer macro layout
    selection (`form_style`, `carrier_tier`, `da_zone`, continuous geometry) while
    centering multipliers near `1.0` so both Flow-compiled and manual templates stay
    evenly utilized with zero mode collapse.
    """
    score = 1.0
    tpl_style = str(template_meta.get("form_style") or "")
    if tpl_style and tpl_style == str(bp.condition.form_style):
        score *= 1.50

    flow_meta = template_meta.get("flow_summary")
    if isinstance(flow_meta, Mapping):
        if str(flow_meta.get("carrier_tier") or "") == str(bp.condition.carrier_tier):
            score *= 1.12
        else:
            score *= 0.94
        tpl_vec = flow_meta.get("geom_vector")
        if isinstance(tpl_vec, list) and tpl_vec:
            sm = bp_summary or summarize_flow_blueprint(bp)
            if len(tpl_vec) == len(sm.geom_vector):
                dist = math.sqrt(
                    sum((float(a) - float(b)) ** 2 for a, b in zip(tpl_vec, sm.geom_vector, strict=True))
                )
                # Centered RBF factor in [0.84, 1.20] (mean ~1.0 across typical L2 distances 2.0-3.5)
                score *= 0.84 + 0.36 * math.exp(-(dist * dist) / (2.0 * 2.4 * 2.4))
    return max(0.70, min(2.00, score))
