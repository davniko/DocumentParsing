"""Decoupled Blank-Form Furniture & Logical Clerk Block Extractor (Zero-PII Supervision).

Separates any real Bill of Lading page (given its Flow v6.1 Guillotine tree, PP-OCRv6 text lines,
grounded R35/R34 target atoms, and optional PDF font binaries) into:
  1. `LeafCaptionBlock` list (1 per Flow v6.1 leaf in leaf-local coordinates).
  2. `MacroStaticBlock` list (13 canonical Blank-Form static furniture roles).
  3. `ClerkStylePlan` (8 coherent document-wide discrete clerk formatting choices).
  4. `ClerkBlockSpec` list (~15-24 canonical aligned shipment data blocks with exact demand
     features + continuous `(x1, y1, w, h, font_h, pitch_ratio, n_lines, align)` targets).
"""

from __future__ import annotations

import collections
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from document_ocr.synthesis.flow_v6.decoupled_block_schema import (
    CLERK_BLOCK_ROLES,
    MACRO_STATIC_ROLES,
    ClerkBlockSpec,
    ClerkStylePlan,
    LeafCaptionBlock,
    MacroStaticBlock,
    clamp01,
    resolve_block_home_box,
)
from document_ocr.synthesis.flow_v6.guillotine_schema import (
    GuillotinePageRecord,
    resolve_flat_tree_boxes,
)

_NUMBERED_CAPTION_RE = re.compile(r"^(?:\((\d{1,2})\)|(\d{1,2})[.)])\s*([A-Za-z])")
_STATIC_CAPTION_RE = re.compile(
    r"^(?:\(\d{1,2}\)\s*|\d{1,2}[.)]\s*)?"
    r"(?:shipper|exporter|consignor|consignee|importer|notify|delivery\s+agent|forwarding|export\s+ref|b/?l\s*no|bill\s+of\s+lading|"
    r"sea\s+waybill|booking|pre-?carriage|on-?carriage|place\s+of\s+receipt|ocean\s+vessel|export\s+carrier|vessel|voyage|port\s+of\s+loading|"
    r"port\s+of\s+discharge|place\s+of\s+delivery|final\s+destination|destination|marks|container|seal|equipment|"
    r"no\.\s*of|number\s+and\s+kind|kind\s+of\s+pack|quantity|description\s+of|gross\s+weight|gross\s+cargo|measurement|volume|cbm|"
    r"freight|prepaid|collect|payable\s+at|place\s+and\s+date|place\s+of\s+issue|date\s+of\s+issue|dated\b|shipped\s+on\s+board|"
    r"number\s+of\s+original|no\.?\s*(?:&|and)?\s*(?:seq|of\s+orig|of\s+rider)|signed|carrier|page\s+\d|page\b|scac|particulars|total|declared\s+value|"
    r"temperature|movement|service\s+mode|service\s+contract|point\s+and\s+country|point\s+of\s+origin|also\s+notify|for\s+delivery|laden|"
    r"loading\s+pier|terminal|rate|basis|currency|amount|charges|exchange\s+rate|or\s+packages|shipping\s+units|document\s+no|"
    r"reference|routing|instructions|jurisdiction|received\s+by|onward|inland|transshipment|local|original\b|non-?negotiable|endorsement|stamp|at\b|by\b)",
    re.I,
)
_PARTY_ID_TEXT_RE = re.compile(
    r"\b(?:vat|tin|trn|tax\s*id|eori|nif|cuit|rfc|cnpj|cpf|usci|cr\s*no|id\s*no|government\s+ref|reg(?:istration)?\s*no)\b",
    re.I,
)
_HEADER_AUX_META_RE = re.compile(
    r"\b(?:scac|original\b|non-?negotiable|copy|rider\s+pages|page\s+\d|port-to-port|combined\s+transport|multimodal|no\.?\s*(?:&|and)\s*seq|fmc|website|www\.)\b",
    re.I,
)
_PARTICULARS_BANNER_RE = re.compile(
    r"particulars\s+(?:furnished|declared|above|as\s+declared)\s+by\s+(?:the\s+)?(?:shipper|merchant)",
    re.I,
)
_LEGAL_PROSE_RE = re.compile(
    r"\b(?:carrier|merchant|hague|visby|received\s+by|apparent\s+good\s+order|in\s+witness\s+whereof|"
    r"terms\s+and\s+conditions|reverse\s+side|jurisdiction|liable|liability|surrender|original\s+bill|"
    r"indemnify|freight\s+shall|goods\s+herein|stipulations|exceptions|clause|tariff|accomplished|"
    r"void|transport\s+and\s+such|unknown\s+by\s+the\s+carrier|signed\s+by\s+the\s+merchant|"
    r"subject\s+to\s+all\s+the\s+terms|in\s+accepting\s+this|particulars\s+given\s+above|"
    r"on\s+the\s+face\s+and\s+reverse|delivery\s+order)\b",
    re.I,
)
_TITLE_BANNER_RE = re.compile(
    r"\b(?:bill\s+of\s+lading|sea\s+waybill|waybill|combined\s+transport|multimodal|port\s+to\s+port|non-?negotiable)\b",
    re.I,
)
_COMMERCIAL_CLAUSE_RE = re.compile(
    r"\b(?:said\s+to\s+contain|stc\b|shipper'?s\s+load|slac|clean\s+on\s+board|fre?ight\s+(?:prepaid|collect|as\s+arranged)|"
    r"free\s+(?:time|demurrage|detention)|thc|under\s+deck|surrendered|telex|express\s+release|"
    r"p\.?o\.?\s*no|invoice|l/c|order\s+no|contract|say:|total:|net\s+w|tare\s+w|wooden|ispm|fumigat|"
    r"non-?hazard|as\s+addressed|n/m)\b",
    re.I,
)
_SIG_FURNITURE_RE = re.compile(
    r"\b(?:signed\s+(?:on\s+behalf|for|by)|as\s+agent|authorized\s+signature|carrier'?s\s+agent|stamped|by:)\b",
    re.I,
)
_FREIGHT_HDR_RE = re.compile(
    r"\b(?:freight\s*(?:&|and)\s*charges|revenue\s+tons|prepaid|collect|rate|basis|per|currency|exchange\s+rate|charges)\b",
    re.I,
)

# Map grounded R35 atom_types -> canonical Clerk Block roles
_ATOM_TO_BLOCK_ROLE: dict[str, str] = {
    "bl_number": "bl_number",
    "booking_no": "booking_no",
    "alt_doc_ref": "alt_doc_ref",
    "carrier_name": "carrier_name",
    "shipper_name": "shipper_block",
    "shipper_addr": "shipper_block",
    "shipper_id": "shipper_block",
    "shipper_contact": "shipper_block",
    "consignee_name": "consignee_block",
    "consignee_addr": "consignee_block",
    "consignee_id": "consignee_block",
    "consignee_contact": "consignee_block",
    "notify_name": "notify_block",
    "notify_same_as": "notify_block",
    "notify_addr": "notify_block",
    "notify_id": "notify_block",
    "notify_contact": "notify_block",
    "delivery_agent_name": "delivery_agent_block",
    "delivery_agent_addr": "delivery_agent_block",
    "delivery_agent_id": "delivery_agent_block",
    "delivery_agent_contact": "delivery_agent_block",
    "forwarding_agent_name": "forwarding_agent_block",
    "forwarding_agent_addr": "forwarding_agent_block",
    "forwarding_agent_id": "forwarding_agent_block",
    "forwarding_agent_contact": "forwarding_agent_block",
    "consolidator_name": "consolidator_block",
    "consolidator_addr": "consolidator_block",
    "consolidator_id": "consolidator_block",
    "consolidator_contact": "consolidator_block",
    "vessel_name": "vessel_only_block",
    "voyage_no": "voyage_only_block",
    "vessel_imo": "vessel_only_block",
    "place_receipt": "place_receipt_block",
    "port_loading": "port_loading_block",
    "port_discharge": "port_discharge_block",
    "place_delivery": "place_delivery_block",
    "transshipment": "transshipment_block",
    "service_mode": "service_mode_block",
    "goods_marks": "goods_marks_block",
    "goods_pkgs": "goods_pkgs_block",
    "goods_desc": "goods_desc_block",
    "goods_hs": "goods_desc_block",
    "goods_net_wt": "goods_desc_block",
    "goods_origin": "goods_desc_block",
    "goods_dg": "goods_desc_block",
    "goods_handling": "goods_desc_block",
    "goods_gross_wt": "goods_gross_wt_block",
    "goods_vol": "goods_vol_block",
    "ctr_id": "container_manifest_block",
    "ctr_size_type": "container_manifest_block",
    "ctr_seal": "container_manifest_block",
    "ctr_alloc": "container_manifest_block",
    "ctr_vgm": "container_manifest_block",
    "ctr_temp": "container_manifest_block",
    "sob_date": "sob_stamp_block",
    "freight_terms": "freight_terms_block",
    "freight_place": "freight_place_block",
    "issue_place": "issue_place_block",
    "issue_date": "issue_date_block",
    "num_originals": "num_originals_block",
}


def _infer_align(x1: float, x2: float, container_box: tuple[float, float, float, float]) -> str:
    cx1, _cy1, cx2, _cy2 = container_box
    cw = max(1e-4, cx2 - cx1)
    dl = abs(x1 - cx1) / cw
    dr = abs(cx2 - x2) / cw
    dc = abs(((x1 + x2) * 0.5) - ((cx1 + cx2) * 0.5)) / cw
    if dc <= 0.08 and dl > 0.14 and dr > 0.14:
        return "center"
    if dr <= 0.10 and dl > 0.25:
        return "right"
    return "left"


def _compute_block_geom(lines: list[dict[str, Any]]) -> tuple[float, float, float, float, float, float, int]:
    """Compute `(x1, y1, w, h, font_h, pitch_ratio, n_lines)` cleanly from a cluster of OCR lines."""
    lines_s = sorted(lines, key=lambda d: (d["y1"], d["x1"]))
    # Cluster into distinct visual rows so multi-column tables count row count accurately
    rows: list[list[dict[str, Any]]] = []
    for d in lines_s:
        if rows and abs(d["y1"] - rows[-1][0]["y1"]) <= max(0.008, rows[-1][0]["h"] * 0.65):
            rows[-1].append(d)
        else:
            rows.append([d])
    n_rows = len(rows)
    x1 = min(d["x1"] for d in lines_s)
    y1 = min(d["y1"] for d in lines_s)
    x2 = max(d["x2"] for d in lines_s)
    y2 = max(d["y2"] for d in lines_s)
    med_h = float(np.median([d["h"] for d in lines_s]))
    if n_rows >= 2:
        row_ys = [float(np.mean([d["y1"] for d in rw])) for rw in rows]
        diffs = [row_ys[i + 1] - row_ys[i] for i in range(n_rows - 1) if row_ys[i + 1] - row_ys[i] > 0.002]
        pitch = float(np.median(diffs)) if diffs else (y2 - y1 - med_h) / max(1, n_rows - 1)
    else:
        pitch = med_h * 1.22
    pitch_ratio = max(0.90, min(2.40, pitch / max(0.003, med_h)))
    return x1, y1, max(0.012, x2 - x1), max(med_h, y2 - y1), med_h, pitch_ratio, n_rows


def _select_primary_spatial_cluster(
    lines: list[dict[str, Any]],
    target_box: tuple[float, float, float, float],
    *,
    role: str,
    dy_gap: float = 0.038,
    dx_gap: float = 0.14,
    allow_wide_rows: bool = False,
) -> list[dict[str, Any]]:
    """Select the single primary spatially contiguous cluster for a role.

    Eliminates multi-occurrence union-bbox corruption (e.g., B/L No printed at both top-right
    y=0.05 and footer y=0.95 producing h=0.91, or port name matching inside a party address).
    """
    if len(lines) <= 1:
        return list(lines)

    # Deduplicate by region index first
    uniq = list({d["ri"]: d for d in lines}.values())
    if len(uniq) <= 1:
        return uniq

    # Build connected components via vertical & horizontal proximity
    n = len(uniq)
    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        a = uniq[i]
        for j in range(i + 1, n):
            b = uniq[j]
            v_gap = max(0.0, b["y1"] - a["y2"], a["y1"] - b["y2"])
            if v_gap > dy_gap:
                continue
            if not allow_wide_rows:
                h_gap = max(0.0, b["x1"] - a["x2"], a["x1"] - b["x2"])
                if h_gap > dx_gap:
                    continue
            adj[i].append(j)
            adj[j].append(i)

    seen = [False] * n
    clusters: list[list[dict[str, Any]]] = []
    for i in range(n):
        if seen[i]:
            continue
        comp: list[dict[str, Any]] = []
        stack = [i]
        seen[i] = True
        while stack:
            u = stack.pop()
            comp.append(uniq[u])
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
        clusters.append(comp)

    if len(clusters) == 1:
        return clusters[0]

    tx1, ty1, tx2, ty2 = target_box
    tcx, tcy = 0.5 * (tx1 + tx2), 0.5 * (ty1 + ty2)
    is_upper_ref = role in ("bl_number", "booking_no", "alt_doc_ref", "carrier_name", "header_title", "carrier_brand_hq")
    is_route_role = role in (
        "vessel_voyage_block",
        "vessel_only_block",
        "voyage_only_block",
        "place_receipt_block",
        "port_loading_block",
        "port_discharge_block",
        "place_delivery_block",
        "transshipment_block",
    )
    party_leaf_names = {"shipper", "consignee", "notify", "delivery_agent", "forwarding_agent", "consolidator"}

    def _score(cl: list[dict[str, Any]]) -> float:
        in_home = sum(
            1
            for d in cl
            if tx1 - 0.015 <= 0.5 * (d["x1"] + d["x2"]) <= tx2 + 0.015
            and ty1 - 0.015 <= 0.5 * (d["y1"] + d["y2"]) <= ty2 + 0.015
        ) / len(cl)
        cx = float(np.mean([0.5 * (d["x1"] + d["x2"]) for d in cl]))
        cy = float(np.mean([0.5 * (d["y1"] + d["y2"]) for d in cl]))
        dist = math.hypot(cx - tcx, cy - tcy)
        # Rich multi-line clusters (e.g., 10-line goods desc or 10-line legal clause) strongly beat 1-line echoes!
        size_bonus = 1.85 * math.log1p(len(cl)) if role in (
            "goods_desc_block", "container_manifest_block", "shipper_block", "consignee_block",
            "notify_block", "delivery_agent_block", "bottom_left_legal", "bottom_right_legal",
            "upper_right_legal", "mid_full_receipt_strip", "cont_legal_col_0", "cont_legal_col_1", "cont_legal_col_2",
        ) else 0.45 * math.log1p(len(cl))
        sc = 3.0 * in_home - 2.2 * dist + size_bonus
        if is_upper_ref:
            sc -= 2.2 * min(d["y1"] for d in cl)
        if is_route_role:
            party_hit = sum(1 for d in cl if d["leaf_role"] in party_leaf_names) / len(cl)
            sc -= 3.5 * party_hit
        return sc

    best_cl = max(clusters, key=_score)
    return best_cl


def _find_enclosing_leaf_idx(
    bx: tuple[float, float, float, float],
    leaves: list[tuple[int, str, str, tuple[float, float, float, float]]],
) -> tuple[int, str, str, tuple[float, float, float, float]] | None:
    cx = 0.5 * (bx[0] + bx[2])
    cy = 0.5 * (bx[1] + bx[3])
    # Pass 1: Strict exact containment (zero border slop so top-of-cell captions are NEVER stolen by the leaf above!)
    for lf in leaves:
        lx1, ly1, lx2, ly2 = lf[3]
        if lx1 <= cx < lx2 and ly1 <= cy < ly2:
            return lf
    # Pass 2: Small-tolerance border match (preferring the leaf whose top edge is closest below/at cy!)
    best_lf = None
    best_d = 0.04
    for lf in leaves:
        lx1, ly1, lx2, ly2 = lf[3]
        dx = max(0.0, lx1 - cx, cx - lx2)
        dy = max(0.0, ly1 - cy, cy - ly2)
        d = math.hypot(dx, dy)
        if d < best_d:
            best_d = d
            best_lf = lf
    return best_lf


def _snap_caption_to_leaf_below(
    d: dict[str, Any],
    leaves: list[tuple[int, str, str, tuple[float, float, float, float]]],
) -> tuple[int, str, str, tuple[float, float, float, float]] | None:
    """If a printed caption sits near the bottom border of a leaf (rel_y > 0.70), assign it to the leaf
    directly below it (real captions sit at the TOP of their box, never at the bottom of the box above!)."""
    cx = 0.5 * (d["x1"] + d["x2"])
    y1 = d["y1"]
    best = None
    best_dy = 0.024
    for lf in leaves:
        lx1, ly1, lx2, ly2 = lf[3]
        if lx1 - 0.015 <= cx <= lx2 + 0.015 and -0.016 <= (ly1 - y1) <= best_dy and y1 < ly2 - 0.006:
            dy_abs = abs(ly1 - y1)
            if dy_abs < best_dy:
                best_dy = dy_abs
                best = lf
    return best


def extract_decoupled_page_blocks(
    *,
    g_page: GuillotinePageRecord,
    regions: Sequence[Mapping[str, Any]],
    page_width: float,
    page_height: float,
    grounded_atoms_by_ri: Mapping[int, list[tuple[str, int]]],
    font_sha_by_ri: Mapping[int, str] | None = None,
) -> tuple[list[LeafCaptionBlock], list[MacroStaticBlock], ClerkStylePlan, list[ClerkBlockSpec], dict[str, Any]]:
    """Decompose one real B/L page cleanly into Blank-Form Furniture + ClerkStylePlan + ClerkBlocks."""
    pw = max(1.0, float(page_width))
    ph = max(1.0, float(page_height))
    resolved = resolve_flat_tree_boxes(g_page.global_frame, g_page.nodes)
    leaves: list[tuple[int, str, str, tuple[float, float, float, float]]] = [
        (ni, nd.zone_type, nd.leaf_role, resolved[ni])
        for ni, nd in enumerate(g_page.nodes)
        if nd.node_kind == "leaf"
    ]

    # Identify majority Clerk PDF font binary (when native PDF font metadata is available)
    clerk_font_shas: set[str] = set()
    if font_sha_by_ri:
        tgt_shas = collections.Counter(
            font_sha_by_ri[ri]
            for ri in grounded_atoms_by_ri
            if font_sha_by_ri.get(ri)
        )
        if tgt_shas:
            top_cnt = tgt_shas.most_common(1)[0][1]
            clerk_font_shas = {sha for sha, c in tgt_shas.items() if c >= max(3, int(top_cnt * 0.25))}

    # Index all OCR regions with exact enclosing leaf + normalized coords
    indexed: list[dict[str, Any]] = []
    for ri, rg in enumerate(regions):
        txt = str(rg.get("text") or "").strip()
        bx_raw = rg.get("box") or rg.get("bbox")
        if not txt or not bx_raw or len(bx_raw) != 4:
            continue
        x1 = max(0.0, min(0.998, float(bx_raw[0]) / pw))
        y1 = max(0.0, min(0.998, float(bx_raw[1]) / ph))
        x2 = max(x1 + 0.002, min(1.0, float(bx_raw[2]) / pw))
        y2 = max(y1 + 0.002, min(1.0, float(bx_raw[3]) / ph))
        w, h = x2 - x1, y2 - y1
        is_rot = h > 1.8 * max(1e-4, w) and h >= 0.03
        lf = _find_enclosing_leaf_idx((x1, y1, x2, y2), leaves)
        indexed.append(
            {
                "ri": ri,
                "text": txt,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "w": w,
                "h": h,
                "is_rot": is_rot,
                "leaf_idx": lf[0] if lf else -1,
                "zone_type": lf[1] if lf else "unknown",
                "leaf_role": lf[2] if lf else "none",
                "leaf_box": lf[3] if lf else (0.0, 0.0, 1.0, 1.0),
                "atoms": list(grounded_atoms_by_ri.get(ri) or ()),
                "font_sha": (font_sha_by_ri or {}).get(ri, ""),
            }
        )

    # 1. Partition every OCR line into BLANK_FORM vs CLERK_TYPED
    leaf_cap_lines: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    macro_lines: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    clerk_by_role: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    ungrounded_cargo_clauses: list[dict[str, Any]] = []
    residual_blank_lines: list[dict[str, Any]] = []
    n_blank_lns = n_clerk_lns = 0

    is_legal_pg = g_page.page_index > 0 and g_page.page_archetype == "legal_terms"

    for d in indexed:
        txt = d["text"]
        y1, x1, h = d["y1"], d["x1"], d["h"]
        lx1, ly1, lx2, ly2 = d["leaf_box"]
        rel_y = (y1 - ly1) / max(0.008, ly2 - ly1)
        lr = d["leaf_role"]
        zt = d["zone_type"]

        # A. Grounded shipment target atom -> strictly CLERK_TYPED
        if d["atoms"]:
            n_clerk_lns += 1
            for at, _inst in d["atoms"]:
                br = _ATOM_TO_BLOCK_ROLE.get(at)
                if br:
                    clerk_by_role[br].append(d)
            continue

        # B. Legal Terms continuation page (Page 1+) -> strictly BLANK_FORM columns
        if is_legal_pg:
            n_blank_lns += 1
            if d["is_rot"]:
                macro_lines["rotated_margin"].append(d)
            elif y1 < 0.08:
                macro_lines["header_title"].append(d)
            elif y1 > 0.94:
                macro_lines["bottom_terms_bar"].append(d)
            else:
                cx = 0.5 * (x1 + d["x2"])
                col_r = "cont_legal_col_0" if cx < 0.36 else ("cont_legal_col_1" if cx < 0.67 else "cont_legal_col_2")
                macro_lines[col_r].append(d)
            continue

        # C. Rotated margin -> BLANK_FORM
        if d["is_rot"]:
            n_blank_lns += 1
            macro_lines["rotated_margin"].append(d)
            continue

        # D. Bottom terms bar (y > 0.94) -> BLANK_FORM
        if y1 >= 0.945 and len(txt) <= 90:
            n_blank_lns += 1
            macro_lines["bottom_terms_bar"].append(d)
            continue

        # E. Header title banner (top 16%, tall/title text) & Header aux metadata (`SCAC`, `ORIGINAL`, `PAGE`, `RIDER PAGES`)
        if y1 < 0.16 and _TITLE_BANNER_RE.search(txt) and len(txt) <= 58 and (h >= 0.0115 or lr == "header_banner") and not re.search(r"\b(?:b/?l|bill\s+of\s+lading)\s*no\b", txt, re.I):
            n_blank_lns += 1
            macro_lines["header_title"].append(d)
            continue
        if y1 < 0.135 and _HEADER_AUX_META_RE.search(txt) and len(txt) <= 68 and not _LEGAL_PROSE_RE.search(txt) and lr != "bl_number":
            n_blank_lns += 1
            macro_lines["header_aux_meta"].append(d)
            continue

        # F. Numbered / static cell captions & cargo particulars banner — MUST run BEFORE legal prose
        #    so long captions like `CONSIGNEE: This B/L is not negotiable...` or `NOTIFY PARTIES: (No responsibility
        #    shall attach to the Carrier...)` stay cleanly in their cell instead of polluting `upper_right_legal`!
        is_comm_clause = bool(_COMMERCIAL_CLAUSE_RE.search(txt))
        is_form_font = bool(clerk_font_shas and d["font_sha"] and d["font_sha"] not in clerk_font_shas)
        is_clerk_font = bool(clerk_font_shas and d["font_sha"] and d["font_sha"] in clerk_font_shas)
        if _PARTICULARS_BANNER_RE.search(txt) and 0.34 <= y1 <= 0.80:
            n_blank_lns += 1
            macro_lines["cargo_particulars_banner"].append(d)
            continue
        is_num_cap = bool(_NUMBERED_CAPTION_RE.match(txt)) and len(txt) <= 135 and not is_comm_clause
        is_stat_cap = bool(_STATIC_CAPTION_RE.match(txt)) and len(txt) <= 135 and not is_comm_clause
        if (is_num_cap or is_stat_cap) and d["leaf_idx"] >= 0:
            # If a printed caption landed at the very bottom of the leaf above (rel_y > 0.65), snap it cleanly
            # to the leaf directly below whose top border it sits on!
            target_li, target_zt, target_lr, target_lbx = d["leaf_idx"], zt, lr, d["leaf_box"]
            target_rel_y = rel_y
            if rel_y > 0.65:
                below_lf = _snap_caption_to_leaf_below(d, leaves)
                if below_lf is not None:
                    target_li, target_zt, target_lr, target_lbx = below_lf
                    target_rel_y = max(0.0, (y1 - target_lbx[1]) / max(0.008, target_lbx[3] - target_lbx[1]))
            if target_lr == "freight_table_band" and _FREIGHT_HDR_RE.search(txt) and len(txt) <= 45:
                n_blank_lns += 1
                macro_lines["freight_header_block"].append(d)
                continue
            if target_lr == "signature_stamp" and _SIG_FURNITURE_RE.search(txt) and len(txt) <= 64:
                n_blank_lns += 1
                macro_lines["signature_furniture"].append(d)
                continue
            cap_y_limit = 0.16 if target_zt == "cargo" else (0.48 if target_lr == "shipper" else 0.38)
            cap_y_ok = target_rel_y <= cap_y_limit
            if cap_y_ok and (
                not leaf_cap_lines.get(target_li)
                or (
                    abs(y1 - leaf_cap_lines[target_li][0]["y1"]) <= 0.022
                    and abs(x1 - leaf_cap_lines[target_li][0]["x1"]) <= 0.08
                )
            ):
                n_blank_lns += 1
                leaf_cap_lines[target_li].append(d)
                continue
            # Secondary captions inside coarse route or footer cells -> dedicated learned MacroStatic slots!
            if y1 >= 0.72 and len(txt) <= 64 and (h <= 0.0105 or is_form_font):
                n_blank_lns += 1
                macro_lines["footer_aux_captions"].append(d)
                continue
            if 0.28 <= y1 <= 0.44 and target_zt == "route" and len(txt) <= 58 and (h <= 0.0105 or is_form_font):
                n_blank_lns += 1
                macro_lines["route_aux_captions"].append(d)
                continue

        # G. Printed legal receipt / witness prose -> strictly quadrant-guarded BLANK_FORM macro legal slots!
        is_legal = bool(_LEGAL_PROSE_RE.search(txt)) and len(txt) >= 18
        if is_legal or (
            lr in ("witness_legal_footer", "carrier_notice_aux")
            and rel_y > 0.10
            and len(txt) >= 24
            and (is_form_font or h <= 0.0088)
        ):
            n_blank_lns += 1
            cx = 0.5 * (x1 + d["x2"])
            if y1 < 0.38 and x1 >= 0.44:
                macro_lines["upper_right_legal"].append(d)
            elif d["w"] >= 0.50 and 0.65 <= y1 <= 0.85:
                macro_lines["mid_full_receipt_strip"].append(d)
            elif y1 >= 0.70 and cx < 0.50:
                macro_lines["bottom_left_legal"].append(d)
            elif y1 >= 0.70 and cx >= 0.48:
                macro_lines["bottom_right_legal"].append(d)
            else:
                residual_blank_lines.append(d)
            continue

        # H. Freight header row & Signature furniture in footer
        if y1 >= 0.66 and _FREIGHT_HDR_RE.search(txt) and len(txt) <= 45 and (h <= 0.0095 or is_form_font):
            n_blank_lns += 1
            macro_lines["freight_header_block"].append(d)
            continue
        if y1 >= 0.72 and _SIG_FURNITURE_RE.search(txt) and len(txt) <= 58:
            n_blank_lns += 1
            macro_lines["signature_furniture"].append(d)
            continue

        # I. Upper-right carrier HQ / brand block (strictly upper-right header/brand band, never stray body lines)
        if y1 < 0.24 and x1 >= 0.45 and (lr in ("header_banner", "carrier_notice_aux") or (is_form_font and y1 < 0.18)):
            n_blank_lns += 1
            macro_lines["carrier_brand_hq"].append(d)
            continue

        # J. Ungrounded clerk content inside Cargo or Party cells:
        #    - Authentic commercial clauses -> `cargo_remarks_0/1`
        #    - Ungrounded goods desc / marks / party body continuations -> attach to their semantic Clerk block!
        if (0.34 <= y1 <= 0.80 or zt == "cargo") and rel_y > 0.07 and not is_form_font:
            if _COMMERCIAL_CLAUSE_RE.search(txt):
                n_clerk_lns += 1
                ungrounded_cargo_clauses.append(d)
                continue
            if lr == "cargo_col_description" and len(txt) >= 5:
                n_clerk_lns += 1
                clerk_by_role["goods_desc_block"].append(d)
                continue
            if lr == "cargo_col_marks" and 3 <= len(txt) <= 36:
                n_clerk_lns += 1
                clerk_by_role["goods_marks_block"].append(d)
                continue
            if is_clerk_font and len(txt) >= 8 and lr not in (
                "cargo_col_packages",
                "cargo_col_weight",
                "cargo_col_measurement",
                "cargo_col_container",
            ):
                n_clerk_lns += 1
                ungrounded_cargo_clauses.append(d)
                continue

        party_leaf_to_blk = {
            "shipper": "shipper_block",
            "consignee": "consignee_block",
            "notify": "notify_block",
            "delivery_agent": "delivery_agent_block",
            "forwarding_agent": "forwarding_agent_block",
            "consolidator": "consolidator_block",
        }
        if lr in party_leaf_to_blk and rel_y > 0.20 and not is_form_font and len(txt) >= 3:
            n_clerk_lns += 1
            clerk_by_role[party_leaf_to_blk[lr]].append(d)
            continue

        # K. Remaining static form text: collect residual static lines so legal paragraphs can absorb
        #    their own keyword-free wrapped continuation lines!
        n_blank_lns += 1
        if y1 >= 0.72 and h <= 0.0092 and len(txt) >= 24 and (is_form_font or lr == "witness_legal_footer"):
            cx = 0.5 * (x1 + d["x2"])
            macro_lines["bottom_left_legal" if cx < 0.49 else "bottom_right_legal"].append(d)
        elif d["leaf_idx"] >= 0 and rel_y <= 0.30 and len(txt) <= 52 and (is_form_font or h <= 0.0092):
            leaf_cap_lines[d["leaf_idx"]].append(d)
        else:
            residual_blank_lines.append(d)

    # 2. Build Stage 1B LeafCaptionBlocks (1 per Flow v6.1 leaf!)
    leaf_captions: list[LeafCaptionBlock] = []
    for ni, _zt, lr, lbx in leaves:
        lx1, ly1, lx2, ly2 = lbx
        lw = max(0.01, lx2 - lx1)
        lh = max(0.008, ly2 - ly1)
        clns = leaf_cap_lines.get(ni) or []
        if not clns:
            leaf_captions.append(
                LeafCaptionBlock(
                    leaf_idx=ni,
                    leaf_role=lr,
                    exists=False,
                    dx_rel=0.02,
                    dy_rel=0.05,
                    w_rel=0.45,
                    font_h=0.0072,
                    pitch_ratio=1.18,
                    n_lines=1,
                    caption_style="none",
                    align="left",
                    caption_number=0,
                )
            )
            continue
        # Keep only the single top-left caption cluster inside the cell (prevents mid-cell dy_rel/dx_rel drift!)
        clns.sort(key=lambda d: (d["y1"], d["x1"]))
        top_y = clns[0]["y1"]
        left_x = clns[0]["x1"]
        cap_grp = [d for d in clns if d["y1"] - top_y <= 0.025 and abs(d["x1"] - left_x) <= 0.08][:3]
        bx1, by1, bw, _bh, fh, pr, nl = _compute_block_geom(cap_grp)
        t0 = cap_grp[0]["text"]
        m_num = _NUMBERED_CAPTION_RE.match(t0)
        c_num = int(m_num.group(1) or m_num.group(2)) if m_num else 0
        if nl >= 2:
            c_style = "multi_line_wrap"
        elif c_num > 0:
            c_style = "numbered_prefix"
        elif t0.isupper() and len(t0) >= 4:
            c_style = "upper_bold"
        else:
            c_style = "plain_title"
        leaf_captions.append(
            LeafCaptionBlock(
                leaf_idx=ni,
                leaf_role=lr,
                exists=True,
                dx_rel=clamp01((bx1 - lx1) / lw),
                dy_rel=clamp01((by1 - ly1) / lh),
                w_rel=clamp01(bw / lw),
                font_h=max(0.0045, min(0.014, fh)),
                pitch_ratio=pr,
                n_lines=min(3, nl),
                caption_style=c_style,
                align=_infer_align(bx1, bx1 + bw, lbx),
                caption_number=c_num,
            )
        )

    # 2b. Absorb keyword-free wrapped continuation lines directly adjacent to confirmed legal prose anchors
    #     (strictly respecting quadrant bounds so footer legal blocks expand cleanly down to y=0.98!)
    _LEGAL_MACRO_ROLES = {"upper_right_legal", "bottom_left_legal", "bottom_right_legal", "mid_full_receipt_strip"}
    _LEGAL_QUAD_BOUNDS: dict[str, tuple[float, float, float, float]] = {
        "upper_right_legal": (0.44, 0.06, 0.99, 0.39),
        "mid_full_receipt_strip": (0.01, 0.65, 0.99, 0.87),
        "bottom_left_legal": (0.01, 0.70, 0.56, 0.99),
        "bottom_right_legal": (0.45, 0.70, 0.99, 0.99),
    }
    if residual_blank_lines:
        for l_role in ("upper_right_legal", "bottom_left_legal", "bottom_right_legal", "mid_full_receipt_strip"):
            anc = macro_lines.get(l_role)
            if not anc:
                continue
            qx1, qy1, qx2, qy2 = _LEGAL_QUAD_BOUNDS[l_role]
            changed = True
            while changed:
                changed = False
                ax1 = max(qx1, min(d["x1"] for d in anc) - 0.05)
                ax2 = min(qx2, max(d["x2"] for d in anc) + 0.05)
                ay1 = max(qy1, min(d["y1"] for d in anc) - 0.035)
                ay2 = min(qy2, max(d["y2"] for d in anc) + 0.042)
                still_res: list[dict[str, Any]] = []
                for rd in residual_blank_lines:
                    if (
                        not rd["is_rot"]
                        and rd["h"] <= 0.0105
                        and len(rd["text"]) >= 10
                        and rd["x1"] >= ax1
                        and rd["x2"] <= ax2
                        and ay1 <= rd["y1"] <= ay2
                    ):
                        anc.append(rd)
                        changed = True
                    else:
                        still_res.append(rd)
                residual_blank_lines = still_res

    # 3. Build Stage 1B MacroStaticBlocks (17 canonical slots!)
    frame_bx = (
        float(g_page.global_frame.frame_x1),
        float(g_page.global_frame.frame_y1),
        float(g_page.global_frame.frame_x2),
        float(g_page.global_frame.frame_y2),
    )
    _MACRO_TARGET_BOXES: dict[str, tuple[float, float, float, float]] = {
        "header_title": (0.03, 0.01, 0.96, 0.15),
        "header_aux_meta": (0.03, 0.02, 0.97, 0.14),
        "carrier_brand_hq": (0.45, 0.01, 0.97, 0.22),
        "upper_right_legal": (0.46, 0.08, 0.97, 0.37),
        "route_aux_captions": (0.03, 0.28, 0.97, 0.44),
        "cargo_particulars_banner": (0.04, 0.38, 0.96, 0.50),
        "bottom_left_legal": (0.02, 0.70, 0.52, 0.98),
        "bottom_right_legal": (0.47, 0.70, 0.97, 0.98),
        "mid_full_receipt_strip": (0.03, 0.65, 0.97, 0.85),
        "freight_header_block": (0.03, 0.68, 0.96, 0.84),
        "footer_aux_captions": (0.03, 0.72, 0.96, 0.97),
        "signature_furniture": (0.46, 0.78, 0.97, 0.97),
        "bottom_terms_bar": (0.03, 0.93, 0.97, 0.99),
        "rotated_margin": (0.0, 0.05, 0.06, 0.95),
        "cont_legal_col_0": (0.02, 0.05, 0.36, 0.95),
        "cont_legal_col_1": (0.34, 0.05, 0.68, 0.95),
        "cont_legal_col_2": (0.66, 0.05, 0.98, 0.95),
    }
    macro_blocks: list[MacroStaticBlock] = []
    for role in MACRO_STATIC_ROLES:
        mlns = macro_lines.get(role) or []
        if mlns and role not in ("rotated_margin", "footer_aux_captions", "header_aux_meta", "route_aux_captions"):
            tbox = _MACRO_TARGET_BOXES.get(role, frame_bx)
            is_wide_m = role in ("freight_header_block", "mid_full_receipt_strip", "header_title", "bottom_terms_bar", "cargo_particulars_banner")
            mlns = _select_primary_spatial_cluster(
                mlns,
                tbox,
                role=role,
                dy_gap=0.032 if role in ("header_title", "freight_header_block", "signature_furniture", "bottom_terms_bar", "cargo_particulars_banner") else 0.058,
                dx_gap=0.18,
                allow_wide_rows=is_wide_m,
            )
        if role in _LEGAL_MACRO_ROLES and len(mlns) == 1:
            t0 = mlns[0]["text"]
            if len(t0) < 36 or not _LEGAL_PROSE_RE.search(t0):
                mlns = []
        if not mlns:
            macro_blocks.append(
                MacroStaticBlock(
                    role=role,
                    exists=False,
                    x1=0.05,
                    y1=0.05,
                    w=0.20,
                    h=0.02,
                    font_h=0.0075,
                    pitch_ratio=1.18,
                    n_lines=1,
                    align="left",
                    is_rotated=(role == "rotated_margin"),
                )
            )
            continue
        bx1, by1, bw, bh, fh, pr, nl = _compute_block_geom(mlns)
        # Authentic legal paragraphs are tight 6pt prose (`pitch_ratio` in [1.10, 1.42]); prevent gap inflation!
        if role in _LEGAL_MACRO_ROLES or role.startswith("cont_legal_col_"):
            pr = min(1.42, max(1.10, pr))
            nl = max(nl, min(60, round(bh / max(0.006, fh * pr))))
        macro_blocks.append(
            MacroStaticBlock(
                role=role,
                exists=True,
                x1=bx1,
                y1=by1,
                w=bw,
                h=bh,
                font_h=max(0.0045, min(0.026, fh)),
                pitch_ratio=pr,
                n_lines=min(60, nl),
                align=_infer_align(bx1, bx1 + bw, frame_bx),
                is_rotated=(role == "rotated_margin"),
            )
        )

    # 3b. Clean cross-party line theft while preserving right-corner party IDs (VAT/TIN/TRN)!
    _party_own_leaf = {
        "shipper_block": ("shipper", "shipper_id"),
        "consignee_block": ("consignee", "consignee_id"),
        "notify_block": ("notify", "notify_id"),
        "delivery_agent_block": ("delivery_agent", "delivery_agent_id"),
        "forwarding_agent_block": ("forwarding_agent", "forwarding_agent_id"),
        "consolidator_block": ("consolidator", "consolidator_id"),
    }
    _all_party_leaves = {v[0] for v in _party_own_leaf.values()}
    for p_blk, (own_lr, id_atom) in _party_own_leaf.items():
        raw_p = clerk_by_role.get(p_blk)
        if not raw_p:
            continue
        in_own = [d for d in raw_p if d["leaf_role"] == own_lr]
        if in_own:
            min_y = min(d["y1"] for d in in_own)
            max_y = max(d["y2"] for d in in_own)
            # Keep genuine corner party IDs aligned vertically with this party box even if outside leaf x2!
            corner_ids = [
                d
                for d in raw_p
                if d["leaf_role"] != own_lr
                and any(a == id_atom for a, _ in d["atoms"])
                and (min_y - 0.04) <= d["y1"] <= (max_y + 0.04)
            ]
            clerk_by_role[p_blk] = list({d["ri"]: d for d in (*in_own, *corner_ids)}.values())
        else:
            not_other = [d for d in raw_p if d["leaf_role"] not in _all_party_leaves]
            if not_other:
                clerk_by_role[p_blk] = not_other

    # Pre-cluster every grounded role cleanly BEFORE Stage 2A style habit inference!
    _compact_roles = {
        "bl_number", "booking_no", "alt_doc_ref", "carrier_name",
        "vessel_only_block", "voyage_only_block", "place_receipt_block",
        "port_loading_block", "port_discharge_block", "place_delivery_block",
        "transshipment_block", "service_mode_block", "sob_stamp_block",
        "freight_terms_block", "freight_place_block", "issue_place_block",
        "issue_date_block", "num_originals_block",
    }
    for r_k in list(clerk_by_role.keys()):
        raw_r = clerk_by_role[r_k]
        if not raw_r:
            continue
        hb_r = resolve_block_home_box(g_page, r_k)
        # Preserve corner party IDs during pre-clustering so Step 4c detects right_corner cleanly!
        pid_extra = []
        if r_k in _party_own_leaf:
            id_atom = _party_own_leaf[r_k][1]
            pid_extra = [d for d in raw_r if any(a == id_atom for a, _ in d["atoms"])]
        dy_g = (
            0.028
            if r_k in _compact_roles
            else (0.14 if r_k == "container_manifest_block" else (0.085 if r_k == "goods_desc_block" else 0.048))
        )
        clustered = _select_primary_spatial_cluster(
            raw_r,
            hb_r,
            role=r_k,
            dy_gap=dy_g,
            dx_gap=0.14 if r_k not in ("goods_marks_block", "goods_pkgs_block", "goods_gross_wt_block", "goods_vol_block") else 0.09,
            allow_wide_rows=(r_k in ("container_manifest_block", "shipper_block", "consignee_block", "notify_block")),
        )
        if pid_extra and clustered:
            c_min_y = min(d["y1"] for d in clustered) - 0.04
            c_max_y = max(d["y2"] for d in clustered) + 0.04
            keep_ids = [d for d in pid_extra if c_min_y <= d["y1"] <= c_max_y]
            clustered = list({d["ri"]: d for d in (*clustered, *keep_ids)}.values())
        clerk_by_role[r_k] = clustered

    # 4. Extract Stage 2A Discrete ClerkStylePlan directly from grounded Clerk lines!
    # 4a. Vessel + Voyage merge check
    v_lns = clerk_by_role.get("vessel_only_block") or []
    y_lns = clerk_by_role.get("voyage_only_block") or []
    merge_vv = True
    if v_lns and y_lns:
        v_ris = {d["ri"] for d in v_lns}
        y_ris = {d["ri"] for d in y_lns}
        merge_vv = bool(v_ris & y_ris) or abs(v_lns[0]["y1"] - y_lns[0]["y1"]) <= 0.014
        if merge_vv:
            merged_d = {d["ri"]: d for d in (*v_lns, *y_lns)}
            clerk_by_role["vessel_voyage_block"] = list(merged_d.values())
            clerk_by_role.pop("vessel_only_block", None)
            clerk_by_role.pop("voyage_only_block", None)
    elif v_lns and not y_lns:
        clerk_by_role["vessel_voyage_block"] = list(v_lns)
        clerk_by_role.pop("vessel_only_block", None)

    # 4b. Issue Place + Date merge check
    ip_lns = clerk_by_role.get("issue_place_block") or []
    id_lns = clerk_by_role.get("issue_date_block") or []
    merge_issue = False
    if ip_lns and id_lns:
        ip_ris = {d["ri"] for d in ip_lns}
        id_ris = {d["ri"] for d in id_lns}
        merge_issue = bool(ip_ris & id_ris) or abs(ip_lns[0]["y1"] - id_lns[0]["y1"]) <= 0.014
        if merge_issue:
            merged_d = {d["ri"]: d for d in (*ip_lns, *id_lns)}
            clerk_by_role["issue_combined_block"] = list(merged_d.values())
            clerk_by_role.pop("issue_place_block", None)
            clerk_by_role.pop("issue_date_block", None)

    # 4c. Party ID corner vs inline check (works on BOTH R35 gold AND R34v2 silver party boxes!)
    corner_hits = inline_hits = 0
    for p_pfx, p_blk, c_blk in (
        ("shipper", "shipper_block", "shipper_id_corner"),
        ("consignee", "consignee_block", "consignee_id_corner"),
        ("notify", "notify_block", "notify_id_corner"),
    ):
        plns = clerk_by_role.get(p_blk) or []
        nm_lns = [d for d in plns if any(a == f"{p_pfx}_name" for a, _ in d["atoms"])] or plns[:1]
        pid_lns = [
            d
            for d in plns
            if any(a == f"{p_pfx}_id" for a, _ in d["atoms"]) or bool(_PARTY_ID_TEXT_RE.search(d["text"]))
        ]
        if nm_lns and pid_lns:
            nx1 = min(d["x1"] for d in nm_lns)
            far_right = [d for d in pid_lns if d["x1"] - nx1 >= 0.12]
            if far_right:
                corner_hits += 1
                far_ris = {d["ri"] for d in far_right}
                clerk_by_role[c_blk] = far_right
                rem_p = [d for d in plns if d["ri"] not in far_ris]
                if rem_p:
                    clerk_by_role[p_blk] = rem_p
            else:
                inline_hits += 1
    party_id_style = "right_corner" if corner_hits > 0 and corner_hits >= inline_hits else "inline_below"

    # 4d. SOB & Freight placement zones
    sob_lns = clerk_by_role.get("sob_stamp_block") or []
    sob_zone = "cargo_canvas" if (sob_lns and sob_lns[0]["y1"] < 0.72) else "footer_cell"
    fr_lns = clerk_by_role.get("freight_terms_block") or []
    fr_zone = "cargo_canvas" if (fr_lns and fr_lns[0]["y1"] < 0.72) else "footer_cell"

    # 4e. Cluster authentic commercial cargo clauses into at most 2 coherent aligned Cargo Remarks blocks!
    n_rem_blks = 0
    if ungrounded_cargo_clauses and g_page.page_index == 0:
        ungrounded_cargo_clauses.sort(key=lambda d: (d["y1"], d["x1"]))
        rem_clusters: list[list[dict[str, Any]]] = []
        for d in ungrounded_cargo_clauses:
            placed_c = False
            for cl in rem_clusters:
                if abs(d["y1"] - cl[-1]["y2"]) <= 0.036 and abs(d["x1"] - cl[0]["x1"]) <= 0.10:
                    cl.append(d)
                    placed_c = True
                    break
            if not placed_c:
                rem_clusters.append([d])
        valid_clusters = [
            cl
            for cl in rem_clusters
            if len(cl) >= 2 or any(_COMMERCIAL_CLAUSE_RE.search(x["text"]) for x in cl)
        ]
        valid_clusters.sort(key=lambda cl: -len(cl))
        for ci, cl in enumerate(valid_clusters[:2]):
            clerk_by_role[f"cargo_remarks_{ci}"] = cl
            n_rem_blks += 1

    # 4f. Infer Cargo Layout Mode from container manifest geometry + page count
    ctr_lns = clerk_by_role.get("container_manifest_block") or []
    if g_page.total_pages >= 2 and g_page.page_index == 0 and not ctr_lns:
        cargo_mode = "rider_deferred"
    elif ctr_lns:
        c_x1, c_y1, c_w, _ch, _cfh, _cpr, c_rows = _compute_block_geom(ctr_lns)
        same_row_multi = len(ctr_lns) >= max(2, c_rows * 2)
        if same_row_multi and c_w >= 0.52 and c_y1 >= 0.50:
            cargo_mode = "open_canvas_mid_table"
        elif any("/" in d["text"] for d in ctr_lns) and c_w <= 0.52:
            cargo_mode = "inline_slash"
        elif c_rows >= 3 and c_x1 <= 0.12 and c_w <= 0.36:
            cargo_mode = "hapag_stacked_ctr"
        elif same_row_multi and c_w >= 0.65:
            cargo_mode = "edi_80col_mono"
        else:
            cargo_mode = "column_aligned"
    else:
        cargo_mode = "column_aligned"

    # 4g. Infer Clerk Font Family cleanly from letter-case ratio, character width pitch, & box height
    all_clerk_lns = [d for lns in clerk_by_role.values() for d in lns]
    if all_clerk_lns:
        alpha_lns = [d for d in all_clerk_lns if any(c.isalpha() for c in d["text"])]
        letter_up = (
            float(
                np.mean(
                    [
                        sum(c.isupper() for c in d["text"]) / max(1, sum(c.isalpha() for c in d["text"]))
                        for d in alpha_lns
                    ]
                )
            )
            if alpha_lns
            else 0.85
        )
        med_ch_w = float(np.median([d["w"] / max(1, len(d["text"])) for d in all_clerk_lns]))
        med_ch_h = float(np.median([d["h"] for d in all_clerk_lns]))
    else:
        letter_up, med_ch_w, med_ch_h = 0.85, 0.007, 0.009
    if cargo_mode == "edi_80col_mono" or (med_ch_w >= 0.0096 and letter_up >= 0.90):
        c_font = "mono_edi"
    elif letter_up >= 0.94 and med_ch_h >= 0.0098:
        c_font = "sans_med"
    elif letter_up < 0.78 and med_ch_h <= 0.0096:
        c_font = "serif"
    else:
        c_font = "sans_reg"

    clerk_style = ClerkStylePlan(
        cargo_layout_mode=cargo_mode,
        party_id_style=party_id_style,
        merge_vessel_voyage=merge_vv,
        merge_issue_place_date=merge_issue,
        sob_placement=sob_zone,
        freight_terms_placement=fr_zone,
        clerk_font_family=c_font,
        n_cargo_remarks_blocks=n_rem_blks,
    )

    # 5. Build Stage 2B Logical ClerkBlockSpecs (primary contiguous cluster per role, strict canonical order!)
    clerk_blocks: list[ClerkBlockSpec] = []
    for role in CLERK_BLOCK_ROLES:
        raw_lns = clerk_by_role.get(role)
        if not raw_lns:
            continue
        hb = resolve_block_home_box(g_page, role, clerk_style=clerk_style)
        dy_g_f = (
            0.028
            if (role in _compact_roles or role in ("vessel_voyage_block", "issue_combined_block"))
            else (0.14 if role == "container_manifest_block" else (0.085 if role == "goods_desc_block" else 0.048))
        )
        uniq_lns = _select_primary_spatial_cluster(
            raw_lns,
            hb,
            role=role,
            dy_gap=dy_g_f,
            dx_gap=0.14 if role not in ("goods_marks_block", "goods_pkgs_block", "goods_gross_wt_block", "goods_vol_block") else 0.09,
            allow_wide_rows=(role in ("container_manifest_block", "vessel_voyage_block", "issue_combined_block")),
        )
        bx1, by1, bw, bh, fh, pr, nl = _compute_block_geom(uniq_lns)
        full_txt = " ".join(d["text"] for d in sorted(uniq_lns, key=lambda x: (x["y1"], x["x1"])))
        tot_c = len(full_txt)
        max_wc = max((len(w) for w in full_txt.split()), default=4)
        dg = sum(ch.isdigit() for ch in full_txt)
        hb_w = max(0.08, hb[2] - hb[0])
        est_l = max(1, min(24, math.ceil(tot_c / max(16, int(hb_w * 112.0)))))
        clerk_blocks.append(
            ClerkBlockSpec(
                role=role,
                total_chars=tot_c,
                max_word_chars=max_wc,
                est_lines_8pt=est_l,
                n_subitems=len(uniq_lns),
                digit_frac=dg / max(1, tot_c),
                home_box=hb,
                x1=bx1,
                y1=by1,
                w=bw,
                h=bh,
                font_h=max(0.0045, min(0.022, fh)),
                pitch_ratio=pr,
                n_lines=min(24, nl),
                align=_infer_align(bx1, bx1 + bw, hb),
            )
        )

    meta = {
        "n_ocr_regions": len(indexed),
        "n_blank_form_lines": n_blank_lns,
        "n_clerk_typed_lines": n_clerk_lns,
        "n_active_leaf_captions": sum(1 for c in leaf_captions if c.exists),
        "n_active_macro_static": sum(1 for m in macro_blocks if m.exists),
        "n_active_clerk_blocks": len(clerk_blocks),
    }
    return leaf_captions, macro_blocks, clerk_style, clerk_blocks, meta
