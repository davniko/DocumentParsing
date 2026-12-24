"""Privacy-Clean (Blank Form <-> Grounded Clerk Atom Sequence) Extractor & Auditor.

Partitions every OCR region across the `1,468` leak-free Flow v6.1 real training B/Ls
(and `169` unseen validation B/Ls) into four explicit, verifiable layers using exact
character-level semantic bindings (`graph.by_path`), native PDF font binaries
(`physical.anchors.font_sha256` & `em`), physical rule topology (`topology.ambiguous`),
and resolved Flow v6.1 Guillotine cell geometry:

  1. `GROUNDED_TARGET_ATOM`  -- OCR region carrying >=1 grounded R35/R34 field path.
  2. `BLANK_FORM_STATIC`     -- Pre-printed form captions, column headers, brand banners,
                                legal receipt/terms prose, bottom bars, rotated margins.
  3. `CLERK_AUXILIARY_TYPED` -- Non-target typed clerk lines (commercial clauses, STC,
                                SAY totals, stamps, sub-table headers, refs) sharing
                                the clerk's font binary (digital) or target body band.
  4. `UNCLASSIFIED_RESIDUAL` -- Regions not cleanly attributable to (1)-(3), reported
                                transparently so blind spots are measured before modeling.
"""

from __future__ import annotations

import collections
import gzip
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from document_ocr.synthesis.flow_v6.guillotine_schema import (
    GuillotineDocumentRecord,
    resolve_flat_tree_boxes,
)

_FIRST_IDX_RE = re.compile(r"\[(\d+)\]")

# Clean, PII-free morphological filler subtypes for non-target Clerk typed lines.
AUX_FILLER_SUBTYPES: tuple[str, ...] = (
    "aux_party_body",
    "aux_party_id_or_contact",
    "aux_upper_ref_code",
    "aux_route_value",
    "aux_cargo_clause_caps",
    "aux_cargo_narrative",
    "aux_cargo_numeric_spec",
    "aux_cargo_short_mark",
    "aux_freight_label_or_amt",
    "aux_footer_office_or_sig",
    "aux_footer_ref_or_date",
    "aux_rider_body_line",
)

STATIC_FORM_SUBTYPES: tuple[str, ...] = (
    "header_banner",
    "box_caption",
    "cargo_col_header",
    "freight_table_header",
    "upper_legal_notice",
    "footer_legal_prose",
    "bottom_terms_bar",
    "rotated_margin",
    "legal_terms_page",
)

FONT_ROLE_NAMES: tuple[str, ...] = (
    "cap_small",
    "typed_reg",
    "typed_bold",
    "mono_bold",
    "legal_micro",
    "logo_lg",
)


def extract_primary_instance_index(path: str) -> int:
    """Extract the primary array index from a semantic path (e.g. `containerInformation[3].* -> 3`)."""
    m = _FIRST_IDX_RE.search(path)
    return int(m.group(1)) if m else 0


def classify_aux_filler_subtype(
    *,
    page_index: int,
    page_archetype: str,
    zone_t: str,
    leaf_role: str,
    chars: int,
    digits: int,
    upper_ratio: float,
    digit_ratio: float,
) -> str:
    """Assign a clean, PII-free morphological filler subtype to a non-target Clerk typed line."""
    if page_index > 0 and page_archetype in ("rider_table", "rider_inline", "mixed_cont"):
        return "aux_rider_body_line"
    if zone_t in ("upper_left", "upper") or leaf_role in (
        "shipper",
        "consignee",
        "notify",
        "delivery_agent",
        "forwarding_agent",
        "consolidator",
    ):
        if digit_ratio >= 0.28 or (digits >= 4 and chars <= 36):
            return "aux_party_id_or_contact"
        return "aux_party_body"
    if zone_t in ("upper_right", "masthead"):
        return "aux_upper_ref_code"
    if zone_t == "route":
        return "aux_route_value"
    if zone_t == "mid_freight" or leaf_role in (
        "freight_table_band",
        "freight_payable_at",
        "freight_terms",
    ):
        return "aux_freight_label_or_amt"
    if zone_t == "footer" or leaf_role in (
        "witness_legal_footer",
        "signature_stamp",
        "place_and_date_combined",
        "place_of_issue",
        "date_of_issue",
        "shipped_on_board",
        "num_originals",
    ):
        if digit_ratio >= 0.25 or digits >= 4:
            return "aux_footer_ref_or_date"
        return "aux_footer_office_or_sig"
    if digit_ratio >= 0.25 or (digits >= 4 and chars <= 42):
        return "aux_cargo_numeric_spec"
    if chars <= 16:
        return "aux_cargo_short_mark"
    if upper_ratio >= 0.80 and chars <= 68:
        return "aux_cargo_clause_caps"
    return "aux_cargo_narrative"


def infer_clerk_font_role(
    *,
    layer: str,
    sub_kind: str,
    h_n: float,
    em_pt: float | None,
    upper_ratio: float,
    digit_ratio: float,
    zone_t: str,
    leaf_role: str,
) -> str:
    """Infer coarse visual typography role (`FONT_ROLE_NAMES`) for an OCR line."""
    if layer == "BLANK_FORM_STATIC":
        if sub_kind == "header_banner" and (h_n >= 0.0145 or (em_pt is not None and em_pt >= 11.5)):
            return "logo_lg"
        if sub_kind in (
            "footer_legal_prose",
            "upper_legal_notice",
            "legal_terms_page",
            "bottom_terms_bar",
            "rotated_margin",
        ):
            return "legal_micro"
        return "cap_small"
    if h_n >= 0.0145 or (em_pt is not None and em_pt >= 11.0):
        return "logo_lg"
    if h_n <= 0.0076 or (em_pt is not None and em_pt <= 6.8):
        return "cap_small"
    if upper_ratio >= 0.85 and digit_ratio >= 0.22 and zone_t in ("cargo", "cont_body"):
        return "mono_bold"
    if upper_ratio >= 0.82 or leaf_role in ("bl_number", "shipper", "consignee"):
        return "typed_bold"
    return "typed_reg"


def canonicalize_semantic_atom_type(path: str) -> str:
    """Map an observation `graph.by_path` key to a compact canonical clerk atom type."""
    p = path.removeprefix("documentPatch.").strip()
    pl = p.lower()

    if pl == "documenttype":
        return "doc_type"
    if pl == "negotiability":
        return "negotiability"
    if pl == "billofladingnumber":
        return "bl_number"
    if pl == "bookingnumber" or pl.startswith("forwardingandexportreferences"):
        return "booking_no"
    if pl in ("documentnumber", "masterbillofladingnumber", "originalbillofladingnumber"):
        return "alt_doc_ref"
    if pl == "numberoforiginals":
        return "num_originals"
    if pl == "issuedate":
        return "issue_date"
    if pl == "shippedonboarddate":
        return "sob_date"
    if pl.startswith("placeofissue"):
        return "issue_place"

    if pl.startswith("parties."):
        for role_raw, role_pfx in (
            ("shipper", "shipper"),
            ("consignee", "consignee"),
            ("notifyparties", "notify"),
            ("notifyparty", "notify"),
            ("deliveryagent", "delivery_agent"),
            ("forwardingagent", "forwarding_agent"),
            ("consolidator", "consolidator"),
            ("carrier", "carrier"),
        ):
            if f"parties.{role_raw}" in pl:
                if "partyidentifiers" in pl or "tax" in pl or "vat" in pl or "identifier" in pl:
                    return f"{role_pfx}_id"
                if "contactdetails" in pl or "phone" in pl or "email" in pl or "website" in pl:
                    return f"{role_pfx}_contact"
                if "address" in pl or "country" in pl or "city" in pl:
                    return f"{role_pfx}_addr"
                if "sameas" in pl:
                    return f"{role_pfx}_same_as"
                return f"{role_pfx}_name"
        return "party_other"

    if pl.startswith("transport."):
        if "carrier" in pl:
            return "carrier_name"
        if "voyage" in pl:
            return "voyage_no"
        if "imo" in pl:
            return "vessel_imo"
        return "vessel_name"

    if pl.startswith("route."):
        if "placeofreceipt" in pl:
            return "place_receipt"
        if "portofloading" in pl:
            return "port_loading"
        if "portofdischarge" in pl:
            return "port_discharge"
        if "placeofdelivery" in pl or "finaldestination" in pl:
            return "place_delivery"
        if "transshipment" in pl:
            return "transshipment"
        return "route_other"

    if pl.startswith("servicemode"):
        return "service_mode"

    if pl.startswith("freight."):
        if "place" in pl:
            return "freight_place"
        return "freight_terms"

    if pl.startswith("containerinformation") or pl.startswith("containers"):
        if "seal" in pl:
            return "ctr_seal"
        if "size" in pl or "type" in pl:
            return "ctr_size_type"
        if "temperature" in pl:
            return "ctr_temp"
        if "verifiedgrossmass" in pl or "vgm" in pl:
            return "ctr_vgm"
        return "ctr_id"

    if pl.startswith("cargoallocationgroups"):
        if "containernumber" in pl or "equipmentidentifier" in pl:
            return "ctr_id"
        return "ctr_alloc"

    if pl.startswith("cargopackages"):
        return "goods_pkgs"

    if pl.startswith("goodsitemdetails") or pl.startswith("goodsitems") or pl.startswith("cargogroups"):
        if "splitgoodsplacement" in pl or "containerallocations" in pl:
            return "ctr_alloc"
        if "hscode" in pl:
            return "goods_hs"
        if "marks" in pl:
            return "goods_marks"
        if "grossweight" in pl:
            return "goods_gross_wt"
        if "netweight" in pl:
            return "goods_net_wt"
        if "volume" in pl:
            return "goods_vol"
        if "package" in pl:
            return "goods_pkgs"
        if "dangerous" in pl or "hazard" in pl or "unnumber" in pl or "flashpoint" in pl:
            return "goods_dg"
        if "handling" in pl or "additionalinformation" in pl:
            return "goods_handling"
        if "origin" in pl:
            return "goods_origin"
        return "goods_desc"

    return "target_other"


def _box_center(b: tuple[float, float, float, float]) -> tuple[float, float]:
    return 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])


def _find_enclosing_leaf(
    rbox: tuple[float, float, float, float],
    leaf_boxes: list[tuple[int, str, str, tuple[float, float, float, float]]],
) -> tuple[int, str, str, tuple[float, float, float, float]] | None:
    """Return the Guillotine leaf cell containing `rbox` center (or max IoA overlap)."""
    cx, cy = _box_center(rbox)
    for item in leaf_boxes:
        bx = item[3]
        if bx[0] <= cx <= bx[2] and bx[1] <= cy <= bx[3]:
            return item
    best: tuple[int, str, str, tuple[float, float, float, float]] | None = None
    best_ov = 0.0
    r_area = max(1e-8, (rbox[2] - rbox[0]) * (rbox[3] - rbox[1]))
    for item in leaf_boxes:
        bx = item[3]
        ix = max(0.0, min(rbox[2], bx[2]) - max(rbox[0], bx[0]))
        iy = max(0.0, min(rbox[3], bx[3]) - max(rbox[1], bx[1]))
        ov = (ix * iy) / r_area
        if ov > best_ov:
            best_ov = ov
            best = item
    return best


@dataclass(frozen=True, slots=True)
class ClerkPageExtraction:
    """Structured Blank-Form vs Clerk-Atom decomposition for one real document page."""

    pdf_id: str
    page_index: int
    page_archetype: str
    has_pdf_anchors: bool
    has_pdf_rules: bool
    n_regions: int
    n_blank_form_static: int
    n_grounded_target: int
    n_clerk_aux_typed: int
    n_unclassified: int
    n_empty_topo_cells: int
    n_total_topo_cells: int
    n_crossed_boundary_clerk: int
    cargo_max_y_gap: float
    cargo_y_lo_density: float  # share of P0 regions in y=[0.60, 0.70]
    footer_y_bot_density: float  # share of P0 regions in y=[0.90, 1.00]
    max_y2: float
    events: list[dict[str, Any]]


def extract_clerk_atoms_for_document(
    *,
    guillotine_doc: GuillotineDocumentRecord,
    obs_doc: Mapping[str, Any],
    extra_atoms_by_page_region: Mapping[tuple[int, int], list[tuple[str, int]]] | None = None,
) -> tuple[list[ClerkPageExtraction], dict[str, Any]]:
    """Decompose every compiled page of a real B/L into Blank Form vs Clerk Atom events."""
    graph = obs_doc.get("graph") or {}
    by_path: Mapping[str, list[int]] = graph.get("by_path") or {}
    occurrences: list[Mapping[str, Any]] = graph.get("occurrences") or []
    pieces: list[Mapping[str, Any]] = graph.get("pieces") or []

    # Map (original_page_index, region_index) -> list of unique `(canonical_atom_type, instance_idx)`
    atoms_by_page_region: dict[tuple[int, int], list[tuple[str, int]]] = collections.defaultdict(list)
    for path_key, occ_idxs in by_path.items():
        atom_t = canonicalize_semantic_atom_type(path_key)
        inst_i = extract_primary_instance_index(path_key)
        atom_pair = (atom_t, inst_i)
        for oi in occ_idxs:
            if not (0 <= oi < len(occurrences)):
                continue
            for pi in occurrences[oi].get("pieces") or []:
                if not (0 <= pi < len(pieces)):
                    continue
                sp = pieces[pi].get("span")
                if isinstance(sp, list) and len(sp) >= 2:
                    key = (int(sp[0]), int(sp[1]))
                    if atom_pair not in atoms_by_page_region[key]:
                        atoms_by_page_region[key].append(atom_pair)

    if extra_atoms_by_page_region:
        for key, pairs in extra_atoms_by_page_region.items():
            for atom_pair in pairs:
                if atom_pair not in atoms_by_page_region[key]:
                    atoms_by_page_region[key].append(atom_pair)

    obs_pages = obs_doc.get("pages") or []
    # Map compiled page_index -> matching obs_page (by index or closest region count)
    extractions: list[ClerkPageExtraction] = []
    doc_stats: dict[str, Any] = {
        "pid_corners": collections.Counter(),
        "multi_atom_combos": collections.Counter(),
        "freight_bands": collections.Counter(),
        "sob_bands": collections.Counter(),
        "cargo_style_signature": "unknown",
    }

    for g_pg in guillotine_doc.pages:
        if g_pg.page_index >= len(obs_pages):
            continue
        obs_pg = obs_pages[g_pg.page_index]
        orig_pi = int(obs_pg.get("original_page_index", g_pg.page_index))
        frame = obs_pg.get("frame") or {}
        pw = max(1.0, float(frame.get("width") or 1.0))
        ph = max(1.0, float(frame.get("height") or 1.0))
        regions: list[Mapping[str, Any]] = obs_pg.get("regions") or []
        nonblank_regs = [r for r in regions if not r.get("blank")]

        # Resolve Guillotine Blank-Form leaf boxes
        resolved_boxes = resolve_flat_tree_boxes(g_pg.global_frame, g_pg.nodes)
        leaf_boxes: list[tuple[int, str, str, tuple[float, float, float, float]]] = [
            (ni, nd.zone_type, nd.leaf_role, resolved_boxes[ni])
            for ni, nd in enumerate(g_pg.nodes)
            if nd.node_kind == "leaf"
        ]

        # Build font-anchor lookup per region on digital PDFs
        phys = obs_pg.get("physical") or {}
        anchors: list[Mapping[str, Any]] = phys.get("anchors") or []
        reg_anchor: dict[int, Mapping[str, Any]] = {}
        for anc in anchors:
            ri = anc.get("region")
            if ri is not None and int(ri) not in reg_anchor:
                reg_anchor[int(ri)] = anc
        has_anchors = len(reg_anchor) >= max(8, int(0.25 * max(1, len(nonblank_regs))))

        # Identify Clerk font binaries vs Form font binaries strictly from grounded target regions!
        target_font_counts: collections.Counter[str] = collections.Counter()
        all_font_counts: collections.Counter[str] = collections.Counter()
        target_heights: list[float] = []
        target_ems: list[float] = []
        for r in nonblank_regs:
            ri = int(r["index"])
            bx = r["box"]
            h_n = (float(bx[3]) - float(bx[1])) / ph
            a = reg_anchor.get(ri)
            fsha = str(a.get("font_sha256") or "") if a else ""
            if fsha:
                all_font_counts[fsha] += 1
            if atoms_by_page_region.get((orig_pi, ri)) or atoms_by_page_region.get((g_pg.page_index, ri)):
                target_heights.append(h_n)
                if fsha:
                    target_font_counts[fsha] += 1
                if a and a.get("em"):
                    target_ems.append(float(a["em"]))

        # Fonts heavily used by grounded target atoms (and >=20% of their occurrences are target atoms,
        # OR >=3 target hits with em >= 7.0pt) represent the Clerk's typed font cluster!
        clerk_fonts: set[str] = set()
        for fsha, t_cnt in target_font_counts.items():
            tot_cnt = max(1, all_font_counts[fsha])
            if t_cnt >= 2 and (t_cnt / tot_cnt >= 0.14 or t_cnt >= 5):
                clerk_fonts.add(fsha)

        h_target_med = float(np.median(target_heights)) if target_heights else 0.0095
        em_target_med = float(np.median(target_ems)) if target_ems else 8.2

        # Topology ambiguity & empty-cell tracking
        topo = obs_pg.get("topology") or {}
        crossed_regs: set[int] = {
            int(a["region"])
            for a in (topo.get("ambiguous") or [])
            if a.get("region") is not None
            and a.get("reason") in ("crossed_boundary", "multiple_cells")
        }
        topo_cells = topo.get("cells") or []
        n_empty_cells = sum(1 for c in topo_cells if c.get("state") == "blank_candidate" or not (c.get("regions") or []))

        # Track party name boxes on Page 0 to measure relative corner placement of party IDs
        party_name_box: dict[str, tuple[float, float, float, float]] = {}
        for r in nonblank_regs:
            ri = int(r["index"])
            atom_pairs_p = atoms_by_page_region.get((orig_pi, ri)) or atoms_by_page_region.get((g_pg.page_index, ri)) or []
            atms = [ap[0] for ap in atom_pairs_p]
            bx = r["box"]
            nb = (float(bx[0]) / pw, float(bx[1]) / ph, float(bx[2]) / pw, float(bx[3]) / ph)
            for pr in ("shipper", "consignee"):
                if f"{pr}_name" in atms and pr not in party_name_box:
                    party_name_box[pr] = nb

        events: list[dict[str, Any]] = []
        n_static = n_target = n_aux = n_unclass = n_crossed_clerk = 0
        cargo_y_intervals: list[tuple[float, float]] = []
        y_60_70 = 0
        y_90_100 = 0
        max_y2 = 0.0

        # Track cargo clerk atom X-spread on Page 0 to classify empirical clerk cargo style
        ctr_xs: list[float] = []
        ctr_ys: list[float] = []
        same_line_ctr_multi = 0

        for r in nonblank_regs:
            ri = int(r["index"])
            bx = r["box"]
            x1, y1, x2, y2 = float(bx[0]) / pw, float(bx[1]) / ph, float(bx[2]) / pw, float(bx[3]) / ph
            w_n = max(0.0, x2 - x1)
            h_n = max(0.0, y2 - y1)
            y_mid = 0.5 * (y1 + y2)
            max_y2 = max(max_y2, y2)
            if 0.60 <= y1 < 0.70:
                y_60_70 += 1
            if 0.90 <= y1 <= 1.00:
                y_90_100 += 1
            if 0.42 <= y1 <= 0.78:
                cargo_y_intervals.append((y1, y2))

            enc = _find_enclosing_leaf((x1, y1, x2, y2), leaf_boxes)
            leaf_idx, zone_t, leaf_role, lbox = enc if enc is not None else (-1, "unknown", "none", (0.0, 0.0, 1.0, 1.0))
            lw = max(1e-4, lbox[2] - lbox[0])
            lh = max(1e-4, lbox[3] - lbox[1])
            rel_x1 = (x1 - lbox[0]) / lw
            rel_y1 = (y1 - lbox[1]) / lh

            atom_pairs = atoms_by_page_region.get((orig_pi, ri)) or atoms_by_page_region.get((g_pg.page_index, ri)) or []
            atms = list(dict.fromkeys(ap[0] for ap in atom_pairs))
            a = reg_anchor.get(ri)
            fsha = str(a.get("font_sha256") or "") if a else ""
            em_pt = float(a["em"]) if (a and a.get("em")) else None
            chars = int(r.get("chars") or 0)
            digits = int(r.get("digits") or 0)
            upper = int(r.get("upper") or 0)
            letters = int(r.get("letters") or 0)
            is_crossed = ri in crossed_regs
            upper_ratio = upper / max(letters, 1)
            digit_ratio = digits / max(chars, 1)

            # Infer horizontal alignment relative to enclosing leaf
            rel_x2 = (x2 - lbox[0]) / lw
            if rel_x1 >= 0.35 and rel_x2 >= 0.84:
                align_mode = "right"
            elif rel_x1 >= 0.18 and abs((rel_x1 + rel_x2) * 0.5 - 0.5) <= 0.12 and w_n < 0.72 * lw:
                align_mode = "center"
            else:
                align_mode = "left"

            # Layer classification (strict, transparent hierarchy — zero silent fallbacks!)
            if atms:
                layer = "GROUNDED_TARGET_ATOM"
                sub_kind = "+".join(atms[:4])
                n_target += 1
                if is_crossed:
                    n_crossed_clerk += 1
                if len(atms) >= 2:
                    doc_stats["multi_atom_combos"]["+".join(sorted(set(atms))[:4])] += 1
                if g_pg.page_index == 0:
                    for pr in ("shipper", "consignee"):
                        if f"{pr}_id" in atms and pr in party_name_box:
                            nb = party_name_box[pr]
                            dx, dy = x1 - nb[0], y1 - nb[1]
                            if y1 > 0.42:
                                doc_stats["pid_corners"]["in_cargo_or_lower"] += 1
                            elif abs(dy) <= 0.025 and dx >= 0.12:
                                doc_stats["pid_corners"]["top_right_same_row"] += 1
                            elif dy < -0.008 and dx >= 0.08:
                                doc_stats["pid_corners"]["top_right_caption_corner"] += 1
                            elif dy > 0.015 and dx >= 0.14:
                                doc_stats["pid_corners"]["bottom_right_corner"] += 1
                            else:
                                doc_stats["pid_corners"]["inline_below_addr"] += 1
                    if "freight_terms" in atms:
                        band = "upper" if y_mid < 0.42 else ("cargo" if y_mid < 0.76 else "footer")
                        doc_stats["freight_bands"][band] += 1
                    if "sob_date" in atms:
                        band = "upper" if y_mid < 0.42 else ("cargo" if y_mid < 0.76 else "footer")
                        doc_stats["sob_bands"][band] += 1
                    if any(k.startswith("ctr_") for k in atms):
                        ctr_xs.append(x1)
                        ctr_ys.append(y1)
                        if len([k for k in atms if k.startswith("ctr_")]) >= 2:
                            same_line_ctr_multi += 1
            else:
                # Ungrounded region: cleanly distinguish Blank-Form Static vs Clerk-Typed Auxiliary
                is_rot_vert = h_n > 1.8 * max(w_n, 1e-6) and h_n >= 0.025
                is_legal_page = g_pg.page_archetype == "legal_terms"
                is_bottom_bar = y1 >= 0.925 and h_n <= 0.012
                is_top_banner = g_pg.page_index == 0 and y1 <= 0.145 and (h_n >= 0.0145 or leaf_role == "header_banner")
                is_footer_legal = (
                    g_pg.page_index == 0
                    and (zone_t == "footer" or leaf_role in ("witness_legal_footer", "bottom_terms_bar"))
                    and (chars >= 36 or (em_pt is not None and em_pt <= 6.6) or h_n <= 0.0088)
                )
                is_upper_legal = (
                    g_pg.page_index == 0
                    and leaf_role in ("carrier_notice_aux", "export_refs_aux")
                    and (chars >= 38 or h_n <= 0.0088)
                )
                is_cell_caption = (
                    g_pg.page_index == 0
                    and zone_t in ("upper", "upper_left", "upper_right", "route", "mid_freight", "footer", "masthead")
                    and rel_y1 <= 0.30
                    and digits <= 2
                    and chars <= 65
                    and (
                        (em_pt is not None and em_pt <= min(7.4, em_target_med - 0.3))
                        or (h_n <= max(0.0098, h_target_med * 0.98) and digits == 0 and chars <= 48)
                    )
                )
                is_cargo_col_hdr = (
                    zone_t in ("cargo", "cont_body")
                    and rel_y1 <= 0.09
                    and digits == 0
                    and chars <= 48
                    and (em_pt is None or em_pt <= 7.8)
                )
                is_freight_tbl_hdr = (
                    (leaf_role == "freight_table_band" or zone_t == "mid_freight")
                    and digits == 0
                    and chars <= 48
                    and rel_y1 <= 0.45
                )

                is_clerk_font_match = bool(
                    has_anchors
                    and fsha
                    and fsha in clerk_fonts
                    and not is_legal_page
                    and not is_cell_caption
                    and not is_cargo_col_hdr
                )
                is_clerk_body_match = bool(
                    not is_legal_page
                    and not is_rot_vert
                    and not is_bottom_bar
                    and not is_top_banner
                    and not is_footer_legal
                    and not is_upper_legal
                    and not is_cell_caption
                    and not is_cargo_col_hdr
                    and not is_freight_tbl_hdr
                    and chars >= 1
                    and (
                        zone_t in ("cargo", "cont_body", "upper", "upper_left", "upper_right", "route", "mid_freight", "footer", "masthead")
                        or g_pg.page_archetype in ("rider_table", "rider_inline", "mixed_cont")
                    )
                )

                if is_legal_page or is_rot_vert or is_bottom_bar or is_top_banner or is_footer_legal or is_upper_legal or is_cell_caption or is_cargo_col_hdr or is_freight_tbl_hdr:
                    layer = "BLANK_FORM_STATIC"
                    if is_legal_page:
                        sub_kind = "legal_terms_page"
                    elif is_rot_vert:
                        sub_kind = "rotated_margin"
                    elif is_top_banner:
                        sub_kind = "header_banner"
                    elif is_footer_legal:
                        sub_kind = "footer_legal_prose"
                    elif is_upper_legal:
                        sub_kind = "upper_legal_notice"
                    elif is_cargo_col_hdr:
                        sub_kind = "cargo_col_header"
                    elif is_freight_tbl_hdr:
                        sub_kind = "freight_table_header"
                    elif is_bottom_bar:
                        sub_kind = "bottom_terms_bar"
                    else:
                        sub_kind = "box_caption"
                    n_static += 1
                elif is_clerk_font_match or is_clerk_body_match:
                    layer = "CLERK_AUXILIARY_TYPED"
                    sub_kind = classify_aux_filler_subtype(
                        page_index=g_pg.page_index,
                        page_archetype=g_pg.page_archetype,
                        zone_t=zone_t,
                        leaf_role=leaf_role,
                        chars=chars,
                        digits=digits,
                        upper_ratio=upper_ratio,
                        digit_ratio=digit_ratio,
                    )
                    n_aux += 1
                    if is_crossed:
                        n_crossed_clerk += 1
                else:
                    layer = "UNCLASSIFIED_RESIDUAL"
                    sub_kind = f"{zone_t}_{leaf_role}"
                    n_unclass += 1

            font_role = infer_clerk_font_role(
                layer=layer,
                sub_kind=sub_kind,
                h_n=h_n,
                em_pt=em_pt,
                upper_ratio=upper_ratio,
                digit_ratio=digit_ratio,
                zone_t=zone_t,
                leaf_role=leaf_role,
            )
            is_rot_ev = bool(h_n > 1.8 * max(w_n, 1e-6) and h_n >= 0.025)
            events.append(
                {
                    "region_index": ri,
                    "layer": layer,
                    "sub_kind": sub_kind,
                    "atoms": atms,
                    "atom_instances": [[a_t, int(a_i)] for a_t, a_i in atom_pairs[:4]],
                    "box": [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)],
                    "leaf_index": leaf_idx,
                    "zone_type": zone_t,
                    "leaf_role": leaf_role,
                    "rel_pos": [round(rel_x1, 3), round(rel_y1, 3)],
                    "chars": chars,
                    "digits": digits,
                    "upper": upper,
                    "letters": letters,
                    "em_pt": round(em_pt, 2) if em_pt is not None else None,
                    "font_role": font_role,
                    "align": align_mode,
                    "is_rotated": is_rot_ev,
                    "crossed_boundary": is_crossed,
                }
            )

        cargo_y_intervals.sort()
        max_gap = 0.0
        for ii in range(len(cargo_y_intervals) - 1):
            g = cargo_y_intervals[ii + 1][0] - cargo_y_intervals[ii][1]
            if g > max_gap:
                max_gap = g

        if g_pg.page_index == 0:
            if not ctr_xs:
                doc_stats["cargo_style_signature"] = "rider_or_no_p0_ctr"
            elif same_line_ctr_multi >= 1 and (max(ctr_xs) - min(ctr_xs) < 0.25):
                doc_stats["cargo_style_signature"] = "inline_slash_or_edi"
            elif max(ctr_xs) - min(ctr_xs) >= 0.30 and (max(ctr_ys) >= 0.56):
                doc_stats["cargo_style_signature"] = "wide_lower_alloc_table"
            elif max(ctr_xs) <= 0.30:
                doc_stats["cargo_style_signature"] = "left_col_stacked"
            else:
                doc_stats["cargo_style_signature"] = "mixed_open_canvas"

        n_nb = max(1, len(nonblank_regs))
        extractions.append(
            ClerkPageExtraction(
                pdf_id=guillotine_doc.pdf_id,
                page_index=g_pg.page_index,
                page_archetype=g_pg.page_archetype,
                has_pdf_anchors=has_anchors,
                has_pdf_rules=g_pg.has_pdf_rules,
                n_regions=len(nonblank_regs),
                n_blank_form_static=n_static,
                n_grounded_target=n_target,
                n_clerk_aux_typed=n_aux,
                n_unclassified=n_unclass,
                n_empty_topo_cells=n_empty_cells,
                n_total_topo_cells=len(topo_cells),
                n_crossed_boundary_clerk=n_crossed_clerk,
                cargo_max_y_gap=round(max_gap, 4),
                cargo_y_lo_density=round(y_60_70 / n_nb, 4),
                footer_y_bot_density=round(y_90_100 / n_nb, 4),
                max_y2=round(max_y2, 4),
                events=events,
            )
        )

    return extractions, doc_stats


def run_clerk_supervision_audit(
    *,
    guillotine_docs_path: Path,
    observations_dir: Path,
    out_dir: Path,
    write_sequences: bool = True,
    out_jsonl_name: str = "clerk_atom_sequences_train.jsonl",
    audit_json_name: str = "clerk_supervision_audit.json",
) -> dict[str, Any]:
    """Run full Blank-Form <-> Clerk-Atom extraction & coverage audit on all leak-free real B/Ls."""
    out_dir.mkdir(parents=True, exist_ok=True)
    obs_by_pdf: dict[str, Path] = {
        "pdf_" + p.name[: -len(".json.gz")]: p
        for p in observations_dir.rglob("*.json.gz")
    }
    docs = [
        GuillotineDocumentRecord.from_dict(json.loads(line))
        for line in guillotine_docs_path.open("r", encoding="utf-8")
        if line.strip()
    ]

    p0_totals = collections.Counter()
    all_totals = collections.Counter()
    p0_subkinds = collections.Counter()
    unclass_reasons = collections.Counter()
    pid_corners = collections.Counter()
    multi_atom_combos = collections.Counter()
    freight_bands = collections.Counter()
    sob_bands = collections.Counter()
    cargo_sigs = collections.Counter()
    page_counts = collections.Counter()
    arch_counts = collections.Counter()

    p0_regs_list: list[int] = []
    p0_gaps: list[float] = []
    p0_y60: list[float] = []
    p0_y90: list[float] = []
    p0_maxy2: list[float] = []
    p0_empty_fracs: list[float] = []
    p0_crossed_docs = 0
    digital_anchor_p0 = 0
    processed_docs = 0

    seq_fh = (
        (out_dir / out_jsonl_name).open("w", encoding="utf-8")
        if write_sequences
        else None
    )
    try:
        for gd in docs:
            obs_p = obs_by_pdf.get(gd.pdf_id)
            if obs_p is None:
                continue
            with gzip.open(obs_p, "rt", encoding="utf-8") as gz_fh:
                obs_doc = json.loads(gz_fh.read())
            pg_exts, dstats = extract_clerk_atoms_for_document(guillotine_doc=gd, obs_doc=obs_doc)
            if not pg_exts:
                continue
            processed_docs += 1
            page_counts[len(pg_exts)] += 1
            pid_corners.update(dstats["pid_corners"])
            multi_atom_combos.update(dstats["multi_atom_combos"])
            freight_bands.update(dstats["freight_bands"])
            sob_bands.update(dstats["sob_bands"])
            cargo_sigs[dstats["cargo_style_signature"]] += 1

            for pe in pg_exts:
                arch_counts[pe.page_archetype] += 1
                all_totals["regions"] += pe.n_regions
                all_totals["blank_form_static"] += pe.n_blank_form_static
                all_totals["grounded_target"] += pe.n_grounded_target
                all_totals["clerk_aux_typed"] += pe.n_clerk_aux_typed
                all_totals["unclassified"] += pe.n_unclassified

                if pe.page_index == 0:
                    p0_totals["regions"] += pe.n_regions
                    p0_totals["blank_form_static"] += pe.n_blank_form_static
                    p0_totals["grounded_target"] += pe.n_grounded_target
                    p0_totals["clerk_aux_typed"] += pe.n_clerk_aux_typed
                    p0_totals["unclassified"] += pe.n_unclassified
                    p0_regs_list.append(pe.n_regions)
                    p0_gaps.append(pe.cargo_max_y_gap)
                    p0_y60.append(pe.cargo_y_lo_density)
                    p0_y90.append(pe.footer_y_bot_density)
                    p0_maxy2.append(pe.max_y2)
                    if pe.has_pdf_anchors:
                        digital_anchor_p0 += 1
                    if pe.n_crossed_boundary_clerk > 0:
                        p0_crossed_docs += 1
                    if pe.n_total_topo_cells >= 4:
                        p0_empty_fracs.append(pe.n_empty_topo_cells / pe.n_total_topo_cells)
                    for ev in pe.events:
                        if ev["layer"] == "UNCLASSIFIED_RESIDUAL":
                            unclass_reasons[ev["sub_kind"]] += 1
                        else:
                            p0_subkinds[f"{ev['layer']}:{ev['sub_kind']}"] += 1

            if seq_fh is not None:
                seq_fh.write(
                    json.dumps(
                        {
                            "pdf_id": gd.pdf_id,
                            "source_document_id": gd.source_document_id,
                            "split": gd.split,
                            "style": gd.style.to_dict(),
                            "cargo_style_signature": dstats["cargo_style_signature"],
                            "pages": [
                                {
                                    "page_index": pe.page_index,
                                    "page_archetype": pe.page_archetype,
                                    "has_pdf_anchors": pe.has_pdf_anchors,
                                    "has_pdf_rules": pe.has_pdf_rules,
                                    "n_regions": pe.n_regions,
                                    "counts": {
                                        "blank_form_static": pe.n_blank_form_static,
                                        "grounded_target": pe.n_grounded_target,
                                        "clerk_aux_typed": pe.n_clerk_aux_typed,
                                        "unclassified": pe.n_unclassified,
                                    },
                                    "events": pe.events,
                                }
                                for pe in pg_exts
                            ],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    finally:
        if seq_fh is not None:
            seq_fh.close()

    p0_r = max(1, p0_totals["regions"])
    all_r = max(1, all_totals["regions"])
    report = {
        "n_docs_audited": processed_docs,
        "n_p0_with_digital_font_anchors": digital_anchor_p0,
        "page_count_distribution": {str(k): v for k, v in sorted(page_counts.items())},
        "page_archetype_distribution": dict(arch_counts.most_common()),
        "p0_coverage": {
            "total_regions": p0_totals["regions"],
            "mean_regions_per_p0": round(float(np.mean(p0_regs_list)), 2) if p0_regs_list else 0.0,
            "blank_form_static_pct": round(100.0 * p0_totals["blank_form_static"] / p0_r, 2),
            "grounded_target_pct": round(100.0 * p0_totals["grounded_target"] / p0_r, 2),
            "clerk_aux_typed_pct": round(100.0 * p0_totals["clerk_aux_typed"] / p0_r, 2),
            "total_explained_pct": round(
                100.0 * (p0_r - p0_totals["unclassified"]) / p0_r, 2
            ),
            "unclassified_residual_pct": round(100.0 * p0_totals["unclassified"] / p0_r, 2),
        },
        "all_pages_coverage": {
            "total_regions": all_totals["regions"],
            "blank_form_static_pct": round(100.0 * all_totals["blank_form_static"] / all_r, 2),
            "grounded_target_pct": round(100.0 * all_totals["grounded_target"] / all_r, 2),
            "clerk_aux_typed_pct": round(100.0 * all_totals["clerk_aux_typed"] / all_r, 2),
            "total_explained_pct": round(
                100.0 * (all_r - all_totals["unclassified"]) / all_r, 2
            ),
            "unclassified_residual_pct": round(100.0 * all_totals["unclassified"] / all_r, 2),
        },
        "empirical_clerk_behaviors": {
            "p0_docs_with_border_crossing_clerk_pct": round(
                100.0 * p0_crossed_docs / max(1, processed_docs), 2
            ),
            "empty_box_rate_on_ruled_p0_mean_pct": round(
                100.0 * float(np.mean(p0_empty_fracs)), 2
            )
            if p0_empty_fracs
            else 0.0,
            "cargo_max_y_gap_quantiles": {
                "p25": round(float(np.percentile(p0_gaps, 25)), 4),
                "p50": round(float(np.percentile(p0_gaps, 50)), 4),
                "p75": round(float(np.percentile(p0_gaps, 75)), 4),
                "p90": round(float(np.percentile(p0_gaps, 90)), 4),
            }
            if p0_gaps
            else {},
            "p0_y60_70_density_mean": round(float(np.mean(p0_y60)), 4) if p0_y60 else 0.0,
            "p0_y90_100_density_mean": round(float(np.mean(p0_y90)), 4) if p0_y90 else 0.0,
            "p0_max_y2_median": round(float(np.median(p0_maxy2)), 4) if p0_maxy2 else 0.0,
            "party_id_relative_placement": dict(pid_corners.most_common()),
            "freight_terms_vertical_band": dict(freight_bands.most_common()),
            "sob_date_vertical_band": dict(sob_bands.most_common()),
            "cargo_style_signatures": dict(cargo_sigs.most_common()),
            "top_multi_atom_same_line_combos": dict(multi_atom_combos.most_common(15)),
        },
        "top_unclassified_residuals": dict(unclass_reasons.most_common(12)),
    }
    (out_dir / audit_json_name).write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report
