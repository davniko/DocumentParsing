"""Stage 6A: Demand-Conditioned Presentation & Pagination Planner (Zero `corridor`).

Maps a freshly sampled R35 shipment `target` + corridor-free `StyleContext` into a
complete, serializable `DocumentPresentationPlan` (pages `0..K-1`, multi-label page
functions including mixed cargo+legal pages, and active element/track graphs with
explicit `fact_group_refs` back to every present shipment fact group).

Guarantees by construction:
  1. Zero `corridor` dependence.
  2. 100% referential integrity: every present shipment fact group is assigned to at
     least one concrete visual block/column (zero silently dropped fields).
  3. In-distribution `(track_x_group, row_band_group, border_style)` topology drawn
     directly from real anonymized training prototypes (1,464 docs / 418 families),
     matching `FlowV6DiT`'s exact `0..15` x-track and `0..15` y-band coordinate grammar.
  4. Legal filler count/placement is strictly independent of `deliveryAgent` presence
     (eliminates structural DA-clause AUC shortcuts).
"""

from __future__ import annotations

import collections
import json
import math
import random
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from document_ocr.synthesis.flow_v6.schema import (
    MAX_ELEMENTS_PER_PAGE,
    MAX_ROW_BANDS,
    MAX_TRACK_GROUPS,
    FlowV6DocumentRecord,
    FlowV6Element,
    FlowV6PageRecord,
    PageGlobalFrame,
    StyleContext,
    encode_text_demand,
)

# Real-corpus empirical Page-0 fallback `(track_x_group, row_band_group)` positions measured
# directly on `flow_v6_train_pages.jsonl` (used ONLY when a sampled prototype omits an optional
# role that the new shipment requires, keeping every node strictly in-distribution for FlowV6DiT).
_EMPIRICAL_P0_SLOTS: dict[str, tuple[tuple[int, int], ...]] = {
    "header_banner": ((0, 0), (11, 0)),
    "id_refs_cell": ((10, 1), (12, 0)),
    "party_shipper": ((0, 1),),
    "party_consignee": ((0, 3),),
    "party_notify": ((0, 5),),
    "party_forwarding_agent": ((9, 2),),
    "party_delivery_agent": ((8, 4),),
    "party_other": ((9, 3),),
    "transport_cell": ((0, 6),),
    "route_cell": ((4, 6), (9, 6)),
    "cargo_table": ((0, 7),),
    "cargo_inline_block": ((0, 7),),
    "equipment_alloc_strip": ((0, 10),),
    "freight_block": ((0, 12),),
    "footer_exec_block": ((0, 14), (9, 14)),
    "legal_filler_block": ((0, 11), (8, 11), (0, 13), (8, 13), (0, 15)),
}


def _container_band(n_ctrs: int) -> str:
    if n_ctrs <= 0:
        return "0_ctr"
    if n_ctrs == 1:
        return "1_ctr"
    if n_ctrs <= 4:
        return "2_4_ctr"
    return "5plus_ctr"


def _estimate_string_advance(text: str) -> tuple[int, int, float, float]:
    """Compute `(chars, digits, total_advance_em, max_word_em)` directly from text."""
    s = str(text or "").strip()
    if not s:
        return 0, 0, 0.0, 0.0
    chars = len(s)
    digits = sum(1 for ch in s if ch.isdigit())
    upper = sum(1 for ch in s if ch.isupper())
    other = chars - upper
    adv = upper * 0.64 + other * 0.52
    max_w = 0.0
    for tok in s.split():
        u = sum(1 for ch in tok if ch.isupper())
        t_adv = u * 0.64 + (len(tok) - u) * 0.52
        if t_adv > max_w:
            max_w = t_adv
    return chars, digits, adv, max_w


def _merge_text_metrics(texts: list[str]) -> tuple[int, int, float, float]:
    tot_c = tot_d = 0
    tot_adv = max_w = 0.0
    for txt in texts:
        c, d, adv, mw = _estimate_string_advance(txt)
        tot_c += c
        tot_d += d
        tot_adv += adv
        if mw > max_w:
            max_w = mw
    return tot_c, tot_d, tot_adv, max_w


@dataclass(frozen=True, slots=True)
class PlannedElementSpec:
    """One concrete Stage 6A planned block/column before Stage 6B flows geometry."""

    node_type: str
    parent_idx: int
    track_x_group: int
    row_band_group: int
    column_role: str
    border_style: str
    fact_group_refs: tuple[str, ...]
    demand: tuple[float, float, float, float, float, float]
    total_chars: int
    total_advance_em: float


@dataclass(frozen=True, slots=True)
class PlannedPageSpec:
    """One planned page ready to collate into `FlowV6DiT`."""

    page_index: int
    total_pages: int
    page_functions: tuple[str, ...]
    elements: tuple[PlannedElementSpec, ...]

    def to_placeholder_page_record(self) -> FlowV6PageRecord:
        """Build a valid placeholder `FlowV6PageRecord` for `collate_flow_v6_pages` inference."""
        frame = PageGlobalFrame(
            aspect_norm=0.26,
            frame_x1=0.04,
            frame_y1=0.04,
            frame_x2=0.96,
            frame_y2=0.96,
            gutter_x=0.50,
            seam_y=0.42 if self.page_index == 0 else 0.14,
            footer_y=0.80,
            col_gap_norm=0.20,
            rule_density_norm=0.45,
            base_font_norm=0.28,
            vertical_fill_ratio=0.75,
        )
        elems = tuple(
            FlowV6Element(
                node_type=el.node_type,
                parent_idx=el.parent_idx,
                track_x_group=el.track_x_group,
                row_band_group=el.row_band_group,
                column_role=el.column_role,
                border_style=el.border_style,
                demand=el.demand,
                cx=0.50,
                cy=0.50,
                w=0.25,
                h=0.10,
                font_pt_norm=0.28,
                line_height_norm=0.30,
                pad_norm=0.10,
                align_left=0.90,
                align_center=0.05,
                align_right=0.05,
                n_regions=max(1, el.total_chars // 35),
                total_chars=el.total_chars,
                total_advance_em=el.total_advance_em,
                source_kind="planned_6a",
            )
            for el in self.elements
        )
        return FlowV6PageRecord(
            page_index=self.page_index,
            total_pages=self.total_pages,
            raster_sha256="0" * 64,
            width_px=1654,
            height_px=2339,
            effective_dpi=200.0,
            page_functions=self.page_functions,
            global_frame=frame,
            elements=elems,
            n_regions_total=sum(e.n_regions for e in elems),
            n_tracks=len({e.track_x_group for e in elems}),
            n_rules=0,
            has_pdf_anchors=False,
            has_tatr_table=any(e.node_type == "cargo_table" for e in elems),
        )


@dataclass(frozen=True, slots=True)
class DocumentPresentationPlan:
    """Complete multi-page Stage 6A plan for one shipment."""

    style: StyleContext
    pages: tuple[PlannedPageSpec, ...]
    container_presentation: str
    prototype_pdf_id: str

    def covered_fact_refs(self) -> set[str]:
        return {ref for pg in self.pages for el in pg.elements for ref in el.fact_group_refs}


def extract_shipment_fact_demands(
    target: Mapping[str, Any],
) -> dict[str, tuple[int, int, float, float]]:
    """Measure exact text demand for every present semantic fact group in an R35 target."""
    demands: dict[str, tuple[int, int, float, float]] = {}

    def _party_lines(p: Mapping[str, Any]) -> list[str]:
        lines: list[str] = []
        if p.get("name"):
            lines.append(str(p["name"]))
        if p.get("addressLine"):
            lines.append(str(p["addressLine"]))
        for pid in p.get("partyIdentifiers") or []:
            if isinstance(pid, Mapping) and pid.get("value"):
                ptype = pid.get("identifierType") or pid.get("type") or "ID"
                lines.append(f"{ptype}: {pid['value']}")
        cd = p.get("contactDetails") or {}
        if isinstance(cd, Mapping):
            if cd.get("contactName"):
                lines.append(str(cd["contactName"]))
            for key in ("phoneNumbers", "emailAddresses", "websiteUrls"):
                for item in cd.get(key) or []:
                    lines.append(str(item))
        return lines

    # Header / IDs
    id_lines = [
        str(target[k])
        for k in (
            "billOfLadingNumber",
            "documentNumber",
            "bookingNumber",
            "masterBillOfLadingNumber",
            "originalBillOfLadingNumber",
        )
        if target.get(k)
    ]
    if id_lines:
        demands["id_refs"] = _merge_text_metrics(id_lines)

    # Carrier / masthead
    tr = target.get("transport") or {}
    hdr_lines = [str(tr[k]) for k in ("carrierName", "carrierCode") if tr.get(k)]
    if target.get("documentType"):
        hdr_lines.append(str(target["documentType"]).replace("_", " "))
    demands["header_banner"] = _merge_text_metrics(hdr_lines or ["BILL OF LADING"])

    # Parties
    pts = target.get("parties") or {}
    for role, ref_key in (
        ("shipper", "party_shipper"),
        ("consignee", "party_consignee"),
        ("deliveryAgent", "party_delivery_agent"),
        ("forwardingAgent", "party_forwarding_agent"),
        ("consolidator", "party_consolidator"),
    ):
        p_obj = pts.get(role)
        if isinstance(p_obj, Mapping) and p_obj:
            lines = _party_lines(p_obj)
            if lines:
                demands[ref_key] = _merge_text_metrics(lines)
    notifies = [p for p in (pts.get("notifyParties") or []) if isinstance(p, Mapping)]
    if notifies:
        n_lines = [ln for p in notifies for ln in _party_lines(p)] or ["SAME AS CONSIGNEE"]
        demands["party_notify"] = _merge_text_metrics(n_lines)

    # Transport & Route (split cleanly into origin-leg and destination-leg when both exist)
    tr_lines = [str(tr[k]) for k in ("vesselName", "voyageNumber", "vesselImoNumber") if tr.get(k)]
    if tr_lines:
        demands["transport"] = _merge_text_metrics(tr_lines)

    rt = target.get("route") or {}
    rt_orig_lines: list[str] = []
    for k in ("placeOfReceipt", "portOfLoading", "transshipmentPort"):
        loc = rt.get(k)
        if isinstance(loc, Mapping) and loc.get("name"):
            rt_orig_lines.append(f"{k}: {loc['name']} {loc.get('country') or ''}".strip())
    rt_dest_lines: list[str] = []
    for k in ("portOfDischarge", "placeOfDelivery", "finalDestination"):
        loc = rt.get(k)
        if isinstance(loc, Mapping) and loc.get("name"):
            rt_dest_lines.append(f"{k}: {loc['name']} {loc.get('country') or ''}".strip())
    if rt_orig_lines and rt_dest_lines:
        demands["route_origin"] = _merge_text_metrics(rt_orig_lines)
        demands["route_dest"] = _merge_text_metrics(rt_dest_lines)
    elif rt_orig_lines or rt_dest_lines:
        demands["route"] = _merge_text_metrics(rt_orig_lines + rt_dest_lines)

    # Cargo columns
    goods = [g for g in (target.get("goodsItemDetails") or []) if isinstance(g, Mapping)]
    marks_lines: list[str] = []
    pkg_lines: list[str] = []
    desc_lines: list[str] = []
    wt_lines: list[str] = []
    meas_lines: list[str] = []
    for g in goods:
        for mk in g.get("marksAndNumbers") or []:
            marks_lines.append(str(mk))
        for pk in g.get("numberAndTypeOfPackages") or []:
            if isinstance(pk, Mapping):
                pkg_type = (
                    pk.get("typeOfPackages")
                    or pk.get("packageFamily")
                    or pk.get("typeCategory")
                    or ""
                )
                pkg_qty = pk.get("packageQuantity")
                pkg_str = f"{pkg_qty} {pkg_type}".strip() if pkg_qty is not None else str(pkg_type)
                if pkg_str:
                    pkg_lines.append(pkg_str)
        if g.get("description"):
            desc_lines.append(str(g["description"]))
        for hs in g.get("harmonizedSystemCodes") or g.get("hsCodes") or []:
            desc_lines.append(f"HS {hs}")
        orig = g.get("origin")
        if isinstance(orig, Mapping) and (orig.get("name") or orig.get("identifier")):
            desc_lines.append(f"ORIGIN: {orig.get('name') or orig.get('identifier')}")
        dg = g.get("dangerousGoods")
        if isinstance(dg, Mapping) and dg:
            dg_txt = " ".join(
                str(dg[k])
                for k in ("unNumber", "hazardClass", "hazardCategory", "packingGroup")
                if dg.get(k)
            )
            if dg_txt:
                desc_lines.append(f"IMDG {dg_txt}")
        for hi in g.get("handlingInstructions") or []:
            desc_lines.append(str(hi))
        gw = g.get("grossWeight")
        if isinstance(gw, Mapping) and gw.get("value") is not None:
            wt_lines.append(f"{gw['value']} {gw.get('unit', 'KGS')}")
        nw = g.get("netWeight")
        if isinstance(nw, Mapping) and nw.get("value") is not None:
            wt_lines.append(f"NET {nw['value']} {nw.get('unit', 'KGS')}")
        vol = g.get("volume")
        if isinstance(vol, Mapping) and vol.get("value") is not None:
            meas_lines.append(f"{vol['value']} {vol.get('unit', 'CBM')}")

    if marks_lines:
        demands["cargo_marks"] = _merge_text_metrics(marks_lines)
    if pkg_lines:
        demands["cargo_packages"] = _merge_text_metrics(pkg_lines)
    if desc_lines:
        demands["cargo_description"] = _merge_text_metrics(desc_lines)
    if wt_lines:
        demands["cargo_weight"] = _merge_text_metrics(wt_lines)
    if meas_lines:
        demands["cargo_measurement"] = _merge_text_metrics(meas_lines)

    # Containers & seals
    ctrs = [c for c in (target.get("containerInformation") or []) if isinstance(c, Mapping)]
    if ctrs:
        cid_lines: list[str] = []
        seal_lines: list[str] = []
        for c in ctrs:
            cid_lines.append(f"{c.get('equipmentIdentifier', '')} {c.get('sizeCategory', '')}")
            for sl in c.get("seals") or []:
                if isinstance(sl, Mapping) and sl.get("sealNumber"):
                    seal_lines.append(str(sl["sealNumber"]))
        demands["containers"] = _merge_text_metrics(cid_lines)
        if seal_lines:
            demands["seals"] = _merge_text_metrics(seal_lines)

    # Freight & execution footer
    frt = target.get("freight")
    if isinstance(frt, Mapping) and frt:
        f_lines = [str(frt.get("paymentArrangement") or "PREPAID")]
        pp = frt.get("paymentPlace")
        if isinstance(pp, Mapping) and pp.get("name"):
            f_lines.append(str(pp["name"]))
        demands["freight"] = _merge_text_metrics(f_lines)

    exec_lines = [
        str(target[k])
        for k in ("issueDate", "shippedOnBoardDate", "numberOfOriginals", "negotiability")
        if target.get(k) is not None
    ]
    poi = target.get("placeOfIssue")
    if isinstance(poi, Mapping) and poi.get("name"):
        exec_lines.append(str(poi["name"]))
    demands["footer_exec"] = _merge_text_metrics(exec_lines or ["SIGNED FOR THE CARRIER"])
    return demands


@dataclass(frozen=True)
class _DocPrototype:
    """Compact anonymized structural prototype from one real training doc (zero customer PII)."""

    pdf_id: str
    form_style: str
    carrier_tier: str
    container_band: str
    n_pages: int
    page_functions: tuple[tuple[str, ...], ...]
    has_p0_table: bool
    has_p0_alloc_strip: bool
    has_rider_table: bool
    p0_table_cols: tuple[str, ...]
    p0_filler_count: int
    cont_filler_counts: tuple[int, ...]
    # Real anonymized Page-0 `(track_x_group, row_band_group, border_style)` per node_type
    p0_slots_by_type: dict[str, tuple[tuple[int, int, str], ...]]


class EmpiricalPresentationPlanner6A:
    """Dirichlet-smoothed empirical demand-conditioned Stage 6A planner fit on real Flow v6 docs."""

    def __init__(self, prototypes: list[_DocPrototype]) -> None:
        if not prototypes:
            raise ValueError("EmpiricalPresentationPlanner6A requires >= 1 real training prototype")
        self.prototypes = prototypes
        self._by_exact: dict[tuple[str, str, str], list[_DocPrototype]] = collections.defaultdict(
            list
        )
        self._by_style_ctr: dict[tuple[str, str], list[_DocPrototype]] = collections.defaultdict(
            list
        )
        self._by_ctr: dict[str, list[_DocPrototype]] = collections.defaultdict(list)
        for proto in prototypes:
            self._by_exact[(proto.form_style, proto.carrier_tier, proto.container_band)].append(
                proto
            )
            self._by_style_ctr[(proto.form_style, proto.container_band)].append(proto)
            self._by_ctr[proto.container_band].append(proto)

    @classmethod
    def fit(cls, train_docs: list[FlowV6DocumentRecord]) -> EmpiricalPresentationPlanner6A:
        prototypes: list[_DocPrototype] = []
        for doc in train_docs:
            n_eq = int(doc.demand_summary.get("n_distinct_equipment") or 0)
            c_band = _container_band(n_eq)
            p0 = doc.pages[0]
            p0_table_cols = tuple(
                el.column_role for el in p0.elements if el.node_type == "cargo_col_body"
            )[:6]
            p0_fillers = sum(1 for el in p0.elements if el.node_type == "legal_filler_block")
            cont_fillers = tuple(
                sum(1 for el in pg.elements if el.node_type == "legal_filler_block")
                for pg in doc.pages[1:]
            )
            slots_map: dict[str, list[tuple[int, int, str]]] = collections.defaultdict(list)
            for el in p0.elements:
                if el.parent_idx < 0:
                    slots_map[el.node_type].append(
                        (int(el.track_x_group), int(el.row_band_group), str(el.border_style))
                    )
            frozen_slots = {k: tuple(v[:6]) for k, v in slots_map.items()}
            prototypes.append(
                _DocPrototype(
                    pdf_id=doc.pdf_id,
                    form_style=doc.style.form_style,
                    carrier_tier=doc.style.carrier_tier,
                    container_band=c_band,
                    n_pages=len(doc.pages),
                    page_functions=tuple(pg.page_functions for pg in doc.pages),
                    has_p0_table=any(el.node_type == "cargo_table" for el in p0.elements),
                    has_p0_alloc_strip=any(
                        el.node_type == "equipment_alloc_strip" for el in p0.elements
                    ),
                    has_rider_table=any(
                        el.node_type == "cargo_table" for pg in doc.pages[1:] for el in pg.elements
                    ),
                    p0_table_cols=p0_table_cols,
                    p0_filler_count=min(5, p0_fillers),
                    cont_filler_counts=tuple(min(6, c) for c in cont_fillers),
                    p0_slots_by_type=frozen_slots,
                )
            )
        return cls(prototypes)

    def _select_pool(self, form_style: str, carrier_tier: str, c_band: str) -> list[_DocPrototype]:
        pool = self._by_exact.get((form_style, carrier_tier, c_band))
        if pool and len(pool) >= 5:
            return pool
        pool2 = self._by_style_ctr.get((form_style, c_band))
        if pool2 and len(pool2) >= 5:
            return pool2
        pool3 = self._by_ctr.get(c_band)
        if pool3:
            return pool3
        return self.prototypes

    def evaluate_heldout_nll(
        self, val_docs: list[FlowV6DocumentRecord], *, alpha: float = 0.5
    ) -> dict[str, float]:
        """Score held-out unseen-family negative log-likelihood on page count & cargo table mode."""
        nll_pages = 0.0
        nll_table = 0.0
        n_docs = max(1, len(val_docs))
        for doc in val_docs:
            c_band = _container_band(int(doc.demand_summary.get("n_distinct_equipment") or 0))
            pool = self._select_pool(doc.style.form_style, doc.style.carrier_tier, c_band)
            pg_cnts = collections.Counter(min(5, p.n_pages) for p in pool)
            obs_pg = min(5, len(doc.pages))
            p_pg = (pg_cnts[obs_pg] + alpha) / (len(pool) + 5.0 * alpha)
            nll_pages += -math.log(max(p_pg, 1e-9))

            obs_tbl = any(el.node_type == "cargo_table" for el in doc.pages[0].elements)
            tbl_yes = sum(1 for p in pool if p.has_p0_table)
            p_tbl = ((tbl_yes if obs_tbl else (len(pool) - tbl_yes)) + alpha) / (
                len(pool) + 2.0 * alpha
            )
            nll_table += -math.log(max(p_tbl, 1e-9))

        return {
            "n_val_docs": len(val_docs),
            "val_page_count_nll": round(nll_pages / n_docs, 4),
            "val_p0_table_mode_nll": round(nll_table / n_docs, 4),
        }

    def plan_document(
        self,
        *,
        target: Mapping[str, Any],
        style: StyleContext,
        seed: int,
    ) -> DocumentPresentationPlan:
        """Sample a complete, referentially complete multi-page `DocumentPresentationPlan`."""
        rng = random.Random(int(seed))
        demands = extract_shipment_fact_demands(target)
        n_ctrs = len(target.get("containerInformation") or [])
        c_band = _container_band(n_ctrs)
        pool = self._select_pool(style.form_style, style.carrier_tier, c_band)
        proto = rng.choice(pool)

        cargo_chars = demands.get("cargo_description", (0, 0, 0.0, 0.0))[0]
        n_pages = proto.n_pages
        if (n_ctrs >= 6 and n_pages < 2) or (cargo_chars > 1400 and n_pages < 2):
            n_pages = 2

        b_default = (
            "full_box"
            if style.form_style == "ruled_grid"
            else ("top_bottom" if style.form_style == "semi_ruled" else "open")
        )

        def _pick_slot(node_type: str, occ_idx: int = 0) -> tuple[int, int, str]:
            """Draw real prototype `(track, band, border)` or empirical corpus median."""
            proto_slots = proto.p0_slots_by_type.get(node_type) or ()
            if occ_idx < len(proto_slots):
                trk, bnd, bdr = proto_slots[occ_idx]
                # Guard party/header/footer vertical ordering against extreme outlier bands
                if node_type == "header_banner" and bnd > 2:
                    bnd = 0
                elif node_type == "id_refs_cell" and bnd > 3:
                    bnd = 1
                elif node_type == "footer_exec_block" and bnd < 11:
                    bnd = 14
                return trk, bnd, bdr
            emp = _EMPIRICAL_P0_SLOTS.get(node_type, ((0, 5),))
            trk, bnd = emp[occ_idx % len(emp)]
            return trk, bnd, b_default

        def _make_el(
            node_type: str,
            refs: tuple[str, ...],
            *,
            parent_idx: int = -1,
            track: int = 0,
            band: int = 0,
            col_role: str = "none",
            border: str | None = None,
            override_metrics: tuple[int, int, float, float] | None = None,
        ) -> PlannedElementSpec:
            if override_metrics is not None:
                c, d, adv, mw = override_metrics
            else:
                c = sum(demands[r][0] for r in refs if r in demands)
                d = sum(demands[r][1] for r in refs if r in demands)
                adv = sum(demands[r][2] for r in refs if r in demands)
                mw = max((demands[r][3] for r in refs if r in demands), default=0.0)
            return PlannedElementSpec(
                node_type=node_type,
                parent_idx=parent_idx,
                track_x_group=min(MAX_TRACK_GROUPS - 1, max(0, track)),
                row_band_group=min(MAX_ROW_BANDS - 1, max(0, band)),
                column_role=col_role,
                border_style=border or b_default,
                fact_group_refs=refs,
                demand=encode_text_demand(
                    total_chars=c, max_word_em=mw, total_advance_em=adv, digit_chars=d
                ),
                total_chars=c,
                total_advance_em=adv,
            )

        # --- Build Page 0 elements using real in-distribution `(track, band)` topology ---
        p0_elems: list[PlannedElementSpec] = []

        # 1. Header banner (carrier + doc title) & top-right ID refs
        h_trk, h_bnd, h_bdr = _pick_slot("header_banner", 0)
        p0_elems.append(
            _make_el("header_banner", ("header_banner",), track=h_trk, band=h_bnd, border=h_bdr)
        )
        if "id_refs" in demands:
            id_trk, id_bnd, id_bdr = _pick_slot("id_refs_cell", 0)
            if id_trk < 4:
                id_trk = rng.choice((9, 10, 11, 14))
            p0_elems.append(
                _make_el("id_refs_cell", ("id_refs",), track=id_trk, band=id_bnd, border=id_bdr)
            )

        # 2. Parties (enforce authentic vertical shipper < consignee < notify order on left,
        #    agents on right tracks 7..11 so FlowV6DiT never collides left/right columns!)
        if "party_shipper" in demands:
            t_s, b_s, dr_s = _pick_slot("party_shipper", 0)
            b_s = min(b_s, 1)
            p0_elems.append(
                _make_el("party_shipper", ("party_shipper",), track=min(t_s, 2), band=b_s, border=dr_s)
            )
        if "party_consignee" in demands:
            t_c, b_c, dr_c = _pick_slot("party_consignee", 0)
            b_c = max(2, min(b_c, 3))
            p0_elems.append(
                _make_el("party_consignee", ("party_consignee",), track=min(t_c, 2), band=b_c, border=dr_c)
            )
        if "party_notify" in demands:
            t_n, b_n, dr_n = _pick_slot("party_notify", 0)
            b_n = max(4, min(b_n, 5))
            p0_elems.append(
                _make_el("party_notify", ("party_notify",), track=min(t_n, 2), band=b_n, border=dr_n)
            )
        if "party_forwarding_agent" in demands:
            t_f, b_f, dr_f = _pick_slot("party_forwarding_agent", 0)
            p0_elems.append(
                _make_el(
                    "party_forwarding_agent",
                    ("party_forwarding_agent",),
                    track=max(t_f, 7),
                    band=max(1, min(b_f, 3)),
                    border=dr_f,
                )
            )
        if "party_delivery_agent" in demands:
            t_d, b_d, dr_d = _pick_slot("party_delivery_agent", 0)
            p0_elems.append(
                _make_el(
                    "party_delivery_agent",
                    ("party_delivery_agent",),
                    track=max(t_d, 7),
                    band=max(3, min(b_d, 5)),
                    border=dr_d,
                )
            )
        if "party_consolidator" in demands:
            t_o, b_o, dr_o = _pick_slot("party_other", 0)
            p0_elems.append(
                _make_el(
                    "party_other",
                    ("party_consolidator",),
                    track=max(t_o, 7),
                    band=max(2, min(b_o, 4)),
                    border=dr_o,
                )
            )

        # 3. Transport & Route (split origin-leg / dest-leg across left/center/right band 5..6!)
        if "transport" in demands:
            t_tr, b_tr, dr_tr = _pick_slot("transport_cell", 0)
            p0_elems.append(
                _make_el(
                    "transport_cell",
                    ("transport",),
                    track=min(t_tr, 2),
                    band=max(5, min(b_tr, 6)),
                    border=dr_tr,
                )
            )
        if "route_origin" in demands and "route_dest" in demands:
            t_r0, b_r0, dr_r0 = _pick_slot("route_cell", 0)
            t_r1, b_r1, dr_r1 = _pick_slot("route_cell", 1)
            if abs(t_r1 - t_r0) < 3:
                t_r0, t_r1 = 4, 9
            p0_elems.append(
                _make_el(
                    "route_cell",
                    ("route_origin",),
                    track=t_r0,
                    band=max(5, min(b_r0, 6)),
                    border=dr_r0,
                )
            )
            p0_elems.append(
                _make_el(
                    "route_cell",
                    ("route_dest",),
                    track=t_r1,
                    band=max(5, min(b_r1, 6)),
                    border=dr_r1,
                )
            )
        elif "route" in demands:
            t_r0, b_r0, dr_r0 = _pick_slot("route_cell", 0)
            p0_elems.append(
                _make_el(
                    "route_cell",
                    ("route",),
                    track=max(t_r0, 4),
                    band=max(5, min(b_r0, 6)),
                    border=dr_r0,
                )
            )

        # 4. Container presentation mode from real prototype
        has_ctrs = "containers" in demands
        has_seals = "seals" in demands
        ctr_on_rider = bool(has_ctrs and n_pages >= 2 and (proto.has_rider_table or n_ctrs >= 5))
        if not has_ctrs:
            ctr_mode = "no_containers"
        elif ctr_on_rider:
            ctr_mode = "rider_table" if proto.has_rider_table else "rider_inline"
        elif proto.has_p0_alloc_strip:
            ctr_mode = "p0_alloc_strip"
        elif proto.has_p0_table:
            ctr_mode = "p0_table"
        else:
            ctr_mode = "p0_inline"

        # 5. Cargo block(s) on Page 0
        cargo_refs_present = [
            r
            for r in (
                "cargo_marks",
                "cargo_packages",
                "cargo_description",
                "cargo_weight",
                "cargo_measurement",
            )
            if r in demands
        ]
        if has_ctrs and ctr_mode in ("p0_table", "p0_inline"):
            cargo_refs_present.append("containers")
            if has_seals:
                cargo_refs_present.append("seals")

        if proto.has_p0_table and cargo_refs_present:
            tbl_idx = len(p0_elems)
            t_ct, b_ct, dr_ct = _pick_slot("cargo_table", 0)
            p0_elems.append(
                _make_el(
                    "cargo_table",
                    tuple(cargo_refs_present),
                    track=min(t_ct, 1),
                    band=max(6, min(b_ct, 8)),
                    border=dr_ct,
                )
            )
            col_map = [
                ("marks", ("cargo_marks",)),
                ("packages", ("cargo_packages",)),
                ("description", ("cargo_description",)),
                ("weight", ("cargo_weight",)),
                ("measurement", ("cargo_measurement",)),
            ]
            if has_ctrs and ctr_mode == "p0_table":
                col_map.insert(
                    0, ("container_id", ("containers", "seals") if has_seals else ("containers",))
                )
            for col_i, (c_role, c_refs) in enumerate(col_map):
                act_refs = tuple(r for r in c_refs if r in demands)
                if not act_refs:
                    continue
                p0_elems.append(
                    _make_el(
                        "cargo_col_header",
                        (),
                        parent_idx=tbl_idx,
                        track=col_i,
                        band=6,
                        col_role=c_role,
                        override_metrics=(16, 0, 10.2, 6.0),
                    )
                )
                p0_elems.append(
                    _make_el(
                        "cargo_col_body",
                        act_refs,
                        parent_idx=tbl_idx,
                        track=col_i,
                        band=7,
                        col_role=c_role,
                    )
                )
        elif cargo_refs_present:
            p0_elems.append(
                _make_el(
                    "cargo_inline_block",
                    tuple(cargo_refs_present),
                    track=0,
                    band=7,
                    col_role="description",
                )
            )

        if has_ctrs and ctr_mode == "p0_alloc_strip":
            alloc_refs = ("containers", "seals") if has_seals else ("containers",)
            p0_elems.append(
                _make_el(
                    "equipment_alloc_strip", alloc_refs, track=0, band=10, col_role="container_id"
                )
            )

        # 6. Lower-page Freight, Particulars / Legal, and Two-Column Footer Execution (bands 11..15!)
        if "freight" in demands:
            t_fr, b_fr, dr_fr = _pick_slot("freight_block", 0)
            p0_elems.append(
                _make_el(
                    "freight_block",
                    ("freight",),
                    track=min(t_fr, 2),
                    band=max(11, min(b_fr, 13)),
                    border=dr_fr,
                )
            )

        t_fe0, b_fe0, dr_fe0 = _pick_slot("footer_exec_block", 0)
        p0_elems.append(
            _make_el(
                "footer_exec_block",
                ("footer_exec",),
                track=max(t_fe0, 7),
                band=max(13, min(b_fe0, 15)),
                border=dr_fe0,
            )
        )
        # Authentic second footer/witness block (bottom-left opposite execution dates/signature)
        if len(p0_elems) < MAX_ELEMENTS_PER_PAGE:
            p0_elems.append(
                _make_el(
                    "footer_exec_block",
                    (),
                    track=0,
                    band=14,
                    border=dr_fe0,
                    override_metrics=(260, 4, 145.0, 6.4),
                )
            )

        # Legal filler blocks sampled strictly from prototype (independent of DA presence!)
        # Ensure at least 2 realistic particulars/terms bands in lower Page 0 (bands 11..15)
        n_p0_fill = max(2, proto.p0_filler_count)
        for f_i in range(min(n_p0_fill, MAX_ELEMENTS_PER_PAGE - len(p0_elems))):
            t_lg, b_lg, dr_lg = _pick_slot("legal_filler_block", f_i)
            # Keep lower-page legal blocks out of the upper party band unless right-side empty
            b_lg = max(11, min(15, b_lg if b_lg >= 11 else (11 + (f_i % 4))))
            t_lg = t_lg if t_lg in (0, 1, 7, 8, 9, 10) else (0 if f_i % 2 == 0 else 8)
            f_chars = rng.randint(180, 440)
            p0_elems.append(
                _make_el(
                    "legal_filler_block",
                    (),
                    track=t_lg,
                    band=b_lg,
                    border=dr_lg,
                    override_metrics=(f_chars, 2, f_chars * 0.56, 6.2),
                )
            )

        p0_fns = (
            list(proto.page_functions[0])
            if proto.page_functions
            else ["cover_header", "parties", "cargo_table", "signature"]
        )
        pages_out: list[PlannedPageSpec] = [
            PlannedPageSpec(
                page_index=0,
                total_pages=n_pages,
                page_functions=tuple(p0_fns),
                elements=tuple(p0_elems[:MAX_ELEMENTS_PER_PAGE]),
            )
        ]

        # --- Build Continuation pages (1..K-1), supporting mixed cargo + rich multi-clause T&C ---
        for p_i in range(1, n_pages):
            c_elems: list[PlannedElementSpec] = []
            c_elems.append(
                _make_el("header_banner", (), track=0, band=0, override_metrics=(54, 8, 32.0, 6.8))
            )
            c_fns = (
                list(proto.page_functions[p_i])
                if p_i < len(proto.page_functions)
                else (
                    ["cargo_table", "equipment_schedule"]
                    if (p_i == 1 and ctr_on_rider)
                    else ["legal_terms"]
                )
            )
            if p_i == 1 and ctr_on_rider:
                eq_refs = ("containers", "seals") if has_seals else ("containers",)
                if ctr_mode == "rider_table":
                    t_idx = len(c_elems)
                    c_elems.append(_make_el("cargo_table", eq_refs, track=0, band=2))
                    c_elems.append(
                        _make_el(
                            "cargo_col_header",
                            (),
                            parent_idx=t_idx,
                            track=0,
                            band=2,
                            col_role="container_id",
                            override_metrics=(16, 0, 10.0, 6.0),
                        )
                    )
                    c_elems.append(
                        _make_el(
                            "cargo_col_body",
                            ("containers",),
                            parent_idx=t_idx,
                            track=0,
                            band=3,
                            col_role="container_id",
                        )
                    )
                    if has_seals:
                        c_elems.append(
                            _make_el(
                                "cargo_col_header",
                                (),
                                parent_idx=t_idx,
                                track=1,
                                band=2,
                                col_role="seal",
                                override_metrics=(10, 0, 6.0, 5.2),
                            )
                        )
                        c_elems.append(
                            _make_el(
                                "cargo_col_body",
                                ("seals",),
                                parent_idx=t_idx,
                                track=1,
                                band=3,
                                col_role="seal",
                            )
                        )
                else:
                    c_elems.append(
                        _make_el(
                            "equipment_alloc_strip",
                            eq_refs,
                            track=0,
                            band=2,
                            col_role="container_id",
                        )
                    )

            # Authentic multi-paragraph T&C / rider filler blocks (2-col left/right grid!)
            n_fill = (
                proto.cont_filler_counts[p_i - 1]
                if (p_i - 1) < len(proto.cont_filler_counts)
                else 4
            )
            n_fill = max(4, n_fill) if len(c_elems) <= 1 else max(2, n_fill)
            start_band = 2 if len(c_elems) <= 1 else 7
            for f_i in range(min(n_fill, MAX_ELEMENTS_PER_PAGE - len(c_elems))):
                f_chars = rng.randint(480, 1100)
                c_elems.append(
                    _make_el(
                        "legal_filler_block",
                        (),
                        track=0 if (f_i % 2 == 0) else 8,
                        band=min(14, start_band + (f_i // 2) * 3),
                        override_metrics=(f_chars, 6, f_chars * 0.55, 6.4),
                    )
                )

            pages_out.append(
                PlannedPageSpec(
                    page_index=p_i,
                    total_pages=n_pages,
                    page_functions=tuple(c_fns),
                    elements=tuple(c_elems[:MAX_ELEMENTS_PER_PAGE]),
                )
            )

        plan = DocumentPresentationPlan(
            style=style,
            pages=tuple(pages_out),
            container_presentation=ctr_mode,
            prototype_pdf_id=proto.pdf_id,
        )
        missing = set(demands.keys()) - plan.covered_fact_refs()
        if missing:
            raise AssertionError(
                f"Stage 6A dropped present shipment fact groups: {sorted(missing)}"
            )
        return plan

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps([asdict(p) for p in self.prototypes], indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load_json(cls, path: Path) -> EmpiricalPresentationPlanner6A:
        raw = json.loads(path.read_text(encoding="utf-8"))
        protos = [
            _DocPrototype(
                pdf_id=str(r["pdf_id"]),
                form_style=str(r["form_style"]),
                carrier_tier=str(r["carrier_tier"]),
                container_band=str(r["container_band"]),
                n_pages=int(r["n_pages"]),
                page_functions=tuple(tuple(x) for x in r["page_functions"]),
                has_p0_table=bool(r["has_p0_table"]),
                has_p0_alloc_strip=bool(r["has_p0_alloc_strip"]),
                has_rider_table=bool(r["has_rider_table"]),
                p0_table_cols=tuple(str(x) for x in r["p0_table_cols"]),
                p0_filler_count=int(r["p0_filler_count"]),
                cont_filler_counts=tuple(int(x) for x in r["cont_filler_counts"]),
                p0_slots_by_type={
                    str(k): tuple((int(a), int(b), str(c)) for a, b, c in v)
                    for k, v in (r.get("p0_slots_by_type") or {}).items()
                },
            )
            for r in raw
        ]
        return cls(protos)
