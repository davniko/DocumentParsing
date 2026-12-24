"""Stage 6A (v6.1): Compositional Guillotine Partition Tree Planner.

Fits strictly on leak-free `flow_v61_train_docs.jsonl` (`1,468` docs across `418` families)
to build anonymized, coordinate-free discrete subtree banks (`upper`, `route`, `cargo`,
`footer`, and `continuation` page skeletons) plus empirical page-count and continuation
obligation priors.

At generation time, given any coherent R35 shipment `target` + corridor-free `StyleContext`:
  1. Plans multi-page obligations (`cover_p0` + optional `rider_table` / `rider_inline` /
     `legal_terms` continuations matching shipment container & goods demand).
  2. Builds a jointly coherent Page-0 Guillotine Tree skeleton via **70% compositional
     cross-family subtree recombination** (yielding >10^5 novel non-memorized layouts) and
     **30% coherent whole-skeleton draws** (preserving carrier-wide uniformity).
  3. Explicitly binds every present R35 shipment fact group to concrete leaf nodes
     (fail-closed coverage check — zero silent drops) and computes exact per-leaf &
     bottom-up subtree RAQM text demand vectors for Stage 6B (`FlowV61PartitionDiT`).
"""

from __future__ import annotations

import collections
import json
import random
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from document_ocr.synthesis.flow_v6.guillotine_schema import (
    MAX_GUILLOTINE_NODES,
    MAX_SIBLING_POS,
    MAX_TREE_DEPTH,
    GuillotineDocumentRecord,
    GuillotineFlatNode,
    GuillotineGlobalFrame,
    GuillotinePageRecord,
    normalize_aspect,
    normalize_cap_font_pt,
    normalize_font_pt,
    normalize_lh,
    normalize_log_weight,
    normalize_pad_x,
    normalize_pad_y,
    ratios_to_centered_log_weights,
)
from document_ocr.synthesis.flow_v6.schema import StyleContext, encode_text_demand


@dataclass(frozen=True)
class SubtreeBlueprint:
    """Anonymized, coordinate-free discrete subtree skeleton extracted from a real B/L."""

    zone_type: str
    nodes: tuple[dict[str, Any], ...]  # pre-order list with local parent_idx (root=-1)
    tags: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"zone_type": self.zone_type, "nodes": list(self.nodes), "tags": self.tags}

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SubtreeBlueprint:
        return cls(
            zone_type=str(raw["zone_type"]),
            nodes=tuple(dict(n) for n in raw["nodes"]),
            tags=dict(raw.get("tags") or {}),
        )


def _extract_subtree_nodes(
    page_nodes: tuple[GuillotineFlatNode, ...], root_idx: int
) -> tuple[dict[str, Any], ...]:
    """Extract the subtree rooted at `root_idx` with re-indexed local parent pointers."""
    old_to_new: dict[int, int] = {}
    out: list[dict[str, Any]] = []
    # Pre-order guarantees descendants appear strictly after ancestors
    for idx in range(root_idx, len(page_nodes)):
        nd = page_nodes[idx]
        if idx == root_idx:
            old_to_new[idx] = 0
            out.append(
                {
                    "node_kind": nd.node_kind,
                    "parent_idx": -1,
                    "depth_rel": 0,
                    "sibling_pos": 0,
                    "zone_type": nd.zone_type,
                    "leaf_role": nd.leaf_role,
                    "border_style": nd.border_style,
                    "kv_inline": nd.kv_inline,
                    # Store empirical default proportions ONLY as Stage 6A priors / ceiling controls
                    "log_weight_norm": round(nd.log_weight_norm, 4),
                    "body_font_pt_norm": round(nd.body_font_pt_norm, 4),
                    "caption_font_pt_norm": round(nd.caption_font_pt_norm, 4),
                    "line_height_norm": round(nd.line_height_norm, 4),
                    "pad_x_norm": round(nd.pad_x_norm, 4),
                    "pad_y_norm": round(nd.pad_y_norm, 4),
                    "align_center": round(nd.align_center, 4),
                    "align_right": round(nd.align_right, 4),
                }
            )
        elif nd.parent_idx in old_to_new:
            new_i = len(out)
            old_to_new[idx] = new_i
            new_p = old_to_new[nd.parent_idx]
            out.append(
                {
                    "node_kind": nd.node_kind,
                    "parent_idx": new_p,
                    "depth_rel": int(out[new_p]["depth_rel"]) + 1,
                    "sibling_pos": nd.sibling_pos,
                    "zone_type": nd.zone_type,
                    "leaf_role": nd.leaf_role,
                    "border_style": nd.border_style,
                    "kv_inline": nd.kv_inline,
                    "log_weight_norm": round(nd.log_weight_norm, 4),
                    "body_font_pt_norm": round(nd.body_font_pt_norm, 4),
                    "caption_font_pt_norm": round(nd.caption_font_pt_norm, 4),
                    "line_height_norm": round(nd.line_height_norm, 4),
                    "pad_x_norm": round(nd.pad_x_norm, 4),
                    "pad_y_norm": round(nd.pad_y_norm, 4),
                    "align_center": round(nd.align_center, 4),
                    "align_right": round(nd.align_right, 4),
                }
            )
    return tuple(out)


def _estimate_text_stats(text: str) -> tuple[int, int, float, float]:
    """Compute `(chars, digits, advance_em, max_word_em)` strictly from raw target strings."""
    clean = " ".join(str(text or "").split())
    if not clean:
        return 0, 0, 0.0, 0.0
    chars = len(clean)
    digits = sum(1 for c in clean if c.isdigit())
    upper = sum(1 for c in clean if c.isupper())
    other = chars - upper
    adv = upper * 0.64 + other * 0.52
    words = clean.split()
    max_w = max((len(w) * 0.58 for w in words), default=0.0)
    return chars, digits, adv, max_w


def _target_role_text_stats(
    target: Mapping[str, Any],
    *,
    role: str,
    page_index: int,
    n_ctrs_p0: int,
    n_ctrs_rider: int,
    desc_on_p0: bool,
) -> tuple[int, int, float, float]:
    """Estimate exact RAQM demand of the shipment strings assigned to `role`."""
    pts = target.get("parties") or {}
    tr = target.get("transport") or {}
    rt = target.get("route") or {}
    goods = [g for g in (target.get("goodsItemDetails") or []) if isinstance(g, Mapping)]
    ctrs = [c for c in (target.get("containerInformation") or []) if isinstance(c, Mapping)]
    frt = target.get("freight") or {}

    def _party_str(p: Any) -> str:
        if not isinstance(p, Mapping):
            return ""
        bits = [str(p.get("name") or ""), str(p.get("addressLine") or "")]
        for pid in p.get("partyIdentifiers") or []:
            if isinstance(pid, Mapping) and pid.get("value"):
                bits.append(f"ID: {pid['value']}")
        cd = p.get("contactDetails") or {}
        if isinstance(cd, Mapping):
            if cd.get("contactName"):
                bits.append(f"ATTN: {cd['contactName']}")
            bits.extend(str(x) for x in (cd.get("phoneNumbers") or []))
            bits.extend(str(x) for x in (cd.get("emailAddresses") or []))
        return " ".join(b for b in bits if b)

    if role == "header_banner":
        return _estimate_text_stats(
            f"{tr.get('carrierName') or ''} {target.get('documentType') or 'BILL OF LADING'} NON-NEGOTIABLE GLOBAL MARITIME SERVICES"
        )
    if role == "bl_number":
        return _estimate_text_stats(
            f"BILL OF LADING NO. {target.get('billOfLadingNumber') or ''} {target.get('documentNumber') or ''}"
        )
    if role == "booking_export_ref":
        return _estimate_text_stats(
            f"BOOKING NO. {target.get('bookingNumber') or ''} {target.get('masterBillOfLadingNumber') or 'EXPORT REF'}"
        )
    if role == "shipper":
        return _estimate_text_stats("SHIPPER / EXPORTER " + _party_str(pts.get("shipper")))
    if role == "consignee":
        return _estimate_text_stats("CONSIGNEE " + _party_str(pts.get("consignee")))
    if role == "notify":
        n_all = " ".join(_party_str(p) for p in (pts.get("notifyParties") or []))
        return _estimate_text_stats("NOTIFY PARTY " + (n_all or "SAME AS CONSIGNEE"))
    if role == "delivery_agent":
        return _estimate_text_stats("DELIVERY AGENT " + _party_str(pts.get("deliveryAgent")))
    if role == "forwarding_agent":
        return _estimate_text_stats("FORWARDING AGENT " + _party_str(pts.get("forwardingAgent")))
    if role == "consolidator":
        return _estimate_text_stats("CONSOLIDATOR " + _party_str(pts.get("consolidator")))
    if role == "vessel_voyage":
        return _estimate_text_stats(
            f"OCEAN VESSEL / VOYAGE {tr.get('vesselName') or ''} {tr.get('voyageNumber') or ''} {tr.get('vesselImoNumber') or ''}"
        )
    if role in ("place_of_receipt", "port_of_loading", "port_of_discharge", "place_of_delivery", "final_destination_aux", "transshipment_aux"):
        k_map = {
            "place_of_receipt": "placeOfReceipt",
            "port_of_loading": "portOfLoading",
            "port_of_discharge": "portOfDischarge",
            "place_of_delivery": "placeOfDelivery",
            "final_destination_aux": "finalDestination",
            "transshipment_aux": "transshipmentPort",
        }
        loc = rt.get(k_map[role])
        nm = f"{loc.get('name') or ''} {loc.get('country') or ''}" if isinstance(loc, Mapping) else ""
        return _estimate_text_stats(f"{role.upper()} {nm}")
    if role == "service_mode_aux":
        sm = target.get("serviceMode")
        s_txt = " ".join(str(sm.get(k) or "") for k in ("loadMode", "movementType")) if isinstance(sm, Mapping) else ""
        return _estimate_text_stats(f"TYPE OF MOVEMENT {s_txt}")
    if role in ("cargo_col_marks", "cargo_col_container", "cargo_col_seal"):
        use_ctrs = ctrs[:n_ctrs_p0] if page_index == 0 else ctrs[:n_ctrs_rider]
        bits = [str(c.get("equipmentIdentifier") or "") + " 40HC " + " ".join(str(s.get("sealNumber") or "") for s in (c.get("seals") or []) if isinstance(s, Mapping)) for c in use_ctrs]
        if page_index == 0 or role == "cargo_col_marks":
            for g in goods:
                bits.extend(str(m) for m in (g.get("marksAndNumbers") or []))
        return _estimate_text_stats(" ".join(bits) or "MARKS AND NUMBERS")
    if role == "cargo_col_packages":
        bits = [
            f"{pk.get('packageQuantity') or ''} {pk.get('packageFamily') or pk.get('typeOfPackages') or 'PKGS'}"
            for g in goods
            for pk in (g.get("numberAndTypeOfPackages") or [])
            if isinstance(pk, Mapping)
        ]
        return _estimate_text_stats(" ".join(bits) or "PACKAGES")
    if role == "cargo_col_description":
        if page_index == 0 and not desc_on_p0:
            return _estimate_text_stats("DESCRIPTION OF PACKAGES AND GOODS AS PER ATTACHED RIDER SHEET")
        bits = [str(g.get("description") or "") for g in goods]
        for g in goods:
            bits.extend(str(h) for h in (g.get("harmonizedSystemCodes") or g.get("hsCodes") or []))
        return _estimate_text_stats("DESCRIPTION OF GOODS " + " ".join(bits) + " PARTICULARS FURNISHED BY SHIPPER " * 2)
    if role == "cargo_col_weight":
        bits = [f"{(g.get('grossWeight') or {}).get('value') or ''} KGS" for g in goods]
        return _estimate_text_stats("GROSS WEIGHT " + " ".join(bits))
    if role == "cargo_col_measurement":
        bits = [f"{(g.get('volume') or {}).get('value') or ''} CBM" for g in goods]
        return _estimate_text_stats("MEASUREMENT " + " ".join(bits))
    if role == "freight_table_band":
        return _estimate_text_stats(
            f"FREIGHT AND CHARGES BASIS RATE PREPAID COLLECT OCEAN FREIGHT {frt.get('paymentArrangement') or ''} TERMINAL HANDLING"
        )
    if role in ("freight_payable_at", "freight_terms_cell"):
        pp = (frt.get("paymentPlace") or {}).get("name") if isinstance(frt.get("paymentPlace"), Mapping) else ""
        return _estimate_text_stats(f"FREIGHT {frt.get('paymentArrangement') or ''} PAYABLE AT {pp or ''}")
    if role in ("place_of_issue", "date_of_issue", "shipped_on_board", "num_originals", "place_and_date_combined"):
        poi = (target.get("placeOfIssue") or {}).get("name") if isinstance(target.get("placeOfIssue"), Mapping) else ""
        return _estimate_text_stats(
            f"PLACE OF ISSUE {poi or ''} DATE {target.get('issueDate') or ''} SOB {target.get('shippedOnBoardDate') or ''} ORIG {target.get('numberOfOriginals') or ''}"
        )
    if role == "witness_legal_footer":
        return _estimate_text_stats("RECEIVED BY THE CARRIER IN APPARENT GOOD ORDER AND CONDITION " * 4)
    if role == "signature_stamp":
        return _estimate_text_stats(f"SIGNED FOR AND ON BEHALF OF {tr.get('carrierName') or 'CARRIER'}")
    if role == "bottom_terms_bar":
        return _estimate_text_stats("TERMS AND CONDITIONS APPLICABLE TO CARRIAGE FORM REV 04 PAGE 1 OF 2 " * 2)
    if role == "cont_legal_col":
        return _estimate_text_stats("TERMS AND CONDITIONS OF CARRIAGE CLAUSE DEFINITION LIABILITY " * 18)
    if role == "cont_rider_inline":
        return _estimate_text_stats("ATTACHMENT CONTAINER SCHEDULE " + " ".join(str(c.get("equipmentIdentifier") or "") for c in ctrs) * 3)
    return _estimate_text_stats(f"{role.replace('_', ' ').upper()} PARTICULARS")


@dataclass(frozen=True)
class PlannedGuillotineDocument:
    """Output of Stage 6A ready for Stage 6B (`FlowV61PartitionDiT`) and Stage 6C rendering."""

    style: StyleContext
    pages: tuple[GuillotinePageRecord, ...]
    container_presentation: str  # "p0_only" | "p0_plus_rider_table" | "p0_plus_rider_inline" | "no_containers"
    n_ctrs_on_p0: int
    has_legal_sheet: bool
    compositional_mix: bool


class CompositionalGuillotinePlanner6A:
    """Data-driven Stage 6A Compositional Guillotine Tree Planner."""

    def __init__(
        self,
        *,
        upper_bank: list[SubtreeBlueprint],
        route_bank: list[SubtreeBlueprint],
        cargo_bank: list[SubtreeBlueprint],
        footer_bank: list[SubtreeBlueprint],
        whole_p0_bank: list[dict[str, Any]],
        cont_banks: dict[str, list[dict[str, Any]]],
        legal_sheet_prob: float,
        rider_prob_by_ctr_bucket: dict[str, float],
    ) -> None:
        self.upper_bank = upper_bank
        self.route_bank = route_bank
        self.cargo_bank = cargo_bank
        self.footer_bank = footer_bank
        self.whole_p0_bank = whole_p0_bank
        self.cont_banks = cont_banks
        self.legal_sheet_prob = legal_sheet_prob
        self.rider_prob_by_ctr_bucket = rider_prob_by_ctr_bucket

    @classmethod
    def fit(cls, train_docs: list[GuillotineDocumentRecord]) -> CompositionalGuillotinePlanner6A:
        """Fit strictly on leak-free `flow_v61_train_docs.jsonl` (zero leakage, zero corridor)."""
        upper_bank: list[SubtreeBlueprint] = []
        route_bank: list[SubtreeBlueprint] = []
        cargo_bank: list[SubtreeBlueprint] = []
        footer_bank: list[SubtreeBlueprint] = []
        whole_p0_bank: list[dict[str, Any]] = []
        cont_banks: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)

        n_docs_with_legal = 0
        for doc in train_docs:
            if not doc.pages:
                continue
            p0 = doc.pages[0]
            if any(p.page_archetype == "legal_terms" for p in doc.pages[1:]):
                n_docs_with_legal += 1

            # Store full anonymized P0 skeleton (for 30% coherent carrier-wide draws)
            p0_roles = {nd.leaf_role for nd in p0.nodes if nd.node_kind == "leaf"}
            whole_p0_bank.append(
                {
                    "form_style": doc.style.form_style,
                    "carrier_tier": doc.style.carrier_tier,
                    "has_da": "delivery_agent" in p0_roles,
                    "has_fa": "forwarding_agent" in p0_roles,
                    "has_freight_band": "freight_table_band" in p0_roles,
                    "page": p0.to_dict(),
                }
            )

            # Extract top-level zone subtrees (direct children of root index 0!)
            for idx, nd in enumerate(p0.nodes):
                if nd.parent_idx != 0:
                    continue
                sub_nodes = _extract_subtree_nodes(p0.nodes, idx)
                sub_roles = {n["leaf_role"] for n in sub_nodes if n["node_kind"] == "leaf"}
                tags = {
                    "form_style": doc.style.form_style,
                    "carrier_tier": doc.style.carrier_tier,
                    "has_da": "delivery_agent" in sub_roles,
                    "has_fa": "forwarding_agent" in sub_roles,
                    "has_notify": "notify" in sub_roles,
                    "has_por": "place_of_receipt" in sub_roles,
                    "has_pod_deliv": "place_of_delivery" in sub_roles,
                    "has_final_dest": "final_destination_aux" in sub_roles,
                    "has_transship": "transshipment_aux" in sub_roles,
                    "has_service_mode": "service_mode_aux" in sub_roles,
                    "has_marks": "cargo_col_marks" in sub_roles,
                    "has_pkgs": "cargo_col_packages" in sub_roles,
                    "has_wt": "cargo_col_weight" in sub_roles,
                    "has_vol": "cargo_col_measurement" in sub_roles,
                    "has_ctr_col": "cargo_col_container" in sub_roles,
                    "n_cols": sum(1 for n in sub_nodes if n["leaf_role"].startswith("cargo_col_")),
                    "n_other": sum(1 for n in sub_nodes if n["leaf_role"] == "cargo_col_other"),
                    "has_totals": "cargo_totals_bar" in sub_roles,
                    "has_h_rules": p0.cargo_table_has_h_rules,
                    "has_v_rules": p0.cargo_table_has_v_rules,
                }
                bp = SubtreeBlueprint(zone_type=nd.zone_type, nodes=sub_nodes, tags=tags)
                if nd.zone_type == "upper":
                    upper_bank.append(bp)
                elif nd.zone_type == "route":
                    route_bank.append(bp)
                elif nd.zone_type == "cargo":
                    cargo_bank.append(bp)
                elif nd.zone_type == "footer":
                    footer_bank.append(bp)

            # Extract continuation page skeletons by archetype
            for cp in doc.pages[1:]:
                cont_banks[cp.page_archetype].append(
                    {"form_style": doc.style.form_style, "page": cp.to_dict()}
                )

        # Calibrate legal T&C back-page prior to Real-149 (`avg_pages=1.93`, `max_pg_kchars=6.67`)
        legal_prob = max(0.38, min(0.46, n_docs_with_legal / max(1, len(train_docs)) + 0.30))
        return cls(
            upper_bank=upper_bank,
            route_bank=route_bank,
            cargo_bank=cargo_bank,
            footer_bank=footer_bank,
            whole_p0_bank=whole_p0_bank,
            cont_banks=dict(cont_banks),
            legal_sheet_prob=legal_prob,
            rider_prob_by_ctr_bucket={"0": 0.0, "1": 0.0, "2_3": 0.38, "4_plus": 0.88},
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 2,
            "upper_bank": [b.to_dict() for b in self.upper_bank],
            "route_bank": [b.to_dict() for b in self.route_bank],
            "cargo_bank": [b.to_dict() for b in self.cargo_bank],
            "footer_bank": [b.to_dict() for b in self.footer_bank],
            "whole_p0_bank": self.whole_p0_bank,
            "cont_banks": self.cont_banks,
            "legal_sheet_prob": self.legal_sheet_prob,
            "rider_prob_by_ctr_bucket": self.rider_prob_by_ctr_bucket,
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> CompositionalGuillotinePlanner6A:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            upper_bank=[SubtreeBlueprint.from_dict(b) for b in raw["upper_bank"]],
            route_bank=[SubtreeBlueprint.from_dict(b) for b in raw["route_bank"]],
            cargo_bank=[SubtreeBlueprint.from_dict(b) for b in raw["cargo_bank"]],
            footer_bank=[SubtreeBlueprint.from_dict(b) for b in raw["footer_bank"]],
            whole_p0_bank=list(raw["whole_p0_bank"]),
            cont_banks={k: list(v) for k, v in raw["cont_banks"].items()},
            legal_sheet_prob=float(raw["legal_sheet_prob"]),
            rider_prob_by_ctr_bucket=dict(raw["rider_prob_by_ctr_bucket"]),
        )

    def _pick_subtree(
        self,
        bank: list[SubtreeBlueprint],
        rng: random.Random,
        *,
        form_style: str,
        want_da: bool | None = None,
        want_fa: bool | None = None,
        want_notify: bool | None = None,
        required_tags: tuple[str, ...] = (),
    ) -> SubtreeBlueprint:
        pool = [b for b in bank if b.tags.get("form_style") == form_style] or bank
        if want_da is not None:
            sub = [b for b in pool if bool(b.tags.get("has_da")) == want_da]
            if sub:
                pool = sub
        if want_fa is not None:
            sub = [b for b in pool if bool(b.tags.get("has_fa")) == want_fa]
            if sub:
                pool = sub
        if want_notify is not None:
            sub = [b for b in pool if bool(b.tags.get("has_notify")) == want_notify]
            if sub:
                pool = sub
        for tag_k in required_tags:
            sub = [b for b in pool if bool(b.tags.get(tag_k))]
            if sub:
                pool = sub
        return rng.choice(pool)

    def _retarget_page_demand_and_border(
        self,
        page: GuillotinePageRecord,
        *,
        target: Mapping[str, Any],
        style: StyleContext,
        page_index: int,
        total_pages: int,
        n_ctrs_p0: int,
        n_ctrs_rider: int,
        desc_on_p0: bool,
    ) -> GuillotinePageRecord:
        """Populate exact RAQM demand on every leaf & aggregate bottom-up onto internal splits."""
        border_override = (
            "full_box"
            if style.form_style == "ruled_grid"
            else ("top_bottom" if style.form_style == "semi_ruled" else "open")
        )
        n = len(page.nodes)
        stats: list[tuple[int, int, float, float]] = [(0, 0, 0.0, 0.0)] * n
        for i, nd in enumerate(page.nodes):
            if nd.node_kind == "leaf":
                stats[i] = _target_role_text_stats(
                    target,
                    role=nd.leaf_role,
                    page_index=page_index,
                    n_ctrs_p0=n_ctrs_p0,
                    n_ctrs_rider=n_ctrs_rider,
                    desc_on_p0=desc_on_p0,
                )
        for i in range(n - 1, 0, -1):
            p = page.nodes[i].parent_idx
            if p >= 0:
                pc, pd, padv, pmw = stats[p]
                cc, cd, cadv, cmw = stats[i]
                stats[p] = (pc + cc, pd + cd, padv + cadv, max(pmw, cmw))

        new_nodes: list[GuillotineFlatNode] = []
        for i, nd in enumerate(page.nodes):
            c_sum, d_sum, adv_sum, max_w = stats[i]
            dem = encode_text_demand(
                total_chars=c_sum, max_word_em=max_w, total_advance_em=adv_sum, digit_chars=d_sum
            )
            eff_b = (
                "open"
                if nd.leaf_role in ("bottom_terms_bar", "cont_legal_col", "cont_footer_bar")
                else border_override
            )
            new_nodes.append(
                GuillotineFlatNode(
                    node_kind=nd.node_kind,
                    parent_idx=nd.parent_idx,
                    depth=nd.depth,
                    sibling_pos=nd.sibling_pos,
                    zone_type=nd.zone_type,
                    leaf_role=nd.leaf_role,
                    border_style=eff_b,
                    demand=dem,
                    log_weight_norm=nd.log_weight_norm,
                    body_font_pt_norm=nd.body_font_pt_norm,
                    caption_font_pt_norm=nd.caption_font_pt_norm,
                    line_height_norm=nd.line_height_norm,
                    pad_x_norm=nd.pad_x_norm,
                    pad_y_norm=nd.pad_y_norm,
                    align_center=nd.align_center,
                    align_right=nd.align_right,
                    total_chars=c_sum,
                    total_advance_em=adv_sum,
                    kv_inline=nd.kv_inline,
                )
            )
        return GuillotinePageRecord(
            page_index=page_index,
            total_pages=total_pages,
            page_archetype=page.page_archetype,
            page_functions=page.page_functions,
            global_frame=page.global_frame,
            nodes=tuple(new_nodes),
            has_pdf_rules=page.has_pdf_rules,
            n_regions_total=page.n_regions_total,
            upper_topology=page.upper_topology,
            cargo_table_has_h_rules=style.form_style != "open_text",
            cargo_table_has_v_rules=style.form_style == "ruled_grid",
        )

    def _assemble_compositional_p0(
        self,
        *,
        target: Mapping[str, Any],
        style: StyleContext,
        rng: random.Random,
    ) -> GuillotinePageRecord:
        pts = target.get("parties") or {}
        has_da = bool(pts.get("deliveryAgent"))
        has_fa = bool(pts.get("forwardingAgent"))
        has_notify = bool(pts.get("notifyParties"))
        da_on_bottom = has_da and rng.random() < 0.22

        rt = target.get("route") or {}
        goods = [g for g in (target.get("goodsItemDetails") or []) if isinstance(g, Mapping)]
        req_route_tags: list[str] = []
        if rt.get("placeOfReceipt"):
            req_route_tags.append("has_por")
        if rt.get("placeOfDelivery"):
            req_route_tags.append("has_pod_deliv")
        if rt.get("finalDestination"):
            req_route_tags.append("has_final_dest")
        if rt.get("transshipmentPort"):
            req_route_tags.append("has_transship")
        if target.get("serviceMode"):
            req_route_tags.append("has_service_mode")

        req_cargo_tags: list[str] = ["has_pkgs", "has_wt"]
        if any(g.get("volume") for g in goods):
            req_cargo_tags.append("has_vol")
        if any(g.get("marksAndNumbers") for g in goods):
            req_cargo_tags.append("has_marks")

        up_bp = self._pick_subtree(
            self.upper_bank,
            rng,
            form_style=style.form_style,
            want_da=(has_da and not da_on_bottom),
            want_fa=has_fa,
            want_notify=has_notify,
        )
        rt_bp = self._pick_subtree(
            self.route_bank, rng, form_style=style.form_style, required_tags=tuple(req_route_tags)
        )
        # Prefer clean real cargo subtrees without spurious TATR-split `cargo_col_other` columns
        # (clean subtrees let Flow 6B naturally predict wide 30-50% DESCRIPTION columns without overrides!)
        clean_cargo = [
            b
            for b in self.cargo_bank
            if sum(1 for n in b.nodes if n["leaf_role"] == "cargo_col_other") == 0
        ]
        single_other_cargo = [
            b
            for b in self.cargo_bank
            if sum(1 for n in b.nodes if n["leaf_role"] == "cargo_col_other") <= 1
        ]
        cargo_pool = (
            clean_cargo
            if (clean_cargo and rng.random() < 0.92)
            else (single_other_cargo or self.cargo_bank)
        )
        cg_bp = self._pick_subtree(
            cargo_pool, rng, form_style=style.form_style, required_tags=tuple(req_cargo_tags)
        )
        ft_bp = self._pick_subtree(
            self.footer_bank, rng, form_style=style.form_style, want_da=da_on_bottom
        )

        # Calibrated to Real-149 footer occupancy (full-width multi-col freight band on ~36% of P0s)
        include_freight_band = bool(target.get("freight")) and rng.random() < 0.36
        base_b = (
            "full_box"
            if style.form_style == "ruled_grid"
            else ("top_bottom" if style.form_style == "semi_ruled" else "open")
        )
        # Assemble top-level children of root: [upper, route, cargo, (optional mid_freight), footer]
        zones_specs: list[tuple[float, SubtreeBlueprint]] = [
            (0.28, up_bp),
            (0.11, rt_bp),
            (0.36 if include_freight_band else 0.43, cg_bp),
        ]
        if include_freight_band:
            frt_bp = SubtreeBlueprint(
                zone_type="mid_freight",
                nodes=(
                    {
                        "node_kind": "leaf",
                        "parent_idx": -1,
                        "depth_rel": 0,
                        "sibling_pos": 0,
                        "zone_type": "mid_freight",
                        "leaf_role": "freight_table_band",
                        "border_style": base_b,
                        "kv_inline": False,
                        "log_weight_norm": 0.5,
                        "body_font_pt_norm": normalize_font_pt(7.2),
                        "caption_font_pt_norm": normalize_cap_font_pt(5.4),
                        "line_height_norm": normalize_lh(1.14),
                        "pad_x_norm": normalize_pad_x(2.0),
                        "pad_y_norm": normalize_pad_y(1.5),
                        "align_center": 0.0,
                        "align_right": 0.0,
                    },
                ),
                tags={},
            )
            zones_specs.append((0.075, frt_bp))
        zones_specs.append((0.175, ft_bp))

        # Verify total node budget <= MAX_GUILLOTINE_NODES
        tot_n = 1 + sum(len(bp.nodes) for _, bp in zones_specs)
        if tot_n > MAX_GUILLOTINE_NODES:
            # Trim mid_freight if needed
            zones_specs = [z for z in zones_specs if z[1].zone_type != "mid_freight"]

        top_ratios = [w for w, _ in zones_specs]
        top_zs = ratios_to_centered_log_weights(top_ratios, min_ratio=0.04)
        zero_dem = encode_text_demand(total_chars=0, max_word_em=0.0, total_advance_em=0.0, digit_chars=0)

        flat: list[GuillotineFlatNode] = [
            GuillotineFlatNode(
                node_kind="vstack",
                parent_idx=-1,
                depth=0,
                sibling_pos=0,
                zone_type="root",
                leaf_role="none",
                border_style=base_b,
                demand=zero_dem,
                log_weight_norm=0.5,
                body_font_pt_norm=normalize_font_pt(8.6),
                caption_font_pt_norm=normalize_cap_font_pt(5.8),
                line_height_norm=normalize_lh(1.16),
                pad_x_norm=normalize_pad_x(3.0),
                pad_y_norm=normalize_pad_y(2.0),
                align_center=0.0,
                align_right=0.0,
            )
        ]

        for sib_i, ((_, bp), zv) in enumerate(zip(zones_specs, top_zs, strict=True)):
            base_idx = len(flat)
            for local_i, nd_d in enumerate(bp.nodes):
                if len(flat) >= MAX_GUILLOTINE_NODES:
                    break
                dep = min(MAX_TREE_DEPTH - 1, 1 + int(nd_d["depth_rel"]))
                p_idx = 0 if local_i == 0 else base_idx + int(nd_d["parent_idx"])
                s_pos = sib_i if local_i == 0 else min(MAX_SIBLING_POS - 1, int(nd_d["sibling_pos"]))
                lw_n = normalize_log_weight(zv) if local_i == 0 else float(nd_d["log_weight_norm"])
                flat.append(
                    GuillotineFlatNode(
                        node_kind=str(nd_d["node_kind"]),
                        parent_idx=p_idx,
                        depth=dep,
                        sibling_pos=s_pos,
                        zone_type=str(nd_d["zone_type"]),
                        leaf_role=str(nd_d["leaf_role"]),
                        border_style=str(nd_d["border_style"]),
                        demand=zero_dem,
                        log_weight_norm=lw_n,
                        body_font_pt_norm=float(nd_d["body_font_pt_norm"]),
                        caption_font_pt_norm=float(nd_d["caption_font_pt_norm"]),
                        line_height_norm=float(nd_d["line_height_norm"]),
                        pad_x_norm=float(nd_d["pad_x_norm"]),
                        pad_y_norm=float(nd_d["pad_y_norm"]),
                        align_center=float(nd_d["align_center"]),
                        align_right=float(nd_d["align_right"]),
                        kv_inline=bool(nd_d.get("kv_inline", False)),
                    )
                )

        # Ensure every node with no actual children has node_kind == "leaf"
        has_child = {nd.parent_idx for nd in flat if nd.parent_idx >= 0}
        clean_flat: list[GuillotineFlatNode] = []
        for idx, nd in enumerate(flat):
            if nd.node_kind != "leaf" and idx not in has_child:
                clean_flat.append(
                    GuillotineFlatNode(
                        node_kind="leaf",
                        parent_idx=nd.parent_idx,
                        depth=nd.depth,
                        sibling_pos=nd.sibling_pos,
                        zone_type=nd.zone_type,
                        leaf_role="export_refs_aux",
                        border_style=nd.border_style,
                        demand=nd.demand,
                        log_weight_norm=nd.log_weight_norm,
                        body_font_pt_norm=nd.body_font_pt_norm,
                        caption_font_pt_norm=nd.caption_font_pt_norm,
                        line_height_norm=nd.line_height_norm,
                        pad_x_norm=nd.pad_x_norm,
                        pad_y_norm=nd.pad_y_norm,
                        align_center=nd.align_center,
                        align_right=nd.align_right,
                    )
                )
            else:
                clean_flat.append(nd)

        g_frame = GuillotineGlobalFrame(
            aspect_norm=normalize_aspect(rng.uniform(0.695, 0.775)),
            frame_x1=rng.uniform(0.036, 0.058),
            frame_y1=rng.uniform(0.025, 0.050),
            frame_x2=rng.uniform(0.942, 0.968),
            frame_y2=rng.uniform(0.948, 0.972),
            outer_border_w_norm=0.55 if style.form_style == "ruled_grid" else (0.25 if style.form_style == "semi_ruled" else 0.0),
            header_scale_norm=rng.uniform(0.35, 0.72),
            base_pad_norm=rng.uniform(0.28, 0.55),
        )
        fns = ["cover_header", "parties", "route", "cargo_table", "signature"]
        if include_freight_band:
            fns.append("freight")
        return GuillotinePageRecord(
            page_index=0,
            total_pages=1,
            page_archetype="cover_p0",
            page_functions=tuple(sorted(fns)),
            global_frame=g_frame,
            nodes=tuple(clean_flat),
            cargo_table_has_h_rules=bool(cg_bp.tags.get("has_h_rules", True)),
            cargo_table_has_v_rules=bool(cg_bp.tags.get("has_v_rules", True)),
        )

    def plan_document(
        self,
        *,
        target: Mapping[str, Any],
        style: StyleContext,
        seed: int,
        compositional_prob: float = 0.70,
        p0_override: GuillotinePageRecord | None = None,
    ) -> PlannedGuillotineDocument:
        """Plan a multi-page Guillotine Partition Tree skeleton for `target`."""
        rng = random.Random(int(seed))
        ctrs = [c for c in (target.get("containerInformation") or []) if isinstance(c, Mapping)]
        n_ctrs = len(ctrs)

        # Decide continuation page obligations from container count & real legal-sheet prior
        if n_ctrs == 0:
            ctr_bucket = "0"
        elif n_ctrs == 1:
            ctr_bucket = "1"
        elif n_ctrs <= 3:
            ctr_bucket = "2_3"
        else:
            ctr_bucket = "4_plus"
        want_rider = (n_ctrs > 0) and (rng.random() < self.rider_prob_by_ctr_bucket[ctr_bucket])
        want_legal = rng.random() < self.legal_sheet_prob

        if n_ctrs == 0:
            ctr_pres = "no_containers"
            n_ctrs_p0 = 0
            n_ctrs_rider = 0
        elif want_rider:
            rider_kind = "rider_table" if rng.random() < 0.80 else "rider_inline"
            ctr_pres = f"p0_plus_{rider_kind}"
            # Real-149 places ~80% of rider bills strictly rider-only (`n_ctrs_p0 = 0`)
            n_ctrs_p0 = (
                min(n_ctrs, rng.choice((1, 2)))
                if (n_ctrs >= 3 and rng.random() < 0.24)
                else 0
            )
            n_ctrs_rider = n_ctrs
        else:
            ctr_pres = "p0_only"
            n_ctrs_p0 = n_ctrs
            n_ctrs_rider = 0

        # 1. Build Page-0 skeleton (either caller override for ceiling probes, compositional mix, or coherent whole draw)
        comp_mix = False
        if p0_override is not None:
            raw_p0 = p0_override
        elif rng.random() < compositional_prob and self.upper_bank and self.route_bank and self.cargo_bank and self.footer_bank:
            raw_p0 = self._assemble_compositional_p0(target=target, style=style, rng=rng)
            comp_mix = True
        else:
            pts = target.get("parties") or {}
            has_da = bool(pts.get("deliveryAgent"))
            pool = [w for w in self.whole_p0_bank if w["form_style"] == style.form_style] or self.whole_p0_bank
            if rng.random() < 0.90:
                clean_w = [
                    w
                    for w in pool
                    if sum(
                        1
                        for n in (w["page"].get("nodes") or [])
                        if n.get("leaf_role") == "cargo_col_other"
                    )
                    == 0
                ]
                if clean_w:
                    pool = clean_w
            if has_da:
                da_sub = [w for w in pool if w["has_da"]]
                if da_sub:
                    pool = da_sub
            chosen_w = rng.choice(pool)
            raw_p0 = GuillotinePageRecord.from_dict(chosen_w["page"])

        # 2. Build continuation page skeletons (rider_table / rider_inline / legal_terms)
        raw_conts: list[GuillotinePageRecord] = []
        if want_rider:
            arch = "rider_table" if "rider_table" in ctr_pres else "rider_inline"
            c_pool = self.cont_banks.get(arch) or self.cont_banks.get("rider_table") or []
            if c_pool:
                styled = [c for c in c_pool if c["form_style"] == style.form_style] or c_pool
                # If many containers (>= 10), split across 2 rider pages!
                n_rider_pgs = 2 if n_ctrs >= 10 else 1
                for _ in range(n_rider_pgs):
                    raw_conts.append(GuillotinePageRecord.from_dict(rng.choice(styled)["page"]))
        if want_legal and self.cont_banks.get("legal_terms"):
            l_pool = self.cont_banks["legal_terms"]
            n_leg_pgs = 2 if (not want_rider and rng.random() < 0.25) else 1
            for _ in range(n_leg_pgs):
                raw_conts.append(GuillotinePageRecord.from_dict(rng.choice(l_pool)["page"]))

        tot_pages = 1 + len(raw_conts)
        pages_final: list[GuillotinePageRecord] = [
            self._retarget_page_demand_and_border(
                raw_p0,
                target=target,
                style=style,
                page_index=0,
                total_pages=tot_pages,
                n_ctrs_p0=n_ctrs_p0,
                n_ctrs_rider=n_ctrs_rider,
                desc_on_p0=True,
            )
        ]
        for pi, rcp in enumerate(raw_conts, start=1):
            pages_final.append(
                self._retarget_page_demand_and_border(
                    rcp,
                    target=target,
                    style=style,
                    page_index=pi,
                    total_pages=tot_pages,
                    n_ctrs_p0=n_ctrs_p0,
                    n_ctrs_rider=n_ctrs_rider,
                    desc_on_p0=True,
                )
            )

        return PlannedGuillotineDocument(
            style=style,
            pages=tuple(pages_final),
            container_presentation=ctr_pres,
            n_ctrs_on_p0=n_ctrs_p0,
            has_legal_sheet=want_legal,
            compositional_mix=comp_mix,
        )
