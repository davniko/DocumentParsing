"""Schema, coordinate quantization (HL-Gauss), leaf-grouped ordering, and inventory contract for ClerkGPT.

Provides strict train/inference parity between:
  - Training examples compiled from our `1,468` leak-free real B/Ls (`clerk_atom_sequences_train.jsonl`
    joined with Flow v6.1 `GuillotineDocumentRecord` blank forms — 100% PII-free).
  - Inference inputs built from a synthetic R35 `target` dict + `DocSurfaceProfile` + Flow v6.1 blank form.
"""

from __future__ import annotations

import collections
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from document_ocr.synthesis.flow_v6.clerk_atom_extractor import (
    AUX_FILLER_SUBTYPES,
    FONT_ROLE_NAMES,
    STATIC_FORM_SUBTYPES,
)
from document_ocr.synthesis.flow_v6.guillotine_schema import (
    LEAF_ROLE_INDEX,
    ZONE_TYPE_INDEX,
    GuillotinePageRecord,
    resolve_flat_tree_boxes,
)
from document_ocr.synthesis.flow_v6.schema import StyleContext
from document_ocr.synthesis.flow_v6.surface_profile import DocSurfaceProfile

PAGE_ARCHETYPE_NAMES: tuple[str, ...] = (
    "cover_p0",
    "rider_table",
    "rider_inline",
    "legal_terms",
    "mixed_continuation",
)
PAGE_ARCHETYPE_INDEX: dict[str, int] = {k: i for i, k in enumerate(PAGE_ARCHETYPE_NAMES)}

# ---------------------------------------------------------------------------
# Canonical Vocabularies
# ---------------------------------------------------------------------------

EVENT_LAYERS: tuple[str, ...] = (
    "PAD",
    "BOS",
    "BLANK_FORM_STATIC",
    "GROUNDED_TARGET_ATOM",
    "CLERK_AUXILIARY_TYPED",
    "END_GROUP",
    "EOS",
)
EVENT_LAYER_TO_ID: dict[str, int] = {k: i for i, k in enumerate(EVENT_LAYERS)}

# All canonical semantic target atom types (covering all 51 observed + R35 superset)
ATOM_TYPES: tuple[str, ...] = (
    "none",
    "doc_type",
    "negotiability",
    "bl_number",
    "booking_no",
    "alt_doc_ref",
    "num_originals",
    "issue_date",
    "sob_date",
    "issue_place",
    "shipper_name",
    "shipper_addr",
    "shipper_id",
    "shipper_contact",
    "consignee_name",
    "consignee_addr",
    "consignee_id",
    "consignee_contact",
    "notify_name",
    "notify_addr",
    "notify_id",
    "notify_contact",
    "notify_same_as",
    "delivery_agent_name",
    "delivery_agent_addr",
    "delivery_agent_id",
    "delivery_agent_contact",
    "forwarding_agent_name",
    "forwarding_agent_addr",
    "forwarding_agent_id",
    "forwarding_agent_contact",
    "consolidator_name",
    "consolidator_addr",
    "consolidator_id",
    "consolidator_contact",
    "carrier_name",
    "carrier_addr",
    "carrier_contact",
    "party_other",
    "vessel_name",
    "voyage_no",
    "vessel_imo",
    "place_receipt",
    "port_loading",
    "port_discharge",
    "place_delivery",
    "transshipment",
    "route_other",
    "service_mode",
    "freight_terms",
    "freight_place",
    "ctr_id",
    "ctr_size_type",
    "ctr_seal",
    "ctr_temp",
    "ctr_vgm",
    "ctr_alloc",
    "goods_desc",
    "goods_hs",
    "goods_marks",
    "goods_pkgs",
    "goods_gross_wt",
    "goods_net_wt",
    "goods_vol",
    "goods_dg",
    "goods_handling",
    "goods_origin",
    "target_other",
)
ATOM_TYPE_TO_ID: dict[str, int] = {k: i for i, k in enumerate(ATOM_TYPES)}

NON_TARGET_SUBTYPES: tuple[str, ...] = (
    "none",
    *STATIC_FORM_SUBTYPES,
    *AUX_FILLER_SUBTYPES,
)
NON_TARGET_SUBTYPE_TO_ID: dict[str, int] = {k: i for i, k in enumerate(NON_TARGET_SUBTYPES)}

FONT_ROLE_TO_ID: dict[str, int] = {k: i for i, k in enumerate(FONT_ROLE_NAMES)}
ALIGN_NAMES: tuple[str, ...] = ("left", "center", "right")
ALIGN_TO_ID: dict[str, int] = {k: i for i, k in enumerate(ALIGN_NAMES)}

GROUP_KINDS: tuple[str, ...] = (
    "leaf",
    "cargo_canvas",
    "rider_canvas",
    "page_margin",
)
GROUP_KIND_TO_ID: dict[str, int] = {k: i for i, k in enumerate(GROUP_KINDS)}

# 16 log-spaced character length bins covering 1..140 chars
CHARS_BIN_CENTERS: tuple[int, ...] = (
    2, 4, 6, 9, 12, 16, 21, 27, 34, 42, 52, 64, 78, 94, 112, 136,
)
N_CHARS_BINS: int = len(CHARS_BIN_CENTERS)

MAX_INSTANCE_IDX: int = 31
MAX_FORM_LEAVES: int = 40
MAX_GROUPS: int = 36
MAX_INVENTORY_SLOTS: int = 96
MAX_SEQ_LEN: int = 248

# ---------------------------------------------------------------------------
# High-Resolution Coordinate Bins (512 for x1/y1/w; 256 focused for h!)
# ---------------------------------------------------------------------------

N_XYW_BINS: int = 512
N_H_BINS: int = 256


def _build_h_bin_centers() -> np.ndarray:
    """Piecewise-focused 256-bin grid for OCR box height `h`:
      - Bins   0..199 (200 bins): linear over [0.0020, 0.0220] -> 0.00010/bin (~0.23px at 200 DPI!)
      - Bins 200..239 ( 40 bins): linear over (0.0220, 0.0620] -> 0.00100/bin (logos / stamps)
      - Bins 240..255 ( 16 bins): log-spaced over (0.0620, 0.4500] (vertical rotated banners)
    """
    b0 = np.linspace(0.0020, 0.0220, 200, dtype=np.float64)
    b1 = np.linspace(0.0230, 0.0620, 40, dtype=np.float64)
    b2 = np.geomspace(0.0680, 0.4500, 16, dtype=np.float64)
    return np.concatenate([b0, b1, b2])


H_BIN_CENTERS: np.ndarray = _build_h_bin_centers()
XYW_BIN_CENTERS: np.ndarray = np.linspace(0.0, 1.0, N_XYW_BINS, dtype=np.float64)


def encode_xyw_bin(val: float) -> int:
    v = max(0.0, min(1.0, float(val)))
    return round(v * (N_XYW_BINS - 1))


def decode_xyw_bin(bin_idx: int) -> float:
    b = max(0, min(N_XYW_BINS - 1, int(bin_idx)))
    return float(XYW_BIN_CENTERS[b])


def encode_h_bin(h_val: float) -> int:
    v = max(0.0015, min(0.45, float(h_val)))
    idx = int(np.searchsorted(H_BIN_CENTERS, v))
    if idx <= 0:
        return 0
    if idx >= N_H_BINS:
        return N_H_BINS - 1
    if abs(H_BIN_CENTERS[idx] - v) < abs(H_BIN_CENTERS[idx - 1] - v):
        return idx
    return idx - 1


def decode_h_bin(bin_idx: int) -> float:
    b = max(0, min(N_H_BINS - 1, int(bin_idx)))
    return float(H_BIN_CENTERS[b])


def encode_chars_bin(chars: int) -> int:
    c = max(1, int(chars))
    best_i = 0
    best_d = abs(CHARS_BIN_CENTERS[0] - c)
    for i, ctr in enumerate(CHARS_BIN_CENTERS[1:], start=1):
        d = abs(ctr - c)
        if d < best_d:
            best_d = d
            best_i = i
    return best_i


def decode_chars_bin(bin_idx: int) -> int:
    b = max(0, min(N_CHARS_BINS - 1, int(bin_idx)))
    return int(CHARS_BIN_CENTERS[b])


# ---------------------------------------------------------------------------
# Empirically Calibrated Zone-Eligibility Rules (LayoutFormer++ Constrained Decoding)
# ---------------------------------------------------------------------------

# Maps each canonical atom type to the set of Form Group roles/kinds where it may legitimately appear.
# `"cargo_canvas"` and `"rider_canvas"` match the unified canvas groups; other strings match `leaf_role`.
ELIGIBLE_GROUP_TAGS_BY_ATOM: dict[str, tuple[str, ...]] = {
    "bl_number": ("bl_number", "header_banner", "booking_export_ref", "export_refs_aux", "cont_header_banner"),
    "booking_no": ("booking_export_ref", "bl_number", "export_refs_aux"),
    "alt_doc_ref": ("bl_number", "booking_export_ref", "export_refs_aux"),
    "doc_type": ("header_banner", "bl_number", "witness_legal_footer"),
    "negotiability": ("header_banner", "consignee", "witness_legal_footer"),
    "carrier_name": ("header_banner", "signature_stamp", "cont_header_banner", "witness_legal_footer"),
    "carrier_addr": ("header_banner", "signature_stamp", "witness_legal_footer"),
    "carrier_contact": ("header_banner", "signature_stamp", "carrier_notice_aux"),
    "shipper_name": ("shipper",),
    "shipper_addr": ("shipper",),
    "shipper_contact": ("shipper",),
    "shipper_id": ("shipper",),
    "consignee_name": ("consignee",),
    "consignee_addr": ("consignee",),
    "consignee_contact": ("consignee",),
    "consignee_id": ("consignee",),
    "notify_name": ("notify",),
    "notify_addr": ("notify",),
    "notify_contact": ("notify",),
    "notify_id": ("notify",),
    "notify_same_as": ("notify",),
    "delivery_agent_name": ("delivery_agent", "carrier_notice_aux", "witness_legal_footer"),
    "delivery_agent_addr": ("delivery_agent", "carrier_notice_aux", "witness_legal_footer"),
    "delivery_agent_contact": ("delivery_agent", "carrier_notice_aux", "witness_legal_footer"),
    "delivery_agent_id": ("delivery_agent", "carrier_notice_aux", "witness_legal_footer"),
    "forwarding_agent_name": ("forwarding_agent", "export_refs_aux", "carrier_notice_aux"),
    "forwarding_agent_addr": ("forwarding_agent", "export_refs_aux", "carrier_notice_aux"),
    "forwarding_agent_contact": ("forwarding_agent", "export_refs_aux", "carrier_notice_aux"),
    "forwarding_agent_id": ("forwarding_agent", "export_refs_aux", "carrier_notice_aux"),
    "consolidator_name": ("consolidator", "export_refs_aux", "carrier_notice_aux"),
    "consolidator_addr": ("consolidator", "export_refs_aux", "carrier_notice_aux"),
    "consolidator_contact": ("consolidator", "export_refs_aux", "carrier_notice_aux"),
    "consolidator_id": ("consolidator", "export_refs_aux", "carrier_notice_aux"),
    "vessel_name": ("vessel_voyage", "port_of_loading"),
    "voyage_no": ("vessel_voyage", "port_of_loading"),
    "vessel_imo": ("vessel_voyage", "port_of_loading"),
    "place_receipt": ("place_of_receipt", "pre_carriage", "port_of_loading"),
    "port_loading": ("port_of_loading", "vessel_voyage"),
    "port_discharge": ("port_of_discharge", "place_of_delivery"),
    "place_delivery": ("place_of_delivery", "port_of_discharge"),
    "transshipment": ("port_of_discharge", "place_of_delivery"),
    "service_mode": ("service_mode_aux", "vessel_voyage", "cargo_canvas"),
    "freight_terms": ("cargo_canvas", "freight_table_band", "freight_terms_cell", "freight_payable_at", "signature_stamp"),
    "freight_place": ("freight_payable_at", "freight_table_band", "signature_stamp"),
    "issue_place": ("place_of_issue", "place_and_date_combined", "signature_stamp", "witness_legal_footer"),
    "issue_date": ("date_of_issue", "place_and_date_combined", "signature_stamp", "witness_legal_footer"),
    "sob_date": ("cargo_canvas", "shipped_on_board", "place_and_date_combined", "signature_stamp"),
    "num_originals": ("num_originals", "place_and_date_combined", "witness_legal_footer", "signature_stamp"),
    "ctr_id": ("cargo_canvas", "rider_canvas"),
    "ctr_size_type": ("cargo_canvas", "rider_canvas"),
    "ctr_seal": ("cargo_canvas", "rider_canvas"),
    "ctr_temp": ("cargo_canvas", "rider_canvas"),
    "ctr_vgm": ("cargo_canvas", "rider_canvas"),
    "ctr_alloc": ("cargo_canvas", "rider_canvas"),
    "goods_desc": ("cargo_canvas", "rider_canvas"),
    "goods_hs": ("cargo_canvas", "rider_canvas"),
    "goods_marks": ("cargo_canvas",),
    "goods_pkgs": ("cargo_canvas", "cargo_totals_bar", "rider_canvas"),
    "goods_gross_wt": ("cargo_canvas", "cargo_totals_bar", "rider_canvas"),
    "goods_net_wt": ("cargo_canvas",),
    "goods_vol": ("cargo_canvas", "cargo_totals_bar", "rider_canvas"),
    "goods_dg": ("cargo_canvas",),
    "goods_handling": ("cargo_canvas",),
    "goods_origin": ("cargo_canvas",),
}

# Atoms allowed to wrap across multiple consecutive lines within a group
MULTILINE_ATOM_TYPES: frozenset[str] = frozenset(
    {
        "shipper_addr",
        "consignee_addr",
        "notify_addr",
        "delivery_agent_addr",
        "forwarding_agent_addr",
        "consolidator_addr",
        "carrier_addr",
        "goods_desc",
        "goods_marks",
        "goods_dg",
        "goods_handling",
        "shipper_name",
        "consignee_name",
        "notify_name",
        "delivery_agent_name",
        "forwarding_agent_name",
        "consolidator_name",
    }
)


# ---------------------------------------------------------------------------
# Deterministic Form Groups & Inventory Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FormGroupSpec:
    """One deterministic Clerk generation group derived from a Flow v6.1 Blank Form."""

    group_idx: int
    group_kind: str  # "leaf" | "cargo_canvas" | "rider_canvas" | "page_margin"
    tag: str  # leaf_role for "leaf", or group_kind for unified canvases
    zone_type: str
    leaf_role: str
    box: tuple[float, float, float, float]
    member_leaf_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class InventorySlot:
    """One Shipment Inventory fact atom (shared identically between training and inference)."""

    slot_idx: int
    atom_type: str
    instance_idx: int
    total_chars: int
    digit_frac: float
    est_width_norm: float
    est_lines: int
    required: bool = True
    display_text: str = ""  # Populated at synthetic inference for Stage 3 verbatim injection!


def build_deterministic_form_groups(pg: GuillotinePageRecord) -> tuple[list[FormGroupSpec], dict[int, int]]:
    """Build deterministic Leaf-Grouped + Unified-Cargo groups from a Flow v6.1 page.

    Returns `(groups, leaf_index_to_group_idx)`.
    - Non-cargo leaves become individual groups sorted by `(round(y1 * 12), x1)`.
    - All `cargo` leaves on Page 0 merge into ONE unified `cargo_canvas` group.
    - All `cont_body` leaves on rider continuation pages merge into ONE unified `rider_canvas` group.
    - A final `page_margin` group `[0, 0, 1, 1]` catches out-of-frame rotated margins/stamps.
    """
    resolved = resolve_flat_tree_boxes(pg.global_frame, pg.nodes)
    cargo_leaves: list[tuple[int, tuple[float, float, float, float]]] = []
    rider_leaves: list[tuple[int, tuple[float, float, float, float]]] = []
    single_leaves: list[tuple[int, str, str, tuple[float, float, float, float]]] = []

    is_rider_pg = pg.page_index > 0 and pg.page_archetype in ("rider_table", "rider_inline", "mixed_cont")
    for ni, nd in enumerate(pg.nodes):
        if nd.node_kind != "leaf":
            continue
        bx = resolved[ni]
        if pg.page_index == 0 and nd.zone_type == "cargo" and nd.leaf_role.startswith("cargo_col_"):
            cargo_leaves.append((ni, bx))
        elif is_rider_pg and (nd.zone_type == "cont_body" or nd.leaf_role in ("cont_rider_inline", "cargo_col_description")):
            rider_leaves.append((ni, bx))
        else:
            single_leaves.append((ni, nd.zone_type, nd.leaf_role, bx))

    raw_groups: list[tuple[str, str, str, str, tuple[float, float, float, float], tuple[int, ...]]] = []
    for ni, zt, lr, bx in single_leaves:
        raw_groups.append(("leaf", lr, zt, lr, bx, (ni,)))

    if cargo_leaves:
        ux1 = min(b[0] for _, b in cargo_leaves)
        uy1 = min(b[1] for _, b in cargo_leaves)
        ux2 = max(b[2] for _, b in cargo_leaves)
        uy2 = max(b[3] for _, b in cargo_leaves)
        raw_groups.append(
            ("cargo_canvas", "cargo_canvas", "cargo", "cargo_col_description", (ux1, uy1, ux2, uy2), tuple(ni for ni, _ in cargo_leaves))
        )

    if rider_leaves:
        ux1 = min(b[0] for _, b in rider_leaves)
        uy1 = min(b[1] for _, b in rider_leaves)
        ux2 = max(b[2] for _, b in rider_leaves)
        uy2 = max(b[3] for _, b in rider_leaves)
        raw_groups.append(
            ("rider_canvas", "rider_canvas", "cont_body", "cont_rider_inline", (ux1, uy1, ux2, uy2), tuple(ni for ni, _ in rider_leaves))
        )

    # Sort deterministically top-to-bottom, left-to-right!
    raw_groups.sort(key=lambda g: (round(g[4][1] * 12), round(g[4][0] * 24), g[1]))
    # Reserve final group for out-of-frame rotated margins / stamps
    raw_groups = raw_groups[: MAX_GROUPS - 1]
    raw_groups.append(("page_margin", "page_margin", "unknown", "none", (0.0, 0.0, 1.0, 1.0), (-1,)))

    groups: list[FormGroupSpec] = []
    leaf_to_grp: dict[int, int] = {}
    for gi, (gk, tag, zt, lr, bx, members) in enumerate(raw_groups):
        groups.append(
            FormGroupSpec(
                group_idx=gi,
                group_kind=gk,
                tag=tag,
                zone_type=zt,
                leaf_role=lr,
                box=bx,
                member_leaf_indices=members,
            )
        )
        for m_li in members:
            leaf_to_grp[m_li] = gi
    return groups, leaf_to_grp


def estimate_width_and_lines(chars: int, atom_type: str) -> tuple[float, int]:
    """Estimate normalized horizontal width (at ~8.8pt on A4) and wrapped line count."""
    # ~102 monospace/sans chars across full 210mm width at 8.8pt -> ~0.0085 page width per char
    est_w = min(0.92, max(0.02, chars * 0.0085))
    if atom_type in MULTILINE_ATOM_TYPES:
        line_cap = 38 if atom_type.endswith("_addr") else (42 if atom_type == "goods_desc" else 34)
        est_lines = max(1, min(6, math.ceil(max(1, chars) / line_cap)))
    else:
        est_lines = 1
    return round(est_w, 4), est_lines


def eligible_group_indices_for_atom(
    atom_type: str,
    groups: list[FormGroupSpec],
) -> list[int]:
    """Return sorted group indices eligible to hold `atom_type` on this form page."""
    allowed_tags = set(ELIGIBLE_GROUP_TAGS_BY_ATOM.get(atom_type, ("cargo_canvas", "rider_canvas")))
    hits = [g.group_idx for g in groups if g.tag in allowed_tags or g.group_kind in allowed_tags]
    if hits:
        return hits
    # Graceful fallback to cargo/rider canvas if Flow tree omitted every specialized box for this atom
    fallback = [g.group_idx for g in groups if g.group_kind in ("cargo_canvas", "rider_canvas")]
    if fallback:
        return fallback
    return [g.group_idx for g in groups if g.group_kind != "page_margin"] or [0]


def build_inventory_from_real_events(events: list[Mapping[str, Any]]) -> tuple[list[InventorySlot], dict[tuple[str, int], int]]:
    """Build Shipment Inventory slots from a real page's `GROUNDED_TARGET_ATOM` events (for training)."""
    agg_chars: dict[tuple[str, int], int] = collections.Counter()
    agg_digits: dict[tuple[str, int], int] = collections.Counter()
    agg_lines: dict[tuple[str, int], int] = collections.Counter()

    for ev in events:
        if ev.get("layer") != "GROUNDED_TARGET_ATOM":
            continue
        pairs = ev.get("atom_instances") or [[a, 0] for a in (ev.get("atoms") or [])]
        n_p = max(1, len(pairs))
        ch_share = max(2, round(int(ev.get("chars") or 8) / n_p))
        dg_share = round(int(ev.get("digits") or 0) / n_p)
        for raw_a, raw_i in pairs:
            key = (str(raw_a), min(MAX_INSTANCE_IDX, max(0, int(raw_i))))
            agg_chars[key] += ch_share
            agg_digits[key] += dg_share
            agg_lines[key] += 1

    slots: list[InventorySlot] = []
    key_to_slot: dict[tuple[str, int], int] = {}
    # Deterministic canonical order by (atom_type_id, instance_idx)
    sorted_keys = sorted(agg_chars.keys(), key=lambda kv: (ATOM_TYPE_TO_ID.get(kv[0], 999), kv[1]))
    for key in sorted_keys[:MAX_INVENTORY_SLOTS]:
        atom_t, inst_i = key
        tot_c = max(1, agg_chars[key])
        d_frac = min(1.0, agg_digits[key] / tot_c)
        est_w, _ = estimate_width_and_lines(tot_c, atom_t)
        est_l = max(1, min(8, agg_lines[key]))
        si = len(slots)
        key_to_slot[key] = si
        slots.append(
            InventorySlot(
                slot_idx=si,
                atom_type=atom_t if atom_t in ATOM_TYPE_TO_ID else "target_other",
                instance_idx=inst_i,
                total_chars=tot_c,
                digit_frac=round(d_frac, 4),
                est_width_norm=est_w,
                est_lines=est_l,
                required=True,
                display_text="",
            )
        )
    return slots, key_to_slot


def _add_inv(
    slots: list[InventorySlot],
    atom_type: str,
    text: str,
    *,
    instance_idx: int = 0,
    required: bool = True,
) -> None:
    s = str(text or "").strip()
    if not s or len(slots) >= MAX_INVENTORY_SLOTS:
        return
    tot_c = len(s)
    dg = sum(ch.isdigit() for ch in s)
    est_w, est_l = estimate_width_and_lines(tot_c, atom_type)
    slots.append(
        InventorySlot(
            slot_idx=len(slots),
            atom_type=atom_type if atom_type in ATOM_TYPE_TO_ID else "target_other",
            instance_idx=min(MAX_INSTANCE_IDX, max(0, int(instance_idx))),
            total_chars=tot_c,
            digit_frac=round(dg / max(1, tot_c), 4),
            est_width_norm=est_w,
            est_lines=est_l,
            required=required,
            display_text=s,
        )
    )


def build_inventory_from_r35_target(
    *,
    target: Mapping[str, Any],
    surf: DocSurfaceProfile,
    page_index: int,
    page_archetype: str,
    page_ctrs: list[Mapping[str, Any]],
    date_fmt_fn: Any,
    rng: Any,
) -> list[InventorySlot]:
    """Build exact-parity Shipment Inventory slots from a synthetic R35 target dict for Stage 2/3."""
    from document_ocr.synthesis.direct_layout.html_realizer import V30_DG_HC_MAP

    slots: list[InventorySlot] = []
    pts = target.get("parties") or {}
    tr = target.get("transport") or {}
    rt = target.get("route") or {}
    fr = target.get("freight") or {}
    goods = [g for g in (target.get("goodsItemDetails") or []) if isinstance(g, Mapping)]
    neg_raw = str(target.get("negotiability") or "non_negotiable")

    # Continuation pages carry B/L header + carrier + assigned rider containers
    if page_index > 0:
        if target.get("billOfLadingNumber"):
            _add_inv(slots, "bl_number", str(target["billOfLadingNumber"]), required=True)
        if tr.get("carrierName"):
            _add_inv(slots, "carrier_name", str(tr["carrierName"]), required=False)
        if page_archetype in ("rider_table", "rider_inline", "mixed_cont"):
            split_qty: dict[str, int] = {}
            for g in goods:
                for sp in g.get("splitGoodsPlacement") or []:
                    if isinstance(sp, Mapping) and sp.get("equipmentIdentifier") and sp.get("packageQuantity") is not None:
                        split_qty[str(sp["equipmentIdentifier"]).strip()] = int(sp["packageQuantity"])
            prim_pkg = (
                goods[0]["numberAndTypeOfPackages"][0]
                if (goods and goods[0].get("numberAndTypeOfPackages"))
                else {"packageFamily": "PACKAGE"}
            )
            for ci, c in enumerate(page_ctrs):
                eid = str(c.get("equipmentIdentifier") or "").strip()
                if eid:
                    _add_inv(slots, "ctr_id", eid, instance_idx=ci, required=True)
                sz = surf.format_eq_size_type(c, on_rider=True)
                if sz:
                    _add_inv(slots, "ctr_size_type", sz, instance_idx=ci, required=True)
                for sl in c.get("seals") or []:
                    if isinstance(sl, Mapping) and sl.get("sealNumber"):
                        s_txt = surf.format_seal_plain(sl, on_rider=True)
                        _add_inv(slots, "ctr_seal", s_txt, instance_idx=ci, required=True)
                if eid in split_qty:
                    _add_inv(
                        slots,
                        "ctr_alloc",
                        surf.format_package_surface({**prim_pkg, "packageQuantity": split_qty[eid]}),
                        instance_idx=ci,
                        required=True,
                    )
                if c.get("verifiedGrossMass"):
                    _add_inv(slots, "ctr_vgm", f"VGM: {surf.format_measure(c['verifiedGrossMass'])}", instance_idx=ci, required=True)
                ts = c.get("temperatureSetpoint")
                if isinstance(ts, Mapping) and ts.get("value") is not None:
                    tu = "°C" if str(ts.get("unit") or "C").lower().startswith("c") else "°F"
                    _add_inv(slots, "ctr_temp", f"{ts['value']} {tu}", instance_idx=ci, required=True)
        return slots

    # ---- Page 0 Full R35 Target Inventory ----
    if target.get("billOfLadingNumber"):
        _add_inv(slots, "bl_number", str(target["billOfLadingNumber"]), required=True)
    if target.get("bookingNumber"):
        _add_inv(slots, "booking_no", str(target["bookingNumber"]), required=True)
    for k_alt, pfx in (("documentNumber", "DOC: "), ("masterBillOfLadingNumber", "MBL: "), ("originalBillOfLadingNumber", "OBL: ")):
        if target.get(k_alt):
            _add_inv(slots, "alt_doc_ref", f"{pfx}{target[k_alt]}", required=True)
    if tr.get("carrierName"):
        cc = str(tr.get("carrierCode") or "").strip()
        cn_txt = f"{tr['carrierName']} ({cc})" if cc else str(tr["carrierName"])
        _add_inv(slots, "carrier_name", cn_txt, required=True)

    # Parties (strictly obeying R35 negotiability & empty-notify fidelity!)
    def _emit_party(role_pfx: str, party: Any, inst_i: int = 0, *, is_consignee: bool = False) -> None:
        has_p = isinstance(party, Mapping) and bool(party)
        if is_consignee and neg_raw == "negotiable":
            nm = str(party.get("name") or "").strip() if has_p else ""
            if not nm:
                _add_inv(slots, "consignee_name", "TO ORDER", instance_idx=inst_i, required=True)
                return
            if "ORDER" not in nm.upper():
                pref = rng.choice(("TO ORDER OF", "TO THE ORDER OF"))
                _add_inv(slots, "consignee_name", f"{pref} {nm}", instance_idx=inst_i, required=True)
            else:
                _add_inv(slots, "consignee_name", nm, instance_idx=inst_i, required=True)
        elif has_p and party.get("name"):
            _add_inv(slots, f"{role_pfx}_name", str(party["name"]), instance_idx=inst_i, required=True)
        if not has_p:
            return
        if party.get("addressLine"):
            _add_inv(slots, f"{role_pfx}_addr", str(party["addressLine"]), instance_idx=inst_i, required=True)
        pc = str(party.get("country") or "")
        for ip, pid in enumerate(party.get("partyIdentifiers") or []):
            if isinstance(pid, Mapping) and pid.get("value"):
                fmt_id = surf.format_party_id_line(pid, pc, "", role_key=role_pfx) if pid.get("identifierType") else f"ID: {pid['value']}"
                _add_inv(slots, f"{role_pfx}_id", fmt_id, instance_idx=inst_i + ip, required=True)
        cd = party.get("contactDetails")
        if isinstance(cd, Mapping):
            tel_lbl = surf.tel_label_for_party(role_pfx)
            c_bits: list[str] = []
            if cd.get("contactName"):
                c_bits.append(f"{surf.doc_attn_lbl} {cd['contactName']}")
            for ph in cd.get("phoneNumbers") or []:
                c_bits.append(f"{tel_lbl} {ph}")
            for em in cd.get("emailAddresses") or []:
                c_bits.append(f"{surf.doc_email_lbl} {em}")
            for wb in cd.get("websiteUrls") or []:
                c_bits.append(str(wb))
            for ic, cb in enumerate(c_bits):
                _add_inv(slots, f"{role_pfx}_contact", cb, instance_idx=inst_i + ic, required=True)

    _emit_party("shipper", pts.get("shipper"))
    _emit_party("consignee", pts.get("consignee"), is_consignee=True)
    for ni, np_item in enumerate(pts.get("notifyParties") or []):
        if isinstance(np_item, Mapping):
            if np_item.get("sameAs") and not np_item.get("name"):
                _add_inv(slots, "notify_same_as", "SAME AS CONSIGNEE", instance_idx=ni, required=True)
            else:
                _emit_party("notify", np_item, inst_i=ni)
    if pts.get("deliveryAgent"):
        _emit_party("delivery_agent", pts["deliveryAgent"])
    if pts.get("forwardingAgent"):
        _emit_party("forwarding_agent", pts["forwardingAgent"])
    if pts.get("consolidator"):
        _emit_party("consolidator", pts["consolidator"])

    # Transport & Route
    if tr.get("vesselName"):
        _add_inv(slots, "vessel_name", str(tr["vesselName"]), required=True)
    if tr.get("voyageNumber"):
        _add_inv(slots, "voyage_no", str(tr["voyageNumber"]), required=True)
    if tr.get("vesselImoNumber"):
        _add_inv(slots, "vessel_imo", f"IMO {tr['vesselImoNumber']}", required=True)
    for rk, at_k in (
        ("placeOfReceipt", "place_receipt"),
        ("portOfLoading", "port_loading"),
        ("portOfDischarge", "port_discharge"),
        ("placeOfDelivery", "place_delivery"),
        ("finalDestination", "place_delivery"),
        ("transshipmentPort", "transshipment"),
    ):
        loc = rt.get(rk)
        if loc:
            val_l = surf.format_location(loc)
            if val_l:
                _add_inv(slots, at_k, val_l, instance_idx=(1 if rk == "finalDestination" else 0), required=True)

    sm = target.get("serviceMode")
    if isinstance(sm, Mapping):
        lm = str(sm.get("loadMode") or "")
        lm_s = "FCL/FCL" if lm == "FULL_CONTAINER_LOAD" else ("LCL/LCL" if lm == "LESS_THAN_CONTAINER_LOAD" else lm.replace("_", " "))
        st_s = "/".join(str(x) for x in (sm.get("receiptStage"), sm.get("deliveryStage")) if x)
        sm_txt = f"{lm_s} {st_s}".strip()
        if sm_txt:
            _add_inv(slots, "service_mode", sm_txt, required=True)

    # Freight & Issue / SOB dates
    if fr.get("paymentArrangement"):
        arr_u = str(fr["paymentArrangement"]).replace("_", " ").upper()
        _add_inv(slots, "freight_terms", f"FREIGHT {arr_u}", required=True)
    if fr.get("paymentPlace"):
        fpl = surf.format_location(fr["paymentPlace"])
        if fpl:
            _add_inv(slots, "freight_place", fpl, required=True)
    if target.get("placeOfIssue"):
        poi = surf.format_location(target["placeOfIssue"])
        if poi:
            _add_inv(slots, "issue_place", poi, required=True)
    if target.get("issueDate"):
        _add_inv(slots, "issue_date", date_fmt_fn(target["issueDate"]), required=True)
    if target.get("shippedOnBoardDate"):
        _add_inv(slots, "sob_date", f"SHIPPED ON BOARD: {date_fmt_fn(target['shippedOnBoardDate'])}", required=True)
    if target.get("numberOfOriginals") is not None and str(target["numberOfOriginals"]).strip():
        _add_inv(slots, "num_originals", str(target["numberOfOriginals"]), required=True)

    # Goods & Page-0 Containers
    split_qty_p0: dict[str, int] = {}
    for gi, g in enumerate(goods):
        if g.get("description"):
            _add_inv(slots, "goods_desc", str(g["description"]), instance_idx=gi, required=True)
        hs_l = [surf.format_hs_code(str(h)) for h in (g.get("hsCodes") or []) if h]
        if hs_l:
            _add_inv(slots, "goods_hs", f"{surf.hs_lbl} {', '.join(hs_l)}", instance_idx=gi, required=True)
        m_l = [str(m) for m in (g.get("marksAndNumbers") or []) if m]
        if m_l:
            _add_inv(slots, "goods_marks", ", ".join(m_l), instance_idx=gi, required=True)
        for pi_p, pk in enumerate(g.get("numberAndTypeOfPackages") or []):
            if isinstance(pk, Mapping):
                pk_s = (
                    surf.format_package_surface(pk)
                    if pk.get("packageFamily")
                    else f"{pk.get('packageQuantity', '')} {pk.get('typeOfPackages') or ''}".strip()
                )
                if pk_s:
                    _add_inv(slots, "goods_pkgs", pk_s, instance_idx=gi + pi_p, required=True)
        if g.get("grossWeight"):
            _add_inv(slots, "goods_gross_wt", surf.format_measure(g["grossWeight"]), instance_idx=gi, required=True)
        if g.get("netWeight"):
            _add_inv(slots, "goods_net_wt", f"NET: {surf.format_measure(g['netWeight'])}", instance_idx=gi, required=True)
        if g.get("volume"):
            _add_inv(slots, "goods_vol", surf.format_measure(g["volume"]), instance_idx=gi, required=True)
        ori = g.get("origin")
        if isinstance(ori, Mapping) and (ori.get("name") or ori.get("identifier")):
            o_s = " / ".join(str(x) for x in (ori.get("name"), ori.get("identifier")) if x)
            _add_inv(slots, "goods_origin", f"ORIGIN: {o_s}", instance_idx=gi, required=True)
        for dg_i, dg in enumerate(g.get("dangerousGoods") or []):
            if isinstance(dg, Mapping):
                bits = []
                if dg.get("unNumber"):
                    bits.append(f"UN {dg['unNumber']}")
                if dg.get("hazardCategory"):
                    bits.append(f"IMDG CLASS {V30_DG_HC_MAP.get(str(dg['hazardCategory']), str(dg['hazardCategory']))}")
                pg_m = {"GREAT_DANGER": "PG I", "MEDIUM_DANGER": "PG II", "MINOR_DANGER": "PG III"}
                if dg.get("packingGroupCategory"):
                    bits.append(pg_m.get(str(dg["packingGroupCategory"]), str(dg["packingGroupCategory"])))
                fp = dg.get("flashPoint")
                if isinstance(fp, Mapping) and isinstance(fp.get("temperature"), Mapping) and fp["temperature"].get("value") is not None:
                    tu = "°C" if str(fp["temperature"].get("unit") or "C").lower().startswith("c") else "°F"
                    bits.append(f"FLASHPOINT {fp['temperature']['value']} {tu}")
                if bits:
                    _add_inv(slots, "goods_dg", " / ".join(bits), instance_idx=gi + dg_i, required=True)
        for hi_i, hi in enumerate(g.get("handlingInstructions") or []):
            _add_inv(slots, "goods_handling", f"HANDLING: {hi}", instance_idx=gi + hi_i, required=True)
        for sp in g.get("splitGoodsPlacement") or []:
            if isinstance(sp, Mapping) and sp.get("equipmentIdentifier") and sp.get("packageQuantity") is not None:
                split_qty_p0[str(sp["equipmentIdentifier"]).strip()] = int(sp["packageQuantity"])

    prim_pkg_p0 = (
        goods[0]["numberAndTypeOfPackages"][0]
        if (goods and goods[0].get("numberAndTypeOfPackages"))
        else {"packageFamily": "PACKAGE"}
    )
    for ci, c in enumerate(page_ctrs):
        eid = str(c.get("equipmentIdentifier") or "").strip()
        if eid:
            _add_inv(slots, "ctr_id", eid, instance_idx=ci, required=True)
        sz = surf.format_eq_size_type(c)
        if sz:
            _add_inv(slots, "ctr_size_type", sz, instance_idx=ci, required=True)
        for sl in c.get("seals") or []:
            if isinstance(sl, Mapping) and sl.get("sealNumber"):
                _add_inv(slots, "ctr_seal", surf.format_seal_plain(sl), instance_idx=ci, required=True)
        if eid in split_qty_p0:
            _add_inv(
                slots,
                "ctr_alloc",
                surf.format_package_surface({**prim_pkg_p0, "packageQuantity": split_qty_p0[eid]}),
                instance_idx=ci,
                required=True,
            )
        if c.get("verifiedGrossMass"):
            _add_inv(slots, "ctr_vgm", f"VGM: {surf.format_measure(c['verifiedGrossMass'])}", instance_idx=ci, required=True)
        ts = c.get("temperatureSetpoint")
        if isinstance(ts, Mapping) and ts.get("value") is not None:
            tu = "°C" if str(ts.get("unit") or "C").lower().startswith("c") else "°F"
            _add_inv(slots, "ctr_temp", f"SET TEMP: {ts['value']} {tu}", instance_idx=ci, required=True)

    return slots


# ---------------------------------------------------------------------------
# Group-Ordered Training Page Compiler
# ---------------------------------------------------------------------------


def compile_clerk_training_page(
    *,
    g_page: GuillotinePageRecord,
    style: StyleContext,
    raw_events: list[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compile one real B/L page into a compact, deterministic Leaf-Grouped ClerkGPT training record."""
    groups, leaf_to_grp = build_deterministic_form_groups(g_page)
    margin_grp_idx = groups[-1].group_idx
    inv_slots, key_to_slot = build_inventory_from_real_events(raw_events)

    # Assign every real OCR event to its deterministic group and sort within each group
    events_by_grp: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
    for ev in raw_events:
        if ev.get("layer") == "UNCLASSIFIED_RESIDUAL":
            continue
        li = int(ev.get("leaf_index", -1))
        gi = leaf_to_grp.get(li, margin_grp_idx)
        events_by_grp[gi].append(dict(ev))

    ordered_steps: list[dict[str, Any]] = []
    seen_slots: set[int] = set()
    for g in groups:
        g_evs = events_by_grp.get(g.group_idx, [])
        # Strict top-to-bottom, left-to-right line reading order within each group
        g_evs.sort(key=lambda e: (round(0.5 * (e["box"][1] + e["box"][3]) * 80), e["box"][0]))
        for ev in g_evs:
            if len(ordered_steps) >= MAX_SEQ_LEN - len(groups) - 2:
                break
            lyr = str(ev["layer"])
            bx = ev["box"]
            x1 = max(0.0, min(1.0, float(bx[0])))
            y1 = max(0.0, min(1.0, float(bx[1])))
            w = max(0.002, min(1.0 - x1, float(bx[2]) - x1))
            h = max(0.002, min(1.0 - y1, float(bx[3]) - y1))

            slot_ids: list[int] = []
            is_cont = False
            if lyr == "GROUNDED_TARGET_ATOM":
                pairs = ev.get("atom_instances") or [[a, 0] for a in (ev.get("atoms") or [])]
                for a_t, a_i in pairs:
                    k = (str(a_t), min(MAX_INSTANCE_IDX, max(0, int(a_i))))
                    if k in key_to_slot:
                        sid = key_to_slot[k]
                        if sid not in slot_ids:
                            slot_ids.append(sid)
                        if sid in seen_slots:
                            is_cont = True
                        seen_slots.add(sid)
                if not slot_ids:
                    lyr = "CLERK_AUXILIARY_TYPED"
            sub_id = (
                NON_TARGET_SUBTYPE_TO_ID.get(str(ev.get("sub_kind") or "none"), 0)
                if lyr != "GROUNDED_TARGET_ATOM"
                else 0
            )
            li_raw = int(ev.get("leaf_index", -1))
            ordered_steps.append(
                {
                    "group_idx": g.group_idx,
                    "layer_id": EVENT_LAYER_TO_ID[lyr],
                    "subtype_id": sub_id,
                    "slot_ids": slot_ids[:4],
                    "is_cont": int(is_cont),
                    "leaf_index": li_raw,
                    "chars_bin": encode_chars_bin(int(ev.get("chars") or 8)),
                    "box": [round(x1, 5), round(y1, 5), round(w, 5), round(h, 5)],
                    "font_role_id": FONT_ROLE_TO_ID.get(str(ev.get("font_role") or "typed_reg"), 1),
                    "align_id": ALIGN_TO_ID.get(str(ev.get("align") or "left"), 0),
                    "is_rotated": int(bool(ev.get("is_rotated", False))),
                }
            )
        # Emit explicit END_GROUP marker to advance deterministically to group_idx + 1
        ordered_steps.append(
            {
                "group_idx": g.group_idx,
                "layer_id": EVENT_LAYER_TO_ID["END_GROUP"],
                "subtype_id": 0,
                "slot_ids": [],
                "is_cont": 0,
                "leaf_index": -1,
                "chars_bin": 0,
                "box": [round(g.box[0], 5), round(g.box[1], 5), 0.0, 0.0],
                "font_role_id": 0,
                "align_id": 0,
                "is_rotated": 0,
            }
        )
        if len(ordered_steps) >= MAX_SEQ_LEN - 1:
            break

    # Resolve all Form Leaves for encoder conditioning
    resolved = resolve_flat_tree_boxes(g_page.global_frame, g_page.nodes)
    form_leaves = []
    for ni, nd in enumerate(g_page.nodes):
        if nd.node_kind != "leaf":
            continue
        bx = resolved[ni]
        form_leaves.append(
            {
                "leaf_index": ni,
                "group_idx": leaf_to_grp.get(ni, margin_grp_idx),
                "zone_id": ZONE_TYPE_INDEX.get(nd.zone_type, 0),
                "role_id": LEAF_ROLE_INDEX.get(nd.leaf_role, 0),
                "box": [round(bx[0], 5), round(bx[1], 5), round(bx[2], 5), round(bx[3], 5)],
            }
        )
    form_leaves = form_leaves[:MAX_FORM_LEAVES]

    return {
        "page_index": int(g_page.page_index),
        "page_arch_id": PAGE_ARCHETYPE_INDEX.get(g_page.page_archetype, 0),
        "style": style.to_dict(),
        "form_leaves": form_leaves,
        "groups": [
            {
                "group_idx": g.group_idx,
                "group_kind_id": GROUP_KIND_TO_ID[g.group_kind],
                "zone_id": ZONE_TYPE_INDEX.get(g.zone_type, 0),
                "role_id": LEAF_ROLE_INDEX.get(g.leaf_role, 0),
                "tag": g.tag,
                "box": [round(g.box[0], 5), round(g.box[1], 5), round(g.box[2], 5), round(g.box[3], 5)],
            }
            for g in groups
        ],
        "inventory": [
            {
                "slot_idx": s.slot_idx,
                "atom_type_id": ATOM_TYPE_TO_ID.get(s.atom_type, 0),
                "atom_type": s.atom_type,
                "instance_idx": s.instance_idx,
                "total_chars": s.total_chars,
                "digit_frac": s.digit_frac,
                "est_width_norm": s.est_width_norm,
                "est_lines": s.est_lines,
                "required": int(s.required),
            }
            for s in inv_slots
        ],
        "steps": ordered_steps[:MAX_SEQ_LEN],
    }
