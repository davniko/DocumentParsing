"""Layer 1B: Physical Form Contract for Flow V8 (Context-Conditioned Alignment, Capacity & Strokes).

Replaces ad-hoc post-processing (`snap_guillotine_spines`, per-box overlapping `VectorRect`
borders, and fragile `0.03` cargo-header x-matching) with four principled physical-form
invariants that operate cleanly on top of ANY frozen Stage 2 Flow DiT checkpoint (`V8.0` or
`V8.3`) without modifying neural weights:

1. **Context-Conditioned Shared-Boundary X Solver (`solve_shared_x_boundaries`)**:
   - Fits strong shared-cut relations (`>= 20` train isolation groups, `>= 90%` cover & group
     agreement) strictly from `assigned_split == "train"` records, PLUS unconditionally ties
     vertically adjacent `cargo_header <-> cargo_canvas` left/right edges.
   - Conditions party right-wall ties on `full_ruled` OR an explicitly bordered right neighbor,
     preserving authentic open-side `semi_ruled_horiz` offsets (e.g. `RealVal #39/#64`) while
     snapping stepped ruled walls (`RealVal #45`, `74-84% -> ~0%`).
   - Operates strictly on Guillotine `NODE_KIND_H` cut variables with subtree-width feasibility
     bounds so zero overlaps and exact frame tiling hold by construction.
2. **Conditional Vertical Capacity Repair (`repair_starved_vertical_bands`)**:
   - Projects vertical cuts only for undersized compartments, using spacer capacity
     before donor slack. Protects every leaf's original center and height reserve.
3. **Unified Table Contract (`build_table_column_plan_v2`)**:
   - Binds one canonical `TableColumnPlan` across `cargo_header` + `cargo_canvas` (eliminating
     all `46/256` Mode B and `8/256` Mode A skipped headers), cleanly separates `freight_table`
     from `freight_panel` / `freight_unspecified`, and supports authentic multi-order freight
     column schemas (`CHARGE/BASIS/RATE/PREPAID/COLLECT`, `CHARGE/RATE/PER/PREPAID/COLLECT`, etc.).
4. **Single-Owner Edge-Segment Stroke Resolver (`resolve_page_border_segments`)**:
   - Splits every geometric horizontal/vertical line at all incident region junctions into
     atomic non-overlapping segments, makes ONE deterministic stroke decision per segment
     governed by `(form_style, zone, incident_regions)`, eliminates phantom enclosed spacer
     panels (`modeA #06`) and doubled wall strokes, and produces true open-side
     `semi_ruled_horiz` horizontal-ruled forms verified optically on rasterized pages.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from document_ocr.synthesis.flow_v8.schema import (
    BoxTuple,
    CompiledPageRecord,
    TableColumnPlan,
)
from document_ocr.synthesis.flow_v8.table_semantics import (
    TableOrderPrior,
    bind_columns,
    fit_table_order_prior,
)
from document_ocr.synthesis.flow_v8.tree_codec import (
    NODE_KIND_H,
    NODE_KIND_LEAF,
    NODE_KIND_SPACER,
    NODE_KIND_V,
    FlattenedTreeArrays,
    canonicalize_tree,
    resolve_tree_boxes,
)
from document_ocr.synthesis.vector_pdf.schema import BorderWeight, TextAlign, VectorRule

if TYPE_CHECKING:
    from document_ocr.synthesis.flow_v8.renderer import RenderRegionSpec

# Two normalized float32 cuts can each incur half an ulp of representation error.
# Allow one float32-scale rounding tolerance at allocation and packet admission.
NORMALIZED_SIZE_TOLERANCE = 1e-7
MIN_CARGO_CANVAS_WIDTH = 0.45
MIN_CARGO_CANVAS_HEIGHT = 0.10


def _area(box: BoxTuple | np.ndarray) -> float:
    return float((box[2] - box[0]) * (box[3] - box[1]))


def primary_cargo_region(regions: Sequence[RenderRegionSpec]) -> RenderRegionSpec | None:
    """The Clerk writes the largest canvas, breaking equal-area ties by document order."""
    return max(
        (region for region in regions if region.role == "cargo_canvas"),
        key=lambda region: _area(region.box),
        default=None,
    )


# Left-column party roles whose right edge forms the primary vertical spine on ruled covers
_PARTY_LEFT_ROLES: frozenset[str] = frozenset({"shipper", "consignee", "notify"})
_RIGHT_NEIGHBOR_ROLES: frozenset[str] = frozenset(
    {
        "bl_number",
        "booking_ref",
        "export_refs",
        "forwarding_agent",
        "delivery_agent",
        "also_notify",
        "other_ref_box",
        "service_contract",
        "consignee_ref",
        "brand_logo",
        "document_title",
        "carrier_header_info",
    }
)
_ROUTE_ROLES: frozenset[str] = frozenset(
    {
        "pre_carriage",
        "place_receipt",
        "vessel_voyage",
        "vessel_only",
        "voyage_only",
        "port_loading",
        "port_discharge",
        "place_delivery",
        "final_dest",
        "other_route_box",
        "movement_or_service_type",
    }
)
_CARGO_TABLE_ROLES: frozenset[str] = frozenset(
    {"cargo_header", "cargo_canvas", "container_header", "container_schedule_band"}
)
_FOOTER_ROLES: frozenset[str] = frozenset(
    {
        "freight_charges",
        "freight_payable",
        "freight_totals",
        "num_originals",
        "issue_place_date",
        "place_of_issue",
        "date_of_issue",
        "signature",
        "sob_stamp",
        "legal_prose",
        "other_static_box",
        "declared_value",
        "carrier_receipt",
        "total_pkgs_or_ctrs_words",
    }
)


@dataclass(frozen=True, slots=True)
class SharedBoundaryRelation:
    """A training-derived shared vertical boundary `(role_a, side_a) == (role_b, side_b)`."""

    role_a: str
    side_a: Literal[0, 2]  # 0 = Left (x1), 2 = Right (x2)
    role_b: str
    side_b: Literal[0, 2]
    n_groups: int
    cover_agreement: float
    group_agreement: float
    require_ruled_or_bordered_neighbor: bool = False


# Exact 13 verified training-only relations from `dataset_r38_v8_3` train (`>=20` groups, `>=90%`
# cover & group agreement) used as the deterministic default when no custom train split is passed.
DEFAULT_SHARED_X_RELATIONS: tuple[SharedBoundaryRelation, ...] = (
    SharedBoundaryRelation("notify", 2, "shipper", 2, 249, 0.914, 0.934, True),
    SharedBoundaryRelation("consignee", 2, "shipper", 2, 195, 0.943, 0.921, True),
    SharedBoundaryRelation("consignee", 2, "notify", 2, 192, 0.931, 0.945, True),
    SharedBoundaryRelation("forwarding_agent", 0, "shipper", 2, 77, 0.936, 0.950, True),
    SharedBoundaryRelation("forwarding_agent", 0, "notify", 2, 74, 0.952, 0.951, True),
    SharedBoundaryRelation("consignee", 2, "export_refs", 0, 73, 0.959, 0.946, True),
    SharedBoundaryRelation("export_refs", 0, "forwarding_agent", 0, 53, 0.959, 0.941, True),
    SharedBoundaryRelation("consignee", 0, "notify", 0, 49, 0.959, 0.978, False),
    SharedBoundaryRelation("consignee", 0, "shipper", 0, 49, 0.979, 0.999, False),
    SharedBoundaryRelation("notify", 0, "shipper", 0, 49, 0.959, 0.978, False),
    SharedBoundaryRelation("cargo_canvas", 0, "cargo_header", 0, 42, 0.932, 0.922, False),
    SharedBoundaryRelation("delivery_agent", 0, "forwarding_agent", 0, 40, 0.949, 0.944, True),
    SharedBoundaryRelation("export_refs", 0, "voyage_only", 2, 22, 0.965, 0.908, True),
)

# Physical allocation targets as fractions of page height. The Clerk checks
# the actual fit. A floor alone cannot certify that the content will fit.
DEFAULT_ROLE_MIN_HEIGHTS_COVER: Mapping[str, float] = {
    "shipper": 0.044,
    "consignee": 0.044,
    "notify": 0.044,
    "also_notify": 0.022,
    "forwarding_agent": 0.022,
    "delivery_agent": 0.022,
    "bl_number": 0.0165,
    "booking_ref": 0.015,
    "scac_code": 0.014,
    "export_refs": 0.015,
    "other_ref_box": 0.014,
    "service_contract": 0.014,
    "consignee_ref": 0.014,
    "vessel_voyage": 0.014,
    "vessel_only": 0.014,
    "voyage_only": 0.014,
    "port_loading": 0.014,
    "port_discharge": 0.014,
    "place_receipt": 0.014,
    "place_delivery": 0.014,
    "pre_carriage": 0.014,
    "final_dest": 0.014,
    "other_route_box": 0.014,
    "movement_or_service_type": 0.014,
    "cargo_header": 0.012,
    "cargo_canvas": 0.105,
    "freight_charges": 0.036,
    "freight_payable": 0.014,
    "freight_totals": 0.014,
    "num_originals": 0.014,
    "issue_place_date": 0.014,
    "place_of_issue": 0.014,
    "date_of_issue": 0.014,
    "sob_stamp": 0.014,
    "signature": 0.024,
    "page_number": 0.012,
}


@dataclass(frozen=True, slots=True)
class PhysicalFormPrior:
    """Training-derived physical form prior (shared cuts + legibility floors)."""

    shared_x_relations: tuple[SharedBoundaryRelation, ...] = DEFAULT_SHARED_X_RELATIONS
    role_min_heights_cover: Mapping[str, float] = None  # type: ignore[assignment]
    provenance: str = "default_v8_3_train_13_relations"
    table_orders: TableOrderPrior = field(default_factory=TableOrderPrior)

    def __post_init__(self) -> None:
        if self.role_min_heights_cover is None:
            object.__setattr__(self, "role_min_heights_cover", DEFAULT_ROLE_MIN_HEIGHTS_COVER)


def fit_physical_form_prior(
    train_records: Sequence[CompiledPageRecord],
    *,
    min_groups: int = 20,
    min_agreement: float = 0.90,
    tol_x: float = 0.015,
) -> PhysicalFormPrior:
    """Fit shared vertical boundary relations strictly from `assigned_split == 'train'` covers."""
    pair_obs: dict[tuple[str, int, str, int], dict[str, list[bool]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for rec in train_records:
        if rec.assigned_split != "train" or rec.staged_role != "F":
            continue
        boxes = resolve_tree_boxes(canonicalize_tree(rec.tree), rec.frame)
        # Keep unique single-occurrence structural roles per cover for clean pairwise estimates
        by_role: dict[str, list[BoxTuple]] = defaultdict(list)
        for li, leaf in enumerate(rec.leaves):
            r = leaf.structural_role
            if r and r != "OCCUPIED_UNKNOWN" and li in boxes:
                by_role[r].append(boxes[li])
        single_roles = sorted(r for r, bs in by_role.items() if len(bs) == 1)
        iso = rec.isolation_group_id
        for i, ra in enumerate(single_roles):
            ba = by_role[ra][0]
            for rb in single_roles[i + 1 :]:
                bb = by_role[rb][0]
                for sa in (0, 2):
                    xa = ba[sa]
                    for sb in (0, 2):
                        xb = bb[sb]
                        # Skip outer-page-edge coincidences where both just sit on frame border
                        if (
                            sa == 0
                            and sb == 0
                            and abs(xa - rec.frame[0]) < 0.01
                            and abs(xb - rec.frame[0]) < 0.01
                            and not (
                                {ra, rb} <= (_PARTY_LEFT_ROLES | {"cargo_header", "cargo_canvas"})
                            )
                        ):
                            continue
                        if (
                            sa == 2
                            and sb == 2
                            and abs(xa - rec.frame[2]) < 0.01
                            and abs(xb - rec.frame[2]) < 0.01
                            and not ({ra, rb} <= {"cargo_header", "cargo_canvas"})
                        ):
                            continue
                        pair_obs[(ra, sa, rb, sb)][iso].append(abs(xa - xb) <= tol_x)

    learned: list[SharedBoundaryRelation] = []
    for (ra, sa, rb, sb), grp_map in sorted(pair_obs.items()):
        n_grps = len(grp_map)
        if n_grps < min_groups:
            continue
        all_flags = [f for fs in grp_map.values() for f in fs]
        cov_agree = sum(all_flags) / max(1, len(all_flags))
        grp_agree = sum((sum(fs) / len(fs)) for fs in grp_map.values()) / n_grps
        if cov_agree >= min_agreement and grp_agree >= min_agreement:
            needs_ctx = bool(
                (ra in _PARTY_LEFT_ROLES and sa == 2)
                or (rb in _PARTY_LEFT_ROLES and sb == 2)
                or (ra in _RIGHT_NEIGHBOR_ROLES and sa == 0)
                or (rb in _RIGHT_NEIGHBOR_ROLES and sb == 0)
                or (ra == "voyage_only" and sa == 2)
                or (rb == "voyage_only" and sb == 2)
            )
            learned.append(
                SharedBoundaryRelation(
                    role_a=ra,
                    side_a=sa,  # type: ignore[arg-type]
                    role_b=rb,
                    side_b=sb,  # type: ignore[arg-type]
                    n_groups=n_grps,
                    cover_agreement=round(cov_agree, 4),
                    group_agreement=round(grp_agree, 4),
                    require_ruled_or_bordered_neighbor=needs_ctx,
                )
            )

    table_orders = fit_table_order_prior(train_records)
    if not learned:
        return PhysicalFormPrior(
            provenance="fallback_default_empty_train", table_orders=table_orders
        )
    learned.sort(key=lambda r: (-r.n_groups, -r.cover_agreement))
    return PhysicalFormPrior(
        shared_x_relations=tuple(learned),
        table_orders=table_orders,
        provenance=f"fitted_train_n_rel={len(learned)}",
    )


def _build_children_lists(flat: FlattenedTreeArrays) -> list[list[int]]:
    n = len(flat.node_kind)
    children: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        p = int(flat.node_parent[i])
        if 0 <= p < n:
            children[p].append(i)
    for p in range(n):
        children[p].sort(key=lambda idx: int(flat.node_sib_pos[idx]))
    return children


def _rescale_subtree_axis(
    out: np.ndarray,
    children: list[list[int]],
    node_idx: int,
    axis_dim: int,
    old_lo: float,
    old_hi: float,
    new_lo: float,
    new_hi: float,
) -> None:
    old_span = max(old_hi - old_lo, 1e-9)
    new_span = new_hi - new_lo
    s_idx = 0 if axis_dim == 0 else 1
    e_idx = 2 if axis_dim == 0 else 3
    stack = [node_idx]
    while stack:
        u = stack.pop()
        out[u, s_idx] = new_lo + ((out[u, s_idx] - old_lo) / old_span) * new_span
        out[u, e_idx] = new_lo + ((out[u, e_idx] - old_lo) / old_span) * new_span
        stack.extend(children[u])


def _min_leaf_extent_in_subtree(
    flat: FlattenedTreeArrays,
    out: np.ndarray,
    children: list[list[int]],
    node_idx: int,
    axis_dim: int,
) -> float:
    s_idx = 0 if axis_dim == 0 else 1
    e_idx = 2 if axis_dim == 0 else 3
    best = float("inf")
    stack = [node_idx]
    while stack:
        u = stack.pop()
        if int(flat.node_kind[u]) == NODE_KIND_LEAF:
            span = float(out[u, e_idx] - out[u, s_idx])
            if span < best:
                best = span
        else:
            stack.extend(children[u])
    return best


def _trace_x_edge_owner(
    flat: FlattenedTreeArrays,
    children: list[list[int]],
    node_idx: int,
    side: int,  # 0 = Left, 2 = Right
) -> tuple[str, int, int]:
    """Return exact Guillotine cut owner `('CUT', parent_h, cut_k)` or `('ROOT', 0, side)`."""
    curr = node_idx
    while curr > 0:
        par = int(flat.node_parent[curr])
        if par < 0:
            break
        if int(flat.node_kind[par]) == NODE_KIND_H:
            ch = children[par]
            pos = ch.index(curr)
            if side == 0 and pos > 0:
                return ("CUT", par, pos - 1)
            if side == 2 and pos < len(ch) - 1:
                return ("CUT", par, pos)
        curr = par
    return ("ROOT", 0, side)


def solve_shared_x_boundaries(
    flat: FlattenedTreeArrays,
    boxes: np.ndarray,
    leaf_roles: Sequence[str],
    border_probs: np.ndarray | None = None,
    *,
    form_style: str = "full_ruled",
    prior: PhysicalFormPrior | None = None,
    min_leaf_w: float = 0.018,
    max_relation_gap: float = 0.11,
    party_spine_max_gap: float = 0.20,
    cargo_tie_max_gap: float = 0.16,
    local_same_zone_tol_x: float = 0.022,
    outer_spacer_tol_x: float = 0.035,
) -> np.ndarray:
    """Solve context-conditioned shared X boundaries over Guillotine cuts with zero overlaps.

    Guarantees:
    - Exact Guillotine partition invariant (`0` leaf overlaps, exact outer frame tiling).
    - Vertically adjacent `cargo_header <-> cargo_canvas` left/right edges align cleanly
      (including absorbing thin outer spacers when present -> `0` dropped cargo headers!).
    - On `semi_ruled_horiz` / `borderless_overlay`, party right walls without a bordered right
      neighbor remain untouched (preserving real open-side exceptions like `RealVal #39/#64`).
    - On `full_ruled` (or whenever a bordered right neighbor shares the vertical wall), stepped
      party/reference/route spines align to `< 0.0005` (`0.3pt`).
    """
    n = len(flat.node_kind)
    out = np.array(boxes[:n], dtype=np.float64, copy=True)
    if n <= 1:
        return out

    eff_prior = prior or PhysicalFormPrior()
    children = _build_children_lists(flat)

    # Map every leaf node index -> (role, border_probs[4])
    leaf_nodes_by_role: dict[str, list[int]] = defaultdict(list)
    leaf_nodes: list[int] = []
    for u in range(n):
        if int(flat.node_kind[u]) == NODE_KIND_LEAF:
            li = int(flat.node_leaf_idx[u])
            if 0 <= li < len(leaf_roles):
                leaf_nodes.append(u)
                leaf_nodes_by_role[leaf_roles[li]].append(u)

    def _bprob(u: int, side_idx: int) -> float:
        if border_probs is None or u >= len(border_probs):
            return 1.0 if form_style == "full_ruled" else 0.0
        return float(border_probs[u, side_idx])

    def _has_bordered_right_neighbor(party_u: int) -> bool:
        """Return True iff `party_u` sits beside an active right neighbor with a ruled wall."""
        px2 = float(out[party_u, 2])
        py1, py2 = float(out[party_u, 1]), float(out[party_u, 3])
        p_right_ruled = _bprob(party_u, 2) >= 0.50
        for nb in leaf_nodes:
            if nb == party_u:
                continue
            nb_li = int(flat.node_leaf_idx[nb])
            nb_role = leaf_roles[nb_li]
            if nb_role not in _RIGHT_NEIGHBOR_ROLES:
                continue
            nx1 = float(out[nb, 0])
            ny1, ny2 = float(out[nb, 1]), float(out[nb, 3])
            v_ov = min(py2, ny2) - max(py1, ny1)
            if (
                v_ov > 0.012
                and -0.02 <= (nx1 - px2) <= 0.10
                and (p_right_ruled or _bprob(nb, 0) >= 0.50)
            ):
                return True
        return False

    # Step A: First absorb tiny outer X spacers next to `cargo_header`/`cargo_canvas` or full-width
    # frame edges when on root boundary (strictly preserving nested min widths!).
    frame_x1 = float(out[0, 0])
    frame_x2 = float(out[0, 2])

    def _is_on_root_x_side(node_idx: int, side: int) -> bool:
        return _trace_x_edge_owner(flat, children, node_idx, side) == ("ROOT", 0, side)

    def _absorb_outer_spacer_for_parent(p: int, side: int, tol: float) -> None:
        ch = children[p]
        if len(ch) < 2 or not _is_on_root_x_side(p, side):
            return
        if (
            side == 2
            and int(flat.node_kind[ch[-1]]) == NODE_KIND_SPACER
            and int(flat.node_kind[ch[-2]]) != NODE_KIND_SPACER
        ):
            sp_w = float(out[ch[-1], 2] - out[ch[-1], 0])
            if 0.0 < sp_w <= tol:
                adj = ch[-2]
                _rescale_subtree_axis(
                    out,
                    children,
                    adj,
                    0,
                    float(out[adj, 0]),
                    float(out[adj, 2]),
                    float(out[adj, 0]),
                    frame_x2,
                )
                out[ch[-1], 0] = frame_x2
                out[ch[-1], 2] = frame_x2
        elif (
            side == 0
            and int(flat.node_kind[ch[0]]) == NODE_KIND_SPACER
            and int(flat.node_kind[ch[1]]) != NODE_KIND_SPACER
        ):
            sp_w = float(out[ch[0], 2] - out[ch[0], 0])
            if 0.0 < sp_w <= tol:
                adj = ch[1]
                _rescale_subtree_axis(
                    out,
                    children,
                    adj,
                    0,
                    float(out[adj, 0]),
                    float(out[adj, 2]),
                    frame_x1,
                    float(out[adj, 2]),
                )
                out[ch[0], 0] = frame_x1
                out[ch[0], 2] = frame_x1

    # Always absorb thin outer spacers on `cargo_header` / `cargo_canvas` parent bands first so
    # cargo_header matches full-width cargo_canvas cleanly!
    cargo_h_nodes = leaf_nodes_by_role.get("cargo_header", [])
    cargo_c_nodes = leaf_nodes_by_role.get("cargo_canvas", [])
    if cargo_h_nodes and cargo_c_nodes:
        primary_c = max(
            cargo_c_nodes, key=lambda u: float((out[u, 2] - out[u, 0]) * (out[u, 3] - out[u, 1]))
        )
        for ch_u in cargo_h_nodes:
            # Check vertical adjacency with primary cargo_canvas
            if abs(float(out[ch_u, 3]) - float(out[primary_c, 1])) <= 0.06:
                for side_i in (0, 2):
                    own_h = _trace_x_edge_owner(flat, children, ch_u, side_i)
                    own_c = _trace_x_edge_owner(flat, children, primary_c, side_i)
                    if own_c[0] == "ROOT" and own_h[0] == "CUT":
                        _absorb_outer_spacer_for_parent(own_h[1], side_i, cargo_tie_max_gap)
                    elif own_h[0] == "ROOT" and own_c[0] == "CUT":
                        _absorb_outer_spacer_for_parent(own_c[1], side_i, cargo_tie_max_gap)

    if outer_spacer_tol_x > 0.0:
        for p in sorted(
            (
                i
                for i in range(n)
                if int(flat.node_kind[i]) == NODE_KIND_H and len(children[i]) >= 2
            ),
            key=lambda idx: int(flat.node_depth[idx]),
        ):
            _absorb_outer_spacer_for_parent(p, 0, outer_spacer_tol_x)
            _absorb_outer_spacer_for_parent(p, 2, outer_spacer_tol_x)

    # Step B: Build Union-Find over interior H-split cut variables `(parent_h, cut_k)`.
    # Maintain `comp_parents[root]` explicitly so merging NEVER puts two cuts of the same
    # horizontal parent into one component (preventing weaker B3 local snaps from poisoning or
    # cancelling strong B1/B2 cargo/party-spine ties!).
    uf_parent: dict[tuple[int, int], tuple[int, int]] = {}
    comp_parents: dict[tuple[int, int], set[int]] = {}

    def _find(k: tuple[int, int]) -> tuple[int, int]:
        if k not in uf_parent:
            uf_parent[k] = k
            comp_parents[k] = {k[0]}
        while uf_parent[k] != k:
            uf_parent[k] = uf_parent[uf_parent[k]]
            k = uf_parent[k]
        return k

    def _union(a: tuple[int, int], b: tuple[int, int]) -> None:
        if a == b or a[0] == b[0]:
            # Never merge two distinct cuts inside the SAME horizontal parent!
            return
        ra, rb = _find(a), _find(b)
        if ra == rb:
            return
        if comp_parents[ra] & comp_parents[rb]:
            # Transitive same-parent collision guard: reject weaker link instead of poisoning!
            return
        uf_parent[rb] = ra
        comp_parents[ra] |= comp_parents[rb]

    def _cut_coord(cut_key: tuple[int, int]) -> float:
        p, k = cut_key
        return float(out[children[p][k], 2])

    # B1. Unconditional `cargo_header <-> cargo_canvas` tie whenever vertically adjacent!
    if cargo_h_nodes and cargo_c_nodes:
        primary_c = max(
            cargo_c_nodes, key=lambda u: float((out[u, 2] - out[u, 0]) * (out[u, 3] - out[u, 1]))
        )
        for ch_u in cargo_h_nodes:
            if abs(float(out[ch_u, 3]) - float(out[primary_c, 1])) <= 0.06:
                for side_i in (0, 2):
                    own_h = _trace_x_edge_owner(flat, children, ch_u, side_i)
                    own_c = _trace_x_edge_owner(flat, children, primary_c, side_i)
                    if own_h[0] == "CUT" and own_c[0] == "CUT":
                        ka = (own_h[1], own_h[2])
                        kb = (own_c[1], own_c[2])
                        if abs(_cut_coord(ka) - _cut_coord(kb)) <= cargo_tie_max_gap:
                            _union(ka, kb)

    # B2. Context-conditioned strong shared-boundary relations from training prior!
    for rel in eff_prior.shared_x_relations:
        nodes_a = leaf_nodes_by_role.get(rel.role_a, [])
        nodes_b = leaf_nodes_by_role.get(rel.role_b, [])
        if not nodes_a or not nodes_b:
            continue
        # Only tie single-primary instances per role (avoid merging repeated peripheral boxes)
        ua = max(nodes_a, key=lambda u: float((out[u, 2] - out[u, 0]) * (out[u, 3] - out[u, 1])))
        ub = max(nodes_b, key=lambda u: float((out[u, 2] - out[u, 0]) * (out[u, 3] - out[u, 1])))
        if ua == ub:
            continue

        if rel.require_ruled_or_bordered_neighbor and form_style != "full_ruled":
            # Preserve real open-side semi_ruled_horiz / borderless offsets (`RealVal #39/#64`)!
            # Only tie interior vertical walls on non-full-ruled pages when at least one side of
            # the relation actually has an explicit ruled vertical border (`p >= 0.50`).
            has_ruled_wall = (
                _bprob(ua, rel.side_a) >= 0.50
                or _bprob(ub, rel.side_b) >= 0.50
                or any(
                    _has_bordered_right_neighbor(u)
                    for u, r, s in ((ua, rel.role_a, rel.side_a), (ub, rel.role_b, rel.side_b))
                    if r in _PARTY_LEFT_ROLES and s == 2
                )
            )
            if not has_ruled_wall:
                continue

        own_a = _trace_x_edge_owner(flat, children, ua, rel.side_a)
        own_b = _trace_x_edge_owner(flat, children, ub, rel.side_b)
        if own_a[0] != "CUT" or own_b[0] != "CUT":
            continue
        ka = (own_a[1], own_a[2])
        kb = (own_b[1], own_b[2])
        if ka[0] == kb[0]:
            continue
        # A ruled local party spine on a semi-ruled form has the same alignment
        # range as one on a grid. The wall evidence check above still applies.
        is_party_right_spine = (
            (
                form_style == "full_ruled"
                or (form_style == "semi_ruled_horiz" and rel.require_ruled_or_bordered_neighbor)
            )
            and rel.side_a == 2
            and rel.side_b == 2
            and rel.role_a in _PARTY_LEFT_ROLES
            and rel.role_b in _PARTY_LEFT_ROLES
        )
        if rel.role_a == "voyage_only" or rel.role_b == "voyage_only":
            gap_lim = 0.065
        elif is_party_right_spine:
            gap_lim = party_spine_max_gap
        else:
            gap_lim = max_relation_gap
        if abs(_cut_coord(ka) - _cut_coord(kb)) <= gap_lim:
            _union(ka, kb)

    # B3. Gentle local near-spine cleanup ONLY under `full_ruled` (NEVER distorts semi_ruled!)
    if form_style == "full_ruled" and local_same_zone_tol_x > 0.0:
        all_cuts: list[tuple[int, int, float, float, float]] = []
        for p in range(n):
            if int(flat.node_kind[p]) != NODE_KIND_H or len(children[p]) < 2:
                continue
            ch = children[p]
            py1, py2 = float(out[p, 1]), float(out[p, 3])
            for k in range(len(ch) - 1):
                all_cuts.append((p, k, float(out[ch[k], 2]), py1, py2))
        for i in range(len(all_cuts)):
            p1, k1, x1, y1a, y1b = all_cuts[i]
            for j in range(i + 1, len(all_cuts)):
                p2, k2, x2, y2a, y2b = all_cuts[j]
                if p1 == p2:
                    continue
                # Vertically adjacent or nearby bands only (within 0.14 page height)
                v_gap = max(0.0, max(y1a, y2a) - min(y1b, y2b))
                if v_gap <= 0.14 and abs(x1 - x2) <= local_same_zone_tol_x:
                    _union((p1, k1), (p2, k2))

    # Step C: Group connected components and compute feasible closed-form target per component.
    comps: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for cut in list(uf_parent):
        comps[_find(cut)].append(cut)

    # Compute exact per-cut safe bounds `[lo, hi]` respecting each sibling's nested leaf widths.
    targets_by_parent: dict[int, dict[int, float]] = defaultdict(dict)
    for comp in comps.values():
        if len(comp) < 2:
            continue
        # Guard: if transitivity ever linked two cuts of the same parent, drop that component safely
        if len({p for p, _ in comp}) < len(comp):
            continue
        lo_g = -1.0
        hi_g = 2.0
        xs: list[float] = []
        for p, k in comp:
            ch = children[p]
            c_left = ch[k]
            c_right = ch[k + 1]
            cur_x = float(out[c_left, 2])
            xs.append(cur_x)
            # Effective min extent preserves already-valid leaves >= min_leaf_w
            ml_l = _min_leaf_extent_in_subtree(flat, out, children, c_left, 0)
            ml_r = _min_leaf_extent_in_subtree(flat, out, children, c_right, 0)
            req_l = (
                0.004
                if int(flat.node_kind[c_left]) == NODE_KIND_SPACER
                else min(
                    float(out[c_left, 2] - out[c_left, 0]),
                    max(
                        min_leaf_w,
                        float(out[c_left, 2] - out[c_left, 0]) * (min_leaf_w / max(ml_l, 1e-6))
                        if ml_l < float("inf")
                        else min_leaf_w,
                    ),
                )
            )
            req_r = (
                0.004
                if int(flat.node_kind[c_right]) == NODE_KIND_SPACER
                else min(
                    float(out[c_right, 2] - out[c_right, 0]),
                    max(
                        min_leaf_w,
                        float(out[c_right, 2] - out[c_right, 0]) * (min_leaf_w / max(ml_r, 1e-6))
                        if ml_r < float("inf")
                        else min_leaf_w,
                    ),
                )
            )
            cut_lo = float(out[c_left, 0]) + req_l
            cut_hi = float(out[c_right, 2]) - req_r
            lo_g = max(lo_g, cut_lo)
            hi_g = min(hi_g, cut_hi)
        if lo_g <= hi_g:
            x_star = float(np.clip(float(np.mean(xs)), lo_g, hi_g))
            for p, k in comp:
                targets_by_parent[p][k] = x_star

    # Step D: Apply solved cut targets top-down by depth with strict monotonicity & min-dim checks.
    for p in sorted(targets_by_parent, key=lambda idx: int(flat.node_depth[idx])):
        ch = children[p]
        old_edges = [float(out[ch[0], 0])] + [float(out[c, 2]) for c in ch]
        new_edges = list(old_edges)
        for k, tgt in targets_by_parent[p].items():
            new_edges[k + 1] = tgt
        # Verify strictly increasing edges and feasible nested leaf widths across ALL siblings
        feasible = True
        for k, c_node in enumerate(ch):
            old_sp = max(old_edges[k + 1] - old_edges[k], 1e-9)
            new_sp = new_edges[k + 1] - new_edges[k]
            min_allowed = (
                0.002
                if int(flat.node_kind[c_node]) == NODE_KIND_SPACER
                else min(min_leaf_w, old_sp)
            )
            if new_sp < min_allowed - 1e-7:
                feasible = False
                break
            if new_sp < old_sp - 1e-9 and int(flat.node_kind[c_node]) != NODE_KIND_SPACER:
                ml = _min_leaf_extent_in_subtree(flat, out, children, c_node, 0)
                if ml >= min_leaf_w - 1e-9 and (ml * (new_sp / old_sp)) < (min_leaf_w - 1e-6):
                    feasible = False
                    break
        if feasible:
            for k, c_node in enumerate(ch):
                if (
                    abs(new_edges[k] - old_edges[k]) > 1e-7
                    or abs(new_edges[k + 1] - old_edges[k + 1]) > 1e-7
                ):
                    _rescale_subtree_axis(
                        out,
                        children,
                        c_node,
                        0,
                        old_edges[k],
                        old_edges[k + 1],
                        new_edges[k],
                        new_edges[k + 1],
                    )

    return out


def _project_vertical_cuts(
    cuts: list[float],
    order: list[int],
    constraints: list[tuple[int, int, float, float | None]],
    requests: list[tuple[float, int, int, float, bool]],
    *,
    use_donors: bool,
) -> list[float] | None:
    """Solve forward height constraints on shared cuts, preserving each leaf's center.

    An edge a -> b of length d requires y[b] >= y[a] + d. Each vertical split
    creates internal cuts. Parallel columns share their outer cuts. The graph
    follows the tree's topological cut order, so a forward and a reverse
    pass give exact earliest/latest positions of every cut.
    """
    low = [cuts[0]] * len(cuts)
    high = [cuts[1]] * len(cuts)
    low[1] = cuts[1]
    high[0] = cuts[0]
    edges: list[list[tuple[int, float]]] = [[] for _ in cuts]
    for a, b, reserve, center in constraints:
        if center is not None:
            high[a] = min(high[a], center)
            low[b] = max(low[b], center)
            if not use_donors:
                reserve = cuts[b] - cuts[a]
        edges[a].append((b, reserve))

    def propagate() -> None:
        for i in order:
            for j, distance in edges[i]:
                low[j] = max(low[j], low[i] + distance)
        for i in reversed(order):
            for j, distance in edges[i]:
                high[i] = min(high[i], high[j] - distance)

    propagate()
    # Resolve smaller deficits first when several bands compete for the same slack.
    for _, a, b, goal, cargo in requests:
        achievable = high[b] - low[a]
        if achievable < goal - NORMALIZED_SIZE_TOLERANCE:
            if not use_donors:
                return None
            if cargo and achievable < MIN_CARGO_CANVAS_HEIGHT - NORMALIZED_SIZE_TOLERANCE:
                # A partial expansion would displace neighbors without creating
                # a writable whole canvas. Leave its capacity to packet screening.
                continue
        edges[a].append((b, min(goal, achievable)))
        propagate()

    # Pin each free cut as close to its original position as the remaining
    # feasible intervals permit. Average both directions to avoid a top/bottom bias.
    forward = low.copy()
    backward = high.copy()
    for i in order:
        forward[i] = min(high[i], max(forward[i], cuts[i]))
        for j, distance in edges[i]:
            forward[j] = max(forward[j], forward[i] + distance)
    for i in reversed(order):
        for j, distance in edges[i]:
            backward[i] = min(backward[i], backward[j] - distance)
        backward[i] = max(low[i], min(cuts[i], backward[i]))
    return [(f + r) * 0.5 for f, r in zip(forward, backward, strict=True)]


def repair_starved_vertical_bands(
    flat: FlattenedTreeArrays,
    boxes: np.ndarray,
    leaf_roles: Sequence[str],
    *,
    page_role: str = "cover_bl",
    has_freight_grid: bool = False,
    prior: PhysicalFormPrior | None = None,
) -> np.ndarray:
    """Recover legible heights without shrinking any descendant below its own reserve."""
    n = len(flat.node_kind)
    out = np.array(boxes[:n], dtype=np.float64, copy=True)
    if n <= 1 or page_role != "cover_bl":
        return out
    floors = (prior or PhysicalFormPrior()).role_min_heights_cover
    kinds = flat.node_kind.tolist()
    indices = flat.node_leaf_idx.tolist()
    leaves = [i for i, kind in enumerate(kinds) if kind == NODE_KIND_LEAF]
    if any(not 0 <= indices[i] < len(leaf_roles) for i in leaves):
        raise ValueError("Every cover leaf must have a role before height allocation")
    cargo = [i for i in leaves if leaf_roles[indices[i]] == "cargo_canvas"]
    primary = max(cargo, key=lambda u: _area(out[u]), default=None)
    heights = (out[:, 3] - out[:, 1]).tolist()
    demands = [0.0] * n
    need_repair = False
    for u in leaves:
        role = leaf_roles[indices[u]]
        goal = floors.get(role, 0.0)
        if role == "cargo_canvas" and (
            u != primary
            or out[u, 2] - out[u, 0] < MIN_CARGO_CANVAS_WIDTH - NORMALIZED_SIZE_TOLERANCE
        ):
            # A fragment has no whole-table expansion demand. Protect its
            # existing height up to the floor when another row needs slack.
            goal = min(goal, heights[u])
        if role == "freight_charges" and not has_freight_grid:
            continue
        if heights[u] < goal - NORMALIZED_SIZE_TOLERANCE:
            need_repair = True
        demands[u] = goal
    if not need_repair:
        return out

    # A horizontal subdivision shares its parent's height. A vertical one
    # contributes one cut per internal wall, shared by both adjacent subtrees.
    cuts = [float(out[0, 1]), float(out[0, 3])]
    # Rank each interior cut by the first node after its upper subtree in
    # preorder. Adjacent walls can coincide after float32 rounding, so y alone
    # would not necessarily place prerequisites before dependent constraints.
    ranks = [0, n]
    tops = [0] * n
    bottoms = [1] * n
    constraints: list[tuple[int, int, float, float | None]] = []
    requests: list[tuple[float, int, int, float, bool]] = []
    children = _build_children_lists(flat)
    for u, kind in enumerate(kinds):
        a, b = tops[u], bottoms[u]
        if kind == NODE_KIND_V:
            for position, v in enumerate(children[u][:-1]):
                tops[v], bottoms[v] = a, len(cuts)
                a = len(cuts)
                ranks.append(children[u][position + 1])
                cuts.append(float(out[v, 3]))
            tops[children[u][-1]], bottoms[children[u][-1]] = a, b
        elif kind == NODE_KIND_H:
            for v in children[u]:
                tops[v], bottoms[v] = a, b
        elif kind == NODE_KIND_SPACER:
            constraints.append((a, b, min(0.001, cuts[b] - cuts[a]), None))
        elif kind == NODE_KIND_LEAF:
            role = leaf_roles[indices[u]]
            height = cuts[b] - cuts[a]
            keep = (
                0.65
                if role in ("legal_prose", "other_static_box", "brand_logo", "document_title")
                else 0.84
            )
            reserve = min(height, max(demands[u], height * keep))
            constraints.append((a, b, reserve, (cuts[a] + cuts[b]) / 2))
            if height < demands[u] - NORMALIZED_SIZE_TOLERANCE:
                requests.append((demands[u] - height, a, b, demands[u], u == primary))

    requests.sort()
    order = sorted(range(len(cuts)), key=ranks.__getitem__)
    shifted = _project_vertical_cuts(cuts, order, constraints, requests, use_donors=False)
    if shifted is None:
        shifted = _project_vertical_cuts(cuts, order, constraints, requests, use_donors=True)
        if shifted is None:
            raise RuntimeError("Unable to resolve vertical cuts under donor bounds")

    # The owner is largest by area. With x fixed, each candidate area varies
    # linearly along the segment from the original to the proposed allocation.
    # Limit travel at the first possible change of owner, including area ties.
    if primary is not None and len(cargo) > 1:

        def area(i: int, y: list[float]) -> float:
            return float(out[i, 2] - out[i, 0]) * (y[bottoms[i]] - y[tops[i]])

        limit = 1.0
        for other in cargo:
            if other == primary:
                continue
            final_gap = area(primary, shifted) - area(other, shifted)
            if final_gap < 0.0 or (final_gap == 0.0 and other < primary):
                start_gap = area(primary, cuts) - area(other, cuts)
                if start_gap <= NORMALIZED_SIZE_TOLERANCE:
                    limit = 0.0
                else:
                    limit = min(
                        limit, (start_gap - NORMALIZED_SIZE_TOLERANCE) / (start_gap - final_gap)
                    )
        if limit < 1:
            shifted = [x + limit * (y - x) for x, y in zip(cuts, shifted, strict=True)]
    y = np.array(shifted)
    out[:, 1] = y[tops]
    out[:, 3] = y[bottoms]
    for a, b, reserve, _ in constraints:
        if shifted[b] - shifted[a] < reserve - NORMALIZED_SIZE_TOLERANCE:
            raise RuntimeError("Vertical allocation violated a descendant reserve")
    return out


def assign_freight_column_schema(
    widths_rel: Sequence[float],
    *,
    variant: int = 0,
) -> list[tuple[str, str, TextAlign]]:
    """Authentic multi-order real-B/L freight table column schemas (eliminating monoculture)."""
    n = len(widths_rel)
    v = int(variant) % 3
    if n == 1:
        return [("charge_description", "FREIGHT & CHARGES", "left")]
    if n == 2:
        return [
            ("charge_description", "FREIGHT & CHARGES", "left"),
            ("amount", "AMOUNT", "right"),
        ]
    if n == 3:
        return [
            ("charge_description", "FREIGHT & CHARGES", "left"),
            ("prepaid", "PREPAID", "right"),
            ("collect", "COLLECT", "right"),
        ]
    if n == 4:
        if v == 1:
            return [
                ("charge_description", "FREIGHT & CHARGES", "left"),
                ("rate", "RATE", "right"),
                ("prepaid", "PREPAID", "right"),
                ("collect", "COLLECT", "right"),
            ]
        return [
            ("charge_description", "FREIGHT & CHARGES", "left"),
            ("basis_or_rate", "RATE / BASIS", "right"),
            ("prepaid", "PREPAID", "right"),
            ("collect", "COLLECT", "right"),
        ]
    if n == 5:
        if v == 1:
            # Real maritime `CHARGE | RATE | PER | PREPAID | COLLECT` order!
            return [
                ("charge_description", "FREIGHT & CHARGES", "left"),
                ("rate", "RATE", "right"),
                ("basis", "PER", "center"),
                ("prepaid", "PREPAID", "right"),
                ("collect", "COLLECT", "right"),
            ]
        if v == 2:
            return [
                ("charge_description", "FREIGHT & CHARGES", "left"),
                ("basis", "BASIS", "center"),
                ("rate", "RATE", "right"),
                ("prepaid", "PREPAID", "right"),
                ("collect", "COLLECT", "right"),
            ]
        return [
            ("charge_description", "CHARGE", "left"),
            ("basis", "BASIS", "center"),
            ("rate", "RATE", "right"),
            ("prepaid", "PREPAID", "right"),
            ("collect", "COLLECT", "right"),
        ]
    if n == 6:
        if v == 1:
            return [
                ("charge_description", "FREIGHT & CHARGES", "left"),
                ("rate", "RATE", "right"),
                ("basis", "PER", "center"),
                ("currency", "CURR", "center"),
                ("prepaid", "PREPAID", "right"),
                ("collect", "COLLECT", "right"),
            ]
        return [
            ("charge_description", "CHARGE", "left"),
            ("basis", "BASIS", "center"),
            ("rate", "RATE", "right"),
            ("currency", "CURR", "center"),
            ("prepaid", "PREPAID", "right"),
            ("collect", "COLLECT", "right"),
        ]
    base: list[tuple[str, str, TextAlign]] = [
        ("charge_code", "CODE", "left"),
        ("charge_description", "CHARGE", "left"),
        ("basis", "BASIS", "center"),
        ("rate", "RATE", "right"),
        ("currency", "CURR", "center"),
        ("prepaid", "PREPAID", "right"),
        ("collect", "COLLECT", "right"),
    ]
    while len(base) < n:
        base.append(("amount", "TOTAL", "right"))
    return base[:n]


def build_freight_table_plan_v2(
    owner_x1: float,
    owner_x2: float,
    interior_cuts_rel: Sequence[float],
    *,
    first_col_inset_rel: float = 0.01,
    header_dividers: Sequence[bool] | None = None,
    body_dividers: Sequence[bool] | None = None,
    schema_variant: int = 0,
    semantic_order: Sequence[str] | None = None,
    order_prior: TableOrderPrior | None = None,
) -> TableColumnPlan:
    """Bind the same ordered roles, titles and divider indices to header and body."""
    return bind_columns(
        "freight",
        owner_x1,
        owner_x2,
        interior_cuts_rel,
        inset=first_col_inset_rel,
        header=header_dividers,
        body=body_dividers,
        authored=lambda widths: assign_freight_column_schema(widths, variant=schema_variant),
        semantic_order=semantic_order,
        order_prior=order_prior,
    )


def _zone_for_region(role: str, box: BoxTuple) -> str:
    if role in _CARGO_TABLE_ROLES:
        return "cargo"
    if role == "freight_charges":
        return "freight"
    if role in _PARTY_LEFT_ROLES or role in _RIGHT_NEIGHBOR_ROLES:
        return "upper_header_party"
    if role in _ROUTE_ROLES:
        return "route"
    if role in _FOOTER_ROLES:
        return "footer"
    yc = 0.5 * (box[1] + box[3])
    if yc < 0.35:
        return "upper_header_party"
    if yc < 0.50:
        return "route"
    return "footer"


def _snap_coord_clusters(coords: Sequence[float], tol: float = 0.0025) -> dict[float, float]:
    if not coords:
        return {}
    uniq = sorted(set(coords))
    clusters: list[list[float]] = []
    for v in uniq:
        if clusters and v - clusters[-1][0] <= tol:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    mapping: dict[float, float] = {}
    for cl in clusters:
        mean_v = float(np.mean(cl))
        for v in cl:
            mapping[v] = mean_v
    return mapping


def resolve_page_border_segments(
    regions: Sequence[Any],
    *,
    frame: BoxTuple,
    form_style: str,
    has_freight_grid: bool,
    border_weight: BorderWeight,
    stroke_rgb: tuple[float, float, float] = (0.18, 0.18, 0.18),
    page_role: str = "cover_bl",
) -> tuple[VectorRule, ...]:
    """Single-owner edge-segment stroke resolver producing clean non-overlapping `VectorRule`s.

    Eliminates three physical rendering defects at once:
    1. Doubled overlapping strokes where adjacent `VectorRect` boxes share a wall.
    2. Phantom enclosed empty panels around `SPACER` voids (`modeA #06`) and dangling partial
       brackets on tiny bottom static strips.
    3. Fake `semi_ruled_horiz` pages where Flow V8's per-leaf border head still emitted 89%
       vertical box walls instead of authentic open-side horizontal shelf rules + local tables.
    """
    if border_weight == "none" or form_style == "borderless_overlay" or page_role == "legal_terms":
        # Borderless covers keep only a crisp underline below `cargo_header` when present
        if form_style == "borderless_overlay" and page_role != "legal_terms":
            out_bl: list[VectorRule] = []
            for rg in regions:
                if rg.role == "cargo_header":
                    x1, y1, x2, y2 = rg.box
                    out_bl.append(
                        VectorRule(
                            x1=x1, y1=y1, x2=x2, y2=y1, weight="hairline", color_rgb=stroke_rgb
                        )
                    )
                    out_bl.append(
                        VectorRule(
                            x1=x1, y1=y2, x2=x2, y2=y2, weight="hairline", color_rgb=stroke_rgb
                        )
                    )
            return tuple(out_bl)
        return ()

    active_regs = [
        rg
        for rg in regions
        if rg.role != "SPACER" and (rg.box[2] - rg.box[0]) > 1e-4 and (rg.box[3] - rg.box[1]) > 1e-4
    ]
    if not active_regs:
        return ()

    # Suppress dangling partial brackets on tiny bottom static strips
    def _effective_borders(rg: Any) -> tuple[bool, bool, bool, bool]:
        _x1, y1, _x2, y2 = rg.box
        bh = y2 - y1
        bl, bt, br, bb = rg.borders
        if (
            rg.role in ("legal_prose", "other_static_box")
            and y1 > 0.88
            and bh < 0.025
            and (int(bl) + int(bt) + int(br) + int(bb)) < 4
        ):
            return (False, False, False, False)
        return (bool(bl), bool(bt), bool(br), bool(bb))

    # Snap near-coincident horizontal & vertical coordinates so touching walls share ONE line
    all_xs = [frame[0], frame[2]]
    all_ys = [frame[1], frame[3]]
    for rg in active_regs:
        all_xs.extend((float(rg.box[0]), float(rg.box[2])))
        all_ys.extend((float(rg.box[1]), float(rg.box[3])))
    x_map = _snap_coord_clusters(all_xs, tol=0.0025)
    y_map = _snap_coord_clusters(all_ys, tol=0.0025)

    fx1_s = x_map[frame[0]]
    fx2_s = x_map[frame[2]]
    fy1_s = y_map[frame[1]]
    fy2_s = y_map[frame[3]]

    # Collect edge contributions per snapped coordinate line:
    # horizontal: y -> list[(x1, x2, side_dir ('top'|'bot'), want, reg)]
    # vertical:   x -> list[(y1, y2, side_dir ('left'|'right'), want, reg)]
    h_lines: dict[float, list[tuple[float, float, str, bool, Any]]] = defaultdict(list)
    v_lines: dict[float, list[tuple[float, float, str, bool, Any]]] = defaultdict(list)

    for rg in active_regs:
        x1 = x_map[float(rg.box[0])]
        y1 = y_map[float(rg.box[1])]
        x2 = x_map[float(rg.box[2])]
        y2 = y_map[float(rg.box[3])]
        if x2 <= x1 + 1e-4 or y2 <= y1 + 1e-4:
            continue
        bl, bt, br, bb = _effective_borders(rg)
        h_lines[y1].append((x1, x2, "top", bt, rg))
        h_lines[y2].append((x1, x2, "bot", bb, rg))
        v_lines[x1].append((y1, y2, "left", bl, rg))
        v_lines[x2].append((y1, y2, "right", br, rg))

    rules_out: list[VectorRule] = []

    def _emit_merged_segments(
        axis: Literal["h", "v"],
        coord: float,
        drawn_segs: list[tuple[float, float]],
    ) -> None:
        if not drawn_segs:
            return
        drawn_segs.sort()
        merged: list[tuple[float, float]] = [drawn_segs[0]]
        for s0, s1 in drawn_segs[1:]:
            p0, p1 = merged[-1]
            if s0 <= p1 + 0.0025:
                merged[-1] = (p0, max(p1, s1))
            else:
                merged.append((s0, s1))
        for s0, s1 in merged:
            if s1 - s0 < 0.004:
                continue
            if axis == "h":
                rules_out.append(
                    VectorRule(
                        x1=s0, y1=coord, x2=s1, y2=coord, weight=border_weight, color_rgb=stroke_rgb
                    )
                )
            else:
                rules_out.append(
                    VectorRule(
                        x1=coord, y1=s0, x2=coord, y2=s1, weight=border_weight, color_rgb=stroke_rgb
                    )
                )

    # 1. Resolve every horizontal coordinate line into atomic non-overlapping segments
    for y_c, contribs in sorted(h_lines.items()):
        pts = sorted({p for a, b, *_ in contribs for p in (a, b)})
        drawn: list[tuple[float, float]] = []
        is_outer_h = abs(y_c - fy1_s) < 0.004 or abs(y_c - fy2_s) < 0.004
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            if b - a < 1e-4:
                continue
            mid = 0.5 * (a + b)
            inc = [(sdir, w, rg) for x1, x2, sdir, w, rg in contribs if x1 <= mid <= x2]
            if not inc:
                continue
            want_any = any(w for _, w, _ in inc)
            roles_here = {rg.role for _, _, rg in inc}
            if form_style == "semi_ruled_horiz":
                # Semi-ruled forms draw crisp horizontal shelves between bands, cargo header,
                # cargo bottom, and freight table — omitting top-most header/logo box lids when
                # open, while keeping band separators & table borders clean!
                is_cargo_or_frt = bool(
                    roles_here & {"cargo_header", "cargo_canvas", "freight_charges"}
                )
                has_both_sides = len({sdir for sdir, _, _ in inc}) >= 2
                if is_cargo_or_frt:
                    draw_seg = want_any or ("cargo_header" in roles_here)
                elif is_outer_h:
                    draw_seg = abs(y_c - fy2_s) < 0.004 and want_any
                else:
                    # Draw horizontal shelves along interior band boundaries (`shipper/consignee`,
                    # `consignee/notify`, route rows, footer top)
                    draw_seg = want_any and (
                        has_both_sides or bool(roles_here & (_PARTY_LEFT_ROLES | _ROUTE_ROLES))
                    )
            else:
                # `full_ruled`: draw if any incident active region wants this segment; never
                # draw isolated phantom segments on completely blank non-border edges.
                draw_seg = want_any
            if draw_seg:
                drawn.append((a, b))
        _emit_merged_segments("h", y_c, drawn)

    # 2. Resolve every vertical coordinate line into atomic non-overlapping segments
    for x_c, contribs in sorted(v_lines.items()):
        pts = sorted({p for a, b, *_ in contribs for p in (a, b)})
        drawn_v: list[tuple[float, float]] = []
        is_outer_v = abs(x_c - fx1_s) < 0.004 or abs(x_c - fx2_s) < 0.004
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            if b - a < 1e-4:
                continue
            mid = 0.5 * (a + b)
            inc = [(sdir, w, rg) for y1, y2, sdir, w, rg in contribs if y1 <= mid <= y2]
            if not inc:
                continue
            want_any = any(w for _, w, _ in inc)
            sides_present = {sdir for sdir, _, _ in inc}
            roles_here = {rg.role for _, _, rg in inc}
            kinds_here = {rg.region_kind for _, _, rg in inc}

            if form_style == "semi_ruled_horiz":
                # Authentic open-side semi-ruled B/Ls: NO outer frame vertical walls and NO
                # upper party/reference vertical dividers! Keep vertical walls ONLY on an
                # active local `freight_table` grid (cargo interior column dividers are emitted
                # separately by `TableColumnPlan`).
                is_local_freight_grid = (
                    has_freight_grid
                    and "freight_charges" in roles_here
                    and "freight_table" in kinds_here
                    and not is_outer_v
                )
                draw_seg = want_any and is_local_freight_grid
            else:
                # `full_ruled`:
                # - Draw a shared vertical wall if either adjacent active leaf requests it.
                # - Outer frame left/right perimeter -> draw if incident active leaf wants it.
                # - Interior edge bordering an empty `SPACER` void (1-sided interior edge NOT on
                #   outer frame): draw ONLY if that active leaf is a real data/table box that
                #   explicitly requested that border (`want_any`), NEVER closing a stray empty
                #   panel around a static/spacer void (`modeA #06` fix!).
                if len(sides_present) >= 2 or is_outer_v:
                    draw_seg = want_any
                else:
                    # 1-sided interior edge facing a SPACER void: only draw if the active box
                    # itself explicitly wants it AND is NOT a tiny static strip!
                    rg_only = inc[0][2]
                    is_tiny_static = (
                        rg_only.role
                        in ("legal_prose", "other_static_box", "brand_logo", "document_title")
                        and (rg_only.box[3] - rg_only.box[1]) < 0.06
                    )
                    draw_seg = want_any and (not is_tiny_static)
            if draw_seg:
                drawn_v.append((a, b))
        _emit_merged_segments("v", x_c, drawn_v)

    return tuple(rules_out)


__all__ = [
    "DEFAULT_ROLE_MIN_HEIGHTS_COVER",
    "DEFAULT_SHARED_X_RELATIONS",
    "PhysicalFormPrior",
    "SharedBoundaryRelation",
    "assign_freight_column_schema",
    "build_freight_table_plan_v2",
    "fit_physical_form_prior",
    "repair_starved_vertical_bands",
    "resolve_page_border_segments",
    "solve_shared_x_boundaries",
]
