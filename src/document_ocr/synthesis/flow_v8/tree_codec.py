"""Stage 0B: Lossless canonicalization, exact reversible proportion codecs, and tree walker.

Fixes defects D3 and D4 from the independent cross-check permanently:
1. Lossless same-axis flattening (`V(V(a, b), c) -> V(a, b, c)`) with exact float64 product
   ratios (max box difference <= 1e-12).
2. Exact mathematically invertible centered log-ratio proportion codec:
       z_i = log(p_i) - mean_j(log(p_j))   <==>   p_i = softmax(z)_i
   with ZERO affine floor squeeze and ZERO arbitrary clipping.
3. Unbounded structural `sib_pos` and `depth` for `prev_sib_mask` and depth-level tree traversal
   (clamping happens ONLY inside neural embedding tables, NEVER inside geometry resolution!).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from document_ocr.synthesis.flow_v8.schema import BoxTuple, GuillotineNode

NODE_KIND_PAD: int = 0
NODE_KIND_V: int = 1
NODE_KIND_H: int = 2
NODE_KIND_LEAF: int = 3
NODE_KIND_SPACER: int = 4

NODE_KIND_STR_TO_ID: dict[str, int] = {
    "V": NODE_KIND_V,
    "H": NODE_KIND_H,
    "leaf": NODE_KIND_LEAF,
    "spacer": NODE_KIND_SPACER,
}

CLR_MIN_POSITIVE: float = 1e-9


def normalize_positive_ratios(ratios: Sequence[float] | np.ndarray) -> tuple[float, ...]:
    """Validate strictly positive ratios and normalize them in float64 to sum to 1.0."""
    arr = np.asarray(ratios, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Ratios sequence must be non-empty")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError(f"All split ratios must be finite and strictly positive, got {ratios}")
    total = float(arr.sum())
    if total <= 0.0:
        raise ValueError(f"Sum of split ratios must be positive, got {total}")
    norm = arr / total
    return tuple(float(v) for v in norm)


def canonicalize_tree(node: GuillotineNode) -> GuillotineNode:
    """Losslessly canonicalize a Guillotine tree by flattening consecutive same-axis splits.

    Also coalesces consecutive sibling spacers inside the same split into one spacer with
    summed ratio. Preserves every leaf box to float64 machine precision (<= 1e-12).
    """
    if node.kind in ("leaf", "spacer"):
        return node

    norm_ratios = normalize_positive_ratios(node.ratios)
    flat_children: list[GuillotineNode] = []
    flat_ratios: list[float] = []

    for child, ratio in zip(node.children, norm_ratios, strict=True):
        canon_child = canonicalize_tree(child)
        if canon_child.kind == node.kind:
            child_norm = normalize_positive_ratios(canon_child.ratios)
            for grand_child, grand_ratio in zip(canon_child.children, child_norm, strict=True):
                _append_coalescing_spacer(
                    flat_children, flat_ratios, grand_child, ratio * grand_ratio
                )
        else:
            _append_coalescing_spacer(flat_children, flat_ratios, canon_child, ratio)

    if len(flat_children) == 1:
        return flat_children[0]

    return GuillotineNode(
        kind=node.kind,
        ratios=normalize_positive_ratios(flat_ratios),
        children=tuple(flat_children),
    )


def _append_coalescing_spacer(
    children: list[GuillotineNode],
    ratios: list[float],
    child: GuillotineNode,
    ratio: float,
) -> None:
    if child.kind == "spacer" and children and children[-1].kind == "spacer":
        ratios[-1] += ratio
    else:
        children.append(child)
        ratios.append(ratio)


def resolve_tree_boxes(
    node: GuillotineNode,
    frame: BoxTuple,
) -> dict[int, BoxTuple]:
    """Resolve every leaf index in `node` to its exact normalized box inside `frame`."""
    out: dict[int, BoxTuple] = {}
    _walk_resolve_boxes(node, frame, out)
    return out


def _walk_resolve_boxes(
    node: GuillotineNode,
    frame: BoxTuple,
    out: dict[int, BoxTuple],
) -> None:
    if node.kind == "leaf":
        assert node.leaf_idx is not None
        if node.leaf_idx in out:
            raise ValueError(f"Duplicate leaf_idx {node.leaf_idx} in Guillotine tree")
        out[node.leaf_idx] = frame
        return
    if node.kind == "spacer":
        return

    fx1, fy1, fx2, fy2 = frame
    norm_ratios = normalize_positive_ratios(node.ratios)
    if node.kind == "V":
        cursor = fy1
        span = fy2 - fy1
        for idx, (child, ratio) in enumerate(zip(node.children, norm_ratios, strict=True)):
            nxt = fy2 if idx == len(node.children) - 1 else cursor + ratio * span
            _walk_resolve_boxes(child, (fx1, cursor, fx2, nxt), out)
            cursor = nxt
    else:
        cursor = fx1
        span = fx2 - fx1
        for idx, (child, ratio) in enumerate(zip(node.children, norm_ratios, strict=True)):
            nxt = fx2 if idx == len(node.children) - 1 else cursor + ratio * span
            _walk_resolve_boxes(child, (cursor, fy1, nxt, fy2), out)
            cursor = nxt


def encode_proportions_clr(ratios: Sequence[float]) -> np.ndarray:
    """Exact invertible centered log-ratio encoder for positive simplex shares."""
    norm = np.asarray(normalize_positive_ratios(ratios), dtype=np.float64)
    if np.any(norm < CLR_MIN_POSITIVE):
        raise ValueError(
            f"Ratio below numerical safety floor {CLR_MIN_POSITIVE}: min={float(norm.min())}"
        )
    logs = np.log(norm)
    return logs - float(logs.mean())


def decode_proportions_clr(logits: np.ndarray) -> np.ndarray:
    """Exact inverse of `encode_proportions_clr`: stable softmax over the last axis."""
    arr = np.asarray(logits, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite logits passed to decode_proportions_clr")
    shifted = arr - np.max(arr, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def encode_proportions_slack(
    ratios: Sequence[float],
    min_shares: Sequence[float],
) -> np.ndarray:
    """Exact invertible centered log-ratio encoder for residual slack `(p_i - m_i) / (1 - sum m)`.

    Fails loudly if any child violates `p_i > m_i` or `sum(m) >= 1.0` — never silently clamps!
    """
    p = np.asarray(normalize_positive_ratios(ratios), dtype=np.float64)
    m = np.asarray(min_shares, dtype=np.float64)
    if p.shape != m.shape:
        raise ValueError(f"Shape mismatch between ratios {p.shape} and min_shares {m.shape}")
    if np.any(m < 0.0) or float(m.sum()) >= 1.0 - 1e-9:
        raise ValueError(f"Invalid min_shares summing to {float(m.sum())}")
    residual = p - m
    if np.any(residual <= CLR_MIN_POSITIVE):
        raise ValueError(
            f"Observed ratios violate min_shares: min(p - m) = {float(residual.min())}"
        )
    return encode_proportions_clr(residual / float(residual.sum()))


def decode_proportions_slack(
    logits: np.ndarray,
    min_shares: Sequence[float],
) -> np.ndarray:
    """Exact inverse of `encode_proportions_slack`: `m_i + (1 - sum m) * softmax(logits)_i`."""
    m = np.asarray(min_shares, dtype=np.float64)
    if np.any(m < 0.0) or float(m.sum()) >= 1.0 - 1e-9:
        raise ValueError(f"Invalid min_shares summing to {float(m.sum())}")
    slack = decode_proportions_clr(logits)
    return m + (1.0 - float(m.sum())) * slack


@dataclass(frozen=True, slots=True)
class FlattenedTreeArrays:
    """Unbounded-order flattened representation of a Guillotine tree for Stage-2 tensor packing."""

    node_kind: np.ndarray  # [N] int64 in {1:V, 2:H, 3:leaf, 4:spacer}
    node_parent: np.ndarray  # [N] int64 (-1 for root)
    node_sib_pos: np.ndarray  # [N] int64 UNBOUNDED sibling ordinal 0..C-1
    node_depth: np.ndarray  # [N] int64 UNBOUNDED tree depth 0..D
    node_leaf_idx: np.ndarray  # [N] int64 (-1 for non-leaf)
    node_clr_logit: np.ndarray  # [N] float32 exact CLR logit (0.0 for root)
    node_ratio: np.ndarray  # [N] float64 exact stored share (1.0 for root)
    max_depth: int
    max_branching: int


def flatten_tree_unbounded(node: GuillotineNode) -> FlattenedTreeArrays:
    """Flatten `node` in pre-order preserving exact unbounded `sib_pos`, `depth`, and CLR logits."""
    kinds: list[int] = []
    parents: list[int] = []
    sib_positions: list[int] = []
    depths: list[int] = []
    leaf_indices: list[int] = []
    clr_logits: list[float] = []
    ratios: list[float] = []
    max_branching = 0

    def _visit(
        curr: GuillotineNode,
        parent_idx: int,
        sib_pos: int,
        depth: int,
        logit: float,
        ratio: float,
    ) -> None:
        nonlocal max_branching
        my_idx = len(kinds)
        kinds.append(NODE_KIND_STR_TO_ID[curr.kind])
        parents.append(parent_idx)
        sib_positions.append(sib_pos)
        depths.append(depth)
        leaf_indices.append(-1 if curr.leaf_idx is None else int(curr.leaf_idx))
        clr_logits.append(float(logit))
        ratios.append(float(ratio))

        if curr.kind in ("V", "H"):
            n_kids = len(curr.children)
            if n_kids > max_branching:
                max_branching = n_kids
            norm_r = normalize_positive_ratios(curr.ratios)
            child_clr = encode_proportions_clr(norm_r)
            for c_pos, (child, c_logit, c_ratio) in enumerate(
                zip(curr.children, child_clr, norm_r, strict=True)
            ):
                _visit(child, my_idx, c_pos, depth + 1, float(c_logit), float(c_ratio))

    _visit(node, -1, 0, 0, 0.0, 1.0)
    depth_arr = np.asarray(depths, dtype=np.int64)
    return FlattenedTreeArrays(
        node_kind=np.asarray(kinds, dtype=np.int64),
        node_parent=np.asarray(parents, dtype=np.int64),
        node_sib_pos=np.asarray(sib_positions, dtype=np.int64),
        node_depth=depth_arr,
        node_leaf_idx=np.asarray(leaf_indices, dtype=np.int64),
        node_clr_logit=np.asarray(clr_logits, dtype=np.float32),
        node_ratio=np.asarray(ratios, dtype=np.float64),
        max_depth=int(depth_arr.max()) if len(depth_arr) else 0,
        max_branching=max_branching,
    )


def vectorized_guillotine_walk(
    node_kind: torch.Tensor,
    node_parent: torch.Tensor,
    node_sib_pos: torch.Tensor,
    node_depth: torch.Tensor,
    node_mask: torch.Tensor,
    node_logits: torch.Tensor,
    frame: torch.Tensor,
) -> torch.Tensor:
    """Differentiable, unbounded-order batched Guillotine tree walk in PyTorch.

    Args:
        node_kind: `[B, N]` int64 (`0=PAD, 1=V, 2=H, 3=leaf, 4=spacer`).
        node_parent: `[B, N]` int64 (`-1` for root or pad).
        node_sib_pos: `[B, N]` int64 **UNBOUNDED** sibling order `0..C-1` (never clamped!).
        node_depth: `[B, N]` int64 **UNBOUNDED** node depth `0..D` (never clamped!).
        node_mask: `[B, N]` bool (`True` for real tree nodes).
        node_logits: `[B, N]` float32 exact CLR sibling logits (zeroed for pad/root).
        frame: `[B, 4]` float32 outer page frame `(fx1, fy1, fx2, fy2)`.

    Returns:
        `[B, N, 4]` float32 resolved boxes for every active node (zero for padded nodes).
    """
    if node_kind.ndim != 2:
        raise ValueError(f"Expected 2D node_kind [B, N], got shape {tuple(node_kind.shape)}")
    bsz, n_nodes = node_kind.shape
    device = node_logits.device
    dtype = node_logits.dtype

    # 1. Exact sibling softmax over ALL siblings sharing the same valid parent (no floor!).
    valid_child = node_mask & (node_parent >= 0)
    same_parent = (
        (node_parent.unsqueeze(2) == node_parent.unsqueeze(1))
        & valid_child.unsqueeze(2)
        & valid_child.unsqueeze(1)
    )
    eye = torch.eye(n_nodes, device=device, dtype=torch.bool).unsqueeze(0)
    # Guarantee every row has >= 1 unmasked entry so logsumexp backward never hits NaN.
    has_sib = same_parent.any(dim=-1)
    sib_mask_safe = same_parent | (~has_sib.unsqueeze(-1) & eye)

    logits_clean = torch.where(valid_child, node_logits, torch.zeros_like(node_logits))
    sib_logits = logits_clean.unsqueeze(1).expand(bsz, n_nodes, n_nodes)
    neg_inf = torch.finfo(dtype).min
    masked_sib_logits = torch.where(sib_mask_safe, sib_logits, torch.full_like(sib_logits, neg_inf))
    log_denom = torch.logsumexp(masked_sib_logits, dim=-1)
    shares = torch.where(
        valid_child, torch.exp(logits_clean - log_denom), torch.ones_like(logits_clean)
    )

    # 2. Exact prefix sum over strictly preceding siblings using UNBOUNDED `node_sib_pos`.
    prev_sib_mask = same_parent & (node_sib_pos.unsqueeze(1) < node_sib_pos.unsqueeze(2))
    starts = torch.bmm(prev_sib_mask.to(dtype), shares.unsqueeze(-1)).squeeze(-1)
    ends = torch.clamp(starts + shares, max=1.0)
    starts = torch.where(valid_child, starts, torch.zeros_like(starts))
    ends = torch.where(valid_child, ends, torch.ones_like(ends))

    # 3. Depth-by-depth vectorized walk up to the true maximum depth in this batch (unbounded!).
    max_depth = int(torch.where(node_mask, node_depth, torch.zeros_like(node_depth)).max().item())
    safe_parent = node_parent.clamp(min=0)
    parent_kind = torch.gather(node_kind, 1, safe_parent)
    parent_is_v = parent_kind == NODE_KIND_V

    boxes = torch.zeros((bsz, n_nodes, 4), device=device, dtype=dtype)
    root_mask = node_mask & (node_depth == 0)
    boxes = torch.where(root_mask.unsqueeze(-1), frame.unsqueeze(1).expand(bsz, n_nodes, 4), boxes)

    for depth in range(1, max_depth + 1):
        at_depth = node_mask & (node_depth == depth)
        if not bool(at_depth.any().item()):
            continue
        p_boxes = torch.gather(boxes, 1, safe_parent.unsqueeze(-1).expand(bsz, n_nodes, 4))
        px1, py1, px2, py2 = p_boxes.unbind(dim=-1)
        pw = px2 - px1
        ph = py2 - py1

        v_box = torch.stack([px1, py1 + starts * ph, px2, py1 + ends * ph], dim=-1)
        h_box = torch.stack([px1 + starts * pw, py1, px1 + ends * pw, py2], dim=-1)
        resolved = torch.where(parent_is_v.unsqueeze(-1), v_box, h_box)
        boxes = torch.where(at_depth.unsqueeze(-1), resolved, boxes)

    return torch.where(node_mask.unsqueeze(-1), boxes, torch.zeros_like(boxes))


def verify_tree_roundtrip_single(
    node: GuillotineNode,
    frame: BoxTuple,
    *,
    atol: float = 1e-5,
) -> tuple[float, dict[int, BoxTuple]]:
    """Round-trip `node` through `flatten_tree_unbounded` + float32 `vectorized_guillotine_walk`.

    Returns `(max_abs_diff, walked_leaf_boxes)` and fails loudly if drift exceeds `atol` or
    any pair of leaf boxes overlaps.
    """
    direct = resolve_tree_boxes(node, frame)
    flat = flatten_tree_unbounded(node)
    n_nodes = len(flat.node_kind)

    walked = vectorized_guillotine_walk(
        node_kind=torch.from_numpy(flat.node_kind).unsqueeze(0),
        node_parent=torch.from_numpy(flat.node_parent).unsqueeze(0),
        node_sib_pos=torch.from_numpy(flat.node_sib_pos).unsqueeze(0),
        node_depth=torch.from_numpy(flat.node_depth).unsqueeze(0),
        node_mask=torch.ones((1, n_nodes), dtype=torch.bool),
        node_logits=torch.from_numpy(flat.node_clr_logit).unsqueeze(0),
        frame=torch.tensor([frame], dtype=torch.float32),
    )[0].numpy()

    walked_leaves: dict[int, BoxTuple] = {}
    max_diff = 0.0
    for idx in range(n_nodes):
        if flat.node_kind[idx] == NODE_KIND_LEAF:
            leaf_i = int(flat.node_leaf_idx[idx])
            box = tuple(float(v) for v in walked[idx])
            walked_leaves[leaf_i] = box  # type: ignore[assignment]
            ref = direct[leaf_i]
            for a, b in zip(box, ref, strict=True):
                diff = abs(a - b)
                if diff > max_diff:
                    max_diff = diff

    if set(walked_leaves.keys()) != set(direct.keys()):
        raise AssertionError("Leaf set mismatch between direct decode and vectorized walk")
    if max_diff > atol:
        raise AssertionError(
            f"Tree codec roundtrip drift {max_diff:.3e} exceeded tolerance {atol:.1e}"
        )

    # Verify zero overlap across all resolved leaves
    leaf_list = list(walked_leaves.values())
    for i in range(len(leaf_list)):
        ax1, ay1, ax2, ay2 = leaf_list[i]
        if ax2 <= ax1 or ay2 <= ay1:
            raise AssertionError(f"Non-positive walked leaf box: {leaf_list[i]}")
        for j in range(i + 1, len(leaf_list)):
            bx1, by1, bx2, by2 = leaf_list[j]
            ox = min(ax2, bx2) - max(ax1, bx1)
            oy = min(ay2, by2) - max(ay1, by1)
            if ox > 1e-4 and oy > 1e-4:
                raise AssertionError(
                    f"Overlapping walked leaves {i} and {j}: {leaf_list[i]} vs {leaf_list[j]}"
                )

    return max_diff, walked_leaves


def snap_guillotine_spines(
    flat: FlattenedTreeArrays,
    boxes: np.ndarray,
    *,
    tol_x: float = 0.028,
    tol_y: float = 0.0,
    min_dim: float = 0.012,
    outer_spacer_tol_x: float = 0.045,
) -> np.ndarray:
    """Snap near-coincident interior split spines across sibling bands with affine rescaling.

    Operates strictly on Guillotine parent-child interior split coordinates (`NODE_KIND_H` across X,
    `NODE_KIND_V` across Y) and affinely rescales each child subtree into its snapped span.
    Mathematically guarantees zero overlaps, exact outer-frame tiling, and minimum child extent
    `>= min_dim` whenever any snap is applied.
    """
    n = len(flat.node_kind)
    out = np.array(boxes[:n], dtype=np.float64, copy=True)
    if n <= 1 or (tol_x <= 0.0 and tol_y <= 0.0):
        return out

    children: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        p = int(flat.node_parent[i])
        if 0 <= p < n:
            children[p].append(i)
    for p in range(n):
        children[p].sort(key=lambda idx: int(flat.node_sib_pos[idx]))

    def _collect_cuts(axis_kind: int) -> list[tuple[int, int, float, float, float]]:
        cuts: list[tuple[int, int, float, float, float]] = []
        s_idx = 0 if axis_kind == NODE_KIND_H else 1
        e_idx = 2 if axis_kind == NODE_KIND_H else 3
        for p in range(n):
            if int(flat.node_kind[p]) != axis_kind or len(children[p]) < 2:
                continue
            ch = children[p]
            for k in range(len(ch) - 1):
                c_val = float(out[ch[k], e_idx])
                lo = float(out[ch[k], s_idx]) + min_dim
                hi = float(out[ch[k + 1], e_idx]) - min_dim
                if lo < hi:
                    cuts.append((p, k, c_val, lo, hi))
        return cuts

    def _cluster_targets(
        cuts: list[tuple[int, int, float, float, float]], tol: float
    ) -> dict[tuple[int, int], float]:
        if len(cuts) < 2 or tol <= 0.0:
            return {}
        order = sorted(range(len(cuts)), key=lambda idx: cuts[idx][2])
        clusters: list[list[int]] = []
        for idx in order:
            v = cuts[idx][2]
            if clusters and (v - cuts[clusters[-1][0]][2]) <= tol:
                clusters[-1].append(idx)
            else:
                clusters.append([idx])
        targets: dict[tuple[int, int], float] = {}
        for cl in clusters:
            parents = {cuts[i][0] for i in cl}
            if len(parents) < 2:
                continue
            mean_v = float(np.mean([cuts[i][2] for i in cl]))
            if all(cuts[i][3] <= mean_v <= cuts[i][4] for i in cl):
                for i in cl:
                    targets[(cuts[i][0], cuts[i][1])] = mean_v
        return targets

    def _rescale_subtree(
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
            u_lo = new_lo + ((out[u, s_idx] - old_lo) / old_span) * new_span
            u_hi = new_lo + ((out[u, e_idx] - old_lo) / old_span) * new_span
            out[u, s_idx] = u_lo
            out[u, e_idx] = u_hi
            stack.extend(children[u])

    def _min_leaf_extent(node_idx: int, axis_dim: int) -> float:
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

    def _is_on_root_x_boundary(node_idx: int, side: int) -> bool:
        """Return True iff `node_idx` lies on the root outer X spine (`side=0` L / `2` R)."""
        curr = node_idx
        while curr > 0:
            par = int(flat.node_parent[curr])
            if par < 0:
                break
            if int(flat.node_kind[par]) == NODE_KIND_H:
                ch_p = children[par]
                if not ch_p:
                    return False
                if side == 0 and ch_p[0] != curr:
                    return False
                if side == 2 and ch_p[-1] != curr:
                    return False
            curr = par
        return True

    # NODE_KIND_H splits horizontally across X (dim 0); NODE_KIND_V stacks across Y (dim 1).
    for axis_kind, axis_dim, tol in ((NODE_KIND_H, 0, tol_x), (NODE_KIND_V, 1, tol_y)):
        if tol <= 0.0:
            continue
        cuts = _collect_cuts(axis_kind)
        targets = _cluster_targets(cuts, tol)
        if not targets:
            continue
        by_parent: dict[int, dict[int, float]] = {}
        for (p, k), v in targets.items():
            by_parent.setdefault(p, {})[k] = v
        s_idx = 0 if axis_dim == 0 else 1
        e_idx = 2 if axis_dim == 0 else 3
        for p in sorted(by_parent, key=lambda idx: int(flat.node_depth[idx])):
            ch = children[p]
            old_edges = [float(out[ch[0], s_idx])] + [float(out[c, e_idx]) for c in ch]
            new_edges = list(old_edges)
            for k, tgt in by_parent[p].items():
                new_edges[k + 1] = tgt
            if not all(new_edges[k + 1] - new_edges[k] >= min_dim for k in range(len(ch))):
                continue
            # Preserve nested leaf `min_dim` invariant: never rescale a valid leaf below `min_dim`!
            subtree_safe = True
            for k, c_node in enumerate(ch):
                old_sp = max(old_edges[k + 1] - old_edges[k], 1e-9)
                new_sp = new_edges[k + 1] - new_edges[k]
                if new_sp < old_sp - 1e-9:
                    min_leaf = _min_leaf_extent(c_node, axis_dim)
                    if min_leaf >= min_dim - 1e-9 and (min_leaf * (new_sp / old_sp)) < (
                        min_dim - 1e-9
                    ):
                        subtree_safe = False
                        break
            if subtree_safe:
                for k, c_node in enumerate(ch):
                    if (
                        abs(new_edges[k] - old_edges[k]) > 1e-7
                        or abs(new_edges[k + 1] - old_edges[k + 1]) > 1e-7
                    ):
                        _rescale_subtree(
                            c_node,
                            axis_dim,
                            old_edges[k],
                            old_edges[k + 1],
                            new_edges[k],
                            new_edges[k + 1],
                        )

    # Absorb tiny leading/trailing outer `NODE_KIND_SPACER` margins into their adjacent non-spacer
    # band ONLY when `p` lies strictly on the root X boundary (preventing near-edge penetration!).
    if outer_spacer_tol_x > 0.0:
        frame_x1 = float(out[0, 0])
        frame_x2 = float(out[0, 2])
        for p in sorted(
            (
                i
                for i in range(n)
                if int(flat.node_kind[i]) == NODE_KIND_H and len(children[i]) >= 2
            ),
            key=lambda idx: int(flat.node_depth[idx]),
        ):
            ch = children[p]
            # Right edge: parent lies on strict root right spine and last child is a thin spacer
            if (
                abs(float(out[p, 2]) - frame_x2) <= 1e-6
                and _is_on_root_x_boundary(p, 2)
                and int(flat.node_kind[ch[-1]]) == NODE_KIND_SPACER
                and int(flat.node_kind[ch[-2]]) != NODE_KIND_SPACER
            ):
                sp_w = float(out[ch[-1], 2] - out[ch[-1], 0])
                if 0.0 < sp_w <= outer_spacer_tol_x:
                    adj = ch[-2]
                    old_lo, old_hi = float(out[adj, 0]), float(out[adj, 2])
                    _rescale_subtree(adj, 0, old_lo, old_hi, old_lo, frame_x2)
                    out[ch[-1], 0] = frame_x2
                    out[ch[-1], 2] = frame_x2
            # Left edge: parent lies on strict root left spine and first child is a thin spacer
            if (
                abs(float(out[p, 0]) - frame_x1) <= 1e-6
                and _is_on_root_x_boundary(p, 0)
                and int(flat.node_kind[ch[0]]) == NODE_KIND_SPACER
                and int(flat.node_kind[ch[1]]) != NODE_KIND_SPACER
            ):
                sp_w = float(out[ch[0], 2] - out[ch[0], 0])
                if 0.0 < sp_w <= outer_spacer_tol_x:
                    adj = ch[1]
                    old_lo, old_hi = float(out[adj, 0]), float(out[adj, 2])
                    _rescale_subtree(adj, 0, old_lo, old_hi, frame_x1, old_hi)
                    out[ch[0], 0] = frame_x1
                    out[ch[0], 2] = frame_x1
    return out


__all__ = [
    "CLR_MIN_POSITIVE",
    "NODE_KIND_H",
    "NODE_KIND_LEAF",
    "NODE_KIND_PAD",
    "NODE_KIND_SPACER",
    "NODE_KIND_STR_TO_ID",
    "NODE_KIND_V",
    "FlattenedTreeArrays",
    "canonicalize_tree",
    "decode_proportions_clr",
    "decode_proportions_slack",
    "encode_proportions_clr",
    "encode_proportions_slack",
    "flatten_tree_unbounded",
    "normalize_positive_ratios",
    "resolve_tree_boxes",
    "snap_guillotine_spines",
    "vectorized_guillotine_walk",
    "verify_tree_roundtrip_single",
]
