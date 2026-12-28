"""Stage 0A: Exact-address read-only multi-page compiler for Flow V8 (Guillotine-R38).

Eliminates defects D1 and D2 permanently:
1. Joins `ml-release-12823-v2` `(sha256, page_index)` strictly to `extraction-12823/proposals.jsonl`
   `(source_sha256, source_page_index)` (checking `native_ref` & `proposal_sha256`!), NEVER using
   logical `page_index` as a physical join key.
2. Applies own-page, own-`region_id` V2 grants per individual coordinate (including partial 1-3
   side boxes and `targets.bounds` allocated sides!) and per individual attribute/border side.
3. Preserves independent second-reader provenance from `cell_reviews.jsonl` and
   `attribute_reviews.jsonl` without overwriting V2's refined `freight_table`/`freight_panel` kinds.
4. Separates genuine overlays (`margin_sidebar`, contained `sob_stamp`) into an explicit
   `overlays[]` layer and NEVER silently peels structural roles (`cargo_header`, `vessel_voyage`,
   `signature`, `container_schedule_band`).
5. Extracts exact terminal vs. censored lower-bound table counts, owner-relative interior cuts
   separate from slot-0 text inset, and verified heading gap intervals.
6. Enforces zero `isolation_group_id` / `split_group_id` train-val leakage and explicitly assigns
   every isolation group absent from V7's loader.
7. Emits strictly de-identified numeric JSONL + SHA-256 manifest with ZERO private OCR text.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import replace
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic_core import from_json, to_json

from document_ocr.synthesis.flow_v7.dataset import (
    build_group_disjoint_split,
    iter_v2_records_checked,
    parse_v2_page,
)
from document_ocr.synthesis.flow_v8.schema import (
    DEFAULT_V2_DIR,
    DEFAULT_V2_SUMMARY_SHA256,
    FLOW_V8_PROTOCOL,
    OVERLAY_ELIGIBLE_ROLES,
    TABLE_SLOTS,
    BoxTuple,
    CompiledPageRecord,
    GeomTier,
    GuillotineNode,
    OverlayItem,
    OverlaySide,
    RegionEvidence,
    SplitName,
    SplitOrigin,
    TableGapInterval,
    TableTrackEvidence,
)
from document_ocr.synthesis.flow_v8.table_semantics import parse_heading_order
from document_ocr.synthesis.flow_v8.tree_codec import (
    canonicalize_tree,
    flatten_tree_unbounded,
    resolve_tree_boxes,
    verify_tree_roundtrip_single,
)

DEFAULT_CORPUS_ROOT: Path = Path("data/corpora/r38-flow-v7-20261223")
DEFAULT_EXTRACTION_DIR: Path = DEFAULT_CORPUS_ROOT / "extraction-12823"
DEFAULT_OUTPUT_DIR: Path = Path("artifacts/flow_v8/dataset_r38_v8")
DEFAULT_OUTPUT_DIR_V8_1: Path = Path("artifacts/flow_v8/dataset_r38_v8_1")
DEFAULT_OUTPUT_DIR_V8_2: Path = Path("artifacts/flow_v8/dataset_r38_v8_2")
DEFAULT_OUTPUT_DIR_V8_3: Path = Path("artifacts/flow_v8/dataset_r38_v8_3")
DEFAULT_OUTPUT_DIR_STAGE_B: Path = Path("artifacts/flow_v8/dataset_r38_stage_b")

# Coarse-grid-first cascade (`tol = 0.012 -> 0.009 -> 0.006 -> 0.003`, fixed `min_spacer = 0.014`):
# Preserves 100% of V8.0's clean, row-aligned canonical trees on all pages solvable at `0.012`,
# and invokes tighter tolerances ONLY as a fallback to recover stuck pages without micro-slivers.
CASCADE_TIERS: tuple[tuple[float, float], ...] = (
    (0.012, 0.014),
    (0.009, 0.014),
    (0.006, 0.014),
    (0.003, 0.014),
)
CASCADE_MAX_BRANCHING: int = 24
CASCADE_MAX_DEPTH: int = 8
CASCADE_MAX_NODES: int = 128

ELIGIBLE_LANES: frozenset[str] = frozenset({"development", "known_form"})
ELIGIBLE_SPLITS: frozenset[str] = frozenset({"train", "expansion"})
ELIGIBLE_ROLES: frozenset[str] = frozenset({"F", "R", "L"})

STRICT_MAX_COORD_DISP: float = 0.003
BORDER_KEYS: tuple[str, ...] = ("border_left", "border_top", "border_right", "border_bottom")
PROPOSAL_BORDER_KEYS: tuple[str, ...] = ("left", "top", "right", "bottom")
XY_KEYS: tuple[str, ...] = ("x1", "y1", "x2", "y2")
ADVERSE_INSTANCES: frozenset[str] = frozenset({"compound", "fragment", "artifact"})
ADVERSE_BASES: frozenset[str] = frozenset({"compound", "fragment", "extra"})


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _box_iou(a: BoxTuple, b: BoxTuple) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-9, ua + ub - inter)


def _containment_ratio(inner: BoxTuple, outer: BoxTuple) -> float:
    iw = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    ih = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    area = max(1e-9, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return (iw * ih) / area


def _classify_overlay_side(box: BoxTuple) -> OverlaySide:
    cx = 0.5 * (box[0] + box[2])
    cy = 0.5 * (box[1] + box[3])
    w = box[2] - box[0]
    h = box[3] - box[1]
    if w < 0.12 and h > 0.20:
        if cx <= 0.16:
            return "left"
        if cx >= 0.84:
            return "right"
    if h < 0.08 and w > 0.25:
        if cy <= 0.10:
            return "top"
        if cy >= 0.90:
            return "bottom"
    return "floating"


def _is_margin_sidebar(reg: RegionEvidence) -> bool:
    eff_role = (
        reg.semantic_role if reg.v2_role_granted else (reg.proposal_role or reg.semantic_role)
    )
    if eff_role == "margin_sidebar":
        return True
    w = reg.box[2] - reg.box[0]
    h = reg.box[3] - reg.box[1]
    return reg.orientation == "rotated_ccw_90" and w < 0.08 and h > 0.25


def _resolve_tiny_overlaps(boxes: np.ndarray, *, max_trim: float = 0.015) -> np.ndarray:
    """Resolve tiny proposal edge jitter (<= `max_trim`) along minimum-penetration axis only."""
    arr = boxes.copy()
    n = len(arr)
    for _ in range(4):
        changed = False
        for i in range(n):
            for j in range(i + 1, n):
                iw = min(arr[i, 2], arr[j, 2]) - max(arr[i, 0], arr[j, 0])
                ih = min(arr[i, 3], arr[j, 3]) - max(arr[i, 1], arr[j, 1])
                if iw <= 1e-5 or ih <= 1e-5:
                    continue
                aa = max(1e-6, (arr[i, 2] - arr[i, 0]) * (arr[i, 3] - arr[i, 1]))
                ab = max(1e-6, (arr[j, 2] - arr[j, 0]) * (arr[j, 3] - arr[j, 1]))
                if (iw * ih) / min(aa, ab) <= 0.004:
                    continue
                if iw <= ih and iw <= max_trim:
                    if arr[i, 0] + arr[i, 2] <= arr[j, 0] + arr[j, 2]:
                        mid = 0.5 * (arr[i, 2] + arr[j, 0])
                        arr[i, 2] = mid
                        arr[j, 0] = mid
                    else:
                        mid = 0.5 * (arr[j, 2] + arr[i, 0])
                        arr[j, 2] = mid
                        arr[i, 0] = mid
                    changed = True
                elif ih < iw and ih <= max_trim:
                    if arr[i, 1] + arr[i, 3] <= arr[j, 1] + arr[j, 3]:
                        mid = 0.5 * (arr[i, 3] + arr[j, 1])
                        arr[i, 3] = mid
                        arr[j, 1] = mid
                    else:
                        mid = 0.5 * (arr[j, 3] + arr[i, 1])
                        arr[j, 3] = mid
                        arr[i, 1] = mid
                    changed = True
        if not changed:
            break
    return arr


def _build_raw_guillotine(
    boxes: np.ndarray,
    indices: list[int],
    frame: BoxTuple,
    region_ids: Sequence[str],
    roles: Sequence[str],
    *,
    tol: float = 0.012,
    min_spacer: float = 0.014,
    depth: int = 0,
    max_depth: int = 12,
) -> GuillotineNode | None:
    """Recursively decompose `boxes[indices]` inside `frame`; return `None` if stuck."""
    fx1, fy1, fx2, fy2 = frame
    fw = max(1e-6, fx2 - fx1)
    fh = max(1e-6, fy2 - fy1)
    if len(indices) == 0:
        return GuillotineNode(kind="spacer")
    if len(indices) == 1:
        idx = indices[0]
        bx1, by1, bx2, by2 = (float(v) for v in boxes[idx])
        pad_l = max(0.0, bx1 - fx1)
        pad_r = max(0.0, fx2 - bx2)
        pad_t = max(0.0, by1 - fy1)
        pad_b = max(0.0, fy2 - by2)
        if max(pad_l, pad_r, pad_t, pad_b) <= max(tol, min_spacer) or depth >= max_depth:
            return GuillotineNode(
                kind="leaf", leaf_idx=idx, region_id=region_ids[idx], role=roles[idx]
            )
        if max(pad_t, pad_b) >= max(pad_l, pad_r):
            cuts = [fy1]
            kids: list[GuillotineNode] = []
            if pad_t > min_spacer:
                cuts.append(by1)
                kids.append(GuillotineNode(kind="spacer"))
            y_lo = by1 if pad_t > min_spacer else fy1
            y_hi = by2 if pad_b > min_spacer else fy2
            mid_node = _build_raw_guillotine(
                boxes,
                [idx],
                (fx1, y_lo, fx2, y_hi),
                region_ids,
                roles,
                tol=tol,
                min_spacer=min_spacer,
                depth=depth + 1,
                max_depth=max_depth,
            )
            if mid_node is None:
                return None
            kids.append(mid_node)
            if pad_b > min_spacer:
                cuts.append(by2)
                kids.append(GuillotineNode(kind="spacer"))
            cuts.append(fy2)
            ratios = tuple((cuts[k + 1] - cuts[k]) / fh for k in range(len(cuts) - 1))
            if len(kids) == 1 or any(r <= 1e-6 for r in ratios):
                return GuillotineNode(
                    kind="leaf", leaf_idx=idx, region_id=region_ids[idx], role=roles[idx]
                )
            return GuillotineNode(kind="V", ratios=ratios, children=tuple(kids))

        cuts = [fx1]
        kids = []
        if pad_l > min_spacer:
            cuts.append(bx1)
            kids.append(GuillotineNode(kind="spacer"))
        x_lo = bx1 if pad_l > min_spacer else fx1
        x_hi = bx2 if pad_r > min_spacer else fx2
        mid_node = _build_raw_guillotine(
            boxes,
            [idx],
            (x_lo, fy1, x_hi, fy2),
            region_ids,
            roles,
            tol=tol,
            min_spacer=min_spacer,
            depth=depth + 1,
            max_depth=max_depth,
        )
        if mid_node is None:
            return None
        kids.append(mid_node)
        if pad_r > min_spacer:
            cuts.append(bx2)
            kids.append(GuillotineNode(kind="spacer"))
        cuts.append(fx2)
        ratios = tuple((cuts[k + 1] - cuts[k]) / fw for k in range(len(cuts) - 1))
        if len(kids) == 1 or any(r <= 1e-6 for r in ratios):
            return GuillotineNode(
                kind="leaf", leaf_idx=idx, region_id=region_ids[idx], role=roles[idx]
            )
        return GuillotineNode(kind="H", ratios=ratios, children=tuple(kids))

    if depth >= max_depth:
        return None

    sub = boxes[indices]

    def _find_cuts(axis: int) -> list[float]:
        lo_c, hi_c = sub[:, axis], sub[:, axis + 2]
        f_lo = fy1 if axis == 1 else fx1
        f_hi = fy2 if axis == 1 else fx2
        raw_pts = np.sort(np.unique(np.concatenate([lo_c, hi_c])))
        valid: list[float] = []
        for c_val in raw_pts:
            c = float(c_val)
            if c <= f_lo + 1e-4 or c >= f_hi - 1e-4:
                continue
            if np.any((lo_c < c - tol) & (hi_c > c + tol)):
                continue
            if np.any(hi_c <= c + tol) and np.any(lo_c >= c - tol):
                if valid and c - valid[-1] <= tol:
                    valid[-1] = 0.5 * (valid[-1] + c)
                else:
                    valid.append(c)
        return valid

    y_cuts = _find_cuts(1)
    x_cuts = _find_cuts(0)
    if y_cuts and not x_cuts:
        chosen_axis, chosen_cuts = 1, y_cuts
    elif x_cuts and not y_cuts:
        chosen_axis, chosen_cuts = 0, x_cuts
    elif y_cuts and x_cuts:
        if depth == 0 and any(c < fx1 + 0.10 * fw or c > fx2 - 0.10 * fw for c in x_cuts):
            chosen_axis, chosen_cuts = 0, x_cuts
        else:
            chosen_axis, chosen_cuts = 1, y_cuts
    else:
        return None

    f_lo = fy1 if chosen_axis == 1 else fx1
    f_hi = fy2 if chosen_axis == 1 else fx2
    bounds = [f_lo, *chosen_cuts, f_hi]
    centers = 0.5 * (sub[:, chosen_axis] + sub[:, chosen_axis + 2])
    buckets: list[list[int]] = [[] for _ in range(len(bounds) - 1)]
    for local_i, orig_i in enumerate(indices):
        b_idx = max(
            0,
            min(
                len(buckets) - 1,
                int(np.searchsorted(chosen_cuts, float(centers[local_i]), side="right")),
            ),
        )
        buckets[b_idx].append(orig_i)

    clean_bounds: list[tuple[float, float, list[int]]] = []
    pending_lead_a: float | None = None
    for k in range(len(buckets)):
        a, b = bounds[k], bounds[k + 1]
        if b - a < 1e-4:
            continue
        if len(buckets[k]) == 0 and (b - a) < min_spacer:
            if clean_bounds:
                pa, _, pinds = clean_bounds[-1]
                clean_bounds[-1] = (pa, b, pinds)
            elif pending_lead_a is None:
                pending_lead_a = a
            elif (b - pending_lead_a) >= min_spacer:
                clean_bounds.append((pending_lead_a, b, []))
                pending_lead_a = None
        else:
            eff_a = pending_lead_a if pending_lead_a is not None else a
            pending_lead_a = None
            clean_bounds.append((eff_a, b, buckets[k]))
    if pending_lead_a is not None:
        if clean_bounds:
            pa, pb, pinds = clean_bounds[0]
            clean_bounds[0] = (pending_lead_a, pb, pinds)
        else:
            return None

    if len(clean_bounds) <= 1:
        return None

    span = max(1e-6, f_hi - f_lo)
    ratios = tuple((b - a) / span for a, b, _ in clean_bounds)
    if any(r <= 1e-6 for r in ratios):
        return None

    kids = []
    for a, b, inds in clean_bounds:
        cframe = (fx1, a, fx2, b) if chosen_axis == 1 else (a, fy1, b, fy2)
        child_node = _build_raw_guillotine(
            boxes,
            inds,
            cframe,
            region_ids,
            roles,
            tol=tol,
            min_spacer=min_spacer,
            depth=depth + 1,
            max_depth=max_depth,
        )
        if child_node is None:
            return None
        kids.append(child_node)

    return GuillotineNode(
        kind="V" if chosen_axis == 1 else "H",
        ratios=ratios,
        children=tuple(kids),
    )


def _merge_region_evidence(
    prop_reg: dict[str, Any],
    v2_reg: dict[str, Any] | None,
    v2_scope: str | None,
    cell_reg: dict[str, Any] | None,
    attr_reg: dict[str, Any] | None,
) -> RegionEvidence:
    """Merge one proposal region with strictly own-page V2 and second-reader evidence."""
    rid = str(prop_reg["id"])
    raw_box = tuple(float(v) for v in prop_reg["box_norm_canonical"])
    if len(raw_box) != 4:
        raise ValueError(f"Malformed box_norm_canonical on {rid}: {raw_box}")
    proposal_box: BoxTuple = raw_box  # type: ignore[assignment]

    # Per-coordinate V2 overrides strictly from `targets.regions` (verified or allocated scope).
    # Note: `targets["bounds"]` holds inner inequality limits, NEVER wall coordinates!
    coords = list(proposal_box)
    v2_box_mask = [False, False, False, False]
    v2_alloc_mask = [False, False, False, False]

    v2_vals = v2_reg["values"] if v2_reg is not None else {}
    v2_masks = v2_reg["mask"] if v2_reg is not None else {}
    is_alloc_scope = v2_scope == "allocations"

    for ci, key in enumerate(XY_KEYS):
        if v2_masks.get(key) is True and v2_vals.get(key) is not None:
            coords[ci] = float(v2_vals[key])
            if is_alloc_scope:
                v2_alloc_mask[ci] = True
            else:
                v2_box_mask[ci] = True

    # Fail loudly if partial V2 overrides ever invert a region box.
    if coords[2] <= coords[0] + 1e-5 or coords[3] <= coords[1] + 1e-5:
        raise ValueError(
            f"Merged coordinates inverted on {rid}: merged={coords} proposal={proposal_box}"
        )
    merged_box: BoxTuple = (
        max(0.0, min(1.0, coords[0])),
        max(0.0, min(1.0, coords[1])),
        max(0.0, min(1.0, coords[2])),
        max(0.0, min(1.0, coords[3])),
    )

    # Proposal binary borders are diagnostic only; masked training uses v2_border_mask.
    raw_borders = prop_reg.get("borders") or {}
    prop_borders = tuple(
        str(raw_borders.get(side, "none")) != "none" for side in PROPOSAL_BORDER_KEYS
    )

    v2_borders: list[bool | None] = [None, None, None, None]
    v2_border_mask = [False, False, False, False]
    for bi, bkey in enumerate(BORDER_KEYS):
        if v2_masks.get(bkey) is True and v2_vals.get(bkey) is not None:
            v2_borders[bi] = bool(v2_vals[bkey])
            v2_border_mask[bi] = True

    prop_role = prop_reg.get("semantic_role")
    prop_role_clean = None if prop_role in (None, "", "unknown") else str(prop_role)
    prop_kind = prop_reg.get("region_kind")
    prop_kind_clean = None if prop_kind in (None, "", "unknown") else str(prop_kind)

    v2_role_granted = (
        bool(v2_masks.get("semantic_role")) and v2_vals.get("semantic_role") is not None
    )
    v2_kind_granted = bool(v2_masks.get("region_kind")) and v2_vals.get("region_kind") is not None
    v2_chrome_granted = (
        bool(v2_masks.get("static_chrome_kind")) and v2_vals.get("static_chrome_kind") is not None
    )
    v2_placement_granted = (
        bool(v2_masks.get("caption_placement")) and v2_vals.get("caption_placement") is not None
    )
    v2_cap_h_granted = (
        bool(v2_masks.get("caption_h_norm")) and v2_vals.get("caption_h_norm") is not None
    )
    v2_line_bucket_granted = (
        bool(v2_masks.get("n_static_lines_bucket"))
        and v2_vals.get("n_static_lines_bucket") is not None
    )
    v2_orient_granted = bool(v2_masks.get("orientation")) and v2_vals.get("orientation") is not None
    v2_print_granted = (
        bool(v2_masks.get("print_present")) and v2_vals.get("print_present") is not None
    )

    # Second-reader provenance (`cell_reviews.jsonl` & `attribute_reviews.jsonl`)
    cr_role = None if cell_reg is None else cell_reg.get("semantic_role")
    cr_kind = None if cell_reg is None else cell_reg.get("region_kind")
    cr_instance = None if cell_reg is None else cell_reg.get("instance")
    ar_basis = None if attr_reg is None else attr_reg.get("basis")

    reader_pair_role_agreed = (
        prop_role_clean is not None
        and cr_role not in (None, "", "unknown")
        and str(cr_role) == prop_role_clean
    )
    reader_explicit_role_conflict = (
        prop_role_clean is not None
        and cr_role not in (None, "", "unknown")
        and str(cr_role) != prop_role_clean
    )
    reader_pair_kind_agreed = (
        prop_kind_clean is not None
        and cr_kind not in (None, "", "unknown")
        and str(cr_kind) == prop_kind_clean
    )
    reader_explicit_kind_conflict = (
        prop_kind_clean is not None
        and cr_kind not in (None, "", "unknown")
        and str(cr_kind) != prop_kind_clean
    )

    return RegionEvidence(
        region_id=rid,
        box=merged_box,
        proposal_box=proposal_box,
        semantic_role=str(v2_vals["semantic_role"]) if v2_role_granted else None,
        proposal_role=prop_role_clean,
        role_family=(
            str(v2_vals["role_family"])
            if v2_masks.get("role_family") and v2_vals.get("role_family") is not None
            else None
        ),
        region_kind=str(v2_vals["region_kind"]) if v2_kind_granted else None,
        proposal_kind=prop_kind_clean,
        kind_family=(
            str(v2_vals["kind_family"])
            if v2_masks.get("kind_family") and v2_vals.get("kind_family") is not None
            else None
        ),
        caption_placement=str(v2_vals["caption_placement"]) if v2_placement_granted else None,
        static_chrome_kind=str(v2_vals["static_chrome_kind"]) if v2_chrome_granted else None,
        n_static_lines_bucket=(
            str(v2_vals["n_static_lines_bucket"]) if v2_line_bucket_granted else None
        ),
        orientation=(
            str(v2_vals["orientation"])
            if v2_orient_granted
            else str(prop_reg.get("orientation") or "horizontal")
        ),
        caption_h_norm=(float(v2_vals["caption_h_norm"]) if v2_cap_h_granted else None),
        print_present=(bool(v2_vals["print_present"]) if v2_print_granted else None),
        borders=tuple(v2_borders),  # type: ignore[arg-type]
        proposal_borders=prop_borders,  # type: ignore[arg-type]
        v2_box_mask=tuple(v2_box_mask),  # type: ignore[arg-type]
        v2_allocated_mask=tuple(v2_alloc_mask),  # type: ignore[arg-type]
        v2_border_mask=tuple(v2_border_mask),  # type: ignore[arg-type]
        v2_role_granted=v2_role_granted,
        v2_kind_granted=v2_kind_granted,
        v2_chrome_granted=v2_chrome_granted,
        v2_placement_granted=v2_placement_granted,
        v2_caption_h_granted=v2_cap_h_granted,
        v2_line_bucket_granted=v2_line_bucket_granted,
        v2_orientation_granted=v2_orient_granted,
        v2_print_present_granted=v2_print_granted,
        reader_pair_role_agreed=reader_pair_role_agreed,
        reader_pair_kind_agreed=reader_pair_kind_agreed,
        reader_explicit_role_conflict=reader_explicit_role_conflict,
        reader_explicit_kind_conflict=reader_explicit_kind_conflict,
        reader_adverse_instance=str(cr_instance) in ADVERSE_INSTANCES,
        attr_adverse_basis=str(ar_basis) in ADVERSE_BASES,
    )


def _bound_pages(
    index: Sequence[dict[str, Any]],
    proposals: dict[tuple[str, int], bytes],
    native_dir: Path,
) -> Iterator[tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]]:
    """Bind each physical record without retaining the decoded proposal corpus."""

    # R38 interleaves up to four live shards. Four keeps each of the 68
    # eligible native shards to one read without retaining the 100 MB corpus.
    @lru_cache(maxsize=4)
    def shard(path: str) -> bytes:
        if Path(path).is_absolute() or ".." in Path(path).parts:
            raise ValueError("Invalid native observation path")
        return (native_dir / path).read_bytes()

    for row in index:
        address = (row["sha256"], row["page_index"])
        line = proposals.pop(address, None)
        if line is None:
            yield row, None, None
            continue
        proposal = from_json(line, cache_strings="keys")
        ref = proposal["native_ref"]
        start = ref["offset"]
        raw = shard(ref["file"])[start : start + ref["length"]]
        if len(raw) != ref["length"] or hashlib.sha256(raw).hexdigest() != ref["record_sha256"]:
            raise ValueError("Native OCR record digest mismatch")
        page = from_json(raw)
        if (
            page["source_sha256"] != row["sha256"]
            or page["source_page_index"] != row["page_index"]
            or page["page_index"] != row["logical_index"]
            or ref["logical_index"] != row["logical_index"]
            or ref["pdf_id"] != row["pdf_id"]
            or page["raster_sha256"] != ref["raster_sha256"]
            or page["raster_sha256"] != proposal["raster_sha256"]
        ):
            raise ValueError("Native OCR record does not match the proposal and V2 page")
        yield row, proposal, page


def _confirmed_headings(
    name: Literal["cargo", "freight"],
    proposal: dict[str, Any],
    attr_row: dict[str, Any] | None,
    owner_header_id: str | None,
    slot_count: int,
    native_text: dict[int, str],
) -> tuple[str, ...] | None:
    """Bind the two independent ordered partitions to the same owner and OCR lines."""
    if not owner_header_id or not 2 <= slot_count <= TABLE_SLOTS or attr_row is None:
        return None
    if attr_row["binding"]["proposal_sha256"] != proposal["proposal_sha256"]:
        return None
    decisions = attr_row.get("decisions") or {}
    review = (decisions.get("tables") or {}).get(name) or {}
    groups = review.get("groups")
    if (
        review.get("present") is not True
        or review.get("headings") is not True
        or review.get("region_id") != owner_header_id
        or not groups
        or len(groups) != slot_count
        or not all(groups)
    ):
        return None
    header = next((r for r in proposal["regions"] if r["id"] == owner_header_id), None)
    if header is None or header.get("table_column_headers") != groups:
        return None
    ids = [idx for group in groups for idx in group]
    if len(set(ids)) != len(ids) or any(idx not in native_text for idx in ids):
        return None
    return tuple(" ".join(native_text[idx] for idx in group) for group in groups)


def _extract_table_track(
    name: Literal["cargo", "freight"],
    proposal: dict[str, Any],
    v2_row: dict[str, Any] | None,
    attr_row: dict[str, Any] | None,
    merged_by_id: dict[str, RegionEvidence],
    native_text: dict[int, str],
) -> TableTrackEvidence:
    """Extract exact/censored counts, owner-relative interior cuts, and heading gap intervals."""
    # 1. Identify table owner header & body from merged regions (preferring V2 grants).
    owner_header_id: str | None = None
    owner_body_id: str | None = None
    if name == "cargo":
        hdr_cands = [
            r
            for r in merged_by_id.values()
            if (r.semantic_role == "cargo_header")
            or (not r.v2_role_granted and r.proposal_role == "cargo_header")
        ]
        body_cands = [
            r
            for r in merged_by_id.values()
            if (r.semantic_role == "cargo_canvas")
            or (not r.v2_role_granted and r.proposal_role == "cargo_canvas")
        ]
        hdr_cands.sort(
            key=lambda r: (not r.v2_role_granted, -((r.box[2] - r.box[0]) * (r.box[3] - r.box[1])))
        )
        body_cands.sort(
            key=lambda r: (not r.v2_role_granted, -((r.box[2] - r.box[0]) * (r.box[3] - r.box[1])))
        )
        owner_header_id = hdr_cands[0].region_id if hdr_cands else None
        owner_body_id = body_cands[0].region_id if body_cands else None
    else:
        fr_cands = [
            r
            for r in merged_by_id.values()
            if (r.semantic_role == "freight_charges")
            or (not r.v2_role_granted and r.proposal_role == "freight_charges")
        ]
        fr_cands.sort(
            key=lambda r: (
                r.region_kind != "freight_table",
                not r.v2_role_granted,
                -((r.box[2] - r.box[0]) * (r.box[3] - r.box[1])),
            )
        )
        owner_header_id = fr_cands[0].region_id if fr_cands else None
        owner_body_id = owner_header_id

    # Prefer header horizontal span for cargo, matching tables.md local geometry probe.
    owner_reg = (
        merged_by_id.get(owner_header_id)
        if owner_header_id is not None
        else (merged_by_id.get(owner_body_id) if owner_body_id is not None else None)
    )
    owner_x1 = owner_reg.box[0] if owner_reg is not None else None
    owner_x2 = owner_reg.box[2] if owner_reg is not None else None
    owner_span = (
        owner_x2 - owner_x1
        if (owner_x1 is not None and owner_x2 is not None and owner_x2 > owner_x1 + 1e-4)
        else None
    )

    # 2. Parse own-page V2 table slots (`0..6`).
    slot_used: list[bool | None] = [None] * TABLE_SLOTS
    slot_used_mask: list[bool] = [False] * TABLE_SLOTS
    x_starts: list[float | None] = [None] * TABLE_SLOTS
    x_start_mask: list[bool] = [False] * TABLE_SLOTS
    hdr_divs: list[bool | None] = [None] * TABLE_SLOTS
    hdr_div_mask: list[bool] = [False] * TABLE_SLOTS
    body_divs: list[bool | None] = [None] * TABLE_SLOTS
    body_div_mask: list[bool] = [False] * TABLE_SLOTS

    if v2_row is not None:
        raw_slots = v2_row["targets"]["tables"][name]
        for k, slot in enumerate(raw_slots[:TABLE_SLOTS]):
            sm, sv = slot["mask"], slot["values"]
            if sm.get("used") is True and sv.get("used") is not None:
                slot_used[k] = bool(sv["used"])
                slot_used_mask[k] = True
            if sm.get("x_start") is True and sv.get("x_start") is not None:
                x_starts[k] = float(sv["x_start"])
                x_start_mask[k] = True
            if sm.get("header") is True and sv.get("header") is not None:
                hdr_divs[k] = bool(sv["header"])
                hdr_div_mask[k] = True
            if sm.get("body") is True and sv.get("body") is not None:
                body_divs[k] = bool(sv["body"])
                body_div_mask[k] = True

    # 3. Distinguish exact terminal count (including verified 0) vs right-censored lower bound!
    exact_count: int | None = None
    lower_bound_count: int | None = None
    if slot_used_mask[0] and slot_used[0] is False:
        if all((not m) or (v is False) for m, v in zip(slot_used_mask, slot_used, strict=True)):
            exact_count = 0
    else:
        prefix = 0
        for k in range(TABLE_SLOTS):
            if slot_used_mask[k] and slot_used[k] is True:
                prefix += 1
            else:
                break
        if prefix > 0:
            if prefix < TABLE_SLOTS and slot_used_mask[prefix] and slot_used[prefix] is False:
                exact_count = prefix
            else:
                # Either suffix is unknown OR prefix reached 7-slot capacity (censored >= 7)
                lower_bound_count = prefix

    # 4. Separate slot-0 text inset from interior cuts `k=1..6` in owner-relative coordinates.
    first_inset_rel: float | None = None
    first_inset_mask = False
    if (
        x_start_mask[0]
        and x_starts[0] is not None
        and owner_x1 is not None
        and owner_span is not None
    ):
        rel0 = (x_starts[0] - owner_x1) / owner_span
        if -0.02 <= rel0 <= 0.50:
            first_inset_rel = max(0.0, rel0)
            first_inset_mask = True

    interior_cuts_rel: list[float | None] = [None] * (TABLE_SLOTS - 1)
    interior_cut_mask: list[bool] = [False] * (TABLE_SLOTS - 1)
    for k in range(1, TABLE_SLOTS):
        if (
            x_start_mask[k]
            and x_starts[k] is not None
            and owner_x1 is not None
            and owner_span is not None
        ):
            rel_k = (x_starts[k] - owner_x1) / owner_span
            if 0.002 < rel_k < 0.998:
                interior_cuts_rel[k - 1] = rel_k
                interior_cut_mask[k - 1] = True

    # 5. Extract verified heading gap intervals from `pixel_audit.table_evidence[name]`!
    prop_cols = proposal.get(f"{name}_columns") or []
    if any(c["k"] != k for k, c in enumerate(prop_cols)):
        raise ValueError(f"{name} proposal slots are not in contiguous index order")
    prop_x_starts = tuple(None if c["x_start"] is None else float(c["x_start"]) for c in prop_cols)
    deskew_wh = proposal.get("deskew_wh") or [0, 0]
    deskew_w = float(deskew_wh[0]) if deskew_wh else 0.0

    headings = _confirmed_headings(
        name, proposal, attr_row, owner_header_id, len(prop_cols), native_text
    )
    # A terminal negative or a larger observed prefix takes precedence over a
    # purported heading count. Never borrow gaps or names from a different owner.
    if headings is not None and (
        (exact_count is not None and len(headings) != exact_count)
        or (lower_bound_count is not None and len(headings) < lower_bound_count)
    ):
        headings = None
    attr_groups_agreed = headings is not None

    gap_intervals: list[TableGapInterval] = []
    tbl_ev = (proposal.get("pixel_audit") or {}).get("table_evidence", {}).get(name) or []
    if deskew_w > 10.0 and isinstance(tbl_ev, list):
        for entry in tbl_ev:
            k_val = int(entry.get("k", 0))
            hdr_ev = entry.get("header") or {}
            search_px = hdr_ev.get("search_px")
            if k_val < 1 or not isinstance(search_px, list) or len(search_px) != 2:
                continue
            # Undo verified_columns.py +-2px search margin to recover exact heading gap.
            lo_px = float(search_px[0]) + 2.0
            hi_px = float(search_px[1]) - 2.0
            if hi_px <= lo_px + 0.5:
                continue
            x_lo = lo_px / deskew_w
            x_hi = hi_px / deskew_w
            if not (0.0 <= x_lo < x_hi <= 1.0):
                continue
            rel_lo: float | None = None
            rel_hi: float | None = None
            if (
                owner_x1 is not None
                and owner_x2 is not None
                and owner_span is not None
                and owner_x1 - 0.005 <= x_lo
                and x_hi <= owner_x2 + 0.005
            ):
                r_lo = max(0.001, (x_lo - owner_x1) / owner_span)
                r_hi = min(0.999, (x_hi - owner_x1) / owner_span)
                if r_hi > r_lo + 1e-4:
                    rel_lo, rel_hi = r_lo, r_hi
            gap_intervals.append(
                TableGapInterval(
                    k=k_val,
                    x_lo_norm=x_lo,
                    x_hi_norm=x_hi,
                    owner_rel_lo=rel_lo,
                    owner_rel_hi=rel_hi,
                    attr_agreed=attr_groups_agreed and k_val < len(prop_cols),
                )
            )

    return TableTrackEvidence(
        name=name,
        owner_header_id=owner_header_id,
        owner_body_id=owner_body_id,
        owner_x1=owner_x1,
        owner_x2=owner_x2,
        exact_count=exact_count,
        lower_bound_count=lower_bound_count,
        slot_used=tuple(slot_used),
        slot_used_mask=tuple(slot_used_mask),
        x_starts=tuple(x_starts),
        x_start_mask=tuple(x_start_mask),
        first_col_inset_rel=first_inset_rel,
        first_col_inset_mask=first_inset_mask,
        interior_cuts_rel=tuple(interior_cuts_rel),
        interior_cut_mask=tuple(interior_cut_mask),
        header_dividers=tuple(hdr_divs),
        header_divider_mask=tuple(hdr_div_mask),
        body_dividers=tuple(body_divs),
        body_divider_mask=tuple(body_div_mask),
        gap_intervals=tuple(gap_intervals),
        proposal_x_starts=prop_x_starts,
        proposal_col_count=len(prop_x_starts),
        attr_groups_agreed=attr_groups_agreed,
        corroborated_count=len(headings) if headings is not None else None,
        semantic_order=parse_heading_order(name, headings) if headings is not None else None,
    )


def _layout_fingerprint_16x16(boxes: Sequence[BoxTuple]) -> np.ndarray:
    grid = np.zeros((16, 16), dtype=np.float32)
    for x1, y1, x2, y2 in boxes:
        c1 = max(0, min(15, int(x1 * 16)))
        c2 = max(1, min(16, math.ceil(x2 * 16)))
        r1 = max(0, min(15, int(y1 * 16)))
        r2 = max(1, min(16, math.ceil(y2 * 16)))
        grid[r1, c1:c2] = 1.0
        grid[min(15, r2 - 1), c1:c2] = 1.0
        grid[r1:r2, c1] = 1.0
        grid[r1:r2, min(15, c2 - 1)] = 1.0
    vec = grid.reshape(-1)
    nrm = float(np.linalg.norm(vec))
    return vec / nrm if nrm > 1e-6 else vec


def _assign_visual_cluster_weights(
    records: list[CompiledPageRecord],
    *,
    cosine_thresh: float = 0.90,
    alpha: float = 0.70,
) -> tuple[list[CompiledPageRecord], dict[str, Any]]:
    """Assign deterministic visual-template cluster weights strictly on training pages."""
    train_indices = [i for i, rec in enumerate(records) if rec.assigned_split == "train"]
    # Canonical sort makes greedy representative order 100% deterministic across runs.
    ordered_train = sorted(
        train_indices,
        key=lambda i: (
            records[i].effective_page_role,
            len(records[i].leaves),
            round(records[i].aspect_ratio, 3),
            records[i].page_key,
        ),
    )

    reps: list[np.ndarray] = []
    cluster_members: list[list[int]] = []
    assigned_cluster: dict[int, int] = {}

    for idx in ordered_train:
        fp = _layout_fingerprint_16x16([leaf.box for leaf in records[idx].leaves])
        best_cid = -1
        best_sim = -1.0
        for cid, rep in enumerate(reps):
            sim = float(np.dot(fp, rep))
            if sim > best_sim:
                best_sim = sim
                best_cid = cid
        if best_sim >= cosine_thresh and best_cid >= 0:
            cluster_members[best_cid].append(idx)
            assigned_cluster[idx] = best_cid
        else:
            cid = len(reps)
            reps.append(fp)
            cluster_members.append([idx])
            assigned_cluster[idx] = cid

    raw_weights: dict[int, float] = {}
    for members in cluster_members:
        w = 1.0 / (float(len(members)) ** alpha)
        for idx in members:
            raw_weights[idx] = w
    mean_w = float(np.mean(list(raw_weights.values()))) if raw_weights else 1.0

    updated: list[CompiledPageRecord] = []
    for idx, rec in enumerate(records):
        if idx in assigned_cluster:
            updated.append(
                replace(
                    rec,
                    visual_cluster_id=assigned_cluster[idx],
                    cluster_sampling_weight=raw_weights[idx] / mean_w,
                )
            )
        else:
            updated.append(replace(rec, visual_cluster_id=-1, cluster_sampling_weight=1.0))

    sizes = sorted((len(m) for m in cluster_members), reverse=True)
    stats = {
        "n_train_clusters": len(cluster_members),
        "largest_cluster": sizes[0] if sizes else 0,
        "singleton_clusters": sum(1 for s in sizes if s == 1),
        "cosine_thresh": cosine_thresh,
        "alpha": alpha,
    }
    return updated, stats


def _compute_explicit_splits(
    eligible_index_rows: list[dict[str, Any]],
    authenticated_records: Sequence[dict[str, Any]],
    *,
    val_group_fraction: float = 0.20,
    seed: int = 20261224,
) -> tuple[dict[str, tuple[SplitName, SplitOrigin]], dict[str, Any]]:
    """Reproduce V7's exact train/val isolation groups AND explicitly assign all new groups."""
    # Match the V7 loader's min_active_boxes=1 cohort using the exact same
    # authenticated records as the compiler, avoiding a second read of the release.
    v7_pages = [
        page
        for row in authenticated_records
        if row["scope"] != "types_only"
        and (page := parse_v2_page(row)) is not None
        and page.n_fully_boxed >= 1
    ]
    v7_train, v7_val, v7_stats = build_group_disjoint_split(
        v7_pages, val_group_fraction=val_group_fraction, seed=seed
    )
    v7_train_iso = {p.isolation_group_id for p in v7_train}
    v7_val_iso = {p.isolation_group_id for p in v7_val}
    if v7_train_iso & v7_val_iso:
        raise AssertionError("V7 baseline split has isolation group overlap")

    # Gather all eligible isolation groups and verify lane purity per group
    group_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in eligible_index_rows:
        group_rows[row["isolation_group_id"]].append(row)

    iso_assignment: dict[str, tuple[SplitName, SplitOrigin]] = {}
    new_dev_groups: list[str] = []
    new_kf_groups: list[str] = []

    for iso_id, rows in sorted(group_rows.items()):
        if iso_id in v7_val_iso:
            iso_assignment[iso_id] = ("val", "v7_val_group")
        elif iso_id in v7_train_iso:
            iso_assignment[iso_id] = ("train", "v7_train_group")
        else:
            lanes_in_group = {r["annotation_lane"] for r in rows}
            if lanes_in_group == {"development"} and len(rows) <= 25:
                new_dev_groups.append(iso_id)
            elif "known_form" in lanes_in_group or len(rows) > 25:
                new_kf_groups.append(iso_id)
            else:
                new_dev_groups.append(iso_id)

    # Deterministic 80/20 split of newly uncovered development isolation groups
    rng = np.random.default_rng(seed + 8)
    perm_new = list(rng.permutation(sorted(new_dev_groups)))
    n_new_val = round(len(perm_new) * val_group_fraction) if perm_new else 0
    new_val_set = set(perm_new[:n_new_val])

    for iso_id in new_dev_groups:
        if iso_id in new_val_set:
            iso_assignment[iso_id] = ("val", "new_group_val")
        else:
            iso_assignment[iso_id] = ("train", "new_group_train")
    for iso_id in new_kf_groups:
        iso_assignment[iso_id] = ("train", "new_group_train")

    # Loud zero-leakage check across ALL 3,760 eligible primary pages!
    train_iso: set[str] = set()
    val_iso: set[str] = set()
    train_sg: set[str] = set()
    val_sg: set[str] = set()
    for row in eligible_index_rows:
        sp, _ = iso_assignment[row["isolation_group_id"]]
        if sp == "val":
            if row["annotation_lane"] != "development":
                raise AssertionError(
                    f"Non-development page assigned to val in group {row['isolation_group_id']}"
                )
            val_iso.add(row["isolation_group_id"])
            val_sg.add(row["split_group_id"])
        else:
            train_iso.add(row["isolation_group_id"])
            train_sg.add(row["split_group_id"])

    if train_iso & val_iso:
        raise AssertionError(f"Isolation-group leakage: {len(train_iso & val_iso)} groups")
    if train_sg & val_sg:
        raise AssertionError(f"Shipment-group leakage: {len(train_sg & val_sg)} groups")

    split_meta = {
        "v7_val_group_ids_sha256": v7_stats["val_group_ids_sha256"],
        "v7_train_groups": len(v7_train_iso),
        "v7_val_groups": len(v7_val_iso),
        "new_dev_groups_total": len(new_dev_groups),
        "new_dev_groups_val": len(new_val_set),
        "new_dev_groups_train": len(new_dev_groups) - len(new_val_set),
        "new_known_form_or_large_groups_train": len(new_kf_groups),
        "total_train_iso_groups": len(train_iso),
        "total_val_iso_groups": len(val_iso),
        "total_train_shipment_groups": len(train_sg),
        "total_val_shipment_groups": len(val_sg),
    }
    return iso_assignment, split_meta


def _index_jsonl_by_physical_address(
    path: Path,
    binding_key: str,
    target_keys: set[tuple[str, int]],
) -> dict[tuple[str, int], bytes]:
    """Load records in `target_keys` keyed strictly by physical `(sha256, page_index)`."""
    result: dict[tuple[str, int], bytes] = {}
    with path.open("rb", buffering=1024 * 1024) as fh:
        for line in fh:
            row = from_json(line, cache_strings="keys")
            ref = row[binding_key]
            addr = (str(ref["sha256"]), int(ref["page_index"]))
            if addr not in target_keys:
                continue
            if addr in result:
                raise ValueError(f"Duplicate physical address {addr} in {path.name}")
            if binding_key == "native_ref":
                src_addr = (str(row["source_sha256"]), int(row["source_page_index"]))
                if src_addr != addr:
                    raise ValueError(
                        f"Mismatched native_ref {addr} vs source address {src_addr} in {path.name}"
                    )
            result[addr] = line
    return result


def compile_r38_flow_v8_dataset(
    *,
    v2_dir: Path = Path(DEFAULT_V2_DIR),
    v2_summary_sha256: str = DEFAULT_V2_SUMMARY_SHA256,
    extraction_dir: Path = DEFAULT_EXTRACTION_DIR,
    output_dir: Path | None = DEFAULT_OUTPUT_DIR_STAGE_B,
    verify_roundtrip_all: bool = True,
    roundtrip_atol: float = 1e-5,
    use_guarded_cascade: bool = False,
) -> tuple[list[CompiledPageRecord], dict[str, Any]]:
    """Compile all 3,760 eligible primary R38 pages into exact-address canonical Guillotine trees.

    Strictly read-only on `v2_dir` and `extraction_dir`. Emits de-identified JSONL files and
    a checksummed `manifest.json` when `output_dir` is provided.
    """
    from document_ocr.synthesis.flow_v8.caption_anchor import (
        apply_caption_anchor,
        compute_caption_anchors,
        load_caption_anchors,
    )

    if output_dir is not None and Path(output_dir).exists() and any(Path(output_dir).iterdir()):
        raise FileExistsError(f"Compilation requires a new or empty directory: {output_dir}")
    # 1. Authenticate V2 index + all V2 certified field records.
    actual_receipt_sha = hashlib.sha256((v2_dir / "summary.json").read_bytes()).hexdigest()
    if actual_receipt_sha != v2_summary_sha256:
        raise ValueError(
            f"V2 summary.json SHA-256 mismatch: expected {v2_summary_sha256}, "
            f"got {actual_receipt_sha}"
        )

    v2_records_list = iter_v2_records_checked(v2_dir, v2_summary_sha256, lanes=ELIGIBLE_LANES)
    v2_by_addr: dict[tuple[str, int], dict[str, Any]] = {}
    for rec in v2_records_list:
        addr = (str(rec["sha256"]), int(rec["page_index"]))
        if addr in v2_by_addr:
            raise ValueError(f"Duplicate V2 physical address: {addr}")
        v2_by_addr[addr] = rec

    all_index_rows = [
        json.loads(line)
        for line in (v2_dir / "index.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    if len(all_index_rows) != 4508:
        raise ValueError(f"Expected 4,508 indexed primary pages, got {len(all_index_rows)}")

    eligible_rows = [
        row
        for row in all_index_rows
        if row["annotation_lane"] in ELIGIBLE_LANES
        and row["split"] in ELIGIBLE_SPLITS
        and row["role"] in ELIGIBLE_ROLES
    ]
    if len(eligible_rows) != 3760:
        raise ValueError(f"Expected 3,760 eligible primary pages, got {len(eligible_rows)}")

    eligible_addrs = {(str(r["sha256"]), int(r["page_index"])) for r in eligible_rows}
    if len(eligible_addrs) != 3760:
        raise ValueError("Duplicate physical addresses inside eligible_rows")

    # 2. Compute explicit leak-free train/val isolation group splits.
    iso_assignment, split_meta = _compute_explicit_splits(eligible_rows, v2_records_list)

    # 3. Load proposals, cell reviews, and attribute reviews strictly by physical address!
    proposals_by_addr = _index_jsonl_by_physical_address(
        extraction_dir / "proposals.jsonl", "native_ref", eligible_addrs
    )
    cells_by_addr = _index_jsonl_by_physical_address(
        extraction_dir / "cell_reviews.jsonl", "binding", eligible_addrs
    )
    attrs_by_addr = _index_jsonl_by_physical_address(
        extraction_dir / "attribute_reviews.jsonl", "binding", eligible_addrs
    )
    anchors = load_caption_anchors(extraction_dir, eligible_rows)

    # 4. Compile every eligible page with full disposition accounting (zero silent drops!).
    compiled: list[CompiledPageRecord] = []
    fallback_page_keys: set[str] = set()
    dispositions: Counter[str] = Counter()
    dispositions_by_role: dict[str, Counter[str]] = defaultdict(Counter)
    wrong_proposal_digests = 0
    total_roundtrip_drift = 0.0
    max_roundtrip_drift = 0.0
    roundtrip_verified_count = 0

    for idx_row, prop, native_page in _bound_pages(
        eligible_rows, proposals_by_addr, extraction_dir.parent / "native"
    ):
        addr = (str(idx_row["sha256"]), int(idx_row["page_index"]))
        staged_role: Literal["F", "R", "L"] = idx_row["role"]
        if prop is None or native_page is None:
            dispositions["no_proposal"] += 1
            dispositions_by_role[staged_role]["no_proposal"] += 1
            continue

        # Verify proposal_sha256 binding against V2 index!
        if str(prop.get("proposal_sha256")) != str(idx_row["proposal_sha256"]):
            wrong_proposal_digests += 1
            raise ValueError(
                f"Proposal digest mismatch at physical address {addr}: "
                f"{prop.get('proposal_sha256')} != {idx_row['proposal_sha256']}"
            )

        v2_row = v2_by_addr.get(addr)
        if v2_row is not None and str(v2_row["proposal_sha256"]) != str(idx_row["proposal_sha256"]):
            raise ValueError(f"V2 field record proposal_sha256 mismatch at {addr}")

        cell_line = cells_by_addr.pop(addr, None)
        cell_row = from_json(cell_line) if cell_line is not None else None
        if cell_row is not None and str(cell_row["binding"].get("proposal_sha256")) != str(
            idx_row["proposal_sha256"]
        ):
            cell_row = None

        attr_line = attrs_by_addr.pop(addr, None)
        attr_row = from_json(attr_line) if attr_line is not None else None
        if attr_row is not None and str(attr_row["binding"].get("proposal_sha256")) != str(
            idx_row["proposal_sha256"]
        ):
            attr_row = None

        raw_regions = prop.get("regions") or []
        if not raw_regions:
            dispositions["no_regions"] += 1
            dispositions_by_role[staged_role]["no_regions"] += 1
            continue

        # Index own-page V2 grants, cell reviews, and attr reviews by region_id.
        v2_reg_by_id: dict[str, dict[str, Any]] = {}
        v2_scope: str | None = None
        if v2_row is not None:
            v2_scope = str(v2_row.get("scope") or "")
            order = v2_row["targets"]["region_order"]
            regs_v2 = v2_row["targets"]["regions"]
            for rid, rdict in zip(order, regs_v2, strict=True):
                v2_reg_by_id[str(rid)] = rdict

        cell_reg_by_id: dict[str, dict[str, Any]] = {}
        if cell_row is not None and cell_row.get("decisions") is not None:
            for cr in cell_row["decisions"].get("regions") or []:
                cell_reg_by_id[str(cr["id"])] = cr

        attr_reg_by_id: dict[str, dict[str, Any]] = {}
        if attr_row is not None and attr_row.get("decisions") is not None:
            for ar in attr_row["decisions"].get("regions") or []:
                attr_reg_by_id[str(ar["id"])] = ar

        native_text = {line["native_idx"]: line["text"] for line in native_page["ocr_lines"]}
        if len(native_text) != len(native_page["ocr_lines"]):
            raise ValueError("Duplicate native OCR line index")
        page_anchors = compute_caption_anchors(
            native_page, prop, cell_row, attr_row, anchors.get(addr)
        )
        merged_regions: list[RegionEvidence] = []
        for prop_reg in raw_regions:
            rid = str(prop_reg["id"])
            region = _merge_region_evidence(
                prop_reg,
                v2_reg_by_id.get(rid),
                v2_scope,
                cell_reg_by_id.get(rid),
                attr_reg_by_id.get(rid),
            )
            merged_regions.append(apply_caption_anchor(region, page_anchors))
        merged_by_id = {r.region_id: r for r in merged_regions}

        # Separate explicit margin sidebars FIRST (always preserved in overlays[]!)
        overlays: list[OverlayItem] = []
        partition_regions: list[RegionEvidence] = []
        for reg in merged_regions:
            if _is_margin_sidebar(reg):
                overlays.append(
                    OverlayItem(
                        region_id=reg.region_id,
                        role="margin_sidebar",
                        box=reg.box,
                        orientation=reg.orientation,
                        side=_classify_overlay_side(reg.box),
                        evidence=reg,
                    )
                )
            else:
                partition_regions.append(reg)

        if not partition_regions:
            dispositions["sidebar_only"] += 1
            dispositions_by_role[staged_role]["sidebar_only"] += 1
            continue

        # Attempt base (or Flow V8.1 guarded 4-tier cascade) Guillotine decomposition
        def _decompose_single_tier(
            regs: list[RegionEvidence],
            *,
            tol: float,
            min_spacer: float,
            enforce_syntax_caps: bool,
        ) -> tuple[GuillotineNode, BoxTuple, float, float, dict[int, BoxTuple]] | None:
            raw_arr = np.asarray([r.box for r in regs], dtype=np.float64)
            trimmed = _resolve_tiny_overlaps(raw_arr, max_trim=0.015)
            fx1 = max(0.0, float(trimmed[:, 0].min()))
            fy1 = max(0.0, float(trimmed[:, 1].min()))
            fx2 = min(1.0, float(trimmed[:, 2].max()))
            fy2 = min(1.0, float(trimmed[:, 3].max()))
            if fx2 <= fx1 + 1e-4 or fy2 <= fy1 + 1e-4:
                return None
            frame: BoxTuple = (fx1, fy1, fx2, fy2)
            rids = [r.region_id for r in regs]
            roles_list = [r.structural_role for r in regs]
            tree = _build_raw_guillotine(
                trimmed,
                list(range(len(regs))),
                frame,
                rids,
                roles_list,
                tol=tol,
                min_spacer=min_spacer,
                max_depth=12,
            )
            if tree is None:
                return None
            canon = canonicalize_tree(tree)
            if enforce_syntax_caps:
                flat = flatten_tree_unbounded(canon)
                if (
                    flat.max_branching > CASCADE_MAX_BRANCHING
                    or flat.max_depth > CASCADE_MAX_DEPTH
                    or len(flat.node_kind) > CASCADE_MAX_NODES
                ):
                    return None
            resolved = resolve_tree_boxes(canon, frame)
            if len(resolved) != len(regs):
                return None
            max_disp = 0.0
            ious: list[float] = []
            for li, r in enumerate(regs):
                rb = resolved[li]
                ious.append(_box_iou(rb, r.box))
                for a, b in zip(rb, r.box, strict=True):
                    d = abs(a - b)
                    if d > max_disp:
                        max_disp = d
            return canon, frame, max_disp, float(np.mean(ious)), resolved

        def _attempt_decompose(
            regs: list[RegionEvidence],
        ) -> tuple[GuillotineNode, BoxTuple, float, float, bool] | None:
            incumbent = _decompose_single_tier(
                regs, tol=0.012, min_spacer=0.014, enforce_syntax_caps=False
            )
            if incumbent is not None:
                return incumbent[0], incumbent[1], incumbent[2], incumbent[3], False
            if not use_guarded_cascade:
                return None

            # Only fall back to tighter snap tolerances when canonical `tol=0.012` got stuck;
            # keeps clean row-aligned V8.0 trees intact while recovering stuck pages sliver-free.
            for tol_c, sp_c in CASCADE_TIERS[1:]:
                cand = _decompose_single_tier(
                    regs, tol=tol_c, min_spacer=sp_c, enforce_syntax_caps=True
                )
                if cand is not None:
                    return cand[0], cand[1], cand[2], cand[3], True
            return None

        decomp = _attempt_decompose(partition_regions)

        # If stuck, peel ONLY strictly contained OVERLAY_ELIGIBLE_ROLES (never structural roles).
        if decomp is None:
            peel_indices: set[int] = set()
            for i, reg in enumerate(partition_regions):
                eff_role = (
                    reg.semantic_role
                    if reg.v2_role_granted
                    else (reg.proposal_role or reg.semantic_role)
                )
                if eff_role not in OVERLAY_ELIGIBLE_ROLES:
                    continue
                if any(
                    i != j and _containment_ratio(reg.box, other.box) >= 0.85
                    for j, other in enumerate(partition_regions)
                ):
                    peel_indices.add(i)
            if peel_indices:
                remaining: list[RegionEvidence] = []
                for i, reg in enumerate(partition_regions):
                    if i in peel_indices:
                        eff_role = reg.semantic_role or reg.proposal_role or "sob_stamp"
                        overlays.append(
                            OverlayItem(
                                region_id=reg.region_id,
                                role=eff_role,
                                box=reg.box,
                                orientation=reg.orientation,
                                side=_classify_overlay_side(reg.box),
                                evidence=reg,
                            )
                        )
                    else:
                        remaining.append(reg)
                if remaining:
                    partition_regions = remaining
                    decomp = _attempt_decompose(partition_regions)

        if decomp is None:
            dispositions["guillotine_stuck"] += 1
            dispositions_by_role[staged_role]["guillotine_stuck"] += 1
            continue

        canon_tree, frame, max_disp, mean_iou, used_fallback_tier = decomp

        # Gate 0B per-page check directly during compilation if requested!
        if verify_roundtrip_all:
            drift, _ = verify_tree_roundtrip_single(canon_tree, frame, atol=roundtrip_atol)
            total_roundtrip_drift += drift
            if drift > max_roundtrip_drift:
                max_roundtrip_drift = drift
            roundtrip_verified_count += 1

        # Extract own-page V2 page-level controls
        page_role_v2: str | None = None
        form_style_v2: str | None = None
        has_freight_v2: bool | None = None
        aspect_ratio = float(prop.get("aspect_ratio") or (595.28 / 841.89))

        if v2_row is not None:
            cond_m = v2_row["targets"]["conditioning"]["mask"]
            cond_v = v2_row["targets"]["conditioning"]["values"]
            if cond_m.get("page_role") and cond_v.get("page_role") is not None:
                page_role_v2 = str(cond_v["page_role"])
            if cond_m.get("form_style") and cond_v.get("form_style") is not None:
                form_style_v2 = str(cond_v["form_style"])
            if cond_m.get("has_freight_table") and cond_v.get("has_freight_table") is not None:
                has_freight_v2 = bool(cond_v["has_freight_table"])
            pg_m = v2_row["targets"]["page"]["mask"]
            pg_v = v2_row["targets"]["page"]["values"]
            if pg_m.get("aspect_ratio") and pg_v.get("aspect_ratio") is not None:
                aspect_ratio = float(pg_v["aspect_ratio"])

        prop_page_role = prop.get("page_role")
        prop_form_style = prop.get("form_style")
        prop_has_freight = prop.get("has_freight_table")

        cargo_table = _extract_table_track(
            "cargo", prop, v2_row, attr_row, merged_by_id, native_text
        )
        freight_table = _extract_table_track(
            "freight", prop, v2_row, attr_row, merged_by_id, native_text
        )

        assigned_split, split_origin = iso_assignment[idx_row["isolation_group_id"]]
        geom_tier: GeomTier = "strict" if max_disp <= STRICT_MAX_COORD_DISP else "soft"
        n_v2_borders = sum(sum(1 for b in r.v2_border_mask if b) for r in partition_regions) + sum(
            sum(1 for b in ov.evidence.v2_border_mask if b) for ov in overlays
        )

        # Anonymized deterministic page key (hash of source sha + physical page index)
        page_key = _sha256_str(f"{addr[0]}:{addr[1]}")[:16]
        if used_fallback_tier:
            fallback_page_keys.add(page_key)

        compiled.append(
            CompiledPageRecord(
                page_key=page_key,
                source_sha256=addr[0],
                source_page_index=addr[1],
                logical_index=int(idx_row["logical_index"]),
                pdf_id=str(idx_row["pdf_id"]),
                proposal_sha256=str(idx_row["proposal_sha256"]),
                annotation_lane=str(idx_row["annotation_lane"]),
                source_split=str(idx_row["split"]),
                staged_role=staged_role,
                isolation_group_id=str(idx_row["isolation_group_id"]),
                split_group_id=str(idx_row["split_group_id"]),
                assigned_split=assigned_split,
                split_origin=split_origin,
                aspect_ratio=aspect_ratio,
                page_role_v2=page_role_v2,
                page_role_proposal=(
                    None if prop_page_role in (None, "", "unknown") else str(prop_page_role)
                ),
                form_style_v2=form_style_v2,
                form_style_proposal=(
                    None if prop_form_style in (None, "", "unknown") else str(prop_form_style)
                ),
                has_freight_table_v2=has_freight_v2,
                has_freight_table_proposal=(
                    None if prop_has_freight is None else bool(prop_has_freight)
                ),
                frame=frame,
                tree=canon_tree,
                leaves=tuple(partition_regions),
                overlays=tuple(overlays),
                cargo_table=cargo_table,
                freight_table=freight_table,
                geom_tier=geom_tier,
                max_coord_disp=max_disp,
                mean_leaf_iou=mean_iou,
                has_v2_record=v2_row is not None,
                n_v2_border_sides=n_v2_borders,
            )
        )
        dispositions["compiled"] += 1
        dispositions_by_role[staged_role]["compiled"] += 1

    # Verify total disposition accounting matches 3,760 / 3,760!
    if sum(dispositions.values()) != 3760:
        raise AssertionError(
            f"Disposition accounting mismatch: {sum(dispositions.values())} != 3760"
        )

    # 5. Compute deterministic visual-template cluster weights strictly on training pages.
    compiled, cluster_stats = _assign_visual_cluster_weights(compiled)
    if fallback_page_keys:
        # Cap irregular fallback-recovered pages so they never up-weight above clean trees.
        capped = [
            replace(
                rec,
                cluster_sampling_weight=min(rec.cluster_sampling_weight, 0.85),
            )
            if rec.assigned_split == "train" and rec.page_key in fallback_page_keys
            else rec
            for rec in compiled
        ]
        train_ws = [r.cluster_sampling_weight for r in capped if r.assigned_split == "train"]
        mean_w = float(np.mean(train_ws)) if train_ws else 1.0
        compiled = [
            replace(rec, cluster_sampling_weight=rec.cluster_sampling_weight / mean_w)
            if rec.assigned_split == "train"
            else rec
            for rec in capped
        ]
        cluster_stats["fallback_recovered_pages"] = len(fallback_page_keys)

    # 6. Aggregate comprehensive Gate 0A & 0B summary metrics (zero private text!).
    covers = [r for r in compiled if r.staged_role == "F"]
    train_covers = [r for r in covers if r.assigned_split == "train"]
    val_covers = [r for r in covers if r.assigned_split == "val"]
    train_pages = [r for r in compiled if r.assigned_split == "train"]
    val_pages = [r for r in compiled if r.assigned_split == "val"]

    # Double-check zero leakage on compiled output
    t_iso = {r.isolation_group_id for r in train_pages}
    v_iso = {r.isolation_group_id for r in val_pages}
    t_sg = {r.split_group_id for r in train_pages}
    v_sg = {r.split_group_id for r in val_pages}
    if (t_iso & v_iso) or (t_sg & v_sg):
        raise AssertionError("Train/val leakage detected in compiled records")

    # Count table evidence & gap intervals
    cargo_gaps_all = sum(len(r.cargo_table.gap_intervals) for r in compiled)
    cargo_gaps_no_x = sum(
        sum(
            1
            for g in r.cargo_table.gap_intervals
            if g.k - 1 < len(r.cargo_table.interior_cut_mask)
            and not r.cargo_table.interior_cut_mask[g.k - 1]
            and g.owner_rel_lo is not None
        )
        for r in compiled
    )
    freight_gaps_all = sum(len(r.freight_table.gap_intervals) for r in compiled)
    freight_gaps_no_x = sum(
        sum(
            1
            for g in r.freight_table.gap_intervals
            if g.k - 1 < len(r.freight_table.interior_cut_mask)
            and not r.freight_table.interior_cut_mask[g.k - 1]
            and g.owner_rel_lo is not None
        )
        for r in compiled
    )

    manifest: dict[str, Any] = {
        "protocol": f"{FLOW_V8_PROTOCOL}_v8_1_cascade" if use_guarded_cascade else FLOW_V8_PROTOCOL,
        "use_guarded_cascade": use_guarded_cascade,
        "v2_summary_sha256": v2_summary_sha256,
        "eligible_primary_pages": 3760,
        "wrong_proposal_digests": wrong_proposal_digests,
        "dispositions": dict(dispositions),
        "dispositions_by_staged_role": {k: dict(v) for k, v in dispositions_by_role.items()},
        "compiled_counts": {
            "total_pages": len(compiled),
            "train_pages": len(train_pages),
            "val_pages": len(val_pages),
            "covers_total": len(covers),
            "covers_train": len(train_covers),
            "covers_val": len(val_covers),
            "covers_strict_geom": sum(1 for r in covers if r.geom_tier == "strict"),
            "covers_soft_geom": sum(1 for r in covers if r.geom_tier == "soft"),
            "riders_compiled": sum(1 for r in compiled if r.staged_role == "R"),
            "legal_compiled": sum(1 for r in compiled if r.staged_role == "L"),
            "pages_with_overlays": sum(1 for r in compiled if r.overlays),
            "total_overlays": sum(len(r.overlays) for r in compiled),
            "overlay_roles": dict(Counter(ov.role for r in compiled for ov in r.overlays)),
            "by_split_origin": dict(Counter(r.split_origin for r in compiled)),
            "by_effective_page_role": dict(Counter(r.effective_page_role for r in compiled)),
        },
        "supervision_counts": {
            "caption_anchors": dict(
                Counter(leaf.caption_anchor or "unobserved" for r in compiled for leaf in r.leaves)
            ),
            "caption_anchor_sources": dict(
                Counter(leaf.caption_anchor_source for r in compiled for leaf in r.leaves)
            ),
            "table_evidence": {
                name: {
                    "nullable_slots": sum(t.proposal_x_starts.count(None) for t in tracks),
                    "corroborated_counts": sum(t.corroborated_count is not None for t in tracks),
                    "semantic_orders": sum(t.semantic_order is not None for t in tracks),
                    "corroborated_intervals": sum(
                        g.attr_agreed and g.owner_rel_lo is not None and g.owner_rel_hi is not None
                        for t in tracks
                        for g in t.gap_intervals
                    ),
                }
                for name, tracks in (
                    ("cargo", [r.cargo_table for r in compiled]),
                    ("freight", [r.freight_table for r in compiled]),
                )
            },
            "total_leaves": sum(len(r.leaves) for r in compiled),
            "cover_leaves": sum(len(r.leaves) for r in covers),
            "cover_v2_border_sides": sum(r.n_v2_border_sides for r in covers),
            "all_v2_border_sides": sum(r.n_v2_border_sides for r in compiled),
            "leaves_v2_role_granted": sum(
                1 for r in compiled for leaf in r.leaves if leaf.v2_role_granted
            ),
            "leaves_v2_kind_granted": sum(
                1 for r in compiled for leaf in r.leaves if leaf.v2_kind_granted
            ),
            "leaves_v2_box_complete": sum(
                1 for r in compiled for leaf in r.leaves if leaf.v2_box_complete
            ),
            "leaves_v2_allocated_any": sum(
                1 for r in compiled for leaf in r.leaves if any(leaf.v2_allocated_mask)
            ),
            "leaves_reader_role_conflict": sum(
                1
                for r in compiled
                for leaf in r.leaves
                if (not leaf.v2_role_granted) and leaf.reader_explicit_role_conflict
            ),
            "cargo_exact_counts": sum(1 for r in compiled if r.cargo_table.exact_count is not None),
            "cargo_censored_lb": sum(
                1 for r in compiled if r.cargo_table.lower_bound_count is not None
            ),
            "freight_exact_counts": sum(
                1 for r in compiled if r.freight_table.exact_count is not None
            ),
            "freight_censored_lb": sum(
                1 for r in compiled if r.freight_table.lower_bound_count is not None
            ),
            "cargo_gap_intervals_total": cargo_gaps_all,
            "cargo_gap_intervals_without_v2_x": cargo_gaps_no_x,
            "freight_gap_intervals_total": freight_gaps_all,
            "freight_gap_intervals_without_v2_x": freight_gaps_no_x,
        },
        "geometry_fidelity": {
            "mean_leaf_iou_all": round(float(np.mean([r.mean_leaf_iou for r in compiled])), 6),
            "mean_leaf_iou_covers": round(float(np.mean([r.mean_leaf_iou for r in covers])), 6),
            "median_max_disp_covers": round(
                float(np.median([r.max_coord_disp for r in covers])), 6
            ),
            "roundtrip_verified_pages": roundtrip_verified_count,
            "roundtrip_max_abs_drift": round(max_roundtrip_drift, 10),
            "roundtrip_mean_abs_drift": round(
                total_roundtrip_drift / max(1, roundtrip_verified_count), 10
            ),
        },
        "split_integrity": {
            **split_meta,
            "compiled_train_iso_groups": len(t_iso),
            "compiled_val_iso_groups": len(v_iso),
            "iso_group_overlap": 0,
            "shipment_group_overlap": 0,
        },
        "visual_clusters": cluster_stats,
    }

    # 7. Write strictly de-identified JSONL dataset + manifest with SHA-256 checksums!
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        train_path = out / "train_pages.jsonl"
        val_path = out / "val_pages.jsonl"

        manifest["files"] = {}
        for path, records in ((train_path, train_pages), (val_path, val_pages)):
            digest = hashlib.sha256()
            with path.open("xb") as fh:
                for record in records:
                    encoded = to_json(record.to_dict(include_source_identity=False)) + b"\n"
                    fh.write(encoded)
                    digest.update(encoded)
            manifest["files"][path.name] = {"rows": len(records), "sha256": digest.hexdigest()}
        with (out / "manifest.json").open("x", encoding="utf-8") as manifest_file:
            manifest_file.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    return compiled, manifest


def load_compiled_v8_split(
    dataset_dir: Path,
    split: SplitName,
) -> list[CompiledPageRecord]:
    """Load and SHA-256 verify a compiled Flow V8 JSONL split."""
    root = Path(dataset_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    fname = f"{split}_pages.jsonl"
    fpath = root / fname
    raw = fpath.read_bytes()
    expected_sha = manifest["files"][fname]["sha256"]
    actual_sha = hashlib.sha256(raw).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError(f"SHA-256 mismatch on {fpath}: expected {expected_sha}, got {actual_sha}")
    protocol = manifest["protocol"].removesuffix("_v8_1_cascade")
    records: list[CompiledPageRecord] = []
    for line in BytesIO(raw):
        data = from_json(line, cache_strings="keys")
        if data["protocol"] != protocol or data["assigned_split"] != split:
            raise ValueError(f"Mixed protocol or assignment in {fname}")
        records.append(CompiledPageRecord.from_dict(data))
    if len(records) != manifest["files"][fname]["rows"]:
        raise ValueError(f"Manifest row count mismatch in {fname}")
    return records


__all__ = [
    "CASCADE_TIERS",
    "DEFAULT_CORPUS_ROOT",
    "DEFAULT_EXTRACTION_DIR",
    "DEFAULT_OUTPUT_DIR",
    "DEFAULT_OUTPUT_DIR_STAGE_B",
    "DEFAULT_OUTPUT_DIR_V8_1",
    "STRICT_MAX_COORD_DISP",
    "compile_r38_flow_v8_dataset",
    "load_compiled_v8_split",
]
