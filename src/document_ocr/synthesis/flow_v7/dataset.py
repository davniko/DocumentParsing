"""Checksum-verified V2 dataset loading, group-disjoint splits, and masked batch collation.

Strict guarantees:
1. Reads ONLY certified `ml-release-12823-v2` records matching the pinned `summary.json` SHA-256.
2. Enforces 100% `isolation_group_id`-disjoint AND `split_group_id`-disjoint train/val splits.
3. Never packs wholly masked hole slots into active attention tokens (`key_padding_mask`).
4. Never feeds raw serialized slot indices (`R01..R52`) or lane/group metadata into model features.
5. Hidden/unobserved target scalars carry `mask = False` and can be filled with `NaN` in tests
   with zero impact on loss, matching, or gradients.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from document_ocr.synthesis.flow_v7.schema import (
    CHROME_TO_ID,
    FORM_STYLE_TO_ID,
    KIND_TO_ID,
    LINE_BUCKET_TO_ID,
    MAX_ROLE_MULTIPLICITY,
    ORIENTATION_TO_ID,
    PAGE_ROLE_TO_ID,
    PLACEMENT_TO_ID,
    PROTOCOL_V2,
    ROLE_FAMILY_TO_ID,
    ROLE_TO_FAMILY,
    ROLE_TO_ID,
    TABLE_SLOTS,
    FlowV7Page,
    FlowV7RegionObservation,
    FlowV7TableObservation,
    encode_aspect_ratio,
    encode_caption_h,
)

DENIED_PERMISSIONS: tuple[str, ...] = (
    "inventory_approved",
    "training_approved",
    "unmasked_training_approved",
    "joint_conditioning_approved",
    "packet_inheritance_approved",
    "text_reuse_approved",
    "clerk_approved",
    "transfer_approved",
)
XY_KEYS: tuple[str, ...] = ("x1", "y1", "x2", "y2")
BORDER_KEYS: tuple[str, ...] = ("border_left", "border_top", "border_right", "border_bottom")
INDEX_IDENTITY = (
    "sha256",
    "page_index",
    "logical_index",
    "pdf_id",
    "split",
    "annotation_lane",
    "split_group_id",
    "isolation_group_id",
    "prior_reader_block",
    "benchmark24_block",
    "proposal_sha256",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_checked_bytes(path: Path, expected_sha256: str) -> bytes:
    raw = path.read_bytes()
    actual = _sha256_bytes(raw)
    if actual != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected_sha256}, got {actual}")
    return raw


def iter_v2_records_checked(
    directory: Path,
    summary_sha256: str,
    *,
    lanes: frozenset[str],
) -> list[dict[str, Any]]:
    """Stream and authenticate V2 records for requested lanes (cross-platform Linux/Windows).

    Performs the exact same SHA-256 checks as `scripts/r38_v2/reader.py` (`summary.json`,
    `index.jsonl`, `fields.jsonl`, per-record byte offsets & digests, and permission bits).
    """
    if not lanes or not (lanes <= {"development", "known_form"}):
        raise ValueError(f"lanes must be a nonempty subset of development/known_form, got {lanes}")
    root = Path(directory)
    receipt = json.loads(_read_checked_bytes(root / "summary.json", summary_sha256))
    if (
        receipt.get("protocol") != PROTOCOL_V2
        or receipt.get("use") != "observed_fields_only"
        or receipt.get("field_supervision_approved") is not True
        or any(receipt.get(k) is not False for k in DENIED_PERMISSIONS)
    ):
        raise ValueError(f"Invalid V2 release receipt permissions in {root / 'summary.json'}")

    files = receipt["files"]
    index_bytes = _read_checked_bytes(root / "index.jsonl", files["index.jsonl"])
    fields_path = root / "fields.jsonl"
    fields_hash = hashlib.sha256()
    with fields_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            fields_hash.update(chunk)
    if fields_hash.hexdigest() != files["fields.jsonl"]:
        raise ValueError(
            f"SHA-256 mismatch for {fields_path}: expected {files['fields.jsonl']}, "
            f"got {fields_hash.hexdigest()}"
        )

    out: list[dict[str, Any]] = []
    seen_addresses: set[tuple[str, int]] = set()
    # Records are small relative to mounted filesystem read overhead. Match
    # the sequential checksum block size above, keeping memory bounded.
    with fields_path.open("rb", buffering=1 << 20) as stream:
        for raw_line in index_bytes.splitlines():
            item = json.loads(raw_line)
            ref = item["target"]
            if ref is None:
                continue
            addr = (item["sha256"], int(item["page_index"]))
            if (
                addr in seen_addresses
                or stream.tell() != ref["offset"]
                or item["training_approved"] is not False
            ):
                raise ValueError(f"Detached V2 index offset or duplicate address at {addr}")
            seen_addresses.add(addr)
            payload = stream.read(ref["length"])
            if _sha256_bytes(payload) != ref["sha256"]:
                raise ValueError(f"Corrupted V2 record digest at {addr}")
            if item["annotation_lane"] in lanes:
                row = json.loads(payload)
                if (
                    row.get("protocol") != PROTOCOL_V2
                    or row.get("field_supervision_approved") is not True
                    or type(row.get("loss_weight")) is not int
                    or row.get("loss_weight") != 1
                    or row.get("missing_state") != "[UNLABELED]"
                    or any(row.get(k) is not False for k in DENIED_PERMISSIONS)
                    or row["scope_sha256"] != item["trace"]["sha256"]
                    or row["split"] not in ("train", "expansion")
                    or any(row[k] != item[k] for k in INDEX_IDENTITY)
                ):
                    raise ValueError(f"Invalid V2 record permissions at {addr}")
                out.append(row)
        if stream.read(1) or len(seen_addresses) != receipt["counts"]["pages"]:
            raise ValueError("Unindexed trailing bytes or page-count mismatch in V2 fields.jsonl")
    return out


def _parse_table_track(slots: list[dict[str, Any]]) -> FlowV7TableObservation:
    if len(slots) != TABLE_SLOTS:
        raise ValueError(f"Expected {TABLE_SLOTS} table slots, got {len(slots)}")
    used: list[float] = []
    used_mask: list[bool] = []
    x_start: list[float] = []
    x_start_mask: list[bool] = []
    hdr_div: list[float] = []
    hdr_div_mask: list[bool] = []
    body_div: list[float] = []
    body_div_mask: list[bool] = []
    for i, slot in enumerate(slots):
        m, v = slot["mask"], slot["values"]
        u_m = bool(m["used"])
        used_mask.append(u_m)
        used.append(1.0 if (u_m and v["used"] is True) else 0.0)
        x_m = bool(m["x_start"])
        x_start_mask.append(x_m)
        x_start.append(float(v["x_start"]) if x_m else 0.0)
        h_m = bool(m["header"]) and i > 0
        hdr_div_mask.append(h_m)
        hdr_div.append(1.0 if (h_m and v["header"] is True) else 0.0)
        b_m = bool(m["body"]) and i > 0
        body_div_mask.append(b_m)
        body_div.append(1.0 if (b_m and v["body"] is True) else 0.0)
    return FlowV7TableObservation(
        used=tuple(used),
        used_mask=tuple(used_mask),
        x_start=tuple(x_start),
        x_start_mask=tuple(x_start_mask),
        header_div=tuple(hdr_div),
        header_div_mask=tuple(hdr_div_mask),
        body_div=tuple(body_div),
        body_div_mask=tuple(body_div_mask),
    )


def _compute_disjoint_pairs(
    regions: list[FlowV7RegionObservation],
    *,
    micro_overlap_tol: float = 1e-6,
) -> tuple[tuple[int, int], ...]:
    """Identify pairs of non-sidebar active regions that are genuinely disjoint in ground truth.

    Exclude intersecting boxes and margin sidebars regardless of their type masks.
    Completing a label must not turn a shared boundary into a disjointness target.
    """
    pairs: list[tuple[int, int]] = []
    n = len(regions)
    for i in range(n):
        ri = regions[i]
        if ri.is_sidebar or not all(ri.box_mask):
            continue
        ax1, ay1, ax2, ay2 = ri.box
        for j in range(i + 1, n):
            rj = regions[j]
            if rj.is_sidebar or not all(rj.box_mask):
                continue
            bx1, by1, bx2, by2 = rj.box
            iw = min(ax2, bx2) - max(ax1, bx1)
            ih = min(ay2, by2) - max(ay1, by1)
            if iw <= micro_overlap_tol or ih <= micro_overlap_tol:
                pairs.append((i, j))
    return tuple(pairs)


def _check_allocations(targets: dict[str, Any]) -> None:
    """Mixed local rows authorize exact types and selectively complete boxes."""
    globals_ = [
        targets["conditioning"],
        targets["page"],
        *(slot for track in targets["tables"].values() for slot in track),
    ]
    if targets["bounds"] or any(any(s["mask"].values()) for s in globals_):
        raise ValueError("Unexpected page, table or bound on an allocations row")
    placed = False
    types = {"semantic_role", "region_kind"}
    for slot in targets["regions"]:
        fields = {k for k, seen in slot["mask"].items() if seen} - {"role_family", "kind_family"}
        if fields == types | set(XY_KEYS):
            placed = True
        elif fields != types:
            raise ValueError("Unexpected region supervision on an allocations row")
    if not placed:
        raise ValueError("An allocations row must include a complete box")


def parse_v2_page(
    row: dict[str, Any],
    *,
    use_transport_family_collapse: bool = False,
) -> FlowV7Page | None:
    """Convert one authenticated V2 JSON row into a compact `FlowV7Page`.

    Drops wholly masked hole slots so they never enter active attention tokens.
    """
    t = row["targets"]
    if row["scope"] == "allocations":
        _check_allocations(t)
    elif row["scope"] not in {"conditional", "localized", "types_only"}:
        raise ValueError("Unknown V2 field scope")
    order: list[str] = t["region_order"]
    raw_regions: list[dict[str, Any]] = t["regions"]
    raw_bounds: dict[str, dict[str, float]] = t["bounds"]
    cond = t["conditioning"]
    pg = t["page"]

    # First pass: collect active slots (at least one observed field or bound) and role counts
    active_raw: list[tuple[str, dict[str, Any], dict[str, float]]] = []
    role_counts: Counter[int] = Counter()
    for rid, slot in zip(order, raw_regions, strict=True):
        m = slot["mask"]
        b = raw_bounds.get(rid, {})
        if not any(m.values()) and not b:
            continue
        v = slot["values"]
        role_str = v["semantic_role"] if m["semantic_role"] else None
        if use_transport_family_collapse and role_str in {
            "vessel_only",
            "vessel_voyage",
            "voyage_only",
        }:
            role_id = 0
        else:
            role_id = ROLE_TO_ID[role_str] if role_str is not None else 0
        if role_id > 0:
            role_counts[role_id] += 1
        active_raw.append((rid, slot, b))

    if not active_raw:
        return None

    parsed_regions: list[FlowV7RegionObservation] = []
    for rid, slot, b in active_raw:
        m, v = slot["mask"], slot["values"]
        role_str = v["semantic_role"] if m["semantic_role"] else None
        fam_str = (
            v["role_family"]
            if m["role_family"]
            else (ROLE_TO_FAMILY.get(role_str) if role_str is not None else None)
        )
        if use_transport_family_collapse and role_str in {
            "vessel_only",
            "vessel_voyage",
            "voyage_only",
        }:
            role_id = 0
            fam_str = "transport"
        else:
            role_id = ROLE_TO_ID[role_str] if role_str is not None else 0
        fam_id = ROLE_FAMILY_TO_ID[fam_str] if fam_str is not None else 0
        kind_str = v["region_kind"] if m["region_kind"] else None
        kind_id = KIND_TO_ID[kind_str] if kind_str is not None else 0
        mult = min(MAX_ROLE_MULTIPLICITY, role_counts[role_id] if role_id > 0 else 1)

        box_vals = tuple(float(v[k]) if m[k] else 0.0 for k in XY_KEYS)
        box_mask = tuple(bool(m[k]) for k in XY_KEYS)
        bnd_vals = tuple(float(b[k]) if k in b else 0.0 for k in XY_KEYS)
        bnd_mask = tuple(k in b for k in XY_KEYS)
        bp_vals = tuple(1.0 if (m[k] and v[k] is True) else 0.0 for k in BORDER_KEYS)
        bp_mask = tuple(bool(m[k]) for k in BORDER_KEYS)

        ch_m = bool(m["static_chrome_kind"])
        ch_id = CHROME_TO_ID[v["static_chrome_kind"]] if ch_m else 0
        pl_m = bool(m["caption_placement"])
        pl_id = PLACEMENT_TO_ID[v["caption_placement"]] if pl_m else 0
        lb_m = bool(m["n_static_lines_bucket"])
        lb_id = LINE_BUCKET_TO_ID[v["n_static_lines_bucket"]] if lb_m else 0
        or_m = bool(m["orientation"])
        or_id = ORIENTATION_TO_ID[v["orientation"]] if or_m else 0
        ch_h_m = bool(m["caption_h_norm"])
        ch_h_v = encode_caption_h(v["caption_h_norm"]) if ch_h_m else 0.0

        is_sidebar = (role_str == "margin_sidebar") or (kind_str == "margin_sidebar")
        parsed_regions.append(
            FlowV7RegionObservation(
                region_id=rid,
                role_id=role_id,
                role_family_id=fam_id,
                kind_id=kind_id,
                role_mult=mult,
                is_sidebar=is_sidebar,
                box=box_vals,
                box_mask=box_mask,
                bounds=bnd_vals,
                bounds_mask=bnd_mask,
                border_present=bp_vals,
                border_mask=bp_mask,
                chrome_id=ch_id,
                chrome_mask=ch_m,
                placement_id=pl_id,
                placement_mask=pl_m,
                line_bucket_id=lb_id,
                line_bucket_mask=lb_m,
                orientation_id=or_id,
                orientation_mask=or_m,
                caption_h_scaled=ch_h_v,
                caption_h_mask=ch_h_m,
            )
        )

    pr_str = cond["values"]["page_role"] if cond["mask"]["page_role"] else None
    pr_id = PAGE_ROLE_TO_ID[pr_str] if pr_str is not None else 0
    fs_str = cond["values"]["form_style"] if cond["mask"]["form_style"] else None
    fs_id = FORM_STYLE_TO_ID[fs_str] if fs_str is not None else 0
    if cond["mask"]["has_freight_table"]:
        fr_ctrl_id = 2 if cond["values"]["has_freight_table"] is True else 1
    else:
        fr_ctrl_id = 0

    asp_m = bool(pg["mask"]["aspect_ratio"])
    asp_v = (
        encode_aspect_ratio(pg["values"]["aspect_ratio"]) if asp_m else encode_aspect_ratio(0.7071)
    )

    logical_idx = int(row["logical_index"])
    staged_hint = "F" if logical_idx == 0 else ("L" if pr_str == "legal_terms" else "R")

    return FlowV7Page(
        sha256=row["sha256"],
        page_index=int(row["page_index"]),
        logical_index=logical_idx,
        pdf_id=row["pdf_id"],
        annotation_lane=row["annotation_lane"],
        split_group_id=row["split_group_id"],
        isolation_group_id=row["isolation_group_id"],
        scope=row["scope"],
        staged_role_hint=staged_hint,
        page_role_id=pr_id,
        form_style_id=fs_id,
        has_freight_ctrl_id=fr_ctrl_id,
        aspect_norm=asp_v,
        aspect_mask=asp_m,
        regions=tuple(parsed_regions),
        cargo_track=_parse_table_track(t["tables"]["cargo"]),
        freight_track=_parse_table_track(t["tables"]["freight"]),
        disjoint_pairs=_compute_disjoint_pairs(parsed_regions),
    )


def load_v2_pages(
    directory: Path,
    summary_sha256: str,
    *,
    lanes: frozenset[str],
    min_active_boxes: int = 1,
    include_types_only: bool = False,
    use_transport_family_collapse: bool = False,
) -> list[FlowV7Page]:
    """Load and parse authenticated `FlowV7Page` objects from `ml-release-12823-v2`."""
    raw_rows = iter_v2_records_checked(directory, summary_sha256, lanes=lanes)
    pages: list[FlowV7Page] = []
    for row in raw_rows:
        if not include_types_only and row["scope"] == "types_only":
            continue
        page = parse_v2_page(row, use_transport_family_collapse=use_transport_family_collapse)
        if page is None:
            continue
        has_any_coord = any(any(r.box_mask) for r in page.regions)
        if min_active_boxes > 0 and page.n_fully_boxed < min_active_boxes and not has_any_coord:
            continue
        if min_active_boxes > 0 and page.n_fully_boxed < min_active_boxes:
            continue
        pages.append(page)
    return pages


def build_group_disjoint_split(
    pages: list[FlowV7Page],
    *,
    val_group_fraction: float = 0.20,
    seed: int = 20261224,
) -> tuple[list[FlowV7Page], list[FlowV7Page], dict[str, Any]]:
    """Build a deterministic `isolation_group_id`-disjoint train/val split.

    Validation ALWAYS comes exclusively from unseen `development` isolation groups so
    `dev`-only runs and `dev + known_form` runs are evaluated on the EXACT SAME unseen fold!
    Large multi-bill `development` outlier groups (>25 pages) stay in train so the validation
    fold remains balanced across ~50 genuinely independent form groups.
    """
    dev_pages = [p for p in pages if p.annotation_lane == "development"]
    if not dev_pages:
        raise ValueError(
            "Cannot build unseen development validation fold: 0 development pages loaded"
        )

    dev_groups: dict[str, list[FlowV7Page]] = defaultdict(list)
    for p in dev_pages:
        dev_groups[p.isolation_group_id].append(p)

    # Sort deterministically, keep extreme outlier groups (>25 pages) in train to keep val diverse
    eligible_val_groups = sorted(g for g, members in dev_groups.items() if len(members) <= 25)
    # Stratify into dense-cover groups (has a cover with >=15 typed boxes) vs others
    dense_g = [
        g
        for g in eligible_val_groups
        if any(p.logical_index == 0 and p.n_typed_boxed >= 15 for p in dev_groups[g])
    ]
    other_g = [g for g in eligible_val_groups if g not in set(dense_g)]

    rng = np.random.default_rng(seed)
    dense_perm = list(rng.permutation(dense_g))
    other_perm = list(rng.permutation(other_g))

    n_val_dense = max(1, round(len(dense_perm) * val_group_fraction))
    n_val_other = max(1, round(len(other_perm) * val_group_fraction)) if other_perm else 0
    val_group_ids: set[str] = set(dense_perm[:n_val_dense]) | set(other_perm[:n_val_other])

    val_pages = [p for p in pages if p.isolation_group_id in val_group_ids]
    train_pages = [p for p in pages if p.isolation_group_id not in val_group_ids]

    # Loud zero-leakage assertions on BOTH isolation_group_id and split_group_id!
    train_iso = {p.isolation_group_id for p in train_pages}
    val_iso = {p.isolation_group_id for p in val_pages}
    train_sg = {p.split_group_id for p in train_pages}
    val_sg = {p.split_group_id for p in val_pages}
    if train_iso & val_iso:
        raise AssertionError(f"Isolation-group leakage detected: {len(train_iso & val_iso)} groups")
    if train_sg & val_sg:
        raise AssertionError(f"Shipment-group leakage detected: {len(train_sg & val_sg)} groups")
    if any(p.annotation_lane != "development" for p in val_pages):
        raise AssertionError("Validation fold must contain only unseen development lane pages")

    stats = {
        "train_pages": len(train_pages),
        "val_pages": len(val_pages),
        "train_covers": sum(1 for p in train_pages if p.logical_index == 0),
        "val_covers": sum(1 for p in val_pages if p.logical_index == 0),
        "train_isolation_groups": len(train_iso),
        "val_isolation_groups": len(val_iso),
        "val_dense_covers_ge15": sum(
            1 for p in val_pages if p.logical_index == 0 and p.n_typed_boxed >= 15
        ),
        "train_dev_pages": sum(1 for p in train_pages if p.annotation_lane == "development"),
        "train_known_form_pages": sum(1 for p in train_pages if p.annotation_lane == "known_form"),
        "val_group_ids_sha256": _sha256_bytes("\n".join(sorted(val_iso)).encode("utf-8"))[:16],
    }
    return train_pages, val_pages, stats


def compute_group_balanced_weights(
    pages: list[FlowV7Page],
    *,
    alpha: float = 0.50,
    max_weight_cap: float = 1.0,
) -> np.ndarray:
    """Compute per-page sampling probabilities `∝ 1 / group_size^alpha`.

    Prevents the 1,578-page `known_form` mega-group from dominating batches while keeping
    per-observation training `loss_weight == 1` inside every batch.
    """
    if not pages:
        raise ValueError("Cannot compute sampling weights for empty page list")
    if alpha < 0.0:
        raise ValueError(f"group_balance_alpha must be >= 0, got {alpha}")
    counts = Counter(p.isolation_group_id for p in pages)
    raw = np.array(
        [min(max_weight_cap, 1.0 / (counts[p.isolation_group_id] ** alpha)) for p in pages],
        dtype=np.float64,
    )
    total = float(raw.sum())
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("Non-positive sampling weight total")
    return raw / total


@dataclass
class FlowV7Batch:
    """Padded tensor batch for strictly masked `RoleConditionedFlowV7DiT` training & eval."""

    active_mask: (
        torch.Tensor
    )  # [B, M] bool (True ONLY for active region tokens; False for batch pad)
    role_ids: torch.Tensor  # [B, M] long
    role_family_ids: torch.Tensor  # [B, M] long
    kind_ids: torch.Tensor  # [B, M] long
    role_mult: torch.Tensor  # [B, M] long (1..MAX_ROLE_MULTIPLICITY)
    is_sidebar: torch.Tensor  # [B, M] bool

    # Continuous targets + exact boolean observation masks
    box_x1: torch.Tensor  # [B, M, 4] float
    box_mask: torch.Tensor  # [B, M, 4] bool
    bounds_val: torch.Tensor  # [B, M, 4] float (x1_ub, y1_ub, x2_lb, y2_lb)
    bounds_mask: torch.Tensor  # [B, M, 4] bool
    caption_h_x1: torch.Tensor  # [B, M] float
    caption_h_mask: torch.Tensor  # [B, M] bool
    aspect_x1: torch.Tensor  # [B, 1] float
    aspect_mask: torch.Tensor  # [B, 1] bool

    # Discrete targets + exact boolean observation masks
    border_present: torch.Tensor  # [B, M, 4] float (0.0 / 1.0)
    border_mask: torch.Tensor  # [B, M, 4] bool
    chrome_ids: torch.Tensor  # [B, M] long
    chrome_mask: torch.Tensor  # [B, M] bool
    placement_ids: torch.Tensor  # [B, M] long
    placement_mask: torch.Tensor  # [B, M] bool
    line_bucket_ids: torch.Tensor  # [B, M] long
    line_bucket_mask: torch.Tensor  # [B, M] bool
    orientation_ids: torch.Tensor  # [B, M] long
    orientation_mask: torch.Tensor  # [B, M] bool

    # Page conditioning controls (0 = [NULL])
    page_role_ids: torch.Tensor  # [B] long
    form_style_ids: torch.Tensor  # [B] long
    has_freight_ctrl_ids: torch.Tensor  # [B] long

    # Table column tracks: [B, 2, 7] (0=cargo, 1=freight)
    table_used: torch.Tensor  # [B, 2, 7] float
    table_used_mask: torch.Tensor  # [B, 2, 7] bool
    table_x1: torch.Tensor  # [B, 2, 7] float
    table_x_mask: torch.Tensor  # [B, 2, 7] bool
    table_hdr_div: torch.Tensor  # [B, 2, 7] float
    table_hdr_div_mask: torch.Tensor  # [B, 2, 7] bool
    table_body_div: torch.Tensor  # [B, 2, 7] float
    table_body_div_mask: torch.Tensor  # [B, 2, 7] bool

    # Ground-truth disjoint non-sidebar mask [B, M, M] (upper triangular bool)
    disjoint_pair_mask: torch.Tensor

    def to(self, device: torch.device | str) -> FlowV7Batch:
        return FlowV7Batch(
            **{name: getattr(self, name).to(device) for name in self.__dataclass_fields__}
        )

    def select_rows(self, indices: torch.Tensor, *, max_m: int | None = None) -> FlowV7Batch:
        """Vectorized row selection trimmed to the selected batch's max active regions."""
        if max_m is None:
            act = self.active_mask.index_select(0, indices)
            max_m = max(1, int(act.sum(dim=1).max().item()))
        out: dict[str, torch.Tensor] = {}
        for name in self.__dataclass_fields__:
            t = getattr(self, name).index_select(0, indices)
            if name == "disjoint_pair_mask":
                t = t[:, :max_m, :max_m]
            elif t.ndim >= 2 and name not in (
                "aspect_x1",
                "aspect_mask",
                "table_used",
                "table_used_mask",
                "table_x1",
                "table_x_mask",
                "table_hdr_div",
                "table_hdr_div_mask",
                "table_body_div",
                "table_body_div_mask",
            ):
                t = t[:, :max_m]
            out[name] = t
        return FlowV7Batch(**out)


def collate_flow_v7_pages(
    pages: list[FlowV7Page],
    *,
    fill_hidden_with_nan: bool = False,
) -> FlowV7Batch:
    """Collate variable-length `FlowV7Page` objects into a padded `FlowV7Batch`.

    When `fill_hidden_with_nan=True` (used in invariance unit tests!), every masked
    continuous target scalar is filled with `NaN` so any accidental read of hidden storage
    fails loudly!
    """
    if not pages:
        raise ValueError("Cannot collate an empty batch of FlowV7Page objects")
    bsz = len(pages)
    max_m = max(p.n_regions for p in pages)
    fill_val = float("nan") if fill_hidden_with_nan else 0.0

    active_mask = torch.zeros((bsz, max_m), dtype=torch.bool)
    role_ids = torch.zeros((bsz, max_m), dtype=torch.long)
    role_family_ids = torch.zeros((bsz, max_m), dtype=torch.long)
    kind_ids = torch.zeros((bsz, max_m), dtype=torch.long)
    role_mult = torch.ones((bsz, max_m), dtype=torch.long)
    is_sidebar = torch.zeros((bsz, max_m), dtype=torch.bool)

    box_x1 = torch.full((bsz, max_m, 4), fill_val, dtype=torch.float32)
    box_mask = torch.zeros((bsz, max_m, 4), dtype=torch.bool)
    bounds_val = torch.full((bsz, max_m, 4), fill_val, dtype=torch.float32)
    bounds_mask = torch.zeros((bsz, max_m, 4), dtype=torch.bool)
    caption_h_x1 = torch.full((bsz, max_m), fill_val, dtype=torch.float32)
    caption_h_mask = torch.zeros((bsz, max_m), dtype=torch.bool)
    aspect_x1 = torch.full((bsz, 1), fill_val, dtype=torch.float32)
    aspect_mask = torch.zeros((bsz, 1), dtype=torch.bool)

    border_present = torch.zeros((bsz, max_m, 4), dtype=torch.float32)
    border_mask = torch.zeros((bsz, max_m, 4), dtype=torch.bool)
    chrome_ids = torch.zeros((bsz, max_m), dtype=torch.long)
    chrome_mask = torch.zeros((bsz, max_m), dtype=torch.bool)
    placement_ids = torch.zeros((bsz, max_m), dtype=torch.long)
    placement_mask = torch.zeros((bsz, max_m), dtype=torch.bool)
    line_bucket_ids = torch.zeros((bsz, max_m), dtype=torch.long)
    line_bucket_mask = torch.zeros((bsz, max_m), dtype=torch.bool)
    orientation_ids = torch.zeros((bsz, max_m), dtype=torch.long)
    orientation_mask = torch.zeros((bsz, max_m), dtype=torch.bool)

    page_role_ids = torch.zeros((bsz,), dtype=torch.long)
    form_style_ids = torch.zeros((bsz,), dtype=torch.long)
    has_freight_ctrl_ids = torch.zeros((bsz,), dtype=torch.long)

    table_used = torch.zeros((bsz, 2, TABLE_SLOTS), dtype=torch.float32)
    table_used_mask = torch.zeros((bsz, 2, TABLE_SLOTS), dtype=torch.bool)
    table_x1 = torch.full((bsz, 2, TABLE_SLOTS), fill_val, dtype=torch.float32)
    table_x_mask = torch.zeros((bsz, 2, TABLE_SLOTS), dtype=torch.bool)
    table_hdr_div = torch.zeros((bsz, 2, TABLE_SLOTS), dtype=torch.float32)
    table_hdr_div_mask = torch.zeros((bsz, 2, TABLE_SLOTS), dtype=torch.bool)
    table_body_div = torch.zeros((bsz, 2, TABLE_SLOTS), dtype=torch.float32)
    table_body_div_mask = torch.zeros((bsz, 2, TABLE_SLOTS), dtype=torch.bool)

    disjoint_pair_mask = torch.zeros((bsz, max_m, max_m), dtype=torch.bool)

    for b, p in enumerate(pages):
        page_role_ids[b] = p.page_role_id
        form_style_ids[b] = p.form_style_id
        has_freight_ctrl_ids[b] = p.has_freight_ctrl_id
        aspect_mask[b, 0] = p.aspect_mask
        if p.aspect_mask:
            aspect_x1[b, 0] = p.aspect_norm

        for i, reg in enumerate(p.regions):
            active_mask[b, i] = True
            role_ids[b, i] = reg.role_id
            role_family_ids[b, i] = reg.role_family_id
            kind_ids[b, i] = reg.kind_id
            role_mult[b, i] = reg.role_mult
            is_sidebar[b, i] = reg.is_sidebar
            for c in range(4):
                box_mask[b, i, c] = reg.box_mask[c]
                if reg.box_mask[c]:
                    box_x1[b, i, c] = reg.box[c]
                bounds_mask[b, i, c] = reg.bounds_mask[c]
                if reg.bounds_mask[c]:
                    bounds_val[b, i, c] = reg.bounds[c]
                border_mask[b, i, c] = reg.border_mask[c]
                if reg.border_mask[c]:
                    border_present[b, i, c] = reg.border_present[c]
            chrome_mask[b, i] = reg.chrome_mask
            if reg.chrome_mask:
                chrome_ids[b, i] = reg.chrome_id
            placement_mask[b, i] = reg.placement_mask
            if reg.placement_mask:
                placement_ids[b, i] = reg.placement_id
            line_bucket_mask[b, i] = reg.line_bucket_mask
            if reg.line_bucket_mask:
                line_bucket_ids[b, i] = reg.line_bucket_id
            orientation_mask[b, i] = reg.orientation_mask
            if reg.orientation_mask:
                orientation_ids[b, i] = reg.orientation_id
            caption_h_mask[b, i] = reg.caption_h_mask
            if reg.caption_h_mask:
                caption_h_x1[b, i] = reg.caption_h_scaled

        for ti, trk in enumerate((p.cargo_track, p.freight_track)):
            for s in range(TABLE_SLOTS):
                table_used_mask[b, ti, s] = trk.used_mask[s]
                if trk.used_mask[s]:
                    table_used[b, ti, s] = trk.used[s]
                table_x_mask[b, ti, s] = trk.x_start_mask[s]
                if trk.x_start_mask[s]:
                    table_x1[b, ti, s] = trk.x_start[s]
                table_hdr_div_mask[b, ti, s] = trk.header_div_mask[s]
                if trk.header_div_mask[s]:
                    table_hdr_div[b, ti, s] = trk.header_div[s]
                table_body_div_mask[b, ti, s] = trk.body_div_mask[s]
                if trk.body_div_mask[s]:
                    table_body_div[b, ti, s] = trk.body_div[s]

        for i, j in p.disjoint_pairs:
            disjoint_pair_mask[b, i, j] = True

    return FlowV7Batch(
        active_mask=active_mask,
        role_ids=role_ids,
        role_family_ids=role_family_ids,
        kind_ids=kind_ids,
        role_mult=role_mult,
        is_sidebar=is_sidebar,
        box_x1=box_x1,
        box_mask=box_mask,
        bounds_val=bounds_val,
        bounds_mask=bounds_mask,
        caption_h_x1=caption_h_x1,
        caption_h_mask=caption_h_mask,
        aspect_x1=aspect_x1,
        aspect_mask=aspect_mask,
        border_present=border_present,
        border_mask=border_mask,
        chrome_ids=chrome_ids,
        chrome_mask=chrome_mask,
        placement_ids=placement_ids,
        placement_mask=placement_mask,
        line_bucket_ids=line_bucket_ids,
        line_bucket_mask=line_bucket_mask,
        orientation_ids=orientation_ids,
        orientation_mask=orientation_mask,
        page_role_ids=page_role_ids,
        form_style_ids=form_style_ids,
        has_freight_ctrl_ids=has_freight_ctrl_ids,
        table_used=table_used,
        table_used_mask=table_used_mask,
        table_x1=table_x1,
        table_x_mask=table_x_mask,
        table_hdr_div=table_hdr_div,
        table_hdr_div_mask=table_hdr_div_mask,
        table_body_div=table_body_div,
        table_body_div_mask=table_body_div_mask,
        disjoint_pair_mask=disjoint_pair_mask,
    )
