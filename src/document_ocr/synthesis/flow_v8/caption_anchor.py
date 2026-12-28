"""Recover horizontal caption anchors separately from vertical placement.

Read the signed-off field release before V2 coarsened its placement classes.
Check a single paired, purely static OCR line against both frames, identifying
both gaps and conflicts. Never split a fused value, infer from 'above', or transfer
evidence between pages. No text or source identifiers leave the compiler.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from pydantic_core import from_json

from .schema import BoxTuple, RegionEvidence

# SHA-256 of ml-release-12823/summary.json, the parent of the pinned V2 release.
V1_ANCHOR_SHA256 = "960eeaa54679479d18ed7e94cea6b35ea34a66ace39005ebcb090738580e86e0"
Anchor = Literal["left", "center"]
_EXPLICIT: dict[str, Anchor] = {"top_center": "center", "top_left": "left", "inline_left": "left"}
CONFIRMED_ANCHOR_SOURCES = {
    f"v1_{label}{suffix}": axis for label, axis in _EXPLICIT.items() for suffix in ("", "_mixed")
}
_MEASURED = "paired_geometry"
_DISSENT = "paired_geometry_dissent"
INFERRED_ANCHOR_SOURCES = frozenset((_MEASURED, _DISSENT))
Address = tuple[str, int]
Record = dict[str, Any]


def load_caption_anchors(
    extraction_dir: Path, eligible_rows: list[Record]
) -> dict[Address, dict[str, str]]:
    """Only read pinned fields for the same split, physical address and proposal."""
    root = extraction_dir.parent / "ml-release-12823"
    raw = (root / "summary.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != V1_ANCHOR_SHA256:
        raise ValueError("Unverified pre-collapse caption release")
    index = {(r["sha256"], r["page_index"]): r for r in eligible_rows}
    if len(index) != len(eligible_rows):
        raise ValueError("Duplicate caption index address")
    anchors: dict[Address, dict[str, str]] = {}
    for name, digest in json.loads(raw)["files"].items():
        if not name.startswith("fields/"):
            continue
        chunk = (root / name).read_bytes()
        if hashlib.sha256(chunk).hexdigest() != digest:
            raise ValueError(f"Unverified caption field shard {name}")
        for line in chunk.splitlines():
            row = from_json(line, cache_strings="keys")
            addr = row["sha256"], row["page_index"]
            if addr not in index:
                continue
            if (
                addr in anchors
                or not row["field_supervision_approved"]
                or any(
                    row[k] != index[addr][k]
                    for k in (
                        "proposal_sha256",
                        "split",
                        "annotation_lane",
                        "isolation_group_id",
                        "split_group_id",
                    )
                )
            ):
                raise ValueError("Unbound or duplicate pre-collapse caption evidence")
            t = row["targets"]
            # V1 padded every page to the head width. Only named slots are regions.
            n = len(t["region_order"])
            if len(set(t["region_order"])) != n:
                raise ValueError("Duplicate pre-collapse region")
            if any(s["mask"]["caption_placement"] for s in t["regions"][n:]):
                raise ValueError("Unnamed placement in V1 padding")
            anchors[addr] = {
                rid: s["values"]["caption_placement"]
                for rid, s in zip(t["region_order"], t["regions"][:n], strict=True)
                if s["mask"]["caption_placement"] and s["values"]["caption_placement"] in _EXPLICIT
            }
    return anchors


@dataclass(frozen=True, slots=True)
class _Witness:
    prior: str | None
    attribute: str | None
    line: BoxTuple | None
    envelope: BoxTuple | None
    status: str
    dimensions: tuple[float, float] | None = None
    proposal: str | None = None


def _axis(frame: BoxTuple, line: BoxTuple) -> Anchor | None:
    """Compare edge and axis using the row's own height as a scale.

    Adapt the R38 allocation_captions criterion. Preserve a whole row of
    breathing room on either side of a centered heading. A large indent or
    full-width line does not attest left alignment. One pixel covers rounding
    of two independently located sides.
    """
    x, y, u, v = frame
    a, b, c, d = line
    if not (x <= a < c <= u and y <= b < d <= v):
        return None
    h = d - b
    left, right = a - x, u - c
    offset = (left - right) / 2
    if -offset > max(left + 1, h / 2) and left <= h:
        return "left"
    if abs(offset) <= h / 2 and min(left, right) > h + 1:
        return "center"
    return None


def compute_caption_anchors(
    payload: Record,
    proposal: Record,
    cell_row: Record | None,
    attr_row: Record | None,
    prior: dict[str, str] | None,
) -> dict[str, _Witness]:
    """Bind the OCR envelope and the transformed vertices of the same line."""
    addr = proposal["source_sha256"], proposal["source_page_index"]
    if (payload["source_sha256"], payload["source_page_index"]) != addr:
        raise ValueError("Detached native caption record")
    for row in (cell_row, attr_row):
        if row is not None:
            ref = row["binding"]
            if (ref["sha256"], ref["page_index"]) != addr or ref["proposal_sha256"] != proposal[
                "proposal_sha256"
            ]:
                raise ValueError("Detached caption read")
    cells = cell_row["decisions"] if cell_row else None
    attrs = attr_row["decisions"] if attr_row else None
    spans = {v["native_idx"]: v["spans"] for v in cells["ownership"]} if cells else {}
    votes = {v["id"]: v for v in attrs["regions"]} if attrs else {}
    if cells and len(spans) != len(cells["ownership"]):
        raise ValueError("Duplicate caption line ownership")
    if attrs and len(votes) != len(attrs["regions"]):
        raise ValueError("Duplicate caption attribute review")
    regions = {r["id"] for r in proposal["regions"]}
    if len(regions) != len(proposal["regions"]) or (prior and not prior.keys() <= regions):
        raise ValueError("Detached pre-collapse region")
    out = {}
    w, h = proposal["deskew_wh"]
    (a, b, c), (d, e, f) = proposal["deskew_M_fwd"]
    if min(w, h) <= 0 or not all(math.isfinite(z) for z in (w, h, a, b, c, d, e, f)):
        raise ValueError("Invalid caption frame")

    def bounds(points: list[list[float]]) -> BoxTuple:
        xs, ys = zip(*((a * x + b * y + c, d * x + e * y + f) for x, y in points), strict=True)
        return min(xs), min(ys), max(xs), max(ys)

    for r in proposal["regions"]:
        rid = r["id"]
        original = prior.get(rid) if prior else None
        review = votes.get(rid)
        vote = review["caption_placement"] if review else None
        # A disagreement over branding versus field furniture need not
        # contradict two matching print locations. A dynamic-only read does.
        if review and (
            review["basis"] == "dynamic"
            or review["static_chrome_kind"] == "none"
            or (
                review["static_chrome_kind"] not in (None, "caption_only")
                and not (original and original == vote and review["basis"] in ("fixed", "mixed"))
            )
        ):
            vote = "none"
        fixed = r["static_line_ids"]
        if r["mixed_line_ids"] or r["unresolved_line_ids"]:
            out[rid] = _Witness(original, vote, None, None, "mixed_or_unresolved")
        elif len(fixed) == 1 and r["orientation"] == "horizontal":
            idx = fixed[0]
            segments = spans.get(idx)
            if not segments or any(v["region_id"] != rid or v["kind"] != "fixed" for v in segments):
                out[rid] = _Witness(original, vote, None, None, "unconfirmed_ownership")
                continue
            if not 0 <= idx < len(payload["ocr_lines"]):
                raise ValueError("Detached caption line")
            det = payload["ocr_lines"][idx]
            if det["native_idx"] != idx:
                raise ValueError("Detached caption line")
            x, y, u, v = det["box_raw"]
            polygon = bounds(det["polygon_raw"])
            envelope = bounds([[x, y], [u, y], [u, v], [x, v]])
            out[rid] = _Witness(
                original, vote, polygon, envelope, _MEASURED, (w, h), r["caption_placement"]
            )
        elif original:
            out[rid] = _Witness(original, vote, None, None, "no_single_line")
    return out


def apply_caption_anchor(
    reg: RegionEvidence, page_map: dict[str, _Witness] | None
) -> RegionEvidence:
    """An abstention affects this head only, never V2's original masks."""
    wit = page_map.get(reg.region_id) if page_map else None
    if wit is None:
        return reg

    def issue(source: str, value: Anchor | None = None) -> RegionEvidence:
        return replace(reg, caption_anchor=value, caption_anchor_source=source)

    if wit.prior:
        expected = "beside" if wit.prior == "inline_left" else "above"
        if not reg.v2_placement_granted or reg.caption_placement != expected:
            return issue("conflict_v2_placement")
    # V1 independently approved the anchor on a few untyped captions.
    # That does not grant their static class or validate any literal text.
    if reg.orientation != "horizontal" or (
        reg.static_chrome_kind != "caption_only"
        and not (wit.prior and reg.static_chrome_kind is None)
    ):
        return reg
    if reg.print_present is False:
        return issue("conflict_print")
    if (
        reg.reader_adverse_instance
        or reg.attr_adverse_basis
        or reg.reader_explicit_kind_conflict
        or reg.reader_explicit_role_conflict
    ):
        return issue("conflict_region")
    explicit = _EXPLICIT.get(wit.prior) if wit.prior else None
    vote = _EXPLICIT.get(wit.attribute) if wit.attribute else None
    if wit.attribute is not None and (vote is None or (explicit and vote != explicit)):
        return issue("conflict_attribute")
    if explicit and wit.status != _MEASURED:
        if wit.status == "mixed_or_unresolved":
            # V1 separately checked inline order. A fused OCR extent cannot
            # supply an inset, and must never be measured as a caption.
            return issue(f"v1_{wit.prior}_mixed", explicit)
        return issue(f"v1_{wit.prior}", explicit)
    if wit.line is None or wit.envelope is None:
        return issue(wit.status)
    if not reg.v2_box_or_allocated_complete:
        return issue(f"v1_{wit.prior}", explicit) if explicit else issue("incomplete_geometry")
    if wit.dimensions is None:
        raise ValueError("Missing caption frame")
    w, h = wit.dimensions
    axes = {
        _axis((x * w, y * h, u * w, v * h), line)
        for x, y, u, v in (reg.box, reg.proposal_box)
        for line in (wit.line, wit.envelope)
    }
    if explicit:
        if len(axes) == 1 and None not in axes and explicit not in axes:
            return issue("conflict_measured")
        return issue(f"v1_{wit.prior}", explicit)
    if not (
        reg.v2_role_granted
        and reg.v2_kind_granted
        and reg.v2_chrome_granted
        and reg.v2_orientation_granted
        and reg.n_static_lines_bucket == "1"
        and reg.region_kind in ("party_box", "route_box", "ref_box", "execution_box")
        and reg.reader_pair_role_agreed
        and reg.reader_pair_kind_agreed
    ):
        return issue("incomplete_ownership")
    if len(axes) != 1 or None in axes:
        return issue("ambiguous_geometry")
    measured = axes.pop()
    if vote and vote != measured:
        return issue("conflict_attribute")
    if wit.proposal is not None and wit.proposal not in _EXPLICIT:
        return issue("conflict_print")
    # A proposal alone is not a verified target. Distinguish geometric
    # corrections from direct recovery in both the ledger and ablations.
    if wit.proposal and _EXPLICIT[wit.proposal] != measured:
        return issue(_DISSENT, measured)
    return issue(_MEASURED, measured)
