"""Compositional Multi-Page Realizer for Two-Stage Multi-Page Layout Flow.

Realizes `Page 0` (`MacroLayoutBlueprint`) together with `0..4` generated continuation pages
(`ContinuationPageBlueprint`s from `ContinuationPageDiTFlow` + `PageSequencePrior`):
  1. Warps Donor C's cargo/container continuation pages smoothly onto the learned continuation
     blueprint's margins, vertical bands, and exact Page-0 canvas aspect ratio (`|Δaspect| == 0`).
  2. Composes verified zero-GT distractor pages (`legal_terms`, `freight_schedule`,
     `sparse_overflow`) from `ContinuationDistractorPool` at exact mid-document or trailing page
     indices planned by Stage 2a (`PageSequencePrior`), warped onto `ContinuationPageDiTFlow`'s
     learned 14-slot geometry while keeping R33 ground-truth targets 100% invariant.
  3. Enforces fail-closed Gate-0 (`validate` + zero `has_severe_box_collision` across ALL pages
     `0..N-1`) and Gate-B (`verify_target_grounding`) on every emitted document.
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from document_ocr.spatial_inputs.paddle import (
    PaddlePage,
    PaddleRegion,
    pages_from_record,
    serialize,
    validate,
)
from document_ocr.spatial_inputs.paddle_layout_jitter import (
    PaddleLayoutJitterPolicy,
    pages_to_dicts,
)
from document_ocr.synthesis.direct_layout.blueprint import verify_target_grounding
from document_ocr.synthesis.direct_layout.hybrid_pool import HybridTemplatePool, PageBucket
from document_ocr.synthesis.direct_layout.macro_layout.continuation_extractor import (
    classify_continuation_archetype,
)
from document_ocr.synthesis.direct_layout.macro_layout.continuation_schema import (
    DISTRACTOR_ARCHETYPES,
    MAX_TOTAL_PAGES,
    ContinuationPageBlueprint,
    RiderArchetype,
)
from document_ocr.synthesis.direct_layout.macro_layout.extractor import (
    _ISO_CTR_RE,
    _PKG_VAL_RE,
    _VOL_VAL_RE,
    _WEIGHT_VAL_RE,
)
from document_ocr.synthesis.direct_layout.macro_layout.realizer import (
    RealizationConfig,
    _brands_compatible,
    _regions_to_norm_items,
    realize_macro_blueprint,
)
from document_ocr.synthesis.direct_layout.macro_layout.schema import MacroLayoutBlueprint
from document_ocr.synthesis.direct_layout.ocr_noise import PaddleOcrBoxNoisePolicy
from document_ocr.synthesis.direct_layout.zone_mix import (
    _EXPLICIT_NEG_FOOTER_RE,
    _NON_NEG_FOOTER_RE,
    _detect_brands,
    _norm_alnum,
    has_rider_bl_conflict,
    has_severe_box_collision,
)
from document_ocr.synthesis.paddle_reflow import rectangle_order


@dataclass(frozen=True)
class ZeroGtDistractorPage:
    """A real non-target continuation page verified to contain zero KIE ground-truth entities."""

    distractor_id: str
    source_document_id: str
    source_page_index: int
    archetype: RiderArchetype
    is_two_column: bool
    brands: frozenset[str]
    page: PaddlePage

    @property
    def char_count(self) -> int:
        """Total OCR text characters across all regions on this distractor page."""
        return sum(len(str(r.text or "")) for r in self.page.regions)


def _page_is_zero_gt_safe(
    page: PaddlePage,
    source_target: Mapping[str, Any] | None = None,
) -> bool:
    """Fail-closed check ensuring a candidate distractor page has zero target entities."""
    if not page.regions:
        return False
    full_text = " ".join(str(r.text or "").strip() for r in page.regions if r.text)
    if len(full_text) < 25:
        return False
    # Reject any page carrying ISO container numbers, package quantities, weights, or volumes.
    if (
        _ISO_CTR_RE.search(full_text)
        or _WEIGHT_VAL_RE.search(full_text)
        or _PKG_VAL_RE.search(full_text)
        or _VOL_VAL_RE.search(full_text)
    ):
        return False

    # Reject any page repeating the source document's B/L number, vessel, or party names.
    if source_target:
        norm_page = _norm_alnum(full_text)
        needles: list[str] = []
        bl = source_target.get("billOfLadingNumber")
        if isinstance(bl, str) and len(_norm_alnum(bl)) >= 5:
            needles.append(_norm_alnum(bl))
        parties = source_target.get("parties") or {}
        if isinstance(parties, Mapping):
            for pkey in ("shipper", "consignee"):
                party = parties.get(pkey)
                if isinstance(party, Mapping) and isinstance(party.get("name"), str):
                    n = _norm_alnum(party["name"])[:22]
                    if len(n) >= 6:
                        needles.append(n)
        for needle in needles:
            if needle in norm_page:
                return False

    return True


class ContinuationDistractorPool:
    """Index of verified zero-GT continuation pages (`legal_terms`, `freight_schedule`, etc.)."""

    def __init__(self, entries: Sequence[ZeroGtDistractorPage]) -> None:
        self.entries: tuple[ZeroGtDistractorPage, ...] = tuple(entries)
        self._by_archetype: dict[RiderArchetype, list[ZeroGtDistractorPage]] = {}
        for entry in self.entries:
            self._by_archetype.setdefault(entry.archetype, []).append(entry)

    def __len__(self) -> int:
        return len(self.entries)

    @classmethod
    def from_records(
        cls,
        records: Sequence[Mapping[str, Any]],
        *,
        max_per_archetype: int = 400,
        deduplicate_text: bool = False,
        max_box_height_norm: float | None = None,
    ) -> ContinuationDistractorPool:
        """Mine verified zero-GT distractor pages from real multi-page OCR records."""
        entries: list[ZeroGtDistractorPage] = []
        counts: Counter[RiderArchetype] = Counter()
        seen_text_hashes: set[str] = set()

        for rec in records:
            pages = pages_from_record(rec)
            if len(pages) < 2:
                continue
            doc_id = str(rec.get("documentId") or "unknown")
            raw_target = rec.get("target") or {}
            target = (
                raw_target.get("documentPatch")
                if isinstance(raw_target, Mapping) and "documentPatch" in raw_target
                else (raw_target if isinstance(raw_target, Mapping) else {})
            )
            vessel = str(((target or {}).get("transport") or {}).get("vesselName") or "")

            for p_idx in range(1, min(len(pages), MAX_TOTAL_PAGES)):
                page = pages[p_idx]
                arch = classify_continuation_archetype(page, target=target)
                if arch not in DISTRACTOR_ARCHETYPES:
                    continue
                if counts[arch] >= max_per_archetype:
                    continue
                if not _page_is_zero_gt_safe(page, target):
                    continue
                if has_severe_box_collision(page):
                    continue
                if max_box_height_norm is not None:
                    ph = max(float(page.height), 1.0)
                    if any(
                        ((float(r.box[3]) - float(r.box[1])) / ph) > max_box_height_norm
                        for r in page.regions
                    ):
                        continue

                pw = max(float(page.width), 1.0)
                left_n = sum(1 for r in page.regions if (float(r.box[2]) / pw) <= 0.515)
                right_n = sum(1 for r in page.regions if (float(r.box[0]) / pw) >= 0.485)
                is_two_col = (
                    left_n >= 8
                    and right_n >= 8
                    and (left_n + right_n) / max(len(page.regions), 1) >= 0.72
                )
                page_txt = " ".join(str(r.text or "") for r in page.regions)
                if deduplicate_text:
                    norm_key = _norm_alnum(page_txt)[:600]
                    txt_hash = hashlib.sha256(norm_key.encode("utf-8")).hexdigest()[:16]
                    if txt_hash in seen_text_hashes:
                        continue
                    seen_text_hashes.add(txt_hash)
                brands = frozenset(_detect_brands(page_txt, exclude_vessel=vessel))
                entries.append(
                    ZeroGtDistractorPage(
                        distractor_id=f"dist_{doc_id}_p{p_idx}",
                        source_document_id=doc_id,
                        source_page_index=p_idx,
                        archetype=arch,
                        is_two_column=is_two_col,
                        brands=brands,
                        page=page,
                    )
                )
                counts[arch] += 1

        return cls(entries)

    def pick_compatible(
        self,
        *,
        archetype: RiderArchetype,
        prefer_two_column: bool,
        host_brands: frozenset[str],
        exclude_doc_ids: frozenset[str],
        rng: random.Random,
        distractor_uses: dict[str, int] | None = None,
        max_uses: int | None = None,
        max_chars_budget: int | None = None,
    ) -> ZeroGtDistractorPage | None:
        """Select a brand-compatible, budget-fitting, usage-balanced zero-GT distractor page."""
        cands = [
            e
            for e in self._by_archetype.get(archetype, ())
            if e.source_document_id not in exclude_doc_ids
            and _brands_compatible(host_brands, e.brands)
            and (max_chars_budget is None or e.char_count <= max_chars_budget)
        ]
        if not cands:
            return None
        if max_uses is not None and distractor_uses is not None:
            under = [e for e in cands if distractor_uses.get(e.distractor_id, 0) < max_uses]
            if under:
                cands = under

        col_match = [e for e in cands if e.is_two_column == prefer_two_column]
        pool = col_match if col_match else cands
        if distractor_uses is not None:
            min_u = min(distractor_uses.get(e.distractor_id, 0) for e in pool)
            pool = [e for e in pool if distractor_uses.get(e.distractor_id, 0) <= min_u + 1]
        return rng.choice(pool)


def warp_continuation_page_to_blueprint(
    page: PaddlePage,
    cont_bp: ContinuationPageBlueprint,
    *,
    page_index: int,
    target_w: float,
    target_h: float,
    cfg: RealizationConfig,
) -> PaddlePage | None:
    """Warp a real continuation or distractor page onto `cont_bp`'s learned margins & exact canvas.

    Preserves exact Page-0 paper aspect ratio (`target_w / target_h`), blends page margins toward
    `ContinuationPageDiTFlow`'s learned `(left_margin, right_margin, top_margin, bottom_margin)`
    within strict non-distortion bounds, preserves physical character legibility, and rejects any
    page that exhibits severe box collisions after warping.
    """
    src_w = float(page.width)
    src_h = float(page.height)
    if src_w <= 1.0 or src_h <= 1.0:
        return None
    if not page.regions:
        return PaddlePage(page_index, target_w, target_h, ())

    items = _regions_to_norm_items(list(page.regions), src_w, src_h)
    sx1 = min(b[0] for b, _ in items)
    sy1 = min(b[1] for b, _ in items)
    sx2 = max(b[2] for b, _ in items)
    sy2 = max(b[3] for b, _ in items)
    src_span_x = max(sx2 - sx1, 0.05)
    src_span_y = max(sy2 - sy1, 0.05)

    # Blend source margins toward the learned continuation blueprint's frame margins.
    target_x1 = max(0.010, min(0.14, 0.45 * sx1 + 0.55 * cont_bp.left_margin))
    target_x2 = max(target_x1 + 0.35, min(0.990, 0.45 * sx2 + 0.55 * cont_bp.right_margin))
    desired_w = target_x2 - target_x1
    scale_x = max(cfg.min_x_scale, min(cfg.max_x_scale, desired_w / src_span_x))
    if target_x1 + src_span_x * scale_x > 0.992:
        scale_x = min(scale_x, (0.992 - target_x1) / src_span_x)
        if scale_x < cfg.min_x_scale:
            target_x1 = min(sx1, 0.015)
            scale_x = min(1.0, (0.992 - target_x1) / src_span_x)
            if scale_x < cfg.min_x_scale:
                return None

    target_y1 = max(0.008, min(0.25, 0.45 * sy1 + 0.55 * cont_bp.top_margin))
    target_y2 = max(target_y1 + 0.25, min(0.990, 0.45 * sy2 + 0.55 * cont_bp.bottom_margin))
    desired_h = target_y2 - target_y1
    scale_y = max(cfg.min_spacing_y_scale, min(1.12, desired_h / src_span_y))
    if target_y1 + src_span_y * scale_y > 0.992:
        scale_y = min(scale_y, (0.992 - target_y1) / src_span_y)
        if scale_y < cfg.min_spacing_y_scale:
            target_y1 = 0.010
            scale_y = min(1.0, (0.992 - target_y1) / src_span_y)
            if scale_y < cfg.min_spacing_y_scale:
                return None

    aspect_shift = (src_w / src_h) / max(target_w / target_h, 1e-4)
    font_h_scale = float(max(0.90, min(1.08, aspect_shift)))

    out_regs: list[PaddleRegion] = []
    for idx, (b, txt) in enumerate(items):
        rx1 = target_x1 + (b[0] - sx1) * scale_x
        ry1 = target_y1 + (b[1] - sy1) * scale_y
        bw = (b[2] - b[0]) * scale_x
        bh = (b[3] - b[1]) * min(scale_y, font_h_scale)
        rx1 = max(0.004, min(0.992, rx1))
        ry1 = max(0.004, min(0.992, ry1))
        rx2 = min(0.996, rx1 + max(bw, cfg.min_box_width_px / target_w))
        ry2 = min(0.996, ry1 + max(bh, cfg.min_box_height_px / target_h))

        px1 = round(rx1 * target_w, 2)
        py1 = round(ry1 * target_h, 2)
        px2 = round(min(target_w, max(px1 + cfg.min_box_width_px, rx2 * target_w)), 2)
        py2 = round(min(target_h, max(py1 + cfg.min_box_height_px, ry2 * target_h)), 2)
        out_regs.append(PaddleRegion(idx, txt, (px1, py1, px2, py2)))

    ordered = rectangle_order(out_regs)
    warped = PaddlePage(page_index, target_w, target_h, tuple(ordered))
    if has_severe_box_collision(warped):
        return None
    return warped


def realize_multipage_blueprint(
    p0_blueprint: MacroLayoutBlueprint,
    cont_blueprints: Sequence[ContinuationPageBlueprint],
    pool: HybridTemplatePool,
    *,
    rng: random.Random,
    distractor_pool: ContinuationDistractorPool | None = None,
    sample_id: str | None = None,
    config: RealizationConfig | None = None,
    jitter_policy: PaddleLayoutJitterPolicy | None = None,
    noise_policy: PaddleOcrBoxNoisePolicy | None = None,
    donor_uses: dict[str, int] | None = None,
    used_record_ids: set[str] | None = None,
    distractor_uses: dict[str, int] | None = None,
    max_distractor_uses: int | None = 8,
    max_legal_distractors: int = 1,
    max_total_chars: int = 33_000,
) -> dict[str, Any] | None:
    """Realize a full multi-page B/L (`Page 0` + `cont_blueprints`) with Gate-0 & Gate-B checks.

    Combines Page-0 realization (via `realize_macro_blueprint`) with compositional Stage-2
    continuation assembly:
      - Native Donor-C rider pages are warped onto cargo/container `ContinuationPageBlueprint`
        geometry.
      - Planned zero-GT distractor pages (`legal_terms`, `freight_schedule`, `sparse_overflow`)
        are sampled from `distractor_pool` and inserted at their exact planned page positions
        (including mid-document `legal_terms` between Page 0 and cargo continuation pages!).
    """
    cfg = config or RealizationConfig()
    plan = list(cont_blueprints[: MAX_TOTAL_PAGES - 1])
    use_distractors = distractor_pool is not None and len(distractor_pool) > 0
    if plan and use_distractors:
        # Match Donor C's native cargo-rider count to the non-distractor continuation slots so
        # inserting planned distractor pages (`legal_terms`, `freight_schedule`, `sparse_overflow`)
        # lands on Stage 2a's planned total page count instead of inflating 2p -> 3p or 3p -> 4p.
        n_content_slots = sum(
            1 for cbp in plan if cbp.condition.archetype not in DISTRACTOR_ARCHETYPES
        )
        required_donor_c_pb: PageBucket = (
            "1_page"
            if n_content_slots == 0
            else ("2_page" if n_content_slots == 1 else "3plus_page")
        )
    else:
        required_donor_c_pb = p0_blueprint.condition.page_bucket

    base_rec = realize_macro_blueprint(
        p0_blueprint,
        pool,
        rng=rng,
        sample_id=sample_id,
        config=cfg,
        jitter_policy=jitter_policy,
        noise_policy=noise_policy,
        donor_uses=donor_uses,
        used_record_ids=used_record_ids,
        required_donor_c_page_bucket=required_donor_c_pb,
    )
    if base_rec is None:
        return None
    if not plan:
        base_rec["continuationArchetypes"] = []
        base_rec["insertedDistractorIds"] = []
        return base_rec

    base_pages = pages_from_record(base_rec)
    p0_page = base_pages[0]
    target_w, target_h = float(p0_page.width), float(p0_page.height)
    native_riders = list(base_pages[1:])

    target_dict = dict(base_rec.get("target") or {})
    vessel = str((target_dict.get("transport") or {}).get("vesselName") or "")
    host_brands = frozenset(
        _detect_brands(str(base_rec.get("joinedRawText") or ""), exclude_vessel=vessel)
    )
    exclude_ids = frozenset(str(d) for d in (base_rec.get("donorIds") or ()))

    # Partition planned continuation slots into cargo/content slots vs zero-GT distractor slots.
    # Cap dense legal T&C distractors to `max_legal_distractors` (real B/Ls have 0% >=2 dense
    # legal sheets) and budget remaining characters against `max_total_chars` (real max ~32.2k).
    final_pages: list[PaddlePage] = [p0_page]
    realized_archetypes: list[RiderArchetype] = []
    inserted_distractor_ids: list[str] = []
    inserted_legal_count = sum(
        1
        for pg in native_riders
        if classify_continuation_archetype(pg, target=target_dict) == "legal_terms"
    )
    reserved_chars = sum(len(str(r.text or "")) for r in p0_page.regions) + sum(
        len(str(r.text or "")) for pg in native_riders for r in pg.regions
    )

    native_cursor = 0
    for cbp in plan:
        next_idx = len(final_pages)
        arch = cbp.condition.archetype
        if (
            arch in DISTRACTOR_ARCHETYPES
            and distractor_pool is not None
            and len(distractor_pool) > 0
        ):
            if arch == "legal_terms" and inserted_legal_count >= max_legal_distractors:
                # Never stack two separate carriers' 20k+ char legal terms sheets in one doc.
                continue
            char_budget = max(0, max_total_chars - reserved_chars)
            picked = distractor_pool.pick_compatible(
                archetype=arch,
                prefer_two_column=cbp.is_two_column,
                host_brands=host_brands,
                exclude_doc_ids=exclude_ids,
                rng=rng,
                distractor_uses=distractor_uses,
                max_uses=max_distractor_uses,
                max_chars_budget=char_budget,
            )
            if picked is not None:
                warped = warp_continuation_page_to_blueprint(
                    picked.page,
                    cbp,
                    page_index=next_idx,
                    target_w=target_w,
                    target_h=target_h,
                    cfg=cfg,
                )
                if warped is not None:
                    final_pages.append(warped)
                    realized_archetypes.append(arch)
                    inserted_distractor_ids.append(picked.distractor_id)
                    reserved_chars += picked.char_count
                    if arch == "legal_terms":
                        inserted_legal_count += 1
                    continue
            # If no budget-fitting distractor exists for a distractor slot, do not fall through
            # to hijack a cargo rider unless native riders actually exist for that slot.
            if arch == "legal_terms" and native_cursor >= len(native_riders):
                continue

        # Otherwise consume the next native Donor-C rider page warped onto `cbp`'s learned frame.
        if native_cursor < len(native_riders):
            warped_native = warp_continuation_page_to_blueprint(
                native_riders[native_cursor],
                cbp,
                page_index=next_idx,
                target_w=target_w,
                target_h=target_h,
                cfg=cfg,
            )
            native_cursor += 1
            if warped_native is None:
                return None
            final_pages.append(warped_native)
            realized_archetypes.append(arch)

    # Never drop remaining native Donor-C rider pages (they may carry GT containers/goods!).
    while native_cursor < len(native_riders) and len(final_pages) < MAX_TOTAL_PAGES:
        rem = native_riders[native_cursor]
        native_cursor += 1
        reindexed = PaddlePage(len(final_pages), rem.width, rem.height, rem.regions)
        final_pages.append(reindexed)
        realized_archetypes.append(classify_continuation_archetype(reindexed, target=target_dict))

    if native_cursor < len(native_riders):
        # Exceeded MAX_TOTAL_PAGES while native GT rider pages remained -> fail closed!
        return None
    if use_distractors and len(final_pages) < 2:
        # Planned multi-page blueprint failed to insert any continuation/distractor page.
        return None

    try:
        validate(final_pages)
    except Exception:
        return None

    host_bl = str(target_dict.get("billOfLadingNumber") or "")
    if any(has_severe_box_collision(pg) for pg in final_pages) or has_rider_bl_conflict(
        final_pages, host_bl
    ):
        return None

    full_text = " ".join(r.text for pg in final_pages for r in pg.regions)
    if len(_detect_brands(full_text, exclude_vessel=vessel)) >= 2:
        return None
    neg = str(target_dict.get("negotiability") or "")
    if neg == "negotiable" and _NON_NEG_FOOTER_RE.search(full_text):
        return None
    if (
        neg == "non_negotiable"
        and _EXPLICIT_NEG_FOOTER_RE.search(full_text)
        and not _NON_NEG_FOOTER_RE.search(full_text)
    ):
        return None
    orig_count = target_dict.get("numberOfOriginals")
    if isinstance(orig_count, int) and orig_count > 0 and _NON_NEG_FOOTER_RE.search(full_text):
        return None

    joined_raw = serialize(final_pages, geometry="none")
    if len(joined_raw) > max_total_chars:
        return None
    if verify_target_grounding(joined_raw, target_dict):
        return None

    updated = dict(base_rec)
    updated["pages"] = pages_to_dicts(final_pages)
    updated["joinedRawText"] = joined_raw
    updated["positionedText"] = serialize(final_pages, geometry="centroid")
    updated["bboxText"] = serialize(final_pages, geometry="bbox")
    updated["continuationArchetypes"] = realized_archetypes
    updated["insertedDistractorIds"] = inserted_distractor_ids
    return updated


def realize_multipage_batch(
    p0_blueprints: Sequence[MacroLayoutBlueprint],
    cont_blueprints_per_doc: Sequence[Sequence[ContinuationPageBlueprint]],
    pool: HybridTemplatePool,
    *,
    distractor_pool: ContinuationDistractorPool | None = None,
    seed: int = 3911,
    config: RealizationConfig | None = None,
    jitter_policy: PaddleLayoutJitterPolicy | None = None,
    noise_policy: PaddleOcrBoxNoisePolicy | None = None,
    donor_uses: dict[str, int] | None = None,
    used_record_ids: set[str] | None = None,
    distractor_uses: dict[str, int] | None = None,
    max_distractor_uses: int | None = 8,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Batch-realize Two-Stage multi-page blueprints with full archetype & aspect telemetry."""
    if len(p0_blueprints) != len(cont_blueprints_per_doc):
        raise ValueError("p0_blueprints and cont_blueprints_per_doc must have identical length")

    rng = random.Random(seed)
    realized: list[dict[str, Any]] = []
    active_donor_uses = donor_uses if donor_uses is not None else {}
    active_used_records = used_record_ids if used_record_ids is not None else set()
    active_distractor_uses = distractor_uses if distractor_uses is not None else {}
    page_hist: Counter[int] = Counter()
    arch_hist: Counter[str] = Counter()
    mid_doc_legal = 0
    max_aspect_drift = 0.0

    for p0, conts in zip(p0_blueprints, cont_blueprints_per_doc, strict=True):
        rec = realize_multipage_blueprint(
            p0,
            conts,
            pool,
            rng=rng,
            distractor_pool=distractor_pool,
            sample_id=f"mp_{p0.blueprint_id}",
            config=config,
            jitter_policy=jitter_policy,
            noise_policy=noise_policy,
            donor_uses=active_donor_uses,
            used_record_ids=active_used_records,
            distractor_uses=active_distractor_uses,
            max_distractor_uses=max_distractor_uses,
        )
        if rec is None:
            continue
        realized.append(rec)
        pages = rec.get("pages") or []
        page_hist[len(pages)] += 1
        archs = list(rec.get("continuationArchetypes") or ())
        for idx, a in enumerate(archs):
            arch_hist[str(a)] += 1
            if a == "legal_terms" and idx < len(archs) - 1:
                mid_doc_legal += 1
        if len(pages) >= 2:
            a0 = float(pages[0]["width"]) / max(float(pages[0]["height"]), 1.0)
            for pg in pages[1:]:
                ak = float(pg["width"]) / max(float(pg["height"]), 1.0)
                max_aspect_drift = max(max_aspect_drift, abs(a0 - ak))
        for did in set(rec.get("donorIds") or ()):
            active_donor_uses[str(did)] = active_donor_uses.get(str(did), 0) + 1
        for rid in rec.get("donorRecordIds") or ():
            if rid:
                active_used_records.add(str(rid))
        for dist_id in set(rec.get("insertedDistractorIds") or ()):
            active_distractor_uses[str(dist_id)] = active_distractor_uses.get(str(dist_id), 0) + 1

    stats = {
        "requested_documents": len(p0_blueprints),
        "realized_documents": len(realized),
        "realize_accept_rate_pct": round(100.0 * len(realized) / max(len(p0_blueprints), 1), 1),
        "page_count_dist": {str(k): v for k, v in sorted(page_hist.items())},
        "continuation_archetype_dist": dict(arch_hist.most_common()),
        "mid_doc_legal_inserts": mid_doc_legal,
        "unique_donors_used": len(active_donor_uses),
        "unique_donor_records_used": len(active_used_records),
        "unique_distractors_used": len(active_distractor_uses),
        "max_p0_pk_aspect_drift": round(max_aspect_drift, 6),
    }
    return realized, stats
