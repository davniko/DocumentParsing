"""Configurable offline coherent page coordinate & aspect jitter for PaddleOCRv6 pages.

Applies a physically realistic, deterministic per-page affine transform — independent
horizontal/vertical scale (aspect stretch), mild scanner tilt around page center,
page-clearance-clamped translation, and bounded micro OCR detector noise — while
strictly preserving text fidelity, positive in-bounds rectangles, column/row relative
geometry, and replayable provenance receipts.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from document_ocr.spatial_inputs.paddle import PaddlePage, PaddleRegion, validate

METHOD = "paddle_coherent_affine_jitter_v2"
_EPS = 1e-6


class PaddleLayoutJitterPolicy(BaseModel):
    """Physically calibrated page geometry jitter limits (ratios of page width/height).

    Default bounds are empirically fitted to real PaddleOCRv6 B/L pages (median box
    height ~0.009, absolute page skew p10=0.00 deg, p50=0.08 deg, p90=0.36 deg) so
    that coherent scale/translation still decorrelates absolute coordinates while
    preserving horizontal same-line overlap geometry for both centroid and 2D spatial
    embedding models.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    seed: int = 3301
    scale_x_min: float = Field(default=0.92, gt=0.5, le=1.0)
    scale_x_max: float = Field(default=1.05, ge=1.0, lt=1.5)
    scale_y_min: float = Field(default=0.92, gt=0.5, le=1.0)
    scale_y_max: float = Field(default=1.05, ge=1.0, lt=1.5)
    zero_angle_prob: float = Field(default=0.40, ge=0.0, le=1.0)
    max_angle_deg: float = Field(default=0.30, ge=0.0, le=5.0)
    max_translation_frac: float = Field(default=0.045, ge=0.0, le=0.25)
    micro_jitter_frac: float = Field(default=0.0005, ge=0.0, le=0.01)
    max_attempts: int = Field(default=64, ge=1, le=512)

    @model_validator(mode="after")
    def _validate_bounds(self) -> PaddleLayoutJitterPolicy:
        if self.scale_x_min > self.scale_x_max:
            raise ValueError("scale_x_min must be <= scale_x_max")
        if self.scale_y_min > self.scale_y_max:
            raise ValueError("scale_y_min must be <= scale_y_max")
        return self


@dataclass(frozen=True, slots=True)
class PageJitterTransform:
    page: int
    mode: str
    scale_x: float
    scale_y: float
    angle_deg: float
    dx: float
    dy: float
    micro_jitter_frac: float
    changed_centroids: int
    total_regions: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "page": self.page,
            "mode": self.mode,
            "scaleX": round(self.scale_x, 6),
            "scaleY": round(self.scale_y, 6),
            "angleDeg": round(self.angle_deg, 6),
            "dx": round(self.dx, 4),
            "dy": round(self.dy, 4),
            "microJitterFrac": self.micro_jitter_frac,
            "changedCentroids": self.changed_centroids,
            "totalRegions": self.total_regions,
        }


def _affine_box(
    box: tuple[float, float, float, float],
    *,
    width: float,
    height: float,
    scale_x: float,
    scale_y: float,
    cos_a: float,
    sin_a: float,
) -> tuple[float, float, float, float]:
    """Scale box dimensions by (scale_x, scale_y) and rotate center around page midpoint."""

    x1, y1, x2, y2 = box
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    half_w = max((x2 - x1) * 0.5 * scale_x, 0.5)
    half_h = max((y2 - y1) * 0.5 * scale_y, 0.5)

    # Transform center in normalized page coordinates so rotation stays aspect-true.
    nx = ((cx / width) - 0.5) * scale_x
    ny = ((cy / height) - 0.5) * scale_y
    rx = nx * cos_a - ny * sin_a + 0.5
    ry = nx * sin_a + ny * cos_a + 0.5

    new_cx = rx * width
    new_cy = ry * height
    return (new_cx - half_w, new_cy - half_h, new_cx + half_w, new_cy + half_h)


def _centroid_int(
    box: tuple[float, float, float, float], width: float, height: float
) -> tuple[int, int]:
    return (
        round((box[0] + box[2]) * 500.0 / width),
        round((box[1] + box[3]) * 500.0 / height),
    )


def _jitter_page(
    page: PaddlePage,
    *,
    policy: PaddleLayoutJitterPolicy,
    identity: str,
) -> tuple[PaddlePage, PageJitterTransform]:
    if not page.regions:
        return page, PageJitterTransform(
            page=page.index,
            mode="empty_page",
            scale_x=1.0,
            scale_y=1.0,
            angle_deg=0.0,
            dx=0.0,
            dy=0.0,
            micro_jitter_frac=policy.micro_jitter_frac,
            changed_centroids=0,
            total_regions=0,
        )

    rng = random.Random(f"{METHOD}:{policy.seed}:{identity}:{page.index}")
    width, height = page.width, page.height
    pad_x = policy.micro_jitter_frac * width
    pad_y = policy.micro_jitter_frac * height
    max_dx = policy.max_translation_frac * width
    max_dy = policy.max_translation_frac * height

    chosen: (
        tuple[float, float, float, float, float, list[tuple[float, float, float, float]]] | None
    ) = None
    mode = "affine_and_micro_jitter"
    # Sample digital-born zero-skew vs. mild scanned tilt once so clearance retries
    # do not bias the bimodal skew mixture.
    use_zero_angle = policy.max_angle_deg == 0.0 or rng.random() < policy.zero_angle_prob

    for _ in range(policy.max_attempts):
        scale_x = rng.uniform(policy.scale_x_min, policy.scale_x_max)
        scale_y = rng.uniform(policy.scale_y_min, policy.scale_y_max)
        angle_deg = (
            0.0 if use_zero_angle else rng.uniform(-policy.max_angle_deg, policy.max_angle_deg)
        )
        rad = math.radians(angle_deg)
        cos_a, sin_a = math.cos(rad), math.sin(rad)

        transformed = [
            _affine_box(
                reg.box,
                width=width,
                height=height,
                scale_x=scale_x,
                scale_y=scale_y,
                cos_a=cos_a,
                sin_a=sin_a,
            )
            for reg in page.regions
        ]
        min_x = min(b[0] for b in transformed)
        min_y = min(b[1] for b in transformed)
        max_x = max(b[2] for b in transformed)
        max_y = max(b[3] for b in transformed)

        low_dx = max(-max_dx, pad_x - min_x)
        high_dx = min(max_dx, (width - pad_x) - max_x)
        low_dy = max(-max_dy, pad_y - min_y)
        high_dy = min(max_dy, (height - pad_y) - max_y)
        if low_dx <= high_dx and low_dy <= high_dy:
            dx = rng.uniform(low_dx, high_dx)
            dy = rng.uniform(low_dy, high_dy)
            chosen = (scale_x, scale_y, angle_deg, dx, dy, transformed)
            break

    if chosen is None:
        # Tight full-bleed page: fall back deterministically to in-bounds shrink-only scale + shift.
        min_x = min(r.box[0] for r in page.regions)
        min_y = min(r.box[1] for r in page.regions)
        max_x = max(r.box[2] for r in page.regions)
        max_y = max(r.box[3] for r in page.regions)
        scale_x = rng.uniform(policy.scale_x_min, 1.0)
        scale_y = rng.uniform(policy.scale_y_min, 1.0)
        transformed = [
            _affine_box(
                reg.box,
                width=width,
                height=height,
                scale_x=scale_x,
                scale_y=scale_y,
                cos_a=1.0,
                sin_a=0.0,
            )
            for reg in page.regions
        ]
        t_min_x = min(b[0] for b in transformed)
        t_min_y = min(b[1] for b in transformed)
        t_max_x = max(b[2] for b in transformed)
        t_max_y = max(b[3] for b in transformed)
        low_dx = max(-max_dx, -t_min_x)
        high_dx = min(max_dx, width - t_max_x)
        low_dy = max(-max_dy, -t_min_y)
        high_dy = min(max_dy, height - t_max_y)
        if low_dx > high_dx or low_dy > high_dy:
            # Extremely tight full-bleed page: translate only within exact clearance.
            scale_x, scale_y = 1.0, 1.0
            transformed = [reg.box for reg in page.regions]
            low_dx = max(-max_dx, -min_x)
            high_dx = min(max_dx, width - max_x)
            low_dy = max(-max_dy, -min_y)
            high_dy = min(max_dy, height - max_y)
            mode = "translation_only_clearance"
        else:
            mode = "shrink_scale_and_translation"
        dx = rng.uniform(low_dx, high_dx) if low_dx < high_dx else low_dx
        dy = rng.uniform(low_dy, high_dy) if low_dy < high_dy else low_dy
        angle_deg = 0.0
        chosen = (scale_x, scale_y, angle_deg, dx, dy, transformed)

    scale_x, scale_y, angle_deg, dx, dy, base_boxes = chosen
    jittered_regions: list[PaddleRegion] = []
    changed_centroids = 0

    for reg, base_box in zip(page.regions, base_boxes, strict=True):
        jx = rng.uniform(-pad_x, pad_x) if pad_x > 0 else 0.0
        jy = rng.uniform(-pad_y, pad_y) if pad_y > 0 else 0.0
        x1 = base_box[0] + dx + jx
        y1 = base_box[1] + dy + jy
        x2 = base_box[2] + dx + jx
        y2 = base_box[3] + dy + jy

        # Clamp strictly into [0, width] x [0, height] while keeping positive area.
        if x1 < 0.0:
            x2 = min(width, x2 - x1)
            x1 = 0.0
        elif x2 > width:
            x1 = max(0.0, x1 - (x2 - width))
            x2 = width
        if y1 < 0.0:
            y2 = min(height, y2 - y1)
            y1 = 0.0
        elif y2 > height:
            y1 = max(0.0, y1 - (y2 - height))
            y2 = height

        new_box = (
            round(x1, 3),
            round(y1, 3),
            round(max(x2, x1 + 1.0), 3),
            round(max(y2, y1 + 1.0), 3),
        )
        # Final strict clamp if +1.0 pushed right/bottom edge by <1px.
        if new_box[2] > width:
            new_box = (round(max(0.0, width - 1.0), 3), new_box[1], width, new_box[3])
        if new_box[3] > height:
            new_box = (new_box[0], round(max(0.0, height - 1.0), 3), new_box[2], height)

        if _centroid_int(new_box, width, height) != _centroid_int(reg.box, width, height):
            changed_centroids += 1
        jittered_regions.append(PaddleRegion(reg.index, reg.text, new_box))

    new_page = PaddlePage(page.index, width, height, tuple(jittered_regions))
    transform = PageJitterTransform(
        page=page.index,
        mode=mode,
        scale_x=scale_x,
        scale_y=scale_y,
        angle_deg=angle_deg,
        dx=dx,
        dy=dy,
        micro_jitter_frac=policy.micro_jitter_frac,
        changed_centroids=changed_centroids,
        total_regions=len(page.regions),
    )
    return new_page, transform


def validate_paddle_layout_jitter(
    before: tuple[PaddlePage, ...],
    after: tuple[PaddlePage, ...],
    *,
    receipt: dict[str, Any],
) -> None:
    """Fail-closed verification that jitter preserved text, bounds, and page coherence."""

    validate(before)
    validate(after)
    if len(before) != len(after):
        raise ValueError("layout jitter changed page count")
    page_receipts = receipt.get("pages")
    if not isinstance(page_receipts, list) or len(page_receipts) != len(before):
        raise ValueError("layout jitter receipt does not match page count")

    for src_page, dst_page, page_meta in zip(before, after, page_receipts, strict=True):
        if (src_page.index, src_page.width, src_page.height) != (
            dst_page.index,
            dst_page.width,
            dst_page.height,
        ):
            raise ValueError("layout jitter mutated page metadata")
        if len(src_page.regions) != len(dst_page.regions):
            raise ValueError("layout jitter changed region count")

        scale_x = float(page_meta["scaleX"])
        scale_y = float(page_meta["scaleY"])
        rad = math.radians(float(page_meta["angleDeg"]))
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        dx = float(page_meta["dx"])
        dy = float(page_meta["dy"])
        # Allow micro-jitter + rounding + up to 1.5px edge clamp slack.
        tol_x = float(page_meta["microJitterFrac"]) * src_page.width + 2.0
        tol_y = float(page_meta["microJitterFrac"]) * src_page.height + 2.0

        for src_reg, dst_reg in zip(src_page.regions, dst_page.regions, strict=True):
            if src_reg.index != dst_reg.index or src_reg.text != dst_reg.text:
                raise ValueError("layout jitter mutated region order or OCR text")
            expected = _affine_box(
                src_reg.box,
                width=src_page.width,
                height=src_page.height,
                scale_x=scale_x,
                scale_y=scale_y,
                cos_a=cos_a,
                sin_a=sin_a,
            )
            exp_cx = (expected[0] + expected[2]) * 0.5 + dx
            exp_cy = (expected[1] + expected[3]) * 0.5 + dy
            got_cx = (dst_reg.box[0] + dst_reg.box[2]) * 0.5
            got_cy = (dst_reg.box[1] + dst_reg.box[3]) * 0.5
            if abs(got_cx - exp_cx) > tol_x + _EPS or abs(got_cy - exp_cy) > tol_y + _EPS:
                raise ValueError(
                    f"incoherent layout jitter on page {src_page.index} region {src_reg.index}: "
                    f"delta=({got_cx - exp_cx:.2f}, {got_cy - exp_cy:.2f})"
                )


def apply_paddle_layout_jitter(
    pages: tuple[PaddlePage, ...],
    *,
    policy: PaddleLayoutJitterPolicy,
    identity: str,
) -> tuple[tuple[PaddlePage, ...], dict[str, Any]]:
    """Apply deterministic, coherent page coordinate & aspect jitter and validate fail-closed."""

    validate(pages)
    if not identity or not isinstance(identity, str):
        raise ValueError("layout jitter requires a nonempty document identity")
    out_pages: list[PaddlePage] = []
    transforms: list[dict[str, Any]] = []
    for page in pages:
        new_page, transform = _jitter_page(page, policy=policy, identity=identity)
        out_pages.append(new_page)
        transforms.append(transform.to_dict())
    result = tuple(out_pages)
    receipt = {
        "method": METHOD,
        "policy": policy.model_dump(mode="json"),
        "identity": identity,
        "pages": transforms,
    }
    validate_paddle_layout_jitter(pages, result, receipt=receipt)
    return result, receipt


def pages_to_dicts(pages: tuple[PaddlePage, ...]) -> list[dict[str, Any]]:
    """Serialize PaddlePage tuples back into the canonical JSONL pages schema."""

    return [
        {
            "index": page.index,
            "width": page.width,
            "height": page.height,
            "regions": [
                {
                    "index": reg.index,
                    "text": reg.text,
                    "box": list(reg.box),
                }
                for reg in page.regions
            ],
        }
        for page in pages
    ]
