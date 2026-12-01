"""Empirically calibrated PaddleOCRv6 box-space noise operator.

Simulates the four structural OCR phenomena absent from clean geometric box placement:
  1. Stochastic horizontal merges of adjacent same-line cells (producing authentic
     combined boxes such as container+seal or package-count+description).
  2. Stochastic mid-line splits of wide multi-part regions.
  3. Subtle baseline wobble prior to exact PaddleX SortQuadBoxes ordering.
  4. Rare stray border-punctuation detections (`|`, `_`, `.`) at table edges.
"""

from __future__ import annotations

import math
import random
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from document_ocr.spatial_inputs.paddle import PaddlePage, PaddleRegion, validate
from document_ocr.synthesis.paddle_reflow import rectangle_order

_SPLIT_DELIM_RE = re.compile(r"\s{2,}|\s+[-/|:]\s+")
_STRAY_TOKENS = ("|", "_", ".", "-", ":")


class PaddleOcrBoxNoisePolicy(BaseModel):
    """Calibrated box-space OCR perturbation parameters (normalized page ratios)."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    seed: int = 3407
    # Horizontal merge of adjacent same-line boxes separated by <= max_merge_gap_frac.
    horiz_merge_prob: float = Field(default=0.14, ge=0.0, le=1.0)
    max_merge_gap_frac: float = Field(default=0.055, ge=0.0, le=0.25)
    max_merged_width_frac: float = Field(default=0.58, gt=0.05, le=1.0)
    # Mid-line split of wide single-line boxes with internal delimiter/whitespace.
    midline_split_prob: float = Field(default=0.06, ge=0.0, le=1.0)
    min_split_width_frac: float = Field(default=0.22, gt=0.05, le=1.0)
    # Subtle per-box vertical micro-wobble (fraction of page height) before SortQuadBoxes.
    baseline_wobble_frac: float = Field(default=0.0006, ge=0.0, le=0.005)
    # Realistic PaddleOCR detector crop-height jitter (multiplicative log-normal sigma).
    # Real B/Ls exhibit dh_prev_abs_mean ~ 0.0027 and box_h_iqr ~ 0.0049 across lines.
    height_jitter_sigma: float = Field(default=0.16, ge=0.0, le=0.5)
    # Mild tilt (degrees) before SortQuadBoxes to induce authentic near-row order flips.
    sort_tilt_max_deg: float = Field(default=0.25, ge=0.0, le=2.0)
    # Stray border-line punctuation injection rate per region (~0.19% on real B/Ls).
    stray_punct_rate: float = Field(default=0.0019, ge=0.0, le=0.05)


def _same_visual_line(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> bool:
    ov = min(a[3], b[3]) - max(a[1], b[1])
    shorter = min(max(a[3] - a[1], 1e-4), max(b[3] - b[1], 1e-4))
    return ov >= 0.55 * shorter


def apply_paddle_ocr_box_noise(
    pages: tuple[PaddlePage, ...],
    *,
    policy: PaddleOcrBoxNoisePolicy,
    identity: str,
) -> tuple[tuple[PaddlePage, ...], dict[str, Any]]:
    """Apply calibrated OCR box-space noise while preserving all text tokens and bounds."""

    validate(pages)
    if not identity:
        raise ValueError("OCR box noise requires a nonempty document identity")

    out_pages: list[PaddlePage] = []
    total_merges = 0
    total_splits = 0
    total_strays = 0

    for page in pages:
        if not page.regions:
            out_pages.append(page)
            continue

        rng = random.Random(f"paddle_ocr_box_noise_v1:{policy.seed}:{identity}:{page.index}")
        pw, ph = float(page.width), float(page.height)
        working = list(page.regions)

        # 1. Stochastic horizontal merges on adjacent same-line boxes.
        merged_list: list[PaddleRegion] = []
        idx = 0
        while idx < len(working):
            cur = working[idx]
            if idx + 1 < len(working) and policy.horiz_merge_prob > 0.0:
                nxt = working[idx + 1]
                gap_frac = (nxt.box[0] - cur.box[2]) / pw
                union_w_frac = (max(cur.box[2], nxt.box[2]) - min(cur.box[0], nxt.box[0])) / pw
                if (
                    0.0 <= gap_frac <= policy.max_merge_gap_frac
                    and union_w_frac <= policy.max_merged_width_frac
                    and _same_visual_line(cur.box, nxt.box)
                    and rng.random() < policy.horiz_merge_prob
                ):
                    union_box = (
                        min(cur.box[0], nxt.box[0]),
                        min(cur.box[1], nxt.box[1]),
                        max(cur.box[2], nxt.box[2]),
                        max(cur.box[3], nxt.box[3]),
                    )
                    merged_list.append(PaddleRegion(0, f"{cur.text} {nxt.text}", union_box))
                    total_merges += 1
                    idx += 2
                    continue
            merged_list.append(cur)
            idx += 1

        # 2. Stochastic mid-line splits on wide boxes with natural internal gaps/delimiters.
        split_list: list[PaddleRegion] = []
        for reg in merged_list:
            w_frac = (reg.box[2] - reg.box[0]) / pw
            if (
                policy.midline_split_prob > 0.0
                and w_frac >= policy.min_split_width_frac
                and len(reg.text) >= 16
                and rng.random() < policy.midline_split_prob
            ):
                match = _SPLIT_DELIM_RE.search(reg.text, 4, len(reg.text) - 4)
                if match is not None:
                    left_txt = reg.text[: match.start()].strip()
                    right_txt = reg.text[match.end() :].strip()
                else:
                    spaces = [
                        m.start()
                        for m in re.finditer(r" ", reg.text)
                        if 5 <= m.start() <= len(reg.text) - 5
                    ]
                    if spaces:
                        mid = spaces[len(spaces) // 2]
                        left_txt = reg.text[:mid].strip()
                        right_txt = reg.text[mid + 1 :].strip()
                    else:
                        left_txt, right_txt = "", ""
                if left_txt and right_txt:
                    ratio = len(left_txt) / max(len(left_txt) + len(right_txt), 1)
                    ratio = max(0.2, min(0.8, ratio))
                    gap_px = min(6.0, (reg.box[2] - reg.box[0]) * 0.04)
                    split_x = reg.box[0] + (reg.box[2] - reg.box[0]) * ratio
                    left_x2 = max(reg.box[0] + 2.0, split_x - gap_px * 0.5)
                    right_x1 = min(reg.box[2] - 2.0, split_x + gap_px * 0.5)
                    if left_x2 > reg.box[0] + 1.0 and reg.box[2] > right_x1 + 1.0:
                        split_list.append(
                            PaddleRegion(0, left_txt, (reg.box[0], reg.box[1], left_x2, reg.box[3]))
                        )
                        split_list.append(
                            PaddleRegion(
                                0, right_txt, (right_x1, reg.box[1], reg.box[2], reg.box[3])
                            )
                        )
                        total_splits += 1
                        continue
            split_list.append(reg)

        # 3. Rare stray border-punctuation regions (~0.19% matching real PaddleOCRv6).
        if policy.stray_punct_rate > 0.0:
            n_strays = sum(1 for _ in split_list if rng.random() < policy.stray_punct_rate)
            for _ in range(n_strays):
                sx = rng.uniform(0.03 * pw, 0.94 * pw)
                sy = rng.uniform(0.08 * ph, 0.90 * ph)
                sw = rng.uniform(0.004 * pw, 0.012 * pw)
                sh = rng.uniform(0.006 * ph, 0.011 * ph)
                tok = rng.choice(_STRAY_TOKENS)
                split_list.append(
                    PaddleRegion(0, tok, (sx, sy, min(pw, sx + sw), min(ph, sy + sh)))
                )
                total_strays += 1

        # 4. Subtle baseline wobble + optional micro-tilt before PaddleX SortQuadBoxes ordering.
        wobble_px = policy.baseline_wobble_frac * ph
        tilt_rad = (
            math.radians(rng.uniform(-policy.sort_tilt_max_deg, policy.sort_tilt_max_deg))
            if policy.sort_tilt_max_deg > 0.0
            else 0.0
        )
        sin_t = math.sin(tilt_rad)
        wobbled: list[PaddleRegion] = []
        for reg in split_list:
            x1, y1, x2, y2 = reg.box
            cx_norm = ((x1 + x2) * 0.5 / pw) - 0.5
            dy = (
                rng.uniform(-wobble_px, wobble_px) if wobble_px > 0 else 0.0
            ) + cx_norm * sin_t * pw * 0.35
            box_h = max(y2 - y1, 1.0)
            if policy.height_jitter_sigma > 0.0:
                h_mult = max(0.65, min(1.55, math.exp(rng.gauss(0.0, policy.height_jitter_sigma))))
                new_h = box_h * h_mult
            else:
                new_h = box_h
            cy = 0.5 * (y1 + y2) + dy
            ny1 = max(0.0, min(ph - 2.0, cy - 0.5 * new_h))
            ny2 = max(ny1 + 1.0, min(ph, cy + 0.5 * new_h))
            wobbled.append(
                PaddleRegion(
                    0,
                    reg.text,
                    (round(x1, 3), round(ny1, 3), round(x2, 3), round(ny2, 3)),
                )
            )

        ordered = rectangle_order(wobbled)
        out_pages.append(PaddlePage(page.index, pw, ph, tuple(ordered)))

    result = tuple(out_pages)
    validate(result)
    receipt = {
        "merges": total_merges,
        "splits": total_splits,
        "stray_punct": total_strays,
    }
    return result, receipt
