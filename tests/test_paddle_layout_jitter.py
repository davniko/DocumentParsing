"""Tests for configurable offline coherent Paddle coordinate & aspect jitter."""

from __future__ import annotations

import pytest

from document_ocr.spatial_inputs.paddle import PaddlePage, PaddleRegion, serialize
from document_ocr.spatial_inputs.paddle_layout_jitter import (
    METHOD,
    PaddleLayoutJitterPolicy,
    apply_paddle_layout_jitter,
    pages_to_dicts,
    validate_paddle_layout_jitter,
)


def _sample_pages() -> tuple[PaddlePage, ...]:
    return (
        PaddlePage(
            index=0,
            width=1654.0,
            height=2339.0,
            regions=(
                PaddleRegion(0, "Shipper", (100.0, 140.0, 260.0, 175.0)),
                PaddleRegion(1, "Acme Maritime Ltd.", (100.0, 185.0, 480.0, 220.0)),
                PaddleRegion(2, "Port of Loading", (100.0, 620.0, 340.0, 655.0)),
                PaddleRegion(3, "Port of Discharge", (540.0, 620.0, 810.0, 655.0)),
                PaddleRegion(4, "NHAVA SHEVA", (100.0, 665.0, 340.0, 700.0)),
                PaddleRegion(5, "SOKHNA PORT", (540.0, 665.0, 810.0, 700.0)),
                PaddleRegion(6, "Place of Issue", (900.0, 1980.0, 1180.0, 2015.0)),
                PaddleRegion(7, "Mumbai", (900.0, 2025.0, 1080.0, 2060.0)),
            ),
        ),
    )


def test_layout_jitter_is_deterministic_in_bounds_and_varies_across_identities() -> None:
    pages = _sample_pages()
    policy = PaddleLayoutJitterPolicy(seed=3301)

    out_a1, rec_a1 = apply_paddle_layout_jitter(pages, policy=policy, identity="syn_doc_a")
    out_a2, rec_a2 = apply_paddle_layout_jitter(pages, policy=policy, identity="syn_doc_a")
    out_b, rec_b = apply_paddle_layout_jitter(pages, policy=policy, identity="syn_doc_b")

    assert out_a1 == out_a2
    assert rec_a1 == rec_a2
    assert rec_a1["pages"] != rec_b["pages"]
    assert rec_a1["method"] == METHOD
    assert out_a1 != out_b
    assert serialize(out_a1, geometry="none") == serialize(pages, geometry="none")
    assert serialize(out_a1, geometry="centroid") != serialize(pages, geometry="centroid")
    assert serialize(out_a1, geometry="centroid") != serialize(out_b, geometry="centroid")

    # Relative column/row geometry remains strictly preserved: Port of Loading left of Discharge,
    # and each value stays below its caption.
    regs = out_a1[0].regions
    assert regs[2].box[0] < regs[3].box[0]
    assert regs[4].box[1] > regs[2].box[1]
    assert regs[5].box[1] > regs[3].box[1]
    assert len(pages_to_dicts(out_a1)) == 1


def test_layout_jitter_handles_tight_full_bleed_page_without_clipping_errors() -> None:
    tight = (
        PaddlePage(
            index=0,
            width=1000.0,
            height=1000.0,
            regions=(
                PaddleRegion(0, "TOP-LEFT", (0.0, 0.0, 250.0, 30.0)),
                PaddleRegion(1, "BOTTOM-RIGHT", (750.0, 970.0, 1000.0, 1000.0)),
            ),
        ),
    )
    policy = PaddleLayoutJitterPolicy(seed=42)
    jittered, receipt = apply_paddle_layout_jitter(tight, policy=policy, identity="tight_doc")
    validate_paddle_layout_jitter(tight, jittered, receipt=receipt)
    assert receipt["pages"][0]["mode"] in {
        "affine_and_micro_jitter",
        "shrink_scale_and_translation",
        "translation_only_clearance",
    }


def test_layout_jitter_validator_rejects_text_mutation_and_incoherent_shift() -> None:
    pages = _sample_pages()
    policy = PaddleLayoutJitterPolicy(seed=7)
    jittered, receipt = apply_paddle_layout_jitter(pages, policy=policy, identity="doc_check")

    mutated_text = (
        PaddlePage(
            index=0,
            width=jittered[0].width,
            height=jittered[0].height,
            regions=(
                PaddleRegion(0, "MUTATED", jittered[0].regions[0].box),
                *jittered[0].regions[1:],
            ),
        ),
    )
    with pytest.raises(ValueError, match="region order or OCR text"):
        validate_paddle_layout_jitter(pages, mutated_text, receipt=receipt)

    incoherent = (
        PaddlePage(
            index=0,
            width=jittered[0].width,
            height=jittered[0].height,
            regions=(
                PaddleRegion(0, jittered[0].regions[0].text, (1200.0, 1800.0, 1400.0, 1840.0)),
                *jittered[0].regions[1:],
            ),
        ),
    )
    with pytest.raises(ValueError, match="incoherent layout jitter"):
        validate_paddle_layout_jitter(pages, incoherent, receipt=receipt)


def test_layout_jitter_policy_rejects_invalid_bounds() -> None:
    with pytest.raises(ValueError):
        PaddleLayoutJitterPolicy(scale_x_min=0.4)
    with pytest.raises(ValueError):
        PaddleLayoutJitterPolicy(zero_angle_prob=1.5)
    with pytest.raises(ValueError):
        PaddleLayoutJitterPolicy(max_angle_deg=12.0)
    with pytest.raises(ValueError):
        PaddleLayoutJitterPolicy(micro_jitter_frac=0.05)


def test_calibrated_jitter_preserves_horizontal_row_overlap_and_bimodal_skew() -> None:
    """Guard against R33 over-skew/micro-jitter tearing same-line B/L rows apart."""

    # Realistic 2339px-tall page with ~0.9% box height (~21px) and wide 0.65-page column spans.
    width, height, box_h = 1654.0, 2339.0, 21.0
    regions = []
    idx = 0
    for row in range(10):
        y1 = 350.0 + row * 120.0
        regions.append(PaddleRegion(idx, f"CTR{row:02d}", (100.0, y1, 340.0, y1 + box_h)))
        regions.append(PaddleRegion(idx + 1, f"12,{row}00 KGS", (1180.0, y1, 1450.0, y1 + box_h)))
        idx += 2
    page = (PaddlePage(index=0, width=width, height=height, regions=tuple(regions)),)
    policy = PaddleLayoutJitterPolicy()

    zero_angle_docs = 0
    same_line_kept = 0
    total_pairs = 0
    moved_centroids = 0
    total_regions = 0

    for doc_i in range(40):
        jittered, receipt = apply_paddle_layout_jitter(
            page, policy=policy, identity=f"cal_row_doc_{doc_i}"
        )
        page_meta = receipt["pages"][0]
        if page_meta["angleDeg"] == 0.0:
            zero_angle_docs += 1
        assert abs(page_meta["angleDeg"]) <= policy.max_angle_deg + 1e-9
        moved_centroids += page_meta["changedCentroids"]
        total_regions += page_meta["totalRegions"]

        regs = jittered[0].regions
        for pair_i in range(0, len(regs), 2):
            a, b = regs[pair_i].box, regs[pair_i + 1].box
            ov = min(a[3], b[3]) - max(a[1], b[1])
            shorter = min(a[3] - a[1], b[3] - b[1])
            if ov >= 0.5 * shorter:
                same_line_kept += 1
            total_pairs += 1

    # Bimodal digital+scanned skew should produce both zero-angle and tilted pages.
    assert 5 <= zero_angle_docs <= 30
    # Centroids still move cleanly across the corpus.
    assert moved_centroids / total_regions >= 0.95
    # Same-line overlap must remain strongly preserved even across a 0.65-page horizontal span.
    assert same_line_kept / total_pairs >= 0.90
