"""Unit tests for Pillar 1: 2D full-bbox spatial alignment, config, and collator."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from document_ocr.spatial_inputs.paddle import PaddlePage, PaddleRegion, serialize
from document_ocr.training.config import load_training_config
from document_ocr.training.spatial_alignment import (
    SPATIAL_FEATURE_DIM,
    SpatialTokenRole,
    align_paddle_pages_to_tokens,
    build_paddle_character_layout,
    prompt_document_affixes,
    validate_aligned_spatial_tokens,
)
from document_ocr.training.spatial_config import SpatialEmbeddingConfig


class _OffsetMockTokenizer:
    """Deterministic whitespace+punctuation fast tokenizer mock with exact offset_mapping."""

    _TOKEN_RE = re.compile(r"\n|\S+")

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = True,
        padding: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
        return_attention_mask: bool = True,
        return_offsets_mapping: bool = False,
    ) -> dict[str, Any]:
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        if add_special_tokens:
            ids.append(2)  # BOS
            offsets.append((0, 0))
        for match in self._TOKEN_RE.finditer(text):
            tok = match.group(0)
            ids.append(10 + (abs(hash(tok)) % 1000))
            offsets.append((match.start(), match.end()))
        if truncation and max_length is not None and len(ids) > max_length:
            ids = ids[:max_length]
            offsets = offsets[:max_length]
        out: dict[str, Any] = {"input_ids": ids}
        if return_attention_mask:
            out["attention_mask"] = [1] * len(ids)
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out


def _sample_pages() -> tuple[PaddlePage, ...]:
    page0 = PaddlePage(
        index=0,
        width=1000.0,
        height=1400.0,
        regions=(
            PaddleRegion(0, "ACME EXPORTS LTD", (100.0, 100.0, 420.0, 130.0)),
            PaddleRegion(1, "BL-998877", (650.0, 102.0, 880.0, 128.0)),  # same visual line
            PaddleRegion(2, "12 HARBOR ROAD CAIRO", (100.0, 160.0, 460.0, 178.0)),  # smaller height
        ),
    )
    page1 = PaddlePage(
        index=1,
        width=1000.0,
        height=1400.0,
        regions=(PaddleRegion(0, "MSCU1234567", (80.0, 200.0, 260.0, 220.0)),),
    )
    return (page0, page1)


def test_paddle_character_layout_matches_raw_serialization_and_local_deltas() -> None:
    pages = _sample_pages()
    raw_text, spans = build_paddle_character_layout(pages, max_pages=16)
    assert raw_text == serialize(pages, geometry="none")

    region_spans = [s for s in spans if s.kind == "region"]
    assert len(region_spans) == 4
    # Region 0 on page 0 has zero previous deltas.
    assert region_spans[0].same_line_prev == 0.0
    assert region_spans[0].dx1_prev == 0.0
    # Region 1 on page 0 sits on the exact same horizontal line to the right of region 0.
    assert region_spans[1].same_line_prev == 1.0
    assert region_spans[1].dx1_prev == pytest.approx(0.55, abs=1e-4)
    # Region 2 on page 0 moves down and has smaller font height (18 vs 26 -> negative dh_prev).
    assert region_spans[2].same_line_prev == 0.0
    assert region_spans[2].dy1_prev > 0.0
    assert region_spans[2].dh_prev < 0.0
    # Region 0 on page 1 resets page-local deltas.
    assert region_spans[3].page_id == 2
    assert region_spans[3].dx1_prev == 0.0
    assert region_spans[3].dy1_prev == 0.0


def test_align_paddle_pages_subtoken_x_interpolation_and_roles() -> None:
    pages = _sample_pages()
    tok = _OffsetMockTokenizer()
    cfg = SpatialEmbeddingConfig(subtoken_x_interpolation=True)
    aligned = align_paddle_pages_to_tokens(
        pages,
        tokenizer=tok,
        config=cfg,
        prompt_prefix="EXTRACT:\n",
        prompt_suffix="\nEND",
    )
    validate_aligned_spatial_tokens(aligned)
    assert aligned.spatial_roles[0] == int(SpatialTokenRole.SPECIAL)
    assert aligned.spatial_pages[0] == 0
    assert aligned.spatial_roles[1] == int(SpatialTokenRole.PROMPT_OTHER)
    assert aligned.spatial_roles[-1] == int(SpatialTokenRole.PROMPT_OTHER)

    # Check "ACME EXPORTS LTD" (3 tokens in region 0 on page 1): roles START -> MID -> END
    # and strictly increasing subtoken x1 across [0.10, 0.42].
    p1_region_tokens = [
        i
        for i, (pg, role) in enumerate(
            zip(aligned.spatial_pages, aligned.spatial_roles, strict=True)
        )
        if pg == 1
        and role
        in {
            int(SpatialTokenRole.REGION_START),
            int(SpatialTokenRole.REGION_MID),
            int(SpatialTokenRole.REGION_END),
            int(SpatialTokenRole.REGION_SINGLE),
        }
    ]
    # First 3 region tokens belong to "ACME EXPORTS LTD"
    t0, t1, t2 = p1_region_tokens[:3]
    assert aligned.spatial_roles[t0] == int(SpatialTokenRole.REGION_START)
    assert aligned.spatial_roles[t1] == int(SpatialTokenRole.REGION_MID)
    assert aligned.spatial_roles[t2] == int(SpatialTokenRole.REGION_END)
    x1_0 = aligned.spatial_features[t0][0]
    x1_1 = aligned.spatial_features[t1][0]
    x1_2 = aligned.spatial_features[t2][0]
    assert 0.09 <= x1_0 < x1_1 < x1_2 < 0.42
    # Single-token region "BL-998877" gets REGION_SINGLE.
    assert aligned.spatial_roles[p1_region_tokens[3]] == int(SpatialTokenRole.REGION_SINGLE)
    assert len(aligned.spatial_features[t0]) == SPATIAL_FEATURE_DIM


def test_prompt_document_affixes_and_r34_spatial_config_validation() -> None:
    prefix, suffix = prompt_document_affixes(
        rendered_template="PRE {{document_text}} POST",
        placeholder="{{document_text}}",
    )
    assert prefix == "PRE "
    assert suffix == " POST"

    cfg_path = (
        Path(__file__).resolve().parents[1]
        / "configs/training/deployment"
        / "r34_e12_spatial2d_detached_mar1_smooth001_ipf9500_local_offline.yaml"
    )
    cfg = load_training_config(cfg_path)
    assert cfg.model.spatial_embeddings is not None
    assert cfg.model.spatial_embeddings.projection_type == "fourier_mlp"
    assert cfg.model.spatial_embeddings.activation == "swiglu"
    assert cfg.dataset.fields.input_text == "joinedRawText"

    # Reject accidental double-injection with positionedText6144.
    bad_raw = cfg.model_dump(mode="python")
    bad_raw["dataset"]["fields"]["input_text"] = "positionedText6144"
    with pytest.raises(ValueError, match="joinedRawText"):
        type(cfg).model_validate(bad_raw, strict=True)
