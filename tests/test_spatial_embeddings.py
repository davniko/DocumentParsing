"""Unit tests for Pillar 1: 2D full-bbox spatial alignment, config, and collator."""

from __future__ import annotations

import re
import types
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn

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
from document_ocr.training.spatial_embeddings import (
    SpatialBBoxEncoder,
    install_spatial_encoder,
)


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


def test_install_spatial_encoder_zero_init_grad_flow_and_decoder_isolation(
    tmp_path: Path,
) -> None:
    class _MockTextEncoder(nn.Module):
        def __init__(self, hidden: int = 32) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(hidden_size=hidden)
            self.embed_tokens = nn.Embedding(64, hidden)
            self.last_inputs_embeds: torch.Tensor | None = None

        def forward(
            self,
            input_ids: torch.LongTensor | None = None,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            inputs_embeds: torch.FloatTensor | None = None,
            token_type_ids: torch.Tensor | None = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            assert "spatial_features" not in kwargs
            if inputs_embeds is None:
                assert input_ids is not None
                inputs_embeds = self.embed_tokens(input_ids)
            self.last_inputs_embeds = inputs_embeds
            return inputs_embeds

    class _MockEncoder(nn.Module):
        def __init__(self, hidden: int = 32) -> None:
            super().__init__()
            self.text_model = _MockTextEncoder(hidden)

        def forward(
            self,
            input_ids: torch.LongTensor | None = None,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            inputs_embeds: torch.FloatTensor | None = None,
            pixel_values: torch.FloatTensor | None = None,
            token_type_ids: torch.Tensor | None = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            if inputs_embeds is None and input_ids is not None:
                inputs_embeds = self.text_model.embed_tokens(input_ids)
            return self.text_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                **kwargs,
            )

    class _MockDecoder(nn.Module):
        def forward(self, encoder_hidden_states: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            # Strict check: spatial kwargs must NEVER leak into decoder layers or SDPA!
            assert "spatial_features" not in kwargs
            assert "spatial_pages" not in kwargs
            assert "spatial_roles" not in kwargs
            return encoder_hidden_states.mean(dim=1)

    class _MockT5Gemma2(nn.Module):
        def __init__(self, hidden: int = 32) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(model_type="t5gemma2")
            self.model = nn.Module()
            self.model.encoder = _MockEncoder(hidden)
            self.model.decoder = _MockDecoder()

        def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            enc_out = self.model.encoder(input_ids=input_ids, **kwargs)
            return self.model.decoder(enc_out, **kwargs)

    torch.manual_seed(7)
    mock = _MockT5Gemma2(hidden=32)
    cfg = SpatialEmbeddingConfig(hidden_dim=64, num_layers=2)
    sp = install_spatial_encoder(mock, cfg)

    input_ids = torch.tensor([[2, 10, 11, 12, 0]], dtype=torch.long)
    sp_feats = torch.rand(1, 5, SPATIAL_FEATURE_DIM, dtype=torch.float32)
    sp_pages = torch.tensor([[0, 1, 1, 1, 0]], dtype=torch.long)
    sp_roles = torch.tensor([[1, 3, 4, 5, 0]], dtype=torch.long)

    # Step 0: zero_linear preserves exact pretrained embeddings while routing gradients!
    base_embeds = mock.model.encoder.text_model.embed_tokens(input_ids).detach().clone()
    out0 = mock(
        input_ids=input_ids,
        spatial_features=sp_feats,
        spatial_pages=sp_pages,
        spatial_roles=sp_roles,
    )
    assert mock.model.encoder.text_model.last_inputs_embeds is not None
    assert torch.allclose(mock.model.encoder.text_model.last_inputs_embeds, base_embeds, atol=1e-6)
    out0.pow(2).mean().backward()
    assert sp.out_proj.weight.grad is not None and sp.out_proj.weight.grad.abs().sum().item() > 0.0

    # After 1 optimizer step, spatial delta is non-zero ONLY on active region tokens (roles > 1),
    # strictly zero on SPECIAL (role=1) and PAD (role=0), and gradients flow into MLP + embeddings!
    with torch.no_grad():
        sp.out_proj.weight -= 0.1 * sp.out_proj.weight.grad
    mock.zero_grad()
    out1 = mock(
        input_ids=input_ids,
        spatial_features=sp_feats,
        spatial_pages=sp_pages,
        spatial_roles=sp_roles,
    )
    delta1 = mock.model.encoder.text_model.last_inputs_embeds - base_embeds
    assert torch.allclose(delta1[:, 0], torch.zeros_like(delta1[:, 0]))  # SPECIAL
    assert torch.allclose(delta1[:, 4], torch.zeros_like(delta1[:, 4]))  # PAD
    assert delta1[:, 1:4].abs().sum().item() > 0.0  # Active region tokens
    out1.pow(2).mean().backward()
    assert sp.page_embed is not None and sp.page_embed.weight.grad is not None
    assert sp.page_embed.weight.grad[1].abs().sum().item() > 0.0

    # Round-trip save_pretrained / from_pretrained bit-exact verification
    sp.save_pretrained(tmp_path / "spatial-encoder")
    reloaded = SpatialBBoxEncoder.from_pretrained(tmp_path / "spatial-encoder")
    assert all(p.dtype == torch.float32 for p in reloaded.parameters())
    sp.eval()
    reloaded.eval()
    with torch.no_grad():
        a = sp(sp_feats, spatial_pages=sp_pages, spatial_roles=sp_roles)
        b = reloaded(sp_feats, spatial_pages=sp_pages, spatial_roles=sp_roles)
    assert torch.equal(a, b)


def test_install_spatial_encoder_bf16_base_keeps_fp32_weights_and_updates_all_params() -> None:
    """Regression guard: bf16 T5Gemma2 must keep spatial_encoder in fp32 so no tensors freeze."""

    class _Bf16TextEncoder(nn.Module):
        def __init__(self, hidden: int = 32) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(hidden_size=hidden)
            self.embed_tokens = nn.Embedding(64, hidden)
            self.last_inputs_embeds: torch.Tensor | None = None

        def forward(
            self,
            input_ids: torch.LongTensor | None = None,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            inputs_embeds: torch.FloatTensor | None = None,
            token_type_ids: torch.Tensor | None = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            if inputs_embeds is None:
                assert input_ids is not None
                inputs_embeds = self.embed_tokens(input_ids)
            self.last_inputs_embeds = inputs_embeds
            return inputs_embeds

    class _Bf16Encoder(nn.Module):
        def __init__(self, hidden: int = 32) -> None:
            super().__init__()
            self.text_model = _Bf16TextEncoder(hidden)

        def forward(
            self,
            input_ids: torch.LongTensor | None = None,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.LongTensor | None = None,
            inputs_embeds: torch.FloatTensor | None = None,
            pixel_values: torch.FloatTensor | None = None,
            token_type_ids: torch.Tensor | None = None,
            **kwargs: Any,
        ) -> torch.Tensor:
            if inputs_embeds is None and input_ids is not None:
                inputs_embeds = self.text_model.embed_tokens(input_ids)
            return self.text_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                position_ids=position_ids,
                **kwargs,
            )

    class _Bf16MockT5Gemma2(nn.Module):
        def __init__(self, hidden: int = 32) -> None:
            super().__init__()
            self.config = types.SimpleNamespace(model_type="t5gemma2")
            self.model = nn.Module()
            self.model.encoder = _Bf16Encoder(hidden)
            self.head = nn.Linear(hidden, 8)

        def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            enc = self.model.encoder(input_ids=input_ids, **kwargs)
            return self.head(enc).mean(dim=1)

    torch.manual_seed(11)
    mock = _Bf16MockT5Gemma2(hidden=32).to(dtype=torch.bfloat16)
    for param in mock.parameters():
        param.requires_grad_(False)

    cfg = SpatialEmbeddingConfig(
        hidden_dim=64,
        num_layers=2,
        norm_type="rmsnorm",
        output_init="zero_linear",
        page_embed_dim=32,
        role_embed_dim=16,
    )
    sp = install_spatial_encoder(mock, cfg)

    # 1. Master weights MUST stay fp32 even though the base model is bfloat16.
    assert all(p.dtype == torch.float32 for p in sp.parameters())
    assert isinstance(sp.out_norm, nn.Identity)
    assert not any("out_norm" in name for name, _ in sp.named_parameters())

    # 2. page_embed and role_embed use small std=0.05 init with exact zero padding_idx=0 row.
    assert sp.page_embed is not None and sp.role_embed is not None
    assert torch.equal(sp.page_embed.weight[0], torch.zeros(32))
    assert torch.equal(sp.role_embed.weight[0], torch.zeros(16))
    assert 0.01 < float(sp.page_embed.weight[1:].std().item()) < 0.15
    assert 0.01 < float(sp.role_embed.weight[1:].std().item()) < 0.15

    # 3. Forward cleanly adds spatial delta onto bfloat16 embeddings without dtype error, and
    #    3 AdamW steps at lr=5e-4 update EVERY spatial parameter (including 1D RMSNorm & embeds).
    input_ids = torch.tensor([[2, 10, 11, 12, 0]], dtype=torch.long)
    sp_feats = torch.rand(1, 5, SPATIAL_FEATURE_DIM, dtype=torch.float32)
    sp_pages = torch.tensor([[0, 1, 1, 2, 0]], dtype=torch.long)
    sp_roles = torch.tensor([[1, 3, 4, 5, 0]], dtype=torch.long)
    target = torch.ones((1, 8), dtype=torch.float32)

    initial_weights = {
        name: param.detach().clone() for name, param in sp.named_parameters()
    }
    decay_params = [p for n, p in sp.named_parameters() if p.ndim >= 2]
    nodecay_params = [p for n, p in sp.named_parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "lr": 5e-4, "weight_decay": 0.01},
            {"params": nodecay_params, "lr": 5e-4, "weight_decay": 0.0},
        ]
    )

    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        out = mock(
            input_ids=input_ids,
            spatial_features=sp_feats,
            spatial_pages=sp_pages,
            spatial_roles=sp_roles,
        )
        assert mock.model.encoder.text_model.last_inputs_embeds is not None
        assert mock.model.encoder.text_model.last_inputs_embeds.dtype == torch.bfloat16
        loss = (out.float() - target).pow(2).mean()
        loss.backward()
        optimizer.step()

    for name, param in sp.named_parameters():
        diff = (param.detach() - initial_weights[name]).abs().max().item()
        assert diff > 0.0, f"spatial parameter {name!r} stayed frozen under bf16 base + AdamW"
    # Padding rows (index 0) must stay strictly zero.
    assert torch.equal(sp.page_embed.weight[0], torch.zeros(32))
    assert torch.equal(sp.role_embed.weight[0], torch.zeros(16))


def test_hybrid_continuous_page_encoder_extrapolates_and_preserves_backward_compat(
    tmp_path: Path,
) -> None:
    import json

    from document_ocr.training.spatial_embeddings import SPATIAL_CONFIG_FILENAME

    # 1. Config validation guards.
    with pytest.raises(ValueError, match="page_embed_dim > 0"):
        SpatialEmbeddingConfig(page_encoder_type="hybrid_continuous", page_embed_dim=0)
    with pytest.raises(ValueError, match="page_anchor_count must not exceed max_pages"):
        SpatialEmbeddingConfig(
            page_encoder_type="hybrid_continuous",
            max_pages=4,
            page_anchor_count=5,
        )

    # 2. Exact parameter delta (+128 params vs learned at 640/64/32, 8 bands).
    learned_sp = SpatialBBoxEncoder(hidden_size=640, config=SpatialEmbeddingConfig())
    hybrid_cfg = SpatialEmbeddingConfig(
        page_encoder_type="hybrid_continuous",
        page_anchor_count=5,
        page_fourier_bands=4,
    )
    hybrid_sp = SpatialBBoxEncoder(hidden_size=640, config=hybrid_cfg)
    learned_params = sum(p.numel() for p in learned_sp.parameters())
    hybrid_params = sum(p.numel() for p in hybrid_sp.parameters())
    assert learned_params == 1_662_176
    assert hybrid_params == 1_662_304
    assert hybrid_params - learned_params == 128

    # 3. Unclamped alignment preserves exact 1..20 page IDs under hybrid_continuous.
    twenty_pages = tuple(
        PaddlePage(
            index=idx,
            width=1000.0,
            height=1400.0,
            regions=(PaddleRegion(0, f"PAGE_{idx + 1}_LINE", (100.0, 100.0, 400.0, 130.0)),),
        )
        for idx in range(20)
    )
    tok = _OffsetMockTokenizer()
    aligned_hybrid = align_paddle_pages_to_tokens(twenty_pages, tokenizer=tok, config=hybrid_cfg)
    validate_aligned_spatial_tokens(aligned_hybrid)
    assert max(aligned_hybrid.spatial_pages) == 20
    assert sorted({p for p in aligned_hybrid.spatial_pages if p > 0}) == list(range(1, 21))

    aligned_learned = align_paddle_pages_to_tokens(
        twenty_pages, tokenizer=tok, config=SpatialEmbeddingConfig()
    )
    assert max(aligned_learned.spatial_pages) == 16

    # 4. Page encoder behavior: zero on page=0 & all-pad rows, distinct across unseen pages 5..20,
    #    and distinct is_last / rel_page for page 2 of a 2p doc vs page 2 of a 10p doc.
    assert hybrid_sp.page_embed is None and hybrid_sp.page_encoder is not None
    pe = hybrid_sp.page_encoder
    with torch.no_grad():
        seq_20 = torch.tensor([[0, *range(1, 21), 0]], dtype=torch.long)
        emb_20 = pe(seq_20)
        assert emb_20.shape == (1, 22, 64)
        assert torch.isfinite(emb_20).all()
        assert torch.equal(emb_20[0, 0], torch.zeros(64))
        assert torch.equal(emb_20[0, -1], torch.zeros(64))
        # Pages 5..20 share anchor row 5, yet continuous branch separates every single page!
        for page_a in range(5, 20):
            diff = (emb_20[0, page_a] - emb_20[0, page_a + 1]).abs().max().item()
            assert diff > 1e-4, f"pages {page_a} and {page_a + 1} collapsed"

        # Mixed batch: 1p doc, 2p doc, 10p doc, and all-pad edge case.
        mixed = torch.tensor(
            [
                [0, 1, 0, 0],
                [0, 1, 2, 0],
                [0, 1, 2, 10],
                [0, 0, 0, 0],
            ],
            dtype=torch.long,
        )
        emb_mixed = pe(mixed)
        assert torch.equal(emb_mixed[3], torch.zeros(4, 64))
        # Page 2 in 2p doc (is_last=1, rel=1.0) differs from page 2 in 10p doc (is_last=0, rel=1/9).
        assert (emb_mixed[1, 2] - emb_mixed[2, 2]).abs().max().item() > 1e-4
        # Page 1 in 1p doc (is_last=1) differs from page 1 in 2p doc (is_last=0).
        assert (emb_mixed[0, 1] - emb_mixed[1, 1]).abs().max().item() > 1e-4

    # 5. Gradient flow updates anchor rows AND continuous_proj while keeping row 0 exact zero.
    torch.manual_seed(19)
    small_cfg = SpatialEmbeddingConfig(
        hidden_dim=64,
        num_layers=2,
        page_embed_dim=32,
        page_encoder_type="hybrid_continuous",
        page_anchor_count=5,
        page_fourier_bands=4,
        role_embed_dim=16,
    )
    sp = SpatialBBoxEncoder(hidden_size=32, config=small_cfg)
    assert sp.page_encoder is not None
    assert torch.equal(sp.page_encoder.anchor_embed.weight[0], torch.zeros(32))
    feats = torch.rand(1, 7, SPATIAL_FEATURE_DIM, dtype=torch.float32)
    pages = torch.tensor([[0, 1, 2, 3, 4, 6, 0]], dtype=torch.long)
    roles = torch.tensor([[1, 3, 4, 4, 4, 5, 0]], dtype=torch.long)
    init_weights = {name: p.detach().clone() for name, p in sp.named_parameters()}
    opt = torch.optim.AdamW(sp.parameters(), lr=5e-4)
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        out = sp(feats, spatial_pages=pages, spatial_roles=roles)
        loss = (out - 1.0).pow(2).mean()
        loss.backward()
        opt.step()
    for name, p in sp.named_parameters():
        assert (p.detach() - init_weights[name]).abs().max().item() > 0.0, f"{name} did not update"
    assert torch.equal(sp.page_encoder.anchor_embed.weight[0], torch.zeros(32))

    # 6. save_pretrained / from_pretrained bit-exact round-trip.
    sp_dir = tmp_path / "hybrid-spatial"
    sp.save_pretrained(sp_dir)
    reloaded = SpatialBBoxEncoder.from_pretrained(sp_dir)
    sp.eval()
    reloaded.eval()
    with torch.no_grad():
        assert torch.equal(
            sp(feats, spatial_pages=pages, spatial_roles=roles),
            reloaded(feats, spatial_pages=pages, spatial_roles=roles),
        )

    # 7. Backward compatibility: legacy R34 spatial_encoder_config.json lacking page_encoder_type
    #    still loads cleanly as page_encoder_type="learned".
    legacy_dir = tmp_path / "legacy-learned"
    legacy_sp = SpatialBBoxEncoder(
        hidden_size=32,
        config=SpatialEmbeddingConfig(hidden_dim=64, page_embed_dim=16, role_embed_dim=8),
    )
    legacy_sp.save_pretrained(legacy_dir)
    cfg_path = legacy_dir / SPATIAL_CONFIG_FILENAME
    meta = json.loads(cfg_path.read_text(encoding="utf-8"))
    for key in ("page_encoder_type", "page_anchor_count", "page_fourier_bands"):
        meta["config"].pop(key, None)
    cfg_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    reloaded_legacy = SpatialBBoxEncoder.from_pretrained(legacy_dir)
    assert reloaded_legacy.config.page_encoder_type == "learned"
    assert reloaded_legacy.page_embed is not None and reloaded_legacy.page_encoder is None
