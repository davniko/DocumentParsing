"""Learned 2D full-bbox spatial encoder and T5Gemma2 / vLLM-shared attachment hooks.

Designed as a standalone PyTorch module with zero HuggingFace Trainer coupling so a
custom vLLM T5Gemma2 serving plugin can load the exact exported `spatial-encoder/`
artifact (`spatial_encoder_config.json` + `spatial_encoder.safetensors`) and run the
exact same forward pass:

    inputs_embeds = text_encoder.embed_tokens(input_ids) + spatial_encoder(
        spatial_features, spatial_pages=spatial_pages, spatial_roles=spatial_roles
    )
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import MethodType
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from document_ocr.training.spatial_alignment import (
    NUM_SPATIAL_ROLES,
    SPATIAL_FEATURE_DIM,
    SpatialTokenRole,
)
from document_ocr.training.spatial_config import (
    SpatialActivation,
    SpatialEmbeddingConfig,
    SpatialNormType,
)

SPATIAL_ENCODER_MODULE_NAME = "spatial_encoder"
SPATIAL_CONFIG_FILENAME = "spatial_encoder_config.json"
SPATIAL_WEIGHTS_FILENAME = "spatial_encoder.safetensors"


class _RMSNorm(nn.Module):
    """Lightweight RMSNorm matching Gemma / T5Gemma2 scaling."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        normed = hidden * torch.rsqrt(hidden.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed * self.weight


def _make_norm(norm_type: SpatialNormType, dim: int) -> nn.Module:
    if norm_type == "rmsnorm":
        return _RMSNorm(dim)
    if norm_type == "layernorm":
        return nn.LayerNorm(dim)
    return nn.Identity()


class _SwiGLUBlock(nn.Module):
    """Gated MLP block matching Gemma's SwiGLU feedforward nonlinearity."""

    def __init__(self, in_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(in_dim, hidden_dim)
        self.up_proj = nn.Linear(in_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(F.silu(self.gate_proj(x)) * self.up_proj(x))


def _make_activation(activation: SpatialActivation) -> nn.Module:
    if activation == "gelu":
        return nn.GELU(approximate="tanh")
    if activation == "silu":
        return nn.SiLU()
    if activation == "relu":
        return nn.ReLU()
    if activation == "tanh":
        return nn.Tanh()
    raise ValueError(f"unsupported standard activation: {activation!r}")


class _FourierFeatureEncoder(nn.Module):
    """Multi-scale sinusoidal Fourier encoding for shift-invariant 2D coordinates."""

    def __init__(
        self,
        *,
        num_features: int,
        num_bands: int,
        spacing: str,
        max_freq: float,
    ) -> None:
        super().__init__()
        if spacing == "log":
            freqs = torch.logspace(0.0, math.log2(max_freq), steps=num_bands, base=2.0) * math.pi
        else:
            freqs = torch.linspace(1.0, max_freq, steps=num_bands) * math.pi
        self.register_buffer("freqs", freqs, persistent=False)
        self.out_dim = num_features * (1 + 2 * num_bands)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # Compute trig in fp32 for full precision across high-frequency bands.
        x = features.float()
        angles = x.unsqueeze(-1) * self.freqs.to(device=x.device, dtype=torch.float32)
        encoded = torch.cat((x.unsqueeze(-1), torch.sin(angles), torch.cos(angles)), dim=-1)
        return encoded.reshape(*features.shape[:-1], self.out_dim)


class _DiscreteBBoxLookup(nn.Module):
    """LayoutLMv3-style discretized [0..bins-1] lookup embeddings over (x1, y1, x2, y2, w, h)."""

    def __init__(self, *, bins: int, dim_per_coord: int) -> None:
        super().__init__()
        self.bins = bins
        self.x1_emb = nn.Embedding(bins, dim_per_coord)
        self.y1_emb = nn.Embedding(bins, dim_per_coord)
        self.x2_emb = nn.Embedding(bins, dim_per_coord)
        self.y2_emb = nn.Embedding(bins, dim_per_coord)
        self.w_emb = nn.Embedding(bins, dim_per_coord)
        self.h_emb = nn.Embedding(bins, dim_per_coord)
        self.out_dim = 6 * dim_per_coord

    def _quantize(self, values: torch.Tensor) -> torch.Tensor:
        return values.clamp(0.0, 1.0).mul(self.bins - 1).round().long()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # Indices in SPATIAL_FEATURE_NAMES: 0=x1, 1=y1, 2=x2, 3=y2, 6=w, 7=h.
        return torch.cat(
            (
                self.x1_emb(self._quantize(features[..., 0])),
                self.y1_emb(self._quantize(features[..., 1])),
                self.x2_emb(self._quantize(features[..., 2])),
                self.y2_emb(self._quantize(features[..., 3])),
                self.w_emb(self._quantize(features[..., 6])),
                self.h_emb(self._quantize(features[..., 7])),
            ),
            dim=-1,
        )


class _HybridContinuousPageEncoder(nn.Module):
    """Hybrid discrete-anchor + smooth continuous page encoder for arbitrary page depths.

    Combines:
      1. Discrete semantic anchors for ``pad=0``, ``p1..p(K-1)``, and ``pK+`` (default ``K=5``,
         giving a shared deep-continuation rider bucket trained directly on 5+ page docs).
      2. Continuous extrapolation projection over
         ``[rel_page, log_page, is_first, is_last, sin/cos(log_page * pi * 2^k)]``
         derived directly from ``spatial_pages`` (preserving the exact 3-tensor contract).
    """

    def __init__(
        self,
        *,
        embed_dim: int,
        anchor_count: int,
        fourier_bands: int,
        max_pages: int,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.anchor_count = anchor_count
        self.fourier_bands = fourier_bands
        self.log_norm_denom = math.log1p(float(max_pages))
        self.anchor_embed = nn.Embedding(anchor_count + 1, embed_dim, padding_idx=0)
        nn.init.normal_(self.anchor_embed.weight, mean=0.0, std=0.05)
        with torch.no_grad():
            self.anchor_embed.weight[0].zero_()

        cont_in_dim = 4 + 2 * fourier_bands
        self.continuous_proj = nn.Linear(cont_in_dim, embed_dim, bias=True)
        nn.init.normal_(self.continuous_proj.weight, mean=0.0, std=0.05 / math.sqrt(cont_in_dim))
        nn.init.zeros_(self.continuous_proj.bias)

        freqs = (
            torch.logspace(0.0, float(fourier_bands - 1), steps=fourier_bands, base=2.0) * math.pi
        )
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, spatial_pages: torch.Tensor) -> torch.Tensor:
        pages = spatial_pages.clamp(min=0).long()
        valid = pages > 0
        total_pages = pages.max(dim=-1, keepdim=True).values.clamp(min=1)

        p_f = pages.clamp(min=1).float()
        n_f = total_pages.float()
        rel_page = torch.where(
            n_f > 1.0,
            (p_f - 1.0) / (n_f - 1.0).clamp(min=1.0),
            torch.zeros_like(p_f),
        )
        log_page = torch.log1p(p_f - 1.0) / self.log_norm_denom
        is_first = (pages == 1).float()
        is_last = (pages == total_pages).float()

        angles = log_page.unsqueeze(-1) * self.freqs.to(device=pages.device, dtype=torch.float32)
        cont_features = torch.cat(
            (
                rel_page.unsqueeze(-1),
                log_page.unsqueeze(-1),
                is_first.unsqueeze(-1),
                is_last.unsqueeze(-1),
                torch.sin(angles),
                torch.cos(angles),
            ),
            dim=-1,
        )

        anchor = self.anchor_embed(pages.clamp(max=self.anchor_count))
        cont = self.continuous_proj(cont_features.to(dtype=self.continuous_proj.weight.dtype))
        out = anchor + cont
        return out.masked_fill(~valid.unsqueeze(-1), 0.0)


class SpatialBBoxEncoder(nn.Module):
    """Configurable 2D bbox + local-gap + page + token-role spatial residual encoder."""

    def __init__(
        self,
        *,
        hidden_size: int,
        config: SpatialEmbeddingConfig,
    ) -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError("hidden_size must be a positive integer")
        self.hidden_size = hidden_size
        self.config = config
        self.output_scale = (
            math.sqrt(hidden_size) if config.output_scale_mode == "embed_scale" else 1.0
        )

        # 1. Configurable geometric front-end projection
        self.fourier: _FourierFeatureEncoder | None = None
        self.discrete: _DiscreteBBoxLookup | None = None
        in_dim = 0
        if config.projection_type in ("fourier_mlp", "fourier_plus_discrete"):
            self.fourier = _FourierFeatureEncoder(
                num_features=SPATIAL_FEATURE_DIM,
                num_bands=config.num_fourier_bands,
                spacing=config.fourier_spacing,
                max_freq=config.fourier_max_freq,
            )
            in_dim += self.fourier.out_dim
        if config.projection_type == "linear_mlp":
            in_dim += SPATIAL_FEATURE_DIM
        if config.projection_type in ("discrete_lookup", "fourier_plus_discrete"):
            self.discrete = _DiscreteBBoxLookup(
                bins=config.discrete_bins,
                dim_per_coord=config.discrete_dim_per_coord,
            )
            in_dim += self.discrete.out_dim

        # 2. Optional page & token-role embeddings (small std=0.05 init avoids drowning Fourier
        # coordinates at step 0 and stays well-conditioned alongside fp32 master weights).
        self.page_embed: nn.Embedding | None = None
        self.page_encoder: _HybridContinuousPageEncoder | None = None
        if config.page_embed_dim > 0:
            if config.page_encoder_type == "learned":
                self.page_embed = nn.Embedding(
                    config.max_pages + 1, config.page_embed_dim, padding_idx=0
                )
                nn.init.normal_(self.page_embed.weight, mean=0.0, std=0.05)
                with torch.no_grad():
                    self.page_embed.weight[0].zero_()
            elif config.page_encoder_type == "hybrid_continuous":
                self.page_encoder = _HybridContinuousPageEncoder(
                    embed_dim=config.page_embed_dim,
                    anchor_count=config.page_anchor_count,
                    fourier_bands=config.page_fourier_bands,
                    max_pages=config.max_pages,
                )
            else:
                raise ValueError(f"unsupported page_encoder_type: {config.page_encoder_type!r}")
            in_dim += config.page_embed_dim

        self.role_embed: nn.Embedding | None = (
            nn.Embedding(NUM_SPATIAL_ROLES, config.role_embed_dim, padding_idx=0)
            if config.role_embed_dim > 0
            else None
        )
        if self.role_embed is not None:
            nn.init.normal_(self.role_embed.weight, mean=0.0, std=0.05)
            with torch.no_grad():
                self.role_embed.weight[0].zero_()
            in_dim += config.role_embed_dim

        # 3. Configurable MLP body (depth, width, activation, norm, dropout)
        layers: list[nn.Module] = []
        current_dim = in_dim
        for _ in range(config.num_layers):
            if config.activation == "swiglu":
                layers.append(_SwiGLUBlock(current_dim, config.hidden_dim, config.dropout))
            else:
                layers.append(nn.Linear(current_dim, config.hidden_dim))
                layers.append(_make_activation(config.activation))
                layers.append(nn.Dropout(config.dropout))
            layers.append(_make_norm(config.norm_type, config.hidden_dim))
            current_dim = config.hidden_dim
        self.mlp = nn.Sequential(*layers)

        # 4. Output projection + configurable zero/gated initialization
        self.out_proj = nn.Linear(current_dim, hidden_size, bias=True)
        self.out_norm: nn.Module = (
            _make_norm(config.norm_type, hidden_size)
            if config.output_init != "zero_linear"
            else nn.Identity()
        )
        self.gate: nn.Parameter | None = None

        if config.output_init == "zero_linear":
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
        elif config.output_init == "zero_gated_channel":
            self.gate = nn.Parameter(torch.zeros(hidden_size))
        elif config.output_init == "zero_gated_scalar":
            self.gate = nn.Parameter(torch.zeros(1))
        elif config.output_init == "small_normal":
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.out_proj.bias)
        else:
            raise ValueError(f"unsupported output_init: {config.output_init!r}")

    def forward(
        self,
        spatial_features: torch.Tensor,
        *,
        spatial_pages: torch.Tensor | None = None,
        spatial_roles: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if spatial_features.ndim != 3 or spatial_features.shape[-1] != SPATIAL_FEATURE_DIM:
            raise ValueError(
                f"spatial_features must have shape [B, L, {SPATIAL_FEATURE_DIM}], "
                f"got {tuple(spatial_features.shape)}"
            )
        target_dtype = self.out_proj.weight.dtype
        parts: list[torch.Tensor] = []

        if self.fourier is not None:
            parts.append(self.fourier(spatial_features).to(dtype=target_dtype))
        if self.config.projection_type == "linear_mlp":
            parts.append(spatial_features.to(dtype=target_dtype))
        if self.discrete is not None:
            parts.append(self.discrete(spatial_features).to(dtype=target_dtype))
        if self.page_embed is not None:
            if spatial_pages is None:
                raise ValueError("spatial_pages is required when page_embed_dim > 0")
            clamped_pages = spatial_pages.clamp(0, self.config.max_pages).long()
            parts.append(self.page_embed(clamped_pages).to(dtype=target_dtype))
        elif self.page_encoder is not None:
            if spatial_pages is None:
                raise ValueError("spatial_pages is required when page_embed_dim > 0")
            parts.append(self.page_encoder(spatial_pages).to(dtype=target_dtype))
        if self.role_embed is not None:
            if spatial_roles is None:
                raise ValueError("spatial_roles is required when role_embed_dim > 0")
            clamped_roles = spatial_roles.clamp(0, NUM_SPATIAL_ROLES - 1).long()
            parts.append(self.role_embed(clamped_roles).to(dtype=target_dtype))

        hidden = self.mlp(torch.cat(parts, dim=-1))
        projected = self.out_proj(hidden)
        if self.gate is not None:
            projected = self.out_norm(projected) * self.gate.to(dtype=projected.dtype)
        elif self.config.output_init != "zero_linear":
            projected = self.out_norm(projected)

        out = projected * self.output_scale
        if spatial_roles is not None:
            # PAD (0) and SPECIAL (1, e.g. <bos>/<eos>) never receive spatial offsets.
            active_mask = (spatial_roles > int(SpatialTokenRole.SPECIAL)).unsqueeze(-1)
            out = out.masked_fill(~active_mask, 0.0)
        return out

    def save_pretrained(self, directory: Path | str) -> None:
        """Save standalone vLLM-compatible config + safetensors artifact."""

        from safetensors.torch import save_file

        target_dir = Path(directory)
        target_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "schema_version": 1,
            "hidden_size": self.hidden_size,
            "feature_dim": SPATIAL_FEATURE_DIM,
            "num_roles": NUM_SPATIAL_ROLES,
            "config": self.config.model_dump(mode="json"),
        }
        (target_dir / SPATIAL_CONFIG_FILENAME).write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        state = {
            name: tensor.detach().cpu().contiguous()
            for name, tensor in self.state_dict().items()
        }
        save_file(state, str(target_dir / SPATIAL_WEIGHTS_FILENAME))

    @classmethod
    def from_pretrained(
        cls,
        directory: Path | str,
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = torch.float32,
    ) -> SpatialBBoxEncoder:
        """Load standalone exported spatial encoder (used by both RLVR & custom vLLM plugin)."""

        from safetensors.torch import load_file

        source_dir = Path(directory)
        meta = json.loads((source_dir / SPATIAL_CONFIG_FILENAME).read_text(encoding="utf-8"))
        config = SpatialEmbeddingConfig.model_validate(meta["config"], strict=True)
        module = cls(hidden_size=int(meta["hidden_size"]), config=config)
        state = load_file(str(source_dir / SPATIAL_WEIGHTS_FILENAME), device="cpu")
        incompatible = module.load_state_dict(state, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                f"spatial encoder load mismatch from {source_dir}: "
                f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
            )
        module = module.to(device=device, dtype=dtype)
        return module


def unwrap_spatial_encoder(model: Any) -> SpatialBBoxEncoder | None:
    """Resolve the active SpatialBBoxEncoder through optional PEFT / ModulesToSave wrappers."""

    base = model
    if hasattr(base, "base_model") and hasattr(base.base_model, "model"):
        base = base.base_model.model
    inner = getattr(base, "model", base)
    encoder = getattr(inner, "encoder", None)
    text_model = getattr(encoder, "text_model", encoder)
    candidate = getattr(text_model, SPATIAL_ENCODER_MODULE_NAME, None)
    if candidate is None:
        return None
    if isinstance(candidate, SpatialBBoxEncoder):
        return candidate
    # PEFT ModulesToSaveWrapper holds active copies in `.modules_to_save[active_adapter]`.
    modules_to_save = getattr(candidate, "modules_to_save", None)
    active = getattr(candidate, "active_adapter", None)
    if isinstance(active, list) and active:
        active = active[0]
    if (
        isinstance(modules_to_save, nn.ModuleDict)
        and isinstance(active, str)
        and active in modules_to_save
    ):
        resolved = modules_to_save[active]
        if isinstance(resolved, SpatialBBoxEncoder):
            return resolved
    original = getattr(candidate, "original_module", None)
    if isinstance(original, SpatialBBoxEncoder):
        return original
    return None


def install_spatial_encoder(
    model: Any,
    config: SpatialEmbeddingConfig,
    *,
    pretrained: SpatialBBoxEncoder | None = None,
) -> SpatialBBoxEncoder:
    """Attach SpatialBBoxEncoder onto T5Gemma2 text encoder before PEFT wrapping.

    Exposes explicit ``spatial_features``, ``spatial_pages``, and ``spatial_roles``
    arguments on both ``encoder.forward`` and ``encoder.text_model.forward`` so
    HuggingFace ``forward()``, ``generate()``, ``Seq2SeqTrainer``, and PEFT
    ``modules_to_save=["spatial_encoder"]`` all work natively without model forks.
    """

    if getattr(model.config, "model_type", None) != "t5gemma2":
        raise ValueError("install_spatial_encoder currently supports T5Gemma2 checkpoints only")
    encoder = model.model.encoder
    text_encoder = encoder.text_model
    hidden_size = int(text_encoder.config.hidden_size)
    target_device = text_encoder.embed_tokens.weight.device

    spatial_module = (
        pretrained
        if pretrained is not None
        else SpatialBBoxEncoder(hidden_size=hidden_size, config=config)
    )
    if spatial_module.hidden_size != hidden_size:
        raise ValueError(
            f"spatial_encoder hidden_size ({spatial_module.hidden_size}) disagrees with "
            f"encoder hidden_size ({hidden_size})"
        )
    # Keep trainable spatial_encoder master weights strictly in float32 (matching PEFT's fp32
    # LoRA adapters). Casting to bfloat16 freezes RMSNorm & Embedding weights (bf16 ULP at 1.0
    # is 0.0078 >> lr=5e-4) and quantizes AdamWScheduleFree z / exp_avg_sq states. Forward casts
    # `delta.to(dtype=inputs_embeds.dtype)` cleanly when adding onto token embeddings.
    spatial_module = spatial_module.to(device=target_device, dtype=torch.float32)
    setattr(text_encoder, SPATIAL_ENCODER_MODULE_NAME, spatial_module)

    orig_text_forward = text_encoder.forward

    def _text_forward_with_spatial(
        self: Any,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        spatial_features: torch.Tensor | None = None,
        spatial_pages: torch.Tensor | None = None,
        spatial_roles: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        if spatial_features is not None:
            if inputs_embeds is None:
                if input_ids is None:
                    raise ValueError("spatial_features requires input_ids or inputs_embeds")
                inputs_embeds = self.embed_tokens(input_ids)
                input_ids = None
            sp_module = getattr(self, SPATIAL_ENCODER_MODULE_NAME)
            # First arg passed positionally for PEFT ModulesToSaveWrapper compatibility.
            delta = sp_module(
                spatial_features,
                spatial_pages=spatial_pages,
                spatial_roles=spatial_roles,
            )
            inputs_embeds = inputs_embeds + delta.to(dtype=inputs_embeds.dtype)
        return orig_text_forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            token_type_ids=token_type_ids,
            **kwargs,
        )

    text_encoder.forward = MethodType(_text_forward_with_spatial, text_encoder)

    orig_enc_forward = encoder.forward

    def _encoder_forward_with_spatial(
        self: Any,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        pixel_values: torch.FloatTensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        spatial_features: torch.Tensor | None = None,
        spatial_pages: torch.Tensor | None = None,
        spatial_roles: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> Any:
        return orig_enc_forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            token_type_ids=token_type_ids,
            spatial_features=spatial_features,
            spatial_pages=spatial_pages,
            spatial_roles=spatial_roles,
            **kwargs,
        )

    encoder.forward = MethodType(_encoder_forward_with_spatial, encoder)

    decoder = getattr(model.model, "decoder", None)
    if decoder is not None:
        orig_dec_forward = decoder.forward

        def _decoder_forward_strip_spatial(
            self: Any,
            *args: Any,
            spatial_features: torch.Tensor | None = None,
            spatial_pages: torch.Tensor | None = None,
            spatial_roles: torch.Tensor | None = None,
            **kwargs: Any,
        ) -> Any:
            del spatial_features, spatial_pages, spatial_roles
            return orig_dec_forward(*args, **kwargs)

        decoder.forward = MethodType(_decoder_forward_strip_spatial, decoder)

    return spatial_module


def export_spatial_encoder_sidecar(model: Any, output_dir: Path | str) -> Path | None:
    """Export standalone `spatial-encoder/` sidecar alongside final-adapter for vLLM serving."""

    spatial = unwrap_spatial_encoder(model)
    if spatial is None:
        return None
    sidecar_dir = Path(output_dir) / "spatial-encoder"
    spatial.save_pretrained(sidecar_dir)
    return sidecar_dir
