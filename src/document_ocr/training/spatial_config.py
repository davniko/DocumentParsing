"""Standalone typed configuration for learned 2D bounding-box spatial embeddings.

Kept free of Trainer/PyTorch dependencies so both the training pipeline and an
external vLLM T5Gemma2 serving plugin can validate and share the exact contract.
"""

from __future__ import annotations

import re
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_FIELD_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

SpatialProjectionType = Literal[
    "fourier_mlp",
    "linear_mlp",
    "discrete_lookup",
    "fourier_plus_discrete",
]
SpatialActivation = Literal["swiglu", "gelu", "silu", "relu", "tanh"]
SpatialNormType = Literal["rmsnorm", "layernorm", "none"]
SpatialFourierSpacing = Literal["log", "linear"]
SpatialOutputInit = Literal[
    "zero_linear",
    "zero_gated_channel",
    "zero_gated_scalar",
    "small_normal",
]
SpatialOutputScaleMode = Literal["embed_scale", "unit"]
SpatialPageEncoderType = Literal["learned", "hybrid_continuous"]


class SpatialEmbeddingConfig(BaseModel):
    """Configurable 2D full-bbox + local-gap + page spatial encoder contract."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    pages_field: Annotated[str, Field(min_length=1)] = "pages"
    projection_type: SpatialProjectionType = "fourier_mlp"
    activation: SpatialActivation = "swiglu"
    norm_type: SpatialNormType = "rmsnorm"
    hidden_dim: Annotated[int, Field(gt=0)] = 640
    num_layers: Annotated[int, Field(ge=1, le=4)] = 2
    dropout: Annotated[float, Field(ge=0.0, lt=0.5)] = 0.05
    num_fourier_bands: Annotated[int, Field(ge=2, le=16)] = 8
    fourier_spacing: SpatialFourierSpacing = "log"
    fourier_max_freq: Annotated[float, Field(gt=0.0, le=1024.0)] = 128.0
    discrete_bins: Annotated[int, Field(ge=32, le=2048)] = 1001
    discrete_dim_per_coord: Annotated[int, Field(ge=8, le=256)] = 64
    max_pages: Annotated[int, Field(ge=2, le=64)] = 16
    page_embed_dim: Annotated[int, Field(ge=0, le=256)] = 64
    page_encoder_type: SpatialPageEncoderType = "learned"
    page_anchor_count: Annotated[int, Field(ge=2, le=16)] = 5
    page_fourier_bands: Annotated[int, Field(ge=1, le=8)] = 4
    role_embed_dim: Annotated[int, Field(ge=0, le=128)] = 32
    subtoken_x_interpolation: bool = True
    include_local_deltas: bool = True
    include_log_size: bool = True
    output_init: SpatialOutputInit = "zero_linear"
    output_scale_mode: SpatialOutputScaleMode = "embed_scale"
    lr_multiplier: Annotated[float, Field(gt=0.0, le=100.0)] = 5.0
    weight_decay: Annotated[float, Field(ge=0.0, le=1.0)] = 0.01

    @field_validator("pages_field")
    @classmethod
    def pages_field_is_identifier(cls, value: str) -> str:
        if not _FIELD_PATTERN.fullmatch(value):
            raise ValueError("spatial_embeddings.pages_field must be a top-level identifier")
        return value

    @model_validator(mode="after")
    def dimensions_are_coherent(self) -> SpatialEmbeddingConfig:
        if self.projection_type == "discrete_lookup" and self.discrete_bins < 32:
            raise ValueError("discrete_lookup requires at least 32 bins")
        if self.page_encoder_type == "hybrid_continuous":
            if self.page_embed_dim <= 0:
                raise ValueError(
                    "page_encoder_type='hybrid_continuous' requires page_embed_dim > 0"
                )
            if self.page_anchor_count > self.max_pages:
                raise ValueError("page_anchor_count must not exceed max_pages")
        return self
