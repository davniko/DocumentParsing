"""Training collator boundary between sampler metadata and model tensors."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from document_ocr.training.spatial_alignment import SPATIAL_FEATURE_DIM

_SAMPLER_METADATA = frozenset(
    {
        "document_id",
        "input_length",
        "input_original_length",
        "target_length",
        "source_truncated",
    }
)
_SPATIAL_KEYS = ("spatial_features", "spatial_pages", "spatial_roles")


@dataclass(frozen=True, slots=True)
class MetadataStrippingCollator:
    """Keep cached lengths available to the sampler, strip metadata, and pad spatial tensors."""

    base_collator: Callable[[list[dict[str, Any]]], dict[str, Any]]

    def __call__(self, features: list[Mapping[str, Any]]) -> dict[str, Any]:
        if not features:
            raise ValueError("cannot collate an empty feature batch")

        has_spatial = any(key in features[0] for key in _SPATIAL_KEYS)
        cleaned: list[dict[str, Any]] = []
        spatial_features_batch: list[Any] = []
        spatial_pages_batch: list[Any] = []
        spatial_roles_batch: list[Any] = []

        for feature in features:
            missing = _SAMPLER_METADATA - feature.keys()
            if missing:
                raise ValueError(f"tokenized feature lacks sampler metadata: {sorted(missing)}")
            if has_spatial:
                missing_spatial = [key for key in _SPATIAL_KEYS if key not in feature]
                if missing_spatial:
                    raise ValueError(
                        f"spatial batch feature missing required keys: {missing_spatial}"
                    )
                spatial_features_batch.append(feature["spatial_features"])
                spatial_pages_batch.append(feature["spatial_pages"])
                spatial_roles_batch.append(feature["spatial_roles"])
            cleaned.append(
                {
                    key: value
                    for key, value in feature.items()
                    if key not in _SAMPLER_METADATA and key not in _SPATIAL_KEYS
                }
            )

        batch = self.base_collator(cleaned)
        if not has_spatial:
            return batch

        import torch

        input_ids = batch["input_ids"]
        batch_size, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        padded_features = torch.zeros(
            (batch_size, seq_len, SPATIAL_FEATURE_DIM), dtype=torch.float32
        )
        padded_pages = torch.zeros((batch_size, seq_len), dtype=torch.long)
        padded_roles = torch.zeros((batch_size, seq_len), dtype=torch.long)
        for row_idx in range(batch_size):
            row_feats = spatial_features_batch[row_idx]
            row_pages = spatial_pages_batch[row_idx]
            row_roles = spatial_roles_batch[row_idx]
            row_len = len(row_pages)
            if len(row_feats) != row_len or len(row_roles) != row_len:
                raise ValueError(f"spatial alignment length mismatch on batch row {row_idx}")
            if row_len > seq_len:
                raise ValueError(
                    f"spatial row length ({row_len}) exceeds collated input_ids length ({seq_len})"
                )
            if row_len > 0:
                padded_features[row_idx, :row_len] = torch.as_tensor(
                    row_feats, dtype=torch.float32
                )
                padded_pages[row_idx, :row_len] = torch.as_tensor(row_pages, dtype=torch.long)
                padded_roles[row_idx, :row_len] = torch.as_tensor(row_roles, dtype=torch.long)

        batch["spatial_features"] = padded_features
        batch["spatial_pages"] = padded_pages
        batch["spatial_roles"] = padded_roles
        return batch
