"""Pure-PyTorch task-vector geometry, SLERP merging, and lossless SFT+RL LoRA fusion."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True, slots=True)
class TaskVectorGeometry:
    """Pairwise norm, cosine, sign-agreement, and LoRA cross-term diagnostics."""

    lora_norm_a: float
    lora_norm_b: float
    lora_cosine: float
    lora_sign_agreement: float
    spatial_norm_a: float
    spatial_norm_b: float
    spatial_cosine: float
    cross_term_rel_error_pct: float


def lora_scaling_from_config(adapter_cfg: dict[str, Any]) -> float:
    """Compute exact PEFT LoRA scaling factor (`alpha / sqrt(r)` for rsLoRA, else `alpha / r`)."""

    rank = int(adapter_cfg["r"])
    alpha = float(adapter_cfg["lora_alpha"])
    if rank <= 0:
        raise ValueError(f"LoRA rank must be positive, got {rank}")
    use_rslora = bool(adapter_cfg.get("use_rslora", False))
    return alpha / math.sqrt(rank) if use_rslora else alpha / float(rank)


def compute_task_vector_geometry(
    base_weights: dict[str, torch.Tensor],
    weights_a: dict[str, torch.Tensor],
    weights_b: dict[str, torch.Tensor],
    *,
    cross_alpha: float = 0.7,
) -> TaskVectorGeometry:
    """Compute exact LoRA & Spatial task-vector geometry for continued-SFT adapters."""

    l_dot = l_na_sq = l_nb_sq = 0.0
    s_dot = s_na_sq = s_nb_sq = 0.0
    agree_count = total_lora_elems = 0
    err_sq = exact_sq = 0.0

    for key, base_val in base_weights.items():
        delta_a = (weights_a[key] - base_val) if key in weights_a else torch.zeros_like(base_val)
        delta_b = (weights_b[key] - base_val) if key in weights_b else torch.zeros_like(base_val)
        dot_val = float((delta_a * delta_b).sum().item())
        na_sq = float((delta_a * delta_a).sum().item())
        nb_sq = float((delta_b * delta_b).sum().item())
        if "spatial_encoder" in key:
            s_dot += dot_val
            s_na_sq += na_sq
            s_nb_sq += nb_sq
        else:
            l_dot += dot_val
            l_na_sq += na_sq
            l_nb_sq += nb_sq
            agree_count += int(((delta_a * delta_b) > 0).sum().item())
            total_lora_elems += delta_a.numel()

        if key.endswith(".lora_A.weight"):
            key_b = key.replace(".lora_A.weight", ".lora_B.weight")
            a0, b0 = base_val, base_weights[key_b]
            a1 = weights_a.get(key, a0)
            b1 = weights_a.get(key_b, b0)
            a2 = weights_b.get(key, a0)
            b2 = weights_b.get(key_b, b0)
            a_merged = a0 + cross_alpha * (a1 - a0) + cross_alpha * (a2 - a0)
            b_merged = b0 + cross_alpha * (b1 - b0) + cross_alpha * (b2 - b0)
            dw_exact = cross_alpha * (b1 @ a1 - b0 @ a0) + cross_alpha * (b2 @ a2 - b0 @ a0)
            dw_param = b_merged @ a_merged - b0 @ a0
            diff = dw_param - dw_exact
            err_sq += float((diff * diff).sum().item())
            exact_sq += float((dw_exact * dw_exact).sum().item())

    l_na, l_nb = math.sqrt(l_na_sq), math.sqrt(l_nb_sq)
    s_na, s_nb = math.sqrt(s_na_sq), math.sqrt(s_nb_sq)
    lora_cos = l_dot / max(l_na * l_nb, 1e-12) if (l_na > 1e-12 and l_nb > 1e-12) else 0.0
    spatial_cos = s_dot / max(s_na * s_nb, 1e-12) if (s_na > 1e-12 and s_nb > 1e-12) else 0.0
    cross_err_pct = 100.0 * math.sqrt(err_sq) / max(math.sqrt(exact_sq), 1e-12)
    return TaskVectorGeometry(
        lora_norm_a=l_na,
        lora_norm_b=l_nb,
        lora_cosine=lora_cos,
        lora_sign_agreement=agree_count / max(total_lora_elems, 1),
        spatial_norm_a=s_na,
        spatial_norm_b=s_nb,
        spatial_cosine=spatial_cos,
        cross_term_rel_error_pct=cross_err_pct,
    )


def compute_fresh_rl_task_vector_geometry(
    sft_weights: dict[str, torch.Tensor],
    weights_a: dict[str, torch.Tensor],
    cfg_a: dict[str, Any],
    weights_b: dict[str, torch.Tensor],
    cfg_b: dict[str, Any],
) -> TaskVectorGeometry:
    """Compute exact full-matrix `s * (B @ A)` task-vector geometry for fresh residual RL LoRAs."""

    scale_a = lora_scaling_from_config(cfg_a)
    scale_b = lora_scaling_from_config(cfg_b)

    l_dot = l_na_sq = l_nb_sq = 0.0
    s_dot = s_na_sq = s_nb_sq = 0.0
    agree_count = total_lora_elems = 0

    lora_a_keys = sorted(k for k in weights_a if k.endswith(".lora_A.weight"))
    for key_a in lora_a_keys:
        key_b = key_a.replace(".lora_A.weight", ".lora_B.weight")
        if key_b not in weights_a or key_a not in weights_b or key_b not in weights_b:
            raise KeyError(f"Mismatched fresh RL LoRA keys at {key_a!r}")
        dw_a = scale_a * (weights_a[key_b] @ weights_a[key_a])
        dw_b = scale_b * (weights_b[key_b] @ weights_b[key_a])
        l_dot += float((dw_a * dw_b).sum().item())
        l_na_sq += float((dw_a * dw_a).sum().item())
        l_nb_sq += float((dw_b * dw_b).sum().item())
        agree_count += int(((dw_a * dw_b) > 0).sum().item())
        total_lora_elems += dw_a.numel()

    for key, base_val in sft_weights.items():
        if "spatial_encoder" not in key:
            continue
        delta_a = (weights_a[key] - base_val) if key in weights_a else torch.zeros_like(base_val)
        delta_b = (weights_b[key] - base_val) if key in weights_b else torch.zeros_like(base_val)
        s_dot += float((delta_a * delta_b).sum().item())
        s_na_sq += float((delta_a * delta_a).sum().item())
        s_nb_sq += float((delta_b * delta_b).sum().item())

    l_na, l_nb = math.sqrt(l_na_sq), math.sqrt(l_nb_sq)
    s_na, s_nb = math.sqrt(s_na_sq), math.sqrt(s_nb_sq)
    lora_cos = l_dot / max(l_na * l_nb, 1e-12) if (l_na > 1e-12 and l_nb > 1e-12) else 0.0
    spatial_cos = s_dot / max(s_na * s_nb, 1e-12) if (s_na > 1e-12 and s_nb > 1e-12) else 0.0
    return TaskVectorGeometry(
        lora_norm_a=l_na,
        lora_norm_b=l_nb,
        lora_cosine=lora_cos,
        lora_sign_agreement=agree_count / max(total_lora_elems, 1),
        spatial_norm_a=s_na,
        spatial_norm_b=s_nb,
        spatial_cosine=spatial_cos,
        cross_term_rel_error_pct=0.0,
    )


def compute_slerp_coefficients(
    norm_a: float,
    norm_b: float,
    cosine: float,
    *,
    t: float = 0.5,
    norm_balanced: bool = True,
) -> tuple[float, float]:
    """Return radius-preserving geodesic interpolation coefficients `(alpha_a, alpha_b)`."""

    if norm_a <= 1e-12 or norm_b <= 1e-12:
        return 1.0 - t, t
    clamped = max(-0.9999, min(0.9999, cosine))
    target_radius = (1.0 - t) * norm_a + t * norm_b
    if norm_balanced:
        lin_norm_sq = (
            ((1.0 - t) * norm_a) ** 2
            + (t * norm_b) ** 2
            + 2.0 * (1.0 - t) * t * norm_a * norm_b * clamped
        )
        lin_norm = math.sqrt(max(lin_norm_sq, 1e-24))
        scale = target_radius / lin_norm
        return (1.0 - t) * scale, t * scale
    theta = math.acos(clamped)
    if theta < 1e-4:
        return 1.0 - t, t
    coeff_a = math.sin((1.0 - t) * theta) / math.sin(theta)
    coeff_b = math.sin(t * theta) / math.sin(theta)
    return (target_radius * coeff_a) / norm_a, (target_radius * coeff_b) / norm_b


def build_merged_tensors(
    base_weights: dict[str, torch.Tensor],
    weights_a: dict[str, torch.Tensor],
    weights_b: dict[str, torch.Tensor],
    *,
    alpha_a: float,
    alpha_b: float,
) -> tuple[dict[str, torch.Tensor], float, float]:
    """Construct `W_sft + alpha_a * (W_a - W_sft) + alpha_b * (W_b - W_sft)` in fp32."""

    merged: dict[str, torch.Tensor] = {}
    sq_lora = sq_spatial = 0.0
    for key, base_val in base_weights.items():
        delta_a = (weights_a[key] - base_val) if key in weights_a else torch.zeros_like(base_val)
        delta_b = (weights_b[key] - base_val) if key in weights_b else torch.zeros_like(base_val)
        delta = alpha_a * delta_a + alpha_b * delta_b
        merged[key] = base_val + delta
        norm_sq = float((delta * delta).sum().item())
        if "spatial_encoder" in key:
            sq_spatial += norm_sq
        else:
            sq_lora += norm_sq
    return merged, math.sqrt(sq_lora), math.sqrt(sq_spatial)


def fuse_sft_and_fresh_rl_adapters(
    *,
    sft_weights: dict[str, torch.Tensor],
    sft_config: dict[str, Any],
    rl_components: Sequence[tuple[float, dict[str, torch.Tensor], dict[str, Any]]],
) -> tuple[dict[str, torch.Tensor], dict[str, Any], float, float]:
    """Losslessly fuse SFT LoRA + 1 or more scaled fresh RL LoRAs into ONE standard PEFT adapter.

    Exact algebraic identity for every LoRA layer:
        `s_fused * B_fused @ A_fused = s_sft * B_sft @ A_sft + sum_i (alpha_i * s_i * B_i @ A_i)`
    where `r_fused = r_sft + sum_i r_i`, `A_fused = cat([A_sft, A_1, ...], dim=0)`, and
    `B_fused = cat([(s_sft / s_fused) * B_sft, (alpha_1 * s_1 / s_fused) * B_1, ...], dim=1)`.
    Produces zero rank-truncation error and zero cross-term error in float32.
    """

    active_components = [
        (float(alpha), w_rl, cfg_rl)
        for alpha, w_rl, cfg_rl in rl_components
        if abs(float(alpha)) > 1e-12
    ]
    r_sft = int(sft_config["r"])
    s_sft = lora_scaling_from_config(sft_config)
    r_fused = r_sft + sum(int(cfg_rl["r"]) for _, _, cfg_rl in active_components)
    fused_alpha = int(sft_config["lora_alpha"])
    fused_use_rslora = bool(sft_config.get("use_rslora", True))
    s_fused = (
        float(fused_alpha) / math.sqrt(r_fused)
        if fused_use_rslora
        else float(fused_alpha) / float(r_fused)
    )

    fused_weights: dict[str, torch.Tensor] = {}
    sq_rl_lora = 0.0
    sq_spatial = 0.0

    for key, sft_val in sft_weights.items():
        if key.endswith(".lora_A.weight"):
            key_b = key.replace(".lora_A.weight", ".lora_B.weight")
            if key_b not in sft_weights:
                raise KeyError(f"SFT adapter missing matching lora_B key for {key!r}")
            a_parts = [sft_val]
            b_parts = [(s_sft / s_fused) * sft_weights[key_b]]
            rl_dw_sum: torch.Tensor | None = None
            for alpha_i, w_rl, cfg_rl in active_components:
                if key not in w_rl or key_b not in w_rl:
                    raise KeyError(f"Fresh RL adapter missing LoRA pair ({key!r}, {key_b!r})")
                s_i = lora_scaling_from_config(cfg_rl)
                a_i = w_rl[key]
                b_i = w_rl[key_b]
                a_parts.append(a_i)
                b_parts.append((alpha_i * s_i / s_fused) * b_i)
                term = (alpha_i * s_i) * (b_i @ a_i)
                rl_dw_sum = term if rl_dw_sum is None else (rl_dw_sum + term)
            fused_weights[key] = torch.cat(a_parts, dim=0)
            fused_weights[key_b] = torch.cat(b_parts, dim=1)
            if rl_dw_sum is not None:
                sq_rl_lora += float((rl_dw_sum * rl_dw_sum).sum().item())
        elif key.endswith(".lora_B.weight"):
            continue
        elif "spatial_encoder" in key:
            delta_sum = torch.zeros_like(sft_val)
            for alpha_i, w_rl, _ in active_components:
                if key in w_rl:
                    delta_sum = delta_sum + alpha_i * (w_rl[key] - sft_val)
            fused_weights[key] = sft_val + delta_sum
            sq_spatial += float((delta_sum * delta_sum).sum().item())
        else:
            fused_weights[key] = sft_val.clone()

    fused_config = dict(sft_config)
    fused_config["r"] = r_fused
    fused_config["lora_alpha"] = fused_alpha
    fused_config["use_rslora"] = fused_use_rslora
    fused_config["lora_dropout"] = 0.0
    fused_config["inference_mode"] = True
    fused_config["init_lora_weights"] = True
    fused_config["eva_config"] = None
    return fused_weights, fused_config, math.sqrt(sq_rl_lora), math.sqrt(sq_spatial)
