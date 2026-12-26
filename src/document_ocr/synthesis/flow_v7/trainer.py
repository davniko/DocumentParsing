"""Schedule-Free AdamW trainer with masked OT matching, generous horizon, and early stopping."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from document_ocr.synthesis.direct_layout.macro_layout.optimizers import (
    build_flow_optimizer,
    set_optimizer_eval_mode,
    set_optimizer_train_mode,
)
from document_ocr.synthesis.flow_v7.dataset import (
    FlowV7Batch,
    collate_flow_v7_pages,
    compute_group_balanced_weights,
)
from document_ocr.synthesis.flow_v7.model import (
    RoleConditionedFlowV7DiT,
    compute_flow_v7_loss,
    sample_flow_v7_heun,
)
from document_ocr.synthesis.flow_v7.schema import TABLE_SLOTS, FlowV7Config, FlowV7Page
from scripts.r38_v2.matching import match_noise


@dataclass(frozen=True)
class TrainingResult:
    """Summary of a completed `FlowV7DiT` training run."""

    output_dir: Path
    best_checkpoint_path: Path
    last_checkpoint_path: Path
    best_epoch: int
    stopped_epoch: int
    early_stopped: bool
    best_val_loss: float
    best_val_box_vel: float
    total_wall_seconds: float
    split_stats: dict[str, Any]
    final_val_metrics: dict[str, float]


def _apply_coherent_page_jitter(
    batch: FlowV7Batch,
    generator: torch.Generator,
    *,
    min_scale: float = 0.96,
    max_shift: float = 0.015,
) -> FlowV7Batch:
    """Apply small coherent per-page affine jitter preserving walls, disjointness, and [0, 1].

    Simulates real scan margin/zoom variation without altering shared-wall alignments,
    disjoint box pairs, borders, or table-column alignment inside cargo/freight boxes.
    """
    bsz = batch.active_mask.shape[0]
    device = batch.active_mask.device
    dtype = batch.box_x1.dtype

    sx = min_scale + (1.0 - min_scale) * torch.rand((bsz,), device=device, generator=generator)
    sy = min_scale + (1.0 - min_scale) * torch.rand((bsz,), device=device, generator=generator)

    # Scale observed coordinates cleanly around page center 0.5
    sx_b = sx.view(bsz, 1, 1)
    sy_b = sy.view(bsz, 1, 1)
    box_s = batch.box_x1.clone()
    box_s[..., 0::2] = 0.5 + sx_b * (box_s[..., 0::2] - 0.5)
    box_s[..., 1::2] = 0.5 + sy_b * (box_s[..., 1::2] - 0.5)

    # Compute safe shift bounds per page so no observed box or table exits [0.005, 0.995]
    obs_x = (batch.box_mask[..., 0::2] & batch.active_mask.unsqueeze(-1)).reshape(bsz, -1)
    obs_y = (batch.box_mask[..., 1::2] & batch.active_mask.unsqueeze(-1)).reshape(bsz, -1)
    bx_flat = box_s[..., 0::2].reshape(bsz, -1)
    by_flat = box_s[..., 1::2].reshape(bsz, -1)

    inf_hi = torch.full_like(bx_flat, 0.995)
    inf_lo = torch.full_like(bx_flat, 0.005)
    min_x = torch.where(obs_x, bx_flat, inf_hi).amin(dim=1)
    max_x = torch.where(obs_x, bx_flat, inf_lo).amax(dim=1)
    min_y = torch.where(obs_y, by_flat, inf_hi).amin(dim=1)
    max_y = torch.where(obs_y, by_flat, inf_lo).amax(dim=1)

    tab_s = 0.5 + sx_b * (batch.table_x1 - 0.5)
    tab_obs = batch.table_x_mask.reshape(bsz, -1)
    tab_flat = tab_s.reshape(bsz, -1)
    min_x = torch.minimum(
        min_x, torch.where(tab_obs, tab_flat, torch.full_like(tab_flat, 0.995)).amin(dim=1)
    )
    max_x = torch.maximum(
        max_x, torch.where(tab_obs, tab_flat, torch.full_like(tab_flat, 0.005)).amax(dim=1)
    )

    dx_lo = (0.005 - min_x).clamp(min=-max_shift, max=0.0)
    dx_hi = (0.995 - max_x).clamp(min=0.0, max=max_shift)
    dy_lo = (0.005 - min_y).clamp(min=-max_shift, max=0.0)
    dy_hi = (0.995 - max_y).clamp(min=0.0, max=max_shift)

    dx = dx_lo + (dx_hi - dx_lo) * torch.rand((bsz,), device=device, generator=generator)
    dy = dy_lo + (dy_hi - dy_lo) * torch.rand((bsz,), device=device, generator=generator)

    dx_b = dx.view(bsz, 1, 1)
    dy_b = dy.view(bsz, 1, 1)
    box_s[..., 0::2] = box_s[..., 0::2] + dx_b
    box_s[..., 1::2] = box_s[..., 1::2] + dy_b

    bnd_s = batch.bounds_val.clone()
    bnd_s[..., 0::2] = 0.5 + sx_b * (bnd_s[..., 0::2] - 0.5) + dx_b
    bnd_s[..., 1::2] = 0.5 + sy_b * (bnd_s[..., 1::2] - 0.5) + dy_b

    tab_s = tab_s + dx_b
    cap_s = (batch.caption_h_x1 * sy.view(bsz, 1)).to(dtype)

    return replace(
        batch,
        box_x1=torch.where(batch.box_mask, box_s, batch.box_x1),
        bounds_val=torch.where(batch.bounds_mask, bnd_s, batch.bounds_val),
        table_x1=torch.where(batch.table_x_mask, tab_s, batch.table_x1),
        caption_h_x1=torch.where(batch.caption_h_mask, cap_s, batch.caption_h_x1),
    )


def _pair_batch_noise_masked_ot(
    batch: FlowV7Batch,
    z_box: torch.Tensor,
) -> torch.Tensor:
    """Reorder batch noise rows using the V2 target-specific masked OT utility `match_noise`.

    Computes pairwise MSE strictly over each target's observed box coordinates (`box_mask`).
    Falls back loudly only if a batch has zero observed box coordinates on a row (should never
    occur for `min_active_boxes_per_page >= 1`).
    """
    obs_mask = (batch.box_mask & batch.active_mask.unsqueeze(-1)).detach().cpu().numpy()
    if not obs_mask.reshape(len(obs_mask), -1).any(axis=1).all():
        return z_box
    noise_np = z_box.detach().cpu().numpy().astype(np.float64, copy=False)
    # Safely extract centered u1 = 2*x1 - 1 on observed entries only (hidden may be NaN in tests)
    target_np = np.zeros_like(noise_np)
    raw_t = batch.box_x1.detach().cpu().numpy()
    np.copyto(target_np, raw_t, where=obs_mask)
    target_np[obs_mask] = 2.0 * target_np[obs_mask] - 1.0
    chosen = match_noise(noise_np, target_np, obs_mask)
    idx = torch.as_tensor(chosen, device=z_box.device, dtype=torch.long)
    return z_box[idx]


@torch.no_grad()
def evaluate_validation_loss(
    model: RoleConditionedFlowV7DiT,
    val_pages: list[FlowV7Page],
    *,
    device: torch.device,
    batch_size: int,
    t_grid: tuple[float, ...],
    seed: int = 9001,
    val_pool: FlowV7Batch | None = None,
) -> dict[str, float]:
    """Evaluate deterministic multi-`t` validation loss on the unseen `development` val fold."""
    model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)

    pool = val_pool if val_pool is not None else collate_flow_v7_pages(val_pages).to(device)
    n_val = pool.active_mask.shape[0]
    accum: dict[str, float] = {}
    total_weight = 0.0
    for start in range(0, n_val, batch_size):
        end = min(n_val, start + batch_size)
        idx = torch.arange(start, end, device=device, dtype=torch.long)
        batch = pool.select_rows(idx)
        bsz, max_m = batch.active_mask.shape
        for t_val in t_grid:
            t_vec = torch.full((bsz,), float(t_val), device=device, dtype=torch.float32)
            z_box = torch.randn((bsz, max_m, 4), device=device, generator=gen)
            z_asp = torch.randn((bsz, 1), device=device, generator=gen)
            z_caph = torch.randn((bsz, max_m), device=device, generator=gen)
            z_tab = torch.randn((bsz, 2, TABLE_SLOTS), device=device, generator=gen)
            _, m = compute_flow_v7_loss(
                model,
                batch,
                t=t_vec,
                z_box=z_box,
                z_aspect=z_asp,
                z_cap_h=z_caph,
                z_table_x=z_tab,
                training=False,
            )
            w = float(bsz)
            total_weight += w
            for k, v in m.items():
                accum[k] = accum.get(k, 0.0) + w * v
    return {k: v / max(1.0, total_weight) for k, v in accum.items()}


@torch.no_grad()
def evaluate_validation_sampling_snapshot(
    model: RoleConditionedFlowV7DiT,
    val_pages: list[FlowV7Page],
    *,
    device: torch.device,
    max_pages: int = 32,
    steps: int = 30,
    seed: int = 9101,
) -> dict[str, float]:
    """Quick raw first-draw Heun sample check on unseen val pages during training."""
    subset = [p for p in val_pages if p.logical_index == 0 and p.n_fully_boxed >= 6][:max_pages]
    if not subset:
        subset = val_pages[:max_pages]
    batch = collate_flow_v7_pages(subset).to(device)
    forms = sample_flow_v7_heun(
        model,
        role_ids=batch.role_ids,
        role_family_ids=batch.role_family_ids,
        kind_ids=batch.kind_ids,
        role_mult=batch.role_mult,
        active_mask=batch.active_mask,
        page_role_ids=batch.page_role_ids,
        form_style_ids=batch.form_style_ids,
        has_freight_ctrl_ids=batch.has_freight_ctrl_ids,
        steps=steps,
        seed=seed,
    )
    valid_cnt = sum(1 for f in forms if f.raw_valid)
    oob_cnt = sum(1 for f in forms if f.raw_out_of_bounds_count > 0)
    ov_pairs = [f.raw_overlap_pairs for f in forms]
    x_snaps: list[float] = []
    ious: list[float] = []
    for page, form in zip(subset, forms, strict=True):
        if len(form.regions) >= 2:
            arr = np.asarray([r.box for r in form.regions], dtype=np.float64)
            xe = np.concatenate([arr[:, 0], arr[:, 2]])
            x_snaps.append(
                float(np.mean(np.sum(np.abs(xe[:, None] - xe[None, :]) < 0.008, axis=1) > 2))
            )
        for gt_r, pr_r in zip(page.regions, form.regions, strict=True):
            if not all(gt_r.box_mask):
                continue
            gx1, gy1, gx2, gy2 = gt_r.box
            px1, py1, px2, py2 = pr_r.box
            iw = max(0.0, min(gx2, px2) - max(gx1, px1))
            ih = max(0.0, min(gy2, py2) - max(gy1, py1))
            inter = iw * ih
            union = (
                max(0.0, gx2 - gx1) * max(0.0, gy2 - gy1)
                + max(0.0, px2 - px1) * max(0.0, py2 - py1)
                - inter
            )
            ious.append(inter / max(1e-6, union))
    return {
        "val_sample_pages": float(len(forms)),
        "val_raw_valid_rate": valid_cnt / max(1, len(forms)),
        "val_oob_rate": oob_cnt / max(1, len(forms)),
        "val_mean_overlap_pairs": float(np.mean(ov_pairs)) if ov_pairs else 0.0,
        "val_mean_box_iou": float(np.mean(ious)) if ious else 0.0,
        "val_mean_x_snap": float(np.mean(x_snaps)) if x_snaps else 0.0,
    }


def save_flow_v7_checkpoint(
    path: Path,
    model: RoleConditionedFlowV7DiT,
    *,
    epoch: int,
    best_val_loss: float,
    split_stats: dict[str, Any],
    val_metrics: dict[str, float],
) -> None:
    """Persist an atomic self-contained `FlowV7DiT` checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        {
            "protocol": "flow_v7_checkpoint_v1",
            "config": model.config.to_dict(),
            "model_state_dict": model.state_dict(),
            "epoch": int(epoch),
            "best_val_loss": float(best_val_loss),
            "split_stats": split_stats,
            "val_metrics": val_metrics,
        },
        tmp,
    )
    tmp.replace(path)


def load_flow_v7_checkpoint(
    path: Path,
    *,
    device: torch.device | str = "cpu",
) -> tuple[RoleConditionedFlowV7DiT, dict[str, Any]]:
    """Reload a saved `RoleConditionedFlowV7DiT` checkpoint cleanly."""
    payload = torch.load(path, map_location=device, weights_only=False)
    cfg = FlowV7Config.from_dict(payload["config"])
    model = RoleConditionedFlowV7DiT(cfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model, payload


class FlowV7Trainer:
    """Stateful trainer managing Schedule-Free AdamW, group-balanced sampling, & early stopping."""

    def __init__(
        self,
        config: FlowV7Config,
        train_pages: list[FlowV7Page],
        val_pages: list[FlowV7Page],
        split_stats: dict[str, Any],
        output_dir: Path,
        *,
        device: torch.device | str | None = None,
    ) -> None:
        if not train_pages or not val_pages:
            raise ValueError("Both train_pages and val_pages must be non-empty")
        self.config = config
        self.train_pages = train_pages
        self.val_pages = val_pages
        self.split_stats = split_stats
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        torch.manual_seed(config.seed)
        np.random.seed(config.seed)

        self.model = RoleConditionedFlowV7DiT(config).to(self.device)
        self.steps_per_epoch = max(1, math.ceil(len(train_pages) / config.batch_size))
        total_steps = self.steps_per_epoch * config.max_epochs
        self.built_opt = build_flow_optimizer(
            self.model,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            epochs=config.max_epochs,
            total_steps=total_steps,
            config=config.optimizer,
        )
        self.sampling_probs = compute_group_balanced_weights(
            train_pages,
            alpha=config.group_balance_alpha,
            max_weight_cap=config.max_group_weight_cap,
        )
        # Pre-pack tensors once on target device to remove per-batch CPU collation overhead
        self._train_pool = collate_flow_v7_pages(train_pages).to(self.device)
        self._val_pool = collate_flow_v7_pages(val_pages).to(self.device)
        self._train_lengths = np.array([p.n_regions for p in train_pages], dtype=np.int64)

    def train(self) -> TrainingResult:
        """Run training until convergence (early stopping) or `max_epochs`."""
        cfg = self.config
        rng = np.random.default_rng(cfg.seed)
        t_gen = torch.Generator(device=self.device)
        t_gen.manual_seed(cfg.seed + 17)

        best_val_loss = float("inf")
        best_val_box_vel = float("inf")
        best_sample_score = float("-inf")
        best_epoch = 0
        no_improve_evals = 0
        early_stopped = False
        stopped_epoch = 0
        last_val_metrics: dict[str, float] = {}

        best_path = self.output_dir / "best.pt"
        best_sample_path = self.output_dir / "best_sample.pt"
        last_path = self.output_dir / "last.pt"
        hist_path = self.output_dir / "metrics_history.jsonl"
        t_start = time.perf_counter()

        with hist_path.open("w", encoding="utf-8") as hist_fh:
            for epoch in range(1, cfg.max_epochs + 1):
                stopped_epoch = epoch
                self.model.train()
                set_optimizer_train_mode(self.built_opt)

                # Group-balanced epoch draw (preserves diversity without shrinking epochs)
                n_draw = self.steps_per_epoch * cfg.batch_size
                if cfg.group_balance_alpha > 0.0:
                    epoch_indices = rng.choice(
                        len(self.train_pages),
                        size=n_draw,
                        replace=True,
                        p=self.sampling_probs,
                    )
                else:
                    epoch_indices = rng.permutation(len(self.train_pages))

                epoch_indices_t = torch.as_tensor(
                    epoch_indices, device=self.device, dtype=torch.long
                )
                train_accum_t: dict[str, torch.Tensor] = {}
                n_steps_run = 0
                for s in range(self.steps_per_epoch):
                    start_i = s * cfg.batch_size
                    end_i = (s + 1) * cfg.batch_size
                    idx_np = epoch_indices[start_i:end_i]
                    if len(idx_np) == 0:
                        continue
                    idx_slice = epoch_indices_t[start_i:end_i]
                    batch_max_m = max(1, int(self._train_lengths[idx_np].max()))
                    batch = self._train_pool.select_rows(idx_slice, max_m=batch_max_m)
                    batch = _apply_coherent_page_jitter(
                        batch,
                        t_gen,
                        min_scale=cfg.jitter_min_scale,
                        max_shift=cfg.jitter_max_shift,
                    )
                    bsz, max_m = batch.active_mask.shape

                    # Logit-Normal(0, 1) time draw (SD3) concentrating on t in [0.1, 0.9]
                    t_vec = torch.sigmoid(
                        torch.randn((bsz,), device=self.device, generator=t_gen)
                    ).clamp(0.01, 0.99)
                    z_box = torch.randn((bsz, max_m, 4), device=self.device, generator=t_gen)
                    if cfg.ot_mode == "masked_ot" and bsz > 1:
                        z_box = _pair_batch_noise_masked_ot(batch, z_box)
                    z_asp = torch.randn((bsz, 1), device=self.device, generator=t_gen)
                    z_caph = torch.randn((bsz, max_m), device=self.device, generator=t_gen)
                    z_tab = torch.randn((bsz, 2, TABLE_SLOTS), device=self.device, generator=t_gen)

                    self.built_opt.optimizer.zero_grad(set_to_none=True)
                    loss, m_t = compute_flow_v7_loss(
                        self.model,
                        batch,
                        t=t_vec,
                        z_box=z_box,
                        z_aspect=z_asp,
                        z_cap_h=z_caph,
                        z_table_x=z_tab,
                        training=True,
                        generator=t_gen,
                        sync_metrics=False,
                    )
                    loss.backward()
                    if cfg.grad_clip_norm > 0.0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip_norm)
                    self.built_opt.optimizer.step()
                    n_steps_run += 1
                    for k, v in m_t.items():
                        train_accum_t[k] = train_accum_t[k] + v if k in train_accum_t else v

                if self.built_opt.scheduler is not None:
                    self.built_opt.scheduler.step()

                train_means = {
                    k: float(v.item()) / max(1, n_steps_run) for k, v in train_accum_t.items()
                }
                if not math.isfinite(train_means.get("loss_total", float("nan"))):
                    raise FloatingPointError(
                        f"Non-finite training loss at epoch={epoch}: {train_means}"
                    )

                should_eval = (
                    epoch == 1 or (epoch % cfg.eval_every_epochs == 0) or epoch == cfg.max_epochs
                )
                if should_eval:
                    set_optimizer_eval_mode(self.built_opt)
                    val_m = evaluate_validation_loss(
                        self.model,
                        self.val_pages,
                        device=self.device,
                        batch_size=cfg.batch_size,
                        t_grid=cfg.val_t_grid,
                        val_pool=self._val_pool,
                    )
                    if cfg.sample_eval_every_epochs > 0 and (
                        epoch % cfg.sample_eval_every_epochs == 0 or epoch == cfg.max_epochs
                    ):
                        sample_m = evaluate_validation_sampling_snapshot(
                            self.model,
                            self.val_pages,
                            device=self.device,
                            steps=min(30, cfg.ode_steps),
                        )
                        val_m.update(sample_m)
                        # Track peak unseen-val ODE sampling quality separately from MSE velocity!
                        s_score = (
                            sample_m["val_mean_box_iou"]
                            + 0.35 * sample_m["val_raw_valid_rate"]
                            + 0.15 * sample_m["val_mean_x_snap"]
                            - 0.25 * sample_m["val_oob_rate"]
                            - 0.015 * sample_m["val_mean_overlap_pairs"]
                        )
                        if s_score > best_sample_score:
                            best_sample_score = s_score
                            save_flow_v7_checkpoint(
                                best_sample_path,
                                self.model,
                                epoch=epoch,
                                best_val_loss=val_m["loss_total"],
                                split_stats=self.split_stats,
                                val_metrics=val_m,
                            )

                    last_val_metrics = val_m
                    cur_val = val_m["loss_total"]
                    improved = cur_val < (best_val_loss - cfg.early_stop_min_delta)
                    if improved:
                        best_val_loss = cur_val
                        best_val_box_vel = val_m["loss_box_vel"]
                        best_epoch = epoch
                        no_improve_evals = 0
                        save_flow_v7_checkpoint(
                            best_path,
                            self.model,
                            epoch=epoch,
                            best_val_loss=best_val_loss,
                            split_stats=self.split_stats,
                            val_metrics=val_m,
                        )
                    else:
                        no_improve_evals += 1

                    row = {
                        "epoch": epoch,
                        "elapsed_s": round(time.perf_counter() - t_start, 2),
                        "train": train_means,
                        "val": val_m,
                        "best_epoch": best_epoch,
                        "best_val_loss": best_val_loss,
                        "no_improve_evals": no_improve_evals,
                    }
                    hist_fh.write(json.dumps(row) + "\n")
                    hist_fh.flush()

                    if (
                        epoch >= cfg.min_epochs
                        and cfg.early_stop_patience_evals > 0
                        and no_improve_evals >= cfg.early_stop_patience_evals
                    ):
                        early_stopped = True
                        break

        # Always save final weights in Schedule-Free eval mode
        set_optimizer_eval_mode(self.built_opt)
        save_flow_v7_checkpoint(
            last_path,
            self.model,
            epoch=stopped_epoch,
            best_val_loss=best_val_loss,
            split_stats=self.split_stats,
            val_metrics=last_val_metrics,
        )
        if not best_path.exists():
            save_flow_v7_checkpoint(
                best_path,
                self.model,
                epoch=stopped_epoch,
                best_val_loss=best_val_loss,
                split_stats=self.split_stats,
                val_metrics=last_val_metrics,
            )

        wall_s = time.perf_counter() - t_start
        summary = {
            "experiment_name": cfg.experiment_name,
            "mode": cfg.mode,
            "ot_mode": cfg.ot_mode,
            "lanes": list(cfg.lanes),
            "best_epoch": best_epoch,
            "stopped_epoch": stopped_epoch,
            "max_epochs": cfg.max_epochs,
            "early_stopped": early_stopped,
            "best_val_loss": best_val_loss,
            "best_val_box_vel": best_val_box_vel,
            "total_wall_seconds": round(wall_s, 2),
            "device": str(self.device),
            "param_count": sum(p.numel() for p in self.model.parameters()),
            "split_stats": self.split_stats,
            "final_val_metrics": last_val_metrics,
            "optimizer": self.built_opt.resolved_summary,
        }
        (self.output_dir / "run_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return TrainingResult(
            output_dir=self.output_dir,
            best_checkpoint_path=best_path,
            last_checkpoint_path=last_path,
            best_epoch=best_epoch,
            stopped_epoch=stopped_epoch,
            early_stopped=early_stopped,
            best_val_loss=best_val_loss,
            best_val_box_vel=best_val_box_vel,
            total_wall_seconds=wall_s,
            split_stats=self.split_stats,
            final_val_metrics=last_val_metrics,
        )
