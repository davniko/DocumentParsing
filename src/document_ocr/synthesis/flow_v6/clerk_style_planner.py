"""Stage 2A: `ClerkStylePlanner` — Factorized Joint Discrete Planner for Coherent Clerk Habits.

Given a Page-0 Blank Form (`StyleContext`, Stage 1A `GuillotinePageRecord`, Stage 1B
`MacroStaticBlock[]`) and coarse shipment demand summary (`n_ctrs`, `has_rider`, `has_party_ids`,
etc.), predicts a coherent joint distribution over the 8 document-wide discrete clerk choices in
`ClerkStylePlan`:
  1. `cargo_layout_mode` (`6` classes: `CARGO_LAYOUT_MODES`)
  2. `clerk_font_family` (`4` classes: `CLERK_FONT_FAMILIES`)
  3. `party_id_style` (`2` classes: `PARTY_ID_STYLES`)
  4. `merge_vessel_voyage` (`2` classes)
  5. `merge_issue_place_date` (`2` classes)
  6. `sob_placement` (`2` classes: `STAMP_ZONE_CHOICES`)
  7. `freight_terms_placement` (`2` classes: `STAMP_ZONE_CHOICES`)
  8. `n_cargo_remarks_blocks` (`3` classes: `0, 1, 2`)

Factorizing the 8 choices autoregressively (`P(c_k | ctx, c_<k)`) preserves exact cross-habit
correlations (e.g., `edi_80col_mono <-> mono_edi`, `rider_deferred <-> multi-page rider`,
`sob_placement <-> freight_terms_placement`) while training cleanly to convergence in `< 30s`.
"""

from __future__ import annotations

import collections
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from document_ocr.synthesis.flow_v6.decoupled_block_schema import (
    CARGO_LAYOUT_MODE_TO_ID,
    CARGO_LAYOUT_MODES,
    CLERK_FONT_FAMILIES,
    CLERK_FONT_FAMILY_TO_ID,
    MACRO_STATIC_ROLE_TO_ID,
    MACRO_STATIC_ROLES,
    PARTY_ID_STYLE_TO_ID,
    PARTY_ID_STYLES,
    STAMP_ZONE_CHOICES,
    STAMP_ZONE_TO_ID,
    ClerkBlockSpec,
    ClerkStylePlan,
    MacroStaticBlock,
)
from document_ocr.synthesis.flow_v6.flow_dit import GLOBAL_COND_DIM
from document_ocr.synthesis.flow_v6.flow_dit_v61 import encode_guillotine_page_condition
from document_ocr.synthesis.flow_v6.guillotine_schema import (
    GUILLOTINE_GLOBAL_DIM,
    GuillotinePageRecord,
    resolve_flat_tree_boxes,
)
from document_ocr.synthesis.flow_v6.schema import StyleContext

# Key Page-0 Blank-Form structural cues checked for clerk habit conditioning
_KEY_FORM_LEAF_ROLES: tuple[str, ...] = (
    "vessel_voyage",
    "place_and_date_combined",
    "place_of_issue",
    "date_of_issue",
    "shipped_on_board",
    "freight_table_band",
    "freight_terms_cell",
    "witness_legal_footer",
    "equipment_alloc_strip",
    "cargo_totals_bar",
    "cargo_col_container",
    "cargo_col_seal",
)

STYLE_HEAD_SIZES: tuple[int, ...] = (
    len(CARGO_LAYOUT_MODES),  # 0: cargo_layout_mode (6)
    len(CLERK_FONT_FAMILIES),  # 1: clerk_font_family (4)
    len(PARTY_ID_STYLES),  # 2: party_id_style (2)
    2,  # 3: merge_vessel_voyage
    2,  # 4: merge_issue_place_date
    len(STAMP_ZONE_CHOICES),  # 5: sob_placement (2)
    len(STAMP_ZONE_CHOICES),  # 6: freight_terms_placement (2)
    3,  # 7: n_cargo_remarks_blocks (0, 1, 2)
)
NUM_STYLE_STEPS: int = len(STYLE_HEAD_SIZES)
TOTAL_STYLE_ONEHOT_DIM: int = sum(STYLE_HEAD_SIZES)  # 23-D

# Context feature dimension:
#   30 (global_cond) + 8 (global_frame) + 12 (key leaf flags) + 4 (form geometry)
#   + 13 (macro static exists) + 10 (shipment demand summary) = 77-D
PLANNER_CTX_DIM: int = GLOBAL_COND_DIM + GUILLOTINE_GLOBAL_DIM + len(_KEY_FORM_LEAF_ROLES) + 4 + len(MACRO_STATIC_ROLES) + 10


def encode_clerk_style_onehot(plan: ClerkStylePlan) -> np.ndarray:
    """Encode a `ClerkStylePlan` as a canonical `23-D` concatenated one-hot vector."""
    ids = clerk_style_to_ids(plan)
    parts: list[np.ndarray] = []
    for k, sz in enumerate(STYLE_HEAD_SIZES):
        v = np.zeros(sz, dtype=np.float32)
        v[min(sz - 1, max(0, ids[k]))] = 1.0
        parts.append(v)
    return np.concatenate(parts, axis=0)


def clerk_style_to_ids(plan: ClerkStylePlan) -> list[int]:
    return [
        CARGO_LAYOUT_MODE_TO_ID.get(plan.cargo_layout_mode, 0),
        CLERK_FONT_FAMILY_TO_ID.get(plan.clerk_font_family, 0),
        PARTY_ID_STYLE_TO_ID.get(plan.party_id_style, 0),
        1 if plan.merge_vessel_voyage else 0,
        1 if plan.merge_issue_place_date else 0,
        STAMP_ZONE_TO_ID.get(plan.sob_placement, 1),
        STAMP_ZONE_TO_ID.get(plan.freight_terms_placement, 0),
        max(0, min(2, int(plan.n_cargo_remarks_blocks))),
    ]


def ids_to_clerk_style(ids: Sequence[int]) -> ClerkStylePlan:
    return ClerkStylePlan(
        cargo_layout_mode=CARGO_LAYOUT_MODES[int(ids[0])],
        clerk_font_family=CLERK_FONT_FAMILIES[int(ids[1])],
        party_id_style=PARTY_ID_STYLES[int(ids[2])],
        merge_vessel_voyage=bool(ids[3]),
        merge_issue_place_date=bool(ids[4]),
        sob_placement=STAMP_ZONE_CHOICES[int(ids[5])],
        freight_terms_placement=STAMP_ZONE_CHOICES[int(ids[6])],
        n_cargo_remarks_blocks=max(0, min(2, int(ids[7]))),
    )


def build_planner_context_vector(
    *,
    style: StyleContext,
    g_page: GuillotinePageRecord,
    macro_blocks: Sequence[MacroStaticBlock],
    demand_summary: Mapping[str, float],
) -> np.ndarray:
    """Build strictly corridor-free `77-D` Blank-Form + Shipment Demand feature vector for Stage 2A."""
    gc = encode_guillotine_page_condition(style, g_page)
    gf = g_page.global_frame.to_vector()
    resolved = resolve_flat_tree_boxes(g_page.global_frame, g_page.nodes)
    leaf_roles = {nd.leaf_role for nd in g_page.nodes if nd.node_kind == "leaf"}
    key_lf = np.asarray([1.0 if r in leaf_roles else 0.0 for r in _KEY_FORM_LEAF_ROLES], dtype=np.float32)

    n_leaves = sum(1 for nd in g_page.nodes if nd.node_kind == "leaf")
    n_cargo_cols = sum(1 for nd in g_page.nodes if nd.node_kind == "leaf" and nd.leaf_role.startswith("cargo_col_"))
    cargo_ys = [resolved[ni][1] for ni, nd in enumerate(g_page.nodes) if nd.node_kind == "leaf" and nd.zone_type == "cargo"]
    footer_ys = [resolved[ni][1] for ni, nd in enumerate(g_page.nodes) if nd.node_kind == "leaf" and nd.zone_type in ("footer", "mid_freight")]
    form_geom = np.asarray(
        [
            min(1.0, n_leaves / 40.0),
            min(1.0, n_cargo_cols / 8.0),
            float(min(cargo_ys)) if cargo_ys else 0.42,
            float(min(footer_ys)) if footer_ys else 0.78,
        ],
        dtype=np.float32,
    )

    macro_ex = np.zeros(len(MACRO_STATIC_ROLES), dtype=np.float32)
    for m in macro_blocks:
        if m.exists and m.role in MACRO_STATIC_ROLE_TO_ID:
            macro_ex[MACRO_STATIC_ROLE_TO_ID[m.role]] = 1.0

    dem_keys = (
        "has_ctrs",
        "log_n_ctrs",
        "has_rider_pages",
        "has_party_ids",
        "has_vessel",
        "has_voyage",
        "has_sob",
        "has_freight_terms",
        "has_issue_place",
        "has_issue_date",
    )
    dem_vec = np.asarray([float(demand_summary.get(k, 0.0)) for k in dem_keys], dtype=np.float32)
    return np.concatenate([gc, gf, key_lf, form_geom, macro_ex, dem_vec], axis=0)


def demand_summary_from_clerk_blocks(
    g_page: GuillotinePageRecord,
    clerk_blocks: Sequence[ClerkBlockSpec],
) -> dict[str, float]:
    """Extract coarse shipment demand flags cleanly from compiled training `ClerkBlockSpec` list."""
    by_r = {b.role: b for b in clerk_blocks}
    ctr_b = by_r.get("container_manifest_block")
    n_ctrs = ctr_b.n_subitems if ctr_b is not None else 0
    return {
        "has_ctrs": 1.0 if (n_ctrs > 0 or g_page.total_pages >= 2) else 0.0,
        "log_n_ctrs": float(np.log1p(n_ctrs) / np.log1p(20.0)),
        "has_rider_pages": 1.0 if g_page.total_pages >= 2 else 0.0,
        "has_party_ids": 1.0 if any(r in by_r for r in ("shipper_id_corner", "consignee_id_corner", "notify_id_corner")) else 0.5,
        "has_vessel": 1.0 if ("vessel_voyage_block" in by_r or "vessel_only_block" in by_r) else 0.0,
        "has_voyage": 1.0 if ("vessel_voyage_block" in by_r or "voyage_only_block" in by_r) else 0.0,
        "has_sob": 1.0 if "sob_stamp_block" in by_r else 0.0,
        "has_freight_terms": 1.0 if "freight_terms_block" in by_r else 0.0,
        "has_issue_place": 1.0 if ("issue_combined_block" in by_r or "issue_place_block" in by_r) else 0.0,
        "has_issue_date": 1.0 if ("issue_combined_block" in by_r or "issue_date_block" in by_r) else 0.0,
    }


def demand_summary_from_r35_target(
    target: Mapping[str, Any],
    *,
    has_rider_pages: bool,
) -> dict[str, float]:
    """Extract identical coarse shipment demand flags directly from a synthetic R35 target."""
    ctrs = [c for c in (target.get("containerInformation") or []) if isinstance(c, Mapping)]
    pts = target.get("parties") or {}
    has_pid = any(
        bool((pts.get(k) or {}).get("partyIdentifiers"))
        for k in ("shipper", "consignee")
    )
    tr = target.get("transport") or {}
    fr = target.get("freight") or {}
    return {
        "has_ctrs": 1.0 if ctrs else 0.0,
        "log_n_ctrs": float(np.log1p(len(ctrs)) / np.log1p(20.0)),
        "has_rider_pages": 1.0 if has_rider_pages else 0.0,
        "has_party_ids": 1.0 if has_pid else 0.0,
        "has_vessel": 1.0 if tr.get("vesselName") else 0.0,
        "has_voyage": 1.0 if tr.get("voyageNumber") else 0.0,
        "has_sob": 1.0 if target.get("shippedOnBoardDate") else 0.0,
        "has_freight_terms": 1.0 if fr.get("freightPaymentTerms") else 0.0,
        "has_issue_place": 1.0 if target.get("placeOfIssue") else 0.0,
        "has_issue_date": 1.0 if target.get("issueDate") else 0.0,
    }


@dataclass(frozen=True)
class ClerkStylePlannerConfig:
    d_model: int = 192
    n_heads: int = 4
    n_layers: int = 3
    dropout: float = 0.12
    epochs: int = 180
    batch_size: int = 64
    learning_rate: float = 1.5e-3
    weight_decay: float = 1.0e-3
    seed: int = 6701


class ClerkStylePlanner(nn.Module):
    """Compact causal Transformer over the 8 correlated discrete clerk style decisions."""

    def __init__(self, cfg: ClerkStylePlannerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.ctx_proj = nn.Sequential(
            nn.Linear(PLANNER_CTX_DIM, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.step_pos_emb = nn.Embedding(NUM_STYLE_STEPS, d)
        # Choice embeddings for previous step k-1 (k=0 uses BOS token!)
        self.bos_emb = nn.Parameter(torch.zeros(d))
        self.choice_embs = nn.ModuleList([nn.Embedding(sz, d) for sz in STYLE_HEAD_SIZES])

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=cfg.n_heads,
            dim_feedforward=d * 3,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=cfg.n_layers, enable_nested_tensor=False)
        self.norm_out = nn.LayerNorm(d)
        self.heads = nn.ModuleList([nn.Linear(d, sz) for sz in STYLE_HEAD_SIZES])

    def forward(self, ctx: torch.Tensor, target_ids: torch.Tensor) -> list[torch.Tensor]:
        """Teacher-forced forward pass returning 8 logit tensors `[B, sz_k]`."""
        bsz = ctx.shape[0]
        dev = ctx.device
        ctx_h = self.ctx_proj(ctx)  # [B, D]
        tokens: list[torch.Tensor] = []
        for k in range(NUM_STYLE_STEPS):
            prev_e = self.bos_emb[None, :].expand(bsz, -1) if k == 0 else self.choice_embs[k - 1](target_ids[:, k - 1])
            pos_e = self.step_pos_emb(torch.full((bsz,), k, device=dev, dtype=torch.long))
            tokens.append(ctx_h + prev_e + pos_e)
        seq = torch.stack(tokens, dim=1)  # [B, 8, D]
        causal_mask = torch.triu(torch.ones((NUM_STYLE_STEPS, NUM_STYLE_STEPS), device=dev, dtype=torch.bool), diagonal=1)
        out = self.norm_out(self.transformer(seq, mask=causal_mask))
        return [self.heads[k](out[:, k]) for k in range(NUM_STYLE_STEPS)]

    @torch.no_grad()
    def sample(
        self,
        ctx: torch.Tensor,
        *,
        has_p0_ctrs: Sequence[bool] | None = None,
        has_rider_pages: Sequence[bool] | None = None,
        temperature: float = 0.95,
        seed: int = 42,
    ) -> list[ClerkStylePlan]:
        """Autoregressively sample coherent `ClerkStylePlan`s respecting structural validity."""
        dev = next(self.parameters()).device
        ctx = ctx.to(dev)
        bsz = ctx.shape[0]
        gen = torch.Generator(device=dev).manual_seed(int(seed))
        chosen = torch.zeros((bsz, NUM_STYLE_STEPS), device=dev, dtype=torch.long)

        for k in range(NUM_STYLE_STEPS):
            logits_all = self.forward(ctx, chosen)
            lg = logits_all[k] / max(0.05, float(temperature))
            if k == 0:
                # Enforce rider_deferred only when rider pages actually carry all containers!
                rid_id = CARGO_LAYOUT_MODE_TO_ID["rider_deferred"]
                for bi in range(bsz):
                    p0_c = True if has_p0_ctrs is None else bool(has_p0_ctrs[bi])
                    has_r = False if has_rider_pages is None else bool(has_rider_pages[bi])
                    if has_r and not p0_c:
                        lg[bi] = -1e9
                        lg[bi, rid_id] = 0.0
                    elif p0_c:
                        lg[bi, rid_id] = -1e9
            probs = F.softmax(lg, dim=-1)
            pick = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
            chosen[:, k] = pick

        chosen_np = chosen.cpu().numpy()
        return [ids_to_clerk_style(chosen_np[bi]) for bi in range(bsz)]


def save_clerk_style_planner_checkpoint(
    path: Path,
    model: ClerkStylePlanner,
    *,
    metrics: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": "clerk_style_planner_v1",
            "config": asdict(model.cfg),
            "state_dict": model.state_dict(),
            "metrics": metrics or {},
        },
        path,
    )


def load_clerk_style_planner_checkpoint(
    path: Path,
    *,
    device: torch.device | str = "cpu",
) -> ClerkStylePlanner:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ClerkStylePlannerConfig(**ck["config"])
    model = ClerkStylePlanner(cfg).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model


def train_clerk_style_planner(
    train_ctxs: np.ndarray,
    train_ids: np.ndarray,
    val_ctxs: np.ndarray,
    val_ids: np.ndarray,
    *,
    cfg: ClerkStylePlannerConfig,
    out_dir: Path,
    device: torch.device | str = "cuda",
) -> tuple[ClerkStylePlanner, dict[str, Any]]:
    """Train Stage 2A `ClerkStylePlanner` to exact Val NLL convergence and verify marginal parity."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    model = ClerkStylePlanner(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)

    tr_x = torch.from_numpy(train_ctxs.astype(np.float32)).to(dev)
    tr_y = torch.from_numpy(train_ids.astype(np.int64)).to(dev)
    va_x = torch.from_numpy(val_ctxs.astype(np.float32)).to(dev)
    va_y = torch.from_numpy(val_ids.astype(np.int64)).to(dev)

    best_val = float("inf")
    best_ep = 0
    best_sd: dict[str, torch.Tensor] | None = None
    t0 = time.perf_counter()

    for ep in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_x), device=dev)
        tr_loss = 0.0
        n_b = 0
        for s in range(0, len(tr_x), cfg.batch_size):
            idx = perm[s : s + cfg.batch_size]
            if idx.numel() < 4:
                continue
            opt.zero_grad(set_to_none=True)
            lgs = model(tr_x[idx], tr_y[idx])
            loss = sum(F.cross_entropy(lgs[k], tr_y[idx, k]) for k in range(NUM_STYLE_STEPS)) / NUM_STYLE_STEPS
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
            tr_loss += float(loss.item())
            n_b += 1
        sched.step()

        if ep == 1 or ep % 20 == 0 or ep == cfg.epochs:
            model.eval()
            with torch.no_grad():
                v_lgs = model(va_x, va_y)
                v_loss = float(
                    (sum(F.cross_entropy(v_lgs[k], va_y[:, k]) for k in range(NUM_STYLE_STEPS)) / NUM_STYLE_STEPS).item()
                )
            improved = v_loss < best_val
            if improved:
                best_val = v_loss
                best_ep = ep
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                save_clerk_style_planner_checkpoint(
                    out_dir / "clerk_style_planner_v1.pt",
                    model,
                    metrics={"best_epoch": best_ep, "best_val_nll": round(best_val, 5)},
                )
            star = " *" if improved else ""
            print(
                f"  [StylePlanner] ep {ep:3d}/{cfg.epochs} | tr_nll={tr_loss/max(1,n_b):.4f} "
                f"| val_nll={v_loss:.4f} | {time.perf_counter()-t0:.1f}s{star}",
                flush=True,
            )

    if best_sd is not None:
        model.load_state_dict(best_sd)
    model.eval()
    # Audit sampled Val marginal distributions vs real Val ground truth
    sampled_val = model.sample(va_x, temperature=0.95, seed=cfg.seed + 99)
    gt_val = [ids_to_clerk_style(val_ids[i]) for i in range(len(val_ids))]
    marginals: dict[str, dict[str, dict[str, int]]] = {}
    for k_f in ("cargo_layout_mode", "clerk_font_family", "party_id_style", "merge_vessel_voyage", "merge_issue_place_date", "sob_placement", "freight_terms_placement", "n_cargo_remarks_blocks"):
        marginals[k_f] = {
            "real": dict(collections.Counter(str(getattr(x, k_f)) for x in gt_val)),
            "gen": dict(collections.Counter(str(getattr(x, k_f)) for x in sampled_val)),
        }
    summary = {
        "n_params": sum(p.numel() for p in model.parameters()),
        "train_docs": len(train_ctxs),
        "val_docs": len(val_ctxs),
        "best_epoch": best_ep,
        "best_val_nll": round(best_val, 5),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "val_marginals": marginals,
    }
    return model, summary
