"""Stage 1 Mode A: Compact Multi-Page Causal `TreeTopologyLM` (PyTorch 2.13 SDPA-safe).

Trained across all 4 page roles (`cover_bl`, `continuation_rider`, `hybrid_rider`, `legal_terms`)
using visual-template cluster balancing, structural likelihood for unnamed leaves and
count evidence distinct from the shape used for teacher forcing.
Uses native `F.scaled_dot_product_attention(..., is_causal=True)` blocks (100% immune to
PyTorch 2.13's `nn.TransformerEncoderLayer` eval+no_grad NaN bug).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from document_ocr.synthesis.flow_v8.grammar import (
    CCOL_TOKEN_IDS,
    CCOL_UNK_ID,
    EOS_ID,
    FCOL_TOKEN_IDS,
    FCOL_UNK_ID,
    LEAF_KNOWN_IDS,
    LEAF_UNK_ID,
    MAX_SEQ_LEN,
    PAD_ID,
    PREFIX_LEN,
    VOCAB_SIZE,
    CanonicalTreeSyntaxFSM,
    DecodedTopology,
    build_conditioning_prefix,
    decode_tokens_to_topology,
    encode_conditioned_record,
    resolve_record_conditions,
    validate_generated_topology,
)
from document_ocr.synthesis.flow_v8.schema import CompiledPageRecord


@dataclass(frozen=True, slots=True)
class TreeTopologyLMConfig:
    """Hyperparameter contract for `TreeTopologyLM` (~4.8M params)."""

    vocab_size: int = VOCAB_SIZE
    max_seq_len: int = MAX_SEQ_LEN
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    d_ff: int = 1024
    dropout: float = 0.12
    lr: float = 4e-4
    weight_decay: float = 0.02
    batch_size: int = 64
    max_steps: int = 3200
    eval_every: int = 100
    patience_evals: int = 8
    label_smoothing: float = 0.02
    seed: int = 20261224


class CausalTransformerBlock(nn.Module):
    """Pre-norm causal attention block using native PyTorch SDPA (PyTorch 2.13 safe)."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = dropout
        self.resid_drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        drop_p = self.attn_drop if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=drop_p)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.resid_drop(self.proj(attn_out))
        return x + self.ffn(self.norm2(x))


class TreeTopologyLM(nn.Module):
    """Compact causal Transformer modeling canonical multi-page Guillotine topologies."""

    def __init__(self, cfg: TreeTopologyLMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=PAD_ID)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.emb_drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(
            [
                CausalTransformerBlock(cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.dropout)
                for _ in range(cfg.n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # Tied input/output embeddings

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.tok_emb.weight[PAD_ID].zero_()
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
        for mod in self.modules():
            if isinstance(mod, nn.Linear) and mod is not self.lm_head:
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return next-token logits `[B, T, V]` for `input_ids` `[B, T]`."""
        _bsz, seq_len = input_ids.shape
        if seq_len > self.cfg.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds model max_seq_len {self.cfg.max_seq_len}"
            )
        pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.emb_drop(self.tok_emb(input_ids) + self.pos_emb(pos))
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.final_norm(x))

    def compute_masked_loss(
        self,
        seq_ids: torch.Tensor,
        *,
        count_constraints: torch.Tensor,
        label_smoothing: float = 0.0,
    ) -> torch.Tensor:
        """Score each observed token or censored count event exactly once."""
        return topology_loss(
            self(seq_ids[:, :-1]),
            seq_ids[:, 1:],
            count_constraints,
            label_smoothing=label_smoothing,
        )


def topology_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    count_constraints: torch.Tensor,
    *,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    """Compute NLL per observed event, including censored counts and unnamed leaves."""
    total, events = _topology_terms(logits, targets, count_constraints, label_smoothing)
    return total / events


def _topology_terms(
    logits: torch.Tensor,
    targets: torch.Tensor,
    count_constraints: torch.Tensor,
    label_smoothing: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Full-vocabulary likelihood, marginalizing the suffix of each censored table.

    The same prefix count can occur as an exact observation, a tentative input shape
    or a lower bound. Only explicit count evidence distinguishes these three cases.
    """
    if count_constraints.shape != (len(targets), 2) or targets.shape != logits.shape[:-1]:
        raise ValueError("Expected two count constraints per page and one target per logit")
    ignore = (
        (targets == PAD_ID)
        | (targets == CCOL_UNK_ID)
        | (targets == FCOL_UNK_ID)
        | (targets == LEAF_UNK_ID)
    )
    start = PREFIX_LEN - 1
    ignore[:, :start] = True
    ignore[:, start : start + 2] |= count_constraints != 0
    point = F.cross_entropy(
        logits.flatten(0, 1),
        targets.masked_fill(ignore, -100).flatten(),
        ignore_index=-100,
        label_smoothing=label_smoothing,
        reduction="sum",
    )
    # Each count vocabulary is a contiguous range in increasing order, then UNK.
    header = logits[:, start : start + 2].float()
    support = torch.stack(
        (
            header[:, 0, CCOL_TOKEN_IDS[0] : CCOL_UNK_ID],
            header[:, 1, FCOL_TOKEN_IDS[0] : FCOL_UNK_ID],
        ),
        dim=1,
    )
    lower = count_constraints.unsqueeze(-1)
    below = torch.arange(support.size(-1), device=header.device) < lower
    log_mass = torch.logsumexp(support.masked_fill(below, -torch.inf), dim=-1)
    censored = count_constraints > 0
    event_nll = (torch.logsumexp(header, dim=-1) - log_mass).masked_fill(~censored, 0)
    # An occupied leaf with a disputed identity still teaches the grammar.
    # Marginalize over all deployable roles, never reward emitting UNK itself.
    occupied = targets == LEAF_UNK_ID
    occupied[:, : start + 2] = False
    role_mass = torch.logsumexp(logits[..., LEAF_KNOWN_IDS[0] : LEAF_UNK_ID], dim=-1)
    occupied_nll = (torch.logsumexp(logits, dim=-1) - role_mass).masked_fill(~occupied, 0)
    n_terms = (~ignore).sum() + censored.sum() + occupied.sum()
    return point + event_nll.sum() + occupied_nll.sum(), n_terms


@torch.no_grad()
def _validation_nll(
    model: TreeTopologyLM, tokens: torch.Tensor, constraints: torch.Tensor, batch_size: int
) -> float:
    """Aggregate over observed events, independent of how pages are batched."""
    numerator = tokens.new_zeros((), dtype=torch.float64)
    denominator = tokens.new_zeros(())
    for start in range(0, len(tokens), batch_size):
        batch = tokens[start : start + batch_size]
        total, events = _topology_terms(
            model(batch[:, :-1]), batch[:, 1:], constraints[start : start + len(batch)], 0.0
        )
        numerator.add_(total)
        denominator.add_(events)
    result = float((numerator / denominator).item())
    if not math.isfinite(result):
        raise ValueError("Topology validation requires finite likelihood and observed events")
    return result


@dataclass(frozen=True, slots=True)
class TopologyTensors:
    tokens: torch.Tensor
    count_constraints: torch.Tensor
    sampling_probs: np.ndarray


def prepare_topology_tensors(
    records: Sequence[CompiledPageRecord],
    *,
    max_seq_len: int = MAX_SEQ_LEN,
) -> TopologyTensors:
    """Keep structural controls and count labels together through minibatch sampling."""
    tokens = np.full((len(records), max_seq_len), PAD_ID, dtype=np.int64)
    constraints = np.empty((len(records), 2), dtype=np.int64)
    longest = 0
    weights = np.empty(len(records), dtype=np.float64)
    for i, rec in enumerate(records):
        controls = resolve_record_conditions(rec)
        toks = encode_conditioned_record(rec, controls)
        if len(toks) > max_seq_len:
            raise ValueError(
                f"Encoded record {rec.page_key} length {len(toks)} > max_seq_len {max_seq_len}"
            )
        longest = max(longest, len(toks))
        tokens[i, : len(toks)] = toks
        constraints[i] = (controls.cargo.constraint, controls.freight.constraint)
        weights[i] = rec.cluster_sampling_weight
    if not len(records) or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Topology training requires records with finite positive weights")
    # Never run attention on columns that are padding for the entire split.
    return TopologyTensors(
        torch.from_numpy(tokens[:, :longest].copy()),
        torch.from_numpy(constraints),
        weights / weights.sum(),
    )


def train_tree_topology_lm(
    train_records: Sequence[CompiledPageRecord],
    val_records: Sequence[CompiledPageRecord],
    cfg: TreeTopologyLMConfig,
    *,
    device: torch.device | str = "cuda",
    checkpoint_path: Path | None = None,
) -> tuple[TreeTopologyLM, dict[str, Any]]:
    """Train `TreeTopologyLM` with cluster-balanced sampling and early stopping on unseen val."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = torch.device(device)

    train = prepare_topology_tensors(train_records, max_seq_len=cfg.max_seq_len)
    valid = prepare_topology_tensors(val_records, max_seq_len=cfg.max_seq_len)
    train_seqs = train.tokens.to(dev)
    train_constraints = train.count_constraints.to(dev)
    val_seqs = valid.tokens.to(dev)
    val_constraints = valid.count_constraints.to(dev)

    model = TreeTopologyLM(cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95)
    )

    def _lr_lambda(step: int) -> float:
        warmup = min(150, max(20, cfg.max_steps // 15))
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, cfg.max_steps - warmup)
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    rng = np.random.default_rng(cfg.seed)
    best_val_loss = float("inf")
    best_step = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    history: list[dict[str, float]] = []

    n_train = len(train_records)
    for step in range(1, cfg.max_steps + 1):
        model.train()
        batch_idx = rng.choice(n_train, size=cfg.batch_size, replace=True, p=train.sampling_probs)
        idx = torch.from_numpy(batch_idx).to(dev)
        batch = train_seqs[idx]

        optimizer.zero_grad(set_to_none=True)
        loss = model.compute_masked_loss(
            batch, count_constraints=train_constraints[idx], label_smoothing=cfg.label_smoothing
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite training loss at step {step}: {float(loss.item())}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % cfg.eval_every == 0 or step == cfg.max_steps:
            model.eval()
            val_loss = _validation_nll(model, val_seqs, val_constraints, cfg.batch_size)

            history.append(
                {
                    "step": float(step),
                    "train_loss": round(float(loss.item()), 5),
                    "val_loss": round(val_loss, 5),
                    "lr": round(float(scheduler.get_last_lr()[0]), 7),
                }
            )
            if val_loss < best_val_loss - 1e-4:
                best_val_loss = val_loss
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= cfg.patience_evals:
                    break

    if best_state is None:
        raise RuntimeError("Training completed without capturing a valid checkpoint")
    model.load_state_dict(best_state)
    model.eval()

    summary: dict[str, Any] = {
        "n_params": n_params,
        "n_train_records": len(train_records),
        "n_val_records": len(val_records),
        "best_step": best_step,
        "best_val_nll": round(best_val_loss, 5),
        "best_val_ppl": round(math.exp(min(20.0, best_val_loss)), 4),
        "stopped_step": int(history[-1]["step"]) if history else 0,
        "history": history,
        "config": asdict(cfg),
    }

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"model_state": best_state, "config": asdict(cfg), "summary": summary}, checkpoint_path
        )

    return model, summary


def load_tree_topology_lm(
    checkpoint_path: Path,
    *,
    device: torch.device | str = "cuda",
) -> tuple[TreeTopologyLM, dict[str, Any]]:
    """Load a saved `TreeTopologyLM` checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = TreeTopologyLMConfig(**ckpt["config"])
    model = TreeTopologyLM(cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt.get("summary", {})


@dataclass(frozen=True, slots=True)
class SampledTopologyResult:
    """Explicitly accounted sample result from `sample_topology_lm`."""

    topology: DecodedTopology
    tokens: tuple[int, ...]
    attempts_used: int
    first_try_valid: bool


@torch.no_grad()
def sample_topology_lm(
    model: TreeTopologyLM,
    *,
    page_role: str,
    form_style: str | None,
    has_freight_grid: bool | None,
    density_bucket: str = "medium",
    temperature: float = 0.85,
    top_p: float = 0.92,
    max_attempts: int = 8,
    seed: int | None = None,
    observe_draw: Callable[[int, DecodedTopology | None, list[str]], None] | None = None,
) -> SampledTopologyResult:
    """Report each completed draw before retrying or returning its validated topology."""
    model.eval()
    device = next(model.parameters()).device
    gen = torch.Generator(device=device)
    if seed is not None:
        gen.manual_seed(seed)

    prefix = build_conditioning_prefix(page_role, form_style, has_freight_grid, density_bucket)
    last_errors: list[str] = []

    for attempt in range(1, max_attempts + 1):
        fsm = CanonicalTreeSyntaxFSM(
            page_role=page_role,
            has_freight_grid=has_freight_grid,
            max_seq_len=model.cfg.max_seq_len,
            enforce_generation_policy=True,
        )
        seq: list[int] = []
        for tid in prefix:
            fsm.step_token(tid)
            seq.append(tid)

        while len(seq) < model.cfg.max_seq_len:
            inp = torch.tensor([seq], dtype=torch.long, device=device)
            logits = model(inp)[0, -1]
            allowed = fsm.allowed_next_tokens()
            allowed_t = torch.tensor(allowed, dtype=torch.long, device=device)
            sub_logits = logits.index_select(0, allowed_t) / max(1e-4, temperature)

            if len(allowed) == 1:
                next_tok = allowed[0]
            else:
                probs = F.softmax(sub_logits, dim=-1)
                # Top-p nucleus filtering
                sorted_p, sorted_idx = torch.sort(probs, descending=True)
                cum_p = torch.cumsum(sorted_p, dim=-1)
                keep = cum_p - sorted_p <= top_p
                keep[0] = True
                filt_p = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
                filt_p = filt_p / filt_p.sum().clamp(min=1e-9)
                draw_i = int(torch.multinomial(filt_p, num_samples=1, generator=gen).item())
                next_tok = allowed[int(sorted_idx[draw_i].item())]

            fsm.step_token(next_tok)
            seq.append(next_tok)
            if next_tok == EOS_ID:
                break

        try:
            topo = decode_tokens_to_topology(seq)
        except ValueError as exc:
            last_errors = [f"parse_error:{exc}"]
            if observe_draw is not None:
                observe_draw(attempt, None, last_errors)
            continue

        ok, errs = validate_generated_topology(
            topo,
            expected_page_role=page_role,
            expected_has_freight_grid=has_freight_grid,
        )
        if observe_draw is not None:
            observe_draw(attempt, topo, errs)
        if ok:
            return SampledTopologyResult(
                topology=topo,
                tokens=tuple(seq),
                attempts_used=attempt,
                first_try_valid=(attempt == 1),
            )
        last_errors = errs

    raise RuntimeError(
        f"TreeTopologyLM failed to sample a valid {page_role} topology in {max_attempts} "
        f"attempts; last_errors={last_errors}"
    )


__all__ = [
    "CausalTransformerBlock",
    "SampledTopologyResult",
    "TopologyTensors",
    "TreeTopologyLM",
    "TreeTopologyLMConfig",
    "load_tree_topology_lm",
    "prepare_topology_tensors",
    "sample_topology_lm",
    "topology_loss",
    "train_tree_topology_lm",
]
