"""Matched topology experiment. Neither the release nor the generation policy is changed.

Fit direct and count-conditioned LMs with matched initial states, batches and dropout.
The budget is side information, never a hard decoding constraint. In particular crossing
zero is observable, and classifiers are free to finish too early or too late.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from document_ocr.synthesis.flow_v8 import grammar as g
from document_ocr.synthesis.flow_v8.compiler import load_compiled_v8_split
from document_ocr.synthesis.flow_v8.packets import _REQUIRED_COMPARTMENTS
from document_ocr.synthesis.flow_v8.topo_lm import (
    TopologyTensors,
    TreeTopologyLM,
    TreeTopologyLMConfig,
    _topology_terms,
    prepare_topology_tensors,
    topology_loss,
)


def is_field(ids: torch.Tensor) -> torch.Tensor:
    """The occupied-unknown leaf is real space. Splits and spacers consume no fields."""
    return (ids >= g.LEAF_KNOWN_IDS[0]) & (ids <= g.LEAF_UNK_ID)


def depth_delta(ids: torch.Tensor) -> torch.Tensor:
    """Signed change in the grammar stack after consuming each token."""
    return ((ids == g.OPEN_H_ID) | (ids == g.OPEN_V_ID)).long() - (ids == g.CLOSE_ID).long()


class CoverOwners(nn.Module):
    """Which requested owner names have not been seen yet in this prefix?

    An unknown identity does not certify *any* owner. The feature encodes what
    has been named, without making a claim about the roles of unknown fields.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.roles = (*_REQUIRED_COMPARTMENTS, "freight_charges")
        # Two observed controls followed by one occurrence counter per named owner.
        events = torch.zeros(g.VOCAB_SIZE, 2 + len(self.roles), dtype=torch.int32)
        events[g.TOKEN_TO_ID["PR:cover_bl"], 0] = 1
        events[g.TOKEN_TO_ID["FRGRID:1"], 1] = 1
        for i, role in enumerate(self.roles, start=2):
            events[g.TOKEN_TO_ID[f"LEAF:{role}"], i] = 1
        self.register_buffer("events", events, persistent=False)
        grid_only = torch.tensor([role == "freight_charges" for role in self.roles])
        self.register_buffer("grid_only", grid_only, persistent=False)
        # Identical logits to the depth control before the first optimizer update.
        self.projection = nn.Linear(len(self.roles), d_model, bias=False)
        nn.init.zeros_(self.projection.weight)

    def pending(self, seen: torch.Tensor) -> torch.Tensor:
        cover = seen[..., :1] > 0
        requested = (seen[..., 1:2] > 0) | ~self.grid_only
        return cover & requested & (seen[..., 2:] == 0)

    def forward(self, seen: torch.Tensor) -> torch.Tensor:
        return self.projection(self.pending(seen).to(self.projection.weight.dtype))


class BudgetLM(TreeTopologyLM):
    """Expose the count and causal remaining count through two trainable embeddings."""

    def __init__(
        self, cfg: TreeTopologyLMConfig, *, stack_depth: bool = False, owners: bool = False
    ):
        super().__init__(cfg)
        self.total = nn.Embedding(cfg.max_seq_len + 1, cfg.d_model)
        self.remaining = nn.Embedding(cfg.max_seq_len + 1, cfg.d_model)
        for emb in (self.total, self.remaining):
            nn.init.normal_(emb.weight, mean=0.0, std=0.02)
        self.depth = None
        if stack_depth:
            self.depth = nn.Embedding(g.MAX_TREE_DEPTH + 1, cfg.d_model)
            nn.init.normal_(self.depth.weight, mean=0.0, std=0.02)
        self.owners = CoverOwners(cfg.d_model) if owners else None

    def budget(self, total: torch.Tensor, used: torch.Tensor) -> torch.Tensor:
        # Saturate at zero outside the teacher-forced support. Decoding can overshoot.
        return self.total(total) + self.remaining((total - used).clamp(min=0))

    def forward(self, input_ids: torch.Tensor, total: torch.Tensor) -> torch.Tensor:
        if total.shape != (len(input_ids), 1):
            raise ValueError("An explicit field count is required for every example")
        pos = torch.arange(input_ids.size(1), device=input_ids.device)[None, :]
        used = is_field(input_ids).long().cumsum(1)
        x = self.tok_emb(input_ids) + self.pos_emb(pos) + self.budget(total, used)
        if self.depth is not None:
            x = x + self.depth(depth_delta(input_ids).cumsum(1))
        if self.owners is not None:
            x = x + self.owners(self.owners.events[input_ids].cumsum(1, dtype=torch.int32))
        x = self.emb_drop(x)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.final_norm(x))


def make_model(cfg: TreeTopologyLMConfig, arm: str) -> TreeTopologyLM:
    if arm == "direct":
        return TreeTopologyLM(cfg)
    if arm in ("count", "depth", "owners"):
        return BudgetLM(cfg, stack_depth=arm != "count", owners=arm == "owners")
    raise ValueError(f"Unknown topology arm {arm}")


def logits(model: TreeTopologyLM, seq: torch.Tensor) -> torch.Tensor:
    # Feed the exact count only in supervised training and oracle diagnostics.
    if isinstance(model, BudgetLM):
        return model(seq[:, :-1], is_field(seq).sum(1, keepdim=True))
    return model(seq[:, :-1])


@dataclass
class Validation:
    event_nll: float
    page_nll: float
    front_nll: float


@torch.inference_mode()
def evaluate(model, tensors, fronts):
    """Use one measured logit set for event, page and front reductions."""
    model.eval()
    seq = tensors.tokens
    pred = torch.cat([logits(model, b) for b in seq.split(model.cfg.batch_size)]).cpu()
    labels = seq[:, 1:].cpu()
    counts = tensors.count_constraints.cpu()
    terms = np.array(
        [
            [float(v) for v in _topology_terms(p[None], y[None], c[None], 0.0)]
            for p, y, c in zip(pred, labels, counts, strict=True)
        ]
    )
    if not np.isfinite(terms).all() or not (terms[:, 1] > 0).all():
        raise ValueError("Invalid NLL terms")
    n, d = terms.T
    return Validation(
        float(n.sum() / d.sum()), float((n / d).mean()), float(n[fronts].sum() / d[fronts].sum())
    )


def move(records):
    tensors = prepare_topology_tensors(records)
    return TopologyTensors(
        tensors.tokens.cuda(), tensors.count_constraints.cuda(), tensors.sampling_probs
    )


def fit(train, valid, fronts, seed, arm, out):
    """Match the production warmup, decay, smoothing, stop and checkpoint metric."""
    cfg = TreeTopologyLMConfig(seed=seed)
    torch.manual_seed(seed)
    net = make_model(cfg, arm).cuda()
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95), fused=True
    )
    rng = np.random.default_rng(seed)
    batch = rng.choice(len(train.tokens), (cfg.max_steps, cfg.batch_size), p=train.sampling_probs)
    idx = torch.tensor(batch, device="cuda")
    lengths = (train.tokens != g.PAD_ID).sum(1).cpu().numpy()[batch].max(axis=1)
    warmup = min(150, max(20, cfg.max_steps // 15))
    best = math.inf
    step_best = 0
    history = []
    torch.cuda.reset_peak_memory_stats()
    total_s = 0.0
    torch.cuda.synchronize()
    begin = time.perf_counter()
    for i in range(cfg.max_steps):
        net.train()
        progress = (i - warmup) / (cfg.max_steps - warmup)
        scale = (
            (i + 1) / warmup
            if i < warmup
            else 0.08 + 0.92 * 0.5 * (1 + math.cos(math.pi * progress))
        )
        optimizer.param_groups[0]["lr"] = cfg.lr * scale
        optimizer.zero_grad(set_to_none=True)
        seq = train.tokens[idx[i], : int(lengths[i])]
        loss = topology_loss(
            logits(net, seq),
            seq[:, 1:],
            train.count_constraints[idx[i]],
            label_smoothing=cfg.label_smoothing,
        )
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        step = i + 1
        if step % cfg.eval_every:
            continue
        torch.cuda.synchronize()
        total_s += time.perf_counter() - begin
        stats = evaluate(net, valid, fronts)
        history.append(dict(step=step, train_s=total_s, loss=float(loss.detach()), **asdict(stats)))
        print(arm, seed, history[-1], flush=True)
        state = dict(model_state=net.state_dict(), config=asdict(cfg), arm=arm, step=step)
        if arm != "owners" and stats.event_nll < best - 1e-4:
            best, step_best = stats.event_nll, step
            torch.save(state, out / f"{arm}-{seed}.pt")
        if step == 1200:
            torch.save(state, out / f"{arm}-{seed}-1200.pt")
            if arm == "owners":
                # This follow-up compares a single fixed horizon without model selection.
                step_best = step
                break
        if arm != "owners" and step - step_best >= cfg.eval_every * cfg.patience_evals:
            break
        torch.cuda.synchronize()
        begin = time.perf_counter()
    return dict(
        seed=seed,
        arm=arm,
        step=step_best,
        history=history,
        max_cuda_bytes=torch.cuda.max_memory_allocated(),
        sample_sha256=hashlib.sha256(batch.tobytes()).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
    parser.add_argument(
        "--arms",
        choices=("count", "direct", "depth", "owners"),
        nargs="+",
        default=["direct", "count"],
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.arms)) != len(args.arms):
        parser.error("Each seed and arm must occur only once")
    for seed in args.seeds:
        for arm in args.arms:
            for suffix in (".json", ".pt", "-1200.pt"):
                path = args.out / f"{arm}-{seed}{suffix}"
                if path.exists():
                    raise FileExistsError(path)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    # Shared 4090, keep the geometry experiment's memory reservation separate.
    torch.cuda.set_per_process_memory_fraction(0.15)
    train = move(load_compiled_v8_split(args.dataset, "train"))
    val = load_compiled_v8_split(args.dataset, "val")
    valid = move(val)
    fronts = np.array([v.staged_role == "F" for v in val])
    for seed in args.seeds:
        for arm in args.arms:
            path = args.out / f"{arm}-{seed}.json"
            summary = fit(train, valid, fronts, seed, arm, args.out)
            summary["dataset_sha256"] = hashlib.sha256(
                (args.dataset / "manifest.json").read_bytes()
            ).hexdigest()
            path.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
