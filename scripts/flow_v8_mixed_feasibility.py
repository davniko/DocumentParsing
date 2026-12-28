"""Small CPU trial of simultaneous DSL unmasking and continuous tree allocations.

Every body token owns a scalar in a fixed ambient space, including CLOSE. Endpoint
values are zero on CLOSE and root. Parent and sibling IDs are never model inputs.
Only designated fronts participate. Geometry comparisons condition on the true
tree and use a unit page to isolate the allocation problem.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import resource
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from document_ocr.synthesis.flow_v8 import grammar as g
from document_ocr.synthesis.flow_v8.compiler import load_compiled_v8_split
from document_ocr.synthesis.flow_v8.tree_codec import (
    canonicalize_tree,
    flatten_tree_unbounded,
)

# Use the same 24 integration intervals as the geometry development protocol.
INTERVALS = 24
BATCH = 16
WIDTH = 64
DEPTH = 3
STEPS = 2400
MASK = g.VOCAB_SIZE
UNIT = (0.0, 0.0, 1.0, 1.0)
EVENTS = (g.OPEN_V_ID, g.OPEN_H_ID, g.CLOSE_ID, g.SPACER_ID, *g.LEAF_KNOWN_IDS)
SYMBOL = {token: i for i, token in enumerate(EVENTS)}
RANDOM, PREFIX, KNOWN = range(3)


@dataclass
class Panel:
    header: torch.Tensor
    ids: torch.Tensor
    target: torch.Tensor
    weights: np.ndarray

    def batch(self, indices):
        ids = self.ids[indices]
        width = int((ids != g.PAD_ID).sum(1).max())
        return self.header[indices], ids[:, :width], self.target[indices, :width]


def pack(rows) -> Panel:
    encoded = [g.encode_record_to_tokens(r) for r in rows]
    if not encoded or max(map(len, encoded)) > g.MAX_SEQ_LEN:
        raise ValueError("Empty split or overlength sequence")
    width = max(map(len, encoded)) - g.HEADER_LEN - 1
    ids = torch.full((len(rows), width), g.PAD_ID)
    target = torch.zeros_like(ids, dtype=torch.float)
    for i, (row, tokens) in enumerate(zip(rows, encoded, strict=True)):
        body = torch.tensor(tokens[g.HEADER_LEN : -1])
        ids[i, : len(body)] = body
        flat = flatten_tree_unbounded(canonicalize_tree(row.tree))
        slots = torch.nonzero(body != g.CLOSE_ID).flatten()
        if len(slots) != len(flat.node_kind) or not np.isfinite(flat.node_clr_logit).all():
            raise ValueError("Incompatible joint projection")
        target[i, slots] = torch.from_numpy(flat.node_clr_logit)
    weights = np.array([r.cluster_sampling_weight for r in rows], dtype=float)
    if not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Invalid training weights")
    return Panel(
        torch.tensor([t[: g.HEADER_LEN] for t in encoded]), ids, target, weights / weights.sum()
    )


def allocate(topo, body, values):
    """Pull endpoint scalars into sibling groups only once the final tree is known."""
    slots = np.asarray(body) != g.CLOSE_ID
    values = np.asarray(values, dtype=float)
    if slots.shape != values.shape or not np.isfinite(values).all():
        raise ValueError("Invalid token-aligned scalar stream")
    scores = values[slots]
    if len(scores) != len(flatten_tree_unbounded(topo.tree).node_kind):
        raise ValueError("Tree and endpoint disagree")
    cursor = 0

    def visit(node):
        nonlocal cursor
        cursor += 1
        if not node.children:
            return node
        children, weights = [], []
        for child in node.children:
            weights.append(scores[cursor])
            children.append(visit(child))
        probs = np.exp(weights - np.max(weights))
        return replace(node, children=tuple(children), ratios=tuple(probs / probs.sum()))

    return visit(topo.tree)


class Mixed(nn.Module):
    """Predict per-slot conditional event probabilities and continuous velocity."""

    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(g.VOCAB_SIZE + 1, WIDTH)
        self.pos = nn.Embedding(g.MAX_SEQ_LEN, WIDTH)
        self.end = nn.Embedding(g.MAX_SEQ_LEN, WIDTH)
        self.route = nn.Embedding(3, WIDTH)
        self.inputs = nn.Linear(2, WIDTH)
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    WIDTH,
                    4,
                    2 * WIDTH,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(DEPTH)
            ]
        )
        self.norm = nn.LayerNorm(WIDTH)
        self.head = nn.Linear(WIDTH, len(EVENTS) + 1)
        for emb in (self.token, self.pos, self.end, self.route):
            nn.init.normal_(emb.weight, std=WIDTH**-0.5)

    def forward(self, header, ids, state, t, route):
        live = ids != g.PAD_ID
        pos = torch.arange(ids.size(1))[None, :]
        condition = self.token(header[:, 1:]).sum(1) + self.route(route)
        x = (
            self.token(ids)
            + self.pos(pos)
            + self.end((live.sum(1, keepdim=True) - pos).clamp_min(0))
        )
        x = (
            x
            + condition[:, None, :]
            + self.inputs(torch.stack((state, t.expand_as(state)), dim=-1))
        )
        for block in self.blocks:
            x = block(x, src_key_padding_mask=~live)
        prediction = self.head(self.norm(x))
        return prediction[:, :, :-1], prediction[:, :, -1]


def event_loss(logits, ids, score):
    """Unknown occupied regions specify a leaf, with no business-class target."""
    select = torch.tensor([SYMBOL.get(i, -1) for i in range(g.VOCAB_SIZE)])[ids]
    known = score & (ids != g.LEAF_UNK_ID)
    point = F.cross_entropy(logits[known], select[known], reduction="sum")
    marginal = logits[score & (ids == g.LEAF_UNK_ID)]
    unknown = marginal.logsumexp(-1) - marginal[:, SYMBOL[g.LEAF_KNOWN_IDS[0]] :].logsumexp(-1)
    return (point + unknown.sum()) / score.sum().clamp_min(1)


def losses(model, batch, geometry_only, generator):
    header, ids, goal = batch
    live = ids != g.PAD_ID
    lengths = live.sum(1, keepdim=True)
    pos = torch.arange(ids.size(1))[None, :]
    # Two distinct absorbing paths plus pure conditional geometry, equal exposure.
    route = torch.randint(3, (len(ids),), generator=generator)
    if geometry_only:
        route.fill_(KNOWN)
    step = torch.randint(INTERVALS, (len(ids), 1), generator=generator)
    t = step.float() / INTERVALS
    random_hidden = torch.rand(ids.shape, generator=generator) >= t
    prefix_hidden = pos >= lengths * step // INTERVALS
    prefix_next = pos < lengths * (step + 1) // INTERVALS
    hidden = torch.where(route[:, None] == RANDOM, random_hidden, prefix_hidden)
    hidden &= live & (route[:, None] != KNOWN)
    score = hidden & ((route[:, None] == RANDOM) | prefix_next)
    z = torch.randn(goal.shape, generator=generator)
    logits, v = model(header, ids.masked_fill(hidden, MASK), torch.lerp(z, goal, t), t, route)
    velocity = (v[live] - (goal - z)[live]).square().mean()
    return velocity, event_loss(logits, ids, score)


def fit(train, seed, arm, output):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed + 7)
    model = Mixed()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95))
    indices = np.random.default_rng(seed).choice(len(train.ids), (STEPS, BATCH), p=train.weights)
    start = time.perf_counter()
    for step, ix in enumerate(indices, 1):
        optimizer.zero_grad(set_to_none=True)
        warmup = STEPS // 20
        progress = max(0, step - warmup) / (STEPS - warmup)
        optimizer.param_groups[0]["lr"] = (
            3e-4 * min(step / warmup, 1.0) * (0.55 + 0.45 * math.cos(math.pi * progress))
        )
        velocity, discrete = losses(model, train.batch(ix), arm == "geometry", gen)
        loss = velocity + discrete
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % 200 == 0:
            print(
                arm,
                seed,
                step,
                float(velocity.detach()),
                float(discrete.detach()),
                time.perf_counter() - start,
                flush=True,
            )
    summary = dict(
        arm=arm,
        seed=seed,
        steps=STEPS,
        draws=STEPS * BATCH,
        pages=len(np.unique(indices)),
        index_sha=hashlib.sha256(indices.tobytes()).hexdigest(),
        seconds=time.perf_counter() - start,
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        parameters=sum(p.numel() for p in model.parameters()),
    )
    with (output / f"{arm}-{seed}.pt").open("xb") as stream:
        torch.save(dict(model=model.state_dict(), summary=summary), stream)
    (output / f"{arm}-{seed}.json").write_text(json.dumps(summary, indent=2) + "\n")


def covers(dataset, split):
    return [r for r in load_compiled_v8_split(dataset, split) if r.staged_role == "F"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    train = pack(covers(args.dataset, "train"))
    for seed in (41, 42, 43):
        for arm in ("mixed", "geometry"):
            fit(train, seed, arm, args.output)


if __name__ == "__main__":
    main()
