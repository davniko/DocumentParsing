"""Paired Stage C experiment sharing a transformer between grammar and tree flow.

Use a separate, new output directory per experiment. No production checkpoint is loaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from document_ocr.synthesis.flow_v8.compiler import load_compiled_v8_split
from document_ocr.synthesis.flow_v8.flow_model import (
    SubtreeFlowDiTConfig,
    SubtreeGuillotineFlowDiT,
    compute_flow_v8_losses,
)
from document_ocr.synthesis.flow_v8.topo_lm import (
    TreeTopologyLM,
    TreeTopologyLMConfig,
    _validation_nll,
    prepare_topology_tensors,
)
from document_ocr.synthesis.flow_v8.trainer import (
    evaluate_model_on_val_dataset,
    pack_records_to_gpu_dataset,
)

# Match the earlier reduced-width pilot, including its batch, optimizer and warm-up.
PILOT = dict(n_layers=4, d_model=128, n_heads=4, d_ff=512)
BATCH_SIZE = 32
STEPS = 800
SEEDS = (41, 42, 43)


class DualModeTransformer(nn.Module):
    """Causal LM and tree-conditioned flow with identical initial trunks in both arms.

    The intervention is tying the attention projections and FFN matrices plus biases.
    Leave normalization, dropout, time modulation, embeddings and heads task-specific.
    """

    def __init__(self, *, shared: bool) -> None:
        super().__init__()
        self.topology = TreeTopologyLM(TreeTopologyLMConfig(**PILOT))
        self.flow = SubtreeGuillotineFlowDiT(SubtreeFlowDiTConfig(**PILOT))
        self.shared = shared
        for lm, dit in zip(self.topology.blocks, self.flow.blocks, strict=True):
            for name in ("qkv", "proj", "ffn.0", "ffn.3"):
                projection = lm.get_submodule(name)
                target = dit.get_submodule(name)
                if not isinstance(projection, nn.Linear) or not isinstance(target, nn.Linear):
                    raise TypeError(f"Both projections at {name} must be linear")
                if projection.weight.shape != target.weight.shape:
                    raise ValueError(f"Incompatible projections at {name}")
                if shared:
                    dit.set_submodule(name, projection, strict=True)
                else:
                    target.load_state_dict(projection.state_dict())

    def forward(self, tokens, constraints, batch):
        topology = self.topology.compute_masked_loss(
            tokens, count_constraints=constraints, label_smoothing=self.topology.cfg.label_smoothing
        )
        geometry, _ = compute_flow_v8_losses(self.flow, batch)
        return topology, geometry

    def trunk(self):
        if not self.shared:
            raise ValueError("This arm has no shared parameters")
        other = set(self.flow.parameters())
        return [p for p in self.topology.parameters() if p in other]

    def coupling(self, topology, geometry):
        """Probe alignment of the two gradients on exactly the shared parameters."""
        parameters = self.trunk()
        a, b = [
            torch.cat(
                [g.flatten() for g in torch.autograd.grad(loss, parameters, retain_graph=True)]
            )
            for loss in (topology, geometry)
        ]
        norms = torch.stack([a.norm(), b.norm()])
        if not (norms > 0).all():
            raise ValueError("Missing shared gradient")
        return [float(v) for v in (*norms, a.dot(b) / norms.prod())]


def equal_angle(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Keep the original sum norm for the global clip, equalize directional influence.

    A closed AdaLN gate at initialization gives Flow an exactly zero trunk
    gradient. Only the active task can define a direction in this case.
    """
    x, y = a.norm(), b.norm()
    total = a + b
    if not (x > 0 and y > 0):
        return total
    bisector = a / x + b / y
    size = bisector.norm()
    if size == 0:
        raise ValueError("Opposite trunk gradients have no unique unit bisector")
    return bisector * (total.norm() / size)


def balanced_backward(topology, geometry, trunk):
    """Accumulate each task's own gradients. Replace only the shared update."""
    topology.backward()
    if any(p.grad is None for p in trunk):
        raise ValueError("Topology did not use every shared matrix")
    a = torch.cat([p.grad.flatten() for p in trunk])
    for p in trunk:
        p.grad = None
    geometry.backward()
    if any(p.grad is None for p in trunk):
        raise ValueError("Geometry did not use every shared matrix")
    b = torch.cat([p.grad.flatten() for p in trunk])
    combined = equal_angle(a, b)
    for p, chunk in zip(trunk, combined.split([p.numel() for p in trunk]), strict=True):
        p.grad = chunk.view_as(p)


def parent_counts(tensors):
    """Known length need not resolve sibling membership for flow matching."""
    by_size = defaultdict(Counter)
    for parents, mask in zip(tensors["node_parent"].cpu(), tensors["node_mask"].cpu(), strict=True):
        key = tuple(parents[mask].tolist())
        by_size[len(key)][key] += 1
    return dict(
        distinct_lengths=len(by_size),
        distinct_indices=sum(map(len, by_size.values())),
        pages_with_ambiguous_length=sum(sum(x.values()) for x in by_size.values() if len(x) > 1),
        best_same_sample_length_only=sum(max(x.values()) for x in by_size.values()),
        min_nodes=min(by_size),
        max_nodes=max(by_size),
    )


def train_arm(out, seed, shared, train, token_ids, counts, valid, held, *, balanced):
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    net = DualModeTransformer(shared=shared).cuda()
    trunk = net.trunk() if balanced else None
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    draws = np.random.default_rng(seed).choice(
        len(train), size=(STEPS, BATCH_SIZE), p=train.sampling_probs
    )
    indices = torch.as_tensor(draws, device="cuda")
    result = {
        "seed": seed,
        "shared": shared,
        "steps": STEPS,
        "batch": BATCH_SIZE,
        "params": sum(p.numel() for p in net.parameters()),
        "draw_hash": hashlib.sha256(draws.tobytes()).hexdigest(),
        "gradient_alignment": [],
    }
    if balanced:
        result["trunk_update"] = "equal_angle"
    torch.cuda.synchronize()
    start = time.monotonic()
    for step, idx in enumerate(indices.unbind(0), start=1):
        optimizer.param_groups[0]["lr"] = 3e-4 * min(step / 40, 1.0)
        optimizer.zero_grad(set_to_none=True)
        a, b = net(token_ids[idx], counts[idx], train.slice_batch(idx))
        if shared and step % 40 == 0:
            result["gradient_alignment"].append([step, *net.coupling(a, b)])
        if trunk:
            balanced_backward(a, b, trunk)
        else:
            (a + b).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step % 100 == 0:
            print(
                out.name,
                step,
                float(a.detach()),
                float(b.detach()),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    torch.cuda.synchronize()
    result["seconds"] = time.monotonic() - start
    result["peak_mib"] = torch.cuda.max_memory_allocated() / (1024**2)
    net.eval()
    result["cover_nll"] = _validation_nll(
        net.topology, held.tokens.cuda(), held.count_constraints.cuda(), BATCH_SIZE
    )
    result["geometry"] = evaluate_model_on_val_dataset(
        net.flow, valid, steps=24, seeds=(370, 371, 372)
    )
    torch.save(net.state_dict(), out.with_suffix(".pt"))
    out.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False))
    print(out.name, result["cover_nll"], result["geometry"], flush=True)


def train(directory: Path, output: Path, *, balanced: bool):
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(0.15)
    records = load_compiled_v8_split(directory, "train")
    faces = [r for r in load_compiled_v8_split(directory, "val") if r.staged_role == "F"]
    train = pack_records_to_gpu_dataset(records)
    valid = pack_records_to_gpu_dataset(faces)
    encoded = prepare_topology_tensors(records)
    held = prepare_topology_tensors(faces)
    if not np.array_equal(encoded.sampling_probs, train.sampling_probs):
        raise ValueError("Training samplers disagree")
    output.mkdir(exist_ok=False, parents=True)
    stats = parent_counts(train.tensors)
    stats["sha256"] = {}
    for split in ("train", "val"):
        with (directory / f"{split}_pages.jsonl").open("rb") as f:
            stats["sha256"][split] = hashlib.file_digest(f, "sha256").hexdigest()
    (output / "stats.json").write_text(json.dumps(stats, indent=2))
    t = encoded.tokens.cuda()
    c = encoded.count_constraints.cuda()
    for seed in SEEDS:
        arms = ("balanced",) if balanced else ("separate", "joint")
        for arm in arms if seed % 2 else reversed(arms):
            out = output / f"{arm}-{seed}"
            train_arm(out, seed, arm != "separate", train, t, c, valid, held, balanced=balanced)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--balanced", action="store_true", help="Run just the shared equal-angle arm"
    )
    args = parser.parse_args()
    train(args.dataset, args.output, balanced=args.balanced)
