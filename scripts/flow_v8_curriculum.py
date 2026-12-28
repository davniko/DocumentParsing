"""Reproducible Stage C full-width training comparisons on pinned data.

The short comparison follows the smaller pilot optimizer. Every prefix phase
has an independent optimizer and noise stream. The final phase is paired
across curricula, including dropout. Evaluation runs outside this process.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import time
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from document_ocr.synthesis.flow_v8.compiler import load_compiled_v8_split
from document_ocr.synthesis.flow_v8.flow_model import (
    GLOBAL_FLOW_DIM,
    SubtreeFlowDiTConfig,
    SubtreeGuillotineFlowDiT,
    build_tree_relation_matrix,
    center_sibling_clr_torch,
    compute_flow_v8_losses,
)
from document_ocr.synthesis.flow_v8.schema import TABLE_SLOTS, GuillotineNode
from document_ocr.synthesis.flow_v8.trainer import (
    SUBTREE_FEAT_DIM,
    compute_subtree_descriptors,
    pack_records_to_gpu_dataset,
    train_subtree_flow_dit,
)
from document_ocr.synthesis.flow_v8.tree_codec import (
    NODE_KIND_LEAF,
    canonicalize_tree,
    flatten_tree_unbounded,
)

BATCH = 64
AUX_STEPS = 200
PUBLIC_DIGEST = "8badef555284f01997b54263e08a324c6cc06a96713a931afd867151f62b15c6"
PREFIXES = {
    "direct": (),
    "restart": ("supervised",),
    "local": ("local",),
    "public": ("public",),
    "double-restart": ("supervised", "supervised"),
    "double-local": ("local", "local"),
    "public-local": ("public", "local"),
    "permuted": ("permuted",),
    "blended": ("blended", "blended"),
}
B_HASHES = {
    "train": "2fa072bb64e0f308054b6392a5cb983dbe9821215b3b6f4c0bcdda5b0784f5cf",
    "val": "b0eadb218e3064550f90c6b6cbec3408274cf396b92a57604be389c5940b2616",
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


C_HASHES = {
    "train": "8e0369fe3437f77f6f762da418aca38a6ffcd772d2881e1b65945321e8a68852",
    "val": "c3f7597b03216255a05b21ef306990896d915aaa07929805b5b5b4fca4cdd155",
}


def read_split_pair(dataset: Path, hashes: dict[str, str]):
    for name, expected in hashes.items():
        if digest(dataset / f"{name}_pages.jsonl") != expected:
            raise ValueError(f"{name} split differs from the frozen comparison")
    train, val = (load_compiled_v8_split(dataset, part) for part in ("train", "val"))
    if {r.isolation_group_id for r in train} & {r.isolation_group_id for r in val}:
        raise ValueError("Shared isolation groups")
    return train, val


def pack_geometry(
    trees: Iterable[GuillotineNode], size: int, device: str
) -> dict[str, torch.Tensor]:
    """Take only the topology and proportions. No business labels or page metadata."""
    if size < 1:
        raise ValueError("Empty geometry corpus")
    width = SubtreeFlowDiTConfig().max_nodes
    shape = (size, width)
    arrays = {
        key: np.zeros(shape, np.int64)
        for key in ("node_kind", "node_sib_pos", "node_depth", "node_role")
    }
    arrays["node_parent"] = np.full(shape, -1, np.int64)
    arrays["node_mask"] = np.zeros(shape, bool)
    arrays["target"] = np.zeros(shape, np.float32)
    arrays["subtree_feats"] = np.zeros((*shape, SUBTREE_FEAT_DIM), np.float32)
    for i, tree in zip(range(size), trees, strict=True):
        flat = flatten_tree_unbounded(canonicalize_tree(tree))
        n = len(flat.node_kind)
        ids = flat.node_leaf_idx[flat.node_kind == NODE_KIND_LEAF]
        if n > width or not len(ids) or not np.array_equal(np.sort(ids), np.arange(len(ids))):
            raise ValueError(f"Unrepresentable tree or invalid leaf indices on row {i}")
        if not np.isfinite(flat.node_clr_logit).all():
            raise ValueError(f"Invalid allocation on row {i}")
        for key in ("node_kind", "node_sib_pos", "node_depth", "node_parent"):
            arrays[key][i, :n] = getattr(flat, key)
        arrays["node_mask"][i, :n] = True
        arrays["target"][i, :n] = flat.node_clr_logit
        arrays["subtree_feats"][i, :n] = compute_subtree_descriptors(flat, ("",) * len(ids))

    pack = {k: torch.from_numpy(v).to(device) for k, v in arrays.items()}
    for key in (
        "page_role_id",
        "form_style_id",
        "freight_ctrl_id",
        "cargo_col_ctrl_id",
        "freight_col_ctrl_id",
    ):
        pack[key] = torch.zeros(size, dtype=torch.long, device=device)
    for key in ("cargo_col_mask", "freight_col_mask"):
        pack[key] = torch.zeros((size, TABLE_SLOTS), dtype=torch.bool, device=device)
    return pack


def geometry_loss(model, pack, idx):
    b = {k: v.index_select(0, idx) for k, v in pack.items()}
    target = b.pop("target")
    parent, mask = b["node_parent"], b["node_mask"]
    b["rel_ids"] = build_tree_relation_matrix(parent, b["node_sib_pos"], b["node_depth"], mask)
    z = center_sibling_clr_torch(torch.randn_like(target), parent, mask)
    t = torch.rand(len(idx), device=target.device) * 0.998 + 0.001
    empty = target.new_zeros(len(idx), TABLE_SLOTS + 1)
    out = model(
        t=t,
        global_t=target.new_zeros(len(idx), GLOBAL_FLOW_DIM),
        node_clr_t=torch.lerp(z, target, t[:, None]),
        cargo_track_t=empty,
        freight_track_t=empty,
        **b,
    )
    valid = mask & (parent >= 0)
    return ((out["v_node_clr"] - (target - z)).square() * valid).sum() / valid.sum().clamp_min(1)


def load_public(folder: Path, device: str):
    info = json.loads((folder / "manifest.json").read_text())
    source = folder / "trees.jsonl"
    if digest(source) != info["sha256"]:
        raise ValueError("Public geometry digest mismatch")
    with source.open() as stream:
        trees = (GuillotineNode.from_dict(json.loads(line)["tree"]) for line in stream)
        return pack_geometry(trees, info["n_trees"], device), info["sha256"]


def draw_indices(steps, seed, probs, public_size=None):
    rng = np.random.default_rng(seed)
    if public_size is None:
        return rng.choice(len(probs), size=(steps, BATCH), p=probs)
    if public_size < 1:
        raise ValueError("No public geometry")
    draws = steps * BATCH
    orders = [rng.permutation(public_size) for _ in range((draws + public_size - 1) // public_size)]
    return np.concatenate(orders)[:draws].reshape(steps, BATCH)


def permuted_geometry(pool, seed):
    """Shuffle whole sibling vectors among splits of the same axis and arity."""
    rng = np.random.default_rng(seed)
    parents = pool["node_parent"].cpu().numpy()
    kinds = pool["node_kind"].cpu().numpy()
    target = pool["target"].cpu().numpy()
    result = target.copy()
    groups = {}
    for page, row in enumerate(parents):
        for parent in np.unique(row[row >= 0]):
            children = np.flatnonzero(row == parent)
            groups.setdefault((kinds[page, parent], len(children)), []).append((page, children))
    for addresses in groups.values():
        for dest, j in zip(addresses, rng.permutation(len(addresses)), strict=True):
            result[dest] = target[addresses[j]]
    return {**pool, "target": torch.as_tensor(result, device=pool["target"].device)}


def blended_indices(seed, phase, probs, public_size):
    """Interleave equal half-batches with the exact two-stage page exposure."""
    if phase not in (0, 1):
        raise ValueError("The blended control takes exactly two phases")
    half = BATCH // 2
    public = draw_indices(AUX_STEPS, seed + 666, probs, public_size).reshape(2, AUX_STEPS, half)
    local = draw_indices(AUX_STEPS, seed + 333, probs).reshape(2, AUX_STEPS, half)
    return np.concatenate([public[phase], local[phase] + public_size], axis=1)


def run_phase(model, train, pools, kind, seed, steps, save_steps, output, meta):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(
        model.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.01, fused=True
    )
    public_size = len(pools["public"]["target"]) if kind == "public" else None
    if kind == "blended":
        ids = blended_indices(
            meta["initialization"],
            len(meta["prefix"]),
            train.sampling_probs,
            len(pools["public"]["target"]),
        )
    else:
        ids = draw_indices(steps, seed, train.sampling_probs, public_size)
    indices = torch.as_tensor(ids, device="cuda")
    model.train()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for step, index in enumerate(indices.unbind(), 1):
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = 3e-4 * min(step / 40.0, 1.0)
        if kind == "supervised":
            loss = compute_flow_v8_losses(model, train.slice_batch(index))[0]
        else:
            loss = geometry_loss(model, pools[kind], index)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 100 == 0 or step == steps:
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss at {kind} {step}")
            torch.cuda.synchronize()
            summary = dict(
                kind=kind,
                seed=seed,
                step=step,
                loss=loss.item(),
                indices=hashlib.sha256(ids[:step].tobytes()).hexdigest(),
                pages=len(np.unique(ids[:step])),
                seconds=time.perf_counter() - start,
                gpu_mib=torch.cuda.max_memory_allocated() / 2**20,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            )
            print(json.dumps(summary), flush=True)
            if step in save_steps:
                snapshot = {**meta, "end": summary}
                path = output / f"{step}.pt"
                torch.save(
                    dict(
                        model_state=model.state_dict(), config=asdict(model.cfg), summary=snapshot
                    ),
                    path,
                )
                path.with_suffix(".json").write_text(json.dumps(snapshot, indent=2) + "\n")
                start = time.perf_counter() - summary["seconds"]
    return summary


def converge(tr, validation, model, seed, out, meta):
    """Run the full release selection rule on the repaired split."""
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    _, summary = train_subtree_flow_dit(
        tr,
        validation,
        model.cfg,
        max_steps=8000,
        batch_size=BATCH,
        eval_every=400,
        patience_evals=7,
        seed=seed,
        initial_state=model.state_dict() if meta["prefix"] else None,
        checkpoint_path=out / "best.pt",
    )
    torch.cuda.synchronize()
    stats = dict(
        **meta,
        training=summary,
        seconds=time.perf_counter() - start,
        gpu_mib=torch.cuda.max_memory_allocated() / 2**20,
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    (out / "best.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", choices=PREFIXES, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument(
        "--convergence",
        action="store_true",
        help="Full EMA schedule on C instead of the short B screen",
    )
    parser.add_argument("--public", type=Path)
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    seeds = (
        args.seeds if args.seeds is not None else ([20261225] if args.convergence else [41, 42, 43])
    )
    hashes = C_HASHES if args.convergence else B_HASHES
    train, val = read_split_pair(args.dataset, hashes)
    if args.convergence:
        validation = pack_records_to_gpu_dataset([r for r in val if r.staged_role == "F"])
    tr = pack_records_to_gpu_dataset(train)
    pools = {}
    public_digest = None
    modes = {k for a in args.arms for k in PREFIXES[a]}
    if modes & {"local", "permuted", "blended"}:
        pools["local"] = pack_geometry((r.tree for r in train), len(train), "cuda")
        for key in (
            "node_parent",
            "node_mask",
            "node_sib_pos",
            "node_kind",
            "node_depth",
            "target",
        ):
            torch.testing.assert_close(
                pools["local"][key],
                tr.tensors["node_clr_target" if key == "target" else key],
                rtol=0,
                atol=0,
            )
    if modes & {"public", "blended"}:
        if args.public is None:
            parser.error("--public required for public phases")
        pools["public"], public_digest = load_public(args.public, "cuda")
        if public_digest != PUBLIC_DIGEST:
            raise ValueError("This comparison requires the full audited public corpus")
    if "blended" in modes:
        pools["blended"] = {
            key: torch.cat((v, pools["local"][key])) for key, v in pools["public"].items()
        }
    for seed in seeds:
        if "permuted" in modes:
            pools["permuted"] = permuted_geometry(pools["local"], seed)
        for name in args.arms:
            print("Starting", name, seed, flush=True)
            out = args.out / f"{name}-{seed}"
            out.mkdir(parents=True, exist_ok=False)
            torch.manual_seed(seed)
            model = SubtreeGuillotineFlowDiT(SubtreeFlowDiTConfig()).cuda()
            phases = PREFIXES[name]
            meta = dict(
                arm=name,
                initialization=seed,
                prefix=[],
                data=hashes,
                torch_version=str(torch.__version__),
                batch=BATCH,
                public=public_digest if "public" in phases or "blended" in phases else None,
            )
            for i, kind in enumerate(phases):
                # Match the last prefix (local for both local and public-local).
                # Single public also sees the same pages in the same order as public-local.
                offset = 333 * (2 if kind == "public" else len(phases) - i)
                record = run_phase(model, tr, pools, kind, seed + offset, AUX_STEPS, (), out, meta)
                meta["prefix"].append(record)
            if args.convergence:
                converge(tr, validation, model, seed, out, meta)
                continue
            checks = (400, 600, 800, 1000) if not phases else (400, 600)
            run_phase(model, tr, pools, "supervised", seed, max(checks), checks, out, meta)


if __name__ == "__main__":
    main()
