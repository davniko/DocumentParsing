"""Measure geometry conditional on held-out bill trees with paired solver noise."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from document_ocr.synthesis.flow_v8.flow_model import (
    SubtreeFlowDiTConfig,
    SubtreeGuillotineFlowDiT,
    sample_flow_v8_heun,
)
from document_ocr.synthesis.flow_v8.schema import CORE_COVER_ROLES
from document_ocr.synthesis.flow_v8.trainer import pack_records_to_gpu_dataset
from scripts.flow_v8_curriculum import B_HASHES, digest, read_split_pair

NOISE = (370, 371, 372)


def rectangle_iou(a, b):
    def area(x):
        return np.maximum(x[..., 2:] - x[..., :2], 0).prod(-1)

    lo = np.maximum(a[..., :2], b[..., :2])
    hi = np.minimum(a[..., 2:], b[..., 2:])
    hit = np.maximum(hi - lo, 0).prod(-1)
    return hit / np.maximum(area(a) + area(b) - hit, 1e-12)


def energy_l1(draws, truth):
    """Unbiased sample estimate of E|X-y| - 0.5 E|X-X'| for scalar coordinates."""
    if len(draws) < 2:
        raise ValueError("At least two independent solver draws required")
    distances = np.stack([np.abs(x - y) for i, x in enumerate(draws) for y in draws[:i]])
    return np.abs(draws - truth).mean(0) - 0.5 * distances.mean(0)


def summary(arr):
    return {"n": int(arr.size), "mean": None if not arr.size else float(np.mean(arr))}


def score(records, batch, samples):
    idx = batch["node_leaf_idx"]
    boxes = np.stack([s["boxes"] for s in samples])
    page = []
    observed = []
    allocated = []
    by_depth = {}
    by_role = {}
    overlaps = 0
    invalid = 0
    for i, r in enumerate(records):
        nodes = np.flatnonzero(idx[i] >= 0)
        nodes = nodes[np.argsort(idx[i, nodes])]
        if not np.array_equal(idx[i, nodes], np.arange(len(r.leaves))):
            raise ValueError("Leaf mapping mismatch")
        b = boxes[:, i, nodes]
        if not np.isfinite(b).all():
            raise ValueError("Invalid sampled box")
        # Use the same overlap tolerance as the repository release evaluator.
        for x in b:
            invalid += int((x[:, :2] >= x[:, 2:]).any() or x.min() < -0.005 or x.max() > 1.005)
            lo = np.maximum(x[:, None, :2], x[None, :, :2])
            hi = np.minimum(x[:, None, 2:], x[None, :, 2:])
            overlaps += int(np.triu(((hi - lo) > 0.003).all(-1), 1).sum())
        target = batch["node_box_target"][i, nodes]
        ious = rectangle_iou(b, target).mean(0)
        errors = np.abs(b - target)
        evidence = np.array([leaf.box for leaf in r.leaves])
        measured = np.abs(b - evidence).mean(0)
        observed.extend(measured[np.array([leaf.v2_box_mask for leaf in r.leaves])])
        allocated.extend(measured[np.array([leaf.v2_allocated_mask for leaf in r.leaves])])
        core = []
        for j, leaf in enumerate(r.leaves):
            by_depth.setdefault(int(batch["node_depth"][i, nodes[j]]), []).append(ious[j])
            by_role.setdefault(leaf.structural_role, []).append(ious[j])
            if leaf.structural_role in CORE_COVER_ROLES:
                core.append(ious[j])
        page.append(
            dict(
                group=r.isolation_group_id,
                geom=r.geom_tier,
                slots=len(nodes),
                iou=float(ious.mean()),
                core=float(np.mean(core)) if core else None,
                x=float(errors[..., ::2].mean()),
                y=float(errors[..., 1::2].mean()),
                energy=float(energy_l1(b, target).mean()),
                spread=float(b.std(0).mean()),
            )
        )
    results = {
        k: float(np.mean([p[k] for p in page if p[k] is not None]))
        for k in ("iou", "core", "x", "y", "energy", "spread")
        if any(p[k] is not None for p in page)
    }
    results.update(
        invalid=invalid,
        overlaps=overlaps,
        observed=summary(np.asarray(observed)),
        allocated=summary(np.asarray(allocated)),
        by_depth={k: summary(np.asarray(v)) for k, v in by_depth.items()},
        by_role={k: summary(np.asarray(v)) for k, v in by_role.items()},
    )
    for name in ("cargo", "freight"):
        cuts = np.stack([s[name + "_cuts_rel"] for s in samples])
        mask = batch[name + "_cut_mask"]
        gaps = batch[name + "_gap_mask"]
        dist = np.maximum(
            0, np.maximum(batch[name + "_gap_lo"] - cuts, cuts - batch[name + "_gap_hi"])
        )
        results[name + "_cut"] = summary(np.abs(cuts - batch[name + "_cut_target"]).mean(0)[mask])
        results[name + "_gap"] = summary(dist.mean(0)[gaps])
        results[name + "_within"] = summary((dist == 0).mean(0)[gaps])
    for key in ("border", "kind", "placement", "chrome"):
        mask = batch[f"v2_{key}_mask"]
        truth = batch[f"v2_{key}_target"]
        pred = np.stack(
            [
                (s["border_probs"] >= 0.5) if key == "border" else s[key + "_logits"].argmax(-1)
                for s in samples
            ]
        )
        results[key] = summary((pred == truth).mean(0)[mask])
    return {"metrics": results, "pages": page}


@torch.no_grad()
def measure(net, ds):
    keys = (
        "boxes",
        "cargo_cuts_rel",
        "freight_cuts_rel",
        "border_probs",
        "kind_logits",
        "placement_logits",
        "chrome_logits",
    )
    samples = []
    for seed in NOISE:
        output = sample_flow_v8_heun(net, ds.tensors, steps=24, seed=seed)
        samples.append({k: output[k].cpu().numpy() for k in keys})
    return score(ds.records, {k: v.cpu().numpy() for k, v in ds.tensors.items()}, samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("weights", type=Path, nargs="+")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_float32_matmul_precision("high")
    _, val = read_split_pair(args.dataset, B_HASHES)
    fronts = [r for r in val if r.staged_role == "F"]
    ds = pack_records_to_gpu_dataset(fronts)
    for path in args.weights:
        result = args.out / f"{path.parent.name}-{path.stem}.json"
        data = torch.load(path, map_location="cpu", weights_only=True)
        model = SubtreeGuillotineFlowDiT(SubtreeFlowDiTConfig(**data["config"]))
        model.load_state_dict(data["model_state"], strict=True)
        scores = measure(model.eval().cuda(), ds)
        scores.update(checkpoint=digest(path), noise=NOISE, steps=24)
        with result.open("x") as stream:
            json.dump(scores, stream, allow_nan=False)
        print(
            result.name,
            {k: round(v, 5) for k, v in scores["metrics"].items() if isinstance(v, (float, int))},
            flush=True,
        )


if __name__ == "__main__":
    main()
