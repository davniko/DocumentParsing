"""Audit and aggregate complete full-size curriculum screens and selected EMA trials."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.flow_v8_curriculum import (
    AUX_STEPS,
    B_HASHES,
    BATCH,
    C_HASHES,
    PREFIXES,
    PUBLIC_DIGEST,
    digest,
)
from scripts.flow_v8_curriculum_eval import NOISE

REFERENCE = "stage2_flow_dit_v8_3-best_flow_full_multipage"
REFERENCE_SHA = "547dfc4549acf1f867061b96f10d31ae394f4001b9dd9b9999dfd17e2dcfdd1a"
SEEDS = (41, 42, 43)


def group_weights(groups):
    """Fixed paired resamples, preserving all the fronts of each sampled source."""
    _, idx, counts = np.unique(groups, return_inverse=True, return_counts=True)
    draws = np.random.default_rng(20261227).integers(len(counts), size=(5000, len(counts)))
    weights = np.zeros(draws.shape)
    np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1)
    return weights[:, idx] / counts[draws].sum(1, keepdims=True)


def check_run(info, arm, seed, step):
    full = step == "best"
    kinds = PREFIXES[arm]
    public = PUBLIC_DIGEST if any(k in ("public", "blended") for k in kinds) else None
    if (
        info["arm"] != arm
        or info["initialization"] != seed
        or info["batch"] != BATCH
        or info["data"] != (C_HASHES if full else B_HASHES)
        or info["public"] != public
        or tuple((p["kind"], p["step"]) for p in info["prefix"])
        != tuple((k, AUX_STEPS) for k in kinds)
    ):
        raise ValueError(f"Inconsistent trial setup for {arm}-{seed}-{step}")
    if not full and (
        info["end"]["step"] != int(step)
        or info["end"]["kind"] != "supervised"
        or info["end"]["seed"] != seed
    ):
        raise ValueError("Wrong supervised phase")


def trial(root, arm, seed, step):
    if arm == "v83":
        name = REFERENCE
        signature = REFERENCE_SHA
        provenance = {}
    else:
        full = step == "best"
        path = root / ("convergence" if full else "geometry") / f"{arm}-{seed}" / step
        name = f"{arm}-{seed}-{step}"
        info = json.loads(path.with_suffix(".json").read_text())
        check_run(info, arm, seed, step)
        signature = digest(path.with_suffix(".pt"))
        record = info if full else info["end"]
        provenance = dict(
            prefix=info["prefix"],
            supervised_seconds=record["seconds"],
            supervised_gpu_mib=record["gpu_mib"],
            rss_kib=record["rss_kib"],
        )
        if full:
            provenance.update(
                {
                    k: info["training"][k]
                    for k in ("best_step", "best_score", "stopped_step", "history")
                }
            )
        else:
            provenance.update(indices=record["indices"], pages=record["pages"])
    result = json.loads((root / "score" / (name + ".json")).read_text())
    if result["checkpoint"] != signature or result["noise"] != list(NOISE) or result["steps"] != 24:
        raise ValueError(f"Mismatched evaluation for {name}")
    metrics = {
        k: (v["mean"] if isinstance(v, dict) else v)
        for k, v in result["metrics"].items()
        if k not in ("by_role", "by_depth")
    }
    if any(v is None or not np.isfinite(v) for v in metrics.values()):
        raise ValueError("Undefined metric on the frozen panel")
    return result, dict(checkpoint=signature, **provenance, metrics=metrics)


def panel(result):
    return [(p["group"], p["geom"], p["slots"]) for p in result["pages"]]


def summarize(root, converged):
    ref, _ = trial(root, "v83", None, None)
    order = panel(ref)
    groups = np.array([p[0] for p in order])
    if len(groups) != 94 or len(set(groups)) != 54:
        raise ValueError("Wrong held-out front population")
    bootstrap = group_weights(groups)
    n = np.array([p[2] for p in order])
    strata = dict(sparse=n <= 22, medium=(n > 22) & (n < 33), dense=n >= 33)
    for tier in ("soft", "strict"):
        strata[tier] = np.array([p[1] == tier for p in order])
    counts = {k: v["n"] for k, v in ref["metrics"].items() if isinstance(v, dict) and "n" in v}
    arms = {}
    pairs = {}
    pages = {}
    streams = {}

    def add(arm, seeds, step):
        key = arm if step is None else f"{arm}-{step}"
        trials = {}
        observations = []
        for seed in seeds:
            raw, item = trial(root, arm, seed, step)
            if panel(raw) != order or any(raw["metrics"][k]["n"] != v for k, v in counts.items()):
                raise ValueError(f"Observed panel changed in {key}")
            if (
                "indices" in item
                and streams.setdefault((seed, step), item["indices"]) != item["indices"]
            ):
                raise ValueError("Unpaired final batch stream")
            trials[str(seed) if seed is not None else "released"] = item
            observations.append(raw)
        aggregate = {
            k: float(np.mean([v["metrics"][k] for v in trials.values()])) for k in item["metrics"]
        }
        pages[key] = np.mean(
            [
                [[p[m] for m in ("iou", "x", "y", "energy")] for p in r["pages"]]
                for r in observations
            ],
            axis=0,
        )
        slices = {
            label: dict(n=int(mask.sum()), iou=float(pages[key][mask, 0].mean()))
            for label, mask in strata.items()
        }
        arm_data = dict(mean=aggregate, trials=trials, slices=slices)
        for sub in ("by_role", "by_depth"):
            arm_data[sub] = {
                k: dict(
                    n=v["n"],
                    iou=float(np.mean([r["metrics"][sub][k]["mean"] for r in observations])),
                )
                for k, v in ref["metrics"][sub].items()
            }
        arms[key] = arm_data

    add("v83", [None], None)
    for arm in PREFIXES:
        for step in ("400", "600", "800", "1000") if arm == "direct" else ("400", "600"):
            add(arm, SEEDS, step)
    for arm in converged:
        add(arm, [20261225], "best")
    for key, candidate in pages.items():
        if key == "v83":
            continue
        rivals = ["v83"]
        if key.endswith("-best"):
            rivals.extend(k for k in pages if k.endswith("-best"))
        elif key.endswith("-600"):
            rivals.extend(
                [
                    "direct-600",
                    "direct-800",
                    "direct-1000",
                    "restart-600",
                    "double-restart-600",
                    "local-600",
                    "double-local-600",
                    "public-600",
                    "public-local-600",
                    "permuted-600",
                ]
            )
        for rival in rivals:
            if key == rival:
                continue
            delta = candidate - pages[rival]
            low, high = np.quantile(bootstrap @ delta, [0.025, 0.975], axis=0)
            equal_groups = np.mean([delta[groups == g].mean(0) for g in np.unique(groups)], axis=0)
            intervals = np.stack((delta.mean(0), low, high, equal_groups), axis=1)
            pairs[f"{key} vs {rival}"] = dict(
                zip(("iou", "x", "y", "energy"), intervals.round(6).tolist(), strict=True)
            )
    return dict(
        n_groups=len(set(groups)),
        n_fronts=len(groups),
        observations=counts,
        arms=arms,
        paired=pairs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--converged", nargs="+", choices=PREFIXES)
    args = parser.parse_args()
    report = summarize(args.root, args.converged or [])
    with args.output.open("x") as out:
        json.dump(report, out, indent=2, allow_nan=False, sort_keys=True)
        out.write("\n")
