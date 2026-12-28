"""Measure count-prior changes under frozen free topology draws, with no density masking."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from document_ocr.synthesis.flow_v8 import grammar as g
from document_ocr.synthesis.flow_v8.compiler import load_compiled_v8_split
from scripts.flow_v8_count_sample import generate, load_model, requests
from scripts.flow_v8_prompt_support import (
    DENSITY,
    fit,
    group_weights,
    histogram,
    rake,
    read,
)


def inverse(probs, uniform):
    """Reuse the quantile of the original request when changing its law."""
    cdf = np.cumsum(probs)
    if not 0 <= uniform < 1 or np.any(probs < 0) or not np.isclose(cdf[-1], 1.0):
        raise ValueError("Invalid quantile or mass function")
    return int(np.searchsorted(cdf, uniform * cdf[-1], side="right"))


def interventions(train, replay):
    """Fix grid (including shipment eligibility), style, LM uniforms and attempts."""
    grouped = histogram(train, group_weights(train))
    support = histogram(train, np.ones(len(train))).sum(-1)
    fitted = fit(grouped)
    density, conditional = fitted["grid"]
    baseline = fit(histogram(train, [r.weight for r in train]))["pooled"][1]
    ngrid = np.bincount([int(r["grid"]) for r in replay], minlength=2)
    if not ngrid.all():
        raise ValueError("Both grid conditions required")
    grid = ngrid / ngrid.sum()
    density_by_grid = rake(density[:, 0], (grid, DENSITY)) / grid[:, None]
    # Match the order and generator of flow_v8_count_sample.requests exactly.
    random = np.random.default_rng(713919)
    # Condition on the old category to recover a uniform draw within its CDF bin.
    jitter = np.random.default_rng(20261227)
    variants = {"reference": [], "pooled_k": [], "grid_k": [], "grid_density_k": []}
    density_choice = {}
    for entry in replay:
        g_id = int(entry["grid"])
        style = g.FORM_STYLES.index(entry["style"])
        d = g.DENSITY_BUCKETS.index(entry["density"])
        u = random.random()
        seed = int(random.integers(2**32))
        if entry["seed"] != seed or entry["k"] != inverse(baseline[g_id, style, d], u):
            raise ValueError("Reference stream has drifted")
        if entry["id"] not in density_choice:
            u_d = DENSITY[:d].sum() + jitter.random() * DENSITY[d]
            density_choice[entry["id"]] = inverse(density_by_grid[g_id], u_d)
        variants["reference"].append(entry)
        variants["pooled_k"].append(dict(entry, k=inverse(fitted["pooled"][1][g_id, style, d], u)))
        for label, target in (("grid_k", d), ("grid_density_k", density_choice[entry["id"]])):
            k = inverse(conditional[g_id, style, target], u)
            variants[label].append(
                dict(
                    entry,
                    k=k,
                    density=g.DENSITY_BUCKETS[target],
                    support=int(support[g_id, style, target]),
                )
            )
    return variants


def stats(draws):
    by_id = {}
    for r in draws:
        k = sum(i in g.LEAF_ALL_IDS for i in r["tokens"])
        valid = not r["errors"]
        match = valid and g.density_bucket_for_leaf_count(k, "cover_bl") == r["density"]
        by_id.setdefault(r["id"], []).append((valid, match, k, r))
    if not by_id or any([r["attempt"] for _, _, _, r in pair] != [1, 2] for pair in by_id.values()):
        raise ValueError("Exactly two attempts required per request")
    data = list(by_id.values())
    first = [x[0] for x in data]
    flags = np.array(
        [[a[0], a[1], a[0] and a[2] == a[3]["k"], a[0] or b[0], a[1] or b[1]] for a, b in data],
        bool,
    )
    stats = dict(
        zip(
            ["valid", "matched", "valid_exact_k", "valid_in_two", "matched_in_two"],
            flags.sum(0).tolist(),
            strict=True,
        )
    )
    accepted = [[a[2] for a in first if a[0] and a[3]["grid"] == grid] for grid in (False, True)]
    stats.update(
        requests=len(first),
        density=[sum(a[3]["density"] == d for a in first) for d in g.DENSITY_BUCKETS],
        sparse_grid=sum(a[3]["grid"] and a[3]["density"] == "sparse" for a in first),
        unique_valid_trees=len({tuple(a[3]["tokens"][g.HEADER_LEN :]) for a in first if a[0]}),
        mean_actual_k_by_grid=[float(np.mean(x)) if x else None for x in accepted],
    )
    return stats, flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--traces", type=Path, nargs="+", required=True)
    parser.add_argument("--weights", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(1)
    train = load_compiled_v8_split(args.dataset, "train")
    manifest_hash = hashlib.sha256((args.dataset / "manifest.json").read_bytes()).hexdigest()
    replay = [r for r in requests(train, [], args.traces) if r["panel"] == "replay"]
    panels = interventions(read(train)[0], replay)
    for path in args.weights:
        summary = json.loads(path.with_suffix(".json").read_text())
        if summary["dataset_sha256"] != manifest_hash or summary["arm"] != "count":
            raise ValueError("Mismatched dataset or checkpoint arm")
        model = load_model(path, "cpu")
        metrics = {}
        flags = {}
        for name, rows in panels.items():
            tic = time.perf_counter()
            data = []
            for i in range(0, len(rows), 128):
                data.extend(generate(model, rows[i : i + 128]))
            metrics[name], flags[name] = stats(data)
            metrics[name]["seconds"] = time.perf_counter() - tic
            with (args.out / f"{path.stem}-{name}.jsonl").open("x") as stream:
                for r in data:
                    stream.write(json.dumps(r) + "\n")
            print(path.stem, name, metrics[name], flush=True)
        for name in ("pooled_k", "grid_k", "grid_density_k"):
            metrics[name]["wins"] = (flags[name] & ~flags["reference"]).sum(0).tolist()
            metrics[name]["losses"] = (flags["reference"] & ~flags[name]).sum(0).tolist()
        with (args.out / f"{path.stem}.json").open("x") as file:
            json.dump(metrics, file, indent=2, allow_nan=False)
            file.write("\n")


if __name__ == "__main__":
    main()
