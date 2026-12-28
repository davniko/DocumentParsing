"""Measure cover-prompt support, conditional count priors and counterfactual sampling.

Read only covering forms from the training split when estimating each prior.
Fit within isolation components for equal-group influence. No validation
distributions, generated outcomes or visual clusters enter those fits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from document_ocr.synthesis.flow_v8 import grammar as g
from document_ocr.synthesis.flow_v8.compiler import load_compiled_v8_split

# Explicit independent rate comparator from build_packet_request_from_r35.
STYLE = np.array([0.74, 0.22, 0.04])
DENSITY = np.array([0.24, 0.52, 0.24])
# K is the occupied leaf count. Only observed training counts receive mass.
K = np.arange(g.MAX_SEQ_LEN + 1)
BINS = np.array(
    [g.DENSITY_BUCKETS.index(g.density_bucket_for_leaf_count(k, "cover_bl")) for k in K]
)
CELL = (2, len(g.FORM_STYLES), len(g.DENSITY_BUCKETS))


@dataclass(frozen=True)
class Front:
    grid: int
    style: int
    k: int
    group: str
    weight: float
    grid_granted: bool
    style_granted: bool

    @property
    def cell(self):
        return self.grid, self.style, int(BINS[self.k])


def read(rows):
    staged, effective = [], []
    for r in rows:
        if r.effective_page_role != "cover_bl":
            if r.staged_role == "F":
                raise ValueError("Non-cover front")
            continue
        p = g.resolve_record_conditions(r)
        if p.has_freight_grid is None or p.form_style is None:
            raise ValueError("Missing cover condition")
        row = Front(
            int(p.has_freight_grid),
            g.FORM_STYLES.index(p.form_style),
            len(r.leaves),
            r.isolation_group_id,
            r.cluster_sampling_weight,
            r.has_freight_table_v2 is not None,
            r.form_style_v2 is not None,
        )
        effective.append(row)
        if r.staged_role == "F":
            staged.append(row)
    if not staged:
        raise ValueError("Missing fronts")
    return staged, effective


def histogram(rows, weights):
    counts = np.zeros((*CELL, len(K)))
    for r, w in zip(rows, weights, strict=True):
        counts[(*r.cell, r.k)] += w
    return counts


def group_weights(rows):
    n = Counter(r.group for r in rows)
    return np.array([1 / n[r.group] for r in rows])


def normalized(a):
    s = a.sum(-1, keepdims=True)
    if np.any(s <= 0) or not np.isfinite(a).all() or np.any(a < 0):
        raise ValueError("Invalid or empty conditional support")
    return a / s


def hierarchy(counts):
    """Parent prediction contributes one training-group equivalent to a finer cell."""
    pooled = normalized(counts.sum((0, 1), keepdims=True))
    by_grid = normalized(counts.sum(1, keepdims=True) + pooled)
    by_style_grid = normalized(counts + by_grid)
    return [np.broadcast_to(x, counts.shape) for x in (pooled, by_grid, by_style_grid)]


def fit(counts):
    by_d = hierarchy(counts.sum(-1))
    by_k = hierarchy(counts)
    independent = np.broadcast_to(DENSITY, CELL)
    return {
        "deployed_density": (independent, by_k[0]),
        "pooled": (by_d[0], by_k[0]),
        "grid": (by_d[1], by_k[1]),
        "grid_style": (by_d[2], by_k[2]),
    }


def rake(prior, margins):
    """Minimum-KL reweighting by iterative proportional fitting, positive cells only."""
    p = prior.copy()
    if not np.all(np.isfinite(p) & (p > 0)):
        raise ValueError("Raking requires positive finite support")
    if len(margins) != p.ndim or any(
        m.shape != (p.shape[i],) or not np.all(m > 0) or not np.isclose(m.sum(), 1)
        for i, m in enumerate(margins)
    ):
        raise ValueError("Bad marginal probabilities")
    for _ in range(1000):
        for i, m in enumerate(margins):
            vals = np.moveaxis(p, i, -1)
            vals *= m / vals.sum(tuple(range(vals.ndim - 1)))
        if all(
            np.max(abs(np.moveaxis(p, i, -1).sum(tuple(range(p.ndim - 1))) - m)) < 1e-12
            for i, m in enumerate(margins)
        ):
            return p
    raise ArithmeticError("Marginal fitting did not converge")


def score(rows, predictions):
    grid, style, density = np.array([r.cell for r in rows]).T
    target = np.eye(len(DENSITY))[density]
    actual = np.array([r.k for r in rows])
    truth_cdf = K[None, :] >= actual[:, None]
    result = {}
    for name, (p_d, p_k) in predictions.items():
        d = p_d[grid, style]
        k = p_k[grid, style, density]
        marginal = np.einsum("nd,ndk->nk", d, p_k[grid, style])
        # Ranked probability scores remain finite for held-out counts never seen in training.
        result[name] = np.stack(
            [
                ((d - target) ** 2).sum(1),
                -np.log(d[np.arange(len(rows)), density]),
                ((k.cumsum(1) - truth_cdf) ** 2).sum(1),
                ((marginal.cumsum(1) - truth_cdf) ** 2).sum(1),
                abs(k @ K - actual),
                abs(marginal @ K - actual),
                (k[np.arange(len(rows)), actual] == 0).astype(float),
            ],
            axis=1,
        )
    return result


def summarize(rows, metrics):
    names = [
        "density_brier",
        "density_nll",
        "conditional_crps",
        "marginal_crps",
        "conditional_mean_mae",
        "marginal_mean_mae",
        "unsupported_count_rate",
    ]
    weights = group_weights(rows)
    groups, index = np.unique([r.group for r in rows], return_inverse=True)
    output = {
        "pages": len(rows),
        "groups": len(groups),
        "max_group_pages": int(np.bincount(index).max()),
    }
    for model, m in metrics.items():
        if not np.isfinite(m).all():
            raise ValueError("Nonfinite score")
        output[model] = {
            level: dict(zip(names, v.tolist(), strict=True))
            for level, v in (("group", np.average(m, axis=0, weights=weights)), ("page", m.mean(0)))
        }
    contrasts = [("grid", "pooled"), ("grid_style", "grid"), ("grid_style", "pooled")]
    if "deployed_cluster" in metrics:
        contrasts.append(("grid", "deployed_cluster"))
    rng = np.random.default_rng(20261227)
    # Resample entire groups as units. In LOGO these quantify heterogeneity of
    # fixed predictions, not the uncertainty of refitting the prior.
    freq = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), 5000)
    for new, base in contrasts:
        deltas = np.zeros((len(groups), len(names)))
        np.add.at(deltas, index, (metrics[new] - metrics[base]) * weights[:, None])
        q = np.quantile(freq @ deltas / len(groups), [0.025, 0.975], axis=0).T
        output[new + " minus " + base] = dict(zip(names, q.tolist(), strict=True))
    return output


def evaluate(train, val):
    if {r.group for r in train} & {r.group for r in val}:
        raise ValueError("Overlap in isolation groups")
    folds = {}
    for r in train:
        folds.setdefault(r.group, []).append(r)
    evaluations = {}
    truth = []
    for group, test in folds.items():
        fitting = [r for r in train if r.group != group]
        fitted = fit(histogram(fitting, group_weights(fitting)))
        truth.extend(test)
        for method, arr in score(test, fitted).items():
            evaluations.setdefault(method, []).append(arr)
    fitted = fit(histogram(train, group_weights(train)))
    # Full-release cluster weights are fitted on all train pages, including
    # secondary sheets. They are a valid comparator only on outside validation.
    weighted = histogram(train, [r.weight for r in train])
    fitted["deployed_cluster"] = fit(weighted)["deployed_density"]
    return {
        "leave_group_out": summarize(truth, {k: np.vstack(a) for k, a in evaluations.items()}),
        "validation": summarize(val, score(val, fitted)),
    }


def correlation(joint, feature):
    mass = joint.sum((1, 2, 3))
    if not np.all(mass > 0):
        raise ValueError("Both grid states are required for correlations")
    conditional = (joint * feature).sum((1, 2, 3)) / mass
    mean = conditional @ mass
    std = math.sqrt((joint * (feature - mean) ** 2).sum())
    return {
        "no_grid": float(conditional[0]),
        "grid": float(conditional[1]),
        "rho": float((conditional[1] - conditional[0]) * math.sqrt(mass.prod()) / std)
        if std > 0
        else None,
    }


def describe(joint):
    p = joint.sum(-1)
    nz = p[p > 0]
    return {
        "cell": p.tolist(),
        "effective_cells": float(np.exp(-nz @ np.log(nz))),
        "sparse_grid": float(p[1, :, 0].sum()),
        "k": correlation(joint, K),
        "density": correlation(joint, BINS),
        "semi": correlation(joint, (np.arange(len(STYLE)) == 1)[None, :, None, None]),
    }


def role_contrasts(records):
    """Decompose the grid-associated inventory shift by structural role."""
    data = {}
    fronts = [r for r in records if r.staged_role == "F"]
    for requirement in ("all", "confirmed_grid", "confirmed_grid_style"):
        rows = [
            r
            for r in fronts
            if requirement == "all"
            or (
                r.has_freight_table_v2 is not None
                and (requirement == "confirmed_grid" or r.form_style_v2 is not None)
            )
        ]
        labels, _ = read(rows)
        grid = np.array([r.grid for r in labels], bool)
        weights = group_weights(labels)
        counts = [Counter(leaf.structural_role for leaf in row.leaves) for row in rows]
        roles = sorted({role for c in counts for role in c})
        raw = np.array([[c[role] for role in roles] for c in counts])
        diff = np.average(raw[grid], weights=weights[grid], axis=0) - np.average(
            raw[~grid], weights=weights[~grid], axis=0
        )
        data[requirement] = dict(
            pages=len(rows),
            groups=len({r.group for r in labels}),
            shift=float(diff.sum()),
            differences=dict(zip(roles, diff.tolist(), strict=True)),
        )
    return data


def analyze_support(train, effective, val, traces):
    weights = group_weights(train)
    group = histogram(train, weights)
    prior = fit(group)
    deploy_counts = fit(histogram(train, [r.weight for r in train]))["deployed_density"][1]
    obs = np.zeros(CELL)
    for r in traces:
        obs[
            int(r["grid"]), g.FORM_STYLES.index(r["style"]), g.DENSITY_BUCKETS.index(r["density"])
        ] += 1
    grid = obs.sum((1, 2)) / obs.sum()
    independent = grid[:, None, None] * STYLE[None, :, None] * DENSITY[None, None, :]
    grid_density, grid_counts = prior["grid"]
    coupled = rake(grid_density[:, 0], (grid, DENSITY))
    coupled_style = rake(normalized(group.sum((2, 3)) + STYLE), (grid, STYLE))
    fitted = prior["grid_style"]
    # Preserve the external grid and style choices. Only couple density to them.
    ext = (grid[:, None] * STYLE[None, :]).reshape(-1)
    matched = rake(fitted[0].reshape(len(ext), -1), (ext, DENSITY)).reshape(CELL)
    # Fit style from grid and refine the coupling of all three controls.
    style_given_grid = normalized(group.sum((2, 3)) + STYLE)
    all_matched = rake(fitted[0] * style_given_grid[:, :, None], (grid, STYLE, DENSITY))
    models = {
        "independent": independent[..., None] * deploy_counts,
        "condition_k_only": independent[..., None] * grid_counts,
        "coupled_grid": (coupled[:, None, :] * STYLE[None, :, None])[..., None] * grid_counts,
        "coupled_grid_and_style": (
            coupled[:, None, :] * coupled_style[:, :, None] / grid[:, None, None]
        )[..., None]
        * grid_counts,
        "conditional_density": (fitted[0] * ext.reshape(2, -1, 1))[..., None] * fitted[1],
        "fixed_grid_style": matched[..., None] * fitted[1],
        "fixed_margins": all_matched[..., None] * fitted[1],
    }
    fields = []
    for cell in np.ndindex(CELL):
        members = [r for r in train if r.cell == cell]
        fields.append(
            dict(
                grid=bool(cell[0]),
                style=g.FORM_STYLES[cell[1]],
                density=g.DENSITY_BUCKETS[cell[2]],
                training=len(members),
                groups=len({r.group for r in members}),
                style_grants=sum(r.style_granted for r in members),
                grid_grants=sum(r.grid_granted for r in members),
                both_grants=sum(r.grid_granted and r.style_granted for r in members),
                replay=int(obs[cell]),
            )
        )
    for name, rows in [("train", train), ("val", val), ("effective", effective)]:
        for label, w in [("page", np.ones(len(rows))), ("group", group_weights(rows))]:
            models[f"{name}_{label}"] = histogram(rows, w) / w.sum()
        if name != "val":
            w = np.array([r.weight for r in rows])
            models[f"{name}_cluster"] = histogram(rows, w) / w.sum()
    return dict(
        cells=fields,
        distributions={k: describe(p) for k, p in models.items()},
        replay_grid=grid.tolist(),
    )


def trace_rows(paths):
    data = []
    for path in paths:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["topology_mode"] == "mode_a_lm":
                data.append(
                    dict(
                        id=row["packet_id"],
                        grid=row["requested_freight_grid"],
                        style=row["requested_form_style"],
                        density=row["requested_density"],
                    )
                )
    if not data or len({r["id"] for r in data}) != len(data):
        raise ValueError("Need distinct replay requests")
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--traces", type=Path, required=True, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    file_paths = [args.dataset / f"{s}_pages.jsonl" for s in ("train", "val")] + args.traces
    hashes = {}
    for p in file_paths:
        with p.open("rb") as f:
            hashes[str(p)] = hashlib.file_digest(f, "sha256").hexdigest()
    training = load_compiled_v8_split(args.dataset, "train")
    validation = load_compiled_v8_split(args.dataset, "val")
    train, effective = read(training)
    val, _ = read(validation)
    results = evaluate(train, val)
    results["inputs"] = hashes
    results["support"] = analyze_support(train, effective, val, trace_rows(args.traces))
    results["role_contrasts"] = {
        "train": role_contrasts(training),
        "val": role_contrasts(validation),
    }
    with args.out.open("x") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
