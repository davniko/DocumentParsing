"""CPU diagnosis of freight ownership on the Stage C sparse-grid panels."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from document_ocr.synthesis.flow_v8 import grammar as g
from document_ocr.synthesis.flow_v8.compiler import load_compiled_v8_split
from document_ocr.synthesis.flow_v8.packets import _cover_compartment_errors
from scripts.flow_v8_stage_c_placement import choose

OWNER = "freight_charges"
CARGO = "cargo_canvas"


def paths(node, path=()):
    """Record ordered child indices as well as axes. V means top to bottom here."""
    if node.kind == "leaf":
        yield node.role, path
    for i, child in enumerate(node.children):
        yield from paths(child, (*path, (node.kind, i)))


def relation(a, b):
    """The first split separating two leaves determines one spatial ordering exactly."""
    for (axis, i), (_, j) in zip(a, b, strict=False):
        if i != j:
            return {
                ("V", True): "above",
                ("V", False): "below",
                ("H", True): "left",
                ("H", False): "right",
            }[axis, i < j]
    raise ValueError("Distinct leaves must diverge")


def describe(seq):
    t = g.decode_tokens_to_topology(seq)
    roles = t.leaf_roles
    tail = roles[roles.index(CARGO) + 1 :] if CARGO in roles else ()
    places = list(paths(t.tree))
    owners = [p for name, p in places if name == OWNER]
    signs = [p for name, p in places if name == "signature"]
    canvases = [p for name, p in places if name == CARGO]
    single = len(owners) == 1
    below = single and len(canvases) == 1 and relation(owners[0], canvases[0]) == "below"
    left = single and any(relation(owners[0], s) == "left" for s in signs)
    _, errors = g.validate_generated_topology(t)
    errs = set(errors) | set(_cover_compartment_errors(t, False))
    other = errs - {"missing_freight_charges_owner_when_grid_true"}
    return dict(
        fields=len(roles),
        fcol=t.freight_cols,
        owner=bool(owners),
        single=single,
        missing_required_owner=t.has_freight_grid is True and not owners,
        below=below,
        left=left,
        signature=bool(signs),
        footer=below and left,
        payable="freight_payable" in roles,
        totals="freight_totals" in roles,
        has_cargo=bool(canvases),
        slots_after=len(tail),
        header="cargo_header" in roles,
        first=tail[0] if tail else "end" if canvases else "no_canvas",
        follows=OWNER in tail[:2],
        prose="legal_prose" in tail,
        other_errors=bool(other),
        bucket=g.density_bucket_for_leaf_count(len(roles), "cover_bl") == t.density_bucket,
        valid=not errs,
        shape=tuple(-1 if i in g.LEAF_ALL_IDS else i for i in seq[g.HEADER_LEN :]),
    )


def summarize(rows):
    out = Counter(n=len(rows))
    by_col = Counter()
    first = Counter()
    for r in rows:
        out.update(k for k, v in r.items() if v is True)
        out["joint"] += r["valid"] and r["bucket"]
        out["joint_footer"] += r["valid"] and r["bucket"] and r["footer"]
        out["only_missing"] += r["missing_required_owner"] and not r["other_errors"] and r["bucket"]
        by_col[str(r["fcol"])] += 1
        first[r["first"]] += 1
    out["unique_shape"] = len({r["shape"] for r in rows})
    return dict(out, cols=by_col, first=first)


def dimensions(rows):
    """Measure width and height in page fractions, only when assignment is unique."""
    out = {}
    for band in ("all", "2-4", "5-7", "unknown"):
        boxes = [
            d["box"]
            for d in rows
            if d["single"]
            and (
                band == "all"
                or band == ("unknown" if d["fcol"] is None else "2-4" if d["fcol"] <= 4 else "5-7")
            )
        ]
        if boxes:
            x, y, u, v = np.asarray(boxes).T
            out[band] = dict(
                n=len(boxes),
                median_xywh=np.round(np.median([x, y, u - x, v - y], axis=1), 4).tolist(),
            )
    return out


def sources(dataset):
    rs = []
    detail = []
    for rec in load_compiled_v8_split(dataset, "train"):
        if rec.staged_role != "F":
            continue
        p = g.resolve_record_conditions(rec)
        d = describe(g.encode_conditioned_record(rec, p))
        d.update(group=rec.isolation_group_id, style=p.form_style, grid=p.has_freight_grid)
        if d["single"]:
            (own,) = [leaf for leaf in rec.leaves if leaf.structural_role == OWNER]
            d["box"] = own.box
        rs.append(d)
        if (
            p.has_freight_grid
            and g.density_bucket_for_leaf_count(len(rec.leaves), "cover_bl") == "sparse"
        ):
            (own,) = [leaf for leaf in rec.leaves if leaf.structural_role == OWNER]
            detail.append(
                dict(
                    k=len(rec.leaves),
                    style=p.form_style,
                    style_v2=rec.form_style_v2,
                    grid_v2=rec.has_freight_table_v2,
                    freight=p.freight.count,
                    source=p.freight.source,
                    owner=own.role_provenance_tier,
                    kind=own.region_kind,
                    proposal_kind=own.proposal_kind,
                    linked=own.region_id
                    == rec.freight_table.owner_header_id
                    == rec.freight_table.owner_body_id,
                    box=[round(v, 4) for v in own.box],
                    box_v2=own.v2_box_complete,
                    allocated=own.v2_box_or_allocated_complete,
                    signature=d["signature"],
                    footer=d["footer"],
                )
            )
    by_count = {}
    for lo, hi in [(1, 22), (23, 24), (25, 26), (27, 32), (33, g.MAX_SEQ_LEN)]:
        for grid in (False, True):
            subset = [d for d in rs if d["grid"] == grid and lo <= d["fields"] <= hi]
            by_count[f"{lo}-{hi}/{grid}"] = dict(
                summarize(subset),
                groups=len({d["group"] for d in subset}),
                geometry=dimensions(subset),
            )
    return rs, dict(source=detail, counts=by_count)


def target(row):
    return row["panel"] in ("replay", "stress") and row["density"] == "sparse" and row["grid"]


def partition(draws, training):
    support = {(d["style"], d["fields"]) for d in training if d["grid"]}
    shapes = {d["shape"] for d in training}
    raw = []
    for row in draws:
        d = describe(row["tokens"])
        if bool(row["errors"]) == d["valid"]:
            raise ValueError("Recorded validity disagrees with recomputed gates")
        d.update(
            exact=(row["style"], row["k"]) in support,
            coarse=row["support"] > 0,
            novel=d["shape"] not in shapes,
        )
        raw.append(d)
    return dict(
        all=summarize(raw),
        supported=summarize([d for d in raw if d["exact"]]),
        coarse_only=summarize([d for d in raw if not d["exact"] and d["coarse"]]),
        unseen=summarize([d for d in raw if not d["coarse"]]),
        missing=summarize([d for d in raw if not d["owner"]]),
        passed=summarize([d for d in raw if d["valid"] and d["bucket"]]),
    )


def placement(pairs):
    """Follow original two-draw selection before conditioning on observed packet success."""
    chosen = [w for pair in pairs if (w := choose(pair)) is not None]
    final = [
        w
        for w in chosen
        if w["match"]
        and "error" not in w["clerk"]
        and w["clerk"]["conserved"]
        and not w["clerk"]["contradictions"]
    ]
    result = dict(requested=len(pairs), physical=len(chosen))
    desc = [describe(r["tokens"]) for r in final]
    for r, d in zip(final, desc, strict=True):
        if d["single"]:
            (d["box"],) = [box for name, box in r["boxes"] if name == OWNER]
    return dict(result, final=summarize(desc), geometry=dimensions(desc))


def read_ledger(top, placement_path, models):
    prompts = None
    draws = []
    pairs = []
    for name in models:
        rows = [json.loads(line) for line in (top / f"{name}-legal.jsonl").read_text().splitlines()]
        panel = [
            (
                r["id"],
                r["seed"],
                r["attempt"],
                r["k"],
                r["style"],
                r["grid"],
                r["density"],
                r["panel"],
            )
            for r in rows
        ]
        if prompts is not None and prompts != panel:
            raise ValueError("Misaligned topology draws")
        prompts = panel
        draws.extend(r for r in rows if target(r))
        if placement_path:
            lookup = {(r["id"], r["attempt"]): r["tokens"] for r in rows}
            batch = [
                json.loads(line)
                for line in (placement_path / f"{name}-legal.after.jsonl").read_text().splitlines()
            ]
            paired = {(r["id"], r["attempt"]): r["tokens"] for p in batch for r in p}
            if paired != lookup or len(batch) * 2 != len(lookup):
                raise ValueError("Placement ledger differs from saved trees")
            pairs.extend(p for p in batch if target(p[0]) and p[0]["panel"] == "replay")
    return draws, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--top", type=Path, required=True)
    parser.add_argument("--placement", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    args = parser.parse_args()
    train, report = sources(args.dataset)
    for arm in args.arms:
        names = [arm.format(seed) for seed in range(41, 44)]
        draws, pairs = read_ledger(args.top, args.placement, names)
        stats = {}
        for panel in ["replay", "stress"]:
            stats[panel] = partition(
                [r for r in draws if r["attempt"] == 1 and r["panel"] == panel], train
            )
        if args.placement:
            stats["placement"] = placement(pairs)
        report[arm] = stats
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
