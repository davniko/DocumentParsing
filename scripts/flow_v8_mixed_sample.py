"""Measure joint generation and exact tree reconstruction without using the renderer.

Three matched samplers use one fixed integer body length and controls per request.
No token repair or retries. The constrained prefix path filters next-token choices
to those with a complete structural suffix of the remaining length.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from collections import Counter
from functools import cache, lru_cache
from pathlib import Path

import numpy as np
import torch

from document_ocr.synthesis.flow_v8 import grammar as g
from document_ocr.synthesis.flow_v8.flow_model import SubtreeFlowDiTConfig
from document_ocr.synthesis.flow_v8.packets import _cover_compartment_errors
from document_ocr.synthesis.flow_v8.tree_codec import (
    canonicalize_tree,
    flatten_tree_unbounded,
    resolve_tree_boxes,
)
from scripts.flow_v8_mixed_feasibility import (
    EVENTS,
    INTERVALS,
    KNOWN,
    MASK,
    PREFIX,
    RANDOM,
    SYMBOL,
    UNIT,
    Mixed,
    allocate,
    covers,
    pack,
)

BODY_LIMIT = g.MAX_SEQ_LEN - g.HEADER_LEN - 1


@cache
def frame_lengths(depth: int, occupied: int) -> frozenset[int]:
    """With a branch open, how many body tokens can legally end this frame?

    The prospective children may be ordinary leaves or alternating splits.
    Spacers have the same cost as leaves. Any suffix using a spacer can use
    a leaf at that position, with identical length and legal shape.
    """
    if depth < 1 or depth > g.MAX_TREE_DEPTH or not 0 <= occupied <= g.MAX_BRANCH_CHILDREN:
        raise ValueError("Invalid frame")
    child = {1}
    if depth < g.MAX_TREE_DEPTH:
        child.update(1 + k for k in frame_lengths(depth + 1, 0))
    lengths = set()
    costs = {1}  # CLOSE
    for used in range(occupied, g.MAX_BRANCH_CHILDREN + 1):
        if used >= 2:
            lengths.update(costs)
        costs = {a + b for a in costs for b in child if a + b <= BODY_LIMIT}
    return frozenset(lengths)


@lru_cache(maxsize=16384)
def fits(counts: tuple[int, ...], remaining: int) -> bool:
    if remaining < 0:
        return False
    if not counts:
        return remaining == 0
    return any(
        n <= remaining and fits(counts[:-1], remaining - n)
        for n in frame_lengths(len(counts), counts[-1])
    )


def eligible(fsm, remaining):
    """Advance exactly one complete token with space reserved for all ancestors."""
    counts = tuple(frame.n_children for frame in fsm.stack)
    plus = (*counts[:-1], counts[-1] + 1) if counts else ()
    can_open = (
        len(counts) < g.MAX_TREE_DEPTH
        and (not counts or counts[-1] < g.MAX_BRANCH_CHILDREN)
        and fits((*plus, 0), remaining - 1)
    )
    can_close = bool(counts) and fits(counts[:-1], remaining - 1)
    can_leaf = bool(counts) and counts[-1] < g.MAX_BRANCH_CHILDREN and fits(plus, remaining - 1)
    return [
        tok
        for tok in fsm.allowed_next_tokens()
        if tok in SYMBOL
        and (
            tok not in g.ID_TO_LEAF_ROLE
            or fsm.role_counts[g.ID_TO_LEAF_ROLE[tok]]
            < g.GENERATION_ROLE_CAPS.get(g.ID_TO_LEAF_ROLE[tok], 1)
        )
        and (
            can_open
            if tok in (g.OPEN_V_ID, g.OPEN_H_ID)
            else can_close
            if tok == g.CLOSE_ID
            else can_leaf
        )
    ]


def check_stream(header, body):
    ids = [*header, *body, g.EOS_ID]
    okay, _ = g.verify_syntax_reachability(ids)
    if not okay:
        return None, False
    topo = g.decode_tokens_to_topology(ids)
    policy = g.CanonicalTreeSyntaxFSM(enforce_generation_policy=True)
    for token in ids:
        if token not in policy.allowed_next_tokens():
            return topo, False
        if token in g.ID_TO_LEAF_ROLE:
            role = g.ID_TO_LEAF_ROLE[token]
            if policy.role_counts[role] >= g.GENERATION_ROLE_CAPS.get(role, 1):
                return topo, False
        policy.step_token(token)
    return topo, True


def boxes(tree):
    by_index = resolve_tree_boxes(tree, UNIT)
    return np.array([by_index[i] for i in range(len(by_index))])


def iou(x, y):
    lo = np.maximum(x[:, :2], y[:, :2])
    hi = np.minimum(x[:, 2:], y[:, 2:])
    intersection = np.maximum(hi - lo, 0).prod(-1)
    union = (x[:, 2:] - x[:, :2]).prod(-1) + (y[:, 2:] - y[:, :2]).prod(-1) - intersection
    return (intersection / union).mean()


def roundtrip(records, panel):
    errors = []
    reordered = 0
    for row, h, ids, y in zip(records, panel.header, panel.ids, panel.target, strict=True):
        live = ids != g.PAD_ID
        body = ids[live].tolist()
        decoded, _ = check_stream(h.tolist(), body)
        if decoded is None:
            raise ValueError("Corpus sequence failed syntax")
        rec = allocate(decoded, body, y[live])
        # Source leaf indices follow region order. The grammar assigns new
        # indices in DFS order. Align independently of the box locations.
        canonical = canonicalize_tree(row.tree)
        order = flatten_tree_unbounded(canonical).node_leaf_idx
        order = order[order >= 0]
        if not np.array_equal(np.sort(order), np.arange(len(row.leaves))):
            raise ValueError("Incomplete source leaf mapping")
        if tuple(row.leaves[i].structural_role for i in order) != decoded.leaf_roles:
            raise ValueError("Lost role identity on roundtrip")
        reordered += int(not np.array_equal(order, np.arange(len(order))))
        errors.append(float(np.abs(boxes(rec) - boxes(canonical)[order]).max()))
    return dict(records=len(errors), max_error=max(errors), reordered=reordered)


@torch.inference_mode()
def sample(model, header, live, seed, route, known=None, constrain=False):
    """All components evolve together, without access to the true parent array."""
    if (known is not None) != (route == KNOWN) or (constrain and route != PREFIX):
        raise ValueError("Invalid sampling path")
    starts = time.perf_counter()
    generator = torch.Generator().manual_seed(seed)
    state = torch.randn(live.shape, generator=generator)
    arrival = torch.rand(live.shape, generator=generator)
    u = torch.rand((*live.shape, len(EVENTS)), generator=generator, dtype=torch.float64)
    gumbel = -torch.log(-torch.log(u.clamp_min(torch.finfo(u.dtype).tiny)))
    current = known.clone() if route == KNOWN else torch.where(live, MASK, g.PAD_ID)
    pos = torch.arange(live.shape[1])[None, :]
    length = live.sum(1, keepdim=True)
    if constrain:
        machines = []
        for row in header.tolist():
            fsm = g.CanonicalTreeSyntaxFSM(enforce_generation_policy=True)
            for tid in row:
                fsm.step_token(tid)
            machines.append(fsm)
    interventions = Counter()
    failures = set()
    for step in range(INTERVALS):
        t = torch.full((len(header), 1), step / INTERVALS)
        logits, velocity = model(header, current, state, t, torch.full((len(header),), route))
        state += velocity / INTERVALS
        if route == KNOWN:
            continue
        reveal = (
            arrival < ((step + 1) / INTERVALS)
            if route == RANDOM
            else pos < length * (step + 1) // INTERVALS
        )
        reveal &= current == MASK
        scored = logits[reveal].double() + gumbel[reveal]
        if not torch.isfinite(scored).all():
            raise ValueError("Nonfinite event probabilities")
        choices = scored.argmax(-1)
        if not constrain:
            current[reveal] = torch.tensor(EVENTS)[choices]
            continue
        for (i, j), scores, choice in zip(
            reveal.nonzero().tolist(), scored.numpy(), choices.tolist(), strict=True
        ):
            if i in failures:
                continue
            fsm = machines[i]
            candidates = eligible(fsm, int(length[i, 0]) - j)
            if not candidates:
                failures.add(i)
                continue
            selected = EVENTS[choice]
            if selected not in candidates:
                if selected in fsm.allowed_next_tokens():
                    interventions["length"] += 1
                elif selected in g.ID_TO_LEAF_ROLE:
                    interventions["leaf"] += 1
                else:
                    interventions["syntax"] += 1
                selected = max(candidates, key=lambda tid: scores[SYMBOL[tid]])
            current[i, j] = selected
            fsm.step_token(selected)
    if not torch.isfinite(state).all():
        raise ValueError("Nonfinite terminal coordinates")
    if set((current == MASK).any(1).nonzero().flatten().tolist()) != failures:
        raise ValueError("Incomplete trajectory")
    return (
        current,
        state,
        dict(
            failed=len(failures),
            constrained=sum(interventions.values()),
            interventions=dict(interventions),
            seconds=time.perf_counter() - starts,
        ),
    )


@torch.inference_mode()
def infill(model, panel):
    """One-step masked prediction at known points along the joint training path."""
    live = panel.ids != g.PAD_ID
    rng = torch.Generator().manual_seed(3071)
    reveal = torch.rand(live.shape, generator=rng)
    z = torch.randn(live.shape, generator=rng)
    result = []
    for step in (0, 6, 12, 18, 21, 23):
        t = torch.full((len(live), 1), step / INTERVALS)
        hidden = live & (reveal >= t)
        logits, _ = model(
            panel.header,
            panel.ids.masked_fill(hidden, MASK),
            torch.lerp(z, panel.target, t),
            t,
            torch.full((len(live),), RANDOM),
        )
        pred = torch.tensor(EVENTS)[logits.argmax(-1)]
        filled = torch.where(hidden, pred, panel.ids)
        # Compare branch, closure, spacer and occupied categories separately from names.
        # Also measure the Bayes action on structural classes after pooling leaf probabilities.
        split = SYMBOL[g.LEAF_KNOWN_IDS[0]]
        grouped = torch.cat(
            (logits[:, :, :split], logits[:, :, split:].logsumexp(-1, keepdim=True)), dim=-1
        )
        shape_pred = torch.tensor(EVENTS)[grouped.argmax(-1)]
        grouped_correct = shape_pred == panel.ids.clamp_max(g.LEAF_KNOWN_IDS[0])
        named = hidden & (panel.ids >= g.LEAF_KNOWN_IDS[0]) & (panel.ids < g.LEAF_UNK_ID)
        exact_shape = filled.clamp_max(g.LEAF_KNOWN_IDS[0]) == panel.ids.clamp_max(
            g.LEAF_KNOWN_IDS[0]
        )
        syntax = 0
        for h, row in zip(panel.header, filled, strict=True):
            okay, _ = g.verify_syntax_reachability(
                [*h.tolist(), *row[row != g.PAD_ID].tolist(), g.EOS_ID]
            )
            syntax += int(okay)
        result.append(
            dict(
                step=step,
                hidden=int(hidden.sum()),
                grouped_correct=int((grouped_correct & hidden).sum()),
                named=int(named.sum()),
                named_correct=int(((pred == panel.ids) & named).sum()),
                correct=int((exact_shape & hidden).sum()),
                syntax=syntax,
                exact=int(exact_shape.all(1).sum()),
            )
        )
    return result


def free_panel(train, seed):
    permitted = []
    for i, header in enumerate(train.header.tolist()):
        machine = g.CanonicalTreeSyntaxFSM(enforce_generation_policy=True)
        for token in header:
            if token not in machine.allowed_next_tokens():
                break
            machine.step_token(token)
        else:
            permitted.append(i)
    rows = np.asarray(permitted)
    weights = train.weights[rows]
    ix = np.random.default_rng(seed).choice(rows, 144, p=weights / weights.sum(), replace=False)
    header, ids, target = train.batch(ix)
    live = ids != g.PAD_ID
    minimum_area = []
    for h, row, y, mask in zip(header, ids, target, live, strict=True):
        body = row[mask].tolist()
        topo = g.decode_tokens_to_topology([*h.tolist(), *body, g.EOS_ID])
        b = boxes(allocate(topo, body, y[mask]))
        minimum_area.append((b[:, 2:] - b[:, :2]).prod(-1).min())
    return header, live, len(rows), float(np.median(minimum_area))


def first_failure(header, body):
    """Diagnose the first illegal structural transition in a completed sample."""
    fsm = g.CanonicalTreeSyntaxFSM()
    for tid in header:
        fsm.step_token(tid)
    for pos, tid in enumerate([*body, g.EOS_ID]):
        if tid not in fsm.allowed_next_tokens():
            if fsm.root_done:
                reason = "extra_after_root"
            elif tid == g.EOS_ID:
                reason = "unfinished"
            elif tid in (g.OPEN_V_ID, g.OPEN_H_ID):
                reason = "illegal_split"
            elif tid == g.CLOSE_ID:
                reason = "illegal_close"
            elif tid == g.SPACER_ID:
                reason = "illegal_spacer"
            else:
                reason = "illegal_leaf"
            return pos, reason
        fsm.step_token(tid)
    raise ValueError("Expected malformed body")


def score_free(model, train, seed):
    header, live, eligible_rows, reference = free_panel(train, seed)
    summary = {}
    for name, route, constrain in (
        ("parallel", RANDOM, False),
        ("prefix", PREFIX, False),
        ("grammar", PREFIX, True),
    ):
        ids, state, timing = sample(model, header, live, seed, route, constrain=constrain)
        report = Counter()
        signatures = set()
        inventories = set()
        areas = []
        missing = Counter()
        invalid = Counter()
        first_positions = []
        semantic_errors = Counter()
        for h, row, values, mask in zip(header, ids, state, live, strict=True):
            report["draws"] += 1
            body = row[mask].tolist()
            if MASK in body:
                continue
            topo, policy = check_stream(h.tolist(), body)
            if topo is None:
                pos, reason = first_failure(h.tolist(), body)
                invalid[reason] += 1
                first_positions.append(pos)
                continue
            report["syntax"] += 1
            report["token_policy"] += int(policy)
            if sum(t != g.CLOSE_ID for t in body) > SubtreeFlowDiTConfig().max_nodes:
                report["oversize"] += 1
                continue
            tree = allocate(topo, body, values[mask])
            dots = boxes(tree)
            size = dots[:, 2:] - dots[:, :2]
            if np.all(size > 0) and np.all(dots >= 0) and np.all(dots <= 1):
                report["positive"] += 1
                areas.append(float(size.prod(-1).min()))
            signatures.add(g.canonical_tree_signature(topo.tree))
            inventories.add(tuple(sorted(topo.leaf_roles)))
            match = (
                g.density_bucket_for_leaf_count(len(topo.leaf_roles), "cover_bl")
                == topo.density_bucket
            )
            sem, errors = g.validate_generated_topology(topo)
            semantic_errors.update(errors)
            needs = _cover_compartment_errors(topo, bool(topo.has_freight_grid))
            missing.update(needs)
            report["density"] += int(match)
            report["semantic"] += int(sem and policy)
            report["compartments"] += int(not needs and sem and policy)
            report["joint"] += int(not needs and sem and policy and match)
        summary[name] = dict(
            counts=dict(report),
            signatures=len(signatures),
            inventories=len(inventories),
            median_min_leaf_area=float(np.median(areas)) if areas else None,
            missing=dict(missing),
            invalid=dict(invalid),
            semantic_errors=dict(semantic_errors),
            first_illegal_body_index=float(np.median(first_positions)) if first_positions else None,
            reference_median_min_leaf_area=reference,
            generated_tokens=int(live.sum()),
            timing=timing,
            eligible_rows=eligible_rows,
        )
    return summary


def oracle(model, val):
    live = val.ids != g.PAD_ID
    truth = []
    equal = []
    for h, row, y, mask in zip(val.header, val.ids, val.target, live, strict=True):
        body = row[mask].tolist()
        topo = g.decode_tokens_to_topology([*h.tolist(), *body, g.EOS_ID])
        target = boxes(allocate(topo, body, y[mask]))
        truth.append((topo, body, target))
        equal.append(iou(boxes(topo.tree), target))

    def evaluate(ids):
        pred = []
        for noise in (370, 371, 372):
            _, out, _ = sample(model, val.header, live, noise, KNOWN, known=ids)
            pred.append(
                [
                    iou(boxes(allocate(topo, body, z[mask])), target)
                    for z, mask, (topo, body, target) in zip(out, live, truth, strict=True)
                ]
            )
        return np.mean(pred, axis=0)

    pred = evaluate(val.ids)
    unnamed = evaluate(val.ids.masked_fill(val.ids >= g.LEAF_KNOWN_IDS[0], g.LEAF_UNK_ID))
    return dict(
        iou=float(np.mean(pred)),
        equal=float(np.mean(equal)),
        pages=pred.tolist(),
        unnamed=float(np.mean(unnamed)),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    train_rows = covers(args.dataset, "train")
    val_rows = covers(args.dataset, "val")
    if {r.isolation_group_id for r in train_rows} & {r.isolation_group_id for r in val_rows}:
        raise ValueError("Cross-split isolation")
    train, val = map(pack, (train_rows, val_rows))
    summary = dict(
        train=roundtrip(train_rows, train),
        val=roundtrip(val_rows, val),
        files=json.loads((args.dataset / "manifest.json").read_text())["files"],
        runs=[],
        untrained=[],
    )
    for seed in (41, 42, 43):
        # Isolate how much of apparent validity the grammar alone can supply.
        torch.manual_seed(seed)
        initial = Mixed().eval()
        summary["untrained"].append(score_free(initial, train, seed + 713919))
        for arm in ("mixed", "geometry"):
            model = Mixed()
            saved = torch.load(
                args.output / f"{arm}-{seed}.pt", map_location="cpu", weights_only=True
            )
            training = saved["summary"]
            if training["arm"] != arm or training["seed"] != seed:
                raise ValueError("Unexpected checkpoint")
            if (
                arm == "geometry"
                and training["index_sha"] != summary["runs"][-1]["training"]["index_sha"]
            ):
                raise ValueError("Mismatched paired draws")
            model.load_state_dict(saved["model"])
            model.eval()
            run = dict(training=saved["summary"], oracle=oracle(model, val))
            if arm == "mixed":
                run.update(infill=infill(model, val), free=score_free(model, train, seed + 713919))
            summary["runs"].append(run)
            print(arm, seed, run["oracle"]["iou"], run.get("free"), flush=True)
    summary["rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with (args.output / "summary.json").open("x") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
