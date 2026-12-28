"""Blind held-out tests of page-wide required-role constraints for occupied unknowns.

Offline diagnostic only. No imputed identities are written to the corpus.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from document_ocr.synthesis.flow_v8 import grammar as g
from document_ocr.synthesis.flow_v8.compiler import load_compiled_v8_split
from document_ocr.synthesis.flow_v8.packets import _REQUIRED_COMPARTMENTS
from document_ocr.synthesis.flow_v8.tree_codec import (
    NODE_KIND_LEAF,
    canonicalize_tree,
    flatten_tree_unbounded,
)
from scripts.flow_v8_count_sample import load_model

NAMES = tuple(g.ID_TO_LEAF_ROLE[i] for i in g.LEAF_KNOWN_IDS)
INDEX = {name: i for i, name in enumerate(NAMES)}
PORTS = ("port_loading", "port_discharge")


def required(record):
    grid = g.resolve_record_conditions(record).has_freight_grid
    if grid is None:
        raise ValueError("Missing freight control")
    return (*_REQUIRED_COMPARTMENTS, *(("freight_charges",) if grid else ()))


def census(records):
    """Distinguish disputed candidates, absent candidates and outright infeasibility."""
    status = Counter()
    by_role = Counter()
    by_reason = Counter()
    assignment_counts = Counter()
    by_cell = defaultdict(Counter)
    for rec in records:
        names = required(rec)
        known = {x.structural_role for x in rec.leaves}
        holes = [x for x in rec.leaves if x.structural_role == g.OCCUPIED_UNKNOWN_ROLE]
        missing = set(names) - known
        k = len(missing)
        n = len(holes)
        candidates = {x.proposal_role for x in holes}
        category = (
            "complete"
            if not k
            else "infeasible"
            if k > n
            else "unresolved"
            if missing - candidates
            else "proposed"
        )
        status[category] += 1
        by_role.update(missing)
        for label in missing:
            slots = [x for x in holes if x.proposal_role == label]
            if not slots:
                by_reason["no_proposal"] += 1
            elif len(slots) > 1:
                by_reason["multiple_candidates"] += 1
            else:
                x = slots[0]
                by_reason[
                    f"conflict_{int(x.reader_explicit_role_conflict)}_adverse_{int(x.reader_adverse_instance)}"
                ] += 1
        if k:
            assignment_counts[str(math.perm(n, k))] += 1
        density = g.density_bucket_for_leaf_count(len(rec.leaves), "cover_bl")
        by_cell[f"{density}_grid_{int('freight_charges' in names)}"][category] += 1
    return dict(
        pages=len(records),
        status=status,
        by_role=by_role,
        candidates=by_reason,
        possible_injections=assignment_counts,
        by_cell=by_cell,
    )


def posterior(p, missing):
    """Exact posterior for independent slot distributions conditioned on role coverage.

    The state is the subset of required names already seen. A name can be
    encountered more than once. Entries outside the requirement share a transition.
    """
    if p.ndim != 2 or not (np.isfinite(p).all() and (p > 0).all() and np.allclose(p.sum(1), 1.0)):
        raise ValueError("Need positive row probabilities")
    if len(set(missing)) != len(missing) or any(m < 0 or m >= p.shape[1] for m in missing):
        raise ValueError("Invalid obligation index")
    if len(missing) > len(p):
        raise ValueError("Insufficient candidate slots")
    base = p.argmax(1)
    if not len(missing):
        return 1.0, p.copy(), base
    n_states = 1 << len(missing)
    coarse = np.zeros(p.shape[1], int)
    coarse[list(missing)] = np.arange(1, len(missing) + 1)
    probs = np.stack([p[:, coarse == c].sum(1) for c in range(len(missing) + 1)], axis=1)
    bits = np.array([0, *[1 << i for i in range(len(missing))]])
    transitions = np.arange(n_states)[:, None] | bits[None, :]
    forward = np.zeros((len(p) + 1, n_states))
    forward[0, 0] = 1.0
    for i, prob in enumerate(probs):
        forward[i + 1] = np.bincount(
            transitions.ravel(),
            weights=(forward[i, :, None] * prob[None, :]).ravel(),
            minlength=n_states,
        )
    z = forward[-1, -1]
    if not z > 0:
        raise ArithmeticError("Zero posterior mass")
    backward = np.zeros(n_states)
    backward[-1] = 1.0
    post = np.empty_like(p)
    for i in reversed(range(len(p))):
        suffix = backward[transitions]
        evidence = forward[i] @ suffix
        post[i] = p[i] * evidence[coarse] / z
        backward = suffix @ probs[i]
    if not np.allclose(post.sum(1), 1.0) or not np.isclose(backward[0], z):
        raise ArithmeticError("Inconsistent posterior")
    # At least one witness per obligation. Select one maximizing log score
    # relative to the unconstrained optimum, leaving every free slot at its argmax.
    cost = np.log(p.max(1))[:, None] - np.log(p[:, list(missing)])
    slots, need = linear_sum_assignment(cost)
    assignment = base.copy()
    assignment[slots] = np.array(missing)[need]
    return z, post, assignment


@dataclass(frozen=True)
class Case:
    kind: str
    group: str
    tokens: tuple[int, ...]
    slots: tuple[int, ...]
    held: tuple[tuple[int, int], ...]
    missing: tuple[int, ...]
    absent: int | None


def challenges(records):
    for rec in records:
        yield from _case_rows(rec)


def _case_rows(rec):
    controls = g.resolve_record_conditions(rec)
    seq = g.encode_conditioned_record(rec, controls)
    fl = flatten_tree_unbounded(canonicalize_tree(rec.tree))
    pos = [i for i, tok in enumerate(seq) if tok in g.LEAF_ALL_IDS]
    evidence = {
        i: rec.leaves[int(j)]
        for i, j in zip(pos, fl.node_leaf_idx[fl.node_kind == NODE_KIND_LEAF], strict=True)
    }
    if any(g.ID_TO_LEAF_ROLE[seq[i]] != x.structural_role for i, x in evidence.items()):
        raise ValueError("Role identity drift")
    granted = [i for i, x in evidence.items() if x.v2_role_granted and x.semantic_role is not None]
    names = required(rec)
    visible_roles = [x.structural_role for x in evidence.values()]
    grant_names = {i: g.ID_TO_LEAF_ROLE[seq[i]] for i in granted}

    def hide(kind, targets, absent_slot=None):
        data = seq.copy()
        for i in targets:
            data[i] = g.LEAF_UNK_ID
        if absent_slot is not None:
            data[absent_slot] = g.LEAF_UNK_ID
        slots = tuple(i for i, t in enumerate(data) if t == g.LEAF_UNK_ID and i != absent_slot)
        known = {g.ID_TO_LEAF_ROLE[t] for t in data if t in g.ID_TO_LEAF_ROLE}
        held = tuple((slots.index(i), INDEX[grant_names[i]]) for i in targets)
        return Case(
            kind,
            rec.isolation_group_id,
            tuple(data),
            slots,
            held,
            tuple(INDEX[r] for r in names if r not in known),
            None if absent_slot is None else INDEX[grant_names[absent_slot]],
        )

    for i in granted:
        yield hide("required" if grant_names[i] in names else "other", (i,))
    if all(r in grant_names.values() and visible_roles.count(r) == 1 for r in PORTS):
        yield hide("ports", tuple(i for i in granted if grant_names[i] in PORTS))
    positive = [
        i for i in granted if grant_names[i] in names and visible_roles.count(grant_names[i]) == 1
    ]
    negative = [i for i in granted if grant_names[i] not in names]
    if positive and negative:
        # One uniformly selected granted obligation plus one other field per page.
        rng = np.random.default_rng(int(rec.page_key, 16))
        a, b = int(rng.choice(positive)), int(rng.choice(negative))
        yield hide("mixed", (a, b))
        # Adversarial missing owner. Its placeholder remains to preserve
        # sequence structure but it is excluded from all possible witnesses.
        yield hide("absent", (b,), a)


@torch.inference_mode()
def evaluate(model, cases):
    stats = defaultdict(Counter)
    roles = defaultdict(Counter)
    for start in range(0, len(cases), 32):
        chunk = cases[start : start + 32]
        tokens = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(q.tokens) for q in chunk], batch_first=True, padding_value=g.PAD_ID
        )
        scores = model(tokens[:, :-1])
        for i, case in enumerate(chunk):
            row = scores[i, [s - 1 for s in case.slots]][:, g.LEAF_KNOWN_IDS]
            p = row.double().softmax(-1).numpy()
            raw = p.argmax(1)
            totals = stats[case.kind]
            totals["cases"] += 1
            totals["slots"] += len(case.slots)
            totals["missing"] += len(case.missing)
            if len(case.missing) > len(p):
                totals["infeasible"] += 1
                continue
            z, prob, assignment = posterior(p, case.missing)
            totals["evaluable"] += 1
            totals["event_mass"] += float(z)
            if case.missing:
                totals["with_obligations"] += 1
                if math.perm(len(p), len(case.missing)) > 1:
                    totals["ambiguous"] += 1
            true = {j: y for j, y in case.held}
            # Exploratory equal-odds control. Is coverage already more likely
            # than its complement before we impose it? Never use as a grant.
            totals["coverage_majority"] += int(z > 0.5)
            for label, pred in (
                ("raw", raw),
                ("map", assignment),
                ("marginal", prob.argmax(1)),
                ("majority", assignment if z > 0.5 else raw),
            ):
                totals[label + "_exact"] += int(all(pred[j] == y for j, y in true.items()))
                totals[label + "_covers"] += int(set(case.missing) <= set(pred))
                if case.absent is not None:
                    totals[label + "_fabricated"] += int(case.absent in pred)
                    totals[label + "_decoy"] += int(any(pred[j] == case.absent for j in true))
                if case.kind == "ports":
                    totals[label + "_swapped"] += int(
                        [pred[j] for j in true] == list(reversed(true.values()))
                    )
            for j, y in true.items():
                for counter in [totals, *([roles[NAMES[y]]] if case.kind == "required" else [])]:
                    counter["n"] += 1
                    counter["raw"] += int(raw[j] == y)
                    counter["map"] += int(assignment[j] == y)
                    counter["marginal"] += int(prob[j].argmax() == y)
                    counter["win"] += int(assignment[j] == y and raw[j] != y)
                    counter["loss"] += int(assignment[j] != y and raw[j] == y)
                    counter["high"] += int(prob[j].max() >= 0.95)
                    counter["high_wrong"] += int(prob[j].max() >= 0.95 and prob[j].argmax() != y)
                    counter["raw_brier"] += float((p[j] @ p[j]) + 1 - 2 * p[j, y])
                    counter["posterior_brier"] += float((prob[j] @ prob[j]) + 1 - 2 * prob[j, y])
                    if y in case.missing:
                        counter["required_random_witness"] += 1 / len(p)
                        counter["required_witnesses"] += 1
    return dict(panels=stats, roles=roles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--weights", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(1)
    train, val = (
        [r for r in load_compiled_v8_split(args.dataset, p) if r.staged_role == "F"]
        for p in ("train", "val")
    )
    if {r.isolation_group_id for r in train} & {r.isolation_group_id for r in val}:
        raise ValueError("Training overlap")
    manifest_hash = hashlib.sha256((args.dataset / "manifest.json").read_bytes()).hexdigest()
    cases = list(challenges(val))
    results = dict(
        manifest=manifest_hash,
        train=census(train),
        val=census(val),
        val_groups=len({c.group for c in cases}),
    )
    with (args.out / "census.json").open("x") as stream:
        json.dump(results, stream, indent=2)
    for path in args.weights:
        summary = json.loads(path.with_suffix(".json").read_text())
        if summary["dataset_sha256"] != manifest_hash or summary["arm"] != "direct":
            raise ValueError("Need matching direct checkpoint")
        model = load_model(path, "cpu")
        start = time.perf_counter()
        report = evaluate(model, cases)
        report["seconds"] = time.perf_counter() - start
        print(path.stem, report["seconds"], report["panels"]["required"], flush=True)
        with (args.out / f"{path.stem}.json").open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
