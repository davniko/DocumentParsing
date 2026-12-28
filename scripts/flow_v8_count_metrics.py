"""Reproduce the Stage C topology diagnostics from paired JSONL draws, including failures."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import pairwise
from pathlib import Path

from document_ocr.synthesis.flow_v8 import grammar as g
from document_ocr.synthesis.flow_v8.compiler import load_compiled_v8_split
from document_ocr.synthesis.flow_v8.compositional import _NAMED_REPEATS
from document_ocr.synthesis.flow_v8.tree_codec import canonicalize_tree


def sibling_links(node):
    """Ordered axis and roles of adjacent direct leaf siblings, ignoring whitespace."""
    children = [c for c in node.children if c.kind != "spacer"]
    for a, b in pairwise(children):
        if a.kind == b.kind == "leaf" and g.OCCUPIED_UNKNOWN_ROLE not in (a.role, b.role):
            yield node.kind, a.role, b.role
    for child in children:
        yield from sibling_links(child)


def trusted(rec):
    roles = {
        i: r.structural_role
        if r.role_provenance_tier in ("v2_granted", "reader_agreed")
        else g.OCCUPIED_UNKNOWN_ROLE
        for i, r in enumerate(rec.leaves)
    }
    tokens = g.encode_record_to_tokens(rec)[: g.HEADER_LEN]
    tokens += g.encode_tree_body_tokens(canonicalize_tree(rec.tree), roles)
    return g.decode_tokens_to_topology([*tokens, g.EOS_ID])


class Reference:
    def __init__(self, train, val):
        self.bodies = set()
        self.motifs = set()
        self.links = set()
        self.named = Counter()
        self.oracle = {}
        self.trained_counts = set()
        self.front_counts = set()
        self.conditions = set()
        for rec in train:
            k = len(rec.leaves)
            self.trained_counts.add(k)
            if rec.staged_role != "F":
                continue
            self.front_counts.add(k)
            prompt = g.resolve_record_conditions(rec)
            self.conditions.add((prompt.form_style, prompt.has_freight_grid, k))
            tokens = g.encode_record_to_tokens(rec)
            self.bodies.add(tuple(tokens[g.HEADER_LEN :]))
            topo = trusted(rec)
            self.links.update(sibling_links(topo.tree))
            self.motifs.update(g.extract_subtree_motifs(topo.tree))
            for role, n in Counter(topo.leaf_roles).items():
                self.named[role] = max(n, self.named[role])
        for rec in val:
            if rec.staged_role == "F":
                self.oracle[rec.page_key] = trusted(rec)

    def support(self, row):
        k = row["k"]
        if (row["style"], row["grid"], k) in self.conditions:
            return "joint"
        if k in self.front_counts:
            return "front"
        if k in self.trained_counts:
            return "secondary"
        return "unobserved"


def calculate(ref, rows):
    """Requests are the denominator. Eligibility never depends on observing the success."""
    totals = Counter(n=len(rows))
    inventory = set()
    bodies = set()
    errors = Counter()
    for row in rows:
        k = row["k"]
        supported = row["support"] > 0
        actual = sum(i in g.LEAF_ALL_IDS for i in row["tokens"])
        bucket = g.density_bucket_for_leaf_count(actual, "cover_bl")
        status = not row["errors"]
        match = bucket == row["density"]
        totals["valid"] += status
        totals["density"] += match
        totals["joint"] += status and match
        totals[row["density"]] += 1
        totals["joint_" + row["density"]] += status and match
        totals["exact_count"] += actual == k
        totals["abs_count_error"] += abs(k - actual)
        totals["supported"] += supported
        totals["joint_supported"] += status and match and supported
        totals["joint_unsupported"] += status and match and not supported
        totals["short"] += actual <= 8
        errors.update(row["errors"])
        if row["panel"] == "oracle":
            reference = ref.oracle[row["id"]]
            wanted = Counter(reference.leaf_roles)
            wanted.pop(g.OCCUPIED_UNKNOWN_ROLE, None)
            real_links = Counter(sibling_links(reference.tree))
            totals["real_roles"] += wanted.total()
            totals["real_links"] += real_links.total()
        if any(s.startswith("parse_error") for s in row["errors"]):
            continue
        topology = g.decode_tokens_to_topology(row["tokens"])
        roles = Counter(topology.leaf_roles)
        links = Counter(sibling_links(topology.tree))
        if row["panel"] == "oracle":
            totals["roles_recovered"] += (wanted & roles).total()
            totals["links_recovered"] += (real_links & links).total()
            totals["both_ports"] += bool(roles["port_loading"] and roles["port_discharge"])
        if not status:
            continue
        body = tuple(row["tokens"][g.HEADER_LEN :])
        inventory.add(tuple(sorted(roles.items())))
        bodies.add(body)
        totals["train_body"] += body in ref.bodies
        totals["new_named_repeat"] += any(
            n > max(1, ref.named[r]) for r, n in roles.items() if r in _NAMED_REPEATS
        )
        totals["booking_repeat"] += roles["booking_ref"] > 1
        totals["page_repeat"] += roles["page_number"] > 1
        totals["adjacencies"] += links.total()
        totals["familiar_adjacencies"] += sum(n for key, n in links.items() if key in ref.links)
        totals["delivery_agent"] += roles["delivery_agent"] > 0
        totals["with_motif"] += bool(set(g.extract_subtree_motifs(topology.tree)) & ref.motifs)
    return dict(
        **totals, unique_bodies=len(bodies), unique_inventories=len(inventory), errors=dict(errors)
    )


def summarize(ref, draws):
    by_panel = {}
    for row in draws:
        attempts = by_panel.setdefault(row["panel"], {}).setdefault(row["id"], {})
        if row["attempt"] in attempts:
            raise ValueError(f"Duplicate draw {row['id']}")
        attempts[row["attempt"]] = row
    result = {}
    for panel, groups in by_panel.items():
        first = []
        selected = []
        both = []
        for pair in groups.values():
            if set(pair) != {1, 2}:
                raise ValueError("Both attempts must be retained")
            if any(pair[1][k] != pair[2][k] for k in ("grid", "style", "density")):
                raise ValueError("Controls changed between attempts")
            first.append(pair[1])
            selected.append(pair[1] if not pair[1]["errors"] else pair[2])
            both.extend((pair[1], pair[2]))
        result[panel] = dict(
            first=calculate(ref, first),
            first_valid=calculate(ref, selected),
            all=calculate(ref, both),
        )
    return result


def exact_support(ref, draws):
    """Disjoint first-attempt support classes. Include failed proposals."""
    groups = {}
    for row in draws:
        if row["attempt"] == 1:
            groups.setdefault(row["panel"], {}).setdefault(ref.support(row), []).append(row)
    return {
        panel: {label: calculate(ref, rows) for label, rows in strata.items()}
        for panel, strata in groups.items()
    }


def extensions(reference, intervention):
    """Count fields emitted where an unrestricted draw would have closed the root."""

    def first(rows):
        return [r for r in rows if r["attempt"] == 1 and r["panel"] == "replay"]

    counts = Counter()
    extra = Counter()
    ancillary = {"other_static_box", "other_ref_box", "legal_prose", "page_number"}
    for before, after in zip(first(reference), first(intervention), strict=True):
        if any(before[k] != after[k] for k in ("id", "seed", "style", "grid", "density", "k")):
            raise ValueError("Unpaired draws")
        prev, now = before["tokens"], after["tokens"]
        if after["errors"] or prev == now or prev[-2:] != [g.CLOSE_ID, g.EOS_ID]:
            continue
        prefix = prev[:-2]
        if now[: len(prefix)] != prefix:
            continue
        fields = [g.ID_TO_LEAF_ROLE[t] for t in now[len(prefix) :] if t in g.ID_TO_LEAF_ROLE]
        if fields:
            counts["extensions"] += 1
            counts["fields"] += len(fields)
            counts["ancillary_only"] += set(fields) <= ancillary
            extra.update(fields)
    return dict(**counts, extra_roles=dict(extra))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--draws", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ref = Reference(*(load_compiled_v8_split(args.dataset, s) for s in ("train", "val")))
    summaries = {}
    for path in args.draws:
        if path.stem in summaries:
            raise ValueError(f"Duplicate model ID {path.stem}")
        draws = [json.loads(i) for i in path.read_text().splitlines()]
        result = summarize(ref, draws)
        result["exact_support"] = exact_support(ref, draws)
        if "-root" in path.stem:
            control = path.with_name(path.stem.split("-root")[0] + ".jsonl")
            result["extensions"] = extensions(
                [json.loads(i) for i in control.read_text().splitlines()], draws
            )
        summaries[path.stem] = result
    args.output.write_text(json.dumps(summaries, indent=2) + "\n")


if __name__ == "__main__":
    main()
