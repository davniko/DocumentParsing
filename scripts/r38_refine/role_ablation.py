"""Audit information lost or gained if visual kind is omitted from the loss.

This is a non-authorizing view of a certified field dataset. Never infer
kind from role, change a physical validation rule or turn unobserved trailing
positions into empty slots. No change to the original target bytes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

from scripts.r38_supervision.store import ROOT, check, code, encode, publish, read_checked, sha

from . import cardinality, dataset, masks, rectangle_review, screen
from . import local_certificate_audit as audit


def without_kind(data):
    """Return a fresh region loss mask for a no-kind experiment.

    The canonical ordering, evidence, labels, permissions, other losses and
    conditioning remain with the source. Never feed an excluded label back
    as a feature or a clamped diffusion state in the experiment.
    """
    masks.validate(data)
    return [dict(t["mask"], region_kind=False) for t in data["regions"]]


def _bracket(n):
    if n == 0:
        return "zero"
    if n <= 2:
        return "one_two"
    if n <= 5:
        return "three_five"
    return "six_plus"


def _measure(data, role, proof):
    trial = without_kind(data)
    n = len(data["region_order"])
    regions = data["regions"][:n]
    erased = set(proof["erased"]) if proof else set()
    tracks = set(proof["erased_tracks"]) if proof else set()
    check(
        erased <= set(data["region_order"])
        and tracks <= set(masks.TABLES)
        and all(
            not any(t["mask"].values())
            for rid, t in zip(data["region_order"], regions, strict=True)
            if rid in erased
        )
        and all(not any(t["mask"].values()) for name in tracks for t in data["tables"][name]),
        "Wrong exclusion ledger",
    )
    c = Counter(
        pages=1, faces=int(role == "F"), represented=n, unobserved_tail=masks.REGION_COUNT - n
    )
    groups = defaultdict(Counter)
    located = defaultdict(Counter)
    primary = set()
    strict = set()
    for t in regions:
        v = t["values"]
        r = v["semantic_role"]
        k = v["region_kind"]
        box = all(t["mask"][x] for x in masks.XY)
        both = r is not None and k is not None
        c["box"] += int(box)
        c["role"] += int(r is not None)
        c["both"] += int(both)
        c["role_only"] += int(r is not None and k is None)
        c["kind_only"] += int(k is not None and r is None)
        c["role_and_box"] += int(r is not None and box)
        c["both_and_box"] += int(both and box)
        c["all16"] += int(all(t["mask"].values()))
        c["remaining15"] += int(all(v[f] is not None for f in masks.REGION if f != "region_kind"))
        if both:
            groups[r][k] += 1
            if box:
                located[r][k] += 1
                strict.add(r)
        if r and box:
            primary.add(r)
    for name in ("role", "both", "role_and_box", "both_and_box", "all16", "remaining15", "box"):
        c["with_" + name] = int(c[name] > 0)
        c["all_proposed_" + name] = int(c[name] == n)
    c["three_core_role_and_box"] = int(role == "F" and primary >= cardinality.CORE)
    c["three_core_both_and_box"] = int(role == "F" and strict >= cardinality.CORE)
    c["all_table_usage_known"] = int(
        all(t["mask"]["used"] for v in data["tables"].values() for t in v)
    )
    c["all_active_starts_known"] = int(
        all(
            t["values"]["used"] is False or t["mask"]["x_start"]
            for v in data["tables"].values()
            for t in v
        )
    )
    c["freight_measured_pages"] = int(any(t["mask"]["x_start"] for t in data["tables"]["freight"]))
    c["freight_measured_starts"] = sum(t["mask"]["x_start"] for t in data["tables"]["freight"])
    if proof:
        c["erasure/" + _bracket(len(erased))] += 1
        if not erased:
            c["zero_erased_tracks_too"] += int(not tracks)
            c.update("zero/issue/" + issue for issue in proof["issues"])
            if len(proof["issues"]) == 1:
                c["zero/sole/" + proof["issues"][0]] += 1
            c["zero/joint_wall"] += int(bool(proof.get("wall") and proof["wall"]["resolved"]))
            c["zero/precise_page_role"] += int(data["conditioning"]["mask"]["page_role"])
        if "unresolved_type_cap" in proof["issues"]:
            c["cap"] += 1
            c["cap_no_role_disagreement"] += int(not proof["cells"]["disputed_roles"])
            c["cap_no_observed_role_gaps"] += int(c["role"] == n)
            c["cap_masked_role_at_most_limit"] += int(n - c["role"] <= screen.UNKNOWN_SLOT_LIMIT)
            c["cap_masked_both_at_most_limit"] += int(n - c["both"] <= screen.UNKNOWN_SLOT_LIMIT)
    return c, groups, located, sha(encode(trial))


def _ambiguity(hist):
    return dict(
        observed_roles=len(hist),
        pairs=sum(c.total() for c in hist.values()),
        multi_kind_roles=sum(len(c) > 1 for c in hist.values()),
        minimum_mismatches=sum(c.total() - max(c.values()) for c in hist.values()),
        by_role=dict(hist),
    )


def _inspect(inputs, base, meta, local, src, final):
    prior = meta["files"].copy()
    new = src["files"].copy()
    manifest = audit._rows(base, "manifest.jsonl", prior)
    index = audit._rows(local, "index.jsonl", new)
    check(manifest.keys() == index.keys() == inputs.pages.keys(), "Incomplete assessment roster")
    bills = audit._canonical(read_checked(local / "bills.jsonl", new.pop("bills.jsonl")))
    read_checked(local / "coverage.jsonl", new.pop("coverage.jsonl"))
    counts = defaultdict(Counter)
    matrix = defaultdict(Counter)
    boxes = defaultdict(Counter)
    checks = []
    seen = set()
    for number, keys in enumerate(inputs.blocks):
        inherited = audit._Slices(base, number, prior)
        extra = audit._Slices(local, number, new)
        for k in keys:
            check(k not in seen, "Duplicate primary")
            seen.add(k)
            row, item = manifest[k], index[k]
            audit._entry(row, item, base.name, local.name, True)
            scope = item["scope"]
            proof = None
            if scope == "base":
                payload = inherited.read(row["route"], k, item["target"])
            else:
                trace = extra.read("proofs", k, item["trace"])
                if scope == "held":
                    continue
                proof = trace["proof"]
                payload = extra.read("cells", k, item["target"])
                audit._local(row, payload, proof, final)
            check(
                payload["field_supervision_approved"] is final
                and all(payload[name] is False for name in audit.certify._DENY)
                and payload["training_approved"] is False
                and row["training_approved"] is False,
                "This ablation requires a field-only source",
            )
            c, g, b, pin = _measure(payload["targets"], row["role"], proof)
            for name in (
                "all",
                scope,
                row["role"],
                scope + "/" + row["role"],
                row["annotation_lane"],
            ):
                counts[name].update(c)
            if proof is None or (not proof["erased"] and not proof["erased_tracks"]):
                for cut in ("no_explicit_erasure", "no_explicit_erasure/" + row["role"]):
                    counts[cut].update(c)
            for key, vals in g.items():
                matrix[key].update(vals)
            for key, vals in b.items():
                boxes[key].update(vals)
            checks.append(
                dict(
                    sha256=k[0],
                    page_index=k[1],
                    target_sha256=item["target"]["sha256"],
                    mask_sha256=pin,
                    training_approved=False,
                    inventory_approved=False,
                )
            )
        inherited.finish()
        extra.finish()
    expected = bills["breakdown"]["eligible"]["combined"]
    check(
        not new
        and not prior
        and seen == set(inputs.s.work)
        and all(index[k]["scope"] == "held" for k in index.keys() - seen)
        and counts["all"]["pages"] == expected["tiers"]["issued"]["pages"]
        and counts["all"]["both_and_box"] == expected["cells"]["typed_box"]
        and counts["all"]["both"] == expected["cells"]["typed"]
        and counts["all"]["box"] == expected["cells"]["box"]
        and counts["all"]["represented"] == expected["cells"]["proposed"],
        "Inconsistent certified field totals",
    )
    return checks, dict(
        population=dict(counts), paired=_ambiguity(matrix), positioned=_ambiguity(boxes)
    )


def run(mode, through, digest, final):
    pins = code(sys.modules[__name__], *rectangle_review.modules())
    cert, review, obs, base, meta, _, local, src = rectangle_review._parents(through, digest, final)
    checks, report = _inspect(obs.inputs, base, meta, local, src, final)
    check(
        pins == code(sys.modules[__name__], *rectangle_review.modules())
        and meta["census"] == dataset.inventory(obs.inputs, through, final)
        and read_checked(cert / "summary.json", digest) == encode(review),
        "Ablation source drift",
    )
    dest = ROOT / f"{'role-ablation' if final else 'role-inspection'}-{through:05d}"
    if dest.exists():
        check(audit._files(dest) <= {"checks.jsonl", "report.jsonl"}, "Unexpected ablation file")
    pin = publish(
        mode,
        dest,
        dict(checks=checks, report=[report]),
        code=pins,
        parents={cert.name: digest},
        through=through,
        final=final,
        use="loss_ablation_diagnostic_only",
        inventory_approved=False,
        field_supervision_approved=False,
    )
    print(json.dumps(dict(receipt=pin, counts=report["population"]["all"])))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--sha256", dest="digest", required=True)
    parser.add_argument("--final", action="store_true")
    run(**vars(parser.parse_args()))
