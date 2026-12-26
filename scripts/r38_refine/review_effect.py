"""Replay a certified release without the direct attribute question on the same pages.

The counterfactual is private. Neither the omitted-question projections nor
any real text are saved. Compare final scalars after geometric invalidation.
Blind cell reviews, packet evidence, independent identity and the inventory
all remain fixed. This measures a processing effect, not label accuracy.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from itertools import batched

from scripts.r38_supervision import acquire
from scripts.r38_supervision.store import ROOT, check, code, publish, table

from . import (
    attribute_targets,
    audit,
    certify,
    dataset,
    evidence,
    layout_targets,
    masks,
    observations,
    relocalized,
)


def without_question(s, k, measured, observation, row):
    p = s.proposals[k]
    anchors = row["role_anchor"]
    d, blocks, _ = layout_targets.project(
        p, measured, observation, anchors["regions"] if anchors else None, alarm=row["header_alarm"]
    )
    if blocks:
        check(blocks == row["blocks"] and d is None, "Unexplained upstream veto")
        return None
    d, blocks, _, _ = attribute_targets.supplement(d, s, k, p, measured, observation, None)
    check(not blocks and d is not None, "Unexpected identity veto")
    alt = observation["alternate"]
    if alt and alt["changes"]:
        projected = relocalized.project(d, alt, proposal_sha256=p["proposal_sha256"])
        if projected is not None:
            d = projected
    return masks.validate(d)


def _values(data):
    for group in ("conditioning", "page"):
        for field, value in data[group]["values"].items():
            yield (group + "/" + field, None), value
    for i, rid in enumerate(data["region_order"]):
        for field, value in data["regions"][i]["values"].items():
            yield ("region/" + field, rid), value
    for name in masks.TABLES:
        for i, token in enumerate(data["tables"][name]):
            for field, value in token["values"].items():
                yield (name + "/" + field, i), value


def compare(before, after, *, valid):
    c = Counter(pages=1, valid=int(valid))
    if before is None:
        check(after is None, "Unsupported restoration")
        c["upstream_held"] = 1
        return c
    check(valid or before == after, "Invalid answer changed supervision")
    old = dict(_values(before))
    if after is None:
        c["vetoed"] = 1
        c["vetoed_masks"] = sum(v is not None for v in old.values())
        return c
    new = dict(_values(after))
    check(old.keys() == new.keys(), "Different cells in paired comparison")
    c.update(retained=1, changed=int(old != new))
    for (field, slot), v in old.items():
        w = new[field, slot]
        c["before"] += int(v is not None)
        c["after"] += int(w is not None)
        if v == w:
            continue
        change = "added" if v is None else "withdrawn" if w is None else "replaced"
        c[change] += 1
        c[change + "/" + field] += 1
        if field.split("/")[0] in masks.TABLES:
            if v is False or v == "[UNUSED]":
                c["absent_before_changed"] += 1
            if w is False or w == "[UNUSED]":
                c["absent_after_changed"] += 1
    check(c["before"] + c["added"] - c["withdrawn"] == c["after"], "Unbalanced delta")
    return c


def run(mode, through, digest, final):
    pins = code(sys.modules[__name__], *certify.modules())
    label = f"{through:05d}"
    name = ("certificate-" if final else "inspection-") + label
    root = dataset.directory(through, final)
    cert = acquire.pinned(name, digest)
    check(cert["final"] is final and cert["code"] == code(*certify.modules()), "Stale inspection")
    meta = acquire.pinned(root.name, cert["parents"][root.name])
    check(meta["through"] == through and meta["final"] is final, "Wrong release")
    obs = observations.Observations(through, meta["parents"]["observations-" + label])
    s = obs.inputs.s
    files = meta["files"]
    manifest = evidence.unique(table(root, "manifest.jsonl", files))
    unread = set(files) - {"manifest.jsonl"}
    totals = defaultdict(Counter)
    groups = defaultdict(set)
    seen = set()
    for i, batch in enumerate(batched(obs.rows(), audit.SHARD)):
        for k, m, o, row, payload in certify.read_group(root, files, unread, i, batch, manifest):
            if k not in s.attributes:
                continue
            review = s.attributes[k]
            check(k not in seen and row["attribute_call_id"] == review["call_id"], "Unbound review")
            seen.add(k)
            before = without_question(s, k, m, o, row)
            after = None
            if payload:
                disputed = any(v["placement_status"] == "disputed" for v in m["semantic"]["spans"])
                after = certify.validate_record(row, payload, final, disputed_placement=disputed)
            delta = compare(before, after, valid=review["decisions"] is not None)
            for cut in ("all", row["annotation_lane"], row["role"]):
                totals[cut].update(delta)
                for flag in ("pages", "retained", "changed", "vetoed", "upstream_held"):
                    if delta[flag]:
                        groups[cut, flag].add(row["isolation_group_id"])
    check(seen == s.attributes.keys() and not unread, "Incomplete counterfactual")
    for cut, c in totals.items():
        for flag in ("pages", "retained", "changed", "vetoed", "upstream_held"):
            c["groups/" + flag] = len(groups[cut, flag])
    check(pins == code(sys.modules[__name__], *certify.modules()), "Changed effect code")
    receipt = publish(
        mode,
        ROOT / ("effect-" + name),
        dict(effect=[dict(totals)]),
        use="attribute_question_ablation_only",
        code=pins,
        parents={name: digest},
    )
    print(json.dumps(dict(receipt=receipt, counts=dict(totals["all"]))))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--sha256", dest="digest", required=True)
    parser.add_argument("--final", action="store_true")
    run(**vars(parser.parse_args()))
