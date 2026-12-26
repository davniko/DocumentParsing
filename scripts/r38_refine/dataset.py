"""Publish purpose-specific R38 supervision from a sealed measurement replay.

Preview never grants training permission. Final mode requires every eligible
primary and cover comparison to have a disposition. Review, observation and
joint records are physically separated. Region and track keys always refer to
the original audit. Rendering and shipment text are never distributed here.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from itertools import batched

import cv2

from scripts.r38_supervision.store import PARENT, ROOT, address, check, code, encode, save, sha

from . import (
    anchor_roles,
    attribute_targets,
    audit,
    internal_rules,
    layout_targets,
    masks,
    observations,
    pairing,
    relocalized,
    scope,
)

PROTOCOL = "r38_flow_v7_masked_observations_v2"


def modules():
    return [
        sys.modules[__name__],
        *observations.modules(),
        *anchor_roles.modules(),
        *attribute_targets.modules(),
        *internal_rules.modules(),
        layout_targets,
        masks,
        pairing,
    ]


def inventory(inputs, through, final):
    s = inputs.s
    expected = {
        k for k, m in s.members.items() if m["annotation_eligible"] or m["limited_review_eligible"]
    }
    scopes = Counter(m["annotation_lane"] for m in s.members.values())
    links = pairing.members(s.plan)
    check(s.proposals.keys() <= expected and s.pairs.keys() <= links.keys(), "Foreign observations")
    if final:
        check(
            through == len(scope.snapshot())
            and s.proposals.keys() == expected
            and s.pairs.keys() == links.keys(),
            "Final dataset needs every eligible reading and pair and the complete ledger",
        )
    return dict(
        pages=len(s.members),
        documents=len(s.docs),
        occurrences=s.meta["counts"]["occurrences"],
        lanes=dict(scopes),
        eligible=len(expected),
        attempted=len(s.proposals),
        pairs_required=len(links),
        pairs_attempted=len(s.pairs),
    )


def prior_screen(s, p, k, m, item, packet):
    """Apply the exact same gate without exposing the second reading to the decision."""
    if k not in s.checks or p["reader_errors"]:
        return None
    sem = m["semantic"]
    original = [{**r, "second": None} for r in sem["regions"]]
    state = (
        "candidate"
        if p["page_role"] and p["masks"]["controls"]["page_role"] == "proposed"
        else "unresolved"
    )
    first = {
        **sem,
        "regions": original,
        "refs": {**sem["refs"], "review_sha256": None},
        "page_role": {**sem["page_role"], "status": state, "second": None},
    }
    before = {**m, "semantic": first, "targeted": None}
    gate = observations.screen.screen(p, s.members[k], before, packet)
    # This counterfactual is about the preregistered structural screen.
    # Neither a local role recovery nor a physical support mask enters it.
    return dict(
        first=gate["blocks"],
        after=item["screen"]["blocks"],
        usable_second=bool(sem["regions"][0]["second"]),
        has_crop=k in s.focus,
    )


def source_info(inputs, k):
    s = inputs.s
    r = inputs.pages[k]
    m = s.members[k]
    return dict(
        **{
            x: r[x]
            for x in (
                "sha256",
                "page_index",
                "logical_index",
                "pdf_id",
                "split",
                "role",
                "use",
                "annotation_lane",
                "split_group_id",
                "isolation_group_id",
                "measurement",
                "proposal_sha256",
            )
        },
        source_decision=r["decision"],
        annotation_holds=m["annotation_holds"],
        family_verified=m["family_verified"],
        benchmark24_block=m["benchmark24_block"],
        prior_reader_block=m["prior_reader_block"],
        native_record_sha256=s.pages[k]["native_ref"]["record_sha256"],
        raster_sha256=m["raster_sha256"],
        training_approved=False,
        clerk_approved=False,
        caption_reuse_approved=False,
        transfer_approved=False,
        packet_inheritance_approved=False,
        unseen_evaluation_approved=False,
        unmasked_training_approved=False,
    )


def disposition(inputs, k, m, row, ref, index, final):
    s = inputs.s
    p = s.proposals[k]
    doc = inputs.packets[p["pdf_id"]]
    source = source_info(inputs, k)
    roles = None
    alarm = None
    if row["local"] is not None:
        page = s.ev.corpus.page(k)
        roles = index.analyze(m, p, page, row["local"]["owners"])
        if "cargo_structure_unresolved" in row["screen"]["blocks"]:
            alarm = internal_rules.analyze(m, p, page, originals=s.ev)
    data, blocks, warnings = layout_targets.project(
        p, m, row, roles["regions"] if roles else None, alarm=alarm
    )
    supplemental = None
    if data:
        data, reasons, notes, supplemental = attribute_targets.supplement(
            data, s, k, p, m, row, s.attributes.get(k)
        )
        blocks = sorted(reasons)
        warnings = sorted(set(warnings) | notes)
    alternate = None
    if data and row["alternate"] and row["alternate"]["changes"]:
        revised = relocalized.project(data, row["alternate"], proposal_sha256=p["proposal_sha256"])
        if revised is None:
            warnings = sorted(set(warnings) | {"conflicting_alternate"})
        else:
            alternate = row["alternate"]["observation_sha256"]
            data = revised
    comparison = prior_screen(s, p, k, m, row, doc)
    gaps = layout_targets.gaps(data) if data else None
    if data and any(q["placement_status"] == "disputed" for q in m["semantic"]["spans"]):
        gaps = sorted({*gaps, "disputed_placement"})
    result = dict(
        **source,
        observation=ref,
        alternate_sha256=alternate,
        first_screen=comparison,
        stage2_screen=row["screen"]["blocks"],
        header_alarm=alarm,
        blocks=blocks,
        warnings=warnings,
        local_recovery=bool(row["recovery"]),
        joint_gaps=gaps,
        review_call_id=s.checks[k]["call_id"] if k in s.checks else None,
        attribute_call_id=s.attributes[k]["call_id"] if k in s.attributes else None,
        attribute_evidence=supplemental,
        pair_call_id=s.pairs[k]["call_id"] if k in s.pairs else None,
        role_anchor=roles,
        route="review" if blocks else "measurements" if gaps else "joint",
        target=None,
    )
    if blocks:
        check(data is None, "Blocked page retained active labels")
        return result, None
    if alarm:
        check(
            alarm["verified"] and not any(any(c["mask"].values()) for c in data["tables"]["cargo"]),
            "Unsupported cargo columns after header inspection",
        )
    check(
        not source["annotation_holds"]
        and source["use"] == "bill"
        and source["split"] in ("train", "expansion")
        and data is not None
        and not s.members[k]["shipment_boundaries"],
        "Invalid target release",
    )
    # Local labels are conditional on these observed cells. Neither the cell
    # inventory nor trailing padding is a supervised fact in that view.
    joint = final and not gaps
    result["training_approved"] = joint
    payload = dict(
        **{
            x: source[x]
            for x in (
                "sha256",
                "page_index",
                "logical_index",
                "pdf_id",
                "split",
                "annotation_lane",
                "split_group_id",
                "isolation_group_id",
                "proposal_sha256",
                "benchmark24_block",
                "prior_reader_block",
            )
        },
        protocol=PROTOCOL,
        view=result["route"],
        targets=data,
        training_approved=joint,
        field_supervision_approved=final,
        loss_weight=1 if final else None,
        missing_state="[UNLABELED]",
        unmasked_training_approved=False,
        transfer_approved=False,
        text_reuse_approved=False,
        clerk_approved=False,
    )
    return result, payload


def counters(row, payload):
    c = Counter(pages=1)
    c.update(["route/" + row["route"]])
    for name in ("warnings", "blocks", "joint_gaps"):
        c.update(name + "/" + x for x in row[name] or ())
    supplement = row["attribute_evidence"]
    if supplement:
        for field, n in supplement["counts"].items():
            c["before_relocalization/" + field] += n
        if "visible_inventory" in supplement:
            c["visible_inventory/" + supplement["visible_inventory"]["status"]] += 1
    if row["role_anchor"]:
        c["supported_anchors"] += sum(
            r["supported_role"] is not None for r in row["role_anchor"]["regions"]
        )
    if row["first_screen"]:
        q = row["first_screen"]
        before, after = not q["first"], not q["after"]
        c.update(["reviewed", "before_" + str(before) + "_after_" + str(after)])
        c["usable_reviews"] += int(q["usable_second"])
    if not payload:
        return c
    d = payload["targets"]
    for field in ("page", "conditioning"):
        c.update("supported/" + k for k, v in d[field]["mask"].items() if v)
    c["forms"] += 1
    for r in d["regions"][: len(d["region_order"])]:
        c["regions"] += 1
        c["regions_complete"] += int(all(r["mask"].values()))
        c["coordinates_complete"] += int(all(r["mask"][k] for k in masks.XY))
        c["position_and_semantics"] += int(
            all(r["mask"][k] for k in (*masks.XY, "semantic_role", "region_kind"))
        )
        c["role/" + (r["values"]["semantic_role"] or "masked")] += 1
        c.update("supported/" + k for k, v in r["mask"].items() if v)
    for name, slots in d["tables"].items():
        for q in slots:
            if q["values"]["hdr_left_divider"] == "[UNUSED]":
                c[name + "/unused"] += 1
            elif not any(q["mask"].values()):
                c[name + "/fully_masked"] += 1
            else:
                c.update(name + "/" + k for k, v in q["mask"].items() if v)
    return c


def directory(through, final):
    return ROOT / f"{'dataset' if final else 'preview'}-{through:05d}"


def run(mode, through, digest, final):
    pins = code(*modules())
    obs = observations.Observations(through, digest)
    inputs = obs.inputs
    s = inputs.s
    root = directory(through, final)
    census = inventory(inputs, through, final)
    index = anchor_roles.Index(s.plan, s.proposals)
    totals = defaultdict(Counter)
    manifest = {}
    files = {}
    for i, group in enumerate(batched(obs.rows(), audit.SHARD)):
        shards = defaultdict(bytearray)
        for k, m, o, ref in group:
            row, payload = disposition(inputs, k, m, o, ref, index, final)
            check(k == address(row) and k not in manifest, "Reordered or duplicate target")
            manifest[k] = row
            if payload:
                encoded = encode(payload)
                name = f"{row['route']}/{i:04d}.jsonl"
                data = shards[name]
                row["target"] = dict(
                    file=name, offset=len(data), length=len(encoded), sha256=sha(encoded)
                )
                data.extend(encoded)
            counts = counters(row, payload)
            for name in (
                "all",
                row["annotation_lane"],
                row["role"],
                row["split"],
                "exposed" if row["prior_reader_block"] or row["benchmark24_block"] else "no_flag",
            ):
                totals[name].update(counts)
        for name, data in shards.items():
            files[name] = save(mode, root / name, bytes(data))
    check(manifest.keys() == set(s.work), "Lost eligible primary")
    for k in inputs.pages.keys() - manifest.keys():
        r = source_info(inputs, k)
        check(
            r["source_decision"] not in ("bill_measured", "bill_reader_failed"),
            "Unrouted bill read",
        )
        manifest[k] = dict(**r, route=r["source_decision"], target=None)
    routes = Counter(r["route"] for r in manifest.values())
    check(
        manifest.keys() == inputs.pages.keys()
        and pins == code(*modules())
        and census == inventory(inputs, through, final),
        "Publication drift",
    )
    files["manifest.jsonl"] = save(
        mode, root / "manifest.jsonl", b"".join(encode(manifest[k]) for k in sorted(manifest))
    )
    summary = dict(
        protocol=PROTOCOL,
        selection_sha256=PARENT,
        final=final,
        code=pins,
        parents=obs.parents,
        files=files,
        through=through,
        use="masked_layout_only" if final else "private_preview",
        counts=dict(totals),
        routes=dict(routes),
        census=census,
        training_approved=False,
        unmasked_training_approved=False,
    )
    receipt = save(mode, root / "summary.json", encode(summary))
    print(json.dumps(dict(receipt=receipt, routes=dict(routes), census=census)))


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--sha256", dest="digest", required=True)
    parser.add_argument("--final", action="store_true")
    run(**vars(parser.parse_args()))
