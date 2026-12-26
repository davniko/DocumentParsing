"""Publish conditional Flow targets after independent per-head recovery.

Use one allocation row per address, never concatenate with earlier releases.
'positions' distinguishes a physical center from an allocated open edge.
'bounds' are one-sided constraints on otherwise unknown coordinates. Positive
inventory counts are evidence for inspection only. No padding is inferred.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import cv2

from scripts.r38_supervision.store import (
    PARENT,
    ROOT,
    address,
    check,
    code,
    encode,
    read_checked,
    save,
    sha,
)

from . import (
    allocation_absence,
    allocation_captions,
    allocation_controls,
    allocation_fill,
    allocation_inventory,
    allocation_open,
    allocation_page,
    allocation_ruled,
    allocation_strokes,
    allocation_support,
    allocation_tint,
    bill_coverage,
    cell_objections,
    certify,
    conditional_questions,
    coverage,
    freight_single,
    local_certificate_audit,
    local_release,
    local_targets,
    masks,
)

PROTOCOL = "r38_flow_allocations_v1"
SHARD = 64  # Same bounded shard size as the measurement stream.
_CONTROLS = {"carrier_tier", "doc_type", "form_style", "has_freight_table"}


def modules():
    return [
        sys.modules[__name__],
        conditional_questions,
        *local_certificate_audit.modules(),
        allocation_support,
        allocation_ruled,
        allocation_open,
        *allocation_page.modules(),
        *allocation_fill.modules(),
        *allocation_absence.modules(),
        *allocation_captions.modules(),
        *allocation_strokes.modules(),
        *allocation_tint.modules(),
        *freight_single.modules(),
        *allocation_inventory.modules(),
        *allocation_controls.modules(),
    ]


def directory(through, final):
    return ROOT / f"{'allocation-release' if final else 'allocation-inspection'}-{through:05d}"


def _positions(frame, ruled, opened):
    check(ruled.keys() == opened.keys() == frame.requested, "Incomplete edge review")
    reasons = Counter()
    accepted = []
    for rid, side in sorted(frame.requested):
        witnesses = []
        for method, group in (("ruled", ruled), ("open", opened)):
            answer = group[rid, side]
            check(type(answer["accepted"]) is bool and answer["reason"], "Invalid edge decision")
            reasons[method + "/" + answer["reason"]] += 1
            if answer["accepted"]:
                witnesses.append(dict(id=rid, side=side, source=method, evidence=answer))
        if len(witnesses) == 1:
            accepted.extend(witnesses)
        elif witnesses:
            reasons["disputed_edge"] += 1
    return accepted, dict(reasons)


def _add(token, key, value):
    check(
        not token["mask"][key] and token["values"][key] is None and value is not None,
        "Replacing an observation",
    )
    token["values"][key] = value
    token["mask"][key] = True


def _clone(t):
    return {k: v.copy() for k, v in t.items()}


def _close(out, absence, veto):
    """Close only the verified null suffix. Never infer a missing x_start."""
    check(absence["tables"].keys() == set(masks.TABLES), "Incomplete occupancy check")
    withdrawn = veto["mask_track"] or veto["mask_presence"]
    for name, decision in absence["tables"].items():
        start = decision["start"]
        if start is None or (name == "freight" and withdrawn):
            continue
        slots = out["tables"][name]
        check(
            type(start) is int
            and 0 <= start < masks.TRACK_COUNT
            and all(t["values"]["used"] is True for t in slots[:start])
            and all(not any(t["mask"].values()) for t in slots[start:]),
            "Unexpected table occupancy change",
        )
        out["tables"][name] = slots[:start] + [
            masks.token(
                dict(used=False, x_start=None, **dict.fromkeys(masks.DIVIDERS, "[UNUSED]")),
                masks.COLUMN,
            )
            for _ in slots[start:]
        ]
    if not withdrawn and absence["has_freight_table"] is not None:
        check(
            absence["has_freight_table"] is False and absence["tables"]["freight"]["start"] == 0,
            "Negative table control without confirmed absence",
        )
        _add(out["conditioning"], "has_freight_table", False)
    if out["conditioning"]["mask"]["has_freight_table"]:
        occupancy = out["tables"]["freight"][0]["values"]["used"]
        check(
            occupancy is None or out["conditioning"]["values"]["has_freight_table"] is occupancy,
            "Contradictory table control",
        )


def merge(data, frame, trace):
    """Update named targets only. Never change order, move a cell or revive an erasure."""
    out = dict(
        data,
        regions=list(data["regions"]),
        conditioning=_clone(data["conditioning"]),
        tables=dict(data["tables"]),
    )
    idx = {rid: i for i, rid in enumerate(data["region_order"])}

    def cell(rid):
        i = idx[rid]
        if out["regions"][i] is data["regions"][i]:
            check(any(data["regions"][i]["mask"].values()), "Activating a withheld cell")
            out["regions"][i] = _clone(data["regions"][i])
        return out["regions"][i]

    for event in trace["positions"]:
        rid, side = event["id"], event["side"]
        check(
            (rid, side) in frame.requested
            and event["evidence"]["accepted"] is True
            and event["source"] in ("ruled", "open"),
            "Unrequested allocation",
        )
        j = masks.SIDES.index(side)
        _add(cell(rid), masks.XY[j], frame.boxes[rid][j])
    if trace["fill"] is not None:
        for record in trace["fill"]["regions"]:
            check(
                record["mask"] is True and record["fill_style"] == "none",
                "Unrecognized fill intervention",
            )
            _add(cell(record["id"]), "fill_style", record["fill_style"])
    if trace["tint"] is not None:
        for record in trace["tint"]["regions"]:
            check(
                record["mask"] is True and record["fill_style"] in {"light_tint", "shaded_header"},
                "Unrecognized positive fill",
            )
            _add(cell(record["id"]), "fill_style", record["fill_style"])
    for rid, c in trace["caption_veto"].items():
        slot = cell(rid)
        check(
            rid not in trace["captions"]
            and c["reason"]
            and c["evidence"]
            and slot["values"]["caption_placement"] == c["value"] == "top_left",
            "Unexpected caption withdrawal",
        )
        slot["values"]["caption_placement"] = None
        slot["mask"]["caption_placement"] = False
    for rid, c in trace["captions"].items():
        check(
            c["reason"] and c["evidence"] and c["value"] in ("top_left", "top_center"),
            "Unrecognized placement",
        )
        _add(cell(rid), "caption_placement", c["value"])
    if trace["strokes"] is not None:
        for r in trace["strokes"]["regions"]:
            check(
                r["id"] in frame.eligible
                and r["weight"] in masks.RULES - {"none"}
                and r["side"] in masks.SIDES,
                "Invalid stroke addition",
            )
            _add(cell(r["id"]), "border_" + r["side"], r["weight"])
    veto = trace["freight"]
    check(
        type(veto["mask_track"]) is type(veto["mask_presence"]) is bool and veto["reason"],
        "Inconsistent charge table decision",
    )
    if veto["mask_track"]:
        check(
            sum(c["values"]["used"] is True for c in data["tables"]["freight"]) == 1,
            "Withdrawing non-singleton",
        )
        out["tables"]["freight"] = [
            local_targets.blank(masks.COLUMN) for _ in range(masks.TRACK_COUNT)
        ]
    controls = out["conditioning"]
    if veto["mask_presence"]:
        check(controls["values"]["has_freight_table"] is True, "Withdrawing non-positive control")
        controls["values"]["has_freight_table"] = None
        controls["mask"]["has_freight_table"] = False
    for name, evidence in trace["controls"].items():
        check(
            name in _CONTROLS
            and evidence["reason"]
            and evidence["evidence"]
            and (name != "has_freight_table" or not (veto["mask_track"] or veto["mask_presence"])),
            "Unsupported conditioning addition",
        )
        _add(controls, name, evidence["value"])
    _close(out, trace["absence"], veto)
    return masks.validate(out)


def observe(s, row, m, o, proof, data):
    k = address(row)
    if proof is not None and "localized_objections" in proof["cells"]:
        # A recovered fragment carries exactly six fields per surviving cell.
        # Even a locally plausible caption or topology is outside its grant.
        from . import defect_scope

        defect_scope.validate(
            data, proof["cells"], set(proof["erased"]), set(proof["erased_tracks"])
        )
        return (
            dict(
                sha256=k[0],
                page_index=k[1],
                parent_target_sha256=sha(encode(data)),
                restricted="localized_objections",
            ),
            data,
            {},
        )
    p = s.proposals[k]
    page = s.ev.corpus.page(k)
    review = s.attributes.get(k)
    frame = allocation_support.prepare(p, m, o, row, data, proof, page)
    args = (p, m, o, row, data, proof, review, page)
    freight = freight_single.analyze(*args)
    inventory = allocation_inventory.analyze(*args)
    controls = allocation_controls.analyze(*args)
    if freight["mask_track"] or freight["mask_presence"]:
        controls.pop("has_freight_table", None)
    pin = (proof if proof is not None else row)["alternate_sha256"]
    alt = None
    if pin:
        wall = proof and proof.get("wall")
        alt = wall["alternate"] if wall and wall["resolved"] else o["alternate"]
        check(alt["observation_sha256"] == pin, "Changed fill allocation")
    paint = allocation_support.paint_source(data, proof)
    need = allocation_fill.needs_assets(m, p, o, page, paint, alternate=alt)
    positive = allocation_tint.needs_assets(m, p, o, page, paint, alternate=alt)
    stroke = allocation_strokes.needs_assets(p, m, o, frame, data)
    placement = allocation_captions.needs_image(*args, frame=frame)
    positions = []
    diagnostics = {}
    captions = {}
    caption_veto = {}
    fill = tint = strokes = None
    if need or positive or stroke or placement or frame.requested:
        image = s.ev.corpus.image(k)
        allocation_support.bind_image(image, page, m)
        if frame.requested:
            params = dict(boxes=frame.boxes, requested=frame.requested, eligible=frame.eligible)
            ruled = allocation_ruled.analyze(p, m, o, page, image, **params)
            opened = allocation_open.analyze(p, m, o, page, image, **params)
            positions, diagnostics = _positions(frame, ruled, opened)
        if positive:
            tint = allocation_tint.analyze(
                m,
                p,
                o,
                page,
                paint,
                selected=s.ev.corpus.db.selected[k],
                alternate=alt,
                image=image,
            )
        if placement:
            captions = allocation_captions.analyze(*args, frame=frame, image=image)
            caption_veto = allocation_captions.withhold(*args, frame=frame, image=image)
        if need or stroke:
            vector = s.ev.vec.get(k)
        if stroke:
            strokes = allocation_strokes.analyze(
                p, m, o, page, image, frame=frame, data=data, positions=positions, vector=vector
            )
        if need:
            fill = allocation_fill.analyze(
                m,
                p,
                o,
                page,
                paint,
                selected=s.ev.corpus.db.selected[k],
                vector=vector,
                alternate=alt,
                image=image,
            )
    trace = dict(
        sha256=k[0],
        page_index=k[1],
        parent_target_sha256=sha(encode(data)),
        positions=positions,
        fill=fill,
        tint=tint,
        strokes=strokes,
        captions=captions,
        caption_veto=caption_veto,
        absence=allocation_absence.analyze(*args),
        inventory=inventory,
        controls=controls,
        freight=freight,
        diagnostics=diagnostics,
    )
    merged = merge(data, frame, trace)
    trace["drawn"] = allocation_support.drawn(merged, frame, o, positions)
    trace["page"] = allocation_page.analyze(merged, frame, proof)
    merged["page"] = _clone(data["page"])
    for head, value in trace["page"]["values"].items():
        check(head in (*masks.MARGINS, "default_border_weight"), "Unexpected page control")
        _add(merged["page"], head, value)
    masks.validate(merged)
    return trace, merged, allocation_support.inequalities(merged, frame)


def package(row, trace, merged, bounds, final):
    return dict(
        **{x: row[x] for x in certify._ID},
        protocol=PROTOCOL,
        view="conditional_allocation",
        targets=merged,
        bounds=bounds,
        drawn={}
        if "restricted" in trace
        else {rid: dict.fromkeys(sides, True) for rid, sides in trace["drawn"].items()},
        scope_sha256=sha(encode(trace)),
        training_approved=False,
        field_supervision_approved=final,
        loss_weight=1 if final else None,
        missing_state="[UNLABELED]",
        packet_inheritance_approved=False,
        inventory_approved=False,
        **dict.fromkeys(certify._DENY, False),
    )


def summarize(row, item, data, trace, payload):
    if "restricted" in trace:
        check(
            trace["restricted"] == "localized_objections"
            and not payload["drawn"]
            and not payload["bounds"]
            and payload["targets"] == data,
            "Changed independent rectangles",
        )
        c = Counter(pages=1, restricted_pages=1)
        for prefix in ("before/", "after/"):
            c.update({prefix + k: v for k, v in local_targets.count(data).items()})
        return c
    inventory = trace["inventory"]
    fill = trace["fill"]
    bounds = payload["bounds"]
    c = Counter(
        pages=1,
        positions=len(trace["positions"]),
        position_pages=int(bool(trace["positions"])),
        control_pages=int(bool(trace["controls"])),
        bounds=sum(map(len, bounds.values())),
        bounded_cells=len(bounds),
        bounded_pages=int(bool(bounds)),
        inventory_fields=inventory["lower_bound"],
        inventory_pages=int(bool(inventory["lower_bound"])),
        reviewed_count_pages=int(inventory["reviewed_count"] is not None),
        fills=len(fill["regions"]) if fill else 0,
        freight_track_withdrawals=int(trace["freight"]["mask_track"]),
        freight_control_withdrawals=int(trace["freight"]["mask_presence"]),
    )
    c.update("control/" + k for k in trace["controls"])
    c["captions"] = len(trace["captions"])
    c["caption_withdrawals"] = len(trace["caption_veto"])
    c.update("binary/" + source for e in trace["drawn"].values() for source in e.values())
    c["binary_pages"] = int(bool(trace["drawn"]))
    if trace["tint"] is not None:
        c.update("tint/" + t["fill_style"] for t in trace["tint"]["regions"])
        c["partial_panels"] = len(trace["tint"]["partial_panels"])
    if trace["strokes"] is not None:
        c.update("weight/" + r["weight"] for r in trace["strokes"]["regions"])
    for name, t in trace["absence"]["tables"].items():
        if t["start"] is not None and not (
            name == "freight"
            and (trace["freight"]["mask_track"] or trace["freight"]["mask_presence"])
        ):
            c["closed/" + name + "/" + t["reason"]] += 1
    c["added_freight_negative"] = int(
        data["conditioning"]["values"]["has_freight_table"] is None
        and payload["targets"]["conditioning"]["values"]["has_freight_table"] is False
    )
    c.update("page/" + k for k in trace["page"]["values"])
    c["bounded_margins"] = len(trace["page"]["upper_bounds"])
    c.update("source/" + e["source"] for e in trace["positions"])
    c.update("witness/" + e["evidence"]["reason"] for e in trace["positions"])
    c.update({"decisions/" + k: v for k, v in trace["diagnostics"].items()})
    for prefix, value in (("before/", data), ("after/", payload["targets"])):
        c.update({prefix + k: v for k, v in local_targets.count(value).items()})
    return c


def _process(mode, dest, obs, pages, final):
    s = obs.inputs.s
    report = bill_coverage.Report(s)
    measures = coverage.Coverage()
    index, files = {}, {}
    counts = defaultdict(Counter)
    shards = defaultdict(bytearray)
    issued = 0

    def flush():
        for name, value in shards.items():
            check(name not in files, "Repeated shard")
            files[name] = save(mode, dest / name, bytes(value))
        shards.clear()

    for row, item, m, o, proof, data in pages:
        k = address(row)
        scope = item["scope"]
        check(
            k not in index and (scope == "held") == (data is None), "Ambiguous allocation address"
        )
        target = link = merged = None
        if data is not None:
            trace, merged, bounds = observe(s, row, m, o, proof, data)
            cell_objections.verify(o, merged)
            payload = package(row, trace, merged, bounds, final)
            idx = issued // SHARD
            link = local_release._add(shards, idx, "support", trace)
            target = local_release._add(shards, idx, "fields", payload)
            delta = summarize(row, item, data, trace, payload)
            for cut in ("all", row["annotation_lane"], row["role"], row["split"], scope):
                counts[cut].update(delta)
            measures.add(dict(row, target=target, route=scope), payload)
            issued += 1
            if issued % SHARD == 0:
                flush()
                print("Verified allocations", issued, flush=True)
        index[k] = dict(
            **{n: row[n] for n in certify._ID},
            scope=scope,
            parent_sha256=sha(encode(item)),
            training_approved=False,
            target=target,
            trace=link,
        )
        report.observe(k, s.proposals.get(k), row, merged, scope=scope)
    flush()
    stats = report.export()
    check(
        stats["breakdown"]["eligible"]["combined"]["tiers"]["issued"]["pages"] == issued,
        "Inconsistent issued population",
    )
    files["index.jsonl"] = save(
        mode, dest / "index.jsonl", b"".join(encode(index[k]) for k in sorted(index))
    )
    for f, v in (("coverage.jsonl", measures.report()), ("bills.jsonl", stats)):
        files[f] = save(mode, dest / f, encode(v))
    return files, dict(counts), Counter(i["scope"] for i in index.values())


def run(mode, through, digest, final):
    pins = code(*modules())
    att, obs, base, meta, local, src = conditional_questions._open(through, digest, final)
    pages = conditional_questions._pages(obs, base, meta, local, src, final)
    dest = directory(through, final)
    files, counts, routes = _process(mode, dest, obs, pages, final)
    cert = local_certificate_audit.directory(through, final)
    check(
        pins == code(*modules())
        and read_checked(cert / "summary.json", digest) == encode(att)
        and routes == src["routes"]
        and set(files)
        == {
            p.relative_to(dest).as_posix()
            for p in dest.rglob("*")
            if p.is_file() and p != dest / "summary.json"
        },
        "Changed allocation inputs or outputs",
    )
    summary = dict(
        protocol=PROTOCOL,
        selection_sha256=PARENT,
        through=through,
        code=pins,
        parents={cert.name: digest},
        files=files,
        final=final,
        training_approved=False,
        unrestricted_training=False,
        transfer_certified=False,
        use="conditional_fields_and_bounds" if final else "private_preview",
        counts=counts,
        routes=routes,
    )
    receipt = save(mode, dest / "summary.json", encode(summary))
    print(json.dumps(dict(receipt=receipt, routes=routes, counts=counts["all"]), sort_keys=True))


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--sha256", dest="digest", required=True)
    parser.add_argument("--final", action="store_true")
    run(**vars(parser.parse_args()))
