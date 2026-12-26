"""Audit an allocation receipt against the sealed, scoped local field archive.

Pass --sha256 for allocation-release or allocation-inspection, never the older
local certificate. Pixel tests remain the writer's responsibility. This reader
reconciles their sealed witnesses with the source frame, rechecks non-raster
evidence and independently reconstructs the only allowed field changes. It
does not call the writer's merge/package/observe or grant new permissions.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict

import cv2

from scripts.r38_supervision.store import (
    ROOT,
    address,
    check,
    code,
    encode,
    publish,
    read_checked,
    sha,
)

from . import (
    allocation_controls,
    allocation_fill,
    allocation_inventory,
    allocation_open,
    allocation_page,
    allocation_ruled,
    allocation_support,
    bill_coverage,
    certify,
    conditional_questions,
    coverage,
    freight_single,
    masks,
    open_edges,
    verified_rules,
)
from . import (
    allocation_lane_audit as lanes,
)
from . import (
    allocation_release as release,
)
from . import (
    local_certificate_audit as audit,
)

_PROTOCOL = "r38_flow_allocations_v1"
_RULES = {"inverse_band_center", "declared_center", "directional_center", "periodic_center"}
_OPEN = "bounded_whitespace"
_CONTROL = {
    "doc_type": "SWB",
    "form_style": "full_ruled",
    "has_freight_table": True,
    "carrier_tier": "large_carrier",
}


def modules():
    return [sys.modules[__name__], lanes, *release.modules()]


def directory(through, final):
    return (
        ROOT
        / f"{'allocation-certificate' if final else 'allocation-inspection-audit'}-{through:05d}"
    )


def _open(through, digest, final):
    check(type(through) is int and through > 0 and type(final) is bool, "Invalid release bound")
    root = release.directory(through, final)
    src = audit._receipt(
        root,
        digest,
        {
            "protocol",
            "counts",
            "routes",
            "through",
            "final",
            "use",
            "unrestricted_training",
            "transfer_certified",
        },
    )
    cert = audit.directory(through, final)
    check(
        src["protocol"] == _PROTOCOL
        and src["code"] == code(*release.modules())
        and type(src["through"]) is int
        and src["through"] == through
        and src["final"] is final
        and src["use"] == ("conditional_fields_and_bounds" if final else "private_preview")
        and src["unrestricted_training"] is src["transfer_certified"] is False
        and src["parents"].keys() == {cert.name},
        "Wrong allocation approval, protocol or parent",
    )
    att, obs, base, meta, local, prior = conditional_questions._open(
        through, src["parents"][cert.name], final
    )
    audit._equal(src["routes"], prior["routes"], "Changed local population")
    return root, src, cert, att, obs, base, meta, local, prior


def _ruled(p, r, band, j, rectangles, e):
    """Match the sealed pixel statistics to every bound spatial witness."""
    side = masks.SIDES[j]
    n = p["deskew_wh"][j % 2]
    x = r["box_norm_canonical"][j] * n
    edge = r["edge_details"][side]
    observed = edge["status"] == "observed"
    dark = band["status"] == "dark_band"
    check(
        p["form_style"] != "borderless_overlay"
        and r["vlm_borders"][side] is True
        and band["query_px"] == x
        and band["source_status"] == edge["status"]
        and band["source_weight"] == edge["weight"] == r["borders"][side]
        and band["span_source"] == "original_search"
        and band["span_px"] == edge["span_px"]
        and band["status"] in {"dark_band", "weak_or_open"}
        and (
            observed or (dark and edge["status"] in {"no_supported_rule", "ambiguous_line_support"})
        ),
        "Contradictory ruled-side witnesses",
    )
    ownership = sorted(int(k) for k in r["ownership_confidence_mask"])
    matches = [z["box_px"][j] for z in rectangles if ownership and z["native_centers"] == ownership]
    delta = abs(x - r["box_norm_raw_vlm"][j] * n)
    check(
        matches or delta <= n * verified_rules._SHARED, "Large displacement without matching cell"
    )
    paths = band["paths"]
    raw = [x, *matches, *(z["center_px"] for z in paths), e["run_center_px"]]
    if dark:
        raw.append(band["center_px"])
    if observed:
        check(
            edge["width_px"] <= allocation_ruled._MAX_WIDTH
            and edge.get("vector_conflict") != "dash",
            "Ambiguous stroke",
        )
        raw.append(edge["measured_px"])
        raw.extend(edge["measured_px"] + v["offset_px"] for v in edge.get("vector_matches", ()))
    length = edge["span_px"][1] - edge["span_px"][0]
    count = e["supported_px"]
    check(
        type(count) is int
        and length >= allocation_ruled._MIN_LENGTH
        and open_edges._MIN_LINE * length <= count <= length,
        "Insufficient pixel support",
    )
    if edge["weight"] == "dashed":
        check(not paths, "Conflicting dash declaration")
        reason = "periodic_center"
        extra = {}
    else:
        check(
            2 * count > length
            and type(e["closed_px"]) is int
            and verified_rules._SUPPORT * length <= e["closed_px"] <= length,
            "Incomplete continuous support",
        )
        raw.append(e["profile_center_px"])
        extra = dict(profile_center_px=e["profile_center_px"], closed_px=e["closed_px"])
        if dark:
            reason = "inverse_band_center"
        elif paths:
            reason = "declared_center"
        else:
            check(
                edge["support_px"] >= verified_rules._SUPPORT * length, "Weak directional support"
            )
            reason = "directional_center"
    check(all(type(x) in (float, int) for x in raw), "Non-numeric center")
    spread = max(raw) - min(raw)
    check(spread <= min(verified_rules._PIXEL, n * verified_rules._SHARED), "Displaced ruled side")
    audit._equal(
        e,
        dict(
            accepted=True,
            reason=reason,
            length_px=length,
            supported_px=count,
            run_center_px=e["run_center_px"],
            source_status=edge["status"],
            canonical_px=x,
            spread_px=spread,
            path_count=len(paths),
            matching_rectangles=len(matches),
            reader_shift_px=delta,
            **extra,
        ),
        "Inconsistent ruled-side support",
    )


def _open_side(r, side, band, page, height, frame, regions, e):
    check(
        e.keys() == {"accepted", "reason", "proof"}
        and e["reason"] == _OPEN
        and allocation_open._inverse(r, side, band) is None,
        "Conflicting open-side evidence",
    )
    pr = e["proof"]
    attrs = {
        "reader_border",
        "line_height_px",
        "outermost_owned_px",
        "margin_px",
        "anchor",
        "peak_samples",
        "margin_test_px",
        "span_px",
    }
    check(
        attrs <= pr.keys() <= attrs | {"isolated_samples", "transverse_bands"},
        "Bad open-side evidence",
    )
    rid = r["id"]
    j = masks.SIDES.index(side)
    axis, sign = j % 2, 1 if j >= 2 else -1
    wh = page["deskew_wh"]
    box = [v * wh[i % 2] for i, v in enumerate(frame.boxes[rid])]
    cut = box[j]
    check(
        r["orientation"] == "horizontal"
        and "margin_sidebar" not in (r["region_kind"], r["semantic_role"])
        and all(
            box[0] <= a and box[1] <= b and c <= box[2] and d <= box[3]
            for a, b, c, d in (
                page["ocr_lines"][int(i)]["box_deskewed"] for i in r["ownership_confidence_mask"]
            )
        )
        and all(
            key == rid
            or c * wh[0] <= box[0]
            or d * wh[1] <= box[1]
            or a * wh[0] >= box[2]
            or b * wh[1] >= box[3]
            for key, (a, b, c, d) in frame.boxes.items()
        ),
        "Uncontained or intersecting open allocation",
    )
    low, high = box[1 - axis], box[3 - axis]
    lo, hi = math.floor(low), math.ceil(high)
    limit = sign * max(
        sign * page["ocr_lines"][int(i)]["box_deskewed"][j] for i in r["ownership_confidence_mask"]
    )
    check(
        pr["reader_border"] is r["vlm_borders"][side]
        and pr["line_height_px"] == height
        and pr["outermost_owned_px"] == limit
        and pr["margin_px"] == sign * (cut - limit) >= 0
        and pr["span_px"] == [lo, hi]
        and pr["margin_test_px"]
        == [
            min(math.floor(cut - 1), math.ceil(limit - 0.5)),
            max(math.ceil(cut + 1), math.floor(limit - 0.5) + 1),
        ]
        and type(pr["peak_samples"]) is int
        and 0 <= pr["peak_samples"] < open_edges._MIN_LINE * (hi - lo),
        "Changed whitespace corridor",
    )
    if "isolated_samples" in pr:
        n = pr["isolated_samples"]
        a, b = pr["margin_test_px"]
        check(type(n) is int and 0 < n <= (b - a) * (hi - lo), "Bad isolated sample count")
    if "transverse_bands" in pr:
        ends = pr["transverse_bands"]
        pair = [masks.SIDES[1 - axis], masks.SIDES[3 - axis]]
        check(ends and ends == [s for s in pair if s in ends], "Invalid transverse ends")
    radius = wh[axis] * open_edges._RADIUS
    own = pr["anchor"]
    fields = {"region_id", "native_idx", "ink_distance_px", "limit_px", "kind"}

    def attributed(anchor, peer, maximum):
        gap = anchor["ink_distance_px"]
        return (
            peer in frame.eligible
            and type(anchor["native_idx"]) is int
            and str(anchor["native_idx"]) in regions[peer]["ownership_confidence_mask"]
            and type(gap) in (int, float)
            and 0 <= gap <= anchor["limit_px"] == maximum
        )

    check(
        fields <= own.keys() <= fields | {"facing"}
        and own["region_id"] == rid
        and attributed(own, rid, height)
        and own["kind"]
        == ("tight_text" if own["ink_distance_px"] <= radius else "line_height_text"),
        "Missing owned whitespace anchor",
    )
    if "facing" in own:
        anchor = own["facing"]
        peer = anchor["region_id"]
        check(
            anchor.keys() == fields
            and peer != rid
            and attributed(anchor, peer, radius)
            and anchor["kind"] == "opposing_text",
            "Detached facing anchor",
        )
        peer_box = frame.boxes[peer]
        distance = sign * (peer_box[(j + 2) % 4] * wh[axis] - cut)
        check(
            0 <= distance <= radius
            and peer_box[1 - axis] * wh[1 - axis] < high
            and peer_box[3 - axis] * wh[1 - axis] > low,
            "Displaced facing anchor",
        )


def _positions(t, p, m, o, frame, page):
    regions = {r["id"]: r for r in p["regions"]}
    bands = {b["id"]: b["edges"] for b in m["rules"]["regions"]}
    nonblank = {int(i) for r in p["regions"] for i in r["ownership_confidence_mask"]}
    competing = {frozenset(z["native_centers"]) & nonblank for z in m["rules"]["rectangles"]}
    used = Counter()
    last = None
    for event in t["positions"]:
        rid, side, e = event["id"], event["side"], event["evidence"]
        check(
            event.keys() == {"id", "side", "source", "evidence"}
            and (last is None or last < (rid, side))
            and (rid, side) in frame.requested
            and rid in frame.eligible
            and rid not in frame.moved
            and frame.boxes[rid] == o["screen"]["boxes"][rid]
            and e["accepted"] is True,
            "Unrequested, displaced, reordered or duplicate position",
        )
        last = rid, side
        r = regions[rid]
        band = bands[rid][side]
        j = masks.SIDES.index(side)
        if event["source"] == "ruled":
            check(frame.boxes[rid] == r["box_norm_canonical"], "Changed ruled extent")
            _ruled(p, r, band, j, m["rules"]["rectangles"], e)
        else:
            check(event["source"] == "open", "Unknown position source")
            own = frozenset(map(int, r["ownership_confidence_mask"]))
            check(
                own
                and own not in competing
                and own.isdisjoint(p["diagnostics"]["conflicting_native_ids"]),
                "Competing cell or native assignment",
            )
            _open_side(r, side, band, page, m["ink"]["probe_height_px"], frame, regions, e)
        used[event["source"] + "/" + e["reason"]] += 1
        yield rid, masks.XY[j], frame.boxes[rid][j]
    # The two acceptance hypotheses require mutually exclusive band statuses.
    # A disputed side cannot be produced under the current version.
    diag = t["diagnostics"]
    check(
        all(
            name.startswith(("ruled/", "open/")) and type(n) is int and n > 0
            for name, n in diag.items()
        )
        and all(
            sum(n for name, n in diag.items() if name.startswith(prefix)) == len(frame.requested)
            for prefix in ("ruled/", "open/")
        )
        and all(
            diag.get(key, 0) == used[key]
            for key in ["open/" + _OPEN, *("ruled/" + r for r in _RULES)]
        ),
        "Incomplete side audit or omitted position",
    )


def _alternate(o, row, proof):
    pin = (row if proof is None else proof)["alternate_sha256"]
    alt = None
    if pin is not None:
        wall = proof and proof.get("wall")
        alt = wall["alternate"] if wall and wall["resolved"] else o["alternate"]
        check(alt["observation_sha256"] == pin, "Changed fill frame")
    return alt


def _fills(f, p, m, o, row, data, alt, page, frame):
    pin = alt["observation_sha256"] if alt is not None else None
    _, candidates = allocation_fill._plan(m, p, o, page, data, alt)
    check(bool(candidates) == (f is not None), "Missing or unexpected fill evidence")
    if not candidates:
        return
    records = f["regions"]
    counts = f["counts"]
    intervention = f["intervention"]
    identity = dict(
        sha256=row["sha256"],
        page_index=row["page_index"],
        proposal_sha256=p["proposal_sha256"],
        issued_sha256=sha(encode(data)),
        alternate_sha256=pin,
        primitive_sha256=p["primitive_sha256"],
        raster_sha256=page["raster_sha256"],
        training_approved=False,
        reuse_approved=False,
        scope="conditional_fill_only",
        regions=records,
        counts=counts,
        intervention=intervention,
        reason=f["reason"],
    )
    audit._equal(
        f, dict(identity, observation_sha256=sha(encode(identity))), "Unbound fill intervention"
    )
    check(
        counts["candidates"] == len(candidates)
        and counts.get("confirmed", 0) == len(records)
        and all(type(n) is int and n >= 0 for n in counts.values())
        and (f["reason"] == "confirmed") == bool(records)
        and (not records or intervention is not None),
        "Inconsistent fill statistics",
    )
    if intervention is None:
        check(
            f["reason"] in {"render_mismatch", "shared_object", "no_opaque_runs"},
            "Missing intervention witness",
        )
        return
    indices = intervention["object_indices"]
    suppressed = intervention["suppressed_sha256"]
    check(
        intervention.keys()
        == {
            "dpi",
            "object_indices",
            "paper_bgr",
            "before_sha256",
            "restored_equal",
            "suppressed_sha256",
        }
        and intervention["dpi"] == page["effective_dpi"]
        and intervention["restored_equal"] is True
        and intervention["paper_bgr"] == [255, 255, 255]
        and intervention["before_sha256"]
        == m["rules"]["deskewed_bgr_sha256"]
        == o["local"]["fill"]["deskewed_bgr_sha256"]
        and indices
        and sorted(set(indices)) == indices
        and all(type(i) is int for i in indices)
        and len(suppressed) == 64
        and bytes.fromhex(suppressed).hex() == suppressed
        and (not records or suppressed != intervention["before_sha256"])
        and sum(counts.values()) == 2 * len(candidates),
        "Incomplete PDF object intervention",
    )
    objects = {}
    for line in m["typography"]["lines"]:
        if line["id"] in candidates:
            for run in line["runs"]:
                j = run["object_index"]
                check(j not in objects, "Reused suppressed run")
                objects[j] = line["id"], line["native_idx"]
    check(set(indices) <= objects.keys(), "Unknown PDF object")
    runs_by_region = defaultdict(list)
    selected = set(indices)
    # The PDF operation uses sorted indices. Cell receipts retain alignment
    # order, which can differ from PDF order on multi-line or RTL forms.
    for j, (rid, _) in objects.items():
        if j in selected:
            runs_by_region[rid].append(j)
    check(
        counts["no_opaque_runs"] == len(candidates) - len(runs_by_region),
        "Incorrect fill candidate accounting",
    )
    last = -1
    for cell in records:
        rid = cell["id"]
        i = candidates[rid]
        prior = o["local"]["fill"]["regions"][i]
        x, y, u, v = prior["proof"]["interior_px"]
        changed = cell["proof"]["changed_pixels"]
        runs = runs_by_region[rid]
        check(
            i > last
            and rid not in frame.moved
            and p["regions"][i]["id"] == rid
            and type(changed) is int
            and 0 < changed <= (u - x) * (v - y)
            and runs,
            "Inactive, displaced or empty fill intervention",
        )
        last = i
        audit._equal(
            cell,
            dict(
                id=rid,
                index=i,
                fill_style="none",
                mask=True,
                prior_sha256=sha(encode(prior)),
                proof=dict(
                    interior_px=[x, y, u, v],
                    changed_pixels=changed,
                    pixels=(u - x) * (v - y),
                    object_indices=runs,
                    native_indices=sorted({objects[j][1] for j in runs}),
                ),
            ),
            "Unbound fill intervention region",
        )
        yield rid, "fill_style", "none"


def _extend(token, changes, spec):
    check(
        all(
            token["mask"][k] is False and token["values"][k] is None and v is not None
            for k, v in changes.items()
        ),
        "Overwriting a measured field",
    )
    return masks.token({**token["values"], **changes}, spec)


def _expected(t, p, m, o, row, data, proof, review, page, frame, vector_for_page):
    """Build allowed values from the parent and regenerate masks from these values."""
    check(
        t.keys()
        == {
            "sha256",
            "page_index",
            "parent_target_sha256",
            "positions",
            "fill",
            "inventory",
            "controls",
            "freight",
            "diagnostics",
            "page",
            "absence",
            "strokes",
            "drawn",
            "captions",
            "caption_veto",
            "tint",
        }
        and address(t) == address(row)
        and type(t["page_index"]) is int
        and t["parent_target_sha256"] == sha(encode(data)),
        "Detached allocation trace",
    )
    args = p, m, o, row, data, proof, review, page
    audit._equal(t["inventory"], allocation_inventory.analyze(*args), "Invented inventory evidence")
    freight = freight_single.analyze(*args)
    audit._equal(t["freight"], freight, "Incorrect singleton freight veto")
    controls = allocation_controls.analyze(*args)
    if freight["mask_track"] or freight["mask_presence"]:
        controls.pop("has_freight_table", None)
    audit._equal(t["controls"], controls, "Unconfirmed page control")
    check(
        controls.keys() <= _CONTROL.keys()
        and all(v["reason"] and v["evidence"] for v in controls.values()),
        "Unsupported conditioning field",
    )
    additions = {k: _CONTROL[k] for k in controls}
    audit._equal(
        additions, {k: v["value"] for k, v in controls.items()}, "Unexpected control value"
    )
    tables = lanes.tables(args, t, additions)
    c = _extend(data["conditioning"], additions, masks.CONDITION)
    if freight["mask_track"]:
        check(
            sum(slot["values"]["used"] is True for slot in tables["freight"]) == 1,
            "Withdrawing non-singleton",
        )
        tables["freight"] = [
            masks.token(dict.fromkeys(masks.COLUMN), masks.COLUMN) for _ in range(masks.TRACK_COUNT)
        ]
    if freight["mask_presence"]:
        check(c["values"]["has_freight_table"] is True, "Withdrawing non-positive control")
        c = masks.token(dict(c["values"], has_freight_table=None), masks.CONDITION)

    freight_state = tables["freight"][0]["values"]["used"]
    check(
        freight_state is None or c["values"]["has_freight_table"] in (None, freight_state),
        "Contradictory table control",
    )
    alt = _alternate(o, row, proof)
    changes = defaultdict(dict)
    paint = allocation_support.paint_source(data, proof)
    paint_args = p, m, o, row, paint, proof, review, page
    for edits in (
        _positions(t, p, m, o, frame, page),
        _fills(t["fill"], p, m, o, row, paint, alt, page, frame),
        lanes.tints(paint_args, frame, alt, t["tint"]),
        lanes.captions(args, frame, t["captions"]),
        lanes.captions(args, frame, t["caption_veto"], veto=True),
        lanes.strokes(args, frame, t, vector_for_page),
    ):
        for rid, key, value in edits:
            check(key not in changes[rid], "Duplicate source for a single field")
            changes[rid][key] = value
    cells = list(data["regions"])
    for rid, fields in changes.items():
        i = data["region_order"].index(rid)
        check(paint["regions"][i] is data["regions"][i], "Changed cargo-only observation")
        check(any(cells[i]["mask"].values()), "Activating a withheld cell")
        if rid in t["caption_veto"]:
            check(
                cells[i]["values"]["caption_placement"] == "top_left"
                and fields["caption_placement"] is None,
                "Misdirected caption veto",
            )
            del fields["caption_placement"]
            cells[i] = masks.token(dict(cells[i]["values"], caption_placement=None), masks.REGION)
        cells[i] = _extend(cells[i], fields, masks.REGION)
    merged = dict(data, conditioning=c, tables=tables, regions=cells)
    stats = allocation_page.analyze(merged, frame, proof)
    audit._equal(t["page"], stats, "Unsupported page statistics")
    heads = stats["values"]
    check(
        heads.keys() <= {*masks.MARGINS, "default_border_weight"}
        and (not stats["limited_by_erasure"] or not heads)
        and heads.keys().isdisjoint(stats["upper_bounds"]),
        "Invalid page head or duplicate bound",
    )
    merged["page"] = _extend(data["page"], heads, masks.PAGE)
    return masks.validate(merged)


def _bounds(merged, frame):
    bounds = {}
    for i, rid in enumerate(merged["region_order"]):
        if rid not in frame.centers:
            continue
        slot = merged["regions"][i]
        check(any(slot["mask"].values()), "Bounds on an inactive cell")
        x, y, u, v = frame.boxes[rid]
        left, top, right, bottom = frame.centers[rid]
        check(
            x <= left <= right <= u and y <= top <= bottom <= v, "Contradictory center constraints"
        )
        for field, coord in zip(masks.XY, frame.centers[rid], strict=True):
            if slot["values"][field] is None:
                bounds.setdefault(rid, {})[field] = coord
    return bounds


def _compare(s, row, m, o, proof, data, trace, payload, final):
    k = address(row)
    s.plan.guard(k)

    def visual_inputs():
        return s.proposals[k], m, s.ev.corpus.page(k), s.attributes.get(k)

    if lanes.restricted(proof, row, o, data, trace, visual_inputs=visual_inputs):
        merged, bounds, drawn = data, {}, {}
    else:
        p = s.proposals[k]
        page = s.ev.corpus.page(k)
        frame = allocation_support.prepare(p, m, o, row, data, proof, page)
        merged = _expected(
            trace,
            p,
            m,
            o,
            row,
            data,
            proof,
            s.attributes.get(k),
            page,
            frame,
            lambda: s.ev.vec.get(k),
        )
        bounds = _bounds(merged, frame)
        drawn = lanes.drawn(merged, frame, o, trace)
    expected = dict(
        **{n: row[n] for n in certify._ID},
        protocol=_PROTOCOL,
        view="conditional_allocation",
        targets=merged,
        bounds=bounds,
        drawn=drawn,
        scope_sha256=sha(encode(trace)),
        training_approved=False,
        field_supervision_approved=final,
        loss_weight=1 if final else None,
        missing_state="[UNLABELED]",
        packet_inheritance_approved=False,
        inventory_approved=False,
        **dict.fromkeys(certify._DENY, False),
    )
    audit._equal(payload, expected, "Changed coordinate, mask, constraint, scope or permission")
    return merged


def _audit(obs, pages, root, src, final, *, on_page=None):
    """Offer read-only row references after their local checks, including holds.

    Receivers must wait for successful completion of the full audit, including
    the population and file reconciliations, before accepting any output.
    """
    s = obs.inputs.s
    report = bill_coverage.Report(s)
    measures = coverage.Coverage()
    unread = src["files"].copy()
    index = audit._rows(root, "index.jsonl", unread)
    check(index.keys() == obs.inputs.pages.keys(), "Changed allocation population")
    routes = Counter()
    counts = defaultdict(Counter)
    number = 0
    cursor = None
    for row, item, m, o, proof, data in pages:
        k = address(row)
        check(k in index, "Missing or repeated source page")
        record = index.pop(k)
        scope = item["scope"]
        routes[scope] += 1
        check(
            scope in {"base", "local", "held"} and (scope == "held") == (data is None),
            "Invalid source scope",
        )
        target = trace = merged = support = payload = None
        if data is not None:
            if number % 64 == 0:
                if cursor is not None:
                    cursor.finish()
                cursor = audit._Slices(root, number // 64, unread)
            target, trace = record["target"], record["trace"]
            payload = cursor.read("fields", k, target)
            support = cursor.read("support", k, trace)
            merged = _compare(s, row, m, o, proof, data, support, payload, final)
            delta = release.summarize(row, item, data, support, payload)
            for cut in ("all", scope, row["split"], row["role"], row["annotation_lane"]):
                counts[cut].update(delta)
            measures.add(dict(row, target=target, route=scope), payload)
            number += 1
        audit._equal(
            record,
            dict(
                **{n: row[n] for n in certify._ID},
                scope=scope,
                parent_sha256=sha(encode(item)),
                training_approved=False,
                target=target,
                trace=trace,
            ),
            "Changed allocation index or held-page target",
        )
        report.observe(k, s.proposals.get(k), row, merged, scope=scope)
        if on_page is not None:
            on_page(row, item, m, o, proof, data, record, support, payload)

    if cursor is not None:
        cursor.finish()
    check(not index, "Missing parent row")
    audit._equal(routes, src["routes"], "Changed allocation routes")
    audit._equal(counts, src["counts"], "Incorrect allocation totals")
    stats = report.export()
    issued = stats["breakdown"]["eligible"]["combined"]["tiers"]["issued"]
    check(
        issued["pages"] == number == routes["base"] + routes["local"],
        "Incomplete issued population",
    )
    for name, obj in (("coverage.jsonl", measures.report()), ("bills.jsonl", stats)):
        check(
            read_checked(root / name, unread.pop(name)) == encode(obj), "Incorrect coverage report"
        )
    check(not unread, "Unvisited release file")
    return dict(routes=dict(routes), issued=issued, fields=dict(counts["all"]))


def run(mode, through, digest, final):
    pins = code(*modules())
    root, src, cert, att, obs, base, meta, local, prior = _open(through, digest, final)
    pages = conditional_questions._pages(obs, base, meta, local, prior, final)
    results = _audit(obs, pages, root, src, final)
    for path, pin, original in (
        (root, digest, src),
        (cert, src["parents"][cert.name], att),
        (local, att["parents"][local.name], prior),
        (base, att["parents"][base.name], meta),
    ):
        check(
            read_checked(path / "summary.json", pin) == encode(original)
            and audit._files(path) == original["files"].keys(),
            "Archive changed during read-back",
        )
    check(pins == code(*modules()), "Code changed during allocation read-back")
    dest = directory(through, final)
    if dest.exists():
        check(not audit._files(dest), "Unexpected certificate file")
    receipt = publish(
        mode,
        dest,
        {},
        code=pins,
        parents={root.name: digest, **src["parents"]},
        through=through,
        final=final,
        counts=results,
        protocol=_PROTOCOL,
        use="allocation_scope_integrity_only",
        field_supervision_approved=False,
        unrestricted_training=False,
        transfer_certified=False,
    )
    print(json.dumps(dict(receipt=receipt, routes=results["routes"], issued=results["issued"])))


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--sha256", dest="digest", required=True)
    parser.add_argument("--final", action="store_true")
    run(**vars(parser.parse_args()))
