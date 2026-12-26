"""Positive physical evidence for V7. No semantic, completeness or permission claims.

Input is one trusted Evidence.measure result, its hash-bound extraction proposal
and the aligned page. The caller verifies the measurement archive (or directly
runs measure) and guards scope. Proof paths are rooted at row/ or proposal/.
Measurements use continuous pixel edges on deskew_wh. We preserve corroborated
canonical positions and the two independent width observations. A coordinate
mask concerns local evidence, conditional on the proposed region or track.
It is neither a loss mask nor a statement that the proposal is correct.

The dark-run profile and directional CIELAB scan are different tests on the
same pixels. On 4,662 eligible development sides in audit-00822, ignoring the
PDF and using these two raster tests put 4,660 canonical centers within 1 px
of the PDF. But even where raster weight classes agreed, only 2,150/3,928
matched the declaration. No physical weight is inferred from raster width.
This PDF-selected control does not measure precision on scans.
"""

from __future__ import annotations

import math
from collections import Counter

from scripts.r38_refine import geometry, geometry_checks
from scripts.r38_supervision.pixels_lines import stroke
from scripts.r38_supervision.store import check, encode, sha

_SIDES = ("left", "top", "right", "bottom")
# Same allowlist as membership.LANES. Avoid importing the historical model
# stack into the independent pixel-only replay environment.
_LANES = {
    "development": "development",
    "boundary_review": "known_form",
    "sparse_review": "sparse_review",
}
# Half a pixel of quantization in each of two measurements. Never permit a
# shared-wall adjustment beyond A3.1, even on an unusually small page.
_PIXEL = 1
_SHARED = 0.003
# Same support, PDF span and two-flank width tolerances as rule_audit.
_SUPPORT = 0.80
_PATH_SPAN = 0.90
_WIDTH_PX = 2


def _bind(row, p, page):
    b = p["split_binding"]
    q = row["rules"]
    digest = p["proposal_sha256"]
    check(
        all(item["training_approved"] is False for item in (row, q, page, p, b))
        and (row["sha256"], row["page_index"])
        == (b["sha256"], b["page_index"])
        == (page["source_sha256"], page["source_page_index"])
        and row["logical_index"] == page["page_index"]
        and row["pdf_id"] == page["pdf_id"]
        and row["stage_status"] == p["stage_status"]
        and row["proposal_sha256"]
        == digest
        == q["proposal_sha256"]
        == sha(encode({k: v for k, v in p.items() if k != "proposal_sha256"}))
        and b["disposition"] == q["disposition"] in _LANES
        and row["annotation_lane"] == _LANES[b["disposition"]]
        and b["development_eligible"] is (row["annotation_lane"] == "development")
        and (b["development_eligible"] or page["raster_only"] is False)
        and b["split"] == page["split"] in ("train", "expansion")
        and b["role"] == page["role"]
        and b["use"] == page["use"] == "bill"
        and all(
            page[k] == p[k]
            for k in (
                "source_sha256",
                "source_page_index",
                "page_index",
                "pdf_id",
                "page_sha256",
                "raster_sha256",
                "deskew_wh",
                "deskew_M_fwd",
                "deskew_M_inv",
                "width_raw",
                "height_raw",
                "clockwise_degrees",
                "raster_only",
                "use",
                "split",
                "role",
            )
        )
        and min(page["deskew_wh"]) > 0
        and (p["regions"] is None)
        == (q["regions"] is None)
        == bool(p["reader_errors"])
        == (p["stage_status"] == "reader_failed"),
        "Detached or restricted physical evidence",
    )
    ink, a = row["ink"], row["allocation"]
    if p["regions"] is None:
        check(ink is a is p["pixel_audit"] is None, "Allocation despite failed reader")
        return
    check(
        bool(p["regions"])
        and ink["training_approved"] is a["training_approved"] is False
        and digest == ink["proposal_sha256"] == a["proposal_sha256"]
        and ink["deskewed_bgr_sha256"] == q["deskewed_bgr_sha256"]
        and a["scope"] == "conditional_allocation_only"
        and a["physical_strokes_changed"] is a["writable_area_claimed"] is False
        and a["ink_sha256"] == sha(encode(ink))
        and len({r["id"] for r in p["regions"]}) == len(p["regions"])
        and [r["id"] for r in p["regions"]] == [r["id"] for r in q["regions"]],
        "Detached rule or allocation measurements",
    )


def _result(proof, *reasons, status="unresolved", x=None, n=None, path=None):
    observed = x is not None
    return dict(
        status=status,
        mask=observed,
        coordinate_mask=observed,
        weight_mask=path is not None,
        center_px=x,
        coordinate_norm=x / n if observed else None,
        width_pt=path["width_pt"] if path else None,
        weight=path["weight"] if path else None,
        device_hairline=(path["width_px"] is None) if path else None,
        proof=proof,
        reasons=list(reasons),
    )


def _overlap(a, b):
    return min(a[1], b[1]) - max(a[0], b[0])


def _eligible(band, span):
    # A long detected side cannot establish an interrupted header tick.
    # Charge *all* missing samples to the particular interval under test.
    lo, hi = band["span_px"]
    missing = hi - lo - band["peak_samples"]
    return _overlap(span, (lo, hi)) - missing >= _SUPPORT * (span[1] - span[0])


def _match_path(e, path, proof):
    span = e["span_px"]
    for j, witness in enumerate(path["witnesses"]):
        if _overlap(span, witness["span_px"]) < _PATH_SPAN * (span[1] - span[0]):
            continue
        for i, original in enumerate(e["vector_matches"]):
            if (
                not original["clipped"]
                and not original["dashed"]
                and tuple(witness["object_id"]) == tuple(original["object_id"])
                and round(path["width_pt"], 5) == original["width_pt"] == e["corroborated_pt"]
                and round(path["center_px"] - e["measured_px"], 3) == original["offset_px"]
            ):
                proof.update(witness_index=j, vector_match_index=i)
                return True
    return False


def _positive(band, proof, n, x, e=None):
    """Check a region, vertical track segment, or a detector-only rectangle side."""
    if e is not None and e["status"] != "observed":
        reasons = [e["status"]]
        if band["status"] == "dark_band" or band["paths"]:
            reasons.append("contrary_rule_evidence")
        return _result(proof, *reasons)
    if band["status"] != "dark_band":
        return _result(proof, band["status"])
    pdf = band["pdf_status"]
    if pdf not in ("no_matching_declaration", "corroborated"):
        return _result(proof, pdf)
    check(len(band["paths"]) == int(pdf == "corroborated"), "Detached PDF path status")
    start, stop = band["band_px"]
    check(start < stop and (start + stop) / 2 == band["center_px"], "Detached dark band")
    pts = [x, band["center_px"]]
    proof["band_width_px"] = stop - start
    if e is not None:
        proof["source_width_px"] = e["width_px"]
        if e["weight"] == "dashed" or "vector_conflict" in e:
            return _result(proof, "discontinuous_or_conflicting_declaration")
        if e["support_px"] < _SUPPORT * (e["span_px"][1] - e["span_px"][0]):
            return _result(proof, "weak_directional_support")
        if abs(e["width_px"] - (stop - start)) > _WIDTH_PX:
            return _result(proof, "raster_width_conflict")
        pts.append(e["measured_px"])
    if not _eligible(band, e["span_px"] if e else band["span_px"]):
        return _result(proof, "insufficient_local_band")
    path = None
    if pdf == "corroborated":
        path = band["paths"][0]
        pts.append(path["center_px"])
    proof["spread_px"] = max(pts) - min(pts)
    if min(pts) < 0 or max(pts) > n or proof["spread_px"] > min(_PIXEL, _SHARED * n):
        return _result(proof, "position_conflict")
    if path:
        check(
            path["weight"] == stroke(path["width_pt"]) and path["witnesses"],
            "Detached declaration weight",
        )
        if e is not None and (
            "corroborated_pt" not in e
            or e["weight"] != path["weight"]
            or not _match_path(e, path, proof)
        ):
            return _result(proof, "declaration_disagreement")
        return _result(proof, status="pdf_and_raster", x=x, n=n, path=path)
    if e is None:
        return _result(proof, "dark_band_only")
    if "vector_matches" in e:
        # A clipped or short path cannot certify width. It need not veto
        # the two raster observations if even the rejected declarations
        # refer to the same location. Offsets in pixels_support are rounded
        # to three decimal places; require the full interval to agree.
        matches = e["vector_matches"]
        geometries = {(m["offset_px"], m["width_pt"]) for m in matches}
        if len(geometries) != 1 or any(m["dashed"] for m in matches):
            return _result(proof, "competing_declarations")
        center = e["measured_px"] + matches[0]["offset_px"]
        spread = max(*pts, center + 0.0005) - min(*pts, center - 0.0005)
        if spread > min(_PIXEL, _SHARED * n):
            return _result(proof, "unconfirmed_declaration")
        proof["unverified_path_spread_bound_px"] = spread
    return _result(proof, "physical_weight_unresolved", status="paired_raster", x=x, n=n)


def _cuts(row, p, wh):
    """Retain applied proof-carrying adjustments only. Never infer an open border."""
    by_id = {r["id"]: (r, q) for r, q in zip(p["regions"], row["rules"]["regions"], strict=True)}
    a = row["allocation"]
    seen = {}
    seams = []
    cuts = {}
    for j, change in enumerate(a["changes"]):
        slots = change["sides"]
        check(
            (change["kind"], len(slots)) in (("extend_to_clear_cut", 1), ("separate_on_paper", 2)),
            "Bad clear-cut group",
        )
        cut = change["cut_px"]
        safe = True
        for slot in slots:
            rid, side = slot["region_id"], slot["side"]
            i = _SIDES.index(side)
            r, audit = by_id[rid]
            box = a["allocation_px"][rid]
            check(
                (rid not in seen or seen[rid] == (side, cut))
                and geometry_checks.available(r, side)
                and box[i] == cut
                and 0 <= box[0] < box[2] <= wh[0]
                and 0 <= box[1] < box[3] <= wh[1]
                and all(
                    math.isclose(
                        slot["original_px"] if i == k else box[k],
                        v * wh[k % 2],
                        abs_tol=1e-8,
                        rel_tol=0,
                    )
                    for k, v in enumerate(r["box_norm_canonical"])
                ),
                "Detached or collapsed clear cut",
            )
            seen[rid] = (side, cut)
            b = audit["edges"][side]
            safe &= b["status"] == "weak_or_open" and not b["paths"]
        seams.append(
            dict(index=j, cells=[(s["region_id"], s["side"]) for s in slots], safe=safe, cut=cut)
        )
    # One long edge may face multiple narrower cells. Preserve the connected
    # cut atomically even if only one member encounters contrary evidence.
    for group in geometry._groups(seams):
        indexes = [g["index"] for g in group]
        clear = all(g["safe"] for g in group)
        for g in group:
            for key in g["cells"]:
                cuts[key] = (indexes, g["cut"], clear)
    check(seen.keys() == a["allocation_px"].keys(), "Unaccounted allocation")
    return cuts


def _dimensions(edges, audit, wh):
    dims = {}
    for i, name in enumerate(("width", "height")):
        a, b = edges[_SIDES[i]], edges[_SIDES[i + 2]]
        if audit["dimensions"][name]["status"] == "crossed_or_coincident":
            # Never keep both coordinates of the same physical stroke.
            for e in (a, b):
                e.update(_result(e["proof"], *e["reasons"], "opposing_edge_conflict"))
        ok = a["coordinate_mask"] and b["coordinate_mask"]
        delta = b["center_px"] - a["center_px"] if ok else None
        check(not ok or delta > 0, "Collapsed physical dimension")
        kind = (
            "conditional_allocation"
            if "clear_cut" in (a["status"], b["status"])
            else "stroke_centers"
        )
        dims[name] = dict(
            status=kind if ok else "unresolved",
            mask=ok,
            size_px=delta,
            size_norm=delta / wh[i] if ok else None,
        )
    return dims


def _facing(regions, i, slot):
    """Require two entire coextensive sides and no competing contact on this line."""
    box = regions[i]["box_norm_canonical"]
    axis = slot % 2
    along = 1 - axis
    lo, hi = box[along::2]
    facing = None
    for j, r in enumerate(regions):
        if i == j:
            continue
        other = r["box_norm_canonical"]
        if box[slot] not in (other[axis], other[axis + 2]):
            continue
        start, end = other[along::2]
        if max(lo, start) >= min(hi, end):
            continue
        if facing is not None or other[(slot + 2) % 4] != box[slot] or (lo, hi) != (start, end):
            return None
        facing = j
    return facing


def _shared_wall(row, p, i, slot, n, prior):
    """Use a complete opposing scan only for a censored view of the same PDF stroke.

    An outer OCR limit can fall exactly on the canonical coordinate, between
    pixel centres. The neighbouring scan can see a dark core that the bounded
    scan missed. Do not extend the search through someone else's OCR, move
    either edge or combine partial support. Both sides retain their own
    declarations, measured footprints and traceable scan references.
    """
    regions, audits = p["regions"], row["rules"]["regions"]
    side, opposite = _SIDES[slot], _SIDES[(slot + 2) % 4]
    r = regions[i]
    e = r["edge_details"][side]
    band = audits[i]["edges"][side]
    x = e["canonical_px"]
    length = e["span_px"][1] - e["span_px"][0]
    direction = -1 if slot < 2 else 1
    allocated = row["allocation"]["allocation_px"]
    if not (
        band["pdf_status"] == "corroborated"
        and band["comparison"] == "position_supported"
        and len(band["paths"][0]["witnesses"]) == 1
        and r["id"] not in allocated
        and r["vlm_borders"][side] is True
        and e["mode"] == "edge"
        and 0 < e["support_px"] < length
        and e["continuity"] == round(e["support_px"] / length, 4)
        and x == e["measured_px"] == e["outer_limit_px"] == e["search_px"][slot // 2]
        and direction * (x - e["inner_limit_px"]) > 0
    ):
        return prior
    j = _facing(regions, i, slot)
    if j is None:
        return prior
    other = regions[j]
    scan = other["edge_details"][opposite]
    dimension = ("width", "height")[slot % 2]
    if not (
        other["id"] not in allocated
        and other["vlm_borders"][opposite] is True
        and audits[j]["edges"][opposite] == band
        and all(
            audits[k]["dimensions"][dimension]["status"] != "crossed_or_coincident" for k in (i, j)
        )
        and scan["status"] == "observed"
        and scan["mode"] == "edge"
        and scan["weight"] == e["weight"]
        and scan["canonical_px"] == x
        and direction * (scan["inner_limit_px"] - x) > 0
        and direction * (x - scan["outer_limit_px"]) >= 0
        and scan["span_px"] == e["span_px"]
        and scan["support_px"] == length
        and scan["continuity"] == 1
        and len(e.get("vector_matches", ())) == len(scan.get("vector_matches", ())) == 1
        and "corroborated_pt" in e
    ):
        return prior

    # The entire core must be inside BOTH the receiver's measured footprint
    # and the independent dark band. In particular a white false peak cannot
    # be promoted before drawn_edges gets a chance to relocalize it.
    y = scan["measured_px"]
    a, b = band["band_px"]
    path = band["paths"][0]
    radius = scan["width_px"] / 2
    widths = e["width_px"], scan["width_px"], b - a, path["width_px"] or 0
    if not (
        direction * (y - x) > 0
        and scan["search_px"][0] <= y <= scan["search_px"][1]
        and min(x, y) <= path["center_px"] <= max(x, y)
        and a <= y - radius < y + radius <= b
        and abs(y - x) + radius <= e["width_px"] / 2
        and max(widths) - min(widths) <= _WIDTH_PX
    ):
        return prior
    peer = dict(
        source=f"proposal/regions/{j}/edge_details/{opposite}",
        band=f"row/rules/regions/{j}/edges/{opposite}",
        support_px=scan["support_px"],
    )
    confirmed = _positive(band, peer, n, x, scan)
    proof = dict(prior["proof"])
    if confirmed["status"] != "pdf_and_raster" or not _match_path(e, path, proof):
        return prior
    proof.update(support_px=e["support_px"], shared_wall=peer, spread_px=peer["spread_px"])
    return _result(proof, status="pdf_and_raster", x=x, n=n, path=path)


def _region(i, row, p, wh, cuts):
    r, audit = p["regions"][i], row["rules"]["regions"][i]
    out = {}
    for k, side in enumerate(_SIDES):
        b, e = audit["edges"][side], r["edge_details"][side]
        n = wh[k % 2]
        check(
            b["source_status"] == e["status"]
            and b["source_weight"] == e["weight"] == r["borders"][side]
            and (e["status"] == "ownership_conflict" or e["span_px"] == b["span_px"])
            and b["query_px"] == r["box_norm_canonical"][k] * n
            and (
                e["status"] != "observed"
                or math.isclose(b["query_px"], e["canonical_px"], rel_tol=0, abs_tol=1e-8)
            ),
            "Detached side evidence",
        )
        proof = dict(
            source=f"proposal/regions/{i}/edge_details/{side}",
            band=f"row/rules/regions/{i}/edges/{side}",
        )
        key = (r["id"], side)
        if key in cuts:
            indexes, cut, safe = cuts[key]
            proof["allocation"] = [f"row/allocation/changes/{j}" for j in indexes]
            result = (
                _result(proof, "border_unresolved", status="clear_cut", x=cut, n=n)
                if safe
                else _result(proof, "unconfirmed_cut_group")
            )
        else:
            x = e["canonical_px"] if e["status"] == "observed" else None
            result = _positive(b, proof, n, x, e)
            if result["reasons"] == ["weak_directional_support"]:
                result = _shared_wall(row, p, i, k, n, result)
        out[side] = result
    return dict(id=r["id"], edges=out, dimensions=_dimensions(out, audit, wh))


def _rectangle(i, rect, wh):
    out = {}
    for k, side in enumerate(_SIDES):
        b = rect["edges"][side]
        proof = dict(band=f"row/rules/rectangles/{i}/edges/{side}")
        check(b["center_px"] == rect["box_px"][k], "Detached detector side")
        out[side] = _positive(b, proof, wh[k % 2], b["center_px"])
    return dict(index=i, edges=out, dimensions=_dimensions(out, rect, wh))


def _vertical(rules):
    for group in ("regions", "rectangles"):
        for i, rect in enumerate(rules[group]):
            for side in ("left", "right"):
                b = rect["edges"][side]
                if b["status"] == "dark_band":
                    yield b, f"row/rules/{group}/{i}/edges/{side}"


def _segment(e, name, j, section, vertical, width):
    proof = dict(source=f"proposal/pixel_audit/table_evidence/{name}/{j}/{section}")
    if e["status"] != "observed":
        return _result(proof, e["status"])
    x = e["measured_px"]
    matches = [
        (b, path)
        for b, path in vertical
        if abs(x - b["center_px"]) <= _PIXEL and _eligible(b, e["span_px"])
    ]
    if not matches:
        return _result(proof, "no_local_vertical_band")
    # Several detectors may have seen the very same rule. Never break ties
    # between different locations or conflicting declarations by confidence.
    if len({tuple(b["band_px"]) for b, _ in matches}) != 1:
        return _result(proof, "competing_vertical_bands")
    results = [_positive(b, dict(proof, band=path), width, x, e) for b, path in matches]
    confirmed = [v for v in results if v["coordinate_mask"]]
    if not confirmed:
        return (
            results[0]
            if len(results) == 1
            else _result(proof, *sorted({r for v in results for r in v["reasons"]}))
        )
    if len(confirmed) != len(results) or len({v["width_pt"] for v in confirmed}) != 1:
        return _result(proof, "competing_declarations")
    return confirmed[0]


def _table(p, name, vertical, width):
    label = name + "_columns"
    cols, slots = p[label], p["masks"][label]
    raw = p["pixel_audit"]["table_evidence"][name]
    check(len(slots) == 7, "Bad source track count")
    if cols is None:
        check(slots == ["unresolved"] * 7, "Unmasked unknown track")
        return dict(status="unresolved", source_slots=slots.copy(), tracks=None)
    check(
        len(cols) <= 7
        and len(raw) == max(0, len(cols) - 1)
        and slots[len(cols) :] == ["unused"] * (7 - len(cols))
        and all(s in ("proposed", "unresolved") for s in slots[: len(cols)]),
        "Detached track evidence",
    )
    tracks = []
    for k, col in enumerate(cols):
        check(k == col["k"], "Detached column order")
        if not k:
            # First x_start is an OCR extent. It is not a measured divider.
            def first():
                return _result(dict(source=f"proposal/{label}/0"), "initial_text_anchor")

            tracks.append(
                dict(
                    k=0,
                    header=first(),
                    body=first(),
                    x_start=None,
                    x_start_mask=False,
                    reasons=["initial_text_anchor"],
                )
            )
            continue
        record = raw[k - 1]
        check(
            record["k"] == k
            and record["header"]["weight"] == col["hdr_left_divider"]
            and record["body"]["weight"] == col["body_left_divider"],
            "Detached track segment",
        )
        pair = {
            section: _segment(record[section], name, k - 1, section, vertical, width)
            for section in ("header", "body")
        }
        observed = [record[s]["measured_px"] for s in pair if record[s]["status"] == "observed"]
        x = col["x_start"]
        reasons = []
        if slots[k] != "proposed" or x is None:
            reasons.append("unresolved_source_track")
        elif not any(v["coordinate_mask"] for v in pair.values()):
            reasons.append("no_corroborated_segment")
        elif not 0 <= x <= 1 or any(abs(x * width - y) > _PIXEL for y in observed):
            reasons.append("track_position_conflict")
        tracks.append(
            dict(
                k=k,
                **pair,
                x_start=x if not reasons else None,
                x_start_mask=not reasons,
                reasons=reasons,
            )
        )
    return dict(
        status="proposed_tracks" if cols else "proposed_empty",
        source_slots=slots.copy(),
        tracks=tracks,
    )


def analyze(row: dict, proposal: dict, page: dict) -> dict:
    """Return local evidence only. A null value never proves an absent rule or table."""
    _bind(row, proposal, page)
    wh = page["deskew_wh"]
    rules = row["rules"]
    rects = [_rectangle(i, r, wh) for i, r in enumerate(rules["rectangles"])]
    regions = tables = None
    review = []
    counts = Counter()
    if proposal["regions"] is None:
        review.append("reader_failed")
    else:
        cuts = _cuts(row, proposal, wh)
        regions = [_region(i, row, proposal, wh, cuts) for i in range(len(proposal["regions"]))]
        vertical = list(_vertical(rules))
        tables = {
            name: _table(proposal, name, vertical, wh[0])
            for name in ("cargo", "container", "freight")
        }
        for field in ("substantial_overlap_pairs", "polygon_center_outside"):
            if row["allocation"]["after"][field]:
                review.append(field)
        if len(regions) > 52:
            review.append("region_overflow")
        for r in proposal["regions"]:
            x, y, u, v = r["box_norm_canonical"]
            if not (0 <= x < u <= 1 and 0 <= y < v <= 1):
                review.append("invalid_box")
        for table in tables.values():
            for track in table["tracks"] or []:
                counts["x_start"] += int(track["x_start_mask"])
                for key in ("header", "body"):
                    counts[key + "/" + track[key]["status"]] += 1
    for name, items in (("region", regions), ("rectangle", rects)):
        for item in items or []:
            for e in item["edges"].values():
                counts[name + "/" + e["status"]] += 1
                if (
                    "contrary_rule_evidence" in e["reasons"]
                    or "opposing_edge_conflict" in e["reasons"]
                    or "unconfirmed_cut_group" in e["reasons"]
                ):
                    review.append("contrary_rule_evidence")
    return dict(
        proposal_sha256=proposal["proposal_sha256"],
        training_approved=False,
        reuse_approved=False,
        regions=regions,
        rectangles=rects,
        tables=tables,
        counts=dict(sorted(counts.items())),
        review_reasons=sorted(set(review)),
    )
