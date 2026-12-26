"""Independently compare approved allocation fields with a proposed ML projection.

The caller authenticates the parent via allocation_audit and replays the
evidence producers. This check compares only the documented changes to the
parent wire representation. It neither runs the projection nor infers labels
from missing evidence. A binary border claim is independent of stroke class.
"""

from __future__ import annotations

from scripts.r38_supervision.store import check, encode

from . import masks

_CONTROLS = {"form_style", "carrier_tier", "doc_type"}
_ENTRY = ("static_chrome_kind", "caption_placement")
_LANES = {
    "font",
    "columns",
    "boxes",
    "controls",
    "entry",
    "borders",
    "freight",
    "rotation",
    "tint",
    "independent",
    "independent_types",
}
_UNUSED = dict(used=False, x_start=None, **dict.fromkeys(masks.DIVIDERS, "[UNUSED]"))


def _witness(w, fields):
    check(
        type(w) is dict
        and w.keys() == fields | {"reason", "evidence"}
        and isinstance(w["reason"], str)
        and w["reason"].strip()
        and type(w["evidence"]) is dict
        and w["evidence"],
        "Missing projection support",
    )


def _token(old, new, additions):
    """Both schemas already establish mask = (value is not null). Only nulls may change."""
    before, after = old["values"], new["values"]
    for k, v in before.items():
        if k in additions:
            check(v is None and additions[k] is not None, "Overwriting an observed field")
            v = additions[k]
        other = after[k]
        if v is not other:
            check(
                type(other) is type(v)
                and v == other
                and (type(v) is not float or v != 0 or v.hex() == other.hex()),
                "Unsupported field transition",
            )


def _page(old, new, font):
    if font is None:
        _token(old, new, {})
        return
    _witness(font, {"source", "value"})
    ev = font["evidence"]
    field = "base_font_family"
    prior = old["values"][field]
    check(
        ev["original_value"] == prior
        and type(ev["visible_chars"]) is int
        and ev["visible_chars"] > 0
        and type(ev["denominator"]) is int
        and ev["denominator"] >= ev["in_frame_chars"] >= ev["visible_chars"]
        and ev["lines"]
        and ev["prior_font_sha256"],
        "Detached font counts",
    )
    if prior is None:
        check(
            font["source"] == "pdf_glyph_ink"
            and font["reason"] == "exact_native_glyph_majority"
            and 2 * ev["visible_chars"] > ev["denominator"] >= ev["native_chars"]
            and ev["additional_matched_chars"] > 0,
            "Insufficient family support",
        )
        _token(old, new, {field: font["value"]})
    else:
        check(
            font["source"] == "pdf_raster_ink"
            and font["reason"] == "insufficient_majority_with_raster_print"
            and font["value"] is new["values"][field] is None
            and ev["in_frame_chars"] < 2 * ev["visible_chars"] <= ev["denominator"]
            and ev["denominator"] == ev["in_frame_chars"] + ev["raster_chars"],
            "Unproven font withdrawal",
        )
        _token(new, old, {field: prior})


def _track_witnesses(parent, evidence):
    check(
        type(evidence) is dict
        and evidence.keys() == {"drawn", "starts", "suffix"}
        and type(evidence["drawn"]) is type(evidence["starts"]) is list,
        "Unexpected column proof",
    )
    suffix = evidence["suffix"]
    cut = masks.TRACK_COUNT
    if suffix is not None:
        cut = suffix["start"]
        check(
            suffix["source"] == "separated_banner"
            and type(cut) is int
            and 0 < cut < len(parent)
            and cut == len(suffix["evidence"]["groups"])
            and all(t["values"]["used"] is True for t in parent[:cut])
            and all(not any(t["mask"].values()) for t in parent[cut:]),
            "Unbound column suffix",
        )
    starts = {}
    for event in evidence["starts"]:
        i, x = event["k"], event["x_start"]
        check(
            type(i) is int
            and 0 < i < cut
            and i not in starts
            and parent[i]["values"]["used"] is True
            and event["source"] == "pdf_header_tick"
            and event["evidence"]["object_ids"]
            and type(x) is float,
            "Unbound column start",
        )
        starts[i] = x
    drawn = set()
    ticks = set()
    for event in evidence["drawn"]:
        i, field = event["k"], event["field"]
        check(
            type(i) is int and 0 < i < cut and field in masks.DIVIDERS and (i, field) not in drawn,
            "Duplicate or invalid divider",
        )
        v = parent[i]["values"]
        x = event["evidence"]["x_start"]
        check(v["used"] is True and v[field] is None and x is not None, "Detached divider")
        if event["source"] == "pdf_header_tick":
            check(
                i in starts and starts[i] == x and field == "hdr_left_divider",
                "Unbound header tick",
            )
            ticks.add(i)
        else:
            check(
                event["source"] == "paired_raster"
                and x == v["x_start"]
                and event["evidence"]["band_px"],
                "Invalid paired divider",
            )
        drawn.add((i, field))
    check(ticks == starts.keys(), "Start without drawn tick")
    return cut, starts, drawn


def _divider_masks(new, flags, drawn):
    check(type(flags) is dict and flags.keys() == set(masks.TABLES), "Wrong divider tracks")
    for name, slots in new["tables"].items():
        check(type(flags[name]) is list and len(flags[name]) == len(slots), "Wrong divider count")
        for i, col in enumerate(slots):
            v = col["values"]
            bits = flags[name][i]
            check(type(bits) is dict and bits.keys() == set(masks.DIVIDERS), "Wrong divider fields")
            for h in masks.DIVIDERS:
                w = v[h]
                expected = None
                if name == "cargo" and (i, h) in drawn:
                    check(
                        w is None and v["used"] is True and v["x_start"] is not None,
                        "Unbound divider",
                    )
                    expected = True
                elif w in masks.RULES:
                    expected = w != "none"
                check(bits[h] is expected, "Wrong binary divider")


def _isolated(old, new, e):
    check(
        e.keys()
        == {
            "groups",
            "spans_px",
            "header_id",
            "body_id",
            "width_px",
            "banner_id",
            "strokes",
            "unit",
            "cell_review_sha256",
            "attribute_sha256",
            "source_sha256",
            "isolation_sha256",
        }
        and e["unit"] == "table_bands_v1"
        and all(
            type(e[k]) is str and len(e[k]) == 64
            for k in ("cell_review_sha256", "attribute_sha256", "source_sha256", "isolation_sha256")
        ),
        "Incomplete fixed row evidence",
    )
    actors = {e["header_id"], e["body_id"]}
    groups = e["groups"]
    spans = e["spans_px"]
    n = len(groups)
    width = e["width_px"]
    cites = [i for g in groups for i in g]
    if e["banner_id"] is not None:
        cites.append(e["banner_id"])
    check(
        len(actors) == 2
        and actors <= set(old["region_order"])
        and all(
            not any(new["regions"][new["region_order"].index(r)]["mask"].values()) for r in actors
        )
        and not any(new["conditioning"]["mask"].values())
        and all(not any(col["mask"].values()) for g in old["tables"].values() for col in g)
        and type(width) is int
        and width > 0
        and type(groups) is list
        and 1 < n < masks.TRACK_COUNT
        and n == len(spans)
        and all(type(g) is list and g for g in groups)
        and all(type(i) is int and i >= 0 for i in cites)
        and len(set(cites)) == len(cites)
        and all(0 <= a < c <= width and 0 <= b < d for a, b, c, d in spans)
        and all(spans[i - 1][2] < spans[i][0] for i in range(1, n))
        and max(s[1] for s in spans) < min(s[3] for s in spans),
        "Invalid isolated grouping",
    )
    wanted = [dict(used=True) for _ in groups]
    wanted[0].update(x_start=spans[0][0] / width, hdr_left_divider="none")
    binary = set()
    last = 0
    for s in e["strokes"]:
        i, x = s["k"], s["measured_px"]
        lo, hi = s["band_px"]
        a, b = s["span_px"]
        check(
            s.keys()
            == {
                "k",
                "source",
                "measured_px",
                "weight",
                "band_px",
                "span_px",
                "peak_samples",
                "directional_support_lower_px",
            }
            and type(i) is int
            and last < i < n
            and spans[i - 1][2] < lo <= x <= hi < spans[i][0]
            and lo < hi
            and type(a) is type(b) is int
            and 0 <= a < b
            and 0 < s["peak_samples"] <= b - a
            and 0 < s["directional_support_lower_px"] <= b - a,
            "Unsupported or unlocated heading divider",
        )
        last = i
        wanted[i]["x_start"] = x / width
        if s["source"] == "paired_raster":
            check(s["weight"] is None, "Unproved heading stroke class")
            binary.add((i, "hdr_left_divider"))
        else:
            check(
                s["source"] == "pdf_and_raster" and s["weight"] in masks.WEIGHTS - {"none"},
                "No supported heading stroke",
            )
            wanted[i]["hdr_left_divider"] = s["weight"]
    return wanted, binary


def _globals(old, new, controls, freight, font, columns, flags):
    check(type(freight) is bool and controls.keys() <= _CONTROLS, "Invalid control set")
    desired = {}
    for k, w in controls.items():
        _witness(w, {"value", "source"})
        check(isinstance(w["source"], str) and w["source"].strip(), "Missing control source")
        desired[k] = w["value"]
    if freight:
        desired["has_freight_table"] = False
    _token(old["conditioning"], new["conditioning"], desired)
    _page(old["page"], new["page"], font)
    isolated = []
    if "heading" in columns:
        check(
            columns.keys() == {"heading"} and not controls and not freight,
            "Conflicting heading grants",
        )
        isolated, drawn = _isolated(old, new, columns["heading"])
        cut, starts = masks.TRACK_COUNT, {}
    else:
        cut, starts, drawn = _track_witnesses(old["tables"]["cargo"], columns)
    for name in masks.TABLES:
        slots = new["tables"][name]
        check(type(slots) is list, "Invalid table inventory")
        close = freight and name == "freight"
        for i, (a, b) in enumerate(zip(old["tables"][name], slots, strict=True)):
            if close or (name == "cargo" and i >= cut):
                check(not any(a["mask"].values()) and b["values"] == _UNUSED, "Bad freight closure")
            elif name == "cargo" and i < len(isolated):
                _token(a, b, isolated[i])
            elif name == "cargo" and i in starts:
                _token(a, b, {"x_start": starts[i]})
            else:
                _token(a, b, {})
    _divider_masks(new, flags, drawn)


def _coordinates(w, box, prior, source):
    _witness(w, {"source", "coordinates"})
    coords = w["coordinates"]
    check(
        w["source"] == source
        and type(coords) is dict
        and coords
        and coords.keys() == {k for k in masks.XY if prior[k] is None}
        and all(
            type(coords[k]) is float
            and type(x) in (float, int)
            and coords[k].hex() == float(x).hex()
            for k, x in zip(masks.XY, box, strict=True)
            if k in coords
        ),
        "Incomplete or displaced allocation",
    )
    return coords.copy()


def _tint(rid, w, prior, frame, changes):
    _witness(w, {"source", "fill_style"})
    ev = w["evidence"]
    kind, role = prior["region_kind"], prior["semantic_role"]
    header = kind in {"cargo_header", "brand_header"} or role in {
        "cargo_header",
        "container_header",
    }
    check(
        rid in frame.eligible
        and rid in frame.centers
        and rid not in frame.moved
        and kind
        and role
        and prior["fill_style"] is None
        and w["fill_style"] == ("shaded_header" if header else "light_tint")
        and w["source"] in {"reverse_header", "underprint"}
        and w["reason"] == "interrupted_panel"
        and ev["native_ids"]
        and ev["native_ids"] == sorted(set(ev["native_ids"]))
        and all(type(j) is int and j >= 0 for j in ev["native_ids"])
        and type(ev["region_index"]) is int
        and ev["region_index"] == int(rid[1:]) - 1,
        "Unbound panel",
    )
    # Independently reassert the calibrated 12 px strip/square tests and
    # seven-unit CIELAB threshold, including the candidate's actual extent.
    reverse = w["source"] == "reverse_header"
    support = ev["support" if reverse else "panel"]
    n = support["supporting_pixels" if reverse else "exact_pixels"]
    x, y, u, v = ev["interior_px"]
    width, height = u - x, v - y
    check(
        min(width, height) >= 12
        and support["interior_pixels"] == width * height
        and n <= width * height < 2 * n
        and 0 < support["square_min"] <= 12 * 12
        and 12 * height < 2 * support["vertical_band_min"] <= 24 * height
        and 12 * width < 2 * support["horizontal_band_min"] <= 24 * width,
        "Unproved panel support",
    )
    if reverse:
        check(
            header
            and role in {"document_title", "cargo_header", "container_header"}
            and ev["components"] >= len(ev["native_ids"])
            and ev["paper_l"] - ev["panel_lab"][0] >= 2 * 7
            and ev["threshold_l"] == (ev["paper_l"] + ev["panel_lab"][0]) / 2
            and n >= ev["panel_color_pixels"] > width * height / 2
            and 4 <= ev["background_squares"] <= (width - 11) * (height - 11)
            and 0 <= ev["max_distance"] < 7
            and sum(f["majority"] for f in ev["flanks"].values()) >= 2
            and all(
                f["majority"] is (2 * f["paper_pixels"] > f["pixels"])
                for f in ev["flanks"].values()
            ),
            "Incomplete header shade",
        )
    else:
        panel = ev["panel"]
        check(
            panel["pdf_objects"]
            and not panel["clipped_objects"]
            and panel["delta_e"] >= 7
            and panel["interior_px"] == ev["interior_px"]
            and ev["object_indices"]
            and ev["changed_pixels"] > 0
            and ev["covered_pixels"] == panel["interior_pixels"] < 2 * ev["visible_pixels"]
            and panel["exact_pixels"] == ev["visible_pixels"] + ev["changed_pixels"],
            "Incomplete opaque underprint",
        )
    changes["fill_style"] = w["fill_style"]


def _entry(w, prior, changes):
    _witness(w, set(_ENTRY))
    check(
        all(w[k] == "none" and prior[k] is None for k in _ENTRY)
        and prior["n_static_lines_bucket"] is prior["caption_h_norm"] is None
        and prior["fill_style"] in (None, "none"),
        "Unsupported entry-only assignment",
    )
    if w["reason"] == "direct_entry_only_with_reversible_pdf_ink":
        ev = w["evidence"]
        check(
            prior["orientation"] == "horizontal"
            and prior["semantic_role"]
            and prior["region_kind"]
            and ev["owner_indices"]
            and ev["native_indices"]
            and len(ev["object_indices"]) == len(ev["native_indices"])
            and all(ev["object_indices"])
            and ev["unexplained_ink_pixels"] == 0
            and ev["changed_pixels"] > 0
            and len(ev["delta_sha256"]) == 64
            and all(
                a <= x < y <= b
                for a, x, y, b in zip(
                    ev["interior_px"][:2],
                    ev["delta_px"][:2],
                    ev["delta_px"][2:],
                    ev["interior_px"][2:],
                    strict=True,
                )
            ),
            "Unverified PDF intervention",
        )
    changes.update({k: "none" for k in _ENTRY if prior[k] is None})


def _rotation(rid, w, prior, frame, changes):
    """Check the optional placement and height independently of direction."""
    check(
        type(w) is dict
        and w.keys() == {"orientation", "caption_h_norm", "evidence"}
        and rid in frame.eligible
        and rid in frame.centers
        and prior["region_kind"] == prior["semantic_role"] == "margin_sidebar"
        and prior["caption_placement"] in (None, "rotated_sidebar")
        and prior["orientation"] is prior["caption_h_norm"] is None
        and w["orientation"] == "rotated_ccw_90",
        "Unsupported rotation assignment",
    )
    ev = w["evidence"]
    check(
        type(ev) is dict
        and ev.get("source") == "pdf_advance_visible_ink"
        and type(ev.get("lines")) is list
        and ev["lines"]
        and "height_source" in ev
        and type(ev.get("height_line_ids")) is list,
        "Missing rotation evidence",
    )
    if "placement" in ev:
        q = ev["placement"]
        check(
            prior["caption_placement"] is None
            and prior["static_chrome_kind"] != "none"
            and prior["n_static_lines_bucket"] in (None, "1")
            and q["value"] == "rotated_sidebar"
            and q["source"] == "paired_stationery_and_pdf_ink"
            and type(q["attribute_call_id"]) is int
            and q["attribute_call_id"] > 0
            and type(q["native_idx"]) is int
            and q["native_idx"] >= 0
            and type(q["transcription_disputed"]) is bool
            and (not q["transcription_disputed"] or w["caption_h_norm"] is None)
            and q["owner_indices"]
            and all(type(i) is int and i >= 0 for i in q["owner_indices"])
            and len(ev["lines"]) == 1
            and ev["lines"][0]["native_idx"] == q["native_idx"]
            and ev["lines"][0]["changed_pixels"] > 0
            and ev["lines"][0]["object_indices"],
            "Unsupported sidebar placement",
        )
        changes["caption_placement"] = q["value"]
    changes["orientation"] = w["orientation"]
    height = w["caption_h_norm"]
    if height is None:
        check(ev["height_source"] is None and not ev["height_line_ids"], "Lost height witness")
    else:
        check(
            type(height) is float
            and height > 0
            and prior["n_static_lines_bucket"] not in (None, "0")
            and ev["height_source"] == "ocr_whole_line"
            and ev["height_line_ids"],
            "Unsupported sidebar height",
        )
        changes["caption_h_norm"] = height


def _borders(old, drawn, absent, present, prior, changes):
    """Neither new coordinates nor whitespace alone authorize a binary border."""
    check(
        old.keys() | drawn.keys() | absent.keys() <= present.keys() == set(masks.SIDES)
        and old.keys().isdisjoint(drawn)
        and absent.keys().isdisjoint(old)
        and absent.keys().isdisjoint(drawn),
        "Unknown, duplicate or contradictory border",
    )
    for k, s in zip(masks.XY, masks.SIDES, strict=True):
        field = "border_" + s
        fine = prior[field]
        expected = None if fine is None else fine != "none"
        if s in old or s in drawn or s in absent:
            check(prior[k] is not None and fine is None, "Border without free parent side")
            if s in absent:
                w = absent[s]
                check(
                    type(w) is dict
                    and all(
                        isinstance(w.get(n), str) and w[n].strip() for n in ("reason", "source")
                    ),
                    "No negative border witness",
                )
                changes[field] = "none"
                expected = False
            else:
                check(
                    old[s] is True if s in old else drawn[s] == "cross_section",
                    "Unsupported binary border",
                )
                expected = True
        check(present[s] is expected, "Detached border mask")


def check_projection(parent, extra, result, frame):
    """Check all named, erased and padding slots. frame=None denotes a restricted page."""
    check(
        type(result) is dict
        and result.keys() == {"targets", "drawn", "bounds", "border_present", "divider_present"}
        and type(extra) is dict,
        "Unexpected projection fields",
    )
    old = parent["targets"]
    new = masks.validate(result["targets"])
    order = old["region_order"]
    ids = set(order)
    present = result["border_present"]
    check(
        new["region_order"] == order
        and type(new["regions"]) is list
        and type(present) is dict
        and present.keys() == ids,
        "Changed projection inventory",
    )
    if frame is None:
        _divider_masks(new, result["divider_present"], set())
        check(
            not extra
            and result["drawn"] == parent["drawn"] == {}
            and result["bounds"] == parent["bounds"] == {}
            and present == {rid: dict.fromkeys(masks.SIDES) for rid in ids}
            and encode(old) == encode(new),
            "Restricted overlay",
        )
        return

    check(extra.keys() == _LANES and frame.boxes.keys() == ids, "Detached projection")
    boxes, independent = extra["boxes"], extra["independent"]
    typed = extra["independent_types"]
    check(type(typed) is dict and typed.keys() <= independent.keys(), "Detached type grant")
    entry, rotation = extra["entry"], extra["rotation"]
    controls, freight, borders = extra["controls"], extra["freight"], extra["borders"]
    check(
        type(borders) is dict
        and borders.keys() == {"drawn", "absent", "diagnostics"}
        and type(borders["diagnostics"]) is dict,
        "Bad border evidence",
    )
    drawn, absent = borders["drawn"], borders["absent"]
    additions = boxes, entry, rotation, drawn, absent, extra["tint"]
    check(
        type(controls) is dict
        and all(type(d) is dict and d.keys() <= ids for d in (*additions, independent))
        and rotation.keys().isdisjoint(entry)
        and extra["tint"].keys().isdisjoint(entry)
        and all(type(t) is dict and t for d in (drawn, absent) for t in d.values()),
        "Unknown or empty projection claim",
    )
    check(
        all(
            independent.keys().isdisjoint(d)
            for d in (*additions, parent["bounds"], parent["drawn"])
        ),
        "Independent coordinates cannot authorize related fields",
    )
    _globals(
        old, new, controls, freight, extra["font"], extra["columns"], result["divider_present"]
    )
    expected_drawn = parent["drawn"].copy()
    for i, rid in enumerate(order):
        prior_token, projected = old["regions"][i], new["regions"][i]
        prior = prior_token["values"]
        changes = {}
        if rid in independent:
            # Both original type votes need a separate native heading witness.
            check(
                not any(prior_token["mask"].values()) and all(v is None for v in prior.values()),
                "Independent coordinates require a fully erased parent",
            )
            changes = _coordinates(
                independent[rid], frame.boxes[rid], prior, "independent_geometry"
            )
            if rid in typed:
                check(
                    independent[rid]["evidence"].get("prior_veto")
                    not in {"category_dispute", "linked_distinct_group", "dependent_freight"}
                    and independent[rid]["reason"]
                    not in {
                        "independently_measured_compartment",
                        "independent_distinct_assignment",
                        "independent_freight_assignment",
                    },
                    "Typed disputed compartment",
                )
                w = typed[rid]
                _witness(w, {"source", "semantic_role", "region_kind"})
                evidence = w["evidence"]
                ids = independent[rid]["evidence"].get("native_ids")
                check(
                    w["source"] == "paired_role_kind"
                    and w["reason"] == "matched_native_title"
                    and type(evidence.get("region_index")) is int
                    and evidence["region_index"] + 1 == int(rid[1:])
                    and type(ids) is list
                    and ids
                    and ids == evidence.get("native_ids")
                    and type(evidence.get("title_native_id")) is int
                    and evidence["title_native_id"] in ids,
                    "Unbound paired type evidence",
                )
                changes.update(semantic_role=w["semantic_role"], region_kind=w["region_kind"])
        elif rid in boxes:
            changes = _coordinates(boxes[rid], frame.boxes[rid], prior, "allocated_region")
            ev = boxes[rid]["evidence"]
            if "cargo_component" in ev:
                w = ev["cargo_component"]
                check(
                    w.keys() == {"role", "cell_review_sha256", "attribute_review_sha256"}
                    and w["role"] in ("cargo_header", "cargo_canvas")
                    and {k: v for k, v in prior.items() if v is not None}
                    == dict(semantic_role=w["role"], region_kind=w["role"])
                    and ev["placement_paired"] is True
                    and ev["native_ids"]
                    and ev["peer_count"] == len(order) - 1
                    and changes.keys() == set(masks.XY)
                    and all(
                        rid not in group
                        for group in (
                            frame.moved,
                            frame.eligible,
                            frame.centers,
                            parent["bounds"],
                            entry,
                            rotation,
                            drawn,
                            absent,
                            parent["drawn"],
                        )
                    )
                    and not any(new["conditioning"]["mask"].values())
                    and not any(any(t["mask"].values()) for g in new["tables"].values() for t in g),
                    "Unisolated cargo coordinates",
                )
        if rid in extra["tint"]:
            _tint(rid, extra["tint"][rid], prior, frame, changes)
        if rid in entry:
            _entry(entry[rid], prior, changes)
        if rid in rotation:
            _rotation(rid, rotation[rid], prior, frame, changes)
        previous = parent["drawn"].get(rid, {})
        check(type(present[rid]) is dict, "Invalid border mask")
        _borders(previous, drawn.get(rid, {}), absent.get(rid, {}), present[rid], prior, changes)
        if changes and rid not in independent:
            check(any(prior_token["mask"].values()), "Revived an erased cell")
        if rid in drawn:
            expected_drawn[rid] = previous | dict.fromkeys(drawn[rid], True)
        _token(prior_token, projected, changes)

    # Every coordinates witness above consumed the entire absent subset of
    # one cell. That cell has no residual coordinate inequality to train on.
    expected_bounds = {rid: w for rid, w in parent["bounds"].items() if rid not in boxes}
    check(
        encode(expected_bounds) == encode(result["bounds"])
        and encode(expected_drawn) == encode(result["drawn"]),
        "Incorrect sparse constraints",
    )
