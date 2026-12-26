"""Direct wire deltas and ternary topology for authenticated, schema-checked payloads."""

from collections import Counter

from scripts.r38_supervision.store import check, encode, sha

from . import masks

_TIER = {"form_style", "carrier_tier", "doc_type"}
_EXTRAS = {
    "font",
    "borders",
    "boxes",
    "columns",
    "controls",
    "entry",
    "freight",
    "independent",
    "independent_types",
    "rotation",
    "tint",
}
_COORDS = dict(zip(masks.SIDES, masks.XY, strict=True))
_TYPES = {"region_kind", "semantic_role"}
_ROLES = {"F": {"cover_bl"}, "R": {"continuation_rider", "hybrid_rider"}, "L": {"legal_terms"}}


def equal(a, b):
    # Dict equality silently accepts 0 for False and 1.0 for 1.
    check(encode(a) == encode(b), "Changed typed record or count")


def _diff(before, after):
    """Retain only observed value changes, after validating both scalar masks."""
    changes = {}

    def compare(section, name, a, b):
        for h, v in a["values"].items():
            w = b["values"][h]
            if v is w or (
                type(v) is type(w)
                and v == w
                and (v != 0 or type(v) is not float or v.hex() == w.hex())
            ):
                continue
            check(
                v is None or (section == "page" and h == "base_font_family" and w is None),
                "Overwrite of supported target",
            )
            changes[section, name, h] = w

    for k in ("conditioning", "page"):
        compare(k, None, before[k], after[k])
    for i, rid in enumerate(before["region_order"]):
        compare("cell", rid, before["regions"][i], after["regions"][i])
    for k in masks.TABLES:
        for i, col in enumerate(before["tables"][k]):
            compare(k, i, col, after["tables"][k][i])
    return changes


def _consume(delta, token, value):
    check(token in delta, "Detached evidence or duplicate assignment")
    observed = delta.pop(token)
    check(
        type(value) is type(observed)
        and observed == value
        and (type(value) is not float or value.hex() == observed.hex()),
        "Mismatched value",
    )


def _base(data, parent, support):
    """Check prior admissions and withdrawals for every control, plus the border proof map."""
    prior = data["conditioning"]["values"]
    actual = parent["targets"]["conditioning"]["values"]
    changed = {k: v for k, v in actual.items() if prior[k] != v}
    for k, item in support["controls"].items():
        check(
            k in _TIER | {"has_freight_table"}
            and item["evidence"]
            and item["reason"]
            and prior[k] is None,
            "Unsupported prior grant",
        )
        equal(changed.pop(k), item["value"])
    veto = support["freight"]
    key = "has_freight_table"
    if veto["mask_presence"]:
        check(prior[key] is True and changed.pop(key) is None, "Invalid withdrawal")
    if not (veto["mask_track"] or veto["mask_presence"]) and support["absence"][key] is not None:
        check(
            support["absence"][key] is False
            and support["absence"]["tables"]["freight"]["start"] == 0
            and changed.pop(key) is False,
            "Invalid negative control",
        )
    check(not changed, "Detached parent conditioning")
    equal(parent["drawn"], {rid: dict.fromkeys(v, True) for rid, v in support["drawn"].items()})


def _master(row, slots, ev):
    """Printed title and signature, plus a separate legal header in a live cell."""
    lines = ev["lines"]
    marks = ev["status_ids"]
    header = ev["other_line"]
    check(
        type(row["attribute_call_id"]) is int
        and ev["attribute_agreement"] is True
        and ev["registry"] == "declared_principal_unctad_2026_ii4"
        and ev["corroboration"] == "declared_principal"
        and len(lines) == 2
        and type(marks) is list
        and len(marks) <= 1,
        "Insufficient paired bill evidence",
    )
    ids = [line["native_idx"] for line in lines]
    all_ids = [*ids, header, *marks]
    cited = ev["original_citations"]
    check(
        all(type(i) is int and i >= 0 for i in [*all_ids, *cited])
        and len(set(all_ids)) == len(all_ids)
        and set(ids) <= set(cited)
        and all(
            type(line["changed_pixels"]) is int
            and type(line["object_indices"]) is list
            and line["object_indices"]
            and all(type(i) is int and i >= 0 for i in line["object_indices"])
            for line in lines
        )
        and not set(lines[0]["object_indices"]).intersection(lines[1]["object_indices"]),
        "Detached bill citations",
    )
    equal(ids, ev["paired_doc_ids"])
    equal([header], ev["paired_tier_ids"])
    for key, role, kind in (
        ("region", "document_title", "brand_header"),
        ("signature", "signature", "execution_box"),
        ("other", "carrier_header_info", "brand_header"),
    ):
        check(
            ev[key] in slots
            and slots[ev[key]]["semantic_role"] == role
            and slots[ev[key]]["region_kind"] == kind
            and slots[ev[key]]["orientation"] == "horizontal",
            "Missing live bill witness",
        )


def _control(row, slots, k, w):
    """Separate affirmative class witnesses from review abstentions."""
    v, source, reason, ev = w["value"], w["source"], w["reason"], w["evidence"]
    paired = source == "reader_corroborated"
    if paired:
        check(type(row["attribute_call_id"]) is int, "Absent attribute read")
    if k == "form_style":
        labels = {
            "majority_two_axis_walls": "full_ruled",
            "opposed_horizontal_dominance": "semi_ruled_horiz",
            "all_quiet_axes_and_open_paper": "borderless_overlay",
            "all_quiet_axes_and_blind_open_reading": "borderless_overlay",
        }
        check(
            labels.get(reason) == v
            and (paired or source == "measured_geometry")
            and ev["region_count"] == len(slots)
            and (not paired or ev["direct_cells"])
            and set(ev["direct_cells"]) <= set(ev["eligible"]) <= slots.keys(),
            "Detached style control",
        )
        return
    equal(ev["attribute_call_id"], row["attribute_call_id"])
    carrier = k == "carrier_tier"
    check(carrier or k == "doc_type", "Unexpected control")
    if paired:
        labels = {
            "principal_unctad_2026_ii4": "large_carrier",
            "explicit_forwarder_stationery": "nvocc_forwarder",
            "bill_and_ocean_issuer": "MBL",
            "master_title": "MBL",
            "house_title": "HBL",
            "multimodal_title": "MTD",
            "waybill_title": "SWB",
        }
        check(
            reason == ev["basis"] and labels.get(reason) == v and ev["line_ids"],
            "Detached reader label",
        )
    else:
        check(
            source == "visible_declaration"
            and ev["lines"]
            and ev["original_citations"]
            and (
                ev["attribute_agreement"] is None
                or (ev["attribute_agreement"] is True and row["attribute_call_id"] is not None)
            )
            and all(line["changed_pixels"] > 0 for line in ev["lines"]),
            "Missing visible declaration",
        )
        if carrier:
            check(
                v == "large_carrier"
                and reason == "signed_principal"
                and slots[ev["signature"]]["semantic_role"] == "signature"
                and slots[ev["other"]]["semantic_role"] in {"brand_logo", "carrier_header_info"},
                "Unsupported principal",
            )
            return
        if v == "MBL":
            check(reason == "visible_bill_and_ocean_issuer", "Unsupported master declaration")
            _master(row, slots, ev)
            return
        check(v in {"SWB", "MTD"} and reason == "visible_transport_title", "Missing visible title")
    roles = {"signature", "carrier_header_info"} if carrier else {"document_title"}
    check(slots[ev["region"]]["semantic_role"] in roles, "Control from unrelated field")


def _globals(row, slots, e, diag, prior, delta, count):
    font = e["font"]
    if font is not None:
        ev = font["evidence"]
        check(
            ev["lines"]
            and ev["visible_chars"] > 0
            and (2 * ev["visible_chars"] > ev["denominator"]) == (font["value"] is not None),
            "Detached font majority",
        )
        before = prior["page"]["values"]["base_font_family"]
        source = "pdf_glyph_ink" if before is None else "pdf_raster_ink"
        check(
            font["source"] == source and font["evidence"]["original_value"] == before,
            "Invalid font change",
        )
        _consume(delta, ("page", None, "base_font_family"), font["value"])
        count["font/" + source] += 1
    for k, w in e["controls"].items():
        _control(row, slots, k, w)
        _consume(delta, ("conditioning", None, k), w["value"])
        count["control/" + k + "/" + w["source"] + "/" + w["value"]] += 1
    freight = diag["freight"]
    check(
        type(e["freight"]) is bool
        and freight["accepted"]
        is e["freight"]
        is (freight["reason"] == "paired_no_charge_schedule"),
        "Invalid freight control",
    )
    count["freight/" + freight["reason"]] += 1
    count["freight_negative"] = int(e["freight"])
    if e["freight"]:
        _consume(delta, ("conditioning", None, "has_freight_table"), False)
        _close("freight", 0, delta)


def _close(name, start, delta):
    for i in range(start, masks.TRACK_COUNT):
        _consume(delta, (name, i, "used"), False)
        for k in masks.DIVIDERS:
            _consume(delta, (name, i, k), "[UNUSED]")


def _isolated(row, proof, heading, prior, delta, count):
    """Match the prior erasure and both table citations on the sealed local trace."""
    check(
        proof
        and row["role"] == "F"
        and row["route"] == "review"
        and row["annotation_lane"] in {"development", "known_form"},
        "Unsupported heading scope",
    )
    tables = proof["tables"]
    track = tables["tracks"]["cargo"]
    head, body = heading["header_id"], heading["body_id"]
    groups = heading["groups"]
    spans = heading["spans_px"]
    width = heading["width_px"]
    cells = proof["cells"]
    issues = set(cells.get("page_objections", ()))
    required = {
        "compound_table_anchor",
        "unlocalized_or_core_compound",
        "unresolved_core/cargo_canvas",
    }
    check(
        not proof.keys() & {"maritime", "function"}
        and proof["masked_role"]
        and set(proof["erased_tracks"]) == set(masks.TABLES)
        and required <= issues <= required | {"multiple_compounds"}
        and head != body
        and {head, body} <= set(proof["erased"])
        and cells["reasons"][head] == ["dependent_role"]
        and cells["reasons"][body] == ["compound", "dependent_role"]
        and "cargo" in tables["blocked_tracks"]
        and track["blocked"]
        and track["attribute_conflicts"] == ["defective_anchor"]
        and track["observation_status"] == "supported_groups"
        and track["body_ids"] == [body]
        and track["measurement_sha256"] == heading["source_sha256"]
        and tables["attribute_sha256"] == heading["attribute_sha256"]
        and heading["unit"] == "table_bands_v1"
        and row["attribute_call_id"] > row["review_call_id"]
        and 1 < len(groups) == len(spans) < masks.TRACK_COUNT
        and type(width) is int
        and width > 0
        and all(not any(col["mask"].values()) for t in prior["tables"].values() for col in t),
        "Detached local heading",
    )
    equal(track["attribute"], dict(groups=groups, region_id=head, present=True))
    equal(track["header_candidates"], [dict(groups=groups, region_id=head, resolved=True)])
    count["isolated_heading_pages"] = 1
    count["isolated_heading_slots"] = len(groups)
    count["new_cargo_starts"] = 1
    for i in range(len(groups)):
        _consume(delta, ("cargo", i, "used"), True)
    _consume(delta, ("cargo", 0, "x_start"), spans[0][0] / width)
    _consume(delta, ("cargo", 0, "hdr_left_divider"), "none")
    binary = set()
    for s in heading["strokes"]:
        k = s["k"]
        lo, hi = s["band_px"]
        x = s["measured_px"]
        check(
            type(k) is int
            and 0 < k < len(groups)
            and spans[k - 1][2] < lo <= x <= hi < spans[k][0]
            and lo < hi,
            "Unlocated heading divider",
        )
        _consume(delta, ("cargo", k, "x_start"), x / width)
        count["new_cargo_starts"] += 1
        if s["source"] == "pdf_and_raster":
            check(s["weight"] in masks.WEIGHTS - {"none"}, "Unsupported stroke")
            _consume(delta, ("cargo", k, "hdr_left_divider"), s["weight"])
            count["isolated_heading_weights"] += 1
        else:
            check(s["source"] == "paired_raster" and s["weight"] is None, "Unproven raster weight")
            binary.add((k, "hdr_left_divider"))
            count["drawn_cargo/hdr_left_divider/isolated_raster"] += 1
    return binary


def _columns(e, prior, delta, count):
    columns = e["columns"]
    check(columns.keys() == {"drawn", "starts", "suffix"}, "Malformed column proof")
    track = prior["tables"]["cargo"]
    suffix = columns["suffix"]
    count["banner_closures"] = int(suffix is not None)
    if suffix is not None:
        pos = suffix["start"]
        check(
            type(pos) is int
            and 0 < pos < len(track)
            and suffix["source"] == "separated_banner"
            and len(suffix["evidence"]["groups"]) == pos
            and all(t["values"]["used"] is True for t in track[:pos]),
            "Unproven cargo suffix",
        )
        _close("cargo", pos, delta)
    starts = {}
    for s in columns["starts"]:
        i = s["k"]
        check(
            s["source"] == "pdf_header_tick"
            and s["evidence"]["object_ids"]
            and type(i) is int
            and 0 < i < len(track)
            and track[i]["values"]["used"] is True
            and type(s["x_start"]) is float,
            "Unproven cargo start",
        )
        starts[i] = s["x_start"]
        _consume(delta, ("cargo", i, "x_start"), starts[i])
    count["new_cargo_starts"] = len(starts)
    witnesses = set()
    for d in columns["drawn"]:
        i, k, source = d["k"], d["field"], d["source"]
        check(
            type(i) is int
            and 0 < i < len(track)
            and k in masks.DIVIDERS
            and (i, k) not in witnesses,
            "Duplicate or invalid divider",
        )
        v = track[i]["values"]
        if source == "pdf_header_tick":
            check(k == "hdr_left_divider" and i in starts, "Unpaired header tick")
            x = starts.pop(i)
        else:
            check(source == "paired_raster" and d["evidence"]["band_px"], "Unpaired divider")
            x = v["x_start"]
        check(
            x is not None and v["used"] is True and v[k] is None, "Unlocated supplemental divider"
        )
        equal(x, d["evidence"]["x_start"])
        witnesses.add((i, k))
        count["drawn_cargo/" + k + "/" + source] += 1
    check(not starts, "Unsupported cargo start")
    return witnesses


def _distinct(row, proof, e, diag, rid, event):
    """A complete, isolated primary/distinct group gets four coordinates per cell."""
    ev = event["evidence"]
    cells = proof["cells"]
    primary, members = ev["primary"], ev["members"]
    check(
        row["role"] == "F"
        and row["review_call_id"] == ev["review_call_id"]
        and type(ev["review_call_id"]) is int
        and not {"function", "maritime"}.intersection(proof)
        and proof["masked_role"] is True
        and not cells["blockers"]
        and cells["page_objections"]
        and not {"later_components", "localized_objections"}.intersection(cells)
        and set(proof["erased_tracks"]) == set(masks.TABLES)
        and type(members) is list
        and len(members) > 1
        and members == sorted(set(members))
        and primary in members
        and rid in members
        and event["reason"] == "independent_distinct_assignment"
        and rid not in e["independent_types"]
        and diag["type_veto"].get(rid) == ["linked_distinct_group"]
        and rid in proof["erased"]
        and rid not in cells["unknown_slots"]
        and rid not in cells["disputed_roles"]
        and rid not in cells["disputed_kinds"]
        and (rid in cells["independent_primaries"]) == (rid == primary)
        and (rid in cells["blocked_regions"]) == (rid != primary)
        and cells["reasons"].get(rid, []) == ([] if rid == primary else ["not_confirmed_primary"])
        and proof["physical"]
        and all(s["reasons"][rid] == [{"reason": "requested"}] for s in proof["physical"])
        and rid not in proof["tables"]["blocked_regions"]
        and all(rid not in t["region_ids"] for t in proof["tables"]["tracks"].values()),
        "Invalid distinct assignment scope",
    )
    native, cited = ev["native_ids"], ev["attribute_line_ids"]
    check(
        type(ev["region_index"]) is int
        and ev["region_index"] + 1 == int(rid[1:])
        and type(native) is list
        and native
        and native == sorted(set(native))
        and all(type(i) is int and i >= 0 for i in native)
        and (cited is None) == (row["attribute_call_id"] is None)
        and (
            cited is None
            or (
                type(cited) is list
                and cited
                and all(type(i) is int for i in cited)
                and len(set(cited)) == len(cited)
                and set(cited) <= set(native)
            )
        ),
        "Invalid distinct assignment references",
    )
    others = set(native)
    for k in members:
        if k == rid:
            continue
        peer = e["independent"].get(k, {}).get("evidence", {})
        check(
            peer.get("prior_veto") == "linked_distinct_group"
            and peer.get("primary") == primary
            and peer.get("members") == members
            and others.isdisjoint(peer["native_ids"]),
            "Partial or conflicting distinct assignment",
        )
        others.update(peer["native_ids"])


def _freight_rectangle(row, proof, e, diag, rid, event):
    """The one-region positive track remains masked along with every control."""
    ev, cells, tables = event["evidence"], proof["cells"], proof["tables"]
    track = tables["tracks"]["freight"]
    check(
        row["role"] == "F"
        and event["reason"] == "independent_freight_assignment"
        and ev["review_call_id"] == row["review_call_id"]
        and type(ev["review_call_id"]) is int
        and type(ev["region_index"]) is int
        and ev["region_index"] + 1 == int(rid[1:])
        and rid not in e["independent_types"]
        and not e["freight"]
        and not e["controls"]
        and diag["type_veto"].get(rid) == ["dependent_freight"]
        and not {"function", "maritime"}.intersection(proof)
        and proof["masked_role"] is True
        and not cells["blockers"]
        and cells["page_objections"]
        and not {"later_components", "localized_objections"}.intersection(cells)
        and set(proof["erased_tracks"]) == set(masks.TABLES)
        and rid in proof["erased"]
        and rid in cells["blocked_regions"]
        and cells["reasons"][rid] == ["dependent_role"]
        and all(
            rid not in cells[k]
            for k in ("unknown_slots", "disputed_roles", "disputed_kinds", "independent_primaries")
        )
        and proof["physical"]
        and all(s["reasons"][rid] == [{"reason": "requested"}] for s in proof["physical"])
        and rid not in tables["blocked_regions"]
        and "freight" not in tables["blocked_tracks"]
        and track["blocked"] is False
        and track["region_ids"] == [rid]
        and track["body_ids"] == []
        and track["measurement_sha256"] == ev["measurement_sha256"]
        and track["observation_status"] == "supported_groups"
        and track["header_geometry"] == "single_header"
        and not any(
            track[f]
            for f in (
                "source_warnings",
                "source_reasons",
                "diagnostics",
                "attribute_conflicts",
                "observation_reasons",
                "repetitions",
            )
        )
        and len(track["header_candidates"]) == 1
        and all(rid not in tables["tracks"][k]["region_ids"] for k in ("cargo", "container")),
        "Invalid freight rectangle scope",
    )
    header = track["header_candidates"][0]
    groups = header["groups"]
    native, cited, headings = ev["native_ids"], ev["attribute_line_ids"], ev["heading_ids"]
    check(
        header["region_id"] == rid
        and header["resolved"] is True
        and 2 <= len(groups) <= masks.TRACK_COUNT
        and all(groups)
        and sorted(n for g in groups for n in g) == headings == sorted(set(headings))
        and set(headings) <= set(native)
        and type(native) is list
        and native == sorted(set(native))
        and all(type(n) is int and n >= 0 for n in native)
        and (cited is None) == (row["attribute_call_id"] is None) == (track["attribute"] is None)
        and (
            cited is None
            or (
                type(cited) is list
                and all(type(n) is int for n in cited)
                and len(set(cited)) == len(cited)
                and set(headings) <= set(cited) <= set(native)
                and track["attribute"] == dict(region_id=rid, present=True, groups=groups)
            )
        ),
        "Invalid freight rectangle witnesses",
    )


def _compartments(row, proof, e, diag):
    """Distinguish a geometry-only erasure from a newly allowed type."""
    cells = proof["cells"]
    for rid, event in e["independent"].items():
        ev = event["evidence"]
        if ev["prior_veto"] == "dependent_freight":
            _freight_rectangle(row, proof, e, diag, rid, event)
            continue
        check(
            event.get("reason") != "independent_freight_assignment" and "heading_ids" not in ev,
            "Unbound freight rectangle",
        )
        if ev["prior_veto"] == "linked_distinct_group":
            _distinct(row, proof, e, diag, rid, event)
            continue
        check(
            event.get("reason") != "independent_distinct_assignment" and "members" not in ev,
            "Unbound distinct assignment",
        )
        category = ev["prior_veto"] == "category_dispute"
        if not category:
            check(
                event.get("reason") != "independently_measured_compartment"
                and rid not in cells.get("blocked_regions", ()),
                "Non-physical erasure",
            )
            continue
        bad = ev["disputed_field"]
        votes = {"region_kind": "disputed_kinds", "semantic_role": "disputed_roles"}
        check(
            row["role"] == "F"
            and event["reason"] == "independently_measured_compartment"
            and rid not in e["independent_types"]
            and diag["type_veto"].get(rid) == ["category_dispute"]
            and not {"function", "maritime"}.intersection(proof)
            and proof["masked_role"] is True
            and not cells["blockers"]
            and cells["page_objections"]
            and rid in cells["unknown_slots"]
            and rid in cells["blocked_regions"]
            and rid not in cells["independent_primaries"]
            and cells["reasons"][rid] == ["not_confirmed_primary", "unconfirmed_type"]
            and bad in votes
            and all((rid in cells[name]) == (bad == field) for field, name in votes.items())
            and proof["physical"]
            and all(s["reasons"][rid] == [{"reason": "requested"}] for s in proof["physical"])
            and rid not in proof["tables"]["blocked_regions"]
            and all(rid not in t["region_ids"] for t in proof["tables"]["tracks"].values()),
            "Invalid disputed compartment scope",
        )
        ids, walls, snaps, cited = (
            ev["native_ids"],
            ev["walls"],
            ev["snapped_sides"],
            ev["attribute_line_ids"],
        )
        check(
            type(ev["region_index"]) is int
            and ev["region_index"] == int(rid[1:]) - 1
            and type(ids) is list
            and ids
            and all(type(v) is int and v >= 0 for v in ids)
            and ids == sorted(set(ids))
            and type(walls) is list
            and len(walls) == len(masks.SIDES)
            and set(walls) <= {"paired_raster", "pdf_and_raster"}
            and type(snaps) is list
            and snaps == [s for s in masks.SIDES if s in snaps]
            and (cited is None) == (row["attribute_call_id"] is None)
            and (
                cited is None
                or (
                    type(cited) is list
                    and cited
                    and all(type(i) is int for i in cited)
                    and len(set(cited)) == len(cited)
                    and set(cited) <= set(ids)
                )
            ),
            "Malformed independent compartment",
        )


def _geometry(row, e, diag, slots, delta, count):
    boxes, free, typed = e["boxes"], e["independent"], e["independent_types"]
    entry, rotation = e["entry"], e["rotation"]
    check(
        boxes.keys().isdisjoint(diag["box_veto"])
        and free.keys() == typed.keys() | diag["type_veto"].keys()
        and typed.keys().isdisjoint(diag["type_veto"])
        and entry.keys().isdisjoint(rotation)
        and e["tint"].keys().isdisjoint(entry)
        and all(
            free.keys().isdisjoint(group)
            for group in (
                boxes,
                entry,
                rotation,
                e["tint"],
                e["borders"]["drawn"],
                e["borders"]["absent"],
            )
        ),
        "Conflicting cell testimony",
    )
    count.update(
        new_boxes=len(boxes),
        independent_boxes=len(free),
        independent_types=len(typed),
        entry_only=len(entry),
        ccw_sidebar=len(rotation),
        ccw_height=sum(r["caption_h_norm"] is not None for r in rotation.values()),
        narrow_overlap=len(diag["narrow_overlap"]),
    )
    count.update("veto/" + v for v in diag["box_veto"].values())
    for name, group in (("allocated_region", boxes), ("independent_geometry", free)):
        for rid, event in group.items():
            prior = slots[rid]
            check(
                event["source"] == name
                and event["evidence"]["native_ids"]
                and (rid in free) == all(v is None for v in prior.values())
                and event["coordinates"]
                and event["coordinates"].keys() == {k for k in masks.XY if prior[k] is None},
                "Detached cell coordinates",
            )
            if rid in free:
                check(
                    event["evidence"]["prior_veto"]
                    in {
                        "alignment_changed",
                        "interacting_geometry",
                        "category_dispute",
                        "linked_distinct_group",
                        "dependent_freight",
                    },
                    "Non-physical erasure",
                )
            if rid in boxes:
                paired = event["evidence"]["placement_paired"]
                check(type(paired) is bool, "Invalid pairing")
                count["paired_boxes"] += int(paired)
                count["new_coordinates"] += len(event["coordinates"])
            for h, v in event["coordinates"].items():
                check(type(v) is float, "Unmeasured cell coordinate")
                _consume(delta, ("cell", rid, h), v)
    for rid, w in typed.items():
        ev = w["evidence"]
        check(
            w["source"] == "paired_role_kind"
            and ev["native_ids"] == free[rid]["evidence"]["native_ids"]
            and type(ev["title_native_id"]) is type(ev["region_index"]) is int
            and ev["title_native_id"] in ev["native_ids"]
            and ev["region_index"] == int(rid[1:]) - 1,
            "Detached type witness",
        )
        for h in _TYPES:
            _consume(delta, ("cell", rid, h), w[h])
    for rid, w in e["tint"].items():
        ev = w["evidence"]
        check(
            slots[rid]["fill_style"] is None
            and all(slots[rid][k] for k in _TYPES)
            and ev["region_index"] == int(rid[1:]) - 1
            and ev["native_ids"]
            and w["fill_style"] in {"light_tint", "shaded_header"}
            and (
                (
                    w["source"] == "reverse_header"
                    and w["fill_style"] == "shaded_header"
                    and type(row["attribute_call_id"]) is int
                    and ev["attribute_call_id"] == row["attribute_call_id"]
                )
                or (
                    w["source"] == "underprint"
                    and ev["changed_pixels"] > 0
                    and ev["panel"]["pdf_objects"]
                    and ev["object_indices"]
                )
            ),
            "Detached positive tint",
        )
        _consume(delta, ("cell", rid, "fill_style"), w["fill_style"])
        count["tint/" + w["source"] + "/" + w["fill_style"]] += 1
    for rid, w in entry.items():
        check(
            any(v is not None for v in slots[rid].values())
            and slots[rid]["n_static_lines_bucket"] is slots[rid]["caption_h_norm"] is None
            and slots[rid]["fill_style"] in (None, "none")
            and w["evidence"]["native_indices"]
            and w["evidence"]["attribute_call_id"] == row["attribute_call_id"]
            and type(row["attribute_call_id"]) is int
            and w["static_chrome_kind"] == w["caption_placement"] == "none",
            "Bad entry claim",
        )
        if w["reason"] == "direct_entry_only_with_reversible_pdf_ink":
            ev = w["evidence"]
            check(
                ev["region_index"] == int(rid[1:]) - 1
                and ev["owner_indices"]
                and len(ev["object_indices"]) == len(ev["native_indices"])
                and all(ev["object_indices"])
                and ev["changed_pixels"] > 0
                and ev["unexplained_ink_pixels"] == 0
                and slots[rid]["orientation"] == "horizontal",
                "Detached PDF entry witness",
            )
            count["entry_pdf"] += 1
        for h in ("static_chrome_kind", "caption_placement"):
            _consume(delta, ("cell", rid, h), "none")
    for rid, w in rotation.items():
        check(
            slots[rid]["region_kind"] == slots[rid]["semantic_role"] == "margin_sidebar"
            and w["evidence"]["source"] == "pdf_advance_visible_ink"
            and w["evidence"]["lines"]
            and slots[rid]["caption_placement"] in (None, "rotated_sidebar")
            and (w["caption_h_norm"] is not None) == bool(w["evidence"]["height_line_ids"])
            and w["orientation"] == "rotated_ccw_90",
            "Bad rotation claim",
        )
        if "placement" in w["evidence"]:
            q = w["evidence"]["placement"]
            check(
                slots[rid]["caption_placement"] is None
                and slots[rid]["static_chrome_kind"] != "none"
                and slots[rid]["n_static_lines_bucket"] in (None, "1")
                and q["value"] == "rotated_sidebar"
                and q["source"] == "paired_stationery_and_pdf_ink"
                and type(row["attribute_call_id"]) is int
                and q["attribute_call_id"] == row["attribute_call_id"]
                and q["owner_indices"]
                and len(w["evidence"]["lines"]) == 1
                and q["native_idx"] == w["evidence"]["lines"][0]["native_idx"]
                and (not q["transcription_disputed"] or w["caption_h_norm"] is None),
                "Detached placement support",
            )
            _consume(delta, ("cell", rid, "caption_placement"), q["value"])
            count["ccw_placement"] += 1
        _consume(delta, ("cell", rid, "orientation"), w["orientation"])
        if w["caption_h_norm"] is not None:
            _consume(delta, ("cell", rid, "caption_h_norm"), w["caption_h_norm"])


def _sparse(payload, prior, new):
    """Inequalities from the parent survive unless a compatible point is now live."""
    expected = {}
    for rid, limits in payload["bounds"].items():
        check(limits and limits.keys() <= set(masks.XY), "Unknown coordinate bound")
        for h, x in limits.items():
            check(
                type(x) in (float, int) and 0 <= x <= 1 and prior[rid][h] is None, "Invalid bound"
            )
            y = new[rid][h]
            if y is None:
                expected.setdefault(rid, {})[h] = x
            else:
                check(
                    y <= x if h in {"x1", "y1"} else y >= x,
                    "Retired bound contradicted by position",
                )
    return expected


def _flat(group, slots):
    check(
        type(group) is dict
        and group.keys() <= slots.keys()
        and all(type(t) is dict and t and t.keys() <= _COORDS.keys() for t in group.values()),
        "Detached side observations",
    )
    return {(rid, s): v for rid, sides in group.items() for s, v in sides.items()}


def _sides(parent, payload, slots, obs, delta, count):
    check(
        obs.keys() == {"drawn", "absent", "diagnostics"} and type(obs["diagnostics"]) is dict,
        "Malformed side proof",
    )
    prior = _flat(parent["drawn"], slots)
    after = _flat(payload["drawn"], slots)
    plus, minus = (_flat(obs[k], slots) for k in ("drawn", "absent"))
    check(
        prior.keys().isdisjoint(plus)
        and after.keys() == prior.keys() | plus.keys()
        and after.keys().isdisjoint(minus)
        and all(v is True for v in (*after.values(), *prior.values()))
        and all(v == "cross_section" for v in plus.values()),
        "Unsupported sparse border",
    )
    for rid, s in after.keys() | minus.keys():
        check(
            slots[rid][_COORDS[s]] is not None and slots[rid]["border_" + s] is None,
            "Cannot infer border from a new coordinate",
        )
    for (rid, s), proof in minus.items():
        check(
            proof["reason"] == "no_material_rule"
            and proof["source"] in ("bounded_whitespace", "clear_cut"),
            "Invalid absence proof",
        )
        _consume(delta, ("cell", rid, "border_" + s), "none")
    count.update(binary_drawn=len(plus), binary_absent=len(minus))


def _binary(payload, witnesses):
    """True, False and withheld are distinct. [UNUSED] is not border absence."""
    data = payload["targets"]
    present = payload["border_present"]
    flags = payload["divider_present"]
    check(
        present.keys() == set(data["region_order"]) and flags.keys() == set(masks.TABLES),
        "Missing binary maps",
    )
    hist = Counter()
    for i, rid in enumerate(data["region_order"]):
        v = data["regions"][i]["values"]
        side = present[rid]
        check(side.keys() == _COORDS.keys(), "Missing side")
        for s, h in _COORDS.items():
            w = v["border_" + s]
            sparse = s in payload["drawn"].get(rid, {})
            expected = True if sparse else None if w is None else w != "none"
            check(
                side[s] is expected
                and (not sparse or w is None)
                and (expected is None or v[h] is not None),
                "Detached side mask",
            )
            hist["border/" + s + "/" + str(expected)] += 1
    for name, track in data["tables"].items():
        check(type(flags[name]) is list and len(flags[name]) == len(track), "Missing divider slot")
        for i, col in enumerate(track):
            v = col["values"]
            bits = flags[name][i]
            check(bits.keys() == set(masks.DIVIDERS), "Missing divider head")
            for h, w in bits.items():
                fine = v[h]
                extra = name == "cargo" and (i, h) in witnesses
                if extra:
                    check(
                        fine is None and v["x_start"] is not None and i > 0,
                        "Unbound binary divider",
                    )
                expected = True if extra else None if fine in (None, "[UNUSED]") else fine != "none"
                check(w is expected and (w is None or v["used"] is True), "Wrong divider state")
                prefix = name + "/" + h + "/"
                hist[prefix + str(w)] += 1
                if w is not None and v["x_start"] is None:
                    hist[prefix + "unlocated/" + str(w)] += 1
                if i and v["used"] is True:
                    hist[prefix + "internal/" + str(w)] += 1
    return hist


def _slots(data):
    return {rid: data["regions"][i]["values"] for i, rid in enumerate(data["region_order"])}


def validate(row, data, proof, parent, support, payload, trace):
    prior, new = parent["targets"], payload["targets"]
    delta = _diff(prior, new)
    e, diag = trace["observations"], trace["diagnostics"]
    slots, after = _slots(prior), _slots(new)
    count = Counter(pages=1)
    ctrl = new["conditioning"]["values"]
    check(
        ctrl["page_role"] is None or ctrl["page_role"] in _ROLES[row["role"]], "Detached page role"
    )
    cover = ctrl["page_role"] == "cover_bl"
    used = new["tables"]["freight"][0]["values"]["used"]
    check(
        (not (ctrl["doc_type"] or ctrl["carrier_tier"]) or (cover and row["role"] == "F"))
        and (ctrl["doc_type"], ctrl["carrier_tier"])
        not in {("HBL", "large_carrier"), ("MBL", "nvocc_forwarder")}
        and (
            ctrl["has_freight_table"] is None or used is None or ctrl["has_freight_table"] is used
        ),
        "Conflicting control",
    )
    limited = proof and "localized_objections" in proof["cells"]
    if limited:
        equal(
            support,
            dict(
                sha256=row["sha256"],
                page_index=row["page_index"],
                parent_target_sha256=sha(encode(data)),
                restricted="localized_objections",
            ),
        )
        check(
            e == {}
            and diag == {"restricted": "localized_objections"}
            and not delta
            and parent["bounds"] == {}
            and parent["drawn"] == {}
            and payload["drawn"] == {}
            and payload["bounds"] == {}
            and not any((*new["conditioning"]["mask"].values(), *new["page"]["mask"].values()))
            and not any(any(t["mask"].values()) for g in new["tables"].values() for t in g),
            "Restricted overlay",
        )
        equal(data, new)
        lost = set(proof["erased"])
        for rid, v in after.items():
            heads = {h for h, value in v.items() if value is not None}
            check(
                heads == (set() if rid in lost else _TYPES | set(masks.XY)),
                "Contaminated restricted cell",
            )
        count["restricted"] = 1
        return count, _binary(payload, set())
    check(
        "restricted" not in support
        and e.keys() == _EXTRAS
        and diag.keys() == {"box_veto", "type_veto", "narrow_overlap", "freight"},
        "Missing or foreign ML evidence",
    )
    cargo = proof["cells"].get("cargo_types", {}) if proof else {}
    check(
        {rid for rid, w in e["boxes"].items() if "cargo_component" in w["evidence"]}
        == cargo.keys() & e["boxes"].keys(),
        "Detached cargo geometry receipt",
    )
    if proof:
        erased = set(proof["erased"])
        check(
            e["independent"].keys() <= erased
            and all(all(v is None for v in slots[rid].values()) for rid in erased)
            and (not proof["masked_role"] or ctrl["page_role"] is None),
            "Changed erasure authority",
        )
        _compartments(row, proof, e, diag)
        if proof.get("function"):
            check(not e["controls"] and not e["freight"], "Function-only permissions changed")
        if "page_objections" in proof["cells"] or "maritime" in proof:
            check(not any(new["conditioning"]["mask"].values()), "Lost page veto")
        for rid, role in cargo.items():
            fields = dict(semantic_role=role, region_kind=role)
            check(
                {k: v for k, v in slots[rid].items() if v is not None} == fields,
                "Unexpected parent cargo fields",
            )
            if rid in e["boxes"]:
                box = e["boxes"][rid]
                ev = box["evidence"]
                src = proof["cargo_components"]
                check(
                    ev["cargo_component"]
                    == dict(
                        role=role,
                        cell_review_sha256=src["cell_review_sha256"],
                        attribute_review_sha256=src["attribute_review_sha256"],
                    )
                    and ev["native_ids"] == src["native_ids"][rid]
                    and ev["placement_paired"] is True
                    and ev["peer_count"] == len(slots) - 1
                    and box["coordinates"].keys() == set(masks.XY)
                    and box["reason"] == "isolated_exact_native_membership",
                    "Changed cargo allocation evidence",
                )
                fields.update(box["coordinates"])
            check(
                not any(any(t["mask"].values()) for g in new["tables"].values() for t in g)
                and {k: v for k, v in after[rid].items() if v is not None} == fields
                and rid not in payload["drawn"]
                and rid not in payload["bounds"]
                and all(v is None for v in payload["border_present"][rid].values()),
                "Unwitnessed field on isolated cargo pair",
            )
        if proof["erased_tracks"] or erased:
            check(e["freight"] is False, "Freight on partial scope")
    else:
        check(not e["independent"], "Unsupported restored cell")
    _base(data, parent, support)
    _globals(row, slots, e, diag, prior, delta, count)
    if (
        (w := e["controls"].get("doc_type"))
        and w["source"] == "visible_declaration"
        and w["value"] == "MBL"
    ):
        check(ctrl["carrier_tier"] == "large_carrier", "Detached bill principal")
    if "heading" in e["columns"]:
        check(
            e["columns"].keys() == {"heading"} and not e["controls"] and not e["freight"],
            "Incompatible heading trace",
        )
        heading = e["columns"]["heading"]
        check(
            all(
                all(v is None for v in after[heading[k]].values()) for k in ("header_id", "body_id")
            ),
            "Revived heading actor",
        )
        witnesses = _isolated(row, proof, heading, prior, delta, count)
    else:
        witnesses = _columns(e, prior, delta, count)
    _geometry(row, e, diag, slots, delta, count)
    _sides(parent, payload, slots, e["borders"], delta, count)
    check(not delta, "Unexpected target revision")
    equal(payload["bounds"], _sparse(parent, slots, after))
    return count, _binary(payload, witnesses)
