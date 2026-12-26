"""Form the V7 scalar targets on a verified page.

The structural screen and packet restrictions concern the whole observation.
A side, orientation or caption may still lack its own evidence on an otherwise
valid page. Never use an agreement score to weight an unverified value.
"""

from __future__ import annotations

import math
from collections import Counter

from scripts.r38_supervision.store import address, check

from . import cardinality, cell_objections, masks, page_controls, rejected_attributes, screen


def eligibility(p, m, row):
    initial = row["screen"]
    packet = row["scope"]
    issues = set(initial["blocks"])
    warnings = set(initial["warnings"]) | set(packet["warnings"])
    if row["annotation_lane"] == "sparse_review":
        issues.add("sparse_review_only")
    if p["reader_errors"]:
        check(row["local"] is None and "reader_errors" in issues, "Lost reader rejection")
        return issues, warnings
    sem = m["semantic"]
    if any(rejected_attributes.conflicts(row)):
        issues.add(rejected_attributes.BLOCK)
    if history := cell_objections.conflicts(row):
        issues.add(
            cell_objections.SCOPE if history["page_role_conflict"] else cell_objections.BLOCK
        )
    if "conflicting_membership" in issues:
        # Page-local supervision never asserts who owns the packet. Explicit
        # 'different shipment' and duplicate evidence below still veto a page.
        check("conflicting_membership" in packet["warnings"], "Unexplained identity issue")
        issues.remove("conflicting_membership")
    if (
        "page_role_evidence" in issues
        and packet["page_role"] == p["page_role"]
        and "page_local_role_only" in packet["warnings"]
        and sem["page_role"]["status"] in ("candidate", "matched_proposal")
    ):
        issues.remove("page_role_evidence")
    issues.update(packet["blocks"])
    local = row["local"]
    issues.update(local["controls"]["blocks"])
    replay = row["physical_replay"]
    if replay and replay["target_conflict"] and replay["proposal_sha256"] == p["proposal_sha256"]:
        issues.add("archived_physical_conflict")
    if row["recovery"] and row["recovery"]["focus"] and row["recovery"]["focus"]["failed"]:
        issues.add("failed_focused_review")
    for key in ("rules", "more"):
        warnings.update(local[key]["review_reasons"])
    if p["form_style"] == "borderless_overlay" and (
        any(e["coordinate_mask"] for r in local["more"]["regions"] for e in r["edges"].values())
        or (row["alternate"] and row["alternate"]["changes"])
    ):
        issues.add("borderless_conflict")
    if not packet["page_role"]:
        issues.add("page_scope_unresolved")
    return issues, warnings


def side(sources, coordinate):
    """Combine rule and opening checks in the original frame."""
    weights = set()
    observed = []
    for e in sources:
        x = e["coordinate_norm"]
        weight = e["weight"]
        check(
            e["coordinate_mask"] is (x is not None)
            and e["weight_mask"] is (weight is not None)
            and (weight is None or x is not None),
            "Detached physical mask",
        )
        if x is not None:
            # One conversion through the pixel frame can change the last bit.
            check(math.isclose(x, coordinate, abs_tol=1e-12, rel_tol=0), "Misplaced physical edge")
            observed.append(e["status"])
        if weight is not None:
            weights.add(weight)
    check(len(weights) <= 1, "Conflicting supported side classes")
    return (coordinate if observed else None, next(iter(weights)) if weights else None)


def cell(i, region, box, comparison, local, card, anchor):
    rid = region["id"]
    proofs = [local[k]["regions"][i] for k in ("rules", "opens", "more", "ends", "paths")]
    fill = local["fill"]["regions"][i]
    chrome = local["chrome"]["regions"][i]
    zero = local["zeros"]["regions"][i]
    caption = local["owners"]["captions"][i]
    check(
        all(o["id"] == rid for o in (*proofs, fill, chrome, anchor))
        and comparison["region_id"] == rid == caption["region_id"] == zero["region_id"]
        and all(region[name] == v for name, v in comparison["first"].items())
        and anchor["supported_role"] in (None, region["semantic_role"]),
        "Wrong region witness",
    )
    values = {}
    for j, (coord, s) in enumerate(zip(masks.XY, masks.SIDES, strict=True)):
        values[coord], values["border_" + s] = side([w["edges"][s] for w in proofs], box[j])
    fields = comparison["fields"]
    role_ok = rid not in card["disputed_roles"] and rid not in card["unresolved_instances"]
    role = (
        region["semantic_role"]
        if role_ok
        and (fields["semantic_role"] == "matched_proposal" or anchor["supported_role"] is not None)
        else None
    )
    kind = (
        region["region_kind"]
        if rid not in card["unknown_kinds"] and fields["region_kind"] == "matched_proposal"
        else None
    )
    check(
        fill["mask"] is (fill["fill_style"] is not None)
        and all(
            v is (row[k] is not None)
            for row in (caption, zero, chrome)
            for k, v in row["masks"].items()
        ),
        "Detached style mask",
    )
    direction = caption["orientation"]
    if fields["orientation"] == "disputed":
        direction = None
    check(
        not zero["source"] or (not caption["source"] and caption["n_static_lines_bucket"] is None),
        "Contradictory zero caption proof",
    )
    measure = zero if zero["source"] else caption
    height = measure["caption_h_norm"]
    if direction is None and height != 0:
        height = None
    values.update(
        semantic_role=role,
        region_kind=kind,
        orientation=direction,
        fill_style=fill["fill_style"],
        caption_h_norm=height,
        n_static_lines_bucket=measure["n_static_lines_bucket"],
        static_chrome_kind=chrome["static_chrome_kind"],
        caption_placement=chrome["caption_placement"],
    )
    return masks.token(values, masks.REGION)


def page_heads(rows, boxes, controls, font):
    votes = Counter()
    for r in rows.values():
        for s in masks.SIDES:
            votes[r["values"]["border_" + s] or "unresolved"] += 1
    weight = page_controls._mode(votes)
    check(
        controls["default_border_weight"] in (None, weight)
        and font["family_mask"] is (font["base_font_family"] is not None),
        "New physical votes contradict page evidence",
    )
    values = dict(
        aspect_ratio=controls["aspect_ratio"],
        default_border_weight=weight,
        base_font_family=font["base_font_family"],
    )
    for j, name in enumerate(masks.MARGINS):
        extreme = (min if j < 2 else max)(b[j] for b in boxes.values())
        # A proposed extremum cannot bound another cell's unmeasured side.
        observed = all(r["values"][masks.XY[j]] == boxes[rid][j] for rid, r in rows.items())
        values[name] = (extreme if j < 2 else 1 - extreme) if observed else None
    return masks.token(values, masks.PAGE)


def resolve_alarm(p, row, witness, issues, warnings):
    """Retire only the veto reproduced by removing a PDF contrast flank."""
    if witness is None:
        return
    check(
        address(witness) == address(row)
        and witness["proposal_sha256"] == p["proposal_sha256"] == row["proposal_sha256"]
        and witness["primitive_sha256"] == p["primitive_sha256"]
        and witness["training_approved"] is witness["reuse_approved"] is False
        and witness["verified"] is (witness["proof"] is not None)
        and witness["verified"] is (not witness["reasons"]),
        "Detached header alarm evidence",
    )
    if witness["verified"]:
        proof = witness["proof"]
        check(
            "cargo_structure_unresolved" in issues
            and p["cargo_columns"] is None
            and proof["original_alarms"] == p["pixel_audit"]["internal_header_rules"]["cargo"]
            and proof["original_alarms"]
            and not proof["without_wall"]
            and row["local"]["columns"]["tables"]["cargo"]["reasons"] == ["internal_header_rules"],
            "Header counterfactual does not explain the veto",
        )
        issues.remove("cargo_structure_unresolved")
        warnings.add("verified_header_flank_track_withheld")


def project(p, m, row, anchors, *, alarm=None):
    """Serialize measured positive coordinates and columns on their own support.

    Page-level blockers are evaluated before constructing a finite tensor, so an
    overflow cannot be hidden by clipping, cropping or truncating the payload.
    """
    issues, warnings = eligibility(p, m, row)
    resolve_alarm(p, row, alarm, issues, warnings)
    if issues:
        return None, sorted(issues), sorted(warnings)
    gate = row["screen"]
    boxes = gate["boxes"]
    local = row["local"]
    controls = local["controls"]
    check(
        0 < len(p["regions"]) == len(boxes) <= masks.REGION_COUNT
        and controls["controls"].keys() == controls["masks"].keys()
        and all(v is (controls["controls"][k] is not None) for k, v in controls["masks"].items()),
        "Bad region count or control masks",
    )
    rows = {}
    for i, (r, c, anchor) in enumerate(
        zip(p["regions"], m["semantic"]["regions"], anchors, strict=True)
    ):
        rid = r["id"]
        rows[rid] = cell(i, r, boxes[rid], c, local, gate["cardinality"], anchor)
    check(rows.keys() == boxes.keys(), "Extra or missing cells")

    def order(k):
        x, y, u, v = boxes[k]
        return y, x, v, u, k

    order_ids = sorted(rows, key=order)
    slots = [rows[k] for k in order_ids]
    slots.extend(
        masks.token(dict.fromkeys(masks.REGION), masks.REGION)
        for _ in range(masks.REGION_COUNT - len(rows))
    )
    c = controls["controls"]
    cond = {name: c[name] for name in masks.CONDITION}
    check(cond["page_role"] in (None, row["scope"]["page_role"]), "Conflicting page role")
    cond["page_role"] = row["scope"]["page_role"]
    page = page_heads(rows, boxes, c, row["font"])
    tables = project_tables(row)
    output = masks.validate(
        dict(
            region_order=order_ids,
            conditioning=masks.token(cond, masks.CONDITION),
            page=page,
            regions=slots,
            tables=tables,
        )
    )
    return output, [], sorted(warnings)


def project_tables(row):
    evidence = row["inventory"]
    check(
        evidence["proposal_sha256"] == row["proposal_sha256"]
        and evidence["scope"] == "agreed_header_only"
        and evidence["candidate_empty"] == []
        and evidence["training_approved"] is evidence["reuse_approved"] is False,
        "Detached table count",
    )
    result = {}
    absence = row["absence"]
    check(
        absence["proposal_sha256"] == row["proposal_sha256"]
        and absence["training_approved"] is absence["reuse_approved"] is False,
        "Detached table absence",
    )
    for name, table in row["local"]["columns"]["tables"].items():
        tracked = result[name] = masks.table(table)
        observation = evidence["tables"][name]
        tail = observation["candidate_unused"]
        check(observation["source_status"] == table["status"], "Changed source table status")
        if tail:
            proof = observation["proof"]
            n = len(proof["cells"])
            check(
                observation["status"] == "closed_header"
                and table["status"] == "supported_groups"
                and proof["header_id"] == table["header_id"]
                and 1 < n < masks.TRACK_COUNT
                and tail == list(range(n, masks.TRACK_COUNT))
                and all(s["used"] is True and s["x_start"] is not None for s in table["slots"][:n])
                and all(s["used"] is None for s in table["slots"][n:]),
                "Unverified or overlapping table suffix",
            )
        if absence["absence_confirmed"]:
            check(
                not tail
                and table["status"] in {"proposed_empty", "supported_empty"}
                and all(s["used"] is not True for s in table["slots"]),
                "Contradictory table presence",
            )
            tail = range(masks.TRACK_COUNT)
        for i in tail:
            tracked[i] = masks.token(
                dict(used=False, x_start=None, **dict.fromkeys(masks.DIVIDERS, "[UNUSED]")),
                masks.COLUMN,
            )
    return result


def gaps(data):
    """Identify observations insufficient for a joint page fit, after masking."""
    values = [r["values"] for r in data["regions"][: len(data["region_order"])]]
    controls = data["conditioning"]["values"]
    # This wire format carries local observations only. A shorter list has
    # unknown padding, and even a full list cannot rule out an omitted 53rd
    # cell. Neither case supplies a witness of a complete physical inventory.
    reasons = {"open_region_inventory"}
    if controls["page_role"] == "cover_bl":
        known = {r["semantic_role"] for r in values if r["region_kind"]}
        reasons.update("unverified_" + role for role in cardinality.CORE - known)
    if (
        sum(not r["semantic_role"] or not r["region_kind"] for r in values)
        > screen.UNKNOWN_SLOT_LIMIT
    ):
        reasons.add("unverified_region_types")
    if any(v[k] is None for v in values for k in masks.XY):
        reasons.add("unsupported_coordinates")
    if not controls["form_style"]:
        reasons.add("unverified_form_style")
    if any(sum(r["border_" + s] is None for s in masks.SIDES) > 1 for r in values):
        reasons.add("multiple_unknown_borders")
    active = [
        c["values"]
        for c in data["tables"]["cargo"]
        if c["values"]["hdr_left_divider"] != "[UNUSED]"
    ]
    # A5 permits a single obscured divider. A missing x or an unknown
    # suffix does not establish how many columns the primary track has.
    if (
        any(c["x_start"] is None for c in active)
        or sum(c[k] is None for c in active for k in masks.DIVIDERS) > 1
    ):
        reasons.add("unresolved_cargo_track")
    return sorted(reasons)
