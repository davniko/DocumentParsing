"""Audit the serialized V2 learning projection against its original field grants.

This comparison does not call the writer or the recovery rules. A separate
rebuild replays the witnesses. The audit accounts for every scalar change.
"""

from collections import Counter

from scripts.r38_refine import masks
from scripts.r38_supervision.store import address, check, encode, sha

from . import contract as c
from . import refinement
from .source import IDENTITY

_RULES = {
    "held_named_primary": ("held", c.TYPES),
    "independent_compound_types": ("local_recovery", c.TYPES),
    "isolated_named_allocation": ("local_recovery", masks.XY),
    "cargo_separate_native": ("cargo", c.TYPES),
    "cargo_shared_stroke": ("cargo", c.TYPES),
    "shared_compartment_wall": ("geometry", masks.XY),
    "observed_chrome": ("printing", {"print_present"}),
    "witnessed_stationery": ("printing", {"print_present"}),
    "caption_above_entries": ("printing", {"caption_placement"}),
    "fixed_multiline_panel": ("printing", {"caption_placement"}),
    "opposed_print_geometry": ("printing", {"caption_placement"}),
    "shared_role_family": ("printing", {"role_family"}),
    "shared_kind_family": ("printing", {"kind_family"}),
    "local_printed_charges_grid": ("controls", {"has_freight_table"}),
    "complete_header_inventories": ("tables", {"used"}),
    "fixed_cargo_heading": ("tables", {"used"}),
    "first_cargo_text_anchor": ("tables", {"x_start"}),
    "fixed_heading_divider": ("tables", {"x_start", "header"}),
    "single_freight_rule": ("tables", {"header", "body"}),
    "isolated_pdf_header_tick": ("tables", {"x_start", "header"}),
    "competing_column_rules": ("tables", {"x_start", "header", "body"}),
    "competing_rule_and_full_page_streak": ("tables", {"x_start"}),
}
_WITHDRAWALS = {
    "opposed_print_geometry",
    "competing_column_rules",
    "competing_rule_and_full_page_streak",
}


def _verify_claim(event, scope):
    path = tuple(event["path"])
    field = path[-1]
    rule = event["rule"]
    if rule in refinement.RULES:
        check(isinstance(event["witness"], dict) and event["witness"], "Absent review evidence")
        refinement.authorize(event["provider"], rule, path, scope, event["before"], event["after"])
        return path
    provider, fields = _RULES[rule]
    origin = {"controls": "control", "tables": "table"}.get(provider, "region")
    w = event["witness"]
    check(
        isinstance(w, dict)
        and w
        and event["provider"] == provider
        and path[0] == origin
        and field in fields
        and (scope in {"types_only", "allocations"})
        == (provider == "held" or rule == "isolated_named_allocation")
        and (rule != "isolated_named_allocation" or scope == "allocations")
        and scope != "localized",
        "Claim outside its authority",
    )
    before, after = event["before"], event["after"]
    lost = rule in _WITHDRAWALS
    check((after is None) == lost and (before is None) != lost, "Not a scoped delta")
    if provider == "tables":
        check(path[1] in c.TABLES, "Unknown track")
        if rule == "complete_header_inventories":
            check(after is False and int(path[2]) >= len(w["groups"]) > 1, "Unproven end")
        elif rule == "single_freight_rule":
            check(path[1] == "freight" and after is True, "Invalid freight evidence")
        elif rule == "competing_column_rules":
            check(
                any(x["full_gap"]["status"] == "multiple_bands" for x in w["bands"]),
                "Unsupported column veto",
            )
        elif rule == "competing_rule_and_full_page_streak":
            check(
                path[1] == "freight"
                and w["full_page"]["status"] == "dark_band"
                and any(x["full_gap"]["status"] == "multiple_bands" for x in w["competing"]),
                "Unsupported streak veto",
            )
        else:
            check(
                path[1] == "cargo" and (field == "x_start" or after is True),
                "Invalid header promotion",
            )
    elif provider == "controls":
        check(after is True, "Unsupported negative control")
    elif provider == "cargo":
        check(after in ("cargo_header", "cargo_canvas"), "Invalid type-only cargo grant")
    elif field in c.DERIVED:
        families = c.ROLE_FAMILY if field == "role_family" else c.KIND_FAMILY
        check(
            len(set(w["children"])) == 2 and all(families[x] == after for x in w["children"]),
            "Invalid coarse label",
        )
    elif rule in ("caption_above_entries", "fixed_multiline_panel"):
        check(
            after == w["observed"]
            and after == ("above" if rule == "caption_above_entries" else "full_panel"),
            "Wrong placement",
        )
    elif rule == "witnessed_stationery":
        check(after is True and w["bucket"] != "0", "Unsupported print presence")
    return path


def _check_region(rid, v, prev, edges, delta, limits):
    for k, value in v.items():
        path = ("region", rid, k)
        if k in c.DERIVED:
            child, _, lookup = next(item for item in c.FAMILIES if item[1] == k)
            # A pre-existing family-only grant may now have its child.
            prior = lookup.get(prev.get(child) if path in delta else v[child])
        elif k in c.BORDERS:
            prior = edges.get(k.removeprefix("border_"))
        elif k == "caption_placement":
            placement = prev.get(k)
            prior = c.PLACEMENT[placement] if placement else None
        else:
            prior = prev.get(k)
        if path in delta:
            event = delta.pop(path)
            check(prior == event["before"] and value == event["after"], "Wrong region change")
            if k in masks.XY and k in limits.get(rid, {}):
                bound = limits[rid].pop(k)
                check(
                    event["retired_bound"] == bound
                    and (value <= bound if k.endswith("1") else value >= bound),
                    "Broken bound",
                )
            elif k in masks.XY:
                check(
                    event["rule"] in {"isolated_named_allocation", "cargo_pair_review"}
                    and "retired_bound" not in event,
                    "Unproved coordinate or spurious bound",
                )
            if k == "print_present":
                if event["rule"] == "observed_chrome":
                    check(
                        prev["static_chrome_kind"] == event["witness"]["kind"]
                        and prev["static_chrome_kind"] is not None,
                        "Missing print support",
                    )
                else:
                    check(
                        prev["n_static_lines_bucket"] == event["witness"]["bucket"]
                        and prev["static_chrome_kind"] is None,
                        "Missing counted lines",
                    )
        else:
            check(value == prior, "Unaccounted region change")


def _other_values(t, prior):
    parent = prior["targets"] if prior else None
    for group in ("page", "conditioning"):
        for field, value in t[group]["values"].items():
            before = parent[group]["values"][field] if parent else None
            yield ("control" if group == "conditioning" else group, field), before, value
    for name, slots in t["tables"].items():
        for i, col in enumerate(slots):
            for field, value in col["values"].items():
                before = None
                if prior:
                    if field in ("used", "x_start"):
                        before = parent["tables"][name][i]["values"][field]
                    elif i:
                        h = "hdr_left_divider" if field == "header" else "body_left_divider"
                        before = prior["divider_present"][name][i][h]
                yield ("table", name, str(i), field), before, value


def _check_recovery(page, targets, delta):
    groups = {}
    for path, event in delta.items():
        if event["provider"] == "local_recovery":
            groups.setdefault(path[1], {})[path[-1]] = event
    for rid, changes in groups.items():
        event = next(iter(changes.values()))
        w = event["witness"]
        row = page.proposal["regions"][w["region_index"]]
        token = targets["regions"][targets["region_order"].index(rid)]["values"]
        check(
            row["id"] == rid
            and all(e["witness"] == w and e["rule"] == event["rule"] for e in changes.values())
            and w["review_call_id"] == page.manifest["review_call_id"]
            and w["attribute_call_id"] == page.manifest["attribute_call_id"]
            and w["native_ids"] == sorted(map(int, row["ownership_confidence_mask"]))
            and w["title_id"] in row["static_line_ids"]
            and w["entry_ids"] == sorted(row["clerk_line_ids"])
            and w["entry_ids"]
            and all(token[k] == row[k] for k in c.TYPES),
            "Detached local recovery",
        )
        if event["rule"] == "isolated_named_allocation":
            parent = delta["region", rid, "semantic_role"]
            check(
                changes.keys() == set(masks.XY)
                and w["closure_sha256"] == parent["witness"]["closure_sha256"]
                and parent["provider"] == "held"
                and w["snapped_sides"] is not None
                and w["solo_snapped_sides"] is not None
                and all("retired_bound" not in e for e in changes.values())
                and [token[k] for k in masks.XY] == row["box_norm_canonical"]
                and w["coordinates"] == {k: token[k] for k in masks.XY},
                "Unproved allocation",
            )
        else:
            old = page.ml_trace
            source = old["observations"]["independent"][rid]
            check(
                changes.keys() == c.TYPES
                and old["diagnostics"]["type_veto"][rid] == ["attribute_inventory"]
                and sha(encode(source)) == w["enclosure_sha256"]
                and source["evidence"]["enclosure"]["method"] == "separate_compound"
                and source["evidence"]["enclosure"]["compounds"] == w["compounds"]
                and w["compounds"]
                and set(w["compounds"]) <= set(w["separated_from"])
                and rid not in w["separated_from"]
                and all(token[k] == source["coordinates"][k] for k in masks.XY),
                "Unsupported compound separation",
            )


def validate(page, payload, trace):
    old = page.ml
    check(
        address(page.manifest) == address(trace) == page.key
        and trace["source_manifest_sha256"] == sha(encode(page.manifest))
        and trace["source_index_sha256"] == sha(encode(page.index))
        and payload["scope_sha256"] == sha(encode(trace))
        and payload["protocol"] == c.PROTOCOL
        and payload["field_supervision_approved"] is True
        and type(payload["loss_weight"]) is int
        and payload["loss_weight"] == 1
        and payload["missing_state"] == "[UNLABELED]"
        and all(payload[k] is False for k in c.DENIED),
        "Wrong payload, scope or lineage",
    )
    t, scope = payload["targets"], payload["scope"]
    c.validate(t, scope)
    if old:
        expected = "localized" if "restricted" in page.ml_trace["diagnostics"] else "conditional"
        check(
            scope == expected
            and old["targets"]["region_order"] == t["region_order"]
            and old["scope_sha256"] == page.index["trace"]["sha256"]
            and all(old[k] == page.manifest[k] for k in IDENTITY),
            "Changed source order or scope",
        )
    else:
        check(
            scope in {"types_only", "allocations"}
            and page.manifest["role"] == "F"
            and set(t["region_order"]) <= {s["id"] for s in page.proposal["regions"]},
            "Unproved local membership",
        )
    delta = {_verify_claim(event, scope): event for event in trace["changes"]}
    check(len(delta) == len(trace["changes"]), "Duplicate claims")
    changes = Counter(x["provider"] for x in delta.values())
    if old:
        refinement.verify(page, t, delta)
        if scope == "conditional":
            from . import page_review

            if page_review.unsupported_control(page):
                check(
                    t["conditioning"]["values"]["has_freight_table"] is None
                    and ("control", "has_freight_table") not in delta,
                    "Unverified pricing control",
                )
        if payload["component_context"] and t["conditioning"]["mask"]["page_role"]:
            check(
                delta["control", "page_role"]["rule"] == "page_review_role"
                and t["conditioning"]["values"]["page_role"] == "cover_bl",
                "Page designation inferred from component context",
            )
    if changes["local_recovery"]:
        _check_recovery(page, t, delta)
    if changes["cargo"]:
        check(
            changes["cargo"] == 4
            and len({p[1] for p, e in delta.items() if e["provider"] == "cargo"}) == 2,
            "Incomplete cargo promotion",
        )
    if changes["controls"]:
        check(
            old["targets"]["tables"]["freight"][0]["values"]["used"] is True,
            "Condition relies on a new track",
        )
    bounds = {r: dict(b) for r, b in old["bounds"].items()} if old else {}
    for i, rid in enumerate(t["region_order"]):
        prev = old["targets"]["regions"][i]["values"] if old else {}
        edges = old["border_present"].get(rid, {}) if old else {}
        _check_region(rid, t["regions"][i]["values"], prev, edges, delta, bounds)
    check({r: b for r, b in bounds.items() if b} == t["bounds"], "Unexplained bound loss")
    for path, before, after in _other_values(t, old):
        if path in delta:
            e = delta.pop(path)
            check(before == e["before"] and after == e["after"], "Incorrect table or page change")
        else:
            check(before == after, "Undeclared table or page change")
    check(not delta, "Unconsumed claims")
