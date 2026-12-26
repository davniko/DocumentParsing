"""Project binary targets then apply independent, tightly scoped evidence grants."""

from scripts.r38_refine import masks
from scripts.r38_supervision.store import address, check, encode, sha

from . import contract as c
from .source import IDENTITY

PERMISSIONS = {
    "cargo": {("region", x) for x in c.TYPES},
    "held": {("region", x) for x in c.TYPES},
    "controls": {("control", "has_freight_table")},
    "geometry": {("region", x) for x in masks.XY},
    "printing": {("region", x) for x in (*c.DERIVED, "caption_placement", "print_present")},
    "tables": {("table", x) for x in c.COLUMN},
}


def _region(parent, edges):
    v = dict.fromkeys(c.REGION)
    if parent is not None:
        v.update((k, parent[k]) for k in c.INHERITED)
        placement = parent["caption_placement"]
        if placement is not None:
            v["caption_placement"] = c.PLACEMENT[placement]
        for side, field in zip(masks.SIDES, c.BORDERS, strict=True):
            present = None if edges is None else edges[side]
            check(
                parent[field] is None or present is (parent[field] != "none"),
                "Border changed in source",
            )
            v[field] = present
    return v


def _columns(ml, name):
    if ml is None:
        return [dict.fromkeys(c.COLUMN) for _ in range(masks.TRACK_COUNT)]
    result = []
    for i, (token, flags) in enumerate(
        zip(ml["targets"]["tables"][name], ml["divider_present"][name], strict=True)
    ):
        v = token["values"]
        hdr, body = (flags[k] for k in masks.DIVIDERS)
        if i == 0:
            check(hdr is not True and body is not True, "Outside edge as divider")
            hdr = body = None
        result.append(dict(used=v["used"], x_start=v["x_start"], header=hdr, body=body))
    return result


def base(ml, order):
    """Make a fresh value tree. No child sees a grant made to another child."""
    out = {
        "control": dict.fromkeys(c.CONTROL),
        "page": dict.fromkeys(c.PAGE),
        "table": {name: _columns(ml, name) for name in c.TABLES},
        "bounds": {},
        "region": {},
    }
    if ml is not None:
        t = masks.validate(ml["targets"])
        check(
            order == t["region_order"]
            and ml["field_supervision_approved"] is True
            and all(ml[k] is False for k in c.DENIED)
            and ml["loss_weight"] == 1,
            "Ineligible ML parent",
        )
        out["bounds"] = {rid: dict(b) for rid, b in ml["bounds"].items()}
        for name, src in (("control", "conditioning"), ("page", "page")):
            out[name].update((k, t[src]["values"][k]) for k in out[name])
    for i, rid in enumerate(order):
        out["region"][rid] = _region(
            ml["targets"]["regions"][i]["values"] if ml else None,
            ml["border_present"].get(rid) if ml else None,
        )
    return out


def _address(out, path):
    if path[0] == "region" and len(path) == 3:
        return out["region"][path[1]]
    if path[0] == "control" and len(path) == 2:
        return out["control"]
    check(path[0] == "table" and len(path) == 4 and path[2] in _SLOTS, "Invalid claim address")
    return out["table"][path[1]][int(path[2])]


_SLOTS = frozenset(str(i) for i in range(masks.TRACK_COUNT))


def apply(out, claims, scope):
    touched = set()
    log = []
    for provider, claim in claims:
        path = claim.path
        key = path[-1]
        check(
            path not in touched
            and (path[0], key) in PERMISSIONS[provider]
            and claim.rule
            and claim.witness,
            "Duplicate or unsupported claim",
        )
        check(
            scope != "localized" and (provider == "held") == (scope == "types_only"),
            "Claim exceeds source permission",
        )
        touched.add(path)
        v = _address(out, path)
        old = v[key]
        if claim.value is None:
            check(
                old is not None
                and (
                    (
                        provider == "tables"
                        and key in ("x_start", "header", "body")
                        and claim.rule == "competing_column_rules"
                    )
                    or (
                        provider == "tables"
                        and path[1] == "freight"
                        and key == "x_start"
                        and claim.rule == "competing_rule_and_full_page_streak"
                    )
                    or (
                        provider == "printing"
                        and key == "caption_placement"
                        and claim.rule == "opposed_print_geometry"
                    )
                ),
                "Unapproved withdrawal",
            )
        else:
            check(old is None, "Claim overwrites observed field")
        if provider == "controls":
            check(
                claim.value is True and out["table"]["freight"][0]["used"] is True,
                "Detached freight condition",
            )
        v[key] = claim.value
        event = dict(
            path=path,
            before=old,
            after=claim.value,
            provider=provider,
            rule=claim.rule,
            witness=claim.witness,
        )
        if provider == "geometry" and key in out["bounds"].get(path[1], {}):
            b = out["bounds"][path[1]]
            limit = b[key]
            check(
                claim.value <= limit if key in ("x1", "y1") else claim.value >= limit,
                "Refined point contradicts previous bound",
            )
            event["retired_bound"] = b.pop(key)
            if not b:
                del out["bounds"][path[1]]
        log.append(event)
    for v in out["region"].values():
        for child, parent, lookup in c.FAMILIES:
            if v[child] in lookup:
                check(v[parent] is None, "Duplicate derived parent")
                v[parent] = lookup[v[child]]
    return log


def pack(out, scope):
    t = dict(
        region_order=list(out["region"]),
        bounds=out["bounds"],
        regions=[masks.token(v, c.REGION) for v in out["region"].values()],
        tables={
            name: [masks.token(v, c.COLUMN) for v in cols] for name, cols in out["table"].items()
        },
        page=masks.token(out["page"], c.PAGE),
        conditioning=masks.token(out["control"], c.CONTROL),
    )
    c.validate(t, scope)
    return t


def _claims(page):
    from . import cargo, controls, geometry, held, printing, tables

    if page.ml is None:
        yield from (("held", q) for q in held.claims(page))
    elif "restricted" not in page.ml_trace["diagnostics"]:
        for mod in (printing, cargo, tables, geometry, controls):
            yield from ((mod.__name__.rsplit(".", 1)[-1], q) for q in mod.claims(page))


def project(page):
    from . import local_recovery, refinement

    ml = page.ml
    changes = list(_claims(page))
    if ml is None:
        if not changes:
            return None, None
        check(
            page.manifest["role"] == "F" and page.index["scope"] == "held",
            "Wrong held-cover recovery scope",
        )
        wanted = {q.path[1] for _, q in changes}
        order = [r["id"] for r in page.proposal["regions"] if r["id"] in wanted]
        scope = "types_only"
    else:
        check(
            address(ml) == page.key and all(ml[k] == page.manifest[k] for k in IDENTITY),
            "Incorrect ML page",
        )
        scope = "localized" if "restricted" in page.ml_trace["diagnostics"] else "conditional"
        order = ml["targets"]["region_order"]
    out = base(ml, order)
    events = apply(out, changes, scope)
    targets = pack(out, scope)
    scope, recovered = local_recovery.recover(page, targets, scope)
    events.extend(recovered)
    events.extend(refinement.apply(page, targets, scope))
    if scope == "conditional":
        refinement.check_prior_control(page, targets, events)
    trace = dict(
        sha256=page.key[0],
        page_index=page.key[1],
        source_manifest_sha256=sha(encode(page.manifest)),
        source_index_sha256=sha(encode(page.index)),
        changes=events,
    )
    payload = dict(
        protocol=c.PROTOCOL,
        scope=scope,
        targets=targets,
        field_supervision_approved=True,
        loss_weight=1,
        missing_state="[UNLABELED]",
        scope_sha256=sha(encode(trace)),
        **dict.fromkeys(c.DENIED, False),
    )
    return payload, trace
