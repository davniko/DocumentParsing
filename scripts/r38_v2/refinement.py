"""Combine independent, per-component V2 reviews without chaining their proofs."""

from scripts.r38_refine import masks
from scripts.r38_supervision.store import check

from . import contract as c

RULES = {
    "freight_structure": ("freight_review", "region", {"region_kind"}),
    "focused_field": ("field_review", "region", c.TYPES),
    "page_review_role": ("page_review", "control", {"page_role"}),
    "page_review_style": ("page_review", "control", {"form_style"}),
    "page_review_freight": ("page_review", "control", {"has_freight_table"}),
    "positive_header_band": ("band_review", "table", {"used"}),
    "band_text_anchor": ("band_review", "table", {"x_start"}),
    "band_stroke": ("band_review", "table", {"x_start", "header"}),
    "cargo_pair_review": ("cargo_review", "region", c.ALLOCATION_FIELDS),
}


def authorize(provider, rule, path, scope, before, after):
    name, collection, fields = RULES[rule]
    replacement = rule == "freight_structure" and before == "freight_table"
    check(
        provider == name
        and path[0] == collection
        and path[-1] in fields
        and after is not None
        and before != after
        and (before is None or replacement)
        and (scope == "conditional" or (scope == "localized" and replacement)),
        "Review would exceed field authority",
    )
    if collection == "table":
        check(
            len(path) == 4
            and path[1] in c.TABLES
            and path[2] in {str(n) for n in range(masks.TRACK_COUNT)}
            and (path[-1] != "used" or after is True),
            "Review cannot supply table absence or length",
        )
    else:
        check(len(path) == (3 if collection == "region" else 2), "Invalid review path")


def _combine(targets, scope, claims):
    """Stage only touched tokens, then validate the entire batch before applying it."""
    if not claims:
        return []
    regions = dict(zip(targets["region_order"], targets["regions"], strict=True))
    limits = {rid: dict(b) for rid, b in targets["bounds"].items()}
    tables = {name: list(rows) for name, rows in targets["tables"].items()}
    control = targets["conditioning"]
    changed = {}
    events = []
    touched = set()
    for provider, claim in claims:
        path = claim.path
        field = path[-1]
        check(path not in touched and claim.witness, "Repeated or unbound review")
        touched.add(path)
        row = changed.get(path[:-1])
        if row is None:
            if path[0] == "region":
                old_row = regions[path[1]]
            elif path[0] == "table":
                old_row = tables[path[1]][int(path[2])]
            else:
                old_row = control
            row = {k: dict(v) for k, v in old_row.items()}
            changed[path[:-1]] = row
            if path[0] == "region":
                regions[path[1]] = row
            elif path[0] == "table":
                tables[path[1]][int(path[2])] = row
            else:
                control = row
        v = row["values"]
        old = v[field]
        authorize(provider, claim.rule, path, scope, old, claim.value)
        event = dict(
            provider=provider,
            rule=claim.rule,
            path=path,
            before=old,
            after=claim.value,
            witness=claim.witness,
        )
        if field in masks.XY and field in limits.get(path[1], {}):
            b = limits[path[1]]
            bound = b[field]
            check(
                claim.value <= bound if field.endswith("1") else claim.value >= bound,
                "New cargo position contradicts observed bound",
            )
            event["retired_bound"] = b.pop(field)
            if not b:
                del limits[path[1]]
        row["mask"][field] = True
        v[field] = claim.value
        if field in c.TYPES:
            for child, parent, lookup in c.FAMILIES:
                if child == field:
                    value = lookup.get(claim.value)
                    check(v[parent] is None or v[parent] == value, "Contradicts observed family")
                    row["mask"][parent] = value is not None
                    v[parent] = value
        events.append(event)
    if events:
        staged = dict(
            targets,
            bounds=limits,
            tables=tables,
            regions=list(regions.values()),
            conditioning=control,
        )
        c.validate(staged, scope)
        targets.update(staged)
    return events


def _providers():
    from . import band_review, cargo_review, field_review, freight_review, page_review

    return {
        "freight_review": freight_review,
        "field_review": field_review,
        "cargo_review": cargo_review,
        "band_review": band_review,
        "page_review": page_review,
    }


def review_inputs():
    """Authenticate private review panels once before forking either worker pool."""
    from . import review_evidence

    providers = _providers()
    panels = {
        "local": providers["field_review"],
        "freight": providers["freight_review"],
        "bands": providers["band_review"],
        "cargo": providers["cargo_review"],
        "pages": providers["page_review"],
    }
    for name in ("local", "freight", "bands"):
        review_evidence._load(name, panels[name].DIGEST)
    for name in ("cargo", "pages"):
        panels[name]._load()
    panels["pages"]._money_panel()
    return {
        **{f"{name}.jsonl": mod.DIGEST for name, mod in panels.items()},
        "money.jsonl": panels["pages"].MONEY_DIGEST,
    }


def _consistency(targets):
    observed = targets["conditioning"]["values"]["has_freight_table"]
    track = targets["tables"]["freight"][0]["values"]["used"]
    check(observed is None or track is None or observed is track, "Opposed freight labels")
    if observed is False or track is False:
        check(
            all(r["values"]["region_kind"] != "freight_table" for r in targets["regions"]),
            "Verified grid on page with verified absence",
        )


def apply(page, targets, scope):
    if scope not in ("conditional", "localized"):
        return []
    providers = _providers()
    controls = providers.pop("page_review")
    # All region and column decisions inspect the same pre-review snapshot.
    claims = [
        (name, claim)
        for name, provider in providers.items()
        if scope == "conditional" or name == "freight_review"
        for claim in provider.claims(page, targets)
    ]
    staged = dict(targets)
    events = _combine(staged, scope, claims)
    if scope == "conditional":
        # A conflicting table can veto a page claim. It cannot grant one.
        page_claims = [("page_review", claim) for claim in controls.claims(page, staged)]
        events.extend(_combine(staged, scope, page_claims))
    _consistency(staged)
    targets.update(staged)
    return events


def verify(page, targets, delta):
    providers = _providers()
    _consistency(targets)
    for event in delta.values():
        if event["rule"] in RULES:
            providers[event["provider"]].verify(page, targets, event)
    providers["freight_review"].verify_retained(page, targets)


def check_prior_control(page, targets, events):
    """Reconsider only an earlier V2 promotion, never a signed parent observation.

    The private comparison retains the first V2 snapshot. This projection
    records deltas against the original ML parent, where this control was null.
    The measured three-column tracks stay separately supervised.
    """
    from . import page_review

    if not page_review.unsupported_control(page):
        return
    control = targets["conditioning"]
    field = "has_freight_table"
    prior = [event for event in events if tuple(event["path"]) == ("control", field)]
    check(
        len(prior) == 1
        and prior[0]["rule"] == "local_printed_charges_grid"
        and prior[0]["before"] is None
        and prior[0]["after"] is control["values"][field] is True
        and page.ml["targets"]["conditioning"]["values"][field] is None,
        "Pricing challenge exceeds the prior local grant",
    )
    events.remove(prior[0])
    control["values"][field] = None
    control["mask"][field] = False
