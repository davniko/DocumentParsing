"""Join local and blind layout evidence without modifying the first observation.

This module runs only on unblocked pages, before changing any region extents.
The private manifest records why each changed field moved. A matched response
is insufficient on its own. Uncertain responses do not veto separate physical
evidence. Explicit conflicts never turn into negative labels.
"""

from __future__ import annotations

import sys
from collections import Counter

from scripts.r38_supervision.store import address, check, encode, sha

from . import (
    attribute_chrome,
    attribute_identity,
    attribute_style,
    attribute_tables,
    legal_inventory,
    masks,
)


def modules():
    return [
        sys.modules[__name__],
        *attribute_chrome.modules(),
        *attribute_identity.modules(),
        *attribute_style.modules(),
        *attribute_tables.modules(),
        *legal_inventory.modules(),
        masks,
    ]


def decide(p, row, review):
    if review is None:
        return None, set(), set()
    q = review["decisions"]
    check(
        address(review["binding"]) == address(row) == address(p["native_ref"])
        and review["binding"]["proposal_sha256"] == p["proposal_sha256"] == row["proposal_sha256"]
        and row["annotation_lane"] in {"development", "known_form"}
        and p["stratum"] != "exposed"
        and p["use"] == "bill"
        and review["training_approved"] is False
        and bool(review["errors"]) == (q is None),
        "Detached attribute decision",
    )
    if q is None:
        return None, set(), {"failed_attribute_review"}
    check(
        [r["id"] for r in q["regions"]] == [r["id"] for r in p["regions"]]
        and q["tables"].keys() == set(masks.TABLES)
        and q["has_freight_table"] is q["tables"]["freight"]["present"],
        "Mismatched attribute region or table inventory",
    )
    blocks = {
        "attribute_" + r["basis"]
        for r in q["regions"]
        if r["basis"] in {"compound", "fragment", "extra"}
    }
    for key, t in q["tables"].items():
        if t["groups"] is not None and len(t["groups"]) > masks.TRACK_COUNT:
            blocks.add("attribute_" + key + "_overflow")
    warnings = set()
    if q["missing"]:
        blocks.add("attribute_missing_regions")
    elif q["missing"] is None:
        warnings.add("attribute_uncertain_inventory")
    return q, blocks, warnings


def _set(token, name, candidate, veto, counts):
    old = token["values"][name]
    conflict = veto or (old is not None and candidate is not None and old != candidate)
    if conflict:
        counts["disputed/" + name] += 1
        if old is not None:
            counts["withheld/" + name] += 1
        token["values"][name] = None
        token["mask"][name] = False
    elif candidate is not None:
        if old is None:
            counts["added/" + name] += 1
        token["values"][name] = candidate
        token["mask"][name] = True


def _track(name, old, witness, counts):
    """Treat an index conflict as a dispute about the track, not one divider."""
    empty = dict.fromkeys(masks.COLUMN)
    clash = witness["block_track"]
    slots = []
    for i, (token, r) in enumerate(zip(old, witness["slots"], strict=True)):
        check(r["k"] == i, "Detached attribute column index")
        incoming = {k: r[k] for k in masks.COLUMN}
        used = incoming["used"]
        check(
            type(used) is bool or used is None,
            "Bad column presence",
        )
        if used is not True:
            check(
                all(incoming[k] is None for k in ("x_start", *masks.DIVIDERS)),
                "Unattested column attributes",
            )
            if used is False:
                incoming.update(dict.fromkeys(masks.DIVIDERS, "[UNUSED]"))
        merged = token["values"].copy()
        for k, v in incoming.items():
            if v is not None:
                if merged[k] not in (None, v):
                    clash = True
                merged[k] = v
        slots.append(masks.token(merged, masks.COLUMN))
    if clash:
        counts["disputed/" + name + "_track"] += 1
        slots = [masks.token(empty.copy(), masks.COLUMN) for _ in old]
    for a, b in zip(old, slots, strict=True):
        for k in masks.COLUMN:
            if a["mask"][k] != b["mask"][k]:
                op = "added" if b["mask"][k] else "withheld"
                counts[f"{op}/{name}/{k}"] += 1
    return slots


def merge(data, decision, identity, style, chrome, tables):
    """Update an exclusively owned projection, preserving the original evidence."""
    counts = Counter()
    control = data["conditioning"]
    for field in ("carrier_tier", "doc_type"):
        veto = field in identity["conflicts"]
        value = identity[field]
        if decision:
            claim = decision[field]
            current = control["values"][field]
            veto |= claim is not None and any(x not in (None, claim) for x in (value, current))
        _set(control, field, value, veto, counts)
    if decision is None:
        return counts
    for name in ("form_style", "has_freight_table"):
        first = control["values"][name]
        direct = decision[name]
        if name == "form_style":
            value = style[name]
            veto = name in style["conflicts"]
        else:
            freight = tables["tables"]["freight"]
            value = freight["present"]
            veto = freight["block_presence"]
        veto |= direct is not None and first not in (None, direct)
        _set(control, name, value, veto, counts)
    rows = dict(
        zip(data["region_order"], data["regions"][: len(data["region_order"])], strict=True)
    )
    check(rows.keys() == chrome.keys(), "Missing or extra attribute witness")
    for d in decision["regions"]:
        key = d["id"]
        token = rows[key]
        evidence = chrome[key]
        for field in ("static_chrome_kind", "caption_placement"):
            old = token["values"][field]
            direct = d[field]
            veto = field in evidence["conflicts"] or (
                direct is not None and old not in (None, direct)
            )
            _set(token, field, evidence[field], veto, counts)
    for name in masks.TABLES:
        data["tables"][name] = _track(name, data["tables"][name], tables["tables"][name], counts)
    if control["values"]["has_freight_table"] is False and any(
        c["values"]["used"] is True for c in data["tables"]["freight"]
    ):
        _set(control, "has_freight_table", None, True, counts)
    masks.validate(data)
    return counts


def supplement(data, s, k, p, m, row, review):
    """Return a projection or a veto, plus its private, source-linked audit."""
    decision, blocks, warnings = decide(p, row, review)
    info = dict(
        proposal_sha256=p["proposal_sha256"],
        review_sha256=sha(encode(review)) if review else None,
        counts={},
        training_approved=False,
        reuse_approved=False,
    )
    if blocks:
        return None, blocks, warnings, info
    page = s.ev.corpus.page(k) if decision else None
    identity = attribute_identity.analyze(p, m, row, decision, page)
    info["identity"] = identity
    style = chrome = tables = None
    if decision:
        style = attribute_style.analyze(p, m, row, decision, page)
        info["style"] = style
        if style["blocks"]:
            return None, set(style["blocks"]), warnings, info
        chrome = attribute_chrome.analyze(p, m, row, decision, page)
        info["chrome"] = chrome
        assets = {}
        inspect = legal_inventory.needs_assets(p, m, row, decision)
        if attribute_tables.needs_assets(p, m, row, decision) or inspect:
            assets = dict(image=s.ev.corpus.image(k), vector=s.ev.vec.get(k))
        tables = attribute_tables.analyze(p, m, row, decision, page, **assets)
        check(
            tables["proposal_sha256"] == p["proposal_sha256"]
            and tables["decision_sha256"] == sha(encode(decision))
            and tables["training_approved"] is tables["reuse_approved"] is False,
            "Unbound attribute table evidence",
        )
        info["tables"] = tables
        physical = dict(**assets, selected=s.ev.corpus.db.selected[k]) if inspect else {}
        visible = legal_inventory.analyze(p, m, row, decision, page, **physical)
        check(
            visible["proposal_sha256"] == p["proposal_sha256"]
            and visible["training_approved"] is visible["reuse_approved"] is False
            and (
                visible["count"] == len(data["region_order"])
                if visible["closed"]
                else visible["count"] is None
            ),
            "Detached legal group count",
        )
        info["visible_inventory"] = visible
    info["counts"] = dict(merge(data, decision, identity, style, chrome, tables))
    warnings.update("attribute_" + k for k in info["counts"] if k.startswith("disputed/"))
    return data, blocks, warnings, info
