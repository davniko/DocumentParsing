"""Source-only conditioning on a restricted V7 cell view.

Call after all cell, track and role exclusions. Re-read the original page
evidence. The independent attribute review may veto a claim but cannot add
one here. In particular, omitted cells cannot establish an absent freight
table or a borderless form. No title or issuer transfers to another sheet.
The caller authenticates each parent, checks the table scopes and replays
the proof on read-back.
"""

from __future__ import annotations

import sys
from collections import defaultdict

from scripts.r38_supervision.store import address, check, encode, sha

from . import (
    attribute_identity,
    attribute_tables,
    cardinality,
    layout_targets,
    masks,
    page_controls,
    page_scope,
    principal,
    track_scope,
    verified_columns,
    verified_rules,
)

_FIELDS = ("form_style", "carrier_tier", "doc_type", "has_freight_table")
_IDENTITY = ("carrier_tier", "doc_type")


def modules():
    return [
        sys.modules[__name__],
        *attribute_identity.modules(),
        *attribute_tables.modules(),
        *track_scope.modules(),
        page_controls,
        page_scope,
    ]


def _dependencies(p, m, o, rows, excluded, alternate):
    """Treat both endpoints of disputed placements as unsafe.

    A stationery/entry split is not used to read the words identifying the
    page function or transport mode. For the print heads also exclude the
    lines on which either the fine ownership or the split is disputed.
    """
    sem = m["semantic"]
    card = o["screen"]["cardinality"]
    check(
        card == cardinality.analyze(sem, m["targeted"])
        and set(rows) == {r["id"] for r in p["regions"]}
        and excluded <= rows.keys()
        and all(not any(rows[i]["mask"].values()) for i in excluded),
        "Incomplete local control exclusions",
    )
    unsafe = excluded | set(card["unknown_slots"]) | set(m["allocation"]["allocation_px"])
    unsafe.update(k for k, row in rows.items() if not any(row["mask"].values()))
    if alternate:
        check(
            alternate["proposal_sha256"] == p["proposal_sha256"]
            and alternate["training_approved"] is alternate["reuse_approved"] is False
            and alternate["changes"]
            and alternate["observation_sha256"]
            == sha(encode({k: v for k, v in alternate.items() if k != "observation_sha256"})),
            "Detached local control alternate",
        )
        unsafe.update(item["region_id"] for item in alternate["changes"])
    for q in sem["regions"]:
        if "disputed" in q["fields"].values():
            unsafe.add(q["region_id"])
    # A true conflict in a native reading invalidates the citation. A
    # difference from the PDF object's text sequence vetoes direct print
    # claims, but cannot by itself disprove the observed function of a page.
    lines = {}
    contested = {
        t["native_idx"] for t in m["typography"]["lines"] if t["pdf_status"] == "text_disagrees"
    }
    for s in sem["spans"]:
        i, rid = s["native_idx"], s["first"]["region_id"]
        check(lines.setdefault(i, rid) == rid and rid in rows, "Misplaced control citation")
        if s["placement_status"] not in principal._SUPPORTED:
            unsafe.add(rid)
            if s["second"]:
                unsafe.add(s["second"]["region_id"])
        if (
            s["ownership_status"] not in principal._SUPPORTED
            or "different_boundaries" in s["reasons"]
        ):
            contested.add(i)
    check(unsafe <= rows.keys(), "Unknown control dependency")
    stable = {i for i, rid in lines.items() if rid not in unsafe} - set(
        p["diagnostics"]["conflicting_native_ids"]
    )
    return unsafe, stable, stable - contested


def _grid(p, m, o, page, rows, unsafe):
    """An excluded participant cannot be used even as an opposing wall."""
    rules = o["local"]["rules"]
    check(verified_rules.analyze(m, p, page) == rules, "Changed grid observation")
    walls = [defaultdict(lambda: ([], [])) for _ in range(2)]
    for i, cell in enumerate(rules["regions"]):
        rid = cell["id"]
        if rid in unsafe:
            continue
        for j, side in enumerate(masks.SIDES):
            edge = cell["edges"][side]
            if edge["status"] not in page_controls._DRAWN:
                continue
            if "shared_wall" in edge["proof"]:
                peer = verified_rules._facing(p["regions"], i, j)
                if peer is None or p["regions"][peer]["id"] in unsafe:
                    continue
            x = rows[rid]["values"][masks.XY[j]]
            if x is None:
                continue
            # Use the same pixel-to-unit roundoff check as the original cell.
            layout_targets.side([edge], x)
            span = m["rules"]["regions"][i]["edges"][side]["span_px"]
            pair = walls[j % 2][edge["center_px"]]
            pair[int(j >= 2)].append((rid, *span))
    vertical, horizontal = map(page_controls._adjacent, walls)
    both = sorted(set(vertical).intersection(horizontal))
    if len(both) * 2 <= len(p["regions"]):
        return None
    return dict(source="majority_shared_grid", both=both, denominator=len(p["regions"]))


def _freight(p, m, o, page, data, rows, unsafe, clean, decision):
    source = o["local"]["columns"]["tables"]["freight"]
    rid = source["header_id"]
    check(source["status"] == "supported_groups" and rid in rows, "Missing freight header")
    if rid in unsafe or "freight" in p["pixel_audit"]["internal_header_rules"]:
        return None
    track_scope._positive("freight", p, m, source)
    header = rows[rid]["values"]
    if (
        header["semantic_role"] != "freight_charges"
        or header["region_kind"] != "freight_table"
        or header["static_chrome_kind"] not in (None, "freight_col_hdrs")
    ):
        return None
    proposed = [s for s in source["slots"] if s["used"] is True]
    kept = [i for i, t in enumerate(data["tables"]["freight"]) if t["values"]["used"] is True]
    # One column alone cannot distinguish a table from a standalone label.
    # Presence does not require every divider or exact column start.
    if len(kept) < 2 or kept != [s["k"] for s in proposed]:
        return None
    expected_slots = masks.table(source)
    check(
        all(data["tables"]["freight"][i] == expected_slots[i] for i in kept),
        "Changed local freight cells",
    )
    ids = {i for s in proposed for i in s["native_ids"]}
    cited = attribute_tables._freight_ids(p)
    if not ids.intersection(cited) or not (ids | cited) <= clean:
        return None
    owners = o["local"]["owners"]
    atoms = verified_columns._atoms(m, owners, page)
    check(
        owners["training_approved"] is owners["reuse_approved"] is False
        and all(i in atoms and verified_columns._stationery(atoms[i], owners, m, rid) for i in ids),
        "Unbound freight print",
    )
    if decision:
        claim = decision["tables"]["freight"]
        headers, bodies = attribute_tables._anchors(p, "freight")
        if not set(claim["line_ids"]) <= clean or attribute_tables._conflicts(
            p,
            "freight",
            headers,
            bodies,
            decision["tables"],
            {r["id"]: r for r in decision["regions"]},
            source,
        ):
            return None
    return dict(source="verified_freight_headers", region_id=rid, line_ids=sorted(ids), slots=kept)


def _identity(p, m, o, page, decision, clean):
    local = o["local"]
    check(principal.analyze(m, p, page, local) == local["principal"], "Detached local principal")
    identity = attribute_identity.analyze(p, m, o, decision, page)
    values = local["controls"]["controls"]
    facts = local["controls"]["evidence"]
    witnesses = {}
    for field in _IDENTITY:
        prior = local["principal"][field]
        if (
            (prior is None and values[field] is None)
            or field in identity["conflicts"]
            or (decision and decision[field] not in (None, p[field]))
        ):
            continue
        witness = local["principal"]["proof"][field] if prior is not None else facts[field]
        refs = attribute_identity._ids(p, field)
        ids = set(witness["line_ids"])
        if not ids or not ids <= refs <= clean:
            continue
        if decision:
            cited = decision["carrier_ids" if field == "carrier_tier" else "doc_ids"]
            if not set(cited) <= clean:
                continue
        # Never resolve multiple visible, incompatible titles by selecting one.
        if field == "doc_type" and any(
            label[0] != p[field] for label in page_controls._titles(m, p, page).values()
        ):
            continue
        witnesses[field] = dict(source=witness["source"], line_ids=sorted(ids))
    return witnesses


def _frame(data):
    # The four attributes are the only mutation between evidence and target.
    return sha(encode({k: v for k, v in data.items() if k != "conditioning"}))


def _observed(p, m, o, page, packet, data, decision, excluded, tracks, alternate, role):
    local = o["local"]
    frame = local["controls"]
    values = frame["controls"]
    if (
        role is None
        or o["scope"]["blocks"]
        or role != p["page_role"]
        or role != o["scope"]["page_role"]
        or role != values["page_role"]
        or m["targeted"] is not None
        or p["transport"] != "ocean"
        or not all(page_scope._cited(p, f) for f in ("transport", "page_role"))
    ):
        return {}
    grid = (
        values["form_style"] == "full_ruled"
        and not tracks
        and not alternate
        and not p["pixel_audit"]["internal_header_rules"]
        and (not decision or decision["form_style"] in (None, "full_ruled"))
    )
    freight = values["has_freight_table"] is True and "freight" not in tracks
    identity = (
        p["role"] == "F"
        and p["page_index"] == 0
        and any(local["principal"][f] is not None or values[f] is not None for f in _IDENTITY)
    )
    if not (grid or freight or identity):
        return {}
    check(
        page_controls.analyze(m, p, page, local["rules"], local["opens"], packet, local["columns"])
        == frame,
        "Changed local page evidence",
    )
    if frame["blocks"]:
        return {}
    rows = {rid: data["regions"][i] for i, rid in enumerate(data["region_order"])}
    unsafe, stable, clean = _dependencies(p, m, o, rows, excluded, alternate)
    scope_ids = attribute_identity._ids(p, "page_role") | attribute_identity._ids(p, "transport")
    if not scope_ids <= stable:
        return {}
    proof = {}
    if (
        grid
        and attribute_identity._ids(p, "form_style") <= clean
        and (
            not decision or (not decision["missing"] and unsafe.isdisjoint(decision["form_cells"]))
        )
    ):
        witness = _grid(p, m, o, page, rows, unsafe)
        if witness:
            proof["form_style"] = witness
    if freight:
        witness = _freight(p, m, o, page, data, rows, unsafe, clean, decision)
        if witness:
            proof["has_freight_table"] = witness
    if identity:
        facts = _identity(p, m, o, page, decision, clean)
        # Keep the source policy's coupled issuer/title veto on lost citations.
        veto = track_scope._controls(
            p,
            o,
            decision,
            tracks,
            {s["native_idx"] for s in m["semantic"]["spans"] if s["first"]["region_id"] in unsafe},
        )
        proof.update({k: v for k, v in facts.items() if k not in veto})
    return proof


def analyze(p, m, o, page, packet, data, decision, *, excluded, tracks, alternate):
    """Issue a replayable positive proof for the final isolated cell view.

    Inputs include the authenticated original observations and (if present)
    accepted blind attribute answer. The caller must enforce track_scope on
    the resulting payload and compare this proof against a fresh replay.
    """
    excluded, tracks = set(excluded), set(tracks)
    role = data["conditioning"]["values"]["page_role"]
    check(
        address(p["native_ref"]) == address(m) == address(o)
        and p["proposal_sha256"] == m["proposal_sha256"] == o["proposal_sha256"]
        and p["use"] == "bill"
        and p["split"] in ("train", "expansion")
        and p["stratum"] != "exposed"
        and p["training_approved"]
        is m["training_approved"]
        is o["training_approved"]
        is o["reuse_approved"]
        is False
        and o["annotation_lane"] == m["annotation_lane"] in ("development", "known_form")
        and excluded <= set(data["region_order"])
        and tracks <= data["tables"].keys()
        and all(not any(t["mask"].values()) for name in tracks for t in data["tables"][name])
        and (alternate is None or set(alternate["invalidations"]["tables"]) <= tracks)
        and all(data["conditioning"]["values"][f] is None for f in _FIELDS),
        "Detached local control source",
    )
    proof = _observed(p, m, o, page, packet, data, decision, excluded, tracks, alternate, role)
    if alternate:
        check(
            proof.keys().isdisjoint(alternate["invalidations"]["conditioning"]),
            "Reactivated alternate control",
        )
    value = dict(
        proposal_sha256=p["proposal_sha256"],
        role=role,
        values={f: p[f] if f in proof else None for f in _FIELDS},
        proof=proof,
        excluded=sorted(excluded),
        tracks=sorted(tracks),
        alternate_sha256=alternate["observation_sha256"] if alternate else None,
        frame_sha256=_frame(data) if proof else None,
        training_approved=False,
        reuse_approved=False,
    )
    return dict(value, proof_sha256=sha(encode(value)))


def expected(data, controls, excluded, tracks, role):
    """Require the evidence supplied by caller on read-back, otherwise role only."""
    base = dict(dict.fromkeys(masks.CONDITION), page_role=role)
    if controls is None:
        return base
    c = controls
    values = c["values"]
    proof = c["proof"]
    check(
        c["proof_sha256"] == sha(encode({k: v for k, v in c.items() if k != "proof_sha256"}))
        and c["role"] == role
        and c["excluded"] == sorted(excluded)
        and c["tracks"] == sorted(tracks)
        and c["training_approved"] is c["reuse_approved"] is False
        and c["frame_sha256"] == (_frame(data) if proof else None)
        and set(values) == set(_FIELDS)
        and proof.keys() == {k for k, v in values.items() if v is not None}
        and (role is not None or not proof)
        and (role == "cover_bl" or proof.keys().isdisjoint(_IDENTITY))
        and values["carrier_tier"] in (None, "large_carrier")
        and (
            values["form_style"] is None
            or (
                values["form_style"] == "full_ruled"
                and not tracks
                and c["alternate_sha256"] is None
            )
        )
        and (
            values["has_freight_table"] is None
            or (values["has_freight_table"] is True and "freight" not in tracks)
        ),
        "Unbound local control proof",
    )
    return dict(base, **values)


def apply(data, controls):
    """Populate only the approved four fields in an exclusively owned projection."""
    role = data["conditioning"]["values"]["page_role"]
    check(
        data["conditioning"]
        == masks.token(dict(dict.fromkeys(masks.CONDITION), page_role=role), masks.CONDITION),
        "Local controls already populated",
    )
    values = expected(data, controls, controls["excluded"], controls["tracks"], role)
    data["conditioning"] = masks.token(values, masks.CONDITION)
    return data
