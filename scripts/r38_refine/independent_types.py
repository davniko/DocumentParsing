"""Recover independently observed role and kind for isolated ML coordinates.

The two original readers must *already* supply both fields. An exact native
title can corroborate that reading, never choose a role or infer a visual
kind. The optional attribute reader sees neither field. Its evidence can
veto the pair but does not vote for a type.

The caller supplies the authenticated local parent and the reproducible
independent_boxes result. No other page, reusable print, training approval,
or negative claim is produced or consumed.
"""

from __future__ import annotations

import sys
from collections import defaultdict

from scripts.r38_supervision.store import address, check

from . import (
    anchor_roles,
    attribute_chrome,
    attribute_targets,
    cardinality,
    layout_targets,
    local_certificate,
    masks,
)

_TYPES = ("semantic_role", "region_kind")
# A constituent title can also head a joint vessel/voyage or issue-place/date
# field. This reading makes no inference about the meaning of entered strings.
_JOINT = {"vessel_only", "voyage_only", "place_of_issue", "date_of_issue"}
_TABLES = {"cargo_header", "cargo_canvas", "container_band", "freight_table"}


def modules():
    return [
        sys.modules[__name__],
        anchor_roles,
        attribute_chrome,
        attribute_targets,
        cardinality,
        layout_targets,
        local_certificate,
        masks,
    ]


def _prior(i, r, q, o, row):
    local, gate = o["local"], o["screen"]
    box = gate["boxes"][r["id"]]
    card = gate["cardinality"]
    anchor = row["role_anchor"]["regions"][i]
    # Replay the ordinary pre-erasure projection and its independent reader.
    values = layout_targets.cell(i, r, box, q, local, card, anchor)["values"]
    local_certificate._cell(i, r, q, local, card, anchor, values, ())
    return values


def _reading(r, q, prior):
    reasons = set()
    b = q["second"]
    if not b or any(
        not r[field]
        or not (r[field] == b[field] == prior[field])
        or q["fields"][field] != "matched_proposal"
        for field in _TYPES
    ):
        reasons.add("unconfirmed_type")
    if (
        q["canonical_mask"] != "proposed"
        or not b
        or b["instance"] != "primary"
        or b["peer"] is not None
        or q["first_same_role"]
        or q["second_same_role"]
    ):
        reasons.add("uncertain_instance")
    if q["status"] != "matched_proposal" or q["reasons"] or r["orientation"] != "horizontal":
        reasons.add("unresolved_cell")
    if r["semantic_role"] in cardinality.ANCHORS or r["region_kind"] in _TABLES:
        reasons.add("table_actor")
    if r["semantic_role"] in _JOINT:
        reasons.add("possible_combined_field")
    return reasons


def _ink(r, spans, atoms, lines):
    """The entire caption must be fixed in both readings and local ink evidence."""
    rid = r["id"]
    if len(r["static_line_ids"]) != 1 or r["mixed_line_ids"] or r["unresolved_line_ids"]:
        return {"no_single_caption"}
    native = r["static_line_ids"][0]
    expected = {i: "entry" for i in r["clerk_line_ids"]}
    expected[native] = "fixed"
    reasons = set()
    if any(
        not t["second"]
        or t["placement_status"] != "matched_proposal"
        or t["ownership_status"] != "matched_proposal"
        or t["reasons"]
        or t["first"]["region_id"] != rid
        or t["second"]["region_id"] != rid
        or t["first"]["kind"] != expected.get(t["native_idx"])
        or t["second"]["kind"] != expected.get(t["native_idx"])
        for t in spans
    ):
        reasons.add("contested_assignment")
    if any(
        not t["layout_supported"] or t["reasons"] or t["kind"] != expected.get(t["native_idx"])
        for t in atoms
    ):
        reasons.add("unreliable_ink")
    for parts in (spans, atoms):
        ranges = defaultdict(list)
        for t in parts:
            ranges[t["native_idx"]].append((t["start"], t["end"]))
        check(ranges.keys() == expected.keys(), "Unbound typed intervals")
        for idx, intervals in ranges.items():
            text = lines[idx]["text"]
            end = 0
            for a, b in intervals:
                check(
                    end <= a < b <= len(text) and not text[end:a].strip(), "Incomplete typed line"
                )
                end = b
            check(not text[end:].strip(), "Missing typed suffix")
    return reasons


def _veto(r, answer, title):
    if (
        answer["basis"] not in ("mixed", "fixed")
        or title not in answer["line_ids"]
        or answer["static_chrome_kind"] not in (None, "caption_only")
        or attribute_chrome._conflicts(r, answer)
    ):
        return "contrary_attribute"
    return None


def analyze(p, m, o, row, data, proof, review, page, *, independent):
    """Return accepted type pairs and disjoint, per-cell refusal reasons."""
    if not independent:
        return {}, {}
    check(
        proof
        and not m["targeted"]
        and not {"function", "maritime"}.intersection(proof)
        and "localized_objections" not in proof["cells"]
        and address(row) == address(p["native_ref"]) == address(m) == address(o)
        and address(row) == (page["source_sha256"], page["source_page_index"])
        and row["proposal_sha256"]
        == p["proposal_sha256"]
        == m["proposal_sha256"]
        == o["proposal_sha256"]
        and row["review_call_id"] == m["semantic"]["refs"]["call_id"]
        and row["attribute_call_id"] == (review["call_id"] if review else None)
        and not row["annotation_holds"]
        and row["annotation_lane"] in ("known_form", "development")
        and p["role"] == row["role"] in ("F", "R")
        and p["stratum"] != "exposed"
        and row["training_approved"] is row["transfer_approved"] is False
        and independent.keys() <= set(proof["erased"]),
        "Detached typed allocation",
    )
    decision, blocks, _ = attribute_targets.decide(p, o, review)
    lines = page["ocr_lines"]
    titles = defaultdict(list)
    for idx, line in enumerate(lines):
        role = anchor_roles._TITLES.get(anchor_roles._fold(line["text"]))
        if role:
            titles[role].append(idx)
    typed = {
        t["native_idx"] for t in m["typography"]["lines"] if t["pdf_status"] == "text_disagrees"
    }
    spans = defaultdict(list)
    atoms = defaultdict(list)
    for span in m["semantic"]["spans"]:
        spans[span["first"]["region_id"]].append(span)
    for atom in o["local"]["owners"]["spans"]:
        atoms[atom["region_id"]].append(atom)
    index = {r["id"]: i for i, r in enumerate(p["regions"])}
    slots = {key: data["regions"][i] for i, key in enumerate(data["region_order"])}
    accepted, veto = {}, {}
    for rid, event in independent.items():
        i = index[rid]
        r = p["regions"][i]
        q = m["semantic"]["regions"][i]
        native = sorted(int(v) for v in r["ownership_confidence_mask"])
        check(
            event["source"] == "independent_geometry"
            and event["evidence"]["native_ids"] == native
            and event["coordinates"] == dict(zip(masks.XY, r["box_norm_canonical"], strict=True))
            and not any(slots[rid]["mask"].values())
            and all(v is None for v in slots[rid]["values"].values()),
            "Detached independent type",
        )
        prior = _prior(i, r, q, o, row)
        issues = _reading(r, q, prior)
        # A recovered extent does not supersede an earlier type dispute.
        history = o.get("cell_history")
        if history and not set(_TYPES).isdisjoint(history["withheld_fields"].get(rid, ())):
            issues.add("prior_type_veto")
        issues.update(_ink(r, spans[rid], atoms[rid], lines))
        if m["semantic"]["page_role"]["status"] != "matched_proposal":
            issues.add("page_scope")
        if not r["static_line_ids"] or titles.get(r["semantic_role"]) != r["static_line_ids"]:
            issues.add("absent_or_ambiguous_title")
        if typed.intersection(r["static_line_ids"]):
            issues.add("pdf_disagreement")
        if review and (not decision or blocks or decision["missing"] != []):
            issues.add("attribute_inventory")
        if decision and len(r["static_line_ids"]) == 1:
            objection = _veto(r, decision["regions"][i], r["static_line_ids"][0])
            if objection:
                issues.add(objection)
        if issues:
            veto[rid] = sorted(issues)
            continue
        accepted[rid] = dict(
            semantic_role=prior["semantic_role"],
            region_kind=prior["region_kind"],
            source="paired_role_kind",
            reason="matched_native_title",
            evidence=dict(
                region_index=i,
                title_native_id=r["static_line_ids"][0],
                native_ids=native,
                attribute_basis=decision["regions"][i]["basis"] if decision else None,
            ),
        )
    return accepted, veto
