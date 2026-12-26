"""Establish only that a disputed sheet belongs to the later B/L layout domain.

Use after page_resolution abstains. Never assign a role, resolve an allegation
of cargo, approve a packet, or infer anything from missing fields. A qualifying
page can contribute independently measured local cells with *all* conditioning
masked. Other geometry, structure, source and ownership vetoes still apply.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from copy import deepcopy

from scripts.r38_supervision.store import check

from . import observations, page_resolution, page_scope, role_review

_RIDERS = page_resolution._RIDERS
_LATER = _RIDERS | {"legal_terms"}
_COPY = {"possible_copy", "no_distinct_body_entry"}
_ROLE = page_resolution._ROLE
_ALARM = page_resolution._ALARM


def modules():
    return [sys.modules[__name__], *page_resolution.modules()]


def _later(p, page):
    """Both observations affirm a later sheet. Neither can be a face or copy."""
    return (
        p["page_role"] in _LATER
        and page["pair_role"] in _LATER
        and page["relationship"]
        == ("other" if page["pair_role"] == "legal_terms" else "continuation")
        and not _COPY.intersection(page["reasons"])
        and page["identity_support"] == "bill_field_match"
        and page["pair_call_id"] is not None
        and page_resolution._reference(page)
    )


def _identity(p, page, link):
    """Separate the packet's role objection from actual competing identities.

    packet._role returns conflict for an L paired as a rider even when the
    two readers agree. verified_packet._bill folds this into packet_conflict.
    Preserve the reason. Test the same literal paths and entered citations
    only after excluding every other source of that compound objection.
    """
    bill = link["bill"]
    reasons = bill["reasons"]
    if "packet_conflict" not in reasons:
        return page_resolution._identity(p, page, bill)
    if (
        p["role"] != "L"
        or page["role_support"] != "conflict"
        or page["pair_role"] not in _RIDERS
        or page["identity_support"] != "bill_field_match"
        or "competing_bill_values" in link["limits"]
        or _COPY.intersection(page["reasons"])
        or reasons[-1] != "packet_conflict"
    ):
        return False
    return page_resolution._identity(p, page, dict(bill, reasons=reasons[:-1]))


def _sequence(s, packet, keys):
    """Verify every primary sheet through this one, never just first and last."""
    face = s.proposals[keys[0]]
    if not page_scope._cited(face, "page_role") or not page_scope._cited(face, "transport"):
        return None
    pages = packet["pages"][1 : len(keys)]
    if not all(_later(s.proposals[z], page) for z, page in zip(keys[1:], pages, strict=True)):
        return None
    native = [page_resolution._native(s, z) for z in keys]
    literals = set()
    for q, lines in zip(pages, native[1:], strict=True):
        ref = q["reference"]
        value = page_resolution._value(lines, ref["later"])
        check(
            value == page_resolution._value(native[0], ref["first"]),
            "Changed literal sheet reference",
        )
        literals.add(value)
    return native if len(literals) == 1 else None


def _disjoint(a, b):
    x, y, u, v = a
    i, j, r, s = b
    return min(u, r) <= max(x, i) or min(v, s) <= max(y, j)


def _material(p, page, m, o, prior, lines, ordinal):
    """Two distinct OCR observations outside numbering/reference evidence.

    A new printed clause witnesses a different sheet, never a new cargo fact.
    A rider also needs a changed entered span cited in the comparison.
    A repeated print cannot serve as that span.
    """
    denied = set(p["diagnostics"]["conflicting_native_ids"])
    denied.update(
        q["native_idx"] for q in m["typography"]["lines"] if q["pdf_status"] == "text_disagrees"
    )
    ref = page["reference"]["later"]["line_id"]
    if ref in denied or (p["role"] == "L" and ordinal in denied):
        return None
    for r in m["semantic"]["records"]:
        a, b = r["first"], r["second"]
        if b and (not a or a["record_type"] != b["record_type"]):
            denied.update(t["native_idx"] for t in r["spans"])
    owners = defaultdict(list)
    for t in o["local"]["owners"]["spans"]:
        owners[t["native_idx"]].append(t)
    if not owners[ref] or any(set(t["reasons"]) - {"no_fine_class"} for t in owners[ref]):
        return None
    old = [role_review._compact("".join(w[j].text for j in sorted(w))) for w in prior]
    fresh = {}
    for i, t in sorted(lines.items()):
        if (
            i == ordinal
            or i in denied
            or not t.proposed
            or t.role in {None, "page_number", "bl_number"}
            or t.kind not in {"clerk", "static"}
            or len(owners[i]) != 1
            or not any(c.isalpha() for c in t.text)
        ):
            continue
        (span,) = owners[i]
        if span["start"] != 0 or span["end"] != len(t.text):
            continue
        if span["kind"] == "unresolved":
            if span["reasons"] != ["no_fine_class"]:
                continue
        elif (
            span["reasons"]
            or not span["layout_supported"]
            or (t.kind == "clerk") != (span["kind"] == "entry")
        ):
            continue
        text = role_review._compact(t.text)
        if text and all(text not in source for source in old):
            fresh[i] = text

    if p["role"] == "R":
        repeated = {
            t["native_idx"]
            for t in m["variation"]["evidence"]
            if t["peer_group_counts"].keys()
            & {"repeated_print", "repeated_caption_candidate", "ocr_disagreement"}
        }
        cited = set(page["later_line_ids"]) & set(page["changed_entry_line_ids"] or ())
        cited.difference_update(repeated)
        first = [i for i in fresh if i in cited and lines[i].kind == "clerk"]
    else:
        first = list(fresh)
    for i in first:
        for j in fresh:
            if fresh[i] != fresh[j] and _disjoint(lines[i].box, lines[j].box):
                return [i, j]
    return None


def resolve(inputs, k, m, o, *, index):
    """Return a local-only, role-masked witness on sealed verified observations."""
    check(index.inputs is inputs, "Detached later sheet index")
    s = inputs.s
    stage = s.members[k]["role"]
    check(stage in {"R", "L"}, "Only later sheets may enter the local domain")
    p = page_resolution._permitted(s, k, stage)
    observations.join(o, k, m)
    packet = inputs.packets[p["pdf_id"]]
    issues = set(o["screen"]["blocks"]) | set(o["scope"]["blocks"])
    if not o["scope"]["page_role"]:
        issues.add("page_scope_unresolved")
    if (
        "page_role_evidence" not in issues
        or p["reader_errors"]
        or p["stratum"] == "exposed"
        or set(packet["restrictions"]) - {"disposition:boundary_review"}
        or set(o["scope"]["blocks"]) - _ROLE
        or _ALARM in issues
        or not p["page_index"]
        or p["transport"] != "ocean"
        or not page_scope._cited(p, "page_role")
        or not page_scope._cited(p, "transport")
        or not o["packet"]["earlier_body_observed"]
    ):
        return None
    page = packet["pages"][p["page_index"]]
    role = m["semantic"]["page_role"]
    check(
        page_scope.analyze(p, packet, o["packet"]) == o["scope"]
        and p["proposal_sha256"] == o["proposal_sha256"]
        and page["local_line_ids"] == p["reader_evidence"]["page_role"]["line_ids"]
        and role["first"] == p["page_role"]
        and m["semantic"]["refs"]["native_record_sha256"] == p["native_ref"]["record_sha256"],
        "Detached later sheet observation",
    )
    observed = {role["first"], page["pair_role"], role["second"]} - {None}
    if (
        not observed <= (_RIDERS if stage == "R" else _LATER)
        or role["status"] == "unresolved"
        or _ALARM in page["reasons"]
        or (stage == "L" and (p["cargo_logical_records"] or p["unresolved_record_line_ids"]))
        or not _later(p, page)
        or not _identity(p, page, o["packet"])
    ):
        return None
    keys = page_resolution._sequence(s, packet, k)
    if not keys or not (native := _sequence(s, packet, keys)):
        return None
    *prior, lines = native
    ordinals = [role_review._ordinal(s.proposals[z], w) for z, w in zip(keys, native, strict=True)]
    if stage == "L":
        if None in ordinals:
            return None
    elif page_resolution._rider(p, m, o, page, lines, s.proposals[keys[0]], prior):
        # A stronger function proof must be consumed separately.
        return None
    distinct = _material(p, page, m, o, prior, lines, ordinals[-1])
    if not distinct:
        return None
    return dict(
        sha256=k[0],
        page_index=k[1],
        proposal_sha256=p["proposal_sha256"],
        owner=list(keys[0]),
        annotation_lane=s.members[k]["annotation_lane"],
        stage=stage,
        local_role=p["page_role"],
        pair_role=page["pair_role"],
        cell_role=role["second"],
        pair_call_id=page["pair_call_id"],
        function="later_sheet",
        resolved_role=None,
        remove_blocks=sorted(issues & _ROLE),
        conflicts=sorted(observed),
        evidence=dict(
            bill=deepcopy(page["reference"]),
            identity_support=page["identity_support"],
            packet_reasons=list(o["packet"]["bill"]["reasons"]),
            distinct_lines=distinct,
            paired_entry=distinct[0] if stage == "R" else None,
            ordinals=ordinals,
            preceding=[
                dict(source=list(z), proposal_sha256=s.proposals[z]["proposal_sha256"])
                for z in keys[:-1]
            ],
        ),
        training_approved=False,
        transfer_approved=False,
        reuse_approved=False,
        loss_mask=False,
        identity_certified=False,
    )
