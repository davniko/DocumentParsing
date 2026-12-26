"""Identify a physical first sheet where a blind page role disagrees.

The only candidate is a reviewed maritime face called hybrid by the second
reader. A title, a common form, an OCR page counter, or an assigned slot on
its own is insufficient. Verify the entire original page range, including
ordinal and literal bill linkage, without accepting any later sheet's role
or cargo claims. Even on success the role, all conditioning, and all packet
permissions remain unavailable. Every other local restriction still applies.
"""

from __future__ import annotations

import io
import json
import sys
from collections import defaultdict
from functools import lru_cache

from scripts.r38_supervision import controls
from scripts.r38_supervision.store import (
    PARENT,
    SELECTION,
    address,
    check,
    encode,
    read_checked,
    sha,
)

from . import cardinality, observations, page_resolution, page_scope, role_review

_REQUIRED = cardinality.CORE | {"notify", "bl_number", "document_title", "issue_place_date"}
_PORTS = {"port_discharge", "port_loading"}
_BLOCK = "page_role_evidence"
_CONFLICT = ["cover_bl", "hybrid_rider"]
_NO_AUTHORITY = (
    "training_approved",
    "transfer_approved",
    "reuse_approved",
    "loss_mask",
    "identity_certified",
)


def modules():
    return [sys.modules[__name__], cardinality, controls, page_scope, page_resolution, role_review]


@lru_cache(maxsize=1)
def _sources(raw):
    """Index the verified immutable bytes, never a cached path or an owner guess."""
    found = set()
    eligible = set()
    for line in io.BytesIO(raw):
        row = json.loads(line)
        name, size = row["sha256"], row["pages"]
        check(name not in found and row["training_approved"] is False, "Unbound source range")
        found.add(name)
        if (
            row["starts"] == [dict(page_index=0, use="bill")]
            and not row["repeats"]
            and not row["reserved"]
            and not row["historical_removal"]
            and row["primary"] == [dict(page_index=j, use="bill") for j in range(size)]
        ):
            eligible.add((name, size))
    return frozenset(eligible)


def _complete(key, size):
    pin = json.loads(read_checked(SELECTION / "summary.json", PARENT))
    raw = read_checked(SELECTION / "sources.jsonl", pin["files"]["sources.jsonl"])
    return (key[0], size) in _sources(raw)


def _face(m, cells):
    """Use only the undisturbed primary cells supported by both reviewers."""
    ignored = set(cells["blocked_regions"]) | set(cells["unknown_slots"])
    roles = defaultdict(list)
    for r in m["semantic"]["regions"]:
        a, b = r["first"], r["second"]
        if (
            not b
            or r["region_id"] in ignored
            or b["instance"] != "primary"
            or b["peer"] is not None
        ):
            continue
        if all(
            r["fields"][f] == "matched_proposal" and a[f] is not None and a[f] == b[f]
            for f in ("semantic_role", "region_kind")
        ):
            roles[a["semantic_role"]].append(r["region_id"])
    valid = {
        role: ids[0] for role, ids in roles.items() if len(ids) == 1 and role in _REQUIRED | _PORTS
    }
    return valid if valid.keys() >= _REQUIRED and _PORTS & valid.keys() else None


def _counter(q, lines):
    """A second independent numbering system would make the ordinal ambiguous."""
    numbers = []
    for i, t in lines.items():
        w = t.text.upper().split()
        if (
            len(w) == 4
            and w[0] in {"PAGE", "SHEET"}
            and w[1].isdigit()
            and w[2] == "OF"
            and w[3].isdigit()
        ):
            numbers.append(i)
    if len(numbers) != 1:
        return None
    return role_review._ordinal(q, lines)


def _review(s, z):
    review = s.checks.get(z)
    if not review:
        return None
    check(
        address(review["binding"]) == z
        and review["binding"]["proposal_sha256"] == s.proposals[z]["proposal_sha256"]
        and review["training_approved"] is False,
        "Detached cell reading",
    )
    return review


def _opposed(s, z):
    """A later blind claim can contradict the first position, never prove it.

    A rejected comparison may have a separate derived judgment. Without the
    later measurement available here we cannot rule out a contrary reading.
    """
    review = _review(s, z)
    return review is not None and (
        not review["decisions"] or review["decisions"]["page_role"] in {"cover_bl", "other"}
    )


def _evidence(inputs, k, p, m, o, cells):
    """A positive document position, independent of the disputed page class."""
    s = inputs.s
    packet = inputs.packets[p["pdf_id"]]
    record = packet["pages"][0]
    member = s.members[k]
    role = m["semantic"]["page_role"]
    bill = o["packet"]["bill"]
    if (
        k[1] != 0
        or p["page_index"] != 0
        or p["n_pages"] < 2
        or member["owner"] != list(k)
        or p["transport"] != "ocean"
        or p["page_role"] != "cover_bl"
        or role["status"] != "disputed"
        or role["first"] != "cover_bl"
        or role["second"] != "hybrid_rider"
        or m["targeted"] is not None
        or cells["blockers"]
        or o["scope"]["blocks"]
        or o["scope"]["page_role"] != "cover_bl"
        or _BLOCK not in o["screen"]["blocks"]
        or {"mis_staged_page", "scope_or_transport", "entered_cargo_on_terms"}
        & set(o["screen"]["blocks"])
        or set(packet["restrictions"]) - {"disposition:boundary_review"}
        or record["pair_call_id"] is not None
        or record["role_support"] != "cited_face"
        or record["identity_support"] != "cover"
        or not page_scope._cited(p, "page_role")
        or not page_scope._cited(p, "transport")
        or not _complete(k, p["n_pages"])
    ):
        return None
    anchors = _face(m, cells)
    if not anchors:
        return None
    review = _review(s, k)
    checked = m["semantic"]["refs"]["review_sha256"]
    derived = m["comparison_derivation"]
    check(
        review
        and checked
        and (
            (
                derived is None
                and checked == sha(encode(review))
                and review["decisions"]
                and review["decisions"]["page_role"] == role["second"]
            )
            or (
                derived
                and derived["reason"] == "same_whole_line_abstained_twice"
                and derived["original_review_sha256"] == sha(encode(review))
                and derived["training_approved"] is False
                and not review["decisions"]
            )
        ),
        "Detached disputed blind reading",
    )
    if p["split"] == "train":
        if bill["reasons"] or not bill["historical_path_supported"] or not bill["visibility"]:
            return None
    elif bill["reasons"] != ["no_single_start_target"]:
        return None
    entries = []
    value = initial = None
    for j, sheet in enumerate(packet["pages"]):
        z = (k[0], j)
        if (
            (sheet["source_sha256"], sheet["source_page_index"]) != z
            or sheet["artwork"] != "primary"
            or sheet["role"] not in (("R", "L") if j else ("F",))
            or z not in s.proposals
        ):
            return None
        q = page_resolution._permitted(s, z, sheet["role"])
        a = s.members[z]
        check(
            q["page_index"] == a["logical_index"] == sheet["page_index"] == j
            and q["n_pages"] == p["n_pages"]
            and q["pdf_id"] == a["pdf_id"] == p["pdf_id"]
            and q["proposal_sha256"] == sheet["proposal_sha256"]
            and q["proposal_sha256"]
            == sha(encode({name: v for name, v in q.items() if name != "proposal_sha256"}))
            and all(
                a[name] == member[name]
                for name in (
                    "owner",
                    "split",
                    "split_group_id",
                    "isolation_group_id",
                    "annotation_lane",
                )
            ),
            "Detached numbered sheet",
        )
        if (
            not a["complete_primary_sequence"]
            or a["source_concerns"]
            or q["reader_errors"]
            or q["stratum"] == "exposed"
            or q["transport"] != "ocean"
            or sheet["incomplete_bill_field"] is not False
            or len(sheet["bill_field_citations"]) != 1
        ):
            return None
        if j and (
            q["page_role"] in {"cover_bl", "other"}
            or sheet["pair_role"] in {"cover_bl", "other"}
            or sheet["relationship"] != "continuation"
            or sheet["pair_call_id"] is None
            or _opposed(s, z)
            or {"possible_copy", "no_distinct_body_entry", "different_shipment_claim"}
            & set(sheet["reasons"])
            or sheet["identity_support"] != "bill_field_match"
            or not page_resolution._reference(sheet)
        ):
            return None
        lines = page_resolution._native(s, z)
        counter = _counter(q, lines)
        (ref,) = sheet["bill_field_citations"]
        if not j and ref["region_id"] != anchors["bl_number"]:
            return None
        if counter is None or {counter, ref["line_id"]} & set(
            q["diagnostics"]["conflicting_native_ids"]
        ):
            return None
        literal = page_resolution._value(lines, ref)
        if not j:
            value, initial = literal, ref
            if p["split"] == "train" and not all(
                any(
                    x["entered"]
                    and x["native_idx"] == ref["line_id"]
                    and [x["start"], x["end"]] == ref["span"]
                    for x in bill[where]
                )
                for where in ("face", "page")
            ):
                return None
        elif literal != value or not all(
            all(r[h] == sheet["reference"][name][h] for h in ("line_id", "span"))
            for name, r in (("first", initial), ("later", ref))
        ):
            return None
        entries.append(
            dict(
                page_index=j,
                ordinal=counter,
                bill_line=ref["line_id"],
                bill_region=ref["region_id"],
                span=list(ref["span"]),
                native_sha256=q["native_ref"]["record_sha256"],
                proposal_sha256=q["proposal_sha256"],
                pair_call_id=sheet["pair_call_id"],
            )
        )
    ordinal = entries[0]["ordinal"]
    fields = entries[0]["bill_line"]
    pdf = {t["native_idx"]: t["pdf_status"] for t in m["typography"]["lines"]}
    owners = defaultdict(list)
    for t in o["local"]["owners"]["spans"]:
        owners[t["native_idx"]].append(t)
    if (
        "text_disagrees" in (pdf[ordinal], pdf[fields])
        or not owners[fields]
        or any(t["reasons"] for t in owners[fields])
        or any(
            set(t["reasons"]) - {"dynamic_unconfirmed", "unresolved_reader"}
            for t in owners[ordinal]
        )
        or not any(
            t["kind"] == "entry"
            and t["layout_supported"]
            and t["region_id"] == anchors["bl_number"]
            and [t["start"], t["end"]] == initial["span"]
            for t in owners[fields]
        )
    ):
        return None
    counter = owners[ordinal]
    if pdf[ordinal] != "exact_sequence" and not (
        len(counter) == 1 and counter[0]["kind"] == "counter" and not counter[0]["reasons"]
    ):
        return None
    return dict(
        selection=PARENT,
        review_sha256=checked,
        sequence=entries,
        face=anchors,
        counter_pdf=pdf[ordinal],
    )


def resolve(inputs, k, m, o, *, cells):
    """Consider only physical page zero in an authenticated, authorized bill."""
    check(inputs.s.members[k]["role"] == "F", "First-sheet evidence on a later page")
    p = page_resolution._permitted(inputs.s, k, "F")
    observations.join(o, k, m)
    if p["reader_errors"] or p["stratum"] == "exposed":
        return None
    packet = inputs.packets[p["pdf_id"]]
    check(
        page_scope.analyze(p, packet, o["packet"]) == o["scope"]
        and p["proposal_sha256"] == o["proposal_sha256"]
        and m["semantic"]["refs"]["native_record_sha256"] == p["native_ref"]["record_sha256"]
        and m["training_approved"]
        is cells["training_approved"]
        is cells["reuse_approved"]
        is False,
        "Unbound first-sheet observation",
    )
    evidence = _evidence(inputs, k, p, m, o, cells)
    if not evidence:
        return None
    return dict(
        sha256=k[0],
        page_index=k[1],
        proposal_sha256=p["proposal_sha256"],
        owner=list(k),
        annotation_lane=o["annotation_lane"],
        stage="F",
        local_role=p["page_role"],
        pair_role=None,
        cell_role=m["semantic"]["page_role"]["second"],
        pair_call_id=None,
        function="numbered_first",
        resolved_role=None,
        remove_blocks=[_BLOCK],
        conflicts=list(_CONFLICT),
        evidence=evidence,
        **dict.fromkeys(_NO_AUTHORITY, False),
    )


def validate(inputs, k, m, o, cells, proof):
    """Independently replay positive citations from raw lines and field locations.

    The writer uses region ownership and exact proposed ordinals. Here compare
    raw native slices with the packet's actual field claims and every stored
    citation. No published context, sample value or reader rationale is needed.
    """
    s = inputs.s
    p = s.proposals[k]
    packet = inputs.packets[p["pdf_id"]]
    rows = packet["pages"]
    evidence = proof["evidence"]
    tokens = evidence["sequence"]
    n = len(rows)
    check(
        proof["stage"] == p["role"] == "F"
        and k == (proof["sha256"], proof["page_index"])
        and proof["owner"] == list(k)
        and k[1] == p["page_index"] == 0
        and proof["proposal_sha256"] == p["proposal_sha256"] == o["proposal_sha256"]
        and proof["annotation_lane"] == o["annotation_lane"] == s.members[k]["annotation_lane"]
        and proof["function"] == "numbered_first"
        and proof["resolved_role"] is proof["pair_role"] is proof["pair_call_id"] is None
        and proof["remove_blocks"] == ["page_role_evidence"]
        and proof["conflicts"] == ["cover_bl", "hybrid_rider"]
        and proof["local_role"] == p["page_role"] == o["scope"]["page_role"] == "cover_bl"
        and proof["cell_role"] == m["semantic"]["page_role"]["second"] == "hybrid_rider"
        and m["semantic"]["page_role"]["status"] == "disputed"
        and m["semantic"]["page_role"]["first"] == "cover_bl"
        and "page_role_evidence" in o["screen"]["blocks"]
        and {"mis_staged_page", "scope_or_transport", "entered_cargo_on_terms"}.isdisjoint(
            o["screen"]["blocks"]
        )
        and not o["scope"]["blocks"]
        and not cells["blockers"]
        and all(proof[field] is False for field in _NO_AUTHORITY)
        and evidence["selection"] == PARENT
        and evidence["review_sha256"] == m["semantic"]["refs"]["review_sha256"]
        and n == len(tokens) == p["n_pages"]
        and n >= 2
        and _complete(k, n)
        and not set(packet["restrictions"]) - {"disposition:boundary_review"},
        "Unauthorised first-sheet claim",
    )
    by_id = {r["region_id"]: r for r in m["semantic"]["regions"]}
    source = {r["id"]: r for r in p["regions"]}
    anchors = evidence["face"]
    check(
        _REQUIRED <= anchors.keys() <= _REQUIRED | _PORTS
        and anchors.keys() & _PORTS
        and set(anchors.values()) <= by_id.keys()
        and set(anchors.values()).isdisjoint(cells["blocked_regions"])
        and set(anchors.values()).isdisjoint(cells["unknown_slots"]),
        "Missing physical face witness",
    )
    for role, name in anchors.items():
        witness = by_id[name]
        other = witness["second"]
        check(
            other
            and other["instance"] == "primary"
            and other["peer"] is None
            and witness["fields"]["semantic_role"]
            == witness["fields"]["region_kind"]
            == "matched_proposal"
            and source[name]["semantic_role"] == other["semantic_role"] == role
            and source[name]["region_kind"] == other["region_kind"] is not None,
            "Unsupported face cell",
        )
    seen = set()
    for j, (token, page) in enumerate(zip(tokens, rows, strict=True)):
        z = (k[0], j)
        raw = s.ev.corpus.page(z)
        member = s.members[z]
        q = page_resolution._permitted(s, z, page["role"])
        check(
            page["artwork"] == "primary"
            and (page["source_sha256"], page["source_page_index"]) == z
            and (raw["source_sha256"], raw["source_page_index"]) == z
            and raw["page_index"] == q["page_index"] == token["page_index"] == j
            and raw["n_pages"] == n
            and member["owner"] == list(k)
            and member["split"] == p["split"]
            and member["split_group_id"] == s.members[k]["split_group_id"]
            and member["isolation_group_id"] == s.members[k]["isolation_group_id"]
            and member["annotation_lane"] == o["annotation_lane"]
            and member["complete_primary_sequence"]
            and not member["source_concerns"]
            and controls._raw_hash(raw)
            == token["native_sha256"]
            == q["native_ref"]["record_sha256"]
            and token["proposal_sha256"] == q["proposal_sha256"] == page["proposal_sha256"]
            and token["pair_call_id"] == page["pair_call_id"]
            and q["transport"] == "ocean"
            and not q["reader_errors"]
            and q["stratum"] != "exposed",
            "Detached first-sheet sequence",
        )
        lines = raw["ocr_lines"]
        wanted = [str(j + 1), "OF", str(n)]
        numeric = []
        for line in lines:
            words = line["text"].upper().split()
            if (
                len(words) == 4
                and words[0] in ("PAGE", "SHEET")
                and words[2] == "OF"
                and words[1].isdigit()
                and words[3].isdigit()
            ):
                numeric.append((line["native_idx"], words[1:]))
        line_id = token["bill_line"]
        a, b = token["span"]
        text = lines[line_id]["text"]
        check(
            numeric == [(token["ordinal"], wanted)]
            and page["bill_field_citations"]
            == [dict(region_id=token["bill_region"], line_id=line_id, span=[a, b])]
            and any(
                r["id"] == token["bill_region"]
                and r["semantic_role"] == "bl_number"
                and line_id in r["clerk_line_ids"] + r["mixed_line_ids"]
                and r["ownership_confidence_mask"][str(line_id)] == "proposed"
                for r in q["regions"]
            )
            and (j or token["bill_region"] == anchors["bl_number"])
            and lines[line_id]["native_idx"] == line_id
            and 0 <= a < b <= len(text)
            and not page["incomplete_bill_field"],
            "Unsupported numbering or bill field",
        )
        seen.add(text[a:b])
        if j:
            ref = page["reference"]
            check(
                page["same_shipment"] is True
                and page["identity_support"] == "bill_field_match"
                and page["relationship"] == "continuation"
                and page["pair_call_id"] is not None
                and q["page_role"] not in {"other", "cover_bl"}
                and page["pair_role"] not in {"other", "cover_bl"}
                and not _opposed(s, z)
                and {
                    "possible_copy",
                    "no_distinct_body_entry",
                    "different_shipment_claim",
                }.isdisjoint(page["reasons"])
                and ref
                and ref["kind"] == "bill"
                and all(
                    ref[side]["line_id"] == item["bill_line"]
                    and ref[side]["span"] == item["span"]
                    and ref[side]["full_entry"]
                    and ref[side]["entered"]
                    and ref[side]["semantic_role"] == "bl_number"
                    and item["bill_line"] in page[side + "_line_ids"]
                    for side, item in (("first", tokens[0]), ("later", token))
                ),
                "Missing literal first-sheet link",
            )
    check(len(seen) == 1, "Multiple first-sheet reference values")
    face = tokens[0]
    bill = o["packet"]["bill"]
    field, ordinal = face["bill_line"], face["ordinal"]
    pdf = {t["native_idx"]: t["pdf_status"] for t in m["typography"]["lines"]}
    spans = o["local"]["owners"]["spans"]
    numbers = [t for t in spans if t["native_idx"] == ordinal]
    check(
        evidence["counter_pdf"] == pdf[ordinal]
        and "text_disagrees" not in (pdf[ordinal], pdf[field])
        and all(set(t["reasons"]) <= {"dynamic_unconfirmed", "unresolved_reader"} for t in numbers)
        and (
            pdf[ordinal] == "exact_sequence"
            or (len(numbers) == 1 and numbers[0]["kind"] == "counter" and not numbers[0]["reasons"])
        )
        and all(not t["reasons"] for t in spans if t["native_idx"] == field)
        and any(
            t["native_idx"] == field
            and t["kind"] == "entry"
            and t["layout_supported"]
            and [t["start"], t["end"]] == face["span"]
            and t["region_id"] == anchors["bl_number"]
            for t in spans
        ),
        "Uncorroborated ordinal or bill entry",
    )
    if p["split"] == "train":
        check(
            not bill["reasons"]
            and bill["visibility"]
            and bill["historical_path_supported"]
            and all(
                any(
                    t["entered"]
                    and t["native_idx"] == field
                    and [t["start"], t["end"]] == face["span"]
                    for t in bill[name]
                )
                for name in ("face", "page")
            ),
            "Conflicting historical reference",
        )
    else:
        check(bill["reasons"] == ["no_single_start_target"], "Competing first-sheet references")
