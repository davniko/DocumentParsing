"""Post-read, private citations on paid bill pages. No target, text or approval.

Use analyze(inventory, proposals, pairs, docs=sealed_documents). Output is
indexed by original source and page. Record indices refer to the unchanged
page proposal, never a new inferred row. Native spans are Unicode [start,end).

Visibility is literal OCR evidence. A candidate also passes the independent
owner and ambiguity checks. A proposed mask additionally requires cited
ownership and compatible role or record evidence. All are for review only.
Terms can repeat the bill. A unit can reappear without its record continuing.
Missing literal evidence is unknown, never a negative.
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from itertools import groupby

from pydantic import TypeAdapter, ValidationError

from document_ocr.label_schemas import mpci_bill_of_lading
from scripts.r38_supervision import controls, documents, history, history_evidence
from scripts.r38_supervision.store import PARENT, address, check

from . import packet, packet_evidence, verified_packet_history

_ISO = TypeAdapter(mpci_bill_of_lading.ContainerIdentifier)


def modules():
    return [
        sys.modules[__name__],
        verified_packet_history,
        packet,
        packet_evidence,
        documents,
        controls,
        history,
        history_evidence,
        mpci_bill_of_lading,
    ]


def _origin(r):
    return r["source_sha256"], r["source_page_index"]


def _eligible(plan, proposals, pairs):
    selected = {}
    for k, p in proposals.items():
        a = plan.authority[k]
        if k not in plan.pages:
            check(
                a["limited_review_eligible"] and a["use"] in ("local", "fixed"), "Restricted page"
            )
            continue
        plan.guard(k)
        check(
            _origin(p) == k
            and p["split_binding"] == plan.corpus.groups[k]
            and p["native_ref"] == plan.corpus.db.pages[k]
            and a["annotation_eligible"] is True
            and a["use"] == "bill"
            and a["training_approved"] is a["transfer_approved"] is False
            and a["split"] in ("train", "expansion")
            and p["attempts"]
            and all(
                address(r["binding"]) == k
                and r["binding"]["selection"] == PARENT
                and r["binding"]["raster"] == p["raster_sha256"]
                and r["call_id"] > 0
                and r["status"] != "pending"
                and r["training_approved"] is False
                for r in p["attempts"]
            ),
            "Unbound or unpaid page",
        )
        selected[k] = p
    check(
        pairs.keys() == {k for k, p in selected.items() if "sequence_check" in p}, "Unbound pairs"
    )
    return selected


def _iso(value):
    # ISO 6346 is a ten-character body followed by one check digit.
    if len(value) != 11 or not value.isascii():
        return False
    try:
        _ISO.validate_python(value, strict=True)
    except ValidationError:
        return False
    return True


def _trie(claims):
    root = {}
    for value in claims:
        node = root
        for ch in value:
            node = node.setdefault(ch, {})
        node[None] = value
    return root


def _matches(text, trie):
    """Scan all exact historical literals and additional complete ISO tokens."""
    i = 0
    for word, chars in groupby(text, key=str.isalnum):
        token = "".join(chars)
        if word and _iso(token):
            yield token, i, i + len(token)
        i += len(token)
    for i, ch in enumerate(text):
        if i and text[i - 1].isalnum():
            continue
        node = trie.get(ch)
        j = i + 1
        while node:
            if None in node and (j == len(text) or not text[j].isalnum()):
                value = node[None]
                if not _iso(value):
                    yield value, i, j
            if j == len(text):
                break
            node = node.get(text[j])
            j += 1


def _scan(native, p, trie):
    entered = {}
    for r in p["regions"] or ():
        masks = r["ownership_confidence_mask"]
        for i in r["clerk_line_ids"]:
            if masks[str(i)] == "proposed":
                entered[i] = (0, len(native["ocr_lines"][i]["text"]))
        for piece in r["mixed_line_splits"]:
            i = piece["line_id"]
            if masks[str(i)] == "proposed":
                entered[i] = piece["clerk_span"]
    record = {i: j for j, r in enumerate(p["cargo_logical_records"] or ()) for i in r["line_ids"]}
    mentions = defaultdict(list)
    for line in native["ocr_lines"]:
        i = line["native_idx"]
        for value, lo, hi in _matches(line["text"], trie):
            inside = i in entered and entered[i][0] <= lo < hi <= entered[i][1]
            mentions[value].append(
                dict(native_idx=i, start=lo, end=hi, entered=inside, record_index=record.get(i))
            )
    return dict(mentions)


def _read(plan, selected, pairs, docs, trie):
    db = plan.corpus.db
    if docs is None:
        records = documents.assemble(db, plan.corpus.groups, selected)
    else:
        records = docs.values()
    members, mentions = {}, {}
    for doc in records:
        if doc["use"] != "bill" or not doc["n_proposals"]:
            continue
        keys = [_origin(m) for m in doc["pages"] if m["proposal_sha256"]]
        check(all(k in selected and k not in members for k in keys), "Unexpected packet page")
        raw = {k: db.get(k) for k in keys}
        result = packet.analyze(
            doc,
            [selected[k] for k in keys],
            [pairs[k] for k in keys if k in pairs],
            native_pages=raw,
        )
        complete = True
        for m in result["pages"]:
            k = _origin(m)
            if m["proposal_sha256"]:
                members[k] = dict(
                    m,
                    owner=tuple(doc["owner"]),
                    limits=result["restrictions"],
                    earlier_body_observed=complete,
                )
                mentions[k] = _scan(raw[k], selected[k], trie)
            elif m["role"] in ("F", "R"):
                complete = False
    check(members.keys() == selected.keys(), "Missing paid page")
    return members, mentions


def _bill_controls(members, mentions, hits, claims, totals):
    """Use only other covers and historical field paths to screen control trials.

    Then test against *all* wrong-owner riders. The final candidate gate also
    vetoes observed cross-owner occurrences on riders or terms.
    """
    riders = Counter(m["owner"] for m in members.values() if m["role"] == "R")
    total = sum(riders.values())
    bills = {}
    for text, fields in claims.items():
        for claim in fields:
            f = claim.owner
            if claim.kind != "bill":
                continue
            check(f not in bills, "Repeated bill path")
            bills[f] = (text, claim)
            if text not in mentions[f]:
                continue
            matched = Counter((members[k]["role"], members[k]["owner"] == f) for k in hits[text])
            for name in ("raw", "cover_exclusive"):
                if name == "cover_exclusive" and (len(fields) != 1 or matched["F", False]):
                    continue
                totals[name + "_covers"] += 1
                totals[name + "_assigned_rider_hits"] += matched["R", True]
                totals[name + "_other_rider_hits"] += matched["R", False]
                totals[name + "_other_rider_trials"] += total - riders[f]
                totals[name + "_terms_hits"] += matched["L", True] + matched["L", False]
    return bills


def _bill(k, members, mentions, bills, exclusive):
    m = members[k]
    f = m["owner"]
    reasons = []
    face, local = [], []
    claim = None
    if f not in bills:
        reasons.append("no_paid_face" if f not in members else "no_single_start_target")
    else:
        value, claim = bills[f]
        face = mentions[f].get(value, [])
        local = mentions[k].get(value, [])
        if not face or not local:
            reasons.append("missing_literal")
        if value not in exclusive:
            reasons.append("competing_owner_or_path")
        if not claim.supported:
            reasons.append("unsupported_historical_path")
        # A reference in another cell cannot overrule a bill field citation.
        # With multiple candidates (e.g. house and master), keep only visibility.
        for endpoint, spans in ((members[f], face), (m, local)):
            exact = {(s["native_idx"], s["start"], s["end"]) for s in spans}
            if any(
                (r["line_id"], *r["span"]) not in exact for r in endpoint["bill_field_citations"]
            ):
                reasons.append("different_bill_citation")
                break
    if m["role"] == "L":
        reasons.append("terms")
    if (
        m["identity_support"] == "conflict"
        or m["role_support"] == "conflict"
        or "competing_bill_values" in m["limits"]
        or "possible_copy" in m["reasons"]
        or "no_distinct_body_entry" in m["reasons"]
    ):
        reasons.append("packet_conflict")
    candidate = not reasons
    cited = (
        candidate
        and members[f]["role_support"] == "cited_face"
        and m["role_support"] in ("cited_face", "cited_rider")
        and any(s["entered"] for s in face)
        and any(s["entered"] for s in local)
    )
    return dict(
        visibility=bool(face and local),
        candidate=candidate,
        mask="proposed" if cited else "unresolved",
        reasons=reasons,
        face=face,
        page=local,
        version=claim.version if claim else None,
        path=claim.path if claim else None,
        historical_path_supported=bool(claim and claim.supported),
        packet_identity=m["identity_support"],
        packet_role=m["role_support"],
    )


def _rows(p, m, visible, claims, exclusive, bill, totals):
    """Test same-container vs swapped seal paths on this page, before masking.

    All detected ISO units count for row competition, even units missing from
    the previous target. The swapped controls use visible one-occurrence seals
    in *other* historical containers on the same bill and page.
    """
    units = defaultdict(set)
    seals = defaultdict(list)
    seals_by_record = defaultdict(list)
    equipment = {}
    for text, spans in visible.items():
        if _iso(text):
            for loc in spans:
                units[loc["record_index"]].add(text)
        if text not in exclusive or text not in claims:
            continue
        (claim,) = claims[text]
        if claim.owner != m["owner"]:
            continue
        if claim.kind == "equipment" and _iso(text):
            equipment[text] = claim
        elif claim.kind == "seal":
            for loc in spans:
                if loc["record_index"] is not None:
                    seals_by_record[loc["record_index"]].append((claim, len(spans)))
            if len(spans) == 1:
                seals[claim.unit].append((claim, spans[0]))
    n_seals = sum(map(len, seals.values()))
    rows = []
    for value, claim in equipment.items():
        own = seals.get(claim.unit, ())
        if not own or len(visible[value]) != 1:
            continue
        (loc,) = visible[value]
        j = loc["record_index"]
        row = p["cargo_logical_records"][j] if j is not None else None
        mask = p["masks"]["cargo_logical_records"][j] if row else None
        others = [n for c, n in seals_by_record[j] if c.unit != claim.unit]
        one = row is not None and len(units[j]) == 1
        totals["swapped_trials"] += n_seals - len(own)
        totals["swapped_same_record"] += others.count(1)
        totals["swapped_one_unit"] += others.count(1) if one else 0
        for seal, end in own:
            same = row is not None and end["record_index"] == j
            totals["same_unit_trials"] += 1
            totals["same_unit_same_record"] += int(same)
            totals["same_unit_one_unit"] += int(same and one)
            reasons = []
            if not same:
                reasons.append("no_shared_record")
            elif not one:
                reasons.append("multiple_units")
            if others:
                reasons.append("foreign_seal_in_record")
            if not (claim.supported and seal.supported):
                reasons.append("unsupported_historical_path")
            if not bill["candidate"]:
                reasons.append("unresolved_bill")
            if (
                loc["native_idx"] == end["native_idx"]
                and loc["start"] < end["end"]
                and end["start"] < loc["end"]
            ):
                reasons.append("overlapping_spans")
            candidate = not reasons
            proposed = (
                candidate
                and bill["mask"] == "proposed"
                and mask == "proposed"
                and loc["entered"]
                and end["entered"]
                and row["record_type"] == "container_row"
            )
            rows.append(
                dict(
                    visibility=True,
                    equipment=loc,
                    seal=end,
                    version=claim.version,
                    equipment_path=claim.path,
                    seal_path=seal.path,
                    unit_index=claim.unit,
                    record_index=j if same else None,
                    record_type=row["record_type"] if same else None,
                    record_mask=mask if same else None,
                    one_visible_unit=same and one,
                    candidate=candidate,
                    mask="proposed" if proposed else "unresolved",
                    reasons=reasons,
                )
            )
    return rows


def _later(pages, members, mentions, exclusive, totals):
    """First occurrence in the paid F/R OCR, not proof of first disclosure."""
    earlier = {}
    for key in sorted(pages, key=lambda k: (members[k]["owner"], members[k]["page_index"])):
        m = members[key]
        if m["role"] == "L":
            continue
        page = pages[key]
        rows = defaultdict(list)
        for i, row in enumerate(page["rows"]):
            loc = row["equipment"]
            rows[loc["native_idx"], loc["start"], loc["end"]].append(i)
        for value, spans in mentions[key].items():
            if not _iso(value):
                continue
            last = earlier.get((m["owner"], value))
            if last:
                prior = pages[last]
                candidate = (
                    value in exclusive
                    and prior["bill"]["candidate"]
                    and page["bill"]["candidate"]
                    and len(spans) == len(mentions[last][value]) == 1
                )
                page["repeats"].append(
                    dict(
                        visibility=True,
                        previous=list(last),
                        earlier_spans=mentions[last][value],
                        spans=spans,
                        candidate=candidate,
                        continuation_mask="unresolved",
                    )
                )
            elif m["role"] == "R" and m["earlier_body_observed"]:
                for loc in spans:
                    for i in rows[loc["native_idx"], loc["start"], loc["end"]]:
                        row = page["rows"][i]
                        if row["candidate"]:
                            page["additional_rows"].append(i)
            earlier[m["owner"], value] = key
        totals["repeat_unit_mentions"] += len(page["repeats"])
        totals["repeat_unit_candidates"] += sum(int(x["candidate"]) for x in page["repeats"])
        totals["riders_with_additional_rows"] += int(bool(page["additional_rows"]))
        totals["additional_records"] += len(
            {page["rows"][i]["record_index"] for i in page["additional_rows"]}
        )


def analyze(plan, proposals, pairs, *, docs=None):
    """Return original-page keyed private citations and aggregate controls.

    Call only on reconciled sealed extraction tables, including all paid bill
    pages for the snapshot. Cross-owner exclusivity is local to this snapshot.
    The optional document mapping avoids reassembling the same packet inventory.
    additional_rows indexes this page's rows, including multiple seals per unit.
    No output establishes absence, full record coverage or directional links.
    """
    selected = _eligible(plan, proposals, pairs)
    db = plan.corpus.db
    faces = {
        k: db.selected[k]["group_id"]
        for k, p in selected.items()
        if p["split"] == "train" and p["role"] == "F"
    }
    claims = verified_packet_history.load(faces)
    members, mentions = _read(plan, selected, pairs, docs, _trie(claims))
    hits = defaultdict(set)
    for k, index in mentions.items():
        for value in index:
            hits[value].add(k)
    exclusive = {
        v
        for v, keys in hits.items()
        if len(claims.get(v, ())) <= 1
        and len({members[k]["owner"] for k in keys} | {c.owner for c in claims.get(v, ())}) == 1
    }
    totals = Counter(pages=len(selected), paid_faces=0, riders=0, riders_with_paid_face=0)
    bills = _bill_controls(members, mentions, hits, claims, totals)
    pages = {}
    for k, p in selected.items():
        m = members[k]
        bill = _bill(k, members, mentions, bills, exclusive)
        rows = [] if m["role"] == "L" else _rows(p, m, mentions[k], claims, exclusive, bill, totals)
        pages[k] = dict(
            sha256=k[0],
            page_index=k[1],
            owner=list(m["owner"]),
            proposal_sha256=p["proposal_sha256"],
            role=m["role"],
            limits=m["limits"],
            earlier_body_observed=m["earlier_body_observed"],
            bill=bill,
            rows=rows,
            repeats=[],
            additional_rows=[],
            continuation_mask="unresolved",
            training_approved=False,
            reuse_approved=False,
            loss_mask=False,
        )
        totals["paid_faces"] += int(m["role"] == "F")
        if m["role"] == "R":
            totals["riders"] += 1
            totals["riders_with_paid_face"] += int(m["owner"] in selected)
            totals["rider_visible"] += int(bill["visibility"])
            totals["rider_candidate"] += int(bill["candidate"])
            totals["rider_proposed"] += int(bill["mask"] == "proposed")
            if bill["candidate"]:
                totals["rider_candidate_" + m["identity_support"]] += 1
                totals["rider_candidate_" + bill["version"]] += 1
        totals["row_candidates"] += sum(r["candidate"] for r in rows)
        totals["row_proposed"] += sum(r["mask"] == "proposed" for r in rows)
        totals["candidate_records"] += len({r["record_index"] for r in rows if r["candidate"]})
        totals["proposed_records"] += len(
            {r["record_index"] for r in rows if r["mask"] == "proposed"}
        )
    _later(pages, members, mentions, exclusive, totals)
    return pages, dict(totals)
