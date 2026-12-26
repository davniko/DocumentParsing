"""Shortlist *disputes* for blind cell review on verified audit inputs.

The paired reader compares actual sheets. It can identify a continuation when
a single-sheet read rediscovers the cover, but repeats, generic captions and
changed values alone cannot settle page function. Require native evidence as
well. Preserve contrary readings and every pre-existing restriction.

Private results contain addresses and line numbers. Never supply these clues
to the reader. Nothing here changes a role, loss mask, hold or approval.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

from scripts.r38_supervision.store import address, check

from . import page_scope, screen, verified_packet

_PARTIES = {"shipper", "consignee", "notify"}
_LEGAL = {"legal_col_1", "legal_col_2"}
_BODY = {"cargo_canvas", "container_schedule_band"}
_ROLE = {"page_role_evidence", "mis_staged_page", "entered_cargo_on_terms"}


@dataclass(frozen=True)
class _Line:
    text: str
    role: str | None
    kind: str
    box: tuple
    center: tuple
    proposed: bool


def _lines(p, native):
    """Preserve exact native identity. Coordinates serve two different tests."""
    w, h = native["deskew_wh"]
    lines = {}
    for r in p["regions"]:
        for kind in ("static", "clerk", "mixed", "unresolved"):
            for i in r[kind + "_line_ids"]:
                line = native["ocr_lines"][i]
                check(i == line["native_idx"] and i not in lines, "Detached role witness")
                a, b, x, y = line["box_deskewed"]
                lines[i] = _Line(
                    line["text"],
                    r["semantic_role"],
                    kind,
                    tuple(line["box_raw"]),
                    ((a + x) / (2 * w), (b + y) / (2 * h)),
                    r["ownership_confidence_mask"].get(str(i)) == "proposed",
                )
    check(
        lines.keys() == {r["native_idx"] for r in native["ocr_lines"] if r["text"].strip()},
        "Incomplete role witness",
    )
    return lines


def _ordinal(p, lines):
    """A complete, isolated, correct ordinal, never a substring or OCR repair."""
    ids = []
    for i, line in lines.items():
        parts = line.text.upper().split()
        if (
            parts
            and parts[0] in {"SHEET", "PAGE"}
            and parts[1:] == [str(p["page_index"] + 1), "OF", str(p["n_pages"])]
        ):
            ids.append(i)
    return ids[0] if len(ids) == 1 else None


def _legal(p, lines, face, first, peers):
    """Account for every nonblank line, even outside the alleged cargo area."""
    if p["cargo_logical_records"] or p["unresolved_record_line_ids"]:
        return None
    counter = _ordinal(p, lines)
    initial = _ordinal(face, first)
    if counter is None or initial is None:
        return None
    # One-to-one repeat of the same role and class. Do not equate merged
    # spans, unknown ownership, or a duplicate line with a verified repeat.
    indexed = defaultdict(list)
    for j, line in first.items():
        if line.proposed and j != initial:
            indexed[line.text, line.role, line.kind].append(j)
    repeats, static, columns = [], [], set()
    for i, line in sorted(lines.items()):
        if i == counter:
            continue
        if not line.proposed or not line.role or line.kind not in {"static", "clerk"}:
            return None
        if line.role in _LEGAL:
            support = peers.get((line.text, line.role), {})
            if line.kind != "static" or not support:
                return None
            columns.add(line.role)
            static.append(dict(line=i, groups=len(support), witness=min(support.values())))
        else:
            match = indexed.pop((line.text, line.role, line.kind), [])
            if len(match) != 1 or (line.role in _BODY and line.kind == "clerk"):
                return None
            repeats.append([i, match[0]])
    if columns == _LEGAL:
        return dict(ordinal=[counter, initial], repeated=repeats, printed_columns=static)
    return None


def _hybrid(lines, first):
    """Same full face in the same raster frame, including entered anchors."""
    unique = Counter(x.text for x in lines.values())
    counts = Counter(x.text for x in first.values())
    prior = {x.text: i for i, x in first.items() if counts[x.text] == 1}
    pairs = []
    roles = defaultdict(set)
    for i, line in sorted(lines.items()):
        if unique[line.text] != 1 or line.text not in prior or not line.proposed:
            continue
        j = prior[line.text]
        old = first[j]
        if (
            old.proposed
            and line.role
            and line.kind in {"clerk", "static"}
            and (line.role, line.kind, line.box) == (old.role, old.kind, old.box)
        ):
            pairs.append([i, j])
            roles[line.kind].add(line.role)
    if (
        _PARTIES | {"signature"} <= roles["static"]
        and {"port_loading", "port_discharge"} & roles["static"]
        and _PARTIES & roles["clerk"]
        and {"vessel_voyage", "vessel_only", "voyage_only"} & roles["clerk"]
    ):
        return dict(identical_anchors=pairs)
    return None


def _inside(point, box):
    a, b, x, y = box
    return a < point[0] < x and b < point[1] < y


def _schedule(p, lines, face, entered):
    """Require actual new cargo in space previously devoted to party cells."""
    if _PARTIES & {r["semantic_role"] for r in p["regions"]}:
        return None
    boxes = defaultdict(list)
    for r in face["regions"]:
        boxes[r["semantic_role"]].append(r["box_norm_canonical"])
    if any(len(boxes[role]) != 1 for role in _PARTIES):
        return None
    displaced = {}
    for role in ("consignee", "notify"):
        box = boxes[role][0]
        a, b, x, y = box
        canvas = [
            r["box_norm_canonical"]
            for r in p["regions"]
            if r["semantic_role"] in _BODY
            and _inside(((a + x) / 2, (b + y) / 2), r["box_norm_canonical"])
        ]
        if len(canvas) != 1:
            return None
        displaced[role] = sorted(
            i
            for i in entered
            if _inside(lines[i].center, box) and _inside(lines[i].center, canvas[0])
        )
        if not displaced[role]:
            return None
    if set.intersection(*map(set, displaced.values())):
        return None
    return dict(displaced=displaced)


def _compact(text):
    return "".join(c for c in text.upper() if c.isalnum())


def _rider(p, lines, face, first, page, prior):
    # Packet's changed IDs are exact against earlier entered lines. Also
    # veto line-wrap and punctuation variants anywhere in earlier OCR.
    fresh = set()
    for i in page["changed_entry_line_ids"] or ():
        line = lines[i]
        value = _compact(line.text)
        if (
            line.role in _BODY
            and line.kind == "clerk"
            and line.proposed
            and value
            and all(value not in text for text in prior)
        ):
            fresh.add(i)
    records, cited = [], set()
    entered = set()
    for j, (rec, mask) in enumerate(
        zip(p["cargo_logical_records"], p["masks"]["cargo_logical_records"], strict=True)
    ):
        if mask != "proposed" or rec["record_type"] not in {"container_row", "goods_item"}:
            continue
        ids = set(rec["line_ids"])
        entered.update(ids & fresh)
        common = ids.intersection(page["later_line_ids"])
        if ids and ids <= fresh and common:
            records.append(j)
            cited.update(common)
    if not records:
        return None
    if page["pair_role"] == "hybrid_rider":
        if (p["width_raw"], p["height_raw"]) != (face["width_raw"], face["height_raw"]):
            return None
        proof = _hybrid(lines, first)
    else:
        proof = _schedule(p, lines, face, entered)
    if proof:
        return dict(**proof, new_body=sorted(fresh), whole_records=records, cited=sorted(cited))
    return None


def _linked(p, page, bill):
    """Terms keep their unconditional packet exclusion, even with exact identity."""
    ref = page["reference"]
    terms = p["role"] == "L"
    return (
        page["identity_support"] == "bill_field_match"
        and page["same_shipment"] is True
        and page["relationship"] == ("other" if terms else "continuation")
        and page["pair_role"]
        in ({"legal_terms"} if terms else {"hybrid_rider", "continuation_rider"})
        and page["first_line_ids"]
        and page["later_line_ids"]
        and ref
        and ref["kind"] == "bill"
        and all(ref[side]["entered"] for side in ("first", "later"))
        and bill["visibility"]
        and bill["historical_path_supported"]
        and all(any(x["entered"] for x in bill[side]) for side in ("face", "page"))
        and bill["candidate"] is (not terms)
        and bill["reasons"] == (["terms"] if terms else [])
    )


def _eligible(s, k, packet):
    p = s.proposals[k]
    m = s.members[k]
    if (
        not m["annotation_eligible"]
        or m["annotation_lane"] not in {"development", "known_form"}
        or p["stratum"] == "exposed"
        or p["reader_errors"]
        or p["transport"] != "ocean"
        or set(packet["restrictions"]) - {"disposition:boundary_review"}
        or any(p["masks"]["controls"][f] != "proposed" for f in ("transport", "page_role"))
    ):
        return False
    s.plan.guard(k)
    check(
        address(m) == address(p["native_ref"]) == k
        and p["role"] == m["role"]
        and m["use"] == p["use"] == "bill"
        and m["training_approved"] is m["transfer_approved"] is p["training_approved"] is False
        and not m["shipment_boundaries"]
        and not m["annotation_holds"],
        "Unbound role review permission",
    )
    return True


def _select(inputs, links):
    s = inputs.s
    selected, terms = {}, defaultdict(list)
    # Match the grouping of invariance_membership.scope. All sources
    # contribute metadata to split footprint, never restricted observations.
    footprint = defaultdict(set)
    for m in s.members.values():
        footprint[m["split_group_id"]].add(m["split"])
    for k in s.work:
        p = s.proposals[k]
        if p["role"] not in {"R", "L"}:
            continue
        packet = inputs.packets[p["pdf_id"]]
        if not _eligible(s, k, packet):
            continue
        m = s.members[k]
        group = m["split_group_id"]
        check(footprint[group] <= {"train", "expansion"}, "Restricted role review group")
        domain = (
            m["annotation_lane"],
            m["split"],
            m["isolation_group_id"],
            tuple(sorted(footprint[group])),
        )
        if (
            p["role"] == "L"
            and not p["cargo_logical_records"]
            and not p["unresolved_record_line_ids"]
            and {r["semantic_role"] for r in p["regions"]} >= _LEGAL
        ):
            terms[domain].append(k)
        f = tuple(m["owner"])
        page = packet["pages"][p["page_index"]]
        if (
            f not in s.proposals
            or not _eligible(s, f, packet)
            or s.proposals[f]["page_role"] != "cover_bl"
            or not _linked(p, page, links[k]["bill"])
        ):
            continue
        check(
            s.members[f]["role"] == "F"
            and p["page_index"] > 0
            and s.proposals[f]["raster_sha256"] != p["raster_sha256"]
            and all(
                s.members[f][field] == m[field]
                for field in (
                    "owner",
                    "pdf_id",
                    "split_group_id",
                    "annotation_lane",
                    "split",
                    "isolation_group_id",
                )
            ),
            "Invalid role witness cover",
        )
        limits = page_scope.analyze(p, packet, links[k])
        if set(limits["blocks"]) <= _ROLE:
            selected[k] = (f, domain, limits["blocks"])
    return selected, terms


def _peer_index(s, keys, lines):
    result = defaultdict(dict)
    for k in sorted(keys):
        group = s.members[k]["split_group_id"]
        for i, line in lines(k).items():
            if line.proposed and line.role in _LEGAL and line.kind == "static":
                result[line.text, line.role].setdefault(group, (*k, i))
    return result


def candidates(inputs):
    """Return original-address keyed review evidence, including prior cell reads.

    Requires verified_inputs.Inputs. Recompute the same private, within-snapshot
    bill exclusivity check as observations before choosing any physical proofs.
    'blocks' covers the audit screen and page scope, not later target checks.
    Use 'cell_reviewed' to avoid reissuing a previous call, including failures.
    """
    s = inputs.s
    links, _ = verified_packet.analyze(s.plan, s.proposals, s.pairs, docs=s.docs)
    selected, terms = _select(inputs, links)
    cache, peer_tables, result = {}, {}, {}

    def lines(k):
        if k not in cache:
            s.plan.guard(k)
            cache[k] = _lines(s.proposals[k], s.ev.corpus.page(k))
        return cache[k]

    # Keep one measurement at a time. Never feed unverified shards into a shortlist.
    for k, measured in inputs.measurements():
        if k not in selected:
            continue
        f, domain, local = selected[k]
        p, face = s.proposals[k], s.proposals[f]
        packet = inputs.packets[p["pdf_id"]]
        page = packet["pages"][p["page_index"]]
        gate = screen.screen(p, s.members[k], measured, packet)
        blocks = set(gate["blocks"]) | set(local)
        if not blocks & _ROLE:
            continue
        if p["role"] == "L":
            if k not in terms[domain]:
                continue
            if domain not in peer_tables:
                peer_tables[domain] = _peer_index(s, terms[domain], lines)
            group = s.members[k]["split_group_id"]
            peers = {
                key: {g: w for g, w in witnesses.items() if g != group}
                for key, witnesses in peer_tables[domain].items()
            }
            proof = _legal(p, lines(k), face, lines(f), peers)
        else:
            prior = []
            for entry in packet["pages"][: p["page_index"]]:
                old = (entry["source_sha256"], entry["source_page_index"])
                if entry["artwork"] != "primary" or old not in s.proposals:
                    break
                if not _eligible(s, old, packet):
                    break
                previous = lines(old)
                prior.append(_compact("".join(previous[i].text for i in sorted(previous))))
            if len(prior) != p["page_index"]:
                continue
            proof = _rider(p, lines(k), face, lines(f), page, prior)
        if proof:
            cell = measured["semantic"]["page_role"]
            result[k] = dict(
                sha256=k[0],
                page_index=k[1],
                proposal_sha256=p["proposal_sha256"],
                annotation_lane=s.members[k]["annotation_lane"],
                owner=list(f),
                face_proposal_sha256=face["proposal_sha256"],
                stage=p["role"],
                local_role=p["page_role"],
                pair_role=page["pair_role"],
                pair_call_id=page["pair_call_id"],
                candidate_role=page["pair_role"],
                cell_reviewed=k in s.checks,
                cell_role=cell["second"],
                cell_status=cell["status"],
                blocks=sorted(blocks),
                other_blocks=sorted(blocks - _ROLE),
                bill=links[k]["bill"],
                proof=proof,
                identity_certified=False,
                loss_mask=False,
                training_approved=False,
                transfer_approved=False,
                reuse_approved=False,
            )
    return result
