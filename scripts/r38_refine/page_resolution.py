"""Role-only evidence for a separate, masked partial release.

The original stage, local proposal, independent sheet comparison and cell
review are observations. None is rewritten. A confirmed cargo extension can
have an unknown subtype. A false cargo alarm does not by itself prove terms.
Only remove the named alarms from a *derived* blocker set. Never infer entries,
captions, direction of record continuation, or packet permissions from this.

Run prepare once on verified_inputs.Inputs, then resolve each authenticated
development/known_form R or L observation with that same index.
"""

from __future__ import annotations

import io
import json
import sys
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass

from scripts.r38_supervision import acquire, controls
from scripts.r38_supervision.store import ROOT, address, check, read_checked

from . import evidence, observations, page_scope, role_review

_RIDERS = {"hybrid_rider", "continuation_rider"}
_ROLE = {"page_role_evidence", "mis_staged_page", "page_scope_unresolved"}
_ALARM = "entered_cargo_on_terms"
_GOODS = {"container_row", "goods_item"}
_PARTIES = {"shipper", "consignee", "notify"}
_PORTS = {"port_discharge", "port_loading"}
_ROUTE = _PORTS | {
    "place_receipt",
    "place_delivery",
    "pre_carriage",
    "final_dest",
    "other_route_box",
}
_VOYAGE = {"vessel_only", "voyage_only", "vessel_voyage"}
_EXECUTION = {
    "issue_place_date",
    "signature",
    "num_originals",
    "carrier_receipt",
    "sob_stamp",
    "date_of_issue",
    "place_of_issue",
}
_BODY = {"cargo_canvas", "container_schedule_band"}
_COLUMNS = {"legal_col_1", "legal_col_2"}


def modules():
    return [sys.modules[__name__], role_review, page_scope]


@dataclass(frozen=True)
class _Index:
    inputs: object
    print_pairs: dict


def _permitted(s, k, stage):
    p = s.proposals[k]
    m = s.members[k]
    s.plan.guard(k)
    check(
        address(m) == address(p["native_ref"]) == (p["source_sha256"], p["source_page_index"]) == k
        and m["use"] == p["use"] == "bill"
        and m["role"] == p["role"] == stage
        and m["split"] == p["split"] in ("train", "expansion")
        and m["annotation_eligible"] is True
        and m["annotation_lane"] in ("development", "known_form")
        and m["training_approved"]
        is m["transfer_approved"]
        is m["limited_review_eligible"]
        is p["training_approved"]
        is p["raster_only"]
        is False
        and not m["annotation_holds"]
        and not m["shipment_boundaries"],
        "Restricted role resolution",
    )
    return p


def prepare(inputs):
    """Keep simultaneous exact ink and text matches, never independent line votes."""
    meta = acquire.pinned("invariance_membership", evidence.PEERS)
    s = inputs.s
    ready = {
        k
        for k in s.work
        if s.members[k]["role"] == "L"
        and s.members[k]["annotation_lane"] in ("development", "known_form")
        and not s.proposals[k]["reader_errors"]
        and s.proposals[k]["stratum"] != "exposed"
    }
    pairs = defaultdict(list)
    raw = read_checked(ROOT / "invariance_membership" / "pairs.jsonl", meta["files"]["pairs.jsonl"])
    for line in io.BytesIO(raw):
        pair = json.loads(line)
        a, b = tuple(pair["left"]), tuple(pair["right"])
        if a not in ready or b not in ready:
            continue
        left, right = s.members[a], s.members[b]
        check(
            pair["training_approved"] is pair["transfer_approved"] is False
            and all(left[n] == right[n] for n in ("split", "annotation_lane", "isolation_group_id"))
            and left["split_group_id"] != right["split_group_id"]
            and s.peers[a]["shipment_splits"] == s.peers[b]["shipment_splits"]
            and set(s.peers[a]["shipment_splits"]) <= {"train", "expansion"},
            "Invalid terms comparison",
        )
        matches = pair["lines"].get("repeated_print", []) + pair["lines"].get(
            "repeated_caption_candidate", []
        )
        if matches:
            forward, reverse = dict(matches), {j: i for i, j in matches}
            check(len(forward) == len(reverse) == len(matches), "Ambiguous printed line map")
            pairs[a].append((b, forward))
            pairs[b].append((a, reverse))
    return _Index(inputs, dict(pairs))


def _native(s, k):
    page = s.ev.corpus.page(k)
    p = s.proposals[k]
    check(
        controls._raw_hash(page) == p["native_ref"]["record_sha256"]
        and page["raster_sha256"] == p["raster_sha256"],
        "Detached native role evidence",
    )
    return role_review._lines(p, page)


def _sequence(s, packet, k):
    """Do not infer missing intervening body pages or consult repeated/held artwork."""
    p = s.proposals[k]
    keys = []
    for j, item in enumerate(packet["pages"][: p["page_index"] + 1]):
        key = (item["source_sha256"], item["source_page_index"])
        if item["artwork"] != "primary" or key not in s.proposals:
            return None
        row = _permitted(s, key, item["role"])
        if row["reader_errors"] or row["stratum"] == "exposed" or row["transport"] != "ocean":
            return None
        check(
            row["proposal_sha256"] == item["proposal_sha256"]
            and row["pdf_id"] == packet["pdf_id"]
            and row["page_index"] == j
            and s.members[key]["owner"] == s.members[k]["owner"],
            "Detached prior sheet",
        )
        keys.append(key)
    check(
        keys[0] == tuple(s.members[k]["owner"]) and keys[-1] == k and len(keys) > 1,
        "Detached role sequence",
    )
    if s.proposals[keys[0]]["page_role"] != "cover_bl":
        return None
    return keys


def _reference(page):
    ref = page["reference"]
    return (
        page["same_shipment"] is True
        and ref
        and ref["kind"] == "bill"
        and all(
            ref[side]["entered"]
            and ref[side]["full_entry"]
            and ref[side]["semantic_role"] == "bl_number"
            and ref[side]["line_id"] in page[side + "_line_ids"]
            for side in ("first", "later")
        )
    )


def _identity(p, page, bill):
    """An incomplete bill field requires independent, exclusive historical proof."""
    if not _reference(page):
        return False
    allowed = ["terms"] if p["role"] == "L" else []
    if bill["reasons"] == allowed:
        return (
            page["identity_support"] in {"bill_field_match", "entered_reference"}
            and bill["visibility"]
            and bill["historical_path_supported"]
            and all(
                any(
                    x["entered"]
                    and x["native_idx"] == ref["line_id"]
                    and [x["start"], x["end"]] == ref["span"]
                    for x in bill[field]
                )
                for field, ref in (
                    ("face", page["reference"]["first"]),
                    ("page", page["reference"]["later"]),
                )
            )
        )
    # Newly acquired bills have no historical target. Require matching complete
    # bill cells as well as both exact entered citations from the paired reader.
    return (
        p["split"] == "expansion"
        and bill["reasons"] == ["no_single_start_target", *allowed]
        and page["identity_support"] == "bill_field_match"
    )


def _value(lines, ref):
    i = ref["line_id"]
    a, b = ref["span"]
    line = lines[i]
    check(
        line.role == "bl_number"
        and line.proposed
        and line.kind in ("clerk", "mixed")
        and 0 <= a < b <= len(line.text),
        "Detached entered reference",
    )
    return line.text[a:b]


def _entered(p, m, o, page, lines, prior):
    """New cited body observations. Never promote record types or row boundaries."""
    # An abstention on *direction* alone is allowed by A5.2. Contradictions
    # about content, placement or class remain vetoes on the affected lines.
    denied = set(p["diagnostics"]["conflicting_native_ids"])
    denied.update(
        t["native_idx"] for t in m["typography"]["lines"] if t["pdf_status"] == "text_disagrees"
    )
    denied.update(
        t["native_idx"]
        for t in m["variation"]["evidence"]
        if t["peer_group_counts"].keys()
        & {"repeated_print", "repeated_caption_candidate", "ocr_disagreement"}
    )
    for r in m["semantic"]["records"]:
        if r["second"] and r["second"]["record_type"] not in _GOODS:
            denied.update(t["native_idx"] for t in r["spans"])
    owners = defaultdict(list)
    for t in o["local"]["owners"]["spans"]:
        owners[t["native_idx"]].append(t)
    fresh = set()
    wanted = {
        i for r in p["cargo_logical_records"] if r["record_type"] in _GOODS for i in r["line_ids"]
    }
    old = [role_review._compact("".join(group[i].text for i in sorted(group))) for group in prior]
    for i in wanted.intersection(page["changed_entry_line_ids"] or ()) - denied:
        t = lines[i]
        if t.role not in _BODY or t.kind != "clerk" or not t.proposed:
            continue
        if not owners[i] or not all(
            (x["layout_supported"] and x["kind"] == "entry")
            or (x["kind"] == "unresolved" and x["reasons"] == ["no_fine_class"])
            for x in owners[i]
        ):
            continue
        text = role_review._compact(t.text)
        if text and all(text not in source for source in old):
            fresh.add(i)
    return fresh


def _center(box):
    a, b, x, y = box
    return (a + x) / 2, (b + y) / 2


def _boxes(p):
    boxes = defaultdict(list)
    for r in p["regions"]:
        boxes[r["semantic_role"]].append(r["box_norm_canonical"])
    return {name: v[0] for name, v in boxes.items() if len(v) == 1}


def _structure(p, lines, face, first, fresh):
    """Test retained and displaced structures with the same physical observations."""
    this, before = _boxes(p), _boxes(face)
    inside = role_review._inside
    same = {
        a
        for a in this.keys() & before.keys()
        if inside(_center(this[a]), before[a]) and inside(_center(before[a]), this[a])
    }
    old = defaultdict(list)
    for j, w in first.items():
        if w.proposed:
            old[w.role, w.kind, w.text].append(j)
    anchors = defaultdict(dict)
    for i, t in sorted(lines.items()):
        hits = old.get((t.role, t.kind, t.text), ())
        if t.proposed and len(hits) == 1 and t.role in this and t.role in before:
            anchors[t.kind].setdefault(t.role, [i, hits[0]])
    fixed, entered = anchors["static"], anchors["clerk"]
    execution = same & _EXECUTION & fixed.keys()
    route = (
        fixed.keys() & entered.keys() >= _PORTS
        and execution
        and same & _VOYAGE & fixed.keys() & entered.keys()
    )
    parties = (
        same & fixed.keys() >= _PARTIES
        and _PARTIES & entered.keys()
        and _PORTS & fixed.keys()
        and _VOYAGE & entered.keys()
        and _EXECUTION & fixed.keys()
    )
    if parties or route:
        keep = _PARTIES | _PORTS | _VOYAGE | _EXECUTION
        return "hybrid_rider", dict(
            retained="parties" if parties else "route",
            aligned=sorted(same & keep),
            fixed={a: fixed[a] for a in sorted(keep & fixed.keys())},
            entered={a: entered[a] for a in sorted(keep & entered.keys())},
        )
    roles = {r["semantic_role"] for r in p["regions"]}
    if (
        None in roles
        or roles & (_PARTIES | _ROUTE | {"also_notify"})
        or _EXECUTION & (same | fixed.keys())
        or _VOYAGE & fixed.keys()
        or not before.keys() >= _PARTIES
    ):
        return None, {}
    # A cargo *box* over a party location is insufficient. New entered
    # content must occupy two different original party cells there.
    displaced = {}
    for role in sorted(_PARTIES):
        box = before[role]
        matches = [
            i
            for i in sorted(fresh)
            if (body := this.get(lines[i].role))
            and inside(_center(box), body)
            and inside(lines[i].center, body)
            and inside(lines[i].center, box)
        ]
        if matches:
            displaced[role] = matches
    hits = [i for ids in displaced.values() for i in ids]
    if len(displaced) >= 2 and len(hits) == len(set(hits)):
        return "continuation_rider", dict(displaced=displaced)
    return None, {}


def _rider(p, m, o, page, lines, face, prior):
    second = m["semantic"]["page_role"]["second"]
    if (
        page["pair_role"] not in _RIDERS
        or page["relationship"] != "continuation"
        or p["page_role"] not in _RIDERS | {"cover_bl"}
        or second not in _RIDERS | {None}
        or not o["packet"]["earlier_body_observed"]
    ):
        return None
    fresh = _entered(p, m, o, page, lines, prior)
    cited = fresh.intersection(page["later_line_ids"])
    if not cited:
        return None
    subtype, structure = _structure(p, lines, face, prior[0], fresh)
    for cell in m["semantic"]["regions"]:
        if cell["fields"]["semantic_role"] in ("disputed", "unresolved"):
            observed = {r["semantic_role"] for r in (cell["first"], cell["second"]) if r}
            if observed & (_PARTIES | _ROUTE | _VOYAGE | _EXECUTION | _BODY):
                subtype, structure = None, {}
    if subtype not in (p["page_role"], page["pair_role"], second):
        subtype, structure = None, {}
    # A cargo schedule can retain freight and logo areas that one reader
    # calls a face. Displacing party slots alone did not settle this on
    # withheld reviews, so require a confirming independent cell judgment.
    if subtype == "continuation_rider" and (
        second != subtype or page["pair_role"] != subtype or _EXECUTION & _boxes(p).keys()
    ):
        structure["displacement_only"] = True
        subtype = None
    if subtype == "hybrid_rider" and second not in (None, subtype):
        subtype, structure = None, {}
    if p["page_role"] == "cover_bl" and (
        subtype is None
        or subtype != page["pair_role"]
        or (
            second != subtype
            and any(role_review._ordinal(q, w) is None for q, w in ((p, lines), (face, prior[0])))
        )
    ):
        return None
    return (
        "continuation",
        subtype,
        dict(fresh_body=sorted(fresh), paired_body=sorted(cited), structure=structure),
    )


def _peer(index, k, value, lines, marker, columns):
    """Simultaneous print proof from a *different* bill, never a pooled vote."""
    s = index.inputs.s
    for z, mp in index.print_pairs.get(k, ()):
        if not (marker | columns) <= mp.keys():
            continue
        p = _permitted(s, z, "L")
        packet = index.inputs.packets[p["pdf_id"]]
        page = packet["pages"][p["page_index"]]
        if (
            set(packet["restrictions"]) - {"disposition:boundary_review"}
            or not _reference(page)
            or page["identity_support"] != "bill_field_match"
            or p["transport"] != "ocean"
        ):
            continue
        peer = _native(s, z)
        if _value(peer, page["reference"]["later"]) == value:
            continue
        ids = sorted(marker | columns)
        check(
            all(peer[mp[i]].text == lines[i].text and peer[mp[i]].box == lines[i].box for i in ids),
            "Unreproducible exact print match",
        )
        if all(
            peer[mp[i]].kind == "static"
            and peer[mp[i]].proposed
            and peer[mp[i]].role == lines[i].role
            for i in ids
        ):
            return dict(
                source=list(z),
                proposal_sha256=p["proposal_sha256"],
                matches=[[i, mp[i]] for i in ids],
                receipt=evidence.PEERS,
            )
    return None


def _notice(s, k, i, line):
    review = s.checks.get(k)
    if not review or not review["decisions"]:
        return None
    check(
        address(review["binding"]) == k
        and review["binding"]["proposal_sha256"] == s.proposals[k]["proposal_sha256"]
        and review["training_approved"] is False,
        "Detached notice reading",
    )
    for r in review["decisions"]["ownership"]:
        if r["native_idx"] == i and len(r["spans"]) == 1:
            span = r["spans"][0]
            if span["kind"] == "notice" and span["start"] == 0 and span["end"] == len(line.text):
                return review["call_id"]
    return None


def _terms(index, k, p, m, o, page, keys, lines, prior, value):
    """Disprove only the explicit cargo claims. Page function needs more proof."""
    if (
        _ALARM not in o["scope"]["blocks"]
        or _ALARM not in page["reasons"]
        or page["pair_role"] not in _RIDERS | {"legal_terms"}
        or p["page_role"] not in _RIDERS | {"legal_terms"}
        or page["relationship"] not in ("other", "continuation")
        or p["page_index"] != p["n_pages"] - 1
        or any(r["record_type"] != "clause" for r in p["cargo_logical_records"])
    ):
        return None
    s = index.inputs.s
    ordinals = [
        role_review._ordinal(s.proposals[z], w) for z, w in zip(keys, [*prior, lines], strict=True)
    ]
    if None in ordinals:
        return None
    claims = set(p["unresolved_record_line_ids"])
    for r in p["cargo_logical_records"]:
        claims.update(r["line_ids"])
    if (
        not claims
        or any(lines[i].role not in _BODY for i in claims)
        or any(
            t["native_idx"] in claims and t["kind"] == "entry"
            for t in o["local"]["owners"]["spans"]
        )
        or any(
            r["second"] and r["second"]["record_type"] != "clause" for r in m["semantic"]["records"]
        )
    ):
        return None
    marker = claims - {ordinals[-1]}
    alarm = dict(claims=sorted(claims), ordinals=ordinals)
    if marker:
        prior_sheet = index.inputs.packets[p["pdf_id"]]["pages"][p["page_index"] - 1]
        if (
            len(marker) != 1
            or prior_sheet["role"] != "R"
            or prior_sheet["identity_support"] != "bill_field_match"
            or not _reference(prior_sheet)
            or _value(prior[-1], prior_sheet["reference"]["later"]) != value
        ):
            return None
        (i,) = marker
        text = lines[i].text
        matches = [j for j, t in prior[-1].items() if t.text == text]
        if len(matches) != 1 or not any(c.isalpha() for c in text):
            return None
        if any(c.isdigit() for c in text):
            return None
        (j,) = matches
        notice = _notice(s, keys[-2], j, prior[-1][j])
        repeat = _peer(index, k, value, lines, marker, set())
        if not notice and not repeat:
            return None
        alarm.update(marker=i, prior_line=j, notice_call_id=notice, print_repeat=repeat)
    only = (None, None, alarm)
    if m["semantic"]["page_role"]["second"] not in (None, "legal_terms"):
        return only
    # Even a repeated marker may accompany *real* new material. Require a
    # complete account of all nonblank lines before resolving the L function.
    seen = {}
    in_role = {}
    for j, w in enumerate(prior):
        for i, t in w.items():
            seen[t.text] = [j, i]
            in_role[t.role, t.text] = [j, i]
    columns = set()
    repeats = []
    for i, t in sorted(lines.items()):
        if i == ordinals[-1] or i in marker:
            continue
        repeated = in_role.get((t.role, t.text))
        if repeated is not None:
            repeats.append([i, *repeated])
        elif t.text in seen and t.kind == "static" and t.proposed:
            repeats.append([i, *seen[t.text]])
        elif t.role in _COLUMNS and t.proposed and t.kind == "static":
            columns.add(i)
        else:
            return only
    if (
        {lines[i].role for i in columns} != _COLUMNS
        or not claims.intersection(page["later_line_ids"])
        or any(
            t["native_idx"] in columns and t["kind"] == "entry"
            for t in o["local"]["owners"]["spans"]
        )
    ):
        return only
    peer = _peer(index, k, value, lines, marker, columns)
    if not peer:
        return only
    return (
        "terms",
        "legal_terms",
        dict(**alarm, columns=sorted(columns), repeat_lines=repeats, printed_block=peer),
    )


def resolve(inputs, k, m, o, *, index):
    """Return original-address bound private evidence, or abstain.

    An alarm-only result has function=None. A continuation with insufficient
    subtype evidence has resolved_role=None and needs an explicit null mask.
    The evidence is confined to this page's function in a derived release.
    """
    check(index.inputs is inputs, "Detached role resolution index")
    s = inputs.s
    stage = s.members[k]["role"]
    check(stage in ("R", "L"), "Only verified later sheets are in scope")
    p = _permitted(s, k, stage)
    observations.join(o, k, m)
    packet = inputs.packets[p["pdf_id"]]
    blocks = set(o["screen"]["blocks"]) | set(o["scope"]["blocks"])
    if not o["scope"]["page_role"]:
        blocks.add("page_scope_unresolved")
    if (
        not blocks & (_ROLE | {_ALARM})
        or p["reader_errors"]
        or p["stratum"] == "exposed"
        or set(packet["restrictions"]) - {"disposition:boundary_review"}
        or set(o["scope"]["blocks"]) - (_ROLE | {_ALARM})
        or not p["page_index"]
        or p["transport"] != "ocean"
        or not page_scope._cited(p, "page_role")
        or not page_scope._cited(p, "transport")
    ):
        return None
    page = packet["pages"][p["page_index"]]
    label = m["semantic"]["page_role"]
    check(
        page_scope.analyze(p, packet, o["packet"]) == o["scope"]
        and p["proposal_sha256"] == o["proposal_sha256"]
        and page["local_line_ids"] == p["reader_evidence"]["page_role"]["line_ids"]
        and label["first"] == p["page_role"]
        and m["semantic"]["refs"]["native_record_sha256"] == p["native_ref"]["record_sha256"],
        "Detached role observation",
    )
    if (
        label["second"] == "other"
        or label["status"] == "unresolved"
        or not _identity(p, page, o["packet"]["bill"])
    ):
        return None
    # Avoid loading every preceding native page for disputes where no changed
    # body citation or no allegation of entered cargo could support a proof.
    if stage == "R":
        cited = set(page["later_line_ids"]) & set(page["changed_entry_line_ids"] or ())
        if page["relationship"] != "continuation" or not any(
            r["record_type"] in _GOODS and not cited.isdisjoint(r["line_ids"])
            for r in p["cargo_logical_records"]
        ):
            return None
    elif _ALARM not in o["scope"]["blocks"]:
        return None
    keys = _sequence(s, packet, k)
    if not keys:
        return None
    *prior, lines = [_native(s, z) for z in keys]
    ref = page["reference"]
    value = _value(lines, ref["later"])
    check(value == _value(prior[0], ref["first"]), "Changed full bill citation")
    result = (
        _rider(p, m, o, page, lines, s.proposals[keys[0]], prior)
        if stage == "R"
        else _terms(index, k, p, m, o, page, keys, lines, prior, value)
    )
    if result is None:
        return None
    function, role, proof = result
    remove = blocks & _ROLE if function else set()
    if stage == "L":
        remove.add(_ALARM)
    observed = {p["page_role"], page["pair_role"], label["second"]} - {None}
    return dict(
        sha256=k[0],
        page_index=k[1],
        proposal_sha256=p["proposal_sha256"],
        owner=list(keys[0]),
        annotation_lane=s.members[k]["annotation_lane"],
        stage=stage,
        local_role=p["page_role"],
        pair_role=page["pair_role"],
        cell_role=label["second"],
        pair_call_id=page["pair_call_id"],
        function=function,
        resolved_role=role,
        remove_blocks=sorted(remove),
        conflicts=sorted(observed - {role}),
        evidence=dict(
            **proof,
            bill=deepcopy(ref),
            identity_support=page["identity_support"],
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
