"""Private review of non-core rectangles on rejected covers.

The caller supplies an authenticated held row with its original dataset
manifest, stage proofs and native frame. Replay certify._anchors separately
against the sealed historical sources. Reproduce the full result on read-back.
Only the measured rectangle and the readers' claims are described here.
Nothing establishes a whole-page inventory, a training label or text reuse.
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict

from scripts.r38_supervision.store import address, check, encode, sha

from . import (
    anchor_roles,
    attribute_style,
    attribute_targets,
    cardinality,
    cell_scope,
    certify,
    layout_targets,
    local_decision,
    local_targets,
    masks,
    track_scope,
)

PROTOCOL = "r38_isolated_rectangle_review_v1"
_SOURCES = ("rules", "opens", "more", "ends", "paths")
_LOCAL_DEFECTS = {
    "multiple_compounds",
    "compound_table_anchor",
    "unlocalized_or_core_compound",
    "instance_fragment",
    *("unresolved_core/" + role for role in cardinality.CORE),
}
_COVER = {
    "instance_fragment",
    "disputed_core",
    *("missing_or_disputed_" + role for role in cardinality.CORE),
}
_FORBIDDEN = (
    "training_approved",
    "unmasked_training_approved",
    "transfer_approved",
    "clerk_approved",
    "packet_inheritance_approved",
    "caption_reuse_approved",
    "unseen_evaluation_approved",
)


def modules():
    return [sys.modules[__name__], *local_decision.modules()]


def _bind(p, m, o, row, review):
    a = row["role_anchor"]
    gate = o["screen"]
    check(
        row["route"] == "review"
        and row["target"] is None
        and row["blocks"]
        and row["source_decision"] == "bill_measured"
        and not row["annotation_holds"]
        and row["split"] == p["split"] in ("train", "expansion")
        and row["annotation_lane"] == m["annotation_lane"] in ("development", "known_form")
        and row["role"] == p["role"] == "F"
        and row["use"] == p["use"] == "bill"
        and row["logical_index"] == p["page_index"] == 0
        and all(row[name] is False for name in _FORBIDDEN)
        and not p["reader_errors"]
        and o["local"]
        and a["training_approved"] is a["reuse_approved"] is False,
        "Expected an unapproved held cover",
    )
    check(
        address(row) == address(m) == address(o) == address(p["native_ref"])
        and row["pdf_id"] == p["pdf_id"]
        and row["native_record_sha256"] == p["native_ref"]["record_sha256"]
        and row["raster_sha256"] == p["raster_sha256"]
        and row["stage2_screen"] == gate["blocks"]
        and all(row[f] == gate[f] for f in ("split_group_id", "isolation_group_id"))
        and row["proposal_sha256"] == a["proposal_sha256"] == p["proposal_sha256"]
        and row["review_call_id"] == m["semantic"]["refs"]["call_id"]
        and row["attribute_call_id"] == (review["call_id"] if review else None),
        "Detached rectangle input",
    )


def _seeds(claims, card, cells, sem, decision, owners):
    """Localize the objection without favoring one reading over another."""
    compounds = {key for key, reasons in cells["reasons"].items() if "compound" in reasons}
    roles = {rid: {q["semantic_role"] for q in group} for rid, group in claims.items()}
    if any(None in roles[rid] for rid in compounds):
        return None
    if not set().union(*roles.values()) >= cardinality.CORE:
        return None
    defects = set()
    for rid, group in claims.items():
        for q in group[1:]:
            instance = q.get("instance", q.get("relation"))
            if instance == "fragment" and not q["peer"]:
                return None
            if instance in ("fragment", "compound", "unresolved"):
                defects.add(rid)
                if q["peer"]:
                    defects.add(q["peer"])
    if decision:
        for region in decision["regions"]:
            rid = region["id"]
            if region["basis"] == "compound":
                defects.add(rid)
            for i in region["line_ids"]:
                if owners[i] != rid:
                    defects.update((owners[i], rid))
    for role in cardinality.CORE:
        if "unresolved_core/" + role in cells["blockers"]:
            defects.update(rid for rid, labels in roles.items() if role in labels)
    lost = set(cells["blocked_regions"]) | set(cells["unknown_slots"]) | defects
    for group, ids in cell_scope._links(card):
        if ids & defects or group["review"] != "supported_occurrences":
            lost.update(ids)
    lost.update(
        k for k, labels in roles.items() if labels & (cardinality.CORE | cardinality.ANCHORS)
    )
    lost.update(r["region_id"] for r in sem["regions"] if r["canonical_mask"] != "proposed")
    return lost


def _contained(key, ids, lines, boxes):
    x, y, u, v = boxes[key]
    for i, rid in ids.items():
        rect = lines[i]["box_deskewed"]
        if rid == key:
            if anchor_roles._position(rect, boxes) != key:
                return False
        else:
            a, b, c, d = rect
            if a < u and b < v and c > x and d > y:
                return False
    return True


def _atoms(owners, sem, lines, ids):
    """Index the actual A4 intervals. Every nonblank character must be covered."""
    grouped = defaultdict(list)
    end = dict.fromkeys(ids, 0)
    for j, a in enumerate(owners["spans"]):
        i, rid = a["native_idx"], a["region_id"]
        span = sem["spans"][a["semantic_index"]]
        text = lines[i]["text"]
        check(
            rid == ids[i] == span["first"]["region_id"]
            and lines[i]["native_idx"] == i == span["native_idx"]
            and end[i] <= a["start"] < a["end"] <= len(text)
            and span["start"] <= a["start"] < a["end"] <= span["end"]
            and not text[end[i] : a["start"]].strip(),
            "Missing or detached rectangle atom",
        )
        end[i] = a["end"]
        grouped[rid].append((j, a))
    check(
        all(not lines[i]["text"][stop:].strip() for i, stop in end.items()),
        "Missing rectangle interval suffix",
    )
    return grouped


def _edges(o, index, key, revised):
    """Each pointer addresses the corresponding side in the sealed observation."""
    sides = {}
    for side in masks.SIDES:
        sources = [
            s for s in _SOURCES if o["local"][s]["regions"][index]["edges"][side]["coordinate_mask"]
        ]
        if revised:
            for j, change in enumerate(revised["changes"]):
                if (change["region_id"], change["side"]) == (key, side):
                    sources.append(f"alternate/changes/{j}")
        check(sources, "Unobserved rectangle edge")
        sides[side] = sources
    return sides


def _rectangles(p, m, o, row, page, claims, data, lost, ids, revised):
    owners = o["local"]["owners"]
    sem = m["semantic"]
    lines = page["ocr_lines"]
    atoms = _atoms(owners, sem, lines, ids)
    titles = {i: anchor_roles._TITLES.get(anchor_roles._fold(lines[i]["text"])) for i in ids}
    frequency = Counter(titles.values())
    boxes = revised["geometry"]["alternate_boxes"] if revised else o["screen"]["boxes"]
    scale = tuple(p["deskew_wh"]) * 2
    scaled = {k: [v * d for v, d in zip(b, scale, strict=True)] for k, b in boxes.items()}
    tokens = {rid: data["regions"][j] for j, rid in enumerate(data["region_order"])}
    for i, q in enumerate(sem["regions"]):
        rid, second = q["region_id"], q["second"]
        token = tokens[rid]
        if (
            rid in lost
            or not all(token["mask"][k] for k in local_targets.SHAPE)
            or q["status"] != "matched_proposal"
            or not second
            or second["instance"] != "primary"
            or second["peer"] is not None
            or q["first_same_role"]
            or q["second_same_role"]
            or any(c["relation"] != "alone" for c in claims[rid][2:])
            or owners["captions"][i].get("incoming_disputes")
            or not atoms[rid]
            or any(
                not a["layout_supported"] or a["reasons"] or a["kind"] == "unresolved"
                for _, a in atoms[rid]
            )
            or not _contained(rid, ids, lines, scaled)
        ):
            continue
        check(
            all(
                q["fields"][k] == "matched_proposal"
                and q["first"][k] == second[k] == token["values"][k]
                for k in local_targets.TYPES
            )
            and [token["values"][k] for k in masks.XY] == boxes[rid],
            "Inconsistent type or rectangle claim",
        )
        role = second["semantic_role"]
        fixed = {a["native_idx"] for _, a in atoms[rid] if a["kind"] == "fixed"}
        mixed = bool(fixed) and any(a["kind"] == "entry" for _, a in atoms[rid])
        literal = {titles[n] for n in fixed} - {None}
        anchor = row["role_anchor"]["regions"][i]
        historical = anchor["supported_role"] is not None
        if historical:
            check(
                p["split"] == "train"
                and anchor["candidate"] is True
                and not anchor["reasons"]
                and anchor["supported_role"] == role
                and anchor["proof"]["caption_idx"] in fixed
                and ids[anchor["proof"]["native_idx"]] == rid,
                "Unsupported historical role",
            )
        yield dict(
            id=rid,
            region_index=i,
            semantic_role=role,
            region_kind=second["region_kind"],
            box=list(boxes[rid]),
            edges=_edges(o, i, rid, revised),
            native_ids=sorted({a["native_idx"] for _, a in atoms[rid]}),
            atom_indices=[j for j, _ in atoms[rid]],
            fixed_and_entry=mixed,
            literal_title=mixed and literal == {role} and frequency[role] == 1,
            historical_role=historical,
        )


def analyze(p, m, o, row, review, page):
    """Inspect one held cover. All unrelated vetoes survive, including geometry."""
    _bind(p, m, o, row, review)
    issues, _ = layout_targets.eligibility(p, m, o)
    decision, extra, _ = attribute_targets.decide(p, o, review)
    issues.update(extra)
    issues.update(row["blocks"])
    cells = cell_scope.analyze(p, m, o, decision)
    if (
        not cells["blockers"]
        or set(cells["blockers"]) - _LOCAL_DEFECTS
        or p["stratum"] == "exposed"
        or o["scope"]["page_role"] != "cover_bl"
        or issues - _COVER - local_decision._CELL - local_decision._TABLE
    ):
        return None
    tables = track_scope.analyze(p, m, o, attribute=review)
    if issues - _COVER - set(cells["local_only_reasons"]) - set(tables["local_only_reasons"]):
        return None
    sem = m["semantic"]
    claims = cell_scope._claims(sem, m["targeted"])
    _, _, ids = track_scope._links(p, m, decision)
    seeds = _seeds(claims, o["screen"]["cardinality"], cells, sem, decision, ids)
    if seeds is None or (decision and attribute_style.analyze(p, m, o, decision, page)["blocks"]):
        return None
    alt = o["alternate"] if o["alternate"] and o["alternate"]["changes"] else None
    data = local_targets.assemble(p, m, o, row, decision, page, "cover_bl", alternate=alt)
    if data is None:
        return None
    lost, tracks, _, steps = local_decision.isolate(
        p,
        m,
        o,
        page,
        dict(cells, blocked_regions=sorted(seeds)),
        dict(tables, blocked_tracks=sorted(masks.TABLES)),
        decision,
        False,
    )
    check(seeds <= lost and tracks == set(masks.TABLES) and steps, "Incomplete isolation")
    found = list(_rectangles(p, m, o, row, page, claims, data, lost, ids, alt))
    if not found:
        return None
    for name, blob in (("measurement", m), ("observation", o)):
        raw = encode(blob)
        check(
            row[name]["sha256"] == sha(raw) and row[name]["length"] == len(raw),
            "Detached rectangle evidence",
        )
    return dict(
        protocol=PROTOCOL,
        **{k: row[k] for k in certify._ID},
        native_record_sha256=row["native_record_sha256"],
        parent_row_sha256=sha(encode(row)),
        measurement=dict(row["measurement"]),
        observation=dict(row["observation"]),
        attribute_sha256=sha(encode(review)) if review else None,
        alternate_sha256=alt["observation_sha256"] if alt else None,
        blocks=list(row["blocks"]),
        cell_blockers=cells["blockers"],
        isolation=dict(
            seeds=sorted(seeds),
            blocked=sorted(lost),
            steps_sha256=sha(encode(steps)),
            table_scope_sha256=tables["scope_sha256"],
        ),
        cells=found,
        **dict.fromkeys(_FORBIDDEN, False),
        field_supervision_approved=False,
        text_reuse_approved=False,
        reuse_approved=False,
        inventory_approved=False,
        loss_mask=False,
    )
