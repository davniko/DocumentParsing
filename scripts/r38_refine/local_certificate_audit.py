"""Read back every byte of a conditional layout release against its sealed parents.

This consumer does not call the release writer or its page decision function.
The base certificate covers accepted base labels. Held and local records must
reconcile directly with their original audit and observation receipts. Scope,
track dependencies and surviving values are checked before counting a label.
Only a private summary is published here. No permission is granted by it.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from collections import Counter, defaultdict, deque

import cv2

from scripts.r38_supervision.store import (
    PARENT,
    ROOT,
    address,
    check,
    code,
    encode,
    publish,
    read_checked,
    sha,
)

from . import (
    absence_context,
    anchor_roles,
    attribute_style,
    attribute_targets,
    bill_coverage,
    cardinality,
    cargo_components,
    cell_scope,
    certify,
    component_scope,
    coverage,
    dataset,
    defect_scope,
    first_sheet,
    header_bands,
    joint_allocation,
    later_components,
    later_sheet,
    layout_targets,
    local_controls,
    local_isolation,
    local_release,
    local_targets,
    maritime,
    masks,
    observations,
    page_resolution,
    page_scope,
    screen,
    secondary_cells,
    track_scope,
)

# Explicit permission allowlists prevent a new gate on the writer from
# silently becoming a waiver on the reader.
_ROLE = {
    "page_role_evidence",
    "page_scope_unresolved",
    "mis_staged_page",
    "entered_cargo_on_terms",
}
_WALL = {"polygon_center_outside", "substantial_overlap_pairs"}
_CELL = {
    "rejected_cell_conflict",
    "rejected_attribute_conflict",
    "instance_compound",
    "attribute_compound",
    "unresolved_semantic_repetition",
    "unresolved_type_cap",
}
_TABLE = {
    "multiple_table_anchors",
    "column_overflow",
    "cargo_structure_unresolved",
    *("attribute_" + n + "_overflow" for n in masks.TABLES),
}
_PRECISE = {
    "F": {"cover_bl"},
    "R": {"continuation_rider", "hybrid_rider"},
    "L": {"legal_terms"},
}
_PROTOCOL = "r38_conditional_cell_observations_v1"


def modules():
    return [sys.modules[__name__], *local_release.modules()]


def directory(through, final):
    return ROOT / f"{'local-certificate' if final else 'local-inspection-audit'}-{through:05d}"


def _equal(left, right, message):
    # Reject bool/int and int/float substitutions, including inside nested proofs.
    check(encode(left) == encode(right), message)


def _canonical(raw):
    record = json.loads(raw)
    check(
        type(record) is dict and raw == encode(record),
        "Noncanonical or duplicated record",
    )
    return record


def _files(root):
    check(not root.is_symlink() and root.is_dir(), "Bad release root")
    inventory = set()
    for path in root.rglob("*"):
        check(
            not path.is_symlink() and (path.is_dir() or path.is_file()),
            "Unsafe release entry",
        )
        if path.is_file() and path != root / "summary.json":
            inventory.add(path.relative_to(root).as_posix())
    return inventory


def _receipt(root, digest, fields):
    raw = read_checked(root / "summary.json", digest)
    meta = _canonical(raw)
    check(
        meta.keys()
        == {
            "files",
            "parents",
            "code",
            "selection_sha256",
            "training_approved",
            *fields,
        }
        and meta["selection_sha256"] == PARENT
        and meta["training_approved"] is False
        and meta["files"].keys() == _files(root),
        "Unsealed, stale or overprivileged source receipt",
    )
    return meta


def _open(through, digest, final):
    check(
        type(through) is int and through > 0 and type(final) is bool,
        "Invalid release bound",
    )
    local = local_release.directory(through, final)
    base = dataset.directory(through, final)
    cert = ROOT / f"{'certificate' if final else 'inspection'}-{through:05d}"
    src = _receipt(
        local,
        digest,
        {
            "through",
            "protocol",
            "final",
            "counts",
            "routes",
            "use",
            "unrestricted_training",
            "transfer_certified",
        },
    )
    check(
        src["protocol"] == _PROTOCOL
        and src["code"] == code(*local_release.modules())
        and type(src["through"]) is int
        and src["through"] == through
        and src["final"] is final
        and src["use"] == ("conditional_cells_only" if final else "private_preview")
        and src["unrestricted_training"] is src["transfer_certified"] is False
        and src["parents"].keys() == {base.name, cert.name},
        "Wrong local contract or ancestry",
    )
    att = _receipt(
        cert,
        src["parents"][cert.name],
        {
            "counts",
            "population",
            "final",
            "use",
            "unrestricted_training",
            "transfer_certified",
        },
    )
    check(
        att["final"] is final
        and att["use"] == "scope_integrity_and_coverage_only"
        and att["unrestricted_training"] is att["transfer_certified"] is False
        and att["code"] == code(*certify.modules())
        and att["parents"] == {base.name: src["parents"][base.name]}
        and att["files"].keys()
        == {
            "occurrences.jsonl",
            "coverage.jsonl",
            "agreement.jsonl",
            "attributes.jsonl",
        },
        "Missing or detached base certificate",
    )
    for name, pin in att["files"].items():
        read_checked(cert / name, pin)
    meta = _receipt(
        base,
        src["parents"][base.name],
        {
            "through",
            "protocol",
            "final",
            "use",
            "counts",
            "routes",
            "census",
            "unmasked_training_approved",
        },
    )
    check(
        meta["final"] is final
        and type(meta["through"]) is int
        and meta["through"] == through
        and meta["protocol"] == dataset.PROTOCOL
        and meta["code"] == code(*dataset.modules())
        and meta["unmasked_training_approved"] is False
        and meta["use"] == ("masked_layout_only" if final else "private_preview"),
        "Wrong parent dataset",
    )
    obs = observations.Observations(through, meta["parents"][f"observations-{through:05d}"])
    check(meta["parents"] == obs.parents, "Unbound observations")
    _equal(
        meta["census"],
        dataset.inventory(obs.inputs, through, final),
        "Stale population",
    )
    return obs, base, meta, att, local, src


def _rows(root, name, unread):
    out = {}
    last = None
    for raw in io.BytesIO(read_checked(root / name, unread.pop(name))):
        row = _canonical(raw)
        key = address(row)
        check(
            type(key[0]) is str
            and type(key[1]) is int
            and key[1] >= 0
            and (last is None or key > last),
            "Reordered, duplicate or invalid identity",
        )
        out[key] = row
        last = key
    return out


class _Slices:
    """One block, one cursor per shard. A supplied file name is never used as a path."""

    def __init__(self, root, number, unread):
        self.root, self.number, self.unread = root, number, unread
        self.buffers = {}

    def read(self, kind, key, link):
        name = f"{kind}/{self.number:04d}.jsonl"
        check(
            type(link) is dict
            and link.keys() == {"file", "offset", "length", "sha256"}
            and link["file"] == name
            and type(link["offset"]) is type(link["length"]) is int
            and link["length"] > 0,
            "Invalid shard or byte range",
        )
        if name not in self.buffers:
            check(name in self.unread, "Unlisted or repeated shard")
            self.buffers[name] = io.BytesIO(read_checked(self.root / name, self.unread.pop(name)))
        stream = self.buffers[name]
        check(stream.tell() == link["offset"], "Reordered, overlapping or missing bytes")
        raw = stream.readline()
        check(
            len(raw) == link["length"] and sha(raw) == link["sha256"],
            "Truncated or changed record",
        )
        item = _canonical(raw)
        check(
            address(item) == key and type(item["page_index"]) is int,
            "Substituted source page",
        )
        return item

    def finish(self):
        check(
            all(fp.tell() == fp.getbuffer().nbytes for fp in self.buffers.values()),
            "Unindexed trailing bytes",
        )
        self.buffers.clear()


def _entry(row, item, base, local, worked):
    """A base pointer is exact. A supplement has no parent target or page permission."""
    same = {f: row[f] for f in (*certify._ID, "role", "use")}
    expected = dict(
        **same,
        parent_route=row["route"],
        parent_row_sha256=sha(encode(row)),
        training_approved=False,
    )
    if row["target"] is not None:
        check(
            worked and row["route"] in {"measurements", "joint"},
            "Unexpected parent target",
        )
        expected.update(scope="base", owner=base, target=row["target"], trace=None, remaining=[])
    elif worked:
        check(
            row["route"] == "review"
            and row["blocks"]
            and row["training_approved"] is False
            and type(item["trace"]) is dict,
            "Missing private review",
        )
        if item["target"] is not None:
            expected.update(
                scope="local",
                owner=local,
                target=item["target"],
                trace=item["trace"],
                remaining=[],
            )
        else:
            reasons = item["remaining"]
            check(
                type(reasons) is list
                and reasons
                and sorted(set(reasons)) == reasons
                and all(type(r) is str and r for r in reasons),
                "Invalid hold",
            )
            expected.update(
                scope="held",
                owner=None,
                target=None,
                trace=item["trace"],
                remaining=reasons,
            )
    else:
        check(
            row["route"] == row["source_decision"]
            and row["route"] not in {"bill_measured", "bill_reader_failed"}
            and row["training_approved"] is False,
            "Unvisited source bill",
        )
        expected.update(scope="held", owner=None, target=None, trace=None, remaining=[row["route"]])
    _equal(item, expected, "Changed owner, scope, permission or parent reference")


def _local(row, payload, proof, final):
    check(
        row["route"] == "review"
        and row["target"] is None
        and row["blocks"]
        and row["training_approved"] is False
        and row["split"] in ("train", "expansion")
        and row["use"] == "bill"
        and row["annotation_lane"] in {"development", "known_form"}
        and row["source_decision"] == "bill_measured"
        and not row["annotation_holds"],
        "Unauthorized conditional source",
    )
    data = masks.validate(payload["targets"])
    envelope = dict(
        **{k: row[k] for k in certify._ID},
        protocol=_PROTOCOL,
        view="conditional_cells",
        scope_sha256=sha(encode(proof)),
        training_approved=False,
        field_supervision_approved=final,
        loss_weight=1 if final else None,
        missing_state="[UNLABELED]",
        inventory_approved=False,
        packet_inheritance_approved=False,
        **dict.fromkeys(certify._DENY, False),
    )
    _equal(
        {k: v for k, v in payload.items() if k != "targets"},
        envelope,
        "Detached or overprivileged local payload",
    )
    check(proof["target_sha256"] == sha(encode(data)), "Wrong local target receipt")
    return data


def _closure(p, m, o, page, proof, decision, *, joint):
    """Traverse a directed incidence graph and check each physical expansion independently."""
    cells, tables = proof["cells"], proof["tables"]
    actors, edges, owners = track_scope._links(p, m, decision)
    # Every lost citation vetoes its track. Only a pure contextual citation
    # on an unmeasured, uncontested absence lacks the reverse dependency.
    for name, ids in actors.items():
        check(name not in edges, "Ambiguous table identity")
        if decision:
            t = decision["tables"][name]
            row = tables["tracks"][name]
            cited = {owners[i] for i in t["line_ids"]}
            for rid in cited:
                edges[rid].add(name)
            source = o["local"]["columns"]["tables"][name]
            no_members = (
                t["present"] is t["headings"] is False
                and t["region_id"] is None
                and t["groups"] == []
                and not (ids or row["region_ids"] or row["attribute_conflicts"])
                and not (row["source_reasons"] or row["source_warnings"] or row["measured_fields"])
                and source["status"] == row["observation_status"] == "proposed_empty"
                and source["body_id"] is source["header_id"] is None
                and p[name + "_columns"] == []
                and p["masks"][name + "_columns"] == ["unused"] * masks.TRACK_COUNT
                and name not in p["pixel_audit"]["internal_header_rules"]
                and not (name == "freight" and p["has_freight_table"] is True)
            )
            if not no_members:
                ids.update(cited)
        edges[name] = ids
        for rid in ids:
            edges[rid].add(name)
    gone = set()

    def flood(seeds):
        queue = deque(seeds)
        while queue:
            v = queue.popleft()
            if v not in gone:
                gone.add(v)
                queue.extend(edges[v])

    flood(
        set(cells["blocked_regions"])
        | set(tables["blocked_regions"])
        | set(tables["blocked_tracks"])
    )
    lost = gone - actors.keys()
    steps = []
    if not joint or lost:
        while True:
            witness = local_isolation.isolate(p, m, o, page, lost)
            direct = set(witness["blocked_regions"])
            check(
                lost <= direct == witness["reasons"].keys()
                and witness["training_approved"] is witness["reuse_approved"] is False
                and witness["proposal_sha256"] == p["proposal_sha256"],
                "Invalid physical erasure",
            )
            steps.append(witness)
            flood(direct)
            lost = gone - actors.keys()
            if direct == lost:
                break
    tracks = gone & actors.keys()
    excluded = {i for i, rid in owners.items() if rid in lost}
    if not joint:
        check(
            all(
                a in lost and b in lost
                for a, b in m["allocation"]["after"]["substantial_overlap_pairs"]
            )
            and set(m["allocation"]["after"]["polygon_center_outside"]) <= excluded,
            "Unremoved physical conflict",
        )
    condition = set(tables["withheld_conditioning"])
    if excluded:
        condition.update(track_scope._controls(p, o, decision, tracks, excluded))
    hide = "page_role" in condition or bool(lost and proof.get("function"))
    if o.get("cell_history") and o["cell_history"]["withhold_page_role"]:
        hide = True
    return lost, tracks, hide, steps


def _payment_context(p, m, o, row, page, proof, lost, review, sources, steps):
    """Read back the narrow negative context edge, never the writer's updated mask."""
    w = absence_context.witness(p, m, o, row, page, proof, lost, review, sources, steps)
    if w is None:
        return lost
    rid = w["region_id"]
    discarded = {r for r in lost if r != rid}
    current = local_isolation.isolate(p, m, o, page, discarded)
    check(
        current["proposal_sha256"] == p["proposal_sha256"]
        and current["training_approved"] is current["reuse_approved"] is False
        and discarded <= current["reasons"].keys() == set(current["blocked_regions"]),
        "Invalid payment isolation",
    )
    if current["reasons"].keys() != discarded:
        return lost
    # Trace the inbound and outbound native assignments directly. An
    # independent payment box has no real membership link in any track.
    sem = m["semantic"]
    ids = {s["native_idx"] for s in sem["spans"] if s["first"]["region_id"] == rid}
    answers = review["decisions"]
    claim = answers["tables"]["freight"]
    check(
        proof["cells"]["page_objections"]
        and rid in proof["cells"]["independent_primaries"]
        and rid not in proof["cells"]["blocked_regions"]
        and rid not in proof["tables"]["blocked_regions"]
        and w["erased_anchors"]
        and set(w["erased_anchors"]) <= discarded
        and all(rid not in t["region_ids"] for t in proof["tables"]["tracks"].values())
        and claim["present"] is claim["headings"] is p["has_freight_table"] is False
        and ids
        and w["native_ids"] == sorted(ids)
        and w["context_ids"] == sorted(ids.intersection(claim["line_ids"]))
        and w["context_ids"]
        and all(
            t["region_id"] != rid
            and (name == "freight" or ids.isdisjoint(t["line_ids"]))
            and all(ids.isdisjoint(group) for group in t["groups"] or ())
            for name, t in answers["tables"].items()
        )
        and all(
            (set(c["line_ids"]) == ids if c["id"] == rid else ids.isdisjoint(c["line_ids"]))
            for c in answers["regions"]
        )
        and all(
            s["second"]
            and s["first"]["region_id"] == s["second"]["region_id"] == rid
            and s["placement_status"] == s["ownership_status"] == "matched_proposal"
            for s in sem["spans"]
            if s["native_idx"] in ids or (s["second"] and s["second"]["region_id"] == rid)
        )
        and all(r["second"]["peer"] != rid for r in sem["regions"]),
        "Active payment dependency",
    )
    proof["absence_context"] = dict(w, physical=current)
    return discarded


def _cargo_types(p, m, o, row, page, proof, lost, review, sources):
    """Reconstruct evidence from the original observations, before type projection."""
    w = cargo_components.witness(p, m, o, row, page, proof, lost, review, sources)
    if w is None:
        return lost
    labels = {w["header"]: "cargo_header", w["body"]: "cargo_canvas"}
    held = {rid for rid in lost if rid not in labels}
    physical = local_isolation.isolate(p, m, o, page, held)
    check(
        physical["training_approved"] is physical["reuse_approved"] is False
        and physical["proposal_sha256"] == p["proposal_sha256"]
        and held <= physical["reasons"].keys() == set(physical["blocked_regions"]),
        "Unbound cargo isolation",
    )
    if held != physical["reasons"].keys():
        return lost
    cells = proof["cells"]
    sem = m["semantic"]
    d = review["decisions"]
    claim = d["tables"]["cargo"]
    source = o["local"]["columns"]["tables"]["cargo"]
    check(
        labels.keys() == w["native_ids"].keys()
        and labels.keys() <= lost
        and [t["native_ids"] for t in source["slots"] if t["used"]] == claim["groups"]
        and claim["present"] is claim["headings"] is True
        and source["header_id"] == claim["region_id"] == w["header"]
        and source["body_id"] == w["body"]
        and not proof["tables"]["tracks"]["cargo"]["blocked"],
        "Detached cargo grouping",
    )
    for rid, role in labels.items():
        q = next(q for q in sem["regions"] if q["region_id"] == rid)
        own = {i["native_idx"] for i in sem["spans"] if i["first"]["region_id"] == rid}
        direct = next(a for a in d["regions"] if a["id"] == rid)
        native = w["header_ids"] if rid == w["header"] else w["entry_ids"]
        check(
            cells["reasons"][rid] == ["dependent_role"]
            and all(q[k][head] == role for k in ("first", "second") for head in local_targets.TYPES)
            and q["second"]["instance"] == "primary"
            and not q["second"]["peer"]
            and not any(a["second"]["peer"] == rid for a in sem["regions"])
            and all(
                (a["first"]["region_id"] == rid) == (a["second"]["region_id"] == rid)
                for a in sem["spans"]
                if a["second"]
            )
            and own == set(w["native_ids"][rid])
            and native
            and set(native) <= set(direct["line_ids"]) <= own
            and set(native) <= set(claim["line_ids"])
            and all(a["id"] == rid or own.isdisjoint(a["line_ids"]) for a in d["regions"]),
            "Changed isolated cargo cell",
        )
    proof["cargo_components"] = dict(w, physical=physical)
    proof["cells"] = dict(
        cells,
        cargo_types=labels,
        blocked_regions=[r for r in cells["blocked_regions"] if r not in labels],
        reasons={r: v for r, v in cells["reasons"].items() if r not in labels},
    )
    return held


def _later_observations(p, m, o, page, original, cells, function, decision):
    """Rebuild ownership and geometry directly, including every excluded neighbour."""
    sem = m["semantic"]
    accepted = cells["later_components"]
    history = o.get("cell_history")
    check(
        p["role"] in {"L", "R"}
        and p["transport"] == "ocean"
        and function["function"] in {"later_sheet", "continuation"}
        and function["evidence"]["identity_support"] == "bill_field_match"
        and original["blockers"] == cells["page_objections"]
        and {"instance_compound", "attribute_compound"}.intersection(original["local_only_reasons"])
        and set(original["blocked_regions"]) <= set(cells["blocked_regions"])
        and set(cells["independent_primaries"]) == accepted.keys()
        and not set(accepted).intersection(original["unknown_slots"])
        and (
            not history
            or all(
                rid not in accepted or set(local_targets.TYPES).isdisjoint(fields)
                for rid, fields in history["withheld_fields"].items()
            )
        )
        and not m["targeted"]
        and not (o["alternate"] and o["alternate"]["changes"]),
        "Unsettled later-sheet objection",
    )
    if "instance_compound" not in original["local_only_reasons"]:
        denied = {
            rid for rid in original["blocked_regions"] if "compound" in original["reasons"][rid]
        }
        check(
            decision
            and decision["missing"] == []
            and denied
            and denied == {r["id"] for r in decision["regions"] if r["basis"] == "compound"}
            and denied.isdisjoint(accepted),
            "Unbound direct later-sheet exclusion",
        )
    base = local_isolation._bind(p, m, o, page)
    boxes = o["screen"]["boxes"]
    contents = o["local"]["owners"]["spans"]
    for rid, witness in accepted.items():
        i = base.index[rid]
        r, q = p["regions"][i], sem["regions"][i]
        b = q["second"]
        ids = base.own[i]
        if decision:
            claim = decision["regions"][i]
            check(
                claim["id"] == rid
                and sorted(claim["line_ids"]) == ids
                and claim["basis"] in {"mixed", "fixed", "issuer", "entry_only"}
                and all(claim[k] and claim[k] == r[k] for k in local_targets.PRINT)
                and all(
                    set(t["line_ids"]).isdisjoint(ids) and t["region_id"] != rid
                    for t in decision["tables"].values()
                )
                and all(
                    c["id"] == rid or set(c["line_ids"]).isdisjoint(ids)
                    for c in decision["regions"]
                ),
                "Unconfirmed later attribute citation",
            )
        check(
            witness["region_index"] == i
            and ids
            and witness["native_ids"] == ids
            and witness["reasons"] == q["reasons"]
            and rid == q["region_id"] == r["id"]
            and b
            and b["instance"] == "primary"
            and b["peer"] is None
            and not (q["first_same_role"] or q["second_same_role"])
            and all(a["second"]["peer"] != rid for a in sem["regions"])
            and all(r[k] and r[k] == q["first"][k] == b[k] for k in local_targets.TYPES)
            and r["semantic_role"] not in cardinality.CORE | cardinality.ANCHORS
            and rid not in m["allocation"]["allocation_px"]
            and not any("vector_conflict" in e for e in r["edge_details"].values()),
            "Invalid later-sheet primary",
        )
        found = [n for n, a in enumerate(contents) if a["region_id"] == rid]
        check(
            found == witness["atom_indices"]
            and {contents[j]["native_idx"] for j in found} == set(ids),
            "Detached later-sheet interval",
        )
        for n in found:
            a = contents[n]
            mark = sem["spans"][a["semantic_index"]]
            first, second = mark["first"], mark["second"]
            check(
                second
                and first["region_id"] == second["region_id"] == rid
                and a["kind"] == second["kind"]
                and a["layout_supported"]
                and not a["reasons"]
                and mark["placement_status"] == "matched_proposal"
                and mark["ownership_status"] in {"matched_proposal", "candidate"}
                and (
                    (
                        first["kind"] == "entry"
                        and a["kind"] in {"entry", "counter", "status", "notice"}
                    )
                    or (first["kind"] == "fixed" and a["kind"] in {"fixed", "issuer"})
                ),
                "Unconfirmed later-sheet owner",
            )
        # Compare ink at its actual scale. A retained panel may touch an
        # adjacent wall but no neighbouring proposal or ink may enter it.
        x0, y0, x1, y1 = boxes[rid]
        check(
            all(
                key == rid or x >= x1 or y >= y1 or right <= x0 or bottom <= y0
                for key, (x, y, right, bottom) in boxes.items()
            ),
            "Competing later-sheet rectangle",
        )
        left, top, end, lower = boxes[rid] * base.extent
        for bounds in (base.boxes, base.poly):
            for idx in base.ids:
                x, y, right, bottom = bounds[idx]
                check(
                    (left <= x and top <= y and end >= right and lower >= bottom)
                    if idx in ids
                    else (x >= end or y >= lower or right <= left or bottom <= top),
                    "Uncontained later-sheet detection",
                )


def _project(p, m, o, row, page, proof, review, role, decision, packet, sources):
    """Verify all surviving values against uncut source tokens, with their original ordinals."""
    wall = proof.get("wall")
    joint = bool(wall and wall["resolved"])
    alt = wall["alternate"] if joint else o["alternate"]
    moved = alt if alt and alt["changes"] else None
    if joint:
        check(
            moved
            and moved["mechanism"] == "joint_drawn_wall"
            and moved["geometry"]["before"] == m["allocation"]["after"]
            and not any(moved["geometry"]["after"][k] for k in _WALL),
            "Unresolved geometry exception",
        )
    original = local_targets.assemble(p, m, o, row, decision, page, role, alternate=moved)
    if original is None:
        return None, ["conflicting_alternate"]
    lost, tracks, hide, steps = _closure(
        p,
        m,
        dict(o, alternate=moved) if joint else o,
        page,
        proof,
        decision,
        joint=joint,
    )
    if moved:
        tracks.update(moved["invalidations"]["tables"])
    if "maritime" in proof:
        if not maritime.survives(proof["maritime"], lost):
            return None, ["erased_maritime_evidence"]
        hide = True
    lost = secondary_cells.after(p, m, o, page, proof, lost, review)
    if "later_components" not in proof["cells"]:
        lost = header_bands.after(p, m, o, row, page, proof, lost, review, sources)
    lost = _payment_context(p, m, o, row, page, proof, lost, review, sources, steps)
    lost = _cargo_types(p, m, o, row, page, proof, lost, review, sources)
    if proof["cells"].get("page_objections"):
        tracks = set(masks.TABLES)
        hide = True
    boxes = moved["geometry"]["alternate_boxes"] if moved else o["screen"]["boxes"]
    check(lost <= boxes.keys() and tracks <= set(masks.TABLES), "Unknown excluded item")
    # Do not call the writer's restrict(). The issue-specific vetoes must
    # account for every bit of every surviving slot, in each direction.
    for i, rid in enumerate(original["region_order"]):
        if rid in lost:
            original["regions"][i] = masks.token(dict.fromkeys(masks.REGION), masks.REGION)
        elif rid in proof["cells"].get("cargo_types", {}):
            v = original["regions"][i]["values"]
            original["regions"][i] = masks.token(
                {k: v[k] if k in local_targets.TYPES else None for k in masks.REGION},
                masks.REGION,
            )
    for name in tracks:
        original["tables"][name] = [
            masks.token(dict.fromkeys(masks.COLUMN), masks.COLUMN) for _ in range(masks.TRACK_COUNT)
        ]
    if hide:
        original["conditioning"] = masks.token(dict.fromkeys(masks.CONDITION), masks.CONDITION)
    header_bands.apply(proof["cells"], original)
    if "later_components" in proof["cells"]:
        original["page"] = masks.token(dict.fromkeys(masks.PAGE), masks.PAGE)
    controls = local_controls.analyze(
        p,
        m,
        o,
        page,
        packet,
        original,
        decision,
        excluded=lost,
        tracks=tracks,
        alternate=moved,
    )
    original["conditioning"] = masks.token(
        dict(original["conditioning"]["values"], **controls["values"]), masks.CONDITION
    )
    expected_page = dict.fromkeys(masks.PAGE)
    if "later_components" not in proof["cells"]:
        expected_page.update(
            aspect_ratio=p["aspect_ratio"], base_font_family=o["font"]["base_font_family"]
        )
    check(original["page"]["values"] == expected_page, "Contaminated page controls")
    track_scope.validate(
        p,
        m,
        o,
        proof["tables"],
        original,
        attribute=review,
        secondary=(page, proof) if "secondary" in proof else None,
    )
    stats = local_targets.validate(
        original,
        boxes,
        proof["cells"],
        excluded=lost,
        tracks=tracks,
        role=None if hide else role,
        controls=controls,
    )
    proof.update(
        controls=controls,
        physical=steps,
        erased=sorted(lost),
        erased_tracks=sorted(tracks),
        masked_role=hide,
        counts=dict(stats),
        target_sha256=sha(encode(original)),
        alternate_sha256=moved["observation_sha256"] if moved else None,
    )
    component_scope.validate(proof["cells"], original)
    later_components.validate(proof["cells"], original, lost)
    if not any(any(r["mask"].values()) for r in original["regions"]):
        return None, ["no_surviving_region_head"]
    return original, []


def _role(inputs, index, k, p, m, o, issues, proof):
    name = o["scope"]["page_role"]
    retired = set()
    if p["role"] == "F" and issues & _ROLE == {"page_role_evidence"}:
        witness = first_sheet.resolve(inputs, k, m, o, cells=proof["cells"])
        if witness:
            first_sheet.validate(inputs, k, m, o, proof["cells"], witness)
            proof["function"] = witness
            retired.add("page_role_evidence")
            name = None
    elif p["role"] != "F" and issues & _ROLE:
        witness = page_resolution.resolve(inputs, k, m, o, index=index)
        if witness is None:
            witness = later_sheet.resolve(inputs, k, m, o, index=index)
        proof["function"] = witness
        if witness:
            retired = set(witness["remove_blocks"])
            check(
                retired <= _ROLE
                and witness["stage"] == p["role"]
                and witness["annotation_lane"] == o["annotation_lane"]
                and witness["proposal_sha256"] == p["proposal_sha256"]
                and address(witness) == k
                and all(
                    witness[v] is False
                    for v in (
                        "training_approved",
                        "transfer_approved",
                        "reuse_approved",
                        "loss_mask",
                        "identity_certified",
                    )
                ),
                "Detached or excessive role correction",
            )
            if witness["function"] is None:
                check(
                    p["role"] == "L"
                    and retired == {"entered_cargo_on_terms"}
                    and witness["resolved_role"] is None,
                    "Alarm-only role promotion",
                )
            elif witness["function"] == "later_sheet":
                check(
                    witness["resolved_role"] is None and "entered_cargo_on_terms" not in retired,
                    "Unproven later-sheet role or cargo alarm",
                )
                name = None
            else:
                check(
                    (
                        p["role"] == "L"
                        and witness["function"] == "terms"
                        and witness["resolved_role"] == "legal_terms"
                    )
                    or (
                        p["role"] == "R"
                        and witness["function"] == "continuation"
                        and "entered_cargo_on_terms" not in retired
                    ),
                    "Unauthorized page function",
                )
                name = witness["resolved_role"]
    if name is None:
        if not (
            proof.get("function")
            and proof["function"]["function"] in {"continuation", "later_sheet", "numbered_first"}
        ):
            issues.add("page_scope_unresolved")
    elif name not in _PRECISE[p["role"]]:
        issues.add("uncorroborated_page_stage")
    return name, retired


def _check_separate(inputs, index, k, p, m, o, row, review, decision, cells, issues, unaccounted):
    """Rebuild from the affirmative witnesses rather than the writer's erasures."""
    pending = unaccounted - set(cells["blockers"])
    if not pending <= _TABLE or not defect_scope.applies(p, m, o, row, cells):
        return None
    tables = track_scope.analyze(p, m, o, attribute=review)
    if not pending <= set(tables["local_only_reasons"]):
        return None
    page = inputs.s.ev.corpus.page(k)
    pair = defect_scope.prepare(p, m, o, row, page, decision, cells)
    if not pair:
        return None
    source, scoped = pair
    mix = dict(cells=scoped, tables=dict(tables, blocked_tracks=sorted(masks.TABLES)))
    closure = _closure(p, m, o, page, mix, decision, joint=False)
    lost, _, _, _ = closure
    if not set(source["region_order"]) - lost:
        return None
    replay = (index, page) if p["role"] == "F" and p["split"] == "train" else None
    certify._anchors(replay, p, m, o, row)
    data = dict(
        region_order=source["region_order"],
        regions=[local_targets.blank(masks.REGION) for _ in range(masks.REGION_COUNT)],
        tables={
            name: [local_targets.blank(masks.COLUMN) for _ in range(masks.TRACK_COUNT)]
            for name in masks.TABLES
        },
        page=local_targets.blank(masks.PAGE),
        conditioning=local_targets.blank(masks.CONDITION),
    )
    for witness in scoped["rectangle_candidates"]:
        if witness["id"] in lost:
            continue
        i = data["region_order"].index(witness["id"])
        values = data["regions"][i]["values"]
        values.update(zip(masks.XY, witness["box"], strict=True))
        values.update({k: witness[k] for k in local_targets.TYPES})
        for key in local_targets.SHAPE:
            check(source["regions"][i]["values"][key] == values[key], "Changed source rectangle")
        data["regions"][i] = masks.token(values, masks.REGION)
    trace = defect_scope.finish(
        p,
        m,
        o,
        page,
        inputs.packets[p["pdf_id"]],
        decision,
        review,
        data,
        scoped,
        tables,
        issues,
        closure,
    )
    return data, trace


def _review(inputs, roles, index, k, p, m, o, row, proof):
    """Reconcile the source issue ledger, retaining all vetoes except narrow, verified scopes."""
    s = inputs.s
    issues = layout_targets.eligibility(p, m, o)[0] | set(row["blocks"])
    if p["stratum"] == "exposed":
        issues.add("exposed")
    if (
        "exposed" in issues
        or not o["local"]
        or o["annotation_lane"] not in {"development", "known_form"}
    ):
        return None, sorted(issues)
    review = s.attributes.get(k)
    decision, extra, notes = attribute_targets.decide(p, o, review)
    cells = component_scope.isolate(p, m, o, cell_scope.analyze(p, m, o, decision))
    proof.update(cells=cells, attribute_warnings=sorted(notes))
    issues.update(extra, cells["blockers"])
    role, retired = _role(inputs, roles, k, p, m, o, issues, proof)
    if p["role"] == "F" and "scope_or_transport" in issues and "page_scope_unresolved" in issues:
        args = (
            p,
            m,
            o,
            row,
            s.ev.corpus.page(k),
            inputs.packets[p["pdf_id"]],
            s.checks.get(k),
        )
        leg = maritime.analyze(*args, inputs=inputs)
        if leg:
            maritime.validate(*args, leg, inputs=inputs)
            check(
                not retired
                and role is None
                and set(leg["remove_blocks"]) == {"scope_or_transport", "page_scope_unresolved"},
                "Foreign scope waiver",
            )
            proof["maritime"] = leg
            retired = {"scope_or_transport", "page_scope_unresolved"}
    open_issues = issues - retired
    unaccounted = open_issues - _WALL - (_CELL & set(cells["local_only_reasons"]))
    if cells["blockers"] and retired and unaccounted - set(cells["blockers"]) <= _TABLE:
        scoped = later_components.select(s, p, m, o, row, proof, decision)
        if scoped is not cells:
            _later_observations(
                p, m, o, s.ev.corpus.page(k), cells, scoped, proof["function"], decision
            )
            unaccounted -= set(cells["blockers"])
            proof["cells"] = cells = scoped
    if cells["blockers"] and not retired and role in _PRECISE[p["role"]]:
        separate = _check_separate(
            inputs, index, k, p, m, o, row, review, decision, cells, issues, unaccounted
        )
        if separate:
            data, receipt = separate
            proof.update(receipt)
            return data, []
    if cells["blockers"] or not unaccounted <= _TABLE:
        return None, sorted(open_issues)
    tables = track_scope.analyze(p, m, o, attribute=review)
    proof["tables"] = tables
    if not unaccounted <= set(tables["local_only_reasons"]):
        return None, sorted(open_issues)
    page = s.ev.corpus.page(k)
    replay = (index, page) if p["role"] == "F" and p["split"] == "train" else None
    certify._anchors(replay, p, m, o, row)
    if decision:
        style = attribute_style.analyze(p, m, o, decision, page)
        if style["blocks"]:
            return None, sorted(open_issues | set(style["blocks"]))
    if "later_components" not in cells and open_issues & _WALL == {"substantial_overlap_pairs"}:
        evidence = joint_allocation.analyze_lazy(
            m,
            p,
            page,
            assets=lambda: (s.ev.corpus.image(k), s.ev.vec.get(k)),
            observation=o,
        )
        check(
            evidence["training_approved"] is evidence["reuse_approved"] is False
            and evidence["proposal_sha256"] == p["proposal_sha256"]
            and evidence["resolved"] is (evidence["alternate"] is not None),
            "Detached wall measurement",
        )
        proof["wall"] = evidence
        if evidence["resolved"] and (
            p["form_style"] == "borderless_overlay"
            or (decision and decision["form_style"] == "borderless_overlay")
        ):
            return None, ["borderless_conflict"]
    data, pending = _project(
        p, m, o, row, page, proof, review, role, decision, inputs.packets[p["pdf_id"]], s
    )
    if pending == ["erased_maritime_evidence"]:
        return None, sorted(issues | set(pending))
    if "target_sha256" in proof:
        proof.update(issues=sorted(issues), retired=sorted(issues & retired))
    return data, pending


def _trace(item, trace, row, expected, pending, payload, data, final):
    _equal(
        trace,
        dict(
            sha256=row["sha256"],
            page_index=row["page_index"],
            proposal_sha256=row["proposal_sha256"],
            proof=expected,
            remaining=pending,
            training_approved=False,
        ),
        "Substituted, incomplete or stale proof",
    )
    check(
        item["remaining"] == pending
        and bool(pending) == (data is None) == (payload is None)
        and (item["scope"] == "held") == bool(pending),
        "Inconsistent issue disposition",
    )
    if payload is not None:
        actual = _local(row, payload, expected, final)
        _equal(actual, data, "Missing, invented or altered cell observation")


def _tally(stats, row, proof, pending, payload):
    check((payload is None) is bool(pending), "Held or missing target in local tally")
    cuts = ("all", row["annotation_lane"], row["role"])
    if payload is None:
        reasons = ["held/" + r for r in pending]
        for cut in cuts:
            stats[cut].update(reasons)
        return
    # Read the actual delivered mask independently of the writer's proof count.
    control = payload["targets"]["conditioning"]
    role = control["values"]["page_role"]
    active = control["mask"]["page_role"]
    veto = proof["masked_role"]
    check(
        active is (role is not None)
        and role == proof["controls"]["role"]
        and type(veto) is bool
        and not (veto and active),
        "Inconsistent local role mask or dependency veto",
    )
    labels = ["isolated/" + v for v in proof["issues"]]
    labels.extend("erased_track/" + v for v in proof["erased_tracks"])
    if proof.get("function"):
        labels.append("function/" + str(proof["function"]["function"]))
    if proof.get("wall"):
        labels.append("wall/" + proof["wall"]["reason"])
    for cut in cuts:
        c = stats[cut]
        c["taken"] += 1
        c["with_exclusions"] += int(bool(proof["erased"]))
        c["erased_cells"] += len(proof["erased"])
        c["masked_page_role"] += int(not active)
        c["dependency_vetoed_page_role"] += int(veto)
        c.update(labels)


def _source(inputs, k, p, m, o, ref, row, final):
    s = inputs.s
    expected = dataset.source_info(inputs, k)
    expected.update(training_approved=bool(final and row["route"] == "joint"))
    _equal(
        {f: row[f] for f in expected},
        expected,
        "Wrong audit identity or inherited permission",
    )
    _equal(row["observation"], ref, "Changed observation range")
    packet = inputs.packets[p["pdf_id"]]
    _equal(
        o["screen"],
        screen.screen(p, s.members[k], m, packet),
        "Changed structural screen",
    )
    _equal(
        o["scope"],
        page_scope.analyze(p, packet, o["packet"]),
        "Changed page membership",
    )
    check(
        row["stage2_screen"] == o["screen"]["blocks"]
        and row["proposal_sha256"] == o["proposal_sha256"] == p["proposal_sha256"],
        "Detached local source evidence",
    )
    for group, field in (
        (s.attributes, "attribute_call_id"),
        (s.checks, "review_call_id"),
        (s.pairs, "pair_call_id"),
    ):
        _equal(
            row[field],
            group[k]["call_id"] if k in group else None,
            "Detached review receipt",
        )


def _audit(obs, base, meta, att, local, src, final):
    inputs = obs.inputs
    s = inputs.s
    prior = meta["files"].copy()
    new = src["files"].copy()
    manifest = _rows(base, "manifest.jsonl", prior)
    index = _rows(local, "index.jsonl", new)
    check(
        manifest.keys() == index.keys() == inputs.pages.keys(),
        "Missing or foreign local source",
    )
    certify._measurements(manifest, inputs.pages)
    _equal(
        Counter(r["route"] for r in manifest.values()),
        meta["routes"],
        "Changed base routes",
    )
    routes = Counter(i["scope"] for i in index.values())
    _equal(routes, src["routes"], "Changed local routes")
    roles = page_resolution.prepare(inputs)
    anchors = anchor_roles.Index(s.plan, s.proposals)
    report = bill_coverage.Report(s)
    measures = coverage.Coverage()
    population = Counter()
    stats = defaultdict(Counter)
    stream = iter(obs.rows())
    seen = set()
    for number, keys in enumerate(inputs.blocks):
        inherited = _Slices(base, number, prior)
        extra = _Slices(local, number, new)
        for k in keys:
            record = next(stream, None)
            check(
                record is not None and record[0] == k and k not in seen,
                "Lost or repeated audit page",
            )
            _, m, o, ref = record
            seen.add(k)
            p, row, item = s.proposals[k], manifest[k], index[k]
            _entry(row, item, base.name, local.name, True)
            _source(inputs, k, p, m, o, ref, row, final)
            kind = item["scope"]
            recipient = row
            if kind == "base":
                payload = inherited.read(row["route"], k, item["target"])
                replay = (
                    (anchors, s.ev.corpus.page(k))
                    if p["split"] == "train" and p["role"] == "F"
                    else None
                )
                certify._validate(inputs, replay, p, m, o, row, payload, final)
                data = payload["targets"]
                population.update(("layouts", "layout/" + row["role"]))
                if row["training_approved"]:
                    population["joint/" + row["role"]] += 1
            else:
                trace = extra.read("proofs", k, item["trace"])
                payload = extra.read("cells", k, item["target"]) if kind == "local" else None
                proof = {}
                data, pending = _review(inputs, roles, anchors, k, p, m, o, row, proof)
                _trace(item, trace, row, proof, pending, payload, data, final)
                _tally(stats, row, proof, pending, payload)
                if payload is not None:
                    recipient = dict(row, route="conditional_cells", target=item["target"])
            measures.add(recipient, payload)
            report.observe(k, p, row, data, scope=kind)
        inherited.finish()
        extra.finish()
    check(
        next(stream, None) is None and seen == set(s.work) and not prior,
        "Unaccounted page or base file",
    )
    for k in manifest.keys() - seen:
        row = manifest[k]
        source = dataset.source_info(inputs, k)
        _equal(
            row,
            dict(source, route=source["source_decision"], target=None),
            "Changed excluded source",
        )
        _entry(row, index[k], base.name, local.name, False)
        report.observe(k, s.proposals.get(k), row, None, scope="held")
    _equal(population, att["population"], "Divergent certified base population")
    check(
        routes["local"] == stats["all"]["taken"] and routes["base"] == population["layouts"],
        "Mismatched issued population",
    )
    _equal(stats, src["counts"], "Incorrect exception counts")
    coverage_bill = report.export()
    issued = coverage_bill["breakdown"]["eligible"]["combined"]["tiers"]["issued"]
    check(
        issued["pages"] == routes["local"] + routes["base"],
        "Inconsistent bill coverage",
    )
    for name, value in (
        ("coverage.jsonl", measures.report()),
        ("bills.jsonl", coverage_bill),
    ):
        check(
            read_checked(local / name, new.pop(name)) == encode(value),
            "Divergent coverage report",
        )
    check(not new, "Unvisited local file")
    return dict(
        routes=dict(routes),
        issued=issued,
        local_counts=dict(stats["all"]),
        reviewed=routes["local"] + routes["held"] - (len(manifest) - len(seen)),
        primary=len(manifest),
    )


def run(mode, through, digest, final):
    pins = code(*modules())
    obs, base, meta, att, local, src = _open(through, digest, final)
    results = _audit(obs, base, meta, att, local, src, final)
    _equal(meta["census"], dataset.inventory(obs.inputs, through, final), "Census drift")
    for name, pin in src["parents"].items():
        parent = meta if name == base.name else att
        check(
            read_checked(ROOT / name / "summary.json", pin) == encode(parent)
            and _files(ROOT / name) == parent["files"].keys(),
            "Changed parent or unindexed file",
        )
    check(
        code(*modules()) == pins
        and _files(local) == src["files"].keys()
        and read_checked(local / "summary.json", digest) == encode(src),
        "Archive or code changed during read-back",
    )
    dest = directory(through, final)
    if dest.exists():
        check(not _files(dest), "Unexpected audit output file")
    receipt = publish(
        mode,
        dest,
        {},
        code=pins,
        parents={local.name: digest, **src["parents"]},
        through=through,
        final=final,
        counts=results,
        protocol=_PROTOCOL,
        use="local_scope_integrity_only",
        field_supervision_approved=False,
        unrestricted_training=False,
        transfer_certified=False,
    )
    print(json.dumps(dict(receipt=receipt, routes=results["routes"], issued=results["issued"])))


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--sha256", dest="digest", required=True)
    parser.add_argument("--final", action="store_true")
    run(**vars(parser.parse_args()))
