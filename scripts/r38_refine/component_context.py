"""Source role for independently measured cover regions, never a page grant.

Build or verify against a final ml-postflight receipt. Only the listed typed,
positioned primary cells of the referenced ML record may use this context.
It cannot be broadcast to other cells, used for occupancy, joined to a table,
inherited or combined with other conditions to train a whole page.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

from scripts.r38_supervision import controls
from scripts.r38_supervision.store import (
    PARENT,
    ROOT,
    address,
    check,
    code,
    publish,
    read_checked,
)

from . import (
    allocation_support,
    attribute_identity,
    attribute_targets,
    cell_objections,
    component_scope,
    conditional_questions,
    defect_scope,
    first_sheet,
    local_controls,
    masks,
    ml_postflight,
    ml_release,
    page_scope,
    rejected_attributes,
)

# A cover has two parties and a document title and number. For the transport
# use the same vessel and port witnesses as attribute_identity._ocean. Do not
# require a cargo canvas here: cargo is exactly what may still be disputed.
_PORTS = {"port_discharge", "port_loading"}
_VESSEL = {"vessel_only", "vessel_voyage"}
_FACE = {"shipper", "consignee", "document_title", "bl_number"} | _PORTS
_ANCHORS = _FACE | _VESSEL


def _pins():
    return code(
        sys.modules[__name__],
        controls,
        *first_sheet.modules(),
        *ml_release.modules(),
        *ml_postflight.modules(),
    )


def _complete(row, p, doc):
    key = address(row)
    if not first_sheet._complete(key, p["n_pages"]):
        return False
    check(
        doc["owner"] == list(key)
        and all(
            doc[h] == row[h] for h in ("split", "split_group_id", "isolation_group_id", "pdf_id")
        )
        and doc["n_pages"] == doc["n_occurrences"] == doc["n_primary"] == p["n_pages"]
        and doc["pages"][0]["proposal_sha256"] == p["proposal_sha256"]
        and [
            (h["source_sha256"], h["source_page_index"], h["page_index"], h["artwork"])
            for h in doc["pages"]
        ]
        == [(key[0], j, j, "primary") for j in range(p["n_pages"])],
        "Detached original cover sequence",
    )
    return (
        doc["sequence_observed"] is True
        and not doc["n_reader_failed"]
        and doc["n_pages"] == doc["n_proposals"]
    )


def _scope(row, p, m, o, proof):
    cells = proof["cells"]
    if (
        "page_objections" not in cells
        or "localized_objections" in cells
        or "maritime" in proof
        or proof.get("function")
        or proof["alternate_sha256"]
        or row["alternate_sha256"]
        or (o["alternate"] and o["alternate"]["changes"])
        or m["targeted"]
        or o["scope"]["blocks"]
        or o["local"]["controls"]["blocks"]
        or set(o["scope"]["warnings"]) - {"lane_known_form"}
        or row["annotation_holds"]
        or row["annotation_lane"] not in ml_postflight._LANES
        or row["split"] not in ("train", "expansion")
        or p["stratum"] in ("sparse_review", "exposed")
        or p["reader_errors"]
        or p["transport"] != "ocean"
        or p["use"] != "bill"
        or p["page_index"] != 0
        or row["page_index"] != 0
        or row["logical_index"] != 0
        or row["role"] != "F"
        or not proof["masked_role"]
    ):
        return False
    history = cell_objections.conflicts(o)
    if history and (history["withhold_page_role"] or history["page_role_conflict"]):
        return False
    packet = o["packet"]
    return (
        packet["owner"] == p["split_binding"]["owner"] == list(address(row))
        and packet["role"] == p["role"] == "F"
        and packet["bill"]["packet_identity"] == "cover"
        and packet["bill"]["packet_role"] == "cited_face"
        and p["page_role"]
        == o["scope"]["page_role"]
        == o["local"]["controls"]["controls"]["page_role"]
        == "cover_bl"
        and m["semantic"]["page_role"]
        == dict(
            first="cover_bl",
            second="cover_bl",
            status="matched_proposal",
            canonical_mask="proposed",
        )
        and all(page_scope._cited(p, k) for k in ("page_role", "transport"))
    )


def _anchors(semantic, live):
    """Neither an erased peer nor a second vessel slot can resolve a duplicate."""
    claims = defaultdict(list)
    for r in semantic["regions"]:
        a, b = r["first"], r["second"]
        if not b:
            return None
        name = a["semantic_role"]
        if b["peer"] in live:
            return None
        if name != b["semantic_role"] and {name, b["semantic_role"]} & _ANCHORS:
            return None
        if name in _ANCHORS:
            claims[name].append(r["region_id"])
    if not (claims.keys() >= _FACE and len(claims.keys() & _VESSEL) == 1):
        return None
    if any(len(ids) != 1 or ids[0] not in live for ids in claims.values()):
        return None
    return {role: ids[0] for role, ids in claims.items()}


def _citations(p, m, o, clean, anchors):
    """An intact printed title and an independent route citation must survive.

    Resolve entire native lines, so a supported fragment never speaks for
    a disputed or differently placed piece of the same line.
    """
    lines = defaultdict(list)
    for atom in o["local"]["owners"]["spans"]:
        lines[atom["native_idx"]].append(atom)
    allowed = clean - defect_scope._unsafe_lines(p, m)
    out = {}
    for name, roles in (("page_role", {"document_title"}), ("transport", _PORTS | _VESSEL)):
        ids = []
        regions = {anchors[h] for h in roles if h in anchors}
        for idx in sorted(attribute_identity._ids(p, name) & allowed):
            pieces = lines[idx]
            if not pieces or any(
                a["reasons"] or not a["layout_supported"] or a["region_id"] not in regions
                for a in pieces
            ):
                continue
            if name == "page_role":
                if len(pieces) != 1 or pieces[0]["kind"] != "fixed":
                    continue
            elif any(a["kind"] not in {"fixed", "entry"} for a in pieces):
                continue
            ids.append(idx)
        if not ids:
            return None
        out[name] = ids
    return out


def _witness(s, row, m, o, proof, data, positions):
    key = address(row)
    p = s.proposals[key]
    if not _scope(row, p, m, o, proof):
        return None
    review = s.attributes.get(key)
    decision, blocks, _ = attribute_targets.decide(p, o, review)
    if not decision or blocks != {"attribute_compound"} or decision["missing"] != []:
        return None
    check(review["call_id"] == row["attribute_call_id"], "Detached component review")
    if not _complete(row, p, s.docs[row["pdf_id"]]):
        return None
    cells = proof["cells"]
    component_scope.validate(cells, data)
    erased = set(proof["erased"])
    disputed = {r["id"] for r in decision["regions"] if r["basis"] == "compound"}
    if not disputed <= erased:
        return None
    rows = {rid: data["regions"][i] for i, rid in enumerate(data["region_order"])}
    unsafe, _, clean = local_controls._dependencies(p, m, o, rows, erased, None)
    rejected, _ = rejected_attributes.conflicts(o)
    live = (set(cells["independent_primaries"]) & positions.keys()) - unsafe - set(rejected)
    anchors = _anchors(m["semantic"], live)
    if not anchors:
        return None
    citations = _citations(p, m, o, clean, anchors)
    if not citations:
        return None
    page = s.ev.corpus.page(key)
    check(controls._raw_hash(page) == row["native_record_sha256"], "Detached native page")
    frame = allocation_support.prepare(p, m, o, row, data, proof, page)
    check(
        not frame.moved
        and live <= frame.eligible
        and live <= frame.centers.keys()
        and live.isdisjoint(erased | disputed | set(cells["blocked_regions"])),
        "Detached independent geometry",
    )
    for r, sem in zip(p["regions"], m["semantic"]["regions"], strict=True):
        rid = r["id"]
        if rid not in live:
            continue
        token = positions[rid]
        check(
            sem["region_id"] == rid
            and sem["second"]["instance"] == "primary"
            and sem["second"]["peer"] is None
            and [token[h] for h in masks.XY] == frame.boxes[rid]
            and all(
                token[h] == rows[rid]["values"][h] == r[h] == sem["first"][h] == sem["second"][h]
                and sem["fields"][h] == "matched_proposal"
                for h in ("semantic_role", "region_kind")
            ),
            "Detached primary region",
        )
    for span in m["semantic"]["spans"]:
        rid = span["first"]["region_id"]
        if rid in live:
            check(
                span["placement_status"] == "matched_proposal"
                and span["second"]["region_id"] == rid,
                "Disputed primary placement",
            )
    return dict(region_ids=sorted(live), anchors=anchors, citations=citations)


def _records(root, meta):
    """Retain just the approved primary identifiers and six spatial/type fields."""
    archive = ml_postflight._Archive(root, meta)
    result = {}
    i = 0
    for ref, _ in archive.rows("index.jsonl"):
        if ref["target"] is None:
            continue
        payload = archive.pop("fields", ref["target"], i)
        i += 1
        if ref["scope"] != "local" or ref["logical_index"] != 0:
            continue
        ident = {k: ref[k] for k in ml_postflight._IDS}
        data = ml_postflight._payload(
            payload, ident, "ml", "conditional_fields", True, ref["trace"]["sha256"]
        )
        if any(data["conditioning"]["mask"].values()):
            continue
        fields = (*masks.XY, "semantic_role", "region_kind")
        keep = {}
        for j, rid in enumerate(data["region_order"]):
            t = data["regions"][j]
            if all(t["mask"][k] for k in fields):
                keep[rid] = {k: t["values"][k] for k in fields}
        if keep:
            key = address(ref)
            check(key not in result, "Repeated candidate")
            result[key] = (ident, ref["target"]["sha256"], keep)
    check(i == meta["counts"]["all"]["pages"], "Missing learning records")
    return result


def _collect(candidates, obs, pages):
    out = {}
    for row, item, m, o, proof, data in pages:
        key = address(row)
        if key not in candidates:
            continue
        ident, pin, positions = candidates.pop(key)
        check(
            item["scope"] == "local" and all(row[k] == v for k, v in ident.items()),
            "Detached context parent",
        )
        witness = _witness(obs.inputs.s, row, m, o, proof, data, positions)
        if witness:
            out[key] = dict(
                **ident,
                target_sha256=pin,
                local_proof_sha256=item["trace"]["sha256"],
                source_role="cover_bl",
                source_role_mask=True,
                component_context_approved=True,
                training_approved=False,
                joint_conditioning_approved=False,
                inventory_approved=False,
                packet_inheritance_approved=False,
                transfer_approved=False,
                text_reuse_approved=False,
                clerk_approved=False,
                **witness,
            )
    check(not candidates, "Missing source for context")
    return [out[k] for k in sorted(out)]


def run(mode, through, digest):
    """Pin the separate consumer receipt before opening or issuing anything."""
    check(type(through) is int and through > 0 and mode in {"build", "verify"}, "Bad cut")
    pins = _pins()
    post = ml_postflight.directory(through, True)
    receipt = json.loads(read_checked(post / "summary.json", digest))
    ml = ml_release.directory(through, True)
    parent = receipt["parents"][ml.name]
    check(ml_postflight.run("verify", through, parent, True) == digest, "Mismatched postflight")
    source = json.loads(read_checked(ml / "summary.json", parent))
    check(
        source["code"] == code(*ml_release.modules()) and receipt["selection_sha256"] == PARENT,
        "Stale learning producer",
    )
    candidates = _records(ml, source)
    cert = conditional_questions.audit.directory(through, True)
    local_pin = receipt["parents"][cert.name]
    _, obs, base, meta, local, prior = conditional_questions._open(through, local_pin, True)
    pages = conditional_questions._pages(obs, base, meta, local, prior, True)
    rows = _collect(candidates, obs, pages)
    check(pins == _pins(), "Changed context producer")
    for name, h in {post.name: digest, **receipt["parents"]}.items():
        read_checked(ROOT / name / "summary.json", h)
    counts = dict(
        covers=len(rows),
        regions=sum(len(r["region_ids"]) for r in rows),
        lanes=dict(Counter(r["annotation_lane"] for r in rows)),
        groups=len({r["isolation_group_id"] for r in rows}),
    )
    root = ROOT / f"component-context-{through:05d}"
    check(
        not root.is_symlink()
        and (
            not root.exists() or ml_postflight._inventory(root) <= {"index.jsonl", "summary.json"}
        ),
        "Foreign context file",
    )
    pin = publish(
        mode,
        root,
        dict(index=rows),
        protocol="r38_component_context_v1",
        through=through,
        parents={post.name: digest, ml.name: parent, cert.name: local_pin},
        use="listed_primary_regions_only",
        code=pins,
        counts=counts,
        joint_conditioning_approved=False,
        transfer_certified=False,
    )
    print(json.dumps(dict(receipt=pin, counts=counts), sort_keys=True))
    return pin


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--sha256", dest="digest", required=True)
    run(**vars(parser.parse_args()))
