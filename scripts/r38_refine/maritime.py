"""Independent visible maritime leg on a disputed first sheet, for local cells only.

A multimodal face can have a named vessel and two different, populated ports.
The first reader's transport enum has no value for this combination. This
proof leaves that claim, packet, parent route and permission bits untouched.
Require two exact role and ownership readings plus separate, pixel-bound AI
visual review. The second reader did not answer a transport question. No
vote can resolve the bill's commercial truth or certify a document type.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict

import cv2
import numpy as np

from scripts.r38_supervision import controls, deskew, frames
from scripts.r38_supervision.store import PARENT, ROOT, address, check, encode, read_checked, sha

from . import page_resolution, page_scope, recheck, role_review

VISUAL = "a9c9fcd4829450cc7e9e055b5623919a0c140f65ee68617fa59b10b4d84d7e23"
_REQUIRED = {"port_loading", "port_discharge"}
_VESSEL = {"vessel_only", "vessel_voyage"}
_REVIEWED = _REQUIRED | _VESSEL | {"document_title"}
_RIDERS = {"hybrid_rider", "continuation_rider"}
_BLOCKS = ["page_scope_unresolved", "scope_or_transport"]
_DENY = (
    "training_approved",
    "transfer_approved",
    "reuse_approved",
    "identity_certified",
    "loss_mask",
    "inheritance_allowed",
    "conditioning_allowed",
)


def modules():
    return [
        sys.modules[__name__],
        page_scope,
        page_resolution,
        recheck,
        role_review,
        controls,
        frames,
        deskew,
    ]


def _receipt(k, p):
    # This file is evidence, not an allow-list. A new source or proposal
    # without its own bound visual inspection supplies no positive claim.
    data = read_checked(ROOT / "maritime_review.jsonl", VISUAL)
    found = [r for r in map(json.loads, data.splitlines()) if address(r) == k]
    check(len(found) <= 1, "Duplicate visual inspection")
    if not found or found[0]["proposal_sha256"] != p["proposal_sha256"]:
        return None
    r = found[0]
    call = p["attempts"][-1]
    check(
        r["source"] == "ai_visual_crops"
        and r["selection"] == PARENT
        and r["raster_sha256"] == p["raster_sha256"]
        and r["native_record_sha256"] == p["native_ref"]["record_sha256"]
        and r["first_call_id"] == call["call_id"]
        and r["first_response_sha256"] == call["response_sha256"]
        and r["training_approved"] is r["identity_certified"] is r["reuse_approved"] is False,
        "Unbound visual inspection",
    )
    return (
        r
        if r["visible"]
        == dict(
            bill_or_waybill_heading=True,
            named_vessel=True,
            entered_loading=True,
            entered_discharge=True,
        )
        else None
    )


def _pixels(corpus, k, p, inspection):
    """Replay the four-corner crop protocol on the authenticated source raster."""
    source = corpus.db.selected[k]
    check(
        address(source) == k and source["raster_sha256"] == inspection["raster_sha256"],
        "Wrong maritime raster",
    )
    image = cv2.cvtColor(deskew.rectify(frames.image(source), p), cv2.COLOR_BGR2GRAY)
    h, w = image.shape
    check([w, h] == list(p["deskew_wh"]), "Changed maritime frame")
    crops = []
    for r in p["regions"]:
        if r["semantic_role"] not in _REVIEWED:
            continue
        x0, y0, x1, y1 = np.rint(np.array(r["box_norm_canonical"]) * [w, h, w, h]).astype(int)
        check(0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h, "Invalid inspected crop")
        crop = image[y0:y1, x0:x1]
        crops.append(
            dict(
                region_id=r["id"],
                proposed_role=r["semantic_role"],
                crop_hw=list(crop.shape),
                gray_sha256=sha(crop.tobytes()),
            )
        )
    check(crops == inspection["crops"], "Changed visual evidence")


def _bind(p, m, o, row, page, packet, review, inputs):
    k = address(row)
    s = inputs.s
    member = s.members[k]
    refs = m["semantic"]["refs"]
    binding = review["binding"]
    check(
        page_resolution._permitted(s, k, "F") == p
        and s.checks[k] == review
        and k not in s.focus
        and inputs.packets[p["pdf_id"]] == packet
        and k == address(m) == address(o) == address(refs) == address(binding)
        and k == (page["source_sha256"], page["source_page_index"])
        and member["owner"] == list(k)
        and member["logical_index"]
        == row["logical_index"]
        == p["page_index"]
        == page["page_index"]
        == 0
        and member["annotation_lane"]
        == row["annotation_lane"]
        == refs["arm"]
        == o["annotation_lane"]
        and all(
            row[x] == member[x] == refs[x]
            for x in ("split", "split_group_id", "isolation_group_id")
        )
        and p["proposal_sha256"]
        == row["proposal_sha256"]
        == refs["proposal_sha256"]
        == binding["proposal_sha256"]
        == o["proposal_sha256"]
        == m["proposal_sha256"]
        and binding["raster"] == p["raster_sha256"] == row["raster_sha256"]
        and binding["selection"] == PARENT
        and binding["task"] == recheck.TASK
        and row["review_call_id"]
        == refs["call_id"]
        == review["call_id"]
        > p["attempts"][-1]["call_id"]
        and refs["review_sha256"] == sha(encode(review))
        and controls._raw_hash(page)
        == p["native_ref"]["record_sha256"]
        == row["native_record_sha256"]
        == refs["native_record_sha256"]
        and page == s.plan.corpus.page(k)
        and row["measurement"]["sha256"] == sha(encode(m))
        and row["observation"]["sha256"] == sha(encode(o))
        and m["training_approved"] is o["training_approved"] is review["training_approved"] is False
        and page_scope.analyze(p, packet, o["packet"]) == o["scope"],
        "Detached maritime scope or evidence",
    )
    recheck.authorize(s.plan, k, page, p)


def _later(s, owner, sheet):
    """Only contradictory or missing evidence can affect this decision.

    An exact re-used terms image supplies no content or permission. Neither
    these occurrences nor a positive rider can support the maritime claim.
    """
    if sheet["artwork"] != "primary":
        return (
            sheet["artwork"] == "repeat"
            and sheet["role"] == "L"
            and sheet["stage_status"] == "sequence_only"
        )
    k = sheet["source_sha256"], sheet["source_page_index"]
    if sheet["role"] not in ("L", "R"):
        return False
    q = page_resolution._permitted(s, k, sheet["role"])
    a, b = s.members[k], s.members[owner]
    pair = s.pairs.get(k)
    check(
        all(
            a[h] == b[h]
            for h in (
                "owner",
                "split_group_id",
                "isolation_group_id",
                "split",
                "annotation_lane",
                "pdf_id",
            )
        )
        and sheet["proposal_sha256"] == q["proposal_sha256"]
        and q["page_index"] == sheet["page_index"] == a["logical_index"]
        and q["page_role"] == sheet["local_role"],
        "Unbound later sheet",
    )
    if (
        q["reader_errors"]
        or q["stratum"] == "exposed"
        or q["transport"] not in ("ocean", None)
        or "non_ocean_ocr_cue" in q["review_reasons"]
        or not pair
        or pair["errors"]
        or not pair["parsed"]
        or pair["status"] != "answered"
        or sheet["identity_support"] == "conflict"
        or sheet["same_shipment"] is False
        or sheet["relationship"] == "repeat"
    ):
        return False
    check(
        pair["call_id"] == sheet["pair_call_id"] == q["sequence_check"]["call_id"]
        and address(pair["binding"]) == k
        and tuple(pair["binding"]["first_page"][:2]) == owner
        and pair["parsed"]["page_role"] == sheet["pair_role"]
        and pair["parsed"]["same_shipment"] is sheet["same_shipment"]
        and pair["parsed"]["relationship"] == sheet["relationship"],
        "Detached later-page comparison",
    )
    allowed = _RIDERS if sheet["role"] == "R" else {"legal_terms"}
    if q["page_role"] not in allowed or sheet["pair_role"] not in allowed:
        return False
    other = s.checks.get(k)
    if other is not None:
        check(
            address(other["binding"]) == k
            and other["binding"]["proposal_sha256"] == q["proposal_sha256"]
            and other["training_approved"] is False,
            "Unbound later review",
        )
        if (
            other["errors"]
            or not other["decisions"]
            or other["decisions"]["page_role"] not in allowed
        ):
            return False
    if sheet["role"] == "L":
        return (
            sheet["relationship"] in ("other", None)
            and "entered_cargo_on_terms" not in sheet["reasons"]
        )
    return (
        sheet["identity_support"] == "bill_field_match"
        and sheet["same_shipment"] is True
        and sheet["relationship"] == "continuation"
        and "no_distinct_body_entry" not in sheet["reasons"]
    )


def _packet(s, p, o, packet):
    face = packet["pages"][0]
    bill = o["packet"]["bill"]
    if (
        "non_ocean_review" not in packet["restrictions"]
        or set(packet["restrictions"])
        - {"disposition:boundary_review", "non_ocean_review", "sequence_only"}
        or face["role_support"] != "cited_face"
        or face["identity_support"] != "cover"
        or face["page_role"] != "cover_bl"
        or face["pair_call_id"] is not None
        or face["incomplete_bill_field"]
        or len(face["bill_field_citations"]) != 1
        or bill["reasons"] not in ([], ["no_single_start_target"])
        or (not bill["reasons"] and not (bill["historical_path_supported"] and bill["visibility"]))
    ):
        return False
    owner = address(p["native_ref"])
    return all(_later(s, owner, t) for t in packet["pages"][1:])


def _compact(text):
    return "".join(c for c in text.casefold() if c.isalnum())


def _heading(role, text):
    # Literal route declarations are necessary but never sufficient. Strip
    # only a parenthetical annotation attached to an already complete label.
    compact = _compact(text)
    if role == "document_title":
        return (
            "seawaybill" in compact
            or "multimodaltransportdocument" in compact
            or (
                "billoflading" in compact
                and any(t in compact for t in ("ocean", "multimodal", "combinedtransport", "mtd"))
            )
        )
    if role in _VESSEL:
        return _compact(text.partition("(")[0]) in {
            "vessel",
            "oceanvessel",
            "vesselvoyage",
            "vesselvoyageno",
            "vesselandvoyagenumber",
            "oceanvesselvoyno",
        }
    return compact == {"port_loading": "portofloading", "port_discharge": "portofdischarge"}[role]


def _confirmed(span, native, owner, decision, rid, kind):
    """Exact native line, Unicode offsets, owner and coarse/fine role in both reads."""
    i = span["native_idx"]
    raw = native[i]
    inner = dict(start=0, end=len(raw.text), kind=kind, region_id=rid)
    return (
        raw.proposed
        and raw.kind == ("clerk" if kind == "entry" else "static")
        and span["start"] == 0
        and span["end"] == len(raw.text)
        and span["first"] == dict(inner, mask="proposed")
        and span["second"] == inner
        and decision == [inner]
        and span["placement_status"] == span["ownership_status"] == "matched_proposal"
        and not span["reasons"]
        and owner["layout_supported"] is True
        and owner["region_id"] == rid
        and owner["kind"] == kind
        and owner["start"] == 0
        and owner["end"] == len(raw.text)
    )


def _anchors(p, m, o, page, decision):
    """Match one corroborated heading and each route cell in the inspected image."""
    native = role_review._lines(p, page)

    def fixed(r):
        return " ".join(native[i].text for i in r["static_line_ids"])

    first = p["regions"]
    second = {r["id"]: r for r in decision["regions"]}
    sections = {t["region_id"]: t for t in m["semantic"]["regions"]}
    check(
        set(sections) == set(second) == {r["id"] for r in first}
        and len(second) == len(first) == len(decision["regions"]),
        "Unbound maritime cells",
    )
    # Require the face structure as well. A carrier title and route table
    # alone can occur on a standalone annex or on shipping instructions.
    for name in ("shipper", "consignee", "cargo_canvas", "bl_number"):
        links = [r for r in first if r["semantic_role"] == name]
        if len(links) != 1:
            return None
        r = links[0]
        b = second[r["id"]]
        if (
            b["semantic_role"] != name
            or b["instance"] != "primary"
            or b["peer"] is not None
            or not (r["clerk_line_ids"] or r["mixed_line_ids"])
        ):
            return None
    ids = []
    for options in ({"document_title"}, _VESSEL, {"port_loading"}, {"port_discharge"}):
        cells = [r for r in first if r["semantic_role"] in options]
        if "document_title" in options:
            cells = [r for r in cells if _heading("document_title", fixed(r))]
        elif len([r for r in second.values() if r["semantic_role"] in options]) != 1:
            return None
        if len(cells) != 1:
            return None
        ids.append(cells[0])
    disputed = set(p["diagnostics"]["conflicting_native_ids"])
    disputed.update(
        t["native_idx"] for t in m["typography"]["lines"] if t["pdf_status"] == "text_disagrees"
    )
    disputed.update(
        t["native_idx"]
        for t in m["variation"]["evidence"]
        if "ocr_disagreement" in t["peer_group_counts"]
    )
    after = m["allocation"]["after"]
    disputed.update(after["polygon_center_outside"])
    overlap = {rid for pair in after["substantial_overlap_pairs"] for rid in pair}
    spans, owners = defaultdict(list), defaultdict(list)
    for t in m["semantic"]["spans"]:
        spans[t["native_idx"]].append(t)
    for t in o["local"]["owners"]["spans"]:
        owners[t["native_idx"]].append(t)
    pieces = {t["native_idx"]: t["spans"] for t in decision["ownership"]}
    claims, values = {}, set()
    for r in ids:
        rid, name = r["id"], r["semantic_role"]
        b, label = second[rid], sections[rid]
        if (
            rid in overlap
            or label["canonical_mask"] != "proposed"
            or label["fields"]["semantic_role"] != "matched_proposal"
            or b["semantic_role"] != name
            or b["instance"] != "primary"
            or b["peer"] is not None
            or r["mixed_line_ids"]
            or r["unresolved_line_ids"]
            or not _heading(name, fixed(r))
        ):
            return None
        captions, entries = r["static_line_ids"], r["clerk_line_ids"]
        if not captions or bool(entries) != (name != "document_title"):
            return None
        for kind, sequence in (("fixed", captions), ("entry", entries)):
            for i in sequence:
                if (
                    i in disputed
                    or len(spans[i]) != 1
                    or len(owners[i]) != 1
                    or not _confirmed(spans[i][0], native, owners[i][0], pieces[i], rid, kind)
                    or not role_review._inside(native[i].center, o["screen"]["boxes"][rid])
                ):
                    return None
        if entries:
            value = _compact(" ".join(native[i].text for i in entries))
            if value in values or not any(c.isalpha() for c in value):
                return None
            values.add(value)
        claims[name] = dict(region_id=rid, caption_ids=list(captions), entry_ids=list(entries))
    return claims


def analyze(p, m, o, row, page, packet, review, *, inputs):
    """Return local evidence or None. Malformed or detached evidence raises.

    Use only on sealed review rows from verified_inputs.Inputs. This does
    not certify layout, class, the sibling sequence, or training. Reapply
    every remaining structural, physical and semantic veto after this call.
    """
    if (
        row["route"] != "review"
        or row["role"] != "F"
        or row["annotation_lane"] not in {"development", "known_form"}
        or row["source_decision"] != "bill_measured"
        or row["use"] != "bill"
        or row["annotation_holds"]
        or row["training_approved"] is not False
        or row["transfer_approved"] is not False
        or row["target"] is not None
        or not set(_BLOCKS).issubset(row["blocks"])
        or p["stratum"] == "exposed"
        or p["reader_errors"]
        or p["raster_only"]
        or p["transport"] != "other"
        or p["page_role"] != "cover_bl"
        or "non_ocean_ocr_cue" in p["review_reasons"]
        or not all(page_scope._cited(p, attr) for attr in ("transport", "page_role"))
        or o["scope"]["blocks"] != ["scope_or_transport"]
        or o["scope"]["page_role"] is not None
        or "scope_or_transport" not in o["screen"]["blocks"]
        or {"mis_staged_page", "page_role_evidence", "entered_cargo_on_terms"} & set(row["blocks"])
        or not review
        or review["errors"]
        or review["status"] != "answered"
        or not review["decisions"]
        or m["comparison_derivation"]
        or m["targeted"]
        or not o["local"]
        or m["semantic"]["page_role"]["status"] != "matched_proposal"
        or review["decisions"]["page_role"] != "cover_bl"
    ):
        return None
    _bind(p, m, o, row, page, packet, review, inputs)
    k = address(row)
    if not _packet(inputs.s, p, o, packet):
        return None
    receipt = _receipt(k, p)
    if receipt is None:
        return None
    claims = _anchors(p, m, o, page, review["decisions"])
    if claims is None:
        return None
    _pixels(inputs.s.plan.corpus, k, p, receipt)
    evidence = dict(
        inspection_sha256=VISUAL,
        inspection_row_sha256=sha(encode(receipt)),
        raster_sha256=p["raster_sha256"],
        native_record_sha256=row["native_record_sha256"],
        first_call_id=receipt["first_call_id"],
        first_response_sha256=receipt["first_response_sha256"],
        review_call_id=review["call_id"],
        review_response_sha256=review["response_sha256"],
        review_sha256=m["semantic"]["refs"]["review_sha256"],
        packet_sha256=sha(encode(packet)),
        measurement_sha256=row["measurement"]["sha256"],
        observation_sha256=row["observation"]["sha256"],
        witness_regions=sorted(t["region_id"] for t in claims.values()),
        visible_leg=claims,
    )
    return dict(
        sha256=k[0],
        page_index=k[1],
        proposal_sha256=p["proposal_sha256"],
        stage="F",
        annotation_lane=row["annotation_lane"],
        owner=list(k),
        function="maritime_leg",
        resolved_role=None,
        remove_blocks=list(_BLOCKS),
        evidence=evidence,
        **dict.fromkeys(_DENY, False),
    )


def validate(p, m, o, row, page, packet, review, proof, *, inputs):
    """Reconstruct from the approved originals, never trusting a saved exception."""
    actual = analyze(p, m, o, row, page, packet, review, inputs=inputs)
    check(actual is not None and encode(actual) == encode(proof), "Unverified maritime evidence")


def survives(proof, excluded):
    """The local path must also withhold the page if isolation removes a witness."""
    check(
        proof["function"] == "maritime_leg"
        and proof["resolved_role"] is None
        and proof["remove_blocks"] == _BLOCKS
        and all(proof[k] is False for k in _DENY),
        "Unsupported maritime authority",
    )
    return set(proof["evidence"]["witness_regions"]).isdisjoint(excluded)
