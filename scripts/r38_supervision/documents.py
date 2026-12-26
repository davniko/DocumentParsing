"""Reconcile private R38 proposals without filling unknowns or issuing targets.

The caller supplies the pinned NativeIndex, checked split-page table and any
subset of hash-bound page proposals. Joins use ORIGINAL source and ordinal.
Only the ordered native occurrence list defines document sequence. In particular
a missing legal page is never fetched by following a duplicate to a peer.
"""

from __future__ import annotations

from collections import Counter

from pydantic import TypeAdapter

from .reader_schema import Observation
from .store import address, check, encode, sha

_ROLES = {"F": {"cover_bl"}, "R": {"continuation_rider", "hybrid_rider"}, "L": {"legal_terms"}}
_COVER = ("doc_type", "carrier_tier", "negotiability", "transport")
_FIELDS = (*_COVER, "capture_profile", "page_role")
_TYPES = {k: TypeAdapter(Observation.model_fields[k].annotation) for k in _FIELDS}
_SPLIT = ("split_group_id", "isolation_group_id", "disposition", "development_eligible")
_PASS = "checks_passed_pending_audit"


def _origin(page):
    return page["source_sha256"], page["source_page_index"]


def _check_binding(db, doc, member, split):
    key = _origin(member)
    indexed = db.pages[key]
    selected = db.selected[key]
    check(
        address(split) == address(indexed) == address(selected) == key
        and indexed["pdf_id"] == doc["pdf_id"]
        and indexed["logical_index"] == member["page_index"]
        and indexed["raster_sha256"] == member["raster_sha256"] == selected["raster_sha256"]
        and all(split[k] == selected[k] == doc[k] for k in ("split", "owner", "use"))
        and split["role"] == member["role"] == selected["role"]
        and selected["artwork"] == "primary"
        and selected["group_id"] == doc["group_id"]
        and split["training_approved"] is selected["training_approved"] is False
        and split["development_eligible"] is (split["disposition"] == "development")
        and bool(split["split_group_id"])
        and bool(split["isolation_group_id"]),
        "Detached split, ownership or primary evidence",
    )
    if split["split"] == "val":
        check(split["disposition"] == "historical_validation", "Validation reassignment")


def _read(db, key, proposal):
    """Treat corrupted joins as errors, and explicit reader failures as observations."""
    check(
        sha(encode({k: v for k, v in proposal.items() if k != "proposal_sha256"}))
        == proposal["proposal_sha256"],
        "Changed proposal digest",
    )
    raw = db.get(key)
    check(
        _origin(proposal) == key
        and proposal["training_approved"] is False
        and all(proposal[k] == v for k, v in raw.items() if k != "ocr_lines"),
        "Proposal belongs to a different source, frame or occurrence",
    )
    failed = bool(proposal["reader_errors"])
    status = proposal["stage_status"]
    check(
        status in {"reader_failed", "needs_review", _PASS}
        and failed == (status == "reader_failed")
        and failed == (proposal["reader_evidence"] is None)
        and isinstance(proposal["review_reasons"], list)
        and all(isinstance(s, str) and s for s in proposal["review_reasons"])
        and not (status == _PASS and proposal["review_reasons"]),
        "Inconsistent reader result",
    )
    lines = {r["native_idx"] for r in raw["ocr_lines"] if r["text"].strip()}
    values = {}
    for name in _FIELDS:
        value = _TYPES[name].validate_python(proposal[name], strict=True)
        mask = proposal["masks"]["controls"][name]
        proof = None if failed else proposal["reader_evidence"][name]
        check(
            mask in {"unresolved", "proposed"} and (not failed or value is None),
            "Invalid proposal control mask",
        )
        if value is None:
            check(mask == "unresolved" and proof is None, "Evidence on missing value")
            continue
        check(
            proof is not None
            and isinstance(proof["observation"], str)
            and proof["observation"].strip(),
            "Unsupported proposal control",
        )
        ids = proof["line_ids"]
        check(
            isinstance(ids, list)
            and all(type(i) is int and i in lines for i in ids)
            and len(ids) == len(set(ids))
            and (name not in _COVER or ids),
            "Missing or detached control evidence",
        )
        # No text is copied. The page digest and native indices address it.
        values[name] = dict(value=value, line_ids=list(ids), mask=mask)
    return values


def _page(db, member, proposal):
    item = {**member, "proposal_sha256": None, "controls": {}, "review_reasons": []}
    if member["artwork"] != "primary":
        check(
            member["role"] == "L"
            and member["artwork"] in {"repeat", "reserved"}
            and proposal is None
            and "raster_sha256" not in member,
            "Illegal artwork reuse",
        )
        item["stage_status"] = "sequence_only"
        item["review_reasons"] = ["sequence_only:" + member["artwork"]]
        return item
    key = _origin(member)
    item["native_record_sha256"] = db.pages[key]["record_sha256"]
    if proposal is None:
        item.update(stage_status="unrequested", review_reasons=["no_page_proposal"])
        return item
    item.update(
        controls=_read(db, key, proposal),
        stage_status=proposal["stage_status"],
        proposal_sha256=proposal["proposal_sha256"],
        review_reasons=list(proposal["review_reasons"]),
    )
    if item["stage_status"] == "reader_failed":
        item["review_reasons"].append("reader_failed")
    elif item["stage_status"] == "needs_review" and not item["review_reasons"]:
        item["review_reasons"].append("page_review")
    return item


def _proposed(page, name):
    evidence = page["controls"].get(name)
    return evidence["value"] if evidence and evidence["mask"] == "proposed" else None


def _controls(doc, pages, review):
    """No voting across pages. Later pages can contradict but never fill a cover."""
    whole = doc["use"] == "bill"
    if not whole:
        review.add("restricted_scope:" + doc["use"])
    sequence = []
    for page in pages:
        role = _proposed(page, "page_role")
        if role and page["role"] != "reference" and role not in _ROLES[page["role"]]:
            review.add(f"page[{page['page_index']}]:role_conflict")
            role = None
        sequence.append(role)
    non_ocean = any(
        ("transport" in page["controls"] and page["controls"]["transport"]["value"] != "ocean")
        or {"non_ocean_ocr_cue", "non_ocean_transport"}.intersection(page["review_reasons"])
        for page in pages
    )
    if non_ocean:
        review.add("transport:non_ocean_review")
    valid_cover = whole and sequence[0] == "cover_bl" and not non_ocean
    controls = dict(
        n_pages=len(pages) if whole else None, page_role_sequence=sequence if whole else None
    )
    if whole and None in sequence:
        review.add("page_role_sequence:unknown")
    for field in (*_COVER, "capture_profile"):
        candidate = _proposed(pages[0], field) if valid_cover else None
        values = {p["controls"][field]["value"] for p in pages if field in p["controls"]}
        if len(values) > 1:
            review.add(field + ":conflict")
            candidate = None
        # A page's capture can be different from its siblings (scan with
        # a digital rider). Never label the entire packet from that page.
        if field == "capture_profile" and any(_proposed(p, field) is None for p in pages):
            candidate = None
        if whole and candidate is None:
            review.add(field + ":unknown")
        controls[field] = candidate
    masks = {k: ("proposed" if v is not None else "unresolved") for k, v in controls.items()}
    masks["page_role_sequence"] = [
        "proposed" if whole and role else "unresolved" for role in sequence
    ]
    for name in ("gold_r35_target", "clerk_style_fingerprint"):
        controls[name] = None
        masks[name] = "unresolved"
    return dict(**controls, masks=masks)


def _document(doc, split, pages):
    counts = Counter(p["stage_status"] for p in pages)
    primary = len(pages) - counts["sequence_only"]
    requested = primary - counts["unrequested"]
    review = {f"page[{p['page_index']}]:{reason}" for p in pages for reason in p["review_reasons"]}
    values = _controls(doc, pages, review)
    if not requested:
        status = "unrequested"
    elif counts["reader_failed"]:
        status = "reader_failed"
    elif requested != primary or counts["sequence_only"]:
        status = "incomplete"
    elif review:
        status = "needs_review"
    else:
        status = _PASS
    return {
        **doc,
        **{k: split[k] for k in (*_SPLIT, "family_group_id")},
        **values,
        "pages": pages,
        "stage_status": status,
        "review_reasons": sorted(review),
        "n_occurrences": len(pages),
        "n_primary": primary,
        "n_proposals": requested,
        "n_reader_failed": counts["reader_failed"],
        "review_status": None,
        "training_approved": False,
    }


def assemble(db, splits_by_key, proposals_by_key):
    """Return one review record per native document. No page is required to succeed."""
    check(
        db.pages.keys() == db.selected.keys() == splits_by_key.keys()
        and proposals_by_key.keys() <= db.pages.keys()
        and all(isinstance(r, dict) for r in proposals_by_key.values()),
        "Missing split or unexpected proposal address",
    )
    records = []
    seen = set()
    ids = set()
    for doc in db.documents:
        members = doc["pages"]
        reference = doc["owner"] is None
        check(
            members
            and doc["pdf_id"] not in ids
            and doc["training_approved"] is False
            and doc["use"] in {"bill", "local", "fixed"}
            and doc["sequence_observed"] is (not reference)
            and _origin(members[0])[0] == doc["source_sha256"]
            and members[0]["artwork"] == "primary",
            "Invalid native document",
        )
        if reference:
            check(
                doc["use"] == "fixed" and all(x["role"] == "reference" for x in members),
                "Invalid fixed reference",
            )
        else:
            check(
                list(_origin(members[0])) == doc["owner"]
                and members[0]["role"] == "F"
                and all(x["role"] in {"R", "L"} for x in members[1:])
                and [p["page_index"] for p in members] == list(range(len(members))),
                "Changed document order",
            )
        ids.add(doc["pdf_id"])
        split = splits_by_key[_origin(members[0])]
        pages = []
        for member in members:
            key = _origin(member)
            if member["artwork"] == "primary":
                check(key not in seen and key in db.pages, "Repeated or missing primary")
                seen.add(key)
                current = splits_by_key[key]
                _check_binding(db, doc, member, current)
                check(all(current[k] == split[k] for k in _SPLIT), "Cross-boundary member")
            else:
                check(key not in db.pages, "Withheld occurrence indexed as primary")
            pages.append(_page(db, member, proposals_by_key.get(key)))
        records.append(_document(doc, split, pages))
    check(seen == db.pages.keys(), "Unaccounted native pages")
    return records
