"""Address and partition checks for two versioned R38 semantic proposals."""

from collections import Counter
from typing import get_args

from scripts.r38_supervision import controls, reader
from scripts.r38_supervision.reader_schema import CARGO_ROLES, CargoRecord
from scripts.r38_supervision.store import PARENT, address, check, encode, sha

from . import adjudicate
from .adjudicate_schema import Kind

_ARMS = {
    "development": "development",
    "boundary_review": "known_form",
    "sparse_review": "sparse_review",
}


def source(page, p, proofs):
    key = page["source_sha256"], page["source_page_index"]
    ref, group = p["native_ref"], p["split_binding"]
    arm = _ARMS.get(group["disposition"])
    check(
        address(ref) == address(group) == key
        and arm is not None
        and group["development_eligible"] is (arm == "development")
        and p["training_approved"] is group["training_approved"] is False
        and p["split"] == group["split"] in ("train", "expansion")
        and p["use"] == group["use"] == "bill"
        and p["role"] == group["role"]
        and p["pdf_id"] == ref["pdf_id"]
        and p["page_index"] == ref["logical_index"]
        and ref["raster_sha256"] == p["raster_sha256"]
        and group["split_group_id"]
        and group["isolation_group_id"]
        and p["regions"]
        and not p["reader_errors"]
        and p["proposal_sha256"]
        == sha(encode({k: v for k, v in p.items() if k != "proposal_sha256"}))
        and all(page[k] == p[k] for k in page if k not in ("ocr_lines", "review_reasons"))
        and controls._raw_hash(page) == ref["record_sha256"],
        "Require a bound, unapproved structural bill proposal",
    )
    lines = reader._native(page)
    check(
        len(proofs) == p["control_spans"]
        and sorted({s["native_idx"] for s in proofs}) == p["control_line_ids"],
        "Missing or unexpected positive controls",
    )
    for s in proofs:
        i, lo, hi = s["native_idx"], s["start"], s["end"]
        check(
            type(i) is int
            and i in lines
            and type(lo) is type(hi) is int
            and 0 <= lo < hi <= len(lines[i]["text"])
            and lines[i]["text"][lo:hi] == s["text"]
            and s["text"].strip(),
            "Detached historical evidence",
        )
    return arm, lines


def first_read(p, lines):
    """Expand the original line-level labels and masks into exact native intervals."""
    ownership = {}
    entries = {}
    mandatory = set()
    for n, r in enumerate(p["regions"], 1):
        rid = r["id"]
        check(rid == f"R{n:02d}", "Noncanonical source region")
        pieces = {v["line_id"]: v for v in r["mixed_line_splits"]}
        check(
            len(pieces) == len(r["mixed_line_splits"])
            and pieces.keys() == set(r["mixed_line_ids"]),
            "Missing mixed evidence",
        )
        for group, kind in (
            ("static", "fixed"),
            ("clerk", "entry"),
            ("mixed", None),
            ("unresolved", "unresolved"),
        ):
            for i in r[group + "_line_ids"]:
                check(
                    type(i) is int and i in lines and i not in ownership,
                    "Invalid original native partition",
                )
                text = lines[i]["text"]
                mask = r["ownership_confidence_mask"][str(i)]
                check(
                    mask in ("proposed", "unresolved")
                    and (kind != "unresolved" or mask == "unresolved"),
                    "Invalid ownership mask",
                )
                if kind:
                    parts = [(kind, 0, len(text))]
                else:
                    s = pieces[i]
                    check(
                        reader._split_spans(text, s["static_text"], s["clerk_text"])
                        == (s["static_span"], s["clerk_span"]),
                        "Detached original split",
                    )
                    parts = sorted(
                        [("entry", *s["clerk_span"]), ("fixed", *s["static_span"])],
                        key=lambda v: v[1],
                    )
                ownership[i] = [
                    dict(kind=k, start=a, end=b, region_id=rid, mask=mask) for k, a, b in parts
                ]
                for k, a, b in parts:
                    if k == "entry":
                        entries[i] = dict(native_idx=i, start=a, end=b)
                        if r["semantic_role"] in CARGO_ROLES:
                            mandatory.add(i)
    check(ownership.keys() == lines.keys(), "Missing original ownership")
    unresolved = p["unresolved_record_line_ids"]
    assigned = list(unresolved)
    records = []
    for i, (r, mask) in enumerate(
        zip(p["cargo_logical_records"], p["masks"]["cargo_logical_records"], strict=True)
    ):
        CargoRecord.model_validate(r)
        check(
            mask in ("proposed", "unresolved")
            and (mask == "unresolved" or r["continuation"] is not None)
            and r["line_ids"]
            and all(j in mandatory for j in r["line_ids"]),
            "Invalid cargo membership or mask",
        )
        assigned.extend(r["line_ids"])
        records.append(
            dict(
                index=i,
                mask=mask,
                record_type=r["record_type"],
                continuation=r["continuation"],
                spans=[entries[j] for j in r["line_ids"]],
            )
        )
    check(
        all(type(i) is int for i in assigned) and Counter(assigned) == Counter(mandatory),
        "Original cargo partition incomplete",
    )
    return ownership, records, [entries[i] for i in unresolved]


def _wire(decisions, lines):
    """Rebuild the wire semantics to check all normalized spans, peers and cargo references.

    This cannot recover request bytes or model prose omitted by a caller. The caller must
    use recheck.replay for those receipts. No request or evidence is sent here.
    """
    regions = {
        r["id"]: dict(r, **{kind: [] for kind in get_args(Kind)}) for r in decisions["regions"]
    }
    splits = []
    refs = {}
    for claim in decisions["ownership"]:
        i, spans = claim["native_idx"], claim["spans"]
        check(type(i) is int and i in lines and spans, "Invalid reviewed native ID")
        parts = []
        for j, s in enumerate(spans):
            a, b, k, rid = (s[f] for f in ("start", "end", "kind", "region_id"))
            text = lines[i]["text"]
            check(
                type(a) is type(b) is int
                and 0 <= a < b <= len(text)
                and rid in regions
                and k in get_args(Kind),
                "Invalid reviewed interval",
            )
            if len(spans) == 1:
                regions[rid][k].append(i)
            else:
                parts.append(dict(region_id=rid, kind=k, text=text[a:b]))
            refs[i, a, b] = [i, j]
        if parts:
            splits.append(dict(native_idx=i, pieces=parts))

    def resolve(spans):
        ids = []
        for s in spans:
            key = s["native_idx"], s["start"], s["end"]
            check(all(type(v) is int for v in key) and key in refs, "Invalid record address")
            ids.append(refs[key])
        return ids

    cargo = [
        dict(
            record_type=r["record_type"],
            continuation=r["continuation"],
            evidence=r["evidence"],
            refs=resolve(r["spans"]),
        )
        for r in decisions["cargo"]
    ]
    return encode(
        dict(
            page_role=decisions["page_role"],
            page_evidence=decisions["page_evidence"],
            regions=list(regions.values()),
            splits=splits,
            cargo=cargo,
            unresolved_cargo=resolve(decisions["unresolved_cargo"]),
        )
    ).decode()


def second_read(page, p, review, proofs, arm, lines):
    if review is None:
        return None
    b = review["binding"]
    check(
        arm == adjudicate.review_arm(p)
        and review["training_approved"] is False
        and b["selection"] == PARENT
        and b["task"] == "cell_review"
        and address(b) == address(p["native_ref"])
        and b["raster"] == p["raster_sha256"]
        and b["proposal_sha256"] == p["proposal_sha256"]
        and review["status"] != "pending"
        and review["call_id"] > 0
        and bool(review["errors"]) == (review["decisions"] is None),
        "Detached review",
    )
    d = review["decisions"]
    if d is not None:
        result = adjudicate.validate(page, p, _wire(d, lines), verified_spans=proofs)
        check(
            review["status"] == "answered"
            and result["decisions"] == d
            and result["review_reasons"] == review["review_reasons"],
            "Review evidence no longer valid",
        )
    return d
