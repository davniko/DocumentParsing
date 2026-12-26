"""Verify packet joins and replay native citations. No I/O or model calls."""

from __future__ import annotations

from dataclasses import dataclass, field

from scripts.r38_supervision.reader import _split_spans
from scripts.r38_supervision.reader_schema import CARGO_ROLES, CargoRecord
from scripts.r38_supervision.sequence_reader import Pair, _span
from scripts.r38_supervision.store import PARENT, address, check, encode, sha


def _key(row):
    return row["source_sha256"], row["source_page_index"]


def _ids(ids, known):
    check(
        isinstance(ids, list)
        and all(type(i) is int and i >= 0 and (known is None or i in known) for i in ids)
        and len(set(ids)) == len(ids),
        "Missing, blank or duplicate citation",
    )


@dataclass
class Sheet:
    """Transient evidence. Text and entered values never appear in the report."""

    member: dict
    proposal: dict | None
    pair: dict | None
    texts: dict | None = None
    owners: dict = field(default_factory=dict)
    entered: dict = field(default_factory=dict)
    bill_values: set = field(default_factory=set)
    bill_lines: list = field(default_factory=list)
    incomplete_bill: bool = False

    def known(self):
        if self.texts is not None:
            return self.texts
        # A failed page has no partition. Its paired read still has a pinned
        # receipt, but cannot supply that page's missing ownership decisions.
        return self.owners if self.owners else None

    def anchor(self, ref, side):
        i = ref[side + "_id"]
        span = ref[side + "_span"]
        owner = self.owners.get(i)
        entry = self.entered.get(i)
        contained = entry is not None and entry[0] <= span[0] < span[1] <= entry[1]
        return dict(
            line_id=i,
            span=list(span),
            region_id=owner["id"] if owner else None,
            semantic_role=owner["semantic_role"] if owner else None,
            entered=contained if entry else None,
            full_entry=span == list(entry[:2]) if entry else None,
        )


def _ownership(sheet):
    p = sheet.proposal
    cargo = set()
    for r in p["regions"]:
        mixed = {s["line_id"]: s for s in r["mixed_line_splits"]}
        check(
            len(mixed) == len(r["mixed_line_splits"]) and mixed.keys() == set(r["mixed_line_ids"]),
            "Detached mixed citation",
        )
        for tag in ("static", "unresolved", "clerk", "mixed"):
            group = r[tag + "_line_ids"]
            _ids(group, sheet.texts)
            for i in group:
                check(i not in sheet.owners, "Duplicate ownership")
                sheet.owners[i] = r
                if tag in {"static", "unresolved"}:
                    continue
                if r["semantic_role"] in CARGO_ROLES:
                    cargo.add(i)
                if sheet.texts is None:
                    continue
                text = sheet.texts[i]
                start, end = 0, len(text)
                if tag == "mixed":
                    piece = mixed[i]
                    check(
                        _split_spans(text, piece["static_text"], piece["clerk_text"])
                        == (piece["static_span"], piece["clerk_span"]),
                        "Changed mixed span",
                    )
                    start, end = piece["clerk_span"]
                if r["ownership_confidence_mask"][str(i)] == "proposed":
                    sheet.entered[i] = (start, end, text[start:end])
        if r["semantic_role"] == "bl_number":
            values = r["clerk_line_ids"] + r["mixed_line_ids"]
            if len(values) != 1 or values[0] not in sheet.entered or r["unresolved_line_ids"]:
                sheet.incomplete_bill = True
            else:
                start, end, value = sheet.entered[values[0]]
                sheet.bill_values.add(value)
                sheet.bill_lines.append(
                    dict(region_id=r["id"], line_id=values[0], span=[start, end])
                )
    if sheet.texts is not None:
        check(sheet.owners.keys() == sheet.texts.keys(), "Incomplete native partition")
    records, masks = p["cargo_logical_records"], p["masks"]["cargo_logical_records"]
    assigned = list(p["unresolved_record_line_ids"])
    for rec, mask in zip(records, masks, strict=True):
        CargoRecord.model_validate(rec)
        check(
            rec["line_ids"]
            and mask in {"proposed", "unresolved"}
            and (rec["continuation"] is not None or mask == "unresolved"),
            "Invalid record mask",
        )
        assigned.extend(rec["line_ids"])
    _ids(assigned, cargo)
    check(set(assigned) == cargo, "Unaccounted entered cargo")


def _individual(doc, sheet, native_pages):
    m, p = sheet.member, sheet.proposal
    key = _key(m)
    split, ref = p["split_binding"], p["native_ref"]
    check(
        _key(p) == address(ref) == address(split) == key
        and p["pdf_id"] == ref["pdf_id"] == doc["pdf_id"]
        and p["page_index"] == ref["logical_index"] == m["page_index"]
        and p["n_pages"] == (len(doc["pages"]) if doc["sequence_observed"] else None)
        and p["role"] == split["role"] == m["role"]
        and p["raster_sha256"] == ref["raster_sha256"] == m["raster_sha256"]
        and p["training_approved"] is split["training_approved"] is False
        and p["stage_status"] == m["stage_status"]
        and ref["record_sha256"] == m["native_record_sha256"]
        and all(p[k] == doc[k] for k in ("use", "split"))
        and all(
            split[k] == doc[k]
            for k in (
                "use",
                "split",
                "owner",
                "split_group_id",
                "isolation_group_id",
                "development_eligible",
                "disposition",
            )
        )
        and p["proposal_sha256"]
        == m["proposal_sha256"]
        == sha(encode({k: v for k, v in p.items() if k != "proposal_sha256"})),
        "Detached packet proposal",
    )
    if native_pages is not None:
        check(key in native_pages, "Missing requested native evidence")
        raw = native_pages[key]
        check(
            sha(encode(raw)) == m["native_record_sha256"]
            and all(p[k] == v for k, v in raw.items() if k != "ocr_lines"),
            "Changed packet native evidence",
        )
        texts = {}
        for j, line in enumerate(raw["ocr_lines"]):
            check(
                type(line["native_idx"]) is int and line["native_idx"] == j,
                "Shifted native addresses",
            )
            if line["text"].strip():
                texts[j] = line["text"]
        check(texts, "Missing nonblank evidence")
        sheet.texts = texts
    failed = m["stage_status"] == "reader_failed"
    check(
        failed == bool(p["reader_errors"]) == (p["reader_evidence"] is None)
        and m["stage_status"] in {"reader_failed", "needs_review", "checks_passed_pending_audit"},
        "Unexpected proposal status",
    )
    if failed:
        check(
            p["regions"] is p["cargo_logical_records"] is p["page_role"] is None
            and not m["controls"],
            "Claims on failed page",
        )
        return
    _ownership(sheet)
    proof = p["reader_evidence"]["page_role"]
    control = m["controls"].get("page_role")
    mask = p["masks"]["controls"]["page_role"]
    if p["page_role"] is None:
        check(proof is control is None and mask == "unresolved", "Unsupported page role")
    else:
        check(
            proof
            and proof["observation"].strip()
            and mask in {"proposed", "unresolved"}
            and control == dict(value=p["page_role"], mask=mask, line_ids=proof["line_ids"]),
            "Changed role evidence",
        )
        _ids(proof["line_ids"], sheet.known())


def _comparison(first, later):
    pair = later.pair
    b = pair["binding"]
    pin = later.proposal["sequence_check"]
    check(
        first.proposal is not None
        and b["selection"] == PARENT
        and b["first_page"] == [*_key(first.member), first.member["raster_sha256"]]
        and address(b) == _key(later.member)
        and b["raster"] == later.member["raster_sha256"]
        and pin["call_id"] == pair["call_id"]
        and pin["evidence_sha256"] == sha(encode(pair))
        and pair["training_approved"] is False
        and (pair["parsed"] is None) == bool(pair["errors"]),
        "Detached packet comparison",
    )
    data = pair["parsed"]
    if data is None:
        return
    ref = data["repeated_reference"]
    check(
        pair["status"] == "answered"
        and pair["diagnostics"]["exact_reference"] is (ref is not None),
        "Unsupported comparison result",
    )
    wire = dict(data)
    if ref is not None:
        wire["repeated_reference"] = {
            k: v for k, v in ref.items() if k not in ("first_span", "later_span")
        }
    Pair.model_validate(wire)
    check(data["observation"].strip(), "Empty comparison rationale")
    for name, sheet in (("first", first), ("later", later)):
        ids = data[name + "_line_ids"]
        _ids(ids, sheet.known())
        check(
            ids
            or (
                data["relationship"] is data["same_shipment"] is None
                and (name == "first" or data["page_role"] is None)
            ),
            "Uncited comparison",
        )
        if ref is not None:
            i, span = ref[name + "_id"], ref[name + "_span"]
            check(
                i in ids
                and len(span) == 2
                and all(type(n) is int for n in span)
                and 0 <= span[0] < span[1]
                and span[1] - span[0] == len(ref["text"])
                and (sheet.texts is None or _span(sheet.texts[i], ref["text"]) == span),
                "Unverified reference citation",
            )


def bind(doc, proposals, pairs, native_pages):
    members = doc["pages"]
    observed = doc["sequence_observed"]
    check(
        members
        and len(members) == doc["n_occurrences"] == len({_key(m) for m in members})
        and sum(m["artwork"] == "primary" for m in members) == doc["n_primary"]
        and members[0]["artwork"] == "primary"
        and members[0]["source_sha256"] == doc["source_sha256"]
        and doc["training_approved"] is False
        and doc["use"] in {"bill", "local", "fixed"}
        and doc["split"] in {"train", "val", "expansion"}
        and doc["development_eligible"] is (doc["disposition"] == "development")
        and (doc["split"] != "val" or doc["disposition"] == "historical_validation")
        and observed is (doc["owner"] is not None)
        and (doc["owner"] == list(_key(members[0])) if observed else doc["use"] == "fixed")
        and len(proposals)
        == doc["n_proposals"]
        == sum(m["proposal_sha256"] is not None for m in members)
        and len(pairs) == sum("sequence_check" in p for p in proposals),
        "Inconsistent packet inventory",
    )
    pages = []
    singles, comparisons = iter(proposals), iter(pairs)
    for j, m in enumerate(members):
        check(
            type(m["page_index"]) is type(m["source_page_index"]) is int
            and m["source_page_index"] >= 0
            and (
                (m["page_index"] == j and m["role"] in ({"F"} if j == 0 else {"L", "R"}))
                if observed
                else (m["role"] == "reference" and m["page_index"] == m["source_page_index"])
            ),
            "Invalid packet order or role",
        )
        p = next(singles) if m["proposal_sha256"] is not None else None
        pair = next(comparisons) if p and "sequence_check" in p else None
        sheet = Sheet(m, p, pair)
        if m["artwork"] != "primary":
            check(
                m["role"] == "L"
                and m["artwork"] in {"repeat", "reserved"}
                and p is None
                and m["stage_status"] == "sequence_only"
                and "raster_sha256" not in m
                and "native_record_sha256" not in m
                and not m["controls"],
                "Withheld page borrowed artwork or evidence",
            )
        elif p is None:
            check(m["stage_status"] == "unrequested" and not m["controls"], "Missing primary read")
        else:
            _individual(doc, sheet, native_pages)
            if pair is not None:
                check(j > 0 and observed, "Comparison without cover")
                _comparison(pages[0], sheet)
        pages.append(sheet)
    return pages
