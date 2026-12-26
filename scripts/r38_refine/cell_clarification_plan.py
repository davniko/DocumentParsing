"""Private roster for a third blind cell question on the 12803 cutoff.

Only failed comparisons still blocking the certified local release qualify.
The two earlier attribute questions were separate tasks on the same proposal.
Their receipts stay attached without disclosing either answer to the new read.

The frozen roster pins *what* may be read. The build also records *how*.
Replaying an old question checks the original receipt without requiring old
producer code to be installed. New issuance must additionally verify the
current producer and the complete live call history before any reservation.
This module never opens the ledger, submits a request or grants supervision.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
from collections import Counter

from scripts.r38_supervision import development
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

from . import interruption, scope

THROUGH = 12803
EXTRACTION = "d9ee64afcefd596d4ba8e301d5c7847bff9fa7e356db75e724e90001235641e2"
CERTIFICATE = "0776d1fa96bb3a800c4960a4144bc80e65f40e4c467da47111d618ac5cfc2d9d"
# Canonical rows independently computed from the pinned ledger prefix and
# certified holds. A caller-supplied digest cannot extend this authority.
_ROSTER = "d8411f875c8a23f5a6a25266f044231c1785485b52ffe75b49dd03fe6bf36996"
_HELD = "failed_cell_adjudication"
_NAME = f"cell-clarification-plan-{THROUGH}"
_PROTOCOL = "blind_cell_clarification_v1"


def modules():
    # Keep paid replay and the offline selector independently importable.
    from . import abstention, cell_clarification, recheck, resolution_evidence, review

    return [
        sys.modules[__name__],
        abstention,
        cell_clarification,
        recheck,
        resolution_evidence,
        review,
        interruption,
        development,
        scope,
    ]


def _digest(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")


def _stage(name, pin):
    info = json.loads(read_checked(ROOT / name / "summary.json", pin))
    check(
        info["selection_sha256"] == PARENT and info["training_approved"] is False,
        "Unbound input receipt",
    )
    return info


def _sources():
    """Follow both external pins through the original final route, never a preview."""
    names = {
        k: f"{k}-{THROUGH}"
        for k in (
            "local-certificate",
            "local-release",
            "certificate",
            "dataset",
            "audit",
            "extraction",
        )
    }
    top = _stage(names["local-certificate"], CERTIFICATE)
    parents = top["parents"]
    local = _stage(names["local-release"], parents[names["local-release"]])
    cert = _stage(names["certificate"], parents[names["certificate"]])
    db = _stage(names["dataset"], parents[names["dataset"]])
    audit = _stage(names["audit"], db["parents"][names["audit"]])
    ex = _stage(names["extraction"], EXTRACTION)
    check(
        top["use"] == "local_scope_integrity_only"
        and top["field_supervision_approved"] is False
        and top["protocol"] == local["protocol"] == "r38_conditional_cell_observations_v1"
        and top["through"] == local["through"] == db["through"] == THROUGH
        and all(r["final"] is True for r in (top, local, cert, db))
        and all(
            r["transfer_certified"] is r["unrestricted_training"] is False
            for r in (top, local, cert)
        )
        and local["parents"] == {names[k]: parents[names[k]] for k in ("certificate", "dataset")}
        and cert["parents"] == {names["dataset"]: parents[names["dataset"]]}
        and cert["use"] == "scope_integrity_and_coverage_only"
        and cert["counts"]["primaries"] == top["counts"]["primary"]
        and sum(cert["counts"]["calls"].values()) == ex["counts"]["calls"] == THROUGH
        and db["parents"][names["extraction"]]
        == audit["parents"][names["extraction"]]
        == EXTRACTION
        and ex["use"] == "private_review_only"
        and ex["parents"]["membership"] == audit["parents"]["membership"] == scope.MEMBERSHIP,
        "Inconsistent certified cutoff",
    )
    return {
        names["local-release"]: local,
        names["certificate"]: cert,
        names["dataset"]: db,
        names["audit"]: audit,
        names["extraction"]: ex,
        "membership": _stage("membership", scope.MEMBERSHIP),
    }


def _rows(sources, stage, file):
    name = "membership" if stage == "membership" else f"{stage}-{THROUGH}"
    raw = read_checked(ROOT / name / file, sources[name]["files"][file])
    for line in io.BytesIO(raw):
        yield json.loads(line)


def _select(rows, keys, *, bound=False):
    selected = {}
    for r in rows:
        k = address(r["binding"] if bound else r)
        if k in keys:
            check(k not in selected and type(k[1]) is int, "Repeated source or invalid index")
            selected[k] = r
    return selected


def _record(sources, stage, ref, row):
    """The authenticated parent row binds the exact record as well as the shard."""
    name = f"{stage}-{THROUGH}"
    path = ref["file"]
    check(path in sources[name]["files"], "Unpinned input shard")
    with (ROOT / name / path).open("rb") as stream:
        stream.seek(ref["offset"])
        raw = stream.read(ref["length"])
    check(len(raw) == ref["length"] and sha(raw) == ref["sha256"], "Changed record")
    record = json.loads(raw)
    check(
        address(record) == address(row)
        and record["proposal_sha256"] == row["proposal_sha256"]
        and record["training_approved"] is False,
        "Detached local proof or measurement",
    )
    return record


def _rights(row, item, member, page, occ, audit):
    key = address(row)
    lane = row["annotation_lane"]
    ref = page["native_ref"]
    check(
        all(
            address(x) == key and x["training_approved"] is False
            for x in (item, row, member, page, occ, audit)
        )
        and address(ref) == key
        and all(
            x[f] == row[f]
            for x in (item, member, page, occ, audit)
            for f in ("split", "use", "role", "split_group_id", "isolation_group_id")
        )
        and all(
            x[f] == row[f]
            for x in (item, member, occ, audit)
            for f in ("annotation_lane", "pdf_id", "logical_index")
        )
        and row["role"] in {"F", "R", "L"}
        and row["use"] == "bill"
        and row["split"] in {"train", "expansion"}
        and lane in {"development", "known_form"}
        and member["development_eligible"]
        is page["development_eligible"]
        is (lane == "development")
        and page["disposition"]
        == member["disposition"]
        == ("development" if lane == "development" else "boundary_review")
        and (
            page["stratum"] == "known_form"
            if lane == "known_form"
            else page["stratum"] in (*development.ORDER, "comparison", "extension")
        )
        and member["annotation_eligible"] is True
        and member["raster_only"]
        is member["transfer_approved"]
        is member["limited_review_eligible"]
        is False
        and not member["shipment_boundaries"]
        and member["annotation_holds"] == row["annotation_holds"] == audit["annotation_holds"] == []
        and row["transfer_approved"] is False
        and occ["artwork"] == "primary"
        and occ["owner"] == member["owner"] == page["owner"]
        and occ["stage_status"] == page["stage_status"] == "needs_review"
        and occ["source_decision"] == row["source_decision"] == audit["decision"] == "bill_measured"
        and row["proposal_sha256"]
        == item["proposal_sha256"]
        == page["proposal_sha256"]
        == audit["proposal_sha256"]
        and row["native_record_sha256"] == ref["record_sha256"]
        and row["raster_sha256"] == member["raster_sha256"] == ref["raster_sha256"]
        and row["measurement"] == audit["measurement"],
        "Restricted or detached primary",
    )


def _held(row, item, occ, trace, m, prior):
    first = row["first_screen"]
    sem = m["semantic"]
    check(
        row["route"] == item["parent_route"] == occ["route"] == "review"
        and item["parent_row_sha256"] == sha(encode(row))
        and item["scope"] == "held"
        and item["owner"] is item["target"] is row["target"] is None
        and occ["target_present"] is False
        and trace["remaining"] == item["remaining"]
        and all(
            _HELD in blocked for blocked in (item["remaining"], row["blocks"], row["stage2_screen"])
        )
        and first["after"] == row["stage2_screen"]
        and first["usable_second"] is first["has_crop"] is False
        and not occ["focus_call_ids"]
        and m["comparison_derivation"] is m["targeted"] is None
        and sem["refs"]["review_sha256"] == sha(encode(prior))
        and sem["refs"]["call_id"] == row["review_call_id"] == prior["call_id"]
        and sem["page_role"]["second"] is None
        and sem["regions"]
        and all(r["second"] is None for r in sem["regions"]),
        "Resolved, focused or detached cell comparison",
    )


def _bound(r, row, task, attempt):
    b = r["binding"]
    check(
        type(r["call_id"]) is int
        and 0 < r["call_id"] <= THROUGH
        and type(b["attempt"]) is int
        and b["attempt"] == attempt
        and r["training_approved"] is False
        and b["selection"] == PARENT
        and b["task"] == task
        and address(b) == address(row)
        and b["raster"] == row["raster_sha256"]
        and b["proposal_sha256"] == row["proposal_sha256"]
        and _digest(b["request_sha256"])
        and _digest(r["response_sha256"]),
        "Detached prior attempt",
    )


def _history(row, occ, prior, attribute):
    first = prior["previous_attempt"]
    check(first and first["previous_attempt"] is None, "Two prior attempts required")
    ids = [first["call_id"], prior["call_id"]]
    check(ids == occ["review_call_ids"] and ids[0] < ids[1], "Different cell history")
    for n, r in enumerate((first, prior), 1):
        _bound(r, row, "cell_review", n)
        errors = r["errors"]
        check(
            r["decisions"] is None and not r.get("derivation") and type(errors) is list and errors,
            "Prior positive",
        )
        if r["status"] == "answered":
            check(
                all(type(e) is str and e and not e.startswith("api:") for e in errors),
                "Expected structural failure",
            )
        elif n == 2 and r["status"] == "unconfirmed" and errors == ["api:unconfirmed"]:
            base = ROOT / "interruption-05437"
            incident = json.loads(read_checked(base / "incident.json", interruption.STOP_RECEIPT))
            budget = json.loads(read_checked(base / "billing.json", interruption.BILLING_RECEIPT))
            cost, data = interruption.stopped_entry(r["call_id"], r["binding"], incident, budget)
            check(
                data["category"] == "cell_repair"
                and sha(encode(data)) == r["response_sha256"]
                and cost == r["cost_or_reservation_nano"],
                "Unverified stopped repair",
            )
        else:
            check(
                n == 2 and r["status"] == "incomplete" and errors == ["api:incomplete"],
                "Unsupported cell failure",
            )
    if attribute is None:
        check(
            occ["attribute_call_ids"] == []
            and occ["attribute_status"] == "unrequested"
            and row["attribute_call_id"] is None,
            "Missing prior attribute",
        )
    else:
        # These two questions are independently bound, before the stopped repairs.
        _bound(attribute, row, "attribute_review", 1)
        serial = attribute["call_id"]
        check(
            attribute["previous_attempt"] is None
            and attribute["binding"]["membership"] == scope.MEMBERSHIP
            and attribute["status"] == "answered"
            and attribute["decisions"]
            and not attribute["errors"]
            and occ["attribute_status"] == "parsed"
            and occ["attribute_call_ids"] == [serial]
            and row["attribute_call_id"] == serial
            and ids[0] < serial < ids[1]
            and prior["status"] == "unconfirmed",
            "Detached independent attribute history",
        )
    return dict(
        sha256=row["sha256"],
        page_index=row["page_index"],
        role=row["role"],
        annotation_lane=row["annotation_lane"],
        proposal_sha256=row["proposal_sha256"],
        raster_sha256=row["raster_sha256"],
        prior_call_ids=ids,
        prior_request_sha256=[r["binding"]["request_sha256"] for r in (first, prior)],
        prior_review_sha256=sha(encode(prior)),
        prior_status=prior["status"],
        prior_attribute_call_id=attribute["call_id"] if attribute else None,
        prior_attribute_sha256=sha(encode(attribute)) if attribute else None,
        training_approved=False,
    )


def _roster():
    src = _sources()
    loc = _rows(src, "local-release", "index.jsonl")
    held = {}
    seen = set()
    for item in loc:
        k = address(item)
        check(k not in seen and type(k[1]) is int, "Repeated local address")
        seen.add(k)
        if _HELD in item["remaining"]:
            held[k] = item
    cert = src[f"certificate-{THROUGH}"]
    check(len(seen) == cert["counts"]["primaries"], "Incomplete local release")
    manifest = _select(_rows(src, "dataset", "manifest.jsonl"), held)
    members = _select(_rows(src, "membership", "pages.jsonl"), held)
    pages = _select(_rows(src, "extraction", "pages.jsonl"), held)
    audit = _select(_rows(src, "audit", "pages.jsonl"), held)
    occurrences = _select(_rows(src, "certificate", "occurrences.jsonl"), held)
    cells = _select(_rows(src, "extraction", "cell_reviews.jsonl"), held, bound=True)
    attrs = _select(_rows(src, "extraction", "attribute_reviews.jsonl"), held, bound=True)
    focus = _select(_rows(src, "extraction", "focused_reviews.jsonl"), held, bound=True)
    check(
        not focus
        and all(
            d.keys() == held.keys() for d in (manifest, members, pages, audit, occurrences, cells)
        ),
        "Missing or focused clarification source",
    )
    out = []
    for k, item in held.items():
        row, occ, prior = manifest[k], occurrences[k], cells[k]
        _rights(row, item, members[k], pages[k], occ, audit[k])
        trace = _record(src, "local-release", item["trace"], row)
        m = _record(src, "audit", row["measurement"], row)
        _held(row, item, occ, trace, m, prior)
        out.append(_history(row, occ, prior, attrs.get(k)))
    out.sort(key=lambda r: r["prior_call_ids"][-1])
    check(sha(_bytes(out)) == _ROSTER, "Changed independently pinned roster")
    return out


def _bytes(rows):
    return b"".join(map(encode, rows))


def _metadata(rows):
    return dict(
        use="blind_cell_questions_only",
        protocol=_PROTOCOL,
        through=THROUGH,
        parents={
            f"extraction-{THROUGH}": EXTRACTION,
            f"local-certificate-{THROUGH}": CERTIFICATE,
            "membership": scope.MEMBERSHIP,
            "interruption-05437/incident.json": interruption.STOP_RECEIPT,
            "interruption-05437/billing.json": interruption.BILLING_RECEIPT,
        },
        counts=dict(
            pages=len(rows),
            roles=dict(Counter(r["role"] for r in rows)),
            lanes=dict(Counter(r["annotation_lane"] for r in rows)),
            repair_status=dict(Counter(r["prior_status"] for r in rows)),
            earlier_attribute=sum(r["prior_attribute_call_id"] is not None for r in rows),
        ),
        transfer_approved=False,
        reuse_approved=False,
    )


def run(mode):
    """Build/recheck the original selector with current code before new issuance."""
    pins = code(*modules())
    rows = _roster()
    check(pins == code(*modules()), "Changed plan producer")
    return publish(mode, ROOT / _NAME, {"plan": rows}, code=pins, **_metadata(rows))


def _sealed(pin):
    root = ROOT / _NAME
    meta = json.loads(read_checked(root / "summary.json", pin))
    rows = [json.loads(b) for b in read_checked(root / "plan.jsonl", _ROSTER).splitlines()]
    history = meta["code"]
    check(
        history
        and all(_digest(value) for value in history.values())
        and encode(meta)
        == encode(
            dict(
                **_metadata(rows),
                selection_sha256=PARENT,
                training_approved=False,
                code=history,
                files={"plan.jsonl": _ROSTER},
            )
        ),
        "Changed cell clarification receipt",
    )
    return rows


def authorized(pin):
    """Rejoin sealed source evidence even after the publication code has changed."""
    rows = _sealed(pin)
    check(_bytes(rows) == _bytes(_roster()), "Changed plan entries")
    return {address(r): r for r in rows}


def verify(pin, key):
    """Fast per-binding verification. Both the receipt and exact roster are required."""
    rows = _sealed(pin)
    check(type(key) is tuple and len(key) == 2 and type(key[1]) is int, "Invalid cell address")
    match = [r for r in rows if address(r) == key]
    check(len(match) == 1, "Cell address outside the sealed shortlist")
    return match[0]


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    receipt = run(parser.parse_args().mode)
    print(
        json.dumps(
            dict(receipt=receipt, counts=_metadata(_sealed(receipt))["counts"]), sort_keys=True
        )
    )
