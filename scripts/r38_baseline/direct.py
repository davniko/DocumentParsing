"""Reconstruct the direct R35 answers from the reviewed final-OCR ledgers.

The inputs to this stage are decisions, not model suggestions. Each reviewer
owns disjoint target paths except for the equipment ID shared by both schedules.
A deterministic finding can only be cleared against the exact audited packet.
"""

from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from document_ocr.labeling_agents import r35_validation_gold as gold
from document_ocr.spatial_inputs.paddle import pages_from_record, serialize
from document_ocr.synthesis.flow_v8.evidence_gate import audit_r35_post_ocr_evidence
from document_ocr.synthesis.paddle_validation import check_synthetic_relations
from document_ocr.training.tasks import get_training_task

_FLAT = gold.flatten_target_leaves
_CARGO = {
    "numberAndTypeOfPackages",
    "splitGoodsPlacement",
    "handlingInstructions",
    "marksAndNumbers",
}


def fingerprint(data) -> str:
    payload = json.dumps(
        data, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _region(pages, p, r):
    _require(type(p) is int and 0 <= p < len(pages), "unknown page")
    page = pages[p]
    _require(
        page["index"] == p and type(r) is int and 0 <= r < len(page["regions"]), "unknown region"
    )
    cell = page["regions"][r]
    _require(cell["index"] == r and cell["text"].strip(), "invalid OCR region")
    return cell


def _span(pages, src):
    p, r, text = src["p"], src["r"], src["quote"]
    value = _region(pages, p, r)["text"]
    _require(
        text.strip() and text in value and value.find(text) == value.rfind(text), "non-unique quote"
    )
    start = value.index(text)
    return [p, r, start, start + len(text)]


def _scheduled_span(pages, src):
    p, r, a, b = src["page"], src["region"], src["start"], src["end"]
    cell = _region(pages, p, r)
    _require(
        type(a) is int
        and type(b) is int
        and 0 <= a < b <= len(cell["text"])
        and cell["text"][a:b] == src["text"]
        and cell["box"] == src["box"],
        "schedule occurrence changed",
    )
    return [p, r, a, b]


def _common(pages, common, proofs):
    target = deepcopy(common["target"])
    target.pop("containerInformation", None)
    for goods in target["goodsItemDetails"]:
        for key in _CARGO:
            goods.pop(key, None)
    expected = _FLAT(target)
    leaves = {}
    for c in proofs["claims"]:
        path = c["path"]
        _require(path not in leaves and c["basis"].strip() and c["sources"], "invalid common proof")
        _require(
            path in expected and fingerprint(c["value"]) == fingerprint(expected[path]),
            f"changed {path}",
        )
        leaves[path] = [_span(pages, source) for source in c["sources"]]
    _require(leaves.keys() == expected.keys(), "incomplete common review")
    for a in proofs["absent"]:
        _require(a["reason"].strip() and a["path"] not in leaves, "ambiguous absence")
        for source in a["sources"]:
            _span(pages, source)
    return target, leaves


def _identity(pages, identity, target, leaves):
    for claim in identity["claims"]:
        _require(
            claim["reason"].strip() and claim["status"] in ("required", "excluded"),
            "unresolved role",
        )
        for p, r in claim["evidence"]:
            _region(pages, p, r)
        if claim["status"] == "excluded":
            continue
        spans = [[p, r, 0, len(_region(pages, p, r)["text"])] for p, r in claim["value_regions"]]
        _require(spans and claim["evidence"], "no ownership evidence")
        k = claim["path"]
        val = claim["value"]
        if k.endswith(".partyIdentifiers"):
            role = claim["owner"]
            _require(k == f"parties.{role}.partyIdentifiers", "owner mismatch")
            party = target["parties"]
            if m := re.fullmatch(r"notifyParties\[(\d+)\]", role):
                owner = party["notifyParties"][int(m[1])]
            else:
                owner = party[role]
            _require(
                not owner.get("sameAs") and not re.fullmatch(r"\d{19}", re.sub(r"[\s.-]", "", val)),
                "invalid ID",
            )
            pair = {"identifierType": claim["identifierType"], "value": val}
            ids = owner.setdefault("partyIdentifiers", [])
            _require(pair not in ids, "repeated same ID type and value")
            for key in pair:
                leaves[f"{k}[{len(ids)}].{key}"] = spans
            ids.append(pair)
        else:
            _require(
                k in ("documentType", "transport.carrierName", "transport.carrierCode")
                and k not in leaves,
                "unknown or duplicate identity",
            )
            obj = target["transport"] if k.startswith("transport.") else target
            obj[k.split(".")[-1]] = val
            leaves[k] = spans
    _require(
        bool(target["transport"].get("carrierCode")) == identity["scac_present"],
        "SCAC presence mismatch",
    )


def _sparse(obj):
    if isinstance(obj, dict):
        return {k: _sparse(v) for k, v in obj.items() if v is not None}
    if isinstance(obj, list):
        return [_sparse(v) for v in obj]
    return obj


def _schedule(pages, register, fields):
    source = _sparse({field: register[field] for field in fields})
    raw = {}
    for path in _FLAT(source):
        key = re.sub(r"\[([0-9]+)\]", r".\1", path)
        ev = register["evidence"][key]
        _require(ev["rule"].strip() and ev["raw"], "empty schedule evidence")
        raw[path] = [_scheduled_span(pages, cell) for cell in ev["raw"]]
        for cell in ev["context"]:
            _scheduled_span(pages, cell)
    _require(len(raw) == len(register["evidence"]), "unexpected schedule columns")
    _require(register["review"]["note"].strip(), "absent review")
    for cell in register["review"]["context"]:
        _scheduled_span(pages, cell)
    return source, raw


@lru_cache(maxsize=1)
def _registry(root):
    return gold.CountryRegistry.load(root, expected_sha256=gold.DEFAULT_MANIFEST_SHA256)


def reconstruct(source, common, proofs, identity, cargo, physical, *, allocation_levels):
    """Produce a candidate and its complete challenge list. No automatic waivers."""
    all_reviews = [common, proofs, identity, cargo, physical]
    for entry in all_reviews:
        _require(
            entry["index"] == common["index"] and source["documentId"] == entry["documentId"],
            "review join",
        )
    _require(not cargo["holds"] and not common["holds"], "open review")
    pages = source["pages"]
    parsed = pages_from_record(source)
    raw = serialize(parsed, geometry="none")
    _require(
        raw == source["joinedRawText"]
        and hashlib.sha256(raw.encode()).hexdigest()
        == source["joinedRawTextSha256"]
        == identity["joinedRawTextSha256"],
        "not the reviewed OCR",
    )
    target, leaves = _common(pages, common, proofs)
    _identity(pages, identity, target, leaves)
    schedule, evidence = _schedule(pages, cargo, ["goodsItemDetails", "containerInformation"])
    attributes, physical_evidence = _schedule(pages, physical, ["containerInformation"])
    containers = schedule.get("containerInformation", [])
    for a, b in zip(containers, attributes.get("containerInformation", []), strict=True):
        _require(
            a.keys() & b.keys() == {"equipmentIdentifier"}
            and a["equipmentIdentifier"] == b["equipmentIdentifier"],
            "different equipment keys",
        )
        a.update(b)
    if containers:
        target["containerInformation"] = containers
    for g, reviewed in zip(target["goodsItemDetails"], schedule["goodsItemDetails"], strict=True):
        _require(reviewed.keys() <= _CARGO, "unexpected cargo field")
        g.update(reviewed)
    for path, spans in [*evidence.items(), *physical_evidence.items()]:
        if path in leaves:
            _require(
                path.startswith("containerInformation[") and path.endswith(".equipmentIdentifier"),
                "overlapping scopes",
            )
            leaves[path].extend(spans)
        else:
            leaves[path] = spans
    _require(set(leaves) == set(_FLAT(target)), "missing leaf proof")
    nested = {
        i
        for i, g in enumerate(target["goodsItemDetails"])
        if g.get("splitGoodsPlacement") and len(g.get("numberAndTypeOfPackages", [])) > 1
    }
    _require(nested == allocation_levels.keys(), "missing or extraneous package level")
    check_synthetic_relations(target, allocation_levels=allocation_levels)
    task = get_training_task("bill_of_lading_extraction_r35_reduced_direct")
    canonical = task.canonicalize(target)
    _require(canonical == target, "semantic change during canonicalization")
    result, findings = gold.run_r35_deterministic_gate(
        canonical, raw, country_registry=_registry(Path.cwd())
    )
    _require(result == canonical, "gold validation changed target")
    diagnostics = [[f.severity, f.code, f.path] for f in findings]
    diagnostics += [["post_ocr", issue] for issue in audit_r35_post_ocr_evidence(canonical, parsed)]
    row = {
        k: source[k]
        for k in ("documentId", "sourceDocumentId", "pages", "joinedRawText", "joinedRawTextSha256")
    }
    row["target"] = canonical
    receipt = dict(
        index=common["index"],
        documentId=source["documentId"],
        packet=fingerprint(row),
        reviews=fingerprint(all_reviews),
        allocationLevels={str(i): j for i, j in allocation_levels.items()},
        leaves=leaves,
        diagnostics=diagnostics,
    )
    return row, receipt


def certify(row, receipt, decision):
    """Reject stale decisions even if the altered packet would have zero gate flags."""
    _require(
        receipt["packet"] == fingerprint(row) and receipt["documentId"] == row["documentId"],
        "changed packet",
    )
    _require(decision["receipt"] == fingerprint(receipt), "review drift")
    _require(decision["decision"] == "accept" and decision["reason"].strip(), "not accepted")
    dispositions = decision["dispositions"]
    _require(len(dispositions) == len(receipt["diagnostics"]), "unreviewed finding")
    for item, challenge in zip(dispositions, receipt["diagnostics"], strict=True):
        _require(
            item["finding"] == challenge and item["reason"].strip() and item["anchors"],
            "finding unresolved",
        )
        for p, r in item["anchors"]:
            _region(row["pages"], p, r)
