"""Public fixtures for private reviewed-register reconstruction."""

from copy import deepcopy

import pytest

from scripts.r38_baseline.direct import (
    _common,
    _identity,
    _schedule,
    _span,
    certify,
    fingerprint,
)


@pytest.fixture()
def pages():
    return [
        {
            "index": 0,
            "regions": [
                {"index": 0, "text": "B/L AB AB", "box": [1, 1, 10, 4]},
                {"index": 1, "text": "SHIPPER", "box": [1, 5, 12, 8]},
                {"index": 2, "text": "TAX NO T123", "box": [1, 10, 15, 13]},
            ],
        }
    ]


def test_span_is_scoped(pages):
    assert _span(pages, {"p": 0, "r": 1, "quote": "SHIP"}) == [0, 1, 0, 4]
    for p, r, text in (
        (0, 0, "AB"),
        (1, 0, "B/L"),
        (0, -1, "T123"),
        (0, 0, "T123"),
        (0, 1, ""),
        (False, 1, "SHIPPER"),
    ):
        with pytest.raises(ValueError):
            _span(pages, {"p": p, "r": r, "quote": text})


def test_legacy_fields_outside_common_scope_cannot_overwrite_review(pages):
    x = {
        "target": {
            "billOfLadingNumber": "AB AB",
            "goodsItemDetails": [{"marksAndNumbers": ["JUNK"]}],
            "containerInformation": [{"equipmentIdentifier": "JUNK"}],
        }
    }
    claim = {
        "path": "billOfLadingNumber",
        "basis": "Heading",
        "value": "AB AB",
        "sources": [{"p": 0, "r": 0, "quote": "B/L AB AB"}],
    }
    z, leaves = _common(pages, x, {"claims": [claim], "absent": []})
    assert z == {"billOfLadingNumber": "AB AB", "goodsItemDetails": [{}]}
    assert leaves == {"billOfLadingNumber": [[0, 0, 0, 9]]}
    for claims, absent in (
        ([], []),
        ([claim, claim], []),
        ([{**claim, "value": "A"}], []),
        ([claim], [{"path": claim["path"], "reason": "Contradiction", "sources": []}]),
    ):
        with pytest.raises(ValueError):
            _common(pages, x, {"claims": claims, "absent": absent})


def test_owner_scope_and_no_double_count(pages):
    claim = {
        "status": "required",
        "owner": "shipper",
        "path": "parties.shipper.partyIdentifiers",
        "value": "T123",
        "evidence": [[0, 1], [0, 2]],
        "value_regions": [[0, 2]],
        "identifierType": "TAX_IDENTIFICATION_NUMBER",
        "reason": "Shipper tax heading.",
    }
    base = {"parties": {"shipper": {}}, "transport": {}}

    def add(claims):
        t = deepcopy(base)
        _identity(pages, {"claims": claims, "scac_present": False}, t, {})
        return t["parties"]["shipper"]["partyIdentifiers"]

    assert add([claim])[0]["value"] == "T123"
    for entries in [
        [claim, claim],
        [{**claim, "owner": "consignee"}],
        [{**claim, "status": "uncertain"}],
        [{**claim, "value": "9" * 19}],
        [{**claim, "value_regions": []}],
    ]:
        with pytest.raises(ValueError):
            add(entries)


def test_occurrence_offset_and_geometry(pages):
    cell = {"page": 0, "region": 0, "text": "AB", "start": 7, "end": 9, "box": [1, 1, 10, 4]}
    decision = {"raw": [cell], "rule": "Explicit stencil", "context": []}
    entry = {
        "goodsItemDetails": [{"marksAndNumbers": ["AB"], "handlingInstructions": None}],
        "evidence": {"goodsItemDetails.0.marksAndNumbers.0": decision},
        "review": {"note": "Repeated", "context": []},
    }
    t, leaves = _schedule(pages, entry, ["goodsItemDetails"])
    assert t["goodsItemDetails"] == [{"marksAndNumbers": ["AB"]}]
    assert leaves["goodsItemDetails[0].marksAndNumbers[0]"] == [[0, 0, 7, 9]]
    for key, value in (("text", "AC"), ("end", 10), ("box", [1, 1, 12, 4])):
        decision["raw"] = [{**cell, key: value}]
        with pytest.raises(ValueError, match="occurrence"):
            _schedule(pages, entry, ["goodsItemDetails"])


def test_challenge_is_bound_to_the_actual_review(pages):
    row = {"documentId": "d", "pages": pages, "target": {"billOfLadingNumber": "AB AB"}}
    finding = ["warning", "missing_reference"]
    receipt = {"documentId": "d", "packet": fingerprint(row), "diagnostics": [finding]}
    proof = {"finding": finding, "reason": "The column is interrupted.", "anchors": [[0, 0]]}
    decision = {
        "decision": "accept",
        "reason": "Compared to source",
        "receipt": fingerprint(receipt),
        "dispositions": [proof],
    }
    certify(row, receipt, decision)
    for wrong in (
        [],
        [proof, proof],
        [{**proof, "anchors": []}],
        [{**proof, "finding": ["other"]}],
    ):
        with pytest.raises(ValueError):
            certify(row, receipt, {**decision, "dispositions": wrong})
    with pytest.raises(ValueError, match="changed packet"):
        certify({**row, "target": {}}, receipt, decision)
    with pytest.raises(ValueError, match="drift"):
        certify(row, {**receipt, "diagnostics": []}, decision)
