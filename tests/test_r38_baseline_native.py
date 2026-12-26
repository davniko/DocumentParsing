"""Regression controls for the scoped historical native comparison."""

from __future__ import annotations

import hashlib
import json

import pytest

from scripts.r38_baseline.native_projection import (
    Hold,
    _binding,
    _handling,
    _seal,
    _split_issuer,
    bind_form,
    bind_locations,
    bind_marks,
    bind_placement,
    check_destination,
    migrate,
    package_axes,
)
from scripts.r38_baseline.native_render import digest, index_inputs, rows
from scripts.r38_baseline.native_review import (
    declared_registration,
    notify_identifier,
    original_cells,
)
from scripts.r38_baseline.native_select import adjudicate, allocate, select
from scripts.r38_baseline.native_stage import reflow_conflicts


def _region(i, line, left=10, top=None):
    if top is None:
        top = 20 * i
    return {"text": line, "index": i, "box": [left, top, left + 100, top + 12]}


def _replay():
    return dict(
        documentId="fixture",
        sourceDocumentId="panel",
        sourceFingerprint="snapshot",
        proof=[
            {"owner": "role@1:4", "after": "009", "spans": [{"page": 0, "region": 0}]},
            {"owner": "prefix", "after": "AB", "spans": [{"page": 0, "region": 0}]},
        ],
        joinedRawText="AB009\nN/M",
        pages=[{"index": 0, "regions": [_region(0, "AB009"), _region(1, "N/M")]}],
    )


@pytest.mark.parametrize(
    ("key", "expect"),
    [
        (
            "PACKAGE_BAG_PAPER_MULTI_WALL",
            dict(packageFamily="BAG", packageMaterial="PAPER", packageQualifiers=["MULTI_WALL"]),
        ),
        ("PACKAGE_CARTON", dict(packageFamily="CARTON")),
        ("PACKAGE_BULK_LIQUID", dict(packageFamily="BULK", packageQualifiers=["LIQUID_BULK"])),
        ("PACKAGE_UNPACKED_OR_UNPACKAGED", dict(packageFamily="UNPACKAGED")),
    ],
)
def test_package_axes(key, expect):
    assert package_axes(key) == expect


@pytest.mark.parametrize("key", ["MISSING", "PACKAGE_OTHER_UNKNOWN"])
def test_unreviewed_packages_fail(key):
    with pytest.raises(Hold):
        package_axes(key)


def test_seals_and_physical_handling_only():
    assert "sealingParty" not in _seal("QA42", ["CARRIER SEAL QA42B"])
    assert _seal("QA42", ["CUSTOMS SEAL NO: QA42"])["sealingParty"] == "CUSTOMS"
    with pytest.raises(Hold):
        _seal("QA42", ["CUSTOMS SEAL QA42", "SHIPPER SEAL QA42"])
    assert _handling("UNSTACKABLE")
    assert not _handling("CARGO IN TRANSIT TO SOMEWHERE")
    with pytest.raises(Hold):
        _handling("UNKNOWN")


def test_replay_fields_and_omissions_are_audited():
    row = _replay()
    row["joinedRawText"] = "AB009\nB42\nSEAL 42"
    row["target"] = {
        "billOfLadingNumber": "AB009",
        "containerInformation": [{"sealNumbers": ["42"]}],
        "goodsItemDetails": [
            {
                "handlingInstructions": ["CARGO IN TRANSIT TO SOMEWHERE", "UNSTACKABLE"],
                "numberAndTypeOfPackages": [{"typeCategory": "PACKAGE_CARTON"}],
                "hsCodes": ["4200.02", "420002"],
            }
        ],
    }
    row["releasedTarget"] = {"billOfLadingNumber": "AB009", "bookingNumber": "B42"}
    log = []
    doc = migrate(row, log)
    assert doc["bookingNumber"] == "B42"
    assert doc["goodsItemDetails"][0]["handlingInstructions"] == ["UNSTACKABLE"]
    assert doc["goodsItemDetails"][0]["hsCodes"] == ["420002"]
    assert doc["containerInformation"][0]["seals"] == [{"sealNumber": "42"}]
    assert ("excluded_nonphysical_handling", 1) in log
    assert "sealNumbers" in row["target"]["containerInformation"][0]
    row["releasedTarget"]["bookingNumber"] = "B43"
    with pytest.raises(Hold, match="booking_lost"):
        migrate(row, [])


def test_reviewed_owner_must_have_exact_source_span_even_if_offset_shifts():
    witness = _replay()["proof"][0]
    assert _binding("role@1:4", {"role@1:4": witness}, {"role@0:4": witness}) == "009"
    with pytest.raises(Hold, match="owner_source_changed"):
        _binding("role@1:4", {"role@1:4": witness}, {"role@1:4": {**witness, "spans": []}})


def test_rebind_identifier_prefix_and_do_not_create_shipment_id():
    row = _replay()
    form = dict(
        sourceDocumentId="panel",
        holds=[],
        documentType="BILL_OF_LADING",
        carrierName=None,
        carrierCode=None,
        partyIdentifiers=[
            dict(
                role="notifyParties.0",
                owner="role@1:4",
                prefixOwner="prefix",
                prefixSeparator="",
                sampleValue="AB009",
                identifierType="VALUE_ADDED_TAX_NUMBER",
            )
        ],
    )
    t = {"parties": {"notifyParties": [{}]}}
    bind_form(t, row, row, form, [])
    assert t["parties"]["notifyParties"][0]["partyIdentifiers"][0]["value"] == "AB009"
    row["proof"][1]["after"] = "0" * 16
    row["joinedRawText"] = "0" * 16 + "009"
    form["partyIdentifiers"][0]["sampleValue"] = row["joinedRawText"]
    with pytest.raises(Hold, match="shipment_identifier"):
        bind_form(t, row, row, form, [])


def test_marks_read_the_rendered_fragments_and_hold_ambiguous_scope():
    row = _replay()
    row["geometry"] = {
        "pages": [
            {
                "blocks": [
                    {"sourceRegions": [0], "text": "009", "physicalFragments": [{"text": "009"}]}
                ]
            }
        ]
    }
    row["joinedRawText"] = "009\nN/M"
    t = {"goodsItemDetails": [{}]}
    b = dict(sourceDocumentId="panel", holds=[], markOwners=["role@1:4"], literalMarks=["N/M"])
    bind_marks(t, row, row, b, [])
    assert t["goodsItemDetails"][0]["marksAndNumbers"] == ["009", "N/M"]
    t["goodsItemDetails"].append({})
    with pytest.raises(Hold, match="mark_goods_scope"):
        bind_marks(t, row, row, b, [])


def test_issuer_must_be_contiguous_with_word_boundaries():
    pages = [{"regions": [_region(0, "ISSUED BY AREA"), _region(1, "LINE LTD.")]}]
    assert _split_issuer("AREA LINE LTD.", pages)
    assert not _split_issuer("REA LINE LTD.", pages)
    pages[0]["regions"].insert(1, _region(2, "OTHER", top=13))
    assert not _split_issuer("AREA LINE LTD.", pages)


def test_conflicting_registration_is_distinct_from_chemical_or_conditional_clause():
    r = {
        "target": {"route": {"portOfDischarge": {"name": "DUBAI"}}},
        "joinedRawText": "CITRIC ACID\nCharges at any port of discharge in Egypt",
    }
    check_destination(r)
    r["joinedRawText"] = "ACID NO: #\n0123456789012345678"
    with pytest.raises(Hold, match="egypt_registration"):
        check_destination(r)


def test_hold_when_combined_quantity_has_no_review_and_preserve_placement_link():
    row = _replay()
    t = {
        "containerInformation": [{"equipmentIdentifier": "EQ1"}],
        "goodsItemDetails": [
            {
                "numberAndTypeOfPackages": [{"packageQuantity": 2}, {"packageQuantity": 7}],
                "splitGoodsPlacement": [{"equipmentIdentifier": "EQ1", "packageQuantity": 9}],
            }
        ],
    }
    with pytest.raises(Hold, match="unreviewed_singleton"):
        bind_placement(t, row, None, {})
    review = dict(
        documentId="fixture",
        sourceDocumentId="panel",
        qty=9,
        joinedRawTextSha256=hashlib.sha256(row["joinedRawText"].encode()).hexdigest(),
        regions=[dict(page=0, region=0)],
        decision="omit",
    )
    log = {"changes": []}
    bind_placement(t, row, review, log)
    assert t["goodsItemDetails"][0]["splitGoodsPlacement"] == [{"equipmentIdentifier": "EQ1"}]
    assert (
        log["placementReview"]["regions"][0]["textSha256"] == hashlib.sha256(b"AB009").hexdigest()
    )
    assert [p["packageQuantity"] for p in t["goodsItemDetails"][0]["numberAndTypeOfPackages"]] == [
        2,
        7,
    ]


def test_notify_identifier_requires_stacked_captions_identity_and_correct_cell():
    issue = "party_id_box_swap:notifyParties[0][0]:found_in_consignee_slot"
    z = [
        _region(i, s)
        for i, s in enumerate(
            ["CONSIGNEE", "Other", "Elsewhere", "NOTIFY PARTY", "Sample Co", "VAT:009"]
        )
    ]
    t = {
        "parties": {
            "consignee": {},
            "notifyParties": [
                {
                    "name": "Sample Co",
                    "partyIdentifiers": [
                        {"identifierType": "VALUE_ADDED_TAX_NUMBER", "value": "009"}
                    ],
                }
            ],
        }
    }
    row = dict(target=t, pages=[dict(regions=z)])
    assert notify_identifier(row, issue)["regions"] == [3, 4, 5]
    z[4]["text"] = "Someone else"
    assert notify_identifier(row, issue) is None
    z[4]["text"] = "Sample Co"
    z[5]["box"][0] += 30
    assert notify_identifier(row, issue) is None


def test_separate_originals_count_and_contradiction():
    z = [_region(0, "NO. OF ORIGINAL B/L"), _region(1, "THREE (3)")]
    row = dict(target={"numberOfOriginals": 3}, pages=[dict(regions=z)])
    assert original_cells(row)["regions"] == [0, 1]
    z.append(_region(2, "ZERO", top=20))
    assert original_cells(row) is None


def test_declared_registration_explicit_type():
    issue = (
        "party_id_type_mismatch:shipper[0]:exp=COMMERCIAL_REGISTRATION_NUMBER"
        ":got=['IMPORTER_EXPORTER_REGISTRATION_NUMBER']"
    )
    z = [
        _region(0, "EXPORTER REGISTRATION TYPE:"),
        _region(1, "COMPANY REGISTRATION NUMBER"),
        _region(2, "EXPORTER ID:123"),
    ]
    row = dict(
        target={
            "parties": {
                "shipper": {
                    "partyIdentifiers": [
                        {"identifierType": "COMMERCIAL_REGISTRATION_NUMBER", "value": "123"}
                    ]
                }
            }
        },
        pages=[dict(index=0, regions=z)],
    )
    assert declared_registration(row, issue)["regions"] == [0, 1, 2]
    z[1]["text"] = "GENERIC"
    assert declared_registration(row, issue) is None


def test_round_robin_and_repeated_child():
    rows = [dict(documentId=x, sourceDocumentId=x[0]) for x in ["a0", "a1", "b0", "b1", "c0"]]
    chosen, reserve = allocate(rows, 3, "seed")
    assert {k[0] for k in chosen} == set("abc")
    assert len(set(chosen + reserve)) == 5
    assert allocate(rows[::-1], 3, "seed") == (chosen, reserve)
    with pytest.raises(ValueError):
        allocate([*rows, rows[0]], 3, "seed")


def test_register_filter_and_hash_validation(tmp_path):
    register = tmp_path / "register"
    register.write_text('{"documentId":"source"}\n')
    record = dict(
        documentId="child",
        sourceDocumentId="source",
        joinedRawText="abc",
        joinedRawTextSha256=hashlib.sha256(b"abc").hexdigest(),
        target={},
        evidence={},
    )
    (tmp_path / "synthetic-train.jsonl").write_text(json.dumps(record) + "\n")
    with pytest.raises(ValueError, match="register digest"):
        index_inputs(tmp_path, register, "mismatch", tmp_path / "bad")
    index_inputs(tmp_path, register, digest(register), tmp_path / "ok")
    assert next(rows(tmp_path / "ok/source.jsonl"))["documentId"] == "child"


def test_location_review_is_role_and_value_bound():
    row = _replay()
    row["joinedRawText"] = "Destination\nShipping agent\nCOUNTRY\nSample\nMADE IN\nWESTLAND"
    target = {
        "placeOfIssue": {"name": "Destination", "country": "COUNTRY"},
        "goodsItemDetails": [{"description": "PARTS, MADE IN WESTLAND"}],
        "freight": {"paymentPlace": {"name": "SAMPLE"}},
    }
    base = dict(documentId="fixture", sourceDocumentId="panel")
    edits = [
        dict(**base, path="placeOfIssue.country", value="COUNTRY", replacement=None),
        dict(**base, path="goodsItemDetails[0].origin.name", value=None, replacement="WESTLAND"),
        dict(**base, path="freight.paymentPlace.name", value="SAMPLE", replacement="Sample"),
    ]
    trace = {"changes": []}
    bind_locations(target, row, edits, trace)
    assert target["placeOfIssue"] == {"name": "Destination"}
    assert target["goodsItemDetails"][0]["origin"] == {"name": "WESTLAND"}
    assert target["freight"]["paymentPlace"]["name"] == "Sample"
    assert len(trace["changes"]) == 3
    with pytest.raises(ValueError, match="location value changed"):
        bind_locations(target, row, edits[2:], trace)


def test_delivery_case_correction_cannot_change_place_or_modify_discharge():
    row = _replay()
    row["joinedRawText"] = "DISCHARGE\nEXAMPLE\nDELIVERY\nExample"
    target = {
        "route": {"portOfDischarge": {"name": "EXAMPLE"}, "placeOfDelivery": {"name": "EXAMPLE"}}
    }
    edit = dict(
        documentId="fixture",
        sourceDocumentId="panel",
        path="route.placeOfDelivery.name",
        value="EXAMPLE",
        replacement="Different",
    )
    trace = {"changes": []}
    with pytest.raises(ValueError, match="invalid location case correction"):
        bind_locations(target, row, [edit], trace)
    edit["replacement"] = "Example"
    bind_locations(target, row, [edit], trace)
    assert target["route"]["portOfDischarge"]["name"] == "EXAMPLE"
    assert target["route"]["placeOfDelivery"]["name"] == "Example"
    assert trace["changes"] == [("printed_location_case", "route.placeOfDelivery.name")]


def test_one_chassis_cannot_teach_many_vehicles():
    row = _replay()
    t = {"goodsItemDetails": [{"numberAndTypeOfPackages": [{"packageQuantity": 2}]}]}
    binding = dict(sourceDocumentId="panel", holds=[], oneChassis=True, markOwners=["role@1:4"])
    with pytest.raises(Hold, match="chassis_quantity_scope"):
        bind_marks(t, row, row, binding, [])


def test_reviewed_singleton_only_clears_one_diagnostic_and_requires_the_same_region():
    row = _replay()
    row["target"] = {
        "containerInformation": [{"equipmentIdentifier": "EQ1"}],
        "goodsItemDetails": [
            {"splitGoodsPlacement": [{"equipmentIdentifier": "EQ1", "packageQuantity": 9}]}
        ],
    }
    receipt = dict(
        sourceDocumentId="panel",
        documentId="fixture",
        decision="retain",
        joinedRawTextSha256=hashlib.sha256(row["joinedRawText"].encode()).hexdigest(),
        qty=9,
        regions=[dict(page=0, region=0)],
    )
    trace = {"changes": []}
    bind_placement(row["target"], row, receipt, trace)
    q = "container_qty_row_mismatch:container[0]:qty=9"
    diag = {"evidence": [q, "unexpected_diagnostic"]}
    remaining, proofs = adjudicate(row, diag, trace["placementReview"])
    assert remaining == [["evidence", "unexpected_diagnostic"]]
    assert proofs[0]["issue"] == q
    row["pages"][0]["regions"][0]["text"] = "AB008"
    with pytest.raises(ValueError, match="allocation reference changed"):
        adjudicate(row, diag, trace["placementReview"])


def test_projection_digest_required_before_record_use(tmp_path):
    source = tmp_path / "archive"
    (source / "readbacks").mkdir(parents=True)
    (source / "readbacks/fixture.jsonl").write_text("{}\n")
    (source / "manifest.json").write_text(
        json.dumps({"families": {"fixture": 1}, "files": {"readbacks/fixture.jsonl": "wrong"}})
    )
    with pytest.raises(ValueError, match="projection digest changed"):
        select(source, tmp_path / "output", 1, "seed", set())


def test_reflow_catches_nested_fields_and_preserves_a_reviewed_background():
    a, b = _region(0, "FITTED CARGO"), _region(1, "HS", left=25, top=0)
    b["box"][2] = 37
    blocks = [
        {"owner": "cargo", "physicalFragments": [a]},
        {"owner": "hs", "physicalFragments": [b]},
    ]
    r = {
        "pages": [{"index": 0, "regions": [a, b]}, {"index": 1, "regions": [_region(0, "terms")]}],
        "proof": [{"spans": [{"page": 0}]}],
        "geometry": {"pages": [{"page": 0, "blocks": blocks}]},
    }
    conflict = reflow_conflicts(r, [])
    assert len(conflict) == 1 and conflict[0]["bothOwned"]
    blocks.pop()
    b["text"] = "WATERMARK"
    pin = [0, hashlib.sha256(b"WATERMARK").hexdigest()]
    assert not reflow_conflicts(r, [pin])
    b["text"] = "Shipper"
    assert reflow_conflicts(r, [pin])
    r["proof"][0]["spans"].append({"page": 1})
    with pytest.raises(ValueError, match="unaccounted edited page"):
        reflow_conflicts(r, [])


def test_multiple_units_on_single_unit_receipt_are_a_separate_qualification_hold():
    row = {
        "pages": [{"index": 0, "regions": [_region(0, "2 UNITS")]}],
        "joinedRawText": "2 UNITS",
        "target": {
            "goodsItemDetails": [
                {
                    "numberAndTypeOfPackages": [
                        {"packageQuantity": 2, "packageQualifiers": ["SINGLE_UNIT"]}
                    ]
                }
            ]
        },
    }
    remaining, _ = adjudicate(row, {})
    assert remaining == [["qualification", "single_unit_with_multiple_items"]]
