"""Contract, key-order bijection, metric invariance, and zero-sawtooth sampler tests for R33."""

from __future__ import annotations

import json
import statistics
from typing import Any

import pytest
from jsonschema import Draft202012Validator, ValidationError

from document_ocr.hashing import canonical_json_bytes, sha256_bytes
from document_ocr.label_schemas.bill_of_lading_r33 import (
    R33_DEF_KEY_ORDER,
    R33_ROOT_KEY_ORDER,
    order_r33_target,
)
from document_ocr.training.config import StratifiedIpfConfig
from document_ocr.training.metrics import structured_metrics
from document_ocr.training.samplers import (
    BucketedShuffledSampler,
    StratifiedIpfBucketedSampler,
    build_stratified_ipf_plan,
    extract_ipf_features,
)
from document_ocr.training.tasks import canonical_json, get_training_task

R33_TASK = "bill_of_lading_extraction_r33_reduced_direct"
R32_TASK = "bill_of_lading_extraction_r32_reduced_direct"
V7_DIRECT_TASK = "bill_of_lading_extraction_v7_reduced_direct"


def _full_r33_facts() -> dict[str, Any]:
    """Populate every reduced R33 object in deliberately reversed alphabetical order."""

    return {
        "shippedOnBoardDate": "2026-03-10",
        "issueDate": "2026-03-11",
        "placeOfIssue": {"country": "UNITED STATES", "name": "Baltimore"},
        "freight": {
            "paymentPlace": {"country": "UNITED ARAB EMIRATES", "name": "Dubai"},
            "paymentArrangement": "prepaid",
        },
        "goodsItemDetails": [
            {
                "splitGoodsPlacement": [
                    {"packageQuantity": 120, "equipmentIdentifier": "TTNU8111930"},
                ],
                "handlingInstructions": ["Keep Dry and Cool"],
                "dangerousGoods": [
                    {
                        "flashPoint": {"temperature": {"unit": "celsius", "value": 23.5}},
                        "packingGroupCategory": "MEDIUM_DANGER",
                        "subsidiaryHazardCategories": ["CORROSIVE_SUBSTANCES"],
                        "hazardCategory": "FLAMMABLE_LIQUIDS",
                        "unNumber": "1993",
                    }
                ],
                "volume": {"unit": "cubic_metre", "value": 28.5},
                "netWeight": {"unit": "kilogram", "value": 10000.0},
                "grossWeight": {"unit": "kilogram", "value": 11200.0},
                "numberAndTypeOfPackages": [
                    {"typeCategory": "PACKAGE_CARTON", "packageQuantity": 120}
                ],
                "origin": {"identifier": "IN", "name": "India"},
                "hsCodes": ["380891"],
                "description": "Industrial Resin Grade A",
            }
        ],
        "containerInformation": [
            {
                "temperatureSetpoint": {"unit": "celsius", "value": -18.0},
                "verifiedGrossMass": {"unit": "kilogram", "value": 15000.0},
                "sealNumbers": ["SL001234"],
                "typeCategory": "REFRIGERATED",
                "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                "equipmentIdentifier": "TTNU8111930",
            }
        ],
        "route": {
            "finalDestination": {"country": "EGYPT", "name": "Cairo ICD"},
            "placeOfDelivery": {"country": "EGYPT", "name": "Sokhna Port"},
            "portOfDischarge": {"country": "EGYPT", "name": "Sokhna Port"},
            "transshipmentPort": {"country": "UNITED ARAB EMIRATES", "name": "Jebel Ali Port"},
            "portOfLoading": {"country": "INDIA", "name": "Mundra Port"},
            "placeOfReceipt": {"country": "INDIA", "name": "Greater Noida"},
        },
        "transport": {
            "vesselImoNumber": "9811000",
            "voyageNumber": "042W",
            "vesselName": "MSC Aurora",
        },
        "parties": {
            "consolidator": {"name": "Global Consolidators Ltd"},
            "deliveryAgent": {"name": "Delta Release Agency"},
            "forwardingAgent": {"name": "Nile Forwarding Co"},
            "notifyParties": [
                {
                    "contactDetails": {
                        "websiteUrls": ["https://example.com"],
                        "emailAddresses": ["ops@example.com"],
                        "phoneNumbers": ["+20 2 5550100"],
                        "contactName": "Ahmed Hassan",
                    },
                    "country": "EGYPT",
                    "addressLine": "12 Harbor Rd, Cairo, Egypt",
                    "name": "Cairo Imports LLC",
                    "sameAs": None,
                }
            ],
            "consignee": {"country": "EGYPT", "name": "Cairo Imports LLC"},
            "shipper": {"country": "INDIA", "name": "Deccan Exports Pvt Ltd"},
        },
        "negotiability": "non_negotiable",
        "masterBillOfLadingNumber": "MBL-998877",
        "originalBillOfLadingNumber": "OBL-112233",
        "billOfLadingNumber": "BL-445566",
    }


def test_r33_prompt_schema_and_serialized_target_share_exact_document_logical_order() -> None:
    task = get_training_task(R33_TASK)
    prompt_schema = json.loads(task.prompt_schema_json())
    assert tuple(prompt_schema["properties"]) == R33_ROOT_KEY_ORDER
    for def_name, expected_order in R33_DEF_KEY_ORDER.items():
        actual_order = tuple(prompt_schema["$defs"][def_name]["properties"])
        assert actual_order == expected_order, f"$defs.{def_name} order drifted"

    canonical = task.canonicalize(_full_r33_facts())
    encoded = task.serialize_target(canonical)
    decoded = json.loads(encoded)
    Draft202012Validator(prompt_schema).validate(decoded)
    Draft202012Validator(task.target_schema()).validate(decoded)

    # Every nested object in the wire JSON matches the exact R33 prompt schema order.
    assert tuple(decoded) == R33_ROOT_KEY_ORDER
    assert tuple(decoded["parties"]) == R33_DEF_KEY_ORDER["ExtractionPartiesV7"]
    assert tuple(decoded["parties"]["notifyParties"][0]) == R33_DEF_KEY_ORDER["NotifyPartyV7"]
    assert (
        tuple(decoded["parties"]["notifyParties"][0]["contactDetails"])
        == R33_DEF_KEY_ORDER["ContactsV7"]
    )
    assert tuple(decoded["transport"]) == R33_DEF_KEY_ORDER["TransportV7"]
    assert tuple(decoded["route"]) == R33_DEF_KEY_ORDER["RouteV7"]
    assert tuple(decoded["route"]["portOfLoading"]) == R33_DEF_KEY_ORDER["LocationV7"]
    assert tuple(decoded["containerInformation"][0]) == tuple(
        key for key in R33_DEF_KEY_ORDER["ContainerInformationV7"] if key != "typeDescription"
    )
    assert tuple(decoded["containerInformation"][0]["temperatureSetpoint"]) == ("value", "unit")
    assert tuple(decoded["goodsItemDetails"][0]) == R33_DEF_KEY_ORDER["GoodsItemDetailsV7"]
    assert tuple(decoded["goodsItemDetails"][0]["origin"]) == ("name", "identifier")
    assert tuple(decoded["goodsItemDetails"][0]["numberAndTypeOfPackages"][0]) == (
        "packageQuantity",
        "typeCategory",
    )
    assert tuple(decoded["goodsItemDetails"][0]["grossWeight"]) == ("value", "unit")
    assert (
        tuple(decoded["goodsItemDetails"][0]["dangerousGoods"][0])
        == R33_DEF_KEY_ORDER["DangerousGoodsV7"]
    )
    assert tuple(decoded["goodsItemDetails"][0]["splitGoodsPlacement"][0]) == (
        "equipmentIdentifier",
        "packageQuantity",
    )
    assert tuple(decoded["freight"]) == R33_DEF_KEY_ORDER["FreightV7"]
    # Container information immediately precedes goodsItemDetails, and splitGoodsPlacement is last.
    top_keys = list(decoded)
    assert top_keys.index("containerInformation") + 1 == top_keys.index("goodsItemDetails")
    assert list(decoded["goodsItemDetails"][0])[-1] == "splitGoodsPlacement"


def test_r33_rejects_excluded_fields_envelopes_and_non_digit_hs() -> None:
    task = get_training_task(R33_TASK)
    base = _full_r33_facts()
    with pytest.raises(ValueError, match="outside reduced V7"):
        task.canonicalize({**base, "forwardingAndExportReferences": ["INV: 1"]})
    with pytest.raises(ValueError, match="unexpected R33 keys"):
        order_r33_target({"unknownExtra": 1})
    bad_hs = json.loads(json.dumps(base))
    bad_hs["goodsItemDetails"][0]["hsCodes"] = ["38.08.91"]
    with pytest.raises(ValueError):
        task.canonicalize(bad_hs)
    with pytest.raises(ValidationError):
        Draft202012Validator(json.loads(task.prompt_schema_json())).validate(
            {"schemaVersion": "7.0.0", "documentPatch": base}
        )


def test_r33_preserves_r32_and_v7_contracts_and_metric_invariance() -> None:
    r33 = get_training_task(R33_TASK)
    r32 = get_training_task(R32_TASK)
    v7 = get_training_task(V7_DIRECT_TASK)

    # Historical V7 schema hash and R32 alphabetical serialization stay completely untouched.
    assert sha256_bytes(canonical_json_bytes(v7.target_schema())) == (
        "58a8c8b4774763750fd5a63b41ceaffb7cd6ccdc75b8f2f2d395e8f1a870f00b"
    )
    facts = _full_r33_facts()
    r32_wire = r32.serialize_target(r32.canonicalize(facts))
    r33_wire = r33.serialize_target(r33.canonicalize(facts))
    assert r32_wire == canonical_json(r32.canonicalize(facts))
    assert list(json.loads(r32_wire)) == sorted(json.loads(r32_wire))
    assert list(json.loads(r33_wire)) == list(R33_ROOT_KEY_ORDER)

    # Metrics are 100% invariant to R32 vs R33 key order on identical facts.
    scores_r32, _ = structured_metrics([r32_wire], [r32_wire], r32)
    scores_r33, _ = structured_metrics([r33_wire], [r33_wire], r33)
    scores_cross, _ = structured_metrics([r32_wire], [r33_wire], r33)
    assert scores_r32 == scores_r33 == scores_cross
    assert scores_r33["extraction_composite_f1"] == 1.0
    assert scores_r33["canonical_exact_match"] == 1.0


def test_bucketed_shuffled_sampler_eliminates_sawtooth_and_preserves_padding_efficiency() -> None:
    # Simulate realistic B/L token lengths across 240 docs (range 500..6000 tokens).
    lengths = [500 + ((i * 239) % 5500) for i in range(240)]

    # batch_size=1: exact seeded random permutation, no descending sawtooth.
    s1_a = BucketedShuffledSampler(lengths=lengths, batch_size=1, seed=42)
    s1_b = BucketedShuffledSampler(lengths=lengths, batch_size=1, seed=42)
    e0_a = list(s1_a)
    e0_b = list(s1_b)
    e1_a = list(s1_a)
    assert e0_a == e0_b
    assert sorted(e0_a) == list(range(len(lengths)))
    assert e0_a != e1_a

    # batch_size=4, accum=12 (48 docs per optimizer step across 480 docs = 10 steps):
    # (1) minimal intra-microbatch padding waste, AND (2) flat tokens/optimizer-step (no sawtooth).
    long_lengths = [500 + ((i * 239) % 5500) for i in range(480)]
    s4 = BucketedShuffledSampler(lengths=long_lengths, batch_size=4, seed=7)
    order = list(s4)
    assert sorted(order) == list(range(len(long_lengths)))
    microbatch_spreads = [
        max(long_lengths[i] for i in order[k : k + 4])
        - min(long_lengths[i] for i in order[k : k + 4])
        for k in range(0, len(order), 4)
    ]
    assert statistics.median(microbatch_spreads) < 100
    step_tokens = [
        sum(long_lengths[i] for i in order[k : k + 48]) for k in range(0, len(order), 48)
    ]
    descending_sorted = sorted(long_lengths, reverse=True)
    descending_steps = [
        sum(descending_sorted[k : k + 48]) for k in range(0, len(descending_sorted), 48)
    ]
    assert max(step_tokens) / min(step_tokens) < 1.8
    assert (max(step_tokens) / min(step_tokens)) < 0.35 * (
        max(descending_steps) / min(descending_steps)
    )

    # Trailing partial batch (non-divisible length) stays an exact permutation.
    s_odd = BucketedShuffledSampler(lengths=lengths[:10], batch_size=4, seed=3)
    assert sorted(list(s_odd)) == list(range(10))

    # Fail-loud validation on invalid parameters.
    for kwargs in (
        {"lengths": [], "batch_size": 1, "seed": 0},
        {"lengths": [0, 5], "batch_size": 1, "seed": 0},
        {"lengths": [True, 5], "batch_size": 1, "seed": 0},
        {"lengths": [10, 20], "batch_size": 0, "seed": 0},
        {"lengths": [10, 20], "batch_size": 1, "seed": -1},
    ):
        with pytest.raises(ValueError):
            BucketedShuffledSampler(**kwargs)  # type: ignore[arg-type]


def test_extract_ipf_features_covers_all_tracked_schema_conditions() -> None:
    zero_ctr_target = {
        "masterBillOfLadingNumber": "MBL123",
        "transport": {"vesselImoNumber": "9321483"},
        "route": {"transshipmentPort": {"name": "SINGAPORE"}},
        "parties": {"forwardingAgent": {"name": "Global Forwarders"}},
        "goodsItemDetails": [
            {
                "grossWeight": {"value": 1200.0, "unit": "pound"},
                "dangerousGoods": [
                    {
                        "unNumber": "1203",
                        "flashPoint": {"temperature": {"value": -18.0, "unit": "celsius"}},
                        "subsidiaryHazardCategories": ["6.1"],
                    }
                ],
            }
        ],
    }
    feats_zero = extract_ipf_features(zero_ctr_target)
    assert feats_zero == frozenset(
        {
            "containers:0",
            "masterBillOfLadingNumber",
            "vesselImoNumber",
            "route:transshipmentPort",
            "party:forwardingAgent",
            "dangerousGoods",
            "dg_flashPoint",
            "dg_subsidiary",
            "unit:pound",
        }
    )

    multi_ctr_target = {
        "containerInformation": [
            {"equipmentIdentifier": f"TTNU811193{i}", "typeCategory": "OPEN_TOP"}
            for i in range(4)
        ]
        + [
            {
                "equipmentIdentifier": "MSKU1234567",
                "typeCategory": "PRESSURIZED_TANK",
                "sealNumbers": ["S1"],
                "temperatureSetpoint": {"value": -18.0, "unit": "celsius"},
            }
        ],
        "goodsItemDetails": [],
    }
    feats_multi = extract_ipf_features(multi_ctr_target)
    assert feats_multi == frozenset(
        {
            "containers:5+",
            "unsealed_container",
            "ctrType:OPEN_TOP",
            "ctrType:PRESSURIZED_TANK",
            "thermal_reefer",
        }
    )


def test_stratified_ipf_sampler_enforces_zero_singleton_repeat_floors_and_cycling() -> None:
    # Build synthetic layout pool:
    # - 20 real-only singletons (n=1, 4 carrying containers:0)
    # - 10 small multi-copy synth parents (n=4, 5 carrying containers:0)
    # - 3 bloated ordinary parents (n=40 each, 0 rare features)
    groups: list[str] = []
    features: list[frozenset[str]] = []
    lengths: list[int] = []

    singleton_indices: list[int] = []
    bloated_parent_indices: list[int] = []

    for i in range(20):
        singleton_indices.append(len(groups))
        groups.append(f"real_single_{i}")
        features.append(frozenset({"containers:0"}) if i < 4 else frozenset())
        lengths.append(800 + i * 50)

    for p in range(10):
        for k in range(4):
            groups.append(f"small_synth_{p}")
            feats = {"containers:0"} if p < 5 else {"route:transshipmentPort"}
            features.append(frozenset(feats))
            lengths.append(1200 + p * 80 + k * 25)

    for p in range(3):
        for k in range(40):
            if p == 0:
                bloated_parent_indices.append(len(groups))
            groups.append(f"bloated_synth_{p}")
            features.append(frozenset())
            lengths.append(600 + k * 70)

    cfg = StratifiedIpfConfig(
        epoch_size=120,
        layout_exponent=0.35,
        max_singleton_repeat=1.0,
        max_multi_repeat=1.5,
        feature_floors={"containers:0": 0.25, "route:transshipmentPort": 0.20},
    )
    plan = build_stratified_ipf_plan(groups=groups, features=features, config=cfg)
    assert plan.epoch_size == 120
    assert plan.singleton_max_repeat <= 1.0 + 1e-9
    assert plan.multi_max_repeat <= 1.5 + 1e-9
    assert plan.realized_exposures["containers:0"] >= 0.249
    assert plan.realized_exposures["route:transshipmentPort"] >= 0.199

    sampler_a = StratifiedIpfBucketedSampler(plan=plan, lengths=lengths, batch_size=4, seed=99)
    sampler_b = StratifiedIpfBucketedSampler(plan=plan, lengths=lengths, batch_size=4, seed=99)
    assert len(sampler_a) == 120

    # Determinism + exact zero singleton repeat + strict <= ceil(max_multi_repeat) bound.
    bloated_seen: set[int] = set()
    for epoch in range(6):
        idx_a = sampler_a.epoch_indices(epoch)
        idx_b = sampler_b.epoch_indices(epoch)
        assert idx_a == idx_b
        assert len(idx_a) == 120
        counts_in_epoch: dict[int, int] = {}
        for i in idx_a:
            counts_in_epoch[i] = counts_in_epoch.get(i, 0) + 1
        assert max(counts_in_epoch.values()) <= 2, (
            f"multi-copy doc exceeded ceil(1.5)=2 repeats in epoch {epoch}"
        )
        for s_idx in singleton_indices:
            assert counts_in_epoch.get(s_idx, 0) <= 1, f"singleton repeated in epoch {epoch}"
        bloated_seen.update(i for i in idx_a if i in bloated_parent_indices)

    # Without-replacement cycling visits 100% of bloated parent's 40 distinct docs!
    assert bloated_seen == set(bloated_parent_indices)

    # Verify extract_ipf_features matches canonical R33 schema keys (incl. dg_subsidiary).
    canonical_full = get_training_task(R33_TASK).canonicalize(_full_r33_facts())
    feats = extract_ipf_features(canonical_full)
    assert {
        "masterBillOfLadingNumber",
        "vesselImoNumber",
        "route:transshipmentPort",
        "party:forwardingAgent",
        "thermal_reefer",
        "dangerousGoods",
        "dg_flashPoint",
        "dg_subsidiary",
    }.issubset(feats)

    # Fail-loud when epoch_size exceeds repeat capacity or feature has zero support.
    with pytest.raises(ValueError, match="exceeds maximum capacity"):
        build_stratified_ipf_plan(
            groups=groups,
            features=features,
            config=StratifiedIpfConfig(
                epoch_size=500, max_singleton_repeat=1.0, max_multi_repeat=1.5
            ),
        )
    with pytest.raises(ValueError, match="zero support"):
        build_stratified_ipf_plan(
            groups=groups,
            features=features,
            config=StratifiedIpfConfig(
                epoch_size=120, feature_floors={"masterBillOfLadingNumber": 0.05}
            ),
        )
