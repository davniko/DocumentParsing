"""Resolve centered and staggered route entries from OCR alone."""

import pytest

from document_ocr.synthesis.flow_v8.evidence_gate import (
    _paired_port_columns,
    audit_r35_post_ocr_evidence,
)


def _assert_both_directions(rows):
    for reverse in (False, True):
        for swap in (False, True):
            pol, pod = ("Beta", "Alpha") if swap else ("Alpha", "Beta")
            route = {"portOfLoading": {"name": pol}, "portOfDischarge": {"name": pod}}
            pages = [
                {
                    "width": 1000,
                    "height": 1400,
                    "index": 0,
                    "regions": [
                        {"index": i, "text": text, "box": box}
                        for i, (text, box) in enumerate(rows[::-1] if reverse else rows)
                    ],
                }
            ]
            errors = audit_r35_post_ocr_evidence({"route": route}, pages)
            assert errors == (
                ["port_role_swap:pol_slot_has_pod", "port_role_swap:pod_slot_has_pol"]
                if swap
                else []
            )


@pytest.mark.parametrize(
    "load,discharge",
    [
        ("Port of Loading", "Port of Discharge"),
        ("PORT LOADING", "PORT DISCHARGE"),
        ("Load Port", "Discharge Port"),
    ],
)
def test_centered_captions_left_entries_and_delivery_repeat(load, discharge):
    _assert_both_directions(
        [
            (load, (120, 400, 200, 417)),
            (discharge, (348, 401, 441, 417)),
            ("Place of Delivery", (574, 400, 686, 416)),
            ("Alpha", (49, 415, 105, 436)),
            ("Beta\N{FULLWIDTH COMMA} COAST", (275, 418, 380, 437)),
            ("Beta", (524, 417, 595, 434)),
        ]
    )


def test_staggered_captions_above_adjacent_values_and_agent_address():
    _assert_both_directions(
        [
            ("Place of Receipt", (344, 355, 413, 368)),
            ("Alpha", (277, 371, 324, 388)),
            ("Port of Loading", (341, 400, 416, 413)),
            ("Alpha", (277, 415, 324, 430)),
            ("Address, Beta, Commerce Estate", (497, 382, 813, 403)),
            ("Port of Discharge", (106, 431, 209, 444)),
            ("Place of Delivery", (284, 434, 375, 447)),
            ("Beta, Coast", (51, 449, 143, 464)),
        ]
    )


def test_stacked_captions_same_horizontal_center():
    _assert_both_directions(
        [
            ("Port of Loading", (211, 400, 353, 417)),
            ("Alpha", (117, 419, 231, 441)),
            ("Port of Discharge", (200, 461, 364, 479)),
            ("Beta", (118, 480, 243, 499)),
        ]
    )


@pytest.mark.parametrize("kind", ["duplicate", "inline", "wrong", "both", "far", "address"])
def test_pair_requires_two_unique_uncontested_local_entries(kind):
    a = ("Port of Loading", (120, 400, 200, 417))
    b = ("Port of Discharge", (348, 401, 441, 417))
    values = [("Alpha", (49, 415, 105, 436)), ("Beta", (275, 418, 380, 437))]
    if kind == "duplicate":
        values.append(values[0])
    elif kind == "inline":
        values.append(("Beta", (203, 399, 265, 418)))
    elif kind == "wrong":
        values[0] = ("AlphaEast", values[0][1])
    elif kind == "both":
        values[0] = ("Beta", values[0][1])
    elif kind == "far":
        values[0] = ("Alpha", (49, 460, 110, 482))
    elif kind == "address":
        values[0] = ("At Alpha, Coast", values[0][1])
    assert _paired_port_columns([a], [b], values, "alpha", "beta") is None


def test_single_cued_port_still_rejects_a_contradictory_inline_name():
    route = {"portOfLoading": {"name": "Alpha"}, "portOfDischarge": {"name": "Beta"}}
    page = {
        "width": 1000,
        "height": 1400,
        "index": 0,
        "regions": [
            {"index": 0, "text": "PORT OF LOADING: Beta", "box": [100, 100, 310, 120]},
            {"index": 1, "text": "Alpha", "box": [820, 875, 922, 905]},
        ],
    }
    assert audit_r35_post_ocr_evidence({"route": route}, [page]) == [
        "port_role_swap:pol_slot_has_pod"
    ]
