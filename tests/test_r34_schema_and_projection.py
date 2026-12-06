"""Unit tests for R34 direct target schema, wire ordering, task contract, and MPCI projection."""

from __future__ import annotations

import json

import pytest

from document_ocr.label_schemas.bill_of_lading_r34 import (
    R34_ROOT_KEY_ORDER,
    BillOfLadingR34DirectTarget,
    ServiceModeV7,
    order_r34_target,
)
from document_ocr.label_schemas.mpci_projection import (
    project_booking_number_to_mpci_reference,
    project_service_mode_to_mpci,
)
from document_ocr.training.tasks import get_training_task


def test_r34_task_schema_wire_order_and_canonicalize() -> None:
    task = get_training_task("bill_of_lading_extraction_r34_reduced_direct")
    schema = json.loads(task.prompt_schema_json())
    assert tuple(schema["properties"].keys()) == R34_ROOT_KEY_ORDER
    defs = schema["$defs"]
    assert tuple(defs["ServiceModeV7"]["properties"].keys()) == (
        "loadMode",
        "originHandover",
        "destinationHandover",
    )

    sample = {
        "billOfLadingNumber": "MAEU123456789",
        "bookingNumber": "MAEU123456789",
        "negotiability": "non_negotiable",
        "serviceMode": {
            "loadMode": "FULL_CONTAINER_LOAD",
            "originHandover": "CONTAINER_YARD",
            "destinationHandover": "CONTAINER_YARD",
        },
        "numberOfOriginals": 3,
    }
    canon = task.canonicalize(sample)
    assert list(canon.keys()) == [
        "billOfLadingNumber",
        "bookingNumber",
        "negotiability",
        "serviceMode",
        "numberOfOriginals",
    ]
    assert canon == order_r34_target(sample)

    # Zero originals must be preserved (never dropped as falsy!).
    zero_orig = {
        "billOfLadingNumber": "SWB999",
        "negotiability": "non_negotiable",
        "numberOfOriginals": 0,
    }
    assert task.canonicalize(zero_orig)["numberOfOriginals"] == 0


def test_r34_service_mode_validation_invariants() -> None:
    # Empty serviceMode fails.
    with pytest.raises(ValueError, match="serviceMode must contain"):
        ServiceModeV7()
    # Unpaired handover fails.
    with pytest.raises(ValueError, match="populated together"):
        ServiceModeV7(originHandover="CONTAINER_YARD")
    with pytest.raises(ValueError, match="populated together"):
        ServiceModeV7(destinationHandover="FREE_OUT")
    # Load-only and handover-only both succeed.
    assert ServiceModeV7(loadMode="BREAKBULK").model_dump(exclude_none=True) == {
        "loadMode": "BREAKBULK"
    }
    assert ServiceModeV7(
        originHandover="DOOR", destinationHandover="CONTAINER_YARD"
    ).model_dump(exclude_none=True) == {
        "originHandover": "DOOR",
        "destinationHandover": "CONTAINER_YARD",
    }
    # Negative numberOfOriginals fails.
    with pytest.raises(ValueError):
        BillOfLadingR34DirectTarget.model_validate(
            {"negotiability": "non_negotiable", "numberOfOriginals": -1}
        )


def test_r34_mpci_projection_helpers() -> None:
    assert project_booking_number_to_mpci_reference("OB-20060334") == {
        "references": "BOOKING # OB-20060334"
    }
    fcl_cy = ServiceModeV7(
        loadMode="FULL_CONTAINER_LOAD",
        originHandover="CONTAINER_YARD",
        destinationHandover="CONTAINER_YARD",
    )
    assert project_service_mode_to_mpci(fcl_cy) == {
        "fullOrEmptyIndicatorCodes": "8",
        "serviceRequirementCode": "2",
        "handoverPair": {"origin": "CONTAINER_YARD", "destination": "CONTAINER_YARD"},
    }
    lcl = ServiceModeV7(loadMode="LESS_THAN_CONTAINER_LOAD")
    assert project_service_mode_to_mpci(lcl) == {
        "fullOrEmptyIndicatorCodes": "7",
        "serviceRequirementCode": "3",
    }
    bb = ServiceModeV7(loadMode="BREAKBULK")
    assert project_service_mode_to_mpci(bb) == {}
