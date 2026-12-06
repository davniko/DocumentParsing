"""R34 direct decoder contract: extends R33 with bookingNumber, numberOfOriginals, and serviceMode.

Historical R33 contracts remain immutable for prior-run reproduction. R34 keeps every R33 field,
validator, and document-logical ordering rule intact while adding three high-signal, low-friction
document fields using semantic categories that map deterministically to MPCI/CUSCAR downstream.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import Field, model_validator

from document_ocr.label_schemas.bill_of_lading import ApplicationText
from document_ocr.label_schemas.bill_of_lading_r33 import (
    R33_DEF_KEY_ORDER,
    BillOfLadingR33DirectTarget,
    _order_mapping,
    _sort_schema_metadata,
)
from document_ocr.label_schemas.bill_of_lading_v7 import _canonical_document_facts_v7
from document_ocr.label_schemas.common import LabelSchemaModel

LoadModeCategory = Literal[
    "FULL_CONTAINER_LOAD",
    "LESS_THAN_CONTAINER_LOAD",
    "FCL_TO_LCL",
    "LCL_TO_FCL",
    "BREAKBULK",
]

OriginHandoverCategory = Literal[
    "CONTAINER_YARD",
    "CONTAINER_FREIGHT_STATION",
    "DOOR",
    "PORT",
    "PIER",
    "RAIL_RAMP",
    "FREE_IN",
]

DestinationHandoverCategory = Literal[
    "CONTAINER_YARD",
    "CONTAINER_FREIGHT_STATION",
    "DOOR",
    "PORT",
    "PIER",
    "RAIL_RAMP",
    "FREE_OUT",
]

OriginalBillCount = Annotated[int, Field(ge=0, le=99)]


class ServiceModeV7(LabelSchemaModel):
    """Explicit shipment containerization load mode and origin/destination handover mode.

    Separates container load consolidation (`FCL`/`LCL`/`BREAKBULK`) from origin-to-destination
    handover terms (`CY/CY`, `CFS/CFS`, `CY/FO`, `SD/CY`, `DOOR/DOOR`, etc.) so documents printing
    both (e.g. `FCL/FCL CY/CY`) are captured losslessly without arbitrary precedence rules.
    """

    loadMode: LoadModeCategory | None = Field(
        default=None,
        description=(
            "Semantic containerization/load mode when explicitly declared for this shipment: "
            "FULL_CONTAINER_LOAD for FCL or FCL/FCL; LESS_THAN_CONTAINER_LOAD for LCL or LCL/LCL; "
            "FCL_TO_LCL for FCL/LCL; LCL_TO_FCL for LCL/FCL; BREAKBULK for explicit breakbulk "
            "shipment declarations. Exclude generic legal clauses such as '(for non-containerized "
            "cargo)' or liability disclaimers, and never infer FCL merely from container rows."
        ),
    )
    originHandover: OriginHandoverCategory | None = Field(
        default=None,
        description=(
            "Semantic origin/receipt handover point from an explicit movement/service pair "
            "(left side of X/Y, X-Y, or X TO Y): CONTAINER_YARD (CY), CONTAINER_FREIGHT_STATION "
            "(CFS), DOOR (DOOR/DR/SD/Store Door/House), PORT (PORT), PIER (PIER), RAIL_RAMP "
            "(RAMP/RAIL), or FREE_IN (FI/Free In). Must be paired with destinationHandover. "
            "Exclude generic B/L form titles such as 'FOR COMBINED TRANSPORT OR PORT TO PORT'."
        ),
    )
    destinationHandover: DestinationHandoverCategory | None = Field(
        default=None,
        description=(
            "Semantic destination/delivery handover point from an explicit movement/service pair "
            "(right side of X/Y, X-Y, or X TO Y): CONTAINER_YARD (CY), CONTAINER_FREIGHT_STATION "
            "(CFS), DOOR (DOOR/DR/SD/Store Door/House), PORT (PORT), PIER (PIER), RAIL_RAMP "
            "(RAMP/RAIL), or FREE_OUT (FO/Free Out). Must be paired with originHandover. "
            "Exclude generic B/L form titles such as 'FOR COMBINED TRANSPORT OR PORT TO PORT'."
        ),
    )

    @model_validator(mode="after")
    def service_mode_is_nonempty_and_handover_is_paired(self) -> ServiceModeV7:
        if (self.originHandover is None) != (self.destinationHandover is None):
            raise ValueError("originHandover and destinationHandover must be populated together")
        if self.loadMode is None and self.originHandover is None:
            raise ValueError("serviceMode must contain loadMode and/or handover endpoints")
        return self


# Exact document-logical key order for every object in the reduced R34 direct wire contract.
R34_ROOT_KEY_ORDER: tuple[str, ...] = (
    "billOfLadingNumber",
    "originalBillOfLadingNumber",
    "masterBillOfLadingNumber",
    "bookingNumber",
    "negotiability",
    "parties",
    "transport",
    "route",
    "serviceMode",
    "containerInformation",
    "goodsItemDetails",
    "freight",
    "numberOfOriginals",
    "placeOfIssue",
    "issueDate",
    "shippedOnBoardDate",
)

R34_DEF_KEY_ORDER: Mapping[str, tuple[str, ...]] = {
    **R33_DEF_KEY_ORDER,
    "ServiceModeV7": (
        "loadMode",
        "originHandover",
        "destinationHandover",
    ),
}

_R34_CHILD_DEF_BY_PARENT: Mapping[str, Mapping[str, str]] = {
    "__root__": {
        "parties": "ExtractionPartiesV7",
        "transport": "TransportV7",
        "route": "RouteV7",
        "serviceMode": "ServiceModeV7",
        "containerInformation": "ContainerInformationV7",
        "goodsItemDetails": "GoodsItemDetailsV7",
        "freight": "FreightV7",
        "placeOfIssue": "LocationV7",
    },
    "ExtractionPartiesV7": {
        "shipper": "ExtractionPartyV7",
        "consignee": "ExtractionPartyV7",
        "notifyParties": "NotifyPartyV7",
        "forwardingAgent": "ExtractionPartyV7",
        "deliveryAgent": "ExtractionPartyV7",
        "consolidator": "ExtractionPartyV7",
    },
    "ExtractionPartyV7": {"contactDetails": "ContactsV7"},
    "NotifyPartyV7": {"contactDetails": "ContactsV7"},
    "RouteV7": {
        "placeOfReceipt": "LocationV7",
        "portOfLoading": "LocationV7",
        "transshipmentPort": "LocationV7",
        "portOfDischarge": "LocationV7",
        "placeOfDelivery": "LocationV7",
        "finalDestination": "LocationV7",
    },
    "ContainerInformationV7": {
        "verifiedGrossMass": "MassV7",
        "temperatureSetpoint": "TemperatureV7",
    },
    "GoodsItemDetailsV7": {
        "origin": "OriginV7",
        "numberAndTypeOfPackages": "PackagesV7",
        "grossWeight": "CargoMassV7",
        "netWeight": "CargoMassV7",
        "volume": "VolumeV7",
        "dangerousGoods": "DangerousGoodsV7",
        "splitGoodsPlacement": "PlacementV7",
    },
    "DangerousGoodsV7": {"flashPoint": "FlashPointV7"},
    "FlashPointV7": {"temperature": "TemperatureV7"},
    "FreightV7": {"paymentPlace": "LocationV7"},
}


def _order_r34_object(value: Mapping[str, Any], def_name: str) -> dict[str, Any]:
    order = R34_ROOT_KEY_ORDER if def_name == "__root__" else R34_DEF_KEY_ORDER[def_name]
    ordered = _order_mapping(value, order, context=def_name, require_exact=False)
    child_defs = _R34_CHILD_DEF_BY_PARENT.get(def_name, {})
    result: dict[str, Any] = {}
    for key, child in ordered.items():
        child_def = child_defs.get(key)
        if child_def is None or child is None:
            result[key] = child
        elif isinstance(child, dict):
            result[key] = _order_r34_object(child, child_def)
        elif isinstance(child, list):
            result[key] = [
                _order_r34_object(item, child_def) if isinstance(item, dict) else item
                for item in child
            ]
        else:
            result[key] = child
    return result


def order_r34_target(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of one R34 target ordered in exact document-logical wire order."""

    return _order_r34_object(value, "__root__")


def order_r34_prompt_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Order root and $defs properties in exact R34 wire order for constrained decoding."""

    ordered = _sort_schema_metadata(schema)
    ordered["properties"] = _order_mapping(
        ordered["properties"],
        R34_ROOT_KEY_ORDER,
        context="root.properties",
        require_exact=True,
    )
    definitions = ordered.get("$defs")
    if not isinstance(definitions, dict):
        raise ValueError("R34 prompt schema lacks $defs")
    unknown_defs = sorted(set(definitions) - set(R34_DEF_KEY_ORDER))
    missing_defs = sorted(set(R34_DEF_KEY_ORDER) - set(definitions))
    if unknown_defs or missing_defs:
        raise ValueError(
            f"R34 prompt schema $defs mismatch: unknown={unknown_defs}, missing={missing_defs}"
        )
    ordered_defs: dict[str, Any] = {}
    for def_name in sorted(definitions):
        definition = dict(definitions[def_name])
        definition["properties"] = _order_mapping(
            definition["properties"],
            R34_DEF_KEY_ORDER[def_name],
            context=f"$defs.{def_name}.properties",
            require_exact=True,
        )
        ordered_defs[def_name] = definition
    ordered["$defs"] = ordered_defs
    return ordered


class BillOfLadingR34DirectTarget(BillOfLadingR33DirectTarget):
    """R34 direct decoder target: R33 + bookingNumber, numberOfOriginals, and serviceMode."""

    bookingNumber: ApplicationText | None = Field(
        default=None,
        description=(
            "Explicit carrier or forwarder booking number/reference printed under a Booking No., "
            "Booking Number, Booking Ref., BKG No., or B/N heading. Preserve verbatim OCR casing "
            "and separators without the caption. Retain when it legitimately equals the B/L "
            "number under its own Booking heading; omit when blank or a placeholder (N/A, NONE, "
            "NIL, XXXXX). Do not copy unrelated Service Contract, Export, or Shipper references."
        ),
    )
    serviceMode: ServiceModeV7 | None = Field(
        default=None,
        description=(
            "Explicit shipment load mode (FCL/LCL/BREAKBULK) and/or origin-to-destination "
            "handover service mode (CY/CY, CFS/CFS, CY/FO, SD/CY, DOOR/CFS, etc.) using semantic "
            "categories. Omit when absent or when only generic form title boilerplate appears."
        ),
    )
    numberOfOriginals: OriginalBillCount | None = Field(
        default=None,
        description=(
            "Explicit non-negative integer count of original Bills of Lading or Waybills issued "
            "(e.g., 'THREE (3)' -> 3, 'ZERO (0)' / 'NIL' under originals heading -> 0, '1 Of "
            "THREE' sequence -> 3 total originals, explicit witness clause 'TWO (2) original "
            "Bs/L have been signed' -> 2). Omit when the box is blank, contains only non-numeric "
            "release wording such as EXPRESS/SWB, or only states a generic witness boilerplate "
            "referencing another empty box. Never infer 0 solely from SEA WAYBILL or negotiability."
        ),
    )

    def canonical_target(self) -> dict[str, Any]:
        return order_r34_target(_canonical_document_facts_v7(self))
