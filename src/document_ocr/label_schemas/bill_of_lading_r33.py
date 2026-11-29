"""R33 direct decoder contract: document-logical order, literal casing/ports, declared totals."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any

from pydantic import Field, StringConstraints

from document_ocr.label_schemas.bill_of_lading import (
    AddressText,
    ApplicationText,
    CargoText,
    DescriptionText,
    NonNegativeQuantity,
)
from document_ocr.label_schemas.bill_of_lading_r32 import (
    GoodsItemDetailsV7 as R32GoodsItemDetailsV7,
)
from document_ocr.label_schemas.bill_of_lading_v7 import (
    BillOfLadingExtractionV7DirectTarget,
    _canonical_document_facts_v7,
)
from document_ocr.label_schemas.bill_of_lading_v7 import (
    CargoMassV7 as HistoricalCargoMassV7,
)
from document_ocr.label_schemas.bill_of_lading_v7 import (
    ContactsV7 as HistoricalContactsV7,
)
from document_ocr.label_schemas.bill_of_lading_v7 import (
    ExtractionPartiesV7 as HistoricalExtractionPartiesV7,
)
from document_ocr.label_schemas.bill_of_lading_v7 import (
    ExtractionPartyV7 as HistoricalExtractionPartyV7,
)
from document_ocr.label_schemas.bill_of_lading_v7 import (
    FreightV7 as HistoricalFreightV7,
)
from document_ocr.label_schemas.bill_of_lading_v7 import (
    LocationV7 as HistoricalLocationV7,
)
from document_ocr.label_schemas.bill_of_lading_v7 import (
    NotifyPartyV7 as HistoricalNotifyPartyV7,
)
from document_ocr.label_schemas.bill_of_lading_v7 import (
    OriginV7 as HistoricalOriginV7,
)
from document_ocr.label_schemas.bill_of_lading_v7 import (
    PackagesV7 as HistoricalPackagesV7,
)
from document_ocr.label_schemas.bill_of_lading_v7 import (
    PlacementV7 as HistoricalPlacementV7,
)
from document_ocr.label_schemas.bill_of_lading_v7 import (
    RouteV7 as HistoricalRouteV7,
)
from document_ocr.label_schemas.bill_of_lading_v7 import (
    TransportV7 as HistoricalTransportV7,
)
from document_ocr.label_schemas.bill_of_lading_v7 import (
    VolumeV7 as HistoricalVolumeV7,
)

_HS_PATTERN = r"^[0-9]{6,18}$"

# Exact document-logical key order for every object in the reduced R33 direct wire contract.
# Root and every nested $defs object must appear here so prompt_schema_json() (consumed by
# constrained-decoding grammar compilers) and canonical_json() can never drift out of sync.
R33_ROOT_KEY_ORDER: tuple[str, ...] = (
    "billOfLadingNumber",
    "originalBillOfLadingNumber",
    "masterBillOfLadingNumber",
    "negotiability",
    "parties",
    "transport",
    "route",
    "containerInformation",
    "goodsItemDetails",
    "freight",
    "placeOfIssue",
    "issueDate",
    "shippedOnBoardDate",
)

R33_DEF_KEY_ORDER: Mapping[str, tuple[str, ...]] = {
    "ExtractionPartiesV7": (
        "shipper",
        "consignee",
        "notifyParties",
        "forwardingAgent",
        "deliveryAgent",
        "consolidator",
    ),
    "ExtractionPartyV7": (
        "sameAs",
        "name",
        "addressLine",
        "country",
        "contactDetails",
    ),
    "NotifyPartyV7": (
        "sameAs",
        "name",
        "addressLine",
        "country",
        "contactDetails",
    ),
    "ContactsV7": (
        "contactName",
        "phoneNumbers",
        "emailAddresses",
        "websiteUrls",
    ),
    "TransportV7": (
        "vesselName",
        "voyageNumber",
        "vesselImoNumber",
    ),
    "RouteV7": (
        "placeOfReceipt",
        "portOfLoading",
        "transshipmentPort",
        "portOfDischarge",
        "placeOfDelivery",
        "finalDestination",
    ),
    "LocationV7": (
        "name",
        "country",
    ),
    "ContainerInformationV7": (
        "equipmentIdentifier",
        "sizeCategory",
        "typeCategory",
        "typeDescription",
        "sealNumbers",
        "verifiedGrossMass",
        "temperatureSetpoint",
    ),
    "MassV7": (
        "value",
        "unit",
    ),
    "TemperatureV7": (
        "value",
        "unit",
    ),
    "GoodsItemDetailsV7": (
        "description",
        "hsCodes",
        "origin",
        "numberAndTypeOfPackages",
        "grossWeight",
        "netWeight",
        "volume",
        "dangerousGoods",
        "handlingInstructions",
        "splitGoodsPlacement",
    ),
    "OriginV7": (
        "name",
        "identifier",
    ),
    "PackagesV7": (
        "packageQuantity",
        "typeCategory",
        "typeOfPackages",
    ),
    "CargoMassV7": (
        "value",
        "unit",
    ),
    "VolumeV7": (
        "value",
        "unit",
    ),
    "DangerousGoodsV7": (
        "unNumber",
        "hazardCategory",
        "subsidiaryHazardCategories",
        "packingGroupCategory",
        "flashPoint",
    ),
    "FlashPointV7": ("temperature",),
    "PlacementV7": (
        "equipmentIdentifier",
        "packageQuantity",
    ),
    "FreightV7": (
        "paymentArrangement",
        "paymentPlace",
    ),
}

# Child-object definition map used by order_r33_target() so every nested dictionary
# is ordered against its exact schema definition without guessing from key names.
_CHILD_DEF_BY_PARENT: Mapping[str, Mapping[str, str]] = {
    "__root__": {
        "parties": "ExtractionPartiesV7",
        "transport": "TransportV7",
        "route": "RouteV7",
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


def _order_mapping(
    mapping: Mapping[str, Any],
    order: tuple[str, ...],
    *,
    context: str,
    require_exact: bool,
) -> dict[str, Any]:
    unknown = sorted(set(mapping) - set(order))
    if unknown:
        raise ValueError(f"unexpected R33 keys in {context}: {', '.join(unknown)}")
    if require_exact:
        missing = sorted(set(order) - set(mapping))
        if missing:
            raise ValueError(f"missing expected R33 keys in {context}: {', '.join(missing)}")
    return {key: mapping[key] for key in order if key in mapping}


def _order_object(value: Mapping[str, Any], def_name: str) -> dict[str, Any]:
    order = R33_ROOT_KEY_ORDER if def_name == "__root__" else R33_DEF_KEY_ORDER[def_name]
    ordered = _order_mapping(value, order, context=def_name, require_exact=False)
    child_defs = _CHILD_DEF_BY_PARENT.get(def_name, {})
    result: dict[str, Any] = {}
    for key, child in ordered.items():
        child_def = child_defs.get(key)
        if child_def is None or child is None:
            result[key] = child
        elif isinstance(child, dict):
            result[key] = _order_object(child, child_def)
        elif isinstance(child, list):
            result[key] = [
                _order_object(item, child_def) if isinstance(item, dict) else item
                for item in child
            ]
        else:
            result[key] = child
    return result


def order_r33_target(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of one R33 target ordered in exact document-logical wire order."""

    return _order_object(value, "__root__")


def _sort_schema_metadata(value: Any) -> Any:
    """Stabilize non-property JSON Schema metadata keys while preserving property order."""

    if isinstance(value, dict):
        return {key: _sort_schema_metadata(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_sort_schema_metadata(item) for item in value]
    return value


def order_r33_prompt_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Order root and $defs properties in exact R33 wire order for constrained decoding."""

    ordered = _sort_schema_metadata(schema)
    ordered["properties"] = _order_mapping(
        ordered["properties"],
        R33_ROOT_KEY_ORDER,
        context="root.properties",
        require_exact=True,
    )
    definitions = ordered.get("$defs")
    if not isinstance(definitions, dict):
        raise ValueError("R33 prompt schema lacks $defs")
    unknown_defs = sorted(set(definitions) - set(R33_DEF_KEY_ORDER))
    missing_defs = sorted(set(R33_DEF_KEY_ORDER) - set(definitions))
    if unknown_defs or missing_defs:
        raise ValueError(
            f"R33 prompt schema $defs mismatch: unknown={unknown_defs}, missing={missing_defs}"
        )
    ordered_defs: dict[str, Any] = {}
    for def_name in sorted(definitions):
        definition = dict(definitions[def_name])
        definition["properties"] = _order_mapping(
            definition["properties"],
            R33_DEF_KEY_ORDER[def_name],
            context=f"$defs.{def_name}.properties",
            require_exact=True,
        )
        ordered_defs[def_name] = definition
    ordered["$defs"] = ordered_defs
    return ordered


# Keep V7 nested-definition class names so reduced-field pruning and task-constraints
# injection share the same $defs keys as V7/R32 without mutating historical schemas.
class LocationV7(HistoricalLocationV7):
    """R33 locality: literal printed locality/facility wording in source casing."""

    name: ApplicationText | None = Field(
        default=None,
        description=(
            "Literal printed locality, port or facility name in source OCR casing. "
            "Preserve printed port/terminal wording belonging to the value span; strip "
            "only an attached country name/code or UN/LOCODE. Do not strip PORT or "
            "TERMINAL mechanically and do not normalize casing."
        ),
    )


class ContactsV7(HistoricalContactsV7):
    """R33 party contacts with source-cased contact names."""

    contactName: ApplicationText | None = Field(
        default=None,
        description=(
            "Explicitly identified contact person names in source OCR casing, in source "
            "order, separated by '; ' when several are printed. Uncaptioned identity "
            "names belong in the party name."
        ),
    )


class RouteV7(HistoricalRouteV7):
    """R33 transport route locations using literal printed locality/facility wording."""

    placeOfReceipt: LocationV7 | None = Field(
        default=None,
        description=HistoricalRouteV7.model_fields["placeOfReceipt"].description,
    )
    portOfLoading: LocationV7 | None = Field(
        default=None,
        description=HistoricalRouteV7.model_fields["portOfLoading"].description,
    )
    transshipmentPort: LocationV7 | None = Field(
        default=None,
        description=HistoricalRouteV7.model_fields["transshipmentPort"].description,
    )
    portOfDischarge: LocationV7 | None = Field(
        default=None,
        description=HistoricalRouteV7.model_fields["portOfDischarge"].description,
    )
    placeOfDelivery: LocationV7 | None = Field(
        default=None,
        description=HistoricalRouteV7.model_fields["placeOfDelivery"].description,
    )
    finalDestination: LocationV7 | None = Field(
        default=None,
        description=HistoricalRouteV7.model_fields["finalDestination"].description,
    )


class TransportV7(HistoricalTransportV7):
    """R33 main-carriage vessel and voyage with source-cased vessel names."""

    vesselName: ApplicationText | None = Field(
        default=None,
        description=(
            "Printed main-carriage vessel name in source OCR casing, excluding a "
            "separate voyage number and field caption."
        ),
    )


class CargoMassV7(HistoricalCargoMassV7):
    """R33 declared goods mass without unprinted arithmetic summation."""

    value: float = Field(
        gt=0,
        allow_inf_nan=False,
        description=(
            "Explicitly printed goods mass, parsing source decimal and thousands "
            "separators. Extract declared totals only; do not sum unprinted portions "
            "or multiply a package capacity by an assumed count. When both kilogram and "
            "pound weights are printed for the same mass, extract kilogram."
        ),
    )


class VolumeV7(HistoricalVolumeV7):
    """R33 declared goods volume without unprinted arithmetic summation."""

    value: float = Field(
        gt=0,
        allow_inf_nan=False,
        description=(
            "Explicitly printed goods volume. Extract declared totals only; do not sum "
            "unprinted container or line portions."
        ),
    )


class OriginV7(HistoricalOriginV7):
    """R33 goods origin preserving literal source casing."""

    name: ApplicationText | None = Field(
        default=None,
        description=(
            "Printed goods-origin place or country name, typically an origin or "
            "manufacture declaration; retain literal source wording and casing."
        ),
    )


class FreightV7(HistoricalFreightV7):
    """R33 freight terms with literal source-cased payment place."""

    paymentPlace: LocationV7 | None = Field(
        default=None,
        description=HistoricalFreightV7.model_fields["paymentPlace"].description,
    )


class PackagesV7(HistoricalPackagesV7):
    """R33 declared shipment packages without unprinted arithmetic summation."""

    packageQuantity: NonNegativeQuantity | None = Field(
        default=None,
        description=(
            "Explicitly printed shipment package count for this goods item. Extract "
            "declared counts only; do not add unprinted portions across containers or "
            "separate package rows. Keep paired with its package type; quantity may be "
            "omitted when only per-container counts are printed and no shipment total "
            "is declared."
        ),
    )


class PlacementV7(HistoricalPlacementV7):
    """R33 per-container goods placement without unprinted arithmetic summation."""

    packageQuantity: NonNegativeQuantity | None = Field(
        default=None,
        description=(
            "Explicitly printed package count owned by this container. Do not sum "
            "distinct printed package-unit counts into an unprinted scalar total; emit "
            "separate printed placement rows or omit the unprinted sum. Keep known "
            "membership with unknown count."
        ),
    )


class ExtractionPartyV7(HistoricalExtractionPartyV7):
    """R33 party preserving source OCR casing on names, addresses and contact names."""

    name: ApplicationText | None = Field(
        default=None,
        description=(
            "Printed party identity in source OCR casing, preserving spelling and "
            "uncaptioned personal names under the company. Follow linked identity "
            "continuations even after a page break or tax/contact lines. Represent one "
            "entity for the declared document role, paired only with that entity's "
            "owned address, country and contacts."
        ),
    )
    addressLine: AddressText | None = Field(
        default=None,
        description=(
            "Complete party-owned postal address in source OCR casing, including "
            "buildings, districts, localities, postcode and country wherever printed. "
            "Preserve printed punctuation, delimiters, wording, numbers and order; join "
            "physical lines with a space without adding commas."
        ),
    )
    contactDetails: ContactsV7 | None = Field(
        default=None,
        description=HistoricalExtractionPartyV7.model_fields["contactDetails"].description,
    )


class NotifyPartyV7(HistoricalNotifyPartyV7):
    """R33 notify party preserving source OCR casing and explicit sameAs decision."""

    name: ApplicationText | None = Field(
        default=None,
        description=ExtractionPartyV7.model_fields["name"].description,
    )
    addressLine: AddressText | None = Field(
        default=None,
        description=ExtractionPartyV7.model_fields["addressLine"].description,
    )
    contactDetails: ContactsV7 | None = Field(
        default=None,
        description=HistoricalExtractionPartyV7.model_fields["contactDetails"].description,
    )


class ExtractionPartiesV7(HistoricalExtractionPartiesV7):
    """R33 shipment parties by document-supported role."""

    shipper: ExtractionPartyV7 | None = Field(
        default=None,
        description=HistoricalExtractionPartiesV7.model_fields["shipper"].description,
    )
    consignee: ExtractionPartyV7 | None = Field(
        default=None,
        description=HistoricalExtractionPartiesV7.model_fields["consignee"].description,
    )
    notifyParties: tuple[NotifyPartyV7, ...] | None = Field(
        default=None,
        min_length=1,
        description=HistoricalExtractionPartiesV7.model_fields["notifyParties"].description,
    )
    carrier: ExtractionPartyV7 | None = Field(
        default=None,
        description=HistoricalExtractionPartiesV7.model_fields["carrier"].description,
    )
    forwardingAgent: ExtractionPartyV7 | None = Field(
        default=None,
        description=HistoricalExtractionPartiesV7.model_fields["forwardingAgent"].description,
    )
    deliveryAgent: ExtractionPartyV7 | None = Field(
        default=None,
        description=HistoricalExtractionPartiesV7.model_fields["deliveryAgent"].description,
    )
    consolidator: ExtractionPartyV7 | None = Field(
        default=None,
        description=HistoricalExtractionPartiesV7.model_fields["consolidator"].description,
    )


class GoodsItemDetailsV7(R32GoodsItemDetailsV7):
    """R33 goods item: source casing, digits-only HS, declared totals only."""

    description: DescriptionText | None = Field(
        default=None,
        description=(
            "Copy the main product-description block in printed order and source OCR "
            "casing, including genuine continuations across pages or interleaved "
            "columns. Join physical lines with spaces and preserve printed punctuation, "
            "words and numbers. Exclude separately owned Marks/Numbers, references, "
            "standalone totals, equipment/party data, carrier boilerplate and separate "
            "HS/DG code fields."
        ),
    )
    grossWeight: CargoMassV7 | None = Field(
        default=None,
        description=R32GoodsItemDetailsV7.model_fields["grossWeight"].description,
    )
    netWeight: CargoMassV7 | None = Field(
        default=None,
        description=R32GoodsItemDetailsV7.model_fields["netWeight"].description,
    )
    volume: VolumeV7 | None = Field(
        default=None,
        description=R32GoodsItemDetailsV7.model_fields["volume"].description,
    )
    hsCodes: tuple[Annotated[str, StringConstraints(pattern=_HS_PATTERN)], ...] | None = Field(
        default=None,
        min_length=1,
        description=R32GoodsItemDetailsV7.model_fields["hsCodes"].description,
    )
    handlingInstructions: tuple[CargoText, ...] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Literal goods or shipment-specific carriage, storage, stowage, "
            "segregation, handling or delivery/release instructions in source OCR "
            "casing and source order. Join genuine continuations with whitespace; "
            "preserve punctuation and numbers without summaries."
        ),
    )
    origin: OriginV7 | None = Field(
        default=None,
        description=R32GoodsItemDetailsV7.model_fields["origin"].description,
    )
    numberAndTypeOfPackages: tuple[PackagesV7, ...] | None = Field(
        default=None,
        min_length=1,
        description=R32GoodsItemDetailsV7.model_fields["numberAndTypeOfPackages"].description,
    )
    splitGoodsPlacement: tuple[PlacementV7, ...] | None = Field(
        default=None,
        min_length=1,
        description=R32GoodsItemDetailsV7.model_fields["splitGoodsPlacement"].description,
    )


class BillOfLadingR33DirectTarget(BillOfLadingExtractionV7DirectTarget):
    """R33 direct decoder target with document-logical wire ordering."""

    placeOfIssue: LocationV7 | None = Field(
        default=None,
        description=BillOfLadingExtractionV7DirectTarget.model_fields["placeOfIssue"].description,
    )
    route: RouteV7 | None = Field(
        default=None,
        description=BillOfLadingExtractionV7DirectTarget.model_fields["route"].description,
    )
    transport: TransportV7 | None = Field(
        default=None,
        description=BillOfLadingExtractionV7DirectTarget.model_fields["transport"].description,
    )
    freight: FreightV7 | None = Field(
        default=None,
        description=BillOfLadingExtractionV7DirectTarget.model_fields["freight"].description,
    )
    parties: ExtractionPartiesV7 | None = Field(
        default=None,
        description=BillOfLadingExtractionV7DirectTarget.model_fields["parties"].description,
    )
    goodsItemDetails: tuple[GoodsItemDetailsV7, ...] | None = Field(
        default=None,
        min_length=1,
        description=BillOfLadingExtractionV7DirectTarget.model_fields[
            "goodsItemDetails"
        ].description,
    )

    def canonical_target(self) -> dict[str, Any]:
        return order_r33_target(_canonical_document_facts_v7(self))
