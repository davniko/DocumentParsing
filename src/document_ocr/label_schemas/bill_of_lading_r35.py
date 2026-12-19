"""R35 direct decoder contract: full Section 17 MPCI/CUSCAR schema with 3-axis packages.

Historical R32/R33/R34 contracts remain immutable for prior-run reproduction. R35 is a clean,
self-contained direct wire contract implementing every locked Section 17 policy decision:
  - `documentType`: 5-value semantic title-banner enum (`BGM 1001`).
  - `transport.carrierName` (+ optional `carrierCode`): OCR-grounded carrier/NVOCC identity.
  - `parties.<role>.partyIdentifiers[]`: 10-value fully semantic typed party tax/VAT/ID list.
  - `containerInformation[].seals[]`: structured `{sealNumber, sealingParty?}` replacing flat
    `sealNumbers[]`, with a 5-value optional semantic `sealingParty` enum.
  - `goodsItemDetails[].marksAndNumbers`: verbatim physical package shipping marks (excluding
    container/seal/equipment lines; preserving explicit printed `"N/M"` / `"NO MARKS"`).
  - `goodsItemDetails[].numberAndTypeOfPackages[]`: 3-axis compositional package representation
    (`packageFamily` 44-value semantic enum, optional `packageMaterial` 12-value enum, optional
    sorted `packageQualifiers[]` 12-value enum, and strict mutually-exclusive `typeOfPackages`
    ONLY when `packageFamily == "OTHER_PACKAGE_TYPE"`).
  - `goodsItemDetails[].handlingInstructions`: tightened strictly to the 3 physical UN/EDIFACT
    `SG14 HAN` categories (care/stackability/storage, vessel stowage/DG segregation, reefer
    ventilation/humidity excluding pure numeric carrying temperatures).

Every categorical vocabulary is a closed, self-contained `Literal` enum directly on the schema,
eliminating external `task-constraints.json` vocabulary drift.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from typing import Annotated, Any, Literal

from pydantic import Field, StringConstraints, model_validator

from document_ocr.label_schemas.bill_of_lading import (
    AddressText,
    ApplicationText,
    CargoText,
    ContainerIdentifier,
    CountryText,
    DescriptionText,
    NonNegativeQuantity,
    PackageTypeText,
    PartyReference,
)
from document_ocr.label_schemas.bill_of_lading_r33 import (
    CargoMassV7,
    ContactsV7,
    FreightV7,
    LocationV7,
    OriginV7,
    PlacementV7,
    RouteV7,
    VolumeV7,
    _order_mapping,
    _sort_schema_metadata,
)
from document_ocr.label_schemas.bill_of_lading_r34 import OriginalBillCount, ServiceModeV7
from document_ocr.label_schemas.bill_of_lading_v5 import ContainerSizeCategory
from document_ocr.label_schemas.bill_of_lading_v6 import ContainerTypeCategory
from document_ocr.label_schemas.bill_of_lading_v7 import (
    DangerousGoodsV7,
    MassV7,
    TemperatureV7,
)
from document_ocr.label_schemas.common import LabelSchemaModel

_HS_PATTERN = r"^[0-9]{6,18}$"
_IMO_PATTERN = r"^[0-9]{7}$"
_SCAC_PATTERN = r"^[A-Z]{2,4}$"

DocumentTypeR35 = Literal[
    "BILL_OF_LADING",
    "SEA_WAYBILL",
    "HOUSE_BILL_OF_LADING",
    "MASTER_BILL_OF_LADING",
    "MULTIMODAL_TRANSPORT_DOCUMENT",
]

PartyIdentifierTypeR35 = Literal[
    "VALUE_ADDED_TAX_NUMBER",
    "TAX_REGISTRATION_NUMBER",
    "TAX_IDENTIFICATION_NUMBER",
    "UNIFIED_SOCIAL_CREDIT_CODE",
    "ECONOMIC_OPERATOR_REGISTRATION_NUMBER",
    "IMPORTER_EXPORTER_REGISTRATION_NUMBER",
    "COMMERCIAL_REGISTRATION_NUMBER",
    "NATIONAL_IDENTITY_NUMBER",
    "PASSPORT_NUMBER",
    "OTHER_PARTY_IDENTIFIER",
]

SealingPartyR35 = Literal[
    "CARRIER",
    "SHIPPER",
    "CUSTOMS",
    "TERMINAL_OR_AGENT",
    "INSPECTION_AGENCY",
]

PackageFamilyR35 = Literal[
    "PACKAGE",
    "PALLET",
    "CARTON",
    "BAG",
    "DRUM",
    "PIECE",
    "BOX",
    "ROLL",
    "BUNDLE",
    "UNIT",
    "UNPACKAGED",
    "CASE",
    "INTERMEDIATE_BULK_CONTAINER",
    "BALE",
    "BULK",
    "VEHICLE",
    "REEL",
    "CRATE",
    "LOT",
    "SET",
    "FLEXITANK",
    "FLEXIBAG",
    "COIL",
    "SKID",
    "SACK",
    "SLAB",
    "BLOCK",
    "OCTABIN",
    "BIN",
    "RACK",
    "TANK",
    "BARREL",
    "BOTTLE",
    "BUCKET",
    "CAN",
    "CASK",
    "CYLINDER",
    "INGOT",
    "JERRICAN",
    "PARCEL",
    "SHEET",
    "TRAY",
    "TUBE",
    "OTHER_PACKAGE_TYPE",
]

PackageMaterialR35 = Literal[
    "WOOD",
    "PLASTIC",
    "STEEL",
    "METAL",
    "ALUMINIUM",
    "PAPER",
    "CARDBOARD",
    "FIBREBOARD",
    "FIBRE",
    "TEXTILE",
    "PLYWOOD",
    "GLASS",
]

PackageQualifierR35 = Literal[
    "MULTI_WALL",
    "FLEXIBLE",
    "RIGID",
    "JUMBO",
    "SUPER_BULK",
    "OPEN_HEAD",
    "CLOSED_HEAD",
    "SOLID_BULK",
    "LIQUID_BULK",
    "COMPRESSED",
    "NON_COMPRESSED",
    "SINGLE_UNIT",
]


class PartyIdentifierR35(LabelSchemaModel):
    """One explicit party-owned tax, VAT, customs, commercial, or identity registration."""

    identifierType: PartyIdentifierTypeR35 = Field(
        description=(
            "Semantic category of this party-owned registration identifier: "
            "VALUE_ADDED_TAX_NUMBER (VAT/TVA/USt-IdNr), TAX_REGISTRATION_NUMBER (UAE TRN, "
            "GST/GSTIN), TAX_IDENTIFICATION_NUMBER (Tax ID/TIN/EIN/CNPJ/CPF/RFC/RUC/NIF/CIF/"
            "NIP/ABN/PAN), UNIFIED_SOCIAL_CREDIT_CODE (China 18-char USCI), "
            "ECONOMIC_OPERATOR_REGISTRATION_NUMBER (EORI), "
            "IMPORTER_EXPORTER_REGISTRATION_NUMBER (Exporter/Importer ID, IEC), "
            "COMMERCIAL_REGISTRATION_NUMBER (C.R. No., Trade License), "
            "NATIONAL_IDENTITY_NUMBER (Emirates ID, National ID), PASSPORT_NUMBER, or "
            "OTHER_PARTY_IDENTIFIER (DUNS, LEI, or other party registry ID)."
        ),
    )
    value: ApplicationText = Field(
        description=(
            "Verbatim OCR registration value without its caption (e.g., strip 'VAT NO:', "
            "'TRN:', 'USCI:'). Exclude shipment-level customs filing IDs such as Egypt ACID."
        ),
    )


class ExtractionPartyR35(LabelSchemaModel):
    """R35 party preserving source OCR casing, contacts, and typed party identifiers."""

    sameAs: PartyReference | None = Field(
        default=None,
        description=(
            "Notify-party reference to an emitted shipper or consignee only when OCR "
            "explicitly says same as that role. Replaces name, address, country, and "
            "partyIdentifiers; separate contact overrides may remain."
        ),
    )
    name: ApplicationText | None = Field(
        default=None,
        description=(
            "Printed party identity in source OCR casing, preserving spelling and "
            "uncaptioned personal names under the company. Exclude agency-role captions, "
            "bare TO ORDER, share-capital text, and company registration boilerplate."
        ),
    )
    addressLine: AddressText | None = Field(
        default=None,
        description=(
            "Complete party-owned postal address in source OCR casing, joining physical "
            "lines with a space without adding commas. Preserve printed punctuation, "
            "numbers, and country wording; strip POSTAL CODE/ZIP/ADD captions and tax IDs."
        ),
    )
    country: CountryText | None = Field(
        default=None,
        description=(
            "Preferred English uppercase country name explicitly supported by this party's "
            "owned OCR address wording or country code."
        ),
    )
    contactDetails: ContactsV7 | None = Field(
        default=None,
        description=(
            "Explicitly owned contact people, telephone numbers, email addresses, and "
            "websites. Exclude fax numbers and unowned carrier footer details."
        ),
    )
    partyIdentifiers: tuple[PartyIdentifierR35, ...] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Explicit party-owned tax, VAT, customs, commercial, or personal identifiers "
            "belonging to this role, whether printed inside the party box or in the cargo "
            "description/remarks (e.g., 'EXPORTER VAT NUMBER', 'IMPORTER TAX NUMBER'). "
            "Exclude shipment-level filing IDs such as Egypt ACID."
        ),
    )

    @model_validator(mode="after")
    def valid_party_r35(self) -> ExtractionPartyR35:
        identity = (self.name, self.addressLine, self.country, self.partyIdentifiers)
        if self.sameAs is not None and any(value is not None for value in identity):
            raise ValueError(
                "sameAs replaces name/address/country/partyIdentifiers, not contact overrides"
            )
        if self.sameAs is None and not any(
            value is not None for value in (*identity, self.contactDetails)
        ):
            raise ValueError("party requires details or an explicit sameAs relation")
        if self.partyIdentifiers is not None:
            keys = [(item.identifierType, item.value) for item in self.partyIdentifiers]
            if len(keys) != len(set(keys)):
                raise ValueError("partyIdentifiers must be unique per party")
        return self


class NotifyPartyR35(ExtractionPartyR35):
    """R35 notify party with explicit sameAs null-or-role decision."""

    sameAs: PartyReference | None = Field(
        description=(
            "shipper or consignee when this notify block explicitly refers to that role "
            "(including unambiguous AS ABOVE); otherwise null for a printed independent "
            "party. Matching names/addresses alone do not establish a reference."
        ),
    )


class ExtractionPartiesR35(LabelSchemaModel):
    """R35 shipment parties by document-supported role (excluding redundant carrier block)."""

    shipper: ExtractionPartyR35 | None = Field(default=None)
    consignee: ExtractionPartyR35 | None = Field(default=None)
    notifyParties: tuple[NotifyPartyR35, ...] | None = Field(default=None, min_length=1)
    forwardingAgent: ExtractionPartyR35 | None = Field(default=None)
    deliveryAgent: ExtractionPartyR35 | None = Field(default=None)
    consolidator: ExtractionPartyR35 | None = Field(default=None)

    @model_validator(mode="after")
    def valid_parties_r35(self) -> ExtractionPartiesR35:
        if not self.model_dump(exclude_none=True):
            raise ValueError("parties must contain at least one party role")
        return self


class TransportR35(LabelSchemaModel):
    """R35 carrier identity and main-carriage vessel/voyage details."""

    carrierName: ApplicationText | None = Field(
        default=None,
        description=(
            "Verbatim OCR-grounded carrier, ocean liner, or NVOCC legal/brand name from "
            "the letterhead, footer, or carrier signature block ('SIGNED FOR THE CARRIER'). "
            "Omit on true logo-only/unbranded forms without readable carrier text."
        ),
    )
    carrierCode: Annotated[str, StringConstraints(pattern=_SCAC_PATTERN)] | None = Field(
        default=None,
        description=(
            "Explicit 2-4 uppercase letter SCAC carrier code ONLY when literally printed "
            "under a SCAC/Carrier Code heading. Never infer SCAC from carrierName or B/L prefix."
        ),
    )
    vesselName: ApplicationText | None = Field(
        default=None,
        description=(
            "Printed main-carriage vessel name in source OCR casing, excluding vessel "
            "prefixes (M/V, MV), separate voyage numbers, and field captions."
        ),
    )
    voyageNumber: ApplicationText | None = Field(
        default=None,
        description="Printed main-carriage voyage identifier without V./VOY. caption.",
    )
    vesselImoNumber: Annotated[str, StringConstraints(pattern=_IMO_PATTERN)] | None = Field(
        default=None,
        description="Explicit 7-digit IMO vessel number when printed.",
    )

    @model_validator(mode="after")
    def valid_transport_r35(self) -> TransportR35:
        if not self.model_dump(exclude_none=True):
            raise ValueError("transport must contain at least one supported fact")
        return self


class ContainerSealR35(LabelSchemaModel):
    """One container seal number and optional explicit sealing party attribution."""

    sealNumber: ApplicationText = Field(
        description=(
            "Seal identifier belonging to this container, retaining alphanumeric prefixes, "
            "hyphens, and leading zeros. Exclude seal captions and absence declarations."
        ),
    )
    sealingParty: SealingPartyR35 | None = Field(
        default=None,
        description=(
            "Explicit party that affixed this seal when stated in OCR: CARRIER (Carrier/Line "
            "Seal), SHIPPER (Shipper Seal), CUSTOMS (Customs Seal), TERMINAL_OR_AGENT "
            "(Agent/Terminal Seal), or INSPECTION_AGENCY (Veterinary/Inspection Seal). "
            "Omit/null for bare unattributed 'SEAL: ...' lines; never guess CARRIER."
        ),
    )


class ContainerInformationR35(LabelSchemaModel):
    """One printed container and its owned facts in R35 schema."""

    equipmentIdentifier: ContainerIdentifier = Field(
        pattern=r"^[A-Z]{3}[UJZ][0-9]{7}$",
        description=(
            "Printed ISO 6346 container ID (4 uppercase letters + 7 digits), removing "
            "presentation spaces/separators only."
        ),
    )
    sizeCategory: ContainerSizeCategory | None = Field(default=None)
    typeCategory: ContainerTypeCategory | None = Field(default=None)
    typeDescription: ApplicationText | None = Field(
        default=None,
        description=(
            "Printed equipment wording in uppercase when neither sizeCategory nor "
            "typeCategory can be established. Mutually exclusive with categories."
        ),
    )
    seals: tuple[ContainerSealR35, ...] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Distinct seals belonging to this container in source order, pairing each "
            "sealNumber with an optional explicit sealingParty."
        ),
    )
    verifiedGrossMass: MassV7 | None = Field(
        default=None,
        description="Explicit numeric VGM for this container; exclude VGM legal disclaimers.",
    )
    temperatureSetpoint: TemperatureV7 | None = Field(
        default=None,
        description="Explicit carrying temperature setpoint applicable to this container.",
    )

    @model_validator(mode="after")
    def valid_container_r35(self) -> ContainerInformationR35:
        if self.typeDescription is not None and (
            self.sizeCategory is not None or self.typeCategory is not None
        ):
            raise ValueError("typeDescription is mutually exclusive with sizeCategory/typeCategory")
        if self.seals is not None:
            numbers = [seal.sealNumber for seal in self.seals]
            if len(numbers) != len(set(numbers)):
                raise ValueError("container seal numbers must be unique per container")
        return self


class PackagesR35(LabelSchemaModel):
    """R35 3-axis compositional package entry with strict OTHER_PACKAGE_TYPE fallback."""

    packageQuantity: NonNegativeQuantity | None = Field(
        default=None,
        description=(
            "Explicitly printed shipment package count for this package row. Extract "
            "declared counts only; never sum unprinted portions."
        ),
    )
    packageFamily: PackageFamilyR35 | None = Field(
        default=None,
        description=(
            "Closed 44-value semantic maritime package family (mapping COLLI/COLLIES -> "
            "PACKAGE and SPOOL -> REEL). Use OTHER_PACKAGE_TYPE strictly when the printed "
            "package noun is outside the 43 closed families."
        ),
    )
    packageMaterial: PackageMaterialR35 | None = Field(
        default=None,
        description=(
            "Optional package construction material when explicitly printed for the "
            "packaging (exclude ISPM-15 compliance boilerplate and commodity nouns)."
        ),
    )
    packageQualifiers: tuple[PackageQualifierR35, ...] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Optional sorted unique list of explicit package form/head/bulk qualifiers "
            "(omitted when none are printed)."
        ),
    )
    typeOfPackages: PackageTypeText | None = Field(
        default=None,
        description=(
            "Strictly mutually exclusive verbatim uppercase package noun: MUST be populated "
            "when packageFamily == 'OTHER_PACKAGE_TYPE', and MUST be omitted/null whenever "
            "packageFamily is any closed family."
        ),
    )

    @model_validator(mode="after")
    def valid_packages_r35(self) -> PackagesR35:
        if self.packageQuantity is None and self.packageFamily is None:
            raise ValueError("package entry requires packageQuantity and/or packageFamily")
        if self.packageFamily is None:
            if (
                self.packageMaterial is not None
                or self.packageQualifiers is not None
                or self.typeOfPackages is not None
            ):
                raise ValueError(
                    "packageMaterial, packageQualifiers, and typeOfPackages require packageFamily"
                )
        elif self.packageFamily == "OTHER_PACKAGE_TYPE":
            if self.typeOfPackages is None:
                raise ValueError(
                    "typeOfPackages is required when packageFamily == 'OTHER_PACKAGE_TYPE'"
                )
        else:
            if self.typeOfPackages is not None:
                raise ValueError(
                    "typeOfPackages must be omitted whenever packageFamily != 'OTHER_PACKAGE_TYPE'"
                )
        if self.packageQualifiers is not None and self.packageQualifiers != tuple(
            sorted(set(self.packageQualifiers))
        ):
            raise ValueError("packageQualifiers must be unique and sorted")
        return self


class GoodsItemDetailsR35(LabelSchemaModel):
    """R35 goods item with marksAndNumbers, 3-axis packages, and tightened HAN instructions."""

    description: DescriptionText | None = Field(
        default=None,
        description=(
            "Main product-description block in printed order and source OCR casing, joining "
            "physical lines with spaces. Exclude separate Marks/Numbers, references, "
            "standalone totals, equipment/party data, boilerplate, and HS/DG codes."
        ),
    )
    hsCodes: tuple[Annotated[str, StringConstraints(pattern=_HS_PATTERN)], ...] | None = Field(
        default=None,
        min_length=1,
        description="Distinct digits-only 6-18 digit HS/tariff codes in source order.",
    )
    origin: OriginV7 | None = Field(default=None)
    marksAndNumbers: tuple[CargoText, ...] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Verbatim package-level shipping marks in source order (consignee/brand stencils, "
            "order/lot/carton ranges, MADE IN, destination stencils, vehicle VIN/chassis) "
            "and verbatim explicit no-marks ('N/M', 'NO MARKS') when printed under Marks "
            "context. Strictly exclude container numbers, seal numbers, equipment sizes, "
            "FCL/LCL terms, tare weights, party tax/VAT/ACID IDs, and S.T.C. boilerplate. "
            "Omit/null when blank or container/seal-only."
        ),
    )
    numberAndTypeOfPackages: tuple[PackagesR35, ...] | None = Field(default=None, min_length=1)
    grossWeight: CargoMassV7 | None = Field(default=None)
    netWeight: CargoMassV7 | None = Field(default=None)
    volume: VolumeV7 | None = Field(default=None)
    dangerousGoods: tuple[DangerousGoodsV7, ...] | None = Field(default=None, min_length=1)
    handlingInstructions: tuple[CargoText, ...] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Strictly physical UN/EDIFACT SG14 HAN cargo handling instructions in source "
            "OCR casing: (1) physical care, stackability, and storage (HANDLE WITH CARE, "
            "FRAGILE, NON STACKABLE, KEEP DRY, NO HOOKS); (2) vessel stowage, deck/hold "
            "placement, and IMDG segregation/EmS; (3) non-temperature reefer ventilation "
            "and humidity settings (excluding pure carrying-temperature restatements). "
            "Exclude bonded-warehouse/free-zone transit, free-out/cleaning costs, express "
            "release/lien clauses, ETA advisories, VGM disclaimers, and carrier T&Cs."
        ),
    )
    splitGoodsPlacement: tuple[PlacementV7, ...] | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def valid_goods_r35(self) -> GoodsItemDetailsR35:
        if not self.model_dump(exclude_none=True):
            raise ValueError("goods item must contain at least one supported fact")
        for field_name in ("marksAndNumbers", "hsCodes", "handlingInstructions"):
            values = getattr(self, field_name)
            if values is not None and len(values) != len(set(values)):
                raise ValueError(f"{field_name} values must be unique and source ordered")
        return self


R35_ROOT_KEY_ORDER: tuple[str, ...] = (
    "documentType",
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

R35_DEF_KEY_ORDER: Mapping[str, tuple[str, ...]] = {
    "ExtractionPartiesR35": (
        "shipper",
        "consignee",
        "notifyParties",
        "forwardingAgent",
        "deliveryAgent",
        "consolidator",
    ),
    "ExtractionPartyR35": (
        "sameAs",
        "name",
        "addressLine",
        "country",
        "contactDetails",
        "partyIdentifiers",
    ),
    "NotifyPartyR35": (
        "sameAs",
        "name",
        "addressLine",
        "country",
        "contactDetails",
        "partyIdentifiers",
    ),
    "ContactsV7": (
        "contactName",
        "phoneNumbers",
        "emailAddresses",
        "websiteUrls",
    ),
    "PartyIdentifierR35": (
        "identifierType",
        "value",
    ),
    "TransportR35": (
        "carrierName",
        "carrierCode",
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
    "ServiceModeV7": (
        "loadMode",
        "originHandover",
        "destinationHandover",
    ),
    "ContainerInformationR35": (
        "equipmentIdentifier",
        "sizeCategory",
        "typeCategory",
        "typeDescription",
        "seals",
        "verifiedGrossMass",
        "temperatureSetpoint",
    ),
    "ContainerSealR35": (
        "sealNumber",
        "sealingParty",
    ),
    "MassV7": (
        "value",
        "unit",
    ),
    "TemperatureV7": (
        "value",
        "unit",
    ),
    "GoodsItemDetailsR35": (
        "description",
        "hsCodes",
        "origin",
        "marksAndNumbers",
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
    "PackagesR35": (
        "packageQuantity",
        "packageFamily",
        "packageMaterial",
        "packageQualifiers",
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

_R35_CHILD_DEF_BY_PARENT: Mapping[str, Mapping[str, str]] = {
    "__root__": {
        "parties": "ExtractionPartiesR35",
        "transport": "TransportR35",
        "route": "RouteV7",
        "serviceMode": "ServiceModeV7",
        "containerInformation": "ContainerInformationR35",
        "goodsItemDetails": "GoodsItemDetailsR35",
        "freight": "FreightV7",
        "placeOfIssue": "LocationV7",
    },
    "ExtractionPartiesR35": {
        "shipper": "ExtractionPartyR35",
        "consignee": "ExtractionPartyR35",
        "notifyParties": "NotifyPartyR35",
        "forwardingAgent": "ExtractionPartyR35",
        "deliveryAgent": "ExtractionPartyR35",
        "consolidator": "ExtractionPartyR35",
    },
    "ExtractionPartyR35": {
        "contactDetails": "ContactsV7",
        "partyIdentifiers": "PartyIdentifierR35",
    },
    "NotifyPartyR35": {
        "contactDetails": "ContactsV7",
        "partyIdentifiers": "PartyIdentifierR35",
    },
    "RouteV7": {
        "placeOfReceipt": "LocationV7",
        "portOfLoading": "LocationV7",
        "transshipmentPort": "LocationV7",
        "portOfDischarge": "LocationV7",
        "placeOfDelivery": "LocationV7",
        "finalDestination": "LocationV7",
    },
    "ContainerInformationR35": {
        "seals": "ContainerSealR35",
        "verifiedGrossMass": "MassV7",
        "temperatureSetpoint": "TemperatureV7",
    },
    "GoodsItemDetailsR35": {
        "origin": "OriginV7",
        "numberAndTypeOfPackages": "PackagesR35",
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


def _order_r35_object(value: Mapping[str, Any], def_name: str) -> dict[str, Any]:
    order = R35_ROOT_KEY_ORDER if def_name == "__root__" else R35_DEF_KEY_ORDER[def_name]
    ordered = _order_mapping(value, order, context=def_name, require_exact=False)
    child_defs = _R35_CHILD_DEF_BY_PARENT.get(def_name, {})
    result: dict[str, Any] = {}
    for key, child in ordered.items():
        child_def = child_defs.get(key)
        if child_def is None or child is None:
            result[key] = child
        elif isinstance(child, dict):
            result[key] = _order_r35_object(child, child_def)
        elif isinstance(child, list):
            result[key] = [
                _order_r35_object(item, child_def) if isinstance(item, dict) else item
                for item in child
            ]
        else:
            result[key] = child
    return result


def order_r35_target(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of one R35 target ordered in exact document-logical wire order."""

    return _order_r35_object(value, "__root__")


def order_r35_prompt_schema(schema: Mapping[str, Any]) -> dict[str, Any]:
    """Order root and $defs properties in exact R35 wire order for constrained decoding."""

    ordered = _sort_schema_metadata(schema)
    ordered["properties"] = _order_mapping(
        ordered["properties"],
        R35_ROOT_KEY_ORDER,
        context="root.properties",
        require_exact=True,
    )
    definitions = ordered.get("$defs")
    if not isinstance(definitions, dict):
        raise ValueError("R35 prompt schema lacks $defs")
    unknown_defs = sorted(set(definitions) - set(R35_DEF_KEY_ORDER))
    missing_defs = sorted(set(R35_DEF_KEY_ORDER) - set(definitions))
    if unknown_defs or missing_defs:
        raise ValueError(
            f"R35 prompt schema $defs mismatch: unknown={unknown_defs}, missing={missing_defs}"
        )
    ordered_defs: dict[str, Any] = {}
    for def_name in sorted(definitions):
        definition = dict(definitions[def_name])
        definition["properties"] = _order_mapping(
            definition["properties"],
            R35_DEF_KEY_ORDER[def_name],
            context=f"$defs.{def_name}.properties",
            require_exact=True,
        )
        ordered_defs[def_name] = definition
    ordered["$defs"] = ordered_defs
    return ordered


class BillOfLadingR35DirectTarget(LabelSchemaModel):
    """R35 direct decoder target: full Section 17 MPCI/CUSCAR contract."""

    documentType: DocumentTypeR35 | None = Field(
        default=None,
        description=(
            "Document type grounded in Page-0 title banner: BILL_OF_LADING, SEA_WAYBILL, "
            "HOUSE_BILL_OF_LADING, MASTER_BILL_OF_LADING, or MULTIMODAL_TRANSPORT_DOCUMENT."
        ),
    )
    billOfLadingNumber: ApplicationText | None = Field(default=None)
    originalBillOfLadingNumber: ApplicationText | None = Field(default=None)
    masterBillOfLadingNumber: ApplicationText | None = Field(default=None)
    bookingNumber: ApplicationText | None = Field(default=None)
    negotiability: Literal["negotiable", "non_negotiable"] | None = Field(
        description=(
            "Always emit this field: negotiable for TO ORDER consignee wording, "
            "non_negotiable for named straight consignee, or null when unestablished."
        ),
    )
    parties: ExtractionPartiesR35 | None = Field(default=None)
    transport: TransportR35 | None = Field(default=None)
    route: RouteV7 | None = Field(default=None)
    serviceMode: ServiceModeV7 | None = Field(default=None)
    containerInformation: tuple[ContainerInformationR35, ...] | None = Field(
        default=None, min_length=1
    )
    goodsItemDetails: tuple[GoodsItemDetailsR35, ...] | None = Field(default=None, min_length=1)
    freight: FreightV7 | None = Field(default=None)
    numberOfOriginals: OriginalBillCount | None = Field(default=None)
    placeOfIssue: LocationV7 | None = Field(default=None)
    issueDate: date | None = Field(default=None)
    shippedOnBoardDate: date | None = Field(default=None)

    @model_validator(mode="after")
    def valid_r35_target(self) -> BillOfLadingR35DirectTarget:
        if not self.model_dump(exclude_none=True):
            raise ValueError("R35 target requires at least one supported fact")
        identifiers = [row.equipmentIdentifier for row in self.containerInformation or ()]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError("equipment identifiers must be unique")
        for goods in self.goodsItemDetails or ():
            for placement in goods.splitGoodsPlacement or ():
                if placement.equipmentIdentifier not in identifiers:
                    raise ValueError("splitGoodsPlacement references absent containerInformation")
        return self

    def canonical_target(self) -> dict[str, Any]:
        target = self.model_dump(mode="json", exclude_none=True)
        target["negotiability"] = self.negotiability
        for party in target.get("parties", {}).get("notifyParties", []):
            party.setdefault("sameAs", None)
        return order_r35_target(target)


# ---------------------------------------------------------------------------
# Deterministic Downstream UN/ECE Rec. 21 Package Code Resolver (MPCI/CUSCAR)
# ---------------------------------------------------------------------------

_REC21_BY_FAMILY_BASE: Mapping[str, str] = {
    "PACKAGE": "PK",
    "PALLET": "PX",
    "CARTON": "CT",
    "BAG": "BG",
    "DRUM": "DR",
    "PIECE": "PP",
    "BOX": "BX",
    "ROLL": "RO",
    "BUNDLE": "BE",
    "UNIT": "UN",
    "UNPACKAGED": "NE",
    "CASE": "CS",
    "INTERMEDIATE_BULK_CONTAINER": "WA",
    "BALE": "BL",
    "BULK": "VQ",
    "VEHICLE": "VN",
    "REEL": "RL",
    "CRATE": "CR",
    "LOT": "LT",
    "SET": "SX",
    "FLEXITANK": "FX",
    "FLEXIBAG": "FB",
    "COIL": "CL",
    "SKID": "SI",
    "SACK": "SA",
    "SLAB": "SB",
    "BLOCK": "OK",
    "OCTABIN": "OT",
    "BIN": "BI",
    "RACK": "RK",
    "TANK": "TK",
    "BARREL": "BA",
    "BOTTLE": "BO",
    "BUCKET": "BJ",
    "CAN": "CA",
    "CASK": "CK",
    "CYLINDER": "CY",
    "INGOT": "IN",
    "JERRICAN": "JC",
    "PARCEL": "PC",
    "SHEET": "ST",
    "TRAY": "PU",
    "TUBE": "TU",
    "OTHER_PACKAGE_TYPE": "PK",
}

_REC21_SPECIFIC: Mapping[tuple[str, str | None, tuple[str, ...]], str] = {
    ("DRUM", "STEEL", ("CLOSED_HEAD",)): "1A1",
    ("DRUM", "STEEL", ("OPEN_HEAD",)): "1A2",
    ("DRUM", "STEEL", ()): "1A",
    ("DRUM", "ALUMINIUM", ("CLOSED_HEAD",)): "1B1",
    ("DRUM", "ALUMINIUM", ("OPEN_HEAD",)): "1B2",
    ("DRUM", "ALUMINIUM", ()): "1B",
    ("DRUM", "PLASTIC", ("CLOSED_HEAD",)): "1H1",
    ("DRUM", "PLASTIC", ("OPEN_HEAD",)): "1H2",
    ("DRUM", "PLASTIC", ()): "1H",
    ("DRUM", "FIBRE", ()): "1G",
    ("DRUM", "PLYWOOD", ()): "1D",
    ("DRUM", "WOOD", ()): "1W",
    ("BAG", "PAPER", ("MULTI_WALL",)): "5M",
    ("BAG", "PAPER", ()): "5M",
    ("BAG", "PLASTIC", ()): "5H",
    ("BAG", "TEXTILE", ()): "5L",
    ("BAG", None, ("JUMBO",)): "JB",
    ("BAG", None, ("SUPER_BULK",)): "43",
    ("BAG", None, ("FLEXIBLE",)): "FX",
    ("PALLET", "WOOD", ()): "8A",
    ("BOX", "FIBREBOARD", ()): "4G",
    ("BOX", "CARDBOARD", ()): "4G",
    ("BOX", "WOOD", ()): "4C",
    ("BOX", "PLYWOOD", ()): "4D",
    ("BOX", "PLASTIC", ()): "4H",
    ("BOX", "STEEL", ()): "4A",
    ("BOX", "ALUMINIUM", ()): "4B",
    ("CASE", "WOOD", ()): "7B",
    ("CASE", "STEEL", ()): "SS",
    ("CRATE", "WOOD", ()): "8B",
    ("JERRICAN", "STEEL", ("CLOSED_HEAD",)): "3A1",
    ("JERRICAN", "STEEL", ("OPEN_HEAD",)): "3A2",
    ("JERRICAN", "STEEL", ()): "3A",
    ("JERRICAN", "PLASTIC", ("CLOSED_HEAD",)): "3H1",
    ("JERRICAN", "PLASTIC", ("OPEN_HEAD",)): "3H2",
    ("JERRICAN", "PLASTIC", ()): "3H",
    ("INTERMEDIATE_BULK_CONTAINER", "PLASTIC", ("RIGID",)): "AA",
    ("INTERMEDIATE_BULK_CONTAINER", "PLASTIC", ("FLEXIBLE",)): "ZU",
    ("INTERMEDIATE_BULK_CONTAINER", "STEEL", ()): "WC",
    ("INTERMEDIATE_BULK_CONTAINER", "METAL", ()): "WF",
    ("INTERMEDIATE_BULK_CONTAINER", "ALUMINIUM", ()): "WD",
    ("INTERMEDIATE_BULK_CONTAINER", "WOOD", ()): "ZW",
    ("INTERMEDIATE_BULK_CONTAINER", "FIBREBOARD", ()): "ZT",
    ("INTERMEDIATE_BULK_CONTAINER", None, ("FLEXIBLE",)): "ZU",
    ("INTERMEDIATE_BULK_CONTAINER", None, ("RIGID",)): "WA",
    ("BALE", None, ("COMPRESSED",)): "BL",
    ("BALE", None, ("NON_COMPRESSED",)): "BN",
    ("BULK", None, ("LIQUID_BULK",)): "VL",
    ("BULK", None, ("SOLID_BULK",)): "VR",
    ("UNPACKAGED", None, ("SINGLE_UNIT",)): "NF",
    ("SACK", "PAPER", ("MULTI_WALL",)): "MS",
    ("BARREL", "WOOD", ()): "2C",
    ("BOTTLE", "GLASS", ()): "BO",
    ("BOTTLE", "PLASTIC", ()): "BO",
}


def resolve_r35_package_to_rec21(
    package_family: str,
    package_material: str | None = None,
    package_qualifiers: tuple[str, ...] | list[str] | None = None,
    type_of_packages: str | None = None,
) -> tuple[str, str | None]:
    """Deterministically resolve a 3-axis R35 package into `(rec21_code, fallback_text)`."""

    quals = tuple(sorted(set(package_qualifiers or ())))
    for key in (
        (package_family, package_material, quals),
        (package_family, package_material, ()),
        (package_family, None, quals),
    ):
        if key in _REC21_SPECIFIC:
            return _REC21_SPECIFIC[key], type_of_packages
    if package_family not in _REC21_BY_FAMILY_BASE:
        raise ValueError(f"unsupported R35 packageFamily: {package_family!r}")
    fallback = type_of_packages
    if fallback is None and package_material is not None:
        fallback = f"{package_material} {package_family.replace('_', ' ')}"
    return _REC21_BY_FAMILY_BASE[package_family], fallback
