"""Symmetric, schema-safe shared R34/R35 projection for apples-to-apples scoring.

Eliminates two historical evaluation defects:
1. Never calls `canonicalize()` inside a broad `try/except` that falls back to
   returning raw unstripped R35 JSON on minor schema violations (which injected
   every R35-only field as a False Positive against R34-core gold).
2. Applies the exact same field mask to BOTH R34 and R35 dicts (including
   retaining only present `packageQuantity` on `numberAndTypeOfPackages`,
   avoiding R34 `typeCategory` vs R35 REC21 `typeOfPackages` representation drift).
"""

from __future__ import annotations

import copy
import json
from collections.abc import Sequence
from typing import Any

from document_ocr.training.metrics import PredictionAssessment, structured_metrics
from document_ocr.training.tasks import TrainingTask, canonical_json, get_training_task

SHARED_MASK_VERSION = "r34_r35_shared_core_v1"

REQUIRED_METRIC_KEYS: tuple[str, ...] = (
    "json_valid",
    "schema_valid",
    "canonical_exact_match",
    "field_value_precision",
    "field_value_recall",
    "field_value_f1",
    "cargo_relation_precision",
    "cargo_relation_recall",
    "cargo_relation_f1",
    "cargo_relation_support_fraction",
    "category_value_precision",
    "category_value_recall",
    "category_value_f1",
    "category_value_support_fraction",
    "extraction_composite_f1",
    "extraction_supported_composite_f1",
)


def project_dict_to_shared_r34_r35_core(payload: dict[str, Any]) -> dict[str, Any]:
    """Deterministically mask a parsed R34 or R35 target dict to the shared core.

    Retains all fields semantically shared across R34 and R35 (including
    `originalBillOfLadingNumber`, `masterBillOfLadingNumber`, `bookingNumber`,
    `numberOfOriginals`, `serviceMode`, `parties.consolidator`,
    `transport.vesselImoNumber`, and `containerInformation[].verifiedGrossMass`).
    """
    out: dict[str, Any] = copy.deepcopy(payload)
    out.pop("documentType", None)

    transport = out.get("transport")
    if isinstance(transport, dict):
        transport.pop("carrierName", None)
        transport.pop("carrierCode", None)
        if not transport:
            out.pop("transport", None)

    parties = out.get("parties")
    if isinstance(parties, dict):
        for role in ("shipper", "consignee", "forwardingAgent", "deliveryAgent", "consolidator"):
            party = parties.get(role)
            if isinstance(party, dict):
                party.pop("partyIdentifiers", None)
                if not party:
                    parties.pop(role, None)
        notify_parties = parties.get("notifyParties")
        if isinstance(notify_parties, list):
            kept_notifies: list[Any] = []
            for party in notify_parties:
                if isinstance(party, dict):
                    party.pop("partyIdentifiers", None)
                    if party:
                        kept_notifies.append(party)
                else:
                    kept_notifies.append(party)
            if kept_notifies:
                parties["notifyParties"] = kept_notifies
            else:
                parties.pop("notifyParties", None)
        if not parties:
            out.pop("parties", None)

    containers = out.get("containerInformation")
    if isinstance(containers, list):
        for container in containers:
            if not isinstance(container, dict):
                continue
            if "seals" in container:
                raw_seals = container.pop("seals")
                if isinstance(raw_seals, list):
                    seal_numbers = [
                        str(entry["sealNumber"])
                        for entry in raw_seals
                        if isinstance(entry, dict)
                        and isinstance(entry.get("sealNumber"), str)
                        and entry["sealNumber"].strip()
                    ]
                    if seal_numbers:
                        container["sealNumbers"] = seal_numbers
            # Keep R34/R35 INSULATED parity (R35 forbids temperatureSetpoint on INSULATED).
            if container.get("typeCategory") == "INSULATED":
                container.pop("temperatureSetpoint", None)

    goods_items = out.get("goodsItemDetails")
    if isinstance(goods_items, list):
        for goods in goods_items:
            if not isinstance(goods, dict):
                continue
            goods.pop("marksAndNumbers", None)
            goods.pop("handlingInstructions", None)
            packages = goods.get("numberAndTypeOfPackages")
            if isinstance(packages, list):
                projected_packages: list[dict[str, Any]] = []
                for package in packages:
                    if not isinstance(package, dict):
                        continue
                    qty = package.get("packageQuantity")
                    if isinstance(qty, int) and not isinstance(qty, bool):
                        projected_packages.append({"packageQuantity": qty})
                if projected_packages:
                    goods["numberAndTypeOfPackages"] = projected_packages
                else:
                    goods.pop("numberAndTypeOfPackages", None)

    return out


def project_json_text_to_shared_r34_r35_core(raw_text: str) -> str:
    """Mask any parseable JSON object to shared R34/R35 core without silent fallback.

    Unparseable JSON strings (or non-object JSON roots) are returned unchanged so
    downstream JSON-validity accounting remains exact.
    """
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError:
        return raw_text
    if not isinstance(parsed, dict):
        return raw_text
    return canonical_json(project_dict_to_shared_r34_r35_core(parsed))


def assert_required_metrics_present(metrics: dict[str, float]) -> None:
    """Fail loudly if any required evaluation metric key is missing."""
    missing = [key for key in REQUIRED_METRIC_KEYS if key not in metrics]
    if missing:
        raise KeyError(f"Missing required evaluation metric keys: {missing}")


def score_shared_r34_r35_core(
    generated_texts: Sequence[str],
    reference_texts: Sequence[str],
    *,
    r34_task: TrainingTask | None = None,
    case_sensitive: bool = False,
) -> tuple[dict[str, float], list[PredictionAssessment]]:
    """Apply the identical symmetric R34/R35 mask to both predictions and references and score."""
    task = r34_task or get_training_task("bill_of_lading_extraction_r34_reduced_direct")
    masked_preds = [project_json_text_to_shared_r34_r35_core(text) for text in generated_texts]
    masked_refs = [project_json_text_to_shared_r34_r35_core(text) for text in reference_texts]
    metrics, assessments = structured_metrics(
        masked_preds,
        masked_refs,
        task,
        case_sensitive=case_sensitive,
    )
    assert_required_metrics_present(metrics)
    return metrics, assessments
