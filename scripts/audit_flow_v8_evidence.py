"""Replay a Stage 3 build before testing plausible, schema-valid corruptions.

The observational test sees only the proposed answer and native OCR. The integrity
test also has the immutable print manifest. Never add their success counts.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from document_ocr.spatial_inputs.paddle import pages_from_record
from document_ocr.synthesis.direct_layout.post_ocr_align import (
    align_r35_target_to_ocr,
    audit_r35_verbatim_and_contradictions,
)
from document_ocr.synthesis.flow_v8.evidence_gate import audit_r35_post_ocr_evidence
from document_ocr.synthesis.flow_v8.print_receipt import changed_answers, intent_digest
from document_ocr.training.tasks import get_training_task
from scripts.run_pillar1_validation_batch import _audit_r35_leaf_matches

Record = dict[str, Any]
# Only relevant reasons count as evidence for a successful detection.
_REASONS = {
    "seal": ("omitted_seal_",),
    "party_id": ("omitted_party_id_",),
    "vessel": ("vessel_omitted",),
    "country": ("party_country_",),
    "names": ("party_role_swap", "consignee_missing", "notify_missing"),
    "originals_flip": ("numberOfOriginals_contradiction", "numberOfOriginals_unwitnessed"),
    "originals_drop": ("numberOfOriginals_omitted",),
    "cask": ("package_family_unwitnessed",),
    "booking": ("booking_", "bl_booking_", "nested_booking_"),
    "nested": ("booking_", "bl_booking_", "nested_booking_", "bl_number_"),
    "dates": ("issueDate_", "shippedOnBoardDate_"),
    "scac": ("carrier_scac_",),
    "material": ("omitted_package_material_",),
    "flash_point": ("omitted_flash", "flash_point", "flashPoint"),
}


def mutations(target: Record, observed_upper: str) -> Iterator[tuple[str, Record]]:
    containers = target.get("containerInformation")
    if containers and containers[0].get("seals"):
        new = deepcopy(target)
        del new["containerInformation"][0]["seals"]
        yield "seal", new
    parties = target["parties"]
    for role in ("shipper", "consignee"):
        if (parties.get(role) or {}).get("partyIdentifiers"):
            new = deepcopy(target)
            del new["parties"][role]["partyIdentifiers"]
            yield "party_id", new
            break
    consignee = parties.get("consignee") or {}
    notify = parties.get("notifyParties") or []
    if (
        consignee.get("name")
        and notify
        and notify[0].get("name")
        and not notify[0].get("sameAs")
        and consignee["name"].upper() != notify[0]["name"].upper()
    ):
        new = deepcopy(target)
        new["parties"]["consignee"]["name"] = notify[0]["name"]
        new["parties"]["notifyParties"][0]["name"] = consignee["name"]
        yield "names", new
    shipper = parties.get("shipper") or {}
    if (
        shipper.get("country")
        and consignee.get("country")
        and shipper["country"].upper() != consignee["country"].upper()
    ):
        new = deepcopy(target)
        new["parties"]["shipper"]["country"] = consignee["country"]
        yield "country", new
    transport = target["transport"]
    if transport.get("vesselName"):
        new = deepcopy(target)
        del new["transport"]["vesselName"]
        yield "vessel", new
    if (
        not transport.get("carrierCode")
        and "SCAC" not in observed_upper
        and "ZXYQ" not in observed_upper
    ):
        new = deepcopy(target)
        new["transport"]["carrierCode"] = "ZXYQ"
        yield "scac", new
    if target.get("numberOfOriginals") is not None:
        new = deepcopy(target)
        new["numberOfOriginals"] = 1 if target["numberOfOriginals"] != 1 else 3
        yield "originals_flip", new
        new = deepcopy(target)
        del new["numberOfOriginals"]
        yield "originals_drop", new
    issued, shipped = target.get("issueDate"), target.get("shippedOnBoardDate")
    if issued and shipped and issued != shipped:
        yield "dates", dict(target, issueDate=shipped, shippedOnBoardDate=issued)
    bl, booking = target.get("billOfLadingNumber"), target.get("bookingNumber")
    if bl and not booking:
        yield "booking", dict(target, bookingNumber=bl)
    elif bl and booking and booking != bl and (booking in bl or bl in booking):
        yield "nested", dict(target, bookingNumber=bl, billOfLadingNumber=booking)
    goods = target["goodsItemDetails"][0]
    packages = goods.get("numberAndTypeOfPackages")
    if packages:
        if packages[0].get("packageFamily") != "CASK" and "CASK" not in observed_upper:
            new = deepcopy(target)
            new["goodsItemDetails"][0]["numberAndTypeOfPackages"][0]["packageFamily"] = "CASK"
            yield "cask", new
        for i, pkg in enumerate(packages):
            if pkg.get("packageMaterial"):
                new = deepcopy(target)
                del new["goodsItemDetails"][0]["numberAndTypeOfPackages"][i]["packageMaterial"]
                yield "material", new
                break
    for i, dg in enumerate(goods.get("dangerousGoods") or []):
        if dg.get("flashPoint"):
            new = deepcopy(target)
            del new["goodsItemDetails"][0]["dangerousGoods"][i]["flashPoint"]
            yield "flash_point", new
            break


def _evidence(target: Record, pages: Any) -> list[str]:
    reasons = audit_r35_post_ocr_evidence(target=target, pages_obj=pages)
    if "empty_pages" in reasons:
        raise ValueError("Invalid OCR or evidence call. Refusing to score an empty control.")
    return reasons


def _rows(path: Path) -> Iterator[Record]:
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            yield json.loads(line)


def audit(build: Path) -> Record:
    task = get_training_task("bill_of_lading_extraction_r35_reduced_direct")
    manifest = {}
    for rec in _rows(build / "generated_manifest.jsonl"):
        did = rec["documentId"]
        if (
            did in manifest
            or intent_digest(did, rec["target"]) != rec["print_receipt"]["intent_sha256"]
        ):
            raise ValueError(f"{did} duplicate manifest or changed answers")
        manifest[did] = rec
    stats: dict[str, Counter[str]] = defaultdict(Counter)
    n = 0
    for row in _rows(build / "flow_v8_r35_train.jsonl"):
        did = row["documentId"]
        rec = manifest.pop(did)
        pages = pages_from_record(row)
        disjoint = rec.get("disjoint_verbatim_segments") or None
        original = rec["target"]
        clean, report = align_r35_target_to_ocr(original, pages, disjoint_segments=disjoint)
        if (
            clean != row["target"]
            or task.canonicalize(clean) != clean
            or changed_answers(original, clean, report.events)
            or any(
                e.status == "unaligned"
                and ".marksAndNumbers[" in e.path
                and e.before.strip().upper() == "N/M"
                for e in report.events
            )
            or _evidence(clean, pages)
            or audit_r35_verbatim_and_contradictions(clean, pages)
            or _audit_r35_leaf_matches(row)["missed"]
        ):
            raise ValueError(f"{did} failed unchanged control")
        n += 1
        text = " ".join(x["text"] for pg in row["pages"] for x in pg["regions"]).upper()
        before = dict(mutations(original, text))
        for key, new in mutations(clean, text):
            c = stats[key]
            c["proposed"] += 1
            if new == clean:
                raise ValueError(f"{did} no-op mutation {key}")
            try:
                canonical = task.canonicalize(new)
            except ValidationError:
                c["invalid_schema"] += 1
                continue
            if canonical != new:
                c["noncanonical"] += 1
                continue
            c["valid"] += 1
            if key not in before:
                c["only_after_alignment"] += 1
                continue
            realigned, _ = align_r35_target_to_ocr(before[key], pages, disjoint_segments=disjoint)
            if realigned != new:
                c["repaired" if realigned == clean else "different_after_alignment"] += 1
                continue
            c["tested"] += 1
            reasons = _evidence(new, pages)
            if any(reason.startswith(_REASONS[key]) for reason in reasons):
                c["detected"] += 1
            elif reasons:
                c["other_reason"] += 1
            elif audit_r35_verbatim_and_contradictions(new, pages):
                c["verbatim"] += 1
            elif _audit_r35_leaf_matches(dict(row, target=new))["missed"]:
                c["leaf"] += 1
            else:
                c["observation_escape"] += 1
            if not changed_answers(original, new, report.events):
                raise ValueError(f"{did} mutation escaped print integrity check {key}")
            c["intent_detected"] += 1
    total = sum(stats.values(), Counter())
    if not n or not total["tested"]:
        raise ValueError("No controls or testable changes")
    return {"unchanged": n, "total": total, "families": stats}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    print(json.dumps(audit(parser.parse_args().build), indent=2, sort_keys=True))
