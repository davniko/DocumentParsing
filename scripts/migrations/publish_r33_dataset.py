"""Audit fresh R33 zero-container synthetic renders and publish immutable R33 dataset.

Runs fail-closed quality, schema, grounding, casing, geometry, PageBudget, uniqueness,
and zero-leakage audits on every newly rendered zero-container document, projects them
through R33 rules (Pass A1 declared totals, Pass A2 12-field exact source casing,
Pass A3 literal ports, Pass A4 R33 document-logical key ordering), and publishes the
complete immutable `data/curated/mpci-bl-r33-paddle-centroids-v1/` release under the
pinned WSL Pydantic 2.13.4 contract.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import time
from collections import Counter
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pydantic
from jsonschema import Draft202012Validator
from migrate_r33_pass_a1_totals import (
    _extract_ocr_floats,
    _extract_word_integers,
    _is_printed_in_ocr,
    _num_exact_in_ocr,
)
from migrate_r33_pass_a2_casing_and_order import (
    _assign_ptr,
    _iter_12_literal_fields,
    _resolve_field_case,
)
from tokenizers import Tokenizer

from document_ocr.hashing import canonical_json_bytes, sha256_bytes
from document_ocr.label_schemas.bill_of_lading_r33 import (
    BillOfLadingR33DirectTarget,
    order_r33_target,
)
from document_ocr.labeling_agents.source_casing import PrintedCaseIndex, case_key
from document_ocr.spatial_inputs.paddle import (
    pages_from_record,
    serialize,
    serialize_pages,
)
from document_ocr.spatial_inputs.paddle import (
    validate as validate_paddle_pages,
)
from document_ocr.spatial_inputs.paddle_layout_jitter import PaddleLayoutJitterPolicy
from document_ocr.spatial_inputs.page_budget import PageBudget
from document_ocr.training.samplers import extract_ipf_features
from document_ocr.training.tasks import (
    RelationExplicitTaskConstraints,
    get_training_task,
)

ROOT = Path(__file__).resolve().parents[2]
PASS_B2_DIR = ROOT / "data/curated/staging/mpci-bl-r33-paddle-centroids-v1/pass-b2-offline-jitter"
R32_DIR = ROOT / "data/curated/mpci-bl-r32-paddle-centroids-v1"
RELEASE_DIR = ROOT / "data/curated/mpci-bl-r33-paddle-centroids-v1"
ZERO_CTR_CAMPAIGNS: tuple[Path, ...] = (
    ROOT / "artifacts/synthesis-campaigns/r33-zero-ctr-20261129",
    ROOT / "artifacts/synthesis-campaigns/r33-zero-ctr-supp-20261129",
)
AUDIT_REPORT_PATH = (
    ROOT / "artifacts/synthesis-campaigns/r33-zero-ctr-20261129/r33-zero-ctr-audit.json"
)
TOKENIZER_PATH = (
    ROOT
    / "artifacts/kie-training/r32-r64-local-e10-mar1-smooth001-v1"
    / "checkpoints/checkpoint-600/tokenizer.json"
)
R33_TASK_NAME = "bill_of_lading_extraction_r33_reduced_direct"
EXPECTED_PYDANTIC_VERSION = "2.13.4"
EXPECTED_TOKENIZER_NAME = "google/t5gemma-2-270m-270m"
EXPECTED_TOKENIZER_REV = "7c38f16641f455ef0685b18431faf1b17722d5a1"
DOCUMENT_TOKEN_LIMIT = 19200
PAGE_TOKEN_LIMIT = 6144
TARGET_TOKEN_LIMIT = 5500

_ROUTE_LOCATION_ROLES = (
    "placeOfReceipt",
    "portOfLoading",
    "transshipmentPort",
    "portOfDischarge",
    "placeOfDelivery",
    "finalDestination",
)
_PORT_SUFFIX_RE = re.compile(r"\bPORT\b", re.I)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_str(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _pin(path: Path) -> dict[str, str]:
    return {
        "path": path.resolve().relative_to(ROOT.resolve()).as_posix(),
        "sha256": _sha256_file(path),
    }


def _load_pinned_tokenizer() -> tuple[Tokenizer, PageBudget, str]:
    expected_sha = json.loads((R32_DIR / "review-plan.json").read_text(encoding="utf-8"))[
        "tokenizer_backend_sha256"
    ]
    tok = Tokenizer.from_file(str(TOKENIZER_PATH))
    actual_sha = hashlib.sha256(tok.to_str().encode("utf-8")).hexdigest()
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"Tokenizer SHA mismatch: expected {expected_sha}, found {actual_sha}"
        )
    return tok, PageBudget(tok, PAGE_TOKEN_LIMIT), actual_sha


def _check_no_empty_or_nan(obj: Any, path: str = "") -> list[str]:
    issues: list[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            issues.extend(_check_no_empty_or_nan(value, f"{path}/{key}"))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            issues.extend(_check_no_empty_or_nan(item, f"{path}/{idx}"))
    elif isinstance(obj, str):
        if not obj.strip():
            issues.append(f"empty_string:{path}")
    elif isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        issues.append(f"non_finite_float:{path}")
    return issues


def _apply_pass_a1_totals(
    *,
    target: dict[str, Any],
    raw_text: str,
    doc_id: str,
    source_id: str,
) -> list[dict[str, Any]]:
    """Apply R33 Pass A1 (declared totals only — omit any unprinted sum)."""

    edits: list[dict[str, Any]] = []
    word_ints: set[int] | None = None
    ocr_floats: list[float] | None = None

    def ensure_aux() -> tuple[set[int], list[float]]:
        nonlocal word_ints, ocr_floats
        if word_ints is None:
            word_ints = _extract_word_integers(raw_text)
        if ocr_floats is None:
            ocr_floats = _extract_ocr_floats(raw_text)
        return word_ints, ocr_floats

    for gi, goods in enumerate(target.get("goodsItemDetails") or []):
        pkgs = goods.get("numberAndTypeOfPackages")
        if isinstance(pkgs, list):
            new_pkgs: list[dict[str, Any]] = []
            changed_pkgs = False
            for pi, pkg in enumerate(pkgs):
                qty = pkg.get("packageQuantity")
                if qty is not None and not _num_exact_in_ocr(qty, raw_text):
                    wi, of = ensure_aux()
                    ok, _ = _is_printed_in_ocr(
                        qty,
                        raw_text=raw_text,
                        word_ints=wi,
                        ocr_floats=of,
                        doc_id=doc_id,
                        source_id=source_id,
                    )
                    if not ok:
                        pkg = {k: v for k, v in pkg.items() if k != "packageQuantity"}
                        changed_pkgs = True
                        edits.append(
                            {
                                "path": (
                                    f"/goodsItemDetails/{gi}"
                                    f"/numberAndTypeOfPackages/{pi}/packageQuantity"
                                ),
                                "action": "omit_unprinted_sum",
                                "before": qty,
                            }
                        )
                new_pkgs.append(pkg)
            if changed_pkgs:
                deduped: list[dict[str, Any]] = []
                seen_type_only: set[tuple[tuple[str, Any], ...]] = set()
                for item in new_pkgs:
                    if "packageQuantity" not in item:
                        sig = tuple(sorted(item.items()))
                        if sig in seen_type_only:
                            continue
                        seen_type_only.add(sig)
                    deduped.append(item)
                goods["numberAndTypeOfPackages"] = deduped

        for fld in ("grossWeight", "netWeight", "volume"):
            obj = goods.get(fld)
            if isinstance(obj, dict) and obj.get("value") is not None:
                val = obj["value"]
                if not _num_exact_in_ocr(val, raw_text):
                    wi, of = ensure_aux()
                    ok, _ = _is_printed_in_ocr(
                        val,
                        raw_text=raw_text,
                        word_ints=wi,
                        ocr_floats=of,
                        doc_id=doc_id,
                        source_id=source_id,
                    )
                    if not ok:
                        del goods[fld]
                        edits.append(
                            {
                                "path": f"/goodsItemDetails/{gi}/{fld}",
                                "action": "omit_unprinted_sum",
                                "before": obj,
                            }
                        )
    return edits


def _check_literal_ports_and_places(target: dict[str, Any], raw_text: str) -> list[str]:
    """Verify route/place names match OCR literally and did not strip a printed PORT suffix."""

    issues: list[str] = []
    raw_upper = raw_text.upper()
    norm_upper = re.sub(r"\s+", " ", raw_upper)
    locations: list[tuple[str, str]] = []
    route = target.get("route") or {}
    for role in _ROUTE_LOCATION_ROLES:
        loc = route.get(role)
        if isinstance(loc, dict) and loc.get("name"):
            locations.append((f"/route/{role}/name", str(loc["name"])))
    poi = target.get("placeOfIssue")
    if isinstance(poi, dict) and poi.get("name"):
        locations.append(("/placeOfIssue/name", str(poi["name"])))
    pay = (target.get("freight") or {}).get("paymentPlace")
    if isinstance(pay, dict) and pay.get("name"):
        locations.append(("/freight/paymentPlace/name", str(pay["name"])))

    for ptr, name in locations:
        name_norm = re.sub(r"\s+", " ", name.strip().upper())
        if name_norm not in norm_upper:
            issues.append(f"place_not_in_ocr:{ptr}={name!r}")
            continue
        # Detect accidental PORT suffix stripping: if EVERY occurrence in OCR is `<name> PORT`
        # and the target dropped `PORT`, flag it.
        if not _PORT_SUFFIX_RE.search(name_norm) and ptr.startswith("/route/"):
            bare_pat = re.compile(
                rf"(?<![A-Z0-9]){re.escape(name_norm)}(?!\s+PORT\b)(?![A-Z0-9])"
            )
            port_pat = re.compile(rf"(?<![A-Z0-9]){re.escape(name_norm)}\s+PORT\b")
            if port_pat.search(norm_upper) and not bare_pat.search(norm_upper):
                issues.append(f"stripped_port_suffix:{ptr}={name!r}")
    return issues


def _build_contract_artifacts() -> tuple[bytes, bytes, dict[str, Any]]:
    """Build pinned R33 task-constraints.json and schema.json bytes under Pydantic 2.13.4."""

    if pydantic.__version__ != EXPECTED_PYDANTIC_VERSION:
        raise RuntimeError(
            f"Refusing to build R33 contract under pydantic {pydantic.__version__}; "
            f"pinned WSL .venv pydantic {EXPECTED_PYDANTIC_VERSION} is required."
        )
    r33_task = get_training_task(R33_TASK_NAME)
    old_constraints = json.loads((R32_DIR / "task-constraints.json").read_text(encoding="utf-8"))
    new_constraints = {
        "schemaVersion": 1,
        "task": R33_TASK_NAME,
        "basePromptSchemaSha256": r33_task.base_prompt_schema_sha256(),
        "targetSchemaSha256": sha256_bytes(canonical_json_bytes(r33_task.target_schema())),
        "packageRegistrySha256": old_constraints["packageRegistrySha256"],
        "containerRegistrySha256": old_constraints["containerRegistrySha256"],
        "packageCategoryTokens": old_constraints["packageCategoryTokens"],
        "containerCategoryTokens": old_constraints["containerCategoryTokens"],
    }
    constraints_bytes = canonical_json_bytes(new_constraints) + b"\n"
    bound_task = r33_task.bind_constraints(
        RelationExplicitTaskConstraints.model_validate_json(constraints_bytes, strict=True)
    )
    schema_bytes = bound_task.prompt_schema_json().encode("utf-8") + b"\n"
    return constraints_bytes, schema_bytes, json.loads(schema_bytes.decode("utf-8"))


def _load_existing_ids() -> tuple[set[str], set[str], set[str]]:
    """Collect existing documentIds, B/L numbers, and validation sourceDocumentIds."""

    doc_ids: set[str] = set()
    bl_numbers: set[str] = set()
    val_parents: set[str] = set()
    for split in ("validation", "real-train", "synthetic-train"):
        path = PASS_B2_DIR / f"{split}.jsonl"
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                doc_ids.add(row["documentId"])
                if split == "validation":
                    val_parents.add(row["documentId"])
                    if row.get("sourceDocumentId"):
                        val_parents.add(row["sourceDocumentId"])
                bl_num = row["target"].get("billOfLadingNumber")
                if isinstance(bl_num, str) and bl_num.strip():
                    bl_numbers.add(bl_num.strip().upper())
    return doc_ids, bl_numbers, val_parents


def audit_and_project_zero_ctr(
    *,
    tok: Tokenizer,
    budget: PageBudget,
    r33_schema: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Audit and R33-project every freshly rendered zero-container candidate."""

    t0 = time.perf_counter()
    r33_task = get_training_task(R33_TASK_NAME)
    schema_validator = Draft202012Validator(r33_schema)
    default_catalog_path = json.loads((R32_DIR / "manifest.json").read_text(encoding="utf-8"))[
        "templateCatalog"
    ]["path"]
    existing_doc_ids, existing_bl_numbers, val_parents = _load_existing_ids()

    seen_new_ids: set[str] = set()
    seen_new_bls: set[str] = set()
    accepted_rows: list[dict[str, Any]] = []
    held_records: list[dict[str, Any]] = []
    audit_counts: Counter[str] = Counter()
    parent_counts: Counter[str] = Counter()
    campaign_counts: Counter[str] = Counter()
    feature_counts: Counter[str] = Counter()
    casing_methods: Counter[str] = Counter()
    spot_checks: list[dict[str, Any]] = []
    max_input_tokens = 0
    max_target_tokens = 0

    for campaign_dir in ZERO_CTR_CAMPAIGNS:
        native_dir = campaign_dir / "native"
        campaign = json.loads((native_dir / "campaign.json").read_text(encoding="utf-8"))
        catalog_pin = campaign["catalog"]
        decision_path = campaign_dir / "native-review-decision.json"
        review_pin = _pin(decision_path) if decision_path.is_file() else None

        for entry in campaign["results"]:
            audit_counts["candidates_examined"] += 1
            did = entry["documentId"]
            rendered_path = ROOT / entry["path"]
            rendered = json.loads(rendered_path.read_text(encoding="utf-8"))
            sid = rendered["sourceDocumentId"]
            candidate_path = campaign_dir / "sampling/candidates" / f"{did}.json"
            wording_path = campaign_dir / "reviewed-wording" / f"{did}.json"

            issues: list[str] = []

            # 1. Status, uniqueness, and zero-leakage checks
            if rendered.get("status") != "FULL_RENDER_CANDIDATE_REQUIRES_AUDIT":
                issues.append(f"unexpected_status:{rendered.get('status')}")
            if did in existing_doc_ids or did in seen_new_ids:
                issues.append("duplicate_document_id")
            if sid in val_parents:
                issues.append(f"validation_parent_leakage:{sid}")

            # 2. Geometry & serialization exactness + layoutJitter integrity
            pages_raw = rendered["pages"]
            pages_obj = pages_from_record(rendered)
            validate_paddle_pages(pages_obj)
            if serialize(pages_obj, geometry="none") != rendered["joinedRawText"]:
                issues.append("joinedRawText_mismatch")
            if serialize(pages_obj, geometry="bbox") != rendered["bboxText"]:
                issues.append("bboxText_mismatch")
            if serialize(pages_obj, geometry="centroid") != rendered["positionedText"]:
                issues.append("positionedText_mismatch")

            jitter_meta = rendered.get("layoutJitter")
            if not isinstance(jitter_meta, dict) or not isinstance(jitter_meta.get("pages"), list):
                issues.append("missing_layout_jitter")
            elif len(jitter_meta["pages"]) != len(pages_obj):
                issues.append("layout_jitter_page_count_mismatch")
            else:
                try:
                    jitter_policy = PaddleLayoutJitterPolicy(**jitter_meta["policy"])
                except Exception as exc:
                    issues.append(f"invalid_layout_jitter_policy:{exc}")
                    jitter_policy = None
                if jitter_policy is not None:
                    for pg, pm in zip(pages_obj, jitter_meta["pages"], strict=True):
                        if pm.get("totalRegions") != len(pg.regions):
                            issues.append(f"jitter_region_count_mismatch:p{pg.index}")
                        if len(pg.regions) > 0:
                            if pm.get("mode") != "affine_and_micro_jitter":
                                issues.append(f"jitter_unexpected_mode:p{pg.index}:{pm.get('mode')}")
                            if pm.get("changedCentroids", 0) <= 0:
                                issues.append(f"jitter_zero_changed_centroids:p{pg.index}")
                            sx = float(pm.get("scaleX", 0.0))
                            sy = float(pm.get("scaleY", 0.0))
                            ang = abs(float(pm.get("angleDeg", 999.0)))
                            sx_lo = jitter_policy.scale_x_min - 1e-3
                            sx_hi = jitter_policy.scale_x_max + 1e-3
                            sy_lo = jitter_policy.scale_y_min - 1e-3
                            sy_hi = jitter_policy.scale_y_max + 1e-3
                            if not (sx_lo <= sx <= sx_hi):
                                issues.append(f"jitter_scaleX_oob:p{pg.index}:{sx}")
                            if not (sy_lo <= sy <= sy_hi):
                                issues.append(f"jitter_scaleY_oob:p{pg.index}:{sy}")
                            if ang > jitter_policy.max_angle_deg + 1e-3:
                                issues.append(f"jitter_angle_oob:p{pg.index}:{ang}")

            # 3. Zero-container & zero-splitGoodsPlacement invariant
            target = copy.deepcopy(rendered["target"])
            if target.get("containerInformation"):
                issues.append(f"non_zero_containers:{len(target['containerInformation'])}")
            for gi, goods in enumerate(target.get("goodsItemDetails") or []):
                if goods.get("splitGoodsPlacement"):
                    issues.append(f"splitGoodsPlacement_present:goods[{gi}]")

            # 4. B/L uniqueness check
            bl_num = target.get("billOfLadingNumber")
            bl_key = bl_num.strip().upper() if isinstance(bl_num, str) else ""
            if not bl_key:
                issues.append("missing_bl_number")
            elif bl_key in existing_bl_numbers or bl_key in seen_new_bls:
                issues.append(f"duplicate_bl_number:{bl_key}")

            # 5. Build full provenance evidence (needed for exact Pass A2 owned-region casing)
            evidence: dict[str, Any] = {
                "catalog": catalog_pin,
                "candidate": _pin(candidate_path),
                "rendered": _pin(rendered_path),
                "wording": _pin(wording_path) if wording_path.is_file() else None,
                "review": review_pin,
                "campaign": campaign_dir.name,
            }

            raw_text = rendered["joinedRawText"]

            # 6. Pass A1: declared totals only
            a1_edits = _apply_pass_a1_totals(
                target=target,
                raw_text=raw_text,
                doc_id=did,
                source_id=sid,
            )
            if a1_edits:
                audit_counts["a1_totals_edited_docs"] += 1
                audit_counts["a1_totals_omitted_fields"] += len(a1_edits)

            # 7. Pass A3: verify literal printed ports & places
            port_issues = _check_literal_ports_and_places(target, raw_text)
            issues.extend(port_issues)

            # 8. Pass A2: 12-field exact source casing
            working_row = {
                "documentId": did,
                "sourceDocumentId": sid,
                "pages": pages_raw,
                "joinedRawText": raw_text,
                "target": target,
                "evidence": evidence,
            }
            full_text = "\n".join(reg["text"] for pg in pages_raw for reg in pg["regions"])
            full_idx = PrintedCaseIndex(full_text)
            owned_holder: list[dict[str, list[tuple[int, int, str]]] | None] = [None]
            col_holder: list[PrintedCaseIndex | None] = [None]
            a2_edits: list[dict[str, Any]] = []
            for ptr, before in _iter_12_literal_fields(target):
                audit_counts["a2_fields_checked"] += 1
                after, method = _resolve_field_case(
                    working_row,
                    "synthetic-train",
                    ptr,
                    before,
                    full_idx,
                    owned_holder,
                    col_holder,
                    default_catalog_path,
                )
                if after is None:
                    issues.append(f"unresolved_casing:{ptr}={before!r}")
                    continue
                if case_key(after) != case_key(before):
                    issues.append(f"casing_content_drift:{ptr}:{before!r}->{after!r}")
                    continue
                casing_methods[method] += 1
                if after != before:
                    _assign_ptr(target, ptr, after)
                    a2_edits.append(
                        {"path": ptr, "before": before, "after": after, "method": method}
                    )
            if a2_edits:
                audit_counts["a2_case_edited_docs"] += 1
                audit_counts["a2_case_edited_fields"] += len(a2_edits)

            # 9. Empty string / NaN check
            issues.extend(_check_no_empty_or_nan(target))

            # 10. Pass A4: R33 canonicalize, document-logical order, strict Pydantic + JSONSchema
            ordered_target: dict[str, Any] | None = None
            wire = ""
            if not issues:
                try:
                    canonical_r33 = r33_task.canonicalize(target)
                    ordered_target = order_r33_target(canonical_r33)
                    wire = r33_task.serialize_target(ordered_target)
                    BillOfLadingR33DirectTarget.model_validate_json(wire, strict=True)
                    schema_validator.validate(ordered_target)
                    if json.loads(wire) != ordered_target:
                        issues.append("r33_roundtrip_mismatch")
                except Exception as exc:
                    issues.append(f"r33_schema_error:{exc}")

            # 11. Pinned Gemma PageBudget <= 6144 & document/target token bounds
            bounded = budget.apply([serialize_pages(pages_obj, geometry="centroid")])[0]
            if bounded.tokens > DOCUMENT_TOKEN_LIMIT:
                issues.append(f"doc_tokens_exceeded:{bounded.tokens}>{DOCUMENT_TOKEN_LIMIT}")
            target_tokens = len(tok.encode(wire, add_special_tokens=True)) + 1 if wire else 0
            if target_tokens > TARGET_TOKEN_LIMIT:
                issues.append(f"target_tokens_exceeded:{target_tokens}>{TARGET_TOKEN_LIMIT}")

            if issues:
                audit_counts["held_records"] += 1
                held_records.append(
                    {
                        "campaign": campaign_dir.name,
                        "documentId": did,
                        "sourceDocumentId": sid,
                        "issues": issues,
                    }
                )
                continue

            assert ordered_target is not None
            seen_new_ids.add(did)
            seen_new_bls.add(bl_key)
            max_input_tokens = max(max_input_tokens, bounded.tokens)
            max_target_tokens = max(max_target_tokens, target_tokens)

            curated_row: dict[str, Any] = {
                "documentId": did,
                "sourceDocumentId": sid,
                "pages": pages_raw,
                "joinedRawText": raw_text,
                "joinedRawTextSha256": _sha256_str(raw_text),
                "bboxText": rendered["bboxText"],
                "positionedText": rendered["positionedText"],
                "positionedTextSha256": _sha256_str(rendered["positionedText"]),
                "positionedText6144": bounded.text,
                "positionedText6144Sha256": _sha256_str(bounded.text),
                "layoutJitter": jitter_meta,
                "evidence": evidence,
                "r33AdditionAudit": {
                    "campaign": campaign_dir.name,
                    "a1TotalsEdits": a1_edits,
                    "a2CasingEdits": a2_edits,
                    "boundedInputTokens": bounded.tokens,
                    "originalInputTokens": bounded.original_tokens,
                    "pageCuts": len(bounded.cuts),
                    "targetTokensWithEos": target_tokens,
                },
                "target": ordered_target,
            }
            accepted_rows.append(curated_row)
            audit_counts["accepted_records"] += 1
            if bounded.cuts:
                audit_counts["page_clipped_records"] += 1
            parent_counts[sid] += 1
            campaign_counts[campaign_dir.name] += 1
            for feat in extract_ipf_features(ordered_target):
                feature_counts[feat] += 1

            # Collect diverse spot-checks across different parents
            if len(spot_checks) < 8 and all(sc["sourceDocumentId"] != sid for sc in spot_checks):
                spot_checks.append(
                    {
                        "documentId": did,
                        "sourceDocumentId": sid,
                        "campaign": campaign_dir.name,
                        "blNumber": ordered_target.get("billOfLadingNumber"),
                        "shipper": (ordered_target.get("parties") or {}).get("shipper", {}).get(
                            "name"
                        ),
                        "portOfLoading": (
                            (ordered_target.get("route") or {}).get("portOfLoading") or {}
                        ).get("name"),
                        "portOfDischarge": (
                            (ordered_target.get("route") or {}).get("portOfDischarge") or {}
                        ).get("name"),
                        "goodsCount": len(ordered_target.get("goodsItemDetails") or []),
                        "firstDescription": (ordered_target.get("goodsItemDetails") or [{}])[0].get(
                            "description", ""
                        )[:140],
                        "a1Edits": len(a1_edits),
                        "a2Edits": len(a2_edits),
                        "inputTokens": bounded.tokens,
                        "targetTokens": target_tokens,
                    }
                )

    elapsed = time.perf_counter() - t0
    report = {
        "createdAt": datetime.now(UTC).isoformat(),
        "elapsedSeconds": round(elapsed, 2),
        "campaigns": [c.name for c in ZERO_CTR_CAMPAIGNS],
        "counts": dict(sorted(audit_counts.items())),
        "acceptedByCampaign": dict(sorted(campaign_counts.items())),
        "uniqueParents": len(parent_counts),
        "parentCounts": dict(sorted(parent_counts.items())),
        "featureCounts": dict(sorted(feature_counts.items())),
        "casingMethods": dict(sorted(casing_methods.items())),
        "maxInputTokens": max_input_tokens,
        "maxTargetTokensWithEos": max_target_tokens,
        "heldRecords": held_records,
        "spotChecks": spot_checks,
    }
    return accepted_rows, report


def _coverage_summary(rows: list[dict[str, Any]]) -> dict[str, int]:
    cov: Counter[str] = Counter()
    for row in rows:
        target = row["target"]
        feats = extract_ipf_features(target)
        if "dangerousGoods" in feats:
            cov["dg"] += 1
        if "party:forwardingAgent" in feats:
            cov["forwarding"] += 1
        if len(target.get("containerInformation") or []) > 1:
            cov["multiContainer"] += 1
        if "containers:0" in feats:
            cov["zeroContainer"] += 1
        if "containers:5+" in feats:
            cov["containers5Plus"] += 1
        if any(
            len(g.get("numberAndTypeOfPackages") or []) > 1
            for g in (target.get("goodsItemDetails") or [])
        ):
            cov["multiPackage"] += 1
        if "thermal_reefer" in feats:
            cov["thermal"] += 1
        if "route:transshipmentPort" in feats:
            cov["transshipment"] += 1
        if "unsealed_container" in feats:
            cov["unsealed"] += 1
        if "masterBillOfLadingNumber" in feats:
            cov["masterBL"] += 1
        if "vesselImoNumber" in feats:
            cov["vesselImo"] += 1
        if "unit:pound" in feats:
            cov["poundUnit"] += 1
        if "ctrType:OPEN_TOP" in feats:
            cov["openTop"] += 1
    return dict(sorted(cov.items()))


def _compute_shard_review_plan(
    *,
    split_name: str,
    split_role: str,
    rows: list[dict[str, Any]],
    source_path: str,
    source_sha256: str,
    tok: Tokenizer,
    budget: PageBudget,
) -> tuple[dict[str, Any], tuple[int, str]]:
    """Compute exact PageBudget review-plan shard entry + longest target token record."""

    page_lists = [
        serialize_pages(pages_from_record(row), geometry="centroid") for row in rows
    ]
    bounded_all = budget.apply(page_lists)
    affected: list[dict[str, Any]] = []
    removed_doc_tokens = 0
    total_pages = sum(len(pl) for pl in page_lists)

    r33_task = get_training_task(R33_TASK_NAME)
    target_wires = [r33_task.serialize_target(row["target"]) for row in rows]
    target_lens = [
        len(enc) + 1 for enc in tok.encode_batch_fast(target_wires, add_special_tokens=True)
    ]
    longest_idx = max(range(len(rows)), key=lambda i: target_lens[i])
    longest_target = (target_lens[longest_idx], rows[longest_idx]["documentId"])

    for row, bounded, wire in zip(rows, bounded_all, target_wires, strict=True):
        if bounded.text != row["positionedText6144"]:
            raise RuntimeError(
                f"positionedText6144 mismatch on {split_name} {row['documentId']}"
            )
        if _sha256_str(bounded.text) != row["positionedText6144Sha256"]:
            raise RuntimeError(
                f"positionedText6144Sha256 mismatch on {split_name} {row['documentId']}"
            )
        if bounded.tokens > DOCUMENT_TOKEN_LIMIT:
            raise RuntimeError(
                f"Document token budget exceeded on {split_name} {row['documentId']}: "
                f"{bounded.tokens} > {DOCUMENT_TOKEN_LIMIT}"
            )
        if bounded.cuts:
            removed_doc_tokens += bounded.original_tokens - bounded.tokens
            affected.append(
                {
                    "cuts": [asdict(c) for c in bounded.cuts],
                    "id": row["documentId"],
                    "original_tokens": bounded.original_tokens,
                    "target_sha256": _sha256_str(wire),
                    "tokens": bounded.tokens,
                    "view_sha256": row["positionedText6144Sha256"],
                }
            )

    shard = {
        "affected": affected,
        "pages": total_pages,
        "records": len(rows),
        "removed_document_tokens": removed_doc_tokens,
        "sha256": source_sha256,
        "source": source_path,
        "split": split_role,
    }
    return shard, longest_target


def publish_release(
    *,
    accepted_new_rows: list[dict[str, Any]],
    audit_report: dict[str, Any],
    constraints_bytes: bytes,
    schema_bytes: bytes,
    tok: Tokenizer,
    budget: PageBudget,
    tokenizer_sha: str,
) -> dict[str, Any]:
    """Publish immutable data/curated/mpci-bl-r33-paddle-centroids-v1/ release."""

    t0 = time.perf_counter()
    if RELEASE_DIR.exists() and any(RELEASE_DIR.iterdir()):
        raise RuntimeError(f"Refusing to overwrite existing release directory: {RELEASE_DIR}")
    b2_stage = json.loads((PASS_B2_DIR / "stage.json").read_text(encoding="utf-8"))
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Write pinned contract files
    constraints_path = RELEASE_DIR / "task-constraints.json"
    schema_path = RELEASE_DIR / "schema.json"
    constraints_path.write_bytes(constraints_bytes)
    schema_path.write_bytes(schema_bytes)

    # 2. Verify and copy validation & real-train byte-for-byte from Pass B2
    split_rows: dict[str, list[dict[str, Any]]] = {}
    split_files: dict[str, Path] = {}
    for split in ("validation", "real-train"):
        src = PASS_B2_DIR / f"{split}.jsonl"
        expected_sha = b2_stage["splits"][split]["sha256"]
        if _sha256_file(src) != expected_sha:
            raise RuntimeError(f"Pass B2 SHA mismatch on {src}")
        dst = RELEASE_DIR / f"{split}.jsonl"
        dst.write_bytes(src.read_bytes())
        split_files[split] = dst
        with dst.open("r", encoding="utf-8") as stream:
            split_rows[split] = [json.loads(line) for line in stream]

    # 3. Combine Pass B2 synthetic-train + audited fresh zero-container docs
    syn_src = PASS_B2_DIR / "synthetic-train.jsonl"
    syn_expected_sha = b2_stage["splits"]["synthetic-train"]["sha256"]
    if _sha256_file(syn_src) != syn_expected_sha:
        raise RuntimeError(f"Pass B2 SHA mismatch on {syn_src}")
    syn_rows: list[dict[str, Any]] = []
    with syn_src.open("r", encoding="utf-8") as stream:
        for line in stream:
            syn_rows.append(json.loads(line))
    # Preserve deterministic Pass B2 order followed by newly audited additions.
    syn_rows.extend(accepted_new_rows)
    syn_dst = RELEASE_DIR / "synthetic-train.jsonl"
    with syn_dst.open("w", encoding="utf-8", newline="\n") as fout:
        for row in syn_rows:
            fout.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    allow_nan=False,
                    sort_keys=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
    split_rows["synthetic-train"] = syn_rows
    split_files["synthetic-train"] = syn_dst

    # 4. Build review-plan.json (verifying every single positionedText6144 + target token bound!)
    shards: list[dict[str, Any]] = []
    longest_targets: dict[str, list[Any]] = {}
    for split_name, split_role in (
        ("synthetic-train", "train"),
        ("real-train", "train"),
        ("validation", "validation"),
    ):
        fpath = split_files[split_name]
        fsha = _sha256_file(fpath)
        shard, longest = _compute_shard_review_plan(
            split_name=split_name,
            split_role=split_role,
            rows=split_rows[split_name],
            source_path=fpath.relative_to(ROOT).as_posix(),
            source_sha256=fsha,
            tok=tok,
            budget=budget,
        )
        shards.append(shard)
        longest_targets[split_name] = [longest[0], longest[1]]

    review_plan = {
        "document_limit": DOCUMENT_TOKEN_LIMIT,
        "format": "paddle-centroid-whole-region-tail-v1",
        "input_sha256": "positionedText6144Sha256",
        "input_text": "positionedText6144",
        "page_limit": PAGE_TOKEN_LIMIT,
        "shards": shards,
        "tokenizer": EXPECTED_TOKENIZER_NAME,
        "tokenizer_backend_sha256": tokenizer_sha,
        "tokenizer_revision": EXPECTED_TOKENIZER_REV,
    }
    review_plan_path = RELEASE_DIR / "review-plan.json"
    review_plan_path.write_text(
        json.dumps(review_plan, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    review_plan_sha = _sha256_file(review_plan_path)

    # 5. Build dataset-view.json
    dataset_view = {
        "approved_review_sha256": review_plan_sha,
        "fields": {
            "document_id": "documentId",
            "input_sha256": "positionedText6144Sha256",
            "input_text": "positionedText6144",
            "target": "target",
        },
        "splits": {
            "test": [],
            "train": [
                {
                    "path": split_files["synthetic-train"].relative_to(ROOT).as_posix(),
                    "records": len(split_rows["synthetic-train"]),
                    "sha256": _sha256_file(split_files["synthetic-train"]),
                },
                {
                    "path": split_files["real-train"].relative_to(ROOT).as_posix(),
                    "records": len(split_rows["real-train"]),
                    "sha256": _sha256_file(split_files["real-train"]),
                },
            ],
            "validation": [
                {
                    "path": split_files["validation"].relative_to(ROOT).as_posix(),
                    "records": len(split_rows["validation"]),
                    "sha256": _sha256_file(split_files["validation"]),
                }
            ],
        },
    }
    dataset_view_path = RELEASE_DIR / "dataset-view.json"
    dataset_view_path.write_text(
        json.dumps(dataset_view, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    # 6. Build manifest.json with full lineage
    staging_root = ROOT / "data/curated/staging/mpci-bl-r33-paddle-centroids-v1"
    represented_parents = sorted({row["sourceDocumentId"] for row in split_rows["synthetic-train"]})
    manifest = {
        "dataset": "mpci-bl-r33-paddle-centroids-v1",
        "createdAt": datetime.now(UTC).isoformat(),
        "stage": "complete",
        "task": R33_TASK_NAME,
        "pydanticVersion": pydantic.__version__,
        "parent": _pin(R32_DIR / "manifest.json"),
        "lineage": {
            "passA1Totals": _pin(staging_root / "pass-a1-totals/stage.json"),
            "passA3Ports": _pin(staging_root / "pass-a3-ports/stage.json"),
            "passA2A4TrackA": _pin(staging_root / "pass-a2-a4-track-a-final/stage.json"),
            "passB3RealismDrifts": _pin(staging_root / "pass-b3-realism-drifts/stage.json"),
            "passB2OfflineJitter": _pin(staging_root / "pass-b2-offline-jitter/stage.json"),
            "zeroContainerAudit": _pin(AUDIT_REPORT_PATH),
        },
        "aggregateRecords": {
            split: _pin(split_files[split])
            for split in ("real-train", "synthetic-train", "validation")
        },
        "counts": {
            split: len(split_rows[split])
            for split in ("real-train", "synthetic-train", "validation")
        },
        "newZeroContainerAdditions": {
            "accepted": len(accepted_new_rows),
            "held": len(audit_report["heldRecords"]),
            "uniqueParents": audit_report["uniqueParents"],
            "byCampaign": audit_report["acceptedByCampaign"],
            "parentCounts": audit_report["parentCounts"],
        },
        "representedSyntheticParents": len(represented_parents),
        "coverage": {
            split: _coverage_summary(split_rows[split])
            for split in ("real-train", "synthetic-train", "validation")
        },
        "fields": dataset_view["fields"],
        "longestTargetsIncludingEOS": longest_targets,
        "reviewPlan": _pin(review_plan_path),
        "datasetView": _pin(dataset_view_path),
        "schema": _pin(schema_path),
        "taskConstraints": _pin(constraints_path),
        "templateCatalog": json.loads((R32_DIR / "manifest.json").read_text(encoding="utf-8"))[
            "templateCatalog"
        ],
    }
    manifest_path = RELEASE_DIR / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    elapsed = time.perf_counter() - t0
    print(f"\nPublished immutable R33 dataset -> {RELEASE_DIR} in {elapsed:.2f}s")
    print(f"  manifest.json         sha256={_sha256_file(manifest_path)}")
    print(f"  schema.json           sha256={_sha256_file(schema_path)}")
    print(f"  task-constraints.json sha256={_sha256_file(constraints_path)}")
    for split in ("synthetic-train", "real-train", "validation"):
        print(
            f"  {split:16s}      records={len(split_rows[split]):5d} "
            f"sha256={_sha256_file(split_files[split])}"
        )
    print(f"  longestTargetsWithEOS: {longest_targets}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--publish",
        action="store_true",
        help="Publish data/curated/mpci-bl-r33-paddle-centroids-v1/ after audit succeeds.",
    )
    parser.add_argument(
        "--allow-held",
        action="store_true",
        help="Permit publishing accepted rows after reviewing any held candidates.",
    )
    args = parser.parse_args()

    constraints_bytes, schema_bytes, r33_schema = _build_contract_artifacts()
    tok, budget, tokenizer_sha = _load_pinned_tokenizer()
    accepted_rows, audit_report = audit_and_project_zero_ctr(
        tok=tok,
        budget=budget,
        r33_schema=r33_schema,
    )
    AUDIT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_REPORT_PATH.write_text(
        json.dumps(audit_report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        f"Zero-container audit finished in {audit_report['elapsedSeconds']}s -> "
        f"{AUDIT_REPORT_PATH}"
    )
    print(f"  counts: {audit_report['counts']}")
    print(f"  acceptedByCampaign: {audit_report['acceptedByCampaign']}")
    print(f"  uniqueParents: {audit_report['uniqueParents']}")
    print(f"  maxInputTokens: {audit_report['maxInputTokens']}")
    print(f"  maxTargetTokensWithEos: {audit_report['maxTargetTokensWithEos']}")
    print(f"  casingMethods: {audit_report['casingMethods']}")
    print(f"  featureCounts: {audit_report['featureCounts']}")
    if audit_report["heldRecords"]:
        print(f"  HELD RECORDS ({len(audit_report['heldRecords'])}):")
        for h in audit_report["heldRecords"]:
            print(f"    {h['documentId']} ({h['sourceDocumentId'][:12]}): {h['issues']}")
    print("  spotChecks:")
    for sc in audit_report["spotChecks"]:
        print(
            f"    {sc['documentId']} | parent={sc['sourceDocumentId'][:12]} | "
            f"bl={sc['blNumber']} | pol={sc['portOfLoading']} -> pod={sc['portOfDischarge']} | "
            f"a1={sc['a1Edits']} a2={sc['a2Edits']} | desc={sc['firstDescription'][:70]}"
        )

    if args.publish:
        if audit_report["heldRecords"] and not args.allow_held:
            raise RuntimeError(
                f"Refusing to publish with {len(audit_report['heldRecords'])} held records; "
                "inspect r33-zero-ctr-audit.json first."
            )
        publish_release(
            accepted_new_rows=accepted_rows,
            audit_report=audit_report,
            constraints_bytes=constraints_bytes,
            schema_bytes=schema_bytes,
            tok=tok,
            budget=budget,
            tokenizer_sha=tokenizer_sha,
        )


if __name__ == "__main__":
    main()
