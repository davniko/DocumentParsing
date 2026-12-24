"""Shared pre-selection decision for the R35 audit, assembly and historical control."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from run_pillar1_validation_batch import _audit_gate0_r35, _audit_r35_leaf_matches

from document_ocr.hashing import canonical_json_bytes, canonical_json_sha256, sha256_bytes
from document_ocr.spatial_inputs.paddle import pages_from_record, serialize
from document_ocr.synthesis.direct_layout.macro_layout.continuation_schema import (
    RIDER_ARCHETYPE_CHOICES,
)
from document_ocr.synthesis.direct_layout.post_ocr_align import (
    align_r35_target_to_ocr,
    audit_r35_verbatim_and_contradictions,
)
from document_ocr.synthesis.evidence import single_item_link_error
from document_ocr.synthesis.evidence.fit import fit_rejection
from document_ocr.training.tasks import TrainingTask


class Policy(StrEnum):
    ARCHIVED = "r37-v3plus-20261219"
    CURRENT = "r37-assembly-v5"


@dataclass(frozen=True)
class Assessment:
    record: dict[str, Any] | None
    reason: str | None
    leaf_checks: dict[str, Any] | None = None


def eligibility_receipt(record: dict[str, Any] | None, reason: str | None) -> dict[str, Any]:
    """Bind the same eligibility result to the audit and the later selection record."""
    if (record is None) != bool(reason):
        raise ValueError("An ineligible candidate must carry exactly one disposition")
    return {
        "policy": Policy.CURRENT.value,
        "eligible": record is not None,
        "reason": reason,
        "target_sha256": canonical_json_sha256(record["target"]) if record is not None else None,
    }


class InvalidPages(ValueError):
    """Invalid source OCR, separate from a programming or schema error."""


def _assignment_rejection(meta: dict[str, Any], count: int, equipment: int) -> str | None:
    """Only dedicated equipment forms entail an equipment assignment.

    Other cargo riders may carry narrative or marks alone. This is a
    necessary precondition, not evidence that the printed rows survived.
    """
    if "fit_protocol" not in meta:
        return None
    roles = meta.get("continuation_archetypes")
    plans = meta.get("continuation_assignments")
    if not isinstance(roles, list) or not isinstance(plans, list) or len(roles) != count - 1:
        raise ValueError("Missing continuation assignments")
    proposals = meta.get("continuation_proposals")
    retired = meta.get("continuation_retired")
    if (
        not isinstance(proposals, list)
        or not isinstance(retired, list)
        or len(roles) + len(retired) != len(proposals)
        or any(role not in RIDER_ARCHETYPE_CHOICES for role in proposals)
    ):
        raise ValueError("Invalid continuation proposal ledger")
    proposed = set(range(1, len(proposals) + 1))
    cover = meta.get("cover_equipment_rows")
    repeat = meta.get("cross_page_ctr_repeat")
    if (
        type(repeat) is not bool
        or any(
            type(n) is not int or not 0 <= n <= equipment
            for n in (meta.get("cover_equipment_proposed"), cover)
        )
        or (repeat and not cover)
    ):
        raise ValueError("Invalid cover equipment assignment")
    dedicated = ("container_list", "tabular_ctr_cargo")
    # Retirements consume the last dedicated requests only. A reserved
    # cover leaves no dedicated form. Otherwise retain as many as possible.
    requests = [i for i, role in enumerate(proposals, 1) if role in dedicated]
    reserved = any(isinstance(r, dict) and r.get("reason") == "reserved_on_cover" for r in retired)
    if len(retired) != (len(requests) if reserved else max(len(requests) - equipment, 0)):
        raise ValueError("Invalid continuation retirement count")
    for item, requested in zip(retired, requests[0 if reserved else equipment :], strict=True):
        if (
            not isinstance(item, dict)
            or type(item.get("proposed_page")) is not int
            or item["proposed_page"] != requested
            or (item.get("reason") == "reserved_on_cover") != reserved
            or item.get("reason")
            not in ("no_equipment", "reserved_on_cover", "insufficient_equipment")
            or (item["reason"] == "no_equipment") != (equipment == 0)
            or (
                item["reason"] == "reserved_on_cover"
                and (cover != equipment or repeat or not 3 <= equipment <= 5)
            )
            or (
                item["reason"] == "insufficient_equipment"
                and sum(r in dedicated for r in proposals) <= equipment
            )
        ):
            raise ValueError("Invalid retired continuation assignment")
        proposed.remove(item["proposed_page"])
    assigned = 0 if repeat else cover
    spill = False
    failure = None
    for index, (role, plan) in enumerate(zip(roles, plans, strict=True), 1):
        if (
            role not in RIDER_ARCHETYPE_CHOICES
            or not isinstance(plan, dict)
            or any(
                type(plan.get(k)) is not int or plan[k] < 0
                for k in ("proposed_page", "equipment_rows", "spillover_lines")
            )
            or plan["proposed_page"] not in proposed
            or proposals[plan["proposed_page"] - 1] != role
        ):
            raise ValueError(f"Invalid continuation assignment at page {index}")
        proposed.remove(plan["proposed_page"])
        assigned += plan["equipment_rows"]
        if plan["spillover_lines"]:
            if spill or role == "legal_terms":
                raise ValueError("Invalid continuation spill assignment")
            spill = True
        if (
            role in ("legal_terms", "freight_schedule", "sparse_overflow")
            and plan["equipment_rows"]
        ):
            raise ValueError("Equipment assignment conflicts with page role")
        if failure is None and role in dedicated and not plan["equipment_rows"]:
            failure = f"empty_equipment_manifest:page:{index}"
    if proposed or assigned != equipment:
        raise ValueError("Incomplete continuation assignment")
    return failure


def assess_record(
    raw: dict[str, Any],
    task: TrainingTask,
    *,
    policy: Policy = Policy.CURRENT,
) -> Assessment:
    """Determine eligibility before deduplication and quotas. Keep the old control isolated."""
    if not isinstance(policy, Policy):
        raise ValueError("An explicit assembly policy is required")
    if not isinstance(raw.get("pages"), list) or not raw["pages"]:
        raise InvalidPages(f"Record {raw.get('documentId')!r} missing non-empty 'pages'")
    try:
        pages = pages_from_record(raw)
        joined = serialize(pages, geometry="none")
    except (ValueError, KeyError, TypeError) as exc:
        raise InvalidPages(f"Invalid Paddle pages for {raw.get('documentId')!r}") from exc

    meta = dict(raw.get("html_meta") or {})
    if policy is Policy.CURRENT:
        failure = fit_rejection(meta, len(pages))
        assignment = _assignment_rejection(
            meta, len(pages), len(raw["target"].get("containerInformation", []))
        )
        failure = failure or assignment
        if "fit_protocol" in meta:
            conflicts = meta.get("scenario_conflicts")
            if not isinstance(conflicts, list) or not all(
                isinstance(s, str) and s for s in conflicts
            ):
                raise ValueError("Missing or invalid scenario conflict receipt")
            if conflicts and failure is None:
                failure = f"scenario_conflict:{conflicts[0]}"
        if "authored_conflicts" in meta:
            authored = meta["authored_conflicts"]
            if not isinstance(authored, list) or not all(
                isinstance(s, str) and s for s in authored
            ):
                raise ValueError("Invalid authored conflict receipt")
            if authored and failure is None:
                failure = f"authored_conflict:{authored[0]}"
        if failure is not None:
            return Assessment(None, failure)
    disjoint = meta.get("disjoint_verbatim_segments") or None
    aligned, report = align_r35_target_to_ocr(raw["target"], pages, disjoint_segments=disjoint)
    if report.aligned_disjoint_segments:
        meta["disjoint_verbatim_segments"] = {
            **(disjoint or {}),
            **report.aligned_disjoint_segments,
        }
    if policy is Policy.CURRENT and any(
        e.status == "unaligned"
        and ".marksAndNumbers[" in e.path
        and e.before.strip().upper() == "N/M"
        for e in report.events
    ):
        return Assessment(None, "gate0_miss:unsupported_no_marks")
    for path in report.unaligned_paths:
        if disjoint and path in disjoint:
            return Assessment(None, f"gate0_miss:disjoint_unaligned:{path.split('[')[0]}")
    failures = audit_r35_verbatim_and_contradictions(aligned, pages)
    if failures:
        return Assessment(None, f"gate0_miss:{failures[0].split('[')[0]}")

    target = task.canonicalize(aligned)
    if policy is Policy.CURRENT:
        error = single_item_link_error(target)
        if error:
            return Assessment(None, f"allocation:{error}")

    candidate = {
        **raw,
        "joinedRawText": joined,
        "joinedRawTextSha256": sha256_bytes(joined.encode()),
        "html_meta": meta,
        "target": target,
    }
    # Reuse the successful verbatim decision only for the identical serialization.
    if canonical_json_bytes(aligned) == canonical_json_bytes(target):
        leaves = _audit_r35_leaf_matches(candidate)
    else:
        leaves = _audit_gate0_r35(candidate)
    if leaves["missed"]:
        first = leaves["missed"][0][0].split("[")[0]
        return Assessment(None, f"gate0_miss:{first}", leaves)
    return Assessment(candidate, None, leaves)
