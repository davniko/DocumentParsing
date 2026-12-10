"""Streamlined, fail-closed R34 unseen-donor synthesis & automated Trust-Gate exporter.

Eliminates dead stages (`correct_postal_all`), group-atomicity waste (1 variant/source/wave),
double-jitter (`disable_layout_jitter=True`), and R32->R34 casing/totals drift (Pass A1+A2+A3+R34).
Routes every wording proposal and rendered donor through `document_ocr.synthesis.trust_gate`
(`AUTO_TRUST` vs `QUARANTINE_REVIEW` vs `REJECT`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from document_ocr.atomic import atomic_publish_json, atomic_write_json  # noqa: E402
from document_ocr.hashing import canonical_json_sha256, sha256_bytes, sha256_file  # noqa: E402
from document_ocr.label_schemas.bill_of_lading_r32 import project_printed_target  # noqa: E402
from document_ocr.label_schemas.bill_of_lading_r34 import BillOfLadingR34DirectTarget  # noqa: E402
from document_ocr.spatial_inputs.paddle import pages_from_record, serialize, validate  # noqa: E402
from document_ocr.synthesis.curated import CuratedSynthesisConfig, Runner  # noqa: E402
from document_ocr.synthesis.curated_campaign import create_campaign  # noqa: E402
from document_ocr.synthesis.direct_layout.zone_mix import _detect_brands  # noqa: E402
from document_ocr.synthesis.independent_packages import PACKAGE_TYPES  # noqa: E402
from document_ocr.synthesis.independent_preparation import (  # noqa: E402
    inventory_sources,
    prepare_campaign,
)
from document_ocr.synthesis.paddle_campaign import run as run_native_campaign  # noqa: E402
from document_ocr.synthesis.paddle_templates import PaddleTemplateCatalog, read_pin  # noqa: E402
from document_ocr.synthesis.paddle_wording import SYSTEM as WORDING_SYSTEM  # noqa: E402
from document_ocr.synthesis.paddle_wording import wording_model  # noqa: E402
from document_ocr.synthesis.trust_gate import (  # noqa: E402
    TrustFlag,
    audit_target_label_truth,
    audit_wording_proposal,
    build_wording_repair_feedback,
    normalize_native_target_to_r34_parity,
    verdict_from_flags,
)
from document_ocr.training.spatial_alignment import build_paddle_character_layout  # noqa: E402
from document_ocr.training.tasks import get_training_task  # noqa: E402
from scripts.refresh_r34_dataset_inplace import (  # noqa: E402
    CATALOG_JSON,
    LABELS_PATH,
    _apply_r34_fields,
    _find_native_booking_span,
    _reconstruct_booking_from_rendered,
    _verify_originals_grounded,
)

R34_DIR = ROOT / "data/curated/mpci-bl-r34-paddle-spatial-v1"
R34_TASK_NAME = "bill_of_lading_extraction_r34_reduced_direct"
MAX_SOURCE_TOKENS = 7500
TOKENIZER_CANDIDATES: tuple[Path, ...] = (
    ROOT
    / "artifacts/kie-training/pilot-v2-arm-d1-v4flow-matched1792-e5/final-adapter/tokenizer.json",
    Path.home()
    / ".cache/huggingface/hub/models--google--t5gemma-2-270m-270m"
    / "snapshots/7c38f16641f455ef0685b18431faf1b17722d5a1/tokenizer.json",
)
R32_WORK = ROOT / "artifacts/synthesis-campaigns/r32-20261128"
BASE_SYNTH_CFG = ROOT / "configs/synthesis/mpci_bl_curated_v7_paddle.json"


def _resolve_tokenizer_path() -> Path:
    for candidate in TOKENIZER_CANDIDATES:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"Could not find T5Gemma2 tokenizer.json in {TOKENIZER_CANDIDATES}")

# Known broken overlay prompt (`MARITIMEPVT.LTD` glued typo + Egypt `S.A.E.` on all countries)
KNOWN_BROKEN_WORDING_OVERLAY_SOURCES: frozenset[str] = frozenset(
    {"doc_7f8fafe78ae25013135d1a1a187235c9d038134a43f38352aa6f39cf72e5b8fe"}
)

# Legacy val-error-targeted packageCategory ratios (waves 1-5)
VAL_ERR_PACKAGE_WEIGHTS: dict[str, float] = {
    "PACKAGE_RACK": 0.05,
    "PACKAGE_BAG": 0.09,
    "PACKAGE_INTERMEDIATE_BULK_CONTAINER": 0.07,
    "PACKAGE_DRUM_STEEL": 0.07,
    "PACKAGE_DRUM": 0.05,
}

# Real-world maritime parity packageCategory ratios with controlled tail coverage
# (fixes 19x PACKAGE_PACKAGE, 7x PACKAGE_PALLET, 4x PACKAGE_CARTON deficit in waves 1-5)
REAL_PARITY_PACKAGE_WEIGHTS: dict[str, float] = {
    "PACKAGE_PACKAGE": 0.25,
    "PACKAGE_PALLET": 0.18,
    "PACKAGE_CARTON": 0.14,
    "PACKAGE_BAG": 0.08,
    "PACKAGE_BOX": 0.05,
    "PACKAGE_DRUM_STEEL": 0.04,
    "PACKAGE_DRUM": 0.04,
    "PACKAGE_CASE_WOODEN": 0.03,
    "PACKAGE_CRATE_WOODEN": 0.03,
    "PACKAGE_BUNDLE": 0.03,
    "PACKAGE_RACK": 0.03,
    "PACKAGE_INTERMEDIATE_BULK_CONTAINER": 0.02,
}

# Holistic 48/48 maritime parity packageCategory ratios calibrated to `real-train` head
# with explicit non-zero tail quotas across every category in `PACKAGE_TYPES` (flat48).
HOLISTIC_REAL_PARITY_PACKAGE_WEIGHTS: dict[str, float] = {
    # Head (~71%): mirrors real-world maritime B/L population
    "PACKAGE_PACKAGE": 0.240,
    "PACKAGE_PALLET": 0.155,
    "PACKAGE_CARTON": 0.120,
    "PACKAGE_BAG": 0.055,
    "PACKAGE_PIECE": 0.032,
    "PACKAGE_DRUM": 0.025,
    "PACKAGE_BOX": 0.022,
    "PACKAGE_ROLL": 0.020,
    "PACKAGE_BUNDLE": 0.018,
    "PACKAGE_UNIT": 0.018,
    # Mid-tier (~17%): multi-occurrence real categories (fixes 0-count CASE/BALE/REEL/LOT/FLEXIBAG)
    "PACKAGE_CASE": 0.015,
    "PACKAGE_BALE": 0.015,
    "PACKAGE_REEL": 0.012,
    "PACKAGE_CRATE": 0.012,
    "PACKAGE_INTERMEDIATE_BULK_CONTAINER": 0.012,
    "PACKAGE_DRUM_STEEL": 0.010,
    "PACKAGE_LOT": 0.010,
    "PACKAGE_SET": 0.008,
    "PACKAGE_UNPACKED_OR_UNPACKAGED_SINGLE_UNIT": 0.009,
    "PACKAGE_UNPACKED_OR_UNPACKAGED": 0.008,
    "PACKAGE_VEHICLE": 0.008,
    "PACKAGE_BULK_SOLID_GRANULAR_PARTICLES_GRAINS": 0.008,
    "PACKAGE_CASE_WOODEN": 0.008,
    "PACKAGE_CRATE_WOODEN": 0.008,
    "PACKAGE_RACK": 0.008,
    "PACKAGE_FLEXIBAG": 0.007,
    "PACKAGE_FLEXITANK": 0.007,
    "PACKAGE_COIL": 0.007,
    "PACKAGE_DRUM_PLASTIC": 0.007,
    "PACKAGE_BAG_JUMBO": 0.007,
    # Complete tail coverage across remaining 18 flat48 categories (~10%, >=2 targets/wave each)
    "PACKAGE_BAG_PAPER": 0.006,
    "PACKAGE_BAG_PAPER_MULTI_WALL": 0.005,
    "PACKAGE_BAG_PLASTIC": 0.006,
    "PACKAGE_BAG_SUPER_BULK": 0.005,
    "PACKAGE_BALE_NON_COMPRESSED": 0.005,
    "PACKAGE_BIN": 0.005,
    "PACKAGE_BLOCK": 0.006,
    "PACKAGE_BOX_FIBREBOARD": 0.005,
    "PACKAGE_BOX_WOODEN_NATURAL_WOOD_ORDINARY": 0.005,
    "PACKAGE_BULK_LIQUID": 0.006,
    "PACKAGE_BULK_SOLID_FINE_PARTICLES_POWDERS": 0.006,
    "PACKAGE_DRUM_FIBRE": 0.006,
    "PACKAGE_OCTABIN": 0.005,
    "PACKAGE_PALLET_WOODEN": 0.006,
    "PACKAGE_PARCEL": 0.006,
    "PACKAGE_SACK": 0.006,
    "PACKAGE_SKID": 0.005,
    "PACKAGE_SLAB": 0.006,
}

# Real-world maritime country presentation parity: suppresses synthetic 2/3-letter & dotted
# microstate codes (`G.R.L.`, `S.L.E.`, `G.U.`, `VU`) that caused 19.3% ungrounded countries.
REAL_PARITY_COUNTRY_PRESENTATIONS: dict[str, Any] = {
    "alias_probability": 0.08,
    "family_weights": {
        "name": 1.0,
        "abbreviation": 1.0,
        "localized_name": 0.25,
        "iso2": 0.0,
        "iso3": 0.0,
        "dotted_code": 0.0,
    },
    "language_allowlist": ["en", "it", "fr", "es"],
    "unavailable_family_policy": "renormalize_eligible",
}

# Real-world maritime GP container size priors with controlled tail floor
# (fixes flat 20% uniform GP sizeCategory skew vs real 57-70% 40HC + 27-33% 20STD)
REAL_PARITY_EQUIPMENT_SIZE_WEIGHTS: dict[str, float] = {
    "FORTY_FOOT_HIGH_CUBE": 0.58,
    "TWENTY_FOOT_STANDARD_HEIGHT": 0.28,
    "FORTY_FIVE_FOOT_HIGH_CUBE": 0.06,
    "FORTY_FOOT_STANDARD_HEIGHT": 0.05,
    "TWENTY_FOOT_HIGH_CUBE": 0.03,
}


def _load_dotenv() -> None:
    env_path = ROOT / ".env"
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _read(path: Path) -> Any:
    return json.loads(path.read_bytes())


def _pin(path: Path) -> dict[str, str]:
    return {
        "path": path.resolve().relative_to(ROOT.resolve()).as_posix(),
        "sha256": sha256_file(path),
    }


def _check_historical_seed_collision(seed: int, work: Path) -> None:
    """Fail closed if `seed` was already used by another synthesis campaign."""
    campaigns_root = ROOT / "artifacts/synthesis-campaigns"
    resolved_work = work.resolve()
    if not campaigns_root.is_dir():
        return
    cfg_paths = [
        *campaigns_root.glob("*/requested-config.json"),
        *campaigns_root.glob("*/*/requested-config.json"),
    ]
    for cfg_path in cfg_paths:
        if cfg_path.parent.resolve() == resolved_work:
            continue
        other_seed = _read(cfg_path).get("seed")
        if other_seed == seed:
            rel = cfg_path.resolve().relative_to(ROOT.resolve()).as_posix()
            raise ValueError(
                f"Seed {seed} collides with historical campaign {rel}; pick a fresh seed"
            )


def plan_wave(
    work: Path,
    *,
    max_sources: int,
    seed: int,
    concurrency: int = 24,
    budget_usd: float = 4.0,
    port_suffix_prob: float = 0.0,
    icd_prefix_prob: float = 0.0,
    vessel_digit_prob: float = 0.0,
    package_profile: str = "real_parity",
    equipment_size_profile: str = "real_parity",
    country_alias_profile: str = "real_parity",
    source_profile: str = "all_ready",
) -> dict[str, Any]:
    """Plan one 1-variant-per-source wave across ready sources (zero group-atomicity waste)."""
    _check_historical_seed_collision(seed, work)
    cap = _read(R32_WORK / "capability-matrix.json")
    cfg = _read(BASE_SYNTH_CFG)
    val_ids = {
        json.loads(ln)["documentId"]
        for ln in (R34_DIR / "validation.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    labels_by_id = {
        json.loads(ln)["documentId"]: json.loads(ln)
        for ln in LABELS_PATH.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }

    ready_sources = sorted(
        sid
        for sid, data in cap.items()
        if data.get("prerequisite") == "ready_source"
        and sid in cfg["capabilities"]
        and sid in labels_by_id
        and sid not in val_ids
        and sid not in KNOWN_BROKEN_WORDING_OVERLAY_SOURCES
    )
    if not ready_sources:
        raise RuntimeError("No eligible ready_source templates found in capability-matrix.json")

    if source_profile == "real_parity":
        real_train_ids = {
            json.loads(ln)["documentId"]
            for ln in (R34_DIR / "real-train.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        }
        in_real = [sid for sid in ready_sources if sid in real_train_ids]
        extra = [sid for sid in ready_sources if sid not in real_train_ids]
        rng_src = random.Random(seed)
        extra_dg = [
            sid
            for sid in extra
            if cfg["capabilities"][sid].get("family") in {"dg_chemical", "dg_vehicle"}
        ]
        extra_thermal = [
            sid
            for sid in extra
            if cfg["capabilities"][sid].get("family") in {"chilled", "frozen"}
        ]
        extra_other = [
            sid for sid in extra if sid not in set(extra_dg) and sid not in set(extra_thermal)
        ]
        rng_src.shuffle(extra_dg)
        rng_src.shuffle(extra_thermal)
        # Keep all 409 real-train sources (DG=2.4%, REEFER=4.0%, PoI.country=21.0%) plus
        # seed-rotated extra DG/thermal sources so wave hits real-world DG~3.2% / REEFER~5.5%.
        ready_sources = sorted(
            [*in_real, *extra_other, *extra_dg[:4], *extra_thermal[:6]]
        )
    elif source_profile != "all_ready":
        raise ValueError(f"unsupported source_profile: {source_profile!r}")

    selected = ready_sources[:max_sources] if max_sources > 0 else ready_sources
    counts = {sid: 1 for sid in selected}
    n_slots = len(selected)
    if package_profile == "holistic_real_parity":
        pkg_weight_map = HOLISTIC_REAL_PARITY_PACKAGE_WEIGHTS
        missing_flat48 = sorted(set(PACKAGE_TYPES) - set(pkg_weight_map))
        if missing_flat48:
            raise ValueError(
                f"holistic_real_parity must cover all 48 PACKAGE_TYPES, missing: {missing_flat48}"
            )
    elif package_profile == "real_parity":
        pkg_weight_map = REAL_PARITY_PACKAGE_WEIGHTS
    elif package_profile == "val_err":
        pkg_weight_map = VAL_ERR_PACKAGE_WEIGHTS
    else:
        raise ValueError(f"unsupported package_profile: {package_profile!r}")
    unknown_pkgs = sorted(set(pkg_weight_map) - set(PACKAGE_TYPES))
    if unknown_pkgs:
        raise ValueError(
            f"package_profile {package_profile!r} has unknown categories: {unknown_pkgs}"
        )
    pkg_targets = {cat: max(1, round(n_slots * frac)) for cat, frac in pkg_weight_map.items()}
    if equipment_size_profile == "real_parity":
        equip_size_weights: dict[str, float] | None = dict(REAL_PARITY_EQUIPMENT_SIZE_WEIGHTS)
    elif equipment_size_profile == "uniform":
        equip_size_weights = None
    else:
        raise ValueError(f"unsupported equipment_size_profile: {equipment_size_profile!r}")
    if country_alias_profile == "real_parity":
        cfg["country_presentations"] = dict(REAL_PARITY_COUNTRY_PRESENTATIONS)
    elif country_alias_profile != "legacy_uniform":
        raise ValueError(f"unsupported country_alias_profile: {country_alias_profile!r}")

    cfg.update(
        seed=seed,
        source_ids=selected,
        variants_per_source=1,
        capabilities={sid: cfg["capabilities"][sid] for sid in selected},
        concurrency=concurrency,
        budget_usd=budget_usd,
        template_sampling={"samples": n_slots, "source_counts": counts},
        output=work.resolve().relative_to(ROOT.resolve()).as_posix() + "/sampling",
    )
    cfg["independent_preparation"] = {
        **cfg.get("independent_preparation", {}),
        "package_targets": pkg_targets,
        "retry_invalid_output": True,
    }
    sampling_cfg = dict(cfg.get("sampling") or {})
    if port_suffix_prob > 0.0:
        sampling_cfg["port_suffix_probability"] = float(port_suffix_prob)
    if icd_prefix_prob > 0.0:
        sampling_cfg["icd_prefix_probability"] = float(icd_prefix_prob)
    if vessel_digit_prob > 0.0:
        sampling_cfg["vessel_digit_suffix_probability"] = float(vessel_digit_prob)
    if equip_size_weights is not None:
        sampling_cfg["equipment_size_weights"] = equip_size_weights
    cfg["sampling"] = sampling_cfg
    cfg["declared_packages"]["source_group_counts"] = {sid: [1] for sid in selected}

    work.mkdir(parents=True, exist_ok=True)
    plan_summary = {
        "waveDir": work.name,
        "seed": seed,
        "plannedSlots": n_slots,
        "variantsPerSource": 1,
        "concurrency": concurrency,
        "budgetUsd": budget_usd,
        "packageProfile": package_profile,
        "equipmentSizeProfile": equipment_size_profile,
        "countryAliasProfile": country_alias_profile,
        "sourceProfile": source_profile,
        "packageTargets": pkg_targets,
        "equipmentSizeWeights": equip_size_weights,
        "portSuffixProbability": port_suffix_prob,
        "icdPrefixProbability": icd_prefix_prob,
        "vesselDigitSuffixProbability": vessel_digit_prob,
        "excludedBrokenOverlays": sorted(KNOWN_BROKEN_WORDING_OVERLAY_SOURCES),
    }
    atomic_publish_json(work / "wave-plan.json", plan_summary)
    atomic_publish_json(work / "requested-config.json", cfg)
    print(
        f"[Plan] {work.name}: {n_slots} slots (1 var/src, 0 group-atomicity risk) | "
        f"concurrency={concurrency} | pkg_targets={pkg_targets}"
    )
    return plan_summary


async def generate_wave(work: Path) -> dict[str, Any]:
    """Prepare, generate wording/contacts, and render candidates (skips dead correct_postal_all)."""
    _load_dotenv()
    cfg = _read(work / "requested-config.json")
    ready = inventory_sources(ROOT, cfg)
    if ready["readySlots"] <= 0:
        raise RuntimeError(f"Zero ready slots in inventory: {ready}")

    prep_path = work / "preparation.json"
    if not prep_path.exists():
        prepared = await prepare_campaign(ROOT, cfg, **cfg["independent_preparation"])
        atomic_publish_json(prep_path, prepared)
    else:
        prepared = _read(prep_path)
    if not prepared.get("preparedConfig"):
        raise RuntimeError(f"No runnable preparedConfig in {prep_path}")
    ref = prepared["preparedConfig"]
    if sha256_file(ROOT / ref["path"]) != ref["sha256"]:
        raise RuntimeError("Prepared config hash mismatch")

    campaign = create_campaign(ROOT, _read(ROOT / ref["path"]))
    generated = await campaign.generate_all()
    atomic_write_json(work / "generation.json", generated)
    # Note: `campaign.correct_postal_all()` is omitted — `generate_all()` already runs
    # inline `wording-validation-repair` + `validate_generated_wording()` before persisting.
    rendered = campaign.render_all()
    atomic_write_json(work / "candidate-render.json", rendered)
    print(
        f"[Generate] {work.name}: ready={prepared['readySlots']}/{prepared['plannedSlots']} | "
        f"candidates accepted={len(rendered['accepted'])}, errors={len(rendered['errors'])} | "
        f"cost=${generated['costUsd']}"
    )
    return rendered


async def wording_with_trust_gate(work: Path) -> dict[str, Any]:
    """Propose additional wording, auto-repair flagged proposals once, and run WordingTrustGate."""
    _load_dotenv()
    accepted = _read(work / "candidate-render.json")["accepted"]
    candidate_paths = [work / "sampling/candidates" / f"{cid}.json" for cid in accepted]
    cat_pin = _pin(CATALOG_JSON)

    nw_dir = work / "native-wording"
    propose_failures: list[dict[str, Any]] = []
    if not (nw_dir / "campaign.json").exists():
        try:
            await run_native_campaign(
                ROOT,
                cat_pin,
                candidate_paths,
                nw_dir,
                action="propose-wording",
            )
        except ValueError as exc:
            if "native candidates held" not in str(exc) or not (nw_dir / "campaign.json").is_file():
                raise
            print(f"[Wording Propose] {work.name}: partial hold ({exc}); rejecting held IDs.")
    propose_campaign = _read(nw_dir / "campaign.json")
    for fail in propose_campaign.get("failures") or []:
        propose_failures.append(
            {
                "documentId": str(fail["documentId"]),
                "status": "REJECT",
                "flags": [
                    {
                        "severity": "reject",
                        "code": "propose_wording_failed",
                        "detail": f"{fail.get('errorType')}: {fail.get('error')}",
                    }
                ],
                "values": None,
            }
        )

    catalog = PaddleTemplateCatalog(ROOT, cat_pin, disable_layout_jitter=True)
    cfg = read_pin(ROOT, catalog.manifest["samplingConfig"])
    cfg = {k: cfg[k] for k in CuratedSynthesisConfig.model_fields}
    cfg["output"] = (
        (work / "native-wording-repair").resolve().relative_to(ROOT.resolve()).as_posix()
    )
    runner = Runner(ROOT, cfg)

    proposals = sorted(nw_dir.glob("syn*.json"))
    reviewed_dir = work / "reviewed-wording"
    reviewed_dir.mkdir(parents=True, exist_ok=True)
    auto_trusted: list[str] = []
    repaired_trusted: list[str] = []
    quarantined: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = list(propose_failures)

    for prop_path in proposals:
        cid = prop_path.stem
        obj = _read(prop_path)
        cand_path = work / "sampling/candidates" / f"{cid}.json"
        cand = _read(cand_path)
        target_vessel = str(
            ((cand.get("target") or {}).get("documentPatch") or {})
            .get("transport", {})
            .get("vesselName")
            or ""
        )
        ctx = json.loads(obj.get("prompt") or "{}")
        verdict = audit_wording_proposal(
            obj.get("values") or {}, context=ctx, target_vessel=target_vessel
        )

        final_obj = obj
        was_repaired = False
        if verdict.status != "AUTO_TRUST":
            spec = catalog.wording_specification(cand_path)
            if spec is not None:
                model = wording_model(spec["requested"], spec["patterns"])
                repair_prompt = (
                    obj["prompt"]
                    + "\n\nPREVIOUS PROPOSAL\n"
                    + json.dumps(obj["values"], ensure_ascii=False)
                    + "\n\n"
                    + build_wording_repair_feedback(verdict)
                )
                try:
                    repaired = await runner.call(
                        "paddle-additional-wording-repair",
                        cid,
                        model,
                        WORDING_SYSTEM,
                        repair_prompt,
                        output_retries=1,
                    )
                    rep_vals = repaired.model_dump()
                    verdict_after = audit_wording_proposal(
                        rep_vals, context=ctx, target_vessel=target_vessel
                    )
                    if verdict_after.status == "AUTO_TRUST":
                        final_obj = {**obj, "values": rep_vals, "trustGateRepaired": True}
                        verdict = verdict_after
                        was_repaired = True
                except Exception as exc:
                    verdict = verdict_from_flags(
                        [
                            *verdict.flags,
                            TrustFlag(
                                "reject", "repair_call_failed", f"{type(exc).__name__}: {exc}"
                            ),
                        ]
                    )

        if verdict.status == "AUTO_TRUST":
            if was_repaired:
                repaired_trusted.append(cid)
            else:
                auto_trusted.append(cid)
            atomic_publish_json(
                reviewed_dir / f"{cid}.json",
                {**final_obj, "status": "REVIEWED", "trustGateStatus": "AUTO_TRUST"},
            )
        else:
            entry = {
                "documentId": cid,
                "status": verdict.status,
                "flags": [
                    {"severity": f.severity, "code": f.code, "detail": f.detail}
                    for f in verdict.flags
                ],
                "values": final_obj.get("values"),
            }
            if verdict.status == "REJECT":
                rejected.append(entry)
            else:
                quarantined.append(entry)

    reject_ids = sorted({e["documentId"] for e in rejected + quarantined})
    digest = canonical_json_sha256([_pin(p) for p in proposals])
    decision = {
        "proposalsDigest": digest,
        "reject": reject_ids,
        "autoTrustedCount": len(auto_trusted),
        "repairedTrustedCount": len(repaired_trusted),
        "quarantinedCount": len(quarantined),
        "rejectedCount": len(rejected),
        "repairCostUsd": str(runner.spent),
    }
    atomic_publish_json(work / "native-review-decision.json", decision)
    atomic_publish_json(
        work / "wording-quarantine.json",
        {"quarantined": quarantined, "rejected": rejected},
    )
    print(
        f"[Wording Trust Gate] {work.name}: proposals={len(proposals)} | "
        f"auto_trusted={len(auto_trusted)} | repaired={len(repaired_trusted)} | "
        f"quarantined={len(quarantined)} | rejected={len(rejected)} | repair_cost=${runner.spent}"
    )
    return decision


async def render_unjittered(work: Path) -> dict[str, Any]:
    """Render approved candidates with `disable_layout_jitter=True` (zero double-jitter)."""
    accepted = _read(work / "candidate-render.json")["accepted"]
    decision_path = work / "native-review-decision.json"
    rejected = set(_read(decision_path)["reject"]) if decision_path.exists() else set()
    candidate_paths = [
        work / "sampling/candidates" / f"{cid}.json" for cid in accepted if cid not in rejected
    ]
    out_dir = work / "native-unjittered"
    try:
        receipt = await run_native_campaign(
            ROOT,
            _pin(CATALOG_JSON),
            candidate_paths,
            out_dir,
            action="render",
            wording_directory=work / "reviewed-wording",
            disable_layout_jitter=True,
        )
    except ValueError as exc:
        if "native candidates held" not in str(exc) or not (out_dir / "campaign.json").is_file():
            raise
        receipt = _read(out_dir / "campaign.json")
        n_ok = len(receipt.get("results") or [])
        n_fail = len(receipt.get("failures") or [])
        if n_ok == 0 or n_fail / max(n_ok + n_fail, 1) >= 0.15:
            raise
        print(f"[Render Unjittered] {work.name}: {n_fail} held candidates skipped ({exc})")
    print(
        f"[Render Unjittered] {work.name}: rendered={len(receipt['results'])}, "
        f"failures={len(receipt['failures'])}"
    )
    return receipt


def export_r34_donors(
    native_dirs: list[Path],
    *,
    out_jsonl: Path,
    quarantine_json: Path,
    report_json: Path,
    max_target_tokens: int = 1700,
    include_quarantined: bool = False,
    exclude_jsonls: list[Path] | None = None,
    require_grounded_countries: bool = True,
) -> dict[str, Any]:
    """Apply deterministic Pass A1+A2+A3+R34 parity + Trust Gate over rendered native JSONs."""
    t0 = time.perf_counter()
    r34_task = get_training_task(R34_TASK_NAME)
    tokenizer = Tokenizer.from_file(str(_resolve_tokenizer_path()))
    labels_by_id = {
        json.loads(ln)["documentId"]: json.loads(ln)
        for ln in LABELS_PATH.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    real_by_id = {
        json.loads(ln)["documentId"]: json.loads(ln)
        for ln in (R34_DIR / "real-train.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    val_ids = {
        json.loads(ln)["documentId"]
        for ln in (R34_DIR / "validation.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    }
    existing_doc_ids: set[str] = set()
    existing_bls: set[str] = set()
    existing_shas: set[str] = set()
    exclude_paths: list[Path] = [
        R34_DIR / fn
        for fn in (
            "validation.jsonl",
            "real-train.jsonl",
            "synthetic-train.jsonl",
            "flow-inpaint-train.jsonl",
        )
    ]
    if exclude_jsonls:
        exclude_paths.extend(exclude_jsonls)
    for fp in exclude_paths:
        if not fp.is_file():
            continue
        with fp.open("r", encoding="utf-8") as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                row = json.loads(ln)
                existing_doc_ids.add(str(row["documentId"]))
                if row.get("joinedRawTextSha256"):
                    existing_shas.add(str(row["joinedRawTextSha256"]))
                bl = (row.get("target") or {}).get("billOfLadingNumber")
                if isinstance(bl, str) and bl.strip():
                    existing_bls.add(bl.strip().upper())

    catalog_data = _read(CATALOG_JSON)["templates"]
    overlay_cache: dict[str, dict[str, Any]] = {}
    anchor_cache: dict[str, tuple[int, int, int, int, str, float, float] | None] = {}

    def get_overlay(sid: str) -> dict[str, Any]:
        if sid not in overlay_cache:
            entry = catalog_data.get(sid)
            overlay_cache[sid] = _read(ROOT / entry["template"]["path"])["overlay"] if entry else {}
        return overlay_cache[sid]

    def get_anchor(
        sid: str, p_bk: str | None
    ) -> tuple[int, int, int, int, str, float, float] | None:
        if p_bk is None:
            return None
        if sid in anchor_cache:
            return anchor_cache[sid]
        tpl_meta = _read(ROOT / catalog_data[sid]["template"]["path"])
        native_doc = _read(ROOT / tpl_meta["source"]["path"])
        anc = _find_native_booking_span(real_by_id.get(sid), native_doc, p_bk)
        anchor_cache[sid] = anc
        return anc

    auto_trusted_rows: list[dict[str, Any]] = []
    quarantine_entries: list[dict[str, Any]] = []
    reject_entries: list[dict[str, Any]] = []
    seen_new_ids: set[str] = set()
    seen_new_bls: set[str] = set()
    seen_new_shas: set[str] = set()
    counts: Counter[str] = Counter()
    flag_counts: Counter[str] = Counter()
    carrier_counts: Counter[str] = Counter()
    pkg_counts: Counter[str] = Counter()
    size_counts: Counter[str] = Counter()

    for ndir in native_dirs:
        cand_dir = ndir.parent / "sampling/candidates"
        for nf in sorted(ndir.glob("syn*.json")):
            counts["examined"] += 1
            rendered = _read(nf)
            did = str(rendered["documentId"])
            sid = str(rendered["sourceDocumentId"])
            flags: list[TrustFlag] = []

            if did in existing_doc_ids or did in seen_new_ids:
                flags.append(TrustFlag("reject", "duplicate_document_id", did))
            if sid in val_ids:
                flags.append(TrustFlag("reject", "validation_parent_leakage", sid))

            # Geometry & Spatial-2D contract
            pages_obj = pages_from_record(rendered)
            try:
                validate(pages_obj)
                raw_text = serialize(pages_obj, geometry="none")
                built_raw, spans = build_paddle_character_layout(pages_obj, max_pages=16)
                if built_raw != raw_text:
                    flags.append(TrustFlag("reject", "spatial_layout_mismatch", did))
                for sp in spans:
                    if sp.kind == "region" and not (
                        0.0 <= sp.x1 <= sp.x2 <= 1.0 and 0.0 <= sp.y1 <= sp.y2 <= 1.0
                    ):
                        flags.append(TrustFlag("reject", "bbox_out_of_bounds", did))
                        break
            except Exception as exc:
                flags.append(TrustFlag("reject", "geometry_invalid", str(exc)))
                raw_text = str(rendered.get("joinedRawText") or "")

            text_sha = sha256_bytes(raw_text.encode("utf-8"))
            if text_sha in existing_shas or text_sha in seen_new_shas:
                flags.append(TrustFlag("reject", "duplicate_text_sha256", text_sha[:16]))

            lbl = labels_by_id.get(sid)
            if lbl is None:
                flags.append(TrustFlag("reject", "missing_parent_r34_labels", sid))

            # Project R32 -> Pass A1 + Pass A2 (12-field printed casing) -> R34 fields
            r34_tgt: dict[str, Any] | None = None
            parity_meta: dict[str, Any] = {}
            if not any(f.severity == "reject" for f in flags) and lbl is not None:
                try:
                    base_tgt = project_printed_target(rendered["target"])
                    cand_path = cand_dir / f"{did}.json"
                    cand_obj = _read(cand_path) if cand_path.is_file() else None
                    norm_tgt, parity_meta, a2_flags = normalize_native_target_to_r34_parity(
                        base_tgt,
                        rendered["pages"],
                        raw_text,
                        rendered=rendered,
                        candidate=cand_obj,
                        overlay=get_overlay(sid),
                    )
                    flags.extend(a2_flags)

                    p_bk = lbl.get("bookingNumber")
                    p_orig = lbl.get("numberOfOriginals")
                    p_svc = lbl.get("serviceMode")
                    bk_val: str | None = None
                    if p_bk is not None:
                        anc = get_anchor(sid, str(p_bk))
                        assert anc is not None
                        bk_val, _ = _reconstruct_booking_from_rendered(
                            rendered=rendered, anchor=anc, raw_text=raw_text
                        )
                    if p_orig is not None:
                        _verify_originals_grounded(int(p_orig), raw_text)
                    r34_tgt = _apply_r34_fields(
                        norm_tgt,
                        booking_number=bk_val,
                        number_of_originals=p_orig,
                        service_mode=p_svc,
                        r34_task=r34_task,
                    )
                    wire = r34_task.serialize_target(r34_tgt, pretty=False)
                    BillOfLadingR34DirectTarget.model_validate_json(wire, strict=True)
                    if json.loads(wire) != r34_tgt:
                        flags.append(TrustFlag("reject", "r34_roundtrip_mismatch", did))

                    # Token budget checks
                    src_toks = len(tokenizer.encode(raw_text).ids)
                    tgt_toks = len(tokenizer.encode(wire).ids)
                    if src_toks + 8 > MAX_SOURCE_TOKENS:
                        flags.append(
                            TrustFlag(
                                "reject", "src_tokens_exceeded", f"{src_toks}>{MAX_SOURCE_TOKENS}"
                            )
                        )
                    if tgt_toks + 8 > max_target_tokens:
                        flags.append(
                            TrustFlag(
                                "reject", "tgt_tokens_exceeded", f"{tgt_toks}>{max_target_tokens}"
                            )
                        )
                except Exception as exc:
                    flags.append(
                        TrustFlag("reject", "r34_projection_error", f"{type(exc).__name__}: {exc}")
                    )

            if r34_tgt is not None:
                bl = str(r34_tgt.get("billOfLadingNumber") or "").strip().upper()
                if not bl:
                    flags.append(TrustFlag("reject", "missing_bl_number", did))
                elif bl in existing_bls or bl in seen_new_bls:
                    flags.append(TrustFlag("reject", "duplicate_bl_number", bl))

                phys_blocks = [
                    " ".join(str(f.get("text") or "") for f in blk.get("physicalFragments") or [])
                    for pg in (rendered.get("geometry") or {}).get("pages") or []
                    for blk in pg.get("blocks") or []
                ]
                truth_verdict = audit_target_label_truth(
                    r34_tgt,
                    raw_text=raw_text,
                    pages=rendered.get("pages"),
                    physical_blocks=phys_blocks,
                    require_grounded_countries=require_grounded_countries,
                )
                flags.extend(truth_verdict.flags)

            verdict = verdict_from_flags(flags)
            for f in verdict.flags:
                flag_counts[f"{f.severity}:{f.code}"] += 1

            if verdict.status == "REJECT":
                counts["rejected"] += 1
                reject_entries.append(
                    {
                        "documentId": did,
                        "sourceDocumentId": sid,
                        "flags": [
                            {"severity": f.severity, "code": f.code, "detail": f.detail}
                            for f in verdict.flags
                        ],
                    }
                )
                continue

            assert r34_tgt is not None
            row = {
                "documentId": did,
                "sourceDocumentId": sid,
                "pages": rendered["pages"],
                "joinedRawText": raw_text,
                "joinedRawTextSha256": text_sha,
                "target": r34_tgt,
                "trustGateStatus": verdict.status,
                "r34ParityAudit": {
                    "a1Edits": len(parity_meta.get("a1_totals_edits") or []),
                    "a2Edits": len(parity_meta.get("a2_casing_edits") or []),
                },
            }

            if verdict.status == "QUARANTINE_REVIEW":
                counts["quarantined"] += 1
                quarantine_entries.append(
                    {
                        "documentId": did,
                        "sourceDocumentId": sid,
                        "flags": [
                            {"severity": f.severity, "code": f.code, "detail": f.detail}
                            for f in verdict.flags
                        ],
                        "goodsDescriptions": [
                            str(g.get("description") or "")[:160]
                            for g in r34_tgt.get("goodsItemDetails") or []
                        ],
                    }
                )
                if not include_quarantined:
                    continue

            counts[
                "auto_trusted" if verdict.status == "AUTO_TRUST" else "exported_quarantined"
            ] += 1
            if parity_meta.get("a2_casing_edits"):
                counts["a2_case_edited_docs"] += 1
            seen_new_ids.add(did)
            seen_new_shas.add(text_sha)
            bl_k = str(r34_tgt.get("billOfLadingNumber") or "").strip().upper()
            if bl_k:
                seen_new_bls.add(bl_k)
            auto_trusted_rows.append(row)

            vessel = str(((r34_tgt.get("transport") or {}).get("vesselName")) or "")
            brs = sorted(_detect_brands(raw_text, exclude_vessel=vessel))
            carrier_counts[brs[0] if brs else "NON_MAJOR_FWD"] += 1
            for g in r34_tgt.get("goodsItemDetails") or []:
                for p in g.get("numberAndTypeOfPackages") or []:
                    if p.get("typeCategory"):
                        pkg_counts[str(p["typeCategory"])] += 1
            for ctr in r34_tgt.get("containerInformation") or []:
                if ctr.get("sizeCategory"):
                    size_counts[str(ctr["sizeCategory"])] += 1

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(
        json.dumps(r, ensure_ascii=False, allow_nan=False) for r in auto_trusted_rows
    )
    out_jsonl.write_text((payload + "\n") if payload else "", encoding="utf-8")
    atomic_publish_json(
        quarantine_json,
        {"quarantined": quarantine_entries, "rejected": reject_entries},
    )
    report = {
        "createdAt": datetime.now(UTC).isoformat(),
        "elapsedSeconds": round(time.perf_counter() - t0, 2),
        "outJsonl": str(out_jsonl),
        "exportedRecords": len(auto_trusted_rows),
        "counts": dict(counts),
        "flagCounts": dict(flag_counts.most_common()),
        "carrierCounts": dict(carrier_counts.most_common(20)),
        "topPackageCategories": dict(pkg_counts.most_common(15)),
        "containerSizeCategories": dict(size_counts.most_common()),
    }
    atomic_publish_json(report_json, report)
    print(
        f"[Export R34 Trust Gate] examined={counts['examined']} | "
        f"AUTO_TRUST={counts['auto_trusted']} | QUARANTINE={counts['quarantined']} | "
        f"REJECT={counts['rejected']} | exported={len(auto_trusted_rows)} -> {out_jsonl}"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--work-dir", type=Path, required=True)
    p_plan.add_argument("--max-sources", type=int, default=500)
    p_plan.add_argument("--seed", type=int, default=34001001)
    p_plan.add_argument("--concurrency", type=int, default=32)
    p_plan.add_argument("--budget-usd", type=float, default=4.0)
    p_plan.add_argument("--port-suffix-prob", type=float, default=0.0)
    p_plan.add_argument("--icd-prefix-prob", type=float, default=0.0)
    p_plan.add_argument("--vessel-digit-prob", type=float, default=0.0)
    p_plan.add_argument(
        "--package-profile",
        choices=("holistic_real_parity", "real_parity", "val_err"),
        default="real_parity",
    )
    p_plan.add_argument(
        "--equipment-size-profile", choices=("real_parity", "uniform"), default="real_parity"
    )
    p_plan.add_argument(
        "--country-alias-profile",
        choices=("real_parity", "legacy_uniform"),
        default="real_parity",
    )
    p_plan.add_argument(
        "--source-profile",
        choices=("all_ready", "real_parity"),
        default="all_ready",
    )

    p_gen = sub.add_parser("generate")
    p_gen.add_argument("--work-dir", type=Path, required=True)

    p_w = sub.add_parser("wording")
    p_w.add_argument("--work-dir", type=Path, required=True)

    p_r = sub.add_parser("render")
    p_r.add_argument("--work-dir", type=Path, required=True)

    p_exp = sub.add_parser("export-r34")
    p_exp.add_argument("--native-dir", type=Path, action="append", required=True)
    p_exp.add_argument("--out-jsonl", type=Path, required=True)
    p_exp.add_argument("--quarantine-json", type=Path, required=True)
    p_exp.add_argument("--report-json", type=Path, required=True)
    p_exp.add_argument("--max-target-tokens", type=int, default=1700)
    p_exp.add_argument("--exclude-jsonl", type=Path, action="append", default=[])
    p_exp.add_argument(
        "--require-grounded-countries",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    args = parser.parse_args()
    if args.cmd == "plan":
        plan_wave(
            args.work_dir.resolve(),
            max_sources=args.max_sources,
            seed=args.seed,
            concurrency=args.concurrency,
            budget_usd=args.budget_usd,
            port_suffix_prob=args.port_suffix_prob,
            icd_prefix_prob=args.icd_prefix_prob,
            vessel_digit_prob=args.vessel_digit_prob,
            package_profile=args.package_profile,
            equipment_size_profile=args.equipment_size_profile,
            country_alias_profile=args.country_alias_profile,
            source_profile=args.source_profile,
        )
    elif args.cmd == "generate":
        asyncio.run(generate_wave(args.work_dir.resolve()))
    elif args.cmd == "wording":
        asyncio.run(wording_with_trust_gate(args.work_dir.resolve()))
    elif args.cmd == "render":
        asyncio.run(render_unjittered(args.work_dir.resolve()))
    elif args.cmd == "export-r34":
        export_r34_donors(
            [d.resolve() for d in args.native_dir],
            out_jsonl=args.out_jsonl.resolve(),
            quarantine_json=args.quarantine_json.resolve(),
            report_json=args.report_json.resolve(),
            max_target_tokens=args.max_target_tokens,
            exclude_jsonls=[p.resolve() for p in args.exclude_jsonl],
            require_grounded_countries=args.require_grounded_countries,
        )


if __name__ == "__main__":
    main()
