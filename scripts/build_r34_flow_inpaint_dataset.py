"""Production R34 Flow + Inpaint + FlowEdit Dataset Builder (`7,000` Docs / `5,500` Unique Layouts).

Generates a leak-free, 100% R34-schema-validated synthetic training shard
(`data/curated/mpci-bl-r34-paddle-spatial-v1/flow-inpaint-train.jsonl`) powered by our unified
best `trained-v4-inpaint` checkpoint pair (Stage 1 @ ep 1159, Stage 2b @ ep 127) and hardened
Dual-Topology Multi-Page Realizer:

  - Zero-double-jitter, 100% R34-labeled donor pool: joins clean unjittered `PRE_JITTER_B3`
    pages (`10,900` records) with R34-labeled targets (`bookingNumber`, `numberOfOriginals`,
    `serviceMode`) from `R34/synthetic-train.jsonl`, plus the `152` newly re-rendered `0_ctr`
    additions and all `600` `R34/real-train.jsonl` docs (strictly excluding `validation.jsonl`).
  - Optimal `stratified_ipf` hybrid template structure (`ESS ~ 3,432`, `8.7x` R34 baseline):
      * Track 1 (`3,000` docs = `3,000 x 1`, `macro_layout_dit_flow`):
        Fresh from-scratch `mask=0` multi-page Flow blueprints (1p/2p/3p/4p, balanced regimes).
      * Track 2 (`3,000` docs = `1,500 x 2` paired fills, `macro_layout_inpaint_flow`):
        Targeted inpainting (S2 pin lower / S1 pin upper / S3 local surgical + Stage 2b rider
        inpainting) seeded on all `190` uncompiled `real-train` templates plus rare unseen-to-R34
        `v4` silver/relaxed layouts (`0_ctr` breakbulk, `semi_ruled`/`open_text` boutique,
        `regional_liner`, `3plus_page`). Each redesigned layout gets 2 strictly donor-disjoint
        R34 content fills sharing `sourceDocumentId` for contrastive invariance & peak IPF ESS.
      * Track 3 (`1,000` docs = `1,000 x 1`, `macro_layout_flowedit_flow`):
        FlowEdit (`t_start=0.45`) structural neighborhoods around hard/rare real layout families
        (`0_ctr`, `5+_ctr` dense riders, wide-banner/open-text, `vesselImoNumber`/`forwardingAgent`
        parents, uncompiled multi-page real layouts).
  - Stratified rare-feature donor quotas aligned to all 13 `stratified_ipf.feature_floors`
    (`vesselImoNumber`, `party:forwardingAgent`, `containers:0`, `containers:5+`, `dangerousGoods`,
    `thermal_reefer`, `route:transshipmentPort`, `unsealed_container`, `ctrType:OPEN_TOP`,
    `masterBillOfLadingNumber`, `unit:pound`).
  - Strict fail-closed R34 Spatial-2D contract on every record:
      * `joinedRawText == serialize(pages, geometry="none")` (ZERO `|| cx,cy` coordinates!)
      * `joinedRawTextSha256 == sha256(joinedRawText)`
      * `build_paddle_character_layout(pages, max_pages=16)` + all box coords in `[0, 1]`
      * `BillOfLadingR34DirectTarget` canonical validation + 100% verbatim `bookingNumber`
        grounding + 100% Gate-0 grounding + 100% Gate-B forensic purity
      * Exact T5Gemma2 token-length bounds (`src <= 19,200`, `tgt <= 5,500`)
      * Strict zero-leakage against `validation.jsonl` (ID, donor, and layout cosine `< 0.88`).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import pickle
import random
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from document_ocr.hashing import sha256_bytes, sha256_file  # noqa: E402
from document_ocr.spatial_inputs.paddle import pages_from_record, serialize  # noqa: E402
from document_ocr.spatial_inputs.paddle_layout_jitter import PaddleLayoutJitterPolicy  # noqa: E402
from document_ocr.synthesis.direct_layout.hybrid_pool import (  # noqa: E402
    DonorTemplateEntry,
    HybridTemplatePool,
)
from document_ocr.synthesis.direct_layout.macro_layout.continuation_extractor import (  # noqa: E402
    extract_document_continuation_blueprints,
)
from document_ocr.synthesis.direct_layout.macro_layout.continuation_flow import (  # noqa: E402
    inpaint_continuation_blueprints,
    load_continuation_dit_checkpoint,
    sample_multipage_document_blueprints,
)
from document_ocr.synthesis.direct_layout.macro_layout.continuation_realizer import (  # noqa: E402
    ContinuationDistractorPool,
    realize_multipage_blueprint,
)
from document_ocr.synthesis.direct_layout.macro_layout.continuation_schema import (  # noqa: E402
    ContinuationPageBlueprint,
    PageSequencePrior,
)
from document_ocr.synthesis.direct_layout.macro_layout.extractor import (  # noqa: E402
    extract_macro_blueprint,
)
from document_ocr.synthesis.direct_layout.macro_layout.flow_model import (  # noqa: E402
    augment_around_blueprints,
    inpaint_dit_flow_blueprints,
    load_macro_dit_flow_checkpoint,
)
from document_ocr.synthesis.direct_layout.macro_layout.realizer import (  # noqa: E402
    RealizationConfig,
)
from document_ocr.synthesis.direct_layout.macro_layout.schema import (  # noqa: E402
    FINE_SLOT_NAMES,
    LayoutCondition,
    MacroLayoutBlueprint,
)
from document_ocr.synthesis.direct_layout.pretrain_validation import (  # noqa: E402
    run_forensic_purity_audit,
)
from document_ocr.synthesis.direct_layout.realism_audit import (  # noqa: E402
    extract_spatial_audit_features,
    run_gate1_discriminator_and_novelty,
)
from document_ocr.synthesis.direct_layout.visualizer import render_page_image  # noqa: E402
from document_ocr.synthesis.direct_layout.zone_mix import _detect_brands  # noqa: E402
from document_ocr.synthesis.trust_gate import audit_target_label_truth  # noqa: E402
from document_ocr.training.samplers import extract_ipf_features  # noqa: E402
from document_ocr.training.spatial_alignment import build_paddle_character_layout  # noqa: E402
from document_ocr.training.tasks import get_training_task  # noqa: E402

R34_DIR = _PROJECT_ROOT / "data/curated/mpci-bl-r34-paddle-spatial-v1"
PRE_JITTER_B3 = (
    _PROJECT_ROOT
    / "data/curated/staging/mpci-bl-r33-paddle-centroids-v1"
    / "pass-b3-realism-drifts/synthetic-train.jsonl"
)
FLOW_V4_DIR = _PROJECT_ROOT / "artifacts/macro-layout-flow-v4"
UNIFIED_INPAINT_DIR = FLOW_V4_DIR / "trained-v4-inpaint"
TOKENIZER_CANDIDATES: tuple[Path, ...] = (
    _PROJECT_ROOT
    / "artifacts/kie-training/pilot-v2-arm-d1-v4flow-matched1792-e5/final-adapter/tokenizer.json",
    Path.home()
    / ".cache/huggingface/hub/models--google--t5gemma-2-270m-270m"
    / "snapshots/7c38f16641f455ef0685b18431faf1b17722d5a1/tokenizer.json",
)
R34_TASK_NAME = "bill_of_lading_extraction_r34_reduced_direct"
MAX_SOURCE_TOKENS = 7500  # Anchored to real-train max (7,225) & synthetic-train max (7,403)
MAX_TARGET_TOKENS = 5500

# Named inpainting band masks for Track 2 (Stage 1 Page-0 + Stage 2b Continuation)
_S1_PIN_UPPER: tuple[str, ...] = (
    "shipper",
    "consignee",
    "notify",
    "vessel_voyage",
    "port_of_loading",
    "port_of_discharge",
    "place_of_receipt",
    "place_of_delivery",
    "pre_carriage",
)
_S2_PIN_LOWER: tuple[str, ...] = (
    "cargo_header",
    "cargo_body",
    "freight_terms",
    "declared_totals",
    "place_of_issue",
    "issue_sob_date",
    "signature_stamp",
)
_S3_PIN_LOCAL: tuple[str, ...] = tuple(
    s
    for s in FINE_SLOT_NAMES
    if s
    not in (
        "header_banner",
        "bl_number",
        "booking_export_ref",
        "delivery_agent",
        "place_of_issue",
        "issue_sob_date",
        "signature_stamp",
    )
)
_CONT_PIN_HEADER: tuple[str, ...] = (
    "header_banner_repeat",
    "page_num_indicator",
    "bl_number_repeat",
    "party_repeat_header",
    "vessel_route_repeat",
)

# Rare features routed via dedicated Donor-A (upper) or Donor-C (lower) sub-pools
UPPER_RARE_FEATURES: tuple[str, ...] = (
    "vesselImoNumber",
    "party:forwardingAgent",
    "route:transshipmentPort",
    "masterBillOfLadingNumber",
)
LOWER_RARE_FEATURES: tuple[str, ...] = (
    "dangerousGoods",
    "dg_flashPoint",
    "dg_subsidiary",
    "thermal_reefer",
    "unsealed_container",
    "ctrType:OPEN_TOP",
    "unit:pound",
)
LOWER_VAL_ERR_PACKAGE_CATS: tuple[str, ...] = (
    "PACKAGE_RACK",
    "PACKAGE_BAG",
    "PACKAGE_INTERMEDIATE_BULK_CONTAINER",
    "PACKAGE_DRUM_STEEL",
)
# Holistic maritime tail package categories + rare equipment strata for `--profile holistic_rlvr`.
LOWER_HOLISTIC_PACKAGE_CATS: tuple[str, ...] = (
    "PACKAGE_BAG",
    "PACKAGE_PIECE",
    "PACKAGE_ROLL",
    "PACKAGE_UNIT",
    "PACKAGE_CASE",
    "PACKAGE_BALE",
    "PACKAGE_REEL",
    "PACKAGE_CRATE",
    "PACKAGE_LOT",
    "PACKAGE_SET",
    "PACKAGE_INTERMEDIATE_BULK_CONTAINER",
    "PACKAGE_DRUM_STEEL",
    "PACKAGE_RACK",
    "PACKAGE_FLEXIBAG",
    "PACKAGE_FLEXITANK",
    "PACKAGE_COIL",
    "PACKAGE_DRUM_PLASTIC",
    "PACKAGE_DRUM_FIBRE",
    "PACKAGE_SACK",
    "PACKAGE_BLOCK",
    "PACKAGE_SLAB",
    "PACKAGE_PARCEL",
    "PACKAGE_BULK_LIQUID",
    "PACKAGE_BULK_SOLID_FINE_PARTICLES_POWDERS",
    "PACKAGE_BULK_SOLID_GRANULAR_PARTICLES_GRAINS",
    "PACKAGE_BAG_JUMBO",
    "PACKAGE_BAG_PAPER",
    "PACKAGE_BAG_PAPER_MULTI_WALL",
    "PACKAGE_BAG_PLASTIC",
    "PACKAGE_BAG_SUPER_BULK",
    "PACKAGE_BALE_NON_COMPRESSED",
    "PACKAGE_BIN",
    "PACKAGE_BOX_FIBREBOARD",
    "PACKAGE_BOX_WOODEN_NATURAL_WOOD_ORDINARY",
    "PACKAGE_OCTABIN",
    "PACKAGE_PALLET_WOODEN",
    "PACKAGE_SKID",
)
LOWER_HOLISTIC_EXTRA_FEATURES: tuple[str, ...] = (
    "eq:PLATFORM",
    "eq:PRESSURIZED_TANK",
    "ctr11plus",
)

# Global worker state initialized once per spawned worker process
_WORKER_STATE: dict[str, Any] = {}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _unwrap_target(rec: dict[str, Any]) -> dict[str, Any]:
    t = rec["target"]
    return dict(t["documentPatch"]) if "documentPatch" in t else dict(t)


def _resolve_tokenizer_path() -> Path:
    for cand in TOKENIZER_CANDIDATES:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "T5Gemma2 fast tokenizer.json not found in workspace or HF cache: "
        + ", ".join(str(p) for p in TOKENIZER_CANDIDATES)
    )


def _build_zero_double_jitter_r34_donor_records(
    *,
    r34_real: list[dict[str, Any]],
    r34_synth: list[dict[str, Any]],
    pre_jitter_b3_path: Path,
    excluded_ids: set[str],
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Splice clean unjittered PRE_JITTER_B3 pages onto R34-labeled targets (zero double-jitter!).

    Returns `(synth_by_template, real_records, clean_distractor_source_records)`.
    """
    r34_synth_by_id: dict[str, dict[str, Any]] = {}
    for rec in r34_synth:
        sid = str(rec.get("sourceDocumentId") or "")
        if rec["documentId"] in excluded_ids or sid in excluded_ids:
            continue
        r34_synth_by_id[str(rec["documentId"])] = rec

    matched_ids: set[str] = set()
    synth_by_tpl: dict[str, list[dict[str, Any]]] = {}
    clean_b3_reps: list[dict[str, Any]] = []
    seen_rep_tpls: set[str] = set()

    with pre_jitter_b3_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            b3_rec = json.loads(line)
            did = str(b3_rec.get("documentId") or "")
            r34_rec = r34_synth_by_id.get(did)
            if r34_rec is None:
                continue
            matched_ids.add(did)
            sid = str(r34_rec.get("sourceDocumentId") or b3_rec.get("sourceDocumentId") or "")
            # Combine clean pre-jitter pages + exact raw text with R34-labeled canonical target!
            merged = {
                "documentId": did,
                "sourceDocumentId": sid,
                "pages": b3_rec["pages"],
                "joinedRawText": b3_rec["joinedRawText"],
                "target": r34_rec["target"],
            }
            synth_by_tpl.setdefault(sid, []).append(merged)
            if sid not in seen_rep_tpls:
                seen_rep_tpls.add(sid)
                clean_b3_reps.append(merged)

    # Append the 152 newly re-rendered 0-container R34 additions (not present in PRE_JITTER_B3).
    n_extra_zero_ctr = 0
    for did, r34_rec in r34_synth_by_id.items():
        if did in matched_ids:
            continue
        sid = str(r34_rec.get("sourceDocumentId") or "")
        merged = {
            "documentId": did,
            "sourceDocumentId": sid,
            "pages": r34_rec["pages"],
            "joinedRawText": r34_rec["joinedRawText"],
            "target": r34_rec["target"],
        }
        synth_by_tpl.setdefault(sid, []).append(merged)
        n_extra_zero_ctr += 1

    safe_real = [r for r in r34_real if str(r.get("documentId") or "") not in excluded_ids]
    print(
        f"[Donor Pool] Spliced clean PRE_JITTER_B3 pages + R34 targets: "
        f"matched={len(matched_ids)}, extra_0ctr={n_extra_zero_ctr}, real={len(safe_real)}, "
        f"unique_synth_tpls={len(synth_by_tpl)}",
        flush=True,
    )
    return synth_by_tpl, safe_real, safe_real + clean_b3_reps


@dataclasses.dataclass(frozen=True, slots=True)
class _PoolView:
    """Zero-copy lightweight pool view exposing `.entries` without O(N^2) adjacency tables."""

    entries: tuple[DonorTemplateEntry, ...]


def _record_matches_feature(rec: dict[str, Any], feature_name: str) -> bool:
    target = _unwrap_target(rec)
    if feature_name.startswith("pkg:"):
        wanted = feature_name.removeprefix("pkg:")
        for goods in target.get("goodsItemDetails") or []:
            for pkg in goods.get("numberAndTypeOfPackages") or []:
                if str(pkg.get("typeCategory") or "") == wanted:
                    return True
        return False
    if feature_name.startswith("eq:"):
        wanted_eq = feature_name.removeprefix("eq:")
        for ctr in target.get("containerInformation") or []:
            if str(ctr.get("typeCategory") or "") == wanted_eq:
                return True
        return False
    if feature_name == "ctr11plus":
        return len(target.get("containerInformation") or []) >= 11
    return feature_name in extract_ipf_features(target)


def _build_subpool_view(
    base_entries: tuple[DonorTemplateEntry, ...],
    *,
    feature_name: str,
    side: str,
) -> _PoolView:
    """Create a shallow zero-copy sub-pool enforcing `feature_name` on Donor A or Donor C."""
    new_entries: list[DonorTemplateEntry] = []
    n_matching_tpls = 0
    for entry in base_entries:
        matched_recs = tuple(
            r for r in entry.records if _record_matches_feature(r, feature_name)
        )
        if side == "upper":
            if matched_recs and entry.upper_a_eligible:
                n_matching_tpls += 1
                new_entries.append(dataclasses.replace(entry, records=matched_recs))
            else:
                new_entries.append(
                    dataclasses.replace(
                        entry,
                        upper_a_eligible=False,
                        quad_a_eligible=False,
                        lower_c_eligible=True,
                    )
                )
        elif side == "lower":
            if matched_recs:
                n_matching_tpls += 1
                new_entries.append(
                    dataclasses.replace(entry, records=matched_recs, lower_c_eligible=True)
                )
            else:
                new_entries.append(dataclasses.replace(entry, lower_c_eligible=False))
        else:
            raise ValueError(f"Unsupported side={side!r}")
    if n_matching_tpls == 0:
        raise ValueError(f"No matching templates found for feature={feature_name!r} side={side!r}")
    return _PoolView(entries=tuple(new_entries))


def _sample_r34_balanced_conditions(
    n: int,
    *,
    seed: int,
    forced_container_bucket: str | None = None,
) -> list[LayoutCondition]:
    """Sample balanced real-world R34 conditions matching validation + rare-regime targets."""
    rng = random.Random(seed)
    out: list[LayoutCondition] = []
    for _ in range(n):
        tier = rng.choices(
            ("forwarder_hbl", "regional_liner", "major_liner"), weights=(0.38, 0.22, 0.40), k=1
        )[0]
        pb = rng.choices(("1_page", "2_page", "3plus_page"), weights=(0.32, 0.45, 0.23), k=1)[0]
        if forced_container_bucket is not None:
            cb = forced_container_bucket
        elif pb == "3plus_page":
            cb = rng.choices(
                ("0_ctr", "1_ctr", "2_4_ctr", "5plus_ctr"), weights=(0.05, 0.38, 0.35, 0.22), k=1
            )[0]
        else:
            cb = rng.choices(
                ("0_ctr", "1_ctr", "2_4_ctr", "5plus_ctr"), weights=(0.09, 0.48, 0.32, 0.11), k=1
            )[0]
        neg = rng.choices(("non_negotiable", "negotiable"), weights=(0.87, 0.13), k=1)[0]
        corr = rng.choices(("egypt_acid", "other"), weights=(0.65, 0.35), k=1)[0]
        fs = rng.choices(
            ("ruled_grid", "semi_ruled", "open_text"), weights=(0.76, 0.17, 0.07), k=1
        )[0]
        out.append(
            LayoutCondition(
                carrier_tier=tier,  # type: ignore[arg-type]
                page_bucket=pb,  # type: ignore[arg-type]
                container_bucket=cb,  # type: ignore[arg-type]
                negotiability=neg,  # type: ignore[arg-type]
                corridor=corr,  # type: ignore[arg-type]
                form_style=fs,  # type: ignore[arg-type]
            )
        )
    return out


def _init_worker(pkl_path: str) -> None:
    with open(pkl_path, "rb") as fh:
        payload = pickle.load(fh)
    base_entries: tuple[DonorTemplateEntry, ...] = payload["base_entries"]
    active_subpool_specs: list[tuple[str, str, str]] = payload["active_subpool_specs"]
    subpools: dict[str, _PoolView] = {"general": _PoolView(entries=base_entries)}
    for sp_key, feat, side in active_subpool_specs:
        subpools[sp_key] = _build_subpool_view(base_entries, feature_name=feat, side=side)
    _WORKER_STATE.clear()
    _WORKER_STATE["subpools"] = subpools
    _WORKER_STATE["distractor_pool"] = payload["distractor_pool"]
    _WORKER_STATE["val_fps"] = payload["val_fps"]
    _WORKER_STATE["task"] = get_training_task(R34_TASK_NAME)
    _WORKER_STATE["tokenizer"] = Tokenizer.from_file(payload["tokenizer_path"])
    _WORKER_STATE["max_target_tokens"] = int(payload.get("max_target_tokens", MAX_TARGET_TOKENS))
    _WORKER_STATE["max_total_chars"] = int(payload.get("max_total_chars", 36000))
    _WORKER_STATE["allow_quadrant_split"] = bool(payload.get("allow_quadrant_split", True))
    _WORKER_STATE["require_grounded_countries"] = bool(
        payload.get("require_grounded_countries", False)
    )
    _WORKER_STATE["max_donor_uses"] = payload.get("max_donor_uses")
    _WORKER_STATE["max_single_record_donor_uses"] = payload.get("max_single_record_donor_uses")


def _finalize_r34_record(
    rec: dict[str, Any],
    *,
    doc_id: str,
    source_doc_id: str,
    task: Any,
    tokenizer: Tokenizer,
    val_fps: np.ndarray,
    max_target_tokens: int = MAX_TARGET_TOKENS,
) -> dict[str, Any] | None:
    """Validate and finalize one realized record to exact R34 Spatial-2D contract."""
    try:
        canonical = task.canonicalize(rec["target"])
    except Exception:
        return None

    # Verbatim bookingNumber check (matches R34 100.0% verbatim booking grounding contract!)
    raw_text = str(rec.get("joinedRawText") or "")
    bk = canonical.get("bookingNumber")
    if isinstance(bk, str) and bk.strip():
        if bk.strip().lower() not in raw_text.lower():
            return None

    # Exact Paddle pages <-> joinedRawText <-> spatial character layout contract (ZERO coords in text!)
    try:
        pages_obj = pages_from_record(rec)
        if serialize(pages_obj, geometry="none") != raw_text:
            return None
        if " || " in raw_text:
            return None
        built_raw, spans = build_paddle_character_layout(pages_obj, max_pages=16)
        if built_raw != raw_text:
            return None
        for sp in spans:
            if sp.kind == "region" and not (
                0.0 <= sp.x1 <= sp.x2 <= 1.0 and 0.0 <= sp.y1 <= sp.y2 <= 1.0
            ):
                return None
    except Exception:
        return None

    # Exact T5Gemma2 token-length bounds (`source_overflow: error` compliance!)
    src_len = len(tokenizer.encode(raw_text).ids)
    tgt_json = task.serialize_target(canonical, pretty=False)
    tgt_len = len(tokenizer.encode(tgt_json).ids)
    if src_len + 8 > MAX_SOURCE_TOKENS or tgt_len + 8 > max_target_tokens:
        return None

    # Zero-leakage layout novelty check against R34 validation.jsonl (`60` docs)!
    _, fp = extract_spatial_audit_features(rec)
    fp_n = fp / max(float(np.linalg.norm(fp)), 1e-8)
    if val_fps.shape[0] > 0:
        max_cos = float(np.max(val_fps @ fp_n))
        if max_cos >= 0.88:
            return None

    return {
        "documentId": doc_id,
        "sourceDocumentId": source_doc_id,
        "generator": rec["generator"],
        "generatorMode": rec["generatorMode"],
        "upperTopology": rec["upperTopology"],
        "macroBlueprintId": rec["macroBlueprintId"],
        "donorIds": list(rec.get("donorIds") or []),
        "donorRecordIds": list(rec.get("donorRecordIds") or []),
        "continuationArchetypes": list(rec.get("continuationArchetypes") or []),
        "insertedDistractorIds": list(rec.get("insertedDistractorIds") or []),
        "pages": rec["pages"],
        "joinedRawText": raw_text,
        "joinedRawTextSha256": hashlib.sha256(raw_text.encode("utf-8")).hexdigest(),
        "target": canonical,
        "ocrNoise": rec.get("ocrNoise"),
        "layoutJitter": rec.get("layoutJitter"),
    }


def _worker_realize_chunk(task_item: dict[str, Any]) -> list[dict[str, Any]]:
    """Worker entrypoint realizing a batch of single (`K=1`) or paired (`K=2`) blueprints."""
    subpools: dict[str, HybridTemplatePool] = _WORKER_STATE["subpools"]
    distractor_pool: ContinuationDistractorPool = _WORKER_STATE["distractor_pool"]
    val_fps: np.ndarray = _WORKER_STATE["val_fps"]
    r34_task = _WORKER_STATE["task"]
    tokenizer: Tokenizer = _WORKER_STATE["tokenizer"]
    max_target_tokens: int = int(_WORKER_STATE.get("max_target_tokens", MAX_TARGET_TOKENS))
    max_total_chars: int = int(_WORKER_STATE.get("max_total_chars", 36000))
    allow_quadrant_split: bool = bool(_WORKER_STATE.get("allow_quadrant_split", True))
    require_grounded_countries: bool = bool(
        _WORKER_STATE.get("require_grounded_countries", False)
    )

    track: str = task_item["track"]
    subpool_key: str = task_item["subpool_key"]
    paired: bool = bool(task_item["paired"])
    target_n: int = int(task_item["target_n"])
    seed: int = int(task_item["seed"])
    items: list[tuple[MacroLayoutBlueprint, list[ContinuationPageBlueprint], str]] = task_item[
        "items"
    ]

    pool = subpools[subpool_key]
    rng = random.Random(seed)
    jitter = PaddleLayoutJitterPolicy(
        max_angle_deg=0.3,
        max_translation_frac=0.045,
        scale_x_min=0.92,
        scale_x_max=1.05,
        scale_y_min=0.92,
        scale_y_max=1.05,
        micro_jitter_frac=0.0005,
        zero_angle_prob=0.4,
        seed=seed + 17,
    )
    # Soft per-worker caps keep donor distribution maximally spread across templates & records.
    cfg_max_donor_uses: int | None = _WORKER_STATE.get("max_donor_uses")
    cfg_max_single_uses: int | None = _WORKER_STATE.get("max_single_record_donor_uses")
    if subpool_key == "general":
        real_cfg = RealizationConfig(
            max_donor_uses=cfg_max_donor_uses if cfg_max_donor_uses is not None else 64,
            max_single_record_donor_uses=(
                cfg_max_single_uses if cfg_max_single_uses is not None else 6
            ),
            allow_quadrant_split=allow_quadrant_split,
            require_grounded_countries=require_grounded_countries,
        )
    else:
        real_cfg = RealizationConfig(
            max_donor_uses=(
                max(cfg_max_donor_uses * 2, 12) if cfg_max_donor_uses is not None else 120
            ),
            max_single_record_donor_uses=(
                max(cfg_max_single_uses * 2, 4) if cfg_max_single_uses is not None else 10
            ),
            allow_quadrant_split=allow_quadrant_split,
            require_grounded_countries=require_grounded_countries,
        )
    donor_uses: dict[str, int] = {}
    used_records: set[str] = set()
    dist_uses: dict[str, int] = {}

    results: list[dict[str, Any]] = []
    pair_idx = 0
    for bp_idx, (p0_bp, cont_bps, id_tag) in enumerate(items):
        if len(results) >= target_n:
            break

        # For upper rare-feature sub-pools: `masterBillOfLadingNumber` comes from Donor B (which
        # equals Donor A under `unified_upper`), and `imo`/`forwardingAgent`/`transshipmentPort`
        # frequently sit in upper_right (unlocked cleanly under `unified_upper`).
        eff_p0 = p0_bp
        if subpool_key == "upper:masterBillOfLadingNumber":
            eff_p0 = p0_bp.model_copy(update={"upper_topology": "unified_upper"})
        elif subpool_key in (
            "upper:vesselImoNumber",
            "upper:party:forwardingAgent",
            "upper:route:transshipmentPort",
        ):
            if rng.random() < 0.85:
                eff_p0 = p0_bp.model_copy(update={"upper_topology": "unified_upper"})

        # realize_macro_blueprint already attempts up to 32 donor draws per blueprint.
        max_attempts = 2 if subpool_key != "general" else 1
        if not paired:
            fin = None
            for att_i in range(max_attempts):
                raw = realize_multipage_blueprint(
                    eff_p0,
                    cont_bps,
                    pool,
                    rng=rng,
                    distractor_pool=distractor_pool,
                    sample_id=f"{id_tag}_{bp_idx:05d}_a{att_i}",
                    config=real_cfg,
                    jitter_policy=jitter,
                    donor_uses=donor_uses,
                    used_record_ids=used_records,
                    distractor_uses=dist_uses,
                    max_distractor_uses=40,
                    max_total_chars=max_total_chars,
                )
                if raw is None:
                    continue
                doc_id = f"r34_{track}_{id_tag}_{len(results):05d}"
                src_id = f"{raw['generator']}_{eff_p0.blueprint_id}"
                cand = _finalize_r34_record(
                    raw,
                    doc_id=doc_id,
                    source_doc_id=src_id,
                    task=r34_task,
                    tokenizer=tokenizer,
                    val_fps=val_fps,
                    max_target_tokens=max_target_tokens,
                )
                if cand is not None:
                    fin = cand
                    break
            if fin is None:
                continue
            results.append(fin)
            for did in set(fin["donorIds"]):
                donor_uses[did] = donor_uses.get(did, 0) + 1
            for rid in fin["donorRecordIds"]:
                used_records.add(rid)
            for dist_id in set(fin["insertedDistractorIds"]):
                dist_uses[dist_id] = dist_uses.get(dist_id, 0) + 1
        else:
            if len(results) + 2 > target_n:
                break
            fin_a = None
            src_id = ""
            for att_a in range(max_attempts):
                raw_a = realize_multipage_blueprint(
                    eff_p0,
                    cont_bps,
                    pool,
                    rng=rng,
                    distractor_pool=distractor_pool,
                    sample_id=f"{id_tag}_{bp_idx:05d}_a{att_a}",
                    config=real_cfg,
                    jitter_policy=jitter,
                    donor_uses=donor_uses,
                    used_record_ids=used_records,
                    distractor_uses=dist_uses,
                    max_distractor_uses=40,
                    max_total_chars=max_total_chars,
                )
                if raw_a is None:
                    continue
                src_id = f"{raw_a['generator']}_{eff_p0.blueprint_id}"
                cand_a = _finalize_r34_record(
                    raw_a,
                    doc_id=f"r34_{track}_{id_tag}_{pair_idx:05d}_a",
                    source_doc_id=src_id,
                    task=r34_task,
                    tokenizer=tokenizer,
                    val_fps=val_fps,
                    max_target_tokens=max_target_tokens,
                )
                if cand_a is not None:
                    fin_a = cand_a
                    break
            if fin_a is None:
                continue

            # Realize Fill B on the EXACT same redesigned blueprint with strictly disjoint donor records!
            rec_a_records = set(fin_a["donorRecordIds"])
            local_used = set(used_records) | rec_a_records
            local_donor_uses = dict(donor_uses)
            for did in set(fin_a["donorIds"]):
                local_donor_uses[did] = local_donor_uses.get(did, 0) + 4  # Strongly prefer fresh templates!

            fin_b = None
            for attempt_b in range(3):
                raw_b = realize_multipage_blueprint(
                    eff_p0,
                    cont_bps,
                    pool,
                    rng=rng,
                    distractor_pool=distractor_pool,
                    sample_id=f"{id_tag}_{bp_idx:05d}_b{attempt_b}",
                    config=real_cfg,
                    jitter_policy=jitter,
                    donor_uses=local_donor_uses,
                    used_record_ids=local_used,
                    distractor_uses=dist_uses,
                    max_distractor_uses=40,
                    max_total_chars=max_total_chars,
                )
                if raw_b is None:
                    continue
                if set(raw_b.get("donorRecordIds") or []) & rec_a_records:
                    continue
                cand_b = _finalize_r34_record(
                    raw_b,
                    doc_id=f"r34_{track}_{id_tag}_{pair_idx:05d}_b",
                    source_doc_id=src_id,
                    task=r34_task,
                    tokenizer=tokenizer,
                    val_fps=val_fps,
                    max_target_tokens=max_target_tokens,
                )
                if cand_b is not None:
                    fin_b = cand_b
                    break
            if fin_b is None:
                continue
            results.append(fin_a)
            results.append(fin_b)
            pair_idx += 1
            for fin in (fin_a, fin_b):
                for did in set(fin["donorIds"]):
                    donor_uses[did] = donor_uses.get(did, 0) + 1
                for rid in fin["donorRecordIds"]:
                    used_records.add(rid)
                for dist_id in set(fin["insertedDistractorIds"]):
                    dist_uses[dist_id] = dist_uses.get(dist_id, 0) + 1

    return results


def _backfill_joined_sha256(path: Path) -> tuple[str, int, int]:
    """Atomically backfill missing `joinedRawTextSha256` without altering any existing field."""
    records = _load_jsonl(path)
    added = 0
    for rec in records:
        raw = str(rec.get("joinedRawText") or "")
        expected = hashlib.sha256(raw.encode("utf-8")).hexdigest()
        if rec.get("joinedRawTextSha256") != expected:
            rec["joinedRawTextSha256"] = expected
            added += 1
    if added > 0:
        payload = (
            "\n".join(json.dumps(r, ensure_ascii=False, allow_nan=False) for r in records) + "\n"
        ).encode("utf-8")
        _atomic_write_bytes(path, payload)
    return sha256_file(path), len(records), added


def _render_visual_spotcheck(
    records: list[dict[str, Any]],
    out_dir: Path,
) -> list[str]:
    """Render diverse realized R34 samples across all 3 tracks (incl. paired K=2 contrast)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    by_gen: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_gen.setdefault(str(r["generator"]), []).append(r)

    # 1. Track 1 (from-scratch): 1p, 2p cargo, 3p mid-legal, 0-ctr breakbulk, IMO
    t1 = by_gen.get("macro_layout_dit_flow", [])
    picks_t1: dict[str, dict[str, Any]] = {}
    for r in t1:
        pgs = r["pages"]
        archs = r.get("continuationArchetypes") or []
        t = r["target"]
        nc = len(t.get("containerInformation") or [])
        has_imo = bool((t.get("transport") or {}).get("vesselImoNumber"))
        has_bk = bool(t.get("bookingNumber"))
        if "t1_1p_booking" not in picks_t1 and len(pgs) == 1 and nc >= 1 and has_bk:
            picks_t1["t1_1p_booking"] = r
        elif "t1_0ctr_breakbulk" not in picks_t1 and nc == 0:
            picks_t1["t1_0ctr_breakbulk"] = r
        elif "t1_imo_doc" not in picks_t1 and has_imo:
            picks_t1["t1_imo_doc"] = r
        elif "t1_2p_cargo" not in picks_t1 and len(pgs) == 2 and archs and archs[0] != "legal_terms":
            picks_t1["t1_2p_cargo"] = r
        elif "t1_3p_midlegal" not in picks_t1 and len(pgs) == 3 and "legal_terms" in archs[:-1]:
            picks_t1["t1_3p_midlegal"] = r

    for label, doc in picks_t1.items():
        for pi in range(min(len(doc["pages"]), 2 if label != "t1_3p_midlegal" else 3)):
            im = render_page_image(
                doc,
                page_index=pi,
                canvas_width=880,
                header_title=f"{label} | {doc['documentId']} | bk={doc['target'].get('bookingNumber')} | orig={doc['target'].get('numberOfOriginals')} | p{pi+1}/{len(doc['pages'])}",
            )
            p = out_dir / f"{label}_p{pi}.png"
            im.save(p)
            saved.append(str(p))

    # 2. Track 2 (paired K=2 inpaint): render BOTH Fill A and Fill B of the SAME redesigned blueprint!
    t2 = by_gen.get("macro_layout_inpaint_flow", [])
    pairs: dict[str, list[dict[str, Any]]] = {}
    for r in t2:
        pairs.setdefault(r["sourceDocumentId"], []).append(r)
    n_pair_rendered = 0
    for src_id, pair_docs in pairs.items():
        if len(pair_docs) != 2:
            continue
        for idx, tag in enumerate(("fillA", "fillB")):
            d = pair_docs[idx]
            im = render_page_image(
                d,
                page_index=0,
                canvas_width=860,
                header_title=f"t2_pair{n_pair_rendered+1}_{tag} | tpl={src_id[-18:]} | bk={d['target'].get('bookingNumber')} | svc={d['target'].get('serviceMode')}",
            )
            p = out_dir / f"t2_pair{n_pair_rendered+1}_{tag}_p0.png"
            im.save(p)
            saved.append(str(p))
        n_pair_rendered += 1
        if n_pair_rendered >= 2:
            break

    # 3. Track 3 (FlowEdit): 2 diverse rare-feature docs
    t3 = by_gen.get("macro_layout_flowedit_flow", [])
    for idx, d in enumerate(t3[:2]):
        im = render_page_image(
            d,
            page_index=0,
            canvas_width=880,
            header_title=f"t3_flowedit_{idx+1} | {d['documentId']} | bk={d['target'].get('bookingNumber')} | p1/{len(d['pages'])}",
        )
        p = out_dir / f"t3_flowedit_{idx+1}_p0.png"
        im.save(p)
        saved.append(str(p))

    return saved


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build leak-free 7,000-doc R34 Flow+Inpaint+FlowEdit dataset shard."
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=34500)
    parser.add_argument("--track1-target", type=int, default=3000)
    parser.add_argument("--track2-pairs", type=int, default=1500)
    parser.add_argument("--track3-target", type=int, default=1000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--out-jsonl",
        default=str(R34_DIR / "flow-inpaint-train.jsonl"),
    )
    parser.add_argument(
        "--report-json",
        default=str(R34_DIR / "flow-inpaint-build-report.json"),
    )
    parser.add_argument(
        "--render-dir",
        default=str(
            Path(
                "C:/Users/David/.gemini/antigravity/brain/"
                "57a01362-72e2-4a5c-9010-f553fe9b17a0/renders/r34_production_spotcheck"
            )
        ),
    )
    parser.add_argument(
        "--backfill-sha256",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--blueprint-cache",
        default=None,
        help="Optional path to cache generated 3-track blueprints so realization can resume fast.",
    )
    parser.add_argument(
        "--include-real-donors",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include real-train docs as donor templates (default False: 100%% synthetic-only donors).",
    )
    parser.add_argument(
        "--donor-jsonl",
        default=None,
        help="Optional custom unjittered R34 donor JSONL (e.g., fresh unseen RLVR donors).",
    )
    parser.add_argument(
        "--max-target-tokens",
        type=int,
        default=MAX_TARGET_TOKENS,
        help="Maximum target token count including margin (use 1700 for GRPO max_new_tokens=1800).",
    )
    parser.add_argument(
        "--extra-exclude-sha-jsonl",
        action="append",
        default=[],
        help="Optional additional JSONL split(s) whose joinedRawTextSha256 must be strictly excluded.",
    )
    parser.add_argument(
        "--include-val-err-pkg-quotas",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Route explicit lower sub-pool quotas for val-error packageCategory strata.",
    )
    parser.add_argument(
        "--profile",
        choices=("sft_rare_floors", "rlvr_real_parity", "holistic_rlvr"),
        default="sft_rare_floors",
        help=(
            "'sft_rare_floors' uses SFT rare-feature oversampling; 'rlvr_real_parity' enforces "
            "unified_upper, <=12k chars, grounded countries, and real-matched container/DA/DG rates; "
            "'holistic_rlvr' adds full 48-package tail, PLATFORM/TANK/11+ctr/4+p coverage, <=22k chars."
        ),
    )
    parser.add_argument(
        "--max-total-chars",
        type=int,
        default=None,
        help="Maximum joinedRawText length per doc (default: 36000 SFT, 12000 rlvr_real_parity).",
    )
    parser.add_argument(
        "--allow-quadrant-split",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Allow 3-donor quadrant_split (default: True SFT, False rlvr_real_parity).",
    )
    parser.add_argument(
        "--require-grounded-countries",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Require verbatim or standard-alias OCR grounding for every target `.country` field.",
    )
    parser.add_argument(
        "--max-da-rate",
        type=float,
        default=None,
        help="Optional post-realization cap on deliveryAgent prevalence (e.g. 0.52 for real parity).",
    )
    parser.add_argument(
        "--max-dg-rate",
        type=float,
        default=None,
        help="Optional post-realization cap on dangerousGoods prevalence (e.g. 0.03 for real parity).",
    )
    parser.add_argument(
        "--max-donor-uses",
        type=int,
        default=None,
        help="Per-worker donor template reuse cap for general chunks (default: 64 SFT, 6 rlvr_real_parity).",
    )
    parser.add_argument(
        "--max-single-record-donor-uses",
        type=int,
        default=None,
        help="Per-worker single-record donor cap for general chunks (default: 6 SFT, 2 rlvr_real_parity).",
    )
    args = parser.parse_args()
    is_holistic_rlvr = args.profile == "holistic_rlvr"
    is_rlvr_parity = args.profile in ("rlvr_real_parity", "holistic_rlvr")
    if args.max_total_chars is None:
        args.max_total_chars = (
            22000 if is_holistic_rlvr else (12000 if is_rlvr_parity else 36000)
        )
    if args.allow_quadrant_split is None:
        args.allow_quadrant_split = not is_rlvr_parity
    if args.require_grounded_countries is None:
        args.require_grounded_countries = is_rlvr_parity
    if args.max_da_rate is None and is_rlvr_parity:
        args.max_da_rate = 0.50
    if args.max_dg_rate is None and is_rlvr_parity:
        args.max_dg_rate = 0.035 if is_holistic_rlvr else 0.03
    if args.max_donor_uses is None and is_rlvr_parity:
        args.max_donor_uses = 14 if is_holistic_rlvr else 6
    if args.max_single_record_donor_uses is None and is_rlvr_parity:
        args.max_single_record_donor_uses = 3 if is_holistic_rlvr else 2
    if is_rlvr_parity:
        args.include_val_err_pkg_quotas = True

    t_global = time.perf_counter()
    tok_path = _resolve_tokenizer_path()
    print(
        f"[R34 Build] profile={args.profile} | max_chars={args.max_total_chars} | "
        f"quadrant_split={args.allow_quadrant_split} | grounded_countries={args.require_grounded_countries} | "
        f"max_da={args.max_da_rate} | max_dg={args.max_dg_rate} | workers={args.workers} | device={args.device}",
        flush=True,
    )

    # 1. Backfill missing joinedRawTextSha256 on real-train.jsonl & validation.jsonl (fixes Spatial-2D loader!)
    backfill_info: dict[str, Any] = {}
    if args.backfill_sha256:
        for fn in ("real-train.jsonl", "validation.jsonl"):
            sha, cnt, added = _backfill_joined_sha256(R34_DIR / fn)
            backfill_info[fn] = {"sha256": sha, "records": cnt, "hashes_added": added}
            print(f"[SHA Backfill] {fn}: records={cnt}, hashes_added={added}, sha256={sha}", flush=True)

    # 2. Load R34 splits & assemble zero-double-jitter R34 donor pool (strictly excluding validation.jsonl!)
    r34_val = _load_jsonl(R34_DIR / "validation.jsonl")
    r34_real = _load_jsonl(R34_DIR / "real-train.jsonl")
    r34_synth = _load_jsonl(R34_DIR / "synthetic-train.jsonl")
    excluded_ids = {str(r["documentId"]) for r in r34_val}

    val_fps = np.vstack([extract_spatial_audit_features(r)[1] for r in r34_val])
    val_fps = val_fps / np.maximum(np.linalg.norm(val_fps, axis=1, keepdims=True), 1e-8)

    excluded_shas: set[str] = set()
    for ex_path_str in args.extra_exclude_sha_jsonl:
        ex_path = Path(ex_path_str)
        if not ex_path.is_file():
            raise FileNotFoundError(f"Missing --extra-exclude-sha-jsonl: {ex_path}")
        for r in _load_jsonl(ex_path):
            sha_v = str(r.get("joinedRawTextSha256") or "")
            if sha_v:
                excluded_shas.add(sha_v)

    if args.donor_jsonl:
        custom_donors = _load_jsonl(Path(args.donor_jsonl))
        synth_by_tpl: dict[str, list[dict[str, Any]]] = {}
        custom_reps: list[dict[str, Any]] = []
        seen_c_tpls: set[str] = set()
        for r in custom_donors:
            sid = str(r.get("sourceDocumentId") or "")
            if str(r.get("documentId") or "") in excluded_ids or sid in excluded_ids:
                continue
            synth_by_tpl.setdefault(sid, []).append(r)
            if sid not in seen_c_tpls:
                seen_c_tpls.add(sid)
                custom_reps.append(r)
        safe_real = [r for r in r34_real if str(r.get("documentId") or "") not in excluded_ids]
        distractor_src = custom_reps
        print(
            f"[Donor Pool] Loaded {sum(len(v) for v in synth_by_tpl.values())} fresh custom donors "
            f"across {len(synth_by_tpl)} templates from {args.donor_jsonl}",
            flush=True,
        )
    else:
        synth_by_tpl, safe_real, distractor_src = _build_zero_double_jitter_r34_donor_records(
            r34_real=r34_real,
            r34_synth=r34_synth,
            pre_jitter_b3_path=PRE_JITTER_B3,
            excluded_ids=excluded_ids,
        )
    t_pool = time.perf_counter()
    capped_synth_by_tpl = {tid: recs[:64] for tid, recs in synth_by_tpl.items()}
    base_pool = HybridTemplatePool.from_records(
        synthetic_by_template=capped_synth_by_tpl,
        real_oneshot_records=safe_real if args.include_real_donors else (),
    )
    distractor_candidates = (
        distractor_src
        if args.include_real_donors or bool(args.donor_jsonl)
        else [r for r in distractor_src if str(r.get("documentId") or "") not in {str(x.get("documentId") or "") for x in safe_real}]
    )
    distractor_pool = ContinuationDistractorPool.from_records(
        distractor_candidates, deduplicate_text=True, max_box_height_norm=0.045
    )
    print(
        f"[Donor Pool] Indexed {len(base_pool.entries)} templates "
        f"(upper_a={sum(1 for e in base_pool.entries if e.upper_a_eligible)}, "
        f"quad_a={sum(1 for e in base_pool.entries if e.quad_a_eligible)}) + "
        f"{len(distractor_pool)} distractors in {time.perf_counter() - t_pool:.1f}s",
        flush=True,
    )

    # Validate specialized rare-feature (+ holistic/val-err packageCategory) sub-pools
    requested_specs: list[tuple[str, str, str]] = [
        *[(f"upper:{feat}", feat, "upper") for feat in UPPER_RARE_FEATURES],
        *[(f"lower:{feat}", feat, "lower") for feat in LOWER_RARE_FEATURES],
    ]
    if is_holistic_rlvr:
        for feat in LOWER_HOLISTIC_EXTRA_FEATURES:
            requested_specs.append((f"lower:{feat}", feat, "lower"))
        for cat in LOWER_HOLISTIC_PACKAGE_CATS:
            requested_specs.append((f"lower:pkg:{cat}", f"pkg:{cat}", "lower"))
    elif args.include_val_err_pkg_quotas:
        for cat in LOWER_VAL_ERR_PACKAGE_CATS:
            requested_specs.append((f"lower:pkg:{cat}", f"pkg:{cat}", "lower"))

    active_subpool_specs: list[tuple[str, str, str]] = []
    skipped_subpools: list[str] = []
    for sp_key, feat, side in requested_specs:
        try:
            _build_subpool_view(base_pool.entries, feature_name=feat, side=side)
            active_subpool_specs.append((sp_key, feat, side))
        except ValueError:
            if (
                not args.donor_jsonl
                and not sp_key.startswith("lower:pkg:")
                and not is_holistic_rlvr
            ):
                raise
            skipped_subpools.append(sp_key)
    active_subpool_keys = {"general", *(sp_key for sp_key, _, _ in active_subpool_specs)}
    print(
        f"[Sub-Pools] Validated {len(active_subpool_keys)} active sub-pools"
        + (f" (skipped empty on custom donor pool: {skipped_subpools})" if skipped_subpools else "."),
        flush=True,
    )

    # 3. Load unified best trained-v4-inpaint checkpoints (Stage 1 ep 1159, Stage 2b ep 127)
    p0_model = load_macro_dit_flow_checkpoint(
        UNIFIED_INPAINT_DIR / "stage1-page0-dit/macro_layout_dit_flow.pt", device=args.device
    )
    cont_model = load_continuation_dit_checkpoint(
        UNIFIED_INPAINT_DIR / "stage2-continuation-dit/continuation_page_dit_flow.pt",
        device=args.device,
    )
    seq_prior = PageSequencePrior.load_json(FLOW_V4_DIR / "page-sequence-prior-v4.json")
    all_v4_p0_bps = [
        MacroLayoutBlueprint.model_validate_json(line)
        for line in (FLOW_V4_DIR / "page0-blueprints-v4.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    # Strict zero-leakage filter on blueprint pool too
    v4_p0_safe = [bp for bp in all_v4_p0_bps if bp.source_document_id not in excluded_ids]
    print(
        f"[Unified Models] Loaded trained-v4-inpaint (ep 1159 / ep 127) | safe v4 blueprints={len(v4_p0_safe)}",
        flush=True,
    )

    # 4. Curate high-value real layout seed pools for Track 2 (Inpainting) & Track 3 (FlowEdit)
    compiled_parents = {str(r.get("sourceDocumentId") or "") for r in r34_synth}
    uncompiled_real = [r for r in safe_real if str(r["documentId"]) not in compiled_parents]
    uncompiled_p0_bps = [extract_macro_blueprint(r, label_source="gold_real") for r in uncompiled_real]
    uncompiled_cont_map: dict[str, list[ContinuationPageBlueprint]] = {}
    for rec, bp in zip(uncompiled_real, uncompiled_p0_bps, strict=True):
        if len(rec.get("pages") or []) >= 2:
            uncompiled_cont_map[bp.source_document_id] = extract_document_continuation_blueprints(
                rec, bp, label_source="gold_real"
            )

    # Unseen-to-R34 silver/relaxed/LLM real layouts (never in real-train or synthetic-train!)
    real_train_ids = {str(r["documentId"]) for r in safe_real}
    unseen_v4_bps = [bp for bp in v4_p0_safe if bp.source_document_id not in real_train_ids]
    rare_0ctr_bps = [bp for bp in v4_p0_safe if bp.condition.container_bucket == "0_ctr"]
    rare_boutique_bps = [
        bp for bp in v4_p0_safe if bp.condition.form_style in ("semi_ruled", "open_text")
    ]
    rare_regional_bps = [
        bp for bp in v4_p0_safe if bp.condition.carrier_tier == "regional_liner"
    ]
    rare_3p_bps = [bp for bp in unseen_v4_bps if bp.condition.page_bucket == "3plus_page"]
    rare_5ctr_bps = [bp for bp in v4_p0_safe if bp.condition.container_bucket == "5plus_ctr"]
    rare_fwd_bps = [bp for bp in unseen_v4_bps if bp.condition.carrier_tier == "forwarder_hbl"]

    # Real-train parents carrying rare fields (IMO, forwardingAgent, dg, thermal, 0_ctr) for FlowEdit
    rare_real_train_bps = [
        extract_macro_blueprint(r, label_source="gold_real")
        for r in safe_real
        if bool(
            extract_ipf_features(_unwrap_target(r))
            & {
                "vesselImoNumber",
                "party:forwardingAgent",
                "containers:0",
                "containers:5+",
                "dangerousGoods",
                "thermal_reefer",
                "route:transshipmentPort",
            }
        )
    ]
    print(
        f"[Seed Curation] uncompiled_real={len(uncompiled_p0_bps)} | unseen_v4={len(unseen_v4_bps)} | "
        f"0_ctr={len(rare_0ctr_bps)} | boutique={len(rare_boutique_bps)} | regional={len(rare_regional_bps)} | "
        f"unseen_3p={len(rare_3p_bps)} | 5+_ctr={len(rare_5ctr_bps)} | rare_real={len(rare_real_train_bps)}",
        flush=True,
    )

    # 5. Generate Blueprints for All 3 Tracks (fast batched ODE sampling!)
    t_bp = time.perf_counter()
    cache_p = Path(args.blueprint_cache) if args.blueprint_cache else None
    if cache_p is not None and cache_p.is_file():
        with cache_p.open("rb") as fh_c:
            cached_bp = pickle.load(fh_c)
        all_tasks = cached_bp["all_tasks"]
        t3_fe_stats = cached_bp["t3_fe_stats"]
        print(
            f"[Blueprint Cache] Loaded {len(all_tasks)} cached task chunks from {cache_p}",
            flush=True,
        )
        return _run_realize_and_finalize(
            args=args,
            t_global=t_global,
            tok_path=tok_path,
            backfill_info=backfill_info,
            safe_real=safe_real,
            distractor_src=distractor_src,
            excluded_ids=excluded_ids,
            excluded_shas=excluded_shas,
            val_fps=val_fps,
            base_pool=base_pool,
            active_subpool_specs=active_subpool_specs,
            distractor_pool=distractor_pool,
            all_tasks=all_tasks,
            t3_fe_stats=t3_fe_stats,
        )

    # Shared holistic rare-feature & package quota profile for `--profile holistic_rlvr`
    holistic_rare_quotas: list[tuple[str, int]] = [
        ("upper:party:forwardingAgent", 100),
        ("upper:vesselImoNumber", 35),
        ("upper:route:transshipmentPort", 25),
        ("upper:masterBillOfLadingNumber", 15),
        ("lower:unsealed_container", 35),
        ("lower:ctrType:OPEN_TOP", 25),
        ("lower:eq:PLATFORM", 12),
        ("lower:eq:PRESSURIZED_TANK", 12),
        ("lower:ctr11plus", 25),
        ("lower:thermal_reefer", 35),
        ("lower:unit:pound", 15),
        # Head-adjacent & multi-occurrence maritime package categories under-represented in v2h
        ("lower:pkg:PACKAGE_BAG", 45),
        ("lower:pkg:PACKAGE_PIECE", 35),
        ("lower:pkg:PACKAGE_ROLL", 25),
        ("lower:pkg:PACKAGE_UNIT", 25),
        ("lower:pkg:PACKAGE_CASE", 25),
        ("lower:pkg:PACKAGE_BALE", 25),
        ("lower:pkg:PACKAGE_REEL", 20),
        ("lower:pkg:PACKAGE_CRATE", 20),
        ("lower:pkg:PACKAGE_LOT", 16),
        ("lower:pkg:PACKAGE_SET", 14),
        ("lower:pkg:PACKAGE_INTERMEDIATE_BULK_CONTAINER", 18),
        ("lower:pkg:PACKAGE_DRUM_STEEL", 18),
        ("lower:pkg:PACKAGE_RACK", 18),
        ("lower:pkg:PACKAGE_FLEXIBAG", 14),
        ("lower:pkg:PACKAGE_FLEXITANK", 14),
        ("lower:pkg:PACKAGE_COIL", 14),
        ("lower:pkg:PACKAGE_DRUM_PLASTIC", 14),
        ("lower:pkg:PACKAGE_DRUM_FIBRE", 12),
        ("lower:pkg:PACKAGE_SACK", 12),
        ("lower:pkg:PACKAGE_BLOCK", 12),
        ("lower:pkg:PACKAGE_SLAB", 12),
        ("lower:pkg:PACKAGE_PARCEL", 12),
        ("lower:pkg:PACKAGE_BULK_LIQUID", 12),
        ("lower:pkg:PACKAGE_BULK_SOLID_FINE_PARTICLES_POWDERS", 12),
        ("lower:pkg:PACKAGE_BULK_SOLID_GRANULAR_PARTICLES_GRAINS", 12),
        ("lower:pkg:PACKAGE_BAG_JUMBO", 12),
        ("lower:pkg:PACKAGE_BAG_PAPER", 10),
        ("lower:pkg:PACKAGE_BAG_PAPER_MULTI_WALL", 10),
        ("lower:pkg:PACKAGE_BAG_PLASTIC", 10),
        ("lower:pkg:PACKAGE_BAG_SUPER_BULK", 10),
        ("lower:pkg:PACKAGE_BALE_NON_COMPRESSED", 10),
        ("lower:pkg:PACKAGE_BIN", 10),
        ("lower:pkg:PACKAGE_BOX_FIBREBOARD", 10),
        ("lower:pkg:PACKAGE_BOX_WOODEN_NATURAL_WOOD_ORDINARY", 10),
        ("lower:pkg:PACKAGE_OCTABIN", 10),
        ("lower:pkg:PACKAGE_PALLET_WOODEN", 10),
        ("lower:pkg:PACKAGE_SKID", 10),
    ]

    # --- Track 1: From-Scratch Multi-Page Flow ---
    if args.profile == "holistic_rlvr":
        t1_plan: list[tuple[str, int, str | None]] = [
            ("general", 680, "1_ctr"),
            ("general", 460, "2_4_ctr"),
            ("general", 190, "0_ctr"),
            ("general", 170, "5plus_ctr"),
            *[(sp_k, q, None) for sp_k, q in holistic_rare_quotas],
        ]
    elif args.profile == "rlvr_real_parity":
        # Real-validation container & feature parity (~10% 0-ctr, ~9% forwardingAgent,
        # ~3.5% unsealed, ~1.5% OPEN_TOP, real-matched BAG/RACK/IBC/DRUM_STEEL) without SFT's
        # 7x DG/IMO/DA oversampling.
        t1_plan = [
            ("general", 340, "1_ctr"),
            ("general", 240, "2_4_ctr"),
            ("general", 100, "0_ctr"),
            ("general", 80, "5plus_ctr"),
            ("upper:party:forwardingAgent", 90, None),
            ("lower:unsealed_container", 35, None),
            ("lower:ctrType:OPEN_TOP", 15, None),
            ("lower:pkg:PACKAGE_BAG", 50, None),
            ("lower:pkg:PACKAGE_RACK", 20, None),
            ("lower:pkg:PACKAGE_INTERMEDIATE_BULK_CONTAINER", 15, None),
            ("lower:pkg:PACKAGE_DRUM_STEEL", 15, None),
        ]
    else:
        t1_plan = [
            # (subpool_key, target_realized_docs, forced_container_bucket)
            ("general", 1310, None),
            ("general", 220, "0_ctr"),
            ("general", 260, "5plus_ctr"),
            ("upper:vesselImoNumber", 270, None),
            ("upper:party:forwardingAgent", 310, None),
            ("upper:route:transshipmentPort", 125, None),
            ("upper:masterBillOfLadingNumber", 55, None),
            ("lower:dangerousGoods", 110, None),
            ("lower:dg_flashPoint", 45, None),
            ("lower:dg_subsidiary", 25, None),
            ("lower:thermal_reefer", 150, None),
            ("lower:unsealed_container", 45, None),
            ("lower:ctrType:OPEN_TOP", 40, None),
            ("lower:unit:pound", 35, None),
        ]
        if args.include_val_err_pkg_quotas:
            t1_plan.extend(
                [
                    ("lower:pkg:PACKAGE_RACK", 45, None),
                    ("lower:pkg:PACKAGE_BAG", 75, None),
                    ("lower:pkg:PACKAGE_INTERMEDIATE_BULK_CONTAINER", 65, None),
                    ("lower:pkg:PACKAGE_DRUM_STEEL", 65, None),
                ]
            )
    t1_plan = [row for row in t1_plan if row[0] in active_subpool_keys]
    # Scale plan proportionally if --track1-target != sum(base)
    t1_scale = args.track1_target / max(sum(x[1] for x in t1_plan), 1)
    t1_tasks: list[dict[str, Any]] = []
    for idx_q, (sp_key, base_q, f_cb) in enumerate(t1_plan):
        q_target = max(1, round(base_q * t1_scale)) if args.track1_target > 0 else 0
        if q_target <= 0:
            continue
        mult = 2.65 if sp_key == "general" else 4.2
        oversample = max(q_target + 30, round(q_target * mult))
        conds = _sample_r34_balanced_conditions(
            oversample, seed=args.seed + 100 + idx_q * 17, forced_container_bucket=f_cb
        )
        mp_docs = sample_multipage_document_blueprints(
            p0_model,
            cont_model,
            seq_prior,
            conds,
            reference_p0_blueprints=v4_p0_safe,
            n_steps=24,
            p0_cfg_scale=1.45,
            cont_cfg_scale=1.45,
            min_p0_l1_novelty=0.015,
            seed=args.seed + 1000 + idx_q * 31,
            device=args.device,
            id_prefix=f"r34_t1_{idx_q:02d}",
        )
        # Shard larger chunks across workers for balanced CPU utilization
        n_shards = min(args.workers, max(1, q_target // 180))
        chunk_bps = [(d.page0, list(d.continuation_pages), f"t1q{idx_q:02d}") for d in mp_docs]
        for s_i in range(n_shards):
            sub_items = chunk_bps[s_i::n_shards]
            sub_target = (q_target // n_shards) + (1 if s_i < (q_target % n_shards) else 0)
            if sub_target > 0 and sub_items:
                t1_tasks.append(
                    {
                        "track": "t1",
                        "subpool_key": sp_key,
                        "paired": False,
                        "target_n": sub_target,
                        "seed": args.seed + 10000 + idx_q * 97 + s_i * 13,
                        "items": sub_items,
                    }
                )

    print(
        f"  [Track 1 Blueprints] {sum(len(t['items']) for t in t1_tasks)} candidate blueprints across "
        f"{len(t1_tasks)} chunks ({time.perf_counter() - t_bp:.1f}s)",
        flush=True,
    )

    # --- Track 2: Paired Targeted Inpainting (1,500 pairs = 3,000 docs, K=2!) ---
    rng_seed = random.Random(args.seed + 2222)
    # Assemble prioritized seed pool (all 191 uncompiled real + ALL unseen v4 layouts under holistic!)
    t2_seed_pool: list[MacroLayoutBlueprint] = []
    if args.profile == "holistic_rlvr":
        t2_seed_pool.extend(unseen_v4_bps)
        t2_seed_pool.extend(uncompiled_p0_bps)
        t2_seed_pool.extend(rare_0ctr_bps)
        t2_seed_pool.extend(rare_boutique_bps)
        t2_seed_pool.extend(rare_regional_bps)
        t2_seed_pool.extend(rare_3p_bps)
        t2_seed_pool.extend(rare_5ctr_bps)
    else:
        t2_seed_pool.extend(uncompiled_p0_bps)
        t2_seed_pool.extend(uncompiled_p0_bps)  # 2x weight on all 190 uncompiled real-train templates!
        t2_seed_pool.extend(rare_0ctr_bps)
        t2_seed_pool.extend(rare_boutique_bps)
        t2_seed_pool.extend(rare_regional_bps)
        t2_seed_pool.extend(rare_3p_bps[:300])
        t2_seed_pool.extend(rare_5ctr_bps[:180])
        t2_seed_pool.extend(rare_fwd_bps[:260])
    rng_seed.shuffle(t2_seed_pool)

    # Compute exact per-bucket blueprint budget FIRST so zero blueprints ever wrap around!
    if args.profile == "holistic_rlvr":
        t2_plan: list[tuple[str, int]] = [
            ("general", 1500),
            *holistic_rare_quotas,
        ]
    elif args.profile == "rlvr_real_parity":
        t2_plan = [
            ("general", 760),
            ("upper:party:forwardingAgent", 90),
            ("lower:unsealed_container", 35),
            ("lower:ctrType:OPEN_TOP", 15),
            ("lower:pkg:PACKAGE_BAG", 50),
            ("lower:pkg:PACKAGE_RACK", 20),
            ("lower:pkg:PACKAGE_INTERMEDIATE_BULK_CONTAINER", 15),
            ("lower:pkg:PACKAGE_DRUM_STEEL", 15),
        ]
    else:
        t2_plan = [
            ("general", 640),  # 1,280 docs
            ("upper:vesselImoNumber", 130),  # 260 docs
            ("upper:party:forwardingAgent", 155),  # 310 docs
            ("upper:route:transshipmentPort", 75),  # 150 docs
            ("upper:masterBillOfLadingNumber", 35),  # 70 docs
            ("lower:dangerousGoods", 125),  # 250 docs
            ("lower:dg_flashPoint", 45),  # 90 docs
            ("lower:dg_subsidiary", 25),  # 50 docs
            ("lower:thermal_reefer", 160),  # 320 docs
            ("lower:unsealed_container", 45),  # 90 docs
            ("lower:ctrType:OPEN_TOP", 35),  # 70 docs
            ("lower:unit:pound", 30),  # 60 docs
        ]
        if args.include_val_err_pkg_quotas:
            t2_plan.extend(
                [
                    ("lower:pkg:PACKAGE_RACK", 25),
                    ("lower:pkg:PACKAGE_BAG", 40),
                    ("lower:pkg:PACKAGE_INTERMEDIATE_BULK_CONTAINER", 35),
                    ("lower:pkg:PACKAGE_DRUM_STEEL", 35),
                ]
            )
    t2_plan = [row for row in t2_plan if row[0] in active_subpool_keys]
    t2_scale = args.track2_pairs / max(sum(x[1] for x in t2_plan), 1)
    t2_buckets: list[tuple[int, str, int, int]] = []
    for idx_q, (sp_key, base_pairs) in enumerate(t2_plan):
        q_pairs = max(1, round(base_pairs * t2_scale)) if args.track2_pairs > 0 else 0
        if q_pairs <= 0:
            continue
        mult = 2.85 if sp_key == "general" else 4.8
        take = max(q_pairs + 25, round(q_pairs * mult))
        t2_buckets.append((idx_q, sp_key, q_pairs, take))

    n_t2_gen = sum(b[3] for b in t2_buckets)
    t2_seeds_chosen = [t2_seed_pool[i % len(t2_seed_pool)] for i in range(n_t2_gen)]
    n_s2 = round(0.40 * n_t2_gen)
    n_s1 = round(0.35 * n_t2_gen)
    n_s3 = n_t2_gen - n_s2 - n_s1

    t2_p0_bps: list[MacroLayoutBlueprint] = []
    if n_s2 > 0:
        t2_p0_bps.extend(
            inpaint_dit_flow_blueprints(
                p0_model,
                t2_seeds_chosen[:n_s2],
                pinned_slots=list(_S2_PIN_LOWER),
                pin_cargo_columns=True,
                n_per_seed=1,
                n_steps=24,
                cfg_scale=1.35,
                seed=args.seed + 2101,
                device=args.device,
                id_prefix="r34_inp_s2",
            )
        )
    if n_s1 > 0:
        t2_p0_bps.extend(
            inpaint_dit_flow_blueprints(
                p0_model,
                t2_seeds_chosen[n_s2 : n_s2 + n_s1],
                pinned_slots=list(_S1_PIN_UPPER),
                pin_cargo_columns=False,
                n_per_seed=1,
                n_steps=24,
                cfg_scale=1.35,
                seed=args.seed + 2201,
                device=args.device,
                id_prefix="r34_inp_s1",
            )
        )
    if n_s3 > 0:
        t2_p0_bps.extend(
            inpaint_dit_flow_blueprints(
                p0_model,
                t2_seeds_chosen[n_s2 + n_s1 :],
                pinned_slots=list(_S3_PIN_LOCAL),
                pin_cargo_columns=False,
                n_per_seed=1,
                n_steps=24,
                cfg_scale=1.35,
                seed=args.seed + 2301,
                device=args.device,
                id_prefix="r34_inp_s3",
            )
        )
    # Pair Track 2 Page-0 inpainted blueprints with Stage 2a+2b continuations (and Stage 2b inpainting
    # for uncompiled multi-page seeds that carry extracted native continuation blueprints!)
    t2_mp = (
        sample_multipage_document_blueprints(
            p0_model,
            cont_model,
            seq_prior,
            [b.condition for b in t2_p0_bps],
            page0_blueprints=t2_p0_bps,
            n_steps=24,
            cont_cfg_scale=1.45,
            seed=args.seed + 2401,
            device=args.device,
            id_prefix="r34_t2_mp",
        )
        if t2_p0_bps
        else []
    )
    # Upgrade uncompiled multi-page seeds' p1 continuation via Stage 2b Continuation Inpainting!
    cont_inpaint_targets: list[tuple[int, ContinuationPageBlueprint]] = []
    for idx_m, mp_d in enumerate(t2_mp):
        src_conts = uncompiled_cont_map.get(mp_d.page0.source_document_id)
        if src_conts and mp_d.continuation_pages:
            cont_inpaint_targets.append((idx_m, src_conts[0]))
    if cont_inpaint_targets:
        inp_conts = inpaint_continuation_blueprints(
            cont_model,
            [c for _, c in cont_inpaint_targets],
            pinned_slots=list(_CONT_PIN_HEADER),
            pin_global=False,
            n_per_seed=1,
            n_steps=24,
            cfg_scale=1.45,
            seed=args.seed + 2501,
            device=args.device,
            id_prefix="r34_t2_cinp",
        )
        t2_cont_lists: list[list[ContinuationPageBlueprint]] = [
            list(d.continuation_pages) for d in t2_mp
        ]
        for (idx_m, _), c_new in zip(cont_inpaint_targets, inp_conts, strict=True):
            t2_cont_lists[idx_m][0] = c_new.model_copy(
                update={"source_document_id": t2_mp[idx_m].page0.blueprint_id}
            )
    else:
        t2_cont_lists = [list(d.continuation_pages) for d in t2_mp]

    t2_all_pairs = [
        (t2_mp[i].page0, t2_cont_lists[i], "t2p") for i in range(len(t2_mp))
    ]
    rng_seed.shuffle(t2_all_pairs)

    t2_tasks: list[dict[str, Any]] = []
    cursor = 0
    for idx_q, sp_key, q_pairs, take in t2_buckets:
        slice_items = t2_all_pairs[cursor : cursor + take]
        cursor += take
        n_shards = min(args.workers, max(1, q_pairs // 120))
        for s_i in range(n_shards):
            sub_items = slice_items[s_i::n_shards]
            sub_pairs = (q_pairs // n_shards) + (1 if s_i < (q_pairs % n_shards) else 0)
            if sub_pairs > 0 and sub_items:
                t2_tasks.append(
                    {
                        "track": "t2",
                        "subpool_key": sp_key,
                        "paired": True,
                        "target_n": sub_pairs * 2,
                        "seed": args.seed + 20000 + idx_q * 97 + s_i * 13,
                        "items": [
                            (p0, cs, f"t2q{idx_q:02d}s{s_i}") for p0, cs, _ in sub_items
                        ],
                    }
                )

    print(
        f"  [Track 2 Blueprints] {len(t2_all_pairs)} inpainted blueprints ({len(cont_inpaint_targets)} "
        f"Stage-2b cont-inpainted) across {len(t2_tasks)} paired chunks ({time.perf_counter() - t_bp:.1f}s)",
        flush=True,
    )

    # --- Track 3: FlowEdit Structural Neighborhoods (1,000 docs = 1,000 x 1!) ---
    if args.profile == "holistic_rlvr":
        t3_seed_pool = [extract_macro_blueprint(r, label_source="gold_real") for r in safe_real]
        t3_seed_pool.extend(unseen_v4_bps)
        t3_seed_pool.extend(rare_0ctr_bps)
        t3_seed_pool.extend(rare_5ctr_bps)
        t3_seed_pool.extend(rare_3p_bps)
        t3_seed_pool.extend(rare_boutique_bps)
        rng_seed.shuffle(t3_seed_pool)
        t3_plan: list[tuple[str, int]] = [
            ("general", 1500),
            *holistic_rare_quotas,
        ]
    elif args.profile == "rlvr_real_parity":
        # Seed FlowEdit directly on ALL clean real-train layouts (real container/page/style prior!)
        t3_seed_pool = [extract_macro_blueprint(r, label_source="gold_real") for r in safe_real]
        t3_seed_pool.extend(uncompiled_p0_bps)
        rng_seed.shuffle(t3_seed_pool)
        t3_plan = [
            ("general", 760),
            ("upper:party:forwardingAgent", 90),
            ("lower:unsealed_container", 35),
            ("lower:ctrType:OPEN_TOP", 15),
            ("lower:pkg:PACKAGE_BAG", 50),
            ("lower:pkg:PACKAGE_RACK", 20),
            ("lower:pkg:PACKAGE_INTERMEDIATE_BULK_CONTAINER", 15),
            ("lower:pkg:PACKAGE_DRUM_STEEL", 15),
        ]
    else:
        t3_seed_pool = []
        t3_seed_pool.extend(rare_real_train_bps)
        t3_seed_pool.extend(rare_0ctr_bps)
        t3_seed_pool.extend(rare_5ctr_bps)
        t3_seed_pool.extend(rare_boutique_bps)
        t3_seed_pool.extend(uncompiled_p0_bps)
        rng_seed.shuffle(t3_seed_pool)

        t3_plan = [
            ("general", 350),
            ("upper:vesselImoNumber", 125),
            ("upper:party:forwardingAgent", 145),
            ("upper:route:transshipmentPort", 65),
            ("upper:masterBillOfLadingNumber", 25),
            ("lower:dangerousGoods", 70),
            ("lower:dg_flashPoint", 30),
            ("lower:dg_subsidiary", 15),
            ("lower:thermal_reefer", 95),
            ("lower:unsealed_container", 30),
            ("lower:ctrType:OPEN_TOP", 25),
            ("lower:unit:pound", 25),
        ]
        if args.include_val_err_pkg_quotas:
            t3_plan.extend(
                [
                    ("lower:pkg:PACKAGE_RACK", 20),
                    ("lower:pkg:PACKAGE_BAG", 35),
                    ("lower:pkg:PACKAGE_INTERMEDIATE_BULK_CONTAINER", 30),
                    ("lower:pkg:PACKAGE_DRUM_STEEL", 30),
                ]
            )
    t3_plan = [row for row in t3_plan if row[0] in active_subpool_keys]
    t3_scale = args.track3_target / max(sum(x[1] for x in t3_plan), 1)
    t3_buckets: list[tuple[int, str, int, int]] = []
    for idx_q, (sp_key, base_q) in enumerate(t3_plan):
        q_target = max(1, round(base_q * t3_scale)) if args.track3_target > 0 else 0
        if q_target <= 0:
            continue
        mult = 2.65 if sp_key == "general" else 4.2
        take = max(q_target + 25, round(q_target * mult))
        t3_buckets.append((idx_q, sp_key, q_target, take))

    n_t3_gen = sum(b[3] for b in t3_buckets)
    t3_seeds_chosen = [t3_seed_pool[i % len(t3_seed_pool)] for i in range(n_t3_gen)]
    if n_t3_gen > 0:
        t3_p0_bps, t3_fe_stats = augment_around_blueprints(
            p0_model,
            t3_seeds_chosen,
            t_start=0.45,
            n_per_seed=1,
            cfg_scale=1.35,
            seed=args.seed + 3101,
            device=args.device,
            id_prefix="r34_fe",
        )
        t3_mp = sample_multipage_document_blueprints(
            p0_model,
            cont_model,
            seq_prior,
            [b.condition for b in t3_p0_bps],
            page0_blueprints=t3_p0_bps,
            n_steps=24,
            cont_cfg_scale=1.45,
            seed=args.seed + 3201,
            device=args.device,
            id_prefix="r34_t3_mp",
        )
    else:
        t3_p0_bps, t3_fe_stats, t3_mp = [], {}, []

    t3_all = [(d.page0, list(d.continuation_pages), "t3") for d in t3_mp]
    rng_seed.shuffle(t3_all)
    t3_tasks: list[dict[str, Any]] = []
    cursor3 = 0
    for idx_q, sp_key, q_target, take in t3_buckets:
        slice_items = t3_all[cursor3 : cursor3 + take]
        cursor3 += take
        t3_tasks.append(
            {
                "track": "t3",
                "subpool_key": sp_key,
                "paired": False,
                "target_n": q_target,
                "seed": args.seed + 30000 + idx_q * 97,
                "items": [(p0, cs, f"t3q{idx_q:02d}") for p0, cs, _ in slice_items],
            }
        )

    all_tasks = t1_tasks + t2_tasks + t3_tasks
    print(
        f"[Blueprints Ready] Generated all 3 tracks in {time.perf_counter() - t_bp:.1f}s | "
        f"FlowEdit stats={t3_fe_stats} | total worker chunks={len(all_tasks)}",
        flush=True,
    )

    # 6. Parallel Multiprocessing Realization + Strict R34 Validation!
    if args.blueprint_cache:
        cache_p = Path(args.blueprint_cache)
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        with cache_p.open("wb") as fh_c:
            pickle.dump(
                {"all_tasks": all_tasks, "t3_fe_stats": t3_fe_stats},
                fh_c,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        print(f"  [Blueprint Cache] Saved {len(all_tasks)} task chunks -> {cache_p}", flush=True)

    return _run_realize_and_finalize(
        args=args,
        t_global=t_global,
        tok_path=tok_path,
        backfill_info=backfill_info,
        safe_real=safe_real,
        distractor_src=distractor_src,
        excluded_ids=excluded_ids,
        excluded_shas=excluded_shas,
        val_fps=val_fps,
        base_pool=base_pool,
        active_subpool_specs=active_subpool_specs,
        distractor_pool=distractor_pool,
        all_tasks=all_tasks,
        t3_fe_stats=t3_fe_stats,
    )


def _run_realize_and_finalize(
    *,
    args: argparse.Namespace,
    t_global: float,
    tok_path: Path,
    backfill_info: dict[str, Any],
    safe_real: list[dict[str, Any]],
    distractor_src: list[dict[str, Any]],
    excluded_ids: set[str],
    excluded_shas: set[str],
    val_fps: np.ndarray,
    base_pool: HybridTemplatePool,
    active_subpool_specs: list[tuple[str, str, str]],
    distractor_pool: ContinuationDistractorPool,
    all_tasks: list[dict[str, Any]],
    t3_fe_stats: dict[str, Any],
) -> int:
    t_real = time.perf_counter()
    fd_pkl, pkl_path = tempfile.mkstemp(prefix="r34_worker_pool_", suffix=".pkl")
    os.close(fd_pkl)
    chunk_yields: list[tuple[str, str, int, int]] = []
    try:
        with open(pkl_path, "wb") as fh:
            pickle.dump(
                {
                    "base_entries": base_pool.entries,
                    "active_subpool_specs": active_subpool_specs,
                    "distractor_pool": distractor_pool,
                    "val_fps": val_fps,
                    "tokenizer_path": str(tok_path),
                    "max_target_tokens": int(args.max_target_tokens),
                    "max_total_chars": int(args.max_total_chars),
                    "allow_quadrant_split": bool(args.allow_quadrant_split),
                    "require_grounded_countries": bool(args.require_grounded_countries),
                    "max_donor_uses": args.max_donor_uses,
                    "max_single_record_donor_uses": args.max_single_record_donor_uses,
                },
                fh,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        pkl_mb = os.path.getsize(pkl_path) / (1024.0 * 1024.0)
        print(f"  [Worker Pool] Serialized single base_entries pickle: {pkl_mb:.1f} MB", flush=True)

        # Dynamically shard oversized task chunks (e.g. 1,300-item rare subpools) so all workers
        # stay evenly loaded instead of stalling on one unsharded core.
        sharded_tasks: list[dict[str, Any]] = []
        for orig_idx, t_item in enumerate(all_tasks):
            items_list = t_item["items"]
            tgt_n = int(t_item["target_n"])
            paired_flag = bool(t_item["paired"])
            max_items_per_shard = 260
            if args.workers > 1 and len(items_list) > max_items_per_shard and tgt_n >= 80:
                n_sub = min(args.workers, max(2, (len(items_list) + max_items_per_shard - 1) // max_items_per_shard))
                if paired_flag:
                    n_pairs = tgt_n // 2
                    for s_i in range(n_sub):
                        sub_p = (n_pairs // n_sub) + (1 if s_i < (n_pairs % n_sub) else 0)
                        sub_it = items_list[s_i::n_sub]
                        if sub_p > 0 and sub_it:
                            sharded_tasks.append(
                                {
                                    **t_item,
                                    "target_n": sub_p * 2,
                                    "seed": int(t_item["seed"]) + s_i * 1009,
                                    "items": [
                                        (p0, cs, f"{tag}x{orig_idx}s{s_i}")
                                        for p0, cs, tag in sub_it
                                    ],
                                }
                            )
                else:
                    for s_i in range(n_sub):
                        sub_t = (tgt_n // n_sub) + (1 if s_i < (tgt_n % n_sub) else 0)
                        sub_it = items_list[s_i::n_sub]
                        if sub_t > 0 and sub_it:
                            sharded_tasks.append(
                                {
                                    **t_item,
                                    "target_n": sub_t,
                                    "seed": int(t_item["seed"]) + s_i * 1009,
                                    "items": [
                                        (p0, cs, f"{tag}x{orig_idx}s{s_i}")
                                        for p0, cs, tag in sub_it
                                    ],
                                }
                            )
            else:
                sharded_tasks.append(t_item)

        print(
            f"  [Task Plan] Sharded {len(all_tasks)} tasks -> {len(sharded_tasks)} balanced worker chunks",
            flush=True,
        )

        all_realized: list[dict[str, Any]] = []
        if args.workers <= 1:
            _init_worker(pkl_path)
            for idx_t, t_item in enumerate(sharded_tasks, start=1):
                chunk_out = _worker_realize_chunk(t_item)
                chunk_yields.append(
                    (t_item["track"], t_item["subpool_key"], t_item["target_n"], len(chunk_out))
                )
                all_realized.extend(chunk_out)
                if idx_t % 5 == 0 or idx_t == len(sharded_tasks):
                    print(
                        f"  [Realize] {idx_t}/{len(sharded_tasks)} chunks -> {len(all_realized)} docs",
                        flush=True,
                    )
        else:
            # Schedule largest item chunks first (LPT scheduling) so tail latency stays flat.
            order_indices = sorted(
                range(len(sharded_tasks)),
                key=lambda k: -len(sharded_tasks[k]["items"]),
            )
            results_by_idx: dict[int, list[dict[str, Any]]] = {}
            with ProcessPoolExecutor(
                max_workers=args.workers, initializer=_init_worker, initargs=(pkl_path,)
            ) as ex:
                fut_to_idx = {
                    ex.submit(_worker_realize_chunk, sharded_tasks[k]): k for k in order_indices
                }
                done_cnt = 0
                tot_docs = 0
                for fut in as_completed(fut_to_idx):
                    k = fut_to_idx[fut]
                    t_item = sharded_tasks[k]
                    chunk_out = fut.result()
                    results_by_idx[k] = chunk_out
                    chunk_yields.append(
                        (t_item["track"], t_item["subpool_key"], t_item["target_n"], len(chunk_out))
                    )
                    done_cnt += 1
                    tot_docs += len(chunk_out)
                    if done_cnt % 8 == 0 or done_cnt == len(sharded_tasks):
                        print(
                            f"  [Realize] {done_cnt}/{len(sharded_tasks)} chunks -> {tot_docs} docs "
                            f"({time.perf_counter() - t_real:.1f}s)",
                            flush=True,
                        )
            for k in range(len(sharded_tasks)):
                all_realized.extend(results_by_idx[k])
    finally:
        if os.path.exists(pkl_path):
            os.unlink(pkl_path)

    # Report per-(track, subpool) yield vs target so any shortfall surfaces loudly!
    agg_target: Counter[tuple[str, str]] = Counter()
    agg_got: Counter[tuple[str, str]] = Counter()
    for trk, spk, tgt_n, got_n in chunk_yields:
        agg_target[(trk, spk)] += tgt_n
        agg_got[(trk, spk)] += got_n
    shortfalls = [
        f"{trk}/{spk}:{agg_got[(trk, spk)]}/{agg_target[(trk, spk)]}"
        for (trk, spk) in sorted(agg_target)
        if agg_got[(trk, spk)] < agg_target[(trk, spk)]
    ]
    if shortfalls:
        print(f"  [Quota Shortfalls] {', '.join(shortfalls)}", flush=True)
    else:
        print("  [Quota Check] 100% of all (track, subpool) targets met exactly!", flush=True)

    # Deduplicate both documentId AND exact joinedRawTextSha256 across tracks/workers & excluded splits.
    seen_doc_ids: set[str] = set()
    seen_text_shas: set[str] = set(excluded_shas)
    dup_text_dropped = 0
    final_records: list[dict[str, Any]] = []
    for rec in all_realized:
        txt_sha = str(rec.get("joinedRawTextSha256") or "")
        if txt_sha and txt_sha in seen_text_shas:
            dup_text_dropped += 1
            continue
        if txt_sha:
            seen_text_shas.add(txt_sha)
        did = str(rec["documentId"])
        if did in seen_doc_ids:
            did = f"{did}_{len(final_records):05d}"
            rec["documentId"] = did
        seen_doc_ids.add(did)
        final_records.append(rec)
    if dup_text_dropped:
        print(
            f"  [Dedup] Dropped {dup_text_dropped} exact duplicate joinedRawText records "
            f"across tracks/workers -> {len(final_records)} unique docs",
            flush=True,
        )

    # Post-realization fail-closed LabelTruthGuard (catches zone-dropped invisible fields such as
    # `finalDestination`/`goods.origin`/`contact_email` and stripped `PORT`/`ICD` affixes).
    trust_kept: list[dict[str, Any]] = []
    trust_reject_counts: Counter[str] = Counter()
    for rec in final_records:
        dp = _unwrap_target(rec)
        verdict = audit_target_label_truth(
            dp,
            raw_text=str(rec.get("joinedRawText") or ""),
            pages=rec.get("pages"),
            require_grounded_countries=bool(args.require_grounded_countries),
        )
        if verdict.status == "AUTO_TRUST":
            trust_kept.append(rec)
        else:
            for fl in verdict.flags:
                trust_reject_counts[f"{fl.severity}:{fl.code}"] += 1
    trust_dropped = len(final_records) - len(trust_kept)
    if trust_dropped:
        print(
            f"  [LabelTruthGuard] Dropped {trust_dropped} post-realization records "
            f"({dict(trust_reject_counts)}) -> {len(trust_kept)} AUTO_TRUST docs",
            flush=True,
        )
    final_records = trust_kept

    # Optional real-parity caps on dangerousGoods and deliveryAgent rates (prevents synthetic prior skew).
    if args.max_dg_rate is not None and final_records:
        dg_yes = [
            r
            for r in final_records
            if any(g.get("dangerousGoods") for g in (_unwrap_target(r).get("goodsItemDetails") or []))
        ]
        dg_no = [
            r
            for r in final_records
            if not any(g.get("dangerousGoods") for g in (_unwrap_target(r).get("goodsItemDetails") or []))
        ]
        max_dg = int((args.max_dg_rate / max(1.0 - args.max_dg_rate, 1e-6)) * len(dg_no))
        if len(dg_yes) > max_dg:
            rng_cap = random.Random(args.seed + 911)
            rng_cap.shuffle(dg_yes)
            kept_dg = dg_yes[: max(0, max_dg)]
            print(
                f"  [Parity Cap DG] Downsampled DG docs {len(dg_yes)} -> {len(kept_dg)} "
                f"(rate={100.0 * len(kept_dg) / max(len(dg_no) + len(kept_dg), 1):.1f}%, cap={100.0 * args.max_dg_rate:.1f}%)",
                flush=True,
            )
            final_records = dg_no + kept_dg

    if args.max_da_rate is not None and final_records:
        da_yes = [r for r in final_records if bool((_unwrap_target(r).get("parties") or {}).get("deliveryAgent"))]
        da_no = [r for r in final_records if not bool((_unwrap_target(r).get("parties") or {}).get("deliveryAgent"))]
        max_da = int((args.max_da_rate / max(1.0 - args.max_da_rate, 1e-6)) * len(da_no))
        if len(da_yes) > max_da:
            rng_cap = random.Random(args.seed + 912)
            rng_cap.shuffle(da_yes)
            kept_da = da_yes[: max(0, max_da)]
            print(
                f"  [Parity Cap DA] Downsampled DA docs {len(da_yes)} -> {len(kept_da)} "
                f"(rate={100.0 * len(kept_da) / max(len(da_no) + len(kept_da), 1):.1f}%, cap={100.0 * args.max_da_rate:.1f}%)",
                flush=True,
            )
            final_records = da_no + kept_da

    print(
        f"[Realize DONE] Produced {len(final_records)} strictly validated R34 docs in "
        f"{time.perf_counter() - t_real:.1f}s",
        flush=True,
    )

    # 7. Full Forensic Audit (Gate-B Purity, Gate-1 Realism, Feature Floors, Zero Leakage)
    gate_b = run_forensic_purity_audit(final_records)
    if gate_b["total_clean_docs_pct"] != 100.0:
        raise RuntimeError(f"Gate-B forensic purity violation detected: {gate_b}")

    # Gate-1 realism against real-train on a deterministic 600-doc stratified sample
    rng_g1 = random.Random(args.seed + 777)
    g1_sample = rng_g1.sample(final_records, min(600, len(final_records)))
    ref_fps = np.vstack([extract_spatial_audit_features(r)[1] for r in distractor_src[:500]])
    ref_fps = ref_fps / np.maximum(np.linalg.norm(ref_fps, axis=1, keepdims=True), 1e-8)
    gate_1 = run_gate1_discriminator_and_novelty(
        real_records=safe_real,
        candidate_records=g1_sample,
        existing_template_fps=ref_fps,
        seed=args.seed + 888,
    )

    # Verify zero ID/donor leakage vs validation.jsonl
    leaked_ids = {r["documentId"] for r in final_records} & excluded_ids
    leaked_donors = {d for r in final_records for d in r.get("donorIds", [])} & excluded_ids
    if leaked_ids or leaked_donors:
        raise RuntimeError(f"Leakage detected! ids={leaked_ids}, donors={leaked_donors}")

    # Summary statistics & IPF feature coverage
    n_tot = max(len(final_records), 1)
    gen_counts = Counter(r["generator"] for r in final_records)
    src_counts = Counter(r["sourceDocumentId"] for r in final_records)
    page_counts = Counter(len(r["pages"]) for r in final_records)
    topo_counts = Counter(r["upperTopology"] for r in final_records)
    feat_counts: Counter[str] = Counter()
    r34_cov: Counter[str] = Counter()
    carrier_counts: Counter[str] = Counter()
    for r in final_records:
        t = r["target"]
        vessel = str(((t.get("transport") or {}).get("vesselName")) or "")
        brs = sorted(_detect_brands(str(r.get("joinedRawText") or ""), exclude_vessel=vessel))
        carrier_counts[brs[0] if brs else "NON_MAJOR_FWD"] += 1
        for f in extract_ipf_features(t):
            feat_counts[f] += 1
        if t.get("bookingNumber"):
            r34_cov["bookingNumber"] += 1
        if t.get("numberOfOriginals") is not None:
            r34_cov["numberOfOriginals"] += 1
        if t.get("serviceMode") is not None:
            r34_cov["serviceMode"] += 1
        if (t.get("parties") or {}).get("deliveryAgent"):
            r34_cov["deliveryAgent"] += 1

    # Write final JSONL atomically
    out_jsonl = Path(args.out_jsonl)
    payload_bytes = (
        "\n".join(json.dumps(r, ensure_ascii=False, allow_nan=False) for r in final_records) + "\n"
    ).encode("utf-8")
    _atomic_write_bytes(out_jsonl, payload_bytes)
    out_sha = sha256_bytes(payload_bytes)

    # Render diverse visual inspection PNGs across all 3 tracks!
    visuals = _render_visual_spotcheck(final_records, Path(args.render_dir))

    report = {
        "out_jsonl": str(out_jsonl),
        "sha256": out_sha,
        "records": len(final_records),
        "unique_source_templates": len(src_counts),
        "template_group_size_dist": dict(Counter(src_counts.values()).most_common()),
        "generators": dict(gen_counts),
        "page_counts": {str(k): v for k, v in sorted(page_counts.items())},
        "topologies": dict(topo_counts),
        "r34_new_field_rates_pct": {
            k: round(100.0 * v / n_tot, 2) for k, v in sorted(r34_cov.items())
        },
        "ipf_feature_rates_pct": {
            k: round(100.0 * v / n_tot, 2) for k, v in sorted(feat_counts.items())
        },
        "carrier_brand_dist_pct": {
            k: round(100.0 * v / n_tot, 2) for k, v in carrier_counts.most_common(20)
        },
        "gate_b_purity": gate_b,
        "gate_1_realism_600": gate_1,
        "sha256_backfill": backfill_info,
        "visual_spotchecks": visuals,
        "elapsed_seconds": round(time.perf_counter() - t_global, 1),
    }
    report_path = Path(args.report_json)
    _atomic_write_bytes(report_path, (json.dumps(report, indent=2) + "\n").encode("utf-8"))

    print("\n" + "=" * 100)
    print(f"R34 FLOW+INPAINT BUILD COMPLETE: {len(final_records)} docs -> {out_jsonl}")
    print("=" * 100)
    print(f"  SHA-256:            {out_sha}")
    print(f"  Unique templates:   {len(src_counts)} | group sizes={report['template_group_size_dist']}")
    print(f"  Generators:         {report['generators']}")
    print(f"  Pages:              {report['page_counts']}")
    print(f"  R34 fields (%):     {report['r34_new_field_rates_pct']}")
    print(f"  IPF features (%):   {report['ipf_feature_rates_pct']}")
    print(f"  Gate-B clean:       {gate_b['total_clean_docs_pct']}%")
    print(
        f"  Gate-1 (600):       AUC={gate_1['discriminator_cv_auc_mean']:.4f}±{gate_1['discriminator_cv_auc_std']:.4f} | "
        f"within_div={gate_1['within_layout_diversity']:.4f} | distinct<0.85={gate_1['pct_distinct_from_ref_sim_lt_085']:.1f}%"
    )
    print(f"  Elapsed:            {report['elapsed_seconds']}s | Report: {report_path}")
    print(f"  Visual spotchecks:  {len(visuals)} PNGs -> {args.render_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
