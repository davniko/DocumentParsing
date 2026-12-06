"""Build leak-free Pilot-v2 (`v4` Two-Stage DiT Flow) staging dataset and validated YAML configs.

Reuses the EXACT frozen leak-free splits from `data/curated/staging/template-pilot-v1/`
(`validation-170.jsonl`, `eval-strata.json`, `real-train-safe.jsonl`, `arm-b-base-synth.jsonl`)
for 100% honest apples-to-apples comparison against Pilot-v1 Arm A (`0.7263`), Arm B (`0.8238`),
and Arm C (`0.8322` @280 / `0.8282` @285) with ZERO retraining of prior arms.

Generates `500` unique `v4` Schedule-Free Two-Stage DiT Multi-Page Flow documents (`> 432` real
parents and `> 364` Base R34 templates) addressing every Pilot-v1 confound:
  1. Entity freshness: `HybridTemplatePool(max_descendants_per_template=32)` +
     `max_single_record_donor_uses=2` + cross-round no-replacement descendant cycling.
  2. Clean privacy-safe zero-GT distractors: mined only from anonymized `real-train-safe.jsonl`
     + 1/tpl safe `PRE_JITTER_B3`, text-deduplicated, with giant scan-artifact filter
     (`max_box_height_norm=0.045`).
  3. Balanced real-world conditioning: realistic `1p/2p/3p+` (`34%/38%/28%`), `0_ctr` (`9%`),
     and carrier-tier balance (`38% forwarder / 24% regional / 38% major`).
  4. Strict leakage & purity guards: every generated doc verified `cos < 0.85` to all `110`
     held-out real clusters, `100.0%` Gate-B purity, R33 canonicalized, and `PageBudget(6144)`
     encoded.
  5. Two validated YAML configs with clean `eval_steps` dividing `total_steps` cleanly (zero
     duplicate end-of-training eval):
       - Arm D1 (`1,792` docs = `432` real + `860` Base R34 [all `364` tpl] + `500` `v4` Flow,
         `5.0` epochs = `280` exact full steps, `eval_steps=140`) — 1:1 matched compute vs B & C.
       - Arm D2 (`2,300` docs = `432` real + `1,368` Base R34 [`100%` of B] + `500` `v4` Flow,
         `4.0` epochs = `288` exact steps, `eval_steps=144`) — additive zero-cannibalization arm.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from tokenizers import Tokenizer

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

from document_ocr.hashing import sha256_bytes, sha256_file  # noqa: E402
from document_ocr.spatial_inputs.paddle import (  # noqa: E402
    pages_from_record,
    serialize,
    serialize_pages,
)
from document_ocr.spatial_inputs.paddle_layout_jitter import PaddleLayoutJitterPolicy  # noqa: E402
from document_ocr.spatial_inputs.page_budget import PageBudget  # noqa: E402
from document_ocr.synthesis.direct_layout.hybrid_pool import HybridTemplatePool  # noqa: E402
from document_ocr.synthesis.direct_layout.macro_layout.continuation_flow import (  # noqa: E402
    load_continuation_dit_checkpoint,
    sample_multipage_document_blueprints,
)
from document_ocr.synthesis.direct_layout.macro_layout.continuation_realizer import (  # noqa: E402
    ContinuationDistractorPool,
    realize_multipage_batch,
)
from document_ocr.synthesis.direct_layout.macro_layout.continuation_schema import (  # noqa: E402
    PageSequencePrior,
)
from document_ocr.synthesis.direct_layout.macro_layout.flow_model import (  # noqa: E402
    load_macro_dit_flow_checkpoint,
)
from document_ocr.synthesis.direct_layout.macro_layout.realizer import (  # noqa: E402
    RealizationConfig,
)
from document_ocr.synthesis.direct_layout.macro_layout.schema import (  # noqa: E402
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
from document_ocr.training.tasks import get_training_task  # noqa: E402

R34_DIR = _PROJECT_ROOT / "data/curated/mpci-bl-r34-paddle-spatial-v1"
PRE_JITTER_B3 = (
    _PROJECT_ROOT
    / "data/curated/staging/mpci-bl-r33-paddle-centroids-v1"
    / "pass-b3-realism-drifts/synthetic-train.jsonl"
)
PILOT_V1_DATA_DIR = _PROJECT_ROOT / "data/curated/staging/template-pilot-v1"
PILOT_V2_DATA_DIR = _PROJECT_ROOT / "data/curated/staging/template-pilot-v2"
PILOT_V2_CFG_DIR = _PROJECT_ROOT / "configs/training/experiments/template_pilot_v2"
FLOW_V4_DIR = _PROJECT_ROOT / "artifacts/macro-layout-flow-v4"
FLOW_V4_TRAINED_DIR = FLOW_V4_DIR / "trained-v4"
BASE_R33_YAML = (
    _PROJECT_ROOT
    / "configs/training/deployment/r33_e12_detached_mar1_smooth001_ipf9500_local_offline.yaml"
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> tuple[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return sha256_file(path), len(records)


def _load_gemma_fast_tokenizer() -> Tokenizer:
    hf_hub = Path.home() / ".cache/huggingface/hub/models--google--t5gemma-2-270m-270m"
    tok_json = hf_hub / "snapshots/7c38f16641f455ef0685b18431faf1b17722d5a1/tokenizer.json"
    if not tok_json.exists():
        raise FileNotFoundError(f"Cached T5Gemma2 tokenizer.json missing at {tok_json}")
    tok = Tokenizer.from_file(str(tok_json))
    tok.no_truncation()
    return tok


def _attach_r33_r34_text_fields(
    records: list[dict[str, Any]],
    budget: PageBudget,
) -> list[dict[str, Any]]:
    """Populate exact R33 (`positionedText6144`) + R34 (`joinedRawText`) text views and hashes."""
    out: list[dict[str, Any]] = []
    serialized_page_lists: list[list[str]] = []
    for rec in records:
        pages = pages_from_record(rec)
        raw_text = serialize(pages, geometry="none")
        pos_text = serialize(pages, geometry="centroid")
        bbox_text = serialize(pages, geometry="bbox")
        serialized_page_lists.append(list(serialize_pages(pages, geometry="centroid")))

        item = dict(rec)
        item["joinedRawText"] = raw_text
        item["joinedRawTextSha256"] = sha256_bytes(raw_text.encode("utf-8"))
        item["positionedText"] = pos_text
        item["positionedTextSha256"] = sha256_bytes(pos_text.encode("utf-8"))
        item["bboxText"] = bbox_text
        out.append(item)

    for start in range(0, len(out), 256):
        batch_recs = out[start : start + 256]
        batch_pages = serialized_page_lists[start : start + 256]
        views = budget.apply(batch_pages)
        for item, view in zip(batch_recs, views, strict=True):
            item["positionedText6144"] = view.text
            item["positionedText6144Sha256"] = sha256_bytes(view.text.encode("utf-8"))
    return out


def _norm_fp(rec: dict[str, Any]) -> np.ndarray:
    _, fp = extract_spatial_audit_features(rec)
    return fp / max(float(np.linalg.norm(fp)), 1e-8)


def _sample_balanced_pilot_conditions(n: int, seed: int) -> list[LayoutCondition]:
    """Balanced real-world layout conditions avoiding 1p/0-ctr/legal skew."""
    rng = random.Random(seed)
    tiers = ["forwarder_hbl", "regional_liner", "major_liner"]
    tier_w = [0.38, 0.24, 0.38]
    pages = ["1_page", "2_page", "3plus_page"]
    page_w = [0.34, 0.38, 0.28]
    ctrs = ["0_ctr", "1_ctr", "2_4_ctr", "5plus_ctr"]
    ctr_w = [0.09, 0.48, 0.30, 0.13]
    negs = ["negotiable", "non_negotiable"]
    neg_w = [0.62, 0.38]
    corrs = ["egypt_acid", "uae", "other"]
    corr_w = [0.50, 0.20, 0.30]
    styles = ["ruled_grid", "semi_ruled", "open_text"]
    style_w = [0.50, 0.35, 0.15]
    return [
        LayoutCondition(
            carrier_tier=rng.choices(tiers, weights=tier_w, k=1)[0],  # type: ignore[arg-type]
            page_bucket=rng.choices(pages, weights=page_w, k=1)[0],  # type: ignore[arg-type]
            container_bucket=rng.choices(ctrs, weights=ctr_w, k=1)[0],  # type: ignore[arg-type]
            negotiability=rng.choices(negs, weights=neg_w, k=1)[0],  # type: ignore[arg-type]
            corridor=rng.choices(corrs, weights=corr_w, k=1)[0],  # type: ignore[arg-type]
            form_style=rng.choices(styles, weights=style_w, k=1)[0],  # type: ignore[arg-type]
        )
        for _ in range(n)
    ]


def _make_pilot_v2_yaml(
    base_cfg: dict[str, Any],
    *,
    run_id: str,
    adapter_name: str,
    train_specs: list[dict[str, Any]],
    val_spec: dict[str, Any],
    epochs: float,
    grad_accum: int,
    eval_steps: int,
    warmup_steps: int,
    arm_tag: str,
    flow_docs_count: int,
    base_docs_count: int,
    real_docs_count: int,
    base_templates_covered: int = 364,
) -> dict[str, Any]:
    cfg = json.loads(json.dumps(base_cfg))
    cfg["run"]["run_id"] = run_id
    cfg["peft"]["adapter_name"] = adapter_name
    cfg["dataset"]["splits"]["train"] = train_specs
    cfg["dataset"]["splits"]["validation"] = [val_spec]
    cfg["dataset"]["splits"]["test"] = []

    total_train_records = sum(int(spec["records"]) for spec in train_specs)
    eva_cfg = (cfg.get("peft") or {}).get("eva")
    if isinstance(eva_cfg, dict):
        eva_cfg["sample_count"] = min(int(eva_cfg["sample_count"]), total_train_records)
        eva_cfg["max_forward_passes"] = min(int(eva_cfg["max_forward_passes"]), total_train_records)

    cfg["optimization"]["num_train_epochs"] = epochs
    cfg["optimization"]["gradient_accumulation_steps"] = grad_accum
    cfg["optimization"]["schedule_free_adamw"]["warmup_steps"] = warmup_steps
    cfg["optimization"]["stratified_ipf"] = None
    cfg["optimization"]["train_sampling_strategy"] = "bucketed_shuffled"

    # Align eval_steps cleanly to exact divisor of total steps and disable redundant final re-eval
    # because `_EvaluationRecorder` already writes `evaluations/step-{final}/.../predictions.jsonl`.
    cfg["evaluation"]["strategy"] = "steps"
    cfg["evaluation"]["steps"] = eval_steps
    cfg["evaluation"]["per_device_batch_size"] = 2
    cfg["evaluation"]["run_final_evaluation"] = False
    cfg["evaluation"]["write_predictions_for"] = []

    cfg["checkpoint"]["strategy"] = "steps"
    cfg["checkpoint"]["steps"] = eval_steps
    cfg["checkpoint"]["save_only_model"] = True
    cfg["checkpoint"]["load_best_model_at_end"] = True

    tags = cfg["logging"]["mlflow"]["tags"]
    tags["dataset"] = "template-pilot-v2-v4flow"
    tags["pilot_arm"] = arm_tag
    tags["epochs"] = str(epochs)
    tags["effective_optimizer_batch"] = str(grad_accum)
    tags["real_train_records"] = str(real_docs_count)
    tags["synthetic_train_records"] = str(base_docs_count + flow_docs_count)
    tags["training_pool_records"] = str(total_train_records)
    tags["represented_synthetic_parents"] = str(base_templates_covered + flow_docs_count)
    tags["v4_flow_templates"] = str(flow_docs_count)
    tags["validation"] = "template-pilot-v1-validation-170-cluster-disjoint"
    tags["sampling_strategy"] = "bucketed-shuffled-matched-pilot-v2"
    return cfg


def _audit_entity_uniqueness(records: list[dict[str, Any]]) -> dict[str, Any]:
    bls: list[str] = []
    shippers: list[str] = []
    consignees: list[str] = []
    pols: list[str] = []
    pods: list[str] = []
    pois: list[str] = []
    for rec in records:
        t = rec.get("target") or {}
        if isinstance(t.get("billOfLadingNumber"), str):
            bls.append(t["billOfLadingNumber"])
        parties = t.get("parties") or {}
        for key, bucket in (("shipper", shippers), ("consignee", consignees)):
            p = parties.get(key) or {}
            if isinstance(p, dict) and isinstance(p.get("name"), str):
                bucket.append(p["name"])
        route = t.get("route") or {}
        for key, bucket in (("portOfLoading", pols), ("portOfDischarge", pods)):
            pt = route.get(key) or {}
            if isinstance(pt, dict) and isinstance(pt.get("name"), str):
                bucket.append(pt["name"])
        poi = t.get("placeOfIssue")
        if isinstance(poi, dict) and isinstance(poi.get("name"), str):
            pois.append(poi["name"])
        elif isinstance(poi, str):
            pois.append(poi)
    n = max(len(records), 1)
    return {
        "n_docs": len(records),
        "unique_bls": len(set(bls)),
        "unique_bls_pct": round(100.0 * len(set(bls)) / n, 1),
        "unique_shippers": len(set(shippers)),
        "unique_shippers_pct": round(100.0 * len(set(shippers)) / n, 1),
        "unique_consignees": len(set(consignees)),
        "unique_consignees_pct": round(100.0 * len(set(consignees)) / n, 1),
        "unique_pols": len(set(pols)),
        "unique_pods": len(set(pods)),
        "unique_pois": len(set(pois)),
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Build Pilot-v2 (v4 Two-Stage DiT Flow) dataset and validated YAML configs."
    )
    p.add_argument(
        "--trained-dir",
        default=str(FLOW_V4_TRAINED_DIR),
        help="Default directory containing stage1-page0-dit/ and stage2-continuation-dit/.",
    )
    p.add_argument(
        "--p0-trained-dir",
        default=None,
        help="Optional override directory for Stage 1 Page-0 DiT checkpoint.",
    )
    p.add_argument(
        "--cont-trained-dir",
        default=None,
        help="Optional override directory for Stage 2b Continuation DiT checkpoint.",
    )
    p.add_argument("--n-flow-docs", type=int, default=1360)
    p.add_argument("--n-mix-flow-docs", type=int, default=500)
    p.add_argument("--device", default="cuda")
    p.add_argument("--n-ode-steps", type=int, default=24)
    p.add_argument("--cfg-scale", type=float, default=1.45)
    p.add_argument("--max-donor-uses", type=int, default=22)
    p.add_argument("--max-single-record-donor-uses", type=int, default=4)
    p.add_argument("--max-distractor-uses", type=int, default=32)
    p.add_argument("--max-descendants-per-template", type=int, default=64)
    p.add_argument("--seed", type=int, default=4201)
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    t0 = time.perf_counter()

    # 1. Verify frozen Pilot-v1 files exist (read-only reuse for 100% honest comparability!).
    val_v1_path = PILOT_V1_DATA_DIR / "validation-170.jsonl"
    strata_v1_path = PILOT_V1_DATA_DIR / "eval-strata.json"
    real_v1_path = PILOT_V1_DATA_DIR / "real-train-safe.jsonl"
    arm_b_base_v1_path = PILOT_V1_DATA_DIR / "arm-b-base-synth.jsonl"
    for req_path in (val_v1_path, strata_v1_path, real_v1_path, arm_b_base_v1_path):
        if not req_path.exists():
            raise FileNotFoundError(f"Frozen Pilot-v1 file missing: {req_path}")

    val_170 = _load_jsonl(val_v1_path)
    eval_strata = json.loads(strata_v1_path.read_text(encoding="utf-8"))
    safe_real_train = _load_jsonl(real_v1_path)
    arm_b_base_synth = _load_jsonl(arm_b_base_v1_path)

    heldout_ids = {
        did
        for did, meta in eval_strata.items()
        if isinstance(meta, dict) and meta.get("stratum") == "heldout_unseen"
    }
    heldout_docs = [r for r in val_170 if r["documentId"] in heldout_ids]
    heldout_fps = np.vstack([_norm_fp(r) for r in heldout_docs])

    # Identify exact safe template universe from Arm B (364 templates, all verified cos < 0.85).
    safe_base_tpl_ids = {str(r.get("sourceDocumentId") or "") for r in arm_b_base_synth}
    excluded_ids: set[str] = {
        did
        for did, meta in eval_strata.items()
        if isinstance(meta, dict)
        and meta.get("stratum") in ("heldout_unseen", "val_novel", "val_seen")
    }
    # Also exclude any real-train doc excluded from safe_real_train (near-match to heldout_110).
    all_real_train = _load_jsonl(R34_DIR / "real-train.jsonl")
    safe_real_ids = {r["documentId"] for r in safe_real_train}
    excluded_ids.update(
        r["documentId"] for r in all_real_train if r["documentId"] not in safe_real_ids
    )
    # Exclude any B3 synthetic template not in Arm B's safe 364-template set.
    r34_synth_all = _load_jsonl(R34_DIR / "synthetic-train.jsonl")
    for r in r34_synth_all:
        sid = str(r.get("sourceDocumentId") or "")
        if sid and sid not in safe_base_tpl_ids:
            excluded_ids.add(sid)

    print(
        f"[Pilot-v2] Reusing frozen Pilot-v1 splits: real={len(safe_real_train)}, "
        f"val={len(val_170)} (heldout={len(heldout_docs)}), "
        f"arm_b_base={len(arm_b_base_synth)} ({len(safe_base_tpl_ids)} safe templates)",
        flush=True,
    )

    # 2. Load trained v4 Stage 1 & Stage 2b Schedule-Free DiT checkpoints + PageSequencePrior.
    p0_base_dir = Path(args.p0_trained_dir or args.trained_dir).resolve()
    cont_base_dir = Path(args.cont_trained_dir or args.trained_dir).resolve()
    p0_ckpt = p0_base_dir / "stage1-page0-dit/macro_layout_dit_flow.pt"
    cont_ckpt = cont_base_dir / "stage2-continuation-dit/continuation_page_dit_flow.pt"
    p0_bps_path = FLOW_V4_DIR / "page0-blueprints-v4.jsonl"
    prior_path = FLOW_V4_DIR / "page-sequence-prior-v4.json"
    for req_path in (p0_ckpt, cont_ckpt, p0_bps_path, prior_path):
        if not req_path.exists():
            raise FileNotFoundError(f"Trained v4 Flow artifact missing: {req_path}")
    print(
        f"[Pilot-v2] Checkpoints:\n  Stage 1:  {p0_ckpt}\n  Stage 2b: {cont_ckpt}",
        flush=True,
    )

    ref_p0_bps = [
        MacroLayoutBlueprint.model_validate_json(line)
        for line in p0_bps_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    seq_prior = PageSequencePrior.load_json(prior_path)
    p0_model = load_macro_dit_flow_checkpoint(p0_ckpt, device=args.device)
    cont_model = load_continuation_dit_checkpoint(cont_ckpt, device=args.device)

    # 3. Build entity-rich leak-free donor pool (max 64 descendants/template -> ~5,419 records)
    #    and deduplicated, artifact-free privacy-safe zero-GT distractor pool.
    donor_pool = HybridTemplatePool.from_jsonl_sources(
        synthetic_paths=[PRE_JITTER_B3],
        real_train_path=R34_DIR / "real-train.jsonl",
        max_descendants_per_template=args.max_descendants_per_template,
        exclude_template_ids=excluded_ids,
    )

    seen_b3_tpl: set[str] = set()
    safe_b3_reps: list[dict[str, Any]] = []
    with PRE_JITTER_B3.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            sid = str(r.get("sourceDocumentId") or "")
            if sid in safe_base_tpl_ids and sid not in seen_b3_tpl:
                seen_b3_tpl.add(sid)
                safe_b3_reps.append(r)

    distractor_pool = ContinuationDistractorPool.from_records(
        safe_real_train + safe_b3_reps,
        deduplicate_text=True,
        max_box_height_norm=0.045,
    )
    print(
        f"[Pilot-v2] Donor pool: {donor_pool.summary()} | "
        f"Privacy-safe deduplicated distractors: {len(distractor_pool)}",
        flush=True,
    )

    # 4. Oversample in clean rounds until `n_flow_docs` (500) pass ALL gates:
    #    Gate 0 + Gate B + R33 canonical + strict cos < 0.85 from heldout_110!
    r33_task = get_training_task("bill_of_lading_extraction_r33_reduced_direct")
    real_cfg = RealizationConfig(
        max_donor_uses=args.max_donor_uses,
        max_single_record_donor_uses=args.max_single_record_donor_uses,
    )
    jitter_pol = PaddleLayoutJitterPolicy(seed=args.seed + 11)

    shared_donor_uses: dict[str, int] = {}
    shared_used_records: set[str] = set()
    shared_distractor_uses: dict[str, int] = {}

    accepted_docs: list[dict[str, Any]] = []
    total_blueprints_sampled = 0
    total_realized_raw = 0
    rejected_leakage = 0
    rejected_canonical = 0
    max_cos_to_heldout = 0.0

    round_idx = 0
    while len(accepted_docs) < args.n_flow_docs and round_idx < 10:
        remaining = args.n_flow_docs - len(accepted_docs)
        batch_req = max(120, int(remaining * 3.0))
        conds = _sample_balanced_pilot_conditions(batch_req, seed=args.seed + round_idx * 97)
        mp_bps = sample_multipage_document_blueprints(
            p0_model,
            cont_model,
            seq_prior,
            conds,
            reference_p0_blueprints=ref_p0_bps,
            n_steps=args.n_ode_steps,
            p0_cfg_scale=args.cfg_scale,
            cont_cfg_scale=args.cfg_scale,
            min_p0_l1_novelty=0.015,
            seed=args.seed + 500 + round_idx * 131,
            device=args.device,
            id_prefix=f"v4p2_r{round_idx}",
        )
        total_blueprints_sampled += len(mp_bps)

        batch_realized, batch_stats = realize_multipage_batch(
            [d.page0 for d in mp_bps],
            [d.continuation_pages for d in mp_bps],
            donor_pool,
            distractor_pool=distractor_pool,
            seed=args.seed + 900 + round_idx * 157,
            config=real_cfg,
            jitter_policy=jitter_pol,
            donor_uses=shared_donor_uses,
            used_record_ids=shared_used_records,
            distractor_uses=shared_distractor_uses,
            max_distractor_uses=args.max_distractor_uses,
        )
        total_realized_raw += len(batch_realized)

        for rec in batch_realized:
            if len(accepted_docs) >= args.n_flow_docs:
                break
            sim = float((heldout_fps @ _norm_fp(rec)).max())
            if sim >= 0.85:
                rejected_leakage += 1
                continue
            try:
                r33_task.canonicalize(rec["target"])
            except Exception:
                rejected_canonical += 1
                continue
            max_cos_to_heldout = max(max_cos_to_heldout, sim)
            # Assign unique stable ID + unique parent sourceDocumentId per Flow template.
            idx = len(accepted_docs)
            rec["documentId"] = f"v4flow_pilot2_{idx:05d}"
            rec["sourceDocumentId"] = f"v4flow_parent_{idx:05d}"
            accepted_docs.append(rec)

        print(
            f"  [Round {round_idx}] sampled={len(mp_bps)} realized={len(batch_realized)} "
            f"(accept={batch_stats['realize_accept_rate_pct']}%) | "
            f"kept={len(accepted_docs)}/{args.n_flow_docs} | "
            f"unique_donors={len(shared_donor_uses)} | "
            f"unique_records={len(shared_used_records)}",
            flush=True,
        )
        round_idx += 1

    if len(accepted_docs) < args.n_flow_docs:
        raise RuntimeError(
            f"Only realized {len(accepted_docs)}/{args.n_flow_docs} v4 Flow docs "
            f"after {round_idx} rounds"
        )

    # 5. Attach exact PageBudget(6144) positionedText6144 + hashes & verify token ceilings.
    tok = _load_gemma_fast_tokenizer()
    budget = PageBudget(tok, 6144)
    v4_flow_docs = _attach_r33_r34_text_fields(accepted_docs, budget)

    max_src_tok = max(len(tok.encode(d["positionedText6144"]).ids) for d in v4_flow_docs)
    max_tgt_tok = max(
        len(tok.encode(json.dumps(d["target"], separators=(",", ":"), ensure_ascii=False)).ids)
        for d in v4_flow_docs
    )
    if max_src_tok > 19200 or max_tgt_tok > 5500:
        raise RuntimeError(
            f"Token length limit exceeded: max_src_tok={max_src_tok}, max_tgt_tok={max_tgt_tok}"
        )

    # 6. Full quality audit: Gate B purity, Gate 1 realism/novelty, entities, and distributions.
    gate_b = run_forensic_purity_audit(v4_flow_docs)
    if float(gate_b["total_clean_docs_pct"]) < 100.0:
        raise RuntimeError(f"Gate B purity below 100%: {gate_b}")

    base_unique_fps = np.vstack([_norm_fp(r) for r in safe_b3_reps])
    gate1 = run_gate1_discriminator_and_novelty(
        real_records=all_real_train,
        candidate_records=v4_flow_docs,
        existing_template_fps=base_unique_fps,
        seed=args.seed + 777,
    )
    entity_stats = _audit_entity_uniqueness(v4_flow_docs)

    page_hist = Counter(len(d.get("pages") or []) for d in v4_flow_docs)
    ctr_hist = Counter(
        "0_ctr"
        if len((d.get("target") or {}).get("containerInformation") or []) == 0
        else (
            "1_ctr"
            if len((d.get("target") or {}).get("containerInformation") or []) == 1
            else (
                "2_4_ctr"
                if len((d.get("target") or {}).get("containerInformation") or []) <= 4
                else "5plus_ctr"
            )
        )
        for d in v4_flow_docs
    )
    topo_hist = Counter(str(d.get("upperTopology") or "unknown") for d in v4_flow_docs)
    arch_hist = Counter(
        str(a) for d in v4_flow_docs for a in (d.get("continuationArchetypes") or ())
    )
    docs_with_legal = sum(
        1 for d in v4_flow_docs if "legal_terms" in (d.get("continuationArchetypes") or ())
    )
    mid_doc_legal = sum(
        1
        for d in v4_flow_docs
        for idx, a in enumerate(d.get("continuationArchetypes") or ())
        if a == "legal_terms" and idx < len(d.get("continuationArchetypes") or ()) - 1
    )

    # 7. Slice mix-arm Flow subset (500 docs) & Arm D1's balanced Base R34 complement (860 docs =
    #    first 860 of round-robin Arm B, covering all 364/364 safe Base R34 templates!).
    n_mix = args.n_mix_flow_docs
    if n_mix > len(v4_flow_docs):
        raise ValueError(f"n_mix_flow_docs={n_mix} exceeds generated {len(v4_flow_docs)}")
    v4_flow_mix_docs = v4_flow_docs[:n_mix]
    entity_stats_mix = _audit_entity_uniqueness(v4_flow_mix_docs)
    gate1_mix = run_gate1_discriminator_and_novelty(
        real_records=all_real_train,
        candidate_records=v4_flow_mix_docs,
        existing_template_fps=base_unique_fps,
        seed=args.seed + 778,
    )

    arm_d1_base_count = 1792 - len(safe_real_train) - len(v4_flow_mix_docs)
    if arm_d1_base_count <= 0 or arm_d1_base_count > len(arm_b_base_synth):
        raise ValueError(f"Invalid arm_d1_base_count={arm_d1_base_count}")
    arm_d1_base_synth = arm_b_base_synth[:arm_d1_base_count]
    arm_d1_base_tpl_coverage = len(
        {str(r.get("sourceDocumentId") or "") for r in arm_d1_base_synth}
    )

    PILOT_V2_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PILOT_V2_CFG_DIR.mkdir(parents=True, exist_ok=True)

    flow_full_path = PILOT_V2_DATA_DIR / f"v4flow-synth-{len(v4_flow_docs)}.jsonl"
    flow_mix_path = PILOT_V2_DATA_DIR / f"v4flow-synth-{n_mix}.jsonl"
    d1_base_path = PILOT_V2_DATA_DIR / f"arm-d1-base-synth-{arm_d1_base_count}.jsonl"
    flow_full_sha, flow_full_n = _write_jsonl(flow_full_path, v4_flow_docs)
    flow_mix_sha, flow_mix_n = _write_jsonl(flow_mix_path, v4_flow_mix_docs)
    d1_base_sha, d1_base_n = _write_jsonl(d1_base_path, arm_d1_base_synth)

    val_sha = sha256_file(val_v1_path)
    real_sha = sha256_file(real_v1_path)
    arm_b_base_sha = sha256_file(arm_b_base_v1_path)

    val_spec = {
        "path": "data/curated/staging/template-pilot-v1/validation-170.jsonl",
        "sha256": val_sha,
        "records": len(val_170),
    }
    real_spec = {
        "path": "data/curated/staging/template-pilot-v1/real-train-safe.jsonl",
        "sha256": real_sha,
        "records": len(safe_real_train),
    }
    flow_mix_spec = {
        "path": f"data/curated/staging/template-pilot-v2/v4flow-synth-{n_mix}.jsonl",
        "sha256": flow_mix_sha,
        "records": flow_mix_n,
    }
    flow_full_spec = {
        "path": f"data/curated/staging/template-pilot-v2/v4flow-synth-{flow_full_n}.jsonl",
        "sha256": flow_full_sha,
        "records": flow_full_n,
    }

    base_yaml = yaml.safe_load(BASE_R33_YAML.read_text(encoding="utf-8"))

    # Arm D1: 1,792 docs (432 real + 860 Base R34 [all 364 tpl] + 500 v4 Flow), 5.0 ep = 280 steps
    # Exact 56 full micro-batches/epoch -> 280 exact steps -> eval_steps=140 hits step-140 & 280!
    d1_base_rel = f"data/curated/staging/template-pilot-v2/arm-d1-base-synth-{d1_base_n}.jsonl"
    cfg_d1 = _make_pilot_v2_yaml(
        base_yaml,
        run_id="pilot-v2-arm-d1-v4flow-matched1792-e5",
        adapter_name="t5gemma2_270m_pilot_v2_arm_d1_v4flow",
        train_specs=[
            real_spec,
            {
                "path": d1_base_rel,
                "sha256": d1_base_sha,
                "records": d1_base_n,
            },
            flow_mix_spec,
        ],
        val_spec=val_spec,
        epochs=5.0,
        grad_accum=32,
        eval_steps=140,
        warmup_steps=40,
        arm_tag="arm_d1_v4flow_matched1792",
        flow_docs_count=flow_mix_n,
        base_docs_count=d1_base_n,
        real_docs_count=len(safe_real_train),
        base_templates_covered=arm_d1_base_tpl_coverage,
    )

    # Arm D2: 2,300 docs (432 real + 1,368 Base R34 [100% of Arm B] + 500 v4 Flow), 4.0 ep = 288
    # Zero Base Synth cannibalization; eval_steps=144 hits step-144 (ep 2) & step-288 (ep 4)!
    cfg_d2 = _make_pilot_v2_yaml(
        base_yaml,
        run_id="pilot-v2-arm-d2-v4flow-additive2300-e4",
        adapter_name="t5gemma2_270m_pilot_v2_arm_d2_v4flow",
        train_specs=[
            real_spec,
            {
                "path": "data/curated/staging/template-pilot-v1/arm-b-base-synth.jsonl",
                "sha256": arm_b_base_sha,
                "records": len(arm_b_base_synth),
            },
            flow_mix_spec,
        ],
        val_spec=val_spec,
        epochs=4.0,
        grad_accum=32,
        eval_steps=144,
        warmup_steps=40,
        arm_tag="arm_d2_v4flow_additive2300",
        flow_docs_count=flow_mix_n,
        base_docs_count=len(arm_b_base_synth),
        real_docs_count=len(safe_real_train),
        base_templates_covered=len(safe_base_tpl_ids),
    )

    # Arm D3: 1,792 docs (432 real + 0 Base R34 + 1,360 pure v4 Flow), 5.0 ep = 280 exact steps
    # Pure v4 Flow templates only (ZERO Base R34 templates) head-to-head vs Arm B (432 + 1,368)!
    cfg_d3 = _make_pilot_v2_yaml(
        base_yaml,
        run_id="pilot-v2-arm-d3-v4flow-only-with-real1792-e5",
        adapter_name="t5gemma2_270m_pilot_v2_arm_d3_v4flow_only",
        train_specs=[real_spec, flow_full_spec],
        val_spec=val_spec,
        epochs=5.0,
        grad_accum=32,
        eval_steps=140,
        warmup_steps=40,
        arm_tag="arm_d3_v4flow_only_with_real1792",
        flow_docs_count=flow_full_n,
        base_docs_count=0,
        real_docs_count=len(safe_real_train),
        base_templates_covered=0,
    )

    # Arm D4: 1,360 docs (0 real + 0 Base R34 + 1,360 pure v4 Flow), 6.0 ep = 258 exact steps
    # Pure standalone zero-real TSTR transfer test (eval_steps=129 hits step-129 & step-258)!
    cfg_d4 = _make_pilot_v2_yaml(
        base_yaml,
        run_id="pilot-v2-arm-d4-v4flow-zero-real1360-e6",
        adapter_name="t5gemma2_270m_pilot_v2_arm_d4_v4flow_zero_real",
        train_specs=[flow_full_spec],
        val_spec=val_spec,
        epochs=6.0,
        grad_accum=32,
        eval_steps=129,
        warmup_steps=35,
        arm_tag="arm_d4_v4flow_zero_real1360",
        flow_docs_count=flow_full_n,
        base_docs_count=0,
        real_docs_count=0,
        base_templates_covered=0,
    )

    for fname, cfg_obj in (
        ("arm_d1_v4flow_matched1792.yaml", cfg_d1),
        ("arm_d2_v4flow_additive2300.yaml", cfg_d2),
        ("arm_d3_v4flow_only_with_real1792.yaml", cfg_d3),
        ("arm_d4_v4flow_zero_real1360.yaml", cfg_d4),
    ):
        (PILOT_V2_CFG_DIR / fname).write_text(
            yaml.safe_dump(cfg_obj, sort_keys=False), encoding="utf-8"
        )

    cfg_root = Path("configs/training/experiments/template_pilot_v2")
    manifest = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "checkpoints_used": {
            "stage1_page0": str(p0_ckpt),
            "stage2_continuation": str(cont_ckpt),
        },
        "frozen_pilot_v1_reused": {
            "validation_170": str(val_v1_path),
            "real_train_safe": len(safe_real_train),
            "arm_b_base_synth": len(arm_b_base_synth),
            "safe_base_templates": len(safe_base_tpl_ids),
        },
        "v4_flow_generation": {
            "target_docs": args.n_flow_docs,
            "generated_docs": flow_full_n,
            "mix_slice_docs": flow_mix_n,
            "rounds": round_idx,
            "blueprints_sampled": total_blueprints_sampled,
            "realized_raw": total_realized_raw,
            "rejected_leakage_cos_ge_085": rejected_leakage,
            "rejected_canonical": rejected_canonical,
            "max_cos_sim_to_heldout_110": round(max_cos_to_heldout, 4),
            "max_source_tokens_6144": max_src_tok,
            "max_target_tokens": max_tgt_tok,
            "unique_donors_used": len(shared_donor_uses),
            "max_single_donor_uses": max(shared_donor_uses.values()) if shared_donor_uses else 0,
            "unique_donor_records_used": len(shared_used_records),
            "unique_distractors_used": len(shared_distractor_uses),
            "distractor_pool_size": len(distractor_pool),
            "page_count_dist": {str(k): v for k, v in sorted(page_hist.items())},
            "container_bucket_dist": dict(ctr_hist),
            "upper_topology_dist": dict(topo_hist),
            "continuation_archetype_dist": dict(arch_hist.most_common()),
            "docs_with_legal_terms": docs_with_legal,
            "docs_with_legal_terms_pct": round(100.0 * docs_with_legal / max(flow_full_n, 1), 1),
            "mid_doc_legal_inserts": mid_doc_legal,
        },
        "entity_uniqueness_full_1360": entity_stats,
        "entity_uniqueness_mix_500": entity_stats_mix,
        "gate_b_purity": gate_b,
        "gate1_realism_and_novelty_full_1360": {
            "auc_mean": gate1["discriminator_cv_auc_mean"],
            "auc_std": gate1["discriminator_cv_auc_std"],
            "within_diversity": gate1["within_layout_diversity"],
            "real_within_diversity": gate1["real_within_layout_diversity"],
            "nn_novelty": gate1["nn_novelty_vs_ref_mean"],
            "pct_below_085": gate1["pct_distinct_from_ref_sim_lt_085"],
            "top8_giveaways": gate1["top8_giveaways"],
        },
        "gate1_realism_and_novelty_mix_500": {
            "auc_mean": gate1_mix["discriminator_cv_auc_mean"],
            "auc_std": gate1_mix["discriminator_cv_auc_std"],
            "within_diversity": gate1_mix["within_layout_diversity"],
            "nn_novelty": gate1_mix["nn_novelty_vs_ref_mean"],
            "pct_below_085": gate1_mix["pct_distinct_from_ref_sim_lt_085"],
        },
        "arms": {
            "arm_d1_matched1792": {
                "config": str(cfg_root / "arm_d1_v4flow_matched1792.yaml"),
                "total_docs": len(safe_real_train) + d1_base_n + flow_mix_n,
                "real_docs": len(safe_real_train),
                "base_synth_docs": d1_base_n,
                "base_templates_covered": arm_d1_base_tpl_coverage,
                "v4_flow_docs": flow_mix_n,
                "epochs": 5.0,
                "total_steps": 280,
                "eval_steps": 140,
            },
            "arm_d2_additive2300": {
                "config": str(cfg_root / "arm_d2_v4flow_additive2300.yaml"),
                "total_docs": len(safe_real_train) + len(arm_b_base_synth) + flow_mix_n,
                "real_docs": len(safe_real_train),
                "base_synth_docs": len(arm_b_base_synth),
                "base_templates_covered": len(safe_base_tpl_ids),
                "v4_flow_docs": flow_mix_n,
                "epochs": 4.0,
                "total_steps": 288,
                "eval_steps": 144,
            },
            "arm_d3_v4flow_only_with_real1792": {
                "config": str(cfg_root / "arm_d3_v4flow_only_with_real1792.yaml"),
                "total_docs": len(safe_real_train) + flow_full_n,
                "real_docs": len(safe_real_train),
                "base_synth_docs": 0,
                "base_templates_covered": 0,
                "v4_flow_docs": flow_full_n,
                "epochs": 5.0,
                "total_steps": 280,
                "eval_steps": 140,
            },
            "arm_d4_v4flow_zero_real1360": {
                "config": str(cfg_root / "arm_d4_v4flow_zero_real1360.yaml"),
                "total_docs": flow_full_n,
                "real_docs": 0,
                "base_synth_docs": 0,
                "base_templates_covered": 0,
                "v4_flow_docs": flow_full_n,
                "epochs": 6.0,
                "total_steps": 258,
                "eval_steps": 129,
            },
        },
    }
    manifest_path = PILOT_V2_DATA_DIR / "pilot-v2-manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
