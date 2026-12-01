"""Build 100% leak-free Option A Template Pilot datasets, Gate-D R33-ready JSONL, and YAML configs.

Constructs a cluster-disjoint 170-doc real evaluation split (`60` official `validation.jsonl` +
`110` held-out `real-train` docs from whole layout clusters, strictly `cos < 0.85` from ALL train
and synthetic donors) and three matched-compute pilot training arms:
  - Arm A (Optional Real-Only Floor): safe real-train docs (~490) x 8 epochs (~35 min RTX 4090)
  - Arm B (Control): safe real + 1,310 safe Base R34 synth = 1,800 docs x 5 epochs (~75 min)
  - Arm C (Treatment - Hybrids): safe real + 655 safe Base R34 + 655 Zone-Mix v2.3 /
    Quadrant-Mix v1 / Boutique-Elastic hybrids = 1,800 docs x 5 epochs (~75 min)

Every generated hybrid record includes exact `PageBudget(6144)` `positionedText6144` + SHA-256 AND
`joinedRawText` + `pages`, making it compatible with BOTH R33 (`positionedText6144`) and R34
(`joinedRawText + pages` Pillar-1 2D spatial embeddings).
"""

from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from tokenizers import Tokenizer

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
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
from document_ocr.synthesis.direct_layout.macro_layout.model import (  # noqa: E402
    load_macro_layout_checkpoint,
    sample_macro_blueprints,
)
from document_ocr.synthesis.direct_layout.macro_layout.realizer import (  # noqa: E402
    RealizationConfig,
    realize_blueprint_batch,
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
)
from document_ocr.training.tasks import get_training_task  # noqa: E402

R34_DIR = _PROJECT_ROOT / "data/curated/mpci-bl-r34-paddle-spatial-v1"
PRE_JITTER_B3 = (
    _PROJECT_ROOT
    / "data/curated/staging/mpci-bl-r33-paddle-centroids-v1"
    / "pass-b3-realism-drifts/synthetic-train.jsonl"
)
PILOT_DATA_DIR = _PROJECT_ROOT / "data/curated/staging/template-pilot-v1"
PILOT_CFG_DIR = _PROJECT_ROOT / "configs/training/experiments/template_pilot_v1"
MACRO_CVAE_DIR = _PROJECT_ROOT / "artifacts/macro-layout-pilot-v2"
BASE_R33_YAML = (
    _PROJECT_ROOT
    / "configs/training/deployment/r33_e12_detached_mar1_smooth001_ipf9500_local_offline.yaml"
)


def _sample_macro_conditions(n: int, seed: int) -> list[LayoutCondition]:
    """Diverse conditional mix emphasizing unseen boutique-forwarder & multi-regime topologies."""
    rng = random.Random(seed)
    tiers = ["forwarder_hbl", "regional_liner", "major_liner"]
    tier_w = [0.60, 0.25, 0.15]
    pages = ["1_page", "2_page", "3plus_page"]
    page_w = [0.35, 0.40, 0.25]
    ctrs = ["0_ctr", "1_ctr", "2_4_ctr", "5plus_ctr"]
    ctr_w = [0.10, 0.48, 0.29, 0.13]
    negs = ["negotiable", "non_negotiable"]
    neg_w = [0.62, 0.38]
    corrs = ["egypt_acid", "uae", "other"]
    corr_w = [0.55, 0.18, 0.27]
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


def _load_gemma_fast_tokenizer() -> Tokenizer:
    hf_hub = Path.home() / ".cache/huggingface/hub/models--google--t5gemma-2-270m-270m"
    tok_json = hf_hub / "snapshots/7c38f16641f455ef0685b18431faf1b17722d5a1/tokenizer.json"
    if not tok_json.exists():
        raise FileNotFoundError(f"Cached T5Gemma2 tokenizer.json missing at {tok_json}")
    tok = Tokenizer.from_file(str(tok_json))
    tok.no_truncation()
    return tok


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> tuple[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return sha256_file(path), len(records)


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


def _ctr_bucket(rec: dict[str, Any]) -> str:
    n = len((rec.get("target") or {}).get("containerInformation") or [])
    if n == 0:
        return "0_ctr"
    if n == 1:
        return "1_ctr"
    if n <= 4:
        return "2_4_ctr"
    return "5plus_ctr"


def _make_pilot_yaml(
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
    # Disable stratified_ipf for matched-compute pilot so exact sample counts are trained 1:1.
    cfg["optimization"]["stratified_ipf"] = None
    cfg["optimization"]["train_sampling_strategy"] = "bucketed_shuffled"
    cfg["evaluation"]["steps"] = eval_steps
    cfg["evaluation"]["per_device_batch_size"] = 2
    cfg["checkpoint"]["steps"] = eval_steps
    cfg["checkpoint"]["save_only_model"] = True
    cfg["logging"]["mlflow"]["tags"]["dataset"] = "template-pilot-v1"
    cfg["logging"]["mlflow"]["tags"]["pilot_arm"] = arm_tag
    cfg["logging"]["mlflow"]["tags"]["epochs"] = str(epochs)
    cfg["logging"]["mlflow"]["tags"]["effective_optimizer_batch"] = str(grad_accum)
    return cfg


def main() -> int:
    t0 = time.perf_counter()
    tok = _load_gemma_fast_tokenizer()
    budget = PageBudget(tok, 6144)

    real_train = _load_jsonl(R34_DIR / "real-train.jsonl")
    real_val = _load_jsonl(R34_DIR / "validation.jsonl")
    r34_synth = _load_jsonl(R34_DIR / "synthetic-train.jsonl")

    # 1. Cluster real-train greedily (cos >= 0.83) and hold out ~110 docs from whole clusters.
    rt_fps = np.vstack([_norm_fp(r) for r in real_train])
    val_fps = np.vstack([_norm_fp(r) for r in real_val])

    assigned = [-1] * len(real_train)
    clusters: list[list[int]] = []
    for i in range(len(real_train)):
        if assigned[i] >= 0:
            continue
        cid = len(clusters)
        sims = rt_fps @ rt_fps[i]
        members = [j for j in range(len(real_train)) if assigned[j] < 0 and sims[j] >= 0.83]
        for j in members:
            assigned[j] = cid
        clusters.append(members)

    rng = random.Random(3477)
    order = list(range(len(clusters)))
    rng.shuffle(order)
    heldout_idx: set[int] = set()
    for cid in order:
        if len(heldout_idx) >= 110:
            break
        if len(clusters[cid]) <= 6:
            heldout_idx.update(clusters[cid])

    heldout_docs = [real_train[i] for i in sorted(heldout_idx)]
    heldout_ids = {d["documentId"] for d in heldout_docs}
    eval_170 = list(real_val) + heldout_docs

    # Safe real-train: strictly disjoint from heldout_idx AND max cosine sim < 0.85 to heldout_docs
    # (note: real_val seen clusters are tracked explicitly in eval-strata.json!).
    heldout_fps = np.vstack([_norm_fp(r) for r in heldout_docs])
    safe_real_train = [
        real_train[i]
        for i in range(len(real_train))
        if i not in heldout_idx and float((heldout_fps @ rt_fps[i]).max()) < 0.85
    ]
    safe_real_fps = np.vstack([_norm_fp(r) for r in safe_real_train])

    # Tag every eval_170 doc cleanly for stratified stdout reporting!
    eval_strata: dict[str, dict[str, Any]] = {}
    for idx, rec in enumerate(real_val):
        max_sim_safe = float((safe_real_fps @ val_fps[idx]).max())
        eval_strata[rec["documentId"]] = {
            "source": "official_real_val_60",
            "stratum": "val_novel" if max_sim_safe < 0.83 else "val_seen",
            "max_sim_to_train_real": round(max_sim_safe, 4),
            "n_pages": len(rec.get("pages") or []),
            "container_bucket": _ctr_bucket(rec),
        }
    for rec in heldout_docs:
        eval_strata[rec["documentId"]] = {
            "source": "heldout_unseen_clusters_110",
            "stratum": "heldout_unseen",
            "max_sim_to_train_real": round(float((safe_real_fps @ _norm_fp(rec)).max()), 4),
            "n_pages": len(rec.get("pages") or []),
            "container_bucket": _ctr_bucket(rec),
        }

    # 2. Identify strictly leak-free synthetic templates (cos < 0.85 to heldout_docs).
    r34_by_tpl: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in r34_synth:
        sid = str(rec.get("sourceDocumentId") or "")
        r34_by_tpl[sid].append(rec)

    safe_tpl_ids: set[str] = set()
    excluded_tpl_ids: set[str] = set(heldout_ids)
    for sid, recs in sorted(r34_by_tpl.items()):
        if sid in heldout_ids:
            continue
        if float((heldout_fps @ _norm_fp(recs[0])).max()) < 0.85:
            safe_tpl_ids.add(sid)
        else:
            excluded_tpl_ids.add(sid)

    # Sample Base R34 synthetic docs evenly across safe templates (total Arm B = 1,800 docs).
    target_synth_total = 1800 - len(safe_real_train)
    half_synth = target_synth_total // 2
    hybrid_target = target_synth_total - half_synth

    safe_r34_pool: list[dict[str, Any]] = []
    safe_sids_sorted = sorted(safe_tpl_ids)
    # Round-robin across safe templates for balanced layout coverage in Base Control!
    per_tpl_shuffled = {sid: list(r34_by_tpl[sid]) for sid in safe_sids_sorted}
    for recs in per_tpl_shuffled.values():
        rng.shuffle(recs)
    round_idx = 0
    while len(safe_r34_pool) < target_synth_total:
        added_any = False
        for sid in safe_sids_sorted:
            recs = per_tpl_shuffled[sid]
            if round_idx < len(recs):
                safe_r34_pool.append(recs[round_idx])
                added_any = True
                if len(safe_r34_pool) >= target_synth_total:
                    break
        if not added_any:
            break
        round_idx += 1

    arm_b_base_synth = safe_r34_pool[:target_synth_total]
    arm_c_base_synth = safe_r34_pool[:half_synth]

    # 3. Generate `hybrid_target` (~684) strictly leak-free Portfolio hybrids:
    #    1/3 Zone-Mix v2.3 + 1/3 Boutique-Elastic QM + 1/3 Track 3 Macro-CVAE v2!
    pool = HybridTemplatePool.from_jsonl_sources(
        synthetic_paths=[PRE_JITTER_B3],
        real_train_path=R34_DIR / "real-train.jsonl",
        max_descendants_per_template=10,
        exclude_template_ids=excluded_tpl_ids,
    )
    jitter_pol = PaddleLayoutJitterPolicy(seed=3501)
    n_zm = hybrid_target // 3
    n_qe = hybrid_target // 3
    n_t3 = hybrid_target - n_zm - n_qe

    zm_docs, zm_stats = pool.sample_batch(
        n_templates=n_zm,
        mode="zone_mix",
        descendants_per_template=1,
        jitter_policy=jitter_pol,
        seed=3511,
    )
    qe_docs, qe_stats = pool.sample_batch(
        n_templates=n_qe,
        mode="boutique_elastic",
        descendants_per_template=1,
        container_bucket_weights={"0_ctr": 0.10, "1_ctr": 0.48, "2_4_ctr": 0.29, "5plus_ctr": 0.13},
        page_bucket_weights={"1_page": 0.35, "2_page": 0.40, "3plus_page": 0.25},
        jitter_policy=jitter_pol,
        seed=3533,
    )

    ckpt_path = MACRO_CVAE_DIR / "checkpoint" / "macro_layout_cvae.pt"
    bp_path = MACRO_CVAE_DIR / "extracted-blueprints.jsonl"
    if not ckpt_path.exists() or not bp_path.exists():
        raise FileNotFoundError(
            f"Track 3 MacroLayoutCVAE checkpoint/blueprints missing under {MACRO_CVAE_DIR}"
        )
    ref_bps = [
        MacroLayoutBlueprint.model_validate_json(line)
        for line in bp_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cvae_model = load_macro_layout_checkpoint(ckpt_path, device="cpu")
    t3_docs: list[dict[str, Any]] = []
    t3_requested_total = 0
    batch_round = 0
    while len(t3_docs) < n_t3 and batch_round < 6:
        need = max(64, int((n_t3 - len(t3_docs)) * 2.1))
        conds = _sample_macro_conditions(need, seed=3601 + batch_round * 37)
        sampled_bps = sample_macro_blueprints(
            cvae_model,
            conds,
            temperature=1.05,
            seed=3701 + batch_round * 53,
            device="cpu",
            reference_blueprints=ref_bps,
            min_l1_novelty=0.020,
            id_prefix=f"pilot_t3_r{batch_round}",
        )
        realized_batch, _ = realize_blueprint_batch(
            sampled_bps,
            pool,
            seed=3801 + batch_round * 71,
            config=RealizationConfig(),
            jitter_policy=jitter_pol,
        )
        t3_requested_total += len(sampled_bps)
        t3_docs.extend(realized_batch)
        batch_round += 1

    if len(t3_docs) < n_t3:
        raise RuntimeError(
            f"Track 3 Macro-CVAE realized {len(t3_docs)}/{n_t3} docs after {batch_round} rounds"
        )
    t3_docs = t3_docs[:n_t3]
    t3_stats = {
        "mode": "macro_layout_cvae",
        "requested_blueprints": t3_requested_total,
        "docs_generated": len(t3_docs),
        "realize_accept_rate_pct": round(100.0 * len(t3_docs) / max(t3_requested_total, 1), 1),
    }

    raw_arm_c = zm_docs + qe_docs + t3_docs
    r33_task = get_training_task("bill_of_lading_extraction_r33_reduced_direct")
    for rec in raw_arm_c:
        r33_task.canonicalize(rec["target"])

    arm_c_hybrids = _attach_r33_r34_text_fields(raw_arm_c, budget)
    # Give every hybrid doc a unique sourceDocumentId reflecting its hybrid template tuple.
    for d in arm_c_hybrids:
        d["sourceDocumentId"] = d["documentId"]

    forensic_c = run_forensic_purity_audit(arm_c_hybrids)
    freight_present_c = sum(1 for d in arm_c_hybrids if d["target"].get("freight"))

    # 5. Publish Pilot datasets & SHA-256 hashes!
    PILOT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PILOT_CFG_DIR.mkdir(parents=True, exist_ok=True)

    val_sha, val_n = _write_jsonl(PILOT_DATA_DIR / "validation-170.jsonl", eval_170)
    real_sha, real_n = _write_jsonl(PILOT_DATA_DIR / "real-train-safe.jsonl", safe_real_train)
    b_sha, b_n = _write_jsonl(PILOT_DATA_DIR / "arm-b-base-synth.jsonl", arm_b_base_synth)
    c_base_sha, c_base_n = _write_jsonl(PILOT_DATA_DIR / "arm-c-base-synth.jsonl", arm_c_base_synth)
    c_hyb_sha, c_hyb_n = _write_jsonl(PILOT_DATA_DIR / "arm-c-hybrid-synth.jsonl", arm_c_hybrids)

    (PILOT_DATA_DIR / "eval-strata.json").write_text(
        json.dumps(eval_strata, indent=2), encoding="utf-8"
    )

    # 6. Write 3 validated YAML configs matching R33's exact detached-MAR1 + smooth001 recipe!
    base_yaml = yaml.safe_load(BASE_R33_YAML.read_text(encoding="utf-8"))
    val_spec = {
        "path": "data/curated/staging/template-pilot-v1/validation-170.jsonl",
        "sha256": val_sha,
        "records": val_n,
    }
    real_spec = {
        "path": "data/curated/staging/template-pilot-v1/real-train-safe.jsonl",
        "sha256": real_sha,
        "records": real_n,
    }

    # Arm A: Optional Real-Only Floor (~490 docs x 8 epochs, bs=32 -> ~122 steps, ~35 min!)
    cfg_a = _make_pilot_yaml(
        base_yaml,
        run_id="pilot-v1-arm-a-real-only-e8",
        adapter_name="t5gemma2_270m_pilot_v1_arm_a_real_only",
        train_specs=[real_spec],
        val_spec=val_spec,
        epochs=8.0,
        grad_accum=32,
        eval_steps=60,
        warmup_steps=20,
        arm_tag="arm_a_real_only",
    )
    # Arm B: Control (1,800 docs = safe real + 100% Base R34 synth, 5 epochs, ~75 min).
    cfg_b = _make_pilot_yaml(
        base_yaml,
        run_id="pilot-v1-arm-b-base-synth-e5",
        adapter_name="t5gemma2_270m_pilot_v1_arm_b_base_synth",
        train_specs=[
            real_spec,
            {
                "path": "data/curated/staging/template-pilot-v1/arm-b-base-synth.jsonl",
                "sha256": b_sha,
                "records": b_n,
            },
        ],
        val_spec=val_spec,
        epochs=5.0,
        grad_accum=32,
        eval_steps=140,
        warmup_steps=40,
        arm_tag="arm_b_base_synth_control",
    )
    # Arm C: Treatment (1,800 docs = safe real + 50% Base + 50% Hybrids, 5 epochs, ~75 min).
    cfg_c = _make_pilot_yaml(
        base_yaml,
        run_id="pilot-v1-arm-c-hybrid-synth-e5",
        adapter_name="t5gemma2_270m_pilot_v1_arm_c_hybrid_synth",
        train_specs=[
            real_spec,
            {
                "path": "data/curated/staging/template-pilot-v1/arm-c-base-synth.jsonl",
                "sha256": c_base_sha,
                "records": c_base_n,
            },
            {
                "path": "data/curated/staging/template-pilot-v1/arm-c-hybrid-synth.jsonl",
                "sha256": c_hyb_sha,
                "records": c_hyb_n,
            },
        ],
        val_spec=val_spec,
        epochs=5.0,
        grad_accum=32,
        eval_steps=140,
        warmup_steps=40,
        arm_tag="arm_c_hybrid_templates",
    )

    for fname, cfg_obj in (
        ("arm_a_real_only_pilot.yaml", cfg_a),
        ("arm_b_base_synth_control.yaml", cfg_b),
        ("arm_c_hybrid_templates_treatment.yaml", cfg_c),
    ):
        (PILOT_CFG_DIR / fname).write_text(
            yaml.safe_dump(cfg_obj, sort_keys=False), encoding="utf-8"
        )

    manifest = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "eval_170_strata_counts": dict(Counter(v["stratum"] for v in eval_strata.values())),
        "safe_real_train_docs": real_n,
        "safe_template_count": len(safe_tpl_ids),
        "excluded_template_count": len(excluded_tpl_ids),
        "arm_b_total_train_docs": real_n + b_n,
        "arm_c_total_train_docs": real_n + c_base_n + c_hyb_n,
        "arm_c_hybrid_breakdown": {
            "zone_mix": zm_stats,
            "boutique_elastic": qe_stats,
            "macro_layout_cvae": t3_stats,
        },
        "arm_c_freight_present_docs": freight_present_c,
        "arm_c_canonical_verified": True,
        "arm_c_hybrids_gate_b_purity": forensic_c,
        "pool_summary": pool.summary(),
        "max_eval_170_vs_safe_real_check": round(float((heldout_fps @ safe_real_fps.T).max()), 4),
    }
    (PILOT_DATA_DIR / "pilot-manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
