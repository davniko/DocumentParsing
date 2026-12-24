"""Reusable Pillar 1 Donor-Free Scaled Batch Generator, OCR Runner, and 5-Gate Validator.

Three clean phases respecting separate PyTorch vs. PaddleOCR environments:
  1. `--phase generate`: Sample `N` fresh multi-page Flow blueprints + R35 scenarios matching
     Real-600 marginals + donor-free LLM phrase bank -> compile print-grade HTML across all 15
     CSS/structural engines (strictly CPU-safe via CUDA_VISIBLE_DEVICES='').
  2. `--phase ocr`: Render HTML -> PDF via headless Chromium in WSL -> rasterize at sampled DPI
     (165-220) with digital / scan / photocopy profiles -> run pinned production PP-OCRv6
     across N parallel workers -> emit canonical PaddlePage JSONL + annotated PNG previews.
  3. `--phase audit`: Execute all 5 quantitative validation gates against Real-600, Real-Val-60,
     Old Donor-Reflow Synthetic, and Old Donor-Warped Flow:
       - Gate-0: Exact post-OCR R35 target leaf grounding survival
       - Gate-1: 19-feature spatial realism + 5-fold CV L2 discriminator ROC-AUC + 2D novelty
       - Gate A: Unseen-layout coverage delta on strictly unseen Real-Val-60
       - Gate B: Automated forensic purity audit
       - Gate C: Pure-NumPy TSTR (Train-on-Synth -> Test-on-Real) surrogate transfer Macro-F1
"""

from __future__ import annotations

import argparse
import base64
import collections
import contextlib
import io
import json
import math
import multiprocessing
import os
import queue
import random
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from document_ocr.hashing import (  # noqa: E402
    canonical_json_bytes,
    canonical_json_sha256,
    sha256_bytes,
    sha256_file,
)
from document_ocr.spatial_inputs.paddle import pages_from_record  # noqa: E402
from document_ocr.synthesis.direct_layout.boxed_bounds import (  # noqa: E402
    BOXED_FIT_JS,
    BOXED_MARKER,
)
from document_ocr.synthesis.direct_layout.continuation_bounds import (  # noqa: E402
    CONTINUATION_FIT_JS,
    CONTINUATION_MARKER,
)
from document_ocr.synthesis.direct_layout.jinja_bounds import (  # noqa: E402
    JINJA_FIT_JS,
    JINJA_MARKER,
)
from document_ocr.synthesis.direct_layout.post_ocr_align import (  # noqa: E402
    align_r35_target_to_ocr,
    audit_r35_verbatim_and_contradictions,
)
from document_ocr.synthesis.evidence import lineage  # noqa: E402
from document_ocr.synthesis.evidence.plausibility import (  # noqa: E402
    authored_constraint_findings,
    plausibility_findings,
)

FLOW_V5 = REPO_ROOT / "artifacts" / "macro-layout-flow-v5"
S1_CKPT = FLOW_V5 / "trained-v5-pure-cfm" / "stage1-page0-dit" / "macro_layout_dit_flow.pt"
S2_CKPT = FLOW_V5 / "trained-v5-pure-cfm" / "stage2-continuation-dit" / "continuation_page_dit_flow.pt"
PRIOR_PATH = FLOW_V5 / "page-sequence-prior-v4.json"
R34_DIR = REPO_ROOT / "data" / "curated" / "mpci-bl-r34-paddle-spatial-v1"

_ALNUM = re.compile(r"[^a-z0-9]")


def _norm(s: str) -> str:
    return _ALNUM.sub("", s.lower())


# ---------------------------------------------------------------------------
# Phase 1: Flow Sampling + Realistic R35 Scenarios + 15-Theme HTML Compilation
# ---------------------------------------------------------------------------


def run_phase_generate(
    out_dir: Path,
    n_docs: int,
    base_seed: int,
    *,
    llm_linguistics: bool = False,
    llm_model: str = "openai/gpt-6-luna",
    llm_reasoning: str = "minimal",
    llm_concurrency: int = 24,
    llm_temperature: float = 0.85,
    llm_cache_path: Path | None = None,
    jinja_pool_dir: Path | None = None,
    large_carrier_ratio: float = 0.0,
    large_carrier_pool_dir: Path | None = None,
    large_carrier_brand_swap_prob: float = 0.15,
    complementary_tare: bool = False,
    section_seal_style: bool = False,
    s1_ckpt: Path | None = None,
    s2_ckpt: Path | None = None,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from document_ocr.synthesis.direct_layout.flow_typography import (
        prepare_page0_flow_slots,
    )
    from document_ocr.synthesis.direct_layout.html_realizer import (
        THEMES,
        compile_flow_document_to_html,
        load_carrier_phrase_bank,
        verify_page0_slots_non_overlapping,
    )
    from document_ocr.synthesis.direct_layout.macro_layout.continuation_flow import (
        load_continuation_dit_checkpoint,
        sample_multipage_document_blueprints,
    )
    from document_ocr.synthesis.direct_layout.macro_layout.continuation_schema import (
        PageSequencePrior,
    )
    from document_ocr.synthesis.direct_layout.macro_layout.flow_model import (
        load_macro_dit_flow_checkpoint,
    )
    from document_ocr.synthesis.direct_layout.r35_scenario_sampler import (
        sample_r35_document_spec,
    )

    if not (0.0 <= float(large_carrier_ratio) <= 1.0):
        raise ValueError(f"large_carrier_ratio must be in [0.0, 1.0], got {large_carrier_ratio!r}")
    lc_pool_entries: tuple[Any, ...] = ()
    eff_lc_pool_dir: Path | None = None
    if large_carrier_ratio > 0.0:
        from document_ocr.synthesis.direct_layout.engines.large_carrier_profiles import (
            DEFAULT_LARGE_CARRIER_POOL_DIR,
            load_large_carrier_template_pool,
            sample_large_carrier_document_spec,
        )

        eff_lc_pool_dir = large_carrier_pool_dir or DEFAULT_LARGE_CARRIER_POOL_DIR
        lc_pool_entries = load_large_carrier_template_pool(eff_lc_pool_dir)
        print(
            f"[Phase 1: Generate] R37 Dual-Pool ACTIVE: large_carrier_ratio={large_carrier_ratio:.2f} "
            f"| brand_swap_prob={large_carrier_brand_swap_prob:.2f} "
            f"| lc_templates={len(lc_pool_entries)} ({eff_lc_pool_dir})",
            flush=True,
        )

    t0 = time.perf_counter()
    html_dir = out_dir / "html"
    html_dir.mkdir(parents=True, exist_ok=True)
    pb = load_carrier_phrase_bank()

    eff_s1 = s1_ckpt or S1_CKPT
    eff_s2 = s2_ckpt or S2_CKPT
    print(
        f"[Phase 1: Generate] Loading Stage 1 ({eff_s1.parent.parent.name}) & Stage 2b Flow checkpoints on CPU...",
        flush=True,
    )
    s1_model = load_macro_dit_flow_checkpoint(eff_s1, device="cpu")
    s2_model = load_continuation_dit_checkpoint(eff_s2, device="cpu")
    prior = PageSequencePrior.load_json(PRIOR_PATH)

    from document_ocr.training.tasks import get_training_task

    r35_task = get_training_task("bill_of_lading_extraction_r35_reduced_direct")

    # Guarantee stratified coverage across all 24 CSS themes on Boutique docs, and exact balanced stride for Large-Carrier
    theme_cycle = list(THEMES.values())
    boutique_idx = 0
    specs_buf: list[tuple[int, Any, Any, dict[str, Any], dict[str, Any]]] = []
    explicit_archs: list[tuple[str, ...] | None] = []
    shipments: list[str] = []
    sampled_targets: list[dict[str, Any]] = []
    arch_rng = random.Random(base_seed + 777)
    for idx in range(n_docs):
        doc_seed = base_seed + idx * 17
        shipments.append(lineage.shipment_id(doc_seed))
        use_lc = bool(
            large_carrier_ratio > 0.0
            and int(math.floor((idx + 1) * large_carrier_ratio)) > int(math.floor(idx * large_carrier_ratio))
        )
        if use_lc:
            forced_theme = None
            cond, scenario, render_meta = sample_large_carrier_document_spec(
                seed=doc_seed,
                pool_entries=lc_pool_entries,
                phrase_bank=pb,
                pool_dir=eff_lc_pool_dir,
                brand_swap_prob=large_carrier_brand_swap_prob,
            )
        else:
            forced_theme = theme_cycle[boutique_idx] if boutique_idx < len(theme_cycle) else None
            boutique_idx += 1
            style_ov = forced_theme.form_style if forced_theme is not None else None
            cond, scenario, render_meta = sample_r35_document_spec(
                seed=doc_seed, phrase_bank=pb, form_style_override=style_ov
            )
            render_meta.setdefault("pool_kind", "boutique")
        # Strict R35 schema gate: fail loudly if any scenario violates BillOfLadingR35DirectTarget!
        scenario["target"] = r35_task.canonicalize(scenario["target"])
        sampled_targets.append(scenario["target"])
        pref_pg = render_meta.get("preferred_total_pages")
        if pref_pg == 5:
            explicit_archs.append(
                arch_rng.choice(
                    [
                        ("tabular_ctr_cargo", "party_cargo_cont", "goods_desc_cont", "legal_terms"),
                        ("tabular_ctr_cargo", "goods_desc_cont", "freight_schedule", "legal_terms"),
                        ("party_cargo_cont", "mixed_continuation", "freight_schedule", "legal_terms"),
                    ]
                )
            )
        elif pref_pg == 4:
            explicit_archs.append(
                arch_rng.choice(
                    [
                        ("tabular_ctr_cargo", "goods_desc_cont", "legal_terms"),
                        ("party_cargo_cont", "freight_schedule", "legal_terms"),
                        ("goods_desc_cont", "mixed_continuation", "legal_terms"),
                    ]
                )
            )
        elif cond.container_bucket == "5plus_ctr" and cond.page_bucket != "1_page":
            # Ensure 5+ container docs always get at least one cargo/container continuation sheet
            if cond.page_bucket == "3plus_page":
                explicit_archs.append(
                    arch_rng.choice(
                        [
                            ("tabular_ctr_cargo", "legal_terms"),
                            ("tabular_ctr_cargo", "goods_desc_cont"),
                            ("party_cargo_cont", "legal_terms"),
                        ]
                    )
                )
            else:
                explicit_archs.append(
                    arch_rng.choice([("tabular_ctr_cargo",), ("party_cargo_cont",), ("goods_desc_cont",)])
                )
        else:
            # Let Stage-2a PageSequencePrior sample authentic real-corpus multi-page sequences!
            explicit_archs.append(None)
        specs_buf.append((doc_seed, forced_theme, cond, scenario, render_meta))

    llm_summary: dict[str, Any] | None = None
    if llm_linguistics:
        from document_ocr.synthesis.direct_layout.r35_llm_linguistics import (
            complete_r35_linguistics_batch,
        )

        print(
            f"[Phase 1: LLM Linguistics] Refreshing {n_docs} scenarios via {llm_model} "
            f"(reasoning={llm_reasoning}, concurrency={llm_concurrency})...",
            flush=True,
        )
        updated_scenarios, llm_stats = complete_r35_linguistics_batch(
            [(row[0], row[3], row[4]) for row in specs_buf],
            model=llm_model,
            reasoning_effort=llm_reasoning,
            concurrency=llm_concurrency,
            temperature=llm_temperature,
            cache_path=llm_cache_path or (out_dir / "llm_linguistics_cache.jsonl"),
            summary_path=out_dir / "llm_linguistics_summary.json",
        )
        llm_summary = llm_stats.to_summary_dict()
        new_specs_buf: list[tuple[int, Any, Any, dict[str, Any], dict[str, Any]]] = []
        for (doc_seed, forced_theme, cond, _old_sc, render_meta), upd_sc in zip(
            specs_buf, updated_scenarios, strict=True
        ):
            # Re-verify strict BillOfLadingR35DirectTarget after LLM linguistic merge!
            upd_sc["target"] = r35_task.canonicalize(upd_sc["target"])
            new_specs_buf.append((doc_seed, forced_theme, cond, upd_sc, render_meta))
        specs_buf = new_specs_buf
        print(
            f"[Phase 1: LLM Linguistics DONE] cost=${llm_summary['total_cost_usd']:.4f} "
            f"(${llm_summary['cost_per_doc_usd']:.6f}/doc | 11k_proj=${llm_summary['projected_11000_raw_10k_clean_usd']:.2f}) | "
            f"val_retries={llm_summary['n_validation_retries']} net_retries={llm_summary['n_transport_retries']} | "
            f"wall={llm_summary['wall_seconds']:.1f}s",
            flush=True,
        )

    print(f"[Phase 1: Generate] Batched Flow ODE sampling {n_docs} multi-page blueprints...", flush=True)
    flow_options = dict(n_steps=24, p0_cfg_scale=1.2, cont_cfg_scale=1.2, seed=base_seed + 1000)
    mp_bps = sample_multipage_document_blueprints(
        s1_model,
        s2_model,
        prior,
        [row[2] for row in specs_buf],
        explicit_archetypes_per_doc=explicit_archs,
        **flow_options,
        device="cpu",
        id_prefix="pillar1_batch",
    )

    manifest_rows: list[dict[str, Any]] = []
    pool_kind_counts: collections.Counter[str] = collections.Counter()
    lc_carrier_counts: collections.Counter[str] = collections.Counter()
    engine_counts: collections.Counter[str] = collections.Counter()
    theme_counts: collections.Counter[str] = collections.Counter()
    frt_counts: collections.Counter[str] = collections.Counter()
    cargo_counts: collections.Counter[str] = collections.Counter()
    scan_counts: collections.Counter[str] = collections.Counter()
    total_pages = 0

    with lineage.write_rows(out_dir / lineage.GENERATION_FILE) as write_generation:
        for idx, ((doc_seed, forced_theme, _cond, scenario, render_meta), mp_bp) in enumerate(
            zip(specs_buf, mp_bps, strict=True)
        ):
            overlaps = verify_page0_slots_non_overlapping(prepare_page0_flow_slots(mp_bp.page0))
            if overlaps:
                raise RuntimeError(
                    f"Flow slot preparation invariant violated on doc {idx}: {overlaps}"
                )

            scenario_opts = dict(scenario.get("render_options") or {})
            scenario_opts["scan_profile"] = str(render_meta["scan_profile"])
            if complementary_tare:
                # This contrast is part of the reproducible layout, never a new shipment.
                scenario_opts["complementary_tare"] = True
            if section_seal_style:
                scenario_opts["section_seal_style"] = True
            if jinja_pool_dir is not None and not scenario_opts.get("jinja_pool_dir"):
                scenario_opts["jinja_pool_dir"] = str(jinja_pool_dir)
            scenario_with_scan = {**scenario, "render_options": scenario_opts}
            # Snapshot the effective plan before rendering. These identifiers never
            # enter the scenario, render RNG, HTML, labels, or training records.
            draw = {
                "schema_version": 1,
                "shipment_id": shipments[idx],
                "batch": {
                    "base_seed": base_seed,
                    "index": idx,
                    "count": n_docs,
                    "archetype_seed": base_seed + 777,
                    "pool_kind": render_meta["pool_kind"],
                    "large_carrier_ratio": large_carrier_ratio,
                    "large_carrier_brand_swap_prob": large_carrier_brand_swap_prob,
                },
                "linguistics": {
                    "model": llm_model, "reasoning_effort": llm_reasoning,
                    "temperature": llm_temperature,
                } if llm_linguistics else None,
                "sampled_target": sampled_targets[idx],
                "sampled_target_sha256": canonical_json_sha256(sampled_targets[idx]),
                "target_sha256": canonical_json_sha256(scenario["target"]),
                "changes": lineage.changes(sampled_targets[idx], scenario["target"]),
                "plan": {
                    "scenario_seed": doc_seed,
                    "renderer_seed": doc_seed + 2000,
                    "condition": _cond.model_dump(mode="json"),
                    "explicit_archetypes": explicit_archs[idx],
                    "flow": flow_options,
                    "prior_seed": flow_options["seed"] + 101,
                    "continuation_seeds": [
                        flow_options["seed"] + 1000 * p for p in range(1, mp_bp.n_pages)
                    ],
                    "page0": mp_bp.page0.model_dump(mode="json"),
                    "continuation_pages": [
                        bp.model_dump(mode="json") for bp in mp_bp.continuation_pages
                    ],
                    "theme_override": asdict(forced_theme) if forced_theme else None,
                    "render_options": json.loads(canonical_json_bytes(scenario_opts)),
                },
                "scan": {
                    "dpi": render_meta["dpi"],
                    "profile": render_meta["scan_profile"],
                },
            }
            html_str, html_meta = compile_flow_document_to_html(
                mp_bp.page0,
                mp_bp.continuation_pages,
                scenario_with_scan,
                seed=doc_seed + 2000,
                theme_override=forced_theme,
                phrase_bank=pb,
            )
            # The proposal can include an unfillable manifest. Retain the
            # original Flow plan above, but bind scan seeds to actual sheets.
            draw["scan"]["page_seeds"] = [
                doc_seed + 31 * p for p in range(html_meta["total_pages"])
            ]
            draw.update(lineage.draw_ids(draw))
            doc_id = (
                f"P1_{idx + 1:04d}_{html_meta['theme']}_{html_meta['total_pages']}p_"
                f"{render_meta['scan_profile']}"
            )
            html_path = html_dir / f"{doc_id}.html"
            html_bytes = html_str.encode("utf-8")
            html_path.write_bytes(html_bytes)

            pool_kind_counts[str(render_meta.get("pool_kind") or "boutique")] += 1
            if render_meta.get("large_carrier_id"):
                lc_carrier_counts[str(render_meta["large_carrier_id"])] += 1
            engine_counts[str(html_meta.get("structural_engine") or "flow_boxed_liner")] += 1
            theme_counts[html_meta["theme"]] += 1
            frt_counts[html_meta["freight_band_mode"]] += 1
            cargo_counts[html_meta["cargo_table_mode"]] += 1
            scan_counts[render_meta["scan_profile"]] += 1
            total_pages += int(html_meta["total_pages"])

            # Row partitions and tare exist only in the effective render plan.
            # Bind this independent check before OCR can edit any target value.
            html_meta["authored_conflicts"] = list(authored_constraint_findings(
                scenario["target"], draw["plan"]["render_options"]
            ))
            manifest_rows.append(
                {
                    "documentId": doc_id,
                    "seed": doc_seed,
                    "html_rel": f"html/{doc_id}.html",
                    "render_meta": render_meta,
                    "html_meta": html_meta,
                    "target": scenario["target"],
                }
            )
            if draw["target_sha256"] != canonical_json_sha256(scenario["target"]):
                raise ValueError(f"Renderer mutated the supplied target for {doc_id}")
            write_generation({
                **draw,
                "documentId": doc_id,
                "manifest_row_sha256": canonical_json_sha256(manifest_rows[-1]),
                "html_sha256": sha256_bytes(html_bytes),
            })
            if (idx + 1) % max(1, min(16, n_docs // 4 or 1)) == 0 or idx + 1 == n_docs:
                print(
                    f"  [{idx + 1:3d}/{n_docs}] total_pages={total_pages} "
                    f"elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

    manifest_path = out_dir / "batch_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "n_docs": n_docs,
                "total_pages": total_pages,
                "base_seed": base_seed,
                "llm_linguistics": llm_summary,
                "pool_kind_counts": dict(pool_kind_counts),
                "large_carrier_counts": dict(lc_carrier_counts),
                "large_carrier_ratio": float(large_carrier_ratio),
                "large_carrier_brand_swap_prob": float(large_carrier_brand_swap_prob),
                "theme_counts": dict(theme_counts),
                "freight_band_counts": dict(frt_counts),
                "cargo_table_counts": dict(cargo_counts),
                "scan_profile_counts": dict(scan_counts),
                "documents": manifest_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(
        f"[DONE Phase 1 in {time.perf_counter() - t0:.1f}s] {n_docs} docs ({total_pages} pages)\n"
        f"  pools={dict(pool_kind_counts)} | lc_carriers={len(lc_carrier_counts)} | engines={dict(engine_counts)}\n"
        f"  themes={len(theme_counts)}/{len(THEMES)} | freight_modes={dict(frt_counts)}\n"
        f"  cargo_modes={dict(cargo_counts)} | scan_profiles={dict(scan_counts)}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Phase 2: Headless Chromium HTML -> PDF -> Varied DPI/Scan PNG -> PP-OCRv6
# ---------------------------------------------------------------------------


def _apply_scan_profile(
    img: Any, *, profile: str, seed: int, receipt: dict[str, Any] | None = None
) -> Any:
    from PIL import Image, ImageEnhance, ImageFilter

    if receipt is not None:
        receipt.update(profile=profile, seed=seed, rotation_ccw_degrees=0.0, jpeg_quality=None)
    if profile == "digital":
        return img
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)

    if profile == "noisy_scan_fax":
        # Authentic lower-DPI skewed office scan / fax degradation (broadens OCR conf spread!)
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        # Subtle linear illumination shading across the page
        h_px, w_px = gray.shape
        grad_x = np.linspace(rng.uniform(0.93, 1.0), rng.uniform(0.93, 1.0), w_px, dtype=np.float32)
        grad_y = np.linspace(rng.uniform(0.95, 1.0), rng.uniform(0.94, 1.0), h_px, dtype=np.float32)
        shaded = gray * grad_y[:, None] * grad_x[None, :]
        tint = np.array(
            [rng.uniform(0.95, 0.99), rng.uniform(0.95, 0.99), rng.uniform(0.92, 0.97)],
            dtype=np.float32,
        )
        arr = np.clip(shaded[:, :, None] * tint[None, None, :], 0, 255).astype(np.uint8)
        out = Image.fromarray(arr)
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(1.08, 1.24))
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.94, 1.02))
        angle = rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 1.25)
        out = out.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(240, 240, 238))
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.38, 0.56)))
        arr2 = np.asarray(out, dtype=np.float32)
        noise = np_rng.normal(0.0, rng.uniform(4.8, 7.6), size=arr2.shape).astype(np.float32)
        out = Image.fromarray(np.clip(arr2 + noise, 0, 255).astype(np.uint8))
        q = rng.randint(65, 76)
    elif profile == "photocopy":
        # Authentic high-contrast monochrome/warm-gray photocopy degradation
        gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        tint = np.array(
            [rng.uniform(0.96, 0.99), rng.uniform(0.96, 0.99), rng.uniform(0.94, 0.98)],
            dtype=np.float32,
        )
        arr = np.clip(gray[:, :, None] * tint[None, None, :], 0, 255).astype(np.uint8)
        out = Image.fromarray(arr)
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(1.06, 1.18))
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.95, 1.02))
        angle = rng.choice([-1.0, 1.0]) * rng.uniform(0.30, 0.72)
        out = out.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(244, 244, 242))
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.28, 0.45)))
        arr2 = np.asarray(out, dtype=np.float32)
        noise = np_rng.normal(0.0, rng.uniform(3.0, 5.2), size=arr2.shape).astype(np.float32)
        out = Image.fromarray(np.clip(arr2 + noise, 0, 255).astype(np.uint8))
        q = rng.randint(78, 86)
    else:
        tint = np.array(
            [rng.uniform(0.975, 1.0), rng.uniform(0.975, 0.998), rng.uniform(0.955, 0.995)],
            dtype=np.float32,
        )
        out = Image.fromarray(np.clip(arr * tint, 0, 255).astype(np.uint8))
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.92, 1.05))
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.96, 1.01))
        angle = rng.choice([-1.0, 1.0]) * rng.uniform(0.18, 0.55)
        out = out.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(248, 248, 245))
        out = out.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.22, 0.40)))
        arr2 = np.asarray(out, dtype=np.float32)
        noise = np_rng.normal(0.0, rng.uniform(2.0, 3.8), size=arr2.shape).astype(np.float32)
        out = Image.fromarray(np.clip(arr2 + noise, 0, 255).astype(np.uint8))
        q = rng.randint(84, 92)

    if receipt is not None:
        receipt.update(rotation_ccw_degrees=angle, jpeg_quality=q)
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=q)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# ---------------------------------------------------------------------------
# Minimal zero-dependency RFC 6455 WebSocket + persistent Chromium CDP renderer
# ---------------------------------------------------------------------------


class _SimpleCDPWebSocket:
    """Minimal RFC 6455 text WebSocket client for localhost Chrome DevTools Protocol."""

    def __init__(self, ws_url: str, timeout: float = 60.0) -> None:
        if not ws_url.startswith("ws://"):
            raise ValueError(f"Unsupported CDP WebSocket URL: {ws_url!r}")
        rest = ws_url[5:]
        host_port, path = rest.split("/", 1)
        path = "/" + path
        host, port_s = host_port.split(":")
        port = int(port_s)
        self.sock = socket.create_connection((host, port), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(req.encode("ascii"))
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("CDP WebSocket handshake closed unexpectedly")
            buf += chunk
        header, self._buf = buf.split(b"\r\n\r\n", 1)
        if b"101" not in header.split(b"\r\n", 1)[0]:
            raise RuntimeError(f"CDP WebSocket upgrade rejected: {header[:200]!r}")

    def _recv_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self.sock.recv(max(65536, n - len(self._buf)))
            if not chunk:
                raise EOFError("CDP WebSocket connection closed")
            self._buf += chunk
        out = self._buf[:n]
        self._buf = self._buf[n:]
        return out

    def send_text(self, text: str) -> None:
        payload = text.encode("utf-8")
        mask = os.urandom(4)
        n = len(payload)
        hdr = bytearray([0x81])
        if n < 126:
            hdr.append(0x80 | n)
        elif n < 65536:
            hdr.append(0x80 | 126)
            hdr.extend(struct.pack("!H", n))
        else:
            hdr.append(0x80 | 127)
            hdr.extend(struct.pack("!Q", n))
        hdr.extend(mask)
        # Mask CDP's HTML and measurement scripts in place, four bytes at a
        # time. Reading both words in native order preserves the wire bytes.
        offset = len(hdr)
        hdr.extend(payload)
        words = np.frombuffer(hdr, dtype=np.uint32, count=n // 4, offset=offset)
        words ^= np.frombuffer(mask, dtype=np.uint32)[0]
        for i in range(n - n % 4, n):
            hdr[offset + i] ^= mask[i % 4]
        self.sock.sendall(hdr)

    def recv_text(self) -> str:
        chunks: list[bytes] = []
        while True:
            b1, b2 = self._recv_exact(2)
            fin = (b1 & 0x80) != 0
            opcode = b1 & 0x0F
            masked = (b2 & 0x80) != 0
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]
            mask = self._recv_exact(4) if masked else b""
            data = self._recv_exact(length)
            if masked:
                data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
            if opcode == 0x8:
                raise EOFError("CDP WebSocket close frame received")
            if opcode == 0x9:
                continue
            chunks.append(data)
            if fin:
                return b"".join(chunks).decode("utf-8")

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self.sock.close()


class _PersistentChromiumCDP:
    """Single long-lived headless Chromium process converting HTML -> PDF over CDP.

    Verified bit-exact (46/46 pages, 3,383/3,383 OCR lines) against cold subprocess
    `chromium-browser --print-to-pdf`, at ~5.6x higher throughput.
    """

    def __init__(self, worker_idx: int, chrome_tmp: Path) -> None:
        self.worker_idx = worker_idx
        self.prof_dir = chrome_tmp / f"cdp_prof_{worker_idx}"
        self.proc: subprocess.Popen[bytes] | None = None
        self.ws: _SimpleCDPWebSocket | None = None
        self._msg_id = 0
        self._frame_id = ""
        self.last_jinja_fit: dict[str, Any] | None = None
        self.last_boxed_fit: dict[str, Any] | None = None
        self.last_continuation_fits: list[dict[str, Any]] = []
        self._start()

    def _start(self) -> None:
        self.close()
        shutil.rmtree(self.prof_dir, ignore_errors=True)
        self.prof_dir.mkdir(parents=True, exist_ok=True)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

        self.proc = subprocess.Popen(
            [
                "chromium-browser",
                "--headless",
                "--disable-gpu",
                "--no-sandbox",
                "--disable-extensions",
                "--disable-background-networking",
                f"--user-data-dir={self.prof_dir}",
                f"--remote-debugging-port={port}",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        ws_url = ""
        deadline = time.perf_counter() + 25.0
        while time.perf_counter() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"Chromium CDP worker {self.worker_idx} exited early (rc={self.proc.returncode})"
                )
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/json/list", timeout=1.0) as resp:
                    targets = json.loads(resp.read().decode("utf-8"))
                page_targets = [
                    t for t in targets if t.get("type") == "page" and t.get("webSocketDebuggerUrl")
                ]
                if page_targets:
                    ws_url = str(page_targets[0]["webSocketDebuggerUrl"])
                    break
            except Exception:
                time.sleep(0.08)
        if not ws_url:
            self.close()
            raise RuntimeError(f"Chromium CDP worker {self.worker_idx} failed to open port {port}")

        self.ws = _SimpleCDPWebSocket(ws_url, timeout=60.0)
        self._msg_id = 0
        self._cdp_call("Page.enable")
        # Measurements and printing must use the same CSS media queries.
        self._cdp_call("Emulation.setEmulatedMedia", {"media": "print"})
        tree = self._cdp_call("Page.getFrameTree")
        self._frame_id = str(tree["frameTree"]["frame"]["id"])

    def _cdp_call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        assert self.ws is not None
        self._msg_id += 1
        cid = self._msg_id
        self.ws.send_text(json.dumps({"id": cid, "method": method, "params": params or {}}))
        while True:
            msg = json.loads(self.ws.recv_text())
            if msg.get("id") == cid:
                if "error" in msg:
                    raise RuntimeError(f"CDP {method} failed: {msg['error']}")
                return msg.get("result") or {}

    def load_print_document(self, html_text: str) -> None:
        self.last_jinja_fit = None
        self.last_boxed_fit = None
        self.last_continuation_fits = []
        self._cdp_call(
            "Page.setDocumentContent",
            {"frameId": self._frame_id, "html": html_text},
        )

    def evaluate_print_layout(self, expression: str) -> Any:
        """Evaluate trusted measurement code on the loaded page and await its JSON value."""
        reply = self._cdp_call(
            "Runtime.evaluate",
            {"expression": expression, "awaitPromise": True, "returnByValue": True},
        )
        if "exceptionDetails" in reply:
            error = reply["exceptionDetails"]
            detail = error.get("exception", {}).get("description") or error["text"]
            raise RuntimeError(f"Print layout evaluation failed: {detail}")
        if "value" not in reply["result"]:
            raise ValueError("Print layout evaluation requires a JSON result")
        return reply["result"]["value"]

    def fit_jinja_page(self) -> dict[str, Any]:
        """Fit the loaded first page once, before printing or further observation."""
        if self.last_jinja_fit is not None:
            raise RuntimeError("Jinja fit already applied to this document")
        report = self.evaluate_print_layout(JINJA_FIT_JS)
        if not isinstance(report, dict) or report["index"] != 0:
            raise ValueError("Invalid Jinja print receipt")
        self.last_jinja_fit = report
        return report

    def print_loaded_pdf(self, pdf_dst: Path) -> None:
        """Print the measured DOM without navigating or discarding layout changes."""
        pdf_res = self._cdp_call(
            "Page.printToPDF",
            {
                "printBackground": True,
                "preferCSSPageSize": True,
                "displayHeaderFooter": False,
                "marginTop": 0,
                "marginBottom": 0,
                "marginLeft": 0,
                "marginRight": 0,
            },
        )
        pdf_dst.write_bytes(base64.b64decode(pdf_res["data"]))

    def render_html_to_pdf(self, html_text: str, pdf_dst: Path) -> Path:
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                self.load_print_document(html_text)
                if BOXED_MARKER in html_text:
                    report = self.evaluate_print_layout(BOXED_FIT_JS)
                    if not isinstance(report, dict) or report["index"] != 0:
                        raise ValueError("Invalid boxed cover print measurement")
                    self.last_boxed_fit = report
                if JINJA_MARKER in html_text:
                    self.fit_jinja_page()
                if CONTINUATION_MARKER in html_text:
                    self.last_continuation_fits = self.evaluate_print_layout(CONTINUATION_FIT_JS)
                self.print_loaded_pdf(pdf_dst)
                return pdf_dst
            except Exception as exc:
                last_err = exc
                if attempt < 2:
                    self._start()
        raise RuntimeError(
            f"Chromium CDP worker {self.worker_idx} failed rendering {pdf_dst.name}: {last_err}"
        ) from last_err

    def close(self) -> None:
        if self.ws is not None:
            self.ws.close()
            self.ws = None
        if self.proc is not None:
            proc = self.proc
            self.proc = None
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, 9)
                except OSError:
                    proc.kill()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    pass
        shutil.rmtree(self.prof_dir, ignore_errors=True)


def _rasterize_doc_pdf(
    doc_row: dict[str, Any],
    pdf_path: Path,
    img_dir: Path,
    *,
    image_format: str = "PNG",
    unlink_pdf: bool = False,
    receipts: list[dict[str, Any]] | None = None,
) -> list[tuple[str, int, int]]:
    import pypdfium2 as pdfium

    doc_id = doc_row["documentId"]
    rmeta = doc_row["render_meta"]
    dpi = int(rmeta.get("dpi", 200))
    profile = str(rmeta.get("scan_profile", "digital"))
    seed = int(doc_row["seed"])
    ext = "bmp" if image_format.upper() == "BMP" else "png"

    pdf_sha = sha256_file(pdf_path) if receipts is not None else None
    pdf = pdfium.PdfDocument(str(pdf_path))
    scale = dpi / 72.0
    pages_out: list[tuple[str, int, int]] = []
    try:
        for p_idx in range(len(pdf)):
            page = pdf[p_idx]
            pil_img = page.render(scale=scale).to_pil().convert("RGB")
            transform: dict[str, Any] = {}
            pil_img = _apply_scan_profile(
                pil_img, profile=profile, seed=seed + p_idx * 31, receipt=transform
            )
            if receipts is not None:
                # PDFium rounds each rendered dimension up to a pixel. Preserve
                # both measured frames, then the actual centered PIL rotation.
                receipts.append({
                    **transform,
                    "source": "chromium_pdf",
                    "pdf_sha256": pdf_sha,
                    "pdf_points": list(page.get_size()),
                    "pdf_rotation_cw_degrees": page.get_rotation(),
                    "dpi": dpi,
                    "raster_size": list(pil_img.size),
                    "rotation_center_px": [pil_img.width / 2, pil_img.height / 2],
                    "expand": False,
                })
            img_path = img_dir / f"{doc_id}_p{p_idx}.{ext}"
            if ext == "bmp":
                pil_img.save(img_path, format="BMP")
            else:
                pil_img.save(img_path, format="PNG", compress_level=1)
            pages_out.append((str(img_path), pil_img.width, pil_img.height))
    finally:
        pdf.close()
        if unlink_pdf:
            pdf_path.unlink(missing_ok=True)
    return pages_out


def _rasterize_doc_pdf_worker(
    args_tuple: tuple[dict[str, Any], str, str, str, bool],
) -> tuple[str, list[tuple[str, int, int]], list[dict[str, Any]]]:
    doc_row, pdf_s, img_dir_s, image_format, unlink_pdf = args_tuple
    receipts: list[dict[str, Any]] = []
    images = _rasterize_doc_pdf(
        doc_row,
        Path(pdf_s),
        Path(img_dir_s),
        image_format=image_format,
        unlink_pdf=unlink_pdf,
        receipts=receipts,
    )
    return doc_row["documentId"], images, receipts


def _draw_overlay(png_path: Path, regions: list[dict[str, Any]], dst_path: Path) -> None:
    from PIL import Image, ImageDraw

    base = Image.open(png_path).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for r in regions:
        x1, y1, x2, y2 = r["box"]
        draw.rectangle([x1, y1, x2, y2], outline=(22, 163, 74, 210), fill=(34, 197, 94, 24), width=2)
    merged = Image.alpha_composite(base, overlay).convert("RGB")
    if merged.width > 1150:
        ratio = 1150.0 / merged.width
        merged = merged.resize((1150, int(merged.height * ratio)), Image.Resampling.LANCZOS)
    merged.save(dst_path, format="PNG", optimize=True)


def _build_paddle_settings(device: str, cpu_threads: int) -> Any:
    from document_ocr.paddle_ocr.config import ModelSpec, PaddleSettings

    return PaddleSettings(
        device=device,
        cpu_threads=cpu_threads,
        enable_mkldnn=False,
        mkldnn_cache_capacity=4,
        models_directory=str(REPO_ROOT / "data" / "models" / "paddle-ocr"),
        detection=ModelSpec(
            name="PP-OCRv6_medium_det",
            repository="PaddlePaddle/PP-OCRv6_medium_det",
            revision="8e0f56fb2ef86b461d99cfc7ac5c137738985f61",
        ),
        recognition=ModelSpec(
            name="PP-OCRv6_medium_rec",
            repository="PaddlePaddle/PP-OCRv6_medium_rec",
            revision="e5a92bcbc5cc1b494628e458d267778f0704fd7c",
        ),
        document_orientation=None,
        document_unwarping=None,
        textline_orientation=None,
        recognition_batch_size=32,
        orientation_batch_size=16,
        detection_limit_side_len=64,
        detection_limit_type="min",
        detection_max_side_limit=3500,
        detection_threshold=0.3,
        detection_box_threshold=0.6,
        detection_unclip_ratio=1.5,
        recognition_score_threshold=0.0,
        return_word_boxes=False,
    )


def _ocr_queue_worker(
    worker_id: int,
    n_ocr_workers: int,
    task_q: Any,
    result_q: Any,
    device: str,
    cpu_threads: int,
    preview_dir_s: str,
    unlink_raster: bool,
) -> None:
    """Persistent GPU/CPU PP-OCRv6 worker consuming rasterized pages from `task_q`.

    Uses production `PaddleBackend` (verifying runtime/model identity) and calls
    `engine.predict_iter` + `normalize_result` directly in memory without redundant
    transient `native.json` writes. Hash each raster before unlink and preserve native order.
    """
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif device.startswith("gpu:"):
        # Hard-cap each worker's Paddle arena so multi-worker GPU runs never overflow physical
        # VRAM into Windows WDDM shared memory over PCIe (benchmarked: 13.8 GB @ 92% GPU util, w=3).
        os.environ.setdefault("FLAGS_allocator_strategy", "auto_growth")
        os.environ.setdefault("FLAGS_fraction_of_gpu_memory_to_use", "0.05")
        os.environ.setdefault("FLAGS_eager_delete_tensor_gb", "0.0")
        os.environ.setdefault("FLAGS_fast_eager_deletion_mode", "1")
        default_cap_mb = 5500 if n_ocr_workers >= 3 else 7500
        os.environ.setdefault("FLAGS_gpu_memory_limit_mb", str(default_cap_mb))
    os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

    from document_ocr.paddle_ocr.backend import PaddleBackend, normalize_result

    preview_dir = Path(preview_dir_s)
    backend: PaddleBackend | None = None
    try:
        backend = PaddleBackend(_build_paddle_settings(device=device, cpu_threads=cpu_threads))
        while True:
            item = task_q.get()
            if item is None:
                break
            doc_id, p_idx, img_str, pw, ph, save_preview = item
            t_p = time.perf_counter()
            img_p = Path(img_str)
            raster_sha = sha256_file(img_p)
            it = iter(backend.engine.predict_iter(str(img_p)))
            res_obj = next(it, None)
            extra_obj = next(it, None)
            if res_obj is None or extra_obj is not None:
                raise ValueError(f"Expected exactly 1 OCR page for {img_p}, got unexpected count")
            if "error" in res_obj:
                raise ValueError(f"PaddleOCR failed on {img_p}: {res_obj['error']}")
            native = res_obj.json["res"]
            coord_arr = res_obj["doc_preprocessor_res"]["output_img"]
            h_img, w_img = coord_arr.shape[:2]
            res = normalize_result(native, w_img, h_img)
            dt_s = time.perf_counter() - t_p
            if (pw, ph) != (w_img, h_img):
                raise ValueError(f"OCR coordinate frame changed for {doc_id} page {p_idx}")
            page, observation = lineage.observe_page(res, p_idx, raster_sha)
            regions = page["regions"]
            if save_preview:
                _draw_overlay(img_p, regions, preview_dir / f"{doc_id}_p{p_idx}_ocr.png")
            if unlink_raster:
                img_p.unlink(missing_ok=True)
            result_q.put(
                (
                    "ok",
                    {
                        "doc_id": doc_id,
                        "page": page,
                        "observation": observation,
                        "seconds": dt_s,
                    },
                )
            )
    except BaseException as exc:
        result_q.put(("err", f"OCR worker {worker_id} failed: {type(exc).__name__}: {exc}"))
    finally:
        if backend is not None:
            backend.close()
        result_q.put(("done", worker_id))


# Keep the previous 60s collector + 30s process grace as a *no-progress*
# allowance. Poll for dead children within a second while waiting for capacity.
_OCR_STALL_SECONDS = 90.0
_OCR_POLL_SECONDS = 1.0


def _check_ocr_workers(workers: list[Any], errors: list[str], *, pending: bool) -> None:
    if errors:
        raise RuntimeError("; ".join(errors))
    codes = [p.exitcode for p in workers]
    if any(code not in (0, None) for code in codes) or (pending and None not in codes):
        raise RuntimeError(f"OCR workers exited before completion: {codes}")


def _enqueue_ocr(task_q: Any, item: Any, workers: list[Any], errors: list[str]) -> None:
    # A slow page can keep the queue full even for the final shutdown signal.
    # A successful put itself proves queue progress, so time each wait separately.
    if errors:
        raise RuntimeError("; ".join(errors))
    deadline = time.monotonic() + _OCR_STALL_SECONDS
    while True:
        try:
            task_q.put(item, timeout=_OCR_POLL_SECONDS)
            return
        except queue.Full:
            _check_ocr_workers(workers, errors, pending=True)
            if time.monotonic() >= deadline:
                raise TimeoutError("OCR task queue stopped making progress") from None


def _drain_workers(
    collector: threading.Thread, workers: list[Any], results: list[Any], errors: list[str]
) -> None:
    completed = len(results)
    deadline = time.monotonic() + _OCR_STALL_SECONDS
    while collector.is_alive():
        collector.join(timeout=_OCR_POLL_SECONDS)
        _check_ocr_workers(workers, errors, pending=False)
        if completed != len(results):
            completed = len(results)
            deadline = time.monotonic() + _OCR_STALL_SECONDS
        elif collector.is_alive() and time.monotonic() >= deadline:
            raise TimeoutError("OCR result collection stopped making progress")
    if errors:
        raise RuntimeError("; ".join(errors))
    for proc in workers:
        proc.join(timeout=30)
        if proc.exitcode != 0:
            raise RuntimeError(f"OCR worker failed to exit cleanly: {proc.exitcode}")


def run_phase_ocr(
    out_dir: Path,
    preview_dir: Path,
    *,
    device: str,
    n_workers: int,
    cpu_threads: int,
    preview_limit: int,
    reuse_pngs: bool = False,
    stress_template_pool: bool = False,
) -> None:
    if device == "gpu":
        device = "gpu:0"
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    t0 = time.perf_counter()
    manifest = json.loads((out_dir / "batch_manifest.json").read_text(encoding="utf-8"))
    docs = manifest["documents"]
    if len(docs) != manifest["n_docs"] or len({d["documentId"] for d in docs}) != len(docs):
        raise ValueError("Missing or repeated documents before OCR")
    if stress_template_pool:
        if not reuse_pngs:
            for doc in docs:
                html_path = out_dir / doc["html_rel"]
                if not html_path.is_file():
                    raise FileNotFoundError(f"Missing candidate stress HTML before OCR: {html_path}")
        print(
            f"[Phase 2 STRESS MODE] Offline template-pool stress OCR on {len(docs)} docs "
            "(no capture_lineage written; PDF page overflows recorded for selector rejection).",
            flush=True,
        )
    else:
        generations = lineage.read_lineage(out_dir, lineage.GENERATION_FILE)
        for i, (doc, generation) in enumerate(zip(docs, generations, strict=True)):
            lineage.verify_generation(doc, generation)
            batch = generation["batch"]
            if (
                batch["index"] != i
                or batch["count"] != len(docs)
                or batch["base_seed"] != manifest["base_seed"]
            ):
                raise ValueError(f"Unexpected draw position at {i}")
            if not reuse_pngs and sha256_file(out_dir / doc["html_rel"]) != generation["html_sha256"]:
                raise ValueError(f"Generated HTML changed before capture at {i}")
    settings_sha = canonical_json_sha256(
        _build_paddle_settings(device, cpu_threads).model_dump(mode="json")
    )
    transforms: dict[tuple[str, int], dict[str, Any]] = {}

    # Stage transient PDF/BMP/OCR scratch on fast native Linux ext4 under $HOME (not /tmp, since
    # Ubuntu snap Chromium runs in a private /tmp namespace!) to avoid WSL2 9P NTFS overhead.
    use_tmp_scratch = not reuse_pngs
    tmp_scratch_root = (
        Path.home() / ".cache" / "pillar1_r35_work" / f"{out_dir.name}_pid{os.getpid()}"
        if use_tmp_scratch
        else out_dir
    )
    pdf_dir = tmp_scratch_root / "pdf"
    img_dir = tmp_scratch_root / "png"
    chrome_tmp = Path.home() / "pillar1_batch_chrome_tmp" / f"{out_dir.name}_pid{os.getpid()}"
    if use_tmp_scratch:
        for stale_d in (pdf_dir, img_dir, tmp_scratch_root / "ocr_tmp"):
            if stale_d.is_dir():
                shutil.rmtree(stale_d)
    for d in (pdf_dir, img_dir, preview_dir, chrome_tmp):
        d.mkdir(parents=True, exist_ok=True)

    n_ocr_workers = max(1, min(int(n_workers), max(1, len(docs))))
    ctx = multiprocessing.get_context("spawn")
    task_q: Any = ctx.Queue(maxsize=96)
    result_q: Any = ctx.Queue()

    print(
        f"[Phase 2 PIPELINED] {len(docs)} docs | launching {n_ocr_workers} persistent PP-OCRv6 workers "
        f"(device={device}, threads/worker={cpu_threads}) overlapped with CDP PDF + rasterization...",
        flush=True,
    )
    workers = [
        ctx.Process(
            target=_ocr_queue_worker,
            args=(
                wid,
                n_ocr_workers,
                task_q,
                result_q,
                device,
                cpu_threads,
                str(preview_dir),
                use_tmp_scratch,
            ),
        )
        for wid in range(n_ocr_workers)
    ]
    all_ocr_res: list[dict[str, Any]] = []
    worker_errors: list[str] = []
    expected_pages = sum(int(d["html_meta"]["total_pages"]) for d in docs)
    stop_collecting = threading.Event()

    def _collect_results() -> None:
        done_workers = 0
        while done_workers < n_ocr_workers and not stop_collecting.is_set():
            try:
                kind, payload = result_q.get(timeout=_OCR_POLL_SECONDS)
            except queue.Empty:
                continue
            if kind == "ok":
                # Keep the native polygons compact until publication in manifest order.
                payload["observation"] = canonical_json_bytes(payload["observation"])
                all_ocr_res.append(payload)
                done_n = len(all_ocr_res)
                if done_n <= 8 or done_n % 50 == 0 or done_n == expected_pages:
                    pg_o = payload["page"]
                    regs = pg_o["regions"]
                    mean_c = float(np.mean([r["score"] for r in regs])) if regs else 0.0
                    elap = time.perf_counter() - t0
                    print(
                        f"  [OCR {done_n:4d}/{expected_pages}] {payload['doc_id']:<48} "
                        f"p{pg_o['index']} regs={len(regs):3d} conf={mean_c:.4f} "
                        f"({payload['seconds']:.2f}s | elap={elap:.1f}s)",
                        flush=True,
                    )
            elif kind == "err":
                worker_errors.append(str(payload))
                return
            elif kind == "done":
                done_workers += 1
            else:
                raise ValueError(f"Unknown OCR worker message: {kind!r}")

    def _collector_loop() -> None:
        try:
            _collect_results()
        except Exception as exc:
            worker_errors.append(f"OCR collector failed: {type(exc).__name__}: {exc}")

    collector = threading.Thread(target=_collector_loop, daemon=True)

    enqueued_pages = 0
    actual_page_counts: dict[str, int] = {}
    try:
        for proc in workers:
            proc.start()
        collector.start()
        if reuse_pngs:
            from PIL import Image

            print(f"[Phase 2a/2b] Reusing existing rasterized PNGs in {img_dir}...", flush=True)
            for d_idx, doc in enumerate(docs):
                did = doc["documentId"]
                n_pgs = int(doc["html_meta"]["total_pages"])
                actual_page_counts[did] = n_pgs
                for p_idx in range(n_pgs):
                    png_p = img_dir / f"{did}_p{p_idx}.png"
                    if not png_p.is_file():
                        raise FileNotFoundError(f"--reuse-pngs missing expected PNG: {png_p}")
                    with Image.open(png_p) as im:
                        pw, ph = im.size
                    transforms[did, p_idx] = {"source": "reused_png", "raster_size": [pw, ph]}
                    save_prev = (p_idx == 0) and (d_idx < preview_limit)
                    item = (did, p_idx, str(png_p), pw, ph, save_prev)
                    _enqueue_ocr(task_q, item, workers, worker_errors)
                    enqueued_pages += 1
        else:
            # Overlap 4 persistent Chromium CDP workers + 12-proc lossless BMP rasterizer
            # in streaming waves of 24 docs so GPU OCR workers start consuming within ~2s!
            n_cdp = min(4, max(1, len(docs)))
            rast_workers = min(12, max(1, (os.cpu_count() or 8) - 4), max(1, len(docs)))
            img_fmt = "BMP" if use_tmp_scratch else "PNG"
            doc_idx_map = {doc["documentId"]: d_idx for d_idx, doc in enumerate(docs)}
            cdp_renderers = [_PersistentChromiumCDP(i, chrome_tmp) for i in range(n_cdp)]
            try:
                chunk_size = 24
                with (
                    ThreadPoolExecutor(max_workers=n_cdp) as cdp_pool,
                    ProcessPoolExecutor(max_workers=rast_workers, mp_context=ctx) as rast_pool,
                ):
                    for start in range(0, len(docs), chunk_size):
                        if worker_errors:
                            raise RuntimeError(f"Aborting producer due to OCR worker error: {worker_errors[0]}")
                        chunk_docs = docs[start : start + chunk_size]
                        sub_buckets = [chunk_docs[i::n_cdp] for i in range(n_cdp)]

                        def _render_bucket(
                            bucket_idx: int, sub_docs: list[dict[str, Any]]
                        ) -> list[tuple[dict[str, Any], Path, dict[int, dict[str, Any]]]]:
                            renderer = cdp_renderers[bucket_idx]
                            rendered = []
                            for d_row in sub_docs:
                                did_cur = d_row["documentId"]
                                html_txt = (out_dir / d_row["html_rel"]).read_text(encoding="utf-8")
                                pdf_p = renderer.render_html_to_pdf(
                                    html_txt, pdf_dir / f"{did_cur}.pdf"
                                )
                                fits = {}
                                if renderer.last_jinja_fit is not None:
                                    fits[0] = {"jinja_fit": renderer.last_jinja_fit}
                                if renderer.last_boxed_fit is not None:
                                    fits[0] = {"boxed_fit": renderer.last_boxed_fit}
                                for index, fit in enumerate(renderer.last_continuation_fits, 1):
                                    if fit["index"] != index:
                                        raise ValueError(f"Unexpected continuation on {did_cur}")
                                    fits[index] = {"continuation_fit": fit}
                                rendered.append((d_row, pdf_p, fits))
                            return rendered

                        futs = [
                            cdp_pool.submit(_render_bucket, bi, sb)
                            for bi, sb in enumerate(sub_buckets)
                            if sb
                        ]
                        rendered = [item for fut in futs for item in fut.result()]
                        page_fits = {row["documentId"]: fits for row, _, fits in rendered}
                        rast_args = [
                            (d_row, str(pdf_p), str(img_dir), img_fmt, use_tmp_scratch)
                            for d_row, pdf_p, _ in rendered
                        ]
                        for did_cur, pg_list, receipts in rast_pool.map(
                            _rasterize_doc_pdf_worker, rast_args
                        ):
                            d_idx = doc_idx_map[did_cur]
                            actual_page_counts[did_cur] = len(pg_list)
                            if (
                                not stress_template_pool
                                and len(pg_list) != docs[d_idx]["html_meta"]["total_pages"]
                            ):
                                raise ValueError(f"Unexpected PDF page count on {did_cur}")
                            for p_idx, (img_s, pw, ph) in enumerate(pg_list):
                                save_prev = (p_idx == 0) and (d_idx < preview_limit)
                                if p_idx in page_fits[did_cur]:
                                    receipts[p_idx].update(page_fits[did_cur][p_idx])
                                transforms[did_cur, p_idx] = receipts[p_idx]
                                item = (did_cur, p_idx, img_s, pw, ph, save_prev)
                                _enqueue_ocr(task_q, item, workers, worker_errors)
                                enqueued_pages += 1
            finally:
                for renderer in cdp_renderers:
                    renderer.close()
            t_prod = time.perf_counter() - t0
            print(
                f"[Phase 2a+2b PRODUCER DONE in {t_prod:.1f}s] {len(docs)} docs / {enqueued_pages} pages "
                f"rendered & rasterized ({img_fmt}) while GPU OCR ran concurrently.",
                flush=True,
            )
        for _ in workers:
            _enqueue_ocr(task_q, None, workers, worker_errors)
        _drain_workers(collector, workers, all_ocr_res, worker_errors)
    except BaseException:
        # If readers have died, waiting for the task feeder's pending writes
        # at interpreter exit can deadlock even after the producer times out.
        stop_collecting.set()
        task_q.cancel_join_thread()
        for proc in workers:
            if proc.is_alive():
                proc.kill()
        for proc in workers:
            if proc.pid is not None:
                proc.join(timeout=5)
        if collector.is_alive():
            collector.join(timeout=2 * _OCR_POLL_SECONDS)
        raise
    finally:
        task_q.close()
        result_q.close()
    if len(all_ocr_res) != enqueued_pages or (
        not stress_template_pool and enqueued_pages != expected_pages
    ):
        raise RuntimeError(
            f"OCR page count mismatch: enqueued {enqueued_pages}, received {len(all_ocr_res)}"
        )

    by_page = {(item["doc_id"], item["page"]["index"]): item for item in all_ocr_res}
    if len(by_page) != enqueued_pages or by_page.keys() != transforms.keys():
        raise ValueError("Missing, duplicated or unexpected OCR page")

    records_path = out_dir / "batch_records.jsonl"
    n_aligned_docs = 0
    n_aligned_fields = 0
    capture_ctx = (
        contextlib.nullcontext(None)
        if stress_template_pool
        else lineage.write_rows(out_dir / lineage.CAPTURE_FILE)
    )
    with (
        capture_ctx as write_capture,
        records_path.open("w", encoding="utf-8") as fh,
    ):
        doc_gen_pairs: Any = (
            ((doc, None) for doc in docs)
            if stress_template_pool
            else zip(docs, lineage.read_lineage(out_dir, lineage.GENERATION_FILE), strict=True)
        )
        for doc, generation in doc_gen_pairs:
            did = doc["documentId"]
            expected_doc_pages = int(doc["html_meta"]["total_pages"])
            n_doc_pages = actual_page_counts.get(did, expected_doc_pages)
            keys = [(did, index) for index in range(n_doc_pages)]
            pgs = [by_page[key]["page"] for key in keys]
            joined = "\n\n".join(
                "\n".join(r["text"] for r in pg["regions"]) for pg in pgs
            )
            html_meta_out = dict(doc["html_meta"])
            # Evaluate the complete authored shipment before OCR alignment can
            # change a date, a mark or a number. Preserve every raw observation.
            html_meta_out["scenario_conflicts"] = list(plausibility_findings(doc["target"]))
            if "fit_protocol" in html_meta_out:
                if n_doc_pages == expected_doc_pages:
                    from document_ocr.synthesis.evidence.fit import fit_summary

                    html_meta_out["layout_fit"] = fit_summary(
                        html_meta_out, [transforms[key] for key in keys]
                    )
                else:
                    html_meta_out["pdf_page_overflow"] = n_doc_pages
            disjoint_segs = html_meta_out.get("disjoint_verbatim_segments") or None
            aligned_target, align_rep = align_r35_target_to_ocr(
                doc["target"],
                pages_from_record({"pages": pgs}),
                disjoint_segments=disjoint_segs,
            )
            if align_rep.aligned_disjoint_segments:
                merged_segs = dict(disjoint_segs or {})
                merged_segs.update(align_rep.aligned_disjoint_segments)
                html_meta_out["disjoint_verbatim_segments"] = merged_segs
            if align_rep.aligned_count > 0:
                n_aligned_docs += 1
                n_aligned_fields += align_rep.aligned_count
            rec = {
                "documentId": did,
                "render_meta": doc["render_meta"],
                "html_meta": html_meta_out,
                "pages": pgs,
                "joinedRawText": joined,
                "target": aligned_target,
            }
            if write_capture is not None:
                assert generation is not None
                write_capture({
                    "schema_version": 1,
                    "documentId": did,
                    **lineage.draw_ids(generation),
                    "generation_sha256": canonical_json_sha256(generation),
                    "record_sha256": canonical_json_sha256(rec),
                    "target_sha256": canonical_json_sha256(aligned_target),
                    "changes": lineage.changes(doc["target"], aligned_target),
                    "alignment": asdict(align_rep),
                    "ocr_settings_sha256": settings_sha,
                    "pages": [
                        {**json.loads(by_page[key]["observation"]), "transform": transforms[key]}
                        for key in keys
                    ],
                })
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    tot_s = time.perf_counter() - t0
    avg_pg = float(np.mean([x["seconds"] for x in all_ocr_res])) if all_ocr_res else 0.0
    if use_tmp_scratch:
        shutil.rmtree(tmp_scratch_root, ignore_errors=True)
        shutil.rmtree(chrome_tmp, ignore_errors=True)
    print(
        f"[DONE Phase 2 in {tot_s:.1f}s] {len(docs)} docs / {len(all_ocr_res)} pages "
        f"(avg_page={avg_pg:.2f}s, effective={tot_s / max(1, len(all_ocr_res)):.3f}s/pg, "
        f"post_ocr_aligned={n_aligned_docs}docs/{n_aligned_fields}fields) -> {records_path}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Phase 3: Full 5-Gate Quantitative Audit (Gate-0, Gate-1/ROC-AUC, A, B, C)
# ---------------------------------------------------------------------------


def _audit_r35_leaf_matches(rec: dict[str, Any]) -> dict[str, Any]:
    raw = rec["joinedRawText"]
    raw_n = _norm(raw)
    t = rec["target"]
    checks: list[tuple[str, str, bool]] = []

    def chk(path: str, val: Any, *, atomic: bool = True) -> None:
        if val is None or val == "":
            return
        s = str(val)
        if atomic:
            nd = _norm(s)
            ok = bool(nd) and (nd in raw_n)
        else:
            words = [_norm(w) for w in re.split(r"[\s,/\-:]+", s) if len(_norm(w)) >= 2]
            ok = all(w in raw_n for w in words) if words else (s.lower() in raw.lower())
        checks.append((path, s, ok))

    from document_ocr.synthesis.direct_layout.html_realizer import _format_date_surface

    _DATE_FMTS = (
        "iso",
        "dd_mmm_yyyy",
        "dd_space_mmm_yyyy",
        "dd_slash_mm_yyyy",
        "dd_month_yyyy",
        "month_dd_yyyy",
        "dd_dot_mm_yyyy",
        "yyyy_slash_mm_dd",
        "mmm_dd_yyyy",
        "mmm_dot_dd_dot_yyyy",
        "dd_hyphen_month_yyyy",
    )

    for k in ("billOfLadingNumber", "originalBillOfLadingNumber", "masterBillOfLadingNumber", "bookingNumber"):
        chk(k, t.get(k), atomic=True)
    for dk in ("issueDate", "shippedOnBoardDate"):
        d_val = t.get(dk)
        if d_val:
            d_ok = any(_norm(_format_date_surface(str(d_val), fmt)) in raw_n for fmt in _DATE_FMTS)
            checks.append((dk, str(d_val), d_ok))
    tr = t.get("transport") or {}
    chk("transport.carrierName", tr.get("carrierName"), atomic=False)
    chk("transport.carrierCode", tr.get("carrierCode"), atomic=True)
    chk("transport.vesselName", tr.get("vesselName"), atomic=False)
    chk("transport.voyageNumber", tr.get("voyageNumber"), atomic=True)
    chk("transport.vesselImoNumber", tr.get("vesselImoNumber"), atomic=True)

    rt = t.get("route") or {}
    for k in ("placeOfReceipt", "portOfLoading", "transshipmentPort", "portOfDischarge", "placeOfDelivery"):
        loc = rt.get(k)
        if loc and loc.get("name"):
            chk(f"route.{k}", loc["name"], atomic=False)

    pts = t.get("parties") or {}

    def _chk_party_details(prefix: str, p_obj: Mapping[str, Any]) -> None:
        if p_obj.get("addressLine"):
            # Guard against overflow:hidden clipping the tail of a multi-line address!
            tail_words = [_norm(w) for w in re.split(r"[\s,/\-:.]+", str(p_obj["addressLine"])) if len(_norm(w)) >= 3]
            if tail_words:
                chk(f"{prefix}.addrTail", tail_words[-1], atomic=True)
        cd = p_obj.get("contactDetails") or {}
        if cd.get("contactName"):
            chk(f"{prefix}.contactName", cd["contactName"], atomic=False)
        for pi_c, ph in enumerate(cd.get("phoneNumbers") or []):
            ph_d = _norm(ph)
            if len(ph_d) >= 7:
                checks.append((f"{prefix}.phone[{pi_c}]", str(ph), ph_d[-7:] in raw_n))
        for ei_c, em in enumerate(cd.get("emailAddresses") or []):
            chk(f"{prefix}.email[{ei_c}]", em, atomic=True)
        for wi_c, wb in enumerate(cd.get("websiteUrls") or []):
            chk(f"{prefix}.web[{wi_c}]", wb, atomic=True)

    for role in ("shipper", "consignee", "forwardingAgent", "deliveryAgent", "consolidator"):
        p = pts.get(role)
        if isinstance(p, dict):
            chk(f"parties.{role}.name", p.get("name"), atomic=False)
            for i, pid in enumerate(p.get("partyIdentifiers") or []):
                chk(f"parties.{role}.id[{i}]", pid.get("value"), atomic=True)
            _chk_party_details(f"parties.{role}", p)
    for idx, np_p in enumerate(pts.get("notifyParties") or []):
        if np_p.get("name"):
            chk(f"parties.notify[{idx}].name", np_p.get("name"), atomic=False)
        for i, pid in enumerate(np_p.get("partyIdentifiers") or []):
            chk(f"parties.notify[{idx}].id[{i}]", pid.get("value"), atomic=True)
        if np_p.get("name"):
            _chk_party_details(f"parties.notify[{idx}]", np_p)

    # Guard against cross-role PID caption leaks (e.g. "SHIPPER ID:" printed before consignee USCI).
    for role_chk, bad_lbl_pat in (
        ("shipper", r"IMPORTER|CONSIGNEE"),
        ("consignee", r"EXPORTER|SHIPPER"),
    ):
        p_chk = pts.get(role_chk)
        if isinstance(p_chk, dict):
            for i, pid in enumerate(p_chk.get("partyIdentifiers") or []):
                pval = str(pid.get("value") or "")
                if pval and re.search(
                    rf"(?:{bad_lbl_pat})[^\n]{{0,35}}{re.escape(pval)}", raw, re.I
                ):
                    checks.append((f"parties.{role_chk}.id_role_swap[{i}]", pval, False))

    for ci, ctr in enumerate(t.get("containerInformation") or []):
        chk(f"ctr[{ci}].id", ctr.get("equipmentIdentifier"), atomic=True)
        if (ctr.get("verifiedGrossMass") or {}).get("value") is not None:
            chk(f"ctr[{ci}].vgm", str(ctr["verifiedGrossMass"]["value"]), atomic=True)
        for si, s in enumerate(ctr.get("seals") or []):
            chk(f"ctr[{ci}].seal[{si}]", s.get("sealNumber"), atomic=True)
            if s.get("sealingParty"):
                s_num_n = _norm(str(s.get("sealNumber") or ""))
                sp_val = str(s["sealingParty"])
                sp_kw = {
                    "CARRIER": ("carrierseal", "lineseal", "csealno"),
                    "SHIPPER": ("shipperseal", "shippersseal", "asealno", "ssealno", "shprseal"),
                    "CUSTOMS": ("customsseal",),
                    "TERMINAL_OR_AGENT": ("agentseal", "terminalseal"),
                    "INSPECTION_AGENCY": ("inspectionseal", "veterinaryseal"),
                }.get(sp_val, ())
                bare_kw = {
                    "CARRIER": ("carrier",),
                    "SHIPPER": ("shipper",),
                    "CUSTOMS": ("customs",),
                    "TERMINAL_OR_AGENT": ("agent", "terminal"),
                }.get(sp_val, ())
                sp_ok = any(k in raw_n for k in sp_kw) or (
                    bool(s_num_n) and any(f"{bk}{s_num_n}" in raw_n for bk in bare_kw)
                )
                checks.append((f"ctr[{ci}].seal[{si}].party", sp_val, sp_ok))

    for gi, g in enumerate(t.get("goodsItemDetails") or []):
        chk(f"goods[{gi}].desc", g.get("description"), atomic=False)
        for hi, hs in enumerate(g.get("hsCodes") or []):
            chk(f"goods[{gi}].hs[{hi}]", hs, atomic=True)
        for mi, mk in enumerate(g.get("marksAndNumbers") or []):
            chk(f"goods[{gi}].marks[{mi}]", mk, atomic=False)
        for pi, pk in enumerate(g.get("numberAndTypeOfPackages") or []):
            if pk.get("packageQuantity") is not None:
                chk(f"goods[{gi}].pkg[{pi}].qty", str(pk["packageQuantity"]), atomic=True)
            if pk.get("typeOfPackages"):
                chk(f"goods[{gi}].pkg[{pi}].typeOfPackages", pk["typeOfPackages"], atomic=True)
        for hi_i, hi_s in enumerate(g.get("handlingInstructions") or []):
            chk(f"goods[{gi}].handling[{hi_i}]", hi_s, atomic=False)
        g_orig = g.get("origin")
        if isinstance(g_orig, Mapping):
            if g_orig.get("name"):
                chk(f"goods[{gi}].origin.name", g_orig.get("name"), atomic=False)
            if g_orig.get("identifier"):
                chk(f"goods[{gi}].origin.id", g_orig.get("identifier"), atomic=True)
        for di, dg in enumerate(g.get("dangerousGoods") or []):
            chk(f"goods[{gi}].dg[{di}].un", dg.get("unNumber"), atomic=True)

    passed = sum(1 for _, _, ok in checks if ok)
    missed = [(p, v) for p, v, ok in checks if not ok]
    return {"total": len(checks), "passed": passed, "missed": missed}


def _audit_gate0_r35(rec: dict[str, Any]) -> dict[str, Any]:
    """Full legacy leaf audit, including the verbatim pass for this exact target."""
    result = _audit_r35_leaf_matches(rec)
    if rec.get("pages"):
        failures = audit_r35_verbatim_and_contradictions(rec["target"], pages_from_record(rec))
        result["missed"].extend((failure, "") for failure in failures)
        result["total"] += len(failures)
    return result


def _load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _adapt_r35(rec: dict[str, Any]) -> dict[str, Any]:
    out = dict(rec)
    tgt = json.loads(json.dumps(rec["target"]))
    for c in tgt.get("containerInformation") or []:
        if "seals" in c and "sealNumbers" not in c:
            c["sealNumbers"] = [s["sealNumber"] for s in c["seals"]]
    out["target"] = tgt
    return out


def run_phase_audit(out_dir: Path) -> None:
    from r37_acceptance import Policy, assess_record, eligibility_receipt

    from document_ocr.synthesis.direct_layout.pretrain_validation import (
        compute_unseen_layout_coverage,
        run_forensic_purity_audit,
        run_tstr_unseen_transfer_benchmark,
    )
    from document_ocr.synthesis.direct_layout.realism_audit import (
        FEATURE_NAMES,
        extract_spatial_audit_features,
        run_gate1_discriminator_and_novelty,
    )
    from document_ocr.training.tasks import get_training_task

    cand_raw = _load_jsonl(out_dir / "batch_records.jsonl")
    cand = [_adapt_r35(r) for r in cand_raw]
    real_train = _load_jsonl(R34_DIR / "real-train.jsonl", limit=600)
    real_val = _load_jsonl(R34_DIR / "validation.jsonl", limit=60)
    old_synth = _load_jsonl(R34_DIR / "synthetic-train.jsonl", limit=600)
    old_flow = _load_jsonl(R34_DIR / "flow-inpaint-train.jsonl", limit=600)

    # 1. GATE-0
    print("=" * 104)
    print(f"[GATE-0] POST-OCR R35 GROUNDING SURVIVAL ({len(cand_raw)} DOCS)")
    print("=" * 104)
    task = get_training_task("bill_of_lading_extraction_r35_reduced_direct")
    tot_c = tot_p = perfect_docs = before_leaves = 0
    miss_reasons: collections.Counter[str] = collections.Counter()
    doc_summaries = []
    for rec in cand_raw:
        decision = assess_record(rec, task)
        g0 = decision.leaf_checks
        if g0 is None:
            before_leaves += 1
        else:
            tot_c += g0["total"]
            tot_p += g0["passed"]
        if decision.record is not None:
            perfect_docs += 1
        else:
            miss_reasons[decision.reason] += 1
            print(f"  [MISS] {rec['documentId']} {decision.reason}")
        confs = [r["score"] for pg in rec["pages"] for r in pg["regions"]]
        doc_summaries.append(
            {
                "documentId": rec["documentId"],
                "theme": rec["html_meta"]["theme"],
                "scan": rec["render_meta"]["scan_profile"],
                "pages": len(rec["pages"]),
                "p0_regs": len(rec["pages"][0]["regions"]),
                "mean_conf": round(float(np.mean(confs)) if confs else 0.0, 4),
                "eligibility": eligibility_receipt(decision.record, decision.reason),
                "gate0_passed": g0["passed"] if g0 is not None else None,
                "gate0_total": g0["total"] if g0 is not None else None,
            }
        )
    g0_pct = 100.0 * tot_p / max(1, tot_c)
    mean_conf_all = float(np.mean([d["mean_conf"] for d in doc_summaries]))
    print(
        f"  >>> GATE-0 LEAF SURVIVAL: {tot_p}/{tot_c} ({g0_pct:.2f}%) | "
        f"100%-Clean Docs: {perfect_docs}/{len(cand_raw)} ({100.0 * perfect_docs / len(cand_raw):.1f}%) | "
        f"Mean PP-OCRv6 Conf: {mean_conf_all:.4f} <<<"
    )
    if miss_reasons:
        print(f"  Miss breakdown by field: {dict(miss_reasons)}")

    # 2. GATE-1 (19 features + ROC-AUC + 2D novelty)
    print("\n" + "=" * 104)
    print(f"[GATE-1] 19-FEATURE SPATIAL REALISM & DISCRIMINATOR AUDIT (n_cand={len(cand)} vs Real-600)")
    print("=" * 104)
    x_real, fp_real = zip(*(extract_spatial_audit_features(r) for r in real_train), strict=True)
    x_synth, _fp_synth = zip(*(extract_spatial_audit_features(r) for r in old_synth), strict=True)
    x_flow, _fp_flow = zip(*(extract_spatial_audit_features(r) for r in old_flow), strict=True)
    x_cand, _fp_cand = zip(*(extract_spatial_audit_features(r) for r in cand), strict=True)
    X_real, FP_real = np.vstack(x_real), np.vstack(fp_real)
    X_synth = np.vstack(x_synth)
    X_flow = np.vstack(x_flow)
    X_cand = np.vstack(x_cand)

    r_mu = X_real.mean(axis=0)
    r_sd = np.maximum(X_real.std(axis=0), 1e-6)
    print(
        f"{'Feature':<25} | {'Real(600)':>9} | {'OldSynth (z)':>16} | {'OldFlow (z)':>16} | {'Pillar1 (z)':>16}"
    )
    print("-" * 104)
    zs_l, zf_l, zc_l = [], [], []
    for i, fname in enumerate(FEATURE_NAMES):
        zs = float((X_synth[:, i].mean() - r_mu[i]) / r_sd[i])
        zf = float((X_flow[:, i].mean() - r_mu[i]) / r_sd[i])
        zc = float((X_cand[:, i].mean() - r_mu[i]) / r_sd[i])
        zs_l.append(abs(zs))
        zf_l.append(abs(zf))
        zc_l.append(abs(zc))
        print(
            f"{fname:<25} | {r_mu[i]:9.4f} | {X_synth[:, i].mean():9.4f} ({zs:+5.2f}) | "
            f"{X_flow[:, i].mean():9.4f} ({zf:+5.2f}) | {X_cand[:, i].mean():9.4f} ({zc:+5.2f})"
        )
    print("-" * 104)
    print(
        f"{'MEAN |z-shift|':<25} | {'0.000':>9} | {np.mean(zs_l):16.3f} | "
        f"{np.mean(zf_l):16.3f} | {np.mean(zc_l):16.3f}"
    )

    g1_disc = run_gate1_discriminator_and_novelty(
        real_records=real_train,
        candidate_records=cand,
        existing_template_fps=FP_real,
        n_folds=5,
    )
    print("\n  Gate-1 Discriminator & Novelty Summary:")
    print(
        f"    26-D Scalar CV ROC-AUC (0.50=ideal): {g1_disc['discriminator_cv_auc_mean']:.4f} "
        f"+/- {g1_disc['discriminator_cv_auc_std']:.4f} | "
        f"174-D LayoutFP AUC={g1_disc['layout_fp_174d_cv_auc_mean']:.4f} | "
        f"Footer-Only AUC={g1_disc['footer_only_cv_auc_mean']:.4f}"
    )
    print(
        f"    Within-Batch Layout Diversity : {g1_disc['within_layout_diversity']:.4f} "
        f"(Real-600={g1_disc['real_within_layout_diversity']:.4f})"
    )
    print(
        f"    Novelty vs. Real-600          : {g1_disc['nn_novelty_vs_ref_mean']:.4f} "
        f"(%distinct <0.85 = {g1_disc['pct_distinct_from_ref_sim_lt_085']:.1f}%)"
    )
    print("    Top 6 spatial giveaways       :")
    for gw in g1_disc["top8_giveaways"][:6]:
        print(
            f"      - {gw['feature']:<25}: z={gw['z_shift']:+5.2f} w={gw['logreg_weight']:+6.3f} "
            f"(real={gw['real_mean']:.4f}, cand={gw['cand_mean']:.4f})"
        )

    # 3. GATE A (Unseen-Layout Coverage on Real-Val-60)
    print("\n" + "=" * 104)
    print("[GATE A] UNSEEN-LAYOUT COVERAGE ON REAL-VAL-60 (n=60)")
    print("=" * 104)
    gate_a = compute_unseen_layout_coverage(
        unseen_records=real_val, base_records=real_train, candidate_records=cand
    )
    print(json.dumps(gate_a, indent=2))

    # 4. GATE B (Automated Forensic Purity)
    print("\n" + "=" * 104)
    print("[GATE B] AUTOMATED FORENSIC PURITY AUDIT")
    print("=" * 104)
    gate_b = run_forensic_purity_audit(cand)
    print(json.dumps(gate_b, indent=2))

    # 5. GATE C (TSTR Surrogate Transfer -> Unseen Real-Val-60)
    print("\n" + "=" * 104)
    print(f"[GATE C] TSTR ZERO-SHOT SURROGATE TRANSFER TO REAL-VAL-60 (n_train={len(cand)} matched)")
    print("=" * 104)
    n_m = min(len(cand), len(old_synth), len(old_flow))
    tstr_p1 = run_tstr_unseen_transfer_benchmark(
        train_records=cand[:n_m], unseen_real_records=real_val, seed=42
    )
    tstr_old_s = run_tstr_unseen_transfer_benchmark(
        train_records=old_synth[:n_m], unseen_real_records=real_val, seed=42
    )
    tstr_old_f = run_tstr_unseen_transfer_benchmark(
        train_records=old_flow[:n_m], unseen_real_records=real_val, seed=42
    )
    print(
        f"  Matched n={n_m:3d} synth-only -> Real-Val-60 Macro-F1 (9 roles):\n"
        f"    Old Donor-Reflow Synth : {tstr_old_s['unseen_real_macro_f1_9roles']:.4f}\n"
        f"    Old Donor-Warped Flow  : {tstr_old_f['unseen_real_macro_f1_9roles']:.4f}\n"
        f"    NEW Pillar-1 Donor-Free: {tstr_p1['unseen_real_macro_f1_9roles']:.4f}\n"
        f"    Pillar-1 per-role F1   : {tstr_p1['per_role_f1']}"
    )

    report = {
        "n_docs": len(cand),
        "gate0": {
            "assembly_policy": Policy.CURRENT.value,
            "rejected_before_leaf_checks": before_leaves,
            "passed": tot_p,
            "total": tot_c,
            "survival_pct": round(g0_pct, 2),
            "perfect_docs": perfect_docs,
            "mean_conf": round(mean_conf_all, 4),
            "miss_reasons": dict(miss_reasons),
        },
        "gate1_mean_abs_z": {
            "old_synth": round(float(np.mean(zs_l)), 3),
            "old_flow": round(float(np.mean(zf_l)), 3),
            "pillar1": round(float(np.mean(zc_l)), 3),
        },
        "gate1_discriminator": g1_disc,
        "gate_a": gate_a,
        "gate_b": gate_b,
        "gate_c_tstr_matched": {
            "n_train": n_m,
            "old_synth_macro_f1": tstr_old_s["unseen_real_macro_f1_9roles"],
            "old_flow_macro_f1": tstr_old_f["unseen_real_macro_f1_9roles"],
            "pillar1_macro_f1": tstr_p1["unseen_real_macro_f1_9roles"],
            "pillar1_per_role_f1": tstr_p1.get("per_role_f1"),
            "old_synth_per_role_f1": tstr_old_s.get("per_role_f1"),
            "old_flow_per_role_f1": tstr_old_f.get("per_role_f1"),
        },
        "doc_summaries": doc_summaries,
    }
    report_path = out_dir / "full_5gate_audit_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Pillar 1 Scaled Batch Generator, OCR, and 5-Gate Validator")
    parser.add_argument("--phase", choices=["generate", "ocr", "audit"], required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--preview-dir", type=Path, default=None)
    parser.add_argument("--n-docs", type=int, default=32)
    parser.add_argument("--base-seed", type=int, default=35001)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--n-workers", type=int, default=6)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--preview-limit", type=int, default=16)
    parser.add_argument("--reuse-pngs", action="store_true")
    parser.add_argument("--llm-linguistics", action="store_true")
    parser.add_argument("--llm-model", default="openai/gpt-6-luna")
    parser.add_argument("--llm-reasoning", default="medium")
    parser.add_argument("--llm-concurrency", type=int, default=32)
    parser.add_argument("--llm-temperature", type=float, default=0.85)
    parser.add_argument("--llm-cache-path", type=Path, default=None)
    parser.add_argument("--jinja-pool-dir", type=Path, default=None)
    parser.add_argument("--large-carrier-ratio", type=float, default=0.0)
    parser.add_argument("--large-carrier-pool-dir", type=Path, default=None)
    parser.add_argument("--large-carrier-brand-swap-prob", type=float, default=0.15)
    parser.add_argument("--s1-ckpt", type=Path, default=None)
    parser.add_argument("--s2-ckpt", type=Path, default=None)
    parser.add_argument(
        "--complementary-tare", action="store_true",
        help="Experimentally add a separate tare list to multi-equipment bills without another repeat or inline tare.",
    )
    parser.add_argument(
        "--section-seal-style", action="store_true",
        help="Experimentally share the neutral seal caption within each inline continuation list.",
    )
    parser.add_argument(
        "--stress-template-pool", action="store_true",
        help="Offline candidate-template stress OCR mode (no generation/capture lineage; records PDF page overflows for selector rejection).",
    )
    args = parser.parse_args()
    if args.complementary_tare and args.phase != "generate":
        parser.error("--complementary-tare applies only to the generate phase")
    if args.section_seal_style and args.phase != "generate":
        parser.error("--section-seal-style applies only to the generate phase")
    if args.stress_template_pool and args.phase != "ocr":
        parser.error("--stress-template-pool applies only to the ocr phase")

    if args.phase == "generate":
        run_phase_generate(
            args.out_dir,
            args.n_docs,
            args.base_seed,
            llm_linguistics=args.llm_linguistics,
            llm_model=args.llm_model,
            llm_reasoning=args.llm_reasoning,
            llm_concurrency=args.llm_concurrency,
            llm_temperature=args.llm_temperature,
            llm_cache_path=args.llm_cache_path,
            jinja_pool_dir=args.jinja_pool_dir,
            large_carrier_ratio=args.large_carrier_ratio,
            large_carrier_pool_dir=args.large_carrier_pool_dir,
            large_carrier_brand_swap_prob=args.large_carrier_brand_swap_prob,
            complementary_tare=args.complementary_tare,
            section_seal_style=args.section_seal_style,
            s1_ckpt=args.s1_ckpt,
            s2_ckpt=args.s2_ckpt,
        )
    elif args.phase == "ocr":
        prev_d = args.preview_dir or (args.out_dir / "previews")
        run_phase_ocr(
            args.out_dir,
            prev_d,
            device=args.device,
            n_workers=args.n_workers,
            cpu_threads=args.cpu_threads,
            preview_limit=args.preview_limit,
            reuse_pngs=args.reuse_pngs,
            stress_template_pool=args.stress_template_pool,
        )
    else:
        run_phase_audit(args.out_dir)


if __name__ == "__main__":
    main()
