# Learned Macro-Layout Generation for Bill of Lading Synthesis

This documentation suite explains our OCR-space learned template generation stack (`Track 3`: `MacroLayoutCVAE` and its Upgrade A/B successor `MacroLayoutFlow` + Dual-Topology Realizer), why it was built, the mathematical and engineering foundations behind every stage, how datasets are prepared without leakage, and how to operate or retrain the system.

---

## 1. Why This Exists: The Core Problem & Design Insight

Our R33 T5Gemma-2 extraction model already achieves **`96.92%` Composite F1** on seen carrier templates (`val_seen`), but drops **`-5.06 pp` to `91.86%`** on previously unseen carrier and boutique-forwarder layouts (`val_novel`). Adding more synthetic descendants of existing templates does not close this gap—the model needs genuinely **unseen, realistic Bill of Lading (B/L) page layouts** with 100% accurate ground-truth JSON targets.

Two naive approaches fail for complementary reasons:

1. **Pixel-space generative models (GANs / image diffusion + OCR):** Generating fake scanned document images and re-running OCR introduces synthetic typography artifacts, unreadable micro-text, OCR error drift against labels, and massive compute overhead—and our KIE model never even sees pixels (it consumes PaddleOCR `(text, bbox)` streams!).
2. **Purely hand-authored random layout warps (e.g., unconstrained elastic stretching):** Randomly stretching boxes and gutters creates novel coordinates, but breaks the **joint geometric correlations** of real B/Ls (how page margins, vertical gutters, font heights, cargo seams, and 5-column table widths co-vary), producing easy-to-detect spatial giveaways (`Gate 1 AUC ≈ 0.88`).

**Our core insight is a clean two-stage factorization directly in OCR coordinate space:**

- **Stage A — Learned Macro-Layout Generator (`MacroLayoutCVAE` / `MacroLayoutFlow`):** Learns the *real-world distribution of form geometry* (`10` semantic macro zones, typography/pitch, alignment, `5`-column cargo sub-grid, B/L & notify placements, logo/stamp whitespace slots, and page aspect ratio) directly from `1,217` real B/Ls (`490` gold + `727` R33-mined unlabeled real B/Ls with visual ruled-line cell detection).
- **Stage B — OCR-Space Realizer (`realizer.py`):** Populates each newly sampled macro blueprint using **authentic real-OCR donor blocks** (zero synthetic fonts, authentic native OCR box proportions, exact canonical R33 JSON target assembly, and fail-closed Gate-0 + Gate-B purity verification).

---

## 2. End-to-End System Flow

```mermaid
flowchart TD
    G["Gold Real-Train Pool (490 leak-free B/Ls)"] --> EXT
    U["Unlabeled Real Pool (885 leak-free PDFs)"] --> R33["R33 final-adapter Silver Mining (727 accepted, 82.1%)"]
    R33 --> EXT["Macro Blueprint Extractor + Pure-NumPy Visual Cell Detector"]
    RAS["200-DPI PNG Rasters (727 silver pages)"] --> EXT

    EXT --> BP["1,217 Structured MacroLayoutBlueprints (145-D / 148-D + 19-D Condition)"]
    BP --> GEN["Learned Conditional Generator (MacroLayoutCVAE / MacroLayoutFlow)"]

    COND["Target LayoutCondition Mix (boutique HBL, 1-page, 0..5+ ctrs)"] --> SAMP["Conditional Sampling + L1 Novelty Filter"]
    GEN --> SAMP
    SAMP --> PROJ["Deterministic Zero-Overlap Projection (0.000000 overlap)"]

    PROJ --> REAL["OCR-Space Realizer (Quadrant-Atomic / Dual-Topology)"]
    POOL["Leak-Free HybridTemplatePool (synthetic + 121 real-oneshot donors)"] --> REAL

    REAL --> REW["Canonical R33 Target Merge + Stale Literal Rewriting + Calibrated Jitter"]
    REW --> GATES["Fail-Closed Gate-0 (Pydantic + 100% Grounding) & Gate-B (0% Collision / Dup Header / Brand / Corridor)"]
    GATES --> OUT["Training-Ready OCR JSONL (positionedText6144 + pages + canonical target)"]
```

---

## 3. Digest of Components (Codebase Map)

| Component | Module / Script | Role in Plain Terms |
|---|---|---|
| **Blueprint Schema & Projection** | [`schema.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/schema.py) | Defines `MacroLayoutBlueprint`, `LayoutCondition` (`19-D`), vector encoders (`145-D` CVAE / `148-D` Flow), overlap measurement, and deterministic zero-overlap projection (`project_blueprint`). |
| **Visual & Semantic Extractor** | [`extractor.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/extractor.py) | Extracts ruled form cells & logo/stamp blobs from 200-DPI PNG rasters (`76.6 ms/page`, zero `cv2`), slices Page-0 OCR into 10 zones via monotonic caption bands, snaps boxes to visual form cells, and extracts the 5-column cargo sub-grid. |
| **Silver Mining CLI** | [`infer_r33_silver_mining_pool.py`](file:///d:/Projects/DocumentParsing/scripts/infer_r33_silver_mining_pool.py) | Runs finished R33 `final-adapter` (`merged LoRA + SDPA + TF32`) over the `885` leak-free unlabeled real B/Ls, keeping only strictly schema-valid and 100%-grounded real layouts (`727` accepted). |
| **Current Generator (CVAE)** | [`model.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/model.py) | `818,513`-param Conditional VAE (`MacroLayoutCVAE`) with learned conditional prior $p_\psi(z \mid c)$, free-bits KL, 2-cycle annealing, 12 typed decoder heads, differentiable geometric penalties, and L1 novelty-filtered sampler. |
| **Upgrade A / v3–v4 Generator (Flow / DiT / Inpaint)** | [`flow_model.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/flow_model.py), [`optimizers.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/optimizers.py) | Optimal-Transport Conditional Flow Matching: `148-D` AdaLN MLP (`MacroLayoutFlow`) AND `258-D` 21-fine-slot AdaLN-Zero DiT (`MacroLayoutDiTFlow`) with native absent-slot masking, `ScheduleFreeAdamW` + fixed validation grid, OT-rail & ControlNet zero-init **mask-conditioned Flow Inpainting**, and `FlowEdit` partial-noise augmentation. |
| **OCR-Space Realizer** | [`realizer.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/realizer.py) | Maps blueprints to real-OCR B/Ls via Quadrant-Atomic (3-donor) or Dual-Topology (`quadrant_split` + `unified_upper` 2-donor) placement, 3-way page buckets (`1p/2p/3+p`), fine-slot footer cutoffs, balanced donor & single-record reuse capping, canonical R34 target merging (`bookingNumber`, `numberOfOriginals`, `serviceMode`), stale literal rewriting, and Gate-0/Gate-B fail-closed guards. |
| **Stage 2 Multi-Page Continuation Flow & Inpaint (v4)** | [`continuation_schema.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/continuation_schema.py), [`continuation_extractor.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/continuation_extractor.py), [`continuation_flow.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/continuation_flow.py), [`continuation_realizer.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/continuation_realizer.py) | Hierarchical Two-Stage Multi-Page Flow: `PageSequencePrior` (Stage 2a controllable empirical+Markov page planner) + `14`-slot `ContinuationPageDiTFlow` (`162`-D token space, `57`-D conditioning on Page-0 style + previous page + archetype + page position, with warm-started mask-conditioned inpainting) + Compositional Multi-Page Realizer with verified zero-GT distractor insertion (`legal_terms`, `freight_schedule`, `sparse_overflow`). |
| **Donor Pool & Purity Guards** | [`hybrid_pool.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/hybrid_pool.py), [`zone_mix.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/zone_mix.py), [`quadrant_mix.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/quadrant_mix.py) | Indexes leak-free synthetic + single-doc real-oneshot donors, verifies zero-crossing quadrants/seams, and provides shared brand/corridor/freight/collision/duplicate-header/rider-B/L guards. |
| **Train, Inpaint & Benchmark CLIs / Configs** | [`train_and_eval_macro_layout.py`](file:///d:/Projects/DocumentParsing/scripts/train_and_eval_macro_layout.py), [`train_and_eval_macro_flow.py`](file:///d:/Projects/DocumentParsing/scripts/train_and_eval_macro_flow.py), [`train_multipage_flow_v4.py`](file:///d:/Projects/DocumentParsing/scripts/train_multipage_flow_v4.py), [`inpaint_multipage_flow_v4_schedulefree.yaml`](file:///d:/Projects/DocumentParsing/configs/flow/inpaint_multipage_flow_v4_schedulefree.yaml), [`build_v4_multipage_dataset.py`](file:///d:/Projects/DocumentParsing/scripts/build_v4_multipage_dataset.py), [`generate_v4_layout_eda.py`](file:///d:/Projects/DocumentParsing/scripts/generate_v4_layout_eda.py), [`augment_failure_layouts.py`](file:///d:/Projects/DocumentParsing/scripts/augment_failure_layouts.py), [`compare_template_generators.py`](file:///d:/Projects/DocumentParsing/scripts/compare_template_generators.py), [`eval_gate_d_hybrids.py`](file:///d:/Projects/DocumentParsing/scripts/eval_gate_d_hybrids.py) | End-to-end extraction, v4 dataset build & EDA, Stage 1+2 base & warm-started mask-conditioned Inpainting DiT training (`ScheduleFreeAdamW`), Flow Inpainting & `FlowEdit` targeted variation, visual PNG rendering, matched 7-arm 4-Gate race, and Gate D scoring. |

---

## 4. Reading Guide

1. **[01 — Dataset Preparation, Labeling, and Blueprint Schema](file:///d:/Projects/DocumentParsing/docs/macro-layout-generation/01-dataset-and-blueprint-schema.md):** Corpus governance, R33 silver mining, visual ruled-line cell detection, and the exact `145-D` / `148-D` + `19-D` feature specifications.
2. **[02 — CVAE Mathematics, Realizer Mechanics, 5-Gate Audits & Citations](file:///d:/Projects/DocumentParsing/docs/macro-layout-generation/02-cvae-math-realizer-and-gates.md):** Step-by-step derivation from Autoencoder → VAE → Conditional VAE with Learned Prior, exact loss functions, original Quadrant-Atomic realizer, benchmark numbers, and full research citations.
3. **[03 — Operations Guide, Configurations & Benchmark Scoreboard](file:///d:/Projects/DocumentParsing/docs/macro-layout-generation/03-operations-config-and-flow-upgrades.md):** Complete CLI & Python configuration reference for our currently trained `MacroLayoutCVAE` checkpoint, plus executive summary, live measured CPU 7-arm benchmark results, and post-pilot GPU commands for Upgrade A/B.
4. **[04 — Flow Matching Foundations, `MacroLayoutFlow` (v1), `MacroLayoutDiTFlow` (v3), Multi-Page DiT & Mask-Conditioned Inpainting (v4)](file:///d:/Projects/DocumentParsing/docs/macro-layout-generation/04-flow-matching-and-macro-layout-flow.md):** Complete first-principles guide to Flow Matching (generative lineage, 3 intuitive mental models, Continuity Equation, full CFM equivalence proof, 5 simulated 300-DPI explanatory figures, Minibatch Hungarian OT, CFG, $t^2$-LACE, Heun RK2) building straight into `v1` AdaLN MLP, `v3` 21-slot AdaLN-Zero DiT, `v4` Two-Stage Multi-Page Continuation DiT (`ContinuationPageDiTFlow`), and **warm-started ControlNet/Flux-Fill mask-conditioned Flow Inpainting** (dynamic masking curriculum, unpinned velocity loss, composite LACE, clean-wall RK2 inference, `ScheduleFreeAdamW`, fixed validation grids), plus unified config reference and citations.
5. **[05 — Dual-Topology Realizer & Geometric Hardening (Upgrade B)](file:///d:/Projects/DocumentParsing/docs/macro-layout-generation/05-dual-topology-realizer-upgrade-b.md):** Deep-dive into the 4 forensic realizer bottlenecks, `quadrant_split` (3-donor with unified upper `y_scale` & pitch-snapped baselines) vs. `unified_upper` (2-donor unlocking non-quadrant boutiques), `max_x_scale = 1.00`, natural lower footer span, 5-column cargo warp, fail-closed 9-check Gate B purity (`100.00%` clean), slice diagnostics, and `RealizationConfig` reference.
6. **[06 — `MacroLayoutDiTFlow` (v3–v4): 21 Fine Slots, DiT Backbone, Warm-Started Flow Inpainting & `FlowEdit`](file:///d:/Projects/DocumentParsing/docs/macro-layout-generation/06-dit-flow-21slots-inpainting-and-flowedit.md):** Expanded 100%-raster-backed zero-leakage dataset, 3-way page buckets (`1p/2p/3+p`), 21 fine-grained field slots, AdaLN-Zero DiT backbone (`Gate 1 AUC 0.7775`, `p50 std ratio 0.987`), Proposal #2 OT-rail & `v4` warm-started mask-conditioned Inpainting (Stage 1 + Stage 2b, Python API, zero-init probes), `FlowEdit` probes, and production CLI commands.
7. **[v4 Complete Dataset & Multi-Page EDA (`eda-v4-complete/`)](file:///d:/Projects/DocumentParsing/docs/macro-layout-generation/eda-v4-complete/README.md):** Full `matplotlib` + `seaborn` exploratory analysis of the complete zero-leakage `v4` dataset (`Page 0` 21-slot + `p2..p5` 14-slot continuation blueprints, Markov archetype transitions, cross-page geometric coupling, and visual snapping benchmarks).
