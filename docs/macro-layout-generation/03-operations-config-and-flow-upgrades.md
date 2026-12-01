# 03 — Operations Guide, Configurations, and Upgrade A/B (`MacroLayoutFlow` + Dual-Topology Realizer)

This guide gives the exact commands and configuration parameters for operating our currently trained `MacroLayoutCVAE` checkpoint, followed by the technical specification and post-pilot execution plan for **Upgrade A (`MacroLayoutFlow`)** and **Upgrade B (Dual-Topology Realizer)**.

---

## 1. Operating Our Currently Trained `MacroLayoutCVAE`

### Verified Artifacts on Disk (`macro-layout-pilot-v2`)
- **Trained Checkpoint:** [`artifacts/macro-layout-pilot-v2/checkpoint/macro_layout_cvae.pt`](file:///d:/Projects/DocumentParsing/artifacts/macro-layout-pilot-v2/checkpoint/macro_layout_cvae.pt) (`818,513` params, `best_val_recon = 0.9385`)
- **Extracted Blueprints (`1,217` real B/Ls):** [`artifacts/macro-layout-pilot-v2/extracted-blueprints.jsonl`](file:///d:/Projects/DocumentParsing/artifacts/macro-layout-pilot-v2/extracted-blueprints.jsonl)
- **Silver Mining Corpus (`727` R33-labeled real B/Ls):** [`artifacts/macro-layout-pilot-v1/silver-mining-885.jsonl`](file:///d:/Projects/DocumentParsing/artifacts/macro-layout-pilot-v1/silver-mining-885.jsonl)
- **Generated Samples (`383` Gate-0 + Gate-B verified B/Ls):** [`artifacts/macro-layout-pilot-v2/generated-macro-samples.jsonl`](file:///d:/Projects/DocumentParsing/artifacts/macro-layout-pilot-v2/generated-macro-samples.jsonl)

### A. Retrain & Benchmark `MacroLayoutCVAE` End-to-End (WSL GPU or CPU)
```bash
/home/davidn/.local/share/venvs/documentparsing-train/bin/python \
  scripts/train_and_eval_macro_layout.py \
  --out-dir artifacts/macro-layout-pilot-v2 \
  --silver-jsonl artifacts/macro-layout-pilot-v1/silver-mining-885.jsonl \
  --epochs 200 \
  --n-sample-blueprints 650 \
  --temperature 1.05 \
  --min-novelty 0.020 \
  --n-renders 10 \
  --device cuda
```
*(Pass `--device cpu` to run without GPU, `--no-visual-cells` to skip PNG cell snapping, `--paddlex-root <dir>` to fuse external PaddleX `PP-DocLayout` JSONs, or `--skip-gates` to skip Stage 5 benchmarking.)*

### B. Synthesize Fresh Templates Directly From the Saved Checkpoint (Python API)
```python
from pathlib import Path
from document_ocr.spatial_inputs.paddle_layout_jitter import PaddleLayoutJitterPolicy
from document_ocr.synthesis.direct_layout.hybrid_pool import HybridTemplatePool
from document_ocr.synthesis.direct_layout.macro_layout.model import (
    load_macro_layout_checkpoint,
    sample_macro_blueprints,
)
from document_ocr.synthesis.direct_layout.macro_layout.realizer import (
    RealizationConfig,
    realize_blueprint_batch,
)
from document_ocr.synthesis.direct_layout.macro_layout.schema import (
    LayoutCondition,
    MacroLayoutBlueprint,
)

# 1. Load trained CVAE + reference blueprints (for novelty filtering)
model = load_macro_layout_checkpoint(
    Path("artifacts/macro-layout-pilot-v2/checkpoint/macro_layout_cvae.pt"),
    device="cpu",
)
ref_bps = [
    MacroLayoutBlueprint.model_validate_json(line)
    for line in Path("artifacts/macro-layout-pilot-v2/extracted-blueprints.jsonl")
    .read_text(encoding="utf-8")
    .splitlines()
    if line.strip()
]

# 2. Request specific conditional layout regimes
conditions = [
    LayoutCondition(
        carrier_tier="forwarder_hbl",
        page_bucket="1_page",
        container_bucket="1_ctr",
        negotiability="negotiable",
        corridor="egypt_acid",
        form_style="ruled_grid",
    )
    for _ in range(100)
]

# 3. Sample zero-overlap, novelty-filtered blueprints
blueprints = sample_macro_blueprints(
    model,
    conditions,
    temperature=1.05,
    seed=4201,
    device="cpu",
    reference_blueprints=ref_bps,
    min_l1_novelty=0.020,
    id_prefix="custom_hbl",
)

# 4. Realize into Gate-0 & Gate-B verified real-OCR records
pool = HybridTemplatePool.from_jsonl_sources(
    synthetic_paths=[
        Path("data/curated/staging/mpci-bl-r33-paddle-centroids-v1/pass-b3-realism-drifts/synthetic-train.jsonl")
    ],
    real_train_path=Path("data/curated/mpci-bl-r34-paddle-spatial-v1/real-train.jsonl"),
    max_descendants_per_template=10,
)
records, stats = realize_blueprint_batch(
    blueprints,
    pool,
    seed=4202,
    config=RealizationConfig(),
    jitter_policy=PaddleLayoutJitterPolicy(seed=4203),
)
```

### C. Key Configuration Tables

#### `MacroLayoutTrainConfig` ([`model.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/model.py))
| Parameter | Default | Role |
|---|---:|---|
| `latent_dim` / `hidden_dim` / `cond_embed_dim` | `32` / `256` / `64` | Bottleneck & ResMLP widths (`818,513` params) |
| `epochs` / `batch_size` / `learning_rate` | `160` (`200` in v2) / `64` / `1.5e-3` | AdamW (`wd=1e-4`) + CosineAnnealingLR (`~48s` on RTX 4090) |
| `kl_max_weight` / `kl_free_bits_per_dim` | `0.08` / `0.15` | 2-cycle KL cap & per-dim free-bits floor (`4.8` nats floor) |
| `overlap_weight` / `hierarchy_weight` / `col_order_weight` | `4.0` / `2.0` / `3.0` | Differentiable geometric regularization penalties |
| `gold_sample_weight` / `silver_sample_weight` | `1.5` / `1.0` | Upweights human-verified gold blueprints over R33 silver |

#### `RealizationConfig` ([`realizer.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/realizer.py))
| Parameter | Default | Role |
|---|---:|---|
| `min_font_scale` / `max_font_scale` | `0.95` / `1.05` | Keeps native OCR glyph heights authentic |
| `min_x_scale` / `max_x_scale` | `0.78` / `1.00` *(v3)* | Prevents right-margin crushing and artificial width inflation |
| `min_spacing_y_scale` / `max_spacing_y_scale` | `0.84` / `1.00` *(v3)* | Compresses whitespace cleanly without over-stretching footers |
| `min_font_height_ratio` / `max_font_height_ratio` | `0.82` / `1.22` | Enforces 3-way cross-donor typography continuity |
| `max_attempts_per_blueprint` | `32` | Donor-tuple retry budget per blueprint before fail-closed skip |
| `enable_unified_upper_topology` | `True` *(Upgrade B)* | Allows 2-donor realization for `unified_upper` blueprints |

### D. Head-to-Head 4-Gate Race & Gate D R33 Scoring Commands
```bash
# Matched n=200 6-arm 4-Gate Race (CPU, ~90s)
python scripts/compare_template_generators.py \
  --track3-jsonl artifacts/macro-layout-pilot-v2/generated-macro-samples.jsonl \
  --n-per-arm 200 \
  --out-json artifacts/macro-layout-pilot-v2/head-to-head-4gate-race-v2.json

# Gate D R33 Zero-Shot Scoring (GPU, ~8–10 min for 200 docs)
/home/davidn/.local/share/venvs/documentparsing-train/bin/python \
  scripts/eval_gate_d_hybrids.py \
  --run-dir artifacts/kie-training/r33-r64-local-e12-detached-mar1-smooth001-ipf9500-v1 \
  --adapter-dir artifacts/kie-training/r33-r64-local-e12-detached-mar1-smooth001-ipf9500-v1/final-adapter \
  --hybrids-jsonl artifacts/macro-layout-pilot-v2/generated-macro-samples.jsonl \
  --out-dir artifacts/macro-layout-pilot-v2/gate-d-r33-eval \
  --batch-size 8 --max-new-tokens 2048 --limit 200 --device cuda
```

---

## 2. Upgrade A (`MacroLayoutFlow`) & Upgrade B (Dual-Topology Realizer)

> **Deep-Dive Guides:** For first-principles Flow Matching intuition, full derivations, architecture diagrams, and citations, see **[04 — Flow Matching Foundations & `MacroLayoutFlow` (Upgrade A)](file:///d:/Projects/DocumentParsing/docs/macro-layout-generation/04-flow-matching-and-macro-layout-flow.md)**. For the full Dual-Topology Realizer design, donor algebra, baseline-snapping geometry, and slice diagnostics, see **[05 — Dual-Topology Realizer & Geometric Hardening (Upgrade B)](file:///d:/Projects/DocumentParsing/docs/macro-layout-generation/05-dual-topology-realizer-upgrade-b.md)**.

Forensic auditing of `MacroLayoutCVAE v2` identified five concrete bottlenecks limiting it from beating every procedural arm standalone: (1) `0.672×` Gaussian CVAE variance shrinkage, (2) missing `page_aspect_ratio` encoding in the `145-D` vector, (3) `46.3%` real-template exclusion from requiring `find_clean_quadrant` (missing `38%` of unseen Gate-2 boutiques), (4) unaligned upper-column baselines (`same_line_rate` / `row_ymid_diff`) and `max_x_scale = 1.08` box-width inflation, and (5) forced bottom-edge stretching narrowing `dates_issue` vertical spread.

### Upgrade A — Optimal-Transport Conditional Flow Matching (`flow_model.py`)

Instead of compressing layouts through a KL-regularized bottleneck, `MacroLayoutFlow` learns a continuous time-dependent velocity field $v_\theta(x_t, t, c)$ over the **`148-D`** extended blueprint vector (`145-D` + `page_aspect_ratio_norm`, `is_unified_upper`, `p0_density_norm`):

1. **Minibatch Optimal-Transport Pairing (Tong et al., TMLR 2024):** Given a minibatch of real layouts $\{x_1^{(i)}\}_{i=1}^B$ and Gaussian noise $\{x_0^{(j)}\}_{j=1}^B$, solve the exact linear assignment $\pi^* = \arg\min_\pi \sum_i \|x_0^{(\pi(i))} - x_1^{(i)}\|_2^2$ via `scipy.optimize.linear_sum_assignment` so flow paths cross minimally and stay straight.
2. **Conditional Flow Matching Loss (Lipman et al., ICLR 2023; *LayoutFlow*, ECCV 2024):** Sample $t \sim \operatorname{Uniform}(0, 1)$, form linear interpolant $x_t = (1 - t)\,x_0 + t\,x_1$, and regress the exact constant target velocity $u_t = x_1 - x_0$:

$$
\mathcal{L}_{\text{CFM}} = \mathbb{E}_{t, (x_0, x_1)}\!\left[\big\|\,v_\theta(x_t, t, c) - (x_1 - x_0)\,\big\|_2^2\right]
$$

3. **Time-Weighted *LACE* Geometric Regularization (Chen et al., ICLR 2024):** From any intermediate state $x_t$, form the 1-step clean layout estimate $\hat{x}_1 = \operatorname{clamp}(x_t + (1 - t)\,v_\theta(x_t, t, c),\; 0,\; 1)$ and apply overlap, vertical hierarchy, and 5-column cargo monotonicity penalties weighted by $t^2$ (allowing free global exploration near $t \approx 0$ while snapping to valid non-overlapping geometry near $t \to 1$).
4. **Classifier-Free Guidance (Ho & Salimans, 2022) + Heun RK2 Integration:** Randomly drop $c$ (`p_drop = 0.15`) during training; at sampling time integrate from $t = 0 \to 1$ in `24` second-order Heun (RK2) steps using $v_{\text{cfg}} = v_\theta(x_t, t, \emptyset) + w\,(v_\theta(x_t, t, c) - v_\theta(x_t, t, \emptyset))$ (`w = 1.35`), followed by L1 novelty filtering and deterministic `project_blueprint()`.

### Upgrade B — Dual-Topology Learned Realizer (`realizer.py` + `zone_mix.py`)

- **`upper_topology == "quadrant_split"` (`57.6%` of extracted corpus / `51.4%` realized):** 3-donor `(Left+Route A, Right+BL B, Lower C)` with **unified upper `y_scale`** and **snapped top baselines**, `max_x_scale = 1.00`, learned `page_aspect_ratio`, `gutter_x`, `logo_rect`, and 5-column `CargoColumnSubGrid` warp.
- **`upper_topology == "unified_upper"` (`42.4%` of extracted corpus / `48.6%` realized):** 2-donor `(Full Upper A, Lower C)` actively unlocking all previously excluded clean-seam non-quadrant real B/Ls (wide banners, top-left/top-center B/Ls), mapped onto learned `page_aspect_ratio`, outer margins, `seam_y`, and 5-column `CargoColumnSubGrid` warp.
- **Natural Footer Span & Fail-Closed Country Guards:** Caps lower frame `y_scale <= 1.00` (eliminating bottom-pinned `dates_issue` narrowing), adds multi-line `COUNTRY CODE:` rewriting, and enforces `has_exporter_country_conflict` fail-closed rejection in `zone_mix.py` / `realizer.py` (**`100.00%` Gate B clean across 399 docs**).

### Measured CPU Benchmark Results (`artifacts/macro-layout-flow-v1/`)

#### 1. Blueprint Distribution Fidelity (CVAE v2 vs MacroLayoutFlow, `1,217` Real Blueprints)

| Metric | Real Corpus (`1,217`) | Track 3 `MacroLayoutCVAE v2` | Upgrade A `MacroLayoutFlow` (CPU 240 ep, 111.4 s) |
|---|---:|---:|---:|
| Parameter Count | — | `818,513` | `1,307,796` |
| Active-Dim Std Ratio (`mean` / `p50`) | `1.000` / `1.000` | `0.672` / `0.712` | **`0.864` / `0.894`** |
| Page Aspect Ratio (`p05 / p50 / p95`, `sd`) | `0.707 / 0.707 / 0.773` (`0.038`) | `0.707 / 0.707 / 0.707` (`0.000`) | **`0.653 / 0.711 / 0.757` (`0.032`)** |
| Realized Overlap Area (`mean` / `% zero`) | — | `0.000000` / `100.0%` | **`0.000000` / `100.0%`** |
| Realization Accept Rate (`realized / sampled`) | — | `383 / 650` (`58.9%`) | **`399 / 650` (`61.4%`)** (`205` quad / `194` unif) |
| Full-Pool Gate B Clean (`0` violations / 9 checks) | — | `99.48%` (`381 / 383`) | **`100.00%` (`399 / 399`)** |
| Full-Pool Gate A Unseen Boutique (`n=150`) | Base `0.6503` (`4.7% >= 0.75`) | `+0.0120` (`6.7% >= 0.75`, `-10.0pp`) | **`+0.0126` (`7.3% >= 0.75`, `-10.0pp`, `39.3%` improved)** |

#### 2. Matched `n=200/arm` 7-Arm 4-Gate Race (`head-to-head-7arm-race-v1.json`)

| Generator Arm (`n=200`) | G1 AUC ↓ | G1 Div ↑ | Nov% | GA dSim ↑ | GA dUnc ↓ | GB Clean ↑ | GC F1 (1-seed) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base R34 Only | `0.6223` | `0.581` | `59.5%` | `+0.0096` | `-8.67 pp` | `29.5%` | `0.4840` |
| Zone-Mix v2.3 | `0.8011` | `0.575` | `96.0%` | `+0.0111` | `-8.67 pp` | `99.0%` | `0.5223` |
| Quadrant-Mix v1 | `0.8583` | `0.555` | `100.0%` | `+0.0098` | `-5.33 pp` | `100.0%` | `0.5153` |
| Boutique-Elastic QM | `0.9192` | `0.548` | `100.0%` | `+0.0127` | `-11.33 pp` | `99.0%` | `0.5068` |
| Track 3 Macro-CVAE | `0.8023` | `0.584` | `99.5%` | `+0.0087` | `-5.33 pp` | `100.0%` | `0.5233` |
| **Macro-Flow (Upg A+B)** | `0.8265` | **`0.598`** | `98.0%` | `+0.0087` | `-8.00 pp` | **`100.0%`** | `0.4987` *(see 3-seed below)* |
| Portfolio (ZM+QE+T3) | `0.8135` | `0.586` | `98.5%` | `+0.0123` | `-11.33 pp` | `99.5%` | `0.5180` |

#### 3. Diagnostic Findings & Honest Trade-Offs

- **Micro-geometry matches real B/Ls almost exactly:** On Gate 1, `Macro-Flow` matches real `dy1_prev_abs_mean` (`0.0105` vs real `0.0106`, `z = -0.04`), `box_h_p50` (`0.0096` vs `0.0095`, `z = +0.06`), `dh_prev_abs_mean` (`0.0028` vs `0.0027`, `z = +0.03`), and `box_w_p50` (`0.1526` vs `0.1508`, `z = +0.05`).
- **Why Gate 1 AUC is `0.8265` vs CVAE `0.8023`:** The single dominant giveaway is page-0 region count (`regions_p0 = 100.6` vs `real-train = 116.1`, `z = -0.76`, `w = -1.08`), driven intentionally by the `unified_upper` branch preferring sparse non-quadrant boutique donors (`Flow-Unif p0 = 97.7`, matching strictly unseen Gate-2 boutique docs at `p0 = 100.3` / `med = 98.0`!). Against the dense multi-page liner training set (`real-train`), boutique-calibrated sparsity shifts Gate 1 AUC up by `+0.024`, while lifting within-layout diversity to **`0.598`** (#1) and Gate A `>= 0.75` coverage to **`7.3%`** (#1).
- **Multi-seed Gate C parity (`n=380` matched, 3 seeds `3571/4242/7777`):** The single-seed `n=200` dip (`0.4987`) is HistGB seed variance (`±0.013`); across 3 seeds at full matched pool (`n=380`), **`Macro-Flow` = `0.5389 ± 0.0112`** vs **`Macro-CVAE` = `0.5396 ± 0.0137`** (statistical parity, with Flow outperforming CVAE on `shipper` `+0.043`, `goods` `+0.021`, `route`, `vessel_voyage`, and `dates_issue`).

### Post-Pilot Execution Commands
```bash
# 1. CPU-safe full train + 4-Gate evaluation (reusing freshly extracted 148-D blueprints)
python scripts/train_and_eval_macro_flow.py \
  --out-dir artifacts/macro-layout-flow-v1 \
  --reuse-blueprints artifacts/macro-layout-flow-v1/extracted-blueprints.jsonl \
  --epochs 300 --n-sample-blueprints 650 --device cpu

# 2. Full post-pilot GPU train (300 epochs) + 7-arm 4-Gate race + Gate D R33 zero-shot audit
bash scripts/run_macro_flow_upgrade.sh
```
