# 06 — `MacroLayoutDiTFlow` (v3): 21 Fine-Grained Field Slots, Set-Transformer/DiT Backbone, Flow Inpainting & `FlowEdit` Augmentation

This guide documents the **v3 Macro-Layout upgrade** implementing **Proposals #1 & #2** alongside our expanded, 100%-raster-backed, 100%-leak-free blueprint corpus (`1,369` blueprints) and 3-way page bucket taxonomy (`1_page` / `2_page` / `3plus_page`).

**Primary Code & Artifacts:**
- Schema (21 fine slots + `DIT_FLOW_DIM = 258` + 20-D condition): [`schema.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/schema.py)
- Multithreaded 21-slot visual-cell extractor & gold-raster join: [`extractor.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/extractor.py)
- Stage 1 Page-0 DiT OT-CFM + Warm-Started Mask-Conditioned Inpainting + `FlowEdit`: [`flow_model.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/flow_model.py)
- Stage 2b Continuation DiT OT-CFM + Warm-Started Mask-Conditioned Inpainting: [`continuation_flow.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/continuation_flow.py)
- Configurable Flow Optimizers (`ScheduleFreeAdamW` default + `AdamW`): [`optimizers.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/optimizers.py)
- Dual-Topology Realizer (fine-slot footer seam + balanced donor cap + R34 canonicalization): [`realizer.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/realizer.py)
- Two-Stage Base & Inpaint Training CLI + YAML Config: [`train_multipage_flow_v4.py`](file:///d:/Projects/DocumentParsing/scripts/train_multipage_flow_v4.py), [`inpaint_multipage_flow_v4_schedulefree.yaml`](file:///d:/Projects/DocumentParsing/configs/flow/inpaint_multipage_flow_v4_schedulefree.yaml)
- Proposal #2 Inpainting & Failure-Mode Augmentation CLI: [`augment_failure_layouts.py`](file:///d:/Projects/DocumentParsing/scripts/augment_failure_layouts.py)
- Inpainting Unit & Warm-Start Equivalence Suite: [`test_inpaint_flow_v4.py`](file:///d:/Projects/DocumentParsing/tests/test_inpaint_flow_v4.py)
- Trained v3 Checkpoint & 4-Gate Benchmark Report: [`macro-layout-flow-summary.json`](file:///d:/Projects/DocumentParsing/artifacts/macro-layout-flow-v3/macro-layout-flow-summary.json)

---

## 1. What Changed in v3 (And Why)

1. **Expanded `1,369`-Doc 100%-Raster-Backed, Zero-Leakage Corpus:**
   - **100% Gold-Raster Snapping:** Previously, all `490` gold blueprints had `0.0%` visual cell snapping because `real-train.jsonl` uses anonymized `doc_<id>` keys while rasters live under `pdf_<source_sha256>` in `filtered-bl-swb-max5-1918-ppocr6-v1/rasters/`. `build_doc_to_raster_id_map()` joins `doc_<id> → pdf_<source_sha256>` via [`r30-full-rebase-20261102/sources/`](file:///d:/Projects/DocumentParsing/artifacts/paddle-migration/r30-full-rebase-20261102/sources), matching **`490 / 490` (`100.0%`)** gold rasters with `0` aspect mismatches.
   - **Cross-ID Leakage Firewall:** Mapping both gold (`490`) and eval (`170`) to their true `pdf_<sha>` IDs caught and removed **`1` subtle cross-ID eval leak** and **`5` gold-silver duplicates** from `silver-mining-885.jsonl` (`727 → 721` strictly clean silver docs).
   - **158 Leak-Free Hard-Layout Recovery:** Recovered all **`158`** leak-free PDFs from `corpus-splits.json` that failed strict R33 JSON validation during silver mining (verified `0` overlap with eval `170`, gold `490`, and Gate-2 `150`; `98.7%` rich real B/Ls, `p50 = 118` lines) via visual-cell + caption extraction (`label_source="visual_caption_unlabeled"`), with ISO-6346 container-count and text negotiability inference.
   - **Result:** Visual form-cell coverage jumped from `59.7%` → **`97.7%` (`1,338 / 1,369`)**, gold zone snapping jumped **`0.0% → 38.9%`**, and overall coarse-zone snapping jumped **`23.8% → 38.5%` (`+61.8%` relative)**!
2. **3-Way `PageBucket` (`1_page`, `2_page`, `3plus_page`) + Balanced Donor Reuse Cap:**
   - `LayoutCondition` expanded from `19-D` to **`20-D`** across `schema.py`, `extractor.py`, `hybrid_pool.py`, and `realizer.py`.
   - Unlocks all `103` `3plus_page` donors (`89` 3-page + `14` 4-page, `78` quadrant-clean) in `HybridTemplatePool` under realistic `35% / 40% / 25%` page weights.
   - `RealizationConfig.max_donor_uses` + inverse-usage balanced sampling eliminates pilot-style donor collapse (`39×` top donor reuse → `max_use = 8` across `315` unique donors).
3. **Proposal #1 — 21 Fine-Grained Field Slots + Set-Transformer / DiT Velocity Backbone (`MacroLayoutDiTFlow`):**
   - Splits coarse `route_vessel` into `6` individual route cells (`pre_carriage`, `place_of_receipt`, `vessel_voyage`, `port_of_loading`, `port_of_discharge`, `place_of_delivery`), splits coarse `footer_issue` into `5` individual footer cells (`freight_terms`, `declared_totals`, `place_of_issue`, `issue_sob_date`, `signature_stamp`), and separates `booking_export_ref` and `forwarding_agent`—giving **21 fine slots** snapped to individual ruled cells!
   - Replaces the flat `148-D` MLP with a **`2.02M`-parameter Diffusion Transformer (`MacroLayoutDiTFlow`, 4 layers × 6 heads, `d_model = 192`)** over `22` tokens (`21` fine-slot tokens × `10-D` + `1` global page/cargo-grid token × `48-D` = **`258-D`**), modulated by **AdaLN-Zero** (`Peebles & Xie, ICCV 2023`).
   - **Native Absent-Slot Masking:** Velocity MSE on `(cx, cy, w, h, font_h, pitch, align)` is multiplied by `gt_present` so absent optional slots never inject fake zero-padding bias into the velocity field, while `present` (`dim 0`) is always supervised.
   - **Vectorized 21-Slot LACE Penalties:** Time-weighted ($t^2$) pairwise fine-slot overlap (`210` pairs) + fine vertical band hierarchy + 5-column cargo boundary ordering, followed by deterministic `project_fine_slots()` yielding **`0.000000`** overlap on both 10 coarse zones and all 21 fine slots!
4. **Proposal #2 — Exact OT Flow Inpainting & `FlowEdit` Partial-Noise Failure-Mode Augmentation:**
   - **Flow Inpainting (`inpaint_dit_flow_blueprints`):** Pins any subset of the 21 fine slots onto the exact OT linear interpolation path $x_{\text{pin}}(t) = (1 - t)x_0 + t x_1^{\text{seed}}$ at every Heun RK2 step while unpinned slots attend to the pinned tokens via cross-slot self-attention and flow freely into coherent geometry.
   - **`FlowEdit` Partial-Noise Augmentation (`augment_around_blueprints`):** Given hard/failed real template blueprints $\{x_1^{\text{fail}}\}$, jumps partially backward along the OT path to $x_{t_{\text{start}}} = (1 - t_{\text{start}}) x_0 + t_{\text{start}} x_1^{\text{fail}}$ (`t_start = 0.45` default) and integrates forward $t_{\text{start}} \to 1.0$, generating structurally faithful geometric neighbors in the neighborhood band `[min_l1_novelty, max_l1_distance]`.

---

## 2. DiT Architecture & Token Flow

```mermaid
flowchart TD
    XT["Noisy State x_t (258-D)"] --> SPLIT{"Split Token Stream"}
    SPLIT --> SLOTS["21 Fine-Slot Tokens (21 x 10-D)\n[present, cx, cy, w, h, fh, lp, align(3)]"]
    SPLIT --> GLOB["1 Global Page/Cargo Token (48-D)\n[cargo_grid, placements, aux, hints, aspect, topo, density]"]

    SLOTS --> SP["Linear(10 -> 192) + Slot ID Embed"]
    GLOB --> GP["Linear(48 -> 192) + Global ID Embed"]
    SP --> CAT["Token Sequence (22 x 192)"]
    GP --> CAT

    T["Scalar Time t"] --> TE["Sinusoidal Fourier Embed (64-D)"]
    C["20-D LayoutCondition (w/ 15% CFG drop)"] --> CE["Condition MLP (64-D)"]
    TE --> MOD["mod_emb (128-D)"]
    CE --> MOD

    CAT --> DIT["4 x DiTBlock (d=192, 6-Head Cross-Slot Self-Attn + GELU FFN)\nAdaLN-Zero: (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)"]
    MOD --> DIT
    DIT --> FN["Final AdaLN-Zero LayerNorm"]
    MOD --> FN
    FN --> OUTS["Slot Head (21 x 10) + Global Head (48)"]
    OUTS --> V["Predicted Velocity v_theta(x_t, t, c) (258-D)"]
```

---

## 3. Measured Before-vs-After Benchmark (`v1` MLP Flow vs. `v3` DiT Flow)

Both models were trained for `240` epochs on CPU with identical Heun RK2 `24`-step CFG (`1.35`) sampling and evaluated on the full 4-Gate Zero-Training Scoreboard:

| Metric | `v1` MLP Flow (`148-D`, `1,217` bps) | **`v3` DiT Flow (`258-D`, `1,369` bps)** | Measured Delta (`v3 − v1`) |
|---|---:|---:|---|
| **Parameters** | `1,307,796` | `2,017,722` | `+709,926` (4-layer 6-head DiT) |
| **Docs With Visual Cells / Snapped Zones** | `59.7%` / `23.8%` | **`97.7%` / `38.5%`** (`34.2%` fine 21-slot) | **`+38.0 pp` cells / `+14.7 pp` snapped** |
| **Best Val Velocity MSE** | `0.05881` | **`0.05771`** | **Lower velocity error** despite 21 fine slots |
| **Coarse Active-Dim Std Ratio (`mean` / `p50`)** | `0.864` / `0.894` | **`0.904` / `0.987`** (`258-D` p50 = `1.009`) | **`+4.0 pp` mean / `+9.3 pp` median!** |
| **Blueprint NN L1 Distance to Real** | `0.0466` | **`0.0438`** | Closer to real manifold, zero memorization |
| **Sampled Overlap (Coarse / 21 Fine Slots)** | `0.000000` / N/A | **`0.000000` / `0.000000`** | `100.0%` exact zero overlap |
| **Sampling Speed (`650` blueprints, CPU)** | `~0.3 s` | `12.30 s` (`52.9 bps/s`) | Fast on CPU (`< 0.5 s` on GPU) |
| **CPU Train Time (`240` epochs) / Peak Py Mem** | `111.4 s` / — | `497.9 s` / `722.6 MB` | `~4.5×` heavier on CPU (`~30–45 s` on GPU) |
| **Realized Docs / Donor Diversity** | `399 / 650` (`61.4%`, uncapped) | `270 / 650` (`41.5%`, `max_donor_uses=8`, **`315` unique donors**) | Zero donor collapse (trade-off: hard cap reduces accept rate from `~61%` to `41.5%`) |
| **Page Bucket Realism (`1p / 2p / 3+p`)** | Lumped `1p / 2+p` (`n_pages` low) | **`91 / 136 / 43`** (`33.7% / 50.4% / 15.9%`, `n_pages=1.82` vs real `1.93`) | Matches real multi-page length (`z_shift = -0.141`) |
| **[Gate 1] Realism AUC (`0.50` = ideal, ↓ better)** | `0.8243 ± 0.0196` | **`0.7775 ± 0.0544`** | **`-0.0468` (`-4.7 pp` major realism jump!)** |
| **[Gate 1] Within-Layout Diversity** | `0.5989` (real `0.5715`) | **`0.5987`** (real `0.5715`) | Maintained #1 diversity |
| **[Gate A] Unseen Boutique `well >= 0.75`** | `7.3%` (`+0.0126`, `n=399`) | **`8.0%`** (`+0.0101`, `n=270` docs) | **`+0.7 pp`** well-covered on `32%` fewer docs |
| **[Gate B] Forensic Purity (9 checks)** | `100.00%` (`399/399`) | **`100.00%`** (`270/270`, `0` violations) | Maintained `100.00%` clean |
| **[Gate C] TSTR Unseen Transfer `Δ Macro-F1`** | `-0.0189` (`0.5722 → 0.5533`) | **`-0.0085`** (`0.5578 → 0.5493`) | **`+1.04 pp` closer to Base!** |

### Proposal #2 Live Probe Verification (Against Trained `v3` Checkpoint)

1. **Probe #1 — Exact OT Flow Inpainting ([`probe-inpaint/augmentation-report.json`](file:///d:/Projects/DocumentParsing/artifacts/macro-layout-flow-v3/probe-inpaint/augmentation-report.json)):**
   - Pinned `6` fine slots (`shipper, consignee, port_of_loading, place_of_delivery, place_of_issue, issue_sob_date`) on `8` real gold seeds × `4` samples = `32` blueprints in **`0.937 s`**.
   - **`pinned_mean_l1_error = 0.000306`** (`max = 0.002155`) vs. **`unpinned_mean_l1_variation = 0.093665`** (`306×` separation!).
   - Realized **`31 / 32` (`96.9%`)** with **`100.00%` Gate-B purity (`0` violations)**, `66` unique donors (`max_use = 2`), balanced `1_page: 16 / 2_page: 8 / 3plus_page: 7`.
2. **Probe #2 — `FlowEdit` Failure-Mode Targeted Augmentation ([`probe-flowedit/augmentation-report.json`](file:///d:/Projects/DocumentParsing/artifacts/macro-layout-flow-v3/probe-flowedit/augmentation-report.json)):**
   - Generated `6` neighbors per seed across `8` real gold seeds (`48` blueprints, `t_start = 0.45`, `13` Heun steps) in **`0.633 s` (`75.8 bps/s`)**.
   - **`mean_zone_overlap_area = 0.000000`**, **`mean_fine_slot_overlap_area = 0.000000`**.
   - Neighborhood distance to seed: `min = 0.0612`, **`p50 = 0.0785`**, `max = 0.1170` (`100.0%` inside target band `[0.008, 0.16]`).
   - Realized **`45 / 48` (`93.8%`)** with **`100.00%` Gate-B purity (`0` violations)**, `100` unique donors (`max_use = 2`), balanced `1_page: 24 / 2_page: 12 / 3plus_page: 9`.

---

## 4. v4 Upgrade: Warm-Started Mask-Conditioned Flow Inpainting (Stage 1 + Stage 2b)

While training-free OT-rail replacement (`inpaint_conditioning=False`) works out of the box on any base checkpoint, unpinned slots at early timesteps ($t \approx 0$) only see noisy interpolants of the pinned slots rather than their sharp final walls. For production layout diversification—especially generating clean structural variations of **high-descendant or rare real parents** (dangerous goods, 0-container breakbulk/LCL, Master B/Ls, multi-page forms) alongside brand-new synthesized templates—both Stage 1 (`MacroLayoutDiTFlow`) and Stage 2b (`ContinuationPageDiTFlow`) now support **native warm-started mask-conditioned Flow Inpainting** (`inpaint_conditioning=True`).

### How It Works at a Glance

> **Full mathematical derivation & diagram:** See **[04 — Flow Matching Foundations, Section 6.1](file:///d:/Projects/DocumentParsing/docs/macro-layout-generation/04-flow-matching-and-macro-layout-flow.md)** for the exact equations, architecture diagram, and band definitions.

1. **Zero-Init Warm-Start from Winning `v4` Base Checkpoints (`warm_start_inpaint_dit_from_base`):**
   - Widens `slot_in_proj` (`10 → 21`: `[slot_x, is_pinned, clean_slot]`) and `global_in_proj` (`G → 3G`: `[glob_x, glob_mask, clean_glob]`).
   - Copies all pretrained weights verbatim from our winning `v4` base checkpoints and zero-initializes only the newly added mask/context projection columns (ControlNet / Flux-Fill pattern):
     - **Stage 1 Page-0 (`trained-v4-xl`, `@best_epoch=1295`):** `2,017,722 → 2,038,266` params (`+1.0%`), verified live `max_diff(mask=0) = 1.43e-6`.
     - **Stage 2b Continuation (`trained-v4-long`, `@best_epoch=580`):** `2,175,552 → 2,186,112` params (`+0.5%`), verified live `max_diff(mask=0) = 1.43e-6`.
2. **No Separate Dataset Required (Dynamic On-the-Fly Structured Mask Curriculum):**
   - Reuses the exact same `artifacts/macro-layout-flow-v4/{page0,continuation}-blueprints-v4.jsonl` files (`1,870` Page-0 + `1,724` Continuation blueprints) with **zero static mask duplication on disk**.
   - Every minibatch samples fresh binary masks via `sample_inpaint_pin_masks` (`InpaintMaskConfig`): **20%** empty mask (preserves pure unconditional/CFG generation), **30%** semantic band mask (`5` Page-0 band groups / `4` Continuation band groups), **30%** random Bernoulli slot pinning (`0.15–0.75`), and **20%** surgical local edits (`1–3` unpinned slots on Page 0; `1–2` on Continuation), plus `35%` global-token group pinning.
3. **Clean-Wall Conditioning, Unpinned Velocity Loss & Composite LACE:**
   - Pinned slots remain locked at their exact clean coordinates $x_1$ across all $t \in [0, 1]$ (`x_t_eff = pin_mask * x_1 + (1 - pin_mask) * x_t`).
   - Presence-masked velocity MSE is evaluated **only on unpinned dimensions** `(1 - pin_mask)`, while LACE overlap, hierarchy, cargo column-order, and 2-column legal separation penalties evaluate on the **composite layout** `pin_mask * x_1 + (1 - pin_mask) * x_1_hat` so newly generated slots explicitly respect pinned boundaries.
4. **Clean-Wall Heun RK2 Inference, Fixed Validation Grid & `ScheduleFreeAdamW`:**
   - `_integrate_heun_cfg_range` auto-detects `model.inpaint_conditioning=True` and holds pinned slots cleanly at `x1_pin` across every RK2 substep (`0.000000` pin drift).
   - Trains with `ScheduleFreeAdamW` (`lr=3e-4`, `wd=1e-4`, `warmup_fraction=0.05`, explicit `optimizer.train()` / `optimizer.eval()` weight swap) and selects `best_epoch` on a deterministic fixed 8-point `(x0, t, pin_mask)` validation grid reporting both `val_base_vel_mse` and `val_inpaint_vel_mse`.

### Continuation Page Inpainting (Python API)

```python
from pathlib import Path
from document_ocr.synthesis.direct_layout.macro_layout.continuation_flow import (
    inpaint_continuation_blueprints,
    load_continuation_dit_checkpoint,
)
from document_ocr.synthesis.direct_layout.macro_layout.continuation_schema import (
    ContinuationPageBlueprint,
)

cont_inpaint = load_continuation_dit_checkpoint(
    Path("artifacts/macro-layout-flow-v4/trained-v4-inpaint/stage2-continuation-dit/continuation_page_dit_flow.pt"),
    device="cuda",
)
seed_conts = [
    ContinuationPageBlueprint.model_validate_json(line)
    for line in Path("artifacts/macro-layout-flow-v4/continuation-blueprints-v4.jsonl")
    .read_text(encoding="utf-8")
    .splitlines()[:8]
    if line.strip()
]

# Pin repeat header & left legal column; regenerate remaining continuation body/footer slots
varied_conts = inpaint_continuation_blueprints(
    cont_inpaint,
    seed_conts,
    pinned_slots=["repeat_header_banner", "repeat_bl_number", "repeat_page_number", "legal_clauses_col1"],
    n_per_seed=4,
    pin_global=False,
    n_steps=24,
    cfg_scale=1.45,
    seed=4201,
    device="cuda",
)
```

---

## 5. Production Commands (Training, Inpainting & Failure-Mode Augmentation)

```bash
# 1. Train v4 Warm-Started Mask-Conditioned Flow Inpainting (Stage 1 Page-0 + Stage 2b Continuation)
#    Reuses artifacts/macro-layout-flow-v4/ blueprints with ScheduleFreeAdamW + fixed 8-point val grid.
/home/davidn/.local/share/venvs/documentparsing-train/bin/python \
  scripts/train_multipage_flow_v4.py \
  --config configs/flow/inpaint_multipage_flow_v4_schedulefree.yaml

# 2. Native Mask-Conditioned Page-0 Flow Inpainting (varying cargo/footer around pinned carrier header/parties)
python scripts/augment_failure_layouts.py \
  --mode inpaint \
  --checkpoint artifacts/macro-layout-flow-v4/trained-v4-inpaint/stage1-page0-dit/macro_layout_dit_flow.pt \
  --blueprints-jsonl artifacts/macro-layout-flow-v4/page0-blueprints-v4.jsonl \
  --pin-slots header_banner,bl_number,booking_export_ref,shipper,consignee,notify \
  --n-per-seed 4 --realize --max-donor-uses 8 --max-single-record-donor-uses 2 \
  --out-dir artifacts/macro-layout-flow-v4/inpaint-batch

# 3. Proposal #2B: FlowEdit Failure-Mode Targeted Augmentation around hard/rare doc IDs
python scripts/augment_failure_layouts.py \
  --mode augment \
  --checkpoint artifacts/macro-layout-flow-v4/trained-v4-inpaint/stage1-page0-dit/macro_layout_dit_flow.pt \
  --blueprints-jsonl artifacts/macro-layout-flow-v4/page0-blueprints-v4.jsonl \
  --doc-ids-file path/to/hard_train_doc_ids.txt \
  --t-start 0.45 --n-per-seed 8 --realize --max-donor-uses 8 --max-single-record-donor-uses 2 \
  --out-dir artifacts/macro-layout-flow-v4/targeted-aug-r34
```
