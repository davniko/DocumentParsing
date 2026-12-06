# R34 Spatial-2D, Dr. GRPO & Synthesis Quality Roadmap

**Date:** 2026-12-03  
**Scope:** Forensic diagnosis of R34-v1 (`r34-r64-local-e12-spatial2d-flow-inpaint-ipf12000-v1`), completed training/synthesis bug fixes, exact architecture clarification (templates, donors, bounding-box tightness & PaddleOCR parity), dataset coverage-gap audit, ranked dataset proposals (R34-v2 → R35), and our pre-training validation ladder.

---

## 1. Executive Summary & R34-v1 Forensic Findings

The first live R34 run (`r34-r64-local-e12-spatial2d-flow-inpaint-ipf12000-v1`, stopped at epoch 6 / `checkpoint-1500`) revealed a crucial signal:

- **Even while doubly handicapped** (frozen `bfloat16` spatial norms/embeddings + 34–42% ungrounded `serviceMode` labels in `flow-inpaint-train.jsonl`), **R34-v1 ep 6 already beat R33 BEST (`step-1188`) on the apples-to-apples 57/60 mutually valid shared R33 schema:**
  - **Composite F1:** `0.9490` vs `0.9472` (`+0.18%`)
  - **Cargo Relation F1:** `0.9652` vs `0.9532` (`+1.20%`)
  - **Cargo Relation EM:** `0.9123` vs `0.8772` (`+3.51%`; `0.8833` across all 60 docs — new all-time high)
  - **New R34 fields (58 valid JSON docs):** `bookingNumber` `56/58` (`96.6%`, `F1=0.9310`), `numberOfOriginals` `56/58` (`96.6%`, `F1=0.9630`).
- **Why headline R34-v1 ep 6 (`0.9321`) trailed R33 BEST (`0.9428`):**
  1. **`SpatialBBoxEncoder` `bfloat16` precision freeze:** `checkpoint-750 → 1500` diff proved `mlp.1.weight` (`0.0%` changed), `mlp.3.weight` (`0.0%` changed), `page_embed.weight` (`94.3%` frozen), `role_embed.weight` (`89.6%` frozen), and `AdamWScheduleFree` `z`/`exp_avg_sq` states were quantized in `bfloat16` (ULP `0.0078` at `1.0 >> lr=5e-4`).
  2. **Floating-field donor-zone ungrounding in `flow-inpaint-train.jsonl`:** `_merge_service_modes` OR-unioned `serviceMode` across all 3 donors `(A, B, C)` even from discarded zones, inflating `serviceMode` (`84.2% → 95.5%`), `loadMode` (`48.5% → 68.1%`), and `handover` (`54.8% → 76.4%`) while dropping OCR grounding to `51.7%` (`loadMode` strict) and `62.8%` (`originHandover`). This caused `6/7` non-JSON `serviceMode` errors at `step-1500` (`serviceMode` F1 dropped `0.9109 → 0.8800`) and rising `eval_loss` (`0.0428 → 0.0454`).
  3. **Persistent `2/60` greedy repetition loops (`eos% = 96.7%` vs R33 `100.0%`):** `doc_5e03e6`/`doc_e42f74` at ep 3 (resolved by ep 6) and `doc_217e91`/`doc_5222fa` at ep 6.

---

## 2. Completed Bug Fixes & Verified Improvements

All items below are already implemented and proven by unit tests (`76/76` passing) and live probes:

### 2.1 Spatial-2D SFT Stack
- **Strict `float32` master weights (`spatial_embeddings.py`):** `install_spatial_encoder()` now keeps `SpatialBBoxEncoder` master weights strictly in `torch.float32` (matching PEFT LoRA weights); forward casts `delta.to(dtype=inputs_embeds.dtype)` cleanly. `from_pretrained()` also defaults to `torch.float32`.
- **Embedding initialization & dead-parameter cleanup (`spatial_embeddings.py`):** `page_embed` and `role_embed` initialize with `std=0.05` and exact-zero `padding_idx=0` row (prevents drowning Fourier features at step 0); `self.out_norm` is `nn.Identity()` under `output_init="zero_linear"` (zero unused parameters).
- **1D RMSNorm decay exclusion (`runtime.py`):** `SpatialOptimizerMixin.create_optimizer` now requires `param.ndim >= 2` for decay, keeping `_RMSNorm` weights (`mlp.1.weight`, `mlp.3.weight`) out of weight decay.
- **Confirmed dimension upgrade (`spatial_config.py` + both R34 YAMLs):** Raised `hidden_dim: 512 → 640` (matches T5Gemma2 `d_model=640`, eliminating the projection bottleneck), `page_embed_dim: 32 → 64`, `role_embed_dim: 16 → 32`, keeping `num_layers: 2`, `num_fourier_bands: 8` (`max_freq=128` = `1/256` page resolution), `projection_type: fourier_mlp`. Total size: **`1,662,176` params (`6.65 MB` fp32, `<0.6%` of 270M)**.

### 2.2 Dr. GRPO RLVR Stack (Audited & Hardened Ahead of Post-Training)
- **Exact encoder-once backprop + true reference KL (`grpo_trainer.py`):** Previously, PPO backward used detached rollout `encoder_outputs` (so **all encoder LoRA layers and `spatial_encoder` got `grad=None`**) and `ref_lp` under `disable_adapter()` reused policy's `encoder_outputs`. Fixed via `_backward_grpo_group_encoder_once()` (encodes once with grad, accumulates micro-batch decoder grads onto `enc_leaf` with unbiased rollout-weighted scaling `(end - start) / total_rollouts_in_step`, then calls one `enc_out.backward(enc_leaf.grad)` — proven bit-close within `atol=1e-5` to naive full-batch backprop) and fresh `ref_enc_h` under `disable_adapter()`.
- **`float32` spatial loading + `enable_input_require_grads()` + `train_spatial_encoder` enforcement (`grpo_trainer.py`):** Prevents `bfloat16` spatial freeze, prevents reentrant gradient-checkpointing grad drop when `embed_tokens` is frozen, and honors `train_spatial_encoder=False` even when `merge_sft_adapter_into_reference=False`.
- **LR schedule & optimizer param groups (`grpo_trainer.py`):** Moved `scheduler.step()` outside `for _ in range(ppo_epochs)` so cosine schedule aligns with `global_step`/`max_steps`; added `_build_grpo_optimizer()` splitting decay/no-decay (`ndim >= 2`) and spatial `lr_multiplier`/`weight_decay`.
- **Clean grounding, eval filter & vLLM spatial fail-loud (`grpo_trainer.py`, `grpo_rewards.py`):** Stripped prompt affixes from `raw_source_text`, disabled difficulty filtering on `eval_pool`, failed loudly if `vllm_server` is requested with `spatial_features != None`, and added `".bookingNumber"` to `_GROUNDED_LEAF_SUFFIXES`.

### 2.3 Donor-Zone Realizer Grounding & Deduplication Fixes
- **Surviving-zone reconcilers (`r34_fields.py`, wired into `realizer.py`, `quadrant_mix.py`, `zone_mix.py`):**
  - `reconcile_surviving_service_mode`: Only carries `loadMode` / `(originHandover, destinationHandover)` into the merged target when explicit OCR evidence survived inside that donor's **kept** regions (handles PaddleOCR concatenations like `FCLFCL`/`CYCY`, excludes `"PORT TO PORT"` title boilerplate at `0.0%` null-FP, fails closed on cross-donor conflicts or partial split leaks).
  - `reconcile_surviving_number_of_originals`: Eliminates the `77` broken flow docs where Donor C's upper-right `THREE (3)` was discarded while kept footer boilerplate `"one (1) original"` survived; cleanly adopts kept upper-right counts from Donor B when consistent.
  - `freight_arrangement_survived`: Rejects fail-closed when cutting Donor C at the seam discards Donor C's `"FREIGHT PREPAID/COLLECT"` header box.
- **Exact-text deduplication (`build_r34_flow_inpaint_dataset.py`):** Added global `joinedRawTextSha256` dedup across tracks/workers to eliminate the `321` duplicate texts (`143` groups, up to 18× copies of identical `(A, B, C)` text in small rare sub-pools).
- **Live Probe Proof (250 cached Flow blueprints, `238/250 = 95.2%` yield, `12.4 docs/s` 1-thread):**
  - `serviceMode` presence: `95.5% → 74.8%` (real `84.2%`)
  - `loadMode` grounding: `51.7% strict → 100.0%` (`101/101`)
  - `handover` grounding: `62.8% → 100.0%` (`110/110`)
  - `numberOfOriginals` grounding: `98.5% → 100.0%` (`176/176`)
  - `freight.paymentArrangement` grounding: `95.3% → 98.5%` (`202/205`, matching real `98.6%`)

---

## 3. Architecture Clarification: Templates, Donors, BBoxes & PaddleOCR Parity

### 3.1 What Are the Three Different "Template" Concepts?
1. **Compiled Real Templates (`r32-20261128`, 456 templates → `synthetic-train.jsonl`, `11,052` docs):**
   - Each of the 456 templates comes from a real PaddleOCR'd B/L whose variable regions (`PaddleBlock`s) were compiled with exact slot ownership and privacy rules (`catalog.json`).
   - `curated_campaign.py` generates **brand-new synthetic sample content & labels** (fresh parties, addresses, countries, vessels, containers, seals, goods, HS codes, weights, dates, booking numbers) and renders them into those slots using **`PaddleReflow`**.
   - **Result:** 100% synthetic content + authentic PaddleOCR density & box tightness, **but frozen to 456 real layouts**.
2. **Flow / Inpaint / FlowEdit Synthetic Layout Templates (`MacroLayoutBlueprint` → `flow-inpaint-train.jsonl`):**
   - Our Flow Matching / Inpaint / FlowEdit DiT models **already synthesize brand-new multi-page template layouts** (`5,236+` unique unseen geometries: continuous 2D zone boxes, aspect ratios, 21 fine field slots, 5 cargo columns, continuation rider pages).
   - **What "donors" are:** A Flow blueprint is an *empty architectural floorplan* (geometry without text). Today, `realizer.py` populates that floorplan by taking 2 or 3 completed documents (**Donors A, B, C**):
     - **Donor A:** Upper-Left Parties (Shipper/Consignee/Notify) + Route/Vessel band
     - **Donor B:** Upper-Right Title/Header + B/L No. + Booking/Export Refs
     - **Donor C:** Lower Cargo Table + Containers + Goods + Weights + Footer + Continuation Riders (Pages 2..N)
     It fits each donor's intact PaddleOCR text+box blocks into the Flow blueprint's target rectangles, rewrites cross-donor stale literals (B/L, booking, vessel, voyage, exporter/consignee country, rider ports), and reconciles all labels fail-closed.
   - **Result:** Brand-new unseen layouts + authentic real-B/L clutter/density (`Gate-1 AUC ≈ 0.58–0.65`), **but each zone's text/labels come from existing donor records rather than being synthesized fresh for that blueprint.**
3. **Direct Pure-Target / HTML-Rendered Templates (No Legacy Templates):**
   - *Naive empty-canvas coordinate printing (`Path A` probe / legacy `parametric_grammar.py`):* Prints raw JSON fields straight into Flow's 21 fine slots. **Proved insufficient (`Gate-1 AUC = 0.9992`, `55%` Gate-0 grounding):** produces sparse 58-region / 1,207-char pages (missing the 82–92% carrier boilerplate, sub-captions, legal T&C blocks, and freight schedules of real 150-region / 5,264-char B/Ls) and suffers cross-slot text collisions.
   - *Rich HTML/CSS Carrier Renderers → PDF → Real PaddleOCRv6 (**Option 3**):* Condition multi-style HTML/CSS forms on Flow blueprints, fill with 100% pure synthetic R34 targets + rich boilerplate/tables/stamps, render digital/scanned PDFs, and run **real PaddleOCRv6** to get true production OCR text, boxes, reading order, and noise.

### 3.2 How Accurately Do Our Current Synthetic BBoxes Encase Text & Match Real PaddleOCR?
Audit across all **18,296** current R34 documents:

| Split | N | `serialize(pages)==raw` mismatch | Exact Dup Texts | Regions P50 | Chars P50 | OOB Boxes | Overlap >50% | Y-Inv% | Char Aspect `(w/len)/h` P10/P50/P90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `real-train` | 600 | 0 | 0 | 150 | 5,264 | 0.00% | 0.05% | 0.02% | `0.35 / 0.50 / 0.70` |
| `validation` | 60 | 0 | 0 | 149 | 4,725 | 0.00% | 0.06% | 0.02% | `0.34 / 0.51 / 0.71` |
| `synthetic-train` | 11,052 | 0 | 0 | 156 | 5,606 | 0.00% | 0.06% | 0.00% | `0.34 / 0.51 / 0.70` |
| `flow-inpaint` (old v1) | 6,584 | 0 | 321 | 154 | 5,621 | 0.00% | 0.01% | 0.00% | `0.34 / 0.47 / 0.66` |
| `flow-inpaint` (hardened v3) | 6,493 | 0 | **0** | **150** | 5,650 | **0.00%** | **0.017%** | **0.00%** | `0.35 / 0.48 / 0.65` |

- **`synthetic-train.jsonl` ALREADY uses full `PaddleReflow`:** Every synthesized string is measured with calibrated `DejaVuSans` glyph widths, wrapped into physical lines, tightly boxed, collision-shifted vertically, and sorted in PaddleX 3.7.2 `rectangle_order`. Its char-aspect distribution (`0.34 / 0.51 / 0.70`) is virtually identical to real PaddleOCR (`0.35 / 0.50 / 0.70`).
- **`flow-inpaint-train.jsonl` preserves tight boxes through bounded scaling + literal x2-resizing:**
  - Every donor block enters `realizer.py` already tightly boxed (from `PaddleReflow` or real PaddleOCR).
  - `_place_atomic_block` preserves internal box proportions (`0.78 <= scale_x <= 1.00`, `0.95 <= font_scale <= 1.05`, `0.84 <= y_spacing_scale <= 1.00`, never inflating wider than `1.00`).
  - `_adjust_cargo_column_x` shifts column anchors (`65% source + 35% Flow`) while capping `nx2 <= nx1 + bw` so boxes aren't stretched.
  - `_rewrite_stale_literals` (`zone_mix.py:897-902`) proportionally adjusts `x2` (`ratio ∈ [0.35, 1.35]`) on rewritten B/L, vessel, voyage, country, and port lines.
  - **Small polish opportunities identified:**
    1. Raise `RealizationConfig.min_x_scale` from `0.78 → 0.85` (brings `flow-inpaint` char-aspect P50 from `0.47` right onto real `0.49–0.50` while keeping yield high).
    2. In `_rewrite_stale_literals`, guard `new_x2` against colliding with any same-row right-hand neighbor region (currently `Overlap%` is already `0.01%`, so this is a cheap safety hardening).

---

## 4. All-Split Coverage & Gap Audit (Avoiding Validation Overfitting)

We audited **37 domain/R34 strata** across `real-train` (`600`), `validation` (`60`), `synthetic-train` (`11,052`, `456` unique templates), and old `flow-inpaint` (`6,584`):

| Stratum | `real-train` (600) | `validation` (60) | `synthetic-train` (11,052) | Unique Synth Tpls | Old `flow-inpaint` (6,584) | Assessment |
|---|---:|---:|---:|---:|---:|---|
| `page_1 / 2 / 3+` | 31.8 / 45.8 / 22.3% | 40.0 / 38.3 / 21.7% | 30.4 / 48.8 / 20.8% | 151 / 212 / 95 | 35.6 / 40.2 / 24.2% | Well balanced |
| `ctr_0` (breakbulk/0-ctr) | 36 (6.0%) | 6 (10.0%) | 433 (3.9%) | **20** | 988 (15.0%) | Slightly over-allocated in flow (`15% → ~9–10%`) |
| `ctr_1 / 2–4 / 5+` | 61.7 / 22.3 / 10.0% | 48.3 / 31.7 / 10.0% | 64.2 / 20.0 / 11.9% | 315 / 90 / 32 | 46.2 / 22.5 / 16.3% | Strong multi-container coverage |
| `negotiable` | 50 (8.3%) | 7 (11.7%) | 937 (8.5%) | 28 | 487 (7.4%) | Matched |
| `bookingNumber` / `≠ B/L` | 47.3% / 19.5% | 48.3% / 26.7% | 52.9% / 20.9% | 230 / 95 | 49.8% / 21.4% | Well covered |
| `orig_0 / 1 / 3 / null` | 13.8 / 1.8 / 64.0 / 20.2% | 18.3 / 3.3 / 66.7 / 11.7% | 10.9 / 2.4 / 64.5 / 21.6% | 49 / **9** / 301 / 95 | 10.7 / 1.1 / 65.0 / 23.2% | **`orig_1` thin (`9` tpls)**; `orig_2` absent everywhere |
| `svc_null` | 95 (15.8%) | 10 (16.7%) | 1,566 (14.2%) | 70 | **294 (4.5%)** | Old bug (fixed → ~25% in probe; check balance) |
| `lm_FCL / lm_LCL` | 45.0% / 3.3% | 51.7% / 3.3% | 50.1% / 2.4% | 212 / **11** | 64.3% / 3.8% | **`lm_LCL` thin (`11` tpls)**; FCL fixed by reconciler |
| `ho_CY_CY / CY_FO / CFS` | 37.0 / 6.3 / 4.3% | 26.7 / 5.0 / 1.7% | 35.0 / 4.5 / 3.3% | 165 / 28 / 22 | 54.1 / 4.0 / 5.7% | CY_CY fixed by reconciler |
| `ho_FI_FO / DOOR / PORT+` | 3.0 / 2.2 / 1.3% | 8.3 / 6.7 / 1.7% | 3.3 / 2.4 / 1.6% | **11 / 11 / 7** | 4.9 / 2.9 / 3.8% | **Rare handovers thin (`7–11` tpls)** |
| `deliveryAgent / fwdAgent` | 47.7% / 8.2% | 48.3% / 11.7% | 46.8% / 12.0% | 216 / 45 | 48.8% / 12.8% | Strong coverage |
| `vesselImo / masterBL / DG` | 5.3 / 1.2 / 2.8% | 10.0 / 0.0 / 1.7% | 9.7 / 1.9 / 10.5% | 30 / **5** / 30 | 10.4 / 3.6 / 11.7% | Well covered (`masterBL` rare in real too) |
| `freight prepaid/collect/else` | 73.7 / 20.0 / 0.5% | 70.0 / 21.7 / 0.0% | 73.9 / 18.1 / 0.3% | 340 / 83 / **1** | 70.1 / 16.0 / 0.5% | Well matched |

### Two Crucial Findings From the Gap Audit
1. **51.3% of old `flow-inpaint-train.jsonl` (`3,377 / 6,584`) used at least one `real-train` donor (`138/600` real docs appeared `4,956` times total, with single real docs repeated `87–120×` each — e.g., `doc_98f6e8...`: `120×`, `doc_a67afe...`: `110×`, `doc_dc2f14...`: `110×`)**, even though **`synthetic-train.jsonl` ALREADY covers 100% of every real/val stratum** (7–315 unique templates per stratum!). That silently defeated Stratified IPF's `~3.5%` real-train cap and drove memorization + exact-text duplicates. Switching `flow-inpaint` to **100% synthetic-only donors** keeps `real-train` (`600` docs) strictly un-duplicated and makes `flow-inpaint` 100% synthetic content + 100% synthetic layouts.
2. **Real structural gaps are narrow and surgical — no reason to tune proportions to `validation.jsonl`:**
   - Do **not** match `validation.jsonl` (`N=60`) proportions (avoids validation overfitting). Match natural `real-train` (`N=600`) regimes with modest rare-stratum floors.
   - The **only** thin synthetic-template strata worth reinforcing if needed are `orig_1` (`9` tpls), `lm_LCL` (`11` tpls), `ho_FI_FO` (`11` tpls), `ho_DOOR_any` (`11` tpls), and `ctr_0` (`20` tpls). Flow/Inpaint recombination multiplies those across hundreds of novel upper/lower layouts, and if we want even fresher label diversity for `orig_1`/`orig_2` or `DOOR/CY`, we can synthesize a small targeted refresh (via `r34_fields.py` + `PaddleReflow`) without touching the whole 11k corpus.

---

## 5. Ranked Dataset Proposals (R34-v2 Now → R35 North Star)

### Proposal A (Recommended Immediate Step for R34-v2): "Pure-Synthetic-Donor Flow/Inpaint + Geometry/Gap Polish"
*Sits cleanly between Option 1 and Option 2 without needing a multi-day rewrite.*
1. **100% synthetic-only donors in `flow-inpaint-train.jsonl`:** Build `HybridTemplatePool` exclusively from `synthetic-train.jsonl` (`11,052` docs across `456` templates — **zero `real-train` donors**), keeping `real-train.jsonl` (`600`) completely pristine and un-duplicated.
2. **Clean R34 surviving-zone grounding + zero duplicates:** Uses our already-verified surviving-zone reconcilers (`serviceMode`, `numberOfOriginals`, `freight.paymentArrangement`) and global `joinedRawTextSha256` dedup (`DupTxt = 0`).
3. **Tighter bbox aspect parity:** Raise `RealizationConfig.min_x_scale` from `0.78 → 0.85` (and guard neighbor collision in `_rewrite_stale_literals`) so `flow-inpaint` char-aspect P50 moves from `0.47 → ~0.49–0.50` (matching real `0.50`).
4. **Balanced quotas (anchored to `real-train`, not `validation`):** Dial `ctr_0` quota from `15% → ~9–10%`, preserve modest representation for thin real strata (`orig_1`, `lm_LCL`, `ho_FI_FO`, `ho_DOOR_any`, `ctr_5plus`, `imo`, `deliveryAgent`, `3plus_page`), and verify `serviceMode` presence stays close to real (`~78–84%`).
5. **Optional targeted mini-refresh (only if Gate M1 proves a gap):** If our pre-training validation (below) shows weakness on `orig_1`, `lm_LCL`, or `DOOR` handovers, apply targeted `r34_fields.py` + `PaddleReflow` surface variation on a small 300–500 doc slice rather than regenerating all 11k docs.

### Proposal B (Intermediate Bridge — If Needed After R34-v2): Compiled Hybrid Flow Templates × `curated_campaign` + `PaddleReflow`
- Splice `(A, B, C)` zone slices **together with their compiled `r32-20261128` `PaddleBlock` ownership & privacy maps** into Flow blueprints, re-bind cross-seam shared variables (host shipper/vessel/B/L), and run `curated_campaign` + `PaddleReflow` to mint 100% fresh prose/labels onto those Flow layouts.
- **Effort:** ~1–2 days eng + wording LLM budget (or \$0 using cached wording banks).

### Proposal C (R35 North Star — Highest Quality All-Synthetic Target): Flow-Guided HTML/CSS Renderers → PDF → Real PaddleOCRv6
- Build 10–15 parametric HTML/CSS ocean-liner & boutique-forwarder form engines whose zone/column geometry is driven by Flow/Inpaint `MacroLayoutBlueprint`s, populate them from 100% pure synthetic R34 targets + **synthetically generated carrier legal/terms clauses, form headers, sub-captions, freight-table templates, and stamp/watermark variations** (designed as reusable filler/boilerplate modules so every rendered form matches real 82–92% non-target density without copying real carrier boilerplate verbatim), render digital + scan-augmented PDFs, run **real PaddleOCRv6**, and apply strict post-OCR Gate-0 grounding filters.
- **Effort:** ~3–5 days eng + LLM wording spend + PaddleOCRv6 GPU pass. Completely supersedes legacy templates and legacy samples with zero synthetic-vs-OCR gap.

---

## 6. Pre-Training Validation Ladder (Proof Before Full Training)

Every dataset build and model change must clear both tiers before launching a 12-epoch GPU run:

### Tier A — Zero-GPU Dataset & Geometry Gates (~3 min CPU)
1. **Gate 0 + Extended Gate B (Purity & R34 Grounding):** `100.0%` R34 schema valid, `100.0%` `serialize(pages, "none") == joinedRawText`, `0` exact duplicate texts, `0` OOB/collisions, `0` cross-split leaks, **`≥99%` OCR grounding** on every field (`serviceMode`, `numberOfOriginals`, `bookingNumber`, `freight`, containers, goods, split placement), plus visual PNG spot-check across tracks.
2. **Gate 1 (`realism_audit.py`):** Discriminator AUC vs `real-train` in authentic range (`~0.55–0.68`, proving realistic density/geometry), `Asp P50 ≈ 0.49–0.51`.
3. **Gate A (`pretrain_validation.py`):** Unseen-layout coverage improvement on the 150-doc Gate-2 boutique panel (`mean_max_sim` ↑, `% uncovered` ↓).
4. **Gate C (`pretrain_validation.py`):** CPU TSTR 9-role unseen-layout transfer Macro-F1 improves vs base `synthetic-train` alone.

### Tier B — Fast Model-Side Validation Gates (~5–45 min GPU, No Full Run)
1. **Gate M1 — Frozen R33-BEST Teacher-Forced NLL & Error Forensics (~3 min GPU, ZERO training):**
   - Evaluate frozen R33 BEST (`step-1188`) on 200 docs each from `real-train`, `synthetic-train`, and our rebuilt `flow-inpaint-train` (on shared R33 schema).
   - **Pass criteria:**
     - Teacher-forced NLL on `flow-inpaint` closely tracks `real-train` (`~0.04–0.08`) with no unexpected field-specific F1 collapse (proves OCR compilation & target grounding parity).
     - Inspect the **top 20 highest-loss `flow-inpaint` docs**: verify R33 errors come from genuine unseen layouts / hard relations (valuable training signal!), NOT synthesis/label artifacts.
2. **Gate M2 — Live Spatial-2D `fp32` Precision, Gradient & Causal Box-Sensitivity Probe (~5–15 min GPU):**
   - **20-step precision & gradient check:** Verify on real T5Gemma2 (`bf16`) + `SpatialBBoxEncoder (640/64/32)` + `AdamWScheduleFree` that `100%` of spatial weights and optimizer states (`z`, `exp_avg_sq`) stay `fp32`, all 14 tensors (`mlp.1`, `mlp.3`, `page_embed`, `role_embed`, `out_proj`) have non-zero `||Δw|| / ||w||`, and `||spatial_delta|| / ||token_embed||` grows smoothly.
   - **Causal 2D box-sensitivity check** (at first micro-checkpoint / epoch 1–3): Evaluate identical validation text under **(a) true 2D bboxes**, **(b) zeroed spatial delta**, and **(c) randomly permuted bboxes**. Confirm true bboxes strictly beat zeroed and permuted bboxes on `eval_loss` and `Cargo Relation F1/EM`.
3. **Gate M3 — Matched 3-Epoch Checkpoint Gate (~45 min GPU, optional early stop check):**
   - Compare epoch 3 (`step-750`) directly against R34-v1 `step-750` (`eval_loss=0.0428`, `Composite F1=0.9228`, `Cargo Rel F1=0.9467`, `serviceMode F1=0.896`, `eos%=96.7%`) and R33 `step-594` before committing to epochs 4–12.

### Tier A & Tier B — Verified Results on Hardened `flow-inpaint-train.jsonl` (Proposal A Complete)
- **Artifact:** `data/curated/mpci-bl-r34-paddle-spatial-v1/flow-inpaint-train.jsonl` (`6,493` docs, `5,204` unique layouts: `2,957` Flow + `2,596` paired Inpaint + `940` FlowEdit; SHA-256 `d85c5116c59ee2cb7340bb54e5ce90a7abbfd2a443bc37a97765b0423f2d3ee6`; synced into `manifest.json`, `dataset-view.json`, and R34 Flow+Inpaint YAML).
- **Zero leakage, zero duplication, zero field amputation, realistic length bounds:**
  - `0` real-train donors (down from `3,377` / `51.3%`), `0` real-train distractors (`8` synth-only distractors), `0` validation donors, `0` exact duplicate texts (down from `321`), `0` raw-text mismatches; draws cleanly from `4,317` unique synthetic records across `312` templates (`max single-rec uses = 48`).
  - **`0` amputated party/masterBL leaves across all `6,493` docs** (`has_amputated_party_details` + `masterBillOfLadingNumber` grounding; down from `575` dropped contactDetails + `95+` dropped address tails + `32` dropped masterBLs).
  - **`0` double-stacked dense legal T&C pages** (`max_legal_distractors = 1`, `max_total_chars = 33_000`, `MAX_SOURCE_TOKENS = 7_500`): `raw_tok` `P50 = 1,772`, `P90 = 6,140`, `P99 = 7,220`, **`max = 7,474`** (anchored to `real-train max = 7,225` / `synth max = 7,403`; down from `14,338`).
- **R34 Grounding & Purity:** `Gate-B clean = 100.0%` (`0` violations across all 9 defect classes); `loadMode = 100.00%` (`2,372/2,372`), `handover = 100.00%` (`3,518/3,518`), `freight.paymentArrangement = 100.00%` (`5,516/5,516` vs real `99.29%`), `numberOfOriginals = 99.61%` strict regex (`4,576/4,594`).
- **Geometry & Unseen Generalization (Tier A):**
  - `Regions P50 = 150` (**exact match to real `150`**), `Chars P50 = 5,650` (real `5,264`), `OOB = 0.000%`, `Overlap>50% = 0.017%` (real `0.05%`), `Char Aspect 10/50/90 = 0.35 / 0.48 / 0.65` (real `0.35 / 0.50 / 0.70`).
  - **Gate A (150 strictly unseen real Gate-2 layouts):** `mean_max_sim`: `0.6542 → 0.6771` (`+0.0229`), `% uncovered (<0.65)`: **`45.3% → 25.3%` (`-20.0 pp`)**, `% well-covered (≥0.75)`: `5.3% → 10.7%` (2×), **`64.7%` of unseen real layouts improved**.
  - **Gate C (TSTR 9-Role Unseen Transfer, `N_train=500`, eval on `validation.jsonl` `N=60`):** `50/50 synth + flow` (`0.5610`) beat base `synthetic-train` alone (`0.5593`, `+0.0017`).
- **Gate M1 (Frozen R33-BEST NLL Forensics — WSL RTX 4090, `13.1s` vs `1,634.2s` before):**
  - `real_train`: `tok_NLL = 0.04484`, `p50 = 0.04545`, `p90 = 0.05848`, `max = 0.10082` (`12.3s`)
  - `synthetic_train`: `tok_NLL = 0.04054`, `p50 = 0.04147`, `p90 = 0.05225`, `max = 0.09896` (`10.8s`)
  - **`flow_inpaint` (hardened):** **`tok_NLL = 0.05214`** (down from `0.07606`), **`p50 = 0.04556`** (within `+0.00011` of real!), **`p90 = 0.08295`** (down from `0.13855`), **`max = 0.16872`** (down from `0.55804` — `-69.8%`!). Top-4 audited docs are clean, genuine hard unseen multi-page/DG/reefer layouts with zero label defects.
- **Gate M2 (Live 20-step `fp32` Spatial-2D `640/64/32` Precision & Gradient Probe — PASSED):**
  - `1,662,176` spatial params strictly `torch.float32`; `100%` of `AdamWScheduleFree` `z`/`exp_avg_sq` states strictly `torch.float32`; peak VRAM `5.37 GB` (`~0.45s/step` with `gradient_checkpointing`); loss `1.2925 → 0.5225`; `||spatial_delta||/||token_embed||` grew smoothly `0.00334 → 0.16853`.
  - **0 frozen tensors across all 14 spatial tensors:** `mlp.1.weight` (`100.0%`, was `0.0%`), `mlp.3.weight` (`100.0%`, was `0.0%`), `page_embed.weight` (`94.12%` = `16/17` non-pad rows, was `5.7%`), `role_embed.weight` (`88.89%` = `8/9` non-pad rows, was `10.4%`), all MLP/out projections (`100.0%`).

---

## 7. R34-v2 SFT Final 12-Epoch Results & GRPO Base-Checkpoint Readiness Probe (2026-12-04)

### 7.1 Complete 12-Epoch Trajectory vs. R33 & R34-v1 (`N = 60` Validation)
`r34-r64-local-e12-spatial2d-flow-inpaint-ipf12000-v2` completed all 12 epochs (`3,000` steps, `331.0M` tokens, `19.32 h` on RTX 4090). `checkpoint-1500` (Ep 6) was exported as `final-adapter/` (including `final-adapter/spatial-encoder/`).

| Checkpoint | `eval_loss` | Native `CompF1` | Shared-R33 `CompF1` | Native `FieldF1` | `Cargo RelF1` | `Cargo RelEM` | `CatF1` | `JSON` | `Schema` | `EOS` | Mutually Valid `CompF1` (vs R33 BEST) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| R33 BEST Ep 6 (`1188`) | `0.04085` | `0.9428` | `0.9428` | `0.9175` | `0.9467` | `0.8667` | `0.9642` | `98.3%` | `93.3%` | `100%` | baseline |
| R34-v1 Ep 6 (`1500`) | `0.04542` | `0.9321` | `0.9313` | `0.9100` | `0.9447` | `0.8833` | `0.9418` | `96.7%` | `86.7%` | `96.7%` | `0.9490 (+0.18 pp, 57/60)` |
| **R34-v2 Ep 3 (`750`)** | **`0.04104`** | `0.9343` | `0.9331` | `0.9178` | `0.9507` | `0.8667` | `0.9345` | `98.3%` | `91.7%` | **`100%`** | `0.9383 (-0.64 pp, 58/60)` |
| **R34-v2 Ep 6 (`1500`)** | `0.04130` | **`0.9471`** | **`0.9460`** | **`0.9215`** | **`0.9620`** | **`0.9167`** | `0.9577` | `98.3%` | **`93.3%`** | **`100%`** | **`0.9519 (+0.71 pp, 58/60)`** |
| R34-v2 Ep 9 (`2250`) | `0.04229` | `0.9139` | `0.9127` | `0.9075` | `0.9139` | `0.8667` | `0.9204` | `95.0%` | `88.3%` | `100%` | `0.9561 (+0.67 pp, 56/60)` |
| R34-v2 Ep 12 (`3000`) | `0.04165` | `0.9246` | `0.9234` | `0.9212` | `0.9190` | `0.8833` | `0.9336` | `98.3%` | `91.7%` | `100%` | `0.9547 (+0.99 pp, 58/60)` |

- **Causal 2D Box-Sensitivity Probe (`step-750`, `N=60`):** `true_bbox = 0.07029` beat `flat_x = 0.09801` (`+39.4%`, `93.3%` win), `zero_delta = 0.10268` (`+46.1%`, `98.3%` win), and `perm_bbox = 0.14958` (`+112.8%`, `60/60 = 100.0%` win); `||spatial_delta|| / ||token_embed|| = 0.934`.
- **fp32 Spatial Weight Health:** `14/14` spatial tensors stayed strictly `torch.float32` and `100%` active across all intervals (`750 → 1500 → 2250 → 3000`; `out_proj.weight L2: 2.1049 → 2.2745 → 2.3747 → 2.4552`).

### 7.2 GPU GRPO Base-Checkpoint Readiness Probe (`grpo-checkpoint-readiness-probe.json`)
Measured teacher-forced sharpness/entropy/oracle across all `60` val docs (Part A) and live `G=4, T=0.75, top_p=0.95` rollout diversity / Pass@4 headroom across `14` hard/error docs (Part B):

| Checkpoint | Raw CE | Wrong Toks | Mean `H` | All `p₁>0.99` | Wrong `NLL_w` | Wrong `H_w` | Wrong `p₁>0.95` | Top-2 / Top-5 Oracle | `uniq/4` | Active GRPO% | `Greedy → Pass@4 R` | `Schm` Recovery |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| **Ep 3 (`750`)** | `0.07092` | `348` | **`0.1462`** | **`64.2%`** | **`6.319`** | **`0.838`** | **`37.1%`** | **`55.8% / 70.7%`** | `3.50` | **`100.0%`** | `0.7356 → 0.8330 (+0.0974)` | **`9/14 → 12/14`** |
| **Ep 6 (`1500`)** | **`0.07057`** | **`327`** | `0.1448` | `66.8%` | `6.923` | `0.704` | `43.4%` | `51.1% / 66.7%` | `3.50` | `85.7%` | `0.7493 → 0.8189 (+0.0697)` | `10/14 → 11/14` |
| Ep 9 (`2250`) | `0.07348` | `330` | `0.1265` | `77.3%` | `7.393` | `0.670` | `49.4%` | `49.7% / 63.3%` | `3.43` | `92.9%` | `0.6119 → 0.8447 (+0.2328)` | `7/14 → 11/14` |
| Ep 12 (`3000`) | `0.07221` | `336` | `0.1315` | `75.0%` | `7.131` | `0.664` | `50.6%` | `54.2% / 64.9%` | `3.36` | `85.7%` | `0.7181 → 0.8042 (+0.0861)` | `9/14 → 10/14` |

- **Recommended GRPO Base Checkpoint:** **`checkpoint-1500` (Epoch 6 = `final-adapter/`)**, paired with `T = 0.85, G = 8` — sits immediately before the Ep 6 → Ep 9 overcooking cliff (`p₁>0.99` jumps `+10.5 pp`, `H` drops `-12.7%`), retains global-minimum raw CE (`0.07057`), peak Composite F1 (`0.9471`), peak Cargo Rel EM (`91.7%`), and fully matured 2D spatial encoder (`final-adapter/spatial-encoder/`).
- **Pre-Launch Code Hardening Identified for `grpo_loss.py` / `grpo_trainer.py`:** Chunk `vocab = 256,000` fp32 `log_softmax` + `entropy` along sequence length `T` (and skip entropy autograd when `entropy_bonus_coef == 0.0`) + micro-batch `old_lp`/`ref_lp` by `micro_batch_rollouts` to prevent 15–49 GB VRAM OOM/PCIe paging on RTX 4090.

---

## 8. R34 Span-Dr.GRPO RLVR v1 Analysis & Root-Cause Diagnosis (2026-12-05)

### 8.1 Completed Run Summary (`r34-dr-grpo-span-rlvr-v1`)
- **Config:** [r34_dr_grpo_span_rlvr_local_offline.yaml](file:///d:/Projects/DocumentParsing/configs/training/deployment/r34_dr_grpo_span_rlvr_local_offline.yaml) — R34-v2 SFT Ep 6 (`checkpoint-1500`) merged into frozen reference base + fresh Encoder+Decoder RL LoRA (`r=32, α=32, use_rslora=true`, `15.19M` trainable params, `train_spatial_encoder: false`), difficulty-filtered active pool (`3,935/18,145` docs), `G=8, T=0.85, top_p=0.95, prompts_per_step=4, lr=1.5e-5` cosine, `kl_beta=0.025 (k3)`.
- **Execution Health (100% Clean):** Finished all `250` steps + `11` full 60-doc evals in **`3.60 hours` (`12,945.4s`)** (~`47.1s/step`, `~2.0 min/eval`). Active GRPO yield: **`79.1%`** (`1,000` active / `1,264` prompts = `10,112` rollouts, `264` zero-var skipped, `41` loop-stopped). Zero KL explosion (`mean KL = 0.00110`, `max = 0.00557`), healthy entropy (`0.120 → 0.089`), bit-exact frozen spatial sidecar (`14/14` tensors `torch.float32`, `max_abs_diff = 0.0`), and verified `100.00%` exact `json_span_attribution.py` alignment (`2,947/2,947` val GT leaves, `10,343/10,343` real-train GT leaves, `0` ungrounded GT triggers).

### 8.2 Full 11-Checkpoint Trajectory (All-60 vs. 56 Always-JSON-Valid Core)

| Step | All-60 `CompF1` | All-60 `FldF1` (`P / R`) | All-60 `RelF1` (`EM`) | All-60 `CatF1` (`EM`) | `JSON` | `Schm` | 56-Core `CompF1` | 56-Core `FldF1` (`P / R`) | 56-Core `CatF1` (`EM`) | 56-Core `W/T/L` | 56-Core `Pred/Ref` |
|---:|---:|---|---|---|---|---|---:|---|---|---|---|
| **0 (SFT Ep6)** | **`0.9472`** | `0.9218` (`93.2/91.2`) | `0.9620` (`91.7%`) | `0.9577` (`83.3%`) | `98.3%` | **`93.3%`** | `0.9585` | `0.9328` (`93.4/93.1`) | `0.9705` (`87.5%`) | baseline | `2711/2720` |
| 25 | `0.9214` | `0.9068` (`93.3/88.2`) | `0.9234` (`90.0%`) | `0.9338` (`86.7%`) | `96.7%` | `93.3%` | `0.9576` | `0.9288` (`93.2/92.5`) | `0.9742` (`89.3%`) | `8/33/15` | `2700/2720` |
| 50 | `0.9217` | `0.9092` (`93.4/88.6`) | `0.9258` (`91.7%`) | `0.9301` (`85.0%`) | `96.7%` | `93.3%` | `0.9603` | **`0.9345`** (`93.8/93.1`) | `0.9741` (`89.3%`) | `13/30/13` | `2701/2720` |
| 75 | `0.9227` | `0.9037` (`92.8/88.1`) | `0.9304` (**`93.3%`**) | `0.9338` (`85.0%`) | `96.7%` | `93.3%` | `0.9586` | `0.9295` (`93.3/92.6`) | `0.9741` (`89.3%`) | `9/29/18` | `2700/2720` |
| 100 | `0.9145` | `0.9015` (`92.5/87.9`) | `0.9217` (`91.7%`) | `0.9201` (`80.0%`) | `96.7%` | `88.3%` | `0.9489` | `0.9243` (`92.7/92.2`) | `0.9594` (`83.9%`) | `9/23/24` | `2707/2720` |
| 125 | `0.9126` | `0.8995` (`93.5/86.7`) | `0.9170` (`90.0%`) | `0.9212` (`81.7%`) | `95.0%` | `86.7%` | `0.9533` | `0.9303` (`93.6/92.5`) | `0.9667` (`87.5%`) | `15/21/20` | `2687/2720` |
| 150 | `0.9424` | `0.9092` (`92.3/89.6`) | `0.9620` (`91.7%`) | `0.9559` (`81.7%`) | `96.7%` | `90.0%` | `0.9575` | `0.9297` (`93.3/92.7`) | `0.9705` (`87.5%`) | `14/24/18` | `2703/2720` |
| 175 | `0.9224` | `0.9078` (`93.5/88.2`) | `0.9258` (`91.7%`) | `0.9336` (`86.7%`) | `96.7%` | `91.7%` | **`0.9611`** | `0.9333` (`93.8/92.9`) | **`0.9778`** (**`91.1%`**) | `15/26/15` | `2695/2720` |
| 200 | `0.9470` | `0.9181` (`92.7/90.9`) | `0.9620` (`91.7%`) | **`0.9610`** (`85.0%`) | `98.3%` | `91.7%` | `0.9600` | `0.9337` (`93.8/92.9`) | `0.9741` (`89.3%`) | `15/27/14` | `2695/2720` |
| **225** | `0.9471` | `0.9184` (`92.8/90.9`) | `0.9620` (`91.7%`) | **`0.9610`** (`85.0%`) | `98.3%` | `91.7%` | `0.9601` | `0.9340` (`93.9/92.9`) | `0.9741` (`89.3%`) | `15/28/13` | `2693/2720` |
| **250** | `0.9471` | `0.9183` (`92.7/90.9`) | `0.9620` (`91.7%`) | **`0.9610`** (`85.0%`) | `98.3%` | `91.7%` | `0.9602` | `0.9342` (**`93.9`**/`93.0`) | `0.9741` (`89.3%`) | **`15/28/13`** | `2694/2720` |

- **Headline Verdict:** **`checkpoint-1500` (SFT Ep 6) remains the all-60 production champion** (`0.9472` vs GRPO v1 converged `0.9471`, `Schema 93.3%` vs `91.7%`). However, on the **56 always-JSON-valid core docs**, Span-Dr.GRPO genuinely improved over SFT Ep 6 (`CompF1 +0.17 pp` at Step 250 / `+0.26 pp` at Step 175, `Field P +0.45 pp`, `CatF1 +0.36 pp` [all-60 new R34 high `0.9610`], `dFP=-13, dFN=+4`, net **`-9` field errors**, `15W/28T/13L`), with direct RLVR wins on grounded seal numbers (`sealNumbers`: `-5` net errors; `doc_7f6df7bd`), duplicate package hallucinations (`doc_5d6b477c`: `+11.7 pp CompF1`), and party/address cleanup (`doc_f0f120de`, `doc_66feaac3`, `doc_d87589f1`, `doc_27a8ec22`, `doc_217e911a`).
- **Single-Document Headline Bottleneck (`doc_5cabcd4b`):** The 10-container doc (`91` fields, `20` relations) dropped the backslash escape on `24\"OD` during Steps `25–125` (causing the entire `-0.025 CompF1` mid-run dip) and, after recovering JSON at Steps `150–250`, retained `7` container rows mistakenly placed inside `parties.notifyParties[1..7]` (`27` new FPs + `Schema=False` via `extra_forbidden`), which alone offset the `-9` net error gain across the other 56 docs.

### 8.3 Deep GPU Diagnostic Probe (`rlvr-deep-diagnostic-probe.json`) & Root Causes

Live RTX 4090 probe (`1,116s`) answered whether RLVR has real upside above SFT Ep 6 and why `v1` stalled:

1. **Experiment 1 — Real Validation RLVR Headroom IS Large (SFT Ep 6, `G=8, T=0.85` on all 53 imperfect val docs):**
   - **Greedy (Step-0):** `CompF1 = 0.9472`, `FldF1 = 0.9218 (P=93.2, R=91.2)`, `RelF1 = 0.9620 (EM=91.7%)`, `CatF1 = 0.9577 (EM=83.3%)`, `JSON = 98.3%`, `Schm = 93.3%`, `EM = 11.7%`.
   - **Best-of-8 (by `score_rollout` reward):** **`CompF1 = 0.9603 (+1.31 pp)`**, **`FldF1 = 0.9450 (+2.32 pp; P=94.6, R=94.4)`**, **`RelF1 = 0.9664 (EM=93.3%)`**, **`CatF1 = 0.9696 (+1.19 pp, EM=88.3%)`**, **`JSON = 100.0%`**, **`Schm = 95.0%`**, **`EM = 18.3%`**.
   - **`38 / 53` (`71.7%`)** imperfect validation docs had `Best-of-8 > Greedy`, and `Best-of-8 (reward)` matched `Best-of-8 (CompF1)` exactly (`0.9603`) while scoring higher `Schema` (`95.0%` vs `93.3%`), proving the reward function is aligned with evaluation.
2. **Experiment 2 — THE #1 STRATEGIC BLOCKER: Training-Pool Memorization (`13×` easier than validation; `0%` discovery on `mid` & `boundary` tiers!):**
   - SFT Ep 6 memorized `18,145` training docs (`97.2%` of `flow_inpaint`, `91.9%` of `synthetic`, `69.3%` of `real` had `0` wrong tokens). Even our active pool (`3,935` docs) had mean `wrong_toks = 0.42/doc` vs validation `5.45/doc` (**`13.0×` easier**) and `raw_ce = 0.0110` vs `0.0706` (**`6.4×` lower**).
   - Stratified live `G=8` probe (`n=48` train docs):
     - `hard_wrong_ge_1`: `Greedy==1.0` on `4/16`, **`11/13 (84.6%)` active groups had real discovery (`Greedy 0.9036 → Best-of-8 0.9874`)**.
     - `mid_nll_ge_05`: **`16/16 (100%)` had `Greedy==1.0000` → `0/15 (0.0%)` discovery, `15/15` pure sharpening!**
     - `boundary_nll_ge_03`: **`16/16 (100%)` had `Greedy==1.0000` → `0/16 (0.0%)` discovery, `16/16` pure sharpening!**
   - Consequently, **`~62%` of `v1`'s 250-step updates** came from already-perfect memorized docs where zero rollouts improved on Greedy.
3. **Experiment 2 — THE #1 ALGORITHMIC BUG: Massive Negative-Gradient Squeezing (`Mean sum(token_adv) = -101.67` / group; `32/44` negative!) & `20.2×` Span-vs-Global Scale Mismatch:**
   - **Unbounded syntax penalty tail (`grpo_rewards.py:549`):** `range(win_start, tok_count)` blasted `-0.90` onto ALL `300–1,000` trailing tokens after a JSON error instead of the configured `syntax_error_window_tokens = 16`.
   - **Uncentered span advantages:** Rare hallucinations & syntax breaks yielded `Mean sum(token_adv) = -101.67`, pushing down probability on plausible tokens without compensating positive mass — causing negative-gradient squeezing (`2027-13-23`, `UASU`, `9144X2.956X3.606`, `notifyParties` container leaks).
   - **Key-token misattribution (`grpo_rewards.py:451`):** Wrong values on present-in-GT keys penalized `(pair_start, pair_end)` (including `"addressLine":`), directly teaching the decoder to omit valid keys (`dFN=+4`, `-17` predicted fields).
   - **Unnormalized multi-token leaf spans:** 35-token `description`/`addressLine` leaves got `20–35×` more gradient than crisp 1-token `typeCategory`/`sizeCategory`/`sealNumbers` leaves and `20.2×` larger per-token scale than `global_term` (`0.3766` vs `0.0187`).
4. **Experiment 3 — Step-250 Encoder vs. Decoder Causal Ablation (`56`-core & All-60):**
   - `Step-250 DEC-only` slice preserved **`FldP` ↑ (`0.9343 → 0.9351`) AND `FldR` ↑ (`0.9313 → 0.9324`, zero recall drop!)** and `100.0%` JSON on the 56-core, whereas `Step-250 ENC-only` dropped `FldR` by `-1.07 pp` (`0.9206`) and broke JSON on `1/56` core docs (while lifting `RelF1` `0.9722 → 0.9767`). Joint `FULL` (`0.9602`) beat both isolated halves due to co-adaptation, confirming Decoder-only is the cleanest, zero-drift RL baseline.
5. **Additional Confirmed Bugs & Config Traps (ALL Code Bugs Now Fixed — `25/25` Unit Tests Green):**
   - **Unshuffled Efraimidis-Spirakis sampling (`grpo_trainer.py:312-335`):** Fixed with `rng.shuffle(selected)`.
   - **Impossible `tgt_len > rollout.max_new_tokens` training targets (`grpo_config.py`, `grpo_trainer.py`):** Added `exclude_targets_exceeding_rollout_budget: bool = True` (filters the `7/3,935` `1,801–3,222`-tok targets that hit Step 75–76 and caused global min reward `0.7308`).
   - **Hot effective step size (`lr=1.5e-5` × `rsLoRA 5.66×` × `prompts_per_step=4`) & zero cosine tail:** Added `optimization.min_lr_ratio` floor + exact pre-step LR logging; `v2` should run `lr=5e-6`, `prompts_per_step=8`, `alpha=16` (or `use_rslora=false`).
   - **Span-Dr.GRPO fixes (`grpo_rewards.py`, `json_span_attribution.py`, `grpo_config.py`):** Fixed key-token misattribution (value-only penalty on present-in-GT keys), bounded `syntax_error_window_tokens`, added `leaf_length_normalization: "sqrt"` and `zero_mean_group_span_advantages: True` (probe verified `|span|/|global|` `37× → 3.1×`, key penalty `-0.7602 → -0.0133`, effective L1 `36.5% global / 63.5% span`, zero group span mean).
6. **Controlled 2×2 Unseen-Data GPU Benchmark & Synthetic Pipeline Audit (`2026-12-05`, `rlvr-3arm-unseen-data-benchmark.json`, `621.4s`):**
   - **Arm 1 (`Unseen Flow/Inpaint Layouts` + `Seen SFT Donors`, `n=90` TF / `n=20` live `G=8`):** `Greedy CompF1 = 0.9990`, `Greedy==1.0: 18/20 (90.0%)`, `Best-8 = 0.9990 (+0.00 pp)`, **`Discovery = 0/20 (0.0% of all, 0.0% of active)`**, `wrong_toks = 0.16/doc`, `Fixed Credit Mean sum(adv) = -0.20`. **Proves SFT Ep 6 is layout-invariant on memorized content — re-inpainting seen donors yields zero RLVR discovery.**
   - **Arm 2 (`Unseen Native Synth Content` + `Existing 456 Templates`, `n=98` TF / `n=20` live `G=8`):** `Greedy CompF1 = 0.9748`, `Greedy==1.0: 9/20 (45.0%)`, `Best-8 = 0.9841 (+0.92 pp)`, `Discovery = 6/20 (30.0% of all, 40.0% of active)`, `Fixed Credit Mean sum(adv) = +0.73`. Native template audit flagged `18.4%` Egypt ACID `corridor_conflict` and `4.1%` stale `exporter_country_conflict` (vs `0.0%` on validation/Flow).
   - **Arm 3 (`Unseen Native Synth Content` + `Unseen Flow/Inpaint Layouts`, `n=55` TF / `n=20` live `G=8`):** **`Greedy CompF1 = 0.9420`** (matching real val `0.9472`), **`Best-8 = 0.9634 (+2.14 pp CompF1, +1.23 pp FieldF1)`**, **`Discovery = 7/20 (35.0% of unfiltered, 58.3% of active)`**, **`Gate-B = 100.0%` (`0` corridor/country/collision/grounding defects)**, `Fixed Credit Mean sum(adv) = +0.38`, `Span L1 = 54.5%`, `Median |span|/|global| = 1.9×`. Every single greedy error on Arm 3 is a genuine generalization error matching real validation (`name`/`addressLine` splits, multi-container `splitGoodsPlacement`/`netWeight`/`packageCategory`, character/digit copying, missed `masterBillOfLadingNumber`).
   - **Synthetic Pipeline Audit, Automated Trust Gate & Big-Carrier Recovery (`2026-12-05`):**
     - **Dead Loops / Unnecessary Complexity Removed:**
       - `campaign.correct_postal_all()` (`curated_campaign.py:2785`): **100% dead** (`0/758` corrections across all 19 `r32`+`r33` batches; only caused `27` `FileNotFoundError`s because `generate()` already runs inline `wording-validation-repair`). Omitted from `r34_unseen_donor_campaign.py`.
       - `sourceGroupAtomicity` (`independent_preparation.py:1218`): accounted for **`62.6%` (`213/340`)** of all prep attrition by discarding paid healthy slots when a sibling failed. Eliminated cleanly by planning `1` variant/source/wave across `K` seeded waves (`0` group-atomicity loss).
       - `output_retries=0` on `independent-package-choice` (`20`) and `independent-private-packing` (`2`): enabled `output_retries=1` in `independent_preparation.py`.
       - Relative `output` / `wording_directory` bug (`532` logged errors in `r32` batches 3–8): fixed via `(root / path).resolve()` in `paddle_campaign.py`.
       - Broken template overlay `doc_7f8fafe78ae25013` (caused `8/38 = 21%` of all `r32` wording rejects + `8` human-missed defects via forced `"MARITIMEPVT.LTD"` & Egyptian `"S.A.E."`): excluded in `r34_unseen_donor_campaign.py`.
       - Zero double-jitter handoff: added `disable_layout_jitter: bool = False` in `PaddleTemplateCatalog` (`paddle_templates.py`) and forwarded through `paddle_campaign.py`.
     - **Automated High-Confidence Trust Gate (`src/document_ocr/synthesis/trust_gate.py`):**
       - **`WordingTrustGate` (`N=450` historical `r32`+`r33` proposals):** `TP = 31/38 (81.6%)` recall on historical rejects, **`98.25%` Auto-Trust precision**, `18/412 (4.37%)` quarantined on accepts — of which `12/18` were real human-missed defects (`8` glued `MARITIMEPVT.LTD` + `4` broken emails), leaving a **`1.50%` (`6/400`)** true false-alarm rate; the `7` missed rejects were 1-letter foreign street typos (`JULLHO`, `CIDADADE`) or sub-city swaps with zero extraction-label corruption.
       - **`LabelTruthGuard` (`N=825` `r31` docs, `N=60` `r34` val, `N=500` `r34` synth):** Caught `8/11` real `r31` label-truth bugs (`0.88%` quarantine on accepts; the other `~20/31` `r31` holds were cosmetic world-realism nitpicks with zero label corruption). On R34: **`60/60 (100.0%) AUTO_TRUST` on validation**, **`492/500 (98.4%) AUTO_TRUST`** on `synthetic-train.jsonl` (`7` quarantined, `1` real `stripped_port_suffix` bug caught).
       - **Unified R34 Parity Projection (`Pass A1 + Pass A2 + Pass A3 + R34`):** Verified **`25/25 (100.0%)` exact bit-for-bit target parity** against `data/curated/mpci-bl-r34-paddle-centroids-v1/synthetic-train.jsonl`.
     - **Major Carrier & Big-Shipper Recovery (`zone_mix.py`, `quadrant_mix.py`, `hybrid_pool.py`, `realizer.py`):**
       - Fixed `find_clean_seam` (`_MOVEMENT_TYPE_CAP_RE` exclusion, Pass-2 repeated-needle tolerance when already grounded above `cargo_start_y`, `max_seam_y_frac: 0.52 → 0.60`), plus `HybridTemplatePool.sample_batch()` upper-eligibility pre-filtering and `realizer.py` carrier-tier alignment + tempered inverse-sqrt carrier weighting (with `NON_MAJOR_FWD` tempered gently as distinct boutique forwarders).
       - **Measured recovery on `real-train.jsonl` (`600` docs):** `seam_ok` rose to **`572/600 (95.3%)`** (`ONE: 0/26 → 25/26`, `YANG_MING: 2/22 → 21/22`, `TARROS: 0/6 → 5/6`, `HAPAG_LLOYD: 7/11 → 10/11`, `COSCO: 12/16 → 15/16`, `CMA_CGM: 61/74 → 71/74`, `NON_MAJOR_FWD: 109/141 → 133/141`).
       - **Measured recovery on `HybridTemplatePool` (`457` synth templates):** **`363 → 439 / 457 (+76 templates!)`** (`ONE: 0→20`, `YANG_MING: 11→17`, `TARROS: 0→4`, `COSCO: 6→10`, `HAPAG_LLOYD: 8→11`, `CMA_CGM: 43→52`, `NON_MAJOR_FWD: 61→74`).
       - **Measured live Flow/Inpaint probe (`150` realized docs):** **`Gate-B = 100.0%` (`0` violations)**; `MAERSK + MSC` share dropped from **`52.6% → 18.6%` (`15.3% + 3.3%`)**, `NON_MAJOR_FWD` rose **`4.6% → 14.0%`** (total forwarders `~35–40%`), `YANG_MING` `6.7%`, `CMA_CGM` `5.3%`, `ONE` **`0.0% → 4.7%`**, `TURKON` `8.0%`, `EMIRATES` `5.3%`, `GRIMALDI` `4.7%`.

---

## 9. Open Engineering Backlog & Next Steps

- [x] **Step 1 (Proposal A polish, hardening & rebuild):** Applied `min_x_scale: 0.78 → 0.85`, rewrite neighbor-collision guard, 100% synthetic-only donor & distractor pools, surviving-zone R34 reconcilers, `has_amputated_party_details` + `masterBillOfLadingNumber` grounding, `max_legal_distractors = 1` + `max_total_chars = 33_000` + `MAX_SOURCE_TOKENS = 7_500`, global SHA-256 dedup, and dynamic sharded LPT build (`47/47` pytest green); rebuilt `flow-inpaint-train.jsonl` (`6,493` docs, `5,204` layouts), synced `manifest.json`/`dataset-view.json`/YAML, and visually inspected rendered PNG spot-checks.
- [x] **Step 2 (Tier A + Tier B Gate M1/M2 pre-training validation):** **ALL GATES PASSED** (Gates 0/B/1/A/C + Gate M1 frozen R33-BEST NLL `p50=0.04556` / `max=0.16872` in `13.1s` + Gate M2 20-step `fp32` Spatial-2D `640/64/32` with `0` frozen tensors at `5.37 GB` peak VRAM). Report saved to `artifacts/kie-training/r34-pretrain-gpu-gates-report.json`.
- [x] **Step 3 (R34-v2 SFT 12-Epoch Run & GRPO Readiness Probe):** Completed full 12-epoch SFT (`r34-r64-local-e12-spatial2d-flow-inpaint-ipf12000-v2`), verified causal 2D box sensitivity (`+112.8%` vs permuted, `100%` win rate), achieved new all-time best `CompF1 = 0.9471` / `RelF1 = 0.9620` / `RelEM = 91.67%` / `EOS = 100%` at `checkpoint-1500` (Ep 6), and completed full 4-checkpoint sharpness/entropy/Pass@4 GRPO readiness probe.
- [x] **Step 4a (R34 Span-Dr.GRPO RLVR v1 — Optimizations, Difficulty Screening & 250-Step Run):** Hardened `grpo_loss.py` / `grpo_trainer.py` (vocab-chunked log-probs, batched rollouts, zero-drift snapshot merge, repetition-loop stopping, bucketed eval, live terminal ETA logs), built `difficulty-manifest-r34-ep6.json`, completed `r34-dr-grpo-span-rlvr-v1` (`3.60h`, `79.1%` active yield), and finished full forensic diagnosis (see §8).
- [x] **Step 4b (Synthesis Pipeline Audit, Automated Trust Gate & Big-Carrier Recovery):** Audited all historical `r31`/`r32`/`r33` synthesis failures & dead loops, implemented `trust_gate.py` (`WordingTrustGate` + `LabelTruthGuard` + unified `Pass A1+A2+A3+R34` parity with `25/25 = 100%` bit-for-bit verification), built streamlined `scripts/synthesis/r34_unseen_donor_campaign.py`, recovered `+76` major/regional carrier templates (`ONE`, `YANG_MING`, `TARROS`, `COSCO`, `HAPAG_LLOYD`, `CMA_CGM`, `NON_MAJOR_FWD`) with `100.0%` Gate-B purity, and verified `65/65` Windows pytest green.
- [x] **Step 4c (Unseen R34 Donor Synthesis + Carrier-Balanced Flow/Inpaint RLVR Pool + GRPO v2 Prep):** Completed `50`-donor pilot (`\$0.084`, caught `seed=2026120500` historical collision and added fail-closed seed guard) + `3` full unseen waves (`wave-1..3`, `1,365` slots, `36 min`, `~\$1.84` total) → exported **`1,217 / 1,258 (96.7%) AUTO_TRUST`** unseen unjittered R34 donors (`r34-unseen-donors-v1.jsonl`); realized **`2,425`** carrier-balanced unseen Flow/Inpaint/FlowEdit docs (`flow-inpaint-rlvr-unseen-v2.jsonl`, `2,012` layouts, **`100.0%` Gate-B**, `97.8%` novel, `max_tgt_len = 1,481 <= 1,800`); screened all `2,425` docs on RTX 4090 → **`1,312 (54.1%)`** active `wrong_toks >= 1` (`19.3×` SFT `flow_inpaint`'s `2.8%`; live 24-doc `G=8` probe: **`Greedy CompF1 = 0.9472`**, **`Best-of-8 = 0.9921 (+4.49 pp)`**, **`22/24 (91.7%)` active variance**, **`40.9%` active discovery**, **`Fixed Credit Mean sum(adv) = -0.18`** vs `v1` `-101.67`). Validated ready-to-run config `configs/training/deployment/r34_dr_grpo_span_rlvr_v2_unseen_local.yaml`.
- [ ] **Step 4d (Run `r34-dr-grpo-span-rlvr-v2-unseen`):** Ready for user execution on RTX 4090 (`200` steps, `prompts_per_step=8`, decoder-only RL LoRA `r=32, alpha=32, use_rslora=false`, `lr=8e-6`, `min_lr_ratio=0.15`, fixed zero-mean sqrt-normalized span credit).
- [ ] **Step 5 (Serving & Inference parity):** Wire `spatial-encoder/` sidecar loading into `src/document_ocr/training/t5gemma2_inference.py` for standalone merged-model inference.
- [ ] **Step 6 (R35 All-Synthetic Track — Proposal C):** Design and prototype Flow-guided HTML/CSS carrier renderers → PDF → real PaddleOCRv6 pipeline to supersede legacy templates completely.
