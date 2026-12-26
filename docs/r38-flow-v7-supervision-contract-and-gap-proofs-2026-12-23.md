# R38 · Unified `FlowV7DiT` Supervision Contract, Empirically Proved Gap Resolutions & Handoff Index

**Date:** 2026-12-23  
**Audience:** Dataset Processing Agent (gold supervision extraction over the selected ~2,200 ocean B/L corpus) & Synthesis Engineering (`Unified FlowV7DiT` training & `vector_pdf` rendering).  
**Architectural Alignment:** Unifies our architecture specification ([r38-extraction-renderer-clerk-and-flow-v7-spec-2026-12-23.md](r38-extraction-renderer-clerk-and-flow-v7-spec-2026-12-23.md)) with the dataset readiness audit ([r37-v7-supervision-readiness-2026-12-23.md](r37-v7-supervision-readiness-2026-12-23.md)) and locks in **empirically probed, tool-verified resolutions** for every supervision gap — zero weak assumptions, zero silent fallbacks.

---

## 1. Master Reference & Evidence Index (Where to Verify Every Claim & Tool)

### 1.1 Repository Specifications, Audits & Production Packages
- **Unified Synthesis Spec (Steps 1–3 & Flow v7):** [docs/r38-extraction-renderer-clerk-and-flow-v7-spec-2026-12-23.md](r38-extraction-renderer-clerk-and-flow-v7-spec-2026-12-23.md)
- **Dataset Readiness & Audit Report (Source Selection, R30 Span Recovery, 4,508 Primary PDF Split, Native Indexing, Review Policy):** [docs/r37-v7-supervision-readiness-2026-12-23.md](r37-v7-supervision-readiness-2026-12-23.md)
- **Source Selection & Split Isolation Rules:** [docs/r37-generator-source-selection-2026-12-22.md](r37-generator-source-selection-2026-12-22.md)
- **Historical Data Audit & Rebuild Plan:** [docs/r37-v62-training-data-audit-and-rebuild-2026-12-22.md](r37-v62-training-data-audit-and-rebuild-2026-12-22.md)
- **Canonical Direct Vector PDF Renderer & Calibrated Scan Profiles (`5/5` tests passing):** [src/document_ocr/synthesis/vector_pdf/__init__.py](../src/document_ocr/synthesis/vector_pdf/__init__.py) and [tests/test_vector_pdf_renderer.py](../tests/test_vector_pdf_renderer.py)

### 1.2 Verified Empirical Benchmark Artifacts (`artifacts/`)
- **24-Page Balanced (`10` Good) + Adversarial (`14` Hard) Benchmark Panel:** [artifacts/step1-layout-tools-bench-24/panel_24_manifest.json](../artifacts/step1-layout-tools-bench-24/panel_24_manifest.json)
- **DeepSeek V4.1 Flash 1214 24-Page Baseline (`effort=high`, `\$3.02/1k`):** [artifacts/step1-layout-tools-bench-24/vlm_deepseek_v41_flash_1214/deepseek_v41_bench_report.json](../artifacts/step1-layout-tools-bench-24/vlm_deepseek_v41_flash_1214/deepseek_v41_bench_report.json)
- **DeepSeek V4.1 Flash 1214 Atomic Sub-Cell Probe (`effort=xhigh`, 6 hardest pages):** [artifacts/step1-layout-tools-bench-24/vlm_deepseek_v41_v2_atomic/atomic_probe_report.json](../artifacts/step1-layout-tools-bench-24/vlm_deepseek_v41_v2_atomic/atomic_probe_report.json)
- **Gap 4 Proof — Dual-Signal Zero-Crop Reversible Deskew & Curvature Bow (`24/24` pages):** [artifacts/step1-gap-probes/gap4_deskew/gap4_deskew_audit.json](../artifacts/step1-gap-probes/gap4_deskew/gap4_deskew_audit.json)
- **Gaps 1, 2, 4 & 5 Proof — Strict `json_schema` Closed Canonical Enum + Lossless Native Indices + Table Columns + Mixed Splits (`12/12` stress pages):** [artifacts/step1-gap-probes/gaps125_canonical_vlm/gaps125_canonical_report.json](../artifacts/step1-gap-probes/gaps125_canonical_vlm/gaps125_canonical_report.json)
- **Gaps 2 & 3 Proof — Text-Immune CIELAB Directional Line Maps + Border Weights + Fill Tint + Internal Column Dividers + Shared-Wall Snapping (`12/12` pages + visual overlays):** [artifacts/step1-gap-probes/gaps23_pixel_verified/gaps23_pixel_verified_report.json](../artifacts/step1-gap-probes/gaps23_pixel_verified/gaps23_pixel_verified_report.json) and [overlays/](../artifacts/step1-gap-probes/gaps23_pixel_verified/overlays/)
- **Gap 3 Digital-PDF Vector & Font Audit (`pypdf` CTM pitfall vs `pypdfium2` native C-API):** [artifacts/step1-gap-probes/gap3_pdf_vectors_probe.json](../artifacts/step1-gap-probes/gap3_pdf_vectors_probe.json)
- **Gap 2 Per-Column Header-Tick vs Body-Divider Proof (`12/12` pages — Full-Ruled, Header-Ticks-Only, Un-Ruled Semantic Columns, and 0-Col `[UNUSED]`):** [artifacts/step1-gap-probes/gap2_per_column_dividers_proof.json](../artifacts/step1-gap-probes/gap2_per_column_dividers_proof.json)
- **Step 3 Corpus Clerk Dissection (`N=280` + 12 VLM) & 10-Doc Live Post-OCR Prototype (`99.01%` `300/303` Post-OCR survival):** [artifacts/step3-clerk-dissection/step3_clerk_dissection_report.json](../artifacts/step3-clerk-dissection/step3_clerk_dissection_report.json) and [artifacts/r38-10doc-live-prototype/prototype_10doc_post_ocr_eval.json](../artifacts/r38-10doc-live-prototype/prototype_10doc_post_ocr_eval.json)

### 1.3 Verified Local Environments & Tooling Stack
- **VLM Extractor & Adjudicator:** `deepseek/deepseek-v4.1-flash-1214` via OpenRouter (`reasoning: {"effort": "xhigh"}`, **`max_tokens >= 28000`**, **`response_format: {"type": "json_schema", "json_schema": {..., "strict": true}}`** — empirically verified `200 OK` and `0` out-of-enum errors!).
- **Digital PDF Native Vectors & Fonts (`~44%` of corpus):** `pypdfium2` native C-API (`environments/paddle-ocr/.venv/bin/python`) using `FPDFPage_GetObject`, `FPDFPageObj_GetMatrix`, `FPDFPageObj_GetStrokeWidth * CTM_scale`, recursive `FPDF_PAGEOBJ_FORM` traversal, and `FPDFTextObj_GetFont` (`0.03s/page`). **Do NOT use naive top-level `pypdf` content-stream `w` parsing** — our probe proved it misses Form XObjects (`0` rules found on XObject forms) and ignores CTM scaling (reporting fake `20.0pt` stroke widths instead of `0.50–1.00pt`).
- **GPU Ruled-Cell Wall Snapper & OCR (`RTX 4090`):** `environments/paddle-ocr/.venv/bin/python` — `RT-DETR-L_wired_table_cell_det` (`97.8%` good / `99.1%` hard strict-inside, `~0.2s/page`, free) and `PP-OCRv6_medium_det` + `PP-OCRv6_medium_rec`. **Do NOT use `UVDoc` blindly** (crops `~1%` of top/left margins) and **do NOT use `RT-DETR_wireless`** (merges side-by-side horizontal-only columns).
- **Universal Visual Geometry / Pixel Engine (`100%` of pages — digital, scanned, cyan/security paper, images):** OpenCV (`cv2`) + NumPy (`0.35s/pg` deskew + `0.48s/pg` CIELAB line-map verifier, `\$0`).

---

## 2. Empirical Proof of All 5 Supervision Gap Resolutions

Every single gap below was probed on a **12-page Balanced (`4` Good) + Hardest Adversarial (`8` Hard) stress slice** (`G01, G03, G05, G10, H01, H02, H04, H05, H06, H09, H10, H13`), plus all **24 pages** for Gap 4 deskew and **8 real digital PDFs** for Gap 3 native PDFium vectors.

| Gap & Original Failure Mode | Proven Tool-Backed Resolution | Measured Before → After Proof | Pitfalls Explicitly Eliminated |
|---|---|---|---|
| **Gap 1: `148` uncontrolled `semantic_role` strings on 24 pages** (free-text synonyms breaking discrete CTMC Flow) | **Strict `json_schema` (`strict: true`)** on `deepseek/deepseek-v4.1-flash-1214` (`effort=xhigh`, `max_tokens=28000`) enforcing a **closed 50-role canonical enum + 11-kind enum** + loud schema validator & retry | `148` raw synonyms → **`0` out-of-enum errors (`12/12` pages, `314/314` regions, `11/12` on attempt 1)**; `0` core fields leaked into `other_*`; cost **`\$3.61 / 1k pages`** | No post-hoc regex synonym hacks; hard retry if `reasoning_tokens == 0` or `content is None` |
| **Gap 2: Missing internal vertical column tracks inside `cargo_header`, `container_header`, and `freight_charges`** | DeepSeek emits `table_column_headers: [[native_line_ids], ...]` (grouping stacked headers, excluding banner titles) → Pixel Engine scans the **entire inter-column interval `[span_i.x2, span_{i+1}.x1]`** on text-immune `v_bin` in both header & body | **`G01` Freight: `5/5` dividers (`body_ruled=True`)**; **`H05` Maersk Security Freight: `5/5`**; **`H04` Faint HMM Freight: `4/4`**; **`G03` Dense Cargo: `5/5`**; **`G05` DSV & `H09` Transmar: `0` fake dividers** (`5` cargo + `7` container cols clean!) | Fixed naive midpoint search bug (wide left-aligned columns like `"Freight & Charges \| Rate"` place the physical rule immediately left of `"Rate"`, not at column midpoint!) |
| **Gap 3: Boolean-only borders, missing stroke weights, fills, rotated sidebars, aspect ratios & fonts** | **Text-immune directional CIELAB line maps** (local `±9px` orthogonal Lab contrast `dE > 5.5`, anti-thick-blob filter `<= 9px`, directional morphological opening `>= 36px H / 26px V`) + **neighbor-bounded outward raycast** (when VLM drew tight to text on ruled walls) + CIELAB relative fill tint (`ΔE > 7.0` vs paper) + VLM `orientation` + `pypdfium2` native C-API for digital PDFs | **`0` false walls on `G10` (`24/24` none) & `H10` (`68/68` none)**, `31/32` none on `H13`; recovered `59` ultra-faint grey walls on `H04` HMM (`T->N` `71 → 12`) & `34` on `G01` (`39 → 5`); classified `hairline / thin / medium` accurately (`H02` heavy borders → `71 medium`); `pypdfium2` recovered exact `0.50–1.00pt` strokes & XObjects in `0.03s/pg` | Eliminated v1 pixel bug where `"======"` and text lines caused `23` fake walls on `H13` & `9` on `G10`; eliminated `pypdf` fake `20pt` CTM stroke bug; cyan/blue security paper (`H05`, `H06`) handled cleanly via relative Lab contrast |
| **Gap 4: Tilted scans (`0.5°–2.6°`) drift horizontal walls & spill `43` OCR boxes on `H01` + `H04`** | **Dual-Signal Robust Skew Estimator** (LSD near-H/V segments `\|θ\| <= 6°` cross-checked with 3-strip projection-profile Radon in `±5°`, 100% watermark-immune) + **Zero-Crop Reversible Affine Deskew** (`expand=True`, paper-p80 border fill, stored `(M_fwd, M_inv)`) + curvature bow audit + shared-wall snapping | **24/24 pages accurate:** digital `0.00°–0.04°`; tilted `H01` `+2.66° → +0.01°`, `H02` `-2.43° → -0.01°`, `H04` `-0.62° → -0.01°`, `G10` `-0.40° → 0.00°`, `H12` `+2.54° → 0.00°`; **`0.0%` margin crop** (full left sidebar preserved on `H01`); round-trip error **`< 0.00001 px`**; `H01+H04` spilled boxes plunged **`43 → 14` (`-67%`)**; shared-wall gap snapped to **`0.0000`** on all 12 pages! | Eliminated `UVDoc`'s `1%` margin crop defect; 3-strip Radon prevents cross-column baseline aliasing on dense legal pages; preserves PDF `/Rotate` metadata separately from optical `skew_deg` |
| **Gap 5: Lossless native indexing, mixed-line character splits & one-pass Clerk future-proofing** | Pass **exact native OCR index `native_idx`** (never re-enumerate after skipping blank OCR boxes) + **full untruncated text** + explicit `mixed_line_splits: [{line_id, static_text, clerk_text}]` + `cargo_logical_records` | **`100.0%` (`12/12`) lossless native exact-once partition**; **`21/21` (`100.0%`) `mixed_line_splits` verified as exact substrings** (`15/15` on `H13`, `2/2` on `H05`, `1/1` on `G01/G05/H04/H09`) | Permanently resolves the `18,844` shifted indices & `19,669` truncated lines flagged in [r37-v7-supervision-readiness-2026-12-23.md](r37-v7-supervision-readiness-2026-12-23.md#L140) |

> [!TIP]
> **Residual Edge Polish for Production Extractor:** On `H01` (`post_full = 85.3%`, `11` remaining slight OCR spills on tight caption-only cells), combining our CIELAB raycast with local GPU **`RT-DETR-L_wired_table_cell_det`** cell proposals (on wired scans) and **`pypdfium2`** native vector lines (on digital PDFs) snaps those remaining caption-cell edges and also recovers **uncaptioned 0-line empty drawn boxes** that have zero OCR text inside them.

---

## 3. Canonical Supervision Contract (Produced Once Per Document Over the ~2,200 Gold Corpus)

### 3.1 Document-Level Fields
- `pdf_id`, `source_sha256`, `split_group_id` (leak-free family/shipment split), `review_status` (`auto_verified | agent_reviewed | quarantined_non_bl`),
- `doc_type` (`MBL | HBL | SWB | MTD`), `carrier_tier` (`large_carrier | nvocc_forwarder | boutique_charter`),
- `n_pages`, `page_role_sequence` (`list[page_role]`), `capture_profile` (`digital | clean_scan | tilted_scan | photocopy | security_bg`),
- `gold_r35_target` (version-matched to native raw OCR — NEVER cross-joined from anonymized R34 targets without R30 span verification per [r37-v7-supervision-readiness-2026-12-23.md](r37-v7-supervision-readiness-2026-12-23.md#L28)),
- `clerk_style_fingerprint` (stored for Clerk later; unresolved fields explicitly marked `null` with loss mask, never defaulted).

### 3.2 Page-Level Fields (`page_index = 0 .. N-1`)
- **Identity & Transforms:** `page_index`, `width_raw`, `height_raw`, `aspect_ratio` (`width / height`), `pdf_rotate_meta` (`0|90|180|270`), `optical_skew_deg`, `bow_curvature_norm`, `deskew_applied`, `deskew_M_fwd` (`2×3`), `deskew_M_inv` (`2×3`), `deskew_wh`.
- **Flow v7 Page Controls & Global Targets:**
  - `page_role`: `cover_bl | continuation_rider | hybrid_rider | legal_terms`
  - `form_style`: `full_ruled | semi_ruled_horiz | borderless_overlay`
  - `outer_margins_norm`: `[m_l, m_t, m_r, m_b]` in canonical upright `[0, 1]`
  - `base_font_family`: `Helvetica | Times-Roman | Courier` (from `pypdfium2` on digital PDFs; visual serif/mono classifier or `unknown` masked on scans)
  - `default_border_weight`: `none | hairline | thin | medium`
  - `has_freight_table`: `bool`
  - **Table Column Specifications (`cargo_columns`, `container_columns`, `freight_columns` — each a list of `0..7` per-column objects; empty `[]` when no table/headers exist!):**
    - Each column `k ∈ {0..K-1}` explicitly records:
      - `x_start`: `float` in `[0, 1]` (semantic column start, snapped to physical divider when drawn),
      - `hdr_left_divider`: `none | hairline | thin | medium | dashed` (verified independently inside the column-header text-free gap — `none` for `k=0` whose left edge is the region's `borders.left`!),
      - `body_left_divider`: `none | hairline | thin | medium | dashed` (verified independently inside the table body region below!).
    - **Why per-column `(hdr_left_divider, body_left_divider)` replaces a single boolean `cols_ruled_v`:** Cleanly distinguishes all 5 real-world cases with zero assumptions: (1) full-height ruled (`G01`/`H05`/`H04` Freight: `hdr=thin, body=thin`), (2) **header vertical ticks ONLY with open un-ruled body** (`H04` HMM Cargo `4/4 hdr / 0/4 body`; `H06` FIATA Cargo `3/3 hdr / 0/3 body`), (3) partial column dividers, (4) **un-ruled semantic columns with `0` drawn dividers** (`G05` DSV `5`-col cargo & `7`-col container, `H09` Transmar, `H02` Viya, `H10` Castellón: `hdr=none, body=none`), and (5) **no column headers / no table / 1-col remarks box** (`G10` Legal, `H13` Arkas: `[]`; `G05` DSV Freight: `K=1` with `none/none`).
- **Immutable Native OCR & Audit:** `ocr_lines[]` (full lossless native `native_idx`, raw Unicode `text`, `box_raw`, `box_deskewed`, `conf`, preserving blank indices cleanly) and `cargo_logical_records[]`.

### 3.3 Region-Level Fields (`regions[]`, Ordered Canonically Top-to-Bottom, Left-to-Right; `M_max = 52`)
- `id` (`R01..R{M}`), `region_kind` (11-class closed enum), `semantic_role` (**50-class closed canonical enum** below), `orientation` (`horizontal | rotated_ccw_90`),
- `box_norm_raw_vlm` (`[x1, y1, x2, y2]` in deskewed image space),
- `box_norm_canonical` (`[x1, y1, x2, y2]` — deskewed + CIELAB/PDFium/RT-DETR snapped + shared-wall snapped to `0.0000` gap; **ground truth for `Unified FlowV7DiT`**!),
- `borders`: `{top, right, bottom, left}` each `∈ {none, hairline, thin, medium, dashed}` (physically verified — NEVER unverified VLM booleans!),
- `fill_style`: `none | light_tint | shaded_header` (relative CIELAB / PDFium fill),
- `static_chrome_kind`: `none | caption_only | brand_chrome | cargo_col_hdrs | freight_col_hdrs | legal_prose | rotated_legal | form_code_stamp`,
- `caption_placement`: `none | top_left | inline_left | top_center | full_cell_prose | rotated_sidebar`,
- `caption_h_norm`: `float` (median static line height / page `H`, `0.0` if uncaptioned),
- `n_static_lines_bucket`: `0 | 1 | 2 | 3_5 | 6_15 | 16_plus`,
- `table_column_headers`: `list[list[int]]` (native OCR line IDs grouped per column on `cargo_header`, `container_header`, `freight_charges`),
- **Lossless Native Ownership (Stored for Clerk & Anonymized Caption Bank):** `static_line_ids`, `clerk_line_ids`, `mixed_line_ids`, `mixed_line_splits` (`[{line_id, static_text, clerk_text, static_span, clerk_span}]`), `sanitized_static_texts`, `ownership_confidence_mask` (explicit `unresolved` flag when stationery vs. entry cannot be certified — NEVER silently defaulted to `static`!).

### 3.4 Closed Canonical 50-Role `semantic_role` Enum (`+ [EMPTY]` Padding Token for `Unified FlowV7DiT`)
*(Updated from 49 → **50** after our 12-page probe caught `carrier_receipt` on Maersk `G01` & Hapag `H01`! `S` = singleton-guarded during CTMC sampling; `M` = repeatable.)*
- **Header & Brand (4):** `brand_logo` (S), `document_title` (S), `carrier_header_info` (M), `page_number` (S)
- **Parties (6):** `shipper` (S), `consignee` (S), `notify` (S), `also_notify` (S), `forwarding_agent` (S), `delivery_agent` (S)
- **References (7):** `bl_number` (S), `booking_ref` (S), `scac_code` (S), `export_refs` (S), `service_contract` (S), `consignee_ref` (S), `other_ref_box` (M)
- **Routing & Transport (10):** `pre_carriage` (S), `place_receipt` (S), `vessel_voyage` (S), `vessel_only` (S), `voyage_only` (S), `port_loading` (S), `port_discharge` (S), `place_delivery` (S), `final_dest` (S), `other_route_box` (M)
- **Cargo & Container Zone (6):** `cargo_header` (S), `cargo_canvas` (S), `container_header` (S), `container_schedule_band` (S), `total_pkgs_or_ctrs_words` (S), **`carrier_receipt`** (S)
- **Freight & Valuation (5):** `freight_charges` (S), `freight_totals` (S), `freight_payable` (S), `declared_value` (S), `movement_or_service_type` (S)
- **Execution & Signatures (6):** `issue_place_date` (S), `place_of_issue` (S), `date_of_issue` (S), `sob_stamp` (S), `num_originals` (S), `signature` (S)
- **Legal, Stamps & Chrome (6):** `legal_prose` (M), `legal_col_1` (S), `legal_col_2` (S), `legal_col_3` (S), `margin_sidebar` (M), `other_static_box` (M)

---

## 4. `Unified FlowV7DiT` Model I/O & 5-Gate Readiness Bar

### 4.1 Model Conditioning Inputs (ZERO Geographic Corridor Conditioning!)
- `page_role` (`4`), `form_style` (`3`), `carrier_tier` (`3`), `doc_type` (`4`), `has_freight_table` (`2`, with CFG dropout), `prev_page_style_ctx` (`float[16]` + `has_prev`, coupling Page 1+ Riders/Legal Backs to Page 0's margins, font, border weight & cargo column tracks), plus optional inference `partial_mask` for native **Zone Inpainting** and **FlowEdit**.

### 4.2 Joint Model Outputs (1 `[PAGE]` Token + `M_max = 52` Region Slots + `3 × 7` Explicit Table-Column Slots)
- **`[PAGE]` token:** `5`-D continuous (`aspect_ratio`, `outer_margins[4]`) + `2` discrete CTMC heads (`base_font_family`, `default_border_weight`).
- **Explicit Table-Column Slots (`3` tables: `cargo`, `container`, `freight` × `K_max = 7` column slots each = `21` tiny slots):**
  - Each column slot `(table, k)` has:
    - **Continuous `1`-D via OT-CFM:** `x_start` in `[0, 1]` — **strictly loss-masked whenever `hdr_left_divider == [UNUSED]`** (NEVER zero-padded to `0.0` in continuous loss!).
    - **Discrete `2` CTMC heads:** `hdr_left_divider` (`6`-way: `[UNUSED], none, hairline, thin, medium, dashed`) and `body_left_divider` (`6`-way: `[UNUSED], none, hairline, thin, medium, dashed`; forced `[UNUSED]` iff `hdr_left_divider == [UNUSED]`).
  - **Renderer behavior (100% explicit, zero hidden heuristics):**
    - `[UNUSED]` slots are dropped (`K = 0` when all 7 are `[UNUSED]` → no headers, no dividers).
    - Active column `k >= 1` draws a header vertical tick **iff** `hdr_left_divider != none` and a full body vertical rule **iff** `body_left_divider != none`.
    - Active columns with `hdr_left_divider == none` and `body_left_divider == none` draw **zero vertical lines** while still placing column headers at exact `x_start[k]` and passing clean column tracks downstream to Clerk.
- **Each of `52` Region slots:** `5`-D continuous via OT-CFM (`x1, y1, x2, y2, caption_h_norm`, loss-masked on `[EMPTY]` slots) + `11` discrete CTMC heads (`semantic_role` 51-way incl. `[EMPTY]`, `region_kind` 11-way, `borders` 4×5-way, `fill_style` 3-way, `orientation` 2-way, `static_chrome_kind` 8-way, `caption_placement` 6-way, `n_static_lines_bucket` 6-way).
- **Backup architecture:** Factored Two-Stage (`Stage 1A AR Set Blueprint → Stage 1B Continuous Flow DiT`) consumes the **exact same supervision schema** if an A/B comparison is ever needed.

### 4.3 Mandatory Stage-2 Hygiene Gates (Zero Silent Poisoning Into Training)
Route any page to the Review Queue (explicit `review_reason`, NEVER silently promoted!) if ANY invariant fails:
1. Out-of-enum `region_kind` / `semantic_role`, `coverage < 100%` of non-blank native indices, `duplicates > 0`, `reasoning_tokens == 0`, or missing `mixed_line_splits`.
2. Non-sidebar region overlap (`IoU / min_area > 0.05`) or `post_snap_full_in_pct < 92%` (flags severe local distortion/mis-registration).
3. `bow_curvature_norm > 0.005` or LSD-vs-Radon skew disagreement `> 0.50°` (flags warped/curved scan needing non-rigid review).
4. `page_index == 0` tagged as `continuation_rider` or `legal_terms` (catches mis-staged pages like `Arkas`), or non-ocean transport cues (`Truck No / Trailer No / AWB`).
5. Contradiction between VLM static-vs-clerk tagging and version-verified R30/Gold R35 span ownership (explicitly masked with `ownership_confidence_mask`, never defaulted to static!).

### 4.4 5-Gate Proof Bar for `Unified FlowV7DiT` (Must Pass BEFORE Moving to Clerk!)
1. **Structural & Geometric Validity (`≥ 99%`):** `0` non-sidebar overlaps (`IoU > 0.01`), `0` out-of-bounds boxes, `0%` duplicate singleton roles, `100%` core cover roles present, coherent `Page 0 → Page 2` margin/style transfer.
2. **Style-Control Obedience:** `< 0.003` shared-wall gap on `full_ruled`, `~0` fake vertical walls on `semi_ruled_horiz`, `0` drawn borders on `borderless_overlay`, clean `2–3` columns on `legal_terms`.
3. **Blank-Form Distributional Realism (`AUC ≤ 0.65`):** Held-out identity-grouped discriminator (with exact-copy `0.50` control!) on structural layout features cannot distinguish Flow v7 BlankForms from held-out Real BlankForms.
4. **Donor-Free Anti-Memorization Check:** Nearest-neighbor Hungarian Box-IoU against every training form proves genuine structural recombination (zero template copying).
5. **Visual Proof Gallery:** Render 20 fresh multi-page `FlowV7DiT` BlankForms through `vector_pdf` (with clean anonymized synthetic captions/rules) and verify visually before moving on to Clerk.
