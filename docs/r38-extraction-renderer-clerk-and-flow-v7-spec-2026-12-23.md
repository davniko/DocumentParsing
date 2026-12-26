# R38 · First-Principles Synthesis Architecture, Extraction Protocol & Empirical Proofs (Steps 1–3)

**Date:** 2026-12-23  
**Canonical Supervision Contract & Gap-Resolution Proofs (Dataset Handoff):** See **[r38-flow-v7-supervision-contract-and-gap-proofs-2026-12-23.md](r38-flow-v7-supervision-contract-and-gap-proofs-2026-12-23.md)** for the complete empirically probed resolutions to all 5 Step-1 gaps (strict `json_schema` 50-role enum, text-immune CIELAB line maps + `pypdfium2` native vectors, zero-crop dual-signal deskew, lossless native OCR indices & `mixed_line_splits`) and the full reference index aligned with [r37-v7-supervision-readiness-2026-12-23.md](r37-v7-supervision-readiness-2026-12-23.md).  
**Scope:** Complete empirical record and canonical architectural specification covering:
1. **Step 1:** 24-page Balanced + Adversarial Layout Extraction Benchmark and Staged Extraction Protocol for the upgraded ~2,200-doc Gold Corpus.
2. **Step 2:** 75-doc Isolated Renderer Fidelity Proof and canonical **Direct Vector PDF Renderer** implementation ([vector_pdf](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/vector_pdf/__init__.py)).
3. **Step 3:** Corpus-Wide (`N = 280` gold real B/Ls) + Deep VLM-Parsed (`12` diverse B/Ls) Clerk Dissection and Factored Clerking Architecture.
4. **Flow v7 Vision:** First-principles definition of what our donor-free layout Flow model outputs, how it differs from v6 guillotine trees, and the exact per-document / per-page extraction contract required from the upgraded ~2,200 gold dataset.

---

## 1. Step 1 · Adversarial + Good Layout Extraction Benchmark & ~2,200-Doc Extraction Protocol

### 1.1 Benchmark Panel (24 Real B/L Pages: 10 Good + 14 Hard Adversarial)
Full manifest: [panel_24_manifest.json](file:///d:/Projects/DocumentParsing/artifacts/step1-layout-tools-bench-24/panel_24_manifest.json).
- **Good / Typical (`10` pages):** 6 clean digital ruled/semi-ruled B/Ls (Maersk, DSV horizontal-only, dense 47-cell), 2 clean flat scanned ruled B/Ls, 1 clean digital CMA CGM Sheet 2/3 hybrid continuation + clauses page, and 1 clean 3-column 463-line Hapag-Lloyd Legal Terms page.
- **Hard / Adversarial (`14` pages):** Tilted `2.4°–2.5°` scans (Hapag-Lloyd, Viya, Kuehne+Nagel road waybill), wavy dot-matrix overprint crossing captions & rules (`EMU Lines`), curved paper with ultra-faint grey lines + blue signature crossing 4 footer cells (`HMM`), blue security-pattern guilloché paper + `ORIGINAL` watermark (`Maersk`), solid cyan paper + white globe watermark + QR + checkboxes + rotated sidebar (`FIATA`), dark scanner margin + reverse-page bleed-through (`Hapag-Lloyd`), open-right `CONGENBILL 1994` + circular stamp, bilingual Arabic/English horizontal-only `Transmar` (`H=11, V=0`), true `0`-line `0`-caption pre-printed stationery overlay (`Castellón`), heavy color stamp (`Ever Radiant`), `0`-line 11-item stacked continuation manifest mis-staged as Page 0 (`Arkas`), and a security-paper Page-2 inline rider (`Maersk`).

### 1.2 Head-to-Head Measured Results

| Tool Tested | Good (`10` pg) | Hard (`14` pg) | Key Empirical Observations |
|---|---:|---:|---|
| **OpenCV Morphological Baseline** | `71.4%` inside (`13.9` boxes/pg; `0%` on DSV & Legal) | **`36.8%` inside** (`5.3` boxes/pg; `0%` on tilted Hapag, Transmar, Castellón, Arkas) | Unusable as primary extractor; silently collapses on faint lines, tilt, colored/security paper, horizontal-only, and borderless forms. |
| **PaddleX `UVDoc` Unwarping** (RTX 4090, `0.44s/pg`) | Straightens flat pages | Recovered `0 -> 37` H-lines on tilted Hapag | **Visual defect caught:** crops `~1%` of top/left margins (clipped `MULTIMODAL` header on EMU & left sidebar on Hapag). Use only selectively in review/deskew, never blindly on all pages. |
| **PaddleX `RT-DETR-L_wired_table_cell_det`** (RTX 4090, `~0.2s/pg`, free) | **`97.8%` inside** (`76.1` proposals/pg) | **`99.1%` inside** (`35.6` proposals/pg) | **Outstanding ruled-cell snapper:** snapped pixel-exact straight through ultra-faint curved grey `HMM` lines, blue security-paper `Maersk`, and handwritten signatures. Limitation: overlapping raw candidates (`single_cell = 43–46%`), no semantic labels, no static-vs-clerk split, cannot split un-lined columns. |
| **PaddleX `RT-DETR-L_wireless_table_cell_det`** (RTX 4090, `~0.2s/pg`, free) | `98.9%` inside | `97.6%` inside | **Visual defect caught:** merges side-by-side horizontal-only fields (`Ocean Vessel \| Voy \| Port of Loading` on `Transmar`) into full-width strips; drops to `75.5%` on security-paper Maersk. |
| **PaddleX `PP-DocLayout_plus-L`** (RTX 4090, `~0.2s/pg`, free) | `max_area = 71.3%` | `max_area = 68.0%` | Calls the entire B/L one giant `table`; coarse zone prior only. |
| **Local `PaddleOCR-VL-0.9B`** | Blocked (`sentencepiece` missing in paddle venv) | — | Weights cached locally; unnecessary given Hybrid VLM results below. |
| **`google/gemini-3.1-flash-lite`** (6-page slice, `\$4.77/1k`) | Under-segmented (`10–20` regs) | `74%–83%` Gold clerk recall | Too weak — merges separate boxes, drops empty form boxes, misclassifies clerk lines. Rejected. |
| **`google/gemini-3.8-flash` (overlaid numbered `PP-OCRv6` boxes, `\$28.29/1k` default / `\$18.46/1k` low)** | **`100.0%` cov, `100.0%` once, `100.0%` inside** (`26.1` regs/pg) | **`100.0%` cov, `100.0%` once, `99.86%` inside** (`22.3` regs/pg) | `100.0%` true static-vs-clerk accuracy on all 12 gold pages. Main weakness: hallucinated vertical walls on semi-ruled horizontal-only forms (`DSV`: `50` false V-edges, `Transmar`: `38`, `CONGENBILL`: `35`) and `6–9×` higher cost than DeepSeek V4.1 Flash 1214. |
| **`deepseek/deepseek-v4.1-flash-1214` v1 (`effort=high`, ALL 24 pages, `\$3.02/1k`)** | **`100.0%` cov, `100.0%` once, `99.53%` inside** (`21.4` regs/pg) | **`100.0%` cov, `100.0%` once, `99.68%` inside** (`17.7` regs/pg) | **Exact same `100.0%` true static-vs-clerk accuracy** as Gemini 3.8 on all 12 gold pages, **vastly superior semi-ruled border accuracy** (`Transmar`: **`0`** false V-edges vs Gemini's `38`; `DSV`: `9` real center edges vs `50`; `CONGENBILL`: `10` vs `35`). Only weakness without an explicit atomic-cell rule: merged adjacent sub-cells on 4 ruled pages (`G01` `14`, `H01` `13`, `H04` `20`, `H05` `16`) and returned `reasoning_tokens=0` on `H13`. |
| **PROVEN WINNER: `deepseek/deepseek-v4.1-flash-1214` v2 (`effort=xhigh` + Atomic Sub-Cell Rule + Ink-Edge Verifier + `RT-DETR_wired`/PyMuPDF Snap)** | **`100.0%` cov, `100.0%` once, `100.0%` inside** (`G01`: `14 -> 28` atomic regs!) | **`100.0%` cov, `100.0%` once, `100.0%` inside** (`H01`: `31`, `H04`: `35`, `H05`: `29`, `H08`: `19`, `H13`: `6` + `continuation_rider` + `11/11` Arkas items!) | **Matches or beats `Gemini 3.8 Flash` on EVERY axis** (equal or higher atomic granularity `28–35` regs, far cleaner horizontal-only & borderless wall accuracy, `100.0%` coverage/exact-once/inside-region/static-vs-clerk) at **`~\$3.50–\$4.56 / 1,000 pages` (~6–9× cheaper than Gemini 3.8 Flash; ~\$15–\$18 total for the entire ~2,200-doc multi-page corpus!)**. Operational requirement: always set `max_tokens >= 28000` (reasoning + JSON share the budget) and retry if `reasoning_tokens == 0` or `content is None`. |

### 1.3 Staged Extraction & Hard-Document Review Workflow (~2,200 Clean Gold Docs)
To ensure **100% gold-grade structural labels** across the upgraded ~2,200 eligible ocean B/Ls (zero silver fallbacks, zero silent drops, and zero non-B/L road/air waybills leaking into training):
1. **Stage 1 — Automated Hybrid Pass (All ~2,200 Docs, All Pages):**
   - Run **`deepseek/deepseek-v4.1-flash-1214`** (`reasoning={"effort": "xhigh"}`, `max_tokens=28000`, Atomic Sub-Cell + Page-Role prompt, `~\$3.50–\$4.56 / 1k` pages — **~\$15–\$18 total** for ~3,500–4,000 pages!) with overlaid numbered `PP-OCRv6` indices (`0..N-1`).
   - Run local GPU `RT-DETR-L_wired_table_cell_det` (~0.2s/page, free) + PyMuPDF vector strokes (when digital PDF is available) to snap drawn region borders pixel-exact.
   - Run the physical **Ink-Edge Border Verifier** on every predicted edge `(top, right, bottom, left)` to certify drawn vs. open/borderless sides.
   - Cross-check every `clerk_line_ids` / `mixed_line_ids` against the document's upgraded Gold R35 JSON.
2. **Stage 2 — Automated Hygiene & Hard-Doc Triage (Zero Silent Corruption):**
   Automatically route any page to a dedicated **Review Queue** if ANY invariant fails:
   - `coverage < 100%`, `duplicate_line_ids > 0`, `reasoning_tokens == 0`, any line outside its assigned region, or non-sidebar region overlap (`IoU > 0.05`),
   - Any conflict between VLM static-vs-clerk tagging and Gold R35 grounding,
   - Severe tilt (`> 1.5°`) or warp where axis-aligned region boxes clip corners,
   - `page_index == 0` classified as `continuation_rider` or `legal_terms` (catches mis-staged pages like `Arkas`),
   - Non-ocean transport indicators (`Truck No`, `Trailer No`, `Driver Name`, `AWB` — catches leaked road/air waybills like `H12_Kuehne+Nagel`).
3. **Stage 3 — Agentic Review Resolution (`deepseek/deepseek-v4.1-flash-1214` `effort=xhigh`):**
   - Review-queue pages are processed separately (reversible deskewing on `> 1.5°` tilted scans, high-effort adjudication on overprints/stamps/cross-page records, explicit quarantine with logged reason for true non-B/Ls). Nothing enters the Flow v7 or Clerk training set without passing all Stage-2 invariants.

---

## 2. Step 2 · Isolated Renderer Fidelity Proof & Canonical Implementation

### 2.1 Why Chromium HTML Was Replaced
Re-rendering `75` strictly disjoint untouched real B/Ls from `Real-149` (using their exact original OCR text & boxes) through GPU `PP-OCRv6` proved that **Chromium HTML/CSS alone injected `+0.18` AUC of distortion**:

| Renderer Arm (`75` Exact Real B/Ls Re-Rendered & Re-OCR'd) | `26-D` AUC (vs Disjoint `Real-74`) | `26-D` Pure Footprint (vs Own `Real-75`) | `174-D` Layout AUC (vs `Real-74`) | `Footer` AUC (vs `Real-74`) | `box_w_p50` (Real=`0.150–0.158`) | Speed |
|---|---:|---:|---:|---:|---:|---|
| **Untouched `Real-75` vs `Real-74` (Noise Floor)** | `0.4615` | `0.5000` | `0.4472` | `0.5130` | `0.1499` | — |
| **Arm A: Chromium HTML/CSS Baseline** | `0.7565` | — | `0.6879` | `0.6391` | `0.1241` (`-21%`!) | ~0.80 s/pg |
| **Arm B2: Direct Vector PDF (Natural Font Width)** | `0.7215` | — | `0.6799` | `0.6433` | `0.1267` | ~0.004 s/pg |
| **Arm B1: Direct Vector PDF (`Tz` Width Match, uncal `0.72`)** | `0.6199` | — | `0.5253` | `0.5757` | `0.1450` | ~0.004 s/pg |
| **Arm E: Calibrated Direct Vector PDF + Drawn Vector Rules + Low-Skew Scan** | **`0.6321`** *(driven by split diff `max_y2`)* | **`0.5798` (±0.106)** | **`0.5018`** *(dead-on chance!)* | **`0.5541`** | **`0.1523`** *(within `1.6%`)* | **~0.004 s/pg (200× faster!)** |

### 2.2 Root Causes Fixed & Canonical Code Implemented
Implemented cleanly in [src/document_ocr/synthesis/vector_pdf/](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/vector_pdf/__init__.py):
- [schema.py](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/vector_pdf/schema.py): Immutable typed contracts (`RegionBorders`, `VectorRect`, `VectorRule`, `VectorTextLine`, `VectorPageSpec`, `VectorDocumentSpec`, `ScanDegradationSpec`) + loud `validate_page_geometry()` pre-render bounds & pairwise text-overlap detector (permanently eliminating CSS overlap/clipping bugs!).
- [metrics.py](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/vector_pdf/metrics.py): Empirically calibrated per-font PP-OCRv6 height law (`Helvetica: 0.79`, `Courier: 0.90`, `Times-Roman: 0.86`, `+0.45pt` intercept) + Standard-14 AFM width estimator + bounded PDF `Tz` scaling `[65%, 140%]` + `estimate_cell_capacity()`.
- [renderer.py](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/vector_pdf/renderer.py): Pure-Python zero-dependency multi-page PDF 1.4 vector writer supporting independent per-side borders (`none/hairline/thin/medium/dashed`), background tints, watermarks, and rotated `90°` vertical margin sidebars.
- [scan_profiles.py](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/vector_pdf/scan_profiles.py): Calibrated deterministic scan degradation (`digital`, `scan`, `photocopy`, `noisy_scan_fax`) with realistic low-skew rotation caps (`0..0.22°` standard, `0..0.45°` fax) preventing axis-aligned `box_h_iqr` inflation.
- **Verification:** [tests/test_vector_pdf_renderer.py](file:///d:/Projects/DocumentParsing/tests/test_vector_pdf_renderer.py) — **`5/5` passed (`0.70s`)**, plus verified full multi-page text/MediaBox extraction with `pypdf.PdfReader` and 200-DPI A4 `(1654, 2339)` rasterization with `pypdfium2`.

---

## 3. Step 3 · Corpus-Wide (`N = 280`) + Deep (`12`-Doc) Clerk Dissection

Full empirical output: [step3_clerk_dissection_report.json](file:///d:/Projects/DocumentParsing/artifacts/step3-clerk-dissection/step3_clerk_dissection_report.json).

### 3.1 The Decisive Empirical Findings Across 280 Gold Real B/Ls

1. **The 46% / 54% Law (Why Hand-Coded Formatting Always Looked Fake):**
   - Across our VLM-dissected gold B/Ls, **only `46.0%`** of clerk-typed lines map directly to an R35 JSON leaf field!
   - **The remaining `54.0%` are:**
     - *Derived summaries & logistics phrasing* (`2 containers said to contain 1300 BAGS`, `1 X 40'H DC CONTAINER`, `Total Gross: 251,460.00kg`, `SAME AS CONSIGNEE`, `SAY: ONE CONTAINER ONLY`),
     - *Commercial clauses, customs/tax blocks, and auxiliary refs* (`FREIGHT PREPAID/COLLECT` `94.3%`, `ACID/Exporter/Importer Tax` `83.9%`, `SHIPPED ON BOARD` `75.4%`, `SAID TO CONTAIN / STC` `70.4%`, `SLAC / SHIPPER'S LOAD` `63.9%`, `CY/CY` or `FCL/FCL` `51.1%`, continuation notices `40.4%`, `FREE TIME / DEMURRAGE` `31.1%`, `NET WEIGHT` `28.6%`, `INVOICE / PO / SO REF` `26.1%`, `THC / SURCHARGES` `25.4%`, `TARE WEIGHT` `17.9%`).
2. **Document-Wide Style Coherence (Empirical Law):**
   - **`88.6%`** of real B/Ls use one consistent seal prefix (the `11.4%` that mix almost always distinguish *different seal roles*: `CARRIER SEAL` vs `SHIPPER SEAL` / `CUSTOMS SEAL` — never randomly alternating `SEAL NO.` vs `SL:`!).
   - **`90.0%`** stick to one kg unit (`KGS` 74%, `KG` 17%, `MT` 6%, `KGM` 1.5%).
   - **`72.5%`** stick to one date format (`DD-MMM-YYYY` 37%, `DD/MM/YYYY` 19%, `DD.MM.YYYY` 15%, `YYYY-MM-DD` 11%, `MMM-DD-YYYY` 10% — mixed docs occur when an embedded invoice/PO date in cargo differs from the carrier's issue/SOB date).
3. **Real Container Spillover & 4 Real Presentation Families (`246` Containerized Docs):**
   - **Page location:** `68%` (`167`) Page 0 only, **`22%` (`55`) Page 2+ Rider ONLY (zero container IDs on Page 0!)**, `9%` (`23`) Page 0 + Rider spillover.
   - **Line format:** `63.5%` left-column stacked (`ID` line 1 → `SEAL` line 2), `16.8%` multi-column tabular schedule (`Container | Seal | Type | Pkgs | Wt | Vol`), `12.3%` slash-delimited single row (`ID / SEAL / TYPE / ...`), `7.4%` space-tabular single row (`MRKU... ML-... 40 DRY 9'6 990 BAG 25492.500 KGS 51.703 CBM`).
4. **Cross-Box Routing Laws (Real Clerks Don't Obey Rigid Box-Only Rules):**
   - `FREIGHT PREPAID/COLLECT` appears in **Cargo Canvas `72.5%`** vs. Footer Freight box `25.4%`.
   - `SHIPPED ON BOARD` appears in Footer `55.6%` vs. **Cargo Canvas `41.7%`**.
   - Party Tax/VAT/ACID IDs appear **`2.2×` more often inside Cargo Canvas (`592` hits)** than inside upper Party boxes (`267` hits).
   - Vessel + Voyage split into 2 boxes `40.4%`, same-line space `25.7%`, same-line slash `25.3%`, `V.` prefix `8.6%`.
   - Port names: `PORT, COUNTRY` `44.6%`, bare port `34.4%`, includes `"PORT"` `12.0%`, `PORT COUNTRY` `8.9%`.
   - Notify Party: `30.0%` `"SAME AS CONSIGNEE"` shorthand vs `68.6%` full address.
   - Negotiability: **`100.0%` (`41/41`)** of negotiable real B/Ls print `"TO ORDER"` in Consignee.

### 3.2 Clerking Paradigm Verdict — Factored Two-Part Clerk (Best of LLM/Learned + Continuous Spatial Flow)

| Paradigm | Strengths | Fatal Weakness Alone |
|---|---|---|
| **Pure Programmatic Templates** | 100% verbatim R35 survival, `$0`, fast | Cannot authentically generate the **54% rich logistics text**, derived summaries, and varied real-world phrasings without becoming a brittle whack-a-mole library. |
| **Pure Raw-Coordinate LLM / VLM** | Naturalistic logistics text | Poor millimeter `(x, y)` column alignment across 20 container rows; risks abbreviating or dropping R35 ground-truth tokens. |
| **Pure End-to-End Neural Coordinate Model (like ClerkGPT v1/v2)** | Learns geometry | Cannot generate coherent English goods descriptions, commercial remarks, or exact verbatim shipment values from scratch. |
| **RECOMMENDED: Factored Two-Part Clerk** | **Separates WRITING (semantics/phrasing) from PLACING (exact geometry), with a hard deterministic Verbatim Guard!** | Clean, modular, learnable, zero hardcoded archetypes, and guaranteed `≥ 95%` Gate-0 survival! |

**How the Factored Two-Part Clerk Works:**
1. **Part A — Semantic Clerk Writer (JSON + Blank Form Slots → Realistic Typed Cell Texts & Logical Cargo Blocks):**
   - *Inputs:* Frozen Blank Form's slot inventory & exact `(max_lines, max_chars)` physical capacities + Co-Consistent R35 Shipment JSON + sampled Document Clerk Style (`date_fmt`, `unit_fmt`, `seal_pfx`, `container_mode`, `casing`, `commercial_clause_budget`).
   - *Outputs:* Structured JSON mapping each filled `region_id` → exact typed lines (handling party formatting, VAT/ACID placement, port/vessel formatting, `SAME AS CONSIGNEE`, `TO ORDER`), AND `cargo_logical_blocks` (summary header, marks, goods descriptions, HS codes, container entries in the chosen style, commercial clauses, un-boxed Freight/SOB/DeliveryAgent, and Page 2+ Rider spillover).
   - *Implementation Path (Empirically Benchmarked on `G01` Maersk, `G05` DSV, `H10` Castellón):*
     - **Immediate / Proven Production Path:** **`deepseek/deepseek-v4.1-flash-1214`** (`reasoning={"effort": "high"}`, `max_tokens=28000`) with slot `caption_text`, explicit maritime enum-translation rules, and a **hard deterministic Verbatim + Zero-Enum-Leak + Zero-Fake-N/A Verifier**.
       - *Live 3-doc v2 proof:* **`52/52` (`100.0%`) literal verbatim R35 survival** (`21/21` on `G01`, `17/17` on `G05`, `14/14` on `H10`), **`0` raw JSON enum leaks**, **`0` fake `"N/A"`/`"SEE CANVAS"` placeholders**, clean `SAME AS CONSIGNEE`, `TO ORDER`, `UN 1135, IMO CLASS 6.1 ..., PG I`, `40'OT`/`40'HC`/`20'DC`, and **`\$0.00066–\$0.00183` per doc (`~\$0.66–\$1.05 / 1,000 docs` with automatic OpenRouter prompt caching — under `\$12` for a full 12,000-doc training run!)**.
     - **Optional Scale / Local Upgrade:** Once our ~2,200 gold docs are extracted, we also automatically have **2,200 exact real `(BlankForm_Slots, Gold_R35_JSON) → Real_Clerk_Texts` training pairs** if we later want a zero-API local `1B–3B` LoRA Clerk Writer (though at `\$0.66–\$1.05 / 1k docs`, `deepseek/deepseek-v4.1-flash-1214` is already practically free!).
2. **Part B — Learned Spatial Clerk Placer (`ClerkLayoutFlow` — Continuous Flow Matching Inside Cells & Cargo Canvas):**
   - Trained directly on our ~2,200 extracted real gold pages.
   - Places every written line/block inside its assigned structured cell (learning exact real `below_caption`, `inline_right_of_caption`, `top_right_corner`, and `split_left_right` geometry) AND continuously positions every Cargo/Rider block inside the Cargo Canvas / Continuation Rider (`2–11` continuous `x`-tracks, header column binding, realistic vertical breathing gaps, clean Page-1 → Page-2+ cut point) — passing strict `validate_page_geometry()` directly into our **Direct Vector PDF Renderer**!

---

## 4. First-Principles Vision for `Flow v7` (Donor-Free) & Exact ~2,200-Doc Extraction Schema

### 4.1 What `Flow v7` Outputs (and Why It Replaces v6's Guillotine CSS Tree)
- **Why NOT a Guillotine CSS Tree (v6.1)?** A recursive knife-cut binary tree cannot faithfully represent floating `0`-line overlays (`Castellón`), open-right forms (`CONGENBILL`), L-shaped footer wraps (`HMM`), rotated sidebars (`FIATA` / `Hapag-Lloyd`), or standalone stamps/QR boxes — AND we proved CSS/Chromium distorts OCR statistics by `+0.18` AUC.
- **What `Flow v7` Outputs Directly (100% Donor-Free, Zero CSS, Directly Printable by `vector_pdf`!):**
  A **Variable-Size Set/Graph of Non-Overlapping Form Regions `R = {r_1, ..., r_M}`** (`M ∈ [5, 45]`) for **every page role** (`cover_bl`, `continuation_rider`, `hybrid_rider`, `legal_terms`):
  - **Page Header:** `page_role`, `aspect_ratio`, `form_style` (`full_ruled | semi_ruled_horiz | borderless_overlay`), `carrier_tier`, `outer_margins (m_l, m_t, m_r, m_b)`, `cargo_col_x_tracks` (3–6 normalized column tracks), `base_font_family`, `border_weight`.
  - **Per Region `r_i`:**
    1. Continuous geometry `(x1, y1, x2, y2)` (with exact shared-edge wall snapping for ruled/semi-ruled neighbors, free placement for borderless overlays!),
    2. Discrete `region_kind` (12 kinds) + `semantic_role` (canonical B/L slot),
    3. **4 independent physical border toggles:** `(top, right, bottom, left) ∈ {none, hairline, thin, medium, dashed}` — **unifying ruled, horizontal-only, and borderless forms inside ONE model!**
    4. Static-chrome spec: `has_caption`, `caption_placement (top_left | inline_left | none)`, `caption_font_h`, `static_line_count`, `static_kind (caption_only | legal_prose | brand_chrome | freight_cols | cargo_cols | rotated_sidebar | none)`.

### 4.2 Primary Architecture for `Flow v7` — Unified Hybrid Discrete + Continuous Flow DiT (`Unified FlowV7DiT`)
Following the 2024–2025 multimodal flow-matching frontier (*LayoutFlow* ECCV 2024, *MultiFlow* Campbell et al. ICML 2024, *Discrete Flow Matching* Gat et al. NeurIPS 2024, *TabbyFlow* 2025), our primary `Flow v7` design uses **ONE unified Flow Matching DiT** (~15–25M params, ~15–20 min on RTX 4090) rather than splitting into a separate AR blueprint model + continuous Flow model:
1. **Canonical Reading-Order Slot Representation (`M_max = 48` slots):**
   - Slots are ordered in canonical top-to-bottom, left-to-right reading order (eliminating permutation ambiguity at ~2,200-doc scale). Unused slots carry the discrete token `semantic_role = [EMPTY]`.
   - Conditioned **ONLY on structural form attributes** `(page_role, form_style, carrier_tier, doc_type, has_freight_table)` (and Page 0's compact style summary for Page 2+ riders & legal backs — **ZERO geographic corridor conditioning!**).
2. **Joint Continuous OT-CFM + Discrete CTMC Flow (`t: 0 → 1` in 40–50 steps):**
   - **Continuous Velocity Head:** Flows `(x1, y1, x2, y2, caption_h)`, page margins, and `cargo_col_x_tracks` from `N(0, I)` under Optimal-Transport CFM + zero-overlap LACE + shared-wall alignment loss.
   - **Discrete CTMC Head:** Unmasks `(region_kind, semantic_role ∈ {[EMPTY], ...}, 4-side borders, static_kind)` from `[MASK]` jointly in the same Transformer layers — eliminating Stage-1A → Stage-1B box-packing mismatches and natively unlocking **joint box-count + border + geometry inpainting** and **FlowEdit** (`full_ruled ↔ semi_ruled_horiz`) inside a single checkpoint.
   - **Zero-Duplicate-Singleton Sampling Guard:** Uses confidence-guided gradual CTMC unmasking (masking out already-claimed singleton roles like `shipper`, `consignee`, `cargo_canvas` during sampling) for `0%` duplicate-singleton violations with no second model.
3. **End-to-End Causal Synthesis Pipeline:**
   ```
   Flow v7 (Donor-Free) ──► Frozen BlankForm B (with Synthetic Carrier Chrome & Exact Cell Capacities)
                                      │
                                      ▼
                     Causal R35 Shipment Generator (Conditioned on B's Slots & DocType)
                                      │
                                      ▼
               Factored Clerk: Writer (DeepSeek V4.1 Flash / LoRA + Verbatim Guard)
                            + Spatial Placer (ClerkLayoutFlow)
                                      │
                                      ▼
          Canonical Direct Vector PDF Renderer (0-overlap check) + Calibrated Scan Profile
                                      │
                                      ▼
                    Production GPU PP-OCRv6 ──► Verified Extractor Training Sample
   ```

### 4.3 Exact Extraction Schema Required From the ~2,200 Upgraded Gold Documents
Every document in the upgraded ~2,200-doc corpus processed by the staged Step-1 pipeline should output one validated JSON record containing:
- **Document-level:** `pdf_id`, `doc_type` (`MBL | HBL | SWB | MTD`), `negotiability`, `carrier_tier`, `gold_r35_target`, `n_pages`, `page_role_sequence`, `capture_profile` (`digital | clean_scan | tilted_scan | photocopy`), `clerk_style_fingerprint` (`date_fmt`, `wt_unit`, `vol_unit`, `seal_pfx`, `container_mode`, `casing_ratio`).
- **Per-page (`page_index = 0..N-1`):**
  - `page_role` (`cover_bl | continuation_rider | hybrid_rider | legal_terms`), `width`, `height`, `aspect_ratio`, `skew_deg`, `form_style`, `visual_defects`.
  - `regions[]`: Each region with `id`, `region_kind`, `semantic_role`, `box_norm [x1,y1,x2,y2]` (snapped via PyMuPDF / `RT-DETR_wired`), `borders {top,right,bottom,left}` (verified via Ink-Edge Verifier!), `caption_placement`, `static_line_ids`, `clerk_line_ids`, `mixed_line_ids`, and `static_chrome_type` (`generic_caption | brand_chrome | legal_prose | freight_hdr | cargo_hdr | margin_sidebar`).
  - `cargo_logical_records[]`: Logical grouping of cargo/container/summary/clause `clerk_line_ids` (supporting multi-line stacked container blocks across Page 0 and Riders).
  - `ocr_lines[]`: Complete immutable `PP-OCRv6` lines (`index`, `text`, `box_norm`) so 100% of indices are self-contained and auditable.
  - `review_status`: `auto_verified | agent_reviewed | quarantined_non_bl` (zero silent silver fallbacks!).
