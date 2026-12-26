# R38 · Unified `FlowV7DiT` Supervision Contract — Addendum v1.1 (Empirical Refinement & Stage-3 Promotion Rules)

**Date:** 2026-12-23  
**Companion To (Immutable Base Contract):** [docs/r38-flow-v7-supervision-contract-and-gap-proofs-2026-12-23.md](r38-flow-v7-supervision-contract-and-gap-proofs-2026-12-23.md) *(SHA-256 `11a2898a90de27b26ee6a139af7e0ed4f1aab5e67750ff389db13d91164b521b` — intentionally left unmodified so all sealed Stage 0–2 receipts and `scripts/r38_supervision/store.py` hash checks remain valid.)*  
**Evidence Basis:** Stage 0–2 empirical cross-checks across all `4,508` primary pages (`fonts/summary.json`, `membership/summary.json`, `invariance_membership/summary.json`) and `483` blind-parsed pages (`review-00344`, `extraction-00479` / `distribution-extraction-00479`, `extraction-00822`, and [docs/r38-flow-v7-readiness-cross-check-2026-12-23.md](r38-flow-v7-readiness-cross-check-2026-12-23.md)).  
**Audience:** Dataset Processing Agent (`scripts/r38_refine/` & Stage 3 Gold Export) and Synthesis Engineering (`Unified FlowV7DiT` data loader, loss masking, & `vector_pdf` renderer).

---

## Summary of 5 Binding Clarifications

| # | Contract Area | Empirical Finding in Corpus (`4,508` pgs / `483` parsed) | Authoritative Addendum Rule |
|---|---|---|---|
| **A1** | `base_font_family` rendering proxy | Only `244 / 4,508` (`5.4%`) declare literal Base-14 names (`Helvetica`, `Times-Roman`, `Courier`), while `2,065` pages have an observed majority PDF font (`Arial` 563, `Verdana` 366, `Tahoma` 291, `ArialMT` 217, `CourierStd-Bold` 61, `CourierNewPSMT` 41, `LucidaConsole` 33, etc.) | Map **verified typographic equivalents** to the 3 canonical rendering families (`Helvetica` = proportional sans, `Times-Roman` = proportional serif, `Courier` = monospace), keeping raw `observed_base_majority` in provenance and masking opaque/CJK/scanned fonts as `null` (`~244 → ~2,019` digital pages resolved!). |
| **A2** | Multi-instance roles vs. singletons | `115 / 270` pages flagged as "duplicate singleton" (`freight_payable` 33, `signature` 29, `bl_number` 13, `brand_logo` 11, `freight_totals` 9, `document_title` 8, `movement_or_service_type` 6); blind second-pass confirmed `67` `distinct` + `9` `repeat` vs. `31` defective (`fragment`/`compound`/`artifact`) | Adopt a **3-tier cardinality rule** (`M` multi-instance, `T` table-anchor singleton, `S` semantic singleton). Promote valid `distinct`/`repeat` multi-instance cells natively into `FlowV7DiT`'s 52 slots; block only defective `fragment`/`compound`/`artifact` cells. |
| **A3** | Drawn wall geometry vs. open-side envelopes + rotated & mixed `caption_h_norm` | Blind wall-snapping created `1,060` new OCR spills vs. `270` recovered; `61` rotated sidebars inflated `caption_h_norm` up to `0.56`; `259` mixed-only boxes had `n_static_lines_bucket=0` & `caption_h_norm=null` | Keep ruled edges on corroborated physical stroke centers and unruled sides on minimal clear-cut envelopes; measure `caption_h_norm` **perpendicular to text advance**; count mixed lines with verified fixed/issuer spans in `n_static_lines_bucket`, using uncrossed PDF run height when available and masking `caption_h_norm=null` on scanned mixed-only boxes. |
| **A4** | Dynamic chrome (`counter` / `status` / `notice`) & `issuer` stationery | `49` `page_number` boxes had digits marked `static`; `1,459` dynamic page counters found via cross-bill invariance; `221` fixed lines found inside `90` `cargo_canvas`es | Supervise box/chrome geometry of `page_number` & status/continuation regions in `FlowV7DiT`, but **never** copy `counter`, `status`, `notice`, or `issuer` strings into static caption banks — the renderer synthesizes dynamic counters/status from the generated packet and synthetic carrier identity. |
| **A5** | Stage-3 Gold Promotion & Partial Loss Masking | Benign partial unknowns (scanned font, rider cover-controls, one obscured edge, or Clerk-only cargo continuations) would reject valid pages under whole-page-only gates | Separate **Hard Page Blockers** from **Per-Field / Per-Slot `[UNLABELED]` Loss Masks** supported natively by `Unified FlowV7DiT`, and preserve `annotation_lane` (`development` vs. `known_form`) as an explicit manifest field. |

---

## A1. `base_font_family` Typographic Rendering-Family Proxy (Zero Opaque Coercion)

### Rationale
In `Unified FlowV7DiT`, `base_font_family` (`3`-way discrete CTMC head: `Helvetica | Times-Roman | Courier`) selects the **typographic rendering family** emitted to `vector_pdf` (proportional sans-serif vs. proportional serif vs. fixed-width monospace), not whether an originating ERP exported `ArialMT` versus `Helvetica`. Leaving `Arial`, `Verdana`, `Tahoma`, `CourierNewPSMT`, and `TimesNewRoman` unmapped withholds `~88%` of all clean digital PDF font supervision (`244` resolved vs. `2,065` pages with a strict declared majority).

### Binding Mapping Rule
1. **Provenance preserved verbatim:** Every record MUST retain the raw `observed_base_majority` (and per-font PDFium metadata) separately from `base_font_family`.
2. **Prefix normalization (before exact table lookup):** Strip standard 6-uppercase subset prefixes (`^[A-Z]{6}\+`) AND known PDFium/generator prefix artifacts observed in the corpus (`^[A-Z]{6}[^A-Za-z0-9]`, `^\*`, `^[0-9A-Fa-f]{8}`, `^MAP`), strip trailing generator instance suffixes (`_\d+(_\d+)*$`, `\+\d+$`, `-\d{4,}$`), decode `#20` → space, and normalize style suffixes (`-Bold`, `,Bold`, `-Italic`, `,Italic`, `-Oblique`, `-BoldOblique`, `-BoldItalic`, `-BoldMT`, `-Regular`, `-Light`, `-Book`, `-Reg`, `PSMT`, `PS-BoldMT`, `MT`, `Std`, `Condensed`, `Narrow`, `Unicode MS`, `UnicodeMS`).
3. **Closed verified family map (strict majority `> 50%` of in-frame visible nonspace characters; unsupported/unmatched/clipped chars count in the denominator!):**
   - **`Helvetica` (Proportional Sans-Serif):** `Helvetica`, `Arial`, `Verdana`, `Tahoma`, `DejaVuSans`, `LiberationSans`, `FreeSans`, `Calibri`, `Ubuntu`, `Microsoft Sans Serif` / `MicrosoftSansSerif`, `AvantGarde` / `AvantGardeITCbyBT`, `CenturyGothic`.
   - **`Courier` (Monospace / Fixed-Pitch):** `Courier`, `Courier New` / `CourierNew` / `Courier,New`, `LucidaConsole`, `Consolas`, `LiberationMono`, `NimbusMono`.
   - **`Times-Roman` (Proportional Serif):** `Times-Roman` / `Times`, `Times New Roman` / `TimesNewRoman` / `Times,New Roman`, `Bookman`, `MinionPro`, `Georgia`, `Garamond`, `LiberationSerif`, `DejaVuSerif`.
4. **Explicitly MASKED (`base_font_family = null`, NEVER coerced!):**
   - Opaque / anonymous font identifiers with no declared typographic family (`CIDFont+F*`, `fon0`, `ABC`, `ABC-Bold`, `F0`, `T1_*`).
   - Non-Latin / CJK primary typefaces (`NSimSun`, `SimSun`, `MicrosoftYaHei`, `MingLiU`, `FZHTJW--GB1-0`, `DotumChe`) — unless visible Latin runs independently satisfy the strict `> 50%` denominator check.
   - Image-only / scanned PDFs (`pdf_no_text_objects`, `nonpainting_only`), mixed pages with no `> 50%` majority, or pages where PDFium declared family conflicts with verified visual/reader evidence.
   - **No silent fallback:** Any unrecognized new font base string MUST remain `null` (masked `[UNLABELED]`) and be logged in aggregate font audits rather than heuristically matched.

*(Empirical corpus check across all `74` observed majority bases in `fonts/pages.jsonl`: maps `~1,648` sans + `~323` mono + `~48` serif = **`~2,019 / 2,065` (`97.8%`)** of observed-majority digital pages cleanly, while keeping all `23` opaque and `23` CJK pages strictly masked as `null`.)*

---

## A2. Three-Tier Role Cardinality Policy (Replacing Flat 6-Role `REPEATABLE`)

`Unified FlowV7DiT` represents every page as `M_max = 52` slots; multiple slots can natively carry the same `semantic_role` without any architecture change. The flat 6-role `REPEATABLE` check in Stage 1 produced `162` duplicate-singleton flags on `115 / 270` pages because real ocean B/Ls legitimately place multiple distinct boxes for several commercial roles.

### Binding Cardinality Tiers (Same Closed 50-Role Enum!)
1. **Tier 1 — Unrestricted Multi-Instance Roles (`M`, `13` roles — repeating is normal and does NOT trigger a duplicate-singleton flag):**
   - Original 6: `carrier_header_info`, `other_ref_box`, `other_route_box`, `legal_prose`, `margin_sidebar`, `other_static_box`.
   - Empirically confirmed multi-box roles (+7): **`freight_payable`** (`33` repeated pages — e.g. payable-at + prepaid/collect), **`signature`** (`29` — shipper + carrier/master), **`bl_number`** (`13` — header + footer/rider repeat), **`brand_logo`** (`11` — emblem + wordmark/alliance), **`freight_totals`** (`9` — total prepaid + total collect), **`document_title`** (`8` — title banner + negotiability subtitle), **`movement_or_service_type`** (`6` — origin + destination movement/mode boxes).
2. **Tier 2 — Table-Anchor Singletons (`T`, `5` roles — keep strict 1-per-page review gate):**
   - `cargo_header`, `container_header`, `freight_charges`, `cargo_canvas`, `container_schedule_band`.
   - *Why:* `cargo_columns`, `container_columns`, and `freight_columns` bind 1-to-1 to their table header/body pair on a page. Any duplicate must pass adjudication to verify whether it is a `fragment` (merge/fix) vs. a genuine secondary band (e.g., split continuation band on a hybrid rider).
3. **Tier 3 — Semantic Singletons (`S`, remaining `32` roles — keep review-flagged if repeated, but allow promotion once adjudicated `distinct` or `repeat`):**
   - Core parties (`shipper`, `consignee`, `notify`, `also_notify`, `forwarding_agent`, `delivery_agent`), core routing (`pre_carriage`, `place_receipt`, `vessel_voyage`, `vessel_only`, `voyage_only`, `port_loading`, `port_discharge`, `place_delivery`, `final_dest`), single-column legal tracks (`legal_col_1`, `legal_col_2`, `legal_col_3`), and single-box references/execution (`booking_ref`, `scac_code`, `export_refs`, `service_contract`, `consignee_ref`, `total_pkgs_or_ctrs_words`, `carrier_receipt`, `declared_value`, `issue_place_date`, `place_of_issue`, `date_of_issue`, `sob_stamp`, `num_originals`, `page_number`).
   - **Adjudication promotion rule:** If independent Stage 2 review (`adjudicate_schema.py`) certifies two Tier-3 cells as legitimate `primary` + (`distinct` | `repeat`) — never `fragment`, `compound`, `artifact`, or `unresolved` — **the page is valid for Flow v7 training** (no silent dropping or merging!). Conversely, during `FlowV7DiT` *inference* sampling, Tier 2 & Tier 3 roles retain soft/hard singleton guards (except verified multi-box roles in Tier 1).

---

## A3. Geometry Envelopes, Perpendicular `caption_h_norm`, and Mixed-Only Regions

### A3.1 Drawn Physical Rules vs. Unruled Allocation Envelopes
Stage 1 proved that naively dragging every box edge toward nearby dark lines regressed OCR containment (`1,060` new polygon spills vs. `270` recovered), because an OCR detection box slightly overhanging a tight ruled line is a different physical observable from the printed rule itself.
- **Ruled sides (`borders[side] != "none"`):** `box_norm_canonical` sits on the **physically corroborated stroke center** (PDF vector declaration and/or calibrated raster dark-run band per `scripts/r38_refine/rule_audit.py`), with shared-wall alignment only between adjacent cells sharing a real corroborated wall within `<= 0.003` normal tolerance (and **strict zero-collapse guard** preventing opposing edges of thin cells from crossing).
- **Unruled / open sides (`borders[side] == "none"`):** `box_norm_canonical` uses the **minimal clear-cut allocation envelope** on blank paper (`scripts/r38_refine/geometry.py`): extending through attributable owned ink to open air without crossing any foreign cell, foreign detection, or unattributed mark, and separating overlapping open-side cells strictly along blank paper corridors with zero regressions.
- **Replacement for brittle raw `post_snap_full_in_pct < 92%` gate:** Gate geometry on:
  1. `0` unresolved non-sidebar region overlaps (`intersection / min_area > 0.05`) after Stage 2 open-side allocation refinement,
  2. `0` owned nonblank OCR polygon centers lying outside their assigned region box (after Stage 2 allocation refinement and adjudication),
  3. `0` collapsed boxes (`x2 <= x1` or `y2 <= y1`) and `0` out-of-frame coordinates outside `[0, 1]`,
  4. Physical edge corroboration (`rule_audit.py` / `pixels.py`) with single obscured edges allowed to carry `borders.<side> = null` (loss-masked per A5) rather than fabricated `"none"` or `"thin"`.

### A3.2 Perpendicular `caption_h_norm` & Supported `orientation`
- **Definition:** `caption_h_norm` is the **median perpendicular text-line thickness divided by canonical upright page height `H`** (`deskew_wh[1]`):
  - For `orientation == "horizontal"`: `(y2 - y1) / H`.
  - For `orientation == "rotated_ccw_90"`: `(x2 - x1) / H` (horizontal thickness of vertical text — NEVER vertical length `(y2 - y1) / H`!).
- **Rare orientations (`rotated_cw_90`, `rotated_180`):** Detected independently via PDF text advance in `scripts/r38_refine/typography.py`. Do **not** coerce them into `rotated_ccw_90` or `horizontal`; set `orientation = null` and `caption_h_norm = null` on that single region slot so `FlowV7DiT` masks them cleanly.

### A3.3 Mixed-Only Regions (`static_line_ids == []` & `mixed_line_ids != []`)
In `extraction-00479`, `259` regions across `126` pages (led by `bl_number`: `65`, `other_ref_box`: `18`, `vessel_only`: `13`, `signature`: `10`) had all their preprinted captions fused with clerk entries into single OCR lines (`mixed_line_ids`).
1. **`n_static_lines_bucket`:** Count **every nonblank native line in the region containing a resolved stationery (`fixed` or `issuer`) span** — i.e., `len(whole_fixed_or_issuer_lines) + len(mixed_lines_with_fixed_or_issuer_span)`. Do **not** include `counter`, `status`, `notice`, `entry`, or `unresolved` pieces in this count.
2. **`caption_h_norm` on mixed-only regions (zero guessing):**
   - If the region has whole `fixed`/`issuer` lines: use the median perpendicular polygon thickness across those whole lines (normalized by `H`), as before.
   - If the region has **only** mixed lines (`len(whole_fixed_or_issuer_lines) == 0`) AND `typography.py` measures exact uncrossed PDF text-run boxes for every static fragment (`pdf_caption_h_status == "observed_runs"`): **use `pdf_caption_h_norm`** (perpendicular PDF run thickness / `H`)! *(Separate provenance flag records `source = "pdf_run_fragment"` vs. `"ocr_whole_line"`.)*
   - If the region is scanned/mixed-only with **no** uncrossed PDF run height: **set `caption_h_norm = null` (explicitly loss-masked `[UNLABELED]` for that 1 continuous scalar)** while keeping `n_static_lines_bucket`, `caption_placement`, `static_chrome_kind`, `semantic_role`, `borders`, and `box_norm_canonical` fully supervised!

---

## A4. Ownership Taxonomy, Dynamic Form Chrome & Static Caption Safety

Stage 2 (`scripts/r38_refine/adjudicate_schema.py` & `invariance_membership.py`) cleanly separates 7 ownership classes: `fixed`, `issuer`, `entry`, `counter`, `status`, `notice`, and `unresolved`. Their exact contract roles for `FlowV7DiT` and downstream synthesis are:

| Ownership Class | Counts in `n_static_lines_bucket` & `FlowV7DiT` Layout Chrome? | Eligible for Anonymized Static Caption Bank? | Downstream Renderer Behavior |
|---|---|---|---|
| `fixed` | **Yes** (invariant form caption/header/legal print) | **Yes** — ONLY after privacy sanitization & invariance/review clearance | Sampled as generic blank-form caption/header/legal prose |
| `issuer` | **Yes** (structural chrome for `brand_logo` / `carrier_header_info` / `form_code_stamp`) | **NEVER** (carrier-identifying stationery) | Synthesizer generates synthetic carrier brand, address & form code |
| `counter` (e.g., page `1 of 3`) | **Layout box/placement YES**; digit tokens excluded from static prose text | **NEVER** | Renderer dynamically computes `"Page {i} of {N}"` from generated multi-page packet |
| `status` (e.g., `COPY`, `ORIGINAL`, `DRAFT`) | **Layout box/placement YES** | **NEVER** | Renderer dynamically prints issue/copy status from packet metadata |
| `notice` (e.g., `Continued on next page`) | **Layout box/placement YES** (and excluded from `cargo_logical_records`) | **NEVER** verbatim with shipment artifacts | Renderer dynamically emits continuation cue iff `page_index < n_pages - 1` |
| `entry` | **No** (entered shipment data — Clerk layer) | **NEVER** | Written by Step-3 Clerk into blank form |
| `unresolved` | **Masked** (`n_static_lines_bucket = null`, `caption_h_norm = null` on that region) | **NEVER** | Region slot geometry/role may remain supervised if resolved; caption scalars masked |

*Note on `page_number` regions:* A `page_number` region containing `"Page 1 of 3"` (where `"Page "`/`" of "` is `fixed` and digits are `counter`, or the whole line is `counter`) is **NOT** a contradiction or page blocker — its `box_norm_canonical`, `borders`, `region_kind`, `semantic_role="page_number"`, and `caption_placement` train `FlowV7DiT` cleanly, while its text is dynamically rendered.

---

## A5. Stage-3 Gold Promotion Policy: Hard Page Blockers vs. Per-Slot Loss Masking

`Unified FlowV7DiT` is trained with **per-field and per-slot `[UNLABELED]` loss masks** (for continuous OT-CFM coordinates/heights, discrete CTMC heads, and CFG-droppable page controls). Stage 3 export MUST therefore distinguish **whole-page blockers** from **benign partial unknowns** so clean real layouts are never discarded over a single scanned-page unknown.

### A5.1 Hard Page Blockers (Page MUST Stay `training_approved: false` / Review Queue)
A page is **blocked from `FlowV7DiT` training** if ANY of the following holds:
1. **Provenance / Split / Privacy Violation:** Any hash mismatch, unverified receipt, `raster_only` / `local_only` / `fixed_only` scope, or membership in `validation`, `acceptance_reserve`, or `transfer_reserve`.
2. **Scope / Transport Rejection:** Confirmed non-ocean transport (`transport ∈ {"road", "air", "other"}`), non-B/L page (`page_role == "other"`), or unresolved `page_index == 0` mis-staging (`continuation_rider` / `legal_terms` on cover).
3. **Unrecoverable Image / Parse Failure:** `reader_errors != []`, incomplete/duplicate native OCR line partition (`< 100%` of nonblank native indices), `bow_curvature_norm > 0.005`, or unresolved LSD-vs-Radon skew disagreement `> 0.50°`.
4. **Unresolved Structural Geometry or Region Integrity Failure (post Stage-2 refinement):**
   - `> 52` regions (slot overflow — never silently truncate!),
   - Any collapsed (`x2 <= x1` or `y2 <= y1`) or out-of-frame box,
   - Any unresolved non-sidebar overlap (`intersection / min_area > 0.05`) or owned OCR polygon center outside its assigned region,
   - Any region still flagged `fragment`, `compound`, or `artifact` (or unresolved Tier-2 table-anchor duplication),
   - `form_style == "borderless_overlay"` contradicting corroborated drawn borders/dividers (`form_style:borderless_with_measured_rules`).

### A5.2 Benign Partial Unknowns (SAFE TO PROMOTE Page With Explicit `[UNLABELED]` Loss Mask!)
If a page clears all Hard Page Blockers in A5.1, it **IS eligible for `training_approved: true`** even when one or more of the following fields remain `null` / `"unresolved"` — **provided the exact boolean mask is exported alongside the tensor target**:
1. **Page-Level Controls & Global Attributes:**
   - `base_font_family = null` (scanned pages, opaque `CIDFont+F*`/`fon0`, CJK, or no strict majority — masked in the `[PAGE]` CTMC font head!).
   - `doc_type`, `negotiability`, `carrier_tier`, or `capture_profile = null` (especially on `continuation_rider` / `legal_terms` pages where page-local visual evidence cannot establish cover attributes — passed via CFG null-conditioning token, or inherited strictly from a verified Page-0 cover of the same bill with explicit provenance `source = "bill_cover_inherited"`!).
   - `default_border_weight = null` (masked in `[PAGE]` CTMC border-weight head).
2. **Per-Region Slot Attributes (Masked Only on That Specific Head of Slot `m`):**
   - `caption_h_norm = null` (e.g., scanned mixed-only region with no uncrossed PDF run height).
   - `n_static_lines_bucket = null` (single region containing an `unresolved` line whose box/role/borders are otherwise verified).
   - Single `borders.<side> = null` (edge obscured by heavy stamp/fold/punch-hole) or `fill_style = null`.
   - `orientation = null` (rare `rotated_cw_90` / `rotated_180` region).
   - Individual region `semantic_role = null` or `region_kind = null` (up to a strict page cap — e.g., `<= 2` unresolved non-core region slots per page; if core cover roles like `shipper`/`consignee`/`cargo_canvas` are disputed/unresolved, hold the page in review!).
3. **Per-Table Column Track Attributes:**
   - A single column's `hdr_left_divider = null` or `body_left_divider = null` (obscured divider) or an unresolved secondary table track (`container_columns` / `freight_columns` = `null` → all 7 slots of that table masked `[UNLABELED]`, distinct from `[]` = `[UNUSED]`!).
4. **Clerk-Only Downstream Fields (NEVER Block `FlowV7DiT` Promotion!):**
   - Unresolved `cargo_logical_records` continuation flags (`continuation = null`), unresolved `gold_r35_target`, or incomplete `clerk_style_fingerprint` do **not** affect BlankForm layout geometry and MUST NOT hold back a clean page from `FlowV7DiT` BlankForm training. (They remain separately gated for Step-3 Clerk training later!)

### A5.3 Explicit Training-Lane Manifest Field (`development` vs. `known_form`)
Every promoted Stage-3 record MUST carry its immutable `annotation_lane` (`development | known_form | sparse_review`) and `split_group_id` / `isolation_group_id`:
- **`development` lane (`566` bill starts / `853` primary pages):** 100% form-disjoint AND shipment-disjoint from `validation`, `acceptance_reserve`, and `transfer_reserve`. Used as the strict unseen-form baseline for **Gate 3 (Distributional Realism `AUC <= 0.65`)** and **Gate 4 (Anti-Memorization Hungarian Box-IoU)**.
- **`known_form` lane (`1,358` bill starts / `2,907` primary pages):** Strictly shipment-disjoint from all held-out sets, sharing carrier form structure with major carriers also seen in Val/Ext. Promoted into the same gold format with `annotation_lane = "known_form"` so `FlowV7DiT` can run both controlled `development`-only ablations and full-pool (`development + known_form`) carrier-coverage training cleanly without any silent leakage.
