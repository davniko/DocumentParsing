# 05 — Dual-Topology Realizer & Geometric Hardening (Upgrade B)

While Upgrade A ([`MacroLayoutFlow`](file:///d:/Projects/DocumentParsing/docs/macro-layout-generation/04-flow-matching-and-macro-layout-flow.md)) fixes **what blueprints get generated**, Upgrade B ([`realizer.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/realizer.py) + [`zone_mix.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/zone_mix.py)) fixes **how every blueprint is translated into a realistic, leak-free, Gate-0 + Gate-B verified OCR document**.

This guide documents the exact forensic bottlenecks that motivated Upgrade B, walks through the Dual-Topology architecture and placement math, explains every purity invariant, and summarizes the measured before/after benchmark evidence.

---

## 1. Diagnosis First: The 4 Realizer Bottlenecks Exposed by Forensic Probing

A generative layout model is only as realistic as the realizer that turns its macro zone coordinates into PaddleOCR `(text, bbox)` streams. Before writing Upgrade B, we ran a 4-probe audit across our `600` real training B/Ls, `150` strictly unseen Gate-2 boutique B/Ls, and Track 3 CVAE v2 outputs, exposing **four concrete bottlenecks** in the original Quadrant-Atomic Realizer:

| # | Bottleneck in Original Realizer | Quantitative Evidence | Downstream Impact |
|---|---|---|---|
| **1** | **Non-quadrant donor exclusion** | `278 / 600` (`46.3%`) of `real-train` B/Ls and **`38%` of unseen Gate-2 boutiques** have NO zero-crossing central vertical gutter (wide top banners, top-left/top-center B/L numbers, full-width party headers). The original realizer required `has_clean_quadrant == True`, discarding all of them! | Cap on Gate A unseen boutique coverage; systematic under-representation of open-text / FIATA / boutique forwarder forms. |
| **2** | **Unaligned upper baselines & independent vertical scaling** | Left upper block (`Donor A`) and right upper block (`Donor B`) computed independent vertical compression scales and independent top offsets. | Caused cross-column vertical stagger (`row_ymid_diff` drift and depressed `same_line_rate` on Gate 1). |
| **3** | **Width inflation & bottom-pinned footer stretching** | `max_x_scale = 1.08` inflated narrow boutique OCR tokens; `max_spacing_y_scale = 1.15` stretched compact lower frames all the way down to `y = 0.982`; canvas was hard-coded to `1654 × 2339` (`aspect = 0.707`). | Distorted `box_w_p90`, eliminated Letter/wide-form aspect ratios (`sd = 0.000`), and pushed `dates_issue` out of authentic mid-lower positions (CVAE's weakest Gate C role). |
| **4** | **Residual exporter country code leaks** | `0.5–1.0%` of documents contained multi-line or standalone `COUNTRY CODE: XX` lines inside Donor C's cargo/footer that mismatched Donor A's shipper ISO2 country (`Gate B = 99.48%` instead of `100.00%`). | Prevented exact `100.00%` Gate B forensic purity. |

Upgrade B addresses **all four** bottlenecks inside a single clean, fail-closed pipeline that remains 100% compatible with both `MacroLayoutCVAE` and `MacroLayoutFlow` blueprints.

---

## 2. End-to-End Dual-Topology Realization Flow

```mermaid
flowchart TD
    BP["MacroLayoutBlueprint (upper_topology, page_aspect_ratio, zones, cargo_columns, logo_rect)"] --> DISP{"enable_unified_upper_topology AND upper_topology == unified_upper?"}

    DISP -->|"No (quadrant_split, 51.4%)"| QPICK["_pick_compatible_quadrant_donors: (Donor A Left+Route, Donor B Banner+Right/BL, Donor C Lower)"]
    DISP -->|"Yes (unified_upper, 48.6%)"| UPICK["_pick_compatible_unified_pair: (Full-Upper Donor A [70% non-quad preference], Donor C Lower)"]

    QPICK --> QCHK["Pre-Placement Guards: clean quadrants + seam, optional-party ownership, negotiability, font-height 0.82..1.22, brand/corridor/freight/country checks"]
    UPICK --> UCHK["Pre-Placement Guards: clean horizontal seams, optional-party ownership, font-height 0.82..1.22, brand/corridor/freight/country checks"]

    QCHK --> QPLACE["3-Donor Placement on Learned Aspect Canvas: Header Banner -> Unified shared_upper_y_scale & Pitch-Snapped Top Baselines (Left A + Right B) -> Route Band A"]
    UCHK --> UPLACE["2-Donor Placement on Learned Aspect Canvas: Intact Full Upper Block A across [left_margin, right_margin] (no forced central gutter)"]

    QPLACE --> LOWER["_place_unified_lower_frame: 5-Column Cargo Warp (top 72%) + Natural Footer Span (y_scale <= 1.00, scale_x <= 1.00)"]
    UPLACE --> LOWER

    LOWER --> FIN["_finalize_realized_pages: Donor Party Leak Check -> Stale Literal & Multi-Line Country Rewriting -> Rectangle Sort -> OCR Noise & Coherent Affine Jitter"]
    FIN --> PURITY["Fail-Closed Gate-B & Gate-0: 0 Collisions, 0 Dup Headers, 0 Rider B/L Conflicts, 0 Exporter Country Conflicts, Brand/Corridor/Negotiability, 100% Grounding"]
    PURITY -->|"Pass"| OUT["Verified Training Record (100.00% Gate B Clean)"]
    PURITY -->|"Any Failure (retry up to 32x)"| DISP
```

---

## 3. Topology Dispatch & Donor Compatibility Algebra

### 3.1 How Real Layouts Are Labeled (`extractor.py`)
During blueprint extraction ([`extractor.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/extractor.py)), every real B/L is tested with `find_clean_quadrant()`:
- If Page 0 admits a clean horizontal cargo seam AND a clean vertical upper gutter with zero crossing OCR boxes (`57.6%` of our `1,217` extracted corpus = `701` docs), it is labeled **`upper_topology = "quadrant_split"`**.
- Otherwise (`42.4%` = `516` docs: wide carrier banners, top-left/top-center B/L numbers, full-width boxed grids, or boutique forwarder layouts where upper text spans the page midline), it is labeled **`upper_topology = "unified_upper"`**.

`MacroLayoutFlow` learns this topology jointly with all `145` geometric coordinates and `page_aspect_ratio` (`vec[146] = is_unified_upper`). At realization time, `realize_macro_blueprint()` inspects `blueprint.upper_topology` and dispatches directly to the matching branch (retaining up to `max_attempts_per_blueprint = 32` retries before returning `None`).

### 3.2 Compatibility Rules (`_pick_lower_donor`, `_pick_compatible_quadrant_donors`, `_pick_compatible_unified_pair`)

Both branches start by selecting **Donor C** (lower cargo table + footer + any multi-page riders) via `_pick_lower_donor()`:
1. Match `container_bucket` AND `page_bucket` AND vertical feasibility (`donor.lower_span_y <= avail_lower / 0.84`, where `avail_lower = max(0.36, 0.975 - min(seam_y, 0.50))`).
2. Relax `page_bucket` only if empty; relax `container_bucket` only if still empty (never violating vertical feasibility unless all donors exceed it).

Then **Donor A** (and **Donor B** for `quadrant_split`) must satisfy every structural and semantic compatibility invariant simultaneously:
- **Distinct Source Templates:** `donor_a.template_id != donor_c.template_id` (and `donor_b` distinct from both when available).
- **Carrier Brand Consistency:** `_brands_compatible(...)` forbids combining two mutually conflicting carrier logos/names (e.g., `MAERSK` upper with `MSC` lower), while allowing unbranded forwarder blocks to combine cleanly.
- **Negotiability Agreement:** Donor A, Donor B, Donor C, and `blueprint.condition.negotiability` must agree whenever known (preventing `"TO ORDER"` negotiable upper headers paired with `"SEA WAYBILL / NON-NEGOTIABLE"` lower footers).
- **Corridor / Egypt ACID Consistency:** If Donor C's lower half contains Egypt ACID or Egyptian port clauses, Donor A's destination corridor must be `"egypt"`.
- **Typography Compatibility:** Font-height ratio between donors must lie within `[min_font_height_ratio, max_font_height_ratio] = [0.82, 1.22]`, preventing jarring micro-font vs. giant-font mismatches.

#### Why `unified_upper` actively prefers non-quadrant donors (`70%` probability)
In `_pick_compatible_unified_pair()` ([`realizer.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/realizer.py#L552-L555)):

```python
non_quad = [d for d in a_cands if not d.has_clean_quadrant]
donor_a = rng.choice(non_quad) if non_quad and rng.random() < 0.70 else rng.choice(a_cands)
```

- Previously, the `~23%` clean-seam non-quadrant templates in `HybridTemplatePool` were **100% unreachable** by `MacroLayoutCVAE`.
- By actively routing `70%` of `unified_upper` realizations through those non-quadrant real donors (and `30%` through any clean-seam donor), Upgrade B unlocks authentic wide-header and top-left-B/L boutique layouts (such as Maersk wide-header and Intereuropa FIATA FBL forms confirmed in our visual PNG audit) while maintaining full donor diversity!

---

## 4. Branch 1 (`quadrant_split`) — Unified Upper Scaling & Pitch-Snapped Baselines

In `_realize_quadrant_split_attempt()` ([`realizer.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/realizer.py#L1006-L1145)), three real donors supply four atomic upper blocks plus the lower half:
- **Donor B:** `header_banner` (optional top banner) + `right_b` (B/L number, references, booking #, carrier header)
- **Donor A:** `left_a` (Shipper, Consignee, Notify Party) + `route_a` (Vessel, Voyage, POL, POD, Place of Receipt/Delivery)
- **Donor C:** `lower_c` (Cargo header, container/goods table, totals, freight, Place/Date of Issue, signature) + multi-page riders `pages_c[1:]`

### Exact Geometry Mechanics

1. **Learned Page Canvas:**
   $$
   W_{\text{page}} = 1654.0, \qquad \alpha = \operatorname{clamp}(\text{blueprint.page\_aspect\_ratio},\; 0.64,\; 0.86), \qquad H_{\text{page}} = \operatorname{round}\!\left(\frac{W_{\text{page}}}{\alpha},\; 1\right)
   $$
   A tall narrow European A4 form ($\alpha \approx 0.68$) yields $1654 \times 2432$, standard A4 ($\alpha = 0.707$) yields $1654 \times 2339$, and US Letter / wide boutique forms ($\alpha \approx 0.77$) yield $1654 \times 2148$.
2. **Blueprint Structural Axes:**
   - `gutter_x` $\in [0.43, 0.58]$ from `blueprint.row_hints.gutter_x`
   - `left_margin` $\in [0.016, 0.055]$ from `blueprint.zones["shipper"].x1`
   - `right_margin` $\in [0.935, 0.984]$ from `max(blueprint.zones["bl_number"].x2, 0.945)`
   - `reserved_rects`: if `blueprint.aux_slots.logo_rect` is present, `_nudge_away_from_reserved()` shifts colliding blocks outside the logo box with a `0.008` horizontal or `0.006` vertical margin.
3. **Shared Upper Vertical Scale (Upgrade B Fix #2):**
   Instead of compressing `left_a` and `right_b` independently, we compute a single vertical space budget `col_avail = party_max_y - col_top` and apply the **same** compression factor to both columns:
   $$
   s_{\text{left}} = \min\!\left(1.0,\; \frac{\text{col\_avail}}{h_{\text{left}}^{\text{nat}}}\right),
   \qquad
   s_{\text{right}} = \min\!\left(1.0,\; \frac{\text{col\_avail}}{h_{\text{right}}^{\text{nat}}}\right),
   \qquad
   s_{\text{upper}} = \max\!\Big(0.84,\; \min(s_{\text{left}},\, s_{\text{right}})\Big)
   $$
   If either column requires compression steeper than `min_spacing_y_scale = 0.84`, the attempt fails cleanly and retries a better-fitting donor triple.
4. **Pitch-Snapped Top Baselines (Upgrade B Fix #2):**
   Let $y_{\text{left}}$ be the left column's top start coordinate and $p_{\text{left}} = \text{median\_row\_pitch}(\text{left\_a}) \cdot s_{\text{upper}}$ be its scaled row pitch (computed by `_estimate_median_row_pitch()`).
   - For standard top-right B/L layouts: `right_start = min(col_top + right_slack, left_start)` — **locking left and right column top baselines identically!**
   - When `blueprint.aux_slots.bl_placement == "mid_right"` and vertical slack allows: we quantize the downward shift to an **exact integer multiple of the left row pitch**:
     $$
     n_{\text{rows}} = \operatorname{round}\!\left(\frac{\text{raw\_shift}}{\max(p_{\text{left}}, 0.010)}\right), \qquad y_{\text{right}} = \min\!\big(\text{col\_top} + \text{right\_slack},\; y_{\text{left}} + n_{\text{rows}} \cdot p_{\text{left}}\big)
     $$
   This keeps cross-column text rows on aligned horizontal baselines rather than introducing arbitrary fractional stagger!
5. **Route Band:** Placed full-width across `[left_margin, right_margin]` starting at `max(left_end, right_end) + zone_gap_norm` (`0.007`), with `route_y_scale <= 1.00`.

---

## 5. Branch 2 (`unified_upper`) — 2-Donor Wide-Banner & Non-Quadrant Realization

In `_realize_unified_upper_attempt()` ([`realizer.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/realizer.py#L701-L876)), we do **not** split Donor A along any vertical gutter:

1. **Intact Upper Extraction:** Slice all Page-0 regions of Donor A strictly above its clean horizontal cargo seam (`y_mid / ph_a < seam_a`). Every party block, wide carrier masthead, top-left B/L box, and vessel/route grid stays in its exact native 2D arrangement!
2. **Exact Optional-Party Seam Ownership:** For `deliveryAgent` and `forwardingAgent`, `_check_party_side()` verifies whether the party lies strictly in `"upper"` of Donor A or `"lower"` of Donor C. Any `"ambiguous"` split or dual-ownership collision (`sa == "upper" and sc == "lower"`) fails closed immediately.
3. **Target Assembly:** `_merge_canonical_target(target_a, target_a, target_c, opt_owners)` takes B/L numbers, negotiability, parties, route, and vessel/voyage from Donor A; containers, goods, freight, dates, totals, and place of issue from Donor C; and validates the merged payload through strict Pydantic schema + `validated.canonical_target()`.
4. **Blueprint-Guided Placement:** Maps `upper_items` cleanly onto the learned aspect-ratio canvas `[left_margin, right_margin]` starting at `top_y` $\in [0.012, 0.040]$ with `u_y_scale <= 1.00` (never stretched!), followed by Donor C's lower frame at `lower_start_y` guided by `blueprint.row_hints.seam_y`.

---

## 6. Shared Geometry Engine: Atomic Placement, `max_x_scale = 1.00`, Natural Footer & Cargo Warp

Both topology branches share two core placement primitives:

### 6.1 `_place_atomic_block()` — Never Crush, Never Artificially Stretch
- **Horizontal scaling (`scale_x`):** Bounded strictly inside `[min_x_scale, max_x_scale] = [0.78, 1.00]`.
  - If the donor block is slightly wider than `avail_w`, it shrinks gently down to `0.78` (failing closed if narrower than `0.78`, preventing squished overlapping columns).
  - Crucially, **`max_x_scale = 1.00`** (reduced from CVAE v2's `1.08`): narrow boutique OCR boxes are **never** inflated horizontally to fill extra whitespace!
- **Font height scaling (`font_scale`):** Gently nudges box height toward the blueprint zone's `font_height_norm`, tightly clamped to `[0.95, 1.05]` so native OCR typography stays authentic.
- **Alignment:** Honors `ref_zone.align` (`"left"`, `"center"`, `"right"`) on banners when `allow_align = True`, distributing horizontal slack naturally.

### 6.2 `_place_unified_lower_frame()` — 5-Column Cargo Warp + Natural Footer Preservation
1. **Footer Protection Cutoff (`72%` Rule):** Splits Donor C's lower frame at `footer_cutoff_y = sy1 + 0.72 * natural_h`:
   - **Top 72% (`cargo_rows`):** Gently warped horizontally by `_adjust_cargo_column_x()` toward the blueprint's learned 5-column sub-grid (`marks, pkgs, desc, weight, volume`) using piecewise-linear knot interpolation blended **`65%` donor knots + `35%` blueprint knots** (`np.interp`). This creates authentic new column widths without scrambling multi-word descriptions or container rows.
   - **Bottom 28% (`footer_rows`):** Kept strictly unwarped horizontally so `Place of Issue`, `Date of Issue`, `Payable at`, and carrier signature columns preserve exact native alignment!
2. **Natural Lower Vertical Span (Upgrade B Fix #3):**
   $$
   y_{\text{scale}} = \operatorname{clamp}\!\left(\frac{0.982 - y_{\text{start}}}{h_{\text{lower}}^{\text{nat}}},\;\; 0.84,\;\; \mathbf{1.00}\right)
   $$
   Because `max_spacing_y_scale` is capped at **`1.00`** (down from `1.15`), a compact 1-container lower frame that naturally ends at `y = 0.83` stays at `y = 0.83` instead of being stretched to `y = 0.982`! That single fix restored realistic `dates_issue` spatial coordinates (`dates_issue` Gate C F1 jumped **`0.5155 → 0.5474`** at `n=200` and **`0.6667`** at full pool!).

---

## 7. Shared Finalization & Fail-Closed Purity Contract (`_finalize_realized_pages`)

Every realized document—whether `quadrant_split` or `unified_upper`—must pass a single uncompromising finalization gauntlet ([`realizer.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/realizer.py#L558-L699)) before it is emitted:

1. **Cross-Donor Party Leak Guard (`_lower_has_donor_party_leak`):** Verifies that none of Donor C's original shipper/consignee/notify names leaked into the lower frame or rider pages (and for `quadrant_split`, verifies none of Donor B's party names leaked into `right_regs`).
2. **Stale Literal & Multi-Line Country Rewriting (`_rewrite_stale_literals`):**
   - Replaces Donor C's stale `billOfLadingNumber`, `vesselName`, `voyageNumber`, `portOfLoading`, and `placeOfIssue` references across Page 0 lower + all rider pages with the merged target's exact values.
   - Rewrites Egypt/customs `EXPORTER COUNTRY CODE: XX`, standalone `COUNTRY CODE: XX`, `EXPORTER REGISTRATION COUNTRY: <NAME>`, and `VAT ID OF <COUNTRY> CONSIGNEE: XX` strings to match Donor A's shipper/consignee ISO2 country via our canonical country registry.
3. **Reading-Order Sorting & Structural Validation:** Sorts Page 0 and every rider page via `rectangle_order()` and runs `validate(pages_tuple)`.
4. **Optional Noise & Calibrated Affine Jitter:** Applies `PaddleOcrBoxNoisePolicy` (when configured) and `PaddleLayoutJitterPolicy` (global page scale `0.92–1.05`, tiny skew `±0.3°` with `40%` zero-angle probability, margin translation `±4.5%`, micro-jitter `0.0005`).
5. **9-Check Built-In Fail-Closed Gate B & Gate 0 Guards:** Rejects the sample immediately (`return None`) if **any** check triggers:
   - `has_severe_box_collision(pages[0])` — zero severe OCR box overlaps
   - `has_duplicate_cargo_header(pages[0])` — zero duplicated table headers across seams
   - `has_rider_bl_conflict(pages, host_bl)` — every rider page header prints the exact host B/L number
   - `has_exporter_country_conflict(pages, host_shipper_iso2)` — **new Upgrade B guard** verifying zero remaining exporter country mismatches via canonical ISO2 resolution ([`zone_mix.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/zone_mix.py#L229-L245))
   - Multi-brand check (`len(_detect_brands(full_text)) < 2`)
   - Egypt ACID corridor check (non-Egypt target cannot contain ACID/Egypt cues)
   - Negotiability footer check (negotiable target cannot print `"SEA WAYBILL / NON-NEGOTIABLE"`, and vice versa)
   - `verify_target_grounding(raw_text, merged_target)` — **100% of canonical JSON fields must be verbatim-grounded in the serialized OCR text**!

---

## 8. Measured Before/After Impact & Slice Diagnostics

### 8.1 Before (CVAE v2 Realizer) vs. After (Upgrade B Dual-Topology Realizer)

| Metric | CVAE v2 Realizer (`quadrant_split` only) | Upgrade B Dual-Topology Realizer (`Macro-Flow`) | Real-Train / Gate-2 Reference |
|---|---:|---:|---|
| Realization Accept Rate | `383 / 650` (`58.9%`) | **`399 / 650` (`61.4%`)** | — |
| Upper Topology Coverage | `100%` `quadrant_split` / `0%` `unified_upper` | **`51.4%` `quadrant_split` / `48.6%` `unified_upper`** | `57.6%` / `42.4%` in `1,217` real blueprints |
| Page Aspect Ratio (`sd`) | `0.000` (fixed `0.707`) | **`0.032`** (`[0.653, 0.711, 0.757]`) | Real-Train `0.038` / Gate-2 `0.063` |
| `dy1_prev_abs_mean` (line spacing) | `0.0102` (`z = -0.20`) | **`0.0105` (`z = -0.04`)** | Real-Train `0.0106` |
| `box_h_p50` (median OCR height) | `0.0096` | **`0.0096` (`z = +0.06`)** | Real-Train `0.0095` |
| `dh_prev_abs_mean` (height consistency) | `0.0027` | **`0.0028` (`z = +0.03`)** | Real-Train `0.0027` |
| Gate B Clean Rate (`9` forensic checks) | `99.48%` (`2` exporter-country leaks / `383`) | **`100.00%` (`0` violations / `399`)** | — |
| Within-Layout Diversity (Gate 1) | `0.584` | **`0.598` (#1 of 7 arms)** | Real-Train `0.572` |
| Full-Pool Gate A Unseen Boutique (`>= 0.75`) | `6.7%` (`+0.0120 dSim`) | **`7.3%` (`+0.0126 dSim`, `39.3%` improved)** | Base-only `4.7%` |

### 8.2 Slice-Level Evidence: Why Combining Both Topologies Beats Either Alone

We benchmarked `Flow-Quad` (`quadrant_split` only), `Flow-Unif` (`unified_upper` only), and their combination `Flow-ALL` at matched `n=190` against real ground-truth slices:

| Slice | `p0` Regions | `row_ymid_diff` | Gate 1 AUC ↓ | Gate 1 Div ↑ | Gate A `dUnc` ↓ | Gate C Macro-F1 ↑ | Key Strength |
|---|---:|---:|---:|---:|---:|---:|---|
| *Real-Train (`quad` / `non-quad`)* | *`118.4` / `113.4`* | *`0.0036` / `0.0040`* | — | *`0.572`* | — | — | *Ground-truth reference (`68%` 2+ pages)* |
| *Gate-2 Unseen Boutique (`n=150`)* | *`100.3` (med `98.0`)* | — | — | — | — | — | *Target distribution (`61.3%` 1-page)* |
| `Flow-Quad` only (`n=190`) | `105.6` | `0.0046` | `0.8026` | `0.5845` | `-6.67 pp` | `0.5050` | Strong `notify` (`0.247`), `route` (`0.616`), `30%` Gate-A improved |
| `Flow-Unif` only (`n=190`) | `97.7` | `0.0049` | `0.7822` | **`0.6035`** | `-5.33 pp` | `0.5194` | Strong `bl_no` (`0.707`), `dates_issue` (`0.552`), `consignee` (`0.437`), exact Gate-2 `p0` match |
| **`Flow-ALL` (51% Quad + 49% Unif)** | `100.2` | `0.0047` | **`0.7706`** | `0.5997` | **`-7.33 pp`** | **`0.5301`** | **Beats BOTH individual topologies on Gate 1, Gate A, and Gate C simultaneously!** |

**Two honest engineering observations from this probe:**
1. **Density Trade-Off (`regions_p0`):** Because `Flow-Unif` prioritizes sparse non-quadrant boutique donors (`p0 = 97.7`, closely mirroring unseen Gate-2 boutiques at `100.3`), it diverges slightly from the dense multi-page `real-train` reference (`p0 = 116.1`). That single feature accounts for almost the entire `+0.024` Gate 1 AUC difference vs. CVAE at `n=200` (`0.8265` vs `0.8023`), while driving the all-time high Diversity (`0.598`) and Gate A `>= 0.75` coverage (`7.3%`). If a future run prioritizes dense liner parity over boutique sparsity, lowering the `0.70` non-quadrant preference or conditioning on more `2plus_page` targets shifts `p0` back up immediately.
2. **Residual `+0.0009` `row_ymid_diff`:** Both realizer topologies inherit a `~0.0009` shift in `row_ymid_diff` (`0.0038 → 0.0047`) from `PaddleLayoutJitterPolicy`'s `±0.3°` global page rotation (the exact same shift observed on `Base R34` and `CVAE`), not from unaligned donor placement.

---

## 9. `RealizationConfig` Reference

Defined in [`realizer.py`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/realizer.py#L102-L121):

| Field | Default | Purpose |
|---|---:|---|
| `min_font_scale` / `max_font_scale` | `0.95` / `1.05` | Tightly bounds OCR box height scaling toward blueprint `font_height_norm`. |
| `min_x_scale` / `max_x_scale` | `0.78` / **`1.00`** | Prevents horizontal column crushes (`< 0.78`) and forbids boutique box stretching (`> 1.00`). |
| `min_spacing_y_scale` / `max_spacing_y_scale` | `0.84` / **`1.00`** | Allows modest vertical compaction (`>= 0.84`) while preserving natural compact footer heights (`<= 1.00`). |
| `min_font_height_ratio` / `max_font_height_ratio` | `0.82` / `1.22` | Rejects donor pairs whose native OCR font sizes clash. |
| `min_box_width_px` / `min_box_height_px` | `4.0` / `4.0` | Floor in pixel coordinates to avoid degenerate zero-area OCR regions. |
| `zone_gap_norm` | `0.007` | Minimum vertical clearance between stacked atomic blocks (banner, upper columns, route, lower seam). |
| `max_attempts_per_blueprint` | `32` | Fail-closed retry budget per blueprint before skipping cleanly. |
| `avoid_logo_stamp_overlap` | `True` | Nudges upper blocks cleanly around `blueprint.aux_slots.logo_rect`. |
| `align_cargo_columns` | `True` | Enables the `65% / 35%` piecewise-linear 5-column cargo table warp on the top `72%` of the lower frame. |
| `enable_unified_upper_topology` | `True` | Dispatches `upper_topology == "unified_upper"` blueprints to the 2-donor branch; set `False` to force legacy 3-donor `quadrant_split` only. |
