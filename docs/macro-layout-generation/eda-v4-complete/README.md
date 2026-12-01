# Complete v4 Macro & Multi-Page Layout Dataset — Exploratory Data Analysis

> **Status:** Complete, 100% raster-snapped, copy-boundary-cleaned, and **zero-leakage verified** (`eval_170` overlap = `0`, `gate2_150` overlap = `0`).
>
> **Artifacts:** `artifacts/macro-layout-flow-v4/` (`page0-blueprints-v4.jsonl`, `continuation-blueprints-v4.jsonl`, `page-sequence-prior-v4.json`, `v4-dataset-manifest.json`).

---

## 1. Executive Summary (`v3 -> v4` Expansion)

| Metric | v3 Baseline | **v4 Complete** | Delta |
| :--- | ---: | ---: | ---: |
| **Leak-Free Page-0 Blueprints (`21` fine slots)** | 1,369 | **1,870** | **+501** (+36.6%) |
| **Leak-Free Continuation Pages (`p2..p5`, `14` slots)** | 1,348 | **1,724** | **+376** (+27.9%) |
| **Unique Multi-Page Documents (`>= 2p`)** | — | **1,248** | — |
| **Mean 21-Slot Visual-Cell Snapping Rate** | 33.1% | **41.2%** | **+8.1 pp** |
| **Post-OCR Copy-Boundary Trims Applied** | 0 | **134** | Eliminates triplicate cover contamination |
| **Eval-170 & Gate-2-150 Template Firewall** | Exact ID | **Exact SHA + 32x32 Visual + OCR Heading** | **0 leaks** |

### Document Page-Count Growth (`1p..5p`)

| Pages | v3 Docs | **v4 Docs** | Delta |
| :--- | ---: | ---: | ---: |
| `1p` | 438 | 622 | +184 |
| `2p` | 568 | 832 | +264 |
| `3p` | 315 | 370 | +55 |
| `4p` | 42 | 32 | -10 |
| `5p` | 6 | 14 | +8 |

![Corpus Composition and Page Counts](01_corpus_composition_and_page_counts.png)

---

## 2. Page-0 21-Fine-Slot Spatial Atlas & Visual Snapping

Upgrading `_snap_to_visual_cell` to allow compact elementary single-field boxes (`area <= 0.048`, `>= 80%` centroid enclosure) dramatically improved visual grid snapping across short single-line B/L fields (`port_of_loading`, `place_of_delivery`, `pre_carriage`, `booking_export_ref`, `declared_totals`):

| Fine Slot | v3 Snap % | **v4 Snap %** | Gain |
| :--- | ---: | ---: | ---: |
| `pre_carriage` | 6.9% | 32.5% | **+25.5%** |
| `port_of_loading` | 18.5% | 38.3% | **+19.8%** |
| `place_of_delivery` | 37.6% | 56.4% | **+18.7%** |
| `booking_export_ref` | 32.4% | 48.4% | **+16.0%** |
| `port_of_discharge` | 30.9% | 42.6% | **+11.6%** |
| `place_of_receipt` | 35.9% | 47.3% | **+11.4%** |
| `vessel_voyage` | 32.6% | 44.0% | **+11.4%** |
| `forwarding_agent` | 42.7% | 51.4% | **+8.7%** |

![Page-0 21-Slot Spatial Atlas](02_page0_21slot_spatial_atlas.png)

---

## 3. Page-0 Paper Geometry, Upper Topologies & 5-Column Cargo Grid

- **Paper aspect ratio (`p05 / p50 / p95`):** `[0.7067, 0.7071, 0.7727]` (sharp bimodal ISO A4 `0.707` + US Letter `0.773` + boutique tails).
- **Upper topology split:** `{'unified_upper': 864, 'quadrant_split': 1006}` (capturing both classic 2-column `quadrant_split` forms and wide-banner `unified_upper` boutique forms).

![Page-0 Geometry and Cargo Grid](03_page0_topology_aspect_and_margins.png)

---

## 4. Multi-Page Archetypes (`p2..p5`), Markov Transitions & Mid-Doc Legal Terms

Every subsequent page (`p2..p5`) was classified into one of `8` empirical archetypes and verified free of triplicate original-copy cover sheets:

| Continuation Archetype | Pages (`v4`) | Share | Two-Column Rate |
| :--- | ---: | ---: | ---: |
| `legal_terms` | 520 | 30.2% | 52.7% |
| `party_cargo_cont` | 348 | 20.2% | 26.1% |
| `goods_desc_cont` | 233 | 13.5% | 14.6% |
| `mixed_continuation` | 213 | 12.4% | 21.6% |
| `tabular_ctr_cargo` | 161 | 9.3% | 42.2% |
| `freight_schedule` | 149 | 8.6% | 11.4% |
| `sparse_overflow` | 95 | 5.5% | 0.0% |
| `container_list` | 5 | 0.3% | 80.0% |

- **Legal Terms Placement:** `{'Mid-Doc (before cargo/end)': 188, 'Trailing (last page)': 332}` — proving that `legal_terms` frequently appear **mid-document** (e.g., `p2 = legal_terms` followed by `p3 = goods_desc_cont` / `tabular_ctr_cargo`), validating Stage 2a (`PageSequencePrior`) + compositional zero-GT distractor insertion!

### Top 10 Observed Multi-Page Archetype Sequences

| Observed Sequence (`p2 -> ... -> pN`) | Documents |
| :--- | ---: |
| `legal_terms` | 176 |
| `mixed_continuation` | 159 |
| `goods_desc_cont` | 152 |
| `party_cargo_cont` | 149 |
| `legal_terms -> legal_terms` | 90 |
| `freight_schedule` | 77 |
| `tabular_ctr_cargo` | 70 |
| `legal_terms -> party_cargo_cont` | 64 |
| `sparse_overflow` | 47 |
| `party_cargo_cont -> legal_terms` | 28 |

![Multi-Page Archetypes and Transitions](04_multipage_archetype_transitions.png)

---

## 5. Cross-Page Geometric & Typographic Coupling (`Page 0 <-> Page k`)

Direct measurement across all `1,724` paired `(Page 0, Page k)` pages confirms why Stage 2b (`ContinuationPageDiTFlow`) explicitly conditions on `Page0StyleSummary` and strictly inherits Page 0's paper aspect ratio:

| Property | Pearson `r` (`p0 <-> pk`) | Mean Absolute Diff (`MAE`) |
| :--- | ---: | ---: |
| **Paper Aspect Ratio** | **`+0.7791`** | `0.00847` |
| **Left Frame Margin** | **`+0.6768`** | `0.01354` |
| **Right Frame Margin** | **`+0.4884`** | `0.03011` |
| **Median Font Height** | **`+0.5786`** | `0.00185` |

![Page 0 vs Page k Geometric Coupling](05_p0_vs_pk_geometric_coupling.png)

---

## 6. Continuation-Page 14-Slot Spatial Atlases

The `14` fine-grained continuation slots cleanly separate every structural regime across subsequent pages — including bilateral two-column `legal_clauses_col1` / `legal_clauses_col2` separation (`52.7%` of `legal_terms` pages), repeated header/B/L/page-number bands, continuation cargo headers & container list blocks, freight tariff tables, and end-of-document totals/signatures:

![Continuation 14-Slot Spatial Atlas](06_continuation_14slot_spatial_atlas.png)

---

## 7. Visual Form-Cell Snapping & Page Density Profiles

![Visual Snapping & Density](07_visual_cell_snapping_and_density_profiles.png)
