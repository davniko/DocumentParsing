# 01 — Dataset Preparation, Silver Labeling, Visual Cell Extraction, and Blueprint Schema

A generative layout model is only as diverse and leak-free as the real layouts it learns from. This document details how we assemble `1,217` strictly leak-free real Bill of Lading (B/L) layouts, how visual form structure is extracted from raw PNG rasters, and how each page is encoded into a fixed-length vector for training.

---

## 1. Corpus Sources & Strict Leak-Free Governance

Our real-document corpus is partitioned into **four mutually disjoint pools** so that neither the layout generator nor its real-OCR donor pool can ever leak into our validation panels:

| Pool | Count | Label Source | Purpose | Governance File |
|---|---:|---|---|---|
| **Safe Gold Real-Train** | `490` | Human-reviewed gold R33 JSON | Blueprint training (`1.5×` sample weight) & real-oneshot donor pool | Excluded against [`eval-strata.json`](file:///d:/Projects/DocumentParsing/data/curated/staging/template-pilot-v1/eval-strata.json) (`heldout_unseen`, `val_novel`, `val_seen`) |
| **R33 Silver Mining Pool** | `885` → **`727` accepted** | R33 `final-adapter` (`step-1188`) + strict Gate-0 filter | Blueprint training (`1.0×` sample weight) with 200-DPI PNG visual form cells | [`corpus-splits.json`](file:///d:/Projects/DocumentParsing/data/curated/staging/macro-layout-pilot-v1/corpus-splits.json) (`mining_pdf_ids`) |
| **Option-A Real Eval Panel** | `170` (`60` val + `110` heldout) | Human-reviewed gold R33 JSON | Strictly held-out T5Gemma-2 & Gate C TSTR unseen-real evaluation (`cos < 0.85` from train) | [`eval-strata.json`](file:///d:/Projects/DocumentParsing/data/curated/staging/template-pilot-v1/eval-strata.json) |
| **Gate-2 Unseen Boutique Panel** | `150` | Unlabeled raw PaddleOCR PDFs | Strictly held-out Gate A nearest-neighbor layout coverage benchmark | [`corpus-splits.json`](file:///d:/Projects/DocumentParsing/data/curated/staging/macro-layout-pilot-v1/corpus-splits.json) (`gate2_selected_pdf_ids`) |

**Why mine `885` unlabeled real B/Ls when we already have `490` gold docs?**
- The `490` gold docs are dominated by repeat major ocean liners (`MAERSK`, `MSC`, `CMA CGM`, `HAPAG-LLOYD`, `COSCO`).
- Our `1,918`-PDF real archive (`artifacts/paddle-ocr/filtered-bl-swb-max5-1918-ppocr6-v1/`) contains hundreds of **boutique forwarder House B/Ls (HBLs)** and regional liners—plus **200-DPI PNG page rasters** (which the older anonymized gold JSONL does not carry!).
- Adding `727` silver real docs expanded our real layout training set by **`2.48×`** (`490 → 1,217`) and supplied **`375` forwarder HBLs**, **`90` regional liners**, and **`670` ruled-grid** visual form annotations.

---

## 2. How R33 Silver Labeling Works

[`scripts/infer_r33_silver_mining_pool.py`](file:///d:/Projects/DocumentParsing/scripts/infer_r33_silver_mining_pool.py) labels the `885` leak-free unlabeled real B/Ls using our strongest trained model (`r33-r64-local-e12-detached-mar1-smooth001-ipf9500-v1/final-adapter`, `94.28%` Composite F1):

1. **Input Parity:** Loads each document's PaddleOCR pages, enforces reading order via `rectangle_order`, and serializes exact `PageBudget(6144)` centroid text (`positionedText6144`).
2. **Accelerated Deterministic Inference:** Merges LoRA adapters into base weights (`merge_and_unload()`), enables SDPA + TF32 in `bfloat16`, length-sorts prompts ascending into dynamic batches (`bs=8` short / `bs=4` long), and greedily decodes (`do_sample=False`, `max_new_tokens=2048`).
3. **Fail-Closed Gate-0 Acceptance Filter:** A silver prediction is accepted **only if ALL four checks pass**:
   - Valid JSON syntax (`96.1%` pass).
   - Strict `BillOfLadingR33DirectTarget` Pydantic validation (`84.8%` pass).
   - Non-empty `billOfLadingNumber`, `parties.shipper.name`, and `parties.consignee.name`.
   - **`verify_target_grounding == []` (`100%` of extracted values grounded in the OCR text)** (`82.1%` final acceptance → **`727 / 885`** silver B/Ls saved to [silver-mining-885.jsonl](file:///d:/Projects/DocumentParsing/artifacts/macro-layout-pilot-v1/silver-mining-885.jsonl)).

> [!NOTE]
> Even if a silver prediction had a tiny minor field imperfection (e.g., an address suffix), **we NEVER use silver JSON targets to train the KIE model directly**. Silver labels are used **solely** to locate the 10 macro bounding boxes on each unlabeled real page so the generative layout model learns the real form geometry. Every realized training sample gets its final ground truth strictly from verified gold/curated donor targets.

---

## 3. Visual Form-Cell & Logo/Stamp Extraction (`extractor.py`)

OCR boxes alone only tell us where *printed text* landed—they do not show empty padding inside a form box, ruled grid borders, carrier logos, or rubber stamps. [`detect_ruled_form_cells`](file:///d:/Projects/DocumentParsing/src/document_ocr/synthesis/direct_layout/macro_layout/extractor.py) extracts true visual structure directly from each silver document's 200-DPI Page-0 PNG raster using pure NumPy + PIL (**`76.6 ms/page`**, zero `cv2` dependency):

```mermaid
flowchart LR
    PNG["200-DPI Page-0 PNG"] --> BIN["Downsample <= 1000px + Adaptive Dark Ink Mask"]
    BIN --> HLINE["Horizontal Run-Length Projection (len >= 12% W)"]
    BIN --> VLINE["Vertical Run-Length Projection (len >= 8% H)"]
    HLINE --> CELLS["Elementary Form-Cell Assembly (up to 160 cells)"]
    VLINE --> CELLS
    HLINE --> ERASE["Erase Thin Gridlines (+/- 3px) + Mask OCR Text Boxes"]
    VLINE --> ERASE
    BIN --> ERASE
    ERASE --> BFS["Coarse 16x40 Density Grid BFS"]
    BFS --> LOGO["Top Band (y < 0.22): logo_rect"]
    BFS --> STAMP["Bottom Band (y > 0.65): stamp_rect"]
```

- **Form Style Classification:** Counts detected horizontal (`H`) and vertical (`V`) ruled lines to label each page as `ruled_grid` (`H >= 6, V >= 3`), `semi_ruled` (`H >= 3`), or `open_text`.
- **Visual Cell Snapping:** For each semantic OCR zone, `_snap_to_visual_cell` snaps the tight OCR text hull to an enclosing ruled form cell when the cell encloses `>= 75%` of the zone's OCR centroids, has area `<= 3.8×` raw hull area, and achieves `IoU >= 0.35`. Across the `1,217` gold+silver corpus, **`23.8%`** of all zones snap to true ruled cells (`logo_detected = 24.2%`, `stamp_detected = 20.5%`).
- **Optional PaddleX Hook:** `load_paddlex_layout_boxes` can also ingest external PaddleX `PP-DocLayout` JSON predictions (`table`, `seal`, `stamp`, `image`, `header_image`) when supplied via `--paddlex-root`.

---

## 4. Semantic 10-Zone Assignment & 5-Column Cargo Sub-Grid

Given a Page-0 OCR stream + gold/silver target:

1. **Cargo Seam & Footer Detection:** Locates the horizontal cargo seam `seam_y` via `find_clean_seam` (falling back to cargo banner captions in `[0.22, 0.62]`), the vertical upper gutter `gutter_x` in `[0.40, 0.60]` minimizing crossing boxes, and `footer_y` from footer captions/issue needles in `[0.66, 0.95]`.
2. **Needle & Caption Anchoring + Monotonic Party Bands:**
   - Below `seam_y`: splits cleanly into `cargo_header`, `cargo_body`, and `footer_issue`.
   - Above `seam_y`: matches target needles & captions for `header_banner`, `bl_number`, `shipper`, `consignee`, `notify`, `delivery_agent`, and `route_vessel`.
   - **Critical band integrity fix:** `route_min_y` is anchored strictly to lower-upper vessel/port rows (`cy >= 0.24`, ignoring high right-column `"Place of Receipt"` captions), and remaining left-column address lines are assigned strictly by **monotonic caption bands** (`y_shipper < y_consignee < y_notify < route_min_y`), preventing street addresses from detaching from their parent party box.
3. **Per-Zone Typography & Alignment:** Computes median normalized box height `font_height_norm`, median distinct-row vertical `line_pitch_norm`, and left/center/right `align` via edge-dispersion comparison.
4. **5-Column `CargoColumnSubGrid`:** Infers monotonic x-intervals for `marks`, `packages`, `description`, `gross_weight`, and `volume` from cargo headers, container/weight/volume value positions, and visual rules, guaranteeing strict ordering `marks_x1 < marks_x2 <= pkgs_x1 < ... < volume_x2` even on narrow scanned right margins.

---

## 5. Exact Feature Vector Specification (`schema.py`)

### A. `LayoutCondition` — `19-D` Conditioning Vector $c$

| Slice | Field | Values (One-Hot) | Dims |
|---|---|---|---:|
| `[0:4]` | `carrier_tier` | `major_liner`, `regional_liner`, `forwarder_hbl`, `unknown` | 4 |
| `[4:6]` | `page_bucket` | `1_page`, `2plus_page` | 2 |
| `[6:10]` | `container_bucket` | `0_ctr`, `1_ctr`, `2_4_ctr`, `5plus_ctr` | 4 |
| `[10:13]` | `negotiability` | `negotiable`, `non_negotiable`, `unknown` | 3 |
| `[13:16]` | `corridor` | `egypt_acid`, `uae`, `other` | 3 |
| `[16:19]` | `form_style` | `ruled_grid`, `semi_ruled`, `open_text` | 3 |
| **Total** | | | **19** |

### B. `MacroLayoutBlueprint` — `145-D` CVAE Vector $x$ (+ `3-D` Flow Extension = `148-D`)

| Slice | Group | Encoding | Dims |
|---|---|---|---:|
| `[0:10]` | Zone presence | Binary flags for the 10 zones (`header_banner`, `bl_number`, `shipper`, `consignee`, `notify`, `delivery_agent`, `route_vessel`, `cargo_header`, `cargo_body`, `footer_issue`) | 10 |
| `[10:70]` | Zone geometry + typography | `10 zones × 6`: `(cx, cy, width, height, font_h_scaled, line_pitch_scaled)` all in `[0, 1]` | 60 |
| `[70:100]` | Zone alignment | `10 zones × 3` one-hot (`left`, `center`, `right`) | 30 |
| `[100:110]` | 5-column cargo spans | `(marks_x1, marks_x2, pkgs_x1, pkgs_x2, desc_x1, desc_x2, weight_x1, weight_x2, volume_x1, volume_x2)` | 10 |
| `[110:113]` | Cargo table flags | `has_dedicated_seal_col`, `has_horizontal_rules`, `has_vertical_rules` | 3 |
| `[113:125]` | Aux placements | `notify_placement` (4) + `delivery_agent_placement` (4) + `bl_placement` (4) | 12 |
| `[125:136]` | Logo, stamp, rider | `logo_present` (1) + `logo_rect` (4) + `stamp_present` (1) + `stamp_rect` (4) + `has_rider_pages` (1) | 11 |
| `[136:139]` | Row hints (continuous) | `(gutter_x, seam_y, footer_y)` | 3 |
| `[139:145]` | Same-row zone pairs | 6 binary indicators for co-horizontal upper zone pairs | 6 |
| **CVAE Total** | `LAYOUT_VECTOR_DIM` | Used by `MacroLayoutCVAE` (`to_feature_vector`) | **145** |
| `[145:148]` | **Flow Extension (Upgrade A/B)** | `aspect_ratio_norm` (maps `[0.60, 0.90] → [0, 1]`), `is_unified_upper` (`0` = `quadrant_split`, `1` = `unified_upper`), `p0_density_norm` (`regions_p0 / 200`) | **+3 (148)** |

### C. Corpus Distribution (`1,217` Extracted Blueprints, `macro-layout-pilot-v2`)

- **Sources:** `490` gold + `727` silver (`visual_snapped_zones = 23.8%`, `logo = 24.2%`, `stamp = 20.5%`).
- **Carrier Tiers:** `major_liner = 752`, `forwarder_hbl = 375`, `regional_liner = 90`.
- **Form Styles:** `ruled_grid = 670`, `semi_ruled = 529`, `open_text = 18`.
- **B/L Placement:** `top_right = 637`, `mid_right = 516`, `top_center = 44`, `top_left = 20`.
- **Notify Placement:** `left_stack = 972`, `right_column = 210`, `absent = 32`, `bottom_left = 3`.
