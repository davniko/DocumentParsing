# External forms for the step before the Clerk

## What the public labels support

**No corpus checked here demonstrates a ready-made set of real marine forms with jointly annotated stationery, writable space, assigned shipment facts and their occupied areas.** The most promising large source teaches where users can enter data. The most relevant shipping sources teach what was entered, on very few synthetic forms. The difference matters if a model needs to reason about how much of a cell will remain after composition.

One field on an issued bill can have four distinct rectangles.

1. The enclosing physical cell, possibly sharing sides with adjoining cells.
2. The static caption, which may be inside the cell or printed outside it.
3. The safe area for writing, which can be several disjoint subareas.
4. The ink occupied by this shipment. A short port name and a wrapped terminal address can occupy very different proportions of the same available space.

A fillable PDF widget is evidence about item 3. A labelled value box is evidence about item 4. Joining those two different datasets by field name would fabricate the missing pair. Physical structure, offer of a writing area, observed placement, and rendered OCR need separate labels, masks and tests.

## CommonForms inspected directly

[Paper](https://arxiv.org/html/2509.16506v1) and [implementation](https://github.com/jbarrow/commonforms) describe mining fillable PDFs from Common Crawl. The paper's approximate 55,000 forms are a document count. For acquisition, use the actual [configured repository](https://huggingface.co/datasets/jbarrow/CommonForms/blob/113eb31af48b24fadb7cfc38a4b87c82eaebadba/README.md) and [file listing](https://huggingface.co/datasets/jbarrow/CommonForms/tree/113eb31af48b24fadb7cfc38a4b87c82eaebadba/data). The registered splits sum to **486,954 pages**, with a declared download size of 153,336,406,972 bytes. The card declares Apache-2.0. That reports the publisher's tag. I have not independently resolved rights in the upstream sites' PDFs.

| Configured split | Pages | Registered shards | First 100 rows with no annotated widget | Text | CheckBox | Signature |
|---|---:|---:|---:|---:|---:|---:|
| train | 435,698 | 322 | 59 | 761 | 141 | 6 |
| valid | 18,195 | 12 | 58 | 631 | 293 | 4 |
| test | 33,061 | 24 | 56 | 747 | 202 | 7 |

I queried only public preview metadata for [train](https://datasets-server.huggingface.co/first-rows?dataset=jbarrow%2FCommonForms&config=default&split=train), [valid](https://datasets-server.huggingface.co/first-rows?dataset=jbarrow%2FCommonForms&config=default&split=valid) and [test](https://datasets-server.huggingface.co/first-rows?dataset=jbarrow%2FCommonForms&config=default&split=test). I counted each category ID at each row and checked pixel bounds under the COCO x, y, width, height convention. All 2,792 sampled boxes are in bounds. These sequential prefixes contain just 24, 13 and 16 distinct filename prefixes respectively, split on a hyphen. They are clustered convenience samples. The empty proportions cannot be extrapolated to all pages. No widget annotation is not reliable proof that a page lacks writable fields.

Two operational traps matter here.

* The [repository inventory](https://huggingface.co/api/datasets/jbarrow/CommonForms) also lists 19 files prefixed `val-`. The declared config selects `valid-*`, `train-*`, `test-*`. Do not sweep every Parquet into training. The relationship between the extra files and the configured data has not been established.
* On the first train row, two boxes at the same vertical coordinate and height start at x 285 and 453 with widths 157 and 703. The gap is 11 pixels. This shows why adjacent widget edges cannot simply become one shared wall. A common rule could lie between them, or the area could be unruled. The object schema supplies IDs, category, box, area, crowd flag and segmentation. It supplies no semantic caption, B/L role, typed parent, shared wall, cargo allocation or occupancy decision.

**Use selectively.** A visual area detector can learn widget localisation. A generator consuming only structured tokens could instead pretrain shared geometry representations with masked rectangle completion and relative alignment, provided each source retains its own geometry type. Derive approximate horizontal or vertical alignment from normalized positions and test stability to small coordinate perturbations. Do not give these relations the status of physical table or partition edges. Train marine roles, hierarchy, caption links, cargo spans and continuation on marine evidence. If the planned predictor does not consume an image or unordered areas and has no corresponding shared input or output, there is no immediate reason to download this archive or to transplant a detector's weights.

## Shipping sources checked against their metadata

### Hyperbots shipping set

The [publisher's card](https://huggingface.co/datasets/hyperbots-inc/synthetic-shipping-logistics-documents/blob/95323c1dcca758728041adb39b8efca790911e47/README.md) declares CC-BY-4.0, 120 single pages across six document types. I inspected every entry in the [B/L metadata](https://huggingface.co/datasets/hyperbots-inc/synthetic-shipping-logistics-documents/blob/95323c1dcca758728041adb39b8efca790911e47/data/bill_of_lading/metadata.jsonl).

* 20 images represent **10 synthetic bills**. Each has a clean and a damaged variant. All 20 twin pointers resolve. All are 744 by 1,052 pixels. Locale counts by image are US 8, AU 4, FR 2, UK 2, DE 2, AE 2. A locale tag does not establish a UAE import.
* Each variant has one sequence of field keys and one sequence of printed label strings across all ten bills. The field inventory covers bill reference and shipping date, three parties, vessel, both ports, freight terms, one container number, package count and total weight in kg. All 240 value rectangles are in bounds under the declared pixel corner convention. Each page has one serialized table with key, rows and box.
* Median normalized field height is 1.62% clean and 1.81% damaged. The publisher remaps boxes through rotation. The difference is compatible with transformed extents and cannot establish a change in writing space or typography.
* This is a useful paired test of box projection through scan damage. It cannot teach multi-page allocations or characteristic real variability. Group by document identity before splitting. Keep these out of training if using them as independent synthetic stress tests.

The [separate Hyperbots packet dataset](https://huggingface.co/datasets/hyperbots-inc/synthetic-document-packets) lists 100 packets, 634 page images and twenty trade packets that may contain an air waybill instead of a B/L. That is a document-splitting resource. It does not imply twenty additional ocean bills or twenty continuation pairs.

### BOL-bench

The [author's benchmark](https://okrapdf.com/blog/bill-of-lading-ocr-benchmark/) and [repository](https://huggingface.co/datasets/sleepyheeler/bol-bench) describe 25 synthetic single-page PDFs, Apache-2.0. I counted actual nonempty fields by family in the [pinned truth records](https://huggingface.co/datasets/sleepyheeler/bol-bench/blob/0360eaf9385af7a3348c74d36d874d4c5c8610a1/data.jsonl). Across all families, 13 are digital, seven scans and five faxes.

| Family | Rows | With vessel and container fields | With trailer |
|---|---:|---:|---:|
| Ocean classic | 5 | 5 | 0 |
| House NVOCC | 4 | 4 | 0 |
| Ocean modern | 3 | 3 | 0 |
| VICS straight | 5 | 0 | 5 |
| LTL freight | 4 | 0 | 4 |
| Hazmat | 4 | 0 | 4 |

Only twelve have the relevant ocean combination. The other thirteen are useful hard negatives for a marine source filter. All 25 have seal-number lists. A seal list by itself cannot certify links to individual equipment. The truth file has no field geometry. Keep this as a small cross-generator diagnostic of wording and extraction, independent from training. Neither synthetic source establishes real-world transfer.

## Two published marine forms that distinguish the targets

I inspected the public PDF text and tabular structure exposed by the browser. I counted the functions of the headings without measuring physical lines. No carrier PDF was imported. No reuse grant was verified for either.

| Published example | Observed structure | Test for a planner |
|---|---|---|
| [Hapag-Lloyd specimen, face on page 2](https://www.hapag-lloyd.com/content/dam/website/downloads/pdf/7345_BillofLading_A4.pdf#page=2) | Terms precede the face. Vessel and voyage are separate. Four cargo headers combine marks with equipment and seals, and package information with goods. Weight and volume each have their own track. A separate six-column charge grid has totals. | Find the face by function. Admit several facts to one area with separate ownership. Distinguish item charges from settlement totals. |
| [DHX multimodal ocean form, page 1](https://www.dhx.com/forms/mm_ocean_bol_w_f.pdf#page=1) | Vessel, voyage and flag share a caption. A separate payer and payment choices coexist with route fields. Six cargo columns include a package count and a hazardous-material indicator. | Preserve combined prompts. A payment choice is distinct from a monetary grid. Allocate a narrow indicator only to the appropriate datum. |

These observations support flexible role-to-area assignments and independent empty/present/filled states. Two examples cannot estimate the prevalence of any layout. For vocabulary crosschecks, see the [UNECE aligned forms manual](https://unece.org/DAM/trade/Publications/ece_372_ManualForDesignAlignedTradeForms.pdf) and [DCSA shipping instruction and transport document guide](https://reference.dcsa.org/content/standards/guidelines/implementation-guides/implementing-bill-of-lading-si-td). Published concepts cannot tell us which of several layouts a carrier will use.

## Other relevant sources and where to stop

* [Nutrient v2](https://huggingface.co/datasets/nutrientdocs/form-field-vlm-v2-benchmark) is a held-out, CommonForms-derived evaluation of 354 pages and 8,220 fields. There are 113 empty, 116 digitally populated and 125 handwritten pages. The schema includes label, value, type, state, group, description and pixel rectangle. [Nutrient v1](https://huggingface.co/datasets/nutrientdocs/form-field-v1-benchmark) has 5,914 pages with 126,938 detection annotations and synthetic entries on real blank forms. Both cards declare CC-BY-4.0. Preserve attribution. Keep these as tests, verifying overlap with upstream pages before interpreting them. The category counts do not imply matched blank and filled pairs.
* [Formspedia](https://huggingface.co/datasets/formspedia/official-form-field-schemas) publishes 20,794 widget records from 167 official PDFs, CC-BY-4.0 with Formspedia credit. Useful metadata for PDF coordinate conversion, source hashing and widget visibility checks. Defer any item with hidden or off-page coordinates. Tax and government layouts do not establish shipping conventions. [Instafill](https://huggingface.co/datasets/instafill/pdf-forms-fields) also exposes form geometry but I did not verify a suitable published grant in the inspected metadata.
* [DocILE](https://arxiv.org/abs/2302.05658) covers business field localisation and line-item extraction, with about 6.7k annotated documents, 100k synthetic documents and nearly a million unlabeled documents. [Access instructions](https://github.com/rossumai/docile) require registration and a token. The code license does not establish rights for the data. Its evaluation of novel and infrequent layouts is useful even without acquiring the corpus. I found no verified inventory of marine forms there.

## A decision experiment before large acquisition

1. Freeze a family-held-out, real, development-only marine panel before selecting external sources. Exclude every protected extraction document and relative. Group physical variants, scans, revisions, near duplicates and common stationery families. Keep a second untouched family panel for confirmation. Sample form density, table presence, ruling and cover/rider separately.
2. On the same local marine examples annotate the four geometries separately for representative party, routing and cargo areas. Capture uncertain boundaries as intervals or masks. Include intentionally empty areas, merged captions and occupied rows that wrap. Measure disagreement on a blinded duplicate sample. Start with existing trusted labels where possible.
3. Compare marine-only initialization, compute-matched extra local updates, and generic geometry pretraining followed by exactly the same marine updates. Keep the target heads and postprocessing identical. Select external training documents by the configured train split only, then stratify on observed page geometry and widget density with a random component. Do not condition selection on marine evaluation outcomes.
4. For observed forms, measure area coverage, false writable area over captions or rules, adjacent-cell contamination, group and owner errors, and fit at fixed typography. For newly generated forms compare family-level distributions and full-page rejection rates with identical payloads, seeds, retry budgets and Clerk. Measuring box overlap with a single unrelated reference would penalize valid alternative layouts. Separate results by unseen family and known family and pair resampling by family.
5. Advance only if the generic initialization improves the applicable marine outcomes beyond the compute-matched control without increasing collisions or loss of difficult families. The predictor may otherwise need richer in-domain paired observations instead of more unrelated geometry. These are proposed tests for writable-area recovery. The [separate pretraining study](transfer.md) measured tree and geometry transfer. Neither experiment ran KIE training.

## Reproduction notes

Private audit scripts in the checkpoint's `corpus` directory use public unauthenticated dataset APIs. `census.py` produced `census2.json` with aggregate CommonForms preview checks. `meta.json` is the [repository metadata](https://huggingface.co/api/datasets/jbarrow/CommonForms) used to count shard prefixes. `schema.py` recorded public card and revision metadata. `bolcheck.py` and `ship.py` read the two pinned synthetic annotations and emit structure and counts. Keep the recorded revisions if rerunning. Preview APIs can change with the current default revision. No local documents, customer fields, tokens, or prompts were submitted. No public image archive, shipping PDFs, restricted corpus or model weights were acquired for training.
