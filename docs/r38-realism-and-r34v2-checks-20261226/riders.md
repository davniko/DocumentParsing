# Rider pages and legal backs

[Decision and proposed comparison](../r38-realism-and-r34v2-baseline-2026-12-26.md) · [Private replay and scope](replay.md)

I opened 12 existing rasters. Eight were accepted examples across the four V8 runs, one was the 11-container Phase 2b illustration and three were original R34 training pages matched through the historical source ledger and verified by raster digest. I measured OCR on the entire training files separately. The examples below illustrate mechanisms. I did not sample them at random.

### Two distinct ways to present equipment

One real training page places six compact, slash-separated equipment rows across the preprinted vertical rules. The lower four fifths are largely empty. Another interleaves freight, party details, importer and exporter declarations, two compact equipment lines, sanctions text and an empty freight grid. The historical terms reverse has a single wide text block with nested numbering and section rules. These examples show why a crossing of printed lines, large blank areas or prose beside equipment can be legitimate.

The V8 writer now makes clean, aligned records. Its current distribution gives a model relatively few examples where it must read an inline schedule independently of the printed grid. This remains visible after restricting the number of detected records.

| Source file | Pages with 5–9 IDs | Median row pitch, % page height (IQR) | ≥2 shared OCR starts | ≥4 shared OCR starts | Median OCR words |
|---|---:|---:|---:|---:|---:|
| R34 real training | 24 | 2.54 (1.25–3.21) | 58% | 42% | 236 |
| R34 synthetic-train | 812 | 2.77 (2.47–6.56) | 71% | 38% | 311 |
| R34 flow-inpaint-train | 481 | 3.65 (1.87–10.08) | 55% | 29% | 264 |
| Original V8 | 66 | 2.27 (1.34–3.20) | 67% | 2% | 99 |
| Phase 4 | 182 | 5.30 (4.49–6.29) | 95% | 37% | 151 |
| C | 166 | 5.08 (4.39–6.10) | 94% | 33% | 154 |
| D | 178 | 5.13 (4.28–5.96) | 97% | 31% | 175 |

The same spacing direction holds on 2–4-ID pages, with 2.59% in real training versus 5.45% in D. These are source distributions, unweighted by sampler or document families. I used later pages with distinct checksum-valid ISO IDs identified within OCR regions. I excluded pages with repeated ID mentions from the pitch comparison. Pitch is each page's median difference between successive sorted ID centers. Shared starts require OCR left edges within 1.2% width across all rows, with 3.5% minimum separation and ±0.6% height for grouping each row. This is a geometry proxy sensitive to OCR segmentation. It cannot certify that each assigned value is correct.

In [the clerk](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4969), available height and item count explicitly affect font size and padding. Final rider remarks also contain a sampled ending. Five normalized end-marker prefixes (END OF CONTINUATION, END OF CONTAINER, END OF BILL OF LADING, END OF ATTACH, END OF SCHEDULE) occur on 10/174 real ID-bearing later pages versus 321/703 Phase 4, 417/713 C and 401/701 D. These phrases occur in real maritime documents. The measurement concerns their frequency.

### Examples to inspect together

Paths are relative to artifacts/flow_v8/. All page numbers in file names are zero-based.

* Original V8 stage3_r35_1488/gallery/fv8_900001_00018_p1_scan.png shows eight IDs and package counts in the left columns. Its terms example fv8_900001_00005_p1_photocopy.png contains 30 short clauses crowded into the top quarter.
* The same four-container scenario appears under stage3_phase4_r35_1488, stage3_phase5_r35_1488 and stage3_v8_1_r35_1488 as gallery/fv8_950001_00000_p1_digital.png. Cover/rider ID counts are 0/4, 2/2 and 1/3 respectively. All three have four shared OCR starts. In C and D the full description follows the table and signature lines while the printed description column is empty. D adds a header clause that visibly ends mid-sentence above the table. The [full source wording](../../src/document_ocr/synthesis/flow_v8/clerk.py#L512) continues after the last visible word. This is a verified example, with unknown population incidence.
* In those same three directories, gallery/fv8_950001_00011_p1_scan.png shows the terms layout changing from two columns in Phase 4 and C to three in D. C and D both print two overlapping freight-and-lien articles as items 2 and 7. Both normalized heading variants occur together on 333/564 C and 313/558 D manifest legal pages and zero of 557 Phase 4 legal pages. The [merged article pool](../../src/document_ocr/synthesis/flow_v8/clerk.py#L779) shuffles [one variant](../../src/document_ocr/synthesis/flow_v8/clerk.py#L729) together with [the other](../../src/document_ocr/synthesis/direct_layout/flow_continuation_renderer.py#L178). The overlap concerns topic and wording, without assessing legal effect.
* The Phase 2b report's flow_v8_phase2b_gallery/armA_multipage_02_arm_a_0004_p1_scan.png is a useful earlier example of a compact block. Its eleven lines run across the printed column boundaries. This is a separate pilot illustration. I could not identify which specific screenshot the user recalled.

Test both compact inline and grid-aligned entries for the same shipment, retain natural blank areas, and evaluate whether row links and quantity assignment survive each format. Sample legal articles by distinct subject. These observations identify testable distribution changes and cannot by themselves assign extraction F1 gains.
