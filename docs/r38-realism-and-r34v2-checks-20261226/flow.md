# R34v2 Flow, inpainting and FlowEdit audit

[Decision and proposed comparison](../r38-realism-and-r34v2-baseline-2026-12-26.md) · [Private replay and scope](replay.md)

**The original layout checkpoints still work on current R35 shipment conditions. The original filler cannot preserve those shipments.** For a historical comparison with 200 usable real sources we need to track three different things separately. Count the documents that taught the layout models, the ones supplying a particular layout or continuation, and the ones supplying the words, values or OCR in the finished document. Counting only `sourceDocumentId` in the output misses all three.

## What the actual training shard contained

Verified the train and validation hashes in `data/curated/mpci-bl-r34-paddle-spatial-v1/dataset-view.json`. The Flow shard SHA-256 begins `d85c5116c59e`. Counts below are from the records on disk. The 7,000 documents and 5,500 layouts in the builder header describe a plan. The RLVR shards are separate.

| Arm | Documents | Output layout IDs | Content template parents | Distinct content records |
|---|---:|---:|---:|---:|
| Fresh Flow | 2,957 | 2,957 | 305 | 3,230 |
| Inpaint | 2,596 | 1,307 | 298 | 3,084 |
| FlowEdit | 940 | 940 | 282 | 1,588 |
| Union | 6,493 | 5,204 | 312 | 4,317 |

* All 15,548 content references resolve to the 11,052-record synthetic template shard. Zero refer directly to a real training row. Every referenced record resolves to the parent IDs indicated on the output. 284 of those 312 template parents occur in the real 600. The remaining 28 are outside that direct training file. All three arms depend on the template pipeline.
* The historical filler combined two records on 3,931 documents and three on 2,562. Eight distractor IDs occur across 1,283 documents. The most-used content parent appears 392 times, and the most-used individual content record 48 times. The worker caps in the builder do not cap reuse globally.
* Inpainting yields 1,289 two-fill layouts and 18 singletons. No pair shares an exact content record. **357 of the pairs share at least one source template parent.** A stronger parent-disjoint comparison would change the recipe. Register which type of disjointness the comparison uses.
* With the proposed fixed draw of 200 real documents, only 133 fresh rows, 96 inpaint rows and 35 edits have all their content parents inside the draw. Only five inpaint pairs stay intact. These **264** rows are an upper bound before checking layout seeds, distractors and the new target contract. With the new contract, zero of the historical rows are ready to use directly.

In `scripts/build_r34_flow_inpaint_dataset.py:1052–1115,1155–1221,1368–1389,1425–1434,1489–1575,1693–1717` the base pool, distractors, seed layouts, novelty reference and sequence prior are distinct. Providing a custom donor JSONL only constrains some of those paths. The old code still reads the historical splits and draws from real or silver layout families. Fresh Flow draws new geometry. Inpaint pins a band of an existing form and changes the rest. FlowEdit begins near a real seed. The two latter tracks normally inherit the layout parent's conditions. Their APIs also accept explicit new conditions.

In `src/document_ocr/synthesis/direct_layout/macro_layout/realizer.py:167–249,1299–1305`, the target is assembled from donor fragments that survived placement. References come from B, parties and route from A, cargo and issue data from C, with some reconciliation. This means a target assembled in this way cannot be assumed identical to a prescribed shipment. The output source ID is derived from the generator tag and blueprint ID. The saved schema does not independently bind the original inpaint or edit seed. Rebuilding the provenance requires a new ledger or recovery of an exact old plan. A content-ID match cannot certify seed ancestry.

## Provenance of the actual V4 checkpoints

The directory `artifacts/macro-layout-flow-v4/trained-v4-inpaint` contains both model files and train reports. The best cover and continuation checkpoints are epochs 1,159 and 127. They used earlier XL and long warm starts. The accompanying V4 bank has 1,870 distinct first pages and 1,724 continuation pages from 1,248 of the same documents. First-page labels comprise 490 gold, 1,087 silver, 286 relaxed silver and seven LLM-tagged. There are 128 distinct combinations of the six condition fields, including 1,734 Egypt, 133 other and only three UAE route labels. This describes layout supervision. It does not determine the destination of generated KIE shipments.

Using original PDF identities through `artifacts/r37-structure-20261220/sources.json`, the clipped-document aliases and the newer R38 source split ledger, I resolved all 149 Val and Ext files. **No V4 source has the same original PDF hash. Twelve sources share three non-null shipment split groups with evaluation.** A further, broader family comparison has 1,038 V4 sources sharing an isolation group with evaluation. This broad similarity criterion is distinct from shared shipment identity. Neither count establishes that an answer was copied. The 1,870 bank entries now have cohort tags train 1,468, validation 169, held 164, maritime 56 and hard 13. The old filter used different evaluation panels and predates these boundaries.

I replayed the independent split algorithms in `flow_model.py:1449–1468` and `continuation_flow.py:420–449` using saved seeds 3741 and 3811. This reproduces the saved 1,760/110 cover and 1,563/161 continuation page counts. Assuming the historical file order and current split algorithms, 1,824 PDF parents appear in at least one training arm, including 194 of the proposed 200 and all 12 with shared shipment groups. Of 110 cover validation parents, 64 occur in continuation training. Of 120 continuation validation parents, 115 occur in cover training. These are reconstructed memberships, since the reports save counts and seeds. They illustrate why both stages need the same group split in a new build.

The proposed draw with digest beginning `cb38f4455ee3` has 200 matching gold first-page records and 192 continuation records from 141 parents. Page buckets are 59 one-page, 93 two-page, 48 longer. There are only 40 observed condition combinations, 199 Egypt and one UAE. No conclusions about the accuracy of newly trained small models follow from availability alone.

## Current payload feasibility

Strict JSON validation using the opposite schema accepts **0/6,493** old Flow targets as R35 and **0/1,488** final Phase 5 targets as R34. All 6,493 old targets encounter the package `typeCategory` incompatibility, and 5,497 also have `sealNumbers`. In the opposite direction all 1,488 contain `documentType`, 1,469 encounter `packageFamily`, and 1,442 have carrier name errors. A field rename would leave missing disclosures and attribution unresolved.

To test a viable alternative I used the first 48 accepted Phase 5 rows in file order. I rebuilt scenarios from the manifest seeds, parsed and validated the local linguistic outputs, then applied the repository's merge function. The targets matched **48/48 saved pre-OCR manifests** and 28/48 final training records. The remaining 20 are evidence to retain both target versions. A new rendering needs its own observation and supervision audit.

For each scenario I searched the fixed 200 by unweighted disagreement on carrier tier, page bucket, container bucket, negotiability, corridor and form style. I used this rule only as a stress test. Only five matched exactly, 24 differed on one attribute, 17 on two and two on three. Deterministic first ties used just 22 parents. Relying on nearest conditions alone would concentrate the donors.

I sampled both saved V4 DiTs on CPU with the historical full prior. Fresh sampling used the 200 as novelty references. Inpainting and editing used their nearest parent but passed the actual R35 condition. I kept guidance 1.45 for fresh and continuation sampling, 1.35 for edits and inpainting, 24 full steps and start 0.45 for FlowEdit. The three arms each returned 48 layouts retaining the requested condition and 48 HTML strings. The old R35 HTML path chose `jinja_pool` on 39/48 and `flow_boxed_liner` on 9/48 in every arm. Swapping only the generated fine slots with inpaint slots changed HTML in all 48 cases for each mask. Differences in HTML demonstrate a path from model output to markup. They do not measure where final printed words or OCR regions fall.

**The placement step changes what it means to pin a region.** Using the default `prepare_page0_flow_slots` projection as in `scripts/run_pillar1_validation_batch.py:320–329`, all 48 chosen seed layouts and all 48 raw inpaint layouts per mask had non-cargo overlaps. All prepared inpaint layouts passed the same non-cargo test. The table compares corresponding present seed slots by mean rectangle IoU.

| Pinned band | Raw slots measured | Seed to proposed | Seed to prepared proposal | Both prepared | Both prepared below 0.5 |
|---|---:|---:|---:|---:|---:|
| Lower with cargo | 225 | 0.9921 | 0.5024 | 0.7785 | 40/225 |
| Upper | 386 | 0.9886 | 0.3827 | 0.6299 | 119/386 |
| Local edit | 521 | 0.9889 | 0.4306 | 0.7021 | 130/521 |

The model retains pinned inputs very closely. Part of the displacement is ordinary reformatting of the parent itself. Even with both sides prepared, the parent and edited output differ materially. Inspect the printed and observed regions directly before describing this arm as fixed-layout. This diagnostic stopped at HTML and pre-render slot preparation. It used no paid calls, browser, OCR or training. The default projection differs from the later profile-specific transformation inside the HTML renderer.

## Implications for the comparison

1. **Fixed 200 at inference with a historical generator** is feasible as a diagnostic. Label it as such. Freeze the same eligible parent registry for novelty references, inpaint and edit seeds, reusable template content and distractors. Preserve per-output lineage. Report historical generator exposure separately, including the shared shipment groups. A fresh Flow layout filled by R35 HTML alone would test a different system from R34v2's donor-block method.
2. **A strict 200-source experiment** needs a fresh first-page model, continuation model and page sequence prior built only from that bank, with a common grouped selection split. Exclude the old warm starts and the full prior even when loading through the training CLI. Audit every prior or pool derived from other bills, including phrase banks, and disclose any shared resources explicitly. `scripts/train_multipage_flow_v4.py:301–321` loads a saved prior if one exists, otherwise fits on the provided blueprints. Prepare a training-only prior explicitly. With one UAE layout, compare corridor conditioning to a corridor-free control while keeping the shipment destinations fixed.
3. **For an R34-like R35 arm**, bind shipment, planned disclosures and values before filling. Use approved donor structure with current evidence-bearing payloads. Validate identity, placement, relation survival and OCR against the same tests as the current generator. If reproducing mixed content blocks, record exact parent and record IDs for every block and the resulting target. Score that population separately from a shipment-matched arm. Reserve two distinct payloads for each planned pair and audit post-filter attrition as pairs.

The private aggregate probes are `inventory.py`, `exposure.py`, `splits.py`, `schema.py` and `current_pins.py` importing `current.py`. Run from the repository root in the training Python environment with repository, src, scripts and synthesis dependencies on PYTHONPATH. They require the digest-checked sibling pool draw and existing local artifacts. Earlier `replay.py` and `pins.py` use a separate random 200-source diagnostic and are excluded from the fixed-draw results.
