# R38 | What the trained Flow V8 system can do

**Follow-up**  [Writer changes, Phase 2 and Phase 2b, and the step 124 extractor diagnosis](r38-flow-v8-phase2-independent-review-2026-12-25.md)

**Independent review, 25 December 2026 · Interim extractor results**

**Keep the V8 layout system. Treat the first 1,488 completed bills as a diagnostic dataset. I would hold the larger synthesis run.** The new system has crossed an important threshold. It can design a fresh blank form, fill it from a synthetic shipment, add sheets, render and OCR it, and deliver an actual training file. The principal V7 failure, boxes cutting through one another across the page, has been addressed structurally. The learned sizing model contributes measurable value.

There are two distinct reasons to withhold approval for scale. First, the writer sometimes supplies a different document from the one its answers describe. In one controlled test five different service declarations produced **exactly the same printed document** and passed the checks. Second, even where individual values survive, the model sees a much narrower range of text arrangements than in real bills. **Only 42 of 1,488 covers** reached the typical real OCR box height and only **15** reached the typical real variation in those heights. Many secondary pages are cargo forms carrying a small block of administrative text.

This is strong evidence about the pipeline. The transfer question is still open. The running extraction experiment changes the form, writer, page mix, print process, sample selection and data-dependent initialization together. A win or loss measures their combined effect. It cannot settle the value of the layout architecture alone.

## 1. What is actually online?

| Component | What the current system does | Review finding |
|---|---|---|
| Source compiler | Converts real compartments into a tree of horizontal and vertical subdivisions, retaining evidence and separate overlays | Source joins and tensor encoding have improved. Some source boundaries still move considerably. |
| Mode A, trained topology model | Chooses a tree of compartments, their purposes and requested table structure | Working and diverse. Several choices depend on retries. It sometimes loses a requested freight grid. |
| Mode B, composition | Recombines bands from multiple training designs | Useful experimental control. Reuses one cargo structure very often and can duplicate or omit parties. |
| Learned Flow model | Sizes the subdivisions and predicts borders, region types and other attributes | Beats simpler geometry methods on the same supplied trees. Some controls have very little direct training support. |
| Packet builder and clerk | Select sheets, write the shipment into the blank, flow extra text, create or remove sheets | Integrated. Mostly procedural. Explicit declarations, table variants, reference ownership and continuation behavior still need work. |
| Renderer and OCR | Create vector pages, simulate capture, run Paddle and align the answers | Good survival for many identifiers. Geometry checks can miss actual ink crossing rules. |
| Extractor | Trains on OCR text and positions with compact R35 labels | Running. No real evaluation result at the review snapshot. |

The two uses of A and B in the original reports are easy to confuse. **Modes A and B** choose the structure. **Training runs A and B** are different sizing checkpoints. The actual pilot uses the full multipage sizing model with both structure modes. All 818 extra sheets use the learned topology route. R37 Option B is an older, separate synthesis pipeline.

## 2. What the training results establish

### Supervision and repair of the earlier prototype

I compared production with the [24 December independent review](r38-flow-v8-independent-cross-check-2026-12-24.md). The compiled split files reproduced byte for byte. Of 3,760 eligible face, rider and terms pages, 450 failed subdivision and 11 had no regions. The surviving 3,299 pages contain 1,595 faces, 1,272 riders and 432 terms pages by staged label. Training gets 3,130 pages with 1,504 faces. Internal validation gets 169 pages with 91 faces in 52 isolation groups. **These are page counts.** The source set began with 1,924 candidate bill starts. No crossing source digest, PDF identifier, shipment group, isolation group or exact raster digest was detected across these generator splits.

The previous wrong-page join, missed partial overrides, distorted split proportions and collapsed high-numbered siblings are addressed. The largest error decoding the stored tree from packed parameters with its true frame was 0.000000331 across the cache. Syntax and decoder checks reach all 3,299 cached pages.

Limits remain. A compiled page can contain excellent physical evidence and provisional semantic choices together. **1,064 pages have no V2 target at all.** Of 44,008 training cover leaves, 23,873 roles have a V2 grant. Some other roles are corroborated. The model learns a reconciled physical partition even when particular role or border losses are masked. Only 192/1,595 exact cover encodings pass both the stricter sampling mask and validator, largely because it forbids unknowns. One unresolved field can make a whole exact signature unavailable while leaving many useful geometry targets. Nor do the 91 validation faces constitute 91 independent designs. The largest validation face group has 18.

See the [source and supervision audit](r38-flow-v8-trained-checks-20261225/dataset.md), [geometry replay](r38-flow-v8-trained-checks-20261225/geometry.md) and [sampling policy check](r38-flow-v8-trained-checks-20261225/topology.md).

The archived Stage 0 stress report also documents a genuine fit improvement. Of 300 real field tests, the old routine refused 129. V8 refused six and recovered 294 full values through OCR. Recognized captions stayed at 294 before and after fill. The separate 200-tree exercise recorded zero geometry failures and three atomic-token failures. A detected refusal and a silent truncation are different events. These local tests cover only selected cells.

### A real gain in layout generation

The 4,819,456-parameter topology LM selected step 1,200 with validation loss .9734 and perplexity 2.6469. In the archived 200-cover test, 89% succeeded on the first attempt. After retries all had the three main areas, 199 had both ports and 197 had a header/body pair, all attached by the test. The 97.5% unseen rate counts exact tree signatures. It does not measure novelty of individual table patterns.

The full 9,840,548-parameter Flow model selected step 8,000. For the following experiment, **give every method the real held-out subdivision tree**. Ask it to place the walls. Intersection over union (IoU) measures overlap with each target box. The core areas are shipper, consignee and cargo. Coordinate error is measured as a fraction of page dimensions. Three draws per face for the learned geometry.

| Sizing method on 91 supplied structures | All boxes IoU ↑ | Core IoU ↑ | Coordinate error ↓ | Contact F1 ↑ |
|---|---:|---:|---:|---:|
| Equal splits | .1328 | .2636 | .0668 | .8438 |
| Conditional median | .1401 | .3589 | .0649 | .8111 |
| Selected-cover Flow, 665 train faces | .2364 | .5249 | .0489 | .8516 |
| Full multipage Flow | **.2317** | **.5225** | **.0449** | **.8570** |

This is convincing evidence of learned sizing. The two Flow checkpoints are close and neither dominates every metric. They used different seeds and budgets. The 665-cover experiment used a maximum displacement of .008. Only 71 of those covers meet the compiler's .003 strict tier. There is no clean demonstration that including extra pages caused the improvement.

The full checkpoint reported zero overlap pairs across 507 draws of the 169 supplied trees. The fresh matched generation panel also clears the collision test on 91 covers per mode. Non-overlap largely follows from the partition representation. Accuracy against the original page, correctness of the printed content and visual realism need separate checks. In particular, a new form need not replicate the precise proportions of the one held-out exemplar.

### Which other metrics hold up?

| Claim | What the audit established |
|---|---|
| The auxiliary heads are very accurate | Border accuracy 87.56% beats a train-only role-and-side baseline of 72.88%. Region type improves 93.87% to 96.58%. Caption placement shifts 95.97% to 96.12%. The role baseline already gets 99.88% on static decoration versus Flow's 99.76%. |
| Table structure is solved | The validation cut score uses just 25 interior starts, 19 cargo and six freight. The divider result is 44/51, with all eight freight labels positive on two pages. This is limited evidence. |
| Style and freight controls work perfectly | All 91 style responses and 70 eligible freight probabilities moved in the expected direction. Only six of 70 changed the raw table decision in the independent fixed-noise CPU check. Eleven requested grids disappeared in the actual pilot. |
| OCR recovery exceeds 99% | In the separate 78-cover fixture, digital OCR recovered 2,592/2,611 ordinary traces, 77/78 bill numbers and 128/128 equipment IDs. Photocopy recovered 2,593, 77 and 127 respectively. Party stress fit was 223/231. The fixture uses a simpler writer and checks normalized rendered lines anywhere on the page. A fact absent from the expected traces has no opportunity to fail. |
| The geometry realism target was cleared | The earlier .6212/.6435 results use 14 features and a different sampling protocol. In the fresh paired 91-cover test, 14 features give .6984/.6738 for Modes A/B. Adding alignment brings these to .7383/.8087. Including borders gives .8619/.8657. Identical copies score .5000. Even original versus compiled real boxes score .6183 on 18 features. The reference itself contains many provisional borders. |

Lower discriminative AUC generally indicates less separability under that test. There is no single AUC shared between these experiments. For the same generated pages, snapping improved Mode A's 18-feature result from .9029 to .8619 and Mode B's from .8978 to .8657. This is a genuine gain on the alignment-sensitive diagnostic. The [evaluation appendix](r38-flow-v8-trained-checks-20261225/evaluation.md) records the seeds, denominators, group sensitivity, fallback rules and differences between the master plan and executed checks.

## 3. What went into the new training file?

| Stage | Result |
|---|---|
| Generation requests | 1,650 |
| Passed pre-OCR generation and internal conservation | 1,638, with 12 geometry failures |
| Rasterized | 2,538 pages |
| Reached during acceptance | 1,606 bills. The target count was reached with 32 unvisited. |
| Rejected after visiting | 118, including 49 equipment checks, 12 voyage mismatches and ten issue dates |
| Accepted for the extraction experiment | **1,488 bills, 2,306 pages**, 92.65% of visited bills |
| Final page mix | 786 one-page, 586 two-page, 116 three-page. In total 479 riders and 339 legal sheets. |
| Cover mix | 737 LM and 751 compositional. 1,114 fully ruled, 319 semi-ruled, 55 borderless. |
| Capture mix | 692 digital, 422 scan, 195 photocopy, 179 noisy scan or fax |

All 1,488 original scenario targets reproduced from seeds. All final targets reproduced through OCR alignment and canonicalization. Every cached training and real evaluation input reproduced exactly from the saved Paddle regions. This substantially narrows the search. **The main problems found here occur before the extractor loads the file.**

There is real value in the output. The accepted OCR contains all 1,467 originally supplied bill numbers, 767 bookings, 4,577 equipment IDs and 3,456 party identifier values under the reported normalized checks. All 4,754 seals appear locally with the expected rows. Equipment IDs appear in order. A stronger joint screen for the applicable type, seals and package text passes 4,170/4,577 rows. Every one of the 782 pages with multiple equipment IDs aligns the ID starts within 1% of page width. For all 1,474 goods descriptions with at least ten normalized characters, the first ten appear on the cover. The consistency is useful for alignment and also makes the search task unusually predictable. These figures are conditional on filtering. They do not measure how often generation originally failed, or how often a model can establish ownership.

The pre-OCR 99.27% pass rate and the digital fixture's 99.27% ordinary OCR recovery happen to round to the same number. They measure different events. Neither estimates the proportion of correct complete bills.

## 4. Where completed examples fail

### Missing evidence despite passing checks

Consider the difference between a shipping instruction saying a container is full and a small-print condition that happens to mention full containers. The model needs the former. Reading the latter as an answer teaches a misleading cue.

**Service mode.** The R35 sampler writes `target.serviceMode`. At review time [the clerk](../src/document_ocr/synthesis/flow_v8/clerk.py#L1068) reads `transport.serviceMode`. That nested object is absent from every generated manifest entry. The final file still supervises 1,041 bills with this object, comprising 695 load modes and 670 handover pairs with overlap. Changing the top-level object among five complete alternatives or deleting it produced identical vector output on a fixed fixture. Supplying the path the code reads changed all five outputs.

Across the actual OCR, all 179 matching load-mode hits come from generic legal wording. After excluding that wording, the specified alias test finds 0/695 versus 69/74 on real data. The strict handover-pair check finds 0/670 versus 65/74. This is a demonstrated missing writing path with independent file-level corroboration.

The direct scoring consequence has limits. Removing the service object from **otherwise perfect predictions** reduces validation composite F1 from 1 to .99536. Correcting only this object in saved R37 Option B predictions moves .79260 to .79377. A material factual error can be small on this aggregate score. Its effect on training and other fields remains unknown.

| Further issue | What is established | Interpretation |
|---|---|---|
| Number of originals | An absent dedicated cell has no alternative writing route. On 111/1,185 positives the standard caption and even an isolated expected number or word are missing under a permissive check. | Review flags. Alternate layouts and OCR can evade this search. |
| Gross weight | 145/147 bare-number examples lack an expected unit alias, including all 12 tonnes and two pounds. All 1,279 non-bare examples have one. | Bare numbers require a matching unit-bearing heading or other attributable cue. The generic heading does not provide it. |
| Per-container information | 463 multi-container bills requested 2,880 row weights and 1,670 row volumes. Row preparation ignored both arrays. | This removes contextual variation and competing quantities. These are optional render facts, so the count cannot be read as 4,550 wrong target labels. |
| Six-column equipment displays | A controlled row prints the type zero, twice or once depending on the column plan. In 245 qualifying split rows the local type is absent. 88 also lack it document-wide. | The table writer and the column definitions disagree. IDs and seals still pass. |
| Freight | On 22 grids without a payment arrangement, all three sample charges are under PREPAID. Fourteen payable-elsewhere and 15 third-party examples also default there. | The writer turns every non-collect branch into prepaid. Check meaning per case, since commercial categories can coexist. |
| Ownership | A literal owner label precedes 2,531/3,456 party IDs in the same OCR region, versus 11/344 real. With aliases it is 2,600 versus 163. For notify alone the relaxed count is 441/569 versus 0/56 real. | The writer often tells the model the answer locally. Real assignment frequently depends on nearby text and layout. Country and vocabulary differences contribute. |

**Why the checks passed.** The pre-OCR collector enumerates a subset of facts and can accept an emitted mention record or a value found elsewhere. The post-OCR checks also have specific coverage. I deliberately corrupted clean targets in memory. All 100 changes in each of several categories, including changing service mode or deleting an explicit shipper identifier, passed. All 89 eligible transfers of a notify identifier to the consignee also passed. As a positive control the check rejected 100/100 analogous explicit shipper-to-consignee swaps. These are tests of the checks themselves. They make no prevalence claim about the original data.

See [party and declaration checks](r38-flow-v8-trained-checks-20261225/evidence.md), [equipment, quantity and freight checks](r38-flow-v8-trained-checks-20261225/tables.md) and [the controlled scoring experiment](r38-flow-v8-trained-checks-20261225/transfer.md).

### The clerk finishes the cover first

The packet builder reserves space for a rider. The clerk fills the cover first, dropping unused reservations or spilling onto more sheets. A real issuer can choose to put the entire equipment schedule on a separate sheet even if it would fit on the cover. The current mechanism rarely makes this choice.

| Measured behavior | V8 | Historical primary-page reference |
|---|---:|---:|
| Any rider | 477/1,488 | 1,078/1,747 |
| At least two riders | 2/1,488 | 205/1,747 |
| Exactly one detected equipment ID, first seen on a later sheet | **1/727** | **194/1,012** |
| 2–4 detected IDs, at least one new ID later | 16/330 | 129/364 |
| 5+ detected IDs, at least one new ID later | 176/283 | 110/154 |

The same equipment detector and checksum filter were applied to both groups. These are OCR observations. A missed earlier mention can look like a new one. On a smaller and stricter historical sequence subset the one-ID result was 10/155, still far above V8. The 1,747 historical references have different eligibility and provenance from the 149 real extractor cases.

The clerk dropped 260 of 659 reserved riders and added 80 on 79 bills. Of the 479 final riders, 343 lack any OCR center between 40% and 80% of page height, and 283 contain no identifiable target equipment ID. Some sheets correctly serve other disclosures. Seven covers retain a wrapped page total that contradicts the actual packet length. [Packet audit and controls](r38-flow-v8-trained-checks-20261225/packets.md).

Three examples from the retained gallery illustrate the difference.

- [Cover 00004](../artifacts/flow_v8/stage3_r35_1488/gallery/fv8_900001_00004_p0_digital.png) has a brand crossing the vertical rule. A replay predicted the rightmost ink at pixel 1160 and passed geometry. Actual ink ended at 1175, past the 1168 wall. The width approximation and validator share the same assumption. OCR still recovered the affected word.
- [Rider 00006](../artifacts/flow_v8/stage3_r35_1488/gallery/fv8_900001_00006_p1_photocopy.png) prints a delivery-agent block beneath equipment headers. [Rider 00007](../artifacts/flow_v8/stage3_r35_1488/gallery/fv8_900001_00007_p1_noisy_scan_fax.png) shows a similar mismatch with a different capture profile.
- [Rider 00018](../artifacts/flow_v8/stage3_r35_1488/gallery/fv8_900001_00018_p1_scan.png) genuinely continues a long equipment list. The left columns do most of the work.

Only 15 accepted gallery packets were available, with deliberate multipage emphasis. They help explain mechanisms. The prevalence figures above come from the full training file. [Renderer checks, width stresses and conservation counterexample](r38-flow-v8-trained-checks-20261225/renderer.md).

## 5. The most useful realism result

![Height and variation of OCR boxes](r38-flow-v8-trained-checks-20261225/cover-height.svg)

The filled-document audit's original 26-feature AUC of .9830 reproduces. It includes target-related measurements. Removing those and using 17 spatial measurements yields .9394. Matching page and equipment counts gives .9352. **Using just the cover, four width and height statistics alone give .9714**, compared with .6673 for R37 Option B. This is not explained by the number of riders. The gap persists for isolated values as well as identical headings. Across both V8 modes the OCR region heights are smaller and more uniform, rows are more aligned and the covers contain fewer regions.

I also measured the exact token and position arrays seen by the extractor. For each of 300 balanced comparisons, 108 real historical bills defined local neighborhoods. The percentage below is the median share of those bills with a nearby example among 108 candidates. The reference radius is the distance to the third nearest other real bill. Higher means broader coverage under that measurement.

| Candidate | Spatial coverage | Reading transitions and boundaries | Token shape and position |
|---|---:|---:|---:|
| Disjoint historical real control | 88.9% | 88.9% | 88.9% |
| Current real evaluation | 79.6% | 79.6% | 78.7% |
| R34 templates, potential donor overlap | 79.6% | 84.3% | 74.1% |
| R34 Flow/inpaint | 59.3% | 68.5% | 46.3% |
| R37 v2 | 44.4% | 45.4% | 38.0% |
| R37 Option B | 43.5% | 47.2% | 37.0% |
| **V8 with current clerk** | **12.0%** | **40.7%** | **12.0%** |

An independent scale check uses the 149 current evaluation bills as the reference and all 1,488 candidates at once. V8 covers 44 real geometry neighborhoods, Option B 123 and v2 120. Restricting to first pages, horizontal occupancy, height and local transitions explain much of the separation. V8 actually does better than Option B on vertical position alone and width alone. A blanket increase in random variation would miss that distinction.

The sequence load is also different. Median input length falls from 1,648 in Option B to 1,083 in V8 while median target length stays near 735. Twenty-four real evaluation bills exceed V8's **maximum** input length of 3,453 tokens. With six or more containers the median input is 2,334 real, 1,856 Option B and 1,372 V8. The corresponding target medians are 1,351, 1,315 and 1,371. The model frequently gets a much shorter search problem for a similarly long answer.

I agree with the separate capability audit on typography, underfilled areas and repetition. Two qualifications matter. Its 4/149 versus 3/149 nearest-neighbor win at .75 reverses at .70, where it is 20 versus 26. The median also favors the older system. And attributing **all** the gap to the clerk is premature. Structure, control support, the size of the available boxes and the writer jointly determine where text lands. [Full model-input experiments, feature definitions and sensitivity](r38-flow-v8-trained-checks-20261225/inputs.md).

## 6. What remains on the form side

**Preserve physical measurements through compilation.** I tried a controlled change in memory. Keep the same physical proposals, trimming, inventory and depth limit. Reduce both cut tolerance and minimum spacer to the existing strict value .003. Of 1,595 faces, 1,419 still compiled. Comparing just those same covers, original-box IoU rose from .95057 to .98818, cases meeting strict displacement rose from 73 to 1,284 and newly displaced OCR centers fell from 435 to 23. The cost was 176 failed compilations, more nodes, six trees over 128 nodes and three covers with worse center retention. This directly supports testing multiple decompositions against original evidence. Keep the current candidate available and check node and sequence capacity before choosing. It does not justify globally replacing the current settings.

**Make short forms representable.** A frame guard used by the loss and sampling forces the bottom to reach at least 55% of page height. That makes 76 perfectly encoded source pages impossible to reproduce exactly, including 73 riders. The exact-target probe still incurs box loss on those pages. In the independent checkpoint replay, the 14 short validation pages averaged .0835 IoU compared with .2462 on the other 155. Only three of the 14 sampled bottoms were directly raised by the guard. The rest were predicted long already. Removing that restriction alone cannot be assumed to solve short forms. This issue concerns later pages, so it cannot explain the cover-only OCR gap.

**Align the conditions supplied in training and sampling.** Repacking the same training faces through the inference interface reproduces all five control IDs on only 362/1,504. Many differences are unknown versus asserted states. For instance, 330/407 certified negative-grid covers train with unknown column count while inference specifies zero. At a coarse match on effective style, grid and freight-count state, **374/1,488 pilot covers** have at most one matching Stage 2 training row. This is a support warning. Shared parameters may still transfer. The presence of borderless examples in the gallery alone does not demonstrate a learned borderless distribution.

**Prefer Mode A provisionally.** The 91-cover matched panel finds substantially fewer duplicate and missing notify sections than Mode B. In the deterministic replay, 750 of 751 composed covers have distinct whole trees yet **539 use the same cargo-band structure**. The requested density is not passed to that arm. One hundred percent directional changes in freight probability also conceal a missing owner check. Stage 3 retained 328/339 requested grids in Mode A and 327/327 in B. The system can pass the grammar's flag and count requirements, fail to find a freight compartment and then rewrite the effective grid flag to false. These differences justify preserving original requests and testing final behavior. Neither arm has a demonstrated standalone extraction advantage.

## 7. Transfer status and decision

At 09:33 UTC on 25 December, the extraction run had logged step **42 of 186**. Cumulative training losses at step 42 were **0.4826 V8, 0.4885 R37 Option B, 0.4910 R37 v2**. The respective input token counts seen were 2.67M, 4.48M and 4.38M. The new job is optimizing normally so far. The first generated validation predictions are scheduled at step 62. Training loss on easier or shorter examples cannot answer the transfer question.

The comparison below uses the active R35 task and today's references. The R37 v2 extension file changed in four answers. I verified the 89 cached inputs and rescored the saved predictions. Real validation uses 60 bills and the extension 89.

| Historical system | Step 62 | Step 124 | Step 186 | Extension, selected checkpoint |
|---|---:|---:|---:|---:|
| R37 v2 | .6476 | .7731 | .8357 | .7688 |
| R37 Option B | .6429 | .7898 | .7926 | .8056 |

The two historical systems change rank. Paired resampling ranges for the differences include zero. On individual bills the correlation between the change in nearest cover geometry similarity and the change in field F1 was only .047. Use the realism checks to find gaps. Use real predictions and paired error analysis to assess transfer. The older R34v2 reduced common-task result has a different schema and training budget. It is not a direct comparator for these figures. [Benchmark replay, scoring controls and interpretation](r38-flow-v8-trained-checks-20261225/transfer.md).

### What I would do with this result

1. **Keep the current experiment intact.** Archive the per-bill predictions at 62, 124 and 186. Compare the three score components and identify which specific errors move across both real sets. Pay particular attention to indirectly owned IDs, numbers with units, later sheets and long sequences. Treat extension results as diagnostic given repeated prior inspection.
2. **Before making a larger dataset, require evidence for what is taught.** Start with service mode, originals, units, equipment type and freight. Distinguish shipment facts from optional context. Record requests, actual glyphs, OCR witnesses, owner, row and unit. Route unsupported required facts to a different placement or a new form. Explicitly supervise omission when the extraction policy permits it. A generic legal match or a planned mention cannot certify an answer.
3. **Run a controlled test of the writer before another major model redesign.** Freeze shipments, original requested controls, seeds, capture and OCR. Cross independently held real structures versus generated structures with current versus corrected writing on the same feasible shipments. Use source forms only as an offline diagnostic. Compare identical cases, failures, retries and rerouting separately. Use the same corrected evidence checks on both arms. To measure transfer, only train on eligible synthetic arms and keep an unmodified matched control.
4. **Separate printing from communication choices inside that test.** First change actual font measurement, relative caption and entry sizes, line spacing and cell fit at fixed disclosure. Then vary supported disclosure decisions such as a cover summary plus a complete schedule, local versus indirect identifiers and repeated totals. Check row and owner recovery as well as occupancy, box heights, transitions and later-page evidence. Never copy a target distribution into OCR coordinates or pad pages with unrelated text.
5. **Use the existing model as a control for targeted form improvements.** Compare partition candidates, remove impossible frame targets, reconcile known-absence controls and measure cargo-band and party consistency before committing to another full training run. These are specific outstanding issues. None requires discarding the entire R38 source pool.

The strongest evidence favors retaining the tree and Flow design while repairing how information reaches the printed document. Whether this eventually surpasses R34v2 remains an empirical question.

## Evidence and reproducibility

The main archived receipts are the [source manifest](../artifacts/flow_v8/dataset_r38_v8/manifest.json), [Stage 0 checks](../artifacts/flow_v8/stage0_gate_report.json), [Stage 1 report](../artifacts/flow_v8/stage1_topo_lm/stage1_gate_report.json), [Stage 2 report](../artifacts/flow_v8/stage2_flow_dit/stage2_gate_report.json), [generation summary](../artifacts/flow_v8/stage3_r35_1488/generate_stats.json), [acceptance summary](../artifacts/flow_v8/stage3_r35_1488/build_summary.json), [extractor configuration](../artifacts/kie-training/flow-v8-stage3-prescale-gate-1488-fg0/resolved-config.json) and [live log](../artifacts/kie-training/flow-v8-stage3-prescale-gate-1488-fg0/logs/events.jsonl). These local artifacts and the gallery may be absent from a clean Git clone.

[Replay instructions and private archive](r38-flow-v8-trained-checks-20261225/replay.md) include source names, hashes, probe descriptions and test scope. The combined local test run passed **91/91**. This was an analysis pass. I left the training process, code, datasets and checkpoints unchanged. Existing GPU and OCR results are identified separately from CPU replays. Original generated trees and vector specs were unavailable for full historical replay, and the current clerk and builder files postdate the training file. Reported fixture failures are distinguished from measured frequencies in archived data.
