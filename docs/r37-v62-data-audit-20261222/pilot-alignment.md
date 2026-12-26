# What the V4, V5 and V6 pilots change for supervision

[Rebuild specification](../r37-v62-training-data-audit-and-rebuild-2026-12-22.md) · [Per-component processing plan](model-data-contracts.md) · [V3 measurements](v3.md) · 22 December 2026, Ljubljana

**Use one independently reviewed set of source observations and a separate projection for every model.** The most consequential change since V3 is where the equipment is entered. In V5 the Clerk prints lead rows on more covers, but layout Flow still receives the former requests. A second issue affects all current versions. Even perfect source transcription would leave differences between how the same physical demand is described to a model during training and when it is used. Repairing the data requires testing those two interfaces together.

## Scope of this comparison

The main comparison here uses the 12:12:11 CET evidence freeze. The V6 experiment that began during review is treated in the [separate V6 section](#v6-caption-rules-and-later-results). References to the current decoder in the V4/V5 sections mean the version captured at the first freeze. The working tree may have moved on.

V3, V4 and V5 below are rounds of the **V6.2** experiment. The historical macro-layout V5 pipeline is a different system. The [original pins](pins.json) and [new pins](pilot-pins.json) identify the two snapshots. I checked the earlier 93 repository file digests and nine external references. Five pinned source files differ. The external decoupled specification and the stored training rows still match the earlier pins. The latest changes include a separate Stage 1B checkpoint. Nothing in that comparison establishes exactly which bytes ran in an earlier job. The manifest does not name every checkpoint, feature version or command-line argument.

| Changed file | Effect on the processing plan |
|---|---|
| [Certification and allocation](../../scripts/certify_decoupled_block_flow.py#L164) | A later rule redistributes equipment after 1A. Measure actual occurrence distribution, availability of space and repeated versus disjoint lists before fitting page priors. |
| [Blank trainer and diagnostic](../../scripts/train_blank_form_flow.py#L62) | Reference expansion is part of the measurement. Re-evaluate candidates with a common expansion and common populations. |
| [Blank Flow](../../src/document_ocr/synthesis/flow_v6/blank_form_flow_model.py#L110) | Objective coefficients and allowed geometry differ. Preserve unclipped measurements, distinguish ink and envelopes and check representability under each decoder. |
| [Shared block schema](../../src/document_ocr/synthesis/flow_v6/decoupled_block_schema.py#L103) | Agent placement depends on whether a candidate home is treated as binding. Require verified host relationships including permitted alternatives. |
| [Realizer](../../src/document_ocr/synthesis/flow_v6/block_realizer.py#L529) | Distinguish printed furniture, content-dependent table elements, auxiliary filled rows and actual values. Check static invariance both before and after the browser fit. |

V4 OCR finished around 11:54 CET. Several files were edited again around noon. The V5 blank summary appeared around 12:05. Where historical code was unavailable, archived HTML, manifests and OCR establish the observed effects. Replays of the later source tree are identified as such. Independent changes to several components cannot be separated by comparing end-to-end panels alone.

**What did not change.** The V6.1 1A planner and partition inputs and the V3 decoupled teacher, rows and two Stage 2 checkpoint hashes remain pinned. Use [the V3 source table](v3.md#source-page-and-block-reconciliation) for the actual winning sources. Requalification still includes 420 historical gold-tagged, 1,134 silver-tagged and three no-target Train sources. The 15 page identity errors, raw versus anonymized mismatch, ambiguous layer and owner assignments, incomplete support for later pages and different definitions of freight and identifier availability are still relevant. The change to 1B loss coefficients is unrelated to gold/silver weight. The source acquisition, quarantine, adjudication and split procedure in §§4–6 and 8–10 of the main plan still applies. No new acquisition, corpus build, model training, provider call or production patch was performed in this follow-up.

## Layout and shared form style

I regenerated the scenario conditions for every V4 and V5 manifest seed using [the certification path](../../scripts/certify_decoupled_block_flow.py#L100), canonicalized through the R35 task and checked all targets, form styles and expected page counts. I reconstructed the default planner at the same seeds and 0.70 compositional probability. The resulting 233-page plan is a pre-Flow reconstruction. The original intermediate tensors were not archived. [Input measurements](pilot-inputs.json) include the per-role distributions and request counts.

| Shared condition | 1A Train | Expanded Train | Pilot, either panel |
|---|---:|---:|---:|
| Covers | 1,468 | 1,557 | 120 |
| Distinct six-field combinations | 49 | 52 | 41 |
| Sea waybill | 0 | 20 | 21 |
| Multimodal or master code | 0 | 0 | 7 |
| Logo flag | 810 | 862 | 116 |
| Stamp flag | 186 | 186 | 60 |

**38/120** requests are outside the joint 1A Train style combinations and **35/120** outside expanded Train. Document type alone is unseen for 28 and seven respectively. This is a support warning. Real waybills may already exist under default B/L coding. See the [title check](flow.md#what-qualifies-as-a-measured-form). The [base compiler](../../src/document_ocr/synthesis/flow_v6/corpus_compiler.py#L517) uses image and seal detector boxes at score ≥.5. The [supplementary route](../../scripts/compile_clerk_v2_corpus.py#L210) sets logo by tier, stamp false and form style to ruled grid. The pilot uses carrier-name presence and alternates stamp by document index. One verified definition of each physical and semantic attribute must precede merging the cohorts.

**The amount of content described to layout Flow differs before generation.** The [compiler](../../src/document_ocr/synthesis/flow_v6/corpus_compiler_v61.py#L496) aggregates evidence assigned to filled-page leaves. The [planner](../../src/document_ocr/synthesis/flow_v6/planner_6a_v61.py#L129) estimates text from target fields, fixed words and character-width coefficients. Its function description mentions RAQM, but the inspected estimate uses uppercase count × .64 plus other characters × .52 and word length × .58. [Six derived features](../../src/document_ocr/synthesis/flow_v6/schema.py#L150) are [sent to Flow](../../src/document_ocr/synthesis/flow_v6/flow_dit_v61.py#L288).

| Per-leaf statistic | Compiled 1A Train | Reconstructed pilot input |
|---|---:|---:|
| Entire demand vector zero | 5,218 / 49,833 | 0 / 3,896 |
| Legal continuation column, median character count and number of distinct counts | 10,185 and 300 across 329 | 1,097 and 1 across 167 |
| Legal columns saturating the character channel at 2,500 or above | 230 / 329 | 0 / 167 |
| Continuation footer, median and number of distinct counts | 72 and 432 across 1,363 | 27 and 1 across 113 |
| Cargo description, 10th / 50th / 90th percentiles | 8 / 253.5 / 930.7 across 2,494 | 112 / 138 / 174.8 across 153 |

These are condition features. They do not measure ink or prove a real legal column contains 10,185 characters. Assignment error, clipping, page mix and intended changes can all matter. Compare measured fixed text, prospective entries, reserved space and native OCR separately on the same form. Recover actual runs and characters, keep glyph advance and longest unbreakable segment, qualify true empty cells, record saturations, and use the same forward calculation before both fits and sampling.

## Equipment allocation and what the model sees

The [planner](../../src/document_ocr/synthesis/flow_v6/planner_6a_v61.py#L782) chooses an initial cover count. For relevant columns [the demand code](../../src/document_ocr/synthesis/flow_v6/planner_6a_v61.py#L220) takes a prefix of the shipment list and can use the entire equipment list on every rider. After both form stages [the certifier](../../scripts/certify_decoupled_block_flow.py#L171) can move one to three lead items onto an initially empty cover, then divide the remainder over riders. The style sampler uses the later assignment. These choices do not rewrite the conditions already sent to 1A.

Across the same 109 bills with equipment, I checked each target equipment identifier by literal presence within each HTML page section. All 358 assigned IDs occur on their expected pages under the respective assignment replays. V4 matches the planner cover count followed by ceiling-sized chunks of the remainder. V5 matches the later override using the document seed offsets 404 and 405. There are 34 rider bills including ten with two rider pages. No repeated ID across pages was needed to explain these panels. Literal HTML presence does not establish visibility, recognition or row ownership.

| Evidence | V4 | V5 |
|---|---:|---:|
| Identifier occurrences on covers | 113 | 156 |
| Rider bills with all equipment IDs off the cover | 33 / 34 | 9 / 34 |
| Rider bills split across cover and rider | 1 / 34 | 25 / 34 |
| Cover demand changes under page-specific assignment | 0 / 120 | 24 / 120 |
| Rider demand changes under page-specific assignment | 20 / 44 | 38 / 44 |
| Changed nodes including ancestors, cover / rider | 0 / 67 | 107 / 133 |
| Changed leaf nodes only, cover / rider | 0 / 33 | 35 / 66 |

**Controlled check.** First reproduce every original node demand for all covers and riders with `_retarget_page_demand_and_border`. Then substitute only the equipment list allocated to that page and its corresponding counts, keeping all other facts, blank topology, page position and description choice fixed. Compare the six float32 channels per node. In V5 **62 pages** change. This counts disagreements between the earlier estimate and the assigned rows within one run. The separate comparison of V4 and V5 HTML moves 43 IDs across 52 pages. Neither number measures extraction errors.

**Why the real prior still needs evidence.** The 122 / 1,557 compiled Train covers labeled `rider_deferred` are about 8% of *all* covers. The [teacher rule](../../src/document_ocr/synthesis/flow_v6/decoupled_block_extractor.py#L954) uses a multipage cover with no inferred manifest. It does not check for a rider or an actual identifier. In both pilots one of the 11 bills without equipment was assigned that style. The [sampler](../../src/document_ocr/synthesis/flow_v6/clerk_style_planner.py#L312) leaves the choice open when there is neither rider nor cover equipment.

I cross-checked a restricted subset of **Train only** using the [compiler's winning target lookups and raw OCR loader](../../scripts/compile_decoupled_block_corpus.py). Preserve the following selection counts so the limitations are visible.

| Eligibility for this diagnostic | Remaining bills |
|---|---:|
| Silver-tagged Train | 1,134 |
| Multipage | 722 |
| Later table or inline rider | 654 |
| At least one assigned equipment item | 621 |
| Within-bill unique assigned IDs, four Latin uppercase letters then seven digits after uppercase alphanumeric normalization | 581 |
| Full raw and compiled page counts equal | 536 |
| Every assigned ID found inside a single normalized OCR region somewhere | 525 |
| A designated rider carries an assigned ID and cover plus riders account for all assigned IDs | 201 |

On those 201 bills, 131 had no assigned ID found on the cover, 41 had disjoint cover and rider sets and 29 repeated at least one ID. Of those 131, **70 still have a compiled cover manifest block**. Searching the concatenated cover regions adds just one cover match. Restricting to the 112 bills with at least two equipment items gives 58 off-cover, 41 disjoint and 13 repeated. The other 89 are single-item rider candidates.

This uses a deliberately narrow string match to test the proxy. The page labels and targets are unverified, page-count equality is weaker than page identity, and missed characters, other equipment and extra occurrences outside those pages were not resolved. A cover block could carry a legitimate summary or a wrong association. Use these cases to sample a blind review of IDs, summaries and repeats. Do not adopt any of these rates as a training prior.

## Stage 1B changes and the comparison that matters

The saved blank checkpoints have different effective objectives. The geometry Smooth L1 coefficient went from 2.5 to 0, the margin coefficient from 2.5 to .4 and the macro overlap coefficient from 2.5 to 1.0. Geometry still has velocity supervision. The current [loss](../../src/document_ocr/synthesis/flow_v6/blank_form_flow_model.py#L519) retains a .05 absent-geometry weight and existence supervision across all valid tokens. The saved best epochs are 100 and 75, with totals 1.30717 and 1.15325. **Do not rank those totals.** Their definitions differ.

The [latest sampler](../../src/document_ocr/synthesis/flow_v6/blank_form_flow_model.py#L690) admits more teacher geometry. Reapply just the coordinate rules to existing active values, independent of prediction quality. For captions count local x offsets above .65, y above .30 or widths below .14. For macro boxes use the distinct rotated and non-rotated bounds in the code and compare the largest absolute difference in x, y, width and height.

| Perfect-input constraint test | V3 rule, Train / Val | Later rule, Train / Val |
|---|---:|---:|
| Caption affected, out of 29,890 / 2,805 | 13,234 / 1,197 | 6,026 / 552 |
| Macro affected above 1e-8, out of 16,308 / 1,281 | 6,190 / 373 | 3,764 / 193 |
| Macro affected above .03 | 1,967 / 131 | 189 / 10 |

This is a meaningful improvement in representable geometry. It does not show that the corrected boxes are right. On the exact collated targets, the current containment expressions in the loss still penalize 3,101 Train and 237 Val active leaves, and 2,351/16,039 Train and 131/1,226 Val active nonrotated macros above 1e-6. Separately, after the [overlap loss's box clamps](../../src/document_ocr/synthesis/flow_v6/blank_form_flow_model.py#L444), intersection exceeds half the smaller area in 1,917/50,857 unordered active nonrotated macro pairs in Train and 111/3,288 in Val. Of the Train pairs, 578 involve bottom-left legal text and footer auxiliary captions. This last threshold is a diagnostic screen, not the loss formula. A paragraph's enclosing rectangle may contain whitespace usable for writing. Recover line-level geometry, real ink, obstacles, overlaps and permissible insets before deciding what to penalize.

### Matched blank-model replay

The saved certification numbers at guidance 1.15 appear to improve from .9199 to .8884 on the 174 features. However, the saved **reference** average also changed, from 35.95 to 37.02 pseudo-lines on the same 169 covers. I therefore loaded both checkpoints on CPU and generated from the same 169 compiled form layouts with the same current sampler, 40 steps and guidance 1.15. I used seeds 3401, 3402 and 3403, one batch in file order per seed. I scored each result two ways.

* [The blank-specific expansion](../../scripts/train_blank_form_flow.py#L62) emits 6,257 reference pseudo-lines.
* [The combined expansion](../../scripts/train_block_clerk_flow.py#L100) with no Clerk blocks emits 6,133. On identical references the line counts differ for 82 covers and the 174-feature vectors differ for 115 by NumPy's default `allclose`.

Each expansion used a 1,654 × 2,339 page, empty target, and the repository spatial features on both sides. For the primary comparison I verified exact cover order against the 169 V6.1 Val documents, shuffled the 125 sorted distinct proxy family IDs with NumPy `default_rng(3401)`, and split that permutation into five parts. Each measured cover and its sample stay in the same held-out fold as their family. I standardized using the other folds and applied the existing L2 logistic fit at 3.0 and ROC scorer. The footer subset is zero-based features 108–143 and 171–173. Numbers are means of the five folds, then the three seeds. [Full per-seed evidence](pilot-blank.json) also includes the existing shuffled-row CV on each replay. Arrays list the blank-specific expansion first.

| Lower AUC means harder to distinguish | V3 checkpoint | V5 checkpoint |
|---|---:|---:|
| 174 features, blank-specific expansion | .8814 | .9004 |
| Footer, blank-specific expansion | .7262 | .7154 |
| 174 features, combined expansion | .8861 | .9090 |
| Footer, combined expansion | .7269 | .7242 |

The newer checkpoint has a slightly better mean footer score, and worse overall discrimination on all three seeds under both expansions. Neither meets the historical .68/.65 blank screen. This replay holds the *current* decoder fixed, so its outputs need not reproduce either historical run. Device, random draws, sampler settings, split handling and the expansion can matter. Three sampling seeds are not three independent training runs. Compiled references still carry label errors. This is insufficient evidence to rank complete generators or select loss weights, but sufficient reason to version the evaluator and use common controls.

### A geometry experiment needs fresh bindings

The external `scratch/diag_a1_a15_a2.py` tries all four combinations of measured and generated 1A/1B geometry. The changed-1A arms still use the original `ClerkBlockSpec.home_box` and the measured-macro arm retains absolute page positions. In a separate CPU reproduction of just 1A, use its 48-page chunks, 48 steps, guidance 1.15 and seeds 3401 plus the chunk start. Compare the four edges returned by [home resolution](../../src/document_ocr/synthesis/flow_v6/decoupled_block_schema.py#L526) under the original Clerk styles to the supplied home boxes. On measured forms, none of 3,062 cover homes differ by more than .0001. On the generated geometry, **3,019** differ by more than .01 across all 169 bills, including **1,443** by more than .05 across 162 bills.

These are changed coordinates, not model errors. They show that a fixed physical home is an invalid control after moving the walls. Keep logical identity, rebind to the changed cells, recalculate width-dependent requests and obstacles, and register or regenerate page-absolute material with known relationships. Keep a separate incompatible count where no valid transport exists. This probe stopped at home comparison. It did not estimate the downstream gain from rebinding.

## Style, requests and placement

### Style labels versus sampled choices

On 1,557 training covers the inferred freight block exists on 1,213. Of these, 900 are assigned cargo-area placement. The remaining 344 covers without an inferred block all receive footer by the [teacher default](../../src/document_ocr/synthesis/flow_v6/decoupled_block_extractor.py#L922). On Val, the corresponding counts are 75/135 and 34/34. Among the 109 pilot shipments with a payment arrangement, sampled cargo-area choices were 38 in V2, zero in V3 and V4, and **one in V5**. These are choices, not inspected print locations. The [training and authoring features](../../src/document_ocr/synthesis/flow_v6/clerk_style_planner.py#L180) still represent different events. The [earlier paired checkpoint probe](v3.md#the-trained-v3-style-planner-under-authoring-conditions) isolates that sensitivity. Selecting a different placement distribution by hand would not repair the missing applicability or mismatched feature.

The same applies to IDs. Eleven of 52 Train covers with at least one inferred party corner still have the single global inline choice. Recover per-owner exceptions and inspected negatives. Mask unknown or inapplicable decisions in both the loss and later-head conditioning. Score a sampled style and the realized typography and location separately.

### A placement request the training formula cannot produce

For `C` characters, the [training estimator](../../src/document_ocr/synthesis/flow_v6/decoupled_block_extractor.py#L1032) divides by at least 16 characters per line. Thus the largest possible estimated count at any width is `min(24, max(1, ceil(C/16)))`. All 34,334 Train and 3,295 Val blocks obey it. The [authoring helper](../../src/document_ocr/synthesis/flow_v6/decoupled_block_schema.py#L596) instead imposes a minimum equal to the number of payload items before truncation to 24. A manifest can have ID, size, seal and other fields on one physical row. The count used for `n_subitems` is separately overridden to equipment count there. The teacher used OCR region count. [Both estimates reach the placement model](../../src/document_ocr/synthesis/flow_v6/block_clerk_flow_model.py#L359).

I replayed each saved target and Clerk style using the same profile and date draw sequence, pre-Flow trees and the verified page ID assignments. This test is independent of the eventual home width because the failing lower bound exceeds the largest line count possible at *any* width. Counts describe reconstructed requests before placement. They do not measure text wrapping after rendering.

| Probe | V4 | V5 |
|---|---:|---:|
| Replayed requests | 2,699 | 2,733 |
| Impossible estimate under the current training definition | 93 | 114 |
| Of which, manifests | 85 / 120 | 106 / 144 |
| Of which, package blocks | 8 / 120 | 8 / 120 |
| Pages and bills affected | 89 pages in 77 bills | 107 pages in 78 bills |

The [V3 chapter's 2,768 replay](v3.md#what-v3-asks-the-clerk-to-print) used V2 saved style choices. Repeating with V3 styles gives 2,699, the same count as V4. Holding V4 styles fixed and changing only the allocation gives 2,723 requests and the same 114 impossible estimates. The actual V5 replay uses its own sampled styles. A new compilation must distinguish logical items, fields, row grouping, heights, typed runs and detected regions and pass the same typed payload through one forward feature calculation.

### Missing and unreliable homes

Three examples from the [role counts](pilot-inputs.json) show where to focus secondary reading. The aggregate maps count occurrences and omit zero keys.

| Cover role | Train | Val | V5 requested |
|---|---:|---:|---:|
| Consolidator | 0 | 0 | 1 |
| Transshipment | 11 | 1 | 10 |
| Notify party ID corner | 26 | 0 | 14 |

Consolidator also has zero later-page blocks. The current role embedding receives no direct positive examples for that role. A zero is a finding about the projection. It does not establish that the real pool has no such offices. Search the real sources for those responsibilities and their competitors and report the unsupported tail explicitly. On later pages V5 asks only for 113 B/L numbers, 108 carrier names and 44 manifests. Of 4,970 current later-page training blocks, 3,522 use other roles. Many need review, and any verified legitimate examples need a corresponding authoring path.

The current [locked roles](../../src/document_ocr/synthesis/flow_v6/decoupled_block_schema.py#L104) include delivery and forwarding agents. Applying the [sampler's deterministic calculations](../../src/document_ocr/synthesis/flow_v6/block_clerk_flow_model.py#L740) to exact encoded boxes, with just those two roles removed from the locked set, reproduces all three V3 movement counts. The current set gives the following differences.

| Largest absolute change in x, y, width or height | Above .01 | Above .05 | Above .20 |
|---|---:|---:|---:|
| Train with those two roles excluded from locking | 21,837 | 14,135 | 5,108 |
| Train with current locking | 22,376 | 14,545 | 5,216 |
| Val with those two roles excluded from locking | 2,106 | 1,339 | 471 |
| Val with current locking | 2,173 | 1,398 | 495 |

On the current path 1,052/1,191 Train and 154/155 Val agent blocks take the locking branch. Resolved leaf boxes match the stored homes to .0002. **249 Train delivery blocks** have a home equal to the export-reference auxiliary leaf. In 239 of these the measured center lies outside it, and 180 sampled boxes extend more than .01 below it. Val gives 39, 39 and 35. Another 31 Train and one Val forwarding blocks have that proxy home. These are conflicts between a measurement and an assumed anchor. Neither is proof of ownership. Record heading, permitted and observed hosts, competing entries, actual ink and allocation separately. Apply hard constraints only to verified boundaries.

## Rendering and acceptance

**Before browser fitting.** I replayed the noon realizer at hash prefix `b8e13c01` on all stored form pages, with the saved cover styles and empty Clerk block lists. Use seed 42 plus document position within split and a synthetic negotiable B/L with two originals, no equipment, a four-letter carrier code and prepaid freight. Compare the ordered complete `BLANK_FORM_STATIC` divs for blank-only and filled mode. They differ on **43/1,557 Train and 11/169 Val forms even with no Clerk blocks**. Clearing the payment arrangement removes every one of these differences. The [freight branch](../../src/document_ocr/synthesis/flow_v6/block_realizer.py#L529) inserts typed rows and enlarges its obstacle before later printed elements. In separate blank-only full HTML tests, changing two originals to three changed 1,450/140 Train/Val forms, changing the four-letter code changed 69/12 and adding one equipment stub changed 1,553/166. The counts measure sensitivity, including potentially legitimate variant changes. Each change needs an explicit owner and selection time.

The [manifest headings](../../src/document_ocr/synthesis/flow_v6/block_realizer.py#L865) are emitted by the Clerk table branch but marked static. The table-header border signature identifies 346 of these nodes in V4 and 390 in V5. A DOM test that merely removes typed elements will retain such content-dependent headings. Keep dynamic section labels distinct from the original form. The cargo totals strip and auxiliary charge rows also require evidence, visibility and contradiction checks.

**After browser fitting.** I loaded every saved HTML twice in Chromium 159.0.8154.58 using the certification CDP wrapper in print mode. First remove non-static `.cf-line` elements before running [the production fit script](../../src/document_ocr/synthesis/flow_v6/clerk_autofit_js.py), then fit the intact HTML independently. Match fitted static elements by order and verify identical page and subclass. Compare inline display, width and font size. The expansion and scaling counters match each archived physical summary exactly. These are DOM visibility changes. They do not prove that the correct glyphs survived on paper or OCR.

| Matched browser outcome | V3 | V4 | V5 |
|---|---:|---:|---:|
| Visible fitted static lines in control | 8,601 | 9,273 | 12,948 |
| Static lines lost / bills affected | 85 / 49 | 53 / 26 | 156 / 54 |
| Captions lost / visible control captions | 35 / 3,805 | 20 / 3,399 | 36 / 3,476 |
| Bills losing captions | 29 | 17 | 23 |
| Legal lines lost | 34 | 27 | 107 |
| Additional static lines resized | 33 | 9 | 13 |
| Target lines below 5 pt / target lines | 20 / 5,716 | 9 / 5,603 | 13 / 5,576 |
| Width expansions / scaling operations | 742 / 3,070 | 461 / 1,706 | 488 / 1,868 |

V4 improves this loss measure considerably. V5 has far more legal material and more losses. The caption denominator also changes. Do not equate fewer evictions with more true labels present. Compare original reference recall, the chosen form variant, emitted lines, post-fit visibility and actual observation. [Browser and gate counts](pilot-outcomes.json) distinguish all evictions from additional static losses caused by entering content.

### Same 120 shipments through OCR

All 120 ordered targets, IDs, seeds, intended page counts, palette, DPI and scan profile match across V3, V4 and V5. Each has 233 OCR pages and no reported PDF overflow. All saved Clerk style objects match from V3 to V4. Sixty change from V4 to V5. I replayed both checks on the actual stored OCR using [the certification functions](../../scripts/certify_clerk_gpt.py#L607). The per-check totals reproduce the reports. The discrimination scores below are the saved development results versus the real 149.

| Measure | V3 | V4 | V5 | Development reference |
|---|---:|---:|---:|---|
| Policy.CURRENT | 102 | 106 | **111** | ≥111 |
| Verbatim and contradiction check | 92 | 92 | 93 | Separate diagnostic |
| Both | 85 | 85 | **89** | Separate diagnostic |
| Neither | 11 | 7 | 5 | Lower is better |
| 26-feature AUC | .9791 | .9683 | .9742 | ≤.75 |
| 174-feature AUC | .9700 | .9583 | .9462 | ≤.72 |
| Footer AUC | .7929 | .8842 | .8218 | ≤.64 |
| Within-layout diversity | .5730 | .5472 | .5710 | ≥.55 |

From V3 to V4, 14 bills gained a dual pass and 14 lost it. From V4 to V5, 20 gained and 16 lost. V5 passes both for five of six multiple-notify and all four delivery-plus-final-destination examples. Preserve those cases as regression controls. **The 92.5% policy result meets the numerical target on this panel. It is not a measured gold yield.** In [the same controlled destination-handover replacement](v3.md#a-direct-test-of-the-acceptance-checks), none of the 61 interventions changes status under either check or retention under policy in any of the three runs. Dual checks accept and retain either answer on 41 V3, 44 V4 and **46 V5** examples, including 17 V5 examples without a load mode.

The [1A service demand](../../src/document_ocr/synthesis/flow_v6/planner_6a_v61.py#L216) looks for load and movement. Substituting just the destination endpoint leaves the complete reconstructed plan equal in 61/61, including 41 with a service leaf. Removing both keys can change whether a service group is requested because the [planner checks object presence](../../src/document_ocr/synthesis/flow_v6/planner_6a_v61.py#L565). It leaves 46/61 plans identical. These tests are distinct from the [block builder](../../src/document_ocr/synthesis/flow_v6/decoupled_block_schema.py#L817), which reads different endpoint names. Two different destinations can legitimately need the same space. The actionable failure is the combination of missing directed payload and an acceptance check that cannot distinguish the two labels. The 46 cases are a verification counterexample, not an estimate of wrong originals.

### What changed in the OCR distribution

| Page function from the matched planner replay | Pages | V4 native regions | V5 native regions | Difference |
|---|---:|---:|---:|---:|
| Cover | 120 | 9,558 | 9,674 | +116 |
| Table rider | 33 | 1,307 | 1,159 | −148 |
| Inline rider | 11 | 370 | 340 | −30 |
| Legal terms | 69 | 4,102 | 7,752 | +3,650 |
| **Total** | **233** | **15,337** | **18,925** | **+3,588** |

The entire net increase is accounted for by legal sheets. Other pages together lost 62 regions. On the legal sheets the HTML lines tagged legal before fitting rose from 3,858 to 7,592. That identifies the page type and a change visible before OCR. Counts alone cannot distinguish an improved legal page from excess repetition. Verify paragraph content and line grouping. A shift of equipment onto the cover can also legitimately reduce rider content. Use scope-aware expectations for the actual allocation.

For comparison I grouped real 149 and each pilot by the exact pair of observed page count and target equipment count, counting missing lists as zero for this diagnostic. For each shared stratum I weighted both means by the smaller group size, using all records within the group. The weights sum to 93 on each side. This standardizes those two factors and does not balance all families, geographies, scan types or page functions. [Full counts, including horizontal halves and fixed height bands](pilot-coverage.json), use the top of each OCR box and its horizontal midpoint for those bands. The [same-line feature](../../src/document_ocr/synthesis/direct_layout/realism_audit.py#L169) counts successive native-order regions on the same page with at least half the shorter height overlapping vertically. It aggregates all pages within each bill.

| Matched mean | Real | V3 | V4 | V5 |
|---|---:|---:|---:|---:|
| Cover regions | 109.65 | 79.34 | 80.44 | 80.42 |
| Total later regions per bill | 63.97 | 31.51 | 38.67 | 67.59 |
| Same-line rate | .4322 | .3231 | .3099 | .3099 |
| Mean absolute vertical start change | .01006 | .01399 | .01342 | .01164 |

Even after this adjustment, the cover is short by about **29 regions** and same-line structure remains far below the reference. V5's upper 32% of the cover averages 24.55 regions against 36.56. The bottom 26% gives 17.74 against 24.84. These slices localize where to inspect headers, party blocks, competing offices, repeated cues and execution fields. They are not instructions to insert a quota of extra strings. Recover complete printed runs, blank cells, observed entry groups and their OCR splits. Judge content, associations and geometry by actual section, layer and page function as well as by these coarse bands.

## V6 caption rules and later results

**Decision for the rebuild.** Review blank caption presence independently of the sampler. Keep shared labels, empty fields and uncertain readings distinct. Test host alternatives on cases where the preferred cell is missing. Continue using the same inspections of planner demand, style, request construction, realized ink and directed evidence. These requirements survived the pilot edits.

I captured the three changed files around 12:13 CET, checked the completed V6 panel around 12:18 and rechecked files at 12:19. The [snapshot record](pilot-pins.json) distinguishes those versions. The V5 and V6 batch manifests are **byte-identical**, including sampled Clerk styles. Their HTML digests and OCR differ. Keeping only the manifest would lose the experiment. No further change to the checked training rows, 1A planner, 1A weights, V5 blank checkpoint, style or placement weights was detected in that interval. The V6 experiment includes changes to blank sampling, rendering and a temporary host rule. The available records do not isolate the causal effect of each on OCR.

### How many captions the rule adds

At [the V6 existence decision](../../src/document_ocr/synthesis/flow_v6/blank_form_flow_model.py#L658) a first-page leaf of one of 25 roles on a ruled or semi-ruled form is assigned a caption even when its score is below .24. The score is the mean of a continuous output and the sigmoid of a separate logit. The test for a numbered document precedes this override. An added caption can itself receive a number and displace subsequent numbers. The V6 macro defaults are .48 generally, .36 for header auxiliary metadata, bottom-right legal, bottom terms and freight headers, and .78 for rotated margins. Record the effective settings and each pre-rule decision. These are experimental sampling choices.

I read the role set directly from the sampler, checked all 25 had caption mappings, and joined the eligible leaves to the compiled captions by exact page and node index. [Per-role and replay results](pilot-captions.json) preserve the denominators.

| Compiled reference on eligible covers | Train | Val |
|---|---:|---:|
| Bills | 1,528 | 161 |
| Slots across the 25 roles | 29,245 | 3,103 |
| Present | 19,468 | 2,092 |
| Compiled absent | 9,777 | 1,011 |
| Bills with at least one such absence | 1,528 | 161 |

The Train positives range from 1,311/1,528 for shipper to 577/1,528 for signature or stamp and 105/365 for final destination auxiliary. Freight payable at has 635/1,528. Absence could be a valid convention, shared text, an incorrect slot, obscured print, or a compiler miss. **The 9,777 are review candidates. They do not establish that one third of real cells should be blank or that the compiler missed one third of the labels.**

I repeated the V5 checkpoint CPU test on the identical 169 Val covers, in the same order, 40 steps and guidance 1.15. I instrumented the in-memory sampler immediately after the presence decision to count each below-threshold addition and identify the compiled label for that leaf. The raw count is also reproduced by the earlier [matched V5 replay](pilot-blank.json).

| Seed | Raw captions | After override | Added to compiled positive | Added to compiled negative | Covers with overrides |
|---|---:|---:|---:|---:|---:|
| 3401 | 2,538 | 3,584 | 570 | 476 | 161 |
| 3402 | 2,517 | 3,622 | 630 | 475 | 160 |
| 3403 | 2,580 | 3,655 | 619 | 456 | 161 |

Across repeated draws, 1,407 of 3,226 additions disagree with the compiled presence label. The observations repeat the same forms. These are model decisions before printing. They cannot measure the correctness of a heading against the underlying page. For training retain the original image, slot and local lines and an independent inspection of whether the caption is local or shared. For testing preserve the raw score, forced choice, numbering, obstacles, fitted result and OCR. Vary only the override on identical proposed layouts, then test macro thresholds and rendering separately. Compare slot recall, wrong headings and displaced entries together on unseen families.

### A delivery-agent rule that the panel cannot test

During V6 the last candidate for `delivery_agent_block` changed from the cargo area to a sequence of carrier notice, witness footer and footer area, after the same delivery, forwarding and export-reference choices. By 12:19 the [mapping](../../src/document_ocr/synthesis/flow_v6/decoupled_block_schema.py#L212) had returned to its earlier digest. I compared the two preference maps with the same home resolver, leaving all other calculations fixed. [The results](pilot-inputs.json) are under `delivery_agent_home_replay`. Count a change when at least one resolved edge differs by more than .0002 of the page dimension.

* The earlier rule reproduces all 884 Train and 125 Val stored delivery homes to that tolerance. The temporary rule moves eight Train homes and no Val homes. The eight go to the witness area. One of the eight measured entry centers lies inside the prior home and zero inside the new one. Neither candidate has reliable support there.
* All 57 V6 targets with a delivery agent already have its own leaf on the reconstructed cover before 1A. Neither alternative changes a home on this panel. That switch cannot explain the panel's extra delivery errors through this resolution path. It leaves the export-reference competition in both versions.

Select separate examples with no preferred leaf, multiple offices, a legitimate entry in a free area and a label that belongs to a different office. Measure which host is supported and whether the inherited constraints still allow it. Geometry tolerances are for reproducing bindings. The independent evidence decides ownership.

### What V6 changed in the 120 bills

I repeated the exact [input reconstruction](pilot-inputs.json), [paired browser and acceptance tests](pilot-outcomes.json) and [OCR comparison](pilot-coverage.json). The aggregate pre-Flow conditions, page allocations, role counts, style counts and demand conflicts reproduce the V5 values, including 24 cover and 38 rider disagreements and 114 of 2,733 requests outside the training formula. The source still estimates lines using payload count and asks for `receiptStage` and `deliveryStage` in the service block. Later changes to those definitions require a fresh replay.

| Same shipments | V5 | V6 |
|---|---:|---:|
| Pre-fit cover caption lines | 3,032 | 3,669 |
| Pre-fit cover target lines | 4,536 | 4,515 |
| All control static lines visible after fitting | 12,948 | 13,535 |
| Static lines lost / bills affected by entry | 156 / 54 | 134 / 46 |
| Caption losses / visible control captions, all pages | 36 / 3,476 | 26 / 4,114 |
| Bills losing captions | 23 | 19 |
| Legal lines lost | 107 | 98 |
| Target lines under 5 pt / target lines | 13 / 5,576 | 15 / 5,555 |
| Hidden auxiliary lines | 9 | 21 |
| Cover OCR regions | 9,674 | 10,238 |
| Cargo rider OCR regions | 1,499 | 1,500 |
| Legal page OCR regions | 7,752 | 7,752 |
| Matched cover mean, real 109.65 | 80.42 | 85.45 |
| Matched same-line rate, real .4322 | .3099 | .3321 |
| Policy / verbatim / both / neither | 111 / 93 / 89 / 5 | 104 / 94 / 87 / 9 |
| 26-feature / 174-feature / footer AUC | .9742 / .9462 / .8218 | .9557 / .9436 / .7994 |
| Within-layout diversity | .5710 | .5561 |
| Reported PDF overflows | 0 | 0 |

**The new density is concentrated on covers.** Of 565 additional OCR regions, 564 are on the cover. The adjusted shortfall is still 24.20 per cover. The upper 32% averages 26.01 against 36.56. The bottom 26% averages 18.74 against 24.84. Heading counts, detected regions and associations are different quantities. Text may be split or joined, and a visible heading can displace an entry. Preserve source grouping, shared walls, actual baseline alignment and local clearance. The [realizer](../../src/document_ocr/synthesis/flow_v6/block_realizer.py#L289) snaps captions to walls and [aligns neighboring entries](../../src/document_ocr/synthesis/flow_v6/block_realizer.py#L723). Evaluate these adjustments against the measured deviations and permitted exceptions, before and after each operation.

Four bills gained a policy pass from V5 and eleven lost it. Twelve gained a dual pass and fourteen lost it. Of the small regression sets, multiple-notify dual passes fell from 5/6 to 4/6, and delivery-plus-final-destination from 4/4 to 2/4. The V6 policy report includes four issue-date and three delivery-agent address rejections. These are reasons reported by the checks. They do not identify which step caused each problem. Review the same occurrence through request, placement, fit and OCR, including newly failing cases and controls. On all 61 handover interventions the results were unchanged again. **45 of 87 dual passes** still accept and retain either destination, including 16 without a load mode. The verification gap survives.

The comparison uses the Phase 3 Gate B row in `decoupled_blank_form_and_block_clerk_spec.md` at line 171. The opening objective is stricter, including 93–95% policy and .56 diversity. V5 clears the 92% development policy threshold alone among V3–V6. V6 retains the .55 development diversity floor and zero overflows. Neither clears the full development gate or the stricter objective. The 149 real documents are an exposed development reference. These comparisons do not establish transfer to new real bills.

### Cross-check against the new Gate B gallery

I read the external `flow_v62_gate_b_gallery.md` added at 12:19 CET. The V5 and V6 policy, verbatim and realism figures are consistent with the saved reports. Its proposed explanation of the policy loss conflicts with two independent checks. This affects what the team should collect and which changes should be treated as fixes.

**1. The reverted rule did not change the requests in a controlled replay.** I compared the complete request lists using the two actual preference tables after running 1A on CPU, with the V6 manifest seeds, 48-page chunks, 48 steps, guidance 1.15 and sampling seed 9850000 plus the chunk start. I used the observed page assignments, saved styles and identical surface and date randomness in both calls. The only change was the delivery-agent preference list supplied to the resolver in memory. All **2,733 of 2,733 requests** on 233 pages, including all 57 delivery-agent requests and every home box, were equal. This does not depend on recreating GPU coordinates. [Applying 1A](../../scripts/certify_flow_v61.py#L84) preserves each leaf role. [The resolver](../../src/document_ocr/synthesis/flow_v6/decoupled_block_schema.py#L563) selects the first available role. With a delivery-agent leaf already present it cannot reach the changed candidates. I found no other reader of that preference map in the synthesis source or scripts.

The original V5 and V6 OCR provide a separate check. I split the [observed policy transitions](pilot-outcomes.json) by whether a delivery agent existed in the unmodified target.

| Delivery agent in target | Bills | Both versions pass policy | V5 only | V6 only | Neither |
|---|---:|---:|---:|---:|---:|
| Yes | 57 | 49 | 5 | 1 | 2 |
| No | 63 | 51 | 6 | 3 | 3 |

Six of eleven lost passes occurred on bills **without a delivery-agent request**. Reverting the mapping keeps it consistent with stored homes. It cannot alone restore V5 policy performance on the inspected path. Which other change caused each loss is unresolved. The useful next comparison holds the realized 1A pages, style choices, request lists, per-page sampling noise and scan settings fixed. Cross caption override off/on with prior/new macro thresholds and prior/new renderer. Rebuild affected 2B inputs each time and separately replay the same proposed entries with both renderers. Trace the eleven lost and four gained cases at each boundary, keeping the other 105 in the denominator. Preserve the versions first. Exact historical attribution requires the actual historical source and options.

**2. Treat the four-way comparison as directional evidence for 1B.** The inspected `scratch/diag_a1_a15_a2.py` selects the V3 blank checkpoint, measured styles and existing Clerk requests. Its A1 to A1.5b contrast on unchanged 1A geometry is useful. The reported footer AUC rises from .5149 to .7166 when replacing the compiled blank. This justifies prioritizing the blank. It does not isolate a fraction of the full V6 OCR gap. The test uses pseudo-regions, a cover-only reference, and no new style decisions. In the changed-1A arms the [binding check](#a-geometry-experiment-needs-fresh-bindings) found 3,019 displaced homes. A near-chance footer classifier in one such arm cannot certify 1A, 2A or 2B on full documents. Keep all their data views.

**3. Reconcile the labels before assigning a quota of missing print.** The [V3 traced training covers](v3.md#where-evidence-went-in-v3) leave 44,234 initially static and 8,631 initially Clerk regions unused across 1,557 covers, averaging 28.41 and 5.54 respectively. These include uncertain layer assignments. An unused region need not be a distinct printed line or a missing macro. The observed mean V6 cover gap against the 149 is 26.13 regions unadjusted and 24.20 after matching. Neither number counts missing fixed material. Audit the uncovered runs first, preserving multiple occurrences, shared and mixed elements. Also keep [the actual teacher lineage](v3.md#source-page-and-block-reconciliation). The historical 420 are R34 real-train and only 338 of the 1,134 silver-tagged bills come from the R34v2 silver pass.

**4. Check which controls are paired.** I compared sorted-key target JSON, exact seeds where present and ordered acquisition settings against the V6 manifest. [Control comparison counts](pilot-outcomes.json) are under `gallery_controls`. The five local ClerkGPT v2 variants match all 120 ordered targets, scan profiles and DPIs. None of their five archived policy counts (51, 79, 85, 105, 107) reproduces the gallery's 55.8% on 120. Keep that comparator unverified until its artifact is identified. The available Option B raw 1,860 have zero matching seeds and zero identical full targets. The selected 1,488 also have zero identical targets. [The actual certification](../../scripts/certify_clerk_gpt.py#L650) draws 120 of those selected records with Python seed 3401. Use that result as a distribution comparison. For a paired test start from the same prospective fact IDs, preserve links through rewrites and compare all attempts before conditioning on acceptance. The [earlier controls](inputs.md) describe the checks on the historical score definitions and novelty reference.

### How to reproduce and extend the comparison

Use the [original pins](pins.json), apply the five follow-up overrides and additional digests from [the pilot snapshot](pilot-pins.json), then use the three timed source digests for V6. The subsequent drift entry records the reverted home rule. HTML digests are computed from the ordered file contents, separately from the manifest. The snapshot identifies observed files. Reproducing an overwritten source version requires its archived bytes. Preserve these in future runs along with effective options, software versions and the intermediate tensors and proposals.

The gate counts are per bill. Transition keys give earlier and later status in order, with 1 for a pass. The reference for the V4/V5 transitions is V3 and for V6 it is V5. Use `vs_previous` for direct neighbors. In the coverage file use each candidate's `matched_real` as its reference. The standalone real row uses the entire real population. In the input file the contexts are reconstructed V4–V6 plans. Missing roles in a count map have zero occurrences. This is different from a verified negative label.

For further edits, use the [change table](model-data-contracts.md#if-the-next-pilot-changes-something). Freeze the same paired panel for diagnosis and add independent cases that actually exercise each changed branch. Regenerate only affected views after checking their dependencies. Do not select real supervision from agreement with the latest generated layout.
