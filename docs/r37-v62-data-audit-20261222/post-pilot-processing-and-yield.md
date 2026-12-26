# Processing after the final V6.2 probes

[Main rebuild plan](../r37-v62-training-data-audit-and-rebuild-2026-12-22.md) · [Per-model requirements](model-data-contracts.md) · [Pilot results](pilot-alignment.md) · [Aggregate measurements](post-pilot-counts.json)

22 December 2026, Ljubljana. Scope is supervision for the document generators. All new counts below come from read-only diagnostic work. No document has been admitted, relabelled for training or sent to an inference provider in this pass.

## What changed since the pilot review

**No newer supervision change surfaced.** I checked the final effective files after the delivery-agent reversion. All 125 distinct repository inputs, 15 external inputs and 20 earlier aggregate files in the audit matched their saved digests. The ordered HTML digests reproduced for all six 120-bill panels. I also looked for later unpinned code, model outputs and design notes. The latest local training evidence remains the V5 blank checkpoint and V3 Clerk checkpoints, with the V3 compiled corpus. The latest completed certification remains V6. I found no separate post-reversion result. These are local observations, with no assertion about unpublished work elsewhere.

The plan keeps the following distinctions.

| Change or observation | Consequence for data processing |
|---|---|
| The revised builder carries the second notify party and distinct final destination through to markup in the earlier controlled cases. | Retain each occurrence and its owner. Keep passing and failing cases through fitting and recognition. Retire a blanket assumption that the authoring path always drops these facts. |
| V5 and V6 move equipment after the partition request. | Derive one page allocation from the verified mentions and use it in the planner, both Flow inputs where relevant, style and entry requests. Distinguish a summary, a repeat and a split list. Recompute affected inputs after a move. |
| V6 changes caption decisions, thresholds and fitting. | Recover observed caption presence independently. Preserve shared headings, inspected blanks, obscured slots, misses and the reason for an override. The sampler cannot validate the source. |
| The temporary delivery fallback was reverted. | No relabelling of delivery agents into the footer. The [controlled replay](pilot-alignment.md#cross-check-against-the-new-gate-b-gallery) changed zero of 2,733 requests. Add cases with missing and competing host cells because the panel does not exercise the changed branch. |
| The new blank fit changed objective weights. | Keep historical grade as provenance. No active grade discount was found. Qualify every required target, then give approved targets unit grade weight. Loss coefficients, applicability masks and exposure by family are separate decisions. |
| Gate B improves on some measures while 45 of 87 V6 dual passes still accept both incompatible destination answers in a controlled check. | Keep the historical numbers for comparison. Add independent evidence for each direction, owner, unit and omission. A passing policy decision cannot promote a label to gold. |

The [V6 results](pilot-alignment.md#what-v6-changed-in-the-120-bills) remain 104/120 policy, 94/120 verbatim, 87/120 both, .9436 layout AUC and .7994 footer AUC. The exposure and generalization limits in the earlier plan still apply. The new priorities below come from the scale and composition of the recovery opportunities.

## How many additional documents are in scope

There are three different counts. An **original** is an input file. A **face** is a physical front page that can provide form evidence. A **training bill** must also have a resolved identity, eligible split, appropriate source quality and verified supervision for a specified model. A single PDF can include several bills. Several files can show the same shipment. Use one count per question.

### From the inventory to a review queue

The [local population](local.md#what-remains-outside-the-current-experiment) contains 584 maritime-classified originals outside current and reserved cohorts. I independently rejoined the source, split, exclusion and version records. The 13 hard holds contain 32 pages. Excluding them leaves **571 local files with 1,787 pages**. Adding the previously verified 123 upstream maritime files with 241 pages gives **694 files with 2,028 pages**. This is the broader retained-class review inventory.

I then compared covers to the 1,557 training, 169 validation, 351 protected, 164 reserved and 13 hard-held sources. Among the 571, **92 match a training cover and four match a protected cover** at 200 dpi. The 475 remaining files contribute 471 distinct cover images under this screen. This step only suppresses repeat counting. All original pages and their relationships still require a disposition.

| Local cohort | Files after hard holds | Matching known covers | Distinct other covers | Both reviewers saw a populated maritime face | Pages in those files |
|---|---:|---:|---:|---:|---:|
| Filtered earlier | 224 | 42 | 182 | 180 | 356 |
| New297 template flag | 147 | 0 | 147 | 147 | 943 |
| Earlier template flag | 65 | 0 | 65 | 63 | 138 |
| Passed screen, no parsed answer | 10 | 1 | 9 | 7 | 17 |
| Sparse or low signal | 69 | 3 | 66 | 1 | 2 |
| Quarantined repeated covers | 56 | 50 | 2 | Separate copy investigation | — |
| **Total** | **571** | **96** | **471** | **398 of 469 screened** | **1,456** |

**The template flags have the highest immediate review value.** The two readers saw a populated maritime face on 210 of the 212 distinct template-flagged covers. Some may be close copies of evaluation examples. Keep all existing protection checks and [stronger overlap warnings](splits.md#distinguishing-a-shipment-from-a-form). First test shipment identity using the original and related pages, then separately tag family overlap. Only one of 66 sparse or low-signal covers had two positive readings. Review later pages and ambiguous files in that group before spending effort on field-level extraction.

Of the 398, 312 are multipage and 99 exceed five pages. Only 264 pass the embedded-text and ink screen described below. A text-only admission rule risks removing a large part of the opportunity. The screen does not determine authenticity, complete legibility, uniqueness of shipments or usable labels.

**A correction to the scope of the earlier duplicate result.** The [six quarantined cover groups](splits.md#confirmed-page-drift-after-quarantine) had no exact match in the original base compilation under its raster check. Comparing original PDF pixels against the expanded population found that 50 of the 56 now have a matching cover among **eight of the 89 additions**. All eight matches are outside the 1,468 base fit. The six groups contribute just two additional distinct covers against the expanded set. The earlier 54 unquarantined later pages remain separately interesting. Recompute identity across cohorts before admitting any view, including the previously admitted eight.

### Proposed processing order and approximate gain

| Queue | Files | How to use the number |
|---|---:|---|
| First local review | 398 | Distinct populated-looking faces under the new screen. |
| First upstream review | 123 | Previously maritime-classified. The earlier review agreed on 122, with a direct multipage check on the remaining one. |
| **First combined review** | **521** | **1,697 source pages.** Start here for full-bill identity, scope and label qualification. |
| Additional upstream | 158 | 92 earlier dummy decisions, 17 other covers, 45 standalone images and four images with PDF suffix. These are the remainder of the earlier 281-file priority queue. |
| Additional local | 5 | The first five from the older 166 dummy-only reviews. |
| **Expanded priority review** | **684** | Includes the 521. Keep the 163 weaker or disputed candidates separate for cost and yield estimation. |

The [upstream figures](../r37-v62-training-data-audit-and-rebuild-2026-12-22.md#52-actual-file-types-and-visual-evidence) reuse the verified 22 December S3 audit. I did not repeat acquisition. Check for changes against its manifest at implementation. Standalone images might be derivatives. One disputed upstream file already has a plausible local shipment match. The 684 are work items. They are **not** 684 unique training documents. The number happens to equal the unrelated sum of the 169, 351 and 164 held-out or development sources. None of those sources is being made available for training. Other files retain their review and exclusion obligations.

### Sizing examples before an acceptance rate exists

For scheduling, use the following sensitivity table. Each row assumes that a specified share supplies one additional usable training bill for a particular model **after** identity resolution, split reservation and quality review. Additional bills within one file, page-only uses and removals from the existing set are omitted from this simple calculation. The fractions are illustrative. No audit has measured an end-to-end gold acceptance rate.

| Assumed conversion | Gross additions from first 521 | Gross additions from expanded 684 | Existing silver-linked geometry records approved if that share independently qualifies |
|---|---:|---:|---:|
| One quarter | 130 | 171 | 14,438 |
| One half | 261 | 342 | 28,876 |
| Three quarters | 391 | 513 | 43,314 |

These are alternative calculations. Do not add columns. Source acceptance and individual label acceptance can differ substantially. If half of the first queue qualifies and all existing bills remain eligible for a given Clerk view, 1,557 becomes about 1,818. If 100 current bills lose eligibility for that view, it becomes about 1,718. **Net change equals approved new groups plus newly eligible existing groups minus consolidations, new holds and failed requalification.** The 89 additions already in the Clerk data can be candidates for 1A after reconstruction. They are not another 89 new source bills.

For a separate workload estimate, the existing cover projection contains 24,124 active captions, 11,958 larger printed blocks and 29,364 entry blocks over 1,557 covers, about 42.0 active records per cover. At that density, 261 fully covered additions would supply roughly **11,000 additional cover records**. This models review volume under the present representation. It excludes later pages, negative slots and new relation types. New families and a richer representation can change the density considerably.

## What is recoverable inside current documents

The [earlier audit](local.md#missing-source-pages-in-current-documents) found 863 omitted pages from 228 Train files and 67 from 29 Val files. The 67 stay in evaluation. I independently reproduced both sets from original page indices. Among the 863, 12 have very little ink and 20 others match a retained training page in the pixel comparison. The other 831 occurrences reduce to **484 distinct page images** under the screen. The previous 824 counted occurrences after seven further text matches were provisionally excluded. Here identical text with different visible pixels remains available for version review. These are different denominators.

One legal reverse accounts for **186 pixel-identical occurrences across 16 files**. Its preceding pages have 86 distinct images. Of the 186 preceding positions, 170 are omitted and **70 distinct predecessor images are absent from retained Train pages**. All 17 sampled predecessors in the separate page review looked like populated faces. Copies bearing different marks can still be the same bill. The 70 are part of the 484.

In a blinded check of 96 omitted pages from 62 Train files, the initial pair agreed on 52 populated faces, 29 legal pages, 12 likely cargo continuations and two blanks, with one uncertain/blank disagreement. The pixel audit caught an agreed error. Tile 53 was identical to a recurring terms page, and inspection confirmed the legal text. The revised counts are **52 faces, 30 legal, 12 continuations, one blank and one unresolved**. After excluding low-ink and known retained copies and grouping equal pixels, the sampled material has 47 distinct face, ten legal and 12 continuation images. The sample is page-based and includes repeated content. It does not estimate a bill-level recovery rate.

This changes the implementation order. First identify every page and segment bundles. Then distinguish original, duplicate, non-negotiable copy, amendment, legal reverse, rider and independent bill. A repeated legal sheet can teach a page transition for several verified bills but should supply a single shared exemplar of that exact artwork. A second face can begin another bill or repeat a version. Require evidence before propagating the first shipment's facts onto either page. The 484, the 54 in the quarantined cohort and the 1,697 first-queue pages cannot be summed as new training documents.

## How many labels need work

I counted current records directly in the training JSONL and checked the separate partition corpus. These counts describe the old representation. The revised processor must preserve the underlying occurrences even if a future adapter represents them differently.

| Training view | Existing supervision to verify | What can change |
|---|---|---|
| Planner and 1A layout | 1,468 bills, 2,831 pages, 74,403 tree nodes including 49,833 leaves | Page membership, capacity, real walls, table spans, role, writable interior, typography and text demand. Reconstruct the 89 additional sources before assessing their 1A eligibility. |
| 1B printed form | 52,307 leaf caption slots and 50,575 larger printed slots | 29,890 and 16,308 respectively are active. Inspect the 56,684 negative slots for verified absence, shared heading, detection failure and uncertainty. |
| 2A Clerk style | 12,456 decisions across 1,557 covers | Determine applicability separately for every decision, including earlier decisions used by subsequent heads. |
| 2B Clerk placement | 34,334 entry records on 2,831 active pages of the 2,975-page expanded set | Rebuild requests, grouping, factual owners, permitted homes, line demand, physical geometry and continuation. Keep the 144 pages without assigned entries for independent assessment. |
| Surface, fit and OCR | 296,734 attached OCR regions before correcting bad page joins | Separate actual print and observation. Trace dropped, merged, repeated and misplaced lines. A detection is neither a fact nor an independent training bill. |

The two page totals of 2,831 cover different populations. Do not combine 1A leaves and 1B slots into a count of physical cells.

| Historical tag | Bills | Active captions | Active larger printed blocks | Clerk entry blocks | Active geometry records |
|---|---:|---:|---:|---:|---:|
| Silver | 1,134 | 21,663 | 11,839 | 24,250 | **57,752** |
| Gold | 420 | 8,185 | 4,453 | 10,057 | 22,695 |
| No target | 3 | 42 | 16 | 27 | 85 |
| **Total** | **1,557** | **29,890** | **16,308** | **34,334** | **80,532** |

About 71.7% of active geometry records belong to silver-tagged sources. Some are already accurate. Others describe the same physical span twice. The count is a **requalification workload**, separate from how many errors will be corrected. The [teacher reconciliation](v3.md#source-page-and-block-reconciliation) also explains why the serialized silver field does not identify a single model run.

### Directly actionable changes to supervision

1. **Invalidate the evidence on misjoined pages before reusing labels.** The 13 misjoined Train rows contain 67 active captions, 56 larger printed blocks and 22 Clerk blocks. All 145 require regeneration from the intended pages. Rebuild the negatives and linked context too. Attached OCR contains 4,742 regions against 608 expected on those pages. Two Val rows have seven captions, 12 larger blocks and two Clerk blocks. Rebuild their 21 records separately.
2. **Remove known false service evidence.** The existing [exact trace](grounding.md#a-systematic-false-positive-for-service-mode) and [V3 recheck](v3.md#what-transferred-from-the-blinded-inspection) found 105 cover blocks grounded solely in a currency heading. These are disjoint from the bad continuation joins. This gives **250 active Train records with a definite reason to rebuild or remove the current link**. Correct outcomes can include absence, withholding or a new location. It would be wrong to promise 250 new positive labels.
3. **Stop teaching missing entries as observed footer choices.** I joined each saved cover style to its final block list. The [teacher](../../src/document_ocr/synthesis/flow_v6/decoupled_block_extractor.py#L922) assigns footer when the corresponding lines are absent. The [training loss](../../src/document_ocr/synthesis/flow_v6/clerk_style_planner.py#L400) includes all eight choices. **344 of 657 freight footer labels and 370 of 1,217 shipped-on-board footer labels have no corresponding block**. These 714 choices touch 593 covers, including 475 silver, 116 gold and two without a target. Check for an actual printed event, alternative expression, missed assignment or genuine absence. For an inapplicable or unresolved position, mask it and keep its invented category out of the later heads. Withhold affected examples if an adapter cannot do so.
4. **Reopen the important ambiguous cases without assuming an error.** These include the [9,777 compiled negatives](pilot-alignment.md#how-many-captions-the-rule-adds) involved in the caption rule, 260 originals locations sensitive to a coordinate bug, and 1,801 pairs of different Clerk roles with identical region support. Recover relationships independently, preserve legitimate shared mentions and avoid paying twice for one printed box. These counts overlap other queues.

## How to implement the five stages

This is the operational sequence for [the existing five decisions](../r37-v62-training-data-audit-and-rebuild-2026-12-22.md#10-execution-order-and-decision-points). Each stage has an inspectable output. The [per-model contracts](model-data-contracts.md) specify the detailed fields and release tests.

1. **Reconcile originals, pages, bills and splits.** Refresh the upstream listing against its digest, conditionally retrieve changed or absent originals and verify bytes and format. Keep historical labels only as provenance. Record every original page before trimming. Map each OCR file, crop and derivative to a stable page key and transform. Track copies, revisions, distinct shipments and form families independently. Keep the 351 direct protections, 164 reserves, 169 generator validation examples, hard holds and uncertain bridges out of training. Test the 15 bad joins, the 50 reappearing covers and the repeated terms-page bundles. Deliver an immutable private inventory with traceable decisions for every page and scope.
2. **Establish the reference and measure yield.** Use the [planned 120-group development panel](../r37-v62-training-data-audit-and-rebuild-2026-12-22.md#91-what-ran-and-what-still-has-to-run), separate from the synthetic 120. Keep a distinct group-disjoint acceptance sample. Inspect full originals using rendered pages, glyphs and rules where visible, registered crops and native Paddle detections. No embedded-text requirement. Test DeepSeek V4.1 Flash 1214 as the preferred candidate reader under the approved route and budget for that future task. Give it page context and actual evidence IDs. Validate structured responses locally, retain uncertainty, compare independent readings and adjudicate disagreements. Use targeted challenges separately from random sampling. Deliver a reference, agreement by decision, unresolved rates, cost and first estimates by model.
3. **Prove the labels can be used on unchanged bills.** Recover printed and entered fragments, ownership, grouping, table relations, actual assignment, typing style and observed ink once. Compile separate eligible outputs for the planner, 1A, 1B, 2A, 2B, text resources, fit and observation. Compare old versus corrected rows at fixed membership. Require traceable original ordinals, correct applicability, exact instance conservation and consistent features before and during generation. Compare measured versus decoded positions, refill a fixed form, run OCR and check the same fields on the actual model input. Test a shifted endpoint, missing host, absent caption and interrupted record. Report excluded or unrepresentable evidence with its reason.
4. **Qualify existing supervision and expand.** Revisit all 1,557 current sources, including legacy gold, using the proven path. Promote only verified decisions. Process the 521 first, then the disputed additions and remaining cohorts by the missing coverage they can supply. A damaged face can still contribute a verified rider. Never infer a negative from a missing annotation. Publish versioned Train and Val views, group and family counts, accepted positives, inspected negatives, unchanged confirmations, corrections, newly recovered labels, unsupported targets and withheld cases by reason. Keep the exact old cohort available for comparison.
5. **Compare fits, then synthetic transfer.** First change supervision at matched membership and exposure, then add newly approved sources. Refit only the dependent components for each contrast. Replay the same shipments, paired blank and refill controls, a new replication panel, actual OCR and tokenizer input. Keep all attempted and rejected bills visible. Require the existing development bars and independent correctness checks before a separate synthetic-only extractor comparison. Compare identical scoring definitions against Option B and R34v2, with a separate UAE assessment. The real material supplies generator supervision. It does not enter the synthetic-only extractor training set.

### Replacing the planning assumptions with measured yield

Freeze the eligible population and draw before accepting any cases. The six equal development strata are useful for diagnosis but their unweighted mean would misstate the real mix. Sample the primary and disputed queues separately, including rejections and missed pages. Where the source group contains multiple bills or copies, assign each logically distinct bill a canonical source after resolving links. Count verified contributions once per model. Keep the probability of inclusion and reserve untouched test groups before model fitting.

For each stratum and model, estimate total new usable training units as the number of source groups multiplied by the mean number of newly eligible units per sampled group under equal-probability sampling. With unequal probabilities, sum each sampled group's contribution divided by its inclusion probability. Use the same method for current units lost, approved unchanged, corrected and newly recovered. Report uncertainty by resampling independent shipment or source groups within strata, preserving dependent pages. Report natural frequency, distinct geometry and independent group count separately. Do not extrapolate a rare branch from an empty stratum. A pilot that deliberately concentrates on ambiguous labels must be reported separately.

## Reproduction and limits

The [count file](post-pilot-counts.json) contains aggregate measurements only. Its SHA-256 is `228d40802ad0b64e6748519bfaef1caeb6b229c23deff12dd475c95456a5b8f6`. The two [original](pins.json) and [follow-up](pilot-pins.json) manifests remain unchanged.

* **Version check.** Start from the original maps, apply later changed and additional digests, the V6 timed source and artifact digests, subsequent drift and gallery review in that order. Deduplicate by path. Hash the files and recompute the HTML set digest in manifest order for every panel. The recorded time is the start of this check. File hashes identify observable bytes, not a reconstruction of every historical execution.
* **Cohorts.** Follow the [local source joins](local.md#evidence-and-reconstruction-details) and use the [split builder](../../src/document_ocr/synthesis/flow_v6/corpus_compiler.py#L143) for hard and legacy holds. Map staged PDF IDs and the untapped selection back to original digests. Check that the disjoint counts reconcile against the original 2,825 maritime files. Use the actual V3 page arrays, count each active caption or larger slot by its existence flag and one placement record per list item. Report document-level styles on page zero only. Treat the serialized silver key as a historic tag.
* **Cover equality.** Render first pages with PDFium in grayscale scaled to a 224-pixel longest side, hashing dimensions and bytes. Across all 2,825 maritime originals take all members of repeated thumbnail groups touching a candidate. Compare the 119 pages again using PDFium at 200 dpi, converted to RGB, with equal dimensions and exact pixel digest required. Count the unmatched covers once. Differing thumbnails are presumed distinct for this screen. The method misses near-copies and cannot certify a new shipment. A finer identity review is still required.
* **Blinded source screen.** The first set used 64 earlier filtered, 40 New297 template, 24 older template, all ten no-answer and 38 sparse originals. Sort within each by SHA-256 of `v62-look-22:` plus the lowercase original digest, a colon and the zero-based decimal page index. Use page zero for covers. Shuffle by the same construction with `v62-blind-22:`. Add the remaining 306 candidate covers in a separately shuffled set using the second prefix. The 482 presentations include 13 first-set matches excluded from the final 469. No first page from the 56-file quarantine group is included in this visual estimate.
* **Reading.** Use PDFium inside a 382 × 472 pixel area maintaining aspect. Give two AI readers numbered, row-major sheets of 16 tiles with no disposition metadata. The first pair read the initial 176 and first 160 supplementary covers. A second pair read the final 146. A means visibly populated maritime face, including plausible drafts and copies. B means evident blank, test or severe placeholder form. C means another type. U means unresolved. The pairs returned 398 AA, 64 CC, two BB and five other or uncertain results on the 469. Shared model biases and limited detail matter. An AA decision is a review priority only.
* **Omitted pages.** Reconstruct intended source positions with the original selected page list, quarantine indices and nonblank-page logic, plus the active prefix for additions. Subtract these positions from each original. For the 3,838 original Train pages, repeat the thumbnail comparison and verify 463 images in repeated groups touching an omission at 200 dpi. Mark thumbnails with fewer than 0.1% of pixels below 220 gray for separate low-ink inspection. As an additional diagnostic, compare exact case-folded alphanumeric embedded text with at least 100 characters. Keep text-only matches visible for review.
* **Page-function check.** Use the first 96 of the 863 omissions by the same first hash method and order by the second. Two AI readers classified the thumbnails independently. F means populated face, R likely cargo continuation, L legal, O other attachment, B blank or unusable, U uncertain. The initial paired counts and explicit tile-53 correction are both retained. Exact physical equality can expose conflicting judgments. Repeated occurrences cannot serve as independent validation.
* **Limits.** The probes did not establish the true number of new shipments, field-level gold precision or downstream F1. No production code, corpus or checkpoint was changed. No new S3 copies or paid calls were made. Performance and memory for the proposed processor remain to be benchmarked on matched inputs once implemented.
