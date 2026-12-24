# R37 · What the generator can learn, where row ownership fails and what survives OCR

**Follow-up.** The [production and transfer study](r37-production-transfer-2026-12-20.md) carries the physical load and rendering changes through the ordinary generator, compares matched synthetic-only extractor continuations and examines evidence for repeated equipment. The results here describe the preceding calibration milestone.

20 December 2026 · [Development plan](r37-synthesis-development-plan-2026-12-19.md) · [First generator dataset and prior pilot](r37-generator-supervision-2026-12-20.md) · [Full bill experiment](r37-stage-3-full-bills-2026-12-19.md) · [Measurement definitions](r37-model-input-realism-2026-12-19.md) · [Report checksums](r37-scope-transfer-20261220/SHA256SUMS)

## Decision

**Keep the ordinary Flow-based renderer as the realism control. Use the reviewed generator training data now for scoped experiments. Hold back automatic whole-record labels, bulk generation for extractor training and a larger Flow retrain.** This round produced additional usable supervision, trained and independently evaluated a small equipment placement model, improved a contact reader, and ran a matched physical experiment through real Paddle, the extractor input pipeline and evidence checks. No change was made to production acceptance, serving, extractor weights or existing Flow weights.

There are now three experimentally separable issues.

* **What belongs together.** The capped equipment reader found 57 of 58 IDs. It got only 34 complete records right. Of the 24 misses, 22 included incorrect record boundaries. Even a perfect choice of mass for every recovered ID would raise complete recovery to only 35. A second reader selecting the same IDs provided no protection.
* **What the document actually says.** The shipment sampler can distribute amounts that sum exactly and are physically impossible for a particular container. Our compact control omitted available per-container amounts. Restoring them brought every one of 180 weights and 121 volumes through print and OCR, yet the independent reader still confused roles. The ordinary renderer exposed more difficult cases including totals and numbers associated with other containers.
* **What the verifier knows how to read.** Moving the same captions above the same values turned 1,642 previously supported leaves into unresolved ones. An independent reader working on OCR alone linked 1,552 of those captions and whole values exactly. Requiring the present verifier to succeed as the sole quality test would select for inline conventions. Conversely a high rate of matching ink cannot establish the target's semantic ownership.

The largest local gains were in shared alignment and delivery contact recovery. Across 96 fresh synthetic shipments none of the six compact treatments came close to the ordinary renderer's coverage of real input geometry, reading order or joint input patterns. A narrow table improvement cannot answer the full-document question. The measurements below are direct evidence about generation and supervision. They do not measure extractor F1 or close the R34v2 comparison.

## 1. Materials and separation

The [dataset contract](r37-generator-supervision-2026-12-20.md#reproduction) remains pinned to `543596fe7f69741ea47e940b9ff27421a2ab9c8c1bbbfa8e64e397d662bff1cd`. We left its original splits and labels intact.

| Population | Use in this round |
|---|---|
| 547 training bills, 422 groups, 841 pages | Font and capture statistics, local placement and reviewed classifier training only |
| 73 previously reviewed training pages from 48 bills in separate groups | New numeric spans, caption ownership and rival evidence on top of existing membership |
| Earlier 55-page diagnostic | Exposed development comparison. Earlier paid pilot remains confined to that panel |
| All 82 calibration pages, 57 bills, 48 groups, 11,483 positions | Newly reviewed relational reference. Earlier typography work had used this split. Forecasts frozen before comparison |
| Reserved 58 bills in 48 groups | No labeling, fitting, tuning or scoring. An integrity pass over the existing dataset checked counts and hashes across splits |
| Previous 96 synthetic draws | Calibration at the known 9 pt setting, regression and source plausibility checks |
| Fresh 96 synthetic draws, seed 20261220 | Ordinary capture plus six controlled variants of each proposal. All comparisons retain the original target |
| Historical R34 real training, R35 Val and Ext, v3+ | Fixed reference distributions in the input audit, never examples for fitting the placement model |

Groups are the project's protected connected components. They limit known overlap without guaranteeing unseen form families. The 82 pages are now an **exposed development panel**. We must not claim future changes were tested blind on it. No paid calls, private page uploads or external inference were made this round. The prior 55-page permission and spending ceiling were left unchanged.

### How to use the extra training data

The new private artifact is `artifacts/r37-placement-20261220/training.jsonl`, 61,654 bytes. [Its summary](r37-scope-transfer-20261220/training.json), the [two sets of training reviews](r37-scope-transfer-20261220/training/manifest.json) and the [builder](../scripts/r37_scope_training.py) pin the dataset, prior expansion, selection, native positions and eight supplementary readings. It adds finer labels to the existing 73 pages. The number of independent examples is unchanged. It contains integers, booleans and arrays of addresses. Use the same immutable dataset when joining by ordinal.

```python
from pathlib import Path
from scripts.r37_generator_data import Dataset
from scripts.r37_scope_training import load

dataset = Dataset(
    Path("artifacts/r37-generator-data-20261220/dataset"),
    "543596fe7f69741ea47e940b9ff27421a2ab9c8c1bbbfa8e64e397d662bff1cd",
)
review = load(
    Path("artifacts/r37-placement-20261220/training.jsonl"),
    "c127cec70fa6503137ec52cff34d7b85722c8e5a1913b836f2b47c15148d5a5a",
)
joined = 0
for ordinal, doc in enumerate(dataset.documents("train")):
    for page_index, page in enumerate(doc["pages"]):
        extra = review.get((ordinal, page_index))
        if extra is None:
            continue
        joined += 1
assert joined == len(review) == 73
```

Both AI reviewers saw the same original native OCR and rasters, plus the prior adjudicated group pools for this training pass. They independently supplied the precise spans and partitions. Conditioning on those groups isolates a finer question and cannot establish the correctness of the original groups. The independent calibration pass below started from the raw observations. Neither review is human certification.

| Additional training supervision | Result after agreement and visibility checks |
|---|---|
| Exact numeric mentions | 45 of 45 positive weights across 67 equipment records, including nine fused with ID and one split across two regions. The decoder given the reviewed positions emitted 43 exactly and abstained twice |
| Delivery mentions | 33 agreed partitions. 26 with head and body, five caption only, two body only. 25 eligible ownership edges after masking uncertainty |
| Competing numeric material | 141 positions considered, 134 eligible, 20 mixed, 114 distinct single-role contrasts. 71 summary, 39 net, 26 tare, zero VGM. The role counts may overlap |
| Other carrier or office material | 157 positions considered, 135 contrasts, 11 uncertain, 11 further disagreements |

All positions are zero-based. Numeric spans are ordered half-open Python codepoint intervals in the original native text, without the unit. The split decimal that previously caused a global switch is one mention with two slices. Preserve shape and punctuation. Do not select either numeral by proximity or interpret punctuation from the expected answer.

Use only visible agreed entries whose mask is true. For a contact, `head_mask` and `body_mask` allow positive fragments independently, while `owner_mask` is required for the attachment. For competing evidence `contrast_mask` excludes ambiguous and mixed regions. A region can contain both a primary gross and a net figure. Do not promote the entire region to a negative. Missing pages, missing tasks, unknown owners, unmentioned roles and masked addresses supply no absence labels. The lack of VGM contrasts is a genuine gap for the teacher.

## 2. Transfer to newly reviewed real pages

The [transfer probe](../scripts/probe_r37_scope_transfer.py) reconstructs the original 80 equipment and 54 delivery training pages, then the expanded fits with 153 and 127 pages. It checks group separation and the complete ordered calibration selection `636a9e154f30e8bc0542c6f19f150b1aef4fe82b31de813d39e6118b44ebad26`. Each expanded model shares its original training examples. The forecast file includes native index sets and scores. We froze it before comparing to the reviews. Its SHA-256 is `3df1b9fc6d5f1c2c25a2833197e4730b458b618826fab5227c9db6eaab645a36`. It stays in `artifacts/r37-placement-20261220/frozen.json`.

Two reviewers per task inspected the 82 ordered pages independently. An additional adjudicator examined disagreements and the ambiguous typography via the original images. [Readings A, B and adjudicated](r37-scope-transfer-20261220/reviews/manifest.json), [additional addresses](r37-scope-transfer-20261220/supplement/spansFinal.json), [contact partitions](r37-scope-transfer-20261220/supplement/ownersFinal.json) and [adjudication notes](r37-scope-transfer-20261220/supplement/adjudication.json) are numeric. Calibration ordinals are unrelated to training and synthetic ordinals.

A and B agreed on all 58 equipment IDs and 47 positive weight address sets. They agreed on 53 complete records. Six equipment page readings differed including uncertainty decisions. The adjudicator selected B on those differences, so the final equipment file matches B. The delivery readings agreed on 26 of the 30 sets emitted by the second reading against 28 in the first. Consensus can reflect common blind spots. The adjudication decision codes 1 and 2 mean A and B. Reason codes follow in order.

| Code | Interpretation |
|---|---|
| 1 | Unlinked partial seal |
| 2 | Detached service indication before record |
| 3 | Separate service in freight column |
| 4 | Package detail specific to sole record |
| 5 | Aligned four-item continuation |
| 6 | Numeral contains an OCR letter |
| 7 | Explicit printed heading absent from native array |
| 8 | OCR text damage without body boundary ambiguity |
| 9 | Overlaid caption and address unresolved, remaining body designated |
| 10 | Separate parent and local captions with the lower one owning the body |

### Equipment

[Full scores](r37-scope-transfer-20261220/transfer.json) use exact unordered equality of the ID positions, complete member set and weight positions within page. Positive weight links require the right ID and weight regions. The last column also requires the ordered numeral slices under the correct ID. There are 38 positive pages, 40 negatives, four uncertain-only pages and 58 records. Of 47 assigned weights, 46 have readable numeric evidence. Two share a region with the ID. One damaged number on page 42 retains its role but has no valid numeric target.

| Reader | Exact complete / emitted, 58 true | Exact weight / emitted, 47 true | Exact numeral / emitted, 46 readable |
|---|---:|---:|---:|
| Original | 30/57 | 41/45 | 39/43 |
| Expanded, unconstrained weight regions | 33/57 | 38/45 | 36/39 |
| Expanded, one highest weight region when unique | 34/57 | 41/45 | 39/42 |
| Expanded with mention decoder | 33/57 | 36/39 | 36/39 |
| Reviewed region addresses, decoder only | — | — | 45/45 |

The [mention decoder](../scripts/r37_mass_mentions.py) looks for one attributable printed numeral, permits adjacent numeric continuations under the same owner, preserves precise spans, excludes explicit competing labels and checks intervening material. It abstains on ambiguous candidates. A single split decimal in training had changed how the existing fitter treated *every* page. The cap is a diagnostic control that loses genuine multi-region roles. Numeric adjudication needs an occurrence with several possible fragments. Even given reviewed inputs the parser withheld one supported value with internal digit spacing as well as the damaged one. [Exact span and contact audit](r37-scope-transfer-20261220/details.json) and [validator](../scripts/probe_r37_scope_details.py).

The expanded capped reader recovered **10/30 single-record entries and 24/28 entries on repeated pages**. Both ID sets matched on every page, including the same missed ID. The proposed high-confidence repeated-ID gate selected exactly eight pages, 24 of 28 complete records correct and only five pages wholly correct. Requiring agreement cannot find common omissions. The earlier impressive 65/66 agreement on the specially selected paid diagnostic involved a different pair of readers and a different mix of pages. We have no equivalent external-model score on the new 82.

[Address-level error inventory](r37-scope-transfer-20261220/errors.json) matches equipment by unordered ID set and subtracts each predicted and reviewed membership set in both directions. Each discrepancy was then classified against the local raster and OCR. The 24 misses comprise one ID outside the candidate grammar, 14 membership only, eight membership and weight, and one weight only. We found 61 extra positions and 23 missing ones. None of the extras belonged to a different reviewed record. This is mostly **incorrectly absorbing or dropping surrounding material**. Exclusive assignment among competing IDs cannot solve the singleton problem. For example, on pages 4 and 75 some selected weights were totals. On page 53 a fused tare and gross region won over the intended column. The numeric decoder's three wrong positives in the capped comparison were all attached to IDs without a reviewed row weight.

### Delivery contacts

The 82 pages include 30 positive, 47 negative and five uncertain-only pages. There are 31 distinct mentions including 25 headed bodies, four caption-only and two body-only. One page contains two distinct captions with different scope. Treating even a perfect union as one contact produces 29 exact mentions from 30 emissions. The expanded flat prediction has 16/24 exact individual mentions and recovers only 14/25 attachments.

The original page-union reader recovered 17/28 emitted sets. Expansion retained 17 correct in 24 emissions and removed the four confirmed-negative page emissions. For the 13 remaining misses, local replay found two unusable OCR headings, four wrapped headings, five correct headings where **all 29 body positions were excluded before scoring**, one legal overextension and one membership rejection. The [original candidate rule](../scripts/r37_links_delivery.py#L93) demands left-edge agreement within a line height. On the five offset blocks that rule alone removed every correct body candidate. Eleven of 13 misses had maximum margin because excluded candidates could never depress it.

The [new comparison](../scripts/probe_r37_contact_links.py) preserves unjoined headings and also proposes complementary nearby fragments. It considers left, center and right alignment and horizontal overlap, tests competing text and obstacles, and learns selection on training examples only. The comparison uses the same reference units and no calibration cutoff search. [Detailed outcomes](r37-scope-transfer-20261220/contact-links.json).

| Evaluation | Exact positive page unions, expanded → new | Correct body regions, expanded → new |
|---|---:|---:|
| Five group folds on training | 38 → 45 of 54 | 223 → 249 of 276 |
| Earlier diagnostic | 13 → 16 of 23 | 84 → 95 of 116 |
| Calibration | 17 → 20 of 30 | 97 → 101 of 160 |

The new approach reached 20/25 exact emitted calibration sets, 80% precision and 66.7% recall. Five positive pages still got no prediction. This experiment used the failure analysis above to choose the approach. Treat these numbers as development measurements. All three comparisons still score page unions, which cannot detect swapped attachments. Keep the new contacts as candidates pending independently verified ownership.

## 3. What we learned by fitting a generator

We trained a small [equipment page planner](../scripts/probe_r37_document_plan.py) on the positive training observations. It learns distributions of positions, offsets, spacing, fusion, and local membership patterns. It takes an ordered list of requested row-weight disclosures, one Boolean per ID, and a seed. It generates proposals for positions on a single page. It stores aggregate parameters, no customer text or donor templates. It explicitly rejects page sizes above the observation support of 12. It does not choose which ID to repeat later, infer whether a shipment should omit a fact, or decide when a document ends.

The training sample has 243 ID records on 89 positive pages. There are 193 weight observations, 175 separate and 18 fused, plus 50 without a positive link. Only 214 memberships and 82 complete pages are eligible for the corresponding fits. A missing positive cannot train a general omission probability. In particular these data mix enriched and routine panels.

**Model and controls.** Continuous coordinates are transformed to the logit scale. Positive vertical spacings are modeled as log ratios against the space remaining below the last ID. The inverse normalizes the gaps, preserving order. For each track, estimate total scatter from the interquartile range and within-page scatter from the median absolute pair difference with the normal difference scale. Estimate between-page variance from the remaining variance. A shared intercept for the page and a residual per row preserve local continuity. Categorical commonality comes from excess agreement over independent draws. The independent control preserves fitted one-row marginals while removing common effects. A rigid control in the [calibration replay](../scripts/probe_r37_plan_calibration.py) shares the first ID x and weight offset and uses uniform gaps between simulated endpoints. These assumptions are statistical baselines.

Each conditional experiment uses 256 proposals per demand, seed 20261220. In the separate-column comparison we explicitly supply the separate role to all models. Continuous ranked probability score (CRPS) compares a sampled distribution with an observed scalar. It is the mean absolute deviation of draws from the observation minus half the mean pairwise absolute difference between draws. Lower is better. These scores are page-weighted. Position summaries below are occurrence-weighted, and pitch is step-weighted. Raster coordinates are normalized independently by page width and height.

| Test | Independent | Shared | Rigid |
|---|---:|---:|---:|
| Diagnostic range of horizontal offsets, 18 repeated pages | 0.170666 | 0.000934 | 0.001503 |
| Diagnostic range of vertical offsets | 0.003828 | 0.000383 | 0.000549 |
| Fresh calibration range of horizontal offsets, 7 repeated pages | 0.186759 | 0.000900 | 0.001386 |
| Fresh calibration range of vertical offsets | 0.004623 | 0.000327 | 0.000366 |

[Diagnostic parameters and scores](r37-scope-transfer-20261220/placement-diagnostic.json) and [calibration results](r37-scope-transfer-20261220/placement-calibration.json) preserve the full controls and distributions. Shared beat independent for both within-page spreads on every repeated separate page in each panel. The calibration support is only seven pages from five groups. The rigid comparison is much closer. There is strong evidence for shared columns and much less evidence for a particular model of residual variation.

The count histogram improved on an always-one baseline on the diagnostic panel, 1.10256 → 0.74933, then lost on calibration, 0.52632 → 0.62821. The latter had 30 singletons among 38 positive pages. Do not use the training count histogram as a document population prior. Fit the layout given shipment demand and use a representative sample to model disclosure and pagination.

| Fresh calibration, repeated separate rows | Observed median | Shared proposal median | Observations inside rank-matched 5th–95th percentiles |
|---|---:|---:|---:|
| ID x | 0.17851 | 0.11087 | 17/26 |
| ID y | 0.49570 | 0.37443 | 26/26 |
| Weight x | 0.68648 | 0.75008 | 26/26 |
| Weight y | 0.49612 | 0.37522 | 26/26 |
| Signed weight minus ID x | 0.44619 | 0.63148 | 24/26 |
| Signed weight minus ID y | 0.00064 | 0.00087 | 24/26 |
| Consecutive ID pitch | 0.03313 | 0.02759 | 19/19 |

For all 45 separate links the median horizontal offset was 0.61676, much closer to the predicted 0.63181. Pooling hides the bias on repeated schedules. Likewise, a wide forecast interval can cover every vertical position while missing the typical vertical placement. Use the planner for controlled proposals. A reliable model still needs the containing table, neighboring fields, available width, page function and number of rows.

## 4. Controlled 96-shipment experiment

[Placement treatments](../scripts/r37_placement.py) are opt-in through the [existing bill probe](../scripts/probe_r37_bills.py). The archived reference and conditioned paths remain accessible. [Measurement](../scripts/probe_r37_placement.py) checks preparation and scoring identities, exact target equality, native ordering, registration addresses and links. Shared shipment IDs allow paired comparisons. We generated a fresh ordinary cohort locally from the existing Flow, scenario and renderer pipeline. It was generated without a new linguistic API pass. It differs from earlier cohorts in both seed and mix. All treatments use the same pre-alignment canonical answers, dimensions and scan conditions on these 96 bills.

1. `baseline` is ordinary generation. It uses the richer existing forms, typography, context and rider machinery. The scored target is the authored proposal, even when later OCR alignment changed the stored answer.
2. `conditioned` is the existing constrained full-bill control, with Flow-derived margins and grouping decisions, 9 pt sheet, live Chromium layout and demand-driven page breaks.
3. `calibrated` changes only the sheet's type size from `conditioned`. It tests a one-step inverse response model. For each of 547 training first pages calculate the median nonblank region height as a fraction of page height. Their median is 0.00983326. On the *previous* 96 unrelated conditioned captures at 9 pt, convert each first-page median OCR box height to physical points. Profile medians were 8.231 digital, 10.111 scan, 10.650 photocopy and 11.552 noisy scan/fax. The requested size is 9 pt times the desired physical height divided by the profile observation. This deliberately tests whether a single linear correction suffices. It never consults the current draw's observed OCR.
4. `manifest` starts again at the 9 pt control. Restore authored `per_ctr_measures` as explicit gross and optional volume columns. Require exactly one partition per intended ID, known fields, consistent units, positive finite values and exact decimal reconciliation with the shipment. Use unbreakable cells and repeated headings. An auxiliary row mass is distinct from packed-container VGM, shipment weight and package count. The R35 placement has no dedicated row-mass answer path. Auxiliary ink never supplies those target leaves. An empty map adds nothing.
5. `tracks` uses the same content and samples the planner's one-row marginal for a common signed horizontal separation per manifest. Project to the nearest equal-column separation, permuting the same columns across headers and rows. Chromium enforces intrinsic minimum widths. This test transfers **one learned quantity**. It does not request an unsupported 22-row page prediction, use the learned vertical schedule, or infer page count from a sampled histogram. Let physical content determine overflow. Measure the actual discrepancy after OCR.
6. `panels` stacks explicit captions above values in selected typed fields from `tracks`. It preserves keys, text, units and links. Do not split arbitrary colons inside names. Require both the caption and all value fragments of the same occurrence on the same page for forward registration. The independent reader has no such addresses.
7. `context` adds the sampled office, empty field, disclaimer, corporate footer and contract context to `panels` when the corresponding scenario switches request it. Empty party fields conflict with occupied ones. The selected minimum set of four clauses exercises the existing terms composer. This is a composite density experiment. It does not learn page functions or guarantee all office and contract text is coherent, and the extra terms need not fit on page one.

The six experimental arms produced 576 bills and 731 pages. With the 194 ordinary pages, Paddle processed **925 pages in 672 bill captures**. No dropped proposals or overflows in these comparisons. All 96 targets matched the ordinary target in every arm. Printed and OCR-matched are different stages. Each experimental arm audited the Chromium PDF using actual raster differences, regenerated the scan transforms, checked the observations, registered the printed fragments and ran the existing bounded reverse evidence reader. The ordinary baseline has no comparable cell-level print receipts.

### 4.1 Surviving evidence

| Arm | Pages | Printed lines | Matched lines | Populated leaves with a registered occurrence | Reverse supported | Unresolved | Contradicted |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 194 | — | — | — | 2,497 | 3,660 | 11 |
| Conditioned | 105 | 5,475 | 5,311 | 6,017 | 5,148 | 1,009 | 11 |
| Calibrated | 103 | 5,426 | 5,240 | 6,001 | 5,126 | 1,029 | 13 |
| Manifest | 105 | 5,816 | 5,658 | 6,022 | 5,151 | 1,005 | 12 |
| Tracks | 105 | 5,816 | 5,658 | 6,022 | 5,151 | 1,005 | 12 |
| Panels | 136 | 8,390 | 8,308 | 6,093 | 3,600 | 2,558 | 10 |
| Context | 177 | 9,828 | 9,645 | 6,026 | 3,612 | 2,546 | 10 |

[All aggregate receipts and transitions](r37-scope-transfer-20261220/placement.json) and [ordinary evidence audit](r37-scope-transfer-20261220/ordinary-evidence.json). Each arm has the same 6,168 populated target leaves. The number of supported leaves is sensitive to which conventions the reader implements. There were **zero fully verified bills** in every arm. On ordinary bills the disposition was 91 review, five conflict. Of 24 row-count swap controls, both swapped claims were distinguished in 11, one in eight, neither in five. The disposition includes unresolved tests beyond matching strings. These are limitations of the evidence pipeline as well as risks to the generated evidence. No automatic release follows from a high match rate.

**Separating OCR loss from reader loss.** For the 1,642 supports lost to unresolved between tracks and panels, 1,615 still registered. Of those, 28 had no stacked caption. Among the remaining 1,587, a [blind reader](../scripts/probe_r37_caption_links.py) using only OCR text, colon-delimited headings, adjacent column traversal and barriers recovered 1,552 exact caption and entire-value links. Another 21 had a correct first line and 14 received no link. No confirmed wrong attachment occurred on that subset. Deduplicating shared leaf paths gives 1,282 exact of 1,323 marked lost occurrences including unregistered ones. On context, 1,478 of 1,591 lost supports had exact caption and whole-value links. The [full counts](r37-scope-transfer-20261220/captions.json) separate unique occurrences, target leaves, unregistered material and links outside the scored subset.

The reader emitted 3,227 panel links in all. Only 2,370 were exact marked occurrences, 92 were first-only, 706 belonged to other registered ink, and 59 lacked fully confirmed support. Local evidence of attachment is recoverable. We cannot automatically credit all of those links to target roles, reverse a contradiction or conclude the entire party was assigned to the correct principal. The control demonstrates a real measurement bias. It does not establish that the stacked treatment is the best document design.

### 4.2 Weight roles, ownership and local geometry

The [cargo compiler](../src/document_ocr/synthesis/direct_layout/bill_cargo.py#L193) in the earlier compact control handled containers, counts, seals, VGM, temperature and shipment summaries but never consumed the authored per-container partitions. In 24/96 fresh bills this removed 180 weights and 121 volumes from that control. The ordinary renderer has separate code to display these measures in several conventions. The omission in the compact control must **not** be attributed to every production R37 bill.

In the restored arms all 306 equipment IDs and all 180 auxiliary gross weights and 121 volumes were individually registered in the correct printed rows. For independent recovery we passed native Paddle regions alone to the expanded capped model trained on real pages. The scoring program inverts the extractor-order permutation into native addresses, then compares the actual sets for ID and mass. Here an exact pair means both address sets agree. It does not test the entire description, an equipment record's other members or the arithmetic interpretation of the number.

| Printed table | Raw exact pairs / emitted | After numeric decoder | After also excluding competing captions | True row weights |
|---|---:|---:|---:|---:|
| Conditioned | 0/10 | 0/0 | 0/0 | 0 |
| Calibrated | 0/10 | 0/0 | 0/0 | 0 |
| Manifest | 159/169 | 159/159 | 159/159 | 180 |
| Tracks | 144/154 | 144/144 | 144/144 | 180 |
| Panels | 139/149 | 139/139 | 139/139 | 180 |
| Context | 152/169 | 152/159 | 152/152 | 180 |

The ten competing values selected in the simple manifest were **all VGM**. They also appear in the no-partition control. Filtering explicitly labeled alternatives removed those emissions without sacrificing the 159 correct links. In context, seven surviving false emissions were all shipment totals immediately below a separate `TOTAL GROSS WEIGHT:` heading. The additional diagnostic abstains under explicit competing headings only when the first body position is aligned and adjacent under the existing column traversal. It removed those seven without losing a correct pair. This guard was developed after inspecting these errors. It has no production approval. Missing or rotated headings and rival columns remain risks.

Across the 24 manifests, the learned treatment changed the distribution of horizontal offsets. Signed x offset 5th, median and 95th percentiles moved from 0.531 / 0.625 / 0.737 to 0.457 / 0.681 / 0.811. The median absolute distance from the requested separation was 0.0466 page widths. Median ID x remained near 0.089 and median pitch near 0.034 heights. The latter is close to the observed 0.033 on repeated calibration pages. The former is half the calibration median. The experiment isolated a 15-link reduction in recovery while all 180 weights remained registered. The same number of supported MPCI leaves in the two arms would have missed it. Before assigning learned offsets to columns, learn the **table extent and ID anchor jointly**, measure text demand, solve widths and condition on neighbors. A wider range alone is insufficient.

### 4.3 Ordinary renderer check and numeric ambiguity

The ordinary HTML does not have the same direct correspondence to printed cells. For the 24 partitioned bills, we ran the same frozen real-trained reader on raw native observations. Among 176 proposed IDs we resolved 171 distinct intended identifiers across the bills after removing non-alphanumeric formatting. A recognized ID fragment must match exactly one proposed equipment key in its bill. Count each intended key once per bill even if repeated. This is a target-assisted scoring operation. The reader never gets those keys.

The reader emitted 149 weight proposals. The mention filter retained 146. Two lacked a unique matched ID. Of the 144 remaining, 83 matched exactly with an explicit unit and one unambiguous numeric interpretation, six lacked a matching explicit suffix in the same OCR fragment, 47 were ambiguous or malformed, and eight were unambiguously different. Of those eight, **six equaled the shipment total and two equaled another row's weight**. The detached-caption guard identified only one of these eight. With this definition 83/180 intended IDs had at least one exact supported comparison. This lower-bound style diagnostic is deliberately strict. Absence of such a match cannot distinguish an omitted surface, a heading-only unit, OCR damage, an incorrect link or a repeated disclosure. It cannot establish the ordinary renderer's error rate.

The number test parses decimal-point and decimal-comma forms independently with legal three-digit grouping. It does not use a target to decide which reading to keep. In 46 of 47 unresolved cases an interpretation equaled the expected number. Conditional on the compared IDs and explicit units, intersecting conventions across the page yielded 38 correct resolutions, one wrong and eight still ambiguous. Intersecting across the document yielded 33 correct, seven ambiguous and seven with conflicting conventions. These retrospective diagnostics cannot authorize automatic acceptance. A reliable solution should preserve candidate values, unit scope and column identity, check independent subtotals where all members are present, and abstain if competing consistent explanations survive. A bill-wide forced locale would hide mixed formatting and ownership mistakes.

### 4.4 Shipment consistency is also a row-level constraint

We followed the [scenario sampler](../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L1910) through three different decisions. It can [draw packed mass](../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L1205) before seeing the goods. It later calculates individual physical package and gross amounts, bounds each cargo mass by 28,000 kg and uses their sum for the shipment. It caps a volume branch at 68 cubic metres times container count without conditioning on each selected size. Finally it [repartitions the totals](../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L2461) using fresh random weights. The partition conserves the sum in the observed panels but can destroy the individual constraints of the preceding calculation.

The [partition audit](r37-scope-transfer-20261220/placement.json) extends the project's [conservative checks and source references](r37-stage-3-full-bills-2026-12-19.md#L47) in the research comparison. It compares each authored row's **lower bound** to that container's packed mass **upper bound**, using the existing rational unit conversions and half-unit rounding convention. For explicitly identified general-purpose boxes with a covered size, even the exterior cuboid must be at least as large as the cargo volume. This necessary condition leaves usable payload and internal capacity unknown. A missing size or VGM is untested. The script does not use OCR to infer a violation.

| Cohort | Bills with partitions | Partition rows | Volume above exterior / checked | Cargo above packed mass / checked | Individual conflicts missed by shipment checks |
|---|---:|---:|---:|---:|---:|
| Previous 96 | 34 | 222 | 7/106 | No applicable rows | 2 bills |
| Fresh 96 | 24 | 180 | 4/117 | 6/9 | 0 additional bills |

Previous ordinals 78 and 81 had two impossible volumes each despite passing the shipment checks. Ordinal 67 also failed in aggregate. Fresh ordinal 1 had four impossible volumes. Ordinal 58 had six masses above VGM. The nine VGM comparisons are concentrated in a single shipment. The original source checks flagged four of the fresh 96 bills in all. We kept these bills visible in the diagnostic denominator. Additionally, 29 previous and 20 fresh row masses exceeded the **sampler's own** 28,000 kg bound after repartition and rounding allowance. That number only tests the sampler's internal consistency.

An arithmetic reconciliation check in `manifest` prevents partial or inconsistent sums. Row feasibility findings are reported separately. Existing production acceptance still checks the shipment. It does **not** prevent all newly documented partition failures. Changing the generator's sampling law or the historical receipt contract would require regenerating and revalidating cohorts. We have no measured joint distribution of payload, tare, actual internal capacity and packing material from the new sparse labels that would justify inventing a replacement.

**Recommended source change.** Generate a load per intended container, including the package level, identity, mass, volume, equipment characteristics and any packed-mass components available. Derive totals from that same set, including when a display field is omitted. Allocate any last-unit rounding residual over eligible rows subject to the same constraints, rejecting an infeasible assignment explicitly. Carry the original ID keys to the printer. For a known shipment total with missing row details, fit a feasible conditional allocation before rendering. Do not recover a row mass by splitting the shipment value a second time without a constraint check. Test identical totals with different load assignments, mixed sizes, units, row order, alternate package levels, missing row evidence, and totals sharing a column. Preserve source, display and reverse readings separately. Measure any selection effect on rare equipment and high counts before promotion.

## 5. Realism where the extractor sees the document

The [input audit](../scripts/audit_r37_bills_realism.py) replayed the actual tokenizer and spatial alignment pipeline on the ordinary capture, the six experimental arms and pinned reference pools. [Machine-readable report](r37-scope-transfer-20261220/realism.json). The joint view is a histogram of simultaneous token-level geometry, shape, transition and boundary features. This run used no encoder hidden states.

For each of 300 natural draws, split sampled historical bills into two disjoint groups of 96 and compare each candidate pool of 96 to the same query group. For every historical query, use the distance to its third nearest **other** query as radius. Count a hit when some candidate is strictly inside it. Report median fraction covered. Each view uses its own neighborhoods. The real panel pools Val and Ext. We did not tune any of these proposals using that panel. The historical pool has 600 bills, some related to the source corpus used for structural observations. This is a distributional diagnostic with possible family overlap. The groups do not guarantee an unseen-carrier test.

| Whole bill, natural draws | Geometry | Reading order | Shape + position | Token IDs | Joint |
|---|---:|---:|---:|---:|---:|
| Independent historical | 88.5% | 88.5% | 88.5% | 88.5% | 88.5% |
| Val + Ext | 77.1% | 77.1% | 76.0% | 77.1% | 76.0% |
| Existing v3+ | 40.6% | 41.7% | 34.4% | 10.4% | 27.1% |
| Ordinary fresh | 42.7% | 46.9% | 34.4% | 14.6% | 25.0% |
| Conditioned | 5.2% | 8.3% | 0.0% | 1.0% | 9.4% |
| Calibrated | 5.2% | 6.2% | 0.0% | 1.0% | 9.4% |
| Manifest | 7.3% | 14.6% | 0.0% | 1.0% | 9.4% |
| Tracks | 7.3% | 13.5% | 0.0% | 1.0% | 9.4% |
| Panels | 7.3% | 10.4% | 1.0% | 1.0% | 6.2% |
| Context | 8.3% | 12.5% | 5.2% | 2.1% | 12.5% |

Joint coverage across the central 95% of draws was 16.7–34.4% ordinary and 6.2–18.8% context. These ranges indicate resampling variation. They do not estimate uncertainty in downstream performance. Context moved 31 of 96 bills closer to their nearest historical input than the ordinary version and 65 farther away. None of the six compact arms covered bills of three or more pages. The ordinary arm contained 27 such bills. Matching all arms simultaneously by realized page and equipment count leaves only 19 bills per draw. There joint coverage was 63.2% ordinary and 47.4% context, but even a collapsed control repeated per cell scored 47.4%. Later-page natural draws shared only seven eligible bills. A high score on such a small support is weak evidence. The report retains individual paired comparisons, collapse controls, support, MMD, density, nearest examples as aggregate distances, and the alternative neighborhood sizes.

| First page, medians | Nonempty regions | Region tokens | Median region height / page | Same-line share incl. resets | Single-token region share | Document tokens |
|---|---:|---:|---:|---:|---:|---:|
| Historical | 114 | 1,191.5 | .0090 | .4211 | .0507 | 1,743.5 |
| Val | 116 | 1,173.5 | .0091 | .4363 | .0494 | 1,642.5 |
| Ext | 104 | 965 | .0090 | .4298 | .0472 | 1,583 |
| Ordinary | 106 | 1,004 | .0091 | .4155 | .0469 | 1,585 |
| Conditioned | 50 | 529 | .0104 | .3425 | 0 | 584.5 |
| Calibrated | 50 | 530 | .0101 | .3347 | 0 | 585 |
| Manifest | 50.5 | 531 | .0107 | .3655 | 0 | 586.5 |
| Tracks | 50.5 | 531 | .0107 | .3655 | 0 | 586.5 |
| Panels | 69.5 | 489 | .0106 | .3012 | .0127 | 620.5 |
| Context | 75.5 | 566.5 | .0107 | .2763 | .0116 | 951.5 |

The physical calibration target came from the generator training corpus, whose OCR distribution differs from the historical reference in this table. One scalar size adjustment moved height towards that target and reduced forward registration by 16 leaves. It failed to move joint coverage. Splitting captions increased the number of regions, spread the content over more pages and actually reduced first-page token content. Adding legal and office context increased document tokens substantially, but many moved to a second page. The ordinary first page still has almost twice as many region tokens and more horizontal interleaving. The earlier conclusion that ordinary R37 needs better real transfer remains intact. The better-supported compact reader scores do not make those bills a stronger replacement.

## 6. Next experiments and decision criteria

1. **Use the ordinary renderer as the starting point for the next physical comparison.** Preserve its first-page density, variable typography, local captions and rider behavior. Add explicit owner, table, column, row, mention, source and continuation addresses to its output, with no change to visible ink in the control. Require paired OCR and encoder equivalence for that instrumentation, and account for every mismatch. Keep the constrained bill probe as an ablation and physical reference.
2. **Make row facts coherent before exposing them.** Validate identities, quantity level, units, totals, volume and packed mass jointly. The previous passing-total counterexamples are regression targets. Retain the original draws and exclusion reasons, and measure retained distributions by count, carrier family and profile. A sampler that silently removes all high-demand schedules has failed.
3. **Label what the reader confuses.** For the remaining training population, collect concrete typed edges from each field or heading to its intended owner, including empty captions, shared cells, totals, tare, packed mass, unassigned text, description continuations, repeated mentions and competing offices. Include routine whole bills for prevalence and a separate high-confusion sample. Extend the double-read and visibility masks. The 73-page supplement contains no eligible VGM contrasts. A shipment summary can be correct even when no individual row weight is printed. Keep singletons in the training and evaluation strata.
4. **Train for conditional organization, then geometry.** Learn page functions, content allocation, disclosure choices, role competition, row groups and continuation links using the expanded addresses. Keep the independently executable fitter, OCR and evidence checks. Compare measured groups with generated groups crossed with measured geometry and generated geometry under the same shipment demands. Compare a modular planner plus Flow against a joint learned structure and geometry model when supervision supports the comparison. Rebuild the Flow targets from those observations if that test implicates geometry. The present page planner only establishes the value of a shared local convention.
5. **Evaluate realistic evidence without rewarding a verifier shortcut.** Always report complete record and exact role recovery, missing proposals, false positives, visibility, group-level support, mixed regions, owner swaps and wrong-quantity controls. Separate visible, associated, semantically supported and correct. Verify the proposed roles against new independent material without using a common candidate pool as the only judge. Keep the reserved groups untouched until the approach and acceptance criteria are frozen. The calibration findings have already informed development. For expensive rare errors, 48 reserved groups may provide too little evidence even with zero misses.
6. **Require a downstream test.** Retain a common-schema R34v2 comparison and an expanded-schema scorecard. Compare matched training schedules, seeds, token budgets, hardware, sampling and evaluations. Use the same real Egyptian panel with transparent exposure history and independent UAE-relevant evidence when available. Preserve paired results by field and document family. The R34v2 result near 0.94 was obtained under a different training mix and label policy. None of the coverage, teacher precision or OCR results estimates the remaining F1 difference.

These decisions retain positive findings without promoting unverified labels. We have data to train local components, a tested counterexample to trusting classifier agreement, and a way to measure physical improvements. Complete source-level correspondence in the ordinary renderer, trustworthy supervision for document-wide decisions and end-to-end transfer are still open.

## 7. Validation, cost and reproducibility

**Tests and checks.** The final CPU run passed **1,707 tests** with four pre-existing multiprocessing fork deprecation warnings on the saved OCR baseline. It took 163.72 s in pytest, 165.67 s wall, peak RSS 1,566,620 KiB. Ruff checks, formatting and strict mypy passed on the 20 touched Python files with imported modules checked in silent mode. The nine targeted suites cover [training addresses](../tests/test_r37_scope_training.py), [forecast separation](../tests/test_r37_scope_transfer.py), [supplemental scoring](../tests/test_r37_scope_details.py), [numeric mentions](../tests/test_r37_mass_mentions.py), [local planning](../tests/test_r37_document_plan.py), [out-of-panel placement](../tests/test_r37_plan_calibration.py), [delivery links](../tests/test_r37_contact_links.py), [caption correspondence](../tests/test_r37_caption_links.py) and [printing, feasibility and reverse checks](../tests/test_r37_placement.py).

The training supplement, frozen forecast scoring, supplemental scoring, caption-link analysis and full placement report reproduced byte-for-byte. The archived diagnostics and calibration shared planner parameter digest `68664bcaa43222b77eadf55301f45d05e749871b5cf1b354267a4af4bd55c35c`. The input audit used the original pinned configuration, tokenizer, reference hashes and array alignment. These checks cover saved observations. No claim is made that fresh Chromium PDF bytes, GPU inference timing or repeated independent AI reviews are guaranteed identical.

### Performance

Measured on this local setup. All peak RSS readings are KiB as reported by GNU time unless specified. The two large batches of candidate captures partially overlapped other work. The durations include other concurrent activity and cannot isolate accelerator performance. The scoring replay of the unmodified conditioned control before and after extending the probe took 32.65 → 31.01 s and 1,383,700 → 1,390,968 KiB. Cases, trace and summary matched byte-for-byte. Added experiments and validation are opt-in. No production hot path gained a new classifier or blocking call.

| Operation | Measured cost |
|---|---|
| Build supplement | 3.09 s, 284,536 KiB. Median verified load 1.931 ms over 250 runs. A cached 73-page join took 0.00557 ms |
| Read 48 selected training shards, with and without fresh supplement | 139.53 → 145.72 ms median over 12 alternating runs, 523.2 → 501.0 pages/s. Traced Python peak 29,275,991 bytes in both cases. Extra retained data 298,614 bytes |
| Freeze all 82 forecasts | 11.07 s, 264,452 KiB. Separate scoring 3.86 s, 248,896 KiB |
| Numeric stage on earlier 55-page diagnostic | Five-run median equipment prediction 561.53 → 564.30 ms including span selection. Decoder alone 5.19 ms. Traced peak for the two outputs 957,701 → 946,403 bytes |
| Additional span and contact scoring | Reusing identical per-page address selections reduced 229 decodes to 73. Median pure scoring 26.96 → 18.75 ms, process RSS 250,908 → 250,424 KiB. End-to-end replay 3.67–3.87 s |
| Delivery comparison | Calibration prediction 0.201 s original per-page calls → 0.113 s batched alternative. Traced training and cross-validated prediction allocations 1.45 → 1.69 MB. Full process peak 300,676 KiB. Emissions matched unbatched alternative |
| Local placement planner | Fit and diagnostic CLI 6.25 s, 112,700 KiB. Seven alternating sweeps of 8,000 pages gave 67,341 → 68,533 pages/s independent → shared. Forced separate roles gave 68,908 → 67,495 pages/s, about 0.30 microseconds extra per page. RSS 111,732 KiB for both |
| Additional calibration controls | Basic scoring 4.20 s, 250,104 KiB. Added rigid and absolute position measurements 4.60–4.63 s, 249,292–249,772 KiB |
| Blind caption comparison | Read and validate 3.05 s, 209,804 KiB → full diagnostic 3.79 s, 210,800 KiB |
| Complete paired equipment audit | Two runs 25.23 and 25.73 s, 310,016 and 310,104 KiB. Includes all six compact arms, the ordinary comparison and two source cohorts |
| Tokenizer and spatial audit | 40.50 s, 1,194,492 KiB, 300 draws. Separate ordinary evidence audit 7.70 s, 1,191,204 KiB |

| Physical work on 96 proposals per arm | Prepare s | Paddle s | Scoring s | Paddle peak RSS KiB |
|---|---:|---:|---:|---:|
| Ordinary generation | 14.09 | 177.97 | Separate audit above | 3,884,560 |
| Conditioned | 4.53 | 93.82 | 32.65 | 3,582,200 |
| Calibrated | 9.15 | 94.73 | 35.86 | 3,774,244 |
| Manifest | 4.97 | 98.38 | 34.28 | 3,792,132 |
| Tracks | 8.87 | 97.36 | 39.97 | 3,619,860 |
| Panels | 10.55 | 115.50 | 44.47 | 3,673,092 |
| Context | 10.68 | 153.68 | 53.62 | 3,744,300 |

Longer treatment runs include additional pages, registered fragments, membership work and reading the pinned training shards for calibration or fit. The full treatment is more expensive per bill. For generation, learn the distributions once and reuse the fit across a run. RSS measures host process memory. GPU usage is excluded.

### Replay on the same assets

Run from the repository root with the [existing analysis environment](r37-generator-supervision-2026-12-20.md#reproduction). Pin the classifier stack using the versions and code digests in [the transfer recipe](r37-scope-transfer-20261220/transfer.json). Use Python 3.12 with the analysis packages installed or on the import path for structural work, the training environment for rendering preparation, scoring and the tokenizer audit, and the project's Paddle environment for capture. The examples below use `python` for the pinned analysis environment. Set `TRAIN` and `PADDLE` to the corresponding Python executables. The on-disk examples in this workspace are under `artifacts/r37-placement-20261220`. Raw source material, local models, the dataset, native observations, and sealed forecasts are required for exact private replay. Only aggregates and numeric review addresses accompany the report.

```bash
set -eu
umask 077
export PYTHONPATH=.:src:scripts${PYTHONPATH:+:$PYTHONPATH} PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
A=docs/r37-scope-transfer-20261220
D=artifacts/r37-generator-data-20261220/dataset
L=artifacts/r37-structure-20261220/ledger
U=artifacts/r37-placement-20261220
R=$(mktemp -d)
H=543596fe7f69741ea47e940b9ff27421a2ab9c8c1bbbfa8e64e397d662bff1cd
P=ccf8195633409419efadb9a44a96c4a028846cf21d3aecb545343a08ce5d267c
F=3df1b9fc6d5f1c2c25a2833197e4730b458b618826fab5227c9db6eaab645a36
(cd "$A" && sha256sum --check SHA256SUMS)
python -m scripts.r37_scope_training --out "$R/training.jsonl" --summary "$R/training.json"
cmp "$R/training.jsonl" "$U/training.jsonl"
python -m scripts.probe_r37_scope_transfer predict --out "$R/frozen.json"
cmp "$R/frozen.json" "$U/frozen.json"
python -m scripts.probe_r37_scope_transfer score --frozen "$R/frozen.json" \
    --frozen-sha256 "$F" --pin "$P" --out "$R/transfer.json"
python -m scripts.probe_r37_scope_details --frozen "$R/frozen.json" --out "$R/details.json"
python -m scripts.probe_r37_contact_links --out "$R/contact-links.json"
python -m scripts.probe_r37_document_plan --root "$D" --sha256 "$H" \
    --out "$R/placement-diagnostic.json"
python -m scripts.probe_r37_plan_calibration --dataset "$D" --ledger "$L" \
    --reviews "$A/reviews" --diagnostic "$R/placement-diagnostic.json" \
    --out "$R/placement-calibration.json"
python -m scripts.probe_r37_placement --root "$U" --dataset "$D" --ledger "$L" \
    --out "$R/placement.json"
python -m scripts.probe_r37_caption_links --root "$U" --out "$R/captions.json"
for name in training transfer details placement-diagnostic placement-calibration placement captions
do
    cmp "$R/$name.json" "$A/$name.json"
done
python -m pytest -p no:cacheprovider -q --tb=short tests/test_r37_*.py \
    tests/test_audit_r37*.py tests/test_review_r37_evidence.py tests/test_replay_r37_baseline.py
```

Use the contact report's emission hashes and scores for comparisons. Wall times vary. The independent manual categorization in `errors.json` is inspectable by address. It requires the raw panels for re-adjudication. The numerical references under `reviews/` and `supplement/` must never join the training sidecar.

To generate a new physical pilot use a fresh destination. The source and outputs below remain local. The command with `--require-complete` deliberately signals exit 2 on insufficient verification. Inspect its summary and retain the failures.

```bash
: "${TRAIN:?Set the training Python executable}"
: "${PADDLE:?Set the Paddle Python executable}"
V="$R/new-physical"
mkdir "$V"
"$TRAIN" scripts/run_pillar1_validation_batch.py --phase generate --n-docs 96 \
    --base-seed 20261220 --out-dir "$V/source" --large-carrier-ratio 0.5 \
    --large-carrier-brand-swap-prob 0.15
"$PADDLE" scripts/run_pillar1_validation_batch.py --phase ocr --out-dir "$V/source" \
    --device gpu:0 --n-workers 1 --cpu-threads 2 --preview-limit 0
"$TRAIN" scripts/probe_r37_bills.py baseline "$V/source" "$V/ordinary.jsonl"
args=()
for arm in conditioned calibrated manifest tracks panels context
do
    "$TRAIN" scripts/probe_r37_bills.py prepare "$V/source" "$V/$arm" --arm "$arm"
    "$PADDLE" scripts/probe_r37_bills.py capture "$V/source" "$V/$arm" --device gpu:0
    "$TRAIN" scripts/probe_r37_bills.py score "$V/source" "$V/$arm" "$V/$arm-results"
    args+=(--candidate "$arm=$V/$arm-results/cases.jsonl")
done
"$TRAIN" scripts/audit_r37_bills_realism.py --baseline "$V/ordinary.jsonl" \
    --pair-key seed "${args[@]}" --output "$V/realism.json"
python -m scripts.probe_r37_placement --root "$V" --dataset "$D" --ledger "$L" \
    --out "$V/placement.json"
"$TRAIN" scripts/audit_r37_evidence.py --input "$V/ordinary.jsonl" \
    --output "$V/ordinary-evidence" --allocation-controls --require-complete
```

The caption diagnostic is bound to the scored pilot, including its receipts. Revalidate identities before comparing another run. The ordinary pilot's `--require-complete` command correctly flagged incomplete evidence. No synthetic bills from these comparisons were published to an extractor training split.
