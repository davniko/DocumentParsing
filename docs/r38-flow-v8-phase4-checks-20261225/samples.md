# Accepted OCR, disclosure and repeated wording

[Back to the independent review](../r38-flow-v8-phase4-independent-review-2026-12-25.md) · [Local replay guide](replay.md)

I joined each of the 1,488 training rows in `artifacts/flow_v8/stage3_phase4_r35_1488/flow_v8_r35_train.jsonl` to the generated manifest. All page objects matched persisted raw OCR exactly after sorting within document by page index. I reconstructed page roles from the manifest using the ordering in `flow_v8/clerk.py` lines 4509–4523. For comparison I used the 157 accepted Phase 2b Arm A rows in `scratch/phase2b_benchmark/arm_a_flow_v8_upgraded/accepted_ocr.jsonl`, the 1,488 Option B training rows in `artifacts/r37-option-b-v51-gate-1500/train-1488.jsonl` and both real R35 evaluation files together. These populations have different samples and selection. Deltas describe the datasets. Neither patch-specific causal attribution nor KIE uplift follows from them.

## Checks on actual inputs

| Measure | Phase 2b | Phase 4 | Real |
|---|---:|---:|---:|
| Duplicate PAGE PAGE followed by digit on cover | 31/157 | 0/1,488 | 0/149 |
| NOTIFY appears before notify ID on the same OCR region | 34/48 | 0/565 | 0/56 |
| Specific schedule pointer on a later nonlegal page, by bill | 11/157 | 0/1,488 | 0/149 |
| First ID row shows at least two x starts | 27/58 | 454/466 | 20/28 |
| At least two shared x starts across all ID rows | 25/58 | 446/466 | 19/28 |
| At least three shared x starts across all ID rows | 18/58 | 324/466 | 18/28 |
| Some OCR at 40–80% page height on a multi-ID later page | 44/58 | 443/466 | 27/28 |

The two pointer phrases were `SEE ATTACHED CONTINUATION SHEET` and `FULL SCHEDULE ATTACHED`, normalized to uppercase ASCII alphanumerics. Page and notify checks used the same normalization. The table geometry checks use later pages with at least two distinct ISO checksum-valid equipment IDs under the same region-level matcher as `scripts/r38_refine/invariance_signals.py`. I count every qualifying ID line, including repeated mentions. The original preview alignment test looks at the first ID row within ±1.2% page height with x starts rounded to hundredths. The stricter proxy requires x starts separated by ≥3.5% page width with a start within 1.2% width on every row, each row defined by ±0.6% page height from its ID center. The tolerances are diagnostic choices. OCR segmentation, vertically wrapped and narrative layouts can change these rates. Agreement indicates a real improvement in repeatable alignment and a narrower layout mix than the real sample. A two-column test cannot establish correct assignment of weight, seal or quantity.

For an independent check of formatting after OCR I inspected bills with at least two uniquely located first seals lacking a stated sealing party. I classified each prefix immediately before the seal as SEAL, SEAL NO, SL or empty after normalization. I found a uniform category in 426/464 Phase 4 bills vs 10/55 Phase 2b. All 38 mixed Phase 4 bills combine one prefix category and empty observations. Allowing an immediately preceding OCR region consisting entirely of the prefix gives 447/464 vs 9/55. This supports substantial improvement. It does not show a renderer inconsistency in the remaining cases or prove 100% observed uniformity for every style field. The source samples unowned seal style per document, with separate first vs additional seal decisions and separate owned-seal logic (`clerk.py` lines 642–685, 808–825, 1103–1106).

## What the Clerk requests and what the extractor receives

* 129 rider-only requests had a source description longer than eight normalized characters. Zero appeared in full on the cover, 127 were recoverable as a contiguous normalized substring on a rider. Those two unmatched cases need no inference of truncation from substring search alone.
* Of 57 split requests, one lacked a description and 32 more did not qualify under the actual line, clause or eight-word rule (`clerk.py` lines 787–805). All 24 qualifying cases had split segments in the manifest. Twenty had the exact normalized first segment on the cover and second segment later. Four lacked a contiguous match for the first segment anywhere. Twenty-six of all 57 requests printed a complete description on the cover. Distinguish requests from eligible cases and realized evidence.
* Of 108 cross-page equipment repeat requests, 81 had the same target ID on the cover and later. Those 81 exactly coincide in count and mechanism with the cover preview plus FULL SCHEDULE ATTACHED. All 108 had every ID later, and 27 had no target ID on the cover. Of 56 requests to keep three to five units on the cover, 37 show at least one ID there, 34 show all. The flag affects one branch of the transfer rule, while spill and repeat conditions can still take priority.
* The synthetic scenario sampler requests `same_page_ctr_repeat` 61 times. The inspected Flow V8 implementation has no consumer for that key. Zero of all 1,277 containerized Phase 4 bills repeat an exact normalized target equipment ID on a single page. Real has 5/129, Option B 41/1,245. Check whether the business context calls for a repeated identifier before adding one.
* The first occurrence order of all normalized target equipment IDs agreed with the output list for 590/590 multi-container Phase 4 bills and 54/54 real bills. There is no evidence for randomizing that ordering.

Using observed checksum-valid ID counts, the fraction with an ID first seen after the cover is 181/727 for one, 128/316 for two to four, 261/264 for five or more. Phase 2b had 1/79, 26/35, 28/28 and real has 18/71, 5/27, 19/25. This proxy includes visible distractors and omits unreadable or checksum-invalid IDs. It measures the visible task. The next comparison uses the labeled inventory.

For 400/590 multi-container Phase 4 bills with any target ID later, the entire set also appears later in every one of those 400. Only 41 of the 400 show any on the cover, as previews. Zero of 590 have at least one distinct ID only on the cover and another only on later pages, vs 9/54 real, 3/63 Phase 2b and 166/577 Option B. All nine real examples have at least five units. I searched uppercase ASCII alphanumeric IDs in normalized, joined OCR separately per page. Requiring each match to lie inside one OCR region gives 165/577 Option B. The difference is one seven-unit bill at one-based row 140. On its second page the 11-character target identifier spans adjacent boxes 45 and 46, split 4+7 at identical normalized top y=0.34933 and horizontal gap 0.00382 page widths. The stricter test discards the incomplete inventory. A real case changes from partial to cover only without affecting the nine real partitions.

`clerk.py` lines 4248–4345 can deliberately replace a partial spill with a whole schedule transfer. The cover pointer competes for finite space. Specific pointers survive in 387/543 bills with all target IDs exclusively later. The source excludes a spilled pointer from the rider, which fixes the stray pointer issue. To evaluate future generation, separately track cover-only, continuation-only, preview plus full continuation, genuine partitions and repeated rows. Allow a physically feasible partition to survive when that was the planned disclosure. Count successes after OCR with all row relationships intact. Matching any-later rates alone can hide a missing task.

## Density and repeated language

The 1,101 multipage Phase 4 bills comprise 641 rider only, 96 legal only and 364 with both. Of 1,488 covers, 1,125 riders and 557 legal pages, the respective sums of tokens with each page index in the actual Phase 4 training Arrow cache are 1,526,966, 538,154 and 1,768,963. Legal pages account for 46.1% of page-indexed tokens. The median cover, rider and legal lengths are 1,017.5, 477 and 4,271. Removing legal pages in a counting exercise drops the multipage word P75 from 3,319 to 814. This does not measure a training effect or justify dropping legal pages wholesale.

The supplied `diagnose_multipage_gap.py` uses ≥350 OCR words for a dense later page and 15–349 for a rider candidate. I reproduce 357/1,101 Phase 4 mixed bills, 183/995 Option B, 6/36 Val and 18/89 pooled real. Its floor-index word P75 is 3,319, 1,775, 1,257 and 2,416 respectively. The dense-page rule catches 11/49 real later pages containing visible checksum-valid IDs, against 1/703 Phase 4 and 6/557 Option B. Density is a poor stand-in for legal status on real documents. A long page of equipment can carry target evidence. Inspect content before reducing page frequency.

I measured common wording in native OCR order. Extract uppercase ASCII alphabetic runs and take five consecutive runs at each position. Count whether that sequence occurs on at least 25% of the *other* pages of the same kind in that dataset. Compute a fraction per page, then take the median. Numbers and punctuation disappear, so this measures shared lexical patterns and can span OCR regions. It does not imply copied documents, shipment leakage or exact tokenizer overlap.

| Population | Cover | Later page with ≥1 valid ID |
|---|---:|---:|
| Phase 2b | 37.19% | 10.36% |
| Phase 4 | 41.49% | 31.08% |
| Option B | 3.06% | 4.44% |
| Real | 2.49% | 0.00% |

With 50 subsamples without replacement of 149 covers each, seed 42, Phase 4's median across draws was 41.73% with range 37.01–45.99%, Option B 3.42% with range 2.69–4.12%. The real panel uses all 149. For 49 ID-bearing later pages, Phase 4 was 29.71% with range 8.45–38.06%, Option B 4.48% with range 2.44–6.94%. These are sample-size sensitivity ranges. At the more permissive 10% frequency threshold on the full sets, Phase 4 covers scored 45.87%, Option B 17.04%, real 9.22%. At 50% the figures were 21.72%, 1.03% and 0.59%.

Examples drawn from the synthetic code are `SIGNED ON BEHALF OF CARRIER` (`renderer.py` line 193), found on 1,387/1,488 Phase 4 covers, 1/149 real and 0/1,488 Option B. `MARITIME LAW AND JURISDICTION APPLY` appears on 923 Phase 4 covers and zero real or Option B covers. `SOLAS VGM NOTICE VERIFIED GROSS` appears on 344/703 Phase 4 ID-bearing later sheets and zero real or Option B counterparts. See `clerk.py` lines 144–191 and 461–477. The specific schedule pointer phrases also occur on 468 Phase 4 covers and zero real or Option B covers. By contrast, the generic language `IN APPARENT GOOD ORDER AND` occurs on 1,253 Phase 4, 105 real and 1,161 Option B covers. Repeated maritime phrasing is normal. The opportunity is to vary the disproportionately rigid phrases, their positions and links to answers while holding the facts fixed. Test this separately from changing casing. Keep within-form coherence and verify observed field ownership. A coverage statistic alone cannot identify how much F1 any of these changes would recover.
