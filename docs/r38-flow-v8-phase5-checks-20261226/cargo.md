# Phase 5 and Stage 3 cargo audit

[Main review](../r38-flow-v8-phase5-independent-review-2026-12-26.md) · [Methods and replay](replay.md)

## What improved

**Both training sets now require joining an incomplete cover inventory to later pages. The outstanding weakness is choosing which numbers describe the whole shipment.** The most direct evidence is 14 jointly parseable Ext bills with multiple containers, exactly one populated document package quantity and complete placements that sum to it. C missed eight document totals, D seven, and Option B one. In **every** one of those C and D misses the predicted inventory ID set and entire multiset of (ID, quantity) placements matched the reference. The correct total also has an OCR numeric match in each case.

I used the archived final predictions for Phase 4 (P4), Phase 5 (C), Stage 3 (D) and R37 Option B (B). I aligned by document ID and verified all four runs’ references against the current curated targets. The C/D/B parseable intersection is 51 Ext and 28 Val bills. Unless stated otherwise, joint results below use those fixed panels. JSON validity does not imply schema validity. Official measures were replayed with the case-insensitive R35 direct task in `src/document_ocr/training/metrics.py`.

### Equipment schedule exposure and transfer

A true split requires one ID exclusive to the cover **and** another exclusive to later pages. I decoded the cached Arrow input tokens grouped by positive `spatial_pages`, using each dataset’s cache identity, and matched alphanumeric-normalized target IDs within pages. Tokenizer JSON was byte-identical across the four checkpoints. All 4,380 C and 4,392 D training IDs were found. This verifies ID availability, without certifying row ownership. A stricter per-region test also gave the same C/D split counts.

| Exposure | P4 | C | D | B | Real Val + Ext |
|---|---:|---:|---:|---:|---:|
| True split, at least two containers | 0/590 | 259/601 | 258/599 | 166/577 | 9/54 |
| True split, five or more | 0/271 | 175/282 | 186/285 | 124/259 | 9/25 |

The P4 input baseline comes from the earlier review. On 542 P4/C multi-container bills matched by inventory ID set, placement quantities, populated package list and document measures, **230** went from unsplit to genuinely split (209 from full later lists and 21 from full cover lists). The change survives controlling for those facts. The new disclosure policy in `src/document_ocr/synthesis/flow_v8/clerk.py` around lines 5215–5417 now retains natural spills and can print disjoint subsets when a continuation is planned.

| Ext, all six genuine split bills | P4 | C | D | B |
|---|---:|---:|---:|---:|
| Parseable outputs | 4 | 6 | 4 | 6 |
| Correct placement quantities out of 59 | 19 | 57 | 43 | 53 |
| Cargo relation F1 | .5119 | .9744 | .8350 | .9381 |
| Document package quantities correct / predicted / reference | 1/4/4 | 0/6/4 | 0/3/4 | 1/3/4 |
| Gross values correct / predicted / reference | 1/4/4 | 1/6/4 | 1/4/4 | 3/5/4 |

C's increase on these six bills contributes 71 of the 104 additional correct cargo facts on Ext versus P4. Twenty-one of the 38 extra correct placement quantities came from two P4 JSON failures, with the other 17 coming from bills parseable in both. On the three split Val bills cargo F1 rose from .3077 to .9268 in C, with D at .6857. Those small slices are useful diagnostics. The runs changed multiple factors, and the magnitude of the causal effect of the split policy alone is unknown.

### Remaining inventory issues

On 51 jointly parseable Ext bills there are 194 equipment IDs. The official aligned inventory field scores give 190 correct in C, 186 in D and 174 in B. Correct placement quantities are 164, 155 and 176. One 19-container case, zero-based Ext ordinal 10, dominates the missing links. C and D recover all 19 IDs in inventory but emit one and zero placements respectively. B links all 19. This bill has no populated document package quantity. The real panel includes nine of 54 multi-container bills with populated row quantities and no populated document package quantity, versus 50/601 C, 47/599 D and 50/577 B. An omitted total cannot imply that the placement list is empty.

As an influence diagnostic only, omitting ordinal 10 changes the 51-bill cargo relation F1 from .9008 to .9462 in C, .8726 to .9200 in D, and .9321 to .9246 in B. Keep this case in the score and stress-test long lists with and without a total.

The 46 single-container Ext bills remain difficult. C and D gave 34 and 35 parseable outputs vs B's 41. Cargo F1 was .6243/.6380/.8315 respectively. Among 26 jointly parseable singletons all three runs got 24 inventory IDs right. Correct placement quantities were 20/18/22. On the 25 where the one populated document amount equals the lone placement, predicted document and placement quantity lists disagree on 6/6/1 bills respectively, including 4/3/1 with exactly one populated value on each side. This repeats the scope-consistency issue even without a long list.

## The near-deterministic ordering of totals

I checked every OCR region in page and native region order using the repository’s US and European numeric candidate views and decimal-bounded token matcher. A numeric witness means any candidate numerically equal to the reference, with no tolerance. The match does not assert that a particular occurrence has the right semantic role. An early witness lies in a region strictly before the first matching equipment ID region. A late witness lies strictly after the last such region. A match in a shared region is neither before nor after that ID. A number can have both early and late witnesses. For singleton IDs split over OCR boxes, the region method can miss the ID. The matched C/D training split audit above used the decoded token view independently.

For package totals I restricted the order comparison to multi-container bills with one populated document quantity equal to the sum of fully populated placements. The gross comparison includes all multi-container bills with a gross value. The net comparison includes all bills with net weight.

| Observed OCR property | P4 | C | D | B | Real |
|---|---:|---:|---:|---:|---:|
| Package amount before first ID | 484/484 | 490/491 | 493/495 | 258/454 | 17/39 |
| Package amount after last ID with none before first | 0/484 | 1/491 | 1/495 | 115/454 | 17/39 |
| Package amount both before and after | 356/484 | 379/491 | 373/495 | 199/454 | 3/39 |
| Gross amount before first ID | 562/562 | 573/573 | 572/572 | 297/563 | 24/50 |
| Gross amount both before and after | 396/562 | 436/573 | 428/572 | 203/563 | 6/50 |
| Net value in same OCR region as literal NET WEIGHT | — | 398/398 | 396/396 | 128/399 | 12/43 |

Excluding small package totals below ten gives the same early-match pattern (C 480/481, D 483/485, B 251/446, real 15/37). Comparing the same bills, all 516 matched P4/C multi-container gross labels had early witnesses in both and all 522 C/D matched gross labels had early witnesses in both. Changing the geometry model and accepted population preserved this convention.

The implementation accounts for that pattern. In `clerk.py` line 3674 always adds net weight to description prose with the same cue. Lines 3765–3810 place package, gross and volume text in the narrative cargo item. Line 3846 appends the equipment rows after it. Lines 5184–5208 build the additional grand-total item and lines 5459–5465 append it when continuation rows are pending. A summary at the end therefore usually repeats an earlier answer. The current pipeline can pass an evidence check yet almost never train on having to read to the end to find a total.

## Transfer evidence and limits

On the 79 jointly parseable bills the following are direct numeric comparisons by document. These are separate from typed leaf F1. The error tables compare populated quantity lists, ordered as multisets. A wrong numeric value can still occur elsewhere in OCR.

| Comparable cases | C | D | B |
|---|---:|---:|---:|
| Correct multi-container package total, early candidate | 7/10 | 6/10 | 10/10 |
| Correct multi-container package total, no early candidate | 5/16 | 8/16 | 13/16 |
| Correct multi-container gross, early candidate | 12/13 | 9/13 | 12/13 |
| Correct multi-container gross, no early candidate | 11/19 | 11/19 | 18/19 |
| Correct net, literal NET WEIGHT with value | 5/6 | 6/6 | 6/6 |
| Correct net, all other presentations | 6/12 | 7/12 | 9/12 |

The 26 comparable aggregate package cases split into 14 Ext and 12 Val bills. C missed 14 totals and D missed 12. C still got the entire placement multiset right in 12 of those misses and D in nine. In 11 C and seven D misses the predicted total equals one of the true row quantities. Ext ordinals 6 and 66 illustrate this directly. Both runs reconstruct all 11 and 14 placements respectively. All quantities within each bill are equal. Both runs give one row’s amount as the total. In Ext ordinal 69 both recover the two distinct allocations and predict the container count as the total.

Across all 79 bills, C gave an incorrect populated package list on 27 bills (counting omissions, additions and substitutions), D on 27, B on nine. A single wrong value matched an OCR numeric candidate in 24, 23 and five cases respectively. Out of 19 C and 20 D gross-value errors or extra/missing values, 15 and 17 wrong numeric predictions had OCR matches. Ten C and 12 D had a candidate occurrence horizontally aligned with a container ID, using a vertical center tolerance of half the taller region height. This does not prove which occurrence the model copied.

The data establish a missing training variation, an association with errors and some specific wrong choices. They cannot isolate the contribution of the layout, language or decode recipe to those decisions. Real profile sizes are small. The early/no-early strata can differ in many other ways. Even B's training exposure frequencies should not be treated as target mixture weights.

### In-memory correction experiment

I tested whether the predicted facts alone expose useful consistency checks, without using the references for decisions. Eligibility required one goods item, exactly one package row with a populated integer quantity, at least two distinct equipment IDs, a one-to-one inventory and placement list by ID, and positive integer placement quantities. For mismatches I tried replacing the document quantity by the sum of predicted placements. A second version also required the proposed sum to occur as an OCR numeric candidate. I replayed the official scorer from the held outputs with and without each intervention. No predictions were changed on disk.

| Case | Base package F1 | With OCR-supported sum | Incorrect to correct lists | Correct to incorrect lists | Composite before → after |
|---|---:|---:|---:|---:|---:|
| Ext C | .6303 | .7152 | 8 | 0 | .716656 → .717113 |
| Ext D | .5658 | .6447 | 7 | 1 | .698398 → .698807 |
| Val C | .6415 | .7736 | 7 | 0 | .782163 → .782918 |
| Val D | .5684 | .5895 | 1 | 0 | .688991 → .689110 |

Blind replacement broke three correct lists on Ext C and four on Ext D. Even the OCR-supported variant broke one on Ext D and one on Val B. Commercial packing levels and incomplete predictions can make a sum inappropriate. The experiment is exploratory and the metric impact is small. A consistency check can flag candidates for review, while automatic correction would create new errors.

## Next controlled comparison

Keep the split policy and shipment facts fixed. Make the document summary an independently placeable item. Exercise cases with totals before rows, after rows only, below the last continuation row, adjacent to the first row in a separate aligned column, repeated on multiple pages, and legitimately absent. Preserve the observed packaging level and the distinction between declared totals, number of units and row quantities. Vary net labels, units and locations separately. Include singletons, multiple package families and long lists without a populated total. Record the intended owner and position of each printed quantity. Verify against the OCR actually consumed, including tests where row and total values are exchanged. Match exposure by **realized** ordering, repetition and competition after filtering. Hold the model, document facts, splits, optimization and evaluation protocol fixed for a comparison. Report both the proposed scope measures and full extractor scores across seeds. These probes cannot predict a specific F1 gain.

### Reproduction

The local scripts run from repository root with the training Python environment and `src` on the module path. `base.py` aligns the model outputs and reference targets. `cache.py` reconstructs inventory visibility by page. `score.py` replays the official projections, `gaps.py` categorizes the numeric errors, `evidence.py` measures OCR cues and positions, `paired.py` matches shipment facts, `detail.py` and `check.py` verify influential cases and complete placement multisets, and `scope.py` implements the reference-free sensitivity check. Their aggregate logs are stored alongside the scripts. Dataset abbreviations are `e` for Ext, `a` for Val and `r` for the combined real panel. All example ordinals are zero-based in the respective curated JSONL.
