# The single-container omissions

[Back to the independent review](../r38-flow-v8-phase4-independent-review-2026-12-25.md) · [Local replay guide](replay.md)

## What the real outputs omit

In the Ext-89 set, 46 references have a single container. Both selected models parsed on 32 of those. Phase 4 emitted both `containerInformation` and `goodsItemDetails[].splitGoodsPlacement` on 22. Among the remaining ten, **five omit both keys, three keep only the equipment list and two keep only the allocation**. Every one of the ten retains goods and a package section. Four pass schema validation. Four reproduce the reference ID in the surviving list. Option B returns both sections on all 32, with the right ID in both on 29 including nine of the ten Phase 4 omissions.

All ten fall in the named novel-layout stratum, with 10 misses in 24 shared-parseable singletons there and zero in eight in the major-carrier stress stratum. Seven are single-page documents. Nine have a matching ID on the cover. All ten contain the full canonical ID in one OCR region after removing separators. These cases are separate from unreadable identifiers and malformed JSON.

The ten score .5429 vs .8253 composite and .2500 vs .8500 cargo. They contribute −1.12 percentage points to the total Ext gap using the score appendix's symmetric accounting. The remaining 47 shared-parseable documents still score .7957 vs .8569. This subset was identified through omissions in one system, which biases comparisons against it.

## Is supervision inconsistent?

Every singleton in all four files has one goods item, a package section, one allocation and matching allocation and equipment identifiers. Every multicontainer target has an allocation section. Every zero-container target lacks allocations. A quantity can be absent while the link survives.

| Singleton target | Phase 4 train | Option B train | Val | Ext |
|---|---:|---:|---:|---:|
| Count | 687 | 668 | 29 | 46 |
| Equipment size present | 671 | 646 | 28 | 39 |
| Equipment type present | 671 | 646 | 28 | 39 |
| Package family present | 671 | 656 | 29 | 46 |
| Shipment package quantity present | 646 | 634 | 29 | 46 |
| Allocation quantity present | 646 | 634 | 29 | 46 |
| Allocation quantity matches a package row | 646 | 634 | 29 | 44 |

R35 permits omitted equipment, allocation and package sections, but a placement must point to a listed container. The gold checker warns on unplaced containers. This explains how an omission can pass schema validation. See `bill_of_lading_r35.py` lines 363–380, 409–421, 510–528, 830–850 and `r35_validation_gold.py` lines 1004–1022. A blanket rule equating shipment and placement quantities would conflict with two observed singleton references.

## Which input patterns coincide with failure?

When the ID is contiguous in at least one OCR region, Phase 4 omits a list in 4/24 cases. With separators it omits a list in 6/8. In the novel-layout slice alone the rates are 4/16 and 6/8. Exploratory two-sided Fisher probabilities are .0049 and .0324, without correcting for feature exploration. The polarity survives this restriction. Sample sizes are small and other features covary.

Five of the six separated omissions have punctuation patterns absent from the supervised ID occurrences in **both** training corpora. For instance, the combination of a space after the four letters and a hyphen before the check digit occurs on six Ext and two validation bills across all counts. Of four shared-parseable Ext singletons first showing that format, three have an omission. The shared formatter in `direct_layout/html_realizer.py` lines 2583–2596, called by `flow_v8/clerk.py` lines 1058–1077, offers contiguous digits, the space alone, the hyphen alone, or a space plus dot plus hyphen. The same limited inventory appears in both sets of post-OCR matches. **This gap alone cannot explain the difference between the models.**

| Physical context of the ID | Phase 4 | Option B | Val | Ext | P4 complete | P4 missing |
|---|---:|---:|---:|---:|---:|---:|
| At least one normalized region match | 687/687 | 668/668 | 29/29 | 45/46 | 22/22 | 10/10 |
| Any ID-only region | 535 | 306 | 12 | 22 | 10 | 4 |
| First matching region centered left of x=.33 | 665 | 540 | 24 | 41 | 21 | 7 |
| First match shares a baseline with at least two other regions | 140 | 395 | 16 | 24 | 14 | 3 |
| Known seal in same or adjacent two regions on either side | 177 | 315 | 22 | 28 | 14 | 7 |

Context rows use matched documents. Centers describe whole OCR regions. A shared baseline allows a vertical center difference up to half the taller height. These are contextual proxies. Isolated IDs are much more common in Phase 4 training, though on this small panel isolation alone separates successes and misses poorly.

One further shortcut is visible on zero-container bills. After compacting regions, 54/211 Phase 4 and 47/243 Option B bills contain a check-digit-valid equipment-shaped string. All 54 Phase 4 cases contain one immediately after `FILE REF` in that region, compared with 20/47 for Option B. See `r35_scenario_sampler.py` lines 3173–3187 and `flow_v8/clerk.py` lines 2319–2320. Forcing both lists whenever an ID pattern appears would mishandle these deliberate distractors. Test crossed separator, local density, position and non-owner reference variations on fixed synthetic shipments, retaining paired negative controls and measuring actual OCR outcomes. The associations above do not establish causal gains.

## Reproduction

Run the adjacent score replay first, then `bash <single-directory>/run.sh` from the repository root. `single.py` checks the four splits and both selected test outputs. `style.py` measures first-match typography, shape, association and score attribution, using the score replay's document-aligned counts. `full.py` inventories all matching reference ID occurrences within OCR regions and checks negatives with the project's ISO validator. The logs contain aggregate counts, anonymized row positions and formatting categories only. No weights or input files changed.
