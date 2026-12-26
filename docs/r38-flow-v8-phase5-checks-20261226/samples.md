# What the extractor receives for shipping marks and cargo descriptions

[Main review](../r38-flow-v8-phase5-independent-review-2026-12-26.md) · [Methods and replay](replay.md)

## A confirmed supervision defect

A valid JSON target can omit information the Clerk actually printed. In C, 13 accepted bills have no description in the target but have generated description lines. D has 12. In each corpus ten of these omitted descriptions occur verbatim in a single page's OCR streams, including examples of 3, 10 and 12 words. In each corpus eleven have every generated line visible individually. One of these is a 27-word split description with its first line on the cover and both subsequent lines on the rider. Every omitted case passes the weaker test of finding each normalized word somewhere in OCR. C and D reuse scenarios, so these counts overlap.

The issue is reproducible in the code path.

1. `direct_layout/r35_scenario_sampler.py`, lines 2466–2471, deliberately omits the description for some eligible bills.
2. `direct_layout/r35_llm_linguistics.py`, lines 2031–2045, always sets `goods_description_lines` in the render options but only replaces an existing non-null description target.
3. `flow_v8/clerk.py`, lines 3519–3549, prefers those lines when composing cargo, including continuation and split handling. A nonempty string can now enter the bill even when its target is absent.
4. `direct_layout/post_ocr_align.py`, lines 488–508, 605–622 and 727–728, checks populated fields. This is a one-way check. It cannot catch the missing target in this case.

Make the omission decision govern both the shipment projection and what the Clerk may print. Enforce an explicit equivalence between declared goods descriptions and rendered description segments, with a separate representation for intentionally excluded surrounding prose. Check both directions after OCR. Regenerate affected scenarios and verify that cover-only, rider-only, split and recap paths obey the same decision. Do not copy all LLM output into targets blindly. This is a small, definite inconsistency. Its downstream F1 effect is unknown.

## Marks are readable but presented differently

I matched all accepted rows in C and D to their manifests, including D's separate top-up manifest. Each evaluated bill has one goods item. I distinguish substantive marks from conventional no-mark strings by excluding normalized NM, NOMARKS, NOMARK, NIL, NONE, NOMARKSANDNUMBERS and NOMARKANDNUMBERS for this diagnostic. For literal region matches I uppercase and collapse whitespace and retain punctuation. For page-local evidence I reuse the repository's `_build_spatial_streams` and full-width punctuation normalization in `post_ocr_align.py`, including column-local and dehyphenated streams. A match in a constructed stream establishes text support, with no guarantee of semantic ownership. A later-only match means a page after the cover matches and no cover stream matches.

| Accepted population | Substantive marks, bills | Marks, individual items | Whole OCR region | Only inside a longer region | No one region contains it | Later-only | No page stream match |
|---|---:|---:|---:|---:|---:|---:|---:|
| Real Val + Ext | 68/149 | 179 | 165 | 0 | 14 | 43 | 1 |
| Option B | 711/1,488 | 1,889 | 1,533 | 73 | 283 | 150 | 1 |
| Phase 4 | 717/1,488 | 1,609 | 1,098 | 332 | 179 | 0 | 0 |
| C | 731/1,488 | 1,815 | 949 | 425 | 441 | 0 | 5 |
| D | 721/1,488 | 1,801 | 898 | 470 | 433 | 0 | 3 |

The first three region outcomes partition the items. The last two columns measure page-level evidence separately. The earlier visibility check in `scratch/probe_optb_gap.py` tests just the first eight alphanumeric characters anywhere in concatenated OCR. Full page-local text support is actually very high. In D only three substantive items lack a full literal stream match, but only 49.9% are whole OCR regions vs 92.2% real. At ≤15 characters, a simple length check gives 510/683 D vs 117/117 real. In multi-mark bills, all substantive items each occupy a whole OCR region on 157/456 D, 160/454 C, 270/451 B and 27/35 real bills. Item-level proportions are descriptive because items within one bill are related.

The sampler requests `marks_on_rider` on 128 substantive bills in each of C and D. The Flow Clerk builds one narrative with marks, packages, description and totals. There is no specific consumer of `marks_on_rider` or `marks_in_desc_col` in the inspected Flow V8 code. The other renderers' option names are unreliable proxies for the realized page. In C, 127 of those 128 bills have every substantive mark supported on the cover. The last has incomplete evidence. In D these counts are 126 and two.

**Paired evidence points to the full-width cargo path.** Lines 2274–2297 and 2398–2444 in `flow_v8/clerk.py` check whether columns can carry the required semantic functions and content. When that cannot be done the Clerk can print full-width lines. Lines 3773–3806 join the mark list with slashes after a MARKS & NOS. label and format packages on another labeled line. This couples field presentation to the fit of the complete row. A physically valid layout can teach a different parsing task.

I paired C and D by seed, requiring identical substantive marks lists and a populated description in both final rows. Of 626 pairs, 78 changed whether an OCR region contained normalized MARKSNOS immediately followed by the first mark. In the 50 pairs gaining the cue, the number of mark values occupying a whole region changed from 86 to 13 of 121. In the 28 pairs losing it, this changed from 11 to 43 of 65. Pooling directions, 129/186 values occupied whole regions without the cue vs 24/186 with it. The cue itself partly determines the measured outcome. A second proxy on a different field gives a similar result. A region starting with normalized PACKAGES followed by a digit, longer than ten normalized characters, changed in 76 pairs. Whole-region marks were 122/184 without that package cue vs 33/184 with it. These are associations on retained pairs. Other geometry, OCR and formatting can change with the layout. Neither proxy records an actual branch trace.

## Description boundaries and the real predictions

I replayed `assess_prediction` with the R35 direct task and case-insensitive comparison on archived validation and test predictions. The table uses the three-way intersection of JSON-valid C, D and B outputs, 28 Val and 51 Ext. It counts exact descriptions and ordinary micro F1 over the aligned marks paths. A whole description matches an entire OCR region under uppercase and whitespace normalization. A short description is ≤40 characters. The short cover slice additionally requires the first whole match on the cover with region left edge at least 20% across the page. These are exploratory slices chosen during diagnosis.

| Panel | C | D | Option B |
|---|---:|---:|---:|
| Val, exact description | 18/28 | 16/28 | 19/28 |
| Val, whole-region description | 11/11 | 9/11 | 10/11 |
| Ext, exact description | 23/51 | 26/51 | 32/51 |
| Ext, whole-region description | 12/22 | 15/22 | 21/22 |
| Ext, remaining descriptions | 11/29 | 11/29 | 11/29 |
| Ext, short cover slice | 8/16 | 11/16 | 16/16 |
| Val, marks F1 | 0.438 | 0.459 | 0.685 |
| Ext, marks F1 | 0.462 | 0.354 | 0.491 |

The entire **net** shared Ext description gap appears on standalone OCR regions. On the other 29, equal totals do not imply identical successes. Among the 22 whole-region targets, five of ten C errors and four of seven D errors include the entire normalized reference plus extra characters. All four D extensions add digits. Only one includes a full HS code. This motivates testing where the model stops copying when other measures, commercial references or numbers are adjacent.

After removing cases whose nonempty normalized carrier name occurs in B training, the remaining 16 shared Ext whole-region references score 8/16 C, 10/16 D and 16/16 B. On all 31 such Ext cases counting invalid output as wrong the results are 13, 12 and 23 correct. Exact carrier-name overlap alone cannot account for this difference. Related layouts can still cross that name boundary. The Val pattern is different, and no subset above is large enough to attribute an effect to a single training change.

Short cover descriptions as defined above occur on 49/149 real bills, 231/1,488 C, 218/1,488 D and 379/1,488 B. The median description length is 38 characters pooled real and 61 in C and D. In D, 259/506 whole-region descriptions start left of 20% page width vs 6/59 real. Wording and spatial context should be measured jointly.

The Phase 5 character-zero statistic looks for the first 22 source characters after alphanumeric normalization and counts a hit only when the prefix has at least eight characters and starts its first matching region. This is a prefix test, with all populated descriptions in the denominator. Replaying `audit_phase5_screen168.py` lines 106–122 yields 1,205/1,475 C, 1,204/1,476 D, 45/60 Val and 62/88 Ext. The pooled real count is 107/148 or 72.3%. The 80.8% figure in the comparison comes from a different definition in `docs/r38-flow-v8-phase4-checks-20261225/model.md` line 80. That audit takes the first 12 normalized characters and conditions on finding a whole prefix in one region. Replaying that method yields 59/73 Ext (80.8%), 46/52 Val (88.5%), 1,183/1,414 C (83.7%) and 1,188/1,421 D (83.6%). The change is real under both definitions. For the next check I use the screen's 22-character method. Of 185 D heads found away from the start, 162 immediately follow one of the ten generated lead-ins in `clerk.py` lines 272–283 and 3620–3632. Only seven have any preceding digit in the same region. Real has 6/19 lead-ins and 10/19 with digits. The high-level percentage conceals different boundary decisions.

For marks, the three-way overlap reveals both omissions and wrong attribution. Of the 22 shared Ext bills with substantive marks, D emitted no marks on seven, C on two and B on four. Across shared Val plus Ext, I subtracted the reference mark multiset from each predicted multiset after case folding. Of the extra predicted mark strings, 20/53 C, 6/32 D and 5/40 B were also exact matches for another reference string after alphanumeric normalization with a minimum length of five. Six of C's Ext extras matched equipment identifiers. Coincidence is possible. The test establishes that a visible string can still receive the wrong role. On the 13 shared Val bills with substantive marks the complete mark multiset matched on two C, two D and six B bills. Treat recovery of full lists, role and absence as separate outcomes.

## Wording diversity improved

I repeated the prior Phase 4 lexical audit. Take uppercase ASCII alphabetic runs in native OCR order, form five consecutive runs and measure the fraction of positions shared with at least 25% of the other pages of the same kind. The reported value is the median across pages. Later pages enter this check only when they have a checksum-valid ISO equipment identifier. This differs from the pooled statistic using words at least two characters long in `audit_phase5_screen168.py`.

| Population | Cover | ID-bearing later page |
|---|---:|---:|
| Phase 4 | 41.49% | 31.08% |
| C | 9.33% | 2.53% |
| D | 10.25% | 2.31% |
| Option B | 3.06% | 4.44% |
| Real | 2.49% | 0.00% |

With 50 draws of 149 covers without replacement and seed 42, median results across draws were 41.73% Phase 4, 10.58% C, 11.02% D and 3.42% B. Draws for D ranged from 2.96% to 22.42%. The hard frequency cutoff is sensitive to sample composition. This measures a large reduction in repetitive wording, without establishing how much of the gain comes from LLM output, static clause expansion or rendering changes.

## What to test before scaling

First close the omission mismatch and log the realized page and rendering branch for each field. Then use fixed shipments and equivalent layout proposals to compare the current full-width path against a version retaining individual mark line boundaries even when the totals or description cannot fit their columns. Include complete mark lists on genuine continuation pages, with matching negatives involving seals, IDs and party references. For descriptions, vary short standalone commercial phrases with neighboring totals and separately vary in-region numeric prefixes and suffixes. Verify the output after OCR. Report paired acceptance, whole-region and later-only evidence, wrong-role copies, complete-list recall, overextension and invalid JSON on fixed panels. Existing real panels were used for diagnosis, so a separate untouched set is needed for a confirmatory claim. The observations above support the experiments and give no numerical guarantee of KIE lift.
