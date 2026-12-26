# One-container bills and the missing relationship between equipment, package and weight

[Main findings](../r38-where-synthesis-differs-and-donor-refresh-2026-12-26.md) · [Evidence and replay](replay.md)

**The observed gap is finer than whether totals come early or late.** In real one-container bills a line or horizontal band often tells the reader the equipment ID, the packages, the gross weight and sometimes the volume all together. The old native templates and Flow recombination preserved this convention. P, C and D almost exclusively put a package quantity on the equipment row while keeping the shipment weight elsewhere. I traced this through the scenario and row preparation code and tested that the existing row constructor can carry the extra information. Separate tests check package-count ambiguity and the quality of relationship validation.

## Printed arrangement in final OCR

I scanned the complete accepted training files and the current Val and Ext references. I selected exactly one equipment entry and one goods item. Each denominator below additionally requires the corresponding numeric target and an OCR match for the ID and every measured value. The gross test requires kilograms with a value at least 100. The package test requires exactly one populated quantity at least 10 and exactly the same single populated placement amount. The volume test requires a value at least 1. These analysis cutoffs reduce coincidences with counts, dates and fractions. They are unsuitable as acceptance gates.

| Source | All singletons | ID and gross aligned | ID, package and gross together | ID, package, gross and volume together |
|---|---:|---:|---:|---:|
| Val | 29 | 19/26 | 16/22 | 9/16 |
| Ext | 46 | 19/42 | 10/19 | 8/14 |
| Combined | 75 | 38/68 | 26/41 | 17/30 |
| Historical R34 real | 370 | 257/357 | 200/267 | 119/167 |
| R34 templates | 7,096 | 4,875/6,751 | 2,791/3,894 | 1,494/2,409 |
| R34 Flow, including inpaint and edit | 3,137 | 1,952/2,745 | 1,041/1,501 | 620/916 |
| Phase 4 P | 687 | 0/584 | 0/349 | 0/209 |
| Phase 5 C | 668 | 0/561 | 0/339 | 0/205 |
| V8.1 D | 672 | 0/559 | 0/341 | 0/205 |

Historical counts describe the source files before the extractor's IPF sampling. These include related templates and repeated parent facts. C and D use the full final 1,488 inputs each, including D's four retained top-ups. The 200-source feasibility draw contains this convention. Of 123 one-container historical real parents, 91 qualified for the three-way test and 73 aligned. Among their bank's eligible template descendants, 838/1,132 align, across 74 parents. This includes 226/311 in the development lane, across 17 parents. Thus a real-form baseline can preserve this mechanism even if it excludes familiar forms. Audit post-fill behavior on new OCR.

### What the test measures

The ID is an uppercase alphanumeric match within a region. I remove its characters before searching that region for numbers. I reuse the repository's two locale views and decimal-bounded token matcher from `src/document_ocr/synthesis/flow_v8/evidence_gate.py`, comparing values by numeric equality. A qualifying ID must share a page with the measured values. Their vertical centers must each lie within half the smaller of the respective region height and ID region height of the **same ID occurrence**. Sharing one OCR box therefore qualifies. A region can include words and multiple values. This is a geometric proxy. It cannot certify that each detected occurrence has the right semantic meaning. Clipped suffixes and OCR-split numbers can affect counts. These are stored-region counts before tokenization.

For gross alone, 71 of 75 real bills had eligible labels and 68 had both OCR matches. In C and D the corresponding labels and matches were 561/561 and 559/560. Halving the tolerance still gives 34/68 real and zero in both C and D. Ten of the 38 real alignments put gross and ID together in a single OCR region, and 28 have an aligned weight farther right. Restricting to one-page documents gives 12/28 real, 77/135 historical real, 1,298/2,546 templates, 629/1,112 historical Flow, 0/153 C and 0/138 D. Requiring both the ID and gross to be visible on the cover gives 28/51, 0/421 and 0/432 for current real, C and D respectively. Page mix and the addition of legal backs cannot by themselves explain this.

I inspected the relative region offsets for all 26 real three-way matches. Eight have all three facts in a shared ID region. In other examples the ID starts near 4% of page width, packages near 28% and weight near 76%, or a continuation aligns the ID at 4%, quantity at 24%, weight at 78% and volume near 88%. These are rounded geometry examples. All 26 have different package and gross numeric values. Six of the 26 matches occur after the cover. The pattern includes inline schedules, ordinary tables and continuations.

The packages themselves are printed successfully. In the three-way test, the package amount aligns with an ID but the gross does not on 334/339 C and 340/341 D, versus 4/41 real under the separate ID-proximity tests. In the broader package-only comparison every C and D qualifying example has the quantity in at least two OCR regions, 389/389 and 399/399 respectively, versus 32/43 real. A single physical statement can sometimes provide both a placement and a shipment quantity. Preserve that option when the statement and scope explicitly justify it.

## Where the difference enters

The tested `src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py` around lines 2490–2525 gates the per-container weight and volume display map behind at least two containers. The manifests contain a nonempty map on 463/601 multi-unit C and 454/599 multi-unit D examples, and **zero on all 1,340 one-unit examples**. The aggregate measures live on the goods item. In `flow_v8/clerk.py` around lines 1638–1651 and 1718–1776, the container row reads measurement objects from the placement or this map. The display text for the package quantity takes a different path and is generally present. Both the column variant and the full-width variant are built around lines 1835–1985.

The concurrent Clerk revision separates early and late aggregate presentation around lines 3588–3599 and 4085–4145. A late summary in a separate line addresses a different need from a physically shared schedule row. This is a check against the live code at the recorded digests. The OCR table describes the previously generated files. Neither establishes the final outcome of the separate revision under way.

### Positive intervention without rerendering

I joined every C and D singleton by manifest ID and checked that its inventory agreed with the final record. I called the current row preparation and item constructors with fresh, identical per-seed formatting state on both passes. In the second pass only, for one goods item and a single unit with a printed shipment gross in the scenario, I supplied the existing goods gross and any existing volume as a row display option under that ID. I held targets fixed. This is a capacity test on temporary copies. It does not infer a general rule for assigning cargo to a container.

| Row-constructor result | C | D |
|---|---:|---:|
| Ordinary singleton rows with gross / volume strings | 0 / 0 | 0 / 0 |
| Enabled gross string in both column and first inline line | 647/647 | 649/649 |
| Enabled volume string in both variants, among these with volume | 416/416 | 416/416 |
| ID, ID surface, package text, seal lines, VGM and tare unchanged | 647/647 | 649/649 |
| Existing row fact-path list unchanged | 647/647 | 649/649 |

The last row is important. A new string can appear without the existing row evidence list recording the added mention. Explicitly record the relation between the printed occurrence, the shipment measure and any independently declared equipment measure. Fit, pagination, OCR and semantic verification remain untested by this intervention. Do not copy every aggregate onto the only row. Some bills provide a shipment total only, others a row statement, others both, and some provide no valid assignment. Never turn VGM, tare, net or an inferred sum into cargo gross.

## Is this the cause of the one-container score deficit?

The missing layout pattern is firmly observed. The saved predictions do **not** justify claiming that its absence caused a corresponding gross-weight failure. On the 68 eligible real bills above, C recovered the exact gross value and unit in 29/38 aligned and 18/30 other cases, counting malformed output as failure. D achieved 24/38 and 18/30. On the subset where C, D and the earlier comparison run B all emitted parseable JSON, both C and D achieved 19/19 aligned. The remaining cases gave 12/17 C and 13/17 D. Matched parses select easier cases. Role difficulty and output validity matter separately.

Among the 41 three-way eligible real cases, D produced parseable JSON on only 14/26 aligned and 12/15 others. Corresponding C counts were 20/26 and 12/15. On the ten aligned bills where all three parsed, exact numeric package list, placement list and gross with unit were 10/10, 10/10 and 10/10 C, and 8/10, 8/10 and 10/10 D. On nine other jointly parseable bills the equivalent counts were 5/9, 6/9 and 9/9 C, and 4/9, 6/9 and 9/9 D. This small panel argues for retaining both patterns, including the difficult cases where a package figure is far from the ID. No generation or scoring change is justified solely by these conditional rates.

## A second distinction within quantity competition

I selected singletons with a single populated shipment package quantity greater than one equal to their one placement amount. I looked for an explicit one-unit count next to a container noun or abbreviation such as CTNR, or a size cue such as 1 × 40, after excluding the ID. Matching is within OCR regions in native order. The size probe recognizes the four sizes 20, 40, 45, 53 with X, multiplication sign or asterisk and optional spacing. OCR errors, prefixes and unrelated numeric strings can affect matches.

| Source | Denominator | Size cue | Container noun cue | Either cue before or sharing first true amount region |
|---|---:|---:|---:|---:|
| Val + Ext | 61 | 23 | 16 | 23 |
| Historical real | 329 | 150 | 141 | 161 |
| Templates | 4,986 | 2,049 | 2,217 | 2,158 |
| Historical Flow | 2,166 | 850 | 843 | 1,028 |
| Phase 4 | 489 | 0 | 248 | 0 |
| C | 479 | 0 | 245 | 0 |
| D | 482 | 0 | 283 | 2 |

The sampled labels are similar in a critical sense. A container count of one would be wrong as the package answer throughout this panel. Synthetic C and D do print container nouns with counts frequently, but the count almost never competes *before* the first correct package witness. In the 33 real cases where C, D and B all parsed, C returned a package list of exactly one instead of the larger quantity three times, D six times and B zero times. Four of D's six errors had a container-noun cue, and in three of those four D still returned the correct placement quantity. None of the observed substitutions of one involved the detected size cue. Treat the absent size convention as a coverage gap. It does not explain these specific mistakes. There are also only nine jointly parseable examples with the noun cue. The detector cannot determine which token was copied.

The sampler around lines 3089–3097 requests `ctr_count_in_pkgs_col` on 60 singletons in C and 61 in D. The legacy `direct_layout/html_realizer.py` around lines 5413–5418 explicitly consumes it. I found no direct read in the Flow V8 module at the time checked. Toggling the flag left the prepared row and cargo item unchanged on all 1,340 singleton constructions. Other Clerk code writes equipment counts independently, including late summary headings and restricted glued descriptions in the live revision. A requested flag is not an observed exposure. Measure the first actual competing count, correct quantity, package level and relative placement in the resulting OCR.

## Negative controls reveal an independent gate defect

A one-container bill can still have more than one packaging level. The sampler around lines 2373–2406 can explicitly select which quantity belongs to the unit via `alloc_pkg_index`. Restrict to one unit, two distinct populated package quantities and a single placement with one of those quantities. I verified the selected level against the raw scenario in every case. I then changed only the placement on temporary copies while preserving the original page arrays. A second perturbation uses the larger of the two quantities plus 11,111, a deliberately wrong integer I separately verified was absent from the OCR numeric candidate sets on all 189 cases. The controls use the live evidence checks against previously accepted material.

| Replay | C | D |
|---|---:|---:|
| Unchanged nested examples still accepted | 94/94 | 94/95 |
| Placement changed to the other printed level, still accepted | 94/94 | 94/94 |
| Placement changed to an unprinted value, still accepted | 94/94 | 94/94 |
| Separate single-quantity controls still accepted | 40/40 | 40/40 |
| Placement alone changed to one, still accepted | 40/40 | 40/40 |
| Goods quantity alone changed to one, still accepted | 29/40 | 29/40 |

One unmodified D case fails the live evidence check for a party ID box swap. I excluded it from both paired alterations. The independent single-quantity panel uses the first 40 singleton controls per arm in file order with equal, populated, greater-than-one quantities. All accepted mutations altered at least one scored fact. The same underlying shipment can occur in both arms. These tests demonstrate what the checks admit. They do not measure naturally occurring label errors in deployed samples.

The reproduction starts at the manifest target, using the prior review's `gates/library.py` function `assess`. It applies production alignment including disjoint segments, the unaligned no-mark check, verbatim and contradiction tests, `audit_r35_post_ocr_evidence`, task canonicalization, geometry validation, serialized leaf checks and a scored-fact comparison. Unchanged controls must equal the final training target. This is a target-side test downstream of rendering and OCR. It does not assert that a correctly built source scenario can create all of these mutations.

The failure has a precise mechanism. In the inspected `src/document_ocr/synthesis/flow_v8/evidence_gate.py`, line 900 conditions aggregate-to-placement consistency on at least two populated split rows. Line 1089 also requires at least two mapped placements before checking the quantity near the equipment. The direct schema checks inventory membership at `src/document_ocr/label_schemas/bill_of_lading_r35.py` lines 846–851. Referencing the right ID with the wrong quantity can pass. Ordinary leaf occurrence cannot distinguish inner from outer when both appear.

There is recoverable evidence. Both quantities appear in candidate numbers on all 189 nested examples. Within the half-height ID test, only the scenario-assigned quantity aligns on **93/94 C and 92/95 D**, both on one C and two D, and neither on one D. Quarter-height gives only 84 and 74 correct-only matches and even a wrong-only match on one D case. A hard narrow threshold would be brittle.

A suitable test contract should bind placement to equipment, package level and printed quantity occurrence. For a shared statement, explicitly cover both target roles with that one occurrence when supported. Maintain the selected level through nested declarations and reflow, and keep source-supported additive and unquantified cases distinct. Validate scalar occurrence and level consistency for any positive placement count, including one. Check the physical row or explicit alternative link after OCR. Route ambiguous or interrupted evidence for review. Avoid deriving absent totals, using the nearest figure unconditionally or requiring two different printed numbers when a single statement suffices. Section 10 of `BILL_OF_LADING_LABELING_REFERENCE_V2.md` governs package scope and source-supported allocations.

## Reproduction and follow-through

Scripts and logs are in the private singleton audit directory. Use the local training Python with the project root, src, scripts and synthesis environment site-packages on PYTHONPATH, CPU only, one BLAS thread. Run from the repository root in order. Intermediates are local and may contain reference numbers, so keep them private.

1. `single.py` reads the three archived R34 training files, both real panels, P/C/D and the historical comparison training set. It loads saved evaluation outputs by document ID and asserts JSON reference equality. `report.py` computes the alignment and numeric accuracy tables. `distribution.py` covers package and equipment subsets.
2. `count.py` adds same-occurrence and conflicting-count features. `conflicts.py` computes the parse and substitution splits. `baselines.py` emits only relative positions, offsets and feature flags on the 26 matched cases. `bank.py` joins the private 200-source draw from the previous comparison. Cached JSON files can be regenerated by the first and fourth scripts.
3. `effect.py` probes current row capacity from cached manifests. `rowband.py` checks numeric alternatives independently. `challenge.py` runs the paired target alterations using the archived Phase 5 audit harness, while `why.py` checks unchanged evidence diagnostics. Read the corresponding text logs. The recorded SHA-256 prefixes for Clerk, scenario sampler and evidence gate are respectively `1152e01fb453`, `fa9b4034904b` and `6c26c0600f07`. Check for subsequent changes before interpreting the results as current.

For future revisions, compare the same inventory and amount strata before and after each change. Count proposed and realized relationships in final OCR, including count cue before quantity, separated versus shared aggregate and schedule evidence, both inline and aligned variants, and ambiguous levels. Verify the untouched controls and the mutation sensitivities independently. Keep the donor-derived comparator's natural rates visible. These inexpensive checks locate missing conventions and blind checks without another extractor run. They cannot establish the F1 impact of correcting either.
