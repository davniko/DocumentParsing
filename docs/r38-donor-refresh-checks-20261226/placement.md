# Why a plausible cargo grid becomes a full-width paragraph

[Main findings](../r38-where-synthesis-differs-and-donor-refresh-2026-12-26.md) · [Evidence and replay](replay.md)

The current synthesis path often **draws the correct number of columns and assigns them the wrong jobs**. Some common real arrangements cannot be expressed by the renderer. The Clerk then has to place a quantity under a narrow heading, or put container IDs in a form with no compatible field. It moves the whole row to full width when the columns cannot carry the row. This is a concrete way to lose realism even when the Flow model has produced credible geometry.

Three different tests support that diagnosis. The completed C and D training files contain the predicted heading imbalance. A comparison on real forms shows that the imbalance can arise even when geometry comes from compiled observations. A controlled intervention in the current Clerk changes the placement outcome by changing **only the mapping from columns to facts**. The tests establish a cause of placement failures. Their effect on real extraction F1 is unmeasured.

## 1. Does this actually reach the model input?

In each archived first-page OCR file, uppercase each region and remove nonletters. Find distinct regions ordered from left to right with DESCRIPTION (`DESCR`), GROSS or WEIGHT, then MEASUREMENT (`MEAS`, `CBM` or `VOLUME`). Require successive centers more than 3% of page width apart and all centers within 2% of page height of the description. Count at most once per bill. Look for an additional `TARE` region between gross and volume, an exact `TYPE` between description and gross, or an exact `HM` left of description in that band. The last three counts are subsets of the ordered anchors column. Each run's source file hashes were checked against its training dataset report.

| First pages | Bills | Ordered anchors | Tare between | Type between | HM left |
|---|---:|---:|---:|---:|---:|
| Real Val | 60 | 50 | 8 | 0 | 1 |
| Real Ext | 89 | 70 | 3 | 0 | 1 |
| Real R34 training | 600 | 489 | 69 | 0 | 21 |
| R34 native templates | 11,052 | 8,748 | 1,077 | 0 | 442 |
| R34 Flow/inpaint | 6,493 | 4,892 | 331 | 0 | 2 |
| Phase 5 C | 1,488 | 962 | 0 | 122 | 0 |
| Stage 3 D | 1,488 | 980 | 0 | 146 | 0 |

The pattern survives doubling the height tolerance. The 11 real evaluation and 69 historical real tare signatures are unchanged, C and D still have zero, and their type counts become 125 and 146. A search for `TARE` anywhere on a cover finds 42 C and 40 D examples. Word presence alone would miss this issue. These are deliberately simple spatial signatures, sensitive to spelling, OCR merges and the reference mix. A zero in this table means no match to this test. It does not imply no real carrier uses a type column.

## 2. What information is lost?

In `src/document_ocr/synthesis/flow_v8/`, `grammar.py` selects a column count using exact, lower-bound or proposal evidence. In `trainer.py::_pack_table_supervision`, complete ordered cuts supervise the full vector of relative widths. Partial tables can still supervise individual cuts and agreed heading-gap intervals. In `renderer.py::build_unified_table_column_plan`, cuts are filtered and deduplicated. Then `_assign_cargo_column_functions` chooses the roles and titles based on count and the widest column. That last decision also applies to the renderer's compiled real-reference path. The model cannot select an unavailable role combination by predicting better coordinates.

I joined all 1,658 staged F records in `dataset_r38_v8_1` train and validation to the R38 `extraction-12823` proposals and aligned native OCR. I verified the raster digest at the OCR join. I excluded 88 without exactly one resolved grouped cargo header and 143 where grouped count differed from compiled renderer count. Among the remaining 1,427 same-count covers, these three strict cue patterns are particularly informative.

| Real OCR evidence in grouped headings, left to right | Seen | Grouping agreement flag | Distinct isolation groups | Renderer result on the matching compiled plans |
|---|---:|---:|---:|---|
| 3 columns, description + package + marks together, weight, volume | 345/375 | 330 | 13 | All 345 become description, packages, combined weight + volume |
| 6 columns, description in 3, gross weight in 4, tare in 5, volume in 6 | 170/251 | 137 | 3 | All 170 become description, equipment type, gross weight, volume in those positions |
| 6 columns, quantity in 2, literal HM in 3, description in 4 | 36/251 | 33 | 4 | All 36 receive seal, packages, description there |

The cue tests use normalized OCR fragments, including common abbreviations for packages, weight and volume. The grouping agreement flag comes from the compiled record. It certifies neither body occupancy nor a semantic interpretation of every heading. I do not assign a meaning to the short HM code. The key observation is that **quantity is explicitly named next door**. The two six-column patterns are disjoint.

Counts are heavily concentrated. One isolation group accounts for 330 of the 345 three-column examples. One accounts for 168 of the 170 gross and tare examples. This is strong evidence for missing real conventions and weak evidence for any universal frequency. All 345 and 170 are in generator training. Of the 36 quantity and HM forms, 28 are in training. In the 28, zero carry the complete width-vector mask, while 24 carry all five agreed gap intervals. Of 42 same-count six-column training examples with the complete width-vector mask, 39 are in the gross and tare pattern. The printed role problem is downstream of that imbalance. Width supervision alone cannot resolve it.

## 3. Holding real topology and shipment fixed

I used the 91 first faces common to the V8.0, V8.1 and V8.2 compiled validation splits. Encode and decode V8.1's real topology once and feed the same ordered batch to both Stage 2 `best_flow_full_multipage.pt` checkpoints using CPU Heun sampling, 24 steps, seed 20261226 and default spine snapping. Keep 90 forms passing the common cover-compartment check with no required freight owner. The 90 contain 42 five-, 16 four-, nine six-, two two-, one three-column and 20 unknown cargo counts. The unknowns all receive the Clerk's five-column default. An unknown receiving a default is not evidence that Flow learned a five-column table.

Shuffle C's pre-OCR generation manifest with Python Random seed 20261226. For sorted common page index i, use entries 10i through 10i+9. Keep the same ten scenarios, render choices and seeds for each topology in all three arms. Use the same current Clerk throughout. Capture its first cover cargo packing call in a cover-only packet before subsequent redistribution and page decisions. Log why it chose columns, full width or spill. For each original pack, compare the complete instrumented return with the unmodified packer from the same random state. All matched. Spilled means still waiting after this call, including any items waiting behind an earlier row. It does not mean omitted from a finished document.

| Geometry and other Stage 2 outputs | First narrative in columns / full width / spill, 900 | Equipment in columns / full width / spill, 2,673 | Median canvas height, fraction of page |
|---|---:|---:|---:|
| Compiled V8.1 real reference | 826 / 11 / 63 | 747 / 19 / 1,907 | .225 |
| V8.0 model | 866 / 34 / 0 | 832 / 31 / 1,810 | .221 |
| V8.1 model | 855 / 45 / 0 | 950 / 69 / 1,654 | .235 |

The reference is a compiled proxy using observed cuts, gap midpoints and fallback rules where necessary. The first comparison changes the entire Stage 2 output, including geometry and other attributes. It does not compare genuine real entries to their synthetic counterparts. V8.1 often puts more equipment on the cover while also producing more full-width rows. There is no simple winner here. Only 14 forms have an exact cargo count, all four or five columns. On those 140 trials both models place every first narrative in columns.

### How the V8.1 difference arose

Eight full-width first narratives in both model arms came from a three-column plan missing compatible roles. The remaining 26 in V8.0 and 37 in V8.1 tripped the package-column width check. Giving the packer nearly a whole page of vertical space left all of these failures unchanged.

All 11 additional V8.1 failures occur on two forms for which V8.0 turned six requested columns into five. V8.0 predicted third-column fractions .0134 and .0116 of owner width, below the renderer's .015 cut separation. The resulting merged five-column plans assigned packages to column two. V8.1 retained the sixth column and assigned packages to column three. Neither the apparent five-column success nor the six-column failure proves which checkpoint is generally better.

All seven narrow V8.1 forms belong to **one** isolation group. Each has the quantity and HM headings and five agreed gap intervals. They provide no observed interior wall cuts. The predicted narrow third column is 8.5–16.7 points wide on the 595.28-point canvas. The compiled proxy gives 44.3–46.0 points there. That proxy is a midpoint construction, with very broad underlying intervals. Even the implied minimal width between the two heading gaps would only be 6.5–7.2 points on these owner spans. Actual predicted second cuts lie outside the corresponding source gaps in this replay. A generated form is free to move its headings. The intervals cannot establish the historically correct wall location.

### Controlled interventions

In `clerk.py::_pack_cargo_items_into_canvas`, each populated interior column loses 2.4 points per side and must have at least 12 points left. A column missing that requirement can force the entire row to full width. Clearing the check still leaves the actual text-fitting step.

| Same seven forms × ten scenarios | First narratives aligned / 70 | Equipment aligned / full / spill, 217 | All pending items |
|---|---:|---:|---:|
| Current V8.1 placement | 33 | 2 / 54 / 161 | 318 |
| Move only right cut of column 3 to give 16.801 points | 52 | 25 / 25 / 167 | 330 |
| Move same cut to give the compiled proxy width | 70 | 42 / 0 / 175 | 354 |
| Keep all original cuts, change only body routing | 70 | 53 / 0 / 164 | 333 |

The first two interventions borrow space from description. Eighteen narratives still fail package text fitting after clearing the width threshold. In the role intervention I passed the existing combined marks/container/seal content to column one, package content to column two, left the small third slot unused and retained description, weight and volume. I changed the routing of the body only, after building the original item queue. No headings were altered or emitted in the intervention. Leaving HM empty is a diagnostic device and carries no policy decision for populated or hazardous shipments.

I also ran a distinct intervention on the 330 three-column training covers with the grouped cues and grouping agreement, using compiled reference geometry and one shuffled C scenario per cover. Twelve isolation groups are represented, with 318 examples in one. Routing the existing combined marks, package and description content into the first column and separating gross and volume raised aligned first narratives **154 → 330**. Of 968 equipment rows, aligned / full / spill changed from **0 / 637 / 331** to **601 / 0 / 367**. This is a direct placement failure with the source geometry held fixed. The increase in spill also explains why measuring aligned rows alone would reward some undesirable changes.

## 4. Implications for the next build

1. Preserve an ordered set of heading roles per column and a separate body mapping. Allow compound columns, optional empty cells, columns that exist only on the form, and explicit spans. Capture the difference between type, gross, tare, quantity and seal. Check role order against grouped native headings and independently inspect body occupancy on distinct families. A grouped heading gives a candidate mapping. It does not establish that the issuer puts a value there.
2. Select a coherent form with compatible column roles and widths before clerking. Width can constrain a proposed mapping. It cannot identify that mapping by itself. Retain the same plan for headings, body, units and continuations. Route a value only where printed evidence and scope permit it. Do not invent a tare, dangerous-goods flag or quantity just to occupy a slot.
3. At actual font and padding, test populated cells, then replan the affected group, line wrapping or continuation. Log original count, cut merges, missing role, exact fit failure, intentional span, forced span, spill, final location and surviving OCR. Reject dangling references and lost or duplicate facts. Validate the entire packet, including space borrowed from neighbors.
4. Replay the same cases across distinct families and multiple geometry draws, with matched shipment, scan and carrier conditions. Compare signature recovery, false placements, page count, genuine equipment splits, accepted yield and field ownership after OCR. Evaluate natural rates in a separately held panel. Keep previously inspected Val and Ext out of fitting. A distinct heading signature is a diagnostic, never a quota for generation.
5. For the donor benchmark preserve grouped headings and original body associations, including blank auxiliary columns. Test if replacing shipment text keeps this association intact. The R34 template arm retained many more real tare and HM arrangements. This is one plausible historical advantage to isolate at low cost before extractor training.

## Scope and reproducibility

This is an offline CPU diagnostic. C and D OCR observations refer to completed training files. Replays use the contemporaneous local Clerk snapshot beginning `1152e01fb453` and renderer `71b765278746` under SHA-256. The Clerk had already changed since the earlier experiment. The replays neither recreate its archived PDFs nor identify the cause of any particular historical screenshot. V8.2 participates only in defining the common validation set. The paired test bypasses topology sampling, later page assignment, final rendering, OCR, rejection and extractor scoring. It estimates a mechanism and its local trade-offs. It cannot support a population failure rate, recovered-label claim or F1 forecast.

Private replay scripts are `archive.py` for the hashed training files, `headers.py` and `headsum.py` for grouped OCR, `bp.py` for matched checkpoints, `pack.py 10` and `summary.py` for packing, `join.py` and `raw.py` for source intervals and sampled cuts, and `width.py` and `remap.py` for interventions. Native OCR alignment uses `scripts.r38_supervision.native` and `frames`. The two sampled arms use `artifacts/flow_v8/stage2_flow_dit` and `stage2_flow_dit_v8_1`. The saved shipment manifest is in `stage3_phase5_r35_1488`. All counts above are aggregates.
