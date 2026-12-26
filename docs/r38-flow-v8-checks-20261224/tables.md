# Table and control audit of the first-principles V8b prototype

[Back to the independent V8 review](../r38-flow-v8-independent-cross-check-2026-12-24.md) · 24 December 2026 · Local methods and aggregate results

All probes were offline CPU reads. I used the snapshot alongside the redesign, the V2 release already used by Run 6, and the original aligned OCR only for aggregate checks. No fitting, changes to releases, or live inference. The abbreviated source names below refer to the three adjacent scratch scripts.

* **Compiler** is `probe_proposals_fidelity_and_trees.py`.
* **Base** is `probe_factorized_guillotine_v8.py`.
* **V8** is `probe_v8_subtree_and_spine.py`.
* **Bridge** is `src/document_ocr/synthesis/flow_v7/render_bridge.py`.

### A deterministic error survives a perfect width predictor

V8 lines 184–200 encode relative widths as centered log ratios. Lines 692–701 decode using softmax **and then** replace each width with `0.06 + (1 − 0.06 K) w`. This moves every nonuniform partition toward equal widths, even for an exact prediction. Base lines 163–172 also discard the original first text inset, drop close starts and truncate after seven. These are separate effects.

I passed true observed starts through the actual encode and decode functions with the actual left/right owner edges unchanged. The table below requires a terminal count, observed starts at every used position, a unique typed owner with both x endpoints observed, and a true freight control for freight. It uses Run 6 training covers only. The first start is an anchor and excluded from cut error. The three-to-seven range is the proposed range.

| Table | Pages and isolation groups | Cuts | Mean absolute shift as % of page width | Shift >1% | Mean widest share before → after |
|---|---:|---:|---:|---:|---:|
| Cargo | 54 in 17 | 201 | 2.95 | 157 | 48.45% → 41.49% |
| Freight | 68 in 4 | 336 | 4.08 | 329 | 36.60% → 29.60% |

No counts or rendered span counts changed in this comparison. Even on the actual 4–6 cargo sampling support the shift was 2.71% (129/173 over 1%). Removing the extra smoothing in this diagnostic reduces mean error to zero at five decimal places. Plain centered log ratios and their inverse agree within 2.23e−16. **64/68** freight pages have a real column below the 6% floor, in a sample dominated by six-column layouts. An unconditional 6% minimum is incompatible with these observations. Keep exact invertibility on valid targets, separate text inset from cut coordinates, and test actual fit with the same minima during encoding and decoding. This finding concerns the codec and does not estimate the trained model's error. See `physical.py` and `physical.json`.

### Title assignment has a real signal and a genuine ambiguity

I compared the index of the only native heading group containing the letters DESCR after stripping non-letters against the static title index in Bridge 178–185 and the widest relative span. This is a transparent lexical check on grouped native observations. Its semantic interpretation remains provisional. I required confirmed positive V2 counts ending at 3–7, all interior starts, and measured left/right edges. The body frame is the primary one because V8 uses the canvas. Results are group-sensitive.

* Among 54 training covers in 17 isolation groups, the fixed title matched 20, and the widest column 53. One group supplied 31. Equal-group accuracy was 65.3% and 94.1% respectively. Using the header frame instead, 18/53 and 52/53 matched. Restricting the header-frame sample to physically drawn interior header or body dividers gave 17/51 and 50/51.
* Only one held-out cover met the complete body-frame test. Both matched it. In a separate weaker check keeping confirmed counts and measured endpoints but using proposal starts, the train comparison was 40/122 vs 116/122, and the held-out comparison was 13/14 vs 12/14. For held-out pages, thirteen had five groups. These data cannot validate a universal widest-column assignment.
* The 54 training covers include 14 three-column layouts with the description in the **first** group. A rule excluding exterior columns cannot handle those. None of the 54 has seven columns. In four columns all three observed descriptions were in the second group. In six columns all 16 were in the third. This supports investigating the reported title bug, with explicit uncertainty on rare layouts.

Changing just the title would put it over the wrong content. Bridge 975–1018 dispatches entered values by span count and fixed indices, with even a hard-coded equipment type at seven. A single ordered plan must bind heading, applicable facts or combinations, body text and fit to each physical column. Use the width association as a prior. Validate that plan and any generated inversions at the printed and OCR levels. See `inside.py` and `inside.json`.

### The control tests ask different questions

V7 `evaluate.py:390–485` pairs inputs, changing controls under common noise, and measures border probabilities. Base lines 1310–1341 group **different pages** by controls and average thresholded border presence. V8 lines 1211–1221 use validation control frequencies and per-sample seeds. The reported +0.359 is on oracle topologies. The two generated arms yield +0.205 and +0.214, below the proposed +0.35 criterion even as unpaired estimates. Keep separate evidence for hard policy compliance, learned conditional response using common random numbers, and observed physical style.

V8 lines 1025–1036 constrain cargo counts to 4–6 and freight to 3–6 or zero. Lines 1055–1074 forbid the charge role on a negative request and encourage it on a positive request. Lines 814–846 tie the track and first eligible charge region to that request. The compositional arm selects separate footer banks and clamps counts (931–934, 947–951, 993–994). Zero freight columns on false is an enforceable contract. That statistic does not establish a learned change. Distinguish no freight grid from a valid ungridded charge/payment panel. The recorded oracle topology already has charge regions on two thirds of freight-negative pages.

V8 lines 818–825 force all header dividers, force cargo body dividers on full-ruled forms and suppress them on semi-ruled forms, and force both for freight. On positive Run 6 training covers, comparing only observed interior decisions, those policies disagree on 83/320 full-style cargo body positions in five groups, and 7/7 semi-style cargo header positions in three groups. The latter also disagrees on 4/4 held-out positions in one group. Freight header agreement was 824/824, with 8/483 body exceptions. Do not equate style with every local rule. Keep geometry, header and body strokes separately supervised.

V8 296–320, 775, 798–811 implement two styles. The borderless option in the proposed input diagram is absent. Caption placement, line counts, orientation and height are assigned by defaults. Chrome loss uses every leaf at 650–652 and the compiler obtains chrome from proposals at 375, 423. Those outputs are distinct from the masked border head. The prototype is cover-only. Rider inheritance, body continuity, overlays and borderless printing require separate evidence.

### Reproducing exactly which inputs the proof used

`ids.py` reproduces the compiler indexing predicates. Compiler lines 301–340 look up `page_index` from the proposal against the release. The former is a logical ordinal. The physical page is `source_page_index`, consistent with `scripts/r38_refine/observations.py:211–213`. With identical lane, split and cover predicates there are 1,924 physical-key joins, 1,820 logical-key joins and 104 missing keys. Ten selected records have a mismatched physical page, one of which reaches the training trees.

`links.py` re-executes only compilation and the secondary matching code in memory with added source and region identifiers. It checks full equality to all 1,449 serialized trees and equality to every published aggregate under `v2_border_match`. The match is reproducible. The word “certified” needs qualification.

* V8 lines 95–166 search by isolation group prefix, then maximum overlap over up to eight boxes and separate per-region IoU. Of 1,363 matched trees, **180 use another source page** (175 training, five held out). No cross-split claim follows. Of 56,771 attached sides, 2,105 come from a different page and 2,017 lack direct same-page region-side support. When direct evidence exists, I found zero explicit contradictory booleans. Conversely, 6,916 directly supported sides of retained regions are missed when partial boxes also count. Under the complete-box condition in the page identity check, 4,312 are missed. Four training cargo and four freight arrays are changed through another page. Preserve exact physical page, region ID and raster binding internally. De-identify only after joining all evidence.
* The 1,371 train trees have direct V2 style support on 675 and freight support on 691. Of 215 semi-ruled training inputs, 18 have direct confirmation. Of 78 held-out trees, 36 have style support and 44 freight support. V8 rematching changes one held-out style. There are zero disagreements for directly witnessed controls. Weak labels and removed unknown controls should be identified separately.
* 139/536 training and 24/36 held-out tree records with a negative freight flag have a charge region. Some regions are proposals. Counts based on proposals may be useful for diagnostics, while conflicts require a separate inventory. A physical panel must be admissible independently of whether it contains a monetary grid.
* Training provides 1,212 active cargo and 638 active freight width arrays with at least two normalized starts. Respectively 117 and 85 have matching V2 terminal counts. Only 54 and 68 have the same count and every interior x observable in V2. Observability alone does not establish value equality. Nine cargo and one freight count undershoot even the visible lower bound. Counts for active training cargo include 356 three-column instances excluded by the present sampler. The obvious next measurements separate terminal counts, censored lower bounds, interval constraints, missing counts and contradictions. Rechecking unresolved cases can then target actual gaps.

The narrower policy “widest interior” scores 40/54 when interpreted as excluding the two outer columns. It misses every observed three-column description in the sample. The 53/54 figure includes outer columns.

`active.py` cross-checks the source of the one surviving initial mismatch. It is the second logical page of a known-form training bill in the same isolation group. This is page misassignment within training, with no evidence of protected leakage. It also checks the surviving records against exact control/region masks.

* **32 training covers and six held-out covers** have direct V2 support for both a negative freight-table control and a charge-region role. Forbidding this combination excludes genuine supported cases. Independently active semi-ruled and freight-positive controls coincide on only one training cover and two held-out covers.
* Of 40,808 training leaves, 15,679 have a directly supported chrome kind and all those agree with the proposal. Others remain unverified. On 12,041 directly supported placements, V8's role-based placement assignment disagrees 912 times. The analogous count is 56 of 648 held out. The renderer at Bridge 871–890 handles absent, beside and above captions differently. Placement disagreement is an instruction discrepancy, with no automatic claim that all such discrepancies change rendered pixels.

All scripts emit aggregate counts under the supplied scratch directory only. `physical.py` and `inside.py` use the earlier authenticated Run 6 split replay via `/tmp/r38deep/tables/counter.py` and `/tmp/v7_second_audit/table/parts.py`. `links.py` asserts full compiler output and secondary matcher equality before computing discrepancies. A rerun requires the same versions of the scratch scripts and the repository. No production changes were made.
