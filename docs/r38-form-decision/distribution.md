# How far do the forms move at each step?

28 December 2026 · [Distances and sensitivity](distance.json) · [Head tests](heads.md) · [Original geometric interventions](../r38-layer1-qualification/geom.md) · [Short-rule observations](marks.json)

## Decision

**Keep the partition representation for the common upper and cargo fields.** In this test most of the new discrepancy starts when sampling geometry, even with real structure supplied. The postprocessor recovers some of it. The freely generated panels have further changes in mix and unusual arrangements. A direct replacement of the tree codec, unconditional diversity increase or switch to Local would each miss part of the issue. This conclusion concerns seven common roles on representable, retained pages. It says little about missing forms, semantically ambiguous cells or displaced marginal marks.

## Matched comparison

I required exactly one each of shipper, consignee, notify, loading port, discharge port, cargo header and cargo body. I used the original normalized left, top, right and bottom coordinates for each, in that order. The source observation is the retained region, subject to reconstruction errors. I also checked the granted subset. The projected target comes directly from the packed tensor with node-to-leaf order checked against the canonical tree. I generated six new Flow draws per validation tree and applied the same [physical horizontal and vertical correction](../../src/document_ocr/synthesis/flow_v8/physical_form.py) with a prior fitted to training. This measures location and span. It does not assess neighboring dividers or captions.

| Population | Pages with all seven | Distinct source groups or synthetic profiles |
|---|---:|---:|
| Stage C training | 1,417 / 1,564 | 271 |
| Stage C validation | 87 / 94 | 49 |
| Current | 100 / 100 | 98 |
| Depth | 100 / 100 | 98 |
| Local | 99 / 100 requested | 97 |
| Step 1 v5 | 48 / 48 | 48 |

For 400 repeated comparisons, NumPy seed 20261228, I chose five queries and five other candidates in **each** of four strata, full or semi-ruled crossed with requested grid present or absent. Each validation group supplies at most one page per comparison and the query and candidate groups are disjoint. Real training candidates come from groups disjoint from validation. Synthetic draws use at most one instance per profile per trial. Borderless forms have insufficient common support and are excluded. Controls are the resolved source labels or the synthetic request. These are not verified measurements of every printed edge. Free candidates are drawn separately in each arm, without paired request matching. The same candidate identities and same randomly chosen one of six draws are used for geometry interventions on each supplied tree.

I took the mean absolute difference over 28 coordinates for every query-candidate pair. For each query I recorded the smallest distance, averaged over 20 queries, then took the median over repeats. Reverse interchanges the sets. Within additionally requires the nearest neighbor to have matching controls. Spread averages the individual coordinate standard deviations of the 20 candidates. All figures below are **percentage points of page extent**, lower distances being closer. X and Y each find their own neighbors. These set comparisons are inspired by the separation of fidelity and coverage in [Naeem et al., ICML 2020](https://proceedings.mlr.press/v119/naeem20a.html). I used the custom distance defined above.

| Candidate set | Real → candidate | Candidate → real | Within | X only | Y only | Spread |
|---|---:|---:|---:|---:|---:|---:|
| Other validation observations | 2.95 | 2.94 | 3.84 | 2.93 | 1.70 | 5.42 |
| Same other observations projected to partition | 2.97 | 2.95 | 3.85 | 2.94 | 1.69 | 5.44 |
| Their exact trees, v8.3 raw | 3.33 | 3.59 | 4.26 | 3.40 | 1.83 | 6.11 |
| Their exact trees, v8.3 corrected | 3.23 | 3.50 | 4.19 | 3.21 | 1.83 | 6.04 |
| Their exact trees, Local raw | 3.30 | 3.62 | 4.22 | 3.36 | 1.81 | 6.19 |
| Their exact trees, Local corrected | 3.21 | 3.54 | 4.14 | 3.19 | 1.80 | 6.11 |
| Independent training sources | 2.84 | 3.11 | 3.75 | 2.80 | 1.67 | 6.06 |
| Current | 3.30 | 4.01 | 4.41 | 3.33 | 1.93 | 6.78 |
| Depth | 3.24 | 3.81 | 4.32 | 3.23 | 1.96 | 6.71 |
| Local | 3.24 | 3.59 | 4.39 | 3.22 | 1.87 | 6.31 |
| Step 1 v5 | 3.28 | 3.84 | 4.38 | 3.31 | 1.82 | 6.68 |

The variation across these subsamples matters. For the forward distance difference from the real reference, the 10th to 90th percentiles are −.009 to .032 points for projecting the source, .153 to .599 for v8.3 raw, .070 to .505 for corrected v8.3 and .046 to .475 for corrected Local. Current spans .083 to .679, Depth −.052 to .640 and free Local −.036 to .626. These **sensitivity ranges** describe subsample variation only. The same pages recur. Real training can beat the validation reference in one direction. Separate populations also differ in family concentration. Do not rank close candidates from the second decimal or treat the free-versus-supplied difference as a causal topology effect.

## Which positions move?

First two columns measure paired mean displacement in the source-to-partition projection. The last column compares sampled coordinates to the exact target in their own tree. Units are percentage points as above. Different valid draws need not reproduce the exemplar.

| Role | All 87 | Granted role and all four sides | Mean absolute difference, corrected v8.3 vs target |
|---|---:|---:|---:|
| Shipper | .177 | .173 (50) | 2.75 |
| Consignee | .148 | .151 (52) | 3.10 |
| Notify | .126 | .132 (52) | 3.49 |
| Loading port | .058 | .038 (51) | 5.15 |
| Discharge port | .072 | .056 (42) | 4.20 |
| Cargo heading | .076 | .048 (22) | 3.45 |
| Cargo body | .089 | .056 (22) | 3.90 |

On separately chosen nearest neighbors the port pair alone moves from 3.48 in real validation and 3.22 in training to 3.90 in Current and 3.80 on corrected v8.3 supplied trees. The party triple moves from 1.42 to 1.74 and 1.66. Cargo moves from 2.25 to 2.32 and 2.35. Preserving cargo placement while repairing route and party relationships is a useful explicit constraint. The [earlier split swaps](../r38-layer1-qualification/geom.md) isolate different degrees of freedom by direction. A wholesale compression of boxes risks worsening the common cargo field.

**Next controlled comparison.** Freeze the corrected topology and edition request list. Fit relationships on development train only. Test a shared layout family variable that conveys route pattern, party span, frame, stock and ruled sections before splitting. Hold real topology fixed first. Examine distributions of relative party widths, route nesting, port stack order, actual text-bearing widths and the tails of these distances. Cross with generated trees, then with the corresponding paper and printer. Distinguish an improvement in the conditional experiment from selection of easier generated requests. Compare physical failures, declared capacity, distinct families and out-of-support requests throughout. A model change earns promotion only if the emitted result improves over its paired control without worsening diversity or fit. If supplying the correct relationships has no effect, adding more such labels is unjustified.

## Two public counterexamples and a test of their local relevance

I checked the pages visually using PDFium. These are external design examples only. Neither has a role in estimating frequencies, establishing reuse rights or scoring a release. I used no shipment entries, no reference artwork for generation and no external submission. They are marked specimens and historical designs. They are excluded from the final unseen test.

* [Consorcio Naviero Peruano sample hosted by Hapag-Lloyd, page 2](https://www.hapag-lloyd.com/content/dam/website/downloads/pdf/15269_Formular_BillofLading_Consorcio_Naviero_Peruano.pdf#page=2). A centered instrument and small issuer line, open sides with short marks, a long central separator, separate adjacent vessel and voyage prompts, stacked ports and a detailed lower charge grid coexist. The notify instruction includes responsibility language. Terms are the first PDF page. File order alone is a poor label for page function.
* [Salamis Lines specimen, page 1](https://www.salamisshipping.com/images/media/assetfile/Shipping/Shipping/Bill%20of%20Lading.PDF#page=1). The upper party fields have horizontal rules, the issuer block is distinct from the main title, the captions are colored, the route runs in pairs, and the large lower freight panel is undivided. The lower region has useful vertical sides. The print shows why the layout needs local rule choices and why a commercial panel need not promise tabular entry.

**Falsification test for short marks.** I rasterized each public example at 200 dpi, then ran the same measurement on all Stage C front rasters (verified source hashes and deskew) and both clean synthetic panels. On a 1,600 square intensity grid use all three party roles where there are exactly three such boxes in total. Require a horizontal start within seven pixels extending over 80% of the next 80 pixels or the available shorter width. Within ten pixels of the left edge, require a dark vertical run over at least 90% of pixels 2–17 along that side with strong initial contact, <10% ink on that line from 29 to 56 and limited ink in the surrounding strip. Exclude cells under 65 pixels deep. Repeat at the bottom of the same fields, reversing direction, and with an 11-pixel run and two thresholds. The synthetic and real images differ in text occupancy, acquisition and resolution. A candidate is a cue for inspection. Absence of the cue cannot prove an undivided edge.

At intensity below 200 and 16 pixels the test finds all three upper marks on the first public sample, none on the second. It finds at least two upper marks on 6/1,553 training fronts from five groups, 1/94 validation fronts, 0/100 Current and 0/48 Step 1. No bottom controls have two. At 160, three training groups still qualify. In [the aggregate](marks.json) each array gives counts for one, two, three and distinct groups with at least two. This supports preserving partial segments, and putting this convention in challenge tests. It is far too weak to justify an across-the-board change or an extra model dedicated to short marks.

Local methods are `bridge.py`, `dist.py` and `ticks.py` under the private run folder. The JSON distribution arrays store median, tenth and ninetieth percentiles, in fractional units. No changes were made to weights, data or production behavior.

## Does greater variety mean copying less, or moving away from plausible forms?

I also dropped **all role names** and matched every non-spacer rectangle on a front to at most one rectangle on another. Maximize the sum of IoUs using linear assignment, then divide by the larger number of rectangles, so unmatched items score zero. Self-comparisons all recovered one. The closest of 1,564 training fronts gives this score for every evaluation output. [All-cell results](matching.json) include the two generation modes separately, the nearest other group in each panel and a check requiring style, grid and actual count band agreement.

| Query | Median similarity to best training page | Maximum | Median with controls held | Controls supported |
|---|---:|---:|---:|---:|
| Other real families | .430 | .762 | .412 | 92/94 |
| Current | .402 | .756 | .387 | 97/100 |
| Depth | .378 | .605 | .353 | 97/100 |
| Local | .397 | .647 | .368 | 96/99 |
| Step 1 v5 | .385 | .641 | .363 | 47/48 |

These results show no exact full-layout replay in these panels. They cannot exclude memorized fragments, similar wording or sensitive data. The widest difference in the upper tail is that Depth seldom comes as close to a real training page as independent real forms can. That can be desirable novelty or implausible combinations.

To control for different common prompts I held the eligible training set fixed within each observed style × freight × count band, averaged within group, then equally across groups and strata. I repeated with the source projected into the tree and with the raw Flow boxes, averaging over six draws on each validation tree. Require at least three groups on every arm. Five strata remain. The [matched data](matched.json) store group count and mean by condition, with density coded 0 for ≤22, 1 for 23–32 and 2 for ≥33.

| Equal-weight similarity | Real | Projected | Real tree v8.3 | Real tree Local | Current | Depth | Local | Step 1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Five common strata | .418 | .418 | .347 | .366 | .393 | .393 | .407 | .370 |
| Three strata with ≥5 groups in every arm | .419 | .418 | .361 | .374 | .411 | .400 | .429 | .374 |

Again the geometry change survives controls and projection alone explains little. Local is worth retaining for the placement comparison. Ranking complete arms is unstable to the support rule. Raw supplied-tree and selected free results have different selection mechanisms. Chasing the nearest training example would reward copying. Require plausible ranges at *both* tails, novel combinations and function-level tests. The one-to-one diagnostic is implemented privately in `matching.py` and `matched2.py`.
