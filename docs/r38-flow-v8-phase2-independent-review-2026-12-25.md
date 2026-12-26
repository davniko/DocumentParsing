# R38 | Flow V8 after the writer upgrade

**Independent review · 25 December 2026 · Phase 1, Phase 2, the completed Phase 2b benchmark and extractor steps 62 and 124**

**Keep the current Flow weights. Phase 2b is strong enough to justify the next controlled extractor experiment after a targeted check of shipment relationships and page references.** The new evidence materially changes the assessment of full-document geometry. It closes most of the gap to the stronger R37 comparator. Transfer to real extraction remains unmeasured on the upgraded data.

[Latest Phase 2b results, controls and diagnosis](r38-flow-v8-phase2-checks-20261225/phase2b.md) · [Earlier trained-system review](r38-flow-v8-trained-system-review-2026-12-25.md) · [Reproduction guide](r38-flow-v8-phase2-checks-20261225/replay.md)

![Coverage measured at the model input across three V8 rounds and R37 Option B](r38-flow-v8-phase2-checks-20261225/progress.svg)

I reproduced both rounds' 20 classifier scores and 40 neighborhood coverage values per round. Phase 2b yielded **157/168** generated packets and **160/168** compiled-cover controls. Both accepted files reproduced byte for byte. On 151 generated shipments that survived both rounds, geometry coverage rose **42 → 86 of 149** real bills. After excluding legal backs from both synthetic measurements it still rose **50 → 74**. Legal backs accounted for 95.7% of the net increase in aggregate tokens. The geometry gain survives that check, while the improvement in reading order largely disappears.

**The remaining problem is where the shipment facts appear and how they are linked.** With two to four detected equipment IDs, a new ID first appears after the cover in 26/35 new generated bills versus 5/27 real. With one ID, this happens in only 1/79 versus 18/71. Eleven accepted A bills put the instruction to consult the schedule only on a later sheet that already contains every ID. On the newest OCR the checks still accept all 37 tested quantity exchanges, 62 seal exchanges and 37 exchanges of identifier types within a party. These are deliberately injected errors. Their natural prevalence is unknown.

The original V8 extractor lost 19.24 composite F1 points to R37 Option B at step 124. About half the difference came from cases where only one system produced valid JSON. Among 36 real bills where both produced JSON, V8 got 62 of 77 placement quantities and 33 of 83 typed party IDs right. Option B got 75 and 55. This makes assignment quality a higher priority than further tuning an isolated realism score.

**Reading guide.** The rest of this report audits the original Phase 2 claims in the supplied walkthrough. The [Phase 2b update](r38-flow-v8-phase2-checks-20261225/phase2b.md) covers the separate run completed during the review. It supersedes earlier open issues where warranted, including the packing-group fix. The morning report records the earlier compiler and training history.

## 1. Which result belongs to which system?

| System | Evidence available | Decision it supports |
|---|---|---|
| Original V8 with 1,488 accepted bills | Two actual Val-60 extractor evaluations | Diagnose why transfer fell short |
| Frozen V8 with revised generator, writer, renderer and checks, arm A | 168 attempts, 273 OCR pages, 160 accepted | Assess what improved and where the input distribution still differs |
| Compiled held-out covers with the same new writer, arm B | Same 168 shipments, 309 OCR pages, 156 accepted | Test whether swapping cover source changes the result |
| Phase 2b generated and compiled covers | Same 168 pairs, 356 and 377 pages, 157 and 160 accepted | Assess transfer readiness of the latest candidate |
| Independent replay here | Two cover sources × two writer versions, plus a size intervention, 1,008 document builds | Isolate effects up to the vector document, before scan, OCR or filtering |
| Proposed Phase 3 and Phase 4 | Compiler probes and a proposed new extractor dataset | No trained V8.1 or upgraded extractor result in this evidence |

The original run was stopped after its second evaluation according to the accompanying remediation plan. Its status file still says `running`. The last trainer event records step 147 of 186 at 11:10:07 UTC. I found only step 62 and 124 predictions and no corresponding active run. There is no final step 186 or Ext-89 score for this run. The two completed checkpoints are sufficient for a matched early comparison. They cannot establish its final plateau.

### What changed after that run

The topology sampler now restricts several repeated roles, checks freight ownership, closes generation after the final token and changes its selection of cargo subtrees. Packet construction changes the learned versus composed mix. Layout postprocessing can absorb outer spacers. Typography, brand fitting, page numbering, overflow scheduling, content and post-OCR checking changed together. Training the two original generators again was unnecessary for these changes. I reran the relevant tests, **102 passed**. The new tests cover useful failure cases, including the previous Times-Bold and pagination issues. The broader probes below exercise different failures.

## 2. What the extractor actually lost

I rescored **360 predictions** against matching validation references in their original order with the production scorer. Each row below represents 60 real bills. "Schema" counts outputs satisfying the structural contract. The composite averages three micro F1 scores. A parseable but schema-invalid output can receive partial credit. An output that fails JSON parsing contributes no predicted facts and its references remain in the denominator.

| Training data | Step | JSON | Schema | Validation loss | Fields | Cargo links | Categories | Composite |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original V8 | 62 | 31 | 9 | .16550 | .45421 | .47536 | .42023 | .44994 |
| R37 Option B | 62 | 38 | 28 | .09912 | .60222 | .71717 | .60930 | .64290 |
| R37 v2 | 62 | 39 | 21 | .10826 | .59429 | .72277 | .62587 | .64764 |
| Original V8 | 124 | 37 | 20 | .16824 | .56494 | .69588 | .53133 | .59738 |
| R37 Option B | 124 | 52 | 35 | .09355 | .76539 | .84685 | .75716 | .78980 |
| R37 v2 | 124 | 54 | 40 | .09321 | .75173 | .81132 | .75636 | .77314 |

**V8 improved by 14.74 F1 points between evaluations. Its deficit to Option B stayed close to 19.2 points.** The slight rise in validation loss merits attention. Two evaluations with sharply improving generated output cannot locate an overfitting point. Fifteen V8 bills started parsing while nine stopped parsing. Only 22 parsed both times. On 10,000 paired document resamples at 124, the 95% percentile interval for V8 minus Option B was −27.75 to −11.69 points, versus −30.95 to −4.55 against v2. These ranges condition on the trained checkpoints and do not capture training-seed or document-family uncertainty.

### Approximately half of the 19.24-point gap comes from bills where only one system parses

* **9.716 points** come from the net difference on the 16 bills only Option B parses and the one only V8 parses. Another seven fail both.
* **9.526 points** come from the 36 bills where both parse. On those bills alone the scores are .7670 and .8954. Subset scores have different denominators. The additive contributions use full-population numerators and denominators.
* An independent check swapping predictions by group, averaging all six possible orders, gives 9.674 and 9.567 points respectively. These are arithmetic decompositions. Neither estimates the benefit of constrained decoding.

Of 23 V8 malformed results at 124, **nine run into a repetitive regime near the 3,600-token allowance**. Retokenizing the saved strings gives 3,598–3,599 tokens with only 4.8–15.8% distinct overlapping 16-token sequences. Their answers require 506–912 tokens. The other 14 end at 366–802 tokens and have at least 86.9% distinct sequences. Option B has five long and three short failures. V2 has two long and four short. A larger allowance alone has little support here.

I tested a narrow repair without consulting answers. Allow exactly one punctuation insertion, deletion or substitution outside strings within three characters of the first parse error, require a unique resulting object and reject duplicate keys. Four more outputs parse, schema validity remains **20/60** and composite moves **.59738 → .60378**. This only tests local punctuation damage. A paired decoding experiment on the same weights could measure how much a grammar helps during generation.

### The six headline content defects explain part of the deficit

Service, payment place, delivery agent, shipped-on-board date, document type and carrier really did suffer. Together they account for **1.324 of the 9.526 points** on shared parseable outputs in the all-60 decomposition. Granting perfect scored facts for all six on every V8 parseable output, with all other alignments frozen, raises .59738 to .6211. Retraining can affect other fields and parsing as well. This calculation puts the direct claim in proportion.

The largest remaining losses include **inventory keys and facts attached to them**. Ten missing goods-to-equipment keys are also missing in the equipment inventory. They account for ten of the 15 missed placement quantities. Nine of those ten keys and 42 of 43 absent typed identifier values are visible within a single OCR region after normalization. An answer can have several scored errors from one missing key. We need to teach selection and ownership alongside legibility.

The gap extends to one-page documents (.53824 versus .82288 on 24) and to 58 bills within the original V8 training maximum input length (.62087 versus .79813). Longer continuations matter but cannot account for this pattern. Applying the repository's shared R34/R35 scoring projection to these same predictions gives .64056 V8, .82807 Option B and .79039 v2. The historical R34v2 result used a different run and decoding conditions. A direct claim of parity needs matched evaluation. [Exact accounting, field counts and challenges](r38-flow-v8-phase2-checks-20261225/fields.md)

## 3. Improvements independently visible in Paddle OCR output

I inspected the saved Paddle observations of rendered synthetic packets. The comparison below distinguishes measurements before filtering from measurements conditional on acceptance.

| Diagnostic | Earlier V8 | Upgraded A | Upgraded B |
|---|---:|---:|---:|
| Requested load mode with matching expression, before new gate | 0/695 | 66/66 | 66/66 |
| Both handover endpoints in a single OCR region | 0/670 | 79/81 | 80/81 |
| Originals total near a matching heading | 837/1,185 | 125/134 | 132/134 |
| Per-container gross visible near the ID, raw | — | 264/264 | 259/264 |
| Per-container volume visible near the ID, raw | — | 165/165 | 165/165 |
| Equipment type near ID, accepted | — | 418/419 | 426/426 |
| Seal near ID, accepted | — | 442/442 | 463/463 |
| Quantity near ID, accepted | — | 410/410 | 416/417 |

An em dash means this table makes no earlier measurement claim. The earlier column uses the archived accepted population. It was never exposed to the new admission check. The new shipment data genuinely reaches the document. I could recover the three remaining handovers by grouping spatial neighbors, keeping every word and coordinate unchanged. Two other rejection flags come from the same notify party in both arms. An importer registration caption inside that block is being interpreted as a change of owner. This is a specific reason to review those rejections.

Some cues remain unnaturally strong. An owner name or alias precedes **34/53** accepted notify IDs in one OCR region in A, **28/48** in B and **0/56** in real evaluation. The report's broader alias statistic counts `REG` in `REGARDING` inside a standard clause. Requiring an actual target value removes many unrelated lines. Different document populations, geography and OCR segmentation matter. These observations support investigating shortcuts without prescribing a target frequency.

### What a perfect gate score leaves open

The benchmark applies the evidence gate to admit examples, then counts how often the admitted examples pass the same gate. On all raw targets and OCR, the evidence function itself flags 5/168 A and 6/168 B. Other checks bring total rejections to eight and twelve. Replaying all steps reproduced the admissions and accepted targets. Below are independent tests starting from accepted originals. Each intervention changes one fact or relationship. Counts show **how often an intentionally wrong case still passes**.

| Intervention | A | B |
|---|---:|---:|
| Change destination handover | 0/77 | 0/73 |
| Change an originals total above one to one | 21/91 | 17/90 |
| Change first significant digit of a uniquely located gross weight in OCR | 150/152 | 146/147 |
| Exchange seal groups between equipment IDs in the answer | 60/60 | 59/59 |
| Exchange unequal quantities within one goods item | 35/35 | 35/35 |
| Exchange types across ID values within one party | 39/39 | 40/40 |

A check that finds both seals somewhere on the page will pass either assignment. The next verification should reconstruct a row or party block from the page first, then compare the associated facts to the target in both directions. The positive controls above argue against blunt rejection of every difficult page. Route unresolved ownership and split OCR to review. Keep contradictions separate from uncertainty and report natural errors on independently inspected originals. [Service, originals and party evidence](r38-flow-v8-phase2-checks-20261225/evidence.md) · [Cargo, units and payments](r38-flow-v8-phase2-checks-20261225/tables.md)

## 4. What the paired benchmark can establish

The original Phase 2 comparison pairs **two upgraded arms**. Both use the same shipments, initial rider requests, legal choices, render options and scan settings. The old V8 and R37 comparators come from archives. The new panel and old V8 share zero shipment seeds. The earlier V8 dataset used 737 learned layouts in 1,488. A contains 144 learned and 24 composed attempts, with 137 learned among 160 accepted. Reweighting the archived population to approximately that mix still gives .9734 cover size AUC and .9926 cover spatial AUC. The mixture alone does little to explain the observed improvement.

The repository validation pool called "Val-91" here is a **layout split**, distinct from the 60 validation and 89 extension bills for extraction. Replaying selection recovered 93 effective covers from 52 isolation groups, including two pages staged as riders. Seventy-five structures appear twice. The largest group supplies 33 requests. The compiled structure retains inferred and proposal geometry. Of 166 cargo plans in B, 37 used default column cuts. Both arms still generate the secondary pages. B is a useful control for substituting a compiled cover under the present writer. It cannot represent everything a human filling a real bill would do.

* 151 pairs pass both arms, nine only A, five only B, three neither. A's yield advantage is four bills. The paired exact test gives p=.424 under independent discordances, an optimistic assumption with repeated forms.
* Of 168 pairs, 79 differ in final style, all differ in recorded aspect ratio, 57 differ in page count. Overflow adds riders in 15 A versus 41 B. Cover replacement also affects secondary geometry.
* All 168 pre-OCR targets agree. After independent alignment **85/151** common survivors have identical canonical answers. Most changed leaves differ in punctuation or case. Ten pairs still differ after ASCII alphanumeric normalization. Some free-text alignment is intentional. Compare on shared source facts as well as final strings.
* In the ungrouped classifier replay, 84–94 of 149 B evaluation rows had the same compiled structure in training folds, 116–128 the same group. This affects the classifier’s ability to demonstrate generalization. It does not show contamination of generator training. With each pair and repeated B group kept in the same fold, **direct A versus B cover spatial AUC is .6201 raw and .6152 on common survivors**. The distributions remain distinguishable.

### A new controlled replay up to the point of rendering

I sampled the 168 scenarios with the frozen checkpoints on CPU and verified their shipment targets and seeds against the original manifest. For each cover source I froze the initial packet, held the extra-rider generator fixed and ran the earlier and current Clerk and renderer, sharing today's lower-level font code. I then repeated the current version after increasing eight size settings by one point. The earlier pair of source files came from the morning snapshot. A single import redirect joined those files. That comparison isolates the writer versions under today's packet inputs. It does not reconstruct the earlier production stack or reproduce the recorded GPU draws pixel for pixel.

| Before OCR, 168 bills per column | A earlier | A current | A +1 pt | B earlier | B current | B +1 pt |
|---|---:|---:|---:|---:|---:|---:|
| Total pages | 249 | 276 | 287 | 275 | 310 | 324 |
| Mean nonempty cover lines | 90.0 | 98.0 | 98.3 | 93.3 | 104.3 | 104.3 |
| Mean characters on cover | 2,636 | 3,416 | 3,425 | 2,711 | 3,662 | 3,673 |
| Mean of per-cover median font, pt | 6.183 | 7.208 | 8.035 | 6.115 | 6.835 | 7.651 |
| One equipment ID absent from cover and present later, of 79 | 0 | 0 | 1 | 12 | 15 | 22 |
| Multiple IDs with at least one first seen later, of 66 | 16 | 43 | 44 | 35 | 53 | 55 |

All 1,008 builds passed their own conservation check. This says what the writers recorded internally. The new writer adds 780 versus 952 cover characters on average. Its mean font gain differs by .305 pt between layouts. **The additional nominal point adds 11 and 14 pages**, with no decreases. Only .827 and .816 pt reach the respective average medians. A font change can alter both what fits and where it goes. This is a reason to compare paired OCR and content before choosing the setting. [Design and statistical checks](r38-flow-v8-phase2-checks-20261225/design.md) · [Ink and visual review](r38-flow-v8-phase2-checks-20261225/renderer.md)

## 5. Realism at the extractor input

I reproduced **20/20 AUCs** to four decimals and **40/40 neighborhood coverage values** to the published one decimal, using the corrected one-based cover mask. These results validate the reported numbers under their own protocol. AUC asks whether a classifier can distinguish the populations. Lower, toward .5, is preferable here. Coverage asks how many real examples have a synthetic neighbor closer than their third nearest other real example under a specified representation. Higher is better. Neither quantity is an F1 prediction.

| Published comparison against Real-149 | Original V8 | A | B | R37 Option B |
|---|---:|---:|---:|---:|
| Cover width and height AUC | .9733 | .7557 | .8009 | .6733 |
| Cover transitions AUC | .9081 | .8162 | .7901 | .6300 |
| Cover spatial AUC, 17 features | .9900 | .8828 | .8879 | .8771 |
| Whole-document spatial AUC, 17 features | .9739 | .9103 | .9060 | .8071 |
| Whole-document audit AUC, 26 features | .9812 | .9372 | .9385 | .8069 |
| Cover joint width and height coverage | 31.5% | 71.1% | 56.4% | 47.7% |
| Cover position coverage | 12.8% | 33.6% | 27.5% | 38.3% |
| Whole-document geometry coverage | 14.8% | 28.2% | 26.2% | 60.4% |
| Whole-document token shape and position coverage | 14.8% | 21.5% | 22.1% | 40.3% |

The 17 features changed from the earlier report. The current cover features have rank 14 after centering. With the earlier definition on identical draws, whole-document AUC is .9371, .8537, .8555 and .7948 in table order. Keep feature definitions fixed when trending scores. The 26-feature screen includes counts computed relative to labels. The .5 reference denotes chance. The published neighborhood calculation uses 15 draws of 149 for each view, with a fixed 300-row subset of each large baseline. A and B have only 160 and 156 candidates. On the exact same 151 surviving scenarios, A covers 42 real document geometries and B 36. **Only 25 are shared.** Similar totals can hide different missing forms.

### A separate test with a common distribution of page and equipment counts

I used all candidate pools and took 300 draws with 113 historical references and 113 disjoint historical controls, plus 113 bills from each comparison population. The nine strata cover 1, 2 and 3+ pages crossed with 0, 1 and 2+ equipment records. Each draw uses the same counts across all populations. The earlier fixed sample of 108 required 12 documents in one stratum where A supplies only two. The revised support and historical reference change the percentages. Compare within each table.

![Comparison of original V8, upgraded Flow, compiled covers and R37 Option B on seven model-input views](r38-flow-v8-phase2-checks-20261225/coverage.svg)

| Median coverage across draws | Historical control | Real-149 pool | R37 v2 | R37 Option B | Original V8 | A | B |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cover joint dimensions | 88.5 | 82.3 | 53.1 | 51.3 | 25.7 | 56.6 | 50.4 |
| Cover height | 88.5 | 87.6 | 75.2 | 76.1 | 28.3 | 55.8 | 47.8 |
| Cover position | 89.4 | 77.9 | 30.1 | 29.6 | 9.3 | 18.6 | 17.7 |
| Cover geometry | 88.5 | 79.6 | 40.7 | 39.8 | 12.4 | 25.7 | 23.0 |
| Cover reading order | 88.5 | 85.0 | 63.7 | 61.9 | 37.2 | 46.0 | 44.2 |
| Cover token shape and position | 88.5 | 81.4 | 28.3 | 26.5 | 8.8 | 17.7 | 17.7 |
| Whole geometry | 88.5 | 79.6 | 46.9 | 46.9 | 13.3 | 29.2 | 27.4 |
| Whole reading order | 88.5 | 82.3 | 54.0 | 55.8 | 42.0 | 47.8 | 52.2 |
| Whole token shape and position | 88.5 | 78.8 | 37.2 | 36.3 | 11.5 | 20.4 | 23.9 |

The fifth to 95th percentiles of **paired draw differences** in document geometry were +8.8 to +23.0 points for A over original V8 and −27.4 to −9.7 for A against Option B. For joint cover dimensions A against Option B spans −7.1 to +16.8. For whole reading order A against original V8 spans −2.7 to +14.2. These are sensitivity ranges under repeated draws from the same data. The strongest evidence is for dimensions improving and a persistent deficit in *where different kinds of text appear*. The comparison does not control every shipment, carrier or family difference. Use historical bills as a reference distribution and keep downstream testing separate.

### A shortcut to a better overlap score

The reported `partial_v_rate` counts consecutive OCR boxes whose vertical overlap is positive but less than half the shorter height. I decomposed the mean cover rate by how much the boxes also overlap horizontally. A pair belongs to the high horizontal overlap group if it shares at least half the narrower width.

| Percent of all cover transitions | Real-149 | Historical 600 | R37 Option B | Original V8 | A | B |
|---|---:|---:|---:|---:|---:|---:|
| Partial vertical overlap, total | 15.16 | 15.74 | 15.13 | 6.89 | 9.03 | 9.62 |
| Horizontally disjoint | 9.16 | 9.14 | 9.61 | 4.60 | 5.76 | 5.58 |
| High horizontal overlap | 5.89 | 6.49 | 5.51 | 2.29 | 3.26 | 4.04 |
| Positive horizontal overlap below half | .11 | .11 | .02 | <.01 | 0 | 0 |

About **43%** of the real-minus-A shortfall comes from pairs with high horizontal overlap. Most such partial overlaps in real bills move downward. Adjacent columns alone are an incomplete explanation. Check adjacent lines, local text leading and detector segmentation alongside cross-column alignment.

I then changed **only the measured heights** by 12% around their original centers, holding every word, position and ordering fixed. This is a sensitivity test on copies of the arrays. The average median cover height moves from .834% to .934% against .933% real. Partial overlap moves from 9.03% to **15.79%** against 15.16% real. Yet the high horizontal overlap component overshoots to **8.29%** against 5.89%, the rest stays at **7.50%** against 9.27%, and the same-line rate is 38.39% against 43.33%. The two headline scores can appear solved while the local arrangements differ. This is neither a font simulation nor a proposed modification of stored OCR. It rules out treating those two scalar summaries as independent proof that the next calibration worked.

## 6. The issue on later pages is how information is distributed

I counted aligned encoder tokens by page and looked for equipment identifiers using the same checksum-valid OCR screen on every population. The denominator here is the number of detected IDs, which differs from the number of requested items in the controlled vector experiment. Later real sheets with an ID are a proxy for equipment sheets. This proxy can include repeats and miss badly read IDs.

| Accepted population | A | B | Real-149 |
|---|---:|---:|---:|
| Median input tokens | 1,346.5 | 1,371.5 | 1,604 |
| Median on one-page bills | 1,062 | 1,118 | 1,027.5 |
| Median on multipage bills | 1,749 | 1,581 | 2,216 |
| Three or more pages | 13/160 | 20/156 | 34/149 |
| Single detected ID first appears later | 1/84 | 14/81 | 18/71 |
| Two to four detected IDs with a new one later | 15/37 | 24/34 | 5/27 |
| Median tokens on a later sheet with an ID | 303.5 | 265 | 634 |
| Median tokens on a later sheet with at least two IDs | 316 | 331.5 | 764 |
| These latter sheets with any OCR center at 40–80% of page height | 14/34 | 23/44 | 27/28 |

The original 1,488 had a 1,083-token median and 217 inputs no longer than their answer. That latter rate falls from 14.6% to 6/160 in A and 4/156 in B. For single-page bills both new arms already exceed the real median. Adding generic text everywhere would push that measurement further away.

In A, legal backs account for 41,498 of 58,713 later-page tokens. A typical legal back has 1,140 tokens. A typical continuation has 239. Only 30 of 61 continuations end above 40% of page height. Another ten skip the middle and resume lower. The cited **74%** middle occupancy is a sampled **R37** comparator. For later real sheets with identifiable equipment the measured figure is 44/49. Among 15 A documents with a full-schedule notice on the cover and the schedule on the rider, 12 riders still miss the middle. Moving the list alone is unlikely to suffice.

Two tests locate leverage here.

1. With the same ample continuation, same identity, same single container, same reservation and no legal back, changing only the real-derived cover changed the page of that ID in **23/79** trials. Fourteen moved onto the cover and nine moved off. The initial cover choices reproduce the observed placement on all 79. This establishes that cover choice matters under this writer. Each cover changes several properties at once.
2. The scenario sampler requests several cross-page patterns that the writer does not directly consume. Of 11 accepted A requests for a rider-only description, ten show a complete description on the cover. Nine of 14 split requests have no rider. None of 12 repeat requests shows the same equipment ID on the cover and continuation. A two-page B example places the instruction to consult the schedule only on that schedule's own sheet. Request, physically feasible plan and realized evidence need separate records.

[Packet controls and individual examples](r38-flow-v8-phase2-checks-20261225/packets.md)

## 7. Remaining defects and the case for Phase 3

### Visible and measurable

* In both arms all **14/14** requested packing groups show internal danger names. The writer expects a different enum vocabulary. Use the existing schema mapping for the printed I, II or III and check the rendered evidence.
* A redundant page heading before an otherwise correct count appears in **36/160 A versus 1/156 B**. A0003 and A0006 visibly show the duplication. The gallery also includes administrative text under cargo headings on A0006 and A0010. The earlier stale long-counter failure did not recur in the raw OCR screen.
* The revised Times-Bold fixture moved from seven pixels outside to 22 inside at 215 dpi. No clear crossing appeared in the 34 gallery images. A separate Helvetica-Bold width sweep found **one of 475** crossing the right wall with the benchmark reporting zero on that fixture. This is a reachable miss under a test width. It cannot be counted as a failure on the archived page.
* All 82 freight-grid requests appeared in each arm. The improved payment handling is encouraging. On 73 grids with an explicit side, a narrow check located all three amounts under the intended heading on 65 A and 30 B. There was no detected amount on the contrary side. Merged headers and narrow cells limit the test. Review the unresolved cases before equating grid presence with faithful payment layout.

### Form generation still has independent limitations

All 144 sampled learned covers in the independent CPU draw met the checked notify and freight ownership requirements. Only 101 matched requested density. Composed covers met 17/24 density requests, including zero of six sparse requests. On 751 earlier composition requests replayed with the revised sampler, 59/170 sparse requests succeeded, all whole trees were distinct, all 1,691 large subtrees matched training and no six-column cargo example appeared. The sampler eventually drops the density constraint. An injected sequence of covers lacking notify exposed a return of the last rejected candidate after 16 attempts. That establishes a reachable branch, with no frequency estimate for normal generation. [Topology, motif reuse and sampling controls](r38-flow-v8-phase2-checks-20261225/topology.md)

The proposed compiler improvement is real. It measures **how faithfully the compiler can encode existing layouts**. It does not measure learned generation quality. In the proposed rounded replay, 73 strict faces become 1,269. Five selected trees violate the current sibling cap. A page-level count of excluded OCR centers can also stay constant while different lines become excluded. At source precision the comparison is as follows.

| Candidate rule on the same 3,299 pages | Mean page IoU | Pages with every side within .003 | Strict faces of 1,595 |
|---|---:|---:|---:|
| Incumbent | .94491 | 375 | 73 |
| Tighter candidates | .98566 | 2,859 | 1,275 |
| Protect syntax and specific line centers | .98514 | 2,843 | 1,263 |
| Also protect specific issued sides and OCR envelopes | .97948 | 2,521 | 990 |

The last row is a feasibility demonstration with stated tolerances. It still leaves substantial improvement without consuming known regressions. Separately, 91 of 450 earlier decomposition failures yield at least one plausible capped geometry, including 63 covers. Their full labels, ownership and splits have yet to be verified. Do not book them as training examples.

The .55 bottom clamp still fails an exact-velocity control on 62 training and 14 validation pages, with zero failures on 3,223 controls. It extends short frames. That direction cannot by itself explain why printed text ends early. Outer spacer absorption also trades alignment against displacement. On tighter targets, enabling it relative to interior snapping reduces mean IoU from .97663 to .96807 and reduces strict pages from 984 to 503. Some containment measures improve. Test generated forms with the same writer and fresh OCR before deciding that this visual preference is beneficial. [Compiler, snap and frame evidence](r38-flow-v8-phase2-checks-20261225/geometry.md)

## 8. Decision from the supplied Phase 2 evidence

The later run completed the paired OCR comparison proposed below. Keep the measurements as controls and follow the [updated decision](r38-flow-v8-phase2-checks-20261225/phase2b.md) for what remains.

**First choice — finish the bounded Phase 2b work and proceed to Phase 4.** Freeze today's arm A as a baseline. Use the following comparisons to select a candidate. Keep the existing learned weights fixed for this decision.

1. **Correct directly reproducible inconsistencies.** Check printed packing groups, duplicate page captions, self-referential pointers and requested versus actual cross-page disclosures. Make exhausted sampling observable. Retain the current positive examples and deliberately altered negatives, separating ambiguous OCR from contradictions. Prioritize equipment inventory, quantity, seal, measurement, typed owner and originals-total checks. Measure additional erroneous rejections as well as detected errors. Review a blinded sample of unchanged survivors to estimate how often defects occur naturally.
2. **Test physical layout and disclosure jointly.** Reuse the paired scenarios, store source keys, and vary spacing and size separately. Include unchanged settings, a smaller size change and the proposed +1 point. First keep page assignments fixed where physically possible, reporting infeasible requests. Then let pagination change. Compare one-ID, two-to-four and larger manifests separately. Measure correct page pointers, substantive later-page tokens, repeated context and row associations. A generic filler paragraph can improve occupancy and still fail this test.
3. **Run OCR on the selected comparisons and check fresh scenarios.** Use paired raw attempts and paired survivors. Report transition components, joint token shape and position, yield by form family, input length by page function and ink checks by font. Keep the real-derived comparison offline. Choose settings based on actual improvements and diagnosed trade-offs. The data do not support a universal AUC threshold, guaranteed .68, or a time estimate for completion.
4. **Run the matched 1,488-bill extractor comparison** once the known inconsistencies and positive/negative controls are accounted for. Freeze sampling, data release, initialization, optimizer, effective batch, steps and decoding. Retain raw generated strings, references and evaluation hashes. Compare Val-60 at 62 and 124, then 186 and Ext-89 under the same policy. Report valid JSON, schema, repetition, component F1, shared parseable accuracy, one-page versus multipage and per-owner/row misses. A separate grammar-constrained decode at the same weights can diagnose format sensitivity. Keep the original decoding comparison intact. For historical extension runs rescore against one reference version, since four v2 extension references changed. A confirmatory run should account for training seed variation.

**Second choice — immediate Phase 4 for information.** This is defensible if the objective is to measure the current improvement quickly and one can afford to repeat the run. It would deliberately include the known writer defects. It would answer a transfer question that additional realism screens cannot.

**Third choice for the immediate decision — retrain Flow first.** The compiler, short-frame and control issues warrant a separate Phase 3 experiment. Preserve the current checkpoint as a control, regenerate comparable form families and hold the writer fixed. Changing both before the next extractor checkpoint would lose the cleanest opportunity to measure this writer upgrade.

Real-149 and the historical population have now informed model development repeatedly. They remain valuable for diagnosis. Claims about new form families or live UAE imports require a separately reserved evaluation. **No result in these rounds establishes that the upgraded dataset recovers the 19-point gap or exceeds R34v2.** The current evidence is sufficient to justify a focused test of that proposition.

