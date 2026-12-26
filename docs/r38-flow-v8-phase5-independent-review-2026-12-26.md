# R38 Flow V8 Phase 5 and V8.1 independent review

26 December 2026 · [Engineering report reviewed](file:///C:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/flow_v8_phase5_and_stage3_report.md) · [Earlier Phase 4 review](r38-flow-v8-phase4-independent-review-2026-12-25.md) · [Evidence, checksums and replay](r38-flow-v8-phase5-checks-20261226/replay.md)

## Decision

**Keep the Phase 5 system as the extraction baseline. Keep the V8.1 compiler and topology improvements as candidates. Test the Clerk and decoding on the existing shipment pool before committing to a V8.1-only expansion.** I would decline both the proposed blanket legal-page cap and the claim that training longer is the established remedy.

The system can now teach a capability missing in Phase 4. On six real bills with equipment divided across pages, C recovered 57 of 59 allocation quantities, up from 19. That is the most encouraging result. The next limitation is also quite specific. C and D can identify every container, associate every row with the correct quantity, and still report a row quantity as the shipment total. In training, the Clerk almost always prints the total early. On real bills it often comes after the rows. I changed the order of the evidence for the same bills, kept the text and boxes fixed and measured a large change in the probability of the right answer.

A separate problem is the reliability of the generated JSON. The supplied report is right that decoding failures cost many points. The diagnosis of a missing final brace and excess legal text does not survive direct checks. Neither does the assertion that the V8.1 extractor is already the better model underneath. There are valuable upstream improvements, some genuinely better predictions and a large unresolved gap on ordinary one-container bills.

## 1. Where we are on real extraction

Each experiment below used 1,488 training bills under the same general R35 recipe. Scores are production composite F1, the mean of micro field, category and cargo relation F1. The table uses current references, includes malformed answers and follows each run's selected checkpoint.

| System | Step | Val 60 | Ext 89 | Ext parses | Ext passes schema |
|---|---:|---:|---:|---:|---:|
| Original V8 | 124 | .5974 | unavailable | — | — |
| Phase 4, V8.0 | 124 | .6960 | .6160 | 64 | 31 |
| **C, V8.0 with Phase 5** | 186 | **.7822** | **.7167** | **71** | **38** |
| D, V8.1 with Phase 5 | 186 | .6890 | .6984 | 64 | 27 |
| R37 Option B | 186 | .7926 | .8056 | 77 | 41 |
| R37 v2 | 186 | .8357 | .7688 | 68 | 37 |

I verified the training hashes, replayed scoring, compared all 48 evaluation Arrow shards across six runs and reconstructed the actual model inputs for all 2,976 C/D and 149 real cases. The older v2 score of .7693 uses four previous Ext references. No corresponding input differences were found. The panels have informed repeated development, so the results measure these particular real bills. There is no comparable R34v2 result in this experiment and no independent estimate of performance on live UAE imports.

* **C over Phase 4** gains 8.62 points on Val and 10.07 on Ext. Paired 95% resampling intervals are −0.49 to +18.98 and +1.55 to +19.60. The Ext result also improves when scored token by token with correct answer prefixes. The combination of changes has credible value.
* **D against C** loses 9.32 on Val (−18.03 to −1.87) and 1.83 on Ext (−9.45 to +5.14). D trails on Val and the external ordering is uncertain. Only one training seed was observed. Resampling measures sensitivity to the bills, without capturing retraining variability.
* **Against Option B** C comes within 1.04 points on Val but trails by 8.89 on Ext (−14.22 to −4.24). D trails by 10.72 on Ext (−18.29 to −4.45). On the 69 named Ext bills whose normalized carrier name never occurs in B training, B still scores .8026, C .6821 and D .6187. Name overlap cannot establish template reuse or explain away the external deficit.

[Full scores, resampling, validity intersections and score contributions](r38-flow-v8-phase5-checks-20261226/score.md)

### How much did the biggest improvement generalize?

Multiple-container bills contribute 8.55 of the 8.62 gained Val points and 8.52 of the 10.07 Ext points under a symmetric decomposition of the micro counts. On the six genuine Ext splits, C's cargo F1 rose from .5119 to .9744. Those six alone contribute 9.92 of the 12.69 Ext **cargo** points gained. Four of the six parse in both runs and improved as well. This lines up with a genuine data change. Across 542 matched Phase 4/C training cases with the same inventory and quantities, 230 acquired a true split. The cover and continuation now each supply information missing on the other.

**One-container bills are now the largest obvious underperforming population.** They make up 46/89 Ext cases. C scores .6331, D .6333, B .7878. The C deficit also appears on 29 Val cases (11.76 points). Among 26 Ext singletons that all three parse, all three get 24 equipment IDs right. C and D disagree between document and row quantities on six of 25 applicable bills each, B on one. Performance on a single equipment row deserves equal status with the impressive multi-page demonstrations.

[Cargo exposure, list omissions, per-bill examples and sum correction experiment](r38-flow-v8-phase5-checks-20261226/cargo.md)

### Why the 53 shared successes give a different impression

The reported +2.28 points for D is correct **among the 53 Ext documents where both C and D emit parseable JSON**. The paired interval is −2.91 to +7.79. Three long bills with 11, 19 and 14 containers contribute +3.43 points. C omitted all size and type keys there and D supplied them throughout. They got identical cargo counts on each bill. Among the remaining 50 common parses C leads .8262 to .8115. This removal is an influence check, never a new headline score. D's strength on equipment attributes is useful, but it extends to false positives on a bill where those attributes are absent.

The other comparisons change eligibility by model. The 51-case intersection requires valid C/D/B, leaving seven v2 failures in the comparison. On 44 common parses with v2 included, D .8594 trails B .8857 and v2 .8864. The 33-case Val comparison against B includes five invalid B answers. When all three parse, B .8984 leads C .8682 and D .8619. Filtering on outputs changes the question. On the full panel, D loses mostly through parse failures, with additional extraction differences even where both parse.

## 2. What the engineering work achieved

| Layer | Verified progress | Remaining limitation |
|---|---|---|
| Source compiler | 3,299 → 3,390 pages, retaining prior splits. Strict covers 73 → 1,176. Mean reference fit .9811. | 1,066 of 1,103 additional strict covers are improved encodings of existing pages. The fit score describes how well known boxes survive compilation. |
| Topology model | On the same 169 original validation labels, new weights improve loss .9734 → .9530. On the new 175-page set, 1.1601 → .9445. | The 199/200 unseen whole arrangements were accepted samples after constraints. 42.5% reuse at least one five-leaf or larger motif. This is compatible with useful new combinations. |
| Compositional generator | Restores six-column proposals. Reconstructed 20 of 204 accepted D compositional requests with six columns. | Five six-column source entries. One retained sparse request became medium. A proposal can become a full-width text block when populated. |
| Geometry model | Old snap failures reproduced as fixed. The bottom derivative works on 61/62 short train frames and 14/14 short validation frames. | Mean coordinate error grew .04617 → .05007 on 91 matched real covers under observed structures. One .047-height frame still hits the .05 floor. |
| Writer and OCR | True splits, more inline carrier signatures, fewer service-label giveaways, improved caption casing and less repeated text. | The rendered evidence still favors fixed orders and labels. Approved scenarios can silently lose intended variations. |
| Evidence checks | The reported Phase 4 mutation results reproduce. Role swaps and payment headings now have meaningful checks. | Total versus line item, net versus gross, owner-specific IDs and absence of an answer require stronger tests. |

For the geometry comparison I crossed both saved weight sets with both versions of the observed structure. The same 91 source covers across 52 isolation groups were used, with three paired draws. The native comparison's MAE increase was .00390 (group interval +.00162 to +.00624). With the new structure fixed, new weights improve MAE by .00087 with an interval spanning zero. A sampled structure can have multiple credible realizations. This test establishes no clear geometric win and cannot tell us whether geometry caused any extraction loss. The archived V8.1 gate also lacks the earlier optional digital and photocopy OCR recovery panels. The downstream KIE documents *did* go through OCR.

[Compiler, group isolation, topology, crossed geometry and limits of each gate](r38-flow-v8-phase5-checks-20261226/geometry.md) · [Run identity, sampling and costs](r38-flow-v8-phase5-checks-20261226/pairing.md)

### What the extractor actually sees

C and D have identical enriched facts and render options at all 1,720 base addresses. In 230 the equipment disclosure mode changes, in 345 the overflow rider count changes, and in 331 the final page count changes. After acceptance there are 1,349 common bills, with identical final labels on 829. The 520 differences are string changes during OCR alignment, with no added or removed fields. Replaying all 99 common cases with differences surviving alphanumeric normalization reproduced each answer. This compares two complete pipelines. It leaves the separate effect of the geometry weights unidentified.

In repeated equal-size draws matched on page and equipment count, encoder geometry coverage went from 47.7% in Phase 4 to 54.4% in both C and D, versus 61.1% for B. Coverage combining token shape and placement went from 24.8% to 31.5% C, 28.9% D and 44.3% B. On covers, uppercase among alphabetic tokens beginning OCR regions changed from 85.6% to 58.8% C and 59.8% D, close to the observed 57.9%. These are diagnostic distances on the actual inputs. They do not predict a particular F1.

[Spatial replay, real-neighborhood definitions, page content and OCR alignment](r38-flow-v8-phase5-checks-20261226/realism.md)

## 3. What is still going wrong

### The total is almost always available too early in training

The [Clerk](../src/document_ocr/synthesis/flow_v8/clerk.py) builds a narrative with the totals before queuing equipment rows, then can repeat totals after a spill. A late repetition is very different from requiring the extractor to find the answer at the end. See lines 3674, 3765–3846, 5184–5208 and 5459–5465.

| Numeric or text evidence in native OCR | C | D | Option B | Real Val + Ext |
|---|---:|---:|---:|---:|
| Package amount before first equipment ID, compatible multi-container totals | 490/491 | 493/495 | 258/454 | 17/39 |
| Gross amount before first ID, multi-container | 573/573 | 572/572 | 297/563 | 24/50 |
| Net value in same OCR region as literal NET WEIGHT | 398/398 | 396/396 | 128/399 | 12/43 |
| Substantive mark found only after the cover | 0/1,815 | 0/1,801 | 150/1,889 | 43/179 |

A numeric match can be coincidental. I therefore looked for independent evidence.

1. **Actual mistakes.** Of 14 applicable multi-container bills in the shared Ext panel, C missed eight shipment package totals, D seven and B one. Every C and D miss had the right inventory ID set and the complete correct multiset of equipment-to-quantity pairs. Both models gave a row amount as the total on Ext ordinals 6 and 66. On ordinal 69 both reported the equipment count. The correct numeric totals are present in OCR.
2. **Intervention.** On real bills with one numeric witness I moved that region immediately before or after the equipment IDs, with identical text and boxes. With correct answer prefixes, C and D assigned higher probability to the correct package amount in the early position on **13/13** bills each. For gross weight the counts were 17/18 and 18/18. D ranked every gross-value token first in 13 early versions and only two late versions. Repeating the test outside the row bands preserved the direction. Option B was also sensitive, but had stronger late results.
3. **Unedited control.** On seven naturally late package cases C ranked the full value first on zero, D on one, B on five. These are small targeted samples. The intervention changes the sequence context and derived movement features. It establishes sensitivity. It cannot say how many points new training data will recover.

A sum-based patch would be unsafe. For example, blind replacement breaks four previously correct D Ext lists. Even requiring OCR support for the sum breaks one. The latter raises package F1 from .5658 to .6447 but moves composite only from .69840 to .69881. A field can matter commercially while contributing little to the aggregate. Vary how amounts are disclosed and validate their units, scope and packing level at generation time.

[Full teacher-forced probes and row controls](r38-flow-v8-phase5-checks-20261226/model.md) · [Unmodified predictions and arithmetic controls](r38-flow-v8-phase5-checks-20261226/cargo.md)

### Confirmed gaps in writing and supervision

**Marks.** Inspect the same accepted synthetic shipment in [C](../artifacts/flow_v8/stage3_phase5_r35_1488/gallery/fv8_950001_00000_p0_digital.png) and [D](../artifacts/flow_v8/stage3_v8_1_r35_1488/gallery/fv8_950001_00000_p0_digital.png). Both have the same final answer. C writes marks in a column. D has six headers but joins seven marks across two OCR regions using slashes. Across D, 320 marks with no isolated occurrence share a slash-separated region with another mark. Neither real panel showed such a case under that test. The sampler requested marks on a rider in 128 substantive bills per arm. The inspected Flow Clerk never consumes that option. Repair the relationship between the layout, available width, grouped entries and page assignment, including when a single row cannot fit.

**Descriptions.** A real supervision inconsistency exists. The scenario sampler sometimes omits the answer, linguistic enrichment still supplies description lines, and the Clerk prints them. In ten accepted cases per arm a complete generated description is detectable in single-page spatial OCR with no corresponding target. Some cases are shared. Fix the source disclosure decision and check in both directions. Beyond these cases, the entire net shared Ext description deficit is concentrated on standalone OCR descriptions (C 12/22, D 15/22, B 21/22). Four of D's seven errors there extend the complete right answer with digits. The source report compares different prefix lengths and denominators for its 81.6% versus 80.8% realism claim.

**Party IDs.** Exporter country and code were requested in 310 C and 312 D training cases. Neither corpus contains the corresponding exporter-country heading. Option B has 303 and the real panels have 57/149. On parseable Ext answers C supplied 13 wrong shipper IDs matching a country or code in a relevant OCR region, D eight and B zero. D invented an invalid exporter-country registration type across 17 Val/Ext answers. Correctly choosing when to omit an ID is a training task. Simply forcing the nearest allowed enum raises D Ext schema passes from 27 to 34 and F1 only from .69840 to .69847.

**Evidence gate.** The original controls improve greatly. Independent challenges show that the final checks admit 567/567 C and 570/570 D substitutions of an existing placement amount for the document package amount and 383/396 C and 385/394 D same-unit gross/net exchanges. These are manufactured errors. They establish a blind spot, without implying that the corresponding accepted originals are wrong. A narrower check for decimal-comma boundaries and equipment-height aliases retained all 2,976 untouched examples and caught all 1,466 tested gross and 752 height changes. This was an in-memory test, with no production changes. The gate can also reject legitimate equipment spellings.

The four highlighted field families in the engineering report are worthwhile. On the shared Ext documents they account for 59 of 182 C and 79 of 157 D excess aligned field errors relative to B. Those counts cannot establish a majority of the composite gap. Include description stopping, complete equipment lists and decoding reliability in the decision.

[Marks and descriptions](r38-flow-v8-phase5-checks-20261226/samples.md) · [Party, carrier and service controls](r38-flow-v8-phase5-checks-20261226/fields.md) · [Evidence-gate replay and challenges](r38-flow-v8-phase5-checks-20261226/gates.md)

## 4. Why I would change the proposed training and legal-page plan

**Appending a brace fixes none of the six records semantically.** The target is a direct object without a `documentPatch` wrapper. In all six Val cases adding the brace at the end leaves transport and goods nested under parties. All six fail schema and earn zero cargo credit. D's Val composite actually falls from .68899 to .68525. Of 19 short invalid Val outputs, only seven admit a parse by one edit of a structural character. More permissive schema-guided reassignment of closers lifts D to .7376 on Val and .7060 on Ext. The same test gives C .8033 and .7214. Live constrained generation could do better or worse by changing later decisions. It merits a fair trial for both.

**The 13 D Ext outputs at the generation limit are repetition failures.** All repeat a 16-token span at least 58 times. Eleven omit the goods section. The median input has 1,807 tokens, the maximum 6,802, four have just one page, and zero of the ten Ext bills above D's training p95 hit this limit. No Ext answer needs more than 2,143 tokens before EOS. Extending an already 3,600-token output allowance has little support.

**The proposed 6.3k/7.5k training cap is based on Option B.** The real Ext p95/p99 are approximately 9.9k/15.9k, Val 3.3k/4.2k. On 22 Ext bills removing 26 dense legal sheets cuts median input from 7,541 to 1,418 with no clear next-token benefit for C, D or B. Under matched page and container counts, D averages 1,055 terms tokens versus about 1,024 real. Its remaining text averages 1,213 versus 1,660 real. The most actionable discrepancy is comparatively sparse shipment content. A training effect from long terms still needs a controlled training comparison. The production per-page clipping of 24 D legal pages is a separate issue.

**The saved models continued fitting synthetic examples.** I replayed eight checkpoints and matched all 12 available validation and test loss records within 0.000001. D had lower Val loss at all three checkpoints. On Ext C and D end at .12550 and .12553. Both have lower loss at step 124 on this measure. On 96 matched training shipments with identical answer tokens, D's perfect next-token sequences on its own rendering rose from 25 to 79 between steps 124 and 186. Its mean real Ext loss worsened over the same interval. Training used schedule-free AdamW with internal warmup. Changing the external scheduler to cosine conflicts with the current configuration checks. More epochs remain an experiment, with evidence of a trade-off.

[Malformed outputs, repairs, repeated decoding and duplicate keys](r38-flow-v8-phase5-checks-20261226/decode.md) · [Training and real checkpoint comparisons](r38-flow-v8-phase5-checks-20261226/model.md) · [Page-length definitions](r38-flow-v8-phase5-checks-20261226/realism.md)

## 5. Ranked next experiments and decision criteria

These are proposals. No training, corpus edits, production fixes, paid calls or new decoding policy were applied in this review.

1. **Separate decoding quality from data quality on existing checkpoints.** Pair greedy and schema-aware generation on C and D at 124 and 186. Keep the source, token allowance, batch policy and evaluator fixed. Enforce direct-object structure, key uniqueness, legal types and enum values without consulting target values or lengths. Record whole-panel F1, JSON, duplicate-free schema validity, repeats, missing sections, spurious IDs, list completeness, latency and memory. Report cases won and lost. A grammar that raises validity without lifting extraction still has operational value but leaves the data problem open. Preserve the existing greedy baseline.
2. **Fix confirmed contradictions and test the Clerk on frozen C forms.** Make omissions consistent, consume country and marks placement requests, retain field identity through the full-width path, and record actual render choices and any relaxation. Verify actual post-OCR evidence. Preserve the Phase 5 splits, casing and signature gains. Separate independent amounts from values that may legitimately agree. Validate the existing and expanded mutation suite on untouched, deliberately wrong and ambiguous cases. Record rejections by reason and party, count, layout and capture strata. Avoid making a difficult valid example disappear just to improve the pass rate.
3. **Measure the marginal value of the presentation changes.** Compare a corrected C control with the same control plus varied placement of totals, late-only answers, row-only values, labels distant from numbers, repeated and nested units, disjoint marks and nearby distractors. Sample compatible presentations from available space and disclosure relationships. Keep the same scenarios, cached wording, form proposals and capture seeds wherever physically possible. Key random draws by decision so that changing a freight grid cannot inadvertently change unrelated text. Report paired cases and overall yield separately. Check exposure after Paddle and encoding, then run the same 1,488-bill recipe with paired training seeds and a fixed checkpoint rule. Reserve a fresh, group-separated real panel before another adaptive comparison. Include UAE imports as available. Preserve history on Val/Ext for continuity.
4. **Compare the winning writer on both generator versions.** Retain V8.1's clear advances in source coverage and topology. Compare generated content and geometry under the same writer and run the missing digital/photocopy recovery controls. Require consistent gains on full bills and singletons, no meaningful loss on genuine splits, and a comparison across multiple seeds before choosing the sole generator for scale. Predefine practical tolerances against the business cost of errors. If the results remain close, scale both in a small matched comparison before the larger commitment.
5. **Scale or test a template mixture as separate decisions.** The stored language cache covers the existing base scenarios. At the observed D yield, a fresh 5,000/10,000 passing bills cost approximately $7.86/$15.73 for language alone. The extra cost is lower if existing rows remain usable. A hybrid can test whether carrier-specific conventions add value. Maintain a donor-independent control and judge the two on unseen document families, especially without exact carrier-name overlap. There is no measured basis yet for predicting >90% valid JSON, .85 F1 or a win over R34v2 at any proposed scale.

**Bottom line.** The original decision to work on how the Clerk communicates the shipment was productive. The most useful next evidence would be better real extraction of ordinary bills and late totals with fewer invented IDs, while preserving the split-list gains. The current record supports that direction strongly enough to specify a test. It does not support a promise that scale or a schedule change will close the gap.
