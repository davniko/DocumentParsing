# Flow V8 Phase 4 independent transfer review

25 December 2026 · Bills of lading · R35 direct extraction · 1,488 training bills per arm

**Keep the Phase 4 improvements. Test the shipment text and Clerk on the current V8.0 forms first.** I would change the proposed next experiment in one important way. Option B adds a language enrichment step between sampling the shipment and filling in the form. Phase 4 skips it. The two runs differ in the information the clerk receives as well as how the clerk writes it. That distinction changes what a fair next comparison looks like.

I reviewed the supplied [Phase 4 report](file:///C:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/flow_v8_phase4_kie_report.md), its accompanying work log, the generation and training code, source manifests, OCR, caches, adapters, spatial encoders and predictions. The detailed checks are linked below. The review used the existing models locally. I made no changes to generator code, corpora, training runs, checkpoints or official scores.

## 1. What improved and what remains uncertain

The four training recipes match on the settings that matter for this comparison, including the actual count of 1,488 for the run named `1500`. Differences in the data also affect EVA initialization. All 149 real model inputs matched between runs, including token order and spatial features. I recomputed the official metrics from saved generations and rescored four older Ext references on the current labels. The table uses the current labels.

| Extractor training set | Val at step 62 | Val at 124 | Val at 186 | Ext at Val-selected step |
|---|---:|---:|---:|---:|
| Original V8 | .4499 | .5974 | unavailable | unavailable |
| V8 Phase 4 | .4809 | **.6960** | .6919 | **.6160** at 124 |
| R37 Option B | .6429 | .7898 | .7926 | .8056 at 186 |
| R37 v2 | .6476 | .7731 | .8357 | .7688 at 186 |

* **The 9.86-point Val improvement over the original V8 at the same step survives every single-document deletion.** The paired 95% resampling interval is +0.13 to +20.43 points. Even on the 26 bills where both outputs parse, Phase 4 gains 6.11 points. The comparison measures the combined changes to the corpus. It uses one training seed.
* **There is new evidence of transfer beyond Val.** On Ext, Phase 4 at 124 gives the correct next answer token higher average probability in the log-loss sense on 70 of 89 bills than original V8 at 124. Average per-bill loss falls from .16717 to .13489. Original V8 has no saved Ext generations here, so there is no corresponding F1 comparison.
* **The 18.96-point Ext deficit to Option B is substantial.** The paired interval is −28.57 to −10.99 points. Single-page and multipage deficits are almost identical at 19.03 and 18.84 points. In the 59 bills already labeled novel layout the gap is 26.70 points. Even excluding ten-or-more-container bills from that slice leaves 20.82 points. The one-page Val win over v2 at step 186 is +1.67 points on 24 bills with an interval of −10.42 to +15.51. It cannot establish a general lead.
* **I would keep step 124 as the reported Phase 4 result.** The later checkpoint gains three parseable bills on net but 13 start parsing and ten stop. Ten different leave-one-out deletions can flip the winner. The largest swing loses all 20 cargo facts on one bill. Fixing syntax still leaves zero of those facts. The new Ext replay finds step 186 has worse teacher-forced loss than 124, .14300 versus .13375 under the trainer's aggregation. An independent full decode would measure epoch sensitivity. Its Ext F1 remains unknown.

The comparison is within R35. R34v2 used a different target and mix of training data. No result here establishes parity with the older system, improvement on served UAE traffic, or the effect of scaling. [Score replay, uncertainty and decomposition](r38-flow-v8-phase4-checks-20261225/score.md) · [Earlier V8 review](r38-flow-v8-phase2-independent-review-2026-12-25.md)

## 2. Two questions that give different answers

**Where do the F1 points disappear?** The scorer grants no extracted facts to invalid JSON. Splitting the actual micro-F1 difference by parse status gives −14.80 points on the 20 bills only Option B parses, +1.16 on the seven only Phase 4 parses and −5.32 on the 57 both parse. The five neither parses contribute zero to this difference. That is one exact accounting. The amount a better decoder can recover depends on what the model actually wrote.

* Phase 4 has 11 repetitive outputs near the 3,600-token limit on Ext. All 11 lack the goods section. Only three of the 11 involve ten or more containers. The report's 6,000-character proxy misses one repeated output.
* A conservative one-punctuation edit fixes one of 25 invalid outputs and moves .6160 to .6182. Retaining complete leading sections for both models leaves a 16.56-point gap. Neither experiment measures the full potential of grammar-constrained generation.
* Among the 24 Ext bills where **both** outputs pass schema validation, Phase 4 still trails by 6.93 points. Schema checks alone also accept some duplicate keys and missing optional sections.

**Which decisions are harder before any earlier error can derail generation?** I replayed the same 149 real bills through five saved model states, always providing the correct answer prefix. Under equal bill weighting, the selected checkpoints differ by .02736 nats per target token on Ext. Of this, **.01615 comes from goods and .00761 from parties**. Tokens inside string values account for .01881 across sections. Standalone punctuation and delimiter tokens account for .00297. Many punctuation tokens encode a substantive decision such as whether to continue an array. This is a separate accounting of a different quantity. It cannot be converted into F1 points.

The practical implication is that format constraints are worth an independent experiment. They have to preserve correct rows, names and associations while preventing early termination and repetition. [Decode failure review](r38-flow-v8-phase4-checks-20261225/decode.md) · [Model replay and interventions](r38-flow-v8-phase4-checks-20261225/model.md)

## 3. What I would change in the synthesis diagnosis

### Start one step before the Clerk

On the exact 1,488 selected Option B bills, the initial sampled descriptions have a 90th percentile length of 84 characters. The completed versions reach 192. Phase 4 is at 82 **both before and after acceptance**. The fraction containing digits is 18% in Phase 4, 50% in Option B and 43% in Ext. The real median is shorter than either synthetic median, and its upper tail is much longer than Phase 4's. Uniformly lengthening descriptions would miss this distinction.

The earlier run has an auditable record of text generation. Comparing sampled targets to batch records, 1,444 descriptions, 561 sets of marks and all 1,488 shipper names change. The Phase 4 builder calls the scenario sampler and goes directly to packet planning. Removing the earlier 140-character clipping is useful, but the upstream distribution already produces very few long passages. The same issue limits opportunities for the new split-description behavior.

On Ext, **description value tokens alone account for .00795 of .02736** excess loss. Fourteen descriptions longer than 100 characters account for .00501. On the 50 shared-parseable bills with shorter descriptions, Phase 4 still matches only 26 against Option B's 33. More diverse short entries matter too. The savings from restoring enrichment need a controlled training comparison. [Lineage and length analysis](r38-flow-v8-phase4-checks-20261225/model.md#where-the-shipment-text-diverges)

### Make some bills require information from both pages

The current writer often moves the entire equipment list to the rider and repeats a short preview on the cover. A model can ignore the cover list in those cases. An example of a different task would be a cover listing A and B, followed by a continuation listing C and D with their own quantities. An extractor that reads only the rider will miss half the inventory.

| At least one target ID exclusive to the cover and another exclusive to later pages, measured after tokenization | Phase 4 | Option B | Real |
|---|---:|---:|---:|
| Multiple containers | **0/590** | 166/577 | 9/54 |
| Five or more | **0/271** | 124/259 | 9/25 |

On the six such Ext bills, Phase 4 recovers 19/59 ID–quantity pairs against 53/59. Two Phase 4 generations fail to parse. The four remaining shared-parseable bills still give 19/38 against 32/38. Those four explain 13 of the net 28 missing pairs in the shared-parseable comparison. One bill loses all five cover IDs and keeps all four later ones. This is a specific missing training behavior with supporting errors, and a small set of real examples. The count of bills with *any* later ID conceals it.

For a separate failure, 10 of 32 shared-parseable Ext bills with one container lose inventory or allocations. All ten have visible IDs. Both training sets consistently supervise the sections. Phase 4 isolates the ID in its own region more often and strongly favors the left edge. Separators alone had little effect on predicting the correct keys in the model probe. Check one-container cases separately. A rule forcing equipment whenever a valid-looking ID occurs would fail on deliberate document-reference distractors.

[Inventory, quantity and continuation analysis](r38-flow-v8-phase4-checks-20261225/cargo.md) · [Single-container analysis](r38-flow-v8-phase4-checks-20261225/single.md)

### Teach who signed for whom and vary OCR grouping

The Phase 4 writer places a hard line break between the signing cue and carrier name. A full legal name and a separate word `CARRIER` occur together in one bottom OCR region on **4/1,446** carrier-positive Phase 4 covers, **971/1,469** Option B covers and **54/144** real covers. The gap on this pattern appears in both evaluation splits. On 12 bottom-only Val misses where Option B is correct, the wrong and correct strings are both visible in the footer. The signatory can compete with the carrier.

I kept the words and their order intact on 48 applicable real bills. Splitting the OCR region immediately before the legal name made the correct name more probable on **44/48** under Phase 4 step 124. A control split before the cue helped on 24/48. Option B was less sensitive. This is a direct model response to changing the boundary and associated token geometry. The stronger synthesis intervention is to vary inline and separate names, direct and agency signatures, competing firms and top branding jointly. Current V8 ignores two carrier-placement settings the sampler supplies.

There are similar denominator issues elsewhere. The report's 56.8% bare handover figure uses all handover-positive real bills. On true yard-to-yard bills the token and a recognized caption share one region on 139/163 Phase 4 bills and zero of 39 real bills. Caption interventions show a stronger response at step 186 than at 124. For delivery agents, expanding the heading vocabulary detects a cue somewhere on 729/729 positive synthetic bills **and 337/759 negatives**. The model also produces excess false positives. Check heading, occupancy and competing offices together before adding headings or moving boxes. [Field audit](r38-flow-v8-phase4-checks-20261225/fields.md)

### Keep the physical gains and test the remaining style differences

OCR dimensions and rider alignment improved substantially. In 300 comparisons matched on page and container counts, Phase 4 covers 69.8% of real width–height neighborhoods against 61.7% for Option B. For joint token shape and placement the numbers are 25.5% and 44.3%. The old .9739 AUC belongs to a different feature set. On the comparable 26-feature test the old score is .9868. Removing just the non-ASCII feature reverses the relative Phase 4 versus Option B AUC ranking. A fixed AUC cutoff would be a fragile release rule.

The capitalization difference is real. Raising real cover uppercase regions from roughly half to over 70% while protecting target words narrows the pooled Phase 4 versus Option B loss gap by .00316. Much of that comes from hurting Option B. This intervention leaves most of the gap and does not establish that training-time capitalization creates loops. Repeated wording also deserves attention. At equal sample size, the median share of cover five-word sequences occurring on at least a quarter of other covers is 41.7% in Phase 4, 3.4% in Option B and 2.5% in real data.

Single-page covers already have approximately the right median region and token counts. Multipage covers have 98 regions against 116 real, and later pages have too little content in their bottom quarter. Condition changes on page function, content demand and available space. [OCR and formatting checks](r38-flow-v8-phase4-checks-20261225/samples.md) · [Spatial and tokenizer audit](r38-flow-v8-phase4-checks-20261225/realism.md)

## 4. Gate quality and what it proves

Replaying the builder returned **all 1,488 rows byte for byte** from persisted OCR. The first 1,681 attempts produced the released cohort. A further 31 of the unused 39 passed. Exact evaluation text hashes and populated bill numbers showed no retained collisions. All tested seal and package quantity swaps were blocked.

The evidence checks still accepted 1,459/1,459 exchanged loading and discharge endpoints, 377/1,443 entire party exchanges and 50/299 party-ID type swaps. The original gross-weight perturbation added 11,111 and was always caught. A different test changing one final OCR digit survived 483/761 times. All original gross, net and volume targets had numeric witnesses under the two tested conventions. These stress tests establish what can slip through. They provide no estimate of corruption prevalence in the untouched samples.

As the writer gains more freedom, preserve role-to-render bindings and compare them against actual OCR placement. Distinguish missing evidence, unsupported ownership and ambiguous numeric interpretation. Evaluate recall of clean examples alongside rejection of genuine swaps. [Builder, controls and mutation experiments](r38-flow-v8-phase4-checks-20261225/gates.md)

## 5. Decision on the three proposed paths

1. **First choice — keep V8.0 fixed and isolate the contents and writer.** Freeze shipment seeds, form proposals, capture seeds, evaluation code and training recipe. Keep the existing Phase 4 cohort as a historical comparator. For a fresh paired panel run baseline, text enrichment only, placement and grouping only, and both together. Keep immutable facts fixed and regenerate dependent text, targets, wrapping, pagination and evidence together. Allow a documented infeasible outcome. Track both common feasible cases and all attempts to expose selection bias. A small screen of roughly 150 matched shipments is useful for catching faults. Deliberately include difficult cases for this screen and report them separately from the natural mixture.
2. **Develop the Flow changes as a separate arm.** Test the guarded compiler, short-frame fix, topology and composition coverage independently. The [geometry audit](r38-flow-v8-phase2-checks-20261225/geometry.md) identifies 91 candidate decompositions, including 63 covers. Ownership and full supervision checks remain. The [topology audit](r38-flow-v8-phase2-checks-20261225/topology.md) establishes genuine control problems. Use the same improved writer on both old and revised forms to measure added value. Simultaneous replacement would obscure what worked.
3. **Treat a full Ext step-186 decode as optional sensitivity analysis.** Freeze its purpose in advance and retain step 124 as the Val-selected result. If GPU time is scarce, prioritize the training contrast over trying another checkpoint on a repeatedly examined test set.

For the next matched training comparison, first confirm with production OCR that the intended variations survived. Include genuine split inventory, one-container positives and reference-only negatives, inline and separate signatures, empty and occupied delivery headings, bare and captioned handovers, and varied short and long cargo text. Check that the planned data crossed these factors without new omissions, leaks or concentrated rejection. Report the yield for each. If only one new training arm is affordable, combine the validated text and writer changes on frozen V8.0 and explicitly attribute any gain to that package. If resources permit, train the separate arms too. Compare fixed steps and Val-selected outcomes, total generated tokens, JSON and schema validity, missing sections, cargo links and field errors. Repeat the finalist across seeds.

The real panels have informed many design decisions. Use training-side real statistics for mixture fitting and reserve fresh, grouped real bills, ideally including UAE traffic, for the eventual transfer claim. The present evidence justifies another controlled experiment. Its success criterion is better recovery of the information on unseen bills, with independent checks for document coverage and output failures.

[Methods, input identities and local replay instructions](r38-flow-v8-phase4-checks-20261225/replay.md)
