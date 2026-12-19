# R37 assessment cross-check

19 December 2026 · Comparison of the two supplied assessments with the [independent audit](r37-independent-audit-2026-12-18.md), [fix audit](r37-v3plus-fix-audit-2026-12-18.md) and [controlled input experiments](r37-transfer-mechanisms-2026-12-18.md)

## Conclusion

The first assessment correctly identified the main regressions in the 624-bill pilot. It added useful leads on nine-digit tax IDs and forwarding agents. The second explicitly reviewed the fix audit and corroborated many of its implementation findings. It is a useful code review of the same evidence. It does not provide an independent training replicate.

The strongest common diagnosis is **difficulty assigning evidence to the right owner and deciding whether to continue extracting**. One new cross-check narrows the tax-ID lead considerably. The new synthetic generator frequently puts a nine-digit tax number among a shipper's multiple IDs. On the real panels the model often gets the first ID right, then takes a nine-digit number that belongs to a different party. This is worth testing separately from the overall frequency of multiple IDs.

The evidence is strongest for particular failures of the existing checkpoints. The training contribution of each generator choice is still unknown. One comparison changes generator, distinct bills, repetitions and initialization data together. Two different questions need different answers.

- **Why v3+ lost to v2.** On the pooled 149, standardizing which responses fail parsing and substituting v2's party IDs and delivery-agent predictions raises step 195 from 0.79257 to 0.83158 against 0.8398 for v2. That accounts for about 83% of the score difference in that substitution experiment. Standardizing failures alone reaches 0.82019. It is misleading to assign the entire difference to changes in the party sampler. [Matched comparisons and attribution](r37-v3plus-fix-audit-2026-12-18.md#2-matched-real-data-results).
- **Why R37 still trails R34 on shared work.** R34's shared comparison excludes the new party ID fields. Improving them can influence other generated text, but those fields do not directly enter that score. Both R37 runs have difficulties with real text boundaries, cargo columns and repeated or interrupted equipment tables. [Symmetric comparison](r37-independent-audit-2026-12-18.md#32-does-the-r34-advantage-survive-consistent-inputs-references-and-decoding) and [controlled tests](r37-transfer-mechanisms-2026-12-18.md#1-what-is-holding-us-up).

## 1. A more specific explanation for the tax-ID regressions

The first assessment, lines 114–119 and 146, points to the extra-ID generator. The [sampler](../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L818) really can assign nine-digit TINs without country-specific handling. The [base generator](../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L785) also emits some. I checked the final data to see what actually changed.

### The combination that changed

Require a target shipper ID with type `TAX_IDENTIFICATION_NUMBER` and literal value matching exactly nine digits. A hyphenated value fails this particular test. Count each shipper once, irrespective of how many such entries it has.

| Shipper has a nine-digit TIN | v2 training | v3+ training | Real Val + Ext |
|---|---:|---:|---:|
| Among shippers with one ID | 150/1,107 | 52/369 | 1/92 |
| Among shippers with multiple IDs | **0/98** | **43/122** | **0/26** |
| Among all shippers with IDs | 150/1,205 | 95/491 | 1/118 |

Among singletons the two synthetic rates are similar (13.6% and 14.1%). The change is concentrated in multiple-ID shippers. Of the 43 new examples, 25 have two IDs and 18 have three. Seventeen include an importer/exporter registration. Twelve also have a different nine-digit number assigned to the consignee or first notify party. Only 26 real multiple-ID shippers are available. These panels cannot establish an international prohibition on nine-digit TINs or an appropriate UAE rate.

### Where the model puts the other party's number

Use the same 120 bills with valid JSON across v2-186, v3+-130 and v3+-195. Find any literal nine-digit ID value on the reference consignee or first notify party, excluding values already present among the shipper's reference IDs. Count a bill once if a selected value appears anywhere in the predicted shipper list, regardless of type. This deliberately tests cross-party copying before judging type. It cannot identify which printed occurrence the model read.

| Bill-level observation | v2-186 | v3+-130 | v3+-195 |
|---|---:|---:|---:|
| Wrong-owner copies, all 97 eligible bills | 4 | 17 | 10 |
| Val portion / 44 | 2 | 5 | 4 |
| Ext portion / 53 | 2 | 12 | 6 |
| Wrong-owner copies where the shipper should have one ID / 64 | 4 | 12 | 7 |
| Of those, overfilled shipper lists | 3 | 12 | 7 |
| Of those copies, first item exactly correct | 0 | 9 | 4 |

For the first-item check compare the entire first ID object with the sole true shipper ID. Of **all 73** real singleton shippers in the common 120, v3+-130 overfills 24 lists. Twelve of the 24 contain one of the selected numbers. Nine of the 24 contain a literal nine-digit TIN and **all nine** contain a TIN copied from the other party. That still leaves half of the 24 overfilled lists unexplained by this specific value match. At 195 the corresponding totals are 15, seven, six and six. These are counts of bills. The nine correct-first cases and the nine TIN cases answer different questions.

I checked the six original Ext examples outside the three-way parse restriction too. At step 130 Ext[11], [31] and [42] copy a nine-digit value from notify and [37], [39], [40] from consignee. The copied value at [39] is VAT. The others are TINs. At [46] the extra shipper value is in the shipper address and was emitted as `UNIFIED_SOCIAL_CREDIT_CODE`. Its postal-code origin is credible. Assigning the error specifically to a short-ID sampling rule requires an intervention.

A useful discriminating comparison would keep the number of IDs, role mix, rendering, placement, captions and exposure constant. Vary only the shipper's jurisdiction-appropriate ID form and whether a competing owner has a similar number. Include real multi-ID successes as a control. Evaluate wrong-owner additions, exact singletons, exact multiples, types and repetitions. A general reduction in all multiple-ID examples cannot isolate this effect.

### Two corrections to the code interpretation

- **Shared digits and duplicate records.** The VAT assignment reuses the base only outside the listed European and UAE branches, when it has nine digits and a random draw is below 0.45. [R35 uniqueness](../src/document_ocr/label_schemas/bill_of_lading_r35.py#L263) is on the pair of type and value within a party. There are zero duplicate typed pairs in the accepted 624. Across 53 same-party TIN/VAT pair comparisons, six share a literal value, ten more coincide after stripping punctuation and 37 differ. Counting all type combinations, there are nine cross-type literal matches in training and four on the real panel. None of those four real matches is a TIN/VAT pair. Retain justified shared values. Require distinct evidence for each function. The assignment alone does not demonstrate the origin of duplicate typed predictions.
- **The 74% figure.** In [the placement code](../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L3068), 0.74 is a cumulative threshold. The first 54% of ordinary multiple-ID draws split between party box and cargo or rider, the next 20% use both locations for the first item and cargo for the others, and the remaining draws reuse a base placement. There are role-specific exceptions. No 74% final cargo-only rate follows.

The first assessment's 15.8% → 35.4% document rate is reproducible with its dictionary-only test in `inspect_v3plus_regressions.py`, which skips list-valued notify parties. Including every role, at least one multi-ID party appears on 238/1,488 → 229/624 bills vs 35/149 real. Triples occur in 77 roles on 71/624 bills. The [fix audit's](r37-v3plus-fix-audit-2026-12-18.md#what-the-generator-changed) 8.9% → 23.0% uses ID-bearing **roles** as its denominator. The two measurements answer different questions.

## 2. What the two assessments contribute

The first supplied text is identified below as A (Tier 3 run and forensic comparison). B is the later response reviewing the fix audit. References to lines count the initial task log in each paste.

| Assessment | Cross-check and consequence |
|---|---|
| A 11–16, B 36. Run completion and early wins | A reports that the operator intentionally stopped the trailing test export after saving step 195. That supplies an explanation missing in the audit. The logs support completion of training. Trainer unconstrained Val, external constrained Val and Ext measure different things. The 624 × 15 vs 1,488 × 6 comparison remains confounded. |
| A 62–78, B 45. Edited pairs | 20/80 → 42/80 excludes the nuisance axis. The audit's 27/88 → 48/88 includes it. Both are correct. A's claim that the score proves transfer is too strong. Only 31 source bills contribute. The first 13 Val rows account for 19 of 21 net gains. Deliberately wrong types, quantities assigned to the wrong owner and extra seals can pass. [Inputs and scoring counterexamples](r37-v3plus-fix-audit-2026-12-18.md#direct-scoring-counterexamples). |
| A 80–106. Val improvements, Ext deterioration and NLL | The broad pattern holds. The audit already repeated likelihood on both generators and real panels. It also performed the suggested field and boundary attribution. [Token-level results](r37-transfer-mechanisms-2026-12-18.md#localization-at-the-token-level). Likelihood given the correct prefix does not measure free list completion. |
| A 118–122. Path-level regressions | Reproduced Ext shipper-ID value false positives 16 → 58 and Val 6 → 23. Ext delivery-agent **name** F1 falls 0.810 → 0.550. Forwarding-agent **name** F1 falls 0.714 → 0.333 with TP/FP/FN 5/1/3 → 2/2/6. That second detail deserves more visibility. The script compares flattened path/value counts. This cannot prove correct ID-to-type, row-to-quantity or seal-to-equipment pairing. |
| A 122. Missing agent details | Confirmed 8/297 v3+ agent objects without a name and a disjoint 23/297 without address, against 0/706 and 0/706 v2, 1/91 and 3/91 real. All nine cases selected by `diag_da_drops.py` lose the agent at 130 after v2 got the name right. In fact 15 Ext cases meet that test among bills parsing in both. Forwarders occur 205/1,488 → 73/624 vs 16/149 real. The absolute reduction in positive examples is real. A lower prevalence than the real panel does not explain forwarding-agent errors. |
| A 124–127. Bank, distractor, contact | All three pair totals are right. The saved B-side bank notes show 7/8 consignee-only assignments, 0/8 correct notify, one neither. Six persist from a correct A. For distractors, five B outputs contain equipment, two are malformed and one passes. Seven failing pairs cannot establish seven hallucinations. For contacts four B outputs retain the tested phone in both roles, two lose it from both and two get the intended asymmetry. See [the predicates](../scripts/eval_r35_counterfactual_pairs.py#L805). |
| A 125–127. Proposed balancing | The broad bank screen counts 27/52 under its conditions. The [narrower case](r37-v3plus-fix-audit-2026-12-18.md#captions-bank-attribution-and-customs-context) with bank, ACID, nine-digit first-notify TIN and an importer caption has zero training examples in 624 and seven real. Contact omission direction also matters. Among real repeated names with a phone on either side, 28/32 have equal phones and the other four have notify only. A 50:50 mirror/omission target lacks support here. |
| A 129–149. Realism and prevalence thresholds | Text separation is real. The reported spatial AUC 0.8925 used 400 rows. The [whole-file replay](r37-v3plus-fix-audit-2026-12-18.md#a-second-look-at-realism) gives 0.8802. There is no demonstrated downstream threshold at 0.75 or 0.85. Nor are 60–65% agent occupancy or 12–15% multiple IDs established UAE requirements. |
| A 135. Alignment timing | The narrow boundary repair replays correctly starting from the reconstructed address. The stored training artifacts predate the checked source change. See [the timing check](r37-v3plus-fix-audit-2026-12-18.md#1-evidence-and-test-status). |
| B 24–33, 42–45, 65–75. Implementation | Freight, aggregate row counts, setpoints, carrier overrides, mass allocation, notify country, mutation failures, tests, freight policy, bank gate and projection failures were in the fix audit. The recheck is useful. Gate 0 has some caption checks too. It rejects many whole ID-array swaps but allowed 183/183 unequal row-count swaps. [Mutation results](r37-v3plus-fix-audit-2026-12-18.md#what-a-successful-filter-run-does-and-does-not-guarantee). |
| B 51–57. Equipment validation | The five cited bills were already [traced individually](r37-v3plus-fix-audit-2026-12-18.md#a-specific-missing-branch-explains-all-five-non-nested-differences). The suggestion to separate visibly malformed IDs from check-digit-only failures clarifies the serving boundary. If the deployed validator owns the latter, score raw extraction and validated output separately. Specify what happens to dependent links, preserve independent shipment totals and disclose V20 separately. The current reference behavior alone cannot assign responsibility to the model or certify a downstream validator. |

### Specific discrepancies that affect interpretation

1. **B line 39 swaps the panels.** At 130, the **real** panel has 36 missed inclusions among 91 positives and 23 false inclusions among 58 negatives under a forced choice, with one additional tie in each group. On the synthetic holdout the corresponding counts are **10/38 and 27/51**. [Original table](r37-v3plus-fix-audit-2026-12-18.md#can-it-stop-after-the-correct-first-identifier). Both panels expose trouble, with different error profiles.
2. **A line 97 needs a named baseline.** On Ext[44] (V46), against today's gold, v2-124 constrained and v2-186 unconstrained fail JSON. The v2-186 constrained response is already schema-valid at 0.96242. v3+-130 constrained reaches 0.96842. At 195 the constrained score is 0.96850 despite omission of the delivery agent. The claimed zero-to-0.968 change depends on which outputs are compared. It cannot prove the effect of one code fix.
3. **A lines 119 and 133 mix different failure categories.** Among Ext outputs valid under the v2-186 schema, 12 become parseable schema failures at 130. Five of those 12 have the duplicate typed ID violation (indices 8, 21, 23, 57, 74). Eight of all 130 Ext outputs have that violation. Separately, seven Ext outputs are malformed at v2-186 versus 12 at 130. The evaluator's length heuristic labels 2 → 11 as loops. Re-encoding and checking exact trailing token cycles gives 6 → 4, missing other kinds of repetition. Ext[34] was already malformed at v2-186. Ext[53] and [79] newly fail. Their 130 strings contain 6, 51 and 100 ID-type keys respectively. The exact runtime stop reason is unavailable. [Full repetition review](r37-transfer-mechanisms-2026-12-18.md#what-is-going-wrong-when-a-whole-response-fails).

## 3. What is more firmly established

Compared with the first assessment's hypotheses, four earlier experiments measured the effect of changing one aspect of the input with the checkpoint fixed.

- [Attribution](r37-transfer-mechanisms-2026-12-18.md#free-generation-with-owner-and-neutral-prefixes). Explicitly identifying owners raised exact singleton lists 44/83 → 73/83, versus 52/83 for generic prefixes. All three conditions missed every complete multiple list in 17 selected cases. A gold owner hint is a diagnostic only.
- [Boundaries](r37-transfer-mechanisms-2026-12-18.md#make-and-remove-the-boundary-on-the-same-name). Joining a known two-region name raised exact names 12/20 → 18/20. Conversely, splitting a single region induced 31/99 early-close preferences with the reference prefix supplied.
- [Numeric meaning](r37-transfer-mechanisms-2026-12-18.md#one-concrete-formatting-conflict) and [table continuation](r37-transfer-mechanisms-2026-12-18.md#move-a-page-without-shortening-the-input). Changing volume punctuation recovered three placement quantities. Moving an intervening contract page restored 7/13 → 13/13 placements on V23 at the same input length. V27 did not recover. A general deletion rule failed.
- [Filler](r37-transfer-mechanisms-2026-12-18.md#what-changes-the-actual-model). Replacing two stock legal clauses with equal-length alternatives moved zero of 149 real agent decisions across the strict error threshold at step 130. Removing meaningful headings hurt. A source discriminator's favorite phrases and the extractor's decisive evidence can differ.

I would keep the evidence validator and the proposed paired tests near the top of the work list. Include both valid and intentionally corrupted examples in every targeted branch. Passing 200 random bills cannot certify rare branches. Compare ordinary and difficult cases at matched size, exposure and initialization before scaling. The existing studies permit that comparison with synthetic training data and no bulk relabeling of the historical 600.

## 4. Replay and scope

Used the [file and checkpoint inventory](r37-transfer-mechanisms-2026-12-18.md#9-reproduction-details-and-limits) in the earlier report. Matched `documentId` against `document_id`. Val and Ext bracket indices start at zero. Unless stated otherwise the three checkpoints in order are v2-186, v3+-130 and v3+-195 with constrained decoding. For the new count comparisons I used the unmodified training JSONL targets, current real targets and archived complete `generated_text`. Parsing means `json.loads`. Schema acceptance uses `bill_of_lading_extraction_r35_reduced_direct` canonicalization. V46 uses case-insensitive `structured_metrics` on one document. For leaf counts compare case-folded, stripped values as multisets per role per bill, counting missing parses as empty. For the nine-digit test use literal digits, as specified above. The common 120 omit failed generations and cannot replace all-document scores.

Additional sources in the same external scratch folder are `compare_4ckpts_paths.py`, `compare_4ckpts_val60.py`, `inspect_v3plus_regressions.py`, `diag_da_drops.py`, `forensic_ext89_v3plus.py` and `eval_r37_v2_gate.py` lines 120–141. The probe notes come from `artifacts/r37-v3plus-tier3-624-counterfactual-probe.json`. I compared the supplied claims with those materials and the repository code. This comparison used CPU rescoring and data scans. It did not repeat the earlier GPU input experiments, rerun the previous test suite, modify code or data, or launch training.
