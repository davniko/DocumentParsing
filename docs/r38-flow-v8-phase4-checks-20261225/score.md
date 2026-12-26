# Phase 4 independent score replay and paired evidence

[Back to the independent review](../r38-flow-v8-phase4-independent-review-2026-12-25.md) · [Local replay guide](replay.md)

25 December 2026. Comparison with sections 1, 4 and 5 of `flow_v8_phase4_kie_report.md`. The numbers below come from the production R35 evaluator and the stored raw generations. They measure performance of these fixed trained models. No retraining or new decoding was performed.

## What survived replication

All four resolved configurations have **1,488 training documents**, including the run named `1500`. Differences in the resolved settings were confined to dataset splits, MLflow logging, adapter name and run ID. This is a useful comparison of complete training corpora. The shared configuration includes data-dependent EVA initialization. It does not isolate a particular writer fix or hold the learned initialization fixed.

* Checked all 32 tokenized evaluation Arrow shards across four runs against each other, in order, and compared the IDs to the current source splits. **All 149 encoder inputs match across runs** including token IDs, attention masks, spatial features, pages and roles. No `source_truncated` flags. The only unequal columns were historical v2 Ext labels and target lengths on four documents. Current validation and Ext have disjoint document IDs, source document IDs, joined raw text hashes and populated bill numbers. This narrow check does not rule out common form families or test overlap with training.
* Matched each prediction to the exact reference by document ID. Verified prediction digests against checkpoint evaluation metadata or the final manifest. Verified the selected validation files byte for byte against checkpoint predictions. Recomputed field, category, cargo relation and composite F1, JSON and schema validity to absolute tolerance 1e-10 against all archived source scores. Also checked the validity flags per document.
* Rebased v2 Ext to the current canonical references. The composite moves **.769287 → .768817**. The report's rounded common-reference score is correct. Its historical test loss remains tied to the previous labels. Other canonical references agree. Original Flow V8 has saved Val-60 predictions at 62 and 124 only. An Ext cache exists for that run, without corresponding scored predictions in this comparison.

## Magnitudes and uncertainty

In the tables P denotes Phase 4, O original V8, B R37 Option B and V R37 v2. Numerical suffixes are optimizer steps. Each interval is the 2.5th to 97.5th percentile of 20,000 paired document resamples with NumPy seed 20261225. Recompute the three micro F1 ratios on every resample before averaging available components. Keep the two models on identical rows including repeats. These intervals describe document sensitivity for the fixed predictions. They omit training seed variability, checkpoint selection, related layouts, earlier use of evaluation data and multiple comparisons. Treat small and post-selected subsets as descriptive.

| Set | Comparison | F1 values | Difference in percentage points | Paired interval in points |
|---|---|---|---:|---|
| Val 60 | P62 vs O62 | .4809 / .4499 | +3.10 | −8.47 to +14.28 |
| Val 60 | P124 vs O124 | .6960 / .5974 | +9.86 | +0.13 to +20.43 |
| Val 60 | P124 vs B124 | .6960 / .7898 | −9.38 | −20.01 to −0.07 |
| Val 60 | P186 vs B186 | .6919 / .7926 | −10.07 | −19.89 to −1.05 |
| Val 60 | P124 vs B186, selected checkpoints | .6960 / .7926 | −9.66 | −21.16 to +2.35 |
| Val 60 | P124 vs V186, selected checkpoints | .6960 / .8357 | −13.97 | −23.20 to −6.40 |
| Val 24 single page | P186 vs V186 | .7963 / .7796 | +1.67 | −10.42 to +15.51 |
| Val 24 single page | P124 vs V186 | .7147 / .7796 | −6.49 | −19.52 to +5.34 |
| Val 36 multipage | P186 vs V186 | .6388 / .8560 | −21.71 | −36.06 to −9.35 |
| Ext 89 | P124 vs B186 | .6160 / .8056 | −18.96 | −28.57 to −10.99 |
| Ext 89 | P124 vs V186 | .6160 / .7688 | −15.28 | −25.56 to −6.10 |

The gain over original V8 survives deleting any single validation document, ranging from +8.02 to +11.73 points. On the 26 where both step-124 runs parse, scores are .8751 and .8139, a +6.11 point difference with paired interval +2.27 to +11.40. There is real movement in the stored results beyond simply producing more parseable strings. The single-page lead over v2 at step 186 is too fragile to establish superiority. The checkpoint chosen for Ext trails v2 even on that validation subset.

## Why the winning checkpoint changed

From 124 to 186 the validation composite moves **−0.41 points** with paired interval −12.25 to +10.90. Fields improve from .6643 to .6808, categories .6525 to .6780 and cargo falls .7711 to .7169. Thirty-three documents parse at both steps, 13 newly parse, 10 cease to parse, and four fail at both steps. Among the 33 with two parseable outputs cargo still falls .9426 to .9076. The aggregate JSON improvement hides considerable turnover.

A three-page, ten-container bill does switch from 20 correct cargo facts out of 20 to an invalid output. Excluding that document gives .71636 for step 186 and .67778 for step 124, reversing the ordering by +3.86 points. **Ten distinct leave-one-out deletions reverse the winner.** Nine lose JSON validity and one two-page, five-container bill parses at both steps but drops from eight to two matched cargo facts. The particular ten-container bill has the largest effect. The score does not isolate a unique failure. Scoring step 186 on Ext would require new predictions.

## How much of Ext separates parseability from extraction

The production scorer uses JSON object validity and separately checks schema compliance. An invalid JSON object contributes reference facts with no predicted facts. A parseable but schema-invalid object can earn partial credit. Removing malformed cases changes the document mixture and the denominators of the retained facts. Subtracting the shared-subset gap from the full gap cannot identify a causal recovery from syntax repairs.

An additive accounting is possible. For each component let `N = 2 TP`, `D = predicted + reference` and `F = sum(N) / sum(D)`. For a subset G compute `[ΔN(G) − mean(F_P,F_B) × ΔD(G)] / mean(D_total_P,D_total_B)` with all differences P minus B. Average across the three components. Summing this expression over any partition gives the exact difference in overall composite F1 because `Δ(F × D) = mean(D) × ΔF + mean(F) × ΔD`. This symmetric allocation is one descriptive convention.

| JSON status, selected Ext checkpoints | Bills | Contribution in points |
|---|---:|---:|
| Both parse | 57 | −5.321 |
| Only P parses | 7 | +1.163 |
| Only B parses | 20 | −14.801 |
| Neither parses | 5 | 0.000 |
| All | 89 | −18.960 |

**Discordant parse status contributes −13.64 points net.** Replacing every failed P prediction with B's actual output would raise P by 15.12 points. That thought experiment supplies B's extracted content along with its syntax. Neither calculation estimates what a format correction alone would recover. The 20 B-only cases include 9 invalid P strings at least 6,000 characters long and 11 shorter ones. Length by itself does not establish a loop.

| Ext subset, P124 vs B186 | Bills | P / B composite | Difference in points | Paired interval |
|---|---:|---|---:|---|
| Both parse | 57 | .7840 / .8545 | −7.05 | −11.60 to −3.03 |
| Both pass schema | 24 | .8289 / .8982 | −6.93 | −12.28 to −3.40 |
| Single page | 36 | .6105 / .8008 | −19.03 | −29.85 to −10.90 |
| Single page, both parse | 23 | .7248 / .8271 | −10.23 | −15.47 to −5.97 |
| Multipage | 53 | .6158 / .8042 | −18.84 | −30.87 to −8.58 |
| At least ten containers | 10 | .5590 / .8159 | −25.69 | −55.82 to −5.83 |
| Fewer than ten containers | 79 | .6422 / .8006 | −15.84 | −22.69 to −9.73 |
| Fewer than ten, both parse | 52 | .7582 / .8511 | −9.29 | −13.43 to −5.39 |
| Existing novel-layout slice | 59 | .5231 / .7901 | −26.70 | −41.74 to −13.39 |
| Novel layout, fewer than ten | 52 | .5980 / .8062 | −20.82 | −30.93 to −12.45 |
| Existing major-carrier stress slice | 30 | .7289 / .8279 | −9.90 | −17.82 to −2.98 |

The ten high-count bills contribute **−8.97 of −18.96 points** using the same denominator accounting. Four high-count cases parse for B alone and contribute −8.15. Of the five high-count P failures, three outputs reached 6,000 characters and two were shorter. The other 79 contribute −10.00 points. The existing novel-layout slice contributes −14.72 points and the stress slice −4.25. Partitions overlap across analyses, so do not sum these different breakdowns. The named strata are dataset metadata, without independent verification of novelty. A dense-manifest fix warrants testing alongside gains on ordinary one-page bills and on novel forms with fewer containers.

## Loss and checkpoint alignment

| Measurement | P | B | V |
|---|---:|---:|---:|
| Validation 62 | .13860 | .09912 | .10826 |
| Validation 124 | .12775 | .09355 | .09321 |
| Validation 186 | .13251 | .09617 | .09962 |
| Selected validation | .12775 | .09617 | .09962 |
| Selected Ext, archived targets | .13375 | .10819 | .11394 |
| Logged loss at step 150 | .20634 | .20594 | .22005 |
| Whole-run train_loss | .28381 | .28321 | .28637 |

The .0936 Option B value in the opening summary is correct at step 124. The report’s full scoreboard correctly lists .0962 for the selected checkpoint. Comparing the selected checkpoints instead gives .03158 extra validation loss for P over B. At matched steps 62, 124 and 186 the excess is .03948, .03420 and .03634 respectively. The training curves of P and B are close while validation diverges. A common configuration and a loss difference cannot assign the loss to any specific feature of the generated bills.

## Reproduction

Run `bash <probe-directory>/run.sh` from the repository root using the local CPU training environment. The script writes only to the probe directory. `verify.py` uses `bill_of_lading_extraction_r35_reduced_direct` and `structured_metrics(case_sensitive=False)` in `src/document_ocr/training/metrics.py`, especially lines 396–410, 454–520 and 553–603. Under `artifacts/kie-training` it reads `flow-v8-phase4-prescale-gate-1488-fg0`, `flow-v8-stage3-prescale-gate-1488-fg0`, `r37-option-b-v51-gate-1488-50lc-50b-fg0` and `r37-v2-prescale-gate-1500-50lc-50b-fg0`. Compare `evaluations/step-*/*/predictions.jsonl` to each `evaluation.json`, `predictions/{validation,test}.jsonl` to the manifest and `checkpoints/{trainer_state,eval_results,test_results}.json`. Current splits are `validation-r35.jsonl` and `validation-ext-r35.jsonl` under `data/curated/mpci-bl-r35-paddle-spatial-v1`. `compare.py` reaggregates aligned per-document counts, `slices.py` checks metadata strata, configurations and losses, and `cache.py` compares each run's Arrow cache named by `dataset-report.json`. Input digests are recorded in `inputs.sha256` and `cache.sha256`. The replay logs contain aggregate scores and anonymous row positions only.

A second complete CPU replay reproduced the four text logs and both input digest files byte for byte. It took 7.78 seconds with 144,724 KiB peak resident memory on one logical CPU. These timings cover the audit scripts only.
