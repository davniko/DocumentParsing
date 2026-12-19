# R37-v3+ fix audit and transfer results

18 December 2026 · Follow-up to the [independent R37-v2 audit](r37-independent-audit-2026-12-18.md) · Read-only evaluation of the implementation, tests, generated data and existing checkpoints

## Decision

**Keep the donor-free approach. Hold the full build.** The new data teaches some previously missing behaviors. It also introduces or retains examples whose printed evidence contradicts the answer key. The 624-document pilot gives no evidence of an overall improvement over v2 on the real panels. Several important fixes are worth retaining.

The clearest positive result is seal-number extraction. Among the same 120 bills that all three compared checkpoints could parse, its field F1 rose from **0.7895 to 0.8433**. The model also learned to omit some unprinted shipment counts. The clearest negative result is the decision to stop after one party identifier. On those same bills, among 214 parties with exactly one gold ID, v2 supplied multiple IDs six times. The new checkpoints did so **41 and 44 times**. The model often has the right first answer. A fresh probe with the true prefix found **63/261** wrong continuation preferences on real singletons at step 130 against **2/117** on the unused synthetic set. Section 3 describes how to detect this early.

| Question | Evidence | Conclusion |
|---|---|---|
| Did the fixes reach accepted data? | Previously absent rows-only cargo, nested packing, three-ID parties, whitespace boundaries, missing fields and leading-zero serials all appear. | Yes, for many targeted states. Some are now disproportionately frequent. |
| Are the synthetic targets trustworthy throughout? | Six of seven aggregate-only bills print aggregate counts on equipment rows. Ten of 34 temperature-bearing bills lack the setpoint evidence. Some synthetic parties and freight rows contradict their labels. | No. Fix evidence preservation across rendering paths before adding more scenarios. |
| Do the new behavioral tests show learning? | 27 → 48 passes on 88 edited pairs. Only 31 source bills. The first 13 Val rows account for 19 of the 21 net gains. Some tests pass demonstrably wrong answers. | Useful evidence of local behavior. The score is too permissive to certify transfer. |
| Did the trained model improve overall? | Current native constrained composite on Val/Ext goes from 0.8566/0.8313 to 0.8491/0.7639 at the selected checkpoint and 0.8419/0.7661 at the last. | Val is inconclusive. The Ext deficit persists on jointly parseable bills. |
| Does this establish that the revised generator is worse? | v2 used 1,488 unique documents over six epochs. v3+ used 624 over fifteen. The number of training presentations is similar. | The **trained system** underperformed. This comparison cannot isolate generator quality from reduced diversity, additional repeats, differences in initialization data and decoding. |
| Is Real-600 relabeling necessary for the next decision? | The existing panels, checkpoint comparisons, accepted records and falsifiable evidence checks already expose correctable failures. | Defer it. The next controlled comparison can be entirely synthetic on the training side. |

The operating assumption is UAE-directed training with the available Egypt-heavy real bills as the transfer benchmark. Both training sets are about 62% UAE-bound. I see no basis here for shifting production training toward Egypt to raise a validation number. The historical generalization result is useful evidence that good cross-corridor transfer is possible. It cannot establish current live UAE accuracy. This distinction does not block the recommended work.

### Navigation

- [1. Evidence and test status](#1-evidence-and-test-status)
- [2. Matched real-data results](#2-matched-real-data-results)
- [3. Checkpoint experiments](#3-checkpoint-experiments)
- [4. Parties and attribution](#4-parties-and-attribution)
- [5. Equipment and goods](#5-equipment-and-goods)
- [6. Screens and counterfactuals](#6-screens-and-counterfactuals)
- [7. Evaluation and policy fixes](#7-evaluation-and-policy-fixes)
- [8. Proposed sequence](#8-proposed-sequence)

## 1. Evidence and test status

### Scope and provenance

The [earlier audit](r37-independent-audit-2026-12-18.md) is the baseline. HEAD is still `127ce0958b18764c49717fb1993d7d326fa57ae8`. Much of the live pipeline is untracked or modified, including files that already existed during the first review. A diff against HEAD alone cannot identify this round of changes. I compared the earlier measurements, current code and its tests, dated artifacts and actual outputs. “Remaining” means observed today. Without a frozen pre-fix source snapshot I do not attribute every fault to the latest edits.

`Scratch/` below means the supplied external folder `C:\Users\David\.gemini\antigravity\brain\57a01362-72e2-4a5c-9010-f553fe9b17a0\scratch`. Other paths are relative to the repository. Record numbers such as `P1_0137` are within `artifacts/r37-v3plus-tier3-624/raw_batch/`. Val indices are zero-based. Ext references beginning with V are slot names, skipping V40. Ext[44] is V46.

| Reviewed input | Records | Recomputed SHA-256 |
|---|---:|---|
| `artifacts/r37-v2-prescale-gate-1500/train-1500.jsonl` | 1,488 | `d2c42ecaceff2e0ed2aa8bc558bab1d5aa2e8a9ee54870c804f9edd91d31d275` |
| `artifacts/r37-v3plus-tier3-624/train-624.jsonl` | 624 | `d60619055c813a24309822f0e935a60490cfaae9f2c15e65f042a48585f853d6` |
| `artifacts/r37-v3plus-tier3-624/heldout-synth.jsonl` | 89 | `4aa7f5f8ed3ddcbbdfe2102a8f3c8e66b17b3c097b5f8331ce9956f26edc9ed9` |
| `data/curated/mpci-bl-r35-paddle-spatial-v1/validation-r35.jsonl` | 60 | `7ffb0a70cd31351b355f0668f21832b694bd2a214e3705aa1d11011b7b3647fb` |
| `data/curated/mpci-bl-r35-paddle-spatial-v1/validation-ext-r35.jsonl` | 89 | `2b6a7f6d41d3b0c7e24bf425ce3ae2a4136a0917708d33c1a146c4686ebf7ebc` |

All embedded raw-text hashes in the table matched. The training runs are described by the [v2 configuration](../configs/training/experiments/r37_v2_prescale_gate_1500_fg0_local.yaml) and [v3+ configuration](../configs/training/experiments/r37_v3plus_tier3_624_fg0_local.yaml). Their runs under `artifacts/kie-training/` are `r37-v2-prescale-gate-1500-50lc-50b-fg0` and `r37-v3plus-tier3-624-50lc-50b-fg0`.

I traced `Scratch/prepare_r37_v3plus_tier3_624.py` through the [normalizer](../scripts/build_r35_donor_free_dataset.py#L119), post-OCR alignment, Gate 0 and pool selection. The new batch's `raw_batch/llm_linguistics_summary.json` records 760 fresh documents and 75 validation retries. Replaying normalization on 760 cached records gives 46 rejection returns and one exception. The 713 clean records reproduce the 624 training and 89 held-out rows. The selected prefixes are 312 large-carrier and 312 boutique. The holdout has 49 and 40. Seven holdout records have an unseen template/engine key against this training file. This is primarily an in-generator holdout. The template key is the Jinja ID when present and otherwise the structural engine.

**One intervention did not precede the run.** The currently checked post-OCR alignment source is timestamped after both the raw records and the assembled file. `P1_0724` already contains a phone prefix in the cached address. Reprocessing that corrupted target still raises. Starting from the original address reconstructed from the rendered HTML and applying today's aligner to the stored pages stops at the postal code (31064) and passes normalization. This is evidence for the narrow fix. The 624-document training run cannot demonstrate the effect of regenerating the batch under it. The assembly script catches any normalizer exception as a canonicalization error. This happened once. A general exception needs a separate failure record with the original error class.

### Executable checks

The selected suite produced **223 passed, 2 failed in 96.78 seconds**. Both failures reproduced when rerun separately. All nine tests in [`test_r37_audit_fixes.py`](../tests/test_r37_audit_fixes.py) passed. The new tests cover useful sampler and helper behavior. For example, the six-fix test draws 300 deterministic scenarios and checks option frequencies. It does not render those scenarios through OCR and validate the resulting ownership decisions.

| Failure | Reproduction and interpretation |
|---|---|
| [Jinja template test line 190](../tests/test_jinja_template_engine.py#L190) | The test indexes `billOfLadingNumber` even for intentionally omitted numbers. Seeds 77136, 78632, 78870 and 79703 have no value. Executing the test source in memory with only this check conditional on presence lets the remaining template assertions pass. A proper future regression test should also verify absence of misleading B/L evidence. |
| [Linguistic merge test line 535](../tests/test_r35_llm_linguistics.py#L535) | Seed 1000153 constructs a 136-character mock delivery address. The [validator](../src/document_ocr/synthesis/direct_layout/r35_llm_linguistics.py#L1736) permits 16–135 for that bucket. Substituting `N/S` for the mock's `NORTH/SOUTH` in memory makes the test pass. There is no reason from this result to loosen the validator. |

Neither probe altered the tests on disk. The suite remains red. I used the training venv's Python 3.12.13 with the synthesis venv's site-packages appended for pytest 9.1.1 because the training environment lacks pytest. CPU only for tests, `PYTHONPATH=src`, model hub offline, bytecode and pytest cache disabled, `OMP_NUM_THREADS=2`. The selected test files under `tests/` were `test_r37_audit_fixes.py`, `test_bill_of_lading_r35.py`, `test_r35_validation_gold.py`, `test_training_metrics.py`, `test_html_realizer.py`, `test_jinja_template_engine.py`, `test_r35_llm_linguistics.py`, `test_post_ocr_align.py`, `test_large_carrier_profiles.py`, `test_grpo_rlvr.py` and `test_realizer_grounding_and_multipage_fixes.py`. I ran this targeted suite only.

## 2. Matched real-data results

### What was held constant

Both configurations use the native R35 task, same T5Gemma-2 revision, spatial encoder design, rank 64 rsLoRA, EVA on a training sample, learning rate 0.0001, schedule-free AdamW, 40 warmup updates, smoothing 0.01, gamma zero, effective batch 48 and seed 424. Each uses bucketed shuffling. Interleaving the JSONL does not imply a balanced optimizer batch after sampling. EVA sees different examples. The paths, exposures and comparison limits matter.

| Quantity | v2 | v3+ |
|---|---:|---:|
| Unique SFT records | 1,488 | 624 |
| Large-carrier / boutique | 752 / 736 | 312 / 312 |
| Distinct Jinja IDs or engine fallback | 197 | 172 |
| UAE / Egypt destinations | 927 / 328 | 389 / 129 |
| Compact target token count including EOS, one pass | 1,231,682 | 530,178 |
| Epochs at intermediate / final | 4 / 6 | 10 / 15 |
| Updates at intermediate / final | 124 / 186 | 130 / 195 |
| Presentations at intermediate / final | 5,952 / 8,928 | 6,240 / 9,360 |
| Target tokens presented at final, nominal | 7,390,092 | 7,952,670 |

Although the preparation script's comment at `Scratch/prepare_r37_v3plus_tier3_624.py:169` calls the steps an exact match, 65/130/195 differs from 62/124/186. The new run has 58% fewer distinct examples, each repeated 2.5 times as often. The late comparisons are close in updates but differ by 432 presentations and 7.6% in nominal target tokens. Even a perfectly matched update count would not control repetition or the mix of examples. Replacing v2's 1,488 by 624 while changing the generator prevents a causal comparison of the fixes. A 15-epoch pilot should not be read as a scaling test.

### Rescoring and uncertainty

I read the `generated_text` values in `Scratch/preds_r37_v2_fg0_st{124,186}_{val60,ext89}_{unc,llg}.jsonl` and `Scratch/preds_r37_v3plus_t3_624_st{130,195}_{val60,ext89}_{unc,llg}.jsonl` in the corresponding document order. I used the **current** references for both and [`structured_metrics`](../src/document_ocr/training/metrics.py) on `bill_of_lading_extraction_r35_reduced_direct`, case insensitive. Lists are aligned by the task, then field, relation and category fact counts are pooled separately. Their F1s get equal weight. A malformed response loses all its reference facts. Schema-invalid parseable answers can earn partial credit. See the [earlier metric explanation](r37-independent-audit-2026-12-18.md#21-what-composite-f1-rewards).

| LLG run | Val F1 | Val JSON / schema | Ext F1 | Ext JSON / schema | Pooled 149 | Pooled field / relation / category |
|---|---:|---:|---:|---:|---:|---|
| v2 step 124 | 0.8287 | 57 / 49 | 0.7795 | 82 / 61 | 0.7963 | 0.7715 / 0.8460 / 0.7715 |
| v2 step 186 | **0.8566** | 57 / 52 | **0.8313** | 82 / 66 | **0.8398** | 0.8058 / 0.8900 / 0.8237 |
| v3+ step 130 | 0.8491 | 57 / 50 | 0.7639 | 77 / 52 | 0.7933 | 0.7637 / 0.8384 / 0.7777 |
| v3+ step 195 | 0.8419 | 58 / 47 | 0.7661 | 79 / 56 | 0.7926 | 0.7684 / 0.8510 / 0.7582 |

LLG is the external constrained path. I paired the same bills, sampled document indices with replacement 10,000 times within each panel using NumPy `default_rng(20261218)` reset per comparison, recalculated each pooled F1 from counts and took percentiles of the composite difference. The following differences are **percentage points**, new minus old.

| Comparison | Val difference [95%] | Ext difference [95%] | Pooled difference [95%] |
|---|---|---|---|
| 130 vs 124 | +2.04 [−3.22, +8.86] | −1.56 [−9.81, +7.10] | −0.30 [−5.84, +5.71] |
| 130 vs 186, respective selected checkpoints | −0.75 [−4.15, +3.08] | −6.74 [−12.50, −1.08] | −4.65 [−8.55, −0.83] |
| 195 vs 186, respective last checkpoints | −1.47 [−5.55, +2.80] | −6.51 [−14.15, −0.55] | −4.72 [−10.02, −0.59] |

At the intermediate update comparison there is no clear winner. v2 then improved on both panels, while v3+ plateaued overall and lost category accuracy. These are exploratory document intervals around particular trained systems. They do not measure random-seed uncertainty, control for related forms or compensate for repeated use of these panels. The panels remain development data.

The shared R34/R35 score for v2-186 vs v3+-130 vs v3+-195 is **0.88945 → 0.89153 → 0.88396** on Val and **0.85734 → 0.79742 → 0.79788** on Ext. On the 18 Val records with lower historical geometry similarity it is 0.8970 → 0.8218 → 0.8354. Even at 130, where Val shared edges ahead, the Ext result and the low-similarity subset warrant caution. These are not verified unseen-family cohorts.

### JSON failures explain some of the difference

| Same bills parse in both systems | n | v2-186 | v3+ | 95% difference in points |
|---|---:|---:|---:|---|
| Ext, v3+ step 130 | 74 | 0.8676 | 0.8260 | [−7.73, −1.00] |
| Ext, v3+ step 195 | 74 | 0.8646 | 0.8389 | [−5.11, −0.11] |
| Both panels, step 130 | 128 | 0.8734 | 0.8398 | [−5.74, −1.19] |
| Both panels, step 195 | 129 | 0.8686 | 0.8458 | [−4.03, −0.50] |

The two groups of 74 have different members. Restricting to parseable cases changes which questions the model must answer. It is still useful for separating failed generation from incorrect extraction. Under the deliberately unrealistic substitution of **perfect answers** for malformed outputs only, pooled scores become 0.8785, 0.8549 and 0.8480, respectively. The gap survives even when both systems get perfect credit for every parse failure. This does not predict the result of improving only one system's decoder.

The influence of a single failure can be large. V21 has 20 containers and fails at step 195 in a repeated marks sequence. It loses 40 gold relation facts. Leaving out that one record changes the 195-minus-186 Ext gap by +2.90 points. Other influential failures include V01 and V81. Do not remove them from evaluation. Count complete manifests, errors per bill and lost facts alongside pooled F1.

**Unconstrained runs are not directly interchangeable.** The trainer's Val F1 for v3+ at 65, 130 and 195 was 0.69783, 0.82015 and 0.80135. Its checkpoint state selects 130. The external unconstrained scores at 130 and 195 are 0.80693 and 0.80103 on Val and 0.67700 and 0.72521 on Ext. Only 47/60 external Val outputs are byte-identical to their trainer counterparts at each of those two steps. The external script at `Scratch/eval_r37_v2_gate.py:351–370` requires **both** final prediction files to reuse them. The v3+ run has a final validation file, no corresponding final test file and a `status.json` still marked running. Its logs and trainer state do show completion through step 195. I cannot infer why bookkeeping or final test export stopped. The externally saved Ext runs provide a separate evaluation. The trainer uses a 3,600 length limit, while external generation uses a 2,400 new-token budget, merged adapters and repetition guard. The comparisons above consistently use the constrained branch for both models, with a known older prompt-suffix difference discussed in §7.

### Which decisions explain the loss on comparable outputs?

Use the **intersection of the three JSON-valid sets** (52 Val and 68 Ext). Count TP, FP and FN directly in the official aligned assessment sets, grouping field paths after stripping numeric index notation for selection only. Retain the indices and keys in the compared facts. Each cell below is an F1 unless labeled otherwise. Families overlap, so the rows cannot be added.

| Family on the same 120 bills | v2-186 | v3+-130 | v3+-195 |
|---|---:|---:|---:|
| Composite | 0.8706 | 0.8398 | 0.8482 |
| Party ID fields | 0.7602 | 0.6482 | 0.6532 |
| Party ID type category | 0.6877 | 0.6050 | 0.6073 |
| Delivery agent fields | 0.7066 | 0.5171 | 0.5933 |
| Other party fields excluding IDs and delivery agent | 0.8031 | 0.7729 | 0.7850 |
| Equipment fields including seals | 0.8756 | 0.8836 | 0.8887 |
| Seal numbers | 0.7895 | 0.8102 | 0.8433 |
| Sealing party category | 0.7843 | 0.7778 | 0.5882 |
| Container type category | 0.9170 | 0.9329 | 0.9311 |
| Container size category | 0.9031 | 0.8624 | 0.8605 |
| Placement quantity relation | 0.9023 | 0.8360 | 0.8951 |
| Goods-to-equipment relation | 0.9472 | 0.9480 | 0.9484 |
| Package family category | 0.8745 | 0.8452 | 0.8205 |
| Marks | 0.5169 | 0.4643 | 0.4689 |
| Description | 0.6527 | 0.6109 | 0.5882 |

**A second attribution test used actual v2 predictions, without perfect labels.** I substituted v2's ID arrays in matching existing role/index positions and the entire delivery-agent object (including omission) on jointly parseable bills, then reran matching. Separately I used v2's whole response whenever either checkpoint failed to parse. This last operation also gives up bills v3+ fixed. It standardizes which bills failed, with no oracle selection of the better prediction.

| Pooled 149, v3+ as starting point | Step 130 | Step 195 |
|---|---:|---:|
| Actual | 0.79328 | 0.79257 |
| v2 ID arrays only | 0.80264 | 0.80233 |
| v2 delivery agent only | 0.79676 | 0.79471 |
| Both substitutions | 0.80551 | 0.80385 |
| v2 response on union of parse failures only | 0.81075 | 0.82019 |
| Both substitutions plus standardized failures | **0.82288** | **0.83158** |

This narrows the gap to v2's 0.8398 considerably, particularly at 195. The operation depends on another model, changes list assignment and can break schema consistency. It is a localization test. It should not be deployed as an ensemble rule.

## 3. Checkpoint experiments

### Can the new model generalize to the old and new generators?

I loaded all six checkpoints locally, verified the spatial configuration from their sidecars, and repeated the same token-level calculation on **both generators and both real panels**. Each column holds the inputs and targets fixed. The same v3+ holdout is used on both v2 and v3+. The measured quantity is total negative log-likelihood divided by nonpadding target tokens including EOS. Lower is better. It measures the next token given the correct prefix. It cannot forecast generation F1 on its own.

| Checkpoint | Old synthetic remainder, 70 | New synthetic holdout, 89 | Val-60 | Ext-89 current | Same 160 v3+ training rows |
|---|---:|---:|---:|---:|---:|
| v2-62 | 0.04345 | 0.05844 | 0.10574 | 0.10948 | — |
| v2-124 | 0.02154 | 0.03428 | 0.09115 | 0.10060 | — |
| v2-186 | **0.01842** | 0.03418 | 0.09743 | 0.10688 | — |
| v3+-65 | 0.04281 | 0.04576 | 0.11285 | 0.11161 | 0.02726 |
| v3+-130 | 0.02723 | **0.02991** | 0.11099 | 0.11873 | 0.01210 |
| v3+-195 | 0.02776 | 0.03160 | 0.11475 | 0.12594 | 0.01042 |

**At the selected checkpoints v3+ improves likelihood on the new synthetic sample and loses ground on the old generator and both real panels.** From step 130 to 195 the training sample still improves while all four external panels deteriorate in likelihood, including the new synthetic holdout. Ext NLL is already lower at 65 than either later checkpoint. Training longer on these 624 is a weak bet. The point of the old synthetic control is to show that some loss extends to familiar synthetic layouts under another generator. That observation is compatible with reduced effective training diversity, changed labels and shifted feature frequencies. It does not isolate a single cause.

I obtained the old sample by reapplying today's normalizer to v2's leftover raw records after excluding training IDs. This gives **70 today**, vs 68 using the earlier code. Do not compare the two sample means as a time series. The earlier held-out list was not persisted. I used the same 70 for every row above. Neither synthetic holdout shares an OCR hash or nonempty trimmed uppercased B/L number with either SFT file or the real evaluations. No assertion about latent near-duplicates follows. The v3+ train sample uses sorted `numpy.random.default_rng(20261218).choice(624,160,replace=False)` indices. The updated scratch script selects the first 160, which explains the small difference in training values. The recorded v3+ holdout and real NLLs reproduce.

On the exact same new synthetic holdout, mean loss on party ID **value tokens including type values** falls from 0.09013 at v2-186 to 0.02804 at v3+-130. On Val it moves 0.15102 → 0.16445, and on Ext 0.18203 → 0.17680. Value-token loss alone misses whether the decoder will start an extra object or omit a role. That motivated the next experiment.

### Can it stop after the correct first identifier?

For every reference party with one or more identifiers, I serialized the true compact R35 target and a diagnostic variant changing only whether a second identifier follows the first. For a singleton I duplicate the first object in the alternative string. A multiple-ID list gets truncated to one for the alternative. The alternative is only used to locate the first divergent token. **No alternative or future ID is supplied to the model.** For all 300 real and 163 held-out synthetic ID-bearing roles the alternatives differ between the token ending the quoted value (`"`) and the token that closes the object and opens another (`"},{"`). I compared the two raw logits at that index under the true prefix. I also checked whether either token was the vocabulary-wide top choice. No grammar masking, sampling, or earlier generation error enters this forced choice. This is diagnostic inference using known prefixes. Running it requires labeled examples.

| Panel and decision | Eligible | v2-186 wrong preference | v3+-130 | v3+-195 |
|---|---:|---:|---:|---:|
| Real, should stop | 261 | 6 | **63** | **61** plus 2 ties |
| Real, should continue | 39 | 31 | 19 | 18 |
| New synthetic, should stop | 117 | 0 | 2 | 3 |
| New synthetic, should continue | 46 | 21 | 6 | 5 |
| Real shipper only, should stop | 92 | 1 | 34 | 26 |

The median correct-minus-alternative logit margin on real singleton roles falls from 8.625 to 3.188 and 3.938. At 130 it falls on **257/261** of the same singleton decisions. At 195 it falls on 252/261. The wrong continuation token is the outright top token on 5, 60 and 57 real singleton decisions respectively. This is strong evidence for an overcorrection in the model's willingness to continue an array. It cannot be explained entirely by upstream JSON damage or earlier miscopied IDs. The much smaller error on synthetic singletons and strong improvement on synthetic multi-ID roles show that simply adding more triples of the current form would not target the real failure.

I repeated the comparison for delivery-agent presence by removing the role or inserting a minimal name-only object in the alternative. The first different token can be a closing delimiter before the next key. As there are other possible continuations, the test concerns the preference between two serialized paths. It is distinct from final role accuracy.

| Panel | Correct action | n | v2-186 wrong | v3+-130 wrong | v3+-195 wrong |
|---|---|---:|---:|---:|---:|
| Real | Include agent | 91 | 5 | 36 + 1 tie | 26 + 3 ties |
| Real | Omit agent | 58 | 5 | 23 + 1 tie | 15 |
| New synthetic | Include agent | 38 | 0 | 10 | 5 + 1 tie |
| New synthetic | Omit agent | 51 | 2 | 27 | 4 |

Unlike the identifier result, the agent decision also struggles **within** the new generator at step 130. At 195 it recovers substantially on synthetic while remaining weaker on real. Training it to predict more agents would also need to account for the false positives.

**Replay details.** I used the local RTX 4090, the training venv, cached `google/t5gemma-2-270m-270m` at `7c38f16641f455ef0685b18431faf1b17722d5a1`, BF16 SDPA, merged PEFT, model-specific FP32 spatial sidecar, evaluation mode and no gradients. Inputs used the resolved empty suffix, 6,140 tokens per page and 19,200 overall. I used `Scratch/eval_r37_v2_gate.py:load_ckpt`, `Scratch/benchmark_v25_500_gpu.py:build_examples` and `eval_nll_split`, batch one for likelihood and forced decisions. I checked the tokenized canonical labels against the labels passed to the collator. The forced probe retained the prefix through the last comparison position in each example and used the corresponding raw decoder logits under teacher forcing. Strictly higher alternative logits count as wrong and ties are reported separately. An initial high-memory run was stopped and rerun with periodic CUDA cache release. No model parameters changed.

### When does the divergence start?

The stop error already appears after the first roughly 3,000 presentations. This makes the forced decision useful for comparing two future builds before a full decode. This observation is retrospective. Check its predictive value prospectively and keep both directions of error.

| Decision under the reference prefix | v2-62 | v3+-65 | v2-124 | v3+-130 | v2-186 | v3+-195 |
|---|---:|---:|---:|---:|---:|---:|
| Real singleton, prefers another ID / 261 | 4 | 44 | 7 | 63 | 6 | 61 |
| Real multiple, prefers to stop / 39 | 38 | 26 | 31 | 19 | 31 | 18 |
| New synthetic singleton, prefers another / 117 | 0 | 1 | 0 | 2 | 0 | 3 |
| New synthetic multiple, prefers to stop / 46 | 36 | 17 | 21 | 6 | 21 | 5 |

The counts exclude ties. On the fixed 160 training rows, agent presence/absence errors fall from 40/75 and 26/85 at 65 to 7/75 and 22/85 at 130 and **1/75 and 0/85** at 195. At 195 all 266 training singleton and 58 multiple-ID preferences are right. The model clearly has the capacity to fit these decisions on this sample.

### Free generation on the new synthetic holdout

I also generated fresh predictions at **v3+ step 130** on all 89 unused rows above. Same merged model and resolved prompt, external `greedy_decode`, sorted batches of eight with no target tokens, R35 grammar, repetition guard and 2,400 new tokens. Longest input was 7,044 tokens. Peak allocated CUDA memory reported by PyTorch was 3,420 MiB. I scored in memory.

| Synthetic holdout | n | Field | Relation | Category | Composite | JSON / schema / exact canonical |
|---|---:|---:|---:|---:|---:|---:|
| All | 89 | 0.9224 | 0.8991 | 0.9090 | **0.9102** | 87 / 78 / 7 |
| Large carrier | 49 | 0.9321 | 0.8855 | 0.9049 | 0.9075 | 49 / 42 / 5 |
| Boutique | 40 | 0.9109 | 0.9127 | 0.9134 | 0.9123 | 38 / 36 / 2 |
| Egypt | 18 | 0.9317 | 0.9290 | 0.9465 | 0.9357 | 18 / 16 / 0 |
| UAE | 58 | 0.9145 | 0.8632 | 0.8974 | 0.8917 | 56 / 50 / 7 |
| Container information present | 74 | 0.9348 | 0.9255 | 0.9184 | 0.9263 | 74 / 71 / 7 |

Only seven responses match the complete reference field set. Field F1 for identifiers is 0.8759, agents 0.6243, equipment 0.9314, placements 0.8991 and marks 0.8932. Both malformed answers lie in the no-equipment group. This supports a transfer problem on IDs and marks alongside difficulty learning agent decisions even on synthetic data. The earlier v2 result of 0.9750 was on **different** 68 unused bills with different difficulty, sample construction and checkpoint. The two numbers cannot isolate a change in generalization. For direct cross-checkpoint comparisons use the same-column likelihood and decision probes above. Neither synthetic country row estimates real production accuracy.

## 4. Parties and attribution

This revisits §§6–7 of the earlier audit. Unless specified, triples below are v2-186, v3+-130, v3+-195. Counts of real examples use the current 149. Synthetic comparisons use the actual training files, after all filters. Relative source names for rendering and sampling refer to `src/document_ocr/synthesis/direct_layout/`. Gold policy references refer to [r35_validation_gold.py](../src/document_ocr/labeling_agents/r35_validation_gold.py).

### Extra identifiers usually have evidence somewhere on the page

I compared the multiset of (type, case-insensitive value) at each gold role and list index on the 120 jointly parseable bills. A missing role contributes an empty list. This diagnostic can penalize notify reordering. Official aligned results in §2 reach the same direction of conclusion. I distinguish recovered items from a completely correct list.

| Reference and outcome | v2-186 | v3+-130 | v3+-195 |
|---|---:|---:|---:|
| 201 roles without IDs, any ID supplied | 21 | 31 | 29 |
| Total IDs supplied to those roles | 22 | 41 | 43 |
| 214 singleton roles, correct item present | 163 | 157 | 156 |
| Singleton, entire list right | 160 | 121 | 117 |
| Singleton, more than one predicted | 6 | 41 | 44 |
| Of 73 singleton shippers, more than one | 3 | 24 | 15 |
| Of 89 singleton consignees, more than one | 3 | 14 | 26 |
| 30 multiple-ID roles, items recovered out of 64 | 22 | 26 | 28 |
| Multiple, entire list right | 3 | 2 | 4 |

There is a real improvement in multiple-ID recall. The cost on more frequent singletons overwhelms it. An unconditional cap of one would itself break 39 roles in the real set and would undo genuine progress.

To inspect the excess, take the larger **129 bills parseable at both 186 and 195**, independently of 130. Of 229 singleton roles, 48 get multiple entries at 195. The first is already exactly right in 36. Another six contain the right item later. Six never recover it. In 19 of the 21 Ext cases the first labeling pass and the independent blind pass agree on the singleton. This weakens the explanation that the model is simply recovering unannotated real IDs, though it does not exclude individual reference errors.

Subtract the one matching item where available. Of the 74 remaining entries, 30 match a value on another gold party, 13 repeat the current value under a different type, ten repeat or reformat the same typed value, two are 19-digit ACIDs (Val 6 and 32), 18 have other OCR support and one lacks a literal normalized match. For this attribution, normalize values to uppercase alphanumerics and look for the candidate in the document. These classes describe possible sources. Matching a shared value does not establish where attention was directed. **In 47/48 cases all output values can be grounded somewhere.** A document-wide dictionary or copy penalty is poorly suited to this error. The missing decision is whether the evidence authorizes that additional typed value for this role.

### What the generator changed

[Sampler lines 818–898](../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L818) add extra IDs, including on already populated pairs. This greatly improves nominal support. It also changes the odds of continuing the list and the relationships between values.

| Accepted data | v2 | v3+ | Real |
|---|---:|---:|---:|
| Multiple among ID-bearing parties | 265/2,966 | 283/1,229 | 39/300 |
| Three-ID parties | 0 | 77 | 5 |
| Multiple roles with nonoverlapping values available to the position probe | 233 | 264 | 18 |
| Out of OCR order on that subset | 0 | 47 | 0 |
| Spread out under the all-ID test below | 0 | 139 | 8 |

For each real multiple role I looked for at least one accepted training party with the same role/index and unordered type multiset. With **today's** references the number unsupported falls from **23/39 to 5/39**. The first audit reported 21/39 for v2. Reversing just the GSTIN corrections on the V70 and V73 two-ID shippers recovers that earlier number. Extend the key by one bit indicating whether two normalized values coincide or one is a substring of the other. The unsupported count becomes **25/39 vs 21/39**. The latter misses 18 of 19 real roles with overlap. The support test uses the full set of roles, with literal location requirements applied only for the position probe. Real shippers exhibit the overlap in 10/26 cases against just 1/122 new training shippers. Among shipper IER+TIN pairs (importer/exporter registration and tax identification) it occurs in four of five real cases and none of eleven new training examples. A registration number derived from a tax number presents a different extraction problem from two independent random strings.

This distinction is visible in predictions. On the common 120 bills, 15 multiple-ID roles have overlapping values and 15 have disjoint ones. The overlapping group recovers 10 → 12 → 14 of 34 items but only 0 → 1 → 1 complete lists. The disjoint group recovers 12 → 14 → 14 of 30 items and 3 → 1 → 3 complete lists. Improving single-item recall cannot substitute for recognizing the entire typed set.

The shuffle at `r35_scenario_sampler.py:896–898,3095–3102` also matters. Some rendering paths print IDs in a different order from the supervised array. For the disjoint, locatable subset above, compare first literal OCR positions in native page/region order with array order. An inversion is evidence of a serialization mismatch. It can add uncertainty for an autoregressive decoder even if the scorer subsequently aligns the items. In a separate literal occurrence check all 1,589 new training ID entries have a single hit, against 339/344 real entries. High literal recoverability does not solve ownership.

The [coverage screen](../scripts/screen_r35_decision_coverage.py#L466) uses only the first two IDs and independently minimizes the vertical and index distances on a common page. A close match should require a single simultaneous choice of occurrences for **all** entries. Enumerate one occurrence per value on a common page, require a span of at most four region indices and 0.05 normalized vertical distance on the same tuple. Otherwise classify as spread. This changes 134/264 to 139/264. For example, `P1_0137` consignee regions 62, 63, 19 and `P1_0194` shipper regions 72, 73, 21 pass a first-pair test while the third is remote. The new generator does now teach spatial separation. More distant IDs alone are unlikely to resolve the problem.

**Implication.** Keep true pairs and triples. Vary related values, ownership and repetition together. Pair an additional ID under a header for the current party with the same ID under a different party, in a customs block or repeated as a reference. Supervise deterministic array order using the intended policy. Track singleton specificity alongside multiple recall, including exact lists. Randomly increasing the prior for extra IDs creates the wrong incentive.

### Captions, bank attribution and customs context

The GSTIN and commercial registration fixes are visible in the [labeling instructions](../src/document_ocr/labeling_agents/r35_validation_gold.py#L1264) and `html_realizer.py:707–721,750–756,1797–1803`. Using the screen's adjacent GST/GSTIN and CR No. patterns, I found five GST/GSTIN examples labeled TRN and 35 commercial-registration cases in the corresponding checks. Applied to v2 the same patterns find eight GST/GSTIN examples across three types and 27 of 130 CR hits labeled OTHER. For UAE consignees, counts for a 15-digit `100…3` pattern typed TRN/VAT/TIN changed from 14/165/400 to 132/54/14. This is a material shift in the intended direction. A value's shape alone does not determine the correct mapping when captions differ.

There are remaining conflicting examples within OTHER. In a format-versus-caption audit 11 of 49 have conflicts, including seven DUNS-shaped values labeled as LEI in print, two in the opposite direction and two SWIFT values printed as DUNS. In `P1_0308` the same value appears with DUNS and SHIPPER LEI CODE. In `P1_0290` and `P1_0395` bank SWIFT values are given DUNS captions. Trace the bank construction at `r35_scenario_sampler.py:1555–1556` and distractor selection around line 2881. A common output enum does not make the captions interchangeable. Retain the latent subtype until every rendering and distractor decision has been made.

The screen's bank count (27/52 on its reported slice) uses a wider event than the one identified in the first audit. [Screen lines 500–519](../scripts/screen_r35_decision_coverage.py#L500) and `r35_scenario_sampler.py:3082–3087` admit variants with a bank or a missing party, and `html_realizer.py:5880–5911` can render a notify caption instead of an importer caption. A narrower test requires ACID in OCR, BANK in the consignee name, a nine-digit notify[0] TIN and an OCR match for `IMPORTER[A-Z]{0,20}<that TIN>` after retaining uppercase alphanumerics. This intentionally high-specificity test finds **3/1,488 → 0/624 vs 7/149**. The real cases are Val 20 and Ext zero-based 7, 30, 57, 74, 76 and 87. The number putting the correct type and value exclusively on notify is 2 → 1 → 1. In a separate four-case missing-consignee variant it is 2 → 2 → 0. Zero exact matches in the synthetic train file does not imply zero bank documents. Three French bank examples (`P1_0170`, `0191`, `0490`) also illustrate the English substring test's blind spot.

I replayed `run_r35_deterministic_gate` with the pinned registry on the seven real examples. Erasing the importer ID produces seven warnings. Moving it onto the bank instead produces **zero**. [Lines 778–802](../src/document_ocr/labeling_agents/r35_validation_gold.py#L778) pool the permissible owners, losing the role distinction expressed by the prompt at lines 1273–1280. This is a concrete policy validation gap and a reason to challenge attribution even when every literal is present.

### Copy boundaries, repetition and omission

I reused the [earlier six-character probe](r37-independent-audit-2026-12-18.md#62-a-specific-overcorrection-in-nameaddress-generation). Require six alphanumerics on each side, then look for the normalized name tail and address head adjacent inside one OCR region. Inspect the literal separator. An occurrence elsewhere on the bill can trigger the test. For repeated contacts compare the consignee and first notify when the names repeat explicitly and at least one contact exists, excluding a bare `sameAs`.

| Evidence in the files | v2 training | v3+ training | Val + Ext |
|---|---:|---:|---:|
| Same region at the boundary | 24/5,020 | 105/2,013 | 21/487 |
| Whitespace alone | 0/5,020 | 69/2,013 | 13/487 |
| Closing parenthesis at that boundary | 0/24 | 0/105 | 7/21 |
| Repeated name, exact contact equality | 28/433 | 87/126 | 29/33 |
| Repeated name, identical phones if **either** side has phones | 78/417 | 81/114 | 28/32 |

The phone denominator in the first audit required both sides. Under today's either-side definition, v3+ has 81 equal, six differing with both populated, 18 consignee-only and nine notify-only. The real split is 28, zero, zero and four. The fix is meaningful. It still makes the wrong direction of omission common in this comparison. [Renderer lines 2074–2083](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L2074) join using a space with probability 0.85 when a name already ends with a parenthesis and 0.84 otherwise. This does almost nothing to create the missing name form. The entity itself must sometimes carry the relevant suffix.

On the shared 120 bills, exact case-insensitive recovery of **both** name and address rises 1 → 2 → 3 out of 16 at a shared boundary. Elsewhere it falls 246 → 213 → 224 out of 377. For 24 pairs with alphanumeric-equivalent names and identical nonempty contacts, both contacts are correct 12 → 13 → 9 times. On all 149 I found 13 named non-shippers lacking an address. Supplying an address falls 8 → 2 → 3, but losing the whole party goes 4 → 9 → 5. Exact name with no address goes 1 → 1 → 4. A measure of “no address” alone would reward deleting the party.

**A retained country can lose its evidence.** The sampler copies a consignee into notify (`r35_scenario_sampler.py:1607–1639`), then separately permits dropping the consignee address (1742–1753). [Linguistic merge lines 917–925](../src/document_ocr/synthesis/direct_layout/r35_llm_linguistics.py#L917) and 2125–2133 can reuse an address with the country omitted while notify still carries `country`. Follow `html_realizer.py:2125–2128` and the explicit evidence requirement at `r35_validation_gold.py:1251–1255`. In eight of twelve addressless-consignee repeat cases I found no country evidence attached to the notify address. Check `P1_0085`, `0156`, `0221`, `0333`, `0359`, `0453`, `0615`, `0671`. The clearest are `0359` (Dubai only) and `0221` (Alexandria only), with no corresponding country anywhere. The other six have incidental evidence elsewhere. A global search risks passing a port country as proof of a party country.

### Delivery agent

On the same 120 bills the 74 positive cases yield 71 → 53 → 60 hits. The 46 negatives yield 3 → 22 → 11 false positives. A simple change in prevalence cannot describe both movements. The training prevalence hardly moved, from 706/1,488 to 297/624 (real 91/149). The early and late margin probes suggest some of the decision is learned late.

For each document I tested for any of the 14 [renderer headings](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L1251) in normalized OCR, ignoring case and non-alphanumerics. This intentionally tests a lexicon the synthetic process knows. It does not identify a real agent by itself.

| Heading appears | v2 | v3+ | Val + Ext | R34 real |
|---|---:|---:|---:|---:|
| Agent labeled | 697/706 | 290/297 | 42/91 | 132/286 |
| Agent absent | 233/782 | 99/327 | 1/58 | 3/314 |

Of the 42 positives, 17/29 are Val and 25/62 Ext. All 99 new negative heading hits are Jinja, 29 explicitly marked empty. Real cues include variants like “destination agent” outside the inventory. Where the first eight normalized address characters identify a unique OCR region, a first-page position at x ≥ 0.47 and 0.33 ≤ y < 0.67 occurs on 19/706, 4/297 and 15/91 respectively, using all positives as denominators. In the 186/195 parseable comparison the agent is found in 13 vs eight of those 15. This spatial slice is exploratory. The heading imbalance predates v3+, so it is a plausible contributor to persistent transfer difficulty, insufficient by itself to explain the new regression. Test the decision on occupied and empty blocks under the **same** headings, with legitimate forwarder and carrier blocks nearby and more varied positions.

## 5. Equipment and goods

### Coverage changed materially

I reused the [earlier count definitions](r37-independent-audit-2026-12-18.md#51-the-real-labeling-task-and-the-generated-task-disagree) and [current screen](../scripts/screen_r35_decision_coverage.py#L289). For a bill with containers, sum the positive, present declared package quantities and separately sum those on placements. “Different” covers positive unequal sums. Its nested subset has at least one declared level equal to the placement sum. These are diagnostic signatures only. Adding outer and inner units is generally meaningless as a business quantity.

| Accepted evidence or target | v2 | v3+ | Real |
|---|---:|---:|---:|
| Equal | 1,254 | 443 | 108 |
| Only rows have quantities | 0 | 23 | 9 |
| Different, nested | 0 | 61 | 5 |
| Different, other | 0 | **0** | **5** |
| Declared quantity only | 9 | 7 | 2 |
| Neither | 13 | 14 | 0 |
| No labeled container (c0) | 212 | 76 | 20 |
| Some but not all placements have quantities | 0 | 0 | 1 |
| Three or more containers, positive declared sum divisible by three | 479/485 | 53/205 | 14/28 |
| Two containers, positive declared sum even | 91/91 | 24/44 | 9/17 |
| Median gross kg per container at five or more | 5,135 | 21,700.6 | 25,170 |
| Mixed size/type bills | 0 | 29 | 2 |
| Leading zero in equipment serial | 0/4,352 | 147/1,980 | 10/405 |
| Missing shipment gross | 0 | 28 | 6 |
| c0, fewer than 3,000 OCR characters without the screen's vehicle cues | 10/212 | 30/76 | 11/20 |
| c0 with weight above 28 t or volume above 68 m³ | 0 | 13 | 10 |

I used the current screen's broader VIN, CHASSIS, VEHICLE, AUTOMOBILE or RO-RO exclusion in the short c0 row. This gives ten v2 cases vs eleven under the earlier VIN/CHASSIS-only definition. The parity and weight changes remove powerful shortcuts. Keep them. Some carrier specialization undoes intended upstream diversity. [Large carrier profiles lines 704–705](../src/document_ocr/synthesis/direct_layout/engines/large_carrier_profiles.py#L704) assign a new bill number even if missing upstream. Lines 732–736 draw replacement serials from 100000–999999. Those replacements cannot begin with zero. Audit **after** the engine and again after acceptance, by pool and form. Blanket oversampling to compensate upstream would concentrate the rare states in other pools.

### A specific missing branch explains all five non-nested differences

I went back from the target counts to the original regions. The R35 [equipment policy](../src/document_ocr/labeling_agents/r35_validation_gold.py#L1319) permits normalization of punctuation but forbids repairing letters or digits. I checked the suspect row against the identifier pattern and the repository's `is_valid_iso6346` check. In every case the difference exactly equals a printed row associated with a malformed or checksum-failing equipment identifier. The reference keeps the directly printed aggregate and omits the unrepresentable link. This is a more specific explanation than the first audit's “different counts” category.

| Ext slot | Printed aggregate | Sum on retained placements | Excluded row | OCR candidate |
|---|---:|---:|---:|---|
| V27 | 10 | 9 | 1 | `BMOU12B2580` |
| V32 | 136 | 128 | 8 | `DESU2896707` |
| V38 | 2,250 | 1,125 | 1,125 | `ECNU2180144` |
| V59 | 19,800 | 18,810 | 990 | `O0CU7022717` |
| V78 | 73 | 36 | 37 | `APHU 692374-4` |

At step 195 the decoder emits the excluded or altered additional equipment as both parent and placement **in all five**. The four parseable outputs at 186 and the four at 130 each do it in four of four. On V32 step 130 also assigns 136 to the row for eight. This is a repeated model decision backed by direct examples. It does not imply that every unseen discrepancy will have this explanation.

The [sampler lines 2431–2443](../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L2431) construct placements from the valid equipment array, either all quantified or all unquantified. See also [batch handling lines 1251–1252](../scripts/run_pillar1_validation_batch.py#L1251). Random disagreement between unrelated totals would teach the wrong lesson. Preserve a latent physical manifest, vary whether a specific printed ID survives OCR as valid, and derive the legal answer from the observed evidence. Keep shipment-level evidence stable, exclude the invalid parent, its link and dependent fields, and retain every independent valid row. If another unambiguous valid occurrence survives, apply the policy to that evidence. Separately vary missing counts on **valid** rows to cover partial assignments. Test support against normalized candidates after OCR and after input truncation.

The new nested branch has its own narrower pattern. In all 61 cases the second level is an integer multiple of the first by 4–40 and the placements track the first/second level in 34/27 cases. All five real nested comparisons allocate the first level and fall outside that generated family, including generic and specific descriptions at equal counts. Vary the linguistic relationship, units and order. The unit governing each equipment row must remain identifiable. Labeling every disagreement as nested will miss the five cases above.

### What transferred on actual bills

I required exact multiset agreement on both the declared numeric quantities and the list of (equipment ID, quantity or absent) placements. This ignores package family, so it is easier than a completely correct manifest. Malformed JSON cannot pass. For relation errors I used the symmetric difference of the aligned relation sets. Counts include all 149.

| Reference | n | Both right 186 → 130 → 195 | Relation FP + FN 186 → 130 → 195 |
|---|---:|---|---|
| Rows only | 9 | 0 → 1 → 3 | 38 → 28 → 28 |
| Nested | 5 | 0 → 0 → 1 | 24 → 2 → 20 |
| Other difference | 5 | 0 → 0 → 0 | 26 → 58 → 16 |
| Aggregate only | 2 | 0 → 0 → 0 | 9 → 9 → 9 |
| Equal | 108 | 82 → 74 → 72 | 49 → 117 → 138 |
| c0 | 20 | 5 → 6 → 5 | 25 → 35 → 12 |
| All | 149 | 87 → 81 → 81 | **171 → 249 → 223** |

For the 19 formerly absent rows-only or different bills, 15 → 17 → 19 parse and relation errors move 88 → 88 → 64. On the same 15 parseable throughout they go 42 → 68 → 38. On the much more common equal subset, 6 → 60 → 82 of the errors are reference relations lost on malformed generations. On its 90 jointly parseable bills the errors are 32 → 43 → 44. There is local progress on rare states and real cost elsewhere. Comparing the rare states alone overstates the improvement. Comparing total relation error alone obscures the progress.

For the six real missing-gross cases the model still supplies a gross in 6/6 → 4/5 → 6/6 parseable outputs. V23, V25 and V57 have equipment weights without a shipment gross. In `r35_scenario_sampler.py:2451–2464` the row-measure branch requires shipment gross to be present. Dropping gross from an otherwise empty measurement area cannot teach the model to resist printed row weights.

### Where the rendered evidence still disagrees with supervision

The following checks use accepted record IDs, rendered HTML and stored OCR. They distinguish actual contradictions, ambiguity, and physically inconsistent simulation. The latter can distort realism even when transcription is correct.

1. **Aggregate-only package counts appear in the equipment rows.** [Continuation renderer lines 717, 740 and 811](../src/document_ocr/synthesis/direct_layout/flow_continuation_renderer.py#L717) use the shipment package string when a row lacks its own quantity. This happens in six of seven aggregate-only bills, `P1_0088`, `0137`, `0212`, `0358`, `0422`, `0613`. In `0137` each of six rows says `181 PLTS` and the grand total is 181. In `0358` 1,818 appears on both rows. These examples actively train the extractor to ignore apparent row evidence. The words-for-total path is separately restricted to equal mode around sampler line 3196.
2. **Omitted or nested package family can still be signaled incorrectly.** Eleven of 16 missing-family records print `PKGS`, including all eight multi-container cases in that group. See `html_realizer.py:1634–1637,4878–4879`. A populated package noun should be distinguished from an empty generic column heading. A further 17/61 nested bills use a plus sign between levels, for example `P1_0404`. Addition and containment are different readings. These require explicit cue and policy adjudication rather than relabeling from a substring.
3. **Setpoints disappear.** In 10/34 bills with temperature targets, covering 61/159 container setpoint labels, I could find no corresponding signed or unit-bearing evidence in HTML or OCR. Check `P1_0137`, `0146`, `0263`, `0280`, `0421`, `0440`, `0495`, `0534`, `0562`, `0635`. [Continuation renderer lines 798–801](../src/document_ocr/synthesis/direct_layout/flow_continuation_renderer.py#L798) construct the temperature cell, but 830–852 use the slot for measurements in one branch. See also `html_realizer.py:6044–6071,6091–6121`. Checking that a temperature object was sampled fails to catch this. Require a supported value, sign, unit and scope, or explicit permitted sharing across rows.
4. **Freight status is supplied by the renderer.** In [the freight schedule](../src/document_ocr/synthesis/direct_layout/flow_continuation_renderer.py#L674), `ctx.frt_arr or "PREPAID"` produces 10–16 repeated payment entries when the target omits the arrangement. Seven of 72 omissions are affected, `P1_0003`, `0058`, `0231`, `0266`, `0353`, `0358`, `0600`, including two of 23 place-only records. Held-out `0738` is affected too. This is a deterministic defect. If a line-item arrangement is meant to differ from the shipment arrangement the scope needs to be explicit. The targets here omit the printed arrangement entirely.
5. **Assigned weights can contradict the generator's own physical model.** Two of six VGM examples give less mass than cargo, `P1_0398` (20,418.3 kg vs 28,000 kg) and `0412` (21,778 kg vs 22.08 t). Trace `r35_scenario_sampler.py:1205–1210`. I also replayed the 624 manifest seeds with phrase bank and overrides as in `scripts/run_pillar1_validation_batch.py:152–179`, checked the corresponding labels, and examined the per-equipment measure options used for rendering. Of 1,277 rows in 203 bills with such measures, 141 exceed 28 t, 85 exceed 68 m³ and 81 bills contain at least one of the two. For example, `P1_0017` has 37,438 kg and `P1_0363` 90.60 m³ on a row. Those thresholds come from the simulator around lines 1937–1940. This check makes no claim about legal limits. The later independent partition at `_partition_measure_across_containers` (442–465, 2463–2474) can undo the earlier bounds. The row counts describe rendering inputs. They do not prove every digit survived OCR. Reuse one coherent allocation for row weights, totals, volumes, tare and VGM, then decide separately which are printed.

The row-count, temperature and freight defects alone justify holding the next large build. Eligibility must survive **all** rendering branches including continuation pages. A schema-valid object and a successful global lookup do not guarantee this.

### Zero equipment, seals and marks

For c0 the new generator includes 19/76 bills with a valid-looking reference distractor (six U, seven J, six Z). Actual labeled container IDs in this comparison use U. The real c0 set has zero hits under the screen's candidate expression. This is a useful stress case but leaves a much more basic failure.

| Outcome on 20 real c0 bills | v2-186 | v3+-130 | v3+-195 |
|---|---:|---:|---:|
| Parses and has neither predicted parent nor placement | 7 | 7 | 8 |
| Malformed | 4 | 2 | 3 |
| Parses and predicts either | 9 | 11 | 9 |
| Distinct predicted IDs per bill, summed | 14 | 21 | 12 |
| Found in normalized OCR | 1 | 1 | 1 |
| Passing checksum | 2 | 3 | 1 |

The single apparent match is the same ambiguous V45 case. These two candidate checks overlap. The dominant problem is generating equipment **without a supported candidate**. Evaluate at least four distinct cases, covering no candidate, a valid unrelated reference, one invalid row among good rows, and true equipment with displaced or split IDs. Test both parent and placement. If later exploring inference constraints, measure candidate recall on valid OCR split across regions and pages first. A restrictive candidate rule can silently delete legitimate rows.

Seal-number performance is the strongest encouraging sign. On the common 120, among 296 literally matchable reference (equipment, seal) associations, exact recovery rises from 235 to 252 to 257. When the nearest matching regions in linear OCR order are over two indices apart it rises from 73 to 86 to 93 out of 104. This keyed result supports the aligned field gain in §2. **Sealing party** is a separate attribution and deteriorates late. The size decline is also concentrated in examples worth inspecting, including V11 with unsupported size assignments around HICU equipment and Val 40 with `6 X 20 FCL`. A correct seal does not certify the other equipment attributes.

For marks, use a case-insensitive multiset by bill of single whitespace-free strings with at least one digit. The training count moves from 12/1,957 to 141/835 under this definition against 33/200 real. Of 12 → 28 → 23 such predictions, 4 → 11 → 9 match the 33 references. The aggregate share looks close. **Sixteen of the 33** are on two bills, V04 and V25 with eight each, and none of these sixteen are recovered in this check. The short-code branch at `r35_scenario_sampler.py:2137–2158` generates one to four. Long lists of similar codes, where to stop and what belongs to each list deserve a separate test.

## 6. Screens and counterfactuals

### What a successful filter run does and does not guarantee

I applied controlled wrong labels to the accepted training examples **in memory**, one intervention at a time, keeping the OCR fixed. I canonicalized with the R35 task and ran [the actual R35 Gate 0](../scripts/run_pillar1_validation_batch.py#L1148) with pages present, including its verbatim audit. I counted a pass only when the missed list was empty. These are deliberate adversarial checks of detector sensitivity. **They do not estimate the rate of corrupt training rows.**

| Change to the target, with no change to the input | Passed / eligible |
|---|---:|
| Exchange two unequal placement counts | 183/183 |
| Replace first available placement count with 888777 | 527/527 |
| Replace goods gross value with 888777 | 596/596 |
| Change a different first package family to CRATE | 586/586 |
| Change a first non-passport shipper ID type to passport | 489/489 |
| Exchange distinct shipper and consignee names | 609/609 |
| Exchange prepaid and collect | 520/520 |
| Swap complete shipper and consignee ID arrays | 27/364 |
| Swap only the first IDs between those roles | 38/364 |
| Change first attributed seal to CARRIER or, if already CARRIER, SHIPPER | 16/68 |

The caption guards catch many owner and seal changes. The first seven rows expose checks that cannot distinguish the altered records. In a separate end-to-end pass through [the full normalizer](../scripts/build_r35_donor_free_dataset.py#L112) on the first 48 records, the altered cases accepted included 14 allocation swaps, 45 gross changes, 44 family changes, 33 ID-type changes, 47 name exchanges and 38 payment flips. These are surviving mutation counts. Eligibility differs by field. For example, in the full-file CRATE test four of 590 changes already failed schema validation, leaving 586 for Gate 0. In particular, `_audit_gate0_r35` checks package quantities against a normalized string for the entire bill. It does not check each placement quantity at its own row. A separate seal keyword anywhere can also satisfy some party checks.

**Two checks with similar names have different reach.** [The blueprint helper](../src/document_ocr/synthesis/direct_layout/blueprint.py#L175) now allows column-based reconstruction. With the same targets, adding pages to its raw-text-only check reduces documents flagged from 369 to 38 of 1,488, 129 to seven of 624, and 51 to six of 149. Reduced flag counts do not measure added acceptance precision. Its word fallback at lines 219–222 looks for uppercase alphabetic words in lowercase normalized text (34–35). It also iterates `sealNumbers` at 252, the old representation. The R35 batch helper separately checks structured seals. Fixing the blueprint helper alone cannot close the gaps in the table.

### Interpreting the PASS

I reproduced `Scratch/screen_tier3_624_llm.json`'s PASS with no warnings. The same code on v2 gives 14 veto failures and three warnings. The count of multi-family declarations that sum across units to the placement total falls from 41 to zero. Single-container quantities with digits absent from the OCR digit stream fall from five to zero. That is consistent with the conditions at [screen lines 620–725](../scripts/screen_r35_decision_coverage.py#L620). It means that the tested zeros and thresholds clear. Several important conditions are only counted, or use proxies.

- Real-reference transitions still absent in training number six distinct, 12 occurrences of 14,213. They include ending after `numberOfOriginals`, packages directly to net weight, forwarding agent name to contact, two notify `sameAs` continuations, and loading port to place of delivery. The same screen on v2 with today's references gives 28 missing types and 45 occurrences, consistent with the earlier audit's split of 14 + 31 by panel. These counts use per-document transition sets, so repeats of a transition within one document count once. A transition count cannot verify whether the right value or party follows.
- Partial placement quantities and non-nested differences remain zero. The test for printed quantities checks global digits and the screen accepts the six aggregate-only counterexamples above.
- The country heuristic at lines 212–223 calls 133 training documents Egyptian. Generation metadata says 129. Four UAE and one Thailand example enter and one Egyptian example drops out. Use recorded destination for generated data. Keep role, cue and corridor as separate variables.
- The revised asymmetry, bank, position and contact counters require the denominator and scope qualifications in §4. In particular, a row that passes a broad bank test may have none of the ACID/TIN evidence in the narrow test.

### A second look at realism

`Scratch/realism_tier3_624_llm.json` reports 0.8925 spatial AUC and 1.0000 text AUC using only the first 400 candidate rows. The supplied `realism_before_v3.json` uses a 182-record v3 sample. I used the original 1,488 rows for the v2 baseline. I reran [evaluate_realism](../scripts/screen_r35_realism.py#L214) on each whole training file against the same 149 real bills using scikit-learn 1.9.1 in an isolated offline environment. The spatial estimator is standardized logistic regression with C=0.5. Text uses masked unigram/bigram TF-IDF, minimum document frequency five, up to 3,000 features and logistic regression with C=1. Each uses the script's five-fold splits. I repeated with three text-derived features removed from the spatial vector.

| Candidates vs real | Spatial as shipped | Without mean/p90 characters and upper-case fraction | Masked text |
|---|---:|---:|---:|
| v2, 1,488 | 0.8854 | 0.8676 | 1.0000 |
| v3+, 624 | 0.8802 | 0.8655 | 1.0000 |
| v3+ Egypt destination only, 129 | 0.8798 | 0.8650 | 1.0000 |

Both models can distinguish these sources. The small spatial difference does not establish a meaningful improvement. The mask replaces a limited list of places, numeric patterns and some container strings. It is not complete anonymization. These folds can share design families and legal text, and the synthetic groups differ in size. The Egypt-only result does make a pure UAE-versus-Egypt explanation hard to sustain.

Some intended surface changes really landed. A first seal found on a line without the screen's local seal labels rises from 409/4,052 (10.1%) to 1,103/1,871 (59.0%) vs 230/375 (61.3%). Distance over two region indices moves only 24.2% → 24.4% vs 37.5%. The first-occurrence line heuristic and nearest-region distance are separate tests. Target phones with at least three hyphens fall from 364/2,903 to 29/1,136 vs 6/308. I checked for residual source cues on **model inputs** as well as targets.

| Rule on uppercased joined OCR, one count per document | v2 | v3+ | Unused v3+ | Real 149 | R34 real 600 |
|---|---:|---:|---:|---:|---:|
| Literal phone layout `\+\d\d-\d\d-\d{3}-\d{4}` | 383 | 145 | 26 | 0 | 3 |
| At least two of ORIGINALS, MANIFEST, ALL TERMS, CONDITIONS OF CARRIAGE | 1,181 | 468 | 71 | 4 | 14 |

The [carrier head-office distractor](../src/document_ocr/synthesis/direct_layout/open_vocab_entities.py#L1617) still draws that phone pattern even when target phone formatting improves. The four-fragment test also fires on 90/129 Egypt-bound v3+, 130/11,052 R34 reflow and 357/6,493 R34 Flow/inpaint. Using the **number** of distinct phrases as a synthetic score gives AUC 0.9348 for all v3+ vs real and 0.9150 on the Egypt-only comparison. Sources to trace include `open_vocab_entities.py:591,612,757–804` and `html_realizer.py:1462–1518,6592–6596,6700,6954–7037`. These phrases can legitimately occur on bills. The issue is their repeated combination and context.

These two rules were chosen after looking at the data. Treat them as examples of residual regularity. Neither proves the extractor uses those cues. Deleting all four phrases to improve a discriminator score could remove authentic evidence. Test **same-facts** changes to boilerplate density, location, wording, wrapping and non-target contacts. Look for changes in party, manifest or stopping decisions before spending time on a large surface rewrite.

### Do the 88 paired interventions demonstrate improvement?

I compared `artifacts/r37-v2-counterfactual-probe.json` against `artifacts/r37-v3plus-tier3-624-counterfactual-probe.json`, matching source and pair IDs. I rebuilt the edited inputs with [build_counterfactual_pairs](../scripts/eval_r35_counterfactual_pairs.py#L100), inspected the regions and exercised the scoring function with deliberately incorrect outputs. For the actual model outcomes below I used the supplied results. I did not repeat those 352 generations.

| Paired test, eight per row | v2-186 pass | v3+-130 pass | Interpretation |
|---|---:|---:|---|
| Drop declared quantity | 0 | 2 | Some sensitivity to absence |
| Exchange row quantities | 5 | 7 | Correct direction for row binding |
| Swap nested level | 0 | 8 | Learns the fixed numerical construction |
| Candidate vs distractor | 0 | 1 | Unresolved |
| Move second ID | 0 | 5 | Presence improves, ownership/type and stopping need checks |
| Bank/notify ownership | 0 | 0 | Unresolved |
| Repeated contacts | 2 | 2 | No observed improvement |
| Name/address reflow | 2 | 6 | Promising, weak on natural shared boundaries |
| Multiple seals | 4 | 5 | Agrees with natural direction |
| Tail after country | 7 | 6 | High but permissive |
| Unrelated nuisance | 7 | 6 | Stability alone |
| **Total** | **27/88** | **48/88** | **26 newly pass, five lost** |

Both sides parse for 86/88 pairs per model. The change is too large to dismiss as a parsing artifact. The scope is much smaller than the pair count suggests. The builder concatenates Val then Ext, filters to ≤14,000 characters, and takes the first qualifying cases for each axis. There are **31 distinct source bills**, 86 pairs from Val and two from Ext. The first 13 Val rows supply 65/88 pairs and 19/21 net gains. Averaging the pass fraction within source and then across sources changes 30.68% → 54.55% to **31.82% → 45.49%**. This still supports behavioral learning. Do not treat 88 correlated trials as independent or assume the numbers forecast Ext.

#### Input construction checks

- `declared_qty_drop_3` keeps written `SAY FIFTY` evidence. The regex at lines 129–155 can delete unrelated matches and looks for particular word patterns. A remaining printed total makes the stipulated B result questionable.
- All nested pairs use 24 pallets and 480 cartons. Lines 267–283 overwrite full matching regions. Pairs 5 and 6 retain old quantities in words. The distractor substitutions can produce fragments such as `BREAKBULKHQ` and `BREAKBULKHC`. Changing an ID into an entire breakbulk shipment can also leave conflicting service/size evidence.
- `_insert_region_near` shifts a box without reflowing neighbors. In the insertion audit 26/64 inserted regions overlap another region by intersection-over-union above 0.30. This flags potential geometry problems. The overlap alone cannot establish illegibility. Pixel/box consistency is especially important here because spatial coordinates enter the model.
- In all eight bank A cases the same company appears in both roles. Exclusive assignment may be the intended policy, but this is a narrow test. The second-ID move also changes its caption to FOREIGN EXPORTER EORI, so it tests a combined intervention.
- `_sync_record` refreshes text and indices while retaining source targets. The GPU path at lines 1046–1064 passes `with_tok_labels=False`. I found no evidence of feeding the edited answer to the decoder. The issue is that the unchanged target cannot serve as full expected truth for the edited bill.

#### Direct scoring counterexamples

I fed [score_pair](../scripts/eval_r35_counterfactual_pairs.py#L732) minimal JSON responses satisfying the individual predicates while violating the intended task. Each of the following can receive a pass.

| Test | Wrong answer accepted | Missing requirement |
|---|---|---|
| Declared quantity drop | Exchange owners of unequal quantities but keep the same sorted counts | Exact ID → quantity association on both sides |
| Nested | Label both levels BOX, keep requested numbers and selected row count | Correct family, level, multiplicity and owner |
| Two IDs | Supply the added EORI as a passport | Exact typed list, correct role, no extra IDs |
| Multiple seals | Add an unrelated seal while retaining both requested values | Exact keyed list and attributed party when stated |
| Address tail | A contains only EGYPT and B only the new suffix | Preserve the complete address and correct boundary |
| Nuisance | Return `{}` twice | Both answers must be valid and correct before stability earns a pass |

When either side fails parsing, the other side can receive `a_ok` or `b_ok` just for parsing. Pair pass is false in that branch. The current artifacts retain booleans and short notes, so the rate of false positives in the 48 successes cannot be reconstructed. These counterexamples prove that the scorer **can** be fooled. They do not prove the actual model made each of these errors.

For the next panel store immutable inputs, full expected A and B, changed facts, allowed invariants, both raw outputs, validator findings and stop metadata. Score separately whether A was right, B was right, the requested delta was exactly right, unrelated facts were preserved, and both whole documents were valid. Keep strict full-document success alongside local success. Separate edits that should change the answer from nuisance edits. Sample from shuffled source groups, include long schedules, use varied counts and units, and summarize by source as well as axis. Reserve a natural, unedited counterpart for every behavior tested. In particular add **singletons where the nearby second candidate belongs elsewhere**.

## 7. Evaluation and policy fixes

### References and policy alignment

I checked [the Ext manifest](../data/curated/mpci-bl-r35-paddle-spatial-v1/validation-ext-r35-manifest.json) against the file and reviewed its correction notes. **The previous stale Ext manifest is fixed**, including the initial hash and length for provenance. Current bytes are 5,212,964. V02, V70 and V73 now use tax registration for GSTIN. V46 moves ten codes from marks to ten equipment-specific seals. Applying the earlier version of these four targets to the same saved v3+ responses gives Ext 0.76281 and 0.76464 at 130 and 195 vs 0.76387 and 0.76613 today. The edits are worthwhile and too small to change the decision. Re-score historical predictions by ID against the current references, as in §2. Avoid the old 10k `dataset-manifest.json` as an authority for today's Val file. Its validation entry starts `fdcef567` vs today's `7ffb0a70`, and even normalizing CRLF to LF gives `00d90f05`. This is a separate historical manifest.

V20 explicitly keeps `OTPU6538186` despite OCR `0TPU6538186`. This is a documented exception and remains in tension with the no-character-repair rule, especially given §5. A model cannot know when an invisible manual correction is authorized. For a strict OCR-only test report that exception separately, preserving the all-document result. Decide if the intended product permits any audited repairs before treating the opposite behavior as a generator defect.

I reran [the deterministic real-label gate](../src/document_ocr/labeling_agents/r35_validation_gold.py#L525) with the pinned country registry and current joined OCR. I counted documents once per severity.

| File | With errors | With warnings | Interpretation |
|---|---:|---:|---|
| Val | 3 | 9 | Four email findings on rows 17, 33 and 42, including two roles on 42 |
| Ext | 1 | 7 | V20 equipment exception |
| v3+ training | 2 | 110 | Includes 77 documents with a mark warning and 19 with valid-looking equipment left out |
| v3+ holdout | 0 | 17 | Includes 12 mark warnings |

The two synthetic error documents illustrate **false alarms**. `P1_0487` contains `HS: 7210.49,800099`, preserving the digits of `721049800099`. `P1_0640` prints `1, 480 PACKAGES` and `52, 999 KGS`. Both were reported as unprinted computed totals. The visible spaces after the separators matter. The 19 apparent equipment omissions also coincide with the new reference-distractor challenge. A second permissive global search or an automatic discard of all real-gate warnings is unsafe. Label-specific provenance and explicit evidence scope are needed.

One remaining prompt conflict concerns freight. [The R35 target uses FreightV7](../src/document_ocr/label_schemas/bill_of_lading_r35.py#L834). [The schema](../src/document_ocr/label_schemas/bill_of_lading_v7.py#L322) allows `third_party` and describes “as arranged” as unspecified. The [real-label prompt](../src/document_ocr/labeling_agents/r35_validation_gold.py#L1409) lists `as_arranged` and omits `third_party`. Compare sampler lines 2615–2631. Separate a paid-at location from the selected arrangement. This is an internal contract mismatch. It does not require changing a customs standard to reconcile.

### Scoring and reporting

| Earlier issue | Current status | Remaining risk |
|---|---|---|
| Silent fallback on schema-invalid yet parseable JSON in historical projection | The new [shared projection](../src/document_ocr/training/shared_projection.py#L44) masks parsed dicts directly, preserves malformed responses, retains quantities only and maps seals to numbers. | Nested retained objects can become empty, see below. Other tools still compute different projections. |
| Zero-support F1 ceiling | [Metrics lines 585–629](../src/document_ocr/training/metrics.py#L585) add support counts, false-positive document fraction and a supported composite. Native composite is preserved. | Adding just one spurious relation switches on a whole component on an all-c0 panel. A parent without a placement escapes the relation-specific flag. |
| Missing metric keys silently read as zero | The current external evaluator asserts required keys and reads actual field, relation, validity and category values in bucket tables. | The `all_target_fields` filter still does not produce the requested field breakdown. It captures three summary keys in the saved v3+ LLG detail. |
| Carrier exposure based on empty R34 field | OCR-derived groups now populate. | Unbounded substrings, unknowns and lack of form-revision identity still preclude exposure or memorization claims. |
| Input-only prompt suffix | `Scratch/eval_r37_v2_gate.py:275–276` and the pair test now use `load_prompt`. | Old v2 constrained generations were made under the earlier raw suffix. The fresh §3 likelihood and decision experiments are on identical prompt handling. |
| Loop diagnosis | The external report still uses character length and exception text. | It both misses exact repetitions and calls long outputs loops without a stop trace. |
| Single-valued R35 reward | The controlled wrong/omitted seal probe now ties as intended. | Key/cardinality rules must continue to be checked against the actual fact representation. |

**Shared projection.** I ran `score_shared_r34_r35_core` on four checkpoint steps × two decode modes, each on both panels, with the references in §1. The current mask succeeds on these artifacts. New constrained shared scores are in §2. For orientation, the previous audit's independently decoded R34-v2 scored 0.95956 Val and 0.87258 Ext on its shared comparison then. Those R34 numbers predate the current reference corrections. I did not regenerate R34 here. Historical native 0.9471, shared R34 and expanded native R35 measure different things. No result here demonstrates parity with R34.

I also replaced the shipper in Val[1] in memory by a party whose only field was `partyIdentifiers`, one `TAX_IDENTIFICATION_NUMBER` with value `123456789`. R35 canonicalization succeeds. Projecting identical gold and prediction removes the IDs and leaves `shipper={}`. R34 reference validation raises “party requires details or an explicit sameAs relation.” The choice about empty roles and dependent references must be symmetric, explicit and tested against valid ID-only parties. Do not recover with the prior unmasked fallback.

`Scratch/eval_r37_v2_gate.py:384–394` records `shared_r34_r35_core_f1` and the older `proj_r34_all` and `proj_r34_unseen` from `Scratch/benchmark_v25_500_gpu.py:389–410`. The latter computes a different package representation. Compare step 130 Val 0.8915 vs 0.891316. `Scratch/pass4l_matched_n600_attribution.py:60–78,123–138` is also asymmetric when references go through `strip_to_pure_core` while predictions go through the new projector. It drops IMO and consolidator on the reference path. Feeding gold through those two paths gives spurious differences on 6/60 and 7/89. Use the same versioned projection on both sides, including baselines and subgroups, and assert perfect self-score on every supported panel.

**Unsupported relations.** Perfect predictions on the 20 c0 references now give a supported score of one as intended. Add one bare parent identifier to one response while retaining the other 19 perfect answers. Supported composite is about 0.99967 and relation FP document fraction stays zero. Also give it a placement and the score becomes about 0.66623, with FP fraction 0.05. This follows the implementation exactly. An all-c0 panel has no gold relations and a single prediction activates a zero-F1 relation term. Use the parent-or-placement count and malformed count from §5 alongside the score. The disappearing 2/3 ceiling does not mean this new number changes smoothly with the number of failing bills. `c0_RoRo` in the external code selects all records without container information, including bills with no vehicle cue.

**Carrier exposure.** The current external heuristic at lines 78–118 uses the target carrier plus the first 4,000 OCR characters. It yields Val 15/11/34 and Ext 50/5/34 in zero, 1–10 and 11+ R34-real occurrences. Among the 600 historical real training records, 134 resolve to unknown and are omitted from the count map. Of 107 tagged CMA CGM, 18 lack even the string CMA CGM or a standalone APL/ANL in the searched slice. Those cases deserve inspection before counting the matches as known identities. An unknown evaluation identity falls into zero exposure. A family match need not imply the same form or revision. Preserve a separate unknown class. The [older 42/18 division](r37-independent-audit-2026-12-18.md#23-the-4218-split-does-not-establish-memorization) still measures first-page similarity.

**Field diagnostics.** `Scratch/compare_4ckpts_paths.py` and `compare_4ckpts_val60.py` count leaves with array indices removed. This can give full credit to a correct set of numbers under the wrong parents. On all Val bills, sealing-party field F1 by that approach is 0.9444 → 0.8824 → 0.8095. With aligned field paths it is **0.7222 → 0.7059 → 0.6667**. The stricter category keyed by equipment and seal is 0.6857 → 0.7059 → 0.6190. These are different from the three-way intersection of both panels in §2. Use the flat metric only to diagnose whether the text appeared somewhere.

**Stopping.** I re-encoded saved text without special tokens and called [has_trailing_repetition_loop](../src/document_ocr/training/t5gemma2_inference.py#L135). Both malformed Val step-195 responses have exact repeating suffixes, on marks and phone numbers. `Scratch/eval_r37_v2_gate.py:120–141` reports zero loops. On Ext step 195 the heuristic flags six, the token detector five, with only one common bill. V21 ends in repeated marks after 829 re-encoded tokens. Long failures also exist. Text alone cannot determine EOS, a grammar stop, an actual budget hit or all non-exact repetitions. Save generation-time stop reason and token IDs, first loop path, first disagreement, truncation offsets and lost facts. A blanket increase to the token limit cannot resolve both types.

### Reward and RL

A correction to my earlier audit §10 is needed. The seal reward example is **Val zero-based 8**, the ninth bill. Val[9] has no attributed seal. I reconfirmed the index and used [the deployment weights](../configs/training/deployment/r35_dr_grpo_span_dpo_r16_b64_donor_free_local.yaml#L125), compact references and [score_rollout](../src/document_ocr/training/grpo_rewards.py#L789). Keeping SHIPPER scores 1.0, changing it to CARRIER scores 0.940741, and omitting the attribution scores 0.940741. [The single-valued kinds](../src/document_ocr/training/grpo_rewards.py#L415) now include the seal party, document type, package family and material. This closes the specific asymmetry in the old probe. Retaining multi-valued party types and package qualifiers is deliberate.

The optional raw OCR grounding penalty is disabled in this configuration. Its literal matching logic around lines 746–785 would flag 1,551 of 1,589 gold synthetic `identifierType` entries as unsupported. These are controlled enum values derived from captions. Enabling that penalty would be inappropriate without type-specific evidence checks. It is inactive and cannot explain the SFT result. The current evidence favors improving the supervised task first. No RL run was performed during this review.

## 8. Proposed sequence

These are ranked proposals for the next decision. I have not changed the implementation, generated a new training set, relabeled the 600, or started training. The first audit's [research review](r37-independent-audit-2026-12-18.md#123-what-external-work-supports) and [original comparison criteria](r37-independent-audit-2026-12-18.md#113-when-to-scale-and-how-to-define-beat-r34) provide background. This follow-up draws its conclusions from project evidence. The main change to the earlier plan is to make the next comparison **synthetic-only on the training side** and use the existing real panels for diagnosis. Existing real-derived layout priors remain part of the simulator. This is donor-free generation within the current project, without a claim that the system was built without any prior real evidence.

### 1. Retain the successful changes and repair contradictions before scaling

Keep the arithmetic, mixed equipment, rows-only, separator, contact, serial, seal-surface, caption, prompt and scoring improvements. Keep the ability to generate complex roles, missing fields and nested units. Separate the ability to produce a case from the frequency at which SFT sees it. In particular the multiple-ID share among ID-bearing roles went from 8.9% to 23.0% against 13.0% here. The real reference share is diagnostic and geographically specific. A production sampling quota would need UAE evidence.

**First priority is an answer key that can be justified from the model input.** For each document maintain a latent shipment, the facts selected for printing, the emitted regions across all pages, OCR regions actually visible after input limits and finally the allowed answer under one versioned policy. Track the owner, value, units, package level and intended scope of each mention. A latent value can exist while deliberately being absent from the document. At each step distinguish deliberate omission, no evidence surviving OCR, ambiguous attribution, policy exclusion and an unexpected failure to render. Treat unexpected losses as errors with explicit reason codes. Avoid silently editing the answer to match a broken render.

I would start with the following regression cases. These reuse the failure mechanisms, without requiring the original real bills as synthesis donors.

| Priority case | Positive and control | Required check after final serialization |
|---|---|---|
| Shipment vs rows | Same aggregate with rows blank, rows explicit, only some rows explicit, only row counts, only row weights | Every printed number is attached to the correct level, equipment and unit. Unprinted totals remain absent. |
| Invalid row | Valid ID vs single damaged character vs checksum failure, with and without another valid occurrence | Retain declared total and valid neighbors, apply the equipment policy, and preserve complete cross-references. |
| Continuation pages | Same reefer facts with and without row measures, extra legal page or freight schedule | Setpoint remains evidenced, freight omission stays unasserted, and VGM and cargo agree with the simulated ledger. |
| ID continuation | One ID plus reference, second legal ID, repeated first ID, same digits with two justified types, distinct owner, remote heading | Correct stop, correct list, type and owner, no duplication. Include mostly ordinary bills in the evaluation mixture. |
| Bank and repeated roles | Commercial consignee, bank, bare order, independent importer and repeated importer | Role-specific attachment, correct omission direction, no contact or country spillover. |
| Agent | Same heading and location filled, empty or occupied by another role, alternate wording and address position | Measure both false positives and misses with exact details and no export of adjacent party fields. |
| Copy and lists | Name ends with legal suffix, whitespace or parenthesis then address. One, four, eight and longer marks. Distant bare seals with and without party captions | Correct split, punctuation, complete keyed list, no invented attribution, no uncontrolled continuation. |

Run these through ordinary and exceptional rendering paths, including large-carrier overrides, Jinja and continuation formats. Include cases with generated linguistic text, OCR joins, displaced headings, and multi-page schedules. Use the actual post-OCR training serializer. A checker should reject each **known wrong** mutation in §6 while passing its valid partner. Where the intended rule is uncertain, route it for explicit policy adjudication. This is stronger than accepting every globally supported word. Record counts at planned, rendered, aligned, accepted, sampled and token-visible stages, by pool. Otherwise a safety check can quietly filter out the exact cases it is intended to teach.

### 2. Make a cheap diagnostic predictive of the right behavior

Use the existing model inputs and target prefixes to score the stop/continue and agent decisions at the first saved stage. One forward pass per document can expose many decisions. Record both error directions, ties, logit margin distributions and free outputs on a frozen subset. Group by owner, repeated/overlapping value, number of candidates, caption, form family and whether the only valid evidence is remote. Compare the same groups on untouched real bills. For a useful singleton intervention I expect the real wrong-continuation count to fall substantially from 44/261 at the first v3+ stage **while preserving** its improvement over 38/39 missed continuations in early v2. Test the final exact lists as well. A model that always stops or that only boosts recall fails this criterion.

Also log first malformed span, schema rejection path, counts of invented equipment, missing parents, missing links, wrong row quantities and complete manifests. Report exact owner and exact list alongside field and category scores. Include a natural high-frequency control slice for every rare challenge. The supplied 88 pairs show what goes wrong when a challenge systematically rewards adding a second ID and never tests refusing the extra one.

Use source-grouped, cross-fitted text and geometry discriminators as diagnostics. Hold out entire form families, carrier-specific wording pools and latent scenarios with all their siblings. Balance candidate counts and compare within destination, document length, page count, rider mode and equipment count. Measure both full OCR and local windows around each contested field, with and without boilerplate and literal IDs. A cue becomes a training priority when changing it at fixed truth also changes extraction, or when it changes the conditional relationship between evidence and target. AUC is a source test. F1, valid bills and owner-specific errors measure extraction.

### 3. Run a small controlled comparison once the data checks pass

| Arm | Proposed data | What it answers |
|---|---|---|
| A | Frozen 624 drawn from v2 with 312 per pool and matched broad document mix | How much does shrinking v2 and repeating it change the result? |
| B | Exact current v3+ 624 | Can the current pilot be reproduced under the common evaluation and initialization? |
| C | Corrected 624 using the same latent scenarios and layout choices as B wherever possible | Do evidence repairs improve transfer at fixed size? |
| D, only if needed | C with a prespecified change to party-ID relationships, owner contrasts and count mix, holding other branches fixed | Is the continuation failure driven by the party intervention beyond the evidence repairs? |

Keep the underlying data synthetic in every arm. Freeze generated content unaffected by the changed decision. Use independent random streams per decision so adding an ID does not inadvertently change freight, quantities and template downstream. Track every replacement due to a failed render. Split sibling and near-duplicate bills together. Match the nuisance mix including length, equipment, pool, corridor and family as far as feasible. Do not match away the branch under test. Report any remaining imbalances.

For the comparison use the same frozen initial weights including the spatial modules and a common EVA initialization built from a separate fixed synthetic calibration pool, independently for each paired seed. If production instead recomputes EVA on each arm, run that as a separate end-to-end comparison and report the changed initialization. Keep rank, optimizer, warmup, smoothing, gamma, batch, packing, clipping, token limits, task and decoder fixed. With 624 rows at batch 48, 65/130/195 are exactly five, ten and fifteen passes. Use at least two paired seeds for screening if budget permits. Two seeds expose gross instability but cannot establish a precise seed variance. Under a tight budget, prioritize a single **matched** A/B/C sequence and replicate a promising contrast before scale. The existing B run is historical context if initialization differs.

Score the same synthetic holdouts plus an untouched independent generator-family holdout and real development panels for every arm. Fix primary checkpoint and selection rule in advance, keep Ext out of checkpoint choice, and retain every scheduled checkpoint. Report presentations, distinct bills, target and input tokens, wall time and peak memory. At the early checkpoint use the forced diagnostics and a small frozen decode. At the selection and final checkpoints perform full free generation on both real panels with the same inference pipeline. Report native R35, symmetric shared, schema, complete-document and critical owner/manifest outcomes with uncertainty paired by bill and, when possible, by source family. If forced decisions improve while generation worsens, investigate the first divergent prefix and looping path. If natural and synthetic decisions both worsen, inspect changes to target consistency and diversity before blaming the domain gap.

Interpret the contrasts explicitly. If A falls toward B, repetition and diversity deserve priority. If A remains stronger and C catches up, the evidence repairs are useful. If C improves synthetic probes alone, inspect which local conditional differences survive, especially party ownership. If D restores singleton precision at the expense of multiple correctness, learn a better contrast around ownership and duplication before increasing either marginal again. With similar aggregate F1, prefer an arm only when its operational trade-offs are acceptable under a declared criterion.

### 4. Set the next investment decision

My next larger comparison would be **1,488 unique corrected documents at the v2 schedule**, with a fresh matched v2 baseline if the evaluator, initialization or labels change. This tests whether the smaller pilot obscured the value of the changes. I would defer generating 10,000–12,000 bills and starting RL until the corrected arm recovers the baseline, retains the demonstrated rare-case gains and stops losing frequent cases. If budget permits only one matched size, 1,488 is more directly comparable to the prior successful donor-free pilot. It costs more to synthesize and has lower repetition for the same optimizer budget.

For an improvement claim I would require a positive replicated native result under fixed selection, uncertainty reported on both panels, improvement on shared fields against the properly replayed comparator and no unaccepted regressions in schema, complete manifests or high-consequence attribution. Establish practical non-inferiority margins with the product owner before using them. A point estimate within a wide interval is inconclusive. The 0.94 figure is a useful historical reference. A claim of exceeding R34 needs an identical shared task and a separate demonstration of useful accuracy on the expanded fields.

Continue UAE-first synthesis. The real Egypt-heavy panels are valuable transfer tests. Keep general document decisions separate from Egypt-specific ACID and UAE-specific registration policies. Use any future UAE examples first for independent evaluation, including unseen commercial parties and form families. That can be a small, prospectively collected and blinded sample. It does not require migrating historical Real-600 or adding real bills to SFT. Until then the justified result is progress or regression on the current transfer benchmark. No available measurement certifies the production corridor.

### Reproduction and limits

- All new computations used local files, checkpoints and cached model assets. No synthesis API calls, training, data changes or production code changes were made for this follow-up. The retained artifact is this report. Temporary in-memory interventions and fresh synthetic predictions were scored without saving customer-level outputs. The original prediction files and test fixtures were left in place.
- For the count replay run `scripts/screen_r35_decision_coverage.py --train <training JSONL>` with the repository root as the working directory and the Python interpreter. Use each training file in §1 separately and the two current references. For full realism scores use the API in §6 with all rows. For pair inspection call `build_counterfactual_pairs(Val + Ext, max_per_axis=8)` and match source and pair IDs to the two JSON reports. Do not assume a script's filename identifies its data or projection.
- For the raw audit join `raw_batch/batch_manifest.json`, `raw_batch/batch_records.jsonl`, `raw_batch/html/` and the accepted file by the `P1_####` component of the document ID. Inspect all continuation pages. Distinguish render options, actual HTML and serialized OCR. Check a literal in the correct role or row, including alternate word/number representations, and verify whether it survived model input construction.
- For results use `Scratch/r37_v3plus_tier3_624_fg0_eval_report.json`, the raw prediction filenames in §2 and each run's own logs and checkpoint state. The earlier Ext targets can be recovered from v2's test prediction `reference_text` by document ID. The two blind labels used in §4 are in `Scratch/val_ext_90/run_v4/bundles/`. Keep absolute file paths, hashes and source versions with the next run. The old and current worktrees are not independently versioned snapshots.
- The evidence establishes implementation behavior, training-data defects, checkpoint-specific regressions and selected local improvements. It cannot apportion the entire F1 difference causally among sampler priors, supervision, repeated exposures, optimizer state and decoding. It does not quantify the benefit of any proposed correction without a controlled training comparison. No future training result is assumed here.
