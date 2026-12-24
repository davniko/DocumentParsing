# R37 v3+ retrospective baseline

19 December 2026 · [Development plan](../r37-synthesis-development-plan-2026-12-19.md) · [Attempt ledger](attempts.csv) · [Measurements and file hashes](baseline.json)

**Purpose.** Reconstruct a real starting point for the staged rebuild. The unit is a generated synthetic document attempt in one specific 760-document batch. The replay starts from saved OCR or from the original manifest plus those same OCR pages. This report does not certify training labels, reconstruct all earlier generation failures, or claim that a new generator has passed. No source, dataset, model, configuration or test files were changed in this investigation. The two data files here are static diagnostic outputs.

**Historical snapshot.** The original code observations refer to commit `f74e2b01e4998b8d7bc0bc41b691503a80bb1e41`. See the [subsequent Stage 1 report](../r37-stage-1-reproducibility-2026-12-19.md) for executable replay, corrected production dispatch, cache checks and the evaluator change. The [Stage 2 evidence report](../r37-stage-2-evidence-2026-12-19.md) records the superseding audit behavior and replays these controls against the new checks. The two pinned data files remain byte-identical.

## 1. Population and replay

Use the repository at `f74e2b01e4998b8d7bc0bc41b691503a80bb1e41` for the current replay. This identifies the code reviewed today. It cannot certify the exact code that produced the historical files. The [file inventory](baseline.json) records SHA-256 and length for the main inputs, deployed Flow weights, prior, real references and experiment configurations. The batch root is `artifacts/r37-v3plus-tier3-624`. Its `llm_cache.sqlite` is line-delimited JSON despite its name. Preserve cached outputs when isolating downstream changes.

The external assembly script is `prepare_r37_v3plus_tier3_624.py` in the [previously identified scratch directory](../r37-v3plus-fix-audit-2026-12-18.md#scope-and-provenance). It selects per-pool prefixes and alternates the selected lists. The subsequent training sampler is independent of this file interleaving. The ledger assigns membership from actual files and one-based row positions, never from the embedded split tag.

| Path | Attempts | Pages | Normalized successfully | Train | Synthetic holdout | Excluded |
|---|---:|---:|---:|---:|---:|---:|
| Large-carrier Jinja | 380 | 792 | 361 | 312 | 49 | 19 |
| Boutique Jinja | 313 | 635 | 295 | 264 | 31 | 18 |
| Boutique direct Flow | 67 | 127 | 57 | 48 | 9 | 10 |
| Total | **760** | **1,554** | **713** | **624** | **89** | **47** |

1. Read `raw_batch/batch_manifest.json` and `raw_batch/batch_records.jsonl` together. Require matching full document IDs in the same order, 760 entries, expected page count and seed 9300000 + 17 × zero-based index. Hash each saved HTML file at its manifest path. Join to `train-624.jsonl` and `heldout-synth.jsonl` by the full suffix after the shard prefix. The shorter `P1_####` is unique only inside this batch.
2. Run [the actual normalizer](../../scripts/build_r35_donor_free_dataset.py#L123) on each raw row with `bill_of_lading_extraction_r35_reduced_direct`, `require_gate0_clean=True`, shard `r37_v3plus_tier3_624`, split `sft_train` and provenance `r37_v3plus_tier3_50lc_50b_llm`. Compare the entire returned object to the archived row, including pages, metadata and target. Record returned reasons and the exception class. Do not write to the source files.
3. All **713/713** output objects matched. The remaining 46 rejection returns and one validation exception were precisely the 47 excluded attempts. No duplicate or quota exclusion was needed to account for the difference between the batch and the two output files. This is a match to historical assembly behavior, independent of evidence quality.
4. The direct branch lost 10/67 (14.9%) versus 18/313 boutique Jinja (5.8%) and 19/380 large-carrier Jinja (5.0%). This is unadjusted for form, difficulty and scan type. Three booking-number first-reason misses were all direct (0057, 0187, 0661). These counts suggest investigating survival by branch before changing selection weights.
5. The 89 holdout rows all say `split=sft_train`. The training configuration references only the 624-row training file for training. A misleading tag does **not** show that holdout rows were trained on. Among 80 Jinja holdout examples, 73 share a template ID with training. The other nine holdout documents use the direct engine. Even new template IDs may share structural ancestry.
6. A separate read-only call to [the shard auditor](../../scripts/audit_r35_sft_batch.py#L66), intercepting report output, counted 714 clean rows and correctly reported a schema failure overall. `P1_0598` passes that audit but assembly returns `gate0_miss:disjoint_unaligned:parties.consignee.addressLine`. Its path runs canonicalization and the standalone gate without the exact same alignment guard. A single shared acceptance decision must feed both the audit and publication.

## 2. Establish where a target changed

The [generator](../../scripts/run_pillar1_validation_batch.py#L315) saves a target after linguistic generation. The [OCR phase](../../scripts/run_pillar1_validation_batch.py#L1096) aligns it to the observed pages and writes an already aligned target. [Assembly](../../scripts/build_r35_donor_free_dataset.py#L151) invokes the aligner again. Consequently a rerun starting at the raw batch need not reproduce a rerun from the manifest.

Compare corresponding target leaves recursively at the same dictionary keys and list indices. Assert structural equality at each branch for this comparison. Aggregate paths in the JSON by replacing list indices with `[]`. For the alphanumeric column, uppercase and remove all characters outside ASCII A–Z and 0–9 before comparing. That erases meaningful punctuation and non-Latin text and is only a way to prioritize review.

| JSON entry | Comparison | Population | Changed bills | Changed leaves | Alphanumeric changes |
|---|---|---:|---:|---:|---:|
| `old_first` | Manifest → archived post-OCR | 760 | 260 | 343 | 56 |
| `old_second` | Archived post-OCR → published files | 713 | 13 | 15 | 0 |
| `cur_first` | Manifest → current aligner on archived pages | 760 | 271 | 359 | 54 |
| `cur_vs_old` | Current first pass vs archived first pass | 760 | 16 | 18 | 2 |
| `cur_second`, `cur_third` | Each current pass vs preceding current pass | 760 each | 0 | 0 | 0 |
| `twice_vs_pub` | Two current passes from manifest vs published target | 713 | 1 | 1 | 1 |

For the current pass, use [align_r35_target_to_ocr](../../src/document_ocr/synthesis/direct_layout/post_ocr_align.py#L467), `pages_from_record` and manifest `disjoint_verbatim_segments`. Merge the returned disjoint segments exactly as the OCR phase does and repeat with the resulting target and segments. The current repeated alignments are stable on this set. Historical differences across alignment stages do not establish non-idempotence of today's aligner.

For a separate restart test, replace the raw target and HTML metadata with those reconstructed from the first current pass. Invoke the same normalizer wherever either changed. All other inputs are identical by construction. The result changes in two places, before any selection or deduplication.

- **`P1_0289` remains accepted with a different description.** The archived training target contains an intervening `SEAL: Z8549206` inside the commercial description. It is absent from the manifest description. The same number belongs to the first equipment seal. Saved OCR contains the seal on first-page regions 49 and 58 and subsequent page region 15. The current alignment from manifest excludes the unrelated seal from the description and preserves the seal field. Starting from the archived aligned text keeps the contamination. The [description policy](../../src/document_ocr/labeling_agents/r35_validation_gold.py#L1360) excludes seal IDs. This is a concrete stale-label regression fixture.
- **`P1_0724` changes from validation exception to eligible.** The [previous address investigation](../r37-v3plus-fix-audit-2026-12-18.md#scope-and-provenance) identified a phone prefix absorbed into an address. The replay here starts from the actual saved pre-OCR manifest target. The current path avoids that failure.

This yields 714 normalizer successes starting from the manifest, before split selection. The separate auditor's count of 714 in §1 refers to different membership. Requiring totals to coincide is insufficient. Neither experiment overwrote a file or regenerated OCR.

## 3. Negative controls on the full assembly path

Keep the original OCR and the passing baseline output. Use only the 624 historical training members. Require exactly one goods item, at least two equipment entries, unique equipment IDs, an equal number of placements and identical ID sets. This yields 276 eligible documents. Change the raw target in memory once per intervention. For each, validate with the R35 task and, if schema-valid, run the full normalizer. Verify accepted mutations have identical pages and joined-text hash, a changed target, and the altered placement list survives.

| Ledger column | Intervention | Result |
|---|---|---|
| `missing_parent` | Delete the last equipment parent, retain all placements. | 276/276 schema-rejected |
| `drop_last_link` | Delete the last placement, retain all equipment parents. | **276/276 accepted with the change** |
| `swap_row_counts` | In list-index order choose the first pair with explicitly present unequal counts. Exchange the counts while keeping both IDs fixed. | **183/183 accepted with the change** |

The [schema](../../src/document_ocr/label_schemas/bill_of_lading_r35.py#L840) checks that a placement refers to an existing parent. The [label policy](../../src/document_ocr/labeling_agents/r35_validation_gold.py#L1405) also requires the other direction for this consolidated item. The missing-link result is a policy enforcement gap. The swap test demonstrates insensitivity to reassignment of the same numbers. An individual source document may itself be ambiguous or wrong. A blinded reviewer must establish the correct assignment before treating a swap pair as a labeled test. **These are sensitivity experiments, not estimates of prevalence of errors in training.** The earlier [mutation suite](../r37-v3plus-fix-audit-2026-12-18.md#what-a-successful-filter-run-does-and-does-not-guarantee) tested all accepted rows at the gate and a smaller sample through the full normalizer. This pass extends the two assignment checks through assembly.

## 4. Full production and one-shard execution disagree

I ran the historical builder CLI (line 946) with the shard function intercepted before generation. Capture the effective parameters by binding the actual function signature and applying defaults. Use a disposable output directory. Set the large-carrier ratio to 0.5, directory to `data/synthesis/r37_large_carrier_pool/validated`, brand swap probability to 0.22, force refresh on, preview limit 8. Compare `--only-shard-index 0`, full defaults and full with `--sft-clean-target 0` to reach the RL collector. Stop at the first shard dispatch in each case.

| Parameter at shard boundary | Single shard | Full SFT | Full RL |
|---|---|---|---|
| Large-carrier ratio | 0.5 | **0** | **0** |
| Explicit pool directory | Received | Missing | Missing |
| Brand swap probability | 0.22 | 0.15 | 0.15 |
| Force refresh | True | False | False |
| Preview limit | 8 | 4 | 4 |

At the pinned revision the single-shard call (line 801) forwarded these options. Both full collectors (line 830 onward) omitted the large-carrier settings. The collector (line 442) also lacked forwarding for force and preview. The generation command (line 292) included large-carrier switches only for a positive ratio. The existing 624 was assembled separately and contains 312 large-carrier bills. This finding concerns future production scaling.

The original reuse checks (line 216) inspected only part of the effective configuration. Template count does not identify template content. A failed completion check could still reuse a stale generator manifest. The collector (line 518) stopped visiting rows at quota and labeled visited rows as generated. These were source findings at baseline. Stage 1 subsequently reproduced the cache failures in isolation.

## 5. Resolution of the existing transfer comparison

Re-score archived constrained predictions with current Val and Ext using the [structured scorer](../../src/document_ocr/training/metrics.py#L532), R35 reduced direct task, case insensitive. Require exact agreement on document IDs, no duplicates and no missing responses. The [shared scorer](../../src/document_ocr/training/shared_projection.py#L141) and the native scorer both return 1.0 on current references against themselves. For each model collect per-document twice-intersection and prediction plus reference counts for field, relation and category sets. Sum counts separately, divide and average the three resulting F1s. These reproduce the scorer's pooled composite. Keep malformed generations in the denominator.

I ran a paired stratified bootstrap of **fixed outputs**. Sample Val 60, Ext novel layouts 59 and Ext major-carrier stress 30 independently with replacement within their strata. The novel-layout slice name ends in 60, but the file contains 59 such bills. Use NumPy `default_rng(20261219)` reset per contrast, strata in that order, one index matrix per stratum of shape 10,000 by stratum size. Use those same indices for both models. Recompute the three pooled ratios on every draw. Take sample standard deviation and percentile endpoints. The earlier analysis stratified by panel only.

| v3+ minus v2 | Observed F1 difference, points | 95% interval, points | Bootstrap SE, points | Range omitting one bill, points |
|---|---:|---:|---:|---:|
| 130 vs 124 | −0.31 | [−5.87, +5.65] | 2.94 | [−1.65, +0.54] |
| 195 vs 186 | −4.73 | [−9.76, −0.66] | 2.36 | [−5.18, −2.82] |

The JSON stores these on the 0–1 scale. Prediction files are named and hashed in `transfer_development_diagnostics` and live in the same external scratch directory. The numbers describe uncertainty for those comparisons only. They neither account for family dependence and retraining variance nor determine the sample size of a future trial. The runs have different amounts of data and repetition. The historical comparison cannot isolate any one change.

Two additional integration checks matter before training.

- The archived [v2 YAML](../../configs/training/experiments/r37_v2_prescale_gate_1500_fg0_local.yaml) has an earlier Ext hash. Preserve historical configurations and generate fresh pins from the comparison files. An archived hash is unsuitable for a changed file even if its path has stayed fixed.
- Calling [the checkpoint contract validator](../../tools/evaluate_kie_checkpoint.py#L61) with the archived R34v2-750, R37 v2-186 and v3+-195 adapters at the original commit rejected the saved `spatial_encoder` module list. [Training](../../src/document_ocr/training/runtime.py#L291) appends it to the effective save list when spatial inputs are enabled. The original evaluator derived expectations directly from the configured list. This concerns that evaluation tool. The fixed-output scores above do not use it. Test a spatial-aware loader against the trainer, sidecar and known input tensors before any model comparison. Do not bypass its other checks.

## 6. Reading the artifacts

- [attempts.csv](attempts.csv) has one line per generated bill in manifest order. `attempt` is the batch-local short ID. `seed` is the manifest document seed. `partition` and `file_line` identify the actual saved destination. `pool`, `engine`, `template_id`, `pages`, `n_equipment`, `destination` and `scan` are recorded descriptors. An empty template ID is the direct route in this batch. The document seed alone is insufficient to regenerate a jointly sampled Flow batch.
- `replay` gives the exact first refusal returned by the normalizer, `exception_ValidationError` for the separate exception, or `kept`. It is not a full list of simultaneous causes. Change flags are 0/1 comparisons of parsed target objects. `replayed_alignment_differs` compares the current first pass from the manifest to the archived raw target. The last three columns use the tests in §3. Empty cells there mean ineligible or outside the training population. Empty publication fields denote excluded attempts.
- `html_sha256` hashes saved file bytes. `published_text_sha256` is the assembly digest of canonical joined text. `published_target_sha256` hashes UTF-8 compact JSON with keys sorted recursively, no ASCII escaping, array order unchanged. This canonical digest allows comparison independent of dictionary order. Actual decoder token order, the spatial tensors and their hashes must be tracked separately for new builds.
- [baseline.json](baseline.json) provides summary counts, first reasons, keyed stage differences, CLI dispatch captures, input hashes, the ledger digest and fixed-output metrics. Absent partition keys within a group mean a zero count. These artifacts intentionally omit the source text and raw predictions. Reproduction requires access to the named local corpus and, for the historical decode comparison, the scratch files. The data are a starting reference, not a new running acceptance system.
