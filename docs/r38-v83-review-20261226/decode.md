# What the V8.3 training file actually contains

26 December 2026. CPU audit of the V8.2 Clerk-v4 and V8.3 Clerk-v5 screen releases, with separate checks against the historical C and D training files. No GPU work, API calls, training, inference, or access to the protected evaluation files. This is a check of submitted examples, how they were selected, and what the extractor would receive. It cannot measure generalization.

## Main result

The 160 released V8.3 records pass the same strict input and target transport checks as the donor baseline. The 149 released V8.2 records pass too. The increase of 11 accepted records comes entirely from the net movement on **multi-container** bills. Singleton acceptance barely changed. On shared survivors the number of input tokens fell by 10.0% with virtually unchanged decoder demand. Shorter legal pages explain most of this change.

There are two important limits on comparisons. First, the two releases have different final answers for 63 of 133 common IDs. Second, 148 of 160 new records reuse scenario IDs from the historical C **training** file. Running C on this screen would measure response to re-rendered familiar shipments. It would provide little evidence for performance on unfamiliar real bills.

## Inputs and repeatable procedure

Paths below are relative to the repository. Under `artifacts/flow_v8/` the files are `flow_v8_r35_train.jsonl` in the directories listed below. SHA-256 values bind the original files without reserialization.

| Run | Directory | SHA-256 |
|---|---|---|
| V8.2 | `v8_2_clerk_v4_screen168` | `251fcf5becbe2956821f3aced560bd5ccf8f457c30d73afeb992bab15a326afe` |
| V8.3 | `v8_3_clerk_v5_screen184` | `4a0554ba7e05156611b0eca6ed7d9259119a7447cb149eb7cf9642d0a6615075` |
| C | `stage3_phase5_r35_1488` | `f2843f5482d64197e909271094b327fd6e529df039dda8d9c882787761a7652d` |
| D | `stage3_v8_1_r35_1488` | `e8fcc08d31734ebd162322d144637e2dd3b2dfe65e4b0e41b371fc5f29e3b209` |

For each file I ran the [donor preflight](../../scripts/r38_baseline/preflight.py) independently using the pinned local T5Gemma2 tokenizer and comparison recipe. Use the training environment and a new private report directory for each pass.

```bash
PYTHONPATH="$PWD:$PWD/src" CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 \
  python -m scripts.r38_baseline.preflight --input "$TRAIN_FILE" --output "$NEW_PRIVATE_DIR"
```

This checks submitted IDs, exact native order and geometry, OCR serialization and hash, canonical R35 targets, page clipping before whole-document tokenization, spatial alignment, source decoding, target decoding through a single EOS, scorer round-trip and duplicate identities within each release. It does not certify that an OCR string is attached to the right owner, or prove source isolation across splits. The latter requires a separate register check. The comparisons use the [C configuration](../../configs/training/experiments/flow_v8_phase5_prescale_gate_1488_fg0_local.yaml) without requesting a new 1,488-row training configuration for a small screen.

| Measure | V8.2 | V8.3 |
|---|---:|---:|
| Eligible / submitted | 149 / 149 | 160 / 160 |
| Pages / OCR regions | 357 / 30,231 | 369 / 29,570 |
| Encoder tokens total | 374,528 | 363,093 |
| Median / maximum document input | 1,569 / 8,006 | 1,559.5 / 8,713 |
| Maximum single-page input | 3,874 | 4,585 |
| Decoder tokens incl. EOS | 119,081 | 129,319 |
| Median / maximum answer | 722 / 1,790 | 730.5 / 1,790 |
| Field / category / cargo reference facts | 9,007 / 1,488 / 728 | 9,784 / 1,645 / 826 |
| Canonical self-comparisons with composite below 1 | 30 | 29 |
| Generation warnings / page cuts | 0 / 0 | 0 / 0 |

All subunit self-scores occur where the reference contains no cargo-relation facts. The production scorer assigns the empty component zero even on a canonical self-match. These are valid rows. Track the denominator and avoid averaging per-row composites as a substitute for the pooled score. No document exceeded 19,200 input or 5,500 target tokens. The 6,140-token ceiling applies per page. The production spatial view serializes text with geometry set to `none` and supplies aligned boxes separately. The reported higher centroid-string lengths describe a different input representation.

The same current preflight passes all 1,488 C rows. D has 1,465 passes and 23 rows with page cuts across 24 pages, removing 809 trailing OCR regions. Five affected D records share an ID with V8.3 survivors. This diagnostic is stricter than accepting shortened input through the ordinary loader. A page cut proves lost input, without establishing whether the removed regions support the answer.

## Reconstructing selection

I joined `generated_manifest.jsonl` to `raw_ocr_pages.jsonl` by document and page index. I checked the ID and seed sequence, 950001 + 17 × zero-based position, throughout both 184-row manifests. Both have complete, nonempty, nonduplicated OCR page maps. The historical V8.2 folder name ends in 168 but its actual denominator is 184. The original renders supplied 444 and 429 OCR pages.

I reconstructed the [build sequence](../../scripts/build_flow_v8_stage3_dataset.py#L723) from those persisted observations using the [aligner](../../src/document_ocr/synthesis/direct_layout/post_ocr_align.py), N/M check, verbatim audit, [current evidence gate](../../src/document_ocr/synthesis/flow_v8/evidence_gate.py), canonicalizer and [leaf audit](../../scripts/run_pillar1_validation_batch.py). I compared each accepted object in full against the corresponding training row and compared rejected sets and first-failure histograms against the manifests, releases and summaries. All 309 accepted objects matched. Both admission sets and all first-failure counts reproduced. I did not reopen evaluation documents to replay the protected-identity check. The local decisions already account for all rejections. The evidence gate at audit time had SHA-256 `3bd0f2db70345350abefd3c5c298bab8fb1a9f9094a6bd1b3fa3300d47c91e2d`.

| Containers in planned target | Requested | Accepted V8.2 | Accepted V8.3 | Both | Gained | Lost | Neither |
|---|---:|---:|---:|---:|---:|---:|---:|
| None | 31 | 30 | 29 | 29 | 0 | 1 | 1 |
| One | 91 | 73 | 74 | 61 | 13 | 12 | 5 |
| Two to four | 30 | 20 | 28 | 20 | 8 | 0 | 2 |
| Five or more | 32 | 26 | 29 | 23 | 6 | 3 | 0 |
| All | 184 | 149 | 160 | 133 | 27 | 16 | 8 |

The increase from 80.98% to 86.96% is **5.98 percentage points**. An exact two-sided paired sign test over 43 discordant outcomes gives p = 0.1263 under symmetric gain and loss chances. The 14 gains against three losses among the 62 multi-container cases give p = 0.0127 before accounting for subgroup exploration. These are descriptive checks on a reused panel with coupled generation and no independent seed replication. They do not support claiming a general acceptance gain of six points. Under the same current gate on the two stored input populations the gain persists. No stricter-gate explanation is needed to reproduce it.

* Five of the 14 new multi-container admissions previously failed a row association check for container type, quantity or seal. Two others failed equipment ID or size availability. Four failed verbatim checks, one failed date evidence and the remaining two were original-count failures. These categories use only the first recorded cause.
* Four of the 12 lost singletons failed size/type evidence, two failed shipper phone matching, and the rest each failed a different check. In the 57 cases receiving new singleton measure options, acceptance was exactly 46 in each arm, with seven gains and seven losses. Improved three-way visual alignment and a higher pass rate are distinct outcomes.
* All eight persistently rejected pairs retained their first-failure category. Two each concerned party ID typing, measure units and the container leaf check. The other two concerned service-mode handover and size/type evidence. This identifies a stable triage set without assuming that any particular rejection is false.
* The same 159 LM and 25 compositional assignments were used in both panels. LM acceptances rose from 128 to 141. Compositional acceptances fell from 21 to 19. These subsets are small and capture several concurrent changes.
* The 160 survivors total 432 containers compared with 383 in the 149 older survivors. The full planned counts and per-ID equipment lists are unchanged. This increase comes from selection.

## Same seeds and same targets are different controls

The [scenario sampler](../../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L2867) and [booking override](../../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L3160) use isolated random streams. I compared parsed structures by field path and ordered list index.

* Across 184 pairs, the only manifest target changes were 22 booking values, all replaced by four letters plus eight digits. The only differing render option was `per_ctr_measures`, enabled on 57 of the 91 singletons. Among 162 pairs with unchanged planned targets, acceptance rose from 135 to 142. In the 22 with changed booking, it rose from 14 to 18. These counts do not identify the causal contribution of the booking change.
* The manifests store the **post-clerk** target. Even identical manifest targets allow different page allocations. The clerk metadata changed equipment disclosure mode on 42 pairs, totals placement on 90, number of pages on 32 and overflow rider count on 30. Scan profile, corridor, form style, legal-page presence and planned rider count matched throughout.
* Among 133 common admissions, 120 have identical manifest targets, 70 have identical released targets and none have identical full raw text. In 63 pairs the final answers differ by 89 populated leaf values. The field paths and list sizes were preserved. Thirteen changes were the planned booking values, 67 were equal after NFKC, case folding and removal of non-alphanumeric characters, and nine had remaining differences, three involving digits. Seven pairs differed solely in booking. The other edits occurred in free-text fields subject to OCR alignment.
* The corresponding scorer supports are identical at 8,020 field, 1,335 category and 648 cargo facts in each arm, with decoder lengths totaling 106,115 and 106,127 tokens. Common acceptance provides a useful same-demand comparison. Claims of identical labels should use the exact-target subset and disclose its selection.

### Where the model input changed

I applied the tokenizer to [native page strings](../../src/document_ocr/spatial_inputs/paddle.py#L80) with source special tokens, assigning roles from the saved number of legal pages, duplex flag and [clerk page ordering](../../src/document_ocr/synthesis/flow_v8/clerk.py#L6337). Per-page counts sum exactly to the full encoder counts in this comparison.

| Shared 133 | Pages V8.2 → V8.3 | OCR regions V8.2 → V8.3 | Input tokens V8.2 → V8.3 | Change |
|---|---:|---:|---:|---:|
| Cover | 133 → 133 | 13,533 → 13,928 | 135,723 → 138,280 | +2,557 |
| Rider | 125 → 114 | 4,480 → 3,284 | 45,160 → 36,616 | −8,544 |
| Legal | 62 → 62 | 9,277 → 7,311 | 156,735 → 128,819 | −27,916 |
| Total | 320 → 309 | 27,290 → 24,523 | 337,618 → 303,715 | −33,903 |

The shorter legal pages explain 82.3% of the net reduction, even with no change in their count. They still occupy 42.4% of V8.3 shared encoder tokens. In the 86 common records with no legal page, cover tokens decreased from 89,268 to 87,132 and rider tokens decreased from 28,519 to 23,976. Reporting only cover-region medians would miss these differences. A useful next comparison should condition on legal-page presence, rider count and equipment count and report separately how many of those tokens describe the shipment.

## Field-level risks and evaluation design

The build summary aggregates exact and aligned fields before rejection. Its 1,836/88 and 1,842/81 totals describe the full manifests. Among survivors, V8.2 has 1,457 exact plus 72 aligned fields, and V8.3 has 1,589 plus 72. Those 72 V8.3 adjustments touched 50 documents. Of the 72, 49 preserve normalized alphanumerics and 23 change them. Four descriptions changed zero to the letter O and one delivery-agent address changed a lowercase L to one. These are OCR-facing text edits, distinct from changing a structured numeric weight or identifier. Their correctness depends on the field-specific transcription policy.

A concrete preventable defect affects four party addresses on three V8.3 bills. I passed the original manifest strings through [the actual PDF encoder](../../src/document_ocr/synthesis/vector_pdf/renderer.py#L54). Its replacement of unsupported characters including İ, Ż and Ł produced eight question marks. All four outputs matched the submitted target values exactly and were present in the OCR after joining line breaks. The text was already damaged before OCR. The same three-document signature occurs in V8.2. A wider screen for non-CP1252 manifest strings and question marks in final targets finds matching document sets of size 21 in C and 18 in D. These latter counts are a screening signature. The more specific production-encoder replay was done on V8.3. An OCR-facing transcription can be faithful to a defective source. Verify glyph coverage before fitting, rerendering and observing again, with the original and observed text both retained.

Three V8.3 survivors intentionally have no B/L number. The [sampler](../../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L2972) allows omission, and C and D contain 27 and 31 such rows. The [real-donor build](../../scripts/r38_baseline/build.py#L232) requires a bill number for its training identity checks. A synthetic arm needs explicit treatment of legitimate missing values before sharing those checks. Retain the identity, shipment group, hash, equipment and booking checks. Never invent a number or treat absent numbers as equal shipment keys.

| V8.3 release compared with | Shared train IDs | Shared normalized B/L values | Shared equipment values | Identical targets | Identical raw OCR hashes |
|---|---:|---:|---:|---:|---:|
| V8.2 screen | 133 | 131 | 343 | 70 | 0 |
| C training | 148 | 145 | 391 | 79 | 0 |
| D training | 142 | 139 | 399 | 78 | 0 |

These are set intersections, with absent B/L numbers omitted, identifiers normalized as above and targets serialized with sorted object keys and original list order. All 184 requested seed values already occur in both historical training manifests. **Keep the screen for paired engineering tests.** Use disjoint shipment seeds for an unseen-synthetic test. For a full-scale comparison with the donor baseline, bind a new complete training population and its provenance separately, enforce the same trainer limits, retain the fixed update count and evaluator, and report losses and gains over all requests alongside matched survivors. The old 160-row screening file cannot by itself answer whether the next extractor will beat C, D or the updated donor recipe.
