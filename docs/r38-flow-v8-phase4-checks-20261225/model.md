# Phase 4 model replay and controlled input changes

[Back to the independent review](../r38-flow-v8-phase4-independent-review-2026-12-25.md) · [Local replay guide](replay.md)

## Why run the model again?

There are two distinct questions. Does the trained model assign low probability to the right answer on real input, even if it has made no earlier mistakes? If we change one property of the input, do the same model's decisions change? These can be measured without retraining. The amount a *new* extractor would gain from changing its training distribution remains an experimental question.

I used local LoRA and spatial weights at five checkpoints. P denotes Phase 4, B R37 Option B and O original V8. The digits indicate optimizer steps. Every teacher-forced prediction conditions on the correct preceding target tokens, including on bills where free decoding failed. The reference stays fixed. Loss is negative log probability in nats. A smaller value means the correct continuation is more probable.

### Verification

* The two current real source files match the Phase 4 configuration hashes. Rebuilding the encoder inputs with the saved tokenizer and production spatial alignment reproduced every cached input ID, page, spatial role and float feature on 149/149. No page clipped. Re-encoding compact reference strings with the target EOS exactly reproduced every target sequence. Input order and all attention masks also matched across the four training runs. See the [score replay](score.md) for historical v2 reference changes.
* The replay uses the pinned T5Gemma 2 270M–270M base, SDPA, bf16, each checkpoint's own fp32 spatial module and named LoRA adapter, in evaluation mode. The decoder's standard right shift and logit softcap are retained. The final vocabulary projection runs in chunks of 256 hidden positions. Scores are computed on all valid target positions via fp32 cross entropy. Chunking keeps the vocabulary tensor small. The final sweeps peaked around 7.52 GB of allocated GPU tensor memory on the local 4090.
* Order bills by descending source length and use batches of two, padding to multiples of eight. Matching the logged trainer number requires averaging the within-batch token means across batches, including the final singleton on Ext as one batch. The first two numeric columns below reproduce all seven available archival comparisons to better than 0.000001. The final two give every bill equal weight and are used for decomposition and paired changes.

| Checkpoint | Val trainer mean | Ext trainer mean | Val equal bill | Ext equal bill |
|---|---:|---:|---:|---:|
| O124 | .168235 | .167278¹ | .170264 | .167169 |
| P124 | .127748 | .133747 | .128980 | .134890 |
| P186 | .132507 | .143000¹ | .133984 | .144119 |
| B124 | .093551 | .102646¹ | .093523 | .102332 |
| B186 | .096170 | .108185 | .096361 | .107526 |

¹ New teacher-forced measurements only. No official free-generation score exists in this comparison for those Ext checkpoints. I did not use them to change model selection.

P124 improves on O124 on 52/60 Val and 70/89 Ext documents. On Ext the equal-bill difference is −.03228 [−.04044, −.02424]. P124 loses to B124 by .03256 [.02433, .04112] and to B186 by .02736 [.01866, .03599]. P186 loses to B186 by .03659 [.02720, .04592]. P186 improves on P124 on 28/89 Ext bills. Its mean deterioration is .00923 [.00469, .01401]. The hypothesis that training for two more epochs reliably eliminates the observed gap receives little support.

Throughout this appendix intervals are paired 2.5th and 97.5th percentiles over 10,000 resamples of documents with seed 20261225. These are exploratory checks of sensitivity to the sampled bills. They do not address correlated templates, checkpoint choice, repeated hypothesis tests or training seeds.

## Where the conditional loss differs

For each bill, subtract B186's token loss from P124's at every aligned reference token, divide by the total number of nonpadding target tokens in that bill, then sum by group and average over bills. This makes contributions additive. Negative terms favor Phase 4. Each grouping is a separate accounting of the same total.

| Target portion | Val contribution | Ext contribution |
|---|---:|---:|
| All tokens | .03262 | .02736 |
| Inside string values | .02083 | .01881 |
| Inside JSON field names | .00560 | .00297 |
| Delimiters, quotes and other structural tokens | .00527 | .00297 |
| Unquoted scalar values | .00092 | .00261 |
| End of sequence | <.00001 | <.00001 |

A token intersecting the interior of a quoted value or field name is assigned to that content, even if it includes a punctuation character. A wholly structural token may decide whether to close a list, add another row or start another field. The partition cannot identify a pure grammar cost. It explains why one cannot infer that a score loss on malformed output is all syntax.

| Top-level group or selected value within it | Val contribution | Ext contribution |
|---|---:|---:|
| All goods | .01850 | .01615 |
| ↳ Description strings | .00619 | .00795 |
| ↳ Marks strings | .00604 | .00197 |
| ↳ Package quantity values | .00208 | .00155 |
| All parties | .00624 | .00761 |
| ↳ Address line strings | .00408 | .00287 |
| All transport | .00516 | .00271 |
| ↳ Carrier name strings | .00310 | .00069 |
| Service mode | .00212 | .00151 |

The second table is selected detail. Indented values overlap their parent. Top-level membership uses the token's first character. Leaf assignments use parsed compact JSON value spans and token offsets. Punctuation at a field transition may be assigned to the surrounding structure. Under P124, the Ext gap on the 64 bills that parse is .02188 versus .04140 on the 25 malformed bills. The larger value on malformed bills is consistent with harder documents. It cannot establish the direction of causation.

## Where the shipment text diverges

The archived Option B path has an unusually useful control. It retains the sampled target, linguistic output and batch record for each accepted scenario. I stripped the run prefix from the 1,488 training document identifiers and joined to `raw_batch/generation_lineage.jsonl` and `batch_records.jsonl`. Each selected scenario has a distinct scenario seed. On 1,465 of 1,474 nonempty batch descriptions, the concatenation of cached `goodsDescriptionLines` matches the entire normalized batch value after uppercasing and retaining ASCII alphanumerics. This cross-check uses `llm_linguistics_cache.jsonl`. The remaining nine are not counted as matches. Source code applies surface variations and may change punctuation or content. The recorded model in that historical run was `openai/gpt-6-luna`. There were no new provider calls.

* In `src/document_ocr/synthesis/direct_layout/r35_llm_linguistics.py`, `apply_r35_linguistic_output` starting at line 2018 merges description lines, selected marks, handling, party and carrier material into a copy of the scenario. The batch manifest documents wider processing too. Before-to-after differences are a measure of that pipeline.
* In `scripts/build_flow_v8_stage3_dataset.py` lines 94–142, `sample_r35_document_spec` feeds the request and retained scenario directly. The sampler draws a commodity in `direct_layout/r35_scenario_sampler.py` around 1895–1905 and starts from its description at 2007. It samples marks around 2126–2241. A phrase bank is in use, but this path has no corresponding per-shipment language completion. The generated manifest and training file provide the before/after OCR check.
* The measured four populations each have one goods object per bill. Description lengths are in characters. Marks are joined with one space. Percentiles use linear interpolation. Missing fields are excluded from length summaries.

| Population | Descriptions | Median | 90th | Longest | With digits | Over 100 | Over 156 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Phase 4 all 1,720 manifests | 1,705 | 48 | 82 | 156 | 309 | 66 | 0 |
| Phase 4 selected before OCR | 1,473 | 48 | 82 | 156 | 266 | 49 | 0 |
| Phase 4 training | 1,473 | 48 | 82 | 156 | 265 | 49 | 0 |
| Option B selected sampled target | 1,474 | 47 | 84 | 196 | 273 | 58 | 4 |
| Option B selected batch and training | 1,474 | 57 | 191.7 | 392 | 735 | 362 | 193 |
| Val | 60 | 41.5 | 108.3 | 561 | 27 | 10 | 2 |
| Ext | 88 | 36 | 152.1 | 426 | 38 | 14 | 9 |

The maximum 156 is an observation in this population. It is not a proposed cap. Option B's sampled-to-batch changes cover 1,444 description strings, 561 joined marks fields, 1,488 shipper names and 1,444 shipper address fields. Those four batch fields match its final training fields. The corresponding Phase 4 manifest-to-final changes are 53, 34, 23 and 125. This comparison alone does not classify differences as OCR errors. The 90th percentile length of marks is 56 in Phase 4, 56 in Option B before language completion, 102.2 afterwards, 98.6 in Val and 75 in Ext.

A description appears as a complete isolated OCR region after ASCII alphanumeric normalization on 52.9% of Phase 4 positives versus 36.2% Option B, 35.0% Val and 43.2% Ext. Among descriptions at least 12 normalized characters long whose first 12 appear together in an OCR region, that region starts with the prefix in 99.7% of 1,438 Phase 4 matches, 92.5% of 1,433 Option B, 88.5% of 52 Val and 80.8% of 73 Ext. Vary surrounding clauses and where the entry begins. Uniformly padding descriptions or inserting random digits would teach a different behavior.

### Does the tail matter?

The split at 100 characters is descriptive. All contributions use the entire 89-document denominator.

| Ext description set | Bills | Contribution of description value tokens | Both parse | Exact P124 / B186 |
|---|---:|---:|---:|---:|
| Present | 88 | .007952 | 57 | 27 / 35 |
| Over 100 | 14 | .005015 | 7 | 1 / 2 |
| Up to 100 | 74 | .002938 | 50 | 26 / 33 |
| Over 156, subset of long | 9 | .003727 | 6 | 1 / 1 |
| Uppercase, overlapping | 80 | .007454 | 52 | 24 / 31 |

Exact here means the one goods object's description agrees after trimming outer whitespace and uppercasing. The loss is case-sensitive. Longer strings offer more chances to make an error. On the combined real panel, long examples account for .00448 of .00724 description loss difference. Even on the 79 shorter examples without digits, P124 has higher description loss on 56, and exact hits on shared parseable outputs are 29/51 versus 37/51. A language pass is a particularly well-motivated experiment, with quality checks for fact consistency, commercial detail, plausible shorthand and natural line breaks. There is no basis to assign a specific expected F1 gain or require a particular provider.

## Input interventions

The interventions below use existing real observations for diagnosis only. Several use the reference to locate evidence or protect values. They are unsuitable as inference preprocessing or for training on the evaluation bills. I reapplied the actual tokenizer and spatial alignment after each change. All originals replayed exactly before editing. The same document pairs were used for batching. An edit can change the number of tokens, subtoken positions and neighboring deltas. There is no claim of pixel fidelity under an edit. All effects are on fixed models with the same answers.

### Carrier signature placement

On 48 real covers, an OCR region with center below 65% of page height from the top contains a standalone CARRIER cue preceding the entire normalized legal name of at least six alphanumerics. I split the region immediately before the name. The control split is immediately before CARRIER, leaving the cue with the name. Both preserve all non-whitespace characters, their order, and the original vertical span. Horizontal width is divided by source character positions and region indices are regenerated. This intervention changes both OCR tokenization and spatial grouping. Both splits changed the token sequence on every bill. I used the first eligible occurrence per cover. The broader observational count of 54 in [the field audit](fields.md) allows other cue positions.

The measurement is the sum of conditional losses on the carrier name string per bill. A hit means every token overlapping that value ranks first under its correct prefix. This measures a local decision with the rest of the answer supplied up to that point.

| Model | Original | Control split | Before name | Lower loss than original | Original → before-name hits |
|---|---:|---:|---:|---:|---:|
| P124 | 6.521 | 6.494 | 4.819 | 44/48 | 20 → 24 |
| P186 | 6.460 | 6.281 | 3.615 | 44/48 | 18 → 26 |
| B186 | 1.280 | 1.443 | 1.102 | 26/48 | 36 → 37 |

Relative to the control, P124 improves on 45/48 with a change of −1.675 [−2.399, −1.042] nats. B186 changes by −.341 [−.562, −.137]. The paired difference between these effects is −1.334 [−2.133, −.614]. The effect against the unedited input is visible in each split, 24/27 Val and 20/21 Ext for P124. The model still trails B186 after the edit. A separate diagnostic prepending a signing phrase to a bottom region on 45 covers without the top-name proxy gave no similar rescue. P124 mean loss rose from 6.847 to 7.074 and the control phrase reached 7.530. This strengthens the case for changing the placement of cue, signatory and carrier in training.

### Capitalization

I altered only cover text. Contracted words and OCR errors can make exact word matching imperfect. The more aggressive tests are deliberately stress tests. Values below average the per-document mean token losses over all 149 references. The last column is P124's change minus B186's change. Lower favors P124.

| Cover edit | P124 change | P186 change | B186 change | Relative change P124 vs B186 |
|---|---:|---:|---:|---:|
| Uppercase standalone ASCII words ≥2 letters absent as substrings anywhere in the reference, ignoring case | −.00034 | −.00003 | +.00157 | −.00192 |
| Uppercase ASCII letter runs unless present as a word in any string value of the reference | −.00109 | −.00188 | +.00207 | −.00316 |
| Uppercase all ASCII letter runs | +.08214 | +.08904 | +.09270 | −.01057 |

The first edit raises the pooled median uppercase region fraction from 49.5% to 56.4%. The second raises the respective Val and Ext medians from 49.1% and 49.5% to 71.5% and 72.1%. Its relative effect is −.00316 [−.00497, −.00144] against an original pooled gap of .02948. The P124 change alone spans −.00251 to +.00019. Unrestricted uppercasing damages literal copying with the unchanged target. A differential response to capitalization is credible. A claim that these effects explain all the measured real loss or cause invalid JSON would go beyond the experiment. An edit at inference may behave very differently from a change during training.

### Service disclosure

I found 38 real bills with both endpoints labeled container yard and a matching visible CY/CY or CY-CY variant without an explicit cue in that region. Twenty-seven were standalone. On the first eligible match per bill I prepended each caption inside the same box. The span covers the service section from its field name through its object. Hits require every intersecting token to rank first. Shared gold prefixes can make this easier than generating the section from scratch.

| Model | Original hits | GENERAL NOTE | SERVICE MODE | MOVEMENT |
|---|---:|---:|---:|---:|
| P124 | 23 | 16 | 18 | 21 |
| P186 | 11 | 18 | 21 | 24 |
| B186 | 33 | 33 | 34 | 36 |

MOVEMENT changes P186 service-span loss by −.745 [−1.574, −.030] and P124 by −.714 [−1.879, +.255] versus the original. The neutral edit also moves counts. Word counts and widths differ between cues. The result supports sensitivity to disclosure but does not support a universal rescue at the selected checkpoint. Test cue absence, proximity and competing references on stable synthetic facts.

### Single-container separators

Among 74 real one-container bills with a matching standard-shaped ID in a single region, 60 have only tight matches. Inserting a space after the four letters and before the final digit leaves P124 at 56/60 local hits. Removing internal separators on the other 14 leaves P124 at 10/14. The probe tests the two names `containerInformation` and `splitGoodsPlacement` under the correct prefixes. It is intentionally limited. Earlier punctuation or emissions can already have taken a free decode down a different branch. The [observational association](single.md) justifies varying ID formatting along with headings, geometry and distractors. These edits alone show little evidence of a universal remedy.

## Interpretation limits

All experiments here are diagnostics on existing snapshots and repeatedly inspected panels. They can identify missing variation, trusted comparisons, effects on conditional probabilities and priorities for paired generation. They cannot establish that an intervention improves downstream training. Prefer the fixed-forms factorial test in the main review before attributing the remaining difference to learned topology.
