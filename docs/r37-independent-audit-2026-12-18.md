# Independent audit of R37-v2 Bill of Lading extraction

18 December 2026 · Investigation and model evaluation only · No SFT, RL, relabeling, synthesis run, model change or data change

## Decision

**Keep the 12,000-document build on hold. Retain the donor-free generator and the current backbone for the next comparison.** The most important test is how the same extractor handles **the same evidence decision** on fresh samples from the generator and on real OCR. The current checks largely ask if the generator printed the requested value, if the layout resembles a real form, or if the result parses. A container number can pass its checksum and still refer to the wrong shipment. An importer ID can be visible and still be assigned to the wrong party. Visibility, ownership, omission and set completeness need separate tests.

The main outcome is a real transfer deficit on shared fields. Correcting the evaluation does not make it disappear. There are also important errors in the story used to decide what to fix. In particular, the zero-container score cannot diagnose the reported failure, the carrier exposure audit has no carrier data, the supposed unseen group is a similarity threshold, and the reported train/eval loss ratios divide different objectives. The two real validation sets have been used extensively to develop the generator. Neither tests transfer to a representative UAE import population.

**What I would fund next** is a set of paired documents that differ in one evidence decision, followed by a small matched native-R35 training comparison. Measure the marginal benefit of real examples as an experimental control, keep a zero-donor arm throughout, and require an independently selected real test panel before claiming a production improvement. A real-600 run is a learning-curve point. It cannot establish an architecture ceiling. The detailed sequence and stopping rules are below.

### Findings that change the decision

| Check | Result | What it establishes |
|---|---|---|
| Fresh R37-v2 generation on 68 accepted synthetic bills excluded from training | **0.9750** composite vs **0.8566 / 0.8311** on real Val / Ext | The checkpoint can extract the expanded task under familiar generator conditions. It fails to transfer that accuracy. |
| Fresh R34-v2 inference on today's 149 real inputs, common field mask and constrained decoding | R34 leads by **7.01 points on Val** and **1.57 on Ext**. The latter interval spans zero. | The baseline advantage depends on which panel is used. Even R34 gets 0.8726 on Ext under this mask. |
| Perfect answers substituted on all malformed R37 generations | Only **0.8831 / 0.8762** | A substantial semantic gap remains even with impossibly good recovery of failed JSON. |
| Conditional data coverage | **19** bills in two unsupported cargo states account for **88/171** relation errors. **30/34** parseable real multi-ID roles receive a single ID. | Current generation and acceptance rules omit decisions the model repeatedly gets wrong. Their individual causal effects require controlled training. |
| Historical pilot rescore | One apparent **−3.16** point schema penalty becomes **+0.08** | A scoring defect materially affected architectural reasoning. |
| Production geography | **0/149** confirmed UAE discharge ports | The current evidence cannot establish deployment quality on UAE imports. |

### Reading guide

| Start here for | Sections |
|---|---|
| Baseline and transfer | [1. Scope](#1-evidence-and-scope) · [2. Scoring defects](#2-measurement-audit) · [3. New inference results](#3-two-new-checkpoint-experiments) |
| What the model gets wrong | [4. Error budget](#4-native-r35-loss-budget) · [5. Equipment and cargo](#5-equipment-and-cargo-provide-a-concrete-explanation-for-part-of-the-transfer-failure) · [6. Parties and boundaries](#6-party-extraction-copy-boundaries-and-negative-examples) · [7. Gold and geography](#7-reference-quality-and-geography) |
| How previous checks missed it | [8. Generator checks](#8-why-the-generator-gates-missed-this) · [9. Training](#9-training-exposure-and-alternative-models) · [10. RL](#10-rl-is-downstream-of-these-errors) |
| What to try next | [11. Dossier answers and experiments](#11-recommended-investigation-before-committing-to-scale) · [12. Fast screen, design and research](#12-a-reusable-synthesis-and-evaluation-approach) · [13. Reproduction and limits](#13-reproduction-notes-scope-and-open-questions) |

Numbers described as replays or probes below were computed in this review. A historical result means it came from an existing report or training artifact. A counterfactual is a score calculation that uses the answer key. Its gains may be unattainable. Recommendations are proposals, with no approval or execution implied.

## 1. Evidence and scope

### Snapshot

This review used the live working tree at Git HEAD `127ce0958b18764c49717fb1993d7d326fa57ae8`. It included pre-existing modified and untracked files. A clean checkout of that commit alone will not reproduce this review. Paths are relative to the project root unless prefixed with `Brain/`. That prefix denotes the user-supplied directory `C:\Users\David\.gemini\antigravity\brain\57a01362-72e2-4a5c-9010-f553fe9b17a0` (WSL mount under `/mnt/c/Users/David/`). The external scratch scripts and run artifacts are local evidence. Some may be absent from Git. I used document ordinals and aggregate statistics instead of republishing customer OCR.

| Name used here | Source |
|---|---|
| Dossier | `Brain/r37_comprehensive_second_opinion_dossier.md`, especially §§1, 5, 7–9 |
| Forensics | `Brain/r35_v30_exhaustive_forensic_audit.md`, especially §§4, 8, 10, 12–16, 18–24 |
| Earlier diagnostic work | `Brain/corpus_1918_and_pilot_findings.md`, `Brain/zero_training_validation_and_template_race.md`, `Brain/pilot10_r35_validation_gold_audit.md` and the scripts in `Brain/scratch/` |
| R34 | `artifacts/kie-training/r34-r64-local-e12-spatial2d-flow-inpaint-ipf12000-v2/`, step 1500, and `data/curated/mpci-bl-r34-paddle-spatial-v1/` |
| R37 | `artifacts/kie-training/r37-v2-prescale-gate-1500-50lc-50b-fg0/`, steps 124 and 186, primarily 186 |
| Synthesis batch | `artifacts/r37-v2-prescale-gate-1500/raw_batch/batch_records.jsonl` and its sibling directory of HTML |
| SFT-1488 | `artifacts/r37-v2-prescale-gate-1500/train-1500.jsonl` |
| Val-60 and Ext-89 | `data/curated/mpci-bl-r35-paddle-spatial-v1/validation-r35.jsonl` and `validation-ext-r35.jsonl` |
| Predictions | `Brain/scratch/preds_r37_v2_fg0_st{124,186}_{val60,ext89}_{unc,llg}.jsonl`, with the production step-186 unconstrained predictions cross-checked against `R37/predictions/{validation,test}.jsonl` by document ID |

I recalculated SHA-256 over each of the three active R37 files. These match the run's `dataset-report.json`. All 1,637 embedded `joinedRawTextSha256` values also match the UTF-8 bytes of the corresponding text.

| File | Records | SHA-256 |
|---|---:|---|
| SFT-1488 | 1,488 | `d2c42ecaceff2e0ed2aa8bc558bab1d5aa2e8a9ee54870c804f9edd91d31d275` |
| Val-60 | 60 | `7ffb0a70cd31351b355f0668f21832b694bd2a214e3705aa1d11011b7b3647fb` |
| Ext-89 | 89 | `6943c41ee52d4e70523016ba3d749c737ce357625e3c49a037a499dcd1b65780` |

### What changed along the way

The problem is sparse **semantic extraction** from a particular OCR surface. Downstream mapping to an MPCI/CUSCAR form is a separate contract. The distinction matters for party ownership, transport-document identifiers, shipment-level ACID, marks, seal ownership and package composition. I used the active task, schema and [§17 of the labeling reference](../BILL_OF_LADING_LABELING_REFERENCE_V2.md#17-r35-schema--policy-addendum-locked-2026-12-10) for R35. The [historical semantic design](mpci-kie-semantic-schema-v2-design.md) explains the separation. Its older wire format and the older GLM-based text in §1 of the reference should not be mistaken for the R37 input. See also the [R35 ontology audit](analysis/r35-schema-ontology-and-completeness-audit-2026-12-10.md) and the [R34 roadmap](r34-spatial2d-dataset-and-synthesis-roadmap-2026-12-03.md). I evaluated the project's extraction rules. Legal compliance and an end-to-end replay of every downstream form transformation are outside this review.

1. R34 combined real OCR with new content in compiled real layouts, then spliced intact donor regions into learned macro layouts. Its actual run configuration specifies 600 real, 11,052 donor-reflow and 6,493 Flow/inpaint rows, sampled by iterative proportional fitting at 12,000 examples per epoch. The last track uses 5,204 distinct source IDs. Counts of records, layouts and independent examples differ. At epoch 6 the optimizer had made **1,500** updates.
2. R35 changed the output language as well as the training distribution. `bill_of_lading_r34.py:105–110,150,163` already contains original and master bill numbers, consolidator and VGM. Treating every field named in the dossier as newly introduced is inaccurate. Clear changes include document type, carrier name/code, typed party identifiers, structured seals, marks, package axes and a stricter handling policy. Compare the [R34](../src/document_ocr/label_schemas/bill_of_lading_r34.py) and [R35](../src/document_ocr/label_schemas/bill_of_lading_r35.py) contracts.
3. R35–R36 shifted from direct layout reuse toward generated documents, modular renderers, then a pool of compiled Jinja templates. The underlying [Flow architecture](macro-layout-generation/06-dit-flow-21slots-inpainting-and-flowedit.md) predicts macro structure. Table cells, captions, text order, evidence and typography are also determined by the renderer. The v5 blueprint manifest (`artifacts/macro-layout-flow-v5/v4-dataset-manifest.json`) records 1,870 page-zero examples including 490 gold-real and many silver records. I found zero exact Val-60 or Ext-89 document-ID hash suffixes in either v5 blueprint JSONL. That scan cannot prove semantic novelty across ID systems.
4. R37-v2 uses **1,488** retained documents, 31 updates per epoch, 186 updates by epoch 6, 40 warmup steps and no focal term. R34 used 250 updates per epoch and 120 warmup steps. Even the relative warmup fractions by the checkpoints compared are different. The runs also differ in page encoder, sampling, target, language distribution, layout source and total exposures. A comparison of checkpoints answers a performance question. It does not isolate a training cause.
5. The serving object is the sequence of Paddle regions, ordered pages, token boxes and page/role information. In this series the application feeds raw page text and learned spatial features to T5Gemma-2 with a rank-64 rsLoRA adapter. There is no need to learn the appearance of an image detail which never changes those inputs. Conversely, row merging, token splits, caption proximity and physical line interleaving matter even when the page looks professional. See [training data](../src/document_ocr/training/data.py), [token alignment](../src/document_ocr/training/spatial_alignment.py) and [spatial embeddings](../src/document_ocr/training/spatial_embeddings.py).

**Three distinct goals** should be tracked separately. R37 removes the need to fill an individual real donor at generation time. Its carrier profiles, learned layout priors and calibrated rules still use information derived from real B/Ls. A generator which needs no real examples of a new document class would have a stricter cold-start requirement. Even if that goal is met, independently collected real evaluation data is essential to make a transfer claim.

## 2. Measurement audit

### 2.1 What composite F1 rewards

I used [`training/metrics.py`](../src/document_ocr/training/metrics.py), in particular lines 225–380, 396–414, 450–514 and 537–609, and [the list matcher](../src/document_ocr/training/metric_matching.py). The case-insensitive scoring path case-folds strings and aligns list items before computing fact sets. For each of fields, cargo relations and categories, sum TP, FP and FN across documents and calculate `2TP / (2TP + FP + FN)`. The headline is the arithmetic mean of those **three pooled F1s**. Individual bills consequently carry unequal weight. A long manifest can supply dozens of equipment and quantity facts. A misassigned party ID can cost both a field and a category. A placement quantity can cost both a field and a relation.

- A JSON failure supplies an empty set of predictions and leaves all reference facts in the denominator. A parseable but schema-invalid object still earns partial extraction credit. This is sensible for diagnosis, but operational acceptance requires separate numbers.
- If a component has no gold or predicted facts, the implementation returns F1 zero. Thus when scoring just the 20 bills with no labeled container, cargo F1 **must be zero even under perfect predictions**. Native self-scoring caps the reported composite at 2/3 for this subset. The same issue can affect other unsupported components of a narrower projection. On such slices report false-positive bills, abstentions, malformed responses, field F1 and component support. Keep the historical global metric intact to compare runs.
- The active R35 schema checks constraints beyond the JSON grammar, including ISO check digits, uniqueness and cross-references. [LLGuidance](../src/document_ocr/training/constrained_decoding.py) masks token choices against a compiled schema. It does not check the shipment, resolve OCR ownership, or force completion by the allowed length. Retain the full application validator.

### 2.2 Broken carrier and detail tables

`Brain/scratch/eval_r37_v2_gate.py` reads `target.transport.carrierName` in `_carrier_key` and builds exposure counts from R34 Real-600. **Zero of those 600 targets has that field.** Consequently all 60 and all 89 go into the zero-exposure bucket in this report. The same function's subgroup code looks up names such as `extraction_field_f1`, `extraction_relation_f1`, `extraction_json_valid_rate` and `extraction_schema_valid_rate` with numerical defaults. The real keys include `field_value_f1`, `cargo_relation_f1`, `json_valid` and `schema_valid`. The top-level `extraction_composite_f1` is real. Some printed submetrics are spurious zeroes. This finding applies specifically to this evaluator.

A valid exposure study needs an independently derived, frozen identity for each carrier **and** form revision from OCR/source inventory. Keep unknown separate. Reconcile the bucket sizes, recompute the pooled metrics from the bucket fact counts and fail if a metric key is missing.

### 2.3 The 42/18 split does not establish memorization

`Brain/scratch/probe_v21_1000_proof.py:219–232` creates the flag by taking the maximum cosine similarity of unit-normalized, 174-dimensional first-page spatial fingerprints against 600 real train records and comparing with 0.75. See [`realism_audit.py:125–167,228–240`](../src/document_ocr/synthesis/direct_layout/realism_audit.py). Later scripts import the flag from saved predictions. Recomputed flags matched all 60. The fingerprint measures geometric occupancy and coordinate histograms. It does not identify a source template, a family or a memorized label.

| Nearest-neighbor reference pool, threshold 0.75 | Val-60 hits | Ext-89 hits |
|---|---:|---:|
| R34 real 600 | 42 | 28 |
| R34 real + reflow + Flow/inpaint | 48 | 40 |
| R36 training | 2 | 4 |
| R37-v2 training | 0 | 0 |

Six original “unseen” Val rows (zero-based 0, 3, 4, 7, 38 and 43) pass against donor synthetics alone. Lowering the threshold to 0.70 moves real-only Val hits from 42 to 48 and R37 from zero to five. I retain the original split below for continuity and call the groups high/low similarity. A hit is not a leak. The lack of hits is not proof of unseen carrier families either.

The R34 sampling replay used the three source hashes and frozen ordering, `extract_ipf_features`, `build_stratified_ipf_plan`, exact comparison against `ipf-sampling-plan.json` and [`samplers.py:506–536`](../src/document_ocr/training/samplers.py), seed 424. By epoch 2 the cumulative fingerprint hits already matched the full pool. The first six epochs reconstruct 38,400 Flow draws, 31,038 reflow and 2,562 real, covering 18,123 distinct rows. This is a reconstruction from the saved plan. The ratio of training presentations at the two headline checkpoints is 72,000 / 8,928 = 8.06. The ratio of unique available documents is 18,145 / 1,488 = 12.19.

### 2.4 Two different projections were called “R34 core”

**Earlier pilot scoring defect.** `Brain/scratch/pass4l_matched_n600_attribution.py:60–102,123–145` and `v32_gate_c_eval.py:193–207` first strip R35-specific facts and then canonicalize as R34. On an exception the code appends the **original unprojected prediction**. A parseable response with an unrelated validation violation can therefore be compared with the reduced reference while still carrying every R35-only field. This incurs extra false positives. A model trained to emit the smaller target has no such exposure.

I checked the saved `pass5_preds_arm_v{33c,34,35}_pilot1200_{core,native}_{val60,ext89}.jsonl` pairs. In the diagnostic rescore, apply the same historical strip to every parseable dict, leave unparseable text unparseable and score the resulting objects through the existing partial-credit path. Do not waive native schema validity. In the v34 pilot, 10 Val and 31 Ext predictions hit the old failure path.

| 1,200-row pilot | Split | Trained on reduced core | Native trained, old projected score | Native trained, consistently stripped |
|---|---|---:|---:|---:|
| v33c | Val | 0.8944 | 0.8088 | 0.8561 |
| v33c | Ext | 0.7926 | 0.7858 | 0.8334 |
| v34 | Val | 0.8677 | 0.8361 | 0.8685 |
| v34 | Ext | 0.8414 | 0.7835 | 0.8259 |
| v35 | Val | 0.8450 | 0.8293 | 0.8804 |
| v35 | Ext | 0.7832 | 0.8029 | 0.8469 |

These lowercase pilot names refer to generator iterations. The R34-v2 baseline is separate. All six document-paired bootstrap intervals for the consistently projected native minus core difference include zero. For v34 they are approximately [−0.0634, +0.0675] and [−0.0570, +0.0267]. **The claimed fixed 3.2–8.6 point cost of longer JSON is unsupported.** A cascade is possible on individual documents. These comparisons cannot assign its cost. The oft-cited 0.8944 Val and 0.8414 Ext are best results from *different* pilots. At matched 600 the v34 pilot versus donor comparison was 0.8713 vs 0.7966 Val and 0.7823 vs 0.7979 Ext. It was not a win on both.

**Later scoring uses a different representation.** `Brain/scratch/benchmark_v25_500_gpu.py:73–123,398–410` emits REC21 under `typeOfPackages` and can substitute `PK` on resolution failure. Historical R34 commonly stores `typeCategory`, which also yields a package category fact. R35 Val gold passed through this projector matches **0/60** original R34 targets exactly and scores about **0.9532** against them. That does not invalidate R37 native F1. It means 0.8895 projected cannot be subtracted from the historical 0.9471 as if only the model had changed. The older stripped-core comparison gives 51/60 exact against original R34 labels and 58/60 against the later aligned set. Page contents match across the 60.

### 2.5 A small input mismatch and a major reporting distinction

The [prompt loader](../src/document_ocr/training/prompting.py) discards the template file's final newline for input-only tasks. The file is 18 bytes and the resolved prompt is 17. The external gate evaluator reads the raw template and splits it literally. This adds one input token for 58/60 and 87/89, with no length change on the other four. R37 step 186 UNC is exactly the production output by ID on 60/60 and 89/89. Its reloaded LLG run uses merged weights, different batches, the raw suffix, repetition stopping and 2,400 new tokens. Production UNC uses a 3,600 total-length limit. Treat the observed difference as a measured change in evaluation pipelines. The comparison cannot isolate the grammar's contribution.

I separately evaluated the same merged checkpoint, changing **only** the terminal suffix under single-example teacher forcing. At step 186, resolved vs raw NLL was 0.097429 vs 0.097384 on Val and 0.107920 vs 0.107950 on Ext. A discrepancy is real, but too small in this test to explain the loss gap. I did not establish byte-equivalence of greedy generations under both prompts. The comparison in §3 uses the same raw convention for both models.

## 3. Two new checkpoint experiments

### 3.1 Does this model generalize to other samples from its own generator?

**Yes, substantially better than to the two real panels.** This is the most diagnostic result of the investigation. It holds with identical weights, output schema, inference procedure and loss calculation. No new training was needed.

I used the SFT run's own raw batch to recover examples outside its training file. I excluded selected shard-prefixed IDs, re-applied [`_normalize_clean_r35_record`](../scripts/build_r35_donor_free_dataset.py#L112) with `require_gate0_clean=True`, then excluded matching text hashes and nonempty B/L numbers (uppercased and trimmed) against train, Val, Ext and earlier retained rows. That left **68** unused, accepted examples. Of these, 38 are large carrier, 30 boutique, 39 AE, 14 EG and 9 have no containers. Every template ID or fallback structural engine has appeared in SFT. This is a convenience sample of the same generator, filtered by its own acceptance rules. It tests transfer to new content under known generation conditions. It does not test new layout families, independence of latent scenarios, or the correctness of synthetic labels.

I loaded R37-v2 checkpoints 124 and 186 with their spatial sidecars, using the offline base and merge path in `Brain/scratch/eval_r37_v2_gate.py`. I rebuilt examples from pages with the resolved empty suffix. IDs, input IDs, labels, spatial page IDs and spatial role IDs matched the run's cached Arrow records in `artifacts/kie-training/cache/tokenized/{train,validation,test}-4e2fe2ef*` on all 60, 89 and a uniform 160 training rows. The sample uses sorted `numpy.random.default_rng(20261218).choice(1488, size=160, replace=False)` indices. This comparison checks the enumerated columns. It does not certify every floating-point box or OCR region.

For each pass I used `benchmark_v25_500_gpu.py:280–337`, evaluation mode, batch one, BF16 autocast on CUDA, float32 unreduced cross entropy in 128-token chunks, summed over all non-padding positions including EOS and divided by total scored tokens. The model sees the reference prefix. Smaller is better.

| Panel | Step 124 | Step 186 | Change |
|---|---:|---:|---:|
| SFT subsample, 160 | 0.015148 | 0.011700 | −0.003448 |
| Unused synthetic, 68 | 0.021383 | 0.018120 | −0.003263 |
| Val-60 | 0.091148 | 0.097429 | +0.006281 |
| Ext-89 | 0.101377 | 0.107920 | +0.006543 |

By step 186 the extra loss from train to fresh synthetic is 0.00642. From fresh synthetic to the real sets it is 0.07931 and 0.08980. **Both synthetic groups improve while both real groups deteriorate.** This is direct evidence of increasing specialization to the generated distribution. Memorizing individual training documents alone is a poor account of this pattern. The size of the difference also includes label consistency, sample difficulty and mix. It cannot identify which renderer component causes it.

I then ran a fresh constrained decode of the 68 at step 186 using the same raw-template convention as the archived real LLG run, sorted by input length in batches of eight with a 2,400-token limit. Scores use the native R35 task.

| Panel | Field | Relation | Category | Composite | JSON valid | Schema valid | Exact field sets |
|---|---:|---:|---:|---:|---:|---:|---:|
| Unused synthetic | 0.9671 | 0.9801 | 0.9778 | **0.9750** | 66/68 | 62/68 | 20/68 |
| Large carrier subset | 0.9586 | 0.9690 | 0.9719 | 0.9665 | 36/38 | 35/38 | 11/38 |
| Boutique subset | 0.9766 | 0.9912 | 0.9840 | 0.9839 | 30/30 | 27/30 | 9/30 |
| Egypt subset | 0.9732 | 0.9667 | 0.9677 | 0.9692 | 14/14 | 13/14 | 3/14 |
| Val-60 | 0.8228 | 0.9138 | 0.8332 | **0.8566** | 57/60 | 52/60 | 0/60 |
| Ext-89 | 0.7937 | 0.8799 | 0.8196 | **0.8311** | 82/89 | 66/89 | 0/89 |

This rules out a blanket inability of this checkpoint to emit the expanded schema accurately. It also shows why the old generator pilots were reassuring. On the generator's own terms the model works extremely well. The Egyptian subset is small but useful. Changing corridor proportions alone would leave a large difference between synthetic and real Egyptian paperwork to explain.

**Where the likelihood gap lives.** I used the same benchmark's JSON character spans and token offsets to assign tokens to keys and value paths. I aggregated token loss sums and counts by path family. Mixed tokens are approximations, and values containing punctuation are still part of the predicted task.

| Mean step-186 NLL by token family | Train 160 | Synthetic 68 | Val-60 | Ext-89 |
|---|---:|---:|---:|---:|
| Party values excluding identifiers | 0.01177 | 0.01812 | 0.14214 | 0.13001 |
| Party identifiers | 0.01029 | 0.01355 | 0.15102 | 0.17689 |
| Marks and description | 0.01425 | 0.04635 | 0.26829 | 0.40558 |
| Containers and placements | 0.01273 | 0.02102 | 0.03660 | 0.06022 |
| Keys | 0.01033 | 0.01179 | 0.04647 | 0.05204 |
| EOS | 0.00976 | 0.00998 | 0.01017 | 0.01055 |

Teacher-forced EOS loss actually **falls** from 0.01222 and 0.01206 on Val and Ext at step 124. Once the model is given the right prefix, terminating is easy. This leaves open a very different failure, in which greedy generation enters a wrong array or repeats a value and never gets back to a normal ending. Long copied text accounts for substantial token loss. Its weight in the business metric is much smaller than its token count suggests.

### 3.2 Does the R34 advantage survive consistent inputs, references and decoding?

I ran the R34-v2 `final-adapter` locally against **current R35 pages**, with its learned page encoder and exported spatial weights. The adapter file has SHA-256 `f5e8dcab993826eebeeb304ca25ae792462fa835d8cf5f100b1447c4384a2f27`, matching step 1500. R37 uses its own hybrid continuous page encoding. The base revision is `7c38f16641f455ef0685b18431faf1b17722d5a1`. I used the existing PEFT merge, BF16, SDPA and spatial reconstruction path. The companion files and local environment matter for replay.

I used `build_examples` and `greedy_decode` in `Brain/scratch/benchmark_v25_500_gpu.py` with the current task for input construction, raw input-only suffix, 6,140 per-page budget and 19,200 overall, sorted batches of eight on Val and four on Ext, greedy beam one, repetition guard and 2,400 new tokens. Generation excludes labels. Each model gets its own legal output grammar. The comparison uses the archived R37-v2 step-186 LLG responses checked against the exact document IDs in order. The new predictions were scored in memory. Against historical full R34 Val gold, the new R34 decode scores field 0.92873, relation 0.96639, category 0.96296, composite **0.95269**, JSON 60/60 and schema 57/60. The historic unconstrained comparator was 0.9471.

For a **common subset**, use current references and apply one mask to both models and the references. For each parseable object remove `documentType`, carrier name/code, all party identifiers, marks and handling instructions. Convert structured seals to their seal numbers. Retain only present quantities from package rows, dropping rows without one. Keep shared facts including original and master bill numbers, consolidator, IMO and VGM where present. Remove empty transport objects. Leave unparseable text unparseable. Evaluate with the R34 task and `structured_metrics(case_sensitive=False)`. This deliberately sacrifices some package information because the two representations differ. It is an easier task with fewer category decisions. No native score should be compared directly to it.

For uncertainty, record each document's three pairs of `2TP` and `predicted + reference` after matching. Within each group, draw its own number of documents with replacement 10,000 times, same indices for both models, resetting NumPy's default generator to 20261218. Recompute the three pooled ratios on each resample, then average and take the 2.5th and 97.5th percentiles of R37 minus R34. These are descriptive document intervals. Template correlation, selection of slices, training seed variation and repeated tuning on the panels make them optimistic for deployment.

| Common subset | n | R34-v2 | R37-v2 | Difference | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Val, all | 60 | 0.95956 | 0.88945 | −0.07011 | [−0.1141, −0.0374] |
| Val, both JSON-valid | 57 | 0.95901 | 0.90995 | −0.04906 | [−0.0759, −0.0264] |
| Val, high similarity | 42 | 0.97240 | 0.88726 | −0.08514 | [−0.1444, −0.0428] |
| Val, low similarity | 18 | 0.92519 | 0.89700 | −0.02820 | [−0.0723, +0.0154] |
| Ext, all | 89 | 0.87258 | 0.85691 | −0.01567 | [−0.0855, +0.0687] |
| Ext, both JSON-valid | 78 | 0.93654 | 0.88924 | −0.04729 | [−0.0913, −0.0146] |
| Ext, under 14,000 raw characters | 67 | 0.86877 | 0.85726 | −0.01151 | [−0.1026, +0.0999] |
| Ext, at least 14,000 | 22 | 0.88356 | 0.85615 | −0.02741 | [−0.0539, −0.0002] |

| All documents | Field | Relation | Category | Malformed |
|---|---:|---:|---:|---:|
| R34 on Val | 0.93357 | 0.96639 | 0.97872 | 0 |
| R37 on Val | 0.83937 | 0.91379 | 0.91518 | 3 |
| R34 on Ext | 0.86111 | 0.87709 | 0.87954 | 6 |
| R37 on Ext | 0.81017 | 0.87993 | 0.88064 | 7 |

**Interpretation.** The often cited 0.94 is a real result on a particular set. On the other 89 documents, even R34 scores about 0.873 on the shared task. Its apparent lead there is uncertain. R34 fails JSON on zero-based Ext indices 1, 3, 14, 16, 24 and 25. R37 fails on 1, 4, 18, 25, 26, 33 and 34. Different failed documents change the denominator and the reference facts lost. Conditioning on joint success selects an easier subset and changes the estimand. It reveals a persistent roughly five-point extraction deficit on *both* panels among the same parseable bills. It cannot replace all-document performance.

On the joint-success Val subset, shared field FP+FN rises from 360 to 752. Notify address errors go 18 to 38, consignee address 17 to 36, consignee name 10 to 30, description 34 to 52, seal numbers 18 to 33. On joint-success Ext the total goes 802 to 1,313, including seals 68 to 136, consignee addresses 23 to 49 and placement quantities 23 to 41. Counts are symmetric differences of aligned fact sets, so one substitution often contributes two. The apparent low-similarity parity is compatible with a meaningful deficit. The intervals do not establish equivalence. The advantage on familiar geometry warrants testing with family-held-out forms and matched training exposure.

## 4. Native R35 loss budget

### 4.1 Replayed results

I scored the eight saved prediction files on the current targets using `bill_of_lading_extraction_r35_reduced_direct`, case insensitive. UNC denotes unconstrained generation, LLG denotes LLGuidance. Each count pair below is JSON-valid / schema-valid out of the full group.

| Step | Decode | Val composite | Val counts | Ext composite | Ext counts |
|---|---|---:|---:|---:|---:|
| 124 | UNC | 0.78043 | 54 / 39 | 0.73452 | 73 / 38 |
| 124 | LLG | 0.82875 | 57 / 49 | 0.78036 | 82 / 61 |
| 186 | UNC | 0.83570 | 55 / 47 | 0.76929 | 68 / 37 |
| 186 | LLG | 0.85659 | 57 / 52 | 0.83110 | 82 / 66 |

Restricting step-186 LLG to JSON-parseable bills gives 0.87731 and 0.86581. Restricting it to schema-valid bills gives 0.88480 and 0.88565. The selection effect is important. Discarding invalid bills is not a recovery strategy. The real NLL in §3 worsens while both constrained F1s improve. The external script generates step-124 UNC with the 2,400-token path but reuses production step-186 UNC, so compare LLG across steps for the more consistent decoding protocol. Selecting only minimum NLL or extrapolating from the first two checkpoints can reject a better decoder. Equally, a later F1 gain does not erase the widening generalization gap.

### 4.2 What would have to improve to reach 0.94?

I performed the following diagnostic substitutions on the **aligned assessment sets**. For a designated family replace predicted fact membership with reference membership on JSON-valid documents only. Hold matching and all other facts fixed. For party identifiers include `party_identifier_type`. For placement quantities include `container_package_quantity`. For equipment include all container and placement fields, size, type and sealing party categories and all relations. For the malformed and invalid response experiments substitute the entire correct record for the affected documents. Recalculate pooled F1 after every experiment.

| Counterfactual at step 186 LLG | Val-60 | Ext-89 |
|---|---:|---:|
| Actual | 0.85659 | 0.83110 |
| Perfect answer on every malformed JSON response | 0.88309 | 0.87623 |
| Perfect answer on every schema-invalid response, including malformed | 0.89811 | 0.91819 |
| Ignore non-alphanumeric characters in aligned string field facts | 0.85861 | 0.83294 |
| Perfect carrier name and code | 0.85859 | 0.83278 |
| Perfect marks and goods description | 0.86242 | 0.83636 |
| Perfect party facts except IDs | 0.87473 | 0.84632 |
| Perfect party IDs including their type categories | 0.89188 | 0.85706 |
| Perfect party facts including IDs | 0.90988 | 0.87225 |
| Perfect quantities on placements | 0.87410 | 0.84896 |
| Perfect equipment and placements | 0.89685 | 0.88979 |
| Perfect equipment, placements and party IDs | 0.93168 | 0.91498 |
| Previous row plus perfect answers to malformed bills | 0.95624 | 0.95639 |

These are measures of error concentration. They are **not additive**. No decoder has access to these answers, and changing one object in a real response can change list alignment or later tokens. The last line requires nearly perfect correction in three large areas just to clear the old number. It is a warning against promising a one-fix return to 0.94. For a second check I also replaced arrays in parsed JSON at existing role/index positions and reran alignment on the pooled 149. Actual 0.8397 becomes 0.8681 for IDs alone, 0.8673 for placements alone, 0.8645 for container information alone, 0.8485 for names and addresses, and 0.8440 for contacts. Those independent replacements can break JSON cross-references. They support the ranking. They have no direct deployment use.

Of 165 Val category FP+FN, 94 concern party identifier types. On Ext this is 123 of 320. Of 40 and 131 cargo-relation FP+FN, 28 and 75 concern quantities. A copied paragraph can be badly wrong at relatively little composite cost. For customer use I would retain exact paragraph quality, critical-field precision/recall, exact-party and complete-manifest measures alongside the headline. A composite of 0.975 on synthetic data still yields only 20 completely correct field sets in 68.

### 4.3 Failure to stop, schema errors and length

I re-encoded the returned text without special tokens using the checkpoint tokenizer and checked the suffix with [`has_trailing_repetition_loop`](../src/document_ocr/training/t5gemma2_inference.py#L135). Text stripped of special tokens cannot reconstruct every generation-time stopping reason. The detector tests exact periods 8–64 with cycle and span requirements. It can miss non-exact and longer loops.

- Ext UNC has 21 JSON failures. Nine re-encode to 3,598–3,599 tokens at a 3,600 limit, seven of these match the exact suffix detector. Seven of the nine have **under 6,000 raw characters**. Two have 36,094 and 48,416. A reported ten-loop tally uses a character heuristic in `_classify_json_failures`. Zero-based Ext 44 is 4,610 characters, 1,583 tokens and raises `Extra data`. A long string is insufficient evidence of hitting the cap.
- For LLG, two Val failures re-encode to 2,400 and one to 907 with a repeated suffix. One Ext failure has 2,400 tokens. The other six are 432–1,087 tokens, all with repeated suffixes. All three Val failures are short by raw OCR length. Ext fails on 4/58 under 6,000 characters, 0/9 in [6,000, 14,000) and 3/22 above that. Long documents matter, yet most failures cannot be explained solely by an insufficient input window.
- Maximum **gold** target lengths including EOS are 1,540 and 2,144 here. Some long inputs reach input limits and require evidence-level truncation checks. Increasing the output budget for all bills would give several loops more room to run. At step 186, among parseable LLG responses the application validator also encounters ISO check-digit violations on two Val and ten Ext bills, and references to absent equipment on four Ext bills. These are different failure classes.
- For the next replay retain token IDs, EOS/limit/repetition/grammar termination reason, first repeated span and its JSON path, first disagreement with the reference, page cut offsets, and whether each supporting region survived. Report lost **facts** as well as lost bills. Test any recovery without gold on a fixed panel including legitimate repeating manifests. Never silently accept a partial manifest.

## 5. Equipment and cargo provide a concrete explanation for part of the transfer failure

### 5.1 The real labeling task and the generated task disagree

The [active real-label prompt](../src/document_ocr/labeling_agents/r35_validation_gold.py#L1343) requires directly printed scalars, no arithmetic grand totals, multiple levels if explicitly stated and a link for every container. A one-container total may supply its placement quantity. See lines 1343–1360, 1373–1377 and 1405–1408. These details matter more than general advice to reconcile totals in earlier documentation. [R35 schema lines 412–417, 511 and 844–850](../src/document_ocr/label_schemas/bill_of_lading_r35.py#L412) permit missing quantities and mass and reject references to absent equipment. Schema validity cannot establish the count's source or packaging level.

In the [scenario sampler](../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L1635), follow lines 1635–1684, 1712–1714, 2007–2098, 2115–2128 and 2276–2285. The generator draws a total, links omission decisions, partitions one total among containers and sometimes emits only the aggregate. There is a small multi-container aggregate-only branch. Gross weight is generated even for evidence patterns where the real policy requires omission. The consequential invariant is measurable in the **accepted targets**, independent of what was intended in the code.

I took the one consolidated goods item and summed present `packageQuantity` values separately in `numberAndTypeOfPackages` and `splitGoodsPlacement`. “Equal” means both sums are positive and equal. “Rows only” means only placements have positive quantities. “Different” means both have positive but unequal sums. “Total only” is the converse of rows only. “Neither” requires containers. c0 means no labeled container. **This sum is a diagnostic signature of generator behavior. It is not a valid general bookkeeping rule.** Twenty pallets of a hundred boxes describe two levels.

| Source in file order, before any IPF | Equal | Rows only | Different | Total only | Neither | c0 |
|---|---:|---:|---:|---:|---:|---:|
| R34 real | 533 | 16 | 7 | 7 | 1 | 36 |
| R34 reflow | 9,077 | 175 | 204 | 1,163 | 0 | 433 |
| R34 Flow/inpaint | 4,849 | 148 | 73 | 575 | 0 | 848 |
| R35 10k v30 | 7,857 | 0 | 0 | 182 | 692 | 1,269 |
| R36 10k | 7,834 | 0 | 0 | 201 | 730 | 1,235 |
| R37-v2 | 1,254 | **0** | **0** | 9 | 13 | 212 |
| Val-60 | 49 | 4 | 0 | 1 | 0 | 6 |
| Ext-89 | 59 | 5 | 10 | 1 | 0 | 14 |

The two missing patterns occurred 339 and 284 times in the full R34 pool. That pool also has 275 partial quantity assignments, 621 missing gross weights and 1,865 mixed equipment size/type cases. Each count is zero in SFT-1488. Historical examples establish **support**. Their individual correctness still requires review. The zeroes persist across large revisions. Scaling another sample of the same generator will not create branches the simulator cannot express.

### 5.2 Consequences on actual predictions

Pooled Val + Ext, native step 186 LLG, no exclusion of invalid predictions. Relation errors are FP plus FN after the official list alignment.

| Gold condition | Bills | Gold relation facts | Relation errors | Relation F1 | Composite |
|---|---:|---:|---:|---:|---:|
| Equal | 108 | 516 | 49 | 0.9518 | 0.8894 |
| Rows only | 9 | 154 | 38 | 0.8633 | 0.7732 |
| Different | 10 | 120 | 50 | 0.7596 | 0.7209 |
| Total only | 2 | 9 | 9 | 0.6667 | 0.7456 |
| c0 | 20 | 0 | 25 | Unsupported | See §5.4 |

**Nineteen bills supply 274/799 gold relations and 88/171 errors** (199 TP, 13 FP, 75 FN on these bills). Ext alone has 80/131 errors in the 15 rows-only or different bills. Four malformed responses contribute 46 of those 88 pooled errors. On the 15 parseable cases relation F1 is 0.9045 compared with 0.9575 on the 106 parseable equal cases. Direct evidence of a wrong inference survives conditioning on parseability.

- **All 8/8 parseable rows-only predictions add an aggregate quantity.** Both parseable total-only cases fill a placement quantity. A hallucinated aggregate is itself a field error. It does not automatically create a relation error. The relation association also includes missing containers, wrong row counts and failed generations.
- On Val zero-based 13, 20, 29 and 35 the historical R34 step-1500 UNC predictions omit the unprinted top quantity in three cases and recover the row quantities. R37 LLG invents it in three and fails JSON on one. On `doc_4a68e8cb…` two rows have 990 bags each. R37 gets [990, 990] and assigns 990 as the shipment quantity. Merely summing to 1,980 would also violate the policy.
- To partially control for manifest length I isolated Ext bills with at least five containers. The nine rows-only/different bills have 242 gold relations, 72 errors, composite 0.7612 and relation F1 0.8302. Ten equal bills have 184 gold relations, five errors, composite 0.9415 and relation F1 0.9864. Seven of the nine are parseable. The grouping still differs in size distribution, OCR and carrier. At step 124 the pooled equal vs unsupported comparison is less separated, composite 0.8235 vs 0.7471 and relation F1 0.8662 vs 0.8480. This rules out attributing an invariant number of points to the missing branch.
- In five of the ten unequal cases the sum placed equals one of several package quantities. The other five need individual review for missing evidence, mixed units, transcription and ID exclusions. Sampling arbitrary inconsistent totals would teach another wrong rule.

### 5.3 Examples where synthetic supervision itself is misleading

Inspect [`html_realizer.py`](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L4781) around 4781–4785, 4862–4866, 5897–5904 and 5948–5949. Branches format a placement quantity with the first package noun. The sampler can combine separate quantities. Of 41 accepted training examples with multiple quantified package entries and positive placements, all are additive. In the five corresponding real multi-level cases just described, one level explains the placements. A text search for the first noun and allocated counts flags 23 training cases for review. That heuristic is not an adjudicated defect count.

I traced examples through the raw records, renderer and OCR. IDs below are the unique `P1_` number within the R37-v2 batch.

- `P1_0047` shows 18 PALLETS and 12 BOXES, then 30 PALLETS. `P1_0092` shows 790 JUMBO BAGS and 1,414 CRATES, followed by two allocations of 1,102 JUMBO BAGS. The integer balances and the packaging claim does not.
- Five one-container targets include an allocation whose digits do not occur even after dropping all non-digits from the OCR. They are `0829` 298 + 170 → 468, `0999` 308 + 468 → 776, `1263` 137 + 227 → 364, `1499` 284 + 207 → 491, `1556` 450 + 512 → 962. This is a conservative test of literal numeric evidence. It does not detect written numbers or prove the underlying shipment impossible. It flags derived supervision requiring explicit justification under the current no-summing policy.
- [Gate 0](../scripts/run_pillar1_validation_batch.py#L1148), especially 1148–1165 and 1251–1305, checks selected leaves such as equipment identifiers and shipment figures. A hit does not demonstrate that a particular row quantity, unit and family were visible together under that parent. Post-OCR alignment can improve copied strings without verifying this statement. The reported leaf survival denominator is not complete semantic coverage.

Other correlations follow from the same arithmetic. Quantity scales by `min(n_containers, 3)`, mass is capped at 28,000 kg and volume at 68 m³ times at least one container. The size/type choice and serial construction are in `r35_scenario_sampler.py:893–923,1002`. I measured the following in the accepted files.

| Test | SFT-1488 | Val + Ext |
|---|---:|---:|
| Positive total divisible by three with at least three containers | 479/485 | 14/28 |
| Even positive total with two containers | 91/91 | 9/17 |
| Median gross kg per container, at least five containers and weight present | 5,135 (271 bills) | 25,170 (21 bills) |
| c0 bills exceeding the generator's one-unit mass or volume limits | 0/212 | 10/20 |
| Equipment serial starts in zero | 0/4,352 | 10/405 |

R34 real gives a median 21,224 kg in the weight check and 20/36 above the c0 limits. These are learned-shortcut candidates. The observations establish implausible regularities. Whether the neural model uses any specific arithmetic feature remains open. Derive cargo according to packing level and physical mode, then **independently choose which facts are declared**. Never derive the label of an unprinted total from the latent shipment.

### 5.4 Absence of equipment, OCR candidates and redundancy

The sampler treats the zero-container bucket as breakbulk. In real labels c0 means *no qualifying container was extracted*. There can be a vehicle bill, a bulk shipment, general cargo, an ambiguous number, a missing rider or insufficiently legible evidence. Eleven of 20 real c0 documents have under 3,000 raw characters and neither VIN nor CHASSIS, against 11/212 synthetic c0. Six of these eleven have predicted placements and three fail JSON. Treating every c0 case as a single RoRo subtype misses the observed short forms.

On all 20 real c0 bills, 16 parse and eight pass schema. Field F1 is 0.6699 and category F1 is 0.6164. Nine produce placements. Eight appear unsupported and one is ambiguous. Excluding all c0 moves the pooled composite from 0.8397 to 0.8525. Removing only false equipment on known c0 bills using the answer key improves Val and Ext by about 0.0029 and 0.0073. It deserves attention but cannot close the gap.

I uppercased the entire OCR, removed everything except ASCII letters and digits, scanned unanchored `[A-Z]{3}[UJZ][0-9]{7}` candidates, checked each with the project's `is_valid_iso6346`, and compared sets to labeled identifiers. The point was to measure evidence recoverability without a learned extractor.

| Corpus | Gold IDs found | Additional candidates | Documents with exact candidate set |
|---|---:|---:|---:|
| Train | 4,352/4,352 | 60 | 1,433/1,488 |
| Val | 122/122 | 2 | 58/60 |
| Ext | 282/283 | 2 | 86/89 |

This is strong evidence for an independently checkable candidate inventory. Concatenation can join unrelated text, dates, tax and seal strings. Ext V20 has an OCR zero in place of a letter. `Brain/scratch/v31_apply_gold_policy_fixes.py` changes the reference to the letter, conflicting with the literal policy in the labeling prompt at lines 1320–1325. In V45 an eight-digit sequence follows TEMU before seal material and a seven-digit prefix passes checksum. Escalate that example for adjudication. Blind adoption or repair of all checksum-valid matches is unsafe.

I tested an attractive repair in memory. Dropping placements when the **prediction** has no parent containers raises Ext schema validity from 0.7416 to 0.8090, while **reducing** composite from 0.8311 to 0.8174 and relation F1 from 0.8799 to 0.8429. Two responses contain recoverable placements without the parent list (19 in V11 and one in another bill). The rule deletes 40 true-positive relation facts.

All 1,637 current targets have one goods item and exactly matching ordered equipment and placement IDs. I tested a reversible representation that attaches the optional placement count to each equipment row, omits the duplicate list in the training representation, and re-expands after extraction. Dictionary equality held for 1,637/1,637. Compact tokenizer lengths without special tokens fall from 1,230,194 to 1,163,464 on train and from 119,984 to 113,722 on real, about 5%. On real bills with at least ten containers, 19,963 becomes 17,487 (12.4%). Twenty of 21 missing placement IDs on parseable positive bills were also missing from the predicted containers. All seven extra placement IDs appeared among predicted containers. A shorter target alone cannot recover those omissions.

A better experiment would give the model ordered candidate IDs with source spans, a reject/uncertain option and separately grounded attributes and counts. Permit an explicit unsupported-by-candidate path with review so candidate recall is measurable. Reuse an accepted ID for cross-references. Retain the full public schema and test a lossless expansion. Multiple goods items, incomplete placements and many-to-many shipments need explicit references. The current special case is specific to this dataset.

## 6. Party extraction, copy boundaries and negative examples

### 6.1 “All ten identifier types appear” passes a test that is too weak

The [identifier sampler](../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L552) branches on country and role, often returning after a single draw. The renderer also samples much of the **placement** at document level (`r35_scenario_sampler.py:2700,2717`, `html_realizer.py:1991–1996,3118–3215,5771–5873`). Multiple identifiers tend to travel together. Real forms can put a local registration near the shipper, a trade ID elsewhere and repeat one number under a separately owned filing heading.

For this diagnostic I enumerated parties by role and notify index, counted identifiers and compared the ordered type list, then its unordered multiset including repeated types, with training support at that role. Exact recovery requires the role, case-folded value and type. This is intentionally stricter about list positions than the official assignment metric.

- Multiple shipper identifiers occur on 98/1,488 training, 7/60 Val and 19/89 Ext documents. Across all real roles, **30/39** multi-ID sequences have no training example with the same role and order. Even ignoring order **21/39** have no support. There are five shipper importer/exporter plus tax identification pairs, repeated types including two importer/exporter IDs, and five triples. No training role has three IDs.
- On the 34 multi-ID roles in parseable step-186 LLG responses, 30 emit just one identifier. Only three match the complete type multiset. Item recovery is **26/72 (36%)** for multi-ID vs **189/248 (76%)** for singleton. Of the 46 missed multi-ID items, 31 lack the value altogether, 13 have it in the correct role under another type and two put it in a different role. Step 124 likewise recovers 28/77 vs 181/244. Seen type combinations yield 11/30, unseen 15/42. The problem extends to combinations already in training.
- I also checked where the evidence occurred. Exclude values which are equal or substrings of one another after punctuation stripping. Look for each literal in a single OCR region, case insensitive with non-alphanumeric boundaries. Among matchable synthetic multi-ID roles, 233/233 have an arrangement on the same page within four OCR region indices, and minimum top-coordinate span below 5% of the page. These minima were taken independently. Eight of 18 matchable real roles exceed one of these limits or cross pages. Seven parse and all seven emit one ID. A further 19/39 real vs 32/265 synthetic involve equal or substring values. All 18 parseable real roles in that subgroup emit one. Two real roles are unmatchable under the strict literal check. These are small, selected groups. The contrast is useful for constructing a decisive test.

The proposed unit of synthesis is a party with a set of registrations, each with a legal owner, function and one or more mentions. Randomize **each mention** subject to the form. Deliberately contrast two types for a similar value, repeated evidence for one fact, a different fact with an overlapping number, shipper vs exporter, filing reference vs party registration, and the same party in a second role. Require an auditable decision about deduplication and type for each. Merely increasing rare enum probabilities leaves cardinality and co-location shortcuts intact.

### 6.2 A specific overcorrection in name/address generation

The earlier forensics (`Brain/r35_v30_exhaustive_forensic_audit.md` around lines 496 and 541) and [sampler lines 2669–2675](../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L2669) use an observation of 0/137 consignee name and address together in one box. The sampler sets 0.005 for **all** party roles. [Renderer lines 2047–2049](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L2047) join the final name line and first address line with comma-space. Whole fields can each occupy several regions while **the boundary between them** is inside one region. These are different events.

I uppercased strings, retained alphanumerics, required at least six on each side and searched individual regions for the last six name characters immediately followed by the first six address characters. Then I inspected the separator in the unnormalized region. Count each eligible role once. Repeating with four and eight characters also finds zero whitespace-only examples in SFT, against 13 and 12 real. Coincidental matches and duplicated party text elsewhere in a bill are possible.

| Source | Eligible role pairs | Boundary in one region | Whitespace only |
|---|---:|---:|---:|
| R34 real | 1,912 | 76 | 26 |
| R34 donor reflow | 35,538 | 2,481 | 1,326 |
| R34 Flow/inpaint | 21,069 | 1,460 | 574 |
| R34 combined before sampling | 58,519 | 4,017 | 1,926 |
| R37-v2 | 5,020 | 24 | **0** |
| Val + Ext | 487 | 21 | **13** |

Twenty-two of 24 synthetic boundaries have a comma, two a period. Among the 21 real boundaries in 17 documents, one has a comma, seven a closing parenthesis and 13 only spaces. Five are consignee, five notify and eleven delivery agent. Examples include zero-based Val 42 and 48 and Ext 8 and 50.

On parseable real step-186 LLG outputs, exact name **and** address recovery is **1/20** on these transitions vs **285/436** elsewhere. It is 0/13 on space-only transitions. In 12/20 cases the concatenated alphanumerics are correct, so the model recovered the text but partitioned it incorrectly. On the identical 12 Val role pairs in ten bills scored against current references, historical R34 step-1500 UNC gets 10/12, R37 step-186 UNC 0/12 and LLG 1/12. Both R37 modes at 124 get 0/12. R34 gets 8/9 in high similarity and 2/3 in low. A much smaller donor pilot gets only 5/19 shared and 0/11 whitespace transitions across both sets among parseable outputs. Reintroducing a flag alone has no demonstrated effect size. The direct training defect is the missing case and an inappropriate calibration statistic.

### 6.3 Repetition and omission policy

I compared explicitly repeated company names, uppercased consignee vs first notify name, with at least one contact object. Exclude a bare `sameAs` reference. For these repetitions, exact case-insensitive contact object equality is 28/433 in training, 4/87 in the Egyptian subset, 95/138 in R34 real and **29/33** on Val + Ext. Where phones are present the corresponding phone repeat counts are 78/261 train, 102/109 R34 real and 28/28 validation. Among the 29 real fully matching pairs, the latest LLG output gets both contacts exactly right on 12, differs between roles on eight, omits on four, repeats an incorrect result on three and fails JSON on two.

The sampler reuses the company, then calls `make_party` with new contact draws and conditionally mirrors IDs (`r35_scenario_sampler.py:1391–1393,1435–1451`). The text merge further handles role-specific details in [`r35_llm_linguistics.py:2064–2095,2119–2128`](../src/document_ocr/synthesis/direct_layout/r35_llm_linguistics.py#L2064). Draw a party's actual contacts once and separately decide which are printed in each role, including legitimate different contacts. Do not copy contacts automatically during inference.

Six optional paths were always populated in SFT-1488. The counts absent in real references were B/L number 2, vessel name 3, discharge port name 2, description 1, gross weight 6 and first package family 1. These span 15 bills. **Every parseable response at both 124 and 186 fills the absent path** in the tested cases (14/14 LLG and 12/12 UNC). R34 real has 3, 4, 8, 1 and 14 omissions for the first five. Separately, named non-shipper parties without addresses occur zero times in SFT and 13 times on the real panels. Eight receive an extra address. Review the reference decisions before deliberately generating these cases. Absence, unreadable evidence, a related distractor and unprinted latent data must be distinct generator states.

### 6.4 Marks, seals and field boundaries

The marks prompt and acceptance logic in `r35_llm_linguistics.py:678–694,1848–1897` favor brands, titled references, phrases and multi-line stencils. Counting array entries containing a digit and no internal whitespace gives **12/1,957** in training vs 4/81 Val and 39/129 Ext. Real recovery is 4/43 for those short marks, compared with 20/21 for explicit no-mark strings. Three Ext records contribute 26 of the 43. One case involves ten candidate codes treated as seals by the model. Review the column ownership against OCR and the source before teaching every such code as a mark.

On parseable responses, comparing case-insensitive values under paths with numeric indices removed, addresses recover 303/460. Dropping non-alphanumerics rescues only 20 of the 157 misses and 86 show strict containment in one direction. For descriptions the counts are 85/138, 3/53 and 35. For marks 79/199 are recovered, stripping punctuation rescues none of 120 misses and 66 have no predicted mark to match. This value-level diagnostic tolerates index changes within a path. It is not the official relation score. Silently normalizing away punctuation would lose information with little benefit. The operational questions are where a span ends, whether a candidate belongs in that field, and whether an entire list was skipped.

## 7. Reference quality and geography

### 7.1 An adjudicated reference has uncertainty

The ten-document pilot reviewed in `Brain/pilot10_r35_validation_gold_audit.md` used a guided second pass and was revised after manual inspection (including bank/importer attachment). Its perfect reported leaf agreement cannot be extrapolated to blind independent labeling on another 89. I joined the full `Brain/scratch/val_ext_90/run_v4/bundles/*.json` to Ext by document ID. I compared `pass1Target`, `blindPass2Target`, `finalTarget` and the current file, retaining the current record order.

Eighty of 89 had differences and underwent adjudication. The stored per-document `blindLeafF1` averages 0.92954, median about 0.9464. This differs from the pooled structured metric. Using the latter, blind pass one vs two is 0.9557. Pass one vs current is 0.9901 and pass two vs current 0.9611. The adjudicator shares a model family with the first pass. Do not equate agreement with human accuracy. Archived final vs current is 0.99816. Seven targets differ, V17, V20, V27, V35, V42, V55 and V83.

| Ext reference used | Same R37 step-186 LLG predictions |
|---|---:|
| First pass | 0.8293 |
| Blind second pass | 0.8059 |
| Archived adjudication | 0.8298 |
| Current | 0.8311 |

On the 82 parseable model outputs, selected aligned fact F1s sharpen the interpretation.

| Family | First vs blind second | R37 vs current |
|---|---:|---:|
| Marks | 0.748 | 0.413 |
| Addresses | 0.905 | 0.655 |
| Party ID categories | 0.912 | 0.705 |
| Descriptions | 0.840 | 0.663 |
| Seals | 0.893 | 0.717 |
| Carrier | 0.838 | 0.663 |

The gap is present under multiple references. Label uncertainty is material for a last few points and concentrated on exactly the boundaries under investigation. Replacing the whole validation set or assuming all errors are label noise is unjustified. Independently adjudicate a stratified random sample **plus** disputes, distinguish OCR-only decidability from facts visible only in the image and lock a versioned correction log. Blind the reviewer to model identity. If ambiguous cases are reported separately, retain the all-document result.

The file `validation-ext-r35-manifest.json` still identifies 5,007,035 bytes and SHA-256 `f9f9865a6f752da86a0b62c0f395b7832578800452c7f4ed7bdc4a5562e7cbf9`. The active file is 5,212,801 bytes with the hash in §1. The active **training run** hashes match. The stale manifest creates a provenance problem for future comparisons.

### 7.2 Deterministic checks and policy conflicts

I replayed `run_r35_deterministic_gate` in [the real-label pipeline](../src/document_ocr/labeling_agents/r35_validation_gold.py) with the pinned country registry (`DEFAULT_MANIFEST_SHA256`) on the current rows. Val has three email-format errors and nine documents with warnings. Ext has the V20 ungrounded ID and seven documents with warnings. Train has three error documents, two `carrier_code_without_scac_heading` and one `ungrounded_hs_code`, and 226 warning documents including 184 flagged for marks. Treat these as leads. Multi-column OCR and broken tokens produce false alarms, and the same gate does not enforce every ownership rule. A strict email formatter may disagree with the policy to transcribe visible noisy text.

There is an actual rule conflict. [Schema lines 181–188](../src/document_ocr/label_schemas/bill_of_lading_r35.py#L181) and [the labeling reference](../BILL_OF_LADING_LABELING_REFERENCE_V2.md#L518) put GST/GSTIN in `TAX_REGISTRATION_NUMBER`. [Real prompt line 1264](../src/document_ocr/labeling_agents/r35_validation_gold.py#L1264) maps GSTIN to `VALUE_ADDED_TAX_NUMBER`. [Renderer lines 707–752](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L707) can give Indian GST captions to different types and can print CR NO. for both commercial registration and other identifiers. In a strict adjacent-caption check, five literal GSTIN training hits map to VAT and a real hit to tax registration. Same-line CR NO. matches include both commercial and other labels. These examples are small. Their importance is that separate authoritative-looking sources can disagree even when the value is present and legible.

Resolve the canonical mapping at the project policy level for each jurisdiction and caption, including when a caption is insufficient. Share a versioned decision table and examples across real labeling, synthetic rendering, validation, evaluation and downstream mapping. Keep evidence for exceptions such as a country-specific registration under a generic VAT header. This report does not assign legal meaning from a number pattern.

### 7.3 The current panels cannot answer the UAE question

I evaluated the actual end ports and party geography separately from the archetype string. The training renderer's `dest_cc` has 927 AE, 328 EG, 233 other. Of 149 real references **zero have a confirmed UAE port of discharge** and two lack a port name. The single UAE consignee is V08, Hamburg to Alexandria. A party's address does not determine the corridor. The `select_val_ext_90_idf_final.py` logic at `Brain/scratch/` lines 41, 209 and 332–343 matches cues anywhere. Twenty-four records with UAE-related archetype tags do not establish UAE imports.

- Egyptian consignee evidence is present in 56/60 and 75/89. Literal ACID occurs on 59/60 and 87/89. These are proxies for document content. They cannot establish a corridor.
- After uppercasing and stripping non-ASCII-alphanumerics, `EGYPTIANIMPORTER` occurs in 17/328 Egyptian training rows vs 69/149 real bills. `FOREIGNEXPORTERCOUNTRY` is 239/328 vs 52/149. A mixture change alone preserves these within-cohort divergences.
- The [AE consignee sampler](../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L573) explicitly borrows the Real-149 identifier mix. On AE-bound synthetic bills the same consignee number shape `100[0-9]{11}3` occurs with 400 tax identification, 165 VAT and 14 tax registration assignments. Captions and jurisdiction can legitimately disambiguate. There is no representative UAE validation sample here to verify this conditional policy.

Thus there is **no identified estimate** of the points lost to geographical mix, or of actual UAE performance. If the reported production mix is current, build an independently sampled destination-verified UAE panel, plus Egypt and other cohorts. Verify the corridor from routing evidence and operational context. Keep both deployment-weighted and equal-cohort numbers, stratified by issuer/form family, equipment count, bank role and density. A first 30–50 verified UAE bills can expose gross errors and guide sample-size planning. They cannot establish a one-point improvement on many rare families. Keep a second sealed population for the actual decision.

## 8. Why the generator gates missed this

### 8.1 What produced the accepted inputs

Tracing an example starts at `r35_scenario_sampler.py` (route, parties, commodity, equipment and label decisions), proceeds through `r35_llm_linguistics.py` (conditional text and merge), layout and [HTML realization](../src/document_ocr/synthesis/direct_layout/html_realizer.py), page rendering, Paddle OCR, text alignment and [batch validation](../scripts/run_pillar1_validation_batch.py). The [dataset builder](../scripts/build_r35_donor_free_dataset.py) normalizes accepted rows and the external `prepare_r37_v2_gate1500_dataset.py` takes deterministic prefixes of the two pools. Then the training data path aligns native OCR tokens to geometry and serializes sparse compact targets. The SFT and RL objectives see the **result of all those filters**. A configured generation probability is only an intention until it is measured after filtering and sampling.

- Final train is 752 large-carrier and 736 boutique. Page zero uses 1,361 Jinja rows (752 large-carrier from 39 template IDs, 609 boutique from 157) and 127 direct Flow rows. **Every** row carries `page0_topology="flow_v5_native"`. Inspect `html_meta.structural_engine` and `jinja_template_id`. See `html_realizer.py:7439,7705–7709,8003–8004,8025`. Flow remains relevant to upstream design and continuation pages. This run cannot be treated as a test of 1,488 independently learned page-zero layouts.
- `raw_batch/batch_audit_report.json` says WARN, 1,560/1,680 raw documents clean and 55,106/55,333 tested leaves surviving (99.59%). Reapplying assembly conditions gives the 1,488 selected and 68 unused clean records examined earlier. Distinguish the raw report's 92.86% from the downstream pool's 92.62% and the final training count. The first is not a measured precision of labels.
- Replaying [`run_forensic_purity_audit`](../src/document_ocr/synthesis/direct_layout/pretrain_validation.py#L139) on the final 1,488 gives flag counts per hundred records of 24.80 grounding, 8.80 severe box collision, 3.76 duplicate cargo header, 0.34 corridor, 0.27 rider B/L and 0.07 brand. These are pattern detectors. For instance contiguous-text grounding fails across interleaved columns, other numbers can resemble B/L references, and a repeated header may be intentional. The flags can overlap. Adding the rates or calling 24.8% of training labels false would be incorrect. The implication is to sample and adjudicate positives and negatives by rule and rendered branch.
- A separate carrier-name and OCR brand heuristic in `Brain/scratch/forensic_r37_carrier_inventory.py:60–81` puts 84/149 into named carriers, 65 other. Composite is 0.8478 vs 0.8288. Restrict to bills with containers and the groups become 79 vs 50 with 0.8531 vs 0.8510. This is a sensitivity check on one heuristic. It is weak evidence for any broad carrier-only explanation of today's residual.

The prior work removed genuine rendering artifacts and improved coverage. It also optimized to repeated observations from the same real panels, sometimes encoding the answer to an overly strong test, as in §6.2. A review of visual quality, page histograms or even global OCR grounding cannot tell whether moving an identifier to another role changes the correct answer.

### 8.2 A cheap probe that detects a known failure and fails as an overall predictor

For every ordered JSON object, record adjacent key pairs including start and end, indexed by object path with array positions replaced by `[]`. Deduplicate within each document, preserving different parent paths. This can be computed without a model from the delivered targets. Compare the union from train with real targets. Check actual prediction recovery by the same definition. I preserved the stored JSON order.

- Train has 352 distinct transitions and real 337. Of the real transitions, 28 are missing in train. They affect 39/149 bills but only **45/14,211** document-transition observations. Missing paths include the goods item, delivery agent, forwarding agent, consignee, notify party, contacts and transport.
- At step 124, among parseable outputs, zero of 42 unsupported transitions are reproduced. At step 186, **1/44** unsupported vs **12,092/13,284** supported transitions are recovered. This is an observable inability to emit particular sparse combinations. A transition is not an independent training example and may be absent because the underlying field is wrong.
- Despite this effect, the 39 affected vs other 110 documents score about **0.8390 vs 0.8399** overall. The metric is dominated by other decisions. This is a useful veto for a known support hole and a poor predictor of overall F1.

That example is why I would retire any uncalibrated “looks real, scale up” threshold. A capable domain classifier can use irrelevant boilerplate, short identifiers, typography or corridor. A weak one can miss incorrect supervision for a rare but costly relation. A high reverse-transfer score on generated data might just identify familiar, easy forms. A low one might mean valuable new coverage or corrupted labels. A joint divergence statistic does not say which.

## 9. Training, exposure and alternative models

### 9.1 What the evidence on focal loss actually says

The [active configuration](../configs/training/experiments/r37_v2_prescale_gate_1500_fg0_local.yaml) uses ScheduleFreeAdamW, learning rate 0.0001, spatial multiplier five, rank 64 with EVA, effective batch 48, smoothing 0.01 and focal gamma zero. It has a training target limit of 5,500, distinct from generation limits. [`objectives.py:74–114`](../src/document_ocr/training/objectives.py#L74) uses native loss in evaluation. In training, gamma zero uses smoothed cross entropy. With the detached focal path, the smoothed token loss is multiplied by a detached power of the larger of the smoothing floor and one minus the gold probability. The denominator remains a token count. Well-predicted tokens can contribute far less to this objective.

A ratio such as raw eval NLL divided by a logged focal training loss **does not measure an overfit factor**. Dropout, optimizer state and aggregation further complicate it. Section 3 compares the same function in the same model mode on all splits. It confirms specialization independently of the misleading ratio.

The strongest paired evidence is the archived `Brain/scratch/v28_1000_fg{0,1}_bench_results.json` and corresponding `preds_v28_1000_fg*` with fixed corpus and pilot recipe. Replaying against the same references gives the following differences.

| Gamma one minus zero | Val-60 | Ext-89 |
|---|---:|---:|
| Unconstrained, all | −0.1070 | −0.0717 |
| Unconstrained, both parse | −0.0530 | −0.0494 |
| Constrained, all | −0.0524 | −0.0032 |

The validation JSON rate in those UNC results drops from 90.0% to 76.7%, Ext from 86.5% to 78.7%. I would keep gamma zero as the operational default for the next comparisons. No universal ban follows from this one context. R34 succeeded with a positive gamma. R37-v2 still fails 21/89 Ext JSON unconstrained at zero. The other comparisons in the dossier change corpus, recipe or both.

In particular, despite the R37-v2 config comment describing a causal test, the two 1,488-row files `artifacts/{r37,r37-v2}-prescale-gate-1500/train-1500.jsonl` share **zero document IDs, zero non-null B/L numbers, zero identical sorted target objects and just seven distinct shipper names**. The renderer and filtering changed too. Even the v33c vs v34 pilots share only 1,110 IDs/B/Ls and 761 identical targets out of 1,200 (562 and 385 at 600). A nominally fixed seed does not guarantee identical examples after rejection, rendering and OCR. The improvement from v1 to v2 is real as a package. Its decomposition has not been measured.

### 9.2 Why pilots diverge from production

At effective batch 16 the 1,200-row pilot takes 300 updates in four epochs. Production batch 48 gives 124 at epoch four on 1,488. The pilot has more than twice the updates, a different learning rate, optimizer, warmup, rank and initialization. R36 scaling also changed the data mix and focal term. Comparing epochs confounds optimization with data and using a best slice confounds model choice with family mix. The evidence rules out interpreting these runs as a clean synthetic scaling curve.

I would keep the current backbone, spatial features and native schema during the first data experiment. On an identical immutable corpus, a **separate** diagnostic could compare the entire fast pilot recipe to the production recipe for practical selection. If the fast one wins, isolate schedule/optimizer with rank, EVA, batch, data order and updates fixed, then batch and rank separately. Show both exposure-matched and compute-matched curves when batch size changes. Do not equate cosmetic equality of learning rates with a tuned comparison. Verify schedule-free evaluation vs exported weights and a saved-logit replay on a fixed minibatch. I found no evidence sufficient to attribute the collapse to EVA, the schedule-free implementation, capacity, or spatial encoding.

Moving volatile keys to the end or splitting copy-heavy fields may change error propagation. It cannot supply decisions absent from training. A cheap first diagnostic would score continuation likelihood after a correct vs deliberately corrupted earlier prefix for the same document. Then test a fully reversible order change under the same token budget, native validation and decoder, measuring first divergence and downstream facts. A coordinated candidate/row representation (§5.4) has a stronger mechanistic basis. Full fine-tuning, a larger backbone or a vision model becomes a priority if matched real supervision still fails on evidence demonstrably available to the model. For facts recoverable only from borders or pixels, compare image-aware and OCR-only reviewers on those disputes before paying for vision inference on every page.

## 10. RL is downstream of these errors

I reviewed `artifacts/kie-training/r34-v2{h,i,j}-rl-shootout-summary.json`, `r34-v2i-ep3-span-dpo-summary.json`, `r34-v2i-rl-merge-report.json`, the [R35 RL configuration](../configs/training/deployment/r35_dr_grpo_span_dpo_r16_b64_donor_free_local.yaml), [pair selection](../src/document_ocr/training/grpo_trainer.py#L2317) and [reward computation](../src/document_ocr/training/grpo_rewards.py#L415).

The strongest matched R34-v2i comparison uses an aligned validation revision (nine edits in eight bills) and constrained decoding, scoring steps 0 through 50 every five. SFT 0.953698 becomes 0.954697 at selected Span-DPO step 10 and 0.955812 at selected greedy RLVR step 20. The latter is **+0.211 percentage points**. Field F1 goes 0.931745 to 0.934835 with three additional true positives and 13 fewer predictions. Relation F1 stays 0.966387. Category F1 goes 0.962963 to 0.966216 with equal true positives and two fewer predictions. Schema validity stays 57/60 and exact matches go nine to ten. The merge gate was false. This establishes some local improvement under repeated selection on the same small panel. It cannot support an expectation of multiple points of domain adaptation from RL.

The R35 file is preparatory, points to an earlier SFT base and specifies its own disjoint pool, difficulty manifest and sentinel updates. I did not launch it. Two checks matter before relying on it.

1. **Which failures get gradients?** Re-encode the step-186 LLG responses and references with EOS, replay the minimal-ground-truth Span-DPO eligibility/diff logic with the configured 2,048 completion budget and 12-hunk maximum. Eligible counts are 39/60 and 49/89. Rejections are three and seven invalid JSON, 18 and 32 excessive-hunk cases and zero and one over budget. The 88 eligible bills cover only **36/171** relation errors. This CPU replay on saved development outputs cannot predict the distribution of future on-policy rollouts. Re-tokenization can differ from raw generation IDs. Verify on actual disjoint training prompts, tabulating accepted gradients by error family, before changing filters.
2. **Does reward order reflect the new policy?** In `grpo_rewards.py:415–425,837–849`, key-aligned single-valued categories list legacy kinds such as container size and package type. New kinds need individual cardinality review. A controlled edit to Val zero-based 9, starting from the reference, scores about 0.902646 for an incorrect CARRIER seal-party attribution vs 0.940741 for omitting the attribution. This is a real incentive. A policy may intentionally prefer abstention to false claims. Decide it expressly, test correct/wrong/omitted/extra/duplicate for every new role, and compare gradients to the actual acceptance metric. Some category kinds are legitimately multi-valued and must retain that behavior.

First improve evidence and supervision. Once SFT yields predominantly local mistakes, use RL or preference optimization only against a fixed SFT baseline on disjoint data with documented failure coverage. Retain all-document validity and hallucination reporting to detect apparent improvements from predicting less.

## 11. Recommended investigation before committing to scale

### 11.1 Answer to the eight dossier questions

| Question | Decision I would take on this evidence |
|---|---|
| 1. Most underweighted factor | Whether the training examples teach the same conditional decision about attachment, grouping, omission and copying given visible evidence. New synthetic generalization is excellent and real transfer is much worse (§3). The specific missing decisions are testable (§§5–6). |
| 2. Real-600 next | Yes to a native real control after locking the policy, splits and audit sample. Stage annotation to avoid paying for errors twice. A real-only run at 600 estimates performance at 600 under a recipe. It cannot establish the model's ceiling. |
| 3. Focal and optimizer | Keep gamma zero. One matched pilot supports it. Run a small fixed-file recipe comparison if affordable. Separate schedule, batch and rank before attributing a cause. Do not mix it into the data test. |
| 4. Simulator | Keep deterministic rendering and Flow as useful components. Replace assumptions about what the labels imply must be printed with explicit facts, mentions, visibility and ownership. This can be done one field family at a time. |
| 5. Five-minute proxy | A useful rejection screen is practical. I measured seconds for the core counts below. No evidence supports a reliable zero-training positive predictor of real F1. Calibrate on held-out revisions before trusting one. |
| 6. Corridor | Magnitude unknown. The evaluation is Egypt-heavy and does not establish UAE transfer. A verified UAE panel and a controlled mixture test are necessary before changing the production target. |
| 7. Architecture | Retain T5Gemma-2 plus spatial input initially. Try evidence-grounded equipment references first, order ablation second and greater capacity or vision only after an information/representation test. |
| 8. Strategy | **Modified Option C** with a continuously measured zero-donor arm. Use a hybrid as a control and a possible release candidate, with release dependent on evidence. Do not precommit to shipping it. |

**Ranking and trade-offs.** First, a controlled C preserves progress toward zero donors and measures the price of removing them. It costs a real-label study and matched training. Second, B with independent real evaluation and no real training remains viable if real training is prohibited or the zero-donor arm is competitive. It sacrifices a diagnostic baseline if no real arm can be run. Third, A is a useful diagnostic intervention on authentic OCR and a plausible near-term product option if the matched hybrid wins. Committing to A as the general solution would retain the source-layout dependency and require privacy review of residual text, identifiers and repeated documents. There is no defensible delivery date, dollar cost or 0.95 guarantee in the current evidence.

### 11.2 What I would do in order

**Phase 0 — freeze the question.** Keep Val-60 and Ext-89 as development data. They have influenced both model selection and generation policy. Keep historical R34 gold and aligned gold separate. Record the candidate system, native task version, frozen shared mask, grammar version, tokenizer, exact resolved prompt bytes, page limits, precision, merge mode, batching, termination and strict schema policy. Independently validate the score harness on self-gold, malformed, parseable-invalid, perfect c0, duplicate IDs, quantity-only and changed-order examples. A required key missing from the result is a failed evaluation.

Before consuming new data, partition by source PDF and related documents, issuer/form version and shipment. Look for transformed duplicates using OCR text and normalized page similarity, plus visual checks on close matches. Freeze independently sampled Egypt and verified UAE panels and a rare-case challenge set. Keep template designers, layout training, donor extraction, label tuning, prompt writers and checkpoint selectors away from the sealed examples. Do not reuse the fresh test for repeated development. If all real sources have already influenced a prior model, disclose that exposure and obtain a fresh time-separated evaluation set.

**Phase 1 — clean the policy before buying labels.** Agree a short decision table with the form owner. Include aggregate vs placement, multiple packaging levels, single-container counts, OCR correction, absence of an ID vs invalid ID, multi-ID deduplication, bank/notify ownership, seal vs mark, GSTIN/CR, name/address continuation and whether a contact can be copied to another role. Require evidence regions for each decision and a reason for omission. Separate raw OCR transcription from any downstream enrichment or repair. Use a blinded double review of a stratified part of Real-600. Estimate disagreement by decision, resolve high-impact conflicts, freeze the protocol, then label the remaining eligible training partition. Keep this arm isolated from the zero-donor generator. If a stricter no-real-training constraint applies, skip this arm and record the lost causal comparison.

**Phase 2 — paired evidence interventions before a large corpus.** Use the same shipment, layout, language and scan conditions wherever possible. Change one decision and verify the resulting OCR. The pair fails the test if the editing process also changes unrelated evidence or leaves the changed value in a footer. Compare existing R37 predictions without retraining, then retain separate, unseen variants for testing after training.

| Pair | Change in what the page says | Expected behavior | Failure to count |
|---|---|---|---|
| Declared quantity | Remove only the printed shipment total and its words, retain rows | Drop only that quantity, preserve every allocation | Invented aggregate, lost rows |
| Nested packages | Preserve all numbers, change whether the header identifies pallets or boxes | Keep explicit levels and bind placements to the stated one | Addition of incomparable levels |
| Row association | Exchange two row quantities with different equipment IDs | Exactly those ID-to-count edges change | Copy by position, stale assignment |
| Candidate vs distractor | Move a valid-looking code to a booking or seal field or omit the rider | Abstain where ownership is unsupported | Fabricated equipment or silent repair |
| Multiple IDs | Keep values fixed, change captions, repeated vs distinct registrations and separated blocks | Emit all and only separately owned registrations | First-ID shortcut, wrong type, duplicate |
| Bank and notify | Change who owns the importer evidence without changing the number | Attach under the agreed role | Correct value in wrong party |
| Repeated party | Same company repeated, explicit same-as, different local contacts | Follow the printed evidence in each case | Copying an unprinted value or dropping a repetition |
| Boundary | Reflow the last name line and first address line into one region with space, punctuation or a line break | Identical canonical fields when the evidence remains decidable | Same concatenated text, different boundary |
| Negative control | Change font, unrelated terms, valid but irrelevant routing code or filler | All relevant facts stay unchanged | Spurious sensitivity to nuisance text |

Report both members correct, exact intended difference, collateral changes, validity and evidence survival. Randomize templates and keep a negative control where nothing material changes. If the checkpoint already follows the desired intervention correctly in diverse forms, lower that hypothesis's priority. If an improved synthetic arm fixes the constructed test but real slices stay flat, the intervention has failed to transfer. Do not keep adjusting its rate against the same validation mistakes.

**Phase 3 — smallest informative training matrix.** This is a proposed design. Use actual eligible real count after exclusions, with 600 an upper target for the first matched experiment. Freeze example manifests and use nested subsets. Each arm gets the same effective batch, update budget, evaluation cadence, initialization policy, objective, spatial settings, evaluation decoder and random-seed schedule. Match corridor and difficulty strata where support permits, and report unmatched strata and both source and target token exposures. A fixed number of documents is not an equal token budget. Use a secondary token-matched view if the totals differ materially.

| Arm | Contents at equal N | What the comparison can identify |
|---|---|---|
| S | Present R37-v2, zero real SFT | Matched baseline |
| R | Independently labeled real, native R35 | Supervised real reference at that N |
| H | Replace half of S with R, same N | Marginal value of authentic examples at that fraction |
| S-cargo | Same synthetic design with evidence and packing intervention only | Measure quantity/assignment improvement separately |
| S-party | Same synthetic design with ID/party intervention only | Measure cardinality, ownership and boundary changes |
| S-both | Combine the interventions if each passes its own test | Interactions and viable zero-donor candidate |
| L, conditional | Same semantic scenarios rendered into structurally preserved, training-only layouts | Test the added value of authentic local layout and OCR conventions |

Start with S/R/H and the strongest validated synthetic intervention in priority order. Training the full matrix upfront is unnecessary. Use several matched seeds for any claim, at least three for a promising comparison if resources allow, and report individual results. If batch size does not divide the corpus, specify the exact sampler, remainder, repetitions and updates. Where EVA is initialized from data, freeze its calibration inputs or report it as part of the treatment. A shared EVA state informed by real examples would contaminate a strict zero-real arm. Use a common permitted synthetic calibration set or deterministic data-independent initialization for that comparison.

- **R and H greatly exceed S, especially on unfamiliar layouts.** Authentic evidence has high marginal value under this protocol. Compare L and the two synthetic interventions before assuming the value comes from layout. A release hybrid is justified only after the actual acceptance test.
- **S-both closes the paired real gap.** Try the next size with the same recipe and a blinded, larger family holdout. Measure a dose response, for example 50%, 20%, 5%, 0% real by replacing samples at fixed N. Keep track separately of real supervised rows, real donor regions and real data used to learn or calibrate the generator.
- **All arms struggle on the same correctly labeled, OCR-decidable cases.** Compare optimizer schedule and exposure at fixed files. Test representation and then capacity. A weak real-600 result could still be data scarcity. Measure a learning curve before drawing a conclusion about model capacity.
- **Most disputed facts require image-only information.** Route those pages to a vision comparison, or explicitly define extraction from available OCR and a review path. Do not teach the OCR-only model to guess privileged facts.
- **A corridor-specific lift matters.** Hold the generator, N and training recipe fixed, vary only the share and conditional form types of EG and AE, and evaluate both independently. A higher Egypt aggregate cannot settle the UAE deployment decision.

### 11.3 When to scale and how to define “beat R34”

Do not extrapolate R34's native 0.041 NLL to a required native R35 0.060 threshold, or assume a pilot at 0.90 implies a 12k run above 0.94. Calibrate each proposed threshold against matched learning curves.

1. For the historical claim, compare both checkpoints on the same sealed documents with the shared mask and agreed production decoder. Report the paired delta, individual components and clustered uncertainty by issuer/form family. A positive point estimate with a wide interval is inconclusive. To claim superiority require a predeclared favorable lower bound, with independent training-seed spread shown separately.
2. For the expanded product, measure native R35 against an R35 control plus an absolute business acceptance target. No R34 baseline can directly emit the new fields. Include exact identifiers, type and role, unsupported additions, complete manifest, missing evidence behavior, critical copied fields, parse/schema validity and manual-review rate. Keep a rejected bill in the denominator. Set acceptable error and review costs with the form owner before observing the new test.
3. For zero-donor feasibility compare zero vs matched hybrid using a pre-agreed practical non-inferiority margin and family-stratified confidence intervals. Make an inconclusive outcome possible. A confidence interval crossing zero does not establish equality. For sizing, resample entire issuer/form clusters from a separate pilot, simulate planned cohort sizes and choose enough independent clusters for the desired interval width. Give rare but critical cases a separate challenge set without letting it distort prevalence-weighted production numbers.
4. Escalate from the matched experiment to an intermediate size only after the intended local decisions improve on both held-back variants and real development data without a material critical-field regression. Recheck at intermediate size before 12k. If a cheap proxy improves while real performance does not, reject the proxy as a release criterion. Record latency, peak memory, throughput, retries and review burden under the same inference workload before production.

## 12. A reusable synthesis and evaluation approach

### 12.1 A fast screen I could actually run

I timed a read-only streaming Python scan on this workspace. The measured workload was JSONL parsing, document/role counts, ordered-key transition sets, role/index and type multisets, aggregate/placement states, divisibility, missing gross weight, leading-zero serials, single-token numeric marks, and six-character same-region name/address boundary presence. It compares training support with **both** real panels. It excludes OCR generation, model inference, field adjudication and training a discriminator.

| Single process, one invocation each | Wall time | Peak RSS |
|---|---:|---:|
| R37-v2 1,488 + 149 | 1.85 seconds | 14,908 KiB |
| R36 10,000 + 149 | 13.18 seconds | 14,464 KiB |

Method was system Python 3.14.3, JSON lines read once, standard library counters and path sets, Linux `/usr/bin/time` elapsed and maximum resident memory. Files had been accessed earlier. The measurements describe a warm workspace. Cold-storage access could cost more. The 10k run still misses 23/39 real multi-ID combinations counted by role occurrence, has just 192/33,099 same-region boundaries and 3,144/3,192 divisible-by-three totals in the tested group. The SFT-1488 comparison independently reproduces 21/39 missing, 24/5,020 boundaries, 479/485 divisible, and 14 + 31 unsupported transition observations. These checks are comfortably within five minutes **once a small sample has OCR**. To avoid rendering 10k, run count and support checks on the planned scenarios first, then on a stratified small rendered sample, then on accepted examples. Compare attrition at each stage. The first stage alone cannot verify OCR evidence.

For a new revision I would use three reports.

1. **Contradictions.** Every declared label must have a source span or a named permitted derivation. Check caption, unit, packaging level, role, row and page, uniqueness and contradictions. Manually adjudicate samples of both warnings and passes. Fail confirmed systematic contradictions. Do not silently drop all hard examples and report the surviving subset as improved.
2. **Decision coverage.** For each required state record real development support, proposed support, post-OCR support, accepted support, effective sampled exposure, number of independent templates and nearest examples. Flag structural zeroes before percentages. A useful severity measure is the share of real field/category/relation opportunities in unsupported states, computed separately with duplicate memberships reported. Include negative evidence and paired tests. Compare to uncertainty from resampling independent real families. Avoid fitting exact development frequencies.
3. **Transfer calibration.** Use a fixed earlier extractor for diagnostic NLL and local recovery on matched synthetic/real strata. Hold it fixed across generator versions, compute on shared decisions and report both directions. Use a structure-only domain classifier and a masked-text version to locate suspect signals. Fit any proposed scoring rule using historical revisions without the revision being predicted, lock it, then test on subsequent untouched revisions. Compare rank order and false-green rate against cheap baselines (size, field support and a domain classifier). Versions sharing generator and trainer are correlated. There are too few clean, independent historical interventions here to claim reliable calibration. Keep the matched SFT pilot as the positive test until prospectively validated.

### 12.2 Preserve causality through rendering and OCR

The proposed separation is **shipment facts → declarations on a particular form → rendered mentions → surviving OCR evidence → policy-derived target**. The first and last objects often differ.

For example, the shipment may have 1,980 bags. A carrier declares only two rows of 990 each. A freight forwarder may print both rows and a shipment total. The same row can be duplicated on a rider and an apparent number can be a seal. A page may be absent from serving. The label must be derived after deciding which evidence survives, including legitimate shared facts and authorized normalizations. The three resulting targets can differ without changing the physical shipment.

- **Facts.** Build a coherent shipment with named parties, roles, registrations, route legs, packages at different levels, transport equipment, cargo allocations, seals, documents and references. Use typed relationships and units. Preserve the difference between physical truth and what a document asserts. Let the language model provide coherent names, phrases and multi-line prose under a checked plan. Do not make a language model the unchecked source of both truth and audit.
- **Declarations.** Choose issuer, form revision, corridor and business scenario together. Choose which facts to print, repeat, imply, mark unknown, leave blank or show only on a rider. Assign every mention an owner, evidence type and allowed wording. Include confusing non-target content. Test paired forms with one controlled difference. Keep an audit trail for why an expected field is absent.
- **Layout.** Condition on actual text and relationships, table capacity, row continuation and local reading order. Retain the existing Flow prior for macro arrangement and Jinja where useful. Vary local party, table and caption behavior separately. Mixing two plausible blocks is valid only when their carrier, shipment, terminology and references agree. Measure form-family diversity after OCR, including local topology, boundary conventions and repeated sections.
- **Evidence.** Preserve rendered mention coordinates and text through page transforms, then align to observed Paddle regions allowing split, merged, reordered and missing text. Retain links to multiple supporting regions and record competition between candidate owners. Check the post-budget tokens the extractor actually receives. Do not infer grounding just because a value occurs somewhere. When surviving evidence is undecidable under policy, surface a review or abstention case. Separately log rejected examples and why.
- **Label.** Independently apply the same extraction decision table used on real documents, including omissions, unit normalization and typed references. Compare it to the scenario's intended answer. Resolve disagreements before using it as supervision. Validate both schema and provenance. Audit a blind sample from accepted output with only the OCR and geometry available at serving. Keep inputs free of provenance metadata and synthetic hints.
- **Portability.** Reuse the evidence graph, mention-to-OCR alignment, controlled intervention harness, sampling and evaluation. Replace the business ontology, rules of admissible inference, document families, candidate validators and error costs per domain. Quantify how much real input was needed for generator calibration separately from labeled examples used for training. A method that works with unlabeled local OCR has real value in scarce-label domains, even if a completely zero-example domain remains out of reach.

### 12.3 What external work supports

- [Jiang et al., RIDGE](https://arxiv.org/abs/2504.10659) explicitly represents relationships and generates content-conditioned layouts. It learns from OCR. This supports the separation above and gives a research direction for replacing hand-designed local structure. It does not show that realistic unseen bill families can be learned with no real source distribution.
- [Šimsa et al., DocILE](https://arxiv.org/abs/2302.05658) covers both key information and item assignment and reports performance across familiar, few-shot and zero-shot layouts. Its evaluation design is more relevant here than a single geometry cutoff. Its forms and metrics do not supply a B/L performance target.
- [Generating Synthetic Invoices via Layout-Preserving Content Replacement](https://arxiv.org/abs/2508.03754) describes selectively replacing extracted fields on a source invoice, with OCR, inpainting and re-rendering. It motivates arm L. It cannot certify that this project removes all identifying content, reproduces an AUC near 0.70 or will gain a particular number of F1 points.
- [Thompson et al., form synthesis and OCR, §§4–5](https://openreview.net/pdf?id=CkX8KTZWUR#page=12) compare internal, synthetic and combined training using olmOCR and document-transcription measures. The hybrid result justifies a control. It does not estimate native R35 extraction, party assignment or manifest completeness.
- [Cao et al., GenKIE](https://aclanthology.org/2023.findings-emnlp.979/) is a relevant alternative for generative multimodal extraction. A model that sees the original page has a different information budget. First measure which disputed decisions actually need the image.
- [Ben-David et al., impossibility results for domain adaptation](https://proceedings.mlr.press/v9/david10a.html) explain why source labels and unlabeled target similarity alone cannot generally guarantee successful adaptation. That is a limit on universal assurances. A domain-specific, prospectively tested proxy can still be useful.

## 13. Reproduction notes, scope and open questions

### Replay inventory

The GPU probes used the workspace's training environment at `~/.local/share/venvs/documentparsing-train`, Python 3.12.13, Torch 2.13.0, Transformers 5.15.0, PEFT 0.19.1, tokenizers 0.22.2, LLGuidance 1.9.1, NumPy 2.5.2, PyArrow 25.0.0, and a local RTX 4090. Imports used `src` and `Brain/scratch`. Loading used the local model cache offline, with evaluation mode and no gradients. For the new Ext R34 inference, the process reported 872.45 seconds inside the decode and a peak allocated 7,296 MiB. Other probes could overlap. That duration describes this pass only. It cannot be used as an isolated throughput benchmark.

The following sequence reproduces the central checks without writing to project artifacts.

1. Hash the three JSONLs and verify embedded text hashes and uniqueness. Use `documentId` on data and `document_id` on saved outputs. Confirm order before pairing. Ext slot names skip V40, so the file index and slot number are different. The synthetic training file is interleaved. Never join these sources solely by row number.
2. Rebuild the 68 records by streaming the named raw batch using the normalizer arguments `split=sft_train`, `shard_name=r37_v2_gate1500`, `provenance=r37_v2_prescale_gate_50lc_50b_llm` and the R35 task. Apply the exclusions in §3.1. Use `build_examples` and `eval_nll_split` on the four panels, with a second suffix-only pass for real at 186. For field attribution choose the most frequent non-syntax character label per tokenizer offset, falling back to syntax when necessary. Use sums and counts including EOS.
3. Load each checkpoint's own `spatial-encoder/spatial_encoder_config.json` and weights, base model, adapter tokenizer contract and compatible grammar. Reproduce the greedy procedure in §3 with the raw suffix for the historical comparison. Only the R34 comparison and unused R37 examples required fresh generation. The R37 real outputs were already recorded. Avoid running external scripts' reporting entry points against original artifacts because some write files. The new predictions and alternate references were kept in memory.
4. Calculate native results, the common mask, the older projector check **separately**, validity strata and counterfactuals using `structured_metrics` and its returned assessments. Always record the denominators. Indicators and sums in §§5–8 are computed from the targets and observed OCR directly. The common mask in §3 retains IMO and consolidator, unlike the historical pilot strip. Do not mix the two.
5. For the cargo history use `{real,synthetic,flow-inpaint}-train.jsonl` under the R34 directory and `sft-donor-free-train.jsonl` under `data/curated/mpci-bl-r{35,36}-paddle-spatial-v1/`. For Val historical outputs use the named R34 run's `predictions/validation.jsonl`. Audit the individual `P1_` cases against `raw_batch/html/` and OCR, and inspect `val_ext_90/run_v4/bundles` for the alternative gold. The R34 RL reference differences are recorded in `validation-v2-aligned-edits.json`.

### Remaining uncertainty

I found a measurable distribution-specific learning problem, real supervisory contradictions, loss concentration, and evaluation defects. I did not identify one code path whose correction has been proven to recover the full gap. The historical design changes several variables together, R34 has far greater exposure, and the two real panels have influenced development. The observed error concentrations overlap. None of the counterfactual gain estimates can be added together. The unmeasured quantities are the causal improvement from each synthesis intervention at equal training exposure, the minimum useful real contribution, genuine unseen-family and UAE performance, and the contribution of information lost before the model sees the page.

This review did not implement a fix, train a new model, modify the active labels or run an external labeling service. The validation consisted of the source and artifact audit, CPU replays and GPU inference described above. No implementation test suite or before/after performance benchmark of a changed system applies. The next decision is whether the evidence interventions survive the matched experiment. That is the missing test between “the generator passes its audit” and “the extractor handles new real bills.”
