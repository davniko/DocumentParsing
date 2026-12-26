# Inputs, controls and reproducibility

[Back to the independent review](../r38-flow-v8-phase2-independent-review-2026-12-25.md) · [Later Phase 2b snapshot](phase2b.md)

## Scope and versions

The requested comparison is the original `flow_v8_phase1_phase2_report.md` and the attached walkthrough. I used the accompanying `flow_v8_unified_audit_and_remediation_plan.md`, the 34-image Phase 2 gallery, the benchmark driver, trained artifacts, recorded OCR, individual predictions and repository implementation. The separate Phase 2b code and output started appearing during this work. The original measurements remain attached to their own evidence. The review did not start training, change the generator, relabel examples, run paid inference, call remote services with documents or write to the original experiment directories.

Working tree HEAD was `403d0ea`. Important files are outside the commit. This is a timed review of work in progress. The most useful portable evidence is in the report tables and the topical appendices. The exact local probes and input receipts are available on this workstation in the private directory below. It contains diagnostic scripts and intermediate numerical records. Treat these as local analysis materials. Some inputs are private and some paths depend on the original workstation. Do not publish the archive.

```text
~/.local/share/documentparsing/checkpoints/r38-flow-v8-phase2-review-20261225/
```

* `receipts.sha256` records the initial input identities, with the geometry scene and two manifest files added later. The first 114 checks passed when captured. During the audit the benchmark driver, several Python files and a test changed. `receipt-check.log` recorded the first drift. Keep it as history. `sources/` contains the initial driver, reports and a **mid-review** copy of affected source files. Some checks in sections 1–7 of the main report ran before that source copy, including the CPU crossed test. The captured numeric outputs are authoritative for those checks. An exact rebuild of every historical intermediate from the latest working tree is not guaranteed.
* `later/` contains a separate source snapshot taken at 14:02:29 UTC, the subsequent Phase 2b driver, tests and replays. The report distinguishes live render artifacts from the local CPU draws. `SHA256SUMS` verifies the private archive itself. `current-inputs.sha256` records the inputs that were present at final review. Changes in a live source need an explicit comparison before reusing a result.
* `root/` contains the matching, scoring and writer probes. The other directories carry the topic names in this report. Scripts using literal `/tmp/dec25v8new` paths expect the same structure in a private scratch copy. The geometry probe's `/tmp/cross_v8a/geometry/scene.jsonl` is pinned by digest and copied into `inputs/`. The sibling morning archive `r38-flow-v8-trained-review-20261225` supplies the historical source pair and matrices.

## Local input map

The external report root is `/mnt/c/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0`. Its `scratch/phase2_benchmark` and `scratch/phase2b_benchmark` hold the two comparisons. There are two arms, `arm_a_flow_v8_upgraded` and `arm_b_val91_upgraded`. Check the directory name carefully because both use those names. Each manifest identifies a shipment by `pairIndex` and `seed`. Join OCR on `documentId` within the arm. Validate the full ordered page count, shape and target before comparing. The benchmark can write accepted files and summaries. The private checks load existing data or redirect that output to the private replay directory.

| Repository path | Role |
|---|---|
| `artifacts/flow_v8/dataset_r38_v8/{train,val}_pages.jsonl` | Compiled tree corpus and held-out control bank |
| `artifacts/flow_v8/stage1_topo_lm/best_topo_lm.pt` and `stage2_flow_dit/best_flow_full_multipage.pt` under the same root | Frozen topology and geometry models |
| `artifacts/flow_v8/stage3_r35_1488/` | Original V8 accepted training file and manifest |
| `artifacts/kie-training/flow-v8-stage3-prescale-gate-1488-fg0/` | Original extractor checkpoints, logs and step predictions |
| `artifacts/kie-training/r37-option-b-v51-gate-1488-50lc-50b-fg0/` and `r37-v2-prescale-gate-1500-50lc-50b-fg0/` under the same root | Historical matched extractor runs |
| `data/curated/mpci-bl-r35-paddle-spatial-v1/{validation-r35,validation-ext-r35}.jsonl` | 60 validation and 89 extension inputs |
| `data/curated/mpci-bl-r34-paddle-spatial-v1/real-train.jsonl` | 600 historical reference documents |
| `data/corpora/r38-flow-v7-20261223/{dataset-12823,ml-release-12823-v2}/` | Original supervision manifest and grants used by geometry checks |

## How to verify

Use the repository root as the working directory. Work in a fresh private copy of the archive for any step that writes. The initial benchmark driver defines its local path constants. Use the archived driver for Phase 2 and the later one for Phase 2b. Keep bare CPU code isolated from the concurrent evaluation. The existing script logs describe the original interpreter and options.

```bash
W=$HOME/.local/share/documentparsing/checkpoints/r38-flow-v8-phase2-review-20261225
(cd "$W" && sha256sum -c SHA256SUMS)
sha256sum -c "$W/current-inputs.sha256"
```

The probes ran under `~/.local/share/venvs/documentparsing-train/bin/python` with the repository, `src` and `scripts` on `PYTHONPATH`. Some imports use the synthesis environment's Python 3.12 site-packages. The raster gallery check uses `environments/paddle-ocr/.venv/bin/python`. Set `CUDA_VISIBLE_DEVICES` empty and single-thread BLAS. The packet/model scripts set their PyTorch threads internally. For the root probes, `H` is the external report root, `S` its scratch directory, `D` the original benchmark, `G` the original V8 training file directory, `R` the V8 extractor directory and `B` the Option B extractor directory. Topic scripts use their own environment variables as described in each appendix. Use the folder-specific shell drivers where supplied.

| What to inspect | Probe order and interpretation |
|---|---|
| Scoring | `root/predict.py` reaggregates the component intersections and denominators, bootstraps 10,000 paired documents and swaps groups. `fields/run.sh` verifies the individual output hashes and exact decomposition. `root/jsondiag.py`, `punct.py` and `common.py` diagnose loops, one-character edits and the common R34/R35 score. |
| Published metrics | `design/` checks manifests, fold overlap, the repeated groups and classifier definition. `root/recover.py` uses the original driver functions on saved inputs without invoking its write-producing CLI. Five classifier draws precede each baseline subset selection. Neighborhoods use the median of 15 draws per view and strict inequality. |
| Common support | `root/view.py` comes from the [morning method](../r38-flow-v8-trained-checks-20261225/inputs.md). I verified the five inherited matrices against that archive. `panel.py` adds the two arms. `pool.py` uses seed 20261225, sample counts [8,34,7,5,24,23,0,2,10] in page-major order, 300 draws and disjoint historical controls. `plot.py` reads the aggregate log. |
| Local arrangement | `overlap.py` verifies the vertical transition count on each cover against the production audit and partitions it by horizontal overlap. `boxdiag.py` changes only the measured vertical extent, never the source record. Equal boundaries are preserved in the unperturbed control. |
| Crossed vector test | `pkts.py` uses CPU, 24 Flow steps, batch 64, seeds 920001 + 17 × index, and the original effective-cover cycle. `cross.py` and `statcross.py` reuse the frozen inputs. The +1 intervention changes caption nominal and maximum sizes and the nominal table heading, entry, party, cargo, freight and legal sizes. No minimum size is changed. Generate local packet caches in the scratch copy. |
| Later code | `later/generate.py` uses the new production request builder. `vectors.py` and `pointers.py` check source placements and track the lines emitted specifically by the neutral continuation remark branch. `gate.py` runs the updated evidence function on older raw and accepted records. `fields/swaps_raw.py` with the later package first on the import path tests the same adverse cases. The later snapshot expects local data and artifacts at its package root. Use read-only references to the original inputs when replaying. |

The histograms use `spatial_roles` 3–6 and one-based `spatial_pages`. Inputs use the repository tokenizer and alignment, including per-subtoken horizontal position and the 6,140 per-page limit. Geometry combines a page-class-specific 8 × 8 center grid and a 12 × 12 log-dimension grid. Reading order combines local movements, same-line and role counts. The third view combines token shape with position and role. Normalize each component through square-root frequencies before cosine comparison. These are summaries of actual encoder inputs. They do not measure trained hidden states or answer correctness.

As a sensitivity check, split Val-60 using the pre-existing .75 cosine cutoff on the 174-dimensional fingerprint against the historical 600. On the 42 above that threshold the shared projection gives .63738 V8, .83822 Option B and .82955 v2. On the other 18 the figures are .65097, .80365 and .67834. This diagnostic is sensitive to cutoff and uses a small group. Neither it nor a matched histogram proves that a form or its labels were copied.

## Validation and cost

The seven original test modules were `tests/test_flow_v7_v2.py`, `tests/test_flow_v7_freight.py`, `tests/test_vector_pdf_renderer.py` and `tests/synthesis/test_flow_v8_stage0.py` through `stage3`. The original run passed 102 in 26.80 s, peak 1,195,416 KiB RSS. The second snapshot passed 105 in 22.81 s, peak 1,197,828 KiB. They contain different tests and ran under different concurrent loads. No throughput change can be inferred.

The original CPU packet replay took 158.03 s and 1,130,344 KiB peak, followed by 42.42 s and 839,180 KiB for 1,008 writer builds. The later CPU packet replay took 151.94 s and 1,134,948 KiB, then 13.39 s and 843,428 KiB for 168 writer builds. These are review costs. No production code paths were modified.

## Replaying the Phase 2b extension

The packet and OCR runs were already underway on this workstation. I used the 733 finished Paddle observations, independently sampled CPU forms and ran the admission function only in the private review directory. In copies of the archive set the import order to `later`, `root`, `design`, `later/src`, repository root, repository `src`, repository `scripts` and the additional synthesis packages. The probe `later/audit_new.py` checks the external raw count and copies the two required inputs to `later/review` before running the gate. It writes accepted files there. The final input receipt includes the originals for comparison. The following order preserves the distinct sources.

1. Run `later/manifests.py` and `later/gate.py`. Use `MODE=real` for the first run of `later/audit_new.py` to build the real reference matrix. Run it again with `MODE` unset for the later arms. The reference full-document vectors matched the earlier real matrix exactly. The later classifier and neighborhood replays are `later/new_auc.py` and `later/recover_new.py` with results in `auc.log` and `recover_final.log`.
2. Run `later/new_compare.py` to repeat matching with both new arms included. Its median columns are Real-149, 2b A, 2b B, 2 A, 2 B, Option B, original V8, disjoint historical control and R37 v2. The paired counts use the intersection of accepted shipment indices for each pair of rounds. Use `later/without.py` for the page exclusion and intact no-legal subset, with four columns giving original Phase 2, original excluding legal pages, Phase 2b and Phase 2b excluding legal pages.
3. Run `later/matched.py`, `later/token_gain.py` and `later/swaps2b.py` to inspect grouping, matched input length accounting and assignment mutations. For the later table, the page role sequence is reconstructed from the recorded legal count, final page count and duplex flag using the order in `packets.py`. In the first round the sole optional legal page was last. The real equipment-page screen treats every later page as eligible. The OCR order of the role code and label is only a proxy for visual association.
4. The repository report contains counts and examples by index. The locally preserved `later/arm_a_0055_p1.png` is a synthetic image from the benchmark. The worker normally removes temporary PNGs after persisting OCR. The temporary generator packet caches should be rebuilt from the local checkpoints for a new run.

The working directory changed during the comparison. The initial driver is preserved under `sources`. The private file `input-state.log` records the differences between the original and updated inputs. The retrieved report values were checked against their own versions. Both plots were rendered locally for visual inspection.

