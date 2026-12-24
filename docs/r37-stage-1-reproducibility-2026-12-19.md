# R37 Stage 1 implementation and verification

19 December 2026 · [Development plan](r37-synthesis-development-plan-2026-12-19.md#1-reproducible-baseline) · [Flow experiment design](r37-flow-architecture-and-reprocessing-2026-12-19.md#experimental-specification-before-implementation) · [Historical baseline](r37-synthesis-baseline-20261219/README.md)

## Status and scope

**Stage 1 has started. Its exit test remains open.** The experimental specification for both Flow designs was written first. This implementation addresses production dispatch and shard integrity, a repeatable reconstruction of the archived pilot, source availability and exclusions, exact example replay up to the training cache and an evaluator defect. It keeps the shipment sampler, Flow weights, prompt, alignment policy, acceptance rules, training inputs and references unchanged. There was no training, service call, change to a historical corpus or new dataset release.

The evidence separates three questions.

1. Can we reproduce the old observations and decisions? Yes for the saved v3+ OCR rows, archived memberships, assembled objects and cached unpadded examples tested below.
2. Are those decisions correct? Some demonstrably accept corrupt assignments. A historical replay passes only if it can still expose these failures. A new supervision policy must reverse the incorrect decisions and keep valid alternatives.
3. Does better synthesis restore real F1? That experiment remains ahead. These changes prevent uncontrolled comparisons. The production dispatch bug did not create the historical 624, which already contained 312 bills from each pool.

## Rerunning the checks

Run from the checkout root with the archived local files in place. The training interpreter has Jinja2, the historical gate's renderer dependency, plus the tokenizer and spatial runtime. The synthesis interpreter has the source-inventory dependencies. These commands create audit outputs only. Use a fresh directory for a different snapshot.

```bash
set -euo pipefail
export HF_HUB_OFFLINE=1
train="$HOME/.local/share/venvs/documentparsing-train/bin/python"
synth="$HOME/.local/share/venvs/documentparsing-synth/bin/python"
audit_dir="$(mktemp -d)"
"$synth" scripts/audit_r37_flow_sources.py --workers 8 --out "$audit_dir/flow.json"
"$train" scripts/replay_r37_baseline.py --workers 6 > "$audit_dir/replay.json"
"$train" scripts/replay_r37_baseline.py --workers 1 --ledger > "$audit_dir/attempts.csv"
cmp "$audit_dir/attempts.csv" docs/r37-synthesis-baseline-20261219/attempts.csv
"$train" scripts/audit_r37_spatial_inputs.py \
  --run-dir artifacts/kie-training/r37-v3plus-tier3-624-50lc-50b-fg0 \
  --output "$audit_dir/spatial.json"
sha256sum "$audit_dir"/{flow.json,attempts.csv,spatial.json}
```

Full local outputs are reconstructible. Keep per-document manifests private. The source and cache audits publish only after successful validation and accept an identical prior output. The replay writes to stdout. Check exit status before accepting any redirected file.

| Output from this checkout | SHA-256 |
|---|---|
| Source inventory, same at 4 and 8 workers | `be65217845cf45b8ad56988ebbb2d648cea23e88787c5462a19fa1d4f093b804` |
| [Historical attempt CSV](r37-synthesis-baseline-20261219/attempts.csv) | `ff0855fb36b21f4b2a365caf7fcbf95a122a578fe0f29ddc397d1ae2811a9d74` |
| Spatial input and label replay, two identical runs | `a3abaa602c3099f572c4c2c2e62a764643d2391701b356e6bb92223bd0682abb` |

## 1. What is recoverable for Flow

The [source audit](../scripts/audit_r37_flow_sources.py) joins the first-page and continuation JSONL files to their source records and page membership. It checks the V5 manifest, splits, prior migration mappings, selection records, original and staged PDF bytes, indexed page receipts, hashes, image dimensions and coordinate frames. It decodes native OCR, reruns normalization and checks ordered results against the historical index. For excluded pages we know counts and staged exclusions. We have not reconstructed missing OCR or an original-to-staged page transform.

| Population | Measured result |
|---|---:|
| Distinct selected staged PDFs | 1,870 |
| Documents clipped before OCR / original pages removed | 76 / 562 |
| Documents trimmed after staging / additional pages excluded | 134 / 294 |
| Used pages from filtered / untapped cohorts | 2,593 / 1,001 |
| Retained coordinate rasters and native OCR JSON pairs | 3,594 |
| Recognized lines | 392,519 |
| Label source counts, gold / ordinary silver / relaxed silver / LLM layout | 490 / 1,087 / 286 / 7 |

The two page losses are sequential. The document groups can intersect. The 76 original files were found, hashed, and separately checked with PDFium against their declared original and staged page counts. There are 4,450 pages before these two selection operations, 3,888 staged and 3,594 represented. This is a material issue for learning when to stop or continue. A last observed page after a cutoff cannot automatically become a true end-of-document training label. Preserve an unknown or censored end state until native order, last-page status and meaningful contents are verified. Recover a stratified sample of excluded pages before deciding how many deserve fresh OCR. Some may be unrelated attachments or repeated conditions of carriage.

### Registration

For each retained page compare `pages[i].blueprint.regions` against `pages[i].recognized_lines` in the source audit. Across 320 documents, 349 pages differ, comprising 228 first and 121 later pages. The [first-page extractor](../src/document_ocr/synthesis/direct_layout/macro_layout/extractor.py#L1581) clamps the count to 1–500. [Continuation extraction](../src/document_ocr/synthesis/direct_layout/macro_layout/continuation_extractor.py#L436) counts nonblank boxes and also caps the [stored value](../src/document_ocr/synthesis/direct_layout/macro_layout/continuation_extractor.py#L484) at 500. On 54 pages the difference disappears under count clipping alone, including 53 legal-terms pages. On one other page the native count also exceeds 500 but the blueprint count is 423.

After applying only the numerical bounds, 295 discrepancies remain. Broken down by historical label source, 123 are gold, 95 ordinary silver, 74 relaxed silver and 3 LLM layout. Blank filtering, preprocessing and resegmentation must be distinguished from incorrect registration. Counting alone cannot make that distinction. Even equal counts give no guarantee of identical spans. Reproduce the check from the inventory with the following expression.

```python
from collections import Counter
import json
from pathlib import Path
import sys

sources = json.loads(Path(sys.argv[1]).read_bytes())
residual = Counter()
for doc in sources["documents"]:
    for page in doc["pages"]:
        lower = 1 if page["page_index"] == 0 else 0
        bounded = max(lower, min(500, page["recognized_lines"]))
        if bounded != page["blueprint"]["regions"]:
            residual[doc["label_source"]] += 1
print(residual)
```

Before training, link occurrences by verified page identity, coordinate transformation, normalized text and geometry with explicit split, merge and ambiguous cases. Evaluate matches and abstentions on independently reviewed pages from every source tier. Keep unknown fields masked. Do not copy region indices across historical versions on the strength of matching document IDs.

### Independence

The audit compared staged and underlying Flow PDF identities with protected controls, including Val, Ext, pilot and Gate 2. There were no exact PDF matches between Flow and the controls. Among controls, Val is contained in the pilot (60 matches) and Gate 2 overlaps Ext on 50 novel and 8 stress bills. These panels cannot be added as independent replications.

The [raster comparison](../scripts/audit_r37_flow_sources.py#L462) found 3,451 distinct retained Flow raster hashes, 42 occurring more than once. Among 636 protected pages from 351 PDFs, two exact raster hashes also occur in Flow. One occurs on seven Flow pages and three Ext stress pages, the other on one Flow page and two pilot-only pages. All eight Flow occurrences have the historical `legal_terms` role. That warrants a recurring-page policy. It does not establish duplicate shipments or copied extractor answers.

Keep exact copied pages together for page-level evaluation. Flag repeated boilerplate separately from shared first-page forms so a common terms page cannot connect an entire industry into one family. Cluster masked text, ruling and geometric signatures on bill faces and meaningful continuations. Adjudicate borderline pairs before freezing family assignments for generators, priors and downstream evaluation. Model selection on existing panels remains exploratory.

## 2. Historical replay and the supervision boundary

The [baseline replay](../scripts/replay_r37_baseline.py) verifies the pinned baseline JSON and CSV, 14 local inputs and 760 HTML files. It enforces unique full IDs, order, seeds, pages, membership and complete normalized object equality. It replays the alternate standalone gate, repeats alignment and tests restart from the pre-OCR manifest on the same captured pages. Rejected rows are part of the denominator. The single historical exception is matched by its exact schema path, error type and reason. Unexpected failures propagate.

| Test | Result |
|---|---|
| Saved OCR through historical assembly | 760 attempts, 1,554 pages, 46 rejection returns and one address validation exception |
| Accepted objects | 713 exact matches, 624 train and 89 synthetic holdout |
| Restart from pre-OCR targets | 714 eligible. The description changes for `P1_0289` and `P1_0724` becomes eligible |
| Historical standalone gate | 714 eligible. `P1_0598` fails assembly's disjoint address check |
| Delete one referenced container parent | 276/276 schema rejections |
| Delete a required allocation link | 276/276 changed targets still accepted |
| Swap two unequal row counts | 183/183 changed targets still accepted |

The [tests](../tests/test_replay_r37_baseline.py) require the differences above. One equal headline eligible count conceals two different changes. Preserve this replay as an immutable control when the new policy is introduced. Compute both outcomes and explain every changed attempt. A full production run still stops on an unexpected schema exception. The historical allowlist belongs only to the retrospective experiment.

## 3. Production dispatch and recovery

### Diagnosis

Before editing, I intercepted the three production CLI routes at the shard call using `inspect.signature(...).bind(...)` with defaults applied. The requested large-carrier ratio, directory, swap probability, force and preview were `0.5`, an explicit pool, `0.22`, true and `8`. One shard received all five. Full SFT and RL both received `0.0`, `None`, `0.15`, false and `4`. See the [original probe](r37-synthesis-baseline-20261219/README.md#4-full-production-and-one-shard-execution-disagree).

In a disposable directory I placed a deliberately corrupt records file next to a marker claiming three documents, a bad records digest and a manifest with a different seed. Requesting two documents with the marker's seed returned the corrupt file without running a phase. Requesting a different seed dispatched OCR alone against that stale manifest. The child was intercepted for this negative control. A template count, a weak completion marker and a file's existence were insufficient to decide reuse.

### Implementation

- [Resolved recipe](../scripts/r37_shard_recipe.py) captures the actual generator and OCR commands for single-shard, SFT and RL builds. It records pipeline and linguistic settings, interpreters, package inventory digests, device, Paddle settings and weights, workers, threads, preview and retention settings, pool paths and content (including metadata), both Flow checkpoints, page prior, phrase bank, five source registries, Python source inventory, Chromium version and host font-file inventory. The alias `gpu` resolves to `gpu:0`. Dependencies are resolved once per CLI invocation. Hashing the source tree is conservative. Even an unrelated source edit can require a clean output location.
- [Shard execution](../scripts/build_r35_donor_free_dataset.py#L217) requires the exact split, shard index, base seed, batch size and recipe. Generation checks manifest metadata, per-index seeds, cohort stride, unique IDs, HTML paths and planned pages. `generation_done.json` pins manifest, HTML and, when active, linguistic cache and summary bytes. A verified generation can be recovered after OCR failure without a second model call. An unsealed generation cannot be resumed automatically.
- OCR verifies ordered one-to-one document IDs, render metadata, page indices and page counts. `shard_done.json` ties the records and requested previews to the generation receipt. On resume all retained inputs and outputs used for these decisions are checked. Raw OCR can legitimately change the aligned target, so the two target snapshots are preserved in separate files. The batch runner deletes its transient PDF and BMP work even with `--keep-shard-binaries`. That option preserves the generated HTML in this path.
- [Assembly](../scripts/build_r35_donor_free_dataset.py#L376) keeps the historical first-clean rule. The per-shard decision JSONL records raw document, split, index, seed, pool, pages and decision. Selected rows carry output identity, canonical joined-text and target hashes. The dataset manifest separately pins ordered JSONL bytes, decisions, shard receipts, validation files, seed schedule and collection settings. Duplicates by ID, text digest or bill number carry separate reasons. A schema exception retains its type, detail and record context, writes a failed prefix ledger and blocks publication. Rows beyond quota are never labeled valid by implication.
- For each successful split, `generated = visited + unvisited_after_quota` and `visited = accepted + sum(rejections)`. The acceptance rate uses the visited denominator. The manifest includes per-pool dispositions, including unused rows. The sharding guard prevents overlaps of document seed blocks. A shard with zero accepted rows stops collection and reports its ledger. This conservative stop can interrupt a very difficult cohort. It prevents uncontrolled repeat spending and does not establish that the remaining population is exhausted.
- [Publication](../scripts/build_r35_donor_free_dataset.py#L718) checks requested validation files, separates zero-target splits, stages ordered JSONL writes in the destination directory and publishes the dataset manifest last. A completed full build verifies manifest inputs, file and decision hashes and exact serialized output on replay. A different build requires a new publication directory. The optional emitted YAML still targets the existing R36 training preset. Its provenance reflects whether linguistics actually ran. Generating it in the test only checks that contract.

### Operational boundaries

Use a distinct publication and shard root per experiment, with a single writer and frozen dependencies during the build. Receipts detect drift across invocations. They cannot detect every mutation during a running subprocess, attest the entire OS or GPU, establish actual font substitution in the browser, or guarantee a remote provider will return the same answer. The cached response files and actual generated artifacts are the replay boundary. Do not mix an old historical shard tree into a new run.

A forced refresh of an unpublished build archives the encountered shard under a timestamped sibling before regeneration. Enabling linguistic generation can therefore incur new charges. A published output directory refuses force. Avoid sharing a writable shard tree across already published datasets. An interrupted or old unverified generation requires a fresh root or explicit refresh. An interrupted verified generation resumes at OCR. A full build encountering a different final batch size refuses reuse because joint Flow draws depend on batch size. When prebuilding a tail in single-shard mode use its exact planned size.

The v21 `--dry-run-from-pilot` route is a separate historical utility with different exclusion and quota handling. Use the dedicated R37 replay for the v3+ archive. Neither that utility nor a direct call to the older standalone audit constitutes a current R37 production acceptance test.

### End-to-end smoke test

This is a deliberately tiny, offline generation test. Use a disposable folder within the checkout for the config's relative paths. Running the command twice exercises generation and verified replay. No LLM option is present.

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
run="$(mktemp -d "$PWD/artifacts/r37-stage-one-check.XXXXXXXX")"
for pass in fresh replay
do
  "$HOME/.local/share/venvs/documentparsing-train/bin/python" \
    scripts/build_r35_donor_free_dataset.py \
    --out-dir "$run" --device gpu --n-workers 1 --cpu-threads 2 \
    --shard-size 2 --sft-clean-target 1 --rl-clean-target 1 \
    --large-carrier-ratio 0.5 --large-carrier-brand-swap-prob 0.22 \
    --preview-limit 1 --emit-sft-config "$run/config.yaml"
done
```

Both CPU Flow phases, Chromium and GPU Paddle ran. Each split generated one boutique and one large-carrier bill. The first accepted row filled the one-bill quota in each split. Both selected bills were boutique and both unvisited rows were large-carrier. This demonstrates why intended, realized and selected proportions must be reported separately. It does not estimate selection bias at production size. All 16 files retained their modification timestamps on verified replay. Independent single-shard tests also verified that a prebuilt SFT batch could be consumed in a full build while RL was generated.

| File | SHA-256 |
|---|---|
| SFT generation manifest | `bbf68dd081a7b2c0bd5822e1ef0d1b42f30dcba173700e22aabf3f4f8ec1e10f` |
| SFT raw OCR | `98f5abc32246da2b88fc685a7a9f680b2cd018ad28ba0bb9e6779cdf55242ac0` |
| RL generation manifest | `e7ea6d6d1e678e64c4d433a46e9c7b6df7bce4844653b7f465c0deffce926e5b` |
| RL raw OCR | `4580d7ed578c3d5a9e71f9d0e1b578bfdbfe53472cdee822412ecee3607543c1` |

The original single-shard implementation produced the same first two hashes. Fresh generation equality here does not guarantee bitwise determinism on other seeds or hardware. The [builder tests](../tests/test_r37_shard_recipe.py) also simulate linguistic requests and phase interruptions, including recovery without requesting linguistics twice. No paid provider behavior was exercised.

## 4. Replay of the model's actual training inputs

The [spatial replay](../scripts/audit_r37_spatial_inputs.py) checks the archived and resolved configuration, data hashes, tokenizer identity, decoder contract, prompt, inspection, expected shard inventory and cache identity. It retokenizes through the trainer and compares Arrow values and column types in order, including a byte comparison for floating-point signed zero. It records per-page source and bounded hashes, cut positions, target text hashes, array hashes, length and exclusion decisions. It does not populate missing cache files.

| v3+ split | Rows | Pages | Additional page cuts | Source truncations | Target exclusions |
|---|---:|---:|---:|---:|---:|
| Synthetic training | 624 | 1,285 | 0 | 0 | 0 |
| Real Val | 60 | 111 | 0 | 0 | 0 |
| Real Ext | 89 | 176 | 0 | 0 | 0 |
| Total | 773 | 1,572 | 0 | 0 | 0 |

All 11 columns matched across 12 shards. This rules out a discrepancy at this specific JSONL-to-unpadded-cache boundary on this run. It cannot rule out upstream losses, prior text edits, missed OCR regions, batching effects or sampling and exposure differences. The 1,572 pages here and the earlier 1,554 count refer to different populations. The former includes real evaluation and excludes the synthetic holdout and rejections.

As a negative control the earlier v2 replay stopped on the changed Ext file digest. The old Ext pin starts `6943c41e`, the current one `2b6a7f6d`. A direct, separate four-shard cache comparison found changes confined to labels and target length at zero-based positions 1, 44, 68 and 71 in the 89-row panel. Do not overwrite the old pin. The prior run cannot be described as an exact replay against today's targets.

## 5. Evaluator contract

The [trainer](../src/document_ocr/training/runtime.py#L291) adds `spatial_encoder` to the effective saved modules when spatial embeddings are configured. The [standalone loader](../tools/evaluate_kie_checkpoint.py#L61) previously checked only the raw list. The correction mirrors the runtime without mutating configuration, remains strict about extra or missing modules and keeps the original state and metadata checks. [Regression tests](../tests/test_evaluate_kie_checkpoint.py) include a corrupted spatial dtype.

- Compared adapter metadata and active spatial tensors with the spatial sidecar at R34v2 step 750 (14 tensors), R36 step 836, R37 v2 step 186 and v3+ step 195 (16 each for the latter three). All four passed the corrected adapter-level checks.
- Prepared the v3+ data in a disposable copy using the recorded cache identity. On the first two validation bills in recorded order, compare the standalone loader to base-model loading plus the spatial sidecar and PEFT adapter. The input batch was 2 × 4,888. All 16 active tensors agreed. Over 32 generated tokens, IDs and logits (2 × 32 × 262,144) matched exactly, maximum absolute difference zero. Both prefixes matched the archived predictions. The probe took 3.74 s, peak CUDA allocation 2,255,812,608 bytes.
- Full decoding and stop-reason parity remain unverified. R34's older receipt predates the page defaults, and the v2 Ext digest differs. These independent guards remain active. The [historical scoring check](r37-synthesis-baseline-20261219/README.md#5-resolution-of-the-existing-transfer-comparison) documents both gold self-scores. No F1 improvement follows from fixing the loader.

## 6. Validation and costs

**160 tests passed** in 45.06 seconds, 15 warnings concerning multiprocessing fork behavior and PEFT EVA initialization. GNU time measured 46.48 seconds elapsed and 1,214,988 KiB peak RSS. All eleven changed Python and test files passed Ruff lint and format checks. This is the targeted suite. The unrelated historical suite failures recorded in the [earlier audit](r37-v3plus-fix-audit-2026-12-18.md#executable-checks) were outside this run.

The local training environment lacks pytest. The following uses its runtime packages with the local synthesis environment appended for the test runner. For a combined environment with compatible packages installed, ordinary pytest works.

```bash
export PYTHONPATH=src:scripts PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
"$HOME/.local/share/venvs/documentparsing-train/bin/python" -c '
from pathlib import Path
import sys
sys.path.append(str(Path.home()/".local/share/venvs/documentparsing-synth/lib/python3.12/site-packages"))
import pytest
sys.exit(pytest.main(sys.argv[1:]))
' -p no:cacheprovider -q --tb=short \
  tests/test_r37_shard_recipe.py tests/test_replay_r37_baseline.py \
  tests/test_r37_flow_sources.py tests/test_audit_r37_spatial_inputs.py \
  tests/test_evaluate_kie_checkpoint.py tests/test_post_ocr_align.py \
  tests/test_training_data.py tests/test_spatial_embeddings.py tests/test_r37_audit_fixes.py
```

### Timings

Local WSL, RTX 4090, one OCR worker with two CPU threads in the production smoke test. Wall times include process startup unless specified. GNU time RSS is the largest reported process high-water mark, not simultaneous tree or GPU memory. The multiprocess historical replay uses separately sampled process-tree PSS. These are small, sequential observations under shared load, insufficient to claim a throughput gain.

| Workload | Comparison | Current measurement |
|---|---|---|
| Fresh single shard, two bills, five pages, previews off, HTML retained, seeds 1000000 and 1000017 | Original 35.83 s / 3,353,180 KiB RSS | 34.53 s / 3,354,868 KiB. Same generation and OCR bytes. An earlier intermediate run took 36.38 s. |
| Completed single shard | Original blind skip 0.88 s / 101,796 KiB | Verified replay 2.52 s / 120,764 KiB |
| Full build with config, four generated bills, eight pages, two selected | Historical full route ignored requested settings, so a direct quality-equivalent comparison would be misleading | 67.29 s / 3,333,292 KiB, about 0.059 generated bills/s and 0.119 pages/s. Verified replay 2.41 s / 130,376 KiB |
| Historical v21 pilot, 500 raw bills and 350/91 selected | 23.91 s / 163,060 KiB | 24.16 s / 164,852 KiB. Both split digests unchanged. |
| Historical 760-row acceptance replay | One worker 62.25 s / 120,855 KiB tree PSS | Six workers 21.36 s / 373,100 KiB tree PSS |
| Source audit | Four workers 35.49 s / 317,616 KiB RSS | Eight workers 27.55 s / 385,600 KiB, identical bytes |
| Spatial audit | Simpler Python conversion of Arrow values 22.45–23.98 s / 1,238,468–1,238,600 KiB RSS | 19.40–19.68 s / 1,243,744–1,256,624 KiB with hashes and cut receipts |

**Verification is slower than skipping.** The extra 1.64 seconds in the single-shard replay pays for content and environment checks and parsing. In a separate profile, recipe construction accounted for 1.30 seconds. A mounted-file probe reading 998 files measured 3.07 s sequentially, 0.57 s with four threads and 0.56 s with eight. File reads use four workers. Independent package, browser and weight checks overlap and the recipe is shared across shards. No old fast path bypasses verification. Production-scale hashing, peak memory and sustained generation throughput remain to be benchmarked.

The evaluator's metadata and weight check was timed over 20 warm local-file checks per variant in alternating order. Nonspatial median 29.056 to 29.178 ms, traced peak unchanged at 2,106,681 bytes. The old validator rejected the spatial input, so the valid-path baseline had the missing module already in its configured list. Median 61.457 to 61.402 ms, traced peak 2,107,369 to 2,107,401 bytes. These figures cover validation only.

### Two limitations found while testing

- The original CPU-only OCR trial on the same five pages failed after 101.33 s, peak RSS 4,643,980 KiB, with five enqueued and zero returned. The [runner's teardown](../scripts/run_pillar1_validation_batch.py#L1061) allows 60 s for collection, then 30 s per worker before killing a remaining process. No first page arrived inside that window. Slowness versus a hung worker has not been isolated. GPU OCR completed repeatedly. The worker lifecycle was left unchanged. CPU reliability remains open.
- The old v21 example's 350/100 request exhausts its 441 observed clean rows. The expected failure was reproduced. The separate same-input comparison above uses all 441 available rows. It leaves the acceptance policy and requested production quotas untouched.

## Where Stage 1 continues

**Subsequent verification.** The [Stage 2 follow-up](r37-stage-2-evidence-2026-12-19.md) implements upstream identifiers, capture receipts, a common decision, bounded worker recovery and a controlled representation trial. The observations above describe the Stage 1 snapshot. The table below records its original handoff.

| Open item | Evidence needed to close it |
|---|---|
| Upstream identity and replay | Create a shipment ID before sampling, record variant, draw and capture IDs, independent random streams, realized plan and actual disclosures. Include failed generation and OCR attempts, retries, incomplete batches and spend. Preserve native region order and page transformation before reordering. |
| Common decision history | Route the production quality audit and assembly through one versioned decision record. Keep the old 0289, 0598 and 0724 outcomes as controls. Account for the entire tail on a failed batch, separately from successful quota tails. |
| Family separation | Resolve original-to-staged page correspondence, count discrepancies, repeating pages and cross-form lineages. Freeze family and combination splits with exposure records before any model fit. |
| Rich representation trial | Hand-verify first-page and continuation graph samples across label tiers. Round-trip a table, a party block and a continuation through substitution, rendering and actual OCR. Reject silent truncation and audit ownership independently. See the [experiment matrix](r37-flow-architecture-and-reprocessing-2026-12-19.md#d-comparisons-and-failure-criteria). |
| Evaluator and cost | Reconcile historical receipts without bypassing integrity checks, verify full decodes and raw stops, actual training exposures, memory and costs at a representative size. Establish comparable runtime evidence before releasing a build. |

The most useful next controlled example is a fixed shipment with unequal allocations across containers and a continuation page. Preserve the same facts across valid layout variants and introduce one invalid reassignment at a time. The historical negative controls already show the gate's weakness on these examples. An independent evidence check must distinguish a legitimate continuation from a missing link, a swapped row and an unsupported allocation before improved layout coverage can count as a useful training gain.
