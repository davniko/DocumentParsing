# Evidence index, scope and reproduction

[Main report](../r38-where-synthesis-differs-and-donor-refresh-2026-12-26.md) · [Earlier audit checkpoint dependencies](../r38-realism-and-r34v2-checks-20261226/replay.md)

The local working copy had concurrent work. Git base `403d0ea` by itself does not identify the material analyzed. The private evidence directory is `~/.local/share/documentparsing/checkpoints/r38-donor-refresh-20261226`. Keep it private. It contains source identifiers, review nominations, scripts, hashes, small analysis arrays and logs. It is not a distributable dataset or a new training release. No external API or paid inference was used. The four constrained result files came from the separate experiment. I ran CPU inference for topology and layout probes and no KIE inference. The observations concern specific files. At the final analysis cut I had the V8.2 Stage 1 and strict-cover checkpoint artifacts, without a completed full multipage V8.2 OCR result for this comparison.

## Verify the evidence first

The checkpoint's `source.sha256` covers the active policy, key implementation files, checkpoints and input files. Its own `SHA256SUMS` inventories archived bytes. The placement snapshot has a second source manifest. Use an isolated copy for reruns, especially if a work stream has changed code. The scripts use the repository root as the working directory. They read other local corpora and earlier checkpoints in place. The archive by itself is insufficient to regenerate the inputs.

```bash
set -euo pipefail
umask 077
audit="$HOME/.local/share/documentparsing/checkpoints/r38-donor-refresh-20261226"
(cd "$audit" && sha256sum --quiet -c SHA256SUMS)
sha256sum --quiet -c "$audit/source.sha256"
scratch="$(mktemp -d)"
cp -a "$audit/." "$scratch/"
source "$scratch/root/env.sh"
export J="$scratch/preview"
mkdir -p "$J"
"$TR" "$Z/sensitivity.py"
"$TR" "$Z/predict.py"
"$TR" "$Z/sumpair.py"
"$TR" "$Z/map.py"
```

The replay environment pins the available local training interpreter and adds the synthesis dependencies. It sets `U` to the directory of the copied checkpoint and `Z` to its `root`. The earlier real-vs-R34v2 checkpoint is `Y` and the report brain directory is `H`. Review environment paths locally before replay. A source hash mismatch marks a changed experiment. The screen snapshot was inspected as code. The probe extracts just two metric functions. Recheck the script before evaluating that probe against changed scratch content.

## Probe map

| Area | How to reconstruct |
|---|---|
| Cover distributions | In `root` use `bands.py` then `decomp.py`, `context.py` and `sensitivity.py`. `ink.py` reads previous extractor view arrays and verifies normalization and page/equipment metadata. `map.py` writes the local interactive view. `view.py` uses the local Playwright environment for offline desktop and narrow viewport checks. The eight metrics and five arms were exercised at both widths. |
| Outcome association | `predict.py` uses the prior production scorer component arrays in `prior/score` and the previous cover and document histograms. `prior/inputs` stores historical and template feature arrays. The P and B caches live in the previous Phase 4 and Phase 2 audit directories. Source identity, feature calculation, evaluation ordering and sampling are further described in the linked earlier reviews. |
| Stage 1 | `counts.py` reconstructs the count path and exact encoded tree differences. `cross.py` computes all four held-out scores using the saved weights on CPU. `countmode.py` uses only the five prefix tokens. The `stage 1` and `stage 2` labels inside the latter two raw logs refer to version suffix 1 and 2, both topology checkpoints. |
| Placement | Use the `placement` directory per [the placement appendix](placement.md). `root/paircheck.py` verifies the common usable pages. Run `bash "$Z/paired.sh" 0 1` and `sumpair.py` to test two layout models over three seeds and two encodings. These six local workers can instead be run serially via `generalize.py` with model suffix 0 or 1 and seed 20261226 through 20261228. Use the same log names. Neither model argument refers to a topology checkpoint. |
| Screen | `screen.py` reads the scratch script under `H` and saves the measured version. `checkshort.py` and `twomarks.py` isolate the nonempty positives. The previous Phase 5 `samples/spatial.log` provides the independent stream comparison. |
| Relations and parties | Use `semantics/singleton` per [the relationship tests](semantics.md) and `parties` per [the reference tests](parties.md). Recompute cached cases via the source scripts. Some probes import the earlier `gates/library.py`. Mutations change in-memory copies only. |
| Saved predictions | Use `decode` with `H` temporarily set to the report's `scratch` subdirectory. `ana.py` and `residual.py` check the completed files. Refer to [the scoring analysis](decode.md) for decomposition and caveats. |
| Original dry draw | `anchors.py` loads the earlier `pool/draw.jsonl` and `mix/epochs.npy`. `lineage.py` and `isolate.py` require the earlier `bands.py` arrays. See [the bank](bank.md) for all four selection digests. |
| Original annotations and donors | Use the probe-specific variables and ordering in [policy](policy.md), [reader](reader.md) and [donors](donors.md). For the reader set `Q` to the copied `reader` directory and `B` to the earlier checkpoint `Y`. The mock transport probe is self-contained with HTTP and key access replaced. Never run the actual labeling CLI as a reproduction step. |
| Revised dry draw | After `isolate.py` run `bash "$Z/fence.sh"`, `bash "$Z/fence-review.sh"`, `bash "$Z/fence-donors.sh"` and `bash "$Z/pilot.sh"`. These use the revised membership digests, inspect the two overlay discrepancies, repeat the native comparisons and assignment checks, and generate the 12 private nominations. The original probes' detailed findings refer to the first register unless explicitly repeated. |

## Boundaries

* Quantitative totals on completed OCR and on frozen predictions describe those artifacts. OCR cue counts are imperfect indicators. The actual corpus contains related pages, repeated donors and shared source families. The 1,488 rows per run are not 1,488 independent form designs.
* Changing an isolated variable in the live packer shows what caused a change in **that output of the packer**. The resulting evidence does not establish a change in the generated image, downstream OCR, generation acceptance, KIE generalization or a released score. Counted challenge failures are separate from examples where a defect actually exists in accepted data.
* Measurements use completed C and D files including D top-ups. The earlier [Phase 5 evidence](../r38-flow-v8-phase5-independent-review-2026-12-26.md) documents how those models and files were selected. The later V8.2 validation corpus is for generator diagnostics and differs from the KIE Val and Ext panels.
* No training, renderer or data-processing code was shipped. There is no runtime speedup or performance change to claim. Verification consisted of artifact replay, counterfactual checks, consistency assertions, checksums, document and interactive view checks. The new reader, qualification, compilation, training and measurement contracts are plans.
