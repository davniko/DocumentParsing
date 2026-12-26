# Evidence and reproduction notes

[Main decision and experiment design](../r38-realism-and-r34v2-baseline-2026-12-26.md) · [Visual guide](visual.md)

## Local materials and scope

The private replay directory on the project machine is `~/.local/share/documentparsing/checkpoints/r38-realism-and-r34v2-20261226`. It holds local Python probes and text logs, the four eligibility manifests, a visual case lookup, sampler indices, cached prior aggregate input features and input digests. It is separate from the training and generation products. The audit used this working tree, including local configurations, datasets and artifacts outside Git. Checking out the revision alone cannot reproduce it. This is diagnostic work, with no change to the training system and no runtime performance claim.

The [gallery](../../artifacts/r38-private-visual-review-20261226/index.html) lives under the ignored `artifacts/r38-private-visual-review-20261226` folder. Its `panel.js` includes sensitive recognition data. It requires the neighboring repository paths for original images. The replay archive keeps the HTML viewer and private case receipt, without duplicating that payload or the screenshots. The published Markdown has no real bill contents or individual shipment keys.

From the project root, check file integrity before interpreting results. Use the same host and paths as the review. Some large source files and local paths are essential.

```bash
set -euo pipefail
umask 077
export AUD="$HOME/.local/share/documentparsing/checkpoints/r38-realism-and-r34v2-20261226"
(cd "$AUD" && sha256sum --quiet -c SHA256SUMS)
sha256sum --quiet -c "$AUD/inputs.sha256"
export WORK="$(mktemp -d)"
cp -a "$AUD/." "$WORK/"
export TR="$HOME/.local/share/venvs/documentparsing-train/bin/python"
export SYN="$HOME/.local/share/venvs/documentparsing-synth/lib/python3.12/site-packages"
export PYTHONPATH="$PWD:$PWD/src:$PWD/scripts:$SYN"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export X=artifacts/flow_v8 Z="$WORK/root"
export G="$PWD/artifacts/r38-private-visual-review-20261226"
export C=artifacts/kie-training/flow-v8-phase5-prescale-gate-1488-fg0
export D=artifacts/kie-training/flow-v8-1-stage3-prescale-gate-1488-fg0
export U=artifacts/kie-training/r34-r64-local-e12-spatial2d-flow-inpaint-ipf12000-v2
export P="$HOME/.local/share/documentparsing/checkpoints/r38-flow-v8-phase2-review-20261225"
export A="$HOME/.local/share/documentparsing/checkpoints/r38-flow-v8-phase4-review-20261225/realism"
export Q="$WORK/inputs" T="$WORK/prior" W="$WORK"
```

`inputs.sha256` covers 39 principal files. The individual audit scripts also verify source digests, occurrence evidence and training receipts. The hash list is not an immutable copy of every dependency. Preserve the previous local archives, Arrow caches, models, manifests, branch data and historical Git objects. On rerun keep outputs and any captured logs private. Private directories include exploratory probes and draft notes. Use the final Markdown and the following analysis paths to identify the reported results.

## Reproduction order

1. **Cohort and scoring.** Run `bash "$WORK/pool/replay.sh"` and `bash "$WORK/score/run.sh"`. The former relies on a standard Python 3 interpreter and checks the draw hash. The latter uses the training environment. The selected checkpoint and prediction receipts, canonical references, bootstrap resampling and adapter checks are described in [score.md](score.md). The [pool](pool.md) ledger is needed for subsequent tests.
2. **Sampler and inputs.** Run `"$TR" "$WORK/mix/build.py"`. The [mix audit](mix.md) compares cumulative archived token counts and the reconstructed weights. In `"$Q"` run the eight analysis scripts listed in `inputs/replay.txt` in the order shown there, from repository root with `"$TR"`. These rebuild the large local historical input arrays, which are excluded from the private packet. The earlier C, D and reference arrays are present under `prior/realism`. Use `confirm.log` for the six-epoch 148-sample analysis and `add.log` for the unrestricted 149-reference replacement experiment. Do not mix them with the restricted-draw experiments below.
3. **Schema, templates and Flow.** Use the [field replay](fields.md), [template replay](templates.md) and [Flow replay](flow.md) notes. Set the template-specific variables in a subshell. `flow/current_pins.py` imports the ordinary current scenario probe and applies the fixed 200-source draw. `flow/current.log` records that path. The earlier `pins.py` and `replay.py` in that folder are exploratory controls. Use the local linguistic cache only. There is no need to start OCR, request any new completions or train either model.
4. **Covers and later pages.** Run `root/base.py`, `root/link.py`, `root/match.py` and `root/check.py` in order. Then `root/cover.py` and `root/disclosures.py`. In a separate subshell set `Q="$WORK/riders"`, export it and run `study.py`, `stats.py`, `rowstats.py` and `terms.py` in that directory. Run from repository root. D has a separate top-up manifest. Counts on D's 1,488 training rows take precedence over the 1,484 base accepted rows in its build summary. See [the reconciliation](../r38-flow-v8-phase5-checks-20261226/pairing.md).
5. **Current donor constraints.** Run `root/closure.py` after `link.py`. For `domains.py` use the G, K, R and W values defined in the pool replay shell script, inside a subshell. It checks which of the fixed parents share conservative components with Val or Ext. The three types of source ancestry are documented in [selection.md](selection.md).
6. **Matched and replacement simulations.** Append the input module path as below. The simulations never construct a new training file.

```bash
for job in p4 reverse hybrid development size mixview
do
    PYTHONPATH="$Q:$PYTHONPATH" "$TR" "$Z/$job.py" > "$WORK/$job.recheck"
    diff -u "$AUD/root/$job.log" "$WORK/$job.recheck"
done
```

`p4.py` adds Phase 4 to the 148-reference matched study. `reverse.py` takes a distinct sequence of 300 matched samples in the same bins and measures two other quantities. The first is the fraction of candidates inside **any** of the real neighborhoods. The second is the fraction of real neighborhoods containing at least three sampled candidates. The original radius is held constant. This is a sensitivity test against saturation and outliers. It cannot certify semantic plausibility. The IPF row samples 50 times from each of the first six epochs.

`hybrid.py` swaps historical observations into C and D while holding all nine bin counts fixed. `development.py` restricts to the 54 development sources. `size.py` fixes template parent count to 35 and changes the source lane. `mixview.py` tests historical exposure quotas, a template-only comparison and 641 replacements. The earlier [input audit](inputs.md) uses less restrictive source draws by design. Where one-decimal medians differ by a fraction of a point across draws or reruns, use the named script for the specified result.

A second execution of all six simulations against the archived prior features and the same reconstructed historical input arrays reproduced all six logs byte for byte. This checks analysis reproducibility given the input features. It does not repeat the original KIE training.

## Gallery verification

`root/match.py` creates a compact private `gallery.private` and `receipt.private` in the new work directory. The production gallery contains `window.review=` followed by the JSON payload in `panel.js`. Compare its parsed value with the generated payload. Check the receipt against the archived one. The local browser probe `root/view.py` uses Playwright and the locally cached Chromium headless shell 1248 in offline mode. It needs a Python environment containing Playwright. It writes sensitive screenshots to the private work directory. The saved browser logs also confirm that the six direct case links select their intended case, columns and view, and that the viewer payload matches the private receipt build. The main probe reports 110 raster loads, synchronized scrolled positions, 390-pixel viewport and document width, no script errors and no external requests. The [visual guide](visual.md) gives Windows paths and direct case links.

The review supports a comparison design. It does not provide new R35 gold annotations, independent human quality ratings, new KIE scores, or an untouched production sample. Existing validation observations were reused for diagnostics. Never use these measurements to label individual new bills, pick examples by their effect on validation scores or certify individual layouts.
