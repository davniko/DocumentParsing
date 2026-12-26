# Evidence and local replay for Phase 5 and Stage 3

[Return to the independent review](../r38-flow-v8-phase5-independent-review-2026-12-26.md)

I used the supplied [engineering report](file:///C:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/flow_v8_phase5_and_stage3_report.md), its accompanying work log, the [Phase 4 review](../r38-flow-v8-phase4-independent-review-2026-12-25.md), the current working tree based on `403d0ea`, stored configurations, model weights, training and evaluation inputs, and the complete saved evaluation predictions where available. Line numbers in the appendices refer to the reviewed sources. The checkout contains changes beyond the base commit. Use the actual digests.

The reports contain aggregate results, local synthetic gallery links and references to real cases by ordinal. The scripts, diagnostics, input inventories, report copy and work log are in a local private directory with 222 checksum entries. Keep it private. The scripts consume local shipment data, and regenerated intermediates may identify records. Per-token pickle files, geometry arrays and similar intermediates were deliberately excluded. No API access, enrichment run or training is needed for these checks.

## Scope of verification

* `root/inputs.sha256` covers 310 files, including run inputs and adapters, source modules, stage artifacts, two enrichment caches and the original supplied material. `root/extra.sha256` records eight further inputs including both reviewed images. The three score inventories contain 152 entries with some overlap. I checked the inventories against disk and checked the private archive against its own manifest.
* The historical R37 v2 Ext source digest starting `6943c41e` differs from the current `2b6a7f6d`. The historical cached labels and stored predictions allow both old and current scoring. Other compared train and current evaluation files matched. [Scoring](score.md) gives the checks and the four changed references.
* I ran Ruff with cache off against `src/document_ocr/synthesis/flow_v8`, `scripts/build_flow_v8_stage3_dataset.py` and the four stage tests. It passed. The training Python ran `-B -m pytest -p no:cacheprovider -q tests/synthesis/test_flow_v8_stage{0,1,2,3}.py` in Bash. All 37 passed in 11.29 seconds, 12.40 seconds wall time and 1,040,372 KiB peak resident set. The model loss replay reached 7.36 GB of allocated GPU memory as measured by PyTorch. These are diagnostic costs, with no change to benchmark in production.
* The test suite checks its asserted invariants. It cannot certify label completeness, held-out generalization or that earlier processes executed the same source bytes. The local review did not rerun paid calls, generate a new population, rescan original PDFs, rerun Paddle or retrain any model. The generator checkpoint probes use saved checkpoints with the current code. KIE inference here is teacher-forced. F1 uses existing generations and separately labeled in-memory diagnostics.

## Replay from the project root in WSL

The training interpreter reported Torch 2.13.0+cu130, Transformers 5.15.0, PEFT 0.19.1, PyArrow 25.0.0 and NumPy 2.5.2. The real-input classifier additionally requires the existing scikit-learn 1.9.0 environment or its cached package and dependencies. The classifier is independent of the model replay and score checks.

```bash
set -eu
umask 077
export W="$HOME/.local/share/documentparsing/checkpoints/r38-flow-v8-phase5-review-20261226"
(cd "$W" && sha256sum --quiet -c SHA256SUMS)
sha256sum --quiet -c "$W/root/inputs.sha256" "$W/root/extra.sha256" "$W"/score/*.sha256
export WORK=$(mktemp -d)
cp -a "$W/." "$WORK/"
export TR="$HOME/.local/share/venvs/documentparsing-train/bin/python"
export SYN="$HOME/.local/share/venvs/documentparsing-synth/lib/python3.12/site-packages"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD:$PWD/src:$PWD/scripts:$SYN"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export H=/mnt/c/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0
export S="$H/scratch" X=artifacts/flow_v8
export R=artifacts/kie-training/flow-v8-phase4-prescale-gate-1488-fg0
export O=artifacts/kie-training/flow-v8-stage3-prescale-gate-1488-fg0
export B=artifacts/kie-training/r37-option-b-v51-gate-1488-50lc-50b-fg0
export V=artifacts/kie-training/r37-v2-prescale-gate-1500-50lc-50b-fg0
export C=artifacts/kie-training/flow-v8-phase5-prescale-gate-1488-fg0
export D=artifacts/kie-training/flow-v8-1-stage3-prescale-gate-1488-fg0
export EXC="$C" EXD="$D"
export Q="$WORK/root"
bash "$WORK/score/run.sh"
(cd "$WORK/score" && sha256sum --quiet -c replay-checks.txt)
for name in pair topup mode gallery prepare interventions
do
    "$TR" -B "$Q/$name.py"
done
export HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=0 "$TR" -B "$Q/replay.py" C186,D186,B186,R124,C124,D124,C62,D62
CUDA_VISIBLE_DEVICES=0 "$TR" -B "$Q/modrun.py" C186 D186 B186
CUDA_VISIBLE_DEVICES=0 "$TR" -B "$Q/pairedtrain.py" C186 D186 C124 D124
"$TR" -B "$Q/outcomes.py" > "$Q/reduced.log"
CUDA_VISIBLE_DEVICES=0 "$TR" -B "$Q/bands.py" > "$Q/row-control.log"
```

`outcomes.py` imports the common scoring and bootstrap code, and `bands.py` reuses its span masks. For the latter the first array gives totals over bills for the original-early flag, changed early and late cut positions, then loss sums and all-token hits for original, early and late. The next array is the paired loss contrast with its percentile interval. `detail.py` provides supplementary reductions. The GPU diagnostics check available archived loss values to 0.000001 on the audited system. Other GPU kernels, padding and bf16 rounding can perturb results. The separate inventory utility is `pin.py`. It uses `REP` and `A` for the original report and attachment.

## Additional evidence by directory

| Directory | Evidence and order |
|---|---|
| `score` | [Full panels, reference changes and contribution arithmetic](score.md). The shell entry point above reruns the evaluator and breakdowns. |
| `root` | [Pairing, finalization and proposal sampling](pairing.md) and [loss and input interventions](model.md). |
| `geometry` | [Structural supervision, compiler and crossed generator checkpoints](geometry.md). Run the sequence in its last section. Raw geometry requires the local Phase 2 folder's digest-checked `inputs/scene.jsonl`. |
| `decode` | [Repairs, repeats and validation](decode.md). The final section lists entry points using `EXC` and `EXD`. |
| `cargo` | [Schedules and measurements](cargo.md). See the script list at the end. |
| `samples` | [Descriptions and marks](samples.md). `base.py` supplies shared data for `evidence.py`, `head.py`, `ownership.py`, `position.py`, `scores.py`, `spatial.py`, `subsets.py` and `wording.py`. |
| `fields` | [Parties, carrier and service evidence](fields.md). Includes the bill-level control probes. |
| `gates` | [Mutation definitions and counts](gates.md). Use a subshell with the generation paths in the appendix. `C` and `B` there refer to generation folders. |
| `realism` | [Encoder features and population comparisons](realism.md). `replay.txt` specifies the earlier Phase 2 and Phase 4 artifacts, environment overrides and script order. |

Each appendix separates logged measurements, new computations and prospective changes. These diagnostics are intended to support a decision about the next experiment. They do not form a new release, a production gate or a claim about a new training run.
