# Phase 4 independent review replay guide

[Back to the independent review](../r38-flow-v8-phase4-independent-review-2026-12-25.md)

The report and aggregate evidence are under `docs`. Reproduction material is local to this workstation because the probes read nonpublic shipment data and the generated intermediates may identify documents. Do not publish the diagnostic directory. No API credentials, external model requests or training runs are needed. Replays require the existing project data, local model cache, historical artifacts and environments.

## Evidence map

| Question | Report | Local directory and entry points |
|---|---|---|
| Did the corpus really change transfer? | [Scoring](score.md) | `score/run.sh` includes the evaluator, cross-checks, bootstrap and Arrow comparisons |
| What did the pretrained adapters learn? | [Model replay](model.md) | `root/effects.log` and scripts below |
| Which output failures are syntactic? | [Decoding](decode.md) | `decode/check.py`, `probe.py`, `target.py`, `footprint.py`, `section.py` |
| Which associations are absent? | [Cargo](cargo.md) | `cargo/probe.py`, `dec.py`, `loc.py`, `footprint.py`, `cache.py`, `official.py`, `contrast.py` |
| How can a one-container document lose cargo? | [Singletons](single.md) | Run score first, then `single/single.py` and `single/run.sh` |
| Did the field proxies mean what was claimed? | [Fields](fields.md) | `fields/audit.py`, `attribution.py`, `competing.py`, `signatures.py`, `signature_local.py` |
| Which fixes survived actual OCR? | [Accepted samples](samples.md) | `samples/read.py`, `extra.py`, `seal.py`, `sensitivity.py` |
| Are the gates independent evidence of correctness? | [Gates](gates.md) | `gates/replay.py` and mutation scripts in that appendix |
| Did geometry and lexical placement converge? | [Realism](realism.md) | `realism/replay.txt` lists the scripts and dependencies |

## Source identity

The working tree was based on `403d0ea`. The current files and SHA-256 digests are authoritative for the review. The evidence directory contains a copy of the supplied report and work log, the separate diagnostic scripts and logs, and a checksum manifest. It excludes the newly built per-token pickle caches. The project training and data directories are the sources of truth for those inputs.

* `root/inputs.sha256` records 187 files including the supplied material, resolved configurations, predictions, adapter files, spatial sidecars, trainer sources, relevant generation modules, corpus inputs and archived linguistic records. The score folder separately records evaluation artifacts and Arrow hashes. P124 and B186 final adapter and sidecar bytes match their selected checkpoint files.
* The four training corpora match the hashes in their own configurations. The R37 v2 historical Ext reference file hash begins `6943c41e` and the current file begins `2b6a7f6d`. The archived prediction references and cached target sequences preserve the earlier comparison. See the [score audit](score.md).
* All sweeps use existing logged predictions for F1. The GPU diagnostics are teacher-forced. Neither these diagnostics nor the scorer replay updates the experiment registry. All challenge mutations are local transformations on independent copies.

## Workstation replay

Use the repository root in WSL. Copy the evidence into a temporary directory to keep the archived logs intact. The commands below assume the existing training environment and the same project directory structure. Torch 2.13.0, Transformers 5.15.0, PEFT 0.19.1, PyArrow 25.0.0 and NumPy 2.5.2 were visible for the GPU diagnostics.

```bash
set -eu
umask 077
export W="$HOME/.local/share/documentparsing/checkpoints/r38-flow-v8-phase4-review-20261225"
(cd "$W" && sha256sum --quiet -c SHA256SUMS)
sha256sum --quiet -c "$W/root/inputs.sha256"
export D=$(mktemp -d)
cp -a "$W/." "$D/"
export TR="$HOME/.local/share/venvs/documentparsing-train/bin/python"
export SYN="$HOME/.local/share/venvs/documentparsing-synth/lib/python3.12/site-packages"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD:$PWD/src:$PWD/scripts:$SYN"
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export H=/mnt/c/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0
export S="$H/scratch"
export X=artifacts/flow_v8/stage3_phase4_r35_1488
export A="$X"
export R=artifacts/kie-training/flow-v8-phase4-prescale-gate-1488-fg0
export O=artifacts/kie-training/flow-v8-stage3-prescale-gate-1488-fg0
export B=artifacts/kie-training/r37-option-b-v51-gate-1488-50lc-50b-fg0
export V=artifacts/kie-training/r37-v2-prescale-gate-1500-50lc-50b-fg0
export P="$HOME/.local/share/documentparsing/checkpoints/r38-flow-v8-phase2-review-20261225"
export Q="$D/realism"
bash "$D/score/run.sh"
```

For the spatial classifier, the training environment on its own lacks scikit-learn. The AUC replication additionally used cached scikit-learn 1.9.0. The independent recheck used joblib 1.6.0, threadpoolctl 3.6.0 and narwhals 2.22.1 alongside that version. Set those on the Python path for the classifier scripts. The scratch module `diagnose_phase4_deep_cpu.py` provides the original AUC helper. Other appendices list their own execution order. Run each Python entry point with the training interpreter, with the working directory still at the project root. `pin.py` is the input inventory utility and expects the original attachment in variable A in place of the gate folder. Verification of the saved manifest above does not require rerunning it.

The model and lineage analysis can be repeated independently of the classifier. Keep the two preparation stages and the two GPU sweeps in this order. The GPU chooses the original source-length pairs for all variants. In a one-case intervention only the modified member contributes to the result. Unmodified neighbors preserve batching.

```bash
export Q="$D/root"
"$TR" -B "$Q/prepare.py"
"$TR" -B "$Q/more.py"
"$TR" -B "$Q/split.py"
"$TR" -B "$Q/idtest.py"
"$TR" -B "$Q/lineage.py"
"$TR" -B "$Q/goods.py"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CUDA_VISIBLE_DEVICES=0 "$TR" -B "$Q/replay.py" R124,R186,B186,B124,O124
CUDA_VISIBLE_DEVICES=0 "$TR" -B "$Q/replay.py" R124,B186,R186 lex all boundary sham sign mark tight spaced
"$TR" -B "$Q/effects.py" > "$Q/recomputed.log"
diff -u "$W/root/effects.log" "$Q/recomputed.log"
```

The analysis entry point invokes `stats.py`, `detail.py` and `bygoods.py`. R is Phase 4, B is Option B, O is original V8. The first loss column of the aggregate `effects.log` averages batches in trainer order. The lower-level GPU progress logs weight the last singleton by one in the first running mean. Use the aggregate table for the archived comparison. A second CPU reduction of the saved model outputs reproduced the aggregate exactly. Different accelerators and kernels can change bf16 rounding and near-tied token decisions. The scripts assert agreement with available official losses to 0.000001 on the audited system. Timings are for the diagnostics only.
