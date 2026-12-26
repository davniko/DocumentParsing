# Local replay and provenance

[Back to the trained V8 review](../r38-flow-v8-trained-system-review-2026-12-25.md)

The audit used the local checkout on 25 December 2026. HEAD was `403d0ea`. New files and working changes mean the commit alone cannot identify the implementation. Source snapshots, hashes, small scripts, logs and intermediate arrays are preserved locally under `~/.local/share/documentparsing/checkpoints/r38-flow-v8-trained-review-20261225` in WSL. This is a private audit archive. It contains document-derived material. Keep it separate from the repository. Workspace files such as model weights, source OCR, the R38 evidence store and Arrow caches are read in place. The archive is not a self-contained training distribution. Scripts were diagnostic probes, with assertions specific to these snapshots.

The external sources were in `C:\Users\David\.gemini\antigravity\brain\57a01362-72e2-4a5c-9010-f553fe9b17a0`. In particular I used `flow_v8_master_implementation_plan.md`, `flow_v8_stage1_stage2_report.md`, `flow_v8_capability_and_clerk_audit.md` and the corresponding scripts and JSON in `scratch`. The external documents give claims and experimental intent. The repository code, archived outputs, independent replays and controlled changes provide different levels of evidence.

## Replay

From the repository root in WSL, verify the read-only receipts. The appendices refer to the original scratch directory. Restore a scratch copy only into a fresh path. If the original is still present use it directly, keeping the audit archive unchanged. Some scripts refer to the literal scratch path.

```bash
set -euo pipefail
umask 077
V="$HOME/.local/share/documentparsing/checkpoints/r38-flow-v8-trained-review-20261225"
(cd "$V" && sha256sum -c SHA256SUMS)
sha256sum -c "$V/receipts.sha256"
if [ ! -e /tmp/dec25v8 ]; then
  mkdir -m 700 /tmp/dec25v8
  cp -a "$V"/{dataset,geometry,topology,evaluation,evidence,renderer,packets,tables,root} /tmp/dec25v8/
fi
export R=artifacts/kie-training/flow-v8-stage3-prescale-gate-1488-fg0
export B=artifacts/kie-training/r37-option-b-v51-gate-1488-50lc-50b-fg0
export G=artifacts/flow_v8/stage3_r35_1488
export Q=/tmp/dec25v8/root
export TR=$HOME/.local/share/venvs/documentparsing-train/bin/python
export SYN=$HOME/.local/share/venvs/documentparsing-synth/lib/python3.12/site-packages
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$PWD:$PWD/src:$PWD/scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
for f in view compare ablate chk testaudit link service; do
  "$TR" -Bu "$Q/$f.py" > "$Q/$f.replay.log"
done
for f in counter auc bytype; do
  PYTHONPATH=$PYTHONPATH:$SYN "$TR" -Bu "$Q/$f.py" > "$Q/$f.replay.log"
done
export Z="$(mktemp -d)"
"$TR" -Bu "$Q/chart.py"
PYTHONPATH=$PYTHONPATH:$SYN "$TR" -B -m pytest -p no:cacheprovider -q \
  tests/test_vector_pdf_renderer.py tests/test_flow_v7_v2.py tests/test_flow_v7_freight.py \
  tests/synthesis/test_flow_v8_stage{0,1,2,3}.py
```

- `view.py` verifies input arrays. The run took 130.91 seconds with 1,290,432 KiB peak RSS. `compare.py` and `ablate.py` produce the balanced neighborhoods and single-view measurements. `auc.py`, `bytype.py` and `chart.py` produce the AUC, text matches and figure.
- `testaudit.py` compares the historical prediction references. Its same-path comparison reopens the current extension file. The independent evidence for historical inputs comes from `chk.py`, which uses the original v2 cache. `link.py` scores the fixed outputs including paired resampling. `service.py` does field interventions on reference or saved predictions. `counter.py` uses current writer code.
- **91 passed** in 24.94 seconds, peak RSS 1,193,880 KiB for the combined run. The four V8 test modules alone also passed 16/16 in 11.88 seconds. Timings are local diagnostic costs under background load. No production performance change was attempted.
- Other appendices give their own replay steps. The gallery probes regenerate their working images locally. The repository report contains aggregate findings. No paid readers, cloud training, new generator fitting, full OCR reruns or changes to the running job were needed.

The saved Stage 3 manifest predates the training JSONL. The local clerk and builder source timestamps are later than both files. This is why the report separates outcomes in the immutable training file, current-code reproductions and diagnostic counterexamples. A new generation with the same seed may differ under other device and batch settings.
