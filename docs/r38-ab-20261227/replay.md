# Stage A and B · Reproduction and safeguards

## Artifacts

From the repository root, the durable B artifact is `artifacts/flow_v8/dataset_r38_stage_b`. It has a manifest and two JSONL files, approximately 92 MiB in total. The [training and validation table](counts.json) has the full partition hashes. The manifest SHA-256 begins `44adb7d14b8a`. The pinned **directory** receipt including metadata begins `8e0c257b0bf1`. The earlier train and validation hashes begin `c35852c8eef9` and `2b0a6d79e349`.

The private campaign in `artifacts/flow_v8/r38_stage_ab_20261227` holds the [gallery](../../artifacts/flow_v8/r38_stage_ab_20261227/index.html), the verified selector index `reference.npz`, the issuer registry `combined.sqlite3` and copies of both final [first](../../artifacts/flow_v8/r38_stage_ab_20261227/replay-disposition_trace.jsonl) and [second](../../artifacts/flow_v8/r38_stage_ab_20261227/shipped2-disposition_trace.jsonl) decision logs and statistics. The index is derived from training material. Keep it private. Its SHA-256 starts `ab1ae264a17a`. The current [selector](../../src/document_ocr/synthesis/flow_v8/stationery_selector.py) verifies the artifact and bank. Rebuild guidance is in the [family appendix](family.md).

The diagnostic checkpoint is `~/.local/share/documentparsing/checkpoints/r38-ab-20261227`. Each implementation appendix corresponds to a private folder. The source snapshots `base`, `A`, `final` and `final2` distinguish entry, the intermediate print experiment, initial combined and final freight replay. The captured CLI writes an additional per-packet pickle before rasterization. No pickles are needed in the production generator. Do not load untrusted pickles. The terminal runs used the final packet logic. Subsequent source edits to aggregate validation NLL and format source do not change generation or raster contents.

| Role | Raw private directory | Scored directory |
|---|---|---|
| Entry first | `before` | `scorebefore` |
| Entry second | `control2` with archived renders from `r38-stationery-fixes-20261227/regression` | `scorecontrol2` |
| Intermediate print | `a1` | `scorea1` |
| Combined initial | `combined`, `combined2` | `scorecombined`, `scorecombined2` |
| Final | `replay`, `shipped2` | `scorecombined` with identical image hashes, `shipped2` |

Each scored directory has a training JSONL filtered at Gate-0. These are development diagnostics. Do not concatenate them for training. The [checks](checks.json) record the score and source directories, hashes, unchanged admissions and adversarial tallies. The first combined arm was fully regenerated for a final equality check. The second needed two new OCR reads after the last repair. OCR reuse matched all other 329 page hashes. The final two accepted populations were each run through the challenge harness twice, with matching JSON.

## Running the corrected arms

Use the repository's training environment with source imports for compilation and generation, and its pinned Paddle environment for OCR. Keep the existing paths intact. To verify the compile independently, pick a **new empty** output location. The [compiler](../../scripts/compile_flow_v8_stage_b.py) refuses a populated directory.

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/scripts"
python scripts/compile_flow_v8_stage_b.py --output-dir "$new_compilation"
```

To reproduce both combined arms on this machine, select a new campaign directory and a fresh registry. The exact initial campaign order was 1743001 followed by 990001. The registry binds an issuer and prevents selection drift on repeats. Running either batch alone from a new registry is a different experiment. Use the existing training dataset path for the checked build.

```bash
set -eu
umask 077
export PYTHONPATH="$PWD:$PWD/src:$PWD/scripts"
train_python="$HOME/.local/share/venvs/documentparsing-train/bin/python"
paddle_python="environments/paddle-ocr/.venv/bin/python"
tool=scripts/build_flow_v8_stage3_dataset.py
root=artifacts/flow_v8
train_path="$PYTHONPATH:$HOME/.local/share/venvs/documentparsing-synth/lib/python3.12/site-packages"
campaign=$(mktemp -d)
printf '%s\n' "$campaign"
for seed in 1743001 990001
do
    run="$campaign/$seed"
    PYTHONPATH="$train_path" "$train_python" "$tool" --phase generate --out-dir "$run" \
      --topo-ckpt "$root/stage1_topo_lm_v8_3/best_topo_lm.pt" \
      --flow-ckpt "$root/stage2_flow_dit_v8_3/best_flow_full_multipage.pt" \
      --compiled-dataset-dir "$root/dataset_r38_stage_b" \
      --stationery-bank "$root/layer1c_stationery_bank_v2/revised.jsonl" \
      --stationery-evidence "$root/r38_stage_ab_20261227/reference.npz" \
      --stationery-registry "$campaign/issuers.sqlite3" --measured-print \
      --base-seed "$seed" --n-raw 150 --mode-a-ratio 0.85 --flow-steps 24 \
      --linguistics-model none --save-blank-dir "$run/blank_png" \
      --gallery-limit 0 --raster-workers 5
    "$paddle_python" "$tool" --phase ocr-only --out-dir "$run" --ocr-workers 2 --device gpu:0
    PYTHONPATH="$train_path" "$train_python" "$tool" --phase gate0 --out-dir "$run" --target-clean 150
    PYTHONPATH="$train_path" "$train_python" scripts/audit_flow_v8_evidence.py "$run" > "$run/challenges.json"
done
```

The checked train interpreter used the existing synthesis site packages on its import path. If these are installed separately, scope that addition to training commands. Paddle needs its own environment. The build tool requires all three custom model and dataset paths together. `--bundle-version v8.3` pins the old data. It does not activate B. Omitting both selector arguments keeps the issuer assignment. Omitting `--measured-print` keeps regular type. A deliberate raw control cannot activate those options. A valid clean output after this command does not replenish failed requests.

## Verification and cost

* The same sampler weights and topology and Flow binaries were used for every combined batch. The respective weight SHA-256 prefixes are `facd32093902` and `547dfc4549ac`. The bank prefix is `30800c48464e`. The selection logs cover rejected cover candidates. The planned table receipt is captured before Clerk fitting for the cover and planned riders. It excludes later overflow pages. The final delivered titles and physical adjustments are reported separately.
* Private analysis used `proof.py`, `parity/probe.py`, `val.py`, `val2.py`, `bench.py` and `gpu.py` on the training path. `trace.py`, `join.py`, `legible.py`, `physical.py`, `analysis.py` and `cross.py` cover selection, print and OCR. The existing encoder replay lives in `r38-stationery-fixes-20261227/extract.py` and `results.py`. `receipt.py` compared final manifests with every raw OCR digest and checked all 30 gallery images. The date directories are relative to the private checkpoint parent.
* [Compilation timings](compiler.md), [training-path resource costs](training.md), [Flow timings](parity.md), [composition](topo.md), [printing](paper.md), [selection](family.md) and [table costs](tables.md) isolate individual components. Complete generation with five raster workers including blank fronts took 157.62 and 187.26 seconds in the controls, 134.14 and 122.65 seconds in the final repeats. Their reported peak process RSS in KiB was 1,514,396 and 1,525,996 versus 1,534,992 and 1,551,800. First integrated attempts during concurrent GPU work took 182.93 and 187.83 seconds. These host-load and registry differences preclude attributing the wall-clock delta to the code alone. No complete OCR throughput comparison is claimed.
* The final regression run passed **827 tests** in 88.67 seconds, 90.40 seconds process wall time, 1,051,896 KiB peak RSS. The suite included both Flow v8 test locations, R35 linguistics and schema, R37 phrase banks, loads, plausibility, freight, service, acceptance, party language, disclosure, seals, audit fixes, quality, R38 baseline validation and large-carrier profiles. Targeted tests are subsets or independent experiments and should not be summed. Ruff lint passed on 32 scoped files. Formatting-only differences inherited in Clerk and renderer remain outside the changed blocks. The last range-formatting pass on shared files preserved their parsed syntax trees.
* Intervention decisions were made using these development panels. They are unsuitable as independent release tests. The earlier donor dataset, real source labels, validation targets, separate Clerk project and both frozen checkpoint files were left intact.
