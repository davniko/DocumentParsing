# Private release and validation record

## One authoritative training file

The private directory for this experiment is `/home/davidn/.local/share/documentparsing/checkpoints/r38-baseline-build-20261226`. Only its `release` subdirectory contains the final dataset. It uses `donors/all13` and `placement/final13`. The similarly named direct-only, intermediate, control, temporary and candidate directories support the audit. They are **not additional training files**. Older configurations under diagnostics may refer to a superseded path. Always start with the following recorded digests.

| Relative to release | SHA-256 |
|---|---|
| `manifest.json` | `336ae5bccad71c6c8b89fb7fe4ee5fb2c5966d8914dbc19c3a7db235e9824403` |
| `train.jsonl` | `69eba9298005ebc8440918da97d633961abeab98ad15fd3a292b5b701d525bb4` |
| `lineage.jsonl` | `f0c9b8c6d41369f5b8bd0aa9be9a0228667fa6ef159dad974e51bf898ec2a3d0` |
| `audit/receipts.jsonl` | `20969d96b290116e40c74331d52694db96ece4c42f712bc785d3f57924f8e827` |
| `audit/summary.json` | `6ebdb39722044c3f4964b8115359667f20edfd584bf489eee6a3400025e51265` |
| `audit/training.yaml` | `a564a7ed2a7583d846ab6a5cf2bc3e2885d751d31be3271917eee829d9efca52` |

The manifest binds seven input receipts, including the 53 and 200 registers, reviewed direct inputs, native decisions, layout, fitted weights and sensitivity register. The native and layout receipts bind all their component files. `lineage.jsonl` contains the content key, source, shipment group, layout branch and row digest. The trainer reads only the document ID, source document ID, joined raw text and digest, pages and current answer. Review transcripts and donor evidence stay separate. Native and moved instances of one shipment cannot occupy two training slots.

The WSL directory is accessible in Windows Explorer at

```text
\\wsl.localhost\Ubuntu\home\davidn\.local\share\documentparsing\checkpoints\r38-baseline-build-20261226\release
```

Keep the files private. The data includes retained corporate contact strings, identifiers and business text. Historical anonymization and OCR editing do not authorize public release. The confidential source ledger contains considerably more information than the training file. No such input data or API credential belongs in the source repository.

## Verification and rebuild

From the repository root in WSL, with the local project environments available, the following commands validate the exact release without training.

```bash
set -euo pipefail
umask 077
export W="$HOME/.local/share/documentparsing/checkpoints/r38-baseline-build-20261226"
export K="$HOME/.local/share/documentparsing/checkpoints/r38-donor-refresh-20261226"
export TR="$HOME/.local/share/venvs/documentparsing-train/bin/python"
export SYN="$HOME/.local/share/venvs/documentparsing-synth/lib/python3.12/site-packages"
export PYTHONPATH="$PWD:$PWD/src:$PWD/scripts:$SYN"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$TR" "$W/analysis/verify_release.py"
"$HOME/.local/share/venvs/documentparsing-train/bin/document-kie-train" \
  inspect-dataset --config "$W/release/audit/training.yaml" --project-root "$PWD"
```

To reassemble into a **new** private path from the frozen source ledgers, select an unused output path. The path must not already exist. Use the reviewed originals of the donor and layout manifests. Recomputed timing and code provenance can change a manifest even when the data is identical. A reviewer must establish equivalence before repinning another build. The bound training config uses the absolute training path. Moving it requires an explicitly updated training path and another inspection.

```bash
"$TR" -m scripts.r38_baseline.build \
  --registers "$K/root" --direct "$W/root/direct" \
  --donors "$W/donors/all13" --layout "$W/placement/final13" \
  --ancestry "$W/ancestry" --output "$OUT"
cmp "$OUT/train.jsonl" "$W/release/train.jsonl"
cmp "$OUT/lineage.jsonl" "$W/release/lineage.jsonl"
cmp "$OUT/audit/receipts.jsonl" "$W/release/audit/receipts.jsonl"
```

The [native instructions](recovery.md), [placement record](placement.md), [geometry lineage](ancestry.md) and [direct verification](direct.md) describe the expensive upstream operations. They are unnecessary for loading this dataset. New direct API calls are unnecessary for replay. The actual model run has been deliberately deferred. Its schedule, assumptions and post-run analysis are specified in the [comparison contract](experiment.md).

## Integrity and performance

* The [assembler](../../scripts/r38_baseline/build.py) rebuilds the direct rows, verifies both donor and placement evidence, verifies lineage and canonical hashes, deals separately with direct, native and placed examples, and uses a deterministic hash permutation independent of target values. It writes the completed manifest last. It refuses to invent a missing training bill number. Two Ext references legitimately omit one, so the remaining identity, group, booking and equipment checks still run for them.
* Final preflight admitted all 1,488. There were no source cuts, target skips, generation-length warnings, duplicate tokenized observations, or duplicate normalized training bill numbers. All 1,488 bill numbers and 3,336 equipment identifiers were unique. The 883 supplied booking numbers were unique. Some seal values and agency contacts recur. The normalized identity check against the two evaluation sets found no shared bill, booking, equipment, seal or typed party ID. Mark text and agency contacts do recur. See the [agency check](pair.md), [historical privacy review](reader.md) and [form overlap](population.md).
* All 1,586 qualified candidates were independently checked before assembly. Recomputing the gates on the reserve and native records took 28.20 s without diagnostic drift. Final assembly, spatial preflight, scorer checks and split inspection took 61.37 s after setup, 69.37 s end to end and 1,350,216 KiB peak RSS. A second independent assembly took 57.95 s end to end and 1,351,732 KiB peak RSS. The training file, row lineage and preflight receipts reproduced byte for byte. The first complete candidate took 60.36 s internally, 67.45 s end to end and 1,350,348 KiB peak. This is a different mix with more equipment and stronger receipt verification. No per-step work was added to KIE training.
* The production CLI independently loaded 1,488 training, 60 validation and 89 external records from the final configuration in 1.76 s within the command. The corresponding historical C control took 3.70 s. These single readings under different cache conditions confirm successful loading. They cannot establish a performance improvement. The [full pipeline replay](transport.md) includes actual cache and batch checks.
* The preflight scorer counted 85,189 field, 15,351 category and 6,354 cargo facts. These three scoring views overlap. The 82 cargo-free rows scored two-thirds when compared with themselves because of the empty relation denominator. The other 1,406 scored one. This is a property of that diagnostic and has no implication for trained accuracy.
* The input feature comparison reproduced byte-identical aggregate results before and after the final answer-only corrections. It also checked the actual spatial digest of every row. The [measurements](observations.md) make a narrower statement than a general judgment of realism.

## Regression controls

The final combined CPU test ran all `tests/test_r38_baseline*.py`, `tests/test_r30_paddle_certification.py`, `tests/test_paddle_template_catalog.py`, `tests/test_r30_paddle_render.py`, `tests/test_paddle_package_modes.py`, `tests/test_paddle_unit_mass_groups.py` and `tests/synthesis/test_flow_v8_stage3.py`. **358 passed** in 55.37 seconds, 57.15 seconds including setup, with 912,240 KiB peak RSS. Ruff check and formatting passed on all 33 new baseline source and test modules. This was the relevant test selection only.

The combined run initially caught two problems. A negative fixture for single-unit packaging needed an explicit page inventory once the numeric precision check started reading physical pages. The [V8 late totals fixture](../../tests/synthesis/test_flow_v8_stage3.py) also assigned 24,500 kg to the entire bill but left 16,594 kg in its one-container render options at seed 6311. The clerk selected the row-only presentation. The original, isolated and current evidence readers each rejected exactly that one of 24 examples. Setting the row to 24,500 kg in a private counterfactual made all 24 pass. The permanent fixture preserves the sampled total whenever a per-container ledger is present, asserts equality of units and totals, then supplies a smaller net figure. The other fixtures still exercise the fixed total. We did not suppress the evidence error or change the V8 generator under this workstream. Production callers still need to keep rendering options synchronized with edited facts.

This is a release against a defined set of checks. It is not a guarantee of error-free labels. The remaining limitations include low exposure to rare cases, inherited office text, source-family concentration, uncertainty in historical annotations and possible blind spots shared by the readers. The tests establish identity, consistency and specific adversarial protections. They cannot establish final extractor quality.
