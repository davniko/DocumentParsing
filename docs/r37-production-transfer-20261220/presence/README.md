# R37 equipment presence on native OCR

**All full classifiers gave identical binary decisions on these exposed panels.** The NEXT corrections gave no measurable advantage over the original control or the older 624 examples. A fixed rule for checksum, reference context and local equipment evidence also separated these panels. The parent decoder still emits identifiers on every real negative. This shows a gap between accessible OCR evidence and what that decoder emits. It does not isolate a cause inside the network or establish a safe production veto.

## Decision and scope

The target is one or more nonempty `containerInformation[].equipmentIdentifier` values on a bill. Presence in the reference equipment array and in goods placements agreed on all scored bills. A prediction concerns the whole bill. It neither proposes IDs nor determines their count, membership or linked cargo.

All 336 unedited bills from each of control, candidate and NEXT entered separate fits. Each has 293 positives and 43 negatives. The existing v3+ 624 training source has 548 and 76. Additional fits combine v3+ with one 336-bill arm at a time. No paired 336-bill arms are pooled together. No new real bill was opened beyond the two previously exposed panels pinned in the experiment plan. All 89 existing synthetic held-out and 149 exposed real bills are score-only. Exact normalized native text overlap with training was zero. This test does not exclude other forms of population dependence.

The primary model uses 23 native OCR counts, each represented by presence and log(1 + count). The 46 features cover generic serials, plausible ISO 6346 U/J/Z codes, checksums, one possible OCR confusion, splits, repeated or distinct IDs, nearby reference captions, equipment, size, cargo, loading and seal wording. Native boxes determine which cells are near each other. Only ordered text, boxes and the page dimensions needed to normalize boxes enter inference. OCR confidence, labels, generation settings, filenames, seed, keys and model output are excluded. The code reuses the repository validator. Lexical rules were debugged on synthetic training examples, including a split reference caption and a combined equipment and seal heading.

Fit is binary logistic regression with C = 1, unpenalized intercept, inverse bill prevalence weights and a 0.5 inclusive cutoff. Scores use identity scaling after the feature transforms and are not calibrated population probabilities. Frozen alternatives test unweighted full features, serial shape features only and document wording only. The detector, weights, threshold and evaluation code were frozen before scoring, including SHA-256 `e2a79cc77cc7314954265bf2a3799d5c0edc70bfcc744468536bca2e4edbd11d` for `frozen.json`. A fresh in-memory fit and rescore reproduced that file and `scores.json` byte for byte.

## Findings

Counts below are false negatives then false positives.

| Decision | Real 129 present, 20 absent | Synthetic 74 present, 15 absent |
|---|---:|---:|
| Always present | 0 / 20 | 0 / 15 |
| Four letters and seven digits | 1 / 1 | 0 / 5 |
| ISO category with checksum | 1 / 0 | 0 / 2 |
| Checksum excluding reference context | 1 / 0 | 0 / 0 |
| Reference-aware rule with OCR and local cues | 0 / 0 | 0 / 0 |
| NEXT shape-only logistic | 4 / 0 | 5 / 1 |
| NEXT document wording logistic | 15 / 2 | 4 / 0 |
| Full logistic, every fit and both weighting choices | 0 / 0 | 0 / 0 |

The fixed reference-aware rule asks for at least one candidate outside a booking, cancellation, reference, seal or related caption. It accepts a valid checksum after at most one listed OCR substitution, or an exact category shape plus nearby size, seal or equipment evidence. The untrained rule uses no fitted weights. It shares domain knowledge with the feature extractor.

NEXT sensitivity was 129/129 and specificity 20/20 on the real panels. This includes 75 singleton and 54 multi-ID bills. The maximum negative score was 0.04561 and the minimum positive 0.57032. NEXT and control differed by a mean absolute 0.00072 on real scores, with zero changed decisions. The simple checksum test missed a singleton whose OCR required one confusable character substitution. The strict category scanner recovered 404 of 405 distinct per-bill reference IDs and found four additional strings on positive bills. A presence decision alone cannot resolve those strings.

All 20 real negatives lacked even a strict category-shaped candidate. Ten mentioned containers or equipment and two had size or seal cues. Thus real specificity here does not test checksum-valid cancelled references. Fourteen of 43 NEXT negatives had checksum-valid references, including four with prior booking and two with cancellation wording. The older v3+ set contained 19 such negatives out of 76. Both held-out synthetic hard negatives with valid references were correctly excluded by the reference-aware rule and the full models. This is a small denominator. The synthetic held panel has no cancelled-container negative with a valid ID. The results are diagnostic, with no new independent test and no selection of cutoffs on the scored bills.

## Parent decoder

Across all 149 real bills the step-65 parent emits a nonempty raw ID on 127/129 positives and 20/20 negatives. Raw means any complete identifier key and string value, including prefixes of malformed JSON. Parsing failed on 12 positives and 3 negatives. On the 17 parseable negatives, 10 had both container and placement IDs, and 7 had only placement IDs. The 20 negatives contained 36 distinct normalized IDs summed per bill. Five negatives had a checksum-valid emitted ID and only one had any emitted value occurring in the concatenated alphanumeric OCR. A substring alone gives no role evidence.

A hypothetical absence veto on both ID paths would suppress all 20 raw false-positive calls with no true-positive suppression on this panel. It would leave the two missing positive calls. The checksum-only veto would also suppress one true-positive bill. These are arithmetic comparisons of observed ID presence. They cannot establish changes in JSON validity, other generated fields or decoded extraction scores. Those need an actual paired decoding test.

## Portable diagnostic

Use `scripts/r37_equipment_presence.py` from the repository root with `src` importable. The module pins the model hash and accepts the raw page dictionaries. Load the model once. The inference path needs the repository ISO validator and standard library only beyond the validator's dependencies.

```python
from pathlib import Path
from scripts.r37_equipment_presence import PresenceModel

model = PresenceModel.load(Path("artifacts/r37-production-20261220/presence/next.json"))
score = model.probability(ordered_native_pages)
present = score >= model.threshold
```

The exported model SHA-256 is `b7be92049421d779b870522fd6b1ac2d3e07b9d17608fb4ca5840bba57d2b94d`. An isolated refit from NEXT alone reproduced all 46 coefficients and the intercept exactly. All 1,870 rows had exact feature, score and decision parity. Removing every field except page size, text and boxes caused zero score changes. In fresh CPU processes over three repeats of the 149 real bills, mean wall time per bill was 2.062 ms portable versus 2.144 ms frozen, p95 7.282 versus 7.348 ms, throughput 485 versus 466 bills/s, process peak RSS 42,820 versus 96,588 KiB. Timings exclude JSON parsing and disk reads. The frozen implementation includes the reference control calculations, so this measures diagnostic implementation cost. The 11 public tests and five local tests passed. Ruff and strict mypy passed for the inference module and public tests.

## Reproduction

Run in the existing train environment from the project root on CPU. The model file is an exact pinned export from the frozen fit. File paths in the experiment plan are local. Fit uses the pinned Python, NumPy and SciPy versions recorded in the aggregate. Timing files vary by machine.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
export PYTHONPATH=.:src:scripts
d=artifacts/r37-production-20261220/presence
python -B "$d/test_detector.py"
python -B "$d/run.py" fit
python -B "$d/run.py" score
python -B "$d/export_next.py"
python -B "$d/verify_next.py"
python -B "$d/baseline_audit.py"
python -B "$d/diagnostics.py"
python -B "$d/runtime.py" frozen
python -B "$d/runtime.py" portable
```

`scores.json` holds every model and both real splits separately and jointly. Hard-case slices overlap. `baseline_audit.json` separates raw key emission and JSON path membership. `diagnostics.json` is a descriptive post-score audit of OCR evidence. `parity.json` verifies the export and gives timings from the interleaved comparison. The two runtime files are the separate-process measurements. No per-bill data, raw content or prediction strings are exported.
