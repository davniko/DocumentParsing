# Which errors actually cost composite F1?

[Back to the independent review](../r38-flow-v8-phase2-independent-review-2026-12-25.md) · [Local replay guide](replay.md)

I replayed 360 stored outputs, all 60 validation bills at steps 62 and 124 for original V8, R37 Option B and R37-v2. Each archived prediction digest, reference text by bill, and evaluation order checked out. Production case-insensitive scoring reproduced validity, all three component F1s and the composite within 1e-10. See `src/document_ocr/training/metrics.py` lines 224–381, 444–529, 532–640. The metric gives equal weight to micro F1 for fields, anchored categories and cargo relations. It credits parseable schema-invalid predictions. Invalid JSON gets zero predicted facts, with all references still counted.

The following is exact score accounting in composite percentage points. For each component let D equal predicted plus reference count and T equal true positives. A group's contribution is (2 ΔT − mean(F1) ΔD) / mean(D), using control minus V8 and whole-component means across the two runs. Sum across groups and average the three components. Negative contributions favor V8. Both-invalid rows contribute zero to differences. This does not identify a causal effect of fixing syntax.

|Control and step|Overall gap|Only control parses, only V8 parses (bills)|Net from discordant parseability|Both parse (bills)|Contribution from both parsing|Of which C1–C6|
|---|---:|---:|---:|---:|---:|---:|
|Option B 62|19.296|19, 12|12.135|19|7.161|0.465|
|v2 62|19.771|16, 8|12.514|23|7.257|0.732|
|Option B 124|19.242|16, 1|9.716|36|9.526|1.324|
|v2 124|17.575|21, 4|11.065|33|6.510|1.155|

C1–C6 here cover all service mode, freight payment place, delivery-agent, shipped-on-board date, document type and carrier name facts, including their associated categories. Replacing these scored sets with perfect references on every parseable V8 output, leaving all other decisions and alignments fixed, moves composite from .4499 to .4751 at 62 and .5974 to .6211 at 124. Gains from retraining, including indirect changes and other clerk improvements, can differ substantially.

## Paired diagnosis at step 124

On the 36 bills both V8 and Option B parse, composite is .7670 versus .8954. The deficit remains .1022–.1458 when omitting any one bill. Against v2 on 33 mutually parseable bills the deficit is .1098, ranging .1001–.1205 leaving one out. These selected subsets differ and cannot stand in for all 60.

|Scored facts on the 36 shared bills|References|V8 correct|Option B correct|Contribution to all-60 gap in points|
|---|---:|---:|---:|---:|
|Package quantity tied to placement|77|62|75|1.836|
|Equipment size tied to ID|77|52|71|1.233|
|Goods linked to equipment|77|67|75|1.035|
|Typed party ID tied to owner|83|33|55|0.969|
|Equipment type tied to ID|77|59|71|0.697|
|Document type category|36|28|36|0.613|

All ten lost goods-to-equipment keys are also missing in the predicted equipment inventory. They account for ten of the 15 missing quantity facts. Five more lose quantity or placement alignment with the link present. Among 25 lost size facts, ten lack the ID, seven retain the ID without size and eight have a wrong size. Five of ten lost equipment keys come from one bill. In contrast, the 50 typed party-ID misses span 29 bills. In 43 cases the exact value is absent from every predicted typed ID, in five the same owner/value has a different type, and in two only another owner has that value. Twenty of the 43 occur on outputs without any typed ID. Option B has 17, five and six misses of those three kinds. For V8, 42 of the 43 lost values and nine of ten lost equipment keys occur within one validation OCR region after ASCII alphanumeric normalization. This tests visibility only. Proper attribution still needs an independent check.

The earlier heading diagnosis holds on shared support. V8 versus Option B true positives are 4 versus 15 of 18 for each handover, 0 versus 8 of 9 for payment-place name, 3 versus 13 of 19 delivery-agent names, 16 versus 26 of 28 shipped-on-board dates and 14 versus 24 of 35 carrier names. The previous report's differing denominators come from filtering separately to parseable outputs. Its `scratch/diagnose_s124_root.py` lines 60–93 label dissimilar carrier strings as different entities without establishing signing-agent ownership. The original C1–C6 weaknesses are real, but neither their isolated percentages nor frequency of a phrase measures composite impact.

## Phase 2 stress test of assignments

On accepted Phase 2 rows, I joined the original generated manifest and raw OCR pages and reproduced the canonical target. Holding OCR fixed, I swapped the first eligible pair of unequal, populated assignments on distinct keys in the source target, independently per intervention and document. I reran free-text alignment, the no-marks guard, verbatim and contradiction checks, the evidence gate, schema canonicalization and the leaf audit. Every accepted intervention below changed an actual scored fact in the relevant component.

|Changed association|Arm A accepted / challenged|Arm B accepted / challenged|
|---|---:|---:|
|Quantity across equipment IDs in one goods item|35/35|35/35|
|Seal groups across equipment IDs|60/60|59/59|
|Identifier types across values within shipper or consignee|39/39|40/40|
|Size/type pairs across equipment IDs|5/7|4/5|
|Unchanged accepted originals|160/160|156/156|

The two arms reuse scenarios. Counts are separate, and eligibility differs by intervention. These are deliberately injected failures. They measure detection limits, with no estimate of natural incidence. The size/type search uses matching pages, party checks look for the value and selected owner prefixes, and the leaf audit checks seal text and package counts without the full equipment-to-placement link. See `scratch/run_phase2_benchmark.py` 626–710, `src/document_ocr/synthesis/flow_v8/evidence_gate.py` 516–536 and 619–658, `scripts/run_pillar1_validation_batch.py` 1543–1610. The challenge supports checking complete linked records in subsequent validation.

## Reproduction

Run `bash /tmp/dec25v8new/fields/run.sh` from the repository root with the archived local artifacts and the train virtual environment. The single-threaded replay took 32.35 seconds in total, with peak RSS 101,496 KiB. The private scripts load the three runs under `artifacts/kie-training` and the Phase 2 scratch benchmark, emitting aggregate counts. No model updates, paid inference, corpus edits or external calls. The scores concern the original 1,488-document experiment only. Phase 2 supplies gate evidence. Transfer from the upgraded generator remains unmeasured.
