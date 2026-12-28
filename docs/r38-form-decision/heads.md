# Which predictions reach the printer?

28 December 2026 · [All heads and control counts](heads.json) · [Packed overlay labels](sidebar.json) · [Print interventions](ablation.json) · [Distribution test](distribution.md)

## Result

Two different questions matter. Does the model predict a target on labelled examples? If the prediction changes, does anything useful change in the blank? Caption placement matters in both tests. Several very accurate labels have little independent effect on this writer. Sidebar prediction is trained against a target that changes the meaning of its source.

## Sidebar information is lost before the first update

The [compiler](../../src/document_ocr/synthesis/flow_v8/compiler.py#L121) distinguishes left, right, top, bottom and floating overlays using dimensions and position. It also retains orientation. The [collector](../../src/document_ocr/synthesis/flow_v8/compiler.py#L1246) can emit more than one. The [training packer](../../src/document_ocr/synthesis/flow_v8/trainer.py#L508) takes the first margin item, maps right to 2, **everything else to 1 (left)** and keeps its vertical interval. The [sample reconstruction](../../src/document_ocr/synthesis/flow_v8/trainer.py#L1275) interprets positives as a long rotated notice in a side margin. The [painter](../../src/document_ocr/synthesis/flow_v8/renderer.py#L1793) checks for safe placement and identity. Physical safety at the end cannot restore the original semantics.

I loaded the v8.3 and Stage C splits separately, ran the actual packer on CPU in batches of 48, and checked every positive class and saved interval against the overlays. Front counts agree across both versions.

| First item or page state | Training fronts | Validation fronts |
|---|---:|---:|
| No item | 1,276 | 79 |
| Left | 125 | 3 |
| Right | 5 | 0 |
| Top | 46 | 0 |
| Bottom | 11 | 2 |
| Floating | 101 | 10 |
| **Packed as left** | **283** | **15** |
| Side changed to left | 158 / 288 positives | 12 / 15 positives |
| Multiple items on page | 66 | 2 |

The 158 include 50 isolation groups, 45 first items with granted role evidence and 78 wider than tall. Only six of these pages have another left or right item. There are 371 training sidebar items, counting all occurrences. The first-item rule loses 83 before the side conversion. The defect is certain relative to the stored categories. A floating label may reflect a genuine rotated notice slightly inside the page, or a box classified poorly. There is no basis for treating every such record as a horizontal notice or suppressing all of them. A role grant does not certify orientation or exact box.

**Resolution order**

1. Preserve an ordered set with owner, purpose, orientation, location, box, evidence and per-attribute validity. Distinguish an ordinary field that belongs in the partition from marginal printing, a loose stamp and an overprint. Use the existing source images and text angles to adjudicate the ambiguous groups. Reconcile complete inventories with explicit negatives before learning absence.
2. For a model scoped to side notices, select only proven side notices. A top or floating mark does not supply a left class or by itself an absence label. Mask unresolved extra capacity. Test all five positions, both orientations, possible multiple notices and none with a lossless inventory round trip before any refit. Keep the existing safety test and record any relocation or omitted ink.
3. For the other notices first test a conditional stationer using verified marks by edition and available space. Measure prevalence, position, orientation and collision-free survival after printing. Add learned multi-item placement only if these uses have support and the simpler challenger misses them. The 36 altered covers in the removal experiment below establish a visible dependency. They do not measure how many current left margins are wrong.

## Fixed real structures, new draws

[Stage C](../r38-flow-stage-c-2026-12-27.md) supplies 1,564 training fronts with 46,085 leaves and 94 validation fronts with 2,918. I held each validation tree and its packed controls fixed. I loaded every checkpoint strictly and ran [Heun sampling](../../src/document_ocr/synthesis/flow_v8/flow_model.py#L1019) at seeds 333–338, with the same input batch order and 24 steps. I also ran 8 and 72 for v8.3 and Local. None is a new fit. The released network did not train on the new Stage C fit in exactly the same way as the challengers. These are engineering comparisons conditional on *observed* trees. Real position or category supervision used as a scoring target is not a request a generator would know at inference.

| Raw output | Pooled mean leaf IoU at 24 | 8 / 72 steps | Near A4 at 24 | Near Letter at 24 |
|---|---:|---:|---:|---:|
| Source observations | — | — | 87 / 94 | 4 / 94 |
| v8.3 | .2242 | .2255 / .2182 | 146 / 564 | 1 / 564 |
| Direct | .2183 | — | 143 / 564 | 2 / 564 |
| Local | .2389 | .2430 / .2342 | 159 / 564 | 2 / 564 |
| Public then Local | .2359 | — | 92 / 564 | 3 / 564 |

IoU is pooled over leaves and draws, prior to physical correction, relative to the packed tree target. Multiple placements are valid. A small change in placement can erase overlap for a short label. The [bidirectional study](distribution.md) tests the generator as a distribution. These results rule out a simple assertion that longer integration will restore the missing paper mix. Near means width divided by height within .005 of 210/297 or 17/22. These are proportions. Establish units and physical dimensions from page metadata where reliable. Test explicit stock plus a residual for measured nonstandard sheets, cropping and orientation. Supply stock **before** frame, typography and available widths. Reflow and revalidate the whole packet. [Late replacement](../r38-blank-form-audit/reference.md) already showed that physically passing a changed sheet can silently drop words.

### Masked head tests at 24 steps

For each granted token I compared the most frequent label for its role on training to the v8.3 argmax on that validation tree. Unseen roles are excluded from the frequency control only. Kind excludes the unknown index as the runtime does. These measurements precede role overrides, the freight veto, and stochastic layout choices.

| Head | Train grants | Validation grants | Role frequency accuracy | v8.3 accuracy | v8.3 mean recall over observed classes | Predictions varying across six draws |
|---|---:|---:|---:|---:|---:|---:|
| Region kind | 24,532 | 1,267 | .935 | .962 | .881 | 8 |
| Caption placement | 13,658 | 699 | .958 | .972 | .690 | 1 |
| Static content kind | 17,728 | 853 | .999 | .998 | .833 | 0 |

* The placement and static content controls each exclude one example. Both heads have five granted `none` training examples and two granted validation examples. Neither predicts `none` on those validation positions in any draw. Rotated placement, rotated legal print and form code stamp have no positive training grants on these fronts. A non-grant has no class meaning. Repeating a prediction six times does not multiply the effective sample size. Before claiming that optional prompts work, inspect actual empty and shared cells and label presence, ownership, orientation and what is deliberately unprinted.
* Caption height has 1,073 validation targets. Raw mean absolute error is .00248 page height. Clipping to the runtime range .008–.040 changes 2,856 of 6,438 draws and reduces mean absolute error to .00212. This measures a box parameter. [Readability and font size](print.md) require actual ink and OCR.
* The sidebar head scores .855 on the flawed packed classes, with 20 matches on 90 packed left observations and no right-side test. That accuracy is unusable as a goal.
* Cargo divider accuracy is .783 over 43 granted separators × six. The freight score of 1.0 uses **eight drawn separators, zero open**. There are only 19 granted cargo cut positions and six freight cuts. Mean absolute error in relative cut position is .0449 and .1745 respectively. Do not select weights on the latter six. Evaluate relative widths, usable title and row area, rule lengths, and individual column readback. The [table study](../r38-blank-form-audit/tables.md) and [handoff](handoff.md) show independent failures after these heads. A correct count or visible line is insufficient.

## Controlled changes at the printing boundary

I replayed 550 cover instances with the same packet, seed, options, facts and edition. Each baseline unfilled cover equalled its stored specification. The 450 earlier draws share 150 requests across three arms. The other 100 are the Current panel. I applied **one change at a time** to the existing rendering inputs, with validation enabled. No variant in this table threw a render exception. These are sensitivity tests, including deliberately unrealistic perturbations, confined to the front.

| Intervention | Region changes | Pages where the blank changed | Pages with changed wording |
|---|---:|---:|---:|
| Map every nonempty static kind to caption only | 3,262 | 0 | 0 |
| Replace ordinary caption region kind with reference box, excluding freight charges | 6,768 | 0 | 0 |
| All nonempty placements above | 3,286 | 361 | 187 |
| Enable missing ordinary caption gates | 2 | 2 | 2 |
| Set normalized caption height to .008 | 15,262 | 150 | 1 |
| Set normalized caption height to .040 | 15,262 | 237 | 2 |
| Remove cover overlays | No partition fields edited | 36 | 36 |

The [ordinary painter](../../src/document_ocr/synthesis/flow_v8/clerk.py#L5261) gates a caption on text, nonempty static kind and placement. Its [placement branch](../../src/document_ocr/synthesis/flow_v8/clerk.py#L5291) also considers role, aspect, centering and randomness. Changed wording can arise through fit and shared random state. This isolates effects of inputs to this writer. It cannot rule out representation benefits during training, effects on the adapter or other writers, or interactions on new support. Keep the useful geometry control. Spend annotation effort on whether and how to print, precise field purpose and difficult table decisions before adding more examples of an already deterministic role-to-kind mapping.

Local reproduction uses `read.py`, `heads.py`, `side.py`, `ablate.py` in the private `r38-form-decision` checkpoint directory. Weight identifiers and source pins are in the [run receipt](receipt.json). The 564 GPU samples at 24 steps took 5.87 s for v8.3 and 5.35 s for Local in this pass, with cumulative peak live allocation about 251 MiB for v8.3. Single calls including transfers and differing warm-up are unsuitable for speed ranking. No serving path has changed.
