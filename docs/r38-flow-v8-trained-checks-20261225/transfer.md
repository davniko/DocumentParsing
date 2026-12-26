# What the extraction experiment can establish

[Back to the trained V8 review](../r38-flow-v8-trained-system-review-2026-12-25.md). [Local replay materials](replay.md).

## Controls

The active V8 run uses `bill_of_lading_extraction_r35_reduced_direct`, T5Gemma2, spatial input features, EVA LoRA, six epochs, 186 optimizer steps, 48 examples per step, learning rate .0001, one-beam greedy validation with case-insensitive structured scoring and generation maximum 3,600. The three checkpoints are 62, 124 and 186. Best-model selection uses validation extraction composite F1. The configuration requests final validation and extension predictions. Its measured task is the project's native R35 reduced-direct task. The master plan also asks for the frozen common-task comparison with R34v2. That requires an explicit common projection and comparably trained checkpoints.

A recursive diff of resolved configs against R37 Option B shows only the training split, run, logging identifiers/tags and adapter name differ. R37 v2 also differs on the extension file. This is a comparable **recipe**. In the actual EVA logs V8 used 256 distinct documents, 257 passes and 131,543 first encoder-module activation rows. Option B used 215, 216 and 110,592. Both report no input truncation. EVA adapts to the data. Equal optimizer steps also expose very different total input tokens per epoch, 1,961,717 versus 3,325,819. The V8 targets are slightly longer in aggregate, 1,236,748 versus 1,209,199. Any change in end performance includes the whole sample distribution and its effect on initialization.

## Independent benchmark reconstruction

I rescored archived `evaluations/step-*/…/predictions.jsonl` on all 60 validation documents and `predictions/test.jsonl` on all 89 extension documents by document ID with the current task and `training/metrics.py::structured_metrics`. Each composite is the arithmetic mean of micro field-value, cargo-relation and category-value F1. Scores are in that component order.

| Real split | R37 v2 components | Composite | R37 Option B components | Composite | Option B minus v2, paired 95% resampling range |
|---|---|---:|---|---:|---:|
| Validation 62 | .5943 / .7228 / .6259 | .6476 | .6022 / .7172 / .6093 | .6429 | −.121 to +.112 |
| Validation 124 | .7517 / .8113 / .7564 | .7731 | .7654 / .8469 / .7572 | .7898 | −.101 to +.134 |
| Validation 186 | .8094 / .8869 / .8109 | .8357 | .7839 / .8131 / .7809 | .7926 | −.129 to +.030 |
| Extension, selected | .7293 / .8330 / .7441 | .7688 | .7857 / .8634 / .7677 | .8056 | −.041 to +.113 |

The original v2 extension file hash begins 6943c41e. Today's begins 2b6a7f6d. The older prediction references differ from the current ones on four bills, including three party changes and one involving both goods and equipment. V2 extension token IDs, page IDs, roles and spatial features reproduced exactly for **89/89** using current input records. I rescored the existing generated strings against today's labels. V2 goes from .769287 to .768817. The Option B references and all historical validation references match. There was no re-decoding.

For each historical comparison I saved the exact intersections and denominators from the per-document assessments. I verified the reaggregated components reproduce the scorer and drew 10,000 paired document bootstraps with replacement, seed 20261225, recomputing the three micro ratios each time. The table shows the 2.5th and 97.5th percentiles. These ranges condition on the trained checkpoints, treat documents as independent, and cannot capture family clustering, selection or variation between training seeds. They illustrate the instability of rankings. They do not prove equivalence.

The ordering on broad realism statistics also fails to predict the ordering of individual extraction gains consistently. For a limited retrospective check, I took the best available R37 validation step 186 and extension output, pooled the 149 IDs and calculated per-bill field F1. Spearman correlation of each bill's nearest training-example similarity in **cover geometry** with its field F1 was .222 for v2 and .247 for Option B. Across the same bills, the correlation between the change in that similarity and the change in F1 was **.047**. For whole-document geometry the respective values were .063, .086 and −.076. For reading order they were −.020, .026 and −.142. These are exploratory associations with substantial confounding, from two closely related old models. They give a concrete reason to resist predicting a numerical V8 F1 from the realism screen.

## An exact test of the service-mode defect

I used the deterministic cover, rider, legal page and shipment fixture from `tests/synthesis/test_flow_v8_stage3.py` with seed 303. I varied only the top-level service-mode object, copying one three-field example for each load mode in the actual dataset. These diagnostic substitutions isolate the writer. They are not a claim that every hypothetical shipping arrangement would fit that same shipment commercially.

1. With the mode absent, I saved the complete filled vector document as reference.
2. With each of FULL_CONTAINER_LOAD, LESS_THAN_CONTAINER_LOAD, BREAKBULK, LCL_TO_FCL and FCL_TO_LCL plus its handover pair at the correct path, **all five filled documents were exactly equal to the reference**. Geometry validation and the conservation report passed every time.
3. Placing the same object additionally in the path mistakenly read by the clerk changed all five vector documents. This is an in-memory diagnostic of the path, never a proposed schema change. As a sensitivity control, changing the number of originals from one to three changed this fixture.

The sampler and the writer disagree over where the value lives. [The field audit](evidence.md) checks that same mismatch across all 1,638 generated manifest rows and quantifies the missing evidence on the 1,488 retained bills. In actual packets, upstream layout choices or correlated shipment facts may give indirect clues. The intervention isolates the explicit writing path.

### How much would missing this answer matter to the score?

Use each real target as an otherwise perfect generated answer. Delete or replace one field, then run the real task scorer. Separately repeat on the fixed Option B predictions. Native labels include 95 service leaves on 50/60 validation bills and 127 on 61/89 extension bills.

| Output intervention | Validation composite | Extension composite |
|---|---:|---:|
| All reference answers | 1.00000 | 1.00000 |
| Remove load mode only | .99840 | .99881 |
| Remove handover pair only | .99699 | .99749 |
| Remove entire service mode | .99536 | .99627 |
| Set all to FCL, container yard to container yard | .99339 | .99324 |
| Remove originals count only | .99743 | .99807 |
| Fixed Option B output | .79260 | .80559 |
| Delete its service mode | .78834 | .80234 |
| Substitute reference service mode | .79377 | .80672 |

Removing the service object changes field F1 to .98608 and .98882 on otherwise perfect answers. Relation and category F1 stay at one. Thus a systematic defect can remain almost invisible to the headline metric. The direct effect of these particular edits is small. Possible training effects on other fields or copying behavior remain unmeasured.

## How to read the pending results

Compare checkpoints on the same IDs and use the extension after model selection. Show all three components, JSON and schema validity, output truncations, named-field support and paired gains/losses. Keep the low-similarity subset identified before this work. Separate long bills, row counts, first equipment evidence on later pages, nonstandard units, service modes and indirectly owned identifiers. Report sample sizes since many are rare. The observed performance of this exact combination of generation and writing is useful even if low. One run cannot identify the efficacy of the layout model in isolation. Real UAE generalization remains a separate question, given the predominantly Egyptian real evaluation traffic.
