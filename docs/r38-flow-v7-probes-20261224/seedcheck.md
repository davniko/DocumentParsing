# Run 6 donor-free seed correction • 2026-12-24

[Return to the layout experiments](../r38-flow-v7-supervision-and-layout-experiments-2026-12-24.md) · [Original audit](../r38-flow-v7-post-training-second-audit-2026-12-24.md)

The archived Gate 1B run uses base seed 7506, suite seed **7537**, Gaussian seeds 7606 and 7638, CUDA batches of 32 then 8 and 40 steps (evaluate.py lines 609–655). The previous suite with seed 7532 was a separate run. exact.py reproduces every gate1b field of eval_best_sample/eval_report.json and verifies the 24 unaffected outputs are identical for the paired comparison. All probes use the local Run 6 epoch-300 best_sample.pt checkpoint, pinned V2 release and original group split. No training or data changes.

## Corrected prompt counts

The 30 covers have 639 active token tuples (role, family, kind and multiplicity). 81 lack kind. 62 on 22 covers are unseen on training covers, 60 on 21 covers unseen throughout training. One entire cover tuple multiset matched training, with or without page controls. 16 lack both the header and canvas kinds, and one additional cover lacks only canvas kind. None of the four sampled legal prompts have a cargo canvas.

All 740 active cargo headers and 749 active cargo canvases in training have precisely their respective kind. blueprint.py lines 330–339 add missing required roles with kind unset. The counterfactual supplies the corresponding kind to the two missing slots on each of the 16 affected covers. The other cover lacking just one kind stays unchanged to preserve the original intervention definition. Only 32 scalar inputs changed across the entire suite.

## Exact paired CUDA results

| Metric on the same 16 covers | Original | Both kinds supplied |
|---|---:|---:|
| Heading and body collide | 14 | 1 |
| Mean absolute vertical gap, fraction of page | .14969 | .01657 |
| Mean summed absolute left and right edge differences | .12154 | .02202 |
| Mean body width, fraction of page | .69196 | .88008 |
| Heading bottom within .005 of body top | 0 | 2 |
| Overlap pairs involving either cargo region | 56 | 25 |
| Other overlaps | 151 | 157 |
| All overlaps | 207 | 182 |
| Valid | 0 | 0 |

All 14 initial collisions were removed, one new collision appeared. All 16 vertical gaps shrank. Total overlaps decreased on 10 pages, increased on 3, tied on 3. Across all 30 covers the total decreased from 376 to 351 with zero valid in either arm. Across all 40 prompts total overlaps went from 436 to 411 (mean 10.900 to 10.275), with one valid legal page and three out-of-bounds pages in each arm. Collision uses intersection over smaller area above .005 (model.py lines 1270–1313). Absolute gap measures proximity even for overlapping boxes. There is no paired reference geometry in this arm.

## Separate original CPU protocol with corrected blueprint seed

Three noise draws (7601, 7701, 7801) of the same 16 prompts give 44/48 to 3/48 heading-body collisions, gap .1560 to .01947, width .6814 to .8700, cargo-related overlaps 151 to 71, total 594 to 540, zero valid. These are repeated draws. The original 25-only validation CPU comparison stays unchanged. Its batch composition and seed are independent of the suite.

## Additional controlled checks

On the exact same 16 covers, a heading-kind-only change produced zero heading-body collisions but left mean gap .11638 and edge difference .18299. Canvas kind alone produced 12 collisions, width .87473 and gap .22560. Neither reproduced the alignment obtained by supplying both kinds. A collision count can improve by separating cooperating fields too far apart.

On the 25 validation covers with unique, typed, fully boxed header and canvas, preserve the original 127-page Gate 1A division into CUDA batches and original noise seeds 7506 + offset. Withhold both kinds for these 25 only. In the direction withheld → original, heading-body collisions went 23 to 3, absolute gap .12196 to .02132, canvas IoU .18355 to .45742, heading IoU .00676 to .13687 and mean overlaps 27.48 to 23.36. All 25 remained invalid in both arms. Unchanged rows had identical outputs. This confirms a specific conditioning problem and the limits of this intervention for whole-page construction.

## Reproduction from repository root

```bash
umask 077
export D=/tmp/r38deep/seedcheck TMPDIR=/tmp/r38deep/seedcheck
export PYTHONPATH=$PWD:$PWD/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P=$HOME/.local/share/venvs/documentparsing-train/bin/python
CUDA_VISIBLE_DEVICES='' "$P" -Bu "$D/prompts.py"
CUDA_VISIBLE_DEVICES='' "$P" -Bu "$D/intervene.py"
CUDA_VISIBLE_DEVICES=0 "$P" -Bu "$D/factorial.py"
```

The last script runs exact.py as well. Outputs are aggregate-only JSON. The original seed-7532 scripts remain unchanged in their separate directory.
