# V8 Stages 1–2 evaluation check, 25 December

[Back to the trained V8 review](../r38-flow-v8-trained-system-review-2026-12-25.md). Replay paths use the [local audit archive](replay.md).

## Reproduction and limits

The workspace inputs are `artifacts/flow_v8/{stage1_topo_lm,stage2_flow_dit}` including the two gate reports and three best checkpoints, and the compiled V8 splits from `artifacts/flow_v8/dataset_r38_v8`. The external inputs are `flow_v8_master_implementation_plan.md`, `flow_v8_stage1_stage2_report.md`, and `scratch/{diag_stage2_auc.py,audit_flow_v8_capabilities.py,flow_v8_capability_audit.json}` in the same brain directory. Short module names refer to `src/document_ocr/synthesis/flow_v8/`. Reproduce the independent numerical checks from repository root with these private scripts.

```bash
umask 077
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONPATH=$PWD:$PWD/src
D=/tmp/dec25v8/evaluation
for f in fresh auc heads strata; do
  ~/.local/share/venvs/documentparsing-train/bin/python -Bu "$D/$f.py" > "$D/$f.log" || exit 1
done
```

This checks the archived training histories, present checkpoints and current source. Original runs are identified separately. No model was trained, no GPU or API was used, and no document content is included. Original CUDA diagnostics, original OCR and the 3-seed neural benchmark are assessed from code and receipts. Fresh CPU generation, identical latent draws before and after snapping, AUC, train-only baselines, packed label counts and LM loss were independently replayed.

## What the training results establish

- `scripts/train_flow_v8_stage1.py:57–119,241–319,354–362` and the Stage 1 report show 1,595/1,595 covers and 3,299/3,299 pages reachable. Mode A produced 200 accepted covers with 89% first-attempt success, 1.12 attempts on average, 199/200 with both ports and 197/197 attached header/body pairs. Unconditional paired attachment is 197/200. B achieved 200/200 paired. Distinct unseen whole tree signatures were 192/200 and 200/200. Five-leaf-or-larger motif reuse was 36.86% and 100% against 28.23% on real validation, so whole-tree novelty is compatible with substantial constituent reuse. Mode B's 226,078,920 count is a product before joint rejection filters. Its first-pass rate is unreported.
- `topo_lm.py:146–166,248–261` excludes prompt, PAD and unknown count/role targets. The selected checkpoint was best of 22 checks on the same 169 pages at step 1,200 of 2,200. Its reported 0.9734 loss reproduces as 0.973396 by weighting each batch mean by batch size. A global average over the 10,244 scored tokens gives 0.974015. Both differences are small. Held-out pages were used for selection.
- `scripts/train_flow_v8_stage2.py:219–221,256–308` and `trainer.py:989–1044` show Run A means 665 training covers passing maximum displacement ≤0.008, including 594 labeled soft and 71 strict. Run B used all 3,130 pages. The arms differ in training budget, seed, page mix and supervision. Selection used the same 91 validation covers and geometry seed 0 on each of 10 and 20 checks. A selected step 3,200/4,000 and B 8,000/8,000. Evaluation uses seeds 0,1,2 for geometry. Discrete and cut scores use seed 0 alone (`trainer.py:849–889`). The 507 draws represent 169 pages. The records support learned sizing given the true tree, with no causal isolation of the multipage data effect.
- Recomputed equal shares and conditional median on identical held-out trees give all-leaf IoU .13283/.14011, core .26364/.35890, L1 .06679/.06492, overall contact .84384/.81107. B's reported .23173/.52251/.04487/.85701 is clearly better in geometry. Contact gains over equal shares are smaller. Contact F1 collapses repeated role triples, skips unknowns and gives empty vs empty 1.0, using ±.025 gap and ≥.015 shared span (`evaluate.py:234–302`). Geometry compares against the resolved tree using the given leaf order. Validity counts overlaps only above .003 on both axes and permits boundary excursions to .005 (`trainer.py:639–714`).
- A train-only modal predictor per structural role, with side for borders, captures much of the discrete accuracy. On identical certified masks the full-train baseline versus reported B was 72.88% vs 87.56% on 3,271 borders, 93.87% vs 96.58% on 1,256 kinds, 95.97% vs 96.12% on 695 placements and 99.88% vs 99.76% on 846 chrome labels. Every validation key was seen in training. A detector of per-role defaults is a much stronger comparator than the 65.8% fixed kind map. B divider 86.275% is 44/51, split over 43 cargo labels on 14 pages and eight freight labels on two pages, all eight positive. The 25 cuts cover only 19 cargo starts on seven pages and six freight starts on two. Page supports may overlap.

## Three different AUC experiments

1. The archived Stage 2 report, lines 658–666, records **.97239**, an unpaired 18-feature comparison of 91 validation covers with 78 generated covers on a preset schedule. This is a challenging but mixture-confounded test. Every semi-ruled example requests freight, no borderless example is included, and Mode A requests sparse or medium density. Six other pages were gallery examples, outside that OCR panel (`scripts/train_flow_v8_stage2.py:310–355,455–480`).
2. The external report's .6212/.6435 is a **14-feature** comparison from `scratch/diag_stage2_auc.py:31–163`, on held-out trees and direct LM topologies with controls derived from the validation examples. Its corresponding 18-D values were .9176/.8646. There is no <.65 hard gate in the master plan lines 94–134 or the Stage 2 assertions. The 14 inputs omit overlap, alignment and both border shares. V7's 18 features were different again.
3. The 25 December capability audit uses current packet assembly, including compartment retries, matched control requests, batch size 32, 24 steps and seeds 70000+i / 75000+i. Only 39/91 style and 49/91 grid inputs are V2 controls. The others use proposal/default rules. Density uses the real leaf count bucket in A and is not passed to B. Geometry RNG is seeded per batch from the first request plus chunk start (`packets.py:280–323,370–383,469–471`). The following results reproduce the fresh CPU audit's four published AUCs exactly and add checks on the same samples. Reference is the tree resolved from the real compiled cover.

| Comparison | 14-D | 16-D | 18-D | 18-D mean within folds |
|---|---:|---:|---:|---:|
| Identical | — | — | .50000 | .50000 |
| Real original boxes | .55984 | .58846 | .61828 | .65006 |
| A before spine snapping | .69714 | .80630 | .90291 | .89601 |
| A after | .69835 | .73832 | .86185 | .86668 |
| B before | .67637 | .86161 | .89784 | .88933 |
| B after | .67383 | .80872 | .86572 | .85730 |

`evaluate.py:145–225` co-locates each real group and its paired synthetic rows. The reported `auc` pools out-of-fold predictions from five different fitted classifiers. The last column instead averages within-fold rankings. Across 20 fold assignments, the pooled 14-D q05/median/q95 are .69451/.71990/.73501 for A and .59487/.64237/.69159 for B. These ranges show sensitivity to the analysis choices. The 91 covers represent 52 groups and the largest group contains 18. Snapping raises alignment .34897→.37673 and .34651→.36945 against .41716, helping the metrics that include alignment. Counts still differ, averaging 30.95 real, 27.26 A and 28.78 B. The 18-D reference mixes 3,271 certified side labels with 7,993 proposal values, 3,995 of those true. A discrepancy in that comparator cannot be attributed entirely to calibration of the model.

The post-OCR comparison is another task. `scratch/audit_flow_v8_capabilities.py:118–225` uses five random synthetic subsamples of 149 with the same 60+89 real documents, unpaired folds and no synthetic isolation groups. The 17-D comparison reports .9394 for V8, .8515 for R37-v2 and .8024 for Option B. It includes page count and OCR-region spatial statistics. The 26-D comparison includes extra text and label-dependent statistics. This indicates detectable differences in observed inputs. Neither metric measures extractor transfer or identifies a unique cause.

## A concrete gap in Gate 2

The master plan lines 126–134 requires both raw and snapped matched-tree benchmarks, contact improvements, a ≥95% directional style response and exact freight grid versus panel control. The hard checks in `scripts/train_flow_v8_stage2.py:562–582` enforce IoU and L1 wins, geometry and carrier checks and a ≥90% style response. OCR checks run unless skipped. The archived results do beat the relevant contact baselines and hit 100% directional style response. They do not provide both matched-tree benchmarks or demonstrate exact freight behavior. In particular, the CRN test at lines 115–181 scores a change in **mean softmax probability** for 70 covers having at least one freight role.

On the exact fresh CPU panel, each mode had 44 grid-on requests and 47 grid-off requests. A produced 42 grid plans, 34 with a freight-table owner predicted as such. B produced 44 plans, 42 with that typed owner. For the other eight A and two B plans, the planner and renderer can select the first freight-charges region despite its different kind (`trainer.py:1147–1154`, `renderer.py:1128–1138`). The 47 negative requests per arm all avoided grids, but `trainer.py:1092–1097` also forces a predicted table to a panel on this path. These counts are from actual blueprints before filling, with no claims about successful rendering.

The two missing A plans show a distinct contract defect. `topo_lm.py:394–404` invokes `grammar.py:617–638`, which checks the requested flag and at least two columns without requiring a freight-charges owner. `packets.py:231–238` checks parties, ports and cargo only. `trainer.py:1147–1154,1217–1224` builds a requested plan only with an owner and sets the output flag to false otherwise. `packets.py:514–515` propagates that realized flag. The positive request and count checks leave owner absence as the cause of the two missing plans. Scoring only realized grid flags would overlook this error. Keep requests, raw head outputs, actual owners and rendered plans separate in any behavioral gate.

A separate CPU common-noise toggle on the 91 held-out trees with Run B, 24 steps, seed 2026 confirms all 70 eligible mean probabilities rose (.35016→.50515). CPU noise differs from the original CUDA run (.34799→.50288). Decoding the highest non-unknown kind before the no-grid rewrite, **only six of 70** switched from no freight-table region to at least one such region among freight-charges nodes. Twenty-nine had a table in both and 35 had none in either. This isolates the conditional kind response and does not change the tree or column masks.

## Sensitivity to group support and labels

No isolation group occurs in both training and validation. The 169 validation pages comprise 91 F, 54 R and 24 L. With one random pair per group, repeated 20 times and varying fold assignment, the median 14-D AUC for A/B drops to .63979/.62019 and 18-D to .81010/.77108. Dropping only the largest group yielded .62620/.58022 and .84444/.80709. These diagnostics change sample size and group mix together. They demonstrate sensitivity to the sampling unit and cannot establish a corrected population estimate.

The two border features alone yield .78505/.85883 on all 91 pairs. Among certified sides, training covers have 96.2% horizontal and 92.6% vertical positives, validation covers 84.7% and 55.9%, and fallback validation proposal sides 62.6% and 38.1%. These sets differ in which sides are certified. They do not prove that any given proposal should be flipped. Only 1,268 of 2,816 real validation leaves have a granted V2 role. The real blank reference fills the rest from proposals/defaults (`renderer.py:900–931`). Treat role-frequency differences as prompts to check evidence coverage first.
