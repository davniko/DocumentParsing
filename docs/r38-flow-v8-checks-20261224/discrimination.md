# V8 structural discriminator check

[Back to the independent V8 review](../r38-flow-v8-independent-cross-check-2026-12-24.md) · 24 December 2026 · Local methods and aggregate results

## Oracle and reference audit

_calibrate_18d_auc.py lines 36–56 reproduced exactly. The inputs called real are selected, merged proposal/V2 coordinates from r38_guillotine_trees_probe.json. The reference omits margin sidebars, excludes low-count and low-area covers, and requires successful reconstruction and mean L1 ≤ .015 (probe_proposals_fidelity_and_trees.py lines 413–464). On these saved un-reconstructed references, model.compute_raw_geometry_diagnostics counted **48/78** valid validation covers with 67 collisions and **796/1,371** valid training covers with 1,139 collisions. These include measurement discrepancies. The discriminator does not directly measure collision validity.

The 18 features in flow_v7/evaluate.py lines 135–175 describe count, aspect ratio, summed area, width and height moments and quartiles, centroid means, extrema, vertical span and two near-edge frequencies. A snap requires more than two edges in a strict .008 neighborhood, including self. Edge order, role, content, chrome, cell topology and whether a shared line should exist are outside this metric. Even a total swap of semantic roles with unchanged boxes preserves all 18 features exactly.

The baseline splits stacked rows independently then pools scores from different logistic models (evaluate.py lines 179–222). **67 of 78** original/reconstruction pairs fall into different folds at default seed. An almost identical opposite-label counterpart in the training fold can invert rankings. With exact copies as a negative control the official procedure returns **.1286**. Below .5 is not a quality bonus. Flipping the direction does not repair the fold leak either.

I kept the same logistic objective, normalization, five folds, iterations and scores, assigning entire isolation groups and their paired generated rows to one fold. The validation set has 40 groups. For the primary estimate I summed wins and ties only within a held-out fold, weighted by the number of opposite-class comparisons there. This avoids comparing differently calibrated scores across models. I also computed the original style of pooled AUC on those same group folds and paired win rates. Ranges report seeds 7201–7300 and describe fold variability only. They are not confidence intervals.

| Original versus | Official row AUC | Grouped pooled median | Grouped within-fold median [5th,95th] | Paired wins |
|---|---:|---:|---:|---:|
| Identical original | .1286 | .5000 | .5000 [.500,.500] | .500 |
| Continuous oracle | .4185 | .6260 | .6788 [.656,.703] | .923 |
| 1% oracle | .4147 | .6271 | .6789 [.658,.704] | .910 |

Most evident is vertical alignment. Mean y_snap rises from .67605 to .71742 for continuous reconstruction. It increases on 49/78 covers (23/40 groups) and decreases on none. Dropping this feature takes within-fold median from .6797 to .5715 over the first 25 seeds. The change could represent helpful wall normalization, harmful over-snapping, or both. No physical accuracy conclusion follows from detectability.

## Calibration and comparison

The cited .7006 uses the first 200 training records, 97 from one group, against 78 validation records. The same row estimator gives .7382 across all training records, .6735 development-only and .7809 known-form-only. In 100 uniform 78-page training draws against the same validation, median .7247 [5th–95th .650–.780]. A different control selected one member from each of 40 uniformly sampled training groups and one from each validation group, using five group-exclusive, class-balanced folds. Median within-fold AUC .5016 [.365–.619] compared with .4906 [.347–.641] for two disjoint training subsets by group. The latter experiment has lower power and different weighting. Neither .701 nor .415 is a defensible universal threshold.

* Run 6 published .9987 is 30 donor-free covers versus 78 validation covers with ≥8 fully observed boxes. Its matched AUC is .9785. Real references average 19.24 boxes and .4058 summed area (evaluate.py lines 662–699, eval_best_sample/eval_report.json).
* The LACE .8598 uses 86 validation covers with ≥4 fully observed boxes. On this same protocol the unprojected score is .9523. Real references average 17.88 boxes and .3734 summed area (eval_run6_raw_vs_lace.py lines 150–222, flow_v7_final_gallery/run6_raw_vs_lace_summary.json).
* V8 uses 78 selected merged covers averaging 31.62 boxes and .7515 summed area. Running the same discriminator between the two real reference sets alone yields .9392 (official V7 vs V8) or .9360 (LACE vs V8). The claim that .842 beats .860 requires a matched rerun.
* The 16-cover comparison shares only two isolation groups between the selected cohorts. D3 JSON .8831 is on **352 unique-role boxes**. Overall .8806 on 405 boxes, L1 absent. Exp 1 gives .8015 on 48 core boxes and .5819 overall on 439 leaves. See probe_symmetry_vs_flatbox.py lines 82–99,265–283 and probe_factorized_guillotine_v8.py lines 1386–1418. It demonstrates collision-free generation on the chosen tree sample. It cannot compare matched memorization.

## Independent analysis of the new replay

The companion replay features.npz (SHA-256 41478c186fe87a8198efb2d4179c4f860d1dfa06ea797661264d1f2134473ff6) has 78 rows per arm and its validation matrix equals the original calibrated reference exactly. Each request index inherits the matching validation group. The raw and snapped arms use real topology. The LM and composition arms use the real request mix, without the corresponding geometry (probe_v8_subtree_and_spine.py lines 1166–1184,1211–1237). Grouped numbers below summarize seeds 7201–7225.

| Geometry source | Replay row AUC | Grouped within-fold median [5th,95th] | Without x_snap | Without count and height Q25 | Height Q25 alone |
|---|---:|---:|---:|---:|---:|
| Raw on real topology | .9147 | .9441 [.923,.956] | .8574 | .9487 | .7443 |
| Snapped on real topology | .7779 | .8470 [.790,.881] | .8539 | .8330 | .7443 |
| Topology LM | .9050 | .8929 [.852,.919] | .8923 | .8710 | .8427 |
| Compositional fresh | .8688 | .8502 [.812,.890] | .8633 | .8046 | .8543 |
| Compositional edit | .8799 | .8897 [.863,.913] | .8923 | .8523 | .8422 |

Almost all the raw-to-snapped difference disappears without x_snap. Mean x_snap increases from .7017 to .8321, near .8313 for validation. This is a credible improvement in that particular statistic. The independent LM replay has mean height .0736 and mean height Q25 .0382, compared to .0526 and .0269 on validation. Dropping count and Q25 still gives a strong .871 discriminator. A feature ablation measures redundancy and predictive signal. It cannot identify the effect of changing a model parameter.

A related check counted the exact serialized tree length (probe_factorized_guillotine_v8.py lines 871–900). Only 27/1,371 train and 1/78 validation trees exceed 138 tokens. Six existing decoder constraints impact far more cases. Horizontal roots, same-axis nesting, >11 direct children, depth >6, direct cargo under horizontal splits, or designated parties directly under horizontal splits at depth ≥3 occur in 1,012/1,371 train and 71/78 validation serializations (probe_v8_subtree_and_spine.py lines 1032–1082). This limits literal sequence support. Equivalent alternative factorizations could represent some of these layouts. No proof of a length-only cause follows.

## Reproduction

Run at repository root after the companion feature replay. No generator training, GPU, external services or raw document access by these scripts. Results are in same-name aggregate logs.

```bash
export D=/tmp/cross_v8a/discrimination PYTHONPATH=$PWD:$PWD/src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
export TMPDIR=$D
for k in cal refs null topo arms
do
  "$HOME/.local/share/venvs/documentparsing-train/bin/python" -Bu "$D/$k.py"
done
```
