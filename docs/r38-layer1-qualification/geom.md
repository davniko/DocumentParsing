# Layer 1 · What is geometry still getting wrong?

**The clearest error that persists after placement is in the choice of structure.** In one matched panel, port of discharge sat wholly to the right of port of loading on 25 of 66 generated forms, versus 7 of the corresponding real forms. All six geometry checkpoints gave this result for the very same 25 requests. For 23 of those, the generated tree had already fixed that relationship before the first width was sampled.

The dimensions inside a recorded structure have also changed. Local pretraining improved vertical placement in the sample and reduced variation. Horizontal errors on measured sides increased slightly. The effect on IoU survives the physical projection, though uncertainty across form groups is substantial. A separate experiment showed that Flow already predicts the broad vertical proportions better than the train-only alternatives tested here. **I would keep geometry as a controlled factor while testing how the generator chooses related form conventions.** The current evidence does not justify replacing the geometry network with a dedicated predictor of the outer frame or first row cuts.

[Aggregate measurements and field key](geom.json) · [Related structure study](structure.md) · [Original training comparisons](../r38-stage-c/geometry.md)

## Which decisions survive a change of checkpoint?

I replayed [the two-attempt selection](../../scripts/flow_v8_stage_c_placement.py) separately within each topology arm on the 94 validation prompts. The comparison retains requests where all six saved geometry arms accepted the same attempt and exactly the same tree tokens. The six are v8.3, direct, restart, local, double restart and public → local. The newer depth and owner models here are seed 41 at update 1,200 with the legal text limit. A valid winner passes syntax and physical checks, then minimizes soft warnings with an earlier attempt winning ties. This comparison conditions on shared winners and does not require the realized leaf count to equal the reference count. The [companion study](structure.md) addresses count matching, three seeds and role confidence.

| Tree source | Shared winners | Both ports available | Discharge wholly right in source | Generated, each geometry arm | Forced by first separating split | Matched real 5th–95th in counts |
|---|---:|---:|---:|---:|---:|---:|
| Release | 77 | 75 | 9 | 38 | 38 | 6–14 |
| Depth | 61 | 59 | 7 | 17 | 16 | 4–12 |
| Owners | 68 | 66 | 7 | 25 | 23 | 4–12 |

I required precisely one occurrence of each role on both sides and training support in the matching stratum. I compared the right edge of loading with the left edge of discharge, tolerating one millionth of the page for rounding. A horizontal split sending loading to an earlier child forces every descendant in that child to precede every descendant in the discharge child. I parsed each selected tree, checked that implication against all six sets of coordinates, and compared the full per-request indicators across checkpoints. A vertical split can still produce this configuration on different rows. The same test for notify wholly to the right of consignee found **5/67** in owners, all five structurally forced, **0/67** in the reference pages and a matched real range of **0–2**. The assigned role names here are compiled observations with varying levels of support.

For the owner requests the local model put discharge wholly right in **11.1%** of three draws per recorded tree, close to the observed 10.6%. With generated trees it did so in 37.9%. The mean horizontal displacement from loading to discharge was −16.5% of page width in the references, −17.4% on recorded trees and −5.4% on generated trees with the local checkpoint. This is a material spatial change even though big adjacent rectangles can look convincing.

### Marginal distances

Each number below averages eight separate one-dimensional Wasserstein distances equally, expressed as percent of the relevant page axis. Within each role I sorted the same number of real and generated measurements and averaged absolute differences by rank. The roles are shipper, consignee, notify, the two ports, B/L number, cargo header and cargo canvas. Within an arm, the measured roles use the same request IDs across checkpoints. For recorded trees each of the three fresh draws supplies a distance, then I average the three.

| Owner panel | Horizontal center | Vertical center | Width | Height |
|---|---:|---:|---:|---:|
| Matched real 5th–95th | 1.20–1.97 | 1.36–2.16 | 1.50–2.23 | 0.52–0.79 |
| Local on recorded trees | 1.08 | 1.36 | 1.49 | 0.74 |
| v8.3 on generated trees | 2.92 | 1.66 | 1.45 | 0.78 |
| Direct on generated trees | 2.99 | 1.80 | 1.58 | 0.75 |
| Local on generated trees | 2.87 | 1.65 | 1.55 | 0.73 |
| Public → local on generated trees | 2.92 | 1.52 | 1.34 | 0.67 |

Discharge alone has a horizontal distance of 9.16% for local on generated trees, 1.74% on recorded trees and an empirical real 95th percentile of 5.6%. The corresponding horizontal eight-role averages for local were 3.98% under release and 2.03% under depth. The subsets differ, so these rows cannot select a winning topology. The recorded-tree condition deliberately retains some of the source arrangement. A distance below the real range in that condition is unsurprising.

I formed each real comparison from 500 panels. For every prompt and role or pair, I sampled a training page of the same style, freight-grid state and requested density bucket, requiring unique endpoints. Each eligible isolation group had equal probability, then each matching page within it. Draws used replacement and NumPy seed 20261228. Marginals draw roles independently, while the relationship comparisons draw both endpoints on the same form. These ranges describe variation in this particular reference set. They do not model UAE prevalence, test for independent issuers or correct for multiple comparisons. Selection can hide errors on rejected forms. The recorded-tree and generated-tree comparisons also differ in solver noise and some table counts. The split-order proof is independent of those changes.

## Are more accurately placed forms simply less varied?

On recorded trees, each form has one observed layout and many potentially valid alternatives. The distinction matters for this question.

| Geometry | Raw IoU | Projected IoU | Projected core IoU | Measured side MAE x / y | Overall measured MAE | Measured sides inside 3-draw range |
|---|---:|---:|---:|---:|---:|---:|
| Direct | .2251 | .2273 | .5191 | .0471 / .0366 | .04183 | 28.5% |
| Local | .2424 | .2448 | .5308 | .0484 / .0341 | .04126 | 23.8% |
| Public → local | .2365 | .2386 | .5256 | .0470 / .0338 | .04040 | 24.0% |

Core here means shipper, consignee and cargo canvas. All coordinates use fractions of page width or height. There are 2,918 leaf boxes on 94 fronts in 54 isolation groups. The original V2 side mask grants 5,220 coordinates across 71 fronts. The other 23 contribute to fitted-tree metrics. Fitting the tree itself moves the granted sides by .00083 on average. Projecting local draws after sampling shifts 18.1% of all leaf coordinates by more than 0.000001, with mean absolute motion .00280 pooled across all coordinates. This step improves the local IoU by .0024. The observed local advantage over direct was already present before that adjustment.

* **Uniform shrinkage test.** I contracted each direct draw toward its own three-draw mean with a single scale chosen to match local's average within-tree coordinate standard deviation, 0.829. This recovered .00284 of the .01750 projected IoU difference, or 16%. Matching public → local similarly recovered .00264 of .01134. These are diagnostic interpolations, with no second geometry repair. They cannot exclude selective contraction at particular fields. The 95% grouped range for local minus direct was −.00287 to +.03351. After matching spread it was −.00655 to +.03098.
* **Squared coordinate error.** I subtracted the unbiased sample variance of each coordinate across draws from its mean squared displacement. The remainder estimates squared error in the conditional mean. The local reduction in total projected error was .000416, of which .000287, about **69%**, was a reduction in variance. The estimated change in center error was −.000129 with a range of −.000509 to +.000208. Public → local reduced total error by .000552 with .000266 due to variance, about **48%**. The center change was −.000285, range −.000659 to −.000017. This decomposition is specific to squared error.
* **Twelve-draw check.** The archived pre-projection scalar absolute errors were .04570, .04279 and .04311. Subtracting half the mean pairwise distance between distinct draws yields the respective distribution scores .03277, .03195 and .03227. About 72% and 81% of the two absolute error gains disappear when reduced spread counts against the model. The observed three-draw range shrinks too. Under exchangeable continuous draws the fourth value would lie between the other three half the time. Here the references include discretization, selection and a fitted tree, so the result flags a coverage concern. It cannot provide a calibrated pass threshold.

A change in variation *within* a tree can coexist with realistic variation *between* trees. The local model's standard deviation of widths across observed boxes is .173 versus .176 in the source. Its height standard deviation is .0391 versus .0387. Neither aggregate establishes that the right roles receive the right proportions.

### What changed on measured dimensions?

The following subset requires the V2 role grant and both measured bounds for the relevant axis, giving 1,205 horizontal and 1,212 vertical pairs. Values are percentages of that page axis, with direct and local evaluated after projection. This is a selected subset, especially for cargo.

| Quantity | Pairs | Source mean | Direct mean | Local mean | Direct MAE | Local MAE |
|---|---:|---:|---:|---:|---:|---:|
| Width, all | 1,205 | 36.28 | 36.68 | 37.40 | 5.72 | 5.59 |
| Height, all | 1,212 | 5.10 | 5.39 | 5.37 | 1.63 | 1.54 |
| Shipper width | 54 | 45.43 | 45.61 | 45.64 | 3.15 | 3.12 |
| Notify width | 58 | 45.40 | 46.30 | 47.43 | 3.98 | 4.85 |
| Loading width | 55 | 24.12 | 26.21 | 25.67 | 4.92 | 4.66 |
| Discharge width | 46 | 24.68 | 25.89 | 26.89 | 4.97 | 5.51 |
| Cargo canvas height | 22 | 19.39 | 19.28 | 21.64 | 6.03 | 5.60 |
| Cargo header height | 22 | 2.28 | 2.79 | 2.98 | 0.96 | 1.01 |

Height and width error have each declined modestly overall. Horizontal center MAE rose from 3.86 to 4.03, and vertical center MAE fell from 3.57 to 3.31. On discharge the average real field is 3.00% of page height, while the local absolute vertical center error is 4.34%. An entirely plausible row can miss its counterpart on a given reference page. Optimizing page-by-page IoU alone would reward copying that reference's placement decisions.

## How much of the remaining error can a geometry model learn?

I recovered the child proportions of every generated split and rebuilt the rectangles with just the indicated subset of true parameters. I verified that the unswapped reconstruction recovers model coordinates within 0.000003 and true parameters recover target leaves within 0.000001. All 94 held-out root splits run vertically down the page. A root share is the fraction of frame height allocated to one immediate child. Every descendant inherits movements at that level. All replacements below are before physical projection.

| Recorded quantities supplied to local Flow output | IoU | Mean absolute error on 5,220 supported sides |
|---|---:|---:|
| None | .2424 | .0421 |
| Frame only | .3161 | .0342 |
| First split only | .3765 | .0335 |
| Second level only | .2681 | .0285 |
| Deeper levels only | .2512 | .0400 |
| All horizontal proportions | .2732 | .0264 |
| All vertical proportions | .3904 | .0327 |
| All splits with generated frame | .4445 | .0170 |
| Frame and first split | .7039 | .0224 |

Supplying only the **top and bottom frame bounds and first split** reaches .6672 IoU. This identifies the source of sensitivity in this metric. It directly fixes many leaf positions, so it cannot estimate the improvement available from training. Horizontal proportions give the larger reduction in measured side error. The second level is a common place where the width is divided. Local horizontal center error on all 1,286 measured pairs drops from 4.13% after projection to 2.09% with recorded second-level proportions before projection.

### A test with information available at generation time

I then estimated the frame and root shares from training pages, without using their coordinates as input features. I restricted the training pool to the 1,540 vertical-root forms because every validation case had that root. Training and validation have disjoint isolation groups. For each test page the existing local Flow draws still supply every deeper split. The estimated outer values replace the respective parameters before rebuilding the same leaves. Frame MAE uses the four normalized sides. Internal cut MAE measures the cumulative share error at each boundary inside the frame, then averages per page. Both errors are percentages. The final two columns show leaf IoU.

| Estimate | Frame MAE | Internal cut MAE | Replace frame only | Replace frame and first split |
|---|---:|---:|---:|---:|
| Training medians | 2.071 | 7.201 | .2489 | .1543 |
| Three neighboring groups | 2.137 | 5.521 | .2547 | .2063 |
| Fifteen neighboring groups | 1.955 | 5.648 | .2527 | .2067 |
| Ridge, controls and sizes | 2.190 | 7.624 | .2488 | .1472 |
| Ridge, add tree features | 2.427 | 4.806 | .2425 | .2270 |
| Ridge, add both column counts as well | 2.457 | 4.809 | .2404 | .2276 |
| Local Flow draws | 2.221 | 3.955 | .2424 | .2424 |
| Local Flow mean over three draws | 2.195 | 3.746 | .2425 | .2491 |

The median uses the per-side median frame and linearly interpolates each training cumulative split sequence to the requested arity before taking the pointwise median. Neighbors use cosine similarity of role counts, role counts by first-level ordinal, child kind by ordinal, form style and grid controls. I take only the closest representative per isolation group.

Ridge uses standardized training features with a separate intercept. It predicts four frame sides, bounded to the page, and natural log child shares, normalized across siblings by softmax. Controls cover style, grid, number of children and number of leaves. The share predictor also sees relative and absolute ordinal and terminal flags. Tree features include page role counts and node kinds, plus role presence, counts and node types per child. For frame estimates those are indexed by child ordinal. For shares they cover the current and adjacent children. The table-count probe uses categorical resolved counts, preserving unknowns. At penalty 100 the tree model needed clipping on 18 of 376 frame coordinates and the added column variant on 24. Penalties 10 and 1,000 gave 4.80% and 4.69% internal cut error for the tree model. These illustrative fits used no validation-derived geometry features or deployment defaults.

**The first split contains substantial predictable signal.** The tree Ridge model reduced internal cut error relative to training medians by 2.39 percentage points, paired range 1.61–3.43. Yet tree Ridge trailed the existing three-draw mean by 1.06 points, range 0.27–1.82. **The evidence for an independently predictable frame is weak.** Fifteen neighbors reduced frame error by 0.12 points relative to medians, range −0.05 to +0.27. Swapping that estimate into Flow changed IoU by +.0103 with range −.0007 to +.0242. There is no demonstrated gain here from imposing a deterministic frame. Better independent signals of stationery size, cropping and family conventions remain to be tested.

The discriminating next test is to change the joint choice of roles, rows and table conventions with the current geometry fixed. Score both the forced relationships and the final coordinates, including accepted yield. Revisit geometry learning if substantial width or height errors persist within matched structures. Track absolute errors and interval coverage alongside a distribution score so a less varied model cannot win on reference overlap alone. No conclusion about filled-document quality or extractor F1 follows from this experiment.

## Protocol and scope

The [original Stage C scorer](../../scripts/flow_v8_curriculum_eval.py) reports geometry on a known tree before two rendering adjustments. I used the archived 12-draw scores as a check, then recomputed boxes on CPU to measure those adjustments and test which parts of the geometry matter. The [crossed placement experiment](../r38-stage-c/geometry.md) supplies a second population where the front structure was generated.

1. I loaded the 1,564 training fronts and 94 validation fronts in Stage C. I verified the SHA-256 digests of the direct, local and public → local convergence checkpoints against the respective 12-draw runs. The [fronts are the same across the B and C splits](../r38-stage-c/data.md). Only C training fronts contributed to the [shared-boundary and height prior](../../src/document_ocr/synthesis/flow_v8/physical_form.py).
2. For each of the 94 held-out forms I fed the recorded structure, role and table conditions to the existing packer. I ordered fronts by canonical node count, retaining source order on ties, then packed groups of 12 with the minimum padding covering the longest tree in each group. The final group has ten forms. For each of three independent draws indexed 913 to 915 I ran the ordinary 24-step Heun sampler with seed 100 times the draw index plus zero-based group index. All three checkpoints share these inputs. The 846 CPU outputs are fresh draws. They are distinct from the original CUDA sample stream. Each training recipe contributes one fitted checkpoint to this replay.
3. I recorded every node before projection. For projected leaves I replayed the two [decoder operations](../../src/document_ocr/synthesis/flow_v8/trainer.py), in order, solving shared vertical walls using predicted border probabilities, then repairing bands that received too little height. I used the actual resolved form controls. I did not sample a new tree, select the closest of the draws or remove any difficult page.
4. For a fitted target I used the exact rectangle that the compiled tree resolves at that address. For source evidence I used the original leaf box and included a side only when the V2 box mask grants it. A measured width or horizontal center requires both measured horizontal bounds. Height and vertical center need both vertical bounds. These masks do not establish that the business role is correct. The JSON separately reports the subset with V2-confirmed identities. No reading was promoted.
5. The fitted IoU and moment decomposition average leaves within pages and then weight the 94 pages equally. Source-side statistics pool supported sides. Paired 95% ranges resample entire isolation groups 10,000 times with replacement, retaining each group's pages together. The generator is NumPy default_rng with seed 20261228. These are exploratory conditional ranges on reusable development data. They do not measure uncertainty across retraining or downstream extraction.

The private local replay is available from the repository root with the archived model and data paths. Adding `--draw` regenerates the 846 CPU draws first. The nine 94-front sampling passes took a summed 270.6 seconds on the shared machine, with peak process RSS 766,108 KiB. Replaying all analyses from stored draws took 36.34 seconds, peak RSS 874,188 KiB, and reproduced the JSON byte-for-byte. No repository code, runtime policy, training labels or weights changed in this audit.

```bash
bash "$HOME/.local/share/documentparsing/checkpoints/r38-layer1-qualification/geom/run.sh"
```
