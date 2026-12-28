# Stage C · What a geometry pretraining example teaches

The question is whether a generator learns **how much room to allocate** faster or better if we first hide the field labels. The companion [topology study](topology.md) asks which groups and fields to generate. In this experiment we initially give the geometry model the *correct* bill structure. That lets us detect whether learning widths and heights improved even when a sampled topology would have omitted a port or the freight section. Free generation and placement are separate tests.

## A concrete example

Suppose a row has three children, a box, a gutter and a second box. Their widths take 40%, 2% and 58% of the parent. The anonymous task sees the row, the order, which child is a spacer, what is nested below each box and the relationships to the rest of the tree. It does not get the names of the parties, the freight state, table labels or the page type. A noisy vector derived from the three relative widths is given together with the noise time. The model learns how to move that vector towards plausible proportions. The vertical counterpart divides the available height. Supervised training then shows what those spaces mean in a maritime form and which proportions are appropriate for the particular business fields.

The [training code](../../scripts/flow_v8_curriculum.py) accepts only canonical trees in the anonymous projection. It reconstructs the live parent map, depths, sibling positions, relation matrix and role-free subtree descriptors. It verifies the local arrays against the production packer, with bit-exact equality for the structure and centered log ratios. All semantic and control IDs are constant. All table masks are false. Table and global states are zero. Neither anonymous data source supplies any wall, border, business owner, wording or caption label. This objective can learn the shape of the *fitted partition*. It cannot certify the location of individual printed walls.

For each group, center the logarithms of the positive shares by subtracting their mean. Sample independent standard normal variables and center among those siblings. Linearly interpolate between this noise and the target at a uniform time from .001 to .999. Regress the velocity, target minus centered noise, with mean squared error over live non-root nodes. Exclude padding. Every phase uses the full eight-layer, 256-wide, eight-head model, with the same conditional inputs available at ordinary supervised inference. The anonymous projection is confined to the auxiliary task. The [inference API](../../src/document_ocr/synthesis/flow_v8/trainer.py) still requires valid roles and controls.

## The comparison

The early screen deliberately holds the [B release](../r38-ab-20261227/counts.json) constant, including its limitations. The [C repair](data.md) changes the training population and role conditions. The longer runs start afresh on C. Comparing the short and long scores directly cannot isolate a change of dataset, stopping rule, optimizer, averaging or exposure. Both score the same 94 byte-identical validation fronts. The prior [small network pilot](../r38-preclerk-20261227/transfer.md) supplied the question and a starting budget. Its scores are excluded from the new comparison.

Each auxiliary phase is 200 updates with 64 examples per update. Each row then receives exactly the same 600 supervised updates within a seed. We also evaluate after 400. Direct continues through 800 and 1,000 so there is a supervised comparison for every update budget. An arrow in this table means reinitializing the optimizer and warmup while keeping the network weights. The prefix for a restart control uses the ordinary full supervised objective.

| Run ID | Before final supervision | Total updates at the primary readout | What it tests |
|---|---|---:|---|
| direct | No prefix | 600, 800, 1,000 | Supervised exposure and total update controls |
| restart | Supervised | 800 | Extra optimization with a restart |
| local | Anonymous B | 800 | Marine geometry |
| permuted | Anonymous B with shuffled sibling vectors | 800 | Can the marginal proportions alone explain a gain? |
| public | Anonymous public | 800 | General writable-field placement |
| double-restart | Supervised → supervised | 1,000 | Two resets and a longer runway |
| double-local | Anonymous B → anonymous B | 1,000 | Spending both phases on the target domain |
| public-local | Anonymous public → anonymous B | 1,000 | The requested curriculum |
| blended | Half public and half B → the same mixture | 1,000 | Isolating order from access to both sources |

Seeds 41, 42 and 43 initialize the model. The first of two prefixes and the public-only arm use seed + 666. The final anonymous marine phase and the single marine prefix use seed + 333. The ordinary final phase resets to the base seed. In each phase NumPy controls the record sequence and Torch controls noise, dropout and stochastic conditioning. Local draws use the training probabilities with replacement. All 3,214 B training pages are eligible. One 200-step marine prefix sees 2,392, 2,414 and 2,392 distinct pages by seed. The public-only and ordered curricula use the same 12,800 records in the same order within each seed, sampled without replacement from [19,434 distinct source documents](public.md). The three draws together cover 18,676 public examples. Blending reshapes each exact sequence into 400 half-batches with the reset midway. The permutation control shuffles whole target vectors within axis and arity, preserving valid proportions and the unweighted group marginals. With weighted page sampling this does not guarantee identical weighted marginals.

The short trials use fused AdamW with peak learning rate .0003, 40 warmup updates, betas .9 and .95, weight decay .01 and gradient norm clipping at one. Treat raw snapshots as learning speed probes. The full supervised stage uses the existing training schedule, including exponential averaging, weight decay .01, betas .9 and .98, peak .0003, 400-step warmup, cosine decay, and a maximum 8,000 supervised updates. Check every 400, stopping after seven checks with no improvement above .0001. Initialize the EMA and optimizer *after* loading any prefix states strictly. The trainer constructs the same network first so loading weights does not shift the supervised random stream. The release selector uses a single validation noise draw, all-leaf IoU + .5 core IoU + .3 core contact F1 − .5 coordinate error. Our comparison uses three different draws. The same fronts participate in selection, so these remain development results.

## How to read the measurements

The [scorer](../../scripts/flow_v8_curriculum_eval.py) uses the normal 24-step Heun solver, with seeds 370, 371 and 372. It aligns by leaf index inside the true partition. Rectangle IoU averages over draws and then leaves within a front before averaging fronts. A field in one position receives no credit for matching a different field elsewhere. A low IoU can also mean a legitimate alternative arrangement or a very small box. X and Y report absolute edge errors in fractions of a page. Report core fields separately. The side error measures displacement from the original evidence, with 5,220 independently observed and 72 allocated coordinates reported separately. Both are pooled over the respective masks. Only two validation fronts meet the whole-page strict geometry tier. Analyze the side masks even on the 92 soft fronts.

The coordinate energy statistic is mean absolute error against the true coordinate less one half the mean distance between distinct draws. It rewards a distribution that covers the observations. It is an average over scalar coordinates and cannot identify every kind of wrong correlation across fields. Spread is the standard deviation across three draws averaged over coordinates. Check that improvements do not come solely from collapsing variation. Table cut error is on the relative scale of the track. Gap error is distance beyond the allowed interval, zero inside. The test only has 19 cargo and six freight point targets, alongside 197 cargo and 154 freight intervals. Do not select a model by the six freight points. For each column track the prediction is conditional on the supplied structure. Printed separations, legibility, overflow and OCR are distinct tests.

The [aggregator](../../scripts/flow_v8_curriculum_summary.py) verifies the experiment specification, weight hashes, ordered panel, noise, counts and paired final minibatch fingerprints. It forms differences after averaging the same front over training seeds. Each paired array in the results gives the front-weighted difference, 2.5% and 97.5% quantiles from 5,000 resamples of the 54 isolation groups, then the equal-group mean difference. Positive is better for IoU. Negative is better for errors. These intervals describe variation across the available groups conditional on the training runs. They omit uncertainty over new fits, hyperparameter selection, unknown issuer overlap and multiple comparisons. Row panels by role and depth average individual leaves and can give more influence to larger forms.

## Training and evaluation safeguards

The pre-change and revised direct trainer produced exactly equal state tensors in a seeded CPU check with three real training updates and held-out integration. Two warm repetitions using the previous code took 1.308 and 1.152 seconds, versus 1.054 and 1.347 with the revised entry point. Process peak RSS was 972,828 and 974,304 KiB respectively. The measurements overlap. The new state load runs once only for a supplied prefix. No work was added to the optimizer loop. The [regression tests](../../tests/test_flow_v8_curriculum.py) compare the direct and loaded states under identical initialization, altered weights and a missing key. They also check the anonymous input, digests, draw pairing, mixture, permutation and metric calculations.

On the shared RTX 4090, the preflight of 30 timed supervised updates after five warmups measured 61.0 ms median with 49.6 and 69.4 ms at the 10th and 90th percentiles. Peak allocated tensor memory was 2,361 MiB. The longer trials ran alongside separate OCR, topology, placement and geometry processes. During one overlap device usage exceeded 23 GiB and useful progress stalled. The interrupted public seed and scorer were restarted from their original inputs with less concurrency. No partial snapshots from those interruptions enter the comparison. Actual elapsed times are recorded. They include resource contention and cannot justify claiming any observed wall-clock speedup.

## Results of the full-size short screen

The screen contains 27 independent fits grouped into nine arms across three seeds with matched draws. There are 60 raw checkpoint measurements plus one release reference. None produced an invalid or overlapping rectangle under the scorer's tolerances on these supplied trees. This says nothing about whether a particular input tree is a good form. The maximum tensor allocation during supervised training ranged from 2,362 to 2,881 MiB across the screen, including retained pretraining tensors. The restart of the interrupted shuffled arm began at initialization with the identical seed. The aggregate excludes that partial run.

| Run | Updates | IoU 41 | IoU 42 | IoU 43 | Mean ↑ | Core ↑ | Observed edge ↓ | Energy ↓ | Border ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct | 600 | .1029 | .1083 | .1201 | .1104 | .3025 | .0770 | .0384 | .8219 |
| Direct | 800 | .1153 | .1022 | .1247 | .1141 | .3080 | .0765 | .0383 | .8357 |
| Restart | 800 | .1081 | .1137 | .1312 | .1177 | .3188 | .0731 | .0374 | .8245 |
| Permuted | 800 | .1045 | .1133 | .1293 | .1157 | .3083 | .0761 | .0382 | .8026 |
| Local | 800 | .1239 | .1131 | .1454 | .1275 | .3350 | .0717 | .0371 | .7981 |
| Public | 800 | .1126 | .1165 | .1344 | .1212 | .3208 | .0734 | .0373 | .8113 |
| Direct | 1,000 | .1201 | .1187 | .1347 | .1245 | .3367 | .0718 | .0379 | .8223 |
| Double restart | 1,000 | .1136 | .1165 | .1396 | .1232 | .3310 | .0711 | .0372 | .8303 |
| Double local | 1,000 | .1289 | .1084 | .1382 | .1252 | .3292 | .0719 | .0373 | .8004 |
| Public → local | 1,000 | .1241 | .1164 | .1386 | .1264 | .3322 | .0714 | .0368 | .7961 |
| Blended | 1,000 | .1178 | .1159 | .1325 | .1221 | .3233 | .0724 | .0365 | .8005 |
| Released v8.3 | Full fit | — | — | — | .2302 | .5223 | .0438 | .0322 | .8550 |

**Local geometry helps early.** Against 800 direct updates the local advantage in IoU is +.01341 with a paired interval of +.00485 to +.02247. All three seeds agree on direction. Against shuffled allocation it is +.01181, interval +.00485 to +.01751. Against an optimizer restart it is +.00982, interval −.00002 to +.01849. The second seed slightly favors the restart. The result supports a useful effect of matching the proportions to the actual groups early in training. It also shows how much the comparator matters. An apparent +.01705 gain against 600 updates alone would overstate the case.

**Public geometry has some early value, with no established advantage over local.** Public-only versus 800 direct updates gains +.00712, interval +.00099 to +.01215. Its margin over the restart is +.00352, interval −.00370 to +.00891. Public → local is +.01595 against 600 direct updates but only +.00189 against 1,000 direct, interval −.00384 to +.00691. Against two supervised restarts it is +.00315, interval −.00457 to +.00946. Against a single local prefix it is −.00110, interval −.00518 to +.00458. Equal weighting by group changes that last sign to +.00161. This is poor evidence for paying for the longer curriculum by default. Blending has the lowest average energy error and lower mean IoU. Local and public → local both have worse border accuracy than the corresponding direct and restart controls. Early anonymous learning is not a uniform improvement.

Only three fronts are sparse, 51 medium and 40 dense in validation. The higher sparse IoU of .1485 for public → local compared with .1352 for local is particularly weak evidence. Direct at 1,000 reached .1498. In the larger medium and dense strata local reaches .1289 and .1251, versus public → local .1301 and .1200. For the latter, average IoU drops from .1777 at depth one to .0925 at depth four. Sibling allocations multiply along each path. The identity, size and depth of the fields are confounded. The difference is a reason to check accumulated errors in deep subdivisions and cannot identify the cause by itself.

**Selection for longer runs.** Local is the strongest short auxiliary by average IoU. Public → local is the specific proposed extension, with a similar point score and lower early energy. Compare each to direct and to its own prefix-length and restart-matched supervised control. This yields five ordinary supervised phases on C, all starting from the same base initialization seed. Keep the v8.3 release as the external engineering comparator. Freeze the final comparisons on the validation panel and on placement with three sets of generated trees before looking at their outcome. The additional tests of topology on the same panel preclude independent certification claims.

## Reproducing the geometry experiments

Use a fresh private working directory for a new run. The same three commands apply whether the arms run in one process or in groups. The [public preparation steps](public.md) must have produced the frozen tree stream. Here `PUB` denotes its directory, `TR` the project's training Python and `R` the fresh directory. On this machine the original output root is `~/.local/share/documentparsing/checkpoints/r38-stage-c`. The loader checks the train, validation and public hash values before running. The summary requires the complete short screen and its reference. The scorer opens new result files exclusively. If using a shell glob for the paths, wait until all snapshots have been finalized.

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/scripts"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
X=artifacts/flow_v8
B="$X/dataset_r38_stage_b"
C_DATA="$X/dataset_r38_stage_c"

"$TR" -u scripts/flow_v8_curriculum.py --dataset "$B" --out "$R/geometry" \
    --public "$PUB" --arms direct restart local public double-restart double-local \
    public-local permuted blended --seeds 41 42 43
"$TR" -u scripts/flow_v8_curriculum.py --dataset "$C_DATA" --out "$R/convergence" \
    --convergence --public "$PUB" --arms direct local restart public-local double-restart
"$TR" scripts/flow_v8_curriculum_eval.py --dataset "$B" --out "$R/score" \
    "$X/stage2_flow_dit_v8_3/best_flow_full_multipage.pt" \
    "$R"/geometry/*/*.pt "$R"/convergence/*/best.pt
"$TR" scripts/flow_v8_curriculum_summary.py "$R" "$R/geometry.json" \
    --converged direct local restart public-local double-restart
```

For these runs the existing synthesis site packages were appended to the training import path. CUDA was used for fitting and evaluation. The original run split the arms into several processes, resetting seeds in each. Timing and CUDA reductions may differ across runs. Keep B on the scoring command even for the C fits. It identifies exactly the archived panel common to both releases. Check identity against the Stage C build before changing either source.

To repeat placement, use the [frozen topology trials](topology.md), the [owners arm](owners.md) and the [placement runner](placement.md). Hold the original rider weights and B prior fixed. Only the geometry model proposing the new cover changes. Each arm first has to reproduce the archived blank and filled documents as well as conservation exactly on all 255 archived Mode A packets. Use the private archive path for `AB` and the directory containing the topology outputs for `TREES`.

```bash
for a in direct local restart public-local double-restart
do
    "$TR" scripts/flow_v8_stage_c_placement.py --archive "$AB" --dataset "$B" \
        --topology "$X/stage1_topo_lm_v8_3/best_topo_lm.pt" \
        --rider-flow "$X/stage2_flow_dit_v8_3/best_flow_full_multipage.pt" \
        --flow "$R/convergence/$a-20261225/best.pt" --out "$R/combined/$a" \
        "$TREES/release.jsonl" "$TREES/c/depth-41-1200-legal.jsonl" \
        "$TREES/c/owners-41-1200-legal.jsonl"
done
```

For the additional stability check use the same `sample_flow_v8_heun` and `score` methods with all 12 noise draws from 373 through 384, inclusive, on each selected model and the released reference. The original private driver is `wider.py`. The per-block values give the mean IoU in each successive group of three fresh draws. Compute the energy and spread over all 12 draws together. The original three draws 370–372 stay separate. The solver seed used in checkpoint selection is zero.

The original private aggregation scripts are `audit_long.py` and `spread.py`. For each set of trees, match every request, control, attempt, noise seed and token before scoring. The pre-existing release outputs are in `placement/b`, `placement/c` and `placement/owners/c` under the same run root. Sum each arm's successes across the three tree sources. For inference on differences, average the three binary outcomes for each request before differencing arms, then resample the 255 requests with replacement 10,000 times using NumPy default_rng with seed 20261227. The reported intervals reuse the same trees and learned weights. They do not measure variation across training seeds. Do not equate this use of 765 proposals with fitting three topology networks for the same arm in the [separate topology study](topology.md).

## Full-length training on corrected C

**The improvement in rectangle overlap survived ordinary training. The extra public step did not consistently improve the final form over local pretraining alone.** The short screen and these tests agree on that distinction. See the [original measurements and training records](geometry.json), [12-draw scores, hashes, intervals and crossed replay](crossed.json) and [dispersion test](spread.json).

All five new fits use 9,840,548 parameters, base seed 20261225, 3,188 eligible training pages and 94 validation fronts. Each finished the full 8,000 supervised updates of 64 examples, or 512,000 draws. We selected the EMA weights at the best scheduled check. A selected model may thus have received less training than the full run. Each prefix adds 200 updates. Local draws 12,800 examples with replacement using the production sampling weights, visiting 2,373 distinct pages. Public → local uses 12,800 distinct public examples, then the same local stream as local alone. The extra training in the restart arms uses maritime supervision. Each has the same number of phases and optimizer resets as its corresponding auxiliary arm.

| Model | Prefix updates | Selected supervised step | Command seconds | Peak CUDA allocation MiB | Max RSS KiB | IoU on draws 370–372 |
|---|---:|---:|---:|---:|---:|---:|
| Direct | 0 | 8,000 | 1,026.85 | 2,447 | 2,093,676 | .22219 |
| Restart | 200 | 6,800 | 1,060.35 | 2,488 | 2,097,404 | .23820 |
| Local | 200 | 8,000 | 1,047.26 | 2,523 | 2,101,792 | .24409 |
| Double restart | 400 | 7,600 | 805.23 | 2,486 | 2,098,108 | .22782 |
| Public → local | 400 | 8,000 | 1,075.57 | 2,744 | 2,104,092 | .24088 |

The single local phase took 13.51 s. The two ordered anonymous phases together took 34.02 s. These are measured times under variable load on one RTX 4090, with substantial contention for some runs. In particular the double restart had less competition. The comparison controls the training schedule and available updates. It cannot establish a relative throughput advantage. GPU allocation covers only process-local Torch tensor storage.

### Holding the real structure fixed

The next table uses only the 12 additional noise draws, totaling 1,128 layouts per model across the same 94 fronts. There were zero invalid or overlapping rectangles in all six arms under the existing metric. This result is conditional on the supplied parsed structure. Draws from a single fit are correlated. None are a substitute for testing independent fits.

| Geometry | Rectangle IoU ↑ | Core IoU ↑ | X error ↓ | Y error ↓ | Original observed side error ↓ | Energy ↓ | Within-tree spread | Border accuracy ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v8.3 | .22570 | .51748 | .05369 | .03890 | .04352 | .03223 | .02350 | .85515 |
| Direct | .22342 | .51888 | .05095 | .04045 | .04277 | .03277 | .02158 | .84455 |
| Restart | .23129 | .51668 | .05163 | .03877 | .04289 | .03199 | .02204 | .85104 |
| Local | **.24646** | **.53944** | .04910 | .03648 | .04156 | .03195 | .01808 | .84954 |
| Double restart | .23084 | .52194 | .05280 | .03833 | .04289 | .03296 | .02104 | .86136 |
| Public → local | .24060 | .53235 | .04905 | .03717 | **.04057** | .03227 | .01810 | .84625 |

Local led the ordered curriculum in each of four successive blocks of three draws. Its IoU ranged from .2437 to .2519, versus .2378 to .2437 for public → local. The ordered curriculum did somewhat better on measured edges of the original forms. Accuracy on the fitted rectangles and accuracy on observed edges give different weight to field size, missing observations and tree-fitting error. On the limited table observations, local and ordered respectively scored .00737 and .00790 outside the cargo intervals, .02215 and .02634 outside the freight intervals. None of these means identifies a winner on every target.

### Holding the generated trees fixed

For each geometry model I crossed the same 255 requests with three frozen topology outputs, the release and the depth and owners models at seed 41. Up to two attempts were available per request and tree source. This is a different experiment from the three independently fitted topology seeds. It holds the proposed trees, per-attempt noise, shipment, edition, physical priors and rider generator fixed. The same renderer and unmodified fill procedure make the decision. It stops before OCR. Each column up to planned sheets requires all preceding conditions. The last three columns decompose the density-matched total by source.

| Geometry | Physical / 765 | Conserved | Also density | Also only planned sheets | Release trees / 255 | Depth / 255 | Owners / 255 |
|---|---:|---:|---:|---:|---:|---:|---:|
| v8.3 | 693 | 691 | 626 | 455 | 171 | 225 | 230 |
| Direct | 706 | 704 | 637 | 460 | 172 | 226 | 239 |
| Restart | 700 | 699 | 634 | 462 | 173 | 224 | 237 |
| Local | 703 | 702 | 634 | 464 | 173 | 224 | 237 |
| Double restart | 700 | 698 | 632 | 461 | 172 | 224 | 236 |
| Public → local | 705 | 704 | **638** | **466** | 173 | 226 | 239 |

| Paired difference | IoU with real trees, 95% interval | Conserved with requested density, percentage points and 95% interval |
|---|---:|---:|
| Local minus direct | +.02304 [.00390, .03945] | −.39 [−1.05, +.26] |
| Local minus restart | +.01517 [.00203, .02622] | 0.00 [−.78, +.78] |
| Public → local minus double restart | +.00977 [.00062, .02120] | +.78 [+.26, +1.44] |
| Public → local minus direct | +.01718 [.00562, .03073] | +.13 [−.52, +.78] |
| Public → local minus local | −.00586 [−.02559, .01814] | +.52 [−.13, +1.18] |
| Public → local minus v8.3 | +.01490 [.00007, .03353] | +1.57 [+.52, +2.75] |

For instance, local outperforms the supervised restart on reconstruction and ties on generated packet yield. Even its energy improvement against that control is just .000035 with a difference interval from −.001423 to +.001691. The public curriculum wins six joint outcomes over its restart control and one over direct. Its planned-sheet advantage over direct has an interval of −.92 to +2.48 points. This does not establish a practical advantage for a new release. These contrasts use the grouping procedure above. Reuse of validation fronts, choice among arms, limited independent groups and a single full fit per arm all constrain the interpretation.

### Did we learn to draw a narrower range of forms?

There are two distinct tests. On the same supplied tree the standard deviation of coordinates across fresh samples fell about 16% for local versus direct. Better single-target overlap can result from making more central predictions. We also measured how far **different** selected covers lie from each other using the [16 layout features](../../src/document_ocr/synthesis/flow_v8/evaluate.py). Divide by the training standard deviations, omit constants and average Euclidean distances across distinct pairs of pages. The 94 real validation covers score 5.565. The mix of requested designs differs and the validation split has only three sparse covers. This is a reference for scale, with no established optimal value.

To remove the effect of different selection decisions, keep a request only if all six arms select the same attempt and verify identical tree tokens. This leaves 213, 198 and 206 requests by tree source. The comparable all-survivor measurements, feature averages and movement quantiles are in [the dispersion file](spread.json).

| Same selected tree | v8.3 | Direct | Restart | Local | Double restart | Public → local |
|---|---:|---:|---:|---:|---:|---:|
| Release | 4.329 | 4.393 | 4.401 | 4.269 | 4.337 | 4.295 |
| Count and depth | 4.608 | 4.756 | 4.773 | 4.628 | 4.663 | 4.640 |
| Also outstanding owners | 4.758 | 5.094 | 4.862 | 4.923 | 4.905 | 4.895 |

Both auxiliary curricula give lower between-cover dispersion than direct on all three sets. The same direction holds if we include all physically selected covers. Neither measure establishes that a mode is missing or that greater dispersion would necessarily be more realistic. The samples may avoid implausible extremes. The numbers do show why unconditional promotion on mean overlap is unsafe. Check the distributions of space per role and printable capacity on fresh form families before preferring either curriculum for synthesis.
