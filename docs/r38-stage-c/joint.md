# Stage C · Sharing one transformer between layout syntax and geometry

## What unification can mean

A form can be sampled from a single joint distribution by first sampling the tree given the form requirements and then the coordinates given that tree and those requirements. The factorization itself loses no probability information. The quality of the learned conditionals and the representation passed from one to the other determine what that system can reproduce. For example, an unmodeled issuer convention could govern **both** the grouping of address fields and the space allocated to signatures. The geometry stage can use details of the sampled tree, but information that the tree and its controls omit remains unavailable. Sharing weights alone cannot supply such a missing condition.

Two distinct experiments follow. One can give both tasks the same transformer and still use an exact tree grammar followed by a geometry solver. One can also try to generate discrete structure and continuous placement together in the same evolving state. This appendix tests the first intervention while retaining both task objectives, including all table and appearance heads. A simultaneous mixed flow has different risks.

* [READ](https://arxiv.org/abs/1909.00302) learns a recursive representation of document layouts. It supports exploring hierarchy. A tree is useful for describing grouped elements, independently of whether weights are shared.
* [Transfusion](https://arxiv.org/abs/2408.11039) combines next-token and diffusion training with causal and bidirectional attention. This motivates our two modes. We use tree-aware conditional Flow and two evaluations of the shared matrices per training example, with an extra detached evaluation when self-conditioning is drawn. Our inputs are separate tensors with a common structure, unlike the interleaved text and image sequence in that work.
* [LayoutFlow, §§4–5](https://arxiv.org/pdf/2403.18187) puts categories and coordinates into a padded continuous state using analog bits. Its main RICO and PubLayNet experiments discard layouts over 20 elements. Counting occupied leaves in the B files, **1,538 of 1,564 training fronts** and **91 of 94 validation fronts** exceed 20 even before adding spacers and internal nodes. The task also requires exact grouping, complete tree closure, valid cargo header attachment and consistency between cells and tables. Its flat layout results provide no estimate of success under those constraints.
* [Discrete Flow Matching](https://arxiv.org/abs/2407.15595) provides an alternative to continuous category embeddings. A categorical process would still need to communicate which children share a parent to the continuous part of the current solver.

A direct probe counted parent-index vectors on the 3,214 B training examples. They have 102 distinct node counts from 1 to 114, and 2,392 distinct parent assignments. **3,198 pages** share their exact length with at least one different parent assignment. Even a lookup that memorizes the modal parent assignment for each length and scores on the same training pages matches only 655. This is a diagnostic of the information in length alone. It places no upper bound on a model given additional features. It matters because the current [Flow implementation](../../src/document_ocr/synthesis/flow_v8/flow_model.py) centers noise and velocity within sibling groups and computes tree attention and subtree features from step zero. Feeding the real parents into an ostensibly free simultaneous generator would reveal part of the target.

## Controlled test

The [training script](../../scripts/flow_v8_joint_trial.py) instantiates a four-block, 128-wide, four-head model with feed-forward width 512 for each mode, matching the size of the [earlier small Flow pilot](../r38-preclerk-20261227/transfer.md). It shares the query, key, value, attention output and both feed-forward transforms, including biases, in every block. The independent arm starts with exact copies of those weights from the causal initialization. Embeddings, dropout, normalization, time modulation, tree attention biases and output heads remain task-specific. The paired model has 1,342,468 trainable parameters against 2,133,508 separate, saving 791,040 or 37.1%. This comparison matches per-mode width and compute. Separate trunks have more unique capacity.

Each arm sees 800 updates × 32 pages with the same cluster-weighted draws from B. Pair seeds 41–43, capture the draw hash and reverse the order for the middle seed. The topology path uses [Stage B event likelihood](../r38-ab-20261227/training.md) with .02 smoothing on point observations. The geometry path keeps [Stage B feasible endpoints and masks](../r38-ab-20261227/parity.md). Add the two existing scalar losses at unit weight. Both arms share one optimizer schedule and a global gradient norm limit of one. Use fused AdamW with betas .9/.95 and decay .01, linear warmup over 40 steps to .0003, then constant. Evaluate the final step without EMA or checkpoint selection. On the shared arm, every 40 steps record the two independent gradients on just the shared parameters before summation and clipping. These observations measure the training intervention, including any imbalance in the original scales.

The [evaluation](../../scripts/flow_v8_joint_evaluate.py) separates three questions.

1. Can the model predict a held-out cover sequence given its correct prefix at each position? Use event-weighted negative log likelihood with censoring, on the 94 designated B validation fronts from 54 isolation groups.
2. Given the real tree, can each arm place its fields? Use the [existing evaluation](../../src/document_ocr/synthesis/flow_v8/trainer.py), matching 24-step Heun draws 370–372 across all arms. Compute mean intersection-over-union per corresponding leaf, then page, then draw against the resolved tree target. Contacts are already strongly constrained by a given tree. Score independently supervised border and cut heads on the first draw. Only 25 cut measurements are scored.
3. Given just the requested conditions, can each arm propose useful covers? Reuse the [topology panel and incremental decoder](../../scripts/flow_v8_count_sample.py) with the 255 replay prompts and 144 style, grid and density stress prompts. Both arms use the ordinary causal model without an exact field total. Draw twice per request, temperature .92 and nucleus .95. Screen with the ordinary grammar, semantic validator and packet compartment checks. Place every surviving topology with **both** geometry models. The [placement procedure](../../scripts/flow_v8_stage_c_placement.py) fixes the random stream by request and attempt independently of acceptance and tree length, fits physical priors on training fronts only and records raw and physically adjusted hard errors. Retain the requested density as a separate outcome. A preferred second attempt must pass hard checks and have fewer soft warnings than the first passing attempt. These are isolated front-page screens, with no secondary generation, printing, Clerk, OCR or extraction.

## A measured gradient imbalance and a controlled intervention

At seed 41, the shared model's cover likelihood deteriorated while mean rectangle IoU barely changed. On all 20 training probes, the Flow gradient over shared parameters had greater norm than its topology counterpart. The median ratio was 9.67 and median cosine was −.0004. A nearly orthogonal pair with those lengths has a sum pointing mostly along the longer vector. Frequent directly opposing gradients were **not** established. Adam's adaptive moments can change the eventual update, so gradient scale alone could not explain the observed performance.

This led to a third arm. Its design was chosen after the first comparison, before training the balanced models. It is inspired by the motivation of [GradNorm](https://proceedings.mlr.press/v80/chen18a.html) and the equal-projection idea in [Towards Impartial Multi-task Learning](https://openreview.net/pdf?id=IMPnRXEWpvr). This is a local two-task intervention with an explicit norm constraint. It does not implement either paper's full training procedure.

For each matched batch, let a and b be the two flattened gradients over the **shared** matrices. Compute u = a / ‖a‖ + b / ‖b‖. Replace their sum by u × ‖a + b‖ / ‖u‖. If a task has no influence on those matrices, keep the original sum. In particular the geometry gates initialize closed. A disconnected graph or a directionless bisector between two nonzero opposite vectors stops the experiment. No validation labels enter this balancing rule.

The new vector has equal alignment with each unit gradient. It has exactly the original sum's norm in real arithmetic. Since all other gradients stay unchanged, the global norm and the global clipping factor also stay unchanged **at the same weights and on the same batch**. This isolates the direction before Adam more closely than multiplying a whole task loss by ten, which would also rescale the task-specific heads. Later weights and the optimizer history will differ. Match all three seeds, sampling, training steps, validation and free draws. This arm evaluates its own paired topology and geometry together.

## Checks and reproducibility

* [Regression tests](../../tests/test_flow_v8_joint_trial.py) cover exact initialization, shared gradient accumulation, count ambiguity, incremental versus full logits on the shared backbone, common placement noise, the balancing formula and failure on disconnected gradients. A separate five-step fused CPU run used the first 32 B training records and began with a closed geometry gate. All losses and gradients were finite.
* In an alternating single-thread CPU test on the first eight B validation covers, 22 pairs with matched random streams gave identical training losses on shared and independent paths with untouched weights. Excluding two warmups, median forward/backward time was 340.7 ms separate and 355.3 ms shared. The interquartile ranges were 323.0–449.3 and 316.9–424.7 ms. Peak process RSS for the combined test was 880,484 KiB. This isolates the shared calls from GPU contention. Both still execute a full forward pass per mode.
* Another 22 paired evaluations on the shared seed-41 endpoint checked that balancing preserved the preclip global norm and the clipped gradients on the position embedding and global state projection to relative tolerance 1e−5 and absolute tolerance 1e−7. Median backward-inclusive time over the last 20 pairs was 324.0 ms ordinary versus 333.8 ms balanced. Interquartile ranges were 300.3–376.3 and 307.9–373.7 ms, respectively. Combined peak RSS was 892,280 KiB. Both tests include gradient clearing and exclude optimizer steps.
* These short runs use B as published. Designated cover and effective page-role labels differ on some secondary sheets. This experiment holds that choice fixed between arms. No new release or serving weights are written. For a simultaneous discrete and continuous alternative see the separate [mixed-flow trial](mixed.md).

From the repository root in the training environment, use the Stage B release as `$T`, a **new** local output parent as `$C`, and the A/B request archive as `$AB`. The evaluator checks the training split hashes and uses the two traces in this order.

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python scripts/flow_v8_joint_trial.py "$T" "$C/paired"
python scripts/flow_v8_joint_trial.py "$T" "$C/balanced" --balanced
for seed in 41 42 43
do
  python scripts/flow_v8_joint_evaluate.py "$T" "$C/paired" "$seed" \
    "$AB"/{replay,shipped2}/disposition_trace.jsonl
  python scripts/flow_v8_joint_evaluate.py "$T" "$C/balanced" "$seed" \
    "$AB"/{replay,shipped2}/disposition_trace.jsonl --balanced
done
```

## Which part changed with sharing?

**Sharing the transformer matrices damaged topology much more than conditional geometry in this screen.** Compute the unsmoothed validation NLL over 8,089 scored events, including the partially observed cases. On the same logits, count exact argmax agreement over 2,641 named leaf targets and separately over 5,056 open, close, spacer and end tokens, using the original sequence prefix and the full vocabulary. Named inputs include the published structural proposals. Neither the accuracy nor the event loss is a human assessment of label truth.

| Separate → shared | Seed 41 | Seed 42 | Seed 43 | Mean |
|---|---:|---:|---:|---:|
| Held-out cover NLL ↓ | 1.422 → 1.631 | 1.456 → 1.638 | 1.415 → 1.642 | 1.431 → 1.637 |
| Named leaf accuracy ↑ | 31.5 → 22.8% | 33.3 → 21.7% | 35.8 → 22.5% | 33.5 → 22.3% |
| Syntax accuracy ↑ | 70.9 → 64.6% | 69.0 → 67.4% | 69.4 → 64.8% | 69.8 → 65.6% |
| Corresponding IoU ↑ | .09050 → .08995 | .08761 → .08629 | .08795 → .08627 | .08869 → .08750 |
| Core field IoU ↑ | .24853 → .24020 | .23517 → .23599 | .25367 → .24834 | .24579 → .24151 |
| Requested replay trees passing semantic and compartment checks ↑ | 59 → 21 | 35 → 9 | 62 → 14 | 52.0 → 14.7 |

For a group sensitivity check, re-evaluate all 94 fronts on CPU. Average the page-level NLLs within each isolation group, then weight the 54 groups equally. The separate mean was 1.426 against 1.632 shared. The shared arm won just 1, 2 and 2 groups respectively across the three seeds. Tiny differences in CPU versus GPU reductions do not account for this contrast. Geometry itself did not collapse. The supplied-tree valid rate was 100% in both arms. Average border accuracy was 79.52% versus 79.21%. Average cut L1 was .08989 versus .08486, favoring sharing on a small set. Geometry gradient norm dominated at **60/60** probes with per-seed median ratios 9.67, 9.14 and 9.90. Every measured cosine was between −.008 and .013.

### Crossed placement

The table counts successful first proposals out of the **original 765 replay requests**, comprising the same 255 prompts repeated across three training seeds. A proposal must pass semantic and compartment checks before placement. The final two columns select among two draws using the same acceptance and warning rule. Density is checked after selection, never used to break a tie.

| Topology | Geometry | Required compartments | Also matching density before geometry | Raw hard pass | Adjusted hard pass | Adjusted and matching | Two-try hard pass | Two-try and matching |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Separate | Separate | 156 | 69 | 29 | 57 | 28 | 115 | 58 |
| Separate | Shared | 156 | 69 | 25 | 54 | 27 | 111 | 54 |
| Shared | Separate | 44 | 14 | 7 | 15 | 7 | 27 | 16 |
| Shared | Shared | 44 | 14 | 8 | 14 | 7 | 27 | 16 |

The generator fails upstream. On separate versus shared topology there were 364 versus 534 missing-core errors, 203 versus 283 missing positive freight owners and 128 versus 150 detached headers. Errors can coincide. A different geometry model has little chance of helping when valid roles are already missing. Both small arms struggle on dense requests, with zero valid and density-matching dense proposals on the replay first draw. Both are well below what an operational model must do. This comparison tests the effect of sharing at a small fixed schedule. It cannot rank either short model above the current deployment baseline.

The separate and shared native pairs also passed 66 and 16 of 432 stress requests at the topology stage, 24 and 3 after hard placement and 12 and 1 while also matching density. Hard placement with two draws yielded 54 and 7. Exact body uniqueness within the first-draw passes in each arm, panel and seed was 100%, excluding the control and table prefix. The low hard-pass counts coexist with high diversity, so this check establishes no quality threshold.

The gate changed during training. Seed 41 was rerun on the final gate, preserving the original results separately. All 1,596 first/second token sequences and pre-placement errors were identical between those evaluations. Across both attempts, both panels and all four pairings, each post-physical rejection list equaled the previous one with the obsolete notify-row rejections removed. Those were the sole blocking reason in 9, 6, 3 and 3 additional proposal evaluations respectively, in table order. The three seeds all use the revised gate hash in the final totals.

### Did equalizing the two shared gradient directions help?

It recovered much of the lost signal. It did **not** show a consistent win over keeping two separate sets of weights. The balanced arm has exactly the same number of parameters as ordinary sharing.

| Final measurement | Separate | Shared | Balanced shared |
|---|---:|---:|---:|
| Event NLL, lower is better | 1.43090 | 1.63729 | 1.47238 |
| Named leaf accuracy | 33.52% | 22.34% | 32.46% |
| Structural token accuracy | 69.80% | 65.59% | 68.12% |
| Corresponding IoU | .08869 | .08750 | .08651 |
| First replay trees passing requirements / 765 | 156 | 44 | 179 |
| Also matching density | 69 | 14 | 90 |
| Raw hard pass with own Flow | 29 | 8 | 40 |
| Adjusted hard pass | 57 | 14 | 64 |
| Adjusted hard pass also matching density | 28 | 7 | 29 |
| Two-try hard pass | 115 | 27 | 116 |
| Two-try hard pass also matching density | 58 | 16 | 53 |
| First stress trees passing requirements / 432 | 66 | 16 | 106 |
| Stress adjusted hard pass also matching density | 12 | 1 | 12 |
| Stress two-try hard pass also matching density | 25 | 2 | 24 |

Balanced NLL was 1.478, 1.477 and 1.463. Each improved over ordinary sharing, each trailed the independent control. Of the 54 validation groups, just 3, 11 and 4 had lower mean loss with balancing than with separate weights. Every arm saw the same index draw digest per seed. The balancing formula used only the current training gradients. It reduced the **mean excess NLL from sharing** by about 80%. That supports unequal training influence as a real contributor for this architecture and schedule. No conclusion that the balance is optimal follows.

The extra replay trees showed fewer core omissions (293 versus 364 independent) but more detached headers (174 versus 128). Hard pass with density over two draws was 10, 22 and 21 on the balanced arm, against 18, 12 and 28 separate. The direction flips by seed. The first-try count of 29 versus 28 means one more success over the same modest panel repeated three times. The independent model has the better corresponding IoU at each seed, but neither result is a competitive full-size geometry run. A realism claim needs more than an improved small-model likelihood or a compact checkpoint.

**Decision.** Retain the separate topology and geometry models for the quality baseline. Sharing is feasible and worth remembering if parameter storage becomes a first-order constraint. At this scale it has no demonstrated quality advantage. The two computations and autoregressive decoding remain necessary in this design. If a later test targets a missing shared *property* such as the specific way an issuer groups fields and allocates space, expose that observation or a common latent variable to both paths, then compare against the **same** control made available to two independent models. Otherwise a conditioning gain could easily be misattributed to unification.

## Audit record

The [aggregate artifact](joint.json) includes the data hashes, all six gate hash checks consolidated into one value, nine runs with sample hashes, timing and GPU measurements, teacher-forced scores, individual gradient observations and per-seed free-screen counts. In each panel, `passes` counts first attempts with no topology errors, `requested` is the subset matching the density, and `unique` counts distinct token bodies in those passes. Nested arm keys identify the geometry weights. `physical_match` and `two_match` count accepted proposals matching density out of the original request population. No second-only failure is allowed to remove a first-draw success from the two-draw pool. A better warning score can change the selected density. Error counters are occurrences and can overlap. The original source documents and private request data are excluded from this artifact.

The training command initially terminated by signal during independent seed 42. The three finished checkpoints were kept. The interrupted arm was rerun from its initial seed with the same verified data hashes and training function. The interrupted state contributed no outcomes. Repeated GPU training was not bit-identical. At step 100 the two unrounded topology losses differed by .0000017 and geometry by .00022, with larger differences later. The controls align seed, batch draws, architecture and objectives. They do not enforce deterministic CUDA kernels.

| Training step loop on the shared machine | Seed 41 | Seed 42 | Seed 43 | Peak tensor memory |
|---|---:|---:|---:|---:|
| Separate | 144.8 s | 189.7 s | 229.9 s | 950.2 MiB |
| Shared | 190.3 s | 164.5 s | 267.5 s | 971.7 MiB |
| Balanced shared | 201.9 s | 125.1 s | 150.0 s | 971.7 MiB |

These durations exclude validation and include the shared-arm gradient probes. Other training and OCR workloads overlapped unevenly. They cannot establish a speed advantage for either mode. The shared parameter savings did not reduce peak training tensor allocation with probes enabled. Crossed placement took 61.8–115.8 s per seed on one CPU thread with peak RSS 1,032,804 KiB. Native balanced placement took 36.6–46.1 s with peak RSS 973,104 KiB and fewer combinations. Seven targeted tests and six existing Stage 1/2 tests passed. Ruff formatting and lint checks passed for the two scripts and test file. The experimental scripts leave the production models and runtime unchanged.
