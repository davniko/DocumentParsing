# Stage C · Simultaneous tree and geometry experiment

This test asks whether **one evolving state can create the tree itself and its spatial allocations at the same time**. The [shared transformer experiment](joint.md) answers a different question about sharing parameters between an autoregressive decoder and the existing geometry solver.

## Why the representation matters

The current [geometry implementation](../../src/document_ocr/synthesis/flow_v8/flow_model.py) centers each allocation vector and its Gaussian noise among children with the same parent. The parent array, number of children and axes all depend on the final tree. Constructing that input from a real tree during training and supplying it during a supposed free-generation test would give away the answer.

The [mixed experiment](../../scripts/flow_v8_mixed_feasibility.py) uses the reversible [DSL](../../src/document_ocr/synthesis/flow_v8/grammar.py) to avoid that dependency. Each body position carries one categorical symbol and one real number. A branch-open symbol, leaf or spacer carries the log share of its parent split minus the mean log share among its siblings. The root and each close symbol have zero as the endpoint. At the start every live position has independent Gaussian noise and a masked token on the generation path. The model sees position from either end, current symbols, current scalar state, time, path choice and supplied header controls. It has no parent, subtree, axis or sibling index input except what the visible symbols themselves imply.

Once the body is complete, parse it exactly, group child positions by their generated parents, and apply a softmax within each group. This removes the irrelevant common offset within siblings and yields positive shares that sum to one. Walk the tree in the unit square. No post hoc insertion of fields, axis substitution or closing of broken branches is allowed. All results are conditional on a supplied body length and header. The model did not learn to choose that length or the number of table columns. A fully self-contained model would still need these decisions and the print, appearance, frame and table heads.

[Discrete Flow Matching](https://arxiv.org/abs/2407.15595) motivates an absorbing mask source and conditional token prediction. [LayoutFlow](https://arxiv.org/abs/2403.18187) explores joint layout generation including both category and geometry. Here each token of the tree language has a categorical state and a companion continuous scalar. The prefix variant is our own blockwise reveal schedule. [Constrained decoding of diffusion LLMs](https://arxiv.org/abs/2508.10111) motivates testing the feasibility of the residual language before committing a symbol. We exploit the much simpler prefix and fixed-length case. [Branching Flows](https://arxiv.org/abs/2511.09465) offers a research direction for variable-length states through stochastic splits and deletion. It supplies no ready-made guarantee for our alternating axes, element ownership or mandatory roles.

## Controlled comparison

* Use the original B designated fronts only. This excludes all later sheets with questionable cover prompts. The 1,564 training fronts have median body length 69 and range 38–149. The 94 validation fronts have median 85.5 and range 42–130. Training and validation isolation groups are disjoint. Only 201 of 1,564 recorded training topologies pass the full semantic generation validator verbatim. In particular 1,308 contain at least one unidentified occupied leaf. Such an observation contributes the negative log probability of *any named leaf* at masked positions. The unknown marker itself is never a generation candidate. Supplying its observed location on the known-tree arm still reveals the presence of a compartment.
* Use a deliberately small CPU transformer, three pre-normalization blocks of width 64, four heads and feed-forward width 128, 138,999 parameters. Match initialization, page draws weighted by the original cluster sampler, time steps and Gaussian noise between a geometry-only arm and a simultaneous arm for each of seeds 41–43. Train for 2,400 updates of 16 examples, or 38,400 draws per run. Use AdamW with betas .9/.95 and default decay .01, warm up during the first 5% of updates to .0003 then cosine-decay to one tenth. Limit gradient norm to one. Use the final state with no checkpoint selection. The control uses exactly the same network and receives the known tree throughout training.
* For each simultaneous training example choose one of three paths uniformly. The random path independently reveals each position with probability t. The prefix path reveals the first floor(t × length) positions. The supplied-tree path exposes all tokens. Time is drawn uniformly over the 24 left endpoints 0, 1/24, …, 23/24. Interpolate each scalar as (1 − t) × noise + t × target. Train the velocity against target − noise over all live positions, including zero endpoints. Add the event loss averaged over masked random positions and the next prefix block. Supplied-tree examples have no token loss. Longer masks therefore contribute more token events than short prefix blocks.
* The [sampler](../../scripts/flow_v8_mixed_sample.py) uses 24 explicit Euler steps. For independent reveal, draw one arrival time per token. For prefix reveal, advance by the next block at each step. The model predicts all positions of the current block together. Compare raw random, raw prefix, and constrained prefix with common Gaussian and per-position Gumbel draws from untempered logits. Each seed uses 144 cluster-weighted, distinct training rows as sources of admissible headers and body lengths only, with no supplied body symbols, coordinates or true parents. There is one attempt. These controls are an easier task than choosing the length and table counts from a deployment request.
* For constrained prefix generation, intersect the production grammar with the lengths achievable by the remaining nested branches. An extra leaf costs one slot. An additional branch costs one open symbol plus an attainable completion of that child frame. The feasible completion lengths of the current frame include a close symbol and enough additional children to reach the minimum arity of two without exceeding 24. Combine the current frame and all its ancestors, and forbid any next symbol leaving an impossible residual length. Keep the existing depth, alternation, role caps and spacer rules. The length calculation concerns structural feasibility. It does not force any missing business roles. Count exhaustion as failure.
* For a known tree, solve the scalar trajectories with matching Gaussian draws 370–372. Evaluate corresponding field intersection-over-union by averaging within page, then across pages and draws. Compare against equal child shares and a separately trained geometry-only network. Use the same unit frame on every page, exactly isolating the allocation task. Absolute scores cannot be compared to experiments that must additionally predict the page frame.

## Replication and interpretation

Run from the repository root in the training environment with source imports available. The destination must be new. Model snapshots and the full per-page diagnostic remain private. The sampler reads the same compiled source and checks that every pair has the same training index hash. Training always uses the designated B front pages.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
synth="$HOME/.local/share/venvs/documentparsing-synth/lib/python3.12/site-packages"
export PYTHONPATH="$PWD:$PWD/src:$PWD/scripts:$synth"
data=artifacts/flow_v8/dataset_r38_stage_b
out="$HOME/.local/share/documentparsing/checkpoints/r38-stage-c/mixed/replication"
python scripts/flow_v8_mixed_feasibility.py "$data" "$out"
python scripts/flow_v8_mixed_sample.py "$data" "$out"
python -m pytest -q tests/test_flow_v8_mixed_feasibility.py
```

The measured run used `mixed/paired`. The [eight tests](../../tests/test_flow_v8_mixed_feasibility.py) passed. They cover ratio reconstruction including nested splits and spacers, class marginalization, exact capacity near depth and branching limits, malformed bodies, actual sampling with short and impossible lengths, finite gradients for both training paths and remapping of source region indices. This is a separate experiment. It does not change model defaults, training labels, the production sampler or the renderer.

Three interpretation checks narrow the conclusions.

* Run the very same grammar against the untrained model at each seed, using paired noise and control draws. This isolates what syntax and positivity alone can achieve.
* Replay all 94 validation forms along the training interpolation with the **correct underlying continuous endpoint and correctly revealed tokens**. At a fixed time, greedily propose all remaining tokens in one pass. This diagnosis intentionally supplies additional information. It measures how quickly small local errors destroy a valid structure, independently of compounded sampling errors.
* For the known-tree comparison, additionally replace every occupied name with the unidentified occupied marker, preserving all branches, spacers, sequence length and header controls. This is an out-of-distribution sensitivity test. It cannot establish the quality of a model pretrained without role labels.

## Measurements

[Per-seed results, data digests and control counts](mixed.json) contain all attempts. The original source leaf indices follow region order, whereas the decoded grammar numbers leaves in traversal order. The round-trip test recovers that correspondence from the integer source mapping, checks every observed role, then compares coordinates. It never uses nearest-box matching.

* Train has 1,564 fronts, 1,560 needing index alignment. Maximum normalized corner deviation was 2.66e-08.
* Val has 94 fronts, 94 needing index alignment. Maximum normalized corner deviation was 2.16e-08.

### Given the correct tree

| Initialization | Equal shares | Geometry only | Mixed model | Geometry only, unnamed | Mixed model, unnamed |
|---|---:|---:|---:|---:|---:|
| 41 | 0.16908 | 0.11363 | 0.11499 | 0.11277 | 0.11369 |
| 42 | 0.16908 | 0.11440 | 0.11380 | 0.10995 | 0.10998 |
| 43 | 0.16908 | 0.11476 | 0.11419 | 0.11112 | 0.11149 |

Mean known-tree IoU was 0.11426 on the geometry-only network and 0.11433 under the simultaneous objective. These are development results on the same 94 fronts repeated across draws.

### Reconstructing missing symbols

Each row aggregates the same 94 fronts over three model seeds. The two accuracy columns concern hidden positions only. The first takes the single most likely token and evaluates its structural class. The second sums probabilities of all named leaf classes first. The whole-body columns use the single-token predictions, combined with the correctly visible positions. Exact structure ignores the business names.

| Fraction of path elapsed | Hidden positions | Correct structure | Pooled leaf mass | Correct names on identified leaves | Syntactically valid / 282 | Exact structure / 282 |
|---|---:|---:|---:|---:|---:|---:|
| 0/24 | 23,640 | 27.5% | 40.6% | 1.0% | 0 | 0 |
| 6/24 | 17,703 | 28.3% | 40.9% | 1.1% | 0 | 0 |
| 12/24 | 11,886 | 31.1% | 43.3% | 2.5% | 0 | 0 |
| 18/24 | 5,955 | 37.0% | 46.5% | 3.8% | 0 | 0 |
| 21/24 | 2,907 | 40.6% | 50.9% | 5.3% | 0 | 0 |
| 23/24 | 978 | 42.6% | 52.8% | 6.7% | 45 | 41 |

### Starting from all masks and noise

The sampling panel draws from the 1,196 training rows with admissible headers. A field marked unknown in a permitted header stays unknown. Every column below retains the original denominator of 432 attempts, with different random panels per seed and paired controls within seed. Positive means in-frame positive-area leaves within model node capacity. Semantic acceptance includes the generation grammar and the standard semantic validator. The compartments column adds the packet-level compartment check. The joint column also requires the requested density.

| Sampler | Syntax | Positive | Density | Semantic | Compartments | Joint |
|---|---:|---:|---:|---:|---:|---:|
| Random reveal | 0 | 0 | 0 | 0 | 0 | 0 |
| Prefix | 0 | 0 | 0 | 0 | 0 | 0 |
| Constrained prefix | 432 | 432 | 231 | 57 | 29 | 12 |
| Constrained prefix, untrained | 427 | 427 | 78 | 20 | 4 | 2 |

| Mixed model, constrained prefix | Semantic | Compartments | Joint | Median smallest leaf area, reference | Generated |
|---|---:|---:|---:|---:|---:|
| 41 | 21 | 9 | 1 | 0.0031522 | 0.0000362 |
| 42 | 17 | 7 | 2 | 0.0029447 | 0.0000500 |
| 43 | 19 | 13 | 9 | 0.0031326 | 0.0000605 |

The constrained path changed 13,440 of 33,390 sampled choices (40.3%) at their actual prefixes. Of these, 7,927 violated structural rules, 3,872 were unavailable named leaves under the current prefix and policy, and 1,641 were otherwise admissible symbols that would strand the remaining length. These are conditional interventions within the constrained trajectory. They are distinct from edit distances to raw prefix samples.

The validator found 253 detached cargo headers. The compartment check found 80 missing cargo canvases and 69 missing bill references. These errors overlap. Very small fields are another independent warning about physical usability. Measurement uses area as a fraction of the unit frame, without page margins, content or actual typography.

### Cost

Each arm saw 1,556, 1,556, 1,560 distinct pages across the respective three matched runs. Mixed training took 283.1 seconds summed across seeds and geometry-only training 295.9 seconds. Peak process RSS was 917.7 MiB in training and 1017.2 MiB during evaluation. Other workloads were active. The timings are descriptive and carry no speed claim.


Evaluation took 175.64 seconds including loading, inversion checks, untrained controls and all inference. The six training runs plus this evaluation used CPU only, with three computational threads per process, run in sequence.

## What we learned

* **The representation is sufficient to transport the data. Learning the relationships is the failure.** The joint slot encoding recovered all fitted cover geometries and role assignments to float32 precision. Yet the first illegal structural transition in raw generation had median zero-based position 4–5 across the seeds. Independent reveal first broke on an illegal split in 209/432 samples, on a close in 104, on a spacer in 71 and after a premature root completion in 48. A prefix reveal schedule alone produced 202, 109, 65 and 56 respectively.
* Bad early samples are only part of the issue. Even when given the correct surrounding symbols and continuous path state seven eighths of the way through, one-pass greedy completion produced zero complete valid trees. At 23/24 the fixed mask happened to leave two validation trees completely visible per seed. Removing those six trivial successes leaves 39/276 valid and 35/276 exact structures. This probe uses a single greedy completion of all remaining symbols. It does not measure a multistep sampler started at those times.
* **A valid parse offers weak evidence of a learned form.** The untrained model completed 427 of 432 grammatically constrained draws with positive rectangles. Its five other draws exhausted the supported choices. All 432 trained outputs in that arm were valid and positive. Yet the median smallest field area was roughly 52–87 times smaller than the corresponding panel's reference median, depending on seed. The most direct failures are broken cargo header and body relationships and incomplete role sets. A positive area test alone misses both.
* The geometry-only and simultaneous scores differ by less than .0001 on average with mixed directions across initializations. Both lost to equal shares on this paired correspondence measure. This isolates a weak allocation baseline even before errors in tree prediction. A stochastic model is penalized when a valid alternative layout differs from the specific reference, so the ranking measures correspondence. Perceptual realism is a separate question. The small change after withholding all business names is also consistent with limited use of role information.
* **Current decision.** Retain explicit structured generation and dedicated, tree-aware geometry. This trial rules out adopting this small joint model. It cannot rule out every shared or larger joint architecture. Training was deliberately small, prefix events were outnumbered by random-mask events, and the model lacked native tree-attention features. A defensible next mixed trial would generate valid parent groups with child budgets, then learn role placement and continuous shares jointly inside those groups. It should beat the known-tree equal-share control, preserve cargo attachment and usable field sizes, and pass the same deployment request panel without a supplied body length before an integrated comparison. Simply adding arbitrary mask positions or grammar constraints alone has no supporting evidence here.
