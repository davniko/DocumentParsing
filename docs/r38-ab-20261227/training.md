# Stage B · The topology model's supervision and checkpoint score

The data recovery is described in the [compiler audit](compiler.md). This appendix checks which observations are actually used during optimization. The [Flow audit](parity.md) covers the second consumer. [Counts by split](counts.json) are from an independent traversal of the published files. The `front` key always means the staged front. Some secondary pages have a cover-like effective role, which explains the larger effective count in the manifest.

## Why a single count token was insufficient

A partially recovered header can mean that at least three tracks exist. A corroborated header with three named groups and no conflicting measurements can also supply a count of three. Treating every three as the target `K = 3` actively penalizes legitimate additional columns in the first situation. Using an unverified proposal when no count was observed can teach an unrelated heuristic.

The [shared resolver](../../src/document_ocr/synthesis/flow_v8/grammar.py) returns both the input shape and a loss constraint. A terminal count takes precedence. An absence control can suppress a track for conditioning. Only confirmed absence gives a point label. A lower bound remains a censored label even when the shape is corroborated by a second reading. An otherwise independently corroborated count supplies a point with its source distinct from V2. A proposal-only shape can be used as an input with no count likelihood. A missing count has its own token. The training dialect distinguishes a single-column observation, an observed zero and an unknown count. The generation policy can be narrower. Unsupported positive proposal sizes stay outside the active shape vocabulary. Inconsistent observed counts fail. Invalid conditioning strings can no longer silently request a different form.

| 1,564 training covers | Cargo | Freight |
|---|---:|---:|
| Positive point labels | 807 | 491 |
| Confirmed absence point labels | 0 | 410 |
| Lower-bound events | 383 | 106 |
| No count loss | 374 | 557 |
| Total events plus explicitly unscored positions | 1,564 | 1,564 |
| Within lower bounds, shape also corroborated | 358 | 101 |
| Within unscored positions, positive proposal only | 196 | 108 |
| Complete semantic orders | 990 | 511 |

The last three rows intersect the first four. These new objectives cannot be compared to raw old validation losses as a training improvement. The task has changed.

## Calculation

[Topology training](../../src/document_ocr/synthesis/flow_v8/topo_lm.py) now carries two constraints with the sequence through sampling and validation. After shifting targets for next-token prediction, each observed point gets one ordinary full-vocabulary cross-entropy term. Censoring at m contributes one negative log probability of the combined mass of the correct track's count tokens from m through seven. This leaves probability elsewhere costly while making any allocation within the allowed set equally valid. Log-sum-exp uses the entire vocabulary for normalization. The unknown count token is outside the event. Label smoothing applies to point labels only.

The same marginalization principle recovers structural evidence at an unnamed occupied region. It contributes one negative log probability of any deployable business leaf. Splits, spacers, stops and emitting the unknown marker are outside this event. The marker is retained in teacher-forced context. It remains banned in generated forms. On training fronts, 24,616 roles have a V2 grant, 15,662 are corroborated proposals, 3,301 have conflicts and 2,506 are unverified. The existing structural inputs still include unverified named proposals when supplied. This work does not promote them to V2 or resolve their identity. A comparison that separates their identity loss from their structural context belongs in the topology experiment. The [earlier hidden-label test](../r38-preclerk-20261227/transfer.md) cautions against replacing them with self-predictions.

**A second bug was in model selection.** The previous validation loop multiplied each batch mean by page count. The mean is over observed events and pages have different lengths and evidence. I replayed the frozen topology weights against all 175 B validation pages. The old reduction on the new objective reported .932523, .953949, .952067, .950915 and .952462 for batches of 1, 32, 48, 64 and 175. For the very same logits and labels, selection could depend on validation batch size. The corrected loop accumulates loss numerators and counts over the split. Every batch size gave .952462 to six decimals on 10,849 events. This leaves the training sampler and per-minibatch normalization unchanged.

## Independent checks

* The [tests](../../tests/test_flow_v8_stage_b_conditions.py) compare gradients and loss to direct sums over token probabilities with and without smoothing. They exercise confirmed absence, tentative zero and missing states, impossible inputs, shifted indices, occupied leaves and same-token/different-constraint minibatches. Separate controls cover invalid stationery arguments and file protections.
* I matched the two compilations by page and split. Each of the 3,389 records retained the same isolation identifier, cluster weight, tree and encoded body. Every sequence passed the syntax automaton. Every decoded pair of counts, constraint pair and padding tail agreed with the independent packed row. All training and validation isolation identifiers were disjoint. The changed shapes affect 119 training and three validation pages across all page types. I reran the [Flow checks](parity.md) on the final release after the compiler refinements. The 108,704 endpoint results and packer comparisons reproduced the preliminary build results.
* The training API requires count constraints explicitly. Caller code that constructs batches manually needs to carry them. A token alone cannot identify its allowed event. Inference still loads the same checkpoints.

## Cost and scope

The real sequence maximum was 157 tokens in train and 138 in validation. The previous packer ran attention over 224 columns in both. The new packer trims only globally unused right padding. The model's positional capacity stays 224. No token is truncated. On a single CPU thread, first 64 actual training pages, seed 350, default architecture in evaluation mode with gradients, median forward/backward over ten runs after warm-up was 4.779 s at entry and 3.157 s on B. Peak process RSS went from 2,652,956 to 2,240,408 KiB. Median initial packing over five passes was .560 versus .546 s. These measurements include the change of data and objective.

On the same GPU in an old, new, new, old sequence with 30 timed steps per process following five warm-ups, medians were 23.49, 17.31, 17.19 and 22.70 ms. Peak tensor allocation was 1,481 → 1,068 MiB. Peak host RSS in this GPU microbenchmark increased from about 1,255,000 to 1,338,000 KiB with the additional host-side evidence. An earlier concurrent replay gave about 35 versus 27 ms. Each pass zeroed gradients and checked finite loss and gradients. There was no optimizer run and there is no evidence here of a speedup for the entire learning job.
