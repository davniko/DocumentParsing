# What the topology samplers can actually reproduce

[Back to the independent V8 review](../r38-flow-v8-independent-cross-check-2026-12-24.md) · 24 December 2026 · Local methods and aggregate results

## Method and scope

This CPU audit replays 1,449 compiled covers in 301 isolation groups, with 1,371 train and 78 validation examples. These are historical encodings, including potentially mistaken roles and uncertain track observations. The audit measures support of that data representation. It cannot certify true blank forms or unseen rider or legal page layouts. No new training or paid calls were made.

I ran the original V8b attachment function and reproduced its reported 1,363 matches and 56,771 observed border sides. I used the resulting track counts, which does not independently establish the identity of a matched form. I executed the prototype sampler's allowlists and stack updates with each real next token replacing the random draw. Any blocked token proves that exact sequence unreachable. Continuing after the first rejection diagnoses overlapping causes. Actual sampling with model logits and nucleus filtering can only reach a subset of the grammar's support.

| Test | Possible | Impossible | Impossible share |
|---|---:|---:|---:|
| V8a with its original counts | 106 | 1,343 | 92.68% |
| V8b with attached counts | 22 | 1,427 | 98.48% |
| V8b training | 21 | 1,350 | 98.47% |
| V8b validation | 1 | 77 | 98.72% |
| V8b allowing any permitted column counts | 124 | 1,325 | 91.44% |
| V8b changing sampler length alone to 224 | 22 | 1,427 | 98.48% |

Only nine groups contain any exact V8b match. Even if a different slicing tree could represent the same geometry, 1,240 covers (85.58%) violate a constraint on the role multiset, vessel combinations, freight presence or column counts. That lower bound falls to 865 (59.70%) ignoring both count tokens and 775 (53.49%) also ignoring freight presence. These bounds retain the observed semantic labels.

## Causes and the proposed length change

- The current V8b mask rejects a leading spacer on 1,139 forced prefixes, a repeated split axis on 987, direct cargo children of a horizontal split on 327 and deep horizontal party placement on 221. There are 25 horizontal roots. Counts overlap. Combining adjacent same-axis splits with multiplied ratios preserved all leaf and spacer frames to within 1e-12, yet increased exact reachability only from 22 to 35. This test precedes any downstream ratio clipping.
- On 765 covers at least one purported singleton repeats, including signature on 301, freight payable on 128 and logo on 126. Nineteen mix a combined vessel and voyage role with a separate vessel or voyage. Those 19 comprise 14 with separate vessel, three with separate voyage, and two with both. This is a semantic review queue. Counting compartments alone does not establish whether the fields are equivalent.
- Cargo counts outside 4–6 exclude 559 covers and freight counts outside the allowed set exclude 250, with 702 affected in total. The encoder has 169 zero cargo counts and 191 zero freight counts when freight is requested. Incomplete evidence can yield zero. Treat unknown count separately from observed absence. Also, 163 covers marked without a freight table contain a freight-charges role. Fifty have a panel kind, while 85 actually carry a table kind and need reconciliation.
- Full sequences average 85.31 tokens, median 80, maximum 179. Twenty-eight exceed 138 and three exceed 160, two train and one validation. The sampler reserves closing budget, affecting 45 examples. Increasing its limit alone to 160, 224 or 512 changed no acceptance. Raising the model context alone would leave the sampler's literal 138 cap untouched. The training slice is separately capped at 160. A density condition was never tested here.
- Eight covers reach depth seven, 498 have more than 11 children somewhere, and six exceed 16. The prototype clips sibling position to 15. It clips depth to seven even in the geometry traversal. Keep actual traversal depth independent of embedding indices. Do not equate hitting a limit with satisfying obligations. A legal forced-prefix counterexample is a vertical root with 11 generic static leaves. It closes without core roles, even when freight is requested. The decoder also accepts missing end tokens and trailing junk in this test.

## Compositional sampling and novelty

The codec and tree helper agree on all 1,449 ordered signatures. They encode axes, role labels, nesting and spacers, omitting ratios, column counts, style and freight settings. There are 1,288 distinct exact training signatures. Even changing all permitted count tokens and the freight flag, only 82 are reachable by the V8b mask. An exact training collision is therefore a weak memorization test for the learned sampler.

For the band sampler I exhaustively matched each root's ordered children against indexed candidate bands, requiring the actual port, role, vessel, and footer checks. Before rejecting training matches, its bank can reconstruct 1,024 training trees, 498 with their encoded column counts, and zero of 78 validation trees. The explicit training-signature veto then makes all original encodings unreachable. That guarantees exact novelty against training without establishing distributional novelty.

Replaying seed 804 for the 78 requested controls gives 78 different exact signatures, all unseen. Collapsing same-axis runs and removing spacers gives one training match. Ignoring role labels too gives two. The same 78 trees feed the fresh and edit variants. One sample reuses a donor record, 64 use multiple bands from the same isolation group, and 11 draw entirely from one group. In 44 samples a role in the singleton list repeats within a band. Two samples have two cargo headings and one lacks a heading. The cargo-order evaluator compares only the first pair where both exist, so its score skips that omission.

A constructive counting check supports the million-combination claim for raw topology. I fixed band lengths to 3, 2, 2 and 3 root children with a freight footer. Fixed boundaries make concatenation of distinct band signatures injective. Counting compatible signature combinations grouped by role sets gives 83,993,774 before subtracting at most 1,288 training matches. Of those combinations, 186,816 violate the vessel exclusion because the check runs before including the footer. Restricting the existing sampler to the three freight footers carrying vessel roles reproduced a conflict. That targeted test estimates no natural frequency. Checking internal multiplicity, requiring a single heading in the cargo band and checking vessel roles after every band still leaves 46,043,576 combinations in this slice. These are counts of syntactic possibilities, with no PDF, visual quality or privacy guarantee.

## What to test before retraining

A diagnostic grammar admitting both axes, observed spacer placement, repeated labels and encoded count values, decoupling freight panel from table, and allowing the measured depths and fan-out accepted 1,428 covers in 295 groups. It retained vessel exclusion and required core roles, leaving 19 vessel conflicts and two missing-core covers. This is a coverage ceiling for that experiment. Permissive masks alone would allow unvalidated layouts.

Separate reversible syntax from generation policy. Require complete parse, explicit termination, lossless geometry replay and a reason for every unsupported example. Resolve repeated roles and unknown counts under observed physical evidence. Enforce required roles and vessel consistency on the complete tree, tracking multiplicity through nested bands, and fail explicitly if remaining budget cannot satisfy them. Report first draws, rejections and accepted samples separately. Evaluate exact and normalized novelty, nearest neighbors against the full eligible bank, donor and group concentration, and conditional count fidelity on genuinely held-out groups. The prototype exposes two cover styles and a freight switch. Support for other page roles, direct count requests and density control remains unproven.
