# Flow training lineage and matched controls

Independent local audit of V8.0–V8.3, 26 December 2026. CPU inference only. No updates to production code, checkpoints, supervision, generation or training data.

**Verdict.** Keep V8.3 as a fixed reference for testing repairs. A claim that V8.3 is the uniquely best model, or that its visible defects all arise after sampling, goes beyond the evidence. The strongest direct evidence comes from bypassing the topology generator, supplying real held-out trees and measuring Flow before any snapping or rejection. Most of the stepped party walls are already present at that point. The real tree frequently encodes a shared physical edge as several learned cuts. The training distribution also has a substantial hole in the control combinations requested at deployment.

## What changed in the data

I checked all eight split files against their manifests and joined each compiled record via the first 16 hex digits of SHA-256 over source digest, colon and physical page index. I verified the split identifiers against the V2 index. All four manifests name the same V2 summary digest beginning `4381b27be98e0bd8`. All 4,508 index rows yield 3,760 eligible primary pages under the [compiler's eligibility rules](../../src/document_ocr/synthesis/flow_v8/compiler.py#L1010). Across the union of versions I found zero training/validation intersections for either shipment groups (1,544 / 106) or isolation groups (309 / 58). This is the generator development split. The [earlier KIE panel check](../r38-v83-review-20261226/ancestry.md) distinguishes shipment separation from broader group familiarity.

| Archive | Train / val pages | Train / val covers | Compiler strict covers, both splits | Stage 2 strict training rows | Mean compiler cover IoU | Spacers per training cover | Min side below .010 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8.0 | 3,130 / 169 | 1,504 / 91 | 73 | 665 | .94905 | 8.33 | 391 |
| 8.1 | 3,215 / 175 | 1,564 / 94 | 1,176 | 1,431 | .97768 | 16.08 | 10,033 |
| 8.2 | 3,214 / 175 | 1,564 / 94 | 99 | 691 | .95500 | 8.56 | 184 |
| 8.3 | 3,214 / 175 | 1,564 / 94 | 73 | 669 | .94868 | 8.51 | 388 |

The strict criteria differ. [Compilation](../../src/document_ocr/synthesis/flow_v8/compiler.py#L88) uses maximum normalized displacement .003. The [ablation](../../scripts/train_flow_v8_stage2.py#L220) applies .008. The main Flow fit uses all training pages. A larger strict count indicates better preservation of supplied coordinates at a threshold. It says little about how learnable those partitions are. I traversed stored split ratios from the frame, counting each spacer once. Below .005 the four counts are 114, 4,276, 23 and 95. The prior 12 for V8.0 did not reproduce under this definition. The 8.1 explosion and its large subsequent reversal are genuine.

Relative to V8.0, V8.3 adds 91 pages and loses one training rider with 18 leaves and no V2 record. It retains all common covers. On all common pages **the serialized leaf arrays are unchanged**. This includes the roles, boxes and masks available to the compiler. Over 1,504 common training covers the numbers of serialized trees that changed are 1,298, 519 and 39 for 8.1, 8.2 and 8.3. The numbers of actual [Stage 1 token sequences](../../src/document_ocr/synthesis/flow_v8/grammar.py#L222) that changed are 1,286, 374 and 39. The earlier 354 for 8.2 needs its signature definition. The changes principally concern the partition representation, sampling mass, coverage, training and downstream code. Comparing versions cannot isolate a single code edit. Older reports describe differing cascade orders and changes to frame gradients and rendering. The present [coarse-first path](../../src/document_ocr/synthesis/flow_v8/compiler.py#L1221) and the [previous exact compiler replay](../r38-v83-review-20261226/ancestry.md) establish the current behavior. The historical archives are evidence of their outputs. They lack isolated code snapshots and per-checkpoint dataset digests.

### Sampling and remaining uncertainty

The [cluster sampler](../../src/document_ocr/synthesis/flow_v8/compiler.py#L781) greedily matches 16×16 box outlines to representatives by cosine similarity, then gives each example inverse cluster-size weight to power .70. This operates across page roles. Of 838 training clusters, 86 contain multiple effective roles and account for 1,125 pages. Both learners sample with replacement. Staged covers are 48.7% of pages and receive 39.0% of probability. The largest cover cluster drops from 8.89% to 1.11% of cover draws. The largest isolation group drops from 57.67% to 34.08%. Neither grouping identifies a carrier or an upper-band template. A cluster cap alone cannot be assumed to balance those. The weight-based effective cover count is about 705 via squared weight sum divided by sum of squared weights. This measures concentration. Independent example counts require source grouping.

Of 1,564 training covers, 183 lack a V2 field record and receive 15.5% of cover probability. The 46,085 cover leaves supply 24,616 granted roles, 15,662 paired-reader proposals, 2,350 other proposal roles and 3,457 explicit unknowns. Across 184,340 input coordinates, 99,792 have V2 side grants, 172 allocated sides and 84,376 proposal values. [Stage 2](../../src/document_ocr/synthesis/flow_v8/trainer.py#L408) uses tree-resolved coordinates. Despite the comment on verified sides, [the actual box loss](../../src/document_ocr/synthesis/flow_v8/flow_model.py#L646) averages four coordinates and weights by leaf membership and time. It does not distinguish verified and proposal sides.

## Stage 1 results

I loaded all four topology checkpoints and rescored all four validation datasets with the actual prefix, padding and unknown masks. The repository's page-weighted batch reduction reproduces the four diagonal NLLs to rounding. Common-cover results below use pooled valid-token losses and the same 91 page keys. Lower is better.

| Checkpoint | Archived native validation NLL | 8.0 targets | 8.1 targets | 8.2 targets | 8.3 targets | Known roles only on 8.3 |
|---|---:|---:|---:|---:|---:|---:|
| 8.0 | .97340 | .97242 | 1.18182 | .99488 | .96688 | 1.59208 |
| 8.1 | .94454 | .94604 | .96274 | .95085 | .94176 | 1.64119 |
| 8.2 | .97028 | .97413 | 1.12328 | .98345 | .97140 | 1.65993 |
| 8.3 | .94490 | .95296 | 1.13843 | .97474 | .94799 | 1.57526 |

V8.1 wins total NLL across these four paired columns. On 169 common pages including non-covers the 8.3-target values for 8.1 and 8.3 are .948522 and .948563. The earlier three-version comparison omitted 8.1. On fixed 8.3 cover targets, 8.1 predicts spacer tokens and structural opening/closing tokens better (.917 and .489 versus 1.016 and .517). V8.3 has the best point estimate on the same 2,553 known role tokens. Its role NLL difference versus 8.0 is −.0168, with paired 95% isolation-group bootstrap interval [−.0517, +.0214]. This is a modest signal. Its role difference versus 8.2 has interval [−.1464, −.0030], exploratory given repeated comparisons.

The native 8.1 encoding uses 8,855 scored tokens on these covers compared to 7,577 in 8.3. Native NLL summed per cover averages 93.68 versus 78.93. A lower per-token loss under a changed vocabulary mix does not imply a better complete form. [Sampling](../../src/document_ocr/synthesis/flow_v8/topo_lm.py#L328) adds syntax restrictions, top-p sampling and validation retries absent from teacher forcing.

## Stage 2 selection

I checked the saved summaries of all twelve checkpoints against the corresponding gate reports. Stage 1 uses one seeded run per version with best steps 1,200 / 1,400 / 1,100 / 1,200. The full Stage 2 fits selected 8,000 / 8,000 / 7,200 / 6,800 of 8,000 steps. The [selection criterion](../../src/document_ocr/synthesis/flow_v8/trainer.py#L989) evaluates the EMA model on validation covers every 400 steps with one noise seed. Score equals all-leaf IoU + .5 core IoU + .3 core contact F1 − .5 coordinate L1. It omits alignment, border calibration, style consistency and rendered capacity.

| Full Flow | Selected all IoU, seed 0 | Reported all IoU, 0–2 | Implied all IoU, 1–2 | Implied core IoU, 1–2 |
|---|---:|---:|---:|---:|
| 8.0 | .23197 | .23173 | .23161 | .52165 |
| 8.1 | .22850 | .21567 | .20926 | .50444 |
| 8.2 | .23156 | .22723 | .22507 | .51864 |
| 8.3 | .25307 | .22849 | .21620 | .51716 |

The last two columns subtract selection seed 0 from three times the archived three-seed mean and divide by two, subject to rounding. This relies on the [evaluation protocol](../../scripts/train_flow_v8_stage2.py#L295). It exposes sensitivity, without isolating selection bias from ordinary noise. The 8.3 winning score of .76273 exceeds step 8,000 by only .00042. One should keep these native scores separate from matched comparisons, as the real trees, page sets and targets changed. Discrete and table metrics use [only the first seed](../../src/document_ocr/synthesis/flow_v8/trainer.py#L852).

## The same 91 real trees with every geometry model

I bypassed topology sampling, document selection, rendering and clerking. I selected the 91 common held-out covers, sorted by page key, and supplied their **V8.3** trees and packed control data to each full checkpoint. Each scored 273 page draws using identical noise within each of CPU seeds 0, 1 and 2, 128 node slots and 24 Heun steps. I then applied the production [spine adjustment](../../src/document_ocr/synthesis/flow_v8/tree_codec.py#L414) to those exact predictions. MAE and IoU compare against the resolved real tree by leaf index, averaging within page then across pages and seeds. A stepped triple has a range of at least .032 in normalized right edges of the first shipper, consignee and notify. A cramped triple has minimum party height below .062. These are geometric diagnostics. A width difference can be intentional and a low box can still fit its intended content.

| Supplied real tree or checkpoint | Raw MAE | Raw all-leaf IoU | Stepped raw | Stepped after snapping | Cramped |
|---|---:|---:|---:|---:|---:|
| Resolved real V8.3 tree | 0 | 1 | 4.40% | — | 10.99% |
| V8.0 | .04580 | .23023 | 76.92% | 74.73% | 37.36% |
| V8.1 | .04944 | .21865 | 79.49% | 80.22% | 44.32% |
| V8.2 | .04681 | .23013 | 74.73% | 72.89% | 36.63% |
| V8.3 | .04666 | .22645 | 75.82% | 74.73% | 37.00% |

For V8.3 the mean right-edge range drops from .0740 to .0722 versus .0082 real. Across 273 draws snapping repairs seven stepped triples and introduces four. Comparing adjacent pairs only instead of the full range gives 72.16% raw and 74.73% snapped. Among 52 common covers with V2 grants for all three roles and right sides, the stepped rates are 3.85% real versus 73.08% raw and 73.08% snapped. This is robust to missing supervision in the comparison set. The 58% from a different generated panel is not a matched comparison. On the full training covers the unrestricted three-role range flags 164/1,555 cases. Requiring left edges within .032 as well flags 35, near the draft's 2.3%. The metric definition needs to specify intent, particularly when widths differ.

The V8.3 minus V8.0 paired intervals are −.00043 to +.00287 for raw coordinate MAE and −5.3 to +5.6 percentage points for snapped steps. Relative to V8.1, V8.3 improves raw coordinate MAE by .00278 (interval −.00532 to −.00057) and reduces snapped steps by 5.49 points (interval −10.42 to −1.61 points). Against the real trees, the V8.3 excess is approximately **70.3 points** (interval +58.3 to +77.9 points). Switching checkpoints alone is unlikely to remove it.

### Why the edge relationship is fragile

I propagated a symbolic right boundary through the [tree walk](../../src/document_ocr/synthesis/flow_v8/tree_codec.py#L100). A vertical stack inherits the parent right edge. In a horizontal split only the final child inherits it. Every other child ends on a distinct internal cut. I verified that triples sharing a symbolic edge have equal resolved coordinates.

| Compilation of the same 91 real covers | One shared cut | Two distinct cuts | Three distinct cuts |
|---|---:|---:|---:|
| V8.0 | 7 | 23 | 61 |
| V8.1 | 20 | 30 | 41 |
| V8.2 | 12 | 31 | 48 |
| V8.3 | 7 | 23 | 61 |

For V8.3 targets the real stepped rates in those three groups are 0%, 0% and 6.56%. V8.3 sampled and snapped rates are **0%, 72.46% and 84.15%**. The first group guarantees equality by construction. In the other two, alignment requires predicting correlated positions in different splits. There is no explicit shared-edge target in the [loss](../../src/document_ocr/synthesis/flow_v8/flow_model.py#L639). The default .028 horizontal tolerance is smaller than the .032 diagnostic cutoff. This helps explain why independent near-edge adjustments rarely fix a large disagreement. The network can in principle coordinate splits. These data do not prove that learned relations are impossible or that global snapping to a larger tolerance is safe. They identify a missing constraint that can be tested independently.

## The two models see different evidence

The [Stage 1 encoder](../../src/document_ocr/synthesis/flow_v8/grammar.py#L222) takes the V2 form style and freight flag when present, then uses the proposal. [Flow training and validation](../../src/document_ocr/synthesis/flow_v8/trainer.py#L400) instead assign unknown ID zero for absent V2 controls. [Generation](../../src/document_ocr/synthesis/flow_v8/trainer.py#L586) consumes explicit decoded controls. This separation can protect the geometry model from bad proposals, but it changes the population being tested.

| Style and freight request | V8.3 staged training covers with both controls certified | Weighted share of all cover draws before control dropout | V8.3 screen requests out of 184 |
|---|---:|---:|---:|
| Full, with grid | 348 | 17.10% | 71 |
| Full, without grid | 230 | 10.07% | 57 |
| Semi, with grid | 1 | 0.047% | 20 |
| Semi, without grid | 22 | 3.57% | 29 |
| Borderless, with grid | 0 | 0% | 4 |
| Borderless, without grid | 0 | 0% | 3 |

The remaining 963 staged training covers lack at least one certified control. Across **all** training pages only one has a positive freight flag with certified semi style. The 56 certified borderless examples are 53 legal pages and three continuations without freight. [Requests](../../src/document_ocr/synthesis/flow_v8/packets.py#L361) draw style separately with 74/22/4 percent probabilities. The actual generated manifest provides the screen column. The model can transfer from related conditions, but one example cannot establish robust control. Stage 1 receives 248 semi labels including 60 with grid. Only 27 semi labels feed Stage 2 as such. Among 221 unconfirmed semi labels, 167 have some known vertical sides. Of those, 155 have more than 30% drawn among observed sides. Even counting every unknown as open, **84 of 221** exceed 30% drawn. Simply promoting proposals would confuse the target.

Among the 27 certified semi training covers, 123/473 known vertical sides are drawn. Eight covers exceed 30% on observed sides. In validation the analogous figures are 115/522 and four of 16 covers. These are counts of left and right **cell sides**, so a shared rule can contribute twice. Unknown sides prevent inference of the whole-document rate. Any vertical is present on 22/27 and 16/16, respectively. Neither the reported 75% versus 33% nor a blanket vertical ban follows from this masked target definition. Retain the masks, evaluate border precision and recall by region and style, and explicitly measure which outer, party and cargo walls are intended to be open.

### Same documents, different model inputs

I encoded every V8.3 cover, decoded its Stage 1 tokens, and packed the result using the actual inference packer. All non-padding node structure, roles and subtree descriptors matched the evaluation packer. Column masks matched as well. Of 1,564 training covers, 1,193 changed one or more control IDs. The individual counts are 769 style, 760 freight flag and 782 freight column ID. Of 94 validation covers, 76 changed at least one ID. Freight-column ID zero in training means unresolved and ID one in generation is the no-column control. The distinction matters when reconstructing an evaluation input.

On the 91 common trees, I repeated V8.3 sampling with the same seed 0, tree order, batch width and masks, replacing only the three affected conditioning inputs with decoded values. The 18 unchanged examples reproduced. On all 91, errors on 1,519 known vertical sides rose from 225 to 280. False negatives increased from 37 to 84. Snapped stepped triples stayed at 68/91, while small-party cases fell from 34 to 27. This single paired diagnostic changes three controls jointly and uses observed proposals, so it cannot estimate the live error rate or isolate one control. It does show why native validation and generated-form fidelity can disagree.

### Table tokens

[The token encoder](../../src/document_ocr/synthesis/flow_v8/grammar.py#L164) emits a lower bound of at least two as the exact integer token, then accepts proposal counts 2–7 without checking `attr_groups_agreed`. The stage's masked loss treats each non-unknown token as an answer. These are the observed V8.3 training cover counts.

| Source of count token | Cargo | Freight |
|---|---:|---:|
| Exact positive | 145 | 90 |
| Lower bound emitted as integer | 383 | 106 |
| Proposal with heading-group agreement | 657 | 400 |
| Proposal without recorded heading-group agreement | 194 | 108 |
| Zero | 0 | 644 |
| Unknown, masked | 185 | 216 |

Only 78 freight tracks have a V2 exact count of zero. Other zeros can follow from the page control. Without agreement the true count remains uncertain. Proposal count equals the lower bound in 376/383 cargo and 105/106 freight cases, so the coding decision alone is weak evidence of undercounting. The [Flow table packer](../../src/document_ocr/synthesis/flow_v8/trainer.py#L186) distinguishes exact and censored count loss, though active slots can reflect the lower bound or proposal. Of 1,379 positive cargo token rows, 1,031 lack complete direct width supervision and 200 have neither an interior point cut nor an active agreed heading interval. The corresponding figures for freight are 540 and 109 of 704. This makes complete structural and placement verification more useful than another overall count metric.

## What to compare while keeping the weights fixed

1. Preserve one matched diagnostic panel with observed topology and assigned evidence masks. Add a second with the same real trees and explicit deployment controls, and a third with sampled trees and those same controls. Record the proposals before snapping, after snapping, after selection and after physical text fitting. Count all failures and repeated draws.
2. For shared walls, derive candidate relations from repeated observed edge coordinates, same-column participation and compatible neighbors. Test joint constraints that move linked partitions coherently. Include intentional offsets and mixed-width rows as preservation controls. For style, separately validate the missing combinations and label provenance. A hard-coded single placement or a fixed border fraction can make the headline score better by removing authentic exceptions.
3. If residual error remains, compare explicit shared-edge and border-topology supervision with the repaired frozen model using the same real-tree test, seed blocks and number of draws. Keep one fresh group-disjoint evaluation after design choices are complete. No present result promises KIE improvement.

### Reproducibility

Input artifacts are under `artifacts/flow_v8/{dataset_r38_v8*,stage1_topo_lm*,stage2_flow_dit*,v8_3_clerk_v5_screen184}`. The private checkpoint `r38-flow-lock-audit-20261226/ancestry/` contains the code, logs and de-identified per-page numerical results. Use `lineage.py` for hashes and membership, `relations.py` for edge identity, `nll.py` and `parts.py` for language losses, `geom.py` for three matched samples per model, `transfer.py` for checkpoint metadata and input equality, `recondition.py` for the intervention, `extra.py` and `sides.py` for support, then `aggregate.py` for clustered intervals. Replays use current repository code and CPU tensors. Historical accelerator noise and code are not bitwise reconstructed. The intervals resample all pages of each of the 52 isolation groups together using 10,000 paired percentile replicates, seed 20261226, averaging geometry seeds per page first. They quantify variation across the observed groups conditional on one fitted checkpoint per version. They omit training-seed uncertainty and repeated model-selection uncertainty.
