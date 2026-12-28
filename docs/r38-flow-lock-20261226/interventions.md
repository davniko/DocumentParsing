# Separating tree, geometry, alignment and the realism test

26 December 2026 · [Decision and findings](../r38-flow-lock-audit-2026-12-26.md) · [Interactive comparisons](comparison.html) · [Confirmation measurements](forms.csv)

## Question and test design

Could we use the existing trained models, change just the way their outputs become a physical form, and eliminate the main failures? The answer depends on the failure. A split tree partitions the sheet. Two different branches can meet at the same physical wall on a real bill without the tree ever saying the cuts are shared. That is a recoverable relationship. The resulting box can still be the wrong height, have no table owner, use the wrong caption, or draw an unintended line. I tested these separately.

All checkpoint crosses below use the same local inference implementation at `7b8293b`. The [training lineage](ancestry.md) explains why checkpoint comparisons are possible but a reconstruction of every original release environment is unavailable. Each model pair consists of a topology language model selecting splits and leaf roles, then a continuous Flow model placing cuts and producing additional attributes. Mode A samples a tree. Mode B assembles parts of different real trees and calls the same geometry model. These tests use first proposals after the topology sampler's own internal validation unless explicitly labelled selected.

I used three independent sets of requests. The second and third use new synthetic seeds. All three are development evidence, including the 94 compiled real validation covers which have already been examined many times. None is the extractor test set.

| Panel | Request RNG | Base seed | Size | Purpose |
|---|---:|---:|---:|---|
| Supplied recipe | 20261226 | 960001 | 200 and a separate 100 | Reproduce the report and its selection |
| Development | 745313 | 11957301 | 256 | Cross every topology and geometry checkpoint, design alternatives |
| Confirmation | 812659 | 17284103 | 256 | Freeze the intervention, repeat with V8.0 and V8.3, stress the Clerk |

For each row use NumPy default_rng in order. Sample full, semi-horizontal and borderless at .74/.22/.04, then a freight grid if the next uniform is below .48, then sparse/medium/dense at .24/.52/.24. These reproduce the external comparison's assumptions. They are **not estimates of live prevalence**. Topology seed is base + 17 × zero-based request number. [Mode A sampling](../../src/document_ocr/synthesis/flow_v8/packets.py#L608) uses temperature .92 and top-p .95. Pack consecutive groups of up to 64 and sample Heun with 24 steps, seed base + group start. Cache pre-alignment node boxes and convert the *same* output with and without alignment. For report selection, retry only failing rows, in order, adding round × 104729 to topology seeds and round × 31337 to the geometry base. Details and silent exhaustions are in [the selector replay](reader.md).

Within each topology row all Flow checkpoints get the same topology, request, batch shape and noise. Across rows the sampled graph and padding can change. Equal seeds there pair requests, without making different graphs or all noise coordinates identical. A shortened final batch can also change the noise of preceding members in that batch. The separate 100-draw test matters for this reason.

## First proposals with every checkpoint pair

Cells below are counts of **stepped / small party / small route** pages. For a step, take the first occurrence of each of shipper, consignee and notify starting left of .25 page width. Score one when the range of their right edges is at least .032. Fewer than two eligible parties cannot trigger this flag. For the other two flags test any corresponding occurrence. A party is small if width < .28 or height < .062. A route field is small if width < .10 or height < .022 for vessel/voyage, vessel only, loading or discharge. These intentionally reproduce capacity proxies. They are distinct from the proposed hard height floors and from actual fit. Coordinates are normalized. A right edge of a rectangle may be open on paper.

| Topology | N | Flow 8.0 | Flow 8.1 | Flow 8.2 | Flow 8.3 |
|---|---:|---:|---:|---:|---:|
| A 8.0 | 256 | 172 / 52 / 36 | 187 / 67 / 55 | 180 / 61 / 41 | 178 / 57 / 42 |
| A 8.1 | 256 | 162 / 77 / 54 | 161 / 99 / 74 | 164 / 88 / 61 | 164 / 93 / 53 |
| A 8.2 | 255 | 139 / 57 / 26 | 154 / 87 / 58 | 137 / 61 / 31 | 145 / 62 / 32 |
| A 8.3 | 256 | 151 / 61 / 38 | 169 / 72 / 51 | 157 / 67 / 35 | 155 / 61 / 37 |
| B 8.3 | 256 | 160 / 41 / 44 | 162 / 77 / 63 | 166 / 58 / 49 | 160 / 44 / 39 |

V8.2 request 233, seed 11961262, borderless sparse without a freight grid, threw after eight topology attempts. I recorded the failure and reran the panel permitting that explicit failure to remain unplaced. All four columns use those same 255 trees. Include the missing request as a failure for throughput. No other request was substituted.

Three implications follow.

1. V8.1's narrow fields travel with both components. On V8.0 trees, changing just Flow from 8.0 to 8.1 raises party flags from 52 to 67 and route flags from 36 to 55. On V8.0 Flow, switching to 8.1 trees raises them to 77 and 54. Together they reach 99 and 74. The training archive's much higher count of small spacer leaves gives a plausible mechanism. These crosses do not recover the effect of deleting those spacers during training.
2. V8.3 improves some distributions relative to 8.0 and loses on others. In particular its first proposals have fewer steps, yet its party flags rise from 52 to 61. Different checkpoint combinations lead on different outcomes. A version number cannot be used as a quality ordering.
3. Steps persist across **every** combination and in Mode B. The [fixed real tree test](ancestry.md) bypasses the topology sampler entirely and still exhibits the failure. Thus neither aggressive topology filtering nor more compositional sampling resolves this relationship.

On the exact report controls I reproduced 58/100 stepped pages on the short run. On the full 200 there were 113 initially and **97 after retries**. Selection reduced steps, increased small route flags from 20 to 34 and left three failed covers in the returned set. Separate the proposal, accepted subset, replacement and exhaustion rates. A first-draw number should never be copied into an unmeasured selected column.

## Where the steps arise

[Example 45](comparison.html#ref45) fixes all tree decisions. The observed party boundary is continuous. V8.0 opens a 7.3% step, V8.3 a 9.8% step. [Example 39](comparison.html#ref39) has a legitimate 5% step. Treating every step as an error would train away genuine forms.

The tree specifies the ancestry of a wall. Label both outer x boundaries and give each interior cut between siblings its own identity. Propagate each identity to descendants that meet that boundary. In the 91-cover common panel only seven have the three party right edges tied to a single cut. Under V8.3 none of those seven step. When three separate cuts must agree, the post-alignment step rate reaches 84.15%. See the [common-tree counts and source paths](ancestry.md). Perfect non-overlap is compatible with three different widths. The training loss rewards approximate coordinates, while three nearly correct cut predictions can miss their equality by a visually obvious margin.

I separately held all 94 V8.3 cover trees fixed on GPU. I supplied explicit Gaussian tensors for global, node, cargo and freight channels using seeds 871306–871308. I changed one noise component at a time and kept the others paired. The percentages are pooled over three draws except the fully deterministic zero vector. These experiments use packed real records. The common-tree CPU comparison uses a different set, packing and seeds.

| V8.3 experiment | Steps after alignment | Small party | Small route |
|---|---:|---:|---:|
| Standard, 24 steps | 75.89% | 39.01% | 21.28% |
| Standard, 48 steps | 76.95% | 38.65% | 21.28% |
| Zero horizontal subdivision noise | 63.48% | 38.30% | 20.57% |
| Retain horizontal subdivision noise, zero other node noise | 76.60% | 19.50% | 7.80% |
| Zero all noise, one draw | 59.57% | 15.96% | 7.45% |

Here horizontal subdivision refers to siblings laid out side by side. Global and table noise remain active in both partial ablations. Doubling solver work did little. Vertical randomness contributes materially to thin fields. A very large step rate remains even with no randomness. Zero noise is an out-of-distribution diagnostic that sacrifices diversity. It is unsuitable as a sampling policy.

## Testing the proposed wider snap

The current [alignment routine](../../src/document_ocr/synthesis/flow_v8/tree_codec.py#L417) clusters nearby cuts across the page. Unrelated cuts may be merged while two members of a long wall remain in different clusters. I tested a global .09 tolerance, then a targeted version for three eligible left-stack parties with shared left ancestry and disjoint split parents, only if total right-edge spread ≤ .09. The latter moved the relevant cuts together within parent extents and rescaled their subtrees, preserving a small physical width floor. This is one concrete interpretation of the supplied role-aware proposal. It does not exhaust possible implementations.

| V8.3 development treatment | Stepped pages / 256 | Pages with a physical field >20% narrower than raw |
|---|---:|---:|
| Before alignment | 159 | 0 |
| Current | 155 | 6 |
| Global .09 | 117 | 117 |
| Targeted .09 from raw | 88 | 0 |
| Targeted .09 after current | 90 | 6 |
| Shared cuts from training relationships | 10 | 0 |

Global .09 also narrows at least one field by more than 10% on 234 pages. [Case 3](comparison.html#dev3) shows why one might favor it. [Case 0](comparison.html#dev0) shows the limit. The current algorithm reduces the mean number of near-but-distinct x gaps from 7.00 to .79, against 4.36 in validation. It can simultaneously over-align unrelated coordinates and under-align the edges that matter.

## A tested alternative with the trained weights frozen

The following is an experimental intervention to establish feasibility. Its thresholds are explicit experimental choices. Applying it unchanged to every form demonstrably loses meaningful exceptions.

**X, learn which sides should share a cut.** On the 1,564 V8.3 staged training covers, reconstruct the compiled node rectangles. For each distinct pair of roles occurring once, excluding occupied unknowns, consider left and right sides. Skip frame edges and already shared cut IDs. For each role-side pair, count how often its two coordinates differ by at most .005. Require at least 30 examples across at least five isolation groups and agreement ≥ .90 by both cover and equally weighted group means. Thirteen relationships survive. Examples include consignee right to shipper right on 1,037 eligible occurrences across 195 groups, consignee right to notify right on 753 across 192, and cargo header left to body left on 118 across 42. On the 94 compiled validation covers, 354 of 379 candidate edge pairs are within .005 and 11 differ by at least .032. Pairs on the same form are dependent. This uses structural role observations, including proposals. It is a convention estimate and has no status as newly certified source truth.

On raw generated rectangles, consider the learned relationships from strongest support down, breaking ties by group and observation count. Tentatively identify the two cut variables. Require every terminal to have positive space and both frame boundaries to stay fixed. For physical width w the minimum is max(.8w, min(.012,w)). For a spacer use .01w. Check feasibility by propagating minimum widths along the directed left-to-right graph, rejecting positive cycles or overfull paths. Solve a least-squares objective penalizing relative physical width changes and movement from mean cut coordinates scaled by median leaf width. Use constrained SLSQP where the free optimum violates a bound. Resolve each physical cut once. Retain the same leaf IDs and remap column positions and insets relative to their original owner. This replaces global x snapping. It leaves typography and border decisions unchanged. The greedy join order establishes a feasible example, with no claim of global optimality over possible join sets.

**Y, test whether the existing heights are improvable.** Learn empirical 10th to 90th percentile height intervals per structural role with at least 30 observations in that training set. Fix the frame and solve shared y cuts jointly. For each terminal with old height h and new height d penalize ((d−h)² + distance(d, interval)²) / h. Unsupported terminals have no interval penalty. Require d ≥ .8h, including for spacers. These soft constraints can enlarge short fields or shrink tall ones to fund other fields. They have no shipment information. Y alone retains current x alignment. XY uses both trial treatments. No geometry was fitted to the test shipment.

**Why these bounds.** The trial needs explicit limits to prevent one small box collapsing to fix a neighboring wall. The width and height budgets make that cost inspectable. The prior deliberately chooses repeated conventions over single-instance coincidences. No optimal threshold has been inferred. Variation, legitimate blank reservations and usable area should be measured explicitly before adopting any related objective.

## Confirmation on fresh forms

I froze the above procedure and applied it to new draws. [The measurement file](forms.csv) includes the flags per request. The small-party and route tests combine width and height. Overlap checks compare every pair of physical leaves, both intersection dimensions greater than .000002, and also flag nonpositive extents.

| Pair and treatment | Steps / 256 | Small party | Small route | Rejected by existing selector |
|---|---:|---:|---:|---:|
| V8.0 current | 173 | 50 | 33 | 87 |
| V8.0 X | 15 | 50 | 33 | 89 |
| V8.0 Y | 173 | 45 | 20 | 84 |
| V8.0 XY | 15 | 44 | 20 | 87 |
| V8.3 current | 149 | 59 | 44 | 109 |
| V8.3 X | 13 | 57 | 44 | 105 |
| V8.3 Y | 149 | 47 | 28 | 106 |
| V8.3 XY | 13 | 45 | 28 | 102 |

No physical rectangle failures were found on either pair under current or XY. On the same 220 V8.3 forms with all three eligible parties in both arms, the step counts are 132 and 9 respectively. In the full population the 95th percentile of spread falls from .216 to .065. The corresponding V8.0 numbers are .271 and .072. The treatment can erase real variation. It makes 242/256 V8.3 spreads effectively zero, compared to 87 currently, including requests with missing eligible parties. It also leaves 45 party and 28 route flags against 10 and 6 on 94 real validation covers. Compare actual writing in [the independent payload experiment](capacity.md).

On the observed 94 trees across three GPU seeds, XY raises mean page-level all-leaf IoU from .21979 to .23248 for 8.3 and .22724 to .23716 for 8.0. These are correspondence scores against the same compiled tree, where any sampled variant can legitimately differ from the original. I averaged seeds per page and resampled 54 isolation groups 10,000 times with seed 324, retaining page weights. The paired 95% interval for the 8.3 gain is +.0059 to +.0178. For adjusted 8.3 minus adjusted 8.0 it is −.0192 to +.0070. The evidence supports a treatment effect on this metric. The ordering between treated checkpoints remains unresolved.

**Negative control.** Passing the measured trees themselves through X leaves mean IoU .9981, yet reduces four step flags to one. Passing them through XY leaves only .77055 mean IoU to their original coordinates. This is a strong reason to keep the real targets intact, retain an explicit independent-cut alternative, and use conditional heights and actual feasibility before accepting any projection. A smaller scalar error on generated forms can hide large changes to authentic rows. [Case 64](comparison.html#ref64) illustrates this risk.

## The detector measures the processing path too

I extracted only the three feature, ROC and five-fold logistic functions from the [supplied script](file:///C:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/scratch/audit_flow_v83_blank_form_certification.py). I used all 32 features, standardized inside folds, their regularization .5 and seed 2026. The real training comparator is the same 200 rows sampled without replacement with seed 2026. I used the original display-role conversion for replication. For the control I reconstructed the real partitions and substituted the same aligned coordinates into the same regions. I left the semantic features unchanged. A separate reconstruction without alignment agrees with the original boxes to within 4.45 × 10⁻¹⁶, changes no feature by more than .00001 and leaves .752909 unchanged. This isolates the alignment effect.

| First population | Second population | AUC |
|---|---|---:|
| Real validation | Real train | .7529 |
| Real validation | Same real train after current x alignment | **.9663** |
| Real validation after alignment | Real train after alignment | .7498 |
| Real validation | 200 selected V8.3 | .9637 |
| Real validation after alignment | 200 selected V8.3 | .9111 |
| Real validation | 200 selected V8.3 excluding border fraction, distinct x and near x gaps | .8626 |

The real training rows with the one-sided projection are as separable as generated forms. This directly falsifies an interpretation of the entire high AUC as a neural failure. It also identifies a real delivery problem if those changed coordinates are what we draw. Applying the same transformation to both sides can hide that problem. Keep the unaltered real comparator for the delivered product and a symmetrically transformed comparator to diagnose the contributing stage. Removing features after looking at them is an ablation, never a new acceptance criterion.

| Confirmation first proposals | AUC vs untouched real validation | AUC vs untouched real train |
|---|---:|---:|
| 8.0 current | .9507 | .9174 |
| 8.0 XY | .9268 | .9207 |
| 8.3 current | .9493 | .8997 |
| 8.3 XY | .9135 | .9060 |

Thus the combined intervention fixes a particular relation and improves fit, yet the train detector actually gets slightly stronger. The report's .753 comparator also mixes validation and train families. It is a point result for a particular split, sample size and processing pair. Treating .78 as a universal threshold would conflate those choices with realism. The folds above are the original page-level folds for reproducibility. Future comparisons need isolated family groups, style/grid/density support, matched counts, repeated seeds and a real-to-real range on each intended representation. Include rendered strokes and observed OCR separately. A classifier cannot certify that specific facts are recoverable.
