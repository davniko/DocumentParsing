# Layer 1 · What is different inside accepted cover trees?

**The anonymous partition is close on several important averages. The conspicuous residual is which roles arrive together and where they go.** Port grouping, delivery-agent provision, cargo and freight grouping, and repeated signatures are all distinguishable after matching on count, form style and freight-grid request. A model intervention showed that the cargo column token already has a large causal influence on these choices, including far outside the cargo area. The training data couple those choices to different families of form. That gives us a practical way to investigate the missing control.

## What was compared

I used the [corrected Stage C view](../r38-stage-c/data.md) and the [depth and owners comparisons](../r38-stage-c/placement-owners.md) at 1,200 updates, seeds 41–43, with the packet prose cap and no root guard. I replayed the ordinary [soft-warning selection](../../scripts/flow_v8_stage_c_placement.py) over the two attempts. For the 94 real validation controls the winner must have passed placement and met requested density. There are no matching shipments to print on this panel. For the 255 archived Mode A requests I additionally required successful printing, conservation and no detected carrier contradiction. The separate [topology report](../r38-stage-c/topology.md) defines K, the count of occupied non-spacer compartments.

* The 282 validation requests per system yielded 229 depth and 252 owners winners. Requiring **exact K** and a matching training front with the same K, style and grid retained 205 and 220. The **187 joint comparisons** have both winners on the same request and seed. They refer to 80 real validation fronts across 47 isolation groups. Repeated seeds deliberately reuse the same real page. These are conditional quality measures, with the original yield denominators retained separately.
* I matched each validation page against every training front with that exact combination. The real-real reference averages within each stratum using the same cluster weights as [training](../../src/document_ocr/synthesis/flow_v8/topo_lm.py), then averages over the 187 comparisons. I also computed unweighted pages and equal isolation groups within stratum. The split excludes overlapping isolation groups. It does not imply independent form families or representative market prevalence.
* A trusted name comes from a V2 grant or paired reader agreement. For relationships I require one occurrence of each endpoint in all compared trees and a nonempty matching real reference with both trusted. Role-presence percentages on real pages count only positive evidence, so they are lower bounds under missing labels. The synthesized trees have no unresolved names. A sibling pair has the same immediate parent. An ordered link additionally requires adjacency after omitting spacers. Direction uses the first separating split, vertically above or below, horizontally left or right. It measures the partition. OCR reading order is evaluated separately.
* The [aggregate file](structure.json) records results and 5,000 bootstrap resamples of the eligible validation isolation groups with all their page-seed comparisons retained, using seed 20261228. Intervals describe development-panel sensitivity conditional on these fits. The comparisons are exploratory, including field selection after inspection. There is no adjustment for multiple searches.

## The broad tree shape and the specific anomalies

| Mean per tree | Validation real | Matched training real | Depth | Owners |
|---|---:|---:|---:|---:|
| Occupied fields | 30.64 | 30.64 | 30.64 | 30.64 |
| Internal groups | 20.34 | 20.64 | 20.44 | 20.80 |
| Children of root | 11.70 | 11.83 | 11.60 | 11.77 |
| Mean field depth | 2.632 | 2.627 | 2.633 | 2.630 |
| Maximum depth | 4.34 | 4.30 | 4.28 | 4.33 |
| Adjacent field siblings | 12.14 | 11.80 | 12.01 | 11.82 |

I encoded each anonymous tree in preorder as open H, open V, spacer, occupied leaf and close. Against the nearest exact-control training tree, mean edit distance divided by the greater sequence length was .307 for real validation, .272 for depth and .263 for owners. The corresponding exact anonymous matches were **0, 14 and 20 of 187**. Some synthetic combinations fall extremely close to the training set. Equally, a local novelty check finds eight-token windows absent anywhere in training in 3.53% of validation windows, 5.61% of depth and 5.62% of owners. Entire immediate group signatures, axis and ordered child kinds, were absent at roughly 2% in all three. Copying an anonymous structure does not prove a copied document. Higher local novelty does not certify useful variation.

| Trusted observation | Comparisons | Validation real | Matched training real | Depth | Owners |
|---|---:|---:|---:|---:|---:|
| Loading port above discharge port | 175 | 85.7% | 62.5% | 44.0% | 41.1% |
| Consignee immediately followed by notify under one parent | 180 | 20.0% | 32.2% | 41.7% | 45.6% |
| Cargo canvas and freight charges share a parent | 74 | 16.2% | 30.5% | 52.7% | 63.5% |
| Cargo header immediately followed by canvas under one parent | 166 | 74.1% | 64.5% | 86.1% | 86.7% |
| Delivery-agent field | 187 | 64.2% | 49.4% | 37.4% | 38.0% |
| Separate vessel and voyage fields | 187 | 14.4% | 30.6% | 31.0% | 34.2% |
| Multiple signature fields | 187 | 5.9% | 16.0% | 27.3% | 34.8% |
| Multiple page-number fields | 187 | 0% | 0% | 4.8% | 10.2% |

There are two effects. The training and validation populations already differ, even at these matched controls. For example, separate vessel and voyage fields are close to the training reference. Other differences extend past that reference. The owners-minus-validation difference in the loading-above-discharge rate was −44.6 percentage points with a group bootstrap interval of −55.8 to −32.2. The real training difference was −23.2 points, interval −33.3 to −13.4. For delivery-agent presence the owners difference was −26.2 points, interval −40.1 to −8.4. Weighting one vote per distinct validation page instead of per surviving seed gave similar structural delivery-agent rates of 65.0% real, 37.3% depth and 38.1% owners. Restricting to 68 comparisons with both style and grid granted on the real validation page gave 61.8%, 27.9% and 26.5%. These last two checks include all structural labels.

One caution on counts. Structural labels suggested multiple legal prose fields on 29.4% of validation layouts versus 57.2% and 63.1% generated. Temporarily using proposals only in unidentified positions changes the validation figure to 49.7%. The comparable weighted training figure rises from 38.6% to 53.6%. This is sensitivity to missing supervision. No proposals were promoted. A blanket rule reducing legal blocks would lack a stable reference.

**A second test controls for the identities available to compare.** For each validation, training and paired generated quadruple I kept only trusted singleton names shared by all four, compared all unordered pairs on direction and direct parent sharing, and averaged first over pairs then weighted training references then requests. 183 comparisons have at least one usable reference, averaging 84.6 shared pairs. Direction disagreement with validation is 10.89% for another real bill, 10.47% for depth and 11.01% for owners. Parent-sharing disagreement is 5.54%, 5.91% and 6.16%. The broad averages hide a localized problem. For loading versus discharge, weighting by the original stratum weights on references permitting comparison, direction disagreement is **39.4%, 55.8% and 57.1%**. That is the largest common excess among pairs with at least 60 comparisons' worth of reference weight. For place of receipt versus discharge it is 18.0%, 29.9% and 25.4%.

## Does this persist on the shipment replay?

Of 692 and 705 delivered density successes, 621 depth and 627 owners matched the sampled exact K and had a training counterpart at the same K, style and grid. The reference is reweighted to each arm's own delivered mix, without using validation frequencies. These comparisons use all structural labels.

| Observation | Real for depth | Depth | Real for owners | Owners |
|---|---:|---:|---:|---:|
| Loading above discharge | 54.9% | 47.2% | 56.0% | 47.8% |
| Consignee to notify link | 35.2% | 46.5% | 35.4% | 47.4% |
| Cargo and charges sharing a parent | 22.4% | 35.0% | 22.8% | 39.4% |
| Delivery agent | 51.3% | 35.3% | 50.3% | 35.9% |
| Repeated signatures | 15.7% | 23.0% | 15.8% | 29.0% |
| Repeated page counters | 0.1% | 4.7% | 0.1% | 7.8% |

For the complete replay panel, depth already produced 296/765 delivery-agent fields on its first raw draws and owners 278/765. The first structurally valid subsets contained 255/665 and 261/711. The final two-draw winners contained 244/692 and 245/705. Selection can change the mix, but the low rate is present upstream. To test the sampling policy I repeated all 2,094 first draws on both panels, keeping syntax, prose policy and quantiles fixed, setting temperature to one and retaining all permitted probability mass. The original implementation reproduced all 174 sparse-grid control sequences exactly. The changed replay draws contained 280 and 283 agent fields, while first valid density successes fell from 664 to 593 and from 708 to 646. This intervention does not close the gap.

## A causal lever before the first partition

The [grammar](../../src/document_ocr/synthesis/flow_v8/grammar.py) predicts cargo column count immediately after the controls, then freight column count, then the entire tree. I replayed 2,124 first-draw interventions. For each of the 94 validation requests I separately supplied three, five and six cargo columns. I also supplied the observed count where available on 72 validation pages. I reused all downstream random quantiles. All 587 interventions that repeated the original column token reproduced the entire original tree exactly.

Consider the **47 prompts without a freight grid**, so freight count remains zero. Each row has 141 draws across the three seeds. Only the cargo column token changes in the prefix. All raw outcomes count, with both ports required to measure direction.

| Model and cargo columns | Loading above discharge | Delivery agent | Separate vessel and voyage | Multiple signatures | Valid and right density |
|---|---:|---:|---:|---:|---:|
| Depth, five | 93/135 | 60 | 20 | 35 | 122 |
| Depth, six | 35/134 | 29 | 96 | 106 | 125 |
| Owners, five | 96/138 | 63 | 14 | 42 | 134 |
| Owners, six | 24/135 | 24 | 100 | 111 | 133 |

One concrete example is the owners model on validation prompt `a7cd39e4a49db680`, seeds 42 and 43. The request asks for 24 occupied fields, horizontal semi-rules and no monetary freight grid. On each seed both alternatives are structurally valid with exactly 24 fields. With five columns the model emits a combined vessel and voyage, loading above discharge, a delivery agent and one signature. With six it emits separate vessel and voyage, loading to the left of discharge, no delivery agent and two signatures. This is a selected illustration of the effect, with the aggregate denominators above.

This mechanism is grounded in the data. Among no-grid training fronts with terminal or corroborated cargo counts, five columns occur on 88 pages in 35 isolation groups. Six occur on 105 pages in 13 groups. Loading lies above discharge on 54/88 versus 8/105, delivery-agent fields occur on 50 versus ten, separate vessel and voyage on 33 versus 97, repeated signatures on eight versus 79. These are associations in the real data. They are causal effects only in the decoder. No six-column example occurs among the **25** no-grid validation pages with this level of count evidence. The system can produce a genuine training convention that is poorly represented in validation.

I separately evaluated the **51** validation pages across both grid states with terminal or corroborated counts. This excludes censored, proposed and unknown cargo counts. Over 153 first draws per arm the sampled count matched that page 66 times for depth and 62 for owners. Supplying the observed cargo count improved four-way port direction agreement from 73 to 87 and 67 to 95 of 150 trusted pairs, counting missing generated endpoints as misses. Coverage of the observed agent field rose from 38 to 46 and 43 to 50 of 105 trusted positives. First valid density successes improved only from 133 to 135 and 145 to 147. Supplying a true column count helps recover part of the arrangement but leaves substantial uncertainty. A free generator has no such oracle.

## What to test next

Preserve the partition representation for the next comparison. Give the generator a learned joint choice of form conventions before it serializes the tree. Test whether a sampled structure for the route fields, a role inventory including the agent, and table structure together predict the remaining arrangement better than using the cargo count as the first major clue. Fit these observations from the training side, withholding ambiguous endpoints and retaining lower-bound count likelihoods. Compare against the current decoder with the same empirical count mixture and against a shuffled association control within supported count, style and grid groups. Evaluate joint distributions on held-out families, especially ports, agent and signature placement within each column regime, plus anonymous near-copy rate, repetitions, physical yield and printed ownership. Several counts and combinations are thin enough to need pooling and uncertainty reporting. Avoid a fixed five-column preference or a target agent percentage taken from validation.

The evidence supports testing the intervention. It does not prove that the architecture is incapable of learning these dependencies, that the validation mix represents UAE traffic, or that this will increase extraction F1. The counterfactual draws were evaluated at topology only. No weights, labels or production paths were changed.

## Reproduction

The [aggregates and field key](structure.json) are public within this repository. Private scratch and ledgers remain under the local checkpoint archive. Run the following from the repository root with the archived Stage C partitions and placement outputs available. The control and cargo studies used CPU with one thread each, taking 98 and 121 seconds on the shared machine, with peaks of 964,000 and 1,080,000 KiB RSS. The original split loader, tree canonicalization, paired ledger selection, sampler and prefix checks were used. The anonymous edit-distance calculation was checked against full dynamic programming on 160 random sequence pairs.

```bash
bash "$HOME/.local/share/documentparsing/checkpoints/r38-layer1-qualification/structure/run.sh"
```
