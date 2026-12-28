# Stage C · What the topology model actually controls

The [follow-up on unfilled roles](owners.md) extends the three initial model arms with a fourth paired test. See that report before choosing a checkpoint.

## Question and frozen comparison

A sparse cover means at most 22 compartments, medium 23–32 and dense 33 or more. An occupied but unnamed field consumes one compartment. A spacer consumes none. A cargo grid consumes a compartment even if it has six internal columns. No quantity in this experiment refers to the amount of shipment text.

The [A/B replay](../r38-ab-20261227/curriculum.md) found that Mode A frequently returned medium covers when asked for other sizes. That measurement was downstream of inner retries, placement and selection. Here the denominator starts **before the first draw**. The first question is whether the tree decoder can deliver the requested size while simultaneously supplying a useful arrangement of relevant fields. The second is whether doing so improves physical placement. The third is whether the same behavior holds for actual held-out controls.

The comparison uses the [ordinary training objective](../r38-ab-20261227/training.md), including support for censored table counts and unknown identities. We keep the original training and validation separation, sample by visual cluster weights, and never supply a validation tree to the decoder. I checked the compiled B token counts against the number of fields on every training and validation page and found zero differences. B has 3,214 training pages and 175 validation pages. C has 3,188 and 173. Comparison of the raw JSON lines for designated fronts found **1,564 training and 94 validation rows byte-identical across releases**, including weights and order. The change to the pool still alters the random stream of sampled pages. Conclusions from the comparison across these datasets concern the whole training intervention.

## What was trained

* The [experiment runner](../../scripts/flow_v8_count_trial.py) initializes the six-layer, 256-wide, eight-head topology LM from scratch. Direct uses the ordinary model. Count adds two embeddings at each position. The first supplies a requested total K. The second supplies K minus the number of occupied fields emitted so far, including the current input token. The next token remains unknown. The remaining counter saturates at zero if generation overruns the target, and we measure the miss. The experiment never inserts fields, trims trees, or rewards an anonymous role as a named assignment.
* For deployment controls we estimate a categorical frequency table for K within each requested density from cluster-weighted **training fronts**. We use this pooled law across style and grid controls as the first intervention. For two requests in the same density regime, the LM still sees the requested style and grid separately. We record support for each joint combination. For the 94 held-out front prompts the count branch receives the true K plus the usual role, style, grid and density controls. It must choose both column counts and generate a complete tree. The direct branch never sees K. Exact count hits on this panel show use of privileged information and cannot establish superiority on their own.
* Seeds 41, 42 and 43 initialize the common parameters identically across arms. We reset the dropout stream after construction. Each pair uses the same weighted minibatches, batch size 64, AdamW, initial warmup of 150 steps toward .0004 followed by cosine decay through a 3,200-step maximum, gradient clipping at one and .02 label smoothing on point observations. Dynamic right trimming uses the longest row in each minibatch. No active tokens are removed. Checkpoints use validation event likelihood every 100 steps with eight non-improvements ending a run and a minimum change of .0001. We also evaluate a common fixed 1,200-update checkpoint independent of validation selection. The count branch's teacher-forced loss is conditional on the true K and should only be used within that intervention. Its value excludes the cost of predicting K.
* We preserve the earlier v8.3 checkpoint and score its free draws through exactly the same sampling code. It was trained under different labels and model selection. It is the relevant operating comparator, while the paired direct run is the experimental control.

## What counts as a success

The [sampling script](../../scripts/flow_v8_count_sample.py) reads the same 255 Mode A prompts from both archived campaigns in order, followed by 144 stress prompts with eight replicates in each of 18 style × grid × density combinations, and then the 94 front validation prompts. Eight replay prompts and 48 stress prompts have **zero** matching training fronts for the joint condition. Each request gets two complete attempts. All 986 draws per checkpoint remain available including failures. Seed 713919 supplies one independent count quantile and one token stream seed per attempt, with count quantiles unnecessary for the real panel. Position-indexed uniform draws apply to sorted probabilities at temperature .92 and nucleus .95. The streams align across checkpoints even if a different branch length is emitted. This reproduces the sampling law, using a distinct implementation and random stream from production. The controls coincide with A/B, the generated trees need not.

[Metrics](../../scripts/flow_v8_count_metrics.py) report validity under the grammar, complete semantic checks and cover compartment gate. A valid tree has both ports and the requested freight owner when required. Joint success means validity **and** realized density equal to the request. The two-attempt result selects the first valid tree, even if it missed the density target. There is no search for a better density among otherwise valid attempts. A separate physical assessment places the draws and uses its own explicit selection rules.

For structural similarity we count intersections of field multisets and of directed sibling links. A sibling link is the split axis and ordered role pair of adjacent direct leaf children after omitting spacers. Real endpoints must have V2 or paired-reader identity support. The 94 validation covers contain 2,506 such roles and 931 such sibling links. Each generated proposal is compared to the real page with the same controls. These recall diagnostics measure correspondence with one possible arrangement. Valid alternatives may share little with the observed one. We also record how often links occur anywhere among the training fronts, whole-tree copies, and novel role multiplicities above any corroborated training count among named repeatable fields. An unprecedented multiplicity is an audit flag. It need not mean the form is physically invalid. Per-seed unique inventory counts include multiplicity and ignore geometry and order. Sums across seeds are **not** global unique counts.

## B results before correcting the secondary pages

For each seed the replay denominator is 255, comprising 51 sparse, 153 medium and 51 dense requests. The validation rows below are percentages of trusted roles and sibling relationships recovered before rejection. The same 94 controls recur for each seed.

| Arm | Selected update | Valid first | Joint first | Joint after one retry | Stress joint /144 | Role recall | Link recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen v8.3 | archived | 214 | 156 | 180 | 63 | 70.9% | 22.6% |
| Direct 41 | 1,300 | 205 | 138 | 169 | 67 | 70.7% | 18.9% |
| Count 41 | 1,100 | 182 | 167 | 211 | 96 | 65.4% | 15.8% |
| Direct 42 | 1,100 | 175 | 133 | 169 | 58 | 70.6% | 24.9% |
| Count 42 | 900 | 195 | 189 | 236 | 80 | 71.6% | 18.8% |
| Direct 43 | 1,400 | 200 | 156 | 185 | 73 | 72.3% | 22.1% |
| Count 43 | 1,200 | 210 | 207 | 241 | 101 | 71.3% | 18.6% |

Across 765 matched requests per arm, joint success improves from 427 to 563 on the first attempt and from 523 to 688 after one retry. Validity changes from 580 to 587 first and is identical at 718 after retry. The sparse, medium and dense joint totals move from 40, 336 and 51 to 95, 367 and 101. Exact K matches across all first draws increase from 64 to 582. Valid first draws have 530 versus 575 distinct inventories summed over seeds. Exact training bodies decrease from 19 to eight. Yet uncommon named repeats increase from eight to 28. Sibling relationships familiar from training decrease from 6,422/6,545 to 6,099/6,301. On actual held-out prompts the count intervention improves exact K hits from 20/282 to 197/282, while valid first draws fall from 209 to 190.

**The selected checkpoint matters.** At a common 1,200 updates, first-attempt joint rises from 414 to 533 while validity falls from 595 to 550. After one retry joint rises from 502 to 682. On the oracle panel role intersections move from 5,377 to 5,437 out of 7,518 and sibling intersections from 604 to 607 out of 2,793. Compare this with 5,351 to 5,222 roles and 614 to 495 links for the likelihood-selected checkpoints. A loss change is a poor proxy for the practical decision. It also matters how validation is weighted. Selecting retrospectively by the lowest equal-page loss would move the direct checkpoint on seeds 41 and 43 from steps 1,300 and 1,400 to 1,100 and 1,200. The count checkpoints would be unchanged. These alternate steps were not used for selection.

## Premature closing and excessive legal blocks

I found a severe short-output failure on some of the first count checkpoints. For example, on request fv8_1743001_00008 the requested count was 31. The seed 41 count checkpoint emitted a short header and then closed the root. The resulting tree lacked a consignee, cargo canvas and freight owner. Across all 986 draws of this checkpoint, 59 finished with eight or fewer fields. The smallest target was 17. This rules out a mistake limited to the boundary between two count bins.

The optional root guard masks **only** the root closing token when the current total falls below the requested interval and there exists a concrete syntax-valid path to its lower bound. It leaves the upper bound unconstrained. With s open child slots and a branch limit b, q new groups allow s + q × (b − 1) new fields. We require enough remaining tokens to emit the missing fields, two tokens per extra group and the terminal root close plus EOS. We check that a nested chain of that many groups fits the depth bound and require enough distinct admissible non-vessel roles for the witness. The witness chooses no output roles. This test is intentionally sufficient and conservative. It cannot certify plausible field choices. The model still owns placement of those fields in its tree, and the same independent rejection checks run at completion.

A second conflict is between the [general grammar](../../src/document_ocr/synthesis/flow_v8/grammar.py), which admits six legal prose leaves, and the [cover packet gate](../../src/document_ocr/synthesis/flow_v8/packets.py), which rejects more than three. Of the 1,564 B training fronts, 33 have four or more structural legal prose labels. The actual density of print is separate from the number of labels. We tested the existing three-block cover cap inside decoding. We left the other page types and training targets untouched.

### Cheap guards can improve the wrong statistic

| Checkpoint and cover decoding policy | Valid /255 | Joint /255 | Joint after retry /255 | Stress joint /144 |
|---|---:|---:|---:|---:|
| Frozen, existing | 214 | 156 | 180 | 63 |
| Frozen, root guard | 209 | 183 | 218 | 88 |
| Frozen, root guard plus packet prose limit | 217 | 191 | 221 | 94 |
| B direct 41, existing | 205 | 138 | 169 | 67 |
| B direct 41, root guard | 205 | 173 | 205 | 84 |
| B direct 41, both | 223 | 188 | 210 | 102 |
| B count 41, existing | 182 | 167 | 211 | 96 |
| B count 41, root guard | 199 | 196 | 232 | 114 |
| B count 41, both | 214 | 211 | 237 | 123 |

**Do not use the root guard as a stand-alone density fix.** The final structural check would miss the following problem. For every paired valid intervention draw, strip the last root close and EOS from the original output. When exactly the same token prefix is retained, inspect the additional occupied fields in order. With both guards on frozen v8.3, 29 such replay first draws append fields. Of 114 extra fields, 71 are generic static boxes. In 22 of those 29 cases every extra field belongs to generic static boxes, generic reference boxes, legal prose or page numbers. For instance, fv8_1743001_00007 originally stops at 28. With both guards the model emits **seven more static boxes**. It reaches the dense interval while displaying no evidence of a more capable plan.

B direct 41 with both guards shows 75 generic static boxes among 203 appended fields across 38 cases. With B count 41 the same intervention adds 24 generic static boxes among 451 fields across 30 cases. Only one of these 30 consists exclusively of the four broad auxiliary roles. Some extensions are very large because decoding would have stopped in the header. Extending an already malformed tree still carries quality risks. We therefore separate learned behavior, packet policy enforcement and forced continuation in all conclusions.

### Why some requested identities remain difficult

A structural label can be withheld even if an earlier proposal suggested a plausible name. I matched the encoded front roles to the underlying proposals. The following counts are page counts. The freight population uses the actual shared effective grid condition.

| Field | Training fronts without a named token | Among them, retaining the proposed name | Isolation groups of missing cases |
|---|---:|---:|---:|
| B/L number | 81/1,564 | 65 | 9 |
| Notify party | 4/1,564 | 4 | 4 |
| Shipper | 3/1,564 | 3 | 2 |
| Consignee | 2/1,564 | 2 | 2 |
| Loading port | 3/1,564 | 1 | 3 |
| Discharge port | 5/1,564 | 1 | 3 |
| Cargo canvas | 34/1,564 | 33 | 11 |
| Cargo header | 47/1,564 | 47 | 17 |
| Freight owner when grid requested | 39/920 | 39 | 15 |

Ten of the 39 missing freight owners occur on verified grid-positive fronts. A proposal remains a hypothesis. A positive grid condition can constrain a set of possible owners without supplying a unique box identity. Without resolving the conflict we cannot convert those labels into certified identities. There are also zero booking-reference duplicates and only one page-number duplicate in the full 1,564 front training inventories. The active grammar allows two copies of each. Uncommon generated duplication warrants assessing role occurrence **together with** relative placement. A simple stricter multiplicity threshold would hide genuine repeated bill numbers and signatures.

## Support for exact field counts

The requested total is more specific than the density bucket. Among the 255 first replay draws, 232 have at least one training front matching style, grid and **exact** field count, another 15 have the style, grid and density bucket but lack that exact count for that combination, and eight lack even the three coarse controls. Every free request uses a total seen on a training front. Among the 94 oracle requests, 82 have the exact joint combination and seven have the count somewhere among training fronts. Five have no front supporting that count. Their identities matter.

* Two validation fronts have 17 fields. C training contains that total on five staged riders and nine staged legal pages, without a designated front.
* One validation front has 41 fields. One staged rider has that count.
* Two validation fronts have 42 fields. There is **no** example of that total among the entire 3,188 fitted pages. The learned total embedding for 42 therefore has no direct training signal. The separate remaining-count embedding can still see a remainder of 42 on larger pages.

This is a specific limitation of the experimental categorical total representation. Count control tested here provides no evidence of smooth generalization to arbitrary unseen totals.

### Does borrowing the nearest total vector solve the gap?

I replayed just the five unsupported validation cases through all three selected C count checkpoints on CPU. For each page I drew 24 fresh token streams using NumPy default_rng with seed 20261227, integers in the half-open interval [0, 2³²), in validation order with all 24 draws contiguous. The same quantiles were reused for every intervention and training seed. K itself, the remaining counter, the prompt and all other weights stayed fixed. In isolated copies I substituted only the total embedding for K with the nearest observed front vector, 18 for 17, 40 for 41 and 43 for 42. A third arm used linear interpolation of vectors for 40 and 43 where those bracket the requested value. There was no extrapolation below the smallest supported front total. This diagnostic deliberately used the unconstrained decoder. No checkpoint or runtime mapping was changed.

| K | Distinct fronts | Joint success with original vector | With nearest vector | With interpolation |
|---|---:|---:|---:|---:|
| 17 | 2 | 35/144 | 59/144 | outside support |
| 41 | 1 | 18/72 | 15/72 | 12/72 |
| 42 | 2 | 10/144 | 20/144 | 24/144 |

At 17 the nearest vector improved joint performance while exact count matches fell from 127 to 117. At 42 even the better of these interventions stays below 17% joint success. The small number of distinct prompts limits interpretation. A categorical representation can have a real missing-support problem, yet changing this representation alone need not solve the role and grouping failures. There is no basis here for a nearest-neighbour replacement at inference. A future count representation should expose ordinal distance while keeping the observed remaining budget. It should be evaluated by leaving out count values deliberately and preserving the original deployment and stress prompts.

## Corrected C and a targeted cap experiment

The same training, validation and generation protocols now run against the corrected secondary-page split. I retained the original direct and count arms, plus an ablation that **only enforces the existing three-block cover prose limit during decoding**. In these rows the model can always choose to close the root under the original syntax. It never has to reach K or a density floor. All original activation gates still apply.

| Arm | Selected update | Valid first | Joint first | Joint after one retry | Stress joint /144 | Role recall | Link recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen, existing | archived | 214 | 156 | 180 | 63 | 70.9% | 22.6% |
| Frozen, prose cap | archived | 217 | 158 | 182 | 63 | 70.9% | 22.7% |
| Direct 41 | 1,400 | 203 | 153 | 177 | 71 | 71.6% | 21.5% |
| Direct 42 | 1,500 | 225 | 164 | 179 | 74 | 73.8% | 23.8% |
| Direct 43 | 1,200 | 221 | 152 | 174 | 67 | 71.7% | 23.0% |
| Count 41 | 1,000 | 184 | 180 | 224 | 92 | 73.5% | 22.9% |
| Count 42 | 1,000 | 186 | 178 | 232 | 90 | 70.8% | 23.0% |
| Count 43 | 1,200 | 188 | 182 | 231 | 95 | 74.1% | 20.2% |
| Direct 41, prose cap | 1,400 | 214 | 159 | 178 | 72 | 71.4% | 21.4% |
| Direct 42, prose cap | 1,500 | 235 | 171 | 182 | 82 | 73.9% | 23.8% |
| Direct 43, prose cap | 1,200 | 225 | 155 | 175 | 69 | 71.7% | 23.1% |
| Count 41, prose cap | 1,000 | 205 | 200 | 236 | 104 | 73.5% | 22.7% |
| Count 42, prose cap | 1,000 | 202 | 192 | 237 | 107 | 70.8% | 23.1% |
| Count 43, prose cap | 1,200 | 203 | 196 | 241 | 107 | 74.3% | 20.4% |

* With ordinary decoding, replacing direct with count supervision raises joint success from 469 to 540 out of 765. Validity declines from 649 to 558. Fixed 1,200 updates gives the same direction, joint 457 to 566 but validity 649 to 588. This reproduces the size versus validity trade-off. Comparing B to C under the original decoder, direct improves from 580 to 649 valid but count declines from 587 to 558. Correcting labels does not reliably improve all of these distributions.
* At the same prose cap, count moves first validity from 674 to 610 but first joint from 485 to 588. After one retry those numbers are 754 versus 740 valid and **535 versus 714 joint**. First joint moves from 45 to 102 on sparse prompts, 386 to 371 on medium and 54 to 115 on dense. The apparent global win masks a loss on the most common density. Count wins first joint on each seed. The same pattern holds on the balanced stress panel, 223 versus 318 joint first draws of 432, but 370 versus 334 valid.
* The cap significantly helps these arms relative to their own unconstrained proposals. The mechanism also changes the composition of accepted outputs. In C count 41 the cap changes 43 first replay trees. The total number of legal blocks drops by 56 while generic static boxes increase by 28. C count 42 changes 24 trees with legal blocks down 27 and generic static boxes down three. Distinct outcomes across seeds argue against interpreting every accepted replacement as beneficial.
* Among the first valid-at-first-draw outputs, comparing direct plus cap to count plus cap yields 564 versus 593 distinct inventories summed by seed and 15 versus eight exact training bodies. Novel named repeat flags go from nine to 29. Repeated page counters go from 11 to 34 and duplicate booking references from one to five. Familiar ordered sibling links decline from 98.37% to 97.05%. The new capacity to obey size comes with measurable owner and grouping costs.
* Where the 82 exact control combinations have training support, count plus cap gets 209 valid and 197 jointly correct of 246, compared with 226 and 151 for direct plus cap. Trusted role and sibling recall under count are 73.5% and 22.8% versus direct 72.2% and 22.6%. At the seven prompts with count support but a new combination, the count arm gets 14 valid of 21 versus 20 direct. At the five unseen front totals, it gets eight valid of 15 versus 13 direct. These small strata are for diagnosis.

**A constraint in the packet system is not a law of real forms.** Among 1,564 training and 94 validation fronts, 33 and four have at least four structural legal prose fields. Seven training fronts and one validation front have four or more V2 role grants specifically for legal prose. The three-block cap tests compliance with the current packet path. It would be inappropriate to discard these real observations to make training agree with the cap. A later policy should distinguish legitimate multiple legal blocks from duplicated filler. This experiment makes no change to the deployed grammar or acceptance policy.

## Explicit stack depth

A total alone can influence the number of fields but still leave an ambiguous closure decision. A CLOSE token after the last field of one group means something very different when there is a containing group still open. In a valid serial prefix the open stack depth equals the number of H/V opens minus closes. This is free at generation time. I added a learned nine-entry depth embedding, one for each reachable depth including zero, alongside the total and remaining-count embeddings. It uses only the input prefix up to the current token. The training and incremental inference tests compare logits at every prefix. There is no final-tree hint and no root guard on this arm. The prose cap remains a separate ablation.

The intervention was motivated by observations on B and checked on C. Both releases use the same staged validation fronts. The development data were examined more than once. The probes identify the effect of this intervention on these controls. They do not constitute an independent estimate on new bills.

### Comparing at the same update

All three arms here use the corrected C dataset. The total denominators are 765 replay, 432 stress and 282 oracle controls including all seeds and failures. “Exact K” compares each first draw with the supplied or, for direct, deliberately hidden sampled target. Exact K and role and sibling intersections include trees later rejected by the validity check.

| C model | Prose cap | First valid | First joint | Joint after one retry | Exact K | Stress joint | Oracle role recall | Oracle link recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Direct 1,200 | off | 649 | 457 | 521 | 55 | 204 | 71.8% | 21.7% |
| Count 1,200 | off | 588 | 566 | 689 | 635 | 292 | 73.4% | 19.9% |
| Count + depth 1,200 | off | 608 | 607 | 722 | 745 | 338 | 76.0% | 23.3% |
| Direct 1,200 | on | 675 | 478 | 530 | 53 | 218 | 71.9% | 21.8% |
| Count 1,200 | on | 632 | 607 | 714 | 632 | 328 | 73.6% | 20.1% |
| Count + depth 1,200 | on | 665 | **664** | **743** | 743 | **369** | **76.2%** | **23.4%** |
| Count + depth selected | off | 546 | 544 | 673 | 741 | 275 | 75.2% | 20.9% |
| Count + depth selected | on | 626 | 623 | 717 | 740 | 331 | 75.8% | 21.1% |

The sharpest finding is the difference between **getting the size right** and **putting the right things inside it**. In the fixed-step capped depth arm, 764/765 first draws are in the requested density class. Only 665/765 pass the existing semantic and structural gates. Of these 665, only one has the wrong density. Across all six depth evaluations without the cap, fixed and selected, zero of 1,530 first replay draws collapsed to eight fields or fewer. Free closure remains enabled.

The fixed-step capped first joint totals by seed are 164, 159 and 155 for direct, 202, 209 and 196 for count and 224, 219 and 221 for depth. After one retry depth gives 250, 247 and 246. In sparse, medium and dense strata, first joint changes from 48/153, 380/459 and 50/153 direct to 103/153, 423/459 and 138/153 depth. These results address the control objective across the tested seeds. The three seeds share the same 255 prompts. They cannot be treated as 765 independent bill families.

**Validation selection deserves separate attention.** Validation event loss selected the depth models at 700, 800 and 800 updates. The loss increased from .954, .959 and .968 to .995, .986 and .998 at update 1,200. Yet the capped first joint counts increased from 205, 200 and 218 to 224, 219 and 221. Changing to an equal-page loss would select those same three earlier checkpoints. Considering only the event loss on the designated fronts would select 700, 900 and 1,100. No claim follows that the latest step is always better. The two measurements answer different questions. A future selection rule should be fixed in advance on development prompts, include first-draw structural validity and control success, and check placement, duplication and family coverage on a separate untouched set.

### What the improvement still costs

* **Correct count can coexist with a poor inventory.** On the oracle panel, the fixed capped depth model gets 278/282 exact K hits and 246/282 jointly correct. On the 82 controls with exact joint training support it gets 223/246 valid and 222/246 jointly correct. Seven novel combinations of known front totals yield 17/21 jointly correct. The five unsupported front totals yield 15/15 exact count hits but only 7/15 jointly correct. No change to a K embedding alone can certify those arrangements.
* **The freight owner remains the most frequent individual omission.** Among 393 first replay requests with grid required, the fixed capped direct, count and depth arms omit the owner 33, 52 and 41 times. On the 87 sparse grid requests the corresponding counts are eight, 21 and 23. This is the loss hidden by better aggregate density. Only **seven** training fronts combine sparse and grid. The [support study](support.md) examines whether count choice itself explains that failure. Other depth errors include 20 missing B/L numbers and four detached cargo headers. More than one error can apply to a page.
* **More valid trees can still contain atypical repeats.** Among accepted first draws, direct, count and depth yield 581, 598 and 628 distinct inventories summed by seed. The numbers of exact training bodies are 25, 20 and 17. Unprecedented named role multiplicities flag five, 26 and 18. More than one page-number compartment occurs in seven, 19 and 30. The trusted training set recognizes 98.18%, 97.54% and 97.98% of ordered sibling links. Depth therefore narrows the gap on local associations while leaving a measurable page counter problem. Raw diversity counts should be read alongside the different numbers of valid trees.
* **The endpoint is a complete, physically usable form.** These first-stage counts cannot establish it. The [placement experiment](placement.md) measures what survives geometry, the packet checks and downstream operations, including the independent correction to the route and notify collision test. The [joint model comparison](joint.md) addresses a different architectural choice. Neither the tree-level improvement nor a lower training loss measures extraction F1.

Among the first three arms, the depth arm at the common checkpoint is the strongest candidate here for a **controlled cover topology** comparison. Its benefit comes from representing count and structural state, without forcing a root extension. The cap remains an experiment specific to the current packet path. The most useful remaining question is whether the model can represent the inventory of required owners jointly with the total. For example, a requested freight grid supplies evidence that a freight owner is needed. It does not choose which masked region should acquire the role. An experimental inventory target could use confirmed roles directly, train a set of possible assignments on genuinely ambiguous pages, and update the remaining inventory as a subtree is emitted. Evaluate missing-owner rates separately on sparse grids, unseen totals, ordered links and rare repeats, preserving the same original failure denominators. The [additional experiment](owners.md) tests explicit missing-name state while leaving ambiguous assignment training open. No provisional identity was promoted and no component was deployed on the basis of these comparisons.

### Time and capacity

I generated a CPU timing control through sampling and packet validity for all three selected checkpoints under the cover prose restriction. For each seed I sampled 96 of the 255 first requests without replacement using NumPy default_rng seeded once with 20261227. Each arm saw the same four batches of 24. I warmed each model, rotated arm order by seed and batch, and used one CPU thread for the timed process. Initialization and placement are excluded.

| Selected model | Draws | Valid | Joint | Elapsed seconds | Joint per second |
|---|---:|---:|---:|---:|---:|
| Direct | 288 | 244 | 171 | 15.47 | 11.05 |
| Count | 288 | 232 | 223 | 20.84 | 10.70 |
| Count + depth | 288 | 231 | 230 | 23.13 | 9.94 |

If each seed is restricted to that seed's direct elapsed time and only completed batches count, direct completes all 288 draws, count 168 and depth 168. Joint successes are 171, 129 and 135. The coarse batch boundary leaves unused time. The machine was shared and elapsed times varied. Peak process RSS for this run with the three models was 789,620 KiB. Higher per-draw quality does **not** establish better throughput. An inference decision needs a controlled production-device benchmark of usable pages per second through placement as well as a quality win. No existing inference path was slowed by these separate trials.

## Reproduction and safeguards

[Machine-readable results](topology-results.json) retain per-seed checkpoint decisions, minibatch draw fingerprints, peak device tensor memory, the error histograms, size, support and grouping counts for each panel, the unsupported-K intervention, and the timing control. Entries starting with b/ and c/ correspond to the B and C splits. A bare arm name followed by seed denotes the checkpoint selected by lowest average event negative log-likelihood. A 1200 suffix denotes the fixed step. Owners has only a fixed step and no outcome-selected checkpoint. A legal suffix applies the existing cover prose restriction. A root suffix enables the separate root witness experiment. The support breakdown in this export uses **C** for the distinction between secondary-only and entirely unseen counts. The front controls themselves are identical across releases.

The commands below assume a repository-root working directory, the training environment with synthesis imports on the module path, and an empty output directory per split. Set AB to the existing private r38-ab-20261227 archive and OUT to a separate private trial directory. For B omit depth from training and generation. Repeat generation with the indicated model names and switches for other interventions.

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/scripts:$PYTHONPATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
DATA=artifacts/flow_v8/dataset_r38_stage_c
python scripts/flow_v8_count_trial.py --dataset "$DATA" --out "$OUT" \
  --seeds 41 42 43 --arms direct count depth
python scripts/flow_v8_count_sample.py --dataset "$DATA" --out "$OUT" \
  --traces "$AB/replay/disposition_trace.jsonl" "$AB/shipped2/disposition_trace.jsonl" \
  --release artifacts/flow_v8/stage1_topo_lm_v8_3/best_topo_lm.pt \
  --device cpu --models release direct-41 count-41 depth-41 depth-41-1200
python scripts/flow_v8_count_sample.py --dataset "$DATA" --out "$OUT" \
  --traces "$AB/replay/disposition_trace.jsonl" "$AB/shipped2/disposition_trace.jsonl" \
  --device cpu --models direct-41 count-41 depth-41 depth-41-1200 --legal-mask
python scripts/flow_v8_count_metrics.py --dataset "$DATA" --draws "$OUT"/*.jsonl \
  --output "$OUT/metrics.json"
```

The local archive r38-stage-c/topology under the user's DocumentParsing checkpoint directory contains the B artifacts, with C under c/. The experimental runner refuses completed or partial checkpoints in the intended destinations. An interrupted C run stopped during direct seed 43. The 100-step file was isolated, and both arms for that seed were started afresh. At the 100-step checkpoint validation event NLL differed by approximately .00005 on restart. Identical sample IDs and initialization seeds do not ensure bitwise GPU determinism. The summary uses only completed runs. The separate operator logs include an obsolete PID monitor reporting the interruption. The final model files and run summaries were checked independently.

The shared RTX 4090 shows substantial contention from other training, placement and OCR work. Summed training-loop times across six completed B fits were 421 seconds and across nine completed C fits 1,264 seconds. These totals exclude validation, snapshot writes, interruption losses and per-process initialization. Individual completed runs spanned 30 to 210 seconds. A single block of 100 updates varied between roughly 1.4 and 75 seconds depending on concurrent load. A simple comparison of total elapsed per run would confuse scheduler contention with model efficiency. Peak tensor allocation was roughly 1,199–1,206 MiB for training. A 128-row GPU sampler pass peaked at approximately 365 MiB allocated. The archived and some B runs used GPU sampling, while the C free draws used one CPU thread per process.

I checked the incremental decoder against the original full causal forward pass using the first 16 release draws padded to 116 tokens. At 1,840 next-token predictions per model, CPU argmax differences were zero and maximum absolute logit discrepancies below .000006 on both paired B seed 41 models. One-thread medians for the same fixed prefixes were 18.13 versus 1.00 seconds direct and 19.20 versus 1.33 seconds count, recomputing each prefix versus using the cache. I used three full measurements and five cached measurements after a cached warm-up. The process high-water mark went from 683,324 KiB after the first cached test to 1,042,560 KiB after recomputation and 1,042,668 KiB after both arms. These cumulative RSS observations include the interpreter and model. This benchmark excludes the grammar, output policy and rendering. The experimental cache has no effect on existing production inference.

The [tests](../../tests/test_flow_v8_count_trial.py) cover field counting including disputed identities and spacer exclusion, causal depth, prefix parity, initialization parity, event reduction, nucleus support, root feasibility and insufficient budgets, legal policy agreement, paired attempt accounting, unseen support and preservation of interrupted checkpoints. Combined with the shared condition and packet tests, 55 tests passed. Ruff passed on the experimental files. No topology change has been deployed.
