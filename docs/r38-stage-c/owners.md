# Stage C · Let the decoder see which mandatory names are still missing

**The intervention improved the chance of getting a usable cover on the first attempt. It also doubled the rate of repeated page counters and reduced agreement with real ordered sibling relationships.** Its advantage after two attempts depends on what quality issues the measurement includes. I would retain both checkpoints for development. Neither qualifies as an unconditional replacement.

## Diagnosis and intervention

I replayed the 765 first draws from the [fixed 1,200-update depth comparison](topology.md), with the existing cover prose limit in effect. Of 100 invalid trees, 97 lacked a required name. Of these 97, 94 had exactly the requested number of compartments and 74 lacked only one name. The model was often using the right amount of space for the wrong mix of roles. The [freight investigation](freight.md) separately established that the omission often survives when only the last part of the tree is redrawn.

I tested a single change to the depth arm. For any prefix of cover tokens we know whether the shipper, consignee, notify party, bill number, cargo canvas and two ports have been named. If the freight grid has been requested the same holds for the freight charges owner. The [experiment code](../../scripts/flow_v8_count_trial.py) reads required names directly from the [packet rules](../../src/document_ocr/synthesis/flow_v8/packets.py). It adds one learned 256-dimensional vector per required name that has yet to occur. All eight vectors start at zero. There are 2,048 new parameters. The other weights and initial outputs match the control.

The cover role must have been observed before any name is requested. The freight bit also needs an explicit positive grid token. Unknown grid status contributes no freight request. An unnamed occupied compartment consumes space, supplies the existing occupied-field event loss and never certifies a particular name. The state means *name not yet observed*. It cannot distinguish an absent owner from a present owner whose label was withheld. There is no separate target requiring the state to reach zero. The decoder remains free to close at any point the original grammar permits. No role, order, count, grouping or output token is forced by the intervention.

I replayed the training and validation token streams through this counter. The final state agreed with the independent set difference between required and decoded names on all 3,188 and 173 pages. It stayed inactive throughout all 1,624 and 79 non-cover pages. In the 161 training and five validation covers with names still missing at the end, 158 and four contain unknown leaves. No evidence or label was changed. No future role is passed to the model. The same total K is supplied to both arms, sampled from training frequencies for free generation and privileged on the separate oracle panel.

The three fits used seeds 41–43, the C split, the exact minibatch sequences of the paired depth runs verified by fingerprint, and the original learning rate schedule stopped at 1,200 updates. No checkpoint selection or outcome-dependent tuning took place. All six sets of outputs use the original paired prompts, quantiles, grammar and acceptance checks. The legal limit is a separate packet-policy ablation in both arms. No root guard is used.

## Results before placement

| C model | Prose cap | First valid /765 | First joint /765 | Joint after one retry /765 | Stress joint /432 | Oracle joint /282 |
|---|---|---:|---:|---:|---:|---:|
| Depth | off | 608 | 607 | 722 | 338 | 215 |
| Owners | off | 629 | 627 | 717 | 333 | 219 |
| Depth | on | 665 | 664 | 743 | 369 | 246 |
| Owners | on | 711 | 708 | 756 | 391 | 263 |

Joint means valid and in the requested density class. Exact K hits among all first capped replay trees fell from 743 to 732. Joint success rose from 224 to 233, 219 to 238 and 221 to 237 across the three seeds. The sparse, medium and dense totals rose from 103 to 130, 423 to 435 and 138 to 143. Trees missing required names fell from 97 to 52, with the grid owner missing on 41 versus 20 of the 393 grid requests. Among 87 sparse grid requests this fell from 23 to 12, and joint rose from 55 to 71. Without the prose limit the first-attempt gain did not persist after one retry or on the stress panel.

The capped oracle comparison reveals a different effect. Trusted role intersections are essentially unchanged at 5,727 versus 5,731 of 7,518. Ordered sibling intersections fall from 653 to 601 of 2,793. On accepted first replay draws, page-number repeats rise from 30/665 to 60/711, unusual named multiplicities from 18 to 31 and duplicate booking references from one to five. Exact training bodies are broadly stable at 17 and 16. More names reliably present does not establish that each owner has the correct neighbors.

### Can it repair the end of the same failed tree?

I used the [redraw experiment](../../scripts/flow_v8_freight_redraw.py) on the **same frozen depth failures** for both models. Each gets the same original K and the second attempt's token quantiles. The original model missed the owner on 23 sparse replay prompts. Three also lacked the cargo canvas and cannot anchor this suffix test. Of the remaining 20, joint results for depth versus owners are 12 versus 14 with a fresh whole draw, nine versus 13 with the header held fixed, 12 versus 15 with half the pre-cargo body fixed and seven versus nine when the prefix through cargo is held fixed. On the 13 corresponding stress failures with cargo, fresh whole draws give seven versus nine and suffix redraws six versus seven.

I also tested all original sparse grid prefixes with a cargo canvas, including successful ones. Keeping the original depth prefix up to and including the canvas, then drawing the rest with the alternate token stream, produced 55 versus 56 joint on 82 replay cases and 51 versus 53 joint on 71 stress cases. The new arm's free-draw improvement is much less visible with the earlier decisions held fixed. A suffix-only replacement looks weak.

To check dependence on the learned state, I reloaded each owners model, replayed all 159 sparse grid first draws and verified exact token agreement in all 159. I then zeroed only the eight projection vectors in memory and replayed those inputs again. Joint fell from 71 to three of 87 replay and from 60 to one of 72 stress. This confirms reliance on the new state. Removing an input after training is an artificial distribution shift. The paired depth training control is the appropriate estimate of benefit.

## What survives placement

In the [placement experiment](placement.md), first delivered joint rose from 549 to 588 of 765 and two-attempt joint from 692 to 705. Joint with only the planned pages remained 494. I independently joined each chosen placement back to the exact topology tokens, verified both attempts, and counted what remains if we decline to credit selected covers with multiple page-number compartments. The [Clerk](../../src/document_ocr/synthesis/flow_v8/clerk.py) collects every such slot and tries to print the same page index in each. The sensitivity test uses no alternate selection and retains the original denominator. A repeated compartment merits inspection. It cannot prove successful printing of both instances or a defect in the reference form.

| Joint and at most one page counter | Depth | Owners |
|---|---:|---:|
| First topology /765 | 635 | 648 |
| First delivered /765 | 524 | 537 |
| Two attempts delivered /765 | 661 | 649 |
| Two attempts planned pages only /765 | 471 | 452 |
| First delivered sparse grids /87 | 43 | 62 |
| Two attempts delivered sparse grids /87 | 70 | 76 |

The two-attempt advantage reverses under this definition. Sparse grid improvement persists, but style and relationship fidelity remain uncertain. Among 70 versus 77 delivered joint sparse grids, signatures occur on 58 versus 64. The ordered pair of charges below cargo and left of signature occurs on nine versus eight. Unique anonymous shapes rise from 69 to 76. Six-column grids increase from 21 to 29. Median width among single owners rises from .559 to .621 of page width, versus .465 in the seven observed sparse grids. Seven observations are inadequate for a universal size restriction.

A useful next distinction is between mandatory role coverage and the identities and relative positions of optional or repeatable fields. The new state tells the model about the former only. The observed repeat changes justify testing occurrence information for the latter and measuring how much the sibling deficit reflects changes in footer grouping. No evidence supports banning every repeated role.

## Reproduction, runtime and limitations

Use the [topology reproduction setup](topology.md#reproduction-and-safeguards) and run the training command with `--arms owners`. Generate `owners-41-1200 owners-42-1200 owners-43-1200` once with and once without `--legal-mask`. For the paired repair study load each corresponding `depth-{seed}-1200` ledger with `read_ledger` from the [freight analysis](../../scripts/flow_v8_freight_owner.py). Call `run` from the redraw script with that same ledger for both models, reversing execution order on seed 42. For the expanded prefix test keep every sparse grid first draw with a cargo canvas, slice through the first canvas, and pass those prefixes to `generate` with the original K, second attempt seed and legal limit. For the zero intervention copy the model and zero only `net.owners.projection.weight`. The [aggregate export](topology-results.json) includes all 18 fits, 66 panels and the separate follow-up measurements under `owner_probes`.

Three owner fits took 161 seconds of training-loop time on the shared 4090, with peak allocated tensor memory of 1,201 MiB. I repeated the [CPU timing control](topology.md#time-and-capacity) on the two fixed-step capped arms, alternating arm order. On the same 288 requests, depth returned 251 joint in 12.67 seconds and owners 261 in 13.50 seconds. The net rates were 19.82 and 19.33 joint per second. These are within-run comparisons on shared hardware. Peak process RSS was 741,508 KiB for this benchmark and 772,288 KiB for the prefix study. The combined count, shared-condition, packet and freight suites passed 61 tests, including the new causal state, cache parity, unknown semantics and initialization checks. Ruff passed. The experiment has no production impact. No new extraction run or independent real-document trial was performed.
