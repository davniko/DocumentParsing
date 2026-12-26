# R38 | Does the proposed Flow V8 redesign solve the form problem?

**25 December follow-up.** The [trained V8 system review](r38-flow-v8-trained-system-review-2026-12-25.md) checks the production compiler, both generators, the 1,488-bill training file and the ongoing transfer experiment.

24 December 2026 · Independent review and local experimental replay · [Original redesign memo](file:///C:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/flow_v7_first_principles_redesign_proof.md) · [Run 6 audit](r38-flow-v7-post-training-second-audit-2026-12-24.md) · [Earlier layout and OCR experiments](r38-flow-v7-supervision-and-layout-experiments-2026-12-24.md)

## Decision

**Make the recursive partition model the leading candidate for the main body of a cover. Start with a corrected compiler and a round trip through the actual model targets, writer and OCR. Keep V2 unchanged.** The new evidence moves this design ahead of a completely general layout solver as the first model I would test. It also exposes failures that a longer training run cannot resolve.

A recursive partition divides a rectangle into rows or columns and repeats that operation inside each child. Two compartments can share a boundary because one split creates both. That is an excellent fit for the ruled parts of a bill. The crucial advantage shows up on a fresh comparison. Given the same lists of fields, **V8 kept the cargo heading attached to the cargo area on 222 of 225 comparable draws. Run 6 with LACE did so on 12**. Those are repeated draws from 78 requests produced by the learned topology model. A separate set based on real trees gives the same direction.

The strongest reason to pause before scaling is equally concrete. **On the 78 learned covers all 78 passed the current filled-page geometry test. Only 9 retained all tested ordinary values and equipment IDs through OCR.** The current writer omitted half the requested B/L numbers before OCR. Changing only its first-line calculation recovered 21 of them. The generator and the writer both need work.

| Question | Finding | Decision |
|---|---|---|
| Do we have enough material to proceed? | Correcting a page join yields 1,550 candidate cover trees. A broader test decomposes 3,345 named pages. These are different populations and tests. | Use the existing observations first. Preserve uncertainty and every original identity. |
| Is the reported 99.77% agreement meaningful? | Yes, for selected accepted roles. Some uncertain cells have an explicit contrary reading. | Preserve their occupied space and local evidence. Avoid treating every proposed role as correct. |
| Has the architecture made real progress? | Yes, especially for collisions, shared boundaries and alignment. The learned sizing model also beats a simple conditional baseline on the same real trees. | Keep the two stages and test the learned and compositional variants through a common interface. |
| Are the reported ceilings, comparisons and five gates reliable? | Several measurements answer different questions. One discriminator gives .129 when comparing a sample with itself. | Replace those comparisons with paired tests, calibrated controls and actual payload checks. |
| Is there a working multipage, extractor-ready system? | The fitted prototype outputs covers. The page enumeration does not generate or verify packets. | Test page relationships, the clerk and downstream transfer separately. No F1 improvement has been established. |

The observations below distinguish **archived** results in the supplied report, **replays** of the same operations, and **counterfactuals** that change a single operation in memory. All source data, existing training artifacts, external code and repository implementations were left intact. The proof directory provided scripts and aggregate results. I fitted an isolated copy of the scratch prototype locally to obtain forms and weights for controlled comparisons. No paid calls, additional annotation, production training or extractor evaluation were involved.

## 1. What changed my recommendation

The [earlier proposal](r38-flow-v7-supervision-and-layout-experiments-2026-12-24.md#8-which-model-would-i-put-behind-this-contract) already separated form structure, physical realization, writing and evidence. It allowed recursive splits on suitable components and Flow over their free dimensions. The new work actually fitted that decomposition on a much broader set of covers. That is the most valuable contribution of the memo.

### A matched test of the geometry engines

I generated three sets of 78 requests. The first uses the replayed LM trees, the second uses the compositional trees, the third supplies actual held-out tree structures. I gave the archived Run 6 epoch-300 checkpoint each V8 inventory in the same order, including repeated roles, emitted kinds, style and freight flag. I asserted equality on the outputs. Run 6 used the repository's 40-step sampler and the 180-iteration LACE projection. V8 used its 30-step sampler with the prototype's spine snap. Each set used three geometry seeds. The sums below cover **234 draws per row**, across 78 fixed requests. These seeds repeat the same requests. They add no independent real bills.

| Inventory | Engine | Valid geometry / 234 | Overlapping pairs | Cargo contact / eligible | Pass filled geometry / 234 | Cells reported too small |
|---|---|---:|---:|---:|---:|---:|
| Learned tree | Run 6 | 0 | 7,698 | 7 / 225 | 1 | 2,698 |
| Learned tree | Run 6 + LACE | 188 | 57 | 12 / 225 | 200 | 2,819 |
| Learned tree | V8b | **234** | **0** | **222 / 225** | **234** | **1,033** |
| Composed tree | Run 6 | 0 | 7,645 | 11 / 225 | 0 | 2,440 |
| Composed tree | Run 6 + LACE | 189 | 51 | 1 / 225 | 202 | 2,820 |
| Composed tree | V8b | **234** | **0** | **225 / 225** | **234** | **1,053** |
| Held-out tree | Run 6 | 0 | 10,710 | 4 / 207 | 0 | 3,056 |
| Held-out tree | Run 6 + LACE | 179 | 64 | 2 / 207 | 203 | 3,228 |
| Held-out tree | V8b | **228** | **25** | **207 / 207** | **228** | **1,439** |

Contact requires one header and one body, their facing y coordinates within .002 page heights and horizontal overlap over .015 page widths, as in the earlier experiments. Some real designs allow gaps or several headers. This diagnostic tests whether an adjacent pair stays together, with eligibility shown. It does not impose that convention on every bill. The original memo checks the order of the first pair's **centers** only when both roles exist. On the first LM batch that gives 74/75. Only 73/78 have one of each and the entire header above the body. Three lack a cargo body, two lack a header, and the missing sets overlap.

This is a **system comparison at fixed inventory**. V8 receives the grouping tree and counts, while V7 uses the controls its interface supports. The jointly changed representation, training data and sampler preclude attributing the difference to the transformer alone. The generated inventories are also denser than typical V7 observations. Even on the real-tree panel, replacing V8's guessed kinds with the original cached kinds reduced V7 raw collision pairs from 10,710 to 6,922, with 0/234 valid. Omitting all kinds gave 12,695 collisions and 0/234 valid. This sensitivity makes the kind errors important even though they cannot explain the whole failure.

**The shared-grid alternative remains useful locally.** The memo's 83.5% grid validity is from a separate 400-proposal test. I ran its exact global edge-clustering function at .008 on the correctly bound cached rectangles. It passes 1,291/1,370 training and 73/78 validation pages, with mean validation IoU .9734 against those cached boxes. Validation validity is 48/78 without snapping, 72/78 at .004 and 63/78 at .012. This is a reconstruction test with real coordinates, unlike sampling new forms. The number of intersections of a grid also differs from the number of free continuous parameters. A sparse table or shared local tracks can complement the tree. The experiment does not eliminate that option.

### What the learned sizing stage contributes

On the exact same 78 real trees, I estimated centered log splits using the **1,371 training covers only**. I took the median for matching axis, node type, role, number of siblings, position and descendant role multiset. If unseen, I removed count and position, then tested the positional key without descendants, then axis/type/role. These four levels served 4,487, 410, 286 and one node respectively, including roots. I used the training median frame and the prototype's unmodified width decoder. I matched every leaf to its source by traversal identity. These averages weight all 2,466 leaves equally. A novel draw can differ legitimately from a particular real bill.

| Sizing on supplied tree | All-leaf IoU | Three core roles IoU | Coordinate L1 | Valid / 78 |
|---|---:|---:|---:|---:|
| Equal sibling shares | .1442 | .2951 | .0621 | 76 |
| Conditional median | .1967 | .4913 | .0506 | 76 |
| Conditional median + snap | .1971 | .4907 | .0505 | 76 |
| Fitted V8b | .2221 | .5151 | .0470 | 76 |
| Fitted V8b + snap | .2220 | .5144 | .0471 | 76 |

The model adds information beyond a simple prior on this draw. Nearly all of the collision advantage is already present with equal shares. Snapping mostly changes a distributional alignment feature. The raw mean overlap with the actual allocated fields remains modest, and the conditional median controls leave scope for better empirical sampling. This is a more relevant test than comparing .518 with an unrelated role-mean score from V7.

## 2. What the model actually learns from the dataset

### Count a page once, then track its evidence

I reproduced the archived 1,449 cover trees, including ordered roles, boxes, tree and frame, and the 3,209 page successes. Those are two separate experiments. The first is a filtered cover training cache. The second runs a more permissive decomposition over four predicted page roles. It never trains a packet model.

| Population | Archived calculation | Recomputed at the physical source address |
|---|---:|---:|
| Eligible proposals retrieved in the all-page scan | 3,613 | 3,760 |
| With one of four named proposal roles | 3,601 | 3,748 |
| Tree traversal succeeds after allowed omissions | 3,209 | 3,345 |
| Cover proposals with regions in the separate cover selection | 1,816 | 1,920 |
| Trees produced by that cover compiler | 1,449 | 1,550 |
| Training / validation in that compiler | 1,371 / 78 | 1,472 / 78 |

**Two independent identity errors explain why a regeneration should begin with the joins.**

1. The source index uses a physical PDF page. The proposal's `page_index` is a logical ordinal within a bill. Joining on it loses 147 eligible payloads and binds 17 others to the wrong page. One wrong payload survives in the fitted cache at zero-based tree 413. It is a later sheet. Using `source_page_index` with the full native key and checking proposal digests recovers 101 net cover trees under otherwise unchanged selection. The addresses matter in bundles and split documents. See [coverage and packets](r38-flow-v8-checks-20261224/packets.md) and [sampling replay](r38-flow-v8-checks-20261224/groups.md).
2. The cover compiler discards exact identities. Stage 2 then guesses the source inside an isolation group by matching up to eight boxes. **180 of 1,363 selected pages belong to a different source address**, 175 during training and five in validation. Only 52 actually transfer a side or other accepted attribute. Of 2,105 transferred sides, 88 can be checked against the local source and all agree. The other 2,017 lack that support. A direct same-page, same-region join under the same complete-box restriction recovers 4,312 missed sides and yields 59,066 supported sides. Counting partial boxes too exposes 6,916 missed sides. No evidence of protected or train-to-validation substitution emerged in these tests. [Assignment and border audit](r38-flow-v8-checks-20261224/join.md)

The result of 3,345 uses the original broad scan with the corrected address only. A second diagnostic applies all available single-side and role overrides before that traversal and finds 3,346 named successes. Neither calculation certifies those pages. Keep the native address, proposal digest, region ID, field evidence and transform history inside the compiler. Strip source identities at the model boundary.

### Why exceptionally high agreement and substantial uncertainty coexist

The memo's 26,737/26,799 role matches and .99649 box IoU reproduce. Correct addressing improves them to 28,596/28,602 and .99900. The [original regional proof](../scripts/r38_refine/layout_targets.py#L94) normally retains a first reading when other evidence supports it. The comparison therefore measures how closely a selected, partially copied subset resembles its parent. It cannot certify the excluded cells. On the other 28,817 proposed cover slots without a granted role, a second reading agrees on 23,617, explicitly disagrees on 3,518 and is inconclusive on 1,682. The readers share some inputs. Disagreement is a triage signal.

Of the **40,808 leaves used for training**, 21,672 have a granted role, 21,570 a granted kind, 21,353 a complete box, 15,679 confirmed chrome and 19,885 all of role, kind and box. Only two training trees have the last combination on every retained leaf. Among 19,136 training leaves lacking a granted role, 2,373 have an explicit contrary role reading. The proposal cache turns 176 null training roles into `other_static_box`. The model losses use boxes and chrome across all leaves. The reported 23,035 local erasures are an intermediate count across page types. At least one of four adverse evidence flags exists on 6,974. V2 later recovered 1,090 complete boxes and 442 roles within the erased population. [Detailed denominators, masks and role conflicts](r38-flow-v8-checks-20261224/types.md)

**Retain the dense physical observations.** Keep measured sides, uncertain intervals, occupied neighbors and evidence for shared cuts independently. An unknown slot may constrain adjacent space without naming its contents. Give the geometry model a complete feasible partition for each admitted structural example, while supervising the attributes that have support. Where multiple trees remain plausible, retain alternatives or train on the unambiguous subtree. An omitted or disputed neighbor cannot serve as evidence of empty space. To evaluate broader use of provisional roles, draw a fresh stratified review **from the previously ungranted cells**, including conflicts. Measure error by field, group and source type. Compare masked-only with calibrated weak-label training on the same held-out forms.

The distinction also applies to the reported 209-pair blank-form finding. A single fixed heading reading VESSEL and no separate voyage role occurs in 174 candidate slots across 48 groups. Even among 125 granted labels, 77 say combined and 48 say vessel only. The physical arrangement alone cannot determine what the caption invites. Encode a transport compartment, printed cues, whether a second slot is known to exist and what was entered separately. A fixed presence rule would add artificial certainty.

### Packet evidence and sampling

On 1,257 multipage packets consisting only of primary observations, 981 decompose throughout, 741 also agree with broad staging and 23 satisfy both the existing sequence proof and matching issued roles on every page. Five of those contain riders. These nested and intersecting checks reveal **which claims have direct support**. They should never become a universal 23-packet training filter. There are 145 decomposable cover–rider pairs with matching issued page roles. Requiring measured style, aspect and full positive cargo starts on both pages leaves one pair, none in validation. The proposed common-width condition needs more paired observations and should permit a different continuation table. Of the 3,345 corrected successes, 58 occur in 45 groups absent from the V7 loader. Assign them explicitly before training. The scratch generator hardcodes `cover_bl`.

The giant group was genuinely underexposed in Run 6. Per-page .004× is relative to a singleton, .0283× relative to uniform page sampling. Its 920 training covers were all sampled by epoch 300. On the V8 training population the old scheme would assign it 1.85% of draws, the prototype assigns 35.60%, and uniform sampling would assign 61.63%. The memo's 106 clusters are one subset clustered separately. The actual V8 training sampler finds 255 across its pool, with 252–270 under 40 permutations. These are geometric similarities. The actual carrier count is unknown. Keep conservative group boundaries for evaluation and vary training exposure within them. A frozen-population sampler ablation is still needed. [Weights, repeated visits and family controls](r38-flow-v8-checks-20261224/groups.md)

## 3. Where the geometry loses fidelity before training

The memo correctly identifies a strong representation. It tests a different reconstruction from the one optimized during training. I separated three operations in the [geometry appendix](r38-flow-v8-checks-20261224/geometry.md).

1. The all-page inventory checks whether a recursive traversal finishes after trimming and removing selected boxes. On the original 3,209 successes it drops 438 sidebars plus 68 additional regions carrying 124 assigned lines. The latter include signatures, a cargo header and a vessel panel. The audit emits no overlay layer. The proposed explicit overlay layer is still needed.
2. On the 1,448 correctly bound cached covers, decoding the stored split ratios directly yields mean per-page IoU .94837. It still moves 25,831 of 92,897 released sides by more than one deskewed pixel. On 605 pages the merged rectangles already violate the repository overlap diagnostic. A disjoint partition cannot exactly reproduce contradictory boxes. The earlier 708 candidates tested a stricter reconciliation and allowed gaps. Of the 601 of those also in the cache, 454 satisfy the prior strict separability test. These results are compatible.
3. I put the **true numerical training targets** through the same walk used by the network. A perfect prediction of the encoded numbers gives considerably worse reconstruction. The table counts OCR centers that started within the assigned source region and landed outside its reconstructed leaf, keeping the original text fixed.

| Operation on 1,448 covers | Mean page IoU | Newly escaped OCR centers | Pages failing collision checks |
|---|---:|---:|---:|
| Direct stored ratios | .94837 | 459 | 0 |
| Actual packed target values | .68714 | 23,597 | 4 |
| Same plus spine snap and fallback | .68448 | 23,606 | 4 |
| Only lower the minimum from .012 to .005 | .82403 | 7,189 | 4 |
| Only preserve exact sibling order | .68730 | 23,580 | 0 |
| Remove minimum and preserve order | .94367 | 487 | 0 |
| Also remove ratio and log clipping | .94837 | 459 | 0 |

**The arithmetic explains the discrepancy.** At a split with `n` children, the encoder takes logs of clipped fractions. The decoder applies softmax and then assigns each child `f + (1 − n × f) × p`. A 10/90 split becomes 10.96/89.04 at .012. The change compounds down the tree. Only 44 of 83,825 actual sibling shares were below .012. The formula moves every unequal split. The box and log-share losses can pull in different directions. Columns use an even larger .06 minimum. With perfect width predictions, 157/201 cargo cuts and 329/336 freight cuts moved more than 1% of page width. [Table tests](r38-flow-v8-checks-20261224/tables.md)

**The two invalid real-tree draws have a separate, verified cause.** Sibling positions saturate at 15 and the same value controls which previous widths are summed. Children 16 and 17 can start at the same coordinate. In the fitted model I replayed the same seed and changed only the prefix mask to use traversal order. Validation indices 4 and 30 went from seven overlap pairs to zero. The other 76 outputs stayed identical. Setting the minimum to .005 alone left both invalid and all seven overlaps, while changing all 78 pages. This directly contradicts the supplied micro-box explanation.

Keep full structural order and depth independent of embedding buckets. Use a reversible simplex transform on valid slack after true physical minima, or use exact positive proportions and enforce feasibility separately. For unequal minima `mᵢ`, encode `(pᵢ − mᵢ)/(1 − Σm)` only when there is positive residual capacity and every encoded share is positive. Represent exact-boundary cases separately. Model gaps explicitly. Reject or replan infeasible parents with the responsible constraint recorded. The no-floor experiment diagnoses the transform. It gives no license to emit arbitrarily thin text fields.

## 4. What the model can generate

### The topology sampler rules out most of its own training sequences

I forced each actual next token through the prototype's legality checks and continued after failures to find overlapping causes. **22/1,449 exact encodings are reachable**, 21 training and one validation. Alternate trees can express some of the same layouts. However, even disregarding tree encoding, 1,240 conflict with allowed role multisets, vessel combinations, freight rules or column counts. Ignoring column counts still leaves 865. These are conflicts between the dataset and sampler. Either side can be wrong.

| Observation | Consequence |
|---|---|
| 1,139 sequences require a leading spacer somewhere. 987 contain successive splits on the same axis. | Use the same lossless canonicalization for both directions. The original paper-space gaps must be recoverable. Flattening repeated axes alone raises acceptance to 35. |
| 765 repeat at least one role that the decoder treats as unique. 301 repeat signature. | Model occurrences and owners. Treat duplicates as reviewable where the form could contain both an issuer and another office. |
| 32 training and six validation covers have both a verified charge region and a verified negative table flag. | Permit a single payment panel on a form with no monetary grid. Keep purpose, physical shape and track presence distinct. |
| 28/1,449 encodings exceed 138 tokens. Increasing the sampler budget alone to 224 restores zero encodings. | Diagnose the grammar before increasing model capacity. A diagnostic relaxation retaining vessel and core checks admits 1,428. It deliberately tests reachability and still requires semantic validation. |

The supplied LM uses a 160-token model context and a separate 138-token sampler budget. In the fitted replay **changing 138 to 160 gave exactly the same 78 token sequences**. Their maximum length was 106. Two more 78-request draws at 138 peaked at 114 and 124. Average leaf counts were 27.83, 27.55 and 27.63 versus 31.62 in real validation. All three draws got 74/78 core triples. The 11-child closing branch can terminate a parent despite unmet obligations. In the original fit, 68/78 distinct LM signatures and the 74/78 core result are already short of universal coverage. Even 78 passes out of 78 would give a one-sided 95% lower bound of only 96.2% under independent, identically distributed trials. Repeated layouts and reused request mixes make that assumption optimistic. A density control is worth testing once the generator can express the intended inventories. There is no evidence here that longer context alone closes the gap. [Reachability and composition audit](r38-flow-v8-checks-20261224/topology.md)

### Novelty and the four-band alternative

There is real value in the compositional control. The combinatorial count exceeds a million even for a restricted case. It uses actual anonymized structural fragments. The pure LM draws from learned parameters without needing a donor page at inference. The two paths have different dependencies and should remain separate comparisons.

* The compositional sampler **rejects exact training signatures**. It also checks a vessel constraint before attaching the footer. The audit found a reproducible contradiction after that attachment. On the 78 supplied requests, 44 repeat a nominal singleton, one lacks a cargo header and two have multiple headers. A repeated signature is a policy discrepancy worth inspecting. Some bills may legitimately repeat it.
* Of 1,288 distinct training signatures, even allowing different count and freight controls only 82 are reachable by the LM mask. All 78 archived LM samples were novel by exact signature, but only 68 signatures were distinct. My replay gives 66 distinct. The signature omits dimensions, column counts, style and freight controls.
* I also compared exact ordered subtrees with split direction, spacers and leaf roles intact. For each page I counted the union of leaves belonging to a training subtree containing at least five leaves. This covered 268/2,466 real validation leaves (10.9%), 548/2,171 LM leaves (25.2%) and 709/2,235 compositional leaves (31.7%). Reusable motifs are desirable. These numbers show how exact whole-page novelty can coexist with substantial local reuse. They cannot establish either memorization or privacy. Evaluate canonical near matches, repeated structures by size, real-to-real overlap and source text independently.

### Controls learned versus controls enforced

The reported +.359 compares **different real trees** assigned to the two styles. It is an output contrast across a mixture. On the fitted replay I toggled only the style flag for each tree, keeping masks, role order, freight input, seed and noise shapes fixed. I measured mean left/right border probabilities and hard decisions before rendering. These interventions include style–tree combinations outside the natural support, so also monitor naturally comparable examples.

| Fixed tree source | Probability difference | Hard full minus semi | Positive / tied / reversed pages |
|---|---:|---:|---:|
| Held-out | +.140 | +.144 | 77 / 0 / 1 |
| Learned | +.072 | +.069 | 58 / 13 / 7 |
| Composed | +.122 | +.123 | 73 / 5 / 0 |

The model responds to style, with a much smaller paired effect. The reported 32 semi observations do not make the other 1,331 certified full. The 1,363 selected donors break down as 32 semi, 648 full and 683 unknown. Only 18/215 training inputs marked semi have own-source confirmation, and only one training cover directly supports both semi and a positive freight control. Simple oversampling could amplify family-specific cues. Resolve the join and characterize the underrepresented combinations before forecasting +.40.

Freight involves both learned and imposed choices. The LM constrains freight counts to 3–6 or zero and forbids a charge role on a negative request. The decoder suppresses tracks when false and assigns table kind to the first qualifying charge. In my LM replay only **36/42** positive requests produce a track, against 42/42 for composition. Both have 0/36 on negative requests. Holding LM trees fixed and toggling the flag cannot create the six absent regions. V8 also assigns above/none caption placement, horizontal orientation, a fixed caption height and several divider states by rule. Its conversion from role to kind disagrees with 7,564/22,138 observed non-charge role/kind combinations, including 943 bill-number boxes mapped to route boxes. Test those attributes at the stage that actually chooses them.

## 5. What the reported realism score can tell us

### Replay and numerical controls

I used the archived training split, step counts, model sizes and declared seeds. The scratch copy collects intermediate forms and weights, redirects outputs and vectorizes the matching calculation. It reproduces all five archived attachment counters. The [join audit](r38-flow-v8-checks-20261224/join.md) includes scalar parity checks. This is a new fit. The original scores and the new scores below use the original discriminator protocol for reproducibility only.

| Experiment | Archived 18-feature AUC | Local replay | Grouped replay median |
|---|---:|---:|---:|
| Supplied real tree, raw proportions | .9150 | .9147 | .9441 |
| Same model and noise, after snapping | .7753 | .7779 | .8470 |
| Topology LM + sizing + snap | .8419 | .9050 | .8929 |
| Compositional + fresh sizing + snap | .8655 | .8688 | .8502 |
| Compositional + partial initialization + snap | .8854 | .8798 | .8897 |

I could reproduce the main geometry effect and could **not** reproduce the published learned-versus-compositional ranking. The other two LM sample batches at fixed weights scored .8948 and .8715. Changes in neural fitting and sampling can matter. No specific source of the fit difference has been proved. The compositional fresh and edit arms also use different noise seeds, so that comparison cannot isolate partial initialization.

* The archived .415 is for a 1% quantized tree. Continuous reconstruction gives .4185. The supplied evaluator splits 67/78 reference/reconstruction pairs across folds. Even **two identical input arrays** score .1286. Keeping every original, reconstruction and its isolation group in the same fold and comparing scores within folds returns .500 for identity and .679 for continuous reconstruction. All 49 changed validation pages increased the y-alignment statistic. Some of this may be useful normalization. The metric alone cannot tell.
* The .701 baseline compares the first 200 training rows with 78 validation rows. All training gives .738. Sampling one page per group from 40 groups per class gives a median .502 with a wide range. The population and statistical power change. None of these is a universal floor for a generation metric.
* V7's published raw and LACE numbers use different panels and incomplete references. The 18 features separate the **two real reference populations alone** at .939 or .936. The original .842 versus .860 cannot establish superiority. With the common inventories and reference in section 1 the learned-tree arm scores .888–.910 across geometry seeds against 1.000 for V7 + LACE. This is a genuine relative improvement on that workload. A strong remaining discriminator is still possible.
* Without the x-alignment feature the grouped raw and snapped scores are .857 and .854. The snap aligns this statistic closely to real, with little change in field IoU. Snapping is an explicit geometry operation after sampling and can revert to unsnapped boxes. The absence of LACE does not imply the absence of postprocessing. Removing both count and lower-quartile height still gives .871 on the LM replay. The claim that only two detectable gaps remain is premature.
* The two 16-page memorization tests have at most two isolation groups in common. The archived V7 .8831 is on 352 unique-role boxes. The V8 .8015 is on 48 core boxes. The single-stage LM result likewise changes vocabulary, validity rules and model responsibilities together. These studies motivate the two-stage design but cannot rank every alternative under controlled conditions.

See [discriminator controls and fold definitions](r38-flow-v8-checks-20261224/discrimination.md). The 18 features intentionally omit roles and text. Swapping the shipper and consignee labels while preserving coordinates changes none of them. Use calibration and feature ablations to diagnose the system. Keep separate tests for ownership, structural utility and actual OCR.

### Engineering claims

The archived 81.2 seconds times Stage 2 alone. Here it took 92.4 seconds within a 173.8-second scratch run including both fits, evaluation and galleries, with peak host RSS 2,232,316 KiB. This excludes the later probes and OCR. The original unbatched LM sampler took about 172–197 ms per request at the median across three passes on this machine, including token-by-token host work. Other work was running during parts of the timing. A future batched implementation could change it. The proposed sub-10-ms and 12-minute figures are forecasts.

I independently reproduced the **attention failure** with local PyTorch 2.13.0+cu130 on CUDA. A pre-norm encoder layer with 16 sequences, 93 positions, 192 dimensions, six heads and a finite random additive mask of shape [96,93,93] returned 285,696 NaNs under eval/no-grad with the fast path enabled. The ordinary gradient path and fast path disabled both produced finite, identical outputs. A zero diagonal removed NaNs but still gave maximum absolute difference 2.06. Zero and Boolean controls stayed finite. This justifies testing the explicit 4-D attention implementation for numerical parity. It does not implicate the old V7 training run in this separate reproducer.

## 6. Can a clerk actually use these layouts?

### Same synthetic bill and blank, one change to the writer

| Current writer | Give the first line its actual height |
|---|---|
| [![Current writer on learned cover 16](r38-flow-v8-checks-20261224/original16.png)](r38-flow-v8-checks-20261224/original16.png) | [![Same cover with the isolated first-line calculation](r38-flow-v8-checks-20261224/line16.png)](r38-flow-v8-checks-20261224/line16.png) |

These are synthetic pages generated during this review. Click to inspect them at the tested resolution. In zero-based request 16, both pass the same geometry check. The current writer gets 10/26 ordinary values intact onto the page. The second gets 18/26. The eight gains are booking reference, B/L number, discharge port, delivery place, movement, declared value, place of issue and date of issue. The one equipment ID survives both. This example was deliberately selected to show the mechanism. Eight ordinary values still fail and one truncation is reported in each version.

### Measurement and results

I used every replayed LM cover and every fresh compositional cover, cycled the same three fictitious shipments, used the same profile and scenario index as the prototype, rendered PDFs, rasterized at 200 dpi and ran the local PP-OCRv6 medium detector and recognizer on **312 synthetic pages**, including both writer conditions. The second rendering kept the form, shipment, widths, font selection, spacing, positions and OCR configuration fixed. Where the general-cell line estimator allowed zero lines but the exact first emitted line rectangle fit (`height ≥ 1.24 × .85 × font size`), I allowed one line in memory. All character limits and other region classes stayed in place. This reproduces the [earlier one-line hypothesis](r38-flow-v7-supervision-and-layout-experiments-2026-12-24.md#2-first-test-the-writer-on-real-dimensions) on a different generator.

| Measurement | Learned, current | Learned, first line | Composed, current | Composed, first line |
|---|---:|---:|---:|---:|
| Filled geometry passes | 78/78 | 78/78 | 78/78 | 78/78 |
| Cells reported too small | 356 | 181 | 325 | 136 |
| Reported truncations | 41 | 59 | 33 | 44 |
| Ordinary values intact in vector text | 1,118/1,512 | 1,268/1,512 | 1,157/1,518 | 1,331/1,518 |
| Ordinary values in local OCR | 1,113/1,512 | 1,258/1,512 | 1,146/1,518 | 1,317/1,518 |
| B/L numbers in local OCR | 37/74 | 58/74 | 34/77 | 56/77 |
| Equipment IDs in local cargo area | 144/156 | 144/156 | 153/156 | 153/156 |
| Every tested ordinary value and equipment ID in OCR | 9/78 | 13/78 | 3/78 | 7/78 |
| Also has all eight basic cover roles | 8/78 | 11/78 | 2/78 | 6/78 |

For ordinary fields I requested each value returned by [the bridge's ordinary role mapping](../src/document_ocr/synthesis/flow_v7/render_bridge.py#L599), once per occurrence on that generated form. Vector checks require the complete whitespace-normalized string in lines attributed to its region. OCR checks concatenate native-order lines with centers in the assigned normalized box, keep alphanumerics, uppercase and require the complete normalized substring. Each cargo row contributes its requested equipment ID even when there is no body. A missing body therefore fails those IDs. A role omitted entirely contributes no ordinary request, which is why the eight-role check and distinct denominators matter. The eight roles are shipper, consignee, notify, B/L number, both ports, cargo heading and body.

Three limitations matter when interpreting these results.

* This is a fixed-fixture stress test. It excludes monetary row accuracy, most cargo content, ownership disambiguation, alternative formatting and downstream KIE. Some entries are optional in practice. The current number of complete pages is neither a production rejection rate nor an estimate of F1.
* The vector and OCR tests are independent. Of the 1,118 intact LM vector strings, 1,112 survive OCR. One extra value matches only under OCR normalization. The 37 missing LM bill numbers were already missing as complete entries from their vector regions. Most of the observed loss occurs before OCR. The bridge therefore has to be tested before using these figures to rank form quality.
* The change gains 148 local OCR matches and loses three on learned forms. Consignee goes from 76/78 to 73/78 despite unchanged vector successes. Composition gains 171 and loses zero. Both arms report more truncations as previously empty cells start taking partial values. This is diagnostic evidence for better typesetting and explicit overflow handling. Shipping this one-line change alone would still leave silent failures.

### Two other renderer problems

I inspected the [original semi-ruled example 05](file:///C:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/audit_visuals/v8b_lm_flow_05_semi_ruled_horiz_nofr.png). The widest column says PKGS. Description is squeezed into a narrower column. The displayed clerk fit is 18/21. The logo says Pacific Crest while the fixed corporate heading says Meridian.

* **Identity belongs to the blank design.** In [the bridge](../src/document_ocr/synthesis/flow_v7/render_bridge.py#L743) the logo uses the shipment carrier even with entries disabled. The other header uses a [fixed string](../src/document_ocr/synthesis/flow_v7/render_bridge.py#L155). Holding each form and renderer seed fixed while changing only the scenario changed blank text on 66/78 learned and 68/78 composed covers. The logo accounted for all changes. The default rotation printed a non-Meridian logo alongside the Meridian heading on 20 and 14 covers respectively. Real bills can involve several parties. Those relationships must be intentional. Sample the issuer and any authorized distinct agent once, reference them across the packet and reject incompatible shipment assignments.
* **A column needs a meaning shared by title and entry.** Among 54 training cases meeting the independent heading and coordinate criteria, the current static title index matches 20, widest column 53, widest interior column 40. Only one held-out case meets those criteria. In a weaker held-out check the current mapping scores 13/14 and widest 12/14. Use width as evidence for column purpose. One ordered plan must drive [headings](../src/document_ocr/synthesis/flow_v7/render_bridge.py#L178), [row values](../src/document_ocr/synthesis/flow_v7/render_bridge.py#L975), spans, units and wrapping. Changing only the caption would put descriptions over package counts. See [titles, counts and control states](r38-flow-v8-checks-20261224/tables.md).

## 7. Which proposal to adopt

I would take the memo's review-first option, then build the following **revised first stage**. The design has earned an engineering trial. Its data and release criteria need these corrections first.

| Work in order | Evidence required to advance | If the test fails |
|---|---|---|
| 1. Compile source observations and packet links into a new view | Exact native address, digest, occurrence, side and region coverage. Account for all 3,760 eligible primary proposals and all sidebars, gaps and overlays. Keep the 1,550-cover result as a reproducible candidate baseline. | Route conflicting attributes to local review. Continue using independent verified parts. Keep unknown geometry and unknown absence distinct. |
| 2. Make the target representation reversible | On every admissible tree and table, encode and decode through the actual model tensors. No fabricated or lost occurrences. No order aliasing or numerical drift beyond declared source precision and floating-point tolerance. Reconcile conflicting source walls separately. | Fix the arithmetic or the contract before fitting. Keep non-slicing groups in an explicit alternative representation with measured constraints. |
| 3. Test the blank and writer together | All deterministic checks across the full eligible population. Stratify the proposed 200 visual and OCR inspections by function, group, density, scan quality, difficult omissions and table type. Check static identity, observed wall displacement, ownership, titles, writable capacity and fact survival, including long and empty cases. | Fix the failing layer in isolation. For real overflow allow linked continuation, an alternate compatible form or explicit failure. Do not silently crop the answer. |
| 4. Align the grammar and controls | Every admitted training example must have a legal equivalent after documented canonicalization. Test repeated offices, nested splits, gaps, ambiguous roles and panel-only freight. Require complete outputs or a recorded failure for every request. | Resolve the training–sampling contradiction. Count rejected first draws, retries and final yield. Larger context or LoRA becomes relevant when residual conditional errors are measured on reachable sequences. |
| 5. Compare model candidates | Shared tree interface and same fixed requests. Compare LM, compositional and simple empirical controls. For sizing compare conditional median, distributional baseline and Flow on identical trees. Separate the effects of sampling, snapping and greater supervision. | Use the simpler option where it gives equivalent fidelity and coverage. Evaluate new groups, common families and the difficult non-slicing set separately. |
| 6. Demonstrate packets and extractor transfer | Separate cover, legal and continuation evidence. Check permitted changes in grid, repeated identities, page numbering, cross-page allocation and OCR order. Compare synthetic-only extractor training against frozen baselines using identical real inputs, references and decoding. | Trace the first failed handoff. Do not infer transfer from blank-page quality or a shift in a discriminator alone. |

Retain the memo's five areas of measurement. **Replace the universal AUC ceilings and forced-control averages** with grouped real–real comparisons, invariant checks, paired interventions, conditional coverage, semantic tests and near-copy controls. Report variation across training seeds as well as draws. Establish hard failures for collisions of unrelated compartments, unrecorded omissions, source leakage and invalid ownership. Legitimate overlays and deliberate blank slots require explicit evidence. If faithful trees cover most packet components, the general solver can remain local to the exceptions and shared interface constraints.

The memo quotes .913 on 18 bills and .947 on 60 as extractor targets. Freeze exactly which score, schema and decoding protocol produced them before use. The [earlier paired re-evaluation](r37-independent-audit-2026-12-18.md#L176) reports R34v2 at .92519 on low-similarity Val18 and .95956 on Val60 **on a deliberately reduced common task**. Those scores cannot be substituted for full R35 targets. Val18 is a subset of Val60, the evaluation has been used repeatedly for development, and no new UAE deployment result follows. Report both a common-task comparison and full-schema performance against suitable references. No new extractor result is claimed here.

**Overall judgment.** The new experiments establish a much better way to arrange the principal compartments of a bill. They also show that most of the immediate geometry advantage comes from shared partitions. A corrected compiler, a reversible sizing representation and a writer that makes missing values observable are the next decision points. The existing corpus is sufficient to run those tests without broad relabeling. The amount of independently supported multipage supervision remains the largest unresolved data question.

## 8. Evidence index and reproducibility

The cross-check uses the supplied written response, the [design memo](file:///C:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/flow_v7_first_principles_redesign_proof.md), its [archive of V8b scores](file:///C:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/scratch/probe_v8_subtree_and_spine_results.json), the [prototype](file:///C:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/scratch/probe_v8_subtree_and_spine.py) and [factorized model dependencies](file:///C:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/scratch/probe_factorized_guillotine_v8.py). The Windows links are local to the supplied project. No external service received source documents.

| Evidence | Primary files and method |
|---|---|
| [Packets](r38-flow-v8-checks-20261224/packets.md) · [page identity](r38-flow-v8-checks-20261224/join.md) | Recreate both selectors, resolve all physical keys, compare ordered tree payloads, verify regional provenance. See [native source binding](../scripts/r38_v2/source.py) and [packet review](../scripts/r38_refine/packet.py). |
| [Roles](r38-flow-v8-checks-20261224/types.md) · [training exposure](r38-flow-v8-checks-20261224/groups.md) | Rejoin issued labels, explicit disputes and missing masks. Reproduce cluster weights and actual training draws and compare to [Run 6 sampling](../src/document_ocr/synthesis/flow_v7/dataset.py). |
| [Geometric fidelity](r38-flow-v8-checks-20261224/geometry.md) · [tables](r38-flow-v8-checks-20261224/tables.md) | Real-valued tree decode versus packed model walk, observed OCR centers, perfect width predictions and matched titles. |
| [Topology](r38-flow-v8-checks-20261224/topology.md) · [discriminator](r38-flow-v8-checks-20261224/discrimination.md) | Force actual token prefixes, reconstruct the band sampler and compare row-wise and grouped discrimination. See [feature definitions](../src/document_ocr/synthesis/flow_v7/evaluate.py#L135). |
| Local model replay and controlled experiments | `replay/instrument.py`, `run.py`, `frozen.py`, `structural.py`, `common.py`, `kinds.py`, `lmcheck.py`, `grid.py`, `mask.py`. The held-out geometry seeds were 802–804, learned 9800–9802 and composed 9900–9902. The new topology repetitions began at 9800, 19800 and 29800, with per-request increments and a corresponding batch seed for geometry. |
| Local rendering and OCR | `quality.py`, `alternate.py`, `ocr.py`, `score.py`, `compare.py`, `stability.py` and `check.py`. Each OCR result is checked against the raster digest. The pictures here contain only fictitious bridge entries. |

The private local snapshot is **`~/.local/share/documentparsing/checkpoints/r38-flow-v8-crosscheck-20261224`** in WSL. It includes a README, scripts, checksums, intermediate numeric observations, scratch model weights, output summaries and the synthetic OCR panel. Local commands in the appendices refer to the working copy under `/tmp/cross_v8a`. Use a separate writable copy for reproduction. Existing local corpora, source-side artifacts, environments and frozen Run 6 weights remain external dependencies. Source observations and model weights stay outside the repository. No production implementation has been changed.

| Frozen input | SHA-256 |
|---|---|
| Supplied design memo | `551d01b52ea102ce941d0d93518cf7fce95d46ccbbfdcd33c7586b4fadfe0a3d` |
| V2 summary | `4381b27be98e0bd85b15d7271deefabf462e5f25d160cfceb85002350fb2d56e` |
| Original compiled cover cache | `a916cd46471caa314a25751ab20eb4f6af1771d31d2b6381a521f13c69c07e52` |
| Archived V8b scores | `bc0a9430448f6fbe246f63da8626fee0e29e2efde3e94e428955e0610d72e923` |
| Run 6 best sample checkpoint | `b8fb170ad148a4f2a2c40bf5cf0296ea092f0367a71406b4dc4999fd640748a0` |
