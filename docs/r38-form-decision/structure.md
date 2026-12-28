# Why the same functions keep reappearing near the bottom of the bill

28 December 2026 · [Measurements](structure.json) · [Earlier blank-form counterfactuals](../r38-blank-form-audit/topology.md) · [Frozen panel and model identities](../r38-layer1-qualification/panel.md)

**Keep the depth checkpoint for the next experiment. It can substantially improve without another fit.** It has learned how many compartments to finish and how to close the partition. It has learned a weaker rule for which functions have already been supplied. Late in the tree it still assigns high probability to another stamp, receipt or page counter. The excess is present even on real prefixes and becomes considerably larger when the model chooses the earlier fields. A soft calibration based on the training set cut the number of affected first draws from 145 to 61 out of 765 and increased delivery-agent provision from 296 to 371. The same test still overproduces repeated signatures, and some port owners disappear. This is a useful diagnostic intervention. It does not qualify the system for production.

## Which population and which symptom?

* A rare repeat means a second page-number, shipped-on-board stamp or carrier-receipt compartment on a cover. These types were identified in the [preceding audit](../r38-blank-form-audit/topology.md). They have plausible exceptions. This measures a population distortion, without assigning an error to every such page. A broader test adds signature, freight payable, other route box and other reference box. We count roles, including those with no ink. The [separate print study](../r38-blank-form-audit/functions.md) concerns identical words and distinct purposes.
* The mechanism test uses all **1,161 first attempts**, one for each of the nine possible physical rounds on each of 129 learned requests in the blank study, before categorical acceptance. These include unused choices and failures. Depth seed 42, update 1200, sampled K, actual control and column tokens, existing prose policy. The 1,161 are related streams. A page may trigger more than one rare second occurrence. There were 350 occurrences on 303 trees, dropping to 324 on 284 trees after structural rejection and redraw, before geometry. This is already an upstream problem.
* The intervention uses separate archived prompts and random draws, 255 requests with the same prompt and quantile repeated across training seeds 41–43, one attempt each. Every architecture uses the same C split, training batches within seed and 1,200 updates. No prompt or case on the training side supplies a specific tree. This remains a development panel previously used for comparisons. The [count trial](../../scripts/flow_v8_count_trial.py), [decoder](../../scripts/flow_v8_count_sample.py), [loss](../../src/document_ocr/synthesis/flow_v8/topo_lm.py), [grammar](../../src/document_ocr/synthesis/flow_v8/grammar.py) and [packet checks](../../src/document_ocr/synthesis/flow_v8/packets.py) are unchanged.
* The [compositional path](../../src/document_ocr/synthesis/flow_v8/compositional.py) samples bands, checks caps and restricts cross-band ownership patterns using historical evidence. It can retain repeats within a band. The earlier Depth arm had two affected covers among its 21 compositional requests. It has no autoregressive role logits to calibrate. Any occurrence review there must distinguish intact repeated panels from repetitions created by stitching. The evidence below is for the learned path only.

## Where the excess enters

**The numerical budget matters, but producing more fields alone cannot explain this.** K is occupied fields, including any disputed identity. Direct receives only a count range. Count adds exact and remaining K, Depth adds current stack depth, Owners also supplies outstanding required compartments. Count and Depth do not receive an explicit vector of occurrence counts. The Owners feature does not track the optional repeats under study.

| First draw on 765 requests | Valid and requested density | Trees with a rare repeat | Sparse / 153 | Medium / 459 | Dense / 153 |
|---|---:|---:|---:|---:|---:|
| Direct | 478 | 52 | 9 | 24 | 19 |
| Count | 607 | 104 | 7 | 48 | 49 |
| Depth | 664 | 145 | 9 | 79 | 57 |
| Owners | 708 | 175 | 13 | 88 | 74 |

I reweighted each comparison arm to Depth's **realized** K, style and grid frequencies, using only overlapping cells. On the 723 Depth draws supported by Direct, Depth has 124 affected vs 53.4 expected under Direct. Against Count, 143 vs 115.7 on 759. Against Owners, 144 vs 174.4 on 762. Conditioning on a post-generation result is descriptive. These comparisons do not prove which internal weight encodes the difference. They rule out different realized size frequencies as a sufficient explanation.

**The decoder is sampling a high probability the network already gave the repeat.** Of the 350 events, 345 follow the cargo canvas in serialization and 329 have at most ten fields remaining on the budget, including the current position. This is preorder, which can differ from physical reading order. 140 events occur more than five occupied positions after the first mention.

I replayed full causal logits at every sampled position and recovered **91,870/91,870 exact token choices** with the original quantiles. Each row below sums probability for names in the three-role set seen exactly once in the prefix at that step. This is a one-step diagnosis on the same histories. It is not a forecast of the histories another policy would visit.

| Distribution at those prefixes | Expected second occurrences |
|---|---:|
| Raw logits over the entire vocabulary | 338.6 |
| Syntax and non-role restrictions, all named leaves open at legal leaf steps | 353.5 |
| Also enforce multiplicity and vessel constraints | 383.6 |
| Also cap legal prose at three | 388.2 |
| Also temperature 0.92 | 372.2 |
| Also nucleus 0.95 | 352.7 |
| Actual sampled events | 350 |

In 179/350 cases the repeat was already the highest logit across the whole vocabulary, 197/350 after constraints. Role limits do redirect probability onto remaining legal names. The combined policy effect is much smaller than the excess. Separate free draws confirm that removing just the prose cap changes 145 affected trees to 143, while temperature one and retaining all legal mass increases them to 177 and reduces valid density hits to 593. The earlier [suffix intervention](../r38-blank-form-audit/topology.md) also ruled out the grammar's emergency generic-box branch as the explanation for its generic substitutions.

## How much is present on real histories?

I replayed the checkpoint on the complete C training and validation covers, using each observed K. At an occupied position I normalized the raw logits over the 50 named roles, conditional on a field being written. An opportunity is one of the three tracked roles seen exactly once before that position. A position can supply several opportunities. This denominator is intentionally different from the whole-vocabulary calculation above.

| Prefix source | Opportunities | Actual seconds | Including a proposal at the current unknown position | Sum of model probabilities |
|---|---:|---:|---:|---:|
| 1,564 training fronts | 18,255 | 35 | 52 | 108.4 |
| 94 validation fronts | 658 | 3 | 4 | 22.2 |
| 1,161 first draws | 13,412 | 350 | 350 | 317.4 |

Holding the prefix fixed for the proposal column explains why it differs from counting all proposals as identities throughout each bill. Those latter counts are 61 affected training fronts and seven validation fronts. The references contain unresolved identities. No proposal was promoted.

For **11,839 generated opportunities**, training has the same role, exact K, remaining K, grid and whether cargo canvas has appeared. Giving each generated opportunity one unit of weight and averaging real observations inside each match gives **28.8** seconds or **39.0** with the current proposal. On those same training histories the model assigns **118.0** expected seconds. On the corresponding generated histories it assigns **277.2**, and draws **303**. Matching density instead of exact K and additionally requiring the exact distance from first mention gives 22.1, 32.6, 99.4, 243.3 and 268 on 10,937 opportunities. Concentration late in the form or more chances to repeat does not account for the difference. A substantial part is already visible on real histories. The further increase on generated histories includes variation in the earlier roles and partition context. The comparisons do not identify a unique cause of this shift.

### Is history ignored? Are missing names responsible?

I edited the input to the network at each of the 350 observed repeat decisions without changing the current place in the tree. Replacing the earlier occurrence with an occupied unknown **raises** the centered logit of the repeating role on 336/350, with a median change of +0.58. Replacing it by the next of the three names cyclically raises it on 325/350. Hiding the nearest different earlier field instead raises it on only 122/350. Centering subtracts the mean named-role logit at the same step. The mean probability of the target role conditional on a named field is .495 originally, .614 after hiding its first mention, .625 after exchanging it and .412 after the neighboring control. The model reacts to a prior occurrence. At these failure sites the reaction is too weak. These are selected events and artificial histories, so the numbers cannot estimate generic memory performance.

The training loss explicitly marginalizes an unidentified occupied target over all named roles. It never directly teaches which one was meant, and the next step sees an unknown input. There are 3,457 such fields in 46,085 training positions. To test the inference part, I filled earlier unknowns from source proposals while retaining the original set of seen names for scoring. On 6,619 known training positions with a prior unknown and a prior tracked role, raw repeat mass changes 61.74 to 63.43. On 388 such validation positions it changes 16.26 to 15.99. This does not close the gap. It says nothing conclusive about the effect of *retraining* on independently recovered identities.

## A soft correction that can be tested now

I used the 1,064 of 1,161 first draws with training support at exact requested K, style and grid. Within each set, normalize the Stage C training cluster weights to one. For each optional role and occurrence number, count pages reaching at least that many instances in the calibration draws and in the matching training mixture. Make two source estimates, retaining structural names only and additionally allowing proposals on unknowns. These estimates measure sensitivity only. No validation frequencies enter the fit.

Convert each count x to log odds with half-count smoothing, log((x + 0.5)/(1064 − x + 0.5)). At decode time read the occurrence number from the prefix. Add the source minus calibration log odds to the candidate role's score after temperature scaling and before nucleus truncation. No hard ban, relabeling or copying. The existing syntax, owner requirements, prose policy, prompt, K, table tokens and random quantiles remain fixed. Later tokens can change as a consequence of an earlier choice. All 78 zero-adjustment control draws reproduced the archived sequences. I tested three settings.

* **Repeat only** decreases a second or later occurrence only when overrepresented even against the proposal estimate.
* **Joint** additionally increases first occurrences missing relative to the structural estimate. The seven mandatory names and the first freight owner receive no direct adjustment.
* **Midpoint** keeps that first-occurrence treatment and uses the midpoint of structural and proposal log odds for repeat reductions. I added this sensitivity test after observing displacement onto generic boxes. Its results require fresh validation. It does not convert an uncertain identity into a label.

| Across 765 first draws | Depth | Repeat only | Joint | Midpoint |
|---|---:|---:|---:|---:|
| Rare repeat | 145 | 63 | 58 | 61 |
| Any of seven repeats | 459 | 427 | 427 | 419 |
| Delivery-agent field | 296 | 293 | 367 | 371 |
| Multiple signatures | 169 | 165 | 182 | 181 |
| Generic static boxes, instances | 1,031 | 1,097 | 1,087 | 999 |
| Legal prose, instances | 1,177 | 1,208 | 1,219 | 1,216 |
| Vessel field | 703 | 704 | 710 | 718 |
| Valid and requested density | 664 | 673 | 662 | 662 |
| Valid and exact K | 646 | 655 | 650 | 648 |
| Valid, requested density, no rare repeat | 535 | 617 | 610 | 610 |
| Unique role inventories | 708 | 707 | 708 | 706 |
| Unique anonymous partitions | 750 | 750 | 750 | 750 |
| Anonymous partitions exactly in training | 43 | 41 | 42 | 41 |

An inventory is the unordered multiset of occupied names. Anonymous partition preserves all splits, ordering and spacers and replaces every occupied role with the same symbol. The 765 include invalid draws, also reported separately for valid density hits in the JSON. Under Midpoint the rare-repeat totals by seed change 40→18, 60→23 and 45→20. Resampling 255 request indices 5,000 times, preserving their three paired seed observations, gives a difference of −11.0 percentage points [−14.4, −7.6] for rare repeats, +9.8 [6.8, 12.9] for agent presence and −0.3 [−2.2, 1.7] for valid density. The last interval does not establish equivalence. These exploratory intervals condition on these trained weights. The replay seeds do not overlap the calibration draw seeds. Controls can recur.

**Look beyond the aggregate improvement.** On the 696 requests supported at exact requested K, style and grid, training expects 24.6 affected covers or 33.5 including proposals. Depth supplies 131 and Midpoint still supplies 53. Delivery agents move from 271 to 341, closer to 360–378. Repeated signatures rise from 157 to 170 against 109–122. Generic boxes drop from 935 to 912 against 541–847. Across all requests, missing loading-port errors increase from 9 to 13, discharge-port errors from 8 to 10, and missing freight ownership remains 40 instead of 41. Marginal corrections do not reason about who owns each field or whether a group belongs together.

### Transfer and placement checks

I took the original first draw of the initial physical round from each of the 85 learned requests in the [newer matched 100](../r38-blank-form-audit/panel.md), fixed the correction above, and reproduced all 85 original token streams. Midpoint moves rare repeats from 17 to 10, delivery agents from 31 to 39, and valid density hits from 76 to 77. Page-number repeats fall 5→0, receipts 4→1, stamps remain 9→9. Generic static boxes rise 104→108. These first-draw counts precede retries and placement. They cannot be compared directly to accepted-cover counts.

I also placed randomly sampled changed pairs from the 765, requiring both trees valid with the requested density. There are 476 eligible Joint pairs and 511 Midpoint pairs. For each intervention I selected 16 per seed without replacement, using seed 20261228 plus the training seed. I used the original v8.3 cover Flow, B priors, common placement seed 20261228, 24 Heun steps and the hard and soft physical checks. Shape-dependent batching can change noise assignment. The subsets differ between interventions.

| Each comparison contains 48 pairs | Hard pass | Pass without warnings | Rare repeat | Agent | Static instances |
|---|---:|---:|---:|---:|---:|
| Original → Joint | 36→38 | 32→28 | 9→4 | 20→28 | 64→81 |
| Original → Midpoint | 41→40 | 35→33 | 7→7 | 20→24 | 82→73 |

The small, conditional sample gives no evidence that physically clean yield improved. In Midpoint there were three gains and four losses on hard validity and freight-grid missing errors rose from one to four. No print, filled text, OCR or extraction score was measured for the changed trees.

## Decision and reproduction

Use the soft correction as a control for a stronger experiment. Condition occurrence probabilities jointly on form family, requested count, prior occurrences and remaining functions, distinguishing partial labels from confirmed absence. In particular, keep the first role, the number of occurrences, and their purpose separate. Test whether a signature is for one issuer or two distinct parties before allowing a second. Evaluate missing ports, freight owners, anonymous space, panel placement, actual repeated wording and accepted yield together on a fresh panel. Preserve the existing direct and Depth controls. The weakness can be moved without a new architecture. Whether this requires retraining for a complete solution remains open.

The private scratch directory is `~/.local/share/documentparsing/checkpoints/r38-form-decision/structure`. Run from the repository root with the training interpreter, synthesis packages and project import paths, CPU only, one thread. Use U for this directory, B for `r38-blank-form-audit/topology`, L for `r38-layer1-qualification`, S for its `structure` directory, C for `r38-stage-c/topology`, all under the same checkpoint archive. X is `artifacts/flow_v8`. Run common.py, report.py, mass.py, opportunity.py, counter.py, sequence.py, calibrate.py, balance.py, comparison.py, physical.py, physical_balanced.py, newpanel.py and export.py in order. The JSON uses balanced for Midpoint. The field-only mass table counts names seen at least once, while sequence and opportunity count names seen exactly once. Only synthetic error codes and aggregates are published.

The first two interventions plus zero controls took 55.6 seconds and Midpoint 25.0 seconds. The paired placement jobs took 74.6 and 65.2 seconds. Peak process RSS across measured probes was about 1.45 GiB. These are isolated study costs. No checkpoint, source record, training policy or production sampler changed.
