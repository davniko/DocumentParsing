# Stage C · Can we learn required roles without assigning disputed labels?

**Knowing that a role must occur somewhere can materially help locate it. The premise needs independent support.** In a controlled challenge, both ports were identified correctly in 60 of 144 views using the C topology models' unconstrained role scores. Requiring coverage raised that to 123. Nine of those 144 views swapped the two ports under the constraint. In a separate adverse challenge, forcing a missing role onto an unrelated known cell rose from 14 to 68 of 213. The task is to learn to account for roles while preserving uncertainty about where they belong.

## What is actually missing?

The [current packet requirements](../../src/document_ocr/synthesis/flow_v8/packets.py) are shipper, consignee, notify, B/L number, cargo canvas, loading port and discharge port. A requested grid additionally needs a freight charges owner. These are requirements for a usable synthetic front. Whether a particular real bill visibly supports every role is an independent question.

I joined the [structural names and grants](../../src/document_ocr/synthesis/flow_v8/schema.py) to the [canonical tree tokens](../../src/document_ocr/synthesis/flow_v8/grammar.py) on both releases. Unknown means the compiler retained an occupied region but withheld its role. A visible structural name can come from an unverified proposal. These counts do not measure certified-label coverage.

| Naming status among the required roles | Training fronts | Validation fronts |
|---|---:|---:|
| All explicitly represented | 1,403 | 89 |
| Each missing name present as a proposal at an unknown slot | 138 | 2 |
| Enough unknown slots, no proposal for at least one missing role | 20 | 2 |
| Too few unknown slots to supply all missing roles | 3 | 1 |

The 161 incomplete training pages have 171 missing role occurrences, including 81 B/L numbers, 39 freight charge owners and 34 cargo canvases. Of these 171, 148 have a candidate at an unknown slot. The archived readers flagged 121 for instance problems alone, 17 for both role conflict and instance problems, and ten for role conflict alone. No candidate was found for 23 occurrences. The [compiler's owner selection](../../src/document_ocr/synthesis/flow_v8/compiler.py) can use the same proposed name to choose a cargo body or freight owner. Counting that pointer as a second independent confirmation would be circular.

On the 109 sparse fronts without a grid, 89 name all required roles. Of the 20 incomplete ones, 18 lack an explicitly named cargo canvas. All seven sparse-grid training fronts name all their required roles. Their low numbers still limit generalization. See the [support study](support.md).

If u slots are unnamed and r distinct obligations remain, there are u!/(u−r)! ways to choose one witness per obligation, ignoring physical constraints. This counts injective assignments only. On three training pages no injection exists. Six admit one and 152 admit multiple. For two obligations in eight slots there are 56 possible injections. A rule requiring both ports somewhere cannot distinguish a correct placement from a swap. On exchangeable slots either assignment has the same score. A deterministic tie-breaker supplies no evidence.

## Experiment design

The [probe](../../scripts/flow_v8_latent_assignment.py) evaluated the six direct, validation-selected topology checkpoints from the [main comparison](topology.md), seeds 41–43 on B and C. B steps were 1,300 / 1,100 / 1,400. C steps were 1,400 / 1,500 / 1,200. Both releases use the same 94 designated validation fronts. The script checks training and evaluation group separation and the checkpoint's dataset manifest. No new training occurred for this test.

1. For each page, preserve the complete tree, inventory count, prompt, cargo and freight conditions and existing unnamed leaves. Locate each leaf by its canonical index. Verify that every mapped name agrees with the token before hiding. Only V2-granted names serve as held-out answers. They occur on 76 pages in 42 isolation groups. The 1,279 single-hidden cases include every such name. Repeating cases across seeds is a stability check.
2. Replace the selected names by the occupied-unknown token before evaluation. The language model supplies next-token logits at the preceding position on this masked sequence. Restrict to deployable named leaves and normalize. No future token is read by the causal predictor. The baseline uses the most likely name independently at each slot. All pre-existing unnamed slots compete with the artificially hidden ones.
3. Separately compute which packet-required names are absent from the *whole visible inventory*. This supplies extra information unavailable from a prefix alone. The constrained comparison is offline completion with a known tree. Free generation would need its own mechanism to predict the inventory or reserve space for obligations.
4. Condition the product of those per-slot distributions on the event that **each missing name occurs at least once**. For the highest probability joint assignment, give each slot its best role, then find the minimum-cost one-to-one assignment of missing names to witness slots. The cost is log probability lost relative to a slot's best role. Remaining slots keep their initial best names. This solves the coverage-only problem because any feasible assignment has a set of witnesses. It does not enforce singleton caps, prohibit repeat owners, model ownership across pages or establish physical placement.
5. For soft posteriors, a forward-backward recursion tracks the subset of missing roles already observed. At each slot the probability mass of an unrelated name leaves the subset unchanged. A missing name adds its bit. The terminal all-bits-set probability is the event mass Z. The suffix probabilities and prefix probabilities give each name's conditional probability at each slot. This sum is exact for **fixed masked-context scores**. It is not the exact joint posterior of an autoregressive decoder that recomputes later logits after filling earlier slots. The marginal best choices can violate joint coverage.
6. If u < r the comparison records an infeasible case before scoring either option. The single-required and adverse panels each have one such case per checkpoint. For two selected fields, both must be correct at their own positions.

## Matched outcomes

All triples in the per-seed table follow seeds 41, 42, 43. The [full results](latent.json) include counterfactual coverage, displaced-field errors, role totals, losses and timings.

| Panel | Scorable per seed | B independent → joint | C independent → joint |
|---|---:|---|---|
| Hide one required field | 380 of 381 | 345 / 339 / 342 → 376 / 375 / 373 | 345 / 348 / 343 → 375 / 375 / 373 |
| Hide one other field | 898 | 593 / 599 / 607 → 585 / 592 / 599 | 601 / 603 / 588 → 593 / 595 / 580 |
| Hide both unique ports | 48 | 13 / 26 / 24 → 43 / 42 / 43 | 21 / 12 / 27 → 43 / 39 / 41 |
| Hide one required and one other | 72 | 40 / 46 / 41 → 41 / 48 / 42 | 42 / 44 / 44 → 45 / 45 / 45 |
| Remove the required owner's candidacy, score the other field | 71 of 72 | 41 / 48 / 43 → 33 / 36 / 37 | 45 / 47 / 45 → 35 / 37 / 33 |

- **Single required.** In 327 of 380 feasible cases more than one injection was possible. For a uniformly random witness the expected number of correct assignments to the hidden role is 144.42 per seed. The C models rose from 1,036 to 1,123 correct of 1,140. Shipper accounts for 57 of the 87 extra successes and B/L number for 13. Only three unique grid-required freight owners were available per seed. The 24 controllable cargo canvases and three freight owners already scored perfectly before constraints. This experiment provides no direct evidence for recovering the 73 disputed or missing cargo and freight owner occurrences.
- **Two ports.** The C best joint assignment covered both roles 144 times and placed both correctly 123 times. Nine reversals remained. Taking marginal best names independently placed both correctly 125 times but satisfied both obligations only 140 times. The control demonstrates why a role-count metric is insufficient.
- **Other fields.** In 14 of 898 single-hidden nonrequired cases there was a pre-existing obligation elsewhere. C lost 24 correct answers across the three seeds. In the 72 mixed cases, selected by page-key-seeded random draws among unique required names and unrelated names, C rose only from 130 to 135 complete successes out of 216.
- **Deliberately unavailable witness.** Using the same mixed pairs, leave the true required field masked but exclude it from the candidate slots. This simulates an ownership failure. Natural incidence remains unknown. The joint rule always puts a witness somewhere on the 213 feasible views. Some other slots were naturally uncertain. The demonstrable errors are substitutions into the held-out unrelated field. B rose from 11 to 66 such substitutions. C rose from 14 to 68. Even a posterior of at least .95 did not protect the unrelated cell. On C, 46 of 85 high-confidence marginal predictions of that field were wrong. On the ordinary required panel zero of 1,070 high-confidence marginal predictions were wrong. The same confidence threshold has very different meaning when the premise fails.

## What is defensible?

The strongest positive result is recovery in **controlled masking**. On C the multiclass Brier loss for the marginal distribution of a required name fell from .119 to .013. Across both ports it fell from .478 to .126 per field. For the unrelated field in the adverse test it rose from .498 to .827. These changes on the same weights and contexts isolate the dependence on the coverage assumption. They do not measure naturally disputed cells. The natural unknown population was retained as competing slots, but their identities were never supplied as answers.

The immediate experiment supported here is to hide **known** required roles during training and score the coverage event on the genuine candidate slots. Preserve the observed labels for the ordinary objective and evaluate localization independently. For a known obligation set, the additional loss can be expressed as −log Z with gradients through the per-slot scores. A missing page-level fact must stay unknown. Giving the wrong event a high weight would encourage the precise substitution observed above.

A second possible use is to direct review to sources that independently establish presence in a particular group of slots, even if exact ownership is ambiguous. A raw proposal, a compiler pointer derived from it, or a generation-policy requirement alone provides inadequate evidence. Unknown real instances with competing evidence remain unresolved. Never convert the diagnostic MAP labels into clean training labels on that basis. No ambiguous cell was promoted or discarded in this experiment.

The validation cases have good existing grants, which introduces selection bias. Repetitions across seeds, multiple hidden positions in the same form, the paired versus single panels and the two training releases all share evaluation cases. The controls support a learning experiment. They do not certify new labels, prove that all required roles are present in every bill, or estimate an extractor improvement.

## Can model confidence tell us when to apply the constraint?

I checked an exploratory equal-odds rule after the first experiment. Force coverage only if Z, the original mass of the coverage event, is greater than .5. Otherwise retain the raw prediction. On C the unrelated cell substitutions returned to the original 14/213. But the single-required result also returned to 1,036/1,140 and paired ports to 60/144. B replicated this trade-off, with 11/213 substitutions and 1,026/1,140 and 63/144 correct. Independent evidence of presence remains the important distinction. This one test cannot exclude every other threshold or a learned ownership verifier.

## Reproduction

Use an unoccupied output directory per experiment. The training Python environment should see the repository root and source directory.

```bash
exp="$HOME/.local/share/documentparsing/checkpoints/r38-stage-c/topology"
python scripts/flow_v8_latent_assignment.py \
  --dataset artifacts/flow_v8/dataset_r38_stage_b \
  --weights "$exp"/direct-{41,42,43}.pt --out latent-b
python scripts/flow_v8_latent_assignment.py \
  --dataset artifacts/flow_v8/dataset_r38_stage_c \
  --weights "$exp"/c/direct-{41,42,43}.pt --out latent-c
```

The complete evaluation with the extra odds control took 64.11 s and peaked at 970,076 KiB RSS for B. C took 71.96 s and peaked at 938,944 KiB. Each used one CPU thread. The first runs without the odds control took 68.10 s and 70.05 s at 963,020 and 897,112 KiB. I checked every previously recorded role and panel statistic against the rerun and found exact matches. Concurrent machine load varied. These are costs for a new offline diagnostic. The runtime decoder is unaffected.

The [tests](../../tests/test_flow_v8_latent_assignment.py) check marginal probabilities, event mass and the joint assignment against exhaustive enumeration, exchangeable ties, infeasible controls, the correct shifted position for logits and a false high-confidence obligation. Together with the [support checks](../../tests/test_flow_v8_prompt_support.py) they passed all 11 cases.
