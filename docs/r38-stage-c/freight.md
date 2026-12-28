# Stage C · Freight ownership on sparse fronts

## What the tests establish

A sparse generated cover can have exactly the requested number of fields and a perfectly legal six-column count, yet never generate a compartment for the money table. On 87 first sparse-grid draws the fixed 1,200-step depth model omitted that role 23 times. On 14 of those draws this was the only obstacle to a valid, density-matched topology. Even on the 60 draws with a training example for the exact style, grid and requested field count, **15** missed the owner.

There are two distinct problems.

1. **The tree often commits to a layout without a usable footer before the cargo field has finished.** On failed draws, resetting the whole tree was consistently better than giving the decoder another chance to finish the same prefix. Simply asking for fewer monetary columns didn't solve it.
2. **The accepted layouts still mix conventions associated with different field counts.** The depth arm at 1,200 steps did deliver 70 joint outcomes in 87 two-draw trials, with 69 distinct anonymous trees. Their monetary grids often looked structurally like much denser forms. Successful placement tells us that the printer can use a form. It leaves the distribution of form designs open.

This is a conditioning and allocation diagnosis. The role and count interventions below use the original trained checkpoints. No source was relabelled, no label inferred from the grid requirement was promoted and no runtime change was made. These tests do not establish an effect on KIE.

## What counts as evidence

A front's density is based on occupied compartments including unnamed ones. The sparse bucket ends at 22. In the [grammar](../../src/document_ocr/synthesis/flow_v8/grammar.py) the prompt includes the requested grid flag. A subsequent token gives the freight column count. The tree must then contain at least one `freight_charges` leaf for a positive grid request. A `freight_payable` prompt, a `freight_totals` box or a legal clause cannot satisfy this obligation. Conversely, observing `freight_charges` alone does not prove a monetary grid. Seven of the 109 sparse, grid-negative training fronts also carry this role.

The [renderer](../../src/document_ocr/synthesis/flow_v8/renderer.py) independently excludes payment panels and checks eligibility and alignment with the plan. A tree with two charges leaves can have a usable unique physical owner. For location comparisons I use only trees with one such leaf. Positions on real fronts come from the compiled allocation, with its original uncertainty. On synthetic fronts they come from the actual placed boxes. The two sources of geometry are different. No equal-ratio placeholder from topology decoding is treated as observed space.

The [source audit](data.md) independently checked the seven positive fronts and the two later pages once counted among sparse covers. The later pages remain excluded. Here are all seven positives in that audit's original Stage B train order, unchanged in Stage C. Each belongs to a different isolation group.

| B row | K | Style | Grid control | Columns | Charges role | Complete V2 box | Width × height |
|---:|---:|---|---|---|---|---|---|
| 471 | 19 | Full, proposed | Proposed | 3 corroborated | Granted | Yes | .465 × .195 |
| 1,023 | 22 | Full, proposed | Proposed | 4 corroborated | Unverified proposal | No | .425 × .108 |
| 1,238 | 22 | Semi, proposed | Proposed | Unknown | Reader agreement | No | .480 × .226 |
| 1,751 | 19 | Full, granted | Proposed | 3 terminal | Granted | Yes | .414 × .210 |
| 2,094 | 22 | Full, proposed | Granted | 3 terminal | Granted | Yes | .482 × .067 |
| 2,176 | 21 | Full, granted | Granted | Unknown | Reader agreement | No | .527 × .172 |
| 2,456 | 22 | Full, granted | Proposed | 3 corroborated | Reader agreement | No | .432 × .218 |

The header ID and body ID both name the single charges slot on each front. This linkage can derive from the same observation. It is not a second vote on the slot's identity. Two slots have an explicit table kind, one has an unspecified freight kind, and four lack a granted kind. The four incomplete boxes also lack a complete combination of physical and allocation masks. For instance, row 1,023 has good evidence of four column groups yet the owner role remains a proposal. Row 2,176 has a granted grid but no defensible track count. No determination of the two unknown counts is possible from this audit. **Zero known sixes** is the appropriate claim.

## What the neighbors tell us

The [measurement script](../../scripts/flow_v8_freight_owner.py) walks the actual ordered split trees. The first split separating two leaves proves one ordering. A V split stacks children top to bottom and H places them left to right. In the table, *side pair* means a single charges compartment below the cargo canvas and left of some signature by these splits. *Early* means a charges slot among the next two occupied leaves after the first canvas in preorder. *Prose* means legal prose later in preorder. These are diagnostic relationships, never compulsory gates. The signature and prose columns measure recorded identities. Masked roles can hide true presence.

| Grid-positive C training fronts | Pages | Groups within band | Charges present | Single | Early | Signature | Side pair | Prose | Known six / unknown count | Median single width × height |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| K ≤ 22 | 7 | 7 | 7 | 7 | 7 | 7 | 5 | 0 | 0 / 2 | .465 × .195 |
| 23–24 | 9 | 5 | 8 | 8 | 6 | 6 | 1 | 6 | 0 / 3 | .497 × .145 |
| 25–26 | 39 | 20 | 38 | 38 | 33 | 38 | 10 | 21 | 2 / 4 | .496 × .170 |
| 27–32 | 598 | 104 | 577 | 532 | 477 | 503 | 28 | 388 | 325 / 118 | .900 × .113 |
| 33+ | 267 | 46 | 251 | 239 | 52 | 258 | 14 | 215 | 98 / 88 | .761 × .141 |

These are unweighted corpus counts. Groups can span bands. The training sampler applies visual-cluster weights. See the [exposure analysis](support.md) for the sampling law and [latent assignment audit](latent.md) for the 39 masked or disputed owner cases. There are no sparse positive validation fronts. Seven noisy source layouts cannot establish the true market distribution. The 48 layouts at K=23–26 belong to a neighboring group. In particular signature placement and legal prose already vary substantially there. Treating every sparse form as if it must copy one of the seven would be an unsupported restriction.

## What goes missing on generation

All [topology panels](topology.md) below apply the existing packet limit on legal prose during generation. No root constraint was used. The same 29 replay requests are repeated at training seeds 41–43, yielding 87 first attempts per model. The exact support group contains 20 requests per seed. The next eight have training examples for the style, grid and density bucket, without that exact K. One borderless request has no support for the combination. Direct never reads K. Its exact-support partition is paired to the K given to the other arms. *Joint* here means all topology and compartment checks plus the requested bucket. All other errors are independently recomputed even if the original dispatcher stopped after detecting a missing owner.

| Model | Owner misses / 87 | Misses among exact 60 | Misses among other 24 supported | Misses among 3 unsupported | Only owner prevented joint | First joint / 87 |
|---|---:|---:|---:|---:|---:|---:|
| Direct 1,200 | 8 | 5 | 2 | 1 | 1 | 21 |
| Count 1,200 | 21 | 11 | 8 | 2 | 14 | 53 |
| Depth 1,200 | 23 | 15 | 8 | 0 | 14 | 55 |
| Count, validation-selected | 14 | 9 | 4 | 1 | 10 | 54 |
| Depth, validation-selected | 34 | 24 | 9 | 1 | 25 | 45 |

Direct loses far more often on the size objective. Selecting a checkpoint on likelihood also gives a different trade-off from the common-step experiment. The same inputs are used across arms. Totals across arms below describe paired diagnostics on related models and repeated prompts. Those samples are dependent.

**Which role took the slot?** On the seven training fronts the next leaf after cargo is charges five times, a static box once and declared value once. In both exceptions charges follows one leaf later. For the 23 first-draw failures of depth at 1,200 steps, seven instead start their post-cargo sequence with prose, three start with a payment prompt, two with a carrier receipt, two with delivery agent and one each with vessel-only, container schedule or signature. Three end after cargo and another three have no cargo canvas. Fifteen contain a payment prompt somewhere but only three put it next. Count at 1,200 steps has 21 misses, with seven prose-first, two payment-first, three ends after cargo and three absent canvases. The sequences are consistent with several different footer plans. There is no single substitute role and no observed counterfactual proving which slot *should* have been the owner.

## Interventions on the same token streams

The [control experiment](../../scripts/flow_v8_freight_counterfactual.py) replays each request with the same model, seed, prompt and position-indexed quantiles. It reproduced **636/636** saved token sequences across the four count/depth arms, including the 24 sparse-grid stress prompts per seed. It then changes one request variable at a time. Switching grid off also changes the admissible column set by construction. The separate column tests retain grid on and condition on an admissible three or six after sampling the cargo count. K=22 tests the highest sparse field allowance. It would destroy count variation as a policy.

| Model | Owner present, grid on → off, replay | First joint, original / three / six / K=22, replay of 87 | Same comparison, stress of 72 |
|---|---|---|---|
| Count 1,200 | 66 → 12 | 53 / 56 / 50 / 67 | 49 / 51 / 44 / 47 |
| Depth 1,200 | 64 → 22 | 55 / 58 / 57 / 56 | 50 / 43 / 50 / 46 |
| Count, selected | 73 → 17 | 54 / 54 / 54 / 58 | 51 / 44 / 50 / 55 |
| Depth, selected | 53 → 10 | 45 / 47 / 40 / 49 | 38 / 38 / 40 / 43 |

The decoder responds to grid conditioning. The response is incomplete. With depth at 1,200 steps, conditioning on three columns recovered nine owners and lost ten in the same replay. The large improvement at K=22 for fixed count did not survive its stress comparison. Altering the marginal column count or filling every sparse form to its limit has no consistent justification here.

### When is a repair too late?

The [redraw experiment](../../scripts/flow_v8_freight_redraw.py) takes the first owner failures and pairs one extra draw per strategy using the second-attempt seed. It leaves out cases missing the cargo canvas, which cannot be restarted at that boundary. In each comparison K stays at its original value, except the archived second attempt which sampled its own K. *Header* saves the two table counts. *Halfway* also saves half of the body tokens through the first cargo canvas, rounded down. *Through cargo* fixes the entire prefix through that leaf and lets the model freely regenerate the rest. All saved tokens are replayed under the same grammar. No extra leaf or role is inserted.

| Challenge | Missing owner | No canvas | Compared | At least 3 slots left | K exhausted | Archived redraw joint | Fresh whole, same K | Header | Halfway | Through cargo |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Count 1,200 replay | 21 | 3 | 18 | 11 | 4 | 10 | 7 | 9 | 7 | 6 |
| Depth 1,200 replay | 23 | 3 | 20 | 16 | 3 | 12 | 12 | 9 | 12 | 7 |
| Count selected replay | 14 | 0 | 14 | 10 | 2 | 10 | 7 | 5 | 3 | 3 |
| Depth selected replay | 34 | 2 | 32 | 23 | 4 | 14 | 16 | 19 | 14 | 6 |
| Combined replay | 92 | 8 | 84 | 60 | 13 | 46 | 42 | 42 | 36 | 22 |
| Combined stress | 66 | 3 | 63 | 50 | 6 | 34 | 34 | 30 | 22 | 20 |

The available count is requested K minus occupied leaves through the canvas. It provides a learned allowance. The model can exceed it and the available slots can still be too small to print. Replaying a full prefix changed 12 replay failures into successes relative to fresh whole generation at the same K, but lost 32 successes. Stress gained nine and lost 23. The decline survives on the individual arms. Part of the prefix can already contain unrelated omissions. Even on **owner presence alone**, the whole draw supplies 57/84 and the suffix 29/84. That makes a local substitution or late footer retry a weak default. Selection on an initial failed draw is intentional. It answers a repair question and does not localize a specific attention layer.

## Do the eventual accepted layouts look structurally right?

I joined the [placement ledgers](placement.md) to all saved topology sequences by ID and attempt. These columns use the original two-attempt selection among physically valid layouts by number of soft warnings then attempt. Require actual printing, fact conservation, no detected contradictions and density agreement for *final joint*. This selection does not use target density or downstream result in ranking. The two selected checkpoints and fixed depth have complete placement ledgers here. Fixed count and fixed direct are only compared above at topology level.

| Model | Physical / 87 | Final joint | Unique unnamed trees among final | Single charges below canvas | Signature | Side pair | Post-cargo prose | Six columns |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Count selected | 68 | 66 | 65 | 64 | 49 | 10 | 29 | 27 |
| Depth selected | 60 | 60 | 59 | 58 | 38 | 6 | 30 | 20 |
| Depth 1,200 | 70 | 70 | 69 | 68 | 58 | 9 | 28 | 21 |

Every arm has two final forms with multiple charges leaves. Anonymous uniqueness retains branches, spacers and child order. It does not imply diversity by form family. The 1,200-step depth outcome gets the broad relationship right whenever the owner is unique, and places charges among the next two fields in 65 of 70. Its output nevertheless requests 32 grids with five or more columns. The seven sources show none of those among five resolved counts. Only 14 of the next 48 fronts at K=23–26 have five or more known columns, including just two sixes. The larger K=27–32 regime frequently uses a six-column, nearly page-wide structure.

| Unique-owner measurements | Overall median width × height | Width, 2–4 columns | Width, 5–7 columns |
|---|---:|---:|---:|
| Observed sparse | .465 × .195 | .432 (5) | — |
| Observed K=23–24 | .497 × .145 | .494 (3) | .554 (2) |
| Observed K=25–26 | .496 × .170 | .495 (23) | .566 (11) |
| Observed K=27–32 | .900 × .113 | .449 (54) | .901 (407) |
| Count selected | .597 × .130 | .492 (25) | .873 (39) |
| Depth selected | .603 × .117 | .526 (30) | .795 (28) |
| Depth 1,200 | .559 × .121 | .474 (37) | .825 (31) |

Width and height are fractions of the entire page. Parentheses give subgroup size. The smaller generated grids do resemble neighboring forms in width. The wide grids look more like a different, common regime. The observed contrast within the high-column band suggests that correcting the count distribution alone could still leave a width gap. This is a joint pattern among survivors. It cannot by itself assign fault to the geometry network because topology, available siblings, count, physical constraints and selection all vary. Height, in particular, needs more verified references.

## What to do with the result

**Keep the independent ownership and physical gate.** Prefer a fresh whole draw to a footer-only redo. Existing retries already provide this mechanism. There is no evidence for granting a role to a legal paragraph, always producing three columns, always spending 22 slots, or requiring signatures to sit beside the grid.

For the next matched training intervention, expose the *remaining* required roles at every tree step alongside K and depth. Compute this state causally from the requested page function, grid and emitted named leaves. Let the model learn to reserve space early. Separate observed owner-present positives, resolved absences and unresolved identities in the supervision. When a role is masked, a hidden slot could have discharged that obligation. Use a set of possible remaining states or mask that component of the state loss until it is determined. The [assignment test](latent.md) shows why blindly forcing completion can manufacture links. Include a separate comparison learning the joint distribution of table width demand, count and footer layout on observed positives with incomplete count supervision retained. Evaluate on the same paired requests, including all rare and unsupported conditions. Track first owner misses, valid density matches, signatures, repeated roles, ordered links, usable width by column count, physical and conserved packets, and anonymous diversity. The observed conditional differences justify testing this change. They cannot certify that training it will work.

## Reproduction and limits

[Aggregate results](freight.json) combine the source analysis, both topology panels, three placement arms, four intervention arms and redraws. The script's shared summary fields include generated-policy validity when applied to observed rows as well. Unknown counts and other incomplete supervision can fail that policy. Those validity fields are **not** rejection decisions on real samples. All commands used the training Python environment with the repository, `src`, `scripts` and synthesis dependencies on its import path. They used CPU only, one numerical thread. The private ledgers retain original seeds. Original B row ordinals above come from the verified [source ledger](data.md).

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
C="$HOME/.local/share/documentparsing/checkpoints/r38-stage-c"
D=artifacts/flow_v8/dataset_r38_stage_c
base=(--top "$C/topology/c")
arms=('depth-{}-1200' 'count-{}' 'depth-{}')
python -m scripts.flow_v8_freight_owner "${base[@]}" --dataset "$D" --placement "$C/placement/c" --arms "${arms[@]}" --out study.json
python -m scripts.flow_v8_freight_owner "${base[@]}" --dataset "$D" --arms 'direct-{}-1200' 'count-{}-1200' --out baseline.json
python -m scripts.flow_v8_freight_counterfactual "${base[@]}" --arms "${arms[@]}" 'count-{}-1200' --out controls.json
python -m scripts.flow_v8_freight_redraw "${base[@]}" --arms "${arms[@]}" 'count-{}-1200' --out redraws.json
python -m pytest -q tests/test_flow_v8_freight_owner.py tests/test_flow_v8_count_trial.py
```

The two inventory and placement reads took 8.76 and 7.23 seconds. Controls took 69.24 seconds plus 23.35 for fixed count. Redraws took 25.82 seconds plus 10.02 for fixed count. Maximum observed process peak was 825,652 KiB RSS. Summed decoder time on the same challenged batches was 6.68 seconds for fresh whole generation versus 7.01 through cargo. This diagnostic deliberately recomputes the saved prefix to validate every step. It measures no cached speedup. The [diagnostic sampler](../../scripts/flow_v8_count_sample.py) now accepts optional column and unfinished prefix controls. Its ordinary path exactly reproduced the saved sparse-grid sequences cited above. Fifteen tests passed in 12.55 seconds, including grammar contradictions, alignment, failed attempts, prefix identity and role alternatives. No GPU jobs or API calls were used for this follow-up.
