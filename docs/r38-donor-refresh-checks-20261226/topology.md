# New V8.2 Stage 1 checkpoint and comparable targets

[Main findings](../r38-where-synthesis-differs-and-donor-refresh-2026-12-26.md) · [Evidence and replay](replay.md)

**Scope at 11:51 UTC.** I found a completed topology LM checkpoint and gate report for V8.2, plus its compiled corpus. I scored the two saved Stage 1 models locally on CPU without updating them. This is separate from the other team's generation, OCR and fitting work. No end-to-end conclusion about their new outputs follows from these checks.

## Which questions can we already answer?

* Did the target representation change? Yes. On all common covers the conditioning prefix and both count targets are unchanged. The tree sequence changes on **1,322/1,564 training** and **80/94 validation** covers. Comparing the two single-run loss headlines confounds a checkpoint change with a target change.
* Is the updated checkpoint better at modeling the new target? Mixed. V8.1 fits the new cover tree sequences better in aggregate. V8.2 fits the remaining held-out pages better, and assigns more probability to held-out cargo counts on average.
* Does a better count score show that the model learned the right table? The count score cannot establish this. It can improve by preferring the majority class. The model also needs to generate plausible uncommon arrangements, preserve their roles through placement, and leave the right space for what each role carries.

## Crossed replay

I used the two `best_topo_lm.pt` files under `artifacts/flow_v8/stage1_topo_lm_v8_1` and `stage1_topo_lm_v8_2`. I encoded the corresponding `dataset_r38_v8_1` and `dataset_r38_v8_2` validation splits using `prepare_topology_tensors`. I evaluated both models on both sequences, with padding, prompt, unknown column and unknown leaf targets masked just as in `topo_lm.py`. Cross-entropy is unsmoothed. For each native report I reproduced its actual aggregation, weighting the batch mean token loss by batch example count. For the subgroup analysis I pooled eligible tokens only. These averages need not be equal.

| Target corpus | Model | Original reporting method, 175 pages | 94 cover trees | Remaining 81 trees | Cover cargo count loss, 72 | Top-1 cargo counts |
|---|---|---:|---:|---:|---:|---:|
| V8.1 | V8.1 | .94454 | .95869 | .93228 | 1.2310 | 28/72 |
| V8.1 | V8.2 | 1.10370 | 1.13887 | 1.04679 | 1.1397 | 42/72 |
| V8.2 | V8.1 | .94925 | .94576 | .98982 | 1.2310 | 28/72 |
| V8.2 | V8.2 | .97028 | .98508 | .96599 | 1.1397 | 42/72 |

Lower loss is better. Tree loss here starts immediately after the two count tokens and includes the end marker. The diagonal recreates both reports to their published precision. On V8.2 targets, first averaging tree loss per page and then within each isolation group, V8.2 minus V8.1 is +.02065 on covers (V8.2 wins 23/54 groups) and −.04569 elsewhere (20/32 groups). Those are two separate conditional averages. The conditioning tokens, earlier tree decisions and counts are supplied from the reference sequence during scoring. These results do not measure free sampling, cover fit, OCR survival or extractor transfer.

The 72 non-unknown cargo counts cover only ten distinct conditioning prefixes and have frequencies 2, 1, 17, 42, 10 for 2–6 columns respectively. I separately fed each prefix alone to the models. The five-column token was the top prediction 49 times for V8.1 and **70** for V8.2. A constant five scores 42/72. Even on the 14 exact labels, 11 versus 12 correct is too little evidence to infer broad generalization. A stochastic generator should supply a distribution of forms under a condition. Always rendering the most likely one would sacrifice precisely the variation the user wants.

In the saved `mode_a_lm_covers` samples V8.2 does generate 30 three-column, 35 four-column, 101 five-column and 34 six-column covers out of 200. V8.1 generates 54, 31, 87 and 28. Both have 200 distinct whole signatures. In `scripts/train_flow_v8_stage1.py` lines 232–255 the style, freight and density cycles share the same loop index. The test visits just four joint conditions, each 50 times. For example, borderless overlay always pairs with dense and no freight grid. This is a designed screen. It does not estimate operational prevalence, and distinct tree signatures do not measure semantic diversity. Sample observed joint conditions for calibration and additionally cross supported alternatives within each family to expose shortcuts.

## Which counts really have exact supervision?

I traced `compiler.py` lines 619–778, `grammar.py::_resolve_table_count_token` and `encode_record_to_tokens`, then `topo_lm.py` lines 149–186. The compiler distinguishes a verified end, a prefix with no observed end and a proposal. I re-encoded and decoded each cover record, classified the path in order and asserted the resulting count against its source. The cover counts below are identical across V8.1 and V8.2.

| Evidence path | Training cargo | Validation cargo | Training freight | Validation freight |
|---|---:|---:|---:|---:|
| Exact count supplied | 145 | 14 | 168 | 4 |
| No freight grid via effective control after exact branch | — | — | 566 | 46 |
| Lower bound at least two | 383 | 5 | 106 | 2 |
| Proposal count used | 851 | 53 | 508 | 35 |
| Unknown token | 185 | 22 | 216 | 7 |
| Total | 1,564 | 94 | 1,564 | 94 |

Only **145 of 1,379 scored training cargo-count tokens** use the exact branch. A lower bound of three and an observation of exactly three become the same target. For proposals the code computes the count of proposed column starts. It does not consult the separately recorded `attr_groups_agreed` at this point, despite the adjacent corroboration comment. Of 851 proposal-derived cargo tokens, 657 carry that agreement and 194 do not. Freight gives 400 and 108. A false agreement flag can mean lack of review. It does not itself mean a disputed or wrong label. The no-grid control can itself come from the proposal when V2 control evidence is absent. Neither the 566 nor the 46 can be equated automatically with proven negative freight grids.

There is also evidence against declaring a mass mislabeling event. On 376 of the 383 cargo lower-bound cases, the proposal count equals that bound. The other seven proposals are smaller. Evidence sources are related and agreement is insufficient to prove a terminal column. This is a demonstrable collapse of source certainty, with unknown impact on quality. These counts apply to the **Stage 1** target, independent of Stage 2's separate treatment of measured cuts and intervals.

## Testable change to the supervision contract

1. Preserve count provenance, allowed counts, ordered header and body functions, repeated panels and spanned groups through compilation. A disputed or unknown role should leave independently verified walls available. A grid, a payment panel and a freight mention need distinct labels.
2. On held-out training families, blind the tested proposal to the answer, then compare count and ordered role assignments against independently read header groups, body occupancy and endpoints. Sample positives and negatives from every evidence path. Include disagreements, wide tables and ambiguous spanning headers. Report conditional reliability and missingness by family and count.
3. For a known count, score the exact class. For a true lower bound, a candidate objective is negative log of the sum of probability over feasible counts. A verified ordered heading grouping and terminal evidence may narrow that set. An unreviewed proposal can be retained as a proposal. Calibrate its use before treating it as exact. For an autoregressive sequence, also address what count the subsequent tree conditions on. Marginalize complete paths or use an explicit partial-input representation and verify train–sample consistency. Masking only the count loss while forcing a possibly wrong count into every later token leaves a hidden dependency.
4. Compare both held-out likelihood and empirical joint frequencies of count × ordered roles × width × content fit under matched prefixes and free sampling. Include survivor bias after validation and OCR. First run the [role-routing interventions](placement.md). If good roles survive when declared but the current model cannot generate them, then revise the learned target. If declared roles still fail, solve their fit and observation before training another model.

The files `counts.py`, `cross.py` and `countmode.py` with their logs in the private checkpoint reproduce the checks. The saved weights have SHA-256 prefixes `bcfcd154ba01` and `740817632a7b` respectively.

## Stage 2 sensitivity to the representation, separate from the topology LM

I also crossed **V8.0 and V8.1 full multipage layout checkpoints** with the observed V8.1 and V8.2 validation tree encodings. This holds the topology input fixed when comparing models and holds the weights fixed when comparing encodings. It bypasses Stage 1 sampling. It does not use a V8.2 Stage 2 checkpoint. The two encodings can express the same printed form through different trees.

Of the 91 covers in the three-way intersection of the layout validation sets, the same one fails the required-compartment check on both encodings. I verified the other 90 page keys are identical and in the same order. I assigned the same ten scenarios per form by fixed shuffle of the Phase 5 request manifest and ran 24 Heun steps for each of seeds 20261226, 20261227 and 20261228. The first draw on the older encoding reproduces both original placement controls exactly. The same [instrumented Clerk](placement.md) records its first packing attempt. There are 2,700 narrative and 8,019 equipment attempts per cell. These are repeated measurements on the same forms and shipments.

| Supplied tree | Stage 2 weights | Aligned first narrative | Aligned equipment | Full-width equipment | Equipment pending after cover |
|---|---|---:|---:|---:|---:|
| V8.1 | V8.0 | 2,588 | 2,468 | 126 | 5,425 |
| V8.1 | V8.1 | 2,578 | 2,893 | 190 | 4,936 |
| V8.2 | V8.0 | 2,574 | 2,719 | 206 | 5,094 |
| V8.2 | V8.1 | 2,596 | 2,954 | 212 | 4,853 |

On V8.1 trees the change in aligned first narratives per 900 was −11, +7 and −6. On the V8.2 trees it was +9, +11 and +2. The **equipment** advantage of V8.1 weights persists in all six paired draws, as does more full-width equipment. V8.1 weights save 489 or 241 cover rollovers respectively across the three draws. Pending rows can be valid continuations. Extra full-width rows can obscure relationships. Counting only page utilization, whole signatures or first narratives can therefore lead to opposite decisions. Every draw's non-aligned first narratives were confined to two isolation groups. The first controlled routing intervention is a local mechanism, with no grounds for extrapolating its original −11 example to every seed.

For replay, use `paircheck.py`, `paired.sh 0 1` and `sumpair.py`. Per-seed files record both model hashes and raw counts. The paired experiment does not judge actual subsequent pagination, Paddle recovery, full form acceptance or KIE. Test those outcomes together before choosing a system.
