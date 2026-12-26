# What the trained extractors do on the same input

[Main review](../r38-flow-v8-phase5-independent-review-2026-12-26.md) · [Methods and replay](replay.md)

## Two questions require different tests

In ordinary evaluation the extractor sees OCR and generates its answer from start to finish. One wrong brace can change every subsequent decision. [Scoring](score.md) and [decoding](decode.md) use those outputs. Here I replayed the saved checkpoints on the GPU with the correct answer up to each next token. This lets us measure how much probability the model gives that token, including on bills where ordinary generation went off course. Lower negative log probability (NLL) is better. A token can be the top choice and still have a low probability. An entire field can have the correct top choice at every position under this test and still be lost during ordinary generation.

C is Phase 5, D is the V8.1 rebuild, P is Phase 4, B is R37 Option B. All use the direct R35 target. Validation contains 60 bills and Ext 89. I reused the exact token IDs, page and boundary roles and 14 spatial values, regenerated from source and checked against the Arrow cache. I confirmed each reference retokenized to the cached labels including EOS. I loaded the corresponding spatial encoder and LoRA adapter for every checkpoint, in evaluation mode, SDPA and bf16 with the configured final logit transform and float32 cross entropy. No parameter updates, decoding constraints or sampler changes.

## Checkpoint behavior

| Checkpoint | Val loss | Ext loss |
|---|---:|---:|
| P124 | .127748 | .133747 |
| C62 | .123858 | .124034 |
| C124 | .120261 | .121771 |
| C186 | .127813 | .125499 |
| D62 | .119850 | .124003 |
| D124 | .115560 | .118732 |
| D186 | .121515 | .125535 |
| B186 | .096170 | .108185 |

The table averages batch losses in the trainer’s order, with two examples per batch and length padding. The four C/D Ext entries before 186 are new post hoc replays. The other 12 reproduce the logged losses within 0.000001. Ext has already been used for diagnosis. Treat it as a development panel from here on. I did not generate new Ext predictions or choose a checkpoint on that split.

For a separate comparison I averaged each bill's own token loss, then resampled the same bills in pairs, 10,000 draws at seed 20261226. Entries are differences of means and 95% percentile intervals. This weighting differs slightly from the trainer. The intervals condition on these runs and omit seed-to-seed training variation.

| First minus second | Val | Ext |
|---|---:|---:|
| D62 − C62 | −.00278 [−.00869, +.00351] | −.00016 [−.00448, +.00422] |
| D124 − C124 | −.00373 [−.01176, +.00354] | −.00239 [−.00786, +.00282] |
| D186 − C186 | −.00589 [−.01493, +.00228] | +.00040 [−.00447, +.00524] |
| D186 − D124 | +.00561 [−.00013, +.01129] | +.00684 [+.00281, +.01094] |
| C186 − C124 | +.00777 [+.00215, +.01379] | +.00405 [−.00081, +.00883] |
| C186 − P124 | −.00042 [−.01229, +.01151] | −.00883 [−.01547, −.00230] |
| D186 − B186 | +.02631 [+.01784, +.03484] | +.01894 [+.01122, +.02652] |

D's lower average Val loss is reproducible. Only 31 of 60 individual bills favor D186 over C186. The same comparison on Ext is essentially tied. C186 improves over P124 on 56 of 89 Ext bills. D186 gets worse than D124 on 56 of 89. At D124, the Ext deficit to B186 still measures +.01210 [+.00463, +.01935].

### What changed on training bills?

From 829 common accepted documents with exactly equal label tokens I sampled 96 uniformly without replacement, seed 20261226 on sorted document IDs. Each model saw its own training rendering during fitting. The other rendering carries the same answer and shipment. Both are in-sample at the shipment level. The purpose is to test how much the model continues to fit the specific rendering. The table gives equal-bill mean loss and the number of bills with **every** next token ranked first under correct prefixes.

| Checkpoint | C input | D input |
|---|---:|---:|
| C124 | .01493 and 37/96 | .01725 and 23/96 |
| C186 | .01067 and 81/96 | .01325 and 52/96 |
| D124 | .01810 and 24/96 | .01580 and 25/96 |
| D186 | .01404 and 53/96 | .01119 and 79/96 |

Both improve strongly on training bills. Switching to the other rendering costs 29 perfect sequences for C186 and 26 for D186 in net counts. Many factors change together, including OCR and the organization of entries. At the same time real next-token loss rises from step 124 to 186. This is evidence against diagnosing the problem simply as insufficient optimization. It does not prove that more data, a different schedule or even later checkpoints cannot help.

On Ext, D's mean number of top-choice mistakes with correct prefixes declines from 17.04 to 16.58 even as NLL rises. For tokens made only of JSON structure outside field names and values, the count falls from 5.17 to 4.67 on Ext and 4.55 to 4.10 on Val. At step 186 C has 4.40 and 3.65. With correct prefixes, C and D at 124 and 186 rank EOS first at the true end of every real bill. The breakdown in generated answers occurs along the path to the end. See [the six specific brace cases](decode.md).

### What the loss gap contains

I traversed the compact reference using a JSON decoder, reconstructed each value's character interval, and selected intersecting tokenizer offsets. For each bill the sum over selected tokens is divided by its full answer length including EOS, then averaged. These are selected contributions to the Ext mean loss gap to B186. They measure neither F1 points nor recoverable gains. A boundary token can include adjacent punctuation.

| Values | C186 − B186 | D186 − B186 |
|---|---:|---:|
| Goods description | +.002361 | +.002143 |
| Document package amount | +.001941 | +.002143 |
| Placement amount | +.000865 | +.001414 |
| Marks | +.000902 | +.001213 |
| Gross | +.000825 | +.000543 |
| Party ID leaves | +.000507 | +.000389 |
| Net | +.000387 | +.000318 |
| All tokens | +.018535 | +.018935 |

Descriptions matter even when the previous decoder choices were correct. The magnitude alongside package quantities argues for measuring them in the same next experiment.

## Moving a total while preserving the page

I tested the prediction from the [cargo audit](cargo.md) that C and D are especially sensitive to totals occurring late. I selected Val and Ext bills with multiple containers, a single goods item and a unique OCR region containing the reference amount under the evidence gate's two numeric conventions. For package amounts I also required exactly one populated document quantity, a quantity per equipment entry and equality with the placement sum. At least one target equipment ID had to occur on the same page. The candidate region had to be separate from, and outside the original range of, the matched ID regions. Nine bills belong to both field panels (four Val and five Ext). I make no independence assumption across fields.

The package panel has 7 Val and 6 Ext cases. Gross has 8 Val and 10 Ext. Move only that region immediately before the first or just after the last matched ID on the page. I verified unchanged multisets of text and coordinates, renumbered regions, re-encoded the spatial inputs and required no clipping. The comparison changes ordering, sequence positions, local neighbors and derived movement features. It can disrupt row order. It does not change ink, text or box positions, and does not recreate a particular printed design. Numeric equality does not prove the semantic owner of the witness.

| Field and model | Original all value tokens top-ranked | Early | Late | Bills giving higher probability early | Mean NLL difference early − late, 95% interval |
|---|---:|---:|---:|---:|---:|
| Package C | 5/13 | 7 | 1 | 13/13 | −5.90 [−8.79, −3.19] |
| Package D | 4/13 | 6 | 3 | 13/13 | −3.74 [−6.00, −1.65] |
| Package B | 11/13 | 12 | 8 | 12/13 | −2.66 [−5.38, −.31] |
| Gross C | 13/18 | 12 | 3 | 17/18 | −4.86 [−6.66, −3.07] |
| Gross D | 14/18 | 13 | 2 | 18/18 | −7.33 [−9.58, −5.15] |
| Gross B | 16/18 | 16 | 8 | 15/18 | −3.40 [−5.06, −1.86] |

Here NLL is the **sum over the target value**, so its units differ from the per-token table. The comparison is early versus late. The original sometimes beats both edits. I would not reorder OCR at inference.

**Row-boundary control.** I repeated the test outside the entire band of regions whose vertical centers fall inside the first or last ID box. This moves the late insertion farther out in 10/13 package and 12/18 gross cases. The early boundary was unchanged. For C and D the early position now gets higher probability in every case for both fields. The early-minus-late mean differences are −6.31 and −4.13 for packages, −4.97 and −7.04 for gross. B also prefers early on 12/13 and 14/18. The shared directional effect means that a general sensitivity to sequence context contributes too.

**Untouched input.** Among the six naturally early package cases, C/D/B score 5/3/6 all-token hits. Among the seven naturally late cases they score 0/1/5. For gross the early cases give 9/9/9 out of nine and the late cases 4/5/7 out of nine. These compare different bills and were chosen after inspecting the broader pattern. They support an experiment on training exposure, without estimating its effect size.

**Wording control.** On the same region I also compared adding `TOTAL ` versus `NOTES ` before its text, retaining the box. D favored the first cue on 13/13 package and 15/18 gross fields. Compared with original unedited input, however, adding TOTAL helped only 6/13 and 11/18. This is a deliberately artificial contrast. Adding boilerplate to every total would create a new shortcut.

## Shortening dense terms

On the 22 Ext bills in [the page audit](realism.md), I removed the 26 high-confidence dense terms pages, reindexed surviving pages, rebuilt spatial features and kept the answers fixed. Median encoder length fell from 7,541 to 1,417.5. This includes pages that were already bounded upstream.

| Model | Original mean NLL | Shortened | Change and 95% interval | Lower loss on |
|---|---:|---:|---:|---:|
| C186 | .13632 | .13827 | +.00195 [−.00034, +.00432] | 8/22 |
| D186 | .13912 | .13992 | +.00080 [−.00166, +.00330] | 8/22 |
| B186 | .12177 | .12365 | +.00188 [−.00061, +.00439] | 7/22 |

There is no clear conditional benefit in this panel. D's count of incorrect top choices falls from 405 to 397, so the two diagnostics again need separate reporting. This intervention does not test free generation, selective removal of nonessential clauses or a training-distribution change. It gives no reason to adopt a global cap from the Option B quantiles.

The private evidence directory contains `root/detail.log`, `outcomes.log`, `paireval.log` and `bands.log` with the calculations and replay scripts. See [replay](replay.md).
