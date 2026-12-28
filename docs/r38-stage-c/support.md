# Stage C · What the cover prompts ask the model to invent

**The observed relationship between the freight grid and form size is real in these data. Sampling counts with this relationship did not consistently improve the decoder.** Preserve the fixed requests as a challenge. The alternative priors here are experiments. The packet builder, checkpoint selection, training sampler and shipping defaults are unchanged.

## Scope and evidence

I read both compiled partitions with the [official loader](../../src/document_ocr/synthesis/flow_v8/compiler.py). For each record I applied the [shared conditioning resolver and inventory thresholds](../../src/document_ocr/synthesis/flow_v8/grammar.py). K counts non-spacer compartments, including occupied regions with unknown names. Sparse is K ≤ 22, medium is 23–32 and dense is K ≥ 33. A form's K is distinct from its shipment length, number of containers, number of words and number of columns. A grid denotes a monetary freight table. A freight-payable prompt alone does not establish a grid.

The [packet builder](../../src/document_ocr/synthesis/flow_v8/packets.py) independently samples style at 74% fully ruled, 22% semi-ruled, 4% borderless, and density at 24%, 52%, 24%. A shipment with no freight target cannot request a grid. Eligible ones sample a grid with probability .48. In two frozen A/B traces the 255 Mode A requests comprise 131 grids, 124 without grid, and 51/153/51 sparse, medium and dense. Their realized rates differ from the configured probabilities. I conditioned every experiment on the realized grid decision for each shipment. All 45 Mode B requests are outside this comparison.

The designated-front files agree between B and C for this experiment. Every one of the 296 leave-one-isolation-component-out folds, the 94-page validation diagnostic, the counts in all 18 cells and the grouped role decomposition were identical. The older B cohort has 1,636 effective training cover prompts. Seventy-two of them are later pages. The [data audit](data.md) addresses that issue. For this study I fit the priors only to designated fronts.

| Population | Sparse | Medium | Dense | Sparse with grid |
|---|---:|---:|---:|---:|
| B training, all effective cover prompts with original cluster weights | 12.22% | 67.80% | 19.98% | 1.35% |
| C training, 1,564 fronts with cluster weights | 7.42% | 71.22% | 21.36% | 1.27% |
| Training fronts, page counts | 116 | 1,116 | 332 | 7 |
| Training fronts, each of 296 isolation groups equal | 8.37% | 72.02% | 19.60% | 2.36% |
| Validation fronts, page counts | 3 | 51 | 40 | 0 |
| Validation fronts, each of 54 isolation groups equal | 5.56% | 70.06% | 24.38% | 0% |
| Frozen Mode A requests | 51 | 153 | 51 | 29 |

Important details for interpreting these numbers follow.

- One training isolation component contains 902/1,564 fronts. Isolation components are connected sets retained for split protection. They do not measure market prevalence or guarantee each component has one visual family. The 90 fully ruled sparse non-grid fronts span eight components. In validation 15 semi-ruled dense non-grid fronts come from two components. Report both page and group averages.
- Seven sparse-grid fronts span seven components. Six are fully ruled, one semi-ruled. Only two have a V2 grid grant, only three have a style grant and one has both. The other controls can still be useful as input conditions. The frozen replay asked for 22 fully ruled, six semi-ruled and one borderless sparse-grid form. The semi-ruled case alone receives 2.35% of traffic here against 0.082% of weighted staged-front exposure.
- There are **zero borderless training fronts**, two proposed borderless validation fronts and eight borderless replay requests. All four B training examples under the borderless cover prompt were actually staged riders with 7, 10, 12 and 12 occupied regions. Secondary pages supply borderless examples, so this is missing joint cover support. The decoder can still attempt this combination. An apparent success here cannot establish transfer across real borderless front families.
- All three sparse validation covers have no grid. Two have K = 17, below every training front's count. Across all buckets five of 94 validation counts lie outside the empirical count support. No count-prior arm claims those counts as learned frequencies.

## Which dependence transfers across groups?

With each component contributing one unit of mass, training fronts average 27.36 fields without a grid and 30.10 with a grid. Validation gives 27.44 and 30.16. The point-biserial correlation of K and grid is .305 on training and .273 on validation. The corresponding association with semi-ruled style is −.354 and −.141. With raw page weights, mean counts become 27.18 and 31.06 in training, 30.11 and 31.98 in validation.

I decomposed the difference using each region's structural role, retaining disputed roles as occupied unknowns. Freight charges and freight totals together account algebraically for only 0.95 of the 2.74 additional fields in training and 1.08 of 2.72 in validation. Export references, booking references and declared value also occur more often under grid prompts in both cohorts. In the 601 training and 34 validation fronts with both style and grid controls V2-granted, the total difference persists at +2.50 and +2.69. These are associations among different forms. Adding a freight table to a given form has no demonstrated causal effect on the choice of those other fields.

The [support probe](../../scripts/flow_v8_prompt_support.py) predicts a distribution over density and a conditional distribution over K within that bucket. Each isolation group contributes total weight one. A grouped empirical histogram is the pooled control. The grid-specific histogram receives one additional group-equivalent from the pool. The more detailed style-and-grid histogram receives one group-equivalent from its grid parent. This smoothing strength was set to the contribution of one independent unit in the analysis, without tuning on validation. It assigns positive mass only to integers observed within that training bucket. A completely unrepresented bucket raises an error. Re-fitting uses the fitting side only, including group sizes. The full-release visual weights incorporate all training pages and are therefore compared only on external validation.

For calibration I used the multiclass Brier loss, summing squared errors over the three density probabilities, and the ranked probability loss for K, summing squared differences of the predicted and observed cumulative probabilities at every integer. This is the loss orientation of [Gneiting and Raftery's proper scores](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf). Lower is better. The count score handles a previously unseen observed K without assigning it fabricated probability. Conditional K is scored with the correct bucket supplied. Marginal K integrates over the predicted density. The last two columns measure the conditional K score under different weighting of the same validation pages.

| Prior | Training folds, density Brier | Training folds, conditional K | Training folds, marginal K | Validation K by group | Validation K by page |
|---|---:|---:|---:|---:|---:|
| Configured density, topology trial's cluster count prior | — | — | — | 1.485 | 1.519 |
| Group pooled | .439 | 1.342 | 2.537 | 1.429 | 1.509 |
| Grid | .437 | 1.273 | 2.403 | 1.388 | 1.523 |
| Grid and style | .438 | 1.284 | 2.401 | 1.487 | 1.606 |

The grid-versus-pooled change in conditional K was −.069 in training folds, with a paired group bootstrap central 95% range [−.122, −.013]. Against the cluster baseline on validation, the change was −.096 [−.226, +.026]. The comparison with raw page weighting gives a small reversal. On validation, including style after grid worsened the group-weighted score by .099 [+.015, +.192]. The bootstrap uses 5,000 resamples of entire group contributions. For overlapping leave-one-group-out fits the ranges describe heterogeneity of already fitted predictions. They do not estimate uncertainty from refitting. The 94 pages have been used for development before.

## Keeping unusual requests while respecting the shipment

I tested [iterative proportional fitting](https://proceedings.mlr.press/v38/kurras15.html) to couple grid and density. Start with the grid-specific density table. Alternately scale rows and columns to the requested grid and density marginals. Require a positive table and maximum absolute marginal error below 1e−12. The configured density and style probabilities remain unchanged in expectation. Grid stays fixed per shipment. The conditional frequencies emerge from the training contingency table. They are never hardcoded into generation.

| Prompt law at the observed grid fraction | Sparse with grid | Mean K, no grid | Mean K, grid | K–grid correlation | Effective combinations |
|---|---:|---:|---:|---:|---:|
| Independent prompts and cluster K | 12.33% | 28.19 | 28.19 | .000 | 11.05 |
| Only K conditioned on grid | 12.33% | 27.44 | 28.52 | .098 | 11.05 |
| Also couple grid and density | 7.13% | 26.09 | 29.80 | .333 | 10.66 |
| Also couple grid and style independently of density within grid | 7.13% | 26.09 | 29.80 | .333 | 10.14 |

Effective combinations are the exponential of entropy over the 18 joint cells. All 18 cells retain positive mass, including unsupported ones. Sparse-grid pressure remains higher than the training group estimate even after coupling. The coupled model would still request 34.69% sparse among non-grid covers versus 12.81% observed in training groups. The configured sparse quota creates a real trade-off. This is a way to control that trade-off, with no evidence it is the optimal deployment distribution.

## Free generation under paired random draws

The [CPU comparison](../../scripts/flow_v8_prompt_decode.py) uses the [count trial](../../scripts/flow_v8_count_trial.py) on B and its [grammar and compartment checks](../../scripts/flow_v8_count_sample.py). I froze the validation-selected count checkpoints for seeds 41–43, two attempts, request order, style, grid and nucleus draw uniforms. The first pair of alternative K laws preserves the requested density for every single case. I regenerated the reference K and LM seeds and rejected stream drift. The final variant also changes the assignment of density, using a randomized quantile within the original density category and the fitted conditional CDF. It is a different panel. It realizes 65/129/61 sparse/medium/dense and 20 sparse grids, versus 51/153/51 and 29. Never count that reassignment as repairing a failed request.

Here validity means the topology passed syntax, generation policy and cover compartment checks. Matched additionally requires that the emitted field count belongs to the requested density. Two draws means at least one valid match, an availability measure. It does not imply the production selector would deliver the match. The 765 observations per arm repeat 255 requests with three training seeds. No placement, typography or OCR score is implied.

| Law | Valid first | Valid and matched first, seeds 41 / 42 / 43 | Total | Valid and exact K | Valid and matched within two | Distinct valid bodies summed over seeds |
|---|---:|---|---:|---:|---:|---:|
| Cluster K given density | 587 | 167 / 189 / 207 | 563 | 474 | 708 | 586 |
| Equal-group K given density | 581 | 168 / 181 / 202 | 551 | 464 | 694 | 577 |
| Equal-group K given grid and density | 577 | 177 / 191 / 187 | 555 | 480 | 698 | 575 |
| Also reassign density by grid | 570 | 169 / 185 / 188 | 542 | 469 | 700 | 566 |

With the original requests, the grid-specific K law improved sparse-grid joint success from 45 to 53 of 87. The five other grid-by-density cells all lost successes. Seed 43 gained 15 matched requests and lost 35. Across the three seeds 69 wins and 77 losses gave an eight-request net decline. This is the reason to keep the original trials and fixed challenge intact. Changing request frequencies can easily favor different failure modes.

The count distribution is informative about form structure. A better fit to that distribution did not establish reliable improvements to valid topology yield. The next question is whether ownership obligations can be represented independently of exact inventory size. The [hidden-role probe](latent.md) tests that question.

## Reproduction and resource costs

The [aggregate file](support.json) includes the data hashes, all cells, input-control grants and paired counts. The original Mode A requests come from the frozen A/B traces. The alternative laws use the B count-model checkpoints. With the repository root and source directory on the training environment's import path, use fresh destinations.

```bash
ab="$HOME/.local/share/documentparsing/checkpoints/r38-ab-20261227"
stage="$HOME/.local/share/documentparsing/checkpoints/r38-stage-c"
for release in b c
do
  python scripts/flow_v8_prompt_support.py \
    --dataset "artifacts/flow_v8/dataset_r38_stage_${release}" \
    --traces "$ab"/{replay,shipped2}/disposition_trace.jsonl \
    --out "prompt-${release}.json"
done
python scripts/flow_v8_prompt_decode.py \
  --dataset artifacts/flow_v8/dataset_r38_stage_b \
  --traces "$ab"/{replay,shipped2}/disposition_trace.jsonl \
  --weights "$stage"/topology/count-{41,42,43}.pt \
  --out prompt-decode
```

The two support analyses took 9.49 and 11.13 seconds with peak process RSS 817,916 and 816,928 KiB. Four paired laws, three seeds and 6,120 topology draws took 339.62 seconds with peak RSS 1,112,288 KiB on one CPU thread under shared load. End-to-end panel times summed across seeds were 80.65, 89.63, 83.81 and 77.18 seconds respectively. Changing K changes the generated sequence lengths. These times do not establish a performance difference. A separate three-law run reproduced all 4,590 corresponding records byte for byte. The [regression tests](../../tests/test_flow_v8_prompt_support.py) cover group influence, leakage rejection, unseen counts, exact margins, unchanged controls, stream drift and failure accounting. No runtime path or existing dataset was modified.

The CPU reference reproduced 1,529 of 1,530 GPU reference token sequences. For `fv8_990001_00122` under seed 43 the first CPU draw diverged within the role sequence. Both devices produced valid dense covers with exactly 37 fields. Rerunning on the CPU with the last batch padded by two further real panel requests to the GPU batch size of 128 retained this discrepancy. Cross-device token equality is therefore unproved. Every arm in the table used the same CPU backend.
