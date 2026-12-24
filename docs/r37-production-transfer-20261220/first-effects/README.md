# First-page effects in the R37 production probe

**The strongest planning target is the interaction of form, clause placement and shipment demand.** Two large groups of recurring first pages have very different reading patterns. All three ordinary batches missed both groups at the strict third-neighbor threshold. A learned planner could jointly select a coherent authored form, caption style, upper and lower terms, cargo allocation and continuation function. Preserve distinct compact designs. Measure line fit, ownership and chronology before accepting a plan. The experiments below do not establish that this would improve extraction.

[Aggregate first-page maps](occupancy.svg) show non-uppercase alphabetic token shares on a common scale. They contain no document excerpts.

## Matched comparison

Use only the 600 pinned R34 training bills and 336 ordinary bills per batch. The three synthetic batches align on all 336 seeds, page counts and equipment counts. Split each draw into disjoint reference and comparison samples from R34 train. Draw matching ordinary samples without replacement using the same seeds across arms. Match the exact total page count and equipment bands 0, 1, 2+. Search across the equipment bands within each exact page count. This is a more restrictive comparison than an audit pooling the page counts. There are 200 draws with seed 20261220. Each draw uses 81, 104, 54 and 8 bills per arm for lengths 1 through 4. No five-page reference exists. Treat four-page estimates as exploratory.

| Pages | Train coverage | Control | Candidate | Next | Train nearest d² | Next nearest d² |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 88.5% | 34.2% | 33.2% | 34.4% | 0.982 | 1.313 |
| 2 | 88.0% | 21.8% | 21.0% | 21.4% | 0.704 | 1.322 |
| 3 | 87.6% | 9.4% | 9.8% | 9.9% | 0.580 | 1.296 |
| Matched, including 4 | 88.2% | 23.2% | 22.6% | 23.2% | 0.764 | 1.315 |

The nearest generated distance changes little with the number of pages. The train-to-train distances and reference radii tighten on longer documents. Coverage uses a strict open radius to the third nearest other reference. Precision here means the fraction of generated bills inside at least one such radius. Values are means of matched draws. Reuse across draws precludes interpreting draw quantiles as independent confidence intervals.

The first-page joint histogram is checked against the pinned audit for every bill. It crosses interpolated 8×8 centers, the 98 reading transitions, six vocabulary shapes and four region roles. Its square-root frequencies give additive squared Euclidean distances. Holding each query's two full-view neighbors fixed, average the incremental excess over all orders of adding the five axes, using all 31 nonempty projections. Next's excess of 0.5508 splits into vertical position 35.9%, motion 24.5%, horizontal position 20.1%, vocabulary shape 15.2% and boundary role 4.4%. This is a descriptive Shapley allocation of distance, sensitive to binning and interactions. It cannot identify percentages of a model error. A separate exact coordinate decomposition assigns 28.7% to the bottom quarter, of which 12.6 percentage points come from non-uppercase alphabetic tokens. The gap spans the page.

In matched training versus Next, mean per-bill median region height is 0.94% versus 0.94% of page height. Vertical stacks account for 33.6% versus 34.2% of tokens. Mean 90th-percentile region width is 40.7% versus 34.5% of page width. Region-token count averages 1,219 versus 995. Non-uppercase alphabetic tokens in the bottom quarter average 16.6% versus 9.1% of all first-page region tokens. Blanket text scaling or an order change would leave the missing content and placements unresolved.

## Recurring form language and independent geometry

Build sets of contiguous five-word sequences from uppercase ASCII alphabetic runs on the first page. Link pairs at Jaccard ≥0.25 and take connected components within an exact page count. Overlap is a language proxy. Shared shipments or wording can create edges, and chains can join dissimilar endpoints. No finding here establishes source identity, a carrier or form revision, memorization, leakage, performance on new carriers, or an improvement in model accuracy.

| First page | Bills | Region tokens | Prose proxy characters | Upper-page prose | Lower-quarter non-uppercase alpha | Width p90 |
|---|---:|---:|---:|---:|---:|---:|
| Largest two-page group | 77 | 1,253 | 2,293 | 16.0% | 18.0% | 45.3% |
| Two-page Next | 137 | 1,004 | 1,076 | 4.9% | 8.6% | 34.2% |
| Largest three-page group | 63 | 1,605 | 2,643 | 2.4% | 29.8% | 45.3% |
| Three-page Next | 60 | 986 | 1,105 | 4.1% | 9.3% | 34.6% |

These rows use the full populations with one vote per bill. The prose proxy uses regions with ≥45 characters, a lowercase ASCII letter and a bill-related word from the 19 December study. Upper means y below 0.375. Both token shares use all region tokens. Non-uppercase alphabetic includes lowercase and title case. Prose support can also vary with OCR segmentation.

At Jaccard thresholds 0.125, 0.25, 0.375 and 0.5 the largest three-page component contains 63, 63, 62 and 54 of 117 training bills. The largest two-page component contains 92, 77, 39 and 34 of 275. The latter is more sensitive to linkage. Across matched queries the groups at 0.25 account for 54.0% of three-page and 27.9% of two-page bills. Next covers zero of each group's queries and 21.5% and 29.6% respectively of the rest.

A separate split learns the dominant group on just one train half and checks direct links from the other. The 24-bill three-page fit group has 10th–90th percentile ranges of 1,535–1,724 tokens, 2,583–2,818 cue-prose characters and 23.9–33.6% lower-quarter non-uppercase alpha. Of 39 directly linked bills on the other half, 23, 30 and 33 fall in those respective bands. None of the 60 Next bills meets even one of them. The 34-bill two-page fit group links to 42 examples on the other half. 37 of those 42 meet its prose range versus 2 of 137 in Next. Treat these as diagnostic ranges. They should never become hard production quotas.

For independent confirmation, compare pairs matched on page and equipment bands, using first exact standalone caption hits common to each pair. Training pairs at Jaccard ≥0.25 with shared captions (2,116) have mean absolute vertical displacement of 0.91% of page height. Same-template Jinja pairs with shared captions in Next (102) have 5.63%. Their width differences are 0.34% and 1.44% of page width. This is a selected sample. Labels merged with values are excluded. The tests use different definitions of recurring forms on the two sides.

## How much remains outside the recurring group?

For each query exclude its entire lexical component from the disjoint train neighbor pool. Keep the original radius in the first test. The negative control removes the same number of random peers for that query.

| Pages | Train | Random exclusions | Group exclusion | Historical 174-D fingerprint hits | Hits after exclusion |
|---|---:|---:|---:|---:|---:|
| 1 | 88.5% | 88.3% | 73.3% | 31.5% | 4.9% |
| 2 | 88.0% | 85.8% | 48.0% | 67.1% | 23.6% |
| 3 | 87.6% | 77.2% | 28.7% | 78.2% | 14.0% |

The final columns repeat the geometry-only fingerprint threshold of 0.75 from the earlier desk audit, on train-to-train comparisons only. Those hits concentrate in recurring language groups. Removing lexical components also removes many geometric near matches. No carrier labels were inferred. This is consistent with the distinction between geometric exposure and genuine carrier identity in the [18 December audit](../../../docs/r37-independent-audit-2026-12-18.md#22-broken-carrier-and-detail-tables).

For a second test exclude the same component from the reference radius calculation too. Subsample each ordinary pool at random to the remaining per-query comparison count. Other-group train coverage is 88.2%, 87.8%, 88.9% versus Next at 43.9%, 36.6%, 59.7%. Changing the radius changes the question. These numbers indicate substantial remaining mismatch even with the recurrence advantage removed. Varying the proxy threshold changes the magnitude. All exclusion variants and controls appear in `first.json`.

## Physical interventions

The Jinja engine adds per-draw vertical rhythm rules and constrains legal copy before seeing the measured browser layout. In Next, 236/313 Jinja covers had a rhythm override, 131 had a shortened nominal sheet wrapper and 128 had a lower clause. In memory, reset the rhythm override to the template's own CSS or insert two or four whole, already authored terms in a full-width stack or parallel columns before the direct section containing the signature. The controls keep copies identical within each length comparison. These fixed texts are a capacity experiment. Production clauses require semantic selection, consistency with the bill, and variation. No generated training HTML was changed.

All 313 Jinja covers were measured with Chromium print media and the production fit code. There were 300 covers with a separate eligible signature section. One cover clipped vertically in each four-term arm. All other arms fit. The common comparison set has 299 plans. The baseline uses 10 zoom reductions, the two-term parallel arm 25 and the four-term parallel arm with template spacing 37. Resetting rhythm alone reduces mean absolute signature-section y differences from 8.49% to 3.31% on the 102 same-template, count-matched pairs. Coverage falls on each of the first three lengths under this reset alone.

| DOM arm | 1-page coverage | 2-page coverage | 3-page coverage | 3-page precision | 3-page d² | Largest 3-page group d² |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged | 40.4% | 20.5% | 11.4% | 42.7% | 1.312 | 1.271 |
| Template spacing only | 35.4% | 19.2% | 10.7% | 30.6% | 1.291 | 1.224 |
| Two terms stacked | 37.9% | 21.8% | 10.9% | 43.8% | 1.299 | 1.242 |
| Two terms parallel | 36.5% | 20.7% | 12.9% | 45.7% | 1.249 | 1.148 |
| Two parallel with template spacing | 32.9% | 20.2% | 12.3% | 38.1% | 1.237 | 1.131 |
| Four parallel | 31.0% | 19.5% | 12.7% | 46.0% | 1.221 | 1.095 |
| Four parallel with template spacing | 28.0% | 18.7% | 12.1% | 43.8% | 1.213 | 1.086 |
| Four stacked with template spacing | 37.0% | 24.1% | 14.2% | 44.2% | 1.242 | 1.137 |

These are simulated line features from Chromium ranges measured against training OCR. Their pairwise joint distances at baseline have Spearman correlations of 0.961, 0.946 and 0.942 with actual Next OCR for 1, 2 and 3 pages. Absolute bias remains, especially on one-page coverage (40.4% simulated versus 34.3% OCR) and region heights. The three-page four-term parallel arm with template spacing reaches 1,278 tokens, 2,300 prose characters and 19.3% lower-quarter non-uppercase alpha. It still reaches only 0.02% coverage of the dominant three-page group. The largest three-page group's best coverage among arms is 1.42%. The two-page group stays at zero in all arms. The intervention confirms that placement and composition can move distance. A universal clause addition has poor support as a fix.

### Production implication

1. Prioritize a planner that jointly predicts **where** to reserve one or two terms areas, their physical line capacities and the resulting cargo break. The three-page pattern calls for substantial lower-sheet mixed-case capacity and a distinct header/route arrangement. The two-page pattern has a broad right-hand text track both above the route and near the footer. Select the form together with document type, shipment content, required fields and continuation need. Page count alone cannot identify the form.
2. Keep stable family-level caption widths and section proportions across repeated examples. Permit explicit variation where content requires it and use measured fit as a constraint. Preserve authorized labels, grouping and owner evidence. Avoid treating the measured bands, words or one source layout as generation targets.
3. Validate a future change by replaying the same shipment seeds through authoritative print and fresh OCR. Compare matched precision alongside coverage on both the repeated and remaining groups. A gain confined to recurring first pages cannot establish extraction transfer. A real generalization test needs an independent carrier and form-revision inventory, a disjoint split including unknowns and downstream supervised measurements.

## Reproduction and limits

From the repository root use the local training environment and the same production Chromium setup. No GPU, external services, reserved generator examples or evaluation files were used. The pinned training configuration and R34 train digest are checked. Batch digests are recorded. The Python scripts use temporary local directories for intermediate numbers and leave only aggregate outputs. These commands refresh the metrics and visualization.

```bash
export PATH="$HOME/.local/share/venvs/documentparsing-train/bin:$PATH"
export PYTHONPATH=.:src:scripts PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
work=artifacts/r37-production-20261220/first-effects
python "$work/probe.py"
python "$work/maps.py"
python "$work/print_probe.py"
```

- `first.json` contains population hashes, matched support, joint and projected metrics, recurrence controls, anchor geometry, group diagnostics and aggregate occupancy grids. Support rows give training availability, paired production availability and bills drawn in the 0, 1, 2+ equipment bands.
- `print.json` contains all eight arms, fit violations, joint and projected estimates and DOM calibration. Each simulated arm uses 78, 101, 49 and 8 bills per draw for 1–4 pages respectively. The 13 single-root forms lack an independent insertion point.
- Summary vectors contain mean, 10th percentile, median and 90th percentile. Profiles summarize bills with sampling-frequency weights. Nearest metrics and Shapley values summarize draws. Locations sum signed coordinate excesses in d² units. Vocabulary order is space, digit, uppercase, other alphabetic, punctuation, mixed. Motion groups are downward stack, long right jump, other shared line, left reset and remainder. The following definitions match the 19 December diagnostic. A stack is a new line with |Δx| ≤ 0.005 and 0.005 < Δy ≤ 0.05. A jump shares a line and has Δx > 0.25 and |Δy| ≤ 0.005. Transition shares count all region tokens. The pinned discrete motion bins are retained for the additive location breakdown.
- Final local runs took 41.55 seconds with 1,221,388 KiB peak RSS for the train probe and 71.54 seconds with 1,780,232 KiB peak RSS for the Chromium probe. The resource figures come from GNU time. Rerunning the numerical extraction reproduced the profile, neighbors, recurrence and stability exactly. A second Chromium sequence agreed on aggregate coverage to the reported precision. The maximum absolute difference in mean joint d² was 0.000004.
