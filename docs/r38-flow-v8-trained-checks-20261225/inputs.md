# What actually reaches the extractor

[Back to the trained V8 review](../r38-flow-v8-trained-system-review-2026-12-25.md). [Replay materials](replay.md).

## Data and integrity

The compared runs live under `artifacts/kie-training/`. I used `flow-v8-stage3-prescale-gate-1488-fg0`, `r37-option-b-v51-gate-1488-50lc-50b-fg0` and `r37-v2-prescale-gate-1500-50lc-50b-fg0`. The latter two contain 1,488 training rows each despite the name of the v2 job. I checked the actual train hashes in resolved-config.json, the V8 validation and test hashes, the four Arrow shards per cache split and the ordered match of every document ID.

With the offline tokenizer in the R37 v3+ step-130 checkpoint, the current spatial configuration, `pages_from_record` and `align_paddle_pages_to_tokens`, I obtained exact array equality for token IDs, page IDs, token roles and 14 FP32 spatial inputs on **1,488/1,488 V8 train, 60/60 validation and 89/89 extension**. No document truncation or page clipping on this replay. For both R37 training sets I used all cached inputs and replayed every hundredth row, 15/15 each. I also checked every R37 v2 extension input separately because its original target file differs. The tokenizer checkpoint supplied vocabulary and segmentation only. No hidden-state test was run.

## How distinct is the filled OCR?

I reproduced `scratch/audit_flow_v8_capabilities.py` with `direct_layout/realism_audit.py` and `flow_v8/evaluate.py`. AUC measures how reliably the fitted diagnostic ranks a synthetic example apart from a real one on held-out folds. Half is chance. A high score can reflect useful task differences or harmless differences. It gives no estimated extraction accuracy.

The initial pass used the 149 real cases, five synthetic subsets of 149 per pipeline without replacement within a subset, seed 20261225 and unpaired five-fold logistic evaluation with seeds 100–104. These values reproduce the capability report to the displayed precision. Its 26 inputs include two features derived using the extraction targets. Its 17 spatial measurements avoid target text.

| Comparison | R37 v2 | R37 Option B | V8 |
|---|---:|---:|---:|
| Original 26 statistics | .8643 | .8042 | .9830 |
| Original 17 spatial statistics | .8515 | .8024 | .9394 |
| Matched, all pages, 17 spatial | .8456 | .7999 | .9352 |
| Matched, **first page only**, 17 spatial | .8797 | .8676 | **.9862** |
| Cover width and height only, four statistics | .6494 | .6673 | **.9714** |
| Cover transitions only, six statistics | .6444 | .6314 | .8904 |
| Cover count, horizontal bins and outer extents only | .8072 | .7873 | .7502 |
| One-page bills with exactly one target container, spatial | .8381 | .7976 | .9771 |

The matched runs draw 20 subsets per method with exactly the same number per stratum as real. Strata cross 1, 2, 3+ pages with 0, 1, 2+ labeled containers. Real cell counts are 14/34/12, 5/27/23 and 1/14/19. I reset seed 20261225 per method, used fold seeds 100–119, and computed the mean pooled out-of-fold AUC. The single-cell check uses all 34 real members against 34 synthetic members each draw. Small cells, repeated real cases and groups of related forms limit precision. The methods have no shared shipment pairing. The cover-only comparison recalculates features from the first page, retaining constant page count. The 5th–95th percentiles over 20 draws for the 17-feature cover test were .859–.892, .846–.889 and .982–.990. These describe resampling variability on fixed corpora.

The size quartet uses within-page medians of width and height, 90th percentile width and **P90 minus P10 of height**. The code names the last quantity `box_h_iqr`. A conventional IQR would be P75 minus P25. The six transition measures are same line, partial vertical overlap, mean matched-row center difference and mean absolute change in left x, top y and height across consecutive OCR regions. On V8, the median height alone gave .9055, height and spread .9610, widths .8123, and the first three transition features .8863. On Option B they gave .4794, .5602, .6423 and .5510. The groups overlap in the information they carry. Do not sum them as attribution shares.

![Distributions of OCR region height on real and synthetic covers](cover-height.svg)

These are boxes from the actual OCR. The chart takes one median and one P90−P10 range per cover, then computes the displayed quantiles across bills. Only 42 V8 covers reach the real median of the first statistic and 15 reach the second, versus 885 and 508 for Option B. A change to geometry in the serialized input could improve these statistics while breaking physical provenance. The source of any remedy should be the printed page and OCR path.

| Cover feature, mean across documents | Real | R37 Option B | V8 |
|---|---:|---:|---:|
| Regions | 111.44 | 107.76 | 93.14 |
| Median height as percent of page height | .933 | .949 | .735 |
| P90 minus P10 height in percent | .390 | .371 | .234 |
| P90 width in percent of page width | 38.26 | 33.80 | 29.19 |
| Partial vertical overlap rate | .1516 | .1513 | .0689 |
| Same line rate | .4333 | .4130 | .3739 |
| Row center difference in percent of height | .348 | .360 | .174 |

Both modes exhibit the height pattern. Mode A averages .739%, Mode B .732%. The range by capture method includes .694% digital, .747% scan and .843% noisy scan or fax. Geometry, rendering settings, text, simulated acquisition and OCR interact. The comparison cannot assign a causal share to any component.

Matching content reduces one confound. For each cover I grouped standalone OCR regions by uppercased alphanumerics, took the median height per group and then the median across contributing covers. The ten-caption pool includes bill of lading, shipper, consignee, notify party, receipt, loading, discharge, delivery, gross weight and measurement. Party matches use entire isolated target names of at least six alphanumerics for shipper, consignee or delivery agent. The bill-number test also requires six. Different segmentation affects eligibility.

| Percent of cover height (contributing covers) | Real | Option B | V8 |
|---|---:|---:|---:|
| Ten-caption pool | .899 (146) | .908 (1,470) | .693 (1,484) |
| PORT OF LOADING alone | .899 (128) | .912 (1,141) | .701 (741) |
| CONSIGNEE alone | .984 (65) | .886 (839) | .722 (740) |
| Bill number value | .955 (124) | 1.071 (1,274) | .782 (979) |
| Party name value | .914 (144) | .980 (1,400) | .759 (1,474) |

The static headings and variable entries both contribute. The real and synthetic title and value mix still differs. A global font multiplier would miss the spread, reading order, local capacity and evidence issues.

The 174-dimensional fingerprint previously cited as a macro-layout win actually describes **cover OCR region centers and starting positions**. With 1,488 candidates for each method, I counted how many real cases have at least one match at a given cosine.

| Minimum cosine | .650 | .675 | .700 | .725 | .750 | .775 | Median best match |
|---|---:|---:|---:|---:|---:|---:|---:|
| R37 v2 | 72 | 43 | 18 | 5 | 0 | 0 | .6484 |
| Option B | 87 | 50 | 26 | 9 | 3 | 2 | .6571 |
| V8 | 63 | 38 | 20 | 11 | 4 | 3 | .6335 |

The 4/149 observation is correct. The ordering changes with the cutoff. The one-case lead at .75 cannot support a broad coverage claim.

## Token and geometry neighborhoods

I repeated the [19 December protocol](../r37-model-input-realism-2026-12-19.md) with a new draw sequence and the additional candidates. Seed 20261219. From the 600 historical real training bills I drew two disjoint sets of 108. I drew 108 each from current real validation plus extension, 624 R34 template, 624 R34 Flow/inpaint and all three sets of 1,488. Stratum counts in the same order are 9/12/12, 3/18/23 and 0/12/19. The two R34 subsamples were taken without replacement from 11,052 and 6,493 rows. These older synthetic sets can share donor designs with the historical real bills. They are context for interpreting the test, with no clean independence claim.

For each historical reference, a candidate covers it if one candidate lands strictly closer than its third nearest other real reference. Use the median percentage covered across 300 draws. I used unit-normalized square-root histograms and cosine, equivalent to Euclidean rank for these vectors. Only tokens with OCR region roles 3–6 contribute. Token IDs use the full 262,144 vocabulary. Geometry combines an 8 × 8 grid of interpolated centers with a 12 × 12 grid of normalized log width and height, equally weighted. Reading order combines previous-region x/y steps and same-line status with boundary roles. Shape and position crosses six token classes with both centers and roles. Page one and remaining sheets use separate bins. The cover test re-normalizes page one alone. The older report includes the exact cuts. Minor differences from earlier draws are expected.

| Candidate | Token IDs | Geometry | Reading order | Shape and position | Cover geometry | Cover order | Cover shape and position |
|---|---:|---:|---:|---:|---:|---:|---:|
| Historical disjoint real | 88.9 | 88.9 | 88.9 | 88.9 | 88.9 | 88.9 | 88.9 |
| Real validation and extension | 79.6 | 79.6 | 79.6 | 78.7 | 84.3 | 83.3 | 81.5 |
| R34 templates | 56.5 | 79.6 | 84.3 | 74.1 | 75.9 | 82.4 | 64.8 |
| R34 Flow/inpaint | 36.1 | 59.3 | 68.5 | 46.3 | 55.6 | 67.6 | 40.7 |
| R37 v2 | 9.3 | 44.4 | 45.4 | 38.0 | 38.0 | 56.5 | 28.7 |
| R37 Option B | 8.3 | 43.5 | 47.2 | 37.0 | 37.0 | 55.6 | 26.9 |
| **V8** | **3.7** | **12.0** | **40.7** | **12.0** | **10.2** | **35.2** | **9.3** |

For geometry the paired V8 minus Option B difference had 5th/median/95th percentiles −39.8/−31.5/−23.1 percentage points. For reading order the spread was −14.8/−6.5/+1.9. For shape and position it was −31.5/−25.0/−16.7. On covers alone, reading order also clearly separated, −29.6/−20.8/−9.3. Unstratified median geometry coverage was 12.0% versus 40.7%. With neighborhood order one or five the balanced geometry result was 3.7% or 17.6% for V8 against 17.6% or 57.4% for Option B.

Taking the 149 current real evaluation cases as their own reference pool and using **all** 1,488 candidates at once gives a different scale. The geometry counts are 120, 123 and 44 for R37 v2, Option B and V8. The shape and position counts are 95, 99 and 46. Absolute coverage depends on the view, available sample size and reference family concentration.

### Which spatial signals are missing?

Recompute each neighborhood from one view at a time. For one-dimensional comparisons marginalize the other dimension and then renormalize. The thresholds change for each view. These percentages do not sum.

| First page alone | Real evaluation | R37 v2 | R37 Option B | V8 |
|---|---:|---:|---:|---:|
| Joint x and y | 81.0 | 29.6 | 28.7 | **9.3** |
| Horizontal alone | 80.6 | 46.3 | 43.5 | 24.1 |
| Vertical alone | 85.2 | 42.6 | 38.9 | 46.3 |
| Joint width and height | 85.2 | 48.1 | 45.4 | 23.1 |
| Width alone | 84.3 | 35.2 | 30.6 | 35.2 |
| Height alone | 87.0 | 75.9 | 76.9 | **31.5** |
| Region transitions | 83.3 | 59.3 | 57.4 | 38.0 |
| Boundary role alone | 88.9 | 56.5 | 55.6 | 59.3 |

Height, horizontal distribution, joint location and transitions are much more informative than blanket claims of poor position or segmentation. Width-only coverage and vertical-only coverage can improve while the joint occupancy worsens. The four-feature AUC uses quantiles of unweighted OCR boxes. This neighborhood measurement weights what actual tokens experience. An improvement on one need not produce the same change in the other.

## Sequence load

| Population | Real | Option B | V8 |
|---|---:|---:|---:|
| Median input tokens, all | 1,604 | 1,648 | 1,083 |
| Median label tokens | 731 | 733 | 736.5 |
| Maximum input tokens | 16,203 | 11,521 | 3,453 |
| Inputs no longer than the target | 0/149 | 5/1,488 | 217/1,488 |
| Median input, one page and one container | 1,021.5 | 1,107 | 886 |
| Median input, two pages and one container | 1,765 | 1,953 | 1,869 |
| Median input, two pages and 2+ containers | 1,813 | 1,734 | 1,324.5 |
| Median input, 6+ containers | 2,334 | 1,855.5 | 1,372 |
| Median target, 6+ containers | 1,350.5 | 1,315 | 1,371 |

Full input lengths include serializer overhead. Label length counts the compact JSON structure as well as facts. In the 6+ subset the counts are 22/234/262 documents, with median 10/10/11 containers. The two-page, one-container case is a useful exception to the overall direction. Longer text could come from legal conditions or repeated material with little task value. Simply adding text would be an inadequate remedy. The two most important follow-ups are the position of correct evidence relative to competitors and the relationship between the cover summary and a later schedule.

These tests use real labels for strata, selected value matches and scoring only. The validation and extension data have been inspected repeatedly for development. They cannot provide an untouched deployment estimate, particularly for UAE traffic.
