# R34v2 and current encoder inputs — matched coverage and the 200-source question

[Decision and proposed comparison](../r38-realism-and-r34v2-baseline-2026-12-26.md) · [Private replay and scope](replay.md)

## What the comparison establishes

R34v2's largest measured advantage is **where different kinds of text appear**, including how they begin and end OCR regions. The current generator already covers many of the observed region dimensions. In a fixed-size input experiment, replacing 200 of D's 1,488 inputs with existing historical template examples substantially increased the observed coverage of real text and position combinations. This is a reason to test the mechanism. It gives no estimate of the F1 gain and does not make the old labels compatible with R35.

## Inputs and identity checks

I used the R34v2 run `artifacts/kie-training/r34-r64-local-e12-spatial2d-flow-inpaint-ipf12000-v2`. Its resolved config points to 11,052 template examples, 600 historical real training bills and 6,493 Flow examples. I checked SHA-256 against each configured source file, including the 60 validation rows, then joined all 18,145 training rows to their cached Arrow inputs in shard order by document ID. All matched. No row was removed by the training target length filter.

The historical target and spatial model versions differ from today's. The actual cached **input** comparison is valid for this probe. Using the prior Phase 5 audit tokenizer and alignment configuration, I reconstructed every 80th training example in each file and all 60 validation rows. All 139 template, 8 real, 82 Flow and 60 validation examples reproduced the cached IDs, spatial roles, pages and 14-dimensional coordinates exactly at float32. All 60 R34v2 and D validation examples also agree directly across caches on those arrays and their document IDs. Every target length differs. These measurements describe the inputs before learned transformations, without equating the target schemas, spatial encoders or evaluation tasks.

I checked the current 60 validation and 89 external examples against each R34 training file. No evaluation document ID, source document ID or joined-text digest matched a training record. No declared Flow donor ID or donor record ID matched either evaluation ID set. One normalized bill number shared between Val and a template row is a one-character validation value. Literal strings differ, and just 5 of 111 distinct normalized OCR regions of at least six characters coincide. I found no duplicate evidence from that match. These checks do not exclude recurring carrier designs or near-duplicate forms.

## Matched comparison at the six-epoch checkpoint

Use 300 draws without replacement per candidate set. For the realized R34v2 mixture, take 50 draws from each of the first six 12,000-example sampler replays supplied by the separate mixture audit. For each of the other branches draw from its own file population. Match the count of pages in bins 1, 2, 3+ and equipment entries in bins 0, 1, 2+. Counts are (14,34,12), (5,27,23) and (0,14,19). The one Ext example with 3+ pages and no equipment has no counterpart in several historical branches. The main comparison therefore uses the other **148** reference bills and 148 candidates per draw.

I used the Phase 5 probe's frequency histograms over region tokens. Cover and subsequent pages occupy distinct bins. Token centers use 8 × 8 normalized cells. Logged width and height use 12 × 12 bins. Reading order summarizes binned previous-region deltas, the same-line flag and START, MID, END, SINGLE token roles. The joint text view combines token shape × position and shape × role. Token shape distinguishes empty, digits, uppercase alphabetic, other alphabetic, punctuation and remainder. Take square roots of relative frequencies and cosine-normalize each view. A reference is covered when a candidate is closer than its third-nearest other real reference. Report median percentages across draws. This measures empirical neighborhood coverage in the specified views. Repeated forms, reference composition and the number of draws all matter.

| Source | Width × height | Token centers | Joint geometry | Reading order | Joint text | Cover joint text |
|---|---:|---:|---:|---:|---:|---:|
| Historical real | 77.0 | 81.1 | 81.8 | 81.8 | 80.4 | 88.5 |
| R34 templates | 71.6 | 78.4 | 73.0 | 75.7 | 69.6 | 71.6 |
| R34 generated DiT | 75.0 | 67.6 | 70.9 | 73.6 | 54.1 | 52.0 |
| R34 FlowEdit | 73.0 | 66.9 | 70.3 | 73.6 | 54.1 | 50.0 |
| R34 inpaint | 73.6 | 66.9 | 70.3 | 74.3 | 53.4 | 53.4 |
| R34v2 realized mixture | 77.7 | 77.0 | 77.0 | 78.4 | 66.9 | 67.6 |
| C | 76.4 | 38.5 | 54.7 | 60.8 | 31.8 | 28.4 |
| D | 73.0 | 37.8 | 54.1 | 60.1 | 29.1 | 25.7 |
| R37 Option B | 62.2 | 54.7 | 60.8 | 62.2 | 43.9 | 36.5 |

The 5th–95th percentiles of realized mixture minus D are +30.4 to +45.3 points on joint text, +15.5 to +30.4 on geometry and −4.1 to +12.9 on dimensions alone. These show sampling sensitivity with the real reference fixed. Requiring each neighbor and its reference to share the same page and equipment bin changes the neighborhood radii. Within that test R34v2 vs D still gives 82.1% vs 68.9% geometry and 74.3% vs 49.3% joint text.

The median and P95 of page-one token counts illustrate a concrete deficit. Real-148 gives 1,144 and 1,856. Medians across matched draws give 1,278 and 1,936 for realized R34v2, 1,343 and 1,937 for templates, 943 and 1,322 for C, 941 and 1,372 for D, 1,103 and 1,326 for Option B. A global increase in font size or legal-page length cannot directly supply those missing arrangements of shipment text.

## What 200 sources support

The 11,052 existing template rows use 457 source IDs. Of these, 410 are also in the historical 600. The 6,493 Flow rows name 312 different source donors, all among those 457. Every entry of every `donorRecordIds` array maps to a template record, and its source agrees position by position with `donorIds` across all 6,493 rows. Generated DiT examples in this archive still use donor material.

For 300 random 200-ID subsets of each pool, count template rows whose recorded source is selected and Flow rows whose entire declared donor list is selected. These are **source-dependency counts**, without checking unrelated insertions, the training ancestry of the layout generator, current source restrictions or updated supervision.

| Draw 200 from | Median template rows | Median Flow rows | 5th–95th percentile of Flow rows |
|---|---:|---:|---:|
| Historical 600 | 3,286 | 414 | 266–631 |
| 410 historical IDs with templates | 4,832 | 1,005 | 718–1,302 |
| All 457 template IDs | 4,823 | 961 | 715–1,250 |

A separate test keeps the total pool at 1,488 examples. Randomly select 200 of the 410 mapped IDs, take 200 real historical rows or 200 template rows randomly drawn from those source IDs, and combine them with the same 1,288 random D rows. The template draw permits multiple examples from a single donor. Compare all 149 real references with no page-count matching. This is an input-support experiment only. It simulates access to existing forms. It does not regenerate them from 200 newly collected documents.

| Input population | Geometry | Reading order | Joint text | Cover joint text |
|---|---:|---:|---:|---:|
| D alone | 81.2% | 83.9% | 56.4% | 55.0% |
| D with 200 historical real rows | 97.3% | 96.6% | 89.9% | 96.6% |
| D with 200 historical template rows | 95.3% | 94.0% | 84.6% | 85.9% |
| 1,488 templates from the same donor pools | 90.6% | 89.9% | 85.6% | 94.6% |

For the D hybrid with template rows, joint text spans 81.2–87.9% over the middle 90% of draws. The geometric result demonstrates complementary support. A model could still ignore rare cases. This metric rewards at least one nearby example and does not penalize unrelated synthetic outliers or verify semantic correctness. The reference set has been inspected repeatedly. Test any candidate on separately held-out families with compatible supervision before interpreting a gain as transfer.

## Reproduction notes

Local scripts `inputs.py` and `compare.py` verify cache and replay. `source.py` and `collision.py` check identity. `branches.py` supplies coverage views and a preliminary epoch-one comparison. The table above uses `confirm.py`, seed 20261227, with the six-epoch mixture replay in `../mix/epochs.npy`. `add.py` uses seed 20261228 for the fixed-size replacement experiment. Earlier Phase 5 arrays supply C, D and Real-149. The archived Option B arrays were verified in that review. The analysis used local CPU and cached data without retraining or changing data.
