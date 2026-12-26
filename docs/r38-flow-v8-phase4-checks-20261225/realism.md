# Phase 4 spatial audit and model-input coverage

[Back to the independent review](../r38-flow-v8-phase4-independent-review-2026-12-25.md) · [Local replay guide](replay.md)

## What improved

Phase 4 substantially recovered OCR region dimensions. A persistent weakness is **how text types and positions combine**, particularly at region starts and ends. In a separate comparison restricted to single-page real bills, the median amount of OCR on the cover is already close. Its vertical distribution differs. For multipage bills the cover itself is sparse and subsequent pages leave relatively little token mass near the bottom. These are separate phenomena. Global increases to cover density or changes to point size could easily overshoot one group.

## Replay and provenance

- `view.py` replayed the source files named by the Phase 4 training config against all four Arrow shards per split. Every file passed its configured SHA-256. Document IDs and order matched. Rebuilding via `pages_from_record` and `align_paddle_pages_to_tokens` reproduced every token ID, page, spatial role and 14-D feature vector for 1,488 training, 60 validation and 89 external examples. There were zero page clips. The tokenizer and spatial configuration from the earlier audit were retained to test comparability. All 149 real summary rows were also exactly equal to the prior archived arrays.
- `features.py` re-extracted the audit vector with `src/document_ocr/synthesis/direct_layout/realism_audit.py`. Cover vectors use page 0, with the original target. The maximum absolute differences from the archived real, original V8, R37 v2 and Option B 26-D vectors and 174-D fingerprints were all zero.
- For the prior input views, the source is the local checkpoint `r38-flow-v8-phase2-review-20261225`, files `root/{hist,real,v2,opt,v8}.npz` and `later/a.npz`. They represent 600 historical real training records, 149 current evaluation records, 1,488 documents per prior full synthetic arm and 157 accepted examples from the Phase 2b Arm A pilot. The synthetic sources are the training sets of `flow-v8-stage3-prescale-gate-1488-fg0`, `flow-v8-phase4-prescale-gate-1488-fg0`, `r37-option-b-v51-gate-1488-50lc-50b-fg0` and `r37-v2-prescale-gate-1500-50lc-50b-fg0` under `artifacts/kie-training`. The two R37 runs each contribute 1,488 rows despite the v2 directory name.
- A final independent pass in `verify_sources.py` checked training file hashes, IDs and array equality against all archived and current full synthetic cohorts. It also recomputed the 157 Phase 2b and 600 historical input views directly from their source records. All full and cover histogram rows and page/equipment bin assignments agreed.
- These are summaries of actual encoder inputs. They omit exact lexical identities, hidden states and field meanings. The diagnostics below estimate empirical similarity, with no causal interpretation for downstream F1.

## Reproducing the reported AUC and testing its stability

The source is `scratch/diagnose_phase4_deep_cpu.py` in the same project notes directory as `flow_v8_phase4_kie_report.md`. Its `_cv_auc` samples **149 synthetic rows per seed** without replacement against a fixed Real-149. It standardizes on each train fold and uses logistic regression, stratified 5-fold splits, and pooled out-of-fold AUC. The report averages seeds 42–44 and uses just seed 42 for individual features. The original V8 value .9739 cited as 26-D is the **17-D** entry of `flow_v8_phase1_phase2_report.md` lines 70–72. That earlier comparison listed .9812 for the 26-D version. The table reruns all arms with the Phase 4 code.

| View | Original V8, 3 seeds | Phase 4, 3 seeds | Option B, 3 seeds | Phase 4, 30 seeds | Option B, 30 seeds | Phase 4 lower, of 30 |
|---|---:|---:|---:|---:|---:|---:|
| Full 26-D | .9868 | .8415 | .8068 | .8452 | .8114 | 3 |
| Cover 26-D | .9934 | .9065 | .8857 | .9060 | .8814 | 1 |
| Full 4-D | .9330 | .5761 | .5902 | .5891 | .5936 | 16 |
| Cover 4-D | .9733 | .6349 | .6800 | .6419 | .6772 | 28 |
| Cover x1 bins | .6514 | .6256 | .7827 | .6179 | .7718 | 30 |

Seeds 42–71 are a draw and split sensitivity check on fixed corpora. The middle 90% of the full 4-D differences spans −.0599 to +.0486. The cover x1 bin result at seed 42 reproduces .6137 vs .7843. The implementation counts occupied rounded left-edge bins across the page, including prose, with `round(40*x1)`. That count cannot establish correct table columns or diversity across different layouts.

The 26 features mix geometry, OCR characters and target substring matches. `non_ascii_frac` is the share of **cover regions** containing at least one non-ASCII character, including when scoring a full bill. Phase 4 has median zero, yet 223/1,488 covers contain such a region, compared with 86/149 real and 731/1,488 Option B. The mean per-cover shares are 0.208%, 1.555% and 1.244%, respectively. Removing only this feature and refitting reverses the relative 30-seed ordering on full documents (.7955 vs .8135) and covers (.8726 vs .8850). Removing only the two target-based features leaves the full gap (.8468 vs .8150). Keeping 21 count and geometry features, omitting columns 13, 14, 15, 24 and 25 zero-based, yields full .7888 vs .8176 and cover .8385 vs .8750. This sensitivity makes the score unsuitable as a standalone quality gate. Adding arbitrary symbols could improve it without teaching extraction.

## Matched coverage

`matched.py` uses the prior audit's square-root frequency histograms over OCR region tokens only, with cover and subsequent pages in distinct bins. Coordinates use an 8 × 8 grid of normalized token centers. Width and height use 12 × 12 bins in the logged dimensions. Local movement uses seven bins per axis with boundaries ±.005, ±.05 and ±.25, crossed with the previous-line indicator. Boundary roles are START, MID, END, SINGLE. After removing the leading tokenizer marker and surrounding whitespace, token shapes distinguish empty, digit, uppercase alphabetic, other alphabetic, punctuation and remainder. Joint views concatenate equal-weight histograms before cosine normalization.

For each real reference, the threshold is cosine similarity to its third nearest *other* reference. Coverage counts a hit when at least one candidate is strictly closer. In 300 repeated independent draws per arm, seed 20261225, sample without replacement to match the fixed pooled Real-149. Counts by page bins 1, 2, 3+ and nested container bins 0, 1, 2+ are (14,34,12), (5,27,23), (1,14,19). Matching controls the composition of the candidate set. It does not force each nearest candidate to share the reference's stratum. Values are median coverage percentages, higher means more real neighborhoods reached. The last column gives 5th to 95th percentiles of draw differences in points, with the same real set throughout.

| Full input | Original V8 | Phase 4 | Option B | R37 v2 | Phase 4 minus Option B |
|---|---:|---:|---:|---:|---:|
| Width × height | 28.2 | 69.8 | 61.7 | 59.7 | 0.0 to +15.4 |
| 2-D centers | 14.1 | 36.6 | 55.7 | 54.4 | −26.8 to −10.7 |
| Geometry together | 12.8 | 47.7 | 61.1 | 59.7 | −21.5 to −4.7 |
| Movement and boundary roles | 41.6 | 59.7 | 62.4 | 57.7 | −10.8 to +5.4 |
| Shape × position and shape × role | 11.4 | 25.5 | 44.3 | 43.6 | −24.8 to −13.4 |
| Shape × role alone | 23.5 | 24.2 | 55.0 | 49.7 | −36.9 to −24.2 |

A stricter sensitivity analysis (`strict.py`) also requires the reference neighbors and each candidate neighbor to come from **the same page and equipment bin as the query**. One real example has no peers in its bin and is excluded, leaving 148. Smaller reference groups change neighborhood radii, so compare arms within this protocol. The full-document result persists. Phase 4 vs Option B is 80.4% vs 75.7% on dimensions, 52.7% vs 67.6% on 2-D centers, 64.9% vs 76.4% on joint geometry, 67.6% vs 71.6% on movement and boundary roles, and 44.6% vs 65.5% on combined shape. The middle 90% of combined shape differences spans −27.7 to −14.2 points.

Using all 1,488 candidates at once, geometry coverage is 79.2% vs 82.6% and combined shape coverage is 49.7% vs 66.4% for Phase 4 vs Option B. The larger pool reaches more reference examples, but the latter gap remains. An alternative comparison uses disjoint historical real draws as reference and positive control, with 113 bills per arm from common bins (9,24,9), (5,19,23), (0,14,10). Historical rows are disjoint by sample, with no family exclusion. Its results provide a check against dependence on the particular Val/Ext mix.

| Full input | Real control | Current real | Original V8 | Phase 2b A | Phase 4 | Option B |
|---|---:|---:|---:|---:|---:|---:|
| Width × height | 89.4 | 79.6 | 23.9 | 61.1 | 62.8 | 51.3 |
| Geometry together | 89.4 | 77.9 | 12.8 | 46.0 | 40.7 | 45.1 |
| Movement and boundary roles | 89.4 | 79.6 | 41.6 | 50.4 | 50.0 | 52.2 |
| Shape × position and shape × role | 89.4 | 78.8 | 11.5 | 29.2 | 23.0 | 36.3 |

Pilot and full cohorts differ. A lower point estimate than Phase 2b does not establish a regression from a particular change.

## Localizing the residual

`role.py` and `distribution.py` show why the casing hypothesis deserves a controlled test. The fraction uppercase among **alphabetic tokenizer pieces**, by OCR region boundary position, is computed from equally weighted per-cover normalized histograms before taking the ratio. This differs from classifying complete words, fields or lines.

| Cover source | START | MID | END | SINGLE |
|---|---:|---:|---:|---:|
| Real-149 | 57.9% | 44.8% | 57.4% | 32.8% |
| Historical 600 | 58.4% | 40.2% | 59.0% | 31.6% |
| Option B | 67.3% | 56.1% | 63.6% | 26.8% |
| Original V8 | 85.6% | 52.4% | 82.4% | 94.7% |
| Phase 4 | 85.6% | 52.6% | 82.8% | 95.1% |

Alphabetic SINGLE pieces account for just 0.33% of Phase 4 cover region-token mass. START and END together account for 15.87%. Cover shape × boundary coverage barely moved from 15.4% to 14.1% while Option B reaches 51.7%. After merging both alphabetic classes in the histograms and recomputing neighborhoods, Phase 4 reaches 45.0% vs Option B 60.4%. For full inputs the combined shape and position/role view still trails 34.2% vs 51.7% after the same merge. This is a sensitivity test. Changing rendered case would also change tokenization and potentially OCR segmentation.

`pages.py` and `zones.py` separate all 60 single-page bills from all 89 multipage bills across both evaluation splits. Those counts coincide with the split sizes by chance. There are 24 single-page Val bills and 36 single-page Ext bills. For coverage only, rebuild the reference radii within each page-count group and compare matching candidate groups. The subsequent-page view pools all pages after the cover and normalizes within each bill.

| Matched diagnostic | Real | Phase 4 | Option B |
|---|---:|---:|---:|
| Single cover median regions | 100.5 | 99.5 | 107 |
| Single cover median encoder tokens assigned page 1 | 1,026.5 | 1,033 | 1,099 |
| Multipage cover median regions | 116 | 98 | 108 |
| Multipage cover median encoder tokens assigned page 1 | 1,293 | 1,015 | 1,107 |
| Single cover mean region-token share in bottom quarter | 21.7% | 30.7% | 21.0% |
| Multipage cover mean share in upper right | 23.1% | 18.4% | 19.9% |
| Later pages mean share in bottom quarter | 12.5% | 3.7% | 11.9% |
| Single cover 2-D coverage | — | 45.0% | 68.3% |
| Multipage cover 2-D coverage | — | 31.5% | 32.6% |
| Later pages 2-D coverage | — | 38.2% | 57.3% |

Synthetic count statistics use the median of draw medians. Share statistics use the mean over documents and draws. Upper right and bottom quarter are defined on normalized token centers. The historical pool also has denser multipage covers than single covers (raw medians of 118 vs 109 regions). Effects can reflect the mixture of later page functions, allocation of content, typography, wrapping or OCR. This analysis does not separate these causes. Before changing Flow, measure paired variants with a fixed packet and facts, stratify covers by page demand and subsequent pages by function, and test whether changing the clerk's allocation and text treatment moves these specific inputs. Check actual extraction independently. These evaluations have been inspected repeatedly and cannot serve as untouched confirmation.
