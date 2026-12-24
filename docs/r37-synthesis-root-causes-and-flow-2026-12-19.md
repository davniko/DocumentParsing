# R37 synthesis root causes and the Flow retraining decision

19 December 2026 · Diagnostic follow-up to [model input realism](r37-model-input-realism-2026-12-19.md), [controlled input changes](r37-transfer-mechanisms-2026-12-18.md), [assessment cross-check](r37-assessment-cross-check-2026-12-19.md), [fix audit](r37-v3plus-fix-audit-2026-12-18.md) and [initial investigation](r37-independent-audit-2026-12-18.md).

## Decision

**Keep the current Flow weights for a controlled repair experiment. Do not retrain the current representation unchanged.** Some layout decisions are lost after inference. Some proposed conditions have almost no relevant training support. Additional samples or a stronger predictor of those same variables cannot make a renderer consume a value it ignores. There is also evidence of a separate failure to communicate what belongs together, particularly in party blocks and across page breaks.

The best working hypothesis is that **the synthetic generator changes shipment contents more successfully than it changes the relationships an extractor has to recover from OCR**. There is now direct evidence for several ways that happens. There is enough evidence to justify a specific pilot. There is no defensible deduction that this pilot alone will beat R34v2, or that a donor-free generator has an inherent performance ceiling below R34v2.

| Question | Strongest result from this investigation | What follows |
|---|---|---|
| Can data changes move real performance substantially? | Three historical 10k synthetic runs scored 0.687, 0.735 and 0.825 at step 836 against current Val. | Yes as an empirical prospect. These are historical comparisons with residual confounding. |
| Where does R34v2 still win after excluding broken responses and new fields? | On 45 common parseable bills it alone recovered 89 shared facts missed by all three later models compared. 48 were party facts. | Start with party boundaries and identity. The deficit extends beyond extra schema fields. |
| Which geometry is missing? | 605 of 661 v3+ continuation pages end near 91% of page width in OCR. All 661 HTML frames have effectively the same right edge. | Correct the coordinate contract and check the whole path to OCR. |
| Does Flow control the structures we expect? | Removing ten later-page slots and varying other geometry changed zero of 427 multipage HTML outputs. Exchanging party coordinates changed only 17 of 96 fixed-template first pages. | Audit control of each output before spending more compute on predicting it. |
| Is the UAE condition trustworthy? | Only 3 of 1,760 first-page training records have that condition. None establishes a UAE discharge. Changing the condition moved layouts more on average than a second noise draw. | Separate destination facts from form design. Unsupported conditioning is a material risk. |
| What does the encoder comparison mean? | Removing spatial inputs left the coverage gap almost intact, yet worsened conditional target loss on 114 of 149 real bills. | Pooled similarity and usefulness for extraction answer different questions. Retain the spatial path. |

Quick links to [the model comparison](#1-how-much-can-be-deduced-from-past-training), [the input measurements](#2-what-drives-the-measured-distance), [spatial ablations](#3-the-encoder-gap-and-what-spatial-features-actually-do), [continuations](#4-where-continuation-pages-lose-structure), [first pages](#5-where-first-page-layout-control-is-lost), [Flow](#6-should-the-flow-models-be-retrained), [party boundaries](#7-a-closer-check-on-names-interruptions-and-supervision), [OCR](#8-ocr-and-preprocessing-confounds), [the pilot](#9-a-development-plan-with-falsifiable-decisions) and [replay details](#10-replay-record-and-limitations).

This report distinguishes **causal tests of a component** (change an input and replay the next stage), **descriptions of accepted data**, **comparisons of trained models** and **proposals**. No generator patch, dataset rewrite, Flow training, SFT or RL was undertaken. There is no new model score to report.

## 1. How much can be deduced from past training?

### A closer comparison than R34v2 versus 624 examples

I recovered three older 10,000-example training inputs from their Arrow caches and rescored the archived generations. They predate the small R37 probes. This asks whether the synthetic-only approach has already moved real extraction and which diagnostics followed it.

Use the 60 current Val references, identical input pages by ID, archived unconstrained trainer predictions, case-insensitive scoring and the [shared projection](../src/document_ocr/training/shared_projection.py#L141). Expanded means the current R35 task. Shared projects both target and generation to the common R34/R35 contract. Each composite averages pooled field, cargo relation and category F1. A result on one contract is not a score on the other.

| Run | Expanded 418 | Expanded 836 | Shared 836 | Median coverage of historical real neighborhoods, geometry / transitions / shape with position / encoder |
|---|---:|---:|---:|---|
| R35 v1 | 0.6750 | 0.6867 | 0.7100 | 38.0 / 34.3 / 28.7 / 21.3 |
| R35 v30 | 0.7319 | 0.7351 | 0.7302 | 36.1 / 38.9 / 32.4 / 31.5 |
| R36 Flow pool | 0.8200 | 0.8251 | 0.8577 | 38.0 / 42.6 / 34.3 / 27.8 |
| R37 v2 | — | — | — | 43.5 / 44.4 / 37.5 / 30.6 |
| R37 v3+ | — | — | — | 40.7 / 42.6 / 35.6 / 29.2 |

The first three share 10k rows, seed 424, gamma 1, warm-up 120 and the same broad training recipe. EVA samples differ (216, 254, 249). The loaded code differs for v1. The v30 and R36 records agree on loaded source and environment apart from run naming, and the added input cap did not bind in R36. The original freight reference changed on Val index 7, so I used the current targets throughout. Differences in initialization from data, generated populations, target lengths, task difficulty, optimizer trajectories and any unrecorded differences remain possible. This is stronger evidence than comparing just the final mixed and miniature runs. It is still observational.

- At 836, R36 minus v1 on expanded Val is **+13.83 F1 points** with a paired document bootstrap interval of **[+5.69, +22.63]**. R36 minus v30 is **+9.00** with **[−1.27, +20.15]**. The second interval permits a small reversal. Neither interval includes seed uncertainty.
- The biggest adjacent gain coincides with **lower** pooled encoder coverage, from 31.5% to 27.8%. Reading transitions and shape with position improve across these three runs. Three successive revisions, changing together, cannot establish a surrogate metric. Do not rank candidates by distance to a frozen R37 encoder alone.
- R34v2 at step 750 had about 36k presentations and scored **0.94094 shared**. R36 at 836 had about 40k and scored **0.85767 shared**. The difference is **8.33 points [2.79, 15.20]**. Among 54 bills where both responses parse, shared **field** F1 is 0.9368 versus 0.8749, a difference of **6.18 points [4.58, 7.87]**. This weakens explanations relying entirely on too few optimizer steps, invalid JSON or new fields being scored. Output lengths, exposure to unique documents, supervision, schemas and real training data still differ.
- In the same trainer archives R37 v2 at 186 scores 0.85768 shared with 8,928 presentations and v3+ at 195 scores 0.84392. The latter is slightly different from 0.84323 in the [earlier scratch decode comparison](r37-model-input-realism-2026-12-19.md#historical-shared-fields-on-identical-val-pages). The earlier 0.95425 R34v2 shared result is also a different archived output from the early step 750 here. Keep checkpoint, decoding, panel and metric in the score name.

These observations support a direction of investment. They do not identify the gain from Flow, real examples, a particular renderer or a particular labeling change in isolation. Nothing here establishes a direct comparison between R34's old headline score and full MPCI performance.

### Which answers explain the persistent advantage?

Join Val by document ID for R34v2-750, R36-836, R37 v2-186 and v3+-195. Restrict to the **45 bills where all four generated parseable JSON**. Verify that each projection has exactly the same reference set on each bill. Treat a fact as a triple of document, metric field path and serialized metric value. Compare intersections, preserving the metric's set semantics. This is a true-positive inventory. False positives, relations, category scores and invalid responses must be evaluated separately.

| Reference subset | Facts | R34v2 | R36 | R37 v2 | R37 v3+ |
|---|---:|---:|---:|---:|---:|
| All common fields | 2,165 | 2,032 | 1,876 | 1,851 | 1,824 |
| Party strings excluding country | 437 | 377 | 332 | 300 | 299 |
| Same, excluding any exact normalized R34 training target string | 401 | 343 | 307 | 279 | 274 |
| Party names found within one OCR region | 125 | 112 | 109 | 103 | 106 |
| Party names without that match | 24 | **18** | **8** | **8** | **7** |
| Address lines without that match | 122 | **106** | **87** | **77** | **78** |

**89 facts** were recovered only by R34v2 and missed by all three synthetic-only checkpoints. The reverse intersection has 21. Of the 89, 48 are party facts (15 address, 13 contact, 11 name, 9 country), 13 are route and 5 description. No equipment identifier or split goods placement field was exclusive to R34 in this intersection. That last result concerns a narrow choice of fields and bills. It does not erase the cargo errors in Ext, relation errors or failures shared with R34.

For a match, uppercase and remove everything outside A–Z and 0–9 in both the decoded string and each OCR region, then test substring containment. A miss can mean wrapping, OCR corruption, normalization, a label issue, or evidence that is genuinely absent. Verifying a line break requires a separate match. Nine of the 24 harder names are R34-exclusive. That small count justifies a targeted boundary experiment, not a population-wide effect size. The parseable subset also selects easier bills.

I checked a simple memorization explanation. The 39 R34-exclusive non-country party facts occur on 19 bills and have 31 distinct serialized values. **29/39** are absent both as an exact normalized string leaf anywhere in the 18,145 R34 training targets and as a substring of any normalized training `joinedRawText`. This rules out literal whole-string recall as a complete explanation. It leaves familiarity with fragments, carriers, typography, document families, redaction and recurring templates open. The 401-row check above excludes target matches only.

### What follows logically

A deterministic rendering path that erases a design choice cannot gain diversity along that choice by drawing more samples upstream. A target that cannot be distinguished from an alternative given the surviving input cannot reliably be recovered by learning to read the input. A model that changes its decision after a controlled input edit has a demonstrated dependence under that edit. Those are strong conclusions. **They do not determine the risk of a different model after training.** Real and synthetic sources can look similar and still assign different answers, or look different and require the same decision. [Ben-David et al.](https://proceedings.mlr.press/v9/david10a.html) give formal limits to domain adaptation under insufficient assumptions. That theory motivates checking conditional labels and target performance. It supplies no numerical bound for these bills.

The working prediction is that increasing coverage of **correctly supervised, previously missing decisions** will improve transfer on the corresponding real slices. If matched training only improves appearance or synthetic validation, reject that prediction for the treatment tested. There is no honest percentage of the R34 gap already solved.

## 2. What drives the measured distance?

I replayed the same 4,198 rows, using the [input manifest, hashes and alignment recipe](r37-model-input-realism-2026-12-19.md#9-replay-record). Historical means the 600 R34 real training bills. Panels means Val 60 and Ext 89 pooled. Unless specified, v3+ means the 624 accepted training bills. These analyses use what reaches the extractor, including OCR grouping, tokenization and spatial features. DOM and blueprint measurements below explain how those inputs came about.

### Separate the page types, then decompose distances

Use 300 paired draws. In each, take 108 historical bills A, 108 disjoint historical bills B and 108 from each comparison population. Counts for pages 1, 2, 3+ crossed with containers 0, 1, 2+ are 9/12/12, 3/18/23, 0/12/19. Use the same seed and order as the earlier report. A reference bill is covered when its nearest candidate is closer to it than its third nearest other bill in A. This is coverage in the real-to-candidate direction. It does not penalize every spurious synthetic bill. Pair it with reverse-direction tests and duplicate checks.

For the following **separate** calculation, choose the nearest neighbor in B and the nearest in v3+ by the complete view. For each block, subtract the mean squared differences to B from the mean squared differences to v3+, keeping the same two neighbors for every block. Divide by the total excess for that view. Squared Euclidean differences add across these coordinates. Coverage percentages and distances are different statistics. Contributions can be correlated, negative, or sensitive to binning and weighting. They are **not percentages of the F1 deficit**.

| View | Mean nearest squared distance A→B | A→v3+ | Allocation of excess squared distance |
|---|---:|---:|---|
| Geometry | 0.2075 | 0.3582 | 39.4% first-page token centers, 27.6% later centers, 18.0% first sizes, 15.1% later sizes |
| Reading order | 0.0578 | 0.0868 | 40.8% first-page and 50.1% later transitions, 3.4% and 5.6% token boundary roles |
| Shape with position | 0.2101 | 0.4024 | 58.5% first-page and 31.4% later shape × center, 5.5% and 4.6% shape × boundary |
| Vocabulary | 0.36151 | 0.70944 | 57.7% other alphabetic, 36.5% uppercase alphabetic, 4.4% punctuation, 1.2% digits, small remainder |

Rounding explains small sum differences. The top 25 vocabulary bins together account for about 6.65% of excess. A few recurring words cannot explain the entire lexical difference. Vocabulary also carries legitimate trade, entity and geography differences.

Now take only the first-page blocks or only subsequent-page blocks, renormalize the subview and recompute radii. For later pages use the 75 multipage bills in each matched draw. Medians in percent follow.

| View | First page, panels | First page, v3+ | Later, panels | Later, v3+ |
|---|---:|---:|---:|---:|
| Geometry | 84.3 | 36.1 | 76.0 | 36.0 |
| Reading order | 83.3 | 55.6 | 77.3 | **20.0** |
| Shape with position | 81.9 | **26.9** | 82.7 | 38.7 |

For the 33 one-page bills per draw, reading coverage is 93.9% panels versus 87.9% v3+. On later pages, even R34 Flow inpaint reaches 68.0%, with R34 templates at 82.7%. A generic change to reading order across all pages would miss that localization. The first page particularly needs the right **kind of content in the right place**, while later pages need different arrangements of consecutive lines and cells.

### First pages — a narrow density range and different occupants

For each page, compute shares of region tokens (spatial roles 3–6), then average page shares. Use normalized interpolated token centers and the [six lexical shapes and geometry definitions](r37-model-input-realism-2026-12-19.md#3-what-the-encoder-inputs-show). Other alphabetic includes title case and lowercase. Medians and percentile ranges are labeled separately.

| First page statistic | Historical | Panels | v3+ |
|---|---:|---:|---:|
| Region tokens, median | 1,191.5 | 1,023 | 995.5 |
| Region tokens, middle 50% | 994.75–1,415.5 | 859–1,267 | 912–1,070.25 |
| Uppercase alphabetic tokens | 29.02% | 30.68% | 39.12% |
| Digits | 20.20% | 21.55% | 20.25% |
| Other alphabetic in x [0.50,0.875), y [0.75,0.875) | 7.48% | 6.18% | 2.80% |
| Uppercase alphabetic in x [0.375,0.50), y [0.50,0.625) | 0.97% | 1.03% | 2.38% |
| Long mixed-case regions with a bill-related cue, characters per bill, 10th / median / 90th | 568 / 1,599 / 2,689 | 278 / 1,090 / 2,612 | 607 / 1,054 / 1,396 |

The last row is a **prose proxy**, not a classifier of true boilerplate. Sum character lengths for regions of at least 45 characters containing lowercase ASCII and at least one whole word from the legal list in §4 or BILL, LADING, WAYBILL, SHIPPER, VESSEL, HEREIN, RECEIVED, SIGNED, WITNESS, ORIGINAL or ORIGINALS. The panel and synthetic medians nearly agree. Both tails are missing in v3+. This is one reason targeting an average number of filler tokens is inadequate.

Some anchor positions are already reasonable. For the first matching standalone region per bill, uppercase and strip non-ASCII-alphanumerics. For GROSSWEIGHT with optional KG, KGS or KILOS, median vertical center is 41.9% in both panels (89 hits) and v3+ (477). Mean left edge of PORTOFLOADING is 26.01% versus 33.15% (128/464 hits). For DESCRIPTIONOFGOODS or DESCRIPTIONOFPACKAGESANDGOODS it is 42.84% versus 35.85% (59/298 hits). Titles merged with values are excluded, so these checks are selective. Moving every title by the same amount would solve neither the direction nor the variance problem.

**Action.** Model the joint allocation of width to columns, actual text advance, occupancy, local casing, line breaks and competing content, conditional on the form and what needs to fit. Inspect the [Jinja engine](../src/document_ocr/synthesis/direct_layout/engines/jinja_template_engine.py#L440) for template-specific selection and suppression of content. Track distributions of header-to-value geometry and neighbors in OCR. The rectangle coordinates in the table locate symptoms. Do not prescribe those rectangles to the generator.

### Later pages — too many horizontal traversals, too few aligned runs

These are means of page-level shares over nonempty later pages, distinct from the size-matched coverage draws. A long right jump means shared-line flag, Δx > 0.25 and absolute Δy ≤ 0.005. A downward stack means different line, absolute Δx ≤ 0.005 and 0.005 < Δy ≤ 0.05. Shares use **all region tokens**, so longer regions contribute more through their repeated region transitions. A wide region has width > 0.56. These are exploratory bins from the earlier distance representation.

| Later-page feature | Historical | Panels | v3+ |
|---|---:|---:|---:|
| Long right jump | 13.05% | 17.07% | **30.42%** |
| Downward stack | 43.84% | 34.63% | **16.78%** |
| Token center in bottom quarter | 22.70% | 16.47% | **5.77%** |
| Token belongs to a wide region | 21.23% | 10.09% | 3.90% |

Could this simply be the page mix? Split later pages by observable function as in §4. Within ordinary equipment pages alone, panels versus v3+ show 29.86% versus 46.06% uppercase, 16.64% versus 2.55% other alphabetic and 40.61% versus 21.54% downward stacks. Within ordinary legal-rich pages the bottom-quarter share is 57.52% versus 3.12%. The panel legal-rich slice contains just nine pages. Interpret its magnitude cautiously.

Reweight the v3+ within-class means by the real panel shares for E, D, L and X. Exclude blank and mixed pages because the generator supplies no counterpart. This changes only the proportions of available functions.

| Quantity | Current v3+ | v3+ at panel mix | Panels in common classes |
|---|---:|---:|---:|
| Long right jump | 30.42% | 30.45% | 16.96% |
| Downward stack | 16.78% | 19.84% | 34.69% |
| Bottom quarter | 5.77% | 7.20% | 15.76% |
| Uppercase alphabetic | 34.97% | 47.62% | 26.03% |

Changing percentages cannot repair those conditional distributions. The upper-case gap actually increases in this exercise. More generally, distinguish lack of support for a type of page, incorrect frequency, and poor realization *given* the type of page. Each calls for a different intervention.

## 3. The encoder gap and what spatial features actually do

I reran the frozen v3+ step-130 encoder on original and altered model inputs. In each arm transform **both** reference and candidate documents, rebuild pooled vectors and recalibrate neighborhoods. Preserve token count, page structure and non-region tokens. For shape replacement, map the six vocabulary shapes in order to the individual vocabulary IDs for `▁`, `4`, `A`, `a`, `.` and `-`. For the constant replacement map all region tokens to `A`. For spatial removal omit all three spatial arguments. Use the same pooling, normalization, 300 draws and k as above.

| Input to frozen encoder | Panels coverage | v3+ coverage |
|---|---:|---:|
| Original | 75.9% | 29.2% |
| Original without spatial inputs | 75.0% | 27.8% |
| Only token shapes in regions | 80.6% | 46.3% |
| Shapes without spatial inputs | 80.6% | 46.3% |
| Constant region token | 81.5% | 48.1% |
| Constant without spatial inputs | 78.7% | 50.9% |

Even with both identity and spatial features removed, the 1-page versus multipage v3+ figures are 72.7% and 41.3%, compared with 48.5% and 25.3% originally. Repeated constant tokens still preserve lengths, boundaries, non-region syntax, page markers, attention context and relative sequence position. The result is consistent with differences in segmentation and page composition. These artificial inputs cannot isolate their individual causal shares. The changing reference radius prevents additive interpretations. A pooled encoder can be sensitive to vocabulary and comparatively insensitive to a spatial feature critical to one decision.

### Functional check with the actual decoder

Compute teacher-forced cross-entropy on the correct current target tokens, using the actual spatial configuration and the same frozen model in evaluation mode. Aggregate summed negative log likelihood over all unmasked target tokens, with FP32 cross-entropy on logits and BF16 autocast on CUDA. One example per call. Val has 45,474 scored tokens, Ext 74,731 and the synthetic holdout 71,306. Smaller is better.

| Intervention | Val | Ext | Synthetic held |
|---|---:|---:|---:|
| Original | 0.110992 | 0.118731 | 0.029909 |
| Omit sidecar entirely | 0.126293 | 0.133119 | 0.038351 |
| Zero continuous channels 10–13 only | 0.115615 | 0.121724 | 0.032625 |
| Zero channels 0–9 only | 0.179739 | 0.186365 | 0.073231 |
| Zero all 14 continuous channels | 0.190071 | 0.198450 | 0.083055 |
| Apply synthetic rectangle sorting to real inputs | 0.111298 | 0.118835 | unchanged by construction |

Removing the sidecar worsens loss on 45/60 Val and 69/89 Ext documents. Keeping the sidecar and zeroing geometry produces an unnatural residual, while omitting the sidecar removes the residual. Those interventions are not equivalent. The first ten channels include extents, centers and sizes. The last four include relative position and line information. See [spatial embedding application](../src/document_ocr/training/spatial_embeddings.py#L494). These losses measure conditional prediction under a correct prefix. They cannot be converted into free-generation F1 or an expected benefit from retraining.

**Conclusion.** Keep spatial supervision and the spatial encoder for the next comparisons. Measure both input coverage and whether a targeted relationship is actually read. Optimizing pooled similarity, hiding positions, or changing the encoder because of its 29.2% coverage would be unjustified.

## 4. Where continuation pages lose structure

### A confirmed coordinate error

The [blueprint extractor](../src/document_ocr/synthesis/direct_layout/macro_layout/continuation_extractor.py#L435) records extrema. [Projection](../src/document_ocr/synthesis/direct_layout/macro_layout/continuation_schema.py#L629) recomputes `right_margin` as the maximum x2 and `bottom_margin` as the maximum y2 of present slots. The [schema](../src/document_ocr/synthesis/direct_layout/macro_layout/continuation_schema.py#L675) constrains each to [0.55,1]. These are **edge coordinates**, despite their names.

The [renderer](../src/document_ocr/synthesis/direct_layout/flow_continuation_renderer.py#L497) reads both as amounts to subtract from 1. Its clamps therefore send every legal right input to 0.095 and every legal bottom input to 0.110. Its main content width reduces to 1 − left − 0.095, so left + width is 0.905. Its derived bottom limit is 0.89. The bottom limit does not fix the last visible text line. For example, a learned edge of 0.97 implies 0.03 empty space, yet the existing path uses 0.095.

I checked the saved HTML. **661/661** accepted continuation pages have main left plus width equal to 90.50% within 0.02 percentage point. I then measured the maximum right edge of nonempty OCR regions divided by page width.

| OCR source | Later pages in [0.90,0.92] | Later lower quartile / median / upper quartile | First pages in same band |
|---|---:|---|---:|
| Historical real | 36/559 | 0.8959 / 0.9468 / 0.9704 | 29/600 |
| Panels | 13/136 | 0.9154 / 0.9495 / 0.9641 | 11/149 |
| v3+ | **605/661** | **0.9067 / 0.9084 / 0.9117** | 60/624 |

The source continuation blueprints have right-edge quartiles 0.9069 / 0.9504 / 0.9710. This variation exists before rendering. HTML verifies the deterministic mapping, OCR verifies its visible fingerprint, and first pages serve as a negative control. The inference that this alone causes a particular extraction error would go beyond the evidence.

**Required behavior.** Specify coordinate frame and units once. Carry a normalized content extent as edges, derive padding only at the physical page interface, and distinguish observed ink bounds from a writable frame. Check round-trip conversion, monotonic response, feasible capacity and OCR extent over real and generated blueprints. Do not copy detected ink bounds verbatim as a clipping rectangle or replace the constant by a new random margin.

### Intervening after Flow inference

I replayed generation for the original 760 scenarios, including cached linguistic outputs. After sampling and decoding, hold seeds, roles, summaries and other values fixed. For every later page clear presence and zero the boxes for ten of the [14 continuation slots](../src/document_ocr/synthesis/direct_layout/macro_layout/continuation_schema.py#L49). Retain only `party_repeat_header`, `vessel_route_repeat`, `legal_clauses_col1` and `legal_clauses_col2`. Replace the cargo column grid by a common grid, set right and bottom to 0.55, pitch to 0.06 and gutter to 0.72. Compare complete emitted HTML against a fresh unmodified replay.

**Zero of 427 accepted multipage bills changed, covering 661 subsequent pages.** This is a joint intervention after decoding. It does not show that removing inputs before projection or autoregressive page sampling would leave downstream pages unchanged. Nor does it show that the retained slots, page condition, typography or all of Flow are unused. It establishes a large loss of direct control between those outputs and HTML in the actual batch.

A second deterministic fault is visible at the [signature lookup](../src/document_ocr/synthesis/direct_layout/flow_continuation_renderer.py#L1018). It asks for `signature_endorsement`. The schema provides `signature_stamp`, present on 761/1,724 blueprint pages and 153/661 sampled pages. The learned branch is unreachable with that dictionary. For non-pure-legal pages the alternative can draw an 84% footer at a top between 86% and 93.5% of the page.

This matters even when a last-line statistic looks plausible. Sort nonempty region y centers, take adjacent gaps within the page, and flag a largest gap over 0.30 of page height. Among equipment pages E or M, 45/176 historical, 15/49 panels, 522/654 v2 and **218/271 v3+** have such a gap. Restricting to pages with 6–12 matched equipment IDs still gives 71/88 v3+ versus 0/11 panels. In v3+ the gap appears on **218/225** equipment pages with the HTML signature/footer marker and **0/46** without. A distant footer and a short top-packed body are compatible with reasonable outer extents and very little body coverage. The marker association does not establish that every genuine sparse sheet is wrong.

### The scheduled page is often different from the page read by OCR

Trace the sequence in this order.

1. The [batch script](../scripts/run_pillar1_validation_batch.py#L180) supplies explicit page-role sequences on 160/427 multipage bills, accounting for 287/661 later pages. Other bills can use the learned page prior. Preferred length or large container count affects the override.
2. [Allocation of containers](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L2875) is a separate decision. [Final reordering](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L7886) can move a legal page forward (29 cases) and routes spill to the first nonlegal page if available. Compare against the **ordered** [saved roles](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L8179).
3. In the [continuation renderer](../src/document_ocr/synthesis/direct_layout/flow_continuation_renderer.py#L518), actual content and flags override parts of the plan. Equipment-bearing pages enter an equipment branch. The [generic branch](../src/document_ocr/synthesis/direct_layout/flow_continuation_renderer.py#L900) can fill a supposed cargo page with 14–22 legal clauses and limited cargo text. Of 420 cargo-designated pages, all 170 without an observed ID took the generic two-column form. The other 250 took an equipment form.
4. Saved markup across all 661 yields 36 dense legal, 88 ordinary legal, 199 generic (170 plus 29 legal with spill), 204 equipment table, 67 flat equipment, 46 freight and 21 sparse pages. These are counts of realized branches. Many different requested roles converge to the same few structures.

As a consistency check, apply [the blueprint role classifier](../src/document_ocr/synthesis/direct_layout/macro_layout/continuation_extractor.py#L147) to emitted OCR and the target. It recovers 258/661 scheduled roles. It recovers only 4/116 `goods_desc_cont` (52 classified as legal, 47 as tabular), 18/145 `party_cargo_cont`, 0/69 `mixed_continuation` and 152/168 `legal_terms`. On historical gold blueprints the same procedure agrees on 420/420. That last result is a check against the definition used to produce those labels. It is circular as an accuracy benchmark. A classifier mismatch alone cannot certify that a page is semantically wrong. The markup and content evidence provide independent corroboration.

### An observable cross-check that avoids trusting the assigned role

Use later-page region text in native stored order, joined with one space between nonempty regions and uppercased. Classify hierarchically. B is empty. D has at least 10,000 characters, with the dense cluster also separated at 8,000 and 12,000 in this check. For shorter pages test whether any normalized target container ID occurs in one normalized region, and whether legal language is rich. E has equipment only, L rich language only, M both and X neither. Rich means at least 30 whole-word hits and 8 distinct words from the following set.

```text
CARRIER MERCHANT GOODS LIABILITY LIABLE LOSS DAMAGE CONTRACT CARRIAGE CLAUSE LAW
COURT FREIGHT SHALL TERMS HAGUE JURISDICTION CLAIMS CLAIM NEGLIGENCE SUBCONTRACTOR
INDEMNIFY LIEN
```

These are transparent measurements, with known failure modes on broken IDs, sparse prose and language changes. They are **not proposed synthesis rules**. X is heterogeneous. D takes precedence, so M refers only to the non-dense group.

| Later pages | D | B | E | M | L | X | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Historical | 19 | 1 | 150 | 26 | 71 | 293 | 560 |
| Val | 0 | 1 | 19 | 4 | 4 | 23 | 51 |
| Ext | 26 | 1 | 24 | 2 | 5 | 29 | 87 |
| R37 v2 | 112 | 0 | 654 | 0 | 726 | 176 | 1,668 |
| R37 v3+ | 36 | 0 | 271 | 0 | 287 | 67 | 661 |

- Among consecutive pairs of later pages, L→L occurs in 62/234 v3+, 6/151 historical, 0/49 panels. There are **zero M** pages in either R37 population. It is the combination of evidence, language and grouping that is missing.
- For dense pages, tokenize each page by uppercase `[A-Z]+` and form sets of contiguous five-word sequences. Median within-source pairwise Jaccard is 0.348 v3+ versus 0.016 Ext. The median fraction of a page's distinct sequences seen anywhere in the matching v3+ training class is 0.774 on dense synthetic holdout pages versus 0.060 on dense Ext pages. For L it is 0.760 versus 0.029 on the panels. Synthetic holdout can recycle the same language even on different shipments. This supports broadening clause families where they affect position, ambiguity and attention. It does not identify a causal word list.
- **Correction to the [earlier interruption count](r37-transfer-mechanisms-2026-12-18.md#the-training-tables-differ-in-ways-a-document-count-misses).** Among bills with multiple containers and exactly one region hit per gold ID, a whole ID-free page intervenes in **26/530** v2, comprising 21 L and 5 D, not just 5/530. The counts are 10/259 v3+ (8 L, 2 D) and 2/48 panels (both D). The long real interruptions remain unusual. Counting page breaks without their length, content and subsequent row links obscures the problem.

**Action.** Jointly plan what each page must communicate and what physically fits. Materialize carry-over rows, repeated summaries, legal inserts, freight blocks and unresolved groups explicitly. Recompute any dependent continuation conditions after changing a page. An unfilled cargo page should trigger a new allocation, a different declared function, or rejection with a reason. Do not manufacture enough legal text to hit a density target. Audit the output again by realized function, association and resumption distance.

## 5. Where first-page layout control is lost

### Compare rendered HTML under controlled changes

The accepted training set splits into 312 large-carrier Jinja, 264 boutique Jinja and 48 direct Flow bills. A whole-slot shipper/consignee exchange before `prepare_page0_flow_slots`, with the rest of the blueprint fixed, leaves HTML **identical on 262/312, 214/264 and 0/48**, respectively. Two boutique template IDs change. Whole-slot changes can also move typography or affect template selection, so I ran a narrower experiment.

For a separate 48/48/48 comparison, preserve the selected template after the normal selector has consumed its random draws. Exchange only x1, y1, x2 and y2 of two present fine slots, recompute coarse zones from the edited fine slots and recompile with the same seed. The outcome below is **HTML changed**, irrespective of direction or whether the intended move was visible in OCR.

| Perturbation | Large Jinja | Boutique Jinja | Direct |
|---|---:|---:|---:|
| Shipper ↔ consignee coordinates | 9/48 | 8/48 | 48/48 |
| Loading ↔ discharge coordinates | 12/48 | 7/48 | 48/48 |
| Freight terms ↔ signature, both present | 13/29 | 17/33 | 31/31 |
| Cargo grid widths, positive control | 48/48 | 48/48 | 48/48 |
| Topology, row and placement hints together | 0/48 | 0/48 | 0/48 |
| Font height, line pitch and alignment together | 41/48 | 39/48 | 46/48 |

The grid edit also changed stripped text in 21/48, 20/48 and 2/48. Coverage of some widths and type choices survives. The [structural route](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L7869) delegates to an engine with its own topology. The [decoder](../src/document_ocr/synthesis/direct_layout/macro_layout/schema.py#L770) also forces seven slots present even when source extraction can miss them. [Typography preparation](../src/document_ocr/synthesis/direct_layout/flow_typography.py#L577) can add a header. A later page conditioned on a proposed first-page style may consequently receive a different form from the one actually realized.

HTML equality is strong evidence for an erased intervention. Unequal HTML can reflect incidental CSS, irrelevant metadata or a random branch cascade. It does not prove that the correct party moved, that every exchanged box would be feasible, or that the direct route is accurate. The direct group is small and selected. **Do not switch the entire population to direct rendering on this evidence.** Declare which component owns each relation, explicitly reconcile infeasible proposals and test which intended changes reach recognized tokens. A legitimate fixed form should constrain some exchanges. Count that as a property of that family and avoid claiming variation the family cannot support.

### A second mismatch between physical page size and content size

[Page dimensions](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L3084) use width 210 mm and variable height derived from 210 divided by the aspect ratio clipped to [0.58,0.88]. [The sheet object](../src/document_ocr/synthesis/direct_layout/engines/physical_effects.py#L90) and [sampling of its margins](../src/document_ocr/synthesis/direct_layout/engines/physical_effects.py#L110) assume 297 mm height. [Jinja](../src/document_ocr/synthesis/direct_layout/engines/jinja_template_engine.py#L864) puts that sheet inside the variable-height page. The discrepancy changes available space independently of content.

Inspect all 693 Jinja HTML documents before acceptance. For `.jt-sheet` compute top + CSS height − physical page height. Among 576 accepted Jinja training bills, 128 have a positive nominal overrun, 60 exceed 5 mm and 28 exceed 10 mm. Among all 693, 12 of 42 above 10 mm were excluded versus 25 of the other 651. Acceptance can preferentially remove hard layouts. The comparison does not establish the reason for each rejection.

I used local headless Chromium in print media on the saved HTML, blocked remote and file loads, checked for embedded scripts and iframes, and inspected nonempty text nodes using `Range.getClientRects()`. Count a page when at least one nonzero-area text rectangle starts more than half a CSS pixel below the physical page bottom. In memory only, change the sheet's computed height by the difference between the actual page height and 297 mm, keeping everything else fixed. Remeasure.

| Population | Bills | Fully below-page text before | After height intervention | Total such rectangles before → after |
|---|---:|---:|---:|---:|
| Train | 576 | 40 | **10** | 99 → 39 |
| Held synthetic | 80 | 5 | 2 | 7 → 3 |
| Excluded | 37 | 14 | 6 | 172 → 61 |

No new affected bill appeared in that intervention. Of the 40 training cases, 37 had nominal overrun. An independent one-pixel tolerance gave 39/576. The same browser measurement cannot verify visibility in the original PDF or absence of equivalent evidence elsewhere. Browser version, fonts and transformations matter. For a rough target check, concatenate fully off-page text nodes after alphanumeric normalization, test normalized string target leaves of length ≥6 for substring hits, then search the whole saved OCR. Only one train hit failed that last exact test, `P1_0293` carrier name. Even there the first 28 of 35 normalized characters occur contiguously in OCR. It is a review candidate, **not an established missing carrier**. Many affected fragments are ordinary footer text.

**Action.** Use one physical page description through sampling, margins, line layout, pagination, print and OCR. Derive line capacity after font shaping. Report clipping, overlap and displacement for both evidence and distractors. Reflow or repaginate honestly and retest downstream page roles. Changing the height alone leaves ten examples in this replay and is insufficient as a complete remedy.

## 6. Should the Flow models be retrained?

### What the current conditions mean

The two V5 pure CFM checkpoints were trained with `inpaint_conditioning=false` in both training reports. The validation batch samples complete blueprints. Do not assume the deployed weights support arbitrary masked completion because earlier R34 work used inpainting.

I reconstructed the training splits from the source blueprints and the splitting code. The first-page population has 1,870 rows (490 R34 gold, 1,087 silver, 286 relaxed, 7 tagged), split 1,760/110 by [stage 1](../src/document_ocr/synthesis/direct_layout/macro_layout/flow_model.py#L1428), seed 3741. Stage 2b has 1,724 pages from 1,248 documents, split 1,563/161 by [document](../src/document_ocr/synthesis/direct_layout/macro_layout/continuation_flow.py#L405), seed 3811.

| Support check | First pages | Later pages |
|---|---:|---:|
| UAE-coded training examples | **3/1,760** | **2/1,563** |
| UAE condition in accepted v3+ | 389/624 | 408/661 |
| Corridor × form style × carrier tier combination unseen in that stage's train split | 387/624 | 414/661 |

The other first-page training records comprise 1,630 Egypt-coded and 127 other. All three UAE-coded records are negotiable, have five or more containers and none is a major carrier. Both later training examples are tabular. Even the direct route includes 31/48 UAE-conditioned examples. An unseen combination does not automatically imply a bad sample. The problem is compounded by a difference in the definition of the condition.

- [Extraction](../src/document_ocr/synthesis/direct_layout/macro_layout/extractor.py#L1435) searches document-wide keywords with Egypt taking precedence over UAE. The [scenario sampler](../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L1278) uses the intended destination when constructing scenarios and [conditions](../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L3373). A phrase in a contact address, transshipment point or declaration is a different observation from a discharge or delivery location.
- Join by source ID to the real and silver rows listed in §10. Of the three UAE-coded examples, the recorded discharge is MUNDRA, INDIA twice and SPS once. The two recorded deliveries are in India, the third is absent. Conversely, two JEBEL ALI discharge records with SOKHNA delivery are Egypt-coded. Silver fields are noisy and SPS is unresolved. The defensible conclusion is **no confirmed UAE discharge in those three**, not proof that the corpus contains no UAE-related documents.
- The 149 real panel IDs have no exact matches in these blueprints. Within the generator's own split, 115/120 continuation validation documents occur in first-page training and 64/110 first-page validation documents occur in continuation training. Only five are validation documents in both. The [page prior build](../scripts/build_v4_multipage_dataset.py#L330) fits on the combined population. Stage-specific validation is a poor estimate of independent end-to-end generalization. Exact ID exclusion also leaves family and near-duplicate leakage open.

### Does the unsupported condition actually influence the deployed weights?

Select 80 accepted multipage UAE-conditioned scenarios with Python `random.Random(92037).sample` on the sorted eligible indices. Carrier tiers are 47 major, 17 forwarder and 16 regional. Form styles are 50 ruled, 25 semi-ruled and 5 open. Use the deployed CPU inference settings, 24 steps, CFG 1.2, stage seeds 9301000 and 9302000. For the first continuation keep the sampled UAE first-page style, preceding summaries, ordered role and page count fixed. Change only the document corridor with noise fixed. Separately keep UAE fixed and draw a new noise realization with seed +1.

Compare absolute differences in normalized box coordinates on mutually present slots, averaged within bill then across bills. A second check re-encodes the resulting blueprint vector, including non-coordinate changes.

| Intervention | First-page coordinates | Later coordinates | First re-encoded | Later re-encoded |
|---|---:|---:|---:|---:|
| UAE → Egypt, matched noise | 0.06372 | 0.06936 | 0.06727 | 0.07067 |
| UAE → other, matched noise | 0.06611 | 0.09156 | 0.07635 | 0.09855 |
| UAE → UAE, new noise | 0.04545 | 0.04772 | 0.05649 | 0.05329 |

The unsupported condition has substantial leverage upstream. The same-noise change exceeds one new-noise control **on average**. This does not measure typicality under all seeds, direction of damage, survival into Jinja or real F1. It is enough to prioritize the condition contract. The previous Egypt-only gap remains important because it shows this issue alone is insufficient.

### Decision on learned components

1. **First choice, with the current weights frozen.** Repair the representation-to-renderer contract, realize the intended page and row functions, and measure survival. Compare current conditioning with a diagnostic ablation that removes the corridor signal only where a supported training-time masking mechanism exists. Otherwise use matched supported-code sensitivity controls and an independently trained no-corridor baseline. Do not silently substitute Egypt or another destination for UAE. Preserve shipment geography in the business facts and text.
2. **Next learned component if coverage remains missing.** Learn the distribution of document structures and relations, with explicit uncertainty and support accounting. Use trustworthy structural labels or weak observations derived from existing OCR. Predict group count, membership, reading relationships, header scope, relative order, table topology, repeats and continuation edges before continuous coordinates. Start with a simple empirical conditional model with pooling across sparse groups as a comparator. Compare a lightweight learned set or graph model only on a common held-out family split. Limited independent training material argues for a baseline that can expose overfitting.
3. **Retrain or fine-tune Flow when the controlled replay shows what it must learn.** If the revised renderer realizes feasible reference plans well and fails with sampled blueprints in the same conditions, compare corrected-label V5 training with a variable-node conditional Flow. Condition on content demand, measured widths and line budgets, groups and their edges, previous realized page state, available physical page area and verified form features. Predict relative boxes, alignments, shared boundaries and typography distributions conditional on those relationships. Use masks for variable node counts. Train explicitly for partial completion if that mode is required. Measure held-out geometry **after** projection and OCR, displacements from raw samples, invalid proposals, novelty and cost.
4. **Defer an OCR emulator and a wholesale language model replacement.** The current pipeline already has a real OCR engine and a text-generation step. First demonstrate which residual phenomenon survives the physical and relational corrections. A learned OCR error model is a later throughput option if calibrated against actual rendered OCR for missing, split, merged, reordered and substituted spans by family. A phrase model is justified if it changes a missing role, plausible competition or context and passes fact-preservation tests.

This proposal draws on [LayoutFlow, ECCV 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/05246.pdf) for conditional continuous layout, [Para et al., ICCV 2021](https://openaccess.thecvf.com/content/ICCV2021/papers/Para_Generative_Layout_Modeling_Using_Constraint_Graphs_ICCV_2021_paper.pdf) for producing elements and relations before solving placement constraints, and [FlexDoc, EMNLP Industry 2025](https://aclanthology.org/2025.emnlp-industry.105/) for stochastic document schemas and parameterized generation for extraction. They motivate design alternatives. None establishes donor-free, multipage, OCR-to-MPCI performance on this corpus. FlexDoc's augmentation results in particular should not be treated as evidence of synthetic-only parity.

## 7. A closer check on names, interruptions and supervision

The field counts in §1 locate the problem more precisely than the coverage scores. I tested an alternative explanation that the generator simply lacks interleaved party names.

For each `name` and `addressLine` use the same normalized strings as §1. First look for a substring in any single region. Otherwise seek an exact concatenation of two to four whole normalized nonempty regions on one page, each at least four characters. Allow the next piece within 20 nonempty region indices, with left edge change at most 0.12 page widths and center y change in [−0.01,0.06] page heights. Minimize skipped regions then piece count, then take the earliest match. An interrupted match skips at least one region. These deliberately strict rules give a recoverable subset. Multiple occurrences may resolve to the wrong party and punctuation has been removed. This is diagnostic localization only.

| Val fact subset, 45 common parseable bills | Count | R34v2 | R36 | R37 v2 | v3+ |
|---|---:|---:|---:|---:|---:|
| Interrupted name | 12 | 9 | 4 | 4 | 4 |
| Adjacent multi-region name | 2 | 2 | 2 | 2 | 2 |
| Other name without one-region hit | 10 | 7 | 2 | 2 | 1 |
| Interrupted address | 54 | **52** | 45 | 43 | **37** |
| Adjacent multi-region address | 25 | 23 | 21 | 18 | 24 |
| Other address without one-region hit | 43 | 31 | 21 | 16 | 17 |

Five of nine difficult R34-exclusive name facts are interrupted exact matches, concentrated on just two bills with repeated parties. On zero-based Val[18], the consignee matches 28, 11 and 24 normalized characters in regions alternating with the forwarding agent's 23 and 22 characters. The two columns start near 1% and 53% of page width. On Val[45] the consignee matches 28 and 28 with another region between. This is a concrete test case for deciding which next line belongs to the current name. Keep the repeated notify reference separate in the metric, but do not count it as an independent experiment.

For training support, deduplicate identical normalized names **within a bill** and include all parties across the full population. Use normalized length 30–60 inclusive to reduce gross length differences. The last columns refer to interrupted matches in that length band. A first piece of at most 25 is a descriptive split near the historical median.

| Population | Interrupted names / unique names over all lengths | Interrupted in band | First piece ≤25 in band | Median first piece in band |
|---|---:|---:|---:|---:|
| Val | 11/164 | 9 | 5 | 25 |
| Ext | 9/269 | 7 | 3 | 28 |
| Historical | 109/1,657 | 99 | **50** | **25** |
| v2 | 262/4,437 | 251 | 25 | 32 |
| v3+ | 105/1,828 | 103 | **8** | **33** |
| Sampled R34 templates | 128/1,693 | 84 | 54 | 23 |
| Sampled R34 Flow | 12/1,679 | 9 | 4 | 26 |

The **amount** of interruption is surprisingly similar between historical and v3+. The first fragment is much longer in v3+. R34's Flow subset has very few of these exact matches, another reason to avoid attributing the mixed model's success to any single source. The 30–60 band leaves length, language, company structure and form mix differences. It is an additional check alongside the [previous formatter audit and controlled tests](r37-transfer-mechanisms-2026-12-18.md#the-generator-leaves-a-recognizable-line-break). That study reconstructed 175/179 synthetic versus 7/28 real wrapped names via the current helper. In free generation at step 130, joining two known pieces recovered 18/20 real names versus 12/20 initially, but both name and address rose only 7/20 to 9/20.

**Mechanism and response.** The [helper](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L1898) and [call site](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L2039) impose a narrow greedy character budget. Replace that decision in a future pilot with measured font advances, available column width, adjacent cells and continuation rules. Let real OCR split and merge the typeset lines. Crucially, include the same-looking next line as a continuation, the beginning of an address, a competing office or a declaration, under conditions that make the intended answer identifiable. A global increase in wrapping or a hardcoded 25-character rule would miss the evidence.

### What else the next generator must handle

These are earlier measured failures to carry into the pilot, distinguished from new probes.

| Decision | Evidence | Required behavior and outcome test |
|---|---|---|
| Party identifiers | [Ownership test](r37-model-input-realism-2026-12-19.md#4-a-test-of-ownership-that-changes-only-presentation) found shipper first in 209/210 selected training pairs versus 13/66 real. [Adding explicit owners](r37-transfer-mechanisms-2026-12-18.md#free-generation-with-owner-and-neutral-prefixes) improved singleton lists 44/83 → 73/83 while complete multiples remained difficult. | Generate owner, type, repeated mention, distinct second identifier and competitor independently of JSON order. Cross spatial order and declaration scope. Measure exact lists, wrong-owner additions, type confusions and duplicates. |
| Shared numbers | [Typed-pair review](r37-assessment-cross-check-2026-12-19.md) found zero duplicate typed pairs within a party in accepted training. Some legitimate values cross types. | Require independent evidence for each typed role. Do not prohibit all repeated digits. |
| Delivery agent and boilerplate | [Clause counts](r37-transfer-mechanisms-2026-12-18.md#what-is-genuinely-distinctive) predict agent presence with AUC 0.787 in v3+ versus 0.561 on real bills. [Heading controls](r37-transfer-mechanisms-2026-12-18.md#what-changes-the-actual-model) support a role for meaningful headings. Equal-length paraphrases of two clauses moved zero strict decisions on 149 bills at 130. | Cross heading presence, populated and empty cells, location and rival offices. Vary clause family and space consumption. Track false positives and negatives separately. No universal prevalence or AUC target follows. |
| Quantities, units, marks and equipment | [Controlled number test](r37-transfer-mechanisms-2026-12-18.md#one-concrete-formatting-conflict) recovered three row quantities by changing a volume separator. [Table tests](r37-transfer-mechanisms-2026-12-18.md#move-a-page-without-shortening-the-input) improved V23 from 7 to 13 correct rows with page relocation at fixed token count. V27 remained at 6/9. | Represent cell, column, unit, numeric convention, shipment total and parent links explicitly. Vary competing numeric columns, split and repeated rows, interrupted tables and order of summaries. Measure full parent sets and exact edges before and after interruption. |
| Contradictory answers | [Accepted-evidence audit](r37-v3plus-fix-audit-2026-12-18.md#where-the-rendered-evidence-still-disagrees-with-supervision) found 6/7 aggregate-only bills printing counts on rows, 10/34 losing temperature evidence, 7/72 omitted freight arrangements acquiring PREPAID entries. | Validate attributable evidence and contradictory distractors after OCR and all cuts. Distinguish invalid visible equipment, check-digit-only failures and valid repeated evidence under the agreed validator policy. Keep explicit totals independent of which equipment rows are valid. |
| Invalid output | [Generation audit](r37-transfer-mechanisms-2026-12-18.md#what-is-going-wrong-when-a-whole-response-fails) separates parse failures, schema failures and repeated output. | Save exact generation stop reasons, tokens, full parse and schema result, complete-list rates and relation errors. Report both all-bill and paired readable subsets. A data change cannot be credited with a decoding change. |

## 8. OCR and preprocessing confounds

### Ordering and recognition confidence

The [synthetic batch path](../scripts/run_pillar1_validation_batch.py#L824) receives native Paddle lines and then calls [rectangle_order](../src/document_ocr/synthesis/paddle_reflow.py#L76). That helper orders axis-aligned rectangles by y and x and applies a near-row exchange with a 10-pixel threshold. It **renumbers** the output. The caller looks up original confidence by that new index. A permutation can therefore attach a score to the wrong text. It also treats native quadrilateral ordering and bounding-rectangle sorting as interchangeable. Real panel inputs follow the native stored line prefixes.

Applying rectangle sorting to the stored real pages moves 448 Val plus 418 Ext region positions on 63/149 bills and 3,885 positions on 364/600 historical bills. Reapplying it to the 1,285 v3+ training pages moves zero. When the historical and panel sides are resorted, geometry and joint histograms are unchanged, reading coverage of v3+ changes 42.6% → 40.7% and encoder coverage 29.2% → 28.7%. Aggregate real loss changes little in §3. These results argue against the extra sort explaining most of the gap. This experiment cannot reconstruct lost synthetic native ordering by sorting a second time.

I also replayed eight saved single-page examples through Chromium, PDFium, BMP and CPU Paddle with four threads, taking two per scan profile (P1 indices 0001, 0007, 0002, 0098, 0006, 0016, 0004 and 0010). Of 882 regions, 876 text and 869 boxes matched after sorting, compared with 856 boxes before. In 0006, positions 24 and 25 exchange, with native scores around 0.9745 and 0.9933 and saved positional scores 0.9745 and 0.9932. The replay differs slightly from the archived result. The index defect follows directly from the source. Confidence itself is outside the encoder input. Preserve native order consistently or define one common transformation. Keep score and provenance attached to each region through any permutation.

### Physical source and cuts

| First-page width/height within 0.005 of | Historical | Panels | v3+ |
|---|---:|---:|---:|
| A4 | 478 | 112 | 159 |
| US Letter | 71 | 27 | 6 |
| Other | 51 | 10 | 459 |

All 287 panel pages have native OCR records. 285 use the 200 dpi path and two are subject to the 3,500-pixel limit. Synthetic [sampling](../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L3329) couples 155–245 dpi to profile. First pages with at least three recognition scores below 0.95 number 301/600 historical, 69/149 panels, 18/624 v3+ and 23/760 before final selection. The count rule is unaffected by a within-page permutation. This is a confidence discrepancy, **not an OCR error rate**. It could reflect font, vocabulary, document density, rasterization, scanner artifacts and model calibration. Measure fragment loss, merges, splits and substitutions on known synthetic text and a small adjudicated real subset before adding noise. Random typos cannot substitute for OCR behavior.

The [previous exact cache result](r37-model-input-realism-2026-12-19.md#2-the-input-that-must-be-measured) remains valid. It established that replay of the curated records caused no **additional** page cuts. Comparing the original native rows against the curated inputs reveals that **19 pages across 15 Ext bills were already shortened**, all dense D pages. Ext went from 23,965 to 20,779 regions. Use the [whole-region page budget](../src/document_ocr/spatial_inputs/page_budget.py#L118) of 6,140 tokens and document bound of 19,200 at the same point in both pipelines. Check original, curated and actually encoded sequences independently. Tail removal is an observation policy and must be considered when validating answer support. This finding alone does not establish the loss of any particular target.

## 9. A development plan with falsifiable decisions

### The interface to build first

Use the following separations as design requirements for a future change. These are suggestions for a pilot and have not been implemented.

| Layer | What it owns | What may vary or be learned | What must be checked |
|---|---|---|---|
| Shipment | Entities, party roles, references, physical cargo, units, totals, links and policy-relevant absences | Joint business scenarios and product-relevant trade mix | Reference integrity, conservation where required by the scenario, type and unit semantics |
| Communication plan | Which facts the document declares, refers to, repeats or omits, and which plausible alternatives appear | Group membership, scope, order, references, implicit versus explicit relations and carrier conventions | Each mention has a referent or a declared distractor function. Repeating a mention creates no extra shipment fact. |
| Form and pagination | Groups, rows, cells, caption scope, continued groups, repeated headers and previous page state | Conditional form family and relational structure, optional nodes, spanning cells, interruptions | Every requested page has content supporting its function. Preserve group and row identity across a split or permutation. |
| Layout | Page size, writable area, alignment, column sharing, block placement, local widths, font metrics and style | Flow proposals for relative geometry and typography conditional on the plan and physical demand | Feasibility, minimal projection, owner of each coordinate, no silent replacement or unrecorded clipping |
| Observation | Typeset lines, printed fragments, distortions, Paddle regions in serving order, serialized tokens and positions | Correlated capture conditions calibrated on measurement | Record splits, joins, omissions, displacement and budget cuts from the original mention to surviving token spans. |
| Independent acceptance | Derive the target eligible under the evidence policy, check alternatives and compare with intended supervision | Evidence recovery model only if independently checked on audited examples | A valid path from each answer to attributable evidence or an explicit permitted derivation, and a reason for every material omission |

**Example.** One manifest contains two equipment rows with their own quantities, a distinct shipment total, a similar volume column and an agent address. Plan A puts quantities in a table and repeats the total at its foot. Plan B prints both valid equipment IDs and only the shipment total. Plan C interrupts the table with terms and resumes the same row group under a repeated header. A and C should preserve the supported relationships. Under the [consolidated goods policy](../src/document_ocr/labeling_agents/r35_validation_gold.py#L1405), B retains both placement links and omits the unsupported per-container quantities. A competing number can be moved to another column only with a consistent header, unit and scope. The same geometry can then convey a different answer. This distinguishes invariance under harmless presentation changes from necessary sensitivity to meaning.

No field-specific decision should be encoded in JSON emission order, an arbitrary phrase count, one carrier template, a fixed page index or a specific x coordinate. The business constraints and evidence policy are intentionally explicit. Statistical variation belongs in the plan, form and observation models. Learn distributions from permitted sources at the level they support. Use physical constraints for feasibility, not to prescribe empirical percentages. Keep identities for entity, mention, cell, group and page through the pipeline. These identifiers are audit metadata only and must never leak into model inputs.

The validator must be able to disagree with the generator. Match normalized spans plus units, owner, scope, order and competing evidence in the **final** observation. Verify that a proposed relation is unique or permitted even when the value appears elsewhere. Compare clean content, rendered evidence, OCR and bounded tokens. Do not recover a lost relation from hidden scenario IDs or equate mere digit occurrence with support. Serialize independently under the extraction contract. Quarantine contradictions, unresolved ambiguity and policy conflicts with reasons. Audit negatives and accepted examples blind to the intended answer. Track acceptance by scenario and realized difficulty to prevent the gate from selecting only easy bills.

### Determine which component needs training before paying for it

Run the following comparison offline on a common family split. Use historical structural observations for diagnosis without inserting real donor pages into SFT. Retain all failed attempts in the statistics. Match shipment demand and styles across arms, randomize independent seeds separately for planning, placement and capture, and hold the others fixed for each intervention.

| Controlled comparison | Interpretation | Decision |
|---|---|---|
| Replayed feasible reference structure versus that structure after current and revised rendering and OCR | A known relation disappears or a slot perturbation has no intended effect | Repair renderer, coordinate units, capacity, typography or OCR path before fitting anything. |
| Same valid plan with alternative fixed template, free placement and constrained Flow | Some choices are lost only in one branch | Redesign or restrict the branch by declared capabilities. Avoid a random mixture that hides the failure. |
| Reference relations with measured layout versus the same relations with Flow placement, under the same verified renderer | Observed geometry or association worsens only on sampled placements | Improve conditioning or retrain geometry. Check raw proposals and displacement caused by projection separately. |
| Reference plans versus generated plans with the same placement method | Missing combinations or implausible orders arise before placement | Improve the page prior or learn a conditional relation planner. More coordinate training will have low leverage here. |
| Same communication plan and source text with different capture conditions | Correct printed evidence is systematically lost, merged or re-assigned by OCR | Calibrate capture and observation. Do not relabel a clean image as though it survived intact. |
| All upstream checks improve, yet paired extraction stays flat | The proxy missed task importance or another bottleneck dominates | Inspect label ambiguity, budgets, target length, schema constraints, decoding, initialization and optimization before scaling. |

For a quantitative report, count the fraction of changes that move the intended relation in the requested direction at blueprint, HTML, print, OCR and bounded token stages. Also report unintended neighboring changes and infeasible requests. On controls that should be invariant, measure exact preservation. Separate requested from realized role frequencies, transition matrices, blank and rejected attempts, row density, gaps before footers and number of words between an interrupted group and its resumption. Expose both coverage and candidate plausibility. A layer that claims to own a controllable feature must either realize it or return a recorded constraint failure.

### What would justify another SFT run?

1. **Freeze the baseline and an independent split first.** Retain v3+ for exact replay. Hold out source family, carrier and layout lineage across all components, including the page prior, phrase pools and generator selection. Cluster normalized form and OCR fingerprints to catch related IDs. Earlier [template analysis](r37-model-input-realism-2026-12-19.md#template-count-overstates-structural-diversity) found 73 of 80 Jinja holdout examples share a training template ID. A new shipment on a known template is a useful in-family test only. Keep an untouched tranche for confirmation. Val and Ext have been inspected repeatedly and are diagnostic development sets in practice.
2. **Require supervision and pipeline integrity.** Verify every previously identified contradiction on regression cases, including cross-field negatives, page bounds and mixed valid/invalid parents. No unresolved known contradiction in accepted examples. Report counts and uncertainty on a separate blind sample. Test score/text/box identity after permutations. Validate transmission of planned relationships and support in the final bounded input. Measure rejection and replacement cost per accepted example.
3. **Require improvement on named distributions and function.** Compare matched and natural samples against independent historical real draws over multiple neighborhood sizes, both directions, and held-out families. Include similarity to the closest training donor and concentration by source. Track conditional distributions from §§2–8, representation stability across checkpoints, hard-positive and hard-negative pairs and novel combinations. Preserve variety and valid rare examples. Establish practical tolerances from real split variation and intended use before viewing a candidate. A single accuracy, AUC, coverage or distance threshold is inadequate.
4. **Train a controlled pilot only after these checks.** Separate the benefit of correcting supervision from the benefit of changing presentation. Suggested arms are a reproducible current baseline, evidence-corrected baseline, then a 2×2 comparison of party/ownership/typography changes and page/cargo/layout changes on top of corrected supervision. If compute is limited, compare the corrected baseline and combined arm first, then isolate the components if it wins. Keep unique shipment counts, label difficulty, class mix, initialization, batch construction, loss, optimizer, token exposure and decoding matched where possible. Record both examples and source/target tokens at matched evaluations. Different lengths may require separate fixed-update and fixed-token analyses. Use the same initialization artifact to isolate data, then repeat with the intended EVA procedure. Predeclare checkpoints and repeat across seeds.
5. **Score the objective and guard against regressions.** Use overall expanded F1, shared R34 F1 under identical inputs and decoding, parse and schema validity, party pair accuracy, exact ID lists and ownership, agent false positives and negatives, complete parent sets, quantities, units and placement edges. Include long and interrupted documents and the cases where the existing model already succeeds. Use paired document or family bootstrap and report variation across training seeds. Do not average only the cases that parse. A strong pilot improves held-out real outcomes in its predicted slices without sacrificing aggregate results or reliability. Confirm with a fresh matched R34v2 decode on the current references before declaring superiority.

### Scope of the donor-free goal

There are three different objectives. Synthetic-only extractor training is compatible with learning structural priors from existing real examples. Generation without retrieving a real template or donor for each new bill is compatible with a learned distribution over observed forms. Never using any real observation to learn or assess the distribution is a stronger requirement that this evidence cannot justify. More generated rows do not create independent information about never-observed conventions.

No full relabeling of the historical 600 is required for the proposed diagnostics. Use unlabeled OCR and the shared fields already present, and target adjudication at contested relationships. Keep UAE imports as the product objective. A modest independent UAE OCR sample would allow measurement of layout and capture coverage without full MPCI annotation. Only held-out adjudicated examples can validate service accuracy. Until available, report Egyptian transfer and UAE-targeted synthetic stress results separately. Do not fit UAE priors from Egyptian frequencies or make a claim about UAE accuracy.

For another document type the reusable components are relational planning primitives, physical placement, observation, provenance, coverage and controlled evaluation. The transaction model, permissible omissions and derivations, form conventions, conflict resolution and business metrics must be grounded for that type. No present evidence establishes cross-type performance.

## 10. Replay record and limitations

Snapshot reviewed at `f74e2b01e4998b8d7bc0bc41b691503a80bb1e41`. The [previous manifest](r37-model-input-realism-2026-12-19.md#inputs-and-scope) supplies the eight aligned source hashes. Each older synthetic pool contributes 624 rows sampled without replacement with a separately reset NumPy `default_rng(20261219)`, visited in file order. Other sources contribute all 600 + 60 + 89 + 1,488 + 624 + 89 rows. Additional sources used here follow.

| File | Rows | SHA-256 |
|---|---:|---|
| `artifacts/macro-layout-flow-v5/page0-blueprints-v4.jsonl` | 1,870 | `071698243a6aee486f79ee82e62afbbc1565c6e6110b16f5fdce27e8dc35a178` |
| `artifacts/macro-layout-flow-v5/continuation-blueprints-v4.jsonl` | 1,724 | `606981505e09449b178a00399a4eda0bb4a60baccb47d1cbcc758bb68699ffb0` |
| `artifacts/r37-v3plus-tier3-624/raw_batch/batch_records.jsonl` | 760 | `15f7d111b76c3a6c9538b2595acc21d79d2153fd70b89852ec3c16666499aa1a` |

### Historical comparison

Read `artifacts/kie-training/<run>/evaluations/step-<n>/<timestamp>/predictions.jsonl`. Use the unique archive at each specified step. Join `document_id` to `documentId`, take `generated_text` and serialize the current reference compactly. Run directories are as follows.

```text
r34-r64-local-e12-spatial2d-flow-inpaint-ipf12000-v2
r35-r64-local-e10-spatial2d-donor-free-10k-v1
r35-r64-local-e10-spatial2d-donor-free-10k-v30
r36-r64-local-e10-spatial2d-donor-free-10k-flow-pool
r37-v2-prescale-gate-1500-50lc-50b-fg0
r37-v3plus-tier3-624-50lc-50b-fg0
```

Use [shared scoring](../src/document_ocr/training/shared_projection.py#L141) and [task metrics](../src/document_ocr/training/metrics.py#L532) with case sensitivity disabled. For each comparison fix its evaluation mask, resample documents paired 10,000 times with replacement, NumPy seed 20261218 reset per subset. Recompute pooled counts for each component on each sample before averaging the three F1s. Use 2.5th and 97.5th percentiles. Use only field counts for the field-only contrast. These are exploratory intervals conditional on this panel and these trained models.

For the three 10k runs, match train Arrow shards to `dataset-report.json` cache identities beginning `9175e506`, `47bc1d03` and `38c73edc` respectively. Read all four shards in order for each. Sample 1,250 indices per population with `default_rng(20261219)` reset per run. Use cached input IDs, spatial features, roles and pages, decode target labels to count containers, check truncation flags (zero in these samples), and use the same frozen encoder. For the historical extension, use seed 20261220 for 300 balanced 108-bill comparisons with all three additional pools using the same cell counts. R37 and R34 reference figures in §2 use the original draw protocol. Distances use FP32 normalized vectors and squared distance max(0, 2 − 2 dot product). Coverage comparisons use a strict radius. No uncertainty estimate from those repeated draws should be interpreted as independent new data.

### Generator and observation replay

- Use [the batch generation path](../scripts/run_pillar1_validation_batch.py#L92) with base seed 9300000, zero-based document seed increment 17, large-carrier ratio 0.5 and brand swap 0.15. Recover cached linguistic output keyed by `docSeed` from `artifacts/r37-v3plus-tier3-624/llm_cache.sqlite` (line-delimited JSON despite its suffix). Validate with `R35LinguisticOutput.model_validate` and apply `apply_r35_linguistic_output` with the document seed. Check canonical targets. For rendering use the saved manifest targets. No remote linguistic calls.
- Use [the two deployed checkpoints and prior](../scripts/run_pillar1_validation_batch.py#L58) under `artifacts/macro-layout-flow-v5`. Training reports are `trained-v5-pure-cfm/stage1-page0-dit/train_report.json` and `trained-v5-pure-cfm/stage2-continuation-dit/continuation_train_report.json`. Sample together with the original explicit page roles, 24 steps and CFG 1.2 on CPU, seed base + 1000. Compile at document seed + 2000, preserving the original scan profile and theme. Use `P1_####` to map saved train and held IDs to raw index. Targets and HTML metadata agreed on 760/760. Normalized-newline HTML strings agreed on **757/760**, including 425/427 accepted multipage bills. Use paired fresh baselines for interventions, not a byte comparison between the altered and archived runs.
- For §5 use successive Python `random.Random(92038).sample` draws of 48 on sorted accepted large Jinja then boutique Jinja indices, plus all direct. Saved HTML agreement is 47/48, 47/48 and 48/48. Hold template selection fixed. For the positive control replace the four internal cargo boundaries as fractions of the same grid by 0.12/0.21/0.76/0.89 if normalized marks width exceeds 0.16 and 0.205/0.318/0.708/0.862 otherwise. For the hint control toggle upper topology, set first-page region count 337, row hints gutter 0.62, seam 0.56, footer 0.68, empty same-row zone pairs, notify and delivery-agent placement bottom-left and bill number top-left. Preserve logo and stamp geometry. For the type control use font height 0.019, pitch 0.026 and right alignment. These values exercise code paths and are not recommended defaults.
- Source joins for the conditioning audit use historical `real-train.jsonl`, `artifacts/macro-layout-pilot-v1/silver-mining-885.jsonl`, `artifacts/macro-layout-flow-v4/untapped-silver-r33.jsonl` and `artifacts/macro-layout-flow-v4/tail-recovery/recovered-*.jsonl`. OCR provenance uses `lines.parquet`, page metadata and native records in `artifacts/paddle-ocr/filtered-bl-swb-max5-1918-ppocr6-v1` and `artifacts/paddle-ocr/untapped-bl-swb-v4-clipped5-ppocr6-v1`. The browser check used the [repository's persistent Chromium interface](../scripts/run_pillar1_validation_batch.py#L540) in print media on saved `raw_batch/html`. DOM checks and OCR replay were local diagnostics.
- The frozen model setup follows [the earlier alignment and scoring record](r37-model-input-realism-2026-12-19.md#alignment-and-scoring). For loss use `bill_of_lading_extraction_r35_reduced_direct`, the exact step-130 sidecar, correct serialized labels, no extra prefix or suffix, ignored label −100 excluded and EOS included. All reported probes are read-only with respect to the training artifacts. Intermediate tensors, model outputs and DOM measurements were disposable. The repository deliverable is documentation. No production software changed, so no change in software throughput, memory use or production behavior is claimed. No training or software test suite was run for these documentation changes.

The most decision-relevant remaining uncertainty is whether the revised generator improves the learned extraction rule on new real families. The next comparison can separate a failed representation, a failed renderer and an extractor that still fails despite corrected evidence. The current record establishes which interfaces are already defective and where to test that distinction first.
