# R37 model input realism and the evidence for transfer

19 December 2026 · Follow-up to the [assessment cross-check](r37-assessment-cross-check-2026-12-19.md), [controlled input experiments](r37-transfer-mechanisms-2026-12-18.md), [fix audit](r37-v3plus-fix-audit-2026-12-18.md) and [initial investigation](r37-independent-audit-2026-12-18.md).

## Decision

**I would fund a controlled synthesis pilot before another scale run.** The current generator leaves measurable holes in how a bill communicates ownership, boundaries and row relationships. The shape of those holes is now specific enough to design a test. They coexist with some plainly contradictory supervision. Even an unlimited number of draws from a mechanism that always orders two blocks the same way cannot teach the reverse case through that mechanism.

The clearest new result concerns nearby identifiers. Among nearby pairs selected from the accepted v3+ bills with one ID on the shipper and the other on the consignee or first notify party, **209 of 210** showed the shipper first. On real bills **13 of 66** did. A small classifier trained to decide whether two candidates belong to the same party learned a rule that worked on held-out synthetic bills and often grouped two different parties’ IDs together on real bills. Giving that classifier both presentations of each training pair reduced real false positives from **61 to 11**. On the actual extractor, correct first IDs largely survived while correct complete lists fell sharply. [Definitions, controls and limits](#4-a-test-of-ownership-that-changes-only-presentation).

The second result concerns the measurement itself. With equal sample sizes and a matched mix of page counts and container counts, v3+ training covered **88.6%** of neighborhoods in its synthetic holdout and **33.0%** in real evaluation, measured in the frozen encoder. Historical real training data covered **70.5%** in the same real evaluation. A view using only token shape, position and boundary roles gave the same ordering. These percentages describe how often a sufficiently close example exists under a defined representation. **They have no conversion to F1 or a percentage of the project completed.** [Measurements](#3-what-the-encoder-inputs-show).

The third result concerns the next investment. Removing token contributions associated with ten stock clauses from a vocabulary comparison did about as much as removing the same number of randomly chosen tokens. The earlier intervention with two stock phrases also moved few measured decisions. Keep testing boilerplate where it competes with an answer, displaces a field, predicts occupancy or interrupts a table. A rewrite chosen just to fool the source classifier would be a weak first bet.

### How to use this report

- [Section 1](#1-which-claims-have-been-verified) separates previous experiments, current checks and recommendations.
- [Sections 2 and 3](#2-the-input-that-must-be-measured) define and test a model-facing realism assessment.
- [Sections 4 and 5](#4-a-test-of-ownership-that-changes-only-presentation) trace particular missing decisions through source, final OCR and checkpoint behavior.
- [Section 6](#6-distance-to-the-performance-goal) measures the outstanding performance gap. [Sections 7 and 8](#7-how-to-change-the-synthesis-process) propose a scalable generator design and a controlled decision about scaling.
- [Section 9](#9-replay-record) lists sources and replay details. All new work here was diagnostic. No production code, stored datasets, checkpoints or training recipes changed. The only classifiers fitted were small, disposable CPU diagnostics.

## 1. Which claims have been verified

The earlier two assessments partly draw on one another and the same 624-document run. Agreement between reviewers is useful for source interpretation. Independent evidence here comes from the actual accepted examples, predictions, interventions and additional historical bills.

| Prior observation | Evidence and its limits |
|---|---|
| VAT duplication | [Source and accepted rows](r37-assessment-cross-check-2026-12-19.md#two-corrections-to-the-code-interpretation) show a conditional reuse path. The uniqueness key is the typed pair within a party. There are zero duplicate typed pairs in 624 targets. Among 53 TIN/VAT comparisons, six match literally and ten **additional** pairs match after punctuation removal. Four cross-type literal matches occur on the real panels, none TIN/VAT. My earlier wording about legitimate overlap needs narrowing. The references contain overlap. They do not authenticate each instance or justify a particular country/type rule. The predicted exact duplicate issue is real. Its origin in this specific reuse branch is unproven. |
| Delivery agent | [Common parseable bills](r37-v3plus-fix-audit-2026-12-18.md#delivery-agent) have 71 → 53 → 60 correct presences among 74 positives and 3 → 22 → 11 false positives among 46 negatives. Training prevalence barely changes, 706/1,488 → 297/624. [Fixed-model edits](r37-transfer-mechanisms-2026-12-18.md#what-changes-the-actual-model) change wrong forced decisions on 86 captioned positives at step 130 from 33 to 41 when the title is blanked and to 32 with a standard title. The evidence supports testing the joint effects of location, caption, occupancy and nearby offices. An optimal 60–65% prevalence has never been established. |
| Boilerplate | The text discriminator really separated sources. The [controlled comparison](r37-transfer-mechanisms-2026-12-18.md#what-changes-the-actual-model) appended two clauses or equal-token paraphrases in the same boxes at step 130. Zero of 149 real agent decisions crossed the strict wrong threshold **between those variants**. Ties and margins can change. This tests next-token preference with a known prefix. It cannot certify free generation, long interruptions, natural page reflow or every phrase. See the new token exclusion test below. |
| Counterfactual improvements | [The reported counts and adversarial checks](r37-v3plus-fix-audit-2026-12-18.md#direct-scoring-counterexamples) establish a gain on a particular probe, 27/88 → 48/88 with the nuisance axis included. Only 31 source bills contribute. The first 13 Val rows account for 19 of 21 net gains. Wrong types, quantities under the wrong parent and extra seals can pass. Neither an unbiased transfer estimate nor causal attribution to a training edit follows. |
| Equipment checks | [Five cases traced through the OCR](r37-v3plus-fix-audit-2026-12-18.md#a-specific-missing-branch-explains-all-five-non-nested-differences) show exactly why the printed aggregate exceeds retained placements. Two candidates are visibly malformed and three fail only the check digit after permitted formatting normalization. Assigning check-digit enforcement to a serving component is a product contract decision. Test raw extraction and the complete validated result separately if that design is chosen. Preserve independently supported totals and handle invalid dependent links explicitly. |
| A common weakness in the generator | Measured order, conditional layout and wrapping gaps plus fixed-checkpoint input edits make this a well-supported design diagnosis. They do not establish which changes in the training data caused how many lost points. Distinct bill counts, repetitions, initialization examples and the generator changed together. A new matched training comparison is needed. |

In particular, one can already demonstrate **a cause of a specific response**. Joining two regions known to be one company changes exact names from 12/20 to 18/20. Splitting a known single-region name creates 31/99 early-close preferences. Correct owner hints yield exact singleton lists on 73/83 vs 44/83 unchanged and 52/83 with generic prefixes, yet 0/17 exact multiples in all arms. Changing volume notation recovers three misplaced quantities. Moving an interposed contract page at fixed total token length recovers 7/13 → 13/13 equipment links on V23 and fails to repair V27. These tests used knowledge of the answers. They establish sensitivity on the selected inputs. [Detailed controls](r37-transfer-mechanisms-2026-12-18.md#what-changed-when-i-edited-the-input-and-kept-the-checkpoint-fixed).

## 2. The input that must be measured

### Encoder replay

The relevant object is the **ordered sequence that reaches the encoder**. For this run that consists of `input_ids`, `attention_mask`, `spatial_features`, `spatial_pages` and `spatial_roles`. The target is a separate supervision channel. I would compute the definitive screen on the output of the training preprocessor.

1. [Training data construction](../src/document_ocr/training/data.py#L433) uses the `pages` regions in native Paddle order with the resolved empty prefix and suffix. [Character layout](../src/document_ocr/training/spatial_alignment.py#L121) writes a page header, LF and regions separated by LF, with two LFs between pages. Coordinates are normalized by page dimensions. The current [configuration](../configs/training/experiments/r37_v3plus_tier3_624_fg0_local.yaml#L22) does not append rounded coordinates to token text.
2. [Subtoken alignment](../src/document_ocr/training/spatial_alignment.py#L277) uses character offsets to interpolate horizontal edges and center. It retains the full region width, height, normalized log sizes, vertical edges and center. Previous-region changes in left, top and relative height and a shared-line indicator complete the 14 features. A shared line requires vertical overlap of at least half the shorter height. The first region resets the deltas. A token crossing a boundary needs the [actual offset logic](../src/document_ocr/training/spatial_alignment.py#L410).
3. [Spatial embeddings](../src/document_ocr/training/spatial_embeddings.py#L93) include raw values plus eight sine and cosine bands per feature, with frequencies π times powers of two through 128. [Hybrid page encoding](../src/document_ocr/training/spatial_embeddings.py#L145) combines page anchors through a shared 5+ anchor with continuous depth, relative position and first/last information. The 238 geometric, 64 page and 32 role components feed the projection. The configured 1,001 discrete bins belong to another path. A newline or page header can carry role/page information even with zero box features. Padding and special tokens are treated separately.
4. Page budget is 6,140 tokens, document bound 19,200. Collect page cuts *before* producing the training cache. The aligner has a separate `page_clipped` flag. A short enough post-cut sequence by itself cannot certify preservation. The [collator](../src/document_ocr/training/collator.py#L66) pads for batching.

Replaying all 624 train, 60 Val and 89 Ext examples gave **773/773 exact matches** to the five cached fields, including geometry. No page was cut during that replay. Regions with no associated tokens were empty strings in this check (4/109,813 train, 7/9,584 Val, 45/20,779 Ext). The broader replay used 4,198 original records and 600 perturbed copies. No additional page cuts occurred during alignment. The [later native OCR comparison](r37-synthesis-root-causes-and-flow-2026-12-19.md#physical-source-and-cuts) found 19 already shortened pages across 15 Ext bills before this step.

### Demonstrated blind spots of the existing screen

The [screen](../scripts/screen_r35_realism.py#L79) is a useful diagnostic. Its coordinates describe page zero only. The 16 features include character lengths and the fraction of uppercase lines. The latter uses joined text. Its adjacent top-coordinate threshold of 0.008 disagreed with the aligner's overlap rule on 2,276/16,456 first-page adjacencies in Val + Ext and 7,018/65,981 in train, including empty regions. Of those, 2,113 and 6,502 respectively were positive only under the screen rule.

- Later pages account for 218,082/399,824 input tokens in Val + Ext and 606,778/1,293,331 in v3+ train. Among later-page **region** tokens, height below 1% of page height occurs on 166,982/203,534 and 328,340/559,604 respectively. A frequency difference is a place to investigate typography, OCR segmentation and page function. It is not a request to shrink all fonts.
- On Val `doc_27a8ec22`, Ext `doc_0028c9ae` and Ext `doc_0e8618e0`, I shifted both horizontal box edges by four pixels in first-page regions 24, 3 and 4 respectively, zero-based. Page widths were 1,656, 1,653 and 1,653. All 16 feature values stayed exactly equal and text was unchanged. Feeding the aligned tensors through the trained step-130 spatial module changed 24/1,418, 9/1,598 and 42/1,017 BF16 residual vectors. The L2 difference divided by the original norm on affected vectors was 6.26%, 5.51% and 4.80%. These are representation changes. No loss of extraction accuracy is inferred.
- [Full-file AUC](r37-v3plus-fix-audit-2026-12-18.md#a-second-look-at-realism) was 0.8854 for v2 and 0.8802 for v3+ on the spatial screen. Masked text reached 1.0000 on both and on v3+ Egypt. That detects origin strongly. It gives little guidance on which source differences cost a correct answer.

## 3. What the encoder inputs show

### What to measure

Separate four questions. Does a synthetic observation resemble plausible real observations? How much real variation has a nearby synthetic example? Is the distribution balanced or dominated by copies? Is the desired answer justified and learned? This separation builds on [Naeem et al. on density and coverage](https://proceedings.mlr.press/v119/naeem20a.html) and [Alaa et al. on fidelity, diversity and authenticity](https://proceedings.mlr.press/v162/alaa22a.html). The feature design and experiments below are specific to this repository. No paper establishes a cutoff for this task.

For a concrete measurement, define a neighborhood for each reference bill. Its radius is the distance to the third nearest **other** reference bill. A reference bill is covered if at least one candidate is strictly inside that radius. A common form has near neighbors and a tighter tolerance. An isolated bill can have a large radius, so report those separately when reviewing outliers. One candidate can cover multiple bills. This is coverage of a finite panel in a specified representation. It is not a classification of a document as genuine.

Use equal sizes when comparing generators. A larger candidate file gets more chances. Also track the reverse question, the fraction of generated bills landing inside any real neighborhood, and density, the average number of real neighborhoods hit per candidate divided by k. Density may exceed one. These measure different properties. Avoid rejecting an individual sample simply for being outside a real neighborhood. That would reward copying forms and penalize valid new UAE scenarios.

For a global comparison I also computed the squared maximum mean discrepancy (MMD²) using a Gaussian kernel, following [Gretton et al.](https://jmlr.org/papers/v13/gretton12a.html). It compares average similarities within and between sets. Within-set diagonals are excluded. The estimate can be slightly negative. The stratified draws here make it a descriptive statistic. No hypothesis test or equivalence claim is attached.

### Five views used in the replay

Each record has one vector per view. This gives bills equal weight, even though token frequencies inside each bill reflect length. The first four histograms use nonpadding region tokens only, roles 3–6. Page membership in these histograms is first vs later. The encoder receives the full sequence including headers and separators before pooling.

| View | Definition | Main sensitivity and blind spot |
|---|---|---|
| Token IDs | Full 262,144-entry vocabulary histogram, exact IDs, sparse, no hashing | Captures wording, geography, number formats and OCR artifacts. Misses order and ownership. |
| Geometry | Histogram of page class × 8 × 8 interpolated center positions, plus page class × 12 × 12 normalized log width and height | Captures occupancy and size. Ignores which field is there. |
| Reading order | Page class × horizontal and vertical region deltas × shared-line flag, plus page class × four region boundary roles | Captures reading transitions and splits. Misses which words move. |
| Shape and position | Six token shapes crossed with page class and center bins, plus shapes crossed with page class and boundary roles | Recognizes where numbers, capitals and punctuation occur, with limited reliance on identity. |
| Frozen encoder | Step-130 final encoder hidden states, mean over the same region tokens in FP32, unit-normalized, dimension 640 | Incorporates context and the trained spatial path. The checkpoint has seen v3+ train and pooling can dilute a rare critical error. Freeze this lens across candidate generators and cross-check with another model before adopting it. |

For a histogram divide by the number of included tokens and take elementwise square roots. Concatenate a view's two blocks with equal weight and normalize. Use Euclidean distances throughout. The shape code uses the vocabulary token after removing leading `▁` and stripping whitespace, in order empty, digits, uppercase alphabetic, other alphabetic, non-alphanumeric only, remaining mixed. Center and log-size bins are uniform over [0,1] with endpoints capped. Delta cut points are −0.25, −0.05, −0.005, 0.005, 0.05 and 0.25 using NumPy left insertion. These choices give interpretable coarse diagnostics. They are exploratory measurement parameters, never generator requirements.

### Balanced comparison against historical real OCR

For each of 300 draws use 108 historical real bills as reference A. Draw a disjoint historical real control B and 108 from every other candidate pool. Match exactly on page count (1, 2, 3+) crossed with number of target containers (0, 1, 2+). Fixed counts by cell in that order are **9, 12, 12 / 3, 18, 23 / 0, 12, 19**. These are simultaneous availability limits, including a split of the historical 600. Only that shared count is read from existing labels for balancing. No new labeling is required. Strictly input-only deployment can use pages and observable equipment-like occurrence bins, with the detection errors separately measured. Run an unrestricted comparison too, since conditioning can hide a poor mix.

Median coverage is shown in percent with k = 3. The two R34 synthetic pools are comparison instruments. The old template pool can share donors with the historical reference. The synthetic training objective remains donor-free.

| Candidate | Token IDs | Geometry | Reading order | Shape and position | Frozen encoder |
|---|---:|---:|---:|---:|---:|
| Historical real B | 88.9 | 88.9 | 88.9 | 88.9 | 88.9 |
| Real Val + Ext | 79.6 | 79.6 | 80.6 | 79.6 | 75.9 |
| R34 template synthetic | 57.4 | 79.6 | 84.3 | 73.1 | 82.4 |
| R34 Flow inpaint | 35.2 | 58.3 | 69.4 | 46.3 | 63.0 |
| R37 v2 | 9.3 | 43.5 | 44.4 | 37.5 | 30.6 |
| R37 v3+ | 9.3 | 40.7 | 42.6 | 35.6 | 29.2 |
| v3+ EG tag | 13.0 | 42.1 | 44.4 | 39.8 | 30.6 |
| v3+ AE tag | 7.4 | 39.4 | 41.7 | 35.2 | 28.7 |
| B with OCR regions shuffled within page | 88.9 | 88.9 | 0.0 | 88.9 | 38.9 |
| B reduced to one repeated bill per cell | 18.5 | 18.5 | 18.5 | 19.4 | 18.5 |

The real-vs-real number is an empirical reference under this protocol. A universal 100% pass requirement would fail normal independent samples. EG selection narrows some gaps. It leaves large differences in these data. Geography, template lineage, anonymization, carrier, language and page function remain confounded. The historic and new synthetic pools differ in many respects. The table cannot assign the advantage to one technique or establish how much training benefit it generated.

| View | Historical B, 2.5–97.5% draw range | Real panels, range | v2, range | v3+, range | Median MMD² for B / panels / v2 / v3+ |
|---|---:|---:|---:|---:|---:|
| Token IDs | 77.8–96.3 | 69.4–90.7 | 3.7–15.7 | 3.7–16.7 | −0.0008 / 0.0063 / 0.0579 / 0.0575 |
| Geometry | 79.6–96.8 | 69.0–88.0 | 32.9–53.7 | 31.0–49.1 | −0.0016 / 0.0101 / 0.0382 / 0.0437 |
| Reading order | 79.6–96.3 | 71.7–88.0 | 36.1–52.8 | 35.6–50.9 | −0.0033 / 0.0090 / 0.0489 / 0.0576 |
| Shape and position | 79.6–96.3 | 68.5–88.9 | 29.6–47.2 | 26.4–45.4 | −0.0017 / 0.0101 / 0.0479 / 0.0520 |
| Frozen encoder | 79.6–95.4 | 64.8–85.2 | 20.8–38.0 | 19.4–37.0 | −0.0025 / 0.0337 / 0.0452 / 0.0444 |

Ranges show sampling sensitivity **within these files**. Draws reuse bills, related forms and many of the same EG examples. They are not independent population intervals. R37-v2 and v3+ look much more alike here than the change in their measured F1 would suggest. Mean differences and local holes can disagree. For example, pooled encoder MMD² hardly changes between these generators.

**Checks against misleading success**

- With k = 1 / 3 / 5 the frozen encoder gives 39.8 / 75.9 / 89.8% coverage for the real panels and 8.3 / 29.2 / 44.4% for v3+. For shape and position the corresponding results are 39.8 / 79.6 / 93.5% and 12.0 / 35.6 / 51.4%. The absolute percentages depend on k. The large difference persists.
- Deliberately destroying reading order keeps text and its own box together, then reindexes regions and reruns the aligner. Three views miss the damage entirely at the displayed precision. Reading-order MMD² jumps to 0.6949. This extreme control tests the detector, without asserting a natural frequency for shuffled bills.
- Repeating the first sampled real bill in each occupied cell produces median encoder density 1.005 against 0.997 for ordinary B, while coverage collapses to 18.5%. Perfectly plausible individual bills can be a poor dataset. Check near copies, source IDs, structural family repetition and effective diversity alongside fidelity.
- Of 310 distinct source IDs in the sampled R34 template pool, 273 match historical real IDs. Removing all 273 from the real reference pool leaves 327. Rebalancing without the AE/EG subgroup constraints gives 135 bills per draw. Median geometry / reading / shape / encoder coverage remains 75.6 / 78.5 / 67.4 / 74.8% for R34 templates vs 37.8 / 45.2 / 30.4 / 22.2% for v3+. Related families can remain. This is a sensitivity check against exact donor overlap.

### Why the synthetic holdout is encouraging and insufficient

Repeat with 88 per group, now measuring coverage of real Val + Ext and of the v3+ synthetic holdout in turn. Use **9, 10, 7 / 5, 24, 21 / 0, 7, 5** per cell, again determined by availability. Use the same candidate draws for both references. The 88 eligible synthetic holdout bills recur throughout this comparison. Radii are defined within each reference separately.

| View | Real reference covered by historical real | Real by v2 | Real by v3+ | Synthetic holdout by v2 | Synthetic holdout by v3+ |
|---|---:|---:|---:|---:|---:|
| Token IDs | 73.9% | 10.2% | 9.1% | 87.5% | 85.2% |
| Geometry | 83.0% | 70.5% | 62.5% | 90.9% | 90.9% |
| Reading order | 83.0% | 61.4% | 56.8% | 90.9% | 92.0% |
| Shape and position | 78.4% | 51.1% | 47.7% | 86.4% | 86.4% |
| Frozen encoder | 70.5% | 36.4% | 33.0% | 87.5% | 88.6% |

For the last row, the real-reference draw ranges for historical real and v3+ are 61.4–83.0% and 25.0–42.0%. The synthetic-reference v3+ range is 79.5–95.5%. A normal holdout from this pipeline tests whether the extractor works within that generator. The earlier [step-130 free generation](r37-v3plus-fix-audit-2026-12-18.md#free-generation-on-the-new-synthetic-holdout) scored 0.9102 on all 89 synthetic vs 0.7933 on all 149 real. The two F1 scores were measured separately from this neighborhood test. They do not calibrate its scale.

### How much does sample count alone buy

Fix all 149 real bills as reference. Allow the natural mix of each candidate pool. The entries are the **exact expected** percentage covered under a uniform draw of n distinct candidates from each existing file. For a neighborhood with h hits in a pool of N, the probability of missing it is the product over j from 0 to n−1 of max(0, 1 − h/(N−j)). Average one minus that product over reference bills.

| View and pool | 30 | 60 | 120 | 240 | 480 | 600 |
|---|---:|---:|---:|---:|---:|---:|
| Encoder, historical real | 38.0 | 54.4 | 69.8 | 81.5 | 89.7 | 91.9 |
| Encoder, R34 Flow | 29.5 | 43.0 | 56.7 | 69.1 | 79.8 | 82.7 |
| Encoder, v2 | 11.8 | 17.3 | 24.1 | 32.1 | 41.0 | 44.0 |
| Encoder, v3+ | 10.7 | 15.7 | 22.1 | 29.3 | 36.7 | 39.2 |
| Shape and position, historical real | 42.9 | 61.1 | 76.2 | 85.3 | 89.5 | 89.9 |
| Shape and position, v3+ | 19.0 | 28.1 | 37.7 | 46.5 | 53.7 | 56.0 |

At equal n = 600, R37-v2 and v3+ are fairly close. With all 1,488 v2 bills the encoder figure rises to 55.0%, with all 624 v3+ bills it is 39.6%. This is a material reason to control the number of distinct examples. It says nothing about a ceiling beyond the available pools. Under the reverse check, 65.4% of all v3+ candidates are inside at least one real encoder neighborhood vs 85.2% of historical real. The geometry figures are 87.3% and 90.0%. Many v3+ candidates are geometrically plausible while concentrating on a narrower set of real cases.

### Boilerplate exclusion test

The [lower clause pool](../src/document_ocr/synthesis/direct_layout/engines/jinja_template_engine.py#L445) and [extra clause pool](../src/document_ocr/synthesis/direct_layout/engines/jinja_template_engine.py#L547) contain ten strings. Build the union of their contiguous 24-character uppercase ASCII alphanumeric substrings after stripping punctuation and spaces. Search each serialized page separately with the same normalization, map matches back to character spans and exclude every overlapping region token **from the histogram only**. Check exact equality of the re-encoded IDs first. Use the same test for every source. This includes shared fragments of natural maritime language. It is deliberately broader than requiring a full synthetic string, and cannot locate all legal text.

| File | Bills with any match | Excluded region tokens / total |
|---|---:|---:|
| R34 historical real | 554/600 | 19,227/1,106,537 |
| Val + Ext | 135/149 | 4,156/367,787 |
| v2 | 1,463/1,488 | 98,408/2,950,767 |
| v3+ | 611/624 | 42,021/1,175,812 |
| v3+ held | 86/89 | 6,091/158,494 |

Use the same 108-bill draws. For a placebo, exclude the identical **number** of uniformly sampled region tokens without replacement independently per document. Recompute the real bandwidth separately per view. For v3+, median token MMD² goes from 0.0575 unchanged to 0.0561 with matching tokens excluded and 0.0562 with random tokens excluded. Median coverage goes 9.3% → 8.3% and 8.3%. The median of paired MMD² changes between the two exclusions is −0.0001 (draw range −0.0007 to +0.0006). Median paired coverage difference is −0.93 points (−3.70 to +1.85). Differences of medians and medians of differences can differ. Val + Ext MMD² stays near 0.0063.

This leaves a large vocabulary gap. A rare phrase can still drive perfect source classification with little effect on an aggregate distance. This calculation tests neither the original TF-IDF discriminator nor the effect of deleting content on the extractor. Use three separate tests for ordinary wording, spurious correlations with the answer, and page disruption. [The previous agent study](r37-transfer-mechanisms-2026-12-18.md#what-is-genuinely-distinctive) found that fewer stock clauses predict delivery-agent presence with AUC 0.787 in v3+ vs 0.561 on real bills. Source code budgets fewer clauses as that block grows. Preserve plausible space constraints and deliberately include both occupancy outcomes at comparable density. Changing phrases alone leaves the correlation intact.

### Does distance predict real errors

For each of the 149 real bills take mean Euclidean distance to the three nearest documents in the corresponding **full** synthetic training file. Use the same v3+ step-130 encoder for all comparisons. From the saved constrained responses calculate per-bill error as 1 minus aligned field F1, including malformed generations. Report partial rank correlations controlling for input token count, page count, container count and Val vs Ext. Rank columns with average ties, regress ranked distance and error separately on an intercept and ranked controls, then correlate residuals. Numbers in brackets use 3,000 paired document resamples within Val and Ext, recomputing ranks and regressions.

| Checkpoint | Token IDs | Geometry | Reading order | Shape and position | Frozen encoder |
|---|---:|---:|---:|---:|---:|
| v2-186 | 0.130 | 0.095 | 0.010 | 0.077 | 0.256 [0.098, 0.406] |
| v3+-130 | 0.237 | 0.121 | 0.011 | 0.050 | 0.302 [0.143, 0.440] |
| v3+-195 | 0.083 | −0.028 | −0.030 | −0.038 | 0.213 [0.050, 0.355] |

Unadjusted encoder correlations are 0.139, 0.186, 0.108 respectively. On the common 120 parseable cases the adjusted estimates are 0.228, 0.280, 0.166. Using one or ten neighbors gives adjusted all-bill results of 0.263 / 0.239, 0.308 / 0.294 and 0.194 / 0.230. At 130 the adjusted token-ID interval is [0.076, 0.372]. It spans zero at the other two steps. The intervals for the other three views span zero at all three steps. Repeated forms, many exploratory comparisons and reuse of the same real documents limit inference. The three checkpoints are dependent. The representation was learned using v3+ training. No out-of-sample predictive model of future training gains was validated here.

**Use distance to select bills to inspect.** A reading-order metric correctly detects severe scrambling yet does a poor job ranking ordinary real extraction errors. A moderate correlation with individual difficulty cannot tell how much a generator change will improve a training run. Even perfectly matched inputs can have the wrong labels. [Domain adaptation theory](https://proceedings.mlr.press/v9/david10a.html) gives general reasons to avoid transfer guarantees from unlabeled similarity alone.

## 4. A test of ownership that changes only presentation

### The order gap survives three different tests

First, [the renderer](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L5887) builds a role dictionary in shipper, consignee, notify, forwarding order. The [outer loop](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L5912) iterates those entries. The inner loop traverses IDs and [appends to the description or rider](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L6007). Phrasing and destination vary. Within a common stream there is a strong ordering constraint. Other placements and OCR can still change observed order.

Second, an **input-only** test finds a direct consequence on both the historical 600 and the current panels. Uppercase each OCR region. Require a match to the second expression below in that region, then collect each match to the first in printed order. Within a page count opposite captions up to four region indices apart, including pairs in one region ordered by character offset. Count the bill once by which directions exist anywhere.

```text
(?<![A-Z])(IMPORTER|EXPORTER)(?![A-Z])
\b(?:ID\w*|TAX|VAT|TRN|TIN|REG\w*|NO|NUMBER|CODE)\b|\d{5}
```

| Pool | Exporter first only | Importer first only | Both | Neither |
|---|---:|---:|---:|---:|
| Historical real 600 | 31 | **302** | 31 | 236 |
| Val 60 | 5 | 27 | 4 | 24 |
| Ext 89 | 3 | 39 | 6 | 41 |
| v2 | 385 | 0 | 0 | 1,103 |
| v3+ | 150 | 0 | 0 | 474 |
| v3+ EG subset | 38 | 0 | 0 | 91 |
| v3+ held | 22 | 0 | 0 | 67 |

These counts establish caption order. Ownership needs a separate check. The test can count registration phrases and miss alternate languages. It uses no R35 ID labels from the 600. Restricting the new pool to Egypt-destination metadata does not recover the reverse order. A previous [different test using only gold singletons and literal values](r37-transfer-mechanisms-2026-12-18.md#how-i-isolated-order) found the same directional gap.

There is an association with deterioration. Use the 120 bills that parsed in all three constrained runs. Of those with an eligible singleton shipper, consignee or first notify, 52 importer-first-only bills have 97 singleton roles. The remaining 59 have 117. Counts in order are v2-186, v3+-130 and v3+-195.

| Group | Exact lists | Overfilled | Overfilled with another party's distinct value |
|---|---:|---:|---:|
| Importer-first only | 75 → 50 → 49 | 3 → 25 → 29 | 2 → 12 → 16 |
| Other | 85 → 71 → 68 | 3 → 16 → 15 | 1 → 6 → 3 |

The excess change in overfill from v2 to 195 in the first group relative to the other is +16.55 percentage points. For wrong-owner overfill it is +12.7 points. Paired resampling by bill within groups gives approximate 95% ranges of +5.4 to +27.8 and +3.9 to +22.2 points respectively. At 130 those ranges are +0.7 to +22.4 and −1.4 to +14.0. Use the ratio of role counts to eligible roles in each resample, 10,000 draws with seed 42. Forms, corridor details, number shapes and other cues co-vary. This association is not a randomized treatment.

### Third test using an exact role and a controlled learner

The question is deliberately narrow. **Given two distinct nearby printed ID candidates, should they be assigned to the same party role?** A correct answer to this binary question is symmetric in the two candidates, even though OCR order can carry useful evidence for a complete document. The test supplies candidates using gold. It does not evaluate detection, valid types, output syntax or multi-step extraction.

- Consider shipper, consignee and first notify as **three distinct roles**. Normalize each reference ID to uppercase ASCII alphanumerics for identity. Drop a value shared across roles. Find the first bounded literal occurrence per value per region, after stripping and uppercasing the target literal. The flanking characters cannot be A–Z or digits. Form same-page pairs of different normalized values up to four regions apart. Choose one per bill by minimum gap, then earliest page, earlier region and character offset, then later region and offset. Allow a common region. Count a positive when the roles coincide.
- In the selected training examples there are 89 positives among 311 v3+ pairs. The 222 different-role pairs comprise 178 shipper then consignee, 31 shipper then notify, 12 consignee then notify, one consignee then shipper. On real bills ten of 78 are positives. The 68 negatives comprise 45 consignee then shipper, eight notify then shipper, 11 shipper then consignee, two shipper then notify and two consignee then notify. This gives the 209/210 vs 13/66 contrast in the introduction. Merely seeing an importer-like phrase first is a tempting hint that the next number might describe the same party in training.
- Replace that candidate's exact literal in its own uppercase region with `MASK`. Use the set of runs matching `[A-Z]{2,}`. Make separate binary channels for words in the earlier region, words in the later region and their intersection. No role labels, geometry, target counts or neighboring context enter those features. Other printed text can remain. Fit a logistic regression on synthetic pairs using an intercept, default L2, C = 1 and at most 1,000 iterations. Score the untouched real and heldout candidates.
- For the treatment, fit the classifier on the same pairs with both presentations, swapping the earlier/later feature channels and preserving the label. Use C = 0.5 to preserve total loss weight relative to regularization. Both fits see the same underlying values and examples. No real label enters fitting. This manipulates only a small classifier. It does not change the supplied OCR or train the seq2seq model.

Brier score is the mean squared error of the probability of same ownership. Lower is better. TP and FP use probability at least 0.5. The interval is for treatment minus original Brier score, sampled over bills with the two results kept together.

| Train → evaluate | Positive / all | Brier, original → both orders | TP | FP | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| v3+ → held | 17/43 | 0.0796 → 0.0875 | 14 → 12 | 1 → 0 | [−0.043, +0.054] |
| v3+ → Val | 4/35 | 0.6616 → 0.0910 | 4 → 4 | 27 → 4 | [−0.713, −0.428] |
| v3+ → Ext | 6/43 | 0.7106 → 0.1202 | 4 → 3 | 34 → 7 | [−0.716, −0.454] |
| v3+ → both real | 10/78 | **0.6886 → 0.1071** | 8 → 7 | **61 → 11** | [−0.678, −0.487] |
| v2 → both real | 10/78 | 0.6055 → 0.0829 | 7 → 9 | 57 → 11 | [−0.620, −0.427] |

I used scikit-learn 1.7.2 `DictVectorizer` and `LogisticRegression` with default solver, paired bootstrap of the per-bill Brier differences with 10,000 draws, NumPy seed 20261219 reset per comparison. The v2 fit uses 808 pairs including 143 positives. Changing only the evaluation order of the two channels flips 58/78 real binary decisions with the original v3+ fit and zero after symmetric training. The latter is expected from the symmetry of the fit. Its **transfer to the original real presentation**, including the lost positive and remaining false positives, is the useful result.

**Robustness and a necessary qualification**

- Excluding pairs within a single region gives v3+ real 0.7048 → 0.1078 on 77 bills. Grouping consignee and notify as one commercial side instead gives 0.6633 → 0.1080 on 88. Both analyses change eligibility.
- At original C = 0.1 and 10, with treatment C halved, exact-role Brier goes 0.4404 → 0.1028 and 0.7462 → 0.1719. At 0.1 the treatment predicts zero of ten real positives at threshold. Always predicting different roles has Brier 10/78 = 0.1282. Predicting the real panel's prevalence as a constant would give about 0.1118 using information unavailable at training. The treatment removes a very damaging rule. Its residual score is close to this weak constant benchmark and is far from complete role assignment.
- Both synthetic versions exhibit the effect. This implicates a shared shortcut and does **not** isolate the v3+ regression. The larger share of multiple-ID roles (265/2,966 → 283/1,229), a [new concentration of nine-digit TINs on multiple-ID shippers](r37-assessment-cross-check-2026-12-19.md#the-combination-that-changed), reduced sample diversity and different exposure can interact with it. An invariant classifier on masked words is neither a proposed production extractor nor a reason to randomly permute whole documents.

### Check against actual generated lists

Take the 68 different-role real pairs from the exact-role test. Of those, 53 bills parse at all three checkpoints. Within the two selected roles, retain those with just one true ID, yielding 93 role decisions. Compare the entire predicted list with the reference using case-insensitive typed values. Detect the selected other value separately by normalized alphanumeric equality.

| Observation on these 93 roles | v2-186 | v3+-130 | v3+-195 |
|---|---:|---:|---:|
| First typed ID correct | 68 | 66 | 63 |
| Entire list correct | 68 | 48 | 42 |
| More than one ID returned | 2 | 23 | 28 |
| Selected other ID in first position | 2 | 2 | 2 |
| Selected other ID in later positions | 1 | 11 | 8 |

In the subgroup where the second classifier corrected a false positive of the first, 38 jointly parseable bills have 65 singleton roles. Their correct first entries go 50 → 48 → 46 while exact lists go 50 → 35 → 31. This is post-selection on a diagnostic and unsuitable for estimating impact. The unselected 93 already show the central issue. For many roles the extractor finds the right number and **continues past the right stopping point**. It also makes first-item errors and misses genuine multiples. A hard cap would hide those costs.

This complements the [previous fixed-checkpoint intervention](r37-transfer-mechanisms-2026-12-18.md#how-i-isolated-order). Holding each owner and reference prefix fixed, exchanging two complete regions put that owner's evidence first or last. At 130, errors were 37 vs 16 among 83 singleton decisions. At 195 they were 42 vs 15. Swapping coordinates alone produced little net movement. Explicit correct role cues helped. That is stronger evidence about the extractor's current behavior than any proxy classifier. The new comparison shows how easily the existing training distribution rewards the wrong rule.

## 5. What the layout generator actually varies

### Template count overstates structural diversity

The final `html_meta` attributes and the two validated template pools resolve the first-page paths as follows. A Flow-designed or Flow-conditioned template can still be a fixed Jinja program when a particular bill is realized.

| First-page path | v3+ train | Unique templates in train | Held |
|---|---:|---:|---:|
| Large-carrier Jinja | 312 | 39 | 49 |
| Boutique Jinja compiled from Flow | 192 | 92 | 22 |
| Other boutique Jinja | 72 | 40 | 9 |
| Direct Flow layout | 48 | n/a | 9 |

The [large-carrier branch](../src/document_ocr/synthesis/direct_layout/engines/large_carrier_profiles.py#L605) chooses and pins an entry. Inspect [dispatch](../src/document_ocr/synthesis/direct_layout/engines/bundle.py#L228), [selection](../src/document_ocr/synthesis/direct_layout/engines/jinja_template_engine.py#L157) and the [realizer's metadata](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L8193) together. The common `flow_v5_native` designation cannot count direct Flow layouts. Requested form style and selected template style differ on 143/264 boutique Jinja training records. Track requested and realized attributes separately. Among 80 Jinja holdout rows, **73 share a training template ID**, including all 49 large-carrier rows. All 23 holdout themes occur in training.

Read all 200 validated `*.html.j2` files and their metadata under `data/synthesis/v33_template_pool/validated` and `data/synthesis/r37_large_carrier_pool/validated`. The pools contain 112 Flow-compiled, 49 other boutique and 39 large-carrier templates.

- All 200 consume preformatted shipper, consignee and notify HTML and iterate cargo columns supplying `col.body_html`. Zero consume `cargo.rows`. The [authoring contract](../scripts/generate_v33_template_pool.py#L981) explicitly requires column iteration and generous padding to avoid merged columns. [Large-carrier authoring](../scripts/generate_r37_large_carrier_pool.py#L906) uses the related contract.
- First references in template source put the three main parties in the same order in 196/200. Comparing the first literal `parties.shipper.html`, `parties.consignee.html`, `parties.notify.html`, `route.vessel.html`, `route.pol.html`, `route.pod.html` and `cargo.columns` references in that order gives 180/200, accounting for 547/576 training Jinja rows. Source order is a dependency measure. CSS, content, absences and Paddle can all change final reading order.
- [Column assembly](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L6439) fixes a small set of groupings of marks, optional equipment, packages, description, weight and volume. [Jinja context](../src/document_ocr/synthesis/direct_layout/engines/jinja_template_engine.py#L336) joins preformatted lines per column. A [bottom allocation strip](../src/document_ocr/synthesis/direct_layout/html_realizer.py#L6026) can use line strings. The [direct macro layout](../src/document_ocr/synthesis/direct_layout/macro_layout/schema.py#L41) has 21 first-page slots, including one cargo body. Good rectangles alone cannot select different local row relationships or decide how a name continues.
- The [earlier wrap audit](r37-transfer-mechanisms-2026-12-18.md#the-generator-leaves-a-recognizable-line-break) could reconstruct 175/179 v3+ wrapped names and 830/850 addresses using the helper's candidate widths, versus 7/28 and 46/187 real. Comma prevalence anywhere in addresses was already similar. Selection required locally recoverable boundaries. This directly implicates the formatter as a source of narrow wrapping behavior.

### Final OCR consequences in cargo

Normalize equipment IDs and region texts to uppercase A–Z and digits. For each page with at least four distinct full target IDs matched as substrings inside individual regions, exclude pages with the same matched ID in multiple regions. Take the median gap in native region indices between consecutive hits. This tests interleaving with other fields. It is not a row annotation.

| Median gap of 4–7 regions | Historical real | Val + Ext | v2 | v3+ |
|---|---:|---:|---:|---:|
| First pages | 27/49 | 9/12 | 5/68 | 0/33 |
| First pages, exactly four matched IDs | 8/15 | 4/5 | 4/58 | 0/28 |
| First pages, widened criterion of 3–8 | 36/49 | 10/12 | 10/68 | 5/33 |

On later pages the original 4–7 result is 13/21 real vs 101/143 v3+. The [continuation renderer](../src/document_ocr/synthesis/direct_layout/flow_continuation_renderer.py#L795) has an actual table branch with one row per container. It can put size, seals and another cell between equipment and quantity. This suggests testing a row-and-cell representation in both locations. A manually chosen index gap, small real counts and matched-ID selection do not prove which renderer caused a miss. **Never generate filler to hit the measured distance.**

### Repetition and position interact

For bills with 6–14 distinct equipment parents, require all parents quantified via placements and all IDs visible by the normalized region test. Count distinct placement quantities per bill. The R34 synthetic rows here use the full files, unlike the 624-row reference subsets in section 3.

| Number of distinct quantities | One | Two | Three or more |
|---|---:|---:|---:|
| Historical real | 19 | 6 | 10 |
| Val + Ext | 10 | 4 | 2 |
| R34 templates | 156 | 138 | 400 |
| R34 Flow | 154 | 113 | 273 |
| v2 | 34 | 113 | 88 |
| v3+ | 32 | **0** | 70 |

Removing the visibility test still gives zero of 103 v3+ vs 114/237 v2 for exactly two quantities. Standardize by the eligible real panel's exact equipment count frequencies (6, 7, 8, 9, 10, 11, 13, 14 with counts 3, 2, 2, 2, 4, 1, 1, 1). The three proportions are 61.1 / 15.7 / 23.2% historical real, 62.5 / 25.0 / 12.5% panels, 14.1 / 44.3 / 41.6% v2, 31.3 / 0 / 68.7% v3+. The [quantity sampler](../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L1917) chooses a uniform load or independent variation around a base with a parity adjustment. [Placement construction](../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L2431) consumes those counts. The process makes intermediate groupings scarce. A zero in this sample is not a mathematical impossibility.

Tighten to exactly one hit region per parent. Between consecutive same-page ID regions in native order, search from the first inclusive to the second exclusive for the first literal count of the first parent. Accept the integer or comma-thousands form, excluding a preceding digit, comma or period, and a following digit or decimal/group separator followed by a digit. Quantities can match incidental numbers. This proxy misses other formats.

| Observation, 6–14 parents | Historical real | Val + Ext | v2 | v3+ |
|---|---:|---:|---:|---:|
| First count hit one or two regions after ID | 121/206 | 57/103 | 249/1,780 | 162/819 |
| Adjacent quantities equal | 153/206 | 89/103 | 1,195/1,780 | 276/819 |
| Both equal and nearby | **97/206** | **53/103** | **188/1,780** | **40/819** |
| Different quantities and first count at least three regions later | 9/206 | 5/103 | 312/1,780 | 279/819 |
| Bills with a strict majority equal and nearby | 14/30 | 6/14 | 19/217 | 3/98 |

Equal and nearby occurs on 919/4,044 R34 template intervals and 719/3,776 R34 Flow intervals. For 2–5 parents it occurs on 62/249 historical real, 15/41 panels, 49/542 v2 and 19/269 v3+. V07, V46 and V68 show the ID and size in one region followed by the count and unit. In `P1_0032` separate size and seal regions precede the count, and `P1_0050` adds another service region. These are different reading tasks.

The relationship to errors is mixed. On the six real majority cases in the 6–14 group (Val[19], V07, V27, V46, V53, V68) step-195 relation FP + FN are 2, 0, 8, 0, 0, 8. Several are perfect. Adjacent intervals on a bill are dependent. Treat this as a reproducible **coverage gap**, with weaker evidence about its contribution to F1 than the ID and line-break findings.

## 6. Distance to the performance goal

**The v3+ regression and the historical R34 gap answer different questions.** Use two comparisons with fixed references, each with a documented generation mode. R34 does not emit all R35 fields. No single subtraction from 0.94 is meaningful across native schemas.

### Expanded task on current real panels

From the [matched constrained results](r37-v3plus-fix-audit-2026-12-18.md#2-matched-real-data-results), pooled composite F1 is 0.8398 v2-186, 0.79328 v3+-130 and 0.79257 v3+-195. At 195 the difference from v2 is −4.72 percentage points, paired document interval [−10.02, −0.59]. Val alone is −1.47, Ext −6.51. The score is a mean of separately pooled field, cargo relation and category F1. I rescored the field component in this pass at 0.80577, 0.76370 and 0.76844. The matching intersection sizes are 7,042, 6,606 and 6,677 out of 9,205 reference facts with 8,274, 8,095 and 8,173 predicted facts.

The previous substitution experiment changed 0.79257 to 0.82019 by taking the v2 response whenever either model failed parsing. Taking v2's ID lists and delivery agent on jointly parseable outputs as well gave 0.83158. This localizes roughly 83% of **this particular observed point difference**. It borrows another model's answers, can alter matching and can violate schema consistency. It gives no estimate of attainable improvement from changing training. All three groups warrant monitoring, especially complete-generation failures. The 130 vs 124 comparison was just −0.30 points on the pooled metric with a wide interval. The trajectories matter.

### Historical shared fields on identical Val pages

For an up-to-date reference check I used archived **unconstrained** R34v2 production Val predictions and unconstrained R37 predictions. All 60 current page structures equal the corresponding historical structures by document ID. Score each output and today's reference with the same [shared projection](../src/document_ocr/training/shared_projection.py#L141) and case-insensitive R34 metric. Gold vs gold scores 1. This discards party IDs and other new-only fields and retains only package quantities in the shared package rows. Full generated sequences still carry different burdens.

| Archived output | JSON valid | Shared field | Relation | Category | Composite | Gap vs R34 in points, paired 95% |
|---|---:|---:|---:|---:|---:|---:|
| R34v2 | 59/60 | 0.92637 | 0.96203 | 0.97436 | **0.95425** | — |
| v2-186 | 55/60 | 0.82232 | 0.88688 | 0.86385 | 0.85768 | −9.66 [−17.42, −4.08] |
| v3+-130 | 48/60 | 0.76986 | 0.88121 | 0.88688 | 0.84598 | −10.83 [−16.12, −6.86] |
| v3+-195 | 50/60 | 0.78216 | 0.88839 | 0.85915 | 0.84323 | −11.10 [−17.19, −6.39] |

Among the same **40 bills** where all four archived outputs parse, shared composites are 0.97366 → 0.92738 → 0.92119 → 0.91772. The last difference is −5.59 points [−8.78, −3.11]. This is a selected easier subset. It establishes residual extraction difficulty even with all outputs parseable. Subtracting these two gaps does not estimate the causal cost of malformed JSON.

For these comparisons resample bills 10,000 times with replacement, paired, seed 20261219 reset per comparison, aggregate twice the intersection and the sum of prediction and reference counts within each component, divide and average. The archived runs were generated separately. This check aligns the data and score, without controlling historical decoding details or training. The earlier [controlled constrained R34 replay](r37-independent-audit-2026-12-18.md#32-does-the-r34-advantage-survive-consistent-inputs-references-and-decoding) scored 0.95956 Val and 0.87258 Ext on the references at that time. The later constrained v3+-130 scores are 0.89153 and 0.79742. The earlier R34 run predates reference corrections, and its predictions were scored in memory. I did not repeat that GPU decode here. Use a fresh matched constrained comparison on both panels before a superiority claim.

The available evidence therefore supports three statements. The transfer gap is material on shared work. Fixing list stopping or JSON alone cannot be assumed to close it. A percentage of the journey remaining to production cannot be estimated from these measurements. The [corridor audit](r37-independent-audit-2026-12-18.md) found no confirmed UAE discharge port among the 149. Keep UAE imports as the target and use these real bills for diagnostics. A sealed UAE sample is needed to measure UAE performance.

## 7. How to change the synthesis process

This is a proposed design for an experiment. Its performance has not been demonstrated. I would reuse the learned layout machinery while giving it a richer description of what must be laid out. The recurring problem is that too many choices have already been made by the time a template receives HTML.

### Represent what is true, printed, observable and extractable separately

1. **Transaction and authority.** Give people, companies, roles, IDs, shipments, goods, package levels, equipment, seals and links stable internal identities. Represent ownership separately from the printed digits. Allow a company to serve two roles, a bank to hold the consignee position, a shipment reference to contain a tax number, and one consignment to span containers. Sample coherent load groups, repeated standard loads and residual loads using the same quantity and unit model. Keep independently printed totals distinguishable from derived sums. This layer enforces business consistency.
2. **Document plan.** Choose what an issuer communicates, in which scope, and how. Each mention has a fact or a non-target purpose, owner, caption, unit, reference, repetition status, group, intended evidence and optional omission reason. A table contains rows, cells, spans, headers, totals and continuation links. A party panel has a title, optional occupant, lines, contacts and nearby alternatives. A cross-reference can point to another block. This layer decides which display alternatives are meaningful. It must not depend on the order of keys in the output JSON.
3. **Layout and line realization.** Sample a document family with shared typography, language, number convention, density and page policy. Sample a compatible arrangement of groups and their constraints. Examples include a stack, side-by-side subgrid, caption above or beside a value, a spanning cell, repeated header, wrapped row, inline summary, and rider. Vary reading order of *groups* where either order is meaningful. Constrain dependent captions and values together. Give a layout candidate actual font metrics and available width. Let measured space, indentation and neighboring content determine breaks. Reflow or paginate on overflow, recording why. Preserve the requested fact coverage. Do not silently drop a value to make a design fit.
4. **Reuse Flow in the right place.** Use the [first-page sampler and inpainting](../src/document_ocr/synthesis/direct_layout/macro_layout/flow_model.py#L1916) to propose compatible group positions, pinning selected synthetic blocks when generating a related variant. Use [continuation inpainting](../src/document_ocr/synthesis/direct_layout/macro_layout/continuation_flow.py#L812) to vary the follow-up layout. Resolve local tables and party groups with the same variable-size structures across page types. A template can supply typography, grid and grouping constraints. It should receive the cells and mentions before they have become irrevocable whole-column strings. A separately learned policy over these choices is worth considering only once the choices and evidence are observable. The 21-slot macro layout alone cannot recover structure it never receives.
5. **Observe the result through the real path.** Rendering is one way of producing credible Paddle observations. Judge the final tokens, boxes, order and roles. Retain the mapping from author intent to rendered spans to OCR regions to tokens, allowing many-to-many and partial matches. Track cases that moved, merged, split, vanished or were cut. The model never gets to read hidden author metadata. A renderer-free future generator of OCR sequences would need to pass the same checks.
6. **Independent supervision.** Apply the agreed extraction policy to surviving local evidence. Require ownership, field meaning, unit, row and scope as appropriate. Record permitted derivations and independently check every expected omission. Distinguish an ambiguity in the source from a generator error. Quarantine contradictions and unresolved cases with explicit reasons. Avoid a verifier that trusts the same renderer flag which produced the declaration. Use independently reconstructed local evidence and targeted mutations. The current [filter accepted 183/183 swaps of unequal placement counts](r37-v3plus-fix-audit-2026-12-18.md#what-a-successful-filter-run-does-and-does-not-guarantee) with OCR held fixed. All five input metrics would also be exactly unchanged by those swaps.

A hard rule is appropriate for a known invariant such as the absence of an unsupported row quantity. An empirical fraction from a small Egyptian panel, a preferred OCR gap, or the presence of a specific English phrase is unsuitable as such a rule. The observed zeros are tests of what the system can produce. They do not specify production mixture weights.

### Concrete examples to generate from one plan

| Preserve | Vary | Expected response | Failure the test must detect |
|---|---|---|---|
| Two IDs on different owners | Which block appears first, split or shared line, title placement, first page or rider | Same typed lists under the same owners | Copying the next number, losing the first, role swaps |
| Two visually similar numbers and comparable layout | Second mention as separate true ID, repeat, other owner, shipment reference | Only the evidence-authorized change, all unrelated fields preserved | A model that always stops or always continues |
| Same company name and address | Narrow vs wide available space, indentation, merged region, nearby other column | Same complete name **and** correct address | Joining all following lines or stopping at the first one |
| Same heading and density | Empty block, true agent, carrier HQ, forwarding office or contact only | Answer follows role and occupancy | Using title, geography or clause count alone |
| Same equipment, quantities and numeric style | Table on front vs rider, interrupted vs contiguous, repeated headers, grouping and order | Same complete parent set and authorized links | Lost parents, count swaps, repeated totals as row values |
| Similar numeric strings | Quantity vs volume under clear units, locale conventions, aggregate only, absent per-row evidence | Correct field, unit and granularity | Converting a decimal volume to a package count |
| Same factual content | Equivalent legal language, similar space and token budget, then separate relocation of an intervening contract page | Preserve supported answers across nuisance changes | Vocabulary dependence vs displacement or failure to resume |

Use a second, negative version of each case with a deliberately broken answer or contradictory rendering. A scorer must fail the broken version and accept the supported one. Require both predictions to be correct for invariance tests. A consistently wrong extractor also looks stable. When the evidence changes, test the exact required difference and preservation of unaffected facts. Check complete outputs and schema separately from local behavior.

### Scaling without a new real donor per bill

Keep a library of independently sampled **structural plans**, with a record of the operator choices, dimensions, repeated groups, table and page links, and observation outcomes. Source synthetic transactions and new design choices independently. Use a versioned domain schema and extraction policy. The arrangement, typography, observation and testing components can be shared across document types. New domains need their own semantic relationships and rules on what may be inferred.

Use historical real OCR to estimate ranges and co-occurrences at the group level. For sparse cells, pool evidence across related form families, mark uncertainty and reserve separate exploration examples. Never infer that a pattern is invalid simply because it is absent from 149 bills. Keep a representative training stream and a separately identified challenge stream. The latter can deliberately overrepresent valid difficult decisions. Measure them separately so realism checks do not reject useful variation or allow the challenge stream to silently redefine the normal prevalence. Keep real rows outside extractor training. Historical calibration and a previously real-trained layout model still constitute reliance on real information. This design aims at independence from per-example donors and bulk relabeling.

## 8. What would justify another scale run

### A calibration and acceptance protocol

| Check | How to make it trustworthy | Decision |
|---|---|---|
| Contract and evidence | Reconcile every branch through final tokens. Exercise missing versus present totals, temperature, freight, role ID, country, seals, malformed equipment and omitted fields. Inject known corruptions and include true difficult controls. Compare attempted, rendered, OCR-surviving, accepted and actually sampled counts. | Block the affected branch on a demonstrated contradiction or an undetected in-scope mutation. A missing test case stays unverified. |
| Realism at the input | Freeze views, kernel widths, eligibility, bins and weighting before judging a new generator. Compare on matched and unweighted pools with repeated draws. Keep both absolute and masked text views. Inspect representative and extreme neighbors. | A shift identifies which strata need explanation. It is insufficient grounds on its own for rejecting individual valid samples. |
| Diversity and novelty | Audit source and design lineage, canonicalized structural signatures, value-masked near duplicates, effective family counts and how rapidly held-out neighborhoods are added as independent plans grow. Compare exact-copy and collapsed controls. | Require new independent structure and useful coverage beyond renaming fields or resampling values. Split all siblings together. |
| Decisions | Measure paired outcomes, conditionals and missing combinations in actual OCR. Report successes and failure directions by family. Run low-capacity shortcut probes on incidental cues and compare to real and family-disjoint synthetic controls. | Prioritize a defect when the generator path, final observable pattern and model error agree. Confirm training utility separately. |
| Real transfer | Run controlled training, whole-document free generation, paired real scores, family and seed uncertainty and high-consequence error counts. | Require the measured improvement and acceptable trade-offs on the intended task. Hold off on a production claim until measured on the production population. |

For a future calibrated screen, keep three distinct real roles where data permit. Use the existing 600 for development of input statistics and existing shared-field checks. Split out unrelated real families for estimating the natural variation between real groups. Treat frequently inspected Val and Ext as development outcomes. Retain a separate untouched target-domain set for final evaluation. Where labels are unavailable, measure the observable denominator (e.g. importer/exporter caption adjacency) and explicitly mark ownership as unknown. Do not rely on the historical carrier-name field, which the [initial audit](r37-independent-audit-2026-12-18.md) found absent.

Form families can use known source lineage, masked stable headings, page structure and relative block layouts, merged conservatively where very similar. Audit a sample of boundary cases. Retain both ordinary document splits and leave-whole-family-out comparisons. Resample families before bills for uncertainty once there are enough independent families. Match page function, language, route, occupancy and manifest size when their support overlaps. Report excluded mass and unmatched strata separately. Weight a UAE claim by a defensible UAE distribution only when available.

An operational tolerance should earn its place. First measure how much a statistic varies among disjoint real families. Challenge it with controlled damage and harmless changes. Across **several** generators trained at comparable size and cost, record whether improvement in that statistic predicts a reduction in a predeclared business error on other families. Leave whole generator versions out when testing that prediction. Include uncertainty and the cost of a false pass. If a metric fails these tests, keep it diagnostic. Neither being inside a noisy real interval nor failure to distinguish two samples establishes equivalence. There are insufficient independent generator runs here to set validated numerical acceptance thresholds.

### The next comparisons in priority order

1. **Correct evidence first.** [Known inconsistencies](r37-v3plus-fix-audit-2026-12-18.md#where-the-rendered-evidence-still-disagrees-with-supervision) include shipment quantities appearing in row positions on six of seven aggregate-only bills, missing setpoint evidence on ten of 34 temperature-bearing bills and prepaid evidence in seven of 72 omitted freight cases. Rebuild under a versioned source and verify both directions before fitting. The stored training file also predates one alignment edit. Keep a ledger of replacements so rescue of easy cases cannot conceal loss of difficult ones.
2. **Isolate owner presentation first.** For the same valid scenarios, retain templates, ID type/count mix, target ordering policy, placement eligibility and exposure. Compare current presentation to alternate coherent arrangements of the same role groups, including both orders in suitable families. Use independent random streams so changing order does not resample the rest of the bill. Do not double the number of bills in the treatment. If using two siblings, give the control two independently realized same-policy siblings too. Check actual OCR order after filtering. Test exact singleton and true multiple lists, first entry, additional wrong-owner values, bank cases, repeated types, JSON and schema. This has the cleanest prediction from the new diagnostic.
3. **Separate owner relationships from presentation.** Cross the two presentations with two entity samplers, existing vs revised conditional ID types, overlapping values, genuine multiples and competing numbers. This two-by-two comparison distinguishes order effects from changed priors and their interaction. If compute allows only one contrast now, do step 2. That leaves the effect of the new sampler unresolved.
4. **Test shared-field changes independently.** Compare width-driven wrapping and neighboring blocks at fixed text. Then compare a common row-and-cell renderer on front and continuation pages with the same manifest, separately testing grouped loads and interrupted tables. For agents test occupancy crossed with headings and nearby offices at matched density. Combining every change into a single corpus obscures attribution. Assess real gains on names plus addresses, complete parents, quantities, units, agents and supported omissions.
5. **Match training.** The original v2 had 1,488 unique bills × 6 epochs, v3+ 624 × 15. Final nominal presentations were 8,928 vs 9,360, with 7.6% more target tokens for v3+. A useful corrective control is matched 624 vs 624. If the sole aim is to beat the stronger donor-free run, use 1,488 distinct bills per arm at the same schedule if affordable. Keep distinct **transactions** and sibling counts equal, in addition to row counts. Reuse an identical initial state per seed, including spatial modules and a common permitted synthetic EVA calibration. Hold optimizer, prompt, bucket policy, update count, evaluation points and decoder fixed. Report actual exposures and input/target tokens, lengths, training cost, rejections and independent seed spread. Use matched token-budget sensitivity if formatting changes length substantially.
6. **Decide on natural answers.** At predeclared checkpoints report full constrained and unconstrained Val and Ext separately, native and symmetric shared scores, schema correctness and complete manifest rates. Count malformed responses in the primary result. Compare direct generation with forced decisions and first-error locations for diagnosis. If local forced performance rises while full outputs do not, investigate list termination, repetition, lost parents and sensitivity to the first free error. If genuinely broader support improves no relevant model behavior under controlled training, elevate an architecture or optimization experiment. If the local behavior improves while other fields regress, isolate that trade-off before scaling. Require replicated gains at fixed selection and explicit non-inferiority margins for critical error categories. A pilot with wide intervals is inconclusive.

A larger learning curve is warranted when the new generator improves relevant real answers as well as controlled cases without sacrificing the complementary decision or full response reliability. Compare several increasing numbers of **independent** plans, with matched budgets within each size. Keep a fresh, sealed UAE evaluation for any claim about live service. None of these steps requires relabeling all 600 historical bills.

## 9. Replay record

### Inputs and scope

The working tree was at `127ce0958b18764c49717fb1993d7d326fa57ae8` with existing local modifications and untracked files. Git HEAD alone cannot recreate this run. Filenames refer to this local project. The external scratch directory is `C:\Users\David\.gemini\antigravity\brain\57a01362-72e2-4a5c-9010-f553fe9b17a0\scratch`. The articles linked in section 3 motivate the measurements. The numbers here come from local files and experiments.

| File | Rows | SHA-256 |
|---|---:|---|
| `data/curated/mpci-bl-r35-paddle-spatial-v1/validation-r35.jsonl` | 60 | `7ffb0a70cd31351b355f0668f21832b694bd2a214e3705aa1d11011b7b3647fb` |
| `data/curated/mpci-bl-r35-paddle-spatial-v1/validation-ext-r35.jsonl` | 89 | `2b6a7f6d41d3b0c7e24bf425ce3ae2a4136a0917708d33c1a146c4686ebf7ebc` |
| `data/curated/mpci-bl-r34-paddle-spatial-v1/real-train.jsonl` | 600 | `ad917e7b5fbbe3e30be5dd7eae580a187d57d3df26620c2be115bc43cf23f07e` |
| `artifacts/r37-v3plus-tier3-624/train-624.jsonl` | 624 | `d60619055c813a24309822f0e935a60490cfaae9f2c15e65f042a48585f853d6` |
| `artifacts/r37-v3plus-tier3-624/heldout-synth.jsonl` | 89 | `4aa7f5f8ed3ddcbbdfe2102a8f3c8e66b17b3c097b5f8331ce9956f26edc9ed9` |
| `artifacts/r37-v2-prescale-gate-1500/train-1500.jsonl` | 1,488 | `d2c42ecaceff2e0ed2aa8bc558bab1d5aa2e8a9ee54870c804f9edd91d31d275` |
| `data/curated/mpci-bl-r34-paddle-spatial-v1/flow-inpaint-train.jsonl` | 6,493 | `d85c5116c59ee2cb7340bb54e5ce90a7abbfd2a443bc37a97765b0423f2d3ee6` |
| `data/curated/mpci-bl-r34-paddle-spatial-v1/synthetic-train.jsonl` | 11,052 | `83a784147345556b714305babe08d53febdcfbbf788a343fdcd94fdca527322b` |

Use the table order for the 4,198-record replay. Only in the last two files select 624 row indices without replacement, resetting NumPy `default_rng(20261219)` for each pool, then scan in file order. The 4,198 stored `joinedRawTextSha256` values are distinct. This does not exclude design or semantic overlap. The R34 subsets have 612 and 310 distinct `sourceDocumentId` values respectively. For the permutation control use a separately reset generator and shuffle the historical real regions within each page sequentially in file order. Reindex before alignment. Use the same row of the permuted pool as each B draw. Never mix perturbed copies into the natural panel.

### Alignment and scoring

- Local training environment `documentparsing-train`, imports from `src` and the scratch directory. Fast tokenizer and base `google/t5gemma-2-270m-270m` at `7c38f16641f455ef0685b18431faf1b17722d5a1` from local cache. Apply `pages_from_record` and `align_paddle_pages_to_tokens` with special tokens, empty surrounding strings, no truncation, per-page budget 6,140, then check observed lengths against 19,200. Use the exact spatial config from `artifacts/kie-training/r37-v3plus-tier3-624-50lc-50b-fg0/checkpoints/checkpoint-130/spatial-encoder/spatial_encoder_config.json`. For the Arrow comparison use the `34bbda42fb7daa02856707beab7e43e6de7027e4bd90c7921a77f0630c6a2680` cache identity in the run's `dataset-report.json`.
- Load with `eval_r37_v2_gate.load_ckpt`. Spatial weights hash `52f6f850dcc47ec62c399270ec3ba56bd9e9f964f8c90553237ee77e8235d9e2`, adapter weights `7d83087ef0f83e5f4d80936f5d54ff6281d1e07695e6930a675431fbdf453882`. Merged PEFT in evaluation mode using SDPA, BF16 autocast on CUDA, [FP32 sidecar added to input embeddings](../src/document_ocr/training/spatial_embeddings.py#L494). Run `get_encoder()` without targets, right pad to longest, mask role 0. Sort ascending by length separately per file. Use batch 8, 4, 2 or 1 for the shortest remaining input below 2,100, below 4,200, below 7,400 or longer. Check finite nonzero pooled vectors. Floating-point details can vary with hardware and batch.
- For predictions join `documentId` to `document_id` and read `generated_text`. Under scratch use `preds_r37_v2_fg0_st186_{val60,ext89}_llg.jsonl` and `preds_r37_v3plus_t3_624_st{130,195}_{val60,ext89}_llg.jsonl`. For the archived shared Val comparison use the respective `_val60_unc.jsonl` files and `artifacts/kie-training/r34-r64-local-e12-spatial2d-flow-inpaint-ipf12000-v2/predictions/validation.jsonl`. Use [structured metrics](../src/document_ocr/training/metrics.py#L532) with case sensitivity disabled. Parsing means JSON can be read, independently of schema acceptance. The 120-bill restricted panel is 52 Val and 68 Ext. Val indices in brackets are zero-based. V numbers are the existing Ext identifiers.

### Distance replay details

Use FP32 unit vectors and squared distances `max(0, 2 − 2 dot(x,y))` with self-diagonal set to zero. Set the Gaussian kernel to `exp(−d²/(2s))` where s is the median off-diagonal squared distance among historical real bills. In order token IDs, geometry, reading, shape, encoder, s was 0.8174204, 0.6848416, 0.2723191, 0.6347054, 0.0427472. For each draw subtract twice the mean cross-kernel from the sum of the two off-diagonal within-set means. Repeated copies in the collapse control remain separate observations.

For each balanced experiment reset `default_rng(20261219)` once. Within a draw visit cells lexicographically by page and equipment bin. Choose twice each cell count without replacement from historical real, assigning the first half to A and the second to B. Then draw separately in order Val followed by Ext as a single pool, v2, v3+, v3+ EG, v3+ AE, R34 Flow, R34 templates. For the heldout comparison use the order combined real panels, synthetic held, v2, v3+, after the historical draw. The donor exclusion variant omits the EG and AE subgroups and recomputes bandwidth. It uses counts 6, 34, 9 / 3, 27, 23 / 0, 14, 19. These draws pair the same reference bills across comparisons. Synthetic subgroups may overlap their parent pool.

The clause test uses unmodified tokenizer offsets from `tokenizer.json` in checkpoint 130. Use a single random stream seeded 20261219 for random token deletion in replay file order. For the distance/error bootstrap use a fresh stream with the same seed, in checkpoint order 186, 130, 195, drawing 60 Val and 89 Ext indices with replacement in each iteration. For coefficient sensitivity the neighbors are chosen from the individual generator's full train file, regardless of stratum.

All new results are from source review, diagnostic scans, frozen encoder inference, disposable logistic classifiers, control transformations and rescoring existing generation files. The earlier intervention results are linked to their original reports. I did not fit a new extractor, run RL, rebuild the corpus or re-run the software test suite. No claim is made about training speed or changes to runtime. The [previous test status](r37-v3plus-fix-audit-2026-12-18.md#executable-checks) remains historical. This report is the only project file added in this pass.
