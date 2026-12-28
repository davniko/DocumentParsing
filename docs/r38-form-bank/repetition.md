# Can repeated real fronts identify the printed form?

**Yes for locating repeated structure in a sizeable subset. Repetition alone is unsafe for reconstructing reusable text or copying a background.** The most consequential difference on scanned material was registration. I kept exactly the same peers and words, then changed only the transfer of coordinates.

## Evidence and controls

I used all 1,564 Stage C training fronts, joining their proposals in `extraction-12823`, native OCR, frame transforms and vector inventories by page key. I checked the native record, raster and proposal digests across sources. No evaluation pages or external calls entered this probe. Across all folds the 1,413 distinct split groups contribute many related forms. This measures within-bank support.

The 691 raster-like fronts lack both native paths and visible text objects. Of those, 669 have an image object and 22 lack positive image evidence. The 808 vector-rich fronts have paths and visible native text. Another 65 have mixed evidence. These categories describe the observable PDF contents only. Restricting the first group to the 669 positively identified image pages reproduced the effect, 2,099 → 25,195 of 39,307 eligible static lines.

* Deskewed native OCR line centers were normalized per axis. I compared whole lines after Unicode NFKC, case folding and retaining alphanumerics, with at least three characters. Among 91,484 static proposals, 89,972 qualified. Proposals are provisional role judgments. Ambiguous ownership counts as unresolved.
* I partitioned normalized strings by parity of the first SHA-256 byte. Each string was evaluated once, using the other half to find peers and fit alignment. Anchor lines had to be unique on the page, digit-free and at least 0.95 OCR confidence. No line-role label was used for finding peers.
* I ranked pages by cosine overlap of anchor sets. For each of the first six successful fits I estimated separate horizontal and vertical scales and offsets, using median slopes across spans above 15% and two least-squares updates. The fit required at least five inliers within 1% in both axes, distributed over at least 15% of each axis during fitting, with scale 0.75–1.33. I kept up to three peers by normalized inlier count. The query and peers must all differ in source file digest, raster digest and split group. Matching isolation groups are allowed within training and occur in 7,121 of 8,494 directed peer selections over both folds. Related documents may share values. This is intentionally a test of retrieving repetitions, with no claim of independence across peers.
* A vote requires a matching normalized string from a distinct peer in the specified window on both axes. Both halves include unsupported queries in the denominators. For 596 of 691 raster-like and 732 of 808 vector-rich queries, both retrieval halves returned at least two aligned peers.

## Same queries and neighbors, different evidence

| Two votes required | Raster-like | Vector-rich | Mixed |
|---|---:|---:|---:|
| Eligible static lines | 40,455 | 45,940 | 3,577 |
| No position test | 72.3% | 88.3% | 67.6% |
| Within 0.5% before registering | 5.3% | 76.6% | 36.0% |
| Within 0.5% after registering | 63.5% | 83.9% | 62.1% |
| Within 1%, both peers label the line static | 66.6% | 83.7% | 63.0% |
| Entered or mixed query lines also selected by the last rule | 197 | 309 | 6 |

The median raster-like query improved from 0% to 72.9% static line recovery at the tighter tolerance. Of 3,712 raster-like peer selections, 2,806 crossed existing visual cluster boundaries. Treating those bins as definitive form IDs would discard many good candidates. Within this same shortlist, insisting that both peers share the query's bin reduces raster-like static recovery at 1% from 67.9% to 15.6% before the static label test. A new search restricted to each bin could return other peers.

Across all sources, the 1% test with two peer static judgments supports 67,628 of 89,972 eligible static lines. 1,327 fronts have at least 20 such static lines, and 135 have none. This is partial evidence at many locations, **not a count of complete or distinct templates**. It also picks up 495 entered, 17 mixed and 45 unresolved lines. At least one entered or mixed disagreement occurs on 204 fronts. Even three peer static votes leave such disagreements on 89 fronts. These disagreements could reflect genuine private content, misclassified boilerplate or both. They prevent treating consensus as clearance.

## Did the ink line up too?

I sampled 80 raster-like and 80 vector-rich queries with two retrievable peers in the first fold, seed 20261228. All 160 had detected linework and a random comparison available. I reused the OCR-derived transform without fitting to pixels. The negative control was another source in the same material class, style and freight state, excluding the two selected peers and the query's file, image and split group. By chance it can still be the same form.

| Mean ruling overlap F1 | Raster-like | Vector-rich |
|---|---:|---:|
| Matched random control | .218 | .353 |
| Best lexical peer, unregistered | .478 | .895 |
| Same peer, registered | .732 | .931 |
| Only strokes also supported by peer two, unregistered | .398 | .847 |
| Same two peers, registered | .728 | .904 |

Registration improved 76 of 80 raster-like queries and hurt four. The average paired gain was .254, with a descriptive 95% resampling interval of .224–.344 across 25 query isolation groups. For the vector-rich pages the corresponding gain was .036, interval .014–.113 across 21 groups, with nine improved and six worse. When both query and best peer were vector-rich, the means were already .946 before and .950 after. Among 56 raster-like queries crossing existing visual bins, registration improved mean F1 from .417 to .710. Two votes did not improve average stroke agreement over the best registered peer. Deleting every unmatched stroke risks losing real distinctions.

Nine raster-like and three vector-rich queries remained below .5 after registering the best peer. I used that cutoff only to describe the tail. The experiment measures repeatability of long marks on occupied documents. Genuine form variants, line detection failures, filled content and local deformation can all produce mismatches. It does not show that an individual unmatched stroke is safe to remove or that the remaining pixels belong on a blank document.

**Measurement details.** I verified each raster against its digest, deskewed and normalized to 768 square pixels, then extracted long dark horizontal and vertical strokes separately with a grayscale cutoff of 182, closing over three pixels and opening over 39. I measured the fraction of detected stroke pixels within four pixels on each axis of a matching orientation, both ways, then took their harmonic mean. For two-peer overlap I retained first-peer strokes supported by the second within that same window. These are exploratory tolerances at a fixed scale. Intervals use 3,000 bootstrap resamples of the query isolation groups, pooling pages in the sampled groups. Shared peers and repeated variants make these intervals descriptive. No pixels were exported.

## Decision for a form bank

Use high-confidence recurring OCR anchors for family search and coordinate registration, including across source types and broad visual bins. Keep image geometry and visible PDF paths as the direct evidence for each individual form. Check agreement separately by region before reconciling shared lines. Review variant headers, table boundaries and neighborhoods where a global fit failed. Preserve the individual source variant when peers disagree. Store proposed line geometry and labels separately from any printable words. Rebuild printed prompts from independently cleared content. Never copy a consensus image as a blank form. The probe leaves unmatched pages in a separate route for single-source reconstruction and review.

[Aggregate measurements](repetition.json) include raw counts. The OCR count order is static, entered, mixed, unresolved. `xy` denotes lexical matches without position, `raw` and `motion` use the 0.5% test before and after registration, `consensus` uses 1%, and `safe` adds peer static proposals only. The latter is a diagnostic shorthand with no clearance status. `digits` adds peer confidence ≥0.95 and `nodigit` additionally excludes digit-bearing query lines. `cluster` and `samekind` restrict the shortlist by visual bin or material class. Suffix numbers give minimum votes. Counts of exposed pages mean entered or mixed disagreements. Quantiles are 10/25/50/75/90 percentiles.

Private local reproducibility files live under `~/.local/share/documentparsing/checkpoints/r38-bank/repetition/`. The CPU sequence was `extract.py`, `family.py`, `score.py`, `pixel.py`, `check.py` and `final.py`, run at repository root with `D` set to that private directory, `T=artifacts/flow_v8/dataset_r38_stage_c`, and `W=docs/r38-form-bank`. The first four stages took 12.69, 8.48, 1.33 and 52.91 seconds respectively on the local machine, peaking at 243,576 KiB resident across individual stage measurements. This was an offline probe. No production code, weights or source labels changed.
