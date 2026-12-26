# Checks for the separate V8.2 and Clerk v4 comparison

[Main findings](../r38-where-synthesis-differs-and-donor-refresh-2026-12-26.md) · [Evidence and replay](replay.md)

**These findings apply to an inspected script and archived controls.** They establish how to recognize a misleading result in a new run. They do not measure V8.2 generation quality. I left the other worktree's experiments alone.

## Reproduced on completed data

The inspected file is `audit_v82_clerk_v4_screen168.py` in the local report's scratch directory, SHA-256 `d44513acf05bf9cceae0a31429d73262dbfa74dfe22af622122a116e28f60ce3`. I extracted the definitions of `_norm` and `_clerk_shortcut_metrics` from its syntax tree, ran the unchanged functions against the archived inputs and reconstructed the rider calculation separately. The test asserts agreement after rounding. Keep this snapshot separate from any later edits.

| Diagnostic | Real 149 | C, 1,488 | D, 1,488 |
|---|---:|---:|---:|
| Multipage, first goods item has nonempty marks | 54 | 715 | 715 |
| Reported as all marks later only | 18 | 112 | 119 |
| Of those, zero eligible strings after filtering | 12 | **112** | **117** |
| Remaining calls for inspection | 6 | 0 | 2 |
| Earlier spatial check, later-only substantive values / all substantive values | 43/179 | 0/1,815 | 0/1,801 |
| Screening script's pages over 6,140 whitespace words | 0 | 0 | 0 |
| Actual clipped pages from tokenizer replay | 0 | 0 | 24 |
| Screen's omitted-description leaks | 0/1 | 0/13 | 0/12 |
| Exact planned description in joined normalized native OCR when target omitted | — | 6/13 | 8/12 |
| Entire planned description visible in a spatial stream in earlier replay | — | 10/13 | 10/12 |

### Marks

In lines 129–138 the test increments its denominator before filtering to strings of length at least four. Python `all` on the empty iterator is true. Every apparent success in the first 168 accepted C and D samples is empty, 11/83 and 11/85 respectively. Short real labels, especially N/M, require their own evaluation.

I traced **both** remaining D positives to the original boxes. At zero-based accepted rows 238 and 701, the apparent later-only string is also a prefix of the consignee name. It occurs on the cover in two fragments beginning at approximately x=.07, on successive baselines around y=.38 and .39 or .37 and .38. The first pair has 7 and 10 alphanumerics. The second has 14 and 8. Native-order concatenation interleaves other text. On the second page the string occurs inside the longer company name. It is unsafe to call this evidence of moving an actual mark to a rider. None of the candidate D positives establishes such a move. One of the six remaining real positives is explicit no-marks wording. Do not equate the other five with all true examples. The earlier spatial check used a different matching method and denominator.

For the next screen, enumerate each target mark in all goods items, retain no-mark declarations separately, and identify cover-only, later-only, both, absent and ambiguous mentions. Include the number of bills with mixed locations. Require nonempty eligibility and inspect the correct package block, preserving split lines and excluding other owners. Trace requested placements through execution, OCR and retained tokens. Report policy-compliant abstentions, all attempts, accepted examples and all rejected intended later-only examples. A document-level “all later” measure misses partial continuation.

### Truncation and missing supervision

The word count at lines 53–58 is a cheap text-length measure. The 24 clipped D pages are legal pages, including five in the first 168. This does not establish lost positive labels. Run the exact tokenizer, specials, page and document clipping, and budget checks before looking for positive and negative evidence. Then distinguish harmless legal truncation from a lost identifier, rider link, row or disambiguating heading.

A lexical “goods-like” test with a zero numerator is also unsafe. Join the generation manifest, disclosure ledger, written text runs, OCR and actual target. The two description controls above use the entire planned phrase, with different treatment of intervening columns. They show strong reasons to inspect. A repeated commodity name alone would not prove leakage. The earlier check counted all words present on every omitted C/D example and found each planned line in 11 examples per arm. Recheck repaired output afresh, including legitimate omissions, surviving stray detail lines and newly lost positive descriptions.

### Comparability and early totals

Lines 247–248 take the first 168 **accepted** C and D records. Only 153 seeds intersect, with just 21 at the same ordinal. Of the first 168 manifest requests in each historical arm, 151/147 occur among final accepted C/D seeds. Equal sample counts cannot establish a paired test. A seed is also insufficient if code changes alter the random stream. Persist a common immutable request and separately hash the shipment graph, intended disclosures and role-specific design choices. Compare intersections by these keys, report changed facts, and keep differential rejection as a first-class outcome. Never replace a failure and score its replacement as a matched success.

Lines 74 onward use first matching region, first package row, comma deletion and a rounded gross value with a left numeric boundary. They can count a date, partial number, second level of packaging or unrelated reference and cannot recognize a joint row as distinct from a late total. Use exact quantities plus units, normalized decimal conventions with ambiguity preserved, row or owner and all occurrences. Distinguish shared singletons, multiple physical totals, row-before-total, total-before-row, total-only, row-only where policy allows, competing levels and missing evidence. Track same-line cases explicitly. See [the singleton experiments](semantics.md).

For content and geometry classification, grouped splits should keep related original sources, form variants and all descendants on the same side of each fold. Match sample counts, page/equipment mix and train-fold-only transforms, and establish the range under real-vs-real splits including family shifts. The existing shuffled five-fold document comparisons can reveal easy fingerprints. A lower AUC or a closer median by itself cannot approve a candidate. The [localization and outcome correlation check](spatial.md) explains the distinction.
