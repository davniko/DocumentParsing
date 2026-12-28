# R38 · Flow v8.3 form repairs and certification replay

27 December 2026

**Use the revised implementation and the rebuilt 500-profile bank for development. Hold the full realism certificate and the large KIE training run.** Both matched panels now yield more examples with materially better print fidelity. On the 300 requests, 256 cleared the revised training checks, up from 207. That is a count of successful requests across two diagnostics. It says nothing about the independence of issuers or the F1 achievable on real OCR.

The [previous audit](r38-stationery-review-2026-12-27.md) found lost charges and facts, invalid evaluation, accidental overflow, issuer and instrument instability, physical damage and lexical gaps. This report follows each finding through a fix or an explicit remaining limitation. The [side-by-side gallery](../artifacts/r38-stationery-fixes-20261227/index.html#52) contains actual synthetic covers, blank forms and all pages. The [per-request ledger](r38-stationery-fixes-20261227/paired.csv) lists every attempt including failures. No source real documents or real OCR text are included in these deliverables.

## 1. What changed in a matched run

The same pinned v8.3 models generated both arms. I used the working tree at entry, including previously uncommitted changes, for the control. I used its 500-profile bank for both control runs. The intervention includes the corrected sampler, packet selection and physical solver, revised bank and printing, routing, OCR evidence and admission. No model was trained, no paid requests were made, no feature was learned from the KIE evaluation targets and no new Clerk architecture is assumed. The existing Clerk is still the writer. Enrichment was off.

| Observation | Fresh control | Fresh revised | Earlier control | Earlier revised |
|---|---:|---:|---:|---:|
| Seed base | 1743001 | 1743001 | 990001 | 990001 |
| Requests | 150 | 150 | 150 | 150 |
| Rendered bills | 149 | 149 | 150 | 150 |
| Rendered sheets | 366 | 358 | 347 | 326 |
| Bills using emergency continuation | 50 | 42 | 63 | 42 |
| Initially planned on one page | 46 | 46 | 51 | 51 |
| Actually rendered on one page | 12 | 19 | 10 | 26 |
| Admitted single-page bills | 7 | 19 | 9 | 24 |
| Admitted bills | 104 | **130** | 103 | **126** |
| Admission per request | 69.3% | **86.7%** | 68.7% | **84.0%** |
| Distinct bank profiles among admitted bills | 92 | 110 | 96 | 109 |
| Median cover OCR regions among admissions | 108 | 103.5 | 106 | 101.5 |
| Median encoder tokens on cover among admissions | 1,019.5 | 1,001 | 1,006 | 964 |

The 350-sheet typography control in the appendices is a separate v5 replay. The 347-sheet control here used 500 profiles. A fresh request means newly drawn relative to the earlier audit. I used the fresh panel to diagnose intermediate revisions, so the final results on it are development measurements. The earlier panel is a regression test. Neither is a sealed final holdout. The test scripts use seed = base + 17 × zero-based ordinal. Cases refer to ordinals within a panel. Corrections can change actual shipment data, selected profiles, geometry and downstream decisions. Only the narrower probes below claim to isolate single mechanisms.

Fresh requests shared 102 admissions, gained 28, lost two and had 18 failures in both versions. The earlier panel shared 100, gained 26, lost three and had 21 failures in both. The two-sided exact discordant-pair probabilities are 8.68 × 10⁻⁷ and 1.52 × 10⁻⁵ if requests are independent. Shared carriers and iterative development limit that interpretation.

### How much is the checker?

I held the printed pages and Paddle output fixed, interchanged the old and revised Stage 3 checks, and reconstructed the old inputs' integrity records from the captured pre-print scenarios, final bundles and actual image bytes. All 104 original admissions replayed. A retrospective digest is useful for this comparison only. Future builds create the record before printing.

| Fresh 150 requests | Old checks | Revised checks |
|---|---:|---:|
| Earlier documents | 104 | 120 |
| Revised documents | 111 | 130 |

At a fixed checker the generation gain is 7 or 10 documents. At fixed documents the admission change is 16 or 19. These effects interact. Much of the yield improvement is better recognition of valid evidence. It would be misleading to attribute all 26 to new forms. The checker's ability to catch deliberately wrong answers also improved on the same archived controls.

**What still fails.** Ordinal 62 failed layout selection in both fresh arms. In the revised fresh run 19 rendered bills failed a subsequent check. The two lost former successes were 30, which moved vessel and loading port onto an attachment without adequate cover evidence, and 31, where the loading port wraps across two lines interleaved with another column in OCR order and a bare 3 no longer has a usable originals heading. The repaired reader recovers the port while withholding the count. On the earlier panel the three losses are 34, an unmatched shipped-on-board date, 75, unresolved equipment size and type, and 96, an unmatched marks span. Case 96's separate flash-point defect was addressed. The marks issue still prevents admission.

## 2. What is working

### Form construction and issuer identity

* [Geometric solver and source controls](r38-stationery-fixes-20261227/ancestry.md). Constrained resizing respects nested compartments, the primary cargo canvas and feasible cell minima. On 94 compiled validation trees, mean overlap with source rectangles measured by IoU improved from .94639 to .97503. Grossly displaced verified leaves fell from 27 to seven. No leaf center moved outside its original vertical interval. The corresponding 1,564 training controls improved from .96803 to .98236. These compare a tree with its own physical realization. They do not measure free-sampling accuracy.
* On 273 fixed v8.3 draws, stepped party triples fell from 52 to 34, including 43 to 25 on semi-ruled sheets. Hard failures rose from 53 to 56. Compact bodies that rely on a separate schedule are still hard for this writer. Enlarging them at the cost of the other fields would distort the source. [Inspection of remaining geometry](r38-stationery-fixes-20261227/residuals.md) distinguishes physically disconnected fields, different real field arrangements and rounding.
* [Packets, retry decisions, pinning and overflow](r38-stationery-fixes-20261227/reader.md). Header coverage is checked against the actual cargo tracks. Historical 94's original header was too narrow and failed the direct replay. The generator selected a usable replacement on the full run. Density relaxation, repair attempts and final dispositions are separate. Availability of emergency riders no longer signals that a rider was requested.
* [Bank, edition and prompt changes](r38-stationery-fixes-20261227/donors.md). The revised bank preserves the 500 source IDs, 414 B/L-family and 86 sea waybill profiles. Repeated named issuers retained one edition per instrument family in both screens. Short and long caption variants, administrative references, footnotes and document-type selections are checked for compatibility. The same profile ID in a historical file may represent different text. Pin the file digest.
* [Clause decisions and limits](r38-stationery-fixes-20261227/semantics.md). The offline revision separates receipt, execution, declarations and optional topics and removes unsupported preprinted shipment claims. Every revised cover contained its complete selected receipt option. Execution wording fit 138/149 and 139/150. The coverage of surrender language remains zero. Inferring a specific release obligation from the number of copies alone would introduce fabricated claims.

### What belongs to paper and what belongs to the shipment

In the [writer](../src/document_ocr/synthesis/flow_v8/clerk.py), a declaration previously entered through the same stream as goods. The chosen static copy could change when shortening the shipment. Now the page reserves its static text before entering rows. The writer fits complete receipt and execution options in priority order, tracks what it already printed and selects additional compatible notices from unused choices. The cargo statement uses the existing header when possible or a bounded reserved strip. Divider lengths that depend on the actual rows belong to the filled output.

The budget was informed by a coarse train-only observation. Of 600 historical real training covers, 487 had OCR regions of at least 40 characters centered at 50–75% page height with carrier, receipt, terms, particulars or related vocabulary. Summing their heights on an 842-point reference page gave median 19.44 points and upper quartile 31.53. This is a proxy that can include entered text and multiple columns. The implementation uses at most three lines at 5.6 points and 1.16 pitch, with 3-point lateral and 2-point vertical clearance and a protected body minimum. It tests full variants for fit before making the reservation. It does not truncate a clause into an unsupported assertion.

To test independence I held the earlier 150 packets fixed, provided an emergency callback with zero extra sheets permitted and shortened the first goods description to two words when it had at least three. In 123 paired comparisons the blank's lines or rules changed **59 times before, twice after the first separation and zero times after integration**. This only tests dependence on description length. Commodity-specific units and the declared document type are still legitimate inputs. On those fixed packets, 10 of 51 single-page requests fit before and 23 after the integrated changes. One obsolete malformed header failed as described above. The full retry-enabled run obtained 26.

A separate train-only estimate studied unambiguous gross-weight and measurement headings including unit lines beneath the same heading. Among 349 covers with both headings and an inline unit elsewhere on a numeric value, 294 had no redundant header units, 42 had both, 11 mass only and two volume only. [The shared table policy](../src/document_ocr/synthesis/flow_v8/table_delivery.py) uses a reproducible profile preference for optional tags. Unit evidence required to interpret a bare number always takes precedence.

### Tables, ink and shipment facts

| Independent check | Fresh revised | Earlier revised |
|---|---:|---:|
| Planned billed grids with reconciled total | 68/68 | 72/72 |
| OCR amount and total label in the right settlement column | 68/68 | 72/72 |
| Billed grids requiring grouped charges | 1 | 5 |
| Empty grids with no settlement disclosed | 3 | 8 |
| Cargo heading functions printed | 1,253/1,253 | 1,148/1,148 |
| Cargo headings within the expected OCR column | 1,240 | 1,139 |
| Bare-number pages retaining the unit evidence | 22/22 | 29/29 |
| Sheets with glyph/rule contact at 200 and 400 dpi, checked separately | 0/358 | 0/326 |

* [Table delivery and audit methods](r38-stationery-fixes-20261227/policy.md). The planner and painter agree on the primary compartment. All charges, total, headings and physical capacity are resolved before printing. Volumetric and weight rates use actual quantities. On the same 67 billed requests, the control retained both OCR label and total on 38, the revised run on 67. One more request acquired a billed grid. The earlier replay retained every total but had some local rate and currency OCR errors. Across the two runs all 22 cargo headings that crossed their expected column remained recoverable in the broader local area. This is a residual association risk.
* [Fonts and raster clearance](r38-stationery-fixes-20261227/placement.md). Corrected font advances, table insets, line fits and divider endpoints. On an independent set of 350 sheets the prior intersection counts were 33 at 200 dpi and 42 at 400 dpi. The isolated repair cleared both. The two integrated runs above checked 55,840 vector lines on 684 sheets. The ink check rerenders the page at controlled resolution. It does not imply perfect OCR on a degraded scan.
* [Scenario and evidence repairs](r38-stationery-fixes-20261227/parties.md). Package words, material, nested levels, equipment demand, indexed flash-point value and scale, carrier code, form type and competing reference captions are now handled explicitly. In a separate sampler stress test, 11,238 package rows across 10,000 scenarios passed the structural checks, including 624 dangerous-goods scenarios. Forcing a form style also used to change the shipment by skipping a random draw. After the fix all 250 forced scenarios matched their unforced shipment and disclosure controls, up from five. All 450 unforced scenarios checked against the immediately preceding revision remained identical.

## 3. What the evidence checks do and do not prove

The original 1,191/1,191 adversarial result is invalid because the external evaluator reversed its arguments. The repository now has a [replayable challenge driver](../scripts/audit_flow_v8_evidence.py) and [positive and negative controls](../tests/test_flow_v8_print_integrity.py). It first requires each unchanged admission to replay. It distinguishes schema rejection, noncanonical data, repair during alignment, a relevant field-level rejection, a different failure and an actual escape. Reversing the arguments raises an error.

The [builder](../scripts/build_flow_v8_stage3_dataset.py) and [print record](../src/document_ocr/synthesis/flow_v8/print_receipt.py) record a digest of the normalized, pre-Clerk shipment and document ID, as well as tracked mentions and their final page and region. An unexpected target change during printing fails. After OCR, only explicit alignment events on the original value at its original path can change an answer. Added or missing leaves also fail. This metadata stays outside the model input. A location proves a recorded mention refers to a printed region. It cannot certify every glyph, semantic decision or OCR association.

A second issue was stale OCR. Document IDs repeat across comparisons. Previously a cache could silently supply an earlier page or overwrite a repeated index. Each generated page and each OCR record now carries the PNG digest. The reader checks indices, duplicate keys, bounds, geometry and binding before reuse. Generation requires a clean destination. The replay verified all 358 and 326 final image bindings. Reused OCR came only from identical rendered bytes with the same pinned Paddle settings. Of the preceding build's images, 357/358, 324/326 and 148/149 fresh blanks qualified respectively. New images went through PP-OCRv6. During the earlier panel's OCR pass the process stopped at 280/326. The persisted cache resumed the remaining 46 and the completed panel passed the same checks.

| Accepted challenge cohort | Unchanged controls | Canonical mutations tested | Relevant OCR detection | Other rejection | OCR-only escapes | Changes caught against intent |
|---|---:|---:|---:|---:|---:|---:|
| Fresh original, original checks | 104 | 808 | 384 | 0 | 424 | 808 retrospectively |
| Fresh revised | 130 | 1,019 | 884 | 1 | 134 | 1,019 |
| Earlier panel revised | 126 | 999 | 869 | 2 | 128 | 999 |

Each row also excluded two invalid schema mutations. These are different cohorts. On the fixed 356 common archived controls the same 2,495 mutations went from 1,117 to 2,168 detections. See [field-level probes and residuals](r38-stationery-fixes-20261227/decode.md). In the two final runs, 262 OCR-only escapes remain, comprising 120 seal, 63 party identifier, 66 vessel and 13 material changes. A generated answer can be checked against the prior intent. An equally wrong assumption made before the intent was recorded could still pass that comparison. These artificial interventions are neither a natural labeling error rate nor a measure of verifier recall on real bills.

The last reader refinement handled spatially wrapped ports, plural originals captions, mixed-width parentheses and counts on the same rider as their heading. It retained competing counts and the requirement for corroboration of ambiguous letters. It increased the fresh result from 128 to 130 and the earlier result from 124 to 126. For example, 38 had a discharge port split after the opening of a terminal qualifier. OCR interleaved another column. The local geometry now establishes continuity. Ordinal 34 still has an ambiguous 0/O and no sufficient bill-number witness. Ordinal 58 now has a valid count but lacks other required evidence. Several earlier component checks in the appendices predate this change. Use the table above for the combined revision.

## 4. Certification under the original rules

I reused the [predeclared Layer 1c measurements](file:///C:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/scratch/certify_layer1c_full_audit.py), including its masked upper-text test, native upper punctuation features, middle-band rules and choice of denominator. I measured geometry on actual printed packets instead of resampling replacement layouts. The comparison set comprises 149 R35 validation and extended-validation bills. It has been used repeatedly for diagnostic evaluation, so a new confirmation panel is still needed.

| Gate and requirement | Fresh result | Earlier panel replay |
|---|---|---|
| G1 bank checks, filled and blank OCR hygiene | Pass. Zero flagged across the bank, filled pages and 149 covers in blank form | Filled screen clean. No second blank OCR audit on this arm |
| G2 no overlap above 10⁻⁴ normalized area, under 5% stepped full-ruled pairs, under 2% compressed blank lines | **Miss**. Zero overlaps, 6/115 stepped (5.22%), 1/6,909 below 70% width | Pass. Zero, 3/110 (2.73%), 1/6,966 |
| G3 punctuation AUC ≤ .62 and range checks | **Miss**. .6545, ranges clear | Pass. .6120, ranges clear |
| G4 masked upper text AUC ≤ .94, complete-address tell below 15%, no fallback phrase | **Miss**. .9915, 0%, zero | **Miss**. .9932, 0%, zero |
| G5 mean lowercase ≥190 and alphanumerics in long regions ≥120 | Pass. 248.1 and 136.1 | **Miss**. 219.8 and 119.7 |
| G6 at least 70% of visited documents admitted, originals first rejection ≤2% | Pass. 130/149, 2/149 | Pass. 126/150, 0/150 |
| G7 median Jaccard below .35, both uniqueness rates over 75%, positive lexical growth | Pass on shared 500. .1003, 96.5% cargo and 79.6% cover, +16 words per 25 profiles at the final interval | Same artifact |
| G8 visual review | Mixed. Clear improvement in tables and cargo separation. Remaining disjoint grids and repetitive headings | Stress replay, no independent blind grading |

G1 is a specific text and bank hygiene check. It cannot prove the impossibility of disclosing personal data. G2's screen uses shipper and consignee, unlike the three-party source-tree statistic. Upper stars, quotes, numbered boxes, exporter and booking references were 37.7%, 42.3%, 9.2%, 22.3% and 3.1% on the fresh admissions. The corresponding values on the earlier panel were 34.1%, 42.1%, 8.7%, 20.6% and 3.2%. G5's real diagnostic values are 321.3 and 180.8. The earlier replay G5 had reached 120.6 before the final two recovered admissions. Those admissions stay in. A 0.3-character miss is small compared with the lexical result.

**Why wording remains a blocker.** The [feature and source ablations](r38-stationery-fixes-20261227/lexical.md) reproduce how punctuation worsened when optional units disappeared and generic compact references became common. Restoring appropriate unit options and correcting captions recovered part of the change. The original fresh control scored .5855 and .9886 on G3 and G4. Corrected stationery still makes the population easy to recognize. Even after filtering to caption vocabulary, unigrams score .8830 and words plus pairs .9738. The latter can include pairs that cross a field. In the previous iteration, restricting pairs to one actual region still scored .9599. The difference is distributed across cargo, routing, service, party and reference headings. Adding synonyms or making the legal footer longer cannot be assumed to resolve it. AUC measures separability under this particular classifier. Its relation to extraction loss has not been established.

### Visual checks

The [local gallery](../artifacts/r38-stationery-fixes-20261227/index.html#52) shows the first six requests and fourteen diagnostic examples selected to expose improvements and problems. The left and right sides use the same ordinal. Select **Blank** to separate the form from the entries or **All pages** to check continuation. Select a page for its native pixels.

* [52](../artifacts/r38-stationery-fixes-20261227/index.html#52) now fits the shipment on the cover. The declaration is separate from the commodity description, the identifiers fit in the left column and the charges reconcile. The empty upper-right compartment is still very large.
* [9](../artifacts/r38-stationery-fixes-20261227/index.html#9) prints a complete charge schedule and more actual equipment rows. The floating reference box and broken steps in the party grid remain. [28](../artifacts/r38-stationery-fixes-20261227/index.html#28) has another conspicuous interruption.
* [123](../artifacts/r38-stationery-fixes-20261227/index.html#123) has repeated title and carrier areas. A blank monetary grid is allowed when settlement is undisclosed. There is still a difference between the absence of a false charge and an aesthetically coherent document.
* [30](../artifacts/r38-stationery-fixes-20261227/index.html#30) and [118](../artifacts/r38-stationery-fixes-20261227/index.html#118) show a lost and a gained admission. The gallery deliberately includes rejected examples.

## 5. Does Paddle now give the extractor a more realistic input?

**For whole-document geometry and the spatial distribution of token types, yes in both panels. For the width and height distribution of regions on the cover, no in both.** The realistic single-page population is also still too small. In 149 real comparison bills, 60 have one page. Of 600 historical real training bills, 191 have one page. The two revised runs have 19/149 and 26/150 before admissions. They started with only 46 and 51 one-page requests. Even perfect execution of every planned single would not by itself reproduce the 60/149 comparison mix.

I replayed actual OCR with the same tokenizer and [spatial alignment](../src/document_ocr/training/spatial_alignment.py) as the prior [model-input audit](r38-stationery-review-2026-12-27.md). No example was clipped. Histograms use tokens attached to regions. The features include token position, log width and height of the parent region, spatial transitions, region roles and token class jointly with position and role. A candidate covers a real reference if its cosine similarity is strictly greater than that real example's similarity to its third nearest other real example. For each of 149 references, if h of n candidates qualify, the probability of coverage from a uniform draw of k is 1 − C(n−h,k)/C(n,k). I averaged those exact probabilities, using 100 candidates unless specified. Scores are percentages and may be low because these representations emphasize particular features of the OCR. They are neither an F1 prediction nor a universal realism scale.

| Candidate population | Cover geometry | Cover size | Cover order | Cover token types | Whole geometry | Whole order | Whole token types |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fresh original, admitted | 50.48 | 68.62 | 59.35 | 27.07 | 36.98 | 40.33 | 13.76 |
| Fresh revised, admitted | 46.67 | 46.47 | 51.41 | 29.29 | 50.88 | 40.03 | 26.61 |
| Earlier original, admitted | 49.84 | 67.11 | 56.41 | 22.45 | 39.30 | 38.59 | 17.81 |
| Earlier revised, admitted | 45.65 | 51.35 | 56.66 | 25.78 | 47.43 | 51.96 | 25.10 |
| Modernized donor comparison | 56.38 | 47.89 | 63.11 | 58.21 | 54.47 | 54.36 | 54.45 |
| 150 historical training bills | 74.56 | 71.92 | 74.26 | 74.40 | 68.05 | 67.58 | 66.30 |

The diagnostic population has been consulted in past work. The historical comparison uses a fixed random sample of 150 training bills, seed 20261227. The donor arm is the archived [baseline build](r38-r34v2-baseline-build-2026-12-26.md). Its geography, OCR origins and lengths differ. These controls supply context, without proving any relative performance ranking. The [machine-readable results](r38-stationery-fixes-20261227/results.json) contain the remaining features, raw and common cases, admissions, dispositions, mutations and hashes.

* Keeping only the same 102 accepted fresh IDs, whole geometry improved 37.58 → 48.32, whole token types 14.09 → 20.81 and cover size fell 69.80 → 42.95. Among the 100 common earlier admissions these moved 39.60 → 45.64, 18.12 → 23.49 and 67.79 → 55.70.
* I also equalized the candidate mix by taking the smallest available count across old, new and real in each of nine strata. The strata cross one, two or three-plus pages with zero, one or two-plus equipment records. I multiplied the no-hit probabilities across strata. For 88 fresh draws, whole geometry moved 36.49 → 41.88 and whole token types 13.23 → 19.42. For 86 earlier draws they moved 38.91 → 42.35 and 17.36 → 19.35. Gains shrink with matched composition. Some of the improvement comes from pagination.
* Across all raw bills, whole geometry coverage among the 60 real singles increased from 24 to 35 fresh and 20 to 29 on replay when allowing all candidates. Among the other 89, it went from 51 to 52 and 50 to 48. Multi-page coverage is still an open problem.

### Localizing the adverse cover change

For each paired raw ID I rebuilt the original 12 × 12 region-size histogram using the actual encoder tokens. I checked that summing contributions reconstructed the measured descriptor. I then exchanged the contribution from one area at a time between earlier and revised output, recomputed normalization and measured coverage again. The band experiment uses token Y. The role experiment assigns each token's interpolated center to the proposed compartment containing it, with a separate bucket outside compartments. Rotation, skew and boxes crossing a boundary make this an approximate attribution.

| Cover size coverage on raw outputs | Fresh | Earlier replay |
|---|---:|---:|
| Earlier documents | 66.50 | 69.27 |
| Revised documents | 45.23 | 48.36 |
| Revised with original top half measurements | 50.68 | 53.93 |
| Revised with original lower half measurements | 59.29 | 66.05 |
| Revised with original cargo body only | **58.43** | **62.44** |
| Revised with original legal-prose boxes only | 47.17 | 52.76 |
| Revised with original freight charges only | 45.64 | 55.45 |
| Revised with original cargo body, cargo headings and freight including totals | 61.15 | 63.74 |
| Earlier with revised cargo body only, reverse check | 51.85 | 62.41 |

This assigns most of the **measured loss** to the cargo area. It is a feature substitution, without a new print or OCR pass. It does not say which individual code change caused how much of the loss. Simply restoring the old cargo behavior would also restore missing charges, bad rates and declarations inside the goods descriptions. The right comparison for a new writer is on the repaired forms with the same valid information and physically feasible alternatives.

On the fresh panel, average tokens assigned to the body went from 224 to 215.4, while on the earlier panel they stayed near 220. In both, tokens in very wide, low-height OCR regions inside cargo increased. For example, size bins (11, 3) rose from 11.6 to 16.5 and 9.3 to 13.4 mean tokens. Under the log transform those bins mean roughly ≥56% of page width and 0.56–1.00% of page height. Tokens in very narrow regions of freight charges, bins (6, 3), also rose in both. Printed text and its segmentation matter even with sound walls.

The change persists on digital-only matched requests, where the full pool of 72 fresh digital cases covers 50.34% → 20.13% and 77 earlier digital cases cover 52.35% → 34.90%. It also persists using all 600 real training bills as anchors with the same three-neighbor construction. Coverage using every candidate goes from 25.0% to 18.5% and 24.83% to 18.83%. The larger anchor set has smaller neighborhoods and a different absolute scale. There is no basis to attribute the loss solely to scanner noise or the final admission filter.

## 6. Reproduction, runtime and limitations

The intended current bank is [revised.jsonl](../artifacts/flow_v8/layer1c_stationery_bank_v2/revised.jsonl) with its [manifest](../artifacts/flow_v8/layer1c_stationery_bank_v2/revised.manifest.json) and [field changes](../artifacts/flow_v8/layer1c_stationery_bank_v2/revised.changes.jsonl). These local artifacts and the gallery are outside version control. The original source bank was preserved. The [bank instructions](r38-stationery-fixes-20261227/donors.md) reproduce all three files byte for byte from the pinned input. The output SHA-256 for the bank begins `30800c48464e`. Earlier development files called `profiles` or `production` are intermediate snapshots. An invocation without a bank does not reproduce this treatment.

The following commands describe the public path. Use the project training environment with its synthesis dependencies and the separate pinned Paddle environment. Set `TRAIN_PYTHON` to the training interpreter, run at the repository root and use fresh output directories. The audit used an instrumented copy of the builder to retain private intermediate objects for the vector and ownership probes.

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/scripts:$PYTHONPATH"
out=artifacts/flow_v8/replay-stationery-1743001
bank=artifacts/flow_v8/layer1c_stationery_bank_v2/revised.jsonl
"$TRAIN_PYTHON" scripts/build_flow_v8_stage3_dataset.py --phase generate \
  --out-dir "$out" --n-raw 150 --base-seed 1743001 --mode-a-ratio 0.85 \
  --flow-steps 24 --bundle-version v8.3 --linguistics-model none \
  --stationery-bank "$bank" --save-blank-dir "$out/blank_png" \
  --gallery-limit 0 --raster-workers 5
environments/paddle-ocr/.venv/bin/python scripts/build_flow_v8_stage3_dataset.py \
  --phase ocr-only --out-dir "$out" --ocr-workers 2 --device gpu:0
"$TRAIN_PYTHON" scripts/build_flow_v8_stage3_dataset.py \
  --phase gate0 --out-dir "$out" --target-clean 150
"$TRAIN_PYTHON" scripts/audit_flow_v8_evidence.py "$out"
```

Repeat with 990001 and another directory for the historical requests. The physical contract is active. The pinned topology, geometry and dataset-manifest digests start with `facd32093902`, `547dfc4549ac` and `ecf27db60427`. The bank rebuild used 20261231. The specific model checkpoints, 24 integration steps and request counters matter for reproducibility. The unused legal-rate argument was removed. Use the same packet recipe when comparing arms. A previous generated manifest without a print record and per-page digests is unsuitable for direct reuse with these checks.

The private local checkpoint root is `~/.local/share/documentparsing/checkpoints/r38-stationery-fixes-20261227`. The fresh and earlier printed outputs are `verified` and `regression`. Corresponding final gate exports are `release` and `replay4`. The older `final` folder is an intermediate bank experiment. The paired controls are `reference` and the previous audit's `bank500`. `score.py`, `bands.py` and `byrole.py` implement the matched and feature-replacement probes. `controls.py`, `dossier.py` and `lex.py` produced reviewed outputs. Private inspection data is unnecessary for ordinary generation. No part of the production pipeline loads the private diagnostic objects.

### Throughput

* On 149 fixed eligible packets with no extra sheets allowed, I alternated the old and revised writers in old/new/new/old process order, one warmup and five timed rounds per process. Median elapsed time per 149 was 2.2649 → 1.1658 seconds, peak process RSS 625,956 → 623,508 KiB. Fully conserved under that budget rose from 86 to 104. This includes profile selection and validation and excludes layout inference and OCR.
* In the short end-to-end generation benchmark I ran the same first 24 requests, including GPU layout, five raster workers and blank output. Wall seconds were 30.86 and 30.48 before, 29.34 and 29.96 after. Peak RSS was 1,510,308 → 1,517,028 KiB. Extra pages affected 11 versus eight documents. Generation averaged 30.67 → 29.65 seconds for the same number of requests. This includes the benefit of rendering fewer sheets.
* The large 150-request instrumented comparison took 133.29 → 211.52 seconds for generation with marked concurrent GPU contention. The layout portion alone went 54.4 → 127.1 seconds. Peak process RSS went 1,524,852 → 1,516,280 KiB. Gate-only replay took 8.36 → 9.00 seconds, user CPU 7.99 → 7.98, peak RSS 104,028 → 108,204 KiB. The saved control used fewer checks. The extra cost includes a manifest check and more final admissions. Image reuse makes total OCR wall times incomparable. The short benchmark supports local generation parity, while a production-volume end-to-end speed claim remains unverified.

### Test scope and handoff

The final combined run passed 672 tests in 76.46 seconds, with process peak RSS 1,146,024 KiB. It covered both Flow v8 test locations, the R35 schema and linguistic guard, the large-carrier profiles, the R37 package, plausibility, loads, freight, service, acceptance, party, disclosure, seal and audit suites, and the R38 baseline validation. It excludes unrelated training and integration suites. In the course of this work I also corrected stale test fixtures. The routing and scenario appendices explain which earlier assumptions failed and how the assertions were preserved.

I checked the production edits against the entry snapshot for new Ruff diagnostics, verified the syntax trees were unchanged by final wrapping of long prompt and error literals and reproduced the offline artifact byte for byte after formatting. Some unmodified lines in touched modules and existing tests still exceed the repository line-length limit. The current tree is a development working copy and includes earlier work. No checkpoints, source training splits or old banks were overwritten.

## 7. Remaining decisions in order

1. **Keep the corrected print and evidence contracts fixed for the Clerk investigation.** Compare complete feasible cargo presentations on the same form and shipment. Measure actual freight contents, unit and row ownership, where declarations sit, the number and width of lines per cell, grouping after Paddle, and single-page versus multi-page outcomes. The substitutions in section 5 prioritize this work. Physically credible variants and the two direction checks are more useful than tuning a global width histogram.
2. **Test form-family consistency across the entire cover.** Instrument, issuer, caption style, table span, reference grouping, role multiplicity and usable space should vary jointly. Compare unseen issuer groups. The present classifier still separates multiple families of captions even after removing prominent words. Extra generic phrases are unlikely to resolve the underlying structural issue.
3. **Isolate remaining layout failures on fixed trees.** Separate real steps from differences in which groups own a wall. Cases 9 and 28 warrant composition work. Repeated title and bill-number roles and the interaction between a separate schedule and the cargo capacity test warrant review. A universal hard snap or deleting every repeated field would damage valid examples. No new Flow checkpoint is justified by the aggregate lexical score alone.
4. **Reassess with new issuer groups, a sealed panel and a matched KIE comparison before scaling.** Preserve all denominators, current gates, valid controls and counterfactual failures. Confirm that gains apply to high-load and short bills and that common-case input coverage is retained. The final claim about surpassing R34v2 requires real-document extraction under the same schema and budget. No such extraction result is claimed here.
