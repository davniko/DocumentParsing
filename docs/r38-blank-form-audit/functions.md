# Can the blank form assign a different purpose to each repeated box?

28 December 2026 · [Aggregate measurements](functions.json) · [Earlier single-field and print investigation](../r38-layer1-qualification/stationery.md)

**Yes for printing. We lack enough evidence to certify the actual decisions.** In the depth arm, 65 of 150 covers contain identical headings in at least one of four important roles. Keeping every box, type size and line position fixed, I reduced that count to 47 using agreement from three distinct source groups. All 43 changed lines passed vector checks and exact normalized readback from PDF. Of 23 groups changed, 15 were signatures. For signatures, even the training data cannot support a proper transfer test under that split. Leaving signatures untouched clears all four roles on just four of the original 65 covers.

This is a diagnostic CPU replay in memory. No filled document, new training record or production change is part of it. The heading alternatives were written independently from a small vocabulary of functional codes. No original text or private values were transposed. A successful print test shows physical feasibility only. The semantic assignments are hypotheses.

## What is colliding

The [stationery lookup](../../src/document_ocr/synthesis/flow_v8/stationery.py#L386) accepts a region override. Zero of 500 revised profiles have one. For a known role [caption selection](../../src/document_ocr/synthesis/flow_v8/clerk.py#L1935) remembers an already used heading and returns it anyway. [Compact selection](../../src/document_ocr/synthesis/flow_v8/clerk.py#L5235) responds to width, height and placement. It encodes an abbreviation choice. All 500 classifiable full/compact reference pairs and 477 classifiable routing pairs retain the same purpose. In all 500 profiles at least one freight heading indicates a payment location. None supplies the observed advance versus terms pair. The [carrier-specific signature override](../../src/document_ocr/synthesis/flow_v8/clerk.py#L3658) also has a single value shared across signature regions. That can carry information and must be protected.

In depth, pairs identical to a full or compact heading of their assigned profile account for 23/30 duplicate signatures, 15/15 freight payment prompts, 13/14 routing and 19/20 reference duplicates. Each remaining repeated signature string begins with one of the two carrier-specific override forms, on seven depth, six release and seven local covers. These counts match printed strings after normalization. They do not prove which call wrote a coincidentally identical string. The printer cannot infer a missing distinction between parties to a signature or between an administrative form identifier and a transaction reference.

## How much source evidence exists

I reused the [source bindings and split checks](../r38-layer1-qualification/stationery.md) on 1,564 training and 94 validation fronts. I compared the first page of each saved **blank** vector specification in the 150 release, 150 depth and 150 local qualification packets. These are related arms. The saved blank can include decisions made when assembling the bundle. This is a measurement of that surface and the upstream proposals, with no Clerk execution.

Each row below counts training covers within a proposal role. Repeated means there are at least two such boxes, even empty. Readable requires two boxes with Latin letters in static text, no unresolved lines and every included line at least .95 OCR confidence. Duplicate means any two readable boxes have identical whole-region alphanumeric content after uppercasing. Two cues requires at least two readable first lines with recognizable leading functions. Different requires at least two distinct functions. Complete requires a cue for **every** occurrence. Groups count isolation components among complete cases. Confirmed counts complete cases for which every broad role also agrees with the granted role and has no explicit objection. This last test corroborates only the broad role.

| Role | Repeated | Readable | Duplicate | Two cues | Different | Complete | Groups | Confirmed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Signature | 322 | 253 | 7 | 179 | 179 | 178 | 3 | 77 |
| Freight payable | 195 | 156 | 0 | 129 | 129 | 128 | 29 | 22 |
| Other route | 136 | 135 | 0 | 117 | 113 | 108 | 36 | 9 |
| Other reference | 366 | 250 | 1 | 209 | 207 | 138 | 22 | 5 |
| Freight charges | 97 | 60 | 0 | 55 | 53 | 55 | 4 | 0 |
| Freight totals | 20 | 20 | 9 | 18 | 7 | 18 | 10 | 2 |
| Carrier receipt | 35 | 28 | 0 | 16 | 12 | 16 | 5 | 1 |
| Other static | 569 | 320 | 4 | 108 | 85 | 37 | 5 | 3 |
| B/L number | 80 | 62 | 35 | 54 | 16 | 53 | 19 | 7 |
| On-board stamp | 24 | 3 | 0 | 0 | 0 | 0 | 0 | 0 |
| Page number | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

I used exploratory first-line cue families observed in training, stripping leading numbering and adding known bank abbreviations. Unrecognized or missing leads abstain. A line with multiple functions can only vote for the leading one. The earlier routing and reference categories cover origin, inland movement, terminal, transshipment, instructions, delivery status, reference owner, document and form IDs, rider count, exchange, commodity and related administrative functions. Signatures distinguish explicit carrier, shipper and agent prompts. Freight separates payment location, prepaid or collect location, payer, combined location/payer, advance and contractual terms. The secondary roles use narrower cues such as aggregate versus prepaid/collect totals, charge title versus column label and received quantity versus shipment declaration. The JSON gives the observed combinations. This is weak evidence from issued forms. A generic signature prompt may omit the owner, and apparent text can be a clause or column heading. The distinction between native text, reading and verified purpose matters here.

* Of 178 fully cued signature groups, 172 pair carrier and shipper, six pair agent and carrier. **176 of the 178 belong to one isolation component**. The second pairing appears in only one component. None of the six validation covers with repeated signatures has complete cues.
* Of 128 complete freight groups, 73 pair advance with contractual terms, all within one component. Payment location with prepaid location occurs 29 times across 16 components. Prepaid with collect occurs 13 times across four. A frequent convention may have very little independent replication.
* The most common complete reference group combines commodity classification, exchange and form number on 57 training fronts. None of those purposes is represented by the reference cues in the bank. Apparent duplicates can also be legitimate. B/L numbers and generic totals specifically argue against a universal uniqueness rule.

## A test that hides the query headings

Use complete training examples of the same role and multiplicity as candidates. Hold out the query shipment, isolation component and visual cluster. Validation cluster labels are unavailable and only the other exclusions are informative there. For each candidate, match boxes by minimum total mean squared normalized corner error with the Hungarian algorithm. Add the mean squared error in the existing [46-role layout representation](../../src/document_ocr/synthesis/flow_v8/stationery_style.py#L49) to the mean matched error. No words, filled data or issuer IDs are query features. Upstream roles themselves can reflect the original reader's knowledge.

Vote on the entire function tuple in query order. Use the nearest example from each of three different training isolation components, resolve ties by closest supporter and abstain if fewer than three components qualify. No target uniqueness constraint applies here. I also ran a five-shipment control under the same query exclusions. The splits were already used in development. This test is blind to query captions at inference, with no claim of untouched external validation.

| Role | All eligible train, exact | All eligible validation, exact | Unanimous train, exact | Unanimous validation, exact |
|---|---:|---:|---:|---:|
| Route | 54/104 | 8/10 | 44/45 | 5/5 |
| Reference | 74/137 | 6/12 | 9/9 | 2/2 |
| Freight payable | 52/126 | 3/3 | 37/38 | 3/3 |
| Signature | 0 eligible | 0 eligible | 0 eligible | 0 eligible |
| Carrier receipt | 4/16 | 2/2 | 2/14 | 2/2 |
| Freight charges | 3/55 | 0 eligible | 0 eligible | 0 eligible |

Only complete targets with enough neighbors are scored. Requiring every occurrence correct exposes losses that field averages hide. In training, predicting merely whether at least two functions differ succeeds on 102/104 routes, 136/137 references and 126/126 freight groups. Always predicting different is already strong in these populations. Ignoring order improves route recovery from 54 to 73 but leaves reference and freight unchanged. The latter errors involve choosing the wrong combination itself.

**Selection bias changes the verdict.** I also tested every unanimous prediction assigning mutually distinct purposes against whatever cues survive on partially labeled groups. In training the proposals contradict a known cue on 2/2 routes, 2/3 references and 8/28 freight groups. In validation contradictions occur on 1/1, 1/15 and 1/2 respectively. Partial compatibility cannot verify the other missing fields. Of 26 such signature proposals in training, 25 lack even one checkable cue. Five-shipment voting creates two fully scorable signature groups in training, still zero in validation. On five fully scorable validation reference groups with unanimous distinct assignments it gets two right. An automatic promotion gate based on agreement would therefore be unsafe.

## Frozen synthetic print experiment

Within a cover and role, only consider a repeated printed heading when neighbors unanimously propose different functions for **all** occurrences. Require an authored test heading for every function, one straight line per occurrence, exact normalized membership of each old line in the assigned profile's full or compact alternatives and no width matching or allowed overlap. Preserve numbering, case treatment and terminal colons where present. Skip the entire group if natural advance at existing horizontal scale exceeds the original line rectangle. Only text may change. Run the existing [geometry checks](../../src/document_ocr/synthesis/vector_pdf/schema.py#L209) with horizontal ink bounds before and after, [render the cover](../../src/document_ocr/synthesis/vector_pdf/renderer.py#L320) in memory, then require normalized PDFium text within each changed line's original bounds to match. No OCR rerun. Edited PDFs were discarded.

| Arm | Four-role duplicate covers before | After five shipments | After three components | After three components, signature protected | Changed lines verified, three components |
|---|---:|---:|---:|---:|---:|
| Release | 61 | 44 | 46 | 57 | 40/40 |
| Depth | 65 | 41 | 47 | 61 | 43/43 |
| Local | 65 | 42 | 47 | 60 | 46/46 |

In depth the three-component arm cleared 15/30 signature, 6/15 payment, 1/14 routing and 1/20 reference duplicates. Six additional signature proposals were protected because they fell outside the profile strings. A single cover can have more than one problem. This addresses a visible symptom with a physically measurable test. No evidence here certifies an assigned owner, preserves downstream fact compatibility or establishes improved real-document extraction.

## Decision for Layer 1

1. Preserve the region-level interface and frozen physical baseline for testing. Make each repeated occurrence carry its intended function, party or qualifier, whether repetition is intentional and whether it is a heading, field, table column or declaration. Then select full or compact text for that occurrence. Keep unresolved purposes explicit. A renderer alone cannot choose them.
2. Prioritize independent review of signature owners outside the dominant component, reference triplets, partially visible payment prompts and charge-title versus column pairs. Recover their source context and static-only evidence, audit each occurrence against adjoining compartments and sample by independent form families. Existing cues are useful for choosing where to inspect. A classifier trained exclusively on complete groups would miss the documented contradictions.
3. For each reviewed family, test complete and partially observed groups separately under family holdout. Check precise ordered purposes, legitimate repetition, contradiction rate, coverage and physical readback. Protect any shipment-specific text. Keep the two counterfactuals as print controls until independent semantic checks exist. The available evidence does not justify another topology or geometry run just to repair this heading-selection fault.

The [aggregate file](functions.json) contains the profile comparisons, all and selective support by split, class combinations, held-out partial conflicts and print outcomes. In the voting tables, keys 1, 3 and 5 give minimum supporting votes within the specified neighbor budget. The partial checks use the labels `iso` for three isolation components and `pred` for five shipments. Omitted event counters mean zero. Class codes are diagnostic categories. No source strings, page identifiers or rendered samples are published.
