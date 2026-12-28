# Printed receipts, execution, disclosure and repeated wording

## Finding and scope

The [earlier paired audit](../r38-stationery-review-20261227/semantics.md) found the shift before OCR. The generic stationery path supplied carrier receipt wording on 108 of 150 covers by one specific expression. The authored profiles supplied it on only five. A large vocabulary and a diversely worded set of clauses could still assign nearly every profile the wrong communicative function. Randomly drawing from those options at every cell caused an independent recurrence problem.

The replacement preserves the existing 500 synthetic profiles and their IDs. It assigns two functions explicitly, a cargo receipt and a statement about issue or execution. It maintains full and compact realizations of each function, then offers additional clauses. This is printed text for the carrier form. It never writes a shipment-specific release instruction, changes the number of originals, or asks the extractor to infer a shipment fact from a general carriage clause.

Everything in this section through the bank check uses **training controls and the reviewed synthetic bank only**. The previously seen 149 evaluation bills are a comparison panel. They cannot serve as new unseen evidence of KIE transfer.

## Reproduction and population

- The calibration file was `data/curated/mpci-bl-r34-paddle-spatial-v1/real-train.jsonl`, 600 records, SHA-256 `ad917e7b5fbbe3e30be5dd7eae580a187d57d3df26620c2be115bc43cf23f07e`.
- The synthetic source was `artifacts/flow_v8/layer1c_stationery_bank_v1_certified.jsonl`, SHA-256 `c0c82463f59aeabd46b3c3a03e51688bfe6cde43aecb997c2e43a5ac68cf6840`.
- The resulting offline bank at `artifacts/flow_v8/layer1c_stationery_bank_v2/profiles.jsonl` has SHA-256 `1d4344549a66cd8501c0350a0cf64b929d43deb8d50baa9b23c35c6a858de26e`, seed 20261231. The source and result have 414 B/L-family and 86 sea waybill profiles each.
- The [offline policy](../../src/document_ocr/synthesis/flow_v8/clause_policy.py) uses a separate random stream per profile for primary text, a separate heading stream, and a seeded permutation of sorted profile IDs for distributing support clauses. The [bank builder](../../src/document_ocr/synthesis/flow_v8/stationery_bank.py) verifies the approved input digest and validates each result. The builder also changes other profile fields as described in the bank analysis. An independent call to `revise_clause_bank` on the source reproduced all five prose fields on all 500 released profiles. No API calls, training, or raw donor-text lookup are required to run the policy.

I concatenated the first page's regions in supplied order, lowercased, kept ASCII letters and digits only, and counted at most one hit per phrase per cover. These are visible textual conventions. The counts understate occurrences when OCR corrupts or interleaves a phrase. Repeated layouts count repeatedly, consistent with calibrating the observed document population.

The three bits below, in order, indicate “apparent good order and condition”, “received by the carrier” and “in witness”. Samples use the joint distribution. The result is a wording choice expressed by new composition, with no training phrase dictionary containing names, locations or other shipment details.

| Three observed cues | Without sea waybill cue | With sea waybill cue |
|---|---:|---:|
| 000 | 35 | 8 |
| 001 | 68 | 1 |
| 010 | 6 | 0 |
| 011 | 26 | 3 |
| 100 | 90 | 43 |
| 101 | 175 | 10 |
| 110 | 10 | 29 |
| 111 | 72 | 24 |
| Total | 482 | 118 |

I rederived all 16 cells exactly. This source lacks a dedicated document type label. The split uses occurrence of “sea waybill” anywhere on the cover as a **proxy for a printing convention**. Text in generic terms offering multiple alternatives can trigger it. Narrowing the check to the top quarter reduced the count from 118 to 54. A standalone line matching an optional non-negotiable or express qualifier and “waybill” or “sea waybill” in the top 30% found 121, including forms that also mention a B/L. That latter group has 9 witness cues, compared with 38 under the implemented proxy. Therefore the exact conditional rates carry uncertainty. Neither the proxy nor a title match controls shipment type, negotiability or release policy. Those depend on the actual synthetic target.

For receipt qualifications I counted the overlapping first-page cues “otherwise stated”, “otherwise noted”, “otherwise indicated”, “except as” and “as noted” on 348, 157, 30, 43 and 3 train pages. Those are relative weights for qualifier families. They are not occurrence estimates for the complete sentences used by the writer. An initial uncalibrated pass put “as noted” on 165 of 500 profiles. The released bank has two. This is one reason to check wording again after correcting the high-level functions.

## Independent bank checks

Each primary pair consists of the first two full alternatives. Before the change the slot indices had no such functional guarantee. “Any” considers all optional text, including middle, micro notices, additional cover text and cargo footer. It deliberately overstates what a finished document will show.

| First-page cue | Real train /600 | V1 primary /500 | V2 primary /500 | V1 any /500 | V2 any /500 |
|---|---:|---:|---:|---:|---:|
| Apparent good order and condition | 453 | 17 | 371 | 31 | 371 |
| Received by the carrier | 170 | 13 | 145 | 17 | 146 |
| In witness | 379 | 5 | 314 | 16 | 314 |
| The face hereof | 5 | 470 | 0 | 498 | 0 |
| The number of originals stated | 1 | 451 | 0 | 473 | 0 |
| Verified gross mass | 0 | 1 | 0 | 469 | 0 |
| The carrier against any loss | 0 | 13 | 0 | 405 | 0 |

All 500 V2 compact pairs express the same observed cue bits as their full pairs. Eligibility checks exclude generic instructions to surrender originals and the prior clusters of unsupported cargo-specific warranties. An execution statement can discuss several originals conditionally. It cannot certify that any originals were actually issued. The policy excludes B/L-specific supplemental notice wording on waybills, with a second full-profile check and [document-specific compatibility](../../src/document_ocr/synthesis/flow_v8/stationery.py) at binding time. These checks are bounded to the reviewed synthetic archive. They do not establish legal validity or arbitrary free-text safety.

For combined vessel and voyage headings, “vessel name” and “intended vessel” appeared in 145 and 55 full options. Those strings occurred in 8 and 1 of 600 upper halves in training. The revised writer uses combined vessel/voyage alternatives for those options and preserves separate vessel-only semantics. Combined options containing a voyage cue rose from 418 to 471. The remainder include concise existing options such as “Ocean Vessel”. A measurement title ending in the literal parenthesized CBM occurred in 144 profiles, while normalized “measurement cbm” appeared in only 16 of 600 training upper halves. All 144 are now neutral at the bank level. The actual unit decision still belongs to the table writer when it prints values.

### Diversity and its limits

An initial replacement pass sampled neutral support independently per profile. Its printed-function frequencies improved, but the original G7 audit found only 66.7% distinct cargo footer strings and 71.6% distinct full legal text. The revised allocator reserves existing eligible text by print role and distributes eligible unused alternatives before reusing one. Topic selection considers current profile composition. Middle and micro replacements stay in their respective pools. The source offers 62 distinct general conditions, 213 cargo-detail clauses, 426 equipment clauses, 128 freight clauses and 204 routing clauses under the policy's topic rules. Portable support excludes release obligations, instrument-specific wording, numbers, cross-references, venues and several directional or legal qualifiers. This is still a finite pool with unequal topical coverage.

I ran the prior `certify_layer1c_full_audit.py::audit_stationery_bank` against the release. All 500 passed validation. Distinct stripped lowercase strings were 96.5% for cargo footers, 79.6% for full legal clauses and 90.1% for additional cover notices. The last 150 profiles introduced 96 words, equivalent to 16 per 25 profiles. Across all 124,750 pairs the median three-word prose-shingle Jaccard moved from 0.1248 to 0.1003 and the maximum from 0.3602 to 0.2696. These meet the historical G7 numerical thresholds.

A stricter lowercase alphanumeric check, including punctuation removal, reveals a cost. Footers had 1,077 distinct strings out of 1,130 before and 1,081 afterward. Full legal clauses went from 1,315 of 1,456 to 1,158, additional clauses from 2,928 of 2,994 to 2,682 and compact options from 972 of 1,499 to 490. Full primary receipts use 461 different literal openings including their accompanying sentence, with at most three copies each. Compact receipts have only 33 and the most frequent appears in 71 profiles. Compact scarcity matters most on cramped forms. Measure their actual use after fitting. Five source profiles had an exact repeated sentence in their available pools, versus zero in V2. One V2 profile still has equivalent options after stripping punctuation and case.

## Physical and OCR evidence

The controlled integrated builds each requested 150 starts, base seed 1743001, and produced 149 filled documents. This comparison uses each arm's raw 149, then its own accepted subset. The [Clerk](../../src/document_ocr/synthesis/flow_v8/clerk.py) and other components also changed, so any acceptance difference is a combined change. Each V2 profile's prose fields matched its released profile. I read the actual preprinted vector text in `blank_document_spec.pages[0]` and the corresponding first page of the final Paddle OCR. Comparisons here use the frozen `profiles.jsonl` build before the small additional amendments below. The reference real pages come from `validation-r35.jsonl` and `validation-ext-r35.jsonl` under `data/curated/mpci-bl-r35-paddle-spatial-v1`.

| Cover cue | Real OCR /149 | Old blank vectors /149 | New blank vectors /149 | Old filled OCR /149 | New filled OCR /149 | Old accepted OCR /104 | New accepted OCR /129 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Apparent good order and condition | 107 | 5 | 118 | 9 | 93 | 8 | 83 |
| Received by the carrier | 56 | 2 | 48 | 2 | 48 | 2 | 39 |
| In witness | 94 | 1 | 94 | 1 | 94 | 0 | 85 |
| Verified gross mass | 0 | 62 | 0 | 58 | 0 | 43 | 0 |
| Indemn stem | 4 | 105 | 0 | 107 | 0 | 71 | 0 |
| The face hereof | 2 | 89 | 0 | 88 | 0 | 61 | 0 |
| Vessel name | 3 | 12 | 0 | 12 | 0 | 8 | 0 |
| Intended vessel | 0 | 11 | 0 | 11 | 0 | 9 | 0 |
| Measurement CBM | 7 | 62 | 9 | 43 | 7 | 29 | 5 |
| Demurrage | 39 | 57 | 77 | 69 | 84 | 47 | 74 |
| Deck | 22 | 70 | 58 | 73 | 60 | 49 | 51 |
| Surrender | 80 | 70 | 0 | 70 | 0 | 48 | 0 |

**The 93 out of 149 apparent-condition result hides a reading-order mismatch.** All 118 printed blank hits survived in full vectors. A further ten covers had an entry-layer repetition, nine in a receipt cell and one in the cargo canvas. Two of those ten introduced this cue where the preprinted form had lacked it. Of 120 filled vectors with the cue, 93 retained it as a contiguous string in the OCR stream. The other 27 were exactly recoverable across overlapping horizontal spans. Nineteen skipped one intervening OCR region and eight skipped two.

I searched for a matching suffix of one normalized OCR region and continuation at the beginning of a later region. I allowed skipping whole intervening regions and required horizontal overlap between the matched regions. No individual character substitution, deletion or reordering within a region was allowed. The same test found 107 contiguous + 5 separated matches among the 149 real covers, 9 + 5 in the old synthetic raw panel, 8 + 4 among the 104 old accepted examples and 83 + 23 among the 129 new accepted examples. **The quantity of this wording has largely recovered. Its line breaks, column arrangement and reading-order interruptions are still distinguishable.** This is a measurement of one phrase. It does not show that the same mechanism explains any particular KIE failure.

### Repetition and fit

The first implementation cycled through cover indices and sampled additional clauses independently in different boxes. Exact repeated clause substrings occurred on 67/149 original covers and 62/148 initial development covers. Extra clauses alone repeated on 55 of the latter. The queue change was checked in isolation by transplanting just the notice preparation, fitting and consumption paths into that development snapshot. The receipt and execution were then present in full or compact form on 148 and 138 covers respectively. Its lone repeated substring was also in a notify-party caption. One of the initial replay controls differed at the rider step. A separate exact replay of all 149 final documents is described below.

In the frozen V2 run, all 149 final blank vectors contain the complete assigned receipt, 128 full and 21 compact. The execution statement appears on 138, including 129 full and nine compact. No assigned primary receipt or execution string appears on a continuation. The most frequent **actually used as compact** receipt occurs five times and execution three. The narrow bank's compact mode therefore appears less often in practice than its raw inventory counts suggest. I counted compact only when the full string was absent.

Two of 149 cover blanks still matched the broad substring test. A notify caption and a legal cell shared a warning about failure to notify. In another case the same legal block had a short general-terms sentence followed by a longer one ending in that sentence. Neither showed the identical full paragraph twice. The latter is redundant. Matching exact text alone cannot remove all equivalent notices. Generic rights and indemnity language is still available on legal backs. The indemnity stem occurs on 70 such pages and the warranty verb on 69, with neither on a cover or cargo rider in this run.

## Follow-up correction after the frozen comparison

I compared every complete normalized V2 clause against all 600 training cover streams. None of the 1,158 distinct full legal strings or 198 middle strings coincided in full. Fourteen distinct micro strings and six each from extra and footer pools occurred in real text. I inspected the matched synthetic phrases. Examples include standard receipts, notice warnings and statements of particulars. There were no shipment identifiers in those matching phrases. The source of support text is the approved synthetic bank. Matching itself says nothing about authorship.

This inspection also found a genuine violation of the form/entry boundary. A V1 compact **FREIGHT PREPAID** was short, generic-looking and portable under the first eligibility check. It asserted a payment disposition. Redistribution put the assertion into three supplemental options. None was selected in the 149 frozen covers. All seven blank-vector hits for that substring came from headings presenting both prepaid and collect alternatives. One independent inherited assertion read “The goods are received on board for carriage” in a supplemental option. That one did print, on a shipment lacking a labeled shipped-on-board date. The gold target alone does not disprove loading, but the form cannot establish a loading event from this information.

The follow-up [policy change](../../src/document_ocr/synthesis/flow_v8/clause_policy.py) renders selected payment-status and boarding assertions as neutral statements. It preserves receipt for shipment, conditional terms that depend on loading, alternatives covering both payment methods and the date caption. It validates resulting uniqueness and raises on a duplicate created by normalization. The check is limited to complete freight-status notices and leading loading assertions in fixed prose, with separate validation in the [bank builder](../../src/document_ocr/synthesis/flow_v8/stationery_bank.py). It does not sanitize variable cargo or payment fields. The final transformation takes place after selection, preserving the allocation and RNG streams of other profiles.

The [revised bank](../../artifacts/flow_v8/layer1c_stationery_bank_v2/revised.jsonl), SHA-256 `30800c48464e789214d7c533b319b33938de1f386a4994b28c0060091aed44f4`, differs from its immediate pre-correction bank, SHA-256 `6e7beacf237eb4ad3b75659e50d374a1b550f2e0a5b222ab2db7be6718ee8dc8`, at exactly four zero-indexed options in these synthetic profile suffixes.

| Profile suffix | Prose option | Result |
|---|---|---|
| 0153 | Cargo footer 1 | Neutral tariff notice |
| 0227 and 0329 | Additional cover notice 2 | Neutral tariff notice |
| 0385 | Additional cover notice 1 | Receipt for carriage, without an assertion of boarding |

The source archive was replayed again independently. All five prose fields matched the revised bank on all 500 IDs. Four positives under the new predicate became zero. All 500 passed full validation, and G7 results rounded to the same values. On the then-current Clerk with identical inputs, swapping only those two bank versions changed one blank vector, request 138 with profile 0385. All 149 matched on target, conservation, page count and every entered text line. This four-option comparison checks the local effect under that Clerk. The integrated OCR table above remains associated with the earlier frozen release.

## Private counterfactuals, excluded from the release

I replayed the 149 frozen covers under the frozen Clerk, holding each packet, selected profile, seed, scenario and render metadata fixed. For dynamically added riders the replay fed the already realized rider blueprints back to the callback. Using the difference between planned and final page counts initially missed a rider replaced after a no-progress attempt. The corrected replay uses the retained appended riders. I required and verified 149/149 identical blank vectors, targets, page counts, conservation records and entered line sequences before comparing interventions. This does not reconstruct rejected rider proposals. The following interventions changed no targets, page counts, conservation records or entered line sequences on any of the 149 paired examples. They were vector probes only.

### Paper release

A positive number of originals does not establish a paper release requirement. In 351 historical records with two or more originals and no normalized sea waybill cue, 190 mention surrender and 98 have “must be surrendered”. That latter wording also occurs on 20 of the 35 zero-original controls with no waybill cue. Terms can describe other editions or alternatives. R35 has no release-procedure field in this panel.

I tested a narrow conditional about what happens to other originals if delivery occurs against one of a set. An example is “Where delivery is made on surrender of one original, the others are void.” It does not assert that surrender is required. Only the longer execution closing was varied, exclusively for bills, house bills and master bills with at least two originals, 75 of the 149. No variant changed a waybill, multimodal transport document, zero, singleton or undisclosed count.

| Private setting | Selected /75 | Printed /75 | Printed on excluded /74 |
|---|---:|---:|---:|
| Unchanged | 0 | 0 | 0 |
| Seeded by profile at 190/351 | 34 | 31 | 0 |
| Every eligible case as a stress test | 75 | 63 | 0 |

All arms retained 149 receipts and 138 execution statements. Neither conditional arm was adopted. Restricting this surface exclusively to multiple originals would create a new shortcut. Real forms with zero originals can still quote the general conditions. A genuinely asserted release obligation needs an independently grounded release regime and document edition.

### Supplemental topics

The bank contains substantially more support text about equipment and routing than the printed faces require. To see the effect of queue order alone I preserved receipt and execution priority and varied the remaining offers. I also prevented literal nesting among earlier retained supplemental strings. These probes are diagnostic. No production rule now drops a document because it contains one of these words.

| Private cover setting | Deck /149 | Demurrage /149 | Claim /149 | Liable /149 | Populated legal cells /209 | Normalized blank characters |
|---|---:|---:|---:|---:|---:|---:|
| Frozen | 58 | 77 | 69 | 63 | 196 | 221,794 |
| Defer deck and demurrage offers | 27 | 46 | 81 | 55 | 196 | 221,981 |
| Retain these offers with training incidence probabilities | 18 | 29 | 80 | 56 | 181 | 213,477 |
| Rank by support of the least frequent cue | 38 | 66 | 53 | 40 | 196 | 220,768 |

The retention probe sampled cover permissions at 122/600 for deck and 164/600 for demurrage. It removed usable paragraphs when another notice did not fit. For ranking I counted occurrence on training covers for 21 case-insensitive cues after stripping punctuation and spaces. These were demurrage, deck, subject to, freight, particulars, conditions, detention, free time, contract, stow, substitute, transship, limits, liberty, applicable, conditions of carriage, liable, law, insurance, responsible and claim. For each optional notice I sorted by its least supported matched cue, common first, keeping the queue's original relative order for ties. Notices without a matched cue went first. This also moved “transship” from 59 to 43 and “limits” from 36 to 17. On training covers these substrings occur only 20 and five times in 600. The crude measures depend on segmentation and may match unrelated words. Moving a few terms can overexpose other themes. Better measured support for the entire form and broader authored options would be necessary before treating a queue change as a general solution.

## Checks and cost

The [18 focused tests](../../tests/test_flow_v8_clause_policy.py) exercise malformed or depleted banks, role and case handling, waybill compatibility, normalization and duplicate protection, support allocation, source-order independence and 4,000 deterministic samples of the joint cue table. All passed. Ruff checks and formatting passed. The test runner used the training Python environment for Torch with the synthesis environment's pytest packages available. CPU only, one thread for the diagnostics.

I measured CPU process time after parsing 500 source records, one warm-up and nine timed passes, with a separate traced allocation pass. Materializing the unchanged dictionaries took a median 0.81 ms with 1.54 MiB peak traced allocations. Building and allocating the revised inventory and materializing the dictionaries took a median 340.93 ms, range 298.84–420.89 ms, and 3.11 MiB peak traced allocations. The new one-time stage adds about 0.34 s per 500-profile bank and 1.58 MiB peak Python allocations. No per-document generation path runs it. These figures exclude imports, file I/O, full validation, all-pairs analysis, rendering and OCR. The initial independent sampling implementation took 179.0 ms in the same type of probe but failed the diversity criteria. No downstream transfer performance is established by these checks.
