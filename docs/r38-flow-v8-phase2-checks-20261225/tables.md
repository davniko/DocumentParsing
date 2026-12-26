# Phase 2 cargo, equipment and payment evidence

[Back to the independent review](../r38-flow-v8-phase2-independent-review-2026-12-25.md) · [Local replay guide](replay.md)

The upgraded clerk now prints row measurements and usually places the correct type, seals and quantities near the intended equipment ID. The acceptance check remains insensitive to changes in the numbers and the associations. These are separate findings.

I compared the saved generation manifest, native OCR and accepted OCR for both upgraded arms of `scratch/phase2_benchmark`. Each arm has 168 trials of the same shipments. B is a reused real-layout comparison with synthetic content. It does not provide 168 independent real documents. The offline replay reproduced the exact accepted ID sets, 160 for A and 156 for B, following `run_phase2_benchmark.py:626–710`. The two accepted subsets differ.

## What survived the actual OCR

| Native evidence | A all | B all | A accepted | B accepted |
|---|---:|---:|---:|---:|
| Type near the correct ID | 466/468 | 468/468 | 418/419 | 426/426 |
| Seal near ID | 503/505 | 505/505 | 442/442 | 463/463 |
| Quantity near ID | 459/459 | 458/459 | 410/410 | 416/417 |
| Container gross value near ID | 264/264 | 259/264 | 232/232 | 233/238 |
| Container volume near ID | 165/165 | 165/165 | 147/147 | 143/143 |
| Internal packing-group name visible after normalization | 14/14 | 14/14 | 13/13 | 12/12 |

All 470 IDs in each arm localized to a single native box. I checked the vertical band from 0.55 ID heights above its center to the next ID band on that page, or ten heights below the last ID. I parsed numeric tokens using the shipment's decimal convention. Type detection reuses the gate's matcher and known printer aliases restricted to this band. The location check is independent, its vocabulary is shared. A different next-row gross value matched the current band in 0/135 A and 0/134 B checks. Volumes gave 0/85 and 0/86. This is a useful diagnostic on these layouts. It cannot certify a unique column, distinguish repeated equal values or establish that a failed match was absent visually. Only 43 of 66 multi-equipment bills requested per-container measurements.

Across complete A packets every requested shipment gross, net and volume number occurred (161/161, 48/48, 98/98). All 13 gross examples requesting bare numbers had unit support inline or under an earlier same-page header. In accepted A, 138/153 gross values had local inline support and another 13 had header support. Two had only weaker unit evidence elsewhere by this test. B had one accepted shipment gross without matching digits. Of the five accepted B container gross values missed in the local band, three matched elsewhere and two were unresolved across the packet. Header support here means an earlier same-page unit-bearing header candidate within 12% of page width, a permissive check. A matching number anywhere in a packet does not establish ownership.

In A, 82/82 grids had paired standalone PREPAID and COLLECT headings within one box height, against 74/82 in B. Of 73 explicit prepaid or collect grids in each arm, a narrow check located at least one aligned whole-dollar amount under the intended heading in 72 A and 46 B, and all three in 65 A and 30 B. The check used the rightmost standalone .00 number within 0.55 box heights of each named charge and within 48% of the header separation from its heading center. No contrary amount was detected. Nine exceptional cases per arm (absent, elsewhere, third party) had no detected amounts in these columns. Only eight of the nine B exceptions had measurable paired headings. Split boxes, narrow columns and partial bodies limit the test. Missing matches remain unresolved.

In both arms all 16 dangerous-goods cases showed UN and class evidence. The packing group still leaks an internal enum. In `src/document_ocr/synthesis/flow_v8/clerk.py:2107–2123` the formatter expects GROUP_I through GROUP_III but receives danger names. The mapping at `direct_layout/html_realizer.py:5966` illustrates the intended I, II and III output. Changes at `clerk.py:677–904,1070–1116,1587–1624,2157–2199,3030–3065` explain the visible improvements to measurement printing, type placement and payment handling.

## Independent attempts to fool the gate

I changed a single fact or association per eligible accepted record and reran alignment, evidence, canonicalization and leaf checks. The numerator is how many **still passed**. These deliberately introduced errors are a sensitivity test. They do not measure naturally occurring error rates.

| Alteration | A | B |
|---|---:|---:|
| OCR only, first significant digit of uniquely located gross | 150/152 | 146/147 |
| OCR only, last digit of same token | 151/152 | 146/147 |
| OCR only, swap two different seals in separate boxes on one page | 60/60 | 59/59 |
| OCR only, reverse two standalone prepaid and collect headings on cover | 70/70 | 61/61 |
| Target only, replace gross number | 151/153 | 148/149 |
| Target only, replace net number | 45/46 | 43/45 |
| Target only, replace volume number | 68/94 | 73/88 |
| Target only, exchange distinct seal lists | 60/60 | 59/59 |
| Target only, exchange unequal row quantities | 34/34 | 35/35 |
| Target only, exchange distinct size and type pairs | 6/6 | 5/5 |
| Target only, change dangerous-goods packing group | 13/13 | 12/12 |
| Target only, reverse declared prepaid or collect | 10/138 | 16/136 |

These table probes require a same-page pair for the exchange tests. The [field audit](fields.md) separately searches within goods items for eligible quantity associations and verifies that the scored facts changed. Its denominators can therefore differ.

The title reversal preserves text coordinates and separate declarations. Its acceptance demonstrates lack of grid sensitivity, even if another payment declaration remains readable. A header swap alone need not change the answer on every page.

`flow_v8/evidence_gate.py:255–311,479–536,549–587` allows matching units elsewhere when the number is missing, checks type across a page and tests payment declarations. `scripts/run_pillar1_validation_batch.py:1573–1619` checks IDs and seals without requiring their row relationship. Rechecking the same rules in `run_phase2_benchmark.py:908–928` cannot expose these omissions. Separate numeric equivalence, unit scope, row assignment, packing-group conversion and payment-column consistency checks would address distinct risks. Retain the adverse examples as regression tests, with ambiguous OCR reported separately from contradictions.

Reproduction used the training environment on one CPU, no generation or external calls. Private probes `actual.py` and `extra.py` measure native support. `guard.py` verifies baseline membership and target interventions. `ocrguard.py` alters native text with all coordinates and targets held fixed.
