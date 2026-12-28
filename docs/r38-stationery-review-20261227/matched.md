# Paired render, OCR and certification replay

27 December 2026 · R38 · Supersedes any inference that the original 150-document panel tested the entire expanded bank.

[Main review](../r38-stationery-review-2026-12-27.md) · [150 case ledger](paired-cases.csv) · [Local comparison](../../artifacts/r38-stationery-review-20261227/index.html#1)

## What changes with just the stationery selection?

I recovered the exact 150-profile input from the prefix of [the current 500-profile file](../../artifacts/flow_v8/layer1c_stationery_bank_v1_certified.jsonl). Both hashes and the selection protocol are in the [bank audit](donors.md). I reran generation three times from the same frozen V8.3 bundle with the current physical contract. The only configured difference was the stationery source. Default means the production default sampling path. Pilot means the v5 bank. Release means sampling from the expansion under audit. These names refer to the stationery available to the run. All three ran 150 requests each.

- The original pilot's 150 manifest rows reproduced exactly after removing only output image paths. Disposition trace bytes matched. All 54 archived gallery PNGs and all 24 corresponding external gallery PNGs matched hashes within their sets. Sets can overlap. The original bulk folder had been removed. I used the original complete persisted pilot OCR, with new PP-OCRv6 on **341 default pages and 347 release pages**.
- All 150 seeds, input packets, requests, metadata, scenarios and pre-alignment targets matched across all three runs. An independent call to the Clerk reproduced all 450 complete bundles. Final static layers can change with the space left by filling, and some downstream random draws can change with a different clause. This is the total effect of the configured path on these requests.
- Of 147 changed profile assignments in the expansion, 108 selected beyond the original 150, spanning 94 distinct new IDs. There were 130 distinct selections overall, 96 among admitted bills. Of the 108, 75 were admitted. The test leaves 370 profiles unselected. The earlier bank-only check reparsed all 500.
- At identical request and page index there were 36 identical PNG pairs between default and pilot, 39 between default and release, and 45 between pilot and release. **Every such pair had identical OCR**. Only three of those last 45 were covers. This is a useful check on cross-run OCR consistency. It cannot certify every pixel on the missing source pages.
- A separate replay reconstructed all 206 delivered training records from the two fresh arms exactly. All admissions, rejections and first reason counts matched. After OCR alignment, default and release share 98 admissions. Of 6,401 default leaf values on them, 26 differ, only one after normalization to uppercase alphanumerics. It is an address. This is a screen for divergence. Correctness requires a separate check. These runs primarily changed the extractor inputs.

| Observed | Default | Pilot | Release | Diagnostic fit test |
|---|---:|---:|---:|---:|
| Proposed bills | 150 | 150 | 150 | 150 |
| Actual pages | 341 | 350 | 347 | 327 |
| Requests that needed additional riders | 57 | 66 | 63 | 43 |
| Kept to one sheet out of 51 such plans | 15 | 8 | 10 | 26 |
| Admitted bills | 103 | 104 | 103 | 104 |
| Admitted pages | 225 | 234 | 230 | 222 |
| Admitted one-page bills | 13 | 8 | 9 | 19 |
| Median cover tokens, admitted | 967 | 1,029 | 1,006 | 1,003 |
| Median cover regions, admitted | 102 | 105 | 106 | 105.5 |

The 150 plans budget 284 pages. The [rider loop](../../src/document_ocr/synthesis/flow_v8/clerk.py#L7026) records how many extra layouts are requested, discards non-progressing attempts and finally retains used sheets. On ordinal 51, every run had one planned rider, two extra draws and two emitted riders. Consequently the release had 64 additional draws on 63 requests and a net increase of 63 pages. Count actual output sheets for page mix. In the ledger, `planned_pages` includes cover, planned riders and legal pages. The fit columns use the original release whenever `fit_test` is `unchanged`. An accepted flag is the output of the current filter.

Of 122 language-model topology requests and 28 compositional requests, release admitted 83 and 20. Of 110 full, 34 horizontal and six borderless requests, 77, 20 and six were admitted. These are small, heterogeneous subsets. The 47 first failures include 8 missing cover vessels, 7 missing party countries and 6 goods-description verbatim failures. Count only the first objection for reconciliation. Inspect all objections to estimate recoverability.

## The causal test of page capacity

The pressure point is visible in the [description assembly](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4197). A long carrier declaration takes the same space as the shipment. The [routing logic](reader.md) can also move optional evidence to a rider simply because an emergency callback exists. I tested both mechanisms with the current 500-profile draw.

1. Default and release produced different lengths on exactly six requests, 1, 3, 60, 86, 117 and 149. All became one page longer. The first five started as single pages. Number 149 had a planned rider. On **each of the six**, substituting only the default middle clause restored the original page budget with no unplaced items. Independently removing only the appended clause from the cargo queue also restored all six. Header random state and pre-alignment targets stayed equal. That establishes why the six changed length.
2. On the full set of **69 without a planned cargo rider** (51 single sheets and 18 covers with legal reverse), I ran a two-by-two capacity comparison. In the clause intervention I removed just the newly added profile declaration at the point where it enters the description, before final assembly. Other profile uses remained in place. In the routing intervention I removed the availability signal for an emergency rider during the initial fit. In the other condition, a callback was present with zero allowed calls. I required the unchanged pre-alignment target, successful conservation, no pending cargo items and the requested page count. The normal branch with zero extra calls reproduced the need for extra pages in every case. The [parallel pilot test](reader.md) also isolates specific routing flags.
3. I kept all fitting original outputs. For the failures I tried clause-only first, routing-only next, both last. The order was diagnostic and did not depend on OCR acceptance, real-set proximity or the label. **Eight, eight and four cases** respectively fit under that priority. I left all other original packets intact. A routing-only initial pass can change more than the two traced flags. The operational change should separate optional routing from emergency recovery.
4. I rendered these 20 replacements to PDF and degraded raster through the actual builder, ran fresh GPU PP-OCRv6 on all 24 changed sheets, then merged the remaining 130 unaltered records by ID. I ran the entire 150 through the standard filter and tokenizer again. Ten of the 20 passed, including all nine that passed previously. Number 91 was newly admitted. The same 150 initial targets remain. The evidence checker has documented omissions, so a filter pass is insufficient to establish preservation of every disclosure.

| Can fit the original budget | Current | Clause only | Routing only | Both |
|---|---:|---:|---:|---:|
| 51 one-sheet plans | 10 | 18 | 15 | 26 |
| 18 with legal reverse | 3 | 3 | 6 | 7 |

### Where the reading-order change came from

I held all 149 real references fixed. Each count is a real reference with a nearby complete synthetic document in the movement and token-boundary view, using every candidate before filtering. The next appendix defines the neighborhood exactly. Two useful questions are which references lost support and what restores them.

| Synthetic set | Real one-page hits / 60 | Real multipage hits / 89 | All / 149 |
|---|---:|---:|---:|
| Default | 30 | 56 | 86 |
| Pilot | 15 | 58 | 73 |
| Release | 8 | 57 | 65 |
| Release with just the five single-page clause rescues | 27 | 57 | 84 |
| Release with all 20 diagnostic replacements | 34 | 57 | 91 |

Swapping whole records for only the six length-changing cases into default changes 86 hits to 70. Swapping the other 144 into default changes 86 to 81. Both together give 65. Such effects need not add for a union of neighborhoods. The controlled five-case rerender is stronger evidence. It leaves the interpreted profiles, shipment, caption choices and input layouts in the release path and changes only the clause insertion, including knock-on effects of fitting. It restores **19 of the 21 net lost hits** in count. The five were selected based on where the symptom appeared. Treat this as a localization test. A new batch is needed to estimate generalization.

The view explicitly bins cover and later-page observations separately. Its “order” includes movements and region boundary roles, so this is evidence of a document-length and segmentation problem. It cannot diagnose an OCR sort error on its own. Whole-document counts are sensitive to individual examples. In the default accepted set 42 of 79 covered references have exactly one supporting candidate. Two requests each solely cover five references. Keep both all-request and accepted-set results, and repeat on new shipments.

The intervention trades some stationery for capacity. The 20 replacements removed the injected declaration from the entry queue on 12 requests. With the full fit test, mean middle-band lowercase characters among admissions went from 273.1 to 268.4, long-region alphanumerics from 114.1 to 118.2, and five-phrase hits remained 89. The gain does not require returning to the sparse default. There is also no evidence that simply deleting clauses is a safe long-term design. Decide which clauses belong on the form, measure and reserve space for them before cargo fitting, and only then choose a complete variant and a disclosure layout. Keep the optional routing intent separate from overflow. The remaining 25 single-page requests need a fit or disclosure decision, including identifying legitimate multi-page loads.

## Release-specific damage checks

- The [table replay method](policy.md) on the expansion gives 621/626 cargo titles matching the profile directly or with units, two supplied outside the profile and three missing. Freight gives 429/435 exact, three with no authored entry and three missing. Of the 88 selected middle clauses, 88 were present in filled documents and zero in blank documents.
- All 79 planned freight grids were scored. Only 45 were complete. Among 53 admitted grids, **32 were complete**, 16 lost trailing rows and five lost cells in rendered rows. Of 307 intended rows, 263 printed. Of 1,280 nonempty mapped cells, 1,106 printed. Fifteen totals were missing. Another three lost their label. There were no conflicting surviving values against the reconstructed row plans, with the same four-row projection tie on 138 as in the pilot. Ordinal 80 still delivers one of five rows. Number 131 still loses the descriptions. The measured-basis problems on 35, 39 and 48 remain.
- The [policy counterexamples](parties.md) persist on release 35 and 96. I checked the actual accepted IDs, source facts, vector lines and raw OCR. The generic SCAC example on pilot 134 has a different caption on release. Profiles 0462 and 0379 were assigned to 45 and 11. Both were held, and the suspect surrender language did not print in this draw. Release 26 still has an Original subtitle on a bill with zero originals. These are separate issues with different evidence.
- The [corrected adversarial replay](decode.md) on this draw returns 312/485 detections by the evidence function. Of 246 schema-valid cases, eight survive the full local checks, seven CASK substitutions and one date exchange. All 103 clean controls pass. In separate schema-valid removal tests, 65/86 seal deletions and 84/95 party-identifier deletions survive. These are adversarial sensitivities. They cannot be applied as prevalence estimates to the 103 admitted rows.

No generated dataset or trained checkpoint was replaced. These experiments run against a fixed development panel. The separate [metric audit](metrics.md) describes the reproduction protocol, reference effects and uncertainty.
