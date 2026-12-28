# Carrier stationery, edition selection and verification

## What changed

The earlier [stationery audit](../r38-stationery-review-20261227/donors.md) found three separate problems. Some of the underlying authored text described the wrong document. The issuer could receive a different form from one draw to the next. Finally, a valid choice in the bank could be overwritten or become invalid when the clerk fitted it into a particular page.

The revised bank retains all 500 source IDs, 414 B/L-family and 86 sea waybill (SWB) editions. The full bank is reproducibly derived from the historical 500. The historical 150 used a separate artifact. A repeated ID alone cannot establish which wording a run used.

| Artifact | SHA-256 |
|---|---|
| Historical 150 edition | `75cf132ff82ef1a3ee46b0cf11e5dfdb74b9d04cc59777f4db40c4a7b1aa38c9` |
| Frozen 500, input to the offline rebuild | `c0c82463f59aeabd46b3c3a03e51688bfe6cde43aecb997c2e43a5ac68cf6840` |
| Interim 500 with revised clause allocation, profiles.jsonl | `1d4344549a66cd8501c0350a0cf64b929d43deb8d50baa9b23c35c6a858de26e` |
| Interim 500 after compact reference correction, production.jsonl | `6e7beacf237eb4ad3b75659e50d374a1b550f2e0a5b222ab2db7be6718ee8dc8` |
| Revised 500 after removing four unsupported assertions, revised.jsonl | `30800c48464e789214d7c533b319b33938de1f386a4994b28c0060091aed44f4` |
| Revised field-change ledger | `711505fde0d51584dfd5425f48e07e98b28a58a9a00a846efc7246e1d0eb2462` |

For a clean replay with the project synthesis environment and this source snapshot, use a previously unused output stem.

```bash
python scripts/build_flow_v8_stationery_bank.py \
  --base-seed 20261231 \
  --reprocess-from artifacts/flow_v8/layer1c_stationery_bank_v1_certified.jsonl \
  --out-path artifacts/flow_v8/replay-stationery/revised.jsonl
```

Two builds produced byte-identical bank, manifest and changes files. The [builder](../../scripts/build_flow_v8_stationery_bank.py) made no API requests. The source bank and historical receipts remain unchanged. The ledger records which fields changed per ID, so two versions can have the same ledger hash if edits stay within previously modified fields. The bank content hash distinguishes them.

## Source and authoring controls

[stationery_bank.py](../../src/document_ocr/synthesis/flow_v8/stationery_bank.py) now distinguishes the offline revision of a pinned archive from a future authoring job.

* The offline revision requires the exact input digest, preserves membership, and refuses an occupied output stem. It audits both full and compact captions, column coverage, numbering, document references, count literals, edition compatibility, and the legal and administrative text before writing. Missing column titles are filled explicitly from the most frequent title for the **same column function** in the archived edition pool. This is a declared editorial choice. No shipment values enter this process.
* For future authoring, the historical training input and the ordered, screened idiom inventory are pinned separately. A modified input or changed list needs review. The SWB guide no longer imports the B/L originals-label examples. Origin, routing and malformed fragments were excluded from reference inspiration. The instructions request full and compact captions for the same instrument, genuine references, explicit SCAC and no preprinted claims about issued quantity, freight payment or shipment status.
* A dry generation of 500 **future directives**, seed 20261231, yielded 410 B/L and 90 SWB directives with 37 and 8 numbered, respectively. All 90 SWB directives omitted B/L originals examples. The previous 86 SWB directives each received the shared pool. The revised 500 **stored profiles** keep the actual 414 and 86 split of the source.
* Reuse of future API response caches requires matching inputs, prompt, request configuration and profile content. A mocked transport exercised the zero-retention and data collection restrictions. No claim is made about live routing, price, retention, or fresh model compliance. Known-name and lexical guards cannot prove that arbitrary new prose is free of sensitive information.
* [stationery.py](../../src/document_ocr/synthesis/flow_v8/stationery.py) streams the file, checks duplicate IDs and field types, and verifies the byte digest, count and schema against the manifest required for revised editions. These integrity checks do not authenticate the author, review arbitrary input bank semantics, or revalidate the separate edit ledger at runtime.

## Profile-level results

All comparisons below use the original 500 and the revised 500, before any paper layout, OCR or candidate selection.

| Check | Original | Revised |
|---|---:|---:|
| Explicit SCAC in both labels | 404 | 500 |
| An origin prompt in the other-reference cell | 140 | 0 |
| All 11 cargo and 9 freight column headings present | 475 | 500 |
| B/L wording in either SWB originals caption | 46/86 | 0/86 |
| Numbered SWB | 21/86 | 8/86 |
| Numbered B/L family | 24/414 | 37/414 |
| Anonymous SWB | 1/86 | 4/86 |
| Anonymous B/L family | 20/414 | 17/414 |
| Literal token “Refs” anywhere in the profile | 466 | 0 |
| At least one of five prior stock expressions | 500 | 328 |

The original, independent-looking schedules for SWB and numbering coincided disproportionately. Reassigning complete, unique number patterns within each type preserves 45 numbered forms. Moving three anonymous slots in exchange for three branded ones preserves 21 anonymous forms. This removes a known schedule correlation. It does not estimate a real causal association between company size, numbering and the choice of instrument.

The ledger includes 80 numbering changes, six tier changes, 380 full and 490 compact caption sets, 162 cargo and 20 freight title sets, and 399 administrative styles. [clause_policy.py](../../src/document_ocr/synthesis/flow_v8/clause_policy.py) revised 500 cover, 500 micro, 500 cargo footer, 462 extra and 93 middle clause sets. Changes can overlap. A final audit found three generic PREPAID declarations and one statement asserting on-board receipt independently of shipment facts. Only those four prose strings changed in the last revision. The validator rejects these claims in notices while allowing column headings and conditional carriage language.

Three recurring phrases (“shipper warrants”, “shall indemnify”, “issued in the number”) went from 481, 445 and 425 profiles respectively to zero. “Standard terms and conditions” went from 272 to 280 and “reserves the right” from 133 to 118. These counts use case-folded whole words in any stored text field. Whether those clauses appear depends on the surface available. The normalized compact triple SHIPPER, CONSIGNEE, NOTIFY PARTY remains in 268 profiles. These counts measure what can recur and do not establish human indistinguishability.

## Reference, identity and contact decisions

The earlier implementation encoded the same shipment-reference style for all 500. The rebuild draws from the existing default stationery prior. The results are 112 agent-code styles, 105 with no optional reference, 102 issuing-office styles, 101 shipment-reference styles and 80 tariff-item styles. This is an explicit design prior. The frequencies of these office conventions in the target population remain uncertain.

Exercising previously dormant alternatives exposed carrier contacts under a reference heading, and an issuing-office reference in a shipper box. The administrative writer now checks the owner and both caption lengths. A rate, tariff or phone number cannot substitute for a contract. The issuing-office style can supply an office reference, while contact text belongs in corporate contact space. Empty optional cells are allowed. A synthetic carrier with a sentinel contact, 500 profiles, 10 seeds and four administrative roles gave 20,000 draws. Of these, 5,180 yielded empty entries. No sentinel contacts, agent registration filler, unsupported tariff under a contract caption or office/agent references under the tested shipper/forwarder captions appeared. The control checks known conflicts. It does not interpret every possible commercial clause.

The first revised replay still had the word “Refs” in 27 of 113 accepted upper areas, versus zero among the 600 historical training covers. In the archived profile set it occurred in 458 compact export, 207 other-reference and 93 forwarding captions. Train-only cover heading counts included 300 EXPORT REFERENCES, 29 SHIPPER'S REF, 9 CARRIER'S REFERENCE, 1 CARRIER'S REF and 2 generic REFERENCES after capitalization and terminal punctuation normalization. The repair preserves the named party or the export context, and leaves a generic label only where the reference is generic. Across 485 compact-caption sets the content changed between the two interim builds. This targeted correction is informed by the diagnostic and requires independent assessment on other documents. The frequencies of the remaining headings need not match real traffic.

## Edition and rendering tests

A bank is indexed once by instrument, branding and tier. A named issuer has a stable tier derived from its normalized full name using aggregate pool weights among tiers present for both instrument families. Its edition is then keyed by identity and family, independent of the shipment seed and layout style. Anonymous forms can still vary by draw. An empty compatibility pool raises an error. Among the 136 branded issuer/family groups in the fixed requests, seven had inconsistent editions before and zero afterward. Total selected profile IDs fell from 130 to 123 out of 500 because named issuers recur. A single small panel therefore does not exercise the entire bank.

Document binding runs before [Clerk](../../src/document_ocr/synthesis/flow_v8/clerk.py) fits text. A sea waybill cannot demand paper surrender. A multimodal transport document can use the layout family while retaining its own instrument name. A zero-original bill must not say ORIGINAL in its title or require presentation of a paper original. Repeats retain the issuer caption with the initial box number removed. The full and compact variants preserve slashes inside document abbreviations. A route asterisk is coupled to the footnote actually printed. If the note fits only by itself Clerk prioritizes it over decorative footer text. If even the note cannot fit, the route label prints without its unsupported marker. The regression test checks both the blank and populated layers.

* For each of 86 SWBs, 414 B/Ls and 414 multimodal editions the probe supplied zero, three and missing original counts. All 2,742 bindings passed the tested caption, repeat, title and SWB clause checks. Positive SWB counts deliberately stress wording selection and do not constitute an allowed shipment policy.
* Across the 86 SWBs and ten seeds each, repeating the document number produced a B/L caption on 632 of 860 reads previously and zero afterward. This isolates an actual Clerk overwrite from defects already in the bank.
* The 150 fixed historical requests were replayed with the full old and new 500 banks, captured packet and shipment, and no extra rider. A second coverage test cycled previously valid layouts through **every** edition matching its family and branding. It used 120 branded B/L-family, 23 branded SWB, five anonymous B/L-family and one anonymous SWB layout. Six profile tier changes affect which layouts are paired. Reused layouts and forced profile assignments make this a stress test.

| Clerk outcome | Original, 150 requests | Revised, 150 requests | Original, forced 500 | Revised, forced 500 |
|---|---:|---:|---:|---:|
| Returned a bundle | 150 | 149 | 500 | 500 |
| Conserved under the fixed page budget | 95 | 104 | 323 | 348 |
| Pages carrying a star | 57 | 48 | 211 | 158 |
| Star versus actual footnote mismatches | 23 | 0 | 95 | 0 |
| B/L wording on SWB cover lines | 12 | 0 | 33 | 0 |
| ORIGINAL title lines on zero-original bills | 5 | 0 | 23 | 0 |

Request 94 now fails an explicit cargo-header coverage check and was excluded from both forced cycles. In the forced cases, B/L wording on multimodal cover lines decreased from 169 to zero, and lexical surrender or endorsement hits on SWB covers from 15 to zero. The latter test also counts negative language. These measurements inspect blank text lines before OCR. A returned bundle can be incomplete. Conservation here is a separate fixed-budget diagnostic covering all concurrent Clerk changes. Neither count is a training admission count or an estimate of extraction accuracy.

## Runtime and verification

An alternating same-process test used two bank files on the same filesystem, four warm-up rounds and 30 measured rounds in alternating order. Each selector round covered the same 150 requests twelve times. The bank was reloaded once per round.

| Measurement | Original | Revised |
|---|---:|---:|
| Median load CPU time for 500 | 13.61 ms | 13.85 ms |
| Peak Python allocation during load | 7,246,512 bytes | 2,779,808 bytes |
| Median selection CPU time | 25.65 µs | 13.93 µs |
| Median of five repeated-caption batches, wall time per pair | 5.68 µs | 5.00 µs |
| Median elapsed Clerk time per forced bundle | 11.89 ms | 7.43 ms |
| Total elapsed Clerk time for all 500, excluding setup | 7.345 s | 4.455 s |
| Whole forced-test process peak memory | 597,096 KiB | 610,164 KiB |

The one-time load overhead was about 0.24 ms for the full bank including receipt verification. Indexed selection amortized it within approximately 21 draws. Whole-process peak memory rose by 2.2% in the integrated forced test, including module imports and other Clerk changes. The repeat offline build took 7.36 seconds and peaked at 726,816 KiB including interpreter and imports. These CPU measurements exclude OCR, image creation and model work.

The [stationery regressions](../../tests/test_flow_v8_stationery_contract.py), physical contract and hygiene tests, and clause-policy tests passed together, 68 tests at the time of this check. Ruff checks excluding line length, formatting checks and mypy with imported modules silenced passed for both stationery modules, the bank CLI and the new stationery test module. The integrated measurements are complementary to the isolated tests. They cannot attribute differences between two complete synthesis builds to stationery alone.
