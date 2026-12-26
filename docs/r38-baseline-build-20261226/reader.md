# Historical R34 bills in the refreshed comparison

## Scope and outcomes

I checked the 53 direct training bills and the enclosing 200-bill donor inventory against the archived evidence, then independently read the direct bills for document type, carrier identity and party registrations. I used the final ordered Paddle OCR for the identity work, including continuation pages. I also compared the results with the stored candidate reads. Everything in this review ran locally on CPU without credentials, network requests or changes to training rows.

**All 41 additional direct observations passed the same offline checks for confidential training-label review as the 12 pilot observations.** This finding is restricted to that job, the authorized zero-retention route and the exact frozen final OCR. The remaining 147 bank entries were examined for local donor work only. The bank includes the 53. These populations must never be added together.

**The identity review selected 141 typed party identifiers across 53 bills**, plus 53 document types, 53 printed carrier names and 14 explicit SCACs. In three cases only a printed brand was defensible. Some choices, especially inconsistent registrations and competing roles, still require policy judgment. The review does not certify the other target fields, the usability of any complete donor template, privacy for public release or eventual model performance.

See the [earlier direct evidence review](../r38-baseline-qualification-20261226/reader.md) and [12-bill identity comparison](../r38-baseline-qualification-20261226/parties-reads.md) for the pilot. Indices below are private **zero-based row offsets**. The direct and bank registers are different orders. Pilot rows 0 through 11 map to direct rows 33, 3, 5, 14, 13, 49, 15, 34, 23, 46, 0 and 32. Each receipt also binds the exact document, final OCR and ordered observation digests.

## What was cleared

| Measure | Direct 53 | Enclosing 200 |
|---|---:|---:|
| Distinct shipment groups | 53 | 200 |
| Distinct visual isolation groups | 17 | 57 |
| Frozen page occurrences | 103 | 394 |
| Primary observations in R38 membership | 103 | 392 |
| Annotation eligible, training-source membership | 103 | 392 |
| Complete primary sequence, bills | 53 | 198 |
| Known-form lane, bills | 44 | 155 |
| Development lane, bills | 9 | 45 |
| Form neighbor recorded directly, bills | 34 | 125 |
| Actual historical 24-case benchmark source | 2 | 9 |
| Source in a benchmark isolation group | 38 | 143 |
| Source in a prior-reader isolation group | 3 | 18 |
| Either of the preceding group flags | 40 | 154 |
| Hard shipment boundary, bills | 0 | 0 |
| Intersecting current Val or Ext document keys | 0 | 0 |
| Assigned to the audited Flow validation groups | 0 | 0 |

I reproduced the nested draws, historical source digests, real-training membership and Val 60 and Ext 89 intersections on document ID, source document ID and joined OCR hash. The full recomputation used `scripts/r38_refine/membership.py`, especially `_boundaries`, `_signals` and `_collisions`, with the original split graph from `scripts/r38_supervision/splits.py`. It includes indirect paths through excluded sources. Every selected bill was in training, with zero hard group intersections. Eligibility applies to annotation, and the original approval flags remain false.

The first connection to a restricted **form** group arrived through stored families on 25 direct bills, historical edges on 11, heading locations on six and V4 similarity on two. The remaining nine had none. The corresponding bank counts are 104, 32, 15, four and 45. A carrier form can be shared across different shipments. This panel supports a historical known-form comparison. Treating every shared visual family as an independent test of generalization to unseen forms would overstate what it proves.

The pre-compilation split matters. I reproduced `document_ocr.synthesis.flow_v8.compiler._compute_explicit_splits` on the 3,760 eligible primary observations from V2 summary `4381b27be98e`. That gives 62 held groups among 390, before any subsequent compiler selection. I then verified the manifest, count and digest of each published `val_pages.jsonl` from V8.0 through V8.3, with 169, 175, 175 and 175 rows respectively. All published validation groups are included in those 62. Neither register intersects them.

The historical diagnostic gate in `scripts/r38_v2/field_review.py` protects its own benchmark against prior exposure. It would disallow 40 direct bills on either of those two flags. Here these are explicitly training-label tasks. Keep the flags for exposure accounting and exclude the affected records from any future claim of a fresh diagnostic. Two direct sources actually occur in the prior 24-case benchmark. Neither is an extractor validation source.

### Content collisions and exceptions

The original signature screen compares pixel hashes, long OCR digests and complete sets of multiple distinctive fragments. For isolated fragments it checks tokens with at least eight characters and four digits across groups with exactly two distinct pixel hashes. The recomputation used the current native OCR shards and prior inventory, verified against the stored membership flags. No selected primary triggered an exact-content veto.

There were eight isolated fragment hits across seven direct pages from six bills and 21 hits across 16 pages in the enclosing bank. These counts refer to matching fragments. Multiple hits can involve the same page pair. Seven of the eight direct triggers disappear from the final edited OCR. Direct row 18 had two original office numbers in the cover comparison and a product code in an attached goods description. The numbers were replaced. The surviving code follows a product heading. Reviewing the shipping context supported a shared product reference. I retained the warning. Across the bank, four hits persist in the edited observations, consisting of that product code, one voyage and two tariff codes. Isolated token agreement alone is insufficient to identify a shared shipment.

## Historical corrections and privacy

| Measure | Direct 53 | Enclosing 200 |
|---|---:|---:|
| Original plan edits | 963 | 3,605 |
| Intermediate proof operations | 1,404 | 5,303 |
| Later reviewed records in the evidence chains | 18 | 66 |
| Bills with such records | 12 | 55 |
| Bills with a later text correction | 1 | 4 |
| Actual later text repairs | 1 | 7 |
| Original physical fragments matched exactly once | 1,333 | 5,048 |
| Original physical fragments replaced by later evidence | 0 | 2 |
| Other unchanged-text regions with one-ULP coordinate drift | 0 | 10 |
| Early proof status marked proposal | 2 | 8 |
| Exact inherited email matches, counted once per bill and email | 5 | 16 |
| Bills with at least one such email | 4 | 14 |
| Bills with at least one matching historical party field | 17 | 62 |

Plan edits, proof operations, changed OCR lines and physical fragments are different units. An unchanged text string moving in native order can invalidate an old index. The match here compares text and exact box within the same page occurrence. The earlier and later histories use their respective source hashes, preserving the original chain and earlier evidence. I replayed each later text change against the correct preceding observation, verified exact replacement spans, conservation, the final ordered views and the cited review. The only direct change of this kind was row 46. Bank row 130 accounted for both replaced fragments. Bank row 57 had ten otherwise unchanged regions with a coordinate difference at most one floating-point step, maximum `1.14 × 10⁻¹³`. These differences are counted explicitly. Bank rows 105 and 116 require physical source groups from their original proof for the conservation check. Empty group metadata incorrectly reports a different geometry inventory.

Privacy checks in `document_ocr.synthesis.paddle_validation` and the additional compact-string screen flagged five bank entries for context review. The direct candidate at bank row 102, direct row 30, had a compact substring inside a longer carrier name. A boundary-aware search found no separate occurrence of the old owner. Four other flags are bank-only. Row 17 has a brand repeated in goods wording. Bind all related mentions before reuse. Rows 28 and 52 contain a floor or building shorthand in a changed address. Row 123 has a five-digit postal-looking match that also triggers the legacy lexeme check. This audit leaves those flags in the local bank receipts. It gives no clearance to export raw residual strings. Separate source concerns occur at bank rows 13, 41 and 46. Rows 110 and 119 each have two ordered observations but one primary membership row. Preserve this distinction when screening template dependencies.

I compared original and final strings for email-shaped matches and for non-country, non-alias historical party fields of at least five alphanumeric characters, uppercased and stripped of separators. Some are public carrier or agent details. A substring match is a screening trigger. It cannot certify anonymization or identify all sensitive information. The retained office contacts and address details warrant confidential handling. Restrict any permitted reading to necessary final text and geometry with opaque indices. Keep scans, unedited source text, earlier targets, protected comparisons, file paths and private edit histories local.

## How I read identity evidence

I used `BILL_OF_LADING_LABELING_REFERENCE_V2.md` sections 17.3 and 17.4, `src/document_ocr/label_schemas/bill_of_lading_r35.py` and the operational rules in `src/document_ocr/labeling_agents/r35_validation_gold.py` around lines 1242–1330. The operational six-role schema includes delivery agent and consolidator, beyond the shorter list in the prose reference. Two separately printed notify entries are tracked by index. The closed identifier enum excludes shipment filings, carrier registration in an unrelated footer and signatory personal numbers that belong to none of these roles.

I reviewed indexed OCR windows using page position and neighboring headings across the 53 observations, including marks, remarks, continuations and signatures. Searches for captions, numbers and legal forms served as navigation aids. I recorded the chosen values, explicit exclusions and uncertainties against the exact page and native region. The assignment replay uses no model proposals. The first ledger was frozen before I opened the current candidate answers. I had seen the historical provenance and some earlier pilot material. This is a separate AI assessment with partial prior exposure. It is neither human-certified ground truth nor a fully blinded trial.

The first ledger had 140 preferred triples, including 34 with review flags, and eight uncertain alternatives. The final ledger used a separate adjudication step. I checked the competing answers and decisive OCR context, recorded all eight alternative dispositions, fixed the title support window on direct row 47, added context where needed and changed three preferred identity facts. No source OCR was changed.

| Role | Final typed IDs |
|---|---:|
| Shipper | 56 |
| Consignee | 61 |
| First notify | 22 |
| Second notify | 1 |
| Delivery agent | 1 |
| Forwarding agent and consolidator | 0 |
| Total | 141 |

By subtype there are 64 tax identification, 34 VAT, 24 importer/exporter registrations, 13 commercial registrations, five unified social credit codes and one tax registration. Five pairs of accepted registrations share their owner and literal, with separate semantic types. Thirty-five selected identifiers on 23 bills retain an explicit policy or context flag. Each positive maps to a supported role and exact text outside the shipment filing. Negative decisions indicate no supported ID for that role in the review. A missed candidate remains possible.

### What changed after cross-checking

- Direct 10 has a VAT caption in the consignee box and a separate importer taxation caption in the body. The latter was an uncertain alternative in the first ledger. Retain both types with their own printed punctuation.
- Direct 44 has a separately captioned exporter registration on page 1, region 5, and a CNPJ in the shipper block on page 0, region 14. The exporter registration was added. This is an explicit second registration caption. A generic repeat of an existing tax number under exporter ID alone is insufficient for a second entry under this convention.
- Direct 52 prints a named shipper with its own registration, followed by a separate on-behalf-of company. The continuation identifies the exporter country of that second principal. Exclude its registration from the first company. The common-field review made the same ownership distinction.

### Other consequential choices

- On direct 0 and 21 the shorter body declaration repeats the complete registration after removing the printed country and category prefix. Keep the full form as the display value and preserve the linked second mention. Direct 35 has two differently printed exporter numbers that differ by a trailing digit. Both have explicit declarations. Neither is a proven shorthand for the other. Direct 6 also has two conflicting importer tax values independently labeled. They remain flagged.
- On direct 19 and 31 a bare importer ID supports the importer/exporter type under section 17.3. Direct 41 has the generic exporter value at 0/77 and the decisive company-registration type at 0/75–76. Direct 33 and 49 have specific type declarations spanning a page change. Checking only the exact value line loses the classification.
- Direct 18 has a commercial registry number explicitly in the delivery block. Direct 39 has a bare order consignee and an Indian commercial notify party. The cargo IEC, PAN and GST are assigned to that notify party with the ownership inference flagged. Direct 42 separates the Indian IEC from a different declared exporter country. Matching the notify party to this country alone gives insufficient evidence for assigning the separate exporter registration.
- Direct 46 has a UAE tax-number caption without a TRN or VAT heading. I selected the literal tax identification category. The operational rule expressly maps TRN, leaving this exact wording open to interpretation. Direct 51 gives one ABN with a generic registration gloss, one VAT caption with a parenthetical tax gloss in each of two blocks and a second notify registration on a continuation. The ABN takes the explicitly enumerated tax identification type. The VAT lines each support one VAT, and the second notify gets its own registration.
- I used named issuing principals over agents, kept legal suffixes when visible, omitted separate trade-style glosses and retained OCR spelling. Direct 21 signs for the carrier after naming an agent. The last line names the principal. Direct 14 has an accented spelling in that exact capacity. Direct 12, 35 and 50 provide brand-level carrier evidence. No unprinted legal suffix was added. I selected 45 ordinary bills of lading and eight waybills. The FIATA multimodal transport bill and dual-purpose title remain explicit decisions under the selected interpretation. All 14 carrier codes have SCAC captions. The other 39 have no SCAC caption.

## Cross-check against the two DeepSeek readings

B supplied cited claims. F supplied a full direct proposal. E separately examined carrier capacity and other issues. They share inputs and model family. The unit below is an unordered set of exact triples within each bill, comprising owner including notify index, type and OCR literal. The primary comparison uses the pre-comparison ledger throughout.

| Against first ledger | B | F |
|---|---:|---:|
| Proposed triples | 150 | 147 |
| Of 140 preferred triples recovered | 128 | 134 |
| Recovered among 106 without prior review flag | 102 | 103 |
| Additional proposed triples | 22 | 13 |
| Of 136 preferred owner and literal pairs recovered, ignoring type | 136 | 135 |
| Exact whole-bill identifier set | 34/53 | 43/53 |
| Exact carrier spelling | 46/53 | 49/53 |
| Exact document type | 53/53 | 52/53 |
| SCAC positive and absent decisions | 53/53 | 53/53 |

E had the exact carrier spelling on 36 bills. Some differences involve omission, spacing, trade style or equivalent corporate suffixes. The carrier metric does not classify all differences as the wrong company.

B and F share 132 triples. Of these, 125 match the first inventory. They produced identical complete identifier sets for 37 bills. Of those, 32 match the first inventory. **The union misses three preferred triples**, all subtype decisions on direct 19, 41 and 51. After adjudication the same three remain absent from the union. B agrees with 129 of 141 and F with 134 of 141. Only 31 of their 37 identical sets agree with the adjudicated result. These latter comparisons are descriptive because the competing answers informed the final review.

All 355 B quotes on the 300 type and value claims are nonempty literal substrings of the indicated OCR regions. All 150 proposed literals survive in the cited text after stripping each full shipment ACID. B quotes a complete ACID in its exclusions on all 52 bills containing one, covering 63 of 64 occurrences. Neither proposal puts a full observed ACID into its target. A separate 19-digit suffix of an alphanumeric CERS reference is outside this count. A single mixed VAT and ACID line can support the VAT value independently. These two examples exposed faulty initial test assumptions and became explicit positive and negative controls.

The practical consequence is that checking quotations and recovering digits is only the first test. The next checks need the **declaration type, the owner, the local heading and any cross-page continuation**. Agreement between two reads is useful for review ordering. It left shared subtype and ownership errors in this sample.

## Verification and replay

The private directory `reader` in checkpoint `r38-baseline-build-20261226` contains the replay scripts, tests and ledgers. Reproduce from the project root using the training Python environment, the project root, `src`, `scripts` and the synthesis site packages on `PYTHONPATH`, standard assertions enabled, no visible GPU and restrictive file permissions. Set `K`, `V1` and `W` to the private checkpoint directories for `r38-donor-refresh-20261226`, `r38-baseline-qualification-20261226` and `r38-baseline-build-20261226`. Keep every generated artifact private.

1. Run `reviewbank.py`. Its `load.py` verifies the two archived qualification scripts before loading them. The real split, register, history, review, membership and evaluation digests are checked. The private direct receipt starts with `0836e290f82e` and the bank receipt with `5d75aa5eebd3`. Replays compare existing outputs byte-for-byte.
2. Run `layout.py` and `pairs.py` for the separate split and native-content checks. Logs record aggregate results and private offsets. The profiles were 17.20 seconds for the register and provenance checks, 13.34 seconds for Flow split replay and 14.19 seconds for content signatures. Peak resident memory per process was approximately 374, 1,000 and 416 MiB respectively.
3. Run `assign.py` against the private manual review `assign.txt`. It reconstructs the frozen first ledger `3d88471622d7`. Run `adjudicate.py` for the separate decisions ledger `a480ef80b430`. They replayed in 0.90 and 0.94 seconds, using under 47 MiB per process. The optional `present.py` and `view.py` are sensitive local reading tools. They print private OCR to the console.
4. Run `check.py` and `agreement.py` using `W/root/readings.jsonl` with digest prefix `0c24f60ebbe1`. They reconstruct the exact comparisons. Run `rehearse.py` to test joining the adjudicated fields to the common-field projection. On `policy/staging.jsonl` prefix `b66232c6904a` all 141 IDs had compatible owners. None targeted an alias-only notify or overlapped its own compact address. All 53 combined parties and transport blocks passed the strict JSON-mode schema. Full-document assembly is separate.
5. Run `test_review.py -v`. All 11 controls passed. They cover document binding, unsupported digit changes, duplicate triples, path and evidence mismatches, notify indexing, mixed and isolated shipment filings, separate customs references and SCAC headings. Ruff checks passed on the private Python files. These are new offline checks. The timings are single local observations with no prior production runtime to compare.

These results apply to the pinned draws and the stated interpretation of the labeling rules. The adjudicated file includes decision flags so that downstream users can distinguish direct readings from policy-sensitive choices.
