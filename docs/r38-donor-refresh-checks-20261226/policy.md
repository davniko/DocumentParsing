# Upgrading the historical real bills for the current extractor

[Main findings](../r38-where-synthesis-differs-and-donor-refresh-2026-12-26.md) · [Evidence and replay](replay.md) · [Revised membership and repeated checks](bank.md)

The detailed counts below refer to the first feasibility draw. The revised register replaces 15 donors, including five direct examples.

**Decision.** Reuse the 53 nominated real OCR records as the starting point for the direct real portion of a historical-recipe comparison. Each needs a full review for omissions and changed conventions. All 200 sources need privacy, form and slot inspection if used as donors. Only a source used as a real supervised example needs a complete reconstruction of its old shipment. Every newly filled example needs a fresh target grounded in its own final input.

This is an offline audit and a proposed procedure. No bill was relabeled, approved or submitted to a model. The experiments use the archived Stage 3 C/D populations, the real evaluation files and the deterministic dry draw. Later repairs to the generator require fresh outputs to measure. See the [earlier schema crosswalk](../r38-realism-and-r34v2-checks-20261226/fields.md) for all 49 historic package tokens, structural coverage, the Val migration comparison and inverse ambiguity. The crosswalk proposes candidates. This pass tests how to decide whether to keep them.

## What is actually in the nominated records

The applicable extraction task is `bill_of_lading_extraction_r35_reduced_direct` even when the data generation version is called R37 or R38. The proposed historical baseline uses today's task on both sides. A full real record is the archived anonymized Paddle input plus a fresh, directly supervised target. Treat the corresponding original PDF, the old target and any filled synthetic derivative as three other artifacts.

I joined the nominated records back to `real-train.jsonl`, verified the joined OCR and first referenced evidence hashes and applied the prior structural projection in memory. All 53 have `pages` and `bboxText`. None has a top-level `rasterPaths` or `sourcePdfId` suitable for the existing validation CLI. Replaying the stage tokenizer at 6,140 tokens per page cuts no further regions in these 103 pages or the wider 394 pages of the 200. This says nothing about content removed before archival. The first referenced evidence file had a staged privacy/readback status on 43, an unpublished repair status on 3, and no such status on 7. None of the 53 first files exposed `fieldEvidence` or `targetPath`. They are provenance pointers. A deeper lineage review may recover more. Do not treat either their status or former inclusion in training as present-day per-leaf clearance.

| Scope | 53 proposed anchors | Wider 200 including them | What it means |
|---|---:|---:|---|
| Archived pages | 103 | 394 | Check continuation and terms ownership even when a cover seems complete |
| Title-like and carrier-like cues | 53 and 53 | 200 and 197 | Body text and legal clauses can also match |
| Broad registration cues | 51 | 185 | Neither structural projection supplies a single party ID |
| Marks cues | 51 | 192 | Blank headings and equipment in the marks area count too |
| SCAC-like text | 14 | 61 | Each code still needs its own heading |
| Projected bills with seals | 49 | 188 | The 53 contain 112 seal numbers on a population with 109 equipment IDs |
| Simple issuer-before-seal cues | 2 | 25 | Issuer scope can also come from a column header |
| Handling cue vs projected positive | 13 vs 4 | 53 vs 22 | Review legacy positives and search true omissions separately |
| Multiple package rows | 0 | 2 | Test nested packaging outside the direct subset |

These are search queues. They include false positives and miss unusual phrasing. Other projected positives in the 53 include 27 bookings, 46 counts of originals, 19 delivery agents, 4 forwarders, 12 notify references, 17 bills with multiple placements, 4 carrying setpoints and one dangerous-goods declaration. Rare branches require independent test fixtures even if they are absent from this draw. In the 149 protected references, 141 bills contain a party ID, 89 supply marks, 144 supply a carrier name and 16 include at least one sealing party. These are checks on scope, never prevalence quotas.

## What the real-label validator proves

I ran `run_r35_deterministic_gate` with the pinned country registry and each record's own `joinedRawText`. The categories are exclusive. These are bills, including the warning-only column.

| Population | Errors | Warnings only | No findings |
|---|---:|---:|---:|
| 53 anchor projections | 4 | 39 | 10 |
| 200 donor projections | 16 | 116 | 68 |
| Val | 3 | 7 | 50 |
| Ext | 1 | 7 | 81 |
| Archived C | 3 | 386 | 1,099 |
| Archived D | 5 | 361 | 1,122 |

* All ten apparently clean anchors still have both a title-like cue and a party-ID cue. Across the 53, the validator reports 47 unattached importer warnings in 41 bills. The larger omission search applies to all 53.
* Three invalid-format emails across two anchors and all four across three Val bills occur literally in OCR, including disruptive spaces. The format check detects an actual string problem. It cannot authorize rewriting names, merging broken tokens or fabricating an email. Keep a documented verbatim exception only where the owned OCR clearly supplies a contact and the task accepts it. Otherwise mark the specific unusable evidence and review its treatment.
* One anchor has a commercial/customs handling error. A separate warning category flags ungrounded handling. Re-read all five old handling strings across four anchors and inspect the other 49 for omissions.
* All three ungrounded B/L numbers in the 200, including one in the 53, have **both exact alphanumeric pieces** vertically aligned in a B/L block. In the anchor, the four-letter prefix and 12 digits start at 5.2% of page width on successive lines, with two other OCR entries interleaved. The primary field elsewhere also shows the numeric portion. A joined-string check fails. Confirm the full identifier against its caption, companion occurrence and competing booking before accepting a multi-span join. Neither an isolated matching suffix nor the presence of four nearby letters is sufficient.
* One Ext equipment target needs a leading character correction absent from OCR. The [earlier audit](../r37-v3plus-fix-audit-2026-12-18.md) records this exception. Preserve the reference for comparison. Prohibit the repair in new examples. A [prior description audit](../r37-transfer-mechanisms-2026-12-18.md) also flags unsupported separators in nine Ext descriptions. Preserve punctuation and apply one documented join convention.
* Archived C and D errors are all carrier codes whose literal values occur in OCR. In all eight cases I found neither `SCAC` after removing nonletters nor a `CARRIER CODE` phrase. Require heading-to-code evidence even when the code is valid. These are candidates for removal or a corrected rendering with a fresh OCR check.
* The opposite error also matters. The validator flagged a valid-looking unextracted ISO ID on 55 C and 59 D bills. In 54 and 58, respectively, the exact extra identifier equals the manifest's deliberate `c0_iso_ref_distractor` and there is no inventory. The other one in each arm has a genuine inventory entry and the extra ID equals the labeled `bookingNumber` in a booking context. All 114 warnings therefore have an alternative explanation. A blanket rule adding every valid match to inventory would teach false associations. Confirm role from the observed page before consulting the generator's explanation.

### Controlled failures

I selected only the 131 Val/Ext references with no initial findings. I changed one thing at a time in memory, required a changed canonical target, reran the same gate on the unchanged OCR, and verified restoration after each record. These are sensitivity tests against deliberately different labels. They estimate neither the frequency of mistakes in the corpus nor the quality of a future reviewer.

| Mutation | Changes | Passed with no finding |
|---|---:|---:|
| Absent synthetic B/L number, positive detection control | 130 | 0 |
| Absent synthetic party ID value, positive detection control | 123 | 0 |
| Replace booking with existing B/L | 34 | 34 |
| Force house title | 131 | 131 |
| Invent shipper name | 131 | 131 |
| Exchange shipper and consignee names | 125 | 125 |
| Exchange their registration lists | 86 | 40 |
| Change an identifier's type to passport | 123 | 123 |
| Exchange loading and discharge names | 129 | 129 |
| Exchange seals between equipment rows | 45 | 45 |
| Invent sealing party | 96 | 96 |
| Invent package construction material | 127 | 127 |
| Substitute a row count for a different declared total | 39 | 39 |
| Inject very large per-equipment count | 111 | 111 |
| Exchange different per-equipment counts, retaining their sum | 23 | 23 |
| Exchange net and gross values | 36 | 36 |
| Change gross unit | 126 | 126 |
| Remove delivery agent | 80 | 80 |
| Remove marks | 79 | 79 |
| Remove commercial description | 130 | 130 |

The other 46 identifier exchanges raised warnings only. The gate successfully rejects fabricated identifier strings. Its input lacks a row, owner or span map. It cannot certify which printed instance serves which purpose, nor whether a valid optional field was omitted. Do not rank anchor quality by the raw number of warnings. A useful release test is to replay the same classes of perturbation against **frozen, independently established span and relationship evidence**. Require a specific conflict for each deliberate error while the original passes or has a documented exception. Include equivalent reformattings and legitimate repeated values as positive controls. No model training is needed for this test.

## Policy to freeze before the first annotation

Use `BILL_OF_LADING_LABELING_REFERENCE_V2.md` in full. Its §§1–16 provide the evidence, semantic grouping, eligibility, duplicate and warning rules. §17 overrides older policy in the named areas. The actual output is defined by the reduced task and the R35 schema. For inherited topics where the v2 projector and the current task diverge, below is the proposed reconciliation based on the R35 prompt, field definitions and read-only checks. Record the decision in the labeling version and test each disputed convention on constructed examples before processing. Escalate an unresolved conflict instead of choosing whichever version passes the gate.

### Bill and routing

| Group | Evidence and output rule |
|---|---|
| Eligibility and page scope | One maritime shipment with a sea leg. Link cover, riders, repeated copies and terms to that bill. Separate merged bills, resolve conflicting revisions and hold incomplete sequences. Exclude portal metadata and generic terms. Register repeated facts once in their source order. Distinguish an empty form caption from an entered value. |
| Title | Ground the five-way type in the page-zero title. An ocean or combined-transport B/L stays a B/L under the operational mappings. House, master, sea waybill and multimodal transport document need their own title evidence. A master reference on a house form does not establish a master title. |
| Numbers and dates | Bind current, original, master and booking numbers separately. Strip captions and retain significant characters. Require a separate booking occurrence to repeat the B/L. Number of originals is a populated count, 0–99, using the denominator of copy notation. Preserve zero. Ignore default legal counts. Split place and issue date. Separate shipped-on-board date, issue date, invoice and other dates. Use ISO dates, explicit order first, then the prompt's day-first convention for ambiguous cases. |
| Negotiability | Mandatory key. Sea waybill means non-negotiable. Named straight consignments are non-negotiable. Bare order means negotiable with consignee omitted. For order of a named party retain the name after the prefix. Copy stamps and conditional boilerplate cannot reverse the completed consignee. Cite the applicable terms and field together. Recognize actual express-bill wording under §4. Use null when unsupported. |
| Vessel and carrier | Find the issuing carrier, line or NVOCC in OCR-supported letterhead, signature or footer. Distinguish the signatory agent. Require explicit SCAC heading and 2–4 uppercase letters per §17.4 and operational prompt, despite broader schema prose mentioning Carrier Code. Hold ambiguous carrier-only headings. No prefix inference. Separate vessel from voyage under main carriage, strip vessel prefix and accept only explicit, checksum-valid seven-digit vessel IMO. |
| Geography | Bind receipt, loading, transshipment, discharge, delivery and final destination to their own captions. Use literal locality and facility wording, preserving qualifying port/terminal text. Separate attached country or location code. Normalize explicitly owned country names/codes to the pinned uppercase English country vocabulary. No country from a city or carrier. Apply the same locality policy to issue and freight payment places. |
| Service and payment | Extract explicit load mode including mixed directions or breakbulk. Capture both ends of a supported handover pair independently of load mode. Do not derive FCL from a table. Require shipment-level evidence for prepaid, collect, third party or payable elsewhere. A real named payment location can stand alone. Under “freight payable at”, DESTINATION means collect without a place. Exclude contract references, individual surcharges and Incoterms as payment evidence. |

### Parties and identity

1. Inspect shipper, consignee, every notify party, forwarder, delivery agent and consolidator, including declarations and continuations. A release or arrival contact can be a delivery agent. An issuing office, arbitrary contact footer or reference alone is insufficient. A delivery office and a notify block can both be present.
2. Keep literal owned name and address text. Join address lines with one space. Remove captions, contact and tax lines. Retain printed inline country in `addressLine` and independently normalize `country`. This differs from the older v2 de-duplication rule. Of 438 emitted party countries in the real references, 396 appear case-insensitively in the corresponding address. Eighteen preferred names never appear literally anywhere in their OCR. Require the exact underlying country expression plus the registry transform.
3. Preserve people, phone, email and web contacts under the owner. Join distinct named contacts in source order using the prescribed semicolon-and-space delimiter. Exclude fax-only numbers and keep joint telephone/fax numbers. Do not apply this punctuation convention to descriptions.
4. Only explicit same-as wording permits a notify reference to an actual emitted shipper or consignee. Full duplicated details remain an independent entry with `sameAs: null`. A reference cannot carry identity or IDs. Attach details for the referenced party there. Separately owned notify contact overrides are possible in the schema and occur on 1 of 43 references across Val and Ext. Adjudicate this distinction explicitly.
5. Search each block and cargo/remarks for identifiers. Retain the caption-free OCR value and the §17.3 type. Distinguish VAT/TVA, TRN/GST/GSTIN, tax ID/TIN/CNPJ, evidenced Chinese unified credit codes, EORI, importer/exporter registrations, commercial registrations, national ID, passport and genuine other registry IDs. Strong Chinese credit-code context may override a generic VAT caption under the prompt. Exclude broker license numbers, shipment-level ACID and countries. Deduplicate identical type/value pairs within the same owner. Four reference party entries repeat a value under different types. Require separate semantic support before retaining both.
6. Bind exporter declarations to the shipper when supported. A contradictory exporter country requires omission and a policy warning under the operational prompt. For importer tax declarations use the actual consignee on a straight bill. With bare order or a financing bank, the prompt directs them to the first notify party as importer. Check actual ownership, missing or multiple notifications and references before assignment. Escalate ambiguity instead of attaching mechanically by index. The schema allows IDs on all roles, including delivery agents. Eleven such delivery identifiers occur across the two references.

### Equipment, goods and quantities

| Group | Evidence and output rule |
|---|---|
| Inventory and equipment type | Verify the actual inventory role first. Preserve the 11 alphanumerics, allowing presentation separators only. Require ISO shape and check digit. Never repair from an image. Log failed rows and check repeated intact occurrences. Bind each type expression to its row or explicit shared scope. Use frozen supported category mappings or uppercase `typeDescription` when neither category is known. The old prompt includes bare-length examples with assumed standard/GP categories. Review ambiguous length-only cases separately before treating those examples as universal rules. |
| Seals and container measures | Preserve distinct owned seals in source order with prefixes, hyphens and leading zeros. Supply a sealing party only from a linked explicit issuer clause or column. Never default bare seals to carrier. VGM is explicitly verified mass in kg or lb. Require setpoint context and C/F unit for carrying temperature. If no eligible equipment can own it, record an unrepresentable omission. |
| Goods grouping | Apply the current consolidated shipment convention on eligible bills. All 149 real references have one goods item. Preserve separate evidence groups for different commodity lines and their associated marks, codes and measures before projecting. Escalate incompatible evidence that cannot be represented together. Keep the clean commercial text without titles, STC, tax, IDs, freight, handling, equipment or legal matter. Preserve supported order, casing, punctuation and continuation. |
| Marks, origin and tariff | Keep actual package marks in order, including explicit N/M or no-marks wording in context. Exclude equipment, seals, counts and tax even inside marks. Retain explicit manufacture or origin wording with source casing, or a separately printed origin identifier where supported. The schema retains `origin.identifier` and two Val bills use it. HS requires customs or tariff context and 6–18 digits after permitted separator removal, unique in source order. |
| Packages | Distinguish separately stated outer and inner levels and attach their own quantities. Quantity-only and family-only rows are legal. Use 44 families, otherwise the designated `OTHER_PACKAGE_TYPE` with uppercase printed noun. Only explicit package construction supports material or sorted unique qualifiers. Distinguish cargo substance and wood-treatment notices. Neither axes nor raw noun can float without a family. No raw noun beside a recognized family. |
| Mass, volume and counts | Cite each printed scalar, its scope and unit. Parse decimal and thousands conventions using nearby formats and units, escalating competing readings. Prefer kg when kg and lb represent the same cargo mass. Cargo accepts kg, lb or metric tonnes. Volume uses cubic metres. Never compute an absent total or remainder. Review the older §10 pallet-range exception against the current declared-totals rule before admitting any inferred cardinality. |
| Handling and DG | Keep supported care, storage, stacking, stowage, segregation, ventilation and humidity. Exclude pure temperature, customs, demurrage, documentary release and liability text. Bind each DG declaration to its own explicitly supported four-digit UN number, hazard and subsidiary classes, packing group and flash point with unit. R35 permits a packing group independently of flash point. Do not treat absence as explicit NOT_ASSIGNED. |
| Exclusions | Keep §17.6 omissions outside the target, including full/empty, seal type, forwarding/export references, party city, vessel flag, ETA/ETD and freight money. Do not resurrect v2-only fields or wrappers. |

### Why placement evidence needs two levels

All 129 real references with equipment have placement membership covering the emitted equipment IDs. Keep this current convention on consolidated shipments. Resolve the inventory first. Then link each accepted equipment key to the shipment and attach only its own printed count, if established. A directly printed total can serve one container when that is genuinely the entire shipment and the package level is unambiguous. **One remaining valid ID is insufficient to establish a one-container shipment.**

Of 50 equipment-bearing anchors, 48 have a fully quantified schedule and declared package quantity. One links three containers to the goods and has a pallet total with no per-container counts. One lacks the declared package count. The current schema supports membership without a count. Keep the former's three links and verify the independent total without inventing allocations.

For one package row with a declared quantity and all retained placements quantified, the placement sum differs from the total on 0/49 Val, 5/63 Ext, 0/998 C and 0/1,003 D. All five Ext differences coincide with a printed number within seven native regions of a malformed candidate absent from retained inventory. Two fail syntax and three fail the check digit. The [earlier row inspection](../r37-v3plus-fix-audit-2026-12-18.md) traces all five to the excluded rows. Two leave just one valid equipment entry. A uniform conservation rule would damage this supervision. Use reconciliation as a diagnostic conditional on row coverage and package level. The exact difference test is a review aid and must never manufacture an allocation. Include this case in the generated and donor-derived acceptance tests.

## Extraction and release procedure

1. **Freeze the reviewed unit.** Bind split, source lineage and document boundary to exact ordered Paddle regions, geometry, joined text, page clipping, tokenizer, schema, policy, normalization registry and their hashes. Verify privacy and absence of protected groups before external review. Label the archived anonymized input. If an original PDF has different values, never pair its unmodified raster with this text. Build a coordinate overlay from these same regions or use a verified matching anonymized rendering. Where printed checks, crossings or rulings matter and the overlay is insufficient, obtain aligned visual evidence or hold that decision. Reprocessing an original and anonymizing again creates a new input requiring a full replay.
2. **Do a blind complete read.** Use DeepSeek V4.1 Flash 1214 for intelligent decisions under the agreed processing controls. Remove legacy targets, protected examples and document identifiers from the review prompt. Provide local page/region/character indices and page geometry. Ask first for bill boundaries and roles, competing headings, record rows, attached clauses, unresolved fragments and continuation links. Require a reviewed scope for each field group, including those with no candidate. Use full cross-page context when ownership crosses pages.
3. **Prove each proposed leaf.** Store private sidecar entries keyed by semantic owner and final indexed path. Record ordered source spans as page, native region, half-open character offsets, corresponding box, heading/role spans, covered row and scope, relation to repeated mentions, authorized transformation and version, raw-to-target reconstruction, reviewer and disposition. For a count the necessary context includes the equipment row, package level and quantity header. For an identifier it includes the declared type and actual party. A value's occurrence elsewhere does not discharge these obligations. Match exact characters before applying authorized joins or normalizations.
4. **Read independently for omissions.** Have a fresh DeepSeek pass identify fields from the same authorized source without seeing the first answer or historical suggestion. A useful alternate task is to assign candidate spans to owners and identify plausible rejected alternatives. Include globally rare roles and every zero-cue case. Then compare both against the old projected values and the full candidate inventory. Match semantics first, compare source order separately, and distinguish added, removed, retyped, reassigned and unchanged leaves. Require evidence for unchanged leaves too. Same-model agreement remains correlated.
5. **Resolve disagreement and absence.** Route unaccounted cues, changed historical bindings, lexical disagreements, competing quantities, malformed IDs, conflicting pages, warning/error codes and any unsupported transform through focused review with surrounding context. Keep separate states for supported, reviewed absent, excluded by policy, unrepresentable, OCR-unusable, unresolved and ineligible. Require an explicit rationale for a known gate exception. A source may be eligible while one answer is unresolved. A full direct target cannot silently treat that answer as absent. Adjudicate it or replace from the predeclared reserve within the same stratum, recording any quota change.
6. **Release only after replay.** Rebuild the sparse target from adjudicated evidence. Preserve mandatory `negotiability` and per-notify `sameAs` including meaningful nulls. Validate against the task, round-trip the exact training serializer, check all key relationships, input and decoder budgets, resolve every gate finding and preserve the signed-off evidence digest. Count unresolved scope and support failures explicitly. Review all complete 53 before committing this small direct cohort. Publish coverage, additions, removals, owner changes, disagreement and adjudication rates by field and source. Report blind agreement separately from independent evidence review. Freeze once across experiments.

A donor's verified template still needs coverage of all variable spans, repeated mentions, cross-field dependencies and residual private text. When new facts are inserted, validate their final appearance, ownership and absence of stale values on the **actual input for that arm**. Do not copy the donor's approved old billing facts or infer a new training target from its template slots alone. Keep Val and Ext read-only throughout, excluded from development prompts and labeling caches.

## Code paths and reproducibility

* `src/document_ocr/training/tasks.py` lines 46–68, 125–149, 238–279, 483–506 and 566–580 define task handling. `src/document_ocr/label_schemas/bill_of_lading_r35.py` lines 60–176, 176–297, 299–407, 409–538 and 806–859 define the principal enums, owner constraints, scope and canonical target. See also `bill_of_lading_r33.py` lines 333–478 and `bill_of_lading_r34.py` lines 56–102 in the same directory for inherited fields.
* `src/document_ocr/labeling_agents/r35_validation_gold.py` lines 384–524 contain identifier and country helpers, 525–1143 the deterministic gate, 1205–1459 the operating prompt, 1966–2011 the input interface, 2048–2078 the agreement branch and 2127–2150 the final review. Reuse tested primitives. The cache decision at 2396–2408 checks prompt version, mode and first two model names without binding input geometry and policy contents. The exporter at 2456–2496 writes eligible nonempty targets even if final gate errors remain, recording counts in metadata. An exported row alone is insufficient for release.
* `scripts/label_r35_real_validation.py` lines 25–56 contains model defaults and old run modes. `scripts/build_r35_val60_gold.py` lines 734–900 contains broad matching and index-specific historical edits. Avoid carrying those edits or protected examples into a general training annotator.
* The private probe directory contains the following CPU replays. Use the repository root, pinned training environment with source imports and prior audit dependencies, no GPU and no bytecode writes. Set `Y` to the prior private `r38-realism-and-r34v2-20261226` checkpoint with `fields/all_tokens.py` and `pool/draw.jsonl`, `X` to `artifacts/flow_v8`, and put the nominated `anchor53.jsonl` alongside the probes. The nomination SHA-256 is `4083b0488109403a7927cc2f96ed9b4f3bd5ec796a3973f9741b7e0822657118`. The digest of `get_training_task(...).prompt_schema_json()` is `ab3699fff82ed616bfa48897f82c3b42e0183346f9356e17de5fcf1d85fee9ae`.

| Probe | Reproduction |
|---|---|
| `audit.py val ext draw anchor C D` | Run with Python for the gate and placement counts, party-country and reference comparisons |
| `focus.py` | Check task shape and occurrence counts including rare inherited fields |
| `detail.py` | Replay tokenizer clipping, verify OCR/evidence receipts and capture broad search obligations |
| `anomalies.py` and `proofs.py` | Inspect aligned B/L fragments, count gaps and the single unsupported equipment correction using masked shapes |
| `distractors.py` and `binding.py` | Compare generated manifests, booking collisions, SCAC and invalid equipment context |
| `mutate.py` | Run the isolated sensitivity checks in memory, asserting restored inputs |

No training result or model quality gain is inferred from this preflight.
