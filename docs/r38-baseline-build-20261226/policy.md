# Common-field audit of the 53 direct anchors and donor variants

This review concerns the facts shared by the old real labels and the present reduced direct task. The conclusions apply to the pinned inputs, including their anonymization and OCR damage. The old answers, independent model outputs and this review can share errors. All judgment here was machine-assisted. No measured number below is a forecast of downstream F1 or a human reference accuracy.

## Direct bills

I matched the archived R34 training rows to the 53 selected document keys, checked the stored OCR hashes, verified the old canonical JSON and projected it into the active R35 task. I read the actual reported text by page, OCR region and position, including continuations. The pre-comparison proposal was frozen before comparing this batch of readings. Twelve bills overlapped the earlier qualification work, so that subset had already been studied. No held-out examples supplied labels.

The common scope covers bill references, negotiability, party identities and contacts, vessel, voyage, route, service, goods description, origin, tariff codes, measures, hazards, freight terms, originals, issue and on-board facts. Separate adjudications supply the document title, carrier, registration IDs, equipment, placements, packages, handling and marks. Intermediate projections contain provisional values outside this scope. The merge takes only the common part of the resolved target.

| Comparison with canonical historical projection | Count |
|---|---:|
| Direct documents with a changed common field | 24 of 53 |
| Indexed paths removed | 29 |
| Indexed paths added | 4 |
| Shared paths whose values changed | 24 |
| Final common scalar paths | 1,867 |
| Of which explicit nulls | 42 |
| Absent fields or branches recorded separately | 1,308 |
| Absent entries with a cited competing or excluded source | 63 |

The 30 initial and 13 subsequent decisions operate on entire fields, lists or objects. The path counts instead use indexed scalar leaves and include shifts after a list member is removed. Missing a role suppresses that whole branch. Empty branches do not earn credit as correct individual predictions. For ordinary absence, the ledger records the review outcome. Only the 63 specific exclusions point to particular disputed evidence.

### What needed actual adjudication

- **Location and ownership.** Two bills had a discharge or loading locality with a country printed in another context. The agency address and place of issue do not qualify the port. On two more bills offices in the destination area lacked a clear cargo-release or destination-agent assignment. A notify party cannot inherit the importer country from another role. These decisions follow the ownership rules in §7 and the location guidance in the R35 gold prompt, particularly lines 1282–1286 and 1342 onward of the validation agent.
- **Contact continuation.** A paired double-star continued a consignee block into an email elsewhere. A different continuation belonged to a fax. Four OCR email candidates across three bills contained damage incompatible with the active email checker. They were omitted and logged with the rejected source evidence. Their punctuation was never reconstructed from a plausible address.
- **Freight and route.** On one bill a locality near the receipt area belonged to the freight field. The horizontal position, competing receipt value and repeated rider resolved it. In another case a distinct demurrage declaration had to be separated from explicit prepaid main freight. An empty table, a payment locality alone or a single surcharge supplies no shipment payment arrangement.
- **Service.** A printed SD/CY pair supports door to container yard even though all three readers missed that pair. CFS/CFS alone does not specify less-than-container load. The presence of both ports does not imply a port-to-port service declaration. A damaged apparent load pairing remained omitted when a separate clean handover declaration could be retained. Six bills retain the short standalone FCL endorsement in a numbered list. This is a review judgment about those endorsements and does not generalize to conditional liability prose.
- **Measures and totals.** Two bills printed both equivalent tonnes and kilograms. The primary headed gross column was retained in kilograms, with net in the unit actually attached to it. An unreadable unit on a different bill ruled out that measure. Per-equipment net weights could not establish the semantic role of a separate unlabeled aggregate. No computed total was substituted.
- **References.** A proposed tariff number was isolated digits with no tariff context. A proposed booking number appeared twice with an unreadable caption. Both were omitted. Two vessel voyage captions were removed from the value. One bill number remains a documented exception to the linear grounding check. Its prefix and suffix occupy the same narrow column, with intervening OCR regions starting in another column. The evidence ledger binds both pieces. This exception is limited to the exact input and path.

The relevant executable contracts are in the R35 validation agent, the R33 location, origin and freight definitions, and the R34 service definitions inherited by the current task. The deterministic agent only checks some literal casing fields. In particular its collector at lines 320–350 omits payment location and goods origin. The schema still requires source casing there.

### Reader comparison

I compared each answer by exact path, list index and value. Numeric values use decimal equivalence and B's explicit same-as null representation maps to JSON null. The final adjudication used these readings, the historical answer and source review. This measures disagreement with those decisions on the same inputs.

| Common scope | B, claims with citations | F, whole answer |
|---|---:|---:|
| Matches among 1,867 adjudicated paths | 1,810 | 1,783 |
| Competing value at same path | 36 | 51 |
| Missing path | 21 | 33 |
| Extra path | 50 | 33 |
| Exact common scope on a whole bill | 19 of 53 | 21 of 53 |

Both readers matched 1,772 final paths. Neither supplied the final answer on 46. In addition to differences on final fields there were extra proposed paths. Agreement alone would preserve some ownership errors. On service alone, B, F and the specialized E read matched 87, 88 and 93 of the 97 populated values respectively. They added 14, 1 and 17 extra paths. Exact service records were 35, 46 and 40 of 53. Better recall in the specialist came with additional unsupported fields.

### Evidence and replay

The private review freezes OCR addresses and exact quotes for each positive or explicit null path, the semantic justification and a separate absence ledger. The binding check accounts for 1,009 contiguous strings, 20 compact matches, 11 ordered joins, 230 country readings, 101 measures with 101 units, 97 services, 92 dates, 55 same-as values, 53 negotiability decisions, 51 freight arrangements, 46 original counts and one hazard. Country checks include a small number of explicitly reviewed OCR distortions. Exact region binding cannot validate those interpretations by itself.

The private replay uses the fenced panel in its original order, the archived real training rows and the three frozen readings for each bill. The projection and ruling scripts make the initial decision ledger. The comparison, binding and context scripts resolve citations, with explicit corrections to source assignments. The finalization script asserts the prior values, checks canonicalization and records the one grounding exception. The verification and comparison scripts inspect the resulting proof ledger and calculate the tables here. The common paths in the merged direct input matched all 1,867 adjudicated leaves.

A targeted negative test injected seven independent corruptions per record, including source quote changes, claim loss, duplication, changed document index, removed absence, value drift and removed sources. All 371 were rejected. A timed in-memory verification pass took 0.013 seconds and the process peaked at about 92 MiB. This is an offline integrity check with inputs already loaded. It gives no independent measurement of correct semantic ownership. No training runtime changed.

## Donor variants

An initial scan of 1,356 native and reserve variants revealed a recurring country assignment error. A synthetic shipment knows the country of a port even where the form prints just the port. A document-wide lookup happily finds the country elsewhere. For example, an issue locality and a freight payment locality might contain no country, while the port of loading prints both. A different form printed the country in a destination agency address but only a bare port under discharge. The direct panel contained the same failure on the real counterpart.

I checked the stored source replacement evidence and actual generated OCR by role, including adjacent fields, repeated rider headings, marks and footnotes. In the 2,587 prefilter candidates I identified 646 country paths in 23 family and field combinations where the printed local role lacked the country. Every flagged role was checked for the named locality against its specific heading, including OCR values preceding their heading in reading order. Reviewed cross-references were retained. In particular two distinct footnote markers led from the loading and discharge names to their respective country wording on another page. The corrections are a finite per-document review ledger. No global country deletion or generation-time family rule is warranted.

I also checked literal payment and origin spelling by recovering the printed value in the correct column, including split words and interrupted lines. The initial candidate ledger contains 440 payment-place and 133 origin casing changes, in addition to the 646 country removals. Each case edit asserts unchanged letters ignoring case. These proposal counts include candidates held for unrelated reasons. The ninth donor build contains 641 native and 907 reserve rows from 76 active source families. The table counts only changes applying to these accepted rows.

| Reviewed corrections | Native | Reserve | Combined |
|---|---:|---:|---:|
| Remove country of issue | 70 | 177 | 247 |
| Remove payment-place country | 16 | 47 | 63 |
| Remove loading or discharge country | 29 | 80 | 109 |
| Restore payment-place case | 82 | 150 | 232 |
| Restore goods-origin case | 7 | 25 | 32 |
| Restore issue locality and route casing after checking ambiguous strings and wrapped fields | 10 | 23 | 33 |
| Total path decisions | 214 | 502 | 716 |
| Distinct variants with edits | 168 | 343 | 511 |

All 716 decisions matched the exported ninth build, including the absence of all 419 unsupported countries. The remaining 297 changes restored case while preserving all other characters. A further reserve case had an explicit manufacturing country inside the product description. The donor review added its missing origin separately. Native rows had 36 goods origin labels, reserve rows had 71.

For comparison I looked for competing or absent main-freight cues. The same pool had 1,166 prepaid, 222 collect and 160 without a payment arrangement. Of the 1,388 positive labels, 1,360 matched the indicated main-freight wording under a narrow screen that allows fused words and minor caption damage. The remaining 28 were an X in the prepaid column, checked against both heading positions on each bill. The text screen does not prove economic correctness, missing-label recall or the absence of subtler contradictory clauses. I found no reason to infer arrangement from payment place alone. The origin review distinguished real declarations from captions concerning an origin agency and from boilerplate. An omitted continuation and an explicitly populated origin remain materially different cases.

The private replay uses the candidate census and country, payment and origin review scripts, then an exact join on candidate ID, source document ID, field path and prior value. A second check scans compact text for unresolved case and interleaving, traces wrapped names through left-edge alignment and inspects the supporting regions. In the eighth build 90 locality or origin values lacked a contiguous compact match. All 90 could be reconstructed in their columns, with 28 casing fixes among them. I repeated this reconstruction on the ninth build. All 90 matched the expected casing. This illustrates both directions of error in a text-only filter. It can accept a country from an unrelated box and reject an entirely readable wrapped value.
