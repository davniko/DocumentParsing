# Cargo, marks and equipment review of the refreshed baseline

The key difference between accurate transcription and accurate supervision is the **role of each occurrence**. A container count, its length, a package count and part of a weight can all have the same digits. On a real document, a package assignment may also be explicit on a different row or page. The audit tested both directions on the final Paddle regions.

## Scope and independence

The private direct panel contains **53 historical anonymized training bills, 103 pages and 8,646 regions**. This is a fixed operational panel. Ordinals in this section are zero-based in the private 53-row manifest. The analysis used the OCR and its boxes as the evidence boundary. No repair from a PDF or restoration of a private identity was used.

I carried over the 12 independent pilot reviews by stable document key and reviewed the remaining 41 against their final OCR before reading candidate answers. The first six semantic groups were frozen before comparison against the historical direct targets and this panel's readers. Pilot outputs had already been studied. The extension's aggregate results therefore include those 12 reused cases. A single marks hold was adjudicated after comparison. Physical attributes were reviewed separately, after the first semantic comparison, using the owned rows, then compared with both readers and the previous projection. This is AI-assisted reference review. It has no human adjudication guarantee.

The controlling sources were the [labeling reference, §§1–3, 9–10 and 17](../../BILL_OF_LADING_LABELING_REFERENCE_V2.md), the [R35 reader's equipment and package instructions](../../src/document_ocr/labeling_agents/r35_validation_gold.py#L1350), the [placement instruction](../../src/document_ocr/labeling_agents/r35_validation_gold.py#L1436), and [the target classes](../../src/document_ocr/label_schemas/bill_of_lading_r35.py#L361). I consulted [the validation conversion](../../scripts/build_r35_val60_gold.py#L38) to understand ambiguous conventions. That comparison concerned how to represent already observed facts. No evaluation document was added to the panel.

## What survives

| Reviewed subject | Result |
|---|---|
| Equipment inventories | 108 valid identifiers on 50 bills. Three bills supply no valid identifier. |
| Owned seal numbers | 111 codes on 107 units, including four units with two. One customs and one shipper attribution are direct. The other 109 issuers stay unspecified. |
| Goods placement | 108 links. 105 have a printed associated count. Three lack individually supported counts. |
| Packaging | 57 level or type rows, 56 counts, 14 distinct families, three bills with multiple levels, two explicit construction materials and one structural qualifier. No raw catch-all noun was needed. |
| Marks and numbers | 81 entries across 30 bills, including explicitly printed no-marks statements. One post-comparison adjudication contributes four entries. |
| Physical handling | One affirmative stowage declaration. The other 52 bills have no qualifying instruction. |
| Physical equipment | 106 mapped size and type pairs. One literal type description and one unit with no readable class. The mapped sizes are 72 forty-foot high cubes, 33 twenty-foot standard and one forty-foot standard. |
| Temperature and VGM | Five refrigerated units, each with a Celsius setpoint. Zero, three instances of minus eighteen, and minus twenty-two. No explicit numeric VGM. |

On all 48 fully quantified bills with assignments and a printed shipment count, the placement counts reconcile to one declared level. In the two other containerized bills, one has three memberships without printed per-unit counts and one has individual quantities without their combined count. Arithmetic here diagnoses inconsistent assignments. It never supplies a missing target value.

The previous real labels and the reviewed references agree on **all 53 equipment inventories, owned seal codes, and placement associations including quantities**, independent of ordering. Added nested packaging on 11, 23 and 30 contributes four additional package levels. Three further apparent package changes on 17, 29 and 32 are compositional representation changes. Legacy handling on 0, 2 and 39 contains notification, cost and freight-release language that fails the current physical handling rule. The old physical projection differs on one unit, ordinal 7.

### Boundary decisions

| Ordinal | Observation and treatment |
|---|---|
| 0, 1, 17 | Respectively an unidentified unit with an orphan number, an equipment-like string starting with a digit, and an unpackaged vehicle. None supplies a usable equipment key. The written count on 1 remains admissible despite a letter in the digit form. |
| 5 | A definite deck-stowage statement lives amongst charges. Keep the physical assertion only. A permission to use deck space on 46 is different. |
| 7, 8, 28, 31 | The literal code `40H0` on 7 is unsupported by the [reviewed equipment grammar](../../src/document_ocr/synthesis/container_semantics.py#L570). A letter O at the end can have different semantics. Keep the observed literal as `typeDescription`. On 28 and 31 a separate high-cube declaration resolves it. On 8 a fused heading ending in two letters establishes no clear equipment phrase. |
| 11, 23, 30 | Respect explicit outer and inner counts. On 11 all three levels survive. A placement represents one source-linked level. On 23 the carton count is allocated, even though a pallet count is also printed. |
| 14, 34 | Apply the explicit common type declaration to all three listed units of 14. Do not copy the shared package count to each. In 34 the final two units reverse order in the detailed schedule. Join by key. |
| 17 | Keep the unpackaged condition and single-unit qualifier, consistent with the older direct representation and the [Val conversion](../../scripts/build_r35_val60_gold.py#L42). The vehicle noun remains in the description. Comparable Ext wording has also been represented as VEHICLE, a convention difference to preserve in evaluation notes. Join the wrapped chassis caption and value following [the documented example](../../scripts/build_r35_val60_gold.py#L82). |
| 18, 20, 22, 24 | Exclude alternative piece counts and a repeated carton total from marks. Preserve the underlying stencil. Exclude a non-Latin letter under §3. Separate three explicit VIN phrases from their product wording. |
| 25, 26 | A statement that the shipper declared a seal number does not establish who applied it. Keep the codes, omit the issuer. A phone printed as part of the buyer's actual stencil on 25 belongs to that stencil. |
| 29, 32, 36–38 | Wood directly modifies package nouns on 29 and 32. Plastic describes the reeled commodity on 36–38. The third equipment height in 38 is in a separate horizontally aligned OCR fragment. |
| 41, 45 | Keep the compound SIF string as one seal alongside the distinct ordinary seal, in printed order. See [the earlier compound-code review](../kie-real-reviewed-dataset-build-2026-10-04.md#L840). No explicit controlled issuer is supplied by the acronym alone. |
| 42, 43, 44 | The cover's carrying-temperature declaration on 42 resumes on the next sheet. Marks on 43 also span pages. On 44 the same seal occurs twice with different presentation punctuation. Prefer the explicit caption once. |
| 46 | Two specific row counts, no printed package total. The first seal and waybill happen to share the same OCR string. Preserve the distinct labeled roles and flag the alias for donor review. The references following each seal align with that row's goods under a shared marks and equipment heading. Under §§10 and 17.2 I accepted these headed references upon reinspection, including one continuation sign. This post-comparison decision is specific to this layout. |
| 47–51 | On 47 and 48 separate shipment totals occur on the next page. In 50 the same number denotes both units and packages. On 51 one unit ends the cover and its seal starts the continuation. Two standard-size tokens have a letter O where the numeric zero occurs on eight parallel rows. The categorical adjudication uses the same service column and retains both raw spellings. No identifier is repaired that way. |
| 52 | Keep the equipment without inventing a seal. The preceding telephone belongs to the named exporter-side contact. The separate repeated reference, consignee, destination, origin and paper wording form the marks block. |

## Comparison of both readers

B is the structured claims reader and F the direct target reader. The following counts require the complete ordered list for the specified group on a bill, with omissions and false positives counted. Optional null and absent are treated equivalently. Matching an owned seal requires the correct equipment key, code and optional issuer. Matching a package level requires all axes together. An empty list is a valid negative.

| Exact bills out of 53 | B | F |
|---|---:|---:|
| Equipment IDs | 53 | 50 |
| Seals including issuer and order | 50 | 45 |
| Placement including quantity | 53 | 50 |
| Package rows | 52 | 52 |
| Marks | 43 | 44 |
| Handling | 52 | 53 |
| All six groups | 39 | 37 |
| All six plus size, type, setpoint and VGM | 37 | 36 |

On the 41 new bills the final two rows become 29 and 28, then 27 and 27. Ignoring just the seal order at 45 gives B one more complete bill. Both readers supplied the correct five temperature settings. The handling score comes almost entirely from negatives. B missed the sole positive.

B recovered all 108 placements and all 111 owned seal numbers. Two issuer additions reduce complete seal matches to 109. F found 104 correct placements in 105 proposed. It repaired the first character of an unusable ID on 1 and missed two units on each of 14 and 35. F matched 102 complete seals in 106 proposed. B and F recovered 63 and 72 of 81 marks lines, respectively, in 78 and 81 proposed. These counts include a segmentation difference at 17.

Every one of B's 629 selected semantic claims supplied literal matching source quotes. Yet the claims could still assign an unsupported issuer, omit an entire field or use an occurrence as the wrong kind of mark. In the separately reviewed physical group B misquoted the last size and type token on 51. The offline references bind both to the printed token. B and F both chose mapped axes for 7 and B alone promoted the fused heading on 8.

The readers agreed against the review on marks at 0, 20, 24 and 52. They both split the chassis caption and code on 17, both omitted part of the stencil on 11, and both assigned a shipper issuer on 26. The two outputs differ on the vehicle package convention at 17. B further admitted unheaded reference numbers on 50, while F treated a stray code beside a country declaration on 35 as a mark. Agreement by itself would miss shared errors.

## What the checks prove

Each positive path has at least one exact support span, including page, native OCR region, half-open character offsets and the original box. Escaping, separator stripping, signed quantities, enum conversions and multiline joins are checked separately. I verified the exact source position of **632 positive semantic paths** and **331 physical paths**. These overlap on the 108 identifiers. The reviewed partial targets pass the direct schema and canonical task serialization. I compared the compiled 53-row direct release with the review again after assembly. All 53 match on these groups, including the absence decisions.

As an omission check I searched all 8,646 regions for equipment, cargo and handling cues independently of the manually selected spans. The equipment scan found the 108 supported keys and one malformed candidate. Of 155 apparent package count regions one lay outside the evidence context and proved to be a repeated count on 45. Of 28 apparent marks cues one was a legal VIN reference. All 28 explicit seal cues and three physical instruction cues in this diagnostic fell within the reviewed contexts. Cue matches cannot demonstrate completeness or ownership, especially for unheaded values.

The following probes distinguish the type of check from its outcome.

* Within a bill, exchange two unequal seal lists or two unequal placement quantities. All **202 seal swaps** and **72 quantity swaps** still pass schema validation. Every swap contradicts the recorded path-specific witness. The [Flow OCR gate](../../src/document_ocr/synthesis/flow_v8/evidence_gate.py) also added a corresponding row alarm in all 274 cases in both the early and later snapshots. This is a useful result for distinct values.
* Remove the exact package digits from copies of ordinal 51, first and fifth units, and 38, seventh unit, preserving positions and all other text. The quantity alarm did not fire. On 51 an identical numeral denotes the equipment count. On 38 it denotes the equipment length. Masking that other token too made the corresponding alarm appear in all three cases. This isolates a **wrong-occurrence match**. Removing the seal of the first unit in 51 did trigger the correct alarm. Erasing the sole zero setpoint on 13 added no alarm in this particular gate. These probes test the Flow evidence module in isolation.
* On 17, [the flat phrase test](../../src/document_ocr/labeling_agents/r35_validation_gold.py#L430) missed the wrapped chassis entry. The heading and value are left-aligned while four OCR regions from neighboring columns intervene in reading order. Joining these two exact spans in column order yields a match.
* On 51 the seventh unit ends on cover region 92. The first seal on the attachment, region 33, is followed by net weight. The next unit starts at region 35. The page-local gate has no equipment key beside the seal on that sheet. Moving that single existing witness in a diagnostic copy to the end of the preceding row clears the alarm. On 29 a one-container declaration and its count appear above the unit key, outside the local band.
* Size-witness warnings in the later snapshot persist on 9, 23, 26, 29, 33 and 49. These involve an abbreviated high cube corroborated by the full wording, reordered reefer terms, a dry token touching the service token, a reversed type and length, a plain length, and a high-cube token touching service text. The manual decisions bind the exact surface to the corresponding unit. A generic substring match would risk accepting a tariff example or another unit's dimensions.

## Donor replay and the quantity collision

This section concerns separate **synthetic** snapshots. The ordinals used for the donor families below come from the sorted donor panel. They do not refer to the real 53.

The initial replay pool `all4` contained 1,477 candidates across 76 donor families, including 641 native selections and 836 reserves. I joined all 1,477 by exact child and source key to the underlying current replay. The page objects and joined OCR text agreed. The initial pool contained 2,795 equipment IDs and placements, 2,838 seals, 1,973 printed package facts in the target, and 1,049 marks entries. The old projection carried a quantity on every placement.

A stricter local row test flagged 241 cases that had previously been admitted. I checked the 205 flagged one-container records with multiple printed package kinds, all 33 comparable records the gate passed, and the 36 flagged single-kind records. The review expanded to all equivalent cases in the 2,861-candidate stage `s5`.

| Disposition | Earlier 1,477 pool | Expanded processing input |
|---|---:|---:|
| One equipment, multiple package kinds, omit unsupported combined placement quantity | 206 | 319 |
| One equipment, multiple package kinds, retain explicitly printed total | 32 | 57 |
| Flagged single-kind cases, retain supported quantity | 36 | 86 |
| Individually recorded decisions | 274 | 462 |

These columns overlap. The second includes the first. Each receipt records source, child, hash of observed text, proposed quantity, disposition, rationale and region IDs. The decision concerns only placement quantity. It never certifies an entire candidate. Every supported package component and the equipment relationship stay intact.

In the 205 disputed additive cases, two apparently missing totals actually occupied distinct numeric quantity cells. In the 33 that passed, **three did not have a printed total in a package role**. The first matched the cargo volume, the second the height component in a dry-container specification, and the third the exponent in the cubic-metre unit. Removing the combined quantity is justified by the [declared totals rule](../../src/document_ocr/labeling_agents/r35_validation_gold.py#L1378). A coincident number elsewhere is insufficient. Product counts in narrative and endpoints of carton numbering ranges were similarly separated from explicit package totals. The 36 simpler false alarms contained counts in a separate package column or an explicit one-unit declaration beside the goods.

The [projection](../../scripts/r38_baseline/native_projection.py#L194) and [selection](../../scripts/r38_baseline/native_select.py#L49) now bind the decision to its reviewed observation. I replayed the `all6` intermediate pool independently. Among 1,544 entries, the 202 reviewed omissions, 23 retained combined totals and 30 retained single-kind totals still in that pool agreed with the decisions. There were 2,933 equipment links, 2,731 quantified. All 3,075 seal codes occurred on their pages. A broad independent search around the quantity and unit positions left eight apparent misses. Inspection confirmed printed ordinary wooden-box counts on all eight. These are checks on selected properties, with no claim that every ownership question or unrelated label is settled.

### Marks and seals in the donor pool

* A naive first-occurrence check found apparent mark order anomalies when a location recurred in route and marks. Matching successive occurrences over complete OCR removed those false alarms. **Family 15** remained inverted on all 17 of its `s5` children, including 14 in `all6`. The suspect short token was above the actual goods block and detached from it. Subsequent visual inspection by the donor reviewer traced the token to a watermark. The issue is the source binding, so reordering alone would preserve the bad label.
* On `all6`, **family 22 accounts for 2,609 of 3,660 marks entries**, around 71.3% of all marks, across only 34 of 1,544 records. Each has 76–78 lines even on shipments with two coils or two bulk units. Literal support can coexist with severe over-representation of a single inherited stencil. Check the actual training sample and its token distribution separately from reserve counts.
* The 82 apparent issuer omissions on `s5` came from a brand beginning with the word “seal” after a carrier caption, or an explicit no-seal placeholder. Ten codes absent as literal contiguous region strings in `s5` were outside the inspected `all6` pool. The cross-page seal cases retained in the earlier pool were single-unit bills. The extension tests avoid interpreting a brand name or placeholder as an issuer. A second occurrence of a code does not necessarily mean a second seal.

## Reproducibility and limits

The private review directory holds `panel.py`, `review.py`, `decide.py`, `replay.py`, `reverse.py`, `postfreeze.py`, `physical.py`, `pdiff.py`, `comparison.py`, `detail.py`, `gates.py`, `probes.py`, and the donor review scripts beginning with `p`. Run from the repository root with the training interpreter and the repository, `src` and `scripts` on the Python path. Review regeneration is scoped to the pinned OCR and the particular reviewed manifest. It is not a general annotation program. The semantic replay took 1.84 seconds with 52,664 KiB peak resident memory on one observed CPU run. This measures a finite verification pass, excluding inspection time.

| Artifact | SHA-256 |
|---|---|
| Initial independent partial reference | `6d506e778b3c014a785e327b7f87d330448d9622487784e8ecc02fa68fa3f54f` |
| Adjudicated semantic reference | `17cc13d9c7f3e1568b56e50176fcb814c3d407091ff295189e6ab2831322b012` |
| Physical reference | `b97bd75c641817d58dfba0e2d78a67526273ff1157e2e57159e1db34de520f86` |
| Reader snapshot | `0c24f60ebbe1502b6c3d64adefb4f66356a644a36e9220089b50c80767e7982c` |
| Direct release checked | `eecc7521efb77678dd6b2f9cf8671a5bb4132bd872bb46bcc415d8ad78cd0450` |
| Placement decisions | `dd818db43bbb160c6037740f46de587ba2470cf4a49981f6674992f198de0c6a` |
| Initial synthetic pool `all4` | `8d1f899503ff5cf99b2f7eeb2c4b89e28dd3efb8ae725048765fc61f4f885128` |
| Intermediate synthetic pool `all6` | `24da773cabed6dad0c03959c8f1a0eff14d713cc82b82d17d3f50dbd94f52be6` |
| Early OCR gate | `6c26c0600f07b4fac28054fe3effe2ae85d947284ffe726797489ef476445bb4` |
| Later OCR gate tested | `5b995b125e1fce61256368bec816f4ebf12fc04f007118cb5415326ffe617172` |

These are snapshot results. Later selection and revisions can change the donor counts, gate behavior or document mix. None of the checks measures downstream extractor performance.
