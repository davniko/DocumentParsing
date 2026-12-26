# A private reference check for the 12-bill anchor pilot

**Use 603 indexed leaves for a conservative comparison of retained facts.** They include 562 leaves on shared schema paths and 41 transformed leaves. Nine of the 562 are mandatory nulls for fully specified notify parties. A comparison limited to non-null values has **594** candidates. These are counts of reference labels available for comparison. No extraction accuracy, false-positive rate or corpus-wide quality estimate follows from these counts.

## Scope and independence

The frozen pilot contains 12 bills in 10 isolation groups, 20 archived pages and 1,756 OCR regions. Selection deliberately includes difficult cases. I worked from the prior anonymized Paddle regions, positions and historical targets, independently of any new extraction outputs. I reviewed the native text and positions of all 12 against those candidates, assigned source region references for every projected leaf, checked the cited fragments offline, and reviewed the changed policy. This is a targeted AI audit of an existing projection. It uses no original image and has no independent human certification.

All 12 records round-trip the historical task validator. I applied the previously audited package crosswalk and seal wrapper, retaining the old shipment fields, and verified equality of every projection with the active `bill_of_lading_extraction_r35_reduced_direct` canonical target. The unchanged historical projection has 625 leaves including nine nulls. Of those, 584 have shared paths, 28 are wrapped seal numbers, 12 are package families, and one is an explicitly supported packaging material. The deterministic R35 gate flags one bill with a handling error, nine with warnings alone, and two without findings. The alert list alone misses important policy decisions.

| Projected group | Historical projection | Retain for comparison | Excluded or held |
|---|---:|---:|---:|
| Parties including references | 169 | 162 | 7 |
| Goods including placements | 140 | 133 | 7 |
| Equipment including seals | 116 | 116 | 0 |
| Route | 65 | 62 | 3 |
| Vessel, voyage and IMO | 25 | 23 | 2 |
| Service mode | 23 | 21 | 2 |
| Issue place | 16 | 15 | 1 |
| Freight | 15 | 15 | 0 |
| Bill number, booking, negotiability, original count and dates | 56 | 56 | 0 |
| **Total** | **625** | **603** | **22** |

The 603 retained leaves include 301 literal matches after joining selected fragments, four address caption or punctuation joins, five permitted separator normalizations, 65 numeric matches to local evidence, 65 country decisions, nine required nulls and 154 dates or semantic classifications. The last group relies on reading the actual context, including shared size/type headings and the operational R35 equipment mappings. A region citation can contain several facts. These coarse references support audit and comparison, with no claim of character-offset certification. Citing a region only identifies where to inspect the proposed field.

## Why 22 are held out

**Three policy conflicts** are sufficiently clear to exclude from the score. A loading country appears only in other roles, including the place of issue. In a separate bill a discharge country is attached to the destination agent, while the actual port field gives only the city. Both would require transferring a country across role boundaries. The same second bill labels an ETA notification obligation as physical handling, explicitly excluded by §17.5. A different bill's on-deck statement is a genuine stowage instruction and stays.

**Nineteen more leaves** are excluded for sensitivity. These questions require separate decisions and some projections may be defensible.

| Ambiguity | Leaves | Reason to adjudicate |
|---|---:|---|
| Commodity wording used as origin | 1 | No distinct explicit declaration in the goods evidence |
| Delivery address ending | 1 | Locality is repeated alongside the phone line |
| Gross value and unit | 2 | Damaged unit token reads KOS. The gross numeral is visible, the kg interpretation is uncertain |
| Loading country spelling | 1 | A diacritic in the field defeats the pinned country mapping, even though a different role prints a recognizable country |
| Voyage form | 1 | A leading letter appears on one occurrence and disappears on the rider |
| Load mode and vessel IMO | 2 | Damaged captions. The vessel number has a valid check digit, which alone cannot prove role |
| Issue country | 1 | Printed in the issuing agent's corporate name |
| Product description | 1 | Includes inline package count and per-unit mass alongside commodity text |
| Load mode in additional clauses | 1 | A standalone FCL clause requires scope adjudication |
| Gross value and unit on two pages | 2 | Both kg and equivalent metric tonnes are directly printed. The legacy answer chooses tonnes |
| Agent name, address and four phone numbers | 6 | A generic rider agent-address heading leaves delivery ownership unresolved under §7 |

The country check was applied to the cited location or owner. For example, the pinned registry recognizes the printed forms EG, EGIPTO, UAE and KOREA. An unreliable OCR spelling on one route remained unresolved. A registry match elsewhere on a bill cannot establish this role.

## Omissions and positive controls

* **An omitted package level is visible in the rider.** Alongside the primary carton count it explicitly prints a second pallet count with separate pallet weight and gross totals including and excluding pallets. The historical answer keeps the cartons alone. Test the added pallet level against the printed declaration and R35 nested-package rule. The labeled overall gross with pallets remains directly supported. Never combine quantities of cartons and pallets or change a container's allocation merely to make a sum agree.
* **One three-container bill provides only a pallet total.** The three links are supported and none has a printed row quantity. Another two-container bill prints both row quantities without a declared aggregate package count. The legacy omission of that aggregate is correct even when arithmetic would be easy.
* **A four-container bill changes order between the tare inventory and allocation schedule.** Compare links by equipment key, then audit source ordering separately. A nine-container bill supplies the last row on a later attached list, after a page devoted to other declarations. Omitting that page loses real supervision.
* **Role collisions can be correct.** One waybill explicitly repeats a number under booking and B/L headings. Another uses the same text for a seal and the bill identifier, supported independently by the container row. A value-based deduplicator would incorrectly remove one occurrence.
* **Repeated company details and explicit reference are different.** Nine fully supplied notify entries require a null marker. Three are explicit consignee references. A damaged notify heading fused into a possible company name leaves that name unresolved. The address and contacts are usable without reconstructing the name from the consignee.
* **A numeric zero remains meaningful.** The pilot includes explicit zero original counts and a zero-temperature carrying setpoint. Preserve both. Conversely a printed seal with no usable equipment ID cannot create a container by itself.
* **The historical projection has no new title, carrier, typed registration, marks or sealing-party labels.** Search these branches separately across the full document. A newly supplied delivery identifier, mark, genuine nested package or other supported omission must never count as a false positive merely because the projection lacks it.

## How to compare and replay

Compute recovery of the retained reference leaves after aligning semantically corresponding records. Preserve each equipment key and compare seal and quantity as children of that key. Compare contact arrays within the correct party. Preserve per-occurrence multiplicity and assess exact ordering separately. Require explicit null for a full notify entry. Report failed and malformed responses against the same denominator. Use the complete 625 only to report sensitivity to the unreviewed historical convention. Review unmatched predictions against the actual OCR for precision. The 603-leaf mask is a comparison device, unsuitable for creating sparse direct training targets.

Relevant sources are `BILL_OF_LADING_LABELING_REFERENCE_V2.md` §§1–7, 9–10 and 17, `src/document_ocr/labeling_agents/r35_validation_gold.py` lines 525–1143 and 1205–1459, and `src/document_ocr/label_schemas/bill_of_lading_r35.py` lines 176–297, 299–538 and 806–859. Inherited definitions are in `bill_of_lading_r33.py` lines 333–478 and `bill_of_lading_r34.py` lines 56–102.

From repository root, use the local training Python environment with `src` on the import path and bytecode writes disabled. The private scripts load the earlier `r38-realism-and-r34v2-20261226/fields` conversion and `r38-donor-refresh-20261226/root/pilot12.jsonl`. Run `project.py` first and `review.py` second. The first creates `projected.jsonl` in the same private directory. The second uses the manual references in `evidence.py` to write `evidence.jsonl` and `exclude.jsonl`. To verify a case locally, `read.py` accepts zero-based row indices and prints sensitive text and geometry for review. Keep all raw outputs private. The case-specific region map and exclusion list apply only to this pilot. They must never become labeling rules or prompt examples.

| Artifact | SHA-256 |
|---|---|
| Pilot input | `f253145ea400a805fab2fe3deea5cd78b1e8c321fd797b5db28e00d1c78d0b2e` |
| Unmodified historical projection | `500b0e3666772f6629bbccc0ea67f483fa5984c2e3569b949a11e7c538b736fa` |
