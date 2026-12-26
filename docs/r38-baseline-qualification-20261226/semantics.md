# Independent review of cargo relationships in the 12-bill qualification panel

The strongest test in this panel is **which number belongs to which container**. One bill changes the order of its equipment between the tare list and the allocation schedule. Another moves a final equipment row onto the second attachment. A third has a single declared pallet total covering three containers with no individual counts. A reader can recover every number and still get each of those relationships wrong.

## What was reviewed

I read the final anonymized Paddle regions and their coordinates in the historical R34 real training file. I joined on the revised, ordered 12-bill manifest. The review used no original PDF, previous target, generated template, external service or candidate reader response. The selection itself used historical attributes to cover difficult cases. It cannot estimate their frequency in the bank. This is one independent AI review, with explicit deferrals. It is not human certification.

The authority for meaning was [the labeling reference](../../BILL_OF_LADING_LABELING_REFERENCE_V2.md) §§1–3, 9–10 and 17.1–17.5. For the present direct task, [the real-label prompt](../../src/document_ocr/labeling_agents/r35_validation_gold.py#L1365) specifies one consolidated goods item, separate levels and direct printed totals only. [PlacementV7](../../src/document_ocr/label_schemas/bill_of_lading_v7.py#L519) permits a shared membership without a count. I used the [R35 direct schema](../../src/document_ocr/label_schemas/bill_of_lading_r35.py#L340) to check equipment, seals, packages, placements and goods relationships, including the ISO check digit. This scope leaves other fields outside the comparison.

In particular, I retained placement membership under an explicit shared declaration when individual counts were absent. This follows the active placement definition and prompt. The earlier §10 discussion of a separate allocation representation could otherwise be read as requiring complete quantities. I kept printed lines of a mark in source order per the current prompt. Score a different split of the same words separately from missing or extra text.

## What this panel can test

The private reference covers 20 pages and 1,756 OCR regions. It includes evidence for all 148 positive scalar paths in scope. This is a count of label leaves, including a repeated equipment foreign key. It is not a count of independent decisions.

| Comparison | Positive reference | Negative or unresolved reference |
|---|---:|---|
| Equipment and owned seals | 28 identifiers and 28 seals across 11 bills | One bill has no eligible equipment identifier |
| Named issuer of a specific seal | No undisputed positive | 22 unattributed, 6 requiring a scope decision |
| Goods-to-equipment membership | 28 links | One bill without a link |
| Per-equipment package quantity | 25 counts | Three linked units with no individual quantity |
| Package rows | 13 families, 12 counts | One family-only row |
| Package material | One explicit construction material | 12 rows without a supported material |
| Qualifiers and fallback nouns | No positives | All 13 omit both |
| Marks | Five bills, 12 OCR lines including one explicit no-marks entry | Six clear absences, one unresolved |
| Physical handling | One bill | Eleven clear absences |

The package families are generic packages (4), pallets (3), bags (2), cartons (2), boxes (1) and crates (1). There is no positive evidence here about a reader’s ability to recover a qualifier, unfamiliar package noun, multiple seals on one unit or a directly attributed issuer. Add separate controls before claiming those capabilities. One handling positive gives only a single test of sensitivity.

## Decisions and hard negatives

The ordinal is zero-based in the private manifest. No shipment strings or document IDs are reproduced.

| Ordinal | Decisive observation | Expected treatment |
|---:|---|---|
| 0 | Separate marks entry below two equipment rows, repeated package total and later registration declarations | Retain the distinct mark and the two individually counted placements. Count the aggregate once. |
| 1 | Equipment, seal and package quantity share a row. Hazard information follows. | Link the quantity to that unit. Hazard information alone does not establish a handling instruction. |
| 2 | Affirmative deck stowage appears among cost and service clauses. The equipment ID contains presentation separators. | Preserve the physical declaration under §17.5, exclude neighboring fees, strip only presentation punctuation from the ID and check it. A commodity description starting with a lot expression does not establish another package level. |
| 3 | Shared package statement, three equipment and seal entries and two lines of a buyer stencil | Retain all three memberships with no counts. Keep both mark lines. Do not copy part or invoice references from the description. |
| 4 | An inline equipment row repeats the package count and supplies a punctuated seal. Only the carrying temperature is given. | Preserve seal punctuation and placement. Omit handling. |
| 5 | Eight equipment rows on the cover and a ninth on the second attachment. Several codes touch service text without a space. | Match the recurring row structure, include the final distinct row and preserve explicit no-marks wording. Do not interpret discharge terms as handling. |
| 6 | Equipment and type codes appear together, then a later quantity schedule repeats the equipment identifiers. | Join by the repeated keys. The marks area contains equipment information only. Review issuer scope separately. |
| 7 | The last two units reverse order between inventory and the detailed schedule. The detailed schedule wraps each quantity below its owner. | Use the exact repeated identifier. Distinguish an ordering difference from swapped associations. A separate stencil survives. |
| 8 | The rider gives two printed packaging levels and separates weights with and without the supporting level. | Retain both counts. The explicit package total and row identify the carton count for placement. Neither the pallet weight nor the carrying temperature is an instruction. |
| 9 | Two printed placement counts with a common family and no printed aggregate package count. A seal also occurs as the waybill reference. The mixed column contains further row-specific references. | Emit the family without inventing a total. Preserve each placement. The explicit seal caption supports its role despite the duplicate string. Investigate potential anonymization aliasing before release. Defer marks and issuer scope. Permissive legal deck language is distinct from ordinal 2. |
| 10 | A single equipment count and a seal-like number appear without a usable printed equipment identifier. | Keep the goods package statement. Omit the unrepresentable equipment, seal and placement. Advisory and cost wording does not qualify as handling. |
| 11 | Two equipment rows and package allocations. A named buyer, destination and contract block are printed in the marks area. | Keep the actual mark lines, preserving their source order. The material modifying the package supplies the construction axis. A different material in the buyer name does not. Review issuer scope. |

### Two unresolved policy questions

* The six seals on ordinals 6, 9 and 11 lack a directly attached issuer. General shipper sealing language occurs in a cargo clause, a later legal declaration and an attachment respectively. The [real verification helper](../../scripts/run_pillar1_validation_batch.py#L1578) looks for selected attribution cues. The [synthetic control](../../scripts/r37_seal_evidence.py#L95) separately recognizes some affirmative shared claims. Neither resolves these exact contexts by itself. Decide whether an explicit, unconditional declaration covers the listed seals and distinguish that case from a loading disclaimer or a statement about who declared a number. Retain all six owned seal numbers independently. Null placeholders on the six issuer paths are excluded from scoring.
* On ordinal 9, references in a shared marks and equipment column could be administrative identifiers or actual package stencils. Mere location under this combined heading is insufficient. The marks list is held. A difference on that path is a review item and should stay out of automatic scoring.

## Blind comparison and reproducibility

The private file `reference.jsonl` was frozen before reviewing candidate results. Its SHA-256 is `ec98cecf79df7b3529ff3bc9c1be8a82864a67d4d65aee513cc47ff70ee4c673`. Each record has an ordinal, the R35 subsets, explicit held paths and reasons, a decision note, and the supporting spans and contexts. Spans use zero-based page and native region ordinals plus half-open character offsets in the exact OCR region. The privately retained snippets and boxes must stay out of public reporting.

Compare equipment and placements by exact equipment key, then compare seal identity and issuer within that owner. Check duplicates before reducing to maps. Match package rows by level and retain the quantity and axes jointly. Report missing and spurious rows. Treat optional null and omission as equivalent after validating the declared schema. Exclude only the explicitly held paths. Report order and exact OCR line segmentation as separate diagnostics. A missing reader response remains a failed attempt even if one also reports accuracy on parsed responses.

From the repository root with the local training interpreter and `src` on the Python path, run `annotate.py` then `replay.py` from the private review directory. The former regenerates this small hand-reviewed reference from pinned historical data, reference, prompt and schema versions. It is not a general labeler. The latter verifies the frozen digest, field coverage, span positions, source text and boxes, value transformations, key membership and conditional reconciliation. It exercises every pair of unequal values on distinct equipment within each bill.

All **49 seal exchanges** and **15 unequal quantity exchanges** passed schema validation. Every exchange preserved the bill's multiset of values. The recorded path-specific evidence rejected all 64 changes. This demonstrates why to preserve the decided row assignment. It does not show that an automated reader can select the right evidence, that a reviewer could never misassign a span or that any of these injected errors occurred in the source files.
