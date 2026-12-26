# R34 real-bill pool and a 200-bill feasibility draw

[Decision and proposed comparison](../r38-realism-and-r34v2-baseline-2026-12-26.md) · [Private replay and scope](replay.md)

**A 200-bill panel is feasible under shipment isolation with known forms allowed.** The cleaned source selection supplies 393 of the historical 600, spanning 390 shipment components. Its conservative development lane contains 106 bills from 105 shipment components. A 200-bill draw entirely from that lane requires a larger source population. These are counts of source and annotation candidates. None of the selection flags certifies complete R35 extraction targets.

## Reconstructing the population

I joined `data/curated/mpci-bl-r34-paddle-spatial-v1/real-train.jsonl` by source document ID to `artifacts/r37-structure-20261220/sources.json`, including its protected panels. I resolved staged aliases to originals through `data/corpora/paddle-bl-swb-untapped-v4-clipped5/selection-v4.json`. All 600 distinct original hashes agree with the direct-exposure set in `data/corpora/r38-flow-v7-20261223/splits/sources.jsonl`. Of these, 490 map through the generator archive and 110 through the historical pilot control. All 600 PDF files at the paths in the R37 local manifest matched their SHA-256. All 600 evidence JSON paths in the R34 rows matched their recorded SHA-256. These receipts include intermediate staged reviews and privacy proposals. Their presence does not establish a final annotation decision.

I then joined the R37 rebuild's `selection/decisions.jsonl` with R38's source, bill and page dispositions. This reconciles the 600 directly.

| Disposition | Distinct original files |
|---|---:|
| Historical training, whole-bill candidate, development | 106 |
| Historical training, whole-bill candidate, known form | 287 |
| Historical training, local evidence only | 20 |
| Historical training, excluded starts | 7 |
| Historical validation, 49 whole-bill and 6 local | 55 |
| Historical pilot controls | 110 |
| Held controls | 13 |
| Hard control | 1 |
| Maritime exclusion outside selected starts | 1 |
| Total | 600 |

The historical pilot overlaps 60 current Val sources but those 60 are separate from its 110 R34-training originals. There are zero direct R34 real-training source IDs in current Val-60, Ext-89 or Gate-2. I kept all pilot controls out of the dry draw. I also preserved historical generator validation despite prior R34 exposure. A null R37 group key must never be treated as one shared group. The draw uses the complete R38 shipment component key.

## What can be reused

The 393 selected bills include 393 faces, 282 continuation sheets and 94 legal occurrences. All 763 primary OCR records verified against their recorded byte-range hash, source ID, physical page, role and raster hash. All 763 contain text. Six repeated legal pages are sequence-only. Each selected occurrence matched the original page pixel hash in the local reference inventory.

For 377 bills, the selected occurrence order starts at physical page zero, continues consecutively within one original and has the same length as the PDF and the historical extractor row. Six of these have a shorter old generator archive sequence. The currently selected packet governs. For the other 16, nine changed from four historical pages to two selected pages, three from two to one, one from four to one, two from three to two and one from three to one. One of the three-to-two cases starts at index one. Use the corrected physical occurrence list and recheck facts in context before using those 16. The length criterion applies only to this dry comparison. All 16 remain available for review.

**Never pair original OCR with old anonymized targets.** Among the selected 393, only one of 391 normalized historical bill numbers occurred anywhere in the matching original OCR. None of the 374 equipment-bearing targets had even one historical equipment ID present. This is consistent with the earlier anonymization. I uppercased and stripped non-ASCII-alphanumeric characters on both sides. Retain the historical OCR and its own labels together for a same-input comparison. For an original-source rebuild, generate and verify labels against those original observations, applying any anonymization to both input and answer before final verification. Keep original identifiers private. The old 393 contain no populated `transport.carrierName` or `goodsItemDetails[0].marksAndNumbers`. Absence in the historical projection is not a negative label for the expanded schema.

## Split and duplication checks

I compared selected originals against all protected, held, hard and historical validation source groups. No selected bill shares an R38 `split_group_id` with those controls. Against both current real evaluation panels there are also zero matches on source or document ID, full joined OCR digest, normalized page-text digest, nonempty normalized target bill number or equipment ID. All 307 physical evaluation pages are represented in the reference inventory. No selected page has the same decoded pixel hash. Searching original selected OCR for current evaluation target equipment or bill identifiers of eight or more normalized characters found zero matches. Identifier checks are supplementary because masking and OCR can obscure shared identifiers.

The broader `isolation_group_id` includes historical form and proximity links. It connects 276 of the 393 selected files to at least one Val or Ext original. The 393 span only 108 broad components, with 253 in one component. These conservative safeguards can join many distinct template families. Report the two annotation lanes separately and avoid claims of transfer to wholly unseen forms. The separate historical ledger and exposure fields for template, shipment donor and distractor parents must also be checked when drawing synthetic descendants.

## Dry draw and reproducibility

I kept 377 packets with consecutive matching page counts and deferred the two with no historical bill-number key from this draw only. The 375 remaining originals span 372 shipment groups. Within each group I used the original with smallest SHA-256 of the UTF-8 string `r34-r35-anchor-v1|` followed by its lowercase original SHA-256. I allocated 200 places by largest remainders proportional to the 372 representatives in each joint page-count × equipment-count bin. Equipment bins were 0, 1, 2–4 and 5+. Ties went to ascending page count then equipment bin. I took the smallest hashes in each bin. No predictions or evaluation scores informed selection.

| Check | Dry draw |
|---|---:|
| Distinct sources and shipment components | 200 each |
| Development / known form | 54 / 146 |
| One / two / three / four pages | 57 / 95 / 45 / 3 |
| Zero / one / two to four / at least five units | 10 / 123 / 44 / 23 |
| Cover / rider / legal occurrences | 200 / 143 / 51 |
| Bills with rider / legal / both | 124 / 44 / 25 |
| Historical booking / delivery agent / service mode populated | 102 / 81 / 176 |
| Distinct conservative components | 62 |
| Files in the largest component | 127 |
| Files connected to Val or Ext by conservative grouping | 139 |

The 394 occurrences include 391 primary OCR observations and three repeated legal occurrences. Two duplicate pixel pairs within the draw are legal sheets. No repeated face or rider pixels were found. Preserve valid sequence positions without counting repeats as new evidence. The 200-source private draw manifest SHA-256 is `cb38f4455ee395c1c7551b5a02dde2382efdaf5ed89c1e97cf75283cd7c1eceb`. This was a dry draw only. No corpus, product split or approval flag was changed.
