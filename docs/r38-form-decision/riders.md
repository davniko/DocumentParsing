# Which continuation forms actually work?

28 December 2026 · [Aggregate measurements](riders.json) · [Earlier secondary-page audit](../r38-layer1-qualification/secondary.md) · [Table handoff audit](../r38-blank-form-audit/tables.md)

> **Version update.** [The later integration replay](replication.md#new-rider-path-is-connected) supersedes the wiring and exception status. This appendix preserves the earlier controlled comparison.

**Separate the decision to continue the same printed table from the decision to create a different schedule.** In 175 real training pairs with complete, readable cargo functions, 174 continued the same column order. In the latest 83 generated riders, 24 did. An unrelated generated front would give about 22 by chance. The current model can already supply physically usable boxes for this correction. I rebound the front columns on all 75 recent riders with an existing heading band. All 336 resulting titles passed ink checks and PDF readback. Eight headerless forms require a separate decision.

There is a second problem in the other active path. Clerk v2 now keeps legal sheets. Its own continuation surface bypasses these Layer 1 riders. On a controlled empty-rider test, 20 of 100 forms failed horizontal ink validation. Restoring proper column attribution and using the existing multiline heading printer resolved every failure in that test. There is no basis yet for a claim that connecting the paths will close a particular OCR or KIE metric gap.

## Scope and binding

* I joined all 3,361 retained Stage C pages to the [page decision ledger](../../scripts/compile_flow_v8_stage_c.py#L243), indexed proposals and original native OCR. I checked output row, effective role, split and isolation groups, PDF and page address, raster and record digest, and proposal binding. I replayed the pair bindings and exact reference spans wherever present. I compared static lines separately from all other lines and excluded mixed, entered and unresolved lines from the static surface. Role presence uses the [same precedence as the Stage C shape check](../../scripts/compile_flow_v8_stage_c.py#L149). An ungranted proposal with an explicit role objection or adverse instance cannot prove presence.
* Training has 1,476 riders across 1,082 PDF IDs and 112 isolation components, with 1,217 riders in one component. Validation has 59 riders across 48 IDs and 24 components. Link only within PDF ID, preserving logical order. In 175 training and 12 validation cases the rider's first page was outside the retained front set. They remain useful for single-page measurements. The paired comparisons have 1,301 training and 47 validation links. Adjacent-rider comparisons use successive retained riders in the same PDF, skipping intervening terms. No front–rider or rider–rider pair had an identical raster digest or identical normalized whole-page OCR digest. This does not exclude near-duplicates.
* Synthetic comparisons use the [reproduced 100-case Layer 1c v5 panel](../r38-blank-form-audit/wiring.md) and 150 qualification requests in each of Release, Depth and Local. I used the final packet blueprints and **blank** vector pages, checked roles in page order, and separated planned from additional riders by original page ID. The 83 recent rider pages include 43 planned continuations, 29 extra continuations and 11 hybrids. The other three arms share requests. This is a retrospective measurement of blank surfaces from the combined process. It carries previous selection and pagination effects. No shipment entry scoring, new paid calls, training, production changes or OCR runs occurred.

## The cover and rider have lost their relationship

In the real data, require independently corroborated heading groups, replay the grouped OCR and match the compiler's recovered count and [semantic order](../../src/document_ocr/synthesis/flow_v8/table_semantics.py#L90). For synthetic columns read delivered functions and identify printed titles by horizontally contained vector lines, separating spanning text. The order comparison includes virtual plans. The title comparison requires actual words in each column. Normalize case and remove punctuation and spaces. A row is one front–rider pair.

| Population | Same cargo count | Same function order | Entire normalized title tuple identical |
|---|---:|---:|---:|
| Real training | 192/199 | 174/175 | 137/198 |
| Training, same subtype from pair reader with shared reference and confirmed continuation | 147/151 | 137/137 | 111/151 |
| Training continuation | 23/27 | 16/16 | 12/27 |
| Training hybrid | 169/172 | 158/159 | 125/171 |
| Real validation | 3/4 | 1/1 | 3/4 |
| Recent Layer 1 | 26/83 | 24/83 | 23/75 |
| Release | 38/120 | 36/120 | 35/114 |
| Depth | 41/129 | 36/129 | 33/122 |
| Local | 40/126 | 36/126 | 32/117 |

This evidence is selective. Only 175/1,301 training pairs supply both orders and 162/175 belong to one connected component. I ran three sensitivity tests.

1. For each rider take the average agreement with **other** linked fronts in the same comparison subset and same rider subtype, excluding the query shipment group or synthetic request. Fronts are weighted by eligible links. Sum these probabilities to get expected matches. Real training has 174 observed vs 109.55 expected. Even restricting alternatives to the same isolation component, 165 eligible pairs give 165 matches vs 113.71. The recent synthetic panel has 24 vs 21.99. Limiting it to printed bands gives 23/75 vs 22.44. Depth has 36 vs 34.00. These are descriptive controls, with no assumption that the pairs are independent.
2. Excluding the largest training component gives 12/13 matching orders across 11 components vs 5.67 expected and 15/21 matching counts. Matching the sampler's sparse, no-grid, named-canvas request leaves 17/17 orders vs 8.11 expected, with 15 in one component. Looser positive first-reader column counts agree on 550/604 training pairs and 12/18 validation pairs. Outside the dominant component they agree on 91/118 training pairs. The missing or unconfirmed tables prevent estimating a universal reuse percentage.
3. Repeated riders also deserve an explicit policy. Among 394 successive real training rider pairs, counts matched on 38/38 and orders on 34/34, all from one component. Only 29/394 pairs shared the full supported role inventory. The recent arm matched orders on 1/8 such pairs. Retaining column functions can coexist with different surrounding roles, geometry or headings. In training only 15/917 comparable front–rider cargo canvases had all four normalized coordinates within two percentage points. Simply copying the whole front would miss this change.

[Packet construction](../../src/document_ocr/synthesis/flow_v8/packets.py#L1022) draws each secondary separately with its own seed. The [secondary sampler](../../src/document_ocr/synthesis/flow_v8/packets.py#L850) receives role and style, forces sparse density and no freight grid, and requires a cargo canvas. It receives no front table signature. The [table-order prior](../../src/document_ocr/synthesis/flow_v8/table_semantics.py#L201) is fitted on fronts. It can suggest an order for a geometry but cannot know whether an individual rider should repeat its front's table. Form style is tied much more tightly than table identity. All 83 recent riders share their front's style versus 805/1,301 training and 23/47 validation. Source style labels include reader proposals.

### Frozen-frame experiment

For each delivered synthetic rider with one compatible cargo header I mapped the front's ordered cuts and first inset affinely into the rider's original horizontal owner span. I retained the original rider band, frame, font, first line's nominal size and other page contents. I used the **synthetic** front's actual column-only titles. I replaced interior header rules within that band, passed its clipping span and the transformed plan to the [existing table printer](../../src/document_ocr/synthesis/flow_v8/renderer.py#L1888), and required each title to survive. I checked horizontal ink against each new track, validated page geometry, rendered the temporary sheet and read each column's bounded text back through PDFium. Comparison used normalized alphanumerics. Temporary sheets were discarded.

| Arm | Passing / with header | Of these, changed column count | Titles verified | No compatible header |
|---|---:|---:|---:|---:|
| Recent | 75/75 | 51 | 336 | 8 |
| Release | 114/114 | 77 | 503 | 6 |
| Depth | 122/122 | 84 | 550 | 7 |
| Local | 117/117 | 81 | 544 | 9 |

The recent synthetic cases show why the relationship should be explicit. Indices below start at zero.

* Case 002 has six cover columns including tare. Its first continuation drops tare and uses five. The six-column version also fits that rider.
* Case 071 is a sea waybill. Its cover and rider at index 2 use the same five functions. The second rider at index 4 adds tare. Both accept the cover order in the physical test. A declaration of a different schedule could justify a change.
* Case 013 has a six-track continuation plan without a cargo header band. Case 039 has a matching five-column hybrid, but its six slots are page, title, vessel/voyage, B/L identifier, header and canvas. It supplies neither the defined party nor route group.

The measurement establishes heading feasibility. Body tracks, virtual dividers, payload capacity, family semantics, typography preferences and OCR survival require separate validation. A production solution must bind one table contract to the heading, body, dividers and downstream consumer **before** any writing. For an intentionally headerless continuation, declare inherited tracks explicitly. If a distinct schedule is requested, use a separate design. This experiment provides no justification for overwriting every secondary layout.

## Which page functions need better labels?

For a retained structure I required three party roles together or both ports and a vessel or voyage role. This deliberately misses lighter continuation bars. Of 815 training hybrids, 428 have that structure, 413 have some assigned static text in all indicated roles and 406 have the structure plus supported body. Among the 399 with an agreeing pair reader, same shipment, continuation relationship and exact shared reference, 361 have retained structure. Only 2/57 training hybrids matching the active request do. In validation the figures are 12/27 overall and 0/7 matched. Recent, Release, Depth and Local produced respectively 0/11, 0/21, 0/21 and 0/21 retained hybrids. This replicates the [prior selection finding](../r38-layer1-qualification/secondary.md). Connecting these forms to another writer would still leave this hybrid capability unproven.

There are genuine ambiguities in the source view.

* 323 training riders lack a supported body. Of these 175 have a canvas or schedule band in the first proposal. Recover the actual body independently where the objection concerns a role boundary. Keep geometry and disputed functions separately masked.
* The pair reader calls 79 training riders legal sheets, including 24 without a supported body. All 79 still have a verified shared reference, 36 have strong monetary heading evidence and 15 contain numbered legal columns. A repeated reference can link a page without deciding what it is. The [resolver](../../scripts/compile_flow_v8_stage_c.py#L188) deliberately retains many prior non-cover roles when evidence cannot justify a change. These conflicts warrant review of mixed legal and financial stationery before any subtype changes.
* The current cargo vocabulary [has dedicated equipment functions](../../src/document_ocr/synthesis/flow_v8/table_semantics.py#L114). No parsed C rider cargo order and no generated rider in these arms contains both a separate container identifier and seal column. This measures a gap in the captured **cargo** order. Separate container tracks can exist elsewhere in the source.

### Checking the companion manifest recommendation

I reviewed the local companion report `layer2_step1_audit_and_bl_mechanics_report.md` §§4–5 and 9 and its `scratch/probe_real_bl_mechanics.py` (SHA-256 prefix `b5efc2fb`). Its 43/560 secondary estimate uses a keyword search after a legal-page screen in an older 600-bill population. The expression includes references to lists, attached schedules and container details anywhere on a page. Its continuation rule also accepts a long page. These are useful discovery screens. They cannot establish a calibrated manifest frequency or a six-column specification.

I replayed that keyword expression over C rider OCR and compared it with a separate heading test within individual proposed regions. The latter requires **three distinct grouped headings** for a container/equipment identifier, seal and a technical quantity, weight or type. I used normalized English stems, including common container abbreviations. A stricter variant requires a type/size cue as well. A further control requires at least three reader-proposed container columns. These are exploratory witnesses. Missing grouped headings or OCR errors cause false negatives. Combined headings, substrings and poor proposal boundaries can yield false positives. Neither is gold.

| Rider witness | Train, 1,476 | Validation, 59 |
|---|---:|---:|
| Keyword anywhere | 83 | 11 |
| Keyword in assigned static text | 65 | 9 |
| Three distinct groups | 82 | 8 |
| Both keyword and distinct groups | 1 | 1 |
| Distinct groups including a type/size cue | 19 | 8 |
| Above plus at least three proposed container columns | 13 | 7 |

Those last 13 training pages span six components. The seven validation pages span six. No strict witness also supplied the tested VGM cue. This is insufficient to set a fixed 12% generation probability or assume a VGM field. Review the union, with special attention to actual column owners and header extent. Keep explicit schedule, inline equipment list, combined heading and mere cross-reference separate. C supplies candidates for each investigation. No raw shipment labels were compared.

## Existing v2 surface and an isolated fix test

The [current caller](../../scripts/clerk_v2_stage23_certify.py#L518) now passes terms and the [adapter](../../src/document_ocr/synthesis/flow_v8/clerk_v2/synthetic_adapter.py#L497) exposes them with duplex policy. This supersedes the older finding for terms. It still supplies no Layer 1 rider pages to the [continuation constructor](../../src/document_ocr/synthesis/flow_v8/clerk_v2/executor.py#L417). That function declares a literal B/L title and B/L number prompt and places each derived cover heading on a single line in a fixed band. The [line builder](../../src/document_ocr/synthesis/flow_v8/clerk_v2/executor.py#L140) has a 74% scale floor. [Default page validation](../../src/document_ocr/synthesis/vector_pdf/schema.py#L209) does not check horizontal ink. The executor checks the page at that default.

For each of 100 recent fronts I called this constructor with the case's seeded font, empty cargo queue, no optional repeated values or signatures and a nominal second page. This is a forced static demand test, independent of which bills needed riders. It includes 22 sea waybills. All 22 receive the B/L title in this test. Document identity should select the heading and reference prompt. The constructor itself has no document-type parameter.

| Intervention, same 100 fronts | Wrong column text / 438 | Sheets crossing a cargo track | Horizontal geometry failures |
|---|---:|---:|---:|
| Current adapter and line builder | 21 | 22 | 20 |
| Attribute text only from lines fully within each front column | 0 | 22 | 20 |
| Also replace the heading bar text with the existing multiline table printer | 0 | 0 | 0 |

I used the same band (.124–.152 of page height), margin clip (.045–.955), cover column boundaries, bold family and nominal 6.6 pt type. The printer controls inset, wrap and size. All 438 titles survived normalized bounded PDF readback. Geometry failure and crossing counts use different boundaries and tolerances. Among the 75 fronts whose v5 archive had a rider, 17 failed horizontal geometry under the v2 control and zero with the revised print probe. For example, case 071 with the selected Helvetica family fails both column identity and ink under the current path. It still fails ink after correcting attribution. The multiline print test passes both checks. This does not measure frequency in actual v2 outputs. The experiment isolates two independent failure modes, attribution of spanning text and physical heading fit. It does not show that either issue causes a particular classifier score.

## Qualification decision

Require a page relationship and function before choosing a rider. For a declared same-table continuation, compare ordered roles, inherited units, visible and virtual cuts, full title attribution, and bounded header and body evidence across the packet. For an independent schedule require independently supervised tracks. For a retained hybrid require the requested relationship and named slots. Hold unresolved back/schedule mixtures out of function-specific loss until independently resolved. Run held-family checks separately on each case. The controls support trying the existing layout boxes and printer first. They leave the transfer benefit of retraining and any whole-document metric improvement open.

Private scripts are in `~/.local/share/documentparsing/checkpoints/r38-form-decision/riders`. Replay `source.py`, `manifest.py`, `syn.py`, `v2.py`, `transfer.py`, `tab.py`, `condition.py`, then `extra.py`. The current adapter, executor and caller at measurement have SHA-256 prefixes `87b24094`, `289327b3`, `fb6db673`. No source identities or original captions are published.
