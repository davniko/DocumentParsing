# Do table plans survive profile selection, typesetting and filling?

The new header binding is a substantial improvement. Complete freight ledgers still disappear in the clerk. Three independent things can go wrong even with a valid topology and a fully populated stationery profile. The clerk can choose a different cell than the planner, a value can disappear in typesetting, and a valid sum can use the wrong physical quantity. Each happened in this replay.

## Scope and method

I used the 150 generated cases behind `layer1c_cert_150_v5`, seed base 990001 and stride 17, with the archived pilot bank hash checked. Case numbers below are zero-based synthetic indices. The accepted subset comprises the 104 IDs in `flow_v8_r35_train.jsonl`. I inspected the reconstructed packet, assigned profile, blank and filled cover vector lines and original OCR. I also checked the 500 certified profiles as text. Those profiles have a different denominator from the assignments in this pilot.

For each planned table I matched blank vector lines by region ID and horizontal midpoint inside each column. I separated the 9.5 pt top strip on tall cover headers, joined wrapped lines with spaces and compared case-sensitive text to the assigned wording. For banner OCR I searched the corresponding blank page after joining regions, uppercasing and retaining alphanumerics. For ledger rows I subtracted blank lines, grouped the remaining grid entries by vertical origin and assigned each to a column by midpoint. These are cover results. They do not measure rider header quality or the downstream effect on F1.

## Cargo and freight headings

| Check | 150 attempts | 104 accepted |
|---|---:|---:|
| One cargo header per cover | 150 | 104 |
| Both horizontal endpoints within 0.005 page widths of cargo body | 145 | 103 |
| Cargo titles with exact assigned wording | 547/626 | 387/442 |
| Additional cargo titles with assigned wording plus unit suffix | 76 | 54 |
| Missing planned cargo titles | 3 | 1 |
| Freight titles with exact assigned wording | 428/435 | 297/299 |
| Compact freight title substitutions | 1 | 1 |
| Freight titles lacking profile entry, supplied by plan | 3 | 0 |
| Missing planned freight titles | 3 | 1 |

The [previous heading failure](../r38-flow-lock-20261226/policy.md) involved the loss of entire headers. All 150 produced at least one title here. Alignment within 0.005 occurred on 118/122 Mode A and 27/28 Mode B covers. This independent sample differs from the Steps 1–3 panel. The remaining alignment errors vary in importance. On accepted 33 the header was wider and all titles survived. On excluded 94 the header occupied the rightmost 0.503 of a 0.949-wide cargo area. The [70% condition](../../src/document_ocr/synthesis/flow_v8/clerk.py#L5370) checks how much of the **header** lies over the body. It passed even though the marks and packages columns had no corresponding header space.

The [renderer](../../src/document_ocr/synthesis/flow_v8/renderer.py#L1893) skips cells with less than 10 pt usable width and can skip a second failed fit after attempting the compact title. Accepted 20 lost HM. Accepted 28 successfully shortened CURRENCY to CURR. Accepted 131 lost the description heading. Excluded 69 lost both code and description. The claim that a title cannot silently disappear is too broad. Require per-column receipts for the requested function, printed wording, unit and reason for omission.

The [new freight plans](../../src/document_ocr/synthesis/flow_v8/physical_form.py#L963) allow RATE in second or third position on six-column grids. The earlier real-data comparison also found fourth. The seven-column plan still fixes it fourth. Only one seven-column grid occurred here, case 69, and none survived acceptance. Additional role orders should be tested against measured column widths and actual printed cells.

## Banners and units

All 28 tall banners survived blank OCR, including all 18 accepted. Every one came from the [four built-in phrases](../../src/document_ocr/synthesis/flow_v8/clerk.py#L5378). The 500 profiles have 300 nonempty middle clauses longer than the 78-character banner limit and 200 absent. The pilot bank has 90 long and 60 absent. With reuse, 98 actual assignments had clauses, including 70 accepted. I found all 98 long clauses in filled documents and zero in blank documents after normalization. The [description path](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4197) consumes that text as entered cargo. This confirms improved delivery of wording while exposing a separate allocation problem. Give short static section captions and long preprinted declarations distinct roles. Measure blank coverage and cargo capacity independently.

The [unit guard](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4562) prevents duplicate tags but a combined title containing **either** dimension suppresses **both** additions. Ten profiles include CBM in the combined title. In excluded 85 the printed header was “Gross Weight & Measurement (CBM)” above bare pairs 24.612 and 48.35, 24.358 and 48.86, then 48.97 and 97.21. The first number of each pair is in metric tonnes. Replaying only that title as “GROSS WEIGHT & MEASUREMENT” produced “GROSS WEIGHT & MEASUREMENT (MT/CBM)” with the identical six values. The [bare-number permission](../../src/document_ocr/synthesis/flow_v8/clerk.py#L6233) needs the unit that actually survived for each dimension. This example establishes a mechanism. It does not show contamination in the 104.

## Freight ownership, amounts and capacity

Of 83 requested grids, 79 appeared. All 67 no-grid requests stayed off. Three of the four losses were panel-only covers and one had a narrow untyped compartment. Only 118/150 final cover counts matched the requested [density bucket](../../src/document_ocr/synthesis/flow_v8/grammar.py#L128), including 85/104 accepted. This compares final region count with the request. The three logged sampling relaxations measure a different event.

Accepted 80 has a top panel and a larger compartment below. The [planner](../../src/document_ocr/synthesis/flow_v8/trainer.py#L1174) excluded the panel and planned columns from 0.059 to 0.442 on the lower region. The [clerk](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4932) instead selected the first freight region spanning 0.021 to 0.531. One of five rows printed. In a separate in-memory order probe, interchanging these two records without moving their boxes restored all five amounts, including 2,008.00 total. Some descriptions remained missing. Ordering is diagnostic. Bind the selected owner ID once and retain it throughout.

I reconstructed the [ledger](../../src/document_ocr/synthesis/flow_v8/clerk.py#L2313) from target, document seed and page-freight substream for the three possible cover salts 0, 555 and 777. I selected the sequence matching the visible cells. All 79 matched without a contrary value. In the single tie, case 138, both matching sequences had identical projected text and counts and the recorded preview mode selected 777. Counts below include only nonempty values mapped to planned columns. Payment conventions can intentionally produce empty cells.

| Check | 79 grids | 54 accepted grids |
|---|---:|---:|
| Every mapped cell survived | 44 | 31 |
| At least one trailing row absent | 30 | 18 |
| At least one cell missing within a printed row | 7 | 5 |
| Both failure types | 2 | 0 |
| Printed rows / intended rows | 392/461 | 269/316 |
| Printed cells / intended cells | 1,640/1,916 | 1,138/1,323 |
| Cells lost with trailing rows | 247 | 166 |
| Individual cells lost within printed rows | 29 | 19 |
| Expected total rows that reached the page | 42/71 | 31/48 |

The [height break and single-line fit test](../../src/document_ocr/synthesis/flow_v8/clerk.py#L5534) explain both patterns. All 19 individual losses on accepted forms were descriptions. Sixteen left an amount without its intended explanation, including three total labels. I inspected the filled raster crops of 0 and 131. Case 0 shows one description followed by six rows with empty descriptions including a 2,623.00 total. The archived OCR also has those numbers. Case 131 shows five unlabeled amounts including 17,638.00 and lacks even the description heading. A shorter intentional tariff excerpt could be legitimate. These losses occurred after a complete ledger was requested.

The [non-container branch](../../src/document_ocr/synthesis/flow_v8/clerk.py#L2352) sets quantity to one even for CBM and MT. Accepted 35 declares 19.1 cubic metres and prints a CBM rate and extension both 1,770.00. Accepted 48 declares 11.99 cubic metres and prints 979.00 twice. Accepted 39 declares 12,430 kg and prints 3,087.00 per MT extended at 3,087.00. I checked the freight lines against archived OCR. The arithmetic assertion checks the chosen multiplier, without establishing that it describes the shipment. Use explicit chargeable units, conversions and any minimum billable quantity, or choose an appropriate flat basis.

The practical acceptance test is to reconcile the chosen disclosure, owner, printed header, body cells and final OCR. Allocate enough height for the chosen rows before committing the ledger. Test complete rows, a deliberate documented subset and a panel independently. Numerically correct internal rows and conservation of the extraction target alone allow every accepted failure described here.
