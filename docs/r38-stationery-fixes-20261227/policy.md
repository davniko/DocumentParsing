# Table ownership, header evidence and complete freight delivery

The [earlier audit](../r38-stationery-review-20261227/policy.md) found that a clerk could preserve the extraction target while printing unexplained amounts, losing its own totals or quoting a weight under the wrong unit. This pass tests three separate contracts. A plan must identify the right compartment, a proposed disclosure must fit in full, and permission to omit a unit must follow the actual printed words.

## What changed

* The [decoder](../../src/document_ocr/synthesis/flow_v8/trainer.py#L1158), [renderer](../../src/document_ocr/synthesis/flow_v8/renderer.py#L331) and clerk use the same primary canvas and freight owner logic. A payment panel cannot own a monetary grid. An explicit table has priority. The physical branch also accepts an unclassified freight compartment with the previously specified minimum dimensions. The selected owner must match the plan span. The first page in the previous audit with this defect was synthetic case 80. The old clerk selected a short panel, printed just one row and left the intended area below unused. The new result in the matched replay has five complete rows in the intended compartment.
* The [header check](../../src/document_ocr/synthesis/flow_v8/renderer.py#L367) measures each track's actual intersection with the heading after padding. A cover with a half-width strip over only the right side of the table fails. A single detached rider heading can expand sideways over verified empty space directly above the body. The repair preserves height and neighboring boxes. It refuses to overwrite a competing region. Old riders 74 and 126 provided the measured examples. The legacy cover 94 has an incompatible header and fails explicitly.
* The [header renderer](../../src/document_ocr/synthesis/flow_v8/renderer.py#L1924) measures HM in its actual width and adjusts vertical padding against the single-line glyph floor. It reclaims a first-column entry indent before abbreviating a caption. In a separate new trial, rider 34 had about 79 points of inset in a 108-point first column. Both the full title and the compact version failed in the old allocation. The title now prints in the same column with no changes to any neighboring track. Missing required titles in the R35 path raise a fit error. The receipt contains the actual wording, including compact replacements.
* The [unit policy](../../src/document_ocr/synthesis/flow_v8/table_delivery.py#L39) treats weight and volume independently. A CBM annotation cannot grant permission to print a bare mass. A tonne declaration and a CBM-only combined caption now produce MT/CBM when bare values are requested. After wrapping or abbreviation the clerk [checks the final title](../../src/document_ocr/synthesis/flow_v8/clerk.py#L5871). A shipment declaration can set the default unit while a container in another unit stays explicitly labeled. Without a declaration the rows must agree before a bare default is permitted. A regression in the first patch suppressed the shipment unit in a mixed-unit seed. The corrected implementation passes the existing C7 regression for both headed and headerless forms. I removed the independent 30% draw that added redundant tags when the body already carried the unit. This changes subsequent core random draws on affected seeds. Comparisons therefore use the same input shipments and proposed packets, with wording and entry choices allowed to change.
* The [tariff](../../src/document_ocr/synthesis/flow_v8/table_delivery.py#L171) uses specific equipment labels only on agreement with declared size and type. Non-container shipments can use a flat amount or a measured basis present on every goods item. Mass converts to metric tonnes and volume to cubic metres before summation. The previous non-container draw had a fixed multiplier of one even on a measured basis. The new generator uses the sampled amount as a budget, forms the unit rate to cents, then calculates the extension from that **printed** rate and the exact quantity with half-up rounding. No seal charge is created without equipment. All values remain synthetic. No external tariff or actual price realism is asserted.
* The [layout reservation](../../src/document_ocr/synthesis/flow_v8/table_delivery.py#L310) preserves the outer box, function order and divider flags. It uses measured AFM advances at the legibility floor, recovers unnecessary inset and borrows only available slack from sibling columns when necessary. The fitted plan in the returned packet owns both headings and entries. It reserves both possible payment sides symmetrically. If the settlement is third-party, payable elsewhere or missing, the blank retains its reservation and no prices are entered. A two-sided reservation cannot be printed as a real ledger. Repeated cover layout attempts share the freight stream.
* The [vertical allocator](../../src/document_ocr/synthesis/flow_v8/table_delivery.py#L376) budgets the complete charge list and total before rendering. If full detail cannot fit above the typography floor, it lists the charges that fit and combines the remaining extensions into one explicitly named per-bill amount. Two rows can carry an all-in charge plus total. One row can carry the total only. An impossible minimum fails explicitly. This preserves the complete billed amount while reducing detail on short grids. Totals have no rate, basis or stray slash. The [entry compositor](../../src/document_ocr/synthesis/flow_v8/table_delivery.py#L422) measures each charge as a single line, floors the PDF font size to hundredths and computes horizontal scaling at writer precision. A regression test covers the exact 4.60 pt boundary where floating multiplication by 100 can otherwise yield 459.99999999999994.
* The R35 clerk stores per-page evidence in [table_delivery](../../src/document_ocr/synthesis/flow_v8/clerk.py#L6809). This includes printed headings, units permitted for bare cells, the selected freight region, whether the proposal was adjusted, the intended and printed charge codes, disclosure mode and count of entered freight cells.

## Matched check against the active 500-profile bank

I replayed 150 saved proposals at seed base 990001, stride 17, using their assigned profiles from the 500-entry bank. The old implementation reconstructed 150/150 saved filled vector documents exactly. The new test retained the original proposals, random seeds, profiles, source shipment data and recorded overflow rider proposals. The table changes were isolated from the other clerk revisions, with the shared PDF precision changes present. This specific replay predates the form-level optional unit preferences measured separately below. Legacy 94 is the one intentional rejection, so 149/149 admissible cases retained exact fact conservation. All 79 freight grids occur in that common population. The original 150-profile investigation had a different bank and is a separate comparison.

| Measured outcome | Before | Revised |
|---|---:|---:|
| Printed freight headings | 432/435 | 435/435 |
| Planned monetary totals reaching the grid | 43/71 | 71/71 |
| Entered amounts without the intended charge description | 20 | 0 |
| Individual cells dropped within printed rows | 29 | 0 |
| Tail rows accidentally lost | 68 | 0 |
| Payment grids fully itemized under the new capacity policy | — | 66/71 |
| Payment grids deliberately grouped with an exact total | — | 5/71 |
| Unallocated grids kept blank by design | — | 8/79 |

I independently grouped the actual filled vector lines by owner, row origin and column midpoint after subtracting their blank controls. All 1,727 emitted cells covered 410 rows. Twelve of the 422 priced source rows were consolidated by the grouping policy. Each printed row had a description and each printed total matched both the sum of its visible charges and the source ledger. Of 79 plans, 26 needed an inset or width change. All 1,219 planned cargo headings were present across 275 cover and rider grids. Thirty-two pages allowed at least one bare dimension. The header receipt and the matching dimension agreed in each case.

On seven priced non-container examples no seal charge survived. Case 39 now uses 12.43 MT at 248.35, billed at 3,086.99 after cent rounding. Case 48 uses 11.99 CBM at 126.86, billed at 1,521.05. Case 35 now selects a lump sum and no longer labels that amount as a rate per cubic metre.

One counterfactual check showed why testing only actual shipments was insufficient. An intermediate allocator changed three width plans when switching prepaid to collect on the same form. Withholding the declaration changed eight width plans and four header heights. After symmetric reservation all 79 plans and all 79 header heights remained identical under each change. The two comparisons hold the shipment, seed and proposed form constant. This does not imply the same geometry fits arbitrary new cargo or an arbitrary different tariff.

## Form-level optional units

On forms with units in the body, redundant header units are optional. The release uses a stable local draw keyed to the stationery profile. The joint distribution was estimated on a subset of 349 historical training covers. In the actual 500-profile release bank, 416 profiles preferred no extra tags, 66 preferred both, 13 selected mass alone and 5 selected volume alone. These counts describe the preferences before conditioning on title availability, compatible authored tags, shipment disclosures and physical fit. I replayed the profiles in reverse order and checked that global random state was unchanged. All 192 combinations of four mass states, three volume states, four preferences, required or optional headers, and combined or separate headings returned the expected permitted dimensions. The mass and volume state counts each include an undisclosed case.

## Tests and cost

The [dedicated test file](../../tests/test_flow_v8_table_delivery.py) covers ownership, eligibility, rider expansion, unit conflicts, compact labels, widths and indents, line counts, grouping, exact monetary arithmetic, two-sided reservations, unsupported charges and PDF rounding. The selected suite passed 29 tests, including the existing physical contract and Stage 3 measurement cases. Reproduce from the project root using the training environment.

```bash
python -m pytest -q tests/test_flow_v8_table_delivery.py tests/synthesis/test_flow_v8_stage3.py tests/test_flow_v8_physical_contract_and_hygiene.py -k 'delivery or freight or bare_under_hdr or six_column or dual_caption'
```

I timed five repeated single-process CPU replays of the 149 common bills, measuring only clerk calls with geometry validation enabled and recorded extra riders. Median elapsed time changed from 2.928 to 1.547 seconds per panel. Peak process RSS including dependencies changed from 589,092 to 592,396 KiB. This comparison includes the accompanying shared PDF precision work. It excludes loading, Flow sampling, rendering and OCR. It is not a forecast of end-to-end throughput.

## Integrated release check

The separate release run used seed base 1743001, the 500-entry bank with hash prefix `6e7beacf237e`, and the revised unit preferences. Its 149 generated bills had 358 rasterized pages. These measurements cover the complete generated population before the downstream KIE acceptance filter.

* All 1,253 cargo title functions in 278 grids and all 396 freight title functions in 71 grids were present in their vector cells. I compared the receipts to actual blank text lines, grouping by header owner and horizontal column intersection.
* Fifteen freight plans changed width or inset. All 71 plans, including reserved header heights, were invariant when I reran the settlement switch and withholding controls.
* Sixty-eight priced grids reconciled exactly. There were 67 itemized ledgers, one grouped ledger and three unpriced grids left blank. The 418 priced source rows became 416 visible rows. Their 1,784 visible cells all stayed within the allowed advance after accounting for the writer's precision.
* For every row showing both a rate and its basis, I reassembled the printed amount from the visible rate and the shipment facts, separately from the tariff generator. All 314 agreed after cent rounding. These included 12 tonne-based and 7 volume-based extensions. Conversions were by declared units, including 0.00045359237 tonnes per pound and 0.028316846592 cubic metres per cubic foot. Seven priced covers lacked containers. None showed a seal fee.

### What survived the OCR pass

I checked the stored PP-OCRv6 regions before target alignment or filtering. The monetary check replays the source ledger with its own code revision. For the old arm I tried the three recorded redraw offsets (0, 555, 777) and selected the ledger with the most printed extensions. No tied choice implied a different total. The revised ledger uses offset 0. I required the exact amount, including punctuation, in one OCR region centered in the correct payment column, plus the total caption normalized to letters and digits inside the grid at the same row. The row tolerance was 70% of the maximum visible entry height with an eight-pixel height floor.

* On the original 67 priced cases I found 40 exact monetary totals, 38 with the caption. On the same 67 case indices I found 67 complete pairs after the changes. All 38 existing successes remained, 29 cases gained a complete pair. An additional billed grid on case 117 brought this to 68/68 for the revised population.
* I also assigned OCR fragments inside each revised grid to the nearest visible row in the same column, within that line's height tolerance, then compared space-stripped strings in horizontal order. All 1,784 visible entries matched, including punctuation and case. This uses known physical boundaries and checks visibility. It does not assess whether an extractor can reconstruct the grid without that knowledge.

The cargo heading measurement is stricter about reading order. I assigned OCR regions to columns by centroid and checked whether each alphanumeric heading appeared in the resulting native OCR order. For failures I separately checked whether every constituent printed line survived somewhere within that same header strip, even when OCR joined neighboring cells.

| Check before the KIE filter | Earlier arm | Integrated release |
|---|---:|---:|
| Planned titles found on the physical form | 1,278/1,290 | 1,253/1,253 |
| Titles readable in the intended column by centroid and order | 1,276/1,290 | 1,240/1,253 |
| Titles with all words still present in the strip | 1,278/1,290 | 1,253/1,253 |

The changed number of grids reflects changes elsewhere in document generation, including riders. Among 1,242 shared bill-index, page-index and column-function combinations, the strict column test improved on 12 and worsened on 11. One failed both. The old arm had twelve absent vector titles on four pages. The new arm preserves all titles, with more instances of OCR joining neighbors. All 22 pages authorizing bare observations retained their required mass unit in the intended column, and all 18 also authorizing bare volume retained its unit there too.

The thirteen revised locality misses came from nine pages, listed by synthetic case and page, both zero-based. Each retained its text in the strip. OCR sometimes merged a single fragment into the neighboring caption and sometimes broke the expected order by inserting another caption between two lines of one title.

| Case and page | Affected caption functions |
|---|---|
| 20 p1, 33 p2, 139 p1 | Package heading |
| 65 p2 | Gross weight |
| 86 p1 | Combined weight and measurement |
| 117 p1 | Seal number, package, description and gross weight |
| 129 p1, 129 p2 | Marks and container |
| 149 p0 | Marks and container, package |

These comparisons distinguish a discarded label from a segmentation change that leaves the words readable. They do not determine the downstream KIE impact of such changes.

### Repeated release panel at the historical seed

I also replayed the integrated build on 150 proposals starting at 990001. Layout retries were active, unlike the earlier isolated test with fixed packets. All 150 generated. The 326 pages included 1,148/1,148 physical cargo headings on 258 grids and 440/440 physical freight headings on 80 grids. All 80 passed the symmetric settlement checks. The 72 priced grids had 67 itemized ledgers and five grouped ledgers. Eight grids remained empty by design. All 72 totals matched both the visible charges and the source. I verified the advance of each of the 1,745 entered freight cells at writer precision and independently recalculated the 303 visible rate and basis pairs, including 10 tonne and three volume extensions. These are vector measurements.
