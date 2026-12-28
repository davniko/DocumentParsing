# Paired generation, actual PP-OCRv6 and encoder audit

## Design

These are two development panels of 150 requests each, seed bases 1743001 and 990001. The comparison uses the [repaired earlier code and measurements](../r38-stationery-fixes-2026-12-27.md) as the frozen entry control. Topology weights, multipage Flow weights, revised 500-edition bank, scenario seeds, document options, 85% nominal Mode A mix, 24 steps, retry policy and standard R35 writing path were held fixed. No paid linguistic enrichment. Every shared rendered request retained its intended target. Geometry and stationery are allowed to change. A change to a candidate in a batch can change later retry geometry and the choice of overflow page. A paired seed holds the request fixed. The resulting drawing may differ.

First I reproduced all 358 filled pages and 149 blank fronts of the first control with identical image hashes. The second control uses the archived 150 outputs and their 326 page readings. Reuse required the document ID, page index and exact image digest. The new packages ran the ordinary generator, rendering, degradation, native Paddle and Gate-0. During the run four simultaneous OCR workers and another GPU replay saturated memory. I stopped my overlapping workers, resumed from the verified image cache and used fewer workers. Every final page is accounted for. The reported generation timings exclude OCR and its restarts.

**Keep the iterations separate.** A1 refers to an intermediate packet and print experiment on the old compiled data. It had 149 rendered documents and an unprintable heading at request 129. The [port investigation](ports.md) corrected ten false first-cause holds there, 119 → 129. The first combined panel then used the Stage B artifact and the revised heading checks. Its 124 initial admissions became 126. The provisional second combined panel had 149 rendered documents and 124 admissions. The completed freight fit recovered index 141 and both of its pages. The final gate admitted it. On both panels a full regeneration preserved all 299 previously returned documents, blank covers, printed intent receipts, targets and 690 filled PNG hashes. Independent text and rule layers rendered with PDFium at 200 dpi yielded zero common pixels darker than 145/255 in either the 684 control or 692 new filled pages. This checks dark contact with drawn rules at one resolution. It does not exclude white-space problems, OCR fusion or all text-to-text defects.

## Selection before the Clerk

| Per original request | Earlier | A + B |
|---|---:|---:|
| Requested forms | 300 | 300 |
| Mode A / Mode B | 255 / 45 | 255 / 45 |
| Selected first geometry attempt | 202 | 217 |
| Total physical cover candidates | 464 | 424 |
| Returned covers | 299 | 300 |
| Requested freight grids actually delivered | 151 of the 157 requested on previously returned forms | 157/157 |
| Six cargo tracks delivered | 14 | 46 |
| Six tracks also passing OCR and evidence | 12 | 35 |
| Matched density | 226 | 225 |
| Added at least one overflow rider | 84 | 88 |
| Single-page bills before admission | 45 | 41 |
| Single-page bills passing admission | 43 | 37 |

[Counts, including by arm, density and first rejection](selection.json). Trace rows for the earlier panels do not include the inner decoder attempts. The original freight request is independently recoverable from the archived request records as described in the [packet audit](packets.md). The one previously rejected request required no freight grid. All final cover plans' ordered functions agree with their actually delivered title dictionaries and counts. Stored plans are before text fitting. The fitted plan may move cuts. The [table study](tables.md) separates training-derived orders from the eight authored cover orders and eleven authored rider orders.

The new Mode A traces contain 443 inner draws across 371 physical attempts. Mode B records 837 draws across 53 attempts, including 773 assembly failures without a complete proposal. Do not compare a failed band search and a full LM sample as equivalent computational work. First-draw grid and column fields are null when assembly never reached a complete proposal. The 26 selected payment rows above routing are from the narrow exception. The 46 six-column layouts cover multiple arrangements. Changing the checks and redrawing the later population means those 26 also cannot be equated to all 32 additional six-column layouts.

**The density misses localize closely.** In Mode A, 14/51 sparse, 146/153 medium and 21/51 dense requests matched versus 18, 145 and 23 earlier. All 67 non-medium failures returned medium. Of 255 requests, 185 matched on the first geometry attempt. Some failed physical checks. Only 198 ever had the desired density, 187 had a valid candidate with it and 181 selected one. Thus 57 never had the requested density in any placed candidate, 11 had only invalid examples of it and six had valid alternatives with soft warnings. The six involve cramped party boxes, a missing vessel slot or a displaced B/L field. The selected alternative always had zero warnings. Re-ranking alone can recover at most six. For Mode B, 44/45 matched versus 40/45 earlier. The [controlled band experiments](topo.md) explain the narrower Mode B benefit.

## Readability and the cost of the new conventions

I joined the first nonempty printed blank line per eligible ordinary cover region to the actual Paddle observations. Both sides retain only uppercase alphanumerics for the comparison. A region owns an OCR line when the midpoint of its box is inside the field. The stricter score requires an exact separate OCR region. A second allows the heading to be part of a larger region there. The second can count a fused header and entry as present. Neither substitutes for association checks.

| Panel and test | Earlier | A + B |
|---|---:|---:|
| First, blank, separate heading | 2,274/2,279 | 2,319/2,324 |
| First, filled, separate heading | 2,257/2,279 | 2,282/2,324 |
| Second, filled, separate heading | 2,281/2,304 | 2,245/2,282 |
| Both filled, separate, identical request, ID, role, rectangle and text | 1,355/1,370 | 1,341/1,370 |
| Both filled, allowing a larger region, same 1,370 | 1,367/1,370 | 1,368/1,370 |
| Both filled, route headings as separate regions | 1,409/1,437 | 1,379/1,425 |

The paired subset is selected by unchanged words and rectangular geometry. Matching the same rectangle does not keep ink position, neighboring contents or owner identity fixed in every respect. The first panel blank scores are near ceiling. The difference appears most clearly **after filling**. This points toward the interaction of heading alignment with entry indentation and line clearance. Do not simply shrink all headings. The [print controls](paper.md) show how that could undo coherent page sizing.

| Admission stage | Earlier | A + B |
|---|---:|---:|
| First panel | 130 | 126 |
| Second panel | 126 | 125 |
| Total from 300 | 256 | 251 |
| Mode A | 217/255 | 212/255 |
| Mode B | 39/45 | 39/45 |

There were 240 common passes, 11 gains and 16 losses. The exact two-sided paired sign test on 27 discordant requests gives p = .442. This is insufficient to establish a yield gain or equivalence. Of the 16 losses, five first failed an issue or on-board date check, two shipper email checks, two originals checks, two equipment checks and two discharge-port checks. The others involved party ownership, vessel and payment place. Only one used the new payment row and only two changed page count. A first-cause count identifies the failing check. It leaves the correctness of each document open.

On the final accepted files [the unchanged mutation harness](../../scripts/audit_flow_v8_evidence.py) detected all 1,985 valid changes through the independent original-intent comparison. The OCR evidence rule detected the intended error in 1,711. Three triggered a different reason. **271 survived the OCR-side checks alone** versus 262/2,018 before. The original-intent comparison catches label drift. It cannot certify which owner an extractor could infer in a difficult passage. Keep the two checks separate. [Challenge tallies by family](checks.json)

## Measuring the actual extractor inputs

I used the existing local tokenizer and spatial configuration, Paddle-native reading order and token alignment. No admitted or withheld record was truncated in this measurement. The reference consists of 149 real development bills. As in the previous study, take the normalized square roots of histograms over spatial tokens, with separate bins for the cover and subsequent pages. Position uses an 8 × 8 grid, dimensions use a 12 × 12 grid. Order combines two seven-way displacement bins with a boundary indicator and region-token roles. Shape joins the position and role of a token to one of six lexical categories. It is not a comparison of the actual words or encoder hidden states.

For each real reference compute its similarity to the third-nearest other real bill in the same representation. Require a synthetic neighbor to exceed that similarity. With h hits in n candidates and a random draw of 100 without replacement, the exact probability of coverage is `1 − choose(n−h,100)/choose(n,100)`. Average those probabilities. This normalizes sample size. It does not establish a universal realism threshold or an estimate of F1.

| Accepted population, expected coverage in percent | Geometry | Position | Dimensions | Order | Shape and position |
|---|---:|---:|---:|---:|---:|
| Cover · earlier | 45.73 | 44.25 | 48.96 | 53.93 | 27.79 |
| Cover · A + B | 46.98 | 42.08 | 50.18 | 59.23 | 27.88 |
| Full · earlier | 47.71 | 37.21 | 50.73 | 46.38 | 24.73 |
| Full · A + B | 45.79 | 36.57 | 50.53 | 42.32 | 23.53 |
| Full · updated donor baseline | 54.47 | 67.08 | 44.62 | 54.36 | 54.45 |
| Full · fixed historical real sample | 68.05 | 74.33 | 66.28 | 67.58 | 66.30 |

[Full matrices](ocr.json) include raw panels and common admissions. Each vector reads cover then full, in the five-column order above. The raw direction for order is the same. The second panel contributes much of the full order loss. The real and donor controls are reference scales with different populations.

### Which pages matter?

I paired the 240 common passes and re-encoded four combinations, substituting only the corresponding OCR pages for the same request. The hybrids are diagnostic inputs with no targets. They were never written as training examples. Both diagonal combinations reproduce the original feature vectors exactly.

| Front / later pages | Full geometry | Position | Dimensions | Order | Shape and position |
|---|---:|---:|---:|---:|---:|
| Earlier / earlier | 46.81 | 36.31 | 50.30 | 45.98 | 24.54 |
| Earlier / new | 45.31 | 35.78 | 50.54 | 42.10 | 22.56 |
| New / earlier | 47.53 | 38.89 | 49.52 | 44.55 | 25.32 |
| New / new | 46.03 | 36.93 | 51.01 | 42.83 | 23.90 |

New later pages reduce order coverage on both fronts, by 3.88 or 1.72 points. The front alone moves it by −1.43 or +0.73 depending on which later pages are present. These effects interact. Among the 226 requests with the same page count, cover order moves 53.21 → 59.72 and full order 44.80 → 43.21. Enforcing the same joint page-count and container-count histogram at common support gives 56.73 → 63.00 and 52.67 → 49.15. Fourteen page counts did change, but page count alone is insufficient to explain the discrepancy.

[Subgroups and sensitivity](cross.json) include 1,500 joint request resamples with seed 38. Keeping reference bills fixed, the central 95% resampled change spans −0.42 to +10.26 points on cover order and −6.29 to +1.08 on full order. This diagnostic is sensitive to which synthetic requests are present. It excludes reference and training variation. **Treat these as observed directions.** The controls point to later sheets, actual print and continuation behavior for further isolation. They do not prove the cause is the Flow weights or the Clerk. The separate [adapter audit](tables.md) has its own directly reproduced defect.
