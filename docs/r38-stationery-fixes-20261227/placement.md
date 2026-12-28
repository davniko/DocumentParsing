# V8.3 printed type, column clearance and optical checks

The [earlier audit](../r38-stationery-review-20261227/placement.md) found lines that were certified as fitting while their actual glyphs touched a rule. The correction changes how the writer measures text, fits it and leaves space around table entries. In the 150-document replay, all 350 sheets cleared the intersection test at both 200 and 400 dpi. A separate integrated screen caught one more failure mode at the end of a rider divider. A second paired replay verifies the correction to that case.

## Which measurements were wrong

The PDF uses six Standard-14 faces and WinAnsi encoding. The old estimator assigned many Helvetica lowercase letters 520 thousandths of an em. PDFium moved 556 for those letters, or 611 for several of their bold forms. On one case at 5.6 points, the line measured 569.60 points against 552.92 available. The **advance** beyond the line was 16.67 points. The earlier **dark ink** excess of 16.11 points is a different measurement. The last character's white space contributes to the advance.

I emitted a repeated character between two identical anchors, subtracted the anchor-only displacement and divided by 32 repetitions. PDFium reported integral thousandths of an em within 0.005 units. I also measured the vertical extent of each glyph relative to a known baseline. The table covers 95 printable ASCII characters and 123 other defined WinAnsi codes. The writer's existing punctuation substitutions apply before measurement. For instance, an em dash prints as a hyphen.

| Face | Old advance mismatches out of 218 | New mismatches |
|---|---:|---:|
| Helvetica | 160 | 0 |
| Helvetica Bold | 218 | 0 |
| Times Roman | 218 | 0 |
| Times Bold | 218 | 0 |
| Courier | 218 | 0 |
| Courier Bold | 218 | 0 |

An old mismatch can also be an overestimate. Courier used a conservative 605-unit width instead of 600. The old Times measurements included a guard factor. Eliminating these biases can free space in one field and require another to wrap. The [regression test](../../tests/test_flow_v8_font_metrics.py) checks all 1,308 face and glyph combinations in new PDFs, with an independent 16-repeat measurement and per-glyph vertical measurements. The zero-ink space checks include the normalized nonbreaking space. Runtime rendering itself remains independent of PDFium.

## Changes and why they work

* [The font tables](../../src/document_ocr/synthesis/vector_pdf/_font_widths.py) provide exact encoded advances and baseline-relative vertical extents for these six faces. Unsupported characters in line measurements raise an error instead of inheriting a generic width. The [writer](../../src/document_ocr/synthesis/vector_pdf/renderer.py) batches WinAnsi conversion once per line, then escapes literal delimiters. This preserves encoding errors and the punctuation contract.
* [Text placement](../../src/document_ocr/synthesis/vector_pdf/schema.py) now gives validation and the PDF writer the same origin, font size, horizontal scale and advance. This also fixes centering when a line is too wide for its box. The existing baseline stays in place if its ascent and descent fit. Otherwise the writer centers the actual ink height in the allocation without changing the font size. The validator uses the union of that transformed envelope and the allocated rectangle. A line allocation can be shorter than its true ink height. The independent physical tests remain necessary.
* [Text fitting](../../src/document_ocr/synthesis/vector_pdf/metrics.py) chooses a horizontal scale at the writer's actual tenth-percent precision, rounding toward the fitting side. [Clerk](../../src/document_ocr/synthesis/flow_v8/clerk.py) uses the printed two-decimal font size when computing the column, caption and signature fit. Checks on the bold first line preserve the legibility floor. The [freight writer](../../src/document_ocr/synthesis/flow_v8/table_delivery.py) also uses the helper after quantizing its chosen size. This last change belongs to the table workstream.
* A learned first-column inset of zero had overridden all left padding. Cargo rows now use at least the existing peer-column clearance of 2.4 points, retaining larger learned insets. The freight planning code applies the same principle using its own side padding. Neither sums two pads.
* The previous cargo divider extended 1.5 points beyond a column block. On a rider, the next full-width row can start just 1.5 points later. Only when a full-width row follows, the extension now leaves at least the existing one-point optical clearance. Adjacent columns can still share continuous dividers, and a final uninterrupted table can still extend to the bottom.

## Paired replay of the archived bank

The first comparison fixes the original seed 990001 schedule, the 150 packets, shipment targets, saved stationery and pre-change Clerk code except the changes under test. It includes the original rejects. The original targets, printed page counts and conservation checks all agree across all 150 replays. The replay uses stored rider proposals and the official V8.3 CPU callback when an extra proposal is needed. It retains the old freight and blank construction logic to isolate the type and spacing changes.

| Direct observation | Original | Corrected |
|---|---:|---:|
| Total sheets | 350 | 350 |
| Text lines | 27,052 | 27,081 |
| Rules | 7,163 | 7,174 |
| Horizontal advances beyond allocation by over 1 pt | 107 | 0 |
| Horizontal advances beyond allocation by over 0.1 pt | 148 | 0 |
| Rule and glyph contacts at 200 dpi, sheets / common dark pixels | 33 / 210 | 0 / 0 |
| Rule and glyph contacts at 400 dpi, sheets / common dark pixels | 42 / 899 | 0 / 0 |
| Static and entered text intersections at 200 dpi | 0 | 0 |
| Text at an outermost pixel at either resolution | 0 | 0 |
| Blank cover lines below 70% horizontal scale | 2 / 7,194 | 0 / 7,186 |
| All lines below 70% / below 65% | 15 / 0 | 14 / 0 |
| Font size in points, p5 / median / p95 | 5.02 / 6.91 / 11.13 | 5.02 / 6.91 / 11.13 |
| Horizontal scale, p5 / median | 78.2% / 100% | 78.1% / 100% |

I recomputed the old advances using the calibrated glyph measurements. The new excess count also remains zero at a tolerance of 0.00001 points. This measures the length of the advance compared with the assigned width. The origin and physical glyph extents are separate checks. Of the corrected lines, 13,113 had a nominal baseline that would push measured ink outside the line allocation. The median baseline displacement among these was 0.52 points, the 95th percentile 0.88 and maximum 2.37. The 14 remaining sub-70% lines were entered cargo. None crossed a rule. On these 350 sheets a proximity grouping test rendered 1,208 distinct text layers at 200 dpi and found zero inter-group dark-pixel intersections.

The change in line and rule counts matters. The pre-change Clerk could vary its blank rules and static text according to available cargo space. This replay deliberately retains that dependency for isolation. The separate integrated check below uses the new assembly code.

### Intermediate failures caught during development

An initial advance-only pass still had 26 left-wall contacts in the first 149 successful replays. All 26 line origins equaled the rule's x coordinate. The two remaining horizontal touches involved a bold brand descender and a Times comma. The bold lowercase g descended 216 units below baseline and the comma 140. This isolated a spacing problem that more precise widths alone could never solve. The initial local harness had assumed that every additional rider request could use a saved proposal. Ordinal 51 required invoking the normal generator, after which all 150 cases ran.

After fixing the insets and baselines there were still nine lines with over 0.1 point excess in the advance, up to 0.249 points, despite no physical intersection. Only comparing actual emitted font sizes and scales with their pre-serialization values isolated rounding in inline signatures and captions. This motivated the explicit fitting precision and the separate advance check.

## Integrated replay and an independent rider counterexample

The new seed 1743001 integrated screen produced 148 completed packets out of 150 attempts. One packet failed coherence and another failed cargo-header legibility. The following diagnostic covers the 148 completed packets. It does not award passes to missing packets.

At 200 dpi all 355 sheets cleared the contact check. At 400 dpi, zero-based ordinal 138 on the first rider had **three common dark pixels** at the top of entered line 25, in region R06. The leftmost divider ended at 0.16409174 of page height and the next line began at 0.16414060. The gap was just 0.0415 points. An exact replay of that document reproduced the same specification. Limiting the divider extension alone increased that gap to 1.0 point with all line objects and the target unchanged. The counts at 200 / 400 / 600 dpi were 0 / 3 / 0 before, then 0 / 0 / 0. This is a rasterization-sensitive touch. Its reproducibility at one resolution supports fixing the near-zero clearance.

I independently repeated the completed set from the first integrated snapshot, applying the precision corrections, the revised freight delivery module and the divider change. The 147 stored-proposal replays supplied 353 sheets. Ordinal 23 needed one further proposal from the official CPU rider callback. It retained its two sheets. All 148 retained target equality, page counts and conservation.

| Test on the 355 sheets | First integrated build | Paired correction |
|---|---:|---:|
| Text lines / rules | 29,632 / 7,201 | 29,634 / 7,209 |
| Advances outside allocation by over 0.00001 pt | 65 | 0 |
| Rule and glyph contacts at 200 / 400 dpi, common pixels | 0 / 3 | 0 / 0 |
| Static and entered ink intersections at either resolution | 0 | 0 |
| Collinear duplicate rule spans | 0 | 0 |
| Horizontal geometry validation failures | 0 | 0 |
| Text at an outermost pixel at either resolution | 0 | 0 |
| Scale below 70% / below 65% | 1 / 0 | 1 / 0 |

The single remaining low-scale line was a 69.4% service-contract caption on cover 104. Twenty-one of the 65 initial excesses came from fractional freight font sizes. Several changes to the freight module were incorporated in this paired case, so changes in its geometry alone cannot be attributed to rounding.

## Test method and performance

I rendered text and rules independently with pypdfium2 5.12.1 and PDFium 152.0.7947.0. A shared dark pixel requires both grayscale values below 145. I separately rendered static and entered glyphs, checked the outermost rows and columns, and looked for collinear positive-length rule intersections with coordinate tolerance 0.00001 and overlapping span above 0.0001 in normalized units. The test suite also has a deliberately crossing positive control. These are digital-page measurements. Faint antialiasing, subsequent scan degradation, OCR grouping, content correctness, realism and extraction transfer require other evidence.

The original CPU profile attributed 0.911 out of 1.295 profiled seconds to literal conversion, including 1,054,271 individual code-page encodes. The new batching pays for the added vertical measurements. Two alternating before/after runs on one CPU thread each gave these ranges of medians. Inputs to the first two timings were the same original 350 pages and 27,052 lines. The Clerk timing replayed the same first 50 packets, totaling 111 pages in both branches.

| Workload | Repeats per run | Before, CPU seconds | After, CPU seconds |
|---|---:|---:|---:|
| Measure all line widths | 9 | 0.0388–0.0453 | 0.0182–0.0195 |
| Build all validated vector page streams | 5 | 0.3786–0.4528 | 0.1772–0.1816 |
| Clerk and validate 50 packets | 3 | 0.7439–0.7522 | 0.5368–0.5515 |

Peak process RSS, including loaded fixtures and the model runtime, was 616,656–617,356 KiB before and 617,796–618,272 KiB after. These measurements cover the isolated type and clearance changes, excluding training, OCR, GPU sampling and further changes in the other workstreams.

The combined renderer, font, freight, Stage 0, physical hygiene and Stage 3 tests passed **98/98** in the working tree at the check. The four vector modules and the new test file passed Ruff, formatting and strict mypy with silent imported-module checking. The [new tests](../../tests/test_flow_v8_font_metrics.py) include PDFium displacement and baseline validation, unsupported inputs, escaping, required compression, impossible atomic fits, rotated and centered placement, tight descenders, table indentation and interrupted dividers. Intermediate frozen snapshots had Stage 3 evidence failures shared by the old and new metric paths. The combined result includes the other workstreams' evidence and test changes.

These results demonstrate the removal of specific layout and raster defects on two measured populations. They do not establish that arbitrary future forms are free of every crossing, or that a KIE model will improve.
