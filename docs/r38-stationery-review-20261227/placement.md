# V8.3 physical rendering and the Arm 2+ blank audit

**The stroke repair produced a large improvement. Two checks still block an unconditional claim about blank forms.** The blank layer changes with the entered cargo. Some rendered glyphs cross a rule despite passing the geometric and scaling checks.

## Reproduction and limits

I audited the [150-document screen](../../artifacts/flow_v8/layer1c_cert_150_v5/build_summary.json), including its rejects. The original bulk PNG directories were absent from this checkout. I used the team's replay of the archived 150-profile bank and the original 990001 schedule. All 150 blank covers matched the five stored per-document optical measurements exactly. All 12 retained blank images and 29 distinct retained filled covers matched decoded pixels exactly. This supports replay fidelity. Individual pixels on the remaining original images cannot be verified from aggregate measurements.

The test covers the 150-bank screen, before expansion to 500. It measures physical behavior and gives no estimate of KIE F1. The earlier real reference is the [1,658 compiled covers](../../artifacts/flow_v8/dataset_r38_v8_3/manifest.json) measured on their original checked rasters, distinct from KIE validation.

## Printed rules

I used the [project ruling detector](../../scripts/r38_v2/page_review.py#L144) on the 200 dpi cover blanks and the same detector following the project's deskew on the actual scanned or digital filled covers. The classifier checks the spread of repeated junctions and the summed length of long strokes. It can miss faint or fragmented lines. It is a second diagnostic beyond the published median line counts.

| Requested style | N | Median horizontal / vertical count | Median horizontal / vertical length | Median junctions | Classified full / horizontal / inconclusive |
|---|---:|---:|---:|---:|---:|
| Full | 110 | 19 / 12 | 13.13 / 3.15 | 51.5 | 110 / 0 / 0 |
| Horizontal | 34 | 16.5 / 4 | 10.09 / 0.67 | 7 | 6 / 24 / 4 |
| Borderless overlay | 6 | 2 / 0 | 1.79 / 0 | 0 | 0 / 0 / 6 |

Counts and lengths here describe blank pages. The filled population had identical classification totals per style. Lengths are cumulative page widths and page heights. The six horizontal requests that meet the full-grid criterion are ordinals 24, 84, 127, 128, 139 and 146. All have 19 qualifying junctions. The last three are admitted. A strong local table can cause such a result, so these are review cases.

The earlier V8.3 screen had 35/40 admitted horizontal requests with a full grid. Here it is **3/19**, with 15 horizontal and one inconclusive. The populations differ. The evidence is directional because the samples are unpaired. Certified real horizontal training and validation covers had median lengths 6.79/0.26 and 7.48/0.28 with 3 and 5 junctions. The broader 305 training covers passing the optical horizontal test alone had 10.11/0.68 with 14 junctions. The measured gap depends materially on the reference. The [border resolver](../../src/document_ocr/synthesis/flow_v8/physical_form.py#L1106) now draws two cargo-header hairlines in the borderless style. This explains the two detected lines and the difference from a strictly unruled sheet.

## The blank is constructed after entry

I replayed the 123 cases with a first cargo description containing at least three words. Every original blank and filled document specification matched exactly before intervention. I shortened that description to its first two words and changed its supplied display lines consistently if present. I retained the same packet, seed, stationery, other facts and available rider blueprints. All cover rectangles remained identical. This artificial demand change tests the layout mechanism only.

| Change to the blank cover | Cases of 123 |
|---|---:|
| Any rule or static text change | 59 |
| Rules changed | 52 |
| Static lines changed in content or placement | 35 |
| Printed static strings changed | 28 |

These outcomes overlap. Even restricting to the 119 cases with identical page counts, 55 blanks changed. Of 86 originally admitted, 39 changed. Ordinal 1 changed both rules and printed strings without changing page count. [Clerk](../../src/document_ocr/synthesis/flow_v8/clerk.py#L6371) measures unused cargo space after entry, fits clauses and clips rule segments. [Both views](../../src/document_ocr/synthesis/flow_v8/clerk.py#L6647) take the resulting rules. Therefore Plane A isolates visibility of entered text while retaining a content-dependent layout. This does not establish leakage of actual values.

For a fixed form, freeze all caption strings, spans, rules and reserved areas before entry and replay two compatible shipments against that exact form. A deliberate dynamic overlay can be retained as a separate output with its own attribution. Report which mechanism each metric covers.

## Ink contacts beyond the geometric gate

Across all 350 replayed sheets, I found zero collinear duplicate rule spans among 7,163 rules using coordinate tolerance 0.00001 and positive overlap above 0.0001. The reported two of 7,194 blank cover lines below 70% horizontal scaling reproduce. All those lines had explicit scale values.

I rendered rules, static text and entered text separately through the [actual PDF writer](../../src/document_ocr/synthesis/vector_pdf/renderer.py#L230) and PDFium at 200 dpi. I counted common pixels darker than grayscale 145 in both layers. No entered glyph ink intersected static text ink. A separate proximity grouping test with 1,211 text layers across 350 pages found no inter-group glyph intersections. This is a finite-resolution check. Seven sheets had rule ink at an outermost pixel and none had text there. I found no evidence of gross page clipping on this test.

There were 16 page alerts for rule versus static text and 18 for rule versus entry. Some are tiny contacts. I retested flagged layers at 400 dpi and isolated individual lines. **24 lines across 21 pages, including 17 admitted documents, both touched a rule and exceeded the validator's horizontal bounds by more than one point.** Fifteen were static. All 24 used Helvetica or Helvetica Bold. The largest measured excess was 16.11 points on cover 67. Cover 35 had two such lines. [Cover 4](../../artifacts/flow_v8/layer1c_cert_150_v5/gallery/fv8_990001_00004_p0_scan.png) had a static freight clause extending 6.60 points beyond the predicted bound. No isolated offending line contained the old continuation marker.

The [width helper](../../src/document_ocr/synthesis/vector_pdf/_font_widths.py#L265) assigns 0.52 em to many lowercase glyphs and scales Helvetica widths by 1.08 for bold. The writer and [ink validator](../../src/document_ocr/synthesis/vector_pdf/schema.py#L135) both use this estimate. In isolated 48-character PDF runs, PDFium's measured advances for Helvetica a, d, e, g, n, o and u were each 0.556 em. Bold d, g, n, o and u measured 0.611 versus the estimate 0.5616. Errors accumulate on long clauses. A diagnostic 5% horizontal contraction on the implicated individual lines removed all 24 contacts. It is an inappropriate global rule for already tight captions.

Use complete encoding-specific advances and ink extents for each font, validate against the production PDF rasterizer, reflow lines that exceed the measured area and test rule intersections independently of box overlap. Include the above ordinals, long lowercase runs, narrow headings, rotated lines and both digital and degraded outputs. Recheck pagination and retained facts after fitting changes. The contacts establish a physical defect. Their effect on OCR and learning remains unmeasured.

### Width calibration control

I also measured glyph-specific PDFium advances using runs of 32 repeated characters between two identical anchors. For each of the 24 affected lines I multiplied its original horizontal scale by the ratio of estimated total advance to measured total advance, then rerendered that single line and rechecked the same unchanged rule layer at 400 dpi. The ratios ranged from 0.9637 to 0.9770. **All 24 isolated contacts cleared**, including 22 left-aligned lines and two centered ones. One adjusted scale went below 70%. This supports replacing the width approximation and rewrapping where needed. It is an in-sample diagnostic with the old position calculation still in the renderer. It does not certify a corrected document.
