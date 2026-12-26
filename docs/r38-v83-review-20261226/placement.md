# V8.3 admitted forms, printed semantics and continuation checks

I compared the 160 admitted records in [the V8.3 screen](../../artifacts/flow_v8/v8_3_clerk_v5_screen184/build_summary.json) with the 149 admissions from [V8.2](../../artifacts/flow_v8/v8_2_clerk_v4_screen168/build_summary.json) and 149 real [validation and extended validation records](../../data/curated/mpci-bl-r35-paddle-spatial-v1/dataset-manifest.json). I joined the generated manifest, raw OCR pages and accepted JSONL on document ID. I checked the original PNGs behind selected findings. All example links below point to admitted synthetic pages. The original renders and datasets are local artifacts.

## A freight row can contradict the shipment even when payment direction is correct

I looked for a standalone OCEAN FREIGHT OCR line below 53% of cover height, with BASIS in a short OCR region less than 6.6% of page height above it. I grouped cells within 0.7% of the row center and checked their visible basis and amounts against the equipment list. This finds 73 V8.3 covers. It misses other formats.

* Eleven rows show a standalone 20'GP or 40'HC. Seven contradict every equipment length in the target. An eighth mismatch has 20'GP attached to the rate instead of standing alone. Thus **8 of 12 readable size-specific rows** conflict. The eight cover ordinals are 18, 37, 47, 94, 126, 127, 148 and 170. I used the actual full size categories, including 45 feet for 126.
* [Cover 127](../../artifacts/flow_v8/v8_3_clerk_v5_screen184/png/fv8_950001_00127_p0.png) visibly prints 40-foot equipment in the body and 20'GP for three charges directly below it. The ocean rate 1,543 EUR extends to 12,344 for the eight 40-foot units.
* Three of nine LUMP SUM rows multiply by more than one unit, ordinals 0, 11 and 119. In [cover 119](../../artifacts/flow_v8/v8_3_clerk_v5_screen184/png/fv8_950001_00119_p0.png), 2,251 EUR becomes 9,004 for four units, 190 becomes 760 and 206 becomes 824. The documentation fee correctly stays at 85. One of six BL rows similarly extends 1,279 to 15,348 for twelve units on cover 54. BL is a less explicit basis than LUMP SUM, so I would report that separately.
* [The freight builder](../../src/document_ocr/synthesis/flow_v8/clerk.py#L2185) draws a basis independently of equipment size, then multiplies the first five candidate lines by the full equipment count regardless of basis. A typed charge needs its own admissible units and quantity, with rate and displayed amount derived together. Persist this ledger through printing and verify the actual associated columns. Generating more diverse strings exposed a mismatch between the strings and the computation.

These are defects in rendered context. They do not prove that the extraction target for payment arrangement is wrong. They can provide contradictory evidence for equipment and reduce the usefulness of nearby numbers.

## A vertical rule crosses the continuation notice

I scanned all 429 PNGs from the 184 attempts including rejects. For each OCR box at least six pixels tall I excluded the outer 6.5% or seven pixels at either end, whichever was larger. A candidate vertical x-coordinate needed grayscale below 176 on at least 95% of the text height plus an extension of 3.6% of page height above or below, and independently on over 90% of the text height. This is a conservative detector for long, dark, nearly vertical strokes. It misses skew, faint rules and gaps. It detects a rule inside a text span, which can include spaces between letters.

There are 19 such continuation notices across 18 generated documents, including **11 of the 33 admitted covers** with the phrase CONTINUED ON ATTACHED SHEET. The admitted ordinals are 13, 29, 57, 70, 85, 86, 95, 106, 137, 158 and 170. In [cover 85](../../artifacts/flow_v8/v8_3_clerk_v5_screen184/png/fv8_950001_00085_p0.png) the divider between weight and measurement cuts through the notice near ON. The original OCR rectangle is (1468, 2139) to (1883, 2162), crossed at x = 1645. Two other rule candidates outside these notices are excluded from this count. A joint OCR box around adjacent values can legitimately straddle a rule.

[The divider decision](../../src/document_ocr/synthesis/flow_v8/clerk.py#L2696) can extend a single column run to the bottom of the canvas. [The overflow marker](../../src/document_ocr/synthesis/flow_v8/clerk.py#L2843) is laid across that canvas afterwards. Reserve the actual marker band before emitting dividers and test final line extents against strokes. Box non-overlap alone misses this.

## Smaller compartments can undo otherwise sound document decisions

* [Sea waybill 162, third page](../../artifacts/flow_v8/v8_3_clerk_v5_screen184/png/fv8_950001_00162_p2.png) says an endorsed original must be surrendered in its bottom-left box. The center box on the same row expressly allows release without paper surrender. This was the one exact co-occurrence found across the 28 admitted sea waybills. [The type-aware clause choice](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4930) is bypassed for boxes below 3,200 square points by [a common short-notice pool](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4964). Select compatible claims first and let size choose only among their valid realizations.
* On cover 127 the B/L number compartment says SEE ATTACHED while the number is printed in the cover cargo area. [Overflow emits the pointer](../../src/document_ocr/synthesis/flow_v8/clerk.py#L5566) before [its destination is known](../../src/document_ocr/synthesis/flow_v8/clerk.py#L5641). Resolve the pointer after pagination. The reference may also repeat on a rider. The number survives despite the poor local assignment.
* Cover 85 puts an invoice and carrier code under a Contract / Tariff heading. More generally the [scenario sampler](../../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L3441) supplies an entire formatted invoice number and date. [Clerk](../../src/document_ocr/synthesis/flow_v8/clerk.py#L3172) treats it as a date and adds another label. The resulting INVOICE DATE followed by INV NO prefix is a recurring synthetic artifact. Pass a structured reference or use the supplied complete phrase once. Check that the selected caption matches the actual reference class.

## Distribution controls

The following counts use uppercased alphanumeric OCR regions. They are document counts on the first page unless otherwise indicated. They depend on segmentation and population composition. No images were regenerated.

| Screen | Real | V8.2 | V8.3 |
|---|---:|---:|---:|
| Documents | 149 | 149 | 160 |
| Multiple pages | 89 | 130 | 140 |
| Standalone OCEAN FREIGHT below 53% height | 1 | 70 | 87 |
| Contains OCEAN FREIGHT anywhere on cover | 9 | 86 | 108 |
| Contains CUBIC METER | 3 | 0 | 56 |
| Contains GROSS WEIGHT | 112 | 91 | 56 |
| Region begins INVOICE DATE INV | 0 | 26 | 32 |
| Contains CONTINUED ON ATTACHED SHEET | 0 | 45 | 33 |
| Exact SEE ATTACHED region with a target bill number | 0 | 19 | 27 |
| Target bill number found on later page among multipage records with that target | 76/89 | 114/128 | 128/137 |

The last row uses exact normalized substring search over concatenated regions per page. The large raw difference in later-page reference frequency partly reflects how often these samples are multipage. The standalone freight and repeated phrase differences deserve investigation by form family and shipment type. They do not justify banning those headings or matching this particular real sample's frequencies mechanically. The direct contradictions and crossed notices above can be tested independently of any distribution target. This audit measures no KIE performance effect.
