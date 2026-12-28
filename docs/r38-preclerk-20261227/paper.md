# What changes between a field rectangle and a printed caption

**The current pipeline can supply the right amount of space and still teach the wrong visual convention.** There is a demonstrated loss of horizontal alignment information in the training projection. There is also a demonstrated disconnect between the predicted caption height and the size that gets printed. A single global resize would make several of the measured populations worse.

I used the two revised [December 27 panels](../r38-stationery-fixes-2026-12-27.md). The fresh panel supplied 149 printed covers with blank and filled Paddle readbacks, the earlier panel another 150 covers with filled readbacks. I used all rendered covers before the extraction gate. An item here is a **static caption**. The production writer creates both static and entered content, so some of the physical decisions below live in its code even though the printed text is part of the blank.

## Alignment is lost before training

The [V2 projection](../../scripts/r38_v2/contract.py#L39) maps both `top_center` and `top_left` to `above`. The [placement vocabulary](../../src/document_ocr/synthesis/flow_v7/schema.py#L187) used by [V8 training](../../src/document_ocr/synthesis/flow_v8/trainer.py#L432) has no separate horizontal alignment attribute for these captions. The 1,564 training covers contain 12,606 above placements. The ordinary above-field writer starts the line at the left inset. A better fit to these same training classes cannot by itself recover that distinction.

I measured centering independently. I used ordinary field captions in cells at least 50 points wide, with caption advance estimated from the OCR width at most 72% of cell width. A centered candidate had at least eight points of white space on both sides and an absolute difference between left and right gaps below 12% of the field width. This is a geometric proxy. A centered candidate can also result from a large indent. It is not a new annotation.

| Readback | Centered candidates / eligible | Covers with a candidate | Covers with at least two |
|---|---:|---:|---:|
| Real, strict PDF subset | 689 / 4,942 | 212 / 688 | 93 |
| Real, strict and same role and caption string as a fresh example | 466 / 2,328 | 172 / 579 | 90 |
| Real, also allowing cases without measured PDF type | 1,033 / 12,053 | 343 / 1,334 | 152 |
| Fresh synthetic | 0 / 2,126 | 0 / 149 | 0 |
| Earlier synthetic | 0 / 2,133 | 0 / 150 | 0 |

At stricter 6% and looser 20% imbalance limits the strict real counts were 548 and 941. Both synthetic counts stayed zero. The strict positives include 88 loading ports, 88 discharge ports, 87 pre-carriage, 85 receipt places and 85 vessel headings. Three visual clusters supplied 466 of the 689. The rate averaged equally over 92 visual clusters is 6.7%, below the pooled 13.9%. Of the 689, 55 already had explicit local `top_center` evidence. The others lacked a confirmed placement there. This is evidence for a missing family of layouts, with uncertain prevalence.

## The same words, in the same kind of box

I joined [V8.3 training pages](../../artifacts/flow_v8/dataset_r38_v8_3/manifest.json) to the native OCR index by hashed source and page number, then bound the local style observations by their native record digests. I used [stationery ownership evidence](../../scripts/r38_refine/verified_chrome.py#L245) and [deskewed OCR polygons](../../scripts/r38_refine/verified_style.py#L425). I excluded IDs carrying entered spans and required a known role, confirmed static kind and four supported sides of the allocation. The strict subset additionally requires an exact PDF text sequence and measured native font size. I converted both sources to points on a common 595.28-point-wide page, preserving aspect ratio.

For each synthetic vector line I required exactly one OCR line with the same case and punctuation after whitespace normalization in its local neighborhood. Of 6,903 horizontal static lines, 6,789 matched on fresh blanks and 6,762 on fresh filled covers. These are counts of clean correspondences. Missing matches can result from OCR grouping. I compared a line only with real lines of the same role and exact printed wording, at least three alphanumeric characters. The broad blank comparison yielded 1,979 paired observations. Restricting real controls to measured PDF type left 1,701 observations from 118 distinct role and string combinations, drawing on 580 real covers. Each synthetic observation uses the median of its real controls. Repeated captions and repeated designs are dependent.

| Group | Matched blank lines | Blank width ratio | Fresh filled width ratio | Earlier filled width ratio | Font size ratio | Natural scale on blank |
|---|---:|---:|---:|---:|---:|---:|
| Parties | 231 | .809 | .804 | .815 | .801 | 231 |
| Route | 486 | .969 | .969 | .961 | .994 | 460 |
| References | 196 | .887 | .897 | .893 | .896 | 196 |
| Cargo column headings | 322 | .926 | .929 | .957 | .941 | 319 |
| Freight column headings | 331 | 1.196 | 1.200 | 1.189 | 1.162 | 293 |
| Signatures, originals, payment location and onboard stamp | 135 | .727 | .732 | .726 | .751 | 128 |

Ratios are median synthetic divided by matched real, computed line by line. The filled panels have their own matches, 1,690 and 1,774. The broader comparison without the native font requirement gives party width .84 and freight heading width 1.20. Weighting each distinct matched role and string equally gives .839 and 1.103 on the strict set. References change direction under equal-string weighting, to 1.042. Freight columns draw on only ten visual clusters. The last row is especially heterogeneous and includes a payment-location heading dominated by three clusters. Avoid using any of the ratios as a scaling constant.

All 231 party captions used natural horizontal scale. **All 231 would also fit the same horizontal line allocation at their matched real median nominal size**, using the existing face and glyph advances. This width-only counterfactual holds for 423/486 route, 170/196 reference, 319/322 cargo, 311/331 freight and 117/135 final-group lines. It makes no claim that larger text would preserve vertical clearance, neighboring headings, entered capacity or pagination.

### What causes it

The [typography sampler](../../src/document_ocr/synthesis/flow_v8/clerk.py) draws ordinary caption and table header sizes separately. The ordinary above-heading branch uses page typography and available box height. The beside branch can also use `reg.caption_h_norm`. A separate choice can promote some above requests to beside.

I tested that behavior in the frozen revised writer. I first required exact equality of both blank and filled specifications on the stored inputs. Of 149 fresh packets, 148 replayed exactly with the saved rider proposals. One requested an additional proposal and was omitted from this intervention. I increased only positive `caption_h_norm` values by 50% on above placements for shipper, consignee, notify, loading port, discharge port, receipt place and delivery place, then compared every printed static line object in those fields.

* All 444 party captions were unchanged.
* Of 558 route captions, 132 changed, including 34 loading, 37 discharge, 34 receipt and 27 delivery.
* In 61 of the 148 cases, the entire blank and filled specifications remained identical.

So feeding a better height estimate into the existing party path alone would leave this mechanism untouched. This intervention does not test a different writer or different training.

## Physical rules, offsets and ink

I opened the actual source rasters and the 149 blank PNGs, verifying recorded raster digests and applying each real page's stored deskew transform. I used strict same-string matches in non-table fields. Of 3,455 crops across both sources, 3,301 supported ink measurement. I thresholded grayscale below 145 and removed long horizontal and vertical rules by morphological opening over 12 points, plus a one-pixel exclusion band. To measure a side I required local rule support near the expected wall, within two points and at least 66% of the test strip. Distances run from the detected rule's inner edge to the first dark glyph pixel. Values below are medians, with only mutually measurable comparisons retained.

| Comparison | Pairs | Real | Blank |
|---|---:|---:|---:|
| Left clearance | 643 | 4.68 pt | 2.52 pt |
| Top clearance | 883 | 2.88 pt | 1.80 pt |
| Left clearance also matching type size within 10%, slot width within 20% and form style | 352 | 4.68 pt | 2.52 pt |
| Top clearance with the same restrictions | 468 | 2.88 pt | 1.80 pt |

On the 498 jointly matched lines the median printed width ratio was .982 and height ratio 1.000, yet the dark area ratio was .872 and dark area per unit width .894. The left gap was smaller in 85.8% of the 352 paired observations, the top gap smaller in 80.1% of the 468. The ordinary writer uses a 2.4-point horizontal pad and a small range of top offsets. This local concentration survives controlling for text, cell width, type size and nominal ruling style. Optical weight can additionally depend on original font design, rasterization, ink and capture. The crop method does not isolate a unique cause of the residual ink difference.

I visually checked eleven pairs of generic caption crops at common physical scale. Fresh ordinals 49 and 104 illustrate the smaller shipper and consignee labels, 56 and 36 show flush-left ports against inset or centered examples, and 26 and 12 pair compact synthetic labels with larger serif labels and rounded real corners. A notify pair and an additional loading-port pair also showed the opposite size direction. The comparison covered the headings and their adjacent rules only. No real crop is published.

## What to preserve in the next form contract

The document's visual family matters more than a universal per-role multiplier. Among 551 eligible native-PDF covers with at least five ordinary captions, 295 used a common size within 2% of their page median across all eligible captions. The corresponding counts were 6/149 and 5/150 in the two synthetic sets. Real page medians fell below 5.5 points on 52.8% and reached at least seven points on 26.1%. The fresh rates were 22.8% and 8.7%. Equal weighting of real visual clusters moved the median from 5.40 to 6.94 points. Many real examples share artwork. These estimates apply to the observed digital subset.

1. Preserve above versus beside separately from horizontal justification. Retain the original explicit center observations. Validate additional inferred anchors on repeated groups, including genuine indent and centered alternatives.
2. Model a common type scale, face, alignment and inset family for a form. Allow measured exceptions for groups and headings. On pages with matched ordinary and cargo labels, the two median sizes were within 2% in 69/81 real cases, versus 12/123 fresh and 12/124 earlier. Independent table-size sampling can break a real within-form dependency.
3. Render those measured decisions before placing shipment facts. Verify direct sensitivity of printed size, alignment and reserved entry capacity, then recheck the same physical ruler, dark-pixel and full-document conservation tests after filling. Keep the existing legibility and collision checks.
4. Evaluate held-out design families, separately reporting pooled and family-balanced comparisons. Check actual ink and OCR before testing extraction transfer. These observations localize missing conventions and a lossy control path. They do not predict the size of a KIE improvement.
