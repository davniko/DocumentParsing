# Blank covers · Frame, structure and ruling

**The visible defect I would address first is the lack of variation in how rules stop at the edge of a form.** Full-ruled covers close most outer sides. Semi-ruled covers delete them. The real forms show many intermediate treatments. The physical solver is already receiving almost all the excess side strokes on full-ruled pages. On semi-ruled pages the solver itself imposes the opposite extreme. A second issue is where the two ports are placed relative to one another. The broad frame and whitespace results are much closer to the reference.

[Aggregate evidence](physical.json) · [Earlier matched geometry replay](../r38-layer1-qualification/geom.md) · [Structure and conventions](../r38-layer1-qualification/structure.md)

## Study population

I used all 450 saved covers, comparing 150 common requests in each of release, depth and local. Depth uses the depth-aware topology model trained to update 1,200 with seed 42. Local also changes the cover geometry model. Each arm has 113 full-ruled, 35 semi-ruled and two borderless covers. I used the packet cover blueprint, the first page of the stored **blank** vector document and the saved 200 DPI blank PNG. No shipment entry, filled pages, OCR extraction scores or Clerk outcomes entered the measurements. These are selected successful covers. Differences between arms include alternative layouts and retries.

The [Stage C source](../r38-stage-c/data.md) contains 1,564 training fronts in 296 isolation groups and 94 validation fronts in 54. I reconstructed the resolved cell rectangles using the same canonical tree. I matched each case to training pages with the same resolved style, freight-grid state and actual occupied-cell density bucket, using up to 22, 23–32 or at least 33 cells. Each draw first chooses an isolation group uniformly within a stratum, then a page uniformly within that group. I drew 1,000 panels with replacement using NumPy default_rng seed 20261228. Ranges below give the 5th–95th percentiles of panel means. I also repeated the comparisons using equal page weights, and requiring a V2 grant for training-page style. This last requirement does not certify every border.

No training fronts carry the borderless designation. All six such synthetic fronts remain in physical diagnostics. Their style lacks matching support, as do the two real validation fronts with that designation. Reference sizes vary when additional evidence is required. No real reference was used to construct a new blank.

## The outside of the form

For each blank I measured the fraction of frame height with an upright dark line near the left or right edge, averaging those two fractions. A value of 1 represents two uninterrupted side walls. A value of 0 represents open sides. A page may still have interior dividers at either extreme.

| Full-ruled source | Pages | Mean raster coverage | Matched real range | Pages with less than 25% coverage |
|---|---:|---:|---:|---:|
| Real training | 1,316 | .572 | — | 404 |
| Real validation | 47 | .249 | .238–.401 | 32 |
| Release | 113 | .854 | .358–.479 | 0 |
| Depth | 113 | .831 | .346–.461 | 1 |
| Local | 113 | .793 | .346–.461 | 2 |

The pooled training quartiles are .113, .660 and .954. The corresponding local quartiles are .747, .875 and .935. This gap survives a change of reference weights. The local mean of .793 exceeds the equal-page range of .538–.639 and the V2-style range of .469–.576. All 113 local full-ruled cases have matched support under both checks. The local sample is light on open-sided formats even among forms described as full-ruled. Many individual closed forms are quite plausible.

The 35 local semi-ruled covers average .001 raster coverage compared with .076–.205 in the group-balanced reference. Depth and release are similarly close to zero. Real validation averages .045. The style-granted reference is thin, covering 27 local prompts from only 27 real pages in 20 groups. Its range is .066–.136. A policy that opens most outer sides on semi-ruled covers is defensible. The complete removal of variation deserves testing.

### Independent checks and limitations

For the raster test I verified the source image digests, applied recorded deskew where needed and used the same grayscale box resampling to a normalized 1,024 × 1,024 array on real and synthetic pages. I retained pixels below gray 170, closed vertical gaps of up to two pixels and opened with a 21-pixel vertical element. I counted rows containing any surviving pixel within 1.5% of page width of each frame edge. This screen can lose faint lines and count portions of tall lettering. Real sources contain entries, so the interior is unsuitable for a purely blank pixel comparison. I restricted this raster comparison to the two narrow perimeter bands.

A separate measurement used the [hashed native PDF observations](../../scripts/r38_supervision/vectors.py) from source pages that needed no deskew, retaining opaque axis-aligned strokes and thin filled stripes, at most 2 pt wide and at least one RGB channel at or below 175. For synthetic covers I used the blank vector rules after checking that no drawn rectangle sides were being skipped. Within each axis, I grouped coordinates within .0025 of the group start, merged spans separated by at most .0025, and retained spans at least .02 of the page axis long. For each side I summed the length within frame height of the resulting vertical rules within .015 of the frame edge, capped at frame height. The vector study requires at least one horizontal stroke half a frame width long to establish a usable line layer. The source paths can include clipped, hidden or dashed strokes and designs added outside the underlying blank. They are evidence about drawn conventions. They cannot certify the visibility of each line.

* The 698 eligible full-ruled training fronts have raster and vector coverage correlation .919, with mean absolute difference .063. Local's vector coverage is .828 versus the matched median .428. The equal-page median is .693 and the style-confirmed median .515. The discrepancy therefore persists without rasterization.
* A free endpoint means no perpendicular segment reaches it within .0025 on both coordinates. Open endpoints can be intentional. The mean share of free horizontal endpoints is **8.9%** on local full-ruled blanks versus **44.5%** in matched native paths. Widening the connection tolerance to .005 yields 8.8% versus 42.0%. Including segments down to .01 yields 8.1% versus 42.9%. The equal-page reference gives 30.5% for the original test. Many real horizontal rules stop in open space.
* The 31 eligible local semi-ruled blanks give 99.1% open endpoints versus 65.5% in the broader native reference. Only six semi-ruled source pages with certified style pass the vector screen, covering 19 of these prompts. That comparison gives 100% versus 85.9%. The magnitude depends strongly on the reference.
* Only 5 of 113 local full-ruled covers have at least 95% perimeter coverage on **all four** sides. The discrepancy concerns long vertical rails and rule endings. A continuous frame on every side remains uncommon.

## Where the difference enters

I replayed [the single-owner resolver](../../src/document_ocr/synthesis/flow_v8/physical_form.py) on the frozen cover regions and asserted that every returned rule appeared in the stored blank. I summed the lengths requested by the thresholded side flags on boxes within 1.5% of the outer edge, divided by twice frame height. This sum is a diagnostic of requested length and may count overlapping projections. I then measured the resolved rule spans and finally all blank strokes.

| Local | Available box sides | Requested by cells | After boundary resolution | With remaining blank rules |
|---|---:|---:|---:|---:|
| Full-ruled | .903 | .830 | .828 | .828 |
| Semi-ruled | .814 | .519 | .000 | .000 |

On full-ruled pages the solver takes any incident positive request on a shared edge. Almost all the outer coverage was already requested. On semi-ruled pages the resolver explicitly prohibits vertical perimeter rules and limits other verticals to certain freight cells. Restoring every predicted stroke on semi-ruled pages would also overshoot the reference. The [blank vector assembly](../../src/document_ocr/synthesis/flow_v8/clerk.py) omits separate row rules, so cargo body divider flags in the packet describe planned geometry. I did not treat them as missing ink defects in a blank.

### Does the border prediction itself fail on real structures?

I reused the [three independent CPU draws per held-out tree](../r38-layer1-qualification/geom.md). The [trainer](../../src/document_ocr/synthesis/flow_v8/trainer.py) packs a separate V2 loss mask for each side and turns a probability of at least .5 into a positive side request. I applied these decisions to the recorded geometry so that misplaced generated boundaries could not be the cause.

On 47 full-ruled validation fronts there are 105 granted drawn and 70 granted open vertical sides near the perimeter. The open labels come from just 17 pages in ten isolation groups. The other 968 sides have no grant. Local requested a rule on 97.1% of the drawn sides **and 61.4% of the confirmed open sides**. The open-side error rates for direct and public → local were 54.3% and 50.5%. On the original boxes the three models asked for .698–.727 perimeter coverage against the raster observation of .249. This isolates a repeatable error with known tree structure.

I then checked whether training evidence represents both classes. Across 1,316 full-ruled training fronts, 8,667 near-perimeter vertical sides were granted drawn, 450 granted open and 20,873 withheld. To check for selection bias independently, I measured the union of native line segments within .005 of each original cell side on the 698 eligible training PDFs.

| Native path coverage of side | Eligible sides | Granted drawn | Granted open | Withheld |
|---|---:|---:|---:|---:|
| At least 90% | 10,692 | 5,503 | 0 | 5,189 |
| At most 10% | 4,527 | 102 | 323 | 4,102 |

The dominant matching class receives a grant 51.5% of the time on strongly drawn candidates and 7.1% on open-looking candidates. The 102 contrary positives also show why missing PDF paths cannot establish an absent rule. The skew remains when requiring confirmed form style or widening the search to .015. This supplies a concrete mechanism for biased training. The causal contribution to model behavior remains to be established through a controlled refit.

## Frame, white space and sections

Here the measure of empty space is one minus the area of occupied layout cells divided by frame area. It includes intentional spacers. It excludes white interiors of writable fields. I used the largest rectangle for each named role where more than one existed. The two alignment tests compare left and right edges and the separation between the upper box's bottom and the next box's top. All three differences must be within .015 for the party test and .0025 for the stricter cargo test.

| Matched cover metric | Release | Depth | Local | Matched real range for local |
|---|---:|---:|---:|---:|
| Frame area / page area | .850 | .849 | .868 | .835–.859 |
| Empty share of frame | .070 | .079 | .074 | .076–.094 |
| Cargo canvas height / page | .266 | .254 | .260 | .254–.272 |
| Shipper and consignee aligned | .953 | .912 | .946 | .912–.966 |
| Consignee and notify aligned | .824 | .865 | .912 | .899–.959 |
| Cargo heading and body aligned | .980 | .993 | .993 | .845–.926 |
| Horizontal center of loading | .377 | .378 | .382 | .389–.431 |
| Horizontal center of discharge | .363 | .369 | .359 | .269–.313 |

None of the 450 frames extends off the page beyond .00001. The local frames occupy somewhat more area. Their bottom and right margins average .035, versus .045 and .044 in the group-balanced control. However, the equal-page ranges for frame area and empty share are .859–.876 and .070–.087. These measures give little support for changing the physical limits. The strong cargo alignment reflects useful shared geometry. I would not inject accidental heading offsets to mimic loosely fitted reference boxes.

Of the 148 supported local prompts, the loading center is outside its training stratum's observed min–max range on 20, discharge on 12 and frame area on seven. On 92 real validation prompts the counts are two, two and one. These counts depend on available stratum sizes and include small numerical deviations. I use them to select inspection cases. The two port centers are separated by just .029 on average in the 127 learned local cases, versus .152 in real validation. This is the difference of the mean horizontal positions. The mean absolute distance is a separate quantity. See the [earlier forced-order experiment](../r38-layer1-qualification/geom.md) for a direct test of the structural cause.

The learned topology path reduced horizontally disjoint consignee and notify boxes from 14/127 in release to 3/127 in both depth and local. The compositional path contributes 3/21 in every arm. None of the 92 matched validation pages showed disjoint horizontal spans. This is a material improvement with a residual that is concentrated in the smaller path.

### Visual checks

I inspected the actual blank images on a diagnostic sheet. These are deliberately selected examples. The panel directory is `~/.local/share/documentparsing/checkpoints/r38-layer1-qualification/`, then the arm, then `blank_png/fv8_2837719_NNNNN_p0_blank.png` with a five-digit zero-padded index.

* Local 1 and 39 have notify on the right, with consignee on the left. Both come from the compositional path. The sections are individually legible, but their relationship changes.
* Local 54 has a stepped upper-right perimeter and a small centered carrier block. It leaves 22.9% of the frame outside occupied cells. The cargo header and body are aligned.
* Local 106 has sparse horizontal shelves around substantial unused space, amounting to 33.1% of the frame. Depth 98 and local 98 show markedly different header and footer use. Empty fractions are 40.0% and 11.4%. Because the selected layouts differ, the pair cannot isolate a geometry checkpoint effect.

## Decision and reproducibility

I would hold certification of the distribution of blank forms. Keep the current frame solver and shared table alignment for the next comparison. Audit the missing open-side labels by form family using the upright raster, competing line geometry and the original source where needed. Keep unresolved targets masked and reserve separate families to assess reliability. Compare open and drawn recall separately at outer and internal walls. Then test a predictor of shared rule segments and partial outlines with the current geometry fixed. Preserve the most open semi-ruled convention while allowing measured alternatives. A blanket threshold change would affect reliable interior dividers too. Test the choice of port and party groupings separately from these stroke changes. The evidence supports those experiments without establishing downstream KIE gains.

The private audit scripts and inputs require the existing local archive. Run the following in the repository root. Omit the option for a cached analysis. The initial extraction took 15.23 seconds, peak RSS 906,144 KiB. Line and frame metrics took 4.63 seconds. The independent raster pass over all 2,108 pages used two CPU workers, 76.18 seconds and peak RSS 446,816 KiB. The cached analysis reproduced the JSON byte-for-byte in 12.23 seconds with peak RSS 781,364 KiB. No production code, labels or model weights were modified.

```bash
bash "$HOME/.local/share/documentparsing/checkpoints/r38-blank-form-audit/physical/run.sh" --extract
```
