# Form printing and the claimed 17 point ceiling

28 December 2026 · [Aggregate measurements and column guide](print.json) · [Current 100 provenance](../r38-blank-form-audit/panel.md) · [Earlier 150-request controls](../r38-layer1-qualification/panel.md) · [Ordinary heading calibration](../r38-ab-20261227/paper.md)

**Keep the ordinary heading baseline. Test the design and placement of the issuer mark first.** I reproduced the striking 32.3 versus 16.7–17.0 comparison in the external Layer 2 Step 1 report, line 82. The statistic measures the median of the largest OCR region on each filled cover, expressed as if every page were 842 points tall. It has no direct interpretation as a maximum font size. The current 100 blank covers already include 49 with real vector type larger than 17 pt and one at 32.23 pt. The actual gap is the frequency with which a prominent issuer mark survives into the observed page.

## Recovering the original measurement

I checked the external scratch probes `probe_deep_details.py` lines 42–81, `score_step1_before_after.py` lines 128–138 and 197–199, and `probe_real_bl_mechanics.py` lines 253–327. I independently remeasured the first page of each record. Retain OCR heights between .001 and .15 page heights, excluding endpoints. Take the population standard deviation within each page and the maximum height multiplied by 842, and measure the share of regions at or below 6.2 in these same units. Report medians across pages. No static filtering occurs in the first two scripts. The third uses a 45% area-coverage rule, proposed static boxes and center ownership on 118 other pages. It provides an estimate of line type and cannot validate the source role of the maxima in the first two studies.

| Filled records | N | Standard deviation | Typical maximum | Small share | Maximum after keeping horizontal words |
|---|---:|---:|---:|---:|---:|
| Historical first 150 | 150 | .00342 | 32.32 | 17.63% | 22.63 |
| Remaining historical | 450 | .00363 | 32.76 | 13.77% | 24.12 |
| Historical draw with seed 20261227 | 150 | .00345 | 32.12 | 14.15% | 22.64 |
| Combined GEPA | 100 | .00179 | 16.69 | 8.14% | 16.33 |
| Combined empirical | 100 | .00179 | 16.66 | 9.18% | 16.04 |
| Combined Clerk v5 | 100 | .00207 | 16.98 | 9.61% | 15.91 |
| Step 1 GEPA | 47 | .00191 | 17.71 | 8.14% | 14.42 |
| Step 1 empirical | 47 | .00186 | 17.71 | 6.67% | 14.42 |
| Step 1 Clerk v5 | 48 | .00211 | 18.44 | 6.69% | 14.41 |

The 17.63% and 32.32 measurements come from the first 150. The [Step 1 scorecard](../../artifacts/flow_v8/clerk_v2/cert_l1c_step1_48/synthetic/step1_before_after_report.json) uses a seeded, overlapping sample of 150 for its .0035. The 47/48-case panel is also distinct from the original combined 100. In the first 150, 95 page maxima are at least 25 equivalents. Only 41 of these are centered in the top quarter and 20 are taller than wide. Requiring at least three alphabetic characters and width at least twice height reduces the gap. Removing the single tallest region per page reduces median standard deviation to .00210 historical versus .00170 v5. Removing two gives .00173 versus .00156. A small number of observations has considerable leverage.

## Direct blank test

I joined the 1,564 training and 94 validation Stage C fronts to the [proposal, page and native OCR records](../../scripts/build_flow_v8_stationery_evidence.py#L38) by page key, proposal, group, record and raster digests. A native line is called static only if its assignments resolve to one static role. Mixed, unassigned, ambiguous and entered lines are excluded. This broad screen uses reader proposals and carries their errors. It cannot reconstruct erased print. The synthetic rows use only the archived blank, before any shipment values are painted. A region center must have a unique containing box to assign a role. Unassigned regions remain in all-blank summaries. These arms represent different requests and the three older arms share 150 requests.

| Static observations | Regions | Standard deviation | Maximum | Small share | Small regions | Maximum outside issuer, mark and title |
|---|---:|---:|---:|---:|---:|---:|
| Train | 54 | .00280 | 21.09 | 30.77% | 17.5 | 10.44 |
| Validation | 56 | .00428 | 32.76 | 11.11% | 7 | 11.17 |
| Current | 48 | .00226 | 16.09 | 27.27% | 12.5 | 9.83 |
| Earlier release | 48 | .00213 | 15.04 | 26.55% | 13 | 9.76 |
| Depth | 48 | .00214 | 14.41 | 26.75% | 13 | 10.00 |
| Local | 49 | .00227 | 15.68 | 19.05% | 9 | 9.87 |

Medians are separate per column. At least five qualifying lines are required, so the final column uses 93 validation covers. All others use the full populations. Small print in the current blanks is **between the two real populations**. The filled tracker adds entered regions and includes capture and recognition changes. Its denominator cannot set a target for legal copy. Native legal prose contributes 10,805 of 32,318 small training regions, with further contributions from cargo headings and freight. New fake microprint in predetermined bands could move the scalar without improving the form.

Of 602 training page maxima at least 25 equivalents among static observations, 483 belong to the brand, 66 to margin sidebars, 18 to carrier information and 12 to document titles. In validation the corresponding counts are 51, 8, 1 and zero of 60. Median page maximum **within document titles** is 10.80 in training, 9.72 validation and 10.58 Current. There is little case for enlarging all titles.

| Issuer mark observations | Median maximum | At least 25 | Horizontal words only | Also confidence ≥ .95 on real |
|---|---:|---:|---:|---:|
| Train | 21.25 | 523/1,368 | 398/1,267 | 294/1,163 |
| Validation | 32.23 | 53/84 | 43/80 | 41/78 |
| Current | 16.32 | 2/64 | 2/63 | — |
| Release | 16.19 | 8/100 | 7/100 | — |
| Depth | 15.35 | 10/98 | 9/97 | — |
| Local | 16.01 | 9/98 | 9/98 | — |

The final real positives represent 90 training and 19 validation isolation groups. Restricting the comparisons to horizontal words still leaves a large deficit in the frequency of tall marks. These are thresholds to locate the upper tail, never approval gates. The synthetic OCR cache lacks per-region confidence. For sensitivity the real confidence filter retains only qualifying lines. The real mark may include a graphic that OCR joined to text. That matters for KIE observation and precludes simply setting a wordmark font to its OCR height.

## Causal test on wordmark placement

The [planner and renderer](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4765) paint the short brand as centered text. The [random typography profile](../../src/document_ocr/synthesis/flow_v8/clerk.py#L770) draws a maximum in a family-dependent interval spanning 20–29.5 pt before the 0.82–1.22 scale. The [fitter](../../src/document_ocr/synthesis/flow_v8/renderer.py#L2004) limits its starting size to 55% of remaining height after 3.2 pt padding, subject to a 5.2 pt starting floor and the sampled maximum. Available width, wrapping, shrinking and horizontal compression also matter. The [ordinary type table](../../src/document_ocr/synthesis/flow_v8/printed_type.py) does not govern this mark.

I re-derived the typography stream from each packet seed. Replaying all **360 emitted marks** gave exact equality of the complete original vector lines. Holding the box, font, wording, color and fitter fixed, I then set only the maximum to 36 pt, just above the highest sampled limit possible. This is a stress test of that parameter, with no new OCR run.

| Arm | Boxes | Emitted | Multiline | Median size before → after | At least 25 pt before → after | Entire vector identical | Gained ≥1 pt |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current | 88 | 64 | 44 | 18.02 → 18.00 | 5 → 15 | 29 | 13 |
| Release | 130 | 100 | 73 | 17.33 → 17.28 | 17 → 20 | 55 | 16 |
| Depth | 129 | 98 | 69 | 16.66 → 16.66 | 13 → 24 | 56 | 22 |
| Local | 128 | 98 | 63 | 17.98 → 17.92 | 13 → 23 | 52 | 21 |

All 24 unprinted Current slots were on signature-only forms. None of the 64 emitted wordmarks had a sampled ceiling ≤17. Height alone allows a 32 pt start in just 20. Under the higher maximum three change line breaks and eleven get slightly or materially smaller as the fitter takes a different path. Inspecting all vector regions independently gives 49/100, 66/150, 63/150 and 73/150 covers with a line above 17 pt. Increasing a ceiling can change the upper tail, while the central result barely moves. The test did not change brand text or verify a visual benefit.

The next controlled test should vary short mark versus full company block, compact symbol plus text versus text alone, and one line versus stacked placement on the same form. Use original generated identities. Reserve the required width and height **before** drawing the rest of the header. Preserve signature-only behavior, check collisions and clipping, repeat OCR and score by issuer presentation and form family. Measure both the visible mark and the separate title. No gain in extraction follows automatically from a larger observed mark.

## Ordinary heading controls and color

All 2,208 source and output rasters passed hash and dimension checks. I tested unique, single-line shipper, consignee, notify, loading-port and discharge-port prompts. Real roles require a V2 grant, no explicit conflict, no unresolved lines and confidence ≥.95. Synthetic prompts must agree alphabetically with their unique vector line. Within each OCR box I extracted ink below 145 grayscale, removing local horizontal and vertical rules of at least 14 pt with a one-pixel guard. Require 15 ink pixels, span ≥50% of box width and ≥28% of height. Optical heights are measured at normalized 595.28 pt paper width. I compared each case to training prompts with identical role and identical case-sensitive ASCII letters in order, ignoring spacing and punctuation. Require three distinct reference isolation groups, take a median per group and then the median across groups.

| Test | Matched observations | Median ink-height ratio | Median OCR-height ratio | Median absolute log ink error |
|---|---:|---:|---:|---:|
| Real validation | 233 | 1.000 | .999 | .085 |
| Current | 396 | .923 | .958 | .120 |
| Release | 589 | .948 | .960 | .154 |
| Depth | 590 | .973 | .999 | .127 |
| Local | 581 | .973 | .999 | .127 |

These are field counts with differing mixtures of prompts. The spread and residual under-sizing warrant fit checks by role. The shared type baseline is close enough to keep as a control. In 1,894 [exact native PDF cases](../r38-ab-20261227/paper.md) with all sides observed and matching region and line, median em, visible ink height and OCR height were 6.00, 5.04 and 7.20 respectively. At 6.2, font and OCR classifications disagree on 362/1,894. They disagree on 150/500 equivalent Current captions. This alone rules out treating OCR thresholds as direct font targets.

Several real families use coordinated color across headings. For each prompt measure the median per-ink-pixel difference between strongest and weakest RGB channels. Require three prompts on the same page above or equal to 20 levels. This occurs on **144/1,054 eligible training pages in 36 groups, 8/58 validation pages in seven groups and 0/550 generated pages**. At 10 and 40 the counts are 186 and 77 training and 10 and seven validation, still zero generated. Even in exact PDF cases, 135 headings across 14 groups show the raster effect. A stricter background control keeps crops with at least 15 bright pixels (gray ≥200), median bright color spanning at most five channel levels and median dark color (gray <145, before rule removal) spanning at least 20 levels. Require three qualifying prompts with the same strongest ink channel. This still gives 65 training pages in 30 groups and three validation pages in two groups. The [caption paint](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4647) uses the same gray for ordinary prompts. Capture tint or colored paper can contribute on sources. This is evidence for testing coordinated neutral versus colored print with scanner simulation held fixed. Color reaches the extractor only through recognition or geometry. For dark backgrounds, a crude test requiring three prompt crops with 90th percentile gray below 230 gave 32 training, zero validation and zero generated. This offers little support for a generic fill change. [Casing](../r38-blank-form-audit/words.md) belongs with the phrasing decision.

All measurements were local. No images, raw captions, identities or file addresses are in the aggregates. Scratch scripts `prepare.py`, `opt.py`, `range.py`, `height.py`, `compare.py`, `wordmark.py`, `visual.py`, `chroma.py` and `release.py` are in the private checkpoint directory under `r38-form-decision/print`. No production code, models or datasets were changed.
