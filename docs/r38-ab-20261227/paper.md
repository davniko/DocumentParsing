# Stage A · Measured cover printing

The change gives the form a repeatable nominal heading size, a convention for centered headings, and measured indentation. It controls the printed form independently from the entry font. The trial recovered coherent type across fields and improved several physical measurements. Two weaknesses remain. The rendering still centers fewer unambiguous headings than the source material, and sampling an edition independently of its available cell height leaves too much variation in route headings.

This is an experimental, opt-in print arm. No additional labels, checkpoint updates or extractor training were used.

## Reconstructing the evidence

The [earlier print analysis](../r38-preclerk-20261227/paper.md) found that role and caption wording could match exactly while the printed dimensions and alignment still differed. The old writer used one random base size for ordinary headings, another for cargo headings, independent variation in top padding and a common 2.4 pt horizontal inset. It could also convert some stacked labels to inline prompts. For ordinary headings a centered result was unavailable.

I redid the optical calibration on eligible **real training captions alone**. The first experiment had used a smaller pool selected for matching synthetic wording. The current calibration does not use matches to synthetic text, accepted generation outcomes or real evaluation labels.

1. Start with the 1,564 V8.3 training covers. Join the native scan, local style observations, verified region bounds and compiled leaves by source page, native record digest, line and owning region. Discard entered lines, absent ownership and invalid measurements. Restrict to the documented ordinary role set, confirmed role, caption-only chrome, all four measured sides and exact PDF character sequence. Require at least five such heading lines per cover. This leaves 5,548 lines on 551 covers from 84 visual clusters.
2. Recover the font em from native PDF fragments, using median piece size per heading and median heading size per page. Normalize to 595.28 pt paper width. This is measured type size. A Paddle OCR bounding rectangle can be taller or shorter than the em.
3. Mark geometric center evidence only when the cell is at least 50 pt wide, text occupies at most 72% of the width, both side gaps are at least 8 pt and the left/right imbalance is under 12% of the width. The earlier sensitivity study varied this last criterion. Use the role as corroborated when there are at least two such observations on the page or the independent local observation says top center. This retains bands of similarly aligned headings and avoids treating isolated noisy bounding boxes as strong evidence.
4. On the source rasters isolate dark ink below 145 gray, identify horizontal and vertical runs of at least 12 pt with at least 66% local support near the measured wall, remove those rules with a one-pixel guard, and keep heading silhouettes with enough ink and extent. This yielded 5,284 usable silhouettes. Estimate lateral and top gaps only on the subset where the corresponding rule exists and the heading is not centered.
5. Group by nearest whole point of the page median and presence of corroborated centering. Store the observed median page em and median optical clearances per group, rounded to hundredths of a point. Use a center mask only for roles observed centered on a majority of pages within that group. Split selection mass by whether more than half of measured captions are uppercase. Each cluster contributes one total vote across its qualifying pages. The upper and mixed masses in [printed_type.py](../../src/document_ocr/synthesis/flow_v8/printed_type.py) are these sums, rounded to five decimals. Recomputing the eight rows from the private source observations reproduced every constant exactly.

All 551 page keys belonged to training in both the original compiled split and the Stage B development compilation. Against the 175 compiled validation pages both checks had zero shared page keys, visual clusters, isolation groups or split groups. The calibration is conditional on strong native and physical evidence. It has limited support on scan-only pages and contains 485 fully ruled and 66 horizontally ruled covers. Treat it as a distribution of observed print treatments, with no claim that the original sample frequencies estimate every deployment population.

| Source pages | Median em, pt | Left gap, pt | Top gap, pt | Dominant centered roles |
| ---: | ---: | ---: | ---: | --- |
| 287 | 5.00 | 3.24 | 1.08 | None |
| 4 | 5.00 | 3.24 | 1.08 | Service contract, signature |
| 90 | 6.00 | 4.68 | 3.60 | None |
| 35 | 6.95 | 3.96 | 2.52 | None |
| 91 | 7.00 | 5.04 | 6.12 | Bill number, receipt, loading, discharge, pre-carriage, vessel |
| 37 | 8.01 | 2.52 | 2.52 | None |
| 4 | 9.00 | 1.80 | 2.34 | None |
| 3 | 10.00 | 3.24 | 3.24 | None |

A 5 pt cohort accounts for more than half the eligible source pages. Sampling it by raw page frequency worsened the matched-size experiment. Casing also carries evidence. Ninety of 91 pages with the common centered route convention were predominantly uppercase. Hence the final choice of cluster-balanced sampling, conditional on stationery casing. In a preliminary comparison on 147 archived cases, page-frequency sampling moved the median same-role and same-words em ratio from 0.903 to 0.857. Cluster weighting alone yielded 0.992 and cluster weighting with casing also yielded 0.992. The latter improved the party-heading absolute log error from 0.218 to 0.187 versus cluster weighting alone. This was development model selection. These synthetic replays are unsuitable as an independent final transfer estimate.

## Runtime contract

[clerk.py](../../src/document_ocr/synthesis/flow_v8/clerk.py) accepts `measured_print=True` with an explicit stationery profile. The protocol is `native_cover_print_v1`. Its RNG is keyed to the stable profile ID with its own namespace. Casing selects the supported observations. The same edition receives the same treatment across shipments and retries. The published aggregates contain no copied source wording or identifying keys. The existing Clerk typography draws remain in the entry pipeline.

- For ordinary above headings, reserve the measured horizontal inset independently from the body origin. Use symmetric slots for centered headings. If space is tight, reclaim excess left padding before compression. Honor existing minimum clearances, height-dependent padding limits and the 4.6 pt ordinary floor. Preserve the existing signature exception. For an otherwise unprintable compact heading solve for the largest feasible two-decimal font size at the existing minimum horizontal scale. A first pass without this step lost two small reference cells. The final pass lost none of the previously printed cells in the measured scope.
- Explicit inline cells retain their allocation and preflight against the value. The nominal size comes from the edition with the inline height limit. A synthetic random inline override cannot replace a centered above label. The compact check is calculated per cell even for caption overrides so that it cannot inherit the prior cell’s decision.
- Cargo column headings start from the same em as the cover. The existing table fitter still owns fit, shortening and header-dependent units. Freight, title, legal text, logos, unsupported roles, rider conventions and entered text keep their separate behavior. Registered top and left points are targets. For example, a requested 6.12 pt top gap is constrained by the existing maximum of 3.2 pt and can be smaller on short cells.
- `clerk_meta.measured_print` records nominal settings and requested center roles. Its cover caption records identify the region and role, scope, actual alignment, font and slot offsets. Null metrics identify a requested but unprinted heading. Slot offsets refer to the layout rectangle. Ink offsets are measured separately. Cover retries replace their records.

## Isolating print from layout and bank changes

I replayed the 149 archived complete synthetic packets using the frozen pre-change code and the same code with only the print implementation. I kept scenarios, seeds, profile assignment, geometry, fonts, validation and the extra-rider callback fixed. Where an archived packet lacked the requested additional sheet, I used the pinned V8.3 CPU continuation sampler with the existing 24 steps. This was necessary on one case in both arms and a second case only in the measured arm. A separate disabled-arm check on the 148 cases fully recoverable from the baseline archive matched every bundle field exactly.

| Diagnostic | Prior | Measured |
| --- | ---: | ---: |
| Completed packets | 149 | 149 |
| Rendered pages | 358 | 358 |
| Ordinary heading sizes all within 2% of their page median | 4 | 84 |
| Cargo and ordinary heading medians within 2% | 21 | 146 |
| Clear center evidence on short headings | 0 / 2,185 | 65 / 2,166 |
| Printed ordinary and cargo heading regions | 2,428 | 2,439 |
| Text and rule dark pixel intersections on filled pages | 0 | 0 |

All 149 targets agreed. One packet gained a page and one lost a page. Eleven previously missing region captions printed, zero formerly printed regions disappeared, and nine common regions changed heading wording through existing fitting alternatives. Eight ordinary requests still lacked printable headings. The collision test rasterized rules and text separately through PDFium at 200 dpi and intersected pixels below 145 gray. This detects stroke contacts in these renders. It does not certify OCR readability or all possible text-text overlaps.

Source heading uniformity was 295/551. The new 84/149 is close. Cargo size agreement was 69/81 in the earlier source comparison. The new 146/149 may coordinate those headings too tightly. Geometric center evidence was 689/4,942 on the wider source screen, so 65/2,166 leaves a sizeable gap. The source comparison used observed OCR extents and the vector screen used placed text extents, with independent raster confirmation of the newly centered cases. The counting surfaces differ.

## Physical measurement on identical words

For the figures below both synthetic arms must print the same eligible word group in the same role and cell and have usable raster measurements. For the reference, use the median among real exact-word, exact-role non-centered matches in the 551-cover training study. Keep a measurement only where both synthetic observations and the source support it. Each number is the median of paired synthetic/real ratios. A value of 1 means parity on this statistic. It does not imply matching distributions.

| Measurement | Pairs | Prior | Measured |
| --- | ---: | ---: | ---: |
| Lateral ink clearance | 609 | 0.636 | 0.999 |
| Vertical ink clearance | 847 | 0.636 | 0.637 |
| Ink width | 1,005 | 0.885 | 0.958 |
| Ink height | 1,005 | 0.899 | 0.928 |
| Dark ink area | 1,005 | 0.693 | 0.785 |
| Ink mass per unit width | 1,005 | 0.789 | 0.824 |
| Native em | 1,005 | 0.912 | 1.000 |
| Party heading width | 226 | 0.776 | 0.897 |
| Party heading em | 226 | 0.795 | 0.927 |
| Route heading width | 341 | 1.099 | 1.075 |

These gains are concentrated. Mean absolute log width error for the same pairs was 0.233 then 0.235 overall, 0.264 then 0.213 for party headings and 0.176 then 0.213 for routes. Similar medians can hide too much spread. Neither the stroke thickness distribution nor the top gap is resolved by this change.

## Route diagnosis and rejected adjustment

The apparent direction of the route-size bias depends on how repeated real forms are counted. The same 341 synthetic cells have 19 distinct matched word-and-role combinations. Giving every matching page equal weight produces a median reference of 5.002 pt. Taking a median within visual cluster and then across clusters produces 6.953 pt. At that weighting the signed width ratio changes from 0.865 to 0.898. The absolute log width error still increases from 0.176 to 0.194. A width error measured against one “typical” form therefore should not be used to set a scale correction by itself.

The real route heading median was within 2% of its own page’s overall ordinary heading median on 538/550 source covers with route observations. An independently shrunken route font would contradict that convention. The more diagnostic quantity is em divided by available cell height. Among individually matched real route observations its 10th, 50th and 90th percentiles were 0.200, 0.228, 0.275. Synthetic values were 0.157, 0.222, 0.322 before and 0.156, 0.233, 0.340 after. The central size aligns better, yet the extreme ratios broaden. The real form author appears to size these cells in concert with the print, while the intervention leaves the original cells fixed.

I tested a local cap without applying it to the release. On each of 84 held-out source clusters, I estimated the 75th percentile of the route-em to median-route-height ratio from the remaining clusters. I integrated log error over the casing-conditioned distribution of available em sizes using one vote per training cluster. Capping the sampled size by this fraction of the available height lowered cluster-average absolute log error from 0.219 to 0.184, but introduced signed log bias of −0.093. The in-sample 75th percentile was 0.2593. On 147 archived packets this experimental cap moved the median matched vector-em ratio from 1.110 to 1.000 while reducing internally consistent pages from 84 to 56. This trade-off fails the joint objective. A better experiment would condition the **edition and cell heights together** before issuing a packet and test the conditional distributions on unseen form families. The active implementation leaves the cap out.

## Validation and cost

[Dedicated tests](../../tests/test_flow_v8_printed_type.py) exercise stable binding, bad inputs, required profiles, centered and left print at the actual PDF text origin, explicit inline treatment, narrow-cell recovery and deterministic replay. The combined printing, stationery, table, routing, metrics and fact-delivery suite passed 122 tests. Ruff passed for the two implementation files and the new tests.

The isolated benchmark used one CPU thread, preloaded scenarios and packets, a warm pass, seven alternating repetitions per arm, and full geometry and conservation validation. It excludes sampling, disk I/O, rasterization, OCR and the two packets requiring new continuation samples. Median CPU time for the common 147 cases was 1.614 s before and 1.635 s with print enabled, about 0.14 ms more per packet. Disabled mode was 1.565 s. Wall times were 1.614, 1.636 and 1.565 s respectively. The shared process peak was 637,288 KiB throughout including imports and resident fixtures. Separate archive replays with the full returned bundles retained peaked at 658,324 KiB and 658,524 KiB. Profiling showed 6.93 versus 6.95 million calls, with width measurement and wrapping dominating as before. This adds a small print and audit cost.

Private reproducibility files include the calibration, optical measurement, prior reconstruction, source split check, paired replay, CPU continuation, actual physical raster check, cluster holdout diagnostic and private cap experiment. No real text or identifying page keys are needed at generation time. These measurements establish print effects under paired conditions. They do not establish improvement in downstream extraction.

## Combined packet check

I repeated the physical audit on the integrated 150-case generation. It used the final compiled Stage B dataset, revised form assignment and measured print. The verification of membership, isolation and split groups also passes for this final compilation. All 149 cases present in the original comparison have the same seed, scenario, document ID and target in the combined arm. Only 92 retain exactly the same cover regions and nine the same stationery profile ID. This is a systems comparison. The earlier paired print experiment isolates the intervention.

- All 150 print settings match their edition and casing. All 3,015 non-null caption receipts identify a corresponding blank heading of the recorded size and alignment. The 361 filled pages contain no dark text/rule pixel intersections under the 200 dpi test.
- Sixty-four of 150 covers have uniform ordinary sizes under the 2% test. In 145/150 the cargo heading median also matches. Sixty-nine of 2,215 eligible headings meet the center criterion, on 14 covers. The old 149-case run had 4 uniform covers, 21 with cargo agreement and no centered ordinary headings.
- Among 351 shared case and region matches with identical local role/word references, the median ink-width ratio moves from 0.887 to 0.999 and ink-area ratio from 0.686 to 0.872. The 242 with usable lateral rules move from 0.777 to 0.999. The 317 with usable top rules move from 0.637 to 0.700. Among 56 party matches the width ratio moves from 0.736 to 0.902. Among 144 route matches it moves from 1.138 to 1.148 and the absolute log width error grows from 0.183 to 0.241. The available measurements still show a route-specific gap.
- Fourteen requested in-scope headings lack printable output. Another 51 are outside the measured typography study. I replayed the same integrated packets with measured print disabled. On the 149 packets whose archived rider supply allowed this direct check, 2,296 in-scope headings remained available, eleven additional headings printed in measured mode and none were lost. The 14 missing headings also fail in the control. Their eight affected forms reproduce exactly on re-enabling measured print. One other control needed a rider beyond the archive and is outside this count.
- Twelve of those 14 cells are only 11.36–11.72 pt high. The above branch requires at least 11.77 pt here, comprising a 4.6 pt font at 0.95 of the em, the 1.40 pt top allowance, 1.60 pt lower padding and 4.40 pt reserved for entry. The remaining two are 27.53 and 31.56 pt reference cells. This is a concrete conflict between form capacity and a requested heading. It belongs in the blank-form capacity check even when the shipment happens to leave a field empty.
