# Cargo observations and the envelope of a heading and writing area

[Return to the layout experiments](../r38-flow-v7-supervision-and-layout-experiments-2026-12-24.md) · [Original audit](../r38-flow-v7-post-training-second-audit-2026-12-24.md)

## Scope and recommendation

This is an offline sensitivity analysis of released first pages. No new approval, label, negative observation, split, or training permission follows. There is useful evidence for a derived extent of **already positioned** cargo regions. The additional yield from withheld regions is small and concentrated. There is no basis for treating missing regions as absent or for using an outline to fill in individual cells.

I replayed the pinned V2 fields and cargo reviews against the historical source, measurements and local observations. I used the Run 6 split by isolation group. Of 1,649 released covers, 1,553 are in training, 90 in validation and six in neither of those splits. Training has 354 development and 1,199 known-form covers. Counts below are covers unless explicitly labeled as instances. Group counts in different rows overlap.

## Derived observations from issued fields

| Distinct role condition | Train | Groups | Largest group | Development | Validation | Validation groups |
|---|---:|---:|---:|---:|---:|---:|
| One issued cargo heading and one issued body | 553 | 114 | 329 | 135 | 28 | 19 |
| Heading top and body bottom issued | 406 | 94 | 230 | 117 | 25 | 16 |
| Both complete boxes issued | 392 | 91 | 221 | 115 | 25 | 16 |
| Both boxes, identical left and right limits, touching vertically | 259 | 65 | 134 | 90 | 19 | 12 |

For both complete boxes, take the componentwise minima and maxima of the two rectangles. In all 392 training and 25 validation examples the heading sits above the body, their horizontal intervals overlap, and neither the children nor the derived envelope overlap another **fully issued** nonmember rectangle by positive area. This test cannot see masked neighbors. In training, 25 pairs have a gap, 116 have unequal horizontal limits, and 133 have either issue. Only 259 reconstruct a gapless rectangular partition at the exact recorded coordinates. Even there the calculation establishes no visible wall.

The 14 extra training cases with top and bottom but incomplete boxes span five groups. Preserve those endpoints separately and leave unknown edges masked. A derived envelope describes the two issued regions only. It cannot certify complete cargo content, inclusion of all equipment rows, ownership of intervening space, or a new training example independent of its two inputs.

## Checks against older reads

The earlier inventory pilot intersects the current folds on 48 covers in 48 groups, 37 training and 11 validation. Two blind visual count readings cover 18 of them. They agree on one heading and one body on 14 training and three validation covers. On the other validation cover only the body count is agreed. Both compact and detailed inventory calls individually match all 17 agreed pairs. The historical proposal matches 16. Ten of the 14 agreed training examples have a wholly masked body. Only one of the 17 is in the later withheld cargo cohort, so this is evidence for selective missingness, with very little direct evidence about the hardest cases.

Among these 48 covers, 11 have both a single pair in the detailed unmarked inventory and both issued boxes. Using the same normalized frame, median intersection over union in the nine training cases is 0.821 for the heading, 0.951 for the body and 0.953 for the enclosing rectangle. At a descriptive threshold of 0.90 the counts are 2, 7 and 9 of 9 respectively. In validation the counts are 1, 1 and 1 of 2. A small or shifted internal seam hurts a thin heading much more than it hurts the envelope. These are agreements between observations on selected positives, with no estimate of specificity.

## Why a broader label recovers little from the withheld set

The original training proposals have 1,578 cargo bodies. In the released fields 427 have complete boxes, eight have some coordinates, three only bounds without coordinates, 115 type only, 998 are wholly masked and 27 are outside the issued inventory. For a uniquely proposed heading and body on the same cover, 392 of 1,481 training covers have both complete. Of the 1,089 incomplete covers in 205 groups, 907 have a wholly masked body. Multiple proposals require distinct instance resolution and were left out of the parent probe.

The two targeted readings covered 386 selected cases in 95 groups. One unmarked crop enumerated the native OCR indices for each role. A marked read tested the assigned sets and extents. They use the same model. The marked read does not supply independent coordinates. The original process granted 55 allocations and 16 type-only reviews. The table compares the remaining 297 cases with the 18 positive controls already positioned before review.

| Agreement test | Positive controls | Withheld, both folds | Withheld, train only |
|---|---:|---:|---:|
| Compared | 18 | 297 | 284 |
| Unmarked exact partition | 16 | 169 | 161 |
| Marked both complete and exact | 17 | 251 | 240 |
| Both and same separator | 14 | 115 | 107 |
| Both without requiring same separator | 15 | 164 | 156 |
| Both with combined OCR membership only | 15 | 166 | 158 |

Comparing sorted combined lists preserves repetitions. Relaxing the partition buys two extra cases. Neither survives the exterior screen. The marked reading alone affirms substantially more cases than the unmarked reconstruction. The positive controls show missed agreement even on known pairs and cannot calibrate false positives.

I replayed the original scope, history and fixed-heading and entered-body anchor checks. For an exploratory envelope I ignored the inferred internal cut, while retaining disjoint proposed regions, consistency with issued coordinates and column starts, ownership checks before and after other allocations, containment of native detections and polygons, no foreign intersection, and no competing compartment. Top and bottom, then the lateral sides of both regions, were checked under the existing edge evidence criteria. This permits supported open sides. A separate narrower count excludes open or unpaired sides.

| Exploratory filter on incomplete training covers | Covers | Groups | Largest group | Wholly masked body |
|---|---:|---:|---:|---:|
| Scope, history and anchors using original ownership | 387 | 82 | 256 | 276 |
| Isolated proposal and consistent references | 227 | 43 | 156 | 141 |
| Full containment and vertical exterior | 116 | 26 | 82 | 66 |
| Also lateral exterior | 90 | 23 | 59 | 52 |
| Also withheld without grant and both reads agree on combined membership | 46 | 18 | 25 | 28 |

These are hypothetical screens, without new permissions. Earlier checks of the 46 found 23 visually clear, eight ambiguous panels, two uncertain extents and 13 unchecked. I mixed 91 cropped outlines in randomized order with outcomes hidden. This included all 57 no-grant vertical candidates across both folds, 18 controls, five type-only cases and 11 unreviewed training cases. I flagged nested or competing panels, dense spanning legal matter, adjacent equipment schedules with unclear limits and uncertain alignment. I retained all prior vetoes. Five of the 13 unchecked training outlines in the last row raised new concerns. Six of 18 controls also raised a concern for the broader reading. A control can have two valid children while a larger enclosure is debatable. This second look used thumbnails and the same analyst as an earlier review. It is a veto screen, without independent adjudication.

## Incremental yield and risk

Among the 46 withheld training candidates with the exterior checks, 15 raised a prior or fresh visual concern. **31 in nine groups** remain as a ceiling for further review, with only four development covers and 27 known-form. All 31 retain the original two-way partition agreement when the divider is ignored. Additional replay checked the original bindings, no restriction or outstanding side conflict, issued types, native bounds and column starts inside both spans.

- 22 of 31 belong to one group. Only five come from groups without a complete issued pair. Only 18 have a wholly masked body. Of the rest, ten already have the heading box and the body type, and three have both types. The other two validation candidates remain separate.
- On 21 of 31, the readings disagree on whether the internal separator is a rule or whitespace. On eight, neither separator passes the physical test. On two, both readings say rule and the physical check supports only space. These two examples directly contradict any assumption that two matching model answers establish a seam.
- 29 of 31 have paired or corroborated closing evidence at top and bottom. Only six in five groups retain measured evidence for all exterior sides, with three wholly masked bodies. Requiring exact flush geometry as well leaves three in three groups. These stricter counts are sensitivity tests, with no assertion of physical ownership.
- If only the vertical extent is sought, the analogous ceiling is 39 in nine groups, including 24 wholly masked bodies. This count includes the 31. Five separate type-only cases pass the vertical screen but fail the lateral screen. Eleven cases without paired reviews pass the initial vertical screen. They have no matching second set of reviews and cannot borrow agreement from other pages.

The most defensible experiment would keep derived extents separate, honor the exact masks, and benchmark on group-held-out existing pairs. For additional evidence prioritize unusual groups and direct, independent readings of the enclosing area, with negative examples containing competing tables. Do not infer the internal seam, borders, extra assignments, absence, or complete occupancy from an outline. No answer in this audit establishes the false-positive rate of new supervision.

