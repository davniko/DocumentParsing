# Fresh-panel geometry and repeated headings

27 December 2026

**The 78 strict overlap flags are rounding effects. The 12 stepped-party flags combine several different phenomena.** Two of the six fully ruled covers show conspicuously awkward grids. The semi-ruled covers have no drawn vertical party divider to step. Their staggered text and band widths still deserve attention. A test of overlap cannot establish good form composition.

I examined all 149 retained raw production covers and the same 149 reference IDs from seed base 1743001. I checked the twelve flagged production covers in both the blank and the filled upper-page rasters, and compared the boxes, neighboring fields and actual vector rules. Sample numbers below are zero-based generation ordinals, independent of acceptance order.

## Positive area versus a visible overlap

The original diagnostic computes the normalized intersection area of every pair of active non-spacer rectangles. Its strict counter uses area greater than 10⁻⁸. A line extending across most of the page can pass that threshold when one endpoint misses a shared coordinate by a single representable increment.

| Test | Reference | Production |
|---|---:|---:|
| Positive-area pairs | 205 | 133 |
| Pairs over 10⁻⁸ | 107 | 78 |
| Covers affected by that strict threshold | 61 | 44 |
| Pairs over 10⁻⁴ | 0 | 0 |
| Maximum short side of any intersection in normalized units | 1.19209 × 10⁻⁷ | 1.19209 × 10⁻⁷ |
| Maximum short side in points, using each actual page size | .00010075 | .00010075 |
| Positive intersections whose opposing edges stay distinct after coordinate clustering | 0 | 0 |

All 133 production short sides were exactly one of 2⁻²³ through 2⁻²⁶. Of those, 130 were in Y and three in X. The maximum short side is about .00042 pixels at 300 dpi. I replayed the [border resolver's coordinate clustering](../../src/document_ocr/synthesis/flow_v8/physical_form.py#L1214) on the same active coordinates and frames for both builds. Every pair's opposed edges collapsed to the same coordinate, independent of whether the resolver chose to draw the edge.

The engineering conclusion rests on both the tiny physical dimensions and the shared output coordinates. A broad overlap waiver using the .0025 stroke-clustering tolerance would be several orders of magnitude larger and could hide real collisions. Retain the strict numerical count for auditing and report the maximum penetration in page units plus post-resolution intersections. These measurements address compartment boundaries. Glyphs, labels, table dividers and downstream OCR require their own checks.

## Classifying the stepped covers

The fresh-panel screen compares the first shipper and consignee if the vertical gap between them has magnitude at most .02. It flags their right edges if they differ by more than .015. This differs from the earlier solver test using a .032 range across three party roles on fixed real trees. The fresh screen does not ask whether a vertical line exists, the two rows touch, or the consignee shares a row with another party.

I matched the physical resolver's snapped coordinates to the actual emitted rules and measured vertical coverage on each side. All four of the fully ruled flags with a wall on both sides have complete coverage on both sides. Two flags have only one such wall. All six semi-ruled flags have zero coverage on each party's right edge. Semi-ruled upper vertical lines are [deliberately suppressed](../../src/document_ocr/synthesis/flow_v8/physical_form.py#L1341). The six fully ruled flagged IDs and their X coordinates are unchanged from the reference.

| Full grid | Right-edge difference in points | What was drawn | Judgment |
|---|---:|---|---|
| 009 | 43.53 | Three visibly different widths for shipper, consignee and notify. A separate reference panel floats to the right of the consignee. | Genuine irregular party spine. High priority for grid composition review. |
| 022 | 179.22 | Consignee and notify share the next row. No shipper wall at the measured right coordinate. | A split row under a wider row. Snapping the first two party widths would destroy the intended split. |
| 028 | 94.20 | Fully outlined shipper and consignee are separated vertically by 8.95 points. Their widths and the notify width differ markedly. An isolated narrow box sits to the right. | Awkward disconnected organization, even though no shared junction is broken. Review the grouping and empty box together. |
| 035 | 8.93 | Shipper has a right wall. Consignee has none. | Just above the geometric threshold. The problem visible here is a mixed open and enclosed form with unused space. |
| 098 | 38.93 | Shipper faces two administrative fields. Consignee and notify occupy the next row together. | A change of column split with two meaningful lower cells. Also inspect the repeated B/L number prompt. |
| 120 | 125.30 | Right side changes from voyage and B/L number to export references and a large open area. A real, connected step remains. | Large change, inside a coherent change of section. Its normalized width difference of .2105 exceeds the solver's default .20 party matching range on the output. The original unsolved cuts are unavailable here. |

All six passed production. The reference already displayed the same six, but 009 and 028 were outside the reference accepted subset. Comparing accepted-only galleries can therefore introduce visible defects previously hidden by filtering even when X geometry is unchanged.

| Semi-ruled | Difference in points | Accepted | Observation |
|---|---:|---|---|
| 001 | 85.60 | Yes | Consignee starts 98.33 points farther right than shipper and notify, with no adjacent upper left field explaining the indentation. A visible composition concern. |
| 092 | 44.46 | Yes | All party captions share the same left alignment. The right side opens near the title and references. |
| 110 | 70.11 | No | The logo and carrier details occupy the right. The reference used a different ordered role sequence, so attributing this to the changed X solver is unsupported. |
| 123 | 22.69 | Yes | Left alignment is stable and the carrier heading sits to the right. Two title compartments are visible elsewhere. |
| 126 | 21.69 | No | Common left alignment. The discrepancy was 48.89 points in the reference. There are also repeated B/L number and reference panels. |
| 137 | 169.00 | Yes | The logo and title occupy the upper left. Shipper starts 160.71 points to the right of consignee. A change in the left boundary explains most of the right-boundary shift. |

The five reference semi-ruled flags were 001, 092, 126, 128 and 137. In production 128 aligned exactly, while 110 and 123 crossed the threshold. In particular 123 changed from 6.57 to 22.69 points. The resulting 5/30 to 6/30 change mixes new draws and changed positions. Forcing upper vertical rules would alter the style and would not address the empty upper-left area in 001.

## How unusual are these layouts?

I applied the same two-role screen to the resolved V8.3 **source trees** before physical repair. The complete-pair column requires both roles and boxes to be granted. Page style uses the V2 value or the proposal as in the earlier source comparison. These controls describe the available compiled examples, including any selection or reconstruction biases. They cannot establish the true market frequency of a design.

| Population | Fully ruled | Semi-ruled |
|---|---:|---:|
| Training trees | 21/1,306 | 13/240 |
| Training, both complete | 9/810 | 7/157 |
| Validation trees | 1/47 | 2/45 |
| Validation, both complete | 0/28 | 2/23 |
| Generated reference | 6/115 | 5/30 |
| Generated production | 6/115 | 6/30 |

Among the stepped training pairs I found no left-edge displacement over .015 and no directly adjacent notify panel at the consignee's right within .015 and with more than .02 vertical overlap. That makes the frequency of these variants worth testing separately. It does not make the common split-row interpretation of 022 inherently invalid. Three of the nine complete stepped full-grid training pairs had a right-edge difference at least .21 with a shared vertical position within .0025, aligned left edges and no adjoining notify panel. A large step alone is poor grounds for deleting an example.

The [X solver](../../src/document_ocr/synthesis/flow_v8/physical_form.py#L601) operates on feasible internal cuts subject to same-parent collision checks, local evidence, distance limits and minimum widths. The archived packet stores the final boxes. It does not identify which union was skipped or why. A diagnosis of a particular rejected union requires the pre-solve tree and cuts, the eligible relations, proposal and rejection reasons. The most useful future test separates continuous fully ruled stacks, genuine side-by-side party layouts, detached groups, one-sided open cells and deliberate left shifts around branding. A blanket increase to the matching radius risks merging distinct columns.

## Repeated fields are a separate question

Review of 098, 123 and 126 prompted an independent count of repeated printed roles. Six production covers have two or more B/L number regions with printed captions and only one receiving an entered value. Five were accepted. Six have several printed title regions, five accepted. The reference counts were five B/L number covers and seven title covers. This predates the new solver.

The [Clerk](../../src/document_ocr/synthesis/flow_v8/clerk.py#L5571) consumes a role-bound payload once unless a region-specific binding is supplied. [Title rendering](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4776) occurs per region. A second B/L number prompt in 098 is left empty. In 123 separate title regions each receive a heading. The correct interpretation depends on whether each source instance represents a repeated field, a title and subtitle, or distinct references.

Across all 1,564 V8.3 training trees, 70 had multiple B/L number roles, 62 multiple title roles and 232 multiple other-reference roles. Only 6, 12 and 29 respectively had more than one such instance with both role and box granted. The observed proposal frequencies are plausible relative to this representation. Evidence for the right *behavior* of the repeated regions is much sparser. This is a question for the semantics and binding of individual occurrences. It does not establish a mislabeled shipment or justify dropping every repeated role.

Private reproductions are in `ancestry/fresh.py` for direct rectangle counts, `fresh3.py` for snapped vector support and accepted IDs, `fresh_real.py` for source controls and `fresh_repeat.py` for repeated roles, with logs. The corresponding internal raster inspection sheets are `focus.prod.full.png`, `focus.prod.semi.png`, `focus.entry.full.png` and `focus.entry.semi.png`. The two six-image panels follow the table orders left to right, then top to bottom. No generator, scorer or data set was edited.
