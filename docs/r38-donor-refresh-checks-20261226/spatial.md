# Where the missing text is, and what the model sees

[Main findings](../r38-where-synthesis-differs-and-donor-refresh-2026-12-26.md) · [Evidence and replay](replay.md)

[Interactive cover comparison](map.html) · [Earlier encoder replay and coverage](../r38-realism-and-r34v2-checks-20261226/inputs.md) · [Earlier visual gallery notes](../r38-realism-and-r34v2-checks-20261226/visual.md)

## Two separate problems on one page

The top right of a synthetic cover has too few OCR regions. Across the next band down, the count is much closer and the regions carry substantially less information. Even where the total token share looks close, text has shifted towards the left. A single whole-page density knob cannot address these together.

| Standardized per cover | Val + Ext | R34 real | R34 templates in proposed original bank | Phase 4 | C | D | C Egypt | D Egypt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| OCR regions | 111.5 | 115.3 | 123.7 | 99.5 | 98.3 | 98.4 | 96.4 | 98.1 |
| ASCII letters and digits | 2,899 | 3,272 | 3,895 | 2,535 | 2,360 | 2,350 | 2,312 | 2,420 |
| Of which in regions at least 35 long | 1,608 | 1,980 | 2,537 | 1,321 | 1,160 | 1,148 | 1,120 | 1,214 |
| Upper right regions | 26.7 | 27.4 | 29.5 | 20.4 | 19.1 | 19.1 | 19.1 | 19.1 |
| Upper right letters and digits | 625 | 720 | 951 | 514 | 432 | 437 | 417 | 434 |
| Upper right digits alone | 59.7 | 56.2 | 57.7 | 28.8 | 28.4 | 28.8 | 29.8 | 30.7 |
| 50–75% height, letters and digits | 648 | 719 | 942 | 492 | 462 | 457 | 445 | 498 |

The populations start with 149 references, 600 historical real, **3,355 descendants of 141 parents** in the original feasibility draw, and 1,488 each for P, C and D. The Egyptian subsets use the recorded `egypt_acid` corridor, 332 C and 349 D. I took the mean within each joint (one, two, 3+ pages) × (zero, one, 2+ equipment) bin, then applied the real reference frequencies. In row-major order those frequencies are 14, 34, 12, 5, 27, 23, 1, 14 and 19. The one 3+ page bill with zero equipment is outside historical support. It is excluded from all standardized summaries, leaving 148. All other bins have positive support. This controls coarse document complexity. It leaves carrier, country, content, form family, label policy, page roles, scan quality and differences within bins uncontrolled. Counts from the full evaluation job always include all 149.

Upper right means x ≥ .5 and y < .5. I assigned each raw OCR region wholly to the normalized cell containing its center. For the other three disjoint areas, upper left is the other half of the top, the body spans y from .5 to .75 and the foot covers the last quarter. A wide region crossing a boundary contributes to just one cell. The token comparison below uses individual interpolated positions. The 35-character split is descriptive and precludes using long region count as a training acceptance rule.

* **Top right.** C lacks 7.6 regions, about 193 characters and 31 digits here. Per-region content is 23.4 real vs 22.6 C. In every one of the eight supported page/equipment groups both C and D have fewer regions, fewer alphanumerics and fewer digits than real. Splitting Val and Ext and standardizing to each separately gives C shortfalls of 217 and 177 alphanumerics respectively, D 209 and 174. This is the most consistent localization.
* **Body.** C lacks just 1.5 of the 24.1 regions, but 186 alphanumerics. Per-region content falls from 26.9 to 20.4. In regions ≥35 characters the shortfall is 167. In four of eight bins C actually has as many or more regions. D is short by 191 alphanumerics with 1.9 fewer regions. Test row composition, qualified declarations, remarks, long-line packing and continuation policy here. A missing multi-field block and a line cut into too many pieces need different remedies.
* **Upper left and foot.** Upper left has 692 vs 571 characters in C and 584 in D. Footer averages are 934 vs 895 and 872. Region counts at the foot are already near real, 23.7 vs 24.2 and 24.0. Generic footer padding would miss most of the gap.
* **Sensitivity.** The whole-cover C deficit is 880 against Val and 308 against the supported Ext subset. Historical real is only 8 above Val but 622 above supported Ext. The reference populations are quite different. Driving every form to a pooled average would suppress genuine variation. The Egyptian slice still shows the upper-right deficit. No conclusion about actual UAE traffic follows from an Egyptian reference set.

## Is the model seeing fewer answer characters?

I normalized each OCR region and selected target string to uppercase A–Z and digits. I marked an OCR character once if it belonged to any six-character substring of that region and a selected answer string. I repeated with ten. Matches cannot cross region or leaf boundaries. The selection in `bands.py` skips numeric leaves, short values, listed categorical paths and uppercase underscored codes outside descriptions. It includes names, addresses, identifiers and narrative strings. Any repeated match counts on each appearance. Totals below use unrounded underlying cell counts.

| Per cover | Real | Phase 4 | C | D |
|---|---:|---:|---:|---:|
| Inside the six-character matches | 569 | 555 | 570 | 565 |
| Outside them | 2,330 | 1,980 | 1,789 | 1,786 |
| Inside the ten-character matches | 447 | 451 | 461 | 456 |
| Outside them | 2,452 | 2,084 | 1,898 | 1,894 |

C is short by about **540** characters in total. The six-character matched portion is actually 1–2 characters larger. With ten the result is similar. Val and Ext show opposite small changes in the matched portion, +28 and −17 for C. The answer mix is different even at six. For example, on the top right the ordinary party-string bucket averages about 62 real and 31 C, while in the upper left it is approximately 230 and 232. The allocation of a repeated matching string between buckets depends on a deterministic priority order, so I would use the union first.

This is an overlap test. It cannot certify evidence or estimate a boilerplate fraction. Unmatched text includes short and numeric facts, captions, units, nearby distractors, source-only statements, split or misrecognized fields, and genuine terms. Repeated answers, common words and a substring inside another entity can inflate overlap. Old targets have fewer fields, so cross-generation matched fractions are particularly sensitive to policy. In C about 448 of the 540 missing characters are accounted for by the difference in long-region totals. This decomposition overlaps the string test. Adding the two deficits together would double count.

I also counted the alphanumeric lengths of whole regions containing broad word-boundary cues, allowing overlap. Upper-right regions with office/contact cues contribute 84 real vs 33 C and 33 D. Reference cues give 154 vs 87 and 92, appendix cues 36 vs 1 and 1, obligation cues 142 vs 96 and 97. Regions with five or more digits contribute 97 vs 41 and 42. The body cargo-cue totals are 207 vs 113 and 112. These groups direct inspection. Words like “see”, “delivery” and “total” have multiple uses. They cannot decide what text should be generated or which role it owns.

**Implementation implication.** Record the intended and actual content by block and compare (1) planned disclosure and fixed text, (2) available width, glyph runs and positioned lines, (3) OCR boxes and reading order, (4) clipped, tokenized observation. Match tracks by source span IDs and physical overlap. On upper-right forms test office, reference and rider-link occupancy before adjusting font sizes. In the body test combined/dedicated column roles, multi-line row grouping and overflow before adding clauses. Hold the other layers fixed, then check joint output. A missing planned block belongs to the form or disclosure decision. An existing block disappearing during packing belongs to fit and pagination. A rendered block missing after observation belongs to OCR or clipping. None should be “fixed” by inserting numbers to meet an aggregate count.

## Position in the actual KIE representation

I used the archived tokenized/replayed feature views. Retain spatial roles 3–6 on page 1, take token center fields 4 and 5, reverse the square-root frequency transform on the 768 position × token-class coordinates starting at 620, and sum over the six classes and adjacent 2 × 2 cells. I checked the page and equipment bins against the OCR records and each reconstructed cover mass against one. Cells now represent a 4 × 4 page. Standardize the per-cover shares as above. Total variation in percentage points is half the sum of absolute differences between the two 16-cell means.

| View | Upper left | Upper right | Body | Foot | Total variation from real |
|---|---:|---:|---:|---:|---:|
| Real | 29.6 | 23.2 | 23.1 | 24.2 | 0 |
| Historical real | 28.4 | 22.7 | 22.7 | 26.1 | 2.92 |
| Historical template subset | 25.4 | 25.2 | 24.6 | 24.8 | 4.85 |
| Phase 4 | 30.8 | 18.5 | 21.4 | 29.3 | 11.56 |
| C | 32.4 | 17.4 | 22.9 | 27.2 | 11.81 |
| D | 33.4 | 17.8 | 22.2 | 26.6 | 12.11 |

The body has a near-real share overall. Its leftmost quarter carries 5.2% of real cover tokens and 9.0% / 9.1% in C/D. The same leftmost quarter at the foot carries 5.6% vs 8.5% / 8.4%. This makes the univariate whole-body share misleading. The old templates have a much closer spatial profile while overshooting absolute volume by almost a thousand characters. Matching either statistic alone can select the wrong generator.

## Can this replace an extractor trial?

I tested the proxy against observed changes in results. For every real bill, take the mean of the top five cosine similarities to each run's training files using the **full document** position × token class and boundary × token class features (slots 620 onward). Take differences between runs on each bill. Correlate with that bill's change in mean component F1, using ranks with ties. I used the preserved scoring arrays from the [Phase 5 review](../r38-flow-v8-phase5-independent-review-2026-12-26.md) and recovered the reported pooled scores first. The per-bill ratio uses zero for an undefined component. This diagnostic treats bills equally. The official metric pools counts first.

| Comparison | All 149 | Val | Ext | After centering both changes within page × equipment bin |
|---|---:|---:|---:|---:|
| C minus Phase 4 | .12 | .25 | .03 | .11 |
| D minus C | −.03 | .14 | −.15 | −.06 |

In C the pooled score for real bills above the median similarity is .743 and the remainder .737. The correlations are exploratory, depend on the representation and 1,488 candidates per run, and include correlated bills and parser failures. They argue against converting a distance improvement to an F1 prediction. They do not disprove a role for layout. Use these maps to locate and verify corrections. Use controlled extraction for the eventual ranking.
