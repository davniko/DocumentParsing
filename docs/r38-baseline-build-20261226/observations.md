# What the extractor receives

## Three different comparisons

**1. Are the model inputs closer to real documents?** The reference is the 149 real observations from the fixed Val and Ext panels, combined only for this descriptive input measurement. C is archived Phase 5, D is the following archived V8.1 Stage 3 arm. I used stored inputs. Later clerk revisions are outside this comparison. The donor benchmark uses native OCR with edited text and actual positions. It does not go through a new round of camera noise or recognition. A visual judgment of raster quality would miss that distinction.

**2. Is an advantage due only to the 53 direct records?** I reran the measurement excluding those observations before drawing equal-sized panels. Common structure from the donors can remain. The exclusion is a measurement of support, with no change to the actual benchmark.

**3. What did the Flow-guided physical movement itself add?** For each of the 794 moved shipments, I recovered the exact parent fill in the disjoint reserve before applying the solver. Each joint comparison uses the same documents, same target, same textual order, same page counts and fixed paired random draws. This removes the change of shipment mix that contaminates a comparison of the 641 native examples against the other 794.

## Protocol

The private `analysis/geometry.py` loads the earlier frozen measurement code by digest. It realigns all 1,488 training documents using the actual tokenizer and spatial transformation, with no cuts accepted. It checks every sequence against the new preflight digest covering IDs, attention, page indices, roles and float32 position features. The archived reference arrays are from the [prior measurement](../r38-where-synthesis-differs-and-donor-refresh-2026-12-26.md). The external historical control removes all 200 runtime identities from the 600 earlier training documents. It is a diagnostic group of 400, with possible shared templates and prior project exposure.

1. For each bill, represent only OCR-bearing tokens. Keep cover and later-page channels separate. Compute the full packet view and a second cover-only view. Use square-root frequency features. Record position in an 8 × 8 grid, width and height in a 12 × 12 grid, signed local moves with seven bins per axis and a binary break feature, and four token roles. The six character classes distinguish empty after prefix removal, digits, uppercase alphabetic, other alphabetic, non-alphanumeric and remaining mixed tokens.
2. Report five cosine neighborhoods. Positions and dimensions together give geometry. Order uses the local moves and token roles. Shape uses character class crossed with position and with token role. Positions and dimensions are also measured separately. Shape is a rough view of where different kinds of text occur. It does not measure meaning, ownership, the semantic accuracy of a target, or the trained network's response.
3. For each of the 149 reference bills, compute the similarity to its third-closest **other** real bill. A candidate covers a reference if it is strictly closer than that threshold. For each comparison, draw equal numbers without replacement within the Cartesian product of 1, 2 and 3+ pages with 0, 1 and 2+ equipment IDs. Use the smallest available count across the compared sources in each stratum. A match can come from anywhere in the resulting equal-size draw. This controls the supply on these two axes. It does not pair shipment facts or force neighbors to share strata.
4. Repeat 300 times with seed 20261226. Report medians across draws. The main panel uses **148 per source**. There is no three-or-more-page zero-equipment counterpart for one real example. Adding native, positioned and historical subgroups changes the available minima. In the separate arm comparison, 144 examples per source are available. These percentages depend on this protocol. There is no universal threshold. Intervals across draws describe sensitivity to candidate supply. They are not confidence intervals for downstream accuracy.

## Results at common supply

| Cover view, median coverage | C | D | Updated donor mix | Donor mix excluding 53 direct |
|---|---:|---:|---:|---:|
| Geometry | 48.65% | 43.92% | 62.16% | 59.46% |
| Order | 60.14% | 61.49% | 67.57% | 66.22% |
| Shape with position and role | 28.38% | 25.00% | 64.19% | 61.49% |
| Position | 37.16% | 32.77% | 77.03% | 75.68% |
| Width and height | 73.65% | 71.62% | 53.38% | 49.32% |

| Full packet, median coverage | C | D | Updated donor mix | Donor mix excluding 53 direct |
|---|---:|---:|---:|---:|
| Geometry | 54.73% | 54.05% | 62.84% | 60.81% |
| Order | 60.81% | 60.14% | 60.14% | 58.78% |
| Shape with position and role | 31.08% | 29.05% | 60.14% | 58.11% |
| Position | 38.51% | 37.16% | 72.30% | 71.62% |
| Width and height | 76.35% | 72.30% | 50.68% | 48.65% |

| Median of document medians | Real | C | D | Updated donor mix |
|---|---:|---:|---:|---:|
| Source tokens | 1,609 | 1,254.5 | 1,266 | 1,761 |
| Cover tokens | 1,143.5 | 943.25 | 941 | 1,420.75 |
| Cover regions | 110 | 98 | 98 | 119 |

The modern synthetic arm often has fewer tokens and regions than the real sample. The donor mix overshoots, especially on the cover. Its strongest advantage is where the text is and what classes of tokens occur there. C has a large advantage on observed token dimensions. Order on full documents shows little advantage for either. The earlier real training control covers 84.72% geometry and 88.19% shape in the separate 144-example cover comparison, well above the donor values of 61.81% and 64.58% on that same comparison. The gap to other real material remains substantial. No combined score should hide the reversal on dimensions.

## Same-shipment experiment

The paired analysis verifies all 794 identical targets and unchanged joined raw text, per-page counts and token lengths. The independent physical audit additionally checks every text by page and index. Before and after have median 1,828 source tokens, 1,413 cover tokens and 121 cover regions. The following deltas are medians of **paired** differences in percentage points. The difference of independently calculated medians can differ. The 5th–95th percentiles refer to the 300 paired draws.

| View | Before, median % | After, median % | Paired median change | Central 90% of changes |
|---|---:|---:|---:|---:|
| Cover geometry | 54.73 | 53.38 | −0.68 | −4.05 to +2.70 |
| Cover order | 61.49 | 60.81 | −0.68 | −4.73 to +2.03 |
| Cover shape | 59.46 | 59.46 | +0.68 | −4.73 to +5.41 |
| Cover position | 72.97 | 73.65 | +0.68 | −3.38 to +5.41 |
| Cover dimensions | 47.30 | 47.30 | 0 | 0 to 0 |
| Full geometry | 55.41 | 54.73 | −0.68 | −3.38 to +1.35 |
| Full order | 54.73 | 54.05 | −0.68 | −3.38 to +2.70 |
| Full shape | 56.08 | 57.09 | +0.68 | −2.70 to +4.05 |
| Full position | 68.92 | 67.57 | −0.68 | −4.05 to +2.03 |
| Full dimensions | 43.92 | 43.92 | 0 | 0 to 0 |

An important change from [candidate 10](placement10.md) is that the earlier apparent cover shape benefit of motion no longer looks consistent. In that earlier 147-example matched panel, the paired median was +4.76 points, with the central 90% from +1.36 to +8.20. The broader donor population and new allocation changed both candidate support and layout requests. Neither run supports relying on displacement to correct the spatial distribution. The new [physical measurements](placement.md) show real movement and common footprints. The matched evidence indicates that most of the measured advantage over C was already present **before** moving the text.

## What this tells the synthesis team

* Preserve C's relative strength in text dimensions while testing jointly generated field arrangements, variable line counts, reading order, local density, actual mention lengths and neighboring information. A global increase in font size or a blanket expansion of regions has no basis in these measurements.
* Start with value-bearing blocks, the commercial declarations and the interruptions around them. Preserve where a value is printed relative to its heading and competitors. Test per-family variation in packing multiple values into a line or separating them over lines. Measure the result at fixed facts after actual Paddle OCR. Earning a small change in average coordinates on its own is weak evidence.
* Compare page counts, empty rows and print density before pooling. Distinguish moving existing regions from creating realistic variations in segmentation. Preserving every original size in this experiment forces every dimension delta to zero. A different learned generator could change it.
* The [paired clerk audit](pair.md) also demonstrates semantic errors that a geometry metric cannot detect. A wrong package noun can leave the entire numeric count intact. Keep row meaning and ownership checks independent from the geometric measurements.

These are priorities derived from measured differences. The effect on trained KIE accuracy is unknown. In particular, the three measurements use real evaluation inputs for diagnosis. They must not be interpreted as a fresh blind evaluation.
