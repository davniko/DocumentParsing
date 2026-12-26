# How far can existing cover proposals take us?

[Return to the layout experiments](../r38-flow-v7-supervision-and-layout-experiments-2026-12-24.md) · [Original audit](../r38-flow-v7-post-training-second-audit-2026-12-24.md)

24 December 2026. Read-only R38 V2 diagnostic. All figures below are aggregate. This is a feasibility study of complete proposed scenes. No released label, permission, training split or model was changed.

## What is recoverable

On the exact 1,553 covers used for Flow training, 616 already pass a conservative geometry check when existing released coordinates take priority over the first proposal. Small constrained edits recover 92 more for **708 geometric candidates in 110 isolation groups**. The first proposed cells usually cover much of their enclosing frame. The main obstacle to using all proposals is the conflict between independently measured edges, neighboring cells and assigned OCR. The second obstacle is ambiguity over what the cells represent. Only 18 of 708 have a populated initial kind and matching original and second-reader role/kind comparisons on every region. These are geometric candidates for further review, with no presumption of complete inventory, label correctness, permission to copy a form, or writable capacity.

There are 1,924 authorized training and expansion cover sources. Four have no usable original proposal. The 1,920 with proposals contain 56,064 non-sidebar cells and 222,195 nonblank OCR lines assigned to them. I excluded sidebars and their 1,697 assigned lines from the main placement test, checked final intersections against unchanged sidebar rectangles separately and did not verify sidebar internals. Of those 1,920, 46 have initial transport marked other. They remain in the diagnostic denominator, with separate semantic screening. A measurement against a held source never releases it.

| Test at page level | All 1,924 | Original train 1,553 | Grouped internal validation 90 | Outside these splits 281 |
|---|---:|---:|---:|---:|
| Initial raw reader rectangles | 1,409 | 1,204 | 52 | 153 |
| After first canonical alignment | 711 | 620 | 31 | 60 |
| Canonical plus released coordinates | 713 | 622 | 31 | 60 |
| Free trim, center only | 1,517 | 1,280 | 71 | 166 |
| Freeze all released coordinates | 1,323 | 1,094 | 63 | 166 |
| Also freeze strong physical evidence | 1,037 | 880 | 49 | 108 |
| Also prevent worse owner polygon overhangs | 970 | 827 | 48 | 95 |
| Also freeze every initially observed drawn side | 877 | 756 | 42 | 79 |
| Final geometry checks, no edits | 706 | 616 | 31 | 59 |
| Final geometry checks, constrained edits allowed | **824** | **708** | **41** | **75** |

Rows 1–8 require positive disjoint rectangles and containment of each assigned nonblank OCR polygon's mean vertex position. Intersection means any positive area. Rows 4–8 limit motion to .003 in the relevant normalized dimension relative to the released-coordinate overlay. This tests sensitivity at the project’s shared-wall tolerance. It does not authorize moving a labeled edge. The same thickness in normalized units can mean different pixel counts. The last two rows additionally preserve exact pre-existing face contacts with positive orthogonal overlap, prohibit intersection with sidebar rectangles, prohibit worse polygon protrusion than either original canonical or overlay in every direction, and enforce all fixed sides. Native center containment accepts the boundary. Four final covers have at least one such contact, one in the training split.

For comparison, a .010 displacement limit on rows 4–8 gives 1,681 / 1,530 / 1,271 / 1,158 / 1,011 overall and 1,387 / 1,244 / 1,068 / 986 / 871 for train. Even under unrestricted movement of all sides with positive cores, 41 proposals have overlapping compulsory cores. At .003 the free trim would move positive physical evidence on 689 covers and released coordinates on 294. Treating every OCR polygon envelope as an inviolable hard boundary alongside the strong locks leaves only 119 at .003 overall and 102 in training. Overhang and physical ink crossing need distinct tests.

## How the projection works

1. Reconstruct the frozen V2 split from active observations. For this diagnostic, retrieve every original candidate in eligible cover sources, even when some or all of its slots were withheld. Verify aligned source geometry and the exact native ownership partition. Original proposed ownership is only a hypothesis. Use the actual deskewed polygon and its vertex mean, consistent with scripts/r38_supervision/extents.py lines 31–99.
2. Start from the canonical proposal and overlay every non-null released side by region ID. Exactly 322 of 115,068 released coordinates differ from the original alignment. Protect these values. Also freeze a side if either PDF plus dark-band corroboration or paired raster evidence identifies it, or if its released border flag is positive. The strict arm additionally freezes every originally measured side, even without the second physical test. For a corrected side, locking refers to its final released position. None of the 322 differences moved a side already carrying the stronger witness.
3. Build a compulsory rectangle around all assigned centers. Protect one central pixel per region or the original dimension if narrower to avoid erasing tiny or empty regions. For the no-worsening test, also retain the part of every assigned polygon envelope already contained along each axis. Reject conflicts with fixed sides. Expand minimally where a center requires that. The expanded rectangles form an outer bound for the subsequent trim.
4. For each overlapping pair consider both orders on both axes. With a first region followed by a second, any legal separating cut must lie between the first compulsory far edge and second compulsory near edge. Clamp the midpoint of the two proposed edges to this interval. Choose the feasible axis and order with smallest maximum normalized edge movement. Accumulate all inward bounds. Since every trim preserves the core and only removes area, it cannot create a new collision. This minimizes worst edge motion for the fixed source, compulsory rectangles and independent inward-cut model. The extra contact, sidebar and pixel checks make final counts constructive lower bounds. Other edit families might admit more candidates.
5. The final screen compares direct cuts, protected contact midpoints, a free-side reader initialization and a strong-only construction subsequently checked against all the frozen edges. Keep a passing result with smallest maximum change, then fewest changed sides. An independent checker recomputed containment and union area, pair intersections, each side lock, every contact, and all four directions of protrusion against both sources for all 824. No cells were dropped, merged, or added.

## Why first alignment loses so much

Raw reader boxes differ from 129,394 physically supported side positions and 86,205 issued coordinates by more than numerical noise (1e-12). This is a difference count including harmless rounding. Raw positions are unsuitable for replacing physical measurements wholesale. On the train covers the raw reader has 782 positive-area overlap pairs and 7,467 assigned polygon protrusions. Initial canonical alignment has 2,283 and 15,096 while reducing escaped centers from 76 to 57. This suggests checking the joint footprint as the walls are reconciled.

Across all sources the overlay still has 3,113 collisions on 1,189 covers. Of these 1,014 need at most one pixel of total motion along the least-displacement facing direction. A further 664 require more than ten. On the shortest axis 985 pairs have strong physical testimony on both sides, 267 involve two released coordinates and 40 pairs overlap by over 99% of the smaller area. These categories overlap. Treat containment and compound/parent-child candidates as a separate review question.

A second test challenged the 695 pairs with both selected sides frozen and displacement up to one pixel. In 490 instances their dark bands differed, 143 lacked a common sampled span, three lacked two strong side witnesses and 17 had two frozen issued positions. Only 42 met the narrower same-band check, including compatible PDF object evidence when present. Snapping those to the shared center or existing issued coordinate, then replaying the other tests, produced **zero additional passing pages**. A one-pixel distance alone is poor evidence of a shared wall.

## What geometric success still leaves unresolved

| Observation among geometric candidates | All 824 | Train 708 |
|---|---:|---:|
| Covers with a changed side | 118 | 92 |
| Total changed sides | 196 | 130 |
| Median per-edited-cover maximum motion, pixels | 1.65 | 1.36 |
| 90th percentile maximum motion, pixels | 4.96 | 4.93 |
| Median union area divided by tight enclosing frame | 93.69% | 93.89% |
| Strictly XY-separable, gaps allowed | 631 | 543 |
| Zero polygon protrusions | 88 | 77 |
| At least one envelope overhang > .003 | 215 | 169 |
| At least one envelope overhang > .012 | 50 | 41 |
| Every edited strip clear of measured contrast on edited covers | 12 of 118 | 8 of 92 |
| Three unique proposed core roles corroborated by type comparison | 783 | 693 |
| All role and kind comparisons agree with populated initial kinds | 19 | 18 |

The 708 train candidates include 648 conditional, 54 localized and six allocations rows. Their 19,956 non-sidebar rectangles require 79,824 coordinates. The release supplies 55,965. Geometric preservation cannot certify the other 23,859 values. Five candidates have an initial other-transport designation. Of 80,133 assigned OCR lines 6,108 still protrude, 281 by more than .003. The initial aligned raster audit flagged crossing dark components on 141 of these covers and dark material beyond the boundary on 165. These flags can overlap, include more than text and precede the current corrections.

I also reloaded each edited source image and verified its deskewed pixel digest. I measured contrast in the swept band between each old and new coordinate, rounded outward to whole pixels along the union of both edge spans. Of 130 changed train sides, 102 pass over at least one dark pixel, including 48 whose new coordinate coincides with a separately corroborated opposite face. Two more have weaker contrast only. The strip measurement is conservative at corners. Dark pixels may belong to a real rule or decoration. No automatic erase or blankness inference follows. A fully clear swept band test leaves 616 unchanged plus eight edited train candidates before rechecking their original contents.

The original and second readers disagree or lack a second decision on 2,563 of 20,360 inspected region-type comparisons in the 708 candidate sheets, including sidebar regions. Agreement on three core roles (shipper, consignee and cargo canvas) is much easier than complete exact type agreement. This probe uses early comparisons. Later adjudication can resolve disagreements. Object-level review is warranted. Even an exact match cannot detect inventory omitted by both readers.

The 708 span 110 of 269 training isolation groups, with 414 from one group. Equal weighting of each group's candidate fraction gives 33.15% compared with the pooled 45.59%. On development training covers the count rises from 152 to 167 of 354 across 67 of 192 groups. On the 90 grouped validation covers it rises from 31 to 41 across 19 of 48 groups. That split is internal to the allowed corpus. These results do not assess transfer. The 75 candidates outside both folds are withheld and remain diagnostic only.

## Implication for a usable dataset

Preserve the complete candidate index and unresolved objects. Separate observed stroke centers, hypothesized allocation envelopes, ownership and currently blank space. Use the conservative projection to rank repairable local conflicts and generate review alternatives. Require a second physical and semantic pass on affected supports. In particular retain the competing original edges when the measurements cannot jointly describe disjoint siblings. A partition or planar adjacency model may realize approved shared walls. Preserve independent layers for overlays, spanning subdivisions and open panels. Only a separate inventory review can establish whether missing labels or uncovered space are intentional. The projection neither provides that review nor guarantees a printable blank form.

## Reproduction

From the repository root, with the original sealed observations and private audit scripts available in the indicated scratch directory, run the following locally. They use authoritatively indexed eligible training and expansion observations only. No credentials or external services are needed. Scratch intermediate JSONL files contain private numeric geometry and must remain local. The aggregate logs contain no shipment data.

```bash
umask 077
D=/tmp/r38deep/geometry
export PYTHONPATH=$PWD:$PWD/src:$HOME/.local/share/venvs/documentparsing-synth/lib/python3.12/site-packages
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
PY=environments/paddle-ocr/.venv/bin/python
sha256sum -c "$D/inputs.txt"
for name in snapshot solve bands samewall conflicts report join_report sensitivity sensitivity_report checks; do
  "$PY" -Bu "$D/$name.py" || exit 1
done
(cd "$D" && sha256sum -c private-hashes.txt)
```

See snapshot.py for selection, solve.py lines 30–179 for bounds, locks and metrics, samewall.py lines 5–108 for contact replay and the separate band challenge, sensitivity.py for original-pixel checks and checks.py for adverse validation. scripts/r38_refine/verified_rules.py lines 38–39 and 195 provide the earlier one-pixel and .003 tolerances. scripts/r38_refine/ink.py lines 20–63 provide the measured contrast test. These diagnostics do not certify label quality.

I replayed all ten steps from the sealed inputs. All five numerical intermediate files matched by SHA-256. The replay took 96.46 seconds in total on the local CPU, including source and raster verification. The projection step took 4.44 seconds and peaked at 32,088 KiB resident. The most memory-intensive step was the raster check at 393,192 KiB.
