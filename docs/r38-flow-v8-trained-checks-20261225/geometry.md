# V8 geometry, 25 December 2026

[Back to the trained V8 review](../r38-flow-v8-trained-system-review-2026-12-25.md). Replay paths use the [local audit archive](replay.md).

**The production tree codec fixes both prior defects. The original form, the compiled tree and the rendered sample still differ.** This read-only audit ran locally with one CPU thread across both SHA-checked compiled splits in `artifacts/flow_v8/dataset_r38_v8`. The 3,299 pages comprise 1,595 staged faces, 1,272 riders and 432 legal pages. The compared 24 December evidence remains pinned. All references below are to `src/document_ocr/synthesis/flow_v8/` unless stated otherwise.

## What was repaired

* `compiler.py:1046–1108,1110–1128,1168–1227` preserves physical-address identity, all four individual grants and explicit overlay records. Matching the private numerical evidence through the actual hashed physical key, isolation group, staged role, exact region IDs, masks and coordinates to JSON precision verified all 66,991 partition leaves plus 517 overlays. The leaf merge incorporates 305 changed coordinates, including 88 in partial boxes. The 1,446 correctly addressed faces also in the earlier cache now carry all 81 formerly missed partial overrides.
* `tree_codec.py:142–160,212–266,296–348` and `trainer.py:383–414` preserve centered log-ratio proportions and actual sibling order. Packing production records on CPU and decoding all leaf targets from the stored frame gives maximum absolute error **3.31×10⁻⁷** relative to the stored tree. No collapsed leaves. This includes 54 pages with over 16 siblings, maximum 23. The former affine squeeze and structural ordinal collision are gone. Structural order remains independent of embedding clipping at `flow_model.py:431–432`.
* The 24 December scratch ratio decoder had mean source IoU .94838 on the 1,446 common faces, the current ratio decoder .94868. Newly escaped assigned OCR centers move from 458 to 456. One region changed partition/overlay placement, so this is a matched-page comparison. The repaired tensor codec now reaches its tree targets on covers. Accuracy of those targets against original measured locations changed little.

## Unresolved physical differences

Reference boxes are own-page source proposals after all currently granted coordinate overrides, including allocated coordinates. Strong sides separately require PDF plus dark-band corroboration or paired raster support. The two sets overlap. IoU is averaged within page, then across pages. A newly escaped center is a nonblank native polygon's vertex mean originally inside its assigned proposal and now outside. These are fixed-content reconstruction tests. They do not predict extraction failure under fresh reflow or establish label correctness.

| All 3,299 pages | Mean IoU vs original merged boxes | Released sides moved >1 px of 126,656 | Strong sides moved >1 px of 142,542 | Newly escaped of 325,233 assigned centers |
|---|---:|---:|---:|---:|
| Original stored tree ratios, float64 | .94491 | 33,510 | 32,992 | 778 |
| Packed endpoint with training/inference frame guard | .93195 | 33,636 | 33,136 | 1,652 |
| Same endpoint and default blueprint spine snapping | .92174 | 49,724 | 50,889 | 1,698 |

The original tree compiler trims overlaps and permits .012 cut tolerance and .014 minimum spacers (`compiler.py:1133–1165`). Among its 1,595 covers, mean source IoU .94905 coexists with median maximum movement 17.75 deskewed pixels. Of 521 newly escaped centers, 516 have matching second assignments. Total bounding-envelope protrusions fall from 15,419 to 10,341 while 3,079 new ones appear. The count of protrusions alone obscures regressions. Use paired measurements. Very small numerical changes can flip a threshold. The more conservative test for directional protrusion worsening by >.003 finds 1,029 lines on 495 faces. Existing approved sides are retained as evidence, though the trainer uses resolved tree locations as geometry targets. It optimizes equal leaf box errors with time weighting, without the extra V2-side term suggested in `flow_model.py:655–659`. Validation also scores resolved trees in `trainer.py:652–689`.

The compiler's .003 strict tier contains 73 covers, 71 training. Run A labeled strict in `scripts/train_flow_v8_stage2.py:219–221,235–238` instead selects 665 training covers at .008, including 594 labeled soft. The 73 strict sheets have no newly escaped centers compared with 190 on the different Run A set. This comparison describes selection, without causal attribution to training.

## Frame guard at exact targets

`flow_model.py:486–492` forces the frame to span at least [.45,.55] on both axes. It is called by noisy and self-conditioned features at 381–390, clean box supervision at 643–659 and final decoding at 999–1002. Stage 0 tests the actual frame directly. On **76 pages** the bottom of the real frame is below .55, down to .11. These comprise 73 staged riders and three legal pages, split 62 train and 14 internal validation. None are staged covers. The 62 represent 5.67% of the full training sampler's probability mass. The other 3,223 pages agree with their stored tree within 3.31×10⁻⁷.

All 604 leaves on these 76 pages move by more than 1e-5. Mean IoU against the compiled target is .38107 and maximum normalized error .44. The median forced change to frame bottom is .161. Relative to the pre-tree reference, the median page's worst movement reaches 374 pixels. Newly escaped OCR centers on those pages increase from 2 to 875. A separate aspect-ratio saturation affects five legal sheets (`flow_v7/schema.py:235–243`).

### Controls and limitations

I also replayed the production loss on every page with an analytical target velocity (seed 7, batches up to 32, grouped by split and clipping status). Auxiliary logits are neutral and I read only geometry losses. Global and node losses remain below 3×10⁻¹¹. The time-weighted leaf loss stays below 2.6×10⁻⁸ on controls and ranges from .01215 to .02046 across the short-frame batches. Autograd shows zero derivative of the guarded bottom with respect to the true bottom on all 76, and nonzero on the 3,223 controls. The separate global velocity loss can still learn that coordinate. Injecting target states into the one-step Heun sampler with zero velocity reproduces the guarded endpoint within 3×10⁻⁷. The displacement is present even with perfect motion estimates.

For an independent learned check I ran `best_flow_full_multipage.pt` over the full 169-page internal validation split, CPU seed 0, 24 Heun steps, with the original topologies. Mean IoU against resolved trees was .23274 before and .23275 after default snapping. The 14 short pages averaged .08347 versus .24622 for the other 155. Median original and sampled bottoms of short pages were .321 and .731 respectively. Three samples had valid raw short predictions that the guard forced up to .55. Replaying only the terminal walk with the same predicted shares and those valid raw frames raised that subset's mean tree IoU from .06731 to .09317. The other 11 sampled tall frames before this final guard. Four predictions elsewhere violated raw frame bounds. Any replacement must preserve ordering and page limits. A domain-respecting encoding of the two margins and positive content extent on each axis would permit short frames. Preserve legal boundary cases with explicit edge indicators or a tested invertible normalization.

One sample per supplied topology does not establish a performance ceiling. Learned proportions may legitimately vary on an unseen form. No result here demonstrates a change in extractor transfer.

### Paired cut and spacer sensitivity

I replayed the production compiler on all 1,595 accepted covers from the same full-precision physical inputs, initial region inventory, overlay assignment, overlap trimming (.015) and maximum depth (12). The alternative used the project's .003 strict threshold for both cut tolerance and minimum spacer. It retained **1,419** pages. Results below compare the same 1,419 pages at both settings.

| Measure | Current .012 / .014 | Alternative .003 / .003 |
|---|---:|---:|
| Mean IoU against pre-tree merged coordinates | .95057 | .98818 |
| Pages within .003 on all sides | 73 | 1,284 |
| Issued sides moved over one pixel | 23,652 | 9,432 |
| Strong sides moved over one pixel | 22,005 | 10,110 |
| Newly escaped assigned centers | 435 | 23 |
| Directional polygon protrusion worsened over .003 | 875 | 52 |
| Median nodes / maximum nodes | 51 / 114 | 68 / 149 |

The 176 failures are material. Among the retained covers three regress on escaped centers, six on strong-side movement, and 116 on any new envelope protrusion. Six alternatives exceed 128 nodes. Use separate candidate decompositions and evaluate them against the same physical and ownership evidence, preserving non-slicing alternatives and independent overlays where required. Keep rejected cases visible in coverage reporting. The two thresholds were changed together. This sensitivity check does not establish a unique best value or a benefit after retraining.

## Downstream conversion

* Stage 2 evaluates raw decoded boxes before snapping (`trainer.py:835–849`). Stage 3 enables spine snapping (`scripts/build_flow_v8_stage3_dataset.py:124`, `packets.py:253–258,391–392`, `trainer.py:1067–1074`). Applying that same operator to stored endpoints shifts 1,585/1,595 faces by more than 1e-5. On faces mean source IoU changes from .94905 to .93806. Directional envelope worsening by >.003 rises from 1,029 lines to 6,368. There are no collapsed leaves or inter-leaf penetrations beyond float32 noise. Existing validation does not test the downstream conversion. Measure both before declaring a gain.
* Compilation preserves 509 margin sidebars on 407 pages and eight stamps. `trainer.py:467–471` packs only the first sidebar per page for its three-class target. Hence 102 extra sidebars and eight stamps lack a corresponding geometry target. Non-right sides map to left even when the source class is top, bottom or floating. Replaying `trainer.py:1170–1176` with that exact first-side and vertical interval, 295/407 blueprint predictions have zero overlap with the original first sidebar. The renderer separately relocates or omits them for safety (`renderer.py:1045–1074,1680–1719`). The 295 refer to the intermediate blueprint only. These observations concern proposed regions. Validate which are legitimate sidebars before adding capacity.

## Replay

From the repository root, run `bash /tmp/dec25v8/geometry/replay.sh`. The inputs include the previous private numerical snapshot generated via the sealed source reader in `/tmp/cross_v8a/geometry/snapshot.py`. The file is pinned to the prior digest. No private OCR strings or identities are used in this appendix. Keep the per-page scratch results private. The original measurements appear in `report.txt`. The aggregate IoUs are means of per-page means. The degree of conflict does not establish whether the underlying proposal, an OCR association or the tree is semantically correct. No data permissions, train split, model or production code changed.
