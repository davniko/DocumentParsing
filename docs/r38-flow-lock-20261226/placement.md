# V8.3 blank forms and printed rules

**The horizontal-ruling control fails on the actual output.** Of 40 admitted covers requested with `semi_ruled_horiz`, 35 show a physically distributed grid. The model responds to the requested style, but its side predictions, shared walls and separate table dividers do not reliably produce it. A blanket ban on vertical ink would remove real structure from this style.

## What was measured

I paired four sources.

* The [compiled V8.3 data](../../artifacts/flow_v8/dataset_r38_v8_3/manifest.json) supplies 1,564 training and 94 validation covers, ordered as in the other audit. I joined their page keys to the primary source raster index, checked raster hashes and replayed the stored deskew transforms. These are form-generator splits. They differ from the 149 KIE validation bills.
* I read the [V8.3 screen manifest](../../artifacts/flow_v8/v8_3_clerk_v5_screen184/generated_manifest.jsonl), the 184 actual cover PNGs and the 160 admitted IDs. I used the same optical skew analysis as for real pages. For each of the 1,842 sheets I ran the project's [ruling profile and style signal](../../scripts/r38_v2/page_review.py#L144). All 1,314 real profiles with stored comparison results matched exactly. The physical signal measures long straight strokes and their intersections. A full grid needs at least three repeated columns and rows, a third of page spread on both axes and nine intersections. Horizontal dominance requires at least three broad horizontal rules, limited vertical coverage and no widely spread grid of junctions. Short, faint or broken rules can be missed. The profile helped decide V2 certification, so agreement with certified real styles is a consistency check. Unselected real profiles and original generated PNGs provide the additional comparisons.
* I replayed the external audit's first 100 Mode A requests on CPU, request RNG 20261226, base seed 960001, increment 17, 24 Heun steps, batches of 64. I also ran three matched Stage 2 passes on the same topologies with the same noise seed and changed only the style token. CPU and accelerator draws can differ. The reused fresh panel had 256 Mode A covers with request RNG 745313 and base seed 11957301.
* For the blank intervention I used [render_v8_page](../../src/document_ocr/synthesis/flow_v8/renderer.py#L1116), its validated blank vector specification, PDF rendering and 150 dpi rasterization. I kept captions and every horizontal stroke fixed between each page and its variants. This isolates physical effects in the standalone blank renderer. The original 184 filled PNGs separately check production Clerk output.

## What the real wireframes tell us

The external script `audit_flow_v83_diversity_and_spacers.py` counts whether over 30% of the two left/right sides per non-spacer region are set. I reproduced both of its real rates. [Compiled wireframes](../../src/document_ocr/synthesis/flow_v8/renderer.py#L919) substitute proposed styles and sides wherever certified evidence is missing. The topology LM [uses the default encoding](../../src/document_ocr/synthesis/flow_v8/topo_lm.py#L180), which [also accepts the proposal](../../src/document_ocr/synthesis/flow_v8/grammar.py#L222). In contrast [Stage 2](../../src/document_ocr/synthesis/flow_v8/trainer.py#L401) uses NULL for the missing style and trains only certified side targets. The same document can teach topology under a proposed style and geometry under NULL.

| Covers called horizontal in the compiled view | Above 30% vertical sides | Physical horizontal signal |
|---|---:|---:|
| Train, certified style | 3/27 | 27/27 |
| Train, proposed style only | 183/221 | 125/221 |
| Train, pooled | 186/248 | 152/248 |
| Validation, certified style | 0/16 | 16/16 |
| Validation, proposed style only | 15/29 | 18/29 |
| Validation, pooled | 15/45 | 34/45 |

Thus the reported 75% on training covers mostly describes a different population from the style-conditioned Stage 2 examples. Only 27 training covers supply this style explicitly, versus 768 fully ruled and zero borderless covers. Of 1,318 possible vertical side targets on those 27 covers, 473 are known and 123 are positive. Of 1,016 on the 16 validation covers, 522 are known and 115 positive.

The two cited real horizontal examples themselves retain verticals. RealVal ordinal 0 has six positive vertical sides among 24 measured, with three long vertical strokes. Ordinal 15 has seven among 45, with one long vertical stroke. The first example's pooled wireframe has 46 active sides of 96, the second has 49 of 140. The suggested overall 0.55–0.65 border fraction does not describe these examples. I reproduced the pooled validation median of 0.5945 across **all** styles.

More importantly, the real verticals are concentrated. Assigning regions by top coordinate, training has 9/214 known vertical sides positive in the upper 30% versus 80/135 below 70%. Validation has 2/207 versus 95/152. At least one vertical side is confirmed on 22/27 training and 16/16 validation covers. Suppressing every vertical would teach the wrong local convention.

There is room to investigate more examples. Across all real sheets the optical test returns horizontal dominance on 305/1,564 training and 42/94 validation covers. Of 243 training positives with no certified style, 125 had horizontal proposals and 118 had full-grid proposals. **Do not relabel these by the long-stroke test alone.** Of 162 with measured vertical sides, 154 exceed 30% positive among those measured. The other 81 have no measured vertical signal either way. Short local grids, uncertain lines and uneven measurement coverage need separate adjudication. The [existing V2 method](../../scripts/r38_v2/page_review.py#L328) already checks other evidence before promotion.

## From requested style to the printed page

Lengths below are medians of total qualifying horizontal length in page widths and vertical length in page heights. Intersections count qualifying rule crossings and junctions. Rows are grouped by certified style for real sheets and by requested style for generated sheets.

| Population | N | Optical full / horizontal / open / unresolved | Horizontal length | Vertical length | Intersections |
|---|---:|---:|---:|---:|---:|
| Real train horizontal | 27 | 0 / 27 / 0 / 0 | 6.79 | 0.26 | 3 |
| Real validation horizontal | 16 | 0 / 16 / 0 / 0 | 7.48 | 0.28 | 5 |
| Generated horizontal, before admission | 49 | 42 / 6 / 0 / 1 | 11.52 | 2.03 | 34 |
| Generated horizontal, admitted | 40 | 35 / 5 / 0 / 0 | 11.78 | 2.17 | 38.5 |
| Real train full | 768 | 729 / 35 / 0 / 4 | 12.85 | 2.83 | 47 |
| Real validation full | 23 | 23 / 0 / 0 / 0 | 13.02 | 2.20 | 43 |
| Generated full, before admission | 128 | 128 / 0 / 0 / 0 | 12.48 | 3.01 | 53.5 |
| Generated borderless, before admission | 7 | 0 / 0 / 6 / 1 | 0 | 0 | 0 |

I checked [cover 8](../../artifacts/flow_v8/v8_3_clerk_v5_screen184/png/fv8_950001_00008_p0.png) directly. Despite the horizontal request, walls enclose the top header, parties, routing cells, cargo, charge grid and issuance panel. The scanner finds 63 intersections. [Cover 109](../../artifacts/flow_v8/v8_3_clerk_v5_screen184/png/fv8_950001_00109_p0.png) is an admitted example with a horizontal profile.

## Which layer is responsible

1. **The conditioning has an effect.** On the same 100 CPU topologies and noise seeds, mean raw vertical probability fell from 0.852 under full style to 0.572 under horizontal. After the [independent 0.5 threshold](../../src/document_ocr/synthesis/flow_v8/trainer.py#L1107), mean vertical side fraction fell from 0.858 to 0.579. The share above 30% fell from 99/100 to 78/100. Under borderless, raw probability was 0.720 and the explicit projection cleared all rectangle sides. Six original CPU borderless blank PDFs measured open.
2. **Edges have multiple owners.** On the 61 fresh horizontal draws, 127/833 shared vertical adjacency pairs had inconsistent side flags, on 39 covers. I matched opposite boundaries within 0.00001 page units with positive overlap above that tolerance. One long side can meet several short ones. One owner can still paint a wall the other omits. These disagreements need checking against the actual printed line. A tinted wireframe can overwrite a shared edge when painting its neighbor and draws cargo cuts regardless of the actual divider flags.
3. **Table rules are a separate channel.** [The decoder](../../src/document_ocr/synthesis/flow_v8/trainer.py#L1127) predicts column cuts and header/body dividers separately. The fresh horizontal panel enabled 155/191 interior cargo header and 105/191 cargo body dividers, plus 121/121 freight header and 117/121 freight body dividers among plans. [Clerk](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4649) can suppress some bottom brackets and emits [cargo](../../src/document_ocr/synthesis/flow_v8/clerk.py#L2696) and [freight](../../src/document_ocr/synthesis/flow_v8/clerk.py#L5066) rules independently. Plan counts alone cannot determine ink coverage.
4. **The issue spans weight revisions.** On the same fresh V8.3 topologies, 49, 50, 47 and 48 of the 61 horizontal requests exceeded the 30% side diagnostic using Stage 2 checkpoints 8.0, 8.1, 8.2 and 8.3 respectively. This does not isolate a new V8.3 regression.

## Controlled blank PDF interventions

The CPU draw yielded 12/21 above the side threshold. The separate GPU replay reproduced the external 16/21. Both the backend and the supplied fresh panel matter. I measured the same sheets after changing only vertical strokes in memory.

| Variant | Horizontal optical matches | Median vertical length |
|---|---:|---:|
| CPU emitted | 6/21 | 1.71 |
| CPU clear rectangle sides only | 13/21 | 0.80 |
| CPU clear separate vertical rules only | 10/21 | 0.89 |
| CPU clear both | 21/21 | 0 |
| CPU keep only rectangle sides starting after cargo canvas | 20/21 | 0.51 |
| Fresh emitted | 11/61 | 1.91 |
| Fresh keep all verticals starting after cargo canvas | 44/61 | 0.63 |
| Fresh keep only rectangle sides starting after cargo canvas | 59/61 | 0.56 |
| Fresh keep only rectangle sides starting at or below 70% height | 61/61 | 0.41 |

The fixed-height test is a diagnostic. It can score perfectly while imposing an artificial boundary. For the fresh post-cargo rectangle test, median intersections remained 11 and horizontal length 10.75. Even these improved pages are more densely ruled than the certified real reference. The test did not verify legibility of individual tables, newly clerked documents or downstream accuracy.

## Proposed implementation and regression tests

* Retain the current weights for a controlled projection comparison. Build one physical drawing plan after geometry is final. Split coincident edges at every junction, including intersections of long and short neighbors. Store both owners, role, span, requested style, scores and divider provenance. Choose a single ink decision per elementary span and emit it once. Keep logical cell ownership and column alignment independent of ink.
* Learn the frequency of local ruled groups conditional on functional region, adjoining roles, span and table type from training evidence. Use the existing probabilities as inputs. Fit or calibrate on grouped development folds, keeping unknown observations masked. When evidence is sparse prefer pooled zone statistics and keep uncertainty visible. Compare an open upper body with bounded local grids in footer, cargo or charges against the existing decoder. Preserve variety of horizontal lengths too. Keep neutral alternatives for pages whose role order differs. The above 70% split is unsuitable as a production rule.
* Test two neighbors disagreeing, one-to-many junctions, open frame plus local grid, borderless with positive table logits, thin legal strips, a no-freight cover, and a cross-column continuation notice. Assert deterministic, order-independent strokes, unchanged logical cuts, no contradictory rendered ownership and no stroke crossing a spanning text row. Record suppression reasons and fail explicitly if required separation and available space conflict.
* Use the same held topology, noise, carrier, shipment and renderer to compare the original decoder, rectangle-only projection, coupled edges and final scans. Report geometric validity and side disagreements, per-zone unknown rates, lengths, joint locations and the distribution of short grids by form family. Inspect disagreements in both directions. Recheck full and borderless controls, rider consistency, table readability, OCR association and admission after actual filling. Keep fitted parameters separate from validation and record feedback from any reused sheets as development evidence. These tests decide whether projection suffices or better supervision and retraining are warranted.
