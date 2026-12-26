# R38 audit appendix — what the tree actually preserves

[Back to the independent V8 review](../r38-flow-v8-independent-cross-check-2026-12-24.md) · 24 December 2026 · Local methods and aggregate results

24 December 2026. CPU replay only, using the sealed training and expansion sources in the two allowed annotation lanes. No training, network, GPU, holdout inspection or release changes. These measurements assess encoding fidelity on proposals. They confer no supervision or inventory approval.

## Three different experiments

**1. Multipage decomposition.** I reproduce all 3,153 base plus 56 reduced successes in the four named proposal page roles. The base-only mean errors against already trimmed boxes reproduce 0.000913, 0.000719, 0.000857 and 0.001147 for cover, continuation, hybrid and legal respectively. In `_audit_multipage_and_overlays.py:16–22,53–103`, the V2 index only filters addresses. No V2 field overrides are applied. Failure-free traversal after geometric editing is counted as exact even when leaf positions move. The base error at line 85 omits the first trim, sidebars and every peeled recovery.

On the reported 3,209 successes the code skips 438 sidebars on 339 pages. The 56 reduced successes remove another 68 boxes with 124 assigned lines. The peel at lines 31–50 never consults the role list. Besides 13 stamps the exclusions include 12 signatures, three container schedule bands, a cargo header, a vessel/voyage panel, declared value and freight payable. No removed layer is emitted, placed or tested. Together 506 regions and 882 lines are outside the reconstruction. Of 65,421 retained regions, 4,138 fall below 0.80 IoU to their same-source canonical plus released coordinates. Only 358 pages preserve every retained side to .003 normalized displacement. A total of 781 previously contained OCR centers leave their assigned cell on 459 pages. Of these, 667 also have matching second-reader assignment.

The index must use the native address. Re-keying to `scripts/r38_v2/source.py` and applying all available side and role overrides before the same tolerant algorithm yields 3,346 retained in named proposal roles, plus one with no page role, over 3,760 eligible native keys. This includes 1,626 first faces of 1,924. It still drops sidebars and 70 boxes via peeling. Only 392 of 3,346 preserve all retained coordinates to .003. More successful traversals cannot establish complete usable form coverage.

**2. Actual cover cache.** I regenerated all 1,449 saved trees, checking ordered source boxes rounded as stored, every role, frame and tree against the cached object. One belongs to a later page under its actual native address. The remaining 1,448 covers are the basis for the comparisons below, including all 78 declared validation cases. The cache uses a different compiler with no peel, and skips 291 sidebars on 213 sheets. Only 1,201 are in the prior 1,553-cover training split and 69 in its validation split. The other 178 are outside both prior folds.

In `probe_proposals_fidelity_and_trees.py:386–417,430–464` box overrides require all four masks. Of 43,264 retained boxes, 22,550 have four, 1,185 have one to three, and 19,529 have none. Of 269 individual released coordinates different from initial canonical positions, 188 are applied. The remaining 81 across 34 pages are skipped with partial boxes. All 81 exceed .003 difference. The pre-tree merged rectangles themselves fail the repository overlap diagnostic on 605 pages with 1,207 overlap pairs. They cannot simultaneously be hit exactly by a disjoint tree. The saved ground-truth leaf boxes still target those rectangles.

**3. V8b numerical targets.** No model was sampled. I supplied the actual packed target global values and target log widths to the actual vectorized walk on CPU. This tests the geometry that perfect recovery of the encoded flow target would imply. Base references are the original canonical boxes overlaid with every issued coordinate at the correct native address. IoU and mean absolute coordinate error are averaged per page, then across pages. Escaped centers are source nonblank OCR polygon vertex means originally inside their assigned proposed region and outside the reconstructed leaf. The last column uses `flow_v7/model.py:1270–1313`, including its 0.5% smaller-area overlap threshold.

| Geometry round trip | IoU | L1 | Newly escaped centers | Median worst displacement in pixels | Failed pages |
|---|---:|---:|---:|---:|---:|
| Cached ratios decoded directly, float64 | .94837 | .000907 | 459 | 18.17 | 0 |
| Actual encoded training target, float32 | .68714 | .005123 | 23,597 | 49.76 | 4 |
| Encoded target with spine snap and actual fallback | .68448 | .005387 | 23,606 | 49.84 | 4 |
| Keep exact sibling order only | .68730 | .005116 | 23,580 | 49.76 | 0 |
| Replace .012 floor by .005 only | .82403 | .002558 | 7,189 | 25.66 | 4 |
| Zero floor only | .94346 | .000957 | 507 | 18.23 | 4 |
| Zero floor and exact order | .94367 | .000951 | 487 | 18.23 | 0 |
| Also remove log and ratio clipping | .94837 | .000907 | 459 | 18.17 | 0 |

The original direct ratio decode moves 25,831 of 92,897 released positions and 24,621 of 101,786 strong physical positions by more than one deskewed pixel. The latter use PDF corroborated by a dark band or paired raster support and can overlap released coordinates. Only nine pages preserve both sets to one pixel. Envelope protrusions decrease from 14,690 to 9,813, but 2,899 new ones appear on 1,041 pages. Direct ratio reconstruction loses 1,496 of 56,603 originally exact facing contacts at a numerical tolerance of 1e-12. The encoded default moves 72,729 released and 82,663 strong positions by more than one pixel, with 23,263 newly escaped centers supported by a matched second assignment. These tests hold the printed contents fixed. They diagnose reconstruction fidelity and cannot forecast extraction quality after a fresh clerk refill.

## Why these errors arise

* In `probe_v8_subtree_and_spine.py:279–292`, targets are centered logs of clipped sibling fractions. In `probe_factorized_guillotine_v8.py:401–417`, the walk maps softmax fractions p to f + (1 − n f) p, moving every nonuniform sibling distribution toward uniform. The encoder does not invert this transform. Only 44 of 83,825 actual sibling fractions are below .012, yet the transformation shifts all unequal splits. The box and log-width losses at lines 623–653 in the former file therefore have incompatible optima. The unclipped control reproduces the stored ratio decode to mean absolute error 3.5e−8. A future constrained transform must encode (p − f)/(1 − n f) only for feasible p > f, or explicitly address infeasible targets and spacers before training.
* Sibling position is capped at 15 (line 266), then reused to define previous siblings at lines 385–412. Distinct indices from 15 onward receive the same prefix instead of consecutive intervals. Six sheets have branches with more than 16 children. All four failed walks occur there. Among 78 validation sheets the two such cases both fail, totaling nine overlaps. Keeping exact sibling ordinals for prefix geometry alone removes all failures. Lowering the floor alone leaves both failures and seven overlaps. The experiment tests target walks. The main review separately tests the fitted model. Embedding buckets and structural order must be independent.

## Relation to the earlier constructive audit

I reproduced the 708 conservative candidates among 1,553 training covers and the 543 strictly XY-separable candidates allowing gaps. Of the 708, 601 appear in the correctly addressed cache. Of these, 454 are strictly separable after the prior geometry construction. The tolerant ratio decoder moves released coordinates by over one pixel on 584 of the 601 and newly loses 164 centers on 103. The two tests answer different questions. Preserve the original competing wall positions and explicit residual empty intervals when evaluating exact reconstruction. A tolerance that moves a stroke is not evidence that the underlying measurement was wrong.

## Replay

From the repository root run `bash /tmp/cross_v8a/geometry/run.sh /path/to/compared/scratch` with the comparison script directory as the argument. All individual steps ran locally. The script verifies source hashes and four intermediate digests. Keep intermediates private. `interrogate.py` reproduces both compilers. `intersect.py` compares the prior construction. `codec.py` imports the exact CPU numerical routines via function AST and bypasses the neural network. `ablate.py` changes the specified in-memory expressions only. Its unchanged arm exactly matches the first execution. See `intersect.txt`, `summary.txt`, `support.txt`, `codec_summary.txt` and `ablate_summary.txt` for aggregate counts.
