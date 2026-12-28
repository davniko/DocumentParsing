# Physical solver corrections and matched controls

27 December 2026

**The original repair could create a clean-looking cover by moving verified fields off their source locations.** Changing the allocator removed that failure on the audited panel. A small number of layouts have insufficient writable space once those locations are protected. They now fail the capacity check so another layout can be tried. This result measures geometry before rendering or OCR.

## What failed and what changed

The [earlier audit](../r38-stationery-review-20261227/ancestry.md) identified three problems in the vertical repair, a threshold mismatch in admission, and residual party alignment errors on semi-ruled covers.

1. **Nested donations.** The old solver summed the minima inside a vertical stack and then shrank that entire stack by a common factor. A stack with total slack can contain one row already at its minimum. For example, an initially .04476-high verified shipper became .04265 under a .044 target. Its parent could donate that much only by taking more from another row. A fixed precomputed list of starved descendants missed the newly undersized one.
2. **Displacement.** The allocator spread deficits across unrelated rows and distant spacers. Even a field with no minimum could move to a disjoint position because of another field's demand.
3. **Cargo ownership.** The Clerk fills the greatest-area body in document order, taking the first in a tie. Every cargo subdivision previously requested the entire .105 height. This could even switch the body owner. In real validation cover 41 a .028-high goods area precedes a separate .005 container header and .232 schedule. Treating the first part as an unconstrained whole-table expansion moved multiple verified route fields completely off their source boxes.
4. **Consistency.** The allocator used .0001 slack while the gate required .044 exactly. Subtraction can give .043999999999999984 for an intended .044. Both use a shared 10⁻⁷ normalized tolerance now. This is roughly a float32 rounding unit on page-scale cuts. The desired cargo capacity is still .105 with a .10 admission minimum and .45 minimum width.
5. **Semi-ruled spines.** A locally ruled right edge on a semi-ruled document had a smaller allowable correction than the same relationship on a full grid. I tested this separately from fully open edges.

The [new vertical allocator](../../src/document_ocr/synthesis/flow_v8/physical_form.py#L783) represents shared horizontal cuts explicitly. Parallel columns share the same enclosing top and bottom cuts. Each leaf constrains the distance between its own cuts. A constraint on top cut a and bottom cut b is `y[b] >= y[a] + reserve`. Every leaf also requires its old center to remain inside its interval, including its boundary. The original form satisfies these hard constraints. Healthy fields preserve their minimum, while undersized fields keep at least their original height. The prior 84% data and 65% static donor fractions are retained. The solver first attempts the requests with only spacer slack, then permits bounded donors when needed.

Forward and reverse propagation give the earliest and latest feasible cuts. The solver processes smaller deficits first when several requests compete. For each request, it can increase the minimum up to the latest feasible bottom minus earliest feasible top, then propagates the new bound. The two feasible directional placements are averaged so neither end of the document always takes precedence. The hard inequalities survive averaging. The solver checks every reserve after placement. This is a deterministic feasible allocation. It does not globally optimize future text capacity or promise every requested target is achievable.

Only the primary body can request whole-canvas space. A body too narrow to admit cannot be made usable by adding height. If even the largest feasible expansion cannot reach .10 without violating original locations, the solver leaves cargo capacity for [packet screening](../../src/document_ocr/synthesis/flow_v8/packets.py#L518). It does not count a neighboring schedule as writable cargo space. When several bodies compete, areas change linearly at fixed widths, so the proposed movement is bounded before a different body would win. [The shared selector](../../src/document_ocr/synthesis/flow_v8/physical_form.py#L74) uses the same ownership convention as the Clerk. No source-specific layout or page identifiers participate.

## Measuring source preservation

I replayed the before snapshot and revised solver on the same V8.3 compiled covers. Relations were fitted on training covers only. The validation data supplied no new fitted relation. The source control used resolved trees and granted border sides, certified style with proposals where missing, and the V2 freight indicator as in the earlier reproduction. Page IoU first averages all leaf IoUs by index. Verified counts require both a granted role and a complete V2 box. They refer to compiler evidence, with original tree coordinates as the geometric reference.

| Metric | Validation before | Validation after | Training before | Training after |
|---|---:|---:|---:|---:|
| Covers | 94 | 94 | 1,564 | 1,564 |
| Mean page IoU | .94639 | .97503 | .96803 | .98236 |
| Covers below .80 | 7 | 1 | 73 | 8 |
| Leaves below .50 | 96 | 22 | 664 | 199 |
| Verified leaves below .50 | 27 | 7 | 156 | 41 |
| Leaf centers displaced vertically outside their interval | 66 | 0 | 285 | 0 |
| New active floor violations | 0 | 0 | 6 | 0 |
| Hard failures under the same revised geometry checks | 19 | 26 | 590 | 593 |

The six training floor violations use the new tolerance. The prior count of five used .0001. Recomputing the old validation baseline with the corrected gate changed it from 21 to 19. Neither column supplies rendered column plans. The comparison isolates capacity and geometry.

Cover 41 goes from .39467 to .99221 mean IoU and nine to zero severely displaced verified leaves. The gate now flags its compact cargo area. **All seven newly flagged validation controls have a separate container schedule**, including cover 15, which retains its legitimate adjacent footer. The other four new training flags have the same characteristic. One earlier training party objection clears. These are synthetic capacity checks against source layouts, with no change to the training split or real data eligibility. To accept more such structures without distortion would require the Clerk to allocate actual equipment content to the separate schedule and prove it fits.

## Model draws and semi-ruled alignment

I reused the [paired 91-cover draws](../r38-stationery-review-20261227/ancestry.md) for CPU seeds 0–2 from V8.0 and V8.3. All 273 draws per model enter before selection. To keep the measurement comparable within this replay, both versions of the solver receive the same V2 freight flag, predicted border probabilities and style with missing values supplied by the form proposal. The geometry gate is identical in both columns.

| Metric | V8.0 before | V8.0 after | V8.3 before | V8.3 after |
|---|---:|---:|---:|---:|
| Mean IoU vs matched source tree | .23146 | .23170 | .22732 | .22782 |
| Coordinate MAE | .04552 | .04540 | .04640 | .04632 |
| Stepped party triples across 273 draws | 58 | 43 | 52 | 34 |
| Semi-ruled stepped triples across 129 draws | 40 | 25 | 43 | 25 |
| Wrong step status on those 129 draws | 36 | 21 | 39 | 21 |
| Semi-ruled, fully granted party and style subset, 45 draws | 12 | 12 | 21 | 15 |
| Original predicted centers displaced vertically outside their interval | 16 | 0 | 24 | 0 |
| Hard geometry failures | 55 | 55 | 53 | 56 |

A step has a normalized shipper, consignee and notify right-edge range of at least .032. The 45 granted draws represent only 15 covers. One of those real covers was stepped. Across all semi-ruled sources with these roles, the selected [local evidence rule](../../src/document_ocr/synthesis/flow_v8/physical_form.py#L609) changed no source geometry compared with the previous X solver on 247 training and 45 validation covers. It extends only locally evidenced party-to-party links to the existing .20 grid range. The previous ordinary .11 relation limit remains for other links. No strokes are added. A broader adjacency-only candidate shifted 14 training and 13 validation source controls and was discarded.

The three additional V8.3 geometry failures have undersized cargo, two with separate schedules. The residual semi-ruled gap remains material. Better alignment on a fixed sample does not establish a checkpoint ranking or better KIE performance. The controls have been examined in development. Fresh independent evaluation is still needed.

## Verification and reproducibility

* Across 2,204 inputs and 65,899 leaves, the new allocator caused zero newly broken active minima, vertical center exclusions, overlapping pairs detected by the geometry gate, or primary switches. The original Y pass switched the primary on one validation source and one draw.
* I also perturbed all vertical split ratios and added repeated cargo roles on one-third of 12,000 deterministic trials. The initial prototype sorted by physical y alone. A rounded pair of coincident cuts broke propagation in one trial. Ordering cuts by the next subtree's preorder rank fixes that dependency even with equal coordinates. The final pass covered 358,437 leaves with no new floor failures, vertical center exclusions, inversions, frame shifts or owner changes. A private exploratory process exited with a segmentation fault on its first launch. Replays with Python's fault handler completed and exposed the separate deterministic tied-coordinate case. The process failure itself did not recur.
* Ruff and mypy (silent dependency following) passed on the solver and new test file. The [ten regression tests](../../tests/test_flow_v8_physical_solver_regressions.py) and [existing physical suite](../../tests/test_flow_v8_physical_contract_and_hygiene.py) passed, 31 tests in 9.73 seconds. They include the tied-cut reproducer, legal compact split, donor allocation inside parallel columns, ownership limits, tolerance and open-wall controls.
* In six CPU passes over 367 inputs per version (94 validation plus 273 V8.3 draws), median CPU time per cover fell from 96.37 to 58.67 µs for Y and 291.50 to 260.31 µs for X plus Y. Peak process RSS was 612,940 KiB across both, including imports and replay data. These timings exclude model inference, generation retries, rendering and OCR.
* The solver is meant to run once on the sampled tree. Applying it again to its own output can release further slack or create new ties. It is not idempotent. A separate second Y invocation moved a cut by over .001 on two validation controls, nine training controls and 12 model draws. Production applies it once. These numbers characterize an unsupported repeat operation.
* Private reproduction material is in `r38-stationery-fixes-20261227/ancestry`. Use `samples.py` with the original audit draws, `before.py`, `score.py`, `causes.py`, `registered.py`, `semiprobe.py`, `score2.py`, `fuzz.py` and `benchmark.py`. No retraining, paid processing or GPU work was needed.
