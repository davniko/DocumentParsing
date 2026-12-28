# Stage B. What the geometry model receives

The [input audit](../r38-preclerk-20261227/parity.md) identified two independent issues. The same saved tree replayed through the topology codec and the geometry trainer exposed different conditions on 1,193 of 1,564 training covers and 76 of 94 validation covers. On partial tables the training interpolant also approached equal widths, contradicting available evidence on 804 cargo and 399 freight training covers. The [width experiment](../r38-preclerk-20261227/widths.md) explains why imputing a single best guess as truth is unsafe.

## Conditions and evidence

[trainer.py](../../src/document_ocr/synthesis/flow_v8/trainer.py) consumes the same record resolver as [grammar.py](../../src/document_ocr/synthesis/flow_v8/grammar.py). Unknown count, observed absence and a single column have separate control IDs 0, 1 and 2. Only K ≥ 2 activates width geometry. Invalid counts fail. The structural K can describe a provisional proposal even when that proposed count has no direct count supervision. V2 exact counts and lower bounds remain separate targets. A lower bound m uses survival probability at m even when there is separate evidence for structural K. The count logits remain auxiliary. Sampling gets its K from the topology.

Direct centered log-ratio (CLR) supervision of all widths requires both K−1 observed interior cuts and a supported column count. The latter is either exact or independently corroborated by the compiler. Measuring the available prefix cannot by itself prove the location of the last column's right boundary. The fresh B1 build gives the following counts on 1,564 staged F training covers. Rows overlap.

| Evidence or diagnostic | Cargo | Freight |
|---|---:|---:|
| Active geometry | 1,386 | 705 |
| Unknown count control | 178 | 215 |
| Absence control | 0 | 644 |
| Exact count targets | 807 | 901 |
| Lower-bound count targets | 383 | 106 |
| Direct CLR targets | 336 | 160 |
| Fully observed prefix withheld from direct CLR | 12 | 4 |
| Observed interior cuts | 1,100 | 869 |
| Heading gap intervals | 2,709 | 1,818 |
| Divider labels | 1,552 | 1,222 |
| Inset labels | 528 | 196 |
| Incomplete tracks that equal shares would contradict | 814 | 399 |

The last row replays the old equal-width endpoint on the **new** evidence. The cargo increase relative to the old audit coincides with 62 additional accepted cargo intervals. Of 348 and 164 previously complete-looking width sets on training covers, all except 12 and 4 retain direct CLR after count corroboration. In a separate replay on the old compiled artifact, which lacks the new corroboration data, only 75 and 71 qualify under this support rule. Recompile for training. Loading the old weights alone cannot supply the evidence.

## How a partial table participates

[table_codec.py](../../src/document_ocr/synthesis/flow_v8/table_codec.py) packs a feasible interval per cut on the CPU. A point has a singleton interval. A heading gap supplies bounds. A missing cut begins free inside its owner. Subtract the cut ordinal times float32 epsilon to reserve one representable step per column. Apply the inset lower bound, a final reserved step, prefix maxima of lower bounds and suffix minima of upper bounds. Contradictions raise errors.

At each training draw the code samples inside those intervals, sorts and restores the ordinal offsets. Both sequences of bounds are now nondecreasing. At least the first i draws respect upper bound i, and at least the last K−i draws respect lower bound i. Hence ordered draw i must respect both, including exact points. Padded cuts sort behind all active cuts. Missing insets are drawn inside the first column and the existing sampler range. This produces a feasible latent endpoint for the interpolant in [flow_model.py](../../src/document_ocr/synthesis/flow_v8/flow_model.py). The directly supervised CLR remains the measured vector where available. Point errors, interval hinge, divider, inset and count objectives keep their own masks. No sampled value receives a new gold loss. The constrained proposal is not an estimated posterior. It still affects the distribution of intermediate network inputs and consumes random draws. No empirical claim about learned widths follows from feasibility.

## Independent tests

* Load train and validation from the independent B1 build. For each of 3,389 pages compare every tensor from inference packing of the topology encode/decode round trip against its training equivalent in chunks of 48, matching the padded size. All match, including structural features, relation matrices and controls. This proves parity for the same decoded tree. A sampled tree may differ.
* Use a CPU generator seeded 199 per stratum, 32 draws per active track, then decode CLR and require finite values, positive active widths, zero padding, point and interval compliance within 0.00001 of owner width, inset containment and identical direct CLR where supervised. Zero failures in 108,704 track draws across 1,564 training covers, 1,650 other training pages, 94 validation covers and 81 other validation pages. Of these, 66,912 draws are on training covers.
* Try NaNs solely in masked labels on a 12-row validation fixture. Originally either table divider produced a NaN loss and 22,604 nonfinite gradient elements. Borders produced 22,356. Hidden height, sidebar and leaf-box values could poison the reported loss too. There is no evidence the original corpus actually contained such NaNs. Select valid targets **before** arithmetic. Under repeated identical random seeds the controls and individual perturbations now all return 21.9507828, finite and identical gradients. The [regression tests](../../tests/synthesis/test_flow_v8_table_path.py) include a combined perturbation and contradictory evidence tests. The stage 0, 1, 2 and table path modules passed all 22 tests.
* Independent anchor masks select only leaf nodes, have no cross-tier overlap, and use true for center and false for left **within** their mask. Training covers provide 12,583 explicit labels including 308 centered, plus 724 inferred including 282 centered and 71 with recorded dissent. Other training pages supply 1,015 explicit and 520 inferred. Validation contributes 701 explicit and 26 inferred. Separate masks preserve the large difference in class mix. No new anchor head, inference behavior or loss was introduced.

## Performance and scope

Replayed the first 256 frozen v8.3 training pages on one CPU thread. Alternated the three original modules and the revised modules in one process, using the same decoded inputs, a warm-up and 11 paired measurements per path (31 for tables). Loaded the production full multipage v8.3 geometry weights strictly, forced self-conditioning for each run, and used a batch of eight with dropout seed 44 and generator seed 2. Forward plus backward includes gradient clearing and no optimizer update. A previous profile showed 512 canonicalizations per 256 training pages. Reusing the resolved result eliminates that duplication and covers the extra cost of preparing bounds in bulk.

| Median milliseconds | Before | After | Middle 50% before → after |
|---|---:|---:|---|
| Table packing with count resolution | 4.07 | 3.28 | 3.29–5.03 → 2.78–4.36 |
| Topology inference packing | 295.6 | 301.1 | 271–306 → 289–310 |
| Full training packing | 500.3 | 514.1 | 475–566 → 475–529 |
| Forced self-conditioned forward and backward | 931.7 | 954.8 | 890–1,105 → 918–1,056 |

Median differences in the last three rows are within 3% under concurrent load. A separate interleaved pass gave 359.6 → 315.3, 624.2 → 611.5 and 1,126.4 → 1,101.6 ms on the same three paths. The ranges overlap and do not support claiming a speedup or a clear throughput penalty. With 128 padded nodes the packed dataset grows from 39,250,432 to 39,438,848 bytes per 256 records (+0.48%). Each record adds 96 bytes of bounds and five bytes per padded node for future anchors. The matched two-model process peaked at 1,369,380 KiB RSS.

Also loaded B1 independently in a fresh process. Peak RSS was 1,301,060 KiB against 1,288,704 KiB for the original code with the frozen compile. The new build packed 256 pages in 421 ms median and completed a forward/backward in 1.041 seconds median with finite gradients. These separate runs use different artifacts. This checks execution and checkpoint compatibility only. There was no GPU work, training run, generation-quality comparison or KIE evaluation. Corrected masks and conditions only affect learning when the models are subsequently trained.
