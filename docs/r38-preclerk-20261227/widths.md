# Can the missing table widths be recovered?

**Most partial tracks have usable constraints. A much smaller number have identifiable widths.** Existing header measurements can give the flow a substantially better training path than interpolating toward equal widths. They do not determine the correct printed column meaning. In 204 cargo tracks I produced two different lists of semantic column functions under the current plan constructor while keeping the number of columns and every observed cut fixed. All altered cuts stayed within their allowed heading gaps.

This is a training-only masking study on v8.3. No new documents were processed, no generator was retrained, and no validation or extractor split was opened by these probes. It tests recovery of existing reference coordinates. Model output, OCR transfer and causal extraction gains are outside this test.

## What is actually measured

The [source column verifier](../../scripts/r38_refine/verified_columns.py#L315) distinguishes the first text anchor, open starts at the left of the next heading, and measured stroke centers. The [v8 compiler](../../src/document_ocr/synthesis/flow_v8/compiler.py#L617) restores header gaps from pixel searches and converts starts and gaps to a fraction of a table owner's width. The [packer](../../src/document_ocr/synthesis/flow_v8/trainer.py#L177) separates the first inset, then reads K−1 interior positions for a chosen K. These positions are termed cuts below. They mix physical rules and text starts and are not uniformly certified physical walls. K can be exact, a positive lower bound or a proposal.

For every measurement below I used only the 1,564 training covers with staged role F as the starting pool. A table enters the principal masking panel only when it has an **exact positive terminal K** and every interior cut available and increasing. This leaves 75 cargo tables in 17 isolation groups, with 215 cuts across 290 widths, and 71 freight tables in eight groups, with 340 cuts across 411 widths. The sample is clustered. For cargo, all 23 two-column and all 14 three-column tables each come from one group per K. For freight, 64 of 71 tables are six columns and span just three groups.

For each query I excluded all references sharing the isolation group, shipment split group **or** visual cluster. References come from the same table type. The empirical predictors use only other groups and do not read proposal starts or the hidden target. For every masked position with index j, I tested the following.

1. Equal widths predict j/K. Local interpolation uses the midpoint of the two remaining adjacent cut positions, including 0 or 1 at the ends. I retain ordering failures of the equal-width estimate in the error.
2. On queries with external support at the same K, I compared the median vector of group medians and the nearest group median vector by mean absolute distance over the remaining observed cuts. A group is represented by its coordinate-wise median. No target-document family ID is needed to choose the nearest vector.
3. I then retained the local ordered heading gaps accepted by the independent group agreement check. The gap methods use no observed cut from the query table. I used the gap midpoint, its right edge, or that edge minus a measured offset. For the last method, take the median of right edge minus known start within each reference isolation group, then the median of those group summaries, pooling across K within cargo or freight. Bound each result to its own interval and enforce ordering and minimum spacing jointly. I also ran this with all query cuts hidden simultaneously.

The gap study intentionally retains **same-document heading evidence**. It tests whether a processing pipeline with the real source in hand can extract better supervision. A generative model cannot consult those headings for a new form unless a separate generator supplies equivalent evidence. Gap and cut labels can come from the same source observation. The estimates therefore do not constitute independent relabeling accuracy.

## Recovery experiment

Mean absolute error is expressed in percentage points of owner width. Each cut contributes once. Values in parentheses average the isolation-group means equally.

| Method | Cargo, 215 cuts | Freight, 340 cuts |
|---|---:|---:|
| Equal widths | 12.99 (9.64) | 12.85 (8.92) |
| Neighbor midpoint, one hidden | 10.27 (8.38) | 4.87 (3.77) |
| Heading gap midpoint | 5.52 (4.02) | 5.94 (5.12) |
| Next heading's left edge | 2.34 (2.57) | 0.91 (1.42) |
| Next heading's left edge less cross-group offset | 1.45 (1.73) | 0.50 (1.06) |

Equal widths inserted into an otherwise observed table violated neighbor ordering on 31/215 cargo and 189/340 freight cuts. Local interpolation made zero such violations. On the common subset with an eligible reference at the same K the result depended strongly on table type.

| One hidden, matched K available | Cargo, 164 cuts on 38 pages | Freight, 334 cuts on 69 pages |
|---|---:|---:|
| Equal widths | 8.73 | 12.81 |
| Neighbor midpoint | 7.50 | 4.83 |
| Across-group median at K | 2.69 | 5.88 |
| Nearest group by remaining cuts | 1.78 | 5.49 |

The remaining cuts help for cargo. The freight lookup trails even local interpolation. This reference scheme has limited practical reach because most actual partial tracks have **zero** observed cut positions.

With **all cuts hidden together**, the gap offset method produced the same cut errors as above and improved on equal widths in all 17 cargo and eight freight groups. The following table compares reconstructed column widths, which depend on differences of adjacent cuts.

| Simultaneous width errors | Cargo, 290 widths | Freight, 411 widths |
|---|---:|---:|
| Equal widths | 13.57 | 7.22 |
| Heading gap midpoint | 7.46 | 6.45 |
| Next heading's left edge | 2.05 | 0.52 |
| Cross-group offset | 1.77 | 0.44 |
| Cross-group offset, 90th percentile | 2.59 | 1.03 |

The offset recovered the widest column on all 75 cargo tables and preserved the renderer's width-based cargo function sequence on all 75. This checks agreement with what the same code does given original positions. It does not validate those functions against actual heading text. Only 25/75 and 31/71 tables had **every width** within one percentage point of its reference. The worst single cargo cut missed by 16.95 points. The one-point band describes the errors without changing any labels.

### Sensitivity to incomplete labels

I also hid the known cuts on actual incomplete tracks with full gap coverage. I used only complete exact-K tables outside the three exclusion keys as references. The 182 visible cargo cuts on 72 partial tables across 26 groups gave 10.00 points error for equal widths, 1.46 for gap midpoint, 2.13 for the next heading edge and **1.32** for the measured offset. For 70 freight cuts on 22 partial tables across six groups they gave 11.44, 4.11, 1.58 and **1.08**. The worst cargo offset error was 16.97. These are visible cuts on selected tracks. Missing cuts can have a different error distribution.

There are reasons to be especially careful about a single offset. On seven cargo open starts from partial tables the next heading's left edge was already exact by construction. Subtracting the offset produced 1.40 points mean error. On the 92 visible cuts from partial cargo tables with exact K the midpoint slightly beat the offset, 1.05 vs 1.20. Expanding the training and query panels to all tracks with every cut at a provisional K and complete gaps, including censored counts, changed freight cut error to 1.32 with the offset vs 1.05 for the unadjusted edge. Across groups equally weighted, that ordering reversed to 2.33 vs 2.83. This is a feasibility study with small, uneven support. It justifies distinguishing measured walls, open anchors and uncertain positions.

## Feasibility on the actual partial tracks

I fixed each measured position exactly and used the compiler's corroborated interval only on missing positions. With only ordering required, every partial track admits a solution. I then required survival of the current [cargo](../../src/document_ocr/synthesis/flow_v8/renderer.py#L706) and [freight](../../src/document_ocr/synthesis/flow_v8/physical_form.py#L1076) constructors. They keep interior cuts strictly between 0.01 and 0.99 and require 0.015 spacing. For strict edges I used a 1e−9 inward offset. Propagating lower bounds forward and upper bounds backward determines the feasible range of every cut at a fixed K. If a bound crosses its counterpart, no ordered solution satisfies that specification. These are geometric constraints. They do not prove header text or body entries fit.

| Active partial tracks | Cargo | Freight |
|---|---:|---:|
| Total | 1,031 | 540 |
| No measured cut | 952 | 517 |
| Exactly one missing cut | 72 | 25 |
| Every missing cut has a gap and a feasible joint solution | 822 | 429 |
| Of those, zero measured cuts | 751 | 407 |
| Of those 822 / 429, exact K | 70 | 19 |
| K is a lower bound | 96 | 12 |
| K comes from proposal | 656 | 398 |
| Fully bounded but incompatible with constructor spacing | 1 | 0 |
| At least one missing cut without an active gap | 208 | 111 |

The one partial failure has six provisional columns and misses spacing feasibility by 0.000088 of owner width. This is a specification boundary. It warrants retaining the measured observations with a conflict receipt, without shifting a measured wall. Among complete-at-selected-K tracks there is also one cargo spacing incompatibility. Neither affects the exact-K complete-panel results.

I applied the empirical estimate to missing positions and clamped it to the feasible ranges, in order, preserving measured positions. I then invoked the actual plan constructors. On the 822 and 429 fully bounded feasible tracks, the resulting plans all retained K. This gives proposals for 2,642 and 1,771 missing positions. Of those proposals, 225 and 14 touch a heading gap boundary within 0.000001. Treat them as candidates requiring adequate text clearance in a physical fit check. No labels were overwritten.

**Feasibility does not determine the answer.** The median feasible span per missing cut in this population is 8.79 cargo and 10.41 freight percentage points. At least one span exceeds 10 points on 656 cargo and 408 freight tracks. To check whether uncertainty matters downstream, I generated four solutions per cargo table. These were the offset-based fill, midpoint of feasible extrema, and each extremal vector moved 2% toward that midpoint to avoid rounding at a spacing boundary. For each I called the actual plan constructor. Only same-K solutions were compared. In **204/822** cases the ordered lists of assigned semantic functions differed. The count breaks down as 9 exact-K tracks, 24 at a lower bound and 171 at proposal K. These constructions establish a lower bound. There may be further solutions. [Cargo function assignment](../../src/document_ocr/synthesis/flow_v8/renderer.py#L756) uses the widest column and narrow-column thresholds. Small changes in width can therefore change what the document says.

## Consequences for processing and training

- Recover the observed column heading sequence and its roles separately from the wall locations. Record wall center, text anchor or interval as separate observation types. Keep header and body rule flags independent. Exact K, right-censored K and proposal K must remain distinct in both the sequence loss and geometry conditioning.
- The 70 cargo and 19 freight partial tracks with exact K are the clearest first test of interval-aware geometry. On remaining fully bounded tracks, first resolve or sample a feasible count with the evidence retained. A confirmed prefix must not become a terminal label. On incomplete interval coverage, preserve local observed terms without inventing closed intervals.
- Given a count and semantic plan, infer a distribution of ordered cuts under the heading and print constraints. A learned offset is a useful baseline. It should not be permanently baked into a renderer. At training time, feasible sampled states can replace the contradictory equal-width endpoint while retaining the direct observation masks and marking imputed dimensions separately. Compare against a model that trains on complete tracks plus separate partial evidence terms. Measure performance with deliberate group-held masking, calibration of uncertainty, preservation of semantic assignments, clearance and count retention after print.
- The strongest empirical signal here comes from the heading envelopes. Any proposal to pretrain solely on unlabeled partition boxes should explain how it will recover that signal. At synthesis time the generator will need to infer or generate a plausible heading scheme and geometry together, or reconcile them before the Clerk writes entries.

### Reproducibility

The private directory contains `tracks.py` for evidence reconstruction and bounds, `masking.py` for leave-group-out predictions, `stress.py` for partial-table controls and `endpoints.py` for simultaneous reconstruction and direct plan checks. Run those files separately with a CPU torch Python from repository root with root and src on PYTHONPATH. They read only the v8.3 training JSONL through the existing split loader. Aggregate outputs are in matching log files. The exclusion of a shared visual cluster is an additional check over shipment and isolation groups. The group count and selection limitations above preclude a population-wide precision claim.
