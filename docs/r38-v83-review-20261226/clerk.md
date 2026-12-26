# A concrete route from the present data to a learned Clerk

## What we can already recover

The [V8.3 manifest](../../artifacts/flow_v8/dataset_r38_v8_3/manifest.json) counts 1,658 covers, of which 1,564 train and 94 validate. 1,585 have soft geometry and 73 strict. Each compiled leaf can carry a proposal, separate grants on coordinates, role, kind and style, or a mixture. The layout files do not contain a complete set of shipment facts, their written mentions, exact target cell, chosen alternatives, space budget and continuing record identity. The [V2 release](../r38-flow-v7-v2-targeted-reprocessing-2026-12-24.md) explicitly supports partial targets.

I checked the underlying `extraction-12823` proposal and review files against `ml-release-12823-v2/index.jsonl` and both compiled splits. The diagnostic in `root/labels2.py` reconstructs the [physical page key](../../src/document_ocr/synthesis/flow_v8/compiler.py#L1330) from source digest and page index, checks one compiled page per key and filters reviews to the exact proposal digest in the V2 index. No joined review had a stale digest. These are counts of **candidate** supervision in stored observations. All 2,774 joined review pages had false training approval on the indexed and raw proposal records. Existing downstream grants remain scoped. This inventory makes no new grant and does not transfer strings.

For each matched leaf I compared its initial clerk line IDs with the second reader's independent classification on that native line. I counted a candidate if the review had a single span marked entry in the same region. I then required a V2 semantic role grant and the same role across that grant and both readers. This simple screen makes no claim to span completeness, physical fit, or distinction between a correctly classified cell and a value placed under the wrong heading.

| Staged pages | Training covers | Training riders | Validation covers | Validation riders |
|---|---:|---:|---:|---:|
| Compiled | 1,564 | 1,232 | 94 | 57 |
| With associated second review | 1,470 | 953 | 89 | 40 |
| Proposed entered line memberships on reviewed leaves | 82,545 | 24,830 | 5,025 | 1,298 |
| Same region, single entered span | 76,787 | 20,740 | 4,731 | 1,132 |
| Also same granted role | 39,687 | 4,867 | 2,251 | 256 |
| Pages with at least one such candidate | 1,317 | 380 | 73 | 14 |

Training cover counts with at least one such line are 1,087 shipper, 1,094 consignee, **1,031 both**, 633 B/L number, 516 booking, 879 loading, 1,058 discharge and 267 delivery agent. These are opportunities for local anchors, partitioning and occupancy. The broad cargo canvas contains 10,428 matching line memberships across 495 covers. A canvas identity is weak supervision for which equipment owns a number. Even the staged legal backs provide 78 pages with candidate B/L entries. Inspect mixed and repeated forms before treating their labels as pure legal matter.

## Cargo grouping is a different problem

On the reviewed pages I compared multisets of record type plus exact set of native line indices. A review span supplies its native line index. This ignores within-line boundaries, continuation semantics, owner identity and order. A match can hide errors. A mismatch can arise from valid alternatives such as treating a note separately. An empty comparison contributes no complete positive.

| Grouping diagnostic | Training covers | Training riders | Validation covers | Validation riders |
|---|---:|---:|---:|---:|
| First records on reviewed pages | 8,213 | 4,614 | 512 | 256 |
| Second records | 9,115 | 4,413 | 547 | 261 |
| Individual matches | 4,949 | 2,874 | 328 | 199 |
| Of which container rows | 1,254 | 768 | 73 | 34 |
| Pages with a match | 1,310 | 690 | 83 | 32 |
| Either side has a record | 1,470 | 833 | 89 | 39 |
| Identical nonempty grouping | **129** | **183** | 15 | 12 |

This is why a complete page requirement would squander good examples, and why training from every proposal as a fully labeled packet would give false certainty. The 7,823 individual matches include 3,472 clauses, 2,022 container rows, 1,501 goods records and 828 summaries. They can support different tasks. They are correlated by page and family. Recheck centroids, exact spans, mixed ownership, partition completeness, adverse evidence and duplicate reading before using any. Preserve the existing isolation split and leave KIE validation and external panels outside supervision. Use the existing [packet verification work](../../scripts/r38_refine/verified_packet.py) and [ownership screen](../../scripts/r38_refine/visible_identity.py) as evidence inputs. A model recovering a region from observed text sees an easier problem than a generator deciding whether, where and how to print that text.

## What to build and measure

### 1. Correct the transaction and print contract

* Use typed objects for shipment facts, optional disclosure and each rendered mention. Give each fact an owner, role, occurrence identity and, where needed, a package level, equipment key, basis, unit or temporal meaning. Keep explicit blanks, repeated values and withheld facts distinct. Preserve full unprojected shipment data separately from the answer derived under the OCR policy.
* Give every print decision a page, slot or canvas, bounding range, caption, line fragments and render result. Include the first blocked placement and the alternative chosen. Generate notes about attachments and sheet counts only from the actual final plan. A new packaging or material detail in enrichment needs a corresponding checked fact or must be rejected before rendering. Keep valid blanks and interrupted records.
* For charges, rate × applicable quantity must equal extension at the declared precision. Lump-sum quantity is one. Differentiate per-bill from per-unit, and constrain size-based charges to matching units. For documents with two package families and no unit-level decomposition, print a supported generic counting unit or clear bare quantity. Do not copy the first package family across the total.
* Independently reconstruct evidence after Paddle. Check both directions, including omissions and plausible OCR values with the wrong owner. Require caption or meaningful local context where policy calls for it. Never feed source pointers into the KIE input. They enable diagnosis, while the independent decision must hold on the surviving input.

The [historical stress test](../r38-baseline-build-20261226/pair.md) uses 1,544 intermediate donor candidates. I reran a separate count on the actual 1,488-row arm. Among 386 multi-line goods items, 158 have quantities for every package line and every equipment placement, with the placement sum equal to the sum of all lines and different from each individual line. These include **142 mixed-family items**, with 524 placements total over all 158 additive items. The same test gives **zero additive items** among the 18 multi-line items in V8.3 and 17 in V8.2. This reveals a missing stress case for a paired Clerk comparison. It does not show 142 corrupt donor labels. Check nested, additive, unspecified and repeated presentations explicitly. The current schema alone cannot specify every intended link.

### 2. Establish what the existing forms can support

Freeze the V8.3 weights as a reversible engineering control. Collect observed form geometry, first proposal, each resample, selected geometry and final physical ink. Include rejected and exhausted rows. Separate safety failures from uncommon arrangements. Test revision of the boundary predicate against the [verified adjacent real fields](ancestry.md) as positive examples and malformed overlaps as negative examples. Preserve physically feasible adjacency. Preprinted originals and freight prompts can sit above cargo. Differentiate duplicates with no purpose from multiple signatures, offices, roles or payment choices.

Use the same blinded real form groups to ask two questions. Can a known placement be reproduced inside its own form? Given the same role set, content demand and caption area, can it be fitted to a generated form without losing mandatory disclosures, extreme shrinkage or forced overflow? Ineligible assignments need an explicit reason such as no semantically legal cell, blocked writing area, unreadable scale or no valid page cut. Record all attempts including failures. If the second test remains weak while the first works, revisit Flow's conditioning, selection or column semantics. Aggregate IoU does not resolve that question.

### 3. Learn decisions where we have evidence

| Responsibility | Condition on | Predict | Validate independently |
|---|---|---|---|
| Shared document style | Form family features, roles, observed area and disclosure classes | Correlated casing, abbreviations, type hierarchy, spacing and repeat conventions | Within-bill agreement, variability across bills, OCR fragmentation, per-role sizes, clipping |
| Local placement | Facts and required mentions, compatible cells, nearby captions, competing content and fit | Candidate cell or free area, repeated or blank occupancy, anchor, permitted interruption and span | Top choices and feasible alternatives on held-out families, role ownership, omission errors and distractor swaps |
| Cargo composition | Ordered and optional tracks, packages and unit hierarchy, all mentions, residual space | Record grouping, column binding, width and alignment, notes, totals, continuation or pagination | Exact group membership, ID-to-quantity and measure binding, possible cuts, repeated header and total integrity |
| Packet choice | Available roles, measured demand, required disclosure, document type, production ingestion policy | Page roles, carryover and repeat references, back-sheet placement | First overflow reason, later-only core evidence, pages and tokens per role, attachment pointer consistency |

A shared style variable can encode correlations. One rigid spelling or size throughout every cell is unjustified. A branded heading, a typed office block and a handwritten addition may have different sources. Use a physically executable renderer and exact validation for containment, overlapping blocks, glyph coverage, actual ink and rule intersections. A bounded cell pointer or horizontal fit test alone cannot give those guarantees.

Compare a conditional empirical baseline with a learned scorer for feasible placements before committing to a joint neural planner. Learn row grouping and ordering from partial observations with explicit masks. A stable identifier must survive movement and page cuts. Measure uncertainty and adjudicate held-out cases where two valid arrangements differ. Compare with the real distribution of alternatives, as a single observed choice may be one of several valid choices.

### 4. A compact, informative comparison before spending on KIE

Use the existing requests as a regression suite and a fresh disjoint seed bank for confirmation. Predeclare matched arms, seeds and purpose. Keep historical donor controls and an independently sampled synthetic arm. A disjoint family development population of observed forms is useful as an experimental control, with reuse restricted to the approved lane. Keep it separate from a donor-free release.

1. Cross current and revised Clerk on the same saved blank forms, with identical typed facts, disclosure intents and capture profile. Save both successes and failures. Hold packet plans constant for the local placement test. Then allow replanning and measure newly feasible, displaced and lost fields.
2. Cross both Clerks with observed and generated forms, matched on requested role set and capacity. Inspect success by family, declaration type, equipment count, capture profile, destination and page role. Use identical compatible requests, keep incompatibilities in the denominator, and randomize across feasible forms within strata. This identifies layout versus placement interactions. Separate changing the sampler from changing the writer.
3. Include ownership, quantity, continuation, omitted-value and caption controls. Run original and adversarial pairs through the complete acceptance path, with honest negatives such as genuinely blank captions and genuine alternate labels. Demonstrate repair on the concrete errors and retention on permissive controls. Test multiple independent pages and families. Zero misses in 200 independent cases would still allow roughly 1.5% error at a one-sided 95% bound. For rare classes the relevant denominator can be much smaller.
4. Recalculate [input coverage](inputs.md) and [density](density.md) at the same supply and actual production input lengths. Report paired uncertainty, candidate fidelity, first-draw and accepted yield, family diversity, count of usable positive and negative relations, OCR survival, separate UAE/Egypt results and worst shifts. Hold out fresh groups for a single confirmation after development.
5. Pay for paired KIE training when the critical semantic regressions are fixed, the new pipeline preserves supported relations on the held-out screen and improves several consequential real-input gaps at acceptable yield. Use the same frozen evaluation policy, optimizer step budget and [baseline controls](../r38-r34v2-baseline-build-2026-12-26.md). Differences in training content, reachable shipment strata and vocabulary still require explicit reporting. No proxy establishes superiority to R34v2.
