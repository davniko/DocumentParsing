# What would restoring the original region labels recover?

[Return to the layout experiments](../r38-flow-v7-supervision-and-layout-experiments-2026-12-24.md) · [Original audit](../r38-flow-v7-post-training-second-audit-2026-12-24.md)

24 December 2026 · R38 V2 · Offline audit only

**There are useful positive labels in the masked population. Filling it from the original reader would also import systematic errors and would leave the geometry bottleneck largely intact.** A proposal can have a plausible name even when it combines two requests, captures only part of one, lacks a reliable boundary or misses a neighboring field. A complete row of names cannot establish that the inventory is complete.

## Population and methods

I used the December 24 refreshed V2 and its pinned predecessor, the corrected 12823 measurement archive, original cell and attribute reviews as represented in the audit, and the sealed local and freight panels. The two publications and panel inclusion rules are documented in `docs/r38-flow-v7-v2-targeted-reprocessing-2026-12-24.md`, lines 7–22 and 86–109. I verified the release and field hashes, upstream independent receipts, page identity and slice digests via `scripts/r38_v2/source.py` lines 38–102 and 171–208. I joined using source page and region ID, including original slots entirely omitted from the fields view. Every summary below counts each proposal once unless stated. No data labels were changed.

* **Released** means at least one approved component on a page. **Held page** means eligible but no released component. **Missing pair** means one or both type components of a proposed region lack a current grant, including absent slots on partially represented sheets. XY denotes all four currently granted coordinates. Noncargo removes any slot named cargo header or canvas by either original reading. This preserves freight and container fields unless explicitly excluded.
* **Pair match** requires the original role and kind both to be non-null and identical to the cell reading. **Conflict** means at least one component explicitly differs where both supplied it. The remainder is unresolved. Counts include abstentions in the denominator. The cell reviewer was blind to original names but used the proposed locations and initial OCR owners, as specified by `scripts/r38_refine/adjudicate.py` lines 92–124 and `adjudicate_schema.py` lines 79–95. It was explicitly asked to name even poorly grouped cells. Its agreement cannot validate an unseen field, the boundaries, or ownership.
* The 3,760 eligible pages comprise 1,924 covers, 1,373 riders and 463 legal pages. All 1,649 released covers had two usable reads, including 65 comparisons retaining a deduplicated abstention. Of 275 held covers, four had no usable first reading and 241 had a usable second. No page with an unavailable first reading enters a slot denominator. All measured slots on eligible held pages remain outside training. No protected pool was added.

| Population | Pages with first read | Pages with second read | Proposed slots | Exact pairs | Direct conflicts | Pages matching every pair |
|---|---:|---:|---:|---:|---:|---:|
| Released covers | 1,649 | 1,649 | 48,928 | 42,338 | 5,517 | 36 |
| Held covers | 271 | 241 | 8,491 | 6,287 | 1,034 | 1 |
| Released riders | 704 | 672 | 8,511 | 6,581 | 1,046 | 68 |
| Held riders | 664 | 388 | 6,907 | 3,046 | 537 | 45 |
| Released legal | 176 | 176 | 2,247 | 1,861 | 287 | 37 |
| Held legal | 285 | 53 | 4,762 | 654 | 110 | 6 |

On the released covers, role alone matches everywhere on 217, role plus a broader kind on 46, and both coarsened components on 60 using only the V2 mappings in `scripts/r38_v2/contract.py` lines 6–19. The exact pair matches on 36 fall to 21 when each slot must be called primary or distinct (24 if repeats are allowed). Of 42,338 pair matches, 549 are explicitly called compound, fragment or artifact. Separate attribute reads reported omitted cells on 49 of 1,491 released covers they assessed. An empty omission list is still only a review result.

## Where the losses concentrate

| Noncargo slots on released covers | Slots | First supplied both | Exact pairs | Direct conflicts | Exact and primary or distinct |
|---|---:|---:|---:|---:|---:|
| Currently both types supplied | 26,779 | 26,779 | 26,575 | 204 | 26,534 |
| Missing one or both types | 18,673 | 17,911 | 12,395 | 5,214 | 11,681 |
| Of missing, four coordinates | 1,996 | 1,856 | 621 | 1,218 | 621 |
| ↳ Only role supplied | 622 | 540 | 15 | 480 | 15 |
| ↳ Only kind supplied | 501 | 493 | 35 | 451 | 35 |
| ↳ Neither type supplied | 873 | 823 | 571 | 287 | 571 |
| Of missing, wholly masked in release | 15,655 | 15,061 | 10,996 | 3,802 | 10,310 |
| Of missing, omitted from release order | 924 | 904 | 752 | 136 | 727 |

Rows below the first two are subgroups. The unlisted 98 missing slots carry some incomplete observations. The near-perfect agreement on accepted pairs is partly a consequence of screening on agreement. The severe residual conflict in singly typed boxes is also selected. Among the 834 covers with positioned missing types, only 237 agree on every such slot, 580 have at least one explicit conflict. Giving each of their 190 isolation groups equal influence puts pair agreement at 37.4% versus 31.1% pooled. In the 18,673 broader missing set the corresponding figures are 55.8% and 66.4%, with 10,584 slots in one group. Many records do not imply independent form diversity.

**Role-specific contrast on missing pairs.** Among original noncargo names, loading port matches both components on 484/485, discharge port 390/390, shipper 337/337 and consignee 314/314. The numbers still called primary or distinct are 482, 389, 333 and 312. For declared value the role matches on 637/647 but the pair matches only 144. For SCAC those counts are 260 and 49 of 261, and for voyage-only 171 and 80 of 171. Original other-static-box has just 387/1,834 pair matches. Recovering a named function, selecting its physical kind and deciding a compartment's extent need separate evidence.

## A cross-check that did not select for agreeing with the first answer

The previous V2 had a targeted sample of 567 positioned, incompletely typed cells on 254 covers from 143 isolation groups. Every cell had two later AI visual assessments of the highlighted field and two separately ordered paid requests, local and wider context. Two wider crops lacked an answer. I define a four-view proxy only when both visual assessments say single, all four supply the same complete pair, and both paid readings cite a caption or drawing for a single request. I computed this **before** checking the initial labels, final grant, historic pilot, shared controls or other release rules. The two paid calls share one model, the agents can share biases and all views inherit the crop. This tests consistency with another instrument. It is not measured precision against human truth.

| Selection stratum | Reviewed | Four-view proxy | First matches | Explicit first conflict |
|---|---:|---:|---:|---:|
| Missing kind | 140 | 64 | 30 | 34 |
| Missing role | 35 | 11 | 5 | 6 |
| Geometry alone | 155 | 117 | 100 | 17 |
| Membership or instance objection | 189 | 33 | 20 | 13 |
| Earlier pilot, across the four strata | 48 | 22 | 14 | 8 |
| **Total** | **567** | **247** | **169** | **78** |

* On those 247, the original second read matches 153. Both original readers missed the proxy on 36. On the 122 where the original pair readings explicitly conflicted, the proxy matches the first on 57, second on 42 and neither on 23. No general preference for the second is justified. On 123 with identical original labels and a proxy, 12 conflict with both original readers. Two further proxy cases had insufficient original comparison.
* Only 20/247 have a first role conflict, compared with 69 kind conflicts, with overlap. Ignoring kind entirely, four single-field views agree on 178 of 363 initially missing roles. Of these 178, 150 match the first and 28 conflict. Ignoring role, four views agree on 249 of 426 missing kinds. The first matches on 171, conflicts on 77 and abstains on one. On 133 originally missing roles where the two original role names and four-view role proxy were both available and the original readers agreed, 131 agree with that proxy. This remains a selected, answerable subset.
* Exclude original freight purposes or freight-table kind in either reading. On 457 targets, 203 still have four-view support, 145 match the first. Of 116 with identical original pairs and this proxy, five conflict with both. Two change role, including final destination versus delivery, and three change kind only. Even requiring both paid views to reproduce the **same separate** non-freight control with a visually supported exact pair leaves 4/100 such contradictions. Across paid control appearances, local recovered 406/520 pairs with required visual basis, wider recovered 370/518 answered. There were 499 unique control fields per view, so appearances are correlated.
* Loosening the proxy to agreement of just the two visual agents supplies 386 pairs, of which 237 match the first and 148 conflict. Equal weighting across isolation groups with a complete raw pair and four-view support gives 65.0% first agreement across 100 groups, versus 169/246 (68.7%) pooled on that same support. These are sensitivity checks, not independent samples.
* **Currently held by the type mask:** 363 of the 567 still lack at least one current component. Of 60 with four-view consensus, 25 match the first, 35 conflict. Removing freight gives 303 still held, 49 with proxy, 24 matches and 25 conflicts including 14 role changes. The other 254 have no such proxy. These residuals are selected by decisions incorporating these views. Do not extrapolate this rate to all missing cells or use the complement to estimate certified precision.
* The published 156 completions are the specific focused-field path. The current pair is present for 204 of the 567 across all mechanisms, including separate freight review. Among 187 with a four-view pair, all 31 differences from the final release are a payment panel versus a generic execution box. The dedicated taxonomy distinguishes structural panel from monetary grid. In fact only 205 of 554 historical freight-table tokens survive as a verified grid, 237 become panels, 15 lists and 97 unspecified. Treating the old symbol as a positive grid would introduce a direct ontology error. See `scripts/r38_v2/field_review.py` lines 35–79, 82–156 and `freight_review.py` lines 20–42, 59–90.

## Counterfactual yield with every original slot kept

Count both current types wherever granted, including broad freight-unspecified as a kind. For **raw**, hypothetically complete missing types from a complete first pair compatible with surviving labels. For **paired**, additionally require identical original pairs and primary or distinct instance. For **screened**, also require positive non-defect attribute basis, proposed canonical slot, observed span ownership assigned to that slot in both readings with no placement dispute, and a unique role in both inventories unless repeatable. Preserve legacy freight family compatibility with a later specific freight kind. Do not copy any new coordinates. These are optimistic supply tests only. They do not prove isolated geometry, independent identities, historical clearance, agreement on printed versus entered spans or absence of additional fields. Do not train on these counterfactuals.

| Run 6 training covers only, 1,553 | Current | Raw | Paired | Screened |
|---|---:|---:|---:|---:|
| Both types on every proposal | 13 | 1,193 | 28 | 16 |
| Both types and four coordinates on every proposal | 4 | 65 | 4 | 4 |
| Both ports and delivery typed | 610 | 1,232 | 1,217 | 1,049 |
| Same three with coordinates | 549 | 599 | 593 | 592 |
| Shipper, consignee and notify typed | 1,107 | 1,553 | 1,544 | 1,395 |
| Same three with coordinates | 984 | 1,009 | 1,009 | 1,009 |
| Those six fields together with coordinates | 415 | 456 | 450 | 450 |
| All eight required roles typed | 413 | 1,535 | 1,353 | 683 |
| Same eight with coordinates | 280 | 283 | 282 | 282 |

Eight means the three parties, B/L number, two ports, cargo heading and body, as in `src/document_ocr/synthesis/flow_v7/blueprint.py` lines 77–87. Presence counts at least one instance. This audit requires both role and kind. A role-only metric can therefore differ. The train fold is rebuilt from current masks and group selection in `dataset.py` lines 402–499, with the original split digest checked. No proposals changed fold eligibility. Only 79 training covers have all original boxes positioned, so even perfect retyping with existing geometry cannot exceed 79. Of all 1,553 training covers, 34 agree on every first versus second pair. For all 1,649 released covers before Run 6 filtering, the all-slot typed-and-positioned counts are 5, 70, 5 and 5 respectively, maximum 85.

**Implication.** Directly recovering route and party identities has a measurable opportunity on already positioned slots. Constrain those efforts to named positives with independent evidence for the location, the caption, instances and owner. Preserve distinct roles when a broad physical family is all that agrees. For a high-volume complete layout source, the more important missing evidence is the compartment or band geometry, the actual units and completeness. Evaluate those separately from recognizing a likely label. The generic crop panel never tested whole inventory or the geometry of fully erased slots. No result from it licenses filling the latter.

## Reproduction

Run `population.py` and `panel.py` with `common.py` beside them, from project root, using the synthesis Python environment, repository root and `src` on PYTHONPATH. They write aggregate JSON beside themselves. The first script cross-tabulates all original slots by release status, page function, lane, Run 6 fold, kind of mask, original role and group-balanced comparison. The second holds out the targeted panel from the original pair and tests consistency against the later views, including alternative control requirements. Control appearances are deduplicated by view, request, page and region. No original text or page identifiers are in the outputs.
