# R38 bill accounting and readiness for blank-form generation

24 December 2026 · Corrected release 12823 · Read-only investigation

## What we have to train on

**1,720 of 1,924 eligible bills (89.4%) contribute some field supervision. 1,614 (83.9%) contribute on the cover. Zero are certified as complete, independently generatable forms.** The third number is partly a property of the export design. It does not measure how many source bills are good or how many could be annotated completely.

The answer depends on the prediction we want to train. Given a particular kind of field, there are many examples of where it goes, how big it is and what its printing looks like. If the learner must invent a whole blank form, it also needs to decide which fields exist, how many there are, how they go together and where to stop. If a shipper box is unlabelled because someone drew it across two fields, teaching that the form *lacks a shipper box* changes the task. This is the issue with counting partial examples as whole forms.

This review covers the layout product. There is no new approval for a Clerk to learn shipment entry, private text reuse, whole packets, or extractor targets. No fit or transfer experiment took place. The receipts certify the provenance, rules and contents of the release. They do not establish human-verified truth for every field. See the [release and EDA](r38-flow-v7-certified-fields-and-eda-2026-12-24.md) for all field and class counts, and the [processing history](r38-flow-v7-supervision-refinement-and-coverage-2026-12-23.md) for the interventions and the superseded first publication.

## One bill per row in the count

A bill here means the logical unit identified by `pdf_id` after staging. Each has one primary cover. The physical PDF, a shipment and a group of related forms are different counting units. The following rows are mutually exclusive. A page contributes when the corrected ML index points to a payload with specific observed fields. This never implies that every box on that page was released.

| What contributes | Bills | Development | Known form | Cover pages | Rider pages | Legal pages |
|---|---:|---:|---:|---:|---:|---:|
| Something on every primary sheet | 932 | 327 | 605 | 932 | 396 | 101 |
| Cover, with at least one later primary sheet withheld | 682 | 102 | 580 | 682 | 217 | 34 |
| Only later sheets | 106 | 36 | 70 | 0 | 91 | 41 |
| Nothing | 204 | 101 | 103 | 0 | 0 | 0 |
| **Total** | **1,924** | **566** | **1,358** | **1,614** | **704** | **176** |

* The 932 include 528 single-primary and 404 multi-primary bills. Repeated occurrences are outside these tests. Only 788 of the 932 have no omitted alias. Even a bill in the first row can have the entire cargo table withheld.
* There are 2,494 contributing primary sheets out of 3,760. There are 1,627 physical PDFs with contributing sheets of 1,823 with any eligible primary, 1,558 contributing shipment groups of 1,741 and 330 contributing isolation groups of 390. Cover evidence alone comes from 1,521 PDFs and 1,457 shipment groups. The 1,720 count includes related bills.
* For a strict development-only comparison there are **463 contributing bills, 429 with cover evidence**. The wider known-form set adds 1,257 contributing bills, 1,185 with cover evidence. The two lanes are separated for a reason. Known forms can share design conventions with evaluation. An isolation group is a linkage precaution, not a measured count of distinct templates.
* Of 4,700 staged occurrences, 192 are sequence-only. Of 4,508 primary addresses, 424 are bounded print references, 313 excluded and 11 sparse-review without a grant. The 3,760 remaining eligible primaries are the denominator above. Only 255 pages came through the initial field route. The separate local recovery is responsible for a further 2,239 pages, including 1,506 of the 1,614 covers. Summing all stage outputs would duplicate data.

## Who was left out

Of 310 held covers, 106 have useful evidence on a later sheet. The other **204 bills have no released fields**. They include 158 historical training candidates and 46 expansion candidates. 113 have just one primary page. The other 91 also lost 85 riders and 24 legal sheets between them. On those 109 later sheets, 68 have page-function objections and 62 unresolved scope. These reasons overlap. Sharing a bill number is insufficient to identify an attachment's purpose.

What kinds of bills are these? These are **first-reader descriptions**, with uncertainty, before the certification rules. They describe the mix and cannot be used as approved training labels.

| First-reader observation on the cover | No released fields, 204 | Later only, 106 | Cover released, 1,614 |
|---|---:|---:|---:|
| Ocean / other transport / no answer | 169 / 34 / 1 | 103 / 0 / 3 | 1,602 / 12 / 0 |
| Master / house / sea waybill / multimodal / unknown | 88 / 23 / 26 / 56 / 11 | 67 / 3 / 27 / 6 / 3 | 751 / 146 / 493 / 185 / 39 |
| Clean scan / digital / security background / other or unknown | 123 / 45 / 28 / 8 | 44 / 35 / 20 / 7 | 636 / 674 / 210 / 94 |
| Fully ruled / mainly horizontal / borderless / unknown | 144 / 58 / 1 / 1 | 84 / 19 / 0 / 3 | 1,345 / 268 / 1 / 0 |

An initial `other` is not a finding of road or air transport. The [maritime review](../scripts/r38_refine/maritime.py) separately checks for a documented sea leg on disputed faces before allowing local evidence. It leaves the original classification unapproved. The tables also show selection effects. The first reader called 60.3% of the zero-evidence covers clean scans versus 39.4% of contributing covers, and 27.5% multimodal versus 11.5%. These associations do not isolate the effect of scan quality or transport. Only one of the 204 had a cover reader error. These are largely readable cases.

### What stopped those covers

The table counts a flag once per cover using the final local disposition. Multiple flags can originate from one bad grouping. Counts are **not additive**.

| Remaining objection | Nothing, 204 | Later only, 106 | All held covers, 310 |
|---|---:|---:|---:|
| Too many uncertain types | 159 | 86 | 245 |
| At least one compound objection across the five compound codes | 90 | 54 | 144 |
| Substantial overlap between proposed boxes | 96 | 36 | 132 |
| More than one proposed anchor for a table function | 61 | 40 | 101 |
| Unresolved cargo structure | 45 | 25 | 70 |
| Reviewer reports missing regions | 38 | 28 | 66 |
| Fragmented field flagged by instance review | 43 | 19 | 62 |
| Disputed cargo body as a core field | 36 | 24 | 60 |
| Reader error | 1 | 3 | 4 |

Only 11 of 310 had a single remaining flag and only three of those were among the 204. **None was solely over the type cap.** Removing that one test would release zero of the 310 under the unchanged remaining flags. The flag is often downstream of disagreement over how many boxes a region contains. The 669 held riders and 287 held legal sheets across *all* eligible bills have a different profile. Page function was in dispute on 426 riders and 213 legal sheets, and scope was unresolved on 296 and 225 respectively.

## Where the useful labels disappear

For a cover, the central joint example is a shipper area, consignee area and cargo body with both a function and a physical kind. A positioned example also needs all four coordinates. The counts below are on the same 1,614 issued covers. A repeated role only counts once for this table.

| Observation | Shipper | Consignee | Cargo body | All three on the same cover |
|---|---:|---:|---:|---:|
| Appears in the first proposal | 1,614 | 1,614 | 1,614 | 1,614 |
| Matching role and kind on the same ID in a directly answered cell check | 1,549 | 1,549 | 1,549 | 1,549 |
| Such a match, also called a primary instance | 1,546 | 1,547 | 1,513 | 1,509 |
| Final observed role and kind | 1,303 | 1,324 | 513 | 470 |
| Final observed role, kind and rectangle | 1,248 | 1,256 | 397 | 337 |

The direct comparison has 1,549 usable responses and excludes 65 covers without that direct answer. It is a diagnostic on proposed IDs. The final rows use every authorized route, including 11 typed triples outside the direct comparison. The rows are not all nested. On 1,050 of the 1,509 covers with a direct primary match on all three, there is no final typed triple. The reviewers share an initial decomposition, so their agreement cannot certify it. Still, the loss cannot be explained simply by the model failing to recognize the words “shipper” or “consignee”.

All 50 semantic roles appear in the final typed cover population. Among successful first cover proposals the maximum count was 46, under the 52-region capacity. Neither observation establishes that every real function has a suitable category or that nothing was missed. They do make expanding the number of broad role names or padding slots alone a poor explanation for the scale of the loss.

The geometric gap is also easy to misread. There are 47,847 proposals on issued covers, 29,838 with any observed field and 27,998 with all four coordinates. That leaves 18,009 with no surviving field and 1,840 active but incompletely positioned. Fixing the latter alone moves the median fraction with full coordinates from 62.07% to at most 66.67% on this fixed set. A different decomposition or new evidence can change that bound.

## Why a recognizable cargo area loses even its type

Of 1,101 covers without a typed cargo body, 756 retain both party types. On 822 a page objection remains in the local component proof. Counting single proposed cargo bodies, 369 have an explicit `compound` reason on that body. A separate **401** have exactly `dependent_role` in the body's cell-reason list. Those 401 span 106 isolation groups. None has the corresponding `unresolved_core/cargo_canvas` page objection. Of these, 271 already have both party types. A clean answer about the cargo body's identity has high value.

[Component isolation](../scripts/r38_refine/component_scope.py#L33-L102) rescues unaffected fields on a disputed page. In that path it initially excludes *every* table anchor, even when the original compound is elsewhere. The [cargo exception](../scripts/r38_refine/cargo_components.py#L105-L229) then tries to release just the header and body **types** under a stronger proof. Even if that proof passes, dropping other regions must leave the set of physical exclusions exactly unchanged.

I replayed the full local decision for all 401, checking that the serialized proof and target digest reproduced the corrected release. Counting the first failed condition in this exception gives the following mutually exclusive result. The order of checks matters. A first failure does not rule out additional concerns.

| First stop on the 401 | Covers |
|---|---:|
| Unavailable review or missing-region clearance, or alternate geometry in force | 43 |
| Cargo track marked blocked | 121 |
| Track observation not `supported_groups` after the preceding tests | 90 |
| Missing or unusable cell check at this step | 14 |
| Additional citation, assignment, entry or header evidence failed | 44 |
| Cargo-specific witness passed, but physical isolation blocked further cells | **89** |

Of the 44, 29 lack the required independently confirmed entry, 10 fail the test for evidence shared with another table, three fail the heading/citation test and two fail earlier citation or header checks.

### How strong is the physical objection on those 89?

The 89 cover 20 isolation groups. Rechecking [physical isolation](../scripts/r38_refine/local_isolation.py#L182-L242) explains why this can reject a type. The check expands rectangles to contain their full assigned OCR detection envelopes. It requires separation along a common direction across original, aligned and allocated frames. It propagates dependencies and re-aligns shared walls after excluding other regions. This is stronger than checking that the final boxes do not substantially overlap and each text center belongs to its assigned box.

* In 73 of 89, the only reason on the cargo pair in the final replay was geometric interaction. In the rest, five had alignment change only, four had both alignment and interaction, three had substantial overlap and interaction, one had substantial overlap only, and three lost the test because another cell was blocked even though neither cargo cell had a replay objection.
* In those 73 interaction-only cases, **49** had zero final box overlap between the cargo pair and the initially excluded cells. On 43 of the 49, adding the full OCR detection envelopes generated a conflict in that final frame. On the other six, the interaction appeared only in the comparison across frames. The remaining 24 had some positive final overlap. All 73 were at or below 5% of the smaller area on this particular comparison. This says nothing about other pairs on the page.
* All 89 had zero out-of-region OCR centers in the final frame used in that replay. A center inside does not guarantee that the contents, roles or geometry are correct. Conversely, an OCR rectangle hanging over an edge does not by itself prove a wrong cargo role.
* Thirteen replays had an alignment change somewhere, eight with a maximum change of 0.5 pixel and five with one pixel. In five of the eight, the opposing sides reference the same physical PDF stroke and excluding the freight area provably changes the decision. These are five shipment groups but one isolation group. This mechanism is verified on one design.
* Even granting both cargo types in **every one** of the 89 could add at most 54 covers with all three core types while keeping the party labels fixed, from 470 to 524. Of the 89, 44 have both parties already positioned. The current exception grants no coordinates. Those 44 would require independent support for the cargo rectangle too. This is a sensitivity bound, not a recovery forecast.

**Assessment.** For a type-only target the present proof bundles at least one unnecessary requirement into the decision. A small change to a measurement of the very same printed wall can remove a correct answer about what a region is. There is also evidence of much wider sensitivity to OCR overhang. Its full false-rejection rate is unknown. The other cases include real conflicts, so the 401, 89 and 49 should not be released wholesale.

## Six concrete examples from the source pages

These identifiers are local lookup keys in the order proposal call / cell review / attribute review. Region IDs refer to canonical proposals, not OCR line indices. Inspections used the source page, structured readings and the final learning masks. No shipment text is reproduced. These are diagnostic examples chosen to illustrate mechanisms, not a random prevalence sample.

### 4387 / 6515 / 11786 — a distant signature dispute reaches a good cargo area

At the bottom right the proposed signature area R24 also contains legal fine print above the signing space. The initial objection was on this area. Higher up, R19 is an agreed heading band and R20 is its cargo body. All four heading spans and 17 body spans agree on placement and ownership. Three heading groups and 12 measured fields support the table. The cargo-specific witness passed.

Excluding dependent table anchors also excluded R21, the freight area immediately below R20. Re-aligning without R21 moved the bottom of R20 from 1,516.0 to 1,515.5 pixels. The two sides reference the same 0.72-point stroke in the PDF. The physical replay flagged R20 for changed alignment, and R19 then interacted with R20. The published record still has 20 typed rectangles out of 28 proposals, but neither cargo type survived.

There is a direct intervention here. Holding the page fixed, replay all eight subsets of the three other exclusions R16, R21 and R24. **All four with R21 excluded blocked both cargo cells. None of the four with R21 retained did.** Omitting R24 alone blocked only R24. Four more bills (cell checks 7817, 6368, 7909 and 8982) showed the same wall mechanism. Their freight objections are different, so this does not justify restoring freight. This example separates a label dependency introduced by the export from a deficiency in recognizing cargo.

### 1182 / 4940 / 8055 — the form itself mixes functions

The goods area R14 has a description on the left, gross weight on the right, a short internal divider and a fixed clause near the bottom. Two readings identified the broad cargo area. Another reviewer called it a compound. No measured internal wall locates a separate box for that clause. The heading band R13 has two matching headings, but the boundary between header and body is unresolved. The local proof has six measured cargo fields and a defective-anchor objection. The released record keeps 15 typed rectangles out of 22 and one extra rectangle without its type. Both cargo cells and all table tracks are masked.

This illustrates a definition question. One physical area may contain entry space, fixed writing and a partial divider. The reader needs to distinguish an actual second physical area from several functions inside a single area. A whole-area label and a description of its internal contents may both be appropriate.

### 4214 / 8924 / 11665 — two different cells really were merged

In the upper right, R13 spans contractual signing text above a visible horizontal rule and onward-routing instructions below it. The proposal calls it a route box. Both reviews flag a compound. The existing vocabulary can describe the two parts. The necessary correction is to split the rectangle, reassign the text and check both new boundaries. This bill contributed nothing. It also has other holds.

### 382 / 4721 / 7267 — missing parts of an otherwise plausible form

The cover has 31 proposed cells, no substantial overlap and just one hold, a reported omission. An open-sided space below R25 and a visible barcode strip below R30 have no separate proposal IDs or OCR citations. Whether the open space is an intended field needs a convention. The barcode exists regardless of whether OCR returned text. This shows why partitioning every OCR line can still miss a visible part of the form. It also shows why the rest of the sheet might support a more localized release.

### 6255 / 9294 / 11692 — a true capacity mismatch

The container heading R19 has eight distinct headings. Both grouping passes found the same eight. The contract stores at most seven columns per track. A more confident model cannot make eight fit into seven without losing a distinction. This cover also has an R03/R04 overlap, six uncertain types and an omission report. Increasing capacity alone would not clear it. Across all 310 held covers only ten carry the initial column-overflow flag, so this is a real but limited explanation for entire cover losses.

### 703 / 4623 / 7519 — a strong result that still leaves unknowns

The party and route cells, middle cargo area and lower charge grid are well represented. All 27 proposals have a role, kind and rectangle. Three cargo starts and six freight starts survive. The cargo suffix and container track remain unresolved. Of 108 sides, only five have fine stroke classes even though 59 drawn and five open sides have binary support. This teaches useful placement and wall presence. It cannot say whether every remaining slot is unused, or specify all line weights. An unknown font or fine line weight should not disqualify an otherwise supported box.

## Why complete generation is a different training claim

The [V7 specification](r38-flow-v7-supervision-contract-and-gap-proofs-2026-12-23.md#L107-L122) asks the model to produce a page, up to 52 regions and three seven-column tracks. It learns whether a region slot is occupied. Consider three states.

| What is on the form | What the learner should be told |
|---|---|
| A printed shipper compartment that nobody filled in | An actual shipper region exists. |
| A compartment may exist, but the evidence does not settle it | Unknown. Do not teach absence. |
| A complete enumeration proves there are only 27 regions | The remaining 25 region slots are unused and can teach when to stop. |

A table likewise distinguishes an unused slot from a column with no printed divider and from an unknown column. If a form has three visible cargo starts, that alone does not establish that it has exactly three columns.

### A built-in restriction and a separate data deficit

1. **The export cannot award whole-form status.** [The gap test](../scripts/r38_refine/layout_targets.py#L311-L345) always includes `open_region_inventory`. [The dataset router](../scripts/r38_refine/dataset.py#L194-L218) requires no gaps to approve joint training. [The validator](../scripts/r38_refine/masks.py#L136-L151) rejects every `[EMPTY]` region and any observed trailing padding. [The learning view](../scripts/r38_refine/ml_release.py#L172-L188) explicitly grants only field supervision. Thus zero is guaranteed by this version. It would be incorrect to infer from the flag that every source page failed an independent test of completeness.
2. **There is a reason for caution.** [The first reader](../scripts/r38_supervision/reader_schema.py#L228-L250) is asked to find empty drawn cells too. [The cell check](../scripts/r38_refine/adjudicate.py#L127-L134) requires the same proposal IDs. [The attribute check](../scripts/r38_refine/attributes.py#L155-L167) can report omitted regions with coordinates, but that is not a newly rebuilt and verified region list. A blank omission list means none noticed. [The inventory check](../scripts/r38_refine/allocation_inventory.py) offers candidate counts, not a supervised stopping point. Having the same reviewers revisit the same IDs is insufficient evidence that every physical part was found.
3. **The written requirements allow partial supervision.** [Addendum A5](r38-flow-v7-supervision-contract-addendum-2026-12-23.md#L109-L138) permits missing controls, font, some individual attributes and secondary tracks. It retains structural and core requirements. The universal lock is an implementation choice in the absence of an inventory proof. Requiring all 16 fields in every cell or all five conditioning inputs on every example would be stricter than A5. The 85% median is no acceptance rule here.
4. **Missing labels are concentrated.** Only 22 covers have all five controls and all 22 belong to one isolation group. Of 1,614 covers, 910 belong to a single group. There are 65 large-carrier labels from one group, one forwarder and zero boutique. Only 12 positive container tracks survive, none with all starts. A learner could associate a class with one layout instead of learning how the class varies across layouts. A missing class label does not demonstrate that the underlying class is absent from the source corpus.

### What changes if we remove a restriction on paper?

I ran the scalar `gaps` function on the final, enriched payloads, excluding just the fixed inventory objection. **Zero covers, zero riders and six legal sheets** pass its remaining checks. This test does not reapprove a page or recheck all hard constraints. It answers a narrower question about whether that single veto explains all the losses. Among the 80 covers with every proposal located, all 80 have a cell missing more than one fine border class, 76 have unresolved cargo by that test, 46 exceed its type allowance and 37 lack form style. The official count and these diagnostic counts must stay separate.

Here is a deliberately different sensitivity test. Each row retains all previous conditions. No all-controls requirement, no proof of completeness and no requirement to type every non-core box is imposed.

| Progressively require | Covers | Isolation groups |
|---|---:|---:|
| Coordinates on every proposed region | 80 | 28 |
| Also all three typed, positioned core regions | 80 | 28 |
| Also known cover role and form style | 43 | 15 |
| Also known use of every cargo column slot, at least one active | 36 | 13 |
| Also every active cargo column start | 23 | 5 |
| Also binary header and body divider decisions between columns | 7 | 4 |
| Also the fine divider categories | 3 | 1 |

A separate test drops the requirement to position every non-core box. There are 337 covers with the three positioned core areas from 91 groups, 118 with role and style too from 28 groups, then 45 with a known positive cargo column count and starts from eight groups. Conversely, requiring both a role and kind as well as coordinates on *every* proposal gives just four covers from three groups. These are choices about what must be observed together. None measures achievable model accuracy.

### What I would change first

* **Define one physical region separately from its contents.** Distinguish an enclosing area, an internal group of columns, a printed note and a writable area. Decide when a visible split creates a second region. Include admissible evidence for open sides, graphics without OCR, repeated table blocks and partial-width rules. Preserve real overflow for review instead of merging columns to match a limit.
* **Prove the inventory on a diverse subset.** Have a fresh pass enumerate the whole clean page without the original proposed IDs, including unfilled areas. Reconcile with the first decomposition using actual lines, text placement and any trustworthy PDF geometry. Allow add, split, merge, delete and reassign operations. Recheck all affected geometry and ownership. On independently adjudicated complete pages measure missed and extra regions, splits, merges, exact count, core co-occurrence and table count by form group. Give `[EMPTY]` or an explicit count only where completeness is established.
* **Make each dependency match the prediction.** Revisit the 89 cases where the semantic witness passed. Test same-stroke stability and OCR overhang independently against reviewed cases with actual boundary errors. Preserve a demonstrable role even if the exact edge remains unknown. Preserve uncertainty on geometry, table structure or text where warranted. Do not turn a tolerance into a general waiver. Track extra correct labels, new wrong labels and the number of independent groups represented.
* **Use the available labels for the question they answer.** A learner that is given a set of requested fields can study positions and individual attributes on the wider release. A learner that must choose the set needs additional evidence about omissions and co-occurrence. These objectives can share a network. They should be evaluated separately. [The current blank-form entry point](../scripts/train_blank_form_flow.py#L45-L59) reads V6 planned structures. It does not consume these V7 masked records directly. No claim follows that the present trainer can run unmodified or that learning from partial observations has been tried and failed.

The strongest diagnosis is a mismatch between the **unit being predicted**, the **unit reviewers can correct** and the **unit a veto removes**. There are also real schema limits and source ambiguity. This evidence does not establish that a different LLM, adding broad categories, weakening all gates or changing Flow architectures would solve those problems.

## Reproduction notes

Use the corrected tree `data/corpora/r38-flow-v7-20261223`, never the archived first pass. The [release verification commands](r38-flow-v7-certified-fields-and-eda-2026-12-24.md#certification-and-reproducibility) identify the immutable inputs. The ML release digest starts `960eeaa54679`, the postflight digest `b95f3d773f0d`.

1. Verify the relevant summary digests against `checkpoint-12823/independent/RECEIPTS.txt`, then payload digests against the corresponding summary. Join `dataset-12823/manifest.jsonl`, `local-release-12823/index.jsonl` and `ml-release-12823/index.jsonl` one to one by source SHA-256 and physical page index. Require identical scope between the last two, consistent logical IDs, ordering, lanes and group IDs, and identical presence of a target. All 4,508 addresses joined.
2. Keep the two eligible lanes. Group by logical bill ID and sort by logical index. Check one first cover and a single shipment group per unit. Test all primary targets present, else first target present, else any target present, else none. For the hold table read `remaining` on the cover only. The compound union uses `instance_compound`, `attribute_compound`, `multiple_compounds`, `compound_table_anchor` and `unlocalized_or_core_compound`.
3. Join the sealed extraction proposals by native address and digest. Use canonical `id`, not `reader_id`. For the direct-match comparison require an answered cell record with no errors, the same binding and manifest review call ID, and matching role and kind on the same ID. Check instance separately. In the ML payload, use only `region_order` slots, respect masks, require both role and kind for typed regions and non-null x1, y1, x2 and y2 for positioned ones. Derive controls directly from the page, without broadcasting the regional context supplement.
4. For missing typed cargo bodies require exactly one original `cargo_canvas` for the cell-specific reason comparison. Read the local proof's `cells.reasons[id]`. On the 401 exact dependency cases, replay `local_decision.Processor.evaluate` with authenticated measurements and observations. Compare serialized proofs and target digests with local receipts. Trace the first return in `cargo_components.witness`, its `_evidence` helper and `after`. The stage counts sum to 401. This exception is not the whole-page admission rule.
5. For the 89 that reached the last physical veto, examine `local_isolation.isolate` after removing the two cargo IDs from the exclusion set. Compare the cargo pair against the still-excluded IDs using final boxes, final boxes expanded by owned OCR extents, and all frames as in `_interactions`. Measure intersection divided by the smaller area. Check `Baseline.summary` for center failures. Inspect `alignment_changed` in the replay and match the opposite edge to the same unclipped, undashed PDF object within that page. For 6515 test all subsets of R16, R21 and R24. Group IDs distinguish repeated evidence on one design.
6. Re-evaluate the published gap function on each issued payload and remove only the fixed inventory reason in memory. For the independent table test require every cargo `used` bit known, at least one true, then all used starts and both header/body divider states at every interior boundary. The first active column is an outside edge. These are diagnostic probes, not modified approval flags.

No source, training record, approval, model, contract or processing code was changed. No additional inference was purchased.
