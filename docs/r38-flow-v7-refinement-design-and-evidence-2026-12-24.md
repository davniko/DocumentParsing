# R38 blank-form supervision review and proposed refinement

24 December 2026 · Corrected 12823 · Evidence and design for discussion · No change to training permission

## Decision in brief

The draft asks one box to describe several different things. A printed rectangle, the fields a user sees in it, the text this particular clerk put there, and what the OCR engine detected can have four different boundaries. They can also have different counts. Asking for independent agreement on one rectangle and one role for all four can reject good evidence. Letting all the disagreements through would teach the generator that a different shipment can change the stationery.

**The first question for the revised reader should be “What would stay on this sheet if the entries were cleared?”** Ask separately what empty space is available to fill, which printed requests it serves, what was actually entered and what was observable after capture. Preserve uncertainty in each answer.

I would keep donor-free generation, the vector renderer, a separate Clerk and per-attribute supervision. I would change the target before committing to a particular network. Learn a form's structure, including what exists and how it connects, plus the geometry and printing needed to make it usable. Give the generator complete examples of *structure* without demanding that every style attribute be observed. Train local tasks on much more of the corpus. Keep all safety, split and content-reuse checks.

Three distinct results matter for deciding on the next pass.

* **Already supported.** Redefining the training question around binary sides and omitting fill moves the count of regions with every remaining field observed from 3,343 to 6,040. Masking sides separately leaves 15,275 with all eleven other attributes. There are 31,008 typed rectangles with no print prerequisite. All are on already issued sheets. These counts are alternatives, with extensive overlap.
* **Recoverable evidence for review.** On 30 held covers, 60 candidate field identities survived a targeted screen and visual inspection. Twenty-three of those bills currently contribute no fields. Separately, a narrow cargo check identifies 12 more header and body pairs worth admitting for types if independently recertified. Geometry, caption and table opportunities have different denominators. Two existing cargo separators also need a challenge before reuse.
* **Still missing.** A verified end to the list of form components. The current export has no positive region padding label and no approved complete inventories. Dropping every disputed styling requirement cannot teach this by itself. A revised inventory can be much lighter than a fully annotated bill. No shipment answers or MPCI relabeling are required to count blank fields.

The evidence supports changing what the reader is asked to identify and what an individual disagreement can veto. It does not establish a synthetic transfer or F1 improvement. No fitting, paid reads, adjudication changes or new gold labels were made in this review.

## 1. Baseline, rollback and audit population

I used the [architecture and renderer/Clerk experiments](r38-extraction-renderer-clerk-and-flow-v7-spec-2026-12-23.md), [draft supervision and sampling contract](r38-flow-v7-supervision-contract-and-gap-proofs-2026-12-23.md), [addendum covering cardinality, ownership and promotion](r38-flow-v7-supervision-contract-addendum-2026-12-23.md), [processing history](r38-flow-v7-supervision-refinement-and-coverage-2026-12-23.md), [corrected field certificate and EDA](r38-flow-v7-certified-fields-and-eda-2026-12-24.md) and [bill-level accounting](r38-flow-v7-bill-accounting-and-training-readiness-2026-12-24.md). The last two describe what exists. The first three describe intentions and experiments. I treated the five proposed generator gates as testable requirements. Their thresholds are not evidence of success.

### Preservation

A separate private checkpoint was made before the refinement probes. In WSL it is at

```text
/home/davidn/.local/share/documentparsing/checkpoints/r38-12823-960eeaa54679
```

It contains the 19 receipt-pinned 12823 stage payloads and summaries, the code snapshot, independent verification material, release notes and the R38 reference files present at checkpoint time. **763 files, 2,704,652,688 bytes before the new checksum list.** Each was copied independently, read back and checked. Stage parent links inside 12823 and code bindings were checked. Copies are owner-read-only with owner read/traverse directories. This protects against accidental edits. The owner can change permissions. Original paths were left in place. The archive is a snapshot of the processed release, with upstream sources still referenced. Raw PDFs, shared raster, native OCR, vector and external ledger stores have not been independently archived here. Retain them for re-extraction.

```bash
cd /home/davidn/.local/share/documentparsing/checkpoints/r38-12823-960eeaa54679
sha256sum SHA256SUMS
sha256sum --check --quiet SHA256SUMS
```

The expected checksum of the list is `0c08401ef82cf0eaf8e47a111a5e55894c1185b809e0e0ff279e2ab0b404fb8a`. Restore into a separate directory and verify there. Any follow-on release needs a new path and parent pin. Do not mix the superseded publication with this one.

### Accounting rules

I rejoined `dataset-12823/manifest.jsonl`, `local-release-12823/index.jsonl` and `ml-release-12823/index.jsonl` by source digest and physical page. All 4,508 keys and their bill, order, group and lane assignments agree. I read the hash-bound field shards, checked target membership, value versus mask agreement, each of the 52 slots and the unobserved suffix. Field approval is present, complete inventory, joint conditioning and general training approval are false. The private root is `data/corpora/r38-flow-v7-20261223`.

| Counting unit | Eligible | Some released evidence | Difference |
|---|---:|---:|---:|
| Bill starts | 1,924 | 1,720 | 204 |
| Primary sheets | 3,760 | 2,494 | 1,266 |
| Covers F | 1,924 | 1,614 | 310 |
| Later R | 1,373 | 704 | 669 |
| Later L | 463 | 176 | 287 |
| Shipment groups | 1,741 | 1,558 | 183 |
| Isolation groups | 390 | 330 | 60 |

F/R/L mean staging labels, not ground truth for page function. Of the 310 withheld covers, 106 bills already contribute on later sheets. A bill means the staged logical `pdf_id`. A shipment group links related cases. An isolation group is the broader split guard and can span many forms. The largest contributes 910 of the 1,614 covers. Development has 429 issued covers in 231 groups. The known-form lane has 1,185 in 77. Always show pooled, equal-group and development results. No cross-lane supervision or reserve reuse follows from a structural match.

The companion [support table](r38-flow-v7-refinement-support-12823.csv) reports observations, distinct sheets, bills, shipment groups, isolation groups, the biggest group's contribution and development observations. The [role table](r38-flow-v7-refinement-roles-12823.csv) covers all 50 roles on all sheets and F/R/L separately. Each row starts with observed semantic role. The other columns count co-observations with that role. `typed_xy` requires both types and four coordinates. Its following three columns describe group and development support for that measure only. A page can contribute many regions, pairs or edges. Empty cells in the model are never inferred from zero counts in these tables.

## 2. What the model actually needs to learn

A usable blank form must answer which writable spaces, headings, panels, tables and printed instructions exist, how they relate, how much usable room they leave and what the Clerk may put there. The renderer must be able to draw it without retrieving a real donor. It should be possible to enter two different shipments in the same form without changing that form's identity. Selecting another compatible form, adding a permitted continuation or selecting a different variant is a separate decision.

| Layer | What to record | What can vary for the same form |
|---|---|---|
| Sheet and enclosure | Paper frame and aspect, printed wall network, open allocation extents, panel identities, parent-child and neighbor relations | Capture skew, crop and noise have their own transforms |
| Functional regions | One or more requests inside a panel, printed prompts or graphics, reserved writing area, structural and reading links, repeats and optional subfields | The filler can leave writable space blank |
| Table | Each table instance, header and body bands, projected columns, spanning headings, boundaries, divider extents, complete or partial status | Body rows, wrapping, entry grouping and continuation can vary |
| Static and dynamic print | Role of fixed print, orientation and extent, reserved dynamic locations such as running number or status | Issuer branding, page index and permitted overlays may change |
| Clerk | Which fact was actually written where, repetition, line breaks, omissions, cross-references, overprint | All entered values and their typography within allowable capacity |
| Observation | OCR polygons, exact spans and uncertainty, physical and capture frame, evidence source | Detector merges, splits and losses |
| Permission | Which claim has support, which adverse evidence remains, scope, family, source and reuse rights | An observed layout grants no right to reuse a literal or learn an unsupported label |

For example, one printed box can ask for vessel and voyage with no internal wall, or ask for vessel only and happen to contain a voyage. These can share a physical shape. The former has two printed requests. In the latter the Clerk may supply extra information. A printed blank compartment remains an object. A model padding position is a confirmed non-object. An unresolved proposed box is an unknown. A logo has no ordinary caption alignment unless a caption exists. None of these is a noise token or a dropped condition.

Store parent, child, repeated-instance, printed-prompt and ownership identities separately. A parent can contain its children. Physical siblings in the same plane must be mutually feasible. Overlay and inline objects need explicit relations. Count a boundary once and refer to it from adjacent cells. A visible wall and a writable allocation edge can coincide, but there is no implication in either direction. A diagram of the proposed dependency order follows.

```text
requested functions, page use and capacity range
    -> form inventory, panel relationships and table instances
    -> continuous geometry, shared walls and printable allocations
    -> coherent print profile and actual measured fit
    -> filled by Clerk with independent synthetic facts
    -> capture and OCR
    -> evidence and extractability check
```

Check fit using measured text widths before committing to the page. Return infeasible proposals for resampling, another form variant or a supported continuation. Record that decision and the failed proposal. Allow iterative or joint prediction of inventory and geometry. This dependency order does not require separate neural networks.

## 3. Testing whether labels describe stationery consistently

### Matched drawings from different shipments

I looked for a natural experiment in which the drawing is held as nearly fixed as possible and the entries change. I used [pair membership](../scripts/r38_refine/invariance_membership.py) and [registered line signals](../scripts/r38_refine/invariance_signals.py) and then tightened the match independently.

1. Start with 10,497 registered cover comparisons involving 670 covers from 34 isolation groups. The pairing procedure compares different shipment groups inside the same permitted partition and isolation group, with different page pixels, common frame and matching ink landmarks across the page.
2. Require at least one shared physical rule witness and an identical digest of the PDF vector frame and ordered objects with segments, retaining transforms and clipping and discarding only object IDs. This leaves 7,849 comparisons covering 563 sheets in 21 isolation groups and 54 drawing signatures. Raster imagery, print strings and all functional meanings are not included in this path digest. It is a useful control for the drawing, never an identity certificate.
3. Sort by address and greedily take disjoint shipment pairs. This leaves 209 comparisons. The largest isolation group still contributes 167. Measure outside that group and in development as sensitivity checks. These are correlated comparisons, heavily selected towards repeat digital forms.
4. For line-level tests require identical matched static candidates from the registration evidence, with corresponding text, bounds and ink, proposed as static on both. Compare the region to which each belongs. A split or merge means matching lines assigned to one region on one side link to several on the other. Compare issued roles only when the relevant masks exist on both sides.

| What changed between the two populated versions | All 209 | Outside largest group, 42 | Development, 29 |
|---|---:|---:|---:|
| Proposed number of regions | 141 | 24 | 15 |
| Proposed role multiset including unresolved | 196 | 39 | 27 |
| At least one split or merge of matching static lines | 90 | 22 | 18 |

These ratios are **not error rates**. Similar line drawings can legitimately contain different print and product variants. The third row is the strongest reason to ask for consistent units before assigning roles. Among 8,875 matched static-line pairs with both proposed roles, 747 differed. Of 2,802 with both released types on each side, 27 still carried different roles across 16 region-pair comparisons. I inspected the differing examples. Some require context beyond the heading. Repeated lines in a paragraph do not represent independent votes.

Of 168 disjoint pairs where both sheets contribute, 166 had a one-to-one matched component with both released types identical. **330 of 1,832 such components changed slot index** across 96 pairs. Fifteen of the 161 pairs with at least two matches had an actual order inversion. [Sorting by coordinates](../scripts/r38_refine/layout_targets.py) is reproducible serialization. It can turn an omitted earlier region into a change to the index of many later ones. Keep stable object links and train with matching or an explicitly defined generative order. Never delete unobserved holes and then claim the surviving list is a real layout.

### What the actual pages show

Numbers here and below are private ledger call identifiers for local lookup. A pair joined by “and” compares documents. Slash-separated IDs are successive observations of one page unless marked otherwise. Examples are visual inspections by the auditing agents, not an independent human gold set. No source images, private values or re-usable text are included.

| Evidence | What was visible or measured | Required change |
|---|---|---|
| Proposals 5571 and 4471 | 42 coincident rules, 84 landmarks, 26 versus 34 proposed regions, 13 versus 15 typed rectangles. Both show an upper-right agent and barcode area. One reader grouped a large area with 26 entered lines under `other_static_box`. The other isolated a delivery agent. There were 10 role differences across 68 repeated static lines. | Record the enclosure, agent subfield, barcode and fixed print separately. A common wall does not imply a common owner. A catch-all cannot authorize reusable print. |
| Proposals 1053 and 1275 | Same printed vessel prompt, same position, labels `vessel_only` and `vessel_voyage`. | Record what is requested on the form, allow an unqualified vessel prompt, and separately label the actual filled content. |
| Proposals 2567 and 1974 | The same final-place-of-delivery prompt maps to both `final_dest` and `place_delivery`. Both roles occur separately on 73 issued sheets. | Keep an endpoint parent, preserve explicit distinctions, record ambiguous or combined prompts as such. Merging all endpoint labels would lose real distinctions. |
| Proposals 3270 and 5022 | Eight repeated printed lines are labelled receipt or legal prose. | Separate visual paragraph, commercial purpose, and any inline writable span. These can coexist. |
| Proposals 2149 and 4629 | A sentence mentioning numbered pages is treated as a page number or other printing. No running number is visible there. | Require an actual folio location or explicit running-value pattern. Keep a general printed sentence separate. |
| Proposals 3410 and 2478, 6479 and 2526 | Branding and issuer contact share a panel but are inconsistently split. | A graphic and contact lines can share one parent. Allow a graphic with no OCR. |
| Proposals 4485 and 1864, 4498 and 2254 | A bare date is read as issue or on-board. Another pair differs in whether place and date are grouped. | Extract a date-shaped writable slot, attach the event when evidenced and permit combined prompts. A date value alone cannot identify its function. |
| Proposals 6181 and 6685 | 21 common rules, 42 landmarks, 43 versus 34 proposals. One held completely, the other yields 18 typed rectangles. Similar demurrage grid and freight note, different freight and ruling descriptions. Upper grid and lower open space coexist. | Separate a charges ledger, rate schedule and payment note. Use regional ruling. Investigate held components, without copying the other sheet. |

**The strongest content-dependence example.** In one drawing signature, 83 covers from 14 shipment groups in one isolation group had a single static “Vessel” line and a single entered line. Of 64 with released types, the heading polygon was identical. All 21 entries without a digit were labelled vessel-only. Of 43 with a digit, 42 were labelled vessel-and-voyage and one vessel-only. Nineteen lacked released types. All 21 digit-free entries came from one shipment group. This demonstrates that the current target changes even when this printed cue stays fixed. It cannot establish why the reader chose a class or whether all the values contain a voyage. A digit rule would simply reproduce the confound. Ask what is explicitly printed and use another field for what was supplied.

### Can sibling documents cheaply fill in the labels?

The matches help find review work. They cannot resolve a contradiction by vote. Over all 7,849 comparisons, 263 of 8,036 distinct typed endpoints with typed counterparts have at least one role difference, covering 172 sheets in seven groups. This counts endpoints and includes decomposition differences.

For triage I required a one-to-one map of repeated static lines, unanimity of both released types in at least two other shipment groups, no competing split or merge from a contributing peer and agreement with the target's first proposal. Before requiring first-proposal agreement, a check against already typed targets found 20 differences among 6,078 comparisons. Requiring agreement with the proposal subsequently selects the easy cases. It cannot serve as independent validation.

| Target population | Meets match screen, lacks released pair | Covers | Isolation groups | Core candidates | Also primary match and direct, non-defect basis |
|---|---:|---:|---:|---:|---:|
| Already contributing covers | 1,276 | 346 | 8 | 197 | 793 |
| Held covers | 465 | 29 | 5 | 52 | 235 |

The largest group supplies 1,097 and 350 candidates respectively. On the first row alone, 117 have a second-reader difference or abstention, 218 an explicit compound and two a fragment. On the second row those counts are 11, seven and four. The last column also requires a matching primary cell review and an attribute basis of fixed, mixed, issuer, entry only, blank, dynamic or graphic. Geometry, history, local exclusions and lawful source scope still need their own checks. Never propagate literals, page completeness, geometry or permissions between these records.

A second control on 17,132 clean single-header cells used exact case/space-normalized headings across isolation groups. Of headings seen in more than one group, 18/454 spanned roles, 30/444 spanned kinds and 40/347 spanned placements. Even unanimity in two other groups contradicted 8/11,065 known roles, 20/11,257 kinds and 67/5,497 placements. It reached just 17/167 role disputes, 22/466 kind disputes and 206/1,131 placement disputes. In four kind disputes the external suggestion contradicted both direct reads. Text dictionaries should prompt a question only.

## 4. What removing style targets buys

Counts below use the frozen masks, not a second extraction. “Complete” is a conjunction within one region. It says nothing about whether the neighboring regions or inventory are complete.

| Required on the same region | Regions, all | Sheets | Isolation groups | Cover regions | Covers | Cover groups |
|---|---:|---:|---:|---:|---:|---:|
| Original 16 attributes | 3,343 | 645 | 77 | 3,231 | 569 | 72 |
| Remove fill, still require solid versus dashed versus open on all sides using the original classified sides | 3,522 | 701 | 81 | 3,354 | 578 | 74 |
| Binary sides, still require fill | 4,586 | 885 | 169 | 4,435 | 790 | 162 |
| Binary sides and remove fill | **6,040** | **1,368** | **211** | **5,656** | **1,123** | **203** |
| Eleven non-border, non-fill attributes | 15,275 | 1,945 | 305 | 14,035 | 1,463 | 293 |
| Both types, box and four binary sides | 9,577 | 1,802 | 243 | 8,149 | 1,258 | 232 |
| Both types and rectangle | 31,008 | 2,459 | 329 | 25,584 | 1,614 | 308 |

The 11 are role, kind, orientation, static print kind, placement, static-line bucket, height and four coordinates. The reduced 15 add four presence bits. The reduced definition adds **2,697** jointly observed regions (+80.7%) and 723 sheets with at least one such region. All 36,578 active regions still have a target. It creates **zero** new contributing documents, complete forms or new independent observations. It changes what qualifies as a usable combination. Use individual masks even within these sets.

* **Stroke.** The 53,661 classified sides expand to 92,264 known presence states, 82,758 drawn and 9,506 explicitly open. The 38,603 additional sides are all positive, so do not estimate the open-side prevalence from the uncorrected ratio. Four fine labels are dashed. A presence-only observation permits either solid or broken. Keep an optional pattern observation and a coherent sampled stroke profile. A continuous or dashed rule can affect OCR and visibly mark a partition. Never convert “weight unavailable” into “open” or “solid”.
* **Paper.** Reducing the page head to aspect leaves 2,103 of 2,494 sheets and 1,475 of 1,614 covers observed. Zero covers had all seven original page fields. The 139 missing cover aspects are restricted local pages. Image dimensions do not silently fix those permissions. Derive exterior clearances from a complete generated layout in its printable frame, including footers, open text and sidebars. On partial real sheets, outermost observed ink gives a bound only.
* **Print profile.** Move base font (546 covers), default weight (35), page margins (left 7, top 38, right 3, bottom 27) and fill out of compulsory predictions. Preserve source evidence. Select coherent renderer settings before text fitting, apply consistent rules across related sheets and vary capture independently. Retain font metrics, caption band sizes and contrast checks. Neither fill prevalence nor tiny font classes can be calibrated from selectively surviving labels alone.

### Direct intervention on what reaches Paddle

I ran the ten existing synthetic prototype bills in `artifacts/r38-10doc-live-prototype` (13 sheets) through six local render/OCR conditions. PDFium at 200 dpi, calibrated scan profile from each record, seed 100 times one-based document index plus zero-based sheet index. [Paddle settings](../scripts/run_pillar1_validation_batch.py) were fixed on GPU. Each intervention changed only the indicated PDF operators in memory, retaining the text, positions and size operands. The font experiment deliberately avoided reflow to isolate the exposure to OCR. Only 11 pages contain the changed rule strokes.

| Variant | Required literals detected out of 303 | Nonblank OCR lines | Sheets with different text sequence | Sheets with different line count |
|---|---:|---:|---:|---:|
| Original 0.55 pt | 297 | 1,026 | 0 | 0 |
| Identical repeat | 297 | 1,026 | 0 | 0 |
| 0.35 pt | 297 | 1,026 | 8 | 2 |
| 1.05 pt | 297 | 1,029 | 9 | 4 |
| Remove standalone rules | 298 | 1,024 | 9 | 3 |
| Replace selected Helvetica Bold runs with Times Bold | 296 | 1,029 | 11 | 4 |

For the literal test, uppercase, remove non-ASCII-alphanumeric characters and search the concatenated native-order OCR for each normalized required value. This permissive test allows coincidental matches, wrong owners and broken grouping. It is a paired sensitivity check using the same baseline, unsuitable for comparison to other rendering runs. No regional fill intervention or margin intervention was tested. Ten examples cannot establish population equivalence. Stable aggregate recovery can coexist with different text order and line boundaries. Retire the fine prediction losses while keeping render variation and testing final input geometry, reading order, ownership, collisions and survival.

## 5. Which checks to change, and how far

### Scope the proof to the statement it supports

The addendum already allows many missing attributes. The actual pipeline also recovers local components, even when the global review fails. Most pages in the release came through that path. Extending it is more promising than adjusting the number of permissible mistakes.

| Observation or defect | What it can stop | What can still be learned if independently witnessed |
|---|---|---|
| Protected source, broken receipt, unauthorized lane, wrong scope, unresolved page identity | All affected uses of that source. Prevent contaminated siblings crossing partitions. | Nothing requiring that identity until fixed. Retain the audit trail. |
| Duplicate or missing native spans, ambiguous ownership, adverse prior read | Full transcription, ownership, dependent local labels and potentially inventory | Unrelated regions with their own complete evidence, or an independently observed wall if its measurement needs no ownership assumption |
| Missing cell, false split or merge | Inventory closure, counts, affected types, attachment relations and negative claims | Identified siblings, known shared boundaries, validated lower bounds |
| Painted overlap, rule through text, changed frame, warped or misregistered region | Dependent coordinates and affected physical adjacency. A bad transform can affect the whole frame. | A clearly named field can retain identity if its evidence and scope survive the defect. Re-register before using warped geometry. |
| Two plausible rules or table anchors | That start, affected span or table relation, table closure when materially ambiguous | Unrelated tables, independently supported column presence, surviving header identities |
| Uncertain font, tint, weight or margin | That visual measurement | Usable space, semantics, print extent and positive or negative side evidence with their own support |
| Rejected or missing carrier, style or page metadata | The direct condition and any inheritance relying on it | Local cell tasks whose page and source scope are independently established |
| No OCR or no printed heading found | Text or heading observation, potentially the ability to prove an absence | A physically demonstrated blank panel, graphic or headerless body |
| Incomplete Clerk record or unresolved extraction answer | Dependent Clerk and extractor training | Blank geometry and structure under their own permissions |

For each claim store the underlying object, proposition, source and frame, witnesses, counterevidence, scope, permitted objective and reason when withheld. Delineate **observed positive**, **observed negative**, **bounded or partial**, **unknown**, **inapplicable** and **disputed**. A local grant must never switch a parent record to generally approved. Recompute the dependency graph after corrections. If deleting a disputed region changes other ownership, walls, order or allocation, reopen those claims. Test each promotion by attempting to invalidate its specific proof, including historic objections and differing page readings. Maintain the earlier static-text release policy and do not send a positive geometry decision into it.

Discarding a cover at three unresolved types has poor explanatory power. Zero of the 310 held covers have just that blocker. A universal 25% rule would make the same conceptual mistake. The unresolved fraction can prioritize review. Granting completeness instead requires every relevant *object* accounted for, with permissible unknown attributes. A single missing cargo body invalidates that statement. A dozen uncertain weights need not.

### Held covers and the remaining cargo problem

**Held-cover screen.** Start from the 310. Retain source eligibility and all global holds. Look for an independent visible field title, uniquely attributable entered evidence, matching primary role and kind, closure of the relevant ownership and exclusion neighborhood, removal of disputed/dependent components and corroboration where the third read exists. Inspect the remaining instances on the page. A broader noncore screen found 195 possibilities on 61 covers, without exhaustive visual confirmation. The stricter screen and visual review yielded these counts.

| Scope | Candidate regions with two types | Covers or bills | Isolation groups |
|---|---:|---:|---:|
| All strict candidates | 60 | 30 | 17 |
| Previously no contributing sheet | 43 | 23 | 12 |
| Development subset of all candidates | 29 | 14 | — |

Only one candidate also had support for all four coordinates. Examples 5939/9349/11905 have usable R15, R16 and R19 despite cargo and signing disputes. 1256/5505 has a usable discharge field R17 despite fragmented lower captions. On 926/3638/10543 the consignee function is visible in R07 but a rule crosses the address. On 1140/4577/7486 identifier problems prevent a safe inference. These are reasons to preserve a narrowly supported type and decline an unsupported rectangle. **If all strict candidates pass independent reissue**, contributing covers would be 1,644 and contributing bills 1,743. Neither number counts fully labeled forms. The wider queue, sibling matches and these results can overlap.

**Cargo.** Only 470 covers have both types for shipper, consignee and cargo body together, and 337 have all three also positioned. The prior [accounting of the cargo exception](r38-flow-v7-bill-accounting-and-training-readiness-2026-12-24.md) identified 401 single proposed bodies held just as dependent at cell level and 89 cases failing the physical independence test. I re-examined the latter. [Component isolation](../scripts/r38_refine/component_scope.py) rightly preserves the effects of removed regions. [Cargo recovery](../scripts/r38_refine/cargo_components.py) can compare expanded envelopes or slightly different snap outcomes even when there is no ambiguity for a *name*.

* Five cases resolve to the same physical stroke after joint wall recomputation, retaining centers, order, spill and overlap constraints. Seven more have intersecting expanded envelopes with no actual conflicting contact. The latter cell reviews are 6555, 8723, 6270, 9337, 6510, 6647 and 6716. Restricting even the header/body pair to no detector overhang leaves six pairs.
* At 366/8723/12373 an OCR heading extends 2.1 px above a wall at y=929.5. Its x interval 582–928 fits between unrelated neighboring cells ending by 557 and beginning at 1263. Raising the whole envelope creates two artificial contacts. At 2445/5951/10410 actual status marks overlap and ownership is disputed. Both pass a center-only screen. Use polygon contact, the competing occupancy and the shared stroke together.
* These 12 pairs span three groups, 11 known-form and one development cover. A separately issued type grant would mean 24 regions, 48 scalar labels, **470 → 480 typed triples and 337 → 337 positioned triples**. Reusing the existing upstream exception with a relaxed physical test would accidentally enable 16 coordinates on four headers in a replay. Issue the type at the final, separately audited permission boundary instead.

### Coordinates, open sides and patterns

Of 1,840 active cover regions with incomplete coordinates, 833 encounter overlapping peers, 611 competing compartments, 151 a cargo type-only path, 103 a changed frame, 72 edge search, 56 other disputes and 14 a line issue. There are 3,670 unresolved coordinates and 2,916 with one-sided information. Store an inequality or interval where warranted. Measure a physical stroke once for both sides. Do not equate any feasible box with the author's allocation. A candidate can be geometrically legal but still not uniquely supported.

A strict one-edge probe required an unchanged opposing witness, matching PDF text sequence, own glyph quads inside, no other nonempty PDF glyph entering, unchanged assignment and safe joint projection. It allowed up to one pixel of detector overhang only under exact glyph evidence. All 166 initial candidates had a white intervening corridor excluding two pixels at the walls. A full-span independent stroke test removed 6502/R15 and 8951/R16 for missing support and 6453/R15 for multiple stripes. Final opportunity **163 additional typed rectangles on 163 covers**, 113 booking references, 49 titles and one place/date. Examples include 6057, 7889 and 6265/R06. Of these 162 come from one known-form group. This extends beyond the current normalized 0.003 proof, so it needs an explicit new proof route. It would complete coordinates on five more covers for all proposals, 23 for all active regions and **zero more core triples**. The highest-value work is elsewhere.

Of 42,866 unknown active cover sides, 39,196 have a coordinate. The exact-membership box procedure accounts for 31,748 of the unknown sides and grants no stroke. Across 25,947 opposing observed same-coordinate side pairs with overlapping extent, the diagnostic found no present-versus-open contradictions. Use this evidence to train sharing. Do not copy a short drawn tick down a longer peer edge. Split spans where visibility changes.

Visually inspected dash evidence includes 8701/R20–21 left, 424/R07–08 bottom, 7728/R21 left and 7787/R05–06 bottom. At 9431/R05–07 a broken-looking wall has a paired raster signal. A permissive periodic test also admitted textures and sloped solid strokes. Requiring an invariant continuous core in both spans and excluding ambiguous PDF multiplicity left 2,365 possible solid sides plus three independently supported periodic ones. This would add 271 regions if full pattern were required. There are only four original dashed labels, an inadequate generalization control. Binary presence has far more value per unit of review. Keep pattern maskable and validate the realized appearance.

## 6. Rework the labels by function

The 50 existing roles all occur on covers. The largest initial cover proposal contains 46 objects versus a capacity of 52. This neither proves the originals are complete nor establishes the capacity needed after decomposing compounds. The more immediate need is clearer units and separate, coexisting attributes. Keep the 50 names as provenance and fine labels where they really apply. Do not copy the flat list into the new model unchanged.

### Role, kind, multiplicity and local meaning

| Current group | Proposed contract and reader instruction | Why it matters |
|---|---|---|
| Header and brand | Group issuer panel, graphic, issuer address, document caption, version/status overlay and dynamic page number. Mark graphic footprint independently of OCR. | 1,027 typed logo rectangles and 900 document titles on covers, zero ordinary placement observations for these roles. A title can be centered independently of a field caption. |
| Parties | Keep shipper, consignee, notify and agent functions. Distinguish the requested party, an alternate or repeated block, an inline reference such as “same as” and the party actually named. Distinguish issuer/local office, forwarder and delivery contact by explicit scope. | Cover rectangles include 1,248 shippers, 1,256 consignees, 1,280 notify, 129 additional notify and 307 delivery agents. Occupancy does not prove the office's function. |
| References | Record a generic reference field, printed scope and requested subtype, plus the distinct printed identifier location, barcode or copy relation. Train subtype only with evidence. | Four positioned consignee references are all in one group. Of 154 carrier code rectangles, 149 are in one group. Values and nearby labels cannot supply an independent carrier or document type. |
| Routing | Preserve order, port versus inland function, direction, combined/dedicated prompts and header-to-entry relation. Record vessel prompt, voyage prompt, shared space and observed entry separately. Allow a broader endpoint or transport family when the exact designation is unclear. | Adjacent ports and destination can be distinct. A shared printed box can have two functions. Vessel content can change without a new form. |
| Cargo and equipment | Separate table shell, header, writable canvas, inset schedule, equipment subtable, totals in words, fixed receipt and any inline blank. Allow a headerless writable body. | Only 397 positioned cargo bodies, 429 headers, 10 equipment headers and 18 schedule bands on covers. No reduced-complete cargo body or header. Ordinary caption placement is inapplicable to many. |
| Freight and valuation | Separate charges grid, rate/tariff terms, totals, payment terms/place, service/movement and value declaration. Specify zero or more table instances. | 190 charges rectangles have zero reduced-complete examples. A payment note may be present without a charges grid. A payment field and actual grid coexist on 45 sheets. |
| Execution | Give a signature panel, stamp, blank, date and place independent coordinates where observed. Record explicit issue, shipped-on-board and delivery meanings as semantic attributes. A combined line can share a panel. | A printed signature area can contain variable stamps and signatures. On covers there are 896 signature rectangles, just 17 reduced-complete. A date shape does not identify an event. |
| Legal and other print | Distinguish text block, column index, continuation link, reading direction, printed paragraph purpose, sidebar and graphic. Replace ordinal column roles with indexed instances. Preserve unresolved print function. | There is one positioned third legal column on covers. Sidebar position and rotation are different attributes. A receipt can contain ordinary prose and a number space. “Other” gives no text-reuse authority. |

Physical kind currently mixes purpose and shape. There are 11 kinds. A modal role-to-kind choice made outside each isolation group still disagrees on 1,423 of 31,008 typed rectangles. For example, payment and declared value appear in multiple physical arrangements. Keep structural kind independently observable. A combined **writable field** superclass can cover party, reference, route and execution boxes for a physical task. It cannot grant their meanings. On primary, isolated, positioned and assigned cells with no prior, crop, fragment, compound or scope objection and an observed companion type, 322 disputed kinds agree at this coarser level. A narrow family probe also finds 111 disputed roles sharing a parent (transport, origin, destination, notification, issue, reference or legal). Removing repeated-role cases leaves 318 and 77. These are candidate parent labels. A parent category must be true under both readings. Do not grant the child by majority or collapse a shared panel into one writable slot.

Preserve repeated components as `primary`, `distinct`, `repeat_of` and true continuation or fragments with links. With matched occurrence inventories, observed geometry and integrity checks there are 405 candidate distinct and 33 repeat links. Training on approved multiplicity while prohibiting every repeat during sampling would be internally inconsistent. Enforce uniqueness at the level of a particular required primary function per scope. Permit duplicate visual references only when their instance or sharing relationship is coherent. Do not infer a duplicate claimant from the number of printed copies.

### Printing, placement and height

The [class census](r38-flow-v7-12823-classes.csv) is evidence of strong selection. Summing the disjoint lanes over all sheets gives 20,710 ordinary captions and only 48 observed print-kind “none”. There are zero `form_code_stamp` and `rotated_legal` print-kind observations. One observed zero static-line count competes with 24,317 one-line counts. Of 34,726 orientations, 68 are counterclockwise, concentrated in two development groups. Of 804 top-center labels, 773 are in one group. These are label counts, not estimates of prevalence in real forms. Treat unsupported directions as withheld, explicitly review rotations and do not silently invert them.

| Ask this | Evidence available | What remains separate |
|---|---|---|
| Is there fixed print? | 6,851 nonzero static counts without print class. 6,149 also have direct fixed/mixed/issuer basis, fixed or issuer evidence, no unknown ownership and no prior objection. | Fixed versus dynamically printed versus entered spans, exact print class, reusable text. No reverse inference from an unknown count. |
| How does it relate to the writing area? | 963 masked placements across 437 pages in 49 groups have a single fixed caption above the entries. 721 agree on fine subtype, 242 differ. Only 52 are development and 874 come from one group. | Above, beside, inline, reserved full panel or overlay are separate from left/center alignment. Fit the actual caption strip, independent of observed entry occupancy at generation. |
| Is the panel predominantly paragraph print? | 124 currently masked multiline blocks on 119 pages across 65 groups. Of these, 36 disagree between legal prose and carrier receipt. Excluding repeated roles leaves 56 cases. | Commercial function, true writable blanks in the block and the literal text. |
| What size and direction? | Use observed baseline direction, fixed-line height perpendicular to it, block height, line count bucket and clearance separately. | For mixed-only lines without a measured run, withhold height. An unknown line height cannot equal zero. |

The 963 require a positioned, typed horizontal field, caption only and exactly one static line. Require an unpaired primary, matching full assignments, no adverse prior moves, scope or crop, one fixed whole cited line, at least one separate entered line, no mixed or unknown, no PDF text mismatch and two readings supporting an upper caption. All OCR and projected polygons must fit both original and released bounds and the caption bottom must precede every entry top and lie in the upper half in all combinations. There is an exact PDF heading witness on 568. See cell reviews 811/R22, 2951/R16, 6000/R02 and 6028/R04. Counterexamples 438/R02 and 657/R11 belong to 42 cases where two upper-left readings instead have horizontally separated, vertically aligned physical spans. Of 164 upper candidates called top left twice, 49 are within one pixel of horizontal center on both frames. A naming convention is no substitute for physical alignment.

For multiline candidates require legal-clause kind, two full-panel readings, exclusively fixed evidence, all boxes contained and central text rows fully in each half on both frames and both bounds. Examples include 7718/R27 and 8676/R17. These diagnostics teach **relations**. On a truly empty field there may be no visible entry to compare. Learn the printed strip relative to the available allocation there, and do not derive an expected entry position from whitespace alone.

A more useful completeness test would require a graphic footprint for a graphic, a print band for a caption, a column plan for a table and a writable allocation for a field. Inapplicable attributes should be outside that task's denominator, with explicit applicability. The same change avoids fabricating easy `none` labels on titles, tables, graphics and legal blocks.

## 7. Tables require a different unit of representation

A single cargo, freight and equipment track, each capped at seven, confuses the number of headings, functional columns, printed dividers, subtables and repeating body bands. In the draft, a table can have a header tick and no body wall. That distinction is important. Extend it to partial segments, multiple instances and separate physical and functional boundaries.

| Cover family | Issued positive / negative / unknown track | Current closed / all starts / all binary | Potential after restricted replay |
|---|---:|---:|---:|
| Cargo | 429 / 0 / 1,185 | 152 / 73 / 25 | 167 / 80 / 26 |
| Freight | 134 / 81 / 1,399 | 80 / 60 / 30 | 105 / 81 / 59 |
| Container | 12 / 30 / 1,572 | 12 / 0 / 0 | unchanged |

A closed positive establishes the end of the header inventory. “All starts” additionally requires every occupied start. “All binary” additionally requires both header and body divider states at interior boundaries. The outside edge is not an interior divider. A negative concerns that track as defined. It may say very little about a lower body or a list of equipment embedded in cargo.

**What can be recovered.** Rejoin the [track actors and scope](../scripts/r38_refine/track_scope.py), original header groups and inventory, allocation, ownership and direct histories. Require exact unique applicable actors, verified typed anchors and surviving eligible extents, no affected removed owner, link conflict, restriction, targeted change, alternate correction or unresolved reading objection. A suffix needs two complete header inventories and an unambiguous end, not just an agreed prefix. Independently rescan at the exact span across the *whole* neighboring gap with [the raster profile](../scripts/r38_refine/rule_audit.py). Require one matching dark band, including when clipped to the authenticated bounds, and the original span contained.

* This supports testing an extra 361 positive freight divider bits on 58 covers (169 header, 192 body) and 59 on 13 riders (50 header, nine body). The separate suffix test adds 15 cargo and 25 freight cover closures and 15 and 29 rider closures respectively. Bit recovery alone takes fully binary cover freight from 30 to 42. Suffix recovery alone gives 45. Together they give 59 from six groups, 54 in one. Rider freight rises from 16 to 43 within a single group. The weakest evidence remains cross-family variety.
* Another probe finds **71 additional cover cargo header prefixes**, 273 occupied slots, 211 starts and 140 supported header strokes, with all proposed starts supported on 48. This uses a separate typed-anchor path and an independent physical check. It conveys no tail, body, page-condition or table-completeness right. The starts include cases that need no drawn separator. Rider cargo has another 74 starts and ticks on 20 pages in one group from reversible PDF tests. These measures overlap other reporting units.
* **A check to strengthen before training.** Of 2,507 issued positive segments rescanned (1,471 cargo), two issued cargo headers at index 2, cell/attribute 9333/12570 and 9236/11756, have two visible dark vertical strokes within the same nominal gap. The picker chose opposite strokes, yielding normalized starts 0.35157 and 0.31556. Visual inspection confirms both strokes on each strip. A line clearly exists. It is not clear which boundary belongs to that heading or whether a narrow column was omitted. Challenge both starts and corresponding header assignments, along with dependencies, before reuse. Both are open-count cases, leaving the closed counts above unchanged. Three PDF-supported body bands touching gap boundaries also deserve review. Proposed additions at 9474 (multiple bands) and 9172 (extent change on clipping) were excluded. The frozen product still contains the original decisions.

**Where a bigger track or looser absence test would fail.** Grouping probes find 87 potential overflows including held pages. On issued covers the repeated groupings exceed seven in 38 freight and seven container cases. Stacked six-plus-five freight bands occur on 61 covers and 40 riders. Two rows of headings may be separate grids, while a three-plus-two side-by-side cargo arrangement may be one header. A single wider flat array would still confuse them. Five rider zero tracks have corroborated body evidence with no heading. Of raw cover container empty-list candidates, 51 have a contrary direct presence observation (22 without a heading, 12 heading uncertain, 17 grouped). Checks 426/8032, 8702/11370 and 6617/11128 show seven, seven and eight equipment headings inside the cargo area. 8782/11560 has three payment-related headings in a payment field. Require evidence of function and spatial scope. Neither a missing separate anchor nor a few words prove absence or presence of a dedicated grid.

**Proposed label.** A table instance references its parent and purpose, top and bottom extents, header presence, body presence, sibling or continuation link, ordered leaf columns, spanning heading membership, separators with start/end along the orthogonal axis, and explicit completeness for each list. Column text anchor, usable interval and boundary stroke are distinct. Store an observed prefix as a lower bound. Keep `used=true` when a column exists but its position is unknown. Use `used=false` only after a supported terminal decision within that scope. Represent an unheaded body, an embedded list, a dedicated equipment table and a payment-only note differently. A form can contain more than one. Select the sequence capacity after canonicalizing real overflow cases. Reject and log any overflow in the chosen representation, with no truncation.

## 8. Controls, style and later sheets

Treat an input as a request the user or system can make before generating the form. Keep it a mandatory learned control only if it has an observable definition, independently replicated alternatives and a measurable effect under intervention. A label that describes the filled shipment, account holder or capture pipeline may be valuable for another purpose.

| Cover condition | Observed out of 1,614 | Decision under discussion |
|---|---:|---|
| Page role | 319 in 95 groups | Use sheet function and sheet position separately. Keep the four names as known combinations. Do not copy the staging code. |
| Form style | 140 in 34 groups, 127 full, 13 horizontal, 0 borderless | Learn local wall layout and co-occurrence. Support optional regional constraints. Derive a summary from a fully rendered form if useful. |
| Carrier tier | 66 in two groups, 65 large, one forwarder | Remove from mandatory conditioning. Preserve authenticated metadata. Do not infer the commercial class from logo prominence or form density. |
| Document type | 61 in eight groups, 44 SWB, 12 MBL, five MTD, zero HBL | Separate printed instrument/title, transport scope, issuing relationship, negotiability where explicit, and status or copy marks. Allow unknowns or multiple cues. |
| Has freight table | 161 in 27 groups, 80 yes and 81 no | Ask for a charges area or particular grid as a design constraint. Check the result against the realized component inventory. Distinguish rates and payment notes. |

All five together leave 22 covers in one group. Dropping the carrier and document requirements gives 84 covers in 14 groups with page role, style and freight status, then 319 in 95 groups on page role alone. This is diagnostic co-observation, never a change to the joint flag. For the other controls, counts of paired initial and direct agreement in the cover comparison are much larger (365 carrier, 1,204 document, 1,299 style, 1,460 freight). Repeating an interpretation of a header is different from independently identifying the company relationship or the applicable instrument. At attribute review 10223 a combined title coexists with a sea-waybill overprint. At 11370 and 12045 reference evidence does not settle the issuing relationship. Preserve what is visible. Do not train a four-way mutually exclusive instrument classification from such observations.

There are 55 covers with a positive local freight track and no global freight condition. Forty-four also lack an observed page role. Eleven have it, and seven pass the separate freight witness while failing an earlier page citation check. Test a narrow local positive permission on those. Keep the other metadata masked. Conversely a positive page condition can occur without a measured track. The prior 52/52 fresh checks on admitted freight negatives support that narrow path. Review 11615 illustrates why all nulls cannot become negatives. A tariff and another rate grid can remain even when a charges role is missing.

### Does a local description of ruling carry signal?

I tested this instead of assuming every real sheet needs a full/semi/open label. Across 1,475 non-restricted covers, split regions into two halves by sorting a hash of source, page, region ID and split number. Swap the halves. For each axis, use observed sides in one half as context and observed sides in the other as targets. Discard targets within 0.003 of any observed context coordinate on that axis to reduce almost-duplicate shared-wall effects. Check whether at least one context side is explicitly open. Estimate drawn-side frequency among **other isolation groups** sharing that cue. Compare to the same other-group estimate without the cue. Give each test group equal mass. Report medians over 30 splits. Brier is mean squared error for a probability, lower is better.

| Prediction | Vertical sides | Horizontal sides |
|---|---:|---:|
| Median target sides | 5,656 | 13,589 |
| Other-group base rate | 0.2446 | 0.1360 |
| Condition on any explicit opening | **0.2128** | **0.1273** |
| Match context observation count only | 0.2493 | 0.1370 |
| Count plus opening cue | **0.2327** | **0.1326** |
| Raw drawn fraction as probability | 0.2660 | 0.1358 |

The count-matched test retains 99.41% and 99.81% of vertical and horizontal observations and requires both context alternatives in other groups. Both pooled improvements persisted in all 30 splits. After matching counts, lane-specific gains are smaller and inconsistent. This is a within-form prediction on observed sides, with correlated repeats, selection bias and a group-held-out lookup baseline. It supports learning with local context and context dropout. A raw density or threshold is unreliable. For fresh generation the context must come from the developing sample or an explicit constraint, never from a real donor at inference. Test unconditional generation separately.

### Page sequences and inheritance

Of the 880 issued later sheets, 228 carry an exact verified subtype (69 continuations, 76 hybrid, 83 legal). A stricter diagnostic requires an intact same-source sequence, order, a released typed spatial witness, a valid bill link, clear preceding evidence and observed applicable page roles. It gives **28 linked cover–rider pairs, 26 in one group, and zero cover–legal pairs**. This measures a narrow permission, not the number of bills with more than one sheet.

A separate physical-position probe identifies 137 candidates on 131 bills in 38 groups (67 F, 31 R, 39 L). Require clean source order and scope, independent anchor citations and retained typed evidence. Later sheets also need bill linkage. Six support new cargo records and 30 support legal clauses. All 30 legal examples are in one group. These are potential binary first/later and content observations only. A matching bill number alone would also link some revisions and attachments.

Replace the old complete previous-style vector. There are no covers with the complete original page-style fields. On 25 paired port-of-loading examples the median horizontal edge displacement was 0.03% of width and vertical displacement 17.64% of height. Blind box copying would teach false vertical agreement. Record individually witnessed carry-over of a logo, reference strip, column alignment or print profile. Use a packet identifier, parent sheet, position, content flags (new cargo, repeated header, terms, summary), local table link and independent geometry reuse indicators. Page content, status as a later sheet and inheritance are distinct learning tasks. Do not carry private values into a reusable layout.

## 9. What is required for an actual generator

### Occupancy is the critical missing target

The [mask schema](../scripts/r38_refine/masks.py) can express missing values. The [joint gap check](../scripts/r38_refine/layout_targets.py#L311) deliberately starts with `open_region_inventory`. It already ignores fill, base font, fine page default weight and margins. Removing these cannot open that gate. An in-memory sensitivity test ignores the fixed inventory reason, uses side presence, keeps the core, coordinate, type and form-style checks and requires the positive primary track starts and at most one unresolved divider. With at most one unknown side per region, zero F, one R and six L survive. Removing that last side requirement gives just 19 F in five groups, five R and 29 L. These are different requirements from looser counts in earlier diagnostics. None certifies closure.

The 1,614 cover records have 47,847 proposals within 83,928 available slots. There are **14,263 fully masked holes before a later active region on 1,359 covers** and **36,081 unobserved slots after proposal lists**. More fully masked proposals occur at list ends. No region is observed as `[EMPTY]`. With ordinary cross-entropy, each observed nonempty target contributes a positive gradient equal to the empty class probability on the empty logit. Gradient descent pushes that logit down. There is no positive empty-class term to teach where to stop. Supplying the extraction length, compressing holes or guessing a negative tail would encode reviewer behavior.

The problem can be seen directly in cell review 7848 / attribute 11149. Every proposed position exists and the attribute review reports no missing item. A visible, blank 383 × 60 px enclosure below the title and left of the rider-count area is unrepresented. PDF and raster agree. It may be a blank utility space or a design feature. Record its geometry, then decide its function separately. In 1,436 contributing covers with no reported omissions, 1,412 had the applicable inventory diagnostic. Twenty-nine had unrepresented physical rectangles and 27 of these had no OCR. Across eligible covers there were 104 omission reports covering 113 suggestions, 102 without OCR. These are screening signals, not 113 proven missing fields. A reviewer given only existing IDs cannot reliably reconstruct what was never proposed.

### A smaller, independent inventory task

1. **Define the countable object.** Record the shell, panels and writing/print objects at separate levels. For each collection specify its extent, whether it is exhaustive and how a child, inline blank, spanning heading and repeated mark counts. A blank rectangle can be an identified object with unknown function. A decorative rule needs no fake data field. Require an explicit decision on ambiguous objects before closing that collection.
2. **Make an independent list before showing old IDs.** Use the page raster, PDF objects or glyphs where trustworthy, and OCR as independent signals. Include scans without embedded text. Mark walls, crossbars, nontext graphics, open lanes, blank compartments, stamps and overprints as possible observations. Let a second pass reconstruct a clean form from the page without presenting the first segmentation. Do not expose protected documents, real cross-split counterparts or prior filled answers to the reader.
3. **Reconcile as edits.** Match stable boundaries, print anchors and assignment spans. Provide add, delete with reason, split, merge, move, nest, link or abstain. A reader must be able to redraw two children inside one panel. Keep both versions and the evidence for the adjudication. Recompute affected spans, historical objections, transform, neighbor topology, reading order, capacity and any table closure. Require explicit agreement on the end of the list and explain every uncovered physical or print candidate.
4. **Certify to the task.** A complete panel can train local count and arrangement. An incomplete sheet may provide occupancy positives or a validated lower bound. Only a closed sheet can provide the full page count. In an unordered set, learn count or matched objectness. In a sequence, use end-of-list only on closed lists. Do not label unused regions until the list is exhaustive, the matching convention is defined and capacity has been checked.
5. **Sample structural diversity before mass replication.** Draw a stratified, group-disjoint adjudication set covering known, development, held and currently accepted cases, open or warped forms, scans, mixed ruling, graphics, repeats, multi-band freight, equipment and later sheets. Include cases with no detected defect. Inside allowed partitions use repeated drawings for paired consistency tests and ranking. Add a new independent family before another copy of a highly covered family when the task lacks diversity. Continue until measured per-family error and learning curves support the intended use. No fixed recovery fraction or invented minimum count.
6. **Keep the review economical.** Exhaust existing physical witnesses first. Use targeted DeepSeek V4.1 Flash 1214 reads for unresolved edits under the project's disclosure and spend conditions in a subsequent authorized processing pass. Use separate visual adjudication for contested high-impact cases. Never equate two prompts to the same model with an independent reference. The same template can aid correspondence but cannot supply another page's truth. Report unresolved and permanently restricted cases by cause.

### Useful learning tasks before a closed page exists

From pairs of differently named, fully positioned typed regions whose rectangles are disjoint in at least one axis, count unordered combinations once. There are **251,593** across 2,301 sheets and **224,462** across 1,571 covers. Of 1,225 possible unordered pairs of 50 labels, 1,133 occur on covers and 953 occur in five or more isolation groups. They support relative position, distance, alignment and coexistence on observed examples. They do not prove direct adjacency, a semantic owner, reading order or the absence of an intervening object. Normalize pair contributions within pages and report group balance so dense forms do not dominate. Keep unit reliability for verified observations, with no silent silver weights.

A conditional region completion exercise can hide a known subset of supported cells or their geometry and predict them from other confirmed evidence. Check against the held-out coordinates, sides, print bands and links. Such an exercise supplies an early model test and an inpainting objective. A model always given the missing count or the whole structure has not demonstrated generation from an empty page.

### Architecture and objective implications

I would compare two implementations on the same representation after inventory recovery.

1. **First baseline.** Generate a variable inventory and relations, then condition continuous Flow on those objects, their constraints and sheet frame. Include local masks and uncertainty. This exposes whether the premise, object count or the placement fails. It has a risk of propagating structural mistakes to the placement stage.
2. **Unified candidate.** Share a transformer for count or matched existence, categorical structure and links, and continuous geometry. Compare joint denoising with the factored baseline using identical content requests and budgets. This can learn structural and geometric interactions but needs clean joint observations and an explicit matching objective. Do not require either topology to manage ink rendering, legal permissions or membership verification.

[LayoutFlow](https://arxiv.org/abs/2403.18187) gives precedent for generative layout flow with continuous representations of category and geometry. A separate categorical jump process is a design choice here. [Campbell and colleagues](https://proceedings.mlr.press/v235/campbell24a.html) and [Discrete Flow Matching](https://proceedings.neurips.cc/paper_files/paper/2024/hash/f0d629a734b56a642701bba7bc8bb3ed-Abstract-Conference.html) inform discrete or hybrid modeling. [TabbyFlow](https://proceedings.mlr.press/v267/guzman-cordero25a.html) studies mixed tabular features. None supplies missing inventory labels or a validation of our B/L design. [PubTables-1M](https://arxiv.org/abs/2110.00061) is relevant for canonicalizing inconsistent table segmentation. [GriTS](https://arxiv.org/abs/2203.12555) motivates scoring topology and localization separately.

The existing [V6 training path](../src/document_ocr/synthesis/flow_v6/blank_form_flow_model.py#L493) masks both noise and targets by batch row before taking all pairwise transport costs. That is a risky pattern to copy into heterogeneous V7 supervision. On the 1,614 actual cover coordinate masks (1,467 unique), keeping Gaussian rows fixed, permuting targets in batches of 32 and undoing the permutation changed 1,318, 1,279 and 1,291 assignments under a reproduction of that masking pattern with seeds 42, 190 and 20261224. For a cost evaluated only on each target's observed coordinates, the comparison changed zero assignments. Test ties separately. This diagnoses assignment dependence in a candidate objective, not a measured error in a trained V7.

Use independent noise as a control. For noise row i and target j with at least one observed scalar, test cost `sum_d m[j,d] * (z[i,d] - x[j,d])² / sum_d m[j,d]` using finite observed values only. Exclude unobserved coordinates before arithmetic. Exclude zero-support examples from that cost. Account separately for object matching, discrete fields and scale. The calculation does not solve matching variable cardinality by itself. Withhold missing values from corruption, matching, attention to clean inputs and losses. Never inject the true number of objects into an unconditional generation evaluation. Test invariance to masked payloads, slot permutations, row order and inactive padding.

## 10. Decision order and how to tell whether this worked

### Ranked refinement passes for discussion

| Order | Work | Evidence of success | Cost or limitation |
|---|---|---|---|
| 1 | Freeze source, agree on countable objects, field applicability and ownership. Challenge the two conflicting cargo starts in the next version. Create a small disjoint reference set with blind reconstruction and corrections. | Independent reviewers agree on counts, units, links, terminal claims and core feasibility, with discrepancy records. Repeated forms with changed entries retain stable printed requests. | Requires visual decisions even on some “good” pages. Highest value because it changes what complete means. |
| 2 | Derive the reduced masked learning view and structural relations from the pinned export. Test isolated grants for held fields, cargo types, coarse print and table evidence. | Side-by-side mask, permission, class and group changes reconcile by source. Every change has an admissible witness, no leaked dependent claims and repeatable readback. | Fastest route to richer local evidence. It does not by itself solve the stopping problem. |
| 3 | Expand independently closed inventories and edit the disputed groupings. Prioritize underrepresented families, drawings with changing roles, equipment and real multi-table examples. | Measure complete panels, complete sheets and exact counts by family alongside local coverage. Show both newly usable and withdrawn items. | More expensive than copy-forward. Counts cannot be projected reliably from known-form fragments. |
| 4 | Fit local placement and count baselines, then compare factored and joint generation. Keep the synthetic facts, renderer, Clerk, scan profiles and evaluation folds fixed. | New forms meet fit, completeness, validity, diversity and held-out control tests without real donors. Rejections and post-processing burden are reported. | A good conditional completion model can still fail unconditional generation. |
| 5 | Run fixed-shipment paired fills, OCR and real-transfer trials. | Better evidence retention and real-neighborhood coverage on unseen families, followed by lift on prespecified extractor endpoints. | Only controlled training can show recovery beyond the comparable R34v2 benchmark. |

I would spend the first adjudication effort on **inventory and repeated-form disagreements**, then the table and caption recoveries, before broad coordinate polishing. The 163 coordinate opportunities illustrate the reason. They are disproportionately one family and leave core coverage unchanged. The 23 potential new bills illustrate a second distinction. Breadth increases even if no complete page is gained.

### How to measure over-strictness as well as over-admission

* Freeze a reference population **before** tuning a rule. Sample passes, denials, abstentions, both lanes, major failure families and clean-looking controls. Preserve inclusion probabilities. Keep a separate group-disjoint final challenge set. If targeted failures are oversampled, report stratum-level estimates and reweight to the actual population only where defensible.
* Have an independent reader reconstruct and mark applicable objects before showing any proposals. Adjudicate discrepancies using page evidence, including graphics without OCR. Separate real source ambiguity from annotation error. Report undecidable cases in the denominator of coverage and disclose how they enter error estimates. Use human checks for disputed high-impact truth where independent evidence is insufficient.
* For every claim report true admissions, wrong admissions, valid items incorrectly withheld, correct denials and unresolved cases. Measure precision of grants and retrieval of available evidence, separately for positives and negatives. For caption or column opportunities compare at the proposed resolution. “Above” cannot be scored as an exact left or center prediction.
* Change one proof or target definition at a time. Evaluate on the same addresses. Report additions, withdrawals, reassignments and affected neighbors, unique newly contributing bills, newly complete inventories, independent group gain and per-class support. Interactions need their own combined replay. Never sum counts from the diagnostic queues.
* Use group-resampled uncertainty and show worst supported strata. With only one or two groups, disclose that generalization is unmeasured. Plot precision against coverage with error intervals and predeclare the tolerable consequences for each task. A sample with zero observed errors is not a proof of zero risk. Keep leakage, protected membership and unauthorized literal reuse as hard failures, regardless of statistical estimates.

### Revising the generator's five gates

1. **Physical and structural correctness.** Keep zero accepted hard failures for collisions of incompatible siblings, bounds, impossible shared walls, broken links, unresolved required objectives and unintended duplicates. Explicit nesting and overlay are legal when typed. Test required writable capacity with synthetic payloads in the actual renderer. Track raw first-draw validity, retry budget, edits and post-validation yield separately. The draft's 99% target could refer to the first-draw rate. A rejection loop must not hide a bad generator.
2. **Control obedience.** Vary one supported request at a time with the same latent draws. Measure changes to requested objects and disruption to unrelated structure. Measure regional wall presence, shared extents, title/stamp roles, repeated references, table instances and continuation consistency. Check constraints on the rendered realization. Avoid the assumption that horizontal style forbids every short vertical tick or that all legal sheets must have exactly two or three columns.
3. **Realism and coverage.** Compare generated forms to reconstructed independent forms at the same observation level. Stratify by function, structural complexity and capture, use equal sample sizes, grouped splits, real-versus-real calibration and coverage in both directions. Check counts, size, white space, wall runs and adjacency, table topology and alignment separately. Never let a discriminator use extraction masks, filenames, repeated origin or lane identifiers as shortcuts. Keep the draft AUC as a diagnostic only. A model can be hard to distinguish while losing rare structures. Run the existing model-input neighborhood tests after fill and Paddle on token content, geometry, reading order, joint content-position and extractor states.
4. **Independence and novelty.** Hold out entire isolation groups. Test exact and near-copy controls, nearest matches on geometry, wall graphs, assignment and printed organization. Compare nearest real-to-real matches as a baseline for standardized designs. A high box IoU alone neither proves copying nor certifies novelty when low. Check that donor text, identity and private filled values cannot be reproduced.
5. **Inspection and downstream utility.** Keep the proposed 20-form gallery as a legibility check. Include random, rare and failed draws. Inspect blank, filled, OCR and final token-coordinate views side by side. First test one generated form with different shipments and one shipment across forms. Then compare new versus current forms under the same Clerk, and new versus current Clerk on matched forms. Include a reconstructed-form diagnostic where allowed. Evaluate missing evidence, ownership, cross-column assignments, continuation, encoder truncation and per-field false positives as well as F1. For the extractor use matched compute, data size, seeds and an aligned evaluation schema. Report common-field scores against R34v2 separately from expanded fields, domain slices and known-form effects.

## 11. Verification boundary and deliverables

* The new aggregate tables are [by target and unit](r38-flow-v7-refinement-support-12823.csv) and [by semantic role](r38-flow-v7-refinement-roles-12823.csv). They complement the existing [class](r38-flow-v7-12823-classes.csv) and [coverage](r38-flow-v7-12823-coverage.csv) tables. In the support file `unknown_pattern` means a positive side without fine classification. `regions_survive` means at least one active reduced region on the sheet. The core is the existence of shipper, consignee and cargo body with both types, plus four coordinates for the positioned version. Region-pair counts are unordered per sheet.
* Audit computations used read-only local joins, predicate replays, physical and visual inspections and an in-memory OCR perturbation. Diagnostic queues are neither releases nor ground truth. Reproduce any proposed grant through the pinned evidence, inspect counterexamples, explicitly recertify its precise scope and run independent postflight in a **new** version before training. Do not silently grandfather the two contested starts into that view.
* The narrower technical conclusion is that this dataset can support much more **local structure learning** than a single “fully labeled” count suggests. The evidence also shows that simply accepting more proposed boxes could reinforce inconsistent decomposition. The uncertainty that remains is the number of forms that can be closed under an agreed definition, the reliability on independent families and the generalization of a new generator and extractor. Those require the next measured pass.
