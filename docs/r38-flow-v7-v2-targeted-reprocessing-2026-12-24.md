# R38 Flow V7 | Targeted V2 reprocessing, evidence and training scope

24 December 2026 · Replaces the original V2 at the same local dataset path · [Coverage by field, lane and page type](r38-flow-v7-v2-targeted-coverage-12823.csv)

## Decision and location

**Use the refreshed V2 for masked, conditional layout experiments.** The input to this experiment includes the identities of requested fields. The model learns where the requested fields can go and, where observed, related printed properties. This release adds evidence on pages we already had. It does not certify complete lists of fields for generating a whole bill from scratch. No production Flow run, Clerk training, synthetic population generation or extractor training was performed here.

The original [V2 report](r38-flow-v7-refinement-v2-release-2026-12-24.md), [its coverage](r38-flow-v7-refinement-v2-coverage-12823.csv), [the reprocessing pilots](r38-flow-v7-reprocessing-pilots-2026-12-24.md) and [the design review](r38-flow-v7-refinement-design-and-evidence-2026-12-24.md) describe earlier checkpoints. The figures below are measured after the paid calls, independent checks and combined release replay. The development lane and known-form lane have different uses. Counts from familiar forms must never be treated as counts of unseen designs.

| Local item under `data/corpora/r38-flow-v7-20261223/` | Meaning |
|---|---|
| `ml-release-12823-v2/` | Current training view, summary SHA-256 `4381b27be98e0bd85b15d7271deefabf462e5f25d160cfceb85002350fb2d56e` |
| `ml-release-12823-v2-before-cad250b827cf/` | Frozen comparison copy, summary SHA-256 `cad250b827cf9fa080d27557c9f747a76cb8420c0fe2ed079473a426185e31db` |
| `review-12823-v2/` | Six pinned inputs for local, freight, whole-sheet, printed-price, heading and cargo review |
| `ml-release-12823/` and upstream receipts | Unchanged parent evidence. Never concatenate this parent, the backup or the review inputs with current V2. |

Use the hashes above to distinguish these two publications of the same V2 protocol. The new vocabulary and the `allocations` scope require the updated consumer. The new summary covers the learning files, evidence and coverage, review input digests, parent receipt and publishing code. A hash binds bytes. It cannot certify the truth of an AI reading.

## What we gained

The 4,508-page index has 748 exclusions and 3,760 eligible pages. Of these, 2,529 supply at least one approved component and 1,231 remain held. Of 1,924 eligible covers, 1,649 supply some supervision, including 447 development and 1,202 known-form covers. The other 275 covers remain held. No page was newly admitted or discarded. A bill can have an eligible continuation and a held cover.

| Measure | Original V2 | Refined V2 | Change |
|---|---:|---:|---:|
| Bills with any released fields | 1,746 | 1,746 | 0 |
| Shipment groups / isolation groups | 1,584 / 338 | 1,584 / 338 | 0 / 0 |
| Observed scalar targets including derived families | 527,197 | 534,753 | +7,556 |
| Regions with four coordinates | 34,593 | 34,759 | +166 |
| Regions with coordinates and role | 32,447 | 32,860 | +413 |
| Regions with coordinates, role and kind | 31,171 | 31,824 | +653 |
| Sheets with at least one such region | 2,459 | 2,488 | +29 |
| Bills with at least one such region | 1,709 | 1,729 | +20 |
| Shipment / isolation groups with that evidence | 1,548 / 329 | 1,568 / 335 | +20 / +6 |
| Covers with both ports positioned and typed | 857 | 934 | +77 |
| Covers with both ports and delivery positioned and typed | 523 | 592 | +69 |
| Covers with shipper, consignee and cargo canvas positioned and typed | 337 | 389 | +52 |

The 31,824 include 64 cases with an inherited broad freight type. **31,760** have a specific kind on 2,486 pages of **1,727 bills**. The old 31,171 included a broader overloaded class. It would be misleading to equate the old freight token to a verified grid. The remaining positioned observations consist of 1,036 with only role, 724 with only kind and 1,175 with neither exact component. Preserve the independent masks.

Accounting at the scalar level gives 7,136 new direct observations plus 191 derived role families and 231 derived kind families, minus two unsupported old presence flags. A further 349 existing kinds were revised. The result changes 1,721 pages from 1,403 bills, 1,276 shipment groups and 288 isolation groups. Repeated headings, four corners of a box and a family derived from its role are correlated. None should be counted as an independent example.

| Route to a newly typed and positioned region | Regions | How to interpret it |
|---|---:|---|
| Isolated named fields beside a compound | 127 | Coordinates already known, both types recovered |
| Stable allocated areas | 66 | Types already known, four coordinates recovered |
| Focused crop review | 156 | Completed one or both missing types |
| Freight structure review | 204 | Previously known purpose now has a specific kind and coordinates |
| Cargo heading and body | 100 | New rectangles with source-supported identities |
| **Total** | **653** | Reconciled by original address and region ID |

## Results for the three additional requests

| Cover observation | Development before → after, of 447 | All covers before → after, of 1,649 |
|---|---:|---:|
| Whole-page cover role | 101 → 332 | 319 → 1,218 |
| Whole-page form style | 59 → 231 | 140 → 917 |
| Full ruled | 49 → 199 | 127 → 869 |
| Horizontal semi-ruled | 10 → 32 | 13 → 48 |
| Positive monetary-table control | 11 → 68 | 87 → 465 |
| Negative monetary-table control | 23 → 174 | 81 → 478 |
| At least one occupied cargo heading | 139 → 182 | 500 → 589 |
| At least one occupied freight heading | 18 → 22 | 134 → 220 |
| Both parties and cargo canvas | 104 → 125 | 337 → 389 |
| Both ports | 264 → 284 | 857 → 934 |
| Both ports and delivery | 132 → 151 | 523 → 592 |

The second opinion correctly identified missing controls, sparse heading positions and incomplete party/cargo examples. The cost and recovery estimates assumed selected pilot crops would behave like harder whole sheets. The observed gains vary considerably. Development semi-ruled covers more than tripled. The cargo combination rose by 21 covers. Only four additional development covers acquired positive freight tracks. A control about the presence of a monetary grid and a measurement of one of its columns answer different questions.

Across **all page types**, 1,457 pages gained 2,983 controls, comprising 1,008 roles, 865 styles and 1,110 freight values. The last figure includes 510 positives and 600 negatives before subtracting the two older withdrawals. The new role labels include 899 covers, 70 hybrids, 34 continuations and five legal backs. The 28 new borderless styles are on non-cover sheets. Of 1,649 covers, 431 still lack a page-role control, 732 lack form style and 706 lack freight presence. Component context and logical page order remain distinct from these labels.

The heading review produced 205 additional tracks on 189 pages, 95 cargo across 22 groups and 110 freight across six groups. It added 981 occupied slots, 859 measured starts and 654 drawn heading dividers. The existing physical heading rule independently became usable on six more cargo covers from one group, adding 18 occupied slots, 16 starts and ten strokes. **Combined gain across both paths is 211 tracks, 999 occupied slots, 875 starts and 664 header strokes.** None creates a body divider, a negative suffix or a known end of the table. On development covers, cargo remains at 39 closed starts and nine complete binary tracks, freight at seven and three. The first 205 tracks include 183 carrying existing prior-reader or benchmark flags. No exposure flag has been cleared. Of the 110 freight tracks, 104 came from a single group. Count these examples separately from independent evidence of generalization.

## What changed in the proofs

### Named fields beside a disputed region

The initial failure was scope. An attribute reviewer could identify an unrelated compound panel and invalidate the page inventory. A well-identified port cell on that sheet then lost its exact role and kind even though the geometry survived. [local_recovery.py](../scripts/r38_v2/local_recovery.py) reopens only the named survivor. It verifies source identity, original and second readings, full disposition of native lines, an owned title and entries, enclosure, current coordinates and the disputed regions. It compares role conflicts and geometric envelopes in addition to the earlier graph closure. Only two new labels are possible here. A missing or ambiguous title, shared line, linked actor, unstable placement or contrary history still prevents this grant.

The [pilot](r38-flow-v7-reprocessing-pilots-2026-12-24.md) reproduced 181 previously issued controls. Two independent visual reviews agreed on 127 candidate roles and the additional 32 paid pilot checks agreed on both components. The final replay grants all 127 on 97 covers across 29 groups. The role mix includes 45 ports of loading, 30 ports of discharge, 15 places of delivery, 11 B/L numbers, 10 booking references and 16 other requests. This source alone adds 58 covers with both ports and 53 with the two ports and place of delivery. These are counts of newly complete *relationships*. A single recovered port can complete a pair.

### Isolated allocations

On the 35 sheets previously supplying named types only, all 80 named rectangles passed a separate center check covering 188 owned centers, with no foreign centers. That check does not tell us if removing the rest of the proposal moves a boundary. Replay the original ownership closure and compare the documented compartment, physical isolation, coupled snap and a second snap with every other region removed. Keep the four coordinates together only on agreement. This yields 66 allocations on 29 covers, including 37 in development. The remaining 14 retain their approved types. Six covers still supply types alone.

Only four of these 66 had four measurable walls in the pilot. Physical support for three, two, one and zero walls occurred on 12, 34, nine and seven respectively. The new `allocations` scope carries those positions and their named roles and kinds. It cannot grant an edge, stroke, table, page condition, blank slot or neighboring content. An individual row can still have type-only siblings. The [contract](../scripts/r38_v2/contract.py) validates that distinction and the Flow reader checks it again. The distinction matters for comparisons using physical-wall error.

### Focused semantic review

The screened set had 175 missing-role or missing-kind candidates, 155 geometry-only candidates and 189 membership or instance disputes. The first 330 were the preferred pilot expansion. We attempted all 519 plus the original 48 difficult cases, retaining their previous contrary evidence. The 127 named-cell grants above are disjoint from this queue. Candidates already had four coordinates. Protected evaluation populations, active historical objections, prior-reader and benchmark flags were excluded from this particular queue. The page-level reviews separately respect annotation eligibility and retain the original exposure flags. Those flags must still be obeyed when reporting evaluations.

For each of 567 fields, two independent AI visual assessments were recorded on highlighted crops. DeepSeek saw both narrow and wider views in separately ordered requests. Each view used 300 same-page batches of up to three targets with fully typed controls, deduplicating repeated control crops within each batch. No answer key or selector was shown to the reader. Both calls used the same model. Their errors can correlate.

[The focused decision](../scripts/r38_v2/field_review.py) requires a single printed request, exact agreement on both components, caption or drawing support in both paid views, an original full-pair attribution, confirmed fixed caption and shared ownership of the assigned spans. A common control in both views has to pass with both components and the same visual basis requirements. The old overloaded freight type cannot act as this control. We check the stored parent families, the actual slot contents, both physical and semantic assignments, instance status, objections and the competing singleton count. A second legal-prose box can be legitimate. A second loading port cannot be inferred merely from a role vote. A unanimous new pair unsupported by either original attribution is withheld. Only missing components are written. A general crop question cannot establish a table or cargo partition or promote a neighboring slot.

The narrow view reproduced 441/520 complete control pairs, including 406 with the required visual support. The wider view reproduced 391/518 complete controls and 370 with that support. Two responses omitted a requested crop. On case L480 the visual assessments did not establish a single field. On L535 the other control had already failed. Neither could be admitted even with the missing answer. Both remain masked. No answer was filled from the other view.

Of 567 cases, 219 reached the agreement and control screen, 182 remained compatible after checking known components and routing specialized cases, 157 retained original evidence and 156 survived the competing-slot check. The result on 113 covers and 77 groups adds 120 roles and 138 kinds. There were 102 additions of both, 18 role additions and 36 kind additions.

| Screened cases | Considered | Completed |
|---|---:|---:|
| Missing kind | 140 | 28 |
| Missing role | 35 | 7 |
| Geometry alone | 155 | 89 |
| Membership or instance objection | 189 | 19 |
| Previous pilot cases checked against prior objections | 48 | 13 |
| **Total** | **567** | **156** |

The best yield came from fields with geometry alone. The extra 189 cases yielded fewer for the money. They were included because the same single-field proof could be applied and the user authorized the wider budget. No panel count or membership negative was created. Cases routed to a specialized review can receive separate evidence under its independent rules.

### Freight purpose and structure

[The freight review](../scripts/r38_v2/freight_review.py) covers every one of the 554 previous `freight_table` tokens plus 321 untyped cells with freight purpose, including riders. Two visual assessments agreed on 864 of 875, including 802 decisive grid, list or panel decisions. The paid classification agreed on 788 of these 802. The simple local test of at least two grouped headings matched the binary grid distinction on these 802, including 181 decisive cases outside the earlier pilot groups. Only four of those 181 were grids. This is weak independent coverage of the positive class. The rule has a selected denominator. Applying a heading-count rule to all raw proposals would repeat the original failure.

The label has three separate meanings.

* A semantic role says what the form asks for, for example who pays, a charge amount or totals.
* Region kind describes the local printed structure. A `freight_panel` is one undivided request. A `freight_list` has alternatives or payment rows without supported price columns. A `freight_table` needs charge ownership, aligned grouped headings and unanimous grid classification. A `freight_unspecified` keeps an older broad assignment whose finer structure remains unresolved. It never counts as proof of presence or absence.
* A whole-page Boolean asks if a monetary grid exists anywhere. A local list is compatible with a grid elsewhere. A known positive control cannot locate an individual divider or close a table track.

I inspected all nine retained short grids with two or three grouped headings. The printed evidence includes a spanning freight-rate heading above sparse prepaid and collect columns, currency-qualified columns, and a ruled debit area with repeated rows and a total. A single line of payment alternatives would lack that evidence. A choice marked in a filled example cannot establish what was printed on the blank form.

Of the old 554, 205 remain monetary grids, 237 become single panels, 15 become lists and 97 remain unspecified. Of the 321 other freight-purpose cells, 214 gain a panel and one gains a list. The result is 451 panels, 16 lists, 205 grids and 97 unspecified. Among the latter, 25 had a historical structural type on a different commercial purpose. Such a token preserves only the broad historical observation. It is unsafe to infer the presence of prices or add a new charge request from it. The review removed the 20 old apparent grid-versus-negative conflicts and 252 broad grid assignments to non-grid purposes in the independent comparison.

### Whole-sheet controls

[page_review.py](../scripts/r38_v2/page_review.py) requires both blind whole-sheet readings, the signed original proposal and its field-specific citation. The two prompts use different terminology and visual resolution. They cover all 2,349 conditional sheets, including 1,475 covers, 698 continuation or hybrid sheets and 176 terms sheets. None of the 145 localized or 35 originally types-only sheets is made eligible for page controls.

* For page role, establish a cover, continuation, hybrid or terms sheet from the retained role and sheet evidence. The old component-context record survives even when a separate control confirms the cover designation. It never supplies that designation. The consumer rejects a conflicting designation.
* For form style, a full network needs at least three horizontal and three vertical coordinates, nine joins and one third of the sheet spread in both directions. The alternative horizontal style requires repeated long separators, spatial coverage, dominant horizontal length and limited vertical support. A small footer table cannot establish the style of the full sheet. Borderless requires independent shorter-rule and original evidence checks. Insufficient contrast or ambiguous structure stays unknown. No new borderless cover signal resulted.
* For freight presence, challenge the observations against fixed text ownership, the printed row and original attribute decisions. Where a table exceeds the seven-slot representation, all groups still have to pass the presence check. Twenty eight-heading covers contributed a presence label without clipping the table to seven. For absence, require the original negative inventory, a matching surveyed empty track, no unresolved missing content, no contrary header or regional evidence and negative full views. Nothing here fills a table suffix or grants a whole-page inventory.

Among comparators with two matching clear views, role agreement with prior labels was 520/522, style 177/177 and freight 314/314. Both role errors were riders with contradictory historical evidence. Before challenging price evidence, the masked replay reissued 429/547 known roles, 144/197 styles and 265/320 freight values, 838/838 in agreement. After that challenge it retained 429 roles, 144 styles, 85 positive and 175 negative freight controls. All 833 matched out of 1,064 comparison opportunities. The difference is five abstentions. This is a conservative consistency check against prior labels. It does not measure human accuracy on previously unresolved pages.

#### The extra pricing check changed the answer

An actual example of a failure was a row describing a charge, prepaid and collect. A heading count and even complete agreement on the printed divisions cannot tell us whether these are simply choices. We inspected the printed content on 544 proposed new positives and 90 earlier positives eligible for the masked replay. A separate 49-request challenge covered all three- and four-group new candidates. It found 32 option-only rows, 12 rate rows and five rating rows. The last two classes qualified for the extra pricing test. Direct inspection and that challenge agreed on support in all 49, including seven cases the direct screen considered ambiguous.

The final rule withheld 34 of the proposed positives, including 21 development and 13 known-form. This includes one case with conflicting evidence on a broader band. New controls with evidence include 500 rates, five rating columns and five separate currency columns. We also **withdrew two older V2 positive controls**, G388 and G860, on one-based index rows 1,128 and 3,421. These had been inferred by the local printed-grid rule. Their option columns remain measurable. The page Boolean is now unknown, with no negative inferred. Existing upstream evidence remains intact. Of 114 older positives, 24 outside the comparable panel did not receive this particular extra price challenge. We make no claim of fresh manual verification for those 24.

The 520/522 page-role comparison above had two rider disagreements. The earlier packet evidence in rows 2,778 and 4,467 was stronger than the new isolated views. Neither was overwritten. Where an isolated price crop was ambiguous, the full panel could still show a rate or total, as on G739 and G323. We retained the local kind there without automatically adding a page control.

### Table headings and position

The prior wide-page result of 57/57 on selected headings did not directly transfer to this harder pool. The first broader 100-case challenge reproduced 25/25 freight controls and 10/10 panel controls but only 15/25 cargo controls. The next 100-case trial reproduced 5/25 cargo controls. Of 334 extraneous cited lines, 330 were below the printed heading. A wrapped row and the shipment entries immediately below it were being read together.

The third view retained the relevant printed heading area, native OCR line IDs, boxes and nearby context, separating the lower entries. It reproduced 25/25 cargo controls. The 110 additional cargo and 124 freight group proposals matched in the new view. An independent visual review challenged eight cases. Earlier conflicting answers, including a real six-versus-seven disagreement, could still veto a candidate. The fourth view explicitly separated heading, spanning title and lower entries for 20 combined freight regions. The independent visual screen found 14 rate grids and six alternative-payment layouts. The resulting four extra development covers supplied 17 occupied headings, seven starts and three header strokes.

[band_review.py](../scripts/r38_v2/band_review.py) binds group membership, fixed print, attribution, ownership, spatial separation and earlier challenges. The first text anchor and interior physical starts require separate measurements. A valid occupied prefix can supply `used=true` while a start, divider, suffix, total number of columns or complete body remains unknown. A located divider can supply a start and a header stroke. These grants never generate a body stroke or negative column label. The [existing heading path](../scripts/r38_v2/tables_header.py) also checks isolated headings using physical evidence. The combined counts below distinguish occupancy, measured positions and fully closed tracks.

Development freight remains a scarcity problem. Among 399 conditional development covers the original positive, negative and unknown track counts were 18, 23 and 358. Those 358 include 132 with no freight-charges actor, 78 with no grouped headings, eight with multiple actors, seven singletons, three over capacity and 130 with two to seven proposed groups. Visual inspection of those 130 found 84 with explicit monetary or rate lanes, 36 lacking that support and ten ambiguous. Two inventories agreed on 108/130 groupings, illustrating why grouping alone cannot decide financial purpose. Only 20 initially passed the stricter combination of unambiguous ownership, location, isolation and grouping. Eleven of these included body entries, triggering the fourth review. Agreement in that view can clear a specific objection, while a shared lane or missing evidence on an earlier reading can still block issuance.

### Cargo heading and writing area

The estimate of roughly a thousand missing cargo bodies all due to compound objections overstated what a crop could recover. In the conditional population, 785 covers already had both parties positioned but lacked a fully typed and positioned cargo canvas, including 211 development covers. A challenge with a recoverable original heading and body, ownership and physical anchors could be constructed on 368 unpositioned covers, 74 in development. It included 294 with both parties, 59 in development. Eighteen previously positioned pairs were controls.

One reader enumerated lines from the unmarked image. A separate prompt challenged the proposed rectangles and assignments. On the 368 candidates the first reproduced the precise membership in 240 cases and the second accepted both regions in 322. Both agreed on the partition and separator in 186. On the 18 controls this joint test reproduced 14. Even a double agreement could include an unrelated equipment schedule. The [cargo verification](../scripts/r38_v2/cargo_review.py) checks IDs, competing ownership and objections, two aligned coordinate systems, detector polygons, the shared cut, open-side or visible-rule evidence, usable compartments and separation. For a double closing rule, the inner edge has to be independently identified. No outer border is copied from the written-area decision.

Of 79 possible positive page decisions after physical and history checks, an additional visual veto withheld seven ambiguous panels and one extent-only gain. The result is 71 covers in 18 groups, including 23 in development. Of these, 41 had a compound objection. Fifty-five have both actors positioned after review, including 21 in development. Twenty-five relied on a uniquely supported inner closing rule. Sixteen receive type evidence alone. This yields 112 exact roles, 112 kinds and 400 coordinates. The cargo path alone adds 51 covers with both parties and the cargo area jointly positioned, including 20 development covers. The separate allocation and focused paths can change that joint count further. One group contributes 36 of the 71 covers.

## Integrity checks and decisions on exceptions

[The projector](../scripts/r38_v2/project.py) rebuilds the parent targets. The named-field and allocation paths replay the local source decisions. [Review evidence](../scripts/r38_v2/review_evidence.py) and the task-specific readers bind proposed changes to the earlier targets, canonical addresses, source observations and sealed reviews. [The combiner](../scripts/r38_v2/refinement.py) checks permissions per path and refuses to let one disputed component supply another component's proof. It rejects conflicting field writes, unsupported replacements and opposed table and page observations. [Readback](../scripts/r38_v2/readback.py) checks individual grants against the underlying evidence. [The release writer](../scripts/r38_v2/release.py) rebuilds all rows, compares the hashes before and after the operation, then verifies each target, trace, index and aggregate against the published bytes.

The independent checker uses the standard library and no repository imports. It walked all 4,508 index positions on both versions, plus their immutable parents. It reconciled identity, order, original group and lane, permission bits, physical placements, changes, previous trace entries and every field of the nine-column CSV. It accounted for 33,285 surviving earlier events, including 163 previously retired bounds. No new bound was retired. It found 272 assigned centers in the 127 named fields, 152 in the 66 allocations and 1,783 in the 71 cargo pairs. Membership and coordinate checks exclude ambiguous centers and incompatible owners.

**One deliberately strict diagnostic returned a nonzero status.** It reports any increase in the number of intersecting pairs with complete type labels on both sides. The previous publication had 40 physically intersecting pairs on 36 pages, including 28 fully typed pairs on 27 pages. The new one has precisely the same 40 physical pairs and 34 fully typed pairs on 32 pages. The six alerts are reproducible.

| One-based index row | Pair | Intersection in deskewed pixels |
|---|---|---|
| 884 | R12 / R13 | 0.5 × 0.5 |
| 1,935 | R09 / R11 | 249.5 × 1 |
| 2,660 | R10 / R14 | 0.5 × 0.5 |
| 3,245 | R20 / R22 | 1 × 69 |
| 4,306 | R20 / R22 and R22 / R25 | 72 × 1 and 0.5 × 1 |

Every alert is a newly completed type on old coordinates. The physical difference set is empty. Inspection across all 40 found no nonblank OCR polygon inside a strip. One raw axis-aligned envelope on row 639 required checking the transformed polygon itself. Its nearest vertex was still 7.18 pixels above the strip. This does not certify every pixel as blank. We retained the field labels. The actual loader excluded all 40 intersecting pairs from the disjointness loss in each publication. The independent coverage calculation likewise excludes overlapping pairs from its disjoint pair count. The raw alarm remains visible in the archive alongside this separate resolution. There were no other new hard conflicts.

Other diagnostics describe partial supervision. There are 466 positive freight page observations without a separately typed local fine grid, 207 positive tracks without a corresponding named heading in the supplied set, 25 originally supported repeated instances and ten unchanged cargo start-versus-box comparisons outside a named region. The independent checker compares every start to every like-named region, which does not establish a unique owner. A measured heading can remain informative even where the full named cell is masked. These rows cannot establish a full inventory, the only placement of a table, or reliable training truth for joint table-to-box matching.

## How this reaches Flow

[The contract](../scripts/r38_v2/contract.py) exposes 2,349 conditional, 145 localized, 29 allocation and six type-only pages. [The training-side reader](../scripts/r38_v2/reader.py) and [the Flow loader](../src/document_ocr/synthesis/flow_v7/dataset.py) preserve the masks, explicit lane choice and single-observation weight. A page may carry both a checked cover control and a restricted cover context for a subset of cells. One cannot confer the other. New coordinates do not generate missing border or style values.

The original study did not use the local kind as a model input. The first three configurations continue to isolate that behavior. [Experiment 4](../configs/training/flow_v7/exp4_full_group_balanced_v2_kinds.yaml) matches [experiment 3](../configs/training/flow_v7/exp3_full_group_balanced_v2.yaml) except for its name and `use_region_kind_cond`. It supplies the observed local kinds, including the structural freight distinctions. Start new runs for the new data and the expanded kind vocabulary. The [schema](../src/document_ocr/synthesis/flow_v7/schema.py) and [model](../src/document_ocr/synthesis/flow_v7/model.py) keep role-only parameter dimensions fixed and expose the extra kinds on the enabled path. The model still learns placement given requests. Neither configuration teaches it the complete list of requests.

[The blueprint sampler](../src/document_ocr/synthesis/flow_v7/blueprint.py) keeps each occurrence paired with its kind through sampling, editing, capping, shuffling and padding. It samples empirical role patterns from training groups with explicit synthetic interventions. An intervention is a request for a generated form. It cannot change a training mask or estimate a population prior. [The control test](../src/document_ocr/synthesis/flow_v7/evaluate.py) withholds an explicit local grid kind during a freight control switch so the condition being tested has to carry the information. [The rendering bridge](../src/document_ocr/synthesis/flow_v7/render_bridge.py) distinguishes a prompt, choices and a price grid. A payment panel can coexist with a grid elsewhere. An unsupported or unassigned track does not turn it into a grid. A positive synthetic request can select a unique eligible charges region. An explicitly contrary grid and global request is an error.

A fixed-noise, untrained intervention produced one result for five kind inputs with kind conditioning disabled and five distinct results with it enabled. This establishes that the input can affect the computation. On 16 observed list dimensions and three fictitious shipments, all 48 layout checks ran, 42 fit and six on two small forms explicitly reported insufficient capacity. Fifteen lists used the payable role, which the first rendering attempt missed. The completed path handles both roles. This checks the diagnostic rendering bridge. The six capacity failures still need space or content changes at synthesis time.

### What the actual configurations read

The loader reads 2,522 pages of 1,740 bills from 1,578 shipment groups and 336 isolation groups, up from 2,493 pages of 1,720 bills. Six type-only pages and one other page with no complete rectangle do not participate in the default placement workload. The distinction between bills with any fields, bills with a box, and bills with both types and a box explains the different denominators.

| Configuration and partition | Pages | Bills | Shipment groups | Isolation groups | Complete boxes | Both types and box |
|---|---:|---:|---:|---:|---:|---:|
| Experiments 1 and 2, development training | 446 | 378 | 296 | 207 | 6,405 | 5,874 |
| Experiments 3 and 4, combined training | 2,395 | 1,641 | 1,481 | 284 | 32,985 | 30,260 |
| Identical held-out development pages in all four | 127 | 99 | 97 | 52 | 1,774 | 1,564 |

The combined training set contains 1,949 known-form pages. It has no shipment or isolation group shared with its development holdout. The internal validation pages are a partition of the generator development lane. They are separate from protected extractor evaluations. Known-form pages do not justify claims about novel designs. In all four actual YAML configurations we checked the full ordered holdout and verified the group digest `6cb7158a1548eb7e`. All five sampling pools were populated. With 250 synthetic requests per pool per configuration, there were zero cases where an explicit negative freight control carried an explicit grid. This exercise covers the sampler, not the physical validity of generated geometry.

**Comparison hazard.** No source split or group identifier changed. The split algorithm stratifies development groups by whether a cover has at least 15 positioned roles, and considers the sizes of loaded groups. The added observations changed eligibility and the deterministic permutations at the same seed. The previous fold had 103 sheets in 51 groups, digest `51028b7fbbfdb59a`. Only 13 of those groups are in the new 52. Thirty-eight previously training groups are now in validation, and 38 previously held-out groups are now in training. Do not warm-start on weights that saw the new holdout. Do not claim a before-and-after gain by comparing aggregate losses on those two folds. The private archive retains both manifests. For an old-versus-new training comparison, fix an identical holdout in both fits, remove every such group from both training sets and score the shared questions. For the new experiment 3 versus 4 comparison the holdout already matches exactly.

## What the extra data changed on fixed questions

These probes hold the query set constant and change only the fitting evidence. Each query excludes its entire isolation group. No group crosses lanes, and each shipment stays within a single group. On a cover, hide every occurrence of one originally observed role. Rank the missing positive using summed empirical co-occurrence rates given each remaining role, sharing credit for ties at rank five. There is no negative label for an unobserved role. For placement, take coordinate-wise medians on other groups with the same role and kind. Pool the four freight kinds for this first comparison so the held query never reveals a new classification. Use only old queries with external support. For routes, compare normalized center displacements between consecutive requested stops. The final column first averages within a cover and then gives each group equal weight.

| Question | Lane | Queries | Observation average, original → refined | Equal-group average, original → refined |
|---|---|---:|---:|---:|
| Top-five retrieval, higher is better | Development | 7,077 | 67.557% → 67.938% | 63.848% → 63.742% |
| Top-five retrieval | Known form | 20,558 | 53.421% → 53.937% | 57.433% → 57.467% |
| Rectangle error, lower is better | Development | 6,631 | 10.097% → 10.120% | 9.058% → 9.064% |
| Rectangle error | Known form | 18,910 | 10.579% → 10.583% | 10.240% → 10.280% |
| Two-port offset error | Development | 264 | 11.314% → 10.779% | 10.817% → 9.585% |
| Two-port offset error | Known form | 593 | 19.704% → 19.719% | 19.391% → 19.729% |
| Two ports and delivery offset error | Development | 132 | 4.080% → 4.072% | 4.140% → 4.141% |
| Two ports and delivery offset error | Known form | 391 | 9.955% → 10.540% | 8.549% → 8.755% |

There is a specific reason to check concentration. One known-form group supplied 49/57 additional port pairs and 44/50 additional triples. Giving each donor group one median before taking the final median left known-form triple error unchanged at 8.506%. The development port-pair result changed from 8.253% to 8.284% on that alternative. These differences do not establish that the additional labels are wrong. They show how repeated designs influence a simple predictor.

Outside the pooled freight types the corresponding placement errors were almost flat, 9.967% → 9.965% and 10.524% → 10.523%. We separately held the **same refined donor examples** fixed and compared pooling with **supplying the specific freight kind** on supported original queries. We excluded unspecified cases and required another group with support. Development improved from 16.918% to 16.327% over 146 queries in 66 groups and known forms from 15.076% to 14.706% over 206 queries in 27 groups. Development grids account for most of the effect, 11.746% → 6.340% over 16 queries from 16 groups. Development panels barely changed. Four known-form lists from two groups worsened from 24.114% to 33.640%. There were zero comparable development lists. This tests placement when the correct subtype is supplied. It cannot establish that an independent model can infer that subtype.

**Interpretation.** The new evidence supports a controlled kind-conditioning experiment. The observed gains in coverage are real. Retrieval and placement remain mixed, especially after weighting designs equally. These are simple positive-only diagnostic comparisons. They measure neither the trained generator's performance nor the downstream extractor's F1.


## OpenRouter accounting and limits

All calls used `deepseek/deepseek-v4.1-flash-1214` through the approved OpenRouter route, with zero data retention required, collection denied, required parameters, structured answers, extra-high reasoning and a 65,536-token output allowance. The request builders enforce the project selection and provider routing. The payment ledger checks model, case binding, response status, finish state, cost and unresolved reservations. No raw image, OCR content or response text belongs in this report or in the learning labels.

| Work | Billed requests including retries | USD |
|---|---:|---:|
| Named-cell recovery and allocation | 0 | 0 |
| Focused fields, two views | 600 | 1.731494715 |
| Freight local structure | 875 | 0.025593961 |
| Two whole-page controls plus three retries | 4,701 | 1.057314574 |
| Additional short price-header challenge | 49 | 0.002294422 |
| Heading pilots, focused reads and one retry | 480 | 0.109371197 |
| Cargo partition and ownership | 772 | 0.523991408 |
| **Current package** | **7,477** | **3.450060277** |

The earlier pilot cost $0.459783238 and is separate. The observed balance before these refinements, $5.460680139, plus the $10 top-up minus the current charge gives $12.010620106 at reconciliation. No pending or unconfirmed call remains. An earlier spending guard stopped one batch when concurrent reservations were counted. The remaining cases were reconciled using both ledgers before resuming. Three incomplete whole-page calls and one band response lacking the required reasoning receipt have distinct retry records. Those charges are included. The two incomplete item lists described above are a different problem. A valid API envelope can still contain an incomplete enumeration.

These were AI assessments, including the visual cross-checks. Different views, separate reviews, frozen controls, source measurements and adversarial examples constrain errors, but correlated mistakes remain possible. The cases were intentionally selected. Agreement percentages cannot be read as unbiased gold accuracy on the unresolved population. Neither the price nor the ledger establishes model utility.

## Build, test and measurement record

The original V2 is preserved separately under the old digest and in a read-only private checkpoint. Stage construction and verification used the complete upstream evidence. Before publication the two summaries and all shards, the six review inputs, the code digests and the five old pins were checked. The file system did not support directory exchange. With training idle we used same-parent renames with rollback protection, kept the original intact, replaced the schema default and four YAML pins, then ran full verification directly on the live path. No inference runs are required to replay the release.

* The staged build with 18 workers took 29.43 seconds, peak 414,588 KiB. A separate 16-worker verification took 29.54 seconds. Direct live verification with 20 workers took 25.73 seconds and peaked at 405,480 KiB. Each returned the same digest.
* The independent on-disk comparison took 20.91 seconds with 76,420 KiB peak. The six alerts described above remain reported. The actual loader reproduced the same intersection set and checked each pair against the loss mask.
* The final R38 suite passed **7,199 tests and 43 subtests** in 82.34 seconds on a Linux scratch copy of the source and tests, with 571,192 KiB peak. A first scratch run with source symlinks had root-path validation failures. The copy used for the reported run put the files inside the test root. A concurrent live run started during pricing edits collected three fewer tests and had seven failures for missing pricing inspection. The final **468 V2 tests** passed in place in 10.61 seconds, including the price-proof fixtures. The 468 are part of the 7,199. **66 Flow tests** passed separately in the workspace in 13.99 seconds. They include short CPU fitting, gradient, checkpoint, intervention, mask, rendering and loader tests. Ruff passed for the V2 and Flow V7 modules and tests.
* For the original release, the profiled single-reader audit took 9.41 seconds, including 1.91 seconds in line reads. The updated writer shares immutable indices and panels before forking. The ordered shard audit keeps a bounded queue of independent checks and uses buffered reads. Repeated old and new **training reads** on this host had three-run medians of 1.758 → 0.973 seconds for the field reader and 1.969 → 1.147 seconds for the Flow loader. Whole-process peak was 762,840 → 765,132 KiB, including the ML runtime. These are warm filesystem measurements and do not predict GPU iteration throughput.
* The expanded **offline evidence replay** has a cost. At the same 20 workers the old publication took 23.71 seconds, peak 371,760 KiB. The expanded publication took 27.35 seconds, peak 424,560 KiB in the paired run. Separate 12, 20, 24 and 28 worker runs took 29.33, 26.27, 25.55 and 25.56 seconds. A six-worker original run had taken 30.49 seconds. The 24-worker replay peaked at 403,244 KiB. The equal-worker run added 3.64 seconds and 52,800 KiB of peak memory for the extra independent proofs. Reusing the earlier verifier would leave the new evidence unchecked. This is a one-time publication cost outside the training path. Worker measurements use the time utility's peak resident set, not a sum over processes. WSL file access and concurrent activity affect the timings.
* The rendering probe on a mixed set took 17.936 → 17.902 microseconds per case at 3,304 bytes of measured allocation peak. The list-specific path took 12.764 → 15.630 microseconds and 3,040 → 2,771 bytes. It now preserves all four payment directions and reports overflow instead of silently showing one direction. These small probes exclude the page renderer and OCR.

## Reproduction and safeguards

From the repository root in this WSL environment, the following verifies the active release without submitting any document or training a model.

```bash
PY="$PWD/environments/paddle-ocr/.venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/src:/home/davidn/.local/share/venvs/documentparsing-synth/lib/python3.12/site-packages"
"$PY" -m scripts.r38_v2.release verify --workers 24
export PYTHONPATH="$PYTHONPATH:/home/davidn/.local/share/venvs/documentparsing-train/lib/python3.12/site-packages"
"$PY" -m pytest -q -o 'python_files=test_r38_v2*.py' tests
"$PY" -m pytest -q tests/test_flow_v7*.py
```

The WSL host exposes 32 CPUs to the release. On a smaller machine choose a positive worker count within its CPU affinity. The [training entry point](../scripts/train_flow_v7.py) takes one of the four [pinned configurations](../configs/training/flow_v7/). Only the field reader and the model-side loader can interpret the experiment permissions. `field_supervision_approved=true` applies to observed targets. General `training_approved`, unmasked training, inventory, joint conditioning, packet inheritance, Clerk, text reuse and transfer remain false. A mask of false means unknown. Every released record retains loss weight one. Group balancing affects which examples are drawn. A missing slot is never an empty slot.

The local read-only checkpoint is `~/.local/share/documentparsing/checkpoints/r38-12823-v2-4381b27be98e/`. It contains the learning files, proof inputs, source and test snapshots, both group manifests, per-case audit workpapers, read-only payment records, raw diagnostic flags, the corresponding investigation and replay instructions. Compare it with `r38-12823-v2-cad250b827cf/` and `r38-12823-pilots-20261224/` in the same private directory. Use the original corpus and pinned receipts for full source replay. The evidence archive is sensitive. None of the private data belongs in Git or a training upload by default.

## What this release can and cannot settle

1. **Test placement and controls on the new common holdout.** Use experiments 1 and 2 for the development-only geometry and fuller objectives, then 3 and 4 for the same combined data with and without observed local kinds. Score the same supplied requests and random draws. Report group-balanced geometry, writable area, rule crossings, first-draw failures, repaired outputs and condition changes. Explicitly separate monetary grids, lists and panels.
2. **Do not learn missing inventories as blanks.** The previous full inventory pilot matched only 3/80 complete covers across readers. A request to find every field is weak evidence of absence. We did not reissue the 275 held covers, change transport eligibility, clear protected exposure, raise the seven-slot cap, infer terminal columns or recycle uncertain real text. The eight possible historical re-extractions in the pilot would require separate source and packet review. A new cap alone would certify zero additional complete tracks under the current proof. A whole-form inventory model would need separate evidence of completeness and instance counts.
3. **Judge transfer on actual model inputs.** Preserve paired examples through physical fit, rendering, OCR and the tokenizer. Compare form variety and coverage after controlling for group repetition and content. Use the real extractor validation set only for a matched extractor comparison. Report common-schema F1 separately from new fields and distinguish Egyptian evaluation from the intended UAE use. No finding here establishes an improvement over R34v2.
