# R38 blank-form supervision | Costed reprocessing pilots

> **Pilot record.** The [completed V2 reprocessing report](r38-flow-v7-v2-targeted-reprocessing-2026-12-24.md) gives the measured final yields, costs and current digest. The original pilot used the earlier publication, now at `ml-release-12823-v2-before-cad250b827cf`.

24 December 2026 · Frozen V2 · 466 OpenRouter requests across 289 distinct covers · $0.459783238 charged

## Decision for the training run

The best-supported recovery is to **recheck 127 already located fields against the existing evidence**. This costs $0 more on OpenRouter. The clearest payoff is an additional 58 covers with both ports located, including 53 that would gain the complete loading, discharge and delivery combination. They are mostly familiar designs. A wider paid pass buys relatively cheap opinions about individual discrepancies. A whole-page reread is poor evidence that the generator has learned everything that belongs on the form.

I would keep the supplied-role placement test as the first model experiment. The strongest immediate improvement for the experiment is to count the verified parts of a form independently. When a cover has both ports and an uncertain footer, it can teach port placement. It cannot teach that the footer should be absent. Preserve the existing supervised masks, split protections, ownership checks and the distinction between an approximate allocated rectangle and a measured wall.

**The release has not changed.** The [V2 release report](r38-flow-v7-refinement-v2-release-2026-12-24.md) and [design study](r38-flow-v7-refinement-design-and-evidence-2026-12-24.md) remain the baseline. Of 1,924 eligible bill starts, 1,746 bills contribute something, including 1,649 front pages and 2,529 primary sheets in total. V2 has 31,171 examples with a role, structural kind and all four coordinates. They come from 1,709 bills. No pilot judgment grants training permission. The experiment produced a private list of candidates, costs, evidence and counterexamples. No generator or extractor was trained.

| Use of effort | What the pilot actually establishes | More OpenRouter cost |
|---|---|---:|
| Re-evaluate the scope of unrelated compound objections | 127 candidate type pairs on 97 already positioned covers. Two blind visual checks reproduced all 127 single-field role decisions | $0 |
| Replay isolated placement on pages supplying types alone | 66 candidate allocations on 29 covers, including 20 additional bills with some positioned evidence if accepted | $0 |
| Separate a charges prompt from a monetary grid | Of 72 unresolved charges regions labelled as a freight table, 54 visibly consist of one undivided panel. Local evidence can screen these | $0 for the screened population |
| Separate numbered heading prefixes from column meanings | All 45 exceptional tables and 12 controls already compared. The image resolved heading membership in this panel. Starts and ownership remain separate | $0 to use these comparisons |
| Ask focused questions with controls on the remaining eligible subset | A first pass on 330 fields across 205 covers costs about $0.224. At the observed rates about 162 would be worth adjudicating if the same independent visual review were available | ~$0.224 for one paid pass |
| Read every eligible cover again | Detailed and compact readers gave exactly the same inventory on only 3 of 80, including just two where both claimed completeness | ~$5.35 detailed or ~$3.55 compact from scratch |

The rows answer different questions and overlap. Do not add them up as new training documents. The estimate of 162 is a workload scenario. It does not measure the number of labels that will pass certification. The paid pass alone does not deliver those 162.

## 1. What was tested and what was protected

- Rebuilt the selection against the frozen `ml-release-12823-v2/summary.json` with SHA-256 `cad250b827cf9fa080d27557c9f747a76cb8420c0fe2ed079473a426185e31db`. Rechecked the source page, split, annotation authority, physical image digest and the first logical page for each request. Only annotation-eligible bill covers in the development or known-form lane from train or expansion were used. The existing evaluation and prior-reader restrictions remain in force. Known-form challenge results measure familiar designs.
- Used `deepseek/deepseek-v4.1-flash-1214` through the repository's price-sorted OpenRouter route with ZDR required, data collection denied, provider parameters required, the existing provider exclusion, strict structured output, xhigh reasoning and the 65,536 token allowance. Inputs varied by experiment. Original shipment data may be visible inside these images and OCR. No target answer was provided to the reader. Reusable text did not receive any new clearance.
- Kept a separate ledger with every binding marked ineligible for training. The old 12,823-call evidence remains intact. Rebuilt and hashed all 466 request bodies offline, checked every panel binding, confirmed 289 unique page identities, verified SQLite integrity and the original accounting, and validated the 465 usable responses against their schemas. No invalid returned box extents or nonexistent native anchor IDs were found. Some real anchors were cited outside the region or used twice. These are semantic problems.
- One freight crop lacked the required reasoning accounting. It stays charged and excluded. An attempted overlap between compact job batches stopped at the local duplicate reservation check before a repeat submission. All expected task and case pairs are present exactly once. No pending reservations remain in the pilot.
- The independent visual readers here were AI reviewers working blind to proposed answers. Agreement with them, the existing labels or another prompt of the same model measures consistency. They may share biases. None of these panels is a human-certified benchmark. Cases used to diagnose an error should stay outside the independent test for a new rule.

### Actual spending and speed

[Aggregate cost and latency CSV](r38-flow-v7-reprocessing-pilot-costs-2026-12-24.csv) includes per-request percentiles, maximums and tokens. Times below are individual request intervals at the observed concurrency. They exclude local rendering, QA and human work.

| Task | Requests | Usable responses | Total USD | Mean USD per request | Median seconds | p90 seconds |
|---|---:|---:|---:|---:|---:|---:|
| Detailed full-page inventory | 80 | 80 | 0.219047012 | 0.002738 | 104.24 | 146.03 |
| Compact image-only inventory | 80 | 80 | 0.153472078 | 0.001918 | 86.58 | 124.88 |
| Additional difficult covers | 6 | 6 | 0.013694508 | 0.002282 | 92.25 | 112.07 |
| Local field questions with controls | 73 | 73 | 0.047422582 | 0.000650 | 20.52 | 57.78 |
| Table OCR plus image crop | 57 | 57 | 0.005278620 | 0.000093 | 2.34 | 5.02 |
| Same table OCR without crop | 57 | 57 | 0.016760004 | 0.000294 | 8.95 | 19.72 |
| Freight structure crops | 113 | 112 | 0.004108434 | 0.000036 | 1.01 | 2.00 |

The ledger total matches the credit decrease from $5.920463377 to $5.460680139. Total usage was 847,251 prompt and 4,096,349 completion tokens. Existing R38 accounting already includes $58.049329707 charged or conservatively reserved. Including these pilots gives $58.509112945 against the existing $63 ceiling. **Subtract the separate pilot spend when scheduling future work.** Effective headroom at the end of the pilot was $4.490887055, before the $0.196608 worst-case reservation for each in-flight request. Existing uncertain charges remain reserved. Provider prices, balances and routing can change.

## 2. What can be recovered locally

### 2.1 A compound object elsewhere on the page

The old attribute inventory could object to a compound panel somewhere on a page. That objection could block a well-separated field even when the field's own geometry and two readings were consistent. The question is whether the disputed grouping actually touches the proposed label.

From 233 cases, 229 involved the compound objection and four failed the inventory check for other reasons. The local replay required the original independent enclosure, matching primary assignment, role and kind evidence and an identifiable printed prompt with distinct entered material. It checked the native line citations, prior objections, other possible owners, overlap, repeated roles and possible table participation. A conflicting or shared piece of evidence still blocks that field. The independent enclosure must survive with the unrelated compound isolated. This is a much smaller change than removing the inventory check.

- 127 passed on 97 covers from 29 isolation groups. The same check reproduced 181 of 181 comparable existing controls, which is an internal consistency test.
- Two blind visual readings on every candidate agreed with the single-field interpretation and role on 127/127 each. The 32 eligible unflagged cases tested with the focused paid reader matched both role and kind on 32/32. The 32 are a subset of the 127. The separate visual readings across all 127 establish less about structural kind than about role.
- Development contributes 34 and known forms 93. One group contributes 79. There are 45 loading ports, 30 discharge ports, 15 delivery places, 11 B/L references, 10 booking references, six receipt places, four shippers, three notify parties, two final destinations and one consignee.
- Counting only fully positioned fields before and after the hypothetical addition gives 58 new covers with both ports, 53 with both ports and the delivery place, five with shipper and consignee, and one with shipper, consignee and cargo canvas. These are changes in co-observation and the sets overlap. They do not prove complete inventories.
- If recertified, the count moves from 31,171 to 31,298. In a release, attach a field-level dependency record and rerun the source, split, negative-control and mask checks. Do not let a local type decision authorize page completion, textual reuse or a table.

### 2.2 Allocation where a page currently supplies types alone

For 80 candidate fields on 35 covers, replay the physical isolation and snap operations with the other disputed observations removed, checking stability in both frames and preserving historical objections. Of these, 66 on 29 covers in 16 groups pass the isolation comparison, including 37 in development. On 1,021 previously accepted comparable controls, 822 pass the new comparison without changing the existing rectangle. The others demonstrate that the comparison is selective.

Only four of the 66 have four visible measured sides. Twelve have three, 34 have two, nine have one and seven have none. A stable allocation can teach approximate area and position. Its open edges cannot be used to manufacture a stroke or a precise physical-wall target. Keep the allocation flag visible to the training reader and evaluate it separately from measured sides. If the experiment requires four measured sides, only the four qualify on that criterion.

The 66 are disjoint from the 127. Counting both as allocations would give 31,364 positioned examples, a 0.62% increase, and 1,729 bills with positioned supervision. The 20 newly positioned bills already contributed other evidence. **No new bill start is created.**

### 2.3 Existing observations are also useful without relabelling

There are 1,276 fully located role-only and 742 fully located kind-only examples across the primary sheets, including 793 and 519 on covers respectively. Use each known component in an independently masked loss if the network supports it. The model must distinguish an unknown counterpart from a supplied condition. The 2,018 are partial observations and overlap with other audits. Of the 793 role-only fields on covers, 731 have roles seen with multiple kinds on cover pages within the corresponding lane and split. A role-to-kind lookup is unsafe.

Matching repeated designs is useful for ranking candidates. In a test excluding the same shipment, using unanimous matching headings and locations within the same isolation, lane and split still produced 20 type disagreements in 4,893 predictions plus 109 ambiguous cases. Even fixing three coordinates, 1,091 of 13,924 fourth sides differed and 469 changed by more than 0.003 of a page dimension. Check the actual target image and local rules before borrowing anything.

## 3. Focused questions on difficult fields

The remaining pool includes 2,414 positioned fields on 941 covers missing one or both type components. Their primary review reasons break down as follows.

| Review reason | Fields | Covers before exclusions | Groups |
|---|---:|---:|---:|
| Structural kind | 526 | 325 | 100 |
| Semantic role | 149 | 131 | 45 |
| Membership or repeated instance | 599 | 323 | 94 |
| Recheck a geometry-only field and its type | 737 | 422 | 111 |
| Assignment and whole panel | 159 | 128 | 47 |
| Fixed title and local dependencies | 151 | 85 | 38 |
| Historical objections | 77 | 33 | 10 |

The first two categories combine to 675 fields on 377 covers in 113 groups. Different fields on one page can appear in different categories. The 127 local candidates are already inside this wider audit.

### Test design

The model saw a crop with neighboring context and the exact target rectangle within it. It classified a single unit, a compound, a fragment, a non-form object or an unclear unit. It also supplied the printed role, physical kind and basis for the reading. The prompt required the reader to imagine the variable shipment entries erased. It prohibited identification solely from the value in a box. Controls were drawn from positioned V2 fields on the same page, preferring similar kind and dimensions. They were mixed in without revealing the answer or which crop was the control.

The 73 calls covered 160 crops. There were 32 unflagged local candidates on 25 covers and one difficult candidate on each of 48 other covers, with 80 known controls. For the difficult cases the selection favored new isolation groups and development examples and excluded prior objections. Each of four strata had 12 cases. This deliberately covers different failures and cannot measure natural prevalence.

The local set reproduced 32/32 role and kind pairs. On the 80 controls the paid model reproduced 70 roles, 68 kinds and **64 exact pairs**. Only 63 of the 80 supplied the correct pair as a single unit on a caption or drawing basis. A perfect result on highly selected easy cases would overstate general reliability.

Two separate blind visual readings agreed on the complete pair and a single unit in 26 of 48 difficult cases. The paid reader matched 25 of those 26. The uncertainty is concentrated in the remaining 22. Discarding all but the easy agreements before calculating accuracy would hide that cost.

### Applying two levels of selection

For a review lead, both visual readers must see one unit and independently support every missing label. The paid answer has to match, cite caption or drawing evidence, preserve each known component, and have no contrary visual judgment for the retained component. For the sensitivity check I additionally required every same-request control to match both existing components and to be a single field supported by a caption or drawing. This last test was added after the initial results. A failed neighboring control is a diagnostic warning and deserves investigation. It does not prove that the target itself is wrong.

| Question | Tested | Review leads | After extra control | Remaining eligible fields with a control |
|---|---:|---:|---:|---:|
| Structural kind | 12 | 6 | 4 | 140 |
| Role | 12 | 5 | 4 | 35 |
| Geometry-only field and type | 12 | 9 | 8 | 155 |
| Membership or repeated instance | 12 | 4 | 3 | 189 |
| Total | 48 | 24 | 19 | 519 |

The extra control would also have flagged nine of the 32 straightforward local candidates. They had matching independent evidence. This illustrates why an error in one field should trigger review of that reader's reliability without automatically destroying an unrelated field's support.

### Budget for the next pass

Reapplying the selection to the remaining records excludes pilot fields, the local recovery set, prior-reader and benchmark flags and historical objections. Every selected target has an available same-page control. These are nested options. Each price assumes one fresh paid question plus a control per target, with no discount for batching multiple targets on a single page.

| Cumulative scope | Fields / covers / groups | Mean cost | Resampled 95% cost range | Measured tokens at route price ceiling | Review leads if pilot rates persisted |
|---|---|---:|---:|---:|---:|
| Role and kind | 175 / 114 / 69 | $0.111 | $0.075–0.153 | $0.328 | ~58 |
| Add geometry-only type checks | 330 / 205 / 116 | $0.224 | $0.142–0.339 | $0.567 | ~162 |
| Add membership disputes | 519 / 241 / 133 | $0.375 | $0.276–0.497 | $0.981 | ~209 |

I would pick the middle option if placement or route coverage needs more examples. It has a better observed return than broadening to membership disputes. It includes 116 development fields and 214 known-form fields. The 519-field option would add a harder task with greater dependence on surrounding panels. A second paid read at equal cost would bring these three options to approximately $0.22, $0.45 and $0.75 respectively, before retries. Another answer from the same model can share the original error. The estimates exclude human or independent visual review, engineering and certificate regeneration. The $0.375 full focused option plus the $0.4598 already spent would be about $0.835 in total for one such extension.

For comparison, ignoring review flags and applying the observed rates to all 675 initial kind or role cases would give about $0.427 from scratch. This is a cost illustration only. The smaller screened population is the appropriate immediate queue.

I computed each cost as the sum of remaining eligible cases in a stratum times the mean of its 12 control-paired calls. For the ranges I resampled the 12 costs within each stratum with replacement 5,000 times using seed 20261224. For the high-price scenario I held observed tokens fixed and applied $0.15 per million prompt and $0.30 per million completion tokens. Those figures are **not spend guarantees**. Token volume, long-tail failures, concurrency and provider mix can change. Lead counts multiply each stratum by its own small observed fraction. With only 12 tests in each, a few judgments change the projections substantially. Actual certified lift may be much smaller.

## 4. Can one inexpensive page reader establish what belongs on a form?

### Main panel

From the unflagged development pool of 255 covers, I sampled 32 of 54 held covers, 24 of 96 partial covers with fewer than 15 positioned type pairs and 24 of 105 richer covers. The salted selection used 80 distinct isolation groups. The threshold stratifies cost and completeness for this pilot. It is not a new quality gate. This panel intentionally emphasizes difficult examples and gives no independent estimate for repeated shipments on an identical design. The table experiment below explicitly includes repeated designs. Neither panel establishes performance by scanner or by unseen carrier.

Each cover received two independent requests. The detailed one used the image and native OCR, requesting units, types, approximate rectangles and a printed anchor when available. The compact one received the image alone and returned a list of roles with repeated occurrences and a completeness decision. Their difference includes input modality, output grammar and question wording. It cannot isolate the effect of OCR alone. The table comparison does hold OCR constant.

| Result on the same 80 | Detailed | Compact |
|---|---:|---:|
| Self-reported complete | 67 | 76 |
| Objects proposed | 2,322 | 2,359 |
| Unknown role occurrences (affected pages) | 55 (35) | 18 (16) |
| Issued role occurrences found, preserving multiplicity | 688 / 711 | 686 / 711 |
| Covers preserving every issued role among 48 with issued roles | 31 | 27 |
| Mean cost per cover | $0.002738 | $0.001918 |

The two readers shared 2,169 occurrences by class and multiplicity. They returned the same number of items on 19 covers and the same complete list up to ordering on **three**. Both claimed completion on 63 covers. Only two of these 63 had identical inventories. None of the three inventories matching across prompts also met the detailed geometric and certainty screen below. Unissued V2 roles are unknown. Extra proposals cannot be called false positives just because a V2 mask is off.

### Independent common-field check

Two blind visual reviewers counted ten high-value functions on 28 covers. The first 12 were supplemented with 16 more following initial inspection. The functions were shipper, consignee, notification including additional notify, loading port, discharge port, delivery place, cargo heading, cargo body, monetary freight grid and delivery agent. The reviewers agreed and supplied a count on 274 of 280 role-page questions. Six ambiguous questions were withheld. This exercise cannot validate the rare printed panels and repeat counts outside those ten functions.

| Reader | Correct counts on agreed questions | Covers correct on all agreed questions |
|---|---:|---:|
| Historical raw proposal | 260 / 274 | 16 / 28 |
| Compact | 268 / 274 | 22 / 28 |
| Detailed | 269 / 274 | 24 / 28 |

The detailed errors were four excess freight grids and one excess delivery agent. All six compact errors involved freight. Both readers reproduced the agreed counts for loading and discharge on all 28 pages. These are useful focused questions. The difference between the two new readers is small. This is a selected diagnostic with correlated fields, no evidence of a general accuracy difference of one question.

### Physical validation and attribution

- Of the 67 supposedly complete detailed inventories, 57 contained at least one pair of positively overlapping rectangles. Excluding margin sidebars and requiring more than 5% of the smaller rectangle still left 51. A substantial overlap or an OCR coverage issue surviving the rounding check occurred in 57 of the 67. A nested stamp, artwork or inset may be real. The current disjoint representation cannot consume such a layer as a normal peer.
- Of 8,678 nonblank native OCR polygon centers, 128 belonged to no rectangle and 90 to multiple rectangles. Allowing every rectangle its most favorable half-unit rounding on each 0–1000 axis left 124 uncovered and 77 multiply covered. The unit test expands boxes for missing centers and shrinks them for multiply owned centers. An OCR artifact can also trigger a mismatch.
- 52 of 67 complete answers had an unknown role, unknown kind or an uncertain item. Across all answers, 13 cited anchors were repeated or outside the proposed unit. A valid line number alone does not establish ownership.
- Only I005, I011 and I069 passed the preliminary check for self-completion, no unknowns, no invalid extents or conflicting supplied anchors and no positive overlap. I005 still missed a center and the compact reading added a static box. I011 preserved all 21 issued roles, yet the compact reader added a legal paragraph and an unknown. On the held I069 the compact reader added a carrier receipt. None was promoted.
- Matching identical nonempty native-center sets with exclusive new ownership found 1,933 matches for 2,295 earlier occupied regions. On the 660 fully positioned and typed reference regions with owned evidence, 623 matched physically by this criterion. Of those, 612 matched the role and 600 the exact pair. Median rectangle IoU was 0.8249 with quartiles 0.7336 and 0.9002. Agreement on contents leaves meaningful uncertainty at the physical boundaries.
- Of 66 located regions lacking the full pair in that comparison, 35 across 19 pages had the same initial pair, matching native footprint and a unique anchor among the earlier printed lines. Six overlap the 127 stronger local candidates. A match with the initial reading does not close an earlier objection.

### More difficult held pages

A separate targeted panel of 12 residual covers comprised nine development and three known forms. Six overlapped the main panel and used the same saved answers. Six new calls cost $0.013694508. These are deliberately selected stress cases.

There were 382 new and 392 historical units. Exact occupied-center sets matched 307. Of 263 on which both prior readers agreed, the third reproduced 253 pairs, changed four and abstained on six. All 22 selected local controls matched. In contrast, only 38 of 58 prior disputed types matched the same footprint. Among those, the third reader agreed with the first alone on 15, with the second alone on 11, with neither on two and abstained on ten. Three of seven flagged fragment pairs were rejoined exactly. None of three omission cases was recovered with the exact nonempty footprint.

All nine pages called complete had a substantial overlap or a persistent coverage issue. The examples include an inset inside a shipper panel, a rotated margin beside a caption, and a paragraph simultaneously serving receipt and legal functions. A third opinion about the category cannot decide how a flat representation should model these. For a disputed inset, ask about child and parent ownership and isolate the local footprint. For a rotated margin, compare oriented line polygons and the side strip. For multifunction text, preserve a common print area and mask the unresolved secondary use. These are treatments to test on marked cases before changing the contract.

### Full-population cost and why it is a poor use of the balance

The 1,924 covers include 275 held, 597 partial and 1,052 richer under the same grouping. To estimate a comparable single read, multiply each pilot stratum mean by its full count. The within-stratum resampling uses 5,000 draws and seed 20261224. Extrapolating from unflagged development to familiar designs introduces extra uncertainty outside these ranges.

| Scope | Detailed, USD | Compact, USD |
|---|---:|---:|
| 275 held covers from scratch | 0.758 | 0.565 |
| 597 partial covers | 1.501 | 1.130 |
| 1,052 richer covers | 3.091 | 1.853 |
| All covers from scratch | 5.350 | 3.548 |
| Indicative 95% resampling range | 4.755–6.162 | 3.251–3.889 |
| Same token demand priced at route ceiling | 14.973 | 10.632 |
| Subtracting the main 80 only | 5.131 | 3.395 |

The last row conservatively gives no credit for the extra six difficult reads. Reading both versions on every cover would cost about $8.90 from scratch at pilot means. The earlier $35.39 estimate described a different three-step workflow with full extraction and two reviews. This compact experiment cannot replace its ownership, table, side or independent attribute evidence. Even the detailed estimate alone exceeds the remaining internal allowance. I would decline a blanket reread on the observed quality and cost.

## 5. Table headings and monetary structure

### 5.1 Eight or more columns

The pilot covered all 38 eight-heading freight cases, six eight-heading equipment cases, one nine-heading equipment case and 12 narrower comparisons, from 17 isolation groups in the full panel. Each received the same OCR lines with IDs and positions, once with the relevant image band and once without it. The comparison required authorized unique line IDs, one unambiguous table and ordered membership. It checked the raw groups and then separated a separately recognized numeric section prefix from the lexical heading. It retained the prefix for the physical tests.

| Test | OCR with image | Same OCR alone |
|---|---:|---:|
| Exact raw grouping | 28 / 57 | 24 / 57 |
| Same ordered lexical headings after prefix separation | 57 / 57 | 37 / 57 |
| Matching lexical groups | 433 / 433 | 413 / 433 |
| Freight wide cases after separation | 38 / 38 | 18 / 38 |
| Equipment wide cases | 7 / 7 | 7 / 7 |
| Narrow comparisons | 12 / 12 | 12 / 12 |
| Cost for the 45 exceptional cases | $0.004016 | $0.014834 |
| Cost including controls | $0.005279 | $0.016760 |

All readers claimed completion. The OCR-only version missed the last group in 19 cases and the first in one. The image version used 37,556 completion tokens compared with 154,852 for OCR alone. It was both faster and cheaper. Even restricting to 26 freight pairs with the same provider, the result was 26 against 14. This is measured agreement with the prior heading reference. It is not proof of unseen form coverage. One isolation group contributes 33 of the 45 wide examples and the freight designs share a convention.

The failure is partly in the representation. A separated numeric prefix on the same baseline can look like a broken stack to a grouping rule. Distinguish the printed marker, the words belonging to the heading and the physical column start. Simply deleting that marker can shift an apparent left edge by about 3.55% of page width at the median in the affected examples. Local geometry and native line groups can handle repeated patterns. Send an image and the line IDs only where the lexical grouping genuinely remains uncertain.

An independent physical comparison of the 38 wide freight bands found 28 disjoint-stack flags and five instances of unassigned header-row ink, with one overlap between those sets. Checking the actual boundary segments gave local start evidence on 221 of 266 internal positions, with support for 83 header segments and 221 body segments under the diagnostic checks. Only six bands had all the grouped heading ink inside the proposed header. Separately, six passed the grouping and unassigned-ink checks. Four of that second set also passed the anchor and body checks and none of those four had every start. The six with contained ink and the six passing grouping checks were disjoint. A parent band or ownership problem remains even when the words look right. Keep the candidate headings, verify the full band and starts independently and use separate masks for the header and body. Raising the column cap by itself is insufficient.

### 5.2 A freight prompt can occupy one undivided box

The overcounts on the common-field panel led to a second test on all 85 existing charges regions with both the freight track and the page control unresolved, plus 28 comparisons. In I003, I011 and I035 a prompt could be read as a full table. I044 illustrated an itemized payment checklist. In I011 and I035 the V2 kind was already `freight_table` while the page control and track were still unknown. A label for the local purpose of a panel should not determine its physical grid structure.

- Two blind image reviewers agreed on 103 of 113 crops, comprising 67 panels, 35 monetary grids and one list. Nine of the ten disagreements concerned payment columns without clear monetary use. One box was otherwise uncertain.
- Among the 72 unresolved charges regions labelled `freight_table`, 54 were undivided panels, 14 were grids, one was a list and three were unresolved between reviewers. All 13 whose kind was missing looked like undivided panels.
- The crop reader matched 99 of the 103 agreed subtypes, including 65 panels and 34 grids. The four others were a list read as a panel, a grid read as a list, one uncertain answer and the excluded response. The whole 113-call test cost $0.004108. The 85 unresolved cases accounted for $0.003004.
- A local test for two or more existing primary heading groups agreed with the binary monetary-grid decision on **103/103 agreed crops**. This rule was investigated after seeing the errors. Ten disputed crops are excluded. It needs a fresh test on other forms before automatic use. In particular a ruled list of payment options can have columns without being a freight rates grid.

For an experiment, keep three separate variables. The first is the purpose of the region, such as charges or payment terms. The second is the structure, such as an open panel, list, aligned columns or a ruled grid. The third is whether the evidence establishes a monetary table. A local negative only concerns the panel in view. Establish complete relevant page coverage before teaching that there is no freight table anywhere. Preserve already verified starts and avoid encoding an unknown track as unused.

## 6. Held documents and transport scope

Of 1,924 eligible covers, the original output classified 1,874 as ocean, including 1,637 contributing and 237 held. Another 46 were classified as other, including 12 contributing and 34 held. Four original reads failed. A local visual inspection of all 50 exceptions found a visible maritime leg on all 50, with vessel and both ports on 49 and acceptance and discharge evidence on one. The 46 included multimodal or combined transport wording. A visible sea leg and the legal or printed instrument type answer different questions. This observation does not establish that the associated pages belong together or that a disputed bill can train.

Of the 34 held in the other category, three had already cleared the maritime question but still had other blockers. Of the 31 with a transport objection, 23 had further issues and eight had only local scope and transport objections. Four of those eight, representing four shipment groups and two isolation groups, clear the selected first-read anchor checks. They lack the necessary subsequent cell and attribute reviews. These four and the four failed originals make a small recovery queue. The original failures consist of two freight contradictions, one incomplete read and one mixed span. Rechecking authority first, a conventional cell and attribute review for four plus a full extraction and both reviews for the other four would cost about **$0.113** using historical means of $0.00863, $0.00516 and $0.00460. This is a separate historical-rate estimate. These eight were not automatically released.

The 275 held covers span 116 isolation groups and include 178 bills with no issued page of any kind. Taking the first applicable exclusion for the held-page comparison yields four unusable reads, 11 exposure cases, 69 identity, transport, scope or packet alarms, 28 cropped or obscured sources, 38 page-role disagreements, 56 prior attempts or targeted reviews, two lacking valid cell adjudication, five with alternate geometry and 62 paired baselines. Only 23 of the 62 also clear both group flags. These reasons describe selection for this experiment. They do not disqualify every local observation on a page. An inventory call cannot reconstruct a cropped source, establish common identity or reverse an exposure restriction.

## 7. Expected effect on the trained model

I ran a small, deliberately simple counterfactual on the actual V2 fields. I added the 127 candidate pairs only to the fitting side and kept exactly the same evaluation questions. Each comparison excludes the test isolation group. These tests quantify the signal available to a simple baseline. They cannot forecast a neural generator's score or downstream extraction F1.

**Role co-occurrence.** On covers with at least two observed classes, hide an entire class, including duplicates. Rank the unseen classes by the sum of empirical conditional co-occurrence rates given each remaining observed class. Use other groups in the same lane for the counts. Share credit fractionally for ties at rank five. The question is whether the withheld positive is retrieved. Other missing classes have no negative label.

**Placement.** For each existing positioned role and kind with support in a different group, predict the median of each of the four normalized coordinates from all other groups in the same lane. Average absolute error over the four dimensions on identical old examples. A smaller percentage is better. The model has no page context or shape constraints, so the absolute error is a baseline.

| Fixed comparison | V2 | Simulated V2 plus 127 | Difference in percentage points |
|---|---:|---:|---:|
| Development top five, 7,077 questions on 431 covers | 67.557% | 67.656% | +0.099 |
| Development top five, equal weight per group after per-cover averaging | 63.848% | 63.912% | +0.064 |
| Known-form top five, 20,558 questions | 53.421% | 53.407% | −0.014 |
| Development coordinate error, 6,631 rectangles | 10.097% | 10.080% | −0.017 |
| Known-form coordinate error, 18,910 rectangles | 10.579% | 10.583% | +0.004 |

The development movement is small and the familiar-form results are mixed. There is no basis to claim statistical significance or a broad quality increase. In another diagnostic on 2,853 development fields with a mapped family and support elsewhere, the same general kind plus fine role gave 10.311% coordinate error compared with 10.753% for kind plus family. I would preserve specific port roles. There is no general case here for collapsing them all to improve counts.

**Expected practical value.** The recovery should give a model more examples of the relative placement of related route fields. Its biggest measurable effect is the number of examples where those relationships can be learned together. A large model-wide improvement from a 0.41% increase in exact positioned examples alone is unlikely on this evidence. The freight distinction may be more consequential if the generator currently draws tables in response to plain payment prompts. That is a hypothesis to test with identical requests and seeds, and the proposed panel label must first be validated. No measured conversion to model F1 exists.

### What would justify additional processing

1. Compare frozen V2 against any separately recertified addition on identical supplied-role placement tasks. Hold out entire designs and shipments, distinguish development from known forms, share random draws and report the group-balanced change. Measure relative placement of the two ports and delivery, first-draw feasibility, usable writable area, overlaps and rule crossings before and after repair.
2. Test freight prompts, lists and true grids separately. At fixed commercial content, count invented grids, missing grids and incorrect starts. For wide examples report heading membership, number of tables, left starts, header and body strokes separately. Inspect actual rendered, filled, OCR-observed examples. Correct headings alone cannot establish that the generated form works.
3. For an inventory model, obtain explicit evidence of exhaustive count, repeat identity and ownership. Only exhaustive regions or exhaustively verified pages support an absence or terminal target. Use independent held-out examples of ambiguous charge panels, nested graphics, repeated requests and multi-purpose text. Keep the two readers' disagreement cases as a challenge set. Blind comparisons should include agreements too.
4. If layout is sound but model inputs still look unlike real examples, hold one form fixed and vary Clerk entry, then vary rendering and OCR with fixed entries. Compare reading order, token position and content-position coverage by matched group. Only matched extractor training and validation can test improvement over R34v2. Report common-field performance separately from schema additions, and distinguish Egypt evaluation from UAE serving conditions.

## 8. Tools, costs outside the API and reproducibility

The main local tools were the pinned V2 reader, historical independent enclosure and type checks, source and split guards, original native Paddle polygons and line IDs, page crops, PDF and raster rule evidence, OpenCV, Python, NumPy and SQLite. I used visual reviews, controlled paired prompts, geometry matching, per-component comparisons and offline positive-only prediction tests. No additional OCR vendor, model hosting service, paid Clerk or new extractor labels were needed.

Use local evidence for ownership, wall position, repeated-layout candidate search, overlap, control selection and disagreement routing. The freight group count shows where a cheap local test may suffice. The table experiment shows where providing the image reduces both error and cost. The repeated-design probe shows the cost of copying labels across similar pages. The unresolved parent-child and use-of-space questions need visual adjudication where the source does not establish a unique assignment. The dollar estimates cover only OpenRouter. They omit local compute, engineering and reviewer time.

### Private audit package

The private copy is under `~/.local/share/documentparsing/checkpoints/r38-12823-pilots-20261224`. It includes the diagnostic ledger, selected panels, blind reviews, prompt builders, aggregate logs, per-case comparisons, offline replay driver and the local, held, wide and proxy investigations. A sibling directory ending in `-sensitivity` contains the target selection and follow-up control and cost calculations. No remote submission driver is needed for replay. Keep the private material out of public reports, training exports and version control.

- Main manifest SHA-256, 134 files — `b5f600a78e87f3d85cba3e9c5f301ca82a564449bbc9ff6781ddb7a3331f0023`
- Sensitivity manifest SHA-256, three files — `2359a8efe70b79138058671a9a62231f3ae825bec4302519c3d2acddc1ada804`
- The archived driver reproduced the request digests of all 466 calls from the source material in 35.09 seconds, compared with 34.88 seconds in the initial check. No pending or missing cases. The replay verifies binding, routing, cost and schema integrity. It cannot verify the correctness of what the model saw.
- Other analysis files are point-in-time workpapers. Some use the original scratch paths or write results, so use a separate private working copy for those. The following commands are read-only and use the pinned local corpus. The ledger check intentionally detects any subsequent change to the original accounting.

```bash
A="$HOME/.local/share/documentparsing/checkpoints/r38-12823-pilots-20261224"
P="$PWD/environments/paddle-ocr/.venv/bin/python"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$A:$PWD:$PWD/src:/home/davidn/.local/share/venvs/documentparsing-synth/lib/python3.12/site-packages"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
(cd "$A" && sha256sum --quiet -c SHA256SUMS)
(cd "$A-sensitivity" && sha256sum --quiet -c SHA256SUMS)
"$P" "$A/verification.py" --final
"$P" "$A-sensitivity/control.py"
"$P" "$A-sensitivity/forward.py"
"$P" "$A/impact.py"
```

The report and CSV are the only repository deliverables from this experiment. No production code, training target, mask, certificate, source file or acceptance threshold was changed.
