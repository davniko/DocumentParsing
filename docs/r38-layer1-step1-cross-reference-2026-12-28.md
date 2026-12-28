# R38 · What the separate Clerk audit changes for blank forms

28 December 2026 · [Layer 1 decision](r38-layer1-decision-2026-12-28.md) · [Separate Step 1 report](file:///c:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/layer2_step1_audit_and_bl_mechanics_report.md) · [Original scorecard](../artifacts/flow_v8/clerk_v2/cert_l1c_step1_48/synthetic/step1_before_after_report.json) · [New measurements, definitions and source fingerprints](r38-form-decision/step1-cross-reference.json)

## Decision before changing anything

The Step 1 report was already a source for the [typography investigation](r38-form-decision/print.md) and [independent replication](r38-form-decision/replication.md). Its new value on closer examination is a way to narrow the next test of preprinted content and a way to falsify some of the stronger attribution claims.

1. **Give fully ruled editions a specific test for lower-right preprint.** There is substantially less observable static text there on two distinct sets of requests. The area available to the relevant boxes is comparable. Separate the missing notice or receipt, amount actually composed, fitting, printing and OCR stages before changing the layout generator. In the upper of the two regions the Step 1 difference is considerably smaller than advertised.
2. **Preserve the distinction between an actual continuation and a separate equipment schedule.** Later pages change the whole-document result materially in a direct exchange test. The tests implicate page selection, pagination and realization together. The integrated path already uses supplied rider designs. Two independently reproducible stress failures in it require explicit content conservation before accepting a packet.
3. **Keep the earlier order of work.** Resolve one fixed edition, export its actual printed obligations and usable space, preserve cross-sheet relationships and test conditional design changes. The evidence supports neither a blanket increase in right-side compartments nor a global change in type scale. Keep the separate topology and geometry controls. Run the existing targeted topology comparison on genuine structural failures.
4. **Preserve the real-blank experiment as a lead.** It points to an important benefit from real form context. It cannot determine a percentage of the remaining error attributable to paper. A filled-document classifier, a post-OCR evidence check and a held-out extraction score answer three different questions.

This is an audit of cached runs and controlled local interventions. I did not edit the live synthesis or Clerk paths, re-label data, start training or commission another model call. References to Step 1 below mean the frozen experiment. Option A means the later integration in the shared checkout. The aggregate file records the files used, including the changing executor and auditor.

**Update from the completed Option A run.** The new 48-case results in section 5 put GEPA at 40/48 after OCR and empirical at 44/48. On the common cases the detectable improvement is concentrated in later pages. The new comparison also shows how much the headline score moves simply from changing which cases share a classifier fold.

## 1. Which comparison actually holds the shipment fixed?

I joined the manifests to archived Paddle pages by document ID, checked case uniqueness, sorted page indices and compared the full parsed target JSON with keys sorted. I used the original view encoder, its tokenizer and configuration, and the original evidence gate. See the [scoring program](file:///c:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/scratch/score_step1_before_after.py) and [feature extraction](file:///c:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/scratch/certify_layer1c_full_audit.py).

* Within the earlier first 48, all three arms have the same targets. Within Step 1, all three have the same 47 targets after excluding `syn23_009`. The missing case should still count in a report on attempted generation.
* **Across rounds the intersection of exact targets is empty in each arm.** Repeated case names do not make a paired intervention. This does not imply that every field of every target changed.
* The original Step 1 scorecard drew equal numbers. For v5, `_slice_auc` with seed 20261228 omits 000 and retains 009, and it permutes the candidate order. `_exact_cov` averages 200 draws. Gate 0 uses all available rows. GEPA and empirical both omit 009. These choices explain why v5 changes when we hold IDs and order fixed. A change in the CV assignment also contributes.

### Strict common 47

| Metric | Clerk v5 | GEPA | Empirical 2B |
|---|---:|---:|---:|
| Post-OCR pass | 39/47 | 37/47 | 44/47 |
| One-page documents | 9 | 22 | 21 |
| Cover position AUC | .8831 | .8258 | .8459 |
| Cover position coverage | 30.20% | 29.53% | 29.53% |
| Cover order coverage | 32.21% | 27.52% | 27.52% |
| Cover shape coverage | 15.44% | 25.50% | 20.81% |
| All cover features AUC | .9357 | .9533 | .9597 |
| All cover features coverage | 19.46% | 19.46% | 16.78% |
| Whole-document AUC | .9079 | .9662 | .9680 |
| Whole-document coverage | 26.17% | 21.48% | 23.49% |

A lower AUC toward .5 means this classifier has more trouble separating candidates from Real-149. Higher coverage means more real points have a neighbor within the scorer's local radius. I kept its strict cosine threshold at the fourth-largest real similarity including self and its five-fold linear probe. The position, order and shape slices are [0,128), [416,620) and [620,1004). Neither scalar is an estimate of extraction F1. GEPA improves on v5 on some views while lagging on others. Even the position advantage does not carry over to more neighborhoods covered.

The Step 1 GEPA arm wins seven and loses nine paired gate decisions against v5. Empirical wins seven and loses two. Exact two-sided sign tests on discordances give .804 and .180 respectively, treating bills as independent. There is too little evidence for a reliable winner. In the older first 48, v5, GEPA and empirical passed 45, 28 and 29. GEPA's deficit against its contemporaneous control went from 17 cases to two. Empirical went from 16 behind to five ahead. That is meaningful development progress. The headline +20.4 percentage points for GEPA is a difference between two cohorts. An effect size for the code changes alone requires the old and new paths on the same inputs.

### What can we infer from the real-form result?

I reproduced .7813 on the 29 [Track A cases](file:///c:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/layer2_clerk_dspy_gepa_certification_report.md) and .8588 on the donor-recipe comparison. Track A reconstructs real issued paper with its associated transaction. I matched all 29 scored targets back to the corresponding rows from the [selected reverse-KIE source](../scripts/clerk_v2_stage23_certify.py#L780). The [run manifest summary](../artifacts/flow_v8/clerk_v2/cert_stage23/real/stage23_generate_summary.json) records 36 attempted and 29 rendered in this arm. The driver uses an inferred persona, an upstream recall filter and different brand permissions. This is a valuable positive control. It differs in case selection, fit of the source shipment to the form, source processing, pipeline vintage and sample size. The donor arm is a draw from the modernized training mix. The synthetic and real-form studies do not cross the same set of shipments with the same two kinds of paper.

I reran the classifier against the same 149 diagnostic real documents at 29 candidates per arm. Each arm uses 100 draws without replacement within a draw, generator seed 42 restarted by arm, CV seeds 0 through 99, row L2 normalization and logistic C of 2. Track A uses all 29 each time, shuffled. The donor population here is the original 150-row draw from the release, seed 20261227 after drawing historical train. These are sensitivity percentiles over folds and subsets of existing data. They are **not independent test intervals**.

| Cover AUC at 29 | 10th | Median | 90th |
|---|---:|---:|---:|
| Track A | .7703 | .7907 | .8091 |
| Modernized donor mix | .7153 | .7981 | .8423 |
| Step 1 v5 | .8852 | .9153 | .9404 |
| Step 1 GEPA | .9123 | .9352 | .9562 |
| Step 1 empirical | .9250 | .9460 | .9684 |

The separation between real-form and generated-form experiments is persistent. The apparent large win of Track A over the donor mix nearly disappears at the medians. Even at 47, the donor median across draws was .8269. Do not assign the difference to one layer, declare the Clerk finished, or promote the donor comparison to a trained KIE result. The smallest useful isolation experiment crosses fixed compatible synthetic targets with reconstructed real and generated editions, using both the same empirical writer and the same GEPA revision. Freeze compatibility before writing, hold scan treatment and budget fixed, track rejected attempts and report interaction by form family. Score the literal blanks separately. No KIE training is necessary for that comparison.

## 2. What is actually missing on the right?

The [regional probe, lines 565–590](file:///c:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/scratch/probe_real_bl_mechanics.py) assigns every character of a detected OCR region to its center in a 4 by 4 grid, divides by all cover characters and averages per document. R1-right is the right half from one quarter to half way down. R3-right is the bottom right eighth. The statistic changes with word count, attribution, wrapping, what is printed elsewhere, segmentation and OCR. It never counts compartments.

| Mean share of OCR characters | R1-right | R3-right |
|---|---:|---:|
| Historical real train, first 150 | 13.29% | 17.69% |
| Historical real train, remaining 450 | 12.32% | 18.25% |
| Real-149 filled diagnostic reference | 11.86% | 16.20% |
| Earlier 100 filled, v5 | 8.79% | 10.63% |
| Earlier 100 filled, GEPA | 8.88% | 9.34% |
| Step 1 filled, v5, 48 | 10.86% | 12.76% |
| Step 1 filled, GEPA, 47 | 10.78% | 12.21% |
| Step 1 filled, empirical, 47 | 10.89% | 12.54% |
| Earlier 100 blank | 10.96% | 13.30% |
| Step 1 blank, 48 | 14.07% | 16.87% |

The cited 8.8 and 9.3–10.7 figures concern the older 100. On the newer requests all three writers show very similar regional shares. Substituting blank shares for filled shares would give an equally misleading success signal. The Step 1 blank averages **297 characters** in the bottom right and the filled GEPA cover averages **336**. The share falls because the denominator grows more quickly. Likewise the top-right remaining issue is smaller in share terms, while the actual number of characters is still lower than on the filled reference.

### Direct check of the underlying form

I intersected the actual rectangles of every non-spacer real Stage C leaf or synthetic cover region with each window. Count uses centers. Area sums intersections and divides by the window area. Within each full or semi-ruled by monetary-grid combination I averaged within real isolation group or synthetic profile, then over groups, then gave the four combinations equal weight. This standardizes two known composition differences. Density, issuer, source selection, annotation conventions and sheet family may still differ. The real comparator is extracted layout, with its own boundary uncertainties.

| Paper | N | R1 count | R3 count | R1 area | R3 area |
|---|---:|---:|---:|---:|---:|
| Stage C training | 1,564 | 3.78 | 3.88 | 82.74% | 65.17% |
| Stage C validation | 94 | 3.63 | 3.77 | 78.95% | 65.55% |
| Earlier 100 | 100 | 3.58 | 3.12 | 85.51% | 67.06% |
| Step 1 | 48 | 3.71 | 3.60 | 84.98% | 67.70% |
| Depth challenger | 100 | 3.55 | 3.48 | 85.79% | 65.65% |
| Local challenger, delivered | 99 | 3.98 | 3.69 | 88.13% | 69.83% |

There is a real lead on coarser segmentation in the earlier lower right. There is no comparable overall shortage of allocated area. The newer panel is close in center count, which still permits wrong roles, wrong adjacency and unwritable compartments. Keep the [structural tests](r38-form-decision/structure.md) for those. Using fixed screen coordinates to force additional cells risks competing with the intended layout in other families.

### Where a specific deficit survives

I used the archived native OCR lines referenced by the Stage C proposals, checked the record digests, and retained lines with one unambiguous (source category, semantic role) tag marked static. The synthetic measure uses actual blank OCR, with imposed role only when the center has one owner. These estimates have different error mechanisms. Real tags come from the reader and can misclassify content. The synthetic blank is a clean render. A word wrapping across a window boundary can change the total. Count absent regions as zero.

Giving each group or profile equal weight across the whole sample, mean static characters in R1/R3 are **300/459** for training, **314/401** for validation, **201/234** for the earlier 100 and **264/297** for Step 1. I then separated full and semi-ruled sheets. The area diagnostic below groups legal roles, carrier receipt, signature and other static boxes. Character totals include all static roles. Each row gives equal weight per group within the stratum.

| Layout and freight grid | Real train | Real validation | Earlier 100 | Step 1 | Selected area, train / Step 1 |
|---|---:|---:|---:|---:|---:|
| Full, present | 485 | 546 | 201 | 299 | 35.6% / 36.3% |
| Full, absent | 413 | 383 | 196 | 179 | 41.5% / 45.0% |
| Semi, present | 388 | 416 | 549 | 421 | 37.2% / 42.5% |
| Semi, absent | 449 | 308 | 161 | 449 | 46.0% / 51.9% |

For the full-ruled rows the group counts are 141/21/34/17 with a grid and 81/12/40/16 without. With 10,000 independent within-stratum group bootstrap resamples, seed 42, the central 95% ranges of Step 1 minus train characters are [−344, −20] and [−373, −77]. Against smaller validation groups they are [−536, +24] and [−467, +37]. The two Step 1 area differences against train both span zero. All four earlier and newer fully ruled comparisons to training show a deficit, while the two semi-ruled Step 1 strata have only six and eight profiles. This is exploratory localization, sensitive to group composition and measurement. It is not a universal character quota.

I also measured vector text before OCR on the Step 1 full-ruled rows. The corresponding averages were **363 and 296** before recognition, **299 and 179** after. On the earlier panel they were 256 and 292 before, 201 and 196 after. This points to two interventions worth separating. The planned composition already has relatively little visible text in this region. A further difference opens between placement and recognition. Vector and OCR centers can differ and detected strings can merge. These deltas alone do not measure a deletion rate.

A per-document role breakdown, without group balancing, puts most of the real mass in legal prose (370 training, 277 validation versus 128 earlier and 173 Step 1) and also shows 63/65 characters in carrier receipts versus effectively zero under that exact static role. Some material moves into other legal roles. In [the v5 writer](../src/document_ocr/synthesis/flow_v8/clerk.py#L3779) an unpopulated carrier receipt can be assigned a short statement according to container presence. An operational entry and a printed receipt panel serve different functions. Check actual notice type, scope and whether text is preprinted before using role frequencies as supervision.

**First controlled Layer 1C comparison.** Freeze geometry and paper identity on the same fully ruled covers, including both freight strata. Inventory receipt, acceptance, signature and legal functions on each, recording role, printable dimensions, original text, fitted lines, vector glyphs, OCR and remaining writable depth. Compare the original with an edition-consistent selection of the missing or abbreviated function, with unchanged type constraints. On a separate arm change fit or composition only, holding the wording fixed. Measure function recovery, physical fit, legal consistency, character retention within the actual owner and geometric window, and readability on matched scans. Keep semi-ruled forms as regression controls. Escalate to topology if the required region really is absent, to geometry if verified text cannot fit reasonable allocations, and to rendering or OCR when complete type is printed but lost. Do not copy legal language or brand identity from raw bills.

## 3. Exchange the later pages and leave the cover alone

On the exact 47 shared Step 1 targets I held the chosen cover's OCR fixed, substituted the other writer's later pages for that same shipment, reindexed pages and reran the encoder input features and classifier. The score for the fixed cover is invariant. The mixtures are diagnostic interventions. They may duplicate or omit content across the splice and are unsuitable for training.

| Later-page intervention | GEPA cover, whole AUC | v5 cover, whole AUC |
|---|---:|---:|
| Unchanged | .9662 | .9079 |
| Exchange all later pages, including absence | .9185 | .9506 |
| Exchange in the 21 where both supply a rider | .9493 | .9309 |
| Exchange riders only in the 16 with equal positive rider and page counts | .9523 | .9232 |
| Exchange legal pages only in those 16 | .9662 | .9079 |

In 16 cases v5 supplied one rider and GEPA supplied none. In the reverse direction there was just one such case. A rider here means a later page outside the scorecard's legal-page classifier. Across 25 common fold seeds starting at 20261227, replacing all GEPA tails reduced the score every time, median .0445, range .0322 to .0639. The equal-count intervention over the 16, swapping their tails, reduced it by median .0139, range .0037 to .0259. Rider-only and tail exchanges on that subset give the same displayed primary score. There is real signal both in which sheets appear and how those sheets are populated. These deltas have different exposure and a nonlinear classifier. Subtracting them does not yield percentages explained by layout or number of pages.

The direct consequence for Layer 1 is to keep a stable continuation form and separately support an equipment schedule if the edition allows one. [Real pair evidence](r38-form-decision/riders.md) showed 174/175 matching cargo function orders among complete training pairs, versus 24/83 recent synthetic pairs. The real sample is highly concentrated by source. A keyword flag for a list does not identify a table's shape, column set, duty to print a weight or population frequency. The separate report's 11.8% concerns only four of 34 bills in its highest observed count bin. There is no basis to force 12% of all multi-container shipments into a specific table.

### Current integration and two reachable losses

[The driver](../scripts/clerk_v2_stage23_certify.py#L543) and [the executor](../src/document_ocr/synthesis/flow_v8/clerk_v2/executor.py#L2136) already pass and use designed rider geometries. The separate [five-column manifest](../src/document_ocr/synthesis/flow_v8/clerk_v2/executor.py#L917) has priority for three or more queued containers and `seed % 7 == 0`. The last planned rider can repeat and an independent hybrid builder can still run. The old single-builder description applies to Step 1. The [earlier integration tests](r38-form-decision/replication.md#new-rider-path-is-connected) cover distinct header, ordinal and substitution risks. They do not prove a populated row fits.

I revalidated all three newer Option A manifests against the same 48 targets. Case 009 is present. I then replayed the 48 empirical and 48 GEPA cached plans through the executor with the archived Step 1 geometries, including their riders and terms. I traced input rows and returned queues and looked for each consumed prose string, ID, size/type, seal, package string and remark in the emitted page after stripping nonalphanumerics and uppercasing. I also traced removal by the overlap filter during rider construction. Control renders reproduced all four archived PNG hashes on empirical 039 and all three on manifest case 004.

| Cached plans | Empirical | GEPA |
|---|---:|---:|
| Pass pre-render audit per cache | 46/48 | 45/48 |
| Plans needing later cargo pages | 21 | 19 |
| Designed rider calls | 19 | 18 |
| Manifest calls | 2 | 2 |
| Independent hybrid calls | 1 | 1 |
| Rows consumed | 143 | 157 |
| Missing tested strings, removed lines or residual rows | 0 | 0 |

All 300 rows passed this limited presence test. It cannot establish order, ownership, multiplicity, punctuation, proper attachment or OCR survival. The longest observed queued prose was only 74 characters. Two boundary tests establish real failures in the executable path.

* **One row can be marked complete with its end missing.** At [the wrapping loop](../src/document_ocr/synthesis/flow_v8/clerk_v2/executor.py#L769), whole-row deferral applies only when at least one row has been consumed. For an oversized first row, individual lines outside the body are skipped and the row is still consumed. On 83 existing rider geometries, one row of 10 or 30 unique four-character words at 8 pt lost none. At 100 words one sheet lost 52. At 200 words 15 sheets lost text with an empty returned queue. Through the complete empirical 039 path, changing only `rider_extra_clauses` to one 611-character, 96-word clause passed schema, preflight and PDF rendering. Its ending “EXCEPTION NOTICE REQUIRED.” disappeared. Splitting the identical prose into sentences preserved the ending on the same five pages. A separate 100-word marker sweep through this case lost ten.
* **A nonempty queue can survive the final rider.** [The loop](../src/document_ocr/synthesis/flow_v8/clerk_v2/executor.py#L2155) allows seven continuation pages at indices 2 to 8. [Assembly](../src/document_ocr/synthesis/flow_v8/clerk_v2/executor.py#L2225) can then proceed despite remaining rows. On the same case I substituted 10, 30, 50 and 100 individually short clauses of the form `STORE UNDER COVER AT DESTINATION LOT X000` with increasing indices. The first three retained every marker. The last passed audit, rendered a PDF and left 24 of 100 rows behind after seven riders.

These are deliberately induced failures. I found no evidence that either explains the observed Step 1 AUC. The required invariant is that every planned fragment has exactly one final disposition, including remainders **within** a row. A legitimate document limit should yield an explicit failed attempt with outstanding row IDs. Check conservation after filtering and page substitution, and verify visible evidence again after OCR. Keep these tests in the Clerk integration suite and preserve the independent empty-form qualification.

## 4. Which of the other mechanics belong in Layer 1?

### Preprinted and entered disclaimers

The [source probe at lines 121–137](file:///c:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/scratch/probe_real_bl_mechanics.py) joins all lines centered above .48 of page height and separately those from .48 to .85. It counts phrases within each band. Calling the first band preprinted and the second clerk-entered would mistake location for authorship. Marginal occurrences in two bands cannot establish a duplication rate.

I reapplied the same phrase expressions to individual lines with the native source tags on all 1,564 training fronts. One bill counts once per column. Source tags can overlap across multiple mentions on a page. A phrase split across multiple OCR lines can be missed. These form records and the older 600 used by the other report have different distributions. This is a test of the proposed interpretation.

| Phrase family | Covers with match anywhere | Upper band | Upper marked static | Upper marked entered | Middle marked static |
|---|---:|---:|---:|---:|---:|
| Said to contain or STC | 1,104 | 975 | 267 | 736 | 71 |
| Shipper load and count or SLAC | 548 | 401 | 201 | 193 | 21 |
| Particulars furnished by shipper and variants | 901 | 714 | 714 | 0 | 206 |

The evidence strongly favors a printed role for the particulars banner, even below the upper band. STC and SLAC occur in both roles. Preserve the existing [spanning element versus column title distinction](r38-form-decision/handoff.md). Resolve each printed clause's role and scope once per form edition and expose it to the writer. Compare repeated mentions by owner, function and location. Do not prescribe a heading or suppress a shipment declaration on a page-wide phrase match.

### Checks for evidence and identity

I ran the newer [pre-render checks](../src/document_ocr/synthesis/flow_v8/clerk_v2/auditor.py#L820) against the frozen Step 1 plans and compared their findings with [post-OCR evidence](../src/document_ocr/synthesis/flow_v8/evidence_gate.py). Among the GEPA failures the country check caught one of three country findings, the phone check two of two on one shared number, and the issue-date check one of three date findings. Six empirical and three GEPA plans that had passed both earlier checks drew an additional issue-date objection. Passing a preflight rule and recovering a correct output are distinct outcomes.

* In 003 another party could supply the full country string while two required owners lacked it. In 028 a controlled change placing an unrelated reference ending in the last seven digits in the shipper region cleared both phone objections. The auditor uses a global digit stream. The comparison needs owner and local evidence.
* In 012 changing the recognized caption to “PLACE & DATE OF ISSUE” resolved a date objection. In 035 moving date evidence under its intended heading changed the verdict. In 042 regrouping the same recognized text changed date evidence. These are isolated input interventions, with no change made to training labels. Preserve heading wording, printed association, reservation and OCR grouping as separate diagnostics.
* [Document identity](r38-form-decision/identity.md) and [usable depth](r38-form-decision/handoff.md) need direct checks even on a gate pass. On this same 48-blank panel there were 11 cargo-title export errors, six zero-depth monetary ledgers among 23 and five terms-allocation failures, affecting 17 distinct packets. A generation defect can be hidden when the sampled shipment makes no use of the missing capability.

### Disposition of the remaining questions

| Separate topic | What carries forward | Limit or test |
|---|---|---|
| Q1, Q7, Q8. Entry size, fit and positioning | Keep a coherent ordinary writing style per edition, slight role-specific exceptions, realistic insets, line spacing and measured spill. | Median relative OCR heights close to one do not establish uniformity of every entry. Font presence on a PDF cannot identify its ERP, producer or drawing order. Test matched family, pitch and source mode. Audit overflow and preservation at the final selected size. |
| Q2. Sources and ranking | Keep real issued sheets, reconstructed paper, generated empty paper and filled OCR as separate controls. | The 29 scored Track A outputs differ from the 36 attempted and the 26 common supply in the older multi-arm report. Real-149 has been used repeatedly for diagnosis. Reserve untouched form families for confirmation. |
| Q3, Q4. Notices and attachments | Expose scoped static notices and the packet's actual continuation and schedule options. | Neither vertical bands nor keyword matches establish authorship or a schedule template. |
| Q5. Pagination | Model optional terms separately from content overflow. Check conditioned distributions by cargo count, text load and usable depth. | A detected count of zero can include recognition failures. Legal backs and cargo continuations may coexist. Neither a one-page rate nor a keyword rate imposes a law of pagination. |
| Q6. Numeric format | Export actual column title, unit, span, printable width and neighboring reservations. | The Clerk selects a faithful representation. Reject lost precision, changed quantity or a unit that can be associated with the wrong column. |
| Q9. Dependence on shipment | The transaction can select compatible paper and additional pages. Freeze printed design once selected. | The earlier shortening experiment tested one change. In the fixed-packet [interventions](r38-form-decision/replication.md) 51/100 and 23/48 changed under agent, route or equivalent-unit edits. That is a different question. |
| Layer 0 and the extraction comparison | Keep linguistic enrichment as its own controlled factor, with fixed facts and equal exposure in comparison arms. | It changes length, vocabulary, pagination and the denominator of the regional score. It cannot certify blank paper. |
| Layer 1 typography and G4 | Keep the [issuer-mark experiment](r38-form-decision/print.md) and [joint caption and function work](r38-form-decision/stationery.md). | The reported 32.3 versus 17 is the median tallest OCR region on filled covers scaled to 842. Already 49/100 blank covers exceed 17 pt in vector type. The small-region share on actual blanks is 27.27%, against static estimates of 30.77% training and 11.11% validation. Increasing all logos or shrinking all legal type is unwarranted. |
| Layer 3 and realism | Keep glyph clearance as a physical safety check and test aligned vector, clean raster, degraded raster and OCR. | Zero sampled contacts cannot establish matching scan distributions or recoverability. Report by owner, script, orientation and source mode. |

The operational observations above support design tests. No claim about regulatory obligations, bank acceptance, a particular vendor's implementation or an actual shipment was needed or inferred.

## 5. Option A finished during this cross-check

I independently scored all 288 OCR pages in the three new manifests after verifying page indices, 48 unique cases per arm, and target equality between arms and with the preceding v5 panel. [Generation summary](../artifacts/flow_v8/clerk_v2/cert_l1c_optA_48/synthetic/stage23_generate_summary.json) · [Option A scorecard](../artifacts/flow_v8/clerk_v2/cert_l1c_optA_48/synthetic/option_a_before_after_report.json) · [Scoring source](file:///c:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/scratch/score_option_a_before_after.py)

| All 48 in case order | Gate after OCR | Cover AUC | Whole AUC | Whole coverage |
|---|---:|---:|---:|---:|
| v5 | 40/48 | .9481 | .9105 | 28.19% |
| GEPA | 40/48 | .9621 | .9540 | 24.83% |
| Empirical | 44/48 | .9643 | .9624 | 23.49% |

The forecast of roughly 93% for GEPA is close to its **pre-render** pass rate of 45/48. **Post-OCR it reaches 83.3%.** The one recovered case passes all three arms. On the common 47, GEPA newly passes seven and newly fails five, going from 37 to 39. Empirical gains none and loses one (039, issue date), from 44 to 43. GEPA still has three issue-date and two measurement-unit failures, plus individual port, size/type, party ID, phone and on-board findings. A bill may have several findings. The arbitrary long-clause tests of 039 are separate from its observed date failure.

### Why the published improvement looks larger

I reproduced the Option A report's exact values and then varied **only the ordering** of the same selected 47 rows, then restored case 000 in place of 009. Each arm's output pixels were held fixed. The seed used by the CV routine assigns folds by row index, so input reordering assigns different cases to folds.

| Whole-document AUC | Report's 47 in sampled order | Same 47 sorted | Same 47 as Step 1, sorted |
|---|---:|---:|---:|
| v5 | .8896 | .9082 | .9079 |
| GEPA | .9335 | .9524 | .9537 |
| Empirical | .9503 | .9677 | .9683 |

The **v5 control matches all 47 complete page-image hash sequences and all 47 OCR region sequences exactly** across rounds. Yet the same v5 result can look about .018 better solely from ordering in the first two columns. The newer scoring script also changes the donor draw to its own 20261228 seed. Donor .8451 versus .8588 on the two cover scorecards is a different sample. Freeze IDs, eligibility, reference draw and fold membership by case or family before reporting any further increments.

### The gain that survives

On the exact 47 shared cases, GEPA whole AUC changes from .9662 to .9537. Across 25 common fold seeds the median change is −.0125 with range −.0242 to −.0049. Whole coverage increases from 21.48% to 24.16%. Cover AUC changes from .9533 to .9557, and order coverage goes from 27.52% to 22.15%. Empirical whole AUC changes from .9680 to .9683 with median change −.0003 and range −.0096 to +.0077. A single overall improvement claim would obscure different directions.

* Substituting **only Option A GEPA later pages** under the Step 1 GEPA cover gives .9504, with median change −.0121, negative for all 25 seeds. Substituting **only its new cover** with old later pages gives .9707, median change +.0018. All 47 GEPA plan objects and all 47 cover PNG hashes changed. The improvement is concentrated on the later pages, while the independent effect of choosing a template remains unidentified.
* Empirical gives a closer control. Forty of 47 full plan objects are equal across rounds. Fifteen have the exact same plan, cover PNG and cover OCR with changed later sheet images. Fourteen of those also retain page count and scan profile sequence. Replacing just those 15 documents in the original 47 moves whole AUC from .9680 to .9652 and coverage from 23.49% to 22.82%. Across fold seeds the median change is −.0036, range −.0150 to +.0037. This is weak evidence for any broad improvement from the new later-page execution alone. It leaves meaningful scope to improve which records flow to which page, continuity of table conventions and how the writer uses available space.

The two exchange studies answer different questions. Swapping the entire later-page behavior of two different Clerks matters a great deal. Giving the existing writer access to a designed continuation by itself has yet to reproduce that benefit. These findings do not establish that the newer design is worse or would fail an extractor training comparison.

## 6. Changes to the work order

1. **Keep the production baseline frozen for comparison.** Freeze shipments, pre-writer paper hashes, edition and source families, eligibility, folds, scan seeds, score code and denominator. Report both attempted yield and matched outcomes. Always include an identical v5 replay. Resolve source identity and printed capability failures before stylistic comparisons. The [existing acceptance specification](r38-form-decision/qualification.md) still governs.
2. **Add the full-ruled notice and receipt comparison from section 2 to the edition work.** Split function selection, amount of composed material, physical fit and OCR. Keep the existing mark and coordinated-caption experiments. No across-the-board extra boxes or new font targets.
3. **Add row and remainder accounting to integration acceptance.** Preserve exact continuation columns and headings when the form declares a continuation. Treat alternative schedules as an explicit edition choice. Use the same frozen plan for a controlled alternate-builder replay, then vary the routing decision separately. Distinguish the need for another cargo page from the presence of terms. Track planned versus printed row ownership and ordinal correctness, including capacity limits.
4. **Retain the structural comparison for actual topology, side and placement residuals.** The relevant [count and density](r38-form-decision/structure.md), [rule](r38-form-decision/borders.md) and [joint layout](r38-form-decision/distribution.md) problems survive this review. A deficit in character share is insufficient grounds for a new geometry loss.
5. **Keep certification separate from the development score.** Compare against genuinely empty references and independent families, then run the crossed same-shipment paper test. Avoid a 1,500-bill extractor comparison on the strength of the supplied or updated AUC alone. No blank-generation improvement or KIE gain is claimed from this audit.

### Reproduction notes

The aggregate JSON has the measurements, resampling definitions and SHA-256 fingerprints of evaluated sources, manifests, cached plans and OCR files. For the newer arm, `option_a` has all-48 and shared-47 scores, `option_order` holds the three columns of the order test in table order, and `option_exchange` has cover, tail and constant-plan substitutions. Deltas are candidate minus earlier. The local checkpoint directory `~/.local/share/documentparsing/checkpoints/r38-form-decision/` holds the private, data-dependent probes. `cross/get.py` and `measure.py` load and recompute the older scores, `regions.py`, `summary.py` and `strata.py` measure the two windows, `opt.py`, `options.py` and `optswap.py` reproduce the latest comparison. The `riders` directory contains the exchanges, executor instrumentation, hash controls and stress probes in `swap.py`, `swapcv.py`, `only.py`, `current.py`, `digest.py`, `sentry.py`, `plausible.py` and `limit.py`. The `handoff` directory contains `stepnew.py` and the isolated evidence edits. Local artifacts remain private. All tables are diagnostic and derived from the indicated snapshot.
