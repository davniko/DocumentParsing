# R37 Stage 3 · What survives rendering, OCR and the input budget?

19 December 2026 · [Development plan](r37-synthesis-development-plan-2026-12-19.md) · [Stage 2 control](r37-stage-2-evidence-2026-12-19.md) · [Replay guide](../tests/fixtures/r37_prints/README.md) · [Results and hashes](r37-stage-3-rendering-20261219/measurements.json) · [129-path matrix](r37-stage-3-rendering-20261219/coverage.json)

**Follow-up.** The [full-bill comparison](r37-stage-3-full-bills-2026-12-19.md) measures the proposed next experiments on complete shipments. The evidence and assembly figures here describe the earlier protocol.

## Decision

**Keep the builder at candidate status.** The targeted experiment recommended at the end of Stage 2 succeeded. We can produce explicit, recoverable allocations in all nine previously failing boxed examples, including a continued manifest. We reproduced physical losses in the ordinary generator, corrected the first-page and continuation paths implicated by the probes, and followed the changes through fresh Paddle OCR. There are also failures inside the measuring instrument itself. More permissive acceptance would have concealed several of them.

| Question | Strongest observation | Scope |
|---|---|---|
| Can the document carry those answers? | 0/9 original boxed plans passed the allocation comparison. 9/9 redesigned sections passed, including every one of 125 marked fragments. All 15 wrong alternatives were detected. | Controlled replacement of one section in pinned synthetic shells. Multiple aspects changed together. |
| Can physical fit actually remove text? | The number of Jinja covers with a PDF alphanumeric deficit fell from 156/693 to 0/693. Eight of 661 reconstructed riders had off-sheet text before the correction, zero afterwards. | Paired prints. Text extraction alone cannot certify visible ink or owner. |
| Can that matter after OCR? | On seven selected Jinja covers, bounded word matches rose by 109. On nine comparable rider pages they rose by 222, concentrated in one legal page. | Production render interventions on a challenge panel. Only two newly supported populated leaves. |
| Was the allocation verifier missing information already available? | Either changed quantity was distinguished in 107/183 historical swaps before and 162/183 afterwards. Both quantities were distinguished in 83 and 116 respectively. | Fixed historical inputs, changed verifier. This gain says nothing about a new model's predictions. |
| Does measured text width help new shipments? | In 132 eligible UAE shipments across two draws, exactly two paired layouts changed. Both repairs reached Paddle and recovered the allocation. | One narrow family of unambiguous declarations. The second draw exposed a separate verifier bug. |
| Is the bottleneck solved? | None of the 624 archived training bills passed all evidence checks. Only 19/621 populated goods descriptions were independently supported. Median equipment body height scarcely moved. | Unknown evidence is a reason for review. It does not imply the remaining labels are wrong. |

The most important distinction is between **what the plan asked for, what was authored, what survived observation and what the verifier could establish**. They have separate failure modes. There was no SFT, RL, Flow retraining, paid labeling or historical 600-document relabeling. The extraction checkpoint was never invoked to produce these answers. There is no estimate of recovered F1, learned neighborhood coverage or UAE field accuracy from these experiments.

## What runs where

- **Production generation and selection** now use the actual page dimensions, print-media measurements for the Jinja cover and Flow continuations, an explicit continuation assignment record and validation of physical observations. These changes apply on the normal builder path. The current eligibility policy is `r37-assembly-v3`. The separate historical comparison retains the frozen policy.
- **The shared printable representation** is executable on controlled covers, multipage forms, the affected boxed sections and seeded shipment projections. This is the testable replacement boundary before HTML. Ordinary production still uses its existing form-specific markup and flattened content in places. No global switch to the new renderer was made. It would currently drop unimplemented disclosures and form styles.
- **Forward registration** diagnoses whether marked printed occurrences appear in the actual bounded encoder input. **Independent recovery** reads only the visible OCR and compares the interpretation with the proposal. The versioned audit is `r37-bounded-evidence-v2`. Neither a DOM tag nor a planned owner is supplied to recovery. No field was promoted by reading the answer from the print plan.
- **Training release** remains a separate decision. A clean assembly receipt, a physically good page, a successful diagnostic panel and a defensible entire R35 record are four different claims.

## An independently measurable rendering boundary

[Printable types](../src/document_ocr/synthesis/direct_layout/printable.py) describe paper in millimetres, type in points, line height, padding and rule widths, and zero-based page frames with normalized left, top, right and bottom edges. A story carries groups of rows, shared column weights, optional repeated headings, explicit blank cells and requested breaks. Each ink occurrence carries a unique key, text, owner, role and optional fact, unit and package level. Repeated mentions can refer to the same fact. Placement receives no target object or hidden totals. Missing rows, invalid coordinates, collisions between assigned frames and inconsistent column structures are errors.

[Placement](../src/document_ocr/synthesis/direct_layout/print_layout.py) uses the live Chromium print document. It measures the actual typeface, computes intrinsic requirements for protected cells, shares column boundaries, batches layout reads and writes, and moves whole rows across supplied frames. It repeats headings, records previous frame, requested versus overflow break, blanks, rows, cells, fragment rectangles and source character intervals. Browser UTF-16 offsets are translated to Python Unicode offsets. An exhausted, empty or physically infeasible frame produces a failure receipt. The engine cannot silently shrink text, invent a rider or erase overflow. Callers must reserve the regions in a trusted local shell. A shell with arbitrary overlapping content is outside this contract.

[PDF checking](../src/document_ocr/synthesis/direct_layout/print_audit.py) checks more than selectable text. For supported upright text it compares PDF glyphs, physical gaps, clipping, measured extents and actual ink. It renders a private PDFium document at 200 dpi, suppresses the implicated objects and checks the difference against isolated strokes. Transparent, clipped, occluded or misplaced runs cannot be rescued solely by the text layer. Tests include substitutions and invisibility. This check is for the controlled print regime. It is not a general reverse-engineering algorithm for arbitrary PDFs or scans.

[Forward registration](../src/document_ocr/synthesis/evidence/registration.py) compares the marked rectangles with complete bounded Paddle regions. It handles multiple adjacent runs in one region and one run across regions, retains specific character and token spans, and exposes incomplete, conflicting or unmatched cases. A geometrically plausible but textually wrong region fails exact registration. On the spare controls 494/494 runs registered. A separate six-document archived check covered 746 nodes with 595 exact, 107 merged, one split, three ambiguous and 40 unmatched. The forward trace is never an ownership oracle.

[The end-to-end probe](../scripts/probe_r37_prints.py) builds controls separately from the answer changes. It prints the same loaded DOM, rasterizes through the normal digital path, runs the production PP-OCRv6 worker, checks the native observation and ordering receipt, and rebuilds the input using [the v3+ SFT configuration](../configs/training/experiments/r37_v3plus_tier3_624_fg0_local.yaml). It checks that comparison does not mutate the target. An incorrect sibling has to contradict each specified changed path. An unresolved comparison alone does not count as catching it. This criterion does not establish that every unrelated field is invariant. Original support requires all required family findings, no unresolved finding and no contradiction. Designated ambiguity requires the named abstention and no contradiction or missing required path.

The stricter `accepted_diagnostic` statistic adds successful placement and PDF verification, no source truncation, exact registration of **every marked run including neighboring text**, independent matching of each typed row count to the correct owner, unit and overlapping span, and every expected comparison. Deliberate ambiguities stay out. This is useful for tracking losses. Using it as an unqualified whole-document acceptance filter would skew the sample toward easier OCR.

## Controlled observations

All arms used upright A4, Liberation Sans at 10 pt, line height 1.3, padding 1.5 mm and rules 0.2 mm. These choices hold appearance fixed. They do not model a population frequency. See [cargo plans](../scripts/r37_cargo_prints.py), [party plans](../scripts/r37_party_prints.py), [sampling](../scripts/r37_cargo_draws.py) and [the pinned captures](../tests/fixtures/r37_prints/README.md).

| Panel | Original supported / expected clear | Correct abstentions | Wrong alternatives caught | Registered lines | All checks |
|---|---:|---:|---:|---:|---:|
| Re-expressed Stage 2 controls | 30/30 | 3/3 | 40/40 | 1,517/1,521 | 24/33 |
| Boxed section replacements | 9/9 | — | 15/15 | 125/125 | 9/9 |
| Cargo stress plans | 9/9 | 1/1 | 9/9 | 685/695 | 0/10 |
| Party owner and reference variants | 8/8 | 1/1 | 11/11 | 485/486 | 8/9 |
| Continuous party text | 6/9 | — | 27/27 | 468/480 | 0/9 |
| First draw, ordinary columns | 28/29 | — | 68/70 | 1,118/1,138 | 12/29 |
| First draw, protected counts | 29/29 | — | 70/70 | 1,110/1,130 | 13/29 |
| Second draw, ordinary columns | 102/103 | — | 236/238 | 4,200/4,299 | 36/103 |
| Second draw, protected counts | 103/103 | — | 238/238 | 4,190/4,289 | 36/103 |

All 334 layouts fit. All 400 digital pages passed the revised physical audit for their marked fragments and all inputs stayed within budget. The first archive contains 128 captures, 152 pages, 5,575 fragments, 5,508 exact registrations and 50,066 tokens. The second contains 206 captures, 248 pages, 8,588 fragments, 8,390 exact registrations and 75,324 tokens. Pairs and siblings share parents. These are counts of tests, not independent samples for inference. Both valid permutations of complete typed party ID pairs passed, one in the first control panel and one in the owner panel. They are excluded from the wrong-alternative column.

### Boxed comparison

The original controls remain frozen. Rechecking the original nine OCR records under v2 still supports **zero** complete allocation proposals. For example, an equipment ID fuses with 13 CARTONS and a package noun breaks into CARTO and NS. In another case the old compiler chose a single package noun across different units. In the resumed case it scheduled a rider while leaving the second equipment declaration on the cover.

The [paired adapter](../scripts/probe_r37_prints.py) first verifies the archived HTML hashes. It preserves surrounding CSS and markup while replacing the cargo heading and body at x 7.07–93.33% and y 41.68–74.07% of the cover. For the resumed case it replaces the generic rider body too. The replacement explicitly authors the rows, competing measures, captions and package levels. The neighboring movement, weight, tax and volume cues inside the intervention also differ. This is a feasibility demonstration for the entire section. It cannot attribute recovery to one CSS property. The 125 registered runs belong to those sections. Surrounding text remains in the OCR input and was not exhaustively audited for invariance here.

Rows, reversed and exchanged counts, nested packages, mixed units, partial allocation, totals without rows, rows without a total and a resumed declaration all passed. In the mixed case we additionally confirmed the recovered carton and pallet owners. The R35 projection alone cannot express the row-level family distinction in this example. The extra check is necessary. For the resumed case, the two owners are recovered on pages zero and one. The 15 wrong alternatives were scored on each replacement's unchanged OCR. The original Stage 2 boxed report compared originals only.

### Continuation and party challenges

- Four of the ten cargo plans use a 16-row manifest. Overflow moved the last seven rows to the rider after nine on the cover. The same mechanism supports requested breaks. Disputed repeats remain unresolved. The stress panel has no strict passes because neighboring printed runs also matter to that statistic. It would be misleading to count it as ten accepted training bills.
- Nine party variants of a common UAE example cross real second identifiers, repetitions, typed pair order, owner transfer, a booking rival, agent occupancy and an unrelated office. The valid permutation is preserved. These are related interventions on a common design.
- The second party parent carries one continuous 56-alphanumeric-character shipper name. Widths 65, 95 and 133 mm produce 18+24+14, 32+24 and 56 alphanumeric characters per line. The address occupies three, two and two lines. No break index enters the text. Reversing the panels, moving them lower and moving the whole panel to the next page test the boundary. Requested and overflow-triggered versions of that move produced identical raster hashes.
- All nine wrapped shippers were recovered. Three consignee addresses genuinely differ after OCR. `AL QUOZ` was read as `AL OUOZ` in the narrow, equal and narrow agent variants. A verifier must not use the target to change the observed letter. Other exact-registration failures include spacing at the TRN. All 27 negative variants were caught. No natural break distribution or real name transfer has been demonstrated.

### A second sample with the same width intervention

Each seed is attempted once. Eligibility is decided using the sampler before printing. Only the single-item, single-level allocation projection with resolvable count wording is covered here. The seeded examples use a limited family of forms, route and carrier neighbors, seals, competing measures, a four-row cover allocation convention and repeatable headings. The [ledger](r37-stage-3-rendering-20261219/measurements.json) includes the excluded draws.

| Attempt disposition | 49,370,000 through 49,370,063 | 68,370,000 through 68,370,255 |
|---|---:|---:|
| Outside UAE corridor or destination | 22 | 98 |
| No equipment | 8 | 24 |
| Multiple package levels | 1 | 17 |
| No countable closed family | 1 | 12 |
| No declared quantity | 3 | 2 |
| Eligible | 29 | 103 |
| Of eligible, equal / rows only / total only | 26 / 3 / 0 | 96 / 4 / 3 |

The treatment sets the same intrinsic minimum-width constraint on cells carrying a row count in every relevant plan. It does not branch on wording or observed OCR. Compare the roster, raster hashes, line ranges and span bindings. Eight FIBREBOARD CARTONS occurrences wrapped in one first-draw bill. Ten SUPER BULK BAGS occurrences wrapped in one second-draw bill. Exactly those two bills changed rasters, one per cohort. Typed count bindings changed from 85/101 to 93/93 and from 348/368 to 358/358. The denominators are printed line fragments and shrink as the breaks disappear. The ordinary arms missed a deletion and a swap in each affected bill. The protected arms caught them. The small number of affected parents makes a large population effect an unsupported conclusion.

There is a useful diagnostic inside the strict failures. On the first protected arm 19 of 20 unmatched lines had exactly one OCR region centered inside their printed rectangle and equal strings after removing whitespace. One carrier name lost a terminal period. On the second arm the same whitespace comparison accounts for 99/99 unmatched lines, including 57 bill-number runs. To reproduce, for each unmatched run on its own page, take only OCR boxes whose center is strictly inside its normalized rectangle, require one such box, and compare `"".join(text.split())` in both directions. No fuzzy matching or scope inference was used. This is a description of mismatches, **not** permission to strip spaces from addresses, company names or identifiers. The registrar and acceptance statistic retain exact text.

### Two corrections prompted by the replication

1. **Independent allocation recovery.** The seal `CEXZ363196` beside `969 CARTONS` formed a plausible equipment ID when the recognizer joined the first digit of the count to the seal. The text was in two disjoint cells with unambiguous and different headers. [Recovery](../src/document_ocr/synthesis/evidence/allocation.py) now disallows only that cross-cell reading under explicit disjoint seal and package columns. Genuine split IDs, missing cues and overlapping columns have separate controls. In 1,047 replays (713 archived plus 334 captures), only the two arms of this shipment changed. Before this correction, second-draw support was 101/103 and 102/103. Afterwards it was 102/103 and 103/103. This change belongs to the verifier, not the width treatment.
2. **PDF audit calibration.** PDFium can expose a printed trailing hyphen as U+0002 with its hyphen flag set. Another discrepancy came from comparing glyph advances to a rounded physical page extent. Use the actual flag, ink and intended literal, and compare the advance in the CSS paper coordinate system. The one-CSS-pixel tolerance stays fixed. Missing flags, missing glyphs, substituted slash or en dash, and errors just outside tolerance still fail. A fresh CPU print reproduced all 334 placement receipts and all 400 raster digests byte for byte. Of 14,163 fragments only ten text and six position decisions changed, eight distinct lines in seven bills across both arms. Both arms rose from 96/103 to 103/103 physical passes. The updated archive carries the new PDF checks with the same raster-bound native observations.

The second panel tested the fixed width intervention on new seeds. It was subsequently used to diagnose both measuring instruments. Its final figures therefore describe a regression panel. A further untouched family is needed for an unbiased estimate.

## Ordinary generation and physical fit

[Per-cover and per-rider measurements](r37-stage-3-rendering-20261219/physical.json) contain compact anonymous arrays with column definitions. The reconstruction index and zero-based page within a bill link both arms. Coordinates are fractions of the physical page, rounded to six decimals in the file. The diagnostic work used local trusted HTML only. The large paired CPU experiments were run during development with the previous renderer retained locally. They are historical measurements. The portable 16-pair capture below preserves both inputs for repeatable comparison without those worktrees.

### Jinja first pages

**Diagnosis.** The layout hull stores normalized extrema. Converting to fixed A4 margins and sizing the sheet for 297 mm of height fails on the variable paper actually emitted. A template can then lose lines at its own clipping ancestors even when the page itself is large enough. A rotated stamp with a zero-width anchor introduced another independent source of loss. Some forms also retain their own order regardless of the Flow slot proposal.

**Change.** [Physical effects](../src/document_ocr/synthesis/direct_layout/engines/physical_effects.py), [the engine bundle](../src/document_ocr/synthesis/direct_layout/engines/bundle.py) and [Jinja emission](../src/document_ocr/synthesis/direct_layout/engines/jinja_template_engine.py) carry real dimensions through margin conversion and sheet construction. The flowing table, boutique and overlay paths also receive the correct dimensions. [Engine names](../src/document_ocr/synthesis/direct_layout/engine_names.py) are shared with the lightweight Paddle interpreter. [The runner](../scripts/run_pillar1_validation_batch.py) applies print media, awaits fonts, measures and prints the **same** loaded page. [The Jinja fit step](../src/document_ocr/synthesis/direct_layout/jinja_bounds.py) inspects line rectangles and clipping ancestors, records requested and realized geometry and reflows affected flex or table cells. It uses available row gaps before bounded zoom, with the established 6 pt base floor. A rotated stamp must fit its section without colliding with adjacent text. Recheck clipping, visibility, tilt and stamp placement after fitting. Remaining violations are reported. This is separate from the shared engine, which has no zoom repair.

**Paired checks.**

- Start with all 693 archived Jinja attempts identified by the [Stage 1 ledger](r37-synthesis-baseline-20261219/attempts.csv). Verify HTML hashes. Preserve sampled content and margins. Change the old sheet height by actual paper height minus 297 mm, add the measurement marker and identify the existing stamp. Print old and adjusted HTML, alternating arm order. Compare the positive part of the multiset difference between uppercased NFKC alphanumerics in `.jt-sheet.innerText` and page-one PDFium text. An extra letter cannot cancel a different missing letter. Count and dimensions of physical pages stayed fixed. The previous fully below-page finding on 40/576 training bills measured a narrower event.
- 156/693 had deficits totaling 15,409 characters, including 120/576 training covers with 8,567 missing. All measured deficits fell to zero. A decorative watermark outside the sheet can bleed. These counts do not test reading order, duplicate ownership, invisible-but-selectable ink or OCR. Holding the archived margin sampling fixed isolates the fit change.
- Regenerate 96 documents from seed 9,501,170 with carrier ratio 0.5 and brand swap probability 0.15, without the linguistic pass. The 203-page draw includes 92 Jinja covers. On the same current markup, 16/92 lost 844 characters before measured fitting, zero after it. Adding the assignment metadata later changed zero of 96 HTML files.
- Slot exchange remains weak. In the fixed-form probe 73/92 HTML outputs were byte-identical after exchange and 52/52 identifiable shipper/consignee orders stayed fixed. A planner must know which placements a form actually permits. The other first-page engines still showed clipping in separate 30-case checks (overlay 2, boutique 18, flowing 3). The dimension fix does not certify those engines. They need separate fit support before broadening coverage.

### Flow continuations

**Diagnosis.** The right and bottom values encode the opposite edges of the observed ink hull. The renderer treated them as insets, clamped the result and independently fixed header, body and footer. Body height, signature presence and printed text extent then diverged from the proposed layout. Treating the bottom of observed text as a hard lower limit on usable space would also truncate denser content.

[The continuation renderer](../src/document_ocr/synthesis/direct_layout/flow_continuation_renderer.py) uses the explicit end coordinates, keeps the established side/top clearance of 1.4% and lower clearance of 1.8%, projects applicable slots into that frame and lays out header, body and footer in normal flow. The proposed bottom is a preference. Taller text can expand inside the sheet and reclaim leading space. A signature has a measurable slot except on pure legal pages. The [observer](../src/document_ocr/synthesis/direct_layout/continuation_bounds.py) records requested, constrained and realized edges, displacement, body and footer boxes, overhangs and hard violations. Its tolerance on line bounds is half a CSS pixel. A change to a preferred frame inside the printable sheet is distinguishable from losing text beyond the actual boundary.

Use the 427 multipage training reconstructions, fixed archived pre-OCR targets, sampled blueprints and realization seeds (base plus 2,000). The first-page markup was identical **between arms**. These reconstructions do not promise byte identity to the original archive. Compare equal documents and pages, then inspect actual text separately from the outer frame. Chromium measured `Range` rectangles of nonblank text nodes under `.cont-body` on equipment pages, excluding the footer. The occupancy measurement is maximum bottom minus minimum top, divided by page height.

| Measurement | Before | After |
|---|---:|---:|
| Distinct right edges rounded to 0.001 page width, 661 pages | 1 | 167 |
| Revised right edge within 0.001 of constrained proposal | — | 661/661 |
| PDF rightmost text extent between 0.90 and 0.92 | 609 | 82 |
| Pages with off-sheet text | 8 | 0 |
| Body / footer overlaps | 4 | 0 |
| Body overflow | 13 | 0 |
| Active signature slots | 0 | 86 |
| Equipment pages whose body text ends above page midpoint | 238/271 | 219/271 |
| Median equipment body text height | 20.56% | 20.56% |

The probe recorded 67 signature suppressions on legal pages, 131 bottom expansions, seven top recoveries and one preferred overhang inside the hard bounds. The mechanism changes geometry substantially while leaving most equipment bodies short. It has not demonstrated the desired joint distribution of content, positions or occupancy. Neither the old stage-two page prior nor the frozen Flow checkpoints were retrained.

### An assignment failure that fit cannot fix

On the historical reconstruction, the four cargo-related roles account for 420 continuations. Of those, 170 had zero equipment rows, comprising 56 party/cargo, 52 description, 38 mixed and 24 tabular. A genuine description-only page can be valid. A dedicated equipment manifest without equipment cannot fulfill its requested function. The [source role extractor](../src/document_ocr/synthesis/direct_layout/macro_layout/continuation_extractor.py) uses repeated equipment evidence for the dedicated roles. We enforce only the necessary nonempty condition. We do not force a second container or populate blank cells to mimic a frequency.

[The realizer](../src/document_ocr/synthesis/direct_layout/html_realizer.py) now records each effective rider's proposed page, assigned equipment count and spillover after reordering. [Current selection](../scripts/r37_acceptance.py) rejects `container_list` or `tabular_ctr_cargo` with zero assigned rows as `empty_equipment_manifest:page:N` (human page number). The separate [fit validator](../src/document_ocr/synthesis/evidence/fit.py) and [lineage checks](../src/document_ocr/synthesis/evidence/lineage.py) check required receipt membership, dimensions and internal consistency through capture. A missing or malformed required receipt raises an error. A well-formed measured physical failure excludes the attempt with a page and kind. Existing archived inputs without the protocol cannot acquire a retrospective fit claim. Fresh production requires the protocol. A reused PNG cannot supply a missing print observation.

**Yield and selection risk.** Applying the assignment condition alone to the reconstruction identifies 24 distinct bills out of 624, including 14 singleton, three two-container, three zero-container, three four-container and one five-container bills. This is exposure to potential exclusion, before overlapping rejection criteria. On the 96 fresh draws one assignment failed and 95 passed this check. There were also two nominal legal and two freight pages with assigned equipment. The dispatch can follow the content instead of the requested role. The check neither proves that assigned rows survived nor validates arbitrary generic continuations. A planner that negotiates page function with actual unplaced content is needed. Simply resampling until passing can underrepresent short shipments.

### Matched operational OCR panel

[The paired audit](../scripts/audit_r37_fit_pairs.py) freezes deliberately selected synthetic cases with production HTML and proposed targets. Compare Jinja fit off versus on, and matched-cover old versus revised continuations. It does not repair labels, apply production selection or use the new authored test layout. All 32 PDFs matched on rerender after removing timestamps. All 64 raster hashes reproduced. Fourteen control rasters were identical across arms. Score per-page word multiplicity against all authored DOM text nodes, including clipped words, after rebuilding the bounded observation. No input overflow or truncation occurred. The intervention groups are kept separate.

| Group | Bills | Affected or control pages | PDF alphanumeric deficit | Bounded word matches |
|---|---:|---:|---:|---:|
| Edited Jinja | 7 | 7 | 414 → 0 | 3,610 → 3,719 of 3,752 |
| Jinja control | 1 | 1 | 0 → 0 | 532 → 532 of 534 |
| Same-content continuation | 6 | 9 | 1,198 → 0 | 7,866 → 8,088 of 8,103 |
| Signature / content change | 2 | 2 | 0 → 0 | 861/868 → 850/850 |

One legal continuation gained 223 words, leaving a net change of −1 on the other comparable pages. Avoid interpreting that aggregate as stronger cargo supervision. The last row changes the denominator and is excluded from the fixed-content effect. The physical checks show no remaining fit rejection here. The three dedicated empty assignments (0022, 0041 and 0125) still lack the equipment on the rider. The audit's physical rejection counter excludes the separate assignment policy.

**Regression investigation.** Seven populated leaves became unresolved after reflow under the earlier reader. The actual evidence survived. A compact `NOTIFYPARTY` caption disconnected the notify reference and a consignee email, a merged POL/POD line obscured both port names and countries, and one B/L repeat disappeared while corroboration remained. [Party recovery](../src/document_ocr/synthesis/evidence/parties.py) and [core recovery](../src/document_ocr/synthesis/evidence/core.py) now handle these sequences with independent owner, caption and repetition constraints. Wrapped uncaptioned names require a synchronized header and positive name/address structure. The voyage O/0 disagreement and phone/fax ambiguity remain unresolved. All seven losses recovered, and two other populated leaves (marks and shipper address on Jinja 0052) gained support. Across 14 targeted schema-valid corruptions there were zero false supports. The invented email is allowed to remain unresolved. The 16 bills remain 12 review and four conflict in both arms. Nothing here justifies changing their labels.

## Separating generator failures from reader failures

[Geometry replay](../scripts/audit_r37_allocation_geometry.py) uses the frozen [183-pair cohort](r37-stage-3-rendering-20261219/cohort.json) from the Stage 2 training decisions, with anonymous indices and file digests. The [summary](r37-stage-3-rendering-20261219/summary.json) retains the original outcomes, geometry digest and instrument versions. The archived training file SHA-256 begins `d6061905` and the original decisions digest begins `e185675b`. A fresh Chromium print of verified archived HTML provides the geometry. Original saved OCR supplies the rectangles in the bounded input. The original raster was unavailable. Overlap with the fresh PDF is corroboration, never proof that every historical pixel survived.

All 366 changed placements had corresponding authored declarations and replayed PDF glyphs. In the 76 completely undecided swaps, 145/152 had both centers inside the corresponding OCR spans, five more overlapped and two did not register. Among stacked-only placements the original reader distinguished 0/150. Elsewhere it distinguished 190/216. For the 64 comparable counts between owner IDs in unresolved swaps, nearest vertical distance favored the wrong owner in 44 printed examples and 41 OCR examples. Matching by nearest number would manufacture confident wrong answers.

[The revised allocation reader](../src/document_ocr/synthesis/evidence/allocation.py) requires a compatible aligned heading and explicit equipment anchors, adjacent repeated blocks, continuity within a column and type-consistent declarations. It stops at scope changes or rival amounts. It separately handles same-baseline nested declarations joined by ON, IN or OF and guards the seal boundary. No inferred remainder, corrected ID or hidden total enters the result. [Tests](../tests/test_r37_spatial_allocations.py) change scale, order, competing numbers, caption, continuity, page and package relations.

| Changed count decisions | Training before | Training after | Synthetic holdout before | Synthetic holdout after |
|---|---:|---:|---:|---:|
| Both were supported and both became contradicted | 83 | 116 | 10 | 13 |
| Only one changed that way | 24 | 46 | 2 | 5 |
| Neither demonstrated the distinction | 76 | 21 | 9 | 3 |

This adds 88 demonstrated paths on training controls, from 190 to 278 of 366. Geometry overlap corroborated 87 of the additions. One small spatial discrepancy needs review. The extra one-sided cases matter. There are still 46 one-sided swaps plus 21 fully undecided. In the latter 42 paths, investigation found 20 uncertain IDs, ten missing count readings, eight ambiguous owners and four competing readings. These are diagnostic categories. No independent adjudicator assigned ground truth to disputed rows.

Across the whole 624, allocation **findings** changed from 5,140 to 5,668 supported, 1,988 to 1,506 unresolved and 42 to 43 contradicted. Counts of findings can change when additional declarations become interpretable. One additional bill, P1_0283, has a package-family conflict involving PKGS. Review it against the proposed wording and policy before any correction. Removing a parent or the last link still produced the expected structural rejections on 276/276 training and 33/33 holdout controls each. Historical core, party, field and equipment aggregate check counts were unchanged. Both real cohorts' allocation totals also stayed fixed.

### Strict replay with unchanged input file digests

[Updated coverage](r37-stage-3-rendering-20261219/coverage.json) preserves the [earlier coverage](r37-stage-2-evidence-20261219/coverage.json) counting conventions, path totals, verifier scope and source hashes. Each audit used `--require-complete`. Exit 2 is the expected negative release decision on each cohort. Zero source truncations were recorded. Membership overlaps between the raw and accepted cohorts.

| Panel | Documents | Review | Conflict | Schema error | Fully verified |
|---|---:|---:|---:|---:|---:|
| Raw post-OCR archive | 760 | 716 | 43 | 1 | 0 |
| Historical synthetic train | 624 | 599 | 25 | 0 | 0 |
| Historical synthetic holdout | 89 | 79 | 10 | 0 | 0 |
| Real validation | 60 | 48 | 12 | 0 | 0 |
| Real extension | 89 | 74 | 15 | 0 | 0 |

The dispositions characterize audit coverage on existing targets. Conflict is a request to check scope, transcription and policy. It is not a label-error estimate. A production corpus of newly generated full bills has yet to be measured with this matrix. On training, 14 populated paths have no positive support. The description has 19 supported, 601 unresolved and one conflict among 621 populated occurrences. On real validation plus extension there are 148 unresolved descriptions among 148 present. The extreme gap makes multiline interpretation the priority for better measurement. It does not show that description text was missing from all those inputs.

## Tests, resource cost and reproducibility

The measurements are local on this checkout with Chromium 159.0.8154.58 and PDFium via pypdfium2 5.12.1. Timings across different rows of this table cover different scopes. Peak process RSS is in KiB unless otherwise specified. Traced Python bytes, per-process RSS and sampled browser proportional memory are not interchangeable. Wall measurements include local contention. No claim is made for end-to-end high-concurrency throughput.

| Workload | Before | After or single cost | Interpretation |
|---|---:|---:|---|
| Jinja paired printing, 693 documents per arm | 27.687 s | 28.786 s | +1.59 ms per document, combined peak RSS 214,768. Includes real print checks. |
| Continuation print, 427 documents per arm | 19.721 s | 20.322 s | +1.41 ms per document, sampled browser peak 388.80 → 389.40 MiB. |
| Continuation CPU generation over 661 pages | 44.105 ms | 45.143 ms | Roughly one additional millisecond for all pages. |
| CDP message masking, representative HTML / measurement JS | 0.874 / 0.350 ms | 0.007 / 0.003 ms | Vectorized mask, with length, mask offset and tail tests. |
| Receipt summary and rejection checks, 785 Jinja receipts | 1.19 ms | 19.54 ms | About 23 microseconds added per receipt. RSS 24,656 → 25,832. |
| Assembly microbenchmark | 177.85 µs | 177.37 µs | No material change on that input. |
| Historical allocation check, 624 predecoded | 580.6 ms | 542.3 ms | Traced peak increased by about 6.7 KB. |
| Seal-boundary replay, 1,047 inputs | 631 ms | 625 ms | Two changed observations of one shipment. |
| Core check, 624 predecoded | 704.7 ms | 681.3 ms | +234 traced bytes on 80 records. |
| Party check, 862 predecoded | 2.020–2.702 s | 1.982–2.615 s | Overlapping ranges. Combined traced allocation increased by about 1.25 MiB. |
| PDF audit calibration, 42 bills and 47 pages | 819.08 ms | 817.35 ms | Six alternating pairs, RSS 100,144 → 99,888. |
| Historical swap geometry, ledger / frozen cohort | 19.76 s | 17.58 s | Same output bytes, about 1.14 GiB RSS each. |
| Pilot capture and original offline audit | — | 100.60 s and 6.44 s | RSS 3,884,392 and 1,186,188. |
| Second capture and original offline audit | — | 144.33 s and 6.76 s | RSS 3,261,792 and 1,186,480. Subsequent CPU PDF calibration separate. |
| Production pairs, prepare / OCR / bounded score | — | 15.46 / 89.59 / 6.67 s | RSS 369,180 / 3,839,924 / 1,202,432. |

A small print-only slowdown is visible. The added measurements require the live DOM before print. In the end-to-end check the worker reported 1.17–1.42 s per OCR page before startup and orchestration. The extra 1–2 ms per document is small on this workload. The controlled per-glyph checks are kept off the production path. Do not extrapolate the print comparison into a throughput improvement.

**Final integration.** With the source frozen, generated two SFT and two RL proposals (eight total pages), selected one candidate per split, wrote the config and verified the builder resume. Fresh build 67.86 s, RSS 3,212,652. Resume 2.75 s, RSS 145,900. All 22 file sizes and modification times matched, and the resume validated both shards. Validation digest `7ffb0a70…` stayed fixed. The SFT candidate (`809c16ad…`) returned review under strict v2. These small artifacts are for a smoke test only.

The combined suite passed **1,205 tests** in 264.45 s (266.80 s elapsed, peak RSS 1,501,384 KiB). Fifteen warnings concern fork from multithreaded processes and PEFT EVA memory options. This covers the relevant suites listed in [the replay guide](../tests/fixtures/r37_prints/README.md), including the small CPU Flow unit test. The scope excludes unrelated repository tests. Ruff passed on the new print, evidence and audit files and R37 tests. A changed-line scan found no new errors in the modified older files. Mypy passed on the selected print modules, seeded generators, evidence, selection and replay test using separate invocations for package and standalone script import roots. `git diff --check` passed. The validator tests include corrupted receipts with recomputed hashes, independently invalid geometry and semantics, measurement failures and impossible fits. The older resumed shell is retained by digest, with a second explicit check on the new compiler output.

## What should happen next

1. **Finish the controlled transition to full bills.** Bind the original transaction facts to concrete mentions, including descriptions, marks, references, party text and repeated declarations. Carry unplaced groups forward with their owner, unit, package level and reason. A dedicated manifest needs actual assignments. A description-only continuation needs a specific unplaced description. Let measured demand, actual preceding-page state and feasible writable regions drive page count. Permit stopping instead of filling an unused rider with legal boilerplate. Track unsupported form constraints explicitly and measure losses on rejected attempts too.
2. **Make multiline evaluation independent.** For the same facts, vary indentation, widths, interleaved captions, adjacent offices, interrupted descriptions and page boundaries. Compare registered text with the OCR-only reconstruction, including rival owners and repeated declarations. Keep exact, approved formatting equivalence, genuine OCR substitution, omission and ambiguity separate. Preserve letter changes as observations. Require tests with a distractor moved across a boundary and a justified absence. Start with the known contaminated description and the actual address substitutions. Establish blind adjudication of disputed and rejected cases before using the scores to optimize the generator.
3. **Retest on untouched parents, forms and capture regimes.** Include multi-level, multi-item, no-equipment, rare fields and materially empty cases. Hold out entire form families. Test digital and degraded scans independently. Extend both families across the ordinary engines and compare source, printed, observed, supported and retained distributions. Measure the UAE mixture and a separate real diagnostic mixture. Do not force them to match on geography. Report the yield by requested role and shipment size so rejection cannot make diversity look better.
4. **Only then use model comparisons to allocate the next budget.** Repeat the [real neighborhood protocol](r37-model-input-realism-2026-12-19.md) on comparable full inputs. Isolate a feasible reference plan from sampled plans using identical geometry, then compare fixed plans with sampled geometry. The [Flow experiment design](r37-flow-architecture-and-reprocessing-2026-12-19.md) remains open to rebuilt source supervision and either joint or modular models. Current evidence shows both ignored controls and missing content demand. Retraining a layout model cannot repair rows that were never assigned or inputs that the renderer ignores.
5. **Use matched small SFT runs as the transfer test.** Freeze shipment parents, real evaluation, initialization, token exposure, decoding, selection and scoring. Compare common R34v2 fields and expanded R35 fields separately, with paired uncertainty, rare and empty-case errors and costs. The two controlled families alone cannot justify that run. Preserve a new independent real test for final selection where feasible.

The targeted Stage 3 experiment is complete. The [full stage exit](r37-synthesis-development-plan-2026-12-19.md#3-faithful-rendering) stays open alongside the remaining Stage 2 work. In particular we have not established ordinary full-bill support across engines, natural variation in wrapping and occupancy, independence of the held-out forms, or model transfer.
