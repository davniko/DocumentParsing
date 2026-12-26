# R37 · What the new layout and Clerk tools can teach Flow V7

23 December 2026 · Readiness audit and update to the dataset processing plan

**Decision.** Keep the [December 22 selection](r37-generator-source-selection-2026-12-22.md). Start the next stage with split isolation, recovery of the original evidence and a calibrated labeling pilot. The layout reader looks promising enough to pilot with DeepSeek V4.1 Flash 1214. Bulk promotion of its output to gold or training Flow on the current pilot files would be premature.

The key question for a field on a form is **what should stay in place when a different shipment is entered?** Counting OCR boxes cannot answer it. A printed “B/L No.” and the number beside it can form one OCR detection, yet the label must stay and the number must change. We now have a way to check many of those decisions independently.

* The original R30 Paddle records match **830/830 selected pages** from the 442 historical gold-tagged files. They include edit evidence that locates original text before anonymization.
* In the earlier cell parser, **77 of 346 independently located identifier-bearing OCR lines** had been assigned only to fixed material. A second check that also requires the original identifier in the older target finds **33 of 297** such lines. These are positive controls for contamination of the printed form.
* On the common subset, the old parser assigned **6/30** entirely to fixed material. The new DeepSeek reader assigned **28 to entered text and two to mixed text**. These are 30 lines across 11 faces. Correctly flagging the presence of entered text is only the first test.
* The new renderer has useful fidelity results for replaying known first-page text positions. **The latest three writer outputs scored 52/52 selected values before rendering. Seven disappeared from the saved PDFs.** I traced the loss to the experimental placement code before OCR. See §4. The proposed full-document reconstruction test remains open.

This is a read-only investigation of the selected corpus, prior evidence and concurrently produced experiments. No labels or manifests were edited. No new model requests, training or external document transfers were initiated by this audit. The [input fingerprints](r37-v7-supervision-inputs-2026-12-23.json) identify the versions examined. External scratch programs and reports were moving during the investigation. Historical experiments and current library code are distinguished throughout.

## 1. What exists today

| Component | Available evidence | Use in dataset preparation |
|---|---|---|
| Source selection | 2,102 whole-bill candidates, 273 page-only starts, 27 fixed-only pages from 20 files. 4,508 primary observations overall. | Keep permissions and ordered occurrences. 534 whole-bill candidates remain unassigned. No training approvals. |
| V7 architecture | External `flow_v7_first_principles_blueprint.md`, especially sections 2–5. | Defines candidate projections for the form, compatible shipment and Clerk. Several details are hypotheses to test. No integrated V7 compiler or fitted V7 generator was found in the repository at inspection. |
| Layout tools | Earlier 131-face cell parser, 24-page PaddleX and vision comparisons, six-page variants, ink-edge diagnostic, new 24-page DeepSeek results and six-page refinement. | Supply proposals and independent physical observations. No complete implementation of the combined snap, ownership, layer and validation path was found. |
| Rendering | Scratch first-page benchmark and the newer [vector PDF package](../src/document_ocr/synthesis/vector_pdf/). | Test reconstruction and detect unrepresentable examples. The drawing defaults are generation choices. They cannot establish source labels. |
| Clerk | A 280-document census, 12-page dissection and two rounds of three synthetic writer examples. | Identify phenomena to label and failure tests. No certified per-fact ownership, placement or page allocation dataset was produced by these probes. |

The old [rebuild plan](r37-v62-training-data-audit-and-rebuild-2026-12-22.md) and [model contracts](r37-v62-data-audit-20261222/model-data-contracts.md) still describe useful evidence. **The numbering has changed.** V6.2 Stage 2A referred to style. Proposed V7 2A is a structured-cell router and local placer. Style is now a separate document-level construct with local exceptions. The blank form must describe the geometry and printed material together. A historical projection can be compared against that evidence, never assumed to equal it.

## 2. Recover supervision in the correct document version

### The cross-version failure is still present in the new probes

The pilot manifest builder (`scratch/build_step1_24doc_manifest.py`, lines 49–68, 96–113 and 148–163) combines real rendered pages and native Paddle OCR with targets from R34 `real-train.jsonl`. Those targets belong to the anonymized records. I checked the actual target objects and source lookup. All **13** populated targets in the 24-page panel equal the R34 targets. The report describes 12 gold pages and the scripts refer to R35. There is no independent line-level gold annotation in this join.

On those 13 faces, 12 of 13 target bill numbers occur in an individual attached R34 OCR region, versus one on the raw page. For equipment the comparison is 16 versus zero out of 38. For seals it is 14 versus zero out of 39. Some values appear only on later pages, so the cover-only test is intentionally limited. The [previous audit](r37-v62-data-audit-20261222/clerk.md) identified the same failure in the older compiler.

I repeated the comparison across **all primary pages of the 442 selected historical gold-tagged bills** (393 training, 49 validation). Strip punctuation and case to ASCII alphanumerics, ignore empty needles and test for containment in any single nonblank OCR region in the relevant bill. Count each populated target occurrence, even if a string repeats. Treat each target version separately.

| Identifier | R34 target in attached R34 OCR | Same R34 target in selected raw OCR | Pre-anonymization R27 target in selected raw OCR |
|---|---:|---:|---:|
| Bill number | 432/439 | 1/439 | 349/356 |
| Equipment ID | 918/918 | 0/918 | 908/918 |
| Seal | 976/977 | 0/977 | 956/970 |

R27 lacks some later fields and values. The denominators differ. This is a compatibility check. Short codes can match by chance, punctuation can matter, and values can wrap. The test neither determines ownership nor certifies a field. It **does** explain why a legitimate printed fact could look ungrounded.

Geometry alone cannot reliably bridge the two versions. On the 830 comparable primary pages, 732 had the same nonblank line count as the R34 partner. Only 11 shared the entire ordered nonblank text and box sequence. An exact within-page multiset intersection found 40,285 shared text-and-box pairs among 72,821 nonblank original lines. Reusing the ordinal, even on equal-count pages, is unsafe.

### A verified recovery route

The historical files already contain much of what is needed. The relevant records are private, including historical files located beneath the documentation tree. Keep their contents out of prompts and reports unless separately authorized for a defined use.

1. Join `selection/{train,val}_bills.jsonl` to `baseline/manifest.jsonl` by original SHA. Resolve the archived source document ID, staged digest, original page index and permitted owner. Scope this recovery to the matching bill and permitted occurrences only.
2. Use `docs/analysis/r30-full-rebase-20261102/plan.json` to locate the digest-pinned native record under `artifacts/paddle-migration/r30-full-rebase-20261102/sources/`. The [migration code](../scripts/migrations/rebase_r30_sources.py#L240) shows how the pages, earlier record, privacy plan and native fingerprint were stored. Compare the original or staged source digest, dimensions and **every ordered index, text and bounding box** to the selected observation.
3. For the 442 sources this matched **73,171 native regions, 72,821 nonblank**, across 763 training and 67 validation pages. All 830 selected primary pages matched. Only 417 files had exactly the same page set. Use only the selected intersection for the other 25. Never restore withheld or repeated sheets through a historical path.
4. Resolve the [reviewed replacement spans](../scripts/migrations/rebase_r30_sources.py#L499) from `r30-full-rebase-20261102/staged-real/` or the explicitly marked imported pilot's `r30-pilot-20261102/privacy-proposals/`. Verify the document and native fingerprints, then check every page, region, offset range and expected substring. Keep every occurrence, even when the value repeats. Retain the origin and review status of the evidence.
5. The original targets are in `docs/analysis/r27-real-anonymization-20261016/before/real-train.jsonl`. Use them for a second, version-aware comparison. Later corrections can change target membership, array order and normalization. Never replace a complete R34 answer with a historical R27 answer.

**Measured span recovery.** For each populated R34 bill, equipment or seal target path, require an exact whole-value match to the edit replacement after uppercase ASCII alphanumeric normalization, minimum four characters. Across matching edits require one unique original value formed from the concatenated expected spans in their stored order, also at least four characters. Require one entire occurrence on selected face or rider pages with all offsets verified. Preserve ambiguous and unlocated cases independently.

| R34 paths with an original location proposal | Train | Validation | Combined |
|---|---:|---:|---:|
| Bill number | 350/391 | 44/48 | 394/439 |
| Equipment | 816/856 | 62/62 | 878/918 |
| Seal | 830/899 | 61/78 | 891/977 |
| **Total** | **1,996/2,146** | **167/188** | **2,163/2,334** |

Of 2,163 proposals, 2,016 also agree with the original normalized R27 value at the same target path, 100 lack that path and 47 disagree. Excluding six training seal occurrences with multiple R34 paths for the same value gives **2,010 stronger positive controls**. Checking only the face would miss 242 equipment and 274 seal proposals. A privacy-edit proof establishes a text change at a location. It does not by itself establish the party, cargo row, type or issuance authority. These records are especially useful for locating false static classifications, calibrating entry recognition and prioritizing review.

### What the older parser actually put on the blank

I joined `artifacts/probe1-real-cell-parser-100/parsed_cell_forms_100.jsonl` to the new selection. The file contains 131 historical family picks. Only **120** are selected whole-bill faces. Nine are page-only, one is restricted and one is a leading notice before the selected face.

For those 120, map proof spans to native first-page lines and then to the old parser's five-decimal normalized boxes. Require an edited value corresponding to a same-document R34 bill, equipment or seal value with a digit and at least eight normalized characters, and a different original of length at least eight. Count each native line once. Keep a second subset where that original also appears as the same kind of R27 ID. A caption and a Clerk span sharing a box count as containing entered text.

| Evidence | Identifier-bearing lines | Wholly static or caption only | Faces affected |
|---|---:|---:|---:|
| Replacement proof plus R34 ID | 346 | 77 (75 static, two captions) | 61 |
| Also corroborated by original R27 ID | 297 | 33 (32 static, one caption) | 27 |

This locates a concrete error in the earlier **parser output**. It does not prove that downstream scrubbing preserved those values or that a particular extractor score fell because of them. `scratch/real_cell_form_parser.py:618–650,776–846` uses ledger and heuristic links, then sends unrecognized content to static text if it misses the remaining remark and caption tests. The older [V6.1 compiler](../src/document_ocr/synthesis/flow_v6/corpus_compiler_v61.py#L729) also substitutes a center gutter, seam and footer when hints are missing and chooses among preset footer constructions. An unsupported assignment must carry an unresolved state and a loss mask. It must not turn into evidence that ink belongs to a permanent form.

### Silver can still help

The **1,040 silver-tagged files** supply 1,124 starts. There are 23 files with multiple selected starts. I resolved each stored target once by the baseline file and line pointer and tested the union of its selected primary OCR, keeping the per-start hits for ambiguity checks.

* 308 files use the newer R34v2 silver output. The other 732 come from five earlier sources. All 732 lack populated booking, originals and service mode targets. Among the 308 those fields are populated on 82, 281 and 254 respectively. Missing old coverage cannot teach field absence.
* The corresponding raw single-region checks found 1,013/1,037 bill numbers, 1,961/1,980 equipment IDs and 2,145/2,158 seals. This is strong locator evidence in aggregate. It is not a silver precision estimate.
* In the 23 multi-start files the proposed bill number hit one start in 15 cases, multiple starts in seven and none in one. Never broadcast the file's label to all starts. Preserve source, owner and scope. No historical target should be shown to the blind first reader.

## 3. What the layout toolkit proves

The December 23 `step1_step2_empirical_proof_report.md` is useful for ranking candidates. Its combined-parser claims go further than the artifacts. The older `probe_cell_owned_and_clerk20_gallery.md` and V7 blueprint also describe failures the new tooling aims to address.

### Source coverage and physical routing

The 24-page panel is a development panel. **22** pages match the selected raster bytes and ordered nonblank native IDs, text and boxes. They comprise 17 whole-bill faces, two riders, one terms page and two page-only faces, all historical training. The other two are a road document and an unassigned rider example. Keep them as adverse controls. The prompt names several benchmark forms explicitly. This panel has neither unseen-family acceptance status nor any expansion examples.

I inspected all 4,508 primaries using their own source index. For authorized PDFs I read the selected page with PDFium, counted alphanumeric characters in bounded text and looked for PDF path objects. I did not reopen the mixed parser-conflict PDF. A path can be decoration and a text layer can be invisible or wrong. The 100-character division repeats the earlier inventory diagnostic. It is **not an eligibility filter**.

| Evidence available | PDF path present | No path | Total |
|---|---:|---:|---:|
| At least 100 alphanumeric characters | 1,968 | 274 | 2,242 |
| 1–99 characters | 13 | 28 | 41 |
| No alphanumeric text | 79 | 2,061 | 2,140 |
| Image inputs | — | — | 84 |
| Authorized raster only | — | — | 1 |
| **Total** | | | **4,508** |

**2,266 pages need an equally capable path without substantial embedded text.** The visual route must be first-class. 375 accessible PDF pages have nonzero PDF rotation metadata. Preserve the display transform separately from the 17 reviewed OCR rotations. Fifty-six whole-bill candidates span multiple input categories across primary pages. Route each page independently and reconcile at bill level.

On the 24 benchmark pages PaddleX wired proposals cover a mean 98.5% of centers with tolerance, but only 45.1% have a unique candidate. The union of wired and wireless reaches 99.7% coverage with only 0.7% unique. The OpenCV diagnostic included an over-90%-of-page rectangle on 11 pages. Filtering those rectangles in a sensitivity test changes its mean coverage from about 51.2% to 25.7%. Proposal area and multiplicity matter. A page-sized box can score perfectly on coverage.

The ink diagnostic (`scratch/step1_vlm_lite_and_ink_probe.py`) tests the default Gemini outputs on six pages. It counts edge changes at 0.55 ink coverage. It does not emit a snapped partition or evaluate manually traced wall truth. The reported 66 and 44 changes on G05 and H09 include horizontal sides. They split into 43 vertical plus 23 horizontal and 37 vertical plus seven horizontal respectively. Multiple sides can refer to one wall. The six-page low-reasoning experiment is a separate run. No saved combined low-reasoning, ink, RT-DETR and PDF wall snapping output was found.

### DeepSeek V4.1 Flash 1214 versus the earlier pilot

During this audit a separate benchmark completed using `deepseek/deepseek-v4.1-flash-1214`, high reasoning and a 24,000-token output budget. I read its existing results. All 24 responses succeeded. Summed reported usage cost was **$0.07259**. That is a measurement of one selected panel. It excludes the cost of future crops, retries, multipage analysis and adjudication.

| Recomputed from raw responses on the same 24 pages | Earlier Gemini 3.8 Flash | DeepSeek Flash 1214 |
|---|---:|---:|
| Prompt IDs assigned exactly once | 2,705/2,705 | 2,705/2,705 |
| Proposed regions | 573 | 462 |
| Centers inside with the scorer's ±2.5% page allowance | 2,703 | 2,694 |
| Centers inside without that allowance | 2,690 | 2,677 |
| Entire observed OCR rectangle inside proposed region | 2,541 | 2,569 |
| Pages with at least one partially outside OCR box | 20 | 22 |
| Regions called empty by the scorer | 229 | 165 |
| Regions containing no indexed lines at all | 0 | 0 |
| Entered or mixed predictions on 13 target-bearing pages | 700 | 689 |
| Hits against the old grounder's positive line set | 302/312 | 302/312 |

Both reports give the same 96.92% page-mean proxy, while the readers disagree on **75 line classes on 17 pages**, on page role for three pages, and on whether at least one pair of lines shares a region on 23 pages. They differ on 3,417 unordered same-region line pairs. The layouts can differ in granularity without either being wrong. DeepSeek had 59 overlapping region pairs on 19 pages, including ten pairs exceeding half the smaller area. Distinguish nested groups, stamps, watermarks and legitimate overlay layers before testing planar partitions. Padded OCR boxes, overprints and tilt also make a strict box miss a reason for closer inspection.

The 165 “empty” regions contain static lines. The scorer defines empty as no Clerk or mixed IDs. A caption-only fillable field may indeed be empty. So may an uncaptioned cell missed entirely by OCR. This metric cannot establish recall of either group. The raw proposal schema also lacks general parent-child structure, common wall identifiers, style measurements and actual mixed-line character spans.

**A more informative paired comparison.** On the 12 target-bearing pages which qualify for whole-bill review the original proof test locates 30 identifier-bearing lines on 11 pages. Six were wholly static in the older parser. DeepSeek marks 28 entered and two mixed. The earlier Gemini run did likewise. On the 25 lines also corroborated by R27, the respective wholly static counts are one, zero and zero. This narrow result is encouraging. It leaves mixed-span accuracy, false positives, row relationships and wider generalization unmeasured.

**Negative control.** The script at `scratch/step1_run_vlm_structure.py:276–343` checks recall on the old [grounder's](../src/document_ocr/synthesis/flow_v6/clerk_v2_target_grounder.py#L222) positive subset. I cyclically shifted the 13 targets through all 12 incorrect pairings while keeping pages and cached classifications fixed. The grounder emitted 721 hits over all shifts, far fewer per rotation than 312 on the original pairing. DeepSeek still “matched” **579/721 (80.3%)** and Gemini **580/721 (80.4%)**. These are pooled results on the much smaller wrong-pair positive sets. The real pairing conveys signal, yet this score alone is a poor test of field identity. Require exact typed grounding and negative controls that check the owner.

**Addressing risk.** The pilot filters blank OCR lines, enumerates the result and truncates prompt text at 120 characters. On H09, 88 of 94 prompt positions differ from the native index. Replaying those transformations on the selection would shift **18,844 nonblank positions on 294 pages** and truncate **19,669 lines on 1,775 pages**. There are 1,667 blank detections on 301 pages. This is a potential downstream join failure. The pilot itself consistently uses the filtered list. Persist a reversible request-index map and native offsets. Supply long spans losslessly, splitting requests at explicit offsets if needed.

### Follow-up on six difficult pages

The newer `probe_deepseek_step1_v2_atomic.py` requests separate captioned subcells, stricter non-overlap and a rider distinction, with requested effort `xhigh`. I compared all six saved results against the same six first-run results. Both assign all 585 line IDs exactly once. The request changes several variables together, so no difference can be attributed solely to reasoning effort.

| Same six difficult pages | First DeepSeek run | Refined DeepSeek run |
|---|---:|---:|
| Proposed regions | 85 | 148 |
| Region pairs with any positive intersection | 20 | 4 |
| Pairs with intersection exceeding half the smaller area | 4 | 0 |
| Assigned OCR rectangles extending outside the proposed region | 35 | 50 |
| Of those, H01 and H04 only | 12 | 43 |
| Of those, four remaining pages | 23 | 7 |

H13 changed from cover to rider. The smaller boxes and fewer overlaps warrant using the proposals for topology review. On the tilted and faint pages the new boxes need local registration against visible evidence. This does not establish that the wider boxes were correct. Neither run produced a region with no OCR at all. The function named `audit_ink_edges_all_24` in this particular follow-up counts predicted border flags for **five** selected examples. It does not read pixels. Use the independent image evidence in a separate check.

## 4. The Clerk evidence needs a different denominator

### Which lines came from shipment facts?

The Step 3 report runs two distinct studies. The census in `scratch/step3_clerk_full_corpus_dissection.py:82–112` combines **131 R34 real-training examples with their attached text** and **149 R35 validation examples** (60 Val, 89 Ext). The latter include controls and stress cases. Preserve this as historical diagnostic work. Exclude these controls from fitting, prompt calibration, style priors, examples and thresholds. The 280 are neither a random sample of the selection nor a training cohort.

The 12-page dissection reuses the first pilot. Eight pages have a target, four have none. This explains the two apparently conflicting results.

| Question on this subset | Actual ratio |
|---|---:|
| Of the 181 lines the grounder marked positive, how many did the visual reader consider entered or mixed? | 177/181 |
| Of the 385 lines the reader considered entered or mixed on these eight pages, how many were marked by the grounder? | 177/385 |
| Same latter question in cargo on these eight pages | 57/142 |

The four pages without targets add another 140 predicted cargo lines. They cannot supply negatives. Even among the eight, the remaining 208 lines could be unmodeled facts, mismatched versions, wrapped mentions, contextual text, mistaken ownership or a reader error. Calling them all derived text would silently teach a false class. Record a span with unknown semantic origin and then resolve it against the correct source.

Three further limitations affect a learned style distribution.

* The phrase search around lines 224–238 looks for “to order” on the page. A clause, an endorsement or a named consignee can share the page. The 116 observations flagged against non-negotiability require context. They are not 116 adjudicated errors.
* Broad position bands around lines 290–310 do not identify a destination cell. Observe the actual enclosing element, alternative homes, neighboring captions, continuation and owning party first.
* The container layout census around lines 320–350 reads `sealNumbers`. All 375 seal-bearing R35 equipment rows use `seals[].sealNumber`. The “stacked” branch uses short text and position without checking a next-line link. Replaying the census yielded the 155 reported stacked examples. Checking the R35 values revealed **13 putative stacked and 22 separate-column examples with a seal on the ID line**. Same-line occurrence alone cannot assign a particular seal to a container. The separate [target grounder](../src/document_ocr/synthesis/flow_v6/clerk_v2_target_grounder.py#L474) recognizes both schemas. Its heuristic matches still require independent ownership checks.

### Writing the values back

The first `scratch/probe_deepseek_clerk_writer_3doc.py` uses slots from the earlier Gemini read, three supplied styles and three synthetic R35 targets with one container and one goods item apiece. It is an experiment in writing, separate from using DeepSeek to extract training labels. The 100% measure covers **32/32 selected literals** (12, 10, 10) in normalized concatenated output. It does not check the location, owner, unit, arithmetic, page fit or unsupported additions. The code used the wrong keys for R35 seals and HS codes. Independently I found all three seals and all three HS codes in the output with the same permissive test.

I recomputed `estimate_cell_capacity` from the exact proposed boxes using the pilot's A4 page and 7.5-point font. **Seven of 14 H10 slots had zero estimated line capacity.** The writer promoted each to at least one line. It also raised four H10 widths and one G01 width to at least 12 characters. All seven zero-line slots received content in the first experiment. Two H10 lines exceeded the original width estimate. This proves an override. A bad estimate, OCR ink extent mistaken for free space, or incorrect cell geometry could all explain it. Overrun must be tested on actual ink. No estimate can justify inventing a larger writable area.

### Follow-up writer V2 · a confirmed loss between the response and PDF

The new `scratch/probe_deepseek_clerk_writer_v2.py` improves the request by including caption text and adds seals, HS codes, identifiers and other literals to the checks. It switches the G05 and H10 form proposals to the first DeepSeek run. G01 still uses the earlier Gemini read. None of the three now have zero-line inputs by the same estimator, but the capacity override remains at line 191. The code still uses A4 and one font size for the estimate, while the actual page aspect and drawn font sizes can differ. The writer has a different layout input and prompt, so this is not a controlled comparison of models.

**The saved 100% figures do not survive drawing.** I reconstructed the private writer output using only the slot setup, literal collector and drawing sections of the scratch file (lines 60–107, 171–191 and 246–366 at the recorded digest). No request or resampling was needed. All three reconstructed PDFs matched the saved bytes exactly. I reconciled the multiset of proposed entry lines against the typed drawing operations, verified the number of text operators, and reapplied the probe's normalized literal test to both the full draw list and independent PDFium text extraction. Both methods agree on each missing value.

| Example | Planned entry lines | Lines drawn | Checked literals in plan | Also found in PDF |
|---|---:|---:|---:|---:|
| G01 | 40 | 39 | 21/21 | 21/21 |
| G05 | 41 | 27 | 17/17 | 11/17 |
| H10 | 32 | 25 | 14/14 | 13/14 |
| **Total** | **113** | **91** | **52/52** | **45/52** |

* G01 submitted one structured entry to a cargo region that the drawing loop explicitly skips. The selected literals still passed.
* G05 lost one structured line and 13 cargo lines. The missing literals are the forwarding agent name, container ID, seal, goods description and two HS codes. There are two proposed cargo regions. The code chooses the first and runs a single vertical cursor even for different column hints.
* H10 lost two party lines and five cargo lines. A notify-party ID was among them.
* Every one of the seven missing literals was present in the omitted lines. There were no proposed corner or rider lines in these three outputs. Those paths are untested by these examples. The drawing loop also lacks a complete treatment of mixed caption spans.

The primary loss is in **the experiment's layout adapter before PDF output**. Lines 234–244 score the response first. Lines 290–306 can skip a fill or abandon the rest of a cell. Lines 324–343 can abandon a cargo block on overflow. Lines 362–366 emit one page with validation disabled. The lines also allow overlap. The collector does not enumerate every weight, volume, package, date, address or contact field. The PDF result is therefore still a permissive upper-level check on that subset. Legibility, attribution and OCR survival are separate questions. The sample size is three, so the ratio is not a production error estimate.

For the next dataset stage, require every planned occurrence to resolve to an explicit draw operation, permitted reflow or explained refusal. Resolve all candidate homes and reserve space for actual captions first. Carry excess to a linked continuation when appropriate, or reject the combination as infeasible. A field in a plan that vanishes during rendering is a blocked synthetic sample. It cannot certify the original form reader or supply a negative target to the extractor.

## 5. What the renderer experiment can tell us

There are three different questions. Can a drawing engine reconstruct the OCR appearance of known text at known positions? Did the form reader recover the correct blank and entry geometry? Can a generator make an unseen bill with all facts in the right places? The first test can isolate rendering loss. Only the latter two exercise the proposed supervision.

### Results and scope

The historical scratch code in `step2d_exact_renderer_footprint.py:189–246` takes the real OCR **strings, locations and observed widths** on page zero, chooses among three fonts, renders and runs Paddle. The frame and up to 12 horizontal separators come from OCR positions. This is a useful check on the effect of fonts and horizontal scaling. It bypasses the proposed form and Clerk labels. It also predates the repository package. I found no saved end-to-end rerun of this benchmark using that exact package.

| Historical comparison against a disjoint 74-record reference | 26 features | 174 first-page features |
|---|---:|---:|
| HTML | .7565 | .6879 |
| Vector with natural width | .7215 | .6799 |
| Vector with width matching (B1) | .6199 | .5253 |
| Final footprint replay, arm E | .6321 | .5018 |

These classifier AUCs measure separability on a particular random partition. E's footer score was .5541. Its mean first-page line count was 109.56 versus 112.47 in its own sources. The width intervention has practical value to investigate. The measurements do not show every rendering change helped on every metric. They also do not show how to infer a new line's width before typing different text.

Of 75 candidates 44 are multipage. The evaluator assigns `[pg_o, *rec["pages"][1:]]`. **66 of 141 pages, containing 6,611 of 15,046 source regions, are carried over from real input.** This affects the all-page comparison. The first-page and footer features avoid that specific problem. No claim of whole-document reconstruction, recovery of the original blank or complete survival of labeled facts follows from this experiment.

### A failed control on the paired comparison

I reran the score calculation locally with no OCR service. I concatenated Val then Ext, permuted the 149 indices with NumPy `default_rng(42)`, used the first 74 for the disjoint reference and the remaining 75 for the replay sources. I used [the existing features and scorer](../src/document_ocr/synthesis/direct_layout/realism_audit.py#L100) and the original `cv_auc` in `scratch/step2_renderer_fidelity_bench.py:311–347` (seed 3401).

| Test | 26 features | 174 | Footer |
|---|---:|---:|---:|
| Real 74 vs real 75, reproduced | .46154 | .44716 | .51299 |
| Reported E versus own 75 | .5798 | .1024 | .1969 |
| **Real 75 vs exact copies of themselves**, same evaluator | **.15126** | **.03497** | **.10624** |
| Same copies with ties counted as half wins only | .15070 | .03397 | .10580 |
| Identical copies with paired folds and tie handling, each fold | .50000 | .50000 | .50000 |

The scorer assigns copies to folds independently. For 59/75 pairs, the opposite-label counterpart of a test sample can be in training. In addition, the [rank calculation](../src/document_ocr/synthesis/direct_layout/realism_audit.py#L243) gives 1.0 to an ordered array of 15 negatives followed by 15 positives with all scores equal. Fixing ties alone is insufficient. I grouped each identity before splitting into five folds, fit within each training fold, scored each identical vector once for both labels and gave ties half weight. Chance is recovered. This diagnosis invalidates interpreting the very low own-source AUCs as evidence of success. It does not erase the disjoint comparison. A corrected E estimate requires the individual observations or a replay. Aggregate numbers cannot supply it.

Use paired reconstruction errors for the same document. For discrimination hold out identities, related shipments and form families together, test exact-copy and real-vs-real controls and report uncertainty by group. Use a fresh reserved panel for confirmation. These particular 149 historical examples have already informed development diagnostics.

### Can today's library enforce safe supervision?

* [Text encoding](../src/document_ocr/synthesis/vector_pdf/renderer.py#L54) normalizes punctuation and silently replaces unencodable characters by `?`. Strict CP1252 encoding of the selected nonblank OCR found **1,891 of 455,335 lines on 1,147 pages** with at least one such character. Of those, 1,000 pages belong to 734 whole-bill candidates. Some are OCR noise. Preserve the observed Unicode, distinguish a confirmed glyph from an OCR error, and either prove a suitable font covers it or route the affected render for review. Do not treat these 734 as unusable.
* [Geometry validation](../src/document_ocr/synthesis/vector_pdf/schema.py#L128) checks nominal bounds and certain text-box collisions, with exemptions. It has no test that an actual glyph fits the writable area of its owning cell. [Font metrics](../src/document_ocr/synthesis/vector_pdf/metrics.py) use approximations and clamp horizontal scaling to 65–140%. The requested box does not guarantee the drawn extent.
* In a separate local stress test the 75 first pages were adapted to the library using normalized OCR positions, actual aspects, 595.28-point width, the scratch orientation rule and seed 2026 font and scan draws. **51 passed, 24 raised overlap errors.** On accepted pages an extended canvas at three times scale, preserving original line positions, exposed **22 lines across six pages with ink more than five points beyond the original page edge**. Nineteen Helvetica cases used scaling inside its range. Three Courier cases reached the minimum. The five-point margin isolates clear examples for diagnosis. It is not a proposed acceptance tolerance. No field loss was established by this particular stress test. Raw OCR can overlap legitimately. These counts apply only to the adapter test.

A good replay must account for each required source span at the semantic plan, draw list, visible ink and new OCR stages. Log clipped, omitted, overwritten, unencodable, moved and newly merged material separately. Reject a broken reproduction for that task. Retain the source observation for other valid tasks.

## 6. What to do next, in order

**The next deliverable is an auditable set of real examples showing the form, what was typed, who each entry belongs to and how it occupies space.** It is possible to start this work while the generator design evolves. The evidence should support comparisons of different model designs. There is no reason to repeat generic source filtering or wait for a final neural architecture. There are several prerequisites to trusting labels at scale.

### A. Freeze the population and create the evidence index

1. Read the verified selection, preserve existing exclusions and scope, and isolate the 534 expansion starts before tuning. Resolve the 514 new face files and two separate rider files against groups, families and prior exposures. Carry related files, rescans, variants and attachments together. Keep shipment identity separate from similar stationery. Retain the 132 existing linked components, including links passing through excluded sources. Use the [source decision rules](r37-generator-source-selection-2026-12-22.md#3-leakage-repetition-and-exposure). Reserve new acceptance and transfer populations before learning thresholds, frequencies or prompts.
2. Keep the 4,700 page occurrences in order. Only 4,508 have unique primary observations. Retain sequence references for 160 repeats and 32 protected terms occurrences without importing their artwork. Never let a held owner, a restricted page or an old alias supply a new label through a cross-join. Preserve physical page index, logical order, bill start, source, owner, raw/staged version, transform and permitted region.
3. Build a side table of the R30 span proposals above and the silver candidates **after version and owner checks**. Store historical assertions as separate, private evidence. The first reader must not see the predicted answer. A contradiction is a review item. Prior filenames, ambiguous normalized matches and agreement with an old target are insufficient for promotion. Record the original field schema and missing field coverage.
4. Save the raw raster and native OCR references with hashes and reversible transforms. Preserve original code points, ordered indices, polygons or boxes, confidence where present, text offsets and blank detections. Add PDF glyphs, paths, rules, scan lines and normalized geometry **as separate observations**. Check any PDF text against the visible page. On missing, hidden or inconsistent text use the visual evidence. For the one raster-only case use just the permitted image. Keep contrast corrections, deskew, resolution changes and crop transforms reversible.

The exit test is a reconciled inventory with zero unexplained drops or cross-split imports, lossless address round trips on every primary and explicit statuses for every disputed owner or version. This is the first implementation step. This audit measured the available evidence. Publishing the index remains ahead.

### B. Build a reference and test the reader before broad extraction

Retain the [proposed development design](r37-v62-training-data-audit-and-rebuild-2026-12-22.md#91-what-ran-and-what-still-has-to-run) of 120 groups, 20 per stratum of historical gold, recent silver, older silver, recovered local, new upstream and adverse controls. Assign each group once, honour source permissions and use controls solely to test refusal. Use training/development material. Include full sequences. Deliberately cover the difficult scan, form and packet conditions. Record gaps if independent groups are unavailable. Keep a separate representative acceptance sample and a challenge set. The 24+6 examples here overlap and are already exposed.

Use **DeepSeek V4.1 Flash 1214** for new model judgments, including difficult crops and adjudication proposals. The earlier Gemini observations are historical comparisons. The [vision guide](https://api-docs.deepseek.com/guides/vision/) and [specific route listing](https://openrouter.ai/api/v1/models/deepseek/deepseek-v4.1-flash-1214/endpoints) are capability references. The evidence here is the cached run with page images plus indexed OCR. This workflow requires no assumption that a model can interpret the original PDF directly.

* First request a blind reading of visible page function, logical hierarchy, physical cells including unoccupied ones, printed borders versus inferred boundaries, spans and layers. Provide clean renders, a separately indexed overlay and lossless text with an address map. Inspect original-resolution crops on demand. Retain labels outside the target schema. Distinguish signatures, stamps, watermarks and scan defects.
* Independently measure candidate walls, shared edges, typography and text extents from validated vector data or image structure. Check stroke presence and endpoints in the right coordinate frame. Look for repeated stationary print across independently populated bills of the same training family. Treat repeated party addresses and shipment codes as potential variable content even if the sample never changes. Keep uncertainty where stationery cannot be distinguished from an entry.
* Next resolve mixed text down to spans, entry roles, references, owner, row, alternative homes, interruptions and continuation edges. Show adjacent pages, row/column context and competing captions. Compare to version-checked evidence only after the blind reading. A second request to the same model can reveal disagreement but cannot independently certify a gold set. Use independently checked evidence and blinded visual adjudication for acceptance, including random apparent successes.
* Validate the structured response, request coverage, source identity, coordinates, span disjointness where applicable, actual text, owner and cross-page references before writing any training target. If a reader times out, truncates, omits evidence or changes schema, record an attempt and retry the affected unit with appropriate context. Cache by input bytes, source scope, schema, prompt, model, route, settings, tool version and reading design. A stale PDF or matching filename is insufficient.

For external processing, record the authorized scope, cost, data handling and actual route. The separate scratch requests inspected here do not explicitly require zero retention in their payloads. I could not verify retention from the saved model outputs. That is not evidence that data was retained. The earlier capped 55-page pilot does not establish a corpus-wide approval. Use local measurements for evidence that can be established directly. Do not silently substitute another model, weaken routing requirements or send excluded, protected or out-of-scope material.

### C. Publish verified decisions separately for each model

One underlying observation can support several tasks. Give each field or relation its own applicability, proposed value, source evidence, decision, reason, adjudication version, loss mask and downstream dependencies. Preserve alternatives and separate a source fact, its written mentions, the visible ink and the text recovered by Paddle.

| Consumer under the current V7 proposal | Supervision to recover | Required check |
|---|---|---|
| 1A form topology, subtree recombination or learned generator | Page role, nested groups, atomic cells, spans, optional and repeated areas, side-specific borders, shared wall identities, open space, headers, continuations and reading links | Validate hierarchy and adjacency, count empty and borderless slots independently of OCR. No forced five-zone completion or hidden walls. Preserve exceptions for other architectures. |
| 1B geometry Flow | Measured page aspect, margins, shared vertices, rules, local geometry, caption and obstacle extents, writable areas and measurement uncertainty conditioned on the form | Round-trip coordinates against the visible source, test shared walls and free space. Distinguish inferred whitespace from a drawn line. Do not learn occupied text width as total capacity. |
| 1C fixed print and brand | Fixed captions, artwork, typography, sidebars, legal text, repeated headers and their roles, with mixed spans and provenance | Check blank reconstruction across different entries and screen for surviving private facts. Restrict exact real content to permitted evidence. Reusable synthetic resources need separate clearance. |
| Form and shipment compatibility | Verified type and issuance cues, observed optionality, correlations between form and shipment, alternatives when a field lacks a box, actual page sequence | Use complete verified contexts for prevalence. Resolve contradictions explicitly. A missing dedicated box does not establish missing information. Do not make a phrase match a hard business rule. |
| Clerk style | Joint formatting decisions with applicability, font, date, number and unit conventions, casing, row syntax, alignment and local exceptions | Distinguish issued form style, typed style and acquisition. No invented freight or onboard placement when no mention was found. |
| 2A structured routing and local placement | Fact → occurrence → owner → destination, caption anchor, local offsets, alignment, wrap, allowed alternatives, unboxed routes | Verify the correct party, qualifier and cell. Preserve both genuine repetitions and distinct owners sharing a value. Include negative examples with competing cells. |
| 2B cargo and pagination | Logical items, records, column bindings, row/continuation links, spans, block positions, unit scope, totals, repeated summaries, references, riders and terms | Reconcile physical fragments to logical rows and every page to the bill. Prevent grouping by proximity alone. Do not learn partials as complete page sequences. |
| Rendering and observation | Physical glyph metrics, actual line breaks, margins, orientation, occlusion, scan profile and native OCR correspondence | Reject unsupported characters, clipping and dropped content for the affected use. Check every page through production Paddle and input serialization. |

Only release accepted targets with equal weight regardless of source tag. Unknowns have no loss, never a default class. Withhold an example from any consumer unable to honor the necessary mask. Page-only observations can supply verified local evidence. Fixed-only pages supply no shipment values. Neither establishes commercial frequencies or complete disclosure choices. Version data-derived dictionaries, style distributions, indexes and banks against the same approved training view.


### D. Make review an explicit part of processing

For each decision use a lifecycle such as proposed → verified, sent for review or excluded for this use. Track disposition separately from observed state. In particular distinguish observed value, inspected empty, absent in a complete applicable scope, inapplicable, unreadable, covered, omitted by OCR, evidence missing and conflicting. Close a queue item only with the supporting evidence or a documented limitation on use. A conflict can block one target without blocking an unrelated one.

| Review reason | What goes there | Next evidence or action |
|---|---|---|
| Source identity or version | Mismatched original, stale page, privacy edit ambiguity, multiple starts, wrong owner | Reconcile against selected hashes, edit history and bill context. Block dependent joins. |
| Capture or transcription | Tilt, crops, faded scan, invisible PDF layer, character substitution, truncated context | Compare original display, controlled crops, glyphs and native detection. Preserve unreadable portions. |
| Cell structure or geometry | Combined fields, unclear walls, uncaptioned empty cells, overlapping peers, uncertain writable area | Inspect shared edge evidence, local transforms and comparable permitted forms. Accept separately supported topology. |
| Printed versus entered | Mixed captions, stamps, old IDs on a blank, unclear repeated content | Split at native offsets, compare other filled copies and run the change-of-shipment test. |
| Meaning or ownership | Conflicting references, same string with multiple owners, seal, unit or numeric ambiguity | Re-read the full block and alternatives, then verify instance and role with evidence. |
| Record or sequence | Wrapped rows, missing or competing rider, terms mixed with cargo, deferred or repeated values | Read surrounding pages and verify every link. Limit unsupported examples to observed local facts. |
| Fit or survival | No usable space, omitted fill, broken font, illegible print, lost OCR link | Locate the first failed step. Correct placement, paginate or decline this pairing. Do not edit the source to match it. |
| Technical failure | Timeout, malformed response, wrong indices, stale cache, partial run | Log and replay the affected request after repair. Preserve failed attempts in the denominator. |

Every queue item needs source and split, affected region, evidence pointers, disputed alternatives, dependent consumers, reason, attempt history and a resolution test. Retain all reasons, count unique affected units and show the first failure separately. Recompute dependent labels after corrections. Publish by stratum the eligible count, direct successes, reviewed successes, retained limited uses, unresolved, excluded, technical failures and independent audit results. Sample both passes and refusals. Watch for systematic losses on long bills, scans, uncommon families and expansion material.

**Worked example.** Suppose a caption and container ID share one OCR region. The edit proof locates the ID exactly. A visible rule can support the enclosing geometry. Only the caption belongs on the blank. If the accompanying seal wraps under two nearby rows, retain the two observed strings, mask the assignment and review the table with its header and next page. If a refill drops the seal after the writer emits it, block that synthetic bill and record the lost draw operation. The original source and the verified geometry remain available.

### E. Demonstrate readiness before training

1. **Check the reader** on unexposed groups with independently checked boundaries, mixed spans, positive and negative entries, ownership, empty cells, full records and continuations. Test the wrong shipment, swapped owners, shifted indices, equal-looking values, missing sheets, source-versus-anonymized pairs and omitted responses. Require explicit refusal or detection of false evidence. Measure recall including abstentions and precision among accepted decisions.
2. **Reconstruct known complete bills** from the accepted form and entry descriptions. Compare the original with a replay using the original geometry as a rendering control, then recovered geometry with the same content. Re-render and re-observe every sheet. Track the first divergence for every occurrence. Keep genuine source omissions separate from reconstruction errors.
3. **Change the shipment** on the same form. Check that the fixed layer and obstacles stay unchanged, old entries disappear, new permitted disclosures survive, units and owners agree, long lists paginate, and no fabricated boxes or hidden losses occur. Challenge both compatible and infeasible requests. Reproduce the three writer V2 failures as regression cases.
4. **Review the independent results before scale-up.** Retain the [earlier proposed release criteria](r37-v62-training-data-audit-and-rebuild-2026-12-22.md#92-metrics-and-proposed-release-criteria), including no known unsupported decisions in a released view. Set tolerances from repeat annotations and measured physical precision. The proposed one-sided 95% lower confidence bound of 99% for critical automatic decisions would require 299 independent all-correct trials for one endpoint. Pages within a bill and links on one form are correlated. The 120-group development sample cannot certify this rate. Continue reviewed processing wherever automatic acceptance lacks support.
5. **Only then prepare fitting views.** Start broad extraction with the verified strata. Release supported tasks independently, retaining the review ledger and coverage by family. Compare real and generated topology and geometry separately on fixed inputs. Evaluate novel forms, copied content, page sequences, coverage in actual tokenizer and spatial features, and downstream evidence after Paddle. Real transfer and an improvement over R34v2 still require controlled extractor training and matched real evaluations, with the intended UAE use evaluated separately when data permit.

## 7. Verification and limits

The [input fingerprint record](r37-v7-supervision-inputs-2026-12-23.json) covers the external reports, scripts, selected pilot outputs, historical evidence and repository files. Its 52 direct entries and 11 aggregate groups of 965 files identify the versions analyzed. The external investigation folder is an Antigravity brain directory under the Windows profile. The private evidence remains in place. The scratch programs can send requests or overwrite their own reports. This audit used cached data and only isolated local calculations. Do not invoke those programs to reproduce the counts without reviewing their side effects.

* Ran `python -m scripts.r37_selection.release verify` against the working selection. Verification passed in 56.02 s, peak process RSS 174,116 KiB. Selection summary SHA-256 is `31f77439c70f51a4bb64358d4e05dead0031840626369ecf9e5b15b5398dd710`.
* Ran `python -m pytest -q -p no:cacheprovider tests/test_vector_pdf_renderer.py tests/test_r37_selection.py`. All 21 passed before and after the documentation update. The two invocations measured 3.25 and 3.09 seconds wall with peak RSS 98,632 and 94,284 KiB. The tests cover the existing library and selection contracts. The newer scratch writer behavior is outside their scope.
* Local read-only investigations included the primary-page PDF inventory (6.58 s, 285,532 KiB), OCR character inventory (7.57 s, 87,144 KiB), original versus attached text and address checks (9.14 s, 173,188 KiB), and silver lookup (4.65 s, 99,060 KiB). Timings are individual process measurements in WSL. There is no runtime speedup claim. No production code, training data, model or external script was changed.
* No independent human reference was created. Candidate spans, capacity estimates and visual-model decisions have different reliability. The work establishes concrete failure mechanisms in specific pilots and a verified source recovery path. It cannot determine how many labels will survive independent validation or the effect on extractor F1.
