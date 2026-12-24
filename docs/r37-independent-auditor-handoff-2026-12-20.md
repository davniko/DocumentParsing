# R37 Bill of Lading synthesis and extraction · Independent audit handoff

**Status at 16:36 CET on 20 December 2026. Work stopped at the project owner's request.** This is a record of what was decided, implemented, measured and left unresolved. It authorizes no further work. The surrounding reports were written at different points in the investigation. Their references to “current”, “next”, “ready” and deferred training are local to those reports.

## 1. What the project has today

The project trains a spatial sequence-to-sequence extractor to turn ordered OCR text and positions into a structured MPCI/CUSCAR answer. The business target is UAE imports. The engineering goal for R37 is to train on varied synthetic Bills of Lading without selecting a real donor document for each shipment, improve extraction on unseen real bills and exceed R34v2 on comparable fields. Real documents are permitted for learning **how to synthesize**. Full R35 annotation of the historical 600 for **extractor SFT** was deferred for cost reasons.

**The existing generator runs. The proposed replacement that learns how to organize a whole shipment into pages does not exist as an integrated model.** The current generator still relies on the existing Flow weights, a page sequence prior, explicit page choices, template pools, fixed forms and code that assigns data to them. Several corrections to that code are in the working tree. New experiments learned narrow properties of individual pages. None supplies the missing whole-document behavior.

| Question at the stop | Recorded result |
|---|---|
| Did we produce data for learning from real forms? | Yes. A private dataset contains 861 bills across five partitions. The training partition has 547 bills and 841 selected pages. All have physical observations. Some have reviewed relationships. There are no 547 complete shipment-to-layout examples. |
| Did we train a new Flow network or a full document planner? | No. There were statistical placement and area experiments, several readers of existing documents and experimental renderers. No new planner checkpoint drives the ordinary generator. |
| Did we generate and read full new bills? | Yes. Several versions of the same 336 draws went through browser printing, Paddle OCR and inspection. The last optional variation stopped during OCR. |
| Was there measurable progress? | On the common 336 draws, detected shipment contradictions fell from 59 to zero. Under the latest common screen, the original and revised pools went from 128 to 214 usable for a pilot. The whole-document joint input coverage medians were 23.4% and 24.8%, with a real peer reference of 89.0%. |
| Did we finish a verified synthetic training release? | No. In the 214-bill pool only five bills had some evidence for every positive answer. Even those five contained 418 unresolved omission checks. All four final screen reports explicitly say `release_certified: false`. An unresolved check is not a demonstrated wrong answer. |
| Did we train the extractor? | Four short synthetic-only continuations were fitted. One matched pair completed real free-generation evaluation. The revised arm scored **0.74115**, control **0.74168**, starting model **0.76792** on the full R35 task over 149 real bills. The revised arm failed the declared test. It predates the latest title, service and reference corrections. |
| Did we beat R34v2, establish live UAE performance, or identify a single cause of the gap? | No to all three. No full-size new training run, new RL run, model promotion or deployment occurred in this work. |

**The immediate difficulty** is visible on a separate 82-page comparison. An automatic reader found 57 of 58 container IDs but recovered only 34 complete records. In 22 of the 24 misses it included unrelated text or dropped part of the record. Correctly choosing a weight for every ID it found would raise 34 to only 35. This limits the labels that this reader can supply to a generator. It does **not** show that improving this reader would recover a particular number of extractor F1 points.

There are three separate unresolved questions. Can the real sources teach where a fact belongs? Can the generator recreate that decision in a new, physically readable form? Does an extractor trained on those observations improve on real bills? The investigation sometimes reported progress on one question while discussing another. The evidence below keeps their denominators separate.

**Navigation** · [System and example](#2-the-system-and-the-missing-label) · [Decisions](#3-decision-record) · [Real data](#4-what-the-real-document-dataset-contains) · [Label recovery](#5-what-was-measured-about-label-recovery) · [Generation](#6-what-changed-in-synthesis) · [Realism](#7-how-realism-was-measured) · [Extractor](#8-what-the-extractor-experiments-establish) · [Stop state](#9-what-stopped-and-what-remains-on-disk) · [Unmet requirements](#10-what-remains-unestablished-under-the-existing-plan) · [Evidence index](#11-evidence-index-and-workspace-boundary)

## 2. The system and the missing label

### What actually runs

| Component | Input and decision | Output and consumer |
|---|---|---|
| Shipment author | A seed, pool and scenario choices determine parties, routing, freight, goods, equipment, quantities and disclosure choices. | A canonical R35 target plus information used only for printing, such as row details. The target alone loses some distinctions. |
| Page selection and existing Flow | The batch driver derives coarse conditions. It chooses explicit sequences for some four- and five-page cases and larger equipment regimes. Other sequences come from the stored prior. Two Flow Matching networks sample page blueprints. | Proposed first and later page areas, style and placement hints. The page count, available slots and row assignments are already constrained by other code. |
| Assignment, templates and typesetting | Jinja, fixed-form and continuation code decide what occupies each section. They insert text, select labels, break lines, distribute records and fit pages. | HTML, page assignments and fit observations. Some proposed geometry has little or no effect in particular renderers. |
| Capture | Chromium prints pages. Rasterization and scan profiles precede actual Paddle recognition. Native region order, boxes and page frames are preserved. | The text and geometry seen by the extractor after tokenization and spatial alignment. |
| Assembly and audit | Normal assembly validates and can align target text. Separate experimental screens compare the original proposal, print observations, capture and actual encoder-visible evidence. | Accepted or rejected records under a named policy, reasons and, in the experimental pools, unresolved decisions. The rules differ across versions. |
| Extractor | Ordered OCR and spatial features go into the existing T5Gemma2 training and inference path. | One structured answer. The learned generator experiments, PDF readers and annotation models are absent from this serving input. |

Source entry points are [batch generation and capture](../scripts/run_pillar1_validation_batch.py), [shipment sampling](../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py), [Flow sampling](../src/document_ocr/synthesis/direct_layout/macro_layout/continuation_flow.py), [HTML realization](../src/document_ocr/synthesis/direct_layout/html_realizer.py), [continuations](../src/document_ocr/synthesis/direct_layout/flow_continuation_renderer.py), [assembly](../scripts/r37_acceptance.py) and [the matched extractor driver](../scripts/probe_r37_extractor.py). The task name in the generation driver is `bill_of_lading_extraction_r35_reduced_direct`. R37 is a data revision. R35 is also used to name the expanded answer contract.

The operational Flow assets are under `artifacts/macro-layout-flow-v5/`. The driver loads `trained-v5-pure-cfm/stage1-page0-dit/macro_layout_dit_flow.pt`, `trained-v5-pure-cfm/stage2-continuation-dit/continuation_page_dit_flow.pt` and `page-sequence-prior-v4.json`. Those internal stage numbers are unrelated to the five development stages. The first-page model takes 20 numbers from six categories and returns a 258-dimensional blueprint with 21 named slots, one cargo body and global features. The continuation model takes 57 conditioning values and has 14 slots plus 22 global outputs. [Architecture inventory and earlier probes](r37-flow-architecture-and-reprocessing-2026-12-19.md)

### How a planner would differ from filling a form

A **fact** is something about the shipment. A **mention** is one place that expresses it. A **record** groups mentions into one entry on a form. Several records can refer to the same physical item. A **label** for the generator says which such decisions were observed, with their geometry or relationships. A label for the extractor says what answer the model owes the user.

Illustration only, with invented symbols. A shipment contains two containers A and B. The cover has a line for A with seal S1 and a line for B with seal S2. A later list prints B first, alongside its empty weight, and A second, alongside its empty weight. The intended mapping is as follows.

| Printed occurrence | Owner | Relationship the author expressed | Observation needed to learn it |
|---|---|---|---|
| Cover row 1 | A | ID A and seal S1 | Group boundary, ID and seal spans, heading or other evidence of the seal role, relative placement |
| Cover row 2 | B | ID B and seal S2 | Same properties, with a different owner |
| Later row 1 | B | A second mention of B, this time with tare | Link back to B, number and unit evidence, heading scope, page and row |
| Later row 2 | A | A second mention of A, this time with tare | Link back to A, even though list order changed |

A source reader works **backwards** from pages to that map. The intended generator works **forwards** from a new shipment and available space to a plausible map and layout. The renderer fills the chosen slots with the actual new values. The OCR check then asks which claims survived. A printed tare may be useful for layout and role discrimination even if it supplies no new MPCI target. A number without a printed unit can supervise a location while leaving the unit unknown.

The reason layout and planning were discussed together is that they constrain each other. A narrow table can force an extra line or page. A decision to repeat all IDs changes the space needed. The design documents permit either separate models with feedback or one joint model. **No comparison selected either design.** There is no adopted new whole-document network specification or trained checkpoint. The example explains the intended information, not a fully implemented annotation schema. The original source may also lack the underlying shipment inventory, so observing a printed mention cannot reveal every fact the author knew and omitted.

## 3. Decision record

| When | Decision taken | Reason and limit of the evidence |
|---|---|---|
| Before R37 | R34v2 combined real, template-based and Flow-based material. Subsequent revisions expanded the target, changed category coverage and removed real extractor examples. | The project wanted synthetic scale, less dependence on donors and broader coverage. Multiple things changed together, so the historical performance loss cannot be attributed to removing real examples alone. |
| 18 December | Separate comparable historical fields from the expanded task. Audit archived runs, labels and native input before scaling. | One apparent schema penalty changed from −3.16 to +0.08 points after correcting the comparison. High synthetic performance still coexisted with worse real extraction. [Initial audit](r37-independent-audit-2026-12-18.md) |
| 18–19 December | Retain UAE-directed generation. Use the available mostly Egypt-bound panels for development. Distinguish exposure groups, geography, shared fields and malformed replies. | No confirmed UAE discharge in the 149-bill evaluation. Restricting the historical synthetic comparison to Egypt left a large structural difference. [Fix audit](r37-v3plus-fix-audit-2026-12-18.md) and [model-input study](r37-model-input-realism-2026-12-19.md) |
| 19 December | Leave the V5 weights unchanged during diagnosis. Allow original PDFs, new inputs, new outputs and different architectures in the design. | Some measured layout decisions were discarded downstream. Other choices cannot be expressed by the slots. No evidence established that refitting the same interface would repair these losses. [Flow investigation](r37-synthesis-root-causes-and-flow-2026-12-19.md) |
| 19 December | Establish replay and test exact content changes through printing, OCR and the encoder. Construct compact controls. | Old assembly could accept incorrect assignments. Compact forms made some relationships easy to recover while sharply reducing realism. They stayed experimental. |
| 20 December | Build a split-controlled real observation dataset and investigate automated structural annotation. | Positions, physical line membership, logical ownership and actual extractor visibility are different observations. Only some could be supplied reliably in bulk. |
| 20 December | Fit limited statistical models on observed targets and evaluate readers separately. | The labels support questions about alignment and occupied area. These experiments did not test a full planner. Their success or failure cannot rank a neural planner against redesigned Flow. |
| 20 December | Return to the ordinary generator for paired corrections and short extractor trials while label recovery remained incomplete. | The compact controls were far from the real input distribution. The team tested whether improving the existing path moved extraction before completing the replacement. This explains why later-stage measurements exist with earlier requirements open. |
| 20 December | Redo the short comparison with restored optimizer state and revised screening. | An instability occurred even on the parent's own data with a fresh optimizer. The revised trial also changed samples and authoring, limiting cross-trial causal comparison. |
| 20 December | Inspect repeated equipment, supplementary tare, caption conventions and source images. Stop all work on instruction. | These investigations addressed narrower errors. They had not produced a complete training set for a document planner or a successful end-to-end transfer result. |

## 4. What the real document dataset contains

Three populations have been called “the dataset” in discussions. They serve different jobs.

* The **source inventory** supplies observations of real documents. It contains 1,870 distinct staged files, 3,594 selected pages with matching coordinate rasters and native OCR, and 392,519 indexed recognized lines. File count does not establish independent forms. Page selection had already removed material. The [Stage 1 inventory](r37-stage-1-reproducibility-2026-12-19.md) records 76 documents clipped before OCR and 134 trimmed after staging. A selected last page is not necessarily the end of the bill.
* The **generator research dataset** is a derivative of this inventory, with measured attributes and partial structural annotations. Its population is below.
* **Extractor examples** pair bounded ordered OCR with a structured target. The parent v3+ experiment used 624 synthetic training examples and 89 synthetic holdouts. The later paired continuations used 96 synthetic examples per arm. The 60 Val and 89 Ext real bills serve a different purpose again. Ext89 and the synthetic 89 are separate files.

### Source selection and exposure

The [source graph](../scripts/r37_structure_groups.py) joined related pages, equipment and known controls into proxy groups. The build excluded whole components with protected exposure. It also withheld remaining bills with quarantined repeated pages. This conservative policy explains most of the reduction from the raw inventory. It was an experimental split decision. It does not show that 914 documents are exact duplicates or that only 547 could ever be used.

| Partition | Proxy groups | Bills | Selected pages | Historical real links | Recorded use |
|---|---:|---:|---:|---:|---|
| Train | 422 | 547 | 841 | 140 | Physical observations and eligible task labels for fitting |
| Calibration | 48 | 57 | 82 | 0 | Glyph and relationship comparisons, now exposed |
| Reserved | 48 | 58 | 95 | 0 | Built and integrity checked. No reported fitting, tuning or scoring on its outcomes |
| Diagnostic | 48 | 49 | 67 | 13 | Contains the earlier 55-page review and API experiment |
| Regression | 73 | 150 | 289 | 44 | Earlier exposed materials |
| Protected | 34 | 914 | 2,010 | 282 | Excluded from derivative payloads |
| Repeated | 24 | 95 | 210 | 11 | Excluded from derivative payloads |

The first five rows total **861 bills and 1,374 pages**. Some group counts can overlap due to the repeated-page policy. Of 600 historical real training rows, 490 had usable distinct staged links. The 140 in Train are **inside** the 547. The other 110 historical rows lacked a usable join for this fit. Broader diagnostics did use the historical 600 as a reference distribution. The project owner's permission to label real bills for synthesis was not the limiting factor. Group separation, available provenance and the chosen annotation unit determined the labeled subset.

[Population record](r37-generator-supervision-20261220/population.json) · [Builder](../scripts/build_r37_generator_data.py) · [Dataset reader](../scripts/r37_generator_data.py) · [Full split and review record](r37-generator-supervision-2026-12-20.md)

### Payload and actual coverage

The training partition contains 95,734 nonblank native regions and 10,892 paired PDF typography observations. A record retains selected page order, frame dimensions, normalized boxes, blank and visibility flags, detected rules, character composition, measured widths and available PDF glyph properties. The compact records omit literal text, source identities and target JSON. Private receipts and mappings allow local reconstruction. Region coordinates and counts can still be sensitive.

PDFs were used directly for registration, rulings and glyph measurements, with page images available for visual review. Embedded text was never an eligibility requirement for every page. The earlier inventory found 1,769 pages with at least 100 extractable alphanumeric PDF characters. A scan can supply visual structure without embedded text. The final extractor only receives the OCR observation. A visually clear relationship in the PDF and a missing number in OCR can both be true. They supply different evidence about the same example.

| Reviewed training signal | Count | What the count means |
|---|---:|---|
| Equipment task reviewed | 153 pages | Includes pages without a positive record |
| Equipment ID sets | 243 on 89 positive pages | Identified printed occurrences |
| Positive primary cargo weight links | 193 | 18 overlap the ID region. These are distinct from tare and totals |
| Supported complete membership | 214 records | All required members visible and no unresolved boundary under the mask |
| Delivery task reviewed | 127 pages | 53 positive caption sets and 45 supported contact unions |
| Additional detailed review | 73 existing training pages | 45 numeric mentions, 33 delivery partitions, 25 eligible ownership links. No new independent bills added here |

One weight can occupy the end of one OCR region and the beginning of another. One region can contain an ID, a weight and other text. A set of addresses can therefore be a correct observation without being a complete record. An absent review, an ambiguous region, a missing source page, absent ink, OCR loss and a cutoff at the encoder have different meanings. The masks retain positive evidence where available. A missing positive is not an observed negative.

The [supplement](r37-scope-transfer-20261220/training.json) uses zero-based page and native region indices and half-open code point spans for numerals. Some earlier contact labels represent a whole page's union of captions and bodies. Such a union cannot distinguish swapped office assignments. The later supplement adds finer relationships for a subset. None of these totals counts fully reconstructed document plans.

## 5. What was measured about label recovery

### From page regions to logical records

The automated annotation work has used PDF geometry, page images, existing OCR and historical citations, table and layout models, supervised classifiers, local instruction inference and a paid API pilot. Their outputs were proposals or reviews of existing bills. They were not used as new layout generators.

1. **Finding a table did not recover its records.** On a documented real schedule, the same row detector found zero of 11 groups in each general detector's top table crop even though both contained all 54 selected OCR regions. A narrower strip around recurring IDs gave 11 of 11. The [tool comparison](r37-structural-supervision-research-2026-12-20.md) distinguishes scoped studies from the full inventory pass.
2. **The set of possible answers was incomplete.** PP-DocLayoutV3 and Docling Heron ran over the retained rasters. The [reconstruction study](r37-structural-reconstruction-2026-12-20.md) examined 16,983 distinct crops. On 28 reviewed schedule pages all 994 relevant OCR regions reached the encoder. Even a perfect selector restricted to the proposed rows and physical lines could recover only 85 of 138 complete records. Of 53 misses, 44 could be reconstructed by joining the right adjacent lines. Taking everything until the next detected ID gave only 73 exact matches from 119 proposals.
3. **Record boundaries remained wrong after additional labels.** The original reader on the 73 newly reviewed pages found 65 of 67 ID sets but only 12 of 67 entire records. Adding those labels changed a global single-weight rule because one genuine mass spanned two regions. On the earlier diagnostic panel, holding the fitted forests fixed and restoring the previous cap changed complete recovery from 41 to 46 of 89. That cap would discard the genuine split. The study kept this as a diagnostic control. [Controlled comparison](r37-generator-supervision-20261220/weight-control.json)
4. **Errors also occurred with one item on the page.** On the separate 82-page calibration comparison the capped variant recovered 10/30 sole records and 24/28 entries on repeated pages. The 24 misses included one missing ID, 14 membership-only errors, eight membership and weight errors, and one weight-only error. The 61 extra positions were all outside other reviewed records. Exclusively assigning text among rival IDs would leave this mechanism in place. [Error inventory](r37-scope-transfer-20261220/errors.json)
5. **The contact search sometimes excluded the answer before scoring.** A left-edge restriction removed all 29 correct body positions on five offset blocks. Adding alternative alignments and wrapped heading proposals moved exact calibration page unions from 17 to 20 of 30 positives. Five positive pages received no prediction. This was an exposed development comparison, with no test of every individual caption-to-office edge. [Contact results](r37-scope-transfer-20261220/contact-links.json)

### Human review status, local model and API pilot

The reviews were AI-assisted. Reviewers worked separately under specified conditions, sometimes with original images and sometimes with OCR alone. They can share mistakes. No human-certified whole-document reference was produced. Two native-only readers agreed on 86 records, of which 85 matched the AI-assisted visual review in one study. That is a conditional agreement statistic. It excludes cases in which they did not agree.

The 55-page diagnostic contained 39 routine pages from 32 groups and 16 challenge pages from 16 other groups. There were 89 reviewed equipment records and 23 delivery sets. For this comparison an exact equipment record required the correct ID set, primary cargo mass positions and **entire membership**. A delivery set was a page union. Missing or invalid responses remained in the denominator. The challenge selection enriched repeated IDs.

| Reader or request | Complete equipment out of 89 | Complete delivery out of 23 |
|---|---:|---:|
| Original local Gemma 4 31B instruction model, OCR-only | 44 | 17 |
| DeepSeek V4.1 Flash 1214, reasoning off, 4,096 tokens | 51 | 20 |
| High reasoning, 4,096 | 46 | 21 |
| High reasoning, 65,536 on the whole panel | 59 | 21 |
| High reasoning, 65,536 with explicit printed scope | 73 | 21 |
| Same scope after one manual protocol retry | 75 | 21 |

Gemma was available locally and could run privately. No model selection exercise established it as the strongest reader. The paid comparison addressed the question of model capability and reasoning budget. Increasing the allowance recovered many truncated responses. In the first long high-reasoning run it still found **zero of 19 single-record entries** and 59/70 on multiple-record pages. Seventeen sole entries collected extra material and two responses truncated. Clarifying what counts as part of the printed record changed the result substantially. The wording was informed by this same panel. The separate 82-page calibration comparison did not have a paid-model arm.

**Disclosure and cost record.** The authorized OpenRouter pilot covered only those 55 pages' native OCR text, indices and boxes. No original PDFs, images, additional training pages or answer keys were sent in that pilot. The owner confirmed logging and the separate discount were disabled and raised the cap to USD 5. The recorded route used the named provider only, zero data retention, data collection denied and no fallback. Confirmed charges were USD 0.3903668576. A prior interrupted batch left at most ten attempts without receipts, giving a conservative upper bound of USD 1.3340852576 under the checked prices. The exact invoice was not verified. These controls describe the request and provider metadata, without independent verification of provider infrastructure.

[Local reader and review protocol](r37-relationship-recovery-2026-12-20.md) · [Remote request settings, results, denials, retry and cost accounting](r37-generator-supervision-2026-12-20.md#deepseek-pilot-and-reasoning-budget)

### Repeated containers, seals and tare

A later study changed the question. It matched an owner to its seal set and a supplemental tare across occurrences, rather than scoring all members of one printed row. Its results cannot be pooled with the 89-record diagnostic above.

| Selected population | Review | Frozen automatic reader |
|---|---|---|
| [31 of 140 historical training bills](r37-production-transfer-20261220/real-links/README.md), 57 pages, 30 groups, selected for tare or repetition | Three readings shared 59 owners, 103 mention locations, 53 seal links and 43 positive tare numbers. There were 59 historical seal assignments. 33/43 tare numbers lacked explicit kg. | 59/59 common owners, 99/103 mentions, 47/59 historical seal links, 26/43 reviewed tare numbers and both relationships on 23/43 owners |
| [19 further Train bills](r37-production-transfer-20261220/real-links/extended.json), 47 pages, 18 groups, selected for repeated candidates | Of 547 Train bills, 189 with a historical link in their group were excluded. All 19 detected repeated cases among the other 358 were reviewed. Two readers agreed on 36 owners, 73 mention regions, 44 seals and 24 tare numbers including one zero placeholder. | 35 owners, 23/44 seal links plus one extra, 21/23 positive tare numbers plus one extra. Entire seal set and number correct on 13/23 and on 0/9 with explicit kg. |

Two historical four-container cases included separate listings. Pairing by list position assigned two of eight links incorrectly. Controlled same-width swaps changed the intended owners in all 17 informative edits, but only 11/17 had all joint assignments correct on both sides. These selected cases establish a failure mode without estimating its population frequency. Ten of the 19 further bills carried reviewer uncertainty. Filtering to unflagged bills, valid owners and concordant evidence in both reviews left positive addresses for 13 owners, 16 seals and four explicit-kg tares. Three owners had a single seal and single witnessed positive kg tare. No general negative labels were inferred.

The historical packets can contain anonymized literals that differ from the original source. Selected page sequences can also omit pages. The final visual reconciliation was interrupted. Original PDF answers have not been adjudicated against all 50 OCR packets. A mismatch of a literal between these sources alone cannot be counted as an OCR error.

## 6. What changed in synthesis

### Early controls and why they were kept separate

[Stage 1 replay](r37-stage-1-reproducibility-2026-12-19.md) reproduced the historical 713 accepted examples from 760 attempts, comprising 624 training and 89 synthetic evaluation examples. Replaying from earlier targets or invoking the standalone gate changed membership. The historical schema rejected all 276 trials that deleted a referenced parent. It still accepted all 276 trials deleting a required allocation link and all 183 swapping unequal row counts. Structural validity alone could leave the wrong quantities under the right IDs.

[Stage 2](r37-stage-2-evidence-2026-12-19.md) introduced common decisions and evidence checks, recorded contradictions such as repeated shipment quantities, absent setpoints and fabricated payments, and tested limited diagnostic forms. Those forms caught 40 invalid proposals. Nine ordinary boxed cases remained unresolved. [Stage 3 section replacements](r37-stage-3-rendering-2026-12-19.md) recovered all nine examples with 125 marked fragments and detected all 15 wrong alternatives. Changes to ordinary printing reduced the measured Jinja PDF alphanumeric deficits from 156/693 to 0/693 and off-sheet continuation cases from 8/661 to zero. The same study recorded only 19/621 independently supported goods descriptions in the archived pool. Physical preservation did not establish semantic scope.

The [complete-bill study](r37-stage-3-full-bills-2026-12-19.md) exercised four 96-bill populations. No entire bill passed its independent verification. A [further comparison](r37-scope-transfer-2026-12-20.md) tested an ordinary renderer and six compact versions of 96 fresh shipments through 925 OCR pages. The compact versions covered no three-or-more-page bills, compared with 27 ordinary bills. Joint coverage was 25.0% ordinary and 6.2–12.5% for the six alternatives. Moving captions above values also made 1,642 previously supported leaves unresolved for one verifier. An independent OCR reader found 1,552 of the caption and whole-value pairs exactly. This is measured evidence that the evaluation code can penalize legitimate variation.

### The 336-draw series and the meaning of its names

All paths in this section are relative to the private root `artifacts/r37-production-20261220/` unless given as links. Each generation schedule started with seed 37,200,123, stride 17, equal allocation to the two carrier pools and brand swap probability 0.15. A repeated seed controls part of the randomness. Some revisions changed the actual shipment. The same 336 draws are reused, so the arms are dependent.

| Stored arm | What was generated | Which experiment used it |
|---|---|---|
| `control` | Ordinary pipeline before this series of changes | Comparator for both short training trials. The selected subsets differ |
| `candidate` | Initial row feasibility change, party language and rendering revisions | First trial, fresh optimizer, paired list under `paired/` |
| `next` | Revision 2, recalibrated loads, seal and release language, continuation and boxed fitting changes | Completed real comparison with restored optimizer, paired list under `repaired/` and fits under `resumed/` |
| `current` | Later title, identifier wording, service and booking reference corrections | Captured, screened and measured. No extractor fit on this arm |
| `contrast` | Same base as `current` with the optional `--complementary-tare` treatment | Matched repeated-equipment study only |
| `section` | Same base as `current` with the separate `--section-seal-style` treatment | HTML generated. OCR stopped. No end-to-end result |

The term `candidate` is overloaded. In [the restored score file](r37-production-transfer-20261220/resumed.json) it means the model fitted on **next**. In [the latest realism file](r37-production-transfer-20261220/realism-current.json) the key `revised` means **current**. Neither file scores the interrupted section treatment.

### Implemented changes and observed side effects

| Component and motive | Change and measured outcome | Remaining issue |
|---|---|---|
| [Load generation](../src/document_ocr/synthesis/direct_layout/r35_loads.py) and [physical checks](../src/document_ocr/synthesis/evidence/plausibility.py). Valid totals could hide impossible individual loads. | Quantities, gross, volume and applicable tare were linked to equipment IDs. Display rounding, mass arithmetic, remapping and chronology were checked. Detected physical contradictions went from 59/336 to zero. | The sampler's capacity and mass envelopes are modeling choices. Passing these checks does not prove a realistic distribution. |
| [Load calibration](../scripts/fit_r37_loads.py). Clipping generated artificial concentrations. | Fitted usage from 140 eligible historical bills, 113 containerized. Exact 33.2 m³ on a single 20-foot GP fell from 351/697 after clipping to 19/697 after calibration. Exact 28 t fell from 890/4,315 to 7/4,315. | The multiple-equipment joint score was slightly worse, with 19 historical pairs. The small comparison found median package count per ID of 105 synthetic versus 720 real. Package families differed. |
| [Party language](../src/document_ocr/synthesis/direct_layout/party_language.py) and [wording](../src/document_ocr/synthesis/direct_layout/open_vocab_entities.py). Names and addresses followed narrow conventions. | Varied company forms, postal openings, branches and headings, and changed wrapping. Interrupted names rose from 17 to 71 of 987 in revision 2. Importer-first caption order became possible. | Strict unmatched addresses rose from 169 to 180 of 966. Alternative naming conventions made it harder for the existing reader to locate postal boundaries. These language probabilities are engineered. |
| [Nested print bounds](../src/document_ocr/synthesis/direct_layout/boxed_bounds.py). Whole-page fit missed cropped child boxes. | Measured actual text after font loading, reclaimed available space and checked again. The 20, 20 and 17 clipped fragments in three tested groups fell to zero. All 34 previously clean covers retained positions and raster hashes. | One restored area used 3.6 pt type. A physically enclosed string may be illegible. Two later optional tare cases again triggered clipping. |
| [Seal](../scripts/r37_seal_evidence.py) and [release evidence](../scripts/r37_disclosure_evidence.py). Some prose assigned the wrong seal issuer or required surrender on a waybill. | Explicit or neutral issuer text, revised release language, continuation numbering and scoped checks. Recompiling the original two sets preserved 2,426 seal IDs and 372 named assignments. Release conflicts in HTML fell from 35 and 32 to zero. | The checks cover known wording and bounded associations. Two unverified seal-party cases remained in the latest ordinary schedule. |
| [Title evidence](../scripts/r37_title_evidence.py) and [Jinja rendering](../src/document_ocr/synthesis/direct_layout/engines/jinja_template_engine.py). Incompatible banners, suppressed services and invented cargo handling were observed. | Revision 2 to current, supported primary titles rose from 328 to 336, including 2 to 10 multimodal titles. Movement records rose from 231 to 233 of 233. Three unsupported breakbulk references disappeared. HTML changed in 58/336 bills with unchanged targets and page counts. | Four incompatible multimodal titles had already entered the restored trial's revised training sample. The later result cannot retroactively correct it. Verifying one caption does not verify its whole page. |

Detailed evidence is in [the production study](r37-production-transfer-2026-12-20.md), [load study](r37-production-transfer-20261220/load-calibration.json), [party analysis](r37-production-transfer-20261220/parties-next.json), [composition comparison](r37-production-transfer-20261220/composition-current.json) and local `cue-verification/aggregate.json`. On the first revision all 336 party objects, 101 goods targets, five equipment arrays and 22 shipment dates changed. The intervention cannot assign a causal effect to one module.

### Screening and residual uncertainty

The normal builder uses [assembly v5](../scripts/r37_acceptance.py) and [lineage records](../src/document_ocr/synthesis/evidence/lineage.py). Additional research checks use [browser observations](../scripts/r37_dom_evidence.py), [print verification](../scripts/r37_dom_gate.py), [encoder-visible support](../scripts/r37_evidence_support.py) and [a separate pool builder](../scripts/build_r37_screened_pool.py). The browser check binds a geometry observation to a replayed page through its raster. A mismatch prevents using that observation even when text looks unchanged.

The experimental pilot vetoes target edits, hard physical or evidence failures, assembly failures, truncation and unverified or clipped pages, among other conditions. It allows explicitly recorded unknowns. A reverse reading, a typed match and a matching literal provide different strengths of support. A literal can occur under the wrong heading. Absence questions are tracked separately. The stricter export still only requires witnesses on positive leaves.

| Same later screening policy | Pilot eligible of 336 | All positives witnessed | Open absence checks on just that subset |
|---|---:|---:|---:|
| [Control](r37-production-transfer-20261220/control-rescreened.json) | 128 | 5 | 412 |
| [Revision 2](r37-production-transfer-20261220/next-rescreened.json) | 200 | 4 | 332 |
| [Current](r37-production-transfer-20261220/current-screened.json) | 214 | 5 | 418 |
| [Tare contrast](r37-production-transfer-20261220/contrast-screened.json) | 203 | 4 | 324 |

**Why the older report says 135 and 207.** At selection time the earlier screen let through 135 control and 207 revision 2 bills. Of those, 103 had a qualifying partner. There were 104 new eligible cases, 32 lost and 97 rejected on both sides. The matched trial used 96 of the 103. Later checks changed the screen. No historical training row was replaced. The first, fresh-optimizer comparison used a different, earlier population with 137 qualifying pairs.

In the 214 current pilot bills the [screen file](r37-production-transfer-20261220/current-screened.json) counts 5,955 positive reverse readings, 3,464 typed and 3,630 literal witnesses. It records **1,014 open positive decisions** comprising 608 unwitnessed values, 183 unresolved links, 71 unresolved rules, 144 ambiguous numbers and eight ambiguous units. There are also 19,825 open absence decisions in this entire pool. These counts refer to individual checks, not independent bill errors. Of all 336 draws, 82 had edits, 17 failed assembly, 16 had conflicts, ten had print vetoes and 13 lacked a measure. Reasons can overlap.

The [revision 2 investigation](r37-production-transfer-20261220/unresolved/README.md) traced 998 unresolved positives in the earlier 207. Examples include 73 unresolved party ID types whose ID values survived, 154 placement count links, 75 physical amounts represented by 150 uncertain measure leaves, and 71 open originals counts with both caption and value printed but only five in the same OCR region. These are concrete examples of disagreement between authoring, capture and verification. They do not give an independently measured label error rate.

### Optional repeated-equipment experiments

* **Supplementary tare.** [The optional index](../src/document_ocr/synthesis/direct_layout/equipment_index.py) generated a second listing for 104 of 336 bills, involving 697 equipment items. The ID order changed in 97. Other visible wording changed in 57, leaving 47 with isolated text changes. Both arms passed the ordinary screen on 49 of the 104. [The additional audit](../scripts/audit_r37_tare_contrast.py) retained 44 pairs with 316 witnessed ID–tare links, including 17 otherwise text-isolated pairs with 73 links. The extra review is limited to that relationship.
* **Reader outcome.** On the 104, exact ID sets rose from 97 to 103. Exact IDs plus all seals fell from 82 to 77. The frozen OCR reader recovered the full repeated relationships in 76/104, 39/44 and 16/17 in the three nested sets. It added 14 seal links, six to wrong owners. This establishes that additional occurrences can expose reader failures. It does not show that the printed owner was wrong. The reader's permissive treatment of unitless numbers also precludes equating all numeric matches with direct kg evidence. Local evidence is in `tare-audit/summary.json` and `synthetic-links/README.md`.
* **Physical regression.** Two contrast covers, zero-based indices 150 and 204, had cargo clipping. Of 92 affected line spans, 89 had zero visible area. These are whole-bill vetoes despite successful title and movement checks. The precise cause and a tested repair were unfinished at the stop.
* **Seal caption consistency.** The private `style/README.md` records zero mixed conventions on 15 eligible historical pages, including just two continuations, against 47/57 in revision 2 on the same-region test. That small real sample does not identify a general frequency. The opt-in implementation shares the first neutral caption choice within a running continuation list while preserving explicitly owned and multiple seals. The HTML comparison in `style/trial-html.json` covered 336 bills and 657 pages. It changed 194 row surfaces across 43 sections on 41 bills. Mixed styles fell from 43/46 to zero. Captioned rows rose from 140 to 179 of 367. That shift is a side effect. No OCR, screening or extraction conclusion exists for this option.

## 7. How realism was measured

### Input and layout evidence

The [input audit](r37-model-input-realism-2026-12-19.md) reconstructed all 773 cached training and real evaluation examples exactly on the tested encoder inputs. A broader replay covered 4,198 original records. An earlier upstream step had already shortened pages on 15 Ext bills, so reproducing the cache does not imply complete original documents.

The audit compared token content, interpolated geometry, transitions in the supplied region order, token shape with position, and pooled states of the v3+ step-130 encoder. Coverage measures how often a historical real query finds a candidate within a radius derived from other real queries. Candidate counts matter. The earlier comparison used 300 draws with 108 examples per population matched by page and equipment bands.

| Earlier input study, median coverage | Geometry | Reading order | Shape and position | Frozen encoder |
|---|---:|---:|---:|---:|
| Historical peer | 88.9% | 88.9% | 88.9% | 88.9% |
| Real Val and Ext | 79.6% | 80.6% | 79.6% | 75.9% |
| R34 template-derived | 79.6% | 84.3% | 73.1% | 82.4% |
| R34 Flow inpaint | 58.3% | 69.4% | 46.3% | 63.0% |
| R37 v2 | 43.5% | 44.4% | 37.5% | 30.6% |
| R37 v3+ | 40.7% | 42.6% | 35.6% | 29.2% |
| R37 v3+ Egypt tag | 42.1% | 44.4% | 39.8% | 30.6% |

Removing direct donor overlap reduced the template advantage but left a substantial difference. Historical families may recur. The early [control experiments](r37-synthesis-root-causes-and-flow-2026-12-19.md) also found that removing spatial inputs had little effect on pooled encoder coverage yet worsened conditional target loss on 114/149 real bills. Across earlier synthetic revisions, better real extraction sometimes coincided with lower pooled encoder coverage. No conversion from these percentages to expected F1 has been established.

The [latest whole-document comparison](r37-production-transfer-20261220/realism-current.json) used 300 balanced draws of 145 bills and a third-neighbor radius. The joint histogram records token shape, region boundary, position and movement. **The joint column is a different measure from the earlier frozen encoder column.** These numbers cover generated attempts, including rejected ones.

| Latest common run | Token IDs | Geometry | Reading order | Shape and position | Joint |
|---|---:|---:|---:|---:|---:|
| Historical peer | 88.3% | 88.3% | 89.0% | 89.0% | 89.0% |
| Real Val and Ext | 80.7% | 77.9% | 80.7% | 78.6% | 78.6% |
| Control | 9.7% | 39.3% | 49.7% | 31.0% | 23.4% |
| Current | 7.6% | 41.4% | 49.7% | 31.7% | 24.8% |
| Tare contrast | 9.0% | 40.7% | 50.3% | 31.7% | 24.8% |

First-page joint coverage was 17.9% control and 18.6% current. On later pages it was 30.7% and 35.2%. Later reading order moved from 19.3% to 26.1%. These movements are descriptive. A separate [revision 2 comparison](r37-production-transfer-20261220/realism-next.json) had median whole-document joint coverage of 24.1% and a paired change range of −4.1 to +6.2 points. The ranges measure repeated sampling of these files and omit training variation and population shift.

### What drove the differences

* **Missing conditioning.** In the [624-example diagnostic](r37-flow-architecture-and-reprocessing-2026-12-19.md) there were only 218 distinct first-page conditions. Of 624 bills, 511 shared their condition. Of those, 202 belonged to groups with differing equipment counts. Five and twenty containers could give identical input. Another matching pair had description lengths of 12 and 372. Randomness can vary the result but cannot communicate those specific differences to this network.
* **Missing use of predictions.** In earlier versions, removing ten later-page slots and varying other geometry changed zero of 427 multipage HTML outputs. Exchanging party coordinates changed just 17 of 96 fixed-template covers. All 661 inspected continuation frames had effectively the same right edge. These are historical sensitivity results for the tested rendering paths. They are not a fresh count on every modified renderer. Only three of 1,760 historical first-page Flow training records carried the UAE condition, with no established UAE discharge among those three. This is different from the destination mix of the synthetic extractor training data.
* **Repeated real forms.** The [first-page analysis](r37-production-transfer-20261220/first-effects/README.md) found two large recurring language groups with zero first-page neighborhood coverage in the three tested synthetic schedules. Removing same-component peers lowered the real three-page reference from 87.6% to 28.7%. Similarity to frequent forms contributes to this metric. Language groups are proxies for layout families.
* **Density and arrangement.** In that study the approximate historical versus synthetic cover counts were 1,219 versus 995 region tokens. Median OCR height was already 0.94% of page height on both sides. A descriptive breakdown of excess distance attributed 35.9% to vertical placement, 24.5% to movement, 20.1% to horizontal placement, 15.2% to shape and 4.4% to region role. These percentages allocate distance, not extractor errors. Eight simulated print variations failed to reach the main two-page group. Adding prose also produced clipping.
* **Selection.** [Quota-constrained selection](r37-production-transfer-20261220/herding.json) improved a kernel distance on each held-out historical half while lowering joint precision by 3.13 and 6.25 points. Every coverage range included zero change. This selection was excluded from the training comparison.

### What the two fitted generation experiments actually learned

| Experiment | Fitting data and method | Result and boundary |
|---|---|---|
| [Equipment page placement](../scripts/probe_r37_document_plan.py) | 243 records on 89 positive pages. Statistical distributions over positions, spacing, fusion and offsets with shared page effects. Takes a supplied ordered list of requested row-weight disclosures and a seed. | On seven repeated calibration pages, horizontal offset range error by CRPS fell from 0.186759 independent to 0.000900 shared. A rigid alternative reached 0.001386. It can propose positions for one page, up to 12 records in its supported range. It does not choose which rows belong on the page, whether to repeat one, or when to stop. [Results](r37-scope-transfer-20261220/placement-calibration.json) |
| Cover area, private `planner/demand.npz` | 547 Train covers, 422 source groups combined into 216 components for five-fold development comparisons. A Gaussian copula with conditional regression samples area fractions in six cover regions. Inputs are selected text length, lowercase fraction and digit fraction. | Joint energy score fell 3.93% against an unconditional fit on held-out training components. Early carrier, equipment and release features changed it by −0.17%, with uncertainty spanning zero. Normalized occupancy placement changed by −0.16%, also inconclusive. The model requires a first choice of what goes on the cover. It cannot make that choice. |

For the area experiment, 220/547 real text profiles were inside the convex hull of the 336 synthetic cover profiles for both `next` and `current`. Equal-size samples of other real covers included 510.2 on average. Of 327 outside, 101 were longer than all synthetic covers, 59 shorter, and 116 inside each individual range but outside their joint support. The remaining 51 differed in lowercase or digit share. This is a result in three variables only. On the existing synthetic covers the conditional area forecast was about 0.24% worse than the pooled forecast on joint energy. An improvement on held-out real area forecasts never became a measured improvement to generated documents. Local evidence is in `planner/README.md`, `planner/results.json` and `planner/hull_control.json`.

## 8. What the extractor experiments establish

### Comparable historical results

The composite is the mean of pooled field, cargo relation and category F1. The shared projection restricts both answer and reference to overlapping R34/R35 fields. The native R35 measure scores the expanded task. Panel, checkpoint, decoder and projection all affect the number.

* R34v2 trained on 11,052 template examples, 600 historical real examples and 6,493 Flow examples. The archived step-750 replies scored **0.94094 shared on Val60**. R36 step 836 reached **0.85767 shared** there at a roughly comparable number of training presentations. On 54 jointly parseable bills the shared field difference was still 6.18 points. This earlier comparison did not hold training data or schema fixed. [Historical rescoring](r37-synthesis-root-causes-and-flow-2026-12-19.md#1-how-much-can-be-deduced-from-past-training)
* Across 45 Val bills with parseable output from R34v2 and three compared synthetic checkpoints, R34v2 alone recovered 89 common facts. Of these, 48 concerned parties, including 15 addresses, 13 contacts, 11 names and nine countries. This motivated the party intervention. It does not identify a causal contribution from each generator choice.
* In the [v3+ audit](r37-v3plus-fix-audit-2026-12-18.md), seal field F1 rose from 0.7895 to 0.8433 on a common parseable subset, while spurious multiple IDs on 214 single-ID parties rose from six to 41 or 44. V2 saw 1,488 unique examples over six epochs. V3+ saw 624 over fifteen. Differences in the learned systems cannot be isolated to the generator.
* The later [R34v2 preflight](r37-production-transfer-20261220/r34-preflight.json) loaded the adapter and spatial tensors and checked identical preprocessing of the same 149 inputs. No exact document ID, serialized input or normalized bill number matched its training set. Family overlap remains possible. R34v2 uses learned page embeddings and R37 a hybrid continuous encoding. The intended new matched R34v2 decode had not started at the stop. Earlier historical and independent-audit comparisons are separate evidence.

### Paired synthetic-only continuations

Both trials started from the v3+ step-65 model after 3,120 synthetic presentations. Each arm used 96 eligible pairs selected by a fixed hash of the seed, five passes, effective batch 48, ten full updates and seed 424. No real answers trained the extractor. These were short sensitivity tests of a previously trained model, with the parent's biases and exposure. They do not measure a full new training run.

**First trial.** A new schedule-free AdamW optimizer with shortened warmup produced an abrupt second-step loss and gradient spike in both arms. A two-update [optimizer control](r37-production-transfer-20261220/optimizer.json) on the parent's own data reproduced second-step loss 3.573 and gradient norm 645.71 after restart versus 0.233 and 5.40 under restoration. That isolates restart as sufficient to create this transient in the probe. It does not explain earlier from-scratch training failures. Both fresh fits and [teacher-forced likelihood comparisons](r37-production-transfer-20261220/paired-nll.json) finished. Their matched free-generation comparison did not.

**Restored trial.** The [optimizer restoration](../scripts/r37_schedulefree_state.py) verified parameter order, state and mode for 520 trainable tensors. The [selected pairs](r37-production-transfer-20261220/repaired.json) had 199 verified pages per side, 93 Jinja and three fixed forms, 11 empty, 52 single and 33 multiple equipment bills. The revised 96 still contained 443 unresolved positive decisions and 8,483 unverified absences. Three control and two revised bills had witnesses for every populated leaf. Four revised bills later failed the multimodal title finding.

The primary endpoint was case-insensitive R35 native composite over 149 real bills. The [scorer](../scripts/compare_r37_transfer.py) used 10,000 paired bill resamples with seed 20261219, preserving the 60 Val, 59 novel Ext and 30 carrier Ext strata. The declared test required a positive lower bound over control, an observed gain over the parent and no point regression in validity, parties, owner-linked or other fields. It failed.

| [Completed results](r37-production-transfer-20261220/resumed.json) | Parent step 65 | Control continuation | Revision 2 continuation |
|---|---:|---:|---:|
| **Native composite, all 149** | **0.76792** | **0.74168** | **0.74115** |
| Val60 | 0.77827 | 0.76899 | 0.79735 |
| Ext89 | 0.76216 | 0.72679 | 0.71036 |
| Ext novel 59 | 0.75153 | 0.70164 | 0.65362 |
| Ext carrier 30 | 0.77799 | 0.76248 | 0.78402 |
| Five or more containers, 25 bills | 0.8379 | 0.7862 | 0.7410 |
| Party fields | 0.60201 | 0.58911 | 0.62038 |
| Addresses | 0.44518 | 0.48203 | 0.52654 |
| Name and address on same party | 0.40529 | 0.43524 | 0.49184 |
| Delivery agent | 0.31161 | 0.42914 | 0.38316 |
| Cargo relations | 0.83484 | 0.80599 | 0.78739 |
| JSON parsed, count | 134 | 141 | 136 |
| R35 schema valid, count | 89 | 69 | 87 |

The paired difference from control was **−0.00054** with a 95% resampling interval of **[−0.04398, +0.03702]** using unrounded scores. Against the starting model it was −0.02677 [−0.08652, +0.02532]. Address F1 rose by 0.04451 [0.00102, 0.08723] over control. The secondary comparisons have no multiplicity correction. This is one fitted pair on exposed development bills. The intervals omit training-seed and family variation. No equivalence was established.

The [validity decomposition](r37-production-transfer-20261220/decomposition.json) attributed +0.02126 to replacing the answers on the 132 jointly parseable bills and −0.02179 to the remainder, averaging both replacement orders. Four replies recovered, nine failed for the first time and four failed under both. Of the 66 reference IDs lost on 13 revised failures, [57 were on five large bills](r37-production-transfer-20261220/load-slices.json). Loops occurred in equipment and marks. This accounts for the observed score arithmetic. It does not identify which training examples caused the loops.

On the shared Val projection, the [production report](r37-production-transfer-2026-12-20.md#what-comparison-to-r34v2-is-defensible) records 0.8300, 0.8349 and 0.8550 for parent, control and revision 2. These constrained outputs differ in decoding and training exposure from archived R34v2. The 0.94094 historical figure and the 0.74115 expanded pooled result are not a matched pair.

### Separate offline decoder intervention

The parent emitted equipment codes on all 20 real bills without equipment. A [logistic presence classifier](r37-production-transfer-20261220/presence/README.md) fitted on all 336 revision 2 synthetic proposals used OCR counts and geometry. It separated 129 positives and 20 negatives on this exposed real panel. Other fits and a deterministic reader also separated them. A [historical check](r37-production-transfer-20261220/cardinality/README.md) found **two genuine positive singletons it would suppress**.

An [offline replay](r37-production-transfer-20261220/presence-decode.json) regenerated only the predicted negatives with the ordinary grammar and a grammar excluding the two optional parent and placement properties. Positive replies stayed unchanged. This completed before work stopped.

| Full 149 composite | Original output | Ordinary grammar in new batches | Negative grammar in new batches |
|---|---:|---:|---:|
| Parent | 0.76792 | 0.76791 | 0.77622 |
| Revision 2 | 0.74115 | 0.74219 | 0.75010 |

This measures a change in decoding on the same panel. It did not change production serving, train a new document planner or improve the measured quality of the synthetic training population. The [parent failure analysis](r37-production-transfer-20261220/baseline-failures.json) also found that even perfectly replacing all 15 malformed answers would have raised the parent only to 0.81884. The parseable replies still missed 2,117 field facts.

## 9. What stopped and what remains on disk

At the stop request, three active process groups belonged to this work. They were terminated at 16:36:39 CET. The shell sessions exited and a process check found no remaining members of those groups. Five active delegated tasks were interrupted. The other delegated tasks had finished. No experiment was restarted to complete this report. Existing outputs and interrupted working directories were left in place.

| Work | Last recorded state | What cannot be claimed |
|---|---|---|
| Restored pair, `resumed/` | Control and revised predictions, scores, likelihood and decomposition exist | No result on the later `current` or `section` generation |
| Offline presence decode, `presence-decode/` | All four negative rebatches and aggregate finished | No deployment validation |
| Fresh-optimizer fits, `experiment/` | Fitted checkpoints and likelihood results saved. Parent decode exists. Control decode was interrupted, candidate decode had not run | No completed fresh pair free-generation score. `paired/` is a data directory, not evidence that `paired.json` was produced |
| R34v2 matched replay | Input and model preflight finished. The queued decode was waiting on the fresh pair and was stopped before launch | No new matched R34v2 score, no final combined `shared.json` from that queue |
| `section/` | Manifest, generation lineage and 336 HTML bills exist. The Paddle worker was terminated. Its shutdown log includes a multiprocessing semaphore cleanup warning. No completed capture records, DOM summary, screened pool or realism comparison | No OCR or evidence result can be inferred from the HTML-only test |
| `pdf-study/` | Working manifests, four visual review files and image directories exist. Source alignment, excluded pages and anonymization differences remained under review | No completed comparison of source images versus OCR resolution across the 50 bills |
| `learned-comparator/` and `placement-network/` | Proposed additional relationship scoring and neural placement studies. Directories were empty when checked after the stop | No trained model, accepted labels, scored comparison or integration from these tasks |
| Optional tare clipping | Two failing covers identified, investigation interrupted | No final root-cause finding or validated repair for those two covers |

### Software verification already performed

The evidence below comes from earlier runs. It is not a new suite run at the stop. These were selected suites and component benchmarks, not a complete certification of the repository.

| Check | Recorded result | Limit |
|---|---|---|
| Broad R37, audit, replay, transfer, renderer and R35 selection before the final section option | 2,232 passed, four multiprocessing fork warnings, 403.09 seconds in pytest, peak process RSS 1,520,084 KiB | An earlier attempt reported 46 failures and ten errors, including pinned HTML mismatches. The later selected suite passed. No final broad rerun after the section edit |
| Targeted section and continuation checks | 117 passed in 84.21 seconds | Covers targeted behavior only. The new 336-bill OCR pass was interrupted |
| Warm compilation of the saved 336 plans before the section option, after with default, and opt-in | Median 6.166 / 4.871 / 5.372 seconds. Peak RSS 129,712 / 130,868 / 130,484 KiB. Zero default HTML changes and 41 opt-in changes | Three timings per case with concurrent work. No speedup claim |
| Supplementary tare audit | 64 tests, Ruff and strict type checking reported passed. Audit took 12.23 seconds, peak RSS 159,052 KiB. A separate replay reproduced exports byte for byte | Additional offline audit only |
| Printed title and service audit | 47 tests, Ruff and type checking reported passed. Three-arm replay took 23.90 seconds, peak RSS 115,272 KiB. Aggregate matched | Single-batch verification cost rose by 0.94 seconds and 760 KiB in the offline check |
| Short training fits | Fresh control/revised took 229.39/250.13 seconds. Restored took 233.18/223.67 seconds. Peak GPU allocations in the same order were 9.07, 9.07, 8.10 and 8.04 GB | Training samples and concurrent workload differ |

The private scratch location was `/tmp/r37prod.8tzT8oUt/`, including `last-suite.log`, `test-section.log`, `section-before.log`, `section-after.log`, `section-run.log`, `presence-decode.log`, `o-section.log` and `decode-first-control.log`. Scratch files are local and may expire. Prior reports also contain their own timings and test boundaries. No new software tests, model fitting, generation, external calls or benchmarks were performed for the handoff.

## 10. What remains unestablished under the existing plan

The [five stages](r37-synthesis-development-plan-2026-12-19.md) describe what the synthesis system must demonstrate. The [four lettered steps](r37-structural-supervision-research-2026-12-20.md#8-proposed-build-order-and-release-decisions) describe the narrower work of learning from real documents. They are separate lists. Neither list counts jobs or predicts time remaining.

| Existing stage | What has been demonstrated | Outstanding requirement at the stop |
|---|---|---|
| 1. Reproducible baseline | Historical replay, traceable capture and comparison inputs exist for the reported controls | The last interrupted comparisons have no final records. Reproduction of historical results does not validate their labels |
| 2. Trustworthy answers | Source contradictions found and several removed. Some positive facts independently witnessed. Explicit unresolved states exist | **First open requirement.** Correct associations and omissions across an entire shipment, including competing owners, numeric roles, interruptions, party details, goods and negative cases. No reliable whole-bill error rate or certified release |
| 3. Faithful rendering | Full ordinary bills can be printed, captured and tokenized. Some specific losses were reproduced and repaired | Content-driven page assignment with preserved relationships across wrapping and continuation, plus attribution of residual losses. The optional contrast still had clipping |
| 4. Diversity and generalization | Local alignment and area models measured. Some structural gaps located. Several full-document controls rejected | No integrated learned whole-document planner, no richer Flow checkpoint and no demonstrated improvement across previously unseen form families |
| 5. Transfer and scale | One controlled small continuation comparison completed. Its primary test failed | A verified population, comparable evidence of sustained real extraction improvement over R34v2 and evidence for the intended UAE use remain absent |

| Structural supervision step | Where work ended |
|---|---|
| A. Construct references | Source mapping, physical observations, split inventory and several scoped AI review panels exist. Page endings, full semantics and independent human agreement are incompletely observed |
| B. Recover relationships | Detectors, candidate sets, classifiers and reviewers can identify many individual positions. Logical membership, ownership, repetition, page function and continuation remain only partly recovered |
| C. Determine which labels are reliable | A published research split with positive masks and supplements exists. There is no validated automatic method for assigning the whole fact-to-mention map, including negatives, across those bills. No agreed general error budget was demonstrated |
| D. Decide which generator to train | Local statistical controls exist. A matched comparison of measured versus generated structure and geometry, separately and jointly, was not completed. Modular planner plus Flow and unified generation remain design alternatives only |

### Which conclusions are warranted

* **Confirmed for specific cases.** Some original labels or printed material conflicted. Some geometry outputs were ignored downstream. Some content disappeared during fitting. Some correct evidence was outside the reader's search space. Some repeated IDs were difficult to associate. The optimizer restart could produce an immediate spike. Large malformed predictions offset gains on other bills in the completed trial.
* **Measured population differences.** Existing synthetic forms cover a narrower range of real input patterns under the recorded protocols. Repeated real conventions influence the metric. Changes in article length, reading order, local links or pilot yield do not by themselves establish improved extraction.
* **Open causal questions.** The evidence has not apportioned the R34v2 advantage among real examples, donor structure, synthetic diversity, schema, answer length, initialization, optimization, sampling, rendering and decoding. It has not established that the missing planner labels are the dominant extractor bottleneck, that a full mapping of every fact is a necessary precondition for every generator, or that a specific model architecture would close the gap. A whole-document mapping was the chosen direction of investigation. It remains an untested intervention at that scale.

## 11. Evidence index and workspace boundary

The snapshot was on branch `main` with HEAD `f74e2b01e4998b8d7bc0bc41b691503a80bb1e41`. The working tree contained tracked modifications and many untracked scripts, reports, tests and fixtures. HEAD alone does not capture this work. File presence and modification status do not establish authorship. Local source snapshots and digests cover particular experiments, not every file in the workspace. No changes were rolled back or committed as part of the stop.

### Repository records

| Topic | Records |
|---|---|
| Earlier scoring issues, fixes, other agent's observations and controlled input edits | [Independent audit](r37-independent-audit-2026-12-18.md), [fix audit](r37-v3plus-fix-audit-2026-12-18.md), [assessment cross-check](r37-assessment-cross-check-2026-12-19.md), [transfer mechanisms](r37-transfer-mechanisms-2026-12-18.md) |
| Encoder inputs, Flow and original project decisions | [Realism measurements](r37-model-input-realism-2026-12-19.md), [root causes](r37-synthesis-root-causes-and-flow-2026-12-19.md), [architecture options](r37-flow-architecture-and-reprocessing-2026-12-19.md), [development plan](r37-synthesis-development-plan-2026-12-19.md) |
| Reproduction, content and rendering | [Baseline data](r37-synthesis-baseline-20261219/README.md), [replay](r37-stage-1-reproducibility-2026-12-19.md), [evidence](r37-stage-2-evidence-2026-12-19.md), [rendering](r37-stage-3-rendering-2026-12-19.md), [whole bills](r37-stage-3-full-bills-2026-12-19.md) |
| Real structures and labels | [Methods and target definitions](r37-structural-supervision-research-2026-12-20.md), [corpus reconstruction](r37-structural-reconstruction-2026-12-20.md), [relationship readers](r37-relationship-recovery-2026-12-20.md), [dataset and API accounting](r37-generator-supervision-2026-12-20.md), [placement and scope](r37-scope-transfer-2026-12-20.md) |
| Generator changes, pilot and results | [Production transfer report](r37-production-transfer-2026-12-20.md), [per-arm measurements](r37-production-transfer-20261220/), [real score](r37-production-transfer-20261220/resumed.json), [decoder replay](r37-production-transfer-20261220/presence-decode.json) |

### Private files in the original workspace

Paths are relative to the project root. Private files may include nonpublic text, customer and contact information, images, identifiers, predictions and source mappings. The Markdown contains no source packet, credentials or authorization for disclosure. A checkout of the tracked branch alone will not contain these local records.

| Path | Meaning |
|---|---|
| `artifacts/r37-structure-20261220/ledger/` | Source observations, exposure and mapping information |
| `artifacts/r37-generator-data-20261220/dataset/` | Generator research split. SHA-256 of `_COMMIT.json` is `543596fe7f69741ea47e940b9ff27421a2ab9c8c1bbbfa8e64e397d662bff1cd` |
| `artifacts/r37-placement-20261220/training.jsonl` | 73-page annotation supplement. SHA-256 `c127cec70fa6503137ec52cff34d7b85722c8e5a1913b836f2b47c15148d5a5a` |
| `artifacts/r37-production-20261220/` | Parent of all paths in the remaining rows |
| `before/`, `after/`, `next-code/`, `current-code/`, `tare-code/` and `*-source.sha256` | Changed source snapshots and per-study pins. The current working tree can differ from a fitted arm |
| `control/`, `candidate/`, `next/`, `current/`, `contrast/` and sibling JSONL files | Generated documents, lineage, captures and extracted study inputs. `section/` is incomplete |
| `*-dom-evidence/`, `*-dom-supervision/`, `*-screened/` and `*-rescreened/` where present | Browser observations, positive span labels, decisions, support and candidate pools. `pilot.jsonl` and `all-positive-witnesses.jsonl` are experimental exports |
| `paired/` with `experiment/` and `repaired/` with `resumed/` | First and second matched training sets and corresponding model records. In each model directory `plan.json` identifies the comparison |
| `planner/`, `style/`, `cue-verification/`, `tare-audit/`, `synthetic-links/` | Private measurement code, summaries, numeric area parameters and optional experiment records |
| `real-links/`, `extension/`, `pdf-study/`, `reviews/` | Underlying private packets, judgments, address files and local analysis programs. The visual reconciliation is unfinished |
| `presence/`, `presence-decode/`, `cardinality/`, `loop-coverage/`, `first-effects/`, `unresolved/` | Offline diagnostics of decoder behavior, input patterns and uncertain positive witnesses |

The production transfer report was written during the experiments. Its final sections stop at the two real equipment reviews. The later completed decoder replay, updated common screening counts, optional trials and interruption status are recorded here. Old references to future work or past deferrals in linked documents describe the decisions at their respective dates only.
