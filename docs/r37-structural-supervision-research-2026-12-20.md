# R37 · Recovering document structure for planning and Flow

20 December 2026 · [Development plan](r37-synthesis-development-plan-2026-12-19.md) · [Full bills](r37-stage-3-full-bills-2026-12-19.md) · [Architecture options](r37-flow-architecture-and-reprocessing-2026-12-19.md) · [Measurements](r37-structural-supervision-20261220/scores.json)

**Implementation follow-up.** The [structural ledger and blind panels](r37-structural-reconstruction-2026-12-20.md) extend this research with two full rebuilds, a new ownership check, a verifier correction and an assessment of how often the proposed rows can supply a complete record. See [the decision gates](r37-structural-reconstruction-2026-12-20.md#6-next-decision-gates) for current status.

## Decision

**Build and independently score a structural annotation dataset before fitting another generator.** We can automate a substantial amount of measurement and candidate generation now. We have no validated automatic source of complete ownership, row membership, repeats, page purpose or stopping decisions. Those decisions are the most important missing supervision. A second round of training on the existing blueprints would still leave several of them impossible to express.

The most informative new observation is a controlled change on a real bill. The same row detector found **0 of 11** equipment groups from either general layout detector's top table crop. Both crops included all 54 selected OCR regions. A narrow, automatically proposed strip around the recurring identifiers gave **11 of 11** with the same model. Neither access to OCR nor finding a box labeled table was sufficient. The unresolved decision was which **part of a larger form** constituted the actual schedule. Several records on other pages remained difficult even with a human crop.

This is a research and decision report. The new measurements used private source documents, archived outputs, disposable diagnostic programs and local model inference. No generator, production environment, dataset, split, checkpoint, training recipe, acceptance rule or service changed. No source material left the machine. Only numeric results, role names and local panel coordinates and indices accompany this report. Nothing here establishes a downstream F1 gain.

### Where to start

- [Component diagnosis and the 96-bill controls](#1-what-is-holding-us-up)
- [Inputs, outputs and the unit of supervision](#2-first-define-the-training-contract)
- [Source joins and our own extractors](#3-what-we-already-have-and-how-to-process-it)
- [PDF, raster and typography measurements](#4-recover-geometry-and-style-in-two-channels)
- [Tool comparison and schedule experiments](#5-which-tools-can-actually-recover-structure)
- [Evidence across pages](#6-page-purpose-repeats-and-continuation)
- [Related shipments and split risks](#7-a-new-caveat-about-independence)
- [Order of work and model decisions](#8-proposed-build-order-and-release-decisions)
- [Versions, costs and result checks](#9-audit-trail-and-replay)

## 1. What is holding us up

The objective is a distribution of legible documents that makes an extractor solve the same kinds of association problems as it encounters on unseen bills. A useful document must be coherent, express each required claim, retain it under capture and provide enough observable evidence to infer its owner and meaning. Across documents the ways of doing that must vary realistically. The current controls succeed at different subsets of that objective.

| Layer | What we wanted | What was demonstrated | Consequence |
|---|---|---|---|
| Shipment and declarations | Mutually compatible dates, equipment, volumes, cargo and weights | 45 of 624 archived proposals and 6 of 96 fresh ones failed conservative checks. Equipment-specific capacity, VGM and dates can be inconsistent before rendering. | Keep the guard. Condition mutually dependent draws together and recompute dependents before committing a shipment. A structural learner cannot repair bad facts. |
| Communication and page function | Which facts to combine, repeat, move or interrupt, and why another page exists | Dedicated empty equipment requests went from 24 to zero, with 17 supplied and seven retired. Of 71 remaining narrative requests without rows or assigned spill, 34 repeated a description, 22 carried movement or freight among the inspected references, 15 carried none of the three. | Require an explicit obligation for each proposed group. Terms, copies, repeated references and continued cargo are different obligations. Neither filling all spare space nor prescribing a page count teaches that distinction. |
| Flow inputs and outputs | Adapt structure to the specific content and preserve relations | The 20-value first-page condition gives 218 distinct vectors for 624 bills. 202 share a vector with another equipment count. Actual pairs include 5 vs 20 containers and 12 vs 372 description characters. One cargo body slot cannot specify a variable number of row associations. | Supply variable-sized demands and explicit relationships. A stochastic sample can vary without being informed about the specific demand. |
| Flow to HTML | Changes in learned geometry should change the realized document | The previous joint intervention on later slots and geometry changed zero of 427 multipage HTML outputs. 576/624 covers used Jinja. This tests that interface and those controls only. | Before optimizing any new output, intervene on it, then measure HTML, physical geometry and final Paddle regions. Retain the renderer and evidence stages. Replace ignored controls or remove them from the objective. |
| Realization vs distribution | Preserve visible facts and real spatial difficulty together | All 11,024 planned fragments in the two compact controls passed the physical ink audit. They sharply reduced the number of regions, short captions and later pages. | Ink survival proves printing. It cannot assess how a model must interpret a page. Measure the region neighborhood around each fact after actual capture. |
| Independent reader | Distinguish unsupported evidence from incorrect labels and reader misses | Only 1/148 real descriptions independently supported, against 94/95 in each compact arm. In the revised ordinary arm, 34 previously supported paths became unresolved and 21 moved the other way. | Independently label a sample of decisions that the reader accepts **and** rejects. Unknown is a separate state. Filtering by this reader alone selects easy formats. |
| Transfer | Beat R34v2 on comparable fields and hold up on UAE imports | The earlier baseline used other supervision, schema and real data. The latest full-bill study did no training. | Input similarity and verification are preconditions. Neither estimates the F1 difference, the effect of deleting real training data or performance in the serving corridor. |

Sources are the [controlled full-bill results and interventions](r37-stage-3-full-bills-2026-12-19.md), [slot intervention study](r37-synthesis-root-causes-and-flow-2026-12-19.md#6-should-the-flow-models-be-retrained) and [condition reconstruction](r37-flow-architecture-and-reprocessing-2026-12-19.md#read-only-probe-on-the-accepted-population). The first-page output has 21 slots and globals in 258 numbers. The 57-dimensional continuation condition feeds 14 slots plus 22 globals. Some globals are useful. None can recover the omitted incidence graph of actual mentions by themselves.

### Why the best-looking metric gave the wrong decision

Same 96 proposals, same 6,146 populated canonical leaves, same capture profiles. A supported leaf is an independent reader decision. Geometry, order and shape coverage are the median share of historical real neighborhoods reached in 300 equal-sized natural draws at k=3. These are CPU views of the actual tokenizer and spatial alignment. This run did no neural encoder forward pass. See [the full protocol](r37-stage-3-full-bills-2026-12-19.md#how-to-read-the-comparison).

| Arm | Supported leaves | Multipage | Verified bills | Geometry | Order | Shape × position |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary before | 2,636 | 68 | 0 | 39.58% | 44.79% | 32.29% |
| Ordinary revised | 2,623 | 68 | 0 | 39.58% | 42.71% | 31.25% |
| Compact fixed | 4,984 | 3 | 0 | 5.21% | 10.42% | 0.00% |
| Compact conditioned | 5,231 | 8 | 0 | 5.21% | 5.21% | 1.04% |

The conditioned control almost doubled supported leaves over ordinary revised. Its median first page had **51** nonempty OCR regions and **518** region tokens. Ordinary revised had **106.5** and **1,005**. Historical real had **114** and **1,191.5**. The share of tokens in regions below 1% of page height was 0.5%, 51.6% and 75.1% respectively. Even with page and equipment counts balanced, shape × position coverage fell from 48.39% to zero in both compact arms on the common 31-per-pool comparison. Reading-order distances to another bill in the same arm also collapsed. The controls simplified the task.

The compact comparison changes several factors at once. The result isolates a failure of the **combination** and rules out page count as the entire explanation. It cannot identify the share of the training gap caused by Flow, language, rendering, target noise, sampling or training. Keep the controls as regressions. The aim is to retain difficult, evidenced cases without making their answers arbitrary.

## 2. First define the training contract

There are three directions of inference here. Mixing them would give a generator information it will never have at generation time, or teach it to imitate defects in the evidence pipeline.

| Process | Inputs it is allowed to see | Output | Used when |
|---|---|---|---|
| Structural annotation of real sources | Private original and staged PDF, page map, raster, native OCR, traceable old evidence, optional predictions and review | A partially observed document graph with source coordinates, uncertainty and masks | Offline once per version of the evidence |
| Planner and placement training | De-identified observed demand, optional policy, feasible styles and page constraints, paired with the known parts of the graph | Planner predicts presentation. Conditional Flow predicts layout. A joint model may predict both. | Fitting and controlled validation |
| Fresh synthesis | New coherent shipment, explicit disclosure requirements, medium and style controls, measurable text demand, random seed | Planned groups and pages, printable geometry, actual capture, final independently checked input and target | No per-sample real PDF, page, donor layout, teacher prediction or true future page count |

The central difficulty in reversing real bills is **what we never observed**. A document normally reveals only some facts about an underlying shipment. A missing printed address could mean unavailable information, omission, an off-page continuation, masking, poor capture or an annotation miss. A reverse pass can learn where an observed address is expressed and how it wraps. It can learn an omission probability only when the opportunity and decision are independently known. Start by conditioning on the required visible fact set. Keep selection of unknown or unavailable fields outside the learned visibility loss.

### What one example must contain

| Object | Minimum data and invariants | Training use |
|---|---|---|
| Private provenance | Original and staged hashes, selected-to-original page mapping, receipt, raster and native hashes, dimensions, crop and rotation, transformations in both directions, model and environment versions, family and split | Reconstruct the evidence and prevent overlap. Do not feed identity to the generator. |
| Observation | Immutable ordered region index, polygon, box, text, confidence, clipping and token span after the real serializer. Separate PDF glyphs, paths, visual detections and registration error. | OCR sequence and visual layout can disagree. Keep the actual sequence for extraction. Keep logical reading and physical proximity as separate relations. |
| Entity and demand | Anonymous stable fact and entity IDs, semantic type, owners, goods to equipment links, quantity and unit level, occurrence eligibility, cardinality, widths under candidate styles, line-break opportunities, unbreakable runs, character class and script | Both models see information available before printing. For training, estimate this from attributable content. Mask unknown text. Preserve within-document equality under replacement. |
| Occurrence | Fact ID or explicit non-target role, source character ranges including multiple pieces, physical region links, printed variant and relationship to other occurrences | Distinguish a repeated number from a second identifier, a spelling variant from another party, a total from an item, and a caption from a value. Include other offices, references, boilerplate and blanks. |
| Structure | Page sequence, multiple page functions, block membership, caption scope, parent/child, table, track, physical row, logical record, cell, span and blank, continuation, summary, repeated header, interruption, ending status | Variable-length planner output. A logical record can span several physical rows, resume on a different page or be inline. Preserve competing interpretations until resolved. |
| Placement | Page frame, normalized parent-relative extents, shared boundaries, alignment, padding, indentation, usable measure, font and pitch with provenance, occupied ink and OCR bounds separately | Conditional Flow output and physical calibration. A last printed character gives a lower bound on usable space. It does not locate the right cell wall. |
| Per-attribute evidence | Candidate alternatives, evidence references, detector/version, measured vs inferred vs reviewed, applicable mask, corroboration, rejection reason and uncertainty | Apply losses only where that particular decision is supported. Valuable geometry on a semantically ambiguous page still contributes. |

Store the observation ledger privately. Publish a training view with synthetic local IDs, masked content features, finite coordinates, units, explicit unknowns and links back through a restricted key. Never train on literal customer strings, source paths or detector metadata as style indicators. Keep OCR error, scan skew and broken words in the observation channel. Adding them to the intended typography and then running Paddle again would apply some distortions twice.

### What the models would learn

1. **Facts stay under independent control.** The domain sampler supplies the transport, party, goods, equipment and allocation graph and any required omissions or presentation policy. Distinguish required facts, optional verified opportunities and unavailable inputs. For each value compute an advance profile in allowed fonts and widths. Include widths of unbreakable chunks and counts of dependent entities. The generator should not get the target serialization order, realized OCR count, actual number of pages, original carrier template key or future spill as a shortcut.
2. **Planner input → output.** Condition on that set, constraints and sampled document style. Predict references into it, mention types, competing non-target groups, table vs inline vs repeated summary, logical group structure, page functions and state transitions. Model headings and company material as scoped content, with lengths and attachment points. A repeated mention points to the same fact. A second owner is a separate entity. The emitted graph must account for each required fact and every planned page. A continuation can refer past an intervening terms sheet. Predict another page or end only where a terminal decision is supervised.
3. **Placement input → output.** Condition on the graph, proposed page frame, measurable text alternatives and the previously realized state, including unfinished groups. Predict geometry for the actual active groups, shared tracks, relative boxes, baselines, spacing and correlated style. Regress each shared boundary once. Represent spans and alignment discretely. Keep orientation and dimensions explicit. Use a matched fact and occurrence key so reordering a list cannot reassign supervision. Mask padding, unresolved and absent items separately. Do not silently drop overflow above a fixed training length.
4. **Fit and observe.** The existing printable representation measures real glyph advance, wraps and paginates. A fitter may report infeasible content and request a different grouping or continuation. Record every replan and reject an unresolved omission. Compare proposed with realized dimensions and relations. Run the existing capture and PP-OCRv6 route, serialize actual native regions and check token cutoffs. The final independent decision must use only observable evidence. A valid rendering plan does not justify an invisible answer.

For example, consider an invented bill with two containers, three seals, one shared cargo line and a total. A planner can put the aggregate on the first page, put two logical equipment records on a rider and repeat the bill number on both pages. A second seal can take a second printed line under the first record. The identifier at that record can serve both equipment identity and the cargo link. The total must stay a summary. A seal with no established owner has a known printed location but an unknown owner edge. If the last sheet was cut off, the terminal label is unknown too. We can train position and some structure without pretending that the ambiguous seal belongs to the nearest container or that no more seals exist.

For a modular first experiment, train the planner's categorical and pointer decisions separately from continuous Flow, with document-normalized losses over licensed nodes and edges. A unified learner can own both decisions given the same data. The [training alternatives and objectives](r37-flow-architecture-and-reprocessing-2026-12-19.md#c-training-alternatives) spell out the continuous path and controls. [LayoutFlow](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/05246.pdf) is a precedent for mixed categories and boxes. It does not validate multi-page ownership or termination here. A separate model for **recovering** relations from original observations would run offline. It has a different input and objective from either generative candidate.

## 3. What we already have and how to process it

### Register sources and split first

Re-run [the inventory audit](../scripts/audit_r37_flow_sources.py) as in [Stage 1](r37-stage-1-reproducibility-2026-12-19.md). The study uses SHA-256 `be65217845cf45b8ad56988ebbb2d648cea23e88787c5462a19fa1d4f093b804`. It joins 1,870 staged source PDFs to 3,594 selected rasters and native recognition records with 392,519 OCR regions. Label provenance is 490 historical real, 1,087 ordinary R33 silver, 286 relaxed silver and seven LLM layout. These categories describe the source recipe. They do not certify its structural accuracy.

- 4,450 original pages → 3,888 staged → 3,594 retained. 76 documents lost 562 pages before OCR and 134 lost 294 after staging. The intersection is 39 documents. Mark 171 as incomplete and 1,699 as count-intact. A last observed page in either group still needs a meaningful end decision. Preserve attachments, duplicates, terms, unrelated material and uncertain boundaries as separate states. Retrieve original pages before assigning missing labels, and process those needed to resolve censored endings through the same OCR recipe.
- Verify content bytes, page order, raster coordinate frame and the native array itself. Previously 349 page counts of recognized regions differed between blueprints and native inputs. Use the actual region indices. Preserve the mapping from pre-clipping material, any page rotation, crop, annotations, rendered dimensions, PDF points and top-left raster pixels. Keep exact bounds and polygons even if a model consumes a normalized projection.
- Partition by source and related shipment **before** fitting thresholds, page priors, relation models, planner, Flow, styles or candidate selection. Exclude protected material from fit and selection. Cross-fit any learned proposals on disjoint source groups or flag the result in-sample. Audit form families separately. A common page of legal text should be deduplicated and quarantined for page scoring without collapsing unrelated transactions into one family.

### Recover existing semantic evidence before running models

There are three valuable, overlapping archives. Counts below describe what can be proposed, including ambiguous and stale labels. They cannot be added to estimate independent training volume.

| Archive | Verified join | Reuse |
|---|---|---|
| `artifacts/kie-training/datasets/mpci-bl-combined2174-current-policy-v1/lineage.jsonl` plus pinned annotations | **1,399** different original PDF hashes, including 490 gold, 753 ordinary silver, 153 relaxed silver and 3 LLM layout. 64,832 field evidence entries and 1,020 relation groups. | Recover page citations, OCR excerpts and historical paths. Record review status, warning and relationship basis. The remaining 471 sources lack that join. |
| `artifacts/synthesis-templates/mpci-bl-v7-paddle-reviewed/r31/printed-casing-20261109/catalog.json` with overlay and transfer files | **376/456** intersect by PDF hash. 337 by the initial ID join plus 39 aliases. All 376 are in the previous 1,399. All 683 retained pages and 60,309 region texts, boxes and indices match native data. | Prefer these exact character offsets to fuzzy search. Preserve typed links independently of how the old code used them to fill a template. No template copying is necessary for generation. |
| Historical R33 mining and recovery | 906 linked silver sources in the first archive. Of 12,782 eligible predictions, 11,012 have a comparable historic field, 10,095 agree on normalized path and value, 9,622 also match old cited value and Paddle on that page. | Requiring one predicted use of the value and one containing line across the bill leaves **5,865** candidates across **886** documents. Includes 1,258 party names, 1,313 equipment IDs, 1,336 seals. Another 358 predictions disagree at the path but exist at another path. Preserve those disputes. |

**Reconstruct the first join.** Resolve the pinned annotation bytes and original source SHA, verify original page count, zero and one based indices, joined OCR and page hashes using `records.jsonl` and the cited literal inside each excerpt. Match original PDF hash to the Stage 1 manifest, never the anonymized R34 target string to the original page. Of 1,399 matched originals, 30 have a different staged hash. For a strict comparison set those aside. For deployment verify the clipped-to-original page registration before transferable offsets are accepted.

On 1,369 byte-identical PDFs, take retained-page citations with at least five uppercase alphanumeric characters after removing punctuation and whitespace. Count a strict hit if the value occurs once in exactly one same-page Paddle region and only one old field or relation path claims that page and value. Replace that page by the next page from a different document of the same stored role, cycling in lineage order, for a negative control. Keep the candidate value and ownership test unchanged.

| Subset | Eligible citations | Strict hits | Wrong-document hits |
|---|---:|---:|---:|
| All | 58,905 | 25,034 | 1,075 |
| Also require original case and literal form once | 58,905 | 24,121 | 744 |
| Bill number, normalized | 1,054 | 633 | 0 |
| Parties, normalized | 22,393 | 9,813 | 392 |
| Freight, normalized | 1,640 | 1,038 | 389 |
| Allocation relation citations, normalized | 2,772 | 0 | 0 |

At least one strict hit occurs on 876/1,224 later pages, including 177/298 tagged `legal_terms`. This could be a repeated reference, mixed page or an incidental match. It is unsafe to mark every such page negative. The mismatched control demonstrates why a common freight term is weak evidence even at an exact string match. It does not estimate the error rate within a real bill.

**The zero in the last row diagnoses a bad labeling rule.** Allow compatible paths and 2,067 relation citations match a single line on their referenced page. In 1,927 cases the same page and value is cited by both `containers[].containerNumber` and `goodsItems[].containerAllocations[].containerNumber`. Those citations span 939 of 994 relation groups on the byte-identical subset. Of those 939, the old basis is quantity reconciliation for 718, row alignment for 142 and membership for 79. Only the second even purports to describe row placement. Save the occurrence once and retain the compatible links, separately masking inferred row geometry. Directly assigning one class per line would delete this useful structure.

**Reconstruct the template join.** Verify template, transfer and source digests and native fingerprints. Prefer a unique overlay override matching key and byte range, else only the archived `exact_measured_owner_candidate` when no override applies. Verify every expected substring against the raw region using its character offsets. Retain the ordered physical spans and sorted target paths per source. Of 24,646 slots with paths and spans, 23,589 are fully on exact retained observations. Deduplication leaves 22,603 tuples, 17,153 with one target path. 3,050 of these involve later pages in 198 documents. Even among single-path tuples, **3,813 of 12,595** involved regions carry multiple distinct paths across tuples. Byte offsets in a transfer record must never be treated as character offsets in a native region.

**Reconstruct silver agreement.** Use `artifacts/macro-layout-pilot-v1/silver-mining-885.jsonl`, `artifacts/macro-layout-flow-v4/untapped-silver-r33.jsonl` and its `tail-recovery/recovered-*.jsonl`. Compare the same indexed paths after mapping old container and equipment names. Use bill number, non-carrier party names and contacts, route names, vessel, equipment IDs and seal numbers. Addresses excluded for this join. Require at least five normalized characters, retain the first-pass broader counts separately and require the old quoted raw value on the cited page for the stronger subset. The last condition on one line means one containing line, which can still contain multiple substrings. The retained R33 output is evidence of what was emitted. Exact adapter identity cannot be inferred from a missing checkpoint digest. These sources share history and errors.

### What our own extractors can contribute

**Use them as sources of candidate facts and disagreements.** They can propose normalized identifiers and owners, help locate competing mentions and flag difficult samples. A seq2seq prediction still needs a separate alignment to source offsets. The [spatial roles](../src/document_ocr/training/spatial_alignment.py#L42) encode input structure. The [span preference objective](../src/document_ocr/training/grpo_trainer.py#L2317) concerns output token differences. Neither supplies verified ownership boundaries or a table graph.

I replayed saved predictions on the same 60 validation page arrays in R34 and R35. Use `data/curated/mpci-bl-r35-paddle-spatial-v1/validation-r35.jsonl` as the comparison. Take only the emitting run's schema-valid generations. Compare tuples of document, indexed field path and uppercase alphanumeric value of length at least five. Include bill number, party name, address line, contacts, route names, vessel name, equipment ID and seal number. Canonicalize old seal-array paths. Require a single use among eligible predictions and one containing OCR line in the entire document. Match against the full eligible R35 set. Of 1,092 eligible reference strings, 896 hit a line and 567 are themselves single-use and single-line. The prediction denominator is different.

| Saved predictions | Schema-valid documents for individual run | Matched R35 path and value / emitted candidates |
|---|---:|---:|
| R33 step 1,188 | 56 | 474/518 |
| R34v2 step 1,500 | 56 | 460/500 |
| R34 span-DPO v2j step 20 | 57 | 475/511 |
| R37 v2 step 186 | 47 | 357/400 |
| R37 v3+ step 130 | 42 | 316/373 |
| R33 ∩ R34v2 | — | 444/463 |
| R33 ∩ R34 span-DPO | — | 456/473 |
| R34v2 ∩ R37 v2 | — | 337/346 |
| R34v2 ∩ R37 v3+ | — | 310/316 |

Stricter agreement trades away coverage. The R33 and span-DPO intersection supplied candidates for 54/60 documents. Even the strongest-looking intersection is selective and evaluated on previously used validation data. The same line can contain two owners, and a normalized string can be a substring of the wrong number. In a separate R35-specific comparison the two R37 runs agreed on 61 typed party identifier tuples, of which 55 matched the reference set of 142. Removing type produced 62/65 against 141 distinct references. Keep type and caption evidence explicit. Do not select a model by this pilot, discard the remaining tail or use predictions to judge their own correctness.

**What old layouts already tell us.** On the 1,369 identical sources select a first-page cited value of at least five characters occurring once on one Paddle line, claimed by one ordinary path, with one identified line per selected role. Check its normalized center against the stored first-page `fine_slots` in `artifacts/macro-layout-flow-v5/page0-blueprints-v4.jsonl`. Compare the same role on the next source in sorted source-ID order. Count missing slots as misses.

| Role | Own slot | Next source's slot |
|---|---:|---:|
| Shipper | 1,003/1,038 | 578/1,038 |
| Consignee | 208/224 | 133/224 |
| First notify | 214/226 | 96/226 |
| Delivery agent | 124/274 | 14/274 |
| Bill number | 264/429 | 68/429 |
| Vessel | 645/948 | 111/948 |
| All 11 tested roles including route places, ports and forwarding agent | 3,494/4,591 | 1,124/4,591 |

Delivery-agent slots were absent for 123 of 274 candidates. Use the existing slots to prioritize searches. Never veto an office because a slot is missing. The test measures containment in source blueprints with shared supervision. Learned placements require a separate test. A broad shipper box has a high accidental hit rate.

## 4. Recover geometry and style in two channels

### Visible PDF objects

Use [PDFium page object controls](https://pdfium.googlesource.com/pdfium/+/refs/heads/main/public/fpdf_edit.h) and [pypdfium2 positioning, rendering and process guidance](https://pypdfium2.readthedocs.io/en/stable/python_api.html). Work on private in-memory document instances, never save modified originals. Isolate PDFium by process. Use the receipt scale, rotation, annotation flag, white background, forms and RGB channel convention. Initialize form handling before loading pages that need it. A preliminary path test without form initialization produced a pixel mismatch. Reject a mismatch before attributing any difference to a removed object.

1. Re-render and compare every pixel to the saved OCR raster. All 3,594 matched on this environment. The four corners mapped back exactly. 168 selected pages in the pre-clipping comparison also matched their original render. The stored renderer and PDFium versions on the text-object pass were 5.12.1 and 152.0.7947.0.
2. Enumerate text objects recursively to depth 30. Deactivate them in memory, render again and find the maximum absolute RGB channel change per pixel. Of 1,824 pages with text objects, 1,724 had visible change at 32 or higher, 91 were invisible-only and nine had no change. The remaining 1,770 have no text objects. Invisible-only pages yielded **1,600** nominal text matches with IoU at least 0.5. Text extraction and box overlap alone would admit invisible OCR layers.
3. Map each uppercase alphanumeric PDF character to its original glyph index. For a unique normalized native line of at least four characters, require a unique occurrence in the page character stream, valid in-bounds glyph boxes, enclosing box IoU at least 0.5 with the Paddle region, changed pixels of at least 32 inside every matched glyph box, a single named painting style with nonzero scale, and at most one raster pixel of baseline spread. These are exploratory filters. A difference anywhere in a glyph rectangle is a visibility check with possible overlap errors. Rotated and mixed-style text deserve separate treatment.
4. Save the original signed nominal size and matrix. Use the magnitude of size times `hypot(c,d)` as a vertical scale estimate and `hypot(a,b)` on the horizontal axis with the same magnitude. 17,204 strict matches had negative raw sizes. The magnitude is the relevant physical measure. Retain the origin, advances, font embedding status and uncertainties. Measure actual occupied ink separately from available space.

| Measure | Observed |
|---|---:|
| Strictly aligned native regions in first pass | 119,304 / 392,519 |
| Pages with one or more | 1,710 |
| Pages with ten or more | 1,644 across 833 documents, 831 covers and 813 later pages |
| Ten or more at IoU 0.3 / 0.7 | 1,653 / 1,574 pages |
| Embedded-font matches and pages with ten or more | 97,023 and 1,409 |
| Vertical size estimate p10 / p50 / p90 in PDF points | 4 / 6.25 / 9 overall, 5 / 7 / 9 covers, 4 / 5.65 / 9 later |
| Absolute relative error of Paddle height in points vs vertical estimate | 10% median, 24.7% p90 |

A fresh worker pool matched raster pixels and page metrics on all 1,824 pages but 921 anchor entries changed on 54 pages. Of 910 comparable shifted entries, 908 were explicitly nonembedded, two mixed. Horizontal drift reached eight pixels. Strict coverage changed to 119,295, with 12 lost and three gained. Persist the actual measurements, rendering build and font inventory. Prefer repeatable embedded observations for high-confidence geometry. A matching raster does not guarantee bit-identical extracted character bounds.

### Vector rules and raster candidates

In another pass disable only `FPDF_PAGEOBJ_PATH` objects, render, subtract the original from the path-disabled RGB with saturation and convert the positive difference to grayscale. At level 32, 1,485 of 1,567 path-bearing pages had darkening attributable to paths. For a rough long-rule screen, open the binary difference with horizontal length floor(0.18 W) and vertical length floor(0.065 H), one pixel across. Count contiguous active projection runs no thicker than 0.5% of the perpendicular dimension. 1,374 pages had both directions. Count six horizontal and three vertical tracks as a diagnostic of potentially rich ruling. This does not require intersections. It can miss shaded, broken, white and short rules, and can include ornaments.

| At level 32 | Both rich ruling and ≥10 type anchors | Ruling alone | Type alone | Neither diagnostic |
|---|---:|---:|---:|---:|
| Covers | 656 | 26 | 175 | 1,013 |
| Later pages | 321 | 16 | 492 | 895 |
| Total | 977 | 42 | 667 | 1,908 |

[Threshold sensitivity and counts](r37-structural-supervision-20261220/graphic-pilot.json) show 922, 1,019 and 1,019 pages over the ruling screen at difference levels 16, 32 and 64. Lower thresholds can merge or thicken tracks. Treat these as search cues. The strongest PDF channels overlap substantially. Training only on the intersection would select a very particular population.

I checked the existing [ruled form extractor](../src/document_ocr/synthesis/direct_layout/macro_layout/extractor.py#L312) on all retained pages at its default 800-pixel setting. It reproduced every saved visual cell count. The 293,322 proposals come from multiple pairs of horizontal lines, up to 11 apart, with a top-left ordered cap of 160. For each native box take its center divided by raster width and height and count inclusive candidate containments.

| Location | Zero | Exactly one | Multiple | More than five, subset of multiple |
|---|---:|---:|---:|---:|
| Covers | 44,704 | 6,220 | 169,302 | 130,579 |
| Later | 106,409 | 7,884 | 58,000 | 33,844 |
| Total | 151,113 | **14,104** | **227,302** | 164,423 |

Only 3.59% have unique containment. Even a unique enclosing rectangle need not be the right cell. Some regions legitimately sit outside tables. Retain detected line segments and possible parents. Construct local adjacent faces, T-junctions and spanning regions with evidence for broken rules and borderless tracks. Do not flatten nested form boxes into peer training cells. The [old imported layout path](../src/document_ocr/synthesis/direct_layout/macro_layout/extractor.py#L1537) also uses only selected non-text classes. Running a new detector alone will not change this representation.

### Where PDF information is missing

The native channel covers all 392,519 boxes, each positive-area and within its declared raster. As a calibration probe, sort by vertical center, take the first subsequent box left-aligned to within half the source height, require center gap 0.6–2.5 source heights and shorter/taller height ratio at least 0.8. Stop at that first aligned candidate, including on failure. This gives 101,708 potential spacings on the 1,770 pages without text objects, with ten or more on 1,623 of them.

On painted pages, 58,686 candidate pairs had strict PDF anchors at both ends. 52,885 had the same style. Median and p95 absolute error in vertical center spacing versus baseline spacing were 0.5 and 1.5 pixels overall, 0.5 and 1 for matching styles. Only 21,295 pairs were consecutive in native order. Preserve native order, geometric adjacency and logical continuation independently. This provides a useful estimate of pitch on the calibrated subset. It does not certify paragraph membership or accuracy on scans.

For calibration, use the visible subset to predict distributions of line height, pitch, spacing and relative emphasis from image and OCR features. Test held-out PDFs, then actual scans with separate adjudication. Use interval or ordinal style estimates when exact type is unknowable. Fit body, caption, heading, fine-print and tabular styles jointly within documents. Re-render held-out, anonymized demand under matched capture and compare **Paddle** dimensions and split/merge patterns. A universal 6.25-point setting would be an unjustified intervention.

## 5. Which tools can actually recover structure

### Tool decisions

| Component | Recommended use | Evidence and limits |
|---|---|---|
| Existing PP-OCRv6 capture | Immutable text, split and merged regions, order, confidence and coordinates for training and evaluation | Preserve the saved page array. Separate all additional detection and re-OCR attempts into registered side observations. |
| [PP-DocLayoutV3](https://huggingface.co/docs/transformers/model_doc/pp_doclayout_v3) and [Docling Heron](https://huggingface.co/docling-project/docling-layout-heron) | Parallel candidate generation for larger regions, nested forms, tables, headers and surrounding material | Tested both on 185 matching pages. Their vocabularies and granularity differ. Keep scores, overlapping boxes, order and raw detector output. A form may contain a table. See the [Docling model report](https://arxiv.org/abs/2509.11720). |
| PaddleOCR PP-StructureV3 | A comparison pipeline in an isolated environment, if its extra stages add measurable value | The project Paddle environment has PaddleOCR 3.7.0, PaddleX 3.7.2, Paddle 3.3.1 and OCR core. The [3.7 wrapper](https://github.com/PaddlePaddle/PaddleOCR/blob/release/3.7/paddleocr/_pipelines/pp_structurev3.py) rejects `ocr_version="PP-OCRv6"`. The [PaddleX release config](https://github.com/PaddlePaddle/PaddleX/blob/release/3.7/paddlex/configs/pipelines/PP-StructureV3.yaml) selects PP-DocLayout_plus-L and PP-OCRv5. Installing [document parsing extras](https://www.paddleocr.ai/latest/en/version3.x/installation.html) does not make those outputs identical to our OCR. |
| Paddle table components | Next untested comparator for blank cells, ruled and borderless tracks | Try separate [wired and wireless cell detectors](https://www.paddleocr.ai/latest/en/version3.x/module_usage/table_cells_detection.html) plus topology. [Structure documentation](https://www.paddleocr.ai/latest/en/version3.x/module_usage/table_structure_recognition.html) warns against relying on standalone SLANeXt box coordinates. Log the origin of each box. The [layout pipeline](https://github.com/PaddlePaddle/PaddleX/blob/release/3.7/paddlex/inference/pipelines/layout_parsing/pipeline_v2.py) modifies regions, and [table processing](https://github.com/PaddlePaddle/PaddleX/blob/release/3.7/paddlex/inference/pipelines/table_recognition/pipeline_v2.py) can infer missing boxes from OCR. Such boxes are dependent on the OCR evidence. |
| [Docling TableFormer](https://github.com/docling-project/docling-ibm-models/blob/v4.0.6/docling_ibm_models/tableformer/data_management/tf_predictor.py#L524-L556) | Table structure and assignment of existing native tokens within a candidate crop | Tested accurate mode. Audit matched, lost, duplicated, combined and split tokens against the input every time. Preserve raw offsets and coordinate transforms before export. See [Docling's integration](https://github.com/docling-project/docling/blob/v2.159.1/docling/models/stages/table_structure/table_structure_model.py#L249-L375) and [table data types](https://github.com/docling-project/docling-core/blob/v2.110.0/docling_core/types/doc/items/table/table_data.py#L20-L52). |
| [Microsoft Table Transformer v1.1 All](https://huggingface.co/microsoft/table-transformer-structure-recognition-v1.1-all) | Independent image-based row, column, header and spanning-region proposals | Tested row predictions with a deliberately simple native association step. The [project](https://github.com/microsoft/table-transformer) also supplies full postprocessing and GriTS. A physical row alone cannot resolve a multi-line logical shipment record. |
| Own models, existing OCR evidence and older GLM table outputs | Semantic anchors, alternate parses and disagreement review | Use old data through pinned references. Keep reconstructed cells with source support separate from ungrounded text. A text generator can normalize away deliberately distinct references. |
| Local learned relation scorer if justified | Rank parent regions, records, owners, repeated mentions and continuation alternatives using local evidence and directed links | Compare against geometry and constraint baselines first. [DocStruct](https://arxiv.org/abs/2010.11685) and [FormNet](https://aclanthology.org/2022.acl-long.260/) motivate structure beyond serialized text. Neither validates cross-page B/L ownership. Evaluate it on this corpus before use. |

No full Docling PDF conversion, complete PP-StructureV3, Paddle cell model, new VLM or new network training was run. For an additional GLM screen, use `artifacts/glm-ocr/views/mpci-bl-combined487-table/runs/glm-ocr-table-mpci-bl-combined487-v1/dataset/table-pages-58fe7f56985aed56.jsonl`. Of 881 entries, 555 linked by a raster hash occurring once in each source. Verify the raw table text hash, take explicit paired HTML `td` or `th` tags, strip nested tags, decode entities and normalize uppercase alphanumerics. 528 pages yielded 14,210 tag pairs. Of 9,612 with six or more characters, 4,733 equalled exactly one whole normalized native region and 4,618 were contained in exactly one region. A duplicate substring in another line can disqualify an exact line in the latter test. This narrow text screen omits other table formats and establishes no topology or ownership.

### Paired layout pilot

I sampled in **stored** role strata to exercise later-page functions. Exclude every document containing one of the exact raster matches to protected material listed in the source audit. Hash the ASCII concatenation `r37-struct-20261220|` and lowercase raster SHA-256, using SHA-256 again. Visit `first_page` first, then other roles in sorted order. Sort within each by that digest and keep the first occurrence of each distinct raster across the panel. Take 96 covers and up to 12 pages per other role. Only five `container_list` were available. The result is **185 pages from 176 PDFs**, 16,313 native regions, 16,294 nonempty positive-area boxes. It is an exploratory, role-enriched sample. The later family and transaction checks below were not applied to it. Do not treat it as a new holdout.

Run the two object detectors on identical hash-verified RGB rasters, FP32 batch four with their paired image processors. Scale detections back to the original page. Apply the class mapping of each checkpoint. At score 0.5 count the regions whose centers are enclosed by any predicted area or specifically by a `table`. For the identifier diagnostic require the **entire** uppercase alphanumeric region to match `[A-Z]{3}[UJZ][0-9]{7}`, pass the [project check digit](../src/document_ocr/label_schemas/mpci_bill_of_lading.py) and occur in only one such region on that page. For heading points use normalized SHIPPER, CONSIGNEE, NOTIFY or NOTIFYPARTY. No party names or numbers are in these results.

| Probe | PP-DocLayoutV3 | Heron |
|---|---:|---:|
| Pages with a table at scores 0.30 / 0.50 / 0.75 | 160 / 145 / 104 | 134 / 93 / 49 |
| Identifier points inside a table at 0.50 | 102/110 | 80/110 |
| Pages with two or more IDs and one table covering all of them | 16/16 | 12/16 |
| Party heading points also inside tables | 64/101 | 15/101 |
| Nonempty centers inside no proposal of any class | 2,944 | 579 |
| Centers inside multiple proposals of any class | 966 | 8,425 |

At 0.5 either found a table on 154 pages, both on 84. On only 46 of those 84 was there even one cross-model table pair with IoU ≥0.5, and 42 at ≥0.75. Heron also predicts `form` on 75 pages at this threshold. A party heading inside a large form is often a reasonable observation. The models are proposing different nesting levels. The first question after detection is where within the proposed parent a schedule or party block begins and ends. Neither precision nor equivalent uncertainty at equal thresholds has been established. [Results by role and threshold](r37-structural-supervision-20261220/layout-pilot.json).

### From a proposed table to a correct equipment group

A single reviewer selected ten schedule regions on ten different real PDFs from that panel and traced 85 complete equipment records, including subordinate lines. The labels were made after initial TableFormer outputs were available. The pages were visually selected, the labeling was retrospective and the pilot is small. This is a failure analysis with **no blind model ranking**. It includes a tilted schedule, a headerless list, partial carry-ins, ID fragments, stacked seals, service lines, adjacent totals and a blank column. All ten are later pages, three stored as `container_list` and seven as `tabular_ctr_cargo`. Three comparatively easy schedules account for 39/85 records.

- A reference group is a **set of native indices**. Exclude headings, totals and incomplete leading records without an owner. Exact recovery requires a non-header proposed row with precisely that set, no missing or extra region. Pair recovery requires all ID pieces and the chosen weight in a row containing no ID or weight piece from another scored group. The chosen value is the primary printed weight, using the separate net measurement in panel 180 and a combined service and weight token in 184. Neither metric certifies weights, units, columns or semantics. Additional rows can be unscored legitimate information.
- The known-crop arms select all nonempty native regions centered in each manually selected rectangle and retain those same tokens under expansion by round(half their median height) pixels per side. The [existing line grouper](../src/document_ocr/synthesis/evidence/allocation.py) is a baseline on those same 751 inputs. TableFormer receives original RGB, crop and one token per native region with its original box. Use cell matching, union token indices by start-row index, exclude a row containing a column-header cell and check row spans. All known-crop outputs had unit row span. Both passes preserved all 751 tokens once, with exact text. An independent repeat reproduced all 20 responses.
- For automatic selection, use the highest score `table` at ≥0.5 per page per model. Round outward and clip to the page. For the expansion study use half the median height of nonempty region centers in the unrounded box. TableFormer receives all nonempty centers within the resulting crop. The image-based row test sees all page regions for association. No manual index or crop guides the automatic arms. All ten had a candidate from both detectors.
- For the row test use the [Microsoft structure resize](https://github.com/microsoft/table-transformer/blob/main/src/inference.py#L25-L46), longest edge 1,000, aspect retained, bicubic. Compare 800 bilinear as a sensitivity check. Project boxes back to the page. At 0.5 discard centers in predicted column headers. Keep a region only if its center is inside exactly one row. Group by that row. This is a transparent probe of the raw TATR component. It does not evaluate Microsoft's entire canonicalization pipeline. The comparison at 800 varies interpolation as well as scale.

| Crop → assignment | Nonempty proposed rows | Exact / 85 | Pairs / 85 |
|---|---:|---:|---:|
| Known region → local line baseline | 241 | 39 | 74 |
| Known → TableFormer | 113 | 53 | 66 |
| Known expanded → TableFormer | 89 | 65 | 76 |
| Known → TATR 1,000 | 100 | 70 | 77 |
| Known expanded → TATR 1,000 | 100 | 73 | 79 |
| Known / expanded → TATR 800 | 100 / 106 | 62 / 68 | 77 / 80 |
| PP / PP expanded → TATR 1,000 | 94 / 96 | 61 / 60 | 67 / 67 |
| Heron / Heron expanded → TATR 1,000 | 85 / 81 | 57 / 57 | 65 / 62 |
| PP / PP expanded → TableFormer | 93 / 92 | 56 / 55 | 70 / 70 |
| Heron / Heron expanded → TableFormer | 97 / 73 | 54 / 47 | 65 / 63 |

The TATR result was complete for all traced records on only three of ten sheets with either unexpanded automatic detector. The best known expanded tally recovered more groups than the original crop and fewer complete sheets, four vs five. Under TableFormer the automatic PP tokens were conserved, 836/836 and 837/837. Heron conservation fell to 743/755 and 741/755. All losses came from panel 175, including three traced tokens per run. A second execution confirmed the losses. Preserve unmatched inputs and record the reason.

**Where errors enter.** Holding the predicted image rows fixed, I repeated attachment with only the originally selected 751 indices available. Every TATR exact and pair tally in the 1,000-edge comparison stayed the same, including every individual case. This rules out extra candidate OCR tokens as the explanation for these losses. The crop affects which pixels and scale the model sees, including material missing from the crop. It can change inferred rows even when no relevant OCR region is missing. [Controlled attachment comparison](r37-structural-supervision-20261220/factor-pilot.json).

**Agreement is useful for ranking.** On the two expanded known-crop methods 66 proposed sets coincided, covering 65 traced records. On automatic PP crops the two methods agreed on 59 sets, covering 56. Heron gave 60 sets covering 54. An untraced group is not automatically a false positive, and agreement can share a wrong header or missing record. Retain both disagreement and unassigned regions for review. [TableFormer automatic results](r37-structural-supervision-20261220/auto-tf.json) and [row results](r37-structural-supervision-20261220/scores.json).

### A concrete intervention on nested schedules

Panel 184 contains 11 complete records and 54 selected OCR regions. The PP rectangle in top-left pixels was `(0,192,1655,2184)`. Heron's was `(57,193,1615,2144)`. Both contained the 54 regions plus 29 others. The manually selected schedule was `(54,819,1613,1153)`. Both automatic crops gave zero complete TATR groups, the manual crop 11. The automatic TableFormer arms also gave zero.

I tested a third, **automatic** source of proposals after seeing that failure. Take the unique whole-region equipment identifiers from the layout pilot. With two or more, sort vertical centers, take the median successive gap and propose a full-width strip from the highest to the lowest center, expanding each end by 0.5, 1 or 1.5 gaps. Round outward and clip. No candidate if spacing is undefined or zero. Run the same 1,000-edge detector with the same header and association rules, all nonempty page centers available. Keep this deliberately narrow diagnostic in the comparison set.

- On 184 the half-gap strip `(0,845,1655,1136)` gave 11/11. One gap gave 11/11 and 1.5 gave 10/11. This isolates an improvement without a manually supplied crop, changed OCR or weight update. The mechanism can involve scale, surrounding content and how header rows are inferred. This experiment cannot distinguish those three.
- The technique proposed a strip on just **16/185** pages and **7/10** reviewed schedules. It missed panels 96, 99 and 180 entirely. A split ID or one combined with other text can fail this deliberately strict anchor test. Stacked details and carry-ins can extend above or below the anchor extent. The half-gap approach alone covered 33/85 exact groups.
- Pooling the two regular automatic TATR outputs as sets gave 62/85 exact groups among 117 distinct candidates. Adding half-gap proposals raised that to 73/85 among 152. One gap gave 73 among 156 and 1.5 gave 74 among 153. These are **oracle candidate availability** numbers. Incompatible proposals coexist. No mechanism has yet selected the correct set without a reference. Do not report 74 as automatically resolved.
- Some failures survived all tested strips. For example panel 175 includes subordinate material relevant to previous lines. Physical row identification and grouping rows into logical records are different tasks. A reliable procedure must support both.

**Design implication.** Keep nested parent and child candidates. Propose subregions using separators, repeated aligned tracks, type-compatible anchors, neighboring captions, whitespace and a learned hierarchy if warranted. Compare alternatives with and without context. Use the same anonymous geometric machinery for non-equipment tables. A domain specification can supply an ID validator as one cue. Never require valid equipment IDs to discover the table, discard malformed visible IDs, require a fixed number of columns or choose a crop merely because it yields the most rows. A local scorer needs explicit abstention, a record of unused regions and exposure to hard incorrect crops.

## 6. Page purpose, repeats and continuation

An additional full-corpus screen used only the original native regions. Unlike the 185-page whole-region test, search **within** each uppercase alphanumeric region for non-overlapping `[A-Z]{3}[UJZ][0-9]{7}` substrings passing the project check digit. Deduplicate per page. Also capture complete normalized region strings of six or more characters with both a letter and digit, and separately letters-only strings. Compare later pages to their cover and to the next document's cover in manifest order, wrapping at the end. [Counts by role, clipping and matched vs displaced cover](r37-structural-supervision-20261220/repeat-pilot.json).

| Across 1,724 retained later pages | Own cover | Different cover |
|---|---:|---:|
| At least one identical equipment candidate | 59 | 0 |
| At least one identical mixed letter/digit line | 1,010 | 60 |
| At least one identical letters-only line | 1,477 | 1,067 |

Of 429 later pages containing a detected equipment ID, 386 contain a candidate unseen on the cover, 59 repeat one and 16 do both. The disjoint categories are 370 with only new detections, 43 with only repeats and 16 mixed. Relative to **all earlier retained pages**, 384 have a new detection and 60 have a repeat. These are OCR observations. A missed or malformed cover ID can look new. The displaced comparison is a sanity check with different opportunities for matching. Boilerplate repeats readily on unrelated bills.

Among the old roles the same test finds equipment candidates on 160/161 `tabular_ctr_cargo`, 165/348 `party_cargo_cont`, 74/233 `goods_desc_cont`, 21/149 `freight_schedule` and zero of 520 `legal_terms`. This supports a page with several functions. Some roles were derived using related cues, so this is not independent validation of a prior. The distinct old evidence hits on terms pages also show why absence of an equipment ID says little about other fields.

For every page propose **both** a visual type and a set of activities. Distinguish an identifying header carried forward, a copied block, new records, a resumed cell or sentence, a separate disclosure, terms, totals and unrelated attachments. Link occurrences across any earlier page using the originating group, repeated header geometry, known entity links, disappearing or resumed text, page references and consistent remaining quantities. Require explicit evidence to call a continued row. The same shared bill number on a legal back supports document identity and may say nothing about continuation. Mask ambiguous links and unknown end states.

## 7. A new caveat about independence

The [earlier audit](r37-stage-1-reproducibility-2026-12-19.md) found no exact source PDF overlap with protected controls and two shared raster hashes involving repeated legal pages. I investigated related transactions and layout seeds. A document hash, an OCR string match and an image-neighbor check answer different questions.

**Two related loads deserve quarantine for future comparisons.** With one-based R35 validation rows and one-based V5 first-page blueprint lines, validation 7 links to 386, and validation 44 to 940. The paired original pages share respectively one and ten equipment IDs and corresponding seals, with consistent vessel and voyage information. The validation bill numbers were not shared. This is strong evidence for related shipments. The bills and their target JSON can still differ.

| Original source | Route into previous work |
|---|---|
| 386 | Anonymized R34 real training row 470, source of 25 template rows and text donor in 55 inpaint rows. No retained geometry seed in the recovered map. |
| 940 | The upstream silver OCR and target carry all ten equipment IDs and seals. A geometry seed for inpaint rows 3,342 and 3,343 and FlowEdit row 5,842 of `flow-inpaint-train.jsonl`. No direct text-donor use in that file. |

Searching uppercase alphanumerics in joined raw OCR and targets across **18,145** R34v2 training records found none of these validation equipment IDs, seals or bill numbers. This weakens a literal answer-copy explanation. It cannot certify independence of structural or transaction history. The [R34 builder](../scripts/build_r34_flow_inpaint_dataset.py#L1155) used V4. V4 and V5 have the same ordered 1,870 face and 1,724 later source IDs. Their face zones changed. Both versions use this source pool.

**How the structural link was checked.** Join original SHA aliases, historic text donor IDs and the `macroBlueprintId` of every retained row to the dossier's `scratch/r34_blueprints_v2.pkl` (SHA-256 `289ccfbc8ca37a3a7f5dd0f1a1305d7c92d85218ac8438fe951b4cfed6d891fe`). The probe restricted class resolution to inert placeholders for the historical layout types and used only IDs and task metadata. Do not load an unidentified pickle. Check track, source, worker/shard tags and monotone retained order. All 6,493 rows resolve against 19,436 cached unique blueprint IDs. Of those retained, 2,596 inpaint and 940 FlowEdit rows resolve to **907 source PDFs**, including 850 in V5 and 57 pilot-only. Another 2,957 had generated IDs. The source split files are under `data/curated/mpci-bl-r34-paddle-spatial-v1`. The inpaint file SHA-256 is `d85c5116c59ee2cb7340bb54e5ce90a7abbfd2a443bc37a97765b0423f2d3ee6`.

The R34v2 training directory `artifacts/kie-training/r34-r64-local-e12-spatial2d-flow-inpaint-ipf12000-v2` pins three split hashes. Matching their ordering to the Arrow cache and replaying the recorded IPF sampler for epochs 0–5 with data seed 424 and batch 1 puts all three geometry-linked rows in each epoch, 18 presentations total. This reconstructs the schedule to checkpoint 1,500. We do not have a log of physical reads. Report these two validation cases separately in a sensitivity analysis without dropping them from the original benchmark.

### What can be held out now

A stress test starts with 1,870 V5 sources, 351 distinct protected documents and two additional R34 template donors. The known R34 real, template and structural sources together span 1,238 distinct PDFs. Starting with exact exclusions leaves 750 V5 documents. To expose sensitivity, use the [32×32 face ink vector and ordered heading sequence](../scripts/post_ocr_filter_and_firewall_v4.py#L149). Let V be the cosine of ink vectors and H the `SequenceMatcher` ratio with automatic junk suppression disabled. Connect V ≥0.965 or V ≥0.90 with H ≥0.72 and 0.65V + 0.35H ≥0.84 in both directions. Separately test edges for a shared checksum-valid equipment ID from native lines with bounded separators. Exclude components touching protected or known R34 sources.

| Diagnostic exclusion beyond exact identities | Remaining V5 |
|---|---:|
| None | 750 |
| Shared equipment only | 682 |
| Geometry and heading rule only | 237 |
| Both sets of edges | 229 in 203 components |
| Both, then also exclude incomplete documents and cross-boundary repeated raster | 186 in 163 components, 119 multipage |

These are deliberately conservative **sensitivity calculations**. The cutoffs have no independent calibration against form families. Reusable equipment and common forms can incorrectly merge unrelated shipments. Among the 229, 221 were used in V4/V5 training and eight in selection or priors. Their face conditions are 224 Egypt, five other and zero UAE. The resulting 186 are useful for retrospective review and cannot independently certify the old systems. A new model with a fresh split can use a larger training pool.

For a new experiment distinguish exact copies, verified shipment relatives, form families, carrier and generic recurring pages. Review ambiguous edges before committing to clusters. Allocate whole clusters, keep all derivatives with their source, and record all training, calibration and selection exposure, including unlabeled priors and imported teachers. Refit learned components with the split enforced. Keep historic Val and Ext for fixed comparisons, document overlaps, and reserve fresh UAE material when obtainable for a deployment claim. No generalization claim should rest on a country code in a synthetic condition.

## 8. Proposed build order and release decisions

The immediate deliverable is a **scored set of partial annotations**, a reviewed reference, and a report of what cannot yet be recovered. The reviewed unit is a region, association or page decision, with enough context to judge it. This is separate from reconstructing a complete R35 form for each of the historical 600.

### A. Build the reference before tuning the extraction pipeline

1. Freeze source identities, all page mappings and exposure groups. Select two independently sampled panels from eligible families. One is representative, with sampling weights preserved. The other stresses split names and addresses, multiple offices, repeated references, table-in-form layouts, relationships interrupted by prose, multi-line records, carry-ins, cargo totals, blank cells, scans, mixed-function pages and clipped endings. Include zero-candidate and low-score documents. Use the ten inspected schedules for regression only.
2. On representative documents, annotate complete local neighborhoods and whole page sequences for the sampled tasks. Sampling only detected tables makes missed tables unmeasurable. Include complete negatives. Keep the model proposal and any generated target hidden during first review. Have two reviewers label a common subset independently, adjudicate and store disagreement. Report genuine ambiguity separately. Never manufacture a unique edge for an inherently ambiguous example.
3. For each task record what the image shows, what native regions support and what remains available after actual tokenization. Give the structural reviewer the authorized source evidence. Give the extraction reviewer only what reaches the extractor. Compare decisions afterward. This distinguishes authoring defects, physical loss, OCR loss, truncation and reader errors.
4. Freeze equivalence rules before scoring. A multiline cell can have several OCR spans. A repeated header can span columns. A logical record may legitimately be represented by several physical rows. Measure both. [PubTables-1M](https://arxiv.org/abs/2110.00061) motivates canonical table annotations, and [DocLayNet](https://arxiv.org/abs/2206.01062) provides a precedent for diverse document annotation and agreement checks. Their benchmark accuracies cannot be imported as ours.

### B. Produce candidate links and measure the cost of automation

Process each document as a unit, caching by content, registration, extractor and checkpoint digest. Stream PDF and image work with bounded process pools. Batch compatible crops on the GPU. Keep crop transforms, failed attempts, ambiguous regions and parser exits. Never replace the canonical recognition array. Make all labels traceable to their exact input and derivation.

| Decision | Candidate evidence | What licenses a label or requires review |
|---|---|---|
| Typography and available space | Visible glyphs, repeated tracks, rules, blank neighbors and measured raster gaps | Direct observation for the supported property only. An unknown cell boundary stays unknown even if ink is precise. |
| Mention and caption | Verified historical span, cited page, local OCR sequence, predicted fact, caption and surrounding fields | Check reversible offsets and type, including signed quantities and units. Resolve normalized candidates against original text. Require evidence before learning optional presence or absence. |
| Owner | Caption scope, containing group, continuation markers, entity agreement, distance and competing offices | Compare alternative owners explicitly. Permit repeated mentions and compatible shared spans. Mask a tie or conflicting evidence. Do not equate closest text with ownership. |
| Logical row | Several crops, line segments, column tracks, structure outputs, repeated item anchors, subtotal and summary boundaries | Preserve fragments and repeated headers. Score competing partitions and account for every input region, including unassigned ones. Distinguish item membership from a scalar inferred by reconciliation. |
| Page role and continuation | Repeated and new mentions, prior open groups, changed heading, typography, same column tracks, intervening content and footer | Learn transitions against adjudicated sequence labels. Missing next pages, uncertain relatedness and unresolved end states stay masked. |
| Non-target material | Scoped captions, instructions, office details, repeated legal text and headings | Learn anonymous role, extent, placement, density, recurrence and competition. Unmatched text is not automatically disposable boilerplate. Regenerate language separately with a check for unintended new claims. |

Link physical evidence first. Use competing graph hypotheses for ambiguous boundaries. A hard constraint should express a provable invariant such as a token index existing, an owner pointer resolving or a shared boundary agreeing. Learn variable conventions such as heading order, whether a continuation repeats a title and whether a second seal wraps. Record discarded hypotheses for error analysis. Do not give agreement between two heads trained on the same labels the weight of independent witnesses.

For the first blinded comparison run the existing line and slot baselines, direct PDF measurements where available, PP and Heron proposals, their nested alternatives, TATR and TableFormer, then add Paddle cell proposals. Cross **fixed region vs automatic region** with **fixed native membership vs proposed membership**. Use known synthetic positions to validate the transforms, visibility and conservation checks. Separately evaluate real references. Test rule removal, the wrong owner, swapped columns, split numbers, omitted carry-ins, wrong unit levels, invisible text, coincident headers, clipped continuations and a deliberately overlarge crop. Count false acceptance and unnecessary abstention. Keep the cost of manual escalation per page and per usable relation.

### C. Decide which labels to trust

Report the whole chain for each attribute and stratum. Start with its eligible population, then how often a correct hypothesis was proposed, selected, abstained, accepted correctly, accepted incorrectly and still unresolved. Separate never-proposed from rejected. Use precision among accepted decisions, recall over **all** reviewed eligible decisions, coverage versus error as a function of threshold and confidence calibration on disjoint families. Audit the high-confidence tail by random sampling as well as frequent disagreements. Selection by confidence alone hides systematic mistakes.

| Representation | Minimum comparison |
|---|---|
| Observations | Page registration, conservation and order, region-to-character exactness, missing and multiply matched tokens, transform residuals and repeatability |
| Local geometry | Boundary and baseline errors in physical and relative units, interval coverage, topological neighbors and overlap violations, by style and capture type |
| Structural grid | Cell adjacency, header scope, blank/spanning cells, topology and location with [GriTS](https://github.com/microsoft/table-transformer), plus crop and full-page misses |
| Associations | Exact occurrence sets, owner, quantity, unit and record edges, group precision and recall, complete schedules, complete bills, correct abstentions |
| Sequence | Page-function sets, interrupted links, per-page material, new vs repeated references, correctly continued and stopped documents, censoring and unsupported extra pages |
| Population | Real vs reconstructed and real vs generated input coverage, inside rate, distance to other candidates, duplicates and conditional diversity. Measure unfiltered and accepted populations, family mix and reasons for rejection. |

Determine permitted error by downstream consequence and independent reviewer disagreement **before** opening test results. Without an agreed error budget, report risk and coverage curves and leave the affected training mask off. For scale intuition, with zero observed errors in n independent trials the one-sided 95% upper binomial error bound is `1 − 0.05^(1/n)`. Even 85 independent clean examples would only put that near 3.46%. To get below 1% in that idealized calculation would take 299. The ten related sets of rows here have errors and within-page dependence. They cannot support that claim. Use grouped resampling by independent source or family, retain stratum weights and increase review where uncertainty spans the decision margin. A high-volume common role cannot certify a rare competing-owner case.

### D. Decide whether to train Flow, a planner or both

Use disjoint held-out observed demands and keep the printable representation, text, compatible style choices, capture settings and evaluation fixed. First measure a round trip with matched content. For a changed plan, measured placement is usable only if the occurrence and group topology admit an explicit mapping. Compare those matched cases and report the excluded share. For freely changed topologies supply a constrained reference placement or reviewed placement for the new plan and report it separately. Never force a novel record into the coordinates of a different observed row.

| Controlled comparison | If it fails | Action |
|---|---|---|
| Reviewed plan with measured placement through renderer, Paddle and tokenizer | Missing visible evidence, distorted extent or split/merge distributions even with supplied structure | Fix realization and registration first. If intact evidence is missed by the independent reader, calibrate the reader against review. |
| Reviewed plan with proposed geometry vs measured placement | Wrong widths, density, interference, fit or continuation under the same plan | Demonstrate downstream response to each control, then test retrained variable-group conditional Flow. |
| Proposed plan with validated placement vs reviewed plan | Missing types, roles, interruptions or mixtures before placement | Start with pooled conditional distributions. Test a relation-aware planner when held-out structure and combinations demand it. |
| Both proposed vs both controlled | Two isolated components work but interact poorly | Measure plan and fit feedback. Test joint structure and geometry against the modular system with matched data and capacity. |
| Better measured candidates fail to improve real extraction | Structural coverage may be insufficient as a transfer criterion | Hold schema, sample and token budget fixed. Investigate labels, text conventions, selection, observation noise and extractor training separately. Avoid another blind generation increase. |

Include the regular revised control, deliberately compact controls, repeated captures and a duplicate collapse control. Reuse the 96 only for regression. Use fresh demand and fresh families for selection. Compare to disjoint real vs real variation using the [same input protocol](r37-model-input-realism-2026-12-19.md) and report page/equipment-matched and natural cohorts, region types around anchors, typography, native order, identities and record associations. Search for memorization against source fragments as well as whole-page neighbors. Measure variation across different demands under a shared style and across different styles under fixed demand. Record seed-level failure rates, cost and retained diversity. A high neighborhood score with unsupported owners or vanishing rare cases is a failed result.

**Proceed now to the reference and annotation pilot.** A clean first success is quantified, reusable supervision for particular attributes with explicit unsupported strata. The first large training investment should follow the table above. Run an extractor transfer experiment after those comparisons clear the existing [Stage 2–5 criteria](r37-synthesis-development-plan-2026-12-19.md). Keep a same-schema synthetic baseline and fixed initialization, token exposures, decoding, selection and paired seeds. Compare shared fields with R34v2, score added R35 properties separately and break out complete records, misattribution, hallucination and missing values. Report uncertainty at the bill or related-family level. Real UAE validation remains a separate requirement for a UAE performance claim.

## 9. Audit trail and replay

### Inputs and software

All page analysis ran locally. A public Microsoft checkpoint was retrieved for this study. Additional Python packages went into temporary, isolated import locations. The existing project environments and weights were left unchanged.

| Input | Pin or setting |
|---|---|
| Original source inventory | [Stage 1 recipe and digest](r37-stage-1-reproducibility-2026-12-19.md) |
| `lineage.jsonl` in the 2,174-record dataset | `1b59248b7961b9500a380c15210bf8518f61de798b0f2d38c8005c03524330dd` |
| `records.jsonl` in that dataset | `3a5468f75daebdce3a1e89f9d6a0139a7c3b5382a60b9cd93b0b12b7125867fc` |
| Reviewed R31 catalog | `143d97a7b2347d4aaa0b034f5f9ad34c8967f530b7f780233b6e38e4675a88d5` |
| [PaddlePaddle/PP-DocLayoutV3_safetensors](https://huggingface.co/PaddlePaddle/PP-DocLayoutV3_safetensors) | `97d101e6db2642e162a1d05392d1b0231c91033e` |
| [docling-project/docling-layout-heron](https://huggingface.co/docling-project/docling-layout-heron) | `bdb7099d742220552d703932cc0ce0a26a7a8da8` |
| [docling-project/docling-models](https://huggingface.co/docling-project/docling-models) TableFormer accurate | `fc0f2d45e2218ea24bce5045f58a389aed16dc23`, docling-ibm-models 4.0.6, CPU four threads |
| [Microsoft structure v1.1 All](https://huggingface.co/microsoft/table-transformer-structure-recognition-v1.1-all) | `7587a7ef111d9dcbf8ac695f1376ab7014340a0c`, Transformers 4.57.6 and huggingface-hub 0.36.2 |
| Layout detector execution | Transformers 5.15.0, PyTorch 2.13.0+cu130, torchvision 0.28.0+cu130, OpenCV 4.10.0, RTX 4090 |

For exact repetition of the layout comparison use `AutoImageProcessor` and `AutoModelForObjectDetection` on each snapshot in evaluation and inference mode. Pass RGB and the unmodified postprocessed original target sizes in height, width order. Retain the output list at threshold 0.3 before stricter comparisons. For TableFormer pass the entire RGB page, top-left token boxes and indexed text to `TFPredictor.multi_table_predict` with matching on. Its internal page resize to 1,024 high and table resize to 448 can change the relative detail available at different crops. For TATR use single-crop evaluation. The downloaded config sets `dilation` to null, rejected by the installed strict 5.15.0 loader. Isolated 4.57.6 loaded the original weights. Its slow processor also rejected a lone `longest_edge` for resizing, so the two explicit resize treatments above precede `do_resize=False` and normal padding, rescaling and normalization. No checkpoint configuration edits.

**Observed costs.** The 185-page loops including raster I/O and hashes, excluding model initialization, took 17.71 s for PP and 14.34 s for Heron. The synchronized processor, inference, postprocessing and output portions took 8.89 and 5.41 s with peak allocated CUDA memory 4.52 and 0.99 GB respectively. The two-model process peaked at 2,323,932 KiB RSS. TATR on the 20 known crops at 1,000 took 2.68 s including image reads with 315 MB peak allocated on the GPU. Automatic original and expanded top crops for both layouts across the 185 pages took 31.17 s including image and native record reads with 333 MB peak allocated. There were nonempty predicted rows on 139/145 PP and 84/93 Heron original crop pages. Those are availability counts. The vector-path pass took 53.42 s with six workers. The existing visual candidate containment study took 427.57 s with four threads. These are one-off diagnostic measurements on different workloads. There is no before/after production benchmark, code-path speedup or claimed production throughput. Full TableFormer throughput and complete annotation-worker memory remain unmeasured.

### Checking the saved results without the private corpus

[Measurement checksums](r37-structural-supervision-20261220/SHA256SUMS) cover the numeric outputs. The [group ledger](r37-structural-supervision-20261220/groups.json) uses zero-based panel and original native indices and top-left raster pixels. It includes the traced reference sets, selected input indices, crop coordinates and proposed memberships needed to recompute the comparisons. The additional automatic TableFormer and attachment files contain per-case counts. `tf` uses the known crop. `manual_1000_original_crop_0.5` identifies size, crop and threshold. `pp` and `heron` are automatic TATR arms in the ledger and refer to TableFormer only in its separate file. `both` means an intersection of exact proposed sets. `union` and `union_pitch_*` measure availability among alternatives. Graphic `rules_font` means both screens were positive. `none_no_font` means neither cleared its threshold. `next_cover` is the displaced control and `mixed_eq` counts pages with both new and repeated ID detections relative to the cover.

Run from the repository root with standard Python 3.10 or later. This checks aggregate arithmetic. Reproducing extraction or measuring generalization requires authorized local data and the pinned dependencies. The temporary inference programs remain outside the repository. The replay below needs no external programs beyond standard Python and a checksum utility.

```bash
(cd docs/r37-structural-supervision-20261220 && sha256sum --check SHA256SUMS)
```

```python
import json
from pathlib import Path
from collections import Counter, defaultdict

base = Path("docs/r37-structural-supervision-20261220")
rows = json.loads((base / "groups.json").read_text())
totals = defaultdict(Counter)
assert len(rows["cases"]) == 10
assert sum(len(c["selected"]) for c in rows["cases"]) == 751
assert sum(len(c["groups"]) for c in rows["cases"]) == 85
for case in rows["cases"]:
    truth = [set(g["native_indices"]) for g in case["groups"]]
    keys = [set(g["native_id"] + [g["native_weight"]]) for g in case["groups"]]
    assert all(k <= g <= set(case["selected"]) for k, g in zip(keys, truth, strict=True))
    assert len(set.union(*truth)) == sum(map(len, truth))
    for arm, candidates in case["rows"].items():
        proposed = [set(row) for row in candidates]
        exact = sum(g in proposed for g in truth)
        paired = sum(any(k <= r and sum(bool(r & v) for v in keys) == 1
                         for r in proposed) for k in keys)
        totals[arm].update(proposed=len(proposed), exact=exact, pair=paired,
                           pages_complete=int(exact == len(truth)))
assert totals == rows["total"] == json.loads((base / "scores.json").read_text())
for name in ("auto-tf", "factor-pilot"):
    report = json.loads((base / (name + ".json")).read_text())
    counts = defaultdict(Counter)
    for case in report["cases"]:
        for arm, score in case["scores"].items():
            counts[arm].update(score)
    assert counts == report["total"]
print(len(totals), "row comparisons verified")
```
