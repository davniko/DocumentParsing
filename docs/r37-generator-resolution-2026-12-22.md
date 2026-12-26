# R37 generator corpus · third source review

22 December 2026 · Bills of lading and sea waybills

**Historical review update.** The [maritime scope audit](r37-generator-maritime-scope-2026-12-22.md) supersedes the interpretation of the 39 historical flags below. It recommends 38 exclusions and one hold within that group, plus exclusion of a newly found land bill and ten known test copies. The expansion counts are unchanged.

**The expansion list grew from 383 to 706 candidate bill starts, across 686 files.** I recovered 323 additional starts, one per additional file. Of these, 83 require a fresh provenance decision before any supervision can be approved. The 706 are work for label review. This run made **zero training admissions**.

Open `data/corpora/r37-generator-rebuild-20261222/resolution.html` locally. Keep the whole directory private. It contains original personal and commercial information. This report uses aggregate evidence only.

[First intake](r37-generator-intake-2026-12-22.md) · [Second review](r37-generator-recovery-2026-12-22.md) · [Rebuild plan](r37-v62-training-data-audit-and-rebuild-2026-12-22.md) · [Per-model supervision](r37-v62-data-audit-20261222/model-data-contracts.md)

## 1. How many documents do we have?

A source file can hold several bills. One bill can occupy several files. One shipment can have a master bill, several house bills and multiple versions of each. We can count files and proposed starts precisely. The number of independent shipments and the number of accepted examples per model are still open.

| Population | Files | Meaning |
|---|---:|---|
| Historical training | 1,557 | Frozen archive, 2,975 previously processed pages |
| Historical validation | 169 | Frozen archive, 253 previously processed pages |
| Separate reference controls | 528 | 351 protected, 164 held, 13 hard cases. Excluded from expansion |
| Expansion snapshot | 1,924 | 4,003 readable pages, all original files still accounted for |
| **Raw inventory** | **4,178** | **9,204 inventoried pages across all populations** |
| Expansion files with retained starts | 686 | 606 PDFs and 80 standalone images. 390 local and 296 already acquired upstream |
| **Historical files plus new files containing bill starts** | **2,412** | **1,726 + 686**, the current physical source footprint for bill review |
| Additional separate linked continuations | 2 | Brings that footprint to 2,414 files if counting the extra supporting originals |

The working inventory has **2,432 review records** if counting one archived record per historical file plus 706 proposed bill starts. That sum includes questionable historical covers and related bills. It is unsafe to call it the count of valid bills, unique shipments or training examples. The archive is unchanged. No new split or model fit has taken place. No cloud requests or paid inference were used for this pass.

### Expansion accounting

| Disposition among retained starts | Starts | Files | Cargo continuations | Legal sheets |
|---|---:|---:|---:|---:|
| Previous selection | 383 | 363 | 353 | 57 |
| Additional PDFs after identity comparison | 148 | 148 | 166 | 29 |
| Additional standalone image faces | 79 | 79 | 0 | 0 |
| Historical exclusions or authenticity alerts to challenge | 83 | 83 | 63 | 9 |
| Linked master and house forms | 8 | 8 | 7 | 2 |
| One representative per set of editions | 4 | 4 | 4 | 1 |
| Partial proforma waybill | 1 | 1 | 0 | 0 |
| **Total** | **706** | **686** | **593** | **98** |

The four representatives include three PDFs and one image. Overall there are 626 PDF starts and 80 image starts. The 323 additions comprise 133 local and 190 upstream files. The first 231 intake candidates are all present after scrutiny, including the 65 whose identity concerns interrupted their earlier acceptance. The other 258 additions relative to the second screen came from outside those 231.

The selected blocks contain 1,397 original page addresses. One raster showing two stacked sheets still counts as a single observed image. The two linked continuations are separate. The 706 faces and 593 continuations plus those two linked pages give 1,301 unique observed pixel hashes. None is equal to a rendered pixel hash among the 5,201 historical and protected reference pages. Legal pages can recur. Different pixels do not establish different shipments.

## 2. What remained after the second review?

There were 746 proposed starts. The 383 already selected were retained. Of the 363 still withheld, 362 went to two additional AI readings per start. One was already linked to a test network and repeated imagery, and stays blocked. Separately, a source with conflicting earlier classifications supplied one additional partial face. Thus 746 + 1 = 747 proposals, of which 706 were retained for some scope of refinement and 41 stayed outside.

| Previous queue | Starts checked | Advanced | Outside |
|---|---:|---:|---:|
| Identity | 198 | 183 | 15 |
| Standalone images | 63 | 62 | 1 |
| Observation quality | 3 | 0 | 3 |
| Provenance | 71 | 70 | 1 |
| Authenticity | 15 | 6 | 9 |
| Repetition or reference | 12 in 9 files | 1 | 11 |
| Test network with a proposed start | 1 | 0 | 1 |
| Earlier disagreement about the page type | 1 | 1 | 0 |
| **Total** | **364** | **323** | **41** |

### How the remaining 41 were resolved

| Outcome | Starts | Evidence and treatment |
|---|---:|---|
| Historical or protected overlap | 18 | 13 matched training sources and five matched protected sources. Includes all four bills in a single bundle. Preserve versions and withhold from the expansion count. |
| Alternate editions | 5 | Four groups contain nine bill faces in aggregate. Kept one representative of each. |
| Matches existing booking | 2 | Historical training documents are booking amendments. The expansion bills are useful evidence for repair of the old records. Treat these as linked to those shipments and keep them out of the incremental count. |
| Unresolved provenance or missing sheets | 10 | Six show the same impossible 1753 date, one has a repeated 1111 date, two combine missing sheets with suspect vehicle identifiers, one lacks a declared rider with a second equipment item and the outstanding cartons. |
| Weak observation | 4 | Three very small scans and one faded face lack enough reliable shipment evidence. |
| Unresolved identity | 1 | An entire sealed equipment row reappears under another bill and voyage. The evidence cannot distinguish rebooking, revision and erroneous duplication. |
| Test network | 1 | Repeated test-family pixels and transfer evidence. |

Those 41 starts occupy 38 files. There is no unexamined proposed bill in these queues. A blocked source can still have limited structural value. Reconsider missing sheets with a linked original, poor scans with a better observation, and disputed versions with authoritative transaction evidence. Repeating the same vote on the same input would not resolve those conditions.

### Additional source-level reviews

The 35 files without an agreed start in the unresolved, transport, blank and linked-rider queues were examined along with seven specimen cases. The 42 outcomes comprise the one additional proforma face, eight empty forms, two linked riders, two riders without an established parent, fifteen transport-mode holds, two ferry manifests, two poor observations and ten test or specimen holds.

* The proforma is a populated non-negotiable ocean waybill occupying the left portion of a landscape page. Two new readings found a title, booking and bill numbers, declaration, vessel, equipment, seal, cargo and weight. Original OCR lines 0, 3, 10–11, 17, 41, 58–59, 64, 71 and 83 give a reproducible check. A similar bill uses the same printed form but different equipment, bill and declaration. The page explicitly refers to an absent list. Use visible face evidence only.
* The eight empty forms include six previously isolated blanks and two watermarked examples recovered from specimen reviews. One pair shares an underlying grid with different overlays. One small form has limited geometry evidence. Keep these out of shipment frequencies and Clerk training. They can test caption, line and empty-area recovery after excluding specimen marks and resolving revision identity.
* Two riders have independent parent matches by identifiers and load details. The other two remain detached. No new bill count is assigned to any rider.
* A port name or an ocean-related field alone is insufficient to establish the mode of a road or mixed transport note. Four uncertain electronic copies show test-network transaction links in their transfer logs. The logs were read locally. No transaction URLs were followed.

The remaining 1,159 files keep their earlier dispositions of 853 other documents or terms, 194 test or specimen, 108 test-network and four format exceptions. These were already screened or held for a known format issue. They did not all receive another manual reading this time. The [second report](r37-generator-recovery-2026-12-22.md) describes the earlier search for missed bills, including the negative queues. The accounting is 686 files with selected starts + 38 with only excluded starts + 41 further reviewed files without a start + 1,159 unchanged = 1,924.

## 3. Evidence and limits

### Relationship review

Two AI reviewers per panel assessed 128 PDF starts with earlier identity concerns, 62 starts in repeated or linked PDFs, 86 standalone images and 86 provenance or authenticity cases. The 724 judgments cite 3,658 original OCR line positions in total, including lines cited by both reviewers. Each file and page was bound back to its original digest and zero-based ordinal. The allowed outcomes distinguish a different bill, a distinct but related consignment, the same or overlapping shipment, an unsuitable observation and an abstention.

| Pair outcome | Starts |
|---|---:|
| Both distinct | 193 |
| Both related | 70 |
| Distinct versus related | 45 |
| Both same or overlapping | 31 |
| Related versus same | 6 |
| Distinct versus unclear | 9 |
| Both unclear | 2 |
| Both unsuitable | 3 |
| Distinct versus unsuitable | 3 |

The readers had separate decision records and overlapping evidence and model biases. These figures measure consistency. They provide no human-certified precision or recall estimate. The two positive outcomes agree that a separate face is worth examining. The group treatment uses the more restrictive relationship. Direct review was needed for exceptions.

1. Repeated customer numbers, contact details, service contracts and product codes can appear on many bills. The reviewers compared the actual references, equipment, seal, route, dates, counts and quantities. A new declaration did not clear a revised bill with the same equipment. Conversely, different loads can share a consolidated container.
2. Eight house and master documents form three linked groups. Two describe one load via different issuers, another two describe a subset and the master load, and three house bills are connected to one master. Retain the distinct presentation structures while keeping all members together. Never add master and house quantities or treat the forms as eight independent draws.
3. Two mirrored PDFs, two pairs of revisions and three photos of one bill form four edition groups. The signed original image was preferred over two copies. For the PDF pairs the first digest in each adjudicated pair is the reproducible representative. That choice establishes no chronology. Retain the competing versions, verify changed facts before use, and never splice their labels. The sole retained exact face hit and three exact rider hits outside their own source point only to excluded alternate editions.
4. Earlier historical screening sometimes treated an optional crossed-out area, a decimal comma, a default date, a draft watermark, or a reference to a continuation as proof of fabrication. The origin review used the old classification rationales and source evidence. Of the 83 candidates requiring provenance work, 82 had the dummy cohort and one had a maritime history. These include seven dummy cases encountered during identity review. An example with a nominally implausible quantity also spelled the actual quantity in words. Other bills showed the same optional-field filling convention on otherwise populated originals. These are reasons to inspect individual layers. They do not authenticate the documents. Keep sentinel tax values, masks, defaults and unsupported fields out of supervision. Never infer that all entries on a plausible form are genuine.
5. The comparison graph has 106 connected groups. 43 touch historical training only, 30 touch restricted references only, two touch both, and 31 touch neither. Edges include related or unresolved judgments, prior similarity comparisons other than confirmed differences, and linked riders. They are conservative grouping alerts. A shared context is weaker than a proven shipment match. Of the retained starts, 41 in 25 groups touch validation, held, hard or protected references, including two earlier selections. Withhold these from training pending split review. The absence of this flag does not establish independence.

### Missed reference evidence

The combined indexed OCR covers 8,317 pages, with 4,003 expansion and 4,314 historical or protected observations. A four-bill expansion PDF matched a historical PDF on only two rendered bill faces. Reading the original peer showed all four bills. The two additional bill numbers were on pages missing from its OCR coverage.

The [reference check](../scripts/r37_resolution/reference.py) read the 887 reference pages missing from the index. It verified the original file bytes, original page number and normalized embedded text digest against the earlier rendition pass. 501 pages had alphanumeric text. The other 386 did not contribute searchable text. For each reference file it removed tokens already observed in that file's OCR and looked for the remaining tokens in expansion OCR. The comparison uses the intake rule of eight or more alphanumeric characters with at least four digits, case folded and hashed. It is a retrieval query. No extracted token became a label.

Six reference pages supplied additional literal matches anywhere in expansion. The proposed face and cargo pages yielded four source pairs involving two expansion files. In addition to the bundle, these were a tariff code and a repeated exporter tax number. Neither expansion source is in the provisional refinement list. An independent sensitivity check searched within OCR lines after stripping punctuation for 19-digit runs and strings of three letters, an equipment category letter and seven digits. The check included corrected image observations and the extra PDF text. Four cross-group hits involving the selection were inspected. One matched an exporter registration, the other three matched the same two phone numbers joined by normalization. No additional clear duplicate was found by this check. Damaged OCR, a different spelling, unmatched layouts and the 386 pages without searchable text are still blind spots.

### Page sequence, orientation and OCR

Two readers checked all 23 sheets in the seven earlier retained PDFs with 11 disputed page roles. They confirmed the seven faces and four substantive continuations. Ten more numbered legal sheets belong to those blocks, with no new shipment content. A generic notice before a populated face is front matter and stays outside the block. The 47 legal sheets in the second selection therefore become 57 for the same 383 starts. Earlier page roles remain in the evidence table. Read the new block roles alongside the legal adjudication.

[Upright OCR recovery](../scripts/r37_upright.py) reprocessed the three visually confirmed sideways inputs with the local PP-OCRv6 GPU environment. Each turn is an exact pixel transpose. The sidecar names the input PNG, original page receipt, angle, pipeline, corrected PNG and OCR. The parent records remain unchanged. Two formerly unreadable cases now have usable bill, declaration and equipment evidence. One was already readable.

| Clockwise | Original → upright alphanumeric characters | Mean nonblank line confidence |
|---|---:|---:|
| 90° | 462 → 2,744 | 0.731 → 0.996 |
| 270° | 2,461 → 2,446 | 0.976 → 0.981 |
| 90° | 415 → 2,488 | 0.707 → 0.992 |

Across 12 identifiers selected by visual inspection, the original readings contained six within individual lines and the upright readings contained all 12. A separate exact search for the bill, declaration and selected equipment strings found no other file containing those keys after normalization. All three inverse turns reproduced the original pixels. The model confidence scores do not estimate transcription accuracy. The middle page lost 15 characters in aggregate. Keep the two OCR views distinct. Line numbers and boxes can only be used with their own coordinate frame. Additional image cautions include 32 scaled sources among the 80 retained images, a stacked face and rider, some edge clipping and incomplete OCR.

## 4. What to process next

**First establish which pages and versions belong to each bill, and which shipment and form families can be used together.** Then separate what the form printer put on the page from what the clerk entered. Once those two steps are verified, we can construct training targets for each generator.

### Exact work queues

1. Read the 1,726 historical records in `resolution/history.jsonl` with the original archive. 109 have explicit source tasks, 98 training and 11 validation. An additional 55 historical files have a comparison group without those source flags. Take the union of 164 for early source and split reconciliation. Preserve the historical split and evaluation controls. Resolve both groups spanning training and restricted populations before using linked material.
2. Start the expansion review with the **580** starts where `scope` is `previous`, `pdf` or `image` and `restricted_group_alert` is false. These are 381 + 120 + 79 starts in 560 files. This is a review order. Some have missing continuations, partial frames, scaled imagery or related training peers. Reconstruct their true page sequence from the complete originals, including both linked riders. Inspect copies, missing-page pointers, revision dates and page numbering.
3. Keep the remaining **126** in explicit work queues. Resolve the 41 restricted alerts first. The remaining 85 comprise 73 historical challenges, eight linked master or house forms, three edition representatives and one partial waybill. These counts are disjoint by priority. A restricted case can also carry a provenance or edition warning. Resolve every applicable condition.
4. Use the eight unfilled forms as a separate test of fixed-layer reconstruction. Keep blank forms, duplicated cargo, ambiguous modes, orphan sheets and partial bills out of estimates that require a complete transaction.

The historical source tasks overlap. There are 39 off-target covers (33 training, six validation), six page-selection or mode cases, 40 cover repeat signals, 13 sandbox-linked files, ten additional training records with TEST as the cargo and transfer material, 14 files with incorrect OCR joins (13 training pages and two validation pages), 16 with changed pixels and one parser hold. A repeat signal can identify another version of a file in the backlog. It is not necessarily a duplicate within training. The 52 historical literal marker hits include legitimate product names, inspection clauses and OCR errors. The review separated the ten additional suspect goods declarations from those incidental matches. Three of the six selection cases start with a notice before a usable face on the second physical page. Two show schedules or riders without a party face. One has unresolved transport mode. Retain the original ordinals through repair.

There are 475 historical `gold_real`, 1,248 `r34v2_silver` and three `none` source grades. Training contains 420, 1,134 and three respectively. Validation contains 55, 114 and zero. Among the 109 flagged originals, four have a gold source grade, 104 silver and one none. A historical grade cannot vouch for a particular OCR join, form layer or placement target. No label was upgraded and no weighting configuration changed here.

### What the next outputs give us

| Work | Verified output | Use in synthesis |
|---|---|---|
| Source reconstruction and isolation | File, original page, logical bill, shipment, edition, family, role, completeness, observation frame, governing split | Stops leakage and prevents learning page counts from truncated files or duplicate revisions |
| Fixed versus entered layers | Each text or graphical occurrence with evidence, layer, owner, cell, bounding geometry, uncertainty and style | Separates printed background, selectable material, dynamic table headings, actual entries and later stamps |
| Document planner and 1A partition Flow | Document topology, page allocation, repeated and split mentions, cell tree, usable space, demand and measured splits | Teaches which sections and pages are needed and how space changes with content |
| Shared style and 1B blank-form Flow | Form revision, rules, title, fixed captions, legal material, artwork, available writing areas and obstacles | Supplies the fixed form that will receive new shipment data |
| 2A Clerk style and request preparation | Applicable writing choices, required disclosures, grouping, references to synthetic facts, permitted expressions and destinations | Determines what gets typed, how it is phrased and where it is allowed |
| 2B Clerk placement Flow | Each request bound to its true form, destination, alignment, typography, wrapping, table row and continuation | Teaches placement on the chosen form |
| Realization and verification | Original and reconstructed runs, physical fit, rendering and actual OCR with evidence checks | Validates what survives into model input and what an extractor can legitimately answer |

Approve supervision per consumer and per verified decision. A partial face can support an observed fixed caption. It cannot certify the absence of equipment on a missing rider. Compare each layer with its source, project and reconstruct each model representation, and measure disagreements, coverage and held-out family performance before approving model inputs. The objective remains verified labels with no blanket silver discount. Unresolved decisions stay withheld. This is separate from relabeling historical documents to full MPCI for extractor training. See the [model contracts](r37-v62-data-audit-20261222/model-data-contracts.md) for precise acceptance tests. The present counts do not measure final usable supervision or downstream F1.

## 5. Private release, verification and replay

| Path under the private corpus | Contents |
|---|---|
| `resolution.html` | Offline browser of candidate and excluded faces, forms, evidence and historical alerts |
| `resolution/refinement.jsonl` | 706 proposed blocks with roles, original addresses, reader judgments, comparison and provenance warnings, and supplemental observations |
| `resolution/faces.jsonl`, `resolution/sources.jsonl` | All 747 face decisions and all 1,924 source dispositions |
| `resolution/history.jsonl`, `resolution/groups.jsonl` | Archived split, original labels and source checks, plus provisional related-source groups |
| `resolution/forms.jsonl`, `resolution/riders.jsonl` | Eight form-only pages and four separate rider decisions, including two without a parent |
| `resolution_readings/`, `resolution_comparisons/`, `resolution_upright/` | Paired records, secondary adjudications, extra reference links and three reversible OCR views |
| `resolution/summary.json` | Digests, totals and approval state |

The [reader checks](../scripts/r37_resolution/readings.py) validate membership, order, original addresses, vocabulary, peers and nonblank evidence. [Disposition logic](../scripts/r37_resolution/decisions.py) checks group membership and rejects unauthorized duplicate or reference material. The [release builder](../scripts/r37_resolution/release.py) binds the frozen second release and readings, checks observations and block membership, and publishes seven tables with an immutable receipt. The [index](../scripts/index_r37_resolution.py) renders only local evidence. It does not expose a network service. The [resolution tests](../tests/test_r37_resolution.py) and [upright tests](../tests/test_r37_upright.py) use fixtures independent of the private corpus.

From the project root on the review machine, the following commands validate the snapshot and replay the checks. The readings are acquired evidence and must remain available. The comparison and HTML commands require identical output if replayed over existing files. The first publication used `publish` instead of `verify`. The upright script without `--verify-only` acquires or resumes the supplemental views in the pinned local environment.

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/scripts"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
TRAIN="$HOME/.local/share/venvs/documentparsing-train"
SYNTH="$HOME/.local/share/venvs/documentparsing-synth"
"$TRAIN/bin/python" -m scripts.r37_rebuild.verify
"$TRAIN/bin/python" -m scripts.r37_recovery.verify
"$TRAIN/bin/python" -m scripts.r37_resolution.reference
environments/paddle-ocr/.venv/bin/python -m scripts.r37_upright --verify-only
"$TRAIN/bin/python" -m scripts.r37_resolution.release verify
"$TRAIN/bin/python" -m scripts.index_r37_resolution
PYTHONPATH="$PYTHONPATH:$TRAIN/lib/python3.12/site-packages" \
  "$SYNTH/bin/python" -m pytest -q tests/test_r37_resolution.py tests/test_r37_upright.py \
  tests/test_r37_recovery.py tests/test_r37_rebuild*.py tests/test_index_r37_intake.py
```

**Validation results.** All 221 tests passed. Ruff passed on the new scripts and tests. The synthesis environment uses the training environment's SciPy for the recovery suite. The first fixture run caught a test that patched the wrong input directory binding. Correcting the fixture isolated it from private records. The intake verifier checked all originals, the second release replayed, and the final recomputation reproduced all seven published tables byte for byte. A separate accounting check reproduced 1,301 unique content rasters with zero exact reference-pixel matches and all 383 original selections. Chromium loaded 755 detail cards, including eight forms, and 1,480 image entries. All 5,302 distinct link and navigation targets resolved locally.

| Measured operation | Seconds | Peak RSS in KiB |
|---|---:|---:|
| Existing intake verification | 8.96 | 144,224 |
| Existing second review verification | 19.41 | 240,024 |
| Added embedded-page comparison | 2.87 | 373,940 |
| Three additional GPU OCR observations | 28.07 | 2,322,864 |
| Upright observation verification | 2.21 | 64,924 |
| Third review publication | 16.47 | 279,504 |
| Third review replay | 16.25 | 279,412 |
| Local HTML, serial path checks | 43.66 | 99,372 |
| Same HTML, eight concurrent readers | 5.12 | 103,780 |

These are single machine timings of separate operations. Existing paths are unchanged. The new pass is additive and timings exclude investigative work and AI readings. Process RSS is not a sum over concurrent children. Whole-device GPU memory was sampled at 3,557 MiB before and 5,870 MiB peak during OCR. Repeated local path resolution dominated index construction. A probe of 320 OCR paths took 2.861, 0.259 and 0.167 seconds with one, four and eight readers. The complete index time fell by 38.54 seconds with 4,408 KiB higher peak RSS and byte-identical output. Cache warmth can influence this comparison.

The resolution receipt SHA-256 is `e0374c370dfbb09e592af86d32f5ae0106b91a362cd3dcf4b8c654351042fb5f`. The HTML SHA-256 is `6b9fefae8c1e113eeb90b5d5fbeb3b936220829ef0c00c5a1ea9d9f128d83ad6`. No original, historical grade, validation assignment, training manifest or generator configuration was rewritten.
