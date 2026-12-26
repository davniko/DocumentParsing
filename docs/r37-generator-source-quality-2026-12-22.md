# R37 generator corpus · Applied maritime filter and source quality review

22 December 2026 · Bills of lading and sea waybills

**Superseded for annotation by the [source selection release](r37-generator-source-selection-2026-12-22.md).** Use its three bill lists. This report preserves the intermediate review and its original instructions for reproducibility.

The three intermediate refinement lists contain **2,237 candidate bills, 4,439 selected pages and 474,426 nonblank OCR lines**. The historical training and validation lists remain separate. The expansion list has no training split. No row has been promoted to gold or admitted to training.

The [maritime scope audit](r37-generator-maritime-scope-2026-12-22.md) established prior exposure and the 50 source decisions. This pass applied them, inspected the surviving historical originals, rebuilt their page sequences and reviewed the [third expansion selection](r37-generator-resolution-2026-12-22.md) and its exceptions. It supersedes the earlier candidate totals for **source selection**. The original files, old manifests, fitted planners, checkpoints, evaluation cohorts and reports remain intact.

Private root on this machine is `data/corpora/r37-generator-rebuild-20261222/`. Paths below are relative to that directory. The working release is **`quality/`**. Keep the corpus, case identifiers, images, OCR and reading notes private.

## 1. What can move forward?

| Source of proposed bill | Ordinary refinement | Incomplete or disputed | Structure only | Quarantine | Total starts |
|---|---:|---:|---:|---:|---:|
| Historical train | 1,480 | 79 | 1 | 33 | 1,593 |
| Historical validation | 147 | 12 | 0 | 2 | 161 |
| Expansion, unassigned | 610 | 57 | 0 | 41 | 708 |
| **Total** | **2,237** | **148** | **1** | **76** | **2,462** |

A start means the first physical page of a proposed bill. Several starts can share a file, and several bills can refer to one shipment. The counts above apply **after** the original 50 were removed from consideration. Historical files without a usable start and 39 expansion faces outside the proposal set appear in other ledgers. Adding these records indiscriminately would double-count cases.

| Entry point under `quality/` | Files supplying starts | Faces | Shipment continuations | Terms | Pages | Nonblank lines |
|---|---:|---:|---:|---:|---:|---:|
| `train_refinement.jsonl` | 1,397 | 1,480 | 967 | 507 | 2,954 | 313,845 |
| `val_refinement.jsonl` | 146 | 147 | 56 | 36 | 239 | 28,695 |
| `expansion_refinement.jsonl` | 590 | 610 | 508 | 128 | 1,246 | 131,886 |
| **Total** | **2,133** | **2,237** | **1,531** | **671** | **4,439** | **474,426** |

Two additional files supply linked expansion continuations, bringing this selection to **2,135 physical sources**. The expansion starts include 374 local and 236 previously acquired upstream. An ordinary candidate warrants label reconstruction. The list includes cases with explicit warnings. In particular, **72** expansion candidates still need provenance established before factual use. Across the three lists, 45 historical training, one validation and 254 expansion starts carry one or more concern codes. Read the underlying review, even for an empty concern list.

* **Partial** holds 148 bills with 263 pages. Visible, attributable evidence can be considered separately. Missing sheets and competing revisions make these unsafe examples of complete page sequences, omitted facts or final shipment truth.
* **Structure only** contains one two-page historical proposal with a specimen indication. The separate `reference_only.jsonl` index has 25 pointers including this one, five other historical references, eleven withheld expansion examples and eight blank forms. These are potential sources for fixed form observations only. They are outside ordinary refinement. Do not count them as extra shipments.
* **Quarantine** has 76 proposals in 75 files, 166 pages. Fifty have a relationship restriction, including 41 expansion, eight historical train and one validation. The other 26 comprise 12 historical test cases with a recognizable face, nine whole-file alternate editions, three individual alternate faces in mixed files, one specimen and one parser conflict. A plausible face can still be unusable.
* **No assignment** covers 612 physical historical pages. These include repeated versions, notices, non-target material, blanks, specimens, two orphan continuation pages and two terms pages in specimen sets. They remain discoverable for audit.

The checks establish which evidence is available and which known risks must stay isolated. They do not establish complete document authenticity, prove absence of all near-duplicates or measure model performance. All bills carry `complete_document_verified=false` and `training_approved=false`.

## 2. Applying the decision before page selection

The 4,178-file inventory still includes 1,726 historical originals, 528 separate reference controls and 1,924 expansion sources. No files were deleted. The filter binds original hash, staged hash, document ID, archive and local split, path and decision. It rejects missing, contradictory or stale entries and checks that no retained historical family crosses the train/validation boundary.

| Original source decision | Train | Validation | Result |
|---|---:|---:|---|
| Outside maritime scope | 33 | 6 | 38 of the original 39 alerts and one additional land bill |
| Known electronic test family | 10 | 0 | Exclude all ten versions |
| Conflicting issuance | 1 | 0 | Withhold from positives and definitive negatives |
| **Removed from working view** | **44** | **6** | **49 exclusions and one hold** |
| **Historical files left for inspection** | **1,513** | **163** | **1,676** |

The held instruction contains evidence of execution on another sheet. It still needs an authoritative version or transaction record. The two booking amendments are excluded as whole sources. Their paired waybills entered expansion through the specific original face links after checking the booking, route or sailing, quantities, continuations and versions. One has a different packaging basis. Both require the actual waybill for weights. Neither inherits amendment labels. The linkage remains in the comparison graph, so these are two recovered bill records without a claim of two new independent shipments.

This is a new selection upstream of all supervision. It cannot change the trees, learned priors, Flow weights or Clerk weights already fitted. The old compiler inputs and training commands still reproduce the old population. **Do not run the old build against its original inputs expecting the new filter to take effect.**

## 3. Historical originals and missing pages

AI reviewers inspected all 4,079 physical pages of the retained historical set. The 333 priority files contained 1,455 pages. The other 1,343 files contained 2,624 pages. The first pass used page contact sheets and existing role evidence, with larger original renders for discrepancies, dense packets, small marks, orientation, page numbers and linked variants. This was an AI-assisted screen with targeted closer reads. It was neither a human certification nor multiple independent full-resolution transcriptions of every sheet.

The old selection contained 3,156 page slots for these 1,676 files. The difference of **923 pages in 253 files** is exactly the original-index complement. A page missing from the old training selection could already have an OCR record.

| Role in this release | All historical pages | Outside prior selection | Meaning |
|---|---:|---:|---|
| F | 1,754 | 86 | Primary bill face |
| R | 1,140 | 55 | Additional shipment content, including sheets that also contain conditions |
| L | 577 | 206 | Terms or declarations without further shipment details, even if a header repeats |
| C | 327 | 324 | Repeated face or edition within a packet |
| D | 238 | 237 | Repeated continuation or terms |
| A | 13 | 5 | Attachment or notice |
| B | 15 | 9 | Blank or empty grid |
| T | 13 | 0 | Test or specimen sheet |
| O | 2 | 1 | Other transport or unresolved mode |
| **Total** | **4,079** | **923** | |

These codes are specific to this release. In particular, the second review used different letters for blank and test material. An F is a physical role. It can still receive a hold on authenticity or identity.

**Of the omitted pages, 332 now belong to ordinary refinement**. They contribute 85 faces (84 train, one validation), 49 substantive continuations (43 train, six validation) and 198 terms sheets (178 train, 20 validation). The other omitted face is quarantined. Of the 55 omitted shipment continuations, two are partial and four are quarantined. The 561 omitted repeated faces or associated copies illustrate why restoring every page as a fresh example would distort training.

### Document boundaries

* Nine historical files supply no F. Seven contain tests or illustrative material, one contains two orphan continuation sheets, and one truck/port instrument has insufficient maritime evidence. Six of these files are historical train and three validation.
* 1,643 files have one start. Another 24 files contain 111 starts, **87 more** than a one-start-per-such-file policy. Thus 1,676 − 9 + 87 = 1,754. This is a different calculation from the 86 previously unselected F pages. Some faces were already selected as continuations, and some selected covers were notices.
* A 132-page packet contains 22 bill sets. Each includes a face and conditions followed by two more versions of the pair. Three other packets of 84, 54 and 42 pages contain 14, nine and seven sets. Starting a new bill at every repeated heading or treating the entire file as one bill would both corrupt the result.
* For three notice-leading files the first face is at original index 1. One apparent detached schedule was rechecked. The first sheet gives the parties and the three numbered cargo sheets agree. It is a face with two continuations. The separate pair of orphan continuation sheets lacks that evidence.
* Sequence construction uses reviewed roles in original order from each F up to the next F. It can retain a later continuation across a repeated face, blank or intervening conditions. Copies and ancillary material are recorded separately. Two separately linked expansion riders use their own original page addresses. Every assigned member has one owner.
* Of the old historical rider slots, 259 contained terms and four contained a new face. Conversely, 55 slots marked legal contained additional shipment information. Reusing the old page type would teach the planner incorrect examples of continuation and disclosure.

### Numbering and completeness

Lettering, page numbers, interrupted content, repeated identifiers and page function were compared. OCR searches for page, sheet or pg with a current/total pair, unusual starts or skipped numbers retrieved candidates for inspection. A numbering cue alone did not determine the verdict. Of 98 targeted historical starts across 94 files, 80 were limited to partial and 18 had enough evidence to retain as candidates. Eleven additional starts were made partial on closer inspection, including four representatives of conflicting revisions. In 53 cases the populated face is printed as page two and the later numbers reach the final sheet. The missing first sheet could be reverse terms. Its contents cannot be assumed.

An expansion face revealed by rotation says one of two. Its neighboring delivery order pages do not complete the bill. Other mixed sheets with substantive new cargo remain R. The expansion review corrected **35 R to L assignments in 28 proposals** where the later sheets carried clauses without new transaction details. Printed numbering and OCR can both miss omitted pages. The ordinary lists make no unconditional completeness assertion.

## 4. Authenticity, editions and isolation

### Test and specimen cases

The 92 historical authenticity readings produced 71 candidates, **15 additional test sources** and six sources of possible fixed form evidence only. All 15 additional tests came from historical training, beyond the ten already removed. Thirteen share a sandbox transaction under varying overlays. Two more show test-network evidence. Three of the 15 lack a normal face, which explains the 12 test records in quarantine. The original ten plus these 15 make **25 historical test files kept out**. Four of the six possible structural sources were historical training and two validation. Populated examples with a real commodity mentioning tests, production boilerplate or an isolated placeholder were not excluded solely because of a word match. A retained face still requires factual evidence for each target.

### Identity review

Candidate retrieval used exact page and image links, archived OCR for 3,273 historical pages, original PDF text where available (2,105 pages with extracted lines), historical label hints including 1,626 normalized bill-number hints, seals, equipment and declaration references. It also compared sparse word and adjacent-word similarity on covers and numeric content, including high-ranking train/validation pairs. The follow-up used recovered OCR, reference cohorts, reviewed originals and identified continuations. Strings were used to find comparisons. Long numbers can include concatenated contact information and reused equipment. Decisions relied on the document context, differences between versions and joint evidence.

* The 63 historical identity records include eight representatives, nine whole-file alternates, 22 related, 11 distinct and 13 sandbox decisions. An alternate in validation stays out of ordinary validation. Four representatives with conflicting issue details remain partial. The preferred source is not proof of the authoritative revision.
* A packet and three individual PDFs shared three bill identities. The per-face alias table retains two native PDFs and the issued scan of the third in preference to a verification copy. Suppressing an entire mixed file would have lost usable evidence. Neither a chained alias nor a replacement across splits is allowed.
* A further declaration search found a historical training bill related to a held document. The pair agrees on declaration, vessel and credit reference, with different bill identifiers, loading ports and quantities. A related consignment need not be a duplicate to compromise isolation. The new link holds the historical training record out. Two supplemental links are recorded in total, one within train and one to a held control.
* All 41 expansion alerts in 25 restricted groups were compared with reference evidence. Thirty-five directly compared bills appeared distinct and six related. Some links are through other documents. Direct distinctness alone is insufficient to release the entire group. All 41 remain outside ordinary refinement.
* The graph combines prior groups, direct links, individual aliases, non-distinct identity evidence, booking counterparts and separate riders **before** selection. Its 125 connected groups include 34 touching restricted evidence and three touching both historical training and restricted evidence. The 697 reference identities for comparison comprise 528 separate controls and the 169 original validation files. Historical validation stays on its side of the split. A component joining training and validation withholds the affected members from both ordinary views.

There are zero known restricted components in ordinary training or expansion, zero cross-split historical family assignments and zero repeated original pixel identities among the 4,007 F/R pages outside quarantine. The independent check found no such active shipment page duplicated in a different excluded or reference page. Repeated standard conditions are allowed. These checks cover known relationships and exact pixels. They cannot rule out every re-scan, unobserved commercial link, new family match or rewritten identifier. Keep group, original-file and family constraints together when assigning expansion to a split.

## 5. Expansion and residual reviews

The third selection had 706 starts. Both paired booking replacements were verified for source review, bringing the total to 708. The first three rows below supplied 610 ordinary-screen starts and 1,215 member pages **before** adjudication. Ninety-eight special cases supplied another 186 pages. Two linked riders bring the working footprint to 1,403 expansion observations. The fact that the final ordinary queue also has 610 starts is coincidental.

| Prior selection | Examined | Ordinary | Partial | Restricted |
|---|---:|---:|---:|---:|
| Earlier recovery | 383 | 354 | 27 | 2 |
| Additional PDFs | 148 | 118 | 2 | 28 |
| Standalone images | 79 | 53 | 26 | 0 |
| Provenance challenges | 83 | 72 | 1 | 10 |
| Linked forms | 8 | 8 | 0 | 0 |
| Selected editions | 4 | 3 | 0 | 1 |
| Known partial face | 1 | 0 | 1 | 0 |
| Paired waybills | 2 | 2 | 0 | 0 |
| **Total** | **708** | **610** | **57** | **41** |

All 747 expansion face proposals have a disposition. **39 remain outside** the 708. The 18 prior overlap decisions and five alternate editions remain in force. Of the 16 further cases reopened (ten origin, four quality, one identity and one test hold), eleven support possible structural study and five remain withheld entirely. These 39 are different from the 41 relationship restrictions inside the 708.

A separate **23 original-file exceptions** review covered four format problems, 15 transport questions, two other mode cases and two unlinked riders. This is a file-level audit, not a population to add to the face counts.

* Eleven were ruled outside scope. They include two invoice workbooks, an invoice image recognizable after restoring a missing JPEG end byte in memory, a certificate of origin, two ferry manifests and five road documents. No source was overwritten.
* Eleven stay held. Nine lack clear authority for a maritime instrument in mixed traffic and two are continuation sheets without a verified parent.
* One Arabic vehicle/ship bill merits reconsideration. The displayed title, ports and named ship are supported by embedded text. Only eight of the 19 OCR lines contain nonblank text and the relevant Arabic is missing. Do not promote it until the visible instrument, scope and usable observation are reconciled.

No entry on the source review panels lacks a disposition. Unresolved evidence remains explicitly held. The earlier intake decisions for all 1,924 expansion files are preserved. This review did not independently reread every negative page of every previously rejected source.

## 6. OCR integrity and observed impact

The old archive contained 3,273 indexed observations across 4,079 retained pages. This differs from the 3,156 compiled slots. The new view has one addressed observation per retained physical page, including empty and rejected evidence.

| Reason for fresh acquisition or cache verification | Historical pages |
|---|---:|
| Missing receipt | 806 |
| Previous raster encoding differed, identical decoded pixels, missing native evidence | 123 |
| Changed pixels and missing native evidence | 17 |
| Empty prior receipt | 1 |
| **Total** | **947** |

The 947 pages came from 229 historical sources. The pinned Paddle PP-OCRv6 profile processed 799 on GPU and reused 148 verified cached observations. The remaining 3,132 pages initially used verified archive data. Ten historical and four expansion pages then received a reviewed clockwise rotation with fresh OCR. The historical final view therefore uses 3,122 archive records, 809 GPU and 148 verified cache. The 4,083-row `quality_ocr` manifest includes historical pages and the four new expansion corrections. The final `quality/pages.jsonl` also incorporates the three prior expansion corrections and other selected expansion pages. It has 5,482 unique observations with 17 nonzero rotations, nine 90°, four 180° and four 270°.

* **Wrong page joins.** Fourteen old OCR attachments in 13 historical files used the wrong original page. Twelve now serve shipment continuations in ordinary refinement, ten training and two validation. Two refer to specimens outside the selection. The old attached index is retained only for diagnosis.
* **Content changes.** Historical nonblank line count grew from 348,688 to 422,106 with additional pages and corrected inputs. Five pages with no recognized nonblank lines were visually blank and have no owner. The new view has no active empty member. The parser conflict remains isolated because the physical page counts disagree across readers.
* **Orientation.** On the 14 new corrections, recognized alphanumeric characters increased from 19,908 to 55,267. Twelve pages gained, one stayed level and one lost three characters. A single dense legal page contributed 21,287 of the increase. Mean recognition score across nonblank lines increased from 0.661 (1,542 lines) to 0.879 (1,657). Neither score nor volume is measured transcription accuracy.
* **Coordinate and text drift.** Concatenating alphanumeric characters in native line order revealed differences for 58 of 123 apparent encoding-only changes (55 after lowercasing), as well as all 17 changed-pixel cases. Only 33 and 15 respectively changed alphanumeric length. A length check would miss the rest. Do not transfer an old line ordinal, polygon or target span onto another OCR result by index.
* **Interactive PDFs.** A separate PDFium rendering check initialized interactive forms before accessing pages and compared decoded pixels. The corpus contained 99 such files with 216 pages. Six earlier preview frames differed, while all 216 actual OCR input frames matched the form-enabled render. No extra production rerender was indicated by that discrepancy.

## 7. Files, contracts and use

The [scope filter](../scripts/r37_quality/scope.py) checks the source receipts and aliases. The [evidence routines](../scripts/r37_quality/evidence.py) validate coverage, reject duplicate decisions, bind rotations and assemble relationship groups. The [OCR driver](../scripts/r37_quality_ocr.py) recovers missing evidence and handles reviewed rotations. The [observation join](../scripts/r37_quality/observations.py) verifies originals, archives, native member references and raster identities. The [bill projection](../scripts/r37_quality/project.py) checks exact page membership, order, role, source, split, conflicts and uniqueness. The [publisher](../scripts/r37_quality/release.py) binds the two booking repairs and writes deterministic immutable tables with the receipt last.

| Path | Use |
|---|---|
| `quality/summary.json` | Verify implementation hashes, input receipt identities, evidence fingerprint, counts and 18 output hashes before consumption |
| `quality/removed.jsonl`, `scope_audit/decisions.jsonl` | Applied exclusion/hold ledger and full earlier case evidence |
| `quality/filtered_sources.jsonl` | Intermediate 1,676 historical originals after the first filter. Includes later holds |
| `quality/history.jsonl` | All original roles, previous selections, case reasons, starts, family, identity and integrity decisions |
| `quality/expansion.jsonl` | All 747 prior faces with proposed membership status, reasoning, comparisons and role corrections. Consult `resolution/faces.jsonl` for prior adjudications |
| `quality/bills.jsonl`, `quality/pages.jsonl` | All 2,462 proposals and 5,482 observations, including held and unassigned evidence. Never use as an unrestricted sample list |
| `quality/groups.jsonl`, `aliases.jsonl`, `additional_links.jsonl` | Components, face-level suppression and added relationships |
| `quality/limitations.jsonl`, `exceptions.jsonl` | Historical completeness decisions and transport, file or rider exceptions |
| `quality/partial.jsonl`, `structure_only.jsonl`, `quarantine.jsonl`, `reference_only.jsonl` | Narrower scopes and reference pointers, separate from ordinary label work |
| `quality_readings/` | Eleven pinned private decision tables. Visual judgments require reconsideration against originals if challenged |
| `quality_ocr/` | New OCR, rotation parents, archive addresses, acquisition receipts and model provenance |

**Reader contract.** Start with one of the three named refinement queues. Join by original SHA-256 and zero-based original `page_index`. Follow only the ordered `members`. For each member, verify the page owner and queue and compare role, page and raster digests and clockwise angle. A linked rider can have a different original SHA. If `archive` is present, `path` names a member of that ZIP. Otherwise `path` is relative to the project root. Verify bytes against `page_sha256` and read `result.lines` in native order. Use the exact `raster_path` and frame for that observation. Do not rotate upright coordinates a second time. Historical `compiled_index` and `attached_ocr_index` are diagnostic only. Keep the old source, the displayed image, the OCR observation and derived labels as distinct evidence.

**Downstream boundary.** Follow the [per-model supervision contracts](r37-v62-data-audit-20261222/model-data-contracts.md). Reconstruct the document and page relationships for the planner, partitions for 1A, static captions and fixed form material for 1B, document presentation choices for 2A and typed facts, ownership, grouping, continuation and placement for 2B. Page roles and line count alone do not provide these labels. Carry exclusions through whole-document and zone banks, continuation banks, geometry, style statistics, condition distributions, Clerk targets and every validation projection. Preserve unknowns as unknowns. Review old silver and gold labels against the surviving evidence before any stage accepts them. This release creates no new gold grades, changes no weighting and makes no extractor training or F1 claim.

## 8. Verification and reproducibility

Run from the repository root with the private snapshot and the original local environments available. Verification uses saved OCR and review decisions without a paid request or model fit.

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/scripts"
export PYTHONDONTWRITEBYTECODE=1
environments/paddle-ocr/.venv/bin/python -m scripts.r37_quality_ocr --verify-only
python -m scripts.r37_quality.release verify
sha256sum data/corpora/r37-generator-rebuild-20261222/quality/summary.json
```

The Python 3.12 synthesis environment ran the release commands. The review receipt SHA-256 is `1c307c294bbbbbeca19add82733a590a4a9c583fabb63c8a7651be4c6882260e`. The quality OCR manifest SHA-256 is `7b4aa277cb48328fd34a8238782f1cb548fb899886a56a9f6770057581aaeaf2`. The review fingerprint is `a27de314c687cf135f746a4c48ba85182a3d175cd4392a9815bbcd9a846f3d69`. `dry` assembles without publication. `publish` requires absent or identical output files. Verification reconstructs the release from signed-off scope decisions and pinned readings. It verifies reproducibility of applying those decisions. It cannot independently regenerate a visual judgment from a digest.

[Projection tests](../tests/test_r37_quality.py) and [OCR tests](../tests/test_r37_quality_ocr.py) add 58 cases. **279 tests passed** together with resolution, upright, recovery, rebuild and intake index checks, in 16.21 seconds of pytest time. Ruff checks and formatting passed on all nine new Python files. Tests include split and family substitution, stale aliases, missing and malformed decisions, protected chains, conflicting rotations, clipping and page index errors, lost members, repeated shipment rasters, altered artifacts and idempotent publication.

An independent readback verified all 18 table digests and six package files, reconstructed the six disjoint queues, checked all original and member addresses against prior ledgers, decoded all 5,482 OCR envelopes including archived members, verified their hashes, source, original index, frame and line counts, checked exact decoded pixel identities against the earlier inventory and reconciled 4,870 assigned members to 4,870 unique page addresses. No removed identity entered the new page view. The previous resolution verifier produced identical output before and after the new publication.

| Local measurement | Wall seconds | Host peak RSS, KiB |
|---|---:|---:|
| Prior release verification before | 18.40 | 279,064 |
| Prior release verification after | 16.76 | 277,980 |
| Initial 947-page OCR acquisition | 354.82 | 2,886,436 largest child |
| Final OCR assembly with remaining corrections | 80.7 | 2,735,480 |
| OCR verification without inference | 46.7 | 199,724 |
| Quality assembly, dry | 18.96 | 154,408 |
| Quality publication | 18.54 | 154,936 |
| Quality replay | 18.28 | 154,976 |
| Independent readback | 10.21 | 114,944 |

These are single local observations with variable cache state. They exclude visual review time and GPU memory. The old verifier took 1.64 seconds less and 1,084 KiB less peak host RSS on the second run. No training or inference hot path changed. No speedup is inferred. No external API or new upstream acquisition was needed.
