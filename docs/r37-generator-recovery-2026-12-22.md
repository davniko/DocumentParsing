# R37 second source review and bill recovery

22 December 2026 · Generator corpus · Private dataset, aggregate report

**Follow-up on the 39 historical covers.** The [maritime scope audit](r37-generator-maritime-scope-2026-12-22.md) rechecked all original pages, traced their use in training and pilot generation, and revises one shipping-instruction decision to an unresolved hold. Use its private decision list alongside the frozen reviews.

**Current disposition.** The [third source review](r37-generator-resolution-2026-12-22.md) retains these 383 starts and adds 323 candidates for scoped refinement. Open `resolution.html` for current decisions. The figures below describe the second review.

**217 additional bill faces from 197 PDFs are ready for label refinement.** A stricter recheck retained 166 of the original 231 and returned 65 to identity review. The current view therefore has **383 provisional bill starts in 363 PDFs**. The increase is 152 bill starts, or 132 source PDFs. Every first-pass candidate had exactly one proposed face.

This is a screening result. It does not certify 383 independent shipments, complete sets of pages, labels, or an improvement in extraction. No source was deleted, no grade or split changed, and no training ran as part of this pass. The first-pass data remains intact. The new view is stored alongside it in the ignored private directory `data/corpora/r37-generator-rebuild-20261222/`. Open `recovery.html` locally. Keep this directory private.

[First intake](r37-generator-intake-2026-12-22.md) · [Data specification](r37-v62-training-data-audit-and-rebuild-2026-12-22.md) · [Model-specific requirements](r37-v62-data-audit-20261222/model-data-contracts.md)

## 1. What changed

I extended the screen after finding that treating a PDF as one example overcounts originals, loses separate bills within a file and confuses repeated contact information with repeated shipments. The new processing uses the original page address throughout. Reviewers could recover a face with a missing continuation, identify copies and mark a form as useful for structure alone. Identity and authenticity reviews still apply after a positive visual reading.

| First queue | Files | Pages | Proposed starts before final holds | PDF files retained | Starts retained | Pages in selected blocks |
|---|---:|---:|---:|---:|---:|---:|
| Bundles | 129 | 938 | 151 | 94 | 113 | 289 |
| Identity comparison | 128 | 260 | 128 | 65 | 65 | 119 |
| Observation issues | 25 | 62 | 25 | 24 | 24 | 48 |
| Conflicting history | 24 | 68 | 21 | 8 | 9 | 21 |
| Authenticity | 144 | 263 | 96 | 6 | 6 | 16 |
| Image lineage | 87 | 87 | 86 | 0 | 0 | 0 |
| Known covers and remaining pages | 89 | 177 | 3 | 0 | 0 | 0 |
| Page type unresolved | 71 | 147 | 5 | 0 | 0 | 0 |
| Possible form only | 158 | 192 | 0 | 0 | 0 | 0 |
| Rider or missing face | 11 | 24 | 0 | 0 | 0 | 0 |
| Terms or attachments | 75 | 195 | 0 | 0 | 0 | 0 |
| Other documents | 748 | 1,161 | 0 | 0 | 0 | 0 |
| Format hold | 4 | 1 | 0 | 0 | 0 | 0 |
| **Newly screened** | **1,693** | **3,575** | **515** | **197** | **217** | **493** |
| First-pass refinement | 231 | 428 | 231 | 166 | 166 | 290 |
| **Total** | **1,924** | **4,003** | **746** | **363** | **383** | **783** |

The 493 newly selected pages comprise 217 faces, 256 continuations and 20 terms sheets. The full view contains 383 faces, 353 continuations and 47 terms sheets. The 736 face and continuation rasters are mutually distinct and absent by exact rendered pixels from the 5,201 historical and protected reference pages. Rescans, corrections, copy marks and OCR differences can defeat that test. Terms are tracked for sequence and can repeat.

Of the 197 additional PDFs, 147 came from the local backlog and 50 from the already acquired upstream material. They contributed 166 and 51 faces respectively. This pass used local files throughout, with no new AWS requests or paid inference calls.

## 2. Evidence and review design

The [retriever](../scripts/r37_recovery/retrieval.py) binds the work to the intake receipt, verifies its inputs and outputs, opens both processed archives, resolves original indices for reference controls and reads the actual expansion OCR. There are 8,317 indexed page observations, comprising 4,003 expansion and 4,314 historical. The 887 historical pages without indexed OCR remain represented in the existing physical and embedded-text graph. They cannot contribute OCR comparisons. An absent lexical match cannot clear that blind spot.

The historical ledgers and newer observations put their image digests at different levels. The loader requires the available receipt or result digest to agree with the recorded rendition, rejects contradictory or absent digests, requires contiguous native line indices and checks the normalized text digest. An initial run reading only the older location stopped at a New297 receipt. The corrected path passed on both formats. No order was synthesized from page position in a compacted dataset.

### Page and document readings

Two separate AI readers per panel reviewed all 866 sources in the ten unresolved visual queues, 2,218 pages. They used grouped page views, actual OCR rasters or higher-resolution inspection where appropriate, and observed text, numbering, references and page sequence. They received queue-specific instructions. The two sets of decisions were separate. These are correlated AI judgments and the screening was not blinded to queue history. Agreement is a consistency measure. There is no human-certified accuracy estimate.

| Panel | Files | Pages | Exact role agreement |
|---|---:|---:|---:|
| Bundle reconstruction | 129 | 938 | 937 |
| Initial identity queue | 128 | 260 | 260 |
| History, authenticity, image and observation exceptions | 280 | 480 | 464 |
| Ambiguous, form, missing and known covers | 329 | 540 | 362 |

The last panel has 178 disagreements. In 88 two-page electronic copies one reader encoded visible bill and continuation roles while the other encoded the attached audit workflow and suspected test status. Both observations are preserved. A disagreement never grants permission to use a face or rider.

[Reading validation](../scripts/r37_recovery/review.py) checks source membership, order, schema, list cardinality, character set, pair endpoints and links to observed spans. Reading codes use F for first populated face, C for a copy, R for a linked continuation, D for a copy's continuation, L for terms, A for other or empty, B for masked, mock or specimen, T for blank, U for uncertain and ? for disagreement. The first 231 retain their intake roles, with a new comparison of identity evidence. The broad negative panel has no new paired sequence.

[Bill construction](../scripts/r37_recovery/release.py) starts each block at an agreed F, preserves the original start index and includes consecutive R and L pages. A terms sheet can intervene without becoming cargo evidence. A copy, attachment, unknown or new face ends that view. No unknown gap is bridged automatically. All other pages remain addressable. When only a copy is linked to an earlier source the file still receives a source-level hold. This can withhold useful siblings, so the complete block inventory includes them.

### Bundles

The earlier 398 provisional faces counted physical appearances. Reading all 938 pages produced 151 first faces, 224 copy faces, 233 continuations, 309 copy continuations, 14 agreed terms pages, six other pages and one disputed leading notice. Some pages that looked like covers in isolation were repeated headers on continuing sheets. Comparing printed numbering, repeated bill references, cargo detail and copy sequence resolved these cases. A copy may have added charges or different text placement. C and D do not imply identical bytes or identical annotations.

Of the 129 files, 127 contributed one proposed start each. One held four and another held twenty. The four-bill source repeats two existing training page images. The other two starts remain visible under that source hold. The twenty-bill source passed the current face review. Keep all twenty grouped by origin for future split checks. Across the queue 31 files remain under identity review and four under direct repeat or reference holds.

### Retrieval and contextual comparisons

The first graph compares exact pixels, sufficiently long normalized embedded text or OCR and full sets of digit-bearing fragments. A full fragment set is a review signal even when the image differs. Same-file matches can be copies or valid continuations. They are separated from cross-file evidence. The second pass adds two checks.

1. For each of 8,317 OCR pages, create a set of case-folded alphanumeric lines, adjacent word pairs joined within a line and single words containing digits. Use binary occurrence and weight each feature by the natural log of page count divided by document frequency, then normalize the vector. All occurrences are pages, including repeated copies. The sparse cosine search excludes every page of the query's own file. It retains the closest page, closest reference front or provisional face, and all cross-source comparisons at or above 0.90. Rows are processed 64 at a time. A zero vector or no positive match produces no neighbor.
2. Reuse the [all-frequency span index](../scripts/index_r37_intake.py) for the agreed face and rider positions of 713 sources after direct face and copy alerts and sandbox checks. Search all OCR pages for the same alphanumeric run at least eight characters long with at least four digits. Keep original occurrence indices. These are retrieval settings inherited from intake. A hit does not assign a field type.

The 0.90 value schedules an enlarged inspection of the high-similarity tail. It has no calibrated interpretation as a decision boundary. For example, among the original 128 identity candidates, 45 first-pass faces had a closest score of at least 0.65, 12 at least 0.85 and one at least 0.95. Among the original 231, the corresponding counts were 74, 21 and one. For the 87 image candidates none reached 0.75. An exact-score rule would miss important photographic variants.

Two readers compared 39 high-scoring page pairs from first-pass face or unresolved queries outside the known-cover queue and without direct external exact alerts on that query page. They agreed on 11 same, 17 related and nine different pairs. Two disputed pairs remain unresolved. These are page pairs, sometimes multiple per source pair. The matches included a protected original and certified copy, and revisions with changed seals, dates or declaration information. Six sequential bills shared cargo, date, parties and vessel while carrying different bill and declaration numbers. Four test-platform files shared an underlying bill even though some cross-pair scores fell below 0.90. The review does not establish similarity-search recall.

There were 2,547 page and span hits across 529 of the 713 sources. Two readers examined flagged OCR contexts and investigated potential shipment links, selecting evidence peers for escalation. The stored decisions cover sources, with at most one cited peer per reader. The entire candidate list is preserved in the context table. No claim is made that every individual peer was visually adjudicated.

| Context result | Sources |
|---|---:|
| Both found only incidental evidence | 321 |
| Both found potential shipment links | 128 |
| Decisions differed or included uncertainty | 80 |

Contact details, tax or trader references and ordinary tariff codes can recur. Equipment, seal, declaration, purchase order and combinations of voyage, date and cargo may signal related shipments. The implementation preserves both directions of cited concerns. A cited peer can be held even when its own direct reviews were clear. It does not merge an entire component because of one common number.

Two readers checked the initial triggers on the 128 identity files, including their continuation context. Seventy were initially judged incidental by both. After considering all evidence 65 move to face refinement. The other 63 remain reviewable. Of the original 231, 88 had no qualifying shared span and 78 had two incidental decisions. Among the remaining 65 there were 21 two-reader concerns, 40 cases with one incidental and one possible-shipment opinion, and four incidental versus unclear cases. All 65 remain on hold. Counting them as confirmed duplicates would exaggerate the evidence.

**Follow-up for reused purchase orders.** Twenty-seven bundle sources were independently challenged again. Across 35 actual order-sharing pairs, reviewers found different bill and declaration references and distinct equipment and invoices. Two pairs shared a sailing. Both readers judged all 27 distinct from their compared order peers. We kept the relationship for split review, released 25 to a dedicated subdivision of the PDF queue, and retained two holds because of other incoming concerns. The order decision cannot clear an unrelated warning.

## 3. Other material recovered or held

* **Standalone images.** Of 87 files, 86 had agreed usable-looking faces. Sixty-three are available for image and lineage review, comprising 37 unscaled and 26 scaled files. Twenty have identity warnings, three lack a qualifying comparison span and one is cropped and disputed. Compare the nearest page and original image before attributing a new shipment. A marked copy or photograph may be useful for observation robustness. None of these 87 adds to the PDF total.
* **Orphan sheets.** Four standalone riders had no known parent in their file. Two independent searches across all indexed OCR, followed by inspection of the images, found the same two cross-file parent links. One pair has matching printed bill and booking identifiers despite OCR variation, complementary pagination and reconciling carton, container, weight and volume totals. The other has the same bill reference, vessel, voyage and complementary pagination. All four members of the two proposed pairs are scaled images. Parents remain under identity review. The two unpaired sheets remain unresolved. The links do not concatenate files or create training targets.
* **Known covers.** Of 89 known-cover files, 87 trace to the previously found test-linked shipment. Together with two ambiguous files, that review panel contains 89 versions with essentially the same continuation above the footer. Eighty-eight add an electronic audit panel. Fifty-six of those contained explicit test, demo or sandbox language in the panel. Another 32 can evade that literal screen. The other two known-cover files were a one-page reference match and a reference-linked continuation set missing a printed page. No fresh independent bill is claimed.
* **Forms.** Six physically distinct blank pages, representing at most five apparent layout families, are candidates for the static form layer. Check overlays and resolution. A test form can teach a verified printed rule or caption. Neither a populated test field nor an empty cell automatically provides Clerk supervision.
* **Dummy history and other warnings.** No historical dummy enters the PDF view. Seventy-one sources have a primary provenance hold. A further 15 have a primary authenticity hold, including default-date or placeholder concerns. These may retain region-level value. In the original authenticity queue, six ordinary maritime PDFs passed the stronger review. Four used test-related language in a legitimate context and two had OCR artifacts. A keyword veto alone would have lost them.
* **Negative checks.** A broad review revisited the 823 other or attachment sources, 1,356 pages including 81 terms pages. An additional 122-page challenge panel used title cues, supporting maritime phrases, history and nearest-cover scores. Its non-terms search included the one renderable format hold. The 0.08 comparison threshold and wording cues only select pages for inspection. No unambiguous missed maritime face emerged. Fifteen records remain flagged for mixed-mode scope, including an Arabic bill with a named vessel and ports alongside truck and driver details, two ferry manifest entries and an international consignment with ports. Poor Arabic recognition limits the text screen.
* **Format exceptions.** Two spreadsheet packages remain excluded. A diagnostic partial decode of the broken JPEG showed an invoice. No repaired image was admitted. The remaining PDF still has an unresolved parser discrepancy.

## 4. Historical control findings

Comparison against apparent air documents surfaced nine air waybills in the training archive. A broader cover review used all 1,726 historical first pages, followed by independent review of 45 suspects. Both reviewers agreed on **39 off-target covers**. Of these, 33 were training and six validation.

| Observed type | Train | Validation |
|---|---:|---:|
| Air waybill | 9 | 0 |
| Road consignment or domestic road bill | 15 | 6 |
| Customs form | 2 | 0 |
| Booking amendment | 2 | 0 |
| Shipping instructions | 3 | 0 |
| Delivery order | 1 | 0 |
| Forwarder receipt | 1 | 0 |

Thirty-eight have historical `r34v2_silver` provenance and one has label source `none`. The designation alone does not establish which targets a particular trainer consumed. There is no causal inference about performance. The second review concentrated on suspects and does not guarantee all other historical documents are clean.

Six further files remain for scope or page selection review. Three training files, including one marked `gold_real`, begin with a notice and have a usable-looking face on their second page. Another two start with a schedule or possible rider. One validation file is ambiguous between road and ferry use. The new historical flags supplement the first report's wrong joins, render differences and test-network warnings. Keep their union by original address and reason. No historical assignment was modified.

## 5. Private files and evidence limits

| Relative path | Contract |
|---|---|
| `recovery.html` | [Offline index](../scripts/index_r37_recovery.py). Document links, original page numbers, review alerts, thumbnail and actual OCR raster. Browser page numbers start at one. |
| `recovery/refinement_blocks.jsonl` | 383 provisional starts with ordered members, original zero-based indices, role sequence, OCR and raster digests, copy positions and flags. First review retained 166, newly recovered 192 plus 25 separate order siblings. |
| `recovery/sources.jsonl`, `recovery/queues/` | Exactly one current source disposition per input. Includes original decisions, paired readings, unresolved scope, identity and provenance information. |
| `recovery/pages.jsonl`, `recovery/blocks.jsonl` | All physical pages and all 746 proposed starts including holds. Unattached originals remain visible. Never use all 746 as training examples. |
| `recovery/context.jsonl`, `recovery/pairs.jsonl` | All-frequency occurrence and peer addresses and the 39 double-read high-overlap comparisons. |
| `recovery/blank_pages.jsonl`, `recovery/orphan_links.jsonl` | Separate form observations and proposed or unresolved links. |
| `recovery/baseline_flags.jsonl` | 45 additional control flags, linked to historical source and original page. |
| `recovery_readings/`, `recovery_comparisons/` | Frozen review decisions, negative scope checks and OCR similarity evidence. The readers' decisions are preserved inputs to replay. |
| `recovery/summary.json`, `recovery/index.json` | Input, implementation and output hashes and the index receipt. |

The source queues partition all 1,924 files. There are 172 newly retained standard PDFs, 25 retained order siblings and 166 earlier PDFs. The remaining dispositions are 63 images, six blank forms, two linked riders, 198 identity holds, nine direct reference or repeat holds, 109 test-network holds, 201 tests or specimens, 71 provenance holds, 15 authenticity holds, 15 mixed-transport checks, three observation holds, 12 unresolved, four format holds and 853 other or terms files. The 109 are expansion sources routed by the broader sandbox rule. That number is distinct from the original family of 103 across cohorts.

**This screen qualifies faces for label refinement.** Seven selected blocks have unresolved scope somewhere in the file. Four have display differences requiring the actual OCR frame. Two carry printed page-two warnings, one has nonconsecutive pages and another lacks the declared third sheet. These flags can overlap and are not an exhaustive completeness audit. A stop at an unassigned page cannot teach end-of-document behavior. Continuations and terms in the selected blocks are context for detailed qualification. Any later training export needs ownership, completeness, verified task-specific labels and shipment-group split closure. In particular, keep the 20 bills in one source and the shared-order families together for split review.

## 6. Reproduction and tests

The frozen intake summary SHA-256 is `659a199e8c4e8698d053833ff0a26b00d9d83a378921d903d42b9622fe91831d`. Recovery summary SHA-256 is `0982cf412c395207557178273981cb20951baa278d98e005c164db794ba3cbc2`. New corpora require their own review inputs and version. The commands below run against the existing private snapshot from the project root. Local OCR reference catalogs must remain available. No server, API or download is required.

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/scripts"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
P="$HOME/.local/share/venvs/documentparsing-train/bin/python"
B="$HOME/.local/share/venvs/documentparsing-synth/bin"
"$P" -m scripts.r37_rebuild.verify
"$P" -m scripts.r37_recovery.retrieval
"$P" -m scripts.r37_recovery.release
"$P" -m scripts.index_r37_recovery
"$P" -m scripts.r37_recovery.verify
PYTHONPATH="$PYTHONPATH:$HOME/.local/share/venvs/documentparsing-train/lib/python3.12/site-packages" \
  "$B/python" -m pytest -q tests/test_r37_recovery.py tests/test_r37_rebuild*.py tests/test_index_r37_intake.py
```

The train environment supplies SciPy. The local synth environment supplies pytest. Both use Python 3.12. [Targeted tests](../tests/test_r37_recovery.py) plus the intake suite passed, 157 tests in 11.57 seconds. Ruff lint and formatting passed. Tests include contradictory or missing image bindings, missing and duplicated identities, line-order changes, cross-file substitutions, unbound peers, copy and uncertainty boundaries, no repeated raster admission, changed page counts and attempted label promotion.

The [recovery verifier](../scripts/r37_recovery/verify.py) reconstructs the outputs from the stored readings, checks the file and queue partition, verifies the page and block membership and rehashes the OCR receipts and actual PNGs for all 4,003 expansion pages. The original verifier checked all 4,178 originals and the 9,204-page inventory. Independent aggregation reconciled the table against both inventories. A local Chromium smoke check found 519 expandable entries and 994 previews, decoded a preview, checked all anchor protocols were local and displayed the expected 217, 166 and 383 totals.

| New work on this machine | First pass | Replay | Peak RSS across the two runs |
|---|---:|---:|---:|
| OCR retrieval, including receipt reads | 24.24 s | 24.52 s | 569,756 KiB |
| Recovery compilation and internal checks | 2.80 s | 2.60 s | 227,240 KiB |
| Offline index | 31.75 s | 31.54 s | 102,444 KiB |
| Recovery verification | 17.51 s | 15.47 s | 242,040 KiB |

The retrieval, release and index reproduced byte-identically. Timings cover local computation, not AI review time. None of these operations runs in the training or inference path. Verification establishes that the saved artifacts match the observations and decisions. It cannot certify every review judgment, provenance or shipment relationship.
