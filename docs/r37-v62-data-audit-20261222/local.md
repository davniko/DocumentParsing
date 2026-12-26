# Local source admission, reuse and dropped pages

[Return to the data audit and rebuild specification](../r37-v62-training-data-audit-and-rebuild-2026-12-22.md) · 22 December 2026

> This chapter records the audit before the 11:25 corpus rewrite. Where V3 differs, use the [new training data comparison](v3.md). For the subsequent pilots see the [later measurements](pilot-alignment.md) and [processing requirements](model-data-contracts.md). Links to source files open the working tree, which can change after the recorded measurements.

## Units and inputs

A historical classification row, an S3 key, a downloaded file, a unique set of PDF bytes, a staged copy, a logical bill, a face, an equipment list and a training page have different identities. All joins in this section use **original file SHA-256** unless otherwise stated. The clipped PDF SHA is a second identifier with an explicit edge to the original. The join is essential since the same source can have an original version and several truncated copies, often with different names.

The local baseline is the following. File paths are relative to the project root. Private manifests and receipts can contain customer data.

| Source | Population and purpose |
|---|---|
| `data/catalogs/classification-catalog-d52a5273b036/{catalog.jsonl,raw-inventory.jsonl,statistics.json}` | 4,035 catalog rows and 4,135 old inventory objects including 294 mirrors. For the subsequent live inventory and recovered source matches, see the main report. |
| `data/snapshots/*/manifest.jsonl` | 2,729 new BLC/SWB, 294 old unprocessed and 570 old classified references. The 3,593 manifest rows map to 3,471 catalog rows with local aliases. Some rows have multiple references. |
| Unique local sources | 3,325 byte-distinct PDFs and 7,787 PDFium pages. The old `artifacts/paddle-ocr/all-originals-ppocr6-structured-v1/inventory.json` reports 7,786 eligible pages with one originally quarantined one-page source. That directory has inventory and configuration, not a complete OCR pass on 3,325 files. |
| Historical metadata | 3,578 final classifications including 3,094 BLC or SWB. Of these 3,094, 2,970 have at least one local alias, 124 lack one. 434 reported drops include 431 dummy decisions and three triage exclusions. There are also eight missing final classifications and 15 never classified. |

Grouping **all** snapshot aliases by the recorded digest gives the following disjoint file counts. The historical flags remain hypotheses for source review.

| Local cohort in precedence order | Files | Pages | First page with at least 100 embedded alphanumerics |
|---|---:|---:|---:|
| At least one retained maritime alias | 2,825 | 6,988 | 1,436 |
| No maritime alias, at least one historical dummy flag | 166 | 190 | 162 |
| Other | 334 | 609 | 130 |

One additional dummy alias is attached to a retained maritime file in the protected population. Of 167 distinct files with any dummy flag, all 167 used LLM detection. The recorded confidence was at least 0.90 in 154 cases. That confidence has no established calibration on the deleted population. Among the 166 dummy-only files, 148 also had an initial BLC prediction. A model can identify the type of form and still classify it as a demo. Of the 334 other files, 102 carried invoice, 91 packing-list, 90 origin certificate, 46 air waybill, three unknown and two unclassified final labels. Two had an initial BLC prediction. These signals support separate checks of form type, authenticity, completeness and usability for each task. They do not prove any particular admission count.

Across the actual 1,557 training files, 793 lack any page with 100 normalized alphanumerics, 77 mix both kinds of page and only 687 clear that threshold throughout. In the 169 validation files the respective counts are 107, 16 and 46. These are measurements of extractable strings. They cannot establish that the strings are visible, that a page is a scan, or that a form is readable. Requiring a rich embedded text layer would exclude much of the existing population.

## How the historical sets fit together

1. **Old extraction selection.** The `blc-swb-remaining-842b3fdd590b` selection reported 2,824 locally ready content groups before 650 pilot groups were excluded, leaving 2,174. Its max-15-page derivative has 2,164. The all-alias inventory above adds the one originally quarantined file. These old sets and the 2,483-entry `blc-combined` manifest are derivatives of the snapshots. They cannot simply be summed.
2. **Filtered pool.** The [historical selection program](../../artifacts/paddle-ocr-selection-20261006/prepare_filtered_sources.py) starts with 2,174 older retained records plus one reviewed addition. It excludes 257 files from the 2,175. There are 124 due only to earlier published curation decisions, 112 only to the 1–5 page requirement and 21 due to both. The result is 1,918 PDFs and 3,717 pages, including all 660 current train and validation references of that era. Prior decisions are retained in `data/corpora/paddle-bl-swb-filtered-max5/selection.json`. Several exclusions concerned the older extractor task, including multi-goods documents. Their relevance differs for blank-form and semantic training.
3. **Untapped pass.** Of the 907 retained maritime digests outside the filtered 1,918, the prior untapped audit skipped the 145 published exclusions and the one originally quarantined PDF, leaving 761. The staging step retained 706 and skipped 55. The 55 comprised 38 marked road/Arabic/non-English, nine marked missing maritime text, three marked another document class, three duplicate staged digests and two sparse. The 706 originals had 2,774 pages. Clipping removed 1,036 across 172 documents before OCR. The [V4 post-OCR screen](../../scripts/post_ocr_filter_and_firewall_v4.py) excluded 154 for similarity to the 170 pilot/evaluation cases, 28 for similarity to the 150 Gate 2 cases and 23 for insufficient maritime signal. It kept 501 bills with 1,001 pages. The 501 include 30 prior page-limit exclusions. These sets are not disjoint additions to 2,175.
4. **Filtered mining and label recovery.** The [V4 builder](../../scripts/build_v4_multipage_dataset.py) combined 1,369 filtered and 501 untapped sources. The filtered portion has 490 historical real, 721 initial silver, eight promoted silver, 147 relaxed and three LLM layout cases. The untapped portion has 353 initial silver, five promoted, 139 relaxed and four layout-only. The 885-entry `data/curated/staging/macro-layout-pilot-v1/corpus-splits.json` mining list includes five also supplied as gold and one protected source. The mining output called `silver-mining-885.jsonl` contains 727 records, while its summary covers 854 requested and 696 accepted. The joined provenance is the evidence for final counts. The [tail process](../../scripts/recover_v4_tail_anchors.py) summary records 56 recovered from truncated prefixes among 286 relaxed predictions. A layout label or parseable prefix is only evidence for the specific aspect measured.
5. **Current core.** The 1,870 originals contain 4,450 pages. Of these, 562 were removed before OCR and another 294 after OCR, leaving 3,594. In the [V6 split policy](../../src/document_ocr/synthesis/flow_v6/corpus_compiler.py), 164 were held out and 13 removed as direct or transitive hard controls. That makes 1,693 eligible. The [V6.1 compiler](../../src/document_ocr/synthesis/flow_v6/corpus_compiler_v61.py) required page zero, losing another 56 with quarantined first pages, all on the training side. Its result has 1,468 train and 169 validation PDFs. By the old labels, the 1,468 comprise 421 former train, 132 regression, 835 protected and 80 repeated. The 169 comprise 126 former train, 18 regression, 12 protected and 13 repeated. The old word “protected” often meant a connected form family. Reusing these documents intentionally weakens the old family exclusion. It does not by itself establish identity with a test bill.

## New297 was a re-admission pass

The directory is named `artifacts/paddle-ocr/catalog-new296-clipped4-ppocr6-v1/`. It contains **297** candidate entries. The historical `prep_new296_candidates.py` excluded known ledger IDs, protected IDs and native cache directory names. Some directories are named by staged hashes. **96 of the 297 were previously staged under a different digest and had already been OCR'd.** They include five originals represented in protected panels by clipped files. All five were dropped during the later screen. These were measurable failures of the initial identity test even though none of the five reached the training data.

| Prior disposition, exclusive | Submitted | Admitted after OCR | In current decoupled train |
|---|---:|---:|---:|
| Earlier published exclusion | 145 | 80 | 72 |
| Previously staged with a different digest and excluded for template resemblance | 96 | 7 | 7 |
| Skipped at untapped staging | 55 | 11 | 9 |
| Quarantined original with contradictory page counts | 1 | 1 | 1 |
| Total | 297 | 99 | 89 |

The [New297 gate](../../scripts/ocr_and_firewall_new297.py) dropped 152 as template matches, 40 for weak maritime signal and six for low first-page line count. The 99 survivors have 163 active pages. The [Clerk compiler](../../scripts/compile_clerk_v2_corpus.py) requires a resolved target. All 89 actually added had a non-null parsed target. The remaining ten had no parsed target, including three loop stops. These ten account for 27 source pages and 19 active pages. Failure to decode an old answer is not evidence that the paper, its static captions or typography were unusable. For this added cohort, the compiler fabricates the observation structure from OCR with empty physical rules and glyph anchors. The absence of that supervision cannot be treated as evidence that these forms have no rules.

The following interactions affect the credibility of this admission path.

* Seven previously excluded pilot-template matches were admitted. Stored similarities under the original policy were 0.9055–0.9520 visual and 0.7397–0.9153 anchor sequence. V4 used a direct grayscale thumbnail and token-sequence similarity against the visually closest control. New297 used re-resized thumbnails and a character sequence on concatenated anchors, a different mixture and several alternative tests. This is a changed metric with different preprocessing. The observed reversals do not establish whether the same shipment was reused.
* The 72 historical curation exclusions that entered training include ten previously flagged as redundant shipment copies, 16 as multi-goods outside task scope, three as scope/test/demo, and one with an explicit electronic test/dummy wrapper reason. Other flags include absent parties, missing columns, omitted cargo in OCR and an incomplete middle sheet. Historical flags are **review triggers**. Old task exclusions and confirmed fake data have different implications.
* The original page-count conflict was documented in `artifacts/paddle-ocr/all-originals-ppocr6-structured-v1/config.json`. PDFium saw one page, the classifier declared eight and an earlier pypdf recovery found four. New297 used the declared count, requested up to four and rendered one. The 297 files have 1,313 PDFium pages. A nominal cap sum of 786 reduced to 783 cached pages after the actual length check. This source is in the current training set. Another 123 originals exceeded the four-page cap. The script's restart condition accepts a thumbnail and any existing page JSON, even when the expected set is larger. The current count alone does not validate resume behavior under interrupted writes.

## What remains outside the current experiment

For the additional cover comparison and visual triage see the [post-pilot review](post-pilot-processing-and-yield.md). The counts here describe the original inventory before that prioritization.

The 2,825 maritime originals divide into 1,557 training files, 169 validation files, 351 protected panel originals, 164 calibration/diagnostic/reserved files and the **584 files below**. These five sets are disjoint by original SHA. The last 584 are a review inventory, **not 584 eligible bills**. It includes hard exclusions and cases previously dropped by more than one pathway. Assignment precedence below is legacy filtered, V5 ledger, latest New297 outcome, then residual untapped. It prevents double-counting.

| Primary historical state | Originals | Source pages | First pages with ≥100 embedded alphanumerics | What the existing records warrant |
|---|---:|---:|---:|---|
| Filtered 1,918, outside both V5 and protected IDs | 224 | 442 | 186 | Reconcile twin and cluster flags, re-identify shipments and inspect later sheets independently |
| V5 outside V6.1 for hard-control or first-page quarantine | 69 | 144 | 67 | Preserve hard separation for the 13 and inspect the 56 for genuinely separate bills or usable later pages within the same split |
| New297 survived the screen, no parsed target | 10 | 27 | 7 | Separate visual and physical utility from teacher failure |
| New297 non-maritime signal or sparse | 46 | 95 | 45 | Review all pages for document type and first valid sheet |
| New297 template flag after removing protected originals | 147 | 943 | 94 | Resolve form reuse versus shipment identity and trailing sheets |
| Untapped template flag outside New297 and protected originals | 65 | 142 | 25 | Same issue under an earlier metric |
| Untapped low signal outside New297 | 23 | 26 | 0 | Visual review required to assess scans |
| Total | 584 | 1,819 | 424 | No automatic admission implied |

The historical `audit_corpus_1918_clusters.py` selected “exact twins” using nearest combined similarity, equal page count, a first-page region count difference no greater than five, geometry similarity at least 0.96 and text similarity at least 0.72. This is **approximate resemblance**. Its old output assigned 735 candidates to historical training twins and 74 to validation twins, with 1,109 remaining. Its mining selection then withheld clusters associated with Gate 2 or validation. The stored 885 mining and 150 Gate 2 IDs support membership tests. The old summary alone does not provide an individual reason for all 224. Under a separate strict cover screen below, 41 of the 224 shared a cover with the currently used or reserved population. In 40 of those 41, at least one later page did not have a qualifying exact match in that population. This can mean varied attachments, changed bills or inadequate text evidence. It does not prove that the 183 other covers are independent.

## Independent page checks and why the unit of reuse matters

The audit compared all original PDFium pages across the 3,325 unique PDFs. A screening key used both exact 224-pixel-long-side grayscale image bytes with dimensions and the exact case-folded alphanumeric embedded text after removing other characters. It required at least 100 alphanumerics and at least 0.1% of pixels below 220 gray. These thresholds identify a specific high-information subset for a reproducible smoke check. They exclude many scans and do not define a release criterion.

* Ten training covers formed four cross-file groups of sizes 2, 2, 2 and 4. Each group was independently re-rendered from the original PDFs at **200 dpi RGB**. Within each group, every cover had exactly the same dimensions and RGB byte hash. All ten sources had two pages. **Every second page differed within its own group** at 200 dpi. Two groups crossed from the historical core into New297. Eight of the ten covers entered via New297 with earlier redundant shipment flags. This establishes six extra exposures to identical cover pixels, without establishing the semantic value of the second sheets.
* No qualifying joint page key was shared between intended training and validation pages or between either set and the protected 351 or the other 164 held-out sources. This narrow result excludes many visual twins, scans and anonymized variants by construction. It cannot certify semantic or family separation. It refers to the intended source pages, separate from any ordinal mismatch in downstream OCR consumption.
* A whole-file digest misses the identical covers. A first-page digest alone loses potentially valuable later sheets. The recoverable unit is the individual observed sheet with its document, shipment group, version, original page number and reuse history. Repeated static geometry, repeated shipment facts and novel continuation content need separate counts and eligibility decisions.

## Missing source pages in current documents

To reconstruct intended retained indices, the audit joined the V5 observed page list to the original by the staged-to-source map, removed the V6 quarantine indices and the two otherwise skipped blank continuations, and used New297 active prefixes for additions. Every V5 observed page list was a zero-based prefix. Reconstructed counts agreed with all current stored page totals. A compacted ordinal is unsafe as a key if an interior page was dropped. These numbers measure intended structural coverage. They do not assume that downstream text alignment was correct.

| Split | Original pages | Intended pages | Missing pages | Files with missing pages | Missing pages beyond the blank and exact-repeat checks |
|---|---:|---:|---:|---:|---:|
| Train | 3,838 | 2,975 | 863 | 228 | 824 |
| Validation | 320 | 253 | 67 | 29 | 67 |
| Total | 4,158 | 3,228 | 930 | 257 | 891 |

The 930 comprise 503 removed before OCR in the historical core, 242 more at its post-OCR selection, 120 later quarantines, two other blank continuations, 38 outside the New297 cap and 25 cut by the New297 copy heuristic. In the 863 training omissions, 12 were below the thumbnail ink threshold, 20 further thumbnails exactly matched a retained sheet of that bill, and another seven had matching normalized text of at least 100 characters. The remaining 824 were split between 514 with different embedded text and 310 without sufficient embedded text. This last number is sensitive to stamps, scanner shifts and whether a language or image has a usable text layer.

A second sensitivity check resized each thumbnail to 17 by 16 pixels using Lanczos, encoding the 256 left-to-right gray comparisons. For every remaining page the minimum bit distance to any retained page of that file was measured. Of the 824 training pages, 199 were within eight bits, 224 were 9–24 bits away and 401 were farther than 24. These bins describe variation only. Even a very different sheet can be an unrelated invoice, while a near copy can carry an amendment. Neither comparison supplies a business label or a decision to include.

The old OCR cutoff tests compare later token sets with the cover at Jaccard 0.65 or 0.52 plus a recognized title. They also stop at certain apparent non-bill pages and remove sparse tails. The first detected boundary discards the entire suffix. A repeated cover, a customs attachment and a true end of bill are distinct events. Counting surviving prefixes as complete unconditionally would teach premature endings. A source review needs a page disposition, parent relationship, completeness or censoring flag and original address for every page, including later bills in the same file. The 891 unresolved pages are a workload estimate for inspection, not a projected gain.

## Evidence and reconstruction details

The local inputs in addition to the snapshot manifests were `data/corpora/paddle-bl-swb-{filtered-max5/selection.json,untapped-v4-clipped5/selection-v4.json}`, `artifacts/macro-layout-flow-v4/{post-ocr-firewall-audit-v4.json,tail-recovery/tail-recovery-summary.json}`, `artifacts/r37-structure-20261220/{sources.json,ledger/groups.json}`, `artifacts/r37-generator-data-20261220/dataset/private.json`, and the actual train/val JSONL outputs under `artifacts/flow-v61-guillotine-data`, `artifacts/flow-v61-clerk-v2-data` and `artifacts/flow-v62-decoupled-data`. SHA joins used every `local_snapshot_aliases[].snapshot_record.source_sha256`, retained `original_sha256` for untapped data, stripped only the `pdf_` prefix for ID comparison and resolved staged IDs through `staged_sha256` plus the V5 source map. The original alias link remains essential even for an excluded staged copy. The old browser-workspace scripts are under the original project dossier's `scratch/` directory, specifically `audit_corpus_1918_clusters.py`, `corpus_1918_exhaustive_audit.json`, `audit_untapped_761_wsl.py`, `stage_untapped_v4_wsl.py` and `prep_new296_candidates.py`. These external working files describe selection behavior. The counts above use the resulting manifests, without re-running those builders.
