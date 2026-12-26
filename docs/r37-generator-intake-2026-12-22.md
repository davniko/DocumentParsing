# R37 generator intake and first source review

22 December 2026 · Bills of lading and sea waybills

**Current disposition.** The [third source review](r37-generator-resolution-2026-12-22.md) retains the [second review](r37-generator-recovery-2026-12-22.md) selection and extends it to 706 provisional bill starts in 686 files. Use the private `resolution.html` index. The earlier intake remains frozen for comparison.

**Source intake is complete for this snapshot.** The new private dataset is `data/corpora/r37-generator-rebuild-20261222/` (about 8.9 GiB). Open its `index.html` locally. Its `README.md` is the data dictionary. The processed archive preserves 1,557 training and 169 validation sources. There are 231 additional originals with 428 pages in the first queue for label refinement. No new sample has been promoted to gold, added to a training split or used for fitting.

This is the acquisition, exclusion, observation and first review portion of the [rebuild specification](r37-v62-training-data-audit-and-rebuild-2026-12-22.md). Identity, actual bill boundaries, field ownership, applicability and independent label verification still need work. The [per-model contracts](r37-v62-data-audit-20261222/model-data-contracts.md) still govern qualification. The review did not produce MPCI annotations or measure extractor F1.

## What to open

| Relative to the new dataset | Use |
|---|---|
| `baseline/manifest.jsonl`, `intake/baseline_review.jsonl` | Historical processed samples, split, source and original page mapping, incorrect links, rendering discrepancies and review flags |
| `local/manifest.jsonl`, `upstream/manifest.jsonl` | Authoritative map to the copied source files and older decisions |
| `intake/sources.jsonl`, `intake/queues/` | A single current disposition for every expansion source, with additional reasons retained |
| `intake/pages.jsonl`, `observations/manifest.jsonl` | Visual evidence, role hypotheses, OCR records, raster identities and native observations |
| `intake/reference_and_candidate_pages.jsonl`, `intake/page_links.jsonl` | Every original page and comparisons across cohorts, including pages missing from old processing |
| `review/no_shared_span.jsonl`, `review/compare_common_spans.jsonl` | Two complementary subdivisions of the first queue. The second contains page and line addresses for further comparison. |
| `intake/summary.json`, `review/summary.json` | Status, counts, input digests and output checksums |

The [offline index builder](../scripts/index_r37_intake.py) groups the first queue and links originals, diagnostic thumbnails, full OCR rasters and native-order observations. It uses local files only. Avoid copying this directory to a report, committing it or sharing review screenshots. The full inventory contains sensitive unrelated attachments as well as business records. The project already ignores `data/`. These are private local files on the Windows drive, subject to its filesystem permissions. No documents were sent to a remote annotation service. AWS access was read-only. Source requests and transfer may incur AWS charges.

## Inventory reconciliation

| Source role | Files | Pages under the primary decoder | Expansion OCR |
|---|---:|---:|---|
| Historical training | 1,557 | 3,838 | Excluded |
| Historical generator validation | 169 | 320 | Excluded |
| Direct protections | 351 | 656 | Excluded |
| Calibration, diagnostic, reserved | 164 | 355 | Excluded |
| Hard exclusions | 13 | 32 | Excluded |
| Local historical maritime outside those groups | 571 | 1,787 | Yes |
| Local historical dummy only | 166 | 190 | Yes |
| Local other | 334 | 609 | Yes |
| Additional upstream files | 853 | 1,417 | 850 readable sources |
| **Total** | **4,178** | **9,204** | **1,921 sources and 4,003 pages** |

The 2,254 excluded sources were used only as references for this processing step, including physical rendering to check overlap. They contributed zero new OCR jobs. Every page is keyed by original SHA-256 and zero-based original ordinal. An individual source can include several bills. Multiple source files can represent one bill. Counts of pages, documents, files, candidate groups and labels are separate.

### Local and processed copy

[Local reconciliation](../scripts/r37_rebuild/local.py) checked the catalog, staging maps, filter reasons, historical V6 split closure and actual V3 train and validation files against the frozen audit. It checked the sizes and digests of the snapshot aliases, then wrote and reread 3,325 byte-distinct original PDFs totaling 2,060,904,654 bytes. The five protected IDs that point to clipped versions resolve through the original mapping. A quarantined cover also appeared under the older filtered population. Its later quarantine takes precedence. The lists of 13 hard holds and 164 withheld sources were recomputed from the ledger.

[The archive](../scripts/r37_rebuild/baseline.py) stores 8,223 processed files totaling 1,286,626,508 original bytes. There are 30 shared files, 1,637 compressed observation ledgers, 3,350 OCR receipts and 3,206 native JSON records. Two uncompressed ZIPs preserve long individual paths without expanding them beneath the new root. Archives and shared dependencies include historical extra rows. Select records using the manifest, never by enumerating every file. The 1A view still covers the 1,468 base training documents. The later Clerk and blank corpus includes 89 additional sources. The archive retains all applicable label files and earlier grades as evidence.

The old 2,975 plus 253 processed pages were reconciled with 3,838 plus 320 original pages. The 863 training and 67 validation omissions remain visible. No invented indices were inserted. All 13 incorrect training joins on 12 sources and both incorrect validation joins on two sources remain explicitly quarantined. No old training label has been silently corrected or promoted.

### Acquisition and correction to the earlier estimate

[The upstream collector](../scripts/r37_rebuild/upstream.py) confirmed the same 303,390-object listing twice. It resolved the 4,035 catalog rows by lineage, exact filenames and source evidence. It conditionally read 1,109 keys, checking ETag, size, last modification and body digest, and verified their saved copies. The primary 931 reads included mirrors. The 5,546 already represented keys matched local metadata and did not receive another full body comparison. That distinction matters for any claim of exhaustive byte-level coverage. The audit scope is the established raw, calibration, staged and FIATA lanes of the named repository. The acquisition did not convert every historical repository artifact or archive member into an original.

The original 488 additional PDF-suffixed files and 188 unscaled images are present. **The earlier assertion that all 178 scaled image stems also occur unscaled was wrong.** The current comparison found zero exact shared stems, including zero common UUID suffixes. The 178 additional keys yielded 177 distinct files. I acquired those too, bringing this batch to 853 distinct payloads totaling 414,074,640 bytes.

There are 482 PDFs with 1,049 PDF pages, 368 readable images, two spreadsheet packages and one unreadable JPEG. Four of the images have PDF suffixes upstream. The spreadsheets were identified as data packages and never executed. Their contents and the unreadable file have explicit holds. The scaled comparison found no exact match against the other page pixels. Close visual comparisons included apparent redactions, ordinary same-form different-content pairs and misleading sparse matches. None of the 177 are credited as additional independent bills. Of those files, 38 reached image lineage review, 130 were classified other, five need type review, two need a rider check and two may be blank or test forms.

## Page identity and observation checks

[The independent PDF check](../scripts/r37_rebuild/second_parser.py) examined all 3,807 PDFs. PDFium and pypdf agreed on page count and normalized rotation for 3,804. One existing training PDF has one PDFium page, four traversable pypdf leaves and eight declared pages in both the root count and historical metadata. The other failures are malformed Boolean objects in one protected and one local other document. No source was rewritten. The three parser holds intersect the expansion inventory once. The four expansion format holds consist of that one case and the three upstream media failures. Physical counts above use PDFium and preserve the disagreements separately.

[Screen views](../scripts/r37_rebuild/pages.py) record dimensions, rotation, text fingerprints, ink and image signatures independently of OCR. They are diagnostic views. Page arithmetic, annotations, form appearance and large-image scaling can cause differences from the canonical observation. The [reference render](../scripts/r37_rebuild/reference.py) used the project renderer with production settings and bounds derived from actual source lengths. The 4,003 expansion rasters come from [the observation run](../scripts/r37_rebuild/observe.py). The full comparison found different pixel hashes between the two views on 73 expansion pages and eight reference pages. Twenty-five local preliminary rasters reached 3,501 pixels due to rounding. All comparison and training-coordinate decisions must use the corresponding actual raster. Display differences are flagged and excluded from the first refinement queue.

[Historical New297 replay](../scripts/r37_rebuild/historical.py) reconstructed all 144 historical training PNGs exactly. All 144 encoded byte hashes differed from the current renderer. Compression alone accounted for 126. The remaining 18 across 16 sources, five covers and 13 later pages, changed dimensions. The old path rendered at 200 dpi and resized to 2,600 pixels. The active renderer bounds direct rendering to 3,500. Replaying both settings reproduced all 18 differences. Keep OCR positions with their own rendition.

### Paddle processing

The wider run covered all 2,028 maritime pages, 532 dummy-labelled pages, 364 image-queue pages and 1,079 other pages. These are provenance categories. The four misnamed images are in other. The 3,281 fresh GPU observations and 722 verified cache observations each have an original address, actual raster hash, native predictions, normalized polygons, detections, line order and scores. Reuse required the original bytes, pipeline, page count, original index, native data and a freshly reproduced matching raster. The two driver versions are preserved with separate fingerprints. The second handles single-frame image loaders without relying on a universal frame-count attribute.

All 4,003 observations passed the verification run with no missing, duplicate or unexpected addresses. There are 428,739 line entries, 424,007 nonblank. Twelve pages returned no nonblank OCR. Eleven were visually empty or unreadable and one remained unresolved. There were 3,753 unique raster PNG hashes. All 54 repeated-raster groups, comprising 304 pages, produced identical normalized results including text, order, polygons and scores. Nine groups with 51 pages compare fresh and cached observations. This measures consistency. OCR accuracy against an independent transcription remains unmeasured.

## How sources were screened

[Blinded review](../scripts/r37_rebuild/screen.py) covered every distinct review image in each pool in digest order. Reviewers received numbered tiles without the old disposition or teacher output. Each image had two separate AI readers. Within a pool, repeated pixels reuse the same judgment. Across the two pools seven shared images were all classified as legal text by both pairs. This gives 2,413 plus 1,347 review units and 3,753 distinct images across pools. Initial agreement was 2,355/2,413 locally and 1,309/1,347 upstream. The equivalent 3,664/3,760 pooled agreement is descriptive, with duplicates and correlated readers.

[The larger-image challenge](../scripts/r37_rebuild/challenge.py) used a reader who had not seen that tile in the initial pair. It included all 96 disagreements, five double-uncertain images, all 16 double-unreadable images and 20 agreements each for faces, riders, terms, other and blank/test. The 217 readings included a useful warning. Of the 100 agreement checks, 94 retained the same code. One face and three supposed riders had test concerns. One other was a possible rider and another was uncertain. These are disagreements, not certified ground truth. The [additional cover pass](../scripts/r37_rebuild/faces.py) then independently examined all 530 distinct historical maritime covers that both readers judged populated, using larger tiles. Of these, 522 appeared suitable for further review, seven were uncertain and one looked partly masked. This narrower scope does not include every image, dummy or later sheet. Extra concerns are preserved in two separately addressed private review records.

The [intake compiler](../scripts/r37_rebuild/triage.py) requires a consistent visual role, retains disagreement explicitly and preserves every suffix. A face after another page and repeated faces raise assembly concerns. No automatic transfer of the first face's facts to a later rider occurs. Across all 4,003 expansion page occurrences there were 1,142 provisional faces, 1,016 possible riders, 210 terms pages, 1,323 other pages, 185 possible blank or test pages, 18 empty or unreadable and 109 unresolved. Of 857 sources with at least one provisional face, 136 had more than one, and seven had a later face without a first-page face. These are distinct from the exclusive source queues below.

### Identity and authenticity evidence

[Retrieval features](../scripts/r37_rebuild/signals.py) compare original physical page pixels, case-folded alphanumeric text from PDF and OCR, and literal OCR fragments. The 100-character minimum on exact text follows the earlier diagnostic. Six-character digit-bearing runs preserve shorter identifying fragments for exact set comparisons. Eight characters with at least four digits provide a narrower comparison screen for lengthy numbers and mixed codes. These are exploratory retrieval settings and can match invoice numbers, phones, contact details, addresses and static clauses. There is no field extraction, owner inference or semantic acceptance from matching strings.

All 5,201 existing or protected original pages have physical identities, and 4,314 historical OCR observations cover every reference front. The 887 pages without historical OCR still participate in image and embedded-text comparison. A rescan or a changed shipment version can escape these comparisons. A shared reverse or recurring form may be legitimately common. The evidence graph retains the type of link and original page addresses. It does not merge an entire component through terms, a single numeric span or common form geometry.

**A previously hidden repetition.** Among the larger-image checks, a populated face linked to a continuation containing an explicit sandbox test indicator. Inspection of the repeated covers showed watermark changes. A full matching set of eight digit-bearing OCR fragments tied together 103 sources across eight distinct cover renderings. Ninety were expansion files, 50 in cover quarantine and 40 previously filtered. Thirteen were already in historical training. The exact word sandbox was present in readings from 16 of the 103. The review flag propagates one hop over matching cover pixels, OCR or the full span set. It never propagates via a template or single fragment. None of the 90 entered the first refinement queue. The original 13 remain in the comparison archive and are flagged in `baseline_review.jsonl`. This is compelling evidence against treating those files as independent authentic shipments. The method does not prove that every repeated file is fraudulent or that every rear page is useless.

### Exclusive source dispositions

| Queue | Local | Upstream | Total | Source pages |
|---|---:|---:|---:|---:|
| Retain for refinement | 162 | 69 | **231** | 428 |
| Compare identity | 97 | 31 | 128 | 260 |
| Resolve bundles | 123 | 6 | 129 | 938 |
| Known face, inspect remainder | 89 | 0 | 89 | 177 |
| Verify authenticity | 50 | 94 | 144 | 263 |
| Resolve image lineage | 0 | 87 | 87 | 87 |
| Verify observation | 11 | 14 | 25 | 62 |
| Resolve conflicting history | 7 | 17 | 24 | 68 |
| Resolve page type | 46 | 25 | 71 | 147 |
| Rider or missing face | 4 | 7 | 11 | 24 |
| Possible form only | 95 | 63 | 158 | 192 |
| Terms or attachment | 15 | 60 | 75 | 195 |
| Other document | 371 | 377 | 748 | 1,161 |
| Format hold | 1 | 3 | 4 | 1 |
| **Total** | **1,071** | **853** | **1,924** | **4,003** |

The disposition is the first applicable action. Additional overlapping concerns remain on the pages. For example, 89 is the number routed to a known face check after role review. The previous 96 counted local maritime covers with pixel matches to reference covers before type or conflict checks. In 87 of the 89, at least one later page did not repeat a reference raster. An audit log or differently stamped rear page can account for such a difference. Neither count is a count of useful new shipments.

Among 357 dummy-labelled files, 131 went to authenticity review, 152 to possible form-only use, 42 to page-type review, 28 to other and four to rider checks. The new reader can flag a discrepancy without relabelling a historical test file as real. The 748 other files are separated from the current synthesis workflow and remain recoverable for false-negative analysis.

## The retained queue and its limits

The 231 have a single agreed first-page face, a passing independent larger-image reading, no unresolved or unrelated page, no historical dummy or quarantine restriction, no observed test-language or recorded review concern, and no active first-pass identity alert on a face or rider. A shared terms page may remain as sequence evidence. Each of the 387 retained face and possible rider rasters is unique among those pages and absent from the reference images. The remaining 41 pages are terms. There are 87 single-page and 144 multipage sources. The shortest cover had 53 nonblank OCR lines, the median had 118 and the longest had 205. In 112 of the 231, the cover had fewer than 100 embedded alphanumerics. Requiring a rich text layer would have eliminated almost half of this queue.

The first group recovers 91 older filtered sources, 37 earlier template exclusions, 32 New297 template exclusions and two prior target-parsing failures. Upstream contributed 69. The 69 template exclusions and 69 upstream sources are different groups. Earlier conversion scenarios are superseded for source intake. They still do not estimate verified training yield.

**Why there is another comparison within the 231.** The first isolated-fragment screen looks for a span shared by exactly two different visual variants. A common span stops being isolated when more sources arrive. In a partial-versus-full replay, six sources changed from comparison to refinement and six in the reverse direction, even though the count stayed at 231. The review index therefore explicitly compares **all** frequencies across all available OCR, and tracks occurrences by source, original index and line. The final index partitions the 231 as follows.

| Review sequence | Files | Local | Upstream | Pages | Faces and possible riders |
|---|---:|---:|---:|---:|---:|
| No qualifying long span shared with another source | 88 | 57 | 31 | 151 | 137 |
| Common spans require contextual comparison | 143 | 105 | 38 | 277 | 250 |

All 231 had at least one qualifying span. The index has a separate path if a future comparison has none. Even the 88 can still share a shipment via an OCR error, alternate rendering, changed punctuation or an unobserved page. **Zero new training approvals.** The first group is available for source-level refinement. The second explicitly needs a comparison of the matching lines before counting independent examples. Historical controls remain reserved. No sampling or acceptance decision about gold status follows from these counts.

## Verification and replay

[The offline verifier](../scripts/r37_rebuild/verify.py) reread every copied original, checked all published hashes and queues, compared page membership against both manifests and the OCR index, checked symmetric comparison links, and independently rejected reuse of reference pixels for retained faces and riders. A second full compilation and index run reproduced the same immutable output files. SHA-256 of `intake/summary.json` is `659a199e8c4e8698d053833ff0a26b00d9d83a378921d903d42b9622fe91831d`. The 4,003-row OCR index digest is `5d6e8956ac9d19eec32cbe852c56851fc57b3d68d2dc848fcf7bf77d7eeeb76f`.

Run from the repository root in the project environment. The build is scoped to the audited snapshot. A different inventory needs an explicit new version. Human or AI readings are preserved inputs to replay. Commands below recheck the existing private material and do not initiate S3 retrieval or paid inference.

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/scripts"
B="$HOME/.local/share/venvs/documentparsing-synth/bin"
"$B/python" -m scripts.r37_rebuild.verify
"$B/python" -m scripts.r37_rebuild.baseline
"$B/python" -m scripts.r37_rebuild.upstream verify
environments/paddle-ocr/.venv/bin/python -m scripts.r37_rebuild.observe --cohort maritime dummy image other --verify-only
"$B/python" -m scripts.r37_rebuild.triage
"$B/python" -m scripts.index_r37_intake
"$B/python" -m pytest -q tests/test_r37_rebuild*.py tests/test_index_r37_intake.py
```

The acquisition order was local and baseline, upstream collect, both page indices and screen sheets, independent parser and production reference render, historical check, local Paddle observations then full verification, blind and larger review, comparison signals, intake and offline index. PDF processing uses processes and bounded worker counts. Eight workers encountered a WSL filesystem memory error on one secondary-parser experiment. Four completed and replayed all originals. The independent pypdf pass used a Python environment with cryptography installed for readable encrypted sources. Screen review is a stored judgment and cannot be reconstructed from code alone.

| Measured work | Wall time | Memory observation |
|---|---:|---|
| Local verification and copy | 18.85 s | 450,076 KiB peak RSS |
| Processed archive including reread | 46.87 s | 120,944 KiB |
| First S3 listing, primary reads, scaled reads | 84.36, 25.87, 4.03 s | Offline verifier peak 475,516 KiB |
| Secondary PDF check | 19.45 s | 93,532 KiB parent, largest child 297,004 KiB |
| Production reference render | 285.72 s | 477,612 KiB reported peak |
| First 1,977 OCR pages | 498.55 s | 2,805,136 KiB peak per process |
| Remaining 2,026 OCR pages | 779.49 s | 2,930,756 KiB peak per process |
| OCR verification | 71.00 s | 63,456 KiB reported peak |
| Source triage compilation and independent verification | 5.33 and 8.03 s | 191,272 and 145,408 KiB |
| Offline index creation | 12.45 s | 123,660 KiB |

Timings describe new steps on this machine. Concurrent work overlapped. Peak process RSS is neither an aggregate of concurrent workers nor GPU memory. The existing synthesis and training paths were unchanged. One measured optimization in historical replay removed a redundant RGB copy, reducing peak worker RSS from 930,112 to 633,856 KiB at 22.77 and 22.91 seconds respectively.

**Checks completed.** 109 targeted tests passed in 10.28 seconds. Ruff lint and formatting passed on 23 Python files. Tests include source corruption and alias conflicts, clipped identities, cache integrity, copy interruption, unsupported media, image frames, parser disagreements, split exclusion, missing readings, changed rasters, sandbox propagation, shared legal pages, repeated covers and all-frequency span comparisons. A Chromium smoke test opened the offline index, counted 231 document entries and 428 previews, decoded a preview, and confirmed every anchor uses a local file URL.

The next decision concerns how many of these originals yield independently verified observations for the page planner, both Flow stages, Clerk style and placement. It requires resolving boundaries and ownership and assessing the evidence for each target separately. Neither reader agreement nor repeated OCR consistency can establish that result.

