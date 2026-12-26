# Split integrity, duplicate recovery and page identity

[Return to the data audit and rebuild specification](../r37-v62-training-data-audit-and-rebuild-2026-12-22.md) · 22 December 2026

> This chapter records the audit before the 11:25 corpus rewrite. Where V3 differs, use the [new training data comparison](v3.md). For the subsequent pilots see the [later measurements](pilot-alignment.md) and [processing requirements](model-data-contracts.md). Links to source files open the working tree, which can change after the recorded measurements.

**Observed on 22 December 2026.** The current generators share two substantial data risks. Protection against the same physical sample is conflated with similarity to a carrier's form, and an interior page removal can attach valid layout supervision to the wrong OCR. The first causes both overly broad exclusion and missed near-copies. The second occurs in the actual released research files. Neither observation estimates downstream extractor F1.

## Which old controls still bind

The [Flow split builder](../../src/document_ocr/synthesis/flow_v6/corpus_compiler.py#L143) reads the old component ledger and private assignment. It withholds calibration, diagnostic and reserved documents (164). It then withholds the closure of protected equipment and raster links through equipment and identical face-raster edges (13). It deliberately permits form-family exposure. Of 1,870 sources, 1,693 are split candidates. The prior 914-document protected cohort supplies **901 candidates** again. The old 547-document Train partition is not the population of any current whole-system comparison.

The split assigns 1,524 train and 169 validation documents to disjoint proxy groups with a 10% target, seed 4206, whole groups and automatic training allocation above 25 documents per group. The [v6.1 compiler](../../src/document_ocr/synthesis/flow_v6/corpus_compiler_v61.py#L1463) drops 56 training documents at the cover check. The add-on compiler assigns a [new per-PDF group](../../scripts/compile_clerk_v2_corpus.py#L319) to each accepted new source. [Decoupled compilation](../../scripts/compile_decoupled_block_corpus.py#L233) appends these to train. It does not recompute the groups across old and new sources.

| Prior cohort | V6.2 train bills | Train pages | V6.2 validation bills | Validation pages |
|---|---:|---:|---:|---:|
| Protected | 835 | 1,835 | 12 | 13 |
| Regression | 132 | 253 | 18 | 35 |
| Repeated | 80 | 88 | 13 | 20 |
| Original train | 421 | 655 | 126 | 185 |
| New297 | 89 | 144 | 0 | 0 |
| Total | 1,557 | 2,975 | 169 | 253 |

The v6.1 base train contains 418 proxy groups, with 454, 137 and 62 documents in its three largest. Validation has 125 groups and at most ten bills per group. This comparison understates the prevalence of very large groups by construction. The final train and validation files have zero common PDF IDs and zero intersecting declared group IDs. Neither the original nor staged PDF IDs of the base sets nor any New297 candidate PDF ID matched the 351 protected PDF keys.

These checks do **not** make validation independent at every level.

* Of 1,468 base training documents, 605 have a direct protected face or face-plus-headings reason. The remaining protected-component members can be connected transitively. Prior disposition is a provenance fact, not a judgment that the shipment is shared.
* Four validation documents from the old repeated cohort share two groups with three withheld sources (two calibration, one reserved). The stored direct edges across this boundary were four face-plus-headings links. No such group intersection with the 164 was found on the 1,468 base train side. Keeping a document ID out did not always keep its family out of model selection.
* The prior graph records exposure to R34 through real, template, donor or distractor roles for 454 base training and 58 validation bills. Direct joins to R34 real training rows found 420 and 55 respectively. These 55 can still be generator development cases, but cannot certify novelty to that extractor or teacher. This also does not establish that the current teacher generated those 55 labels.
* The 169 generator validation bills are used in checkpoint selection by [DiT](../../src/document_ocr/synthesis/flow_v6/flow_dit_v61.py#L1149), [blank form](../../src/document_ocr/synthesis/flow_v6/blank_form_flow_model.py#L879), [style](../../src/document_ocr/synthesis/flow_v6/clerk_style_planner.py#L415) and [block clerk](../../src/document_ocr/synthesis/flow_v6/block_clerk_flow_model.py#L911). The [block-clerk comparison](../../scripts/train_block_clerk_flow.py#L232) also reads the real 149 as a development reference. Its Flow arm begins from validation skeletons and observed block demand. Neither that result nor low document ID overlap is an untouched test of an unconstrained generator.

## Confirmed page drift after quarantine

[The upstream compiler](../../src/document_ocr/synthesis/flow_v6/corpus_compiler_v61.py#L1527) skips quarantined pages. It drops continuations with fewer than three nonblank regions and [renumbers the survivors](../../src/document_ocr/synthesis/flow_v6/corpus_compiler_v61.py#L1574). The [new-document tree path](../../scripts/compile_clerk_v2_corpus.py#L289) also compacts survivors. The [decoupled reader](../../scripts/compile_decoupled_block_corpus.py#L43) takes the first *k* raw OCR files for a *k*-page tree, then [joins by compact position](../../scripts/compile_decoupled_block_corpus.py#L263). For the sequence of source pages [0, 2], it takes [0, 1]. In one measured case this paired a 34-region skeleton with 497 OCR lines.

| Actual decoupled output | Train | Validation |
|---|---:|---:|
| Wrong page associations / all pages | 13/2,975 | 2/253 |
| Distinct affected bills | 12 | 2 |
| Previously quarantined pages read back in | 10 | 2 |
| OCR regions attached vs regions intended | 4,742 vs 608 | 512 vs 88 |
| Lines classified as blank-form material on affected pages / all such lines | 4,485/214,514 (2.09%) | 510/20,065 (2.54%) |
| Affected pages retained by the positive-block clerk filter | 10/2,821 | 1/237 |
| Affected first pages | 0 | 0 |

**Confirmation method.** Reconstruct the surviving original positions by removing the ledger's quarantine indices and dropping continuations below three nonblank native regions. For the added documents start from the retained active page count. Compare this list with the compact positions, raw OCR by native order, `guillotine_page.n_regions_total` and `meta.n_ocr_regions` in every saved decoupled record. All 15 discrepancies had the intended count on the tree, the wrong count on the attached raw OCR, and different normalized OCR text. There were no additional region-count discrepancies. Ten train bills had gaps from quarantine including one with two shifted rows. Two more had blank interior pages. Both validation failures were quarantine gaps. One affected train record had `gold_real` provenance. The finding is independent of teacher quality. It affects the blank-form and clerk page banks in different proportions. The [style planner](../../scripts/train_block_clerk_flow.py#L375) fits first pages only. This check does not prove that equal-count pairs always refer to the same content.

**Recoverable material.** The 56 eligible but uncompiled documents had 112 selected pages. All 56 lost page zero to duplicate quarantine. Those covers span six distinct raster groups of 25, 12, 8, 5, 4 and 2 members. The original ledger check covered the base compilation. The [expanded comparison using original PDF pages](post-pilot-processing-and-yield.md#from-the-inventory-to-a-review-queue) found 50 of these covers matching eight of the 89 later additions at 200 dpi. Recheck all six groups across cohorts. Fifty-four files retain one unquarantined later page each. Each such page is unique by raster across the 1,870 and has at least three nonblank OCR lines. These are review candidates, not 54 new independent B/Ls. A common text cluster below accounts for 50 of the excluded files. The old gate erased both the repeated content and the opportunity to distinguish their attachments.

**Required representation.** Preserve original document hash, staged hash, original and staged page indices, native raster and OCR digests, source-to-compact mapping, page role and observed gaps. Join labels, style, fonts, cells, caption, structure and clerk supervision by the same immutable source page. A changed order, missing page, ambiguous join, conflicting digest or unexpectedly short cache belongs in an explicit unresolved state. Keep valid unaffected pages eligible for scoped training. A selected last page does not certify an end of shipment. Repeated pages need separate role and copy decisions, with one canonical representative or shared-page link where warranted. Neither hidden gaps nor duplicated content can train a false continuation or stop.

## Counterfactual replay of the New297 policy

The [protected-signature loader](../../scripts/ocr_and_firewall_new297.py#L122) uses the prior source ledger. There are 469 panel memberships across pilot, Gate 2, Val and both Ext slices, representing 351 distinct protected PDF IDs. All 351 supplied a cover image and 350 had a nonempty heading signature. The loader actually emits 411 entries. Sixty extra Val entries use document IDs where the prior cache used PDF IDs. They repeat the same heading signatures without a second image. Resolving both forms against the source map shows no extra protected coverage and no missing protected PDF. The 89 final additions and 169 validation bills also had disjoint IDs.

I reconstructed the [exact filter](../../scripts/ocr_and_firewall_new297.py#L294) using the saved candidate thumbnails, protected rasters and native OCR. The visual score V is cosine on normalized 32×32 inverted grayscale. The OCR score O is Python `SequenceMatcher` on the joined **characters** of up to 40 heading matches, in candidate-to-control order. The rule vetoes V ≥ .965, or V ≥ .90 and O ≥ .72 and (V + O)/2 ≥ .84, or O ≥ .90 independently. Empty heading evidence scores zero. The first two tests are called “visual branches” below. The earlier [V4 filter](../../scripts/post_ocr_filter_and_firewall_v4.py#L288) uses a different representation, weights and nearest visual neighbor. It is not the same test.

Counterfactual results below count a source once if any comparator trips the rule. For base train and old panels I used the archived full cover raster resized to 32×32. New297 used its saved intermediate thumbnails. Reconstructing the 351 archived protected visual and heading signatures matched the loader's versions. Differences in raster preparation between cohorts remain a limitation.

| Candidate population × reference | Pairs tested | Sources flagged by full rule | Sources flagged by visual branches alone |
|---|---:|---:|---:|
| 251 new after 40 non-B/L and six low-line exclusions × 351 protected | 88,101 | 152 | 138 |
| Same 251 × 149 real extractor panels | 37,399 | 122 | 117 |
| 1,468 existing base train × 351 protected | 515,268 | 647 | 497 |
| Same 1,468 × 149 real extractor panels | 218,732 | 551 | 420 |
| Same 1,468 × 169 generator validation | 248,092 | 159 | 0 |
| 89 accepted additions × 169 generator validation | 15,041 | 3 | 1 |
| 89 accepted additions × 164 old held-out | 14,596 | 11 | 4 |

For the 251 the full rule reproduced every one of the recorded 152 template exclusions and 99 keeps. The two comparisons involving 89 additions flag 12 distinct new documents in total, allowing overlap. They include six with heading or visual similarity to old reserved documents, three with visual support. This tests matching operational criteria, not disclosure of a particular protected shipment.

**Sensitivity.** Moving only the independent OCR threshold through .80, .85, .90, .95, 1.00 and disabled gives 161, 157, 152, 145, 140 and 138 exclusions on the 251. Against the 169 generator validation documents the same variation flags 304, 237, 159, 62, nine and zero base train bills. Fourteen of 152 were removed by heading text alone. Their median best visual match over all protected forms was .837. The base and expansion routes are not applying a uniform definition of similarity. Many real B/Ls repeat standard headings. Raising or lowering this single cutoff would not resolve the different meanings of similarity.

## Distinguishing a shipment from a form

I compared archived raw OCR on all cached pages of the two original pools with the new cache. This is a conservative overlap screen that can see pages later omitted. Actual prefix membership was checked separately. No inferred role was fed back into a label or used as a claim about a real entity.

* **Exact text.** Uppercase ASCII letters and digits only, whole-page comparisons requiring at least 200 characters. Four raw page matches crossed the final train/validation boundary, zero survived on both sides in the compiled OCR prefixes. No such compiled match appeared from training to the 149 or to the whole 351. Within 1,557 training examples, 14 covers fell into four identical normalized cover groups. No entire retained text sequence of this minimum size repeated. Exact full-document deduplication alone misses repeated covers.
* **Equipment collision screen.** Search the normalized page for a standard four-letter and seven-digit candidate, with U, J or Z as category and a valid [ISO check digit](../../src/document_ocr/label_schemas/mpci_bill_of_lading.py#L64). This is only a duplicate-search key. Concatenation can create artifacts, OCR can lose matches, and physical units can be reused. No shared candidate crossed train vs validation or train vs real 149. Two base train bills shared one candidate each with the same other pilot control. Those warrant contextual review and do not establish that the shipments are the same.
* **Bill reference sanity check.** Of the 149 real target bill numbers, 143 had at least six normalized characters and all 143 appeared on their own cached pages. Two current training documents contained a six-digit substring from this probe. Neither had a standalone matching token or shared equipment. Short substring equality alone would overstate identity.
* **Strong text similarity.** Tokenize each cover into maximal uppercase ASCII alphanumeric runs, form distinct consecutive five-token tuples, and calculate set Jaccard. I used .75 and .90 as diagnostic thresholds, without estimating a decision threshold from these panels. At .75, six of the 152 vetoed sources matched a protected cover, five with shared equipment. At .90 five remained, all with shared equipment. Five had high similarity, a common equipment candidate **and** an exact long OCR page against the same Real149 counterparts. These remain protected across variants.
* **Scope of second-pass review.** Of the 152, six had any shared checksum candidate, six had any exact long page and six had any .75 cover match to the 351. Their union was eight. The other **144 are review candidates only** under this screen, not proof of false positives, freshness, suitability, or yield. They can still be same-family forms, duplicate other local bills, lack relevant pages, be test material or have damaged OCR. All eight stronger warnings already met a visual branch. The heading-only cases supply an explicit stress stratum.
* **Missed internal redundancy.** Eleven of the 89 additions have ≥.90 cover Jaccard to one of four existing train sources and share checksum candidates. Ten of them also match each other pairwise. The ten, three compiled older sources and 50 previously excluded older sources form a 63-source cluster with the same three equipment candidates. The ten new sources have .947–.983 cover similarity to their nearest old train counterpart. Their second pages differ. The current assigned silver bill number repeats but was not confirmed as a normalized literal on these covers. Its repetition is not independent confirmation. The eleventh addition has differing assigned bill numbers. This supports a copy, variant or dummy-material review of the entire cluster before inferring how many separate useful shipments exist. Some secondary material could still support fonts, filing conventions or distractor examples.

## Split contract and stress cases for the rebuild

1. **Catalog originals and versions before assigning any use.** Every original or staged hash, parent file, observed selection, near-copy, attachment, teacher exposure, pilot and held-out reference gets a typed relation with supporting evidence. Materialize the mapping between source document and PDF keys. Pin all active and inactive inputs. The [new OCR script](../../scripts/ocr_and_firewall_new297.py#L194) currently treats a thumbnail plus any page JSON as a cache hit. In the proposed replay, missing interior pages, wrong capture settings, mismatched digests or partial attempts must fail completeness before a sample is classified.
2. **Hold out by actual identity.** Union byte-identical copies, verified reproductions and adjudicated shipment versions, including scans and exports. Keep uncertain collisions quarantined pending review. Use multiple owner-specific and temporal cues for near-duplicates. Shared equipment alone can mean reuse. Repeated legal backs and common form furniture are evidence about page function and template relation. They cannot carry the whole shipment decision on their own.
3. **Maintain a second partition for form novelty.** Independently group carrier/form styles with pages and OCR, and record uncertain or transitive-only matches. An independently verified separate shipment on a known form can contribute to the known-family track. It cannot certify unfamiliar-form transfer. Access to geometry of protected forms is still exposure in the latter track. Compare the same task on novel shipments within families and wholly held-out families, counting documents, families, pages and sample frequency after all weighting. Report a separate development stratum for models, teachers, hyperparameters or renderers already influenced by those sources.
4. **Recompute against all cohorts before training.** Include old and new train, both validation collections, the 164, 351, prior reviews, frozen test memberships and incoming S3 candidates. One newly found bridge between groups can invalidate the existing assignments. Track exposure across all component fits and generated descendants. A source admitted only to font calibration still counts as exposure to that component. Existing fitted checkpoints retain historical exposure after file cleanup.
5. **Validate the partition with deliberate hard cases.** Include a copy with one changed cover token, same shipment with revised packing, same carrier with disjoint bookings, reused equipment at different dates, repeated stock legal sheets, a missing middle page, wrong source order and corrupt cache. Require every known identity control to stay out, every geometry/OCR pairing to have a resolvable source, and zero silent split exceptions. Review the eight stronger New297 flags, 14 heading-only rejections, 11 accepted near-neighbors, all six dropped cover groups and stratified samples of both other rejects and accepts. Measure false exclusions, missed identity links, retrieval recall before adjudication, group size skew and independent-family yield. Report uncertainty at shipment or family level. The counts above do not establish a safe automatic threshold.

## Local evidence and reproducibility

Read-only CPU audit on existing files. Source data stayed local. No OCR generation, model inference, training change or dataset modification was involved. Counts are keyed by staged PDF identity, with separate lookups for originals, real source document labels and compact pages. The [earlier reference investigation](../r37-structural-reconstruction-2026-12-20.md) describes the inherited group and page policy. The principal input pins below are SHA-256 values of whole local files, relative to `artifacts/`.

| File | SHA-256 |
|---|---|
| `r37-structure-20261220/sources.json` | `be65217845cf45b8ad56988ebbb2d648cea23e88787c5462a19fa1d4f093b804` |
| `r37-structure-20261220/ledger/groups.json` | `34144fa8e1fba49c5bf19b7a351bebec3c8e4e2f49304531df2f2b14db6eecda` |
| `r37-generator-data-20261220/dataset/private.json` | `1472bc64dc1b804e92615fe9d2b5dc981bd4789eb528b2521cfa5ee36f3faab0` |
| `flow-v61-guillotine-data/flow_v61_train_docs.jsonl` | `c4a45500153266125266507503990fd62f84ef5d278306d54896400c84037076` |
| `flow-v61-guillotine-data/flow_v61_val_docs.jsonl` | `bcad2f383323b8d438c48dbd46d7458d169a5f04d5b74d4ce843beec95939752` |
| `flow-v61-clerk-v2-data/new297_guillotine_train_docs.jsonl` | `a9572dc31720332db916912438b44a639abe6956be146ab217e6df9f9e8d2584` |
| `flow-v62-decoupled-data/decoupled_train_pages.jsonl` | `ae6e708be4914f6084181ec8c2cadd9012b23c61c7c8f9b43b9ecab2c120f24a` |
| `flow-v62-decoupled-data/decoupled_val_pages.jsonl` | `87e186636e126826bfb849c383d7feb2c957bf4df05d854e7e2abe8df776bf94` |
| `paddle-ocr/catalog-new296-clipped4-ppocr6-v1/firewall_audit.json` | `880ff9f23d45a018b49d5aaaf3385a294c9d201787cf779ed20ed2325cf740a7` |

The 351 control keys come from the union of **values** in `sources.json` → `protected_panels`. Within `paddle-ocr/` use `filtered-bl-swb-max5-1918-ppocr6-v1` and `untapped-bl-swb-v4-clipped5-ppocr6-v1` for original `lines.parquet` ordered by document, zero-based page and native line index, and `rasters/<pdf-key>/000001.png`. Use the New297 `pages` and `p0_thumbs` folders for that expansion. The real references are `data/curated/mpci-bl-r35-paddle-spatial-v1/validation-r35.jsonl` and `validation-ext-r35.jsonl`. All collision probes above use these sources only. Undetected copies outside this scope remain possible.
