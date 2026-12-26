# What actually supervises blank forms and Clerk in V6.2

[Return to the data audit and rebuild specification](../r37-v62-training-data-audit-and-rebuild-2026-12-22.md) · 22 December 2026

> This chapter records the audit before the 11:25 corpus rewrite. Where V3 differs, use the [new training data comparison](v3.md). For the subsequent pilots see the [later measurements](pilot-alignment.md) and [processing requirements](model-data-contracts.md). Links to source files open the working tree, which can change after the recorded measurements.

The strongest evidence of contamination is a repeatable wrong association in the **gold-tagged** data. Of 334 first pages tagged `gold_real` with a service-mode block, 100 use a currency heading as its sole source. Other defects concern physical occurrences duplicated across roles and different definitions of the same model input at training and generation. Refining shipment JSON alone would leave these mechanisms in place.

## Replay scope and trace

I replayed [the compiler](../../scripts/compile_decoupled_block_corpus.py#L224) in memory on its training membership, preserving the original order of 1,468 base documents and 89 additional documents. I limited target lookup maps to training identifiers, preserved supplemental fields, ran the same grounding, observation-ledger merge, fonts and [block extraction](../../src/document_ocr/synthesis/flow_v6/decoupled_block_extractor.py#L379), and compared every emitted object before writing. **2,975 of 2,975** matched the parsed objects in `artifacts/flow-v62-decoupled-data/decoupled_train_pages.jsonl` in order. This checks object equality, including metadata and geometry. No validation or test cohort was scored. This was an instrumented CPU analysis with no model training, no corpus rewrite and no inference API calls. The initial trace including the originals control below took 69.33 seconds wall time and 467,588 KiB peak RSS on a shared machine. That measures this probe only.

| Snapshot | SHA-256 |
|---|---|
| Training pages | `ae6e708be4914f6084181ec8c2cadd9012b23c61c7c8f9b43b9ecab2c120f24a` |
| `scripts/compile_decoupled_block_corpus.py` | `fd54a4c0062ed0d133557a3509e125ea2b5f74d8bf57dc7fc05ba1d80eb5202a` |
| `decoupled_block_extractor.py` | `3ccc18b21d164388cc3506e247e43a334a7d82c72c161dc5d32f392e45db5f55` |
| `clerk_v2_target_grounder.py` | `96068f337f49ca610eae2f14949255645955d884a76353eb81aecc59de21d1ac` |

To reproduce the attribution, record the page and native region index for each nonempty indexed OCR region at the increments of `n_blank_lns` and `n_clerk_lns`. Separately record the region indices in `cap_grp`, `mlns` and `uniq_lns` at the three calls to `_compute_block_geom`. Preserve the role and both the grounder and ledger atom sets separately. Assert region and block counts against metadata on every page. For the table, count a region once if it contributes to any final geometric block. The discarded columns count regions reaching no final geometry. The last column is a subset of discarded Clerk regions.

| Page group | Pages | Initially static | Initially Clerk | Kept caption | Kept static macro | Kept Clerk | Discarded static | Discarded Clerk | Discarded with atom |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| First | 1,557 | 113,325 | 71,020 | 24,463 | 41,001 | 62,090 | 47,861 | 8,930 | 7,145 |
| Later | 1,418 | 101,189 | 11,200 | 9,330 | 61,023 | 9,706 | 30,836 | 1,494 | 563 |
| All | 2,975 | 214,514 | 82,220 | 33,793 | 102,024 | 71,796 | 78,697 | 10,424 | 7,708 |

Only 207,613 of 296,734 source regions contribute directly to final block geometry. Of 60,201 regions tagged with a source atom, 7,708 disappear at this step. On first pages, 2,751 of 19,959 initially Clerk regions disappear for gold (2,349 with atoms) and 6,172 of 50,997 for silver (4,794 with atoms). Only 69,544 of all 296,734 regions have a nonempty font hash in the extractor trace. The rest need explicit provenance if used to supervise typography.

The initial counts include broad routing by atom presence, text and position. Subsequent caption selection, macro trimming and [primary spatial cluster selection](../../src/document_ocr/synthesis/flow_v6/decoupled_block_extractor.py#L937) reduce the available evidence. Earlier stages may still have used those regions. Many omissions could be legal text, noise, repeated mentions or incorrect candidate matches. These counts measure representation loss. They cannot establish missing shipment facts or field recall.

## Independent crop check of the partition

I sampled first pages of the base training set carrying either source tag. The additional 89 documents were excluded from this visual panel because their cache format did not provide the same registered coordinate-image path and hash contract in the initial check. They remain in the full replay. For each sampled crop I verified the stored coordinate raster's SHA-256 and exact frame dimensions against native OCR metadata. I drew the indexed region with up to 155 pixels of horizontal and 59 pixels of vertical context on each side.

Using Python `random.Random(20261222)`, group in training file order by label source and final destination. Iterate sorted source names then sorted keys `C` (Clerk), `L` (caption), `M` (macro), `U` (unused). Per stratum sample 20 eligible pages without replacement, then choose one eligible region uniformly in native order per selected page. Independently resample pages between strata. Shuffle all 160 crops with the same RNG. This produced 153 distinct first pages. Before revealing the destination or source tag, one AI reviewer classified each highlighted extent as apparently fixed form content, containing variable shipment or execution content including mixed regions, or uncertain. Repeated forms, partial context and reviewer uncertainty limit inference. The sample design deliberately balances destinations. It cannot provide a natural error rate, prove ownership of every variable region, or rank tiers.

| Source | Destination | Eligible pages | Reviewed | Fixed | Variable or mixed | Uncertain |
|---|---|---:|---:|---:|---:|---:|
| Gold | Caption | 420 | 20 | 17 | 3 | 0 |
| Gold | Static macro | 420 | 20 | 17 | 2 | 1 |
| Gold | Clerk | 420 | 20 | 1 | 17 | 2 |
| Gold | Unused | 420 | 20 | 11 | 7 | 2 |
| Silver | Caption | 1,041 | 20 | 17 | 1 | 2 |
| Silver | Static macro | 1,043 | 20 | 17 | 1 | 2 |
| Silver | Clerk | 1,045 | 20 | 5 | 12 | 3 |
| Silver | Unused | 1,045 | 20 | 12 | 7 | 1 |

Seven of 80 retained static regions contained apparent variable material, including an issue date, issue location and a combined bill caption and number. Six of 40 retained Clerk regions looked like pure form content, including a payment heading supporting goods description, a freight column heading supporting freight terms, a consignee heading supporting shipper, and printed receipt language supporting a forwarding agent. Fourteen of 40 unused regions contained apparent data, including contact details, gross weight, a tax identifier and a quantity. A mixed OCR extent requires subregion or text-span annotation. Assigning the entire extent to either side gives at least one layer the wrong physical extent.

## A systematic false positive for service mode

The [service-mode grounder](../../src/document_ocr/synthesis/flow_v6/clerk_v2_target_grounder.py#L310) accepts the first region on page zero containing **any substring** from its candidate list. A container-yard field contributes a bare two-letter abbreviation, `cy`. Those letters also end the English word for currency. A correctly labeled shipment can therefore put Clerk service-mode text at the coordinates of a fixed payment-table heading. This also takes the source region out of the blank-form pool.

I recovered the exact source of every emitted first-page `service_mode_block`. All 973 were single-region blocks with a matching grounder atom. None had that atom from the independent ledger. For each nonempty service object I recreated the exact pattern list for its load mode and four stage fields, selected cases whose only matching pattern was `cy` and counted those with no standalone alphabetic token `cy`. I then required whole-region equality to the English currency header after case folding and trimming as a narrower check.

| Source | Service blocks | With service object | Only embedded abbreviation | Entire region is currency header |
|---|---:|---:|---:|---:|
| Gold | 334 | 334 | 118 | 100 |
| Silver | 639 | 267 | 11 | 5 |
| Total | 973 | 601 | 129 | 105 |

The other 372 silver blocks follow the fallback branch for missing service data. The rates above reflect different paths through the code. A 20-page targeted visual check sampled without replacement from 124 base-set flagged pages in file order using a fresh `random.Random(20261222)`. Nineteen highlighted a currency heading, one a cargo line, and none a service entry. This check was targeted, with the failure hypothesis known. Only 12 of the 129 flagged pages have a later standalone alphabetic `cy` token on page zero. Choosing a later match mechanically cannot supply valid support for all these labels.

Require span-level service evidence, surrounding role context and an explicit unresolved or unprinted state. Include hard negatives from payment tables and cargo text, valid abbreviations separated by punctuation, mixed form/value regions and genuine multiple service mentions. Recheck the whole affected family, including cases with no service object. A literal blacklist of one heading would leave the underlying ambiguity.

## Wrong coordinate use for the number of originals

During [index construction](../../src/document_ocr/synthesis/flow_v6/clerk_v2_target_grounder.py#L242) `bx` holds a raw pixel box. The [originals loop](../../src/document_ocr/synthesis/flow_v6/clerk_v2_target_grounder.py#L292) unpacks the current normalized box into `_bx` but checks `bx[1] >= 0.65` outside the named leaf. This uses a previous box in different units. The stale test passed on all 622 covers with a supplied count.

For a diagnosis only, I substituted the current normalized coordinate for that single comparison in memory. Grounder hits went from 548 to 406. The selected location changed on **260 of 622** covers (101 of 323 gold and 159 of 299 silver). All 260 originally selected locations lay above the proposed cutoff and outside the named leaf. All reached the emitted originals block. The difference in source sets survived union with the ledger in all 260 cases. Of these, 142 lost the match and 118 moved to another region.

**The 260 changes cannot be counted as corrections.** I repeated the registered visual procedure on the 238 eligible base cases. Use a fresh RNG with the same seed, group by sorted source then replacement absent/present, sample ten cases per stratum from 58, 43, 72 and 65 eligible pages respectively. Include the current crop and, where available, the replacement. Shuffle all 60 before reviewing. All 20 disappearing matches had plausible visible count support, 17 in dedicated fields and three in sequence-of-total marks. Of 20 replacements, 17 moved from visible fields to legal statements of the count. Three moved from a logo to a count statement. The logo cases show the symptom while the others show why the obvious coordinate substitution could damage useful supervision.

Specify the intended physical occurrence for a dedicated count, a sequence mark and a legal statement separately. Stress-test invariance to adding a final page or unrelated last OCR region, and include positive controls for valid counts high on the page. Remeasure the same locations after adjudication. This failure needs both a correct coordinate contract and role-aware evidence.

## One printed occurrence can create contradictory geometry targets

Of the retained source regions, 4,111 occur in multiple Clerk blocks on 1,568 pages. Comparing unordered pairs of different Clerk roles on the same page, **1,799 pairs have exactly the same complete contributing region set**, spread over 951 pages (837 covers and 114 later pages). Common pairs include issue date and shipped-on-board stamp (414), delivery place and discharge port (378), receipt place and loading port (317), freight and issue locations (136), and container manifest and packages (86).

I passed the 2,821 pages with Clerk blocks through `_load_full_pages`, `collate_block_clerk_pages` and `_home_rel_to_page_xywh_tensor` on CPU. All 1,799 pairs had identical source x, y, width and height. Home-relative encoding and clipping can move the two targets differently. At exact reconstruction of those encoded targets **1,042 pairs on 710 pages still intersect under the [Clerk overlap loss](../../src/document_ocr/synthesis/flow_v6/block_clerk_flow_model.py#L618)** with its 0.003 vertical pad. Without padding, 1,031 pairs on 706 pages intersect. These are counts of positive pair terms for positive time factors. No estimate of gradient size, training impact or downstream F1 follows.

Two roles can legitimately point at one printed mention. They can also be erroneously attached to the same repeated value. Give each physical occurrence its own identity, attach one or more semantic links, and supervise placement once per occurrence. Preserve separate occurrence identities when equal values are printed twice. Where OCR merged adjacent printed spans, split their physical support or mark it unresolved. The overlap check should distinguish these cases explicitly.

## Does the Clerk receive the same kind of demand when authoring?

I held the page, compiled `ClerkStylePlan` and compiler-resolved shipment fixed on all **548 labeled single-page training bills** (136 gold and 412 silver). This controls for page allocation. Pass all dictionary entries in `containerInformation` to the same page and use [the authoring builder](../../scripts/certify_decoupled_block_flow.py#L205) with `DocSurfaceProfile.sample` followed by the same six-way date choice and `_fmt_date`. Use `random.Random(20261222 + i)` where `i` is the zero-based training page row. Repeat with `424 + i`. All 548 first-pass calls returned successfully. Compare by page and role using the five text channels after the [actual logs and clipping](../../src/document_ocr/synthesis/flow_v6/block_clerk_flow_model.py#L357), absolute tolerance 0.0001. First-page status is fixed.

The compiled records contain 10,004 roles, the authoring path requests 9,414, and 8,941 coincide by role and page. Only 20 of 548 pages have identical role sets. No shared home box differs above tolerance. **6,925 of 8,941** shared roles differ in at least one text channel, including 1,974 of 2,518 gold and 4,951 of 6,423 silver. The second seed gives 6,917 of 8,941. The first run changes total characters for 6,479, maximum word length for 4,457, estimated lines for 3,002, subitem count for 3,515 and digit fraction for 5,366. These overlap.

| Role | Paired | Median characters, compiled → authored | Median subitems | Median estimated lines |
|---|---:|---:|---:|---:|
| Container manifest | 449 | 58 → 21 | 3 → 1 | 1 → 3 |
| Goods description | 532 | 145 → 51 | 5 → 2 | 6 → 3 |
| Shipper | 547 | 118 → 89 | 5 → 2 | 3 → 2 |
| First cargo remarks | 401 | 32 → 62 | 1 → 3 | 1 → 3 |

This comparison includes legitimate changes in wording, legacy schema differences and partial observations. It measures exposure to different inputs. An additional controlled check isolates a specific incompatibility.

- [Compilation](../../src/document_ocr/synthesis/flow_v6/decoupled_block_extractor.py#L953) counts OCR regions in the chosen cluster as subitems. Its estimated line count uses the character-based ceiling with a floor of one.
- [Authoring](../../src/document_ocr/synthesis/flow_v6/decoupled_block_schema.py#L566) counts cleaned payload entries or a role-specific override. Its line floor is the number of cleaned entries. Both cap at 24 and use `max(16, int(max(0.08, home_width) * 112))` characters per line.
- Recalculating the compilation formula on the **identical authored text lengths and boxes** changes 1,574 of 9,414 line estimates, including 415 manifests. The other seed changes 1,575. This difference is attributable to the formula alone.

Define the demand channels once from the planned printable payload available before placement. Keep observed OCR segmentation as supervision for realization. For acceptance, compare both paths on the exact same payload and home, then separately measure natural variation under permitted alternate wording and actual OCR. Track missing and extra roles with reasons, including intentionally omitted facts, repeated mentions, schema gaps and unresolved observations. The first check can demand deterministic parity. The second should evaluate conditional distributions and physical feasibility.
