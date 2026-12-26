# What the current Clerk actually learned from

[Return to the data audit and rebuild specification](../r37-v62-training-data-audit-and-rebuild-2026-12-22.md) · 22 December 2026

> This chapter records the audit before the 11:25 corpus rewrite. Where V3 differs, use the [new training data comparison](v3.md). For the subsequent pilots see the [later measurements](pilot-alignment.md) and [processing requirements](model-data-contracts.md). Links to source files open the working tree, which can change after the recorded measurements.

The two learned components have different targets. The [training driver](../../scripts/train_block_clerk_flow.py#L353) fits one **style decision sequence per cover** and one **placement problem per page with at least one inferred Clerk block**. A separate [demand builder](../../src/document_ocr/synthesis/flow_v6/decoupled_block_schema.py#L550) decides which payloads get a block. Neither learned component can recover a missing payload at sampling time. This distinction matters for deciding which annotations are worth buying.

## Which run and which rows

The local process observed on December 22 used `--style-epochs 180 --block-epochs 600 --batch-size 64 --lr 6e-4`. Its Phase 2 summary appeared during the audit. The snapshot below uses `artifacts/flow-v62-decoupled-data/decoupled_{train,val}_pages.jsonl` and `artifacts/flow-v62-models/stage2-block-clerk-flow-v1/phase2_summary.json`, with SHA-256 prefixes `ae6e708be4914f60`, `87e186636e126826` and `522c6775891f12d6` respectively. These output paths are reusable. Bind future comparisons to the exact corpus and checkpoint hashes. In particular the earlier `flow-v62-decoupled-cert-120` material predated the 10:47 local corpus rebuild and subsequent training.

**Yes, silver is in the current training run. No, the current Clerk trainer does not discount it.** The [loader](../../scripts/train_block_clerk_flow.py#L69) discards the grade. Three training bills with no selected target also contribute. The single stored `r34v2_silver` category hides six different winning inputs. I reconstructed the lookup in [the compiler](../../scripts/compile_decoupled_block_corpus.py#L171), tracked the winning file per key and checked the recorded category on every row.

| Winning target input | Train bills | Train pages | Stage 2B active | Train blocks | Val bills | Val pages | Val active | Val blocks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| R34 real-train, tagged gold | 420 | 808 | 771 | 10,057 | 55 | 70 | 70 | 1,117 |
| Actual R34v2 silver | 338 | 843 | 759 | 8,148 | 18 | 46 | 34 | 367 |
| Pilot silver-mining-885 | 479 | 831 | 819 | 10,480 | 52 | 71 | 71 | 1,061 |
| Recovered relaxed V4 | 161 | 256 | 244 | 2,534 | 23 | 35 | 32 | 346 |
| Untapped R33 | 147 | 219 | 211 | 2,933 | 19 | 27 | 26 | 367 |
| V3 tail promoted | 7 | 11 | 10 | 123 | 1 | 2 | 2 | 18 |
| V4 tail promoted | 2 | 3 | 3 | 48 | 1 | 2 | 2 | 25 |
| None | 3 | 4 | 4 | 27 | 0 | 0 | 0 | 0 |
| **Total** | **1,557** | **2,975** | **2,821** | **34,350** | **169** | **253** | **237** | **3,301** |

Gold has priority by source document or PDF. The silver dictionary is populated from sorted tail recovery files, then untapped R33, pilot and finally the [R34v2 pass](../../scripts/run_r34v2_silver_labels_for_clerk_v2.py#L97). Later accepted entries overwrite earlier keys. The last file has 389 rows, 356 parsed targets and 265 overwrites. All 356 win, including 89 additions. The [new-document path](../../scripts/compile_clerk_v2_corpus.py#L160) reconstructs form context with reduced inputs. These 89 merit their own stratum for reprocessing.

Of 1,134 silver training bills, **796 use older targets**. Across those 796 I found zero non-null booking number, originals count or service mode entries in the selected targets. Among 338 actual R34v2 targets these counts were 93, 299 and 280. The optional parent-707 merge added **zero** fields on the current two splits. Its matches were the 420 and 55 gold bills, whose relevant values were already present. Preserve the difference between unavailable supervision and verified absence.

Historical context matters here. Reading the V6.1 Clerk GPT page files directly, training inventory grew from 26,439 slots on 2,831 pages to 56,214 on 2,975 in V2. Empty inventories fell from 792 to 186 pages and from 291 to three covers. All V2 pages had steps and form leaves. In V2, 92 training sequences reached 240 steps and five inventory indices across five pages had no pointer in any step. Val had 5,470 slots, 16 empty inventories, 15 sequences at 240 and no unreferenced indices. Compare [sequence construction](../../src/document_ocr/synthesis/flow_v6/clerk_gpt_v2_schema.py#L382) and [the former trainer](../../scripts/train_clerk_gpt_v2.py#L141). Reaching the cap alone does not establish truncation. Current training reuses data from this lineage and builds new block targets. It loads neither GPT sequence supervision nor GPT weights.

## How strongly each example contributes

* [Style planner](../../src/document_ocr/synthesis/flow_v6/clerk_style_planner.py#L359). A 1,176,599-parameter autoregressive Transformer gets a 79-dimensional context. It learns cargo layout, party ID style, vessel/voyage merging, issue place/date merging, on-board placement, freight placement, font family and number of remarks blocks. The shuffled cover loss averages teacher-forced cross-entropy over all eight decisions. It lacks per-decision applicability masks. Its own defaults set batch 64, learning rate 0.0015 and seed 6701. Best recorded Val NLL was 0.66381 at epoch 1 of 180. Validation is sparse after epoch 1, so that result does not locate the exact optimum.
* [Placement trainer](../../src/document_ocr/synthesis/flow_v6/block_clerk_flow_model.py#L804). A 4,314,868-parameter conditional Flow model learns placement, dimensions, typography, line count and alignment. The shuffled page batches include all 1,557 covers and 1,264 later pages. The 154 excluded pages are all later pages with zero blocks. The final five training examples in a batch of size up to 64 clear the minimum batch check. Seed 6801, learning rate 0.0006. Best recorded Val total 1.71532 at epoch 175, last recorded epoch 325. The [loss](../../src/document_ocr/synthesis/flow_v6/block_clerk_flow_model.py#L601) weights velocity dimensions differently, with additional reconstruction, overlap, frame and alignment terms. Active blocks and interaction counts matter to the reductions. A dense page and a long document have more influence on parts of this objective. The 24,266 silver blocks give an exposure count, not a measured fraction of gradient mass.
* I found no grade sampler, grade-weighted validation or grade-weighted loss in either path. For a gold-only release, qualify each supervised decision independently. A page with verified geometry but unresolved ownership can enter the applicable geometry task. Missing ownership needs adjudication or an explicit mask. Multiplying the whole page by a confidence number would preserve a false target.

## Reconstruction and alignment tests

I replayed the [page compiler](../../scripts/compile_decoupled_block_corpus.py#L265) on CPU against the saved guillotine trees, ordered OCR boxes, selected targets, ledger and font observations. For each page I resolved the first leaf containing each region center with the compiler tolerance, ran the [target grounder](../../src/document_ocr/synthesis/flow_v6/clerk_v2_target_grounder.py#L222), unioned unique ledger and target assignments and instrumented the [extractor](../../src/document_ocr/synthesis/flow_v6/decoupled_block_extractor.py#L384) in memory to retain contributing region indices. All 3,228 pages matched their serialized captions, macro blocks, Clerk styles, Clerk blocks and metadata exactly. This verifies reproduction of the labels. Independent correctness still needs testing.

**Gold identifier alignment.** For each populated identifier I checked normalized alphanumeric containment in any single OCR region within the bill, both on the R34 row's attached pages and on the raw pages actually used to compile. Train equipment matched **885/885 attached and 0/885 raw**. Bill numbers matched **412/418 attached and 3/418 raw**. Val equipment gave 68/68 and 0/68, bill numbers 53/54 and 0/54. Page counts also differed for 29 Train and seven Val gold bills. This is consistent with the historical anonymized view. The same raw test on Train silver gave 2,010/2,079 equipment IDs and 1,073/1,123 bill numbers. Single-region containment can miss split text and can match incidental strings. These are compatibility tests. Ledger assignments still exist for all 420 gold training bills. The fix is to use the exact corresponding source view or a verified reversible span mapping before any cross-view grounding. Never promote raw-page geometry or ownership on the strength of the historical grade.

**Page identity.** [V6.1](../../src/document_ocr/synthesis/flow_v6/corpus_compiler_v61.py#L1527) excludes quarantined pages and compacts page indices. The downstream reader takes a prefix of raw pages. All 2,831 Train and 253 Val page box arrays with ledger files matched that original prefix. Among 2,940 and 266 original pages respectively, the prefix includes **10 quarantined Train indices and two Val indices**, nine and one with active Clerk blocks. Comparing compact position to the ordered nonquarantined indices gives 11 shifted Train and two shifted Val pairings. All 13 disagree on guillotine versus OCR region count. The [full page reconstruction](splits.md) additionally handles two sparse interior omissions, bringing the totals to 13 Train plus two Val. Using the intended nonquarantined page's nonblank region count resolves all 13 in this comparison. Two other Train bills have a length discrepancy and need separate reconciliation. Equal counts cannot prove identity. Preserve original physical page IDs through all compaction, include exact OCR and raster digests, and assert both eligibility and identity at each join.

**Lineage through the block collapse.** The denominator is a unique document, original page and OCR region position. A retained position contributes to at least one final block's geometry. This is a more informative denominator than the number of labels the compiler says it found.

| Compilation stage | Train | Val |
|---|---:|---:|
| Input regions | 296,734 | 28,155 |
| Ledger-linked positions | 28,754 | 2,737 |
| Grounder-linked positions, including its detectors | 48,840 | 4,779 |
| Linked by both | 17,393 | 1,707 |
| Both link, sets of atom type and instance differ | 4,781 | 419 |
| Classified Clerk | 82,220 | 8,090 |
| Contribute to final Clerk geometry | 71,796 | 7,119 |
| Linked, yet missing from final Clerk geometry | 7,708 | 742 |
| Retained without a link from either input | 19,303 | 2,052 |
| Retained under multiple Clerk roles | 4,111 | 437 |
| Pages with at least one such shared position | 1,568 | 160 |
| Classified blank form | 214,514 | 20,065 |
| Contribute to final caption or static block geometry | 135,817 | 12,834 |

The compiler takes a union. An extra link could be valid, conflicting, or an artifact of a merged OCR region. The [primary cluster and role selection](../../src/document_ocr/synthesis/flow_v6/decoupled_block_extractor.py#L784) collapses instances and drops some repeated or remote evidence. For example, 894/2,284 goods description blocks, 708/1,050 marks blocks and 199/910 delivery agent blocks rely entirely on positions without an atom link. Of 1,263 on-board stamp blocks, 505 use exactly the same contributor set as another block on their page. These are review strata. Counting every shared region as two physical blocks can pit reconstruction against the non-overlap objective. Preserve a physical fragment once, link all supported roles and spans to it and record why any extra fragments do or do not need a distinct placement. Similarly, retained static geometry is a compressed view. Some omitted static lines may be intentionally redundant.

## Stage 2A learns several decisions from the consequences of those decisions

The [two demand helpers](../../src/document_ocr/synthesis/flow_v6/clerk_style_planner.py#L180) use different definitions. The training helper reads inferred blocks after placement. For a paired check I reconstructed the same bill's assigned target, held its form fixed and passed that target through the authoring helper. Actual riders were determined by the later-page archetypes used in [certification](../../scripts/certify_decoupled_block_flow.py#L172). The inputs include historical schemas, so this measures portability of the current data and code. It cannot certify what the shipment really contained.

| Condition that differed | Train, 1,554 covers with targets | Val, 169 covers | Reason to investigate |
|---|---:|---:|---|
| Equipment count feature | 1,237 | 122 | Number of OCR fragments in cover manifest versus number of equipment records on the bill |
| Equipment presence | 56 | 4 | Training also treats any multipage bill as equipment-positive |
| Rider presence | 84 | 10 | Training treats any later page as a rider |
| Party IDs | 1,554 | 169 | Training gives 1 for a corner block, 0.5 otherwise. Authoring gives binary presence on shipper or consignee. Older targets lack this field |
| Freight | 1,211 | 135 | Training reads a terms block. Authoring tests `freightPaymentTerms` while the data uses `paymentArrangement` |
| Vessel / voyage, individually | 38 / 62 | 6 / 18 | Merged roles can assert both |
| Issue place / date, individually | 68 / 41 | 12 / 10 | Presence in assigned target versus detected blocks |
| Shipped on board | 28 | 7 | As above |

Even excluding both ID and freight flags, 1,370/1,554 Train and 147/169 Val cover vectors differ. Restricting to single-page bills with assigned equipment still gives 394/453 and 68/84 mismatches on the count feature. A check on actual synthetic R35 targets in `flow-v62-decoupled-cert-120-v2/batch_manifest.json` found 109/120 with payment arrangements and **zero** with a positive authoring freight flag. The party flag was true for 112, with another three carrying notify identifiers alone. That manifest checks feature semantics independently of which checkpoint placed the text.

The [style label rules](../../src/document_ocr/synthesis/flow_v6/decoupled_block_extractor.py#L789) also assign classes when the underlying choice was unobserved. Among 1,557 training covers, both vessel and voyage groups existed for 1,447, both issue groups for 1,251 and paired name/ID evidence triggering a corner or inline vote for only 776. The remaining 781 get the inline class without such a vote. On-board and freight blocks existed on 1,187 and 1,213 covers. Their absent cases still teach a placement zone. Clerk font class comes from case and OCR geometry heuristics. The compiler found at least one font mapping for 611 training bills. That availability does not turn the inferred font family into a measured one. Of 122 covers with a target and the deferred cargo class, nine had no actual rider and 42 had no assigned equipment. These sets may overlap.

**Does the model use these signals?** I loaded the selected style checkpoint (SHA-256 prefix `6d46ec48ef096600`) in evaluation mode on CPU, held preceding style labels fixed as the trainer does, and reproduced its mean Val cross-entropy over eight heads. Lower is better. I permuted rows within the 169 Val examples 50 times using PyTorch seed 20261222. For each permutation I separately replaced only the first 69 inputs, only the ten demand inputs or all inputs. This is a sensitivity test on development data, with artificial combinations. The ranges are extrema across permutations.

| Style input or control | Val loss | Range if repeated |
|---|---:|---:|
| Original training-style input | 0.66381 | |
| Same form, authoring demand computed from historical targets | 0.67395 | |
| Same form, change only freight to authoring definition | 0.67164 | |
| Same form, change only equipment count | 0.66471 | |
| Permute demand | 0.67444 | 0.67100–0.67773 |
| Permute form and page context | 0.67422 | 0.66608–0.68470 |
| Permute complete context | 0.68956 | 0.67761–0.70144 |
| Independent Train frequencies per head, add 0.5 to each class count | 0.68972 | |

There is useful context dependence on these labels. Its benefit is concentrated. Relative to the frequency baseline, per-head loss improves by 0.17469 on inferred font family, 0.06754 on vessel/voyage merging and only 0.00737 on cargo layout. Four heads score worse than their marginal baselines. Changing the count alone has little direct effect on this checkpoint despite the large feature discrepancy. The freight mismatch is a stronger immediate sensitivity in this test. Retraining on verified, applicable choices is needed to evaluate either correction. Changing just the inference helper would feed a different convention to an already trained model.

## Stage 2B cannot represent many of its own training boxes exactly

The [home-relative transform](../../src/document_ocr/synthesis/flow_v6/decoupled_block_schema.py#L460) clips the top-left offset to between −0.5 and 1.5 home spans and width and height to two spans, after minimum home sizes. The [training inverse](../../src/document_ocr/synthesis/flow_v6/block_clerk_flow_model.py#L520) also enforces 0.012 and 0.006 minimum width and height. The scalar inverse uses 0.015 and 0.008, then [sampling](../../src/document_ocr/synthesis/flow_v6/block_clerk_flow_model.py#L731) constrains frame, position and minimum width again. The reconstruction loss builds its reference from the already encoded target.

I passed every active page through the real collator and decoded its **exact target tensor** with the training loss inverse. Separately I applied the scalar encoder, inverse and the sampler's final frame and size rules to each reference box, without adding any model noise. I measured the largest absolute difference across left, top, width and height, each normalized by its page dimension. The thresholds describe scale, not acceptance policy.

| Round trip | Over 0.01 | Over 0.05 | Over 0.20 |
|---|---:|---:|---:|
| Train loss target, 34,350 blocks | 8,332 | 6,501 | 3,199 |
| Train with sampling rules | 9,892 | 6,501 | 3,199 |
| Val loss target, 3,301 blocks | 784 | 590 | 253 |
| Val with sampling rules | 871 | 590 | 253 |

The 0.01 loss-target differences affect 2,025/2,821 active training pages and 200/237 active Val pages. The origin alone moves that much on 7,935 training blocks. Examples include 592/695 carrier blocks, 431/600 originals blocks and 441/781 issue dates, versus 14/1,776 manifest blocks and 7/1,615 shipper blocks for the four-coordinate test. The training maxima for context, obstacles and Clerk blocks were 40, 28 and 27 against caps of 68, 64 and 36, so token list truncation does not explain this result.

Even the [existing cover overlap diagnostic](../../scripts/train_block_clerk_flow.py#L169) changes with this conversion. On 169 Val covers the mean share touching another Clerk block falls from 34.16% to 31.39%, while the share touching a static obstacle rises from 13.24% to 15.94% when swapping only geometry to the loss targets. The diagnostic uses intersection over smaller area above 0.15. Some reference overlaps already reflect shared evidence. These results establish a representation loss before learning. They do not establish which reference boxes are valid, whether the home is correct or how many F1 points are involved.

The release test should round-trip every verified box through actual train and sample transforms, preserve unclipped evidence, distinguish bad ownership from a legitimate placement outside a nominal cell, and derive any tolerance from coordinate precision. A verified out-of-cell mention needs the correct relation and a representable coordinate, for example page coordinates with the home carried as separate context. If generation later needs a physical correction, measure that correction explicitly against the finite-size text and obstacles.

## Page and evaluation contracts

The controller in [the complete generation path](../../scripts/certify_decoupled_block_flow.py#L188) reuses the cover style on every page. The compiler infers a new eight-field style per page. **1,249 of 1,264 active later training pages** differ from their cover in at least one field. Defaults on inapplicable decisions contribute. The [later-page authoring branch](../../src/document_ocr/synthesis/flow_v6/decoupled_block_schema.py#L607) can request bill number, carrier and manifest only. Of 4,928 later-page training blocks, **3,480** have other roles, spread over 1,139 active pages. These include 3,001/4,139 blocks on table riders and 382/634 on inline riders. Some are likely misclassified. Audit which are real continuations, repetitions, page furniture, legal terms and spurious assignments before expanding authoring roles. Keep bill-wide conventions separate from page decisions, track cross-page instances and require that valid decision combinations can be requested by the same builder used at synthesis.

The current [Gate A](../../scripts/train_block_clerk_flow.py#L230) uses 169 Val covers and pseudo-regions. A1 retains the real form, style and demands. A2 resamples geometry and furniture on the given topology and resamples style, yet passes through original Val block requests including their original home boxes. The marginal audit and A2 omit the rider flags, causing [the sampler](../../src/document_ocr/synthesis/flow_v6/clerk_style_planner.py#L310) to exclude deferred layout by default. The stored style comparison has 15 deferred references and zero generated. The report writes `slot_completeness_pct` as a literal 100. At A2 guidance 1.15 the snapshot reports 0.9234 AUC versus pseudo-expanded Val, 1.0000 geometry AUC versus real 149, 41.64% Clerk overlap and 37.35% obstacle overlap. Use this as a conditional geometry diagnostic. The real comparison also includes the difference between pseudo-regions and actual OCR. It cannot establish full-document coverage.

For the next dataset, require paired tests on the same verified bill through observed and reconstructed demands, then through sampled forms with homes recomputed. Record which decisions were applicable, every requested instance, every realized fragment, OCR survival and correct final attribution. Compare on original form, resampled geometry, and entirely generated form with content and seed held fixed where possible. Include later pages and zero-block pages in the denominators that measure omissions. No existing conditional geometry score can replace that evidence.
