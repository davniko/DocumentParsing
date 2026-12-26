# R38 Flow V7 source processing and blind reader validation

23 December 2026 · Dataset stage · All outputs private and unapproved for training

## Decision at a glance

The local evidence pass is complete for all **4,508** primary pages. Blind semantic processing has reached the development checkpoint. **194 of 199** pages across 100 new bills produced structurally consistent proposals after targeted rereads. Eleven previously exposed diagnostic faces also produced proposals. At the bill level **95 of 100** new packets have proposals for every page.

**Hold automatic gold promotion and broad extraction with this reader.** The most consequential evidence is the overlap of three checks. Of the 194 new structurally valid pages, 101 have a repeated singleton role, a substantial overlap or an OCR polygon center outside its assigned box. All 194 would pass the old tolerant containment gate. The full audit also shows a severe mismatch between declared real fonts and available V7 family labels. The pair test changes 12 of 13 apparent cover readings on staged riders into continuation proposals. These findings point to separate problems in form representation, physical fitting and page context.

The [detailed results](#outcomes-of-the-new-reads) separate repeatable measurements, model judgments, unresolved failures, intervention costs and queues. Total billed usage was $1.5526. No generator, Clerk or extractor was trained.

## What this run is for

The question is whether a real, filled bill can supply defensible supervision for **where the preprinted form ends and entered shipment data begins**. A correct transcription alone cannot answer this. The work below preserves original evidence at its native address, measures the physical page, asks a reader to explain the form and what was entered, and tests the resulting claims against evidence that the reader did not see. An accepted API result, a page that parses, a page with no measured defect, a gold example and a trained generator are five different milestones.

I used the [R38 supervision contract](r38-flow-v7-supervision-contract-and-gap-proofs-2026-12-23.md) as the current specification. The companion Antigravity document was `57a01362-72e2-4a5c-9010-f553fe9b17a0/flow_v7_unified_io_and_supervision_contract.md`. Where earlier proposals differ, the repository contract wins. This means 50 semantic roles including carrier_receipt, 11 kinds, 52 region slots, and three separate seven-column tables with independent header and body divider labels. No corridor control. Unknowns stay unknown. The [system design](r38-extraction-renderer-clerk-and-flow-v7-spec-2026-12-23.md), [readiness audit](r37-v7-supervision-readiness-2026-12-23.md), [selection](r37-generator-source-selection-2026-12-22.md), original 24-page and six-page comparisons, 12-page gap probes, clerk dissection and ten-document prototype provide context. In particular, survival of 300/303 literal checks in a prototype does not establish correct ownership on previously unseen source documents.

The output directory is `data/corpora/r38-flow-v7-20261223/`. It is ignored by Git. It contains sensitive text, IDs, physical evidence and model responses. Do not copy it into a public report. Code is in [scripts/r38_supervision](../scripts/r38_supervision/). This release is additive. It does not modify the source selection, train a model, alter an existing trainer or make a caption bank available to synthesis.

## Population and permissions

The source is the verified R37 release at `data/corpora/r37-generator-rebuild-20261222/selection`. Its summary SHA-256 is `31f77439c70f51a4bb64358d4e05dead0031840626369ecf9e5b15b5398dd710`. Replaying the selection verifier on 4,178 originals took 29.36 s and 175,912 KiB peak RSS. An original file, a bill start, a local fragment, an artwork reference and a page occurrence are different units.

| Use | Training-side history | Historical validation | Expansion | Total |
|---|---:|---:|---:|---:|
| Whole bill starts | 1,435 | 133 | 534 | 2,102 |
| Primary observations belonging to bills | 2,764 | 214 | 1,065 | 4,043 |
| Local evidence pages only | 207 | 41 | 190 | 438 |
| Fixed-form evidence pages only | 7 | 0 | 20 | 27 |
| Unique primary observations | 2,978 | 255 | 1,275 | 4,508 |

The 2,395 document/reference records comprise 2,102 whole bill starts, 273 local units and 20 fixed units. The last category includes one start and 19 other references. In order there are 4,700 page occurrences. Of these 160 are repeats and 32 are reserved terms occurrences. Both kinds remain explicit in the sequence. Their artwork was never imported through a peer. A local page cannot establish an absent field or a full packet. Fixed references cannot establish shipment facts.

### Split checks before reading

`splits.py` and `splits_faces.py` preserve selection ownership and track shipment, conservative exposure and form-family grouping separately. The split tables include the ancestry of earlier supervision, form-screen pairs and the reasons a bill is eligible or held. Cross-page links follow the owner even where a physical rider is stored in a different file. A shared form is evidence of exposure risk. It does not prove shipment duplication.

| Whole bill disposition | Historical training | Historical validation | Expansion |
|---|---:|---:|---:|
| Development eligible | 514 | 0 | 52 |
| Boundary review | 921 | 0 | 437 |
| Sparse evidence review | 0 | 0 | 6 |
| Historical validation | 0 | 133 | 0 |
| New reader acceptance reserve | 0 | 0 | 20 |
| New transfer reserve | 0 | 0 | 19 |

The 1,358 boundary reviews include 1,128 direct control or validation form-screen links and 230 transitive flags. One conservative component has 1,638 files. Treating every connected component as one proven family would discard useful data and distort estimates. Of 534 expansion starts, 218 have one historical proxy, 170 several, 64 other neighbours and 82 no match. Absence of a detected match does not establish novelty. The 39 upstream reserves had no identical decoded page or identical normalized OCR page shared with another source in the check. Earlier source screening had already seen the files. Reserves apply to these new comparisons. They are not certified independent ground truth.

`development.py` fixes a 100-bill panel of complete sequences. Of 566 eligible starts, 52 were excluded by earlier benchmark exposure and 109 by a nonprimary occurrence, leaving 405. A deterministic draw prioritizes underrepresented page sequences and observed conditions within each stratum, one bill per isolation group. The strata are historical R34 gold, R34v2 silver, older R33 silver, recovered local sources in the expansion, and new upstream sources. Each contributes 20 bills. “Recovered local” here describes acquisition origin, not permission to promote a local fragment. The draw has 60 multipage bills, 100 covers, 71 staged riders and 28 staged terms pages. It is intentionally challenging. It cannot estimate production prevalence. No authorized excluded documents were introduced to fill the separate 20 adverse-control slots. Their shortfall is recorded. Eleven already exposed training faces form a separate diagnostic group. There is no overlap with the new 100 groups.

## What was measured on the entire selection

1. **Native evidence.** `store.py` and `native.py` preserve source SHA and original page index, logical document and index, selected image and page hashes, OCR version, detection index, raw Unicode, box, polygon, confidence and all blank slots. 457,002 observations include 455,335 nonblank and 1,667 blank lines. 166 primary pages have different physical and logical ordinals. Joining by logical index alone would be unsafe. Reassembly checks every primary and every ordered occurrence. Large observations are indexed by file, offset, length and digest. The original source and image paths remain dependencies of exact replay.

2. **Historical assertions.** `history.py` and `history_evidence.py` separate 1,484 selected historical files into 442 with historical gold, 1,040 with silver and two without a target. Of 2,334 historical gold identifier paths, 2,163 had location proposals. Six duplicate-valued seals were left ambiguous. The 171 without proposals include 144 missing edits, 22 ambiguous originals and five short targets. The 2,010 corroborated paths have an R30 span and a corresponding R27 same-path check, including 1,867 train and 143 validation. There are 2,481 occurrences, 2,485 spans on 2,177 lines and 673 pages. Four spans require nonmatching ordinals. `controls.py` checks source, owner, raw text, offsets and edits before checking a proposed assignment. A repeated mention need not be the dedicated bill-number field. The independent contradiction check asks whether any corroborated bill mention has that role on a face. Of 5,175 historical silver paths, 5,119 normalized matches include material outside permitted anchors. 4,846 anchored hints and 329 unresolved paths remain separate. None of these become a new R35 target, fixed caption or loss weight.

3. **Orientation and transforms.** `deskew.py` and `frames.py` preserve the raw image, optical and residual signals, curvature when measurable, expanded canvas, forward/inverse matrices and all four transformed box corners. 843 corrections, 448 unmeasurable curvature values and 30 initial reviews. Worst inverse error over the full run was 1.3643 × 10⁻¹² px. Invertibility alone cannot show that a turn was useful.

4. **Independent angle audit.** `skew_audit.py` joins native painted text geometry, paired raster glyph evidence and multiple projection scales. It inspects all 843 corrections and 12 other flagged pages. It retains all initial reviews and adds 16, giving 46. There are 19 paired-glyph regression flags, six scale reversals, two image-free all-horizontal native text contradictions and one Radon correction without paired glyph evidence. Flags overlap. On five dense legal reversals 1,543/1,623 paired lines became less horizontal, 59 improved, 21 tied. A synthetic staggered-column negative control elicited an erroneous half-degree correction too. Other small rotations genuinely improved the page. No blanket small-angle suppression was introduced. Affected frames, page proposals and dependent geometry must be reconsidered together.

5. **PDF primitives.** `vectors.py` and `vectors_native.py` process 4,423 PDF pages and explicitly record 84 image sources and one raster-only case. Recovered 256,433 paths with 9,445,167 segments, 215,494 filled and 50,076 stroked paths, 277 dashed paths, 3,057 nested forms, 588,138 native text objects and 70,601 nonpainting text objects. These counts overlap by paint type. Metadata rotation on 375 pages and 17 upright corrections remain separate. Seven pages have eight review flags. Unavailable vectors are explicit. Native PDF fonts are considered only under the eligibility and majority checks in `projection.py`. Unsupported families, invisible OCR layers and conflicts cannot silently become Helvetica. A declared family is evidence about the PDF, not independent proof of final visibility.

6. **Wired cells.** `wired.py` and `cells.py` run RT-DETR-L on the same upright raster, in fixed batches of four. 196,336 proposals at the recorded 0.30 detection threshold. Median 39, 95th percentile 101, one empty page, 12 pages at the 300-candidate cap. 2,683 pages had at least one score between .30 and .31. This motivates recording model, batch and input hashes. Proposals are evidence about drawn structures. An empty set cannot prove an open form.

## Why the earlier pilot was insufficient

`pilot.py` identifies 11 exact matches by raster geometry and full indexed OCR against the older gap outputs. The historical H13 case had no matching selected raster. The following comparison holds the historical reader assignments fixed on 306 regions and 1,474 nonblank lines.

| Test | Reader box | Earlier canonical | New physical replay |
|---|---:|---:|---:|
| Collapsed boxes | 0 | 30 | 0 |
| Strict OCR box spills | 93 | 188 | 167 |
| Spills beyond ±0.012 of page dimensions | 16 | 56 | 14 |
| Overlap over 5% of smaller non-sidebar region | 13 | 9 | 7 |

The older snapper could cluster opposite sides of one thin region. Its 0.008 proximity radius exceeded its 0.005 minimum region thickness. It collapsed 30 regions containing 61 lines across nine pages. The allowance counted 25 of those lines as contained. The current sharing rule checks opposing edges, actual support and common feasible positions and rejects collapse. Still, 87 new strict spills appeared relative to raw proposals while 13 were fixed. A physical wall can also cross an OCR box margin. A final code-digest audit caught that an earlier diagnostic snapshot predated the last physical-measurement changes. Rebuilding the diagnostic changed the strict count from 168 to 167. The numbers here use the final replay. The superseded diagnostic is outside the release.

All 1,474 lines occurred exactly once in the old region partition. Yet 96/202 entered cargo IDs were absent from the logical records and four records' ID references were outside entered cargo. On H06 the corroborated bill identifier was assigned to a generic reference role. Enum membership, partition coverage and nearby lines cannot establish semantic correctness.

## Reader, physical verification and review policy

The blind input is an upright clean JPEG, a separately indexed view, and native indices, untruncated OCR and coordinates normalized to 0–1000. The independent sequence request uses two clean pages and the two indexed OCR lists. No historical targets, previous labels, reviewer conclusions, split metadata or R35 values are given to the reader. Both accept nulls. Rechecks use machine validation errors. The operation retains hashes, per-call lineage and explicit failure status. The latest legitimate attempt stands, even if it is worse.

* `reader_schema.py` and `reader.py` require a strict nested schema, reasoning tokens, explicit evidence for controls, one assignment per nonblank native ID, no unknown or duplicate IDs, exact contiguous Unicode mixed spans, local fixed header IDs and a complete cargo partition including explicit abstentions. Control spans are joined after inference. Missing records, invalid evidence and invalid grammar reject the reading. Unknown ownership, unsupported controls, slot overflow, repeated singleton roles, conflicting printed evidence, non-ocean cues and page-role discrepancies require review. No automatic merging of distinct fields.
* `pixels.py`, `pixels_lines.py` and `pixels_support.py` mask native polygons, measure directional contrast and fill relative to paper, compare PDF and wired evidence, and preserve stroke provenance and disagreement. Header and body are measured independently in a column gap. The first active track has no left divider of its own. A real single open column, no table, a latent track, a fused unresolved header, and seven unused slots have distinct meanings. Open geometry is not a license to invent a drawn edge.
* `projection.py` binds each physical measurement to its original reader region, canonicalizes order with a reverse map, stores raw and measured boxes and tracks unresolved fields separately from unused slots. It checks intersection divided by the smaller area above .05, so a small nested box cannot escape via small IoU. It retains the historical 92% containment gate and reports strict coverage separately. Caption text is withheld pending privacy checks. All masks marked proposed are diagnostic only.
* `extents.py` repeats containment with the original detection vertices in the upright frame. Vertex means are a strong check for badly misplaced ownership, not a proof of ink coverage. On the tilted H01 page, 59/116 raw rectangle envelopes protruded after alignment and snapping. Direct polygons reduced that to 38 and eliminated both tolerance failures. Two centers still fell outside, with most dark pixels of those detections beyond the assigned cells. The reader already missed those lines before snapping. A full-page tolerance score alone would miss this failure.
* `sequence_reader.py` and `sequence.py` independently compare a first page and one later page selected by verified owner and occurrence order. The latter need not be adjacent. They ask whether this is the same shipment, a continuation, a repeat or another relationship. Cited native IDs must exist. Repeated references require one exact verbatim span in each cited line. A shared identifier does not prove the continuity of a goods item. Both readings are retained. The second view does not automatically override an error or erase a contradiction.
* `documents.py`, `queues.py` and `release.py` retain the whole inventory, including absent proposals. The status of a local unit or an unread page cannot be used to infer a negative label. Roles of suppressed legal occurrences are not imported from other owners. Review issues can overlap across multiple topics. A check on one attribute does not clear other attributes.

## Paid processing controls

The approved ceiling is US$35 for this extraction and targeted review. The only model is `deepseek/deepseek-v4.1-flash-1214`. `transport.py` forces OpenRouter provider ZDR, denied data collection, required parameter support, bounded token rates and no redirects. The account-level logging and discount settings were confirmed off by the project owner. Local tests verify request behavior. They cannot independently verify a provider's actual retention. See [routing controls](https://openrouter.ai/docs/guides/routing/provider-selection), [ZDR](https://openrouter.ai/docs/guides/features/zdr), [model endpoints](https://openrouter.ai/api/v1/models/deepseek/deepseek-v4.1-flash-1214/endpoints), [reasoning budget](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens) and [DeepSeek thinking mode](https://api-docs.deepseek.com/guides/thinking_mode/).

The private SQLite ledger reserves a worst-case context and completion allowance in an immediate transaction before dispatch. Cost uses integer nanodollars rounded upward. Missing or ambiguous billing retains the reservation. There are no automatic network retries. Logs omit API secrets, original requests, provider error bodies and reasoning traces. Model answer content, citations and source material remain sensitive. Ledger protections address ordinary process interruption, duplicate requests and accidental changes. They provide no independent provider attestation or protection against a malicious local administrator.

**First five challenges.** At 32,768 tokens, four calls truncated. One answer failed the line and record checks. The request serializer also sorted the output grammar alphabetically, placing cargo records before their source regions. The revised request preserves schema order, shows the schema to the reasoning model, uses 65,536 tokens, retains xhigh and omits the unsupported temperature control. All five produced complete structurally valid answers. Initial cost $0.0441. The revision changed several factors together, so no single factor can be credited. After the throughput trial the price route kept the same effort and schema with a lower rate cap. PrimaLabs returned zero reasoning tokens on one call. Dispatch stopped, its result was rejected, the endpoint was excluded, and the remaining work resumed. All calls count, including failed attempts.

## Results of the corpus-wide font audit

Only **244/4,508** primaries have a strict majority of the three exact supported declared base families under the eligibility rule, before any disagreement with the reader. These are 116 Courier, 103 Helvetica and 25 Times-Roman. Of those, 231 include an unembedded supported face with substitution evidence and 17 have at most ten characters from the majority family. The compatible counts are 170/2,978 training-side, 19/255 historical validation and 55/1,275 expansion. By permitted use they are 226/4,043 whole-bill pages, 18/438 local and 0/27 fixed. Only ten of the 199 development pages meet this rule.

| Reason exact V7 evidence is missing | Pages |
|---|---:|
| PDF without text objects | 2,118 |
| Image source or raster only | 85 |
| Nonpainting text only | 97 |
| Other exclusions before counting | 13 |
| No supported eligible characters | 1,685 |
| Insufficient support | 264 |
| Mixed without a majority | 2 |
| Total unresolved | 4,264 |

In an independent full read of the vector evidence, 1,951 unresolved pages had potentially visible characters. The largest unsupported contribution on 1,796 came from a base outside the three supported choices, 151 from clipping and four from undecodable bases. Majorities among unresolved declarations included Arial on 859 pages, Verdana on 367, Tahoma on 292 and Courier New on 93. The separate verified font release stores 2,065 exact subset-stripped observed base majorities and the narrower compatible family decision independently. A metadata audit corrected 85 Chrome Sans MM substitution signals on 51 pages, with no change to the compatible set. The full read took 23.07 s, including 20.03 s for access and 1.02 s for the majority calculation.

This is a mismatch between the measured property and the rendering vocabulary. Even perfect OCR or longer reasoning cannot make an Arial declaration into a measured Helvetica declaration. The contract needs a separate definition of a usable rendering proxy if that is the intended target. A defensible test would compare measured glyph widths, line fit, x-height, weight, text height and wrap positions on independent real text runs, then withhold the choice if multiple candidates fit poorly or indistinguishably. Retain the actual declaration, embedding and substitution evidence regardless. This pass applied no such mapping.

## Replay, costs and runtime

The review package joins source, occurrence and page evidence by original SHA and original page index. Within the page proposal, `page_index` is logical and `source_page_index` is physical. In `pages.jsonl`, `queues.jsonl` and stage evidence indices, `page_index` is physical. Use `native_ref` for direct access. Do not treat order in a JSONL file as a join key.

| Stage | Build s | Verification s | Peak RSS KiB, build / verify |
|---|---:|---:|---:|
| Native observations | 10.90 | 10.48 | 66,496 / 67,108 |
| Historical evidence | 40.19 | 25.48 | 81,100 / 81,640 |
| Reversible frames | 112.24 | 138.54 | 186,328 / 188,516 |
| PDF evidence | 87.58 | 130.09 | 655,464 / 658,472 |
| Independent angle audit | 26.55 | 22.72 | 253,524 / 256,172 |
| GPU wired proposals | 287.45 | 218.95 | 2,306,024 / 2,190,256 |
| Split isolation | 45.91 | 46.58 | 1,010,436 / under 1 GiB |
| Declared font observations | 13.68 | 13.72 | 618,836 / 618,464 |
| Earlier reader replay | 5.23 | 5.01 | 510,564 / 512,800 |

Process maximum RSS is not a sum over concurrent workers or a GPU-memory measurement. These are individual runs, not a serial wall-time total. The end-to-end pipeline and its new checks have no earlier equivalent baseline. In a separate pixel-only comparison on the original 12 cases, with image decode excluded and OpenCV single threaded, the old core maps and edge/column search took 3.158 s, peak 578,760 KiB. The new physical measurement took 1.742 s, peak 289,956 KiB. The 12-case comparison includes cases outside the matched 11 and excludes PDF/wired corroboration. Do not pool these results. On synthetic 1,650 × 2,200 inputs building a pair of views for the sequence check took a median 15.53 ms and 1.50 MB traced peak versus 52.43 ms and 2.65 MB for two complete individual requests. Different payloads make this a preparation-cost comparison only.

### Offline reproduction

Use the repository root in WSL with the synthesis environment for `python`. The Paddle environment supplies the native PDF, OpenCV and wired dependencies. The parent data paths, benchmark files, pinned source files and model weights must remain accessible. The commands below do not make paid calls.

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/scripts"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
paddle=environments/paddle-ocr/.venv/bin/python
python -m scripts.r37_selection.release verify
python -m scripts.r38_supervision.native verify
python -m scripts.r38_supervision.history verify
"$paddle" -m scripts.r38_supervision.frames verify --workers 12
"$paddle" -m scripts.r38_supervision.vectors verify --workers 4
"$paddle" -m scripts.r38_supervision.skew_audit verify --workers 10
"$paddle" -m scripts.r38_supervision.cells verify
python -m scripts.r38_supervision.splits verify
python -m scripts.r38_supervision.development verify
"$paddle" -m scripts.r38_supervision.pilot verify
"$paddle" -m scripts.r38_supervision.fonts verify
"$paddle" -m scripts.r38_supervision.release verify --through 344 --workers 4
"$paddle" -m scripts.r38_supervision.measure --through 344
```

The independent controls probe used 673 actual pages with injected assignments. A forced-static read exposed all 2,177 known positive lines. A forced-entered read cleared that contradiction. Wrong reference roles flagged 316 faces. All 2,019 assertions passed. These checks test the verifier and cannot estimate real assignment accuracy.

For authorized extraction only, `acquire` takes the named exposed or development panel. `sequence` checks the paired development pages. Both accept `--workers` and a separate `--repair` pass. The latter is eligible only for a prior failed validation or the documented provider incident. This run split dispatch by outstanding keys after the provider incident and during targeted review. The persisted request and response hashes are the record of actual work. The approval covered this run. Offline reproduction does not require the project key. Replay uses captured answers. A new model call could differ. See the verification exception below.

## Outcomes of the new reads

The saved output is [review-00344](../data/corpora/r38-flow-v7-20261223/review-00344/summary.json), identified by the ledger boundary. There were **344 calls, 210 distinct pages read individually, 99 distinct page pairs and 100 complete development bills**. The first 11 previously exposed faces are separate from the 199-page development panel. The historical 11-page geometry replay and this newly read 11-face panel have different membership and line counts. Only the comparison within each table holds its inputs fixed.

| Stratum | Pages | Valid on first ordered read | Recovered | Final structural proposals | Rejected |
|---|---:|---:|---:|---:|---:|
| R34 gold origin | 39 | 31 | 6 | 37 | 2 |
| Recent silver origin | 51 | 48 | 3 | 51 | 0 |
| Older silver origin | 46 | 45 | 1 | 46 | 0 |
| Recovered local origin | 33 | 27 | 5 | 32 | 1 |
| New upstream origin | 30 | 24 | 4 | 28 | 2 |
| **New development panel** | **199** | **175** | **19** | **194** | **5** |
| Separate previously exposed faces | 11 | 9 | 2 | 11 | 0 |

“Valid” in the table means structured, referentially consistent and eligible for physical measurement. Every proposal still needs review. The development result improved from **87.9% to 97.5% structural yield**. The first pass had 23 validation rejections and one missing-reasoning response. There were 25 further calls on those 24 pages, including the rerouted page which then needed one validation repair. Changing the historical grade or multiplying a loss weight could not produce this evidence. Page counts differ across strata because the draw was by bill. The table cannot rank historical label quality.

All five persistent rejections were covers. Two included a separately boxed spelled total in the cargo record list, involving three line references. Two placed an explicitly ownership-unresolved cargo line into the record abstention set. Record abstentions are reserved for entered or mixed lines whose logical grouping remains unknown. The last proposed a four-column header with no evidence for its third column. These distinctions matter. A future schema could explicitly represent summaries linked to cargo outside a cargo canvas, distinguish ownership uncertainty from row uncertainty, or describe a column whose caption was missed. Silently deleting references or manufacturing a caption would corrupt the observations. These failures have no region proposal in the released page object. The attempted outputs and specific rejection reasons are preserved.

Of 100 complete sequences, **95** have a structural proposal on every page. Five contain a rejected face. The 11 individual exposed faces contributed four additional reviewable whole documents and seven incomplete packets. Across the 2,395 records this gives 99 needing review, five reader failures, seven incomplete and 2,284 without a new individual read. At the page level there are 205 review candidates, five failures and 4,298 without a new individual read. All 4,508 have local physical evidence and a scope disposition. **Zero** have been approved for training. The five-reader-failure count is not the number of pages that must be improved before training.

### What passed and what is still wrong on the new 194-page subset

* **Identity and coverage.** 95 covers, 71 staged riders and 28 staged terms pages provided 3,943 canonical regions. All 23,291 nonblank native IDs have one explicit assignment, with zero duplicates, unknown IDs, invalid boxes or over-capacity pages. Of these, 15,165 are proposed fixed, 7,598 entered, 294 mixed and 234 explicitly unresolved. All 294 mixed splits match their native strings exactly. Exact copying cannot certify the location of the semantic boundary.
* **Logical records.** 938 proposed records reference 4,000 of 4,019 entered or mixed cargo IDs. The other 19 explicitly abstain. Grouping and cross-page ownership still need independent validation. On 29 development pages we checked 90 distinct corroborated historical lines. One cover lacked a dedicated bill-number role on its corroborated evidence and one rider explicitly abstained on ownership. This selected control subset covers very few field types. It is not a general precision estimate.
* **Model slots.** Across the 194 pages 3,195 active region slots are proposed, 748 unresolved, 6,145 unused. The corresponding column slots number 782 proposed, 301 unresolved and 2,991 unused. At least one track survived on 117 pages for cargo, seven for containers and 52 for freight. These are counts of available observations. A slot could be proposed within a page that fails a joint validity check. Feeding the page directly to a trainer would bypass that distinction.
* **Topology.** 71/194 pages repeated a singleton role. Signature was flagged on 25, freight payable on 16, cargo header on eight, bill number on seven and brand logo on seven. Some may be independent physical occurrences, other cases may be oversegmentation or wrong role. No rule collapsed them into one rectangle. The representation needs to distinguish a semantic singleton from multiple physical mentions before such a decision can be justified.
* **Geometry.** All 194 would pass the 92% test under the old allowance. With strict rectangle containment 73 fall below 92%. There are 1,617 strict rectangle spills versus 49 beyond the allowance. Direct polygons shrink the 1,617 to 1,422. There are 35 outside centers on 19 pages and overlaps above 5% of the smaller region on 54 pages. Comparing the same polygons before and after the wall adjustment, there were 878 original protrusions. Snapping recovered 215 and introduced 759. Thus 1,422 remain. This is a material issue for physical supervision. A real rule can be located correctly while giving a poor clipping boundary for a caption or entered text. Keep wall coordinates, ownership and writable extents separate. Inspect actual ink at disputed boundaries before treating an OCR envelope as a fitting limit.
* **Joint gates.** 101/194 have at least one of a repeated singleton, a greater-than-5% overlap or a center outside its region. The remaining 93 still have other checks pending. This is the reason to hold the broad semantic pass. At least half the measured sample raises a material question even before fonts, content or other controls. No generator-quality claim follows from the structural yield.
* **Document controls.** After document reconciliation the 100 packets have 79 proposed document types, 65 carrier tiers and 65 capture profiles. Unknowns and cross-page conflicts remain visible. In particular 88/95 parsed covers still lacked a supported, consistent native base font. This is why a single all-or-nothing approval rate would hide useful information about specific targets.

### Does showing the bill together help?

All 99 pairs passed the citation and consistency checks after three rereads of legal sheets. Originally those three lacked evidence indices on both pages. There are 74 exact repeated reference witnesses, 71 described as bill references, two equipment and one shipment. Each one is localized to unique spans in the cited lines on both pages. The category is still a model claim.

On the 71 staged riders, 49 paired readings identified a continuation rider with continuing shipment data and 18 a hybrid rider with continuing data. The four others produced one terms classification, one rider with a different relationship, one cover with unresolved relationship and one other page. Of 28 staged legal pages, 26 were read as terms, two as hybrid continuations. Among the **13** staged riders called a new cover by the single-page reader, **12** were identified as continuations by the paired reader. This is evidence that packet context changes the decision. There is no independent ground truth to turn that change into 12 confirmed corrections. Neither the old role nor the second opinion was copied into the single-page output. For refinement, inspect these pair disagreements first and verify whether entered values really continue. The pair test does not determine the link between individual rows on distant pages.

### Ledger and release details

The sum of recorded call charges was **$1.552567169** of the $35 ceiling, with no pending reservations. Development single-page calls used $1.287473687, paired checks $0.062225017 and exposed trials $0.202868465. Mean development cost including repairs was roughly $0.00647 per page. This is not a fixed price for a future pass. There were 339 responses with usable transport metadata, four length stops and one rejected zero-reasoning answer. There were 242 single-page calls and 102 paired calls. Recorded providers are in the private ledger. Changing routing tier and retrying hard cases means this is an operational sample, not a controlled comparison of providers.

The immutable review receipt SHA-256 is `6a9eb816406e297b89584ee34d5a692251b549eae179ee38cb4f33264b163a91`. The following files are under `review-00344/`.

| File | Meaning |
|---|---|
| `pages.jsonl` | All primary page keys, permissions, stage status, local evidence pointers, proposal digests and reasons |
| `documents.jsonl` | Every original or restricted packet in logical order, including suppressed references, abstentions, masks, conflicts and null R35/style targets |
| `proposals.jsonl` | All 210 individual attempts by page, their call histories, measured fields where valid, confidence masks, region-ID mapping, and unresolved evidence |
| `pairs.jsonl` | All 99 separate pair readings with both citations, exact reference spans when available and previous failed attempts |
| `queues.jsonl` | 6,034 page-topic memberships including scope-only records, per-topic reasons, and both physical and logical addresses |
| `summary.json` | Parent, code, ledger and output hashes and accounting |

A total of 4,298 pages have a scope entry, 205 are queued for independent audit and five for rejected reads. Topic counts overlap. Across the inventory there are 479 frame, 213 typography/print, 185 geometry, 133 ruling/fill, 129 controls, 107 ownership, 107 region semantics, 76 cargo records, 52 column, 44 document sequence and one singular-transform review membership. The exact whole-packet and raw evidence permissions still apply. For a particular bill, start with `documents.jsonl` and follow each primary's physical page key to its queue entries and proposal. A `sequence_only` entry supplies no image. A `reader_failed` page supplies no canonical regions. An `unrequested` page has local evidence only. None of these states is an empty or negative target.

## Verification and limits

The release build used six workers, 41.39 s and 1,338,628 KiB peak RSS. The first four-worker verification failed the exact comparison of `pages.jsonl` after 41.72 s. The verifier refused to certify the release. It did not persist the competing bytes. I retained the original release unchanged and compared newly computed records against it. A full instrumented rerun with four workers found no differences in any of the five tables. A fresh ordinary four-worker verification passed in 44.91 s with 1,048,092 KiB peak RSS. Three more six-worker passes compared all 210 proposals individually against the stored results with their recorded pair evidence, 630 matches. A single-worker recomputation with a fixed hash seed reproduced all five tables in 74.63 s and 576,908 KiB. An additional eight-worker ordinary verification with hash seed 123 matched all files and the receipt in 41.13 s, peak 1,629,380 KiB. **The initial discrepancy could not be reproduced or explained.** The later matches give confidence in this snapshot. They do not prove that the implementation is deterministic under every execution condition. A recurrence needs the candidate row, original row and a field-level diff retained privately. The comparison remains strict.

An independent readback verified all 167 listed evidence tables and shards (350,308,297 bytes) and all recorded code fingerprints across the 11 stage receipts in 2.95 s, 152,400 KiB peak RSS. This count excludes the payment database, raw sources, receipt files and private superseded diagnostics. It checked the set of primary addresses, every proposal digest, every associated native byte range, nonblank ownership partitions, both verbatim halves of every mixed split, call IDs 1–344 exactly once across individual or paired histories, all training flags off and no document target or style fingerprint populated.

The combined R38 test run passed **534 tests and 43 subtests**, 42.15 s test time, 43.58 s process time, 286,568 KiB peak RSS. Ruff check and formatting passed. The full suite used the Paddle interpreter with the synthesis site-packages directory appended for pytest. No dependency installations or trainer changes were needed.

### What these results justify

1. Keep the physical and logical addresses, original lines, PDF and raster evidence, separate hypotheses and rejected answers. They allow targeted refinement without repeating source acquisition.
2. Keep the boundaries between physical instances, semantic fields and record membership explicit. Review singleton repetitions in context, including separate signatures, repeated freight captions and references. Reconcile conflicting roles with source citations and packet evidence. Test the five rejected faces again only after clarifying the record and header semantics.
3. Score actual ink support and caption or entry fit independently from the center of the physical stroke. The net increase in polygon protrusions after snapping is direct evidence of a limitation in the current canonical boundaries. A correct wall detector alone cannot establish the writing area.
4. Keep unsupported font identity separate from any metric-compatible rendering choice. Preserve the observed typeface. Test metric compatibility directly.
5. The 100-packet panel is a development sample. Agreement between two calls to the same model is dependent evidence. No human-certified reference, unseen acceptance measurement, transferable gold R35 reconstruction, visual blank-form generation quality or downstream F1 improvement was established. The two reserves remain unused by the paid reads. The five generator proof gates in the contract concern future generated forms. None can be claimed from this dataset pass.
