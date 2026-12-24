# R37 · Recovering evidence from real bills before retraining a generator

20 December 2026 · [Research and steps A–D](r37-structural-supervision-research-2026-12-20.md#8-proposed-build-order-and-release-decisions) · [Development plan](r37-synthesis-development-plan-2026-12-19.md) · [Results](r37-structural-reconstruction-20261220/results.json) · [Proposal audit](r37-structural-reconstruction-20261220/proposals.json) · [Blind reference pins](r37-structural-reconstruction-20261220/reviews/references.json)

**Follow-up.** The [relationship recovery experiment](r37-relationship-recovery-2026-12-20.md) uses these reviews for development and tests on 48 new groups. It quantifies missed contact scope, equipment boundaries, reader agreement and the cost of local inference. Its new panels are now exposed.

## Decision

**Proceed with experiments on how physical lines form logical records. Keep automatic training labels disabled.** We now have a replayable Step A source inventory, exposure groups, measurements and a first double-reviewed reference for specific tasks. We also ran several Step B proposal methods over the entire inventory and tested their limits against those references. This is a decision point for the next implementation. Step B still needs actual decisions and independent evaluation. There is no Step C release of labels, Step D choice of generator, new training dataset or measured extractor gain here.

The clearest result comes from 28 equipment schedule pages. The reviewed records contained 994 native OCR regions. **All 994 reached the encoder.** Even allowing a perfect selector to choose among every tested table crop and every physical line, it could find only **85 of 138** complete records. Of the 53 misses, 44 can be recovered by joining consecutive physical lines with the right boundaries. In 11 missed ID–weight associations, at least one other physical line intervenes between the identifier and its weight. This locates a concrete limitation of the *structural supervision* we could supply to a generator. It does not estimate how much of the R34v2 to R37 extraction gap this mechanism caused.

There is an important counterexample to a convenient fix. Start at a line with a detected, checksum-valid ID and include everything through the line before the next such start, or the end of the page. That gives 119 proposals, 73 exact matches and 46 other proposals. It adds 27 exact possibilities to the original 85. Used alone it misses 65 records. Boundaries, sharing and exclusions still need evidence. Do not hardcode this rule into a generator.

## 1. What changed

The reconstruction and reviews ran locally. One confirmed issue in the party evidence reader was corrected and replayed separately. The existing synthesizer, production Paddle order, tokenizer, training paths, original PDFs, OCR archive, previous labels, validation sets and model weights are unchanged. The new private artifact root is `artifacts/r37-structure-20261220/`. Keep it private. Even text-free shapes, label paths, source digests, token alignment, table membership and equality relations can disclose information. The files under [the report directory](r37-structural-reconstruction-20261220/SHA256SUMS) contain numeric decisions with **local** indices, digests and aggregate measurements. They omit raw text, images, customer identities, model input IDs and the panel-to-source key.

| Component | New responsibility | Failure or uncertainty retained |
|---|---|---|
| [Source reader](../scripts/r37_structure_sources.py) | Resolve staged and original inputs, recheck digests, retain native order, frames, polygons, recognition scores, detection indices and raw references | Aborts on drift, missing data or ambiguous source mapping. Stage 1 preverified native normalization. |
| [Exposure grouping](../scripts/r37_structure_groups.py) | Reconstruct the prior panel and R34v2 source roles, build all-pairs links including controls, quarantine related and repeated pages | Group membership is a proxy. Historical geometry seed exposure remains unassessed. |
| [Physical measurement](../src/document_ocr/synthesis/structure/physical.py) | Register both PDF sources to stored pixels, inverse corner and crop coordinates, measure visible vector strokes and embedded typography | Unstable font substitution, unsupported glyphs, uncertain baselines and bad alignment stay out of type measurements. |
| [Topology](../src/document_ocr/synthesis/structure/topology.py) | Physical lines, neighboring regions, aligned tracks, enclosed rectangular faces, adjacency and span candidates | Unassigned, ambiguous, blank candidates and tied tracks have separate states. |
| [History](../src/document_ocr/synthesis/structure/history.py) and [occurrences](../src/document_ocr/synthesis/structure/occurrences.py) | Recover old citations, slots, allocation provenance, shared and nested occurrences, local repetition, content demand | Preserve several roles per span and several occurrences per role. Unsupported claims carry reasons. |
| [Sequence](../src/document_ocr/synthesis/structure/sequence.py) | Per-page sets of activities, repeated lines, new and repeated equipment, declaration and continuation evidence | Keep open references, checksum failures and uncertain endings. No forced page type. |
| [Token observer](../src/document_ocr/synthesis/structure/tokens.py) | Replay the frozen v3+ encoder preprocessing and bind every region and cited piece to the input | Empty, truncated and shared token spans are distinct. A cut region cannot support a claim. |
| [Build and verification](../scripts/build_r37_structure.py) | Bounded spawned PDF workers, deterministic inventory order, per-document compressed records, code/input pins, conservation checks, atomic commit and readback | Any failed verification prevents a new successful publication. |
| [Layout](../scripts/r37_structure_proposals.py), [table](../scripts/r37_structure_proposals_tables.py) and [audit](../scripts/r37_structure_proposal_audit.py) | Two page detectors, all eligible table alternatives, repeated-ID crops, structure proposals and independent membership checks | Retain lower ranked, nested, overlapping, unsuccessful and no-proposal cases. |
| [Panels](../scripts/r37_structure_panels.py), [review](../scripts/r37_structure_review.py) and [combined audit](../scripts/audit_r37_structure.py) | Reconstruct both draws, verify assignments, compare views and determine which edits a perfect selector would need | Disagreement, explicit uncertainty, unsupported cases, missed records and excess candidates remain measurable. |

### How to interpret one observation

Read a ledger shard only after verification. A document carries lineage, exposure, pages, encoder, history, graph and sequence. A page keeps its original page index, frame digests, recognition array, unmatched detections, physical measurements and topology. Coordinates live in the archived top-left rendered frame. PDF coordinates live separately with the registration. Page and region indices start at zero. A piece `[p,r,a,b]` means Python code points `[a,b)` of the original region. The half-open token interval includes the encoder prefix in its coordinate system. Input page numbers and page-cut receipts use the training convention starting at one. Keep those conventions separate.

An occurrence is an ordered tuple of physical pieces, with pointers to **all** historical claims using it. Equal strings elsewhere are different occurrences. Equality compares the literal tuple of fragments within the document, without guessing separators. Partial overlaps are explicit. An identifier can legitimately support a container declaration and one or more allocations. That does not turn it into multiple printed objects. A token crossing a piece boundary has state `shared`. The visibility bit requires fully retained regions for all pieces. It does not certify value normalization, owner, unit or record membership. Reconstruct the original authorized text from its pinned source before attempting any such inference.

The recorded character counts, letter and number classes, literal space runs and advances in three reference faces are usable demand measurements. The faces are Liberation Sans, Serif and Mono Regular, in the order stored in the recipe. RAQM shapes at 2,048 px/em to limit advance quantization. Any unsupported code point makes that width unavailable. These widths describe the demand of text in the reference styles. The available physical cell, actual PDF style, browser typography, permissible breaks and OCR extent remain separate quantities.

## 2. Source integrity and selection

Regenerating the Stage 1 inventory produced the pinned byte digest again. It contains 1,870 staged inputs and 3,594 retained pages with 392,519 recognized regions. The ledger verifies original and staged raster correspondence, including retained prefixes of clipped PDFs. Pixel checks and inverse registration are both important. Matching white pages alone cannot detect a shifted crop. Three pages have no recognized regions. The remaining nonblank region population is 391,233 after excluding 1,286 whitespace or empty slots. The 1,053 exactly empty encoder entries use a narrower definition.

The grouping graph has 2,223 nodes including controls. It uses shared valid equipment candidates, identical face rasters, strong face similarity and combined heading and face similarity. The preexisting V4 criteria and prior study thresholds are fixed in the [grouping implementation](../scripts/r37_structure_groups.py). The 1,449 equipment, 411 face raster, 4,411 face ink and 21,208 combined links can overlap. Transitive closure deliberately errs toward holding out related sources. A common carrier layout can join unrelated shipments. Distinct layouts can still hide a common shipment. Grouping does not prove statistical independence.

| Filter | Remaining documents | Remaining proxy groups |
|---|---:|---:|
| Complete source set | 1,870 | 688 |
| Remove protected components, including previously implicated validation relationships | 956 | 654 |
| Also remove every component represented in the prior 185-page panel | 761 | 577 |
| Also exclude any source with a quarantined repeated page | 711 | 566 |

There were 186 flagged pages overall. These filters overlap. The audit JSON assigns one reporting cohort per source in the priority order protected, repeated page, prior study, review pool. Its individual cohort totals therefore differ from successive subtraction. There are 647 sources associated with eligible R34v2 rows through real, template, donor or distractor routes. These counts describe the available pools, without claiming draw frequencies or proving that unseen historical geometric donors were excluded. Existing Flow models already used information from this corpus. A new held-out generator comparison needs new fits with reserved components removed upstream.

### Two draws, separate denominators

- **Routine panel.** Order the 566 eligible group keys by SHA-256 of `r37-a-sequence-party-v1|` followed by the group key. Take the first 32 and include every eligible member and every retained page. This is one fixed review batch, with 33 documents, 54 pages and 7,024 native regions. The group sampling fraction is 32/566. Every eligible document has that design inclusion probability under randomized hashing. For totals the inverse weight is 566/32. The counts here are unexpanded. Inference about the eligible pool must resample groups. Selection filters prevent extrapolation to all 1,870 sources or UAE traffic.
- **Schedule challenge.** Include every eligible page assigned the old `tabular_ctr_cargo` role, sorted by raster digest. There are 28 pages, 27 documents, 24 groups and 2,040 native regions. This is a census of one old stratum. It cannot measure all schedule misses elsewhere. The routine draw is independent of this filter. The panels share two groups and two documents. Never add their denominators or use one as a clean test after training on the other.
- **Regression only.** The previous 185 pages, including the ten traced cases, remain outside both draws. They are useful for reproducing prior scores. Those scores gave an optimistic impression of how often the original methods find complete records.

The assignments were reconstructed from the sealed ledger and matched the two private keys used for review exactly. Review files are bound by source inventory, canonical key hashes, review byte digests and the aggregate result digest. Treat all reviewed groups as exposed for future method selection. The remaining 512 proxy groups outside both panels are potential future material, subject to prior exposure and fresh leakage checks.

## 3. What the corpus supports

### Physical and semantic observations

All 3,594 pages passed registration. Removing the PDF text and vector paths separately permits measuring what changed in the stored coordinate frame. A pixel inside a glyph rectangle can still come from a neighbor. Require stable embedded style, consistent baseline, changed ink in glyph boxes, reversible geometry and at least 0.5 overlap IoU with the OCR region. Excluding nonembedded type is deliberate. Extracted bounds varied between workers for substituted fonts. This is why the supported anchor total is lower than the exploratory pass. A scan can supply good OCR and no usable embedded type.

| Observation | Result | Interpretation |
|---|---:|---|
| Pages with changed text pixels | 1,724 | Distinct from having any extractable PDF string |
| Embedded type anchors | 97,008 on 1,530 pages | Partial typography support |
| Continuous long rule segments | 34,269 on 1,452 pages | 20,586 horizontal, 13,683 vertical |
| Physical lines and alignment tracks | 209,696 and 49,936 | Local relationships, before semantic grouping |
| Enclosed faces and adjacent face pairs | 15,252 on 1,107 pages and 18,380 pairs | 9,028 occupied, 4,327 ambiguous and 1,897 blank candidates |
| Native membership in these faces | 31,539 assigned, 6,521 ambiguous, 353,173 unassigned | Sum equals all nonblank regions. Sparse rules cannot define every table. |

Rule extraction uses the prior dark-change screen, minimum lengths 18% of width horizontally or 6.5% of height vertically, and a narrow band screen of 0.5% of the perpendicular dimension. Only supported contiguous strokes survive. Faint or broken lines can be missed. Group adjacency does not license a blank value, spanning header or logical row. The [topology tests](../tests/test_r37_structure_topology.py) include gaps, junctions and competing assignments. A separate small-grid pixel comparison checked 13,723 faces on 9,096 arrangements.

The historical reader verified 3,546 input files. There were 1,399 annotation joins with 73,301 citations, and 376 template joins with 34,650 slots. Of these, 629 citations and 1,057 slots point outside the retained pages. Specificity matters. A value shared by conflicting owners cannot be promoted just because it occurs literally. The implementation separates repeated, competing, short, unmatched, missing-path, excluded and review-only cases. The [results](r37-structural-reconstruction-20261220/results.json) give the full outcome counts. Overall, 27,933 annotation and 22,603 template mentions recover 42,427 distinct physical occurrences in 1,398 documents. They use 43,703 pieces in 33,309 native regions with 555,906 distinct characters covered. There are 8,761 occurrences associated with multiple paths, 4,859 overlapping piece pairs and 11 pieces with at least one unsupported reference-font width. There were 2,000 compatible historical relation citations across 1,946 mentions and 960 groups, including cases based on reconciliation. Arithmetic compatibility alone cannot establish that the bill printed a row-level allocation.

The sequence pass proposes multiple activities on 3,204 pages. It measures 1,551 later mentions with literal and historical-path support on previous pages, 86 normalized overlaps, 537 competing cases, 6,917 unseen in prior claims and one incomparable value. It records 946 continuation proposals. An unresolved notice is still useful evidence. Retained length gives 171 censored endings and 1,699 unknown endings. **There are no verified end-of-document labels in this build.** Learning length directly from these sequences would confound selection with stopping behavior.

### What actually reaches the encoder

There are 4,665,582 encoder positions, including 4,276,733 region-role positions. The new observer reproduced the prior observer on all 1,870 native documents. A separate cache control reproduced the five stored arrays on all 624 train, 60 validation and 89 held-out examples, 3,865 array comparisons. That includes token identity, spatial features, roles and pages as defined by the frozen profile. The 773-example control is an implementation check. No validation text or targets entered the blind panels.

There are 367,275 complete region entries, 1,053 empty and 24,191 cut at the 6,140-token page limit. No full-source overflow occurred. The 19,200-token full-source rejection and combined page and source overflow were exercised separately. Of the 43,703 historical pieces, 35,249 have exact token boundaries and 8,454 share a boundary with additional text. All 42,427 occurrence nodes retain their pieces. **This initially reassuring statistic is subject to complete selection bias on cut documents.** None of the 157 cut documents had recovered historical mentions. No conclusions about loss in those documents follow from the historical visibility rate.

Of the 24,187 cut nonblank regions across 162 pages, 24,066 were on pages tagged legal terms and 121 on a single page tagged first page. All the latter were reviewed in context. The three continuous columns had 151, 152 and 151 recognized regions. The page budget retained 111 per column. The removed 40, 41 and 40 lines continued contractual clauses, including generic role names, with no identifiable shipment-specific values. The unbounded page took 8,395 tokens and the bounded page 6,131. A first-page label expresses position, with no guarantee of a bill front. No complete checksum-valid ID cue fell on a cut page. Other cues such as references and ports fired in contractual prose. This was a targeted check of one page. There was no comprehensive manual review of the other cut regions.

### Page and table proposal availability

We ran PP-DocLayoutV3 and Docling Heron over every retained raster. Postprocessed detections above the archived raw screen of 0.30 remain inspectable. At the active 0.50 screen use every table, the tight crop and an expanded crop around the included native regions. Retain the parent table and form candidates as well as the rank. Separately propose strips on repeated detected equipment anchors using 0.5, 1 and 1.5 times the observed pitch as in the [original experiment](r37-structural-supervision-research-2026-12-20.md). A crop is a hypothesis, with membership always projected back to the original native array. TATR processes each distinct crop once. An independent CPU pass recomputes memberships, including headers and ties, and checks both streams against the source inventory, rasters, native files and each other. It shares the extraction reader and crop planning logic. Synthetic geometry and separate review provide additional checks on those shared assumptions.

PP produced 4,205 active tables on 2,729 pages and Heron 3,750 on 1,896. A union of just the highest-ranked table from each covered 172,845 region centers. Keeping all tables added 44,046 on 1,036 pages. The structure stage ran 16,983 distinct crops. Two padded attempts had no nonblank centers. There were 1,292 crops with no usable rows, 672 pages without crops and 766 pages without any row proposal.

| Cumulative TATR alternatives | Distinct page-local sets | Nonblank regions in any proposed row | Regions assigned to competing sets | Pages with a row |
|---|---:|---:|---:|---:|
| Top tight crops from both page models | 26,118 | 118,231 | 8,626 | 2,765 |
| Also top expanded crops | 40,028 | 136,040 | 54,750 | 2,807 |
| Also lower ranks, tight and expanded | 56,346 | 173,616 | 75,743 | 2,815 |
| Also the three pitch treatments | 58,540 | 176,382 | 79,027 | 2,828 |

The large increase in conflicts matters. Of the final 97,355 regions with just one proposed row set, 15,548 also appear as a header elsewhere. Another 7,644 header conflicts involve competing sets. These counts come from intersecting each page's `coverage.also_header` with `one_group` or the competing set. Another 214,851 nonblank regions have no row. A singleton proposal cannot serve as automatic truth. The pipeline also sees prose, parties and form furniture. Many should have no equipment row.

## 4. What the blind comparisons measure

All reviewers here were **AI agents**. They worked separately with the assigned inputs. They may share model biases. There is no independent human certification. First reviews used no detector outputs, field targets, previous answers or other reviews. The structural views contained archived imagery and indexed native text and boxes. The reader views contained complete retained native strings and boxes, in original order, without the raster or dropped text. This gives a reader access to the surviving content and region geometry. It does not duplicate the neural network, learned embeddings or token-level spatial quantization. No reviewer was allowed to restore a value from a source unavailable to that view.

The routine panel covered all retained pages, including pages with no relevant item, scans and five censored documents. One double review examined explicit destination contact captions, the entire attributable block, explicit cross-page continuation, equipment mentions and contractual material. A separate pair reviewed complete logical equipment records. Another pair reviewed the challenge schedules. An adjudicator for each comparison inspected disagreements, with uncertain material retained separately. The routine contact adjudicator had previously reviewed two overlapping schedule pages. The remaining readers received only the corresponding input view. The AI reference measures what a careful review could recover, subject to shared errors. All these reviews are developmental. Do not select or release a model on them.

### Units and equivalence rules

1. A contact heading is an explicit designation to apply for delivery, release or the destination contact. Include empty headings. Exclude generic agency, consignee, issuer and unrelated offices. The body includes the company and all attributable contact material. A merged native region may support both sets. A substantive legal block needs at least three consecutive lines of contractual prose under the pilot convention. This is a review definition, never a generation constraint.
2. An equipment record needs a complete printed equipment identifier, including malformed and split IDs where the visual record is clear. Use a separate record for a separately printed repetition. Include subordinate lines, seals, aligned cargo and item-specific details. Keep unassigned carry fragments, unrelated references and genuinely ambiguous scope apart. Prefer primary cargo gross weight, otherwise a qualifying net weight. Exclude tare as the primary weight. Include a unit in the weight indices only if in the same OCR region. Labeling a visual record does not imply a legible identifier after OCR.
3. For each page the explicit record members must be disjoint, in bounds, nonblank and contain the ID and weight sets. Exact record recovery means set equality of **all** members. The loose pair score requires every ID and weight region together, excluding anchors from competing records, even records excluded from that pair denominator. Absent weights and fused ID–weight regions are reported separately. An exact-set comparison alone cannot establish column semantics.
4. Calculate each first review separately and their intersection under identical ID, weight and membership sets. Also calculate the independently resolved version. Compare the reader to adjudication by ID set, weight and membership. Count every unmatched record and every positive page where any record is missed. With the agreed-only reference, competitors are the other agreed records. Inspect the complete adjudicated denominator as well. Ambiguous regions outside the chosen set can make exact equality difficult. This is an intentionally strict boundary test.
5. The proposal union is a *recall ceiling for those alternatives*, allowing mutually incompatible choices. It is not precision, globally feasible coverage or observed extractor F1. A proposed native line can be legitimate text and have no reason to match an equipment record. On pages with zero equipment, count row proposals without calling them extractor hallucinations.

### Equipment results

| Quantity | Routine documents | Schedule challenge |
|---|---:|---:|
| Total pages / pages with a complete record | 54 / 28 | 28 / 28 |
| First reviewers agree on ID and primary weight sets | 43 of 43 | 138 of 138 |
| Also identical full membership | 40 of 43 | 127 of 138 |
| Adjudicated members / uncertain regions | 339 / 10 | 994 / 46 |
| Assigned members absent after page budgeting | 0 | 0 |
| Records without weight / fused ID and weight | 8 / 3 | 20 / 6 |
| Eligible separate ID–weight pairs | 32 | 112 |
| Reader finds identical ID plus weight sets | 42 of 43 | 138 of 138 |
| Reader also agrees on full membership | 39 of 43 | 125 of 138 |
| Extra reader records | 0 | 1 |

A rotated page shows why membership is a weaker condition than reading a value. The structural view supported a complete printed record with badly corrupted recognition. The separate contact and identifier task held a fragment uncertain. Both results can coexist. A real-value extraction mask still needs readable characters. A repeated tax detail across a rule was missing from OCR elsewhere. A caption obscured by overprinted company text had no reliable independent designation. The pilot did not find positive cross-page delivery-agent continuations. Five clipped sources cannot license negative end labels.

Most of the difference between the two schedule reviewers was concentrated on one page. They disagreed about 22 supporting positions. They agreed much more often on the anchor pair. One initially agreed mixed-scope position also warranted uncertainty on resolution. For the routine records disagreements concerned partial continuations, commercial references between records, marks, classification and whether a second weight belonged to one description. The reference bundle preserves both first decisions, final decisions and reader decisions in machine-readable form.

| Proposal source | Routine exact / 43 | Routine pairs / 32 | Challenge exact / 138 | Challenge pairs / 112 |
|---|---:|---:|---:|---:|
| Physical lines | 17 | 21 | 53 | 91 |
| Top PP tight | 4 | 6 | 44 | 72 |
| Top PP expanded | 2 | 6 | 40 | 71 |
| Top Heron tight | 1 | 2 | 35 | 50 |
| Top Heron expanded | 1 | 2 | 33 | 51 |
| All four top variants | 4 | 8 | 61 | 80 |
| Also all lower ranks | 5 | 10 | 61 | 80 |
| Also pitch | 8 | 13 | 62 | 82 |
| Also physical lines | **21** | **27** | **85** | **101** |

On the challenge pages the last line represents 1,338 distinct sets. All exact records are present on only 10 of 28 positive pages. The original first reviews give 85 and 75 exact hits respectively. Restricting to their shared decisions gives 75/127 exact and 90/101 pairs. On routine material the union contains 3,865 sets and completely covers only 11 of 28 positive pages. On 15 of 26 pages with no complete equipment record, TATR still supplies a total of 277 row proposals. That is a direct negative control against identifying an equipment schedule from generic table structure. TATR supplies no rows at all on four routine positive pages and two challenge positives.

### Which operation is missing

The following analysis was made **after** observing the misses. It tests representation limits. The algorithm first checks exact equality. If the union of every available subset of a target equals that target, joins alone are sufficient. Otherwise check for missing regions, then for a strict superset that could be split, then for a required combination of splits and joins. The rules assume an oracle can make the right edits, including merging overlapping subsets. The ordered line comparison separately uses all physical lines touching the target and checks for contiguity.

| Complete pool of proposals | Already present | Join only | Split sufficient | Both operations | Unavailable member |
|---|---:|---:|---:|---:|---:|
| Challenge TATR | 62 | 24 | 17 | 3 | 32 |
| Challenge TATR and physical lines | 85 | 45 | 6 | 2 | 0 |
| Routine TATR | 8 | 0 | 8 | 3 | 24 |
| Routine TATR and physical lines | 21 | 10 | 5 | 7 | 0 |

For 50 of the 53 challenge misses the target crosses physical lines. Of 49 misses with separable ID and weight, 38 already have a clean loose pair. All 11 other pairs have intervening lines. Of those 11 records, six span five physical lines, three span six, one spans nine and one spans fourteen. A narrow fixed-height window is a poor representation. Taking every consecutive run of physical lines offers 24,892 intervals on the challenge and 158,198 on routine pages. It adds 44 and nine exact candidates respectively, for 129/138 and 30/43 in combination with the existing union. Even that expensive oracle still fails on interrupted or mixed rows.

**The routine control demonstrates the risk of hardcoding.** The simple checksum-ID to next-ID diagnostic gives 9 exact matches among 39 proposed blocks on routine pages and adds only two new matches to the 21 already present. The same operation looked much more attractive on the schedule challenge. A method needs a decision about when a record starts, where its information can continue and which material intervenes. It also needs to allow no record at all.

## 5. Ownership, field scope and a verified fix

Both visual reviews assigned 23 destination contact headings across 22 pages and 110 body positions across 20 pages. There were two heading-positive pages without an assigned body. Eight uncertain positions on two pages were withheld. The independent retained-input reader recovered the same assigned heading and body sets and the same 43 equipment mention positions across 27 pages. It identified 42 of the 43 legal pages and flagged 13 uncertain positions. It left one carry decision unresolved. The visual reviews agreed exactly on the routine contact task. Similar model priors are a plausible source of correlated error. A negative decision on this small sample cannot establish a general absence convention.

Several single-signal baselines illustrate why the automatic annotations need work.

- Verified historical delivery-agent paths touch just 30 of the 110 body positions. One of 20 body-positive pages matches fully. The archive was never a record of every printed contact detail.
- The generic party heading cue activates on 91 regions but none of the 23 reviewed destination designations. That cue is a broad page activity screen. The actual [party evidence reader](../src/document_ocr/synthesis/evidence/parties.py) handles more phrases and produces the separate results below.
- The contractual cue activates on 15 of 43 reviewed pages. Recognizing a terms heading and recognizing substantive prose are different tasks.
- Checksum-valid substrings inside individual normalized regions give 39 of 43 inline or split equipment positions and no extras. Including failed checks gives 40 hits among 51 proposals. Keep failed checks for review and use neighboring structure to validate ownership. Neither suppress all malformed printed IDs nor trust every near match.

The [delivery comparison](../scripts/r37_structure_delivery.py) reconstructs the bounded native pages from original receipts and checks full and visible fingerprints. It preserves empty slots so original indices do not shift. For a party proposal it counts the explicit heading and spans supporting emitted fields. Only issued identifier values and their captions count, without pooling excluded declarations. The reference covers all printed details, including fax. The reader has a narrower target and explicitly excludes fax, so a body miss is a structural coverage miss, not necessarily a target-field bug. An extra citation can be flagged unresolved. The unflagged comparison removes any panel-level issue and the associated field-level issues. This is a measurement of evidence, without asserting a value or target is correct.

| Reader measurement | Before | After |
|---|---:|---:|
| Heading positions correctly proposed | 11 of 23 | 11 of 23 |
| Body hits among all proposals | 44 of 45 against 110 reference positions | 44 of 45 against 110 |
| Exact heading and body sets together on positive pages | 3 of 22 | 3 of 22 |
| Unflagged heading hits | 5 | 9 |
| Unflagged body hits | 12 | 16 |
| Extra unflagged positions | 0 | 0 |
| Completely unflagged matching positive pages | 0 of 22 | 0 of 22 |

All twelve heading misses failed the existing full-region caption match. Of 66 missing body positions, 51 belonged to pages without a detected delivery heading. On the other pages six were excluded fax lines, four company beginnings collided with a three-letter identifier caption and five fell beyond the current lane gap. The single extra body citation was part of a flagged phone list. This argues for checking caption scope and content type jointly. Expanding a fixed list of words could move the error into false assignment of a neighboring office.

### What was changed in the existing reader

A placeholder such as `FAX: N/A` was passed to `_Block.consume` after the parser had already identified the current field as excluded. The empty-marker test ran before the exclusion check. Thus a populated panel could be classified as simultaneously asserting an empty party. In the converse case a trailing empty fax could make an unbounded empty panel look conclusive. The issue reproduced with joined and split caption/value regions. The fix restricts the empty-party flag to values outside excluded fields. A previous genuine role-level empty marker remains effective. The patch preserves the existing rules for ordinary named fields, role declarations, identifiers, contradiction checks and clipping. The broader design of field-specific absence in included fields still needs its own evaluation.

[Regression cases](../tests/test_r37_party_evidence.py) and [delivery scoring checks](../tests/test_r37_structure_delivery.py) generated 14 failures before the correction. The same 54 tests passed after it. The changes cover a populated panel, an unbounded role, explicit conflicting absence, inline telephone following a fax, several placeholder spellings, and a second excluded field. A paired full replay of `recover_parties` found **six changed documents out of 1,870**, all removing the same warning on delivery blocks containing a fax placeholder. The same values, native evidence, implicit status and other roles were retained. All six still have other uncertainties. No additional panel became completely unflagged. Recompute any cached affected verdicts before using a new recipe. Historical artifacts were not rewritten. [Before and after measurements and reader hashes](r37-structural-reconstruction-20261220/delivery-change.json) bind that result.

## 6. Next decision gates

The agenda in the [original research plan](r37-structural-supervision-research-2026-12-20.md#8-proposed-build-order-and-release-decisions) still applies. These results narrow the first experiments.

1. **Step A is sufficient for the next scoped development comparison.** Freeze these references as exposed diagnostics. A release-quality reference still needs independent expert checks, fresh families, verified cross-page positives, difficult scans, blank and spanning cells, mixed offices, pack and unit scope and interruption cases. The new references cover specific decisions. They cannot certify the entire MPCI schema. No mandatory numerical error budget for accepting inferred labels has been agreed.
2. **Step B should first propose relationships below and across physical lines.** Use native fragments and alignment tracks as nodes. Candidate edges can connect a caption to content, an ID to a seal, count, weight or measurement, a continuation to its prior fragment and a subtotal to its scope. Preserve rivals and uncertainty. Compare the current proposal pool, the simple start-to-start baseline, boundary and scope prediction, and a constrained grouping model allowing split and joined lines. Score coverage before ranking and after selection, conditional on record height, interrupted text, rival anchors, repetition and negatives. Measure how many alternatives per anchor have to be considered. Challenge improvements must survive routine pages.
3. **Run separate owner and observation controls.** Cross known versus predicted caption, block and membership. Include unrelated destination offices, empty forms, multi-role headers and legible paragraphs without shipment facts. Cross automatic and fixed table crops with automatic and fixed native membership, including TableFormer and Paddle cell proposals where useful. These two alternatives were not run over the full inventory here. Measure what they add over the present candidates. A new table model must improve complete decisions after selection. Screen false support and abstention with mutations and hidden-source examples. Instrument review effort. Machine runtime cannot stand in for human cost.
4. **Step C remains closed.** For each scope report proposed, missed, chosen, correct, wrong and unresolved counts on independent review. Use family-disjoint calibration, held-out risk versus coverage, complete-page and whole-document success, and adversarial false acceptance. Sample high-confidence decisions and misses. The 28 challenge pages include only 24 proxy groups. Treating every record as an independent trial would overstate confidence. Keep unsupported attributes masked. Prior annotations, selected crops and reviewer agreement cannot release those attributes by themselves.
5. **Step D remains open as an architectural choice.** First test a reviewed plan with measured placement through renderer, Paddle and the bounded encoder. Hold text, plan and observation fixed to compare geometry. Hold geometry feasible under an explicit mapping to compare planners. If geometry fails with a good plan, retrain a variable-group conditional Flow component. If page function, repetition or alternatives fail before placement, test a learned planner. Compare a joint alternative if both individually work and their interaction still fails. Preserve the external physical checks and evidence verifier. A matched real transfer trial is still necessary before claiming improvement over R34v2, with common-schema and added-field scores separated. Egypt results cannot certify UAE service performance.

## 7. Verification and cost

Timing was local under WSL. Different runs shared CPU, GPU and mounted-disk traffic. Peak RSS below is a process high-water observation, never a sum across all children. CUDA figures are peak allocated memory. The new audit is offline and has no older equivalent end-to-end implementation.

| Operation | Measured time | Memory and checks |
|---|---|---|
| Stage 1 regeneration | 31.66 s | 293,344 KiB. Same inventory file digest |
| Source read benchmark | 30.73 to 23.83 s | 326,196 to 327,800 KiB. Caching resolved parent directories cut setup from 15.678 to 0.177 s. Final files still require safe reads and hashes. |
| Exposure grouping | Three eight-reader passes 31.60–42.13 s. Prior research probes 35.08–41.72 s | 619,752–695,024 versus about 524,000 KiB. Four readers took 48.70 s and 481,300 KiB, same digest. |
| Physical measurement | 8.03 s on 186 pages versus 5.48 s for just RGB verification | Adds layer and glyph tests. Full six-worker exploratory pass 117.2 s, maximum child 364,076 KiB. Final registration fields included in both full ledger runs. |
| Topology | 1.544 to 1.331 s for predecoded corpus. Line-only control 0.359 s | Dense grid 100 repeats 416 to 328 ms, traced peak 537,272 to 428,616 B |
| History | Isolated index 3.45 s plus 1.00 s recovery, excluding receipt I/O and serialization | Peak RSS 167,400 KiB. Separate receipt and Parquet recovery digests agree. |
| Sequence | 2.374 s versus 1.363 s for the narrower repeat-only control | 431,414 versus 228,605 B traced peak for first 200. Additional activity and continuation checks. |
| Token observation | Paired preloaded corpus 40.742 to 42.326 s | Additional 0.847 ms/document. Same process high-water reading of 1,189,140 KiB. Existing training preprocessing unchanged. |
| Ledger build including source checks, ledger publication and grouping | Six workers 217.92 s, four workers 260.66 s | 809,960 and 853,980 KiB reported. Two separate output roots, identical commit including every artifact hash. Readback 26.28 s, 177,708 KiB. |
| Page detectors | 238.25 s loop, 248.34 s wall | 2,600,248 KiB RSS, 3,468,185,088 B CUDA. 185-page comparison 11.55 s versus 32.04 s in separate research passes. |
| TATR | 411.30 s loop, 418.09 s wall | 2,424,948 KiB RSS, 340,673,536 B CUDA. Pilot CPU preparation overlap 42.16 to 22.15 s under differing contention, 799 crops byte-identical. |
| Independent proposal audit | 63.55 s | 564,108 KiB, includes raster and native rechecks |
| Review and joined audit | 34.50 s | 181,272 KiB. The challenge score alone over a 106 MB stream improved from median 3.514 to 1.420 s with a 1 MiB read buffer. |
| Existing party reader | Paired median 3.989 to 3.986 s across all 1,870 | Separate process `VmHWM` 83,476 to 82,952 KiB. No measurable sustained speed change. |

For the party change an initial separate pass measured 4.078 vs 4.185 s and an interleaved per-document CPU comparison 3.894 vs 4.050 s. The controlled comparison warmed both registry caches, processed 59 batches of up to 32 sources, alternated order by batch and repetition, rechecked all outputs, and repeated three times. Before times were 3.989, 3.982 and 4.008 s. After times were 3.985, 3.986 and 4.020 s. Process RSS used direct Linux high-water readings because the launcher could contribute an inherited maximum.

The two layout detectors and the table reader reproduced aggregate exact and pair results on the 85 original regression records, including PP 61/67, Heron 57/65, and all pitch and detector variants combined 76/84 in the prior protocol. One Heron crop moved a pixel at the top after rebatching. The expanded Heron proposal count changed from 81 to 82. The GPU predictions are bound by actual outputs, with no promise of bitwise identity across batching, hardware or library changes.

The R37 test glob finished with 1,184 passes and two training-environment skips. Running the two affected files with training dependencies produced 35 passes including both previously skipped tests. There are 1,186 distinct tests in that run. Ruff checks, formatting and project mypy checks passed across the 30 affected implementation and test files. A separate training-environment regression run over the structural tests, earlier evidence and spatial audits, baseline replay and review passed all 238 tests. It included four existing multiprocessing fork warnings. These totals overlap. The first collection attempt in the synthesis environment lacked Jinja2 and SciPy. A temporary import directory supplied those installed dependencies from the training environment. No project environment was modified.

## 8. Reproduction

Run at repository root in an authorized environment. The existing outputs are immutable. Use a new root for a complete rebuild. The two GPU steps require local checkpoint snapshots. The [research report](r37-structural-supervision-research-2026-12-20.md#9-audit-trail-and-replay) lists the revisions, links and loader constraints. The detector and table manifests contain all actual configuration, weight and preprocessor hashes. This run used the existing source archives and local model caches. No customer data went to an external inference service.

The CPU environment used Python 3.12.13, Pillow 12.3.0 with RAQM 0.10.5, FreeType 2.14.3, HarfBuzz 14.2.1, FriBidi 1.0.8, fontconfig with the three reference faces, NumPy 2.5.2, PyArrow 25.0.0, pypdfium2 5.12.1, Transformers 5.15.0 and tokenizers 0.22.2. The frozen tokenizer, prompt, trust settings, font hashes, source configuration, CLDR resources and historical input pins must be available. The project training and synthesis environments contain different optional packages.

### Check the recorded run

The first command requires only the report directory. The subsequent commands require the local private copies and project dependencies. In the commands below `python` is the CPU interpreter. The GPU interpreters are separate.

```bash
set -eu
export PYTHONPATH=.:src:scripts PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
B=docs/r37-structural-reconstruction-20261220
O=artifacts/r37-structure-20261220
(cd "$B" && sha256sum --check SHA256SUMS)
I=be65217845cf45b8ad56988ebbb2d648cea23e88787c5462a19fa1d4f093b804
L=6c0595a521972992c827a0657a562df8344e9d93216e0b9c0fca140184e5c0e3
D=353c48c240a73cb7f0ac6bf57b1e94e92ba9a74e563d91d59d96597c2aa54d8f
T=6fb344050cbed8646d356a6fa04676659c443ec197f2abfdf121b6c7c6d9fe7c
P=b2a35c5f24c70c4e312e6cbc20577f15a086820020ee1d8da40a455e0801a72b
R=4123ca9ba450556fda2e823143fc02ff4b382fd99e9043a075ca0aba3d8a6864
W=$(mktemp -d)
python -m scripts.build_r37_structure verify --output "$O/ledger" --commit-sha256 "$L" --workers 6
python -m scripts.r37_structure_proposal_audit --inventory "$O/sources.json" --inventory-sha256 "$I" \
  --detections "$O/detections" --detections-sha256 "$D" \
  --tables "$O/tables" --tables-sha256 "$T" --output "$W/proposals.json"
cmp "$B/proposals.json" "$W/proposals.json"
python -m scripts.audit_r37_structure --root "$O" --commit-sha256 "$L" \
  --proposal "$W/proposals.json" --proposal-sha256 "$P" --reviews "$B/reviews" \
  --reference-sha256 "$R" --workers 6 --output "$W/results.json"
cmp "$B/results.json" "$W/results.json"
```

The source inventory byte hash differs from its canonical content hash. Use the byte hash above for the external pin. The ledger contains the original inventory bytes, exposure map, recipe, summary and 1,870 immutable shards. The CPU verifier checks the commit, actual file hashes, verified recipe and exposure, document identities, primary frame and partition invariants and recomputed summary. An existing output is verified against its transaction. A clean rebuild also tests the derivations themselves. The combined audit binds the separate proposal audit and its actual files, validates the review membership and visible inputs, recomputes both panels, scores the current delivery reader and publishes aggregate results. The archived results SHA-256 is `39f78d57374b76d13a95d2616690d50fa221bf663c6a34509a9721f0b4462bee`.

### Regenerate the measurements

For the page detectors use `PY5` with Transformers 5.15.0. For the table model use `PY4` with Transformers 4.57.6 and huggingface-hub 0.36.2. Both used PyTorch 2.13.0+cu130, torchvision 0.28.0+cu130, safetensors 0.8.0, OpenCV 4.10.0, Pillow 12.3.0 and an RTX 4090. Point `PP`, `HERON` and `TATR` to the original snapshot directories. The table processor uses a bicubic resize to longest edge 1,000, disables internal resizing and processes one crop per forward pass. Detector batches contain four pages.

```bash
set -eu
O=$(mktemp -d)
python -m scripts.audit_r37_flow_sources --workers 8 --out "$O/sources.json"
python -m scripts.build_r37_structure build --inventory "$O/sources.json" \
  --inventory-sha256 "$I" --output "$O/ledger" --workers 6
"$PY5" -m scripts.r37_structure_proposals --pp-model "$PP" --heron-model "$HERON" \
  --inventory "$O/sources.json" --inventory-sha256 "$I" --device cuda --output "$O/detections"
"$PY4" -m scripts.r37_structure_proposals_tables --tatr-model "$TATR" \
  --inventory "$O/sources.json" --inventory-sha256 "$I" --device cuda \
  --detections "$O/detections" --output "$O/tables"
sha256sum "$O/ledger/_COMMIT.json" "$O/detections/manifest.json" "$O/tables/manifest.json"
```

Reuse the environment and inventory pin from the previous block. Compare all receipts to the recorded values before calling the verification commands. If anything differs, keep the new run separate and investigate the origin, input identities and actual membership differences. A changed reader or proposal recipe requires a separate result. Never replace the earlier pins merely to make a comparison pass.

### Recreate or inspect the blind review

`scripts.r37_structure_panels.panels` reconstructs document order and the schedule key from verified `sources.json` and `groups.json`. Keep the key separate from reviewers. For routine pages use zero-based document number within `representative`, then zero-based page. The natural record reviews flatten those pairs in that order. The challenge uses the index in `stress`. Give structural reviewers the raster and native array of `[index, box, text]`. Give a separate reader only complete retained rows with their original indices and geometry. No target, role tags or detector results. Only the ledger-backed scoring program restores the private keys. Unknowns use `uncertain` indices and an unresolved carry uses JSON null. Historical role predictions should never be copied into a reviewed answer.

The filenames `structA`, `structB`, `structFinal` and `reader` cover the routine delivery, equipment mention, carry and terms tasks. `naturalA`, `naturalB`, `naturalFinal` and `naturalReader` cover routine equipment records. `reviewerA`, `reviewerB`, `adjudicated` and `scheduleReader` cover the dedicated schedule challenge. Each has a JSON extension. The panel bundles retain the first answers alongside the adjudicated ones. A new review requires a separate reference manifest and result, with fresh blind readers if measuring agreement. The stored reference replay repeats scoring, not the cognitive work of review.

For a minimal numeric sanity check without private sources, use the following from the root after checksum verification.

```python
import json
from pathlib import Path

base = Path("docs/r37-structural-reconstruction-20261220")
run = json.loads((base / "results.json").read_text())
obs = run["observations"]["all"]
assert obs["regions"] == sum(obs[k] for k in ("encoder_complete", "encoder_empty", "encoder_page_cut"))
assert obs["regions"] == sum(obs[k] for k in ("in_cell", "ambiguous", "unassigned", "blank"))
for name, review in (("schedules", "adjudicated"), ("routine_schedules", "naturalFinal")):
    panel = run[name]
    rows = json.loads((base / "reviews" / (review + ".json")).read_text())
    groups = [g for page in rows for g in page["groups"]]
    totals = panel["adjudicated"]
    assert totals["records"] == len(groups)
    assert totals["pairs"] == sum(bool(g["weight"]) and set(g["id"]).isdisjoint(g["weight"]) for g in groups)
    for arm in ("topology", "union_all", "union_with_topology"):
        categories = panel["composition"][arm]
        assert sum(categories.values()) == len(groups)
        assert categories["present"] == totals["arms"][arm]["exact"]
    assert all(set(g["id"] + g["weight"]) <= set(g["members"]) for g in groups)
assert run["training_authorized"] is False
```
