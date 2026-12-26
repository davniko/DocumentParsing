# Native donor branch of the updated R34v2 comparison

## What the branch supplies

The frozen native-template pool contains **1,477 distinct recompiled shipments** from **74 donor documents**. The preassigned native subset contains 641 shipments. The other 836 are disjoint candidates for the later layout branches. Only a separate, successful placement and final benchmark audit can turn a reserve candidate into a comparison example. Adding all 836 to a count that already includes their layout variants would double count shipments.

This is a historical-recipe comparator. It reuses original *synthetic* shipment draws and reviewed native OCR templates. The current compiler reapplies each draw to its original source. No newly generated voyage, carrier or address was pasted into a fixed text string. We did not re-OCR rasterized synthetic pages. The reviewed real-document branch, downstream page placement, cross-arm exclusion tests, tokenizer admission and extractor training have separate responsibilities. Neither a higher extraction score nor comprehensive human verification follows from this branch audit.

| Processing boundary | Shipments | Distinct donors |
|---|---:|---:|
| Fenced register | — | 200 |
| Historical native draws found | 3,491 | 143 |
| Current catalog replay succeeded | 3,358 | 143 |
| Projected targets with full diagnostics | 2,442 | 105 |
| After all native review and qualification checks | 1,477 | 74 |
| Native subset | 641 | 74 |
| Disjoint reserve before placement | 836 | 57 |

The 57 fenced documents without active native descendants supply no samples in this branch. Some may participate elsewhere. The 74 surviving native donors are a selection from the 143. This is a material survivorship constraint on the baseline.

## Provenance and processing

1. **Find the actual draws.** `scripts/r38_baseline/native_render.py` checks the fenced register digest, unique source identities, unique historical child IDs and the released raw-text hash. It streams the historical native training file, using its source identifiers and retaining the evidence pins, original target and text hash. No validation or external examples are read by this indexing step.
2. **Recompile.** Verify the historical candidate, prior render, source catalog and wording receipts where present. Use the campaign catalog recorded by the dataset manifest. `PaddleTemplateCatalog.render` in `src/document_ocr/synthesis/paddle_templates.py` calls the actual native renderer, source-casing and view validation logic, source conservation checks and relation checks. The recorded privacy mechanism on each source is mandatory. For 617 native children this used reviewed native owners, including the private-lexeme and new-ownership checks. The remaining 24 used reviewed replacement-span residue checks. The corresponding pool counts are 1,418 and 59. These checks do not certify every static agency address or operational term. Evidence files contain private originals and stay in the restricted checkpoint.
3. **Project to the current task.** `native_projection.py` migrates the replay's actual values, rejecting changed bill identities and an unknown release-only field. It restores the reviewed release additions to booking number, original count and service mode where they are absent from the render. Booking and bill references must remain visible. The current R35 direct task canonicalizes the result. The old and new targets are separate objects. The actual released target and source proof remain available for audit.
4. **Apply independent source reviews.** The private family maps cover all 143 source IDs. Only the matching native proof owner and reviewed source spans can provide an edited issuer, ID or shipping mark. Where a legacy owner suffix used byte offsets, a moved offset is accepted only if the underlying owner identity and complete spans select one unique alternative. Blank values, changed spans, a missing owner, an unknown title, an unresolved form, a reference-only party and a contradictory prefix are rejection conditions.
5. **Validate the observation.** `native_stage.py` runs the deterministic R35 gate with the pinned country registry, post-OCR evidence checks, verbatim and contradiction checks, business plausibility checks and synthetic relation checks. It stores raw findings, including warnings. Eligible records require either no remaining finding or a positive, issue-specific observation. `native_review.py`, `native_select.py`, `native_dates.py`, `native_freight.py`, `native_units.py`, `native_units_gross.py` and `layout_evidence.py` retain the corresponding evidence. The final leaf audit is run on otherwise eligible records. Recognized paired date forms also undergo column and role matching even if the global text search passed.
6. **Allocate.** The selector checks task and text digests, duplicate document IDs, text digests and normalized bill numbers. It ranks children using the SHA-256 of seed and child identity, and ranks sources independently in the same manner. One child per source is taken in each round until quota or exhaustion. Stable file order follows the family archive. The private decisions file carries the separate priority order. Every admitted row has `documentId`, `sourceDocumentId`, `pages`, `joinedRawText`, `joinedRawTextSha256` and `target`. This branch preserves the historical child identity, so its outputs must never be treated as independent of the historical training set.

The projected native subset has **1,236 pages and 107,853 OCR regions**. For 178 of 641 the rendered raw text still matches the historical hash. The other 463 have a different raw-text hash, so using the historical string as evidence for those targets would be incorrect. Across the complete 1,477, the corresponding unchanged and changed counts are 408 and 1,069. Every accepted page stream was independently reserialized with the native serializer. All resulting strings and hashes matched. All 3,190 pool equipment identifiers occur under alphanumeric normalization, including all 1,232 in the native subset. This occurrence check complements the equipment and placement evidence checks.

## What changed in the labels

- **Titles, parties and transport.** The source-level review distinguishes a named carrier from a signatory or agent and requires the appropriate explicit code disclosure. It maps ID captions to their actual owner, retains approved value prefixes and excludes duplicated generic renderings of the same specific ID. Reviewed conflicting exporter-country declarations cannot alone support a shipper identifier. A 19-digit numeric shipment reference cannot become a party ID. A stacked notify block can rebut an apparent consignee ownership swap only with both headings, full notify name, actual ID caption and a contiguous column. An explicit company-registration type immediately preceding a generic exporter ID can establish the more specific type. Printed spelling and legal form are preserved. In the native subset 53 issuer bindings required the split-column text witness. Of those, 39 also needed a second receipt against the general verifier.
- **Locality and case.** R35 requires the country to be printed with the relevant location. A country in an unrelated agent block, issue stamp, contact or other route field does not fill a bare port. A continuation must be tied to the correct field. The independent location reviews included 1,219 initial edits, 5 direct-case edits and 28 wrapped-text case edits. One further reviewed cargo description explicitly ended with a made-in disclosure across two lines. Its origin was added only on matching the terminal wording in both the target and the assembled OCR. All 1,253 reviews specify source, child, exact path and old value. In the native subset the pass removed 111 unsupported locality-country bindings and corrected 104 printed place-name readings. These 215 edits affected 169 documents. The general literal-case pass separately recorded 1,326 changes on the native subset.
- **Goods.** The category projection enumerates the mapping from historical package categories to family, material and qualifier axes. Unknown categories are held. Reviewed bulk wording is normalized only with the printed token. HS digit sequences lose the documented separators and are deduplicated in order. A seal number moves to a structured seal entry. The sealing party is supported only by an explicit adjacent issuer label. Reviewed physical handling survives. Transit, payment, discharge cost, notification and similar commercial instructions are excluded. Twenty nonphysical handling edits were recorded in the native subset. Unreviewed historical handling patterns are held.
- **Shipment counts.** The R35 declared-totals rule and the split-placement rule in `src/document_ocr/labeling_agents/r35_validation_gold.py` require both a link to the equipment and an actual printed scalar for any stated allocation. An earlier check could allow the sum of several declared package counts to appear on a singleton placement even when the sum was never printed. It could also find a coincidentally equal volume, equipment height or carton sequence number. The separate quantity review covered 376 combined singleton cases and 86 single-count disputes. It identified 319 unprinted sums to omit and 57 separately printed totals to retain. The other 86 had printed single-count support. All 462 reviews were checked against child ID, source, prior quantity and text digest before the separate source and destination holds. Region references receive text hashes. In the 641 selected children, 92 unprinted sums were removed, 16 combined counts and 17 single counts retained under these receipts. Equipment links and the individual package declarations survive. No computed total was inserted by this pass.
- **Marks.** A verified mark owner is resolved to the actual physical fragments after reflow. Bare identifiers outside a verified mark block are insufficient. The review distinguishes printed no-mark declarations, actual stencils and references, vehicle identification marks, conditional declarations and separate party contact information. Multiple components of a recognized whole printed line do not produce duplicate target lines. The finished native subset supplies 391 mark lines on 289 bills. A source containing just one chassis number is not used to teach a list of multiple vehicles.

## Defects seen directly in the source documents

Numbers below are **zero-based private panel ordinals**, sorted by source ID. They allow internal inspection without publishing shipment text. The PDF checks used the actual local source page rendered through PDFium. Native proof spans and original PP-OCRv6 boxes located the area. A source image can establish what a region means, but cannot supply a missing value to a synthetic OCR target.

- **Panel 15.** A three-letter OCR token treated as a dynamic shipping mark was the middle of a diagonal verification watermark. Other content interpreted as a mark was a free-zone destination declaration. The 14 otherwise eligible descendants were withheld.
- **Panel 22.** The original marks column contains carton series with a large real carton shipment. The synthetic children retained 76–78 mark lines regardless of whether the replacement cargo had a tiny number of coils or bulk units. In the provisional pool 34 children supplied 2,609 out of 3,660 mark lines. They were withheld as a family. Keeping their quantities while discarding only the labels would still leave contradictory OCR.
- **Panels 20, 39 and 114.** Source chassis entries genuinely occur under the marks heading. Seventeen otherwise eligible vehicle shipments associated multiple vehicles with that sole mark and were withheld. The direct-source comparison also preserved legitimate no-mark and per-package series examples.
- **Panels 36 and 113.** A free-zone line naming the actual destination is in a combined cargo and regulatory declaration sequence. It is not independently identified as a stencil. Remove the shipping-mark interpretation without erasing the printed line. In panels 97 and 125 the repeated locality is embedded in an address and contact block. The independent mark claim was removed.
- **Panel 47.** A city and country in an export-office stamp on the rider are separate from the cover's issue-locality field. The country cannot be transferred into that field solely because the two cities agree.
- **Panels 92 and 140.** The former has mixed equipment sizes listed in aggregate with no reliable row-by-row assignment. The latter retains a discharge agency and contact specific to a different destination. These source-level concerns survive even when a mass or unit verifier succeeds.
- **Destination checks.** The full replay scan found declarations specific to an Egyptian shipment, a mandatory Egyptian registration, particular customs law or handling at Port Said on unrelated routes. These were withheld. Conditional clauses and carrier offices in payment or fee tables were considered separately. The one Egypt-labelled agency disclosure on the matched Hurghada route was distinguishable from the mismatches. The code names the one verified Egyptian discharge on the registration-mandate variant in this frozen campaign. That is a scoped qualification rule for this archival panel. It is not a general port-country registry.

## Physical fit and false positives

An independent comparison against the native source boxes found adjacent variable fields running into one another after fitting. A commodity line could completely contain its much shorter HS-code line. Long vessel names could cover a voyage suffix. A union-area overlap threshold of 0.30 missed cases where the smaller entry was almost fully occluded. Matching solely on surviving text also misclassified inherited export stamps as new collisions.

The final pass matches the actual geometry fragments by text and rectangle on edited pages. It measures the horizontal intersection as a fraction of the narrower width and vertical intersection as a fraction of the shorter height. The diagnostic thresholds of 20% and 80% respectively target substantial overlap on the same baseline. They are operational cutoffs on these documents. Pixel-level typographic fit remains unverified. Untouched terms sheets may lack a reflow ledger. Every source page with a replaced span must be covered. Seventeen source-specific page and literal hashes record reviewed overprints such as existing watermark fragments or signature graphics. They cannot excuse a collision between independently filled blocks.

Of the preceding 1,548 otherwise eligible children, 71 were removed by the physical screen. Sixty-four involve two edited blocks. The remaining seven involve a shipper heading or continuation marker. By family the losses were 28, 12, 9, 7, 7, 6 and 2 in panels 1, 36, 108, 80, 128, 101 and 100. Separate from that pass, 26 documents with 27 single-unit package qualifiers paired with counts above one were withheld for this benchmark. The literal wording may be recoverable. The NF and NG distinction makes the quantity semantics ambiguous. The audit keeps the transcription and the hold instead of silently assigning a new qualifier.

## Remaining labels and evidence in the frozen subset

The first pair of count columns uses documents unless explicitly identified as entries. The pool includes the native subset.

| Field or stratum | Native | Eligible pool |
|---|---:|---:|
| Bills of lading / sea waybills | 416 / 225 | 982 / 495 |
| One / two / three / four pages | 157 / 383 / 91 / 10 | 389 / 814 / 256 / 18 |
| Carrier name / carrier code | 641 / 281 | 1,477 / 548 |
| Vessel / voyage | 641 / 632 | 1,477 / 1,465 |
| Shipper / consignee / notify | 641 / 632 / 613 | 1,477 / 1,430 / 1,409 |
| Delivery agent / forwarding agent | 198 / 15 | 462 / 46 |
| At least one typed party ID | 612 | 1,435 |
| Individual party IDs | 1,531 | 3,604 |
| Booking number / master bill reference | 436 / 7 | 863 / 7 |
| Original count / service mode | 426 / 544 | 998 / 1,330 |
| Issue date / shipped-on-board date | 483 / 485 | 1,120 / 1,112 |
| Port of loading and port of discharge | 641 | 1,477 |
| Receipt / delivery places | 261 / 197 | 573 / 470 |
| Transshipment / final destination | 9 / 25 | 47 / 38 |
| Freight | 632 | 1,456 |
| Zero / one / multiple equipment identifiers | 40 / 386 / 215 | 79 / 874 / 524 |
| Equipment entries / sized entries | 1,232 / 1,223 | 3,190 / 3,169 |
| Seal entries / stated sealing parties | 1,242 / 157 | 3,264 / 312 |
| Temperature setpoint entries | 28 | 151 |
| Gross weight / net weight / volume | 641 / 54 / 422 | 1,477 / 195 / 886 |
| HS code / origin / handling / dangerous goods | 262 / 28 / 30 / 14 | 738 / 79 / 129 / 65 |
| Shipping marks / mark lines | 289 / 391 | 662 / 913 |

The 1,531 native party identifiers divide into 708 consignee, 636 shipper, 180 notify and 7 delivery-agent entries. Their type counts are 713 importer/exporter registrations, 448 tax identification numbers, 210 VAT numbers, 143 commercial registrations, 10 tax registrations and 7 other identifiers. The pool has no vessel IMO or verified gross mass targets. Broad keyword searches found multimodal wording, hazard-class references and VGM disclaimers. They do not establish a vessel IMO number or a declared VGM. Empty transshipment, booking and service prompts similarly do not authorize a target.

The deterministic and observation diagnostics were clean without supplemental receipts on 413 native rows. The other 228 have 344 positive receipts in total. These include 62 corroborated port columns, 60 joint quantity/weight/volume rows, 56 dedicated original-count cells, 39 carrier-column matches, 28 headed date readings, 20 explicit prepaid statements with ancillary charge grids, 19 notify-ID relationships, 17 single-container totals, 13 aligned gross/volume/net grids, 11 company registration types, 10 tare/measurement columns and 9 explicitly headed decimal-comma gross totals. Several can occur on one row. A receipt only resolves its identified finding. In particular a visible number elsewhere on the page cannot clear a role swap, and two role-specific date witnesses are required on the recognized paired forms.

## Attrition and interpretation

The 133 failed catalog replays split into 86 missing reviewed receipts for new linguistic owners and 47 cases where a numeric scalar would have to wrap outside its measured space. Of 3,358 renders, 916 were held before diagnostics. The first reason was a marks or source-layout review hold in 256, an Egyptian declaration or handling conflict in 310, a title or party-family hold in 98, an unreviewed singleton sum in 76, a missing bill witness in 58, a missing owner in 56, a compound mark in 31, a chassis scope issue in 18, a 19-digit shipment number misfit in 11 and an unresolved handling instruction in 2.

A further 965 projected children were held after diagnostics. Reasons overlap. Among these were 200 children with unwitnessed equipment size or type, 158 with a verbatim mismatch, 144 with a stale page counter, 123 with unwitnessed originals, 122 missing a net-weight cue, 120 missing a required measure unit, 112 missing explicit load mode, and 108 implicated in the final physical screen. Seventy-one of those 108 had otherwise passed. The private ledger preserves every source hold or set of outstanding findings. These are counts of qualification failures and do not estimate the error rate of every excluded shipment.

The source balance by identity is good within the admitted set, with one to ten selected children per donor. The inverse concentration `1 / sum((n_i / N)^2)` is **69.25 equivalent equally weighted donor identities** in the native subset, versus 43.63 across the pool before balanced selection. This statistic measures concentration. It cannot establish how many statistically independent observations exist. The subset contains only 28 distinct printed carrier strings and 16 of the 57 linked isolation groups in the register. One broad linkage group supplies 55 donor identities and 466 of the 641 children. The register's generator provenance lanes contribute 543 known-form and 98 development children. These lanes describe prior generator usage, independent of the KIE evaluation split. Source diversity cannot be inferred by counting rendered descendants.

The template recipe still places 19-digit distractors on 631 of 641 native examples, usually as generic import references. Forty contain an Egyptian carrier-office string and 23 retain conditional destination tariff language. These survived the distinction between an office or conditional clause and a contradictory shipment declaration. Forty-seven have only the explicit numbered FCL endorsement for their full-load target. We interpreted the separate, selectively numbered endorsement as a shipment declaration. Generic legal language alone was insufficient. This interpretation, mixed route coverage, static office phrases, reuse of shipment layouts and sparse fields are material limitations. A score difference against a fully synthetic recipe would combine these effects with geometry and evidence quality.

## Reproduction and verifications

The private directory uses `frozen` for the native archive, `s10` for the projection and `all10` for allocation. The reviewed inputs are local artifacts, with no claim of human certification. The input files are `form4.jsonl`, `marks10.jsonl`, `placements6.jsonl` and `locations9.jsonl`. The selection manifest and chain of preceding manifests contain their SHA-256 digests, all parent candidate and readback file digests, the archive digests and register pin. `all10-family.tsv` supplies the count funnel for every active source. `all10/decisions.jsonl` includes the source and render fingerprint, current content and target digests, changes, diagnostics and individual proofs. `frozen/failures` contains the separate failures before reflow.

Run with an isolated output directory and private umask from the repository root. `D` points to the immutable donor checkpoint, `REGISTER` to the fenced register, `OUT` to a new private destination and `PY` to the training interpreter with the repository and synthesis dependencies on its Python path. No network is needed for these steps.

```bash
umask 077
"$PY" -m scripts.r38_baseline.native_render \
  --dataset data/curated/mpci-bl-r34-paddle-spatial-v1 \
  --register "$REGISTER" \
  --register-sha256 176996473225b74320d7a9346ea7b6744154410c1cd74ab409b23227b3de6795 \
  --output "$OUT/frozen" --workers 3
"$PY" -m scripts.r38_baseline.native_stage \
  --archive "$OUT/frozen" --forms "$D/form4.jsonl" --marks "$D/marks10.jsonl" \
  --placements "$D/placements6.jsonl" --locations "$D/locations9.jsonl" \
  --output "$OUT/s10" --workers 3
"$PY" -m scripts.r38_baseline.native_select \
  --source "$OUT/s10" --output "$OUT/all10" --quota 641 --seed 20261226
"$PY" -m pytest -q -p no:cacheprovider tests/test_r38_baseline_native*.py
```

All 46 tests in the native test selection passed. The five core native scripts and their central test file passed Ruff. Independent catalog runs gave identical SHA-256 for all 572 corresponding archive files across 143 parents. The replay run with three workers took 147.51 seconds, with a maximum per-process RSS reported by GNU time of 194,008 KiB. On the same frozen archive, projection took 58.63 seconds with one worker and 24.82 seconds with three, a 2.36× observed speedup. Maximum per-process RSS was 180,220 and 178,636 KiB respectively. The three-worker projection was followed by the serial selection in 10.22 seconds, maximum reported RSS 207,140 KiB. These are observed local runtimes with concurrent workloads and cache effects. RSS is not a sum of the worker processes. This work adds dataset preparation steps outside the training and inference hot paths.

The single-worker control and a separate run under a different Python hash seed reproduced the same 286 projection/readback artifacts and all four output files. The selected native JSONL SHA-256 is `cfb660bdd494b40f8655448443c62cd1c6c70a4b96f96c2b4550b15f553e6735`. The full eligible pool SHA-256 is `8d2b4133c5d71aa988a1a85433d7a5a3de5145074be83e5f2863c65ff7f19692`.

These counts and pins refer to the unmodified native staging branch. Later branch assembly, exposure filtering, benchmark isolation and input-length validation may further restrict what is used. No extractor was fitted by this pass.
