# Donor readiness, binding evidence and shipment compatibility

[Main findings](../r38-where-synthesis-differs-and-donor-refresh-2026-12-26.md) · [Evidence and replay](replay.md) · [Revised membership and repeated checks](bank.md)

The detailed counts below refer to the first feasibility draw. The revised register replaces 15 donors, including five direct examples.

**Recompile from the native observations and reviewed owner maps. Preserve the old catalog and its outputs for controls.** All 200 source bills have recoverable observations. Only 141 have reviewed native synthesis templates. The other 59 have substantial privacy work already done. They need a first inventory of how to fill the form. Even for the 141, inventorying printed facts is a separate task from finding a set of replaceable characters.

## Exactly which sources and pages

I joined the preselected 200-source register to the R30 native source bank and the current original-paper ledger by original PDF SHA-256. I recomputed every native source fingerprint. For every primary occurrence I read the exact byte range and verified its record digest, source, physical page and raster link. I compared dimensions and every ordered OCR line string and four-coordinate box to the corresponding original R30 Paddle observation. The source rows and edited training examples are distinct data products.

| Quantity | Current native templates | No active template | Total |
|---|---:|---:|---:|
| Original bills | 141 | 59 | 200 |
| Development / known-form lane | 35 / 106 | 19 / 40 | 54 / 146 |
| Exact primary page observations | 267 | 124 | 391 |
| Legal occurrences for sequence only | 2 | 1 | 3 |
| Original privacy-plan edit entries | 2,459 | 1,180 | 3,639 |
| Staged-real records with matching source fingerprint | 133 | 59 | 192 |
| Staged proof entries with all source slices exact | 3,460 | 1,619 | 5,079 |
| Direct real candidates from the selected 53 | 35 | 18 | 53 |

All 391 primary observations agree exactly. The other three occurrences must retain their true sequence positions without being counted as additional independent OCR. The 53 real candidates span 102 matching primary pages and one repeat. Their 35 template members include five development and 30 known-form sources. Their 18 other members include seven development and 11 known-form sources. There are 51 staged-real records and two separately pinned privacy references in the 53. Their template members produced 712 of the 3,355 historical template rows. Direct labels for 53 can therefore inform some template work, but those sources would cover only part of the template bank.

The ledger is consistent with the legacy active-template flag on all 200. I inspected 184 catalog files under `artifacts/synthesis-templates/mpci-bl-v7-paddle-reviewed` with a union of 456 template IDs. No additional member of the 59 appeared there or as an R30 full-rebase transfer under its source ID. This is a scoped inventory. A draft held elsewhere could still contain useful work. These 59 should remain in the project. Lack of a prior approved fill path gives no evidence that their pages are poor.

## Binding and replay checks

The R34 manifest's R32 catalog loaded all 141 through `src/document_ocr/synthesis/paddle_templates.py`, lines 42–64 and 88–167. This verifies pins, source and transfer identity, native fingerprints, selectors, case regions and applicable package-owner checks. One family has the explicit single-row package restriction. Eight reviewed replacement-span privacy references also pass their hash checks. The remaining 133 use reviewed native owners. All 200 old privacy plans are marked reviewed with empty hold lists. The stage records still say that final text, privacy and template readback are required. No blanket release permission or new R35 certification follows from either status.

* Every one of 13,918 source byte intervals reproduces its expected source text. All 11,899 supplied native spans match the exact region substring. The native owner map and the sampling byte stream use different coordinates. Preserve both when migrating.
* Initial slot statuses are 10,503 exact measured candidates, 556 unique-literal candidates needing role review and 2,859 ambiguous or unmatched entries with no direct spans. The base transfer objects explicitly record proposal status. The effective template includes the overlays. All 141 have overrides, 137 have extras, 58 require new reviewed wording, 27 have physical groups, 27 derive targets from source spans, 25 have target sets, 24 have copies and 17 have removals. These overlap. Discarding all 2,859 entries or accepting all as verified would both be errors. Resolve each occurrence through the actual override, fragment, absence and owner chain in `paddle_render.py` lines 1941–2231.
* All 3,355 R34 template descendants of these 141 parents have matching candidate, rendered and catalog file hashes. All 1,344 recorded wording hashes match. Every candidate source hash agrees with the current catalog's sampling source. Only 284 of the 3,355 carry that exact R32 catalog hash. The other 3,071 pin different catalogs.
* I replayed the first descendant per source in released file order using its own candidate and wording receipt and today's native catalog. Of 141, 140 rendered, 133 reproduced the archived intermediate proof, 55 reproduced the exact intermediate target, 31 reproduced its page arrays and just 15 reproduced both pages and target exactly. All 140 targets agree after case folding. One guard against wrapping a standalone numeric scalar fired at `paddle_reflow.py` line 56. Inspect its actual writable boundary before changing width. All 35 overlapping direct candidates rendered, eight with exact page arrays and 17 with exact target. These controls compare intermediate outputs before later dataset transformations. They do not certify new fills.

There is enough evidence to retain the positional system. The replay differences are large enough to freeze archived arrays as the control and version a fresh compiler. Never silently substitute a new render for the historical observation.

## Reusable evidence for expanded labels

I scanned transfer target paths and every selected candidate's covered-target paths. The old transfers include the carrier party name in 119 parents and cargo-group marks in 41. The 3,355 candidate proofs include **zero** covered paths for document type, carrier name or code, party identifiers, marks, sealing party or any of the three compositional package axes. Handling appears in 219 candidate proofs under the historical semantics. These are counts of recorded paths. Many relevant values do exist in the inputs.

I therefore tested a second route through the actual rendered edits. I grouped owner names referring to trade IDs, ACID, marks and other roles as defined in the private probe. These software labels locate potential evidence. They are unsafe as automatic R35 labels. I compared each edit after uppercasing and retaining alphanumeric characters with the similarly normalized final OCR in native order. I required six or more characters for this diagnostic to reduce short accidental matches. Shorter values remain reviewable. The count unit is an edit occurrence, including repetitions.

| Legacy edit signal | Descendant bills with a tagged edit of any length | Parents | Edits ≥6 | Located on linked page | Located there and absent from cover |
|---|---:|---:|---:|---:|---:|
| Tax, VAT, exporter, importer or related ID | 2,869 | 114 | 7,794 | 7,794 | 955 |
| ACID-related reference | 2,777 | 113 | 3,315 | 3,315 | 779 |
| Cargo-group marks | 614 | 29 | 923 | 761 | 261 |

For the first line the 955 later-only values occur in 618 bills from just 20 parents. For marks the 261 occur in 96 bills from four parents. A whole-page normalized hit can cross region boundaries or match a repetition. The marks lookup finds 783/923 somewhere in the document. The other 140 require tracing composition and ordering. These are neither proven losses nor evidence that a replacement is a valid package mark.

**There is a specific trap in the old customs-reference labels.** In 2,707 descendants from 109 parents both an identifier-like and an ACID-related owner occur. The older auxiliary policy explicitly allows fictional generic references and replacement of national-system captions as the route changes. See `src/document_ocr/synthesis/curated_auxiliary.py` lines 1–9 and 788–815. The source owner's name can survive after the printed context changes.

I checked the same ordinal pages before and after generation for those tagged edits. Of 2,769 owner-page events with the normalized substring ACID on the original page, 2,424 lose that cue in the released descendant. Of 3,125 events with an ID-like owner and a tax or registration cue in the defined search vocabulary, 571 lose all those cues. The full-page test cannot associate a caption with a particular value. It demonstrates why the old owner name cannot decide how an extractor should interpret a new surface. Even a surviving number needs a check of the actual caption, party and jurisdiction.

Use these links to supply DeepSeek with focused crops and neighboring evidence. Ask for the role, person or entity actually named, identifier type, exact string, qualifying caption, page and region evidence, or explicit ambiguity. Reconcile every repeated mention. Preserve a separate shipment-reference class. Require the exact printed SCAC cue, seal attribution and marks context described by the current policy. The candidate must be checked against the final observed version. Never pair the original unredacted shipment with a historical anonymized answer.

## Which shipments can these templates support?

The 3,355 descendants span 3–97 examples per parent. Within a parent, page count, equipment count, the party-role presence pattern including notify count, negotiability, booking presence, number of originals, service-mode object and the sorted counts of seals per equipment **never varied**, including missing values. Conversely, 124 parents varied package row counts. Every one of 77 parents with booking labels varied its booking value. Party and goods objects varied on all 141. There is substantial value variety with much less structural variation.

I treated those observed combinations as the existing demonstrated repertoire. For each of 1,488 accepted C bills I asked whether at least one of the historical shapes meets the criteria below. Then I computed an integer maximum flow with source → template capacity, template → compatible demand group edges and demand group → sink counts. The five-use limit is a sensitivity test near the mean 641/141. It is not a quality rule. Each current shipment can be counted at most once. Shapes do not account for text length, extra R35 roles, privacy, fit or correctness. Unsupported shapes may become possible after recompilation.

| Cumulative matching requirement | C bills with a match, no reuse limit | Maximum with five uses per parent | Maximum with five uses if 59 additional real shapes could each be compiled |
|---|---:|---:|---:|
| Exact pages and equipment count | 1,214 | 702 | 908 |
| Plus package rows per goods item | 1,213 | 701 | — |
| Plus shipper, consignee, delivery agent, forwarding agent and consolidator presence and notify count | 910 | 585 | 692 |
| Plus negotiability | 845 | 568 | 672 |
| Plus booking presence | 647 | 461 | 554 |
| Plus exact original count or absence | 392 | 334 | 408 |
| Plus exact service mode | 83 | 83 | 104 |
| Plus sorted seal counts by equipment | 64 | 64 | 84 |

The last column uses the archived real target of each non-template source as one hypothetical shape. It provides no guarantee of compilation. Because matching requirements are cumulative, a row difference is conditional on the previous constraints. One historical template parent consistently supplied two units in synthetic fills despite one in its real target. The experiment uses actual historical descendants for all 141 active parents.

A useful alternative retains the full last-row shape but permits changes to the printed number of originals and service values within the same service subfields, preserving presence. This increases the unrestricted count from 64 to 197, or 235 with the 59 hypothetical additions. Preserving only the presence of the whole service object as well as that of originals gives 348 or 406. These are scenarios to test by regenerating every linked occurrence, conditional clause and code. They do not authorize a target-only substitution. The assignment constraint already binds well before typography. Randomly taking 641 fixed C shipments and trying to force them onto historical templates is a poor default.

## Recompilation plan

1. **Keep the native substrate.** Freeze each source fingerprint, page occurrence and role, line index, original box, native order, baseline region clusters, transfer selectors and all overlays. Preserve historical proof and edited observation as immutable controls. For each of the 59, start from its verified native pages and its own staged privacy-map spans. They need semantic and physical grouping before synthetic use.
2. **Compile a checked fact and occurrence inventory.** Distinguish public static print, form-specific choices, shipment variables, repeated references, overlays, deliberate non-target material and private spans. Resolve edits after applying the full selector chain. Keep source byte intervals, native character spans and final generated coordinates in separate fields. Include title, issuing principal and signature, booking and trade references, marks, seal ownership, package descriptions, gross versus net, handling and quantity totals. Review headings, blank values and legal distractors as well as populated spans.
3. **Separate fixed from editable conventions by demonstration.** Test an alternative booking, original count, service expression, negotiability and equipment/party pattern on the same form only where the actual captions, checkboxes, conditional wording and writable area support them. Change every linked occurrence. Confirm fit, line order, repeated values and table relationships through the final tokenizer. Record successful combinations jointly. Leave incompatible forms usable for their demonstrated scope.
4. **Preserve the comparison.** Keep native region reflow for the historical observation arm. Jinja can serialize a separately validated document representation for an HTML and Paddle comparison. It cannot infer missing owners, recover writable space from observed ink, preserve historical segmentation or enforce occurrences on its own. For a layout-only test, use reviewed blank-form geometry and the same modern Clerk, renderer and OCR on both sides.
5. **Choose demand before measuring extraction.** Build compatible shipment-to-form edges without inspecting KIE scores. Use the same accepted facts on both sides where measuring presentation effects. Report unmatched demands by reason. For the historical-recipe benchmark, sample current-policy shipments within verified form capacity and match branch and shipment margins across arms. Report every departure from the historical distribution. Recheck all privacy and semantic evidence independently for the final payload, including unintended omissions, surviving identifiers, labels after clipping and conflicting ownership.

## Private replay

Run from the repository root with the training interpreter, repository root, src, scripts and synthesis dependencies on PYTHONPATH. Set Z to a private donor work directory under the same parent as the root directory containing `anchor53.jsonl`. Y is the previous private R34v2 audit checkpoint. CAT is `artifacts/synthesis-campaigns/r32-20261128`, G is `data/corpora/r37-generator-rebuild-20261222`, T is `data/curated/mpci-bl-r34-paddle-spatial-v1`, C is `artifacts/flow_v8/stage3_phase5_r35_1488` and X is `artifacts/flow_v8`. The draw digest is asserted in `local.py`. Use a private copy and restrict file permissions before running. The probes write intermediate manifests with local IDs and provenance. Do not publish those intermediates.

Run `desc.py`, `native.py`, `tab.py`, `controls.py`, `owners.py`, `release.py`, `cues.py`, `evidence.py`, `capacity.py` and `margins.py` in order. The role search in `owners.py` groups historical metadata only. The substring searches in `cues.py` are broad diagnostics. No regular expression produces an answer or acceptance decision. The preserved logs contain the complete sensitivity results including one-, two-, five- and ten-use variants. This study made no model service calls, training changes or corpus writes.
