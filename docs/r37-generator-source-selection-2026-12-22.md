# R37 generator corpus · Selection for annotation

22 December 2026 · Bills of lading and sea waybills

**23 December follow-up.** The [V7 supervision readiness audit](r37-v7-supervision-readiness-2026-12-23.md) updates the labeling plan and component names in §5. It leaves the selection and permissions unchanged.

**Source review is closed for this snapshot.** Begin whole-bill label reconstruction with **2,102 candidate bills**. Keep **273 other starts** for work on visible pages only. **20 files** can supply fixed print only. There are **zero new training approvals**. No example has been certified as a complete, correctly labeled bill by this selection.

The [previous source review](r37-generator-source-quality-2026-12-22.md) had classified the difficult cases. Some decisions still depended on completeness, commercial provenance or isolation. This pass resolves what can be used *now*. A case can be closed for this release even if nobody can establish which revision was issued or recover a missing page. Such uncertainty limits use. No further pass over the same holds is required to start labeling.

The working directory is `data/corpora/r37-generator-rebuild-20261222/selection/`. Its **three `*_bills.jsonl` files** replace the previous ordinary refinement lists. The matching `*_pages.jsonl` files include material with narrower permissions. Follow the scope on each record. Keep all original files, observations, notes, identifiers and links private. Older releases, historical training manifests, model weights and evaluation sets are unchanged.

## 1. Accounting

A **file** is one original byte sequence, identified by SHA-256. A **start** is a proposed bill at an original page index within a file. Several bills may share one file. Bills can refer to related cargo. Two rider files supply extra pages to bills that start elsewhere. A **page occurrence** preserves a sheet's position in a bill or reference. A **primary page** has its own observation for annotation. Multiple occurrences of identical standard conditions do not warrant repeated labeling.

### What was in scope

| Inventory | Files | What happened |
|---|---:|---|
| Historical generator archive | 1,726 | Preserved the original 1,557 training and 169 validation assignments. The earlier 39 out-of-scope exclusions, ten test exclusions and one conflicting issuance hold stay out. Of 1,676 remaining files, nine had no proposed bill face. The others supplied 1,754 starts. |
| Separate comparison controls | 528 | 351 protected, 164 held and 13 hard cases. No pages selected. |
| Wider pool | 1,924 | 1,071 local and 853 already acquired upstream. The previous 747 proposed faces include 39 outside the 708 retained for adjudication. The latter include the 41 earlier group restrictions. |
| **Original inventory** | **4,178** | **3,325 local files and 853 upstream files. 9,204 indexed pages.** |

The acquisition and screening history is in the [intake](r37-generator-intake-2026-12-22.md), [recovery](r37-generator-recovery-2026-12-22.md), [resolution](r37-generator-resolution-2026-12-22.md) and [scope audit](r37-generator-maritime-scope-2026-12-22.md). This pass used the frozen inventory. It did not download another corpus, send records to an API or reread every negative document from scratch.

### Where each of the 2,462 starts went

| Historical assignment or unassigned origin | Whole-bill annotation | Page evidence only | Fixed print only | Excluded as bill | All starts |
|---|---:|---:|---:|---:|---:|
| Training | 1,435 | 120 | 0 | 38 | 1,593 |
| Validation | 133 | 24 | 0 | 4 | 161 |
| Expansion | 534 | 129 | 1 | 44 | 708 |
| **Total** | **2,102** | **273** | **1** | **86** | **2,462** |

The one fixed-print start adds two pages to 25 separately selected reference pages. Those are **27 pages from 20 files**. A specimen can be excluded as a shipment while still supplying explicitly approved background evidence. The two tables count different units.

| What can be annotated | Files supplying pages | Page occurrences | Primary pages | Nonblank native OCR lines on primary pages |
|---|---:|---:|---:|---:|
| Whole-bill candidates | 2,000 | 4,227 | 4,043 | 411,667 |
| Page evidence only | 273 | 446 | 438 | 41,468 |
| Fixed print only | 20 | 27 | 27 | 2,200 |
| **Distinct supply** | **2,292** | **4,700** | **4,508** | **455,335** |

One file contributes different starts to both the whole-bill and page-only rows. Another has two excluded starts alongside a usable bill. Filtering those files wholesale would have lost three whole-bill candidates. Of the 4,178 originals, 1,994 local and 298 upstream files supply primary pages. The other 1,886 supply none, including the comparison controls. Every original is indexed in `sources.jsonl`.

| Assignment | Whole-bill pages | Page-only pages | Fixed print | All primary pages | Nonblank lines |
|---|---:|---:|---:|---:|---:|
| Historical training | 2,764 | 207 | 7 | 2,978 | 302,248 |
| Historical validation | 214 | 41 | 0 | 255 | 29,096 |
| Expansion, unassigned | 1,065 | 190 | 20 | 1,275 | 123,991 |
| **Total** | **4,043** | **438** | **27** | **4,508** | **455,335** |

### Inside the whole-bill list

| Origin | Files holding starts | Bills | One sheet | Two sheets | Three or more | Bills with cargo continuation | Bills with terms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Historical training | 1,352 | 1,435 | 354 | 741 | 340 | 809 | 454 |
| Historical validation | 132 | 133 | 67 | 51 | 15 | 50 | 29 |
| Expansion | 514 | 534 | 167 | 225 | 142 | 308 | 112 |
| **Total** | **1,998** | **2,102** | **588** | **1,017** | **497** | **1,167** | **595** |

These are lengths of the selected sequences including repeated terms. The last two columns can overlap. The **534 expansion starts** comprise **367 local and 167 upstream**. Their 514 face files include 444 previously classed maritime, 51 classed image and 19 classed other. Two more upstream files supply linked riders. Expansion has yet to receive family assignments or a training split. Adding all 534 to training would overstate what is available.

## 2. Resolution of the named reviews

The 148 incomplete, 76 quarantined, one structural and 72 provenance starts were **297 starts from 296 files**. The 25 structural references overlap with two of those files. That gives **319 distinct originals** across the named populations. The wider provenance and completeness checks described below also overlap. The source and face indices handle this explicitly.

| Earlier category | Decision in this build |
|---|---|
| 148 incomplete or disputed | **1** restored to whole-bill review, **147** retained for visible evidence only |
| 76 quarantined | **75** excluded as bills, **1** admitted for the single verified rendered page only |
| 1 structural proposal | Excluded as a shipment. Its allowed fixed pages are in the separate reference list |
| 72 expansion starts with unresolved provenance in the ordinary queue | **71** restricted to visible page evidence, **1** restricted to fixed print. None can supply commercial truth |
| 25 possible structural references | **19** retained with explicit page indices, **6** excluded |
| 23 original-file exceptions outside the ordinary bill lists | **All excluded**. This includes the Arabic case previously marked for reconsideration |

**Reconciliation with 2,237 ordinary candidates.** Remove 72 for provenance, another 54 for newly recognized incompleteness after accounting for one overlapping case, and ten for additional relationships. Restore one numbered pair. The result is **2,102**, a net reduction of **135**. The 273 page-only starts comprise 147 former partials, 71 provenance cases, the one rendered face and 54 further incomplete starts. The 86 excluded starts comprise 75 earlier holds, the one structural proposal and ten new group restrictions.

### Completeness and revisions

Rechecked selected order, visible counters, references to continuations, repeated pages, related originals and alternative editions. One historical charter bill had the populated side numbered two and the conditions numbered one. The paired print and its repeated copies resolved the apparent missing page. The selected sequence retains a face followed by terms. No other bill was assembled by guessing a missing sheet from a similar document.

The 147 limited starts include 98 with unresolved numbering, 39 with missing content, five disputed editions, three clipped cases, one obscured case and one contradiction between the sum of equipment masses and the narrative gross. Two cropped photos include parts of other sheets. Mark the usable region before extracting any local evidence. Preserve both conflicting mentions where readable. Do not select one as authoritative or infer a negative from a missing sheet.

I also screened **all 2,237** earlier ordinary sequences for numbering, continuation language, rider counts, test markers and date anomalies. Text matches directed visual checks. They could not automatically qualify a bill. Follow-up included 69 single-sheet and 143 multi-sheet rider-field crops. The **55 extra limitations** were 35 isolated second pages, four other numbering problems, 15 references to unavailable attachments and one face declaring three riders with none present. They affect 41 historical training, 12 validation and two expansion starts. One expansion start already had a provenance restriction.

* Of 16 isolated fraction-like counters checked, 15 were printed original counts. A different footer on the remaining example identified page one of two. Treating every fraction as a page count would have removed valid cases.
* Eight forms visibly state zero riders despite matching continuation evidence. One bill has three continuation sheets for a single declared rider. Keep the actual pages and the printed declaration as separate observations. Conditional boilerplate, a count of originals, and a reference to a specific absent list carry different meanings.
* A search for missing counterparts used OCR from the broader collection. For the 55 additional cases I compared alphanumeric runs of at least eight characters with five or more digits occurring in two to eight files. These bounds focus retrieval on reusable identifiers without flooding it with common text. They are search limits only. Shared contact, company, tax or product codes and references to other bills supplied no confirmed missing sheets. This cannot rule out a differently scanned, differently numbered or unavailable counterpart.

### Authenticity and provenance

The wider challenge panel consists of **83** expansion sources. The 72 in the old ordinary queue overlap neither the one prior partial nor the ten already restricted by group. The panel covers 183 original pages and 155 selected member observations. The checks included original digests, page counts, 139 aliases, lineage through storage and staging, rendered pages, OCR and available PDF text or metadata. Fifty-one sources had matching calibration and staging copies, 27 had raw upstream paths and five had local mirror provenance. Eighty-one had embedded text and 64 had dated metadata.

An older classification marked 82 as dummy. A verification watermark, a genuine commodity containing the word “dummy” or decimal punctuation can trigger an erroneous rejection. Conversely, a plausible image, dated metadata or several byte-identical copies cannot prove the transaction was real. No independent authoritative record was found to close that gap. The visual review found 72 sources usable for visible evidence including the prior partial, one damaged reprint usable for fixed print, and ten kept out by split restrictions.

For this release, visible evidence can supply a caption location, line spacing, layout or an attributed mark after independent checking. Mask unsupported regions. It cannot establish an authentic shipment, a population frequency, a complete inventory of disclosures or a verified commercial answer. Do not use any of these 83 as real transaction truth.

### Identity, controls and exceptional sources

Of the 76 quarantine decisions, **50** had group restrictions. The comparison investigated 69 links across 80 files in 26 components. Seven had direct evidence of relatedness. The 43 others looked distinct on direct comparison but remained covered by existing group restrictions. This is a conservative isolation decision. It does not assert that 50 are duplicate bills. Reopening those requires evidence to retire the relevant links, including indirect links and frozen control restrictions.

The other **26** comprised 12 tests or sandbox examples, nine full alternate editions, three face aliases, one specimen and one parser conflict. Only the parser case gained page-level access. The intact one-page PDF prefix ends at byte 1,201,122 and reproduces the 2,452 × 3,500 OCR raster. A trailing cross-reference table with 28 bad offsets exposes images of another shipment under a different reader. The page list supplies the verified image and observation, sets `raster_only=true` and omits the raw source path. Do not parse the mixed file to generate labels.

The separate instruction with a carrier stamp still conflicts with its heading. The earlier issuance hold stands. On the Arabic vehicle and ship document, the PDF contained 242 in-bounds Arabic glyph boxes while OCR recovered no Arabic letters and only eight of 19 lines had nonblank text. The transport interpretation and observation are inadequate for admission. The two unassigned riders among the 23 file exceptions still lack a verified parent. No removed historical file or file exception supplies a primary page.

### Fixed print and continuation roles

Of 36 page pointers across 25 references, keep 25 pages from 19 references. These cover five of eight blank forms, ten of eleven withheld expansion sources and four of six historical references. The rejected references comprise two validation-side examples, one protected peer, one watermarked duplicate and two very small or blurred forms. Four redundant terms pages in otherwise useful specimen files were omitted. The extra damaged reprint from the 72 adds two pages. Only verified fixed ink, its typography, geometry and obstacles are eligible. Do not train on the filled values or count a blank as a real shipment with no cargo.

A further review of 2,412 continuation and legal occurrences included close examination of 47 sheets from a recurring form family. **22 pages changed from cargo continuation to conditions**. Twenty belonged to expansion, one to historical training and one to a quarantined start. Damage clauses, privacy terms and conditional tariff language did not establish new cargo or an assessed charge. Two similar sheets with additional weight or customs information retained the cargo role. This distinction matters to the page planner and the Clerk. Teaching a second sheet of clauses as deferred cargo would invent a placement decision.


## 3. Leakage, repetition and exposure

### Relationship checks

The comparison index used available OCR for roughly 9,100 pages across 4,175 sources, including held and protected controls. I used visible identifiers, booking and purchase order references, matching product codes, packing lists, invoices, context around wrapped references and follow-up checks of the originals. Neither a shared number nor shared boilerplate alone establishes a duplicate.

There are **35 added file links** in `added_links.jsonl`, including 15 from the restricted-group investigation, 16 further order links and four from supporting material. Rebuild connected components over all links, including excluded files, before applying split restrictions. The original 125 groups now form part of **132 groups covering 357 files**. Isolated files have a null group. Do not equate nulls to a common family.

* One component reaches a protected control. Four further historical training bills and three expansion bills were held.
* Another joins training and validation. One training bill and two validation bills were held.
* The ten have related order or commercial context. Different bill numbers, equipment or loads can describe distinct movements. Keeping them apart from model development protects the comparison without claiming identical shipments.
* The other 50 restricted starts remained outside the bill lists. A group shared with validation cannot supply training or expansion pages. A group connecting historical training and validation withholds affected records on both sides. Prior family identifiers and assignments are retained independently of these linkage groups.

There are still **225 whole-bill candidates with historical concern codes** (46 training, one validation, 178 expansion). These include span matches, linked forms, corrected display frames, representative editions and separate riders. The previous concerns remain as provenance, even where an alternate was suppressed or the page role has since been adjudicated. Use the actual decisions and their evidence during annotation. They are useful cases to check first. They have a source disposition and do not require another generic review queue.

### Exact repeats and terms

I compared selected pages against the indexed original decoded image hashes including the controls. The 12 matching image identities across the protected boundary were standard conditions. Keep the sequence occurrence, suppress the artwork wherever the comparison takes priority. Another exact terms repeat on the same side gets one primary, preferring the existing training side to an unassigned copy, then a whole-bill use, then original address. This is a deterministic tie break between identical images.

| Occurrences | Primary | Repeated on same side | Reserved to protect comparisons |
|---|---:|---:|---:|
| Face, including one fixed-only face | 2,376 | 0 | 0 |
| Continuation, including one fixed-only continuation | 1,587 | 0 | 0 |
| Terms | 520 | 160 | 32 |
| Separate fixed references | 25 | 0 | 0 |

All 32 reserved occurrences are terms (three historical training, two validation, 27 expansion). The 160 exact repeats include 137 training, five validation and 18 expansion occurrences. There are zero repeated original pixel identities or selected raster hashes among the 4,508 primary pages and zero exact primary image matches from training or expansion to validation or controls. Rotated coordinates remain bound to the reviewed image. Hash checks cannot establish independence from rescans or prove that two different forms are unrelated.

### What the old labels mean

Count the archived source label **once per historical file that supplies a whole-bill start**. A file's old target does not necessarily describe every bill in a mixed packet. A source tag cannot certify print geometry, ownership or the completeness of a new label.

| Prior source tag | Historical training | Historical validation | Total |
|---|---:|---:|---:|
| `gold_real` | 393 | 49 | 442 |
| `r34v2_silver` | 957 | 83 | 1,040 |
| `none` | 2 | 0 | 2 |
| **Files** | **1,352** | **132** | **1,484** |

The 514 expansion face files have no imported grade. The 1,040 silver-tagged files are a concrete refinement workload. Even the 442 gold-tagged files require verification for the new tasks. No silver grade was renamed, no samples were reweighted and no prior label was accepted automatically. The 408 historical training and 98 validation proxy family IDs among these starts are disjoint. They do not measure diversity in the unassigned pool.

The R34v2 ledger records any real, template, donor or distractor exposure on **426 of 1,291 covered training files** and **51 of 132 validation files**. Another 61 historical training files are outside this ledger. A null exposure means unknown. Among the 132 validation files, 49 had direct real training exposure, 34 template exposure, 24 donor exposure and zero distractor exposure. These overlap. Two had template or donor exposure without direct real use. The other 81 have no exposure recorded in these fields.

To check the direct overlap I verified the SHA-256 of `data/curated/mpci-bl-r34-paddle-spatial-v1/real-train.jsonl` against the ledger input, read its 600 source IDs and intersected them with the archived source IDs of the files supplying the new whole-bill lists. All 393 training and 49 validation matches agreed exactly with the ledger. The template file also matched its ledger digest. Literal template IDs matched 272 training and 32 validation files, fewer than the 305 and 34 ledger associations. Keep the broader ledger flags. Do not infer independence from a missing literal ID.

These are **generator validation files**. This finding does not show contamination of the extractor's own held-out evaluation. A generative validation split can be useful for diagnosing layouts while being unsuitable as an unseen extractor test against R34v2. Preserve historical evaluation, flag prior exposure, and use an independently isolated real panel for transfer claims.

## 4. How to use the dataset safely

All paths below are under `selection/`. Each output is a JSON Lines file apart from the receipt.

| File | Meaning |
|---|---|
| `train_bills.jsonl`, `val_bills.jsonl`, `expansion_bills.jsonl` | The three whole-bill annotation lists. The ordered `occurrences` describe the selected sequence. Each `complete_document_verified` is false pending reconstruction. |
| `train_page_only.jsonl`, `val_page_only.jsonl`, `expansion_page_only.jsonl` | Starts with visible evidence only. The code `use=local` refers to evidence on the page, regardless of where the file came from. |
| `train_pages.jsonl`, `val_pages.jsonl`, `expansion_pages.jsonl` | The 4,508 addressed primary observations. Filter on `use` before using any role. `fixed` permits fixed print only, including the damaged two-page reprint. |
| `sources.jsonl` | One row per original with origin, cohort, group, prior removal, starts, primary indices and suppressed terms. Empty primary list means no page access for this build. |
| `decisions.jsonl` | All 2,462 starts with prior queue, inherited concerns, applicable reviews, scope, group, historical grade, exposure and ordered occurrences. Includes exclusions. |
| `expansion.jsonl` | All 747 previously considered expansion faces with final selection as a bill proposal. The 83 excluded here combine the 39 previously outside and 44 newly counted within the 708. |
| `references.jsonl` | All 25 reference decisions and approved indices. This is a separate permission for fixed aspects of print. |
| `exceptions.jsonl`, `special_reviews.jsonl` | Original review and final `selection`. A technical reading may permit less than the earlier question implied, or be narrower in effect because an exclusion still applies. Use final selection. |
| `groups.jsonl`, `added_links.jsonl`, `role_changes.jsonl` | Recomputed groups, 35 additional connections with reasons, 22 corrected continuation decisions. |
| `summary.json` | Counts and digests for code, parent receipt, observation inputs, readings, exposure ledger and all 18 tables. |

For a whole-bill case:

1. Take a record from the appropriate bill list. Its key is the SHA-256 of the **original** plus the zero-based **original** page index. Keep split, owner and group attached.
2. Follow its occurrence order. An occurrence with `artwork=repeat` or `reserved` supplies sequence information only. Never fetch the missing artwork from a different split or reconstruct a whole PDF by reading adjacent pages. Keep the fact that a terms sheet existed.
3. For each primary, resolve its own key in that split's page list, even for an external rider. Check owner, role, group, permitted use, original, frame and observation hashes. F is the face, R a cargo or shipment continuation, L conditions. A separate reference has no owner. No role overrides the permitted use.
4. If `archive` is present, `path` is a ZIP member, otherwise a project-relative file. Check `page_sha256`, read the native `result.lines` and use the exact `raster_path`. The archived OCR envelope identifies the staged source from the baseline manifest. Other records identify the original. Do not rotate corrected pages a second time. Respect `raster_only`.
5. Check the original review and lineage in the private `quality/`, `selection_readings/` and baseline tables. Never inherit values solely because a neighboring page, shared file, old teacher or other edition supplies them.

The 4,508 primaries include 2,952 archived observations and 1,556 standalone observations, with 17 orientation corrections. In all 3,122 archived parent observations the actual OCR page index matched the original page. An older compact attachment index was absent on 116 and differed on 14. Among selected archived observations, 32 lack that historical attachment and 14 differ. The new reader opens the exact member and verifies its original index. It does not infer a page from compact numbering.


## 5. What work comes next

The next deliverable is **a verified description of the blank form and the entries on the same real pages**. Keep the [rebuild specification](r37-v62-training-data-audit-and-rebuild-2026-12-22.md) and [per-model contracts](r37-v62-data-audit-20261222/model-data-contracts.md). Use this selection for the input populations. The former workload estimates have changed.

1. **Finish split assignment before tuning.** Match the 514 new face files and the two separate rider files to historical families and shipment groups. Include local-only, fixed and held material in the leakage checks. Keep connected shipments, packets, editions, derivatives and rider files together. Record form similarity separately from shipment identity. Freeze independent acceptance and real transfer panels before adjusting a reader or synthesizer. Report novel families separately from unseen shipments on known forms. Keep historical evaluation for comparability and measure UAE transfer separately where real examples exist.
2. **Create independent reference labels.** Start with the rebuild plan's development sample across historical gold, different sources of silver, recovered local, new upstream and adverse controls. Sample by shipment group, with difficult cases including mixed packets, declared but missing riders, identical terms, conflicting editions, rotations, cropped sheets and stale page indices. The proposed 120 groups are for development. Keep excluded material in negative tests only. Use separate blinded readings and adjudication. Check full originals or safe rendered pages, then independently record what survived Paddle. Every labeled item needs page, region, text or mark, role, owner, relationships and its evidence. Distinguish absent, unobserved, unreadable and inapplicable.
3. **Prove that the labels can reconstruct real pages.** Withhold the entries, reconstruct the blank, then place the known facts on it using measured text. Compare against the original. Swap a different valid shipment onto the same frozen form. Verify that captions and obstacles stay fixed, changing values do not leak from the prior shipment, the text fits, and references, units and continuations remain attached to their owners. Fail visibly on representation limits. An OCR box spanning a caption and a value needs two semantic regions even if it stays one observation.
4. **Build and audit each model's labels at scale.** Accept each target independently. Re-read silver against raw evidence, check old gold the same way, mask unknowns, and keep rejection reasons and denominators by family, difficulty, source and split. Export equally weighted accepted examples per the rebuild plan. Keep source-grade weighting and uncertified labels out of the gold views. A page may be strong for form geometry and unusable for ownership. A coverage drop on long bills is a release issue even if aggregate precision rises.
5. **Compare fitted components and real transfer.** Rebuild dependent banks, statistics and learned stages from the approved projections. Compare one change at a time with the same shipments and seeds. Inspect actual rendered-to-Paddle observations, token positions, reading order, density, contextual coverage, ownership, clipping, ungrounded targets and difficulty-specific acceptance. Check novelty and copying as well as realism. A controlled extractor comparison with the same schema where comparable, training budget, real panels and prior-exposure accounting is required to establish improvement over R34v2.

### Which evidence each component needs

| Component | New target and check | Eligible source scope |
|---|---|---|
| Shipment sampler and shared style | Verified joint facts, optional disclosures, expression conventions, document style and per-page overrides. Measure the same input features at fitting and generation. | Verified facts from complete cases. Use a limited page only for a separately observable visual attribute. |
| 1A planner | A sequence of page functions, structure, capacities, repetitions, deferrals and the actual assignment of fact mentions to pages. Check explicit flow across sheets and distinguish missing from absent. | Reconstructed bills. Keep terms occurrences in sequence. Do not teach a partial as a finished one-page document. |
| 1A partition Flow | Page and cell geometry, parent-child relationships, splits, text requirements, host constraints and loss masks. Round-trip page coordinates and check allocation feasibility. | Verified geometry on primary pages. Local or fixed evidence only where the projection can mask unknown content demand. |
| 1B blank-form Flow | Static print, headers, captions, legal material, repeated keys, grids, whitespace, obstacles, font metrics and style. Check aligned repeats against different shipments and test for leaked values. | Complete and local pages plus the 27 fixed-only pages where separation is defensible. White-looking or obscured regions cannot automatically teach emptiness. |
| 2A Clerk style | Applicable presentation choices including cargo format, font, ID placement, vessel/voyage and place/date grouping, shipped-on-board, freight and remarks. Verify exceptions and alternatives. | Complete contexts for document decisions. Local evidence only for fully observable choices. No frequency estimates from doubtful provenance. |
| Request construction and 2B Clerk placement Flow | Each request, typed fact, occurrence, permitted home, owner, row, wrap, continuation and measured entry box on the specific frozen form. Check conservation, substitutions and alternative valid placements. | Fully attributable entries with verified context. Restricted pages can support a masked local placement study. Fixed-only pages supply no target entries. |
| Realization, OCR and evidence checks | Line breaks, clipping, overlap, typography, visual marks, native recognition, reading order, token coordinates and independently recoverable target evidence. | Matched observations for the permitted region. Check complete synthetic bills before extractor admission. |

For a concrete example, a face marked “see attached list” with a missing list can show where the caption is, how the declaration wraps and which box holds it. It cannot teach that the author chose to omit equipment or intended no second page. A rider listing containers, seals and weights can teach the row relationships only after each row is linked to the correct bill. This is why the page-level pool is worth keeping and why the total of 4,508 cannot be used as the training count of any one component.

## 6. Implementation and verification

* [Selection policy](../scripts/r37_selection/policy.py) checks exact review coverage, resolves inherited restrictions and new evidence, recomputes connected groups and separates sequence occurrences from reusable page artwork.
* [Publisher and verifier](../scripts/r37_selection/release.py) pin the parent receipt, original manifests, observation indices, exposure ledger and nine private reading tables. The publisher binds every page to the original and owner, validates underlying files, reopens actual OCR envelopes and writes deterministic tables with the receipt last. The global source ledger prevents approved removals from re-entering through reference lists.
* [Regression tests](../tests/test_r37_selection.py) exercise review substitution, new and transitive links, protected groups, overlap between partial and provenance decisions, parser restrictions, ownership, mixed packets, repeated terms, archive and standalone OCR identity, line counts and altered observations.

The private evidence is in `selection_readings/` next to the release. Its tables cover 148 partials, 50 restricted starts, 83 integrity readings, 83 provenance readings, 55 extra completeness decisions, 35 links, 22 role changes, 25 references and three technical exceptions. The role and relationship reviews combine automated retrieval, source inspection and AI-assisted judgments. They are fallible. Replaying a receipt verifies exactly how the recorded judgments were applied. It cannot independently certify their semantics or the commercial truth of a shipment. New evidence requires a separate versioned review.

From the project root using the Python 3.12 synthesis environment and the private snapshot:

```bash
export PYTHONPATH="$PWD:$PWD/src:$PWD/scripts"
export PYTHONDONTWRITEBYTECODE=1
python -m scripts.r37_quality.release verify
python -m scripts.r37_selection.release verify
sha256sum data/corpora/r37-generator-rebuild-20261222/selection/summary.json
python -m pytest -q tests/test_r37_selection.py
```

`dry` computes without publishing. `publish` requires absent or byte-identical files. `verify` recomputes all tables and compares every byte. The release receipt SHA-256 is `31f77439c70f51a4bb64358d4e05dead0031840626369ecf9e5b15b5398dd710`. The parent is `1c307c294bbbbbeca19add82733a590a4a9c583fabb63c8a7651be4c6882260e`. The reading fingerprint is `2752d29edfc1c16052af4319783a25c4109bd605bb57ea4c2fcb67da180d8ef3`.

An independent readback verified all 18 table digests and three implementation files. It reconciled all 4,178 originals, 2,462 starts, 4,700 occurrence addresses and 4,508 primary addresses against the input ledgers and split restrictions. It decoded each selected OCR record, checked its hash, staged or original source, page, frame and nonblank line count, and checked unique primary pixels and absence of protected matches. The readback matched the prepublication analysis. The old verifier output was identical before and after the new publication.

**295 tests passed**, including 16 selection tests and the prior quality, OCR, resolution, upright, recovery, rebuild and intake index suites. The broader suite used the training environment's Python 3.12 site-packages on the synthesis environment's search path for its additional dependencies. Ruff checks and formatting passed on all four new Python files.

| Local measurement | Wall seconds | Peak host RSS in KiB |
|---|---:|---:|
| Previous verifier before | 22.89 | 154,024 |
| Previous verifier after | 18.86 | 157,064 |
| New selection dry run | 21.92 | 176,264 |
| Publication | 22.00 | 176,400 |
| Replay | 22.02 | 176,408 |
| Independent readback | 8.13 | 182,324 |
| Combined tests | 18.15 | 149,636 |

The former verifier ran 4.03 seconds faster with 3,040 KiB more peak host memory on the second observation. Cache and concurrent work can affect these single measurements. No throughput change is inferred. The new offline checks add a separate pass and leave training and inference code untouched. Timings exclude source review. No paid inference, new OCR run, generator fit, synthetic training release or extractor comparison was performed in this pass.
