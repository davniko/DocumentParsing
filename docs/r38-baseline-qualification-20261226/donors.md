# Can the old donors produce an updated extraction example?

**Yes, for a controlled substitution test.** I recompiled all eight donors with an active native template in the 12-bill pilot and passed changed values through the actual native Paddle renderer. The most useful result was a failure. A simple replacement of every full B/L number missed a relationship on four of the eight bills. Three of those problems were invisible to the deterministic label check. We can retain the native renderer. The work we still need lies in binding all the printed versions of a fact to the same shipment, and in verifying who or what each printed value belongs to.

These eight are experiments on **historical synthetic children** of the selected real parents. They are separate from the direct, anonymized real examples with the same pilot ordinals. I used the historical child as the shipment seed, changed selected facts, and recompiled from the original observations. This tests how to reuse the form. It does not measure our ability to invent an entire new shipment or the distribution of novel shipments the bank will accept.

## Selection and evidence

I verified the frozen 200-donor and pilot-12 digests, membership and active catalog. Ordinals 02, 06, 07 and 10 had no active catalog entry. Their real examples can support direct extraction and manual binding work. We learned nothing about their fitness for substitution from the eight successes.

For each eligible parent I selected the first corresponding R34 synthetic child in released file order. No selection on successful rendering or model performance. I pinned the candidate, any wording receipt and the archived intermediate render by digest. I then ran [the catalog](../../src/document_ocr/synthesis/paddle_templates.py#L226), independently compiled its exact source spans and replacement texts through [native owner grouping](../../src/document_ocr/synthesis/paddle_bindings.py#L140) and [physical reflow](../../src/document_ocr/synthesis/paddle_reflow.py#L247), and verified the independent compilation against today's unchanged replay.

Three distinct comparisons matter.

* Today's catalog run succeeded on all eight. Seven reproduced their archived intermediate replacement proofs, four reproduced the exact archived intermediate target. An old intermediate is a separate artifact from a final training example.
* The independent compile with no changed values reproduced today's pages and geometry exactly on all eight. This is the control for measuring changes.
* None of today's eight unchanged replays had byte-equivalent raw OCR text or identical page arrays to its **released** R34 child. Differences include revised line breaks, equipment abbreviations, number formatting and an actual unit change. Reusing the final R34 labels against an earlier render without checking the intervening transformations is unsafe.

The following counts compare the new OCR to today's unchanged control. Each changed region is counted once even when several characters or fields changed. A line containing an equipment number and a seal is one region.

| Pilot | Pages | OCR regions | Changed after bill and ID edits | Changed after all edits | Key challenge |
|---|---:|---:|---:|---:|---|
| 01 | 2 | 155 | 3 | 5 | Full number only on attachment, two shortened occurrences on cover |
| 03 | 1 | 152 | 5 | 7 | Internal reference shares a prefix and suffix with other fields |
| 04 | 1 | 116 | 4 | 7 | Exporter/importer VAT in cargo, competing title readings, three equipment records without separate counts |
| 05 | 1 | 100 | 2 | 3 | Booking and B/L are separately captioned but share the same printed number |
| 08 | 2 | 131 | 2 | 11 | Two equipment orders on the same form and a numeric mark |
| 09 | 2 | 179 | 2 | 4 | Repeated explicit SCAC and equipment on the rider |
| 11 | 1 | 118 | 4 | 4 | Three-region group, carrier interrupted by another column, no eligible equipment ID |
| 12 | 2 | 223 | 3 | 7 | Booking embedded in both B/L numbers, mixed marks and commodity columns |
| **Total** | **12** | **1,174** | **25** | **48** | **Eight donor families** |

## What actually went through the renderer

There were 472 replacement receipts over 519 exact source spans in the eight controlled renders. The compiler grouped 391 source regions into 343 replaceable blocks. Thirty-one blocks covered multiple source regions. Sixty-one produced multiple fragments, 48 changed the number of fragments relative to the source region count. The renderer produced 465 physical fragments. The other 709 final regions came from outside those edited blocks. No omission, vertical page shrink or reported geometry failure occurred on these controlled edits. The reviewed three-region group on 11 mattered. Removing it triggered the foreign-text-in-envelope rejection in the reflow engine.

I checked the source fingerprint, exact substrings, [conservation and native view equality](../../src/document_ocr/synthesis/paddle_validation.py#L18), the native catalog's applicable private-owner or replacement-span checks and equipment membership. The automated checks cover known owners. They cannot certify the safety of every inherited free-text string. The 709 other lines include headings and prose whose acceptance needs its own review. The altered documents are native OCR observations with reflowed positions. This path does not go through image rendering and OCR again.

**First intervention.** Change the B/L number in all 13 full-number occurrences. Change five distinct identifier values in eight printed locations on 03, 04 and 11. The ID payloads and numeric portions of the B/L references were deterministic substitutions preserving the original string lengths for a test. They do not establish that new VAT values satisfy a jurisdictional registry convention. The experiment specifically checks that the original values leave and the new values appear under the reviewed headings. These are synthetic inputs from the historical child, never substitutions into a raw private name for release.

Four examples illustrate why an occurrence record needs a transformation as well as a field name.

1. On 01 the full carrier-prefixed number only occurs on the attachment. Both cover occurrences are shorter. The first attempt changed the attachment alone. I rebound both shorter values to the same generated suffix.
2. On 03 a voyage component also appears in the internal reference and B/L. I held that component fixed and changed only the serial shared between the internal reference and the B/L.
3. On 05 the same number is printed under independent booking and B/L captions. I kept both labels synchronized only after checking both captions.
4. On 12 the booking is a substring inside two longer B/L occurrences. Updating the two longer strings leaves a plausible, separately printed booking. Its relationship to the B/L has silently changed. I updated the nested value and separate line together.

These are observed conventions of the individual controls. There is no global rule that bookings must match or be derived from bills.

**Second intervention.** I used [the project generator](../../src/document_ocr/synthesis/generators.py#L98) to generate 14 distinct new ISO equipment identities, retaining their owner and category, excluding the previous identities and preserving local separators. I substituted all 18 printed occurrences, 14 seals, all 14 placement references and one six-digit mark. Other shipment attributes remained fixed. The same renderer, physical tests and checks ran again. All original equipment identifiers disappeared. The final eight examples had 13,118 input tokens in total using the Phase 5 checkpoint-186 tokenizer, [spatial token alignment](../../src/document_ocr/training/spatial_alignment.py#L322), 6,140 tokens per page and 19,200 overall. No page was clipped or document truncated. The first intervention alone used 1,144–2,281 tokens per document.

I read the actual output regions to create a separate fixture linking equipment line, seal line and any quantity line. Eleven explicit per-equipment quantities were preserved. Three equipment records had membership without a separate quantity. On 08 the tare list order is 1, 2, 3, 4 and the package table order is 1, 2, 4, 3. Linking the two by list index would put two quantities on the wrong containers. On 09 a seal occurs several regions after its equipment on an attachment. These concrete examples justify checks stronger than membership in the same document.

## Target review

I started from the existing package and seal projection and reviewed selected current-task fields under [the labeling reference §§17.1–17.5](../../BILL_OF_LADING_LABELING_REFERENCE_V2.md#L478) and [the direct-task instructions](../../src/document_ocr/labeling_agents/r35_validation_gold.py#L1245). The first draft added seven typed party associations, seven titles and one carrier code. It passed schema validation in all eight cases. The full deterministic gate found two errors.

* **05, gross weight.** The final historical augmentation printed pounds. The native control and the newly rendered example print kilograms twice. I took the printed numeric value and unit directly from the new output, checked both occurrences against the native control, and replaced both stale leaves. There was no conversion or arithmetic reconstruction.
* **11, handling.** A historical free-text entry asks someone to advise the consignee about arrival. Section 17.5 explicitly excludes ETA notices. I removed the field and preserved the OCR. On 03, the deck stowage instruction is explicitly included by the same section and was retained.

Across that review I added 44 target leaves over the first draft, changed two and removed one. The additions were 12 more typed identifier entries with two leaves each, eight carrier names and 12 marks lines on four bills. The resulting fixture has 19 typed associations, eight issuer candidates, one explicit SCAC, seven title candidates, 14 seal numbers and no invented sealing party. No 19-digit run entered the labels. On 08 two internal owner names suggest VAT, but the printed text says company registration and the corresponding label uses commercial registration. Owner names identify the place to edit. The printed caption and the party relationship decide the label.

The [deterministic gate](../../src/document_ocr/labeling_agents/r35_validation_gold.py#L525) reported **zero errors and one warning** after review, also after replacing the equipment. On 11 the first and second lines of a right-column carrier name occur at zero-based regions 10 and 12. A phone line from the left column intervenes at 11. The two carrier lines start at approximately x=896 and x=893 versus x=67 for the phone. The contiguous phrase check fails. I kept the warning and the candidate based on visible position. An independent reviewer should confirm this reading before acceptance.

**This review is scoped.** The dual B/L and multimodal title on 04 is unresolved. The handling of explicit declarations repeating an ID under a different type, the precise extent of longer marks, an abbreviated seal caption and issuer wording still warrant independent review. The old shipment facts, all addresses, all original party roles, legal validity of generated IDs, and all unchanged text have not been independently certified here. In particular, seven examples have a UAE consignee, yet all eight contain a 19-digit run somewhere. Two explicitly use an ACID caption beside such a run. Others include generic references. Length alone does not establish an ACID. Route, declaration regime and party consistency should be rechecked before treating the seed shipment as realistic. No per-document full-target approval follows from the absence of a deterministic error.

## How much can existing checks detect?

I compared each mutated case with its matching unmutated case and counted **additional** gate findings, retaining earlier findings separately. The inserted faults remained schema-valid. For the last two rows the existing aggregate relationship validator also passed. A separate local fixture knew the expected role, caption, line and linkage for these particular examples.

| Inserted fault | Tests | New deterministic errors | New warnings without error | Caught by the reviewed fixture |
|---|---:|---:|---:|---:|
| Unprinted primary bill number | 8 | 8 | 0 | 8 |
| Broken short form, internal reference or booking relationship | 4 | 1 | 0 | 4 |
| Wrong party ID type | 3 | 0 | 0 | 3 |
| Remove a supported party ID | 3 | 0 | 0 | 3 |
| Swap ID values across owners | 2 | 0 | 1 | 2 |
| Omit the explicitly printed SCAC | 1 | 0 | 0 | 1 |
| Swap two seals across equipment | 4 | 0 | 0 | 4 |
| Swap two package quantities while preserving the total | 3 | 0 | 0 | 3 |

The fixture asserts case-specific relationships I reviewed. It provides an executable counterexample. Out-of-sample detection accuracy remains unknown. I also injected duplicate owners, distinct owners claiming the same characters and an incorrect expected source substring on every donor. Native compilation rejected all 24.

## Can we safely vary the lengths?

In 52 additional physical tests I appended 2, 6, 12 or 24 digit glyphs to each full-number group or changed identifier group. This intentionally isolates space pressure. The long strings are capacity tests. They do not represent approved identifier formats.

| Extra glyphs | Full B/L groups still intact in every occurrence | B/L tests changing region count | ID groups still intact | ID tests changing region count |
|---:|---:|---:|---:|---:|
| 2 | 8/8 | 0/8 | 5/5 | 0/5 |
| 6 | 8/8 | 2/8 | 5/5 | 1/5 |
| 12 | 3/8 | 6/8 | 5/5 | 2/5 |
| 24 | 0/8 | 8/8 | 5/5 | 3/5 |

All passed native conservation, yet five full-number groups had at least one split at +12. Conserving every character through wrapping does not imply a contiguous identifier or an intact caption relationship. A split can still be valid if its fragments are adjacent, attributable and recoverable under the task policy. Conversely, an intact ID can move neighboring lines. The production compiler must emit final occurrence coordinates after reflow, reassess neighborhood and row relationships, and either use a supported alternate presentation or resample incompatible values. Never carry fixed line indices from this test into a generator.

## Implication for the baseline

Keep the native physical compiler. Before relying on it, give each donor a reviewed map from shipment fact to its printed occurrences, including shortened forms, composite references, caption, owner, row key and repetition across pages. Keep the final native region references and source evidence. Check each resulting target against that final surface, including supported omissions, units, actual equipment-to-seal and equipment-to-count links. A template language could express text alternatives. It would still need these mappings, page constraints and validators.

This is evidence that controlled, updated native examples are feasible. Forty-eight of 1,174 OCR regions changed compared with the historical synthetic-child replay. The remaining similarity is intentional in this experiment. It would be a poor measure of scalable shipment diversity. The next qualification question for this branch is whether fresh, independently sampled shipments can populate the same donor with new parties, cargo, measurements, contacts and disclosures, preserving those relations and leaving no stale source material.

## Replay

The private donor checkpoint contains `replay.sh`, the Python probes and `fixtures.sha256`. Launch it with Bash from the repository root using the existing local training and synthesis environments and frozen donor and package-mapping checkpoints. It uses a fresh restricted scratch directory, offline tokenizer, CPU only and no model inference. In order, `local.py` selects historical controls, `explore.py` performs current catalog replay, `neg_first.py` intentionally creates the incomplete full-number controls, `build.py` binds related occurrences, `audit.py` measures inputs and corruptions, `stress.py` probes physical limits, `adjudicate.py` reconstructs the reviewed target fixture, `equipment.py` changes the equipment and tests swaps, and `fixture_counts.py` counts changed regions and long numeric runs. These are local review fixtures pinned to eight specific controls. They never write the curated data or the training register.

The final example file is `equipment.private.jsonl`, SHA-256 `b7238095e2bf30fc301e963d99d05187b43e4bbc88b7ffec1794e2c01e27bc2b`. Earlier files are intermediate states and negative controls. All are marked diagnostic and excluded from training. No values from the private examples are reproduced here.
