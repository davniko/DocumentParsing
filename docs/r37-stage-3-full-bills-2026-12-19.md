# R37 Stage 3 · Complete bills, assignment and evidence

19 December 2026 · [Development plan](r37-synthesis-development-plan-2026-12-19.md) · [Earlier rendering study](r37-stage-3-rendering-2026-12-19.md) · [Replay from saved synthetic inputs](../tests/fixtures/r37_bills/README.md)

## Decision

**Keep the changes that detect or prevent demonstrated errors. Keep the two new layouts in the experiment harness. Do not select either as a training distribution.** None of the four 96-bill populations achieved independent verification of a whole document. No extractor, planner or Flow model was trained. This study cannot predict a gain over R34v2.

The most useful result is a controlled failure. The same 96 shipment proposals can be placed with every populated target path accounted for and every planned line visible. A compact, explicit layout makes many more answers recoverable by the independent reader. Yet both compact layouts lose most of the real input neighborhoods covered by the regular generator. Optimizing either page fit or the current reader's support rate alone would choose the wrong next experiment.

There are three distinct deficiencies.

1. **The shipment can contradict itself before layout starts.** We can now quarantine demonstrable contradictions upstream. This does not supply a coherent replacement sampler.
2. **The page proposal can request a function with no content to perform it.** Equipment allocation now conserves rows and records retired proposals. Legal pages stay legal. Some discretionary narrative pages still have no cargo material. An alternative that simply fills a sheet until nothing more fits suppresses almost all subsequent pages.
3. **The reader itself can miss or misattribute evidence.** A stronger blind reader recovered additional multiline fields from already frozen OCR. Mutation tests also exposed false supports. The current reader remains far weaker on real text than on the most explicit new forms. Treat unresolved as unknown and preserve the original evidence.

### Results to inspect first

| Metric on the same 96 shipments | Regular before | Regular revised | Fixed experimental | Flow-conditioned experimental |
|---|---:|---:|---:|---:|
| Physical pages | 203 | 202 | 99 | 104 |
| Bills with later pages | 68 | 68 | 3 | 8 |
| Encoder input tokens, including prompt and delimiters | 200,639 | 204,675 | 60,504 | 60,825 |
| Independently supported populated leaves of 6,146 | 2,636 | 2,623 | 4,984 | 5,231 |
| Unresolved populated leaves | 3,504 | 3,517 | 1,160 | 912 |
| Contradicted populated leaves | 6 | 6 | 2 | 3 |
| Whole bills in review / conflict / verified | 92 / 4 / 0 | 92 / 4 / 0 | 94 / 2 / 0 | 93 / 3 / 0 |
| Historical geometry coverage, natural draw | 39.58% | 39.58% | 5.21% | 5.21% |
| Historical reading-order coverage | 44.79% | 42.71% | 10.42% | 5.21% |
| Historical token-shape × position coverage | 32.29% | 31.25% | 0.00% | 1.04% |
| Historical joint coverage | 27.08% | 27.08% | 9.38% | 10.42% |

Sources include [paired values and transitions](r37-stage-3-full-bills-20261219/paired.json), [physical survival](r37-stage-3-full-bills-20261219/survival.json), [all path summaries](r37-stage-3-full-bills-20261219/coverage.json), [mutation controls](r37-stage-3-full-bills-20261219/controls.json), [three-way input comparison](r37-stage-3-full-bills-20261219/full.json), [direct layout contrast](r37-stage-3-full-bills-20261219/direct.json) and [ordinary before/after](r37-stage-3-full-bills-20261219/production.json). The files use `baseline`, `landed`, `reference` and `conditioned` in table order. `baseline` in the direct contrast is the fixed experiment. In all four arms the same six source conflicts stay in the diagnostic denominator. Independent reverse evidence and source conflicts answer different questions.

## Sampling and the causal boundary

Use the existing ordinary pilot starting at 9,501,170 with stride 17, once per seed, no replacement of failures. The 96 fresh draws use the non-LLM path, 48 large-carrier and 48 boutique proposals, carrier brand swap probability 0.15, 24 themes, 92 Jinja and four boxed covers. Scan profiles are 37 digital, 35 scan, 16 photocopy and eight noisy fax. This is a fixed panel of everyday proposals with inconvenient cases retained. It is not a family holdout. The archived training population also has different language-generation conditions.

[The bill probe](../scripts/probe_r37_bills.py) checks the source manifest, ordered lineage, proposal, seeds, profile, plan digest, layout, PDF digest, rerasterized pixels, native recognition records and their ordering into the training representation. `baseline` projects ordinary observations onto the **pre-alignment canonical target**. The production OCR path altered 20 fields in 20 bills before the changes and 19 in 19 after. Letting those changes define separate answers would break the paired comparison. All 96 original targets and capture profiles matched. Document names can encode a different source page count. Use the actual pages and the seed.

The ordinary comparison tests the combined production changes, with 76/96 exact same encoder inputs. We separately replayed the rider change and ID caption change to identify mechanism. The fixed versus conditioned comparison varies grouping **and** page boundaries together. It does not isolate a causal effect of Flow weights. The regular-to-compact comparison changes captions, order, prose, geometry, typography and page demand together. It demonstrates sufficiency and failure of those specific bundles. It cannot attribute the size of the gap to a single feature.

## 1. Shipment and declaration defects

### Complete source plausibility

[The check](../src/document_ocr/synthesis/evidence/plausibility.py) works on the complete authored proposal. [The sampler](../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py) samples verified gross mass during equipment construction, before eventual goods weight, uses a 68 m³ per-container cap independent of the selected size in a volume branch, and draws production years and shipment dates separately. [The language path](../src/document_ocr/synthesis/direct_layout/r35_llm_linguistics.py) also contains a fixed-year marks construction. These independent variables can yield perfectly legible impossible declarations. Resizing a cell cannot correct them.

| Complete proposals joined to the indicated cohort | At least one conflict | Volume | Gross versus VGM | Production date |
|---|---:|---:|---:|---:|
| Archived raw 760 | 52 | 44 | 3 | 7 |
| Published training membership 624 | 45 | 39 | 2 | 6 |
| Held-out synthetic membership 89 | 5 | 4 | 0 | 1 |
| Fresh 96 | 6 | 4 | 1 | 1 |

The 624 and 89 are subsets of the 760. Two training bills have overlapping findings. Join published IDs to the original batch manifest and count `plausibility_findings(document["target"])` once per proposal and once per returned reason. The four volume cases in the fresh panel are bills 14, 33, 57 and 68, the VGM case is 31 and the production-date case is 59. Bill numbers in this report are one-based panel positions.

* Only a consolidated single goods item with complete equipment links and declared general-purpose size codes is tested against the **entire exterior cuboid**. External dimensions from the [Hapag-Lloyd ISO size table, page 4](https://www.hapag-lloyd.com/content/dam/website/downloads/pdf/17038_Update_Container_Specification_engl.pdf#page=4) deliberately overestimate usable capacity. This misses many overloads. It avoids claiming a particular interior design.
* For fully reported packed containers compare the lower bound of goods gross with the sum of upper VGM bounds. Packed mass includes more than the goods under the [IMO definition](https://www.imo.org/en/ourwork/safety/pages/verification-of-the-gross-mass.aspx). Also compare item net against gross. Exact rational conversion uses [NIST Handbook 44, Appendix C](https://nvlpubs.nist.gov/nistpubs/hb/2026/NIST.HB.44-2026.pdf#page=536). Bounds allow half a unit at the last retained decimal place. Trailing zero precision cannot be recovered from a JSON number.
* Require an explicit production mark later than shipment on all valid date readings. Ambiguous dates with at least one plausible interpretation stay unflagged. No dates, quantities or equipment are rewritten.
* Unknown or untested cases can produce an empty finding list. A real extension example retained only one readable container of two. Testing the incomplete extraction against 50 m³ would give a misleading result. Never use this test to discard a real OCR example or a live extraction.

[Batch capture](../scripts/run_pillar1_validation_batch.py) carries these reasons in the raw metadata using the original manifest target. [Lineage verification](../src/document_ocr/synthesis/evidence/lineage.py) recomputes them even if a record digest was updated. [Assembly v4](../scripts/r37_acceptance.py) requires a valid receipt for the active physical protocol and excludes conflicting candidates. Original attempts and observations remain inspectable. Archived controls have their own policy. Old files without observations cannot establish a fresh pass.

### Identifier type and ownership

The old renderer chose heterogeneous registry labels for a single OTHER enum. The value often encoded a particular synthetic registry already. In the archived training OCR, ten bills had a value with a contradictory subtype caption. Two had a financing bank BIC described as an importer identifier on negotiable bills with a distinct notify buyer. One overlapped, giving 11 affected training bills. One held-out bill also had a wrong registry caption. The target enum alone could not reveal the defect.

[Caption selection](../src/document_ocr/synthesis/direct_layout/party_identifiers.py) now uses the formats actually emitted by the sampler. Unclassified OTHER values get a neutral party identifier caption. No registry membership is inferred. [The HTML renderer](../src/document_ocr/synthesis/direct_layout/html_realizer.py) preserves the four-way random draw, including its position in the RNG stream, and explicitly assigns a consignee bank code to the consignee. Among the fresh 96, 12 OTHER occurrences across eight bills now have consistent captions. The other 88 HTML files and all metadata were identical in the isolated caption replay. The owner-only intervention changed exactly one of the 96. This leaves legitimate cross-type numerical overlaps possible.

## 2. Page proposals versus assigned work

[The rider planner](../src/document_ocr/synthesis/direct_layout/rider_assignment.py) separates proposed pages from actual assignments. The renderer reserves at least one distinct row for every retained dedicated manifest, respects an explicit cover reservation, and permits only deliberate cross-page repeats. It divides the remaining ordered rows into consecutive slices. The complete pending text block goes to one eligible page, preferring an otherwise unoccupied narrative. Legal pages have no cargo spill region. A freight schedule can receive a separate block. If no eligible page exists the relevant fields remain on the cover. No repeated equipment or synthetic row is invented to satisfy a page count.

The original Flow proposals remain in lineage. Each retained page records its original number, role, row count and spill count in print order. A retirement records the reason. The emitted scan seeds follow the physical page count. Lineage resolves the original requests independently from the draw. Assembly validates index uniqueness, conservation, allowed destinations, retired tails, cover counts and the single spill destination. Empty dedicated manifests are ineligible. A malformed receipt raises an error. Reordering cannot silently renumber a proposal into another role.

### Isolated renderer replay

The 624 selected archived bills were reconstructed with the original phrase bank and the ordinary renderer, holding the separate caption changes out of this comparison. The before arm reproduced all recorded role sequences and engine labels, 576 Jinja and 48 boxed. This checks the reconstruction at that level. We do not have bit-identical historical pixels for that cohort.

| Check | Before | Revised |
|---|---:|---:|
| Continuation pages | 661 | 654 |
| Empty dedicated equipment requests | 24 | 0 |
| Equipment sent to legal / freight / sparse roles | 15 / 4 / 2 | 0 / 0 / 0 |
| Legal roles receiving spill text | 35 | 0 |
| Cargo-related requests with neither rows nor assigned spill | 94 | 71 |
| Bills containing the last condition | 81 | 64 |

Of the 24 empty equipment forms, 17 obtained actual rows. Three proposals lacked equipment and four had an explicit cover reservation. These seven were retired. Of 624 HTML files 548 stayed byte-identical. Seven retirements and two duplex reorderings account for the nine changed role sequences. Seven of the 21 former role conflicts involved an intentional cover repeat. The 76 changed bills went from 210 to 203 physical pages with no measured Jinja or continuation fit violations in either arm. A further 12 movements assigned pending text to an available narrative.

**Remaining limitation.** I inspected the actual generated HTML of each unassigned narrative page. The [continuation renderer](../src/document_ocr/synthesis/direct_layout/flow_continuation_renderer.py) separately samples an optional description excerpt, movement and freight line. Of the 71 remaining pages, 34 had an explicit repeated description, 22 had movement or freight only among those references, and 15 had none of the three. Among the 96 fresh revised bills the corresponding counts are 7, 6 and 4. To reproduce, split the saved HTML at each `<div class="page">`, check the manifest page count, then inspect the narrative roles with both counts zero for the bold `DESCRIPTION OF GOODS (CONTINUED):`, `MOVEMENT:` and `FREIGHT:` lines. These are authored occurrences. They do not prove OCR survival or a genuinely continued description. The broader before count of 94 includes dedicated manifests. The old narrative-only count is 86. A document with legitimate terms can still have an unfulfilled cargo role.

### Physical and input checks on changed bills

Printing the isolated candidates and running the production Paddle worker found all 129 distinct equipment identifiers. All 107 expected cover occurrences and 25 rider occurrences were on the intended page, including all 17 newly filled forms. The extra three occurrences are cover repeats. Both OCR sets contained all 129 seals, 208 PID values and 72 HS codes under the same alphanumeric screen. These do not assert association.

The [frozen preprocessing configuration](../configs/training/experiments/r37_v3plus_tier3_624_fg0_local.yaml) caps the document at 19,200 tokens and a page at 6,140. Restoring dense legal pages has a cost. On this changed subset, original archived inputs and candidate captures used 223,465 and 269,909 tokens respectively, **+20.8%**. Document medians were 2,359 and 3,063.5, maximums 8,342 and 7,620. Maximum page length rose from 4,500 to 5,315. No clipping or overflow occurred. Holding all other archived lengths constant would imply +3.59% total tokens for 624. That is a projection. The comparison uses historical OCR, includes earlier renderer revisions and has 27/76 differences between authored and published labels. Use the fresh 96 to compare identical targets.

There were 26 newly missing **contiguous** alphanumeric string hits in native order, comprising 13 addresses, seven descriptions, four marks, one name and one vessel. All 26 were still recoverable on one page by skipping complete intervening regions in the original order, with only suffix/prefix use of the first/last regions. Minimum skipped counts ranged from one to eleven. This target-informed survival diagnostic must never become the blind verifier. In fresh bill 24, a weight and another column's text intervene between “FRUIT, NUT AND VEGETABLE” and “PREPARATION MACHINERY”. The original words survive. The extraction decision becomes harder.

### Ordinary eligibility and changes in observability

The regular control had 90 preliminary candidates, five gate-zero misses and one empty dedicated form. The revised pass had **85** candidates, the same five misses and six excluded source conflicts. Bill 69 became eligible after retirement of the reserved manifest. Reconstruction of the former decision used the previous fit and empty dedicated checks on the archived metadata followed by the common downstream assessment. No new scenario rejection was backfilled into the control. With those six conflicts held out, 84 previously eligible ordinary bills remain eligible. The five misses were two container cases, a shipped-on-board date, a shipper identifier and an issue date.

Preliminary eligibility is weaker than independent verification. On exactly the same 6,146 populated paths, 34 supported fields moved to unresolved, 21 moved back and none acquired a new contradiction in the revised regular arm. The [exact transitions](r37-stage-3-full-bills-20261219/paired.json) are under `landed.changes_detail`. Examples include a count and two equipment links in bill 82, where the actual strings for the additional two containers and 87 and 78 rolls moved onto the cover. More columns, less predictable formatting and reading-order interleaving can leave an intact fact outside a conservative reader's scope. Those losses still matter for dataset selection. Filtering only for reader success would systematically remove hard but potentially useful inputs.

## 3. Complete disclosure and physical realization

[The shared representation](../src/document_ocr/synthesis/direct_layout/printable.py) now distinguishes printable occurrences backed by concrete source paths from headings and neighbors. A disclosure can express several linked leaves. Its nonempty, nonduplicated sources are recorded separately from what is printed. The group compiler sees a validated shipment, page proposal and presentation options. The [placement engine](../src/document_ocr/synthesis/direct_layout/print_layout.py) receives the physical sheet, frames, stories, groups, rows, cells and printable runs. The reverse verifier only sees bounded OCR and an answer to test.

* [Bill planning](../src/document_ocr/synthesis/direct_layout/bill_plan.py) resolves title and status, references, transport, service, ports, freight, issue details, parties, goods and equipment. Competitors include available shipment references, an ACID, invoice date, negative year, demurrage free time and a separate carrier office. All declared non-null paths must exactly match the union of source references. An uncovered or invented path raises. This is coverage of the proposed facts. It makes no claim that every omitted schema field was verifiably absent.
* [Party planning](../src/document_ocr/synthesis/direct_layout/bill_parties.py) carries principals, notify references, ordered consignees, identifiers and contacts as owned blocks. It rejects a separate contact override on a same-as reference. Two layout variants covered 86,597 non-null party leaves across 4,952 canonical inputs in component stress tests, with 438 physical placement checks. These are engineering inputs, including overlapping sources. Their number is not the number of independent bills available for training.
* [Cargo planning](../src/document_ocr/synthesis/direct_layout/bill_cargo.py) preserves nested package levels, typed quantities, ordered placements, seal ownership, temperature, VGM, dangerous-goods declarations and the genuine zero-equipment case. `alloc_pkg_index` identifies the level to which row counts refer. It must come from the original generation decision. Missing links, duplicate identifiers, invalid check digits, incompatible setpoints and inconsistent totals fail explicitly. A consolidated goods item with a declared package count or noun is required. Four of 760 prior proposals had OTHER nouns now governed by a more specific policy. They cannot silently be normalized into the current experiment. These checks do not certify chemical or commodity classification.
* The generator's redundant language context can disagree with the realized shipment, including counts, units and flags. The experiment deliberately consumes the canonical declarations and separately sampled reference options. Copying competing versions of the same asserted total from that context would destroy the intended comparison. Neither experimental arm supplies a complete natural distribution of auxiliary commercial prose, retained company-specific letterheads, signatures and contract pages.
* The fixed arm uses the earlier allocation pilot's 4% margins. The conditioned arm passes the sampled first-page Flow hull through the existing physical frame sampler with the recorded renderer seed. Upper topology controls paired versus stacked groups and port grouping. Dedicated seal-column availability controls cargo grouping. Both hold the paper dimensions and the 9 pt Liberation Sans setting fixed, with line height 1.3, 1 mm insets and 0.2 mm rules. The starting values came from about 9 pt estimated OCR height and 11.51 pt pitch in the pilot. **OCR box height is not a CSS font size.** The measured capture below rejects that simple mapping as calibration.
* Live Chromium measures actual text and moves indivisible rows with repeating headers. On exhaustion of the shipment frame, allocate another sheet with a continuation heading and repeated B/L number. A required extra sheet without a binding reference fails. A row that cannot fit fails explicitly. There is no shrink-to-fit loop. The fixed arm produced one cargo continuation and two later sheets starting at closing information. The conditioned arm produced seven cargo continuations and one starting at closing information. A closing-only page is a measured behavior requiring design review. This approach supports breaks between grouped rows. It cannot divide an arbitrary oversized cell, invent semantic interruptions or infer a legally required attachment.

### What printed and what could be recovered

The [PDF ink audit](../src/document_ocr/synthesis/direct_layout/print_audit.py) initially failed all 192 documents. The renderer used grayscale antialiasing while OCR received color rasters. Changing the audit to compare color rendering at the original tolerance resolved the discrepancy. All 11,024 fragments passed. The previous 334 pilot and validation decisions and 400 page rasters also replayed unchanged. Occlusion remains a negative control. [The earlier print probe](../scripts/probe_r37_prints.py) now checks measured frames and sheet dimensions with the actual physical sheet.

The new probe rotates all four corners about the recorded pixel center, accounts for raster aspect and rejects unsupported transforms. It replays the actual scan pipeline before accepting native receipts. [Spatial registration](../src/document_ocr/synthesis/evidence/registration.py) checks for matching visible text with geometry. Every line of one occurrence must survive on its page. Two partial repeats cannot become one complete disclosure. An occurrence supporting several paths is counted for each corresponding path. Registration is a forward diagnostic using authored text. A blind reader makes a separate decision including type, owner, unit, reference and collection-level objections.

| Count | Fixed | Conditioned |
|---|---:|---:|
| Planned, placed, printed and observed bills | 96 | 96 |
| Fragments visible in the PDF | 5,589 / 5,589 | 5,435 / 5,435 |
| Fragments registered to observed input | 5,433 | 5,265 |
| Populated paths with a complete registered occurrence | 5,987 | 5,988 |
| Registered and independently supported | 4,902 | 5,138 |
| Registered but independently unresolved | 1,085 | 850 |
| Independent support without a fully registered occurrence | 82 | 93 |
| Registered and contradicted | 0 | 0 |
| New page cuts or source overflows | 0 | 0 |

All 6,146 non-null leaves per arm were represented, spanning 111 of the 129 normalized schema paths. Print visibility alone would have given both experiments a perfect result. Bill 15 lost spacing in the place of delivery. Bill 51 read an uppercase I for a lowercase l inside the description. Bill 84 additionally changed the agent's name in the conditioned arm. Independent support without a registered line can arise when the reader accepts a variant or a partial line still supplies its evidence. Audit these cases separately. Do not equate any single counter with training quality.

For example, 72 registered negotiability paths in each experimental arm remained unresolved. [The core reader](../src/document_ocr/synthesis/evidence/core.py) has narrow title and inline consignee rules. It does not generally bind a stand-alone status to the main bill across competing copy designations. Resolving this needs explicit title/copy and order-party tests. A blanket rule that every “non-negotiable” string determines the shipment status would be unsafe.

## 4. Verification and controls

### Independent recovery

The [party reader](../src/document_ocr/synthesis/evidence/parties.py) separates columns, role headings and owner-prefixed IDs, distinguishes a primary panel from a later summary and handles interrupted contact lines. [Column traversal](../src/document_ocr/synthesis/evidence/description.py), [core declarations](../src/document_ocr/synthesis/evidence/core.py) and [field recovery](../src/document_ocr/synthesis/evidence/fields.py) use aligned continuations, field boundaries and competing evidence. A subsequent HS caption, package total or origin can close a marks run. A product mentioning ACID is not automatically an ACID reference. Interrupted and unbounded products can remain unknown. In a separate stress test, 590 alterations of recovered descriptions and marks yielded 548 contradictions and 42 unresolved cases. No altered answer received support in that test.

[Allocation](../src/document_ocr/synthesis/evidence/allocation.py) and [equipment](../src/document_ocr/synthesis/evidence/equipment.py) now distinguish an equipment code from a package count using the column's evidence. In bill 31, `40PC` under SIZE/TYPE was competing with `24 PALLETS` under PACKAGES. A uniquely aligned, complete typed column establishes the platform interpretation. A package cell can still express 40 pieces. An unheaded or ambiguous occurrence is not forced into either role. Of 1,335 bounded observations the two captures of this one bill changed. In the fixed layout a seal ownership issue still blocks independent support for the equipment subtree.

The following compares the previous [v2 coverage](r37-stage-3-rendering-20261219/coverage.json) to [v3](r37-stage-3-full-bills-20261219/coverage.json) on identical files. These are changes to measurement. No training records were rewritten.

| Source | Supported before | Supported now | Populated total | Review / conflict / schema error |
|---|---:|---:|---:|---:|
| Raw 760 | 19,480 | 21,314 | 48,927 | 714 / 45 / 1 |
| Published training 624 | 16,140 | 17,683 | 40,383 | 596 / 28 / 0 |
| Synthetic holdout 89 | 2,170 | 2,374 | 5,367 | 79 / 10 / 0 |
| Real validation 60 | 759 | 790 | 3,416 | 48 / 12 / 0 |
| Real extension 89 | 1,072 | 1,132 | 5,678 | 74 / 15 / 0 |

Raw here means post-OCR, pre-assembly records. Raw row 724 fails schema validation at the delivery-agent address. Schema errors have no leaf matrix. Current support for descriptions is 43/621 in published training, 4/89 on synthetic holdout and **1/148 on the two real panels**. The principal reason to withhold a clean-data claim is the remaining blind area. A stricter reader that simply selects easily captioned descriptions would select for the synthetic convention.

| Supported positive / eligible | Regular before | Regular revised | Fixed | Conditioned |
|---|---:|---:|---:|---:|
| Descriptions | 9/95 | 7/95 | 94/95 | 94/95 |
| Marks | 3/122 | 3/122 | 122/122 | 122/122 |
| Placement package quantities | 217/291 | 213/291 | 271/291 | 275/291 |
| Delivery-agent name | 36/44 | 36/44 | 38/44 | 40/44 |

### Challenge the proposed answers with the same OCR

[The controls audit](../scripts/audit_r37_bills_controls.py) changes one relationship at a time on the same bounded input. It separates invalid schema/link mutations from semantically changed but valid proposals. Reordering keys and consistently reindexing rows must preserve the evidence multiset and disposition. Count a semantic challenge as fully distinguished only if **all** edited paths move from unanimous cited support to contradiction. An abstention gets no such credit. This is stricter than detecting an unrelated conflict somewhere on the page.

On the published 624, all 2,076 invalid structures were rejected as expected and all 900 reorderings were stable. The other 12,926 proposals were semantic challenges. Of 17,024 changed path pairs, 9,072 had original direct support. Of those, 3,765 became contradicted and 5,307 unresolved. None retained support. This last result alone would have missed an important error.

The first run also had 140 transitions from unresolved to supported on an altered path. We isolated 55 principal-field failures. In P1_0304 the heading “Importer / Consignee” had joined the shipper name and the consignee's address became an apparent shipper address. Another 38 omissions used a later summary to infer an empty address, four relied on an ID-only panel and 12 truncated a phone-interrupted address before a country line. Fixing those boundaries left all 55 altered claims unresolved and supported the 13 original addresses in the swap and truncation cases. Nine corresponding principal failures in the regular pilot were also cleared. The reader now distinguishes composite NOTIFY IMPORTER declarations and stops before import/export registration captions. The latter accounts for most of the initial conditioned-arm party contradictions.

There are **80 remaining child-level transitions** after omitting a delivery agent on 66 training bills, 52 countries and 28 contacts. The parent omission is contradicted on every one. On each regular 96 arm there are 20 child transitions, also confined to deleting the agent. Never accept a collection using child-only findings. The experimental arms had no unresolved-to-supported changed paths. These are finite controls with proposal-dependent eligibility. They do not measure false acceptance on new traffic.

| Fully distinguished mutations | Regular before | Regular revised | Fixed | Conditioned |
|---|---:|---:|---:|---:|
| Exchange two row counts | 12/28 | 11/28 | 26/28 | 26/28 |
| Exchange row and shipment totals | 11/36 | 10/36 | 33/36 | 33/36 |
| Exchange party names | 0/92 | 0/92 | 0/92 | 36/92 |
| Exchange party addresses | 0/82 | 0/82 | 0/82 | 33/82 |
| Exchange party identifier lists | 23/57 | 25/57 | 44/57 | 49/57 |
| Exchange ports | 13/92 | 13/92 | 48/92 | 61/92 |
| Omit description | 9/95 | 7/95 | 94/95 | 94/95 |

All four arms passed 312 structural and 136 reordering controls each. The 96 key reversals and 40 row reversals test harmless permutations. A 0/92 entry can arise from unsupported originals or abstention when the changed name is considered. It does not mean 92 false accepts. The [machine-readable controls](r37-stage-3-full-bills-20261219/controls.json) separate these outcomes.

## 5. Realism at the actual model input

[The new comparison](../scripts/audit_r37_bills_realism.py) uses the frozen tokenizer, prompt, source and per-page budgets, aligned Paddle spatial features, roles and page indices. The loaded references are 600 historical real training bills, 60 real validation plus 89 extension bills and the 624 published synthetic bills. The [earlier calibration](r37-model-input-realism-2026-12-19.md) verified the reconstructed encoder inputs against 773 cached cases. This pass uses CPU distributions derived from those input arrays. The joint view is a new histogram. There was **no neural encoder forward pass** in this experiment.

### How to read the comparison

1. Hash the configuration and reference files. Match proposals by seed and check target equality. Detect identical token sequences and full input arrays. Preserve page clipping and the number of bills eligible for each scope.
2. Keep tokens belonging to observed regions. Compare vocabulary IDs, geometry, reading transitions, token shape with position, and a joint view of the same token's page class, center, horizontal and vertical movement, shared-line flag, shape and boundary role. Geometry combines an 8 × 8 grid with 12 × 12 feature-size bins. Discretization is part of the metric. In particular, a 1% region height is an interpretable diagnostic, not itself the boundary used by every histogram.
3. Compute Euclidean distances between square-rooted normalized histograms with measured norms. Repeat 300 draws without replacement within a draw, seed 20261219. Use two document-disjoint historical groups A and B. For each member of A use the distance to its kth other A member as a local radius. **Coverage** is the fraction of A with at least one candidate strictly inside that radius. **Inside** measures which candidates enter any A neighborhood. Reverse the query to the pooled validation and extension panel for an additional real check. The reports include k of 1, 3 and 5 where supported, density, kernel comparisons, nearest distances and draw quantiles. The main table uses median k=3 coverage, 96 per pool.
4. Also balance by one, two or three-plus pages crossed with zero, one or two-plus containers. The common whole-document comparison across both experimental arms permits just 31 per pool. Common later-page support is only three. A third other neighbor is impossible at that size. The direct compact-layout comparison allows 60 per pool and the separate regular comparison 93. Do not mix these denominators or estimate uncertainty by treating 300 reused samples as independent replications. The 108-document historical bridge retains the old quotas with a different RNG stream.
5. The split is by document. Carrier and form-family independence is unverified. Egypt-heavy historical data are a structural reference, not an estimate of live UAE performance. No real donor was required to produce one of the compact layouts. The frozen Flow proposals still derive from a model trained on prior structural observations.

### What drove the failure

| First-page metric, median across bills | Historical real | Regular before | Regular revised | Fixed | Conditioned |
|---|---:|---:|---:|---:|---:|
| Tokens belonging to regions | 1,191.5 | 1,005.5 | 1,005 | 520.5 | 518 |
| Nonempty regions | 114 | 107 | 106.5 | 53 | 51 |
| Tokens per region | 10.34 | 9.30 | 9.28 | 9.80 | 10.20 |
| Region height, fraction of sheet | .00898 | .00969 | .00966 | .01176 | .01181 |
| Share of tokens in regions below 1% height | 75.1% | 51.5% | 51.6% | 1.7% | 0.5% |
| Single-token regions | 5.07% | 3.90% | 3.85% | 0% | 0% |
| Digit-token share | 19.8% | 21.3% | 21.5% | 33.3% | 33.4% |

The compact arms retain nearly the same number of tokens per region as real first pages. **It is the number and kinds of regions that collapse.** The inputs have fewer independent captions, short labels, surrounding contract and company material, larger words relative to sheet height and a much higher proportion of digits. In every one of the 96 matches, both alternatives moved farther from the nearest historical first page under shape × position. The median distance increases were 0.1114 and 0.1178. Even after balancing, historical geometry coverage was 67.74% for regular versus 9.68% and 12.90% for the two alternatives. Shape × position was 48.39% versus zero for both. With the validation and extension panel as query, balanced geometry coverage was 74.19%, 12.90% and 12.90%. Pagination alone cannot explain this.

Regular, fixed and conditioned joint inside rates were 64.58%, 61.46% and 63.54%, while coverage was 27.08%, 9.38% and 10.42%. There were no identical input copies within those arms. Median distance to a bill's nearest **other member of its own population** in reading order was 0.2288, 0.0401 and 0.0385 respectively. Bills cluster around a narrow subset of plausible forms. As a calibration, deliberately repeating one historical candidate scored 100% inside but 2.08% coverage on the joint view. Historical B reached 88.54% coverage and the pooled real panel reached 76.04%.

Conditioning on the available Flow outputs did improve some ownership decisions, but reading-order distance to history worsened on 74 bills, improved on 14 and tied on eight versus fixed layout. Geometry improved on 49 and worsened on 47. This is evidence against adopting this particular translation of Flow output. It does not test the ceiling of a retrained relational Flow model.

### Which result can justify which next step

The new experiments support two conclusions at once. There is substantial recoverable evidence when relationships are expressed explicitly, and much of the apparent gain comes from reducing the number of decisions a reader has to make. The regular arm's structural fixes have concrete benefits but have not established an overall realism improvement. Realistic data require variation in document function, competition and information placement as well as physically feasible groups. Extra legal paragraphs alone cannot supply that variation.

## 6. Next decision and experiments

**Keep Stages 2 and 3 open.** The [original exit tests](r37-synthesis-development-plan-2026-12-19.md#3-faithful-rendering) require supported relationships across layout engines and observation conditions. The 34 ordinary supporting decisions lost, the remaining role gaps, one real description recovered and zero fully verified proposals prevent that conclusion. Large-scale generation, training and a claim of surpassing R34v2 would be premature.

The following order is grounded in the results. The proposed effects are unverified until tested.

1. **Establish an independent structural reference.** Recover de-identified groups and relations from the original page observations described in the [Flow reprocessing study](r37-flow-architecture-and-reprocessing-2026-12-19.md). Keep a common lineage and family split. Review uncertain owner, continuation, title versus copy, split address, interrupted description, package level and seal associations with the proposal hidden. Count ambiguous and genuinely absent cases separately. Use the unresolved real examples, including hard negatives. This needs targeted structural judgments rather than a full MPCI relabel of the historical 600.
2. **Model the communication plan before selecting page count.** Start with a pooled statistical baseline over measured page purposes and groups, conditional on facts, available widths, row counts, entity lengths, reference burden and form family. Distinguish an optional back of terms, a separate freight page, a repeated reference, an actual continuation and a new disclosure. Give a planned page the specific material it must carry. Use a coverage check after placement. Retire or replan infeasible requests explicitly. No quota for extra sheets. For new domains replace the semantic roles and resolution policy while retaining anonymous group constraints and physical observations.
3. **Measure typography and grouping independently.** Use observed font and glyph extents where visible PDF text agrees with page pixels. Calibrate CSS to the distribution of **Paddle** box heights, widths, segmentation, margins and vertical pitch after capture, separately for title, caption, entry and fine print. Draw joint styles within a document. First hold plan and content fixed across typography changes. Then hold physical style fixed and compare authored group plans. Re-evaluate the exact same 96 only as regression controls. Use new seeds and held-out families for the investment decision.
4. **Separate planning from placement experimentally.** Use the same printable representation for measured versus proposed relationships crossed with measured versus proposed geometry. Compare fidelity, unsupported requests, full-path support, falsely accepted controls, family diversity, effective tokens, page cuts, document length, rejection skew and cost at fixed parent count. Include a repeated unchanged capture and a deliberately collapsed control. Declare expected gains and tolerances using independent real variation and measurement noise before opening the held-out results.
5. **Choose the learned component from the failure location.** If the same measured plan survives measured placement but loses relations under proposals, train conditional Flow on variable groups, cells, usable space, typography, content demand and previous realized page state. If valid placements preserve relations but generated plans omit important combinations, test a learned relational planner against the pooled model. Compare a joint generator only after both labels are dependable. Keep the physics, source checks, actual capture, independent reader and challenge set outside the generator. Use held-out performance and memorization checks to decide whether greater complexity buys anything.
6. **Test transfer only after these mechanisms survive.** Keep identical schema, tokenizer, initialization, token budget, schedule, selection and decoder. Compare the strongest validated synthetic control with the first improved candidate under paired seeds and a common real evaluation contract. Compare to R34v2 on genuinely shared fields, separately reporting new fields, record exactness, omissions and ownership errors. Use a separate UAE check when available. The [Stage 5 plan](r37-synthesis-development-plan-2026-12-19.md#5-transfer-and-scale) describes the training comparison.

The source conflicts should ultimately be prevented by a joint draw of equipment capacity, cargo quantities and mass, packing and tare, dates and declarations. The current exterior test supplies a rejection boundary only. It cannot authorize invented capacity curves, commodity weights or calendar priors. Recheck all dependent values after a deliberate scenario revision. Fixing an inconsistent final scalar in isolation would leave related claims stale.

## 7. Verification, cost and reproducibility

[The fixture guide](../tests/fixtures/r37_bills/README.md) contains exact commands for the CPU evidence and realism comparisons, portable source restoration, Chromium, native OCR, scoring and hash comparison. [Report hashes](r37-stage-3-full-bills-20261219/SHA256SUMS) and [compressed input hashes](../tests/fixtures/r37_bills/SHA256SUMS) pin the files. A separate clean replay from these portable proposals reproduced **both 96-case files byte-for-byte** through fresh PDF rendering, Paddle OCR and scoring. Source IDs and PDF metadata can change between runs. The comparison used the final pre-alignment targets and complete page arrays. No original PDF was used in that replay.

To recreate the current regular run from the project root, choose a new local directory. `python` is the training environment. The second interpreter is the project Paddle environment. These commands exercise one ordinary batch and leave every raw attempt in place.

```bash
set -eu
export PYTHONPATH=.:src:scripts HF_HUB_OFFLINE=1 PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True
out=$(mktemp -d)
python scripts/run_pillar1_validation_batch.py --phase generate --n-docs 96 --base-seed 9501170 --out-dir "$out/ordinary" --large-carrier-ratio 0.5 --large-carrier-brand-swap-prob 0.15
environments/paddle-ocr/.venv/bin/python scripts/run_pillar1_validation_batch.py --phase ocr --out-dir "$out/ordinary" --device gpu:0 --n-workers 1 --cpu-threads 2 --preview-limit 0
python scripts/probe_r37_bills.py baseline "$out/ordinary" "$out/ordinary.jsonl"
```

The historical production replay, isolated before/after renderer snapshots and timings were measured locally during development. Their source snapshots, full private capture ledgers and working PDFs are not redistributed. The compressed panel preserves both ordinary OCR inputs. The earlier compiled resumed fixture has a new current digest for the changed renderer. The archived digest was preserved. The other eight boxed examples were checked against their pins.

### Validation

* **1,466 tests passed**, 15 warnings, 284.02 s pytest, 286.38 s process, 1,505,020 KiB peak RSS. The warnings concerned multiprocessing fork use and LoRA initialization. The final regression run used CPU mode, local caches and training Python with the synth environment's pytest available. No external model download, extractor training or Flow checkpoint update was needed.
* The run covered `tests/test_r37_*.py`, `test_audit_r37*.py`, baseline and evidence replay, HTML and Jinja, direct layout, declared packages, ISO equipment, tanks, continuation Flow, template compilation, post-OCR alignment, validation gold, R35 linguistic and schema tests, Paddle reflow, tokenization, spatial embeddings and checkpoint evaluation. New tests include [source-to-native replay](../tests/test_r37_bill_plan.py), [cargo](../tests/test_r37_bill_cargo.py), [parties](../tests/test_r37_bill_parties.py), [assignment](../tests/test_r37_rider_assignment.py), [lineage](../tests/test_r37_capture_lineage.py), [acceptance](../tests/test_r37_acceptance.py), [source plausibility](../tests/test_r37_plausibility.py), [multiline goods](../tests/test_r37_multiline_goods.py), [multiline owners](../tests/test_r37_multiline_parties.py), [typed columns](../tests/test_r37_size_package_collision.py), [adversarial controls](../tests/test_r37_bills_controls.py) and [input comparison](../tests/test_r37_bills_realism.py).
* Targeted Ruff and mypy checks passed. Source hashes were checked across the final evidence runs. All four fresh panels and five archived panels returned the expected negative release decision with `--require-complete`. No observed source was clipped. The raw schema failure has no tokenization result.
* A fresh production builder smoke with two attempts per shard, SFT target one, RL target one, one GPU OCR worker and two CPU threads completed in 94.54 s, 3,218,496 KiB RSS. Resume took 3.13 s, 145,684 KiB. Paths, sizes and modification times of all 22 outputs matched. The frozen validation file retained its hash. Both candidate records separately received `review`. No split was promoted.

### Performance and trade-offs

These are local measurements on WSL with the training and Paddle environments. Wall times include startup unless identified as warm. Some runs overlapped other checks. RSS, process-tree PSS and traced Python allocations measure different things. Do not combine them.

| Component and workload | Time | Memory and interpretation |
|---|---|---|
| Isolated 624-bill renderer, six paired rounds | Median wall 8.619 → 7.863 s, CPU 3.484 → 3.157 s | Separate process RSS 139,564 → 140,048 KiB, including input and disk |
| Chromium on 76 changed bills, four interleaved prints per arm | Mean batch 4.964 → 5.056 s, +1.21 ms per changed bill | Tree PSS sampled every fifth document 316.85 → 321.38 MiB. Restored terms add material |
| Predecoded plausibility, 809 targets | 4.33 ms total, 5.35 µs per target | 5,368 bytes peak transient Python allocation. 10,028 randomized exact-boundary comparisons checked |
| Candidate assessment, ten alternating CPU pairs on revised ordinary records | Same 90 nonconflicting inputs, medians 792.60 → 803.11 ms. All 96, 867.49 → 826.57 ms | Against the same assessor with ledger and conflict checks removed. Traced peaks 4,003,451 → 4,002,097 bytes for 90 and 4,469,649 → 4,001,963 for 96. Early exclusions reduce total work |
| Party verification, 862 predecoded records | Three rotated runs, median 2.218 → 2.090 s | First 75 traced peak 463,338 → 464,184 bytes |
| Core and field verification, 624 predecoded records | Median 814.4 → 682.6 ms and 446.9 → 420.1 ms | First 80 traced peaks 13,927 → 13,731 and 26,367 → 26,240 bytes |
| Allocation and equipment recovery, 1,335 observations | Ten alternating pinned passes, median 839.59 → 829.49 ms and 440.12 → 446.14 ms | Equipment adds about 4.5 µs per input. Prior 1,239-input traced peaks 51,163 → 51,028 and 18,506 → 18,744 bytes |
| PDF color audit, same replays | Two alternating pairs, 8.38 / 8.17 → 6.98 / 6.66 s | RSS 96,880 / 97,220 → 93,160 / 92,240 KiB |
| Full experimental pair preparation | 7.09 s, 192 bills | 204,120 KiB RSS. Pure compilation about 0.12 s and placement about 0.70 s per 96, excluding printing |
| Single worker reference capture | Initial 95.35 s, streaming 91.75 s | 3,595,168 → 3,394,620 KiB RSS. Native receipts byte-identical. Only one bill of BMPs staged at a time |
| Physical and evidence scoring | Fixed 40.62 s, conditioned 41.16 s | 1,394,012 and 1,395,252 KiB RSS, includes rerasterization |
| Ordinary phases, 96 bills | Revised generation 18.14 s. Full OCR phase 180.56 s before, 196.69 s revised | Generation RSS 766,384 KiB. OCR 3,830,924 → 3,773,128 KiB. Concurrent workloads and different printed content confound this end-to-end difference. No OCR speedup or parity claim |
| Input audit, 300 draws | 43.23 s and 46.64 s, identical report | 1,190,372 and 1,190,564 KiB RSS. One sparse feature view at a time, quadratic distance matrix. Bound population sizes for larger studies |
| Published 624 semantic challenges | 122.25 s versus 18.94 s for a single evidence pass | 1,184,956 versus 1,183,540 KiB RSS. This audit is offline and outside generation |

The regular renderer does less work in Python. Denser terms can increase the downstream token cost even with fewer pages. At a fixed training budget that affects how many independent shipments the extractor sees. The two compact arms save tokens by dropping much of the surrounding context and are unsuitable as evidence of a better quality/cost trade-off.
