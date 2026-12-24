# R37 Stage 2 · Can the model recover the proposed answers?

19 December 2026 · [Development plan](r37-synthesis-development-plan-2026-12-19.md) · [Frozen control](r37-synthesis-baseline-20261219/README.md) · [Stage 1](r37-stage-1-reproducibility-2026-12-19.md) · [Rendered fixtures](../tests/fixtures/r37_evidence/README.md) · [Review estimates](r37-stage-2-evidence-20261219/review.json)

**Follow-up.** The [Stage 3 report](r37-stage-3-rendering-2026-12-19.md) records the replacement-section experiment and the v2 evidence replay. This report preserves the original measurements and recommendations for comparison.

## Decision

**Keep the output at candidate status.** We reproduced contradictions introduced before OCR, corrected several of them at their sources, and verified the effects through real rendering and OCR on controlled examples. We can now test whether the same printed quantities and identifiers remain attached to their intended owners. A complete shipment-level release still needs stronger coverage. No new extraction model, learned planner or production Flow checkpoint was trained. These measurements do not establish an F1 gain.

The most informative comparison here uses the same intended disclosures in two renderers. On clean diagnostic forms the designated checks supported every unambiguous original, isolated all three ambiguous cases and caught all 40 invalid proposals. On nine first-page boxed compiler cases all nine remained unresolved. One control exposed a representational loss even before rasterization. A mixed-unit plan has two different per-equipment nouns, but its projection into the current R35 target has no such relationship. The compiler chose one noun for both. Better OCR or additional geometry samples cannot recover a distinction already lost upstream.

Three kinds of conclusions have different evidentiary strength.

1. **Confirmed source defects** have a source path, a reproducer and a known expected behavior. Examples include shipment quantities duplicated on rows, missing setpoints, fabricated payment entries and closed package families assigned to the open category.
2. **Verifier conflicts and abstentions** describe the limits of an independent interpretation of OCR. They can come from the target, renderer, observation, policy or verifier. A conflict is a review priority. An unresolved case never earns correctness credit. No archive target was rewritten from a prediction.
3. **Transfer hypotheses** remain subject to a matched training comparison. Whatever the eventual effect size, teaching contradictory row scope or learning unobserved values is undesirable supervision. The same interventions can also change length, yield and the frequency of hard cases. Keep those changes measurable.

### Scope of the evidence

- The frozen 760-attempt v3+ batch comprises 624 training records, 89 synthetic holdout records and 47 historical exclusions. Use the actual file membership. The published split field alone does not distinguish the two accepted files.
- The 60 and 89 real validation bills are diagnostics for the verifier. Their targets are proposed answers for comparison. They are neither new ground truth for training a generator nor an estimate of performance on live UAE imports. A flag against one of them does not establish a labeling error. The data are already exposed to previous investigations.
- The 33 controlled and nine boxed documents have diagnostic, synthetic content. They were never added to training. They expose specific mechanisms under deliberately simple conditions. The controls informed implementation, so they are regression tests. An independent form-family holdout remains necessary.
- The historical real 600 were left untouched. No external labeling calls were made. Source changes apply to new draws. A new source or phrase bank invalidates earlier generation receipts by design.

## From shipment to model input

The [runner](../scripts/run_pillar1_validation_batch.py), [lineage module](../src/document_ocr/synthesis/evidence/lineage.py), [builder](../scripts/build_r35_donor_free_dataset.py) and [recipe](../scripts/r37_shard_recipe.py) now keep forward records outside the model payload.

| Boundary | What is bound and what can be checked |
|---|---|
| Before scenario sampling | A logical shipment key is assigned from the scenario seed. The seed sequence is verified against the batch index. The same seed alone does not prove unchanged content. |
| After sampling and before rendering | A variant binds the logical key and the hashes of sampled and realized target projections. A layout binds that variant to the plan, seeds, conditions, page sequence and blueprint. The scan choice and batch context distinguish a capture request and an attempt. Inspect `generation_lineage.jsonl` for sampled values, differences, manifest digest and HTML identity. |
| Rendering and observation | `capture_lineage.jsonl` binds the generation row, Paddle configuration, PDF and raster digests, dimensions, profile and transform, normalized native output, ordered-to-native permutation, page digest, alignment decisions, target changes and final raw record digest. Production requires fresh Chromium/PDF frames. Optional reused PNG observations cannot satisfy that requirement. |
| Selection | The per-shard decision ledger retains the upstream identities, eligibility, reason, target digest and later deduplication or quota outcome. A schema exception stops selection and records the unvisited tail separately. Completed receipts bind the sidecars, preview files and records. |
| Independent comparison | The offline audit reads only the document ID for bookkeeping, the proposed target and serialized pages, then reconstructs the configured spatial encoder input. No sampled target, template ID, pool, intended owner, alignment hint or review key reaches recovery. |

The distinction between identity and equality matters. A shared requested draw can produce different bytes. Compare the content hashes as well. The original sampler still couples several stochastic decisions. These IDs do not create independent random streams or justify treating two edited shipments as the same facts. Successful generations and captures can be verified. A complete cost and retry ledger for failures before a batch emits its records is still open. Digests of retired binary files are provenance, not a way to reconstruct erased files. Keep binaries in controlled investigations where another audit needs them.

### Two checks with different information

The [forward trace](../src/document_ocr/synthesis/evidence/intent.py) has explicit fact keys, owners, roles, typed values, applicable units and package levels. Separately keyed mentions carry the group, heading, printed surface, disclosure kind and joining rule. An independent registration maps each printed occurrence to pinned OCR character ranges. Projection must reproduce those exact fragments. Two occurrences cannot consume the same characters. A split name can map to two regions and separate fields can occupy disjoint parts of one region. Every fragment resolves to the encoder token interval and OCR box. A planned omission has no registration and no automatic evidence of absence.

For the [registered subset](../tests/fixtures/r37_evidence/registered_mentions.jsonl), 11 controlled documents have 39 selected facts, 40 printed occurrences including one booking distractor, one planned omission and 46 OCR fragments. All printed occurrences survived. Changing 8 to 13 on the first row while retaining 8 elsewhere breaks the original registration. Word counts cannot catch that change. These hand-registered captures ground the interface. They cannot establish complete automatic occurrence mapping for arbitrary legacy HTML. The remaining controlled pages have a weaker separate per-page word multiset check, including repetitions, in addition to independent semantic verification.

The [reverse comparison](../src/document_ocr/synthesis/evidence/verification.py) starts from bounded Paddle page objects. Each family recovers observable values and relationships before comparing with the proposal. [Findings](../src/document_ocr/synthesis/evidence/__init__.py) carry the path, verdict, reason and source spans. The verifier never repairs the proposal. A separate proposal hash detects mutation. Structural checks can reject impossible links even when no legible quantity exists.

The [observation builder](../src/document_ocr/synthesis/evidence/observation.py) uses the configured prompt, pinned tokenizer, page budgets, trainer's spatial alignment and document limit. It traces tokenizer offsets instead of looking up a string in a second tokenization. Repeated digit strings, punctuation, text resembling a page separator and multiple byte tokens sharing one character have dedicated tests. Empty regions keep their indices but supply no evidence. A bisected final region is withheld entirely. A clipped record remains under review even if an individual finding looks decisive. Overflow under an error policy is recorded distinctly. Character and token intervals are half-open. Page and region numbers in receipts are zero-based. The human-readable review packet numbers pages from one.

On the 624 + 60 + 89 cached examples, the five encoder arrays, lengths and truncation flags agreed with the training path on all 773 cases. There were 1,693,155 input tokens and 140,120 complete nonempty region spans, no cuts, and 4 / 7 / 45 empty regions in the three cohorts. The array checks cover IDs, attention, spatial pages, roles and features. They establish observation parity for these examples. They say nothing about the correctness of their targets.

### A score permutation that ordinary text comparison misses

The old worker reordered rectangles and then used each new index to retrieve the original recognition score. A stable permutation is now constructed before assigning the scores. Repeated identical boxes and text use their original occurrence order. Replaying a sorted page from the normalized native observation checks the permutation, text, box, score and digests. A regression example includes two otherwise identical regions with different confidences.

On the separate historical Paddle corpus at `artifacts/paddle-ocr/filtered-bl-swb-max5-1918-ppocr6-v1`, 340,381 lines across 3,717 pages included seven empty pages. The sort moved 8,620 positions on 1,138 pages. The erroneous join would change four-decimal scores on 8,196 lines across 1,132 pages, while preserving all text, rectangles and sorted indices. These are counterfactual counts on that corpus. Historical synthetic native order cannot be recovered from its sorted rows. Scores affect diagnostics and consumers that use confidence. They are absent from the five measured encoder arrays.

## Assembly and audit now agree

The [shared decision](../scripts/r37_acceptance.py) runs page validation, spatial text serialization, verbatim alignment, disjoint-segment checks, contradiction checks, schema canonicalization, single-item link validation and leaf checks. The [standalone audit](../scripts/audit_r35_sft_batch.py), runner audit and builder use the same path before deduplication and quotas. A schema exception can be counted in an audit while a production build must abort. The [archived replay](../scripts/replay_r37_baseline.py) explicitly selects the historical control policy so the original failures remain measurable.

| Historical batch of 760 | Eligible | Other rejected | Schema failures |
|---|---:|---:|---:|
| Original standalone report | 714 | 45 | 1 |
| Full historical assembly control | 713 | 46 | 1 |
| Current common decision | 713 | 46 | 1 |

Every current eligibility bit matched historical membership, including 624/624 train, 89/89 holdout and 47/47 excluded. Every accepted canonical target hash matched the [frozen ledger](r37-synthesis-baseline-20261219/attempts.csv). P1_0289 is accepted with a stale description, as detailed below. P1_0598 fails its disjoint consignee address. P1_0724 is a schema failure in the delivery agent address. The batch audit consequently exits 2. Validation overlap was zero against the 149 configured reference bills. The old 25,147/25,216 leaf tally and the new 24,560/24,594 use different populations. Nineteen rows failed before leaf enumeration in the new report. Do not treat the percentage shift as improvement.

The single-item invariant follows [R35 §17](../src/document_ocr/labeling_agents/r35_validation_gold.py). Every emitted parent must be linked exactly once even when individual counts are absent. Foreign or duplicate links fail. Multiple goods items have different possible scopes and this rule is expressly limited to a single item. All 760 archived proposals have one goods item, 663 with equipment and 97 without. The new invariant changes none of those accepted originals. Across 276 eligible mutation pairs each, it caught every dropped link and every duplicate. The absent-parent control already failed historical assembly. Count swaps still satisfy this structural check and require independent observation.

A smaller bookkeeping defect surfaced while checking the new alignment history. `N/M` previously incremented the exact counter without a corresponding event or any OCR search. A controlled page containing no mark reproduced the false receipt. The aligner now records an actual isolated literal match or an unaligned event. The current policy rejects an unsupported `N/M` including the accidental substring in `IN/MASS`. All 68 historical raw proposals containing this exact mark had the literal in OCR. Correct attribution to a marks region remains a separate check.

Production output is explicitly marked `evidence_verification: pending`. The builder still creates candidate splits and can emit a training configuration when requested. Its structural checks are enforced immediately. The deeper analysis is a separate offline command. A cleared assembly receipt does not authorize an evidence or transfer claim. Running the offline audit does not mutate the build manifest.

## What changed in generation

### Allocation scope and missing temperatures

A shipment can have one package total and still have no per-equipment allocation. The [scenario sampler](../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py) builds links consisting of the equipment identifiers alone in this case. The first-page realizer already constructs a separate dictionary of explicit quantities. The [continuation renderer](../src/document_ocr/synthesis/direct_layout/flow_continuation_renderer.py) used a summary string as a fallback whenever the row quantity was missing. Both flat and tabular modes could therefore turn a shipment statement into one numeric claim per row.

Among the 760 raw bills, 330 had multiple containers. Eleven had a shipment total with all placements unquantified. Eight printed that aggregate against equipment on a continuation, affecting all 42 such rows. The other three had no matching continuation rows. The source HTML proves this happened before OCR.

| Historical attempt | File | Affected rows |
|---|---|---:|
| P1_0088 | Training | 1 |
| P1_0137 | Training | 6 |
| P1_0212 | Training | 7 |
| P1_0358 | Training | 2 |
| P1_0422 | Training | 9 |
| P1_0613 | Training | 13 |
| P1_0649 | Excluded | 2 |
| P1_0716 | Synthetic holdout | 2 |

The independent observation check found exactly the 38 contradictory row counts in the six training examples. This agreement with a separate forward HTML inspection matters more than a generic pass rate. Only an explicit per-row quantity may populate the row. Missing cells stay blank or use a nonnumeric separator in flat text. The last applicable equipment rider can carry a separate summary. Split covers that already declare the total retain it. Partial rows cannot inherit a remainder. A numeric zero is distinct from an absent value.

A second renderer branch suppressed reefer settings when a table also had per-container measurements. P1_0137, 0146, 0495, 0562, 0635 and 0651 had 54/54 labeled settings missing from both the relevant HTML and OCR. The measured branch now prints the signed temperature and scale with the equipment. An unknown scale is an error. On the six-equipment P1_0137 reproduction, the rider went from seven 181-pallet declarations to one, and from zero to six setpoints. CPU Chromium PDF text retained all 54/54 settings on six controlled sheets. CPU PP-OCRv6 recovered six exact `TEMP: +53.6 DEG F` occurrences and a separate single `181 PALLETS` total on the P1_0137 reproduction. These tests reuse equipment and package facts with controlled layout and measurements. The original rider abbreviated pallets to PLTS. They are not byte-identical recreations of the archived draws.

The independent verifier on the training archive found no candidate setpoint at all on 0137, 0146, 0263, 0280, 0421, 0440, 0495, 0534, 0562 and 0635. Only the subset with source confirmation can be attributed to this renderer branch. A missing candidate can also reflect an unrecognized presentation or lost OCR. The [scope tests](../tests/test_r37_continuation_scope.py) cross explicit, absent and partial quantities with both rendering modes and measurement settings.

### Bare counts and conflicting package families

The sampler permits a numeric quantity without a family. The [HTML compiler](../src/document_ocr/synthesis/direct_layout/html_realizer.py) supplied the noun `PKGS` in that case. P1_0274 has `34 PKGS` at first-page region 64 and P1_0361 has `655 PKGS` at region 52. Both appear in HTML and OCR. An explicit package noun supports a family. A column caption indicating where counts belong has a different function.

The shared count formatter keeps bare digits in dedicated columns and labels out-of-column counts. The same semantics apply to summaries, description prefixes, stacked rows, slash rows and riders. Across 11 styles × 20 seeds, phantom nouns dropped from 220/220 to 0/220 for quantity-only renders. All 220 paired CARTON HTML hashes were identical before and after the change. See the [bare-count controls](../tests/test_r37_bare_packages.py).

I also captured three one-page quantity-only and three carton controls with Chromium, PDFium and the production GPU Paddle worker at 200 dpi, using the boxed `rows` blueprint, seeds 0, 1, 8 and 34/655/689. The three bare captures retained both labeled row quantities and the total, with no trailing family added to those values. The three typed controls retained both row nouns. In one typed control the summary noun wrapped into fragments. None of the six merited complete allocation verification. A separate count column, a joined ID, a split label and an ambiguous total still require reliable association. This is a concrete example of successful text survival with unresolved meaning.

The [bank generator](../scripts/generate_pillar1_phrase_bank.py) also instructed its source to put TRAYS, BINS, SLABS, INGOTS and TUBES into the open category. They already have closed R35 families. Five of ten open rows among 76 commodities conflicted with the schema. P1_0131 printed INGOTS, 0511 and 0614 printed TRAYS, and holdout 0672 printed SLABS. The [source policy](../src/document_ocr/synthesis/direct_layout/package_policy.py) validates category, material, qualifiers and allowed noun shape at generation, load and [sampling](../src/document_ocr/synthesis/direct_layout/open_vocab_entities.py). The offline correction handles only an exact unambiguous noun. Ambiguous phrases fail validation. BASKETS and TINS were left unchanged. Additional synonym rulings require separate evidence.

**Local data change.** `data/synthesis/pillar1_carrier_phrase_bank_v2.json` is ignored by Git. Its five affected family and noun pairs were corrected locally. The previous bank SHA-256 was `ba454cca4302c5fb39171874cd6779631440de6d424fe67480c4b67d475cd4b6`. The corrected SHA-256 is `8e7258ce8a1de200b710b5d47c8237fd4369a120a6cb85e1049348bce81ddb29`. The previous file is retained locally at `artifacts/r37-stage-2-evidence-20261219/original-phrase-bank-ba454cca.json`. It is also ignored by Git. A fresh checkout with the old asset must run the correction on that asset into a new destination, verify it, and install the verified bank. No model request is needed.

```bash
python scripts/generate_pillar1_phrase_bank.py --correct-package-families "$OLD_BANK" "$NEW_BANK"
sha256sum "$OLD_BANK" "$NEW_BANK"
```

The offline replay reproduced the corrected file exactly. All 3,000 direct draws retained the commodity selection. Only 21 selections involving corrected entries changed their payload or following RNG state. Three of 700 complete scenarios changed, at seeds 36, 260 and 605. Seed 36 moved from two to three containers and 2,928 to 4,392 packages. Closed categories change modifier and quantity eligibility, subsequent RNG consumption and sometimes unrelated fields. Comparing old and new scenarios by seed alone would misattribute some differences to rendering. Pin the pre-render facts, compare realized hashes and report changed scenarios separately. See [source regression tests](../tests/test_r37_phrase_bank_packages.py).

### Equipment surfaces

The [equipment contract](../src/document_ocr/synthesis/container_semantics.py) distinguishes mechanical refrigeration, heating capability and insulation. Four rows of P1_0137 used `40RF` or `40 RF` for high-cube targets, which the project reads as standard height. Four independently linked type mismatches across P1_0495, 0613 and 0635 had R1 for refrigerated-only targets. More occurrences coexisted with matching-size targets but could not be tied to a specific parent with the same confidence.

The [BIC type designation table](https://www.bic-code.org/type-code-designation/) distinguishes R0 from R1, H5 from H0, and a platform P0 from a fixed-end P1. It also lists KL as the tank group. The [size code table](https://www.bic-code.org/size-type-code/) explains the encoded dimensions. Compact carrier labels follow the repository's reviewed conventions and are distinct from literal ISO codes.

The weighted alternatives now use R0 for refrigeration alone, H5 for insulation and P0 for a plain platform. The tank pool uses the reviewed `22KL` form and the high-cube insulated pool no longer substitutes a standard-height compact alias. Compact prefixes preserve applicable height and type distinctions, including reefer, insulated, platform, tank and dry bulk. The [round-trip tests](../tests/test_r37_equipment_surfaces.py) check all 21 coded entries and 56 observed prefix forms across 18 weighted pools. Downstream RNG states agreed over 72,000 draws for the compared paths. Natural language still needs distinct treatment. The shared reader can misinterpret `20' DRY BULK` and `40'HC INSULATED` or miss six other free-text variants. The independent evidence path abstains on those two known ambiguous parses. This work does not certify every possible unsampled combination.

### Freight payment

There were 552 training bills with an arrangement, 23 with only a locality and 49 without freight. A freight schedule inserted `PREPAID` whenever no arrangement existed. Seven of the 72 unset cases had 95 such cells in HTML. P1_0738 added 15 more in the holdout. The fallback is removed. An empty arrangement leaves an empty cell. The locality survives independently. Paired replay over two engines, eight seeds and six freight states removed 383 invented entries from 32/96 documents. Every other HTML byte matched, including all 64 explicit controls.

P1_0600 printed 12 invented PREPAID entries alongside CHENGDU, CHINA. A new controlled ten-row schedule based on that context used seed 9310183, archived CSS and a 215 dpi digital raster. The old absent case was byte-identical to the explicit PREPAID control. After correction, OCR found zero payment boxes in the ten empty cells and exactly one PREPAID per cell when selected. Both retained the same payment locality. Assignment was measured by OCR box centroid inside the corresponding DOM cell, normalized to page dimensions. This verifies the actual model input for the intervention. A detected schedule does not automatically imply a shipment-level term.

The [R35 gold prompt](../src/document_ocr/labeling_agents/r35_validation_gold.py) also offered `as_arranged`, which the actual [FreightV7 schema](../src/document_ocr/label_schemas/bill_of_lading_v7.py) does not accept. The shared prompt now lists the permitted choices including `third_party` and leaves unselected options, charter references and “as arranged” unspecified. Prompt version v5 prevents reuse of earlier gold responses under changed instructions. The archive had 16 absent cases with freight and charter language and eight with “as arranged”. Such text alone supplies no selected mode. This policy change affects future labeling runs, with no automatic relabeling of prior validation records. See [payment tests](../tests/test_r37_freight_policy.py).

### A stale description still passes assembly

In P1_0289 the historical goods description contains a captioned seal between commercial phrases. The source seal also appears as an equipment attribute. The current assembly path preserves the already contaminated archived string. A new field check independently recovers equipment seals first and flags a captioned copy inside the proposed description. This finds exactly that one case in the 624, with no such conflict on the 89 synthetic holdout or 149 real bills. An unowned seal line or similar product number alone cannot trigger the rule. The original commercial wording is never reconstructed from the answer. Starting from the pre-OCR manifest is a different experiment from starting from the post-OCR archive.

## Controlled observations and interventions

The [capture and replay command](../scripts/probe_r37_evidence_families.py) uses a deliberately simple print plan, a separate answer file, variant proposals and pinned, normalized Paddle outputs. Chromium renders PDFs. PDFium rasterizes them at 200 dpi, digital profile. The production PP-OCRv6 medium worker captures native lines. The probe verifies membership, HTML identity, native replay, region order and page shape, then applies the actual configured training tokenizer. No template ID or registered location is passed to the reverse checker. The [fixture guide](../tests/fixtures/r37_evidence/README.md) contains both fresh generation and offline replay commands.

| Intervention family | Independent question |
|---|---|
| Allocations, 16 controlled forms | Can 8 and 13 be assigned to MSCU1234566 and TGHU2345689 rather than picked up from crossed volume values, an unrelated legal clause, a repeated summary or the shipment total of 21? |
| Parties, 17 controlled forms | Can the same words continue a company name, begin an address or belong to a neighbor? Does a moved explicit declaration follow its owner? Does the same number become a booking, repetition, second identifier, different type or different owner under the right caption? |
| Boxed compiler, nine forms | Does the actual first-page compiler deliver the same evidence as the controlled print when given the projected R35 data? |

The allocation suite includes reversed rows, an actual continuation, intervening terms and a repeated header, an exchanged assignment, total only, rows only, one missing count, no equipment, one equipment, invalid check digit, an obscured ID, inline alternatives, nested packages, unequal units and a conflicting repeat. A one-container total may supply the row under the extraction rule. There is no sum when the document omits the total, no subtraction to fill a missing row and no automatic repair of an obscured ID.

The party suite crosses owner, caption, column order, declaration position, explicit repeated and genuinely different IDs, same digits with distinct types, competing offices, alternate delivery headings, empty and occupied boxes, same-region and multi-region name/address boundaries and port versus party countries. It compares exact projected objects, role occupancy, required paths, list contents and absences. Distinct typed ID pairs can be reordered without changing their meaning. The verifier preserves unsupported cases when boundaries or owners are ambiguous.

**Measured controlled results.** Two captures of the 33 documents and 37 pages reproduced the same OCR. All 30 clear originals matched their designated family. The conflicting quantity, uncaptioned name/address and unowned tax reference stayed unresolved. All 40 corruptions contradicted every designated changed path. One valid ID list permutation also passed. No designated original path was skipped. No source was clipped. These are family-level checks. Unrelated parts of a full bill have separate requirements.

All nine boxed cases across ten pages required review. Five also had checks missing beneath an unresolved parent. None had a definite contradictory leaf in that family. The `rows` capture split the total cell into `21`, `CARTO` and `NS`, and fused an equipment identifier and count into `TGHU234568913 CARTONS`. The `resumed` case added a page while retaining the two rows on page one. The `mixed_units` plan meant 8 cartons and 13 pallets. The projected package list plus equipment/count links cannot say which row owns which family. `alloc_pkg_index` selected one noun, producing 13 cartons in HTML. Even the controlled version's projected answer cannot validate a missing row-to-level relationship. The controller must carry that relationship independently and the rendering contract must consume it. Splitting a plausible 11-character prefix from arbitrary glued digits or assigning a package family by list order would manufacture evidence.

### Historical mutations with the same OCR

Keep separate the archived assembly decision, the structural control and the OCR-only decision. A mutation must alter a previously supported path to count as a demonstrated discrimination. Other conflicts on the same document are irrelevant. The counts below include abstentions, which the strict audit quarantines.

| Mutation on training records | Earlier result | Current result |
|---|---|---|
| Remove a parent and retain its placement | 276/276 rejected | 276/276 structural rejections |
| Remove a placement and retain its parent | 276/276 accepted | 276/276 structural rejections |
| Swap two unequal counts on the first eligible pair | 183/183 accepted | Both exact paths switched from supported to contradicted on 83, one on 24, unresolved on 76. Zero swapped pairs supported. |
| Remove shipper identifiers | 491/491 accepted | 210 contradictions, 281 unresolved. All 209 previously supported original lists changed to contradiction. |
| Remove the delivery agent | 297/297 accepted | 253 contradictions, 44 unresolved. All 253 supported originals changed to contradiction. |
| Exchange distinct singleton shipper and consignee identifier lists | 21/193 accepted | 126 contradictions, 67 unresolved. All 73 with both original lists supported changed to contradiction. Of the 21 old escapes, 15 were contradicted and six unresolved. |

The allocation controls run directly in the [offline audit](../scripts/audit_r37_evidence.py) with `--allocation-controls`. For the structural deletions only 222/276 original paths had independent positive evidence. Structural impossibility and positive recognition have different denominators. In the 89 synthetic holdout the corresponding counts were 33/33 missing parents, 33/33 dropped links and 21 swaps. Ten swaps changed both decisions, two changed one and nine were unresolved.

The party intervention probe used post-OCR archive records matched by attempt to the 624, before reapplying historical assembly. It removed complete fields or exchanged lists with different values, recording the changed path and checking the original support status. A missing comparison counted as unresolved. Of the 981 mutations, 589 were contradicted and 392 unresolved. On the untouched originals ten documents had apparent identifier conflicts, 601 required review without contradiction and 13 had all returned party findings supported. The ten include generic importer captions, competing interpretations of a commercial registration, and registration lines inside a notify block. These have not been adjudicated. Do not remove all equal-digit identifiers, increase delivery occupancy by fiat or automatically reject difficult party blocks.

Additional scoped probes measured the following.

- On 520 selected prepaid or collect synthetic terms, 509 flips were contradicted and 11 unresolved. On 136 corresponding real terms, 119 flips were contradicted and 17 unresolved. The seven training schedules with invented payment entries were flagged as ambiguous line-item scope. They do not become shipment-level contradictions merely because the same word repeats.
- The explicit-place recognizer supported 148/227 synthetic localities and 37/67 countries, versus 9/42 and 0/7 in the real diagnostic panel. Independent substitutions and removals flipped each supported declaration. Split localities, uncertain country suffixes and competing captions require review.
- The field-specific checks supported 923/2,159 seal numbers, 110/313 sealing parties, 63/159 temperature values, 6/6 VGM transcriptions, 18/835 marks, 39/50 package materials and 8/18 qualifier entries. First attributed seal-party flips were contradicted on 26/68 synthetic and 7/16 real cases. VGM support concerns printed transcription only. One real package flag involved 800 paper bags on 20 pallets with only the pallet level in the target. Further review is needed.
- Linked equipment recovery supported 808/1,895 populated values per axis on training and 41/384 per axis on the real panel. All 3,396 substitutions and omissions of previously supported values across the two axes and panels were detected. This conditions on a successful original read. Unheaded adjacent cells, unknown codes, references and conflicting qualifiers remain review cases.
- The caption-bound core check supported 3,168/13,927 training comparisons and left 10,759 unresolved. All 4,169 cited spans projected to exact OCR. Deleting and replacing each of the 359 explicitly recovered B/L numbers led to 718/718 contradictions. This says nothing about documents where the number could not be recovered.

### Where the unresolved swaps occur

I traced both changed paths in each of the 76 undecided training pairs, using the original allocation evidence before any mutation. The exact reasons were as follows.

| Original verifier reasons on the two paths | Pairs |
|---|---:|
| Both identifiers outside a confirmed equipment role | 43 |
| One outside a confirmed role and one unassigned count | 11 |
| Both owners unclear | 7 |
| One unassigned count and one unclear owner | 7 |
| Both counts unassigned | 5 |
| One outside a confirmed role and one unclear owner | 3 |

At least one ID lacked confirmed role evidence in 57/76. This does not mean the ID was illegible. To locate the difficulty, I compared native geometry for the proposed and exchanged counts. For each changed path I used the original identifier spans, searched for each decimal integer with no adjacent digit and asked whether it appeared in the same OCR rectangle or any rectangle with strictly positive vertical overlap on that page. Repeated mentions are allowed. The test deliberately knows both candidate counts. It cannot certify a quantity as a package count, exclude a matching seal or volume, or identify a column. Never use this as an acceptance rule.

| Original pair outcome | Changed paths | Original count only overlaps | Both overlap | Swapped count only overlaps | Neither overlaps |
|---|---:|---:|---:|---:|---:|
| Both assignments distinguished | 166 | 155 | 11 | 0 | 0 |
| One distinguished | 48 | 30 | 3 | 0 | 15 |
| Unresolved | 152 | 49 | 4 | 4 | 95 |

**All 152 unresolved-path counts appeared on a page with the associated ID.** Only four had a match in the same region and 49 more in another vertically overlapping region. The remaining 99 had no vertical overlap with the original identifier. Four of those even aligned with the wrong alternative. All 166 paths in the fully distinguished group had vertical overlap with the original. This contrast partly follows from a deliberately row-oriented verifier. It cannot establish an independent causal effect of row alignment on extractor F1. It identifies exactly where page-level word or number survival cannot measure attribution.

The immediate follow-up is to distinguish legitimate stacked allocations, cross-column continuations and repeated or displaced totals from true lost mappings. Preserve the edge from the amount to its row or wrapped group before layout, record its physical position, then compare that edge with recovery on bounded OCR. Group the results by whether a human can reconstruct the relationship. Improving the verifier and changing the renderer are different interventions and should be measured separately.

The following reproduces the overlap table from the training command below. It runs in the project root using the environment variables from the reproduction section.

```bash
PYTHONPATH=src:scripts "$py" - "$archive/train-624.jsonl" "$work/train/decisions.jsonl" <<'PY'
import collections, json, re, sys
from replay_r37_baseline import _mutations

def placements(target):
    return target["goodsItemDetails"][0]["splitGoodsPlacement"]

def relation(pages, spans, value):
    number = re.compile(r"(?<!\d)" + str(value) + r"(?!\d)")
    seen = False
    for span in spans:
        rows = pages[span["page"]]["regions"]
        box = rows[span["region"]]["box"]
        for row in rows:
            if not number.search(row["text"]):
                continue
            seen = True
            other = row["box"]
            if min(box[3], other[3]) > max(box[1], other[1]):
                return True, True
    return False, seen

groups = collections.defaultdict(collections.Counter)
with open(sys.argv[1]) as source, open(sys.argv[2]) as receipts:
    for row, receipt in zip(map(json.loads, source), map(json.loads, receipts), strict=True):
        assert row["documentId"] == receipt["documentId"]
        group = receipt["controls"].get("swap_row_counts")
        if not group:
            continue
        target = row["target"]
        changed = dict(_mutations(target))["swap_row_counts"]
        checks = {f["path"]: f for f in receipt["checks"] if f["verifier"] == "allocation"}
        for i, (a, b) in enumerate(zip(placements(target), placements(changed), strict=True)):
            if a == b:
                continue
            key = f"goodsItemDetails[0].splitGoodsPlacement[{i}].equipmentIdentifier"
            pins = [receipt["evidence"][j] for j in checks[key]["spans"]]
            original, seen = relation(row["pages"], pins, a["packageQuantity"])
            swapped, _ = relation(row["pages"], pins, b["packageQuantity"])
            if group == "unresolved":
                assert seen
            groups[group][original, swapped] += 1
print(dict(groups))
PY
```

## Full coverage accounting

See the [machine-readable audit matrices](r37-stage-2-evidence-20261219/coverage.json). For each panel `coverage` records schema path × presence × verdict, and `rule_findings` records normalized proposal path × verifier × result for decisions including parents and lists. The verifier inventory names the implementation, tests, scope and source SHA-256. The private command also emits per-document decisions, reasons and citations. These can quote OCR and stay outside the report.

| Panel | Documents | Conflicts | Review | Schema error | Verified | Populated leaf types with some support / observed |
|---|---:|---:|---:|---:|---:|---:|
| Raw synthetic | 760 | 42 | 717 | 1 | 0 | 108/119 |
| Published training | 624 | 24 | 600 | 0 | 0 | 105/119 |
| Synthetic holdout | 89 | 10 | 79 | 0 | 0 | 93/110 |
| Real validation | 60 | 12 | 48 | 0 | 0 | 71/100 |
| Real extension | 89 | 15 | 74 | 0 | 0 | 73/105 |

All five commands returned status 2 in strict mode. The full raw archive includes the two synthetic splits and must not be added to them. No proposal reached the source limit. The strict result of zero verified documents means coverage is incomplete. It does not imply every document is bad. The 24 flagged training documents do not estimate the error rate either.

| Non-null proposed values | Supported | Unresolved | Contradicted | Unchecked |
|---|---:|---:|---:|---:|
| Raw synthetic | 18,959 | 29,922 | 46 | 0 |
| Published training | 15,682 | 24,676 | 25 | 0 |
| Synthetic holdout | 2,131 | 3,226 | 10 | 0 |
| Real validation | 759 | 2,649 | 8 | 0 |
| Real extension | 1,072 | 4,586 | 20 | 0 |

The [coverage code](../src/document_ocr/synthesis/evidence/coverage.py) walks all 129 leaf types in the actual R35 schema. Each absent list or object contributes opportunities to check descendants, without guessing how many rows might be missing. It distinguishes explicit nulls from omitted values. On the training panel there were 3,263 supported omissions, 9,414 unresolved, 46 contradicted and **47,244 unchecked placeholders or omissions**, plus 453 supported and 45 unresolved explicit nulls. A placeholder is not a missing fact. The size of this number reflects a sparse schema. A material omission may be missed even on a document with no conflict. Future rules must distinguish blocked, inapplicable and genuinely absent cases with independent evidence.

A family can compare a parent, an entire role or a list. A positive parent never supplies an unverified child. An unresolved parent blocks downstream support. For example, 808 direct size decisions had supporting OCR, but only 694 survived the combined parent checks on training. This accounts for differences between the individual probes and the leaf matrix. The five families flagged 10 allocation, 10 party, four equipment, four field and zero core training documents. They overlap. Measured values are counts of decisions under these rules, without weighting by field importance.

| Verifier | Supported scope and boundaries | Tests |
|---|---|---|
| [Allocation](../src/document_ocr/synthesis/evidence/allocation.py) | Equipment identity, row grouping, ownership, direct counts, constrained single-equipment derivation, declared totals and package level. No unprinted sum or remainder. | [Allocation](../tests/test_r37_allocation_evidence.py) |
| [Parties](../src/document_ocr/synthesis/evidence/parties.py) | Role and block geometry, identity and address boundaries, contact and country evidence, occupied agent, typed reference sets, repetition and competing owners. Unknown scope stays unresolved. | [Parties](../tests/test_r37_party_evidence.py) |
| [Commercial fields](../src/document_ocr/synthesis/evidence/fields.py) | Shipment versus schedule freight, explicit payment place, bound seals, setpoints, VGM, marks, package wording and seal contamination. No ownership from disconnected digits. | [Fields](../tests/test_r37_field_evidence.py) |
| [Equipment](../src/document_ocr/synthesis/evidence/equipment.py) | Explicit size/type declarations in the same region or headed row and reviewed code semantics. Detached summaries and incomplete claims do not suffice. | [Equipment](../tests/test_r37_equipment_evidence.py) |
| [Core](../src/document_ocr/synthesis/evidence/core.py) | Caption-bound document identity, transport, route, dates, service and cargo fields. Competing declarations, implicit boundaries and unknown interpretations require review. | [Coverage and core](../tests/test_r37_evidence_coverage.py) |

Every populated field in these samples receives a decision, which can explicitly say that no independent declaration was found. Fourteen populated training paths have zero supported instances, including issue date, issue location, dangerous-goods flash point, original bill reference, origin identifier, open package wording, transshipment country and some contact channels. Descriptions were supported on only 19 of 621 populated training instances and zero of 148 real examples. The next high-value expansion concerns spatially connected multiline text with interruptions. A general threshold on document appearance cannot certify those decisions.

## Blind review and adjudication

The [sampling and scoring command](../scripts/review_r37_evidence.py) verified all 760 attempts against pinned file membership and the archived tokenizer, with 1,554 pages, a maximum of 8,342 tokens and no cuts. A seeded draw sampled two train, two synthetic holdout and two excluded attempts, without replacement within file strata. The sample seed was 20261219 and the packet digest `75197ff2d6f339417a5ed88ee4ab5f4240e8a94ec5441fd92fd73d06a15a1076`. It contained only shuffled case keys, proposed targets, page geometry and OCR references. Accepted bills used published answers. Exclusions used raw post-OCR proposals.

Two AI readers independently submitted one maximum severity, field, cited regions and rationale per bill. A third reading covered the two disagreements without opening the selection key or the individual judgments first. **This was an exploratory AI pilot.** All readers came from the same model family. The third reader received a general interpretation from reader B about freight clauses and email domains before adjudication. This may have biased the first decision on freight. The initial reading and subsequent schema-based reassessment are both retained in the [aggregate report](r37-stage-2-evidence-20261219/review.json). The latter was made after unblinding. No human reviewer participated.

| Historical attempt | File | Result after schema review | Reason |
|---|---|---|---|
| P1_0373 | Train | Minor | Notify address punctuation |
| P1_0636 | Train | None observed | Page one region 78 only references charter or contract payment. The initial adjudication incorrectly used `as_arranged`. The active schema requires omission. |
| P1_0738 | Holdout | Major | No selected mode in the proposal, yet a continuation payment column has 15 PREPAID entries. The direction of correction is to fix the renderer. The individual fees alone do not mandate a shipment term. |
| P1_0748 | Holdout | Uncertain | Short company phrase in the description column between declarations. The marks column shows equipment and seal. Attribution to a free mark requires review. |
| P1_0389 | Excluded | Major | A proposed delivery agent email changes an OCR domain character. |
| P1_0639 | Excluded | None observed | A wrapped email appears recoverable. This is a potential false rejection pending full review. |

Readers A and B agreed on severity and field on four of six bills. Across the three strata this gives a population-weighted agreement of 53.09% with a 95% interval of 1.18–99.47%. Initially there were three major judgments. Reassessment removed the one attributable to the prompt error and left the original two-reader agreement unchanged. The table gives raw sample counts and separately weights each stratum by its population share. Bounds invert the finite-population hypergeometric tails with a Bonferroni adjustment across contributing strata for each requested event.

| Highest severity | All six | Weighted estimate over 760 | Pointwise 95% interval |
|---|---:|---:|---:|
| Critical | 0 | 0% | 0–90.53% |
| Major | 2 | 8.95% | 0.26–92.11% |
| Minor | 1 | 41.05% | 0.39–97.76% |
| Uncertain | 1 | 5.86% | 0.13–91.58% |
| None observed | 2 | 44.14% | 0.53–98.29% |

Among four accepted bills the observed count of major defects was one, weighted 6.24% with interval 0.14–89.90%. Counting minor defects gives two of four, weighted 50%, interval 0.70–99.30%. The two excluded bills yielded one candidate false rejection, interval 2.13–97.87% for an exclusion judged free of observed defects. These intervals are too broad to justify any prevalence or release claim. They describe sampling uncertainty under fixed judgments and exclude reviewer error, family dependence and distribution shift. The review was useful for locating a policy conflict and demonstrating the need to inspect rejections.

For an actual release study, predeclare acceptable risks by severity, sampling unit, target confidence and treatment of unresolved cases. Draw a new set after freezing the policy and code. Use independent human reviewers, keep private selection keys separate, adjudicate before revealing the disposition, and sample enough independent forms to support the intended bound. Stratify by acceptance, pool, scope, page transitions and critical categories, keeping inclusion probabilities. Review the verifier's false positives and silent misses as well as generator quality. The existing tool implements the three archival file strata. It does not implement a future family-clustered design.

## Reliability and runtime

### Safety of replay

- The [capture tests](../tests/test_r37_capture_lineage.py) check reindexing, geometry, ties, generation identity, transforms, drops and worker failures. The [builder tests](../tests/test_r37_shard_recipe.py) additionally check production Paddle configuration, image digests, common PDF identity, target differences and alignment counters. A digest check cannot prove semantic accuracy.
- A full producer queue could lose a shutdown sentinel after five seconds, or block indefinitely after consumer exit. The former 60-second collector wait plus 30-second worker timeout also killed a healthy two-page CPU job after its first result. Enqueue and shutdown now poll liveness with bounded retries. The 90-second limit applies to lack of progress. A valid very slow page can still time out. Fault injection against 101 tasks and a 96-task queue with shortened test timeouts left no workers, feeder or published OCR output. A 5.2-second delayed consumer received its sentinel.
- The [publication guards](../tests/test_r37_publication.py) prevent a fresh output directory from refreshing already referenced shared shards, an individual shard from recreating a missing completion marker under a published reference, and a pilot from overwriting an existing production manifest. All three failures were reproduced before the change. They now fail before launching generation or OCR. Keep the `.published` digest pins with an external shards root. This protection applies to pins created by the current builder. Concurrent writers are unsupported. Never modify a source tree or asset set during a build.
- One attempted replay correctly rejected the changed source identity after a verifier file was edited while a build ran. The recipe fingerprints the entire package, even files unrelated to an individual draw. Fresh builds under a stable tree reproduced the generation and OCR bytes and replayed without writes. The initial run should be discarded. This check is performed on reuse and does not provide a transactional source snapshot mid-run.

### Measurements

Local WSL, RTX 4090, one GPU OCR worker and two CPU threads for the production smoke test. These are elapsed times including startup unless explicitly labeled in-memory. RSS is the largest reported process high-water mark, not total simultaneous process memory or GPU VRAM. Timings under varying host load should not be read as small speedups.

| Workload | Comparison and result |
|---|---|
| Standalone archive audit | Old 14.66 s / 235,872 KiB. Initial common-decision version 19.37 s / 240,132 KiB. Final 12.01 s / 244,212 KiB, saving 2.65 s against the old timing with about 8.1 MiB more peak RSS for the richer report. |
| Timed archive evidence run | Training 17.42 s / 1,189,044 KiB. Repeat 17.63 s / 1,189,848 KiB with byte-identical decisions and summary. Holdout 8.02 s, validation 7.12 s, extension 8.81 s, all raw 19.64 s. The separate audit adds work and loads the tokenizer. |
| Encoder observation, 96 warm rows | Ordinary alignment median 6.708 ms per bill. Observation with hashes and cuts 7.688 ms, +0.980 ms. Same process high-water RSS 1,179,980 KiB. Traced Python peak over eight rows 5,047,960 to 5,635,227 bytes. |
| Controlled capture and bounded comparison | 33 forms in 30.81 s / 2,336,520 KiB, repeated in 30.97 s / 2,373,608 KiB. Boxed capture 31.97 s / 3,549,160 KiB. Final bounded replay 5.49 s / 1,181,068 KiB and 5.18 s / 1,182,876 KiB respectively. Six extra package captures 25.69 s / 3,280,020 KiB. |
| In-memory training-panel checks | Full allocation verification about 0.61 s, equipment median 0.290 s, commercial fields 0.437 s, core plus coverage 1.519 ms per row. Party checks including mutation copies and tallying 4.389 s across 1,605 calls. These probes exclude different work and should not be added as an end-to-end benchmark. |
| Generation trace | Sixteen draws, 37 pages, identical HTML and generation manifest before source corrections. Two paired warm runs 2.082 / 2.068 s before versus 1.954 / 2.124 s after. |
| Capture trace and worker life cycle | On the same 11.46 MB bitmap and native observation, median postprocessing went from 0.88 to 8.05 ms including hashing and serialization. One-page CPU replay 73.39 s / 3,767,508 KiB before, 76.71 s / 3,816,700 KiB final, all 109 regions identical. Two-page CPU replay formerly terminated at 93.78 s, then completed at 130.12 s / 3,987,148 KiB with 211 regions. |
| Continuation scope | Eight alternating runs × 350 × 12 variants, median 31.905 to 30.083 microseconds per page. Peak Python bytes 15,028 to 15,055. Process RSS 82,416 KiB both. |
| Freight | Isolated 4,800 riders per arm, 24 alternating rounds, median 136.42 to 132.51 ms, peak 88,644 KiB. Full 96-document HTML timing varied, 0.991 to 1.026 s medians with overlapping ranges. CPU Paddle on blank versus explicit schedules 28.313 versus 31.151 s after startup, peak RSS 4,409,772 KiB. |
| Bare and typed package displays | Forty alternating 11-document batches per arm. Bare wall time 6.208 to 5.877 ms per bill. CARTON 5.755 to 5.679 ms. The paired CPU changes were within repeat noise. RSS 452,408 KiB. |
| Commodity source | Bank decode plus validation 0.308 to 0.365 ms on cache miss, traced peaks 474,782 to 474,734 bytes. Commodity draw 0.678 to 0.680 ms, peaks 62,813 to 62,869 bytes. |
| Equipment spelling | Five runs of 72,000 draws. Prefix formatting 523 to 439 ns per call, weighted form 670 to 672 ns. RSS 73,064 to 73,144 KiB. |
| Replay protection | Mocked two-shard unchanged resume, median of 32 runs 12.90 to 12.71 ms, RSS 83,996 to 84,160 KiB. Pilot repeat median 4.91 ms. |
| Review | Draw 1.53 s / 389,600 KiB. Score 1.24 s / 390,344 KiB. No model latency is included. |

The initial standalone slowdown was profiled. Resolving the same country manifest for both parties on every clean bill caused 1,426 unnecessary path resolutions. The [forensic audit](../src/document_ocr/synthesis/direct_layout/pretrain_validation.py) now passes its loaded registry to the [party resolver](../src/document_ocr/synthesis/direct_layout/zone_mix.py). The shared path also avoids repeating an already successful verbatim check when aligned and canonical serializations are identical. A changed serialization still receives a full check. The complete JSON report was byte-identical to the slower shared-decision implementation. An experimental process pool was discarded because serial reuse sufficed.

The new offline checks deliberately cost time. They run outside the production training loop. The speed and yield of a production-sized build with richer rendering are still open. No extrapolation from four documents can establish throughput parity on thousands.

### Full offline build and repeat

I ran the [Stage 1 smoke command](r37-stage-1-reproducibility-2026-12-19.md#end-to-end-smoke-test) with fresh output directories. It invokes both CPU Flow samplers, Chromium, PDFium and the GPU Paddle worker, takes one accepted SFT row and one accepted RL row and emits a checked configuration. It does not launch training. The final local smoke output is `artifacts/r37-stage-two-check.Hh7zhrlV/`. Each split contained a boutique and a large-carrier draw. The boutique examples filled the quotas and the large-carrier rows are recorded as unvisited. Two selected examples are insufficient to measure pool or destination balance.

Three completed runs produced exactly the four prior generation-manifest and OCR SHA-256 digests listed in the Stage 1 report. Verified replay left all 22 files in each directory unchanged in size and modification time. The SFT and RL examples both required review under the independent audit. This is a useful no-change control. It does not exercise every correction. The separate renderer interventions above deliberately do.

| Run | Fresh seconds | Fresh peak KiB | Verified replay seconds | Replay peak KiB |
|---|---:|---:|---:|---:|
| Stage 1 same command | 67.29 | 3,333,292 | 2.41 | 130,376 |
| Stage 2 A | 70.95 | 3,201,084 | 2.77 | 149,468 |
| Stage 2 B | 68.25 | 3,426,204 | 2.86 | 144,028 |
| Stage 2 final source | 65.88 | 3,292,296 | 2.73 | 145,324 |

The Stage 2 fresh median was 0.96 seconds above the single earlier value, within the observed spread. Final throughput was 0.061 generated bills/s or 0.121 pages/s including startup. Final verified replay cost an additional 0.32 s and 14,948 KiB over Stage 1. This includes additional inventories, digests, native observation reconstruction and publication guards. No sustained throughput improvement is established. Use a larger pinned batch before budgeting a production run.

## Reproduction and safeguards

Use a fresh private output directory from the repository root. The following commands assume local assets, weights, fonts, browser and the pinned training tokenizer are available. The [fixture guide](../tests/fixtures/r37_evidence/README.md) gives the separate capture procedure with the Paddle environment. Directly running the old standalone batch audit writes a report next to its input, so use a separate shard directory.

```bash
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
py="$HOME/.local/share/venvs/documentparsing-train/bin/python"
work=$(mktemp -d)
archive=artifacts/r37-v3plus-tier3-624
real=data/curated/mpci-bl-r35-paddle-spatial-v1
mkdir "$work/archive"
ln -s "$PWD/$archive/raw_batch/batch_records.jsonl" "$work/archive/batch_records.jsonl"
"$py" scripts/audit_r35_sft_batch.py --shard-dir "$work/archive"

audit_panel() {
    label=$1
    shift
    "$py" scripts/audit_r37_evidence.py --output "$work/$label" --require-complete --input "$@"
}
audit_panel train "$archive/train-624.jsonl" --allocation-controls
audit_panel held "$archive/heldout-synth.jsonl" --allocation-controls
audit_panel raw "$archive/raw_batch/batch_records.jsonl"
audit_panel validation "$real/validation-r35.jsonl"
audit_panel extension "$real/validation-ext-r35.jsonl"
audit_panel repeat "$archive/train-624.jsonl" --allocation-controls
cmp "$work/train/decisions.jsonl" "$work/repeat/decisions.jsonl"
cmp "$work/train/summary.json" "$work/repeat/summary.json"
```

The standalone report fails intentionally on the archived schema error. Each strict evidence command writes the full diagnostic and returns 2 if anything is unverified. Inspect the reason and the output files. Argument errors can also return 2. Run the calls separately if the shell exits on nonzero status. A duplicate identity, malformed source, noncanonical proposal or changed input aborts the evidence report instead of publishing a partial audit. A schema-invalid row is retained as a distinct failure. The coverage file in this directory groups the five `summary.json` objects under `panels` and maps the verifier names to tests and code. No raw target, OCR, document ID, personal information or reviewer key is needed in that file.

The final train decisions file had SHA-256 `e185675b003c8da5514badbbb37021309187661040ebbfcf360f26b204684e91` on both executions. The pinned candidate file starts `d60619055c81`, the training configuration `43eb2715da95`. Use full digests in the matrix. Reproducing the hash requires the same versions and permitted inputs.

```bash
mkdir "$work/blind" "$work/private"
review=scripts/review_r37_evidence.py
packet="$work/blind/packet.jsonl"
key="$work/private/key.json"
"$py" "$review" sample --packet "$packet" --key "$key" \
    --seed 20261219 --train 2 --holdout 2 --excluded 2
"$py" "$review" disputes --packet "$packet" --review-a "$A" --review-b "$B"
"$py" "$review" score --packet "$packet" --key "$key" --review-a "$A" \
    --review-b "$B" --adjudications "$C" --reviewer-type ai --out "$work/private/score.json"
```

In the review commands `A`, `B` and `C` stand for separately created review files. Use the script's rubric and case references. Only disputed cases go to C. A new review can reproduce the packet. Its judgments need not agree with the initial pilot. The scoring program re-creates the sample and checks packet and key integrity, unique reviewer identities, coverage, valid references and exact dispute membership. Keep the key and private score outside the packet directory. Reproduce independently before disclosing the historical cases in this report.

### Regression tests

The combined run passed **892 tests** in 245.59 s, 247.83 s wall, peak RSS 1,395,948 KiB. It emitted 15 warnings concerning process forks after threads started and an existing PEFT EVA memory option. This is the relevant combined suite, not a claim that every repository test ran. It includes a tiny temporary synthetic Flow unit-test smoke, with no production weight changes. The final import-order and formatting cleanup was followed by another 143 passing affected tests and a fresh successful build. Ruff passed on the new evidence package, CLI and targeted test files, with no findings on changed lines of the older modules. Existing untouched lint issues remain. Strict mypy passed on the eleven evidence modules and the acceptance, batch builder and audit entry points checked with the scripts directory as a package base. `git diff --check` passed.

The first broad test run caught two pre-existing positive-fixture problems. Both were reproduced against `f74e2b01` and the uncorrected bank. In the [Jinja suite](../tests/test_jinja_template_engine.py), four of 161 random scenarios intentionally had no bill number but the test indexed it unconditionally. The positive test now supplies a distinct number and the paired negative checks that removing it produces precisely the same HTML minus that number, preserving booking. In the [linguistic suite](../tests/test_r35_llm_linguistics.py), seed 1000153 generated a mock address of 136 characters against the 135-character limit. The corrected example has 114 characters and 17 words. Separate 135/136 controls preserve the exact boundary. Neither production requirement was relaxed.

The local training environment lacks pytest. This is the combined command, using its runtime dependencies and appending the synthesis environment for the test runner.

```bash
export PYTHONPATH=src:scripts PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
"$py" -c '
import sys
sys.path.append("/home/davidn/.local/share/venvs/documentparsing-synth/lib/python3.12/site-packages")
import pytest
sys.exit(pytest.main(sys.argv[1:]))
' -p no:cacheprovider -q --tb=short \
    tests/test_r37_*.py tests/test_replay_r37_baseline.py \
    tests/test_review_r37_evidence.py tests/test_audit_r37*.py \
    tests/test_post_ocr_align.py tests/test_training_data.py \
    tests/test_spatial_embeddings.py tests/test_evaluate_kie_checkpoint.py \
    tests/test_r35_validation_gold.py tests/test_r35_llm_linguistics.py \
    tests/test_bill_of_lading_r35.py tests/test_html_realizer.py \
    tests/test_paddle_reflow.py tests/test_multipage_continuation_flow.py \
    tests/test_direct_layout_pilots.py tests/test_flow_template_compiler.py \
    tests/test_jinja_template_engine.py tests/test_declared_package_rendering.py \
    tests/test_synthesis_iso_equipment.py tests/test_tank_synthesis.py
```

## Exit criteria and next work

| Stage 2 requirement | State after this pass |
|---|---|
| Shared eligibility and historical controls | Verified on every historical attempt and all accepted target hashes. The historical control remains deliberately reproducible. |
| Trace forward and recover independently | Verified on selected registered disclosures, full captured family tests and bounded encoder replay. Complete automatic fact-to-printed-fragment registration for arbitrary layouts remains open. |
| Unambiguous controlled cases, ambiguous cases and invalid siblings | Passed in both diagnostic families. The nine boxed forms remain unresolved. |
| Every populated path and material omission | Every populated instance received a decision on the tested panels. Many values remain unresolved. The omission matrix has substantial unchecked scope. No whole bill is certified. |
| Independent quality estimate | The tooling and a small AI pilot exist. Independent human adjudication and a powered study are outstanding. |
| Real transfer and scale | Unmeasured. No release, no inferred F1 recovery and no decision to retrain Flow. |

**The next experiment should make the boxed cases recoverable while keeping the diagnostic cases fixed.** A limited Stage 3 implementation can proceed alongside the remaining Stage 2 checks. Prioritize a shared printable representation carrying entity identity, package level per row, alternative and repeated occurrences, owner and caption, explicit blank cells, units and continuation edges. Render both page types from that representation. Record the physical boxes and character ranges at layout time. Keep OCR, bounded input reconstruction and independent recovery outside the renderer. Measure intended survival, owner-specific support, incorrect support, abstention and rejected valid alternatives separately. A value that does not reach the model cannot be used to teach that claim.

Run invariant and answer-changing siblings on multiple withheld families, including genuinely empty fields, long blocks and interrupted tables. Include negative examples where an apparent freight term is only a caption, a country belongs to a port, a number is a seal and an adjacent second quantity is a measurement. Use the [76 undecided historical swaps](#where-the-unresolved-swaps-occur) as a diagnostic panel for non-overlapping rows and competing evidence. Do not write rules triggered by example IDs. Independent reviewers must establish the correct interpretation on disagreement cases before those cases can be used to measure a verifier. Keep new training proposals separate from historical validation and calibrate yield by the requested UAE distribution.

When this smaller path is reliable, compare equal-budget SFT runs with fixed shipments, token exposure, model initialization and checksums, evaluation code, decoding and family exclusions. Separate shared R34v2 fields from expanded R35 quality, report paired uncertainty and measure rare fields and empty-case precision. Only a controlled real-document comparison can establish that a synthetic change improves the objective. The data here identify mechanisms and acceptance failures, with no estimate of the number of F1 points they cost.
