# Gate-0 v4, the adversarial results and what actually entered the training files

27 December 2026. Independent CPU replay of the two repaired Step 8 arms and the v5 Arm 2+ stationery screen. The audit used the original generated manifests, persisted PP-OCRv6 regions, submitted training JSONL and build receipts. No changes were made to production code or released records. No new OCR, model inference, training, paid calls or protected evaluation records were used.

## Decision

**Withdraw the 1,191 / 1,191 adversarial certification. Retain the actual admission counts.** The standalone adversarial checker reversed the arguments to the evidence function. Every call returned `empty_pages`, including every unchanged positive control. The real dataset build called the function correctly. These are separate findings.

The corrected evidence check missed **420 of 1,191** supplied mutations. A number of those would have been blocked by schema validation. With valid representations of omitted seals or party IDs, many wrong alternatives still pass the complete local checks. The same gate also rejects legitimate evidence split across OCR lines. These are opposing problems with a common remedy. Require the value to be supported in the right local context and allow that context to span related lines.

## 1. What was actually accepted

| Property | Repaired V8.0 | Repaired V8.3 | V8.3 stationery v5 |
|---|---:|---:|---:|
| Requests | 184 | 184 | 150 |
| Actual raw OCR pages | 429 | 429 | 350 |
| Admissions | 132 | 131 | 104 |
| Rejections | 52 | 53 | 46 |
| Records reproduced exactly | 132 | 131 | 104 |
| Disagreement in acceptance or first failure histogram | 0 | 0 | 0 |
| Released pages | 302 | 305 | 234 |
| Released OCR regions | 22,881 | 24,071 | 18,589 |
| Encoder tokens | 263,699 | 285,415 | 213,832 |
| Decoder tokens incl. EOS | 109,011 | 111,313 | 87,820 |
| Largest whole-document input | 7,039 | 7,443 | 6,853 |
| Largest answer | 1,876 | 2,567 | 1,889 |
| Transport failures, page clipping or length warnings | 0 | 0 | 0 |
| Submitted targets containing a literal question mark | 0 | 0 | 0 |

I checked the training file hashes, the seed sequence and document IDs, complete page maps and the [production admission order](../../scripts/build_flow_v8_stage3_dataset.py#L866). This includes native Paddle validation and serialization, [target alignment](../../src/document_ocr/synthesis/direct_layout/post_ocr_align.py), the unsupported N/M check, verbatim audit, relational evidence, canonical schema and the [leaf audit](../../scripts/run_pillar1_validation_batch.py). I compared each accepted object in full and matched each reported rejection count. Local decisions explained every refusal. The protected-split register was outside this replay. The same preflight used for the donor baseline independently passed all 367 admissions, including token, spatial, serialization and within-file identity checks. One document can exceed 6,140 tokens overall while each page remains under budget.

For context, the [earlier V8.3 review](../r38-v83-synthesis-review-2026-12-26.md#4-accepted-defects-that-warrant-action) concerned another sample. Running only the current evidence function on those 160 previously released targets and OCR pages retains 137. Twelve of the 23 first failures concern vessel evidence, three the B/L number, three issue-date evidence, two carrier codes, two ports and one an omitted seal. This measures a different checker on identical old examples. It does not show that all newly caught records are wrong. Do not equate the old 160/184 with the present 131/184 under different generation, seeds, enrichment and checks.

The v5 file records 104/150, **69.33%**. The predeclared 70% point requirement means at least 105. The observed one-row miss warrants investigation. It does not by itself establish meaningful degradation. The pooled result across v2, v4 and v5 cannot certify the final revision. At least the v4 and v5 launch scripts reuse shipment base seed 990001 while changing profile generation. Those observations cannot be treated as independent samples of v5. The v5 build records a 150-profile bank. Expanding it to 500 afterwards does not extend the end-to-end OCR test to the additional profiles.

## 2. Why the perfect mutation score was spurious

The supplied `flow_v8_steps1_3_certification_report.md` §3.4 cites `steps1_3_audit_gallery/step8_adversarial_and_edge_check.json`. Its generating script, `scratch/run_final_adversarial_and_edge_check.py` line 34, passes `rec["pages"]` first and the mutated target second. The earlier helper `scratch/eval_step8_live_realism.py` line 354 does the same. The latter also reads some fields under a `document` subobject absent from the submitted R35 targets.

The [function signature](../../src/document_ocr/synthesis/flow_v8/evidence_gate.py#L943) takes the target first. The [page normalizer](../../src/document_ocr/synthesis/flow_v8/evidence_gate.py#L260) looks for a `pages` entry in the second argument if it is a mapping. The target has none and the function returns `["empty_pages"]`. The external helper counts any nonempty failure list as successful detection. The [actual builder](../../scripts/build_flow_v8_stage3_dataset.py#L919) supplies aligned target first and validated OCR second.

I imported the supplied mutation driver without running its output-writing main routine. A diagnostic callback recorded the candidate and original pages, checked that each mutation changed the target, replayed the reversed call and compared the driver output with the archived eight-family dictionaries. Both dictionaries matched exactly. All 1,191 reversed calls failed for `empty_pages`. All 263 original examples failed the same reversed control. All 263 passed in the correct direction. The third panel added 104 passing controls.

### Corrected result on the supplied mutations

Cells are **missed / tested** by the relational evidence function. A miss means no evidence error. It does not yet imply schema validity.

| Mutation | Repaired V8.0 | Repaired V8.3 | Stationery v5 |
|---|---:|---:|---:|
| Copy B/L into absent booking | 0/64 | 1/54 | 0/36 |
| Exchange distinct issue and shipped-on-board dates | 0/32 | 0/34 | 1/30 |
| Exchange entire consignee and first notify objects | 15/60 | 12/56 | 14/60 |
| Change first package family to CASK | 12/131 | 13/130 | 6/103 |
| Replace first seal list with an empty list | 76/104 | 77/106 | 67/88 |
| Inject SCAC when no SCAC heading exists | 0/68 | 0/64 | 0/56 |
| Replace first eligible party ID list with an empty list | 110/123 | 101/122 | 83/95 |
| Exchange nested B/L and booking values | 2/18 | 1/25 | 1/19 |
| **All supplied mutations** | **215/600** | **205/591** | **172/487** |
| **Schema-valid mutations escaping all local checks** | **14/312** | **15/307** | **8/244** |

The repaired arms therefore caught 771/1,191 (64.7%) at the evidence layer. The v5 stationery screen caught 315/487 (64.7%). The supplied whole-object swaps and empty lists were all invalid under the R35 schema. One V8.0 CASK case was also invalid. Schema failures cannot be used to infer that evidence ownership or completeness is being verified. Of 619 valid cases, 29 survived. These comprise 25 unwitnessed CASK labels, three nested reference swaps and one false booking. The stationery v5 escapes comprise six CASK labels, a date swap and a nested reference swap.

For misses, I evaluated the verbatim audit, canonicalization and leaf checks. I also projected the changed leaves back onto the pre-alignment manifest, preserving untouched values, then replayed alignment and checked that it reproduced the same mutated candidate without an N/M hold. These are alternative labels **one at a time** on the original OCR. They do not measure naturally occurring error rates. They do not simulate appending a duplicate record to a release. Mutations of business keys would still require an independent cross-split check.

The [quantity loop](../../src/document_ocr/synthesis/flow_v8/evidence_gate.py#L1082) skips the entire package row when quantity is absent, including the later family and material tests. All 31 CASK misses across the three panels had no first-row quantity and no matching CASK witness even using the gate's own alias pattern. Preserve the quantity-specific checks, but test independently provided family and material regardless of quantity. The [previous test](../r38-v83-review-20261226/semantics.md) had narrower eligibility conditions. It would be misleading to quote these rates as a clean before-and-after effect on the same mutation population.

## 3. More realistic wrong answers that survive

I replaced invalid empty arrays with deletion of optional keys. I also used smaller, role-valid edits, including swapping only names when the consignee and first notify names were distinct and the notify entry did not refer back via `sameAs`. For each edit I verified a different, canonical schema-valid target, correct argument order, verbatim, relational and leaf checks, and exact replay from the separately mutated pre-alignment record. All downstream local passes also reproduced through alignment. The table counts **escapes / valid attempts**.

| Edit | Repaired V8.0 | Repaired V8.3 | Stationery v5 |
|---|---:|---:|---:|
| Remove first container seal key | 76/104 | 77/106 | 67/88 |
| Remove first populated ID key, shipper then consignee | 110/123 | 101/122 | 83/95 |
| Remove vessel name | 128/128 | 127/127 | 102/102 |
| Remove number of originals | 100/100 | 102/102 | 82/82 |
| Replace originals with 1, or 3 if already 1 | 0/100 | 3/102 | 0/82 |
| Swap names only | 0/35 | 0/34 | 2/39 |
| Copy a distinct consignee country onto the shipper | 74/74 | 75/75 | 70/70 |

**Direct OCR check.** Every escaped seal deletion and party ID deletion removed at least one original value literally present within a single OCR region. For v5, 16 of 67 seal cases also had a seal cue in that same region. In 65 of 83 party ID cases a tax, registration, importer/exporter or ID cue occurred alongside the value. The literal comparison did not need fuzzy matching. A same-region cue is stronger than global presence but alone does not determine the owner.

[Seal recovery](../../src/document_ocr/synthesis/flow_v8/evidence_gate.py#L1462) searches for selected explicit patterns within row bands and compares against a document-wide set. [Party ID recovery](../../src/document_ocr/synthesis/flow_v8/evidence_gate.py#L2155) relies on narrow caption windows and selected type/value patterns. A separate [country check](../../src/document_ocr/synthesis/flow_v8/evidence_gate.py#L2130) accepts a country or alias anywhere in non-legal text, so an unrelated party or port can supply the witness. The vessel and original-count checks normally start only if the submitted key is present. Start an independent completeness check from the recorded printed facts. Require surviving evidence within the correct role, row or linked continuation. A missing answer for a deliberately blank or unreadable field needs a negative control too.

### Originals and neutral legal prose

The new neutral-language filter helped avoid nuisance rejections. An additional controlled text probe on the 82 v5 original-count cases exposes a boundary. I inserted one test region on a copy of the cover, reusing a bounding box to isolate string filtering and order. The neutral string “UPON SURRENDER OF ONE ORIGINAL” alone caused no rejections. A contradictory explicit “NUMBER OF ORIGINALS” declaration placed first triggered all 82 contradictions. The same declaration placed last escaped in seven cases. Merging the first-position contradiction and neutral text into one OCR region escaped in **82/82**. The [legal filter](../../src/document_ocr/synthesis/flow_v8/evidence_gate.py#L962) removes the whole region. The [witness loop](../../src/document_ocr/synthesis/flow_v8/evidence_gate.py#L830) can stop after a matching declaration. This is a counterfactual test of text handling only. It establishes no frequency of such merged OCR boxes in the original examples. Retain explicit count spans even beside neutral prose and examine all declarations for conflicts.

## 4. Recoverable supervision hidden by strict checks

The same implementation shows false negatives on real outputs of the synthetic pipeline.

* The [sampler](../../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L2478) can emit `PAIL` or `IBC`. The [R35 enum](../../src/document_ocr/label_schemas/bill_of_lading_r35.py#L98) expects `BUCKET` and `INTERMEDIATE_BULK_CONTAINER`. The evidence vocabulary already treats pails and IBCs as surfaces for these classes. All three panels have three affected manifest rows each. Two per panel reached schema validation as the first failure. A private canonical mapping cleared those six local holds. The other three had earlier objections. Apply this mapping in the source ontology while retaining the appropriate printed surface.
* The [vessel check](../../src/document_ocr/synthesis/flow_v8/evidence_gate.py#L1757) searches compact text in flattened OCR order. Four of eight v5 vessel first failures have complete words on adjacent lines, interrupted in native order by other columns. On one case the two left edges were one pixel apart, separated vertically by 13 pixels against 27-pixel line height. Their native region indices were 42 and 46.
* Five of eight v5 country first failures have the country split across aligned OCR lines. A space inside the literal alias cannot match the newline separating adjacent regions. In one case a country was split between region indices 15 and 16 at the same left edge with a 10-pixel gap against 24-pixel text. That row also needed the package mapping.

To estimate recoverable cases, I kept original model inputs intact. Only the evidence function received a temporary alternative view exposing split values where two lines were vertically ordered, left edges differed by at most half the larger line height, the gap was at most one line height and no similarly aligned line intervened. I required the concatenated alphanumeric evidence to contain the expected value absent from either fragment alone. The raw OCR, source serialization, alignment, canonicalization and leaf audit used the original regions. These thresholds apply only to this probe.

| Additional local candidates | Repaired V8.0 | Repaired V8.3 | Stationery v5 |
|---|---:|---:|---:|
| Package schema first | 2 | 2 | 2 |
| Vessel first | 5 | 5 | 4 |
| Country first | 4 | 3 | 5 |
| Total | 11 | 10 | 11 |

All 104 v5 originals plus the 11 candidates passed joint [transport preflight](../../scripts/r38_baseline/preflight.py) with their unmodified native inputs. This suggests potential supply of 115/150. **The recorded result remains 104/150.** Candidate ownership, splitting precision, collision and protected-register checks still need verification. A production solution should build owner-aware candidate spans independently of the selected target and test against wrong-owner and wrong-neighbor controls. Simply flattening more text would aggravate the demonstrated country-swap weakness.

## 5. Reproduction and safeguards

Under `artifacts/flow_v8/` the directories are `steps1_3_screen184_v8_0_repaired`, `steps1_3_screen184_v8_3_repaired` and `layer1c_cert_150_v5`. The list below preserves that order for the training file hashes.

- `98369530541d6f5b280e554eb66a33bf578454eca318527d2353ba9aa967ad0d`
- `e635a8b34c52c5822b09c0c25e594550de770fcdecd5507b0c41c3e9d523c988`
- `85de2ca311774e344a1bdc388f1baebe41ee652dabdf7691640a115d520632d2`

The external checker SHA-256 was `1d0cd8eb6b3b6857cbf43fabc619ecbeab6c37ff47174041c18d25f9878b5f91`. The evidence module was `dcf7bbe78eb056e513a166d8c20a68d87cb38d6de827ea995e88152d2b458b19`. Private diagnostics include `replay.py`, `benchmark.py`, `valid.py`, `witness.py`, `orig.py` and `recover.py`. Each transport check ran as `python -m scripts.r38_baseline.preflight --input "$TRAIN_FILE" --output "$NEW_PRIVATE_DIRECTORY"` using the pinned local tokenizer. The raw reconstruction took 27.61 seconds on CPU. The supplied benchmark replay with controls took 47.96 seconds, and the schema-valid challenge took 94.64 seconds. No row-level values or IDs are required to interpret the aggregate results.

For the next certification, require a clean positive control for every tested document, assert that the changed target differs and validates, use named arguments, reject malformed or empty observation inputs as harness errors, and record the actual diagnostic responsible for each catch. Report all eligibility and schema exclusions. Separate evidence-only results from full local admission and from naturally observed error counts. Keep recognition of legitimate blanks and repeated declarations alongside adversarial omissions.
