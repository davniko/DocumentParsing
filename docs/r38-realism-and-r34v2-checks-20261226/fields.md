# R34v2 to R35 target audit and conversion boundaries

[Decision and proposed comparison](../r38-realism-and-r34v2-baseline-2026-12-26.md) · [Private replay and scope](replay.md)

## Decision

**Every one of the 18,145 historical training rows can seed a structurally valid R35 object. None of the 60 validation seeds equals the current R35 answer, even with identical OCR and layout on every document.** Reuse the old answers as candidates. Treat missing supervision as unknown until evidence review. Emitting a sparse JSON training answer with those unknowns omitted teaches the model to stop or skip those facts.

These are offline measurements on existing files. No training or labeling calls were made. Diagnostic transformations stayed in memory. Paths below are relative to the project root unless specified.

## 1. The actual contract boundary

The historical run is `artifacts/kie-training/r34-r64-local-e12-spatial2d-flow-inpaint-ipf12000-v2/config.yaml`, lines 14 and 58–88. I used the original validation file named there and the run's four declared files, recomputed SHA-256 and counted rows. All four hashes and counts match. The frozen constraints at `data/curated/mpci-bl-r34-paddle-spatial-v1/task-constraints.json` bind to the current R34 schema and base prompt hashes. Every historical target validates under that bound task.

The two task registrations live in `src/document_ocr/training/tasks.py` lines 46–68, 125–149, 238–279, 483–506 and 566–580. Both emit direct sparse JSON. The historical field metric namespace does not add a documentPatch wrapper to either answer.

- R34's V7 reduction removes forwarding/export references, the party-carrier subtree, vessel flag country and marks. Expanding JSON Schema references, treating lists as one path per item shape and removing null alternatives gives 121 scalar paths in the unreduced R34 model and 110 in the actual task.
- R35's task name still contains `reduced_direct`. Its target schema equals the full serialization schema of `BillOfLadingR35DirectTarget`. There is no second V7 pruning pass. The model implements the project's selected direct extraction contract. Section 17.6 still excludes full/empty, seal type, general forwarding/export references, party city, vessel flag, ETA/ETD and freight money. A downstream application or message may require further information.
- R35 has 129 scalar paths. The two active schemas share 108. Two old paths retire and 21 new paths appear. Among the shared scalar definitions the IMO pattern tightens to seven digits. This shape comparison does not account for model validators, external vocabulary restrictions, semantics or the meaning of omission. The R34 run permits only 49 package tokens and five equipment types. R35 has 19 equipment types. The compositional package vocabulary has 44 families, 12 materials and 12 qualifiers. The six party roles are shipper, consignee, notify parties, forwarding agent, delivery agent and consolidator, each with ten permitted identifier types. Service mode, booking number, original count, master and original bill references, consolidator and VGM already exist in R34.
- R35 retains explicit nullable negotiability and sameAs for notify entries. Other absent optional facts generally disappear from canonical JSON. The model checks references between placements and equipment. A sameAs party cannot also own duplicated identity fields. These invariants matter when merging new evidence.

Sources include `src/document_ocr/label_schemas/bill_of_lading_r34.py` lines 241–275, its R33 and V7 ancestors, and `bill_of_lading_r35.py` lines 77–89, 176–297, 299–478, 481–538 and 806–859. The governing project policy is `BILL_OF_LADING_LABELING_REFERENCE_V2.md` §17, lines 470–566. This is a review of the project policy and training task, without any conclusion about downstream legal compliance.

## 2. Structural reuse measured on every historical row

The following counts are whole documents representable after wrapping every old seal number within its existing container and projecting package rows. I retained all other existing values, including those still requiring policy review.

| Source | Rows | Unchanged target passes R35 | 16-token map | Plus exact family names | Whole crosswalk | Legacy handling present |
|---|---:|---:|---:|---:|---:|---:|
| Original validation | 60 | 0 | 60 | 60 | 60 | 9 |
| Real training | 600 | 3 | 529 | 573 | 600 | 91 |
| Historical reflow | 11,052 | 0 | 5,190 | 6,577 | 11,052 | 1,764 |
| Historical Flow/inpaint | 6,493 | 0 | 2,908 | 3,753 | 6,493 | 815 |

The 16-token table belongs to `scripts/build_r35_val60_gold.py` lines 36–57. Its documented scope is that validation panel. Matching the exact family name after removing the PACKAGE prefix expands coverage to 31 tokens. The remaining 18 have explicit proposed projections in `all_tokens.py`. The table in `all_tokens.txt` lists all 49. The one real quantity-plus-raw-noun row has BULKS in OCR and maps to BULK, with no material or qualifier inferred. I checked the noun and the eligible field value. Neither bulk quantity nor a printed token establishes liquid versus solid without additional support.

Two old solid bulk distinctions both become BULK with SOLID_BULK. A natural-wood ordinary box loses distinctions beyond BOX and WOOD. Preserve the old token in provenance. The seed can carry a material or qualifier asserted by an old code, but each requires independent evidence before promotion. On the 600 real documents the provisional representation contains 603 package rows, 15 material assignments and 16 qualifier assignments. In reflow it contains 14,838 rows with 4,873 materials and 1,458 qualifiers. In inpaint it contains 8,470 rows with 2,568 materials and 1,058 qualifiers. Do not copy these historical synthetic frequencies as target distributions. Seven real documents have multiple package rows, versus 2,402 reflow and 1,211 inpaint.

The reverse test looked for an exact inverse of the three axes under this crosswalk. All current Val packages find an inverse, but seven Ext documents lack an exact package inverse. Of 1,488 Experiment D training records, 196 have no exact inverse for a package, 11 have an ambiguous inverse, and 17 contain equipment types outside the five frozen R34 types. The union is 223 documents. An exact crosswalk inverse is a narrower criterion than being able to represent part of a row in older text fields. Do not invent a closest token. Compare an explicitly defined common projection symmetrically, report masked denominators, and retain full R35 scoring separately.

## 3. What the current real reference proves

All 60 original R34 validation records and current `validation-r35.jsonl` records have the same IDs in order, same source IDs, identical complete pages and joined OCR text. `validation-v2-aligned.jsonl` is a later label revision. It changes nine indexed leaves across eight original records. R35 was built from the aligned file.

Against current R35, converting the original validation target mechanically retains 2,934 of 3,460 exact indexed scalar leaves. The remaining 526 are missing or different. Starting from the aligned revision retains 2,943. These are counts of identical paths and values, including nulls and list positions. They are not extractor F1 or a causal estimate. Common paths change on 13 documents from original to current and five from aligned to current. Nine original documents still have changes to shared paths after excluding handling instructions. A comparison that strips only new keys leaves reference drift.

| Evidence in the current real sets | Val 60 | Ext 89 |
|---|---:|---:|
| Document types | 60 | 89 |
| Carrier names / codes | 57 / 14 | 87 / 8 |
| Bills with party IDs / ID entries | 59 / 142 | 82 / 202 |
| Bills with marks / individual marks | 39 / 81 | 50 / 119 |
| Bills with attributed seals / party assignments | 9 / 17 | 7 / 27 |
| Bills with handling instructions | 8 | 5 |

On Val, document type, carrier name/code, identifier types and values, marks and sealing party together supply 513 leaves unavailable through the mechanical projection. One further package material appears. Handling changes include removal, revision and addition. The seed derived from aligned labels also differs on a consignee name and a freight-place fact.

I ran the historical per-document `_upgrade_record` in memory with its curated index-keyed specifications, strict validation and grounding checks (`scripts/build_r35_val60_gold.py` lines 734–900). All 60 pass its internal checks. Only 59 match today's file. One regenerated record has an extra freight.paymentPlace.name. Keep the current reviewed file pinned and document this discrepancy before rebuilding. The carried evidence object is unchanged on all 60 despite the enriched targets. It is insufficient as a complete field-level trace for the new labels. Never transfer index-keyed validation annotations to training records.

## 4. Real label availability and acceptance plan

The pinned real training input has 600 distinct document and source IDs, 600 distinct joined OCR hashes, 1,160 pages and no exact intersection with either real evaluation file on these three keys. Different scans or revisions still require identity grouping. Treat the two real evaluation files as protected. The R35 curated training manifest identifies donor-free generated records. The historical real file is R34. I found no verified complete R35 annotation of those same 600 real OCR inputs in the reviewed sources. A dataset name, a generator structure label or a rendered copy using historical shipment facts is insufficient to establish this. Other storage was not exhaustively inventoried.

For triage only, the real 600 have title-like text on 589, a CARRIER word on 591, identifier-like cues on 552 and MARKS text on 555. Seals occur in 557 old targets with 1,340 individual numbers. These presence searches have legal boilerplate and blank-heading false positives, and miss OCR variants. They do not measure eligible positives or justify skipping cue-negative records.

1. **Freeze source and eligibility.** Preserve run hashes, schema and prompt hashes, page sequence, exact OCR and label version. Join source-level reviews and alternate copies by identity. Keep historical reconstruction separate from a filtered maritime cohort. Do not assume the wider generator exclusion counts belong to this 600 without joining. Flag changes to any training cohort.
2. **Create provisional records.** Retain all original values with source paths. Bind each seal to its equipment and each package row to its goods item. Keep projected values separate from the truth review. Mark new scope unknown everywhere, even when the old record passes the new validator unchanged.
3. **Review whole-document evidence in parallel groups.** Inspect the title and signature principal versus signatory, SCAC only under explicit support, and actual owner of each seal. For parties inspect all roles and continuation pages, split captions, the bank/notify importer distinction and repeated values. Exclude ACID and countries from party IDs. For goods separate marks from equipment, preserve explicit N/M, check material versus commodity and ISPM text, and require stated totals. Review all 91 handling positives and search for missed physical care, stowage, humidity and ventilation on the rest. The R33 definition included commercial and release instructions that §17.5 excludes. Use page images for interpretation and verify which facts survive the exact OCR.
4. **Review disagreements independently.** Require evidence spans with page, region and owner for positives and documented searched scope for negatives. Use a blind OCR-plus-image pass and a separate adjudication for disagreements. Existing `scripts/label_r35_real_validation.py` exposes guided and blind modes but needs testing against the chosen input contract. No calls were made. Maintain present, reviewed absent, ambiguous and unreadable as separate states. Review a stratified sample of apparently clean and cue-negative cases. Report precision, omissions, owner errors, quantity/material association and unsupported positives by role and source.
5. **Accept for the intended purpose only.** Require task canonicalization, round-trip serialization, unique equipment and seal ownership, placement references, policy checks, source isolation and review completion across all requested fields before full-sequence SFT. Retain unresolved documents for adjudication, common-scope analysis or explicit partial objectives with tested masks. Unknown is never a negative. Report the exact retained denominator, agreement, unresolved fields and exclusions by source. Reflow and inpaint need separate evidence checks against their rendered OCR since new facts cannot simply be inherited from their real donors.

## Replay

Run the scripts in the private fields directory from the repository root with the training environment and `PYTHONPATH=src`. Each has a same-stem text log. `base.py` compares schemas. `population.py` checks the frozen hashes and scans every record. `all_tokens.py` provides the full candidate table and checks structural validity. `pairs.py` replays the historical Val upgrade in memory and profiles aligned leaves. `reversibility.py` checks inverse ambiguity and vocabulary coverage. No source or training data is written by these probes.

## Complete package crosswalk used in the structural probe

This table is a draft projection for locating evidence. An em dash means this conversion supplies no assertion on that axis. Retain the original token and require positive support for any retained qualifiers and material.

| R34 token | R35 family | Material | Qualifiers |
|---|---|---|---|
| PACKAGE_BAG | BAG | — | — |
| PACKAGE_BAG_JUMBO | BAG | — | JUMBO |
| PACKAGE_BAG_PAPER | BAG | PAPER | — |
| PACKAGE_BAG_PAPER_MULTI_WALL | BAG | PAPER | MULTI_WALL |
| PACKAGE_BAG_PLASTIC | BAG | PLASTIC | — |
| PACKAGE_BAG_SUPER_BULK | BAG | — | SUPER_BULK |
| PACKAGE_BALE | BALE | — | — |
| PACKAGE_BALE_NON_COMPRESSED | BALE | — | NON_COMPRESSED |
| PACKAGE_BIN | BIN | — | — |
| PACKAGE_BLOCK | BLOCK | — | — |
| PACKAGE_BOX | BOX | — | — |
| PACKAGE_BOX_FIBREBOARD | BOX | FIBREBOARD | — |
| PACKAGE_BOX_WOODEN_NATURAL_WOOD_ORDINARY | BOX | WOOD | — |
| PACKAGE_BULK_LIQUID | BULK | — | LIQUID_BULK |
| PACKAGE_BULK_SOLID_FINE_PARTICLES_POWDERS | BULK | — | SOLID_BULK |
| PACKAGE_BULK_SOLID_GRANULAR_PARTICLES_GRAINS | BULK | — | SOLID_BULK |
| PACKAGE_BUNDLE | BUNDLE | — | — |
| PACKAGE_CARTON | CARTON | — | — |
| PACKAGE_CASE | CASE | — | — |
| PACKAGE_CASE_WOODEN | CASE | WOOD | — |
| PACKAGE_COIL | COIL | — | — |
| PACKAGE_CRATE | CRATE | — | — |
| PACKAGE_CRATE_WOODEN | CRATE | WOOD | — |
| PACKAGE_DRUM | DRUM | — | — |
| PACKAGE_DRUM_FIBRE | DRUM | FIBRE | — |
| PACKAGE_DRUM_PLASTIC | DRUM | PLASTIC | — |
| PACKAGE_DRUM_STEEL | DRUM | STEEL | — |
| PACKAGE_FLEXIBAG | FLEXIBAG | — | — |
| PACKAGE_FLEXITANK | FLEXITANK | — | — |
| PACKAGE_INTERMEDIATE_BULK_CONTAINER | INTERMEDIATE_BULK_CONTAINER | — | — |
| PACKAGE_LOT | LOT | — | — |
| PACKAGE_OCTABIN | OCTABIN | — | — |
| PACKAGE_PACKAGE | PACKAGE | — | — |
| PACKAGE_PALLET | PALLET | — | — |
| PACKAGE_PALLET_PLASTIC | PALLET | PLASTIC | — |
| PACKAGE_PALLET_WOODEN | PALLET | WOOD | — |
| PACKAGE_PARCEL | PARCEL | — | — |
| PACKAGE_PIECE | PIECE | — | — |
| PACKAGE_RACK | RACK | — | — |
| PACKAGE_REEL | REEL | — | — |
| PACKAGE_ROLL | ROLL | — | — |
| PACKAGE_SACK | SACK | — | — |
| PACKAGE_SET | SET | — | — |
| PACKAGE_SKID | SKID | — | — |
| PACKAGE_SLAB | SLAB | — | — |
| PACKAGE_UNIT | UNIT | — | — |
| PACKAGE_UNPACKED_OR_UNPACKAGED | UNPACKAGED | — | — |
| PACKAGE_UNPACKED_OR_UNPACKAGED_SINGLE_UNIT | UNPACKAGED | — | SINGLE_UNIT |
| PACKAGE_VEHICLE | VEHICLE | — | — |
