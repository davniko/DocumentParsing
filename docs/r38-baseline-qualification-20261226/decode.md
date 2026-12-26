# R34 donor pilot under the current R35 trainer and scorer

26 December 2026. CPU replay only. I used the 12 proposed historical projections and two successive sets of eight rebuilt template fixtures. Both sets use the same donor subset. These are engineering fixtures. Accuracy against an independently annotated reference remains unknown. No extractor, outside reader or protected evaluation panel was used.

## Input and label transport

| Input | Rows | Pages | Regions | Encoder tokens per document | Target tokens including EOS |
|---|---:|---:|---:|---:|---:|
| Direct, historical OCR with projected labels | 12 | 20 | 1,756 | 1,096–3,547 | 391–1,159 |
| Adjudicated templates | 8 | 12 | 1,174 | 1,144–2,281 | 532–1,111 |
| Equipment replacement, same eight | 8 | 12 | 1,174 | 1,144–2,281 | 532–1,111 |

The proposed targets pass task canonicalization, serialization and decoder-token round trip. Every input matches the full prompt plus native-order Paddle text tokenized independently. No page cuts or label exclusions occurred. **The template fixture format omits the required joinedRawTextSha256 on all eight rows in both versions.** I explicitly computed it from the final UTF-8 raw text in a temporary trainer projection. The existing hash on every direct row matched. The export path must compute this digest after final OCR and also verify serialization of the pages against the text. A stale historical digest or the fixture fingerprint cannot substitute for it.

I used the Phase 5 C local YAML, input-only prompt, compact R35 direct task and local step-186 tokenizer. Training data loading verified the temporary JSONL hash and count, input hash, target, ID uniqueness within each input and exact text reconstructed from the pages. I called the actual batch tokenizer, Arrow target length filter and metadata-stripping spatial collator. At batch sizes one and two, input IDs, attention masks, spatial features, page and role arrays survived unchanged on the unpadded slice with correct zero or pad tails. Targets decoded exactly after removing −100 and one terminal EOS. All self-comparisons gave 1.0. I supplied no model to the base collator, so model-specific decoder shifting, loss, sampling, cache reuse, acceleration and generation were outside the check.

**A successful loader run alone does not guarantee visibility.** The page limit is 6,140 tokens. Whole-document input overflow above 19,200 is an error. Training labels over 5,500 tokens including EOS are excluded, while the comparison generation maximum length is 3,600. In an artificial boundary test I appended repeated filler to the first region of one equipment fixture until its page exceeded the production limit. Page length went from 6,702 to 6,119, dropping 66 trailing regions. The document reported original and final lengths of 6,290 and source_truncated false. The entire original target survived. The page-cut result is available separately. It occurs before the training batch records original length. Save the cut ledger from the actual page clipper and retest every evidence span on retained content. This stress case does not establish evidence loss in any actual fixture.

## Sensitivity of the headline metric

Each test below starts with the complete eight-row equipment panel, changes only the specified answer wherever applicable and scores all eight documents. All perturbations were schema-valid. The previous adjudicated version gave identical counts and metric results for every perturbation. Scores are synthetic sensitivity checks against the unmodified answers. They cannot forecast a model's F1.

| Change | Affected bills | Field F1 | Category F1 | Cargo F1 | Composite |
|---|---:|---:|---:|---:|---:|
| Move one party identifier to another role per bill | 8 | .9660 | .8873 | 1 | .9511 |
| Retype one identifier per bill | 8 | .9830 | .8873 | 1 | .9568 |
| Remove all 19 typed identifiers | 8 | .9580 | .8455 | 1 | .9345 |
| Remove all 12 marks | 4 | .9871 | 1 | 1 | .9957 |
| Swap seals between containers, breaking eight links | 4 | .9830 | 1 | 1 | .9943 |
| Invent one sealing party per equipped bill | 7 | .9926 | .9530 | 1 | .9819 |
| Exchange unequal quantities, breaking six allocations | 3 | .9873 | 1 | .7600 | .9158 |
| Drop one placement from each multi-unit bill | 4 | .9925 | 1 | .8372 | .9432 |
| Remove all 11 placement quantities | 6 | .9882 | 1 | .7179 | .9020 |
| Change each available load mode | 6 | .9873 | 1 | 1 | .9958 |
| Change each origin handover | 6 | .9873 | 1 | 1 | .9958 |
| Replace handover-only pairs with an inferred full load | 2 | .9936 | 1 | 1 | .9979 |
| Omit load when handover also present | 4 | .9957 | 1 | 1 | .9986 |
| Remove all eight carrier names | 8 | .9914 | 1 | 1 | .9971 |
| Remove all seven document types | 7 | .9925 | .9481 | 1 | .9802 |
| Remove six package materials | 5 | .9936 | .9559 | 1 | .9832 |
| Reverse inventory and placement list order together | 4 | 1 | 1 | 1 | 1 |

The eight rows have 471 field, 71 category and 25 cargo facts. The production scorer aligns lists and averages the three pooled F1s equally. Category facts include owner, value and type for party IDs. They include seal ownership only with a sealing party. Cargo relations include the goods-to-equipment edge and its explicit quantity. Carrier name, service choices, bare seals and marks affect field F1 alone. Their effects are diluted by hundreds of unrelated correct values. Exact document match caught all 90 changed bill instances across the 16 substantive tests, but cannot localize the errors. Reversing multi-entry marks in two bills also scores 1.0. Use a separate sequence check if downstream concatenation needs source order. The policy's marks rule by itself does not establish that order as a scored requirement.

The historical projections have no typed identifiers, shipping marks, carrier names or document type to perturb. Treat these as unassessed candidates, never confirmed negatives. Across the 12 rows, swapping 14 seal links on seven bills scores .9925. Swapping six quantity allocations on three scores .9591. The reference composition changes score sensitivity, another reason to evaluate prospective training arms on exactly the same independently frozen real targets.

## Diagnostics to retain

The probe compares exact multisets per bill, preserving multiplicity. For each of the 90 substantive edits the appropriate specific test detected the change. A bag of identifier values misses every owner move and retyping. A bag of seals misses every swapped link. A bag of quantities misses every exchange. Keep the primary metric fixed and add the following diagnostics with per-arm numerator, denominator, false positives and omissions.

* Score party role, specific party, identifier type and value together. Compare with value-only and type-plus-value projections to distinguish copying from ownership and typing.
* Match equipment by ID and compare seals as attached lists, with sealing party evaluated separately. Report both goods-to-equipment membership and the allocation including quantity or explicitly missing quantity.
* Separate load mode, paired handover endpoints and their joint result. Report marks per goods item and separate explicit no-marks wording from a blank or unrelated identifier. Measure document title, carrier and package axes individually.
* Report support and absence separately. Count incorrect additions on verified-negative bills. Quarantine unknown branches during label review. The direct compact task cannot distinguish a field omitted because it is unknown from an intentionally absent one.
* Every fixture has one goods item. Unambiguous owner keys suffice for this test. Production diagnostics on multiple goods and notify parties need independent entity matching and ambiguity reporting before comparing attached facts. This test does not qualify those cases, duplicate owners or every cross-page ordering.

## Reproduction

The private directory contains check.py, tamper.py, stress.py, matching logs and inputs.sha256. Run from repository root with the local training Python, repository root and src on PYTHONPATH, CUDA disabled and K set to the donor-refresh checkpoint directory containing root/pilot12.jsonl. Keep the private policy and donors sibling directories with their frozen fixture files. Run the scripts in that order. Check the original input hashes before regenerating receipts. No private values are printed by successful checks. The production entry points are in src/document_ocr/training/data.py, spatial_alignment.py, collator.py, runtime.py and metrics.py, plus src/document_ocr/spatial_inputs/page_budget.py. See BILL_OF_LADING_LABELING_REFERENCE_V2.md sections 17.2 and 17.3 for marks and typed ownership.
