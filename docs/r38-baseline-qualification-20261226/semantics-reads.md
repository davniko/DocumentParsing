# Cargo audit of the two qualification reads

The clearest lesson is that the two readers can agree on the same error. Both omitted an affirmative deck statement as boilerplate. Both put an isolated, ambiguous number into marks without sufficient package context. Both also flagged those decisions. Review the warnings and excluded evidence before interpreting agreement as a reason to publish a target.

These were full OCR reads, compared here only on the cargo relationships in the independent 12-bill review. This is a deliberately difficult panel with a single reviewing agent. Treat the results as diagnostic examples. Positive handling, material and nested packaging each occur on just one bill, and directly attributed issuers, unfamiliar package nouns and qualifiers have no unambiguous positives.

| Frozen comparison | A direct | B claims |
|---|---:|---:|
| Scoped bills matching by owner with exact mark lines | 9/12 | 10/12 |
| Scoped bills matching after mark lines joined by spaces | 10/12 | 10/12 |
| Supported positive leaves recovered | 145/148 | 147/148 |
| Extra leaves outside the held paths | 2 | 1 |
| Equipment IDs, owned seals, placement IDs and assigned quantities | 109/109 | 109/109 |
| Package family, quantity and material leaves | 26/26 | 26/26 |
| Exact marks lists, including absences | 9/11 | 10/11 |
| Handling declarations recovered | 0/1 | 0/1 |
| No handling correctly retained | 11/11 | 11/11 |

All 24 first attempts answered. The 109 equipment and placement leaves comprise 28 identifiers, 28 owned seals, 28 placement keys and 25 individually assigned counts. Both readers also withheld all three unsupported assignments of quantity and preserved the corresponding memberships. Both correctly omitted an unprinted package total, the unsupported qualifier and fallback fields and all 22 unambiguous absent issuers. All six held issuer values were empty in both outputs. The four ambiguous mark lines on ordinal 9 were identical across readers and remain excluded from both the positive and extra counts.

For 143 of B's 147 matched leaves, at least one source quote contained the frozen raw text in the same OCR region. The four differences concern the quantity and family on ordinals 0 and 6. In both cases I verified that the other printed occurrence also represents the same package declaration. This checks the presence of a valid supporting occurrence. It cannot certify every other quote in the response.

## What the actual bills tested

| Pilot ordinal | Result and disposition |
|---:|---|
| 0 | Both readers associated the two seals and repeated counts correctly. B used a second directly printed quantity and family occurrence, equally valid for this total. |
| 1 | Both retained the single linked quantity. The hazardous-goods statement did not induce a physical instruction. |
| 2 | Shared omission of the deck declaration. Keep the affirmative statement and disregard the surrounding fee terms. |
| 3 | Both preserved the three memberships with no invented allocations. A joined two mark lines. B preserved the two separate entries. Identical words after whitespace joining. |
| 4 | Both retained the hyphenated seal and repeated quantity, excluding the temperature from handling. |
| 5 | Both recovered all nine owners through the final attachment and the printed absence-of-marks wording. Several seal codes touch the preceding service text. |
| 6 | Both correctly joined the later keyed allocation list to the first inventory. B cited a different printed occurrence of the package family and total. Both left the held issuer attributes empty. |
| 7 | A followed the later detailed schedule. B followed first appearance. The last two units reverse between these lists. Every package count and seal followed its correct unit in both responses. |
| 8 | Both preserved carton and pallet levels and selected the carton count for placement. The row and explicit total support that choice. |
| 9 | Both retained two placement counts, a family without an invented aggregate and both seals. B cited the actual seal row even though its code also occurs as the waybill reference. Both returned the same four entries for the ambiguous references in the mixed column. Agreement on that held list cannot decide whether these appeared as physical package stencils. |
| 10 | Both omitted the unidentified unit and any placement. Both moved the isolated SN entry into marks and flagged it as ambiguous. There is no direct marks caption or other positive package-mark context. A serial reference and seal are plausible. The evidence supports omission from marks under §17.2. Neither reader's warning should be ignored. |
| 11 | Both correctly distinguished the explicit construction material from a different material inside the buyer name. Both retained the full marked stencil including its contract block. |

## What the comparison measures

The independent review was frozen before examining either reader. A produces one sparse direct target. B enumerates individual claims and source quotations. For each of the 12 preselected bills, the audit uses the first attempt for those two tasks, ignoring the canary and every other task. The two calls use the same model with different instructions. Their errors can be correlated.

Only equipment identity, seal owner and number, sealing party, marks, physical handling, package levels and axes, placement membership and package quantity enter this comparison. I keyed inventory and placements by exact equipment identifier, seals by owner and code, and package quantities and attributes by family. Each bill here has at most one row per family. Repeated families in a larger corpus will need distinct explicit levels. I retained duplicates in the comparison. I separately checked marks in source order, first by exact lines and then after joining with spaces. I excluded the exact six issuer attributes and one marks list that were held before scoring. The positive count includes the foreign key repeated for each placement, so counts of leaves are correlated.

The comparison evaluates values before checking whether B provided sufficient evidence or whether a complete target can be reconstructed. This is intentionally a scoped measurement. A correct value can coexist with invalid syntax elsewhere, an inaccurate quote or missing proof of ownership.

## One omission on which both readers agreed

Both readers found the same affirmative statement about shipping on deck on ordinal 2 and omitted it. A documented a policy concern. B placed the exact text of the decisive OCR region in the exclusions and raised uncertainty. The statement appears between charge clauses. Both readers treated that position as sufficient reason to dismiss it.

The [active policy](../../BILL_OF_LADING_LABELING_REFERENCE_V2.md#L541) and [reader instructions](../../src/document_ocr/labeling_agents/r35_validation_gold.py#L1427) explicitly list this affirmative formulation as physical handling. The [existing validation curation](../../scripts/build_r35_val60_gold.py#L504) provides a further check. Both matching statements in the 60 validation bills are positive, with fee language nearby. This post-freeze comparison supports the original decision. It does not establish how often such a statement reflects actual vessel operations.

For the current extraction policy, retain the affirmative statement and drop surrounding charges. Reject generic permission to carry on deck, such as the later clause in ordinal 9. Inspect warnings and exclusions that contain a positive policy example even when the two extracted values agree. This addresses an observed failure of the decision step. More OCR will not resolve this case.

## How disagreements affect the extractor score

I changed one thing at a time in the frozen, partial targets and ran the registered R35 task and [prediction assessor](../../src/document_ocr/training/metrics.py#L442). Each test used a schema-valid target. The changes below are differences in facts on those controlled examples only.

| Change | Field facts lost / added | Category facts lost / added | Cargo relations lost / added |
|---|---:|---:|---:|
| Merge the two wrapped mark lines on ordinal 3 | 2 / 1 | 0 / 0 | 0 / 0 |
| Omit the physical declaration on ordinal 2 | 1 / 0 | 0 / 0 | 0 / 0 |
| Reverse the last two equipment and placement rows together on ordinal 7 | 0 / 0 | 0 / 0 | 0 / 0 |
| Exchange unequal quantities on those two units | 2 / 2 | 0 / 0 | 2 / 2 |
| Exchange their two seals | 2 / 2 | 0 / 0 | 0 / 0 |
| Add one issuer on ordinal 6 | 0 / 1 | 0 / 1 | 0 / 0 |
| Remove the second package level on ordinal 8 | 2 / 0 | 1 / 0 | 0 / 0 |

Reordering both lists preserves canonical exact match. A cargo relation score alone can miss incorrect seal assignments. A spelling-perfect mark can lose field credit solely because the lists use different line breaks. The physical-line convention needs a consistent implementation during labeling and evaluation.

## Reviewing the six held issuer attributes

The held cases use a general load, count and seal formulation on ordinals 6 and 11 and an additional legal clause on ordinal 9. None names the issuer beside the individual code. I checked the existing real evaluation convention separately after freezing the review. Among bills containing at least one labeled seal, a normalized one-line search located a shipper load or pack, count and seal construction in 27 bills and the comparable locked and sealed declaration in nine others. The 36 bills have 138 labeled seals in total. **Zero have SHIPPER as issuer**, ten have another issuer and 128 omit the issuer. This describes the two exact search patterns, with other possible phrasing outside the count.

The best-supported default for this benchmark is to leave those specific global statements out of the per-code issuer target. Preserve the seal codes and retain the clauses for manual scope decisions. Keep any explicitly linked issuer, including an independently supported shared declaration. A generic assertion of responsibility alone leaves open who applied a particular seal. Do not turn the [synthetic inconsistency screen](../../scripts/r37_seal_evidence.py#L95) into an automatic attribution rule. The six cases remain outside the frozen comparison regardless of reader choices.

## Can the existing gate distinguish the decisions?

I reran [the real-data deterministic gate](../../src/document_ocr/labeling_agents/r35_validation_gold.py#L525) on A as submitted on ordinals 2, 3 and 10. I then changed just the disputed field on each to its frozen value. All six targets canonicalized. There were no findings on 2 and 3 in either state. On 10 the same unrelated carrier-name warning appeared in both states. The gate can confirm that a string occurs without deciding why it was printed. It also cannot recover a missing target by checking only submitted values. This makes the exclusion inventory and the independent review of semantic roles valuable even where the target validates.

## Reproduction

The private replay directory contains the frozen reference and scripts. Run from the repository root with the approved training interpreter. `pr.sh` sets module paths for the sibling private reader directory and the archived panel. `result.py --final` verifies the OCR binding, receipt digests and complete original A/B population, then compares values and source-region agreement. `held.py` reproduces the unscored branches and ordering diagnostics. `metric.py` runs the controlled metric changes. `existing_gate.py` checks the three paired decisions. `context.py` gives the post-freeze aggregate precedent and hashes for the protected sets. These scripts operate offline. Only the private comparison reads the original response ledger, opened in read-only mode. Keep quotations, raw marks, names and identifiers private. Results are specific to this selected panel and prompt versions.
