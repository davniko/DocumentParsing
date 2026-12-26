# R34v2 baseline qualification on the expanded extraction task

26 December 2026 · [Build plan](r38-baseline-qualification-20261226/build.md) · [Reader experiments](r38-baseline-qualification-20261226/experiments.md) · [Costs and offline replay](r38-baseline-qualification-20261226/replay.md)

**Proceed with the reviewed real-label and native-template preparation. Keep the 794 layout-derived examples out of a comparison build until their cross-block ownership and upstream provenance have been addressed.** The pilot produced working examples, gave us reproducible acceptance tests, and found a specific way the old recipe can silently train the wrong answer under the expanded policy.

I used the [revised source register](r38-donor-refresh-checks-20261226/bank.md) from the [previous audit](r38-where-synthesis-differs-and-donor-refresh-2026-12-26.md). The target remains `bill_of_lading_extraction_r35_reduced_direct`, the expanded task used for R37/R38. I ran the 12 proposed historical bills, 20 pages and 1,756 OCR regions through DeepSeek V4.1 Flash 1214. All 72 real requests and one fictitious control completed. Cost was **$0.292454471**. The smaller number of underlying bills matters much more for inference than the number of calls. No production samples, model weights, training code, source documents or comparison splits changed. No KIE training or long decoding run took place.

## What is actually ready?

| Product | Evidence from this round | Decision |
|---|---|---|
| 53 direct real examples | Twelve complete review packets with verified evidence positions. Two worked examples with 85 leaves went through the real trainer's data loader and collator. | Use the evidence-first workflow with explicit review. No blanket promotion by model agreement. |
| 641 native synthetic examples | Eight existing templates compiled with changed facts. All four other pilot sources yielded bill-number edits. One form supported 49 other shipment draws. | Retain native OCR editing. Expand and test bindings by owner, repeated appearance and capacity. |
| 361 fresh, 318 inpaint and 115 edit examples | Layout operations ran. The historical mixer lost and imported party evidence across its cut. Unchanged ancestry still risks evaluation exposure. | Rebuild the assignment of values to blocks and verify clean upstream ancestry before relying on these rows. |
| Scoring and diagnostics | Loader replay, clipping stress and 90 deliberate semantic changes expose several ways to get a reassuring score. | Keep the primary metric and add explicit counts for the failure modes below. |

### 1. Direct labels are recoverable with review

The [source replay](r38-baseline-qualification-20261226/reader.md) accounted for all four previously unexplained changed sources in the 200. It found later hash-linked privacy edits, including two superseded replacement fragments. Preserve final OCR order and those correction records. The prior proof alone is insufficient.

Two initial readings recovered 581 and 587 of 603 retained historical facts after aligning equipment and package identities. The six-leaf difference came from telephone splitting. Both matched all 135 independently reviewed equipment, allocation and package leaves. The evidence reader returned 1,093 exact claim quotations. Even so, they agreed on errors, including unprinted handover endpoints, a name borrowed across roles and omitted on-deck wording.

The revised direct prompt found all 30 preferred typed registrations and proposed two more. It passed schema validation on all 12 bills. It also dropped two legitimate containers after calculating check digits incorrectly. **Use the model for scope and interpretation. Compute verification arithmetic in code.** The separate service decision pass fixed both one-ended schema failures when joined to the evidence reader and preserved an explicit review of two uncertain load values. All tests are in-sample, relative to scoped AI review and historical controls.

Read the detailed checks by topic.

| Topic | Before seeing the answers | After the live run |
|---|---|---|
| Active policy and historical facts | [Reference and exclusions](r38-baseline-qualification-20261226/policy.md) | [Per-bill decisions](r38-baseline-qualification-20261226/policy-reads.md) |
| Titles, principal versus agent and registrations | [Owned occurrences](r38-baseline-qualification-20261226/parties.md) | [Roles, types, declarations and SCAC](r38-baseline-qualification-20261226/parties-reads.md) |
| Equipment, quantities, marks and handling | [Independent evidence](r38-baseline-qualification-20261226/semantics.md) | [Reader results and exclusions](r38-baseline-qualification-20261226/semantics-reads.md) |

Pilot indices are zero-based in the register, source, policy, reader experiment and cargo notes. The identity appendix's case numbers and the donor appendix's two-digit ordinals are one-based. Thus index 4, case 5 and donor 05 refer to the fifth source. A historical synthetic child, a fresh shipment draw and the direct anonymous bill are separate observations even when they share this parent.

### 2. A strong native-template result, with a precise limit

Replacing every occurrence of the full bill number still broke a related reference on **four of eight** [active donors](r38-baseline-qualification-20261226/donors.md). Short versions and linked bookings need their own bindings. On one of the [four reconstructed donors](r38-baseline-qualification-20261226/newdonors.md) the bill and seal contained identical characters. Only the bill occurrences should change. Seven deliberately wrong seal or quantity assignments passed the standard checks and failed the independently reviewed row links.

I then tested [50 whole-shipment replays on donor 05](r38-baseline-qualification-20261226/fresh.md). All 49 alternates changed 13 tracked facts including parties, addresses, identifiers, cargo, amount and equipment. Twenty-six passed all five checks initially. Restoring the printed casing after rendering raised that to **45 of 49**. Every one of the 85 revised values agreed with the separately archived final labels. The remaining four use plausible refrigerated high-cube descriptions outside the evidence checker's recognized vocabulary.

This is strong evidence for reusing the underlying native machinery. These shipments were drawn under one donor's historical conventions. Of 1,488 existing modern C rows, 28 had one refrigerated container with a temperature setting, three also matched the title and zero additionally matched the equal bill and booking convention. Treat that convention as a tested capability. Separately test a change to it. Do not copy all historical coincidences into a universal template requirement.

### 3. The biggest remaining risk is losing ownership at layout boundaries

In the [placement experiment](r38-baseline-qualification-20261226/placement.md) the original R34 worker produced 60 of 96 requested records with the smaller historical donor pool. In a separate controlled stress test, 200 current synthetic inputs were supplied to the old mixer. It initially returned zero of 60. Replacing only the strict target constructor in memory yielded 60 schema-valid records. All lost document type, 32 of 131 party IDs in the answers lost their printed support and 53 of 60 outputs contained a foreign lower-block ID candidate. Only ten passed all three observation checks. No change was applied to the production code.

This explains why updating the label schema and reusing the old merge would produce a weak baseline. A party can be named above the cut and identified in a declaration below it. A correct rebuild must bind both printed occurrences to the same new party, remove contradictory foreign facts and verify the full packet after reflow. A new HTML fill is also a different observation process. In fixed-frame tests, 15 of 22 tracked equipment strings moved more than 2% of a page dimension despite the lower pin. The layout control and the realized values require separate measurements.

### 4. What the baseline will tell us

Run one matched historical comparison once the data checks pass. The [training and scorer replay](r38-baseline-qualification-20261226/decode.md) shows why the headline score needs context. Swapping eight seal links still scored about .994 composite. Omitting all marks scored about .996. The page-cut stress test lost 66 regions while global truncation remained false. Add checks for printed evidence, ownership, missing positives and zero-support classes at the actual model input.

The [build plan](r38-baseline-qualification-20261226/build.md) orders the remaining work, records the decisions required before promotion, and separates the no-training same-shipment diagnostic from the eventual recipe comparison. This audit supports preparing that comparison. It does not show that either training recipe will reach or surpass the earlier R34v2 result.
