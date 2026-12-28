# Port binding at the evidence gate

**Ten A1 documents were being rejected for correctly printed route values.** There were eleven affected covers in total. One also had an independent missing-vessel finding, which still blocks it. This was an interaction between a layout convention and the evidence reader. It is not evidence that the generator reversed the shipment route.

## Independent diagnosis

I inspected the actual rendered route strips for all eleven covers. For each I also read the two printed role rectangles from the saved Clerk bundle and located the unique Paddle region whose center lay inside each one and whose name before any country suffix matched that role. Both values landed in the intended boxes on **11/11 covers**. The admission reader has no such privileged access and still receives only the declared target and OCR.

In a representative side-by-side row the two heading spans were x = 242–407 and 689–870 px. Their values began at x = 117 and 549 px. The loading value started too far left to be considered under its centered heading. The discharge value began far enough to the right of that same heading to be considered beside it. In staggered rows a value in the previous row could similarly count beside the other heading. A repeated discharge location in a delivery column, or an address containing the destination, could then stand in for the actual port. The old diagnostic could be wrong even when both port names survived perfectly.

## What changed

[The post-OCR evidence reader](../../src/document_ocr/synthesis/flow_v8/evidence_gate.py) resolves a clear pair before considering individual-slot evidence. It requires one standalone loading caption and one standalone discharge caption. It recognizes the observed shorter forms with omitted “of” and “Load Port”. For adjacent columns the entered midpoint must be within half the distance between heading centers. For vertically separated headings the entered region can also overlap its own heading horizontally. A candidate must begin below the heading's top, have its midpoint below the bottom and begin within one heading height after the bottom. This uses the local line scale. The name must occupy the whole leading component before an ordinary or full-width comma. Each slot must have a unique candidate. Competing inline evidence disqualifies this interpretation.

Both names are supplied to this step as an **unordered set**. Only the OCR geometry determines the returned order. Reversing the target's names leaves the interpretation unchanged and raises both swap findings. Where a complete pair cannot be established, the existing independent slot and inline checks still run. Cover presence, wrapped evidence, vessel, party and every other admission check remain in force. No receipt or rendering code and no real-donor baseline were changed.

## Matched replay

Joined the archived generated records with their own Paddle pages, ordered by page index. Ran the previous and current evidence functions on the same bytes. Changed only the two target names in a separate copy for each distinct nonempty pair, leaving other route values alone. The table counts a swap detection only if a port-specific swap diagnostic appeared. Other evidence failures do not count as detections.

| Panel | OCR documents | Raw port holds, old → new | Eligible name swaps | Detected, old → new | Full Gate-0 admissions, old → new |
|---|---:|---:|---:|---:|---:|
| Before | 149 | 0 → 0 | 147 | 133 → 145 | 130 → 130 |
| Control 2 | 150 | 0 → 0 | 147 | 139 → 147 | 126 → 126 |
| A1 | 149 | 11 → 0 | 147 | 115 → 145 | 119 → 129 |

The raw counts are diagnostics on manifest targets. Admissions come from rerunning the full builder, including alignment, validation and the remaining gates. Both control training JSONL outputs remained byte-identical. All earlier A1 admissions survived. The ten extra admissions are exactly the ten documents with no other blocker. The previous and revised readers gave identical **non-port** diagnostics across these runs and their target mutations. None of the previously detected swaps was lost.

Two controls reduce the risk of a misleading mutation denominator.

1. Repeated on the actual **released canonical rows**, excluding missing pairs. The reader detected 127/129 before, 123/123 in control 2 and 125/127 in A1. Clean released rows triggered no evidence error. Four swapped targets still escaped. One uses bare “Loading” and “Discharge”, two have both values in one OCR region and one fuses a vessel and loading value. These require additional disambiguation. Passing this check does not prove complete ownership recovery.
2. On documents with saved printed boxes, independently located one OCR entry in each intended slot. Exchanged those two region texts in a private copy, retaining original targets, positions, receipt/delivery repeats and address distractors. Before, 132/133 swaps were detected, up from 122. On A1, **134/134** were detected, up from 106. On the eleven disputed A1 pages the old code caught only 2/11 of these reversals. The revised code catches 11/11. This tests OCR corruption on the original render. The printed blueprint is used only to select the regions for the test.

As a further regression check, the two archived repaired 184-document panels and the 150-document Layer 1c panel had unchanged original port holds and overall evidence pass counts. No previously detected swap was lost there. Two historical documents already had a clean-input port flag plus another failure, so those panels should not be treated as pure negatives.


## Verification and cost

Ran the [dedicated regression suite](../../tests/test_flow_v8_port_binding.py), existing evidence regressions and targeted Stage 3 tests with `pytest -q tests/test_flow_v8_port_binding.py tests/test_flow_v8_evidence_regressions.py tests/synthesis/test_flow_v8_stage3.py -k 'port or evidence or gate0'`. All 54 selected tests passed. The new tests cover both OCR orders, swapped and correct targets, adjacent and stacked forms, receipt and delivery competitors, an address containing the destination, full-width punctuation, contradictory inline values, duplicates, partial-name traps and missing direct ownership. Ruff checks passed.

For reproduction, join each generated manifest with its own raw pages by document ID and sort by page index. Exercise `audit_r35_post_ocr_evidence(target, pages)` unchanged and with a deep copy in which only the loading and discharge `name` values are exchanged. Exclude rows without two distinct names from the swap denominator. Repeat on the rebuilt canonical train rows. The independent physical test uses midpoint containment of the OCR value in each saved cover rectangle with roles `port_loading` and `port_discharge`. It requires exactly one name-matching region per role. This excludes fused and split entries from that second test.

On 448 raw documents across the first three arms, median CPU wall time for the full evidence function was 3.242 s before and 3.029 s after (one warm-up, five alternating paired passes, OCR and file reads excluded). Middle halves were 3.133–3.261 and 2.995–3.102 s. The same process holding both versions peaked at 135,664 KiB RSS. A standalone original run peaked at 134,032 KiB. These are local timings, with concurrent jobs running. No training or inference was necessary for the comparison.

## Combined replay

Combined arm 1 had 150 raw documents. The old gate flagged three correctly printed covers. I checked the three rendered strips and OCR boxes independently. The correction releases two, while one retains a missing-vessel failure. Full admission moves from 124 to 126. With 148 distinct port pairs, target-name reversal detection moves from 129 to 143. On the released rows it is 121/124. All three misses had fused OCR regions. On the separate physical exchange test 124/124 were detected, up from 110. No previous swap detection was lost.

I separately checked every released loading or discharge name against its own source vector rectangle, using the normalized text of lines whose midpoint fell inside that role's region. This is a containment check on the **printed** content, independent of the OCR swap reader. All 259/259 names in Before, 256/256 in A1 and 250/250 in Combined 1 were present. It catches a different problem. In four rejected record instances the loading name was absent from its own cover cell and present on an additional sheet. One of the Combined 1 examples repeats the same name as the place of receipt, so cover-wide string presence alone would be insufficient. Those rows remained excluded. Control 2 had no corresponding original per-page bundle for this extra check.

Combined arm 2 completed with 149 raw documents and no clean port flags under either reader. Both builds admitted 124 and the released train files are byte-identical. Target reversal detection increased from 128 to 143 of 146 raw pairs and from 107 to 119 of 121 released pairs. The separate physical exchange test improved from 108 to 120 of 122. The revised gate lost no prior target reversal detections. All 245 released names were present inside their printed vector cells. The two released misses have centered captions with leading field numbers. These fail the standalone-heading criterion and the individual-slot test does not bind them. The third raw miss has OCR-fused caption words and a caption joined to its value. That document also fails independent equipment checks. These are known blind spots. The experiment establishes the specific admission repair and its limits, without certifying general port-role recovery on every future layout.
