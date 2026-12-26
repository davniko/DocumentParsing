# Independent Phase 2 audit of R35 service, originals and party evidence

[Back to the independent review](../r38-flow-v8-phase2-independent-review-2026-12-25.md) · [Local replay guide](replay.md)

**The clerk now prints the service and originals information that was often missing in the previous 1,488. The reported perfect evidence score comes from applying the admission test to its own survivors. It cannot measure label accuracy.** The updated gate catches many substantive mistakes. It also rejects spatially intact evidence and accepts several classes of incorrect or omitted answers.

## Population and replay

Arm A has generated covers. Arm B uses held-out real cover structures with synthetic shipments. Each contains the same 168 shipment targets and rendering options, paired by index. The arm name “Val-91” is a pool label. No second set of 91 independent shipment targets enters these denominators. I regenerated every scenario from the recorded seed, confirmed the original target in both manifests and replayed alignment, verbatim checks, evidence checks, canonicalization and leaf checks on the saved OCR. All admissions, accepted targets, input regions and serialized OCR text reproduced, 160/168 A and 156/168 B. The comparison reuses shipments across arms.

The new evidence check alone reports failures on five raw A records and six raw B records. Other tests account for further rejections. The benchmark filters with this function at `scratch/run_phase2_benchmark.py` lines 626–710 then repeats it at 908–975. Historical samples did not undergo that preselection. Direct comparisons should show all attempted records, failure categories and separately measured error rates among admissions.

## Evidence that improved

* **Service.** `src/document_ocr/synthesis/flow_v8/clerk.py` lines 562–566, 1563–1570, 1900–1906 and 3382–3406 now connect the root service object to the document and its required mentions. On all raw bills, each arm has 66/66 load labels with a matching mode expression outside obvious clauses and carrier-name lines. Handover endpoints occur together in one OCR region on 79/81 A and 80/81 B. The prior 1,488 had 0/695 and 0/670 under these screens.
* **Recoverable rejections.** The three remaining handovers survive in the positions and words. Two A covers have vertically stacked fragments in one column interleaved with other columns. One B cover returns a right-hand token before the left-hand one. Reordering those regions alone, preserving every word and coordinate, clears all three evidence failures. The validator concatenates OCR in native order (`evidence_gate.py` lines 435–469).
* **Originals.** The clerk now places a labeled note if a count slot is absent (1924–1933). An independent check for a matching count on the caption line or immediately below or to its right, using the total in a sequence, passes 125/134 A and 132/134 B before filtering. The same check found 837/1,185 on the previous build. Review of the nine remaining A cases found two truncated headings, four O/0 OCR substitutions, one joined caption, and two count surfaces whose specific originals heading was unclear. Both remaining B examples had truncated headings. The screen uses the generator’s caption vocabulary, so it is inappropriate as a general real-document score.
* **Party values.** All 374 raw identifier targets per arm have an alphanumeric match inside one OCR region. The alleged owner swaps in both arms involve the same shipment. The identifier occurs below the notify heading and name, then again with explicit notify attribution in cargo. The first occurrence has an importer-registration caption. The validator treats that as an independent consignee assignment, ignoring the enclosing block. Supplying the local notify context to that line clears both rejections. This proves an unresolved distinction between registration category and owner, with no demonstrated value swap.

## Ownership comparison

I counted a target identifier once if at least one OCR region contained its value preceded by its role name, ignoring punctuation and case. Expanded names include exporter, importer, SHPR, CNEE, notify and forwarder. These are lexical measurements. Repeated values can satisfy multiple owners. Geographic mix, caption language and OCR segmentation matter.

| Accepted population | Literal role | Including aliases | Notify subset including aliases |
|---|---:|---:|---:|
| Previous V8 | 2,531/3,456 | 2,600/3,456 | 441/569 |
| A | 115/356 | 247/356 | 34/53 |
| B | 93/345 | 206/345 | 28/48 |
| Real validation and extension | 11/344 | 163/344 | 0/56 |

The literal shortcut weakened substantially. The notify difference remains. The prefix pools at clerk lines 1388–1427 and 1451–1519 name notify directly for ordinary consignees. The intended exception is now visible. For sampler-identified financing-bank or bare-to-order cases, 10/12 accepted A and 5/11 accepted B notify identifier targets have IMPORTER next to the value, while 0/12 and 2/11 respectively have NOTIFY. These are small, correlated subsets.

The report's alias metric at benchmark lines 950–975 counts candidate lines via substrings. **REG matches REGARDING in the fixed shipper-packed clause** (clerk lines 153–164). That clause alone contributes 93/181 supposed literal ID lines in A and 108/193 in B. Of all selected lines, 119/305 A and 155/311 B lack any target identifier from that bill. Restricting the same line heuristic to a region with a target value gives 105/186 A and 84/156 B alias lines instead of the reported 40.7% and 37.9%. This sensitivity check can miss legitimate split captions and does not establish semantic ownership.

## Challenges on accepted OCR

For each test I kept OCR fixed and modified a separate copy of the canonical target. Counts below are altered targets that **still passed** the evidence, verbatim, schema and leaf checks. The denominator is eligible documents for that specific alteration. These tests establish weaknesses in the checks. The incidence of naturally occurring errors remains unknown. The published 100-case regression uses 20 constructed vector blueprints with a forced service and count, no OCR, and a stale page counter as its fifth corruption (`tests/synthesis/test_flow_v8_stage3.py` lines 973–1107).

| Change | A passed | B passed |
|---|---:|---:|
| Change destination handover | 0/77 | 0/73 |
| Change unmixed load category | 1/62 | 1/59 |
| Change positive originals count greater than one to one | 21/91 | 17/90 |
| Remove service object | 109/109 | 105/105 |
| Remove count | 127/127 | 125/125 |
| Move explicit shipper identifier to consignee | 0/19 | 0/17 |
| Move explicit notify identifier to consignee | 0/4 | 0/4 |
| Move importer-prefixed notify identifier to consignee | 7/7 | 2/2 |
| Omit sole explicitly attributed shipper identifier | 78/78 | 67/67 |
| Retag that identifier as OTHER when previously typed | 76/76 | 65/65 |

Moves use a unique value, a single source identifier and a consignee without identifiers, excluding unified social credit codes. The single incorrect simple load that survived in each arm matched LCL in a carrier name. Each arm's lone mixed-mode case also passed both single-mode substitutes. Of incorrect counts changed to one that survived, 20/21 A and 15/17 B contain a one-of-many sequence. The validator at lines 314–417 looks for an expected token without first parsing the total. Owner checks at 589–658 derive allowed owners from the answer, collapse notify instances and agent roles, and do not compare caption semantics to identifier type.

The existing label policy in `docs/kie-real-baseline-label-policy-2026-10-05.md` lines 1108–1153 requires a stated originals total and shipment-level service evidence. The next validation should reconstruct claims independently of the answer, compare both directions, restrict service evidence to local operational declarations, parse originals sequences before comparing totals, and resolve the enclosing party and identifier type before accepting a value. Include recoverable positive cases and adversarial omissions alongside substitutions. No model performance effect was tested.

## Reproduction

The private probes `replay.py`, `diagnostics.py`, `specific.py` and `challenge.py` use adjacent `common.py`. Run from the repository root with H pointing to the brain directory containing `scratch/phase2_benchmark`, train Python, repository root and src on PYTHONPATH and synth site-packages available. `pins.json` records SHA-256 for both arms' manifests, raw and accepted OCR. The earlier train and real comparison inputs are checked against `artifacts/kie-training/flow-v8-stage3-prescale-gate-1488-fg0/dataset-report.json`. These checks replay saved observations without rendering, external inference or training.
