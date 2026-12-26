# Whole-shipment native replay on donor 05

**A complete change of parties and cargo is feasible within one observed donor capability.** I replayed 50 archived draws on the same one-page waybill, using the first as the reference. All 49 alternates changed all 13 tracked values. Of these, 26 had no finding in any of five current checks. Nineteen of the 26 had a UAE consignee. This is a more demanding control than preserving the shipment and changing its references and equipment IDs.

These are independently populated historical shipment candidates with newly reconstructed R35 projections. They demonstrate a working path through the native machinery. They do not prove that the historical sampler can accept an arbitrary new R35 transaction, nor establish 26 unique layouts, independent human labels or a training release.

## What was replayed

1. Use the existing pilot donor receipt set. For all 50 draws verify candidate and applicable wording hashes. Use `PaddleTemplateCatalog.render` from `src/document_ocr/synthesis/paddle_templates.py`, then rebuild blocks from its span proofs with `paddle_bindings.compile_blocks`, physical and row groups and the native reflow engine. Confirm that the second rendering reproduces the page arrays and passes conservation, view and relevant privacy checks in `paddle_validation.py`. No value was forced into an incompatible slot.
2. Start from the target of **this native rendering**, before any later historical augmentation. Project packages and seals through the historical comparison map. Verify the constant non-negotiable waybill caption, issuer line, two references and handover text on every draw against the reviewed 05 conventions. Use the explicitly printed booking, which equals the bill on these 50. Check exporter and importer declarations against the two owned spans and printed captions before attaching registration IDs to shipper and consignee. The internal importer owner name suggests VAT. The printed registration caption controls the type. Canonicalize through the current R35 direct task and check synthetic relations. The first draw reproduces the separately reviewed fixture after undoing its reference-only change.
3. Require intact checkpoint-186 spatial token alignment under 6,140 per page and 19,200 overall. All 50 fit, at 1,101–1,303 tokens. Independently run the R35 deterministic labeling gate, verbatim audit, V8 evidence gate, leaf audit and scenario plausibility checks. Count any finding, even a warning, separately from a clean pass.

| Result across all 50 | Count |
|---|---:|
| Native replays and strict R35 projections | 50 |
| Verbatim, leaf and plausibility checks individually clear | 50 each |
| Current V8 evidence check clear | 46 |
| Deterministic labeling check with no findings | 28 |
| All five checks clear, including the reference | 27 |

The 22 deterministic flags concern source casing. The four evidence findings concern equipment size or type. Three draws have both. These require review. Nothing establishes that all 23 observations are unusable. Do not silently normalize casing or relax type evidence.

## What actually changed

The 13 tracked values were bill, both party names, both addresses, both registration IDs, vessel, equipment ID, seal, cargo description, package count and gross amount. Both party contact blocks and both ports also changed in the first passing alternate. Its 107 regions replaced 100 on the reference, with 1,271 aligned tokens versus 1,202. The registration lines moved from zero-based regions 58 and 59 to 63 and 64. Matching by old OCR index would have fetched different text. The new consignee name occurs four times including repeated commercial references. Counts and weight each occur twice. The equipment ID and seal each occur once. No prior bill, equipment ID, seal, party name, registration ID or vessel survived a normalized search of this alternate's OCR.

The selected private fixture is a diagnostic only. Full relational consistency, geography, issuer wording, unedited background and complete negative-field review remain open. No labels were sent outside the workspace.

## Why an arbitrary modern sample does not drop in

All 50 observed shipments used one refrigerated container with a temperature setting. The observed size varied, with 44 high-cube and six standard-height 40-foot examples. Each had one goods group. Of 1,488 accepted C targets, 668 have one equipment item, 40 have one refrigerated item, 28 additionally have a temperature, three also have the same title category, and zero additionally have the observed equal bill and booking convention. No C target has the same exact issuer string. This measures the intersection of constraints on one fixture. Other forms and independent reference bindings require separate tests.

The next native bridge should sample a new shipment under the form's supported relationships and certify every repeated occurrence. If different booking and bill values are wanted, give each reference its own reviewed binding and test the new convention. If a carrier, heading, quantity level or auxiliary ID cannot be replaced coherently, select a compatible form or review that extension first. Preserve the observed shift in line counts and prove ownership after reflow. The current positive result is for donor-conditioned generation followed by R35 evidence projection. A general R35-first writer and arbitrary document-to-template conversion remain unproven.

Private scripts `inspect5.py`, `full.py`, `review.py` and `support.py` reuse the donor pilot's reviewed render and audit helpers, the historical field projection, and the checkpoint-186 tokenizer. Use the same environment as the donor replay with the pilot's private fixture directory available read-only. No model training, external inference or repository changes were performed for this probe.

## Follow-up on all 23 rejected alternates

**Recovering the missing casing step raised five-check clearance from 26 to 45 of the 49 alternates.** This is a controlled comparison with the same rendered inputs and check implementations. It explains a pipeline-stage mismatch. The native candidate target precedes a later casing update. I independently compared my proposed changes with the archived final synthetic labels only after applying them.

1. Reconstruct the same 50 draws. For every eligible literal field, require one unique printed variant from the production printed-case index. Require that it differs only in case, is present as a literal in the final raw input, and is present within a replacement receipt whose owner matches the field. Count the owner independently even if the same locality occurs under several headings.
2. There were 85 differences on 22 bills. These affected 22 discharge ports and 21 each of vessel, loading port and issue place. All 85 had exact owner anchors. **85/85** matched the corresponding archived final targets after the casing change, zero before. This confirms why comparing an intermediate candidate directly with final-case requirements understates the yield. The new comparison does not imply other post-render augmentations can be copied without their matching OCR.
3. I changed only those literals in diagnostic label copies. I repeated ordered canonicalization, relation, spatial alignment, deterministic, verbatim, leaf, evidence and plausibility checks. The first draw and 45 alternates passed. All four remaining failures were equipment witnesses, including three that had also failed casing before. None of the four was waived.
4. In all four the equipment and seal precede the size wording on the same row. The [high-cube refrigerated matcher](../../src/document_ocr/synthesis/flow_v8/evidence_gate.py#L129) fails on two instances of `40RF HIGH CUBE`, one of `40' HIGH CUBE REFRIGERATED` and one of `40RF 9'6`. I reproduced all three failures separately from the page. It accepts `40RH` and `45R1` and rejects bare `40RF` for this high-cube target. Treat the three full phrases as positive controls for a reviewed extension, keeping the height requirement. A passing expression somewhere else on the page cannot establish an equipment-specific match.

These probes used `fresh/casing.py`, `case_trial.py` and `case_late.py` in the private checkpoint. The scripts derive and apply the proposals in scratch, then check the exact owner and historical final-case controls. Require those owner checks before any release. The diagnostic targets remain separate from the corpus. Forty-five accepted alternates of one observed form cannot estimate the acceptance rate on other families.
