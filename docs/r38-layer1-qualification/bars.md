# Which tests decide Layer 1 readiness?

28 December 2026. **A usable blank, a Clerk-ready interface and a training-quality filled document are three different results.** The current reports contain evidence for the first, identifiable defects at the second, and incomplete evidence for the third. The following cross-check uses only existing local measurements, CPU replays and source inspection.

## What was actually specified

The external documents and the original scoring code are under the local [Gemini audit directory](file:///C:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/). The paths in this section are relative to that directory.

1. `flow_v8_reconciled_execution_plan.md` lines 23–31 and 69–73 explicitly retired the proposed 32-feature blank AUC cutoff of .78. It asks for three checks. Use paired real trees with noise, fresh live requests including failures, and fixed forms with fixed shipments through actual rendering and evidence checks. Keep Modes A and B visible. `flow_v8_steps1_3_certification_report.md` lines 59–137 compares repaired v8.0 and v8.3 on 91/94 real fronts, 256 Mode A and 128 Mode B blank requests and 184 filled requests. The v8.3 choice was a comparative decision. Its better full-order coverage coexisted with worse cover position and width/height than repaired v8.0. The previously reported 1,191/1,191 detection result used reversed arguments and also failed every unchanged control, as [reproduced here](../r38-stationery-review-20261227/decode.md). Current [Gate-0](../../src/document_ocr/synthesis/flow_v8/evidence_gate.py#L1272) rejects that argument mistake.
2. `layer1c_arm2plus_500_certification_report.md` lines 41–90 describes 150 forms. The actual G1–G7 decisions are in [certify_layer1c_full_audit.py](file:///C:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/scratch/certify_layer1c_full_audit.py#L1003) lines 1003–1096. The [v5 result](file:///C:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/layer1c_cert_gallery_v5/cert_150_v5_full_report.json) explicitly records `all_quantitative_gates_pass = false`. V5 missed G4 at .9883 and G6 at 104/150, one short of 105. Caption-only AUC and pooled results from earlier versions answer different questions. Neither replaces the original failure. The [later corrected-bank analysis](../r38-stationery-fixes-2026-12-27.md#L107) still found G4 misses on two panels.
3. `layer2_clerk_master_plan.md` lines 78–86 defines a separate, later **filled-document** trial. Its 80 real and 100 synthetic cases, four arms, clean physics and safety, adversarial checks, Gate-0 ≥72%, shape ≥48%, position ≥62%, one-page 28–42%, two height bins within three percentage points, upper right/left .70–.85 and visual audit apply to that joint comparison. They cannot decide whether a blank's borders, tables and entry space work. A proposed move to a higher target one-page rate in `layer2_clerk_dspy_gepa_certification_report.md` lines 61–72 changes the reference population. In the earlier real reference 60/149 bills were one page. Report both the population and the target before using that rate to make a decision.

| Legacy test | Exact measurement and scope |
|---|---|
| G1 | Zero bank validation violations and fallback reference/route cues, empty detected leak/hygiene lists in blank and filled OCR. Absence of detector hits has limited scope. |
| G2 | No non-spacer region pairs with normalized intersection area over .0001. Under 5% right-edge offsets over .015 among full-ruled first shipper/consignee pairs whose adjoining horizontal edges are within .02. Under 2% of counted blank lines with explicit horizontal scale below 70%. Optical style separation is a separate inspection. |
| G3 | Filled upper punctuation 10-feature AUC ≤.62, star and quotation each 30–46%, numbered 4–14%, exporter 10–26%, booking reference under 12%. |
| G4 | Filled upper masked TF-IDF AUC ≤.94, complete-name-and-address under 15%, zero fallback reference/route cues. Pairs can cross cells and residual entered tokens survive masking. |
| G5 | Filled middle-band mean lowercase ≥190 and mean alphanumerics from long regions ≥120. This mixes preprint and entered content. |
| G6 | Build acceptance ≥70% and originals rejection ≤2% of visited cases. The script rounds acceptance to one decimal percentage point and sums matching reason counts. Also report unique affected requests. |
| G7 and G8 | Median bank prose Jaccard under .35, each cargo-footer and legal clause uniqueness over 75%, positive final new-word slope. Inspect unselected, stratified blank and completed examples separately. G8 has no automatic pass calculation. |

Three implementation details affect interpretation. First, the old G2 script regenerates packet geometry, skips exhausted packets and counts line-scale settings. It cannot certify every emitted glyph or the original first-attempt yield. Score the actual saved specs and count failures separately. Second, G3–G5 use `flow_v8_r35_train.jsonl`, the already accepted subset. Scores can improve when an upstream defect preferentially rejects difficult layouts. Measure both before and after acceptance. Third, `view.py` coverage depends strongly on candidate count, matching and page mix. The steps 1–3 panel matched 98 examples across nine strata, the stationery study subsampled 100 and the Clerk pilot subsampled 36. None is a constant estimate of possible KIE F1.

## Rechecking the Clerk pilot

The [archived Track B v2 scores](../../artifacts/flow_v8/clerk_v2/cert_stage23_v2/synthetic/stage23_view_report.json) are a different experiment from the current A/B form system. The pilot used 36 synthetic cases per final arm. The [driver](../../scripts/clerk_v2_stage23_certify.py) rendered available plans even when the pre-render audit failed. Its v5 comparator read the *accepted* 104 of 150 documents. I rejoined manifests, plan cache and raw OCR by case and page, verified that both arms had identical targets for all 36 IDs and reran the current OCR evidence function.

| Stored arm | Pre-audit pass | OCR evidence pass | Both | Only pre-audit | Only OCR |
|---|---:|---:|---:|---:|---:|
| Empirical | 32/36 | 21/36 | 19/36 | 13 | 2 |
| GEPA | 35/36 | 17/36 | 16/36 | 19 | 1 |

The reported 96.2% v5 figure reproduces as **100/104 already selected rows**. The pre-audit and OCR intersection above also omits complete pipeline validation, so it only bounds possible training yield here. Even deleting all four GEPA failure categories named in the later report without any new failures would leave six cases with other reasons, or **at most 30/36 (83.3%)** by that operation. Actual re-authoring could affect more than those four causes. The [saved report](../../artifacts/flow_v8/clerk_v2/cert_stage23_v2/synthetic/stage23_view_report.json) has position 16.11% and shape 12.08% for GEPA on matched supply of 36. Replacing the earlier simplified rendering path could change these values, but a between-population comparison with the real blank arm cannot isolate its effect.

## Live CPU interface check during parallel edits

I used the two 150-request [A/B archives](../r38-ab-20261227/replay.md), including 45 compositional covers, and the 179 distinct archived surviving request IDs from the Stage C depth, seed 41, 1,200-update legal-control sample. For the latter I took the first saved attempt in filename order per ID. These 179 cases overlap the earlier request set and represent available draws. They are unsuitable for estimating overall Stage C yield. The probes used the archived packet, scenario, normalized target, original seed and stationery or actual blank vector page. All Clerk planning here was local empirical planning. No LLM, training or new OCR was involved.

**Before the parallel change.** The 27 December temporary adapter inferred functions from stationery headings. The [earlier audit](../r38-flow-ab-2026-12-27.md#L50) identified the same issue. I found all 1,305 cargo spans preserved, yet 129/204 explicit description columns were called package columns. In 294 of 300 cases I could identify a complete target description directly in a planned goods cell. In 122 its column function excluded description. The pre-audit accepted 104 of those. In 102 I independently located a target description of at least ten alphanumerics, allowing wrapping, in the assigned cover column's vector lines under a physical heading. Seventy-one landed under measurement, 21 under gross weight, five under combined weight and measure, five under HM. An in-memory control preserving the text and geometry while supplying explicit hints, including description for combined tracks, relocated those 102/102. This was an interface failure even on already usable form structures.

**After the parallel change.** The new [polished adapter](../../src/document_ocr/synthesis/flow_v8/clerk_v2/synthetic_adapter.py#L497) reads the actual Layer 1C cover. The [function map](../../src/document_ocr/synthesis/flow_v8/clerk_v2/synthetic_adapter.py#L40) now uses explicit functions before wording. I reran both interfaces with the live persona option for grids. In the polished path every one of the 14,179 archived static cover lines had an equal line in the executed output. This is a containment check on vector records. It cannot certify unoccluded ink or unchanged rules. All 294 locatable descriptions went to a compatible column. The original description issue is resolved in this sample.

| Polished empirical path | A/B, 300 covers | C depth, 179 covers |
|---|---:|---:|
| Located description / incompatible route | 294 / 0 | 175 / 0 |
| Located quantity with package type | 272 | 160 |
| Package phrase under weight or weight/measure | 88 | 27 |
| Wrong package route that passed pre-audit | 63 | 18 |
| In-bounds description/gross swaps accepted by auditor | 145/145 | 114/114 |
| Freight owner differing from the physical grid owner | 1/157 | 1/81 |

The remaining package error has a direct cause. The combined marks, packages and description field becomes a single `description` hint. The [empirical planner](../../src/document_ocr/synthesis/flow_v8/clerk_v2/empirical_clerk.py#L536) looks for a dedicated packages field, then defaults to index 1. In `shipped2` ordinal 003 the three columns are the combined narrative, gross weight and measurement. The old plan placed the description under measurement. The new one correctly places the description but still puts the package phrase under gross weight. All 88 cases used a combined field. I located the exact quantity and package type string in the planned cells and found a corresponding normalized phrase of at least five alphanumerics in the wrong cover track's vector lines on all 88. Moving only those strings to the combined field in a copy of the plan restored **88/88 and 27/27** cover placements. I checked the complete multiset of cargo strings before and after. Two of the 88 required more pages. This test establishes one mechanism, without claiming improved OCR.

Two related defects are independently measurable.

* The [pre-audit](../../src/document_ocr/synthesis/flow_v8/clerk_v2/auditor.py#L441) tests index range and searches pooled text. In already passing plans with distinct description and gross columns and correctly routed descriptions, I swapped only those two indices. Every altered plan still passed. Check function-specific ownership as well as range. Single merged fields need an explicit set of compatible roles, with binding of every fact to its row and field.
* The adapter chooses the first freight region. [The physical grid resolver](../../src/document_ocr/synthesis/flow_v8/renderer.py#L333) considers region kind and owner span. For `shipped2` ordinal 080 the adapter uses R18 and the grid owner is R20. In the C sample, seed 990001 ordinal 118 attempt 1 uses R17 versus R19. These are binding discrepancies. A payment note can legitimately use a different box, so require explicit separate ownership for notes and ledger entries.

### Snapshot, validity and reproduction

The synchronized polished run used SHA-256 prefixes `3c8c415e` for the adapter, `068bd47f` for the empirical planner, `4ae3ed0b` for the auditor and `424dc422` for the executor. A mid-edit undefined variable had been fixed before this run. This version still raised a TypeError in seven A/B and three C cases where the [VGM check](../../src/document_ocr/synthesis/flow_v8/clerk_v2/auditor.py#L768) omitted the required [header-unit argument](../../src/document_ocr/synthesis/flow_v8/evidence_gate.py#L788). These are counted as audit errors. The diagnostic executed the unaltered plans independently to inspect routing. No failed audit was counted as a pass.

The [polished generation arm](../../scripts/clerk_v2_stage23_certify.py#L432) observed during this run used v8.3 weights with Stage B, generated 125% of the requested count and skipped missing packets and any exception from the older Clerk's fill used to construct the blank. Its plan cache used only case IDs. This conditions the population on an older writer's success. Freeze a request ledger before that step, record all preselection losses, verify the form, target, persona, model and code digests on cache reuse, and score the same requests through both writers. Keep an all-request yield alongside a matched rendered-case screen.

Private probes are under the local checkpoint `r38-layer1-qualification/bars`. `view.py` reproduces the stored evidence intersections, `live.py` and `proof.py` recorded the initial interface, `recheck.py` covers both updated adapters and the hard swaps, and `package.py` performs the exact-string relocation control. The original source was being edited concurrently. The earlier probe logs describe the historical result, while rerunning the scripts uses the current working tree. Input archives are the paths listed above, with `B0` set to the A/B checkpoint, `M` to the Stage C checkpoint and `Z` to this private diagnostic folder. The later CPU replay took 14.21 s and peaked at 724,728 KiB. No reusable dataset or production source was edited.

The four local checks in `test_bars.py` passed against this snapshot. They pin a simple layout, a merged-field failure and recovery, a disputed freight owner and the archived initial route counts.

### 28 December 2026, 09:11:27 CET recheck

The next source snapshot fixes the observed package placement failure. SHA-256 prefixes were `14697682` for the [planner](../../src/document_ocr/synthesis/flow_v8/clerk_v2/empirical_clerk.py#L544), `8f527572` for the [auditor](../../src/document_ocr/synthesis/flow_v8/clerk_v2/auditor.py#L449), `3c8c415e` for the adapter and `424dc422` for the executor. The planner uses the description column when no dedicated package field exists. The same stored forms, targets and seeds gave the following results on the polished path.

| Check | A/B | C depth |
|---|---:|---:|
| Located package phrase falling into a numeric column | 0/272 | 0/160 |
| Previously misplaced cases now witnessed in the combined vector column, matched by request | 88/88 | 27/27 |
| Wrongly routed description among located phrases | 0/294 | 0/175 |
| Plans passing pre-audit, earlier → later | 220 → 261 of 300 | 138 → 160 of 179 |
| Deliberately swapped description and gross columns still passing | 172/172 | 130/130 |
| VGM audit exceptions | 7/300 | 3/179 |
| Freight owner disagreements | 1/157 | 1/81 |

The swap denominator grew because more unaltered plans first passed. The auditor still checks ranges and pooled text and the [VGM call](../../src/document_ocr/synthesis/flow_v8/clerk_v2/auditor.py#L775) still omits `header_unit_witnessed`. The two disputed owners are the same requests cited above. Both planner and auditor changed, so the overall change in pass counts cannot be assigned solely to placement. These tests cover vector text, before OCR.

Private `recheck2.log` records the two-adapter replay in 11.33 s, peak 723,248 KiB. `merged.py` and `merged.log` check positive placement and `test_recheck2.py` passed five checks including ordered identity equality within each cohort. Source hashes were stable during both replays.
