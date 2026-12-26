# V8.3 compiler, topology, geometry and selection

Independent CPU audit of the archived V8.3 validation report, 26 December 2026. All checks used local artifacts. No model was trained. Private scripts and aggregates live under the review checkpoint in `ancestry/`.

## Selection can suppress real layouts

I applied [the actual coherence predicate](../../src/document_ocr/synthesis/flow_v8/packets.py#L497) to each compiled real cover, supplying the structural role and observed fused box for each leaf. It rejects 683/1,564 training covers (43.7%) and 49/94 validation covers (52.1%). Resolving each guillotine tree first gives the same rejection totals. These are selection effects on real-derived layouts, with some uncertain input labels. They do not measure error rates on generated packets.

| Trigger on observed boxes, overlapping | Train | Validation |
|---|---:|---:|
| Number of originals above cargo | 429 | 32 |
| Freight payable above cargo | 260 | 20 |
| Route beside notify | 133 | 5 |
| B/L number | 110 | 12 |
| Small party | 52 | 6 |
| Upper-right clutter | 4 | 3 |

The largest concern is `y2 < cargo_y + 0.01`. This rejects a field ending exactly where cargo starts. Requiring an actual cargo header or canvas removes the default boundary of 0.45. Of the 1,552/93 remaining covers, 442/32 respectively trigger at least one of the first two rules. On 122/30 the largest triggering vertical gap is within 1% of page height. Requiring a V2 role grant and four verified sides for the earliest cargo region leaves 416/22 covers. Even when the triggering field must also meet both tests, 117/11 covers in 27/3 isolation groups still trigger. All 11 validation cases have boundaries within 0.001 page height. This directly challenges the rule as a universal quality criterion. It does not justify accepting arbitrary placements. Compare the observed order and adjacency by layout family, preserve physically feasible arrangements, and gate on actual usability.

[Batch assembly](../../src/document_ocr/synthesis/flow_v8/packets.py#L788) counts exhaustion after six retries and continues with the last result. The archived screen's generation summary lacks those counters and the saved packet manifest lacks leaf boxes. Zero geometry failures does not establish zero exhausted or incoherent covers. Record initial, rejected, exhausted, retained and OCR-accepted boxes per mode and cause. The 184 requests comprise 159 Mode A and 25 Mode B. In the archived raw Mode A probe, V8.2 → V8.3 lowers movement at the top from 8.2% to zero and B/L y above 0.10 from 34.7% to 22%. Route beside notify rises 7.1% → 16%, small parties 19.4% → 21%, and B/L center left of 0.45 rises 2% → 12%. Diagnostic thresholds and production cutoffs differ.

## Reconstruction and splits

The [compiler](../../src/document_ocr/synthesis/flow_v8/compiler.py#L1221) replay with guarded cascade reproduced the complete archived manifest including both file hashes in 38.9 seconds at 2.36 GiB peak RSS. Of 3,760 candidates, 3,389 compile, 360 fail partitioning and 11 lack regions. All 3,389 round trip with max absolute drift 3.786e-7. Mean cover IoU of 0.94868 measures the compiler's fit to supplied boxes. It says nothing about sampled Flow boxes.

I recomputed all six V8.0/8.2/8.3 split file digests and row counts. The union has 309 training and 58 validation isolation groups, 1,544 and 106 shipment groups, with zero overlap on either key. Against the 149-row R35 KIE sensitivity register there is no shipment overlap. Broader training isolation IDs recur for 40/60 Val and 42/89 Ext examples in every version. This shows potential familiarity with form families. The shipment test found no duplicates. Avoid a claim that all evaluation families are unseen.

All 1,504/91 V8.0 training/validation cover leaf arrays remain identical. V8.3 preserves 1,465/89 exact trees. For V8.2, 519/31 serialized trees changed and 374/22 actual Stage 1 token sequences changed. The reported 354 needs an explicit signature definition. The 60 additional training covers average weight 0.6133 versus 0.8097 common. The actual cascade touched 154 pages, including 98 training covers averaging 0.5822. [Normalization](../../src/document_ocr/synthesis/flow_v8/compiler.py#L1386) rescales the 0.85 cap by 1.02269, leaving 60 training pages at 0.86929. The two samplers normalize again, preserving relative weighting. No isolated ablation attributes the NLL change to the cap.

Training uses effective role. Of 418 staged training legal sheets, 134 resolve to legal, 243 to hybrid, 24 to continuation and 17 to cover. The 284 changes rely on proposals. This deserves targeted review before equating staged counts with supervision.

## Learning versus target construction

I rescored the three saved Stage 1 models against all three validation sets. Repository batch reduction reproduces 0.973396, 0.970280, 0.944898. Pooling masked next-token loss on identical 169 pages gives the following matrix. Lower is better.

| Checkpoint | V8.0 targets | V8.2 targets | V8.3 targets |
|---|---:|---:|---:|
| V8.0 | .97402 | .99007 | .96804 |
| V8.2 | .96956 | .97391 | .96446 |
| V8.3 | .95516 | .96907 | .94856 |

V8.3 wins across all three targets and on the 91 common covers alone. A paired percentile bootstrap resampling whole isolation groups 10,000 times (seed 20261226) has intervals spanning zero. For V8.3 targets on common pages the 95% difference intervals are [−.0371, .0060] versus V8.0 and [−.0475, .0226] versus V8.2. These are development results with checkpoint selection on validation.

[Mode B](../../src/document_ocr/synthesis/flow_v8/compositional.py#L410) has zero forbidden route entries. But 118 × 63 × 45 × 161 = 53,859,330 raw combinations. Grouping by 2,436 distinct top+route and 186 cargo+footer role-count vectors and weighting by multiplicity, at most 13,428,945 (24.93%) pass caps, logo/signature limits, notify and B/L requirements, vessel compatibility and port presence, before remaining checks or deduplication.

The archived crossed matrix contradicts its universal claim. V8.3 Flow's core IoU peaks on V8.2 trees (.51602 versus .51452). On V8.3 trees V8.0 wins MAE and V8.2 wins both IoUs. I independently held the same 91 V8.3 trees fixed in sorted page-key order, sampled all three full checkpoints on CPU with 24 Heun steps and paired seeds 0–2, and averaged by page. CPU noise differs from the original accelerator run.

| Model | MAE | All IoU | Core IoU | All IoU against fused leaves | Core against fused leaves |
|---|---:|---:|---:|---:|---:|
| V8.0 | .04580 | .23023 | .51365 | .22845 | .50827 |
| V8.2 | .04681 | .23013 | .51421 | .22820 | .51051 |
| V8.3 | .04667 | .22645 | .51048 | .22494 | .50644 |

All paired 95% group bootstrap intervals for V8.3 differences span zero. All-leaf IoU versus V8.0 ranges from −.0194 to +.0072. No reliable geometry winner. [Evaluation](../../src/document_ocr/synthesis/flow_v8/trainer.py#L651) supplies real trees and compares to boxes resolved from those trees before production snapping or resampling. Only geometry is averaged across seeds. Auxiliary heads and 25 table cuts use the first seed.

[Control tests](../../scripts/train_flow_v8_stage2.py#L114) measure increased vertical-border probability in 94/94 cases and freight-table kind probability in 69/73 existing freight regions at page level. Trees and column masks stay fixed. [Blueprint conversion](../../src/document_ocr/synthesis/flow_v8/trainer.py#L1082) also overrides non-grid kinds and borderless sides. Certified training covers have 768 full, 27 semi, zero borderless and 769 unknown styles versus 128/49/7 requested in the generated pool. Test final rendered control fidelity separately.

Sources under `artifacts/flow_v8/` include all three dataset manifests, saved Stage 1 and 2 weights, stage gate reports, `stage2_flow_dit_v8_3/v8_3_crossed_proof_report.json`, and `v8_3_clerk_v5_screen184/`. Private replay scripts are `replay.py`, `splits.py`, `nll.py`, `cross.py`, `aggregate.py`, `count.py`, `real.py` and `adj.py`.
