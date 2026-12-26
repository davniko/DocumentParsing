# How to run and interpret the comparison

## What we fixed before measuring the candidate

The question is whether the updated historical donor recipe competes with the current synthetic recipe under the same small KIE budget. The historical .94 figure describes a different task, population size and training exposure. The [historical reconstruction](../r38-realism-and-r34v2-checks-20261226/mix.md) recovered 72,000 draws over six epochs, including 18,123 distinct rows. This experiment takes exactly the same **proportion of draws by branch** after integer rounding. It has only 8,928 exposures of 1,488 rows. Equal row counts and optimizer updates do not imply equal tokens, time, number of independent templates, opportunities to learn an attribute or number of stored source documents.

| Setting | Locked interpretation |
|---|---|
| Reference run | [Phase 5 C, 1,488, FG0](../../configs/training/experiments/flow_v8_phase5_prescale_gate_1488_fg0_local.yaml) |
| KIE schema | `bill_of_lading_extraction_r35_reduced_direct`, compact serialization, input-only prompt |
| Source | Paddle raw order with continuous spatial features, 6,140 per page, 19,200 per document |
| Target | 5,500 maximum training tokens, 3,600 generation limit, check both separately |
| Extractor | Pinned T5Gemma 2 270M–270M, LoRA rank 64 and alpha 32, unchanged spatial configuration |
| EVA | Same procedure, seed 20261212, 512 samples, maximum 512 forward passes. Each arm uses its own training inputs. |
| Schedule | One GPU, bucketed shuffle, six complete epochs, batch 1, accumulate 48, 31 updates per epoch, 186 total |
| Optimization | Seed and data seed 424, learning rate 0.0001, schedule-free AdamW, 40 warmup steps, smoothing 0.01, focal gamma 0 |
| Reporting | Steps 62 and 124 as diagnostics. Step 186 as primary. Greedy one-beam trainer generation. Val 60 and Ext 89 reported separately. |

The choice to match the EVA **procedure** allows the intervention to include the data-dependent initialization it produces. A controlled comparison of data after identical initialization would need a single saved starting state for both arms. Deterministic algorithms are not forced in the reference run. One seed cannot measure seed variability.

The bound private configuration `release/audit/training.yaml` and the separate `analysis/phase5-c-fixed.yaml` differ only in the training source path and hash, run ID, adapter name and tracking tags after parsing. The private control uses the archived C training file. I verified the control with the actual training CLI. Both disable automatic reload of the validation winner. Otherwise neither the endpoint nor the final test predictions would be guaranteed to represent step 186. The archived C experiment selected 186 anyway. This control is for reproducibility. Running it again solely to restate a recorded result would add substantial cost.

## Rehearsal of the analysis on archived outputs

I computed the following directly from the two stored greedy prediction directories under `artifacts/kie-training` using the new paired analysis in the private checkpoint. C is `flow-v8-phase5-prescale-gate-1488-fg0`. D is `flow-v8-1-stage3-prescale-gate-1488-fg0`. These numbers **do not involve a new extractor**. They demonstrate that the scoring protocol can reproduce the archived comparison and quantify the uncertainty from the observed shipments.

| Panel | C | D | C minus D | Paired central 95% resampling interval | Duplicate-free schema-valid C / D |
|---|---:|---:|---:|---:|---:|
| Val, 60 | 0.78216 | 0.68899 | +0.09317 | +0.01914 to +0.17886 | 30 / 19 |
| Ext, 89 | 0.71666 | 0.69840 | +0.01826 | −0.05256 to +0.09379 | 35 / 27 |
| Val, 59 after excluding teacher-linked shipments | 0.78071 | 0.68579 | +0.09492 | +0.01961 to +0.18512 | 29 / 18 |
| Ext, 88 after excluding teacher-linked shipments | 0.72524 | 0.69415 | +0.03108 | −0.03521 to +0.10516 | 35 / 27 |

The interval for Ext includes a reversal. The large Val difference between the two historical synthetic runs was a poor guide to the magnitude of the Ext difference. A single headline is particularly weak evidence here. The two teacher-link rows illustrate a sensitivity we can use for the donor run. They leave the R33 teacher's historical Val selection exposure intact. See [lineage and control experiment](ancestry.md).

The private analysis binds the split source hashes and shipment ledger. It requires unique document IDs, equal membership and matching reference labels for both methods. On each of 20,000 draws with seed 20261226 it resamples the same whole shipment groups for both methods within one split. It sums matched, reference and generated facts before dividing separately for field, category and cargo F1. The composite is the mean of the three. Report strict validity separately. The [scorer controls](decode.md) explain why ordinary value credit can survive invalid answers and why a cargo-free record can have only two-thirds self-score. The interval quantifies sensitivity to shipment sampling under this grouping, with correlated templates, prior development use and training seed variation outside its scope.

## After a new fit

1. Keep the two original holdouts unchanged. Always report every prediction, including parse failures, with both paired intervals. Inspect exact schema validity with duplicate keys rejected, strict owner and row association, original order of marks and unsupported additions. Keep the production scorer intact. Compare stored C predictions only under equivalent inference. A constrained result needs the same constrained implementation on each side.
2. Report the full sets and the stored teacher-link sensitivity. Show known versus other forms using actual contributing parents, the large-equipment stratum and the branch-specific missing-field support. Very small strata are case reviews. Never switch the primary result to the favorable subset.
3. If donors win on comparable cells, use the [same-shipment placement test](observations.md) to separate donor structure from motion. If the gain is isolated to shared forms, test form familiarity. If advantages exchange on rare fields or long equipment lists, first inspect printed exposure and allocation semantics. If both recipes fail on the same correctly printed cases, inspect the label, decoding and scoring path before changing layout.
4. Distinguish a recipe benchmark from a factorial experiment. Direct data, historical content, static material, reader noise, category mix, effective donor count and layout interventions all differ. A single result cannot isolate those causes. For a paired generator experiment, bind identical transaction and disclosure records with unit/owner evidence, demand the same printed facts, count refusals in both directions and compare actual model observations. The [V8 clerk pilot](pair.md) shows why handing over only the extraction target creates a hidden unit intervention.
5. The panels have been used diagnostically and are largely Egypt-facing. They remain the defined comparisons. Evidence about production in the UAE would require an appropriate prospective panel. No measured input distance implies a specific F1 gain or permission to scale.

The private command below is an offline analysis of completed prediction folders. It does not generate predictions. Give the candidate as the left operand to report candidate minus comparator. The paths in the output inventory include the input prediction hashes.

```bash
"$TR" "$W/analysis/contrast.py" "$W/release" \
  "$CANDIDATE_PREDICTIONS" "$CONTROL_PREDICTIONS" "$W/analysis/new-score.json"
```
