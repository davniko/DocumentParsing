# R34v2 benchmark identity and common-task replay

[Decision and proposed comparison](../r38-realism-and-r34v2-baseline-2026-12-26.md) · [Private replay and scope](replay.md)

26 December 2026. CPU audit of existing SFT artifacts and greedy predictions. No training, new generation or external calls.

**The historical .9471 is reproducible. Even on the same recorded inputs, the same references and a reduced common task, the strongest recent Flow pilot trails that checkpoint.** The shortfall on these runs survives removing schema-specific fields. The comparison still confounds training exposure, source mix, objective, spatial model and decoder task.

## Which R34 is the baseline?

The SFT baseline is `artifacts/kie-training/r34-r64-local-e12-spatial2d-flow-inpaint-ipf12000-v2`, selected checkpoint **1500** at epoch **6**. The similarly named v1 run records an interrupted failure. The later R34 RL experiments are separate models. The v2 terminal status pointer says manifest pending, but `manifest.json` exists with status complete. `best-adapter-export.json`, `checkpoints/trainer_state.json`, the evaluation receipts, recorded predictions and actual weights agree.

The final adapter is byte-identical to `checkpoints/checkpoint-1500`’s adapter. SHA-256 is `f5e8dcab993826eebeeb304ca25ae792462fa835d8cf5f100b1447c4384a2f27`. All 14 tensors in the final spatial companion are elementwise identical to corresponding tensors embedded in that adapter. The companion hash is `1ab5da067813fd19e959b67ea31b368752d787833939d75f34facf302ba0d36f`. Use the complete `final-adapter` directory including the configuration and spatial companion to identify this baseline.

| R34 step | Epoch | Nominal draws through step | Native composite | JSON / schema valid out of 60 | Common composite |
|---|---:|---:|---:|---:|---:|
| 750 | 3 | 36,000 | .934348 | 59 / 55 | .940938 |
| **1500** | **6** | **72,000** | **.947073** | **59 / 56** | **.954253** |
| 2250 | 9 | 108,000 | .913918 | 57 / 53 | .918806 |
| 3000 | 12 | 144,000 | .924614 | 59 / 55 | .928173 |

At 1500 native field F1 was .921495, category .957699 and cargo relation .962025. The native exact match rate in `checkpoints/eval_results.json` was 7/60. Composite F1 measures pooled facts. It cannot be read as a fraction of flawless bills.

## What was held constant?

The selected R34v2 run and Experiment C share all 60 validation document IDs, source IDs, raw text hashes, joined raw text and page records exactly. I inspected the four cached validation Arrow shards per run. All encoder input IDs, attention masks, spatial features, pages and roles agree, and neither run has a source truncation flag. R35’s page cap therefore makes no observed difference to these Val-60 inputs. **Every native target token sequence and length differs.** R34 totals 38,865 target tokens, median 623.5. C totals 45,474, median 737. That is about 17% more tokens over this panel.

| Dimension | Historical R34v2 SFT | Experiment C |
|---|---|---|
| Training pool | 11,052 template synthetic + 600 real + 6,493 Flow/inpaint = 18,145 | 1,488 accepted synthetic |
| Epoch | 12,000 IPF draws grouped on `sourceDocumentId` | 1,488 uniformly sampled records |
| Best validation checkpoint | 1,500 of 3,000 updates | 186 of 186 |
| Exposure at selected weights | 72,000 nominal draws | 8,928 nominal draws |
| Page embedding | Learned discrete page embedding | Hybrid continuous page embedding |
| Detached-confidence focal gamma | 1 | 0 |
| Optimizer warmup | 120 steps | 40 steps |
| EVA seed | 20260923 | 20261212 |
| Greedy generation max length | 3,400 | 3,600 |
| Validation schedule | Every 750 steps | Every 62 steps |

Both use the `google/t5gemma-2-270m-270m` revision `7c38f16641f455ef0685b18431faf1b17722d5a1`, LoRA rank 64, alpha 32, effective batch 48, schedule-free AdamW, external constant learning rate .0001 and .01 smoothing. The historic pool hashes matched all three split entries, including the 6,493-row Flow/inpaint file with hash `d85c5116c59ee2cb7340bb54e5ce90a7abbfd2a443bc37a97765b0423f2d3ee6`. The 6,584-row file belongs to v1's configuration. The selected R34v2 weights received **8.06 times** C’s nominal document presentations. Equal epoch counts do not equalize exposure. Draws include repeated examples between epochs. The first existing R34 evaluation alone is already at 36,000 presentations.

## Common projection and paired results

I followed the convention in `docs/r37-independent-audit-2026-12-18.md` section 3.2. The reference is current `mpci-bl-r35-paddle-spatial-v1/validation-r35.jsonl`. Apply the same projection to every parseable generation and reference. Remove document type, transport carrier name and code, party identifiers, marks and handling instructions. Keep seal numbers without attributes. Keep only the printed package quantities, dropping quantity-free package rows. Remove empty transport. Preserve all remaining shared facts, including equipment, ownership, service modes and quantities. Leave malformed JSON malformed. All projected references pass the registered R34 task with its hash-pinned constraints. Evaluate case-insensitively with production `structured_metrics`. Nine projected references differ from the historical projected targets. Using those older targets instead yields .953379 for R34 and .823146 for C.

| Selected model | Native composite on its own task | Common composite on Val-60 | Common composite on the 28 where all five parse |
|---|---:|---:|---:|
| R34v2 | .947073 | .954253 | .966690 |
| Experiment C | .782163 | .823195 | .906901 |
| Experiment D | .688991 | .723676 | .907309 |
| R37 Option B | .792599 | .801963 | .921506 |
| R37 v2 | .835702 | .857683 | .925369 |

Only compare model-to-model values within a common column. The common projection evaluates fewer facts, and the original generation tasks still differ. The +4.10 point change from C's native to common score is **not** an estimate of the performance gain from training a smaller task. Native schema validity remains relevant even when scoring a parseable output on shared information.

| Val-60 selection | n | R34 | C | C minus R34 in points | Paired interval in points |
|---|---:|---:|---:|---:|---|
| All | 60 | .95425 | .82319 | −13.11 | −19.49 to −8.45 |
| Both JSON valid | 48 | .96754 | .89115 | −7.64 | −11.18 to −5.01 |
| Both pass their original schemas | 31 | .97076 | .92006 | −5.07 | −8.37 to −2.83 |
| High geometry similarity | 42 | .96519 | .83998 | −12.52 | −19.68 to −7.48 |
| Low geometry similarity | 18 | .92519 | .77533 | −14.99 | −33.51 to −5.37 |
| Low similarity and both parse | 13 | .95472 | .86973 | −8.50 | −17.97 to −3.68 |

The historical similarity flag uses the maximum cosine over 600 real training bills’ normalized 174-dimensional first-page occupancy fingerprints with threshold .75, via `synthesis/direct_layout/realism_audit.py`. It measures geometry and cannot establish novelty or source independence. All intervals are percentile ranges from 20,000 paired document resamples with NumPy seed 20261226. Each draw recomputes all three pooled micro F1 ratios then averages them. This measures document sensitivity only. Model seed, dependence within families and repeated validation use remain outside these intervals.

Of the −13.106 points, −6.826 comes from 48 jointly parseable bills, −6.280 from 11 where only R34 parses and zero from one where neither parses. For each F1 component I used `N=2TP`, `D=predicted+reference` and `F=sum(N)/sum(D)`. The contribution for a group is `(ΔN_group − mean(F) × ΔD_group) / mean(D_total)`, taking differences C minus R34 and averaging over components. The symmetric product identity makes this sum exact. This division is descriptive. It cannot predict how much a syntax correction would recover.

## Scope of the historical claim

There is no Ext split in the original R34v2 SFT run. The older audit reports .95956 Val and .87258 Ext for its **separate constrained** 2,400-token decode with current references and a common projection. That audit records that the new predictions were held in memory. Those numbers belong to a different generation protocol. I did not reconstruct a paired Ext comparison from its aggregate results. A matched comparison there would require a separately sourced R34 prediction archive or another decode. Neither panel establishes transfer to an independent UAE production sample.

## Reproduction

From the repository root run `bash <score-directory>/run.sh`. `base.py` resolves source directories and the frozen task constraints. `score.py` verifies prediction receipts, canonical references, best-step identities and native score agreement for six metrics to absolute tolerance 1e-10. It then projects, scores and resamples. `strata.py` reconstructs the historical similarity flags and group accounting. `artifacts.py` checks datasets, adapter hashes, spatial tensor equality and cached inputs. Read `score.log`, `strata.log`, `artifacts.log` and the corresponding SHA-256 inventories. No original text or generation strings are stored by these probes.

Repeating the analysis with the pinned R34 constraints bound explicitly reproduced all three probe logs byte for byte. The complete repeat took 21.94 seconds, using one logical CPU and 148,308 KiB peak resident memory. These timings cover offline analysis only.
