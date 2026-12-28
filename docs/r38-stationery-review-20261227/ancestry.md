# Separating Flow checkpoint quality from physical corrections

27 December 2026 • Independent audit of the Steps 1–3 certification and its relevance to the stationery run

**Keep the horizontal correction. Keep V8.3 as a fixed engineering reference. Treat claims of its general superiority over V8.0 as unresolved.** A much larger effect follows from the treatment of the very same predicted rectangles. The vertical intervention has a useful average effect on undersized fields but can move intact groups to make a misidentified or unusually small region satisfy a fixed minimum.

## Reproducing the real-form preservation test

I loaded the two compiled archives, fitted [shared boundary relations](../../src/document_ocr/synthesis/flow_v8/physical_form.py#L207) on the training covers only (1,504 and 1,564 covers, 17 and 19 relations respectively) and resolved the validation trees before any Flow prediction. I applied the current [X solver](../../src/document_ocr/synthesis/flow_v8/physical_form.py#L377) followed by [Y redistribution](../../src/document_ocr/synthesis/flow_v8/physical_form.py#L760). I used certified style when available, then proposed style, V2-only freight (unknown treated as absent), and certified drawn sides only. This combination reproduces .945001 V8.0 and .946392 V8.3 mean page IoU and all four selected V8.3 examples (.94635, .99545, .99402, .99325). With proposed freight and border information filling missing values I get .9444 for V8.3. The gallery copy of `steps1_3_audit_gallery/certify_steps1_3_summary.json` still reports .83573 at line 90. Keep the final configuration and final table together.

| V8.3 validation, 94 covers | Mean page IoU | Minimum | Pages below .80 | Leaves below .50 | Of those, V2 role and complete box | Pages failing current hard gate |
|---|---:|---:|---:|---:|---:|---:|
| Resolved source | 1 | 1 | 0 | 0 | 0 | 33 |
| X alone | .9942 | .9643 | 0 | 0 | 0 | 33 |
| X and Y | .9464 | .2315 | 7 | 96 | 27 | 21 |

There are 2,918 leaves including 1,199 with V2-granted role and complete box. Eleven covers fall below .90. On 1,564 training controls, 73 fall below .80 and 156 verified leaves fall below .50. The gate uses [synthetic cover requirements](../../src/document_ocr/synthesis/flow_v8/packets.py#L511) on the resolved roles and boxes. These failures mix annotation problems, legitimate exceptions and poor structures. They cannot be counted as verified false rejects. Compiled cells can differ from the original visible form. The test measures displacement, without certifying what was originally printed.

### Isolating the failure

* Validation index 41 passes the gate after repair despite mean IoU .3947. Its **ungranted** cargo canvas height grows from .028 to .105. The vessel, loading, discharge, delivery and freight payable cells have V2 role and complete box grants. Each has zero overlap with its previous location afterward. For example, loading moves vertically from [.2941, .3198] to [.2692, .2927]. Setting only the cargo floor to zero on that tree restores .9760 and reduces verified leaves below .50 from nine to zero. The resulting page fails the cargo size gate. This is a conflict between preserving source geometry and provisioning writable area.
* Across the 12 validation covers with cargo below the .105 floor by more than .0001, that single intervention changes average IoU from .8061 to .9536 and reduces verified leaves below .50 from 19 to zero. Among 39 such training controls it changes .7700 to .9386 and 60 to eight. This ablation locates the dependency. It does **not** justify removing the floor. Index 60 has two narrow cargo canvases and a missing required field. Distinguish complete cargo canvases from subdivisions or unresolved regions before applying a whole-canvas minimum.
* The Y solver computes aggregate donation bounds, then [scales entire subtrees](../../src/document_ocr/synthesis/flow_v8/physical_form.py#L860). The initial starvation flags are fixed. A sum of child minima allows redistribution within the donor, while uniform rescaling preserves the donor's original ratios. Five previously compliant training leaves fall below their individual floors by over .0001, including a verified shipper at index 404 (.04476 → .04265). If scaling uniformly, bound the shrink factor using every affected descendant's individual minimum divided by its current height. Recheck all minima after allocation and track unmet demand separately.
* A repaired party height can be .043999999999999984. The solver allows .0001 slack while the gate compares directly with .044. Nudging only party heights short by less than 10⁻¹⁰ upward by 10⁻¹⁰ removes the last hard objection on two validation and 13 training controls. Use common numerical tolerances at both boundaries. This is distinct from genuine shortfalls.
* Reapplying both solvers moves at least one coordinate by over .0001 on 16/94 validation and 390/1,564 training controls. Maximum changes are .01125 and .06467. Preserve a clear single application point and test repeat use before composing additional passes.

## What the boundary prior actually learns

For unique roles I recomputed right-side distance within .015 on V8.3 training covers, excluding coincident outer-frame edges as in the fitted prior. The learner requires ≥20 groups and ≥90% agreement under both page and equal-group weighting.

| Pair and evidence | Covers | Groups | Cover agreement | Group agreement |
|---|---:|---:|---:|---:|
| Consignee and shipper, all | 1,557 | 293 | 97.69% | 96.82% |
| Same, both roles and right sides V2-granted | 1,034 | 200 | 98.36% | 96.41% |
| Consignee and notify, all | 1,555 | 291 | 90.87% | 96.69% |
| Same, both roles and right sides V2-granted | 1,022 | 198 | 88.26% | 96.75% |

The first link is robust. The second crosses the learner's own acceptance boundary when limited to granted evidence. This subset has a different population mix. The link still represents the great majority of groups, with real exceptions. Keep local evidence for open sides. The training fit learns which links to try. The .20 maximum party gap and vertical minima are separately encoded decisions.

## Common real-tree intervention

I bypassed topology sampling, document selection, clerking and OCR. I replayed both full Flow checkpoints on the same 91 held-out V8.3 cover trees sorted by common page key, including the same packed controls. The 24-step CPU Heun draws used matched noise for seeds 0–2 with 128 node slots. I ran the older [snap](../../src/document_ocr/synthesis/flow_v8/tree_codec.py#L414) and both physical solvers separately on those same draws, using predicted border probabilities and each checkpoint's own fitted prior. For postprocessing only, missing style and freight controls use their proposals. These are deliberately matched comparisons. The original Arm 1 used different native populations, 91 vs 94 covers, and may use a different untreated path.

A step means the first shipper, consignee and notify right edges span ≥.032. A short party means any of those heights is below .062, an earlier comfort diagnostic. Neither test alone proves an unprintable field. IoUs and coordinate absolute errors average within page first. Contact uses the repository's directed relation F1. No rejection or retries entered the averages.

| Checkpoint and action | All IoU | Core IoU | MAE | Contact F1 | Steps /273 | Short /273 | Hard fails /273 |
|---|---:|---:|---:|---:|---:|---:|---:|
| V8.0 raw | .23023 | .51365 | .04580 | .85620 | 210 | 102 | 69 |
| V8.0 older snap | .22978 | .51215 | .04615 | .85961 | 204 | 102 | 69 |
| V8.0 X and Y | .23146 | .51669 | .04552 | .86765 | 58 | 102 | 59 |
| V8.3 raw | .22645 | .51048 | .04666 | .85756 | 207 | 101 | 70 |
| V8.3 older snap | .22599 | .50887 | .04699 | .86096 | 204 | 101 | 70 |
| V8.3 X and Y | .22732 | .51392 | .04640 | .86998 | 52 | 101 | 57 |

The matched real controls have 4/91 steps, 10/91 short and 30/91 hard failures. No predicted arm triggered the overlap gate. The new solvers reduce V8.3 instances with at least one of the first three party heights below .0439 from seven to zero. This coexists with 101 short cases because the aim is rescuing severe slivers. The .062 diagnostic should lead to text-fit measurements by page type before considering larger floors.

**Where the remaining steps occur**

| Style, including proposals | Real | V8.0 repaired | V8.3 older snap | V8.3 repaired |
|---|---:|---:|---:|---:|
| Full | 0/46 | 12/138 | 100/138 | 3/138 |
| Semi | 2/43 | 40/129 | 99/129 | 43/129 |
| Borderless | 2/2 | 6/6 | 5/6 | 6/6 |

The all-style improvement remains on the 52 covers with V2 grants for all three roles and right sides. Both versions improve from 114 to 32/156. But restricting further to the **15 with certified semi style**, repaired V8.3 has 21/45 stepped against 1/15 real. Nineteen of those 21 predictions occurred on non-stepped source trees. V8.0 has 12/45 here. The selected full-ruled metric conceals this residual. Few independent examples limit model ranking. I reconfirmed only 27 V8.3 training covers with certified semi style, one with a certified freight grid and none with certified borderless style among all training covers. Open sides can still align as text columns. A physical stroke and a shared text alignment are distinct decisions. Measure intended alignment conditional on nearby rules, style and underlying roles before forcing open-side ties.

**What moved the metric** — Holding the V8.3 draws constant, removing learned shared relations while retaining other physical logic raises steps from 52 to 201. Narrowing the party matching gap from .20 to .11 raises them to 68. Swapping the entire fitted prior for V8.0's leaves 52 and changes mean IoU by .00004. X alone gives .22731 IoU. The geometric alignment gain comes largely from using those relationships, which both training archives support.

Paired percentile intervals use 10,000 resamples of the 52 isolation groups, seed 20261227, keeping all draws and comparisons together and averaging over pages. For V8.3 physical vs older snap, steps change −55.68 percentage points [−64.52, −45.10], contact +.0090 [+.0059, +.0122], all IoU +.0013 [+.0008, +.0021]. Comparing V8.3 physical against V8.0 physical gives steps −2.20 points [−10.98, +4.35], contact +.0023 [−.0102, +.0144], all IoU −.0041 [−.0189, +.0064], core IoU −.0028 [−.0318, +.0171]. The native core ranking reverses on the common trees. These intervals condition on the selected checkpoints, without training-seed or selection uncertainty.

## Attribution and use in the next comparisons

The [earlier paired audit](../r38-flow-lock-20261226/ancestry.md) details changed training populations, role and side sources, sampling weights and selection. The two full checkpoints were selected at steps 8,000 and 6,800 with a single validation noise seed reused in reported averages. Neither model had its step chosen for the physical solver, caption quality or final OCR evidence. The 150-draw stationery panel uses a single repaired V8.3 bundle. It cannot rank competing Flow checkpoints.

The reported 24-cover by 19-payload capacity matrix has rows (221, 203) and (177, 169) with Stage 1 on rows and Stage 2 on columns. The Stage 1 contrast depends on the fixed geometry model, 44 or 34 successes. Their average is 39/456 (8.55 points), or 75% of the 52-success diagonal gap. The column contrast averages 13/456. The interaction is 10/456. The table alone does not yield 78% or isolate leaf density. The topology also changes role inventory, adjacency and subdivisions. The same covers and payloads recur, so 456 trials are dependent. Likewise 21/131 versus 18/132 singleton documents after selection measures a different population. Compare the same payloads and seeds before filtering, then record fit, retries, pagination and acceptance per paired case. For a density-specific effect, vary subdivisions within a fixed role inventory and parent area.

Private reproduction files are in `r38-stationery-review-20261227/ancestry`. Run `priors.py`, `certneg.py`, `certcases.py`, `extra.py`, `extra2.py`, `draws.py`, `compare.py`, `summary.py`, `slices.py`. The draw process measured 357 seconds on two CPU threads with 1.16 GiB peak RSS. No training, remote processing or production changes were involved.
