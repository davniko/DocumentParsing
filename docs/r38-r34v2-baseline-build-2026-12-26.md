# Updated R34v2 donor benchmark for the current extraction task

26 December 2026 · [Exact comparison](r38-baseline-build-20261226/experiment.md) · [Data and exposure tables](r38-baseline-build-20261226/population.md) · [Model-input measurements](r38-baseline-build-20261226/observations.md) · [Private handoff and validation](r38-baseline-build-20261226/release.md)

## Decision

**Use the 1,488-document release for one controlled comparison of training recipes.** Keep the historic score out of the acceptance criterion. This package supplies updated answers to what the extractor actually receives, a reconstructed historical mixture and an executable matched training configuration. No KIE extractor was trained or evaluated on the new mixture. Nothing here establishes a new F1 or a scale decision.

The strongest result before training is the **difference between content placement and text dimensions**. The donor benchmark covers 64.19% of real cover neighborhoods when measuring token shape, position and role together. Archived C covers 28.38%. Looking only at token dimensions reverses the result, 53.38% versus 73.65%. Across 794 identical shipments, moving the content toward a new Flow proposal changed median paired cover shape coverage by only +0.68 percentage points. The donor advantage in that measurement was already largely present in the original groups and text. This weakens the case for changing only the layout sampler to close this gap. It leaves typography, segmentation, the clerk's choice of mentions and how the different parts of the form are populated as separate, testable questions.

## What was built

| Training channel | Documents | What changed |
|---|---:|---|
| Anonymized real | 53 | Current answers to the retained Paddle OCR. Independent reading, source review, conflict and omission decisions. |
| Native template | 641 | Original synthetic shipment draws recompiled with their own historical template and rebound to the current schema. |
| Fresh layout proposal | 361 | New conditional V4 geometry applied to a qualified filled OCR packet with one source of facts. |
| Inpainted | 318 | 159 layouts with two different shipment fills each. Shared footprints and retained pins checked on output. |
| FlowEdit | 115 | An edited parent proposal with the same placement and evidence checks. |
| **Total** | **1,488** | **2,859 pages and 255,548 OCR regions.** |

Each row is used once per epoch. This is the [historical branch mixture](r38-realism-and-r34v2-checks-20261226/mix.md) scaled from actual draws. It is also a deliberately limited historical comparison. It preserves current answers, protects against mixing facts and restores the correct training budget. It uses the original synthetic transactions and the audited templates that can actually carry them. It does not duplicate the original full-scale IPF schedule, invent a new population of transactions, splice unrelated declarations, replace the native observation process with fresh OCR or claim 200 usable whole-bill templates.

The 200-parent register produced 143 parents with historical native draws. Only 78 produced certified synthetic content under these checks. Including the direct branch, 112 distinct parents contribute. Upstream geometry used 954 training bills and 106 internal validation bills. These counts overlap. Template familiarity, historic selection of the R33 teacher and a limited number of rare fields remain confounders. The benchmark is suitable for a **recipe-level decision on these panels**. It cannot settle unseen-form or UAE generalization by itself.

## Findings with consequences for synthesis

1. **Apparently missing labels can be caused by an unrelated gate.** Every synthetic IMO example initially disappeared. Reconstructing local rider page numbering, service and equipment evidence, and removing unprinted aggregates restored 103 qualified IMO-bearing variants. A hundred enter the selected synthetic rows, along with one direct positive. The 100 come from just three forms. They cannot establish generalization across issuers.
2. **Preserve what a number means.** A shipment can contain nested packaging, several additive types or explicit per-container component counts. A single level index cannot describe all three. The [controlled V8 replays](r38-baseline-build-20261226/pair.md) found a concrete way to print the right number with the wrong package noun while passing the ordinary checks. Keep the allocation and printed-unit evidence with generation, even when the answer schema does not expose it.
3. **Changing one set of shipment facts can invalidate printed auxiliary content.** Four historical refreshes updated cargo totals and retained the previous shipment's auxiliary weight rows. All 104 traced auxiliary values agreed with the stale source. They remain excluded. A separate V8 test overwrote the gross weight while keeping stale per-container display data. The evidence checker was correct to flag it. Require dependent displays to reconcile before rendering, then independently check the final observation.
4. **Support a value in the right place.** On 177 variants, whole-page matching found an alternative casing in another location. The final review used replacement owners and retained regions. The final reserve has identical layouts and membership after the case corrections. This also matters for carrier names, identifiers and repeated equal quantities.
5. **Account for who was lost.** Even after the recovery there are only seven documents with ten or more containers against C's 146. Forwarding-agent IDs have no positive support. The donor recipe is stronger on several spatial measurements and weaker on exposure to several target populations. Report both. Grouped sensitivity and strict parsing matter even when the overall composite looks encouraging.

## Audit map

The [earlier pilot](r38-r34v2-baseline-qualification-2026-12-26.md) defined the initial risks and the [comparison design](r38-donor-refresh-checks-20261226/comparison.md) defined the experiment. The following appendices distinguish the final release from intermediate audits. Their counts are successive versions or overlapping measurements. Never add those counts together.

| Question | Record |
|---|---|
| How were additional readings, cost, evidence and disputes handled? | [Direct join, costs and controls](r38-baseline-build-20261226/direct.md), [source and privacy review](r38-baseline-build-20261226/reader.md) |
| What did the policy change? | [Common fields and intermediate donor review](r38-baseline-build-20261226/policy.md), [cargo, packages and equipment](r38-baseline-build-20261226/semantics.md), [final local field review](r38-baseline-build-20261226/closure.md) |
| Which identifiers and contacts survive? | [Early family audit](r38-baseline-build-20261226/parties.md), [recheck](r38-baseline-build-20261226/recheck.md), [separate historical control disclosure](r38-baseline-build-20261226/previous-control.md) |
| What was selected, rejected or recovered? | [First complete donor pass](r38-baseline-build-20261226/donors.md), [recovery and reproduction](r38-baseline-build-20261226/recovery.md), [IMO losses](r38-baseline-build-20261226/imo.md), [long inventory corruption](r38-baseline-build-20261226/long.md) |
| Which models and movements were actually used? | [Source exclusions, refit and matched proposals](r38-baseline-build-20261226/ancestry.md), [initial placements](r38-baseline-build-20261226/placement10.md), [final placements](r38-baseline-build-20261226/placement.md) |
| What exactly can be compared? | [Population](r38-baseline-build-20261226/population.md), [input geometry and paired experiment](r38-baseline-build-20261226/observations.md), [V8 clerk pilot](r38-baseline-build-20261226/pair.md) |
| Is the result consumable by the trainer? | [Preflight and scoring](r38-baseline-build-20261226/decode.md), [Arrow, collator and exposure replay](r38-baseline-build-20261226/transport.md), [release and integrity](r38-baseline-build-20261226/release.md), [experiment settings and paired scoring](r38-baseline-build-20261226/experiment.md) |

The reported AI and deterministic reviews protect a specific build. They are not human certification of every fact or permission to redistribute any of the source material. Keep the private checkpoint and its ledgers within the project.
