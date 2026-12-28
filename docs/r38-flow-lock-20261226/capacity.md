# How geometry changes whether the same shipment fits

26 December 2026 · [Decision and findings](../r38-flow-lock-audit-2026-12-26.md) · [Layout intervention](interventions.md) · [Form flags](forms.csv) · [Paired outcomes](attempts.csv)

## What the experiment can distinguish

The supplied review compared median cargo height and concluded that the one-page losses belonged to the Clerk. A median cannot answer the question. A large cargo area can have narrow columns, a title row, a large vertical gap, or ten extra lines from overset party and reference fields. A small one might receive a short cargo description and no overflow. To find the causal path I switched geometry on the same form, replayed the same shipment, inspected the actual arguments entering cargo packing, then tested every combination of changed inputs on the cases whose result reversed.

This is a **deliberate one-page stress test**. A legitimate second sheet is allowed in production. Conservation here means [the Clerk's own accounting](../../src/document_ocr/synthesis/flow_v8/clerk.py#L6454) on a packet with just a cover, including missing facts and unplaced items. Some failures are outstanding notes alone. A success can still contain a bad label, an incorrect semantic owner, small print or a later OCR failure. No PDF, OCR or KIE inference is needed to test this branch. See [the separate physical rule test](placement.md), [Clerk ownership](parties.md) and [the actual caption/heading test](policy.md).

## Matched panel

* Start with the [184-request manifest](../../artifacts/flow_v8/v8_3_clerk_v5_screen184/generated_manifest.jsonl) corresponding to the existing V8.3 screen. Use its pre-admission requests. Use the same target, render options, carrier, metadata, document ID and request seed in every arm.
* In development I used three shipments at the 10th, 50th and 90th percentiles of combined party name/address length among 112 payloads with the seven primary roles populated. Replaying all 256 forms on those three was useful for instrumentation. It gave 496 → 528 conserved V8.3 attempts out of 768 and 494 → 515 for V8.0. That apparent ranking reversed when I broadened the workload.
* For confirmation keep the manifest's 58 requests for zero riders and zero legal pages. Exclude the previously used calibration request in that set, leaving 57. Use the 256 new controls and seeds in [the geometry study](interventions.md). For each payload choose 16 distinct common request positions having the same freight flag with NumPy default_rng seed 945764, sampling without replacement within a payload. Both versions returned all 256 topologies. There are 912 matched attempts, 250 distinct form indices and 57 distinct payloads. The same 912 index pairs apply across both versions. A matched request can generate different trees in the two versions.
* Each attempt creates a single-cover packet and runs `clerk_fill_r35_packet` with validation enabled. Count every attempt, including forms the current selector would reject. Instrument the [first slot writing call](../../src/document_ocr/synthesis/flow_v8/clerk.py#L5484) for shipper, consignee, notify, bill number, vessel/voyage, loading and discharge. Record physical fit and separately try a 5.8 pt minimum. The observer retains one entry per role per attempt. It cannot certify every repeated occurrence. Cross-check accepted assignments against region IDs in the mention ledger. These are the fields actually attempted. An omitted or unassigned field cannot earn a fit. The seven-probe count may differ between topology models. In the within-version comparison all 912 pairs have the same set of measured slots. No attempt aborted.
* Use the original first proposal with current x alignment, the replacement x relation solver alone (X), shared height adjustment alone (Y), then both (XY). The alternatives are computed **before seeing any associated shipment**. There is no search for a convenient payload, content-based resizing or substitution of a failing form.

## Primary results

| Geometry | V8.3 conserved / 912 | Gained / lost vs current | V8.0 conserved / 912 | Gained / lost vs current |
|---|---:|---:|---:|---:|
| Current | 407 | — | 433 | — |
| X alone | 410 | 5 / 2 | 430 | 1 / 4 |
| Y alone | 446 | 42 / 3 | 467 | 35 / 1 |
| XY | 446 | 42 / 3 | 467 | 37 / 3 |

The **wall fix accounts for most of the visible improvement** in [the comparison viewer](comparison.html). The **height intervention accounts for most of the improvement in fit**. X and Y have different jobs. Y and XY tie in both versions, but there are three wins and three losses between them on each version. The final set of successful shipments differs.

| Additional check | V8.3 current | V8.3 XY | V8.0 current | V8.0 XY |
|---|---:|---:|---:|---:|
| First-slot spills | 125 / 5,896 | 60 / 5,896 | 79 / 5,938 | 42 / 5,938 |
| All measured slots fit | 808 | 859 | 844 | 872 |
| All measured slots fit at 5.8 pt minimum | 743 | 799 | 771 | 804 |
| Conserved, all measured slots fit and first cargo header span agrees within .03 | 377 | 428 | 404 | 452 |
| Payloads conserved on at least one of the 16 attempts | 51 / 57 | 51 / 57 | 52 / 57 | 53 / 57 |

In V8.3, 72 individual spills recover and seven new ones appear. Those seven involve forms 28, 171, 136, 162 and 188. They include shipper, loading port, vessel/voyage and notify entries. A separate [development example](comparison.html#dev221) exhibits a similar cost. In V8.0, 48 recover and 11 appear. An average gain cannot be used to approve every rearrangement. The trial mostly increases the number of workable choices for already feasible shipments. The last row is especially important for ruling out the claim that more proposal retries will solve every shipment.

### Uncertainty

Attempts repeat both shipments and form indices. I kept differences paired and resampled whole shipment groups or whole form indices with replacement, 10,000 draws each, seed 74618. As a sensitivity check I independently resampled **both** dimensions, taking the product of their bootstrap multiplicities for each observed pair and normalizing by total weight, 10,000 draws with seed 907117. Below are 2.5th and 97.5th percentiles in percentage points. The crossed resampling is intentionally cautious for a sparse design. These intervals describe variation within this experiment. They omit new optimization runs, incoming carrier families and distribution shift.

| Difference in conservation | Change | Grouped by payload | Grouped by form | Both dimensions |
|---|---:|---:|---:|---:|
| V8.3 XY minus V8.3 current | +4.28 | +2.74 to +5.92 | +2.83 to +5.83 | **+1.94 to +7.04** |
| V8.0 XY minus V8.0 current | +3.73 | +2.52 to +5.04 | +2.37 to +5.19 | **+1.54 to +6.25** |
| V8.3 current minus V8.0 current | −2.85 | −6.47 to +0.55 | −7.70 to +2.00 | −9.97 to +3.95 |
| V8.3 XY minus V8.0 current | +1.43 | −2.08 to +4.93 | −3.40 to +6.29 | −5.56 to +8.19 |
| V8.3 XY minus V8.0 XY | −2.30 | −5.38 to +0.77 | −6.97 to +2.37 | **−9.04 to +4.13** |

This separates a reproducible within-model gain from a still uncertain between-model ranking. Beating the unmodified V8.0 count in one arm is insufficient. Neither non-inferiority nor superiority of a particular checkpoint follows.

## Switching actual checkpoints on an identical sampled tree

I kept every topology fixed, reran the other full Flow checkpoint on the same packed trees with the same noise seed and grouping, and asserted identical ordered role lists. Swap Y copies the other checkpoint's top and bottom coordinates, including frame y. Swap X copies left/right coordinates including frame x, cargo and freight plans. Everything else in those partial swaps stays with the original blueprint, including aspect and region properties. The full swap uses the entire other Flow output on the same tree. A partial swap is a mechanical attribution probe, with no promise that its complete page is ready to issue.

| Frozen topology | Native | Other Flow Y | Other Flow X and tables | Other full Flow |
|---|---:|---:|---:|---:|
| V8.3 | 407 | 426 (+46, −27) | 404 (+6, −9) | 420 (+42, −29) |
| V8.0 | 433 | 425 (+34, −42) | 433 (+8, −8) | 424 (+39, −48) |

V8.0 vertical placement recovers a net 19 on V8.3 trees. Going the other way costs eight. Both directions point to a contribution from vertical allocation. The crossed interval on the first contrast is −1.16 to +5.31 points. This is credible case-level causation, with uncertain average transfer. Selecting a hybrid by the largest number in this table would be premature. Holding Flow 8.0 fixed still leaves a 13-attempt difference between the two topology sets, and holding Flow 8.3 fixed leaves 17. These last comparisons also include changed graph shapes, hence potentially changed noise alignment.

## Inside the 45 changed outcomes

I intercepted [cargo packing](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4576) immediately before the call, including the complete Python random state. For each changed V8.3 result I replayed all 32 combinations of old and new inputs for five factors.

1. The ordered queue of cargo items, including overflow notes generated earlier.
2. Cargo height. Hold its top fixed and move only the lower edge in this local replay.
3. Horizontal extent together with its column plan.
4. Row gap in points.
5. The remaining random state at entry to the packer.

For each case, restoring every factor reproduced the original outcome and setting all five to the new values reproduced the alternative, using whether the packer had outstanding items. A factor counts as active if changing it reverses the result for at least one setting of the other four. A single active factor therefore has a much stronger interpretation than a correlation. The combinations are deliberately diagnostic inputs within the packing function. I do not export them as documents.

| Sole active path, or multiple active paths | XY gains | XY losses | Swap Y gains | Swap Y losses |
|---|---:|---:|---:|---:|
| Cargo height alone | 17 | 0 | 32 | 15 |
| Queue alone | 14 | 0 | 5 | 3 |
| Row gap alone | 1 | 1 | 0 | 1 |
| Multiple factors | 10 | 2 | 9 | 8 |
| Total | 42 | 3 | 46 | 27 |

Thus 47 of 73 differences between actual checkpoint y outputs on the V8.3 trees are controlled solely by cargo height at that boundary. In the XY trial, 14 gains arise exclusively from *what had to enter cargo*. This is why measuring only a rectangle misses an important cause. I also ran a physical one-direction control on the complete Clerk. Reduce the taller cargo rectangle to the shorter height without moving any other region. This removes 22 of the 42 gains, with no invented extra space. The latter intervention tests whether height is necessary in the observed setting, including interactions. It is a different question from whether height acts alone.

For a **full** checkpoint swap the five factors missed one endpoint. I repeated with eight factors, separating the page/remaining positional arguments, y origin and remaining keyword arguments. All 71 changed endpoint pairs then reproduced. In that wider experiment 22 gains and 12 losses depended solely on cargo height. The five-factor attribution above is specific to the stated partial treatments.

### Four inspectable cases

Numbers are zero-based form and manifest indices. The linked diagrams show the actual allocated geometry. They deliberately omit shipment values.

| Case and payload | Controlled observation | Regression check |
|---|---|---|
| [126 and 9](comparison.html#case126) | Two note entries disappear because vessel/voyage and loading port now fit their intended cells. The queue falls from eight to six. Gap stays 3.268 pt. Queue alone decides all 16 paired switches. | Preserve the two slot owners, assert their fields are visible and count their spill lines separately. |
| [219 and 19](comparison.html#case219) | Six unchanged items. Cargo grows from .2955 to .2988. Gap changes from 3.575 to 4.930 pt. Restoring that gap alone rescues all 16 paired settings. | Changing unrelated box execution must leave the cargo spacing draw invariant. |
| [105 and 150](comparison.html#case105) | Cargo shrinks from .3185 to .3156. Restoring both height and packer random state is sufficient. Neither alone is sufficient from the failing combination. | Fix the sampled entry plan, then check available height against the complete packing trace. |
| [169 and 179](comparison.html#case169) | Cargo shrinks from .4106 to .3916. Vessel now fits but issue details and shipped-on-board information spill. Three items become four. The on-board date is lost. Restoring either queue or height rescues it. | Include issue fields and on-board obligations in capacity selection. A better vessel box alone is inadequate. |

**Randomness is a comparison defect with a bounded observed effect.** The same document seed reached the [cargo call](../../src/document_ocr/synthesis/flow_v8/clerk.py#L5695) with different random state in 472/912 XY comparisons. Resetting both state and row gap to the original values in the changed execution alters six outcomes, three in each direction. The net 446 stays 446. It explains individual regressions but does not explain the overall gain. Draw typography, gap and stylistic choices from stable semantic substreams, freeze the selected choices before feasibility testing, then reuse the choices in rendering. The shape of a prior field's exception path must not resample another field's style.

## Rechecking the numbers

[attempts.csv](attempts.csv) has one matched row per form and payload. `v83` and `v80` fix the topology version. The seven unqualified treatment columns per version are binary conservation. `observed` and `spills` count slot attempts and overflow. `swap` refers to the other full checkpoint. `swapY` and `swapX` refer to the partial swaps above. The final columns give the controlled random-state result, a state-change flag and queue equality. [forms.csv](forms.csv) has one row per request with requested controls, flags, continuous spread and cargo height for current and XY. The flags are defined in [the geometry study](interventions.md). No document text, identifiers, OCR or credentials are included.

For example, from the project root the following reproduces the primary paired totals without models, GPU or any private artifact.

```python
import csv
from collections import Counter
from pathlib import Path

path = Path("docs/r38-flow-lock-20261226/attempts.csv")
with path.open() as stream:
    rows = list(csv.DictReader(stream))
assert len({(r["form"], r["payload"]) for r in rows}) == len(rows) == 912
for version in ("v83", "v80"):
    for arm in ("x", "y", "xy", "swapY", "swapX", "swap"):
        changes = Counter(
            (int(r[version + "_original"]), int(r[version + "_" + arm]))
            for r in rows
        )
        print(version, arm, changes[0, 1], changes[1, 0], changes[0, 1] + changes[1, 1])
```
