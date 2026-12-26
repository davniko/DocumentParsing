# Starting from the four donors without active synthesis templates

All four yielded a usable starting point for changing a B/L reference. **None is a complete new template.** These cases use real anonymized records from the direct pilot. Their staged privacy replacements provide some exact text bindings. Unlike the [eight active templates](donors.md), they have no approved map for inserting an entire new shipment.

I checked the R34 real row's evidence digest, the earlier staged record, its review digest and native fingerprint. I compiled the reviewed replacement spans against the original native pages in source order using [the staging procedure](../../scripts/migrations/rebase_r30_sources.py#L552), changing only the reviewed B/L occurrences and a separate booking where linked. Test numbers preserve the format and change the digits. Each render repeated deterministically and passed exact source, physical conservation, known private-owner coverage, reviewed private-lexeme screening and raw, centroid and box serialization checks. These are local experiments on OCR records. They do not establish comprehensive privacy clearance.

| Pilot | Pages | Final regions | Staged edits / spans | B/L occurrences changed | Other result |
|---|---:|---:|---:|---:|---|
| 02 | 1 | 105 | 18 / 18 | 1 | No deterministic R35 finding |
| 06 | 3 | 166 | 40 / 41 | 4 | Updated separate booking and its four embedded occurrences |
| 07 | 1 | 102 | 26 / 26 | 1 | Separate equipment and seal values preserved |
| 10 | 3 | 283 | 28 / 30 | 3 | Kept identical-looking seal unchanged, repeated a later one-span privacy repair |
| Total | 8 | 656 | 112 / 115 | 9 | One additional booking outside the full bill numbers |

Only 02 reproduced the earlier staged page arrays exactly on the unchanged control. No first-stage geometry receipt was identical. Historical and current replays must retain separate provenance. On 10 the released evidence additionally pins an [independent privacy correction](../../scripts/migrations/stage_r30_independent_repairs.py#L153). The current unchanged first pass reproduced its input fingerprint. Applying the correction reproduced its archived output pages exactly. I repeated it after the B/L change.

**Why the bindings matter.** On 10 the old anonymized B/L and first seal have exactly the same characters under different separately reviewed owners. The three B/L changes span cover and attachments. One old value correctly remains in the explicit seal line, with the same seal in the target. Global replacement would corrupt that field. Rejecting every surviving old string would incorrectly fail this demonstration. A production run must separately check actual private residue and avoid manufacturing such collisions.

**A genuine compatibility failure remains.** All four projected label drafts canonicalize. The R35 deterministic check warns about unattached importer IDs on 06, 07 and 10. Only the first three pass the [legacy synthetic relation checker](../../src/document_ocr/synthesis/paddle_validation.py#L88). On 10 the goods-level package row has a family with no quantity. The two equipment placements each have an explicit count. Both counts and memberships survive, but the sum has no printed numeric occurrence. The checker indexes the absent package quantity and raises `KeyError`. Keep membership and count-by-row checks, compare totals only when a comparable total is actually declared, and never add up the rows to manufacture an extraction target. The test asserts the exception and records the hold.

These are incomplete projections. The rest of the shipment, outstanding ID assignments, source-to-output alignment after reflow and current-task coverage need separate review. No rows were promoted. The private `newdonors/replay.sh` runs `check.py` from repository root in restricted scratch and compares the four diagnostic output digests against `fixtures.sha256`. These four should remain separate from the eight active-template trials when reporting coverage.
