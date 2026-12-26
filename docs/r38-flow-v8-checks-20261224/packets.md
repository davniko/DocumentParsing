# Independent packet check of the Guillotine V8 proposal

[Back to the independent V8 review](../r38-flow-v8-independent-cross-check-2026-12-24.md) · 24 December 2026 · Local methods and aggregate results

The reported 3,209/3,601 (89.1%) is reproducible as a **single-page decomposition count**. I used the exact numerical tree functions and independently rebuilt page selection, owner, role, mask, shipment-group and packet checks. Correcting the source join gives 3,345/3,748 named proposals (89.2%), or 89.0% of the 3,760 eligible primary observations. The main uncertainty is whether those pages represent the correct functions and usable links, including cells omitted from the decomposition.

## Selection and scope

The report at lines 13, 44–52 and 198–202 treats page records as complete multipage forms. In `_audit_multipage_and_overlays.py` lines 18–22 and 53–60, the index is keyed by original source page while the proposal lookup uses its logical page number within the selected bill. `probe_proposals_fidelity_and_trees.py` line 334 has the same mismatch. The source contract is explicit in `scripts/r38_supervision/native.py` lines 66–67, 234–239 and 291–294, and `projection.py` lines 89–90. Join proposal `(source_sha256, source_page_index)` to index `(sha256, page_index)`, then verify logical index, PDF identity, owner, role and proposal digest separately.

The logical and physical ordinals differ on 159 eligible pages. The flawed join affects 164 eligible rows in total. Of these, 21 have no matching index key, 126 lose first-wins collisions and 17 survive at the wrong physical address. Five of the 126 collision losses were correctly addressed rows displaced by earlier, misaddressed rows. The 147 omitted payloads include 111 F, 30 R and six L. Five of the 17 survivors belong to different bill starts than their lookup result. All 17 remained inside the same shipment and isolation groups here. There was no observed protected-lane substitution. The omission is skewed, with 84/566 development faces omitted versus 27/1,358 known-form faces.

I constrained all geometry and packet computations to development and known-form primaries from train and expansion. The proposal inventory also contains 397 local-only, 27 fixed and 11 sparse-review rows, all excluded. The 3,760 retained pages are eligible for annotation. The issued V2 field masks still govern use. See `docs/r38-flow-v7-v2-targeted-reprocessing-2026-12-24.md` lines 7, 86, 149, 179 and 183–185 for the allowed conditional task and limitations of each observation. The proposal file does not grant blanket training, inventory, clerk, packet-inheritance or text-reuse approval.

## What the counts mean

A success below means the tree decoder returns all retained indices with no stuck subtree. The exact branch compares against trimmed coordinates and omits sidebars. The overlay branch peels geometric containment candidates and retests the remainder. The role set at line 31 is never consulted inside `_peel_overlays` at lines 34–50. The audit never reconstructs the peeled entries. It opens only the V2 index and proposals, without V2 field overrides. In a separate replay replacing four-coordinate boxes wherever a V2 region ID and all four masks matched, 203 pages changed at least one box. One previously failing page passed and one pass failed, for zero net change. The replay keeps the original sidebar filter and does not project new role labels.

| First-reader class | Original successes / named | Correct physical count | Base | Peel | Combined | Matching V2 page role among combined |
|---|---:|---:|---:|---:|---:|---:|
| Cover | 1,596 / 1,892 | 2,004 | 1,661 | 37 | 1,698 | 1,087 |
| Ordinary rider | 647 / 675 | 696 | 662 | 5 | 667 | 98 |
| Hybrid rider | 809 / 868 | 876 | 803 | 14 | 817 | 132 |
| Legal terms | 157 / 166 | 172 | 162 | 1 | 163 | 87 |
| All named | 3,209 / 3,601 | 3,748 | 3,288 | 57 | 3,345 | 1,404 |

Twelve proposals have unknown role, eleven with insufficient geometry. One unnamed page decomposes, excluded consistently. Among 3,209 original successes, 1,071 have no V2 fields row, 833 have a masked role, 1,303 agree and two have a different unmasked role. After correcting the join these counts are 1,089, 850, 1,404 and two. Among the corrected successes 416 omit a sidebar, 57 rely on peeling, and 291 have at least one unknown retained candidate role before decomposition. The peeled list includes three container schedules, a cargo header, 12 signatures and nine unresolved roles. Actual ownership and renderer roundtrip remain open. On 1,302 of the 3,345 pages at least one retained coordinate moves by over 1% of its corresponding page dimension from the raw canonical proposal. This maximum per page is a different metric from mean error against the trimmed boxes.

The 3,345 successes contain 68,149 non-sidebar raw candidates before peeling. V2 supplies four observed coordinates by matching physical address and region ID for 31,002, and four coordinates plus semantic role for 29,391. Only 119 successful pages have that joint evidence for every retained candidate before peeling. This still cannot establish presence of unproposed cells. Among the 119, 86 also agree on page role and require no sidebar omission or peel. Region masks can describe allocated space with uncertain walls.

The proposed classes and the staging labels are different sources. The following counts are over original **staged** roles. Cited means packet-supported local role agreement with the proposal on that page, plus matching bill-field evidence for R, still subject to packet restrictions. V2 agreement and cited support are separate tests.

| Stage | Pages | Decompose | Also stage-compatible | Also cited | Matching V2 role | Both cited and matching V2 |
|---|---:|---:|---:|---:|---:|---:|
| F | 1,924 | 1,625 | 1,625 | 1,623 | 1,087 | 1,087 |
| R | 1,373 | 1,285 | 1,214 | 648 | 230 | 204 |
| L | 463 | 435 | 149 | 149 | 87 | 87 |

Of the 357 staging discrepancies, 243 are staged L read as hybrid and 73 are later sheets read as covers. In 53 bills multiple decomposed pages are called covers. Both labels require review in these disagreements. Of the 817 nominal hybrids, 670 come from one isolation group and 167 have the cited subtype plus bill-field match. The group is a split guard and cannot establish one unique carrier or template.

## Whole packets and usable pair observations

The 1,924 bill starts form 390 isolation groups. Requiring every primary page to decompose leaves 1,555 starts, including 1,001 with multiple primaries. Excluding packets with non-primary occurrences gives a cleaner denominator of **1,257 multipage packets** out of 1,747 primary-only starts. No selected start has verified complete-document or verified family status. Coverage below is conditional on the supplied inventory.

| Test across every primary in those 1,257 packets | Original selection | Corrected | Corrected with R | Corrected with two or more R |
|---|---:|---:|---:|---:|
| Every page decomposes | 950 | 981 | 836 | 178 |
| Decomposes and agrees with broad staging | 711 | 741 | 677 | 162 |
| Decomposes and has cited role plus bill-field match on each R | 335 | 354 | 290 | 69 |
| Decomposes and passes original packet sequence check | 58 | 61 | 28 | 7 |
| Decomposes and agrees with issued V2 roles | 63 | 64 | 41 | 4 |
| Decomposes, sequence supported and agrees with V2 roles | 22 | 23 | 5 | 0 |

The final two tests are intersections with independent evidence. I would keep usable component labels outside these intersections. `scripts/r38_refine/packet.py` lines 17–195 and 321–363 define the sequence flag. It excludes boundary-review packets including known-form, requires cited roles, shared bill fields for each R and no competing or exposure limits. Twenty-three packets in the last row comprise 18 F–L and five F–R, with just one rider-bearing packet in internal validation. None of the 1,924 bills has an approved directional record link. A compatible sheet, the use of that sheet in one shipment, and the continuation of an individual row are separate claims.

**Test of the proposed conditioning inputs.** Using decomposed pages with matching V2 role controls at both ends gives 145 cover-to-rider edges in 22 isolation groups, only three on the internal validation side, all ordinary. Requiring form style and aspect at the cover leaves 85 and at both ends 22. For an observed positive cargo track I required all seven used masks, 3–7 used positions and observed starts on every used position. Adding this requirement on the cover to cover style and aspect leaves **eight** pairs in two training groups. Six are hybrids with six cover starts, two are ordinary with three cover starts. Requiring the same information on both ends leaves **one** six-column hybrid. All eight have the direct cited-role and bill-field evidence, seven are known-form and none passes the original whole-packet sequence flag. This tests complete observed inputs, without requiring divider proof, column identities or a carrier style profile. Partial or independently recovered targets may be useful. There is no basis here for claiming that matching cover and annex column widths is already reliable.

## Split handling and replay

Applying `src/document_ocr/synthesis/flow_v7/dataset.py` lines 398–500 to the original issued pages reproduces 2,395 training and 127 internal development validation pages. I mapped the isolation groups back onto all eligible primaries and found no shipment-group overlap between those two assigned folds. Among the corrected 3,345 decompositions, 3,125 are in existing training groups, 162 in validation groups, and 58 in 45 groups absent from the V7 loader. Of the original 3,209 the counts are 2,989, 162 and 58. A rule using only “outside validation” would silently add those 58 pages to training. Explicitly assign all new groups before fitting, preserve restrictions and report known-form separately. Validation here is internal and has already been used diagnostically. The prototype in `probe_v8_subtree_and_spine.py` lines 852 and 1134–1140 uses cover trees and emits a fixed cover role. The multipage model in the design note at lines 205–210 remains a proposed experiment.

The private replay comprises `probe.py` and `report.py`. From the project root, invoke `bash run.sh <source-probe-directory> <project-training-python>` with the full path to the wrapper. The scripts verify the 12823 summary and input hashes, replay the pinned numerical routines, bind the original packet audit and owner sequence independently, then report aggregates. The intermediate feature file contains ordered numerical diagnostics and categorical roles only. No weights, labels or permissions changed.
