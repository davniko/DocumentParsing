# The upstream role, erasure and vessel claims in the V8 redesign proof

[Back to the independent V8 review](../r38-flow-v8-independent-cross-check-2026-12-24.md) · 24 December 2026 · Local methods and aggregate results

Read-only evidence check on 24 December 2026. **The reported agreement is reproducible and is measured on the selected survivors of a process that usually copies the proposal when it passes. It cannot certify the proposals that process rejected.** The proposed partition geometry may still be useful with explicit masks and independent evidence. These tests do not establish training performance.

## The join and the denominators

The external `scratch/probe_proposals_fidelity_and_trees.py` lines 298–311, 331–352 compare the release's original page index with the proposal's logical page index. They deduplicate source plus logical index before testing the proposals, conflating different bills in one source. Use `native_ref.sha256,page_index` or `source_sha256,source_page_index`, verify the proposal digest, then join by original region ID. The same issue is in `_audit_multipage_and_overlays.py` lines 52–60. That script also uses raw proposals for the geometry test, without the V2 overrides described in the summary.

| Measure | Scratch key | Original-page key, eligible covers |
|---|---:|---:|
| Covers with proposals | 1,816 | 1,920 |
| Covers with any V2 target | 1,553 | 1,649 |
| Proposed slots | 54,780 | 57,419 |
| Exact matches / granted roles | 26,737 / 26,799 | 28,596 / 28,602 |
| Exactly equal / granted boxes | 26,247 / 26,532 | 28,110 / 28,327 |
| Mean IoU | .99649 | .99900 |
| Mean absolute coordinate difference | .000539 | .0000115 |
| Same slot has both box and role | 25,226 | 26,953 |

Ten cover records cross-bind another source page, seven of a different staged function. They account for 56 of 62 role differences and 13.989 of 14.302 summed mean absolute coordinate errors. In the 3,613-page multi-page probe, 17 page identities differ. The cover probe's family measure at line 399 counts two missing family lookups as equal. Preserving unmapped names instead gives 26,740 matches, down from 26,761. Improving the source key makes the conditional agreement stronger, and does nothing to correct its selection dependence.

The regional proof in `scripts/r38_refine/layout_targets.py` lines 94–119 checks the first reading, then typically returns its value only for a matched semantic claim or supported anchor. Thus almost exact identity is expected. On the other 28,817 proposed cover slots without a current granted role, the second cell reading matches 23,617, explicitly opposes 3,518 and leaves 1,682 without a decisive comparison. Only 20,853 match both components. The second reader sees the original boxes and initial OCR owners but is blind to original labels (`scripts/r38_refine/adjudicate.py` lines 92–124). Disagreement indicates uncertainty. It cannot measure the error rate. The reference signal itself is correlated.

## The 23,035 erasures

This is exactly `proof.erased` on accepted local scope in `scripts/r38_refine/local_release.py` lines 148–166. It covers **19,001 cover cells, 3,455 rider cells and 579 legal cells**. It is an intermediate count of exclusions. Physical validity varies within those cases. V2 later retains 1,090 of their complete boxes and 442 of their roles. Counting explicit cell reasons first, then table blocks, then non-requested physical reasons in the first physical proof mentioning each region, leaves 15,413 cell, 409 further table, 5,778 further physical and 1,435 other exclusions. This ordering describes how the counts were partitioned.

* First physical records include 17,310 requested exclusions and 1,802 regions with alignment changes. There are 1,368 half-pixel **edges**. More than one reason or edge can apply. A requested exclusion can originate upstream of the alignment check.
* Cell reasons include 6,012 not confirmed primary, 4,201 unconfirmed type, 3,084 dependent role and 2,433 compound. Comparing the proposed labels with original reviews gives 2,633 explicit role conflicts, 2,859 kind conflicts, 1,103 adverse semantic instance calls (compound, fragment or artifact), and 1,714 adverse attribute basis calls (compound, fragment or extra). Their union is 6,974/23,035. The remainder is not a presumed pass.

## Vessel canonicalization

The cited `docs/r38-flow-v7-refinement-design-and-evidence-2026-12-24.md` lines 94–127 describe 209 selected comparisons and a separate 64-label example within one drawing family. All 21 digit-free cases came from one shipment group. Neither a digit rule nor inferring a combined printed request whenever a dedicated voyage box is absent follows from those data.

Using eligible original covers, retain merged proposals with one static OCR line, no mixed or unresolved lines in that region, both semantic readings attributing the heading as fixed to this region and no separate voyage role. Compare normalized letters only. **174 slots from 48 groups have just the vessel-name heading** and no other recognized static line with the voyage abbreviation. Of these, 94 carry the combined label and 80 vessel only, with 77 versus 48 among 125 V2-granted labels. Another 81 slots in 44 groups explicitly name both, with the same absence of a separate role. All 81 carry the combined label, including 48 V2 grants. This conservative OCR check cannot prove the absence of a printed cue. Store transport compartment, printed requests, observed separate voyage compartment and actual entries independently. Preserve an unknown for unresolved request or separation.

## What the proof's 1,449 saved trees actually contain

I matched all 1,449 ordered signatures of saved role, kind and box rounded to five decimals against the original compiler's inputs. Each signature had one reconstruction. I then measured support against the *actual* source page and original region ID. The compiler joins 175 pages without V2 fields. At actual source addresses that rises to 176 because a rider was joined as a cover. The release grants individual attributes. No row grants a complete inventory.

| Source-bound evidence | Train | Validation |
|---|---:|---:|
| Trees | 1,371 | 78 |
| No corresponding V2 field row | 167 | 9 |
| Leaves | 40,808 | 2,466 |
| Role granted | 21,672 | 1,183 |
| Kind granted | 21,570 | 1,164 |
| Four coordinates granted | 21,353 | 1,197 |
| Role, kind and four coordinates together | 19,885 | 1,083 |
| Chrome granted | 15,679 | 795 |
| Trees with role, kind and complete coordinates on every included leaf | 2 | 1 |
| Form style without grant | 696 | 42 |
| Freight conditioning without grant | 680 | 34 |

Among the 19,136 training leaves lacking a role grant, the cell reread explicitly conflicts with the original role for 2,373 leaves across 1,077 trees. Extending to the four adverse checks above finds 5,416 leaves across 1,274 trees. A raw proposal can still be correct in a disputed slot. Absence of a grant is uncertainty. Neither number is the true error rate.

The compiler at `scratch/probe_proposals_fidelity_and_trees.py` lines 375–415 and 467–505 drops provenance. Its all-or-none box policy changes 77 of 2,599 individually granted coordinates on incompletely granted train boxes and 4 of 98 in validation, even after rounding. It turns 176 missing training roles and 19 missing validation roles into `other_static_box`. Of 215 train trees conditioned as semi-ruled horizontal, only 18 have that style granted. Of 37 in validation, 14 have it granted.

In `scratch/probe_v8_subtree_and_spine.py` lines 237–275 and 638–654, the kind token describes a tree operation. Box and chrome losses use all leaves, including 19,455 train boxes without all four coordinates accepted and 25,129 chrome labels lacking a grant. Lines 791–811 assign semantic kind from a short role map defined in `probe_factorized_guillotine_v8.py` lines 111–125, with default `route_box`. Excluding freight charges due to the later override at lines 829–842, that conversion reproduces only **14,574/22,138** source-granted role/kind combinations across both splits. For example, 943 granted bill-number reference boxes and 579 shipped-on-board execution boxes become route boxes. This is a deterministic representation mismatch, separate from model behavior.

Keep the exact source identity, region mapping, per-coordinate and per-attribute provenance and uncertainty through tree compilation. Evaluate topology on its own, plus masked comparisons under the original reference labels and a withheld independent review of the uncertain stratum, before interpreting a generation score as semantic fidelity.

## Reproduction

Run `check.py` then `vessel.py` from the repository root with the documentparsing-synth interpreter, repository root and `src` on PYTHONPATH, and environment variable `B` pointing to the brain directory containing the redesign report and its `scratch` directory. The scripts use the 12823 V2 release summary pinned in `common.py` and aggregate into `check.json` and `vessel.json`. They do not execute external probe code.
