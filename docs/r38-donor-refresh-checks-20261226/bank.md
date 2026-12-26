# Which donor bank, and what is ready to review?

[Main findings](../r38-where-synthesis-differs-and-donor-refresh-2026-12-26.md) · [Evidence and replay](replay.md)

[Original pool reconstruction](../r38-realism-and-r34v2-checks-20261226/pool.md) · [Native template audit](donors.md) · [Evidence and DeepSeek workflow](reader.md) · [Current label rules](policy.md)

## Two versions of the same experiment design

The earlier 200-source draw was constructed against shipment and protected-source boundaries. I retained it and made a second draw that also protects the current layout model validation groups. I recommend qualifying the **second** for the proposed comparison. The first is the population for the detailed donor, policy, reader and earlier feasibility studies in this report. Neither registration grants permission to use a bill for training. Nothing was added to a train split.

| Measurement | Original bank | Recommended bank | Original direct subset | Recommended direct subset |
|---|---:|---:|---:|---:|
| Original bills, unique shipment components | 200 | 200 | 53 | 53 |
| Development / known form | 54 / 146 | 45 / 155 | 12 / 41 | 9 / 44 |
| Exact active native catalog hit / needs new template | 141 / 59 | **143 / 57** | 35 / 18 | **37 / 16** |
| OCR occurrences | 394 | 394 | 103 | 103 |
| Primary observations | 391 | 392 | 102 | 103 |
| Primary covers / riders / legal | 200 / 143 / 48 | 200 / 145 / 47 | 53 / 39 / 10 | 53 / 40 / 10 |
| Historical labeled equipment | 441 | 442 | 109 | 108 |
| Sources whose isolation group occurs in published V8 layout validation pages | 15 | **0** | 5 | **0** |
| Earlier reader or benchmark flag | 154 | 154 | 39 | 40 |
| Covers with V2 positioned shipper, consignee and cargo jointly | 38 | 37 | 7 | 6 |
| Historical intermediate and final page arrays identical by bill | 85 | 85 | 20 | 22 |
| Same per-page box/text multiset by bill | 196 | 196 | 52 | 52 |
| Exact transferred physical replacement fragments | 5,046/5,048 | 5,048/5,050 | 1,337/1,337 | 1,333/1,333 |

**Why the second draw?** The generator's training/evaluation split is distinct from the KIE split. Using the compiler's page-key function, I found 11 original-bank covers directly among published V8.1 validation covers. Their full isolation groups touch 15 donors. V8.1 training includes 154 bank covers spanning 77 visual clusters. These clusters can include related carriers and forms. The 35 other covers are absent from this compiled partition. The original source draw did not accidentally include 15 KIE test bills. Excluding the layout validation groups is an additional design choice so that future paired generator diagnostics can still use those groups.

I took the union of isolation IDs from the V8, V8.1 and V8.2 published validation pages. Of the prior shipment-deduplicated available registry, 344 candidates remain after this exclusion. The addresses derive from the first 16 hex characters of SHA-256 of `original-hash:physical-index` in `compiler.py`. The exclusion itself uses the full isolation ID across all page types. Final release should also verify the pre-compilation split assignments, including any groups with no surviving pages, and upstream artifacts and parentage. The alternative preserves 185 of 200 and 48 of 53, and preserves every joint page × equipment bin. Three of the new direct candidates are newly introduced to the bank. The other two were already reserves.

The new bank contains 57 layout isolation groups, the direct subset 17. This is a known-form experiment with shipment isolation. A fully unfamiliar-form study would need a separate design. The old development lane on its own contains only 105 shipment components before these additional filters. The recommendations deliberately preserve sparse shipment cells before trying to match lane counts. One development slot for three-page, 5–9-unit bills has no same-lane substitute even in the larger available set. The simple hash-ranked substitution changes the lane balance more than that one forced substitution. Track lane and family concentration separately, and avoid optimizing either to observed KIE errors.

## The direct real quota

I reconstructed the direct branch from the first six 12,000-draw sampler epochs in the earlier [mixture replay](../r38-realism-and-r34v2-checks-20261226/mix.md). There are 2,562 direct occurrences. For the 53 slots I multiplied each observed joint fraction by 53, took integer floors, and awarded remaining slots by fractional remainder, then sorted bin key. Source ordering is deterministic from the original SHA-256 and a fixed salt. The alternate draw gives priority to retaining eligible existing members before applying this ordering.

| Historical pages | 0 units | 1 | 2–4 | 5–9 | 10+ | Total |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 2 | 12 | 3 | 0 | 0 | 17 |
| 2 | 1 | 14 | 6 | 2 | 0 | 23 |
| 3 | 0 | 6 | 3 | 2 | 1 | 12 |
| 4 | 0 | 1 | 0 | 0 | 0 | 1 |
| Total | 3 | 33 | 12 | 4 | 1 | 53 |

Both draws meet these quotas. The four-page singleton has no second candidate inside either 200. If a candidate cannot be released, take a logged, pre-ranked eligible reserve from the same bin. If the bank must change, replace the parent everywhere before materialization, repeat the lineage checks and publish a new registry digest. Never change which facts an example discloses just to keep the count. Recheck all bins after annotation and tokenization.

## Cross-checks repeated on the recommended draw

I repeated the original physical observations and page-packet checks on all 200. All 392 primary OCR arrays exactly match the original-source comparison, with two additional sequence-only occurrences. All primary pages have earlier structural answers and every later primary has a pair answer. None of those grants automatically approves text reuse or transfer. Of the **143** catalog hits, source bytes match for 13,955/13,955 slots and all 11,951 supplied spans reproduce the pinned source. There are 2,854 slots with no initial span. Inventory their actual overlay and ownership chains. Replay new fills on each parent even if the historical loader succeeds. The more expensive render comparison in [donors](donors.md) applies to the original 141.

I traced the new direct 53 to the archived intermediate proof. Of the 103 occurrences, 60 have exact ordered box/text entries, 42 reorder the same entries and one has changed text. All 1,333 recorded replacement fragments are uniquely locatable. The remaining regions have 7,312/7,313 unique tuple matches. In contrast, none of the 103 original native OCR arrays is identical to its anonymized final array. Exact occurrences matter for evidence. The preserved proof permits efficient remapping without wholesale re-OCR or mixing a source image with an edited target.

Across the new 200, there are 232 exact ordered page comparisons, 158 pure permutations and four changed occurrences on four different bills. With empty overlays, 198 intermediate proofs and 194 final rows conserve text and owners. There are **two separate overlay cases** outside the 53. One stored overlay passes on both. For the other, the three groups reconstructed from its physical proof pass but its catalog overlay fails the geometry owner inventory on both. Reconcile grouped owners against the reviewed observation explicitly before using that template. Keep the four changed bills under delta review, including the sole changed direct example. Neither proof reconstruction nor receipt existence clears privacy.

The new catalog's 143 parents account for 3,491 old native fills. A repeat of the [shape compatibility test](donors.md) finds 1,208 C shipments compatible on page and equipment count, 903 after matching party shape, and **64** on the full declared shape including seals and exact service values. With a five-use cap, the first two maxima are 712 and 594. The former bank gave 1,214, 910 and 64 without a cap. Five is a sensitivity setting. Matching a historical page count does not prove space or textual feasibility. The 64 are a count of compatible current cases using historical patterns, **not** a ceiling on the number of new fills one may generate.

## Qualification packet

I prepared a private **dry 12-bill panel**, nested in the replacement 53. Its 20 pages span ten isolation groups, eight active templates and four requiring new compilation. The selection includes the changed direct bill, both privacy proposals, seven bills with a reordered page, six single-page bills, two with at least three pages, seven multi-unit, one zero-unit, three same-as, four bookings, six delivery contacts and two inherited handling positives. These categories overlap. The pilot deliberately includes six single-page bills to exercise the workflow. I required every observed diagnostic stratum to be represented and both privacy proposals and all changed bills in the direct set. A binary assignment maximizes the number of distinct layout groups, then favors early hash ranks. There is no repeated artwork in the new direct subset. Exercise that path on the two repeated occurrences in the wider bank.

For the revised 53, the offline mechanical projection gives 4 bills with errors, 38 warning-only and 11 without findings. The 12 cover 1, 9 and 2 respectively. The projection neither discovers missing answers nor adjudicates conflicting readings. The earlier reader and benchmark flags affect 40 of the 53. Check provenance and eligibility for the proposed new training-label purpose separately from permission to count a case as a blind benchmark. Freeze the complete scope before any provider dispatch. The panel tests operations. Selection prevents estimating population accuracy from it.

## Receipt index

Private dry manifests under the checkpoint's `root` directory carry the following SHA-256 identities. The earlier 147 reserves apply only to the initial proposal. For a revised bank the reserve set is the exact 200 minus its own 53.

| File | SHA-256 |
|---|---|
| `anchor53.jsonl` | `4083b0488109403a7927cc2f96ed9b4f3bd5ec796a3973f9741b7e0822657118` |
| `fenced200.jsonl` | `176996473225b74320d7a9346ea7b6744154410c1cd74ab409b23227b3de6795` |
| `fenced53.jsonl` | `91ca7cd4e455ecd39780649f52d7c1f846c27aba92dcd5be8fd89d694b4b5921` |
| `pilot12.jsonl` | `f253145ea400a805fab2fe3deea5cd78b1e8c321fd797b5db28e00d1c78d0b2e` |

These are proposed memberships and review topics. No source was relabeled, released, sent externally or used to train a new model.
