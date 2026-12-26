# Phase 2 packet audit, 25 December

[Back to the independent review](../r38-flow-v8-phase2-independent-review-2026-12-25.md) · [Local replay guide](replay.md)

**Cover design changes the shipment information that reaches later pages. The later pages themselves still carry too little text even when they receive equipment.** Both effects appear in the upgraded run. Matching cover metrics cannot isolate them.

## What the paired benchmark measures

I verified matching seeds and pre-OCR targets across all 168 pairs and exact equality of accepted OCR pages with their raw records. A and B have 273 and 309 pages, including 67 and 103 riders. The 38 legal sheets per arm explain none of that count difference. The benchmark reuses the initial proposed riders (`scratch/run_phase2_benchmark.py:188–285`). Actual output differs because `flow_v8/packets.py:99–116` imposes the new cover's aspect and style and `clerk.py:3175–3316` drops unused reservations or adds pages for spill.

* Riders appear only in B on 45 pairs and only in A on ten. Among 56 pairs with riders in both, none has equal first-rider raster dimensions. Only 17 have the same set of original equipment IDs visible on riders, counting empty sets as equal. Both arms passed the gate on 151 pairs, of which 52 differ in rider count. The separately accepted populations of 160 and 156 are no longer paired.
* Of 79 matched shipments with a single target equipment ID, the ID appears on a rider in one A and 15 B. Restricting to the 73 such pairs accepted in both leaves one versus 13. In B, median area of the largest cargo canvas as a fraction of page area is 5.59% when that ID appears later and 20.41% otherwise, counting missing canvases as zero.
* I replayed B's freight-stratified cycle from the compiled validation set. It uses 93 distinct effective covers, including two staged as riders used twice each. I reproduced each original one-ID scenario with its original seed, reservation and identity, replaced continuation geometry with one constant ample test design and omitted legal backs. This reproduced observed cover ID presence and rider presence in all 79 cases. Replacing only the cover with the next same-freight candidate moved the ID in 23 of 79, 14 onto the cover and nine off. Across three successive choices 38 of 79 changed at least once. All 316 local replays conserved the facts. This establishes a cover effect under this Clerk. Several properties of each cover change together, so it cannot identify one geometric dimension as causal.

The production defaults at Phase 2 matched A's 85% learned-cover probability, 22% legal draw, maximum one initial rider and dynamically generated ordinary extras (`scripts/build_flow_v8_stage3_dataset.py:127–217,766–778`). The earlier 1,488 used approximately equal shares of the two modes. A newer packet builder is covered in the [Phase 2b update](phase2b.md). B only replaces the cover with a compiled skeleton. Both arms still draw sparse, no-freight secondaries (`packets.py:338–363`). The production builder writes its accepted training file without the pair index and Clerk metadata retained by the benchmark (builder 693–699 versus benchmark 693–702). Packet rechecks need the generation manifest. No arm tests a matched real continuation design. The benchmark cannot exclude a secondary-layout bottleneck.

## What reaches the extractor

I ran the benchmark's local checkpoint-62 tokenizer and alignment (`run_phase2_benchmark.py:784–806,1057–1066`) on accepted A and B and the same Val-60 plus Ext-89. Page token counts use positive one-based spatial page indices. The equipment screen uses exact checksum-valid first occurrences from `scripts/r38_refine/invariance_signals.py:120–143` on synthetic cover/riders and all real pages. For real bills a later page with a verified identifier is a proxy for an equipment sheet. OCR omissions, repeated IDs and mixed page functions limit interpretation.

| Measure | A | B | Real-149 |
|---|---:|---:|---:|
| Total input tokens, median | 1,346.5 | 1,371.5 | 1,604 |
| Single-page bills, median | 1,062 | 1,118 | 1,027.5 |
| Multipage bills, median | 1,749 | 1,581 | 2,216 |
| Bills with three or more pages | 13/160 | 20/156 | 34/149 |
| One detected ID, first seen later | 1/84 | 14/81 | 18/71 |
| Two to four detected IDs, any new later | 15/37 | 24/34 | 5/27 |
| Later sheets with any ID, median tokens | 303.5 | 265 | 634 |
| Same sheets with any OCR center at 40–80% height | 16/38 | 30/63 | 44/49 |
| Later sheets with at least two IDs, median tokens | 316 | 331.5 | 764 |
| Same sheets with any OCR center at 40–80% height | 14/34 | 23/44 | 27/28 |

Restricting to sheets with two to four detected IDs gives middle hits of 2/17, 10/27 and 13/13 respectively. These small samples are diagnostic. A's legal backs contribute 41,498 of 58,713 later tokens, median 1,140 per legal back versus 239 per rider. Using the full old run gives 136/479 riders with a middle OCR center, compared with the report's subsample of 27/109. New A has 21/61 and B 39/94, correctly reported. In A only 30/61 end above 40% by OCR centers. Ten more skip the middle and resume lower. The report's single-unit delivery-agent example explains at most five of 40 middle misses. Even among 15 accepted A covers with an OCR full-schedule notice and the complete schedule on the rider, 12 riders miss the middle. Merely moving more rows risks overshooting the two-to-four-ID case without restoring the missing context.

## Confirmed fixes and remaining edge cases

* Deferred page totals and the zero-progress guard pass the earlier narrow-counter and undersized-rider reproductions. No inconsistent long counters were observed in the 582 raw pages. The screen detected that form on 108 A and 100 B pages. It also found 22 aligned short fractions near page cues, all consistent. Bare fractions alone are ambiguous with original-copy counts. `evidence_gate.py:660–680` catches a malformed long counter and an adjacent split after the ordinal but misses injected short, unspaced or split-after-OF variants. This is a gate limitation, with no demonstrated stale new output.
* The new schedule switch (`clerk.py:3194–3242`) requires at least two containers and one or two pending items. Its cover notice is another spillable note. One accepted B two-page bill carries the notice only on its final rider with both IDs. This gives a self-reference instead of a cover disclosure.
* The sampler requests rider-only descriptions, split descriptions and cross-page repeats (`direct_layout/r35_scenario_sampler.py:3050–3081,3265–3269`). The Clerk queues narrative and rows on the cover first (`clerk.py:2220–2329`) without consulting these flags. Of 11 accepted A rider-only requests, ten have an entire normalized description longer than eight characters on the cover. Nine of 14 split requests have no rider. None of 12 repeat requests shows the same target equipment ID on cover and rider.

A useful discriminating comparison would hold shipment, identity and count fixed while varying cover, disclosure decision and continuation design independently. Track per-page facts, printed pointers, exact ID placement, logical continuation, and payload tokens alongside total length. Treat physical fit as a constraint. Forcing a longer text or moving the schedule on every shipment would fail to reproduce the observed conditional differences.

Reproduction uses the private one-thread CPU probes `measure.py`, `replay.py`, `lens3.py`, `further.py` and `fixture.py` under `/tmp/dec25v8new/packets` from repository root with the training environment, local tokenizer, `PYTHONPATH=$PWD/src:$PWD`, `B` pointing to the report's `scratch/phase2_benchmark` and `S=artifacts/flow_v8/stage3_r35_1488`. Inputs are each arm's generated manifest, raw and accepted OCR, the archived final and manifest, `artifacts/flow_v8/dataset_r38_v8/val_pages.jsonl` and the report's real evaluation files. Hashes are recorded in the private logs. No model training or external service was used.
