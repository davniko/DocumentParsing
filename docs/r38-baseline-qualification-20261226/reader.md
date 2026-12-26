# The 12-bill pilot, privacy and the complete OCR evidence chain

## Scope and decision

**All 12 proposed bills passed the offline source and split checks for a confidential training-label review of the final edited OCR.** This conclusion applies to the specific 12-row registration with SHA-256 prefix `f253145ea400` nested in the revised 53 and 200. It assumes the intended endpoint, spend, retention and data scope are separately authorized for confidential OCR. The membership files themselves grant neither transmission nor training permission. My checks were entirely local. They made no network calls, accessed no keys and changed no training rows.

The unit to read is the final frozen real training observation with its ordered regions, boxes and occurrence breaks. Send only the necessary text and positions with opaque local indices under the authorized scope. Keep original PDFs, raw scans, private edit histories, historical targets, warehouse IDs and protected comparisons local. The reviewed OCR retains business contact information. It should still be treated as confidential.

The material change from the earlier audit is that **all four documents with changed text in the 200 have later, verifiable correction records**. One is in the pilot. Reading only the intermediate evidence misses the second round of privacy edits.

## What the flags mean

The 12 bills span 12 shipment groups and 10 visual isolation groups. All 20 primary observations have train membership, complete primary sequences, direct R34 history and no annotation holds, shipment boundary hits, recorded content collision signals or source concerns. I rebuilt the hard linkage and the subsequent family and layout layers, and checked the pinned current Val 60 and Ext 89 locally for intersections of document ID, source document ID or joined OCR digest. No selected row intersected those evaluation keys. This is a known-form study. Layout resemblance to a protected source remains relevant to claims of form novelty.

The direct boundary column below records form neighbors. The earlier-stage flags indicate exposure of an isolation group. Neither is proof of shipment overlap. The original source itself is outside the 24-case benchmark in all 12 cases. Pilot 3 had an earlier failed reader attempt. Pilots 8 and 9 share an isolation group with a benchmark source. Keep all these flags. The older `scripts/r38_v2/field_review.py` gate declined such cases for its own diagnostic. The new job labels training data. It cannot count those cases as fresh blind controls.

| Pilot index | Lane | Direct form boundary | Extra review | Ordered observations | Exact fragments | Moved regions |
|---:|---|---|---|---|---:|---:|
| 0 | Known form | Held | — | O O | 21 | 0 |
| 1 | Development | — | Carrier contacts | O | 17 | 0 |
| 2 | Known form | Validation | Geographic address | P | 17 | 3 |
| 3 | Development | — | Earlier failed read | P | 23 | 2 |
| 4 | Development | — | Geographic address | O | 15 | 0 |
| 5 | Development | — | Public agent contacts | P O O | 39 | 6 |
| 6 | Known form | — | Commodity code | P | 24 | 5 |
| 7 | Known form | — | Cargo and HS fragments | P P | 25 | 12 |
| 8 | Known form | Protected | Benchmark group, proposal | O P | 33 | 3 |
| 9 | Known form | Protected | Benchmark group, repeated party correction | C P P | 29 | 16 |
| 10 | Development | — | Carrier office email | O | 19 | 0 |
| 11 | Known form | — | Proposal, agent and phone grouping | O O | 31 | 0 |

O means exactly the same ordered box and text tuples as the intermediate proof. P means a permutation of the exact same tuples. C means a later reviewed correction. There were 10 O, 9 P and one C occurrences. Moved regions changed **sequence index**. Their matched coordinates and text remained identical.

The distinction comes directly from `scripts/r38_supervision/splits.py` lines 62–85, 145–160 and 185–258 and `scripts/r38_refine/membership.py` lines 1–8, 63–125 and 184–308. Hard groups include the original linkage components and hard historical overlap edges. A larger isolation group additionally incorporates historical relationships, families and visual conventions. Only the former controls the shipment-boundary veto. The diagnostic flags have separate uses, including the eligibility test at `scripts/r38_v2/field_review.py` lines 82–92.

## Which observation is correct?

Across the pilot I verified 215 historical plan edits, 321 intermediate proof operations and 293 physical replacement fragments. These count different units. One edit may touch several occurrences, and a block may wrap or combine edits. All 293 fragments have a unique exact same-occurrence box/text match. Across all regions **1,755 of 1,756** match uniquely by that key. **47 changed index**, including eight physical replacement fragments. Never apply evidence using the old index alone.

**The remaining region is pilot 9, first page, zero-based index 14.** The original name was printed twice. Intermediate OCR changed index 23 to a pseudonym while leaving index 14 unchanged. Both final positions carry the same pseudonym. The right edge of region 14 expanded from 514 to about 552.60. All other sides stayed fixed. The historical consignee and notify names agree with the corrected form. The final row's `evidence` points to a later reviewed correction with `previousRecords`, `previousEvidence` and `privacyReplay`. I verified the exact previous-record bytes, unique document match and predecessor fingerprint. Replaying the reviewed source interval and checking block contents and conservation reproduces the final page sequence. Blindly reverting this edit to satisfy the older proof would reintroduce original text.

For the other three changed sources, I ran the same checks to see whether this was an isolated exception. Across all four there were seven changed regions. Three cases have the same direct replay format. One has an additional `privacyReplay` wrapper under a source amendment. Its prior aggregate and manifest were preserved in the amendment history. I verified the review document hashes, exact source spans, replacement text, origin fingerprints, text conservation and final ordered page records. In the nested case ten additional unowned lines retained their text and index with coordinate-only differences of at most one floating point step, maximum absolute change about 1.14 × 10⁻¹³. This is recorded separately. All four replayed page arrays match the final rows exactly.

In the 200 bank, 5,048 of 5,050 original physical fragments still match directly. The two missing fragments were superseded by verified later edits on one donor. The other five corrections affected text outside the original replacement set. A fresh reader must walk the complete chain and bind to the last reviewed observation. This closes the physical lineage question. It does not certify every historical label or arbitrary new template fillings. See `scripts/migrations/stage_r30_independent_repairs.py` lines 118–174 and 234–264 and `scripts/migrations/amend_r30_source_targets.py` lines 28–91.

## Privacy and label readback

All 12 historical privacy plans were marked reviewed with no holds. The existing private-lexeme and reviewed-owner residue checks passed on all 12. None of the original plan strings with at least five alphanumeric characters survived after uppercase alphanumeric normalization. Neither test establishes that unplanned text is anonymous. A separate exact-token screen found three original email occurrences in carrier or issuer contact blocks in 1 and 10. The local parts were generic office or information aliases. Other examples included registration information, geographic addresses, issuing or agency office contacts, classifiable HS and commodity strings, an IMO number and OCR-fused fragments. These results justify retaining confidential handling even after the recorded edits. The screen does not detect every possible sensitive span.

Pilot 8 and 11 still have proposal status in the early proof store. The later R34 evidence on both passes through **two** hash-linked reviewed changes before reaching those proposals. For 8 the final description is supported by two nonadjacent lines on the second sheet, indices 17 and 19, after alphanumeric normalization. For 11 the final consignee and notify phone lists each separate two numbers previously represented as one. Their concatenated normalized digits equal the old field and each component is observed separately in the final text. Keep the two bills in scope for the confidential pilot. Verify their actual party, contact and disclosure assignments on final OCR during target review.

Across the 12, comparing all indexed leaves of the intermediate targets with frozen R34 gives 583 earlier leaves and 624 final leaves. There are 43 additions, two removals and 18 changes at retained paths. Five changes survive uppercase alphanumeric normalization. The five involve two route names in 5, the goods description in 8 and two phone entries in 11. These counts compare two historical records, before the new schema refresh. Counting leaves does not score semantic correctness. In particular, normalization can suppress meaningful punctuation changes. A full direct target still needs its own positive and negative evidence readback under the current policy.

## Private replay instructions

Run the private scripts in a non-optimized training Python environment from the project root, with the repository root, `src`, `scripts` and synthesis dependencies importable. Set `D` to the earlier private `r38-donor-refresh-20261226` checkpoint containing `root/pilot12.jsonl`. Set `Q` to the private reader directory in this qualification. Use restrictive local permissions. Never publish the per-source maps.

1. Run `python "$Q/review.py" > "$Q/receipts.private"` to verify the three register pins, history, split, review, membership and frozen R34/Val/Ext files. This records occurrence-specific index maps, content digests and manual screening triggers. The older proof alone intentionally fails conservation on pilot 9. The next check is required to close it.
2. Run `python "$Q/replays.py" > "$Q/replays.private"` to verify the pinned review chain on all 12 and every changed bank observation. The changed cases must pass exact replay checks against their true predecessor. It records additions, removals and altered historical target leaves separately.
3. Run `python "$Q/count.py"` to reproduce the pilot table and moved-index counts. The two receipt files were regenerated and compared byte-for-byte. The manual interpretation of flagged contexts remains a separate observation.

This audit certifies no new training row. It supports proceeding with private annotation of the specific final observations and preserves unresolved semantic questions for review.
