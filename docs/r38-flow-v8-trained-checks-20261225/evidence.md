# V8 Stage 3 noncargo evidence audit, 25 December 2026

[Back to the trained V8 review](../r38-flow-v8-trained-system-review-2026-12-25.md). Replay paths use the [local audit archive](replay.md).

**The largest confirmed defect is a disconnected service-mode field. The strongest measured party gap is how explicitly the document tells the reader who owns each identifier.** These are separate problems. Nothing here estimates their downstream F1 cost.

## Source and replay

The files in `artifacts/kie-training/flow-v8-stage3-prescale-gate-1488-fg0/dataset-report.json` match their hashes, with 1,488 synthetic train, 60 real validation and 89 real extension records. No train length exclusions or source truncations were reported. I joined the train rows to the 1,638 entries in `artifacts/flow_v8/stage3_r35_1488/generated_manifest.jsonl` by document ID. SHA-256 for the train JSONL starts with `69660758aa68`, manifest `ccca3fb70e78`.

Following `scripts/build_flow_v8_stage3_dataset.py` lines 127–158, 203–274 and 634–703, all 1,488 accepted seeds reproduced the pre-OCR R35 targets exactly. Their enumerated fact counts matched the manifest. All saved Paddle regions reserialized to the saved joined text. Post-OCR alignment followed by the actual R35 canonicalizer reproduced every saved training target. Both final content checks passed every record. This localizes the issues below upstream of loading and excludes a transformation mismatch on this set. I used the actual stored OCR. I did not redraw the layouts or repeat OCR. Current source may postdate the saved run.

* Compared with simply canonicalizing original targets, 579 documents changed. Accepted field events were 14,824 exact, 811 aligned and 17 unaligned, including 13 party addresses, two party names and two marks. Of the 811 alignments, 654 were party fields. Just 76 aligned fields across all groups changed the uppercased alphanumeric sequence. Such changes can correctly reflect OCR. The published build totals 15,940 exact and 894 aligned include events accumulated before downstream rejection.
* `src/document_ocr/synthesis/direct_layout/post_ocr_align.py` lines 467–567 and 591–636 align selected text, and permit each token to occur anywhere on a fallback path. `scripts/run_pillar1_validation_batch.py` lines 1469–1588 check many global substrings and a narrow shipper/consignee swap pattern. `src/document_ocr/synthesis/flow_v8/clerk.py` lines 332–454, 2499–2526 count selected facts and credit a matching path or global occurrence. None establishes every requested semantic attribute or the completeness of nulls.

## Concrete noncargo losses

* **Service mode.** `direct_layout/r35_scenario_sampler.py` lines 2618–2675 and 2713 put the object at the root. The V8 clerk line 1068 reads it under transport, absent from all 1,638 manifests. Therefore the placement at lines 1365–1369 is bypassed. The formatter returns empty for null (`direct_layout/html_realizer.py` lines 2356–2406, compare its correct root read at 3240). The accepted file still supervises 1,041 objects, 695 load modes and 670 handover pairs, totaling 2,035 leaves. See `docs/kie-real-baseline-label-policy-2026-10-05.md` lines 1129–1153 for explicit shipment evidence and exclusions.
* Searching OCR regions for the appropriate acronym or expanded wording found 179/695 load positives. Every hit had a fragment of the generic FCL multiple-bills clause (`flow_v8/renderer.py` line 273), leaving **0/695 outside it** versus **29/33 and 40/41** on the two real sets. With the target handover aliases and a slash, dash or TO between them, the result was **0/670** vs **28/31 and 37/43**. Allowing a space yields one synthetic match only across OCR regions. Coincidental words in conditions of carriage cannot supply shipment-level evidence.
* **Originals.** The clerk formats the count at 1079–1082 and assigns it only if the cover has `num_originals` at 1388–1389. An existing slot can spill at 2192–2204. A missing slot has no alternative. Of 1,185 positives, 308 have neither the normalized standard caption nor a separate OCR region matching the expected count's word, digit, combined or sequence formats. Even allowing any standalone expected word or number anywhere on the bill, 111 lack both. This is a risk screen. OCR merges, corruption and missing layouts prevent attributing each case specifically to an absent box. The explicit witness policy is at lines 1108–1127 of the same policy.
* **Title and freight.** All 11 MASTER targets lack MASTER anywhere in OCR. The title selector at clerk lines 215–252 gives them ordinary B/L titles. A referenced master number describes another bill and does not establish a master title. All 182 negotiable examples have normalized TO ORDER or TO THE ORDER somewhere. For 61 third-party or payable-elsewhere targets the clerk at 1085–1095 uppercases the internal enum directly. 23 still have the literal underscored phrase in joined OCR regions. Of these 61, 29 have freight-grid metadata. The row builder at 614–640 gives every non-collect amount to prepaid. This warrants a payment semantics review. The stored metadata cannot establish which amounts rendered or whether each case contradicts its payment arrangement.

## Party value coverage and ownership

Every one of 3,456 party ID values appears alphanumerically in at least one OCR region. All 318 same-as targets have corresponding normalized language. Of 409 multi-ID parties, 39 repeat a value under distinct types, none duplicate a normalized type/value pair. In 215 bills an ID is shared across roles. A global value match cannot resolve ownership.

| OCR region containing the normalized value, any occurrence | V8 training | Real 60 | Real 89 |
|---|---:|---:|---:|
| Target role name before value | 2,531/3,456 | 5/142 | 6/202 |
| Include common aliases such as exporter, importer, CNEE and SHPR | 2,600/3,456 | 71/142 | 92/202 |
| Literal role, value unique among document party targets | 2,087/2,876 | 5/106 | 6/158 |
| Notify subset, allowing NOTIFY or NOTIFICATION | 441/569 | 0/24 | 0/32 |

The literal test uses SHIPPER, CONSIGNEE, NOTIFY PARTY, DELIVERY AGENT or FORWARDING AGENT. Matching strips punctuation and ignores case. It measures localized words. Correct resolution of ownership requires a separate check. Vocabulary, geography and segmentation matter. With aliases, many real shipper and consignee labels do have an owner cue.

Replay explains the difference. Of 1,463 identifiers planned for cargo only, 1,428 have that exact owner prefix in the same OCR region, versus 39/904 planned in a party block. Corresponding results were 991/1,016 planned in both and 73/73 planned for riders. At `r35_scenario_sampler.py` lines 3137–3154 the bank or bare-to-order cases intend to teach indirect importer-to-notify assignment. The V8 clerk at 999–1053 and 1541–1549 passes a literal role prefix instead. Of 110 cargo-only notify ID targets in those cases, 107 have NOTIFY PARTY before the value and only eight show IMPORTER, possibly together. The design simplifies the exact decision it aimed to teach.

The sampler at lines 2947–2955 also generates non-target banking distractors. 91/92 have a visible SWIFT or BIC cue and value in one region, none in party ID targets. These are deliberately excluded. Financing-bank identifiers can be targets under lines 1541–1559. The difference requires review of individual entities and their scope.

## Gate challenge

I modified independent in-memory copies of final targets on the first 100 distinct eligible training documents per test, or all if fewer. The R35 canonicalizer verified each changed target. I reran both final content checks with original pages and OCR. Removing service mode, replacing it with door to free-out, changing a positive originals count to four, omitting explicit shipper identifiers, and retagging a shipper identifier OTHER each passed 100/100. Moving the sole explicitly prefixed notify ID to an existing consignee with no IDs passed 89/89. A control moving an explicit shipper ID to the consignee failed the leaf check 100/100. Moves exclude unified social credit codes. These tests measure sensitivity. The prevalence of such corruption in existing records is unknown. They isolate which errors the current checks allow.

## Reproduction and implications

Run `replay.py`, `negative.py`, `evidence.py` and `sensitivity.py` from the repository root with the documentparsing-train Python, root and src on PYTHONPATH and the documentparsing-synth site-packages available for dependencies. The probes import adjacent `common.py` and emit aggregate JSON in this folder. Use a single CPU thread and disable GPU visibility. The comparison sets are diagnostic, unsuitable for selecting a final training checkpoint after tuning against their counts.

Preserve intended facts and separately record what was printed, what survived OCR, and which owner, qualifier, heading and page support each answer. Require the service declaration and originals witness to survive, or replan the packet or apply an explicit omission policy. Retain the realistic combination of direct labels and indirect ownership. Test owner swaps, role deletions, wrong counts, empty boxes and legal-only service wording before rebuilding. No downstream performance claim follows from these checks alone.
