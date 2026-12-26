# Does Gate 0 verify which field a value belongs to?

## Findings on unmodified bills

I reproduced the 160 accepted targets from their generator manifests and saved Paddle regions. I also reproduced all 16 published adversarial rates exactly. There are still two confirmed labeling errors and one sheet-count inconsistency in the untouched sample. This is a lower bound from a targeted review. The later stress tests measure detection sensitivities, **not the prevalence of bad labels**.

All ordinals below are zero-based in `artifacts/flow_v8/v8_3_clerk_v5_screen184/flow_v8_r35_train.jsonl`. Manifest ordinals refer to `generated_manifest.jsonl` in the same folder.

* **Unsupported carrier codes.** Of 44 targets with `transport.carrierCode`, 42 have SCAC text somewhere in normalized OCR. The other two, rows 47 and 140, manifest 55 and 159, have a bare four-letter value on its own above the B/L number. I inspected both original cover PNGs. Neither prints a SCAC heading in this box. The missing caption already exists at rendering time. [Labeling reference §17.4](../../BILL_OF_LADING_LABELING_REFERENCE_V2.md#174-document-type-carrier-identity--sealing-party) requires an explicit SCAC heading. The code at `clerk.py` lines 3363–3370 assigns a bare value when a dedicated slot exists. Its fallback prints the heading inline. `evidence_gate.py` lines 1397–1425 accept a standalone token without requiring a caption. In row 140 the same letters also begin the B/L. The separate bare token defeats the prefix guard. A four-letter match and a plausible source slot are insufficient under the stated labeling policy.
* **A stale rider count.** Fourteen accepted covers show the explicit attached-sheets rider count. Thirteen agree with the final page inventory. In row 159, manifest 183, cover region 62 claims two riders. There is one rider on page 2. Pages 1 and 3 contain legal clauses. The clerk reports two planned riders, four final pages, two legal pages and no missing facts. `clerk.py` line 3408 writes the initial number. Lines 6259–6305 retain only the used riders, and the gate at `evidence_gate.py` lines 1757 onward checks numbered page counters. The cover claim was left unchanged. This is an inconsistent printed cue, separate from a wrong extractor target.
* **Positive evidence.** The 29 bills with a booking embedded in the B/L text each have a separate occurrence outside the longer number. Eight bills with identical B/L and booking values all have at least two OCR occurrences. In all 52 bills whose issue and board dates coincide, the normalized date surface occurs at least twice. All 61 distinct date pairs follow board-before-issue order. Occurrence counts alone cannot certify which field each occurrence fills.

## How I tested the claimed protection

The published helper `bench_gate0_v32_16mut.py` tests the relational function on accepted rows, skips originals that already fail, and counts any failure reported by that function as a catch. Its 160/160 retention is a useful reproducibility check. The same test helped select the sample, so retention does not estimate precision on unseen bills. Mutation 3 excludes equal and substring-related numbers. Mutation 4 deliberately restricts negatives with the very booking regex used to reject them. Both narrow tests reproduce, including 46/46 disjoint swaps and 28/28 uncued negatives caught.

For the additional tests I changed **one decision at a time** in a copy of the pre-alignment manifest target or saved OCR. I kept everything else fixed. Region deletions renumber surviving regions without changing coordinates. Text substitutions keep boxes fixed. These are OCR sensitivity controls, with no inference about how often Paddle makes those mistakes. I replayed the per-record path of `scripts/build_flow_v8_stage3_dataset.py` lines 795–854, including Paddle validation and serialization, alignment with original segment metadata, N/M checks, verbatim audit, relational evidence, canonicalization and the final leaf audit. All unchanged records reproduced their exact canonical targets and joined text. I verified that each altered target remained different after canonicalization and that each OCR-only edit preserved the target. Cross-document identity and evaluation exclusion were outside this per-record test. The tests reuse bills and are correlated.

### Bookings and competing references

The complete panel comprises 74 B/L-only, 46 distinct non-overlapping pairs, 29 substring pairs, 8 identical pairs, 2 booking-only and 1 with neither. The last three categories are excluded from the disjoint and nested swap tests.

| Controlled error | Incorrect records accepted / attempted |
|---|---:|
| Put the B/L into absent booking, no recognized cue | 0 / 28 |
| Same error, recognized booking heading exists | 45 / 45 |
| Same error, only a legal sentence supplies the cue | 1 / 1 |
| Swap disjoint B/L and booking | 0 / 46 |
| Swap nested B/L and booking | 29 / 29 |
| Replace actual distinct booking by its B/L, disjoint or nested | 75 / 75 |
| Delete one standalone booking region, disjoint | 0 / 33 |
| Delete one standalone booking region, nested | 15 / 15 |
| Reassign a printed tariff code to booking, B/L or master B/L | 8 / 8 per field |

For the deletion test the booking had to occupy exactly one standalone normalized region. In all 15 nested cases removing complete B/L strings leaves zero matching booking values after deletion. In row 0, the booking and B/L captions are cover regions 4 and 5, and values are regions 6 and 8. Deleting region 6 leaves the shorter string inside the longer identifiers. The gate passes it. Row 1 has a blank Booking field and a distinctly populated B/L field. Row 119 has no booking on the cover. Page 2 region 36 is a tariff clause that happens to say booking. The page classifier at lines 305–314 misses this reverse, and the global cue matches ordinary prose. Row 6 has the service-contract heading in region 12 and a tariff value in region 13. The tariff tests used one full cover region matching the printed tariff code format with a booking cue elsewhere. The eight offsets are 6, 8, 9, 25, 38, 54, 140 and 148.

`evidence_gate.py` lines 1299–1395 check document-wide substrings and a cue anywhere. The swap check runs only on distinct non-containing numbers. It looks for the other role's number in a slot. A different reference is usually neither one. The final leaf audit at `scripts/run_pillar1_validation_batch.py` lines 1469–1511 also uses normalized global presence.

There is also a **false rejection**. On the 36 populated bookings with one isolated recognized caption and no other recognized booking line, changing only that caption to `BKG No.` kept 36/36. Changing it to `File No.` correctly rejected 36/36. Changing it to `B/N` also rejected 36/36, even though [the project's booking policy](../kie-real-baseline-label-policy-2026-10-05.md#1-bookingnumber-verbatim-string-optional) explicitly allows that dedicated heading. The regex at lines 534–538 excludes it. This is a controlled test of supported vocabulary, with no claim that these forms appeared in the original 160.

### Dates and party ownership

| Controlled error | Incorrect records accepted / attempted |
|---|---:|
| Swap the two distinct dates | 61 / 61 |
| Assign the board date to issue as well | 61 / 61 |
| Copy issue into a previously absent board date | 35 / 35 |
| Put an actual invoice distractor date in the board field | 35 / 35 |
| Delete the line containing BOARD and the date, distinct dates | 0 / 24 |
| Same deletion, equal dates | 28 / 28 |
| Exchange first notify and consignee names | 41 / 43 |
| Exchange first notify and consignee identifier lists | 1 / 16 |
| Exchange first notify and delivery agent names | 57 / 57 |
| Exchange forwarding and delivery agent names | 9 / 9 |
| Exchange shipper and consignee phone lists | 16 / 16 |
| Change the sole SCAC caption to FILE and leave the code | 31 / 31 |

The invoice probe required the exact printed day/month/year string from the distractor and a date distinct from both true dates. The on-board deletion required one cover line containing both BOARD and its formatted date. The distinct-date deletions failed the leaf audit. The equal-date controls all passed. In row 9, cover regions 12 and 15 supply invoice information, region 111 is an unfilled board heading and regions 117 and 120 supply the issue date. [Date policy](../kie-real-baseline-label-policy-2026-10-05.md#date-normalization-source-evidence-otherwise-dd-mm-2026-10-10) requires identifying the role first. Chronology alone cannot reject an earlier invoice date.

The party tests require two populated, differing fields. The two rejected consignee/notify name swaps were identifier-owner findings. At lines 1515–1618 the explicit name/address swap checks center on shipper and consignee. The identifier checks at lines 1638–1755 are much stronger on the tested lists. Leaf checks on phones look for the last seven digits anywhere. In row 10, cover regions 19 and 30 carry distinct phones in the shipper and consignee areas. Assigning each to the other party passes.

## What to change and how to verify it

Keep individual OCR occurrences with page, coordinates, label context and ownership. Link a reference to its own heading and populated span. Allow identical values in two roles only where the document supports both. Check competing file, permit, tariff and invoice roles, inline forms, repeated rider references and intervening columns. Derive dates from the associated cue and allow legitimate equal dates. Apply owner checks to each populated party and contact, preserving explicit shared contacts and same-as links. For SCAC, ensure the slot actually prints its caption or add the inline caption and recheck the rendered OCR. Keep the rest of a valid bill where the target can be accurately corrected. Finalize attachment counts from the used rider list.

Retain the original suite and add the disjoint, overlapping, equal, missing, distractor, alternate-heading and role-specific tests above as separate denominators. Review new clean rejections independently. Record misses on raw generated rows as well as accepted rows. Validate actual correction rates on unseen forms with independent role annotations. These checks do not predict extraction F1.

## Reproduction

The private `r38-v83-review-20261226/reader` directory contains `base.py` for the reported suite, `panel.py` for source indexing, `test_new.py` for the first 789 checks including the 160 originals, `test_other.py` for another 191 edits, `review.py` and `present.py` for direct source checks and `counts.py` for the tables. The accepted file hash begins `4a0554ba7e05`, the manifest `3405a024112f`, the published helper `09f7f07a8153`, the tested clerk `19bc7829d0db` and the gate `3bd0f2db7034`. The two new test files reproduced byte-identical result logs (hash prefixes `cb95641d5607` and `ee3ab21c873c`) on a second run taking 16.03 and 4.79 seconds. The highest single-process resident memory recorded by GNU time on this replay was about 95 MiB, excluding aggregated worker memory. The runs used existing local OCR, four CPU workers for the new checks, no remote inference, no GPU, no training and no production edits.
