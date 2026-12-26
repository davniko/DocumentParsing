# Flow V8 packet audit, 25 December

[Back to the trained V8 review](../r38-flow-v8-trained-system-review-2026-12-25.md). Replay paths use the [local audit archive](replay.md).

**What works.** The 1,488 accepted bills have 2,306 matching OCR and manifest pages, with consistent dimensions within every packet. F denotes cover, R denotes either rider and L denotes terms. Of 479 rider pages, 472 have a pre-alignment bill number available. Its exact normalized string appears within one OCR region on 462 riders, including 439 where the cover also matches. On 260 the prior page shows a continuation pointer. These are witnesses of shared material. No row-level transfer accuracy follows from them.

**What differs.** Comparing accepted output to annotation-eligible R38 development and known-form bills with all selected occurrences primary gives the following. Historical F/R/L are staging labels and may include ambiguous sheets. There is substantial selection bias, so these frequencies diagnose support and warrant investigation rather than setting sampling quotas.

| Measure | V8 accepted | Historical |
|---|---:|---:|
| Any rider | 477/1,488 | 1,078/1,747 |
| Two or more riders | 2/1,488 | 205/1,747 |
| Any terms | 339/1,488 | 387/1,747 |
| Terms followed by a rider | 0 | 40 |
| New equipment first detected later, one detected ID | 1/727 | 194/1,012 |
| Same, 2–4 detected IDs | 16/330 | 129/364 |
| Same, 5+ detected IDs | 176/283 | 110/154 |

The final sequences are F 786, FR 361, FL 225, FRL 114 and FRR 2. Both FRR were already present in the 1,638 successfully rendered packets of 1,650 requested. Of the 1,606 visited, 118 failed downstream screening. The remaining 32 were outside the completed quota. The narrow distribution predates screening.

The last three rows use the same checksum-valid first-occurrence OCR scanner on F/R from `scripts/r38_refine/invariance_signals.py:120–143` and the sealed reference witnesses. Detection depends on OCR survival and can mistake a repeated number missed earlier for a new one. The one-ID difference persists separately for development 27/231, known form 167/781, cited sheet roles with bill-field evidence for every R 81/581, and the stricter sequence-supported population 10/155. The latter is heavily selected. Of the 479 synthetic riders only 196 have any exact normalized original target equipment ID within one region. Of the other 283, 209 have a party name, party identifier, full goods description or delivery-agent heading witness using joined OCR. Many riders serve other material. Their existence alone says little about equipment continuation.

**How the discrepancy arises.** `scripts/build_flow_v8_stage3_dataset.py:127–216` uses shipment size, a preferred page count and explicit disclosure requests to reserve at most one rider. Its ordinary/hybrid choice is 65/35. An independent 22% legal draw always goes last. `src/document_ocr/synthesis/flow_v8/clerk.py:2367–2445` fills the cover first, appends spill and rider-specific requests, drops unused reservations and may add up to four ordinary riders. Of 659 reservations 260 were dropped. 79 bills added 80 riders, including 15 LM-mode and 64 compositional-mode bills. Positive `overflow_facts` also occurs on 882 bills without any rider, so it cannot identify physical spill alone. This mechanism seldom puts even a single fitting equipment row exclusively on a schedule. An explicit choice of summary versus detailed itemization before physical fit is a meaningful experimental intervention.

**Training support.** In `packets.py:325–352,399–530` secondary topology draws share cover style for riders, carrier context downstream and page aspect. Each secondary gets a sparse, no-freight prompt. Terms always request borderless. The prompt lacks the actual cover tree, columns, and queue. Replayed request seeds and checked every compiled prefix against `grammar.encode_record_to_tokens` on all 3,299 pages. Counts below are reconstructed requests for retained sheets versus distinct matching rows among the 3,130 train pages. They do not measure exposure after weighting, attempts rejected or observed subtype correctness.

| Requested role and style | Retained | Train rows | Isolation groups | Train rows with V2 role |
|---|---:|---:|---:|---:|
| Ordinary, full | 255 | 11 | 5 | 4 |
| Ordinary, horizontal | 75 | 83 | 31 | 29 |
| Ordinary, borderless | 16 | 22 | 5 | 1 |
| Hybrid, full | 96 | 33 | 4 | 7 |
| Hybrid, horizontal | 34 | 36 | 8 | 2 |
| Hybrid, borderless | 3 | 1 | 1 | 0 |
| Terms, borderless | 339 | 116 | 57 | 72 |

Current compiled broad roles differ from staging on 353 pages, including 241 L assigned hybrid. `schema.py:552–557` allows proposal roles when issued evidence is missing. Among 1,257 primary-only multipage references, 961 compile on all pages, 725 also agree with broad staging, 58 compile with original sequence support and 23 with both sequence support and V2 roles. Five of those 23 include a rider. Earlier independent deconstruction gave 981, 741, 61 and 23 respectively. The 145 compiled F-to-R edges with role evidence on both ends reduce to eight requiring cover style and a fully observed positive cargo track (3–7 used, all use masks and starts), one requiring these on both ends. No blanket eligibility or complete packet approval is implied.

**Two confirmed mechanisms.** The whole-line synchronizer in `clerk.py:2447–2498` misses wrapped counters. Seven distinct final covers have clean two-line OCR counters matching the reservation total but contradicting emitted length. Four say two instead of one, two say two instead of three, one says one instead of two. Five also match in flat reading order. Grouping used centers within 4.5% page width and a 5% downward window, deduplicating by bill. Left offsets differ by at most 3% of counter width. Original generated rasters were unavailable for these seven. A CPU fixture with validation reproduces stale text in the vector output on dropping a rider with a 5%-wide counter. A 15%-wide control updates correctly.

Separately, a too-short rider canvas or standalone schedule panel leaves all 120 test words pending, yet the sheet is retained and a subsequent rider consumes the entire queue. Conservation passes. Without extra capacity it fails. See `clerk.py:879–921,2263–2292,2395–2417` and the last-attempt return in `packets.py:333–352`. This is a reproducible edge, with unknown prevalence. Distinguish genuine repeated references from progress on the pending payload. Finalize counters as semantic fields after pagination, then re-fit and verify each. Reject or resample unused riders before sealing the packet.

**Reproduction.** Run private probes `final.py`, `support.py`, `counters.py` and `fixture.py` from repository root in the training environment with `PYTHONPATH=$PWD/src:$PWD`, `D=/tmp/dec25v8/packets`, `V=artifacts/flow_v8`, `S=$V/stage3_r35_1488` exported. They read the hashed generated manifest and final training JSONL, `dataset_r38_v8` splits and the R38 membership, invariance membership, audit-12823 and ml-release-12823-v2 inventories. Joins verify original page address, logical position, owner and packet proposal digest. No training, GPU, external services or release changes. Signs of transfer risk remain observational.
