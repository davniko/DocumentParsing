# Stage C · Tracking required fields through placement and printing

**The largest measured gain is at the first attempt on sparse forms with a requested freight grid.** A second draw lets the depth baseline catch up on many requests. The added signal also increases repeated page numbers, and more of the extra successes depend on emergency pages. With the strictest print checks, the difference between systems is small.

This is a follow-up to the [43-arm placement study](placement.md), kept separate in [its own results](placement-owners.json). No production gate, renderer, Clerk, dataset or prior changed in this comparison. The [owner-state experiment](../../scripts/flow_v8_count_trial.py) adds a learned projection of eight indicators to the model that already knows total count, remaining count and open tree depth. Each indicator says whether a required named field has yet to appear in the prefix. The model tracks shipper, consignee, notify, B/L reference, cargo area, loading port, discharge port and, for grid requests only, freight charges. An unidentified compartment cannot turn one of these indicators off. Repeated page numbers are outside that eight-field objective.

## Protocol

* The two arms use Stage C training seeds 41, 42 and 43, step 1,200 and the same three-block legal prose limit. I verified exact equality of panel, request ID, style, density, grid, requested count, attempt, sampling seed and support between all 2,958 pairs of raw attempts. The owner model supplied 909, 916 and 898 valid trees of 986 per seed. I placed all of them. A rejected request stays in the denominator.
* The prior study's [frozen geometry and packet protocol](placement.md#what-was-measured) applies unchanged. The solver saw identical keyed noise, the same release Flow, frozen secondary layouts, existing Stage B physical prior, actual synthetic shipments, identical issuer edition and a maximum of two raw attempts. The 255 archived packet controls again matched exactly. No condition match, print quality or downstream score informed ordinary selection.
* Each seed covers the same 255 replay requests. For uncertainty I used 10,000 paired resamples of the 255 request identities with replacement, including all three seeds for each resampled identity, with NumPy default_rng seed 20261227. Intervals below are the 2.5th and 97.5th percentiles in percentage points. For a subgroup the resampling is within its request identities. These are descriptive intervals conditional on the fitted models and draws. They omit uncertainty over retraining and reuse of the development panel.
* Physical acceptance includes requested freight state. Conservation adds full print and fact-ledger validation and no carrier contradictions. Joint success additionally requires the requested density. Planned success also requires no emergency rider. These are separate from the [topology-only measurements](topology.md), where physical placement is not tested.

## Paired results

| Outcome / 765 | Depth, one draw | Owners, one draw | Depth, two draws | Owners, two draws |
|---|---:|---:|---:|---:|
| Valid topology available | 665 | 711 | 744 | 759 |
| Physically accepted | 551 | 593 | 694 | 712 |
| Conserved | 549 | 590 | 692 | 708 |
| Joint | 549 | **588** | 692 | **705** |
| Joint without soft warnings | 472 | 507 | 634 | 656 |
| Joint with planned pages alone | 393 | 402 | 494 | 494 |

First-draw joint results increased from 174, 187 and 188 to 186, 202 and 200. This is +5.10 points [0.78, 9.41], with 152 paired gains and 113 losses. Two-draw joint results went from 225, 234 and 233 to 230, 237 and 238. The difference is +1.70 points [−1.18, 4.58], with 61 gains and 48 losses. Exactly 75 planned-only results were gained and 75 lost. The additional 13 joint results in aggregate are accounted for by the outcomes using overflow, from 198 to 211.

| Replay subgroup | Denominator | Depth → owners first joint | Depth → owners two-draw joint |
|---|---:|---:|---:|
| Sparse, freight grid | 87 | 43 → 63 | 70 → 77 |
| All freight grids | 393 | 257 → 291 | 340 → 359 |
| No freight grid | 372 | 292 → 297 | 352 → 346 |
| Sparse | 153 | 83 → 114 | 128 → 141 |
| Medium | 459 | 361 → 371 | 435 → 429 |
| Dense | 153 | 105 → 103 | 129 → 135 |
| No matching training-front condition | 24 | 17 → 17 | 22 → 20 |

The sparse-grid requests are 29 distinct prompts. The first joint difference is +22.99 points [6.90, 39.08], falling to +8.05 points [−4.60, 19.54] at two draws. On the first attempt, 26 sparse-grid cases went from invalid topology to joint and 10 went the other way. Eight went from a physical rejection to joint and four went the other way. Across all prompts, of the 61 two-draw gains, 21 recovered a previously invalid topology and 40 recovered a physical rejection. There were also 37 previous joint cases now lost to physical rejection, six to invalid topology, two to downstream checks and three to density mismatches. Every new hard pass still needs a print check. For instance `fv8_990001_00146` in seed 43 attempt two failed on space beside the rider heading.

On the two layout-only panels, two-draw physical acceptance with density improved from 373 to 402 of 432 stress prompts and 229 to 252 of 282 validation-front prompts. The latter use privileged true counts. The 16-feature geometry distances on the replay winners changed from 0.563, 0.464 and 0.418 to 0.455, 0.417 and 0.503. The third seed is worse on that conditional measure. Novel anonymous trees among physical winners totaled 647 of 694 for depth and 667 of 712 for owners. This is summed by seed and can count the same tree more than once.

## What repeated fields actually print

The owner model sometimes produces multiple page-number compartments. After two draws, 31 depth and 56 owner winners had two or more such compartments. In the 1,564 real training fronts there were 1,074 with no named page-number field, 489 with one and one with two. The 94 validation fronts had 80 with none and 14 with one. Those are structural labels. Unidentified cells complicate the reference, so the high repetition rate warrants investigation before considering a universal cap.

I read each layout with repeated slots through the [deferred page-number writer](../../src/document_ocr/synthesis/flow_v8/clerk.py#L6764). It prints the final page count separately for every allocated page-number slot with enough room. For each such region ID I subtracted the blank lines from the filled lines as multisets, then checked that the added text was exactly PAGE 1 OF N, 1 OF N or 1/N using the actual final packet length. **All observed added counts were correct.** Two or more slots actually displayed the count on 22 versus 44 first draws and 28 versus 48 two-draw winners. All these repeated counters occurred in joint successes. The defect risk concerns the frequency of this arrangement.

The following sensitivity checks remove the specified candidates before repeating the standard soft-warning selection on the same budget. They do not change production. The ownership check uses the [same covered roles and actual blank and filled instructions](placement.md#do-recovered-boxes-carry-usable-captions) as the prior study. Pointer exclusion applies only to the same three exact standalone attachment references. Referring to another page and repeating a page count can be legitimate.

| Candidate requirements | First joint, depth → owners | Two-draw joint, depth → owners |
|---|---:|---:|
| Ordinary selection | 549 → 588 | 692 → 705 |
| Require prompt and assigned entry | 542 → 580 | 689 → 703 |
| Also exclude pointer-only entries | 502 → 525 | 665 → 670 |
| Exclude repeated printed counters alone | 527 → 544 | 680 → 687 |
| Exclude repeats and require owned prompt and entry | 520 → 537 | 677 → 684 |
| Exclude repeats, require ownership and exclude those pointers | 482 → 485 | 650 → 648 |

The owner-state input measurably improves first-draw structural reliability and control, particularly for sparse grid requests. There is weaker evidence for a better two-draw product. A repeated counter may be a valid convention but it occurs much more often than this structural reference suggests. The additional density wins do not establish greater direct coverage of each shipment on the planned sheets. This experiment measured no OCR or KIE improvement.

## Reproduction

Use the [same command](placement.md#reproduction-and-boundaries) with a new output directory and the three files `$OUT/topology/c/owners-{41,42,43}-1200-legal.jsonl`. Leave both Flow checkpoints pinned to release. Private captures under `r38-stage-c/placement/owners` include all hard verdicts, paired print alternatives and the per-attempt utility audit. The public JSON records source hashes and selected outcomes for both arms. `paired` contains per-budget marginal counts and paired transitions. `warm` means joint without any soft warnings. `no_tail` excludes winners with five or more generic static boxes. `owned` and `entered` are the two utility checks described above. `page_number` holds the independent repeated-counter probe. The 24-step paired solver measured 22.0, 23.8 and 22.1 s per arm on a shared device, excluding process startup, waiting and the separate CPU print pass. Peak GPU tensor memory was 1,614 MiB. Peak host RSS in the placement worker was 1,420,484 KiB. These are resource observations only.
