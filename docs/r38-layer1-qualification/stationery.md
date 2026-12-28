# Layer 1c qualification · What is actually printed on the blank

28 December 2026. **Keep the current bank as a control. It cannot express a common source convention in the current production path.** A real form can have three different purposes in three boxes that share one broad routing or reference role. A generated form usually gets one heading for the role, possibly shortened when it does not fit. The topology can place the correct three boxes and still give the writer three indistinguishable destinations. More accurate wall placement and different profile selection cannot supply the missing distinction.

The [aggregate measurements](stationery.json) include the control arms, scope counts and sensitivity checks. No words from real forms, source identifiers, customers, field values or reusable caption strings are included. This is a new CPU audit of saved outputs and original observations. It changes no model or generation behavior.

## Which populations are compared?

* Real data comprise the 1,564 training and 94 validation fronts in [Stage C](../r38-stage-c/data.md). I joined the first-reader regions and original native OCR by physical address via the [evidence builder](../../scripts/build_flow_v8_stationery_evidence.py) and checked the file, proposal, group, native-record, raster and page bindings. Regions are linked by region ID. Static line IDs must be disjoint from mixed, entered and unresolved line IDs. These data describe visible portions of issued forms. They cannot reconstruct every blank compartment.
* The 300 integrated A/B outputs come from both saved campaigns in [the replay](../r38-ab-20261227/replay.md). The [C comparison](../r38-flow-stage-c-2026-12-27.md) reuses the 255 Mode A prompts. Use first attempts for which the packet passed the Clerk conservation check. There are 190 release covers, 551 count-and-depth covers across seeds 41–43, and 593 owner-state covers across those same seeds. Each experimental arm has 765 original requests. I use the **blank** vector page of those bundles, grouped by the region IDs of the final cover. They include shipment-aware decisions taken while assembling that blank. These are conditional defect measurements. They cannot estimate unconditional yield. The 551 covers share requests and editions across runs.
* All synthetic covers have a measured print receipt and the recorded profile ID matches the archived edition. The [edition assignment method](../r38-ab-20261227/family.md) was developed on training observations. Mode A and C do not share an identical input population with the validation bills. Treat the results as localization of remaining differences. They do not prove any effect on extractor accuracy.

## Repeated boxes have lost their individual purposes

For each generic role, count a cover when at least two such boxes have usable static words. Require an alphabetic character, no unresolved lines in the region and recognition confidence of at least .95 for every static line. On the synthetic side read the complete corresponding vector text. Normalize case, strip punctuation and whitespace and compare the entire alphanumeric content of the region. Each numerator counts covers with at least one pair of identical headings in that role. The denominator counts covers where the comparison is possible.

| Population | Repeated routing | Repeated references | Repeated miscellaneous static boxes |
|---|---:|---:|---:|
| Real training | 0 / 135 | 1 / 250 | 4 / 320 |
| Real validation | 0 / 18 | 0 / 35 | 1 / 34 |
| A/B integrated | 24 / 32 | 32 / 41 | 0 / 33 |
| C release | 15 / 20 | 20 / 24 | 0 / 20 |
| C count and depth | 49 / 61 | 77 / 92 | 0 / 95 |
| C owner state | 40 / 52 | 98 / 109 | 0 / 91 |

OCR can change one character in otherwise identical headings. At .90 or higher Python SequenceMatcher similarity with autojunk disabled, training rises to 0/135 routes and 6/250 references. Depth rises to 51/61 and 79/92. Dropping confidence and unresolved checks, any generic repetition yields identical text on 5/600 eligible training covers and 1/52 validation covers. Requiring role agreement, no explicit role objection and a V2 role grant as well as clean lines yields 1/49 and 0/9. The corroborated subset is small. This sensitivity check matters because the broad roles are reader proposals and many are disputed.

The [heading selection code](../../src/document_ocr/synthesis/flow_v8/clerk.py#L1925) tracks used captions. With a matching stationery caption it records the string and returns it. The later synonym-search path does not run. The [profile](../../src/document_ocr/synthesis/flow_v8/stationery.py#L360) actually permits a region override. **None of 500 revised profiles has any such override**. The [bank specification](../../src/document_ocr/synthesis/flow_v8/stationery_bank.py#L138) constrains the generic reference slot to reference language. Real first readings in that role include materially different purposes.

For each depth occurrence I reconstructed the document-compatible profile and [full versus compact decision](../../src/document_ocr/synthesis/flow_v8/clerk.py#L5235) using width below 118 pt, height below 24 pt or explicit beside placement. On all 49 repeated routing covers and 74 of the 77 repeated reference covers I found a pair whose identical printed content directly matched the same selected caption after normalization. Across the 116 depth covers with any generic duplicate, 99 still contain a duplicate pair with no difference between the blank and filled strings on either occurrence. The separate [notice allocator](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4912) avoids that particular problem on generic static panels. The synthetic panels showed no exact duplicate in this category. This says little about whether those panels are being used for the right purpose.

## How much finer supervision already exists?

I used a small **diagnostic** dictionary of leading semantic cues observed in the training population. For example, a prompt about onward inland carriage, one about a terminal and one about a transshipment port indicate three distinguishable functions. This test asks whether the printed prompt carries that signal. It is not a production labeler. I used the first static line of each eligible region and normalized alphanumerics without leading numbering. The six routing categories distinguish origin, onward inland carriage, routing instructions, transshipment, pier or terminal, and delivery status. The reference diagnostic adds reference owner, form and document number, rider count, exchange, commodity classification and several administrative purposes. Unrecognized phrases abstain. A line with multiple cues receives only the leading one. No entered values go into these decisions.

| Training diagnostic | Routing | Reference |
|---|---:|---:|
| Clean static fields | 857 | 1,029 |
| Recognized cue | 772 | 868 |
| Isolation groups represented | 79 | 115 |
| Also has corroborated broad role | 485 | 226 |
| Same cue on a role-granted, exact native PDF sequence in the same region | 280 | 24 |
| Two or more recognized occurrences on one form | 112 | 209 |
| At least two different functions among those forms | 112 | 207 |
| At least three different functions | 40 | 83 |

The PDF check reuses the local [native print observations](../r38-ab-20261227/paper.md). It corroborates physical text, subject to availability and matching. It provides no independent human judgment of the cue taxonomy. For the reference category, 118 training headings concern rider count, 119 a form number, 111 exchange and 72 commodity classification. None of those cue categories appeared in the 396 recognized depth reference headings. Another 78 exchange cues occur in miscellaneous static panels. That overlap is a reason to keep the printed function separate from the proposed generic role. Do not assign arbitrary commercial facts to those fields or promote these counts as certified ownership.

On depth covers the same leading cues distinguished two functions on **1/50** routing and **1/92** reference forms with multiple recognized occurrences. To test missing short forms I added the corresponding abbreviations present in the synthetic bank to the same diagnostic. The result was 1/60 and 1/92 compared with 113/117 and 207/209 in training. In the bank all 500 interpretable full/compact reference pairs have the same function. The same holds for all 477 interpretable routing pairs. Twenty-three compact routing captions could not be classified. The other entry point for variation is [shipment-driven override](../../src/document_ocr/synthesis/flow_v8/clerk.py#L3490). It does not provide a plan for the unused cells.

### Can surrounding layout help distinguish these purposes?

I tested the original cue dictionary without the additional short forms, using geometry alone as predictor. For each eligible occurrence retrieve the five nearest recognized occurrences of the same broad role from five distinct training shipment groups. Exclude the query shipment, isolation component and visual cluster. Validation cluster IDs are all the unavailable sentinel, so only shipment and isolation are informative exclusions there. There is no isolation overlap with validation. The position control uses squared distance between corresponding normalized corners. The context version adds the mean squared difference in the existing [46-role layout representation](../../src/document_ocr/synthesis/flow_v8/stationery_style.py), after dividing squared corner distance by four. This gives one per-coordinate mean to each block. Predict the modal cue, resolving ties by the closest supporting neighbor. No names, caption words or entered values are query features. Upstream role proposals themselves were recovered from issued forms and can contain semantic information.

| Comparison | Routing | Reference |
|---|---:|---:|
| Training with same shipment excluded, context | 739 / 772 | 835 / 868 |
| Training with shipment, visual and isolation exclusions, context | 684 / 772 | 689 / 868 |
| Same, averaging within each isolation group first | 76.6% | 81.5% |
| Validation, constant training majority class | 11 / 46 | 21 / 73 |
| Validation, box alone | 27 / 46 | 32 / 73 |
| Validation, box with context | 31 / 46 | 67 / 73 |
| Validation, unanimous five neighbors only | 16 / 19 | 23 / 23 |
| Validation, true function present anywhere among five | 35 / 46 | 70 / 73 |
| Validation, all recognized fields correct on multi-occurrence forms | 9 / 15 | 10 / 15 |

The validation rows cover 13 and 21 isolation groups. The test only scores recognizable static cues. The unknown population and reader errors remain outside the experiment. An exploratory one-to-one assignment maximized supporting neighbor votes across occurrences on the same form. I counted it only if every selected edge had at least one vote. Among 13 feasible validation routing groups this improved full agreement from 9 to 11. All 15 reference groups were feasible, with 10 correct both ways. Among 107 feasible training routing groups under the stronger exclusions the count rose from 56 to 64. On 204 corresponding reference groups it rose from 101 to 139. These are useful diagnostics on selected cases. A universal uniqueness constraint would break legitimate repeats. Unanimity alone was wrong on three of 19 routing cases.

On generated depth geometry the same neighboring-form predictor proposed at least two distinct functions on 36/50 routing and 74/92 reference groups. The current text realizes just 1/50 and 1/92. These candidate functions have no observed generated ground truth. They demonstrate that the layouts offer a useful conditioning signal even before changing the topology model.

## Other stationery and print effects

I repeated the [nine-role indicator test](../../scripts/build_flow_v8_stationery_evidence.py) on both local partitions and the actual vector first lines. Use master, house or ordinary bills and sea waybills, at least four eligible singleton roles, the same confidence and length requirements, and no opposing role claim. This reproduces the 953 training covers and 5,265 observations. For any one heading, indicate whether all cased letters are uppercase. A cover mixes case conventions if some but not all eligible headings are uppercase.

| Scope | Train | Validation | A/B | C release | C depth |
|---|---:|---:|---:|---:|---:|
| Mixed uppercase treatment across available roles | 273/953 | 5/42 | 17/282 | 10/178 | 25/520 |
| Mixed treatment on the complete three-party subset | 153/485 | 3/32 | 1/282 | 1/178 | 1/520 |
| Parentheses on only part of the three-party subset | 75/485 | 11/32 | 188/282 | 122/178 | 356/520 |

The complete trio is shipper, consignee and primary notify. The party test here uses all three positions in addition to the four-role minimum. As a sensitivity check, the first available ordinary heading with exact native PDF sequence support and observed bounds for all three gives 94/216 mixed-case pages. It drops to **17.1%** after first averaging within each of 61 visual clusters. Twelve clusters have at least one such page. Among the 500 authored editions, two full trios and zero short trios exhibit this pattern. Depth has one mixed-case trio among all 551 blank forms or 0.44% after averaging within the 226 different editions used. The native PDF check corroborates line content and location, without establishing case-perfect OCR. Repeated real families change the size of the discrepancy, but the bank itself supplies very little of this convention. The parentheses result varies more by sample, and I would avoid targeting its exact training proportion.

For a separate optimistic replay I let each source page select its best of all 500 editions on the available roles, ignoring instrument, tier and prior assignments. The [indicator code](../../src/document_ocr/synthesis/flow_v8/stationery_style.py#L26) compares uppercase treatment, trailing colon, numbering, parentheses, star, three word-count thresholds, a number abbreviation and a clause cue. Full headings reproduce the entire observed ten-bit style vector on all available roles on 151/953 train and 8/42 validation pages. Allowing either short or full, any word prefix, stripped numbering and generic compatibility rewrites raises this to 251/953 and 23/42. Individually, 4,014/5,265 training and 247/273 validation observations have some match. This compares a specific offer set to OCR lines. Wrapping, punctuation and recognition differences can change the code. This tests the bank and selection limits. No absolute upper bound on realism follows.

### What changes the font?

For the [measured edition protocol](../../src/document_ocr/synthesis/flow_v8/printed_type.py) I used the full declared cover-role set including pre-carriage and both single vessel components. The 551 real training pages have at least five role-confirmed, caption-only, exact-PDF observations with four measured sides. The 551 depth blanks are an unrelated sample of coincidentally the same size. Matching all ordinary heading sizes within 2% of their own page median gave 295/551 real and 259/551 depth. The corresponding mean fractions of headings individually meeting that test are 90.7% and 89.2%. Global heading consistency alone misses the mechanism.

* The median routing em is within 2% of its page median on 539/550 training pages, 165/190 release and 496/551 depth. The 10th, 50th and 90th percentiles of em divided by routing cell height are .212, .233, .285 for training and .159, .252, .340 for depth. Observed real cells are a selected subset.
* Of 8,487 depth ordinary caption receipts, 39 report no printed heading. Among printed captions, 930 differ by more than 2% from the edition size. **884 of 930** exactly equal the [existing fit calculation](../../src/document_ocr/synthesis/flow_v8/clerk.py#L5311) to two decimals, using .34 of the height above the entry or .56 beside it, bounded by the edition size and the 4.6 pt minimum. Of 7,164 printed above-entry headings, 3,949 use a smaller top inset than the edition asks for by over .01 pt. The offsets describe slots. Optical gaps require direct measurement. The print target is often being changed by the available space.
* The implementation can fit many usable headings. A global font shrink would make other captions smaller too. The useful intervention is to evaluate the physical size of the heading and intended writing area when choosing the edition and allocating the cell. Keep a valid compact treatment for each purpose and report any consequent loss of payload capacity.

## Decision and next experiment

Prioritize **the purpose of each printed occurrence** before another font or Flow-only pass. Retain the geometry model and use the same fixed layouts and issuer assignments as controls. Compile a private table of occurrence ID, coarse region, proposed function, static evidence source, neighboring grouping, expected entry type, observed empty or filled state and uncertainty. Use the supported static cues to prioritize adjudication. Give highest priority to examples where a clean printed function conflicts with the broad role and to repeated forms distinguishing three purposes. Review original image or PDF and another reading before treating uncertain ownership as a label. Keep reusable text authorization separate.

Test a form-level function plan against the current single-role lookup. Allow repeated purposes, explicit unknowns and non-entry panels. Require an actual compatible field before entry. Use the current region override seam to test purpose-specific, independently authored long and short heading pairs before redesigning the renderer. The existing override is a single string, so preserving compact alternatives in production requires a per-occurrence pair or an equivalent resolved plan. Keep legitimate numbering, conditional language and document-type checks. Compare at fixed request and paper, including failures, on withheld forms. Measure distinct function recovery and assignment, duplicate *unused* headings, full prompt printing, party heading style relationships, entry capacity and after-OCR evidence. Avoid treating lower duplicate counts alone as a win.

These results justify an experiment with a richer description of the blank form. They do not certify new labels, prove which function belongs on an unseen synthetic layout or show a gain in KIE. The source join, per-region receipt checks and probes are retained privately under `~/.local/share/documentparsing/checkpoints/r38-layer1-qualification/stationery`. The two readers are `features.py` and `export.py`. The comparisons are `compare.py`, `functions.py`, `refine.py`, `transfer.py`, `grouped.py`, `styles.py`, `paired.py`, `weight.py` and `printing.py`. The aggregate exporter is `release.py`. Keep the intermediate artifacts private.
