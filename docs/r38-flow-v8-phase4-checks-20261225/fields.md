# Field-level audit of the Phase 4 pilot

[Back to the independent review](../r38-flow-v8-phase4-independent-review-2026-12-25.md) · [Local replay guide](replay.md)

## Scope and method

This is a post hoc comparison of the saved OCR, training manifests, targets and raw generations. No training or inference was run. The population is the accepted 1,488 for each synthetic run and the 60 validation and 89 extended real documents. Training and evaluation roots and file names are in `audit.py`. I joined predictions by document ID and required both strings to decode as JSON objects. A hit is an exact trimmed, uppercased field value on positive truth as in the external evaluator. This statistic excludes missing JSON, counts an incorrect span as a miss, and is separate from the official composite. False positive counts below are predictions on a gold-absent field. These counts describe the selected samples. Shared valid cohorts can be easier and differ between comparisons.

The final validation files have the same valid membership and decoded valid predictions as Phase 4 step 124 (43 valid) and Option B step 186 (53 valid). The following counts are Phase 4 / Option B hits with the opportunity count in parentheses.

| Field | Final Val, 39 paired | Val step 186 both, 42 paired | Final Ext, 57 paired |
|---|---:|---:|---:|
| Origin handover | 12 / 16 (22) | 4 / 15 (22) | 13 / 19 (30) |
| Destination handover | 13 / 18 (22) | 5 / 17 (22) | 14 / 21 (30) |
| Carrier name | 12 / 25 (38) | 13 / 27 (39) | 34 / 36 (56) |
| Delivery agent name | 13 / 15 (18) | 14 / 16 (19) | 31 / 38 (41) |
| Delivery agent false positives | 10 / 2 (21) | 2 / 2 (23) | 7 / 3 (16) |

The report's Val delivery-agent row matches final predictions while the header says step 186. Only 31 Val cases parse in all three outputs. Comparing heterogeneous subsets can substantially affect interpretation.

## Carrier attribution

The report's first-ten-character, single-region proxy on page zero reproduces exactly. With normalized center y below .30 for top and above .65 for bottom, both bands contain the prefix in 1,076/1,446 Phase 4, 726/1,469 Option B and 60/144 real carrier positives. Bottom only is 214, 637 and 52 respectively. Prefix can match a partial brand. Requiring the entire normalized name inside one OCR region gives 574, 514 and 46 both. Joining regions within each band gives 689, 524 and 47 both, with 503, 823 and 59 bottom only. Visible legal names and short brands are different signals.

There is a concrete implementation mismatch. `direct_layout/r35_scenario_sampler.py` lines 1290–1298 and 3195–3196 draw and export carrier placement settings. `direct_layout/html_realizer.py` uses these settings around 3451–3478 and explicitly creates competing local agents around 7524–7580. The v8 package has no direct reads of either `carrier_placement_style` or `carrier_in_signature_only`. `flow_v8/packets.py` lines 238–250 chooses a full brand at up to 40 characters. `flow_v8/clerk.py` lines 2685–2705, 3201–3260 and 3936 onward place the legal name depending on available slots, with a generic prefix and a carrier in the signature payload. In accepted manifest rows, 228/272 signature-only cases have the prefix at top, including 197 both. Even the full normalized name occurs in one top region in 144/272. Of 312 header-only, 275 have the bottom prefix. Enabling `unbranded_logo_only` also affects the target in the sampler at 2600. It is unsafe to repurpose it as a purely visual switch.

The location gap is substantial on Val. On shared-valid bottom-only final Val the counts are 2/17 versus 14/17, compared with 9/14 versus 10/14 where both bands match. For Val step 186 versus Option B these are 3/16 versus 13/16 and 8/13 versus 10/13. Ext bottom only is 10/19 versus 12/19 with four Phase 4-only and six Option B-only hits. Thus the large Val advantage has weak confirmation on Ext.

In all 12 bottom-only final Val cases where Option B alone succeeded, both the gold carrier and the wrong Phase 4 string match bottom OCR after stripping everything except ASCII letters and digits. Nine wrong matches occur only in the bottom band. In eight the matching regions are disjoint from the gold matches. Ten wrong strings contain at least eight normalized characters. An AGENT word prefix within two native cover OCR indices occurs near a wrong match in ten cases and near gold in three. Five of six analogous Ext wrong strings match only the bottom. These are substring and proximity tests, so they cannot prove the identity of the other entity or what the model attended to. They favor testing owner and span competition in the signature alongside banner visibility. In the training bottom-only subset, AGENT and CARRIER both occur somewhere at the bottom in 144/214 Phase 4, 567/637 Option B and 42/52 real. Presence does not establish a distinct agent.

### The signature text itself reveals a more specific missing pattern

The v8 clerk line 2698 joins the signature prefix and legal carrier name with a hard newline. The direct realizer at lines 7572–7602 can include the carrier name directly in a signed-for caption, followed by a different named signatory. To test what survived, I required the entire normalized gold name as a substring in one page-zero OCR region with center y > .65. I looked for a standalone CARRIER word in that same region after removing any literal occurrence of the uppercased target. The last column independently tests SIGNEDFOR and CARRIER substrings after normalization in the target-containing region.

| Population | Gold carrier positives | Full name in bottom region | Also CARRIER cue | Also SIGNEDFOR and CARRIER |
|---|---:|---:|---:|---:|
| Phase 4 | 1,446 | 1,104 | 4 | 0 |
| Option B | 1,469 | 1,312 | 971 | 598 |
| Val | 57 | 42 | 30 | 19 |
| Ext | 87 | 61 | 24 | 10 |

The same-region failure pattern generalizes across both real sets. On final shared-valid with an inline CARRIER cue, Val carrier hits were 6/19 versus 16/19 and Ext 8/18 versus 14/18. Without that cue they were 6/19 versus 9/19 and 26/38 versus 22/38. Restricting the no-cue group to a fully visible bottom name gives Val 4/9 versus 7/9, Ext 17/23 versus 12/23. Restricting instead to bottom-prefix-only documents with the cue gives Val 2/15 versus 14/15 and Ext 4/11 versus 9/11. This is strong evidence for an omitted OCR-visible construction. Forms, lengths, word order and signatory competition co-vary, so isolating its effect on the model needs a controlled test.

A discriminating experiment would independently vary inline versus separate legal names, full, abbreviated and absent top carrier evidence and the presence of a second named signatory in a legible footer. Keep the disclosed legal carrier fixed. Test entity swaps with signed-by and on-behalf-of roles and track predicted entity, substring errors, and physical visibility after OCR.

## Handover

The report's 56.8% bare and 14.9% explicit real counts reproduce as 42/74 and 11/74 for any handover using the broad whole-document expressions in `probe_phase4_vs_optb_shift.py`. That expression also matches FCL/FCL and LCL/LCL. On actual CY/CY targets, 32/39 real are bare by this measure. The baseline regex misses TYPE OF MOVE and SHIPMENT MODE in `flow_v8/clerk.py` lines 124 and 2581–2587. It flags a caption somewhere in only 73/163 Phase 4 CY/CY cases. Adding those two aliases finds 162/163 anywhere. The precise reported 156/163 definition is unclear. The effect survives better local tests.

| Measure | Phase 4 | Option B | Real |
|---|---:|---:|---:|
| CY/CY gold with caption and CY/CY in same region | 139/163 | 56/150 | 0/39 |
| Within two OCR indices on same page | 152/163 | 59/150 | 0/39 |
| Any handover positive, compact handover pair and caption in one region | 386/685 | 202/705 | 0/74 |
| CY/CY pattern despite other or absent CY/CY truth | 0/1,325 | 38/1,338 | 0/110 |

The last row needs context review before treating those mentions as erroneous. Use the actual observed CY/CY string and label together. Numeric proximity in reading order is a proxy for context.

On the same 33 Val documents that parse in both Phase 4 checkpoints, 17 have handover truth. Origin hits decline from 8 to 3, destination from 9 to 4. In the nine true CY/CY cases, hits on each decline from 6 to 1 with all five losses becoming omissions. Eight non-CY cases show no net change. Origin and destination here largely duplicate the same event. This supports a loss of robustness, with caption reliance a plausible explanation. Test by varying bare, separately captioned and inline mentions on the same form and shipment while checking OCR survival, including harder non-CY examples.

## Delivery agent

The original twelve-character cover probe gives 618/729 Phase 4, 688/736 Option B, 81/90 real. In Phase 4 all 111 missing prefixes appear later. Of those, 55 have both rider preference and planned riders, 3 have only preference, and 53 lack preference. See `flow_v8/clerk.py` lines 2409–2418. The 39.5% low figure uses all positives (288/729), or 288/618 on-cover. The real high figure should be 61/90 overall or 61/81 on-cover using y ≤ .55.

Expanding the original anywhere-on-page heading regex with missed aliases in `direct_layout/html_realizer.py` lines 1250–1267 changes positives from 268 to 729/729 Phase 4, 335 to 732/736 Option B, and 53 to 76/90 real. Even gold-absent examples have 337/759, 278/752 and 8/59 expanded hits. These are whole-document proxies that can include empty printed headings and unrelated clauses. Raising an explicit caption quota is poorly justified. Test occupancy, heading-to-value linkage and competing destination offices on positives and negatives.

There are ten misses on paired Ext, five omissions and five wrong values. Eight Option B-only and one Phase 4-only give a net difference of seven. With first ten characters and first cover match, x > .5 and y < .5, upper-right hits are 17/23 versus 21/23 and elsewhere 14/18 versus 17/18. The stated narrow window rounded to two decimals contains five of the eight Option B-only cases and 15/41 opportunities. It is selected after examination. Two of eight Option B-only cases have the Phase 4 agent prediction equal to its own carrier. The broad upper-right gap in training occurrence is real (156/729 versus 219/736 and 54/90 real), while the evidence for an exclusive regional failure is weak.

## Reproduction

Run `audit.py`, `attribution.py`, `competing.py`, `signatures.py` and `signature_local.py` from the repository root with Python 3.11 or newer. The first file contains input paths and the others import it. Their aggregate outputs are in `results.txt`, `attribution.txt`, `competing.txt`, `signatures.txt` and `signature_local.txt`. The scripts use only Python standard library. No private strings are emitted.
