# What the topology model can learn and what it emits

**The selected covers average 27.76 named compartments. The training covers average 27.26 and the held-out covers 28.10.** The broad count is close. Which compartments appear together is a more revealing test. Three of the 149 selected covers offer a separate container schedule band. Twenty-three of 94 held-out covers carry that structural label. The evidence supports several different causes, with concrete examples below.

## Follow one role through the pipeline

I joined the 1,924 eligible physical cover addresses from the V2 index to the original proposals using source SHA-256 and physical page index. I checked the bound proposal digest and joined to the compiled records through the compiler's page-key derivation. I verified the split files against the v8.3 manifest. The [compiler](../../src/document_ocr/synthesis/flow_v8/compiler.py) retained 1,658 covers. A further 262 failed recursive partitioning and four lacked regions.

| Covers carrying a role | Raw proposals of 1,924 | Proposals among 1,658 retained | Train structural of 1,564 | Train V2 grant | Val structural of 94 | Val V2 grant | Selected of 149 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Delivery agent | 662 | 576 | 485 | 289 | 58 | 37 | 39 |
| Movement or service | 495 | 410 | 353 | 131 | 43 | 20 | 28 |
| Container schedule band | 149 | 132 | 98 | 10 | 23 | 7 | 3 |
| Container header | 73 | 69 | 48 | 8 | 18 | 7 | 1 |
| Booking reference | 996 | 880 | 837 | 598 | 30 | 19 | 82 |
| Service contract | 629 | 549 | 535 | 418 | 10 | 3 | 64 |
| Additional notify | 259 | 198 | 173 | 104 | 21 | 17 | 16 |

Each entry counts pages with at least one such region. A V2 grant confirms that role on at least one region. Missing grants do not prove absence. A grant also does not establish that the box is independently fillable. [Structural roles](../../src/document_ocr/synthesis/flow_v8/schema.py#L187) include both granted and provisional decisions. Of 46,085 training cover leaves, 24,616 have a granted role, 15,662 have reader agreement, 3,301 are conflicted and 2,506 fall in the remaining unverified tier. The latter includes 156 unresolved roles. The selected set uses the **verified** stationery-fix capture before the OCR screen, 132 Mode A and 17 Mode B. One more Mode A request exhausted selection.

The 17 lost schedule-band proposals are a small share of all such proposals. Even recovering every failed partition would bring the raw proposal frequency to 149/1,924 (7.7%), still far from 23/94 (24.5%). Validation is a deliberately different group split. Its high frequency is evidence of a coverage challenge, with uncertain population prevalence. Among the 94, 15 of 19 dense non-grid covers have a schedule band compared with two of 21 dense grid covers. The 1,564 training covers yield 15/65 versus 28/267 respectively. Simple global upsampling could easily shift the wrong part of the population.

I standardized the training frequencies to the 149 selected requests. Within each of six cells defined by requested density and freight grid I computed presence per training cover, then used the request proportions as weights. Equal weight per cover predicts 8.3% schedules, 39.8% delivery agents and 21.4% service contracts. Using the actual cluster sampling weights within each cell gives 11.6%, 53.4% and 14.1%. The selected rates are 2.0%, 26.2% and 43.0%. The six-cell adjustment leaves large residual differences. These are diagnostic expectations, with no causal interpretation for style, carrier or selection. The sparse grid cell contains only seven training covers.

## Why the labels and sampler disagree

The [training loss](../../src/document_ocr/synthesis/flow_v8/topo_lm.py#L147) ignores unknown roles and counts as targets. Teacher forcing still feeds these tokens into the next prediction. The [generation grammar](../../src/document_ocr/synthesis/flow_v8/grammar.py#L438) forbids them on covers. In the training split, 1,308 covers contain at least one unknown role, 376 at least one unknown count, and 321 both. Only 201 have neither.

I counted each unmasked next-token target starting after the five prompt tokens, then marked whether an earlier token was an unknown count or unknown role. This affects **65,313 of 116,920 (55.9%)** known next-token positions. Restricting to known semantic leaves gives **23,165 of 42,628 (54.3%)**. Weighting each record by its sampling weight yields expected fractions of 59.5% and 58.9% respectively. These are counts of training contexts impossible during cover sampling. Their predictive harm remains unmeasured. Later predictions can still learn reusable local structure. Throwing those pages away sacrifices a great deal of valid context.

I also replayed actual token sequences against the generation mask, complete-topology policy and required cover compartments. Only 161 training and eight validation covers pass all three with their recorded prompts and counts. Using the frozen v8.3 LM on CPU, I passed each correct prefix and computed the probability mass of higher-probability allowed tokens at temperature 0.92. A target outside the 0.95 nucleus at any point breaks exact replay. Only 53/161 and 1/8 exact paths remained. At 0.99 those figures rise to 102/161 and 3/8. Among the 108 excluded train paths, 60 first fall out on structural tokens such as spacers, opening a split or closing a group. This diagnostic uses batched causal evaluation, subject to floating-point differences at the cutoff. It measures exact support at recorded controls. Novel, usable forms can differ from every source tree. No training or recommendation to increase the decoding threshold follows from exact support alone.

A second conditioning issue is the source of the page-role label. All 1,564 staged training covers contribute to the cover prompt, plus 55 staged riders and 17 staged legal sheets, all 72 extra assignments from ungranted page-role proposals. Only 30 of those 72 have shipper, consignee, notify and bill-number labels together. All four training examples combining a cover prompt with borderless style come from staged riders. Zero staged training covers have that style, versus two validation proposals and four selected Mode A covers. [The request generator](../../src/document_ocr/synthesis/flow_v8/packets.py#L383) samples borderless style with 4% probability. Recheck page function with independent evidence before treating these examples as representative. For example, 232 of 243 staged legal sheets tagged hybrid rider in training also have structural cargo or schedule labels. The original stage alone is insufficient to reverse these decisions.

## What the two modes generate

Mode A samples an ordered tree autoregressively. Mode B composes four bands from training pages. Both feed a geometry model. I drew 256 covers in each mode using the same ordered control list, before geometry and cover retries. This stress test draws a freight grid independently with probability 0.48. Production also requires a freight payload. I kept this comparison separate from the selected 149.

| Metric | Mode A | Mode B |
|---|---:|---:|
| Requested sparse matched, of 52 | 19 | 42 |
| Requested medium matched, of 134 | 124 | 134 |
| Requested dense matched, of 70 | 16 | 70 |
| Distinct role multisets | 220 | 239 |
| Delivery agent | 75 | 90 |
| Container schedule band | 6 | 2 |
| Container header | 1 | 0 |
| Service contract | 70 | 151 |
| Separate issue place and date | 84 | 103 |
| Only one of these two separate issue fields | 18 | 0 |
| Separate vessel and voyage | 90 | 84 |
| Receipt, delivery and pre-carriage together | 126 | 79 |

Sparse means at most 22 non-spacer fields and dense at least 33. Mode A reached 159/256 intended density buckets. Mode B enforced a density check before relaxing it and reached 246/256. On the released panel Mode A achieved 92/132 and Mode B achieved 15/17. The separated issue pair occurs in 506/1,564 training versus 7/94 held-out covers. The three route fields co-occur in 501/1,564 versus 57/94. The selected set has 62/149 and 65/149 respectively. Closer overall field counts can therefore conceal very different families.

As an independent check I used the earlier December 26 capture of 256 topologies per mode with unsnapped and snapped geometry. In all 512 pairs the multiset of non-spacer role names survived both conversions exactly. Today's Mode B sampler reproduced only 20 of those old 256 decoded objects exactly. I regenerated both modes for the table above. Geometry changes coordinates, usable dimensions, borders and realized print. It can indirectly bias inventories by triggering redraws. In the 149 selected packets, 47/132 Mode A winners and 2/17 Mode B winners came after round zero. The [conversion](../../src/document_ocr/synthesis/flow_v8/trainer.py#L1065) has no mechanism to create an entirely missing role.

### Band assembly and duplication

The current [Mode B builder](../../src/document_ocr/synthesis/flow_v8/compositional.py#L147) discards a whole cover if any structural leaf is unknown. That leaves at most 256 of 1,564 training covers before the required root and band-boundary checks. Its banks contain 118 top entries from 37 isolation groups, 63 route entries from 40, 40 cargo entries from 34, 105 grid footers from 17 and 34 non-grid footers from 18. Cargo has only seven distinct stored band signatures. The column counts come from three exact labels, eight lower bounds and 29 proposals. Of 256 new assemblies, 13 selected a cargo count from an exact label, 35 from a lower bound and 208 from a proposal. All 17 selected Mode B cases replayed to the same role multiset using the trace's winning round. Fifteen used a proposal count and two used a lower bound.

Switching only the requested style between full and semi-ruled, or from borderless to full, left all 256 Mode B trees and role sequences unchanged. The style value is carried to the next stage. Structural selection itself ignores it. The four bands came from two isolation groups in 47 draws, three groups in 113 and four groups in 96. This permits many novel combinations with a narrow local vocabulary.

* Zero of 1,924 physical cover proposals and zero of 1,564 structural training covers repeat the booking role. The [generation cap](../../src/document_ocr/synthesis/flow_v8/grammar.py#L38) permits two. All three repeat cases in the fresh Mode B panel had one from the top and one from the route band. This same mechanism explains the two selected cases, zero-based requests 10 and 87. In each, both cells carry a caption on the blank, with no additional line in either on the filled cover. The collision is visible even without a conflicting shipment value.
* Nine fresh Mode B assemblies repeat a page-number compartment. All nine combine one in the top with one in the footer. Only one training cover repeats that structural role. In the selected set the four repeated page-number cases were Mode A, ordinals 14, 19, 120 and 142. In three a line was added in each compartment during filling. Both modes can create the same unlikely inventory by different paths.
* A global one-per-role rule would also erase supported cases. Training has 121 covers with multiple logo regions and 270 with multiple signatures. At least 18 and 94 respectively have two or more role grants. The grammar caps logo regions at one. Mode B separately disallows multiple signatures, while Mode A permits them. Two granted regions may be fragments or distinct instances. Confirm their function before removing the cap or merging the boxes.

## Implications for another experiment

1. Preserve uncertainty but close the training-context gap. Compare the frozen decoder against a version trained with plausible completed earlier contexts on a held-out known-label masking task. Mask the loss of uncertain targets and measure next-known-role and next-split accuracy downstream. Randomizing uncertainty on known pages permits a controlled check before relying on inferred values.
2. Recover clean bands from partially disputed covers. Require local evidence and stable boundaries for a band. Rebuild the bank and publish count provenance, number of independent groups, supported column ranges and fraction of unseen donor combinations. Represent a lower bound as a constraint. It cannot certify the terminal count.
3. At assembly, check for collisions of competing fields across seams. Distinguish shared references, true repeated instances and fragments. The booking cases above are reproducible negative examples for the joiner. Treat supported repeats separately. Score whether every requested compartment has an appropriate caption, owner and printable capacity after geometry.
4. Condition structure on supported combinations of form family, page function, route field split, disclosure needs and feasible space. Compare counts and joint role presence per family and per control cell before and after selection. Monitor unsupported control cells. More carrier styling alone cannot create a missing schedule body.

## Reproduction

The private directory `r38-preclerk-20261227/topo` contains CPU-only scripts, logs and intermediate arrays. From the project root use the training environment with `src` on the Python path and CUDA disabled. Set `A` to `artifacts/flow_v8/dataset_r38_v8_3`, `W` to the December 27 stationery-fix checkpoint, `H` to the corresponding review checkpoint, `O` to the December 26 Flow-lock checkpoint's `reader` directory and `T` to this private topology directory. Run `util.py` for the split cache, `upstream.py` for the physical joins, `bridges.py` for exposure and reweighting, `teacher.py` for the trained LM support test, `control.py` and `afresh.py` for current draws, `interband.py` for live band attribution and `tab.py` for the current comparison. `roles.py` is specifically the historical arm and before/after geometry check. The matched control stream uses NumPy seed 745313 and draw seeds 11957301 + 17 × index. No model or release artifact was modified.
