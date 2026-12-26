# Phase 2b | What changed while the Phase 2 evidence was under review

[Main report](../r38-flow-v8-phase2-independent-review-2026-12-25.md) · [Local replay guide](replay.md)

The saved Phase 2 results and the code on disk diverged during this audit. I preserved their separate identities. The second snapshot of the implementation was taken at **14:02:29 UTC on 25 December**. I used the subsequent `scratch/phase2b_benchmark` manifests separately from a CPU replay of that snapshot. The later script reuses the Phase 2 arm names. It now calls the production `build_packet_request_from_r35` helper and copies the extra terms sheets, duplex flag and planned continuation flag into the real-cover comparison.

**Latest finding.** Whole-document geometry coverage now reaches 59.1% against R37 Option B at 60.4%. Token shape and position coverage is still 29.5% against 40.3%. [Jump to the completed Paddle comparison](#completed-paddle-run-and-independent-score-checks).

## Which issues have changed?

* The later code maps packing-group categories to I, II and III. In 168 fresh vector builds, all 14 requested groups printed in this form and zero raw danger labels survived my check.
* The ownership check now permits an importer cue for a notify party. On the **older** raw OCR, this removes the two objections on the same shipment. The updated evidence check alone flags four A and five B bills, including the same three spatially recoverable handovers. All 316 previous survivors still pass it.
* Repeating the target swaps with the later package on that same saved OCR yields identical results. A still passes 35/35 wrong quantities, 60/60 exchanged seal assignments and 39/39 exchanged party identifier types. B still passes 35/35, 59/59 and 40/40. The changed owner rule does not test the type-value link.
* A fresh run of the updated suite passes **105 tests**. The added duplex fixture tests page order, total text and center occupancy among other properties. Those measures alone cannot tell what occupies the middle or which facts a pointer links.
* The new request builder chooses one to five planned pages from scenario condition, preferences, counts and sampling. It supports multiple continuations, legal backs and duplex interleaving. The sampling probabilities are manually calibrated, with Real-149 named in the implementation. Keep future confirmation independent from the material used to set those probabilities.

## Actual Phase 2b manifests

I matched all 168 original seeds and targets per arm, checked the per-document page counts against the render lists and summed legal pages separately. All 336 builds report conservation. The renderer reports zero geometry failures. These counts precede the admission checks.

| Population | Pages | Covers | Continuations | Legal backs | Bills requiring extra continuation |
|---|---:|---:|---:|---:|---:|
| Original Phase 2 A | 273 | 168 | 67 | 38 | 15 |
| New Phase 2b A | 356 | 168 | 117 | 71 | 24 |
| Original Phase 2 B | 309 | 168 | 103 | 38 | 41 |
| New Phase 2b B | 377 | 168 | 138 | 71 | 45 |

A now produces 46, 77, 26, 17 and 2 bills of one through five pages. B produces 24, 100, 25, 17 and 2. In A, 24 bills have one more rider than planned and three have one fewer. In B, 44 have one more, one has two more, and four have one fewer. More complete page sequences are now possible. The realized page distribution remains sensitive to cover source.

## Independent pre-OCR replay on the same 168 shipment targets

I separately used the new production request path and frozen generator weights on CPU. This is a plausible draw from the later generator. It differs from the recorded run, so I keep its 349 pages separate from the 356 pages in arm A. All builds passed internal conservation. All requested equipment IDs survived the full vector text after normalization. Two documents failed the additional evidence screen on vector lines for originals counts. Vector lines lack actual detector errors.

| CPU replay diagnostic | Observed |
|---|---:|
| Planned pages, one through five | 63, 66, 21, 13, 5 |
| Actual pages, one through five | 47, 81, 22, 16, 2 |
| Single ID first appears after cover | 1/79 |
| Two to four IDs, any first appears later | 26/38 |
| Five or more IDs, any first appears later | 28/28 |
| Rider-only descriptions with full description on cover | 11/11 |
| Requested split with no rider at all | 1/14 |
| Requested cross-page equipment repetition realized | 0/12 |
| Full schedule instruction on the cover | 36 |
| Full schedule instruction on a rider and absent from the cover | 16 |

In `clerk.py` around lines 3810–3869, the schedule pointer is appended to the same queue that can spill. It is then followed by the equipment records in the continuation queue. In 16 replayed cases the pointer appeared only on a later page. All 16 had the explicit instruction to consult the attachment on that page, 15 carried the complete ID set there, and 14 were already on the final page. Nine also had another generic continuation cue on the cover. The pointer itself needs a destination-aware placement decision. If it travels with the schedule it should become a local heading, or the cover should reserve the reference and the continuation should carry the list.

**A visible example on the actual run** is `arm_a_flow_v8_upgraded/png/arm_a_0055_p1.png`. Page 2 of 2 asks for the attached continuation sheet and immediately prints all three units plus the total. The five-column header is followed by a left-aligned text block. The weights appear inline with the equipment. A box-presence check cannot establish which column those numbers belong to. This example verifies that the observed mechanism reaches the separate actual renders.

### What the additional text contains

I traced successful calls at the two bottom-remarks emission sites in `clerk.py` and identified emitted lines by text and coordinates. I repeated the replay with the notice-location check. The count excludes joining spaces between lines. Removing those known remarks in the measurement leaves all other positions fixed.

| Continuation diagnostic | Result |
|---|---:|
| At least one line center at 40–80% page height | 70/110 |
| Still occupied after excluding these specific remarks | 61/110 |
| Rider with at least one requested equipment ID | 58/110 |
| Rider with an equipment ID detected in the middle | 21/110 |
| Characters emitted by that remarks branch | 50,727/117,443 (43.2%) |
| Characters in the middle from that branch | 7,376/17,612 (41.9%) |

Only nine occupied sheets depend entirely on the added remarks for their middle hit. The remaining 61 can still include other standard text. Several genuine layout changes contribute. In this draw the 71 legal backs alone carry 1,120,814 characters including spaces between lines, compared with 121,382 on the 110 continuations under that convention. A length gain can be dominated by a different kind of page. Compare the number of encoder tokens on pages carrying relevant equipment and the accuracy of their row associations.

### Pre-OCR replay notes

`later/generate.py` uses the packet builder, seeds 920001 + 17 × index, 24 integration steps and batch 64. `later/vectors.py` and `later/pointers.py` record the two independent measurements on those packets. The local snapshot expects the original repository's data and artifacts directories. The scripts use the existing checkpoint paths. The actual render records are in `scratch/phase2b_benchmark`. The private snapshot's `run_phase2_benchmark.py` is the later driver with the new packet request logic. During the audit the original driver was overwritten externally. Both driver copies have been preserved.

## Completed Paddle run and independent score checks

**This is a material advance in the geometry of the actual inputs. The largest remaining discrepancies are now more specific.** Paddle produced all 733 pages. On private copies I reran admission and obtained byte-identical accepted files to both new outputs. There were 152 common survivors, five A-only, eight B-only and three neither. In A, six of eleven rejections involve equipment, two originals, and one each a measure unit, a consignee email and an on-board date. In B, three of eight involve issue date, two consignee email, two equipment and one measure unit. The counts describe what the checks flag. A rejection alone cannot distinguish corrupt shipment data from OCR or a missed match.

### Same metric definitions across the three rounds

The replay reproduced all 20 Phase 2b classifier scores to four decimals and all 40 coverage values to their published precision. A is the generated-cover path. B is the compiled-cover comparison. R37 Option B is a separate historical training dataset. The main report's explanation of AUC and coverage still applies. These are simultaneous interventions in sampling, writing, rendering, scanning and acceptance.

| As scored against Real-149 | Original V8 | Phase 2 A | Phase 2b A | Phase 2b B | R37 Option B |
|---|---:|---:|---:|---:|---:|
| Accepted shipments of 168 | — | 160 | 157 | 160 | — |
| Cover size AUC | .9733 | .7557 | .8451 | .8508 | .6733 |
| Cover transition AUC | .9081 | .8162 | .8123 | .7977 | .6300 |
| Cover spatial AUC | .9900 | .8828 | .8702 | .8892 | .8771 |
| Whole-document spatial AUC | .9739 | .9103 | .8512 | .8499 | .8071 |
| Whole-document audit AUC | .9812 | .9372 | .8884 | .8988 | .8069 |
| Cover geometry coverage | 14.8% | 30.9% | 51.0% | 49.0% | 43.6% |
| Whole geometry coverage | 14.8% | 28.2% | 59.1% | 48.3% | 60.4% |
| Whole reading order coverage | 43.0% | 54.4% | 62.4% | 59.7% | 59.7% |
| Whole token shape and position coverage | 14.8% | 21.5% | 29.5% | 22.1% | 40.3% |

### The gain survives two harder comparisons

**Same shipments.** Restrict A to the 151 seeds admitted in both rounds. This is a different intersection from the A/B pairs in Phase 2, which also numbered 151. Use all 151 candidates at once and ask which of the same 149 real geometries have a close neighbor. Coverage rises from **42 to 86**. Thirty are common, 56 newly covered and 12 no longer covered. B improves from 38 to 74 on 152 fixed shipments. A cover geometry rises from 48 to 79 and whole token shape and position from 32 to 44. These are counts of real bills, independent of how many synthetic neighbors each had.

**Remove terms sheets from each synthetic candidate's measurement.** Identify pages using packet metadata and duplex order. Keep the aligned features of every remaining token, the page classes and the original real references unchanged. In A, whole geometry still improves **50 to 74**, reading order **78 to 79**, and token shape and position **38 to 42**. Restrict instead to the 75 paired A shipments which never had a legal back in either round. Geometry improves **32 to 58**, reading order moves **67 to 64**, and token shape and position **27 to 34**. The first test changes the histograms without re-rendering. The second keeps actual packets intact but selects an easier subset. Both show a real improvement in the geometry of shipment pages. The evidence is weaker for reading order.

**Match page and equipment counts across all populations.** The limiting strata change when adding the new arms. I reran every comparator with 81 candidates per pool and per draw, counts [7,11,4,5,19,23,0,2,10] in the same page-major order. These figures are distinct from the original 113-bill analysis. The difference ranges are the 5th and 95th percentiles of 300 paired draw differences, in percentage points.

| Historical real neighborhoods, median % | Original V8 | Phase 2 A | Phase 2b A | Phase 2b B | R37 Option B | A gain from 2 to 2b, range |
|---|---:|---:|---:|---:|---:|---:|
| Whole geometry | 13.6 | 29.6 | 50.6 | 48.1 | 49.4 | +9.9 to +29.6 |
| Whole reading order | 46.9 | 53.1 | 53.1 | 54.3 | 50.6 | −8.7 to +8.7 |
| Whole token shape and position | 14.8 | 25.9 | 33.3 | 32.1 | 42.0 | +1.2 to +16.1 |
| Cover geometry | 13.6 | 28.4 | 44.4 | 43.2 | 43.2 | +7.4 to +27.2 |
| Cover reading order | 40.7 | 48.1 | 56.8 | 55.6 | 61.7 | 0 to +18.6 |
| Cover token shape and position | 11.1 | 19.8 | 24.7 | 24.7 | 30.9 | −2.5 to +9.9 |

The control from the disjoint historical real pool reaches 88.9% on whole geometry and the real evaluation pool 80.2%. Geometry has entered the range of the stronger R37 comparator. Equivalence with real inputs and superiority to R37 remain unproven.

### What drove the sequence-length gain?

The new A median is 1,556 tokens, B 1,608, real 1,604. A's 95th percentile is 7,539 and maximum 10,768 versus 8,560 and 16,203 real. No page clipped in the aligned accepted panels. The two sources of added length have different implications.

| Sum of tokens on 151 common A shipments | Phase 2 | Phase 2b | Change |
|---|---:|---:|---:|
| Covers | 168,810 | 149,266 | −19,544 |
| Continuations | 16,858 | 43,994 | +27,136 |
| Terms sheets | 41,498 | 209,990 | +168,492 |
| Complete inputs including special tokens | 227,317 | 403,401 | +176,084 |

Thus **95.7% of the net increase in aggregate tokens comes from legal backs**. The same calculation gives 95.7% on 152 paired B bills. This is accounting of the total, separate from the median or the cause of the geometry gain. A's median excluding terms and page-zero special tokens moves from 1,152 to 1,271 on those paired shipments. Long terms sequences may be realistic. They increase training work and require the extractor to ignore irrelevant text. A future paired run should measure effective tokens and throughput as well as examples per step.

### Where document behavior still differs

| Accepted OCR | Phase 2 A | Phase 2b A | Phase 2b B | Real-149 |
|---|---:|---:|---:|---:|
| Median one-page tokens | 1,062 | 1,012.5 | 1,025 | 1,027.5 |
| Median multipage tokens | 1,749 | 1,840 | 1,710 | 2,216 |
| One detected equipment ID first seen later | 1/84 | 1/79 | 20/83 | 18/71 |
| Two to four detected IDs with a new one later | 15/37 | 26/35 | 32/36 | 5/27 |
| Later page carrying an ID, median tokens | 303.5 | 521 | 466 | 634 |
| Same pages with text in the middle | 16/38 | 45/59 | 62/82 | 44/49 |
| At least two IDs on a later page, median tokens | 316 | 521.5 | 502.5 | 764 |
| Same pages with text in the middle | 14/34 | 44/58 | 49/62 | 27/28 |

The two-to-four group is now further from real even as later sheets become much more convincing. In `clerk.py` lines 3810–3835 the new full-schedule transfer is eligible at two or more containers and normally active on planned riders with up to eight. One-container cases have a different path. Plan the page for a schedule jointly with space, declaration and document style. Set aside these observed rates for measurement. They are small samples with different mixes and should not become hardcoded population targets.

The benchmark's legal-page regex misclassifies five actual terms sheets per arm as riders. With metadata, middle occupancy is **62/110 (56.4%) A** and **77/131 (58.8%) B** against the script's 58.26% and 60.29%. The previous A result of 21/61 was correctly classified under the earlier page plan. Use recorded roles for synthetic pages and retain the independent equipment-based comparison for real pages.

I found the full schedule notice only on a later sheet in **11 accepted A packets**. In all 11, all the IDs appeared on that same page. Ten of those notices were on the final sheet. B has 16 such later-only notices, 14 on final sheets. A0055 survived the gate. The source-to-OCR check confirms the CPU mechanism reaches accepted training candidates.

### A mean height improvement hides a decline in typography variation

On A, mean per-cover median OCR height improves from .834% to .943% of page height against .933% real. Yet the average P90–P10 spread **narrows from .337% to .293%**, against .390% real. Only **13/157** new A and **12/160** B covers reach the real median spread. The code names this feature `box_h_iqr` but uses P90 minus P10. On 151 paired A covers, partial vertical overlap rises only from 9.06% to 9.46%. On 67 paired digital covers it moves from 6.56% to 6.42%. The proposed change did not deliver an AUC below .68.

I reran the five draws and refitted the original logistic classifier on individual features and subsets. Median height alone goes from .7316 to .5039 AUC, consistent with centering. Spread alone goes from .6301 to .7742. Removing spread from the new four-feature classifier reduces .8451 to .7125. Removing median height reduces it only to .8393. The next typography experiment should vary the relative scales of captions, entered text, headings and clauses within a document, measuring their distributions after OCR. A further uniform enlargement has little support. This ablation locates the classifier's signal. It does not show the effect of fonts on extractor F1.

### Evidence that still needs attention before scale

* All 12 accepted A and 13 accepted B packing-group requests have the expected Roman numeral in OCR. The duplicate `PAGE PAGE` pattern remains detectable before the digit on 31 A and four B covers. Zero hits on the simple pre-OCR line sequence did not predict OCR reading order.
* On A, all 13 split requests have a rider, but eight of nine rider-only requests still show the normalized description on the cover. None of the 12 requested cross-page repetitions recovers the same equipment ID on both pages. B also has zero of 12. A rider's presence alone cannot verify the intended disclosure.
* I reran the same assignment challenges on **Phase 2b OCR itself**. All 157 A and 160 B unchanged controls passed. So did 62/62 A and 62/62 B seal exchanges, 37/37 and 36/36 placement quantity exchanges, 37/37 and 39/39 within-party type exchanges, and 6/6 and 5/5 equipment size/type exchanges. Each changed a scored fact. None of these counts estimates how often a natural packet has the wrong answer.

**Decision after the new data.** Keep Phase 2b as the candidate for a controlled extractor test. Address the notice placement and verify relationship integrity on unchanged samples first. A broad Flow retrain or another unbounded typography search would delay the most informative test. Save this exact candidate, control the shipment mix, record realized page assignments and compare with the earlier training recipe on untouched documents. Treat any redesigned Flow model as a separate intervention.

