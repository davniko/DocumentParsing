# Booking references, party addresses and identifier evidence

[Main findings](../r38-where-synthesis-differs-and-donor-refresh-2026-12-26.md) · [Evidence and replay](replay.md)

Independent CPU audit, 26 December 2026. All counts below are from approved local records or in-memory perturbations. No training, corpus edits, paid calls or retrieval of private documents by an external service. No real reference strings are reproduced.

## Which records were compared

- Real combines the 60 validation and 89 extended validation bills in `data/curated/mpci-bl-r35-paddle-spatial-v1`. Their repeated use for exploration precludes treating this as a fresh final test.
- Historical real comprises the 600 rows of `mpci-bl-r34-paddle-spatial-v1/real-train.jsonl`. Historical labels serve as a cross-check on presentation. No new fields have been inferred from their absence.
- C and D are the 1,488 final rows each in `artifacts/flow_v8/stage3_phase5_r35_1488` and `stage3_v8_1_r35_1488` respectively, file `flow_v8_r35_train.jsonl`. B is the 1,488-row earlier Option B training set in `artifacts/r37-option-b-v51-gate-1500`. These measurements concern the saved training populations. Repairs to the current source are a separate question.
- I joined by unique document ID against the saved `predictions/{validation,test}.jsonl` in the respective `artifacts/kie-training` runs `flow-v8-phase5-prescale-gate-1488-fg0`, `flow-v8-1-stage3-prescale-gate-1488-fg0` and `r37-option-b-v51-gate-1488-50lc-50b-fg0`. I used JSON-parsable generated dictionaries. The three-way intersection is 79 bills. A field in an otherwise unreadable output contributes no evidence to the conditional rates below. These are exploratory field counts, separate from the official composite score.
- Geometry is the center of the native Paddle region divided by the page width and height in saved page order. Match text after uppercasing and retaining ASCII alphanumerics for OCR/location studies. Prediction correctness here uses trimmed, uppercased literal strings. The booking comparison uses normalized relations for the coverage tables, literal relations for the initial prediction breakdown. Counts are identical for the real evaluation strata. Punctuation moves one historical row between the equal and distinct categories.

## A booking failure concentrated in one missing combination

Of 59 positive real bookings, 22 repeat the B/L number, 10 are a proper suffix of it and 27 are neither. C recovered 28/28 parseable equal-or-suffix cases and 9/20 others. D recovered 23/23 and 10/18. B recovered 29/30 and 19/23. In the 79 jointly readable bills, all three recovered the same 20/20 equal-or-suffix bookings. On the other 13, C recovered 7, D recovered 8 and B recovered 11. On 46 jointly readable negatives, C added one spurious booking, D two and B three. The dominant C/D problem here is omission of an explicitly distinct booking.

I looked for a standalone OCR region whose normalized text equals the entire distinct booking. The left-side diagnostic uses a cover region with center x below 0.5 and y from 0.25 inclusive to 0.50 exclusive. This simple slice was identified during exploration. It is unsuitable as a generation rule.

| Population | Distinct bookings | Appear on cover | Standalone on cover | Standalone in left slice | Four letters then eight digits | Both left standalone and this shape |
|---|---:|---:|---:|---:|---:|---:|
| Real | 27 | 27 | 24 | 8 | 6 | 5 |
| Historical real | 60 | 58 | 49 | 19 | 22 | 18 |
| C | 523 | 452 | 227 | 4 | 0 | 0 |
| D | 516 | 476 | 258 | 2 | 0 | 0 |
| B | 499 | 499 | 388 | 25 | 0 | 0 |

All eight real left-side cases produced readable C predictions with the correct B/L number. **C omitted booking on all eight.** D got 0/5 readable cases right, with four omissions and one wrong value. B got 5/5. For the upper-right comparison, a cover match anywhere within a region at x above 0.5 and y below 0.25 gives C 9/12, D 9/12 and B 14/17. Using only jointly readable positives gives C/D/B 0/0/4 correct out of four on the left and 7/8/7 correct out of nine in the upper right.

The four paired left-side cases belong to one recurring carrier and layout family. The related five real references in the final column occur at rounded centers x 0.08–0.13, y 0.34–0.36. A short booking caption sits above them, **four or five OCR regions earlier**. The target itself contains a common abbreviation for booking. A naïve substring search had mistaken the value for its own caption. Removing the value before looking for a caption and checking the region order resolves that artifact. Across all 27 distinct positives the cover contains a separate or inline booking marker after that removal. The real evidence is present. The small paired result cannot separate carrier familiarity, caption distance, string shape, position and other co-varying traits.

The synthetic content dependence is measurable. In C every four-letter/eight-digit booking is an exact B/L copy (3) or suffix (69). In D the counts are 3 and 68. The scenario sampler in `direct_layout/r35_scenario_sampler.py` around lines 2722–2763 creates this shape specifically in the shared-stem branch. All 523 and 516 distinct C/D bookings are 9–12 alphanumerics long, against 16/27 real and 42/60 historical. In `flow_v8/clerk.py` around lines 3140–3168 an available booking slot gets the value, otherwise a fixed `BOOKING NO.` line is routed through export references, another reference box or overflow. This architecture makes the heading, position and wrapping depend on slot availability. In C 71 distinct bookings occur only off the cover, in D 40, in historical real two. These measurements do not identify which upstream layout, fit or selection step caused each case.

**Practical test.** Cross the association to B/L (equal, suffix, unrelated, explicitly absent) with observed value formats, separate headings, a shared reference block, alternate slots, intervening OCR regions and competing references. Sample plausible combinations from historical training forms. Render a fixed-shipment panel with one factor changed per pair. Count the combinations after OCR and after acceptance, including cover displacement and misses. A frozen extractor can test whether moving only the same reference or changing only the value family reproduces the failure. Keep the four paired cases out of that design. Option B's success despite also lacking this string shape argues against attribution to the sampler alone.

## Party addresses lose both long single lines and reading-order diversity

Use nonempty shipper, consignee and first notify addresses with 36–64 normalized alphanumerics, counting role instances separately even if values repeat. This controls a large length effect without assuming the countries or fonts match. A match here means that a region contains the whole normalized address.

| Population | Address instances | Whole address inside one region |
|---|---:|---:|
| Real | 223 | 20 |
| Historical real | 904 | 95 |
| C | 2,239 | 1 |
| D | 2,236 | 1 |
| B | 2,140 | 3 |

The live formatter in `direct_layout/html_realizer.py` draws a character cap from 28 through 42 before fitting the block. I passed each of the 20 real and 95 historical positive addresses through its actual `_wrap_address_lines` at each of those 15 widths. **18/20 and 83/95 can never stay on one line.** Only three of the 300 real address-width pairs and 14 of 1,425 historical pairs stay on one line. This proves an early constraint on line breaking. Physical fitting and OCR can still split or merge lines. The result supports measuring the printable width and font and preserving plausible authored breaks before attempting to adjust page-level Flow geometry.

I separately counted all address lengths and included delivery agent. First look for a contiguous normalized hit within a page, using the first occurrence. If absent, match a suffix of a starting region, any whole intermediate regions and a prefix of an ending region, in order on one page. Require at least three alphanumerics on each end and at most 20 index steps. Choose fewest intervening regions, then shortest span and earliest start. Classify intervening nonempty regions by whether their horizontal boxes overlap either neighboring matched fragment. The search tolerates neither character corrections nor reordered fragments. It is a reading-order diagnostic and does not prove ownership.

| Population | Instances | Contiguous | Interveners horizontally disjoint | At least one horizontal overlap | No reconstruction |
|---|---:|---:|---:|---:|---:|
| Real | 474 | 207 | 234 | 10 | 23 |
| Historical real | 1,858 | 879 | 842 | 40 | 97 |
| C | 4,577 | 3,003 | 1,570 | 3 | 1 |
| D | 4,601 | 3,051 | 1,547 | 2 | 1 |
| B | 4,600 | 2,516 | 1,983 | 99 | 2 |

The median address lengths are 47, 46, 45, 45 and 46 alphanumerics respectively. Most real interruptions are interleaving from elsewhere in the row. Explicit phone or identifier insertion alone would target the smaller class. Current `flow_v8/clerk.py` passes `disjoint_interrupted=False` to the formatter. The older B population supplies a useful comparison for that class.

On jointly readable bills, exact role-specific C/D/B matches were 87/89/92 of 110 contiguous addresses, 86/93/92 of 124 with horizontally disjoint interveners, 1/2/1 of seven with overlapping interveners and 0/0/0 of ten unreconstructed. The latter ten deserve an evidence and label audit. A failed bounded search alone cannot establish a bad label. Length, duplicate values across roles and shared layouts complicate causal interpretation. Test physical line width, adjacent block occupancy, baseline alignment and native OCR sorting jointly. Preserve true internal interruptions at measured frequencies with explicit owner and resume links.

## Evidence checks can accept the wrong owner or an unrelated substring

The labeling reference V2 §17.3 explicitly excludes shipment ACID from party identifiers. Section 17.4 requires explicit SCAC evidence. Counting a normalized value in two OCR regions inflates evidence for party repetition. After removing `ACID(?:NO|NUMBER)?[0-9]{19}` within each normalized region, repeated hits fall from 213 to 150 of 344 labeled real identifier instances, 1,410 to 1,314 of 3,358 C and 1,433 to 1,330 of 3,377 D. Of the 63 real changes, 52 are consignee and 11 notify identifiers. This sensitivity check can miss split or differently labeled declarations. An independent repetition can still belong to another party.

I reran the post-alignment checks on copies of accepted records. Starting in file order, take the first 48 passing originals per condition and arm. Conditions may overlap. I checked Paddle validation and raw serialization, `audit_r35_verbatim_and_contradictions`, `audit_r35_post_ocr_evidence`, task canonicalization and `_audit_r35_leaf_matches`, corresponding to the post-alignment sequence in `scripts/build_flow_v8_stage3_dataset.py`. I left original files untouched. SHA-256 prefixes at replay were `8c953198e577` for the builder, `6832d4827da2` for the leaf-check module, `c321b00e4153` for post-OCR alignment and `6c26c0600f07` for the evidence gate.

| Mutation after alignment | Accepted C | Accepted D |
|---|---:|---:|
| Swap B/L and booking where neither literal contains the other | 48/48 | 48/48 |
| Copy B/L into booking in that panel | 48/48 | 48/48 |
| Remove booking in that panel | 48/48 | 48/48 |
| Substitute a valid-looking reference absent from OCR | 0/48 | 0/48 |
| Add B/L as booking to a negative with no BOOK or BKG marker | 48/48 | 48/48 |
| Add a four-letter B/L prefix as carrier code when it appears only inside B/L and there is no SCAC or carrier-code marker | 48/48 | 48/48 |
| Replace literal consignee ID sightings outside ACID with zeroes, retaining only an ACID substring as evidence | 39/39 | 37/38 |

For the last row use nine-digit IDs at the start of a marked 19-digit ACID. Require at least two normalized sightings at intake and verify after reserialization that removing the complete ACID leaves zero sightings. Only 39 and 38 of the first 48 candidates qualify. The leaf check accepts normalized atomic substrings anywhere. The party checks catch some explicit contradictions without requiring that a valid positive witness survive. Earlier generation and alignment may prevent these mutations in normal operation. These results measure detection coverage, **not an observed corruption rate**.

In the original accepted C/D populations I found no nine-digit target grounded only in the tested ACID pattern and no SCAC grounded solely by the B/L prefix. Two D bookings warranted follow-up. Both 12-character values occur exactly only inside repeated 16-character B/L numbers. The explicitly captioned booking differs by one OCR letter in each. These may be recoverable from the corroborating B/L, subject to the label policy. They lack an exact independent booking witness.

For new donor annotations and synthetic outputs, retain separate source spans for caption, identifier, owner and repetitions. Bind them to surviving OCR regions. Distinguish shared values explicitly declared under two headings from accidental containment, and record a policy-approved correction separately from exact copying. Check both false additions and omissions against surviving evidence. Challenge the checks with the mutations above and legitimate repeats, aliases and shared stems before treating the accepted field count as a quality measure.
