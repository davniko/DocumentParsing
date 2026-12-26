# Scenario and policy audit of V8.3

## Method and scope

I compared accepted OCR and targets in the V8.2 and V8.3 screens with R35 real validation and extended validation, the 53 revised real anchors, and the 641 native donor candidates from revision 13. The donor candidates are a diagnostic pool with repeated templates. They do not measure performance of a fitted baseline. Screens overlap in seeds, while membership and accepted inputs can change. Counts describe each panel, without claiming paired causal gains. No training, API requests or changes to any input were involved.

## Route values expose an inconsistency at the scenario layer

A bill may repeat its loading port as place of receipt, or its discharge port as place of delivery. For every role pair with the same uppercase alphanumeric name, I compared the complete location objects, including case and country. Rows can supply two pairs. The fourth column counts documents with at least one such pair on which every pair agreed. The last column compares the two ocean ports even when their names differ. It counts bills where both include a country or neither does.

| Panel | Bills | Equal objects / repeated names | Fully consistent bills | Country disclosure agrees / both ports present |
|---|---:|---:|---:|---:|
| Real validation | 149 | 90/92 | 61/63 | 118/147 |
| Revised real anchors | 53 | 30/32 | 18/20 | 45/53 |
| Native donor candidates | 641 | 350/350 | 207/207 | 565/641 |
| V8.2 | 149 | 40/75 | 31/63 | 69/142 |
| V8.3 | 160 | 44/82 | 32/68 | 76/153 |

V8.3 repeats the intended names often enough. Delivery and discharge matched by name in 45 of 55 delivery rows, close to the real 53 of 64. Yet only 23 of those 45 had identical objects, compared with 52 of 53 real. Receipt and loading gave 21/37 versus 38/39. Of the 82 repetitions, 29 diverged on whether to print a country. Some differed only in name presentation. One accepted cover actually prints an all-uppercase port alongside a mixed-case spelling of the same port.

The discrepancy survives two checks. Averaging the fraction of identical repetitions within each named carrier and weighting those carrier strings equally gives 97.2% real across 53 and 54.5% V8.3 across 66. Names were grouped after removing punctuation and case. This is a robustness check, since OCR variants and aliases can split an issuer. Within V8.3 the same comparison by pair was 11/20 for Egyptian imports, 27/52 UAE and 6/10 other. The manifest contains 40, 109 and 35 attempts in those corridors, of which 35, 95 and 30 reached accepted OCR.

The source is visible in src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py around lines 2150–2215. Even when the sampler intentionally reuses a place, it draws the country and capitalization again through _loc_entry. The clerk formats each occurrence separately at flow_v8/clerk.py lines 3489–3507. The fact collector at lines 1635–1659 checks route names and omits the corresponding countries. A successful name check alone cannot certify which box displayed a country. This distribution gap is measurable before OCR, so changing layout training alone cannot remove it.

Use a common document or section convention for geographical names, casing and country display. Bind repeated references to a canonical place and let the repeating field reuse the presentation by default. Allow supported exceptions for short fields or different sections. Validate canonical country evidence against the local occurrence and track intentional differences separately. Direct comparisons should include complete-object identity, joint country disclosure, different-location controls and actual OCR spans after layout.

## Booking shape improved while position and heading context still differ

A distinct booking here requires both a bill number and a booking number, neither identical nor a suffix of the bill number after uppercasing and dropping punctuation. Two V8.3 examples with booking only are outside this comparison. I located the value in each first-page OCR region. Standalone means the entire normalized region equals the value. The left-middle band uses the clerk's own center thresholds of x below 0.50 and y from 0.22 to 0.50. The final column counts an OCR region starting in the top 30% of the cover with Booking or BKG followed by No, Ref or Num among bills with no booking target.

| Panel | Same / suffix / distinct among paired bookings | Distinct four letters then eight digits | Standalone left-middle / distinct | Upper booking cue / no booking target |
|---|---:|---:|---:|---:|
| Real validation | 22 / 10 / 27 | 6 | 8/27 | 3/90 |
| Revised real anchors | 14 / 13 / 2 | 1 | 1/2 | 1/24 |
| Native donor candidates | 331 / 33 / 55 | 9 | 9/55 | 8/222 |
| V8.2 | 7 / 29 / 44 | 0 | 0/44 | 31/67 |
| V8.3 | 8 / 29 / 46 | 18 | 0/46 | 43/75 |

Five of the 18 V8.3 values with that new shape occur on the left. Four appear inline with the caption at vertical centers of 0.569–0.629, and one appears alone near the top at 0.098. In the real panel five of six landed alone in the left-middle band. All eight real left-middle examples share one carrier name and the five with that shape share a prefix. This is evidence for an unrepresented convention, with insufficient independent evidence for a universal quota. All three V8.3 distinct bookings missing a first-page region match were present later. A heading with no booking target can represent a genuinely empty slot. It does not by itself establish an omitted answer.

The sampler around lines 3116–3168 changes the value pattern independently. In flow_v8/clerk.py lines 3337–3381, the 35% attempt to use the left band requires one of three compatible slots already in that band. Other branches use the standard booking box, a captioned reference, or overflow. A random attempt rate therefore says little about delivered evidence. Check slot availability, assignment, survival and OCR separation in sequence. Generate a family of reference conventions coupling booking shape, potential relation to the bill number, slot and caption presentation. Retain blank-heading negatives and explicit equal-number positives. The real and donor proportions differ materially, so neither should become an unconditional training quota.

## Two useful controls

**Issue and on-board dates.** Both dates are present for 113/160 V8.3 and 103/149 real. The dates agree in only 52/113 V8.3, compared with 85/103 real, 33/43 anchors, 332/446 native donor candidates and 54/107 V8.2. No V8.3 lag exceeds four days, versus five real rows and five anchors. The sampler at lines 2918–2925 chooses equality half the time and otherwise a one-to-four-day delay. Lines 3178–3187 separately calibrate the presence of the dates. Extra distinct dates can be useful challenges. Report their contribution separately and review any real long-tail cases before using them to calibrate a date law.

**Title and bill evidence.** V8.3 had 120 ordinary bills, 28 waybills, 10 multimodal, one house and one master. The real panel had 117, 27, five, zero and zero. All V8.3 waybills were non-negotiable, and every negotiable target had an order phrase somewhere in OCR. The latter is a weak check because the policy requires the consignee context. Seven V8.3 covers, seven real and 15 V8.2 lacked even a broad upper-cover cue for bill, waybill, lading, multimodal or the named standard forms. Three of 157 V8.3 primary bill numbers were absent as compact matches on the cover and present later, versus one of 147 real. On the synthetic scan ending 00014, visual inspection confirmed no title banner or primary bill number on the cover. The cover has a waybill clause and a later sheet supplies explicit class and number evidence. Check all pages before flagging an invalid label. The title emitter at flow_v8/clerk.py lines 4708–4723 runs on a document_title region and ignores the fit result returned by renderer.py lines 1912–1940. This warrants a trace of missing slots versus failed fitting versus OCR loss, without attributing this specific case to a failed fit.

The governing R35 distinctions appear in src/document_ocr/labeling_agents/r35_validation_gold.py lines 1245–1268. A title naming multimodal transport as an option on an ordinary bill does not alone identify a multimodal transport document. Equal booking and bill values require explicit booking evidence. Calibration should preserve these distinctions. No row above establishes an extractor score change.
