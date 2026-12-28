# Which realism defects can a local change fix?

28 December 2026 · [Experiments and counters](signals.json) · [Panel](panel.md) · [Classifier transfer](transfer.md) · [Source and function audit](stationery.md)

## More fields can mean more copies of the same question

The first count of repeated generic captions missed a large family of repeats. I extended it to **every** role. Two separate regions must have the same role and the same complete static words after removing punctuation and whitespace and ignoring case. I required alphabetic text. For synthetic data I inspected the blank vector, then required exact equality to the concatenated normalized blank OCR in each box. Separately I checked that the normalized heading appears in each filled OCR box's text. I joined OCR to rectangles by centers in native order. On real pages I used the [original static line associations](stationery.md), excluding unresolved regions and requiring all lines to have at least .95 recognition confidence. Roles can be uncertain, and OCR can obscure true repetitions. A repeated word inside one region is outside this test.

| Population | Pages with ≥2 printed fields of some same role | Same role and identical text | Excluding logos and bill number | Identical on dense pages |
|---|---:|---:|---:|---:|
| Real training | 1,300/1,564 | 103/1,564 | 24/1,564 | 64/332 |
| Real validation | 75/94 | 5/94 | 3/94 | 2/40 |
| Control | 116/150 | 72/150 | 70/150 | 17/18 |
| Depth | 120/150 | 81/150 | 79/150 | 29/30 |
| Local | 120/150 | 81/150 | 80/150 | 29/30 |

Density in this table is the actual size of the form. Of the 30 requests for dense forms, control supplies 14 dense ones and a total of 18 dense outputs across *all* requests. Repetition predates explicit count control. It becomes particularly visible when the new decoder successfully delivers the large templates. Only 6/332 dense real training forms have such a repeat outside logos or the bill number. Dropping confidence and unresolved-line restrictions on the source readings gives 106/1,564 and 8/94 overall, 67/332 and 5/40 dense. The 94 validation forms here are **structure** controls and differ from the 149 KIE evaluation documents.

On all three synthetic arms the page-level repeat count survived **both** OCR tests. There are also ordinary recognition losses. Only 3,882/3,944, 3,858/3,945 and 3,867/3,961 complete alphabetic static regions matched as substrings in filled OCR. Matching at least one pair on a page suffices. A separate replay rejoined OCR in native order, discarding any recognition whose center belongs to zero or multiple field rectangles. It independently reproduced 72 / 81 / 81 affected covers and 17 / 29 / 29 among the actual dense outputs. This check is insensitive to punctuation, case, and the precise location of a value relative to its heading within a field.

| Identical pair among pages with repeated printed role | Real training | Control | Depth | Local |
|---|---:|---:|---:|---:|
| Signature | 7/253 | 22/28 | 30/37 | 29/36 |
| Freight payable | 0/156 | 12/14 | 15/16 | 16/16 |
| Other reference | 1/250 | 20/20 | 20/23 | 16/21 |
| Other routing | 0/135 | 19/20 | 14/18 | 16/21 |
| Carrier receipt | 0/28 | 5/6 | 11/13 | 8/12 |
| Shipped-on-board stamp | 0/3 | 1/2 | 11/13 | 14/15 |

High rates even **conditional on the role repeating** implicate the meaning given to each occurrence and its printed treatment. Repeated roles themselves occur on many genuine forms. A signature might be for the carrier, local agent or a separate acknowledgement. A route field might concern the inland leg, terminal or transfer location. Recover these functions and test whether the named owner, available space, printed text and eventual entry agree. A synonym for the same generic reference prompt can conceal a measurement symptom without giving the writer a usable field.

Of the Gate 0 passes, 55/122, 61/116 and 63/115 still have at least one exact same-role repeat. Among admissions also matching requested density and exact sheet count, the counts are 25/57, 43/77 and 44/80. Imposing a blanket veto would leave 32 / 34 / 36. Among the 16 dense Depth cases meeting all three conditions, it would leave **one**. This diagnoses the danger of filtering to fix a generation defect. There are legitimate repetitions. Preserve their purpose, links, location and treatment instead of deleting evidence or collapsing all repeated roles.

### Can ordinary selection avoid this?

The earlier [two-proposal trial](../r38-stage-c/placement.md) saved final ledgers even where it retained only the selected vector bundle. The archive cannot support a complete both-proposal comparison of actual captions. I therefore recomputed an optimistic selection bound on what was observed for each alternative. Each column allows a different perfect chooser. Only already printable, conserved, contradiction-free and correctly sized packets count. Extra here means an extra rider, distinct from the fresh panel's exact sheet-count equality.

| Selected → best of two for that condition | Control, 255 | Depth, 765 | Owners, 765 |
|---|---:|---:|---:|
| Correct size and usable | 171 → 188 | 692 → 692 | 705 → 708 |
| Also no extra rider | 130 → 149 | 494 → 517 | 494 → 529 |
| Also at most one page-number slot, any rider count | 167 → 185 | 661 → 679 | 649 → 688 |
| No extra rider and at most one page-number slot | 127 → 145 | 471 → 503 | 452 → 509 |
| Delivery-agent field, any rider count | 52 → 85 | 244 → 342 | 245 → 334 |

These [bounds](qualification.json) leave room for demand-aware choice, particularly where a specific field is genuinely needed. They cannot establish that the alternative is equally good elsewhere. Always selecting an agent field would skew the mix. For Depth, 248 of 765 requests lack even one proposal combining the basic delivered outcome and no extra rider. A better chooser over the existing pair cannot repair that.

## Why G3 misses

The bank contains 210/500 editions with a multimodal note. The [footer logic](../../src/document_ocr/synthesis/flow_v8/clerk.py#L6144) looks for starred pre-carriage, receipt, delivery or final-destination headings. It starts the footer 2.6 points below the frame, stops at normalized .994, caps height at 13 points and requires six usable points. If the note cannot be bound, the corresponding stars are removed to prevent a false qualification.

| Stage, all 150 | Control | Depth | Local |
|---|---:|---:|---:|
| Selected profile offers the note | 44 | 51 | 50 |
| Some actual route role has a marked full or compact heading available | 43 | 47 | 45 |
| Marked route and footer both printed | 34 | 35 | 31 |
| Compatible offers lost with under six usable points | 9 | 12 | 14 |
| Remaining offers lost with adequate margin | 0 | 0 | 0 |
| Upper star observed in blank OCR | 34 | 35 | 31 |
| Upper star observed in filled OCR | 33 | 35 | 31 |
| Upper star among accepted covers | 28/122 | 25/116 | 24/115 |

I replayed each of the 35 lost notes in isolation, using the same actual frame width, page dimensions, caption font, nominal and minimum size and the production text fitter. All fit in the intended 13-point band. This is a feasibility result. A new allocated footer may affect body height, child cuts, spill, later assignment and OCR. No new complete page received credit. The current 43/150 compatible offers in control are already below the 45 needed for 30% on raw pages. There are two separate decisions, which edition is selected and whether the physical form is compatible with it.

The safe remedy is to include the *need* for that note and measured minimum height before selecting or placing the frame. Retain the current safeguard when the note cannot be printed. Do not scatter stars as a frequency adjustment. Among 56 Val + Ext covers with upper stars only 37 have an explicit routing-related substring in at least one marked line. Ten contain runs of at least three digits in marked text but none of those routing substrings. Among 243 such historical training covers the corresponding counts are 171 and 37. These are coarse lexical observations that cannot determine meaning. Some real marks belong to entered text or other notes. G3 also measures other punctuation and optional numbering. On the Depth panel all 35 raw upper stars survived OCR, yet only 25 survived selection. Both exposure and downstream attrition matter.

## Why G4 needs more than individually better labels

I reproduced the evaluator's upper text line sequence exactly for the 149 real cases and each scored synthetic population. I removed long regions, the evaluator's excluded phrases and normalized matches to target strings according to the original rules. Real or synthetic value remnants can survive. For a synthetic region to be eligible for a static replacement its normalized text must match an original printed line, have one possible source role and have no matching entry in the appended print lines. These are **in-memory interventions on the diagnostic**, with no real wording exported or made available for generation.

### First control, removing repeated forms

Within the Gate 0 admissions I drew 50 covers without replacement, repeated 50 times, comparing against the full 149 real cases with the original evaluator. Panels are independently sampled, with the same fold seeds across treatments.

| Mean G4 AUC | Uniform admissions | Only cases without exact role and heading repeats | Only cases with them |
|---|---:|---:|---:|
| Control | .9828 | .9825 | .9807 |
| Depth | .9809 | .9846 | .9821 |
| Local | .9760 | .9804 | .9771 |

The central 90% resampling ranges for the repeat-free arms start at .9718, .9756 and .9728. Repeated questions remain a real defect even though losing those pages would barely address the language test. This is a comparison of selected groups at equal supply. It is not the causal effect of rewriting the headings.

### Second control, substituting role-compatible words

I drew from the training side of the private high-confidence static observations for the same role. A candidate must have no unresolved line, at least .95 confidence on every line, at most 85 characters, at least one allowed caption word and pass the evaluator's legal filter. These are working observations, with no release of reusable text. The synthetic line positions and other regions remain fixed. The same 10 repetitions and classifier fold seeds are used per arm. “Ordinary” combines specific routing, party and reference fields. Generic, cargo and title fields are excluded from that combined intervention. Generic alone includes every eligible occurrence, even if it is not repeated.

| Accepted population | Baseline | Generic only | Specific routing | Parties | Specific references | Ordinary together | Regions changed together, mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| Earlier A/B 1 | .9885 | .9869 | .9840 | .9887 | .9883 | .9812 | 1,037.5 |
| Earlier A/B 2 | .9898 | .9889 | .9816 | .9847 | .9898 | .9767 | 1,024.5 |
| Fresh control | .9905 | .9906 | .9861 | .9839 | .9910 | .9770 | 992.1 |
| Depth | .9883 | .9870 | .9833 | .9833 | .9896 | .9783 | 896.3 |
| Local | .9863 | .9817 | .9863 | .9831 | .9873 | .9821 | 907.5 |

Even replacing much of the easy-to-identify caption language leaves a large deficit. This test preserves neighboring text and existing segmentation, and the replacement can be out of context. It does not bound a learned edition model. Cargo substitutions were excluded from interpretation because a grouped source header can correspond to several separately recognized target headings.

### Third control, which areas carry the signal?

On the fresh accepted control I grouped the retained upper regions by center height into 0–15%, 15–30% and 30–45%. AUCs for those areas alone were .8976, .9257, .9227. Together, in band order, .9893. Sorting into bands can change bigrams at their boundaries, so use the native-order .9890 for G4 itself. I exchanged whole feature bands for those of random historical training documents, without replacement within a draw. I retained real bands from the same historical page when exchanging two. In 24 repetitions the following are mean AUCs.

| Diagnostic input | Original vocabulary | Caption allowlist |
|---|---:|---:|
| All historical real bands against real 149 | .7274 | .6754 |
| Historical bands independently permuted | .7709 | .7071 |
| All synthetic | .9905 | .9750 |
| Synthetic bands independently permuted | .9906 | .9734 |
| Exchange top band | .9761 | .9534 |
| Exchange middle band | .9508 | .9154 |
| Exchange bottom band | .9408 | .8831 |
| Exchange middle and bottom | .8025 | .7651 |

These swaps change region count, recognized text, ordering, field mix and value remnants simultaneously. They are **localization probes**, unsuitable as generation methods. The strongest single intervention concerns the lower part of the upper mask. Treat the party, routing and cargo transition as a connected area. The [independent held-out classifier](transfer.md) finds strong signatures both within a region and between successive regions. Together these findings point toward coordinated phrasing, layout, use of empty fields, line breaking and OCR segmentation. They do not prove that the correlations *between* all three bands are themselves the dominant discriminator. Permuting synthetic bands scarcely changed the result.

## Why G5 improves

On the raw blank control OCR the mean lowercase count in the 50–75% band is 231.5. Depth gives 334.3 and Local 337.7. The vector specs provide a direct attribution by actual owner ID. Count lowercase characters whose line center falls in the same interval and divide by all 150 covers. The scorer sees OCR regions and can merge or split these lines.

| Vector source | Control | Depth | Local |
|---|---:|---:|---:|
| Entire static band | 230.6 | 333.5 | 334.5 |
| Legal prose plus the first two legal columns | 85.1 | 167.6 | 186.3 |
| Cargo canvas | 98.7 | 106.7 | 100.2 |
| Other static box | 18.5 | 28.1 | 20.7 |

For Depth, 82.5 of the 102.8 additional lowercase characters were legal material. For Local the gain from those roles nearly equals the entire net gain. The accepted filled mean of 340.9 for Depth is close to the observed 321.3 on the reference. This improvement is real on the specified measure. It is weak evidence about the layout of goods, numbers or clause ownership. Measure the components separately before changing the volume of prose.

Private replay scripts under the qualification directory are `choose.py`, `aster.py`, `spot.py`, `dups.py`, `filled.py`, `independent.py`, `left.py`, `substitution.py` and `band.py`. The two heading audits and the independent follow-up use identical page counts and agree on the repeat totals. No persistent real text or ledger was changed. The [aggregate file](signals.json) contains the detailed role counts, conditioning breakdowns, average interventions and resampling ranges.
