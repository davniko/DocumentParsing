# Do printed conventions belong to the whole form?

## Scope and finding

I tested the assignment of the existing 500 editions to layouts. The current [selector](../../src/document_ocr/synthesis/flow_v8/stationery.py) respects branding, issuer continuity and document family. For a named issuer its choice is independent of the actual pattern of fields and available space. This matters because the **other boxes on a real form predict its caption conventions almost as well as the entire form does**. Assigning a compatible edition is worth testing before changes to shipment entry. There are also important limits to what selecting among current profiles can achieve.

All real data here comes from the Flow V8.3 training partition. No extractor validation or extension records were used. This is a private diagnostic. It grants no right to reuse any OCR string and does not change the release or the production pipeline.

## Observations and controls

The [compiler](../../src/document_ocr/synthesis/flow_v8/compiler.py) produced 1,564 training covers in 1,413 shipment split groups, 296 isolation groups and 312 coarse visual clusters. I matched every cover to the received proposal by its page key, checked the proposal digest and native addresses, and verified the source, logical and physical indices and raster digest. The train file SHA-256 starts with `c35852c8eef9`. The controls use the pre-existing train split, including 422 expansion covers.

I measured the first OCR line designated static within a cell, requiring an unambiguous single occurrence of its role on the page, the same V2 semantic role, no explicit reader role conflict, confidence at least 0.95 and 3–100 characters containing a letter. I did not use mixed-line spans, declared entered lines, shipment values or raw captions as predictor features. A corroborated role does not certify the text as static. A line can be truncated, misread, wrapped, misassigned or a different part of a heading. Coverage is 7,346 observations on 1,333 covers. The other 231 supply no outcome for this test.

Each observation is ten binary indicators. These describe all-uppercase case, final colon, leading number, brackets or parentheses, asterisk, at least three, six or ten alphabetic words, the token No or Nos and a clause/article/note/condition cue. **All ten must match**. Nothing in that score tests the exact wording, the printed value or semantic correctness. The ten roles were shipper, consignee, notify, place of receipt, vessel/voyage, place of delivery, document number, originals count, freight payable and first cargo header. Obvious low-variance roles such as loading and discharge captions were excluded. The outcome measures sensitivity on that subset.

For each query I excluded the same shipment split group. Stress tests excluded the whole isolation group too. The largest isolation group alone covers 902 pages, so this is deliberately severe. For each reference role one deterministic first representative per distinct eligible shipment group voted. Modes use all best-matching groups. Neighbor methods use five distinct groups with ties settled by eligible prevalence. The coarse visual comparison uses the [existing 16×16 box-outline representation](../../src/document_ocr/synthesis/flow_v8/compiler.py#L781). The role representation uses counts capped at two and divided by two, and optionally the four mean box coordinates centered at 0.5. Missing roles have zero features. I used squared Euclidean distance across the 46 proposal roles occurring at least 100 times in training. The role list is fixed across all diagnostic folds. This is an analysis of existing role inference, which may itself use the printed caption.

| Prediction method | Exclude shipment | Exclude isolation group |
|---|---:|---:|
| Global mode per role | 31.1% | 12.1% |
| Mode by best match on proposed document type, tier and form style | 48.5% | 15.1% |
| Existing visual cluster mode | 69.8% | 14.3% |
| Five nearest outline grids | 74.4% | 17.0% |
| Five nearest role inventories | 81.9% | 47.6% |
| Role inventory and geometry | 84.7% | 57.1% |
| Same, dropping the predicted role and its coordinates entirely | 84.5% | 56.8% |
| Predicted role and coordinates alone | 74.4% | 22.3% |

Removing the uppercase component still gave 86.1% and 63.1% for the joint layout. Equal weighting of the 239 isolation groups represented among measured outcomes yielded 63.7% and 58.3% for the ten-indicator joint prediction. Much of the apparent ease of the original task comes from large repeated families.

I separately detected one operator-name proxy in proposed static brand, signature and carrier header regions on 817 covers. The screen required a unique match to normalized tokens for major lines from the [local operator crosswalk](../../scripts/r38_refine/principal.py), with OCR confidence at least 0.90. This includes trade names, so this is a branding proxy. Legal issuer identity remains unverified. Nine proxies were detected. On 3,646 measured outcomes the operator plus document type mode scored 90.5% and roles plus position scored 91.0%. Removing every reference with the same detected operator lowered the latter to 30.4%. Undetected members may remain and the operator mix is concentrated. Strong interpolation on familiar families cannot stand in for unseen-issuer performance.

## Does the stock bank have the necessary variants?

This second test omits cargo headers because an assembled table and a single profile caption are different objects. It keeps only proposed MBL, HBL and SWB covers with at least four of the remaining nine observations, yielding 953 covers and 5,265 outcomes. Candidate profiles respect SWB versus bill. I deliberately permit any branding and tier for this capacity calculation. Neighbors must match that instrument family. Each role uses its five nearest different reference shipment groups, choosing the closest variant per group. Only the available role set and geometry enter the vote. The held caption outcomes are used only for scoring and the explicit oracles.

| Method | Exact code matches |
|---|---:|
| Uniform eligible full caption, expectation | 11.2% |
| Select one complete profile by summed neighbor votes for its full captions | 51.9% |
| Oracle best single full profile after seeing answers | 57.2% |
| Oracle freely select a different profile for each full role | 66.7% |
| Oracle best one profile, full or compact independently by role | 63.4% |
| Oracle mix all eligible profiles and both lengths independently | 70.1% |
| Predict the style indicators directly from neighbors | 84.9% |

A uniform draw here is a diagnostics baseline. It is not the measured behavior of the issuer-keyed selector. The oracles compare complete stored labels to first observed lines. They do not bound the capabilities of an actual renderer that can wrap or recase text. The broadest oracle found the matching code for only 36.9% of 601 place-of-delivery readings, 49.4% of 810 receipt readings and 59.3% of 339 vessel/voyage readings, versus 93.1% of 481 document-number and 94.0% of 218 freight-payable headings. Inspect these routing cells at full-block level before inventing additional vocabulary. Wrapping can turn a long heading into a short first line.

The 5-of-5 neighbor consensus covered 3,462 readings with 97.2% accuracy in this subset. With isolation groups withheld the same test covered 787 readings at 64.7%. In the smaller issuer-proxy subset the unanimous vote was right on 97.6% of 2,413 ordinary readings but only 37.7% of 467 same-issuer-excluded readings. Do not equate unanimity with independent confirmation or use it as a production clearance rule.

## Paired Clerk experiment

I took the two previously generated panels with the [revised bank](../r38-stationery-fixes-20261227/donors.md), SHA-256 starting `30800c48464e`. Of the 149 fresh and 150 earlier generated packets, 138 in each had an explicit B/L or SWB type and four or more singly occurring eligible roles. No acceptance or OCR criterion was applied. I recomputed the [Clerk](../../src/document_ocr/synthesis/flow_v8/clerk.py) result using the fixed packet, scenario, metadata, seed and no extra riders. Every baseline blank cover reproduced exactly. The fixed page budget explains why some of these test bundles do not conserve.

For each panel I grouped requests by normalized named issuer and SWB flag. Anonymous requests remained separate. I held their original carrier tier and instrument family fixed. I calculated the sum of the five-neighbor votes for full captions available in each stock profile and performed maximum-weight assignment across issuer groups. The one-group limit permits one edition per issuer group and reserves that edition for the group. The two-group limit lets different groups share an edition. Existing repeated occurrences of a named issuer still share a form within each panel. Future production would need a persistent registry across batches.

The following measure compares the first line actually emitted on the blank vector cover with each of the five training neighbors. Missing lines count as zero. The denominators are 1,039 × 5 and 1,045 × 5 votes. This is a deliberately optimized measure of agreement with observed conventions. It cannot serve as an independent realism score.

| Selection | Fresh agreement | Earlier agreement | Distinct editions, fresh / earlier | Conserved, fresh / earlier |
|---|---:|---:|---:|---:|
| Current issuer selection | 13.7% | 12.8% | 117 / 115 | 101 / 100 |
| One issuer group per edition | 37.3% | 37.4% | 135 / 131 | 101 / 101 |
| Up to two groups per edition | 39.7% | 39.1% | 86 / 84 | 101 / 101 |

**Control for optimizing the test.** I reran assignment with no scoring contribution from notify, document number or place of delivery. Only the six remaining roles could influence edition choice. On those three omitted roles alone, the one-group assignment moved from 284/1,980 to 509/1,980 votes on the fresh panel (14.3% to 25.7%), and from 314/2,020 to 499/2,020 on the earlier panel (15.5% to 24.7%). The same layout still defines the reference neighborhood. This is encouraging evidence of joint variation across roles despite the fairly low absolute agreement. It is not a new held-out real-document validation. An edition change can also affect the space available to entries, administrative fillers, clauses and the downstream gate. This test performed no rasterization, OCR, profile acceptance or extractor training.

## What to try and what to avoid

1. Preserve issuer and instrument compatibility as hard constraints. Score an edition against the **whole** expected layout and the actual available widths, taking compact labels and physical line breaks into account. Use several plausible assignments while controlling concentration, persisting issuer choices and measuring diversity. The unrestricted full-caption reranker chose only 91 editions across the 953 real covers, with one edition chosen 178 times. Its score alone is not a safe optimization target.
2. Learn or author additional compatible **sets** of routing, reference and party headings only after separating physical line wrapping from missing conventions. The first-line indicators are an aggregate guide. They do not provide safe wording or authorize copying donor text. A qualitative audit should verify the complete prompt, field ownership, titles, references and rights of use. Keep the existing independent entry and evidence checks.
3. For an unseen family, use broader conditional distributions or request another compatible layout. Avoid treating a frequently repeated carrier as a universal template. The scarce resource is independent form families with corroborated heading and fit behavior. Counting thousands of correlated lines exaggerates that support. Validate on withheld issuers and underrepresented forms, preserve the original scenario and page demand, and include all rejected requests. Measure actual blank and populated OCR, semantic scope and extractor-facing evidence separately.

Private replay scripts in `r38-preclerk-20261227/family` are `prep.py` (source and address checks), `ops.py` (name proxy), `run.py` and `controls.py` (predictability), `rerank.py` (inventory limits), `paired.py` and `withheld.py` (fixed-layout assignment intervention). They read the original training and local diagnostic artifacts. No source OCR, real name list or shipment example is included in this appendix.
