# Reverse KIE and Track A as sources for a blank form bank

The useful asset is a set of paired source observations. The stored “blanks” are reconstructions of specific filled bills with some of the original text still attached. Keep the 29 GEPA cases as a historical reproduction check. Start reusable assets upstream of the projection. No model calls, rendering, training or new data release were involved in this check.

## Which benchmark actually ran

I joined `data/corpora/clerk_v2_reverse_kie_260/projected_splits.jsonl`, `r35_targets_cache.jsonl` and `reverse_kie_dataset_260.jsonl` by PDF id. The 260 projections include 251 records with cached targets. All 251 retain exactly the same geometry, inferred persona, isolation group, split, plan and plan statistics as their projection. The nine without cached targets have no final record. The saved files alone do not establish why extraction failed. [Stage 2.0 assembly](../../scripts/clerk_v2_stage20_build_dataset.py#L624) writes records with targets even when the automatic comparison between reconstructed plan and extracted target fails. Only 39/251 pass that full comparison. This says little by itself about blank quality.

The [projector](../../src/document_ocr/synthesis/flow_v8/clerk_v2/real_projector.py#L1165) samples the earlier train pool with entered shipper and consignee, cargo records and at least 15 clerk lines. The final split is 118 train, 31 GEPA validation, 25 development and 77 test. [Track A](../../scripts/clerk_v2_stage23_certify.py#L779) takes the first requested test cases at fact recall ≥0.85 in file order. I reconstructed this order, decoded the numeric case index in each manifest under `artifacts/flow_v8/clerk_v2/cert_stage23/real` and compared the full target dictionary against the corresponding source. All 36 empirical, 26 zero-shot and 29 GEPA rendered targets match exactly. Six of the selected 36 and five of the GEPA 29 pass the full **source plan** comparison.

Thus the benchmark combines projected geometry, source-derived captions, the same source facts and inferred clerk preferences. The summary can even indicate repeat roles inferred from later pages. It measures reconstruction under favorable conditions. It does not isolate a causal layout improvement, generalization to fresh shipments, or legal-page quality. The real path enables real brands and omits the private term set in plan checking. The [original scorer](../../scripts/clerk_v2_stage23_certify.py#L620) subsamples to a common 26 for AUC, giving 0.7927 for GEPA. The [later scoring](../r38-form-decision/step1-cross-reference.json) uses the 29 and reports 0.7813. Both score filled outputs.

## Holdout check against the actual Layer 1 page manifests

I checked the logical first page of each projected PDF in `r38-flow-v7-20261223/dataset-12823/manifest.jsonl`. Its source SHA-256 and isolation group matched all 260 projections. I then joined the first 16 hex digits of SHA-256 over source digest, colon and physical page index against the train and validation page keys of both `dataset_r38_stage_b` and `dataset_r38_stage_c`. Every exact hit has staged role F. Group counts include any page in the isolation group. B and C give identical counts here.

| Source set | Count | Exact train | Exact val | Group train | Group val |
|---|---:|---:|---:|---:|---:|
| Projected | 260 | 186 | 39 | 207 | 42 |
| Final | 251 | 178 | 39 | 198 | 42 |
| Clerk test | 77 | 55 | 15 | 59 | 15 |
| Eligible test | 58 | 40 | 13 | 43 | 13 |
| Selected | 36 | 24 | 9 | 25 | 9 |
| GEPA rendered | 29 | 19 | 7 | 20 | 7 |

The 260 projections have distinct isolation groups. The GEPA sources share zero such groups with reverse train. The name “unseen carriers” still needs qualification. After uppercasing and retaining ASCII alphanumerics, 8/24 nonempty extracted carrier names on GEPA documents also occur in reverse train, and 17/63 on the entire test set. Carrier, issuer and form family can differ. Design identity still requires separate verification. For a held-out evaluation use the union of all training uses and deduplicate issuer and form relatives. An old train designation can coexist with a newer Layer 1 validation designation.

## What survives projection

The [projection](../../src/document_ocr/synthesis/flow_v8/clerk_v2/real_projector.py#L548) gives normalized region rectangles, proposed roles, borders and OCR-derived text extents, cargo and freight structure, and a summary of writable space. It sets width to 595.28 points. It selects the largest cargo canvas and first freight area. Keep those candidate observations and source links. Reconstruct the physical and semantic evidence independently for production.

* Across 251 covers there are 7,314 proposed cells, 7,296 projected, 13,662 regional static spans and 71 additional outer spans on 47 covers. All proposed cells had canonical boxes and border dictionaries. There were 212 cells with mixed lines and 200 with unresolved lines. The projection takes native static text, estimates mixed-line splits by string length and admits unclaimed OCR near the top 12% or bottom 10%. The [executor](../../src/document_ocr/synthesis/flow_v8/clerk_v2/executor.py#L1516) fits those strings using inferred type sizes and drops overlapping static lines in order.
* 640 projected cells have no static span. Of 5,876 fillable cells, 435 lack one, spread over 192 covers. This includes 10 shipper, four consignee, five notify and seven B/L number cells. A missing span may indicate a legitimately uncaptioned area. The GEPA subset has 49/688 across 22 covers. Require a disposition for each, such as deliberately open, graphic, fused text or missed caption.
* 29 covers lack proposed cargo columns and receive a single generic description column. 21 lack proposed document type and receive the generic B/L class. The corresponding counts on GEPA are two and one. Store unknowns separately from verified single columns and verified generic titles.
* No projected boxes have nonpositive extent. On 104/251 covers and 13/29 GEPA covers at least one pair intersects by more than 0.002 in each normalized dimension. This screen allows tiny rounding differences. Some pairs can represent nesting or shared header areas. Determine which are legitimate before attempting geometric repairs.
* Matching each projected region identifier and side to its source, 476 missing border weights become `none`, including 46 on the GEPA subset. All 476 change in exactly that direction under [border mapping](../../src/document_ocr/synthesis/flow_v8/clerk_v2/real_projector.py#L253). Missing measured weight does not establish an open boundary. Retain the presence and confidence of the rule separately.

## Redaction and private reuse

All 251 first-page source manifest records have both `caption_reuse_approved` and `clerk_approved` false. None of the 7,314 source cells had populated `sanitized_static_texts`. A separate internal benchmark is legitimate evidence about performance. These flags give no basis for treating the text as approved for reuse.

I screened each regional or outer static span separately against the supplied target after uppercasing and stripping everything outside ASCII letters and digits. I required at least eight characters and a digit for bill numbers, booking numbers, equipment identifiers and seal numbers. No exact such match was found. This screen misses broken lines, OCR alterations, short values and facts outside the target. For full names of at least ten normalized characters, 128 covers have a regional carrier match and one has an outer carrier match. Eight covers have a party match, all in brand, carrier header, title or legal roles. These may be genuine shared company names. They do not prove that private shipment entries were retained. A simple email pattern with a local part, domain and suffix of at least two letters occurs on 27 covers. The 29 GEPA cases contain 16 regional carrier hits, one party hit and two with email patterns. Even restricting to summary region captions leaves 67 carrier and one party match across 251.

A reusable private asset needs fresh identifiers, approved generic labels and new issuer identity throughout, including legal text, contacts, side notes, column captions, summary and rendered content. Retain measured text extent, style, function and association even when wording must be replaced. Check the resulting blank independently of the source target. Never hand a filled source plan or the original inferred persona to an evaluator intended to test filling unseen shipments.

## What happens off the cover

The 251 source manifests account for 407 pages, comprising 251 F, 110 R and 46 L. Binding each proposal via `native_ref.sha256` and `native_ref.page_index`, 40 L are proposed as legal terms, five as hybrid riders and one has no proposal role. Fourteen R carry a cover proposal. One F carries a hybrid proposal. These disagreements require review before correction.

[Projection](../../src/document_ocr/synthesis/flow_v8/clerk_v2/real_projector.py#L855) omits all 40 later pages proposed as legal terms. The 367 remaining OCR pages include 116 after the first, with 56 continuation, 43 hybrid, 14 cover and three unspecified rider labels. Only the first gets serialized geometry. Later pages contribute OCR and repeat-role hints. The summary sets rider support true even for the 154 single-page records and supplies default roles when none were observed.

GEPA's 29 source bundles have 44 source pages. Six legal pages are omitted, leaving 20 one-page and nine two-page projected records. Fifteen singles remain single, five acquire a second page, three pairs collapse to singles and six pairs remain pairs. The renderer produces 40 pages. No paired secondary blank geometry was supplied. A separate secondary-page compiler must retain actual parent references, page identity, static structure and repeat functions, with terms distinct from entries.

## Practical reuse test

1. Freeze Track A and its exact selection order for historical replay. Reserve cross-system holdouts before building any assets. Record design-family similarities, exact duplicates and ambiguous relatives independently.
2. Build candidate covers from source observations in permitted groups. Audit borders, captions, fused text, links and defaults. Strip all original text except explicitly cleared generic language. Compare reconstructed and sanitized blank variants on the same permitted forms to measure the cost of sanitization.
3. For each admitted design, test several compatible fresh shipments, varying lengths and list sizes independently of the source. Compare against generated designs with the same targets, planner, rendering, capture, OCR and acceptance accounting. Report failures per attempted form, cover comparisons on shared successes and secondary performance separately. A usable bank requires demonstrated support for new content and repeatable recovery of evidence after OCR.

The counts are asset and overlap diagnostics. They establish neither a count of exportable designs nor a forecast of downstream extraction performance.
