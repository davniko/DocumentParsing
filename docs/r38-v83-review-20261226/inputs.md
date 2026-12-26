# The extractor's view of V8.3

## Which improvement survives a fair comparison?

I reconstructed the native Paddle order, T5Gemma tokenizer and [spatial token inputs](../../src/document_ocr/training/spatial_alignment.py) for all 309 accepted screen rows. I separately replayed all 149 real references, 400 earlier real controls outside the 200-bank selection and 1,488 refreshed donor rows. Each full descriptor matched the stored descriptor at NumPy default `allclose` tolerance. For archived C and D I used the same previously validated arrays. The [training-file audit](decode.md) separately covers stricter input checks, including clipping in D. These are measurements of actual inputs and summaries of them. They do not measure learned hidden states, generalization, document-level precision or attainable F1.

I kept the [previous estimator](../r38-baseline-build-20261226/observations.md) fixed. For clarity, these are its operations.

1. For each bill select tokens from OCR regions, roles 3 through 6. Compute square-root frequencies over locations of interpolated token centers in an 8 × 8 grid, log region dimensions in a 12 × 12 grid, reading transitions, token roles and six token shapes by location or role. Keep page one distinct from later pages. The latter are pooled. Geometry combines centers with dimensions. Order combines changes in x and y, same-line status and region roles. Shape combines token class by location and by role. Lexical identity, exact reading sequences and the identities of later pages are missing from this representation.
2. Normalize each view and use cosine similarity. For each real reference its threshold is its third closest **other** real bill among all 149. Count coverage if any sampled candidate is strictly closer. This measures how many observed real neighborhoods are reached at equal supply. It gives no penalty for implausible outliers unneeded by those neighborhoods. It requires separate precision and evidence checks.
3. Draw without replacement within page strata 1, 2 and 3+ crossed with 0, 1 and 2+ equipment IDs. Take the minimum availability across all eight sources in every stratum. Per draw that gives **10, 6, 2 / 5, 27, 20 / 0, 14, 19** for 103 total. The strata govern supply. Hits can come from any sampled stratum. Repeat 300 times with NumPy default RNG seed 20261226, in order real, C, D, V8.2, V8.3, donor, donor without direct, historical. A different source order changes which records receive the same random draws. Compare results using the same denominator. The newer five-source report uses 108, and earlier full-population measurements use 148.

Each cell below is the median across those draws, expressed as a percentage of the real draw. All historical controls can share conventions or carriers with the panel. They are empirical comparisons, with no universal performance ceiling.

| Cover | Geometry | Order | Shape | Centers | Dimensions |
|---|---:|---:|---:|---:|---:|
| C, Phase 5 | 36.89 | 54.37 | 19.42 | 29.13 | 64.08 |
| D, V8.1 | 33.01 | 54.37 | 17.48 | 23.79 | 62.14 |
| V8.2 | 32.04 | 52.43 | 15.53 | 25.24 | 51.46 |
| V8.3 | **35.92** | **58.25** | **16.50** | **26.21** | **50.49** |
| Refreshed donor arm | 58.25 | 64.08 | 56.31 | 66.99 | 50.49 |
| Excluding all 53 direct records | 56.31 | 62.14 | 54.37 | 66.99 | 48.54 |
| Other historical real | 75.73 | 78.64 | 80.58 | 81.55 | 75.73 |

| Full packet | Geometry | Order | Shape | Centers | Dimensions |
|---|---:|---:|---:|---:|---:|
| C | 47.09 | 52.43 | 19.90 | 29.13 | 66.02 |
| D | 44.66 | 53.40 | 17.48 | 27.18 | 63.11 |
| V8.2 | 44.66 | 50.49 | 21.36 | 24.27 | 64.08 |
| V8.3 | **36.89** | **50.49** | **19.42** | **29.13** | **60.19** |
| Refreshed donor arm | 55.34 | 55.34 | 46.60 | 59.22 | 48.54 |
| Excluding direct | 54.37 | 55.34 | 45.63 | 59.22 | 48.54 |
| Other historical real | 74.76 | 74.76 | 69.90 | 70.87 | 73.79 |

Median cover tokens in the same draws are 1,247 real, 942 C, 977 V8.2, 1,029 V8.3 and 1,514 donor. Median cover regions are 112, 98, 98, 107 and 123 respectively. The donor arm is also visibly different from real. Its advantage in the joint token and position view survives removing the 53 direct bills. In the **shape by location only** component, V8.3 reaches 14.56% versus 59.22% donor. In **shape by region role only**, the same comparison is 39.81% versus 50.49%. Position and local content together deserve more attention than the overall fraction of number-like tokens.

## The same 133 requests

Take every request admitted in both versions and all 149 real references. No random supply draw here. The underlying goods and equipment agree. Page counts, booking strings and alignment edits can change. Coverage counts refer to real references reached.

| View | V8.2 | V8.3 | Newly reached | Lost |
|---|---:|---:|---:|---:|
| Cover order | 84 | 99 | 24 | 9 |
| Cover geometry | 58 | 64 | 18 | 12 |
| Cover shape | 28 | 37 | 14 | 5 |
| Cover centers | 48 | 45 | 11 | 14 |
| Cover dimensions | 87 | 87 | 20 | 20 |
| Packet order | 74 | 78 | 22 | 18 |
| Packet geometry | 66 | 49 | 10 | 27 |
| Packet shape | 33 | 35 | 16 | 14 |
| Packet centers | 43 | 43 | 17 | 17 |
| Packet dimensions | 89 | 80 | 15 | 24 |

Use the differences cautiously. The cover geometry change depends on radius. Using the first, third, fifth and tenth real neighbor gives 21→26, 58→64, 98→88, 134→134. Packet geometry moves down at all four radii, 22→17, 66→49, 100→89, 134→126. Resampling 100 of the same 133 IDs together 500 times at third-neighbor radius gives a 5th–95th percentile range of **−20 to −7 references** for packet geometry, median −13. This measures sensitivity to supply, with the same real panel throughout. It is not a population confidence interval.

### What changes in later pages?

In 111 of 133 paired cases the count of riders and legal backs stayed fixed. Of the rest, 15 lost a rider, one lost two and six gained one. No common ID changed its number of legal backs. Equal counts do not guarantee identical content. On the 111 alone geometry moves 54→45 full versus 48→55 cover. I decomposed each full geometry vector into the conditional cover histogram, conditional later-page histogram and relative region-token mass. Splicing the observed components of the same IDs in descriptor space gives this diagnostic.

| Cover | Later pages | Token mass split | Real packet neighborhoods reached |
|---|---|---|---:|
| Old | Old | Old | 54 |
| New | Old | Old | 56 |
| Old | New | Old | 50 |
| New | New | Old | 45 |
| Old | Old | New | 53 |
| New | New | New | 45 |

This is a numerical decomposition, with no claim that a physically rendered version of a splice exists. Among the 57 stable packets with riders and no legal back, conditional later-page coverage alone actually **improves from 32 to 38 of the 89 multipage real references**. In the 42 stable packets with legal pages it instead falls 33→25. Those groups have different content. A blanket rollback of the compact rider would be premature.

### The two kinds of later pages were mixed in the audits

The [page detector](../../src/document_ocr/synthesis/flow_v8/evidence_gate.py#L305) recognizes only certain headings or at least six specific clause matches in a long page. I reconstructed page roles from the [packet ordering](../../src/document_ocr/synthesis/flow_v8/packets.py#L116), final page count, legal count and duplex flag. It identifies 59/68 V8.2 and 57/72 V8.3 legal backs, with zero synthetic riders called legal. All 15 missed V8.3 pages have only two to five keyword hits despite 5,980–12,612 joined OCR characters. I substituted the known role in an isolated evidence replay on the accepted targets. The 160 V8.3 and 149 V8.2 originals still passed. The measurement bug is demonstrated. This test found no fresh false admission from that bug.

* V8.3 has **137 actual rider pages**, versus 152 in the heuristic count. End markers are 2/137, down from 21/140. The pitch statistic still moves 4.93%→3.04% against 2.91% real. Only **39, 45 and 29 pages**, respectively, had qualifying equipment-row distances. The duplicate numbered freight/charges/lien heading flag is 18/68→4/72 on known legal pages. Different clauses can legitimately share those keywords.
* On real Val and Ext the detector flags eight pages. I inspected the headings and clause content of all very long later pages. There is a gap from 4,915 to 17,654 joined characters. Above the gap lie **26 apparent dedicated terms pages in 22 Ext bills**, all lacking matches to their own normalized bill number and equipment IDs. The 18 additional candidates include definitions, carrier liability and contract conditions in different heading formats, including badly degraded OCR. I used this as a sensitivity panel. It is not certified page truth, and a length cutoff would be unsafe in production. Shorter continuations can also carry legal paragraphs beside shipment evidence.
* The 26 pages account for 152,527 of 399,824 encoder tokens (38.1%), median 6,122 per page. V8.3's known 72 in 56 bills supply 150,820/363,093 (41.5%), about 2,095 per page. The similar pooled shares hide radically different document exposures. Real Val and Ext are particularly different here. Report them separately. Verify whether the deployed packet selection includes reverse sheets before setting a prior.
* Removing the detector's eight real backs and all known synthetic backs **only from the descriptors**, recomputing real radii and keeping every paired request, moves packet geometry from 61 to 55 across versions. Removing the broader 26 instead yields **58→56**. Shape remains 32→32 in the latter control. The original 66→49 packet change depends strongly on legal-page exposure. Its cause cannot all be assigned to rider compaction. These comparisons change both reference and candidate views. Do not remove legal evidence from actual training on this basis.

## Where one-page coverage is lost

The declared CLI option [`--legal-page-rate`](../../scripts/build_flow_v8_stage3_dataset.py#L948) does not flow into [request construction](../../scripts/build_flow_v8_stage3_dataset.py#L218). [Packet generation](../../src/document_ocr/synthesis/flow_v8/packets.py#L354) has independent probabilities for planned sheet count, legal backs and structure. Then Clerk adds and drops riders as needed. I compared `1 + planned_riders + n_legal_pages` to the number actually rendered.

| Population | Planned one page | Finished on one page | Intended one-page cases that gained pages |
|---|---:|---:|---:|
| V8.2 all 184 | 58 | 23 | 35 |
| V8.3 all 184 | 58 | 22 | 36 |
| V8.2 accepted 149 | 47 | 19 | 28 |
| V8.3 accepted 160 | 50 | 20 | 30 |

V8.3 started at 31.5% one-page across requests. It ended at 12.0% before the gate. Selection explains little. Among the 30 retained spillovers, 18 are in cover-only equipment mode, eight have no equipment, three have a genuine split and one is rider-only. A normalized alphanumeric presence screen found a later-only delivery-agent name on five, an equipment number on five, vessel on four, mark on four, booking on three. These overlap in 14 cases. This coarse screen cannot certify fields on the other 16. Log the first actual spill, text-width budget, field role, available alternatives and final destination. A change to container rows alone cannot address all the pressure.

## Reproduction

The audit checkpoint under `~/.local/share/documentparsing/checkpoints/r38-v83-review-20261226/root/` contains `measure.py`, `cover.py`, `pack.py`, `terms.py`, `terms2.py`, `terms3.py`, `causes.py` and outputs. All runs used local CPU and existing pages. The frozen feature definition lives in `r38-realism-and-r34v2-20261226/inputs/view.py` under the same checkpoint parent. The feature work excludes padding, prompt, newline and special roles. Page token totals include these page-level serialization costs. Cross-check [the two training screens](decode.md) before comparing nominal acceptance. The 149 references have already informed development, so these are diagnostic comparisons.
