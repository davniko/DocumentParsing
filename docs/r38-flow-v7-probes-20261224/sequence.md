# What the observed packets can teach a form generator and a clerk

[Return to the layout experiments](../r38-flow-v7-supervision-and-layout-experiments-2026-12-24.md) · [Original audit](../r38-flow-v7-post-training-second-audit-2026-12-24.md)

## Question and method

A carrier can publish a cover, one or more compatible continuation designs, and terms. A particular shipment then uses some subset, possibly with repetitions, replacements or interruptions. The observations identify examples of **use**. Establishing **availability**, **required use** and **prohibition** calls for different evidence.

This is an offline descriptive audit of the 12823 snapshot. The unit is a selected bill start and its ordered primary observations, identified by original source digest and page ordinal, joined through the selected owner. Multiple bill starts can share a file. I verified the summary and input file hashes, unique joins, proposal identity, annotation eligibility, and original loader split. I repeated the aggregate calculations. The final replay reproduced all common results byte-for-byte, took 19.59 seconds and peaked at approximately 792 MiB resident memory on the local CPU. No model was trained, no source text was exported, no permission changed, and no new training artifacts were generated.

The inputs under the R38 Flow V7 corpus are listed with summary digest prefixes for identification.

| Release | Digest prefix | Use |
|---|---|---|
| ml-release-12823-v2 | 4381b27be98e | Full index, issued fields and masks |
| membership | 2035ba66e3b0 | Owner, isolation and shipment groups, sequence flags and exposure |
| extraction-12823 | e184f1f15373 | First-reader region and record proposals, raw later-to-face comparisons, document masks |
| audit-12823 | 7b59eb9d6fb9 | Original page and record link diagnostics |
| observations-12823 | 0a6b04d9c250 | Reconciled packet roles, historical identity and record witnesses |
| invariance_membership | 73a9a15797d1 | Cross-shipment aligned pairs and observed equipment counts |

Only development and known-form bill primaries enter the analysis. Validation below means the existing **internal development** fold selected by `src/document_ocr/synthesis/flow_v7/dataset.py` lines 398–500. No protected final-test examples were used. A release field requires its own observed mask. A role-and-box example requires a semantic role and all four coordinates. A loaded page excludes types-only rows and has at least one fully boxed region following the actual parser. The parser's synthetic staged hint at lines 375–376 assigns R to an unknown later role. I used the original metadata instead. An isolation group is a leakage boundary, not a verified design family.

## Selection and attrition

The 1,924 bills (390 isolation groups) have 3,760 primaries, including 1,373 staged riders (R) and 463 staged legal sheets (L). Development contributes 566 bills in 307 groups, with 166 showing R. Known-form contributes 1,358 in 83, with 938 showing R. One isolation group covers 1,040 bills. There are 408 historical family keys for the 1,435 older starts. None of the 1,924 has a verified form family or verified complete document. The `complete_primary_sequence` flag signifies observable order and primary artwork throughout, as defined in `scripts/r38_refine/membership.py` lines 248–251. It applies to 1,747 bills. The other 177 have non-primary occurrences. Neither this flag nor the count of selected pages proves that all originals or all available sheet types were captured.

| Restriction on all primary observations of a bill | Bills | With staged R | With staged L | With at least two R |
|---|---:|---:|---:|---:|
| Full annotation-lane index | 1,924 | 1,104 | 387 | 208 |
| Every primary issued in V2 | 959 | 360 | 91 | 41 |
| Every primary loaded | 954 | 360 | 91 | 41 |
| Every primary loaded with observed page role | 484 | 52 | 30 | 4 |

Training a packet generator from complete issued sequences alone would select just 52/1,104 observed rider-bearing bills, while keeping 404 single-face bills (two retained packets contain both L and R). A missing or unissued sheet must retain its position and uncertainty. Collapsing the list to the surviving pages would teach false stops and false adjacency.

A control restricted to the 1,747 primary-only packets still retains 282/490 single faces (57.6%) versus 51/1,078 with riders (4.7%). Single faces survive 12.2 times as often. The fraction with riders falls from 61.7% to 14.1% (51/361). Only one such fully role-observed, primary-only rider packet remains on the internal validation side. This bias survives removal of non-primary occurrences.

Raw staged patterns include F (641), FR (699), FRL (162), FRR (162), FL (128) and FLL (51). At least one L precedes an R on 40 packets. Requiring every primary to have a packet-cited role and every R to have matching bill fields leaves 12 such observations. Preserve the observed ordering and investigate these examples before requiring all terms at the end. Staged metadata itself is noisy. Of 463 L pages the raw comparison reader calls 232 hybrid continuations and 24 ordinary continuations, each with a same-shipment claim. Of 1,373 R pages 50 receive a terms reading. These disagreements identify review targets. They cannot establish which side is right.

## Evidence for learning compatible designs

| Primary role | Staged | Issued | Loaded | Loaded with measured page-role control | Training / internal validation with control |
|---|---:|---:|---:|---:|---:|
| Cover | 1,924 | 1,649 | 1,643 | 1,218 | 1,153 / 65 |
| Rider, subtypes combined | 1,373 | 704 | 704 | 249 | 242 / 7 |
| Terms | 463 | 176 | 175 | 88 | 76 / 12 |

Of the 249 controlled riders, 146 are hybrids across 13 isolation groups (132 in one group) and 103 ordinary continuations across 29 groups (68 in one). The 88 controlled terms span 52 groups. At least one exact cargo canvas or equipment schedule box survives on 64 hybrids and 46 ordinary continuations. Only seven controlled hybrids retain exact boxes for all three core party roles. Retaining route and execution areas can establish a hybrid despite missing parties, and missing party supervision cannot establish a stripped continuation. See `scripts/r38_refine/page_resolution.py` lines 292–393. The raw comparison label itself need not equal a locally reconciled issued control.

The single-page and paired evidence must remain distinguishable. The pair reader compares each later sheet against the face. The packet check in `scripts/r38_refine/packet.py` lines 53–195 requires local and paired roles, shipment continuation, and no obvious repeated page for a cited rider. It scores identity separately. Among staged R, 831 have the cited rider role, 398 a subtype dispute, 75 another rider dispute, 60 a conflict and 9 an unresolved reading. A bill-field match alone occurs on 1,093. A proposed historical link in `scripts/r38_refine/verified_packet.py` lines 220–278 requires a supported historical field, observed exclusive literal, no competing ownership or contrary field citation, cited face/rider roles and entered spans at both ends. This extra check only draws past claims from historical training bills. Expansion can lack the historical witness even with sound direct evidence.

| Cover-to-R relationship | Edges | Bills | Isolation groups |
|---|---:|---:|---:|
| Both pages in loader | 620 | 559 | 69 |
| Both in loader with page-role controls | 168 | 164 | 26 |
| Same plus matching bill fields and proposed historical link | 123 | 121 | 20 |
| Same plus primary-only packet and no recorded packet limits | 10 | 10 | 10 |
| Independent of loader, cited face and rider plus matching bill fields | 677 | 578 | 72 |
| Same plus proposed historical link | 448 | 395 | 62 |

Of the 677 direct edges, 194 are in expansion. All 448 satisfying the historical witness come from earlier training material. The 123-edge intersection has 113 known-form links (all restricted) and ten development links. Do not equate history availability with page quality.

The last two rows are a parallel route to prioritize independent review, with 66 and 58 edges respectively in primary-only packets without recorded limits. They do not inherit V2 labels, release privileges or exact geometry. The 123-edge intersection has 83 hybrid and 40 ordinary rider edges. Two ordinary and zero hybrid edges reach internal validation. Both sides load on 137 terms edges. Of these only 46 have both role controls across 44 bills and 30 groups. For generic legal matter the absence of a shared B/L number is expected. The historical witness explicitly excludes terms. Printed family and ordering need their own checks.


The stricter direct packet audit has `sequence_supported` on 302/1,924 bills, including 218 F alone and 46 with R. Only six of the latter have every primary loaded with observed controls. Three supported packets contain an L before a later R. Packet restrictions include boundary review (1,358), non-primary occurrence restrictions (177), competing bill fields (96), non-ocean review (57), previous exposure (11), and reader failure (11). Reasons can overlap. A supported sequence alone grants no permission, identity certification, inventory, copying or record inheritance.

## How much does a face predict?

Two tests separate predictive correlation from identifiability.

**Internal split baseline.** Using the original 2,395/127 page split, I matched each of 90 held-out development covers in 48 isolation groups to the training set's 1,553 covers by Jaccard similarity over the set of exact semantic roles with four observed coordinates. Empty unions receive zero, ties use sorted source and page keys. No rider data, filename features, shipment values or target labels entered the similarity. I compared the closest match, the majority of five closest covers, and the common training answer on whether any staged R, any L, or at least two R were in the corresponding selected packet. The outcome is observed staging, with the disclosure, capture and label errors that entails. Missing box evidence also affects the similarity. These tests describe a practical baseline for this representation. They supply no upper bound for a learned generator.

| Staged outcome | Positives out of 90 | Balanced accuracy, constant | Closest | Five closest | True / false positives, five closest |
|---|---:|---:|---:|---:|---:|
| At least one R | 39 | 50.0% | 51.9% | 62.3% | 18 / 11 |
| At least one L | 17 | 50.0% | 54.9% | 54.0% | 3 / 7 |
| Two or more R | 7 | 50.0% | 49.4% | 50.0% | 0 / 0 |

Balanced accuracy averages sensitivity and specificity. The five-neighbor rule gets 92.2% ordinary accuracy on repeated riders while missing every positive. Restricting both sides to primary-only packets leaves 1,402 training and 83 validation covers. Balanced accuracy is then 62.9%, 59.4% and 50.0% respectively. Role availability and the mix of known-form and development documents differ strongly. The 90 covers are grouped observations with seven repeat positives, too few for narrow generalization claims.

**Registered print contrasts.** I joined first pages of primary-only packets to the prior cross-shipment alignment study. That study preserves lane, split, shipment split footprint and isolation group, requires different shipment groups, the same raw frame, and at least two unique matching OCR and raster landmarks per quadrant. It distinguishes exact repeated print from inferred captions, and compares PDF rules with raster support. Neither a coincident line nor an exact printed phrase proves a common design. Neither separation signal certifies different cargo. See `scripts/r38_refine/invariance_membership.py` lines 38–100, `invariance.py` lines 222–278 and `invariance_signals.py` lines 123–149, 213–270 and 301–348.

For a sensitivity test, I required both disjoint observed equipment and different labeled references, then varied two evidence minima together, for repeated-print matches and coincident rule observations. These cutoffs only describe a diagnostic subset. No family memberships were inferred.

| Minimum of each match count | Pair comparisons | Bills | Isolation groups | Different staged sequence | R presence differs | R differs at same nonzero observed equipment count | L presence differs |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10 | 525 | 162 | 9 | 217 | 182 | 83 | 75 |
| 20 | 517 | 150 | 6 | 217 | 182 | 83 | 75 |
| 40 | 275 | 118 | 3 | 111 | 102 | 45 | 13 |

At the middle cutoff only two isolation groups contribute the 182 R contrasts and only six pair comparisons retain packet-cited roles and matching rider bill fields throughout both packets. Reused endpoints make pair counts highly dependent. This test demonstrates incompatible **observed uses** under very similar face evidence, with a large contribution from ambiguous later roles. It does not estimate a deployment variation rate or certify that any two blank designs are identical.

In the 1,747 primary-only packets, R occurs on 39/217 with no detected equipment, 608/1,012 with one, 290/364 with two to four, and 141/154 with five or more. The increase persists by lane but the baseline shifts. With one observed unit, development has R in 86/231 and known-form in 522/781. With two or more, the counts are 55/105 and 376/413. Counts refer to distinct checksum-valid equipment-like strings seen in F/R OCR, not a complete manifest. The proxy uses later pages to measure realized content. In 433 packets, a code first appears on a rider in this scan (194 + 129 + 110). It would leak the outcome to use this as a pre-entry predictor. Generate shipment demand independently and compare measured layout capacity against that known demand.

## What survives for clerking?

The first reader assigns native indices to fixed, entered, mixed and unresolved groups, and groups local cargo records with provisional directions. See `scripts/r38_supervision/reader_schema.py` lines 239–265. A repeated reference is different from a new equipment row, which is different again from continuing the same interrupted row.

* On issued fully boxed cover regions, the original first-reader proposal lists at least one clerk line for 1,257/1,257 shipper regions, 1,268/1,268 consignee, 1,241/1,291 notify, 452/452 cargo canvases and 18/18 dedicated container bands. This suggests useful occupied examples. It provides virtually no comparable empty examples for these fields, and therefore no reliable blank-versus-filled rate. There are also mixed lines in 394/1,165 cover bill-number regions and 333/557 R bill-number regions. Empty clerk lists cannot be treated as blank. The join uses canonical region ID and the raw line proposal. It does not certify span ownership, semantic value or legal use of the text.
* The paired identity intersection is much thinner than either standalone collection. Of all 1,373 R-to-cover edges, 355 have a typed, fully boxed cargo canvas or container schedule on the cover, 160 on the R sheet and 51 on both. Of the 448 links with packet and historical evidence, 41 retain both body witnesses. Of the 123 with issued roles on both ends plus those identity checks, 34 retain both body witnesses and just **three** also have a proposed additional-equipment record on the R page. One of those three has no recorded packet limits. Merely having both bodies does not link a particular record.
* Dedicated schedule evidence is scarce. Both an exact container header and schedule band occur on 14 controlled covers, three controlled ordinary continuations, and four other R sheets with masked subtype. These are page co-occurrences. Heading-to-body association still requires its own check. An equipment entry in a goods description must remain representable without inferring a dedicated grid.
* The independent historical row probe in `scripts/r38_refine/verified_packet.py` lines 279–410 checks exclusive equipment and seal occurrences against the same indexed historical unit, a shared local reader record with one recognized unit, no foreign seal, and an eligible bill. Proposed rows additionally require entered evidence, a proposed container row and supported bill citations. Deduplicating multiple seals per local record gives 779 proposed records on 418 covers and 294 on 95 R sheets. The latter span only 17 isolation groups. For additional rows, 591 candidate local records on 218 R sheets reduce to 282 proposed on 88 R sheets in 14 groups. Additional means the code had no earlier occurrence in available F/R OCR. It cannot certify first physical disclosure.
* The original extraction proposes 1,753 cover and 1,109 R container rows. There are 113 `from_previous` proposals on faces alone, including 33 on primary-only one-page packets. Even a matching direction on both sides of an adjacent primary boundary is insufficient. I found 69 F→R and five R→R boundaries with any reciprocal direction claims, plus one F→L and one L→L. This check aligns directions only, without requiring the same record or physical consecutiveness. The stricter packet audit requires a unique repeated unit at the right endpoints, actual adjacency, entered ownership, a new contribution on the right, supported roles and identity and no restrictions. It yields **zero** record links. Even among supported packets there are 510 direction-unknown endpoints, seven lacking reciprocation, four lacking unique row evidence and one outside the packet. See `scripts/r38_refine/packet.py` lines 226–358.
* Reconciled packets contain 79 repeated-unit mentions with 53 candidates. All repeat continuation masks and all 3,760 page continuation masks remain unresolved. The 1,924 document-level clerk style and gold R35 targets are likewise unresolved. The V2 grant does not authorize clerk labels, inheritance or text reuse. These facts do not invalidate independently observed single-page layout fields. See the contract addendum lines 97–98 and 138.

## Recoverable target and controlled tests

1. **Represent page designs and packet occurrences separately.** A design stores a cover or later-sheet function, parent regions, immutable print shape, writable allocations, repeatable units and capacity. A typed edge links two design candidates with an explicit use context and optional repeat relation. Each edge stores the evidence for matching family, same bill, later-page function, retained header anchors, changed body, ordinal and relationship separately. Keep unknown, observed once, observed repeatedly, verified optional, verified required and verified prohibited distinct. One issued cover with no rider supplies no negative compatibility label. A trained model could generate a cover and compatible alternatives jointly or condition a later-sheet decoder on the cover structure. Either needs a separate representation of actual use at entry time.
2. **Target review where the evidence intersects.** Start by auditing the 123 corroborated role links, including the 34 with both exact body observations. Inspect any missing heading/body links and the first disputed boundaries before broadening to the remaining 325 of 448. Track the 677 direct cited-role and bill-field pairs as a separate review stream, including expansion, where historical witnesses may be unavailable by construction. Preserve all exclusions. Review strong visually aligned contrasts, look-alike different shipments, possible repeats, and the 398 subtype disagreements with the first and later page together. For terms inspect the actual fixed columns and check for entered continuation content. Require independent confirmation of heading semantics, writable limits and parentage. A page can teach retained header relationships even when the cargo record direction remains unknown.
3. **Record two levels of entry evidence.** For each positive mention, relate a synthetic or privately adjudicated entity ID and mention ID to one or more local writable allocations, exact line or substring evidence, and one of new record, supplemental details, repeated reference, repeated declaration, same interrupted value, subtotal, or unknown. Check each link against alternative owners, competing rows and local totals. A genuine split may continue without repeating a container code. Resolve it only with independent boundary and content witnesses. Preserve unknowns and shipment-level exclusions. A separate review of comparable empty and occupied forms is required to learn occupancy. There is no need to label the full MPCI form to establish a clear structural edge.
4. **Give the clerk an executable choice.** Sample a compatible design set before injecting synthetic facts. Compute admissible allocations using field identity and measured space after typography and wrapping. The entry policy chooses legal placements, breaks, repeats and continuation alternatives conditioned on that demand. Re-evaluate the layout or reject the packet if required information cannot be transmitted. Keep the synthetic ledger as the source for identity, generated counters and conservation of atomic values. OCR and independent ownership checks then establish what survived. No private lexical material is needed for synthesis.
5. **Validate in crossed experiments.** Hold design fixed while changing units, prose length, wrapping, totals, repeated identifiers and required disclosures. Then hold demand fixed while changing face capacity, eligible continuation design and terms ordering. Include a same-shipper wrong-bill substitution, repeat without new content, repeated unit with a new seal, unrelated nearby value, wrapped row without repeated unit and a duplicate page. Report accepted, rejected and unknown outcomes for every attempt. Measure function and edge precision/recall against independently adjudicated complete cases, upper and lower bounds on unresolved cases, record conservation, false merges and splits, overflow, order and counter consistency, and observed owner recovery after OCR. Report by isolation group and rare subtype. The current effective hybrid and repeat validation counts are too small to establish reliable end-to-end performance. Reserve additional independently grouped examples before committing to a learned packet generator.
