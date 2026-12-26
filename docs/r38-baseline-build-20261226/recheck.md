# Native eligibility review at all11

## Decision on the numbered FCL line

Retain the existing full-container-load target for this known pattern when it is the only explicit load-mode disclosure. The line gives an affirmative named term in an additional-clauses list. It does not show two selectable alternatives, a conditional liability statement, an empty form heading, or a box awaiting a tick. The operational label asks for the mode as printed. A more specific paired shipment disclosure takes precedence. Do not emit a pair of handover endpoints from this line. Do not extend this interpretation to arbitrary prose containing FCL or a container count.

This decision addresses labeling under the training policy. It does **not** prove that an operator chose the clause on each shipment. The real forms are filled documents and do not expose the original selection interface. The cue recurs at very high frequency within one issuer. Preserve the family stratum for analysis because it is a plausible shortcut. It can coexist with a mixed load declaration, so the line alone cannot establish that both ends of a voyage are FCL. Changing a shipment's mode when generating new cases requires reconciling the terms and body together.

The written grounds are the service mode policy in `docs/kie-real-baseline-label-policy-2026-10-05.md` lines 1129–1159, the historical prompt in `src/document_ocr/labeling_agents/r34_fields.py` lines 278–292, the current prompt in `src/document_ocr/labeling_agents/r35_validation_gold.py` lines 1347–1350 and the service row of `docs/r38-donor-refresh-checks-20261226/policy.md`. These recognize literal FCL, disallow deriving it from the presence of equipment and distinguish conditional boilerplate and generic transport titles. None explicitly adjudicates this particular clause.

## Training evidence and comparison

I screened the 600 historical real training records for a complete OCR line with 5, an optional period, FCL and optional whitespace or terminal period. I looked for other FCL/LCL and full-word load terms on the remaining lines, including joined FCLFCL and paired modes. Word boundaries matter because a fused additional-clauses heading can otherwise yield a spurious LCL. I joined the historical evidence notes by document identifiers restricted to this training set. Independent source checks used the 200 fenced training covers with matching page digests.

* All 65 matched historical training records had the same issuer, a nearby additional-clauses heading, cargo-risk and cost text nearby, and container context. Of 59 with no other detected mode, 58 had the full-load label and cited the numbered line, including one that also cited a handover pair. The other had a note explicitly withholding the label because the line appeared only in the clauses. Among six with other mode text, five used full load and one used the explicit mixed FCL/LCL pair. These historical labels measure convention and consistency. They are not independent certification of actual commercial intent.
* Five further historical forms had that clauses heading without a strict match. Three had other presentations, namely spaced letters amid other numbered clauses, a bare FCL or a different clause numeral. All three carried full load. The other two had no detected FCL or LCL cue and no load-mode target. Within the 200 fenced covers, 31 of the 32 with this issuer and heading had the numbered clause. One had no such line and the standard contract text began after the heading. The counts support an issuer convention with variable clause content, insufficient to identify whether entry was manual, software-selected or automatic.
* On the ten contributing families I checked the neighborhood of the numbered line. Nearby content includes individual clauses for handling, free out, terminal charges and empty returns, with differing numbering in the second column. The specific FCL/LCL family has a separate consolidation declaration in the body. Its mixed mode was preserved in every admitted child.

| Numbered-clause cases | all10 pool | all10 selected | all11 pool | all11 selected |
|---|---:|---:|---:|---:|
| Sole detected mode, full load | 184 | 47 | 184 | 46 |
| Additional full-load evidence | 20 | 15 | 20 | 14 |
| Additional mixed pair, FCL to LCL | 15 | 10 | 15 | 9 |
| Total | 219 | 72 | 219 | 69 |

The 184 sole-cue children come from seven families. The 46 selected are 7.2% of the 641 native selections. Repeated exposure to a small set of forms limits the independence of these observations. No label change or case exclusion follows from this audit.

## Recovered family checks

Four additional families supplied 109 eligible children, with 34 selected. I reviewed the final text and the relation between the carrier, importer, exporter and contact labels. The numerals below are zero-based private family ordinals.

* Family 56 contributed 28 children, nine selected. Both exporter VAT and importer registration are captioned on the rider. The same VAT is repeated as a government reference on the cover. Four children interleave an address between the two heading lines. This is not a second typed identifier. There is no detected explicit mode and none is supplied.
* Family 91 contributed 42 children, nine selected. All 42 have the same shipper VAT value printed on the cover and under an exporter declaration on the rider. The explicitly labeled carrier code differs from family 56 and must be copied literally. One country-name spelling was unresolved by a local registry diagnostic, with the printed country code agreeing. The 42 metric-tonne totals match the declared total and have equal kilogram presentations at displayed precision. A scanner restricted to plain numbers and standalone KG units misses thousands separators and attached kgs. units.
* Family 110 contributed 33 children, ten selected. The issuer is printed without an explicit code. All 33 exporter declarations specify company registration. Under the relation policy in `docs/kie-real-baseline-label-policy-2026-10-05.md` lines 118–149, retain the first party and omit undifferentiated contact and address data. Of the 31 relationship cases, 23 had the English relationship phrase intact, six had it interrupted by neighboring material and two had other-language relationship wording. The remaining two were single-owner blocks and kept the telephone. The rider names an exporter ID and gives no country contradiction with the retained party. Its attachment follows the operational exporter convention and is not an independent legal identification of the represented company.
* Family 105 contributed six children, all selected. Both registrations are present and the exporter-country declarations agree with the shipper country. A separate transport operator registration has no claim on the cargo party fields.
* Across all 75 children of families 91 and 110, the cover contains the fused explicit FCLFCL string and a port-of-discharge agent heading. The full-load and delivery-agent targets have corresponding evidence. Searching only for a standalone three-letter token falsely flags these. None of the four recovered families uses the numbered clause.
* In the numbered-clause families, cross-role repetitions were confined to the same normalized name. In one family, a cargo-body company-registration value has no owner caption and is adjacent to a shipment import reference. There is no basis to assign it to a particular party from the printed text alone. The assignment remains withheld. The earlier cautions about fixed office text in payment grids and recurring corporate letterhead still apply.

## Independent selection check

The private `selected.py all11` check passed. It established disjoint selection and reserve, exact row equality to their union in the eligible pool, equality of final text and page content to native replays, source-family title and issuer agreement, and exact typed party-ID sets by role and value. It required visible identifiers, unique role/type/value tuples, no IDs on same-as references and no 19-digit all-numeric party IDs. A shifted operation key required a unique matching semantic root and identical original spans. An interrupted name required the reviewed constituent region strings to survive.

| Evidence | Selected | Reserve | Pool |
|---|---:|---:|---:|
| Children | 641 | 945 | 1,586 |
| Families | 78 | 61 | 78 |
| Children with any typed party ID | 614 | 930 | 1,544 |
| Typed IDs | 1,526 | 2,296 | 3,822 |
| Span-proven aliases | 5 | 1 | 6 |
| Issuer contiguous after whitespace normalization | 590 | 813 | 1,403 |
| Issuer by reviewed parts | 51 | 132 | 183 |
| Explicit carrier code | 286 | 332 | 618 |

Among the 1,526 selected IDs, 711 are importer/exporter registrations, 426 tax IDs, 224 VAT numbers, 149 commercial registrations, nine tax registrations and seven other identifiers. The selection supplies no examples of the remaining categories. All 1,526 differ within their family, role and kind. All 1,978 party-name occurrences are distinct within family and role. A repeated ID across roles appears on 108 selected records and always accompanies one normalized name. Matching names and occurrence evidence cannot certify every blank field or every ownership decision. This was an offline AI review and programmatic replay, without external services or training.

The private audit scripts are `selected.py`, `fcl.py`, `focused.py`, `invariants.py` and `measure.py` with the selection name as argument. The focused pass and manual readings resolve incomplete token and country checks in the broad scan. Counts here supersede the earlier all6 selection report.

* SHA-256 for family map — `6e079aeb70a5da7c1c8a9891cd0d8f700c9a26a6220647214480c3d0a1e71468`
* SHA-256 for all11 selected — `a884176e01bce38977060a07de532bf2567cd8801e42749f18d7a12dbbcd649a`
* SHA-256 for all11 pool — `ffc63c600f069785d35e0ceb8420725252836aa3de6ea6c662c4945f2cd2247d`

## Follow-up at all12

Independent replay with `selected.py all12`, `fcl.py all12`, `focused.py all12` and `invariants.py all12` passed. The family, mode, issuer and identifier results above are unchanged. Comparing selected rows by document ID found changes to six family 105 targets only. These concerned the place of payment, place of issue and goods origin. The native documents, parties and service modes did not change.

* SHA-256 for all12 selected — `f21baf77a36cda1567b2429416449ee0c1f7cf0cfc12ce7cd9c289a0c86acd56`
* SHA-256 for all12 pool — `870a0650cce64eebb443f778bfb0a5ce593896cd7d1b5429157a3891a03e9e95`
