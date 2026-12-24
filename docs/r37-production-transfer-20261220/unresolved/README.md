# Synthetic positive-label audit

The existing repaired screen admitted 207 of 336 bills. It left **998 of 13,492 positive leaves unresolved** across 203 of those bills. The sampled 96 include 443 unresolved positives across 94 bills. The independent reader supported 5,818 positive leaves overall and 2,331 in the sample. Its remaining 7,674 and 3,485 open positives include target-conditioned matches. The 19,077 and 8,483 open absence checks are separate.

These are diagnostics on the exposed synthetic pilot. They do not prove accuracy, authorize training, alter the approved pairs, or estimate transfer. All counts below use proposals from the manifest and the pinned capture, support, decision and DOM rows. The paired and repaired screens admit different subsets.

## Reproduce

Run from the root with the Python 3.12 project environment. Analysis reads only local synthetic captures, source grammar and the local registry. It checks hashes for each arm against its saved summary, receipt bytes against the DOM summary, per-record provenance, source HTML hashes and the admitted targets against captured targets. The summary hashes are reported for external pinning. Rejected bills contribute to status totals and the all-arm caption audit only. An edited rejected record may differ from its proposal.

```bash
export PYTHONPATH=.:src
export PYTHONDONTWRITEBYTECODE=1
D=artifacts/r37-production-20261220/unresolved
python "$D/audit.py" paired
python "$D/audit.py" repaired
python "$D/claims.py" --benchmark
```

With pytest installed in the project environment, run the focused checks.

```bash
python -m pytest -q -p no:cacheprovider "$D/test_audit.py" tests/test_r37_title_evidence.py tests/test_r37_dom_gate.py tests/test_r37_seal_evidence.py
```

The two audit files give full status histograms by schema path, mutually exclusive explanations for each open positive, and additional diagnostic views. The `pool` includes the `matched` subset. The `excluded` entries count proposals that the saved pilot rejected. `claims.json` uses each of the three 336-bill source arms, with control and candidate decisions from the paired screen and next decisions from the repaired screen. No OCR excerpts or row addresses are exported.

| Candidate screen | Pool | Positives | Strict gaps | Independent support | Matched gaps / positives |
|---|---:|---:|---:|---:|---:|
| Paired | 200 | 13,246 | 987 | 5,461 | 417 / 5,998 |
| Repaired | 207 | 13,492 | 998 | 5,818 | 443 / 5,816 |

Strict gaps include unwitnessed values, ambiguous quantities, unresolved rules and unresolved links. In the repaired pool, 5,698 leaves had a reverse witness, 3,294 had a typed witness and 3,502 had a literal witness. A further 120 of the typed leaves were independently supported. The remaining 998 comprise 598 unwitnessed, 181 unresolved links, 150 ambiguous quantity leaves and 69 unresolved rules.

## Repaired party claims

The 3,558 party positives comprise 1,796 reverse findings, 571 typed witnesses, 1,052 literal witnesses and **139 gaps** across 95 bills. The matched subset has 64 party gaps across 45 bills. All 1,052 literal spans reproduce the target after joining whitespace, retaining case and punctuation. This includes 366 contact details. All 164 typed ID values without reverse findings occur verbatim in an OCR region. Value recovery leaves the owner question open.

| Claim | Gaps | Evidence and limits |
|---|---:|---|
| Identifier type | 73 | All counterpart values survive. The DOM has 16 type-specific caption cues, nine explicit type declarations, four credit-code forms, 19 ambiguous registry captions, 14 generic or competing captions, six reused values, three other or bare surfaces and two local tax aliases requiring review. These are possible explanations under the existing grammar. |
| Country | 55 | 23 have short codes in an anchor region. Twenty span joined address lines, seven occur in interrupted or joined addresses, four have adjacent country-only rows and one uses a printed generator alias missing in the pinned registry. Short codes can be states. |
| Address | 8 | Six have all explicitly interrupted pieces verbatim in OCR. One is an exact ordered join. One requires Unicode width normalization of punctuation. |
| Name | 1 | Removing whitespace alone recovers the case-sensitive spelling. |
| Same-as | 2 | Both have the corresponding explicit OCR wording. Independent role ownership remains open. |

The auxiliary nearest-heading diagnostic tests only a preceding, horizontally overlapping or left-aligned recognized heading in the same page. It finds a matching role for 211/283 literal names, 253/330 literal addresses, 217/264 literal phones and 68/237 non-reverse ID values. It cannot resolve a bank versus commercial importer, a neighboring office or a declaration printed in the cargo area. A different nearest heading does not establish a contradiction. Preserve exact OCR intervals, then link block headings, wrapped continuations and explicit cargo declarations separately. Require the scoped owner and type together. Keep state-like country codes, reused IDs and unclear handoffs open.

### Caption collisions

The locked field policy and schema are in `src/document_ocr/labeling_agents/r35_validation_gold.py` and `src/document_ocr/label_schemas/bill_of_lading_r35.py`. The authoring choices are in the frozen `html_realizer.py` title tables, ID caption tables and per-role prefix formatter. A generic identifier label can acquire a different apparent meaning after adding the role prefix. A preceding registration-type declaration can legitimately change the interpretation.

For each arm, retain only values unique among the bill's target identifiers, exclude bills with explicit registration or ID type declarations and exclude the special 18-character credit-code form. Require one whole value occurrence each in DOM lines and OCR. Require the same complete colon-terminated caption after case and whitespace normalization, with no trailing material. A separate preceding caption fragment must be directly before the value in reading order, to its left and vertically overlapping. This deliberately narrow sample misses other collisions. A collision counts every retained ID whose exact caption occurs under multiple target types in that population.

| Arm | ID proposals | Retained | In multi-type captions | Within pool | Within sampled 96 |
|---|---:|---:|---:|---:|---:|
| Control | 871 | 404 | 20 | 4 | 4 |
| Candidate | 871 | 404 | 20 | 10 | 5 |
| Next | 871 | 399 | 25 | 11 | 6 |

The repaired pool contains eight importer-number labels split between six trader and two tax targets. Three importer-registration labels split between two trader and one commercial target. Only the former collide within the matched subset, at four trader and two tax targets. `ids_in_arm_collisions` separately counts a subset's occurrences of captions that collide anywhere in its full 336-bill arm. The schema explicitly maps importer/exporter ID to trader registration. One full-arm national-identity proposal had this same caption and a distinctive national format. It was excluded before the repaired pilot. No general ID veto follows from these counts. Prefer captions that distinguish the intended semantic class after adding the owner prefix, and retain explicit overrides and repeated-value support.

## Other repaired gaps

The following groups account for the remaining 859 positives.

| Group | Leaves | Diagnosis |
|---|---:|---|
| Package counts | 181 | 154 placement links are all single-item bills. A whole matching count occurs in the same equipment region for 13, on an overlapping line for 76 and outside that test for 65. Counts repeat across placements for 69. Of 27 package counts, four have a matching family in the same region. A row candidate alone does not identify a package tier or equipment owner. |
| Other location countries | 152 | All have a matching place and country in DOM order. 125 have that pair in OCR reading order. For 27 only a separate country occurrence was detected in OCR. The same place can appear under more than one route role. |
| Measures | 150 | These are 75 physical amounts counted once for value and once for unit. 35 use a comma and three trailing digits, 36 a dot and three trailing digits, and four an ambiguous ton unit. Keep decimal and unit alternatives open without additional evidence. |
| Number of originals | 71 | All have a matching DOM caption and count. Five have an OCR caption and value together, 16 have native-order caption and value joins, and 50 have the exact isolated value elsewhere in OCR order. Scope the caption to its visible value and parse the denominator of copy sequences. |
| Other rules | 67 | 27 service-mode leaves, 17 package modifiers, 14 dangerous goods categories and nine freight arrangements. The missing-rule status means the fallback witness reader does not implement these semantic categories. Cue matches can be elsewhere on the page. |
| Equipment classifications | 62 | 31 size/type pairs. Five have candidate OCR surfaces at the equipment row, 16 elsewhere, seven only in the DOM test and three outside the tested grammar. A failed pattern does not establish an absent print. |
| Negotiability | 61 | All have a named consignee and non-negotiable target. 49 have no detected order phrase. In 12 the order text occurs on lines beginning with the consignee caption. Verify the filled box separately from the form's order option and legal terms. |
| Document type | 46 | Five have a competing multimodal title and one the required wrapped title. The other 40 have title or reference cues, 38 in the top quarter of OCR and two in DOM order. A reference can be a bill-number label. |
| Sealing party | 31 | All 31 clear the dedicated seal check despite a gap under the older witness grammar. The old paired pool contains 32 bills with a seal veto under that check. |
| Package family | 23 | Nineteen have an alias cue in OCR. Four require further interpretation. |
| Free text | 9 | Three marks and one description survive as two verbatim substrings separated by one intervening run. Two descriptions and three transport or location names differ only in whitespace. |
| Dates | 6 | Two have OCR-region date cues, four native-order joined date cues. Field role and ambiguous day/month need separate checks. |

## Multimodal title check

Each arm has ten multimodal target claims. Two print the policy's explicit title. The other eight use three combined-transport-document forms and five multimodal bill-of-lading forms. In all three arms the printed title has an exact alphanumeric chain in OCR, once as a single region and nine times across aligned wraps. The test allows left, center or right alignment within one shorter line height and at most one line of vertical gap. It never uses the sampled ID or template. The alternate title issue originates in the authored text.

`scripts/r37_title_evidence.py` checks only positive multimodal claims on verified cover DOM supplied after the existing clipping gate. It joins fragments of each direct parent, requires a full alternate block, and clears the veto when a complete policy title appears in a cover parent or text node. The guard assigns no replacement type. It flags eight per full arm, five in the repaired pool and four in its matched sample. The original reports and admitted rows stay unchanged. Choose explicit compatible titles during generation and check source and OCR separately before accepting future pairs.

## Validation and timing

The focused suite passed 60 cases. Ruff checks passed on the scripts and tests. The local CPU audit used 5.72 seconds and 77,352 KiB peak RSS for paired, 5.68 seconds and 78,244 KiB for repaired, and 15.36 seconds and 97,592 KiB for all-arm claims with timing enabled.

The optional benchmark alternates the order of the existing DOM check and that check plus the guard on each next-arm bill. Two runs measured 679 to 671 ms and 644 to 664 ms total over 336 bills. The median differences were 15 and 23 microseconds. The peak per-call Python allocation remained 419,091 bytes with and without the guard on 27 sampled bills including every multimodal claim. A separate 50-pass timing of the guard alone over all 336 covers had median 0.88 ms per pass. The small combined timing differences varied in direction. This measurement excludes batch rendering, OCR and training.
