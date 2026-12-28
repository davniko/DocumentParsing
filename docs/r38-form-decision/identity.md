# Issuer, wordmark, office and title on the same form

28 December 2026 · [Aggregate measurements and source digests](identity.json) · [Which writer receives the form](../r38-blank-form-audit/wiring.md)

**Keep the edition registry, but give it a more complete definition of the paper.** It already stabilizes one selected profile per named issuer and waybill family within a campaign. The profile does not bind the wordmark, revision, company presentation, accent, typeface or title. In the newest 100, every cover with printed text in both a single logo compartment and a single carrier header starts the header with the entire logo text. Nearly half print exactly the same thing twice. The pattern survives Paddle.

## How strong is the repetition?

I compared the nonempty, ordered text in each of those two regions after uppercasing and retaining alphanumerics. Each side needed at least three characters. I required a single proposed logo and a single header. “Elsewhere” counts a contiguous substring inside the normalized header, which by itself cannot establish a semantic relationship. On the real side I used the archived Stage C source observations. The strict subset requires a granted role without an explicit reader conflict, no unresolved lines and confidence ≥.95 for every cited static line. It excludes mixed and entered text. On synthetic blanks I assigned native OCR by unambiguous box center and checked the page index, size and image hash binding. All qualifying pairs below matched both original normalized vector strings.

| Paired observations | Pairs | Header starts with wordmark | Entire strings equal | Wordmark present elsewhere in header, without prefix |
|---|---:|---:|---:|---:|
| Real training, broad | 433 | 29 | 1 | 212 |
| Real training, strict | 203 | 17 | 0 | 134 |
| Real validation, broad | 37 | 4 | 0 | 16 |
| Real validation, strict | 19 | 4 | 0 | 8 |
| Current, 100 covers | 31 | 31 | 15 | 0 |
| Release, 150 covers | 39 | 39 | 12 | 0 |
| Depth, same 150 requests | 51 | 51 | 19 | 0 |
| Local, same 150 requests | 49 | 49 | 18 | 0 |

* The strict train pairs come from 42 isolation groups. Removing the largest group leaves 17/69 prefixes and zero whole duplicates. Among marks of 21 or more characters, the prefix counts are 2/21 strict real train, 0/3 validation and 17/17 Current. Counting a prefix on **any** office line to reduce sensitivity to reading order raises real strict counts to 22/203 and 11/19. The validation sample is small. The repeated pattern is clear. The correct population proportion remains unknown.
* A negative control paired each wordmark with every **other** header in its cohort. Current prefixes fell to 2/930. Strict train had 67/41,006 and validation 6/342. Recurrent artwork and many short real marks make raw substring overlap a poor identity check. The real strict train substring count was 151/203 paired and 13,294/41,006 across other headers. These pairs share documents and are not independent trials.
* The [logo painter](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4765) prints `short_brand`. The [header painter](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4842) begins with that same text or the name from which it was taken. [Brand derivation](../../src/document_ocr/synthesis/flow_v8/packets.py#L324) usually uses the entire legal name or its opening words. On Current, 46 scenarios provided an HQ line and 15 a footer contact. Of the 36 with printed office headers, 14 had the first available and four the second. All those available values appeared there. Blank lines in unrelated boxes should not be filled by forcing in extra phone numbers.
* I reran the cover writer with the same packet, profile, options, facts and seed. At the final logo print call only, I substituted a three-to-six-letter initialism derived from the fictional issuer. In 31/31 applicable Current, 38/38 Release, 50/50 Depth and 48/48 Local, the only changed role was the mark. Rules, rectangles and other printed text matched. Original full names visible on blank paper remained visible. Geometry validation and PDF generation succeeded. **Every substring tie disappeared.** Initialisms alone would overshoot. Use this as a mechanism test only. No re-OCR or transfer claim is made for edited paper.

## Which identity survives another draw?

[The selector](../../src/document_ocr/synthesis/flow_v8/stationery_selector.py#L114) groups normalized named issuer and sea-waybill status. Anonymous keys include document and seed. In the [two A/B panels with a shared registry](../r38-ab-20261227/replay.md#L30) there were 291 named cases. Eleven exact issuer and document-type groups recurred across 28 rows. All retained the same profile, source carrier code, source tier and HQ city/country. Eleven groups changed accent, ten revision code, nine placement convention, eight short brand and six caption font. Five changed form style. The revision is a design input and may be absent from print. There is just one repeated group if placement and negotiability are both fixed as well. Seven of the 21 repeated source-code groups covered multiple normalized names, so grouping the synthetic population by code alone would conflate issuers.

For each Current shipment I held the facts and options fixed, verified the original carrier object, then rebuilt it with seed plus one. The issuer-based **initial** sampler selected the same profile 100/100, including a separate case-and-whitespace perturbation. All 100 opposite-waybill-family selections changed and [binding](../../src/document_ocr/synthesis/flow_v8/stationery.py#L637) rejected each incompatible choice. The [carrier constructor](../../src/document_ocr/synthesis/flow_v8/packets.py#L227) nevertheless changed accent in 93 cases, revision in 78, caption font in 51 and entry font in 67. Of 64 printed marks, 57 would have a different accent. Fonts and color are diagnostic evidence of separate random draws. They need no additional training targets.

[Scenario generation](../../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L1530) chooses the legal entity and where to display it. [Stationery selection](../../src/document_ocr/synthesis/flow_v8/stationery.py#L825) separately samples its own tier. The vocabularies and purposes differ. Do not equate them automatically. All 25 Current signature-only scenarios left both top roles empty. Two of 22 header-only scenarios lacked the complete normalized name in those two top roles, although the full v5 filled cover text contained the name in all 100. This establishes a placement discrepancy. Evidence may appear elsewhere.

## Which failures really need different geometry?

Twelve of 100 Current covers lacked the instrument cue in a document-title role, including four waybills and two multimodal documents. Eleven had no such role. They may communicate identity elsewhere. Across real training and validation 168/1,564 and 5/94 likewise have no proposed title slot. Another 73 and 12 have multiple proposed title roles. Do not require exactly one box. Require an identifiable instrument and distinguish its title from status, copy designation, qualifier or translation.

The remaining Current case, zero-based 025, had an allocated slot. The [title call](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4798) ignores failure of [the centered fitter](../../src/document_ocr/synthesis/flow_v8/renderer.py#L2004). Its 202.46 × 7.72 pt box loses 3.2 pt to vertical insets, leaving 4.52 pt against a 4.6 pt minimum. Replacing the 29-character title with a shorter version failed. Reducing the vertical inset by about .05 pt on each side alone restored the original wording, with all line bounds inside the original slot, unchanged rules and other print, successful geometry validation and PDF export. The equivalent control also restored Depth 029. It did not recover Depth and Local 128 with a different width problem. These are selected mechanism checks.

In the 1/7/8/10 Current, Release, Depth and Local covers with two title cells, both cells expressed the instrument. Respectively 1/5/8/10 used distinct normalized text. This identifies repeated title selection, without establishing that each pair conflicts. Separate the jobs of the two regions before changing a topology cap.

## An independent check is needed before writing and after OCR

I replayed [the post-OCR gate](../../src/document_ocr/synthesis/flow_v8/evidence_gate.py#L1272) against each current manifest and image-bound OCR record. Only passing cases entered each sensitivity test. For a title mutation, the title cell had to match original vector text exactly after normalization and contain a type cue. I changed its OCR wording to an explicit wrong house or master title, preserving boxes and target. For other probes I replaced a single target value with an absent fictional value and kept OCR fixed. The original normalized value had to occur in OCR. All edits were in memory.

| Accepted after mutation | v5 | Empirical | GEPA |
|---|---:|---:|---:|
| Original gate, before mutations | 92/100 | 69/100 | 60/100 |
| Wrong title in OCR | 80/80 | 62/62 | 51/51 |
| Wrong legal carrier name in target | 91/91 | 51/51 | 60/60 |
| Wrong carrier code in target | 0/20 | 0/14 | 0/11 |
| Wrong bill number in target | 0/91 | 0/69 | 0/60 |

These are detector sensitivities. The deliberately corrupted rows say nothing about the frequency of naturally incorrect labels. Gate 0 verifies [SCAC cues](../../src/document_ocr/synthesis/flow_v8/evidence_gate.py#L2169) and bill references. It cannot certify instrument or legal issuer by itself.

## Design decision

1. Keep the synthetic issuer record and registry. Bind an immutable issuer identity, explicit trade marks and aliases, legal entity, actual code, and separate HQ, customer contact and origin-branch references. Let placement vary by explicit edition. Distinguish brand, principal, issuer, agency and delivery contacts. Never infer a legal carrier solely from a logo. Earlier [visible-identity logic](../../scripts/r38_refine/visible_identity.py#L1) provides examples of role-specific evidence.
2. Select a compatible edition with a version key that includes instrument, release rules, printed identity and sheet family. Keep these consistent across shipping data changes. Store explicit variants when a different office or convention should change the paper. Keep transaction-specific origin or signing offices on an authored overlay where appropriate. Preserve issuer links in plate design without reusing private real strings or images.
3. Learn which identity roles co-occur and how their texts relate using aggregate structural evidence, with occurrence counts, qualification, full versus abbreviated representation and relative position. Evaluate on separate issuer and isolation groups with both correct pairs and same-type cross-issuer substitutions. Check title and static legal text before export, then demand independent surviving OCR evidence where the extraction policy needs a legal name, code or document class. Keep blank-only, overlay and OCR checks distinct. Fix fitting when the slot exists. Reopen placement or topology only for missing or infeasible layouts after those controls.

Private diagnostics in `r38-form-decision/identity` include `base.py`, `control.py`, `observed.py`, `challenge.py`, `title.py`, `styles.py`, `blind.py` and `report.py`. Inputs were the prior Layer 1 qualification and A/B snapshots, current 125-case replay restricted to the first 100 and the three combined manifests. The unchanged-cover prefix was verified against archived vectors at every intervention. The wordmark and compact-title replay took 5.51 seconds, peak 727,088 KiB. OCR mutation replay took 6.62 seconds, peak 728,244 KiB. All measurements here used one CPU thread. Four checks in `test_identity.py` verified the source subsets, linked vector and OCR counts, mutation results and local links. No new training, external inference or production edits.
