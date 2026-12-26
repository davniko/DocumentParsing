# DeepSeek qualification, controlled errors and revisions

[Summary](../r38-r34v2-baseline-qualification-2026-12-26.md) · [Recipe and criteria](build.md) · [Replay](replay.md)

## Design and scope

The unit is one real historical training observation after anonymization. A bill can have more than one page. I pinned the [revised draw](../r38-donor-refresh-checks-20261226/bank.md) and used exactly its 12 preselected bills. The independent reviews had their own limitations. One inspected the historical target and applied the current policy to a conservative set of fields. Two others built separate evidence inventories directly from retained OCR without seeing either the old answers or the proposed predictions. These are AI reviews. The three denominators overlap, so adding up their matches gives a misleading score.

* [Projection](policy.md) and [comparison](policy-reads.md) cover 603 retained historical or mechanically mapped leaves of 625, including nine explicit nulls. The 22 held leaves stay outside this denominator. A separate sensitivity check found one inherited voyage prefix should be removed. We kept the original denominator and answers for comparison.
* [Identity review](parties.md) and [comparison](parties-reads.md) cover title, carrier, code, 30 preferred typed registrations of which five were prespecified for review, and 12 shipment declarations to exclude.
* [Cargo review](semantics.md) and [comparison](semantics-reads.md) cover 148 positive leaves, verified absences, six held issuer attributes and a held marks group. Numbers are compared by equipment identity and printed packaging level. Marks use printed lines. Scope does not extend to independently certifying every word of every commercial description.

I used three complete readings, two focused span readings and one focused decision pass per bill. A and B were the initial test. C and D use nominations from the separate identity inventory for a template binding experiment. E and F were designed after observing errors. The specialist jobs ran while other responses were still returning. There was no held-out test of the revised instructions. The same model produced all answers. Changes between passes can reflect sampling, endpoint and reasoning differences. Each first attempt is included. The unit of evidence remains 12 bills in ten visual groups.

| Job | What DeepSeek saw and returned | First attempts answered | Reported dollars |
|---|---|---:|---:|
| A | Full ordered OCR and boxes → direct sparse R35 answer, eligibility and warnings | 12 | 0.049858727 |
| B | Same observation → independent scalar inventory with exact quotes, scope exclusions and questions | 12 | 0.136368390 |
| C | Nominated registration and declaration spans with local neighbors → owner, type and evidence | 12 | 0.008139290 |
| D | Same nominations with full document context | 12 | 0.014269143 |
| E | Full observation → separate service axes, deck scope, carrier principal and split registration chains | 12 | 0.019921428 |
| F | Full observation → direct answer with revised OCR-only guidance and explicit distinctions | 12 | 0.062779073 |
| Fictitious transport control | Invented waybill, before real dispatch | 1 | 0.001118420 |
| Total | No retries or unfinished calls | 73 | **0.292454471** |

No job received an old label, reference answer, another response, original PDF, page image or evaluation source. The targeted jobs include the exact selected OCR strings and positions, so they can measure classification given a candidate. They cannot establish candidate discovery recall. The reviewed final text can still contain business contacts. See the [privacy review](reader.md) and [transport record](replay.md).

## What the three complete readers did

| Diagnostic | A direct | B evidence inventory | F revised direct |
|---|---:|---:|---:|
| Response grammar valid | 12 | 12 | 12 |
| Active R35 canonicalizer accepted | 10 | 10 | 12 |
| No deterministic findings at all | 9 | 9 | 10 |
| Proposed scalar leaves before admission | 735 | 729 | 708 |
| Retained comparison leaves recovered, keyed /603 | 581 | 587 | 572 |
| Preferred owner + literal pairs /28 | 28 | 28 | 28 |
| Matched preferred owner + type + literal /30 | 27 | 26 | 30 |
| Total typed registrations proposed | 33 | 31 | 32 |
| Matches on the 25 unflagged typed registrations | 24 | 24 | 25 |
| Exact preferred carrier names /12 | 8 | 12 | 11 |
| Unambiguous titles /11 | 11 | 11 | 11 |
| Explicit SCAC positives recovered / emitted | 1 / 1 | 1 / 1 | 1 / 1 |
| Whole service object vs old projection /12, including two uncertain loads | 5 | 8 | 10 |
| Service decisions matching after excluding those two load checks /12 | 6 | 9 | 11 |
| Affirmative on-deck statement recovered /1 | 0 | 0 | 1 |

A and F used an envelope with the active task's compact JSON schema nested under `target`. B emitted a different schema of dot paths with zero-based bracketed array indices and scalar strings. I reconstructed B without reference answers, rejecting collisions, index gaps and competing path shapes, parsing decimal measures and integer counts without changing party-ID strings. Mandatory nulls remained distinct from omissions. Ordered serialization and active Pydantic validation follow wire validation. The two A and two B failures were a one-ended handover on the same bills, indices 5 and 8. The compact wire grammar permits a partial set of service properties. The active validator requires both endpoints together. No CLDR country rewrite was needed. A and B each had one additional carrier phrase warning. F had that warning and two related missing-equipment warnings on one different case.

**Almost perfect citations still leave real questions.** B returned 729 claims with 1,093 quotations. All 720 non-null claims and four null decisions had at least one source. Five mandatory nulls had no citation. Every supplied quote was a unique exact substring within the specified retained region. There were also 150 exclusions with 250 exact quotes and 78 uncertainty entries. These statements concern string location. They do not prove that the claimed label is the correct interpretation or that all eligible evidence was listed. In index 1 a citation to FCL/FCL is exact but cannot establish two container-yard endpoints. In index 6 one name cites both the damaged notify block and the cleaner consignee text. Both readers supplied the cleaner name. Keep the two owners separate.

A and B emitted identical complete flattened targets on **1, 4 and 11**. On 1 they shared unsupported handovers. On 11 they included purchase-contract wording in the commercial description and had several field-boundary issues. Only 4 agreed across all three full attempts. The small panel supplies counterexamples to automatic agreement-based approval. It cannot estimate a general error rate for agreed answers.

## When a smaller decision helped

**C and D.** Per bill I nominated one exact literal occurrence per preferred typed registration plus one full shipment ACID. I used the first unambiguous exact witness in the reviewed reference list after removing ACID intervals from the registration search. The request names only the literal, page, region and half-open offsets. No role, type or original label is provided. C takes the union of each anchor with up to five preceding and two following horizontally overlapping nonempty neighbors in vertical order. It retains native order in the packet. This is a deliberately small window to test scope. D sees the full bill. C showed 228 regions across the 12 examples, D showed all 1,756.

| Outcome | Local C | Full D |
|---|---:|---:|
| Exact preferred party owner /30 | 30 | 30 |
| Exact owner and type, unflagged /25 | 24 | 22 |
| Exact owner and type, review subset /5 | 3 | 4 |
| Exact owner and type, later-page anchors /5 | 3 | 4 |
| Correct shipment owner and ACID exclusion /12 | 12 | 12 |
| Valid cited region IDs including anchor /42 | 42 | 42 |

For index 0 the larger view recovered the VAT link across the break. For index 8 it incorrectly carried a type from another declaration into a consignee and a notify occurrence. For index 5 both views missed the commercial registration type. Both views agreed on 27 of 30 typed decisions and two of those 27 differed from the preferred interpretation. The extra context also changes token consumption. Start with owner cues near the occurrence. Ask a specific chain question when the type heading, type and value are separated. Preserve all competing occurrences for the consistency check.

**E.** I explicitly separated load, origin and destination evidence, affirmative deck stowage versus permission, and the legal principal versus the signer. I asked for a three-part citation only when a registration type heading crossed a page. There were 56 exact quotes. E matched the historical service projection on all 12, including the two load entries under review, found the affirmative deck statement at index 2, distinguished permissive or exception wording at 9 and 10 and returned no deck statement on the other nine. It identified exactly the two split chains, including their declared types and all three region IDs for each.

| Pilot | Cover caption | Later type | Later value | What A and B did | What E recovered |
|---|---|---|---|---|---|
| 0 | 0/79 | 1/12 | 1/13 | Both used the generic exporter category | VAT |
| 5 | 0/69 | 1/6 | 1/7 | Both used the generic exporter category | Commercial registration |

I replaced **only** the service object in B with the separate E proposal in memory. All 12 then canonicalized, 11 returned no deterministic findings and one retained a carrier warning. The other known shared mistakes survived. For carriers E matched 9/12, behind B's 12/12. Its three discrepancies were adding a trading style, abstaining and different legal suffix spacing. Use targeted answers to resolve the branches they actually support. Matching two disputed historical loads does not settle them.

**F.** I removed obsolete image-only instructions, separated the two service concepts, required broken declarations to be read through the next page, distinguished principal from agent, specified physical handling versus permissive terms and repeated the constraints on units, packaging and keyed schedules. F fixed the two schema failures and found all 30 preferred registrations. The two extra proposals are a shipper identifier on index 6 and an additional shipper VAT interpretation on 10. Resolve these against the printed headings. F still missed both port endpoints on 8 and left the load on 9 absent. It also lost two valid equipment IDs on 3, explaining ten of the lost comparison leaves, and omitted two net-weight leaves on 11. Compared with A it regained two route names on 5 and one handling declaration on 2. That accounts for the fall from 581 to 572. Do not select one prompt for every field based on its schema acceptance.

On 3 the reader explicitly blamed invalid check digits, reporting 1 and 4. Three local functions agreed on the printed digits 0 and 2. I ran `is_valid_iso6346`, `iso6346_expected_check_digit` and `iso6346_check_digit` across all 442 historical equipment memberships in the revised bank. The accepted identifiers met the check and each altered last-digit control failed. The two omission detectors in [the current gate](../../src/document_ocr/labeling_agents/r35_validation_gold.py#L903) use different normalization. The earlier one recovers 437/442. [The later one](../../src/document_ocr/labeling_agents/r35_validation_gold.py#L1028) joins captured groups, recovers 441/442 and matches all 108 on the direct 53 with no extra distinct key. The remaining bank observation starts with an 11-character key fused to two more digits. A substring passes the permissive presence screen but misses the bounded inventory. Keep it as a scoped ambiguity. These counts compare to the historical labels and do not authorize a new fact. Always compute checksums locally and verify printed ownership before a model's omission can discard a valid equipment row.

## Two examples all the way through the reader and loader

I chose one full agreement needing a repair and one with no inventoried field difference. These are worked examples selected after comparison. I constructed the proposed target from the historical projection plus independent identity decisions, verified every B quote against the exact final strings and required every retained claim to overlap at least one region of its own independent review. A region match alone remains insufficient to certify semantics.

* Index 1 uses the active reduced policy's printed address convention. I included the repeated location fragment immediately before a phone caption, cutting at that caption. Copying that entire OCR region into the address triggers a genuine validation error. Both A and B added two handovers without evidence. I removed those two after checking the actual FCL/FCL line. The final proposal has 46 scalar leaves with 95 citations.
* Index 4 has independently headed bill and booking values that happen to be identical. Both survive. It also has a zero temperature setting, a reference-only notify, an explicit carrier, two registration bindings and date captions without readable dates. The proposal has 39 leaves and 55 citations.

Both passed ordered canonicalization, deterministic checks and loading through the real trainer configuration. The 198 regions reached the tokenizer without page cuts. Input lengths were 1,096 and 1,227 tokens. Labels including EOS were 461 and 614. Both examples round-tripped exactly with the production spatial collator at batch sizes one and two. `direct.private` holds these two demonstrations. `manual_queue.private` contains all twelve claim inventories, intervals, exclusions, disagreements and pending owner checks. Neither is a training source. No human sign-off or independent dataset-level acceptance is claimed.
