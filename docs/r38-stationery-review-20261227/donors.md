# Which stationery was tested, what survives OCR and how to verify it

## Scope and receipts

I compared the five-arm architecture report and the Arm 2+ certification report with the current bank, both audit JSONs, the profile planning and validation code, the packet selector, the stored cover OCR and the actual accepted extractor rows. I made no model calls, trained nothing and changed no production data. The selection replays below use the original target, keyed carrier identity, form style and seed. They do not predict the OCR results or the acceptance status of a rerender.

Both bank receipts reconcile, with different scopes.

| Phase | Bank and SHA-256 | Scope |
|---|---|---|
| `layer1c_cert_150_v5` | First 150 JSONL lines, `75cf132ff82ef1a3ee46b0cf11e5dfdb74b9d04cc59777f4db40c4a7b1aa38c9` | Recorded by both generation and build summaries. The exact prefix remains recoverable from the current file. |
| Current `layer1c_stationery_bank_v1_certified.jsonl` | 500 lines, `c0c82463f59aeabd46b3c3a03e51688bfe6cde43aecb997c2e43a5ac68cf6840` | Original 150 plus 350. The separate 500-profile audit JSON is a bank-only check. |

The sidecar has 500 matching profile payloads and cost entries totaling $0.519187. The [builder](../../scripts/build_flow_v8_stage3_dataset.py#L317) records the chosen profile in each row's clerk metadata. I replayed all 150 original choices exactly against the prefix. All 104 accepted first-page region arrays also match their raw OCR counterpart, allowing direct checks on model input.

| Original request IDs | Distinct profiles observed under 150 | Distinct profiles if selected under 500 | Unchanged assignments | Assignments from the 350 additions |
|---|---:|---:|---:|---:|
| All 150 | 91 | 130 | 3 | 108 |
| Same IDs as the 104 accepted | 72 | 96 | 2 | 74 |

On the 150 requests the larger bank changes 137 subtitles, 96 tier labels, 84 casing directives and 24 numbered-box flags. **Only 91 of the current 500 profiles have evidence of a rendered cover in this certification panel.** No new PDF, OCR or gate result can be inferred for those changed assignments. Preserve the byte prefix as its own version and pin bank digest, selector version and selected IDs with each run.

## Selection and coverage

[The selector](../../src/document_ocr/synthesis/flow_v8/stationery.py#L630) partitions by sea waybill status and whether a carrier is unbranded. Within that pool it samples by document seed, carrier ID, SWB flag and form style. The 500 eligible groups contain 394 branded non-SWB, 85 branded SWB, 20 unbranded non-SWB and **one unbranded SWB**. The brand fallback is unnecessary in this bank since all four pools exist. A large carrier, boutique, regional line and NVOCC are interchangeable within the branded pool. The other distinctions in the shipment, including number of originals and a multimodal document title, do not enter the profile choice.

To test consistency, I grouped branded rows by the exact normalized carrier name, full target document type and form style. Four groups recur across nine requests. Each switches profile across all its occurrences, and three switch tier. This is expected from the document seed in the key. It gives variety across otherwise similar bills and does not implement stable stationery per carrier. For persistent fictional issuers, bind a compatible family to the issuer, then sample a revision or a form subtype within that family. Include a document-specific compatibility check before choosing clauses.

The [planner](../../src/document_ocr/synthesis/flow_v8/stationery_bank.py#L848) uses separate modular expressions of the same index to obtain exact marginal rates. Their joint distribution is consequential.

| Measure | SWB | Other documents |
|---|---:|---:|
| Numbered-box directive in all profiles | 21/86 | 24/414 |
| Numbered-box directive in original 150 profiles | 8/26 | 6/124 |
| Numbered-box directive on accepted selections | 7/17 | 7/87 |
| Numbered party caption in accepted cover OCR | 6/17 | 6/87 |
| Same caption test on Real-149 | 2/27 | 9/122 |

The last two rows count covers with any OCR region beginning with an optionally parenthesized one- or two-digit box number, then a period or closing parenthesis and Shipper, Consignor, Consignee, Notify or Exporter, ignoring case. This is a separate targeted check from the report's overall numbering rate. The real denominators are small. The synthetic dependency is established before sampling, regardless of statistical uncertainty about live documents. Test for it as a possible shortcut to document type, along with stars, casing and clause presence.

Other evidence of uneven variety includes the following.

- All 500 have 36 full and 36 compact entries. The normalized full shipper–consignee–notify triple takes 156 values, the largest used 31 times. The compact triple takes 35, the largest used 280 times. [The clerk](../../src/document_ocr/synthesis/flow_v8/clerk.py#L5592) chooses compact on small or beside-caption boxes. A profile-level count overstates effective diversity for those slots.
- 475 profiles have all 11 cargo and nine freight functions. The remaining 25 omit at least one, within the validator's minimums. The [fallback titles](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4541) can still contribute printed language. Sixty profiles have a cargo-footer clause count different from their original plan.
- Every stored `admin_ref_style` is `shipment_ref`. The [parser](../../src/document_ocr/synthesis/flow_v8/stationery_bank.py#L815) replaces missing or unknown styles with this value. The stored parsed profiles alone cannot tell how much concentration came from the author versus normalization. [Administrative generation](../../src/document_ocr/synthesis/flow_v8/stationery.py#L517) can still vary individual reference strings.

## Meaning and safety checks

I reran [profile parsing](../../src/document_ocr/synthesis/flow_v8/stationery_bank.py#L595) on every stored profile using the original planned directives reconstructed for base seed 20261231. All 500 passed and reproduced their stored values. The reported zero validator violations is reproducible. It is a narrower statement than zero semantic conflicts.

### Two missed sea waybill cases

Both of the following pass the original profile checks. These are zero-based profile suffixes, under prefix `l1c_arm2p_20261231_`.

- **0462** says delivery proceeds without surrender of the document in one cover clause. In the next, one original shall be surrendered for cancellation upon delivery. This is a direct inconsistency inside the profile.
- **0379** allows delivery without production of the document in one clause and says, conditionally, that where required an original must be surrendered before delivery. This is less categorical and still requires review under the intended SWB rule.

[The regex](../../src/document_ocr/synthesis/flow_v8/stationery_bank.py#L205) recognizes constructions such as surrender of one original and one original bill of lading. It misses a modal verb between the original and the requirement to surrender it. When replaying the **current** bank on the same panel, 0462 is selected for request 45, a zero-original SWB, and 0379 for request 11. Both requests were rejected in the historical run which used different profiles. This proves reachability. [Clause choice](../../src/document_ocr/synthesis/flow_v8/clerk.py#L5300) depends on the layout and seed, so neither projected pairing establishes a printed contradiction on an accepted bill.

One upstream conflict is reproducible in the authoring instructions. The [example planner](../../src/document_ocr/synthesis/flow_v8/stationery_bank.py#L1134) specializes consignee and document number examples for SWBs while sharing the originals-caption pool. In the reconstructed 86 SWB tasks, 57 received three B/L-specific originals examples and 29 received two, counting explicit B/L or Bill of Lading variants. Twelve, including 0462, received the literal example “NUMBER OF NEGOTIABLE B/L ISSUED”. This is a conflicting cue alongside the SWB restrictions and a concrete reason to separate the pools. The original model response to a corrected prompt is unknown.

Separate cargo-dependent claims also need review. Profiles 0005 and 0398 contain an unqualified claim that the goods are not dangerous. An actual claim of this kind appears in row 65, a rejected bill with no dangerous-goods target. Others explicitly allow exceptions for declared goods. Validate applicability per clause. A blanket ban on mentions of dangerous goods would also remove valid notices.

### Cases printed on accepted covers

Rows refer to the zero-based suffix of `fv8_990001_`. Region offsets are zero-based in the accepted cover's native OCR order.

| Row | Direct observation | Interpretation |
|---|---|---|
| 23, 26, 48, 136 | An Original subtitle at offsets 4, 5, 12 and 6 respectively, with printed zero originals at 109, 40, 115 and 88 | Four of nine accepted zero-original B/Ls have an edition cue in tension with the entered count. All four cues originate in the selected profiles. |
| 21 | Multimodal Transport Document at 1, then a Bill of Lading subtitle at 5 | The heading and subtitle come from different sources. The subtype-specific heading cannot by itself enforce title consistency. |
| 28 | Sea Waybill at 1, Waybill No. and Bill of Lading No. at 4 and 5, then a B/L originals caption at 70 | The two number captions already exist on the blank. Profile 0079 has Waybill No. for both long and compact number captions. The duplicate introduces a separate generic B/L caption. |

The [clerk's selection path](../../src/document_ocr/synthesis/flow_v8/clerk.py#L2213) uses the profile on a first occurrence and can switch to [generic variants](../../src/document_ocr/synthesis/flow_v8/clerk.py#L105) on subsequent occurrences. I called the actual selector for first and second occurrences with each of 86 SWB profiles, seeds 0 through 9 and one set of used captions per pair. Of 860 second choices, 430 read Bill of Lading No., 202 read B/L No. and 228 read Document No. This establishes a mechanism for the mixed caption. This branch test leaves the prevalence of repeated slots open.

Use proportional checks. The legacy template vocabulary often crosses types in real bills too. At least one of the full or compact originals captions refers explicitly to B/L in 46/86 SWB profiles. This surface appeared within an OCR line on 6/17 accepted synthetic and 6/27 real SWB covers. Among 17 real B/L covers with zero labeled originals, nine also contain must be surrendered or shall be surrendered in normalized cover text. Routine printed conditions have different evidentiary value from an explicit edition mark or an entered count. This checks internal consistency for supervision. Legal validity is outside this review.

### Idiom provenance

Replaying [the idiom miner](../../src/document_ocr/synthesis/flow_v8/stationery_bank.py#L392) on the configured historical 600 train rows and the [prompt planner](../../src/document_ocr/synthesis/flow_v8/stationery_bank.py#L1134) yielded 10,500 example placements across 500 planned payloads. I inspected the 135 distinct literal strings among the 143 role/string pairs. I found generic captions and OCR artifacts, including a misspelled clause reference and a merged reference/port heading. I saw no identifying shipment or contact details in this reconstructed set.

The source used here hashes to `ad917e7b5fbbe3e30be5dd7eae580a187d57d3df26620c2be115bc43cf23f07e`. The bank receipt names a source path, and the cache stores parsed profiles plus cost totals. These do not independently prove every historical payload, split, or remote retention setting. The miner checks filename substrings and textual exclusions. A renamed mixed input could bypass the filename screen. Bind future runs to a split manifest, source and prompt digests, the approved literal set, and immutable bank versions. Keep any private provenance locally.

## A surviving lexical fingerprint

The reported median prose Jaccard measures pairwise overlap of three-word sequences in selected prose fields. It is possible for long clauses to be almost all unique while sharing synthetic phrasing that rarely occurs in historical OCR. I tested five short expressions identified during this audit. Normalization lowercases and extracts contiguous ASCII letters and digits as words. A hit requires the entire expression as consecutive words **within one authored string or OCR region**. No language model or classifier was fitted.

| Expression | Current bank, 500 | Blank OCR, 150 | Filled OCR, 150 | Accepted, 104 | Real Val+Ext, 149 | Real train, 600 |
|---|---:|---:|---:|---:|---:|---:|
| shall indemnify | 445 | 74 | 74 | 50 | 0 | 0 |
| standard terms and conditions | 272 | 26 | 26 | 18 | 1 | 0 |
| shipper warrants | 481 | 64 | 73 | 49 | 0 | 0 |
| reserves the right | 133 | 25 | 26 | 20 | 0 | 0 |
| issued in the number | 425 | 63 | 63 | 44 | 0 | 0 |
| At least one | 500 | 135 | 136 | 93 | 1 | 0 |

In 92 of 104 accepted bills, at least one identical expression appears in the assigned bank profile, its blank cover OCR and its filled cover OCR. This locates a strong difference upstream of the entered shipment data. Of all profiles, 486 have a hit specifically in cargo footers, 458 in cover clauses and 420 in additional clauses. Compare [the authoring brief](../../src/document_ocr/synthesis/flow_v8/stationery_bank.py#L270), which repeatedly solicits indemnities, warranties and a stock formulation for originals.

Real documents repeat too. The seven-word sequence “in apparent good order and condition unless” appeared on 274/600 train and 46/149 real evaluation covers versus 1/104 accepted synthetic covers. The sequence “of containers or other packages or units” appeared on 271/600, 43/149 and 0/104. Those frequencies argue for matching the **functions, placement and recurrence** of real text before rewarding more paraphrases. They do not justify substituting a new mandatory phrase list.

As an additional check I indexed normalized eight-word sequences unique to one profile among all 500. For each OCR cover I counted distinct matching sequences per profile and abstained on ties or zero hits. The unique leader recovered the actual assigned ID on 141/150 blank covers and 100/104 accepted filled covers. Even a requirement of ten matching sequences retained 86/104 correct assignments. Ordinary maritime wording can also give spurious nearest profiles on real covers. Profile attribution shows that repeated choices remain observable in input space. It does not prove a false KIE shortcut or memorization of real documents.

## What to verify next

1. Preserve the 150 prefix as a control. Compare the 500 version paired by request and layout. Force every profile through representative compatible layouts, including narrow and repeated fields. Separately sample the intended production mixture and measure both before and after acceptance. A coverage experiment and a traffic estimate require different denominators.
2. Bind all printed alternatives for a document to explicit facts about type, issue status, number of originals and cargo. Exercise positive, conditional, negative and contradictory wording. Test both short and full captions, repeated labels and clauses combined on the same page. Keep authentic generic stationery where it does not assert a conflicting fact.
3. Re-estimate clause topics and frequency by document family and location from approved aggregate training observations. Couple revision and caption conventions to carrier identity. Compare resulting joint features with matched real traffic, checking that the profile mix and surviving compact variants provide the intended diversity.
4. Reserve unseen issuers, profiles and source groups for a new check. The expressions here are post hoc diagnostics. Measure fresh lexical differences and extraction-relevant effects under controlled changes to the stationery alone before interpreting any classifier gap as a performance loss.
