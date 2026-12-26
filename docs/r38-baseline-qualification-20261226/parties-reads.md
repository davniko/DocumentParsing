# Comparing direct extraction and evidence claims against the blind identity review

The pilot uses 12 bills and 20 pages from the revised training-only selection. A was asked for a direct sparse target. B was asked for individually cited claims. Both used the same DeepSeek model and observations. They are separate readings with potentially correlated errors. The blind inventory was fixed before I opened either answer. This compares their coverage of identity, title and carrier fields only.

## Matching rule

I verified the prior inventory digest, the panel and native OCR digest for each answer, then grouped B's type and literal by exact indexed path. Within each bill I compared unordered triples of **owner including notify index, type and literal OCR value**. Punctuation, accents, case and prefixes matter. A second table measure drops type, deduplicating by owner plus literal in both reference and answer. This deliberately collapses some registrations which have two supported semantic types. I retained the original 30 preferred triples, including five policy flags. No answer was used to change a reference. Code positives require an explicit SCAC heading. The ambiguous dual title was set apart in advance.

The denominators are tiny and deliberately challenging. Counts below measure proposal agreement with a single independent AI review. They do not measure certified precision, real-world frequency or extractor F1.

## Results

| Identity check | A direct | B with sources |
|---|---:|---:|
| Proposed typed identifiers | 33 | 31 |
| Exact matches to 30 preferred triples | 27 | 26 |
| Of 25 without a prior review flag | 24 | 24 |
| Of five flagged in advance | 3 | 2 |
| Distinct owner and literal proposals | 30 | 29 |
| Preferred owner and literal pairs found | 28/28 | 28/28 |
| Bills with exactly the preferred set of typed identifiers | 7/12 | 7/12 |
| Exact preferred legal carrier spelling | 8/12 | 12/12 |
| Explicit SCAC positive / correctly absent negatives | 1/1 and 11/11 | 1/1 and 11/11 |
| Unambiguous document types | 11/11 | 11/11 |
| Shipment ACIDs emitted anywhere among target values | 0 | 0 |

**The digits and owners are usually recoverable. The failures here concern what each mention means and which mentions deserve separate targets.** All 31 proposed B identifier pairs have exact nonempty source quotations and each literal survives in its own cited text after removing the full ACID. B cites an exclusion containing the complete ACID for every bill. Those exclusions cover 16 of 17 occurrences, missing one bare repetition in case 9. That does not change the target.

Agreement by itself would miss consequential decisions. Nine complete identifier sets match between readers. Six of those nine match the preferred inventory. Of 30 triples in common, 26 match the inventory. The union contains 34 triples and covers 27 preferred ones. Across the two readings, at least one reproduces the preferred complete identifier set in eight bills. A later policy decision could change preferred answers, especially on repeated registration values. The one unflagged identifier missed by **both** readers is the company registration spanning a page break in case 6.

Both readers emitted all preferred owner and literal pairs, each independently supportable outside ACID. B supplies explicit quotations for its own choices. For A, this conclusion uses the independently checked blind inventory. The typed-value joins alone cannot tell which occurrence A relied on. In case 9 even a correct owner and literal match can conceal a missing type, since two types share that literal.

A's four legal-name differences divide into one brand, two agent choices and one expanded legal suffix. The two agency distinctions have the clearest operational consequence. B's precise success on 12 names makes the source-based read promising for that field. This comparison has no independent seed replication and the same model saw each bill twice under different output instructions.

## Case decisions

Case numbering follows the sealed pilot, starting at one. Region notation **p/r** uses the zero-based page and native region index. Only reasoning and field types are published. Raw quotations remain private.

| Case | Review of the proposals |
|---|---|
| 1 | Both read a generic exporter ID. The cover ends its declaration at 0/79 with registration **type**, the continuation supplies VAT at 1/12 and exporter ID at 1/13. B actually cites 0/79 and 1/13 for type, skipping the decisive 1/12. A raises an ambiguity. Prefer VAT and retain the separately headed in-box tax declaration at 0/13. The values share digits after separators are removed. A takes the header brand. B gets the legal carrier at 0/124, followed by its trade style at 0/126. This is a carrier naming preference, distinct from selecting a different company. |
| 2 | Both retain the one shipper VAT. Carrier registrations in the right column do not supply a consignee or notify identifier. Both select the legal name at 0/83. The order heading concerns negotiability and leaves the B/L title intact. |
| 3 | Both retain the shipper VAT and the same tax ID printed separately for consignee and notify at 0/21 and 0/33. Both distinguish the carrier's own registry details from party identifiers and use the explicit carrier signature. |
| 4 | Both select ordinary B/L, the preferred reading given the first title and repeated B/L number captions. The second title explicitly permits multimodal use. Keep this dual title outside the unambiguous score. A selects the signing company, despite warning that it signs as agent. B correctly follows 0/106 → 0/108 → 0/109 to the principal and preserves the accent in that mention. A close variant in the delivery box is evidence for a distinct role. Both VAT roles are correct. |
| 5 | Both retain shipper exporter registration and importer VAT. The latter also occurs as booking and bill number. The literal is supported in its own role at 0/55. Both omit the four-letter code beside the title because a SCAC heading is missing. Both choose the intact footer company. |
| 6 | Both again choose generic exporter registration. Follow 0/69 to 1/6 and 1/7. The specific type is company registration, explicitly mapped to commercial registration in the operational prompt. B cites only the generic exporter ID line 1/7. A takes the company at 0/125–126. B follows the signature through 0/134 to the carrier and correctly retains the unusual OCR spelling. |
| 7 | A adds a code-like fragment from the registration-type field at 0/66. B flags the ambiguity and uses only the explicit exporter ID at 0/67. Prefer B. There is no separate ownership or identifier caption for the earlier fragment. Both recover a damaged notify name using the clearer consignee and corroborating details. Preserve that as cross-block evidence requiring review. The notify block alone cannot supply that entire name. |
| 8 | Both use exporter registration and consignee VAT. The Chinese registration is 18 characters but the final OCR has neither the stated prefix nor a USCI caption. Keep the explicit type from 0/49–50. The title is the policy's ordinary B/L for ocean or multimodal transport. |
| 9 | Both find the sole explicit SCAC on 0/10, repeated at 1/6. The bill prefix differs. Both associate the separate full notify tax block correctly. A retains both the consignee tax ID at 0/32 and the same digits labeled as importer VAT at 1/28–29. B explicitly suppresses VAT as a duplicate. Under the proposed owner plus type plus value distinction retain both separately captioned registrations. This choice needs a consistent policy across the bank. |
| 10 | Both identify the 15-digit UAE shipper value and classify it as tax registration. The blind inventory used tax identification from a generic Tax No caption at 0/11. The operational prompt expressly maps TRN, with no explicit rule for this wording. Keep the subtype unresolved. The same value reappears as foreign exporter ID at 0/81. A adds OTHER, B adds exporter registration. Prefer one underlying tax fact unless the generic use is independently meaningful under a stated duplication rule. Both consignee and notify tax roles are correct. A uses the expanded legal suffix from 0/25 and B the signed abbreviation at 0/133. Both name the same carrier. |
| 11 | Both retain the four preferred facts and also the shipper's shortened VAT in 0/64. It is an exact suffix of the full entry at 0/8 with the same registration type. B notes possible duplication. Keep the two mentions linked while deciding whether the shorter string is also an independent target. Unlike case 9, B keeps both the in-box VAT and cargo tax captions for the same consignee digits. Their order of appearance is reversed across the two cases. Both readings recover the separately printed notify VAT and exclude the adjacent shipment ACIDs. |
| 12 | Both recover both registration types and owners from 1/18–24 and the full legal carrier at 1/62–63. Here the type and value are on the same rider, unlike cases 1 and 6. This is a useful control for the ability to read a later page. The missing cross-page link is a specific point to test on further documents. |

## What should change in review

1. **Keep the whole declaration.** Link the exporter registration-type heading, any wrapped or continued type, the owner-specific caption, its actual value and its country. Resolve the specific printed type before using generic exporter identification. A new shipment boundary, a conflicting country, a gap in the chain or more than one credible referent needs a decision. A complete quote of the number alone certifies its characters.
2. **Read the signature as a relation.** Capture signer, agent language, principal, capacity, trade style and separate delivery role. Prefer the explicit contracting principal when established. Preserve OCR spelling and record any equivalent wording. The current schema description permits a brand while the operational prompt asks for the legal carrier. Fix that precedence before strict string comparisons. A delivery agent need not be the carrier, and a carrier can also be the named delivery contact.
3. **Keep separate identity witnesses when their owners or tax captions differ.** Deduplicate identical type and value within one owner. A generic repeat, a shortened VAT, an anonymized format and two explicitly different titles for the same digits require different decisions. Reject shipment ACID as party evidence even if it contains the exact digits. Retain the legitimate in-box number when both appear together.
4. **Review silent agreement.** Send incomplete chains and role conflicts for a targeted second look even when both readers agree and all quotations are exact. A handoff needs the relevant neighboring claims and OCR spans, including the first declaration lines on the next linked page. Never auto-promote a union of answers.

### Review workload screen

On the frozen 53 and 200, I uppercased each nonblank OCR region and counted documents with the literal phrase `AS AGENT FOR` or `AS AGENTS FOR` in at least one region. That yields 24/53 and 85/200. Requiring the phrase to be followed in the same region by optional THE, CARRIER and a letter after optional whitespace or punctuation leaves 11/53 and 42/200. Separately, a region containing `EXPORTER REGISTRATION` and ending in `REGISTRATION TYPE` plus optional punctuation occurs on 3/53 and 9/200, with at least one nonblank region on the following page on 2/53 and 6/200. These are review queues. They include boilerplate and can miss OCR damage, split captions or other languages. No labels were generated by this screen.

### Verification

The blind reference checksum starts with `235608e8648a`. The revised panel checksum starts with `f253145ea400`. Private replay scripts compare the bound request evidence with the exact anonymized OCR pages, enumerate A and B pairs, preserve ambiguity flags, inspect how each B party-ID literal and type are cited, and compute overlap and review counts. The qualification ledger was read without modifying it. No provider calls, corpus edits, training or promotion were performed by this comparison.
