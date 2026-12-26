# Native donor identity and retained-text audit

This appendix records the family map and the native selection checkpoint `all6`. It covers a donor baseline under development. The numbers below describe that checkpoint only. Later selections may use different eligibility checks and family allocations.

## What was reviewed

I read the title, issuer or signature, explicit code, party-registration cues and relevant surrounding OCR for one replay from each of the 143 available native families. I used the final Paddle regions, positions and text. I checked secondary mentions in cargo, declarations and continuations. I did not consult external public company registries or ask an external model for these assignments. This is one manual AI review plus programmatic checks. It is not human certification.

The governing references were §17.3–17.4 of `BILL_OF_LADING_LABELING_REFERENCE_V2.md`, the current pass-one prompt in `src/document_ocr/labeling_agents/r35_validation_gold.py`, the identifier descriptions in `src/document_ocr/label_schemas/bill_of_lading_r35.py` and the direct-arm policy in `docs/r38-donor-refresh-checks-20261226/policy.md`. The current operational prompt resolves the older geography and owner conventions.

* A title saying “bill of lading for ocean transport or multimodal transport” is an ordinary bill. An express waybill banner controls the category even if a nearby horizontal label says B/L number. A signature naming the principal takes precedence over a branch, signing agent or brand. I retained printed legal wording and OCR spelling. A logo or bill prefix does not supply a SCAC. Require an explicit SCAC label and two to four uppercase letters. A damaged alphanumeric code remained absent.
* The printed cue and owning block determine the identifier type and role. Several legacy operations named an importer tax ID actually printed an importer registration number. In one family, operations named for the shipper supplied the continuation of the first notify party. A starred commercial-register line, matching starred tax continuation and start of a second numbered notify block resolved the owner. The first notify party's actual contact fields agreed in all 69 sibling replays.
* Keep separate explicit types on one party. A registration number, a VAT number and a tax ID can each be stated under their own captions even when their values match. Suppress the generic importer or exporter ID repeat when the same ID has a more specific label, and suppress proven shorter renderings of the same prefixed ID. Across six families this removed seven redundant assignments. I checked equality or full suffix containment across all sibling replays and read both captions. A short common substring alone does not establish a repeat.
* A shipment filing number cannot be a party registration. Eleven children in one family printed a 19-digit numeric exporter identifier separately from the ACID. The current gate rejects all such values by shape. They remain excluded. This illustrates a genuine mismatch between a policy by meaning and its stricter implementation by shape.
* I used the commercial importer. When the consignee is absent on a bare order or a financing bank, importer IDs can belong to the first actual notify party. A literal same-as reference cannot own a separate identifier. I withheld solitary VAT or registration numbers with no attributable owner. In one form the ISO country appeared as part of the preceding consignee country caption and the number followed it. In two others the VAT prefix belonged to the identifier, supported by a separate repeat or a direct VAT-value caption.
* Explicit exporter-country contradictions prevent assigning that declaration to the shipper. Separate positive evidence, such as a shipper tax ID printed directly in the shipper box, remains valid. The country check used the project's pinned country registry and inspected exceptions including wrapping, aliases and an address that did not print a country. The registry scan is a diagnostic. Its absence of a match does not assert a conflict.

## Family and replay evidence

| Observation | Result |
|---|---:|
| Reviewed families | 143 |
| Ordinary bills / waybills | 108 / 35 |
| Proposed names / explicit codes | 142 / 49 |
| Proposed party identifier assignments | 344 |
| Families clear on this review alone | 133 |
| Families still withheld | 10 |
| Child replays under withheld families | 153 |
| Families clear with a name / code | 133 / 45 |
| Families clear with any party ID | 129 |
| Assignments across clear families | 321 |

The ten holds cover competing owners or incompatible importer and exporter attribution, an unowned credit code, inconsistent country assignments among siblings and disputed issuer or signing-agent attribution. Some are viable under a future per-child review. A clear family still needs separate checks for every child, including the rest of the target.

The reviewed IDs among the 133 clear families are distributed across 149 consignee, 131 shipper, 36 first notify and five delivery agent assignments. There are 129 importer or exporter registrations, 102 tax identification numbers, 54 VAT numbers, 29 commercial registrations, five other party identifiers, one EORI and one tax registration number. The small counts in the last three categories are a limitation of this sample.

For all 3,358 child replays I checked source identity, page validation and exact Paddle serialization, title evidence, issuer text or its reviewed parts, explicit code evidence where used, and typed identifier values. Each assignment is linked to a source operation and its physical spans. The panel and child have to agree on the source. Of 8,132 proposed child assignments including held rows, 8,104 had the identical operation key and source spans. All 8,104 appeared in the rendered OCR, had non-reference party owners and passed the schema check. For 7,125 with an identifiable same-line cue in the panel, that cue also appeared with the value. Multi-line and ambiguous cues require the manual reading. The 28 missing exact keys were confined to three families with shifted owner offsets. The selection logic allows a unique equivalent semantic owner only if the physical source spans including original text match exactly.

## What reached the measured checkpoint

The private family map has SHA-256 `6e079aeb70a5da7c1c8a9891cd0d8f700c9a26a6220647214480c3d0a1e71468`. The `all6` native selection has SHA-256 `ee8c6e055c7dfbde18a757a89f4c1e6cdb1aea9f28880b80c975b1eb99137d01`.

| Evidence at this checkpoint | Eligible pool | Native selection |
|---|---:|---:|
| Children | 1,544 | 641 |
| Families | 75 | 75 |
| With at least one typed ID | 1,495 | 613 |
| Individual party IDs | 3,745 | 1,516 |
| Span-proven aliases among these assignments | 6 | 5 |
| Contiguous issuer readings after whitespace normalization | 1,357 | 588 |
| Issuer readings split across intervening text | 187 | 53 |
| Explicit SCACs | 545 | 273 |
| Waybills | 494 | 211 |
| Delivery agents | 534 | 205 |
| Literal same-as first notify references | 475 | 169 |

The count of identifiers in the 641 selected documents breaks down into 701 importer or exporter registrations, 430 tax IDs, 217 VAT numbers, 159 commercial registrations and nine tax registration numbers. Only 28 exact issuer name strings occur and the largest accounts for 246 documents. The number of document families overstates the diversity of issuers.

I independently joined the native and reserve subsets to the pool. All record digests matched, the two subsets were disjoint and their union matched the pool. I compared the complete ordered pages and raw OCR to the replay and rebuilt the sets of owner, type and literal from the reviewed map. All 3,745 assignments matched the projected labels. The 53 split issuer names in the selection are noncontiguous in linear OCR. Their component text is present and the projection uses an additional spatial proof. This check verifies consistent projection of the reviewed interpretation. A consistent semantic error in the original family reading could still survive.

Two families retain unassigned company-registration statements under the printed-evidence rule. In nine selections a declaration follows a complete consignee VAT statement but has no explicit owner of its own. In another ten it follows the shipment import reference. The latter value partially resembles the shipper tax ID but is different. I withheld the additional ID in both cases. These are uncertain omissions, suitable for a separate ownership check. No same-as item acquired an identifier. All 169 first-notify references had a visible same-as phrase.

In the 641 selected documents, 102 shared identifiers occur across two roles on the same document. Both roles have the same normalized name in every case. The corresponding number across the full eligible pool is 226, with no different-name matches. This check removes punctuation and case for this comparison only. A blanket ban on repeating an ID across roles would reject valid cases.

## Residual effects and controls

I compared repeated whole OCR regions across sibling replays and inspected candidate static contact, date, service and cargo strings. The 75 eligible families contained 7,037 distinct family-and-region-text pairs recurring in every available sibling of their respective family after whitespace normalization. A recurring phrase may be deliberate, coincidental, or a stale field. I also scanned the exact replaced source spans against all 1,544 eligible final texts.

* Across 31,157 changed spans containing at least seven digits outside the separate equipment and email classes, 3,279 changed equipment-shaped spans and 839 changed email-like spans, no complete changed source literal survived after stripping non-alphanumeric characters and folding case. This only tests the tracked spans. It cannot certify anonymization of untracked content, fragments or screenshots. Static corporate phone numbers, addresses, public registration strings and carrier emails survived in letterheads and footers. Two forms retained a company card in a numbered box with no role caption. That card alone cannot justify a forwarding-agent target. Keep the records private.
* On the native selection, 45 cases with a destination-agency phrase and no delivery-agent target are from five freight-table families. The phrase is in the collection business unit column. A company in the adjacent payer column does not acquire a delivery duty. In one family the first-page collection unit was generalized but a later fee retained the original geographic office on another page, affecting nine selected children. Another fixed office remained in the payment grid of a second family. The office names can distort geographic realism even where no target is wrong.
* Twenty-eight selected records had a detectable conflicting exporter-country declaration. The disputed shipper assignment was omitted, with eight retaining independent evidence from the shipper block. A fixed letter-of-credit date survived in ten documents. This is a separate transaction date. Its presence does not support replacing the bill issue date.
* The strongest ambiguity concerns load mode. Forty-six selections across seven families had only the numbered line “5. FCL” in additional clauses and received FULL_CONTAINER_LOAD. A different family had that line plus an explicit FCL/LCL declaration in the body in nine selections. Its target correctly used FCL_TO_LCL. The R34 service policy allows explicit FCL and precludes deriving it solely from container rows. It does not settle whether this recurring clause is an operational choice. Treat this as a separate review stratum, and never let this footer override a more specific body declaration. A count of ambiguous cases does not establish a count of label errors.
* Among 333 selections with a recognized standalone or total-container count, all matched the number of equipment entries. All 28 temperature targets had Celsius wording or a temperature line ending in C. Twenty metric-tonne gross weight targets had both the labelled MT amount and a kilogram display. Five differed by less than half a kilogram after conversion, consistent with rendering tonnes to three decimal places. They do not prove a factor-of-1,000 error. I found no contradiction under the explicit stand-alone freight, paired CY, FCL/FCL, LCL/LCL and FCL/LCL checks.
* Within family and role there were 1,967 distinct printed party names for 1,967 occurrences, and within family, role and type, 1,516 distinct identifiers in 1,516 occurrences. All 1,156 family-and-equipment pairs were distinct. The corresponding distinct counts for gross weights and descriptions were 631 each in 641 records. One family repeated the same vehicle description and gross weight in nine of ten children. Another repeated a description and weight in two of nine, varying the HS suffixes. An unchanged original weight in the latter family appeared in 18 eligible records and matched both header, equipment line and target every time. Eighteen eligible records retained a source commodity phrase inside longer descriptions. They all included it in the target. These repetitions limit diversity even though the corresponding labels have direct evidence.

## Reproduction and limits

The private checkpoint retains `manual.tsv` and the panel hashes, region references, operator names and exact printed values under `evidence.jsonl`. No source literals or per-document identifiers are needed in this appendix. Rebuild the map with `bind.py`, replay with `verify.py`, inspect exporter declarations with `countries.py`, then run `selected.py`, `static.py`, `residue.py`, `measure.py` and `invariants.py` with the selection directory name as their single argument. The all-replay pass took 4.20 seconds with 45,084 KiB peak resident memory. The independent all6 pool, reserve and selection comparison took 5.14 seconds and 63,592 KiB. These are local CPU audit costs, with no training or network calls.

These results apply to the observed native children only. The reused forms carry fixed issuer conventions and unresolved disclosure choices. The tests do not establish completeness of unlabelled fields, authorization for redistribution, or an improvement in extraction accuracy.
