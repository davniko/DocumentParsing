# Blind review of identity and carrier evidence on the 12-bill pilot

I read the final anonymized Paddle regions of all 20 pages in pilot order, preserving page boundaries, empty-region indices, column positions and continuation context. The first-pass system prompt in `src/document_ocr/labeling_agents/r35_validation_gold.py`, labeling reference V2 §§17.3–4 and `PartyIdentifierR35` governed interpretation. I did not consult candidate answers, old targets, original PDFs, images or outside data. This is one independent AI reading for comparing proposals. It does not certify training labels.

## Inventory before comparison

| Item | Finding |
|---|---:|
| Proposed typed identifier instances, counted by owner, type and literal | 30 |
| Shipper / consignee / first notify | 13 / 13 / 4 |
| Tax identification / VAT / importer-exporter / commercial registration | 13 / 12 / 4 / 1 |
| Of 30, those flagged for policy review | 5 |
| Carrier names with an OCR witness | 12 |
| Explicit SCAC positives / negatives | 1 / 11 |
| Unambiguous ordinary B/L / waybill / dual-title review | 8 / 3 / 1 |
| Shipment ACIDs to exclude / printed occurrences | 12 / 17 |

The five review flags leave 25 proposed primary identifiers without those flags. Count exact owner, type and caption-free value together. Also report owner plus value independent of type to separate omissions from type disagreements. An additional provisional code in a registration-type cell, a repeated generic exporter declaration and a shortened VAT example are recorded for adjudication outside the 30. A competing interpretation for one of the 30 is also recorded. The sidecar includes plausible carrier spellings and competing title mappings. Do not treat every disagreement as proof of extractor failure.

## Why these cases matter

- In 11 of the 12 documents, a real party value also occurs inside the shipment ACID. This affects 17 of the 30 candidate triples. I checked that each of the 30 retains a separate literal witness after removing the ACID at its cited locations. One physical region can contain both an independently headed VAT and an ACID, so dropping whole regions discards valid labels.
- Four bills explicitly print the same identifier under two fully populated party roles. Preserve the role-specific witnesses. An explicit same-as notification with no independently attributed data is a different case. Three bills have separate tax and VAT captions for the same normalized value within an owner. Uniqueness under the schema is defined by the pair of type and literal within owner. The decision to retain two semantic facts requires the two captions.
- Five proposed identifiers on four bills have their independent value witnesses only on later pages **within the selected evidence**. Two declarations have the registration-type heading on the cover and the actual type or value on an attachment. Another carrier's full legal name is anchored on an attachment after a local agent signature. Do not stop at the first page or take the nearest company.
- Only one bill has the required explicit SCAC heading. Its value differs from the prefix of the bill number. Another displays a plausible stand-alone code without the heading. Preserve this negative.
- A title combining two alternative document classes needs an explicit precedence convention. The policy lists both titles separately. A company signing as agent and the principal immediately following that phrase should be evaluated separately from accent or spacing variants in other mentions.
- An anonymized 18-character exporter registration retains a country cue but lacks both the stated characteristic prefix and an explicit unified credit-code caption. I preferred the literal generic registration class and flagged the subtype. Another identifier resembles a specific national format but is explicitly declared as VAT. Preserve the declared type unless a supported policy exception applies. Distinguish a repeated generic exporter ID from a second independently typed registration and keep the link between a complete VAT and a shortened version for review.

## Replay and scope

The private inventory is keyed by pilot case and document ID. Source digest and joined OCR digest are distinct. Evidence uses zero-based page and native region indices including empty positions. The replay verifies pilot order, unique document joins, raw text hashes, Paddle validation and serialization, all evidence anchors, literal strings, schema validity of typed IDs and explicit exclusions. A second check removes the full ACID before confirming each proposed party value at an independent location, including same-region evidence. Replaying a second time reproduced the inventory byte-for-byte.

The sample was selected to exercise difficult cases. These counts describe the reviewed bills. They cannot estimate population prevalence or single-pass accuracy. Unresolved policy alternatives should be reviewed before a final precision or recall score is published.
