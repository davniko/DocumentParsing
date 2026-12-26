# Field evidence and transfer audit for Flow v8 Phase 5 and Stage 3

[Main review](../r38-flow-v8-phase5-independent-review-2026-12-26.md) · [Methods and replay](replay.md)

The clearest remaining discrepancy I can trace from generation options through OCR to an actual wrong output is **the absence of exporter country and country-code declarations next to shipper identifiers**. They teach the model to distinguish an actual identifier from a nearby country value. A second issue concerns interpretation of the results. D finds almost as many fully correct identifiers as Option B on the same readable predictions, while emitting many more wrong identifiers.

This review used saved predictions, training and real JSONL inputs, raw generation manifests and the current source, offline. All counts below are aggregate. This field comparison uses the archived generations. The two real panels have been consulted repeatedly during development. Treat this as diagnosis on those panels. Future confirmation needs separate data.

## 1. A requested training contrast disappears before OCR

The relevant files are under `src/document_ocr/synthesis/`.

- `direct_layout/r35_scenario_sampler.py` lines 2969–2981 and 3199–3200 sample and export the shipper's actual country and code. That information can legitimately occur near an exporter ID. The R35 schema at `src/document_ocr/label_schemas/bill_of_lading_r35.py` lines 77–89 and 176–196 requires a registration type and value. Country text does not become an identifier.
- `direct_layout/html_realizer.py` lines 3088–3089 and 5895–5914 consume both options and insert labeled declarations into the cargo text.
- The Flow v8 package has no direct consumption of those two options. `flow_v8/clerk.py` around 3683–3692 appends the ACID and demurrage material and then the cargo-party ID entries. Joining accepted records by ID to the manifests, including D's separate top-up manifest, shows how much supervision was requested. The observed OCR count uses the uppercase ASCII-alphanumeric concatenation of all regions and searches for EXPORTERCOUNTRY. That also catches the prefix of EXPORTER COUNTRY CODE.

| Source | Documents | Both flags populated | Country wording | Country-code wording |
|---|---:|---:|---:|---:|
| Phase 4 | 1,488 | 305 | 0 | 0 |
| C | 1,488 | 310 | 0 | 0 |
| D | 1,488 | 312 | 0 | 0 |
| Option B | 1,488 | — | 303 | 303 |
| R37 v2 | 1,488 | — | 472 | 472 |
| Val | 60 | — | 21 | 18 |
| Ext | 89 | — | 36 | 29 |

I checked predictions for a narrow, observable error. The OCR region must contain EXPORTER COUNTRY followed by a name, a NAME field or a CODE field. After removing separators a name must be alphabetic with at least three letters, a code alphabetic with two or three letters. A predicted shipper ID must equal the entire trailing normalized field. None matched a gold party ID on that document. This procedure misses split or merged lines and aliases. The same-value test does not identify a model's internal attention.

| Run | Val valid JSON | Wrong names or codes as shipper IDs | Affected documents | Ext valid JSON | Wrong names or codes as shipper IDs | Affected documents |
|---|---:|---:|---:|---:|---:|---:|
| Phase 4 | 43 | 12 | 8 | 64 | 16 | 12 |
| C | 48 | 5 | 5 | 71 | 13 | 12 |
| D | 38 | 3 | 3 | 64 | 8 | 7 |
| Option B | 53 | 0 | 0 | 77 | 0 | 0 |
| R37 v2 | 55 | 0 | 0 | 68 | 0 | 0 |

On the same C, D and Option B valid outputs there are eight Val and sixteen Ext bills with detected exporter-country wording. C makes two and seven such errors, D one and eight, Option B zero and zero. D also emits the unsupported type `COUNTRY_EXPORTER_REGISTRATION_NUMBER` six times on the shared Val set and seven times on shared Ext. Those events overlap the country-value errors only in part.

An in-memory sensitivity test removed only predicted shipper IDs matching those suffixes without consulting gold during removal. On each model's Ext JSON-valid subset, the official composite changes from 0.81055 to 0.81344 for C and 0.82585 to 0.82790 for D. D's valid schema count increases from 27 to 30 of 64. On Val the composites change from 0.85064 to 0.85271 and 0.84687 to 0.84834. These small effects quantify one specific error. They do not predict the effect of training or justify a production filter.

**Proposed training contrast.** Render the existing country options when truth supports them, in varied relative order and proximity to actual importer and exporter registrations. Preserve the surrounding typed registrations and the distinction between company country, code, ID and filing reference. Instrument requested, placed, OCR-visible, and target-bound counts separately. Evaluate matched examples with the declarations added, relocated and omitted. Measure both false IDs and true-ID recall. Keep examples with no true ID in this test.

## 2. What the party-identifier scores actually mean

The external `diagnose_exp_d_deep.py` groups list indices into wildcard path names after official list alignment and tests equality on the aligned original paths. The implementation in `src/document_ocr/training/metrics.py` at 444–515 casefolds values, aligns lists and scores leaves, including parseable outputs with unrelated schema failures. A type and a value can each earn partial credit. Grouping by shipper, consignee, notify and agent can yield dramatically different numbers. A low-scoring selected path cannot stand in for every identifier.

These measurements use the final files restricted to documents on which **C, D and Option B all parse**, 28 Val and 51 Ext. The independent stricter test counts a multiset of (role, within-role party index, type, uppercased verbatim value) per bill. ID list order is irrelevant and duplicate predictions incur a cost. Notify order remains explicit in this test. Dropping the party index produced the same totals here.

| Panel | Run | Correct / predicted / gold tuples | Tuple F1 | All official PID leaves F1 | Shipper IDs predicted / gold | Shipper type leaf F1 |
|---|---|---:|---:|---:|---:|---:|
| Val | C | 47 / 72 / 72 | .653 | .737 | 35 / 30 | .646 |
| Val | D | 50 / 87 / 72 | .629 | .686 | 47 / 30 | .519 |
| Val | Option B | 50 / 66 / 72 | .725 | .804 | 28 / 30 | .759 |
| Ext | C | 77 / 126 / 121 | .623 | .692 | 69 / 57 | .524 |
| Ext | D | 81 / 141 / 121 | .618 | .664 | 80 / 57 | .540 |
| Ext | Option B | 82 / 125 / 121 | .667 | .724 | 58 / 57 | .678 |

D's shipper excess matters. On Ext, D emits 80 shipper IDs and gets 36 fully right. Option B emits 58 and gets 37 right. On the 16 country-cue documents, the shipper tuple counts are 10/31/22 C, 12/37/22 D, 12/22/22 Option B. Elsewhere they are 22/38/35, 24/43/35 and 25/36/35. There is also a more general extraction problem. Among D's 44 wrong Ext shipper outputs, 25 were unmatched non-duplicate other values that appeared somewhere in normalized OCR. Nine were exact owner and value matches with a wrong type. These are counts after removing exact tuples, then pairing remaining records by owner and value, type and value, value alone, and normalized surface for same type and owner. Concatenated OCR substring matches alone are weak evidence of ownership.

I counted excess aligned field errors (FP + FN) against Option B on the shared documents. The four highlighted families account for 62/126 C and 76/135 D on Val, 59/182 C and 79/157 D on Ext. I counted all PID leaves, package quantity under numberAndTypeOfPackages, gross and net weight values, and marks. On Ext D the contributions are 40, 20, 15 and 4 respectively. Membership and denominators differ by model. This is a leaf-error accounting exercise. It cannot allocate causal shares of composite F1. The claim that these four explain most of the gap is too broad.

## 3. Independent evidence and gate checks

| Observation | C | D | Option B | Val | Ext |
|---|---:|---:|---:|---:|---:|
| Any party ID verbatim inside one OCR region, case insensitive | 3358/3358 | 3377/3377 | 3352/3355 | 141/142 | 201/202 |
| Shipper ID with compatible same-line type cue | 1120/1381 | 1130/1372 | 1127/1395 | 24/59 | 35/88 |
| Shipper ID matched on any later page | 39/1381 | 54/1372 | 159/1395 | 13/59 | 23/88 |
| Any party ID matched in multiple regions | 1410/3358 | 1433/3377 | 1440/3355 | 96/142 | 117/202 |

The type-cue probe applies the gate's explicit caption detector to the text before any verbatim occurrence. A wrapped or remote type cue can be perfectly valid. This tests where interpretation is needed. It finds substantial missing variety in all the synthetic sets. The prevalence of later-page or repeated mentions deserves attention alongside false country IDs. Validate the association through split captions, repeated values, nearby competing owners and continuation pages. Copying an exact OCR string is frequently possible even when its use or ownership is uncertain.

I ran `audit_r35_post_ocr_evidence` from `flow_v8/evidence_gate.py` on the first 100 controls per accepted run with shipper IDs and a named or explicit consignee object without sameAs, subject to passing the unchanged gate. These directional checks of the standalone evidence function cannot estimate the prevalence of bad labels. C and D may share source scenarios.

| One change at a time | C rejected | D rejected |
|---|---:|---:|
| Replace first shipper ID value with an absent string | 100 | 100 |
| Change its type to a different valid enum | 70 | 66 |
| Move it to consignee | 67 | 65 |
| Remove it from target | 0 | 0 |
| Add one simulated exporter country OCR line with unchanged target | 0 | 0 |
| Same line and add the country as an exporter registration value | 0 | 0 |

The simulated line reuses the last cover box in memory to isolate the text rule. The current PID checks inspect matching text and explicit prefixes, with no geometric binding of each identifier to its owner. See lines 1068–1164. The unchanged and missing-value controls behave as expected. Independent omission and semantic misuse tests are still needed. Other upstream checks may catch some errors. The exposure and gate controls leave open how many real ambiguities are intrinsically resolvable.

## 4. Which previously identified weaknesses improved

I first replayed the cover probes in `audit_phase5_screen168.py` lines 148–185 and then checked the stronger Phase 4 independent definitions.

- **Carrier.** Requiring any CARRIER substring and the first 14 normalized characters of the target in one bottom region reproduces 44 Phase 4, 890 C and 886 D hits. Requiring the entire normalized carrier plus a standalone CARRIER word after removing the literal target, on a cover region centered below the 65% line, yields 4/1446, 890/1442, 885/1445, versus 971/1469 Option B and 54/144 real. The current clerk implements carrier styles and inline signatures at 3325–3447, 3998–4056 and 4697 onward. The first-ten-character bottom-only proxy rises from 214 to 528 and 515. This is a material change in OCR context.
- **CY/CY.** On gold CY/CY targets, first matching cover-region caption hits reproduce 116/163 Phase 4, 6/155 C and 6/152 D. Using all pages and the expanded Phase 4 caption expressions gives 139, 17, 16, versus 56/150 Option B and 0/39 real. Eleven C and ten D examples have an inline caption on a later page. The 3.9% result describes the first cover match. See the bare choice at clerk line 3217.
- **Delivery agent.** On documents with the whole agent role absent, the narrow cover regex reproduces 117/751, 15/767 and 13/756. Matching a complete normalized cover OCR region against any of the generator's 16 heading alternatives gives 329/751, 58/767, 40/756, versus 207/745 Option B and 1/58 real. An exact alias match can miss wrapping and alternate phrasings. I did not classify every heading as an empty cell. The explicit empty-slot suppression is at 4410–4416. For gold agent names the first ten characters are found first at upper right (x > .5 and y < .5) on 156/729 Phase 4, 180/714 C, 162/724 D, 219/736 Option B and 54/90 real.

To compare the same predictions with Phase 4, I required all four runs to parse. This leaves 22 Val and 43 Ext documents. The numbers are case-insensitive trimmed exact hits. These are small, selected samples.

| Opportunity | Panel | Gold | Phase 4 | C | D | Option B |
|---|---|---:|---:|---:|---:|---:|
| Inline carrier | Val | 12 | 5 | 7 | 8 | 10 |
| Inline carrier | Ext | 11 | 3 | 8 | 8 | 8 |
| Any carrier | Ext | 42 | 25 | 25 | 26 | 27 |
| Origin handover | Ext | 22 | 10 | 13 | 16 | 13 |
| Destination handover | Ext | 22 | 11 | 15 | 18 | 15 |
| Delivery agent name | Ext | 30 | 23 | 27 | 27 | 27 |
| Agent name emitted on absent truth | Ext | 13 negatives | 5 | 2 | 5 | 2 |

The inline carrier recovery is consistent with the new training pattern. Ext carrier performance overall barely moves in the four-way cohort. Both runs also gain handover and agent hits. More agent positives alone would be a poor prescription given D's remaining false positives.

## 5. Carrier overlap does not establish exact template exposure

Uppercase ASCII letters and digits only, excluding empty names, reproduces Option B's 40 Val documents matching 17 distinct carrier names, and 18 Ext documents matching eight names. On the training side this involves 411 and 337 rows, 410 and 337 from the large-carrier arm. The rows contain 29 and 18 distinct nonempty large-carrier template IDs. A match on a name cannot identify the corresponding real form. Applying the same procedure to R37 v2 gives **38 Val documents matching 15 names**, and 18 Ext matching eight. The external analysis builds the seen cohort from Option B once and reuses it for every model. Its seen-cohort score for v2 therefore uses the Option B definition of overlap.

C and D have zero such carrier-name matches on both panels, 1,418 and 1,422 distinct training names. The current Phase 4 training file has 1,252 distinct nonempty names under uppercase or normalized comparison. On the 51 three-way valid Ext documents, C/D/Option B carrier-name hits are 9/8/5 of 12 seen and 23/23/27 of 38 unseen positives. On the 39 documents outside the Option B seen subset, shipper tuple F1 remains .516/.500/.682. This undercuts any claim that the residual field gap follows simply from carrier recognition. Form familiarity, typography, regional conventions and sampling selection remain confounded.

A separate value-collision check found one Ext consignee identifier also present in Phase 4 and D under the same normalized name and type. The 11-character BIC-shaped value is explicitly listed in the sampler’s bank pool at lines 1521–1552. This is shared reference data and supplies no evidence of whole-document reuse. C, Option B and R37 v2 had no normalized party ID value matches on the two panels.

## Reproduction and limits

Run from the repository root with the project's training environment and `src` on PYTHONPATH. The scripts use one CPU at a time. `base.py` defines paths, normalization and joins. Each named program has a corresponding aggregate text log.

| Program | Scope |
|---|---|
| `metrics.py` | Official leaf scoring, role paths and tuple alternatives |
| `path_shares.py` | Aligned excess field errors for four nominal groups |
| `pid_errors.py` | One-to-one identifier error decomposition |
| `country.py` | Manifest options, OCR prevalence and initial suffix matching |
| `country_ceiling.py` | Stricter suffix matching and in-memory metric sensitivity |
| `exposure.py` | Carrier overlap, texts, labels and matched predictions |
| `captions.py` | Cover and multiregion definition checks |
| `gate_probe.py` | Isolated evidence controls |
| `collision.py` | Party ID collision and bank-pool provenance |

Logs contain aggregate counts only. There was no document relabeling, model execution or production change. The strongest direct evidence is the absent declaration pattern, the corresponding copied country values, and the earlier signature-pattern recovery. The effects of reintroducing the missing training cases remain to be tested.
