# What the stationery test measures, and what is already visible on blank covers

## Main finding

The new profiles improved several captions and restored substantial middle-page text. They also displaced a very common family of cargo receipt clauses with a narrow family of warranties, indemnities and references to originals. **The evidence places this change in the stationery path.** For the same 150 generated targets and cover regions, the default blank vectors contained “apparent good order and condition” on 108 covers, compared with five under the authored profiles. It appears on 107 of 149 real covers. The change is already present before OCR, scanning or insertion of any variable values in the resulting blank.

The reported lexical scores reproduce exactly. The report's subsequent allocation of the gaps to three separate layers does not follow from those scores. Almost all the caption-bigram discrimination persists when all pairs crossing OCR region boundaries are removed. A second issue is that “blank” does not always mean “decided before data entry”. A sizeable amount of ostensibly static prose either depends on unused space after entry or goes through the entered-text path.

## Scope and controls

- I used `artifacts/flow_v8/layer1c_cert_150_v5`, joined `blank_ocr_pages.jsonl`, `raw_ocr_pages.jsonl`, `generated_manifest.jsonl` and `flow_v8_r35_train.jsonl` by ID, and verified the complete cover OCR text sequence for every accepted record against its raw page. There are 150 generated forms, 104 accepted training documents and 46 other attempts. The 104 use **72 distinct profile IDs**, the 150 use 91. The bank contains 500 profiles.
- The held-out reference is the 60 validation and 89 extended-validation records in `data/curated/mpci-bl-r35-paddle-spatial-v1`. I separately checked the 600 earlier training records in `data/curated/mpci-bl-r34-paddle-spatial-v1/real-train.jsonl`. Historical labels follow a different schema. The strongest register comparisons below use OCR without a target mask.
- Step 8 refers to the 131 records under `artifacts/flow_v8/steps1_3_screen184_v8_3_repaired`. This is a different panel. For the direct paired source test I instead used the audit's regenerated default and 150-profile replay bundles. Replay matched all 150 original manifest targets and Clerk metadata. Each accepted source of comparison uses the same IDs in both blank and filled views. The default-versus-replay **vector** test uses all 150 regardless of acceptance. Exact equality of cover region objects and target dictionaries was checked across each pair.
- The reports reviewed were `layer1c_stationery_architecture_comparison_report.md` and `layer1c_arm2plus_500_certification_report.md`. Their scratch audit script `certify_layer1c_full_audit.py` defines the vocabulary and scores at lines 95–194, masks at 463–625 and the G4 check at 1054–1061. I replayed the lexical and punctuation calculations locally. Source safety and bank validity are separate audits. No extractor training or model serving was involved.

## 1. Which boilerplate actually reaches the page?

These counts use OCR for the entire first page. I concatenated regions in original order, folded case, removed everything except ASCII letters and digits, then tested the same normalized substrings. This permits spaces, punctuation and simple line wraps. Interleaved OCR, language, poor recognition or omitted text can still break a match. The counts measure specific idioms. They say little about legal equivalence.

| Cover contains | Real 149 | Historical 600 | Step 8, 131 | Arm 2+ blank 104 | Arm 2+ filled 104 |
|---|---:|---:|---:|---:|---:|
| apparent good order and condition | 107 | 453 | 79 | 4 | 5 |
| received by the carrier | 56 | 170 | 40 | 2 | 2 |
| the face hereof | 2 | 5 | 36 | 65 | 63 |
| the number of originals stated | 1 | 1 | 0 | 48 | 48 |
| verified gross mass | 0 | 0 | 33 | 37 | 38 |
| the carrier against any loss | 0 | 0 | 0 | 41 | 38 |
| any of the preceding four new high-frequency strings | 3 | 6 | 55 | 83 | 82 |
| said to contain | 69 | 387 | 37 | 17 | 20 |
| subject to | 112 | 480 | 52 | 44 | 45 |

The four-string check was built after examining the corpus. It describes the size of the difference and is unsuitable as an independent accuracy estimate or a blacklist. The difference also holds separately on ordinary bills of lading. The first phrase occurs on 86/117 real B/Ls versus 5/80 synthetic, and on 21/27 real sea waybills versus 0/17 synthetic. A different document-type mix alone cannot explain this.

For a separate check on the middle band I used the original region-center limits 0.50–0.75. “Apparent good order and condition” appeared on 40 real and one synthetic filled cover in this band. The four newly frequent strings appeared on **zero of 149 real, five of 600 historical, 46 of 104 paired blank and 49 of 104 filled**. An independent way to find common fragments was to extract every five-word sequence within individual middle-band OCR regions, using contiguous runs of ASCII letters of length two or more as words. On 60 of 104 accepted documents the same sequence appeared in its blank and filled images, in at least four of the 104 blanks and in none of the 749 reference documents' middle bands. This figure is descriptive and includes multiple correlated fragments of the same clauses.

### Paired source intervention

| Text in blank cover vector | Default on 150 | Authored replay on same 150 | First 150 bank profiles containing it | Remaining 350 profiles containing it |
|---|---:|---:|---:|---:|
| apparent good order and condition | 108 | 5 | 11 | 20 |
| received by the carrier | 52 | 2 | 4 | 13 |
| the face hereof | 43 | 91 | 150 | 348 |
| the number of originals stated | 0 | 69 | 138 | 335 |
| verified gross mass | 32 | 57 | 136 | 333 |
| the carrier against any loss | 0 | 61 | 126 | 279 |
| intended vessel | 3 | 12 | 16 | 40 |
| vessel name | 0 | 17 | 48 | 99 |
| measurement CBM | 11 | 61 | 45 | 98 |

Profiles supply alternative strings. The right columns count a phrase anywhere in an individual profile wording field. The first two count words actually present on the blank front. The 350-profile comparison measures bank supply only.

The [bank prompt](../../src/document_ocr/synthesis/flow_v8/stationery_bank.py#L269) names shipper particulars and VGM accuracy as its first cargo-footer example. It also supplies a concrete model sentence for referring to the number of originals. Of the 500 profiles, 458 use “verified gross mass” in the cargo footer pool, 375 use “the carrier against any loss” there, and 473 use “the number of originals stated” in the face legal pool. The [default clause library](../../src/document_ocr/synthesis/flow_v8/stationery.py#L335) contains distinct receipt wording. The replay shows a direct effect of choosing the authored stationery path. It does not isolate a particular example in the prompt from the model's preferences or the bank's selection procedure. More unique profiles under the same distribution do not resolve this problem.

### Applying the complete 500-profile bank

An additional same-layout replay sampling from all 500 profiles used 130 distinct IDs on 150 covers. All cover region objects and targets again matched the paired 150-profile replay. Of these 150 newly drawn covers, 108 selected a profile outside the original 150-profile bank. On those 108 blank vectors, **83 had at least one of the four newly frequent strings** while only two contained either of the first two receipt phrases in the first table. Across all 150 blank vectors, four contained “apparent good order and condition”, two contained “received by the carrier”, and 120 had at least one of the four newly frequent strings. These were 5, 2 and 121 respectively on the 150-profile replay, versus 108, 52 and 66 on the default paired vectors. Greater profile diversity did not correct the register shift. The 500-profile draw also reproduced 22 starred covers lacking their footer note among 56 with stars, again exactly on frames deeper than 0.968. These comparisons use output vectors from the additional draw, independently of any later OCR or acceptance results.

## 2. G4 and the proposed attribution to layout and Clerk

I reproduced the scores by using the upper 45% of the cover, OCR regions up to 85 characters and the audit's legal-word exclusion. Text masking drops a whole region if either its normalized text contains any normalized target string or the reverse, each at least four characters. For the synthetic negative control I also applied this same mask to the **blank** OCR using the corresponding final training target. This checks how a method meant to exclude entered shipment content treats an image that contains no entered values.

| Compared with the same masked real 149 | Punctuation | Caption unigrams | Caption unigrams + pairs | Full unigrams + pairs |
|---|---:|---:|---:|---:|
| Step 8 accepted | 0.7899 | 0.9783 | 0.9890 | 0.9988 |
| Arm 2+ accepted 104 | 0.5860 | 0.8638 | 0.9633 | 0.9883 |
| Same IDs, blank OCR | 0.9389 | 0.9371 | 0.9819 | 0.9945 |
| Same IDs, blank OCR with the corresponding target mask | 0.9389 | 0.9007 | 0.9664 | 0.9885 |
| Real historical 150, same seeded sample as prior report | 0.5811 | 0.7132 | 0.6937 | 0.7446 |

The real reference contains actual entries while the blanks contain none. They were scanned differently too. A blank-to-filled comparison is a sensitivity test. It cannot isolate stationery quality or what changed when the Clerk typed text. In particular punctuation uses all retained lines before the target filter. A relatively similar punctuation count on filled pages cannot certify the static furniture separately.

The code's original G4 rule requires full upper masked TF-IDF AUC at or below 0.94 as well as checks on specific strings. **0.9883 fails that numerical rule.** The report's separate judgment of a stationery pass on the reduced vocabulary is a change in criterion. Neither 0.94 nor a real-versus-real AUC measures the probability of improving downstream extraction.

### Mask and adjacency failures

- There were 1,961 candidate lines on the 104 blank OCR covers after the height, length and legal filters. The target mask removed **301**. Lost words include 42 occurrences of “consignee”, 42 “negotiable” and 31 “waybill”. Categorical targets such as negotiability and document type are used as if they were literal entered text.
- On the paired filled covers 2,351 of 4,336 candidate lines were removed. Of those, 296 had an identical normalized text match in the blank cover, allowing each occurrence to match at most once per document. Conversely 1,639 of the 1,985 retained lines had that match. They accounted for 3,164 of the 3,394 retained caption tokens. A failed match may reflect OCR, segmentation or punctuation changes.
- The script concatenates surviving lines and discards words outside a vocabulary before forming pairs. Of 3,290 caption pairs on accepted documents, 1,662 were within one OCR region. Of the 1,628 crossing a region boundary only 793 joined consecutive raw OCR regions. The other 835 skipped at least one original region. Even consecutive OCR regions need not share a layout wall.
- “Consignee–negotiable” appears on 18 generated documents as a within-region pair after restricting the vocabulary. In zero of those did the words directly follow one another in the original sequence of English-word tokens. Likewise “combined–multimodal” appeared ten times under the restriction, zero as consecutive English-word tokens. Vocabulary filtering produces these pairs even within a single region.

### Test without any cross-region pairs

I repeated five-fold logistic regression with the same regularization for five seeds, 20261227 through 20261231. The vocabulary and IDF were fitted on each training fold only, with the original minimum document frequency of three and top 2,500 terms. Lexical tie breaks were deterministic. Each entry is mean out-of-fold AUC across the five seeds. The final column is the real historical comparison under the same procedure.

| Features | Filled 104 | Paired blank with mask | Historical 150 |
|---|---:|---:|---:|
| Caption vocabulary unigrams | 0.8696 | 0.9068 | 0.6971 |
| Add pairs consecutive in original English-word stream, within one region only | 0.9568 | 0.9660 | 0.6952 |
| Add pairs within one region after vocabulary filtering instead | 0.9623 | 0.9704 | 0.6909 |
| Add only pairs between regions after vocabulary filtering | 0.9291 | 0.9512 | 0.6724 |
| All caption vocabulary pairs plus unigrams | 0.9652 | 0.9696 | 0.6748 |
| Unrestricted unigrams | 0.9609 | 0.9777 | 0.7622 |
| Unrestricted unigrams and all pairs | 0.9892 | 0.9901 | 0.7333 |

For the filled records, strict within-region pairs produced 0.9505–0.9659 over the five seeds. Keeping an authored profile entirely within one fold on the synthetic side also left high separability, averaging 0.9588 for caption features and 0.9851 for full features. This last check does not group real carriers. **Most of the increase attributed to adjacency persists when cross-region pairs are excluded entirely.** OCR can merge multiple boxes, so this is not proof that all remaining differences are lexical. The change from 0.9633 to 0.9883 adds all out-of-vocabulary words and their pairs, including company names, legal prose, caption wording and imperfectly masked shipment text. Assigning that AUC difference to Clerk alone is unsupported.

Specific upper differences survive on the older real set, which helps distinguish a sparse 149-case reference from a more consistent source gap. The following counts are covers with an adjacent English-word pair inside one OCR region, after the audit's upper and legal filters. Real and filled use the audit mask. Blank does not.

| Pair | Real 149 | Historical 600 | Arm 2+ blank 104 | Arm 2+ filled 104 |
|---|---:|---:|---:|---:|
| intended vessel | 0 | 1 | 11 | 11 |
| vessel name | 1 | 3 | 13 | 12 |
| measurement CBM | 7 | 16 | 21 | 22 |
| notify party | 65 | 298 | 76 | 75 |
| marks container | 0 | 1 | 12 | 12 |

These are useful diagnostic slices, including excess use of standard phrases. Their presence on a particular document is not a defect.

## 3. What the “blank” document depends on

The 150 replayed blank first pages contain 7,194 text lines. Their entire line sequence is an exact prefix of each corresponding filled vector sequence. Subtracting that prefix distinguishes lines assigned to the blank from later entries, before any text recognition. Three direct findings matter.

1. **The stationery profile contributes to entered text.** The bank's [middle particulars clause](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4197) is appended to the description path. In 98 of 150 attempts a profile supplied that clause, including 70 of 104 accepted. Every one appeared in the added text sequence and none in the blank sequence. I located each complete normalized clause and mapped its token span back to its vector lines. On the accepted covers, 3,563 of 4,962 lowercase characters in the added middle-band lines came from these clauses. The remaining 1,399 characters include every other added source. This split uses vector characters and line centers. It is not a split of the final OCR counts.
2. **The blank form is partly conditioned on entered values.** All 150 selected profiles offered cargo footers. Only 68 blank covers, including 46 accepted, used one or more. [The placement code](../../src/document_ocr/synthesis/flow_v8/clerk.py#L6371) measures the lowest cargo body line and continuation notice, then fills unused space, chooses the number and size of clauses and can [shorten column dividers](../../src/document_ocr/synthesis/flow_v8/clerk.py#L6437). The alternate path uses unused space in the description column. Among accepted blank vectors 11,632 of 24,908 middle-band lowercase characters were in the cargo canvas and 9,467 in legal prose regions. These are real additions to the page. A form generated independently of the shipment would need its reserved footer and dividers decided before text fitting, or an explicitly recorded choice between document variants.
3. **Visible markers can lose their explanation.** I found asterisks in upper blank captions on 61 of 150 vectors. All 61 had a corresponding profile footnote. Only 39 rendered the note. On every one of the other 22, the [cover footer condition](../../src/document_ocr/synthesis/flow_v8/clerk.py#L6546) excluded it because the bottom frame coordinate exceeded 0.968. Eleven of 41 accepted starred vectors had the same omission. This was checked on actual vector text, so OCR is not the reason for the missing note. The audit's upper star statistic does not check the linked explanation.

The original G5 comparison used all 150 blanks against 104 accepted filled pages. Restricting both to the same IDs gives 239.3 mean lowercase characters on the blank versus 289.1 on the filled cover in the middle band. The 80-plus-character region mass is 132.2 versus 133.8. The 150-blank means were 254.6 and 138.5. Larger text mass is a real improvement over Step 8. The clause identities, printing relationships and the position of that text remain important.

## 4. Implications for verification

- Retain the successful removal of the earlier formulaic address and role-name cues. Audit a distribution of rhetorical functions by section and document type, including receipt acknowledgments, witness and original terms, release conditions, references to shipper declarations, warranties and tariffs. Use the training population for calibration. Do not copy or tune against the held-out wording. In the generator, distinguish a policy rule prohibiting a fixed number of originals from an obligatory example sentence that every profile can echo.
- Check **authored, actually placed and OCR-visible** clauses separately. Hold layout, shipment, scan and stationery profile fixed where the intervention permits it. Require a related note for a marked caption wherever the authored pairing calls for one, with both components selected as a unit before the fit check.
- For synthetic pages use source-line and role provenance. Evaluate literal adjacent words in each line, retained sequences within a field, adjacent field pairs on the form, and entered content separately. Use the masked real data as a sensitivity reference until a reviewed sample supplies credible region-level attribution. Report paired blanks alongside paired filled pages and retain sample counts before and after acceptance.
- A distinguishing phrase may be benign or may create a shortcut correlated with where the values or headings are. These probes establish distribution and mechanism. They do not predict the sign or size of a change in KIE F1.

The private audit directory `r38-stationery-review-20261227/semantics` contains the offline reproduction. `core.py` reproduces the score functions, `masks.py` checks line eligibility and provenance, and `lex.py` repeats the fold-local classifiers. `mid.py`, `phrase.py` and `themes.py` check clause distributions and text reuse. `vector.py`, `prove.py`, `phrase.py`, `armcompare.py` and `fresh.py` inspect saved vector bundles and isolate direct changes. The counts in this report are aggregate. Customer OCR, document identifiers and private replay files are excluded.
