# Phase 5 decoding audit

[Main review](../r38-flow-v8-phase5-independent-review-2026-12-26.md) · [Methods and replay](replay.md)

The six brace cases in the Phase 5 report are real. **All six involve misplaced nesting.** Appending a closing brace makes each parse, yet none passes the R35 schema, and the repaired Val composite drops from .68899 to .68525. On Ext this operation repairs zero D documents. Distinguish broken structure, repeated decoding and decisions about the facts themselves.

## Matched controls on saved generations

I matched by document ID, used the current R35 direct reference files and replayed the production scorer with case-sensitive matching disabled. JSON and schema flags reproduce on every original prediction. Four historical v2 Ext references changed, giving .76882 on the current panel. The other runs match their current reference objects. P4 uses checkpoint 124. C, D, B and v2 use 186. Metrics below are computed across each entire split, including failures.

| Split and model | JSON / schema | Near limit + other malformed | Raw composite | Append brace | Single character with shape check | Rebuild closers | Rebuild and require schema |
|---|---:|---:|---:|---:|---:|---:|---:|
| Val P4 | 43 / 25 | 4 + 13 | .69597 | .69651 | .69848 | .71317 | .71071 |
| Val C | 48 / 31 | 5 + 7 | .78216 | .78216 | .78889 | .80328 | .78776 |
| Val D | 38 / 19 | 3 + 19 | .68899 | .68525 | .72511 | .73757 | .70395 |
| Val B | 53 / 38 | 3 + 4 | .79260 | .79071 | .80921 | .80921 | .80921 |
| Val v2 | 55 / 47 | 2 + 3 | .83570 | .83570 | .83570 | .83570 | .83570 |
| Ext P4 | 64 / 31 | 11 + 14 | .61599 | .61761 | .61599 | .61599 | .61599 |
| Ext C | 71 / 38 | 7 + 11 | .71666 | .71885 | .72304 | .72135 | .71666 |
| Ext D | 64 / 27 | 13 + 12 | .69840 | .69840 | .70104 | .70600 | .70093 |
| Ext B | 77 / 41 | 3 + 9 | .80559 | .80555 | .80964 | .80879 | .80818 |
| Ext v2 | 68 / 37 | 9 + 12 | .76882 | .76882 | .76882 | .76882 | .76882 |

Every intervention leaves originally parseable outputs alone. Candidate selection has no access to the gold values, owners, field presence, counts or order. The repository's scorer in src/document_ocr/training/metrics.py lines 452–505 gives empty predicted facts for malformed JSON and will still score parseable objects with schema violations. Shifting facts under the wrong object can therefore introduce many false positives. A repair that increases the parse count can harm the composite.

### What the six cases contain

The target in src/document_ocr/label_schemas/bill_of_lading_r35.py lines 806–853 is a direct object. It has no documentPatch wrapper. After appending a brace all six incorrectly put transport inside parties. They also nest route, containerInformation, goodsItemDetails and freight under the wrong parent. In aggregate, no cargo facts survive the appended-brace scoring. Under the public schema, five of the six can instead be structurally recovered by inserting one closing brace **earlier**, at character offsets 885, 500, 1095, 475 and 563 in the saved strings for zero-based validation rows 8, 10, 24, 40 and 45. Only row 24 then passes the full schema. Row 38 admits 16 different parseable single-edit streams and none fits the required structure. It emitted 409 tokens against 743 in its reference.

For example, row 40 has six equipment entries. Closing the string at its end recovers 7/62 reference field values and 0/6 cargo relations. Inserting a brace at offset 475 recovers 41/62 field values and 6/6 reference cargo relations, with 12 cargo relations predicted. This is strong evidence both of useful content obscured by syntax and of residual semantic errors. A first parse error at end-of-string does not establish that the last token is the source of the error.

### How much better can offline grammar controls do?

1. Append a single closing brace to malformed strings and keep only a successful parse. This directly tests the report's proposed explanation.
2. On shorter malformed strings, exhaustively insert, delete or substitute one of the six JSON structural characters outside strings. Only consider edits capable of balancing both kinds of brackets. Require a unique duplicate-free result with legal object keys, required fields and object/array/scalar placement using the published Pydantic JSON schema. The shape check ignores scalar types, literals, counts and cross-field constraints. On D Val, only 7/19 have any JSON-object repair, 6/19 have a unique shape-compatible one and just 1/19 yields a strictly valid record. The sixth compatible repair is row 55, which needs a closing square bracket. On D Ext the corresponding counts are 1/12, 1/12 and 0/12.
3. Separately test a whole punctuation token at any retokenized token boundary using the 241 vocabulary pieces made entirely of JSON punctuation, quotes and escape characters. Permit insertion, deletion or substitution of a punctuation piece. On D Val 13/19 admit a parse, 5/19 a duplicate-free shape-compatible result, 3/19 a unique such result and 0/19 a strict schema match. On D Ext these figures are 5/12, 3/12, 0/12, and 1/12 with at least one full schema match but no unique strict match. BPE boundaries and single-character edit locations are different. This probe cannot identify the original token IDs or test new continuations after an edited prefix.
4. A more permissive control removes arbitrary closing brackets, closing braces and commas. Keep every opening token, scalar, key, key colon and their sequence. Reassign each closure using the public schema, rejecting duplicate or unplaced fields, malformed scalar lexemes, unconsumed events and invalid shapes. Confirm that replaying the result retains the same stream. Verified exact reconstruction of all 149 references and already parseable duplicate-free shape-compatible controls. This diagnostic can still assign an incorrect owner. It restores 8/19 D Val shapes including two full schema matches, and 3/12 D Ext including one full schema match. No restored D document is exactly correct. The last column requires full schema validity of each new repair.

These diagnostic controls do not bound what live decoding could recover. In particular, a valid closing decision in the middle of generation can change all later tokens. They do show that the saved outputs alone do not justify forecasting recovery of the headline gap from punctuation fixes.

## What reached the limit

Arrow cache comparison verifies identical input IDs, spatial pages, roles and features for every real bill across all five runs. The input and generation limits in the D resolved config are 19,200 and 3,600 tokens respectively. I retokenized each saved output without special tokens and examined malformed strings of at least 3,550 tokens. All 13 D Ext examples in that group have 3,598 or 3,599 tokens. The aggregate count agrees with recorded EOS statistics. Each repeats an exact 16-token sequence 58–1,169 times, versus a maximum of 20 for any Ext reference. Eleven never emit the goodsItemDetails key. No D Ext reference needs more than 2,143 output tokens before EOS.

* The 13 failures have input lengths of 710–6,802 tokens with median 1,807. Twelve are at or below B's training p95 of 6,277. Zero occur on the ten real Ext documents over D's training p95 of 7,789.
* Four occur on one-page documents. Three bills have no equipment entries, four have one, three have two to nine and three have ten or more. Only two bills hit the limit in both C and D. Repeated decoding arises even when no long row list is required.
* D Val has three near-limit outputs versus C's five. The D Val deficit concentrates instead in 19 other malformed documents versus C's seven.

The data support decoder repetition. A training-distribution effect from long boilerplate remains possible but would require matched training with and without that intervention. Raising the cap gives no obvious remedy for these observed repeats. A global ban on repeated 16-token spans would conflict with 66 Ext and 48 Val reference strings.

## Validation and semantic failures

D emits the invalid type COUNTRY_EXPORTER_REGISTRATION_NUMBER on shipper records in 8 Val and 9 Ext documents. Only one of these 17 predicted values matches any referenced party identifier in the same document, even allowing any owner, case folding and removal of nonalphanumerics. That match is classified as VAT. Two Ext values match the shipper's country. The legitimate options are enumerated in bill_of_lading_r35.py lines 77–88. Replacing all invalid type strings on complete party identifier pairs by their unique nearest allowed edit-distance label increases D Ext schema validity from 27 to 34 while moving composite only from .69840 to .69847. On Val, schema validity goes from 19 to 22 while composite remains .68899. This diagnostic illustrates the need to verify both the identifier and owner. Blind remapping is unsafe.

A second caution concerns the validator's too_short errors. D reports this for goodsItemDetails on 10 Val and 23 Ext predictions. Every one has a nonempty list and at least one child validation error. Counting them as empty goods arrays would misdiagnose extraction.

Conflicting duplicate object keys survive default parsing. On Ext this affects 5 C documents, 3 each for P4 and B, and zero D or v2. Three of the affected C outputs even pass schema. Report duplicate-free validity separately. On parseable Ext outputs with reference equipment, a missing equipment or allocation section affects 2/57 in D and 2/59 in C versus 11/56 in P4 and 0/68 in B. Different models produce different parseable subsets.

## Reproduction and follow-through

Run from the repository root with the training interpreter, repository src and scripts on PYTHONPATH. Set EXC, EXD, R, B, V and O to the C, D, Phase 4, Option B, v2 and original V8 training directories. The scripts use local artifacts only. check.py supplies common readers, scoring and hash receipts. base.py records baseline and append probes, repair.py searches character changes, pieces.py searches punctuation tokens, close.py reconstructs closing punctuation, lengths.py compares cached input arrays, fields.py traces nested errors, ident.py probes nearest labels and checkids.py checks value attribution. Aggregate logs accompany the scripts.

The discriminating next comparison would hold both checkpoints fixed, pair greedy with schema-aware decoding and measure the original complete panel, genuine end-of-list errors, duplicate keys, category validity, row links, missing sections, spurious identifiers and latency. Score the same arms for both C and D. Changes to scale, legal text or training schedule are separate experiments. This decoding audit uses the archived generations. The separate model appendix covers new teacher-forced inference.
