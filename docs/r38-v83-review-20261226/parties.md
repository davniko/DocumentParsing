# Party evidence, address wrapping and ownership checks

These are offline measurements on the accepted [V8.3 screen](../../artifacts/flow_v8/v8_3_clerk_v5_screen184/build_summary.json) and [V8.2 screen](../../artifacts/flow_v8/v8_2_clerk_v4_screen168/build_summary.json). I joined the final targets to generated manifests by document ID. On all 133 jointly accepted IDs, the pre-alignment party dictionaries and party-ID placement plans matched exactly. The comparison includes simultaneous layout, clerking, rendering and OCR changes. It cannot isolate how much each change contributed.

## Address wrapping improved. The published test measured a prefix.

I reproduced the figures in the validation report. Lines 352–365 of its companion `audit_v8_3_preflight_repaired.py` take shipper and consignee addresses **at least** 36 characters long. They count a hit when the first 24 normalized characters occur in a 36–68 character cover OCR region. A hit can contain just the first line of a long address. Of 88 V8.3 hits, 60 have no single cover region containing the full normalized address and 33 concern addresses longer than 64 characters. These subsets overlap.

I kept the same roles and cover regions, then required the complete target address after the [same alphanumeric normalization](../../src/document_ocr/synthesis/flow_v8/evidence_gate.py#L253). The final column limits the stripped target itself to 36–64 raw characters inclusive. Counts are address occurrences. A match anywhere on the cover is an upper bound on correctly owned single-region evidence, especially when notify repeats the address.

| Population | Published proxy | Complete, ≥36 | Complete, 36–64 |
|---|---:|---:|---:|
| V8.2 accepted | 58/246 | 10/246 | 10/158 |
| V8.3 accepted | 88/259 | 28/259 | 28/162 |
| V8.2 common IDs | 50/217 | 7/217 | 7/136 |
| V8.3 common IDs | 72/217 | 21/217 | 21/136 |
| R34 historical real training, 600 | 274/1,011 | 87/1,011 | 86/598 |
| Refreshed direct arm, 53 | 12/93 | 4/93 | 4/55 |
| Refreshed native template arm, 641 | 311/1,158 | 20/1,158 | 11/615 |

The common-ID improvement survives the metric correction. Differences in content, source selection, anonymization and role duplication limit comparisons across populations. A separate bounded reconstruction of 36–64 **alphanumeric** shipper, consignee and notify addresses recovered 195 instances per common arm. For the earliest complete normalized match, single-region occurrences rose from zero to 13. Consecutive multi-region matches fell from 118 to 93. Intervening regions disjoint in horizontal extent rose from 77 to 84 and overlapping interruptions from zero to five. Where the complete value was not contiguous, I allowed exact same-page pieces spanning at most 20 subsequent OCR regions, at least three normalized characters on either end, minimizing skipped regions then span. Looking for a single-region occurrence anywhere instead of using the first complete occurrence gives 0 to 15. Use explicit owner and span links before claiming exact placement.

## Confirmed defects in accepted samples

* **Short initial words disappear during alignment.** I replayed [the aligner](../../src/document_ocr/synthesis/direct_layout/post_ocr_align.py#L249) on all 41 V8.3 and 47 V8.2 documents where parties changed, using the original planned target and disjoint segments. The resulting party dictionaries matched the saved outputs. In V8.3, the consignee and first notify in synthetic 00037 and delivery agent in 00093 begin with planned `Al` recognized as `AI`. Their targets omit this token. In 00169 the consignee address starts with `El` recognized as `E1` and also lost. The tokens belong to the visible company names and address. The [first-token test](../../src/document_ocr/synthesis/direct_layout/post_ocr_align.py#L305) gives 0.50 against a 0.55 cutoff and accepts a shorter suffix through another candidate. Changing only those confusables in copied OCR restored all four leaves. V8.2 already showed the losses in 00093 and 00169. Preserve complete OCR tokens with ownership and edge checks. The counterfactual does not authorize restoring unobserved intended spellings.
* **Unicode becomes literal question marks before OCR.** In both screens, 00089, 00092 and 00124 yield eight substitutions across four party addresses. The [PDF encoder](../../src/document_ocr/synthesis/vector_pdf/renderer.py#L54) catches CP1252 encoding failure and emits a question mark. Directly encoding the affected İ, Ż and Ł reproduced that result. The final OCR and aligned labels contain these same replacements. Use covered glyphs and measure text with the actual rendering font, or explicitly report and reject unsupported text prior to rendering.
* **Caption selection can be repetitive and geographically implausible.** Both arms print a duplicated shipper cue on 00019 and 00070. The [clerk](../../src/document_ocr/synthesis/flow_v8/clerk.py#L2922) supplies a role prefix while the [formatter](../../src/document_ocr/synthesis/direct_layout/html_realizer.py#L1933) independently chooses from a generic pool containing shipper and IEC captions. In V8.3, 14 documents have IEC identifier wording, after excluding one cargo standard. One has an explicit India shipper, ten a different country and three no labeled shipper country. This is a caption realism concern. The wording alone does not establish a wrong identifier type.

## What Gate 0 still permits

I verified page serialization and replayed the [builder's post-alignment checks](../../scripts/build_flow_v8_stage3_dataset.py#L825) on unchanged OCR and copies of the final V8.3 targets. These include the verbatim and contradiction check, evidence gate, training-task canonicalization and leaf audit. All 160 originals passed. Each trial changed one aspect independently. Swaps required two present and unequal values, and notify trials required distinct named parties. The counts measure accepted deliberate mutations, **not** naturally occurring errors.

| Change to target only | Incorrect candidates accepted |
|---|---:|
| Exchange shipper and consignee countries | 94/94 |
| Exchange consignee and first notify addresses | 41/41 |
| Exchange their names | 41/43 |
| Exchange their contacts | 9/9 |
| Exchange their ID lists | 1/16 |
| Remove all shipper IDs | 124/124 |
| Delete last ID of a multi-ID shipper | 17/17 |

This explains how a good score on shipper versus consignee name and address swaps coexists with weak protection elsewhere. The [owner checks](../../src/document_ocr/synthesis/flow_v8/evidence_gate.py#L1572) target particular role pairs. Checking supplied identifiers cannot generally detect absent ones. Preserve the planned mentions through OCR, including role, caption, repeated values and order. Reconcile plan to evidence and evidence to target. Separate missing print, missing OCR, ambiguous owner, legitimate repetition and dropped supervision.

## Limits and positive checks

All 361 V8.3 party-ID leaves had a normalized same-region value occurrence after stripping marked 19-digit ACID strings. Across 309 parties with IDs, 44 had multiple IDs, seven had a repeated normalized value and 35 had determinate distinct first region positions. None of those 35 reversed order. A value can occur under another owner or inside a longer value. The refreshed direct arm had 19 multi-ID parties of 120 with IDs, including 11 with repeated normalized values. That small selected arm illustrates why indiscriminate deduplication is unsafe.

Of 426 labeled countries, 322 matched the normalized country text in the party address, 103 had the UAE abbreviation and one had a separate printed country line without an address. No explicit exporter-country plan contradicted the labeled shipper country when both existed. These checks do not prove all role links or unlabeled omissions. The leading-token losses are confirmed examples of wrong spans. The mutation pass rates cannot be converted into a forecast of downstream extraction performance.
