# Stage B evidence compilation and independent replay

## What the regression was

A proposal could contain ordered headings for columns 0, 1, 2 and a blank coordinate in slot 1. The old compiler retained two numbers, which made the table look like two columns and moved the original third coordinate into the second position. The full sequence and its physical evidence were still present upstream. This explains the specific missing table supervision identified in the [pre-Clerk table investigation](../r38-preclerk-20261227/tables.md).

A second problem was independent of indexing. A continuous positive prefix certifies that a table has at least that many columns. Its final observed column can still be followed by unknown columns. Taking the remaining physical width as the width of that last observed column supplied unjustified full width vectors. This affected 13 cargo and seven freight tracks across the complete compiled population. All 20 had an unresolved terminal count and no second-reader confirmation of the complete sequence. Twelve cargo and four freight instances were training covers.

## What was implemented

1. The [compiler](../../src/document_ocr/synthesis/flow_v8/compiler.py) now preserves every proposed slot in ordinal order, including null starts. A slot sequence that skips or duplicates an index is rejected explicitly. V2 measured cuts, divider labels, first-column inset, terminal counts including zero, and censored lower bounds remain separate.
2. A distinct heading witness requires a matching proposal digest, the same header region the compiler assigned to this track, positive table and heading decisions, exactly matching ordered groups from the two readings, a nonempty group for every proposed slot, unique line indices, and native OCR resolving every index. Capacity for this evidence is two through seven columns. A conflict with a certified terminal or minimum count blocks confirmation. For native OCR the compiler verifies the referenced byte range and SHA-256, source and physical page, logical page, logical document binding and raster identity. These checks use the existing observations. There was no new model call.
3. The [schema](../../src/document_ocr/synthesis/flow_v8/schema.py) stores the corroborated count separately. A verified zero still wins. The [common condition resolver](../../src/document_ocr/synthesis/flow_v8/grammar.py) retains a lower-bound loss for a censored count even when the heading agreement provides a structural size. An unconfirmed proposal can specify an input shape without acquiring a count label. The [trainer](../../src/document_ocr/synthesis/flow_v8/trainer.py) requires a supported count and complete observed interior cuts for a full width vector. Local heading intervals and exact cuts have their own masks.
4. The [heading parser](../../src/document_ocr/synthesis/flow_v8/table_semantics.py) interprets the independently confirmed ordered groups in their original positions. Missing, ambiguous or repeated functions can leave the semantic sequence unobserved while geometry and count remain available. No heading text or native OCR is exported. The [horizontal anchor evidence](../../src/document_ocr/synthesis/flow_v8/caption_anchor.py) is stored alongside the pre-existing vertical placement grants with independent source tags.
5. The [diagnostic reconstruction](../../src/document_ocr/synthesis/flow_v8/renderer.py) requires the same owner and a supported column count. It uses each measured cut at its index. For a corroborated track it may visualize an unresolved cut using the midpoint of the same indexed heading gap or that slot's own proposal coordinate. If still unresolved or out of order it returns no table plan. This approximation is confined to diagnostic rendering. It never writes a guessed coordinate into the evidence. Where available, the confirmed ordered functions are passed directly into the shared table planner.
6. The release format is `flow_v8_guillotine_r38_v2` with the guarded cascade recorded separately in the manifest protocol suffix. The original `v1` cohort remains an explicit frozen control. Its parser creates no new grants and reserializes the original fields. Both paths verify split file digests, declared row counts, assignment and protocol. A nonempty output directory raises before any data is touched. Writes use exclusive creation.

## Matched cohort and evidence recovered

The recorded entry compiler regenerated the frozen V8.3 train and validation files byte for byte. I paired that output with a separate Stage B compilation, checking page order, split assignment, every leaf and overlay, every existing mask, measured cut, interval extent, divider, count, geometry, cluster and weight. All 3,389 pages stayed in their original partitions, with 3,214 train and 175 validation. The original 69,596 leaves and 539 overlays were preserved. All 3,389 tree round trips passed, with maximum coordinate drift 0.0000003786. No isolation or shipment group crosses the split. This check alone says nothing about shared template families.

Of 4,508 indexed pages the same 3,760 primary pages were eligible. Eleven had no regions and 360 still could not be partitioned by the guarded guillotine search. This release adds evidence to existing examples. It does not rescue those 371 pages or expand the pool.

| Evidence across both splits | Cargo | Freight |
|---|---:|---:|
| Proposed coordinates previously removed | 165 | 81 |
| Tracks with at least one such slot | 108 | 57 |
| Tracks with a missing start before a later slot | 94 | 51 |
| Tracks with a null coordinate and corroborated heading count | 71 | 40 |
| V2 terminal counts including zero, unchanged | 273 | 347 |
| V2 right-censored counts, unchanged | 488 | 139 |
| Corroborated heading counts | 1,522 | 881 |
| Of which already had a V2 terminal | 213 | 143 |
| Of which had a V2 lower bound | 447 | 131 |
| Of which had neither V2 count observation | 862 | 607 |
| Interpreted complete semantic sequences | 1,301 | 724 |
| Corroborated owner-relative heading intervals | 5,317 | 4,084 |
| Intervals where a measured cut was missing | 3,907 | 2,877 |

The last two rows overlap. The heading interval can be checked even where a physical cut exists. Only the final row counts active interval targets. The two readers share source material and can make correlated mistakes. A corroborated count or heading remains distinct from an independently certified measurement.

| Population | Cargo count increases | Freight count increases | Cargo active interval gain | Freight active interval gain |
|---|---:|---:|---:|---:|
| Training covers | 41 | 34 | 62 | 43 |
| Training riders | 13 | 3 | 25 | 3 |
| Validation covers | 2 | 1 | 3 | 4 |
| Validation riders | 1 | 0 | 1 | 0 |
| Other staged pages | 0 | 0 | 0 | 0 |
| Total | 57 | 38 | 91 | 50 |

This comparison uses the actual pre-change and post-change table packers on all 6,778 tracks, keyed by page and track. The count columns in this table include increases with a confirmed heading sequence. These are counts of tracks. The same page may contribute both tracks. All increases here arose from a compressed proposed list. None relied on replacing an inconsistent prefix. In total 1,490 cargo and 1,241 freight exact cut targets were retained without any lost position. Active intervals changed from 3,816 to 3,907 cargo and 2,827 to 2,877 freight. No previously active interval was lost.

| Training covers, grouped by number of active columns | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|
| Cargo at entry | 94 | 380 | 256 | 405 | 243 | 1 |
| Cargo after | 88 | 380 | 250 | 400 | 267 | 1 |
| Freight at entry | 12 | 71 | 28 | 164 | 390 | 39 |
| Freight after | 9 | 69 | 25 | 137 | 425 | 40 |

These final two distributions for each track match the pre-Clerk audit's uncompressed proposal frequencies for 1,564 training covers. They describe the conditioning shape. They include proposals without terminal labels. Of the 1,564 training covers, 1,165 cargo and 592 freight tracks have heading confirmation, with 990 and 511 interpretable complete ordered sequences. Of these confirmed counts, 662 and 401 lacked a V2 terminal or lower bound.

The old width objective included 378 cargo and 236 freight complete vectors. The supported set retains 365 and 229 respectively. On training covers it retains 336 of 348 and 160 of 164. The 20 excluded vectors were the unsupported censored prefixes described above. Their valid local cuts and lower-bound observations survive.

All 1,530 cargo and 881 freight tracks with a supported nonzero count reconstructed that count in the diagnostic blueprint. All 2,025 complete semantic sequences survived with identical function order. The old diagnostic builder output 3,027 cargo plans and 1,517 freight plans across the same population. The new builder abstains where count or owner lacks support. Diagnostic plan counts do not measure certified physical widths or generated sample acceptance. The 62 confirmed cargo tracks on pages historically staged as legal sheets were assigned effective roles of 55 hybrid and seven ordinary continuations. None was an effective legal back.

## Reproduction and safeguards

From a repository root with the approved R38 source releases and the training environment active, choose a fresh output directory.

```bash
PYTHONPATH=src python scripts/compile_flow_v8_stage_b.py --output-dir /path/to/empty/directory
```

The [command](../../scripts/compile_flow_v8_stage_b.py) checks every tree and every serialized page against a fresh load. The independent replay matched the staged release manifest and both partition hashes.

| File | Rows | SHA-256 |
|---|---:|---|
| train_pages.jsonl | 3,214 | `2fa072bb64e0f308054b6392a5cb983dbe9821215b3b6f4c0bcdda5b0784f5cf` |
| val_pages.jsonl | 175 | `b0eadb218e3064550f90c6b6cbec3408274cf396b92a57604be389c5940b2616` |

The [21 compiler regression cases](../../tests/test_flow_v8_compiler_evidence.py) cover gaps in the middle of a sequence, disagreement, missing native evidence, wrong owner, duplicate line IDs, terminal zero and one, full-capacity censoring, invalid order, split and file tampering and write protection. Together with the caption-anchor, table-path, Stage 0, Stage 1 and band-ownership suites, 95 tests passed. Ruff passed on the compiler, schema, renderer, CLI and new test module.

## Runtime and limits of the measurement

I used one CPU thread per process and the same files for the entry and revised compiler. The timings below cover the guarded cascade, complete tree verification and file writes. Both post-optimization runs wrote the same partition hashes. A full command with additional split reloading and field-by-field comparison took 42.70 seconds and 1,329,568 KiB peak RSS.

| Same-host run | Compile wall seconds | Process CPU seconds | Compile peak RSS KiB |
|---|---:|---:|---:|
| Entry before additional work started | 29.03 | 22.94 | 2,468,796 |
| Paired run 1, entry | 40.38 | 32.16 | 2,466,316 |
| Paired run 1, revised | 32.68 | 29.39 | 1,160,208 |
| Paired run 2, entry | 46.56 | 37.96 | 2,473,088 |
| Paired run 2, revised | 30.99 | 27.65 | 1,161,888 |

The initial implementation of the expanded work took 39.09 seconds and 2,481,076 KiB before optimization. Profiling exposed the cost of retaining fully decoded proposal and review files, reconstructing V7 splits from a second load of the same authenticated records and loading native OCR through interleaved shards. The compiler now keeps encoded lines only until their page is needed, reuses the authenticated V2 rows, bounds the native cache at four shards and streams JSONL output while hashing. A four-shard cache read each of the 68 referenced shards once in this corpus. The revised loader decodes from a bytes stream without creating a full decoded split string and line list.

In a separate replay including split loading, diagnostic blueprint construction and both table packers for every page, entry took 2.57 seconds and 907,868 KiB peak RSS. The new path took 2.61 seconds and 825,436 KiB. Reader conversion alone on the new training partition fell from a median of 1.58 seconds to 1.29 seconds over three interleaved in-memory trials before streaming. The complete revised split reload took 1.43 seconds in the last paired run. Host contention changed appreciably while other workers were active. The roughly 53% reduction in compilation memory is repeatable. The wall-clock difference is too variable to interpret as a guaranteed speedup.

The compiler addresses training-signal fidelity and reconstructability. This evidence does not establish a distributional gain in generated layouts, an improvement in the Clerk, or a downstream extraction score. Those require separate measurements using trained systems.
