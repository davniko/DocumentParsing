# Full CPU transport verification of the released donor baseline

26 December 2026

**All 1,488 training records survived.** The trainer recovered every encoder input, spatial tensor and compact answer checked against the individual preflight receipts, in both single-row and two-row batches. Zero page cuts, truncated sources, filtered answers, generation-length warnings or padding mismatches. The release manifest, training YAML, training file, row lineage, preflight summary and receipt ledger were cross-checked before tokenization.

| Branch | Rows | Pages | Paddle regions | Input tokens | Target tokens incl. EOS |
|---|---:|---:|---:|---:|---:|
| direct | 53 | 103 | 8,646 | 100,672 | 40,313 |
| native | 641 | 1,239 | 109,865 | 1,304,554 | 486,913 |
| inpaint | 318 | 584 | 50,149 | 598,987 | 235,653 |
| edit | 115 | 227 | 20,422 | 240,010 | 90,857 |
| fresh | 361 | 706 | 66,466 | 761,817 | 286,900 |
| Total | 1,488 | 2,859 | 255,548 | 3,006,040 | 1,140,636 |

| Length | Min | Median | p95 | p99 | Max |
|---|---:|---:|---:|---:|---:|
| Encoder | 699 | 1,811 | 3,621 | 3,932 | 6,127 |
| Target incl. EOS | 367 | 722 | 1,177 | 1,386 | 1,928 |

## How much of the training signal traces to the same donors?

A fresh layout can still carry OCR and target content derived from one of the source templates. Grouping by `sourceDocumentId` counts those template families. The number of distinct layout proposals and the number of unique shipment examples answer different questions.

| Branch | Source IDs | Most rows from one source | Equivalent donors by rows | Equivalent donors by target tokens | Top ten share of target tokens |
|---|---:|---:|---:|---:|---:|
| direct | 53 | 1 | 53.0 | 49.6 | 26.9% |
| native | 78 | 10 | 73.6 | 69.3 | 20.6% |
| inpaint | 52 | 12 | 42.5 | 38.5 | 37.5% |
| edit | 54 | 4 | 40.7 | 36.2 | 40.9% |
| fresh | 36 | 24 | 19.2 | 17.9 | 67.3% |
| mixed | 112 | 47 | 58.6 | 53.8 | 32.1% |

Equivalent donors means the number of equally represented donors that would give the same concentration. It is the inverse sum of squared shares within each branch or the whole mixture. Token shares count answer tokens including EOS. A repeated donor can supply genuinely different values and layout proposals. These summaries quantify repeated exposure and do not estimate independent sample size or gradient contribution. A result from this mixture should be interpreted with the observed concentration in mind.

## What was measured

1. **File and row identity.** The configuration regenerated from the pinned comparison recipe, training location, count and digest matched byte for byte. The check verified the SHA-256 digest of every raw row against its corresponding lineage entry, matched source and document IDs to ordered receipts, and recomputed raw text and target hashes. Input files were hashed again after replay. The full training data SHA-256 was `69eba9298005ebc8440918da97d633961abeab98ad15fd3a292b5b701d525bb4`.
2. **Real preprocessing.** The production `prepare_datasets` path ran twice. The first call created a private 401.7 MiB Arrow file. The second returned the same file with identical cache identity, inode, modification time, length report and SHA-256. The warm output supplied the actual rows tested below. Both calls applied the production 5,500-token target exclusion rule. Page clipping happens earlier, so the proof also required preflight cut receipts to be empty and token decoding to reconstruct the entire prompted input.
3. **Batching and targets.** `MetadataStrippingCollator` wrapped `DataCollatorForSeq2Seq`, with right padding to multiples of eight. Each row ran alone and paired with its neighbor, for 2,976 checks. After removing padding, token IDs, attention masks, float32 spatial features, page IDs and role IDs were hashed together and checked against separately computed single-row receipts. The test verified all padding including label -100 and zeroed spatial padding. Labels round-tripped exactly to canonical R35 with one terminal EOS. The installed T5Gemma2 decoder shift routine ran against its pinned local configuration. Each shifted sequence matched a separate check for BOS, prior tokens and pad replacement. No model weights were loaded.
4. **Scoring and planned exposure.** Replaying each decoded target as its own prediction reproduced the individual composite and exact canonical answer, with support totaling 85,189 field, 15,351 category and 6,354 cargo facts. These are checks on serialization and scoring. They say nothing about prediction quality. The bucketed shuffled sampler returned six distinct permutations, each covering all 1,488 indices exactly once. One process, microbatch one, 48 accumulated rows and six epochs imply 8,928 row exposures, 31 updates per epoch and 186 total if the run completes.

## Reproduction and limits

From the private build checkpoint, run `decode/run_transport.sh release`. The entry point calls `decode/transport.py`, `decode/validate_transport.py` and `decode/transport_report.py`. The wrapper disables network use by Hugging Face and hides GPUs. It invokes the training Python environment and stores only private receipts, timings and logs from the check. Arrow files are removed after the cold and warm comparisons.

The replay left the saved YAML unchanged. Its in-memory view omitted validation and external records, redirected the cache and used one tokenization worker instead of four. These choices change cache identity. The CPU check covers train JSONL parsing, 16-row tokenization batches, target filtering, cache reuse, ordinary and spatial collation and sampler schedules. It does not exercise production worker concurrency, actual model wrapping, EVA initialization, optimization, generation or evaluation. No protected observations were opened by this replay.

The cold call including inspection and hashing took 27.86 s (53.4 rows/s), the warm call 4.02 s and the sampler, collation, decoding and scoring checks 21.81 s. End-to-end internal time was 58.51 s, including setup and final file checks. Peak main-process RSS was 1.68 GiB. These timings describe one local CPU verification. Loader fidelity cannot establish whether the asserted facts are true or whether the extractor will transfer to unseen documents.
