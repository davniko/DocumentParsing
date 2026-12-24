# R37 OCR count limits

A count limit deserves a paired decoding test. Check both JSON recovery and owner accuracy. On 129 real positives, a limit at the distinct candidate count would intersect six of seven malformed parent lists. Five already had the correct parent sequence at that boundary. In four positive bills, a true parent first appeared after this proposed limit. Adding one spare slot preserves those later IDs but leaves four malformed lists with a duplicate within the allowance. Neither rule provides a guarantee for unseen bills.

## Populations and evidence

This is a retrospective CPU diagnostic. No counts, thresholds or model coefficients were fitted to real labels. Native OCR is the sole source of evidence. Existing labels and outputs enter the audit after the count proposals. The population reader uses the exact input pins from the earlier occurrence audit. Historical rows were selected from 130 linked, unblocked generator training groups, parsing only the source key before eligibility. No new held-out bills were opened. The two real panels were already exposed. The v3+ and NEXT populations below are separate full training populations. Synthetic 89 is the pre-existing scoring panel.

For a positive bill let **D** be the number of distinct IDs passing the frozen scanner's checksum test across the full bill. It allows separators, nearby split fragments, and up to one OCR confusion under the existing fixed mapping. Every qualifying candidate contributes at most one slot. These substitutions concern counting only. D retains candidates beside references and seal labels to avoid suppressing plausible cargo rows. The comparison called active removes IDs only seen under a possible reference caption. The broad control matches any checksum-valid substring within a region after removing non-alphanumerics. A checksum-valid prefix in a longer number on one empty real bill illustrates the difference from a full candidate.

| Population | Bills | Present | Parents | Present with repeated ID | D exact on present | D too low | D too high | Absent with D positive |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Historical generator train | 140 | 121 | 185 | 12 | 120 | 0 | 1 | 0/19 |
| v3+ train | 624 | 548 | 1,980 | 41 | 548 | 0 | 0 | 19/76 |
| NEXT train | 336 | 293 | 1,151 | 15 | 293 | 0 | 0 | 14/43 |
| Synthetic scoring | 89 | 74 | 236 | 6 | 74 | 0 | 0 | 2/15 |
| Exposed real | 149 | 129 | 405 | 8 | 127 | 0 | 2 | 0/20 |

No positive reference ID was absent from the inclusive candidate set. The one-character allowance recovered two IDs on one NEXT bill and one ID on a real singleton. It also admitted one extra candidate on each of two real bills. Active-only counting eliminated all synthetic negative references, but excluded two singleton owners in historical training, one owner in v3+ and 19 of 20 true owners on one real bill. In the last case a nearby seal caption made a genuine equipment column look like a reference. Counting occurrences instead of distinct IDs overestimates 10 real positives and 12 historical positives. A bill-number substring scan misses one Val and one Ext positive in addition to the extra candidate on an empty real bill.

**Presence and cardinality are separate.** The frozen NEXT binary vote was correct on all 149 exposed real references and 89 synthetic scoring references. On the generator-eligible history it correctly admitted 119/121 positives and rejected 19/19 negatives. Both misses were singleton records with a checksum-valid ID. One had no recognized context features and the other was adjacent to a seal caption. Therefore a zero bound from the binary vote blocks two valid historical targets even when positive cardinality is permissive. An exploratory abstention on negative votes with checksum evidence leaves both cases open, along with the negative synthetic references. This is a trade-off, separate from the precommitted binary test.

## Placement semantics

In each population, all references have at most one goods item. Each has one placement per parent, no duplicate placements, and the same ID set on both sides. One historical reference changes the order. The current R35 direct validator requires parent uniqueness and placement membership. The schema probe successfully validated two placements for one parent inside one item and two items sharing that parent. It rejected a repeated parent and an orphan placement. Consequently even an array-specific placement length bound reflects the empirical recipe. A bill-wide sum limit would also bar legitimate sharing across goods items. Avoid forcing the same sequence on both paths or treating emitted parent count as a reference. Five parseable positive predictions and seven parseable negative predictions already have more placements than emitted parents.

## Parent step-65 trace

The audit counts equipment key starts inside each compact JSON array, including a final unfinished identifier. Parsed JSONs are independently checked against actual array lengths. For these primary bounds the overrun bills are identical when counting only completed ID values. These are potential interventions in existing prefixes. A changed grammar can alter earlier tokens, other fields and validity, which require a separate decode.

| Applied separately to parent and each placement array on 129 positive real bills | D | D + 1 |
|---|---:|---:|
| Any overrun | 13 | 7 |
| Parent overrun | 12 | 7 |
| Placement overrun | 5 | 0 |
| Both | 4 | 0 |
| JSON already parseable | 6 | 0 |
| Invalid in parent list | 6 | 6 |
| Invalid later in marks | 1 | 1 |
| Parent overrun with exact parent sequence at the limit | 8 | 0 |
| First correct parent lost beyond the limit | 4 | 0 |
| First correct placement lost beyond the limit | 3 | 0 |
| Positive bills with any late true ID | 4 | 0 |
| Parent list already duplicated by the limit | 0 | 4 |

Of the 12 malformed positive JSON outputs, seven ended in the parent list, four in marks and one in volume. The remaining parent loop has six emitted entries for six true owners, with duplicates inside the limit. No upper count fixes it on its own. The one marks case with an earlier overrun may still loop in marks after intervention. Of the 13 positive D overruns, five concern bills with repeated OCR evidence and eight have no detected repeat. Nine include a repeated output ID. This is broader than repeated disclosures alone.

For the 20 real negatives, the separate zero branch would intersect 11 parent arrays and 19 placement arrays, overlapping on 10 bills. Three outputs were malformed, one in the parent array and two in placements. Seven parseable negative outputs have placement IDs without a parent array.

A practical experiment keeps the previously fixed binary branch and compares D versus D + 1 as upper bounds for each positive array independently. If a positive vote lacks any validated candidate, skip the count limit. D is the stronger test for recovering the correct parent sequence. D + 1 isolates long-loop containment with fewer effects on previously parseable outputs. Record raw and schema validity, exact ID sets and sequence, first lost owners, placement quantities, seals, and changes outside equipment. No constrained decode, serving modification or change to the frozen classifier was made by this probe.

## Run

From the checkout root in the existing local environments, with no model or OCR engine needed, run the following.

```bash
export PYTHONPATH=.:src:scripts
export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
d=artifacts/r37-production-20261220/cardinality
v="$HOME/.local/share/venvs"
"$v/documentparsing-synth/bin/python" -B -m pytest -q -p no:cacheprovider "$d/test_counts.py"
"$v/documentparsing-train/bin/python" -B "$d/measure.py"
```

All five tests and Ruff checks passed. The full audit took 6.89 seconds with 196,140 KiB peak process RSS. Two runs produced the same `counts.json` SHA-256 `582ac88ad4b15b7a45b12f241c87afdbd9b8cdf84bee0c8360544bcc27134345`. That aggregate contains references and predicted-prefix counts per cohort, conditioning and sensitivity variants, schema probes and input pins. Zero counters that never fire in a conditional branch may be absent. The two real splits are also pooled as real149. No OCR text, labels, bill identifiers or per-bill predictions are saved.
