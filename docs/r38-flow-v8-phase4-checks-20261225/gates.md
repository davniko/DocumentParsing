# Independent replay of the Flow V8 Phase 4 gates, 25 December 2026

[Back to the independent review](../r38-flow-v8-phase4-independent-review-2026-12-25.md) · [Local replay guide](replay.md)

## What the actual builder accepted

I ran `scripts/build_flow_v8_stage3_dataset.py:618–798` on an isolated copy of the complete manifest and persisted OCR under `artifacts/flow_v8/stage3_phase4_r35_1488`. I removed the stopping count in the replay arguments only. No OCR, rendering, checkpoint or dataset changes. All 1,488 shipped rows were an exact byte prefix of the replay. SHA-256 `7f5bb7f0508c1f37539d9168f07afac071ff8da6fab6379627211060873faa87`. Another 31 of the unvisited 39 survived, making 1,519/1,720 (88.31%). The report's 1,488/1,681 (88.52%) is correct at the stopping point. Evaluator protection loaded 149 OCR hashes and 147 nonempty distinct bill numbers. Zero retained overlaps on either key. That addresses exact identity only.

All 1,720 raw manifests had selected fact conservation, equal required and placed counts, and no pending cargo. That is compatible with 402 packets requiring extra rider creation (350 accepted). `clerk.py:1837` marks even ordinary rider mentions as overflow. 1,677 raw and 1,452 accepted have some such mentions. The correct claim concerns final loss. `clerk.py:894–1027,4605–4632` enumerates selected facts, sometimes accepts text presence anywhere, and does not establish semantic ownership of every target. The manifest contains 30 accepted targets with no BL number, so that particular deduplication key cannot protect them.

| First 1,681 packets | Retained | Rate |
|---|---:|---:|
| No containers | 211/232 | 90.9% |
| One | 687/773 | 88.9% |
| Two to four | 319/357 | 89.4% |
| Five to nine | 128/153 | 83.7% |
| Ten or more | 143/166 | 86.1% |
| Planned or added rider | 1,005/1,158 | 86.8% |
| Neither | 483/523 | 92.4% |
| Topology mode A | 1,280/1,445 | 88.6% |
| Topology mode B | 208/236 | 88.1% |

Some selection exists by numeric style (47/59 leading-zero and 113/138 European versus 189/202 trailing-three) and scan profile (174/205 noisy scans versus 428/477 scans). These are descriptive strata with covariates. It would be hard to explain the entire transfer gap by loss of high-count examples. 271/1,488 retained have five or more containers, compared with 6/60 validation and 19/89 extension.

## Mutation controls

For each retained document choose the first eligible pair, change only that relationship in the original target before alignment, keep OCR fixed, and check the production evidence function. For survivors replay alignment, marks, verbatim, evidence, schema and leaf tests and confirm that scoring sets change. For OCR interventions keep the labels, mutate just the specified regions, reserialize the OCR and require the retained target to be unchanged. These are control tests for detector sensitivity. They supply no estimate of the prevalence of naturally wrong relationships.

| Intervention | Accepted after mutation / eligible |
|---|---:|
| Exchange two unequal lists of seals | 0/549 |
| Exchange first seals in distinct OCR regions with unique same-page occurrences | 0/549 |
| Exchange two distinct per-container quantities | 0/360 |
| Exchange two different size/type pairs | 1/84 |
| Replace originals above one with one | 5/808 |
| Swap two identifier types within shipper or consignee | 50/299 |
| Exchange entire shipper and consignee objects | 377/1,443 |
| Exchange port of loading and port of discharge | 1,459/1,459 |
| Replace prepaid with collect or vice versa | 128/1,274 |
| Exchange two standalone PREPAID and COLLECT cover headings | 610/610 |
| Add 11,111 to gross weight | 0/1,436 |
| Change first significant digit of a unique gross OCR token under the configured print convention | 17/761 |
| Change last digit of the same OCR token | 483/761 |

The heading intervention measures insensitivity to heading permutation. It does not show the correct payment category actually changed, since some documents have an independent declaration or no amount below the headings. The gate checks declarations and the empty-arrangement case at `evidence_gate.py:766–804`. Port leaves are checked separately for text anywhere (`scripts/run_pillar1_validation_batch.py:1517–1521`). The gate has no general port ownership check. For parties, 1,035 whole-object changes hit evidence rules and 31 more hit leaf rules. This is a reason to compare programmatically known field paths to matched OCR regions and role headers before accepting examples, with specific interventions for party IDs and routes.

The earlier stress test named `corrupt_gross_digit` at `scratch/verify_phase2c_surgical.py:147–153` adds 11,111 to a target. That explains why the strong prior result can coexist with the new result. `evidence_gate.py:374–435` creates rounded candidates down to whole numbers and excludes only adjacent digits. A decimal separator can therefore end a match inside a different number. It also permits header units across the document. I tightened the independent probe to require exactly one numerical match under either US or European interpretation, a well-formed numeral with matching unit in that region, and no remaining exact number in any OCR region after mutation. Of 641 such cases, 403 final-digit edits and 17 leading-digit edits still passed the evidence gate. The latter all changed the number by over 10% under both interpretations. The retained set itself has a numeral of exact value somewhere for 1,436/1,436 gross, 410/410 net and 913/913 volume targets, allowing either decimal interpretation. That control still allows unrelated same-value tokens. Use full decimal tokens, the actual emitted formatting and amount ownership as positive controls before any tighter rejection policy.

## Over-rejection test

`evidence_gate.py:889–917` may replace a same-line type with an unrelated registration-type caption from the preceding four OCR lines. `clerk.py:2144–2198` creates the two-line declaration specifically for shipper and one of three generic identification headers. The gate's commercial-registration regular expression also misses the Clerk's full-word variants. I tested a local in-memory variation confining the override to the intended pattern and recognizing the two known full-word declarations. All 1,488 originals passed, 249/299 identifier swaps were still caught with no change in which ones, and 10 of 21 first type rejections became candidate recoveries. One other was blocked downstream and 10 retained the original objection. All five additional feasible type swaps on the recovered candidates were caught. These are exploratory pre-deduplication candidates, with no writes to the original dataset. The gain is too small to treat as a main remedy for the extractor gap. An eventual solution should link declarations to the correct ID in the same visual block.

## Reproduction

Run from the repository root with `A=artifacts/flow_v8/stage3_phase4_r35_1488` exported, one thread per CPU library, CUDA disabled and bytecode generation off. Use the training virtual environment, setting `PYTHONPATH` to repository root, src, scripts, and synthesis environment site-packages. Run `replay.py`, `natural.py`, `extras.py`, `challenge.py`, `numeric.py` and `lookback.py` individually. The Boolean failure flags in numeric and lookback logs use True for rejected. The field-pair and OCR-digit mutations extend the earlier private Phase 2 probes in `fields/swaps_raw.py` and `tables/ocrguard.py`. The unmodified replay used 78.51 seconds and 350,084 KiB peak RSS. The mutation sweep used 187.63 seconds and 139,896 KiB peak RSS. The scripts are offline diagnostics and were never integrated into the builder.

| File | SHA-256 |
|---|---|
| generated_manifest.jsonl | ed9382f8e9c2a3b24c9b7d471546c951be03d340781cb31022bdef3f25723b29 |
| raw_ocr_pages.jsonl | c442fb593c3369be900d0bcbdd58ef53da2bcf8d285b45bcf43476d783d9c781 |
| build_flow_v8_stage3_dataset.py | 1380000723a7cc7997e9245de892376724ea2a1e7e6060a3cabcc71af560b0a5 |
| evidence_gate.py | 855e885f60f3737412956bfd21feed1b9070c92e0a894b882c9890f9a1de6fb7 |
| clerk.py | d2927454e9c1ee8ea4201682df551243cf580a88d8a24a67ebb0d3d7c911a66f |
