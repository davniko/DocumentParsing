# Phase 4 independent cargo and continuation review

[Back to the independent review](../r38-flow-v8-phase4-independent-review-2026-12-25.md) · [Local replay guide](replay.md)

## Main finding

Across **590 Phase 4 training bills with multiple containers, zero required recovering some equipment IDs from the cover and others from later pages**. A complete later list can repeat IDs printed on the cover, teaching the model to ignore those cover mentions. That policy fails when a real continuation begins where the cover left off. This is a confirmed gap in the input population. Its treatment effect on the extractor remains unmeasured.

### What the extractor received

I aligned each corpus to the current tokenized Arrow files via the run's `dataset-report.json` cache identity and document ID. I decoded the cached `input_ids` grouped by positive `spatial_pages`, retaining page order and dropping the zero special-token group. Phase 4 step 124 and Option B step 186 have byte-identical tokenizer JSON. For each target equipment ID I looked for an uppercase alphanumeric match on each page. All train IDs appeared, as did 404 of 405 real IDs. This is an occurrence check. It cannot certify locally associated quantities, unique records or page function. The check is insensitive to one occurrence being a pointer. A separate single-OCR-region match gave identical Phase 4 and Ext multi-container page classes. The count of Option B split bills fell by one under that stricter match. Splitting one ID across OCR boxes is enough to change it.

A split here requires **one ID seen only on the cover and another ID seen only on later pages**. Other IDs may repeat. The unit is a document, and later pages are aggregated. This probe cannot identify how multiple consecutive later pages are subdivided.

| Cached input, 2+ equipment IDs | Phase 4 | Option B | Val + Ext |
|---|---:|---:|---:|
| Total | 590 | 577 | 54 |
| Cover only | 190 | 197 | 28 |
| Later pages only | 359 | 180 | 14 |
| Partial cover list, complete later list | 36 | 21 | 1 |
| Full list in both | 5 | 13 | 1 |
| Full cover list, partial later list | 0 | 0 | 1 |
| Both necessary for complete list | **0** | **166** | **9** |

| Cached input, 5+ equipment IDs | Phase 4 | Option B | Val + Ext |
|---|---:|---:|---:|
| Total | 271 | 259 | 25 |
| Cover only | 3 | 9 | 5 |
| Later pages only | 247 | 106 | 9 |
| Partial cover list, complete later list | 21 | 18 | 1 |
| Full list in both | 0 | 2 | 0 |
| Full cover list, partial later list | 0 | 0 | 1 |
| Both necessary for complete list | **0** | **124** | **9** |

The external report's 61.9% versus 42.6% reproduces as 365/590 vs 23/54 using any raw literal ID on any page after page 1, `scratch/diagnose_ext89_gaps.py` lines 91–96. Option B is 336/577 by that test. Normalized cached inputs give 400/590, 380/577 and 26/54 for Phase 4, Option B and real bills. The coarse rate makes the two training populations look much more similar than their actual tasks. An occurrence need not be a row containing a quantity. A fixed target of 45% would not ensure any true continuation examples.

The source of the strong preference is visible in `src/document_ocr/synthesis/flow_v8/clerk.py` around lines 3060–3065 and 4248–4358. The initial cover queue includes the rows. A partial spill of five or fewer rows can trigger complete transfer. Planned riders also favor complete transfer at five or more containers. That branch removes all container rows from the cover, optionally previews up to two IDs, and sends the full schedule to later pages. The alternative branch can preserve spill rows. The accepted corpus offers no examples requiring both page groups. A generation trace of attempted and rejected branches would separate how much the selection gate contributed.

## Which failures matter

I joined by ID, verified the references against the curated targets, and compared the saved Ext predictions from Phase 4 step 124 and Option B step 186. This is the comparison of the two selected models. Both training files and all real targets have exactly one goods item, with one distinct placement per inventory ID. These results have no coverage of multiple goods items, multiple shipments or repeated allocations to the same ID.

| Ext, both outputs parseable, exact ID and quantity | Bills | Phase 4 | Option B | Net pairs lost |
|---|---:|---:|---:|---:|
| No containers | 5 | — | — | 0 |
| One container | 32 | 19/32 | 28/32 | 9 |
| 2–4 | 8 | 16/19 | 16/19 | 0 |
| 5+ cover only | 3 | 15/16 | 15/16 | 0 |
| 5+ later only | 5 | 67/79 | 73/79 | 6 |
| 5+ requires both | 4 | 19/38 | 32/38 | 13 |
| Total | 57 | 136/184 | 164/184 | 28 |

Phase 4 produced fewer correct pairs on 15 documents, more on two and equal numbers on 40. A paired document bootstrap of the micro recall difference gives −15.22 percentage points, 95% percentile interval −25.88 to −6.90 over 10,000 resamples with NumPy seed 42. This describes this selected panel under document resampling, with no training-seed or source-family uncertainty. The split-only slice is small. Outside it the residual gap is 15/146. All six Ext split bills together, counting two Phase 4 invalid outputs as misses, give 19/59 vs 53/59. These six bills account for 34 of the 85 net missed integer quantity facts in the full Ext comparison. This does not establish a causal fraction recoverable by changing scheduling.

On all 184 shared reference placements the ID occurred within a single OCR region after normalization. Among 48 missing Phase 4 pairs there are 30 IDs absent from both predicted inventory and placements, 3 IDs present only in inventory, and 15 linked IDs with incorrect quantities. Option B misses 20, comprising 16 absent and 4 incorrect. For the 148 IDs both models linked, quantity was correct on 134 vs 145. Eleven of the 15 Phase 4 wrong quantities cluster on three bills. This isolates both missing links and genuinely wrong values.

Examples by zero-based row of `validation-ext-r35.jsonl`, without shipment text

- Row 55 has five IDs on the cover and four on page two. Phase 4 got the four later pairs and none of the five on the cover. All five lost IDs and reference numbers appear within their respective OCR regions. Option B got all nine.
- Row 24 spans three pages. Phase 4 gets five of six IDs but no correct quantity pair. All six reference numbers occur in the same OCR regions as their IDs. Option B gets five pairs. Row 26 shows the reverse failure direction, with both models retaining six cover pairs and losing the three later pairs.
- Row 22 has seven IDs on page three and six on page five. Both models lose the last six. Both outputs are valid JSON. The cached input has 15,185 tokens. Phase 4's longest train input has 10,742. The test corpus has no reported total source truncations, and the six IDs occur in the encoded input.
- Row 57 has 19 correct Phase 4 pairs and 19 absent size categories despite matching inventory IDs. Option B gets all 19 sizes. On row 10 the comparison flips, with Option B misclassifying 18 out of 19 sizes and Phase 4 recovering all 19. The reported aggregate 115/168 vs 131/168 consists of 25 vs 18 missing inventory IDs and 28 vs 19 missed sizes on matched IDs. Two documents dominate the latter comparison.

### Row evidence

As an observational check on non-null quantities of multi-container bills, I measured whether any occurrence of the numeric value lies within half the larger OCR box height in vertical center distance from the ID on the same page. I removed US thousands commas as in the repository gate, and required digit boundaries around quantities. Phase 4 has 3,389/3,449 such matches (98.3%), Option B 2,682/3,258 (82.3%) and real bills 261/319 (81.8%). Restricting to bills with varying placement quantities gives 2,267/2,308, 1,755/2,132 and 111/144. This loose check can hit an unrelated number and cannot prove ownership. It suggests direct same-line evidence is unusually common in Phase 4. A continuation experiment should also preserve the ability to render multiline rows and vary relative vertical offsets, with independent checks on association.

### Official scoring and JSON

I replayed `document_ocr.training.metrics.structured_metrics` case-insensitively with task `bill_of_lading_extraction_r35_reduced_direct`. Full Ext gives 293 correct cargo facts, 35 extra and 270 missed for Phase 4 (F1 0.657688). Option B gives 455 correct, 36 extra and 108 missed (0.863378). Invalid documents account for 187 and 64 missed facts respectively. They include zero predicted cargo facts by construction. The difference of 123 is descriptive, since a syntactic repair need not recover the content. The shared-valid F1s of 0.835517 vs 0.918396 include 151 vs 168 correct usage links and 136 vs 164 correct integer quantity facts. The production quantity scorer also uses the aligned placement index. Its true-positive counts here equal the raw pair intersection counts.

Five of ten Ext bills with 10+ containers fail JSON in Phase 4. Three of those five re-tokenize to 3,599 tokens without special tokens, consistent with hitting the 3,600-token generation limit. Two end at 643 and 1,447. Option B's single invalid ends at 1,750. The longest reference in the whole test is 2,144 tokens per the dataset report. This supports investigating decoding failures separately. Length alone cannot establish repetitive looping.

Replaying `scratch/diagnose_phase4_s186.py` with the repository path replaced by the current working directory reproduces 42 shared parseable Val outputs. Their inventory counts are 67/72 vs 70/72, their size counts 58/67 each and their exact placement pair counts 56/72 vs 61/72. Delivery agent names are 14/19 vs 16/19. Some published table values differ. Eight placements lack reference quantities and both models supply numbers on all eight. Production quantity recall on populated rows is 56/64 vs 61/64, with those invented quantities contributing extra facts.

## Controlled next comparison

Keep facts, layouts, content budget, OCR, gate and extractor recipe paired. Change the transfer policy only where a genuine prefix can be kept and a suffix fits later. Include preview-plus-repeat, full later, full cover and genuine split as separate measured outcomes, plus schedules spanning multiple later pages. Count attempts, rejects and accepted training coverage per mode. Verify recovery from cached model input and test row ownership on deliberately swapped unequal values before training. Track cover-only and later-only link recall within split bills, quantity given linked ID, duplicate rows, invalidity and full composite at matched checkpoints. Keep the 1-container and other remaining deficits visible. Six real split bills are too few to tune exact production mixture weights or to prove an uplift.

## Reproduction

The audit scripts run from repository root with the training Python environment and `src` on the module path. `probe.py` verifies references, `dec.py` separates link and value failures, `loc.py` reproduces the literal-ID test and measures lengths, `footprint.py` handles genuine splits and the numeric-normalization probe, `cache.py` verifies the actual model-facing page footprint, `official.py` replays production metrics and `contrast.py` calculates paired uncertainty. Use the split counts in `cache.log` and row support counts in `footprint.log`. The raw mixed-page label in `loc.log` includes previews and its raw quantity counts omit thousands normalization.
