# Packet selection and Clerk routing

The emergency sheet provider was changing how the Clerk planned the original shipment. This made a document longer even when there was room for its information on the cover. Fixing that choice alone removed nine pages from the 150-profile replay and eight from the 500-profile replay. All 300 target comparisons were equal and all 300 Clerk conservation checks passed. These comparisons isolate routing. They precede OCR and exclude the other stationery, typography and evidence changes.

## What changed in routing

The [earlier matched experiment](../r38-stationery-review-20261227/reader.md) showed that seven one-page requests could fit without additional sheets if the emergency callback was unavailable. Five had voluntarily deferred party identifiers and two had deferred marks. The old condition treated the ability to create another sheet as evidence that another sheet was intended.

The [Clerk](../../src/document_ocr/synthesis/flow_v8/clerk.py) now checks whether the input packet actually has a planned rider. It applies that check to identifier placement, agent and other optional notes, descriptions, split descriptions, marks, net weight, schedule previews, planned splits, transfers and continuation recaps. The callback is consulted only when pending items require additional sheets. The existing extra-sheet limit and no-progress guard remain active.

A physical overflow still sends records to a continuation. The Clerk reports a split if some equipment rows fit and a rider-only schedule if none fit. When no rider was planned, it retains the actual cover placement. It no longer requests a second rendering solely because the caller provided an emergency callback. No new random draws were introduced for this policy. A planned sheet still permits the regular presentation choices.

### Paired results

Inputs were the archived pre-fill packets from the December 27 audit, 150 seeds starting at 990001 with increment 17, once per profile bank. The two bank arms share shipments. They represent 150 unique requests. I froze the original code and applied only the routing edits in a separate private copy. I supplied the actual previously issued extra blueprints in order, asserted their draw seeds, capped the callback at the number originally issued, enabled vector validation, compared every returned target with the prior recorded target and counted final pages.

| Outcome | 150 profiles | 500 profiles |
|---|---:|---:|
| Total sheets before → after | 350 → 341 | 347 → 339 |
| Original one-page requests still on one page, out of 51 | 8 → 15 | 10 → 15 |
| Two pages reduced to one | 7 | 5 |
| Three pages reduced to two | 2 | 3 |
| Unchanged page counts | 141 | 142 |
| Increased page counts | 0 | 0 |

I also reran all 150 requests in the first arm with a callback present and zero additional sheets permitted. Clerk conservation within the planned budget rose from 84 to 93. The additional fits occurred at zero-based ordinals 2, 32, 35, 39, 72, 105, 125, 133 and 144. No previous fit was lost. All six alternating replay rounds agreed. This establishes that the drop in sheet count was caused by improved fit within the requested budget. There are still 57 cases needing overflow in this isolated arm. These counters do not measure OCR survival, authenticity or KIE accuracy.

## Physical cover checks

The [cover validator](../../src/document_ocr/synthesis/flow_v8/packets.py#L519) uses the [physical solver's](../../src/document_ocr/synthesis/flow_v8/physical_form.py) normalized tolerance of 0.0000001. A width or height within float32 rounding of its minimum no longer fails a second test on decoded coordinates. Invalid and non-finite dimensions still fail. The cargo width and height floors of 0.45 and 0.10 apply to the primary cargo canvas, chosen by the same area rule used to assign the main table. Secondary bands still participate in finite bounds and overlap checks.

A cargo grid must fit its primary canvas and at least one caption region. The [shared renderer](../../src/document_ocr/synthesis/flow_v8/renderer.py) determines whether a minimal printable width survives the intersection for every track. This permits small offsets and multiple header candidates. A freight plan also needs a valid grid owner. An adjacent payment prompt alone cannot own a physical freight grid. This check is a necessary condition for printing, with full heading fitting and actual unit delivery checked later.

I applied both validators to identical frozen blueprints before running any new geometry solver.

* Earlier selected synthetic covers passed 150/150 before and 149/150 after. Only ordinal 94 failed. Its header began at normalized x = 0.47879, while the first two columns ended at 0.22320 and 0.34176. Neither had any printable intersection. That combination now triggers a redraw.
* Historical projected validation covers passed 59/94 before and 62/94 after. Ordinals 6, 8 and 77 each had a small secondary canvas whose dimensions had vetoed a valid main canvas. All prior passing projections remained valid. This is a test of the rendered projections of the historical records. It does not classify the source documents themselves.

## Retry behavior and trace interpretation

[Packet assembly](../../src/document_ocr/synthesis/flow_v8/packets.py#L858) stages each request's cover and secondary topologies before joining the Flow batch. A failed secondary draw used to risk leaving unrelated work in the manifest. A topology rejection now records the sheet, error and request while other packets continue. Torch out-of-memory errors propagate. Initial topology exhaustion is distinct from a hard-invalid rendered cover.

After the initial cover, hard failures have up to eight repair rounds. A round where every repair draw fails no longer stops later eligible rounds. Soft retries stay within the first three rounds. The selector remembers the best hard-valid candidate, ranks by number of soft warnings and retains the earlier candidate on a tie. A later unsuccessful attempt cannot erase that winner. Exhaustion without any valid candidate produces a recorded rejection and a missing packet at the same index, or raises when strict exhaustion handling is enabled.

The [attempt receipt](../../src/document_ocr/synthesis/flow_v8/repro.py#L226) records the round, outer topology seed and number of sampler calls, sampled density condition, Flow batch seed and offset where applicable, effective density, warnings, hard failures and exception text. The selected round gives the winner. Effective density is computed from its count of non-spacer regions, distinct from the original request and topology condition. A rejection has no winning density or style. The topology counter measures outer cover sampler calls, excluding decoder-internal token steps and secondary pages. Batch seed and index support replay with the same batch structure. They do not promise a bit-identical result from arbitrary rebatching.

Terminal rejection reasons and failed intermediate attempts have separate summary fields. In a one-thread CPU smoke run using the first 20 original requests with v8.3, both topology modes were exercised, 15 LM and five compositional. All 20 returned hard-valid covers in 31 candidate rounds. Four effective densities differed from the request. The terminal hard rejection summary was empty while intermediate failures were recorded. I independently recomputed density from each selected cover and checked it against its receipt.

## Release identity and invocations

[Pin resolution](../../src/document_ocr/synthesis/flow_v8/repro.py#L140) verifies named v8.0 and v8.3 releases against the full SHA-256 values of the topology checkpoint, geometry checkpoint and compiled split digest. The split digest includes required train and validation files and any present manifest, compilation summary and statistics files. This is a content check against the two recorded local releases. A relocated named bundle must match all three digests. The generator verifies a precomputed receipt again immediately before loading, protecting against stale paths and changed artifacts between resolution and setup.

The [Stage 3 builder](../../scripts/build_flow_v8_stage3_dataset.py) already passes a resolved bundle. For a released set use `--bundle-version v8.3` or `--bundle-version v8.0`. For a custom set omit the name and provide all of `--topo-ckpt`, `--flow-ckpt` and `--compiled-dataset-dir`. Python callers must similarly supply a resolved bundle or a complete explicit triple. The no-argument model fallback, partial overrides and simultaneous bundle plus paths are rejected. A custom triple receives a receipt for its contents. Its provenance and model compatibility remain the caller's responsibility.

## Timings and tests

The benchmarks used one CPU thread with CUDA disabled. The private checkpoint retains the pre-change source, the isolated Clerk variant, the 150-request and 500-profile replay receipts, and the scripts `panel.py`, `perf.py`, `paired_hard.py`, `probe_gates.py`, `live_old.py` and `live.py`.

| Workload | Before | After | Interpretation |
|---|---:|---:|---|
| 9,000 cover checks, alternating median CPU time | 0.718 s | 0.200 s | Six rounds per version, 150 frozen covers × 60. Combined process peak 739,016 KiB. |
| 150 Clerk fills with no extra sheets, alternating median CPU time | 2.047 s | 2.061 s | Six rounds per version. Combined process peak 728,232 KiB. About 0.09 ms more per document, within the observed variation. |
| Separate runs of that Clerk panel, median wall time | 1.967 s | 2.066 s | Three repeats per version. Whole-process peak RSS 716,784 → 739,704 KiB. These runs included imports, loading and subsequent gate checks. |
| Resolve and load v8.3, cumulative wall time | 5.02 s | 5.95 s | Includes rechecking the supplied receipt at setup. |
| Entire CPU process for 20 packets, one run each | 63.15 s | 56.15 s | Peak RSS 1,008,744 → 1,008,804 KiB. Both returned 20/20. Concurrent solver changes and scheduling prevent attribution of the time difference to routing. |

The hard-gate profile showed millions of repeated min/max calls for pairs already separated on one axis. The new fast path skips only disjoint or exactly touching pairs. The overlap threshold remains in force. Both the unoptimized and optimized new validator produced the same accepted sets on both panels. The former live summary reported one density change and 1.0 topology attempts per request. Three old effective-density receipts disagreed with the observed count. The new run had zero such discrepancies and 1.55 outer samples per request. The additional recorded changes are improved measurement.

The combined [routing tests](../../tests/test_flow_v8_routing_contract.py) and [Stage 3 tests](../../tests/synthesis/test_flow_v8_stage3.py) passed **39/39 in 8.21 seconds**, peak RSS 755,660 KiB. Run `python -m pytest -p no:cacheprovider tests/test_flow_v8_routing_contract.py tests/synthesis/test_flow_v8_stage3.py -q` in the project environment. Tests include a failed redraw wave, strict exhaustion, best soft-candidate retention, failed rider or legal topology, release and custom pinning, geometry boundaries, false header ownership, unchanged output with an unused callback, deliberate continuation and a real ten-container overflow. The focused Ruff check and formatting check passed on the packet selector, receipt module and new routing tests.

Three older failures also reproduced against the archived source. The fixes preserve what those tests were intended to establish.

* The counter test's supposedly empty rider carried a real service-mode entry. Giving that value its own cover box by splitting the export-reference space exercises the intended unused-rider path. The narrow counter, exact one-page result, evidence audit and no-progress checks remain.
* The preview test's complete equipment number appeared on both pages with a separated prefix and check digit. The test now requires that exact prefix, serial and check digit together on one line on each page. It permits a space or hyphen at the two natural boundaries.
* The date evidence check missed a physically wrapped issue date. The independent evidence fix made the original test pass across all 24 seeds without a weaker expectation.

A further master-title assertion became case-sensitive to a legitimate mixed-case caption during the stationery work. It checks the full original wording after case and whitespace normalization. A temporary drop in legal-page density during integration was resolved by isolating the notice random stream, retaining the 7,000-character requirement.
