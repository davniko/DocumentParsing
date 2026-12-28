# Stage A packet selection and table controls

## What the two failures looked like

A six-column front could place freight payable and number of originals side by side, followed by vessel and ports, then cargo. The old check assumed both payment prompts belonged near the footer, so it discarded that front even when it met the physical requirements. The [source review and held-geometry probe](../r38-preclerk-20261227/tables.md) found the wider arrangement on 168 training fronts with matching heading text. The strict physical pattern matched 131 source fronts, 124 compiled training fronts and 119 of the 243 active six-column training examples. They came from one isolation group. Zero validation fronts matched. These observations justify accepting that layout when encountered. They do not establish its desired frequency.

Separately, a caller could request an actual freight grid and receive only a payment panel. The topology had the required freight role, but the physical decoder could assign it a panel kind or too little width to hold a grid. [Blueprint construction](../../src/document_ocr/synthesis/flow_v8/trainer.py) then had no grid owner and set both the plan and the output flag to absent. The old gate only checked a plan if one existed. This made a failed request appear satisfied.

## The new decision

* The [pair check](../../src/document_ocr/synthesis/flow_v8/packets.py#L536) applies only to the two objections about payment prompts more than 0.025 normalized page heights before cargo. Exactly one of each prompt must be present, freight on the left. Both must be at least one percent of each page dimension, with top and bottom alignment and a horizontal gap each within one percent of the relevant axis. Horizontal overlap beyond the shared arithmetic tolerance of 0.0000001 fails. The entire vessel field, loading port and discharge port must lie between that row and the cargo header. Exactly one of each of those four roles is required. A combined vessel/voyage field and a standalone vessel field are both supported. Stacked, separated, misplaced, incomplete and ambiguous groups retain their objections.
* The [hard gate](../../src/document_ocr/synthesis/flow_v8/packets.py#L572) checks the original grid request against the realized plan. The output flag, at least two columns and the existing [physical owner check](../../src/document_ocr/synthesis/flow_v8/renderer.py) must agree. On a negative request, payment panels and payment prompts remain eligible. The gate never reclassifies a panel as a grid. The raw comparison arm retains its existing physical owner rules.
* All independent party, route, overlap, cargo/header and B/L number checks still run. [Selection](../../src/document_ocr/synthesis/flow_v8/packets.py#L956) keeps the existing retry budget and ranks only physically valid candidates. A failed request draws another candidate. If the budget runs out, the caller gets an explicit rejected record or an exception according to its chosen mode. The standalone audit can still check physical integrity without a request when examining a historical form. Packet selection always supplies the request.

## Replay against the entry snapshot

The generated geometry was held fixed to isolate the packet decision. I decoded the 254 accepted LM trees from the earlier CPU replay. I used the original V8.3 checkpoints and training prior with 24 Heun steps, groups of 24, six-column trees first, seed 718143 plus batch offset. The independent geometry repeats reused the same 37 six-column trees with seed 934821 plus batch offset. Before applying the candidate I checked all 291 original reason lists against the earlier capture. All matched. The separate historical comparison reused 299 already returned packets, with the original request retained for each.

| Frozen geometry | Entry hard passes | New hard passes | Gained | Newly rejected |
|---|---:|---:|---:|---:|
| Main, two cargo columns | 5/7 | 5/7 | 0 | 0 |
| Main, three | 64/66 | 64/66 | 0 | 0 |
| Main, four | 19/31 | 18/31 | 0 | 1 |
| Main, five | 77/113 | 76/113 | 1 | 2 |
| Main, six | 14/37 | 33/37 | 19 | 0 |
| Main, all | 179/254 | 196/254 | 20 | 3 |
| Second six-column geometry | 13/37 | 32/37 | 19 | 0 |
| Previously selected GPU packets | 299/299 | 293/299 | 0 | 6 |

The main sample's three new objections that change the decision concern two panel-only fronts and one unclassified compartment 0.289 page widths wide, short of the existing 0.35 minimum. Three additional missing grids had independent hard failures already. Across all 590 comparisons, each removed reason was a payment-position objection and each added reason was a missing requested grid. No previously valid negative grid request failed.

Among the 299 archived packets, all 142 negative requests remain valid, including 89 with one or more payment panels. Of the 157 positive requests, 151 actually had a grid. Five of the remaining six contained panels only and one had an unclassified region 0.276 page widths wide. These are valid reasons to retry a grid request. That same narrower form can still be eligible when no monetary grid is requested. This historical comparison stops before any retry.

## Live replay, attribution and cost

I copied only the packet changes, trace schema and LM sampling callback over the private entry snapshot. I ran CPU inference in two threads, 24 steps, one warm-up and two measured repeats of each 16-cover batch. I disabled secondary pages to isolate the cover decision and kept the original form, density, carrier, grid, mode and seed of each request. Repeat traces were identical within each arm. The diagnostic panel deliberately included ten six-column cases with the payment pair, three cases where the original geometry lost a requested grid and three other controls. It includes 15 LM requests and one compositional request. This tests the mechanism on a deliberately selected set.

| Diagnostic panel | Entry | Candidate |
|---|---:|---:|
| Returned covers | 16 | 16 |
| Six cargo columns selected | 2 | 10 |
| Actual grids on five requests | 3 | 5 |
| Topology calls | 37 | 20 |
| Physical attempts | 35 | 20 |
| Median seconds per batch | 36.755 | 14.785 |
| Process peak RSS in KiB | 1,010,412 | 1,008,860 |

All ten selected six-column forms in the candidate carried the verified pattern. Three failed attempts reported a missing grid before retry. Fewer calls explain the speed difference. Batched sampling means one changed rejection can alter another cover's position in a later retry wave, so the exact outputs of all retrying documents need not be paired.

The equal-work control used a second, partly overlapping set of 16 requests with two compositional cases. Both arms selected the same cargo column counts in the same order, all grid requests were satisfied, and both drew 22 topology calls and 20 physical attempts. On two pinned CPU cores the median batch took 18.473 s at entry and 17.132 s with the changes. Process peaks were 1,010,868 and 1,011,144 KiB. An earlier unpinned run before merging the header scans gave 16.444 and 17.214 s, respectively. Timing at this sample size is noisy. The substantial reduction in attempts on the targeted panel is much better supported than an intrinsic speed change at equal work.

The hard check itself is cheap. Profiling on 590 fixed covers identified the per-region and pairwise scans. The updated code gathers roles, cargo boundaries, headers and the first notify field together. In an interleaved one-core comparison, the median gate time over 22 timed blocks of ten passes each was 29.91 μs before and 31.15 μs after, about 1.24 μs extra per cover. Both arms ran in one process with peak RSS 612,844 KiB. That cost is negligible compared with one model draw. Neither the speedup on the deliberately difficult set nor the isolated timing predicts the throughput of a new population.

## Interpreting the new trace

The [LM callback](../../src/document_ocr/synthesis/flow_v8/topo_lm.py#L399) passes every completed decode to [packet selection](../../src/document_ocr/synthesis/flow_v8/packets.py#L772). A failed parse has no decoded counts. The final [compositional sampler](../../src/document_ocr/synthesis/flow_v8/compositional.py) reports every internal attempt as well. A combination rejected before assembly has null decoded fields and an `assembly:` reason. Histograms of decoded columns must exclude unassembled and unparseable attempts. Counts apply to covers only.

The isolated packet comparisons above preceded the extension to internal compositional attempts. I separately replayed all 17 compositional requests and every recorded cover attempt from the A1 integration run with the full hook. The 21 cover attempts required 24 outer calls and 312 internal draws. The longest call required 151 draws. There were 220 draws without an admissible footer at the requested density, 38 role-cap failures, 21 missing vessels, six missing ports, one cross-band ownership rejection, one vessel conflict, one detached header and three excessive legal-prose counts. The remaining 21 made it to geometry. Every returned proposal matched the uninstrumented call at the same seed. A separate 128-request stress sweep used seeds 873070 plus 19 times the zero-based index, alternating the grid request and cycling three styles and three densities. All 128 completed and returned identical topologies with tracing disabled and enabled. Median sampling time per cover over seven timed sweeps was 0.781 and 0.797 ms respectively, with a combined process peak of 747,124 KiB. This isolates topology sampling, excluding geometry.

* The [per-draw record](../../src/document_ocr/synthesis/flow_v8/repro.py#L226) gives the outer sample number, seed, inner decode attempt, cargo and freight columns, grid flag and rejection reasons. Inner decode numbers start at one and use the same generator stream for the given outer seed. Replay that stream from the first draw. A seed alone cannot reproduce a later inner draw.
* Each cover attempt records the realized plans, the detected pair, the hard and soft findings and the actual Flow seed and batch index. A candidate can have a recognized pair and still fail another check. For a selected packet, the top-level effective fields refer to its winning attempt. A failed selection has null effective fields. A selected form with no freight grid has zero freight columns.
* The [summary](../../src/document_ocr/synthesis/flow_v8/repro.py#L352) counts positive requests and fulfilled positive requests. A mismatch on a selected packet and failure to select any cover are separate events. The selected column histograms use string keys. They include every selected cover, even if a later Clerk check rejects it. For final dataset distributions, filter by the terminal disposition as well. A draw can have several rejection reasons. Reason totals are not the number of failed draws.

The [dedicated contract tests](../../tests/test_flow_v8_packet_contract.py) include both vessel representations, threshold and geometry controls, duplicate and missing roles, independent defects, physical and raw requests, LM parse and validation retries, successful selection, full exhaustion and a payment-only form later rejected by the Clerk. The combined packet, routing and physical hygiene run passed 54 tests in 15.17 seconds after the final hook integration. Ruff passed on the affected modules and tests. No training data, model weights, generation distributions at the first draw, or budget limits were edited in this component. The checks establish a selection correction. They do not measure extraction accuracy or guarantee that a newly selected header will fit every possible caption.

## Reproduction notes

The private checkpoint's `packets` directory holds `regenerate.py` for the CPU geometry, `comparison.py` for decision equality and timing, `challenge.py` and `equal.py` for the two live batches, and `composition.py` for the final hook checks. The `candidate` subtree isolates the decision changes on the entry snapshot. The final hook check uses the integrated compositional code and the 1,564 V8.3 training fronts used in A1. No source OCR, shipment values or page images are needed in this appendix.

From the project root, run `python -m pytest -q tests/test_flow_v8_packet_contract.py tests/test_flow_v8_routing_contract.py tests/test_flow_v8_physical_contract_and_hygiene.py` in the training environment.
