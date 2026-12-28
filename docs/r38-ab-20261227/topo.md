# Four-band composition, field ownership, density and table conditioning

## Why the join needed repair

A valid block from one form can compete with a different block for the same field on another. The [pre-Clerk trace](../r38-preclerk-20261227/topo.md) found two booking boxes on each of two selected Mode B covers. Zero of 1,924 physical cover proposals and zero of 1,564 training cover inventories repeated that role. The draw log and the actual sampled subtrees place one instance above the route block and the other inside it. A global cap of two allowed this. Lowering every cap would also remove valid, visibly repeated fields.

I reconstructed the training band boundaries around the same cargo interval as the sampler. For a repeat I kept the order of the four bands (top, routing, cargo, footer) and every occurrence, even when two belonged to the same band. A total of 1,165 staged training covers had usable four-way boundaries for this check. They can provide evidence of *where a field repeats* even when an unrelated role is unresolved. The narrower unchanged donor rule still requires all structural leaves to have a named role.

| Role | Training observations within those 1,165 covers | Consequence |
|---|---|---|
| Booking reference | 649 top only, 101 route only, 415 absent | Either location is supported. A top and route join has no precedent. |
| Page number | 158 top, 5 cargo, 159 footer, no repeats | Avoid inventing two page counters across seams. |
| Carrier receipt | 10 pairs inside the footer, no cross-band pairs | Keep intact pairs. Resample competing owners. |
| Movement or service | 5 pairs top and footer, 1 pair route and cargo, no route and footer pairs | Check actual locations, beyond total multiplicity. |
| B/L number | 50 top and footer pairs, 48 supported at both occurrences | Preserve repeated cross-band references. |
| Signature | 225 pairs within one footer, 209 supported at both occurrences | Remove the additional Mode B singleton limit. Retain the shared grammar ceiling. |

A role has support here if a V2 grant or reader agreement exists at each occurrence. This identifies structural slots. It does not show that they need different values, or even that both should be filled.

## Implementation

[compositional.py](../../src/document_ocr/synthesis/flow_v8/compositional.py) builds a training-only set of supported repeated named fields and their exact band sequences. A donor with an unresolved unrelated field can inform this set while contributing zero bands. A held-out page or an unverified repeat cannot license a join. The sampler preserves repeats contained within a single donor band subject to the shared grammar. When a named field spans two or more bands, the combination must match an observed pattern. The broad classes for other references, other route cells, other static boxes and legal paragraphs carry many unrelated contents and remain governed by the global caps.

An unsupported combination is rejected as a whole through the existing draw loop. There is no deletion of offending boxes or rewriting of names. The replacement can omit an optional field. In the archived requests 10 and 87 the original booking pairs became one and zero occurrences respectively. Those are topology replays at the winning seeds, before resampling geometry or checking the filled document. The requirement for two or more isolation groups, the vessel, port and party checks, the 60% count-stratified cargo proposal, random stream and 300-attempt default remain. The first half of the budget observes requested density. In the second half density may relax, with actual density recorded. Field checks continue to apply. An unsupported density string raises. An impossible assembly stays an explicit exhaustion.

I also indexed feasible donor choices by grid state, requested density and the number of fields already drawn, keeping original order and non-grid signature groups. This removes repeated scans of fixed donor lists. A private implementation of the same ownership checks before indexing gave exactly the same decoded objects as the indexed version on all 2,577 requests below. No new controls or quotas were introduced.

## Frozen v8.3 replay

I used the packet generator's topology wrapper, including its whole-tree acceptance rules. Each matched pair used the same controls and seed. The 17 historical Mode B draws use the earlier stationery-fix capture. Under the old sampler all 17 reproduced the recorded role multiset. The 256 paired controls repeat the prior fresh audit. The 2,048 stress requests alternate grid state and cycle all three densities. The final row repeats the 256 controls with density unset. The stress and no-density sets deliberately differ from the production request distribution.

| Panel | Unsupported named cross-band repeat events, before → after | Matched density, before → after | Changed decoded objects | Unique field multisets, before → after |
|---|---:|---:|---:|---:|
| Historical 17 | 3 → 0 | 15 → 17 | 8 | 17 → 17 |
| Fresh 256 | 28 → 0 | 246 → 255 | 112 | 239 → 240 |
| Balanced 2,048 | 192 → 0 | 1,887 → 2,035 | 927 | 1,315 → 1,351 |
| Unconstrained 256 | 20 → 0 | N/A | 106 | 242 → 237 |

These event counts measure the training-pattern rule. A document can have multiple events. The 192 events comprise 27 booking references, 60 page numbers, 75 carrier receipts and 30 movement or service joins. The check is useful for detecting invented seams. Zero means no joins outside the measured support under this rule. It cannot certify every assembled form as realistic. All panels preserved grid and style requests and passed topology validation. Canonical tree variety in the balanced set moved from 1,960 to 1,974. The cargo histogram for three through six columns changed from 537, 549, 760, 202 to 509, 512, 814, 213 because changed feasibility changes subsequent random choices.

### Why density improved and what remains

| Matched controls | Mode A unchanged | Mode B before | Mode B after |
|---|---:|---:|---:|
| Sparse of 52 | 19 | 42 | 51 |
| Medium of 134 | 124 | 134 | 134 |
| Dense of 70 | 16 | 70 | 70 |
| Total of 256 | 159 | 246 | 255 |

I used the prior Mode A outputs on these same requests. Mode A is the learned tree decoder, which has no donor-band seams and still needs its own density checks. Its 12 repeated page numbers on the 256 draws remain outside this fix. The grid stress probability is 0.48 independently of payload. In production grid eligibility also depends on payload.

I separately switched the two behavior changes off in a private ablation. Enforcing only join ownership retained 246 and 1,887 matches. Admitting the observed multi-signature footers alone gave 255 and 2,036, while still allowing booking and page-number conflicts. The combined result was 255 and 2,035. The stress improvement was entirely on sparse requests, 522 to 670 of 683. Without an explicit density control, medium outputs actually rose from 223 to 236 of 256. There is no basis to claim calibrated density without a control.

**Signature balance needs monitoring.** Of 139 available footers, 16 of 105 grid and 14 of 34 non-grid have two signature slots. Twelve donor pairs have two grants, eleven have two reader agreements and seven contain a less certain slot. The new sampler selected a pair on 6 of 17 historical, 87 of 256 fresh and 739 of 2,048 stress controls. Both slots were corroborated in 6, 72 and 633 respectively. Two donor footers accounted for 288 of those 739 stress draws. In the unstratified training population 270 of 1,564 covers have multiple structural signature roles. Requested density and the restricted bank can therefore overrepresent this legitimate pattern. These counts describe form slots. They provide no instruction to forge, duplicate or fill a signature. The sampler does not impose a new prevalence target.

## Count evidence in recompiled training data

The legacy sampler chose an exact count, then a prefix lower bound, then an observed proposal. The new [shared resolver](../../src/document_ocr/synthesis/flow_v8/grammar.py) can use a corroborated, owner-bound heading count for the sampled shape while the objective for a censored prefix continues to score the lower bound. [Table track validation](../../src/document_ocr/synthesis/flow_v8/schema.py) rejects ownerless or incompatible corroboration. A negative grid control cannot override positive evidence. An exact zero and an absence control now retain distinct origins. A proposed unsupported count cannot be clipped into a valid table by this loader.

The new band count logic gave exactly the same numbers as the old one when compared on each of the 1,564 training covers of each input version. In the recompiled data 358 cargo and 101 freight tracks carry both a lower bound and a corroborated count. Their numerals happened to agree here. A separate unit test exercises a lower bound of two with an agreed count of four.

The next table **holds the repaired sampler constant** and switches the training input from frozen v8.3 to the recompiled `b1` train split (SHA-256 starts `793ac336accc`). The fresh 256 reuse the same requests. The freight denominators count grid-positive draws only.

| Source in the bank or sampled output | Exact | Corroborated with no terminal count | Lower bound alone | Proposal alone |
|---|---:|---:|---:|---:|
| Frozen cargo bank, 40 | 3 | 0 | 8 | 29 |
| Recompiled cargo bank, 40 | 3 | 31 | 0 | 6 |
| Frozen grid footer bank, 105 | 27 | 0 | 15 | 63 |
| Recompiled grid footer bank, 105 | 27 | 72 | 0 | 6 |
| Frozen cargo, 256 sampled | 14 | 0 | 34 | 208 |
| Recompiled cargo, 256 sampled | 14 | 212 | 0 | 30 |
| Frozen gridded freight, 116 sampled | 31 | 0 | 13 | 72 |
| Recompiled gridded freight, 116 sampled | 31 | 79 | 0 | 6 |

The gain is chiefly stronger evidence for the same shape. Exactly seven of the 256 decoded objects changed and all changed only in freight count. Four moved from five to six, three from four to six. In 2,048 stress draws 65 changed, again exclusively in freight count. The 17 historical control outputs were identical between input versions. Cargo proposals alone in the 17 fell from 15 to three. Structural corroboration does not establish that the generated geometry will support those columns at usable widths.

### The donor key is still a selection constraint

The first occurrence of each isolation group and canonical band signature wins. On `b1` four of 40 retained cargo keys collapse donors with distinct counts. One group and signature combines 125 records, including terminal three- and six-column and corroborated three-, four-, five- and six-column examples. All four counts survive elsewhere. This does not imply 125 independent donors.

A private counterfactual added the count to the key. With `b1` the cargo bank grew from 40 to 47, with seven additional corroborated alternatives. Six-column draws rose from 213 to 307 out of 2,048. Matched density rose from 2,035 to 2,043. In the frozen input this same change admitted just two proposal-only examples of two columns which then accounted for 270 of 2,048 stress draws, up from zero. The count-stratified sampling mechanism assigns substantial mass to any newly available count. This diagnostic remains outside the shipped changes. Assess any new key together with the intended count prior and evidence thresholds.

## Retry visibility and verification

The updated [packet wrapper](../../src/document_ocr/synthesis/flow_v8/packets.py) can observe every inner attempt. Pre-assembly failures expose a reason and no decoded object. Assembled candidates carry the real topology and grammar result, followed by the wrapper's compartment checks. Outer samples, inner attempts and geometry retries are separate denominators.

I first traced execution lines on the pre-observer sampler using the actual `a1` seeds. Its 17 Mode B requests involved 21 cover attempts, 24 outer samples and **312** inner attempts. The longest sample took 151 attempts. Of 288 failed inner attempts, 220 could not fit any footer at the remaining requested density, 38 violated a role cap, 21 lacked a vessel and six lacked a port. One each failed vessel consistency, cross-band ownership and grammar. The observer subsequently reproduced every outer sample's final object and attempt count and the entire failure histogram. Every one of the 2,577 replay outputs stayed identical across instrumentation.

[Regression tests](../../tests/test_flow_v8_band_ownership.py) include unverified and held-out examples, exact location of a cross-band precedent, repeated slots from an intact donor, exhaustion on all attempts, one-based observer calls, grammar failures, gridded and ungridded requests and the source of each count. The 19 new cases plus existing Stage 1 and routing tests passed together, 35 in 16.44 seconds. Ruff passed on the two owned files.

The frozen CPU benchmark alternated old and new implementations in one process with six rounds per implementation, 2,048 direct sampler calls per round. Median construction took 463 ms before and 290 ms after. Median sampling took 1.653 s before and 1.288 s after, approximately 1,239 and 1,591 covers per CPU second. These direct measurements exclude packet-level rejection, model inference, OCR and training. Separate process measurements including imports and profiling peaked at 746,232 and 746,664 KiB RSS. Profile calls fell from 15.62 million to 6.24 million. CPU contention varied during the run, so the exact timings are indicative.

The assembled top subtree is already immutable, reindexed from zero and in traversal order. All 118 stored tops matched a redundant fresh clone exactly. The final sampler can reuse these directly. In eight interleaved pairs on 256 fresh requests the former limited packet trace took 180 ms median and the new full trace 166 ms. A separate six-pair experiment on the new implementation isolated tracing cost, with 177 ms unobserved against 202 ms observed. The difference between benchmark series is a reason to compare only within pairs. Tracing captured 3,605 attempts over 256 requests and compact JSON for those cover attempts occupied 641,911 bytes. Trace serialization is separate from the timed sampling loop.

## Reproduction details

The private directory `r38-ab-20261227/topo` holds the scripts and aggregate logs. Run from repository root with the training interpreter, `src` on the module path, one CPU thread and CUDA disabled. `X` is the enclosing December 27 A/B checkpoint, `T` its `topo` directory, `J0` the earlier December 27 pre-Clerk topology checkpoint, `W` the December 27 stationery-fix checkpoint and `A` the repository's `artifacts/flow_v8/dataset_r38_v8_3`. All source and training artifacts were read locally. The source values and donor addresses remain private.

1. `count.py` and `b1.py` verify the train files through the compiled loader and prepare staged cover caches. `distcor.py` reconstructs the original ownership patterns. `replay.py` compares against the pre-change snapshot in `X/base` and the private implementation before the index. `ablate.py` separately toggles the two behavior changes for diagnosis. `sig.py` checks the donor provenance behind paired signatures.
2. The 256 requests use NumPy RNG seed 745313 with full, semi-ruled and borderless probabilities 0.74, 0.22, 0.04, grid probability 0.48 and sparse, medium, dense probabilities 0.24, 0.52, 0.24. Draw seeds are 11957301 + 17 × index. Stress controls use full rule style, grid on odd indices, density cycling sparse, medium, dense and seed 17394051 + 19 × index. All indices start at zero.
3. `b1shape.py`, `grants.py` and `b1history.py` check provenance in the bank and sampled results. `b1options.py` and `options.py` compare the private count-key variant. `private_trace.py` records real execution paths on the pre-observer implementation and `posttrace.py` compares to observed attempts. `final_verify.py` checks decoded parity and runs interleaved timing comparisons. `bench.py` profiles the old or new sampler in separate processes under `/usr/bin/time -v`. The regression command is `python -m pytest -q tests/test_flow_v8_band_ownership.py tests/synthesis/test_flow_v8_stage1.py tests/test_flow_v8_routing_contract.py`.

This work addresses the composition and provenance layers before geometry. It provides no extractor F1 estimate.
