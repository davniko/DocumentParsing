# R34v2 training mix, donor lineage and reduced controls

[Decision and proposed comparison](../r38-realism-and-r34v2-baseline-2026-12-26.md) · [Private replay and scope](replay.md)

## Which mixture the winning extractor actually received

The selected SFT checkpoint is step 1,500 of `artifacts/kie-training/r34-r64-local-e12-spatial2d-flow-inpaint-ipf12000-v2`, documented in `best-adapter-export.json`. It had seen six 12,000-example epochs. The three historical training files contain 18,145 rows. Sampling materially changed their proportions. **53.33% of the 72,000 exposures were Flow variants**, compared with 35.78% of stored rows.

| Source | Stored | Distinct sampler keys within source | First six epochs, draws | Scaled to 1,488 | Scaled to 200 |
|---|---:|---:|---:|---:|---:|
| Base synthetic | 11,052 | 457 | 31,038 | 641 | 86 |
| Real | 600 | 600 | 2,562 | 53 | 7 |
| DiT from scratch | 2,957 | 2,957 | 17,479 | 361 | 49 |
| Inpaint | 2,596 | 1,307 | 15,363 | 318 | 43 |
| FlowEdit | 940 | 940 | 5,558 | 115 | 15 |
| Total | 18,145 | 5,851 distinct overall | 72,000 | 1,488 | 200 |

Each reduced column distributes the sample budget proportionally to **actual cumulative draws** through the selected checkpoint, floors each quota and awards remaining seats by largest fractional remainder, with alphabetical branch tie breaks. Rounding the fractional sampler plan instead yields one more base row and one fewer inpaint row at 1,488. The full 12-epoch cumulative calculation gives the same rounded allocation as the six-epoch calculation. Taking the stored file proportions gives 906 / 49 / 243 / 213 / 77. That would sharply reduce the contribution of the layout generator.

A synthetic-only control can remove direct real draws, then renormalize across the other four sources. In base / DiT / inpaint / FlowEdit order this gives **665 / 375 / 329 / 119** at 1,488 or **90 / 50 / 44 / 16** at 200. A Flow-only control is **677 / 595 / 216** or **91 / 80 / 29**. Both controls retain real-derived template structure. Direct real inclusion is a separate factor. If an experiment requires real training bills under a new schema it must establish compatible supervision first.

### Verification path

1. Recomputed SHA-256 and line counts for all three training files and the 60 validation rows under `data/curated/mpci-bl-r34-paddle-spatial-v1` against the run's `dataset-report.json`. All match. The input files in order are `synthetic-train.jsonl`, `real-train.jsonl` and `flow-inpaint-train.jsonl`. Other nearby files include subsequent RL and revised validation populations.
2. Applied the historical task’s canonicalization and `extract_ipf_features`. Verified exact ID order and lengths against all four cached Arrow train shards selected by the run’s cache identity. Rebuilt `build_stratified_ipf_plan` from the saved `resolved-config.json`. The complete report equals archived `ipf-sampling-plan.json` including 5,851 groups, 4,105 singletons and weight-based group effective sample size 1,851.871. The code path is `src/document_ocr/training/data.py` lines 230–234 and 729–741, `runtime.py` around 1543, and `samplers.py` lines 213–328 and 375–574.
3. Replayed `StratifiedIpfBucketedSampler.epoch_indices` for zero-based epochs 0–11, using data seed 424 and microbatch size one. Every epoch contains exactly 12,000 distinct indices. The plan uses 13 feature floors, layout exponent 0.25, 60 iterations and both repeat caps at one. Floor fitting is on expected exposure. Integer rounds can miss a nominal percentage in a particular epoch.
4. Summed actual cached input lengths at the selected indices. **Every sum matches the persisted trainer's cumulative nonpadding token count exactly**, giving independent evidence beyond agreement with the plan. There is no archived per-step membership log in this reconstruction.

| Step | Epoch | Cumulative input tokens, replay and archive |
|---:|---:|---:|
| 750 | 3 | 82,742,595 |
| 1,500 | 6 | 165,508,313 |
| 2,250 | 9 | 248,265,451 |
| 3,000 | 12 | 331,028,068 |

Through step 1,500 the model saw **18,123 distinct rows**, including all 600 real bills, all 6,493 Flow rows and 11,030 base rows. The sampler cycles within groups across epochs. A fixed 1,488-row pilot trained six times on the same rows can match the composition but cannot reproduce that turnover. Flow supplies about 59.1% of encoder tokens and 53.5% of decoder labels, while direct real rows supply 3.21% and 3.49% respectively. These are counts of tokens, with no inference about their gradient influence.

## Where the content came from

The dataset manifest records 10,900 pre-jitter core synthetic examples from the R33 realism-drift pass plus 152 rerendered zero-container additions. The base records’ candidate evidence paths point mainly to R30 migration (6,657), R28 expansion (2,468), R32 campaign (870) and R31 boundary work (750). Seven lack a candidate path. Paths identify recorded provenance, and a migration path does not necessarily reveal the first generator. All 11,052 base records and all 6,493 Flow rows carry the `paddle_coherent_affine_jitter_v2` method. The real rows carry no such jitter record.

The 457 base source keys and 600 real IDs overlap in **410** cases. Those share the sampler group. The resulting 647 groups plus 5,204 Flow keys account for all 5,851. Of 31,038 base draws, 27,637 came from a parent also represented in the real training rows. The R32 catalog indexed in the manifest covers 455 of these 457 distinct base keys and 11,046/11,052 base rows. Six rows need their other lineage resolved if reconstructing from that catalog alone. There is zero exact overlap with the original 60 validation records on document IDs, sampler keys, raw input strings, complete canonical targets or bill-number values. These tests do not rule out related families or overlap with any other later evaluation split.

### Flow has more layouts than independent content

`scripts/build_r34_flow_inpaint_dataset.py` lines 295–354 describe joining pre-jitter OCR to R34 labels by ID, lines 1092–1110 define the donor pool, and lines 1155–1179 load the V4 inpaint models and begin parent selection. The manifest reports first-page checkpoint epoch 1,159 and continuation epoch 127. The builder’s nominal 3,000 / 3,000 / 1,000 goals differ from the final populated counts. The training files and hashes settle the actual mix. First-page geometry sampling from scratch still receives donor content.

- The 6,493 Flow records have 15,548 donor slots. **Every donor record ID resolves to one of 4,317 distinct base synthetic records**. The resulting ordered parent-ID tuples match the stored `donorIds` on all 6,493 rows. They use 312 source templates, 284 of which are also real training IDs. None of those donor-record slots directly references a real row. No donor parent ID intersects the original validation source keys.
- The 3,931 unified-upper records have two distinct parent IDs, the 2,562 quadrant records three. The first donor provides the upper or left-and-route block, an extra middle donor provides banner and right-side content in the quadrant case, and the final donor provides lower content. See `src/document_ocr/synthesis/direct_layout/macro_layout/realizer.py` around lines 8–14, 1318–1555 and 1561–1957.
- I verified exact canonical section equality. **All 6,493 goods lists** and **all 5,645 populated equipment lists** match their last donor. All 6,463 populated routes and 6,455 populated transport sections match the first donor. The B/L reference matches the penultimate donor on every record, including four absent values.
- The 6,493 distinct Flow input strings have 6,430 distinct full targets, 2,502 distinct goods lists, and 2,432 distinct populated B/L references. The most-used base record fills 48 donor slots and the top ten fill 424. There are 18,145 distinct input strings across all three files, with 18,082 distinct targets and 11,615 distinct populated B/L references. These counts measure component reuse. The number of independent underlying shipments remains unknown.
- The 2,596 inpaint rows contain **1,289 two-fill groups and 18 singleton remnants**. All pairs are disjoint by donor record. In 357 pairs the sets of donor parent keys intersect. Preserve this distinction when defining independent splits or novelty. The 1,488 projection permits 158 two-fill groups and two singles for 318 inpaint rows. At 200, 21 pairs plus one single supply 43 rows. These are rounded reconstruction options. A layout pair is two training inputs.

## Historical feature floor inputs

Taken directly from the resolved configuration. These are simultaneous lower targets on the expected sampler plan. One bill can count for many features. Recheck all feature extractors against R35, particularly structured seals and the extended equipment vocabulary, before measuring equivalent exposure. The realized draw counts are the better target for a reduced, fixed cohort.

| Feature key | Requested floor |
|---|---:|
| `containers:0` | 7% |
| `containers:5+` | 10% |
| `ctrType:OPEN_TOP` | 1.2% |
| `dangerousGoods` | 9% |
| `dg_flashPoint` | 2% |
| `dg_subsidiary` | 0.9% |
| `masterBillOfLadingNumber` | 1.8% |
| `party:forwardingAgent` | 11% |
| `route:transshipmentPort` | 4.5% |
| `thermal_reefer` | 10% |
| `unit:pound` | 1% |
| `unsealed_container` | 2% |
| `vesselImoNumber` | 9% |

## Other margins to preserve or report

| Marginal target | Six-epoch draw counts | 1,488 | 200 |
|---|---|---|---|
| Pages 1 / 2 / 3 / 4 / 5 | 23,720 / 33,306 / 13,890 / 1,067 / 17 | 490 / 688 / 287 / 22 / 1 | 66 / 92 / 39 / 3 / 0 |
| Equipment 0 / 1 / 2–4 / 5–9 / 10+ | 6,471 / 41,179 / 15,750 / 7,677 / 923 | 134 / 851 / 325 / 159 / 19 | 18 / 114 / 44 / 21 / 3 |
| Unified / quadrant, Flow rows only | 23,264 / 15,136 | 481 / 313 | 65 / 42 |

These are independently rounded marginal counts. A selection algorithm should enforce total size, branch and eligibility, then minimize divergence jointly across page count, equipment count, topology and feature exposures using eligible groups. Separate branch-by-bucket roundings in the log can differ by one from whole-panel margins. Track the deltas after rejection and replacements. Excluding an entire family may remove support for a rare class.

At 1,488 the historical rates imply about 140 dangerous-goods cases, 150 thermal reefers, 164 forwarding agents, 137 vessel IMO numbers, 67 transshipment ports, 38 master B/L references, 30 pound-unit cases, 30 unsealed, 26 open-top, 43 flash point and 20 subsidiary-hazard cases. These overlap within shipments. For 200 records, a nominal three cases with ten or more containers is too little to treat that slice as a stable ranking. A separate challenge set can evaluate rare cases without moving the reference distribution.

The Flow continuation mix through step 1,500 records 8,026 legal, 7,429 party/cargo continuation, 5,247 tabular container cargo, 5,014 goods-description continuation, 3,756 mixed continuation, 581 freight schedule, 291 sparse overflow and 263 container-list entries. These are page entries within packets. Keep each packet intact.

## Reproduction files

Run `build.py` from the project root using the local training environment with `src` on the Python path. It imports `replay.py` beside it. The output log is `audit.log`. `epochs.npy` holds the 12 × 12,000 zero-based training indices in verified Arrow order. The probes perform local read-only analysis on historical data and write only the aggregate logs and index array in the audit directory. No candidate training panel was materialized.
