# Stage C · Public geometry transfer set

## What the public arm can teach

We want a generator that divides a given parent among its children with plausible relative widths and heights. A fillable PDF widget identifies a writable rectangle. It offers information about distribution of space. The publisher does not identify a printed compartment wall, a caption owner or a shipping role. Consequently this experiment uses anonymous geometry alone. The transfer question is whether it improves supervision on the actual marine forms after the same finetuning procedure. An accurate reconstruction of public widgets, even across thousands of independent PDFs, cannot answer that question.

The [CommonForms paper](https://arxiv.org/abs/2509.16506), [pinned card](https://huggingface.co/datasets/jbarrow/CommonForms/blob/113eb31af48b24fadb7cfc38a4b87c82eaebadba/README.md) and [upstream annotation exporter](https://github.com/jbarrow/commonforms/blob/main/dataset/generate_coco.py#L14-L50) explain the scope. I inspected the publisher metadata and actual Parquet columns. The card declares Apache-2.0 for the dataset. This records the tag and does not resolve rights in the original PDFs. The construction uses only the 322 configured train shards at revision `113eb31af48b24fadb7cfc38a4b87c82eaebadba`. It excludes valid, test and the unconfigured val shards. No marine data, local filename or request example was submitted. There are no downloaded PDF files. Only file names, dimensions and objects enter the stored source rows. The reader requests the final 64 KiB for Parquet metadata and selected column ranges. The tail request can include bytes before the footer. The sparse reader keeps just the footer from that request. It never decodes, stores or trains on the image column.

### From writable rectangles to anonymous trees

1. Reproduce the [earlier pilot's population definition](../r38-ab-20261227/curriculum.md) of 4–100 widgets. Check the annotation array lengths, positive page dimensions, crowd markers, finite positive pixel box sizes, area agreement and containment. Map each x, y, width, height tuple to normalized corners. Keep the unmodified raw annotations for verification.
2. Run the existing marine [guillotine compiler](../../src/document_ocr/synthesis/flow_v8/compiler.py) with the pilot trim parameter of .015, on the envelope of observed widgets. This parameter controls which overlapping edges the solver attempts to split. It is not a guarantee of final displacement. Reject collapsed widgets. Resolve with the cascade tolerances .012, .009, .006, .003 and .014 minimum spacer. Use the first resolvable tree. Canonicalize through the [tree codec](../../src/document_ocr/synthesis/flow_v8/tree_codec.py), checking the existing eight-level, 24-child, 128-node and 224-token ceilings. Enforce one leaf per original field. Every occupied leaf is anonymous regardless of the widget class.
3. Require page-mean corresponding-field intersection over union of at least .90, as in the pilot. Also require at least .50 on **every** corresponding widget to keep a single badly collapsed field from hiding in a high page mean. These are exploratory conversion tolerances. I checked the actual saved geometry too. Rounding relative shares to the repository's eight decimals moved 37 pages below one of these cutoffs among the first 81 interleaved shards. Repeat the checks on the deserialized geometry before publishing the eligible population.
4. Identify near-duplicates across the entire qualifying public pool and the 3,214 training and 175 validation pages of Stage B. Compare both source rectangles within their enclosing envelope and fitted leaves within the unit frame. At a fixed field count, connect two pages if all rectangles have a one-to-one pairing whose largest coordinate discrepancy is at most .003 in either representation. This adopts the local compiler's strict displacement scale inside the normalized frame. Sorted side-coordinate marginals and a [radius query](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.query_pairs.html) prune impossible pairs. A complete assignment on the feasible edges checks the surviving pairs. Exclude every connected component that touches either marine partition. The validation data only remove possible duplicates. No maritime validation targets, names or outcomes become auxiliary labels.
5. The publisher constructs filenames from the source PDF stem and page index. The pinned release uses a numeric stem followed by a hyphen, numeric page index and .jpeg. Treat the stem as a source ID. Choose at most one page per PDF and at most one per geometric component using [maximum-cardinality bipartite matching](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csgraph.maximum_bipartite_matching.html). Filename digest ordering breaks ties reproducibly in this environment. This avoids greedily accepting a repeated layout when a second page from that PDF could have added another family. It also removes some useful variation. Larger document revisions with changed field counts, identity aliases and visually related stationery can escape this operational test. A count of geometric components should not be read as a count of unrelated issuers.

### Reproduction

Run from the repository root with its training dependencies and `src` on the Python path. The full run used Python 3.12.13, NumPy 2.5.2, SciPy 1.18.1 and PyArrow 25.0.0. SciPy versions may select different representatives among tied maximum matchings. Preserve the final tree digest with every result.

```bash
export PUBLIC="$HOME/.local/share/documentparsing/checkpoints/r38-stage-c/public"
export PYTHONPATH="$PWD:$PWD/src:$PWD/scripts"
python scripts/flow_v8_public_geometry.py "$PUBLIC" --workers 4 \
  --dataset artifacts/flow_v8/dataset_r38_stage_b
python -m pytest -q tests/synthesis/test_flow_v8_public_geometry.py
```

[Preparation](../../scripts/flow_v8_public_geometry.py) verifies the HTTP ranges, URL revision, total split size and cached digests. A missing shard is an error. Reuse an existing cache only when it matches the per-shard manifest. `raw` records widget observations. `candidates` holds preselection trees and their dispositions per shard. `sources.json` lists source URLs, returned sizes and raw hashes. `trees.jsonl` is the published auxiliary stream. `manifest.json` records both local input digests, the public stream digest, quality counts and summary statistics. For this acquisition the same reader and per-shard compiler functions ran concurrently as each shard arrived. The single command above runs them in sequence. [The training path](../../scripts/flow_v8_curriculum.py) reads only the stored tree, neutralizes business inputs, and uses the tree's child allocations for the geometry loss.

[Tests](../../tests/synthesis/test_flow_v8_public_geometry.py) cover partial responses, image-column omission, a complete mocked Parquet read, digest failures, malformed annotations, solver equivalence, widget class invariance, the worst-field gate, transitive grouping, one-to-one assignment, matching under conflicting choices and exclusion against a local validation tree.

Profiling the earlier projection on shard 5 put 0.507 of 3.093 instrumented CPU seconds in sequential overlap removal. The new implementation first checks whether the rectangles are already disjoint, an exact fixed point of that solver. For 1,019 count-eligible inputs among the 5,416 rows of shards 0, 4, 8 and 12, the overlap pass fell from 0.658 s to 0.269 s. Total projection including output hashing fell from 4.481 s to 3.230 s. Peak process RSS went from 639,952 to 640,388 KiB. Both the resolved arrays and the serialized projection stream were bit-identical across the two runs. These are single-process measurements under a concurrent training workload. They compare the same computation with and without the disjointness check.

## Results of the full acquisition

[Recorded data manifest](public.json) for the frozen tree stream `8badef555284f01997b54263e08a324c6cc06a96713a931afd867151f62b15c6`. The 435,698 distinct training pages came from 51,575 source stems. Of those, 51,215 had at least one widget somewhere in the document. The successful partial responses contained 87,815,815 bytes, excluding HTTP headers. The archive's total download size would be over 153 GB including the other splits.

| Disjoint page disposition | Pages |
|---|---:|
| No annotated widgets | 292,053 |
| Outside the prespecified widget count | 39,979 |
| Collapsed in overlap handling | 2,580 |
| No valid recursive decomposition | 1,420 |
| Beyond the representation limits | 25,661 |
| Mean overlap under .90 | 35,929 |
| One or more fields below .50 despite sufficient mean | 776 |
| Failed the repeat check on serialized shares | 128 |
| Eligible for matching | 37,172 |

Of the 128 serialization losses, two fell short on the mean and 126 on the individual-field requirement. The 37,172 candidates represented 21,180 source IDs and 31,432 geometry components, with 13 pages touching local geometry components. The final matching retained **19,434 pages from 19,434 source IDs and 19,434 distinct geometry components**, spanning 307 shards. They contain 16,823 anonymous tree structures, 170,415 split groups and 774,648 child allocations across 303,319 widgets and 320,348 spacers. Children of one split have dependent targets.

The median page mean IoU was .9531. The median worst widget IoU per page was .8889, and 2,273 pages had at least one widget below .70. The median maximum normalized edge displacement per page was .00476 with a maximum of .01399. These figures compare fitted allocations to widget boxes. They cannot certify the location of printed rules.

| Median by page | Public | Stage B train fronts | Stage B validation fronts |
|---|---:|---:|---:|
| Fields | 12 | 29 | 31 |
| Spacers | 14 | 6 | 10.5 |
| Vertical partition groups | 1 | 6 | 7 |
| Horizontal partition groups | 7 | 11 | 13 |
| Maximum depth | 2 | 4 | 4 |
| Maximum sibling count | 13 | 11 | 12 |

Of the 19,434 pages, 15,736 have up to 22 fields. A generic pretraining corpus still has very different nesting and spacing. Anonymous preorder bodies matched **no complete marine front** in either split. Eight distinct signatures shared with the training split occur only on secondary sheets. Two shared with validation occur only on four-field legal sheets. To audit those matches I compared all possible pairs of pages sharing an anonymous body across domains. The least maximum absolute coordinate discrepancy obtainable under complete one-to-one assignment of their unit-frame rectangles was .06039 for train and .47352 for validation. A common tiny tree can accommodate very different allocations.

### What the training comparison actually sees

The loader verified the stream hash, packed the full set in 17.32 s on CPU, and zeroed all business role, table, form and page controls. Three independent forward checks at full width produced finite geometry losses. The stored tree stream and the training budget are separate quantities. I replayed the public index generator with 200 batches of 64, NumPy default_rng and each seed plus 666. Each schedule sees 12,800 unique sources sampled without replacement. Their union covers 18,676 source IDs. Both public schedules reuse the same public permutation for a given seed.

| Seed | Distinct anonymous trees | Shards | Fields | Split groups | Child targets |
|---|---:|---:|---:|---:|---:|
| 41 | 11,282 | 306 | 199,810 | 112,425 | 510,916 |
| 42 | 11,302 | 307 | 199,790 | 112,480 | 511,002 |
| 43 | 11,321 | 307 | 199,466 | 112,041 | 509,135 |

Acquisition took 546.47 s with four I/O threads. The overlapping three-worker compilation took 452.35 s including the wait for shards, consuming 329.51 user CPU seconds. Final verification, matching and export took 41.36 s. Peak RSS reported by the process timer was 173,264 KiB for acquisition, 745,176 KiB for compilation and 1,254,844 KiB for selection. These process peaks do not sum simultaneous memory use across workers. I reran the shipped preparation command in an independent output directory with the raw cache and three workers. The replay took 206.46 s and peaked at 1,251,336 KiB. Both the entire tree stream and the manifest were byte-identical to the concurrent build. All nine targeted tests passed.

## Which parts of the structure transfer set resemble the desired target?

The absence of a common full front need not imply absence of useful local examples. I measured support at each internal split of each of the 94 Stage B validation fronts. At that split replace every occupied leaf with the same symbol. Retain the split axes, child order, nested branches and spacers, dropping labels and ratios. Match this entire anonymous subtree exactly against a dictionary built from the full public pool, and another built from the 1,564 training fronts. Count occupied leaves below the split, including disputed identities and excluding spacers. Public has 20,438 distinct subtree keys, local training fronts have 3,232.

| Occupied fields below a split | Validation splits | Public match | Marine train match | Both | Error of public mean | Error of marine mean |
|---|---:|---:|---:|---:|---:|---:|
| One field plus spacing | 517 | 517 | 517 | 517 | .2530 | .2214 |
| Two or three | 915 | 824 | 882 | 818 | .1480 | .1327 |
| Four to eight | 380 | 83 | 262 | 80 | .1133 | .1020 |
| Nine or more | 115 | 0 | 7 | 0 | Unavailable | Unavailable |
| All | 1,927 | 1,424 | 1,668 | 1,415 | .1844 | .1634 |

For the 1,415 validation split occurrences with a key in both dictionaries, normalize the sibling shares to sum to one on each source split. Compute the unweighted mean ordered share vector per dictionary key, taking every occurrence from that source. The error on a validation split is half the sum of absolute differences between its shares and those of the source mean. Each reported result is a mean over matched validation split occurrences. This control uses no learned model, and each split can occur multiple times within a page or a family. The 1,927 observations are dependent. The public dictionary also contains only 1,282 of 5,981 four-to-eight-field split occurrences and zero of 1,852 larger occurrences on marine training fronts.

The direct public support is concentrated in **small groups and spacing**. Even on the shared groups a lookup using marine examples has lower error than the public lookup in all three measured ranges. Fine tuning on local allocations is justified. Very low coverage by *either* dictionary for large groups shows why exact matching cannot be a generation method for the overall structure. A model can still learn transferable reusable relationships without ever observing the full subtree. This comparison does not measure learned transfer. Use the matched model results for that decision.
