# Can the other bills teach us where this cover's missing fields go?

[Return to the layout experiments](../r38-flow-v7-supervision-and-layout-experiments-2026-12-24.md) · [Original audit](../r38-flow-v7-post-training-second-audit-2026-12-24.md)

## Verdict

Yes, for proposals on recurrent forms. The largest isolation group contains many physically distinguishable layouts. It is unsafe to copy its average or use isolation identity as a form ID. Even a high precision conditional reconstruction experiment leaves most cells untested. No new training labels, absences, complete pages or KIE gains are established here.

## Data and method

This is train-only leave-one-cover-out diagnosis within the actual Run 6 training pool. The pinned V2 loader and split are reproduced and asserted, including the validation-group digest and 2,395 training rows. Only the 1,553 logical first sheets in train enter the diagnostic. The loader reconstructs the original split before restriction. No validation or protected examples are donors or queries. Native records, frames and PDF vector pages join on original source and physical page with matching raster hashes. Source OCR bytes are checked. No model fits, API calls or production changes.

Two independent ways to look up similar pages use raw observations. Neither needs any issued target on the query.

* Exact rule signature means equality of the set of horizontal or vertical PDF line spans and midline positions normalized by source width and height, rounded to .001. Require span ≥.08 of that axis, perpendicular drift ≤1 pixel, ≥8 unique rules including ≥2 each axis. These are geometric fingerprints, not verified visible walls. Rounding can fragment one form. Equal fingerprints can hide different captions and omissions. Scans may have no vector evidence.
* OCR anchors use native full lines normalized to uppercase alphanumerics. Require alphabetic-only strings of ≥6 characters unique on that sheet, present in ≥3 train split groups. Match deskewed normalized left and vertical center within .015 on both coordinates. Require ≥8 matched lines spanning at least two page-height quartiles on both sheets. Rank by match count. No assumed caption dictionary or query role. Some repeated values can still serve as anchors.

All query and donor pairs require different source, split group and raster. Reject Jaccard ≥.70 on sets of normalized full OCR lines ≥6 characters. Strict additionally blocks any shared contiguous decimal run of ≥7 digits after normalization, even a common phone. These are conservative screens, not proof of unrelated shipments. The rare alternative blocks only runs present in <10 split groups. Raw retains the Jaccard and identity screens. The band ablations retain global duplicate rejection only, never using data inside the band for positive matching or registration.

Take up to seven donors greedily, requiring all pairwise links among them as well. Pure vector ranks uniformly among exact signatures, excluding OCR rank. Same-group control randomly orders mutually eligible pages in the same isolation group without matching anchors or rules. Seed 20261224. For each predetermined role independently, require ≥3 donors with a unique, fully positioned issued occurrence. Reject when the spread of any edge exceeds .02. Predict the coordinate median. Registration uses axis-specific median pair slopes of matched OCR anchors with donor separation ≥.20, requiring ≥3 pairs per axis, and median residual offset. Reject insufficient registration or transformed coordinates outside the frame. Never clip. All thresholds are exploratory sensitivity choices, not acceptance policy.

## Recurrence and its concentration

|Population|Covers|Eligible rule fingerprints|Distinct patterns|Repeated patterns|Covers in repeated patterns|Patterns with ≥3 covers|
|---|---:|---:|---:|---:|---:|---:|
|All|1,553|777|200|60|637|39|
|Largest isolation group|920|468|69|21|420|15|

The largest repeated patterns inside the giant group have 120, 57, 50, 44, 38 and 20 covers. Counts above precede duplicate rejection. Exact vector matching after strict exclusions leaves 425 covers with a neighbor and 391 with neighbors from at least three other split groups, or 306 and 297 inside the giant. Strict OCR matching leaves 984 covers with a neighbor, 846 with neighbors in ≥3 other split groups. Within the giant these are 708 and 682. The strict OCR graph has 49 non-singleton connected components overall and 11 inside that group, yet greedy disjoint all-pairs cliques of size ≥3 number 58 and 39 respectively. Transitive chaining and duplicate filters both affect these estimates. None is a census of distinct forms. Preserve the split boundary. Use finer recurrence inside train to study support and sampling.

## Blind prediction of known cells

Hide all query labels for retrieval and prediction, including which roles exist. Reveal them only for scoring. Focus uses shipper, consignee, notify, delivery agent, bill number, loading and discharge ports, delivery place, cargo header and canvas, freight charges and signature. Wide uses 42 roles excluding the three generic other boxes, sidebar, legal prose and three legal columns. Score only where the query actually has one active occurrence with all four edges. A pass requires IoU ≥.80 AND maximum normalized edge discrepancy ≤.01. This permits small placement errors. It cannot certify exact walls.

|Method|Known singleton boxes|Predicted among known|Pass|Mean predicted IoU|Scored isolation groups|
|---|---:|---:|---:|---:|---:|
|Same isolation control|9,752|163|83|.694|4|
|Strict OCR|9,752|2,693|2,222|.907|16|
|Strict OCR with registration|9,752|2,974|2,835|.949|19|
|Registration excluding links with identical usable PDF signatures|9,752|2,479|2,356|.952|17|
|Strict pure vector|9,752|1,836|1,826|.990|3|
|Rare numeric exclusion and OCR registration|9,752|5,290|4,950|.958|30|
|Strict OCR registered wide|22,540|7,138|6,666|.940|21|
|Strict pure vector wide|22,540|4,279|4,209|.985|3|

The coverage and precision denominators matter. Wide strict OCR gives 6,666 passes on 22,540 known positions. Of these 6,450/6,843 predictions inside the giant pass versus 216/295 outside, with 27 of the latter below .5 IoU. Only 3,194/7,138 are within .001 on every edge. Pure vector wide has 3,200/4,279 within .001. Registered OCR offers ≥20 role proposals on 178 covers and pure vector on 113, regardless of correctness or completeness. Focus OCR cargo header passes 95/95 predicted on a single isolation group, canvas 49/52 on two, delivery agent 7/7 on one. Most roles have thin evidence outside recurring designs.

For a separate semantic test, match predicted roles against all fully positioned non-sidebar query boxes by reciprocal unique IoU ≥.80 before consulting their roles. Among typed matches, registered OCR wide agrees 6,766/6,766 and pure vector wide 4,233/4,236. These are selected high-overlap matches only. There are also 165 and 88 untyped matches respectively, none duplicating the proposed role elsewhere among issued labels. The methods overlap and their gains cannot be summed.

## Removing the region being inferred

Remove every OCR box intersecting the indicated horizontal band in either page for both retrieval and registration. For PDF use only pages without deskew and recompute signatures from rules fully outside with .003 extra guard. Score only full known boxes entirely inside the band. Cells show passes / predictions.

|Band and target roles|Eligible|Registered OCR|Pure rule signature|
|---|---:|---:|---:|
|0–.46 parties except delivery agent, bill number|4,680|983/1,051|967/974|
|.15–.64 ports and delivery place|3,069|959/1,017|660/660|
|.25–.91 cargo header and canvas|875|105/106|No predictions|
|.54–1 freight and signature|829|67/72|46/48|

This shows support from elsewhere on the form, including cases with no visible target anchors in the match. The cargo OCR successes cover a single isolation group. Global identity and duplicate exclusions can still lower coverage. Groups and forms recur across queries, so treating each prediction as an independent trial would overstate confidence.

## What could actually be recovered?

Among 1,457 known-role wide singletons with incomplete edges, registered strict OCR predicts 421. Of these 341 avoid detected conflicts, including 334 inside the giant. Pure vector predicts 287, of which 272 avoid conflicts, all inside the giant. Conflict checks screen existing edges and one-sided bounds at .01 tolerance and overlaps above .005 of smaller area with other known typed non-sidebar boxes or simultaneous proposals. They cannot rule out interference with withheld, untyped or unobserved cells. Focus OCR offers only 108 after these checks among 692 partial targets. Missing cells may be systematically harder than known targets.

An additional 1,879 wide OCR predictions have no issued occurrence of that role, including ten covering more than half the smaller area of another known typed box. Pure vector gives 934 and five. Unknown is neither wrong nor absent. Use candidate locations to inspect actual query pixels, delimiters, caption ownership, cell multiplicity and neighbors. Preserve abstention on disagreements. Do not copy donor text, infer EMPTY or assume a complete inventory. Real downstream utility needs an independently reviewed recovery sample and held-out comparisons.

## Reproduction

Run from the repository root with the two audit scripts in the same private folder. Outputs contain aggregates only. The timed CPU run took 38.93 seconds and 1,248,316 KiB peak RSS.

```bash
umask 077
export PYTHONPATH=$PWD:$PWD/src PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=''
D=/tmp/r38deep/families
/usr/bin/time -v "$HOME/.local/share/venvs/documentparsing-train/bin/python" "$D/families.py" > "$D/stats.log" 2>&1
```

See links.json for support, masked.json for per-role, subgroup and ablation counts, families.py for identity, split and retrieval, and evaluate.py for blind prediction and scoring. The repository interfaces used are src/document_ocr/synthesis/flow_v7/dataset.py lines 402–499 for loading and splitting, lines 544–545 for bounds, and scripts/r38_supervision/vectors.py lines 198–229 for vector observation access. No source text, examples or private document identifiers are exported.
