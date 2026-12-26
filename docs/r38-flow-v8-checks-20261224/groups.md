# R38 visual clusters, split integrity and actual exposure

[Back to the independent V8 review](../r38-flow-v8-independent-cross-check-2026-12-24.md) · 24 December 2026 · Local methods and aggregate results

The first-principles memo correctly identifies a substantial shift in training exposure. The evidence supports varied geometry inside a conservative isolation component. The reported counts measure greedy partitions of coarse proposal edge grids. They do not establish how many real carrier templates exist or how much sampling caused the model difference.

## Reproduction and population

Run `bash /tmp/cross_v8a/groups/run.sh` from the project root on this host. The CPU-only script pins the four external Python inputs, runs the read-only compiler prefix in memory, checks its complete parsed output against the archived 1,449 trees, checks the V7 split against the run summary and verifies every V8 sampling probability against the original weight function. It exports aggregates only. See `aggregate.json` and `results.log`. Main evidence is local and retrospective. No training or API calls.

* The 1,638 sources in the largest isolation component form 1,437 shipment components (largest 63). Adding historical edges and family proxy links to shipments leaves 595 components. Face and heading candidate links alone make 18 (largest 1,297). Shipments plus those visual links connect all 1,638. Thus image and heading proxies play a demonstrable role in the transitive merge. See `scripts/r38_supervision/splits.py` lines 44–90, 147–163 and `splits_faces.py` lines 125–209.
* Both external cover probes join proposal logical `page_index` to physical index `page_index` (`probe_first_principles_landscape.py` lines 474–491, 536–545 and `probe_proposals_fidelity_and_trees.py` lines 301–343). Of 1,816 nonempty joins among 1,924 permitted covers, ten disagree with both the physical index and bound proposal digest, seven pull a non-face, one wrong match survives into train. In a separate in-memory run changing only that lookup to `source_page_index`, 1,920 proposals match, all with the expected digest and face role. Exactly 1,550 trees survive the same filters, 1,472 train and 78 validation, versus 1,371 and 78 originally. A successful decomposition is not label approval.
* Original saved train and validation have 261 and 40 isolation groups, 1,323 and 76 shipment groups, 1,371 and 78 distinct sources. All three identifier intersections are empty. Only 69 of these 78 validation addresses are among the 90 actual Run 6 validation covers. Nine additional addresses are in held-out groups and 21 Run 6 covers are absent. This is a different panel. Validation selection in `src/document_ocr/synthesis/flow_v7/dataset.py` lines 429–499 uses development groups, a size cutoff and dense-cover stratification. The V8 probe copies held-out group membership at compiler lines 280–288 and 479–505. This split has been reused for development.
* Of the 78 validation covers, 52 have a training neighbor with grid cosine ≥.90, 15 ≥.95, four ≥.99 and two ≥.99999. The four pairs at ≥.99999 all have different role multisets and different box multisets. Coarse similarity does not establish duplicate bills or exact form identity.

## What was counted

At 16 × 16 each compartment perimeter switches cells on regardless of a visible border. Neither orientation of the edges nor box multiplicity nor roles enter the flattened binary grid. Each sheet joins the most similar existing first representative above the cutoff, or starts a new cluster. Representatives never update. See landscape lines 327–362 and 595–636, compiler lines 43–73, 354–435 and 508–523, and `probe_factorized_guillotine_v8.py` lines 133–160.

|Population in original order|Covers|Clusters at .90|Largest|Singletons|
|---|---:|---:|---:|---:|
|Raw before tree filters, ≥8 non-sidebar boxes|1,814|369|113|186|
|Raw development alone|480|236|16|149|
|Raw known-form alone|1,334|193|147|88|
|Raw giant alone|1,016|105|176|50|
|Merged with certified overrides, giant alone, ≥10 boxes|1,016|106|176|51|
|Actual rounded training trees|1,371|255|170|122|
|Training giant alone|845|87|170|41|

The first landscape output's giant count is zero because line 598 compares a short prefix to full IDs. Recomputed with the full key, the giant touches 125 raw joint clusters, 67 shared with other groups. Its 845 actual train covers touch 100 joint clusters, 53 shared. Independent greedy runs are non-additive. The largest raw cluster's 6.2% and the giant's 59.24% use different populations and units. After correcting the join, raw gives 368 on 1,920 (largest 126), merged giant 103 on 1,038 (largest 194), and training 255 on 1,472 (largest 188).

* At .85 / .90 / .95 the original raw totals are 168 / 369 / 696. Merged giant gives 51 / 106 / 205. Actual training gives 121 / 255 / 485. Even at .90, 2,520 of 31,375 within-cluster training pairs fall below .90, minimum .802. Only the representative is constrained.
* Forty train-order permutations seeded 20261224 give 252–270 clusters and largest sizes 101–209. Median adjusted Rand agreement with the original partition is .650. Median total variation between per-cover sampling distributions is .146. The giant's aggregate probability ranges from 32.86% to 36.21%. Counts can look stable while individual training weights move substantially. For the raw pool the largest cluster ranges from 95 to 220.
* Independent check on 1,201 correctly bound common training covers. Of 614 with at least eight long PDF rule segments including two on each axis, 17/52 repeated rule signatures split across clusters, and 35/48 repeated clusters contain multiple signatures. Only 7,625 of 20,142 co-cluster pairs in that subset share their exact signature, among 9,293 equal-signature pairs overall. Signature uses sets of normalized endpoints and midlines rounded to .001 with perpendicular drift ≤1 pixel and span ≥8% of its axis. It is an independent proxy, sensitive to drawing differences and blind to caption differences. It supplies neither ground truth nor error rates.

## What the trainers actually drew

Run 6 uses page-level inverse group-size power .75 and replacement draws. A giant page gets .003975 times the probability of a singleton page and .028266 times uniform page probability. Expected giant share is 1.874% of all draws and 1.368% of covers. Replaying seed 7006 through epoch 40 covers 621/920 giant covers. Through best-sampled epoch 300 it covers all 920 with median eight visits, range 1–21, and 7,934/571,600 cover draws. Through epoch 340 it covers all 920 with 9,000/647,658. See `dataset.py` lines 502–525, `trainer.py` lines 331–349, 355–393, the Exp 6 YAML and archived Run 6 summary. Selection counts alone cannot determine gradient effects.

V8 computes cluster size power .70 on training records alone. Expected giant share is 35.598%, or 36.699% after correcting the key. On the exact original V8 train pool the alternative isolation exponents .75 and .70 yield 1.848% and 2.510%, respectively. Uniform gives 61.634%. The 761 correctly matched giant covers shared by both training sets alone account for 1.132% of expected Run 6 cover draws and 30.221% in V8.

|Replayed sampler|Giant draws / all|Distinct giant covers|Median giant visits|
|---|---:|---:|---:|
|V8a topology through selected step 1,600|18,015 / 51,200|842|10|
|V8a flow|22,556 / 64,000|842|12|
|V8b topology|20,526 / 57,600|842|11|
|V8b flow|27,090 / 76,800|845|14|

All four samplers reach all 255 observed training clusters. See `probe_factorized_guillotine_v8.py` lines 584–603, 1362–1365, 1426, 1458–1508 and its archived best step, and `probe_v8_subtree_and_spine.py` lines 592–610, 1133–1164 and 1188–1204. The rematching stage affects other attributes but does not change boxes or training order. Sampling and training populations changed together with architecture, targets, controls and selection. A causal comparison would need identical training records, model, updates and evaluation queries with only the sampler varied. Preserve isolation membership for split safety.

Two consecutive CPU runs produced identical aggregate JSON. The final replay took 47.04 seconds and 1,115,496 KiB peak RSS. The index face designation F and logical slot zero define this population. The reader’s page-role prediction can differ, so this is not a recount of the separate multi-page overlay benchmark.
