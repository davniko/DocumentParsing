# Stage C0 · What holds up when a family is removed?

The [curriculum](../r38-ab-20261227/curriculum.md) asks for a challenge inside training that excludes the tested family from everything fitted. I ran that comparison for the **empirical priors** on the [corrected Stage C view](data.md). The current 94 validation fronts give an optimistic impression of how comprehensively those priors cover the available form families. The strongest evidence is a change from perfect table-order agreement in the supported validation subset to observable misses and missing orders in several rotations. The same issue is visible in the heading-style neighbors. This is a CPU study of evidence available to the system. Neither neural model was retrained. The results cannot measure the resulting form quality, transfer to production or extractor F1.

## Which families can be held out?

I authenticated both Stage C splits, joined every row to the extraction register and checked all source, shipment and known historical family links. Counts below are for fronts unless stated otherwise. The 3,361 retained pages use 1,723 physical PDF hashes and 3,361 different raster digests. The 379 non-null historical group IDs, physical PDFs, rasters and shipment groups each map to exactly one isolation component across both splits. The component includes the historical links and source matching described in [splits.py](../../scripts/r38_supervision/splits.py). These are useful exclusions. Some historical group IDs represent singleton placeholders, while others are absent. They cannot establish that two layouts or two issuers are independent.

| Observation | Training | Current development validation |
|---|---:|---:|
| Fronts and isolation components with fronts | 1,564 in 296 | 94 in 54 |
| Development / boundary review | 398 / 1,166 | 94 / 0 |
| Historical train / expansion source category | 1,142 / 422 | 88 / 6 |
| Full ruled / semi ruled / borderless prompt | 1,316 / 248 / 0 | 47 / 45 / 2 |
| Same series using only V2 grants | 768 / 27 / 0 | 23 / 16 / 0 |
| Fronts containing a centered caption target | 145 | 4 |
| Centered caption targets | 590 in 18 components | 5 in 3 |
| Recognizable six-column cargo order with corroborated count | 176 in 5 components | 0 |
| Sparse cover with freight grid | 7 | 0 |
| Extractable normalized brand mark | 1,298 with 249 distinct marks | 82 with 44 distinct marks |

The **largest training component has 902 fronts**, 61 different detected marks, 540 of 590 center labels and 172 of 176 recognizable six-column cargo orders. It mixes issuers and is indivisible under the source exclusions. Calling it one issuer would be misleading. Splitting it by page to achieve balanced folds would silently relax the protection under test.

Three levels of exclusion are meaningful.

1. **Source and similar cover layouts.** Keep every isolation component intact, including later pages. Strengthen it with a screen for a similar cover in another component. I matched rectangles by maximum one-to-one assignment of page-normalized IoU, divided the sum by the larger field count and counted unmatched cells as zero. The procedure ignores roles, as in the [earlier study](../r38-preclerk-20261227/split.md). I joined components transitively for cover scores of at least .80 as a sensitivity check. This leaves 293 blocks. The highest cross-component training match was .817 and the strongest train-to-validation one .762. Different segmentation or page margins can hide a shared template. This is a screen for observed near-neighbors, with no deduction of a threshold for legal or visual template identity.
2. **Also remove repeated artwork.** Normalize the first eligible static logo to uppercase A–Z letters, keep 3–64 letters and exclude the generic bill, copy, original, nonnegotiable, multimodal, sea waybill and waybill titles used by the earlier study. Join complete components whenever a nonempty mark matches. Never equate missing marks. This reduces 293 blocks to 205. A held front with a visible mark has no exact match left in the fit. Keep missing-mark results separate. OCR variants, aliases and stylized logos remain possible.
3. **Declared operators.** I separately searched native complete lines on these same fronts for exact carrier declarations and signed-for-carrier names under the existing [principal crosswalk](../../scripts/r38_refine/principal.py). This uses its exact declaration rules, without promoting any carrier-tier grants, or treating absence as evidence. Only two operators were recognized, on 310 and 175 training fronts. Of those, 307 and 173 respectively were in the 902-front component. Neither was observed by this screen on the 94 validation fronts. Both fall entirely into the largest artwork-linked block. They cannot be tested as two independent issuer holdouts. These limited cues do not certify legal identity, and unseen artwork cannot certify an unseen legal issuer. An issuer study needs independently resolved principal and alias groups, including the missing-mark cases.

Changing the geometry threshold to .90, .80, .70 and .60 respectively gives 296, 293, 287 and 270 layout blocks. The largest block has 902, 904, 906 and 935 fronts. With the artwork links as well, there are 207, 205, 203 and 199 blocks with largest sizes 999, 1,001, 1,002 and 1,022. Concentration persists at every setting. The score tables below use only the .80 policy.

## Rebuilding from the fitting side

The challenge uses the 3,188 *training* pages only. For each grouping I reserved the largest block once as a separate stress case. I sorted the other blocks by descending number of fronts, then by a fixed digest of their representative, and assigned each to the least populated of three test folds. A tie goes to the first fold. This balances front counts without looking at outcomes. Each trial fits on the complement, including the large block during the three ordinary rotations. Every front and every associated page is held once per grouping. Thirteen training components without a compiled front remain in all fits. No validation page participated in constructing those rotations.

* [Cluster weighting](../../src/document_ocr/synthesis/flow_v8/compiler.py) was recomputed using only the fitting pages. For a held-family challenge the frozen whole-training cluster size itself encodes information about removed pages. Recomputing differs from the controlled B/C training comparison, where the per-page weights stay fixed. All recomputation was in memory.
* [Table orders](../../src/document_ocr/synthesis/flow_v8/table_semantics.py) used the actual fitter, which requires at least two distinct isolation groups for a particular order. I supplied its selector the held track's indexed starts relative to the registered owner, without the held semantic order. I scored exact agreement on corroborated, recognized, complete and writer-compatible tracks using the [existing criteria](../r38-ab-20261227/tables.md). Missing empirical predictions count as misses here. The runtime can still choose an authored order. This test supplies the correct track count and observed width proxies. It does not establish that Flow predicts accurate widths. For comparability I kept the fitter's original isolation-based replication rule inside the fitting side. A stronger experiment could require replication across distinct artwork groups too.
* [Print distributions](../../src/document_ocr/synthesis/flow_v8/printed_type.py) were recalculated from the archived [eligible page observations and optical gaps](../r38-ab-20261227/paper.md). First I reproduced all eight original rows, including their weights, on the original 551 measured pages and 84 visual clusters. Then I removed held keys before calculating sizes, optical medians, casing, centered-role majorities and cluster weights. Recomputing visual clusters on full Stage C gives 85 contributing clusters. No aggregated print row from the original profile was available to a held fold. Any bucket with missing optical evidence was counted as unsupported.
* [Selector evidence](../../scripts/build_flow_v8_stationery_evidence.py) was rebuilt from authenticated page proposals, cited native OCR and the surviving training covers. Per-fold feature inventories use the original 100-occurrence rule. The full training rebuild in source order reproduced every array in the pinned reference, including its 1,162 rows and group membership. I repeated the rotations with the original source order and with the compiled order to check nearest-neighbor ties. The score counts were identical. The [actual selector](../../src/document_ocr/synthesis/flow_v8/stationery_selector.py) returns five style codes per active singleton role from distinct shipment groups. I queried it with proposed held layouts, keeping supported document types, at least four singleton roles and measurable held caption labels. I checked the first neighbor and whether any of five matched the exact [ten-bit code](../../src/document_ocr/synthesis/flow_v8/stationery_style.py). This is a local style-retrieval diagnostic. The later edition assignment, registry and renderer can make different decisions.

## Challenge results

Each denominator below counts fields or tracks that met the measurement criteria. The cover counts include all held fronts. The development row reuses the full training side. The two sets of rotations are **alternative exclusions on overlapping data**. Avoid pooling across them. The large blocks also change fitting size sharply, so report them separately.

| Held group | Fit fronts | Held fronts | Held components | Marks repeating in fit, by front | Exact cargo order | Exact freight order | First heading code | Any of five |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Current validation | 1,564 | 94 | 54 | 38 | 39/39 | 25/25 | 183/288 | 214/288 |
| Layout 1 | 1,344 | 220 | 95 | 50 | 55/61 | 22/26 | 593/915 | 770/915 |
| Layout 2 | 1,344 | 220 | 99 | 50 | 100/109 | 18/21 | 328/556 | 418/556 |
| Layout 3 | 1,344 | 220 | 100 | 40 | 87/101 | 37/40 | 332/732 | 443/732 |
| Layout large | 660 | 904 | 2 | 675 | 574/576 | 381/385 | 2,083/3,510 | 2,471/3,510 |
| Artwork 1 | 1,376 | 188 | 72 | 0 | 44/48 | 12/16 | 489/835 | 679/835 |
| Artwork 2 | 1,376 | 188 | 89 | 0 | 72/84 | 31/33 | 158/438 | 243/438 |
| Artwork 3 | 1,377 | 187 | 85 | 0 | 72/83 | 13/23 | 243/594 | 344/594 |
| Artwork large | 563 | 1,001 | 50 | 0 | 479/632 | 388/400 | 614/3,846 | 1,007/3,846 |

On the three ordinary layout folds the totals were **242/271 cargo, 77/87 freight and 1,253/2,203 first-neighbor codes**. The three ordinary artwork folds gave **188/215, 56/72 and 890/1,867**. Four freight misses and one cargo miss in each series involved no supported prior for that count. The other failures had a predicted order. The artwork trials missed nine of 15 three-column cargo orders and seven of 13 five-column freight orders. The validation cargo panel contains only K=4 and K=5, while its freight panel includes only three K=5 examples.

Giving each *contributing held block* equal weight after averaging its observations reduces the effect of repeatedly observed forms. For validation I used the original isolation components. For rotations I used each scheme's final connected blocks, excluding the separate large stress case. Numbers in parentheses count contributing blocks.

| Comparison | Cargo | Freight | First heading code |
|---|---:|---:|---:|
| Validation | 100% (24) | 100% (12) | 65.9% (28) |
| Layout rotations | 91.5% (141) | 83.7% (49) | 57.8% (185) |
| Artwork rotations | 89.5% (95) | 73.0% (37) | 44.8% (131) |

These are descriptive scores with different populations and correlated fits. Sparse support and repeat families matter even when the scoring denominator looks large.

### What actually breaks

* **Count support and order support diverge.** Leaving the large layout block out still leaves 675 held covers with a matching mark in the fit. Six-column cargo order scored 148/149. Removing the large artwork block leaves a single recognizable six-column example among 563 fit fronts. The prior then has no replicated six-column order, so all 152 eligible six-column tracks in that holdout lack an empirical prediction. Freight still achieves 388/400. A loss of the same size is not inevitable for every table family.
* **A profile can retain a bucket and lose its useful style.** Across the ordinary rotations, 477–529 measured pages remained, 59–72 contributing visual clusters and seven or eight populated buckets. In the two large-block fits there were 160 and 144 measured pages respectively. Both still had seven populated buckets, yet neither produced a single nonempty majority-centered role mask. The full C refit assigns 9.1% of its *combined upper and mixed cluster mass before conditioning on casing* to rows with such a mask. With the large artwork block out, 403/407 held measured covers still matched an existing rounded-size/center-evidence bucket. Checking bucket existence alone would miss this failure.
* **Unseen marks and unknown marks differ.** Of 94 validation covers, 38 had repeated marks, 44 observed marks absent from fit and 12 no usable mark. Only 49 covers supplied selector measurements. First-neighbor matches by field were 68/93 for repeats, 95/174 for observed marks absent from fit and 20/21 for missing marks. In the large artwork challenge the corresponding observed-new and missing results were 488/3,293 and 126/553. The retrieval question is answerable even where issuer identity is unknown. A score on unlabeled forms is weak evidence about unseen issuers.

### Fixed-validation sensitivity

I kept the same 94 current validation fronts and removed all whole artwork-linked training blocks touched by any eligible validation mark. This was an additional exploratory comparison after inspecting validation. It changes no training release. The fitting side fell from 1,564 to 529 fronts. Measured print support fell to 139 pages with no sampled center mask. The selector reference fell from 1,162 to 307. On exactly the same observations the table order results were 39/39 cargo and 22/25 freight. First-neighbor heading agreement fell from 183/288 to 150/288, with 35 losses and two gains. The originally repeated-mark subset changed from 68/93 to 49/93. Covers without a matching mark also lost agreement. This is evidence of reliance on the removed training support. The loss of 1,035 fitting examples prevents attributing it exclusively to artwork overlap.

## Feasible experiments and limits

I separately removed whole layout-linked blocks containing a member of each named category. The scored population is only the named category. Linked bystanders stay out of fit. These sensitivity runs concern category support in the **front** task. A later page can have an independent form-style prompt.

| Deliberately withheld | Scored fronts | Fit fronts left | Interpretation |
|---|---:|---:|---|
| Entire expansion source category, including links through later pages | 422 | 350 | Feasible source-shift diagnostic. The retained set supported 252/261 cargo orders and 900/1,526 nearest heading codes. It confounds origin with the excluded historical families and fit size. |
| All full-ruled fronts | 1,316 | 97 | The selector lacked five eligible groups for 385/993 requests. Only 14 measured fit covers remained, with one bucket lacking optical evidence. A wholesale style holdout breaks calibration. |
| All semi-ruled fronts | 248 | 273 | Feasible stress test of extrapolation, with no semi-ruled fronts left to teach that prompt. Only 27 held styles have a V2 grant. |
| Every recognizable corroborated six-column cargo order | 176 | 653 | All 153 measurable writer-compatible orders lost learned support. A model trained with this exclusion would require an explicit plan for unknown orders. |
| Every front containing a centered caption target | 145 | 569 | No corresponding center target remains on fitting fronts. The recalibrated print prior has no supported centered role. |

**For a controlled neural study, use the three ordinary layout folds as the basic challenge and the artwork folds as an additional test of dependence on known marks.** Report the large-block stress cases separately. Show full and semi-ruled results within each fold, separating granted controls from proposed ones. Borderless fronts have zero training examples in C, and none of the seven sparse-grid positives appears in the large stress block. Neither the two borderless proposals in validation nor repeated sampling of seven positives can validate that capability. The exact declaration check also gives no basis for a multi-issuer comparison independent of the largest source component.

Before claiming transfer, train every learned component in each arm from its allowed fitting side, rebuild the compositional bank and all fitted priors, and use a fresh assignment registry. Keep the same request list and examine first attempts, rejections and final outputs as specified in the [curriculum](../r38-ab-20261227/curriculum.md). Any fixed convention calibrated using other real bills, for example [historical heading/unit frequencies](../../src/document_ocr/synthesis/flow_v8/table_delivery.py), also needs source reconciliation or exclusion for an unseen-family claim. The present study did not use those frequencies. Reusing an existing model trained on the whole release would invalidate an internal holdout for that model. Reserve independently verified issuers and genuinely untouched forms for the final test.

## Reproduction and safeguards

All scripts and the holdout index are private under the local checkpoint `r38-stage-c-data/families`. The unmodified input hashes are in the [release report](data.md). The private index of all eight holdouts has SHA-256 `64d4197ef8381036a0813e25c7db55e17aa7f0d61bde64098ffa80fc3e350033`. This study consumed the pinned page and proposal registers, rechecked each native block and its raster binding, and used the original private optical measurements. No OCR text, source IDs or brand names are published here.

From repository root, with the project training environment, an empty private work directory and the original local checkpoints available, the sequence is as follows. Keep source scripts separate from the work destination. The input archives contain private data and must be trusted local copies.

```bash
umask 077
export PYTHONPATH="$PWD:$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
base="$HOME/.local/share/documentparsing/checkpoints"
scripts="$base/r38-stage-c-data/families"
export C0="$(mktemp -d)"
export C=artifacts/flow_v8/dataset_r38_stage_c
export P=data/corpora/r38-flow-v7-20261223/extraction-12823
export P0="$base/r38-preclerk-20261227" B0="$base/r38-ab-20261227"
for task in prep geometry an pilot identity stats paired aggregate macro conditions
do
  python "$scripts/$task.py" || exit 1
done
python -m pytest -q "$scripts/test_family.py"
```

The two fit input builders took 62.27 seconds for the authenticated page join and 71.44 seconds for geometry, with peak RSS of 907,132 and 286,080 KiB respectively. All nine main fits and measurements together took 14.55 seconds and peaked at 881,296 KiB. The fixed-validation and category probes took 8.63 and 7.53 seconds. These are one-off CPU measurements under shared load. No runtime, archived dataset, trained weights or default profile changed.

Seven private regression tests passed, including permutation and unmatched-cell scoring, mark normalization and missingness, transitive grouping, deterministic balancing, rejection of split violations, exact full selector reconstruction, optical profile reconstruction and verification of all folds. I also directly verified zero train-to-held crossings for the chosen geometric threshold, complete isolation components, and zero repeated nonempty marks or detected declaration codes in the artwork splits.
