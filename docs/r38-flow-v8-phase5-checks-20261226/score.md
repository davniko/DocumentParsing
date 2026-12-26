# Phase 5 and Stage 3 independent transfer audit

[Main review](../r38-flow-v8-phase5-independent-review-2026-12-26.md) · [Methods and replay](replay.md)

26 December 2026. Comparison against the engineering report’s summary and sections 3–5. This replay uses the stored raw decoder outputs, the production evaluator and current R35 references. It measures the fixed runs. It cannot identify what a different training schedule or corpus would have done.

**Experiment C made a measurable advance on the external bills. Most of the gain is concentrated in multi-container shipments. D has useful successes recovering equipment attributes, alongside a weaker validation result and no demonstrated aggregate advantage on Ext.** A shared-valid comparison can obscure both the magnitude and direction of the differences.

## Checks and comparable runs

C denotes Phase 5, D Stage 3 V8.1, P Phase 4, O original V8, B R37 Option B and V R37 v2. Each has 1,488 training documents, including V with 1500 in its run name. Resolved configuration differences are confined to dataset splits, logging, adapter name and run ID. The changes encompass entire corpora and data-dependent EVA initialization. A matched training recipe does not isolate a particular Clerk, enrichment, geometry or filter change.

* Verified train file hashes against the resolved configurations. Verified every included prediction hash against the evaluation metadata or final manifest and matched IDs to the current source splits. Final validation files match the selected steps byte for byte. O has saved validation predictions at steps 62 and 124 without an Ext comparison.
* All 48 evaluation Arrow shards across six runs yield identical input IDs, attention masks, spatial features, pages and roles in the same order for all 149 documents. No source truncation flags were set. The only unequal columns were historical V Ext labels and target lengths on four documents. Evaluating V against current references changes Ext .769287 to **.768817**. Historical V Ext loss still uses the original references.
* Replayed field, category, cargo relation, composite, JSON and schema results against all included archived scores to absolute tolerance 1e-10. Also checked validity flags per prediction. Repeated direct production scoring of 13 subsets per split per selected model to verify sufficient-count reaggregation, including zero-container rows.
* All completed runs log an external learning rate of 0.0001. The optimizer is schedule-free AdamW with 40 internal warmup steps, an external constant scheduler, effective batch 48, six epochs, 31 updates per epoch, seed 424 and full determinism disabled. The repository enforces a constant external scheduler for this optimizer in `training/config.py` lines 615–622 and passes warmup settings in `training/schedule_free.py`. A cosine schedule would need an explicit change to this design or optimizer. These logs do not establish that the models need more epochs.
* C validation losses at 62/124/186 are .12386/.12026/.12781 and D losses .11985/.11556/.12152. Both minima occur at step 124. C and D selected 186 by composite. P selected 124. The external losses C .125499 and D .125535 differ by only .000036 in the other direction. B records .108185.

## Paired score estimates

Each interval is the 2.5th to 97.5th percentile of 20,000 paired document resamples with NumPy seed 20261226. Every resample recomputes the three micro F1 ratios then their arithmetic mean. A zero denominator receives zero in `extraction_composite_f1`. The separate `extraction_supported_composite_f1` can differ, e.g. .2615 versus .1744 on D’s six validation bills with no equipment. The intervals measure document sensitivity conditional on these predictions. They omit training seed variability, checkpoint selection, repeated development use and multiple comparisons.

| Comparison, first minus second | Val points | Paired interval | Ext points | Paired interval |
|---|---:|---|---:|---|
| C vs P, selected | +8.62 | −0.49 to +18.98 | +10.07 | +1.55 to +19.60 |
| D vs P, selected | −0.70 | −11.51 to +10.42 | +8.24 | −1.03 to +18.09 |
| D vs C | −9.32 | −18.03 to −1.87 | −1.83 | −9.45 to +5.14 |
| C vs B | −1.04 | −10.38 to +8.84 | −8.89 | −14.22 to −4.24 |
| D vs B | −10.36 | −22.20 to +1.31 | −10.72 | −18.29 to −4.45 |
| C vs V | −5.35 | −10.71 to +0.64 | −5.22 | −13.45 to +2.53 |

Matched validation C minus P is +21.01 points at 62, −1.71 at 124 and +9.03 at 186. The quoted +18.48 over original V8 compares C186 against O124. At 124 for both the gain is +8.15. From 124 to 186 C gains 10.33 points while 13 predictions newly parse and nine cease to parse. D gains .76 points while ten newly parse and sixteen cease to parse. Five single-document deletions flip the D124 vs D186 ranking.

## Where the score moved

For each component use `N = 2 TP`, `D = prediction count + reference count` and `F = sum(N) / sum(D)`. For a group G, its contribution is `[ΔN(G) − mean(F₁,F₂) × ΔD(G)] / mean(D₁_total,D₂_total)`. The symmetric product identity makes the sum over a partition exactly equal the total F1 change. Average the three component contributions. This descriptive convention accounts for different denominator sizes. It does not estimate gains from repairing syntax.

| Selected comparison | Both parse | Only first parses | Only second parses | Neither parses | Net |
|---|---:|---:|---:|---:|---:|
| C−P Val | 35 / +0.46 | 13 / +13.13 | 8 / −4.96 | 4 / 0 | +8.62 |
| C−P Ext | 54 / +1.95 | 17 / +10.88 | 10 / −2.77 | 8 / 0 | +10.07 |
| D−C Val | 33 / −1.40 | 5 / +3.52 | 15 / −11.44 | 7 / 0 | −9.32 |
| D−C Ext | 53 / +1.80 | 11 / +4.03 | 18 / −7.65 | 7 / 0 | −1.83 |

Each cell gives bills and contribution in points. D loses on the 33 documents both parse in validation, .84751 vs .86833. On the 53 in Ext it leads .83641 vs .81365, **+2.28 points with interval −2.91 to +7.79**. Restricting to 19 Ext cases both passing schema gives .87058 vs .89409. These are different populations.

### Equipment split across pages

Normalize each reference equipment ID and each OCR region to uppercase ASCII alphanumerics. Require all reference IDs accounted for, nonempty cover and later sets, and no ID repeated between those sets. Matching within individual regions or within a compacted page produces the same three Val and six Ext cases. A seventh potential Ext case has repeated inventory across pages. This reproduces the reported split scores.

| Group | Val C vs P | Contribution to Val gain | Ext C vs P | Contribution to Ext gain |
|---|---|---:|---|---:|
| Zero containers | .2230 / .2349 | +0.01 | .4483 / .3121 | +1.03 |
| One | .7314 / .7416 | +0.06 | .6331 / .6158 | +0.52 |
| Multiple, excluding split | .8098 / .7536 | +2.91 | .7356 / .6446 | +4.29 |
| Split | .8890 / .3444 | +5.64 | .7794 / .5424 | +4.23 |

Multi-container bills account for 8.55 of 8.62 Val points and 8.52 of 10.07 Ext points. Of the 12.69 Ext **cargo** points, 9.92 come from the six split bills. Within those six, two that parse only for C contribute 5.65 cargo points and four both parse contribute 4.28. This is a plausible real benefit in a targeted capability. The remaining 83 Ext bills score .69782 vs .63024, +6.76 points with interval −2.23 to +17.04. On the remaining 50 both parse, .80282 vs .79579, the difference is +.70 points. The analogous 57 Val bills score .76733 vs .73442.

C’s .97436 cargo on the six split Ext cases is compatible with .77939 composite and only two schema-valid outputs. B scores .93805 cargo and .85454 composite there. The primary metric’s cargo component checks placement membership and quantities. Equipment size and type score separately. Among 46 Ext singletons C scores .63312, D .63330 and B .78778. C−B is −15.47 points with interval −24.54 to −7.03. On 29 validation singletons C−B is −11.76 with interval −22.52 to −1.21.

### Why D leads on the 53 common parses

The +2.28 points average **+.91 fields, +7.35 categories and −1.43 cargo**. Applying the same additive accounting within categories attributes +2.98 to equipment size and +4.16 to equipment type. Most of the difference lies in whether these attributes appear for entire manifests.

Among the 53, 44 have both attributes on all reference equipment rows and at least one row. C emits neither key anywhere on seven such bills and D on two. On six, C omits both and D includes both on every predicted equipment row. One goes in the opposite direction and one is missed by both. The six account for +3.94 of the +2.28 points, offset by −1.67 elsewhere. This is a post-selected diagnostic. It does not estimate performance on an unseen cohort.

For three bills with 11, 19 and 14 containers, C and D each emit 11, 20 and 14 rows respectively. C omits all size and type keys. D supplies both on all rows. On each bill the two runs get identical cargo results, with twice the correct count over total counts of 44/44, 76/78 and 56/56. These three contribute +3.43 of the +2.28 points. Excluding them gives .81154 D and .82616 C on the remaining 50 common parses. Conversely on a nine-container bill without these attributes in the reference, D fills both on ten predicted rows. The behavior includes false positives.

Four shared-parseable split Ext documents contribute +1.86 of D’s +2.28. Removing them leaves .81977 vs .81655 on 49, +.32 points with interval −4.92 to +6.03. The split and attribute breakdowns overlap.

## Fair denominators and carrier overlap

| Common JSON-valid set | P | C | D | B | V |
|---|---:|---:|---:|---:|---:|
| Val, all five, 22 | .8646 | .8703 | .8583 | .9211 | .8930 |
| Ext, all five, 37 | .8115 | .8370 | .8485 | .8776 | .8817 |
| Ext C/D/B/V, 44 | — | .8373 | .8594 | .8857 | .8864 |

The published 51 Ext cases require C, D and B to parse. Only 43 P and 44 V outputs parse there. Conditioning on C and D alone on Val includes five failed B outputs, giving B .77916. On the 28 where all three parse, B .89843 leads C .86817 and D .86189. Pairwise both-parseable comparisons on Ext also favor B over C by 4.25 points on 65, and over D by 3.20 on 58. These intersections select easier or differently distributed data. Full-set metrics remain primary.

No training split had document ID, source document ID, joined raw text hash or normalized B/L number overlap with either evaluation split. C and D have 1,418 and 1,422 distinct normalized nonempty carrier-name labels. P has **1,252**, or 1,254 case-sensitive raw names. I could not reproduce 1,412 from P’s accepted targets. Carrier-name matches measure string reuse, without establishing shared templates or identities. These checks do not exclude every source of similarity.

Taking uppercase ASCII letters and digits only, B matches 40 Val and 18 Ext carrier labels, V **38** and 18. C and D match none. Three Val and two Ext targets lack a carrier label, so absence of a match does not establish a new carrier. On the 69 named Ext cases with no B name match, B .80264 still leads C .68205 and D .61873. C−B is −12.06 points with interval −18.46 to −6.62. This gap persists beyond exact name reuse. A sensitivity bootstrap grouping identical normalized labels and assigning each missing label a separate group yields 37 Val and 77 Ext groups. The resulting C−P Ext interval is +1.51 to +20.16 and D−C Ext −8.48 to +4.63. These groups are proxies for correlation.

## Reproduction

Run `bash <score-directory>/run.sh` from the repository root with the local training virtual environment. `verify.py` names the run directories under `artifacts/kie-training`. It uses `bill_of_lading_extraction_r35_reduced_direct` and `structured_metrics(case_sensitive=False)`, particularly `src/document_ocr/training/metrics.py` lines 282–294, 360–381, 454–520 and 553–643. `cache.py` compares Arrow shards. `population.py` records split flags and configuration differences. `compare.py` reaggregates counts, `focus.py` checks subsets directly, `families.py` computes category contributions and clustered sensitivity, `container.py` audits selected manifest rows, and `sections.py` measures equipment-wide omissions. Source digests are recorded in `inputs.sha256`, `cache.sha256` and `pop.sha256`. The scripts use one CPU and retain no OCR or generated strings in the outputs.

The complete replay ran in 46.77 seconds with 144,740 KiB peak resident memory. Six unchanged text logs and three source digest files reproduced byte for byte against the investigative runs. Timings cover analysis only.
