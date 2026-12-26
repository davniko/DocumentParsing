# Which donor comparison is actually feasible?

[Decision and proposed comparison](../r38-realism-and-r34v2-baseline-2026-12-26.md) · [Real-source eligibility](pool.md) · [Sampler reconstruction](mix.md) · [Input definitions](inputs.md) · [Private replay](replay.md)

## A source, an input and a training exposure are different things

The 200-source question has at least three possible interpretations. A bank of 200 eligible real shipments can supply templates, layout parents, source material and a smaller number of directly supervised real rows. Putting all 200 directly into training gives a **13.44%** real-data arm. Mimicking the historical sampler gives **53/1,488 = 3.56%** directly supervised real. Restricting every learned upstream model to 200 originals is a separate scarce-data test.

The historical mixture used 600 real IDs and 457 template parents, 410 shared, for 647 parent keys before counting upstream layout training. Even treating those as distinct originals, 18,145/647 is about 28 stored inputs per key. A 200-source pilot gives 7.44. The crude proportional equivalent on that definition is about 53 parent keys. A separate ratio using 457 template parents over 11,052 template inputs gives approximately 27 parents per 641 template rows. Neither ratio accounts for family concentration, repeat content or the constrained donor selection in Flow. I recommend retaining 200 as the main ceiling for variety, recording actual use, and using a smaller nested sensitivity analysis for scarcity. Do not equate 200 with a historically proportional reduction on every axis.

## The archive cannot directly supply the requested matched dataset

Using the private 200-source manifest in [the pool audit](pool.md), I indexed all 11,052 historical templates by record ID. All ordered donor-record lookups reproduce the saved source tuples on 6,493 Flow rows. I additionally resolved every `insertedDistractorIds` entry of the form `dist_<record>_p<page>` via [the continuation builder](../../src/document_ocr/synthesis/direct_layout/macro_layout/continuation_realizer.py#L206). All resolve at the record level. Of 1,283 rows with inserts, **1,275 introduce a parent beyond their ordinary donor tuple**. The stricter counts require every one of these parents to belong to the pool. This checks recorded content ancestry only. Original edit seeds, learned priors, supervision, page semantics and text-reuse permissions require additional checks.

| Permitted parents | Template rows | Flow from declared donors | Flow including insert parents | Fresh / inpaint / edit after inserts | Complete inpaint pairs after inserts |
|---|---:|---:|---:|---:|---:|
| Unrestricted archive | 11,052 | 6,493 | 6,493 | 2,957 / 2,596 / 940 | 1,289 |
| All 372 consistent candidates | 6,362 | 1,594 | 1,454 | 705 / 560 / 189 | 78 |
| Stratified 200 | 3,355 | 264 | 234 | 122 / 82 / 30 | 5 |
| 200 chosen by reachable usage | 4,977 | 1,593 | 1,454 | 705 / 560 / 189 | 78 |
| Proposed reduced recipe | 641 | — | 794 | 361 / 318 / 115 | 158 plus two single fills |

Complete means two retained records for one inpaint blueprint. The last row is a proposed scaled exposure pattern. The 372 contain 261 parents with templates. The 200 drawn by shipment strata contain 141 such parents, of which 139 qualify for the stricter gallery join. For the usage-biased draw I counted parent participation in otherwise eligible Flow records, sorted descending and broke ties by parent ID. All 173 ancestors in the reachable records fit. This exhausts the **recorded content** capacity for that 372-source bank. It would deliberately select for historical reuse and make an unsuitable default comparison. Even here 78 pairs is the ceiling under this restriction. It is not a bound for a newly generated dataset, a different eligible bank or a comparison that discards pairing.

I also drew 300 samples without replacement from each pool, Python Random seed 20261226, in the order shown. The table gives median counts and the 5th–95th percentiles over draws after insert checks. No draw met all four requirements of fresh, inpaint, edit and pair counts.

| Source of 200 | Templates | All Flow | Fresh | Inpaint | Edit | Intact pairs |
|---|---:|---:|---:|---:|---:|---:|
| 372 candidates | 3,438 | 349.5 (237–463) | 168 | 132.5 | 43.5 | 7 (2–15) |
| 261 with templates | 4,873 | 760.5 (623–916) | 373 | 291 | 98 | 27 (16–39) |

Thus the 264 count was partly donor choice and partly a dependency problem. **The archive is a strong source of controls and examples. A faithful comparison needs new fills.** Filling the deficit with additional template rows changes the mixture. Keeping incomplete inpaint groups as unrelated rows also changes within-form variation. If a deliberately approximate control is useful, label these differences and retain the actual parent graph.

## Fixed-size replacement without training

I repeated the [input study](inputs.md) on the restricted draw. This time the reference is **all 149** real bills and the candidate pool is **1,488** inputs. Every swap preserves exactly the original joint counts of pages (1, 2, 3+) and containers (0, 1, 2+). Thus an increase cannot come solely from inserting more one-page, one-container documents. There are 300 trials with NumPy seed 20261230. The original C and D scores are deterministic.

For each trial I shuffled each source's template descendants independently, then took one random row per source in random order before taking a second, and similarly for further rounds. For the main draw this uses **all 141** template sources in both 147- and 200-row replacements. I sampled 53 historical anonymized real rows uniformly from the 200 without replacement. A real and a template row may share a source. Each replacement removes a random same-bin row from the relevant current arm. Counts and uniqueness are asserted. R below denotes the stored anonymized training inputs, equivalent to gallery A. Today's real answers were never used to generate or select any row.

| Change to the 1,488 | C joint text | D joint text | C cover joint text | D cover joint text | C / D geometry |
|---|---:|---:|---:|---:|---:|
| No change | 57.7 | 56.4 | 58.4 | 55.0 | 83.2 / 81.2 |
| Replace 53 with R | 79.2 | 79.2 | 83.9 | 82.6 | 91.9 / 91.3 |
| Replace 200 with T | 86.6 | 85.9 | 88.6 | 87.9 | 95.3 / 96.0 |
| Replace 147 with T and 53 with R | 87.9 | 87.2 | 93.3 | 91.9 | 96.0 / 96.0 |

Entries are percentages of reference bills with a candidate closer than the third-nearest other real reference, using the specified histograms. They do not measure accurate retrieval, evidence validation, or performance of a trained model. The middle 90% of C joint-text coverage spans 75.2–83.2 with 53 R, 83.9–89.3 with 200 T and 85.2–89.9 with 147 T + 53 R. The last two overlap substantially. These findings do not establish that real labels will outperform an equally large template intervention.

### How much depends on familiar forms?

I checked the conservative isolation ledger. Of the 141 template-bearing parents in the 200, 100 share a broad component with evaluation, six more belong to the known-form lane without this link, and 35 belong to development with no such link. No development parent in this draw has a broad link. None of the 200 shares a shipment split component with evaluation.

For each trial I drew exactly 35 parents per lane, used the same round-robin procedure to get 200 descendants, and made exactly matched replacements. All 300 trials per arm succeeded. The development lane uses all 35 every time. The known-form arm chooses 35 of 106. The 35-parent random arm uses any of 141.

| 200 template replacements | C joint text | D joint text | C cover joint text | D cover joint text |
|---|---:|---:|---:|---:|
| Development parents only | 72.5 | 71.8 | 66.4 | 66.4 |
| Known-form parents only | 79.9 | 77.2 | 82.6 | 80.5 |
| Any 35 | 78.5 | 77.9 | 80.5 | 79.2 |

The benefit survives the stricter split. Its size, especially for the cover, is sensitive to the population. For C, 200 T from development give 70.5–75.2 over the middle 90% of draws. Known forms give 74.5–83.2. The lanes also differ in design, content and available descendants. This is not a causal estimate of familiarity. A separate developmental-only 53 R test, drawn from 54 eligible, gives 70.5% for both arms. With 147 T plus 53 R this becomes 75.8% and 75.2%.

### Scale of the proxy and its limitations

In a final sensitivity test, select each sixth of 300 trials from one of the first six 12,000-row sampler epochs. Use random rows from that epoch at the five branch quotas, with no restriction on historical parents or pair completion. This **diagnostic historical population** gives 89.3% joint text, 98.0% on covers and 96.0% geometry. It has its own composition. In the same analysis, replacing 641 of C's rows with source-balanced templates from the 141 while preserving C's page/equipment counts gives 90.6%, 94.0% and 96.6%. D gives 89.9%, 93.3% and 96.6%. All 300 matched replacements per arm succeeded.

This proxy can saturate. A few matching examples can put a bill inside its neighborhood while the remaining 1,400 examples are poor. The historical comparison also lacks R35 labels, and rotating the ancestors changes which conventions are familiar. High coverage alone cannot clear a scaling decision. Always pair it with the lower-sample-size test, candidate-side distances and outliers, actual target visibility, diversity by family, and a trained KIE comparison. Never compare the absolute percentages in this section to those from the **148-candidate** experiment as if they were measured on the same budget.
