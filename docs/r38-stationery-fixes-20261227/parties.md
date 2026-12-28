# Shipment facts and printed evidence

This appendix follows the [prior audit](../r38-stationery-review-20261227/parties.md). It distinguishes the shipment chosen by the sampler, the words the clerk printed, and the evidence left after OCR. The measurements below cover the first two. OCR retention, joint eligibility and any extractor result require their own measurements.

## 1. Preserve packaging facts while sampling optional detail

The [v2 commodity bank](../../data/synthesis/pillar1_carrier_phrase_bank_v2.json) couples a commercial description with a possible package, material and modifiers. Previously the commodity draw could erase material and qualifiers with probability 0.78 on closed families. The scenario draw could independently erase them again. Neither decision checked what the description already said. The random secondary-level draw could also invent an unrelated level in place of a named one. A perfect OCR engine would reproduce the contradiction.

I reviewed the commercial descriptions of all 76 active source rows and recorded the package obligations in a [versioned data file](../../src/document_ocr/synthesis/direct_layout/pillar1_v2_package_declarations.json). This leaves the original source file alone. The key is the full original description before casing changes. Exact text matching happens on source rows before document IDs, layouts and rendering enter the process. Each row binds the source family. Thirty contain a required primary package material, nine require primary qualifiers, five contain an exact open noun and four have a distinct inner package. The counts overlap. One inner row also requires a qualifier, another a material.

* The [loader](../../src/document_ocr/synthesis/direct_layout/html_realizer.py) checks for an exact, duplicate-free match of the active bank and the reviewed inventory. The [package policy](../../src/document_ocr/synthesis/direct_layout/package_policy.py) validates schema vocabulary, family, optional material and qualifier consistency, permissible inner fields, and distinct outer and inner units. Changing the active phrases requires updating the reviewed annotations. A custom phrase outside the reviewed inventory needs a typed `declared_package` on the commodity. Validation runs on direct draws as well as on the default-bank path. Private bank authors should supply the family and any obligatory axes, plus `inner` only if a second unquantified level is stated. Quantities remain the shipment sampler's responsibility.
* The [commodity sampler](../../src/document_ocr/synthesis/direct_layout/open_vocab_entities.py) keeps the source axes intact. The optional-detail decision is distinct from the declaration. The [scenario sampler](../../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py) preserves mandatory axes through sparse draws, attaches them to the sampled level, and prints any additional selected modifiers with their noun. Counts alone remain possible on eligible open-vocabulary draws. For explicitly nested source phrases, count and split placements stay on the physical outer unit. An unquantified inner noun does not imply a packing ratio. Missing open-package nouns now raise an error instead of becoming CARBOYS.
* The source annotation is a synthesis decision. For example, corrugated cartons use the source's typed CARDBOARD, while the steel in steel fasteners is a product property. The clerk prints the actual typed construction material with the carton count. Similarly, a source HDPE package is explicitly rendered with PLASTIC. Such choices are independently checkable in print. Extraction from arbitrary real OCR still requires evidence for the specific package. No phrase-bank annotation is applied to an unrelated replacement DG description.

### Paired scenario proof

I sampled the old and revised sources with the same bank and 150 seeds each of the form `base + 17 * index` for bases 980001, 990001 and 1743001, with no paid language enrichment. I compared the full raw target objects before alignment. Of 419 non-DG targets, 406 were identical. Thirteen changed package rows. One of those also changed the placement counts to the correct physical level. All other non-DG target fields were identical. The paired change adds eleven material-bearing and three qualifier-bearing rows, with overlap.

| Seed | Previously | Revised supervision |
|---|---|---|
| 990596 | 78 drums with steel explicit only in prose | 78 STEEL DRUM, both in type line and target |
| 981497 | 9 cases plus 36 bags, with plywood missing | 9 PLYWOOD CASE, 36 BAG with no plywood attached |
| 981684 | 13 pallets plus an invented 156 drums despite cartons on wooden pallets | 13 WOOD PALLET, CARTON with no invented count, placements sum to 13 |
| 369, additional regression | Explicit multi-wall bags on wooden pallets | WOOD only on the pallet, MULTI_WALL only on the unquantified bag |
| 759, additional regression | PAILS is a valid open noun in this source | OTHER_PACKAGE_TYPE with verbatim PAILS retained |

## 2. Dangerous goods, equipment and temperatures

The DG branch could sample the literal families IBC and PAIL. Neither is in [PackagesR35](../../src/document_ocr/label_schemas/bill_of_lading_r35.py). I used `PackagesR35.model_validate_json` on every package row in the same 450 paired scenarios. **Nine of 516 old rows failed**, five IBC and four PAIL. **All 516 revised rows passed.** The generator now chooses INTERMEDIATE_BULK_CONTAINER, printed as IBC, and BUCKET, printed as BUCKET. The change concerns the invalid DG choice list. It does not remap an existing printed PAILS to BUCKET.

A separate physical defect survived enum correction. Replacing a retail package with an IBC had left its earlier unit mass, cube and count ranges in the demand calculation. In seed 1743953, 7,716 IBCs carried 216,048 kg across twelve containers. That is 28 kg per IBC. The generator's own catalog specifies 850–1,150 kg for this IBC profile. Changing a name alone could not resolve the discrepancy.

The [replacement helper](../../src/document_ocr/synthesis/direct_layout/open_vocab_entities.py) now binds quantity, mass and volume from the same existing catalog as the family and removes the obsolete noun and modifiers. For packaged DG transported without containers, the sampler retains the physical package count times the unit measure instead of making an independent heavy-lift draw. The generic commercial suffix CHEMICAL CARGO no longer routes packaged declarations into tank equipment. The explicit SOLID wording in seed 980392 takes precedence over ACID embedded in a product name. The language-enrichment context now reflects the replacement DG description.

| Paired case | Old | Revised |
|---|---|---|
| 1743953, twelve containers | 7,716 IBC, 216,048 kg | 240 IBC, 276,000 kg |
| 1744514, no container | 102 IBC, 25,425.1 kg | 17 IBC, 19,185 kg |
| 1745245, one container | 1 IBC with invalid family spelling | 1 INTERMEDIATE_BULK_CONTAINER, 1,150 kg |

Twenty-one of 31 DG targets changed, including weights, volumes, allocation and equipment. A change to the sequence of random draws also changed ancillary fields in one case, seed 981055. For DG comparisons, retain the sampled artifact if exact previous values matter. The empirical package envelopes and record choices are for synthetic coherence. They do not establish statutory package authorization or correct UN-to-HS mapping for each commodity.

The [clerk](../../src/document_ocr/synthesis/flow_v8/clerk.py) now prints a flash point after its own dangerous-goods declaration. It records separate indexed value and unit facts, requires both, and excludes them from incidental whole-document numeric matching. The unit comes from the explicit scale and the value retains its sign and zero. Nonfinite numeric values and missing or unknown units fail. A declaration without a UN number cannot print a fabricated UN None. In the 150 old v5 packets all four flash-point targets previously lacked the qualified disclosure. Replaying all four produced the correct line and both facts. This includes the previously accepted 00096, 39.6 degrees Celsius.

## 3. References and document type

The clerk checks the **specific occurrence** of a proposed administrative or extra-reference slot. Both full and compact captions must invite that use. An origin heading remains unavailable for booking, invoice and administrative text. If there is no compatible free reference cell, ordinary labelled overflow carries the information. An explicitly retitled booking or transshipment cell has a distinct caption path. A drawn CARRIER CODE caption alone no longer suppresses the explicit SCAC prefix. The policy behind this distinction is in the [R35 gold instructions](../../src/document_ocr/labeling_agents/r35_validation_gold.py).

I reconstructed 150 v5 packets with the original geometry, stationery and saved extra riders. The original implementation reproduced all 150 original vector specifications exactly. I then changed only the package and disclosure work in this appendix. The following counts are pre-OCR. A code witness requires SCAC and the target code in the same region, in that order, allowing up to 30 intervening characters for caption words and punctuation. Origin misuse counts additional lines in the origin-captioned reference cell. The 104 historically accepted examples form a fixed subset of the 150.

| Measurement | All 150 before → after | Historical 104 before → after |
|---|---:|---:|
| SCAC witness | 31 → 32 of 32 | 23 → 24 of 24 |
| Origin-captioned reference cells with extra entries | 15 → 0 | 14 → 0 |
| Such cells containing the booking number | 8 → 0 | 8 → 0 |
| Wrong B/L heading inline with a sea waybill or multimodal document number on a rider | 19 → 0 | 15 → 0 |
| Passing vector fact conservation | 150 → 150 | 104 → 104 |

The clerk uses WAYBILL NO. or DOCUMENT NO. when a primary number needs a short inline reference on a rider or an overflow note. Matching rider remarks and sign-offs use transport-document language. Distinct original and master bill references remain distinct. The isolated patch left fourteen rider pages with generic B/L wording in other captions in the older stationery implementation. The integrated stationery changes address those captions.

The later joint run produced 149 and 150 saved packets. One remaining sea waybill in the first run, seed 1743307, had an originals box too short for the entry. The separate spill path took the renderer's default NO. OF ORIGINAL B/L. I inspected both runs and found only this occurrence. The final change explicitly uses NUMBER OF ORIGINALS on that path for sea waybills and multimodal transport documents. Direct replay of this case changed one text line on page two, with identical cover, blank specification, target and fact conservation. The figures below include that replay.

| Joint vector check | Base 1743001 | Base 990001 |
|---|---:|---:|
| Passing conservation | 149/149 | 150/150 |
| Schema-valid package rows | 165/165 | 173/173 |
| Region-local SCAC | 35/35 | 32/32 |
| Exact flash point and recorded value and unit | 2/2 | 4/4 |
| Sea-waybill or multimodal rider pages containing B/L or BILL OF LADING | 0/30 | 0/34 |

## 4. Verification and cost

* The [new tests](../../tests/test_flow_v8_fact_delivery.py) contain twenty cases. The focused run also included the R37 phrase-bank tests, R35 linguistic tests, sampler physical-consistency test and the stage 3 within-document consistency test. **85 passed.** The latter test has the delivery agent's EGYPT address on the rider. The earlier merged failure was an interim cover-only check. The current gate checks the rider too.
* In 10,000 additional scenario draws on seeds 0 through 9,999, **11,238 of 11,238 package rows** passed schema validation. There were 624 DG shipments, 55 open-noun package rows and twelve true PAILS rows. No DG shipment had pressure-tank or dry-bulk equipment. Positive declared mass and volume checks passed. This checks generated types and the stated invariants. It cannot certify every commodity or every language-enriched description.
* Single-core CPU timings alternated the snapshot and the isolated revision in a warm process. Twelve rounds of 450 scenarios gave median batch wall time per scenario of **1.333 → 1.368 ms**. Ten rounds of the 150 full packet fills gave **17.296 → 17.270 ms**. The median of paired differences was +0.037 ms for a scenario and +0.232 ms for a fill. Timing varied across rounds, so the apparent small advantage in the separate fill medians is inconclusive. The extra scenario work is approximately 35 microseconds. Separate process high-water RSS during the 150 fills was **629,432 → 630,192 KiB** including imports, loaded packets and benchmark data. The final originals-spill case measured separately over 60 alternating calls per implementation took **5.799 → 5.850 ms**, with unchanged process high-water RSS of 605,624 KiB.
* No API calls, training or GPU work were needed for this isolated audit and implementation. Packet conservation and vector evidence demonstrate that the intended declarations reached the page. They do not estimate OCR recognition rates, downstream F1 or a causal improvement in independent real-document extraction.

## 5. Form assignment and physical test fixtures

The expanded regression run exposed a hidden dependency between selecting a form and sampling a shipment. At seed 10220 the revised unforced sample had sugar in bags on pallets and an omitted B/L number. Assigning a ruled carrier form generated cotton bales and an explicit B/L number. The [carrier profile](../../src/document_ocr/synthesis/direct_layout/engines/large_carrier_profiles.py) respected the second shipment's disclosure. The [base sampler](../../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py) had skipped the first random draw when the form was supplied. The old package logic happened to produce B/L numbers on both shipments, hiding the mismatch in the omission test.

The sampler now draws its style independently of whether that style will be overridden. A supplied style replaces only the selected form. Seeds 10000–10249 had identical scenarios and render metadata with and without a ruled override in **5/250 before and 250/250 after**. Of two unforced omissions, one acquired a B/L number in the dummy carrier pool before the change and neither did afterwards. The [paired regression](../../tests/test_large_carrier_profiles.py) checks all three styles, complete scenarios, metadata and conditions except the requested style. This compares the initial shipment. A Ro-Ro variant can still legitimately request a different zero-container shipment. Prior requests to the legacy carrier or template scripts using forced styles should be regenerated when exact seed replay matters.

All 450 unforced conditions, scenarios and metadata across the three base seeds 980001, 990001 and 1743001 and offsets 17 × 0 through 17 × 149 matched the immediately preceding implementation exactly. Across eight alternating CPU rounds using a loaded phrase bank the median wall time per unforced scenario was 1.523 → 1.470 ms. The forced workload on the 250 comparison seeds took 1.414 → 1.459 ms. The forced comparison changes the actual shipments sampled. In a separate process test over five batches of 500 forced scenarios, median CPU time was 1.553 → 1.487 ms, with process high-water RSS 92,980 → 93,524 KiB including imports and saved comparison samples. The measurements do not support a reliable speed difference.

I verified four stale physical fixtures against the pre-work snapshot. The [load tests](../../tests/test_r37_loads.py) retain seed 49371097, which lacks the grand total but also lacks rows and tare. The additional seed 49384286 gives nine rows with tare and no grand total. Seed 49370124 printed a case range where the test expected a production date. Seed 49370182 carries the required production, loading and expiry sequence and protected marks. The carrier tests expected verified gross mass or tare on 49370007 and 49370408. Neither original draw had that evidence. Their replacements 49370464 and 49370774 exercise eight equipment rows across owner changes and two printed tares respectively. The exact pound and cubic-foot assertions are unchanged. The carrier, load, R37 audit and V8 fact-delivery suites passed together, **56 tests**. This count overlaps the earlier focused run.
