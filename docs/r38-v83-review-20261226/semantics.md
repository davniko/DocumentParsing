# Independent cargo audit of Clerk-v5 and V8.3

## Which layer is responsible?

The two 184-row manifests have **identical goods and equipment targets for every seed**. The only changed target key across manifests is booking number (22 records). A difference in accepted cargo cases therefore reflects selection and presentation. It cannot demonstrate improvement in the generated shipment facts.

I replayed [the sampler](../../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py) with its local carrier bank and all 184 V8.3 manifest seeds, using the same call as [the dataset builder](../../scripts/build_flow_v8_stage3_dataset.py). Gross, net, volume, package arrays, equipment and placements matched the raw source exactly in all 184 manifest targets. Descriptions changed in 175. On the accepted records, comparing each version's manifest target with the training target, changes within goods were confined to description (10 vs 6) and marks (4 vs 5), V8.3 first. Equipment was unchanged. These comparisons locate issues before and after the language step without rerunning that service.

### A demonstrated supervision defect

Suffix 101 in both screens starts as coke and semi-coke of coal, with 327 drums and a second unquantified roll entry. The enriched description explicitly introduces **PACKED IN 200L STEEL DRUMS**. The final OCR contains it at cover region 50 in V8.3 and 48 in V8.2, zero based, and the final target description itself includes this phrase. Yet neither DRUM entry has `STEEL` in `packageMaterial`. This is explicit package material under [§17.1](../../BILL_OF_LADING_LABELING_REFERENCE_V2.md) and the [R35 gold prompt](../../src/document_ocr/labeling_agents/r35_validation_gold.py#L1400). Matching the supplied leaves cannot catch a missing leaf.

The remedy belongs at language enrichment and post-OCR checking. Constrain additions to authorized facts. If enrichment adds a fact, resolve its package owner and preserve or remove it consistently in the language and structured representation before rendering. Independently check the final description and marks for package assertions, distinguishing packaging from commodity material and compliance boilerplate. This one confirmed case came from a targeted cue search and does not estimate a population error rate.

### Cross-field consistency before rendering

- The [non-refrigerated equipment draw](../../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L1240) can pick a pressurized tank without a cargo compatibility argument. Suffix 33 has marine propulsion turbines already in the raw sampler, then 312 packages of marine steam turbines in a 20-foot tank in final OCR. The gate correctly found the individual values.
- The [dangerous-goods branch](../../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L2333) overwrites the description from another selected record at line 2439. The original package and load remain. Line 2856 still selects HS from the earlier commodity. All 12 V8.3 accepted dangerous-goods cases have different original commodity and replacement descriptions. Five actually carry an HS list. In suffix 120, the earlier dicyandiamide context supplies 292620 and the new cargo is granular sulfur. In 145, the nickel-metal hydride accumulator context supplies a list beginning 850750, then the goods become a hazardous liquid. In 153, the colloidal graphite context supplies 380120, then the description becomes hexachlorobenzene. These are provenance checks against the project's own commodity source, without making an external tariff determination. Suffix 48 explicitly declares liquid goods but uses six container rows totaling 615 bales. It has no HS target. V8.2 accepted nine dangerous-goods cases including four with HS.
- The [heavy breakbulk draw](../../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L2307) samples 32,000–380,000 kg and independent volume with probability 0.62 on the longer zero-container branch after count selection. Suffix 123 declares cycle wheel rims and spokes as one vehicle at 275,486 kg. Suffix 157 has six unpackaged machines at 374,393.3 kg. The language step adds dimensions of 1.2 × 0.9 × 1.45 m. If those describe each whole machine, the implied mass per exterior cubic metre is about 39.8 tonnes. Treat that one as a plausibility flag. Suffix 120 also counts six items with a single-unit unpackaged qualifier. The historical comparison explicitly holds such cases in [native selection](../../scripts/r38_baseline/native_select.py).
- Suffixes 33 and 48 were newly admitted in V8.3. The V8.2 manifest already contains identical cargo. Suffixes 120, 123, 145 and 157 passed both screens.

A more coherent draw would select a compatible commodity, physical state, package hierarchy and equipment together, carry that choice through both descriptions and any HS list, and generate breakbulk mass and dimensions conditional on actual count and commodity. Randomly drawing secondary levels at [lines 2734–2787](../../src/document_ocr/synthesis/direct_layout/r35_scenario_sampler.py#L2734) can produce unsupported combinations such as the extra rolls for coke. Check these relations before spending on enrichment. Compare both baseline and standalone synthesis under the same plausibility policy.

## What appears to be working

| Accepted observations | V8.2 | V8.3 |
|---|---:|---:|
| Documents | 149 | 160 |
| Equipment IDs / seals | 383 / 369 | 432 / 420 |
| Quantified aggregate package levels | 151 | 162 |
| Gross / net / volume targets | 144 / 41 / 97 | 154 / 44 / 102 |
| Planned equipment row gross / volume values | 224 / 144 | 327 / 209 |
| Bills with gross row sum and declared total | 31 | 87 |
| Bills with volume row sum and declared total | 21 | 61 |

All tested totals and package integers occur among OCR numeric candidates. I read digit runs with decimal/grouping separators in either convention and compared decimal values. Every planned row mass and volume also had a matching candidate within ten OCR regions of an ID occurrence on the same page. IDs and seals occurred after alphanumeric normalization within an OCR region. Where all planned row measures and a declared total were present, the planned values summed to the total within 0.000001 display units in every case. The new gross scope includes 46 singletons. This is a useful coverage change. These screens allow coincident numbers, multiple units and duplicate copies. They cannot certify reading direction, owner, units or per-row truth independently.

## Adversarial replay and physical localization

Replayed the builder's checks after alignment on both accepted sets. Applied one target-only mutation at a time with the original OCR. Required verbatim and contradiction checks, [post-OCR evidence](../../src/document_ocr/synthesis/flow_v8/evidence_gate.py), canonicalization and the leaf audit. All unchanged records passed. Counts below are **changed targets that still passed**.

| Mutation | V8.2 | V8.3 |
|---|---:|---:|
| Replace one ordinary package family with CASK with no CASK(S) word | 86/86 | 90/90 |
| Omit first declared package material | 17/17 | 17/17 |
| Omit first equipment's seal list when present | 111/111 | 124/124 |
| Replace first setpoint value with 44 | 8/8 | 9/9 |
| Omit quantified singleton placement count | 70/70 | 71/71 |
| Swap singleton allocation to other quantified level | 0/9 | 4/10 |
| Change first named seal issuer to customs or shipper | 1/13 | 1/18 |
| Invent singleton seal number | 0/68 | 0/72 |
| Change volume to 1234.56 | 0/97 | 0/102 |

The CASK test uses a single ordinary family without material or qualifiers. The tests expose gaps in category and completeness checking. They do not imply that these many original labels were wrong.

The four nested misses deserve a correction to the validation report. I inspected the physical regions in all four. The alternate quantity appears in a separate total below the equipment row. Distance is the difference of OCR box centers divided by the ID box height.

| Suffix | Intended equipment quantity | Alternate in total | Downward distance |
|---|---|---|---:|
| 4 | 1 pallet | 11 pieces | 3.98 |
| 47 | 44 bales | 2 pallets | 4.44 |
| 52 | 42 pallets | 1,034 cartons | 4.48 |
| 126 | 438 jerricans | 11 skids | 3.96 |

The [search window](../../src/document_ocr/synthesis/flow_v8/evidence_gate.py#L1137) allows the larger of four box heights and 4.2% of page height after the last ID. The split check accepts a bounded number anywhere in that band. Suffix 47 also repeats the ID in a summary. For each of these four, the physical equipment line itself contains only the intended quantity. Distinguish inventory rows from totals and repeated ID summaries, then match the count with its package noun and ownership. Retain the singleton total rule where per-row counts are genuinely absent. The unmutated four labels agree with the physical rows.

The audit used the two `generated_manifest.jsonl` and `flow_v8_r35_train.jsonl` pairs under `artifacts/flow_v8/v8_2_clerk_v4_screen168` and `artifacts/flow_v8/v8_3_clerk_v5_screen184`. Suffixes are the numeric document ID endings. All probes were local CPU reads. No training, OCR rerun or paid call was performed.
