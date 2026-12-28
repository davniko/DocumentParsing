# Polished 100 compared with both experimental cover upgrades

28 December 2026 · [Current blank gallery](../../artifacts/flow_v8/r38_blank_form_audit_20261228/index.html) · [Crossed experiment](crossed.json) · [Fixed editions](edition-control.json) · [Blank OCR](current-ocr.json) · [Geometry and hygiene](integrity.json) · [Inventory](current.json)

## Identity of the experiment

I pinned the [current combined pilot](../../artifacts/flow_v8/clerk_v2/cert_l1c_combined_100/synthetic/stage23_generate_summary.json), re-created its proposal batch and independently rebound the blank surfaces to what actually ran. The [wiring study](wiring.md) records exact paths, earlier controls, registry validation and routing. A second render of the v5 arm produced **207/207 SHA-256 matches** against the original [manifest](../../artifacts/flow_v8/clerk_v2/cert_l1c_combined_100/synthetic/layer1c_clerk_v5/generated_manifest.jsonl) across the four scan conditions, as well as all target, ID, page count, dimension and scan-class matches. These filled rasters were used solely to establish identity. The earlier wiring check saw the original PNGs. The combined experiment's working PNG subdirectories disappeared during this audit. I completed the independent replay against the retained hashes, without restoring or changing those directories.

I took the static vector documents and rasterized **only the blanks** at 200 dpi, digitally, with PDFium. This keeps scanner damage out of the comparison. The gallery holds 207 original blank pages plus 27 contact-omission, 34 unit-conversion and two terms-packing controls. Its search order is the trial order. All 270 images decoded, have distinct viewer destinations and are covered by a local checksum file. Only the original 100 blank fronts went through a new PP-OCRv6 medium pass. Each OCR page was checked against its blank raster hash, dimensions and page index. The latest 100 have 100 distinct blank cover PNG hashes and 4,583 OCR regions. Unique files by themselves would be a poor measure of structural diversity.

## Matched intervention on the same request batch

I reused the [earlier paired substitution design](../r38-layer1-qualification/panel.md) with the combined driver's actual requests. This is a new diagnosis. Only the Current arm belongs to the underlying combined pilot.

1. Reproduce the [combined settings](../../scripts/clerk_v2_stage23_certify.py#L402). Use seed 20261229, stride 19, 125 proposals, 24 Heun steps and a 64-page batch. Use separate issuer registries, revised bank and evidence, measured print and single-owner rules. Compare exactly the **first 100 slots**, including failures. Of these 85 take the learned route and 15 the compositional route. No substitution from the extra 25.
2. Current is v8.3 topology and Flow with Stage B runtime evidence. Depth substitutes [the count-and-depth checkpoint](../r38-flow-stage-c-2026-12-27.md) at seed 42, update 1,200, on learned fronts. Local also changes cover geometry to local pretraining followed by supervision. Both use the same Stage B count distribution by requested range and cluster weight, the same count sampler and the same nine topology streams per learned request. The 125-request batches precomputed 963 streams each. Source weights were checked against [the development manifest](../../artifacts/flow_v8/r38_stage_c_20261227/development/manifest.json). Secondary generation stays on v8.3.
3. I verified the same target, options, request and metadata, using the original 097 proposal for the failed slot. Compare only the blank objects, even though the path still constructs them inside the existing writer. Physical and heading statistics are conditional on emission. The comparison counts successful deliveries against all 100. In [the aggregate JSON](crossed.json), `recent125` names the 125-proposal source of the first **100**. A failed slot contributes no delivered success or printed flag to the paired counts.
4. Calculate size using [non-spacer fields](../../src/document_ocr/synthesis/flow_v8/grammar.py#L129), up to 22, 23–32 or at least 33. A repeat flag means a second page-number, shipped-on-board or carrier-receipt compartment. A duplicated heading means identical letters and digits, ignoring case, spacing and punctuation, printed on different occurrences of the same role, with at least one letter. A repeated heading can be legitimate.

| Measure | Current | Depth | Local |
|---|---:|---:|---:|
| Bundles constructed out of 125 | 125 | 125 | 124 |
| Available blank fronts in first 100 | 100 | 100 | 99 |
| Correct count range in first 100 | 69 | 100 | 99 |
| Correct count range in 85 learned requests | 54 | 85 | 84 |
| Distinct ordered role lists | 91 | 97 | 96 |
| Repeated page number, on-board stamp or carrier receipt | 11 | 19 | 21 |
| Same-role repeated printed heading | 43 | 50 | 52 |
| Right size and none of the three structural flags | 62 | 81 | 78 |
| Right size and no repeated heading | 43 | 50 | 47 |
| Has delivery-agent compartment | 22 | 35 | 34 |
| Overlap pairs over legacy threshold | 0 | 0 | 0 |
| Stepped right walls on eligible full-ruled pairs | 3/74 | 0/74 | 0/74 |
| Explicitly scaled lines below 70% | 1/4,590 | 4/4,582 | 1/4,560 |
| Wrong or shortened cargo heading through the adapter | 21 | 20 | 23 |
| Of these, spanning banner present | 20 | 20 | 23 |
| Within .005 of Letter proportions | 1 | 0 | 0 |

Depth adds 31 correctly sized forms. The stricter descriptive intersection of right size and no repeated heading gains 23 and loses 16. The three-role flag appears on 15 new covers and disappears on seven. This is useful control with a composition trade-off. Neither intersection is a proposed pass threshold. The preceding 150-request experiment saw the same direction. Do not rank geometry checkpoints by a single failed freight grid.

## Is edition reselection the explanation?

Only 25/100 Depth and 27/99 delivered Local covers retained the exact same profile as Current. This is expected with layout-based selection. I reproduced each printed page from its proposal using the cover path, then fixed that request's original Current profile in both candidate arms. This is a sensitivity test. Layout compatibility would need its own audit before using such assignments.

* Wording changed on 75 Depth and 72 Local covers relative to ordinary selection.
* Repeated-heading covers **rose** from 50 to 53 and 52 to 55. Original Current had 43. The new selector choices cannot explain away the excess. This experiment does not say that all such repeats are wrong.
* On the original 450, the [targeted purpose replay](functions.md) shows that the unchanged printer can deliver many different labels in those spaces when supplied with their distinct functions. The current purpose evidence is insufficient to automate that semantic decision for all families.

## A real exclusion, localized to the reservation

Request 097 took the learned path. Local selected round zero, medium density, four cargo columns, with zero hard objections and zero soft warnings. Depth selected round one with medium density and five cargo columns. The selected forms are different. The exception occurred after selection.

The Local monetary grid had **134.397 pt** available for charge description, basis, rate, prepaid and collect. [The width guard](../../src/document_ocr/synthesis/flow_v8/table_delivery.py#L390) required **140.110 pt** for a six-row sizing input even after reclaiming padding. The same geometry passed the header-only call with an empty body. Both the selected and control profiles failed with the sizing input. Keeping the failing edition and using the other selected layouts passed with the same five monetary functions, at 358.866 pt for Depth and 541.743 pt for Current. [Evidence](edition-control.json)

A valid blank can be too narrow for a particular writing demand. Record the supported capacity of the blank and the required capacity of an intended product. A declared minimum that cannot fit should reject the proposal before selection. A specific shipment outside a supported envelope belongs in matching or continuation. The existing [case builder](../../scripts/clerk_v2_stage23_certify.py#L514) catches exceptions and can replace the missing case from spare proposals. Preserve the refusal and the pre-replacement denominator. There is no evidence here of a geometry-training failure specific to Local.

## Static language after the new wiring

I reused the [fixed-role test](words.md) with no fitting on these outputs. The score uses only the permitted generic-word sets printed on a fixed list of roles. Every specified role must occur exactly once and carry text. Validation is the same real source population in each comparison. Intervals below resample real isolation groups and synthetic profiles. The Current OCR check requires exact recovery of the letters inside each field after normalization. The scoring vocabulary still uses word boundaries, so matching concatenated letters can leave a small score difference.

| Word-set separability, .5 means equal ranking | Eligible real | Current vector | Current OCR | Depth vector | Local vector |
|---|---:|---:|---:|---:|---:|
| Loading and discharge | 47 | .505 | .505 | .500 | .505 |
| Shipper, consignee, notify | 45 | .778 | .775 | .760 | .772 |
| Combined vessel/voyage | 43 | .885 | .885 | .849 | .843 |
| Party triplet and combined vessel/voyage | 31 | .938 | .938 | .928 | .930 |

The Current quartet uses 51 generated covers from 50 profiles and 31 real fronts from 16 isolation groups. The vector 95% resampling range was .811–.999. The voyage stem occurs on 48/51. The port pair is a useful negative control. This evidence localizes a language difference. It cannot certify all untested roles, establish a universal cutoff or estimate extractor performance. No OCR was required for the two new alternatives. Current is the only one bound to the existing combined manifests.

## Actual physical and text checks

I reran the [legacy G2 arithmetic](../r38-layer1-qualification/bars.md) on the actual emitted covers. The other panel's Release, Depth and Local had zero overlaps, 3/111, 3/111 and 3/112 stepped pairs and 1/7,045, 4/7,115 and 4/7,181 explicitly scaled lines under 70%. All pass the zero, under 5% and under 2% rules. Current also passes at 4.05% stepped pairs. One additional stepped pair at that denominator would exceed 5%. A physical pass is a property of the sample and measurement.

The original 450 plus Current contain 1,215 blank pages. I reran the page validator with text overlaps and horizontal ink bounds enabled on all of them. I checked 55,906 static lines and 25,894 native blank OCR regions against the legacy prohibited-brand, replacement-character pattern and banned-cue detectors, with no hits. I included an ungated brand test and checked surrender expressions on sea waybills. Separately, on each page I searched the joined alphanumeric text for the assigned bill and booking numbers, shipper name and address line and vessel name when at least eight normalized characters. There were 5,190 applicable field-page comparisons with no exact hits. These are limited screens. They omit short values, fuzzy matches and intended issuer printing. They cannot rule out indirect availability cues, such as [the contact effect](separation.md).

The same [revised bank](../r38-stationery-fixes-2026-12-27.md#L113) retains its prior G7 result. Neither filled text nor attachment counts enter this blank decision. Differences between a customer's blank, a source-derived reconstruction, and print recovered from an issued bill are detailed in [reference controls](reference.md).

## Paper intervention

[Reference evidence](reference.md) shows two strong paper modes and their absence or dilution in generated packets. I replayed every original front holding normalized regions, edition, seed and writer inputs fixed, replacing only the common paper ratio with 210/297 or 17/22 on the packet and all its sheets. I generated and checked the front through the same last rerender, including physical invariants, the ink validator and PDF production. Width stays at 595.28 pt. This is a ratio experiment only.

| Fully equal per-region words after whitespace normalization | Current | Release | Depth | Local |
|---|---:|---:|---:|---:|
| A4 proportions | 79/100 | 120/150 | 116/150 | 111/150 |
| Letter proportions | 23/100 | 29/150 | 28/150 | 31/150 |
| Letter proportions with fewer total whitespace-separated words | 60/100 | 90/150 | 94/150 | 96/150 |

Every one of 1,100 trials passed the physical checks. Legal prose was the most frequent source of changed wording. The current runtime can express the proportions. Forcing a ratio onto an existing normalized design can change a large share of its print. Sample or condition the sheet family before fitting and reserve the intended material before issuance. Word-count reductions include alternative wording and do not alone prove harmful omissions. [Results](paper.json)

## How to reproduce and verify

The private directory `~/.local/share/documentparsing/checkpoints/r38-blank-form-audit` contains the following diagnostics. The working directory is the project root. Private pickles are local trusted inputs and include scenario data. Keep them out of source control. Use fresh output roots and registries.

| Step | Driver and receipt | Wall / reported peak RSS |
|---|---|---:|
| Recreate active setup in isolation | `recent.py` and `recent.log`, through the case builder's proposal phase and v5 validation | 77.32 s / 1,472,608 KiB |
| Hash replay and unfilled rasters | `bind.py` and `bind2.log`, five workers | 29.33 s / 951,976 KiB |
| New blank OCR | Prior private `live.sh recentblank` with current private output root and two GPU workers, `recentblank.ocr` | 64.10 s / 3,669,956 KiB |
| Experimental substitutions | `challenger.py` imports the previous private `study.py` with `ARM` set to `depth` then `local` | 40.01 / 44.51 s, 1,476,916 / 1,513,792 KiB |
| Crossed summaries | `compare.py` and `industry.py`, membership explicitly audited for 097 | 3.74 / 3.66 s |
| Other checks | `current.py`, `currentocr.py`, `gcheck.py`, `paper.py`, `gallery.py` and `gallery.cjs` | Independent diagnostics |

Use the same Python environment as [the original matched panel](../r38-layer1-qualification/panel.md), one numerical thread and the frozen model files. The OCR interpreter is the project Paddle environment. Timings are separate runs with different tracing and warm-up. They are neither benchmarks of alternative weights nor aggregate GPU or worker memory. All source experiments were isolated processes. The product, training data and model checkpoints are unchanged.
