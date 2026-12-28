# Independent blank references and limits of the evidence

**28 December 2026.** The inventory supports two useful ordinary ocean-form comparisons and one multimodal comparison. None has approval as an unseen evaluation case. They are useful local checks on what exists, too few to establish real-world frequencies or certify a generator. A stronger, separate finding is that an observed page proportion occurring in 51 training groups is missing in all three sets of generated covers.

## What counts as a blank here

I reconciled the [source selection](../r37-generator-source-selection-2026-12-22.md), [final resolution](../r37-generator-resolution-2026-12-22.md), selected page fingerprints, review routes and R38 dataset-12823 permissions. Counts below are sources unless specified.

* The 25 potential structural references comprised six historical, eleven withheld and eight nominal blanks. Four, ten and five respectively survived, totalling 19 sources and 25 pages. The three rejected blanks included a watermarked duplicate and two very small or blurred documents. One further damaged reprint contributes two pages. This explains the 27 fixed-print pages from 20 sources. Treating 27 pages as 27 genuine blank bills would include populated and restricted material.
* All 27 remain held, with only visible print in scope. The five retained nominal blanks each have one page and distinct isolation IDs. All five cleared the checks for benchmark and prior-reader blocks and share no Stage C train or validation isolation group. None has training, Clerk or unseen evaluation approval. The comparisons here are restricted to anonymous diagnostic measurements of visible print. I excluded the other sources, including a benchmark-blocked reference. No caption, image or source identifier is published or added to a pool.
* Three earlier BLC manifests (2,386, 2,174 and 2,164 entries) and two Paddle selections (1,918 and 706) collapse to 3,005 original-source hashes. All occur in the 4,178-source inventory when clipped files are joined using the original-source hash. Only two of the five retained blanks occur there. This check found no additional independent archive. Previously rejected or misclassified files could still contain other forms.

I checked anonymized diagrams of long rules and OCR box positions against the earlier dispositions. The two questionable pages contributed rule diagrams only. The letters below are local audit aliases.

| Case | Visible structure | Scope here |
|---|---|---|
| A | Half-open left stack, divided body and small footer grid | Ordinary ocean comparator |
| B | Dense middle grid, prefilled total flagged in review | Exclude from blank print comparisons |
| C | Charter specimen with watermark and upper ruled panel | Exclude from blank print comparisons |
| D | Tall side rules, through columns and dense lower grid with cargo and freight | Ordinary ocean comparator |
| E | Combined vessel and aircraft treatment, separate on-board date box, compact text | Multimodal sensitivity check only |

## What the actual output covers

For reproducibility, the [qualification panel](../r38-layer1-readiness-2026-12-28.md) supplies 150 aligned requests per arm. Release uses v8.3, depth uses count-and-depth topology with v8.3 geometry and local substitutes locally pretrained geometry. I checked the 150 distinct document keys per arm, blank PNG hashes against OCR manifests and image dimensions. These archived blank PNGs reflect the earlier writer's finalized stationery. They test what made it into a rendered blank. They do not isolate pre-Clerk sampling, and three runs on the same requests do not give 450 independent trials.

### The missing page proportion has broader support

A is 1,654 × 2,339 and D is 1,700 × 2,200. I compared width divided by height, without assuming physical paper size or DPI. I counted front rows in v8.3 and Stage C train and validation files, which gave identical marginals, and actual PNG ratios. Each cell reports counts within absolute tolerance 0.001 and 0.005 respectively. The narrower interval tolerates ordinary raster rounding and the wider tests sensitivity.

| Ratio | Train / 1,564 | Validation / 94 | Release / 150 | Depth / 150 | Local / 150 |
|---|---:|---:|---:|---:|---:|
| 17/22 (Letter proportions) | 189 / 190 | 4 / 4 | 0 / 0 | 0 / 0 | 0 / 0 |
| 210/297 (A4 proportions) | 1,241 / 1,276 | 84 / 87 | 18 / 64 | 15 / 67 | 13 / 58 |

At the tighter tolerance the respective modes span 51 and 212 training isolation groups, with 12.6% and 74.2% of normalized front cluster sampling weight. Four validation groups contain the first ratio. Maximum generated ratios were 0.74270, 0.75733 and 0.76327. The second mode has nearby outputs but much less exact concentration. At a fixed page width a ratio error changes available height and can affect fit.

I joined the 450 saved packets by request to their blank rasters. All packet and cover ratios matched exactly. Maximum packet-to-PNG absolute differences were 0.000188, 0.000188 and 0.000201 or less. Packet ratios peaked at 0.74279, 0.75716 and 0.76307. Zero of the 450 sampled packets had Letter proportions even at the wider tolerance. This gap already exists before the writer draws the blank.

[Training](../../src/document_ocr/synthesis/flow_v8/trainer.py#L423) encodes the ratio as a continuous global target. [Flow decoding](../../src/document_ocr/synthesis/flow_v8/flow_model.py#L1032) can represent both proportions. [Packet assembly](../../src/document_ocr/synthesis/flow_v8/packets.py#L1151) uses the cover and [rendering](../../src/document_ocr/synthesis/flow_v8/clerk.py#L4643) consumes aspect. Compare proposal, selection and compilation with the same requests before attributing the compression to model training. A useful intervention would condition geometry on a paper family plus a residual estimated from training, retaining irregular sizes. Pair by tree and noise and score fit, field inventory and rule alignment. Resizing finished images would conceal changes in physical fit.

### Vertical rules

I converted each raster to grayscale, resized proportionally to 1,000 pixels wide with area interpolation, then opened a dark-pixel mask along each axis. I retained eight-connected components spanning at least the opening length with perpendicular thickness below 1% of the cross-axis. The sum of vertical bounding spans divided by page height measures visible long-rule coverage. A through rule can contribute far more than a short local divider.

| Minimum span | Grayscale below | D in page heights | Maximum across all three arms |
|---|---:|---:|---:|
| 4% | 135 | 4.478 | 3.198 |
| 8% | 135 | 4.371 | 2.962 |
| 4% | 200 | 4.507 | 3.524 |
| 8% | 200 | 4.396 | 3.210 |

At 4% and 200, A reached 2.624 and E 2.095, against arm medians of 2.364, 2.341 and 2.355. D's horizontal coverage of 16.499 page widths was reached by 4, 11 and 10 outputs respectively. The unusual vertical composition warrants checking long side rules and aligned dividers across adjacent bands. Comparing planned and painted segments would separate missing topology from interrupted painting. Ink, antialiasing and broken lines affect this detector. One example establishes existence and cannot justify a minimum line quota.

### Visible wording and typography

I used cached native OCR, counted nonempty regions, summed stripped character lengths and counted ASCII parentheses individually, including unpaired glyphs. Lowercase share counts regions with at least one lowercase character. Generated values are medians.

| Case | Regions | Characters | Parentheses | Regions containing parentheses | Lowercase share |
|---|---:|---:|---:|---:|---:|
| A | 59 | 1,929 | 18 | 8 | 0/59 |
| D | 60 | 1,991 | 22 | 11 | 32/60 |
| E | 48 | 756 | 14 | 7 | 47/48 |
| Release | 48 | 1,828 | 4 | 2 | 91% |
| Depth | 48 | 1,970.5 | 4 | 2 | 92% |
| Local | 49 | 1,967.5 | 4 | 2 | 91% |

All three arms peaked at 14 glyphs and seven affected regions. Only 0, 1 and 2 outputs reached A's 9.33 glyphs per thousand characters. D has six regions centered in the upper half containing both opening and closing parentheses. Only 0, 0 and 1 outputs reached six. No output had A's all-uppercase pattern. These observations motivate checking how whole families phrase qualifications and coordinate casing across the page, without adding punctuation mechanically. Comparable text lengths can hide very different conventions. OCR itself may alter casing, punctuation and segmentation. D also had four repeated regions after lowercasing, keeping only ASCII letters and ignoring strings shorter than four letters. A and E had zero and synthetic medians were one. A global duplicate-string ban would reject some real stationery. Check function and position before declaring duplication erroneous.

## The separate Clerk projection is a different control

The [projection code](../../src/document_ocr/synthesis/flow_v8/clerk_v2/real_projector.py#L562) reconstructs from observations of filled documents and includes [border handling](../../src/document_ocr/synthesis/flow_v8/clerk_v2/real_projector.py#L250). I matched all 260 first logical page references by original source, page index and raster digest. They comprised 259 covers and one hybrid. I recomputed page keys following the [stationery builder](../../scripts/build_flow_v8_stationery_evidence.py#L38) and checked isolation separately. Both Stage B and C gave these overlaps. Columns count cases matching each split independently.

| Projected subset | Total | Exact front train / validation | Isolation group train / validation |
|---|---:|---:|---:|
| Projected | 260 | 186 / 39 | 207 / 42 |
| Final | 251 | 178 / 39 | 198 / 42 |
| Clerk unseen-carrier test | 77 | 55 / 15 | 59 / 15 |
| With recall ≥ 0.85 | 58 | 40 / 13 | 43 / 13 |
| [Default ordered sample](../../scripts/clerk_v2_stage23_certify.py#L738) | 40 | 26 / 11 | 27 / 11 |

An unseen carrier for the Clerk can have supplied training geometry to the generator. This says nothing adverse about the Clerk's own split. These reconstructions are valuable for within-page controls. Their provenance and overlap preclude counting them as independent unseen genuine blanks. A defensible direct certification would require separately cleared blank forms sampled by family and paper proportions, isolated before fitting or tuning. Meanwhile use the broader held-out geometric and visible-print evidence for population estimates, and keep the individual examples above as diagnostic challenges.
