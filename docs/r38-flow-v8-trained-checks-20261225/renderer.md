# Writer and ink checks on the final 1,488

[Back to the trained V8 review](../r38-flow-v8-trained-system-review-2026-12-25.md). Replay paths use the [local audit archive](replay.md).

I matched all 1,488 records in `artifacts/flow_v8/stage3_r35_1488/flow_v8_r35_train.jsonl` (SHA-256 `69660758aa68250bd68da0f26492b0950fa714aa351c274676eb51b4a62e4a57`) to `generated_manifest.jsonl` by document ID, page index and dimensions. The 2,306 pages comprise 1,488 covers, 479 riders and 339 legal sheets.

## Archived evidence

* Original target strings found intact within one OCR region, uppercased and stripped of nonalphanumerics, were 1,467/1,467 bill numbers, 767/767 bookings and 4,577/4,577 equipment identifiers. Respectively 22, 29 and 955 appeared only on later pages. Full carrier names matched native-order concatenated regions on 1,433/1,452 covers and 1,436 packets. The remaining 16 had all individual words somewhere. No ownership inference follows. The Dec 24 audit used assigned slots on fixed fixtures. Today's accepted-only results include overflow and OCR selection, with 118 documents rejected out of 1,606 visited. They cannot establish a causal accuracy gain.
* 1,358 records report overflow mentions, including planned rider appearances. Only 79 added an overflow rider. 343/479 riders lack any nonempty OCR center between 40% and 80% of page height. 283 have no target equipment ID. I inspected every matching `gallery/` image (15 packets, 28 pages, multipage-biased). Some cargo grids carry only contact or administrative notes. Median area with green channel below 150 was 3.74% on 15 covers and 0.89% on 10 riders. Covers also show repeated logo words, legal snippets and detached rules. 204/1,452 named covers repeat the full normalized name in their top quarter, including legitimate logo/header combinations.
* Three visually confirmed crossings of vertical lines occur on gallery covers ending 00004, 00020 and 00023. OCR still retained the affected logo word on 00004 and both other domain endings. These are print defects with plausible OCR risk. No rejected-record cause is established.

## Current code probes

The build uses `scripts/build_flow_v8_stage3_dataset.py` and `src/document_ocr/synthesis/flow_v8/{packets,clerk,renderer}.py`. Some source timestamps postdate the archive. Original blank/vector specs and page hashes were unavailable.

* Replaying the measured 00004 brand cell at 215 dpi passes strict geometry. Estimated right bound is x=1160, wall x=1168, raster x=1175 exactly as archived. Moving the wall ±1 px preserves the seven-pixel overrun. `vector_pdf/_font_widths.py` scales Helvetica estimates by .97 for Times-Bold. Layout and validation share that estimate. In this fixed 275-pixel cell 100/1,452 short names crossed by at least one pixel with Times-Bold, 54 by at least three. Helvetica-Bold yielded zero. At 400 pixels results were 83 and zero. These are controlled stresses.
* Changing bill, reference, parties and ports at fixed carrier and seed preserved 32/32 fixture blanks with a 125×50 pt brand slot. Document-seeded style still varies across packets. Of 58 recurring exact case-sensitive names, 57 select different font pairs and all 58 select multiple accents. Logos are text. Clerking uses thin or absent rules.
* With only a 42×12 pt brand slot for a fictional 22-character name, 32/32 fixtures report conservation while emitting no name. At 42×16 pt all emit it. `renderer.py:1872` returns on failed fit. `clerk.py:1772` still records a matching short name, suppressing the fallback at 2218 and satisfying the mention audit at 2499. Historical incidence is unknown.

## Reproduction

Run from the repository root with CPU affinity and one thread as set inside the probes. The private directory is `/tmp/dec25v8/renderer`. No OCR rerun is needed.

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=$PWD:$PWD/src
T=/tmp/dec25v8/renderer
for n in aggregate gallery verify; do ~/.local/share/venvs/documentparsing-synth/bin/python -B "$T/$n.py"; done
environments/paddle-ocr/.venv/bin/python -B "$T/near.py"
for n in render stress blanks; do ~/.local/share/venvs/documentparsing-train/bin/python -B "$T/$n.py"; done
```
