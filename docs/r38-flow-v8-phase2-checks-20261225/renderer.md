# Phase 2 writer and ink audit

[Back to the independent review](../r38-flow-v8-phase2-independent-review-2026-12-25.md) · [Local replay guide](replay.md)

I joined both sets of 168 manifests to their 582 raw OCR pages by document and checked page order and dimensions. The 160 accepted A packets and 156 B packets retained their raw OCR pages. I inspected all 34 images in the stratified gallery, including a rejected pair.

## What improved

* The old Times-Bold logo test went from 7 pixels outside the wall to 22 inside at 215 dpi with the current writer and branding. In the 42 × 12 point logo fixture, the full fictional carrier name now appears in filled vector text in 32 of 32 trials, previously zero. The clerk now checks emission success before recording a mention (`flow_v8/clerk.py:2431–2450`).
* I found no clear text crossing a vertical rule in the gallery. An independent raster screen also found none across 2,495 OCR regions. It tests lines at least 2% of page height, looking for dark pixels on both sides within an OCR box. Split or missed OCR and skew can evade this screen.

## What the zero count covers

`scratch/run_phase2_benchmark.py:102–155` checks matching owner right edges on covers at 144 dpi. Three of the 18 gallery covers contributed zero eligible lines. For a line whose assigned box fits, the pixel test runs only if its estimated bounds come within 0.3 point of the wall.

I replayed 166 named A identities in five centered cells, 100 to 200 points wide in 25-point steps, retaining each seed, font, accent and maximum size. I rendered text separately to measure the rightmost pixel below 110 gray and added the rule for the benchmark test. One of 475 Helvetica-Bold cases crossed, versus zero of 355 Times-Bold cases. At 200 points wide, item 131 crossed by 6 pixels at 144 dpi and 9 at its assigned 200 dpi. The estimator left a 2.8-point margin and the benchmark reported zero of two lines. The width is experimental. This establishes a false negative without attributing a crossing to the archived page. Helvetica-Bold still uses approximate fallbacks and a multiplier (`vector_pdf/_font_widths.py:276–307`).

## Layout and calibration

* Replaying B’s two selection queues matched all 168 style and aspect signatures. They use 93 compiled covers, 45 with a freight grid and 48 without. Seventy-five appear twice (`run_phase2_benchmark.py:188–194,255–279`).
* The accepted mean of per-cover median OCR heights was 0.834% of page height in A and 0.813% in B. The median of those medians was 0.825% and 0.796%. Among accepted riders, 33/61 A and 41/94 B had no nonempty OCR center below mid-page. A0006 and A0010 show administrative blocks under cargo headings.
* An extra page caption immediately before the complete correct count appears in normalized cover OCR on 36/160 A and 1/156 B. A0003 and A0006 visibly repeat the label. Static captions and deferred counters can both supply it (`renderer.py:195`, `clerk.py:2728–2828,3318–3358`).
* I tested the proposed size increase on all 43 B single covers with no planned rider or legal page. Baseline metadata and conservation counts matched all 43, and B0000 reproduced the archived pixels. I raised caption nominal and maximum sizes and party, ordinary entry, cargo and legal nominal sizes together. At +0.5 point, 2/43 requested a new rider. At +1 point, 4/43 did. Among the 39 remaining single covers, the mean change in median vector font size was +0.59 point. The probe stopped at each rider request. It measures reflow only. Check pagination and retained captions alongside OCR before widening the settings.

Private single-core probes in `/tmp/dec25v8new/renderer` include `cover.py`, `gallery.py`, `blanks.py`, `render.py`, `current.py` and `shapecheck.py`. Inputs are the Phase 2 benchmark JSONL files, gallery, compiled validation layouts and earlier logo fixture. No OCR rerun or model inference.
