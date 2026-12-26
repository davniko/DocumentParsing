# Phase 3 geometry preflight, 25 December

[Back to the independent review](../r38-flow-v8-phase2-independent-review-2026-12-25.md) · [Local replay guide](replay.md)

**Tighter cuts are worth testing. Five selected trees fail the current grammar and a page-level count hides substitutions of affected OCR lines.** All measurements below are CPU replays on the existing training and internal validation splits, with no training or production changes. Module references are under `src/document_ocr/synthesis/flow_v8/`.

## Compiler

The four-tier probe in `scratch/probe_compiler_cascade.py:23–97` reproduces exactly on the 3,299 previously compiled pages. With stored rounded boxes, mean per-page IoU rises from .944906 to .985690 and pages with every side within .003 rise from 374 to 2,847. On 1,595 faces these counts are 73 and 1,269. The experiment retains the previous tree when needed. It fixes the page set, leaf inventory and overlays. Five new trees have 25–28 siblings including one validation face, beyond the limit of 24. All pass the 128-node screen. I encoded each proposed record and used the actual syntax checker (`grammar.py:32–33,594–605`).

I repeated this at original precision with own-page V2 coordinate overrides. Reconstructed incumbent trees agree within 1e-7. The cascade uses cut tolerance and minimum spacer pairs .003/.003, .006/.006, .009/.010, .012/.014 with existing .015 trimming (`compiler.py:1133–1177`), first candidate preserving page mean IoU and maximum displacement within 1e-6.

| Selection | IoU | Strict pages | Strict faces | Newly escaped centers | Issued sides >1 px | Strong sides >1 px |
|---|---:|---:|---:|---:|---:|---:|
| Current | .94491 | 375 | 73 | 774 | 33013 | 32046 |
| Cascade | .98566 | 2859 | 1275 | 62 | 15255 | 16231 |
| Plus syntax and center identity | .98514 | 2843 | 1263 | 55 | 15349 | 16420 |
| Plus individual side and envelope protection | .97948 | 2521 | 990 | 190 | 19301 | 19460 |

A newly escaped center is an assigned OCR line center previously inside the source box. The cascade newly excludes individual centers relative to incumbent on 25 pages. Preventing increases in the count of excluded centers still allows this on nine. Protecting center identity and syntax alone allows newly displaced issued sides on 234 pages and newly protruding envelopes on 242. The last row forbids adding any affected side above one deskewed pixel, any newly protruding previously contained OCR envelope, or any directional protrusion increase above .003 relative to source, compared as sets to incumbent. Strong sides have paired raster or PDF and dark-band evidence. Witnesses can overlap. These thresholds still permit sub-threshold shifts. Original allocations and OCR ownership are evidence with uncertainty.

## Snap and frame

With exact source frames and float32 tree decoding, enabling outer absorption relative to existing interior snapping changes 1,240 incumbent and 2,353 unguarded tighter pages. On tighter targets IoU drops from .97663 to .96807, strict pages from 984 to 503 and issued-side shifts over one pixel rise from 27,764 to 33,259. Escaped centers improve from 91 to 90 and directional protrusion increases above .003 fall from 6,239 to 5,751. No penetration above 1.2e-7 occurred. This measures geometric fidelity on targets. The visual benefit on generated samples requires a separate test.

The universal guarantee in `tree_codec.py:414–429,491–578` exceeds the implementation. A synthetic near-edge parent within .00005 of the frame can expand through the neighboring thin leaf. Rescaling a nested subtree can shrink a .0121 leaf to .0118459 despite .012 minimum. Neither is evidence of frequent real defects.

With exact velocity and target-state sampling, the bottom clamp at .55 still produces zero derivative on 62 training and 14 validation pages versus zero of 3,223 controls. Worst coordinate error is .44 versus <4e-7 on controls (`flow_model.py:381,388,486–492,653,999`). Preserve feasible frames while enforcing bounds and ordering. The clamp extends short frames. It cannot alone explain early ends of rendered content. The Phase 2 comparison shares initial riders and legal pages and compares snapped generated covers against direct compiled covers (`scratch/run_phase2_benchmark.py:185–191,254–284`). It does not isolate a frame or snap effect.

Private replay from project root uses the training environment, CPU only, one thread and PYTHONPATH including root and src. Run `probe.py`, `report.py`, `loss.py` and `edge.py` in that order. `last.py` checks the pinned numerical scene and manifest. These controls do not establish extraction gains.

## Coverage beyond the original probe

The original 3,299 pages leave 461 of 3,760 eligible addresses outside the comparison. In a separate geometry-only replay, `extra.py` joins original proposals to same-address V2 grants, including orientation, checks the matching proposal digest where granted and uses the compiler's sidebar, overlap and contained-overlay rules. No other review inputs affect these coordinates. Eleven addresses lack usable regions. The current tolerances reproduce zero decompositions of the 450 stuck pages. At least one tighter pair yields a capped decomposition for **91 additional pages**, comprising 63 faces, 18 riders and 10 legal pages. All 91 first candidates satisfy depth and branch caps, 56 are within .003 on all sides and 359 pages remain stuck. The candidates are geometry opportunities. Full token, occupancy, ownership and grant validation and recomputation of isolation-group coverage remain outstanding.
