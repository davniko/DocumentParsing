# Original empty forms in the expansion pool

28 December 2026 · [Recount and checksums](source.json) · [Earlier selection](../r37-generator-source-selection-2026-12-22.md) · [Reference audit and aliases](../r38-blank-form-audit/reference.md)

**Two distinct, readable ordinary ocean fronts are empty enough for local design checks. A third is useful for a special mixed-mode check. Zero are approved as reusable training plates.** These observations cannot establish the prevalence of a design. The 158-file initial screen and the 27 fixed-print pages are both much broader than this category.

## Direct inspection

I inspected all eight original form candidates against the page rasters, original file digests, OCR observations, PDF objects where available and subsequent dispositions. The aliases match the earlier reference audit. “Empty” here means no apparent shipment-specific entries on the face. Static issuer text, copy status and pagination can remain. No images, corporate names or contact data accompany this report.

| Source | What the original shows | Defensible use under the recorded restrictions |
|---|---|---|
| A, upstream | Empty ordinary ocean face. Open party fields, separate cargo and charge grids, printed copy designation, issuer and address. Two-page source. | Front geometry, layered headings and available space. Only the front is selected. |
| D, local | Empty ordinary ocean face. Large ruled cargo area, spanning disclaimer, separate charge table and execution cells. One-page source. | Front geometry and group ownership. No proof of a complete multipage family. |
| E, local | Empty bill with a shared sea/air transport slot, net and gross columns, execution fields and a printed page count. | Mixed-mode structure check. Keep outside ordinary ocean frequency estimates. |
| B, upstream | Specialized marine form with billing, weight and temperature controls. A visible zero remains in the total. The PDF has a raster image, no text beyond whitespace and no form widgets. | Inspect the unusual grid separately. A zero may be a calculated default or entered data. It cannot safely be treated as static or evidence of an empty shipment. |
| C, upstream | Charter-party specimen, option boxes and diagonal sample mark. | Special-purpose layout only. Exclude its watermark and specimen treatment from ordinary controls. |
| Three exclusions | A watermarked D variant, a small fragmented ocean-form image and a tiny overprinted charter sample. | Keep excluded. The small candidates have only five and six OCR lines. |

All eight page images have different hashes. The D pair nevertheless has **120 identical PDF path operations in order**, comparing move, line, curve, rectangle, close and stroke operators with their arguments on the first pages. Visual inspection confirms the same structure with different overprinting. A and D have extractable text and drawing commands but neither contains fillable widgets. Reconstruct writable space from geometry and label relationships. A text layer alone cannot locate all spans or identify the issuer-safe parts.

## Did other blanks get lost?

1. Among 1,924 expansion sources, 158 initially entered `possible_form_only`. After recovery, 132 were test/specimen, 14 test-network holds, six other/terms and six blank-form reviews. [Resolution](../r37-generator-resolution-2026-12-22.md) retained those six for further examination **plus two from the test/specimen route**. [Selection](../r37-generator-source-selection-2026-12-22.md#fixed-print-and-continuation-roles) retained five of the eight for visible print only.
2. I broadened the recheck to every page in those 158 files and every expansion page originally flagged B. Their union has 210 pages from 173 files. I verified the stored OCR and raster digests, screened OCR and reader notes and checked the remaining 202 page thumbnails visually. Sparse or unusual layouts received closer inspection. Apparent alternatives included populated specimens with large unused cargo space, a draft with entered quantities, attachments, non-bill forms, legal text and test pages. I found no additional convincing clean ordinary ocean front. This is a thumbnail screen with targeted enlargement. It cannot establish recall over the other expansion pages or the full 4,178-file inventory.
3. Separately, the structural reference queue had 25 sources. Four of six historical, ten of eleven withheld and five of eight nominal blanks survived, yielding 25 selected pages. Two pages of a damaged reprint bring the fixed-print manifest to 27 pages from 20 sources. The other sources include populated drafts and specimens. One inspected continuation had a largely empty grid but a shipment-specific bill reference and populated totals. Its five-column grid is useful as a structural observation. Copying that page would leak shipment content.

## Isolation and reproduction

All 27 manifest entries use `visible_print_only`. All training, unmasked training, Clerk, caption reuse, packet inheritance, transfer and unseen evaluation flags are false. One fixed-print page outside the five is benchmark-blocked. The five retained single-front observations have distinct isolation groups, no benchmark or prior-reader block, no common Stage C training or validation group and no common projected Clerk source or isolation group. These are source-isolation checks. They do not prove an unseen design, license a logo or authorize reuse. Preserve these as held diagnostic references. Design fictional forms independently and qualify their role/shape relationships against these limited observations.

Local inputs are `data/corpora/r37-generator-rebuild-20261222` under `recovery/{sources,pages}.jsonl`, `resolution/forms.jsonl`, `quality/reference_only.jsonl` and `selection/{references,sources,expansion_pages}.jsonl`. Join on source hash and zero-based original page index with `data/corpora/r38-flow-v7-20261223/dataset-12823/manifest.jsonl`. Check groups against `artifacts/flow_v8/dataset_r38_stage_c` and `data/corpora/clerk_v2_reverse_kie_260/projected_splits.jsonl`. The private checkpoint `r38-bank/source` contains `meta.py`, `screen.py`, `view.py`, `pdf.py` and `report.py`. The last step took 2.64 seconds and peaked at 484,148 KiB. No new external reads or changes to corpus approvals.

For the local scripts, set `D` and `O` to the two corpus roots above, `C` to the compiled Stage C directory and `Z` to the private checkpoint. Use the existing synthesis Python environment with pypdf. Rebuild `screen.json` and `pdf.json` before the report. The temporary, private FFmpeg thumbnails were removed after review. Four checks in `test_source.py` verified the population, duplicate geometry, approval flags, isolation and report links.
