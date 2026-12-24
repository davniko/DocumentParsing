# Historical equipment ownership audit

**Only one historical multi-owner bill in this panel has both separate tare and seal passes and explicit kilogram evidence.** It has four owners. Its second list reverses two positions, so aligning by row number would swap two associations. All three reviews identify the structural seal slots and agree with the historical seal labels. The bill does not explicitly caption those slots. The other multi-owner bill has a seal heading, but all four tares are identical and unitless.

The results justify a controlled challenge for associating multiple printed statements with one owner. They provide very limited support for estimating real-world transfer. No serving behavior or training targets were changed.

## Scope and reproducibility

This folder is private. Do not copy the OCR, identifiers, reader answers, packet manifest or per-case records to a public report. The blind inputs are only the 31 text files in `packets/`. Each P header supplies the page dimensions. Each P/R reference identifies a zero-based native OCR page and region, followed by its pixel box and JSON-escaped text. The visual evidence is native OCR geometry and text. No original PDF pixels were inspected.

The script uses the historical train-only loader from the earlier private audit. Only the 140 unblocked historical training cases linked to generator training sources were eligible. Reviewing all documents containing a standalone TARE marker or a repeated normalized equipment-shaped candidate yielded 31 bills, 57 pages and 30 lineage groups. This includes all 12 historical bills with a repeated target ID and all five multi-owner repeats. Selection allows repeated lookalikes that fail their check digit. This is a challenge panel.

Two other readers independently received the OCR packets alone. My analyst review used geometric grouping and manual evidence references after earlier aggregate diagnostics. I froze those associations before comparing them to the two blind panels and historical targets. This review is corroboration. It should not be counted as a third fully blind reading. The frozen automatic reader is separately pinned. See `criteria.md` for the evaluation definitions used before comparing the responses.

Run from the checkout root in the existing local synthesis environment.

```bash
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=.:src:scripts:artifacts/r37-production-20261220/loop-coverage
P="$HOME/.local/share/venvs/documentparsing-synth/bin/python"
d=artifacts/r37-production-20261220/real-links
"$P" "$d/prepare.py"
"$P" "$d/analyst.py"
"$P" "$d/verify.py"
"$P" "$d/contrast.py"
"$P" -m pytest -p no:cacheprovider -q "$d/test_review.py"
"$P" -m ruff check --no-cache "$d"/*.py
```

The two reader files are immutable inputs to the comparison. The analyst script materializes manually selected evidence by native references and literal spans. The two machine-readable aggregate reports are `agreement.json` and `contrast.json`. Set comparisons use left size, right size and intersection. Omitted count keys mean zero. Groups overlap. All JSON files reproduced byte-for-byte on the second run. Six tests and lint passed. CPU elapsed times were 2.28 seconds to verify and prepare the packets, 0.70 to materialize the analyst review, 2.07 to compare and 0.78 to run the supplement. Peak measured resident memory across stages was 62,004 KiB.

## Reconciliation

The two blind readers agree on 60 candidate owners with 104 mentions and all 45 proposed tare numbers and unit statuses. One includes 60 seal assignments and the other 54. The analyst withholds one malformed candidate plus its fields and one zero tare placeholder. This leaves 59 historically listed owners with 103 mentions, 43 supported nonzero tare numbers and 53 seals with three-way agreement at a shared OCR value region. Historical labels cover owner and seal information. They contain no tare field.

| Reviewed scope | Bills | Owners | Common owner-seal pairs | Common owner-tare pairs | Explicit kg | Both recovered by frozen reader |
|---|---:|---:|---:|---:|---:|---:|
| All selected | 31 | 59 | 53 | 43 | 10 | 23 |
| Any repeated owner | 12 | 25 | 20 | 11 | 7 | 6 |
| Entire multi-owner list repeated | 5 | 18 | 12 | 8 | 4 | 6 |
| Separate ID-bearing tare and seal statements for every owner | 3 | 9 | 9 | 9 | 5 | 6 |
| Above, multiple owners | 2 | 8 | 8 | 8 | 4 | 6 |
| Above, explicit kilograms | 1 | 4 | 4 | 4 | 4 | 4 |

Of the 43 joint owners, 40 have direct row or stack evidence including nine with explicit kg. Two depend on singleton footer scope. One uses a singleton row mass equal to the labeled total tare. The explicit-kg count includes this last case. A structural seal inference is weaker than a printed role caption even where all readers and historical labels agree.

The automatic reader recovered 59/59 historical IDs, 99/103 mentions, 47/59 historical owner-seal pairs and 26/43 supported positive tare numbers, with zero extra values against those reference sets. Each recovered pair cites a region also identified by the analyst. Relative to the three-way intersection, it recovered 41/53 seals and 26/43 tares with at least one common value region. Nineteen of those recovered tare numbers lack a direct kg unit. The automatic reader's kilogram field name does not establish a unit. Four of the 21 complete positive bills have all joint assignments recovered. The reader has important abstentions even where individual emitted links are correct.

## Difficult cases

- Case 10 has four explicit kg tares at P0R54–57. The second pass at P0R60, 62, 64 and 66 follows a different order. The container order follows the tare pass. The placement order follows the seal and cargo pass. Three different tare numbers occur. The automatic reader recovers all four joint associations.
- Case 19 has four unitless tares at P0R56–59 and seal evidence at P0R62, 64, 66 and 68 under P0R40. Two ID strings touch the TARE marker without a separator. The automatic reader misses those mentions and two of four tares, while recovering all four seals. Exchanging equal values would test no assignment.
- Case 25 supplies one separate kg tare and a structural seal at P0R72 and P0R75. The seal contains mixed digits and letters outside the automatic pattern.
- Cases 03 and 28 show load or package allocations on repeated IDs. Neither establishes tare. Case 02 repeats six IDs on four near-matching pages. The six uncaptioned numeric tokens immediately below the owners match historical seal values. One reviewer withheld all six.
- Case 06 has an OCR-shaped row below the container, seal and tare headers, but the ID token at P0R149 has three letters and eight digits. Both reviewers recorded the printed candidate. No canonical ID is established. The historical target has no owner. Case 07 prints zero beneath the tare header and leaves the seal column blank.
- Case 12 has an extra valid-looking owner named in an attachment. The declared owner carries the structured evidence, including two seal values. No additional cargo owner was inferred from the letter. Case 26 continues an aligned table onto a page without repeating the detailed column headings. Cases 18, 21, 22 and 24 have ambiguous OCR unit strings. No unit was repaired.

## Controls

On fixed OCR, the label-level test compares the frozen reader to both the true and swapped two-owner assignment. Among owners with common joint evidence, 49/61 seal swaps and 33/43 informative numeric tare swaps resolve in favor of the original. The remaining 12 seal and 10 tare comparisons have missing predictions. No swapped pair is chosen. Eighteen equal-valued tare comparisons were excluded. These pairs overlap and are not independent samples.

The exploratory supplement swaps the two equal-width value substrings in memory while fixing all OCR boxes, other text and owner identities. It includes every informative comparison in the two fully complementary multi-owner bills. The reader changes exactly the intended assignments for 12/12 seal and 5/5 numeric tare interventions. All seven remaining tare swaps exchange equal numbers. Zero stale associations or unrelated output changes were observed. Only 11 of the 17 document pairs have all owner links recovered before and after the edit, all from one source bill. The six remaining seal changes preserve the earlier two missing tares on the other bill. This checks a deterministic OCR reader on two groups. It does not evaluate rendering, OCR robustness or a trained extractor.
