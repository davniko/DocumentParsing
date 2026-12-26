# Phase 5 and Stage 3 — input realism, page mix and target comparability

[Main review](../r38-flow-v8-phase5-independent-review-2026-12-26.md) · [Methods and replay](replay.md)

## Findings

Experiment C corrects a large discrepancy in the kinds of tokens at the starts and ends of OCR regions. D retains that gain. On matched bills, the remaining weakness is **where different kinds of text appear**, including relatively sparse shipment content. The new layout engine has no clear advantage over C on these particular measures.

The proposed 6.3k/7.5k input-length target corresponds to Option B. Real evaluation inputs have substantially different tails in the two splits. After matching page and container counts, D's average legal contribution is near the pooled real estimate, while the rest of the input is about 27% shorter. The measurements favor testing the **mix and placement** of terms separately from the density of shipment-bearing pages. There is no basis here for assigning output truncations to long training inputs.

## What reached the encoder

I read the source files named by the training configs, checked the source SHA-256 values for C, D and the D evaluation files, joined all four Arrow shards by split in order and checked document IDs. Replaying `pages_from_record` and `align_paddle_pages_to_tokens` with the previous review's tokenizer and spatial configuration reproduced the exact cached token IDs, page IDs, roles and all 14 spatial values on **1,488 C, 1,488 D and 149 evaluation bills**. The C and D runs are `flow-v8-phase5-prescale-gate-1488-fg0` and `flow-v8-1-stage3-prescale-gate-1488-fg0` under `artifacts/kie-training`. Phase 4 and R37 Option B use the previous review's archived input histograms and current cached lengths. All pooled real summary vectors agree with that review. The previous report's 300 draws use a slightly different random draw order. All comparisons here rerun all arms together.

The whole-region budget in `src/document_ocr/spatial_inputs/page_budget.py` clipped **24 pages of 23 D documents**, removing 809 regions. Every clipped page was a terms sheet by manifest. No C document was clipped. The distributed real files replayed without additional clipping, but `validation-ext-r35.jsonl` already records 19 cuts in 15 documents under `pageCuts6140`. Treat the real distribution as the actual bounded model input.

## Page functions and length

C/D/Phase 4 roles follow `generated_manifest.jsonl` and the page interleaving in `clerk.py` around lines 5568–5583. D's last four accepted documents use its separate top-up manifest. Option B uses `html_meta.continuation_archetypes`. Real pages lack these flags. I used a **dense terms proxy** for the pooled 149 bills. There are 26 later pages at 4,641–6,138 tokens, followed by a gap down to 2,055. All 26 belong to 22 Ext bills. Of those, 22 pages have at least 117 matches to a fixed vocabulary of English legal words including liability, merchant, clause and carriage. Four OCR-degraded pages occur as paired backs at page numbers two and four of two bills, with terms or conditions cues at the start and original lengths around 13.8–14.7k per upstream record. These are high-confidence candidates for a length intervention. Short clauses, mixed-purpose pages and other languages remain uncertain. Adding two more shorter terms candidates changes the pooled terms share from 38.1% to 38.7%. The P95 after subtraction stays 3,350. This is diagnostic accounting, without rerendering or retokenizing the other pages.

| Source | Bills with terms | Terms pages | Page tokens, median / P95 for terms | Terms share of all input tokens | Whole bill P95 / P99 | P95 after subtracting terms |
|---|---:|---:|---:|---:|---:|---:|
| Val | 0/60 dense | 0 | — | 0% | 3,273 / 4,207 | 3,273 |
| Ext | 22/89 dense | 26 | 6,122 / 6,137 | 52.4% | 9,875 / 15,912 | 3,386 |
| Pooled real | 22/149 dense | 26 | 6,122 / 6,137 | 38.1% | 8,560 / 15,542 | 3,350 |
| Phase 4 | 460/1,488 | 557 | 4,271 / 4,443 | 46.1% | 6,906 / 10,205 | 2,069 |
| C | 460/1,488 | 564 | 3,827 / 5,050 | 50.8% | 7,381 / 11,205 | 1,886 |
| D | 456/1,488 | 558 | 4,527 / 5,944 | 51.5% | 7,766 / 11,392 | 1,970 |
| Option B | 365/1,488 | 415 | 1,021 / 4,798 | 30.0% | 6,272 / 7,291 | 2,574 |

These are linearly interpolated empirical percentiles. The original upper quantiles reproduce with the higher observed order statistic, including 7,789 and 11,467 for D. Definitions matter especially at N=89. Total length includes page-zero special tokens. Page contributions count tokens assigned to each page. The real estimate covers dense terms only. The synthetic rows count every declared legal sheet including short ones.

- The number of bills above 8k tokens is **69 C vs 68 D**. Above 10k it is **29 vs 29**. Every C/D training bill above 6k includes terms. Raising a high percentile does not necessarily increase how often the trainer sees a long example.
- D has six fewer legal pages than C but 94,375 more tokens assigned to them, accounting for 72.8% of its 129,647 extra tokens. Over 829 pairs with identical final targets, legal page counts match exactly on every pair. D adds 61,981 tokens, composed of +52,847 legal, +13,612 rider and −4,478 cover tokens.
- After matching the nine page-count and container-count cells below, the mean terms contribution is 1,024 tokens real, 941 Phase 4, 1,022 C, 1,055 D, 610 Option B. The mean remaining input is **1,660 real, 1,318 Phase 4, 1,201 C, 1,213 D and 1,512 Option B**. D therefore has a much thinner body of shipment content than the total length suggests. A blanket cap could widen the mismatch with dense real backs.
- Matched multipage cover median page-1 tokens are 1,293 real, 1,015 Phase 4, 948 C, 962 D and 1,105 Option B. The mean upper-right share of cover region tokens is 23.1%, 18.4%, 17.2%, 17.5% and 19.9%, respectively. Later pages devote 12.5% of real region-token mass to the bottom quarter vs 6.0% C, 6.6% D and 11.8% Option B. These are location diagnostics. A given difference could reflect page mix, typography, rendering choices, OCR segmentation or layout.

## Real-neighborhood coverage

For 300 draws using seed 20261225, sample 149 bills without replacement per synthetic arm. Match the fixed Real-149 counts by pages 1, 2, 3+ and nested container bins 0, 1, 2+. Counts are (14,34,12), (5,27,23) and (1,14,19). For each real bill, require a synthetic example closer than the third nearest other real bill in cosine distance on square-root frequency histograms. The matched composition controls the pool, while the nearest match may come from any cell. Results are medians. Ranges are the 5th–95th percentiles of the draw differences, with the real sample fixed.

The encoder summary uses region tokens only, keeping first and later pages separate. Dimensions use 12 × 12 bins in logged size, position uses 8 × 8 normalized interpolated token centers, and local movement uses seven delta bins per axis with a same-line indicator. Boundary roles distinguish START, MID, END and SINGLE. Token shapes distinguish empty, digits, uppercase alphabetic, other alphabetic, punctuation and remainder. The combined shape view joins shape × position and shape × role histograms with equal weights.

| Coverage, % | Phase 4 | C | D | Option B | D minus C, points |
|---|---:|---:|---:|---:|---:|
| Full width × height | 70.5 | 75.8 | 72.5 | 61.7 | −11.4 to +6.0 |
| Full token positions | 36.9 | 38.9 | 37.6 | 55.0 | −9.4 to +8.1 |
| Full joint geometry | 47.7 | 54.4 | 54.4 | 61.1 | −7.4 to +7.4 |
| Full movement and roles | 59.1 | 61.1 | 60.4 | 62.4 | −8.7 to +7.4 |
| Full combined shape | 24.8 | 31.5 | 28.9 | 44.3 | −10.1 to +4.1 |
| Cover shape × boundary | 14.8 | 47.0 | 46.3 | 51.7 | −8.1 to +6.0 |
| Cover combined shape | 22.1 | 29.5 | 25.5 | 35.6 | −10.7 to +2.7 |

Using all 1,488 candidates at once, full geometry reaches 79.2%, 83.2%, 81.2% and 82.6% respectively, while combined shape reaches 49.7%, 57.7%, 56.4% and 66.4%. When both references and candidates must be neighbors in the same page and equipment bin, excluding the singleton bin, C and D both reach 68.9% full geometry vs Option B 75.7%, and 52.0% and 49.3% combined shape vs Option B 65.5%. The different radii preclude comparing the two protocols directly. A separate sensitivity test samples the same 149 of 829 common exact targets for C and D on each of 300 draws. Full geometry is 50.3% in both. Full combined shape is 27.5% C vs 25.5% D. Matched geometry and token patterns show little evidence of a large C-to-D change in either direction.

The fraction uppercase among **alphabetic tokenizer pieces** at START / MID / END on covers, using normalized per-cover mass, is 57.9 / 44.8 / 57.4% real, 85.6 / 52.6 / 82.8% Phase 4, 58.8 / 45.6 / 60.6% C and 59.8 / 46.2 / 61.7% D. This is a material correction. The 26-D classifier from the preceding report misses much of it. Averaging the same 5-fold logistic audit over seeds 42–71 gives full AUC .8452 Phase 4, .8380 C, .8376 D and .8114 Option B. D yields a lower score than C in just 16 of 30 draws. No single realism score can substitute for the downstream extraction test.

## Comparing the shipments and supervision

All 1,349 common accepted seeds have equal pre-OCR targets in the two manifests. The final training labels match exactly on 829. Across the other 520, there are **671 changed string leaves** and no added or removed paths. Two differ by case alone, 334 more agree after deleting whitespace and ignoring case, 228 more agree after uppercasing and retaining ASCII letters and digits, and 107 differ even after that normalization across 99 documents. The largest affected paths by document count are shipper address 185, consignee address 118, description 110, notify address 72, delivery agent address 60, marks 28, shipper name 20 and carrier name 18.

This distinction is expected in a system that aligns free text to observed OCR via `scripts/build_flow_v8_stage3_dataset.py` lines 809–848 and `direct_layout/post_ocr_align.py` lines 467 onward. A difference after normalization deserves checking against visible evidence. It does not by itself establish target corruption. The common manifests support cache reuse. Training also changes the accepted subset, final OCR strings and lengths, which prevents clean attribution of every transfer difference to a compiler fix.

I replayed `align_r35_target_to_ocr` with the renderer's disjoint segments and native pages on **all 99 normalized-disagreement bills in both arms**. Both sets of 99 complete aligned targets matched the final labels exactly. This establishes where the changes arise. Across all 1,488 accepted records per arm, comparing each pre-OCR target with its own training target gives the following.

| Manifest to final target comparison | Phase 4 | C | D |
|---|---:|---:|---:|
| Bills with differences remaining after ASCII alphanumeric normalization | 55 | 91 | 98 |
| Bills where the sequence of ASCII digits changed in at least one free-text leaf | 14 | 24 | 34 |
| Free-text leaves with changed digit sequences | 14 | 25 | 35 |
| Of those, goods descriptions | 7 | 13 | 19 |
| Added or removed paths | 0 | 0 | 0 |

No structured quantity, identifier or date leaf changed in this comparison. A digit changed inside free text can legitimately reflect OCR. Check the original rendered value, surviving OCR and intended transcription policy before declaring a labeling fault, especially where a description repeats a structured quantity. Exact OCR transcription and conservation of the original shipment meaning are different checks.

## Carrier and wording checks

- Distinct target carrier names after uppercase A–Z/0–9 normalization are **1,252 Phase 4, 1,418 C, 1,422 D and 864 Option B**. Phase 4 gives 1,254 distinct raw nonempty names. I could not reproduce 1,412 there. Normalized name overlap with Val/Ext is zero for Phase 4, C and D. Option B matches names in 40/60 Val and 18/89 Ext documents, or 37/60 and 18/89 using literal strings. Name reuse does not establish exact template reuse or its causal benefit.
- The reported lower-cover carrier cue is reproducible with a 14-character normalized prefix. Requiring the **full** name in the same OCR region as the word CARRIER below y=.65 gives 42/1,446 Phase 4, 890/1,442 C, 885/1,445 D, 971/1,469 Option B and 54/144 pooled real. The stronger fixed phrase “Signed for the Carrier” immediately preceding that name appears there on 369 C and 347 D bills, compared with 26 pooled real. This is worth monitoring as a potential shortcut.
- The screen calls a description isolated if the first 22 raw characters normalize to at least eight characters and their first one-region match begins at the start of that normalized region. The original denominator includes unmatched descriptions. In D the breakdown is 1,204 region-start, 185 matched elsewhere within a region, 87 unmatched. The comparable real counts are 107, 19, 20 plus two too short. Conditional on finding the prefix, the rates are 86.7% D and 84.9% real. Over all available descriptions they are 81.6% and 72.3%. Keep failed matching separate from positive evidence of surrounding text.

The local probe package contains `view.py`, `features.py`, `aucs.py`, `matched.py`, `strict.py`, `pages.py`, `role.py`, `zones.py`, `lengths.py`, `realcheck.py`, `tails.py`, `equivalent.py`, `words.py`, `paired.py`, `diffs.py`, `confirm.py` and `manifest.py` with aggregate logs. These are offline diagnostics. The real evaluation sets have already informed development and cannot constitute untouched confirmation.
