# Flow V8.1 compiler and generator review

[Main review](../r38-flow-v8-phase5-independent-review-2026-12-26.md) · [Methods and replay](replay.md)

Independent replay on 26 December 2026. All paths below are relative to the project root unless marked private. Source line references are to the reviewed checkout. Measurements cover the two datasets, four saved model checkpoints and the corresponding gate reports in `artifacts/flow_v8`. No retraining or external service was involved.

**The compiler and topology learner improved. The geometry learner still needs independent validation.** The 0.9811 figure measures how closely a compiler can encode a page after observing its rectangles. Generating plausible dimensions for a fresh arrangement is a different task. Even supplying the true arrangement as input, neither checkpoint comes close to the compiler score. Several different designs could all be reasonable for one arrangement, so these reconstruction scores alone cannot rank realism or explain downstream KIE differences.

## 1. Corpus and separation

Rejoined the 3,760 eligible primary observations from the R38 selection to source and compiled records. Verified split file digests, membership and old/new source alignment. V8.0 has 3,130 train and 169 validation pages. V8.1 retains them in their original split and adds 85 train and six validation pages. The 91 additions include 63 staged covers, 18 riders and ten legal sheets. Only 53 additions are strict, including 37 covers. Of 1,176 strict covers today, 1,111 are training examples and 65 are validation. Of 1,103 net additional strict covers relative to 73 before, 1,066 come from pages that already compiled. Mean page IoU on the 91 additions is 0.9725.

For the V8.1 train and validation sets the following identity sets have zero intersection.

| Identity | Train | Validation |
|---|---:|---:|
| Source PDF hash | 1,616 | 108 |
| Page keys, unique rasters, native OCR record hashes, each | 3,215 | 175 |
| Shipment split group | 1,544 | 106 |
| Isolation group | 309 | 58 |

No reserved page index matched. 38 training pages came from files with **other** reserved sheets. The check used the indexed page inside the PDF. These comparisons establish separation by the identities available for generator training. They do not prove zero market, carrier, motif or fuzzy document overlap with every downstream KIE evaluation. A naive last-64-characters lookup of downstream source IDs into the older selection register resolved only 84 of 89 Ext IDs and zero of 60 Val IDs. Avoid using it as a complete cross-dataset audit.

**Page roles have two meanings.** The compiler summary counts staged roles. `schema.py:552–557` favors the issued V2 role, then the proposal, then the staging label. Both `grammar.py:228` and `trainer.py:400` use the resulting effective role. Of 442 staged legal pages, 154 enter as legal, 244 as hybrid, 27 as continuation and 17 as cover. The latter 288 rely on proposals. Another 14 staged riders enter as legal. This yields 168 effective legal pages including 148 training rows. Only six of the ten new staged legal sheets enter as legal. The other four enter as three hybrid and one cover. Existing assignments did not change. The earlier label and proposal can each be wrong. Inspect actual page functions before changing them. Do not equate adding ten legal sheets here with ten more legal pages supplied to KIE or a measured cause of truncation.

## 2. Compiler, roundtrip and snapping

In `src/document_ocr/synthesis/flow_v8/compiler.py:1148–1269` the tight-to-loose tiers are paired with guards relative to the previous solution. Reconstructed the first matching feasible tree per page using full source precision, matching every serialized target within 1e-7 and reproducing every strict flag. Among the 3,299 common rows, 2,809 changed coordinates by more than 1e-6. No page regressed on worst displacement or mean leaf IoU beyond 1e-6. No violation of the implemented relative issued-side 0.001 or directional inward 0.003 guard appeared. These are normalized units and the checks constrain changes. They are not absolute one-pixel guarantees.

| Source comparison on 3,299 common pages | Old | New | Newly affected identities in new |
|---|---:|---:|---:|
| Originally enclosed OCR centers now outside assigned leaf | 774 | 157 | 1 |
| Originally enclosed OCR line envelopes now protruding | 3,426 | 1,596 | 205 on 153 pages |
| Line envelopes with any directional protrusion increase above 0.003 relative to source | 1,593 | 323 | 0 |
| Issued or allocated V2 sides moving over one deskewed pixel | 33,013 | 18,273 | 160 on 96 pages |

Of 160 newly over one pixel, 157 issued sides moved 1.033–2.339 pixels, still within 0.001 normalized. The other three allocated sides moved 1.5, 4 and 4 pixels. The comparisons use 1e-12 tolerance for floating-point boundary noise. An envelope crossing can be very small. Use these as fidelity diagnostics. The probe did not measure unreadable text, corrupt samples or wrong KIE targets.

The Stage 0 ratio roundtrip is genuinely accurate. Two earlier constructed snap failures retained their minimum widths of 0.00005 and 0.0121 with zero penetration. Exact-target tests of the current safe frame, velocity loss and Heun path confirm 61 of 62 short train frames and all 14 short validation frames now have a nonzero bottom derivative. One continuation still has height 0.047 with frame (0.068, 0.063, 0.798, 0.110). The 0.05 minimum raises its bottom by 0.003 and the bottom derivative stays zero. This single exception is too small to explain the observed KIE gap.

The export, model transform and optional final alignment are distinct. Replaying all 3,390 observed targets through each step gives the following page means. The strict count below is recomputed from numerical values with 1e-12 tolerance, so borderline values shift with serialization and float32 precision. The authoritative pre-serialization cover count is 1,176.

| Input to comparison | All IoU | Cover IoU | Covers within 0.003 of source on every edge | All newly escaped centers |
|---|---:|---:|---:|---:|
| Serialized ratios resolved in float64 | 0.98115 | 0.97768 | 1,178 | 164 |
| Float32 exact target through safe frame | 0.98113 | 0.97768 | 1,166 | 165 |
| Same target after spine snapping | 0.96342 | 0.96034 | 143 | 194 |

The snap step can move many already good targets beyond a tight reference tolerance. The matched checkpoint replay below shows far less impact on predicted means. Treat the two tests separately. The first is a ceiling diagnostic for reference preservation. A decision about visual alignment or OCR needs generated examples.

## 3. Topology training and generation

All 3,390 sequences pass the syntax check. Replaying the exact target tokens with the generation policy enabled and applying the final topology validator admits 617, including 199 of 1,658 staged covers, 191 train and eight validation. Among the 91 additions, 14 pass both. The most common first failure on covers is an occupied region of unknown role (1,034), followed by missing cargo count (207) and freight count (196). Unknown values are allowed during partial supervision. The sampler asks for a complete form. These counts do not imply that the other training records are unusable. They show why syntax acceptance alone says little about complete form generation.

Loaded both topology checkpoints with their saved configurations and repeated the same batch-weighted masked validation loss used in `topo_lm.py:147–163,250–261`. Of the 169 common pages, 144 changed token sequences.

| Fixed labels | V8.0 checkpoint | V8.1 checkpoint |
|---|---:|---:|
| Original 169 pages, original labels | 0.97340 | 0.95303 |
| Same 169 pages in original order, new labels | 1.14910 | 0.94962 |
| New 175-page validation set | 1.16007 | 0.94454 |

The topology checkpoint improved even on the original labels. This measures prediction given reference prefixes, with unknown targets masked. Accepted Mode A covers in the saved gate report had 199/200 unseen whole signatures, 92% first-try success and 42.5% reuse of at least one five-or-more-leaf motif. Absence of vessel contradictions and core-role completeness describe accepted samples after generation constraints and validation. Whole-page novelty permits local reuse.

## 4. Geometry learning on identical source targets

The archived Stage 2 comparison uses each run's own compiled targets, 91 versus 94 validation covers. Reported cover mean leaf IoU fell 0.23173 → 0.21567, core IoU 0.52251 → 0.51031, contact F1 0.85701 → 0.84876 and divider accuracy 0.86275 → 0.80392. Mean absolute coordinate error rose 0.04487 → 0.04998. Border accuracy rose 0.87557 → 0.87884.

I independently crossed the old and new full multipage model weights with both versions of the observed conditioning on exactly the same 91 covers in 52 isolation groups. Checked that every ordered region identity, source rectangle and structural role matched. The reference is each original leaf allocation in the records, before tree fitting. Both checkpoints use the current CPU sampler with 24 Heun steps, seeds 0, 1 and 2, one 91-page batch per draw and 128 node positions. Random draws correspond by slot. A topology change can change the meaning of that slot. The comparison uses the current implementation for both sets of weights.

| Observed conditioning | Weights | Raw mean IoU | Core IoU | Coordinate MAE | Snapped mean IoU | Snapped MAE |
|---|---|---:|---:|---:|---:|---:|
| Old | Old | 0.22540 | 0.50378 | 0.04617 | 0.22508 | 0.04648 |
| Old | New | 0.21533 | 0.49108 | 0.04982 | 0.21485 | 0.05015 |
| New | Old | 0.20565 | 0.47794 | 0.05094 | 0.20581 | 0.05120 |
| New | New | 0.20899 | 0.49468 | 0.05007 | 0.20894 | 0.05029 |

For paired contrasts, average each page over seeds and resample 52 whole isolation groups with replacement 10,000 times, preserving page weights within the resampled set. Seed 20261226. Percentile intervals are descriptive and conditional on these checkpoints.

* New/new versus old/old raw MAE rose 0.00390 (95% interval +0.00162 to +0.00624). After snapping it rose 0.00381 (+0.00153 to +0.00611). Raw IoU fell 0.01641 (−0.03720 to +0.00628).
* With new conditioning held fixed, the new weights slightly reduced MAE by 0.00087 (signed change −0.00303 to +0.00198) and raised IoU 0.00334 (−0.01252 to +0.01847). The evidence is inconclusive about a gain from these weights.
* With old conditioning held fixed, new weights increased MAE by 0.00365 (+0.00150 to +0.00685). Input representation and checkpoint interact. Keep both controls in future comparisons.

## 5. Scope of the gate claims

The archived V8.1 report records 78 generated covers with zero geometric or carrier contradictions. Party stress fit fell from 223/231 to 217/234. Its separate unpaired 18-feature classifier still distinguishes synthetic and validation covers at AUC 0.94749 versus 0.97239 earlier. Population and references changed, and the classifier measures distinguishability, with no established conversion to KIE performance.

* The 525 evaluations represent three draws on 175 validation pages. `trainer.py:639–705,815–889` tests raw geometry with tolerances, including overlap over 0.003 in both dimensions. These are conditional draws on reference topology.
* `scripts/train_flow_v8_stage2.py:121–185` pairs equal noise on reference examples. It measures direction of mean vertical border probabilities (94/94) and freight kind probabilities on pages with a freight node (73/73). It does not show 73 independently generated, correctly rendered freight grids.
* The assertions at lines 562–582 require surpassing a conditional median baseline on the cover metrics, valid geometry, zero selected failures and at least 90% style direction. Freight direction has no equivalent assertion. PP-OCR assertions are conditional. V8.1's saved report lacks both PP-OCR blocks and OCR timing present in V8.0. The evidence supports the recorded non-OCR tests. Full digital and photocopy recovery on that panel remains unverified.

## Reproduction

The private review bundle contains scripts and numerical logs only. Run from the project root with the training Python on CPU, repository root, `src`, `scripts` and synthesis dependencies on PYTHONPATH. The earlier review's private digest-checked `inputs/scene.jsonl` is required for raw geometry. It is not redistributed here. Run `source.py`, `policy.py`, `precise.py`, `last.py`, `edge.py`, `loss.py`, `topo_eval.py`, `common_old.py`, `common.py` and finally `summary.py`. The latter reads the diagnostic per-page file and twelve arrays produced by the checkpoint runs. The review left models, datasets and production code untouched.
