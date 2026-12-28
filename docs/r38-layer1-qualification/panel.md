# Fresh matched generation, rendering and OCR

28 December 2026 · [Readiness decision](../r38-layer1-readiness-2026-12-28.md) · [Results and digests](qualification.json) · [Encoder inputs](inputs.json) · [Blank and filled gallery](../../artifacts/flow_v8/r38_layer1_qualification_20261228/index.html)

## What ran

This is a new development audit of three possible **systems**. The intervention changes the cover path. The current R35 writer provides a common downstream load. The concurrent Clerk v2 experiments are separate. No validation text was used to generate bills. The experiment used local models and previously prepared bank and reference artifacts. No weights were updated.

* The same 150 inputs went into each arm, using base seed 2837719 plus 17 times the zero-based request ordinal. All 450 input digests matched their counterparts for target, form request and carrier. New independent edition registries started empty for each arm. Previously measured print, issuer selection, column controls and single-owner rules were active. The edition can differ when a layout changes. The linguistic rewrite model was off. The nominal 85% learned route gave 129 Mode A and 21 compositional Mode B requests. Each arm saw 65 requests for a monetary freight grid. All were realized and no grid was substituted. All 150 conserved the intended mentions in the generation ledger.
* **Control** uses v8.3 topology and Flow with the current corrections and the Stage B physical dataset. **Depth** substitutes the corrected C count-and-depth model at update 1200, training seed 42, for Mode A covers. K comes from training-front cluster-weighted counts conditional on the requested bucket. This is the cluster sampler, without any real validation K. The decoder uses temperature .92, nucleus .95 and the three-prose cap without the root guard. **Local** adds the locally pretrained C geometry checkpoint on covers of both modes. The original multipage model continues to handle secondary sheets. We retain the B runtime priors across arms. The C repair concerns the training view, including which sheets count as fronts. See [Stage C data](../r38-stage-c/data.md).
* All arms used the [packet path](../../src/document_ocr/synthesis/flow_v8/packets.py), 24 Heun steps, original physical selection, initial attempt plus up to eight more rounds. The experimental adapter precomputed up to 32 categorical draws per possible Mode A round using the [research decoder](../../scripts/flow_v8_count_sample.py). All 1,161 possible request-round streams found a candidate. The two experimental ledgers are byte-identical. Unused candidates earn no credit. The released categorical decoder has its own sampling protocol. Differences from control include the proposal policy and random streams. The [fixed training comparisons](../r38-flow-stage-c-2026-12-27.md) offer cleaner component attribution.
* I captured the actual selected packet, print specs, profile, target and metadata before OCR. Generated outputs have different internal hashes from their parent bundles. For experimental arms use the separate overrides in the aggregate receipt. The base pin alone would identify the wrong topology and, for Local, the wrong cover geometry. Release weights start with facd3209 and 547dfc45, Depth with aaf2c4ab and Local geometry with 99f0b0da. Bank 30800c48 and physical dataset manifest 8e0c257b are common. No experiment replaced a release file.
* [Stage 3 builder](../../scripts/build_flow_v8_stage3_dataset.py) and native PP-OCRv6 medium, five raster workers, two filled OCR workers and one final blank OCR worker. All 1,008 filled pages plus 450 blank covers have verified page index, document ID, rendered image SHA-256 and cache binding. Blank OCR is for covers only. The first blank job was interrupted while sharing the device. Restart reused verified image-bound records. Every original request enters the denominator and Gate 0 ran without an early acceptance cap.
* The private trial initially stopped on an instrumentation assertion that expected a null success sentinel. The actual success value is the empty string. Correcting that probe did not change production code or the study's categorical draws. Results below use completed runs only.

## Delivery and where the gains went

Density is the [occupied field bucket](../../src/document_ocr/synthesis/flow_v8/grammar.py#L129), up to 22, 23–32 or at least 33. A field may be empty or unidentified. Density counts are distinct from cargo rows, filled claims, usable semantic functions and visible ink.

| All 150 requests per arm | Control | Depth | Local |
|---|---:|---:|---:|
| Physical cover rounds actually evaluated | 193 | 205 | 206 |
| Selected initial physical round | 120 | 109 | 112 |
| Correct density | 108 | 149 | 149 |
| Correct density among 129 learned requests | 88 | 129 | 129 |
| Correct density among 53 learned sparse or dense requests | 19 | 53 | 53 |
| Correct density among 21 compositional requests | 20 | 20 | 20 |
| Planned sheets | 288 | 288 | 288 |
| Rendered sheets | 331 | 340 | 337 |
| Bills needing extra sheets | 43 | 50 | 47 |
| Bills using fewer sheets | 1 | 0 | 0 |
| Planned as a single sheet | 56 | 56 | 56 |
| Actually a single sheet | 26 | 24 | 27 |
| Gate 0 pass | 122 | 116 | 115 |
| Gate 0 pass and requested density | 84 | 115 | 114 |
| Also rendered exactly as many pages as planned | 57 | 77 | 80 |
| Also free of the limited three warning signs below | 46 | 53 | 56 |

The last row is a stress test. I excluded a repeated unchanged generic panel, two or more page-number roles, or a repeated “on board” phrase in a stamp's existing and entered lines. These are review cues, with possible legitimate occurrences. They are **not** release rules. The [broader occurrence check](signals.md) examines other headings independently. Exact page count is a planning check. Overflow riders can be legitimate.

| Outcome | Control → Depth gains / losses | Exact paired p | Depth → Local gains / losses | Exact paired p |
|---|---:|---:|---:|---:|
| Requested count range | 41 / 0 | <.000001 | 0 / 0 | 1 |
| Gate 0 | 9 / 15 | .307 | 9 / 10 | 1 |
| Gate 0 and requested range | 40 / 9 | .000009 | 9 / 10 | 1 |
| Also planned sheet count | 32 / 12 | .0037 | 12 / 9 | .664 |
| Also free of the three warnings | 23 / 16 | .337 | 10 / 7 | .629 |

These are two-sided binomial tests of the sign on discordant requests. They are descriptive. A shared trained checkpoint, batch and issuer registry introduce dependencies. There are multiple outcomes and one fresh seed campaign. A non-significant difference does not establish equivalence. In particular, a difference of six admissions is material enough to keep investigating. The archived and fresh comparisons consistently favor explicit size control. No comparison shows a dependable improvement in ordinary acceptance.

| Request | N | Correct size C / D / L | Pass C / D / L | Pass, correct size and page count C / D / L |
|---|---:|---:|---:|---:|
| Sparse | 33 | 14 / 32 / 32 | 30 / 28 / 26 | 11 / 20 / 19 |
| Medium | 87 | 80 / 87 / 87 | 67 / 63 / 62 | 44 / 41 / 42 |
| Dense | 30 | 14 / 30 / 30 | 25 / 25 / 27 | 2 / 16 / 19 |
| Grid | 65 | 45 / 64 / 64 | 57 / 51 / 50 | 20 / 31 / 31 |
| No grid | 85 | 63 / 85 / 85 | 65 / 65 / 65 | 37 / 46 / 49 |
| Learned | 129 | 88 / 129 / 129 | 105 / 99 / 99 | 46 / 66 / 66 |
| Compositional | 21 | 20 / 20 / 20 | 17 / 17 / 16 | 11 / 11 / 14 |

**All three net additional planned successes for Local over Depth came from the compositional route.** Within the learned route both got 66. Both also had 99 ordinary admissions. The aggregate drop in ordinary admissions from control is entirely in the grid stratum. Individual non-grid successes do change. The leading indexed rejection reasons were goods-detail verbatim mismatch (8 / 8 / 7), container leaf checks (5 / 3 / 6) and missing measure units (4 / 3 / 3). The first rejection can hide other failures. This is where to pair actual printed claims with the OCR and gate reason before blaming a table model.

## Applying the inherited certification tests

[Exact meanings, origins and limitations](bars.md) · [Original scorer](file:///C:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/scratch/certify_layer1c_full_audit.py#L1003). G3–G5 use passing bills and real Val + Ext 149. The scorer sees a completed form. G2 is reconstructed from all actual output vectors, avoiding fresh draws of different forms.

| Measurement | Control | Depth | Local | Original bar |
|---|---:|---:|---:|---|
| G1 bank, blank, accepted and also all filled cover alarms | 0 | 0 | 0 | 0 |
| G2 overlaps above 0.0001 | 0 | 0 | 0 | 0 |
| G2 stepped, eligible ruled pairs | 3/111 | 3/111 | 3/112 | <5% |
| G2 explicit compression under 70% | 1/7,045 | 4/7,115 | 4/7,181 | <2% |
| G3 punctuation AUC | .6676 | .6835 | .6557 | ≤.62 |
| Stars % | 23.0 | 21.6 | 20.9 | 30–46 |
| Quotes % | 32.0 | 31.9 | 35.7 | 30–46 |
| Numbered % | 4.1 | 2.6 | 2.6 | 4–14 |
| Exporter % | 15.6 | 20.7 | 20.0 | 10–26 |
| Booking reference % | 6.6 | 4.3 | 5.2 | <12 |
| G4 masked upper TF-IDF AUC | .9890 | .9905 | .9849 | ≤.94 |
| Complete-address % and generic tell count | 0 / 0 | 0 / 0 | 0 / 0 | <15 / 0 |
| G5 mean lowercase | 229.2 | 340.9 | 331.9 | ≥190 |
| G5 alphanumerics from long regions | 139.6 | 197.9 | 195.2 | ≥120 |
| G6 Gate 0 | 81.3% | 77.3% | 76.7% | ≥70% |
| Originals first rejection | 0/150 | 1/150 | 3/150 | ≤2% |
| G7 median Jaccard, same bank | .1003 | .1003 | .1003 | <.35 |
| Unique cargo / legal % | 96.5 / 79.6 | 96.5 / 79.6 | 96.5 / 79.6 | both >75 |
| Marginal words per 25 profiles | 16 | 16 | 16 | >0 |

The common bank had 500 profiles, zero validation or fallback cues, 146 distinct profiles used per arm and no detected conflicting branded issuer edition within instrument. A clean G1 is limited to the rules and areas examined. In G2 a stricter geometric screen at area above 10⁻⁸ still found 102 / 90 / 122 pair intersections, all at or below 10⁻⁴. I separated vector text from rules and rectangles, rerendered both layers with PDFium at 200 dpi, and compared dark pixels below 145 on an 8-bit grayscale. Across the 1,008 filled pages the count of coincident dark pixels was zero. This verifies a particular contact test. It cannot certify text-to-text, faint contacts, alignment or correct ownership.

Scoring all 150 filled covers per arm before selection yields G3 of .6812 / .6733 / .6617 and G4 of .9905 / .9914 / .9921. Filtering explains little of the failure. Depth versus control reduces the original evaluator's **caption-restricted** score from .9686 to .9542 on accepted cases while the primary number worsens slightly. Keep both. The [independent held-out test](transfer.md) confirms the large residual outside the original evaluation folds.

The [evidence audit](../../scripts/audit_flow_v8_evidence.py) accepted all 353 unchanged records. It rejected 857/987, 821/943 and 810/940 schema-valid changed targets for relevant observational reasons. The independent intent binding identified all 2,870 changes. Six invalid variants were excluded before scoring. The 382 observation escapes include 178 seal, 96 vessel and 74 party-ID changes. Intent tracks target alteration. It cannot catch a printer and label that agree on a mistake or an unrecognized association. Preserve both dimensions. Neither replaces rendered source witnesses.

### One OCR defect uncovered by raw replay

Cover 047 in Depth had 117 stored regions with native indices through 117, skipping 72. [Both OCR writers](../../scripts/build_flow_v8_stage3_dataset.py#L597) enumerate before suppressing empty results. The [input validator](../../src/document_ocr/spatial_inputs/paddle.py#L65) requires contiguous indices. The page was already rejected by Gate 0. No accepted record on this panel had a gap. For raw coverage only, I verified strict monotone order without duplicates and compacted the indices in a private copy. I changed no text, coordinates, ordering or persisted output. The accepted replay required exact agreement with stored pages. Normalize the retained enumeration at both writers, keep source offsets separately when needed, enforce validator parity at cache intake and test blank recognitions at beginning, middle and end before the next certification. The present code could otherwise pass a different affected case downstream.

## Model-input comparison

I used the prior local tokenizer and spatial pipeline with 6,140 tokens per page and 19,200 overall. No fresh candidate was truncated. The features are histograms of actual aligned token positions, OCR width and height, transitions, boundary roles and six token categories. No new neural model is fitted for these scores. The last column of each scope combines token category with position and boundary role. It can miss semantic defects.

The reference for each of the 149 real bills is its third closest **other** real bill. Require strictly closer cosine similarity from the synthetic pool. At 100 candidates without replacement, a reference with h hits among n has probability of being covered equal to one minus the ratio of combinations C(n−h,100) / C(n,100). Average those probabilities. This is the earlier project convention related to [Naeem et al., 2020](https://proceedings.mlr.press/v119/naeem20a.html), adapted for these representations. The historical pool and [updated donor recipe](../r38-r34v2-baseline-qualification-2026-12-26.md) are diagnostic comparisons. They have other content and source mixtures.

| 100 candidates, percentages | Geometry | Position | Size | Order | Token types in context |
|---|---:|---:|---:|---:|---:|
| Cover · historical real, fixed 150 pool | 74.56 | 80.72 | 71.92 | 74.26 | 74.40 |
| Cover · donor 1,488 | 56.38 | 72.91 | 47.89 | 63.11 | 58.21 |
| Cover · control accepted | 41.18 | 47.88 | 46.23 | 60.32 | 31.81 |
| Cover · Depth accepted | 37.43 | 45.99 | 40.29 | 54.95 | 24.53 |
| Cover · Local accepted | 43.31 | 44.41 | 42.05 | 58.94 | 27.30 |
| Whole · historical real, fixed 150 pool | 68.05 | 74.33 | 66.28 | 67.58 | 66.30 |
| Whole · donor 1,488 | 54.47 | 67.08 | 44.62 | 54.36 | 54.45 |
| Whole · control accepted | 45.86 | 39.33 | 50.67 | 50.71 | 23.61 |
| Whole · Depth accepted | 44.10 | 40.81 | 45.29 | 42.19 | 20.99 |
| Whole · Local accepted | 46.15 | 35.65 | 46.08 | 50.70 | 22.91 |

The ordinary completed forms have a meaningful shortfall even when some size measures approach the donor. Among accepted cases the median cover has 1,006.5 / 982 / 995 tokens versus 1,135 real and 1,399.5 donor. Single-page admissions were 23/122, 20/116 and 23/115 versus 60/149 real. The separate Clerk thresholds are [recorded here](bars.md). This panel uses the prior production writer and a different reference protocol. It cannot certify Clerk v2.

* All 102 common accepted IDs give cover token-type coverage of 30.20 / 24.83 / 28.19, size 46.31 / 39.60 / 42.28 and order 59.06 / 51.01 / 55.03. Whole token types are 24.83 / 20.13 / 24.16.
* I also equalized the supply across real evaluation, historical 600, donor and accepted pools, taking the minimum in nine page-count by equipment-count strata. The result has 95 slots, with two empty strata. Control, Depth and Local whole token types are 23.56 / 20.74 / 22.73 versus 50.54 donor. Whole position is 38.73 / 40.53 / 35.05 versus 64.78 donor. Page mix alone is insufficient.
* I separated token type by position from token type by word-boundary role. Among admissions the latter gives 41.68 / 41.01 / 41.20 versus 43.99 donor. The former gives 31.13 / 26.27 / 29.18 versus 61.79 donor. The high-value issue is **where different kinds of text land**. The average share of numeric tokens on a cover is already 23.2 / 22.0 / 22.0% versus real 21.6%.
* Using all 150 raw covers per arm, take each real bill's nearest candidate on just type-by-position. Average squared Hellinger distances are .2841 / .2999 / .2965. The Depth excess over control is .0158, with a paired real-query bootstrap interval [.0116, .0198] at fixed generated pools. Of that difference .0064 arises at 50–75% height, .0067 in the bottom quarter. Digits contribute about .0064 across the page. Local reduces the total excess to .0124 [.0077, .0172]. The same direction survives common admissions. The computation partitions half the squared distance between square-root probabilities and verifies that the sum equals one minus cosine. Each arm can have a different nearest neighbor. The 3,000 draws quantify sensitivity to the real query mix only. Those contributions are descriptive, with no causal allocation to the writer, cover or rendering.

## Why ordinary paired seeds are insufficient

The released [packer](../../src/document_ocr/synthesis/flow_v8/trainer.py#L624) pads to the longest tree in the batch. The [sampler](../../src/document_ocr/synthesis/flow_v8/flow_model.py#L873) draws a matrix of that width from one generator before subsequent noise fields. A new longest tree shifts random values for unrelated examples. In the fresh control versus Depth, all 21 unchanged-mode requests had the same final role sequence and **zero** had exactly the same cover coordinates. In Depth versus Local, 134/150 preserved the role sequence, all 150 preserved the initial secondary geometry, and 96/150 preserved the edition ID.

I held 31 actual cover trees fixed, changing only a 32nd companion. Width went from 74 to 111 nodes. With the released Flow and three seeds, 90/93 earlier trials moved more than .001 in at least one normalized raw node-box coordinate. Median of the per-trial maxima was .1223. Replaying the **same noise** on all shared coordinates reduced that to 0/93 with maximum 2.98 × 10⁻⁷. Replaying at unchanged width was bit-exact. This establishes a pairing problem. It does not show poorer marginal draws or a measured accuracy change. Before attributing gains to a checkpoint, use immutable random streams by request, page, attempt and tensor type with shared prefixes for common nodes. Test padding, permutation, retries and different batch cuts. Pair edition assignment separately and retain an ordinary deployment-policy trial.

## G8 inspection and reproducibility

I reviewed blank and filled examples from the [ten-case comparison](../../artifacts/flow_v8/r38_layer1_qualification_20261228/index.html). Each case is the first unused request in its listed stratum, reserving 047 for the raw-input problem. Select shipment entries to see the same page after filling, or open any page at original resolution. These are synthetic pages throughout.

* **008, blank**. The control supplies 27 fields instead of dense. Both newer covers have 34. They repeat Point of Origin in the routing area and Shipped on Board and Freight Payable At near the footer. The placement differences are much smaller than the semantic resemblance of the two newer outputs. All three pass Gate 0.
* **001, blank**. Two matching origin prompts on the middle cover. The right variant repeats a transshipment prompt. The different wording hides the same design limitation.
* **028, filled**. Both upgrades show a substantially more articulated routing and freight area and reach 36 fields versus 30. Check the two booking headings and the projecting signature section on the middle cover. Extra capacity and accidental duplicates coexist.
* **002, filled**. The control leaves a second large signature panel. The newer choices give the destination agent a dedicated area and rearrange the goods. The appearance is plausible at reading distance, with materially different use of the cargo area.
* **014 and 017, filled**. The first shows repeated on-board language and the second shows how the same three equipment records use different amounts of cargo space and different page counts. Both new 017 outputs are rejected despite credible appearance.

This is diagnostic inspection with known arms. The gallery was checked in Chromium at 355 and 1,550 pixels, toggling both states on ten cases and validating all 60 image decodes, original file equality and no horizontal overflow. A blind G8 result would require independent reviewers and shuffled real and synthetic examples.

The private run directory is `~/.local/share/documentparsing/checkpoints/r38-layer1-qualification`. It includes the prewritten panel plan, generation capture, study adapter, per-request traces and vectors, digests, registries, cached OCR, challenge reports and private analyses. Keep original real evidence and pickled snapshots local. The aggregate JSON includes the scorer digest, per-arm overrides, proposal stream hash and accepted output hashes. For a local recheck from the project root, use the training environment with the repository, scripts, synthesis dependencies and historical measurement scripts on the import path. The study `conf` file expects H, Q, AB, G, X and TR set to the qualification, preclerk, A/B, Gemini, artifact and interpreter paths. Run `summary_run.py`, `inputs.py` and `aggregate.py` against completed private ledgers. Rebuilding the experimental manifests requires fresh registries and empty output directories.

Generation elapsed 137.38 / 212.64 / 159.67 seconds at peak process RSS 1,533,864 / 1,543,456 / 1,548,872 KiB. Filled OCR elapsed 305.46 / 246.15 / 239.80 seconds at peak reported RSS 3,818,152 / 3,785,008 / 3,733,664 KiB. The measurement pass took 10.98 seconds at 1,010,244 KiB RSS. Jobs shared the device. Precomputing unused proposals and capturing every selected bundle are research overhead. These timings do not establish production throughput differences.
