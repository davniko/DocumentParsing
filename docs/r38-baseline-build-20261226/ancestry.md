# Historical V4 geometry for the updated baseline

The updated branch uses **200 runtime layout parents**, **954 upstream geometry training bills** and **106 separate geometry validation bills**. Counts overlap. Of the 200 runtime parents, 193 also contributed geometry training data. The 106 validation bills belong only to the internal geometry experiment. Calling this a strict 200-bill-from-scratch experiment would understate the size of the upstream corpus.

The old V4 checkpoints had a specific provenance problem for the new comparison. Their full candidate corpus contained 12 documents linked to three current KIE evaluation shipment groups. The [historical audit](../r38-realism-and-r34v2-checks-20261226/flow.md) identified exposure risk in both weight stages and the sequence prior. Restricting only the templates would leave that path open. We therefore rebuilt the geometric training corpus, started both base models from random weights and initialized mask-conditioned models only from these two new bases. This removes direct holdout exposure in those stages. The historical extraction teacher still creates an **indirect lineage limitation** described below.

## Selection and independent reproduction

I joined every historical V4 cover to the original PDF through the R37 source archive, including staged aliases, and required agreement on document identity, page count, blueprint IDs and order. The later R37 source ledger provides physical identities. Its later blueprint hashes are not a digest of the V4 geometry. The geometry is taken from the two original `artifacts/macro-layout-flow-v4/*-blueprints-v4.jsonl` files.

The decision ledger covers all 1,870 historical V4 sources and 3,594 blueprints. Each source has one first disposition in this screening order.

| First disposition | Bills |
|---|---:|
| Current KIE validation or external evaluation shipment group | 12 |
| Outside the current training cohort after that removal | 400 |
| Outside `development` or `boundary_review` disposition | 93 |
| In a published V8, V8.1, V8.2 or V8.3 layout validation isolation group | 101 |
| Lacks a unique selected training bill | 92 |
| Historical selection contains concerns or a different retention basis | 20 |
| Archived sequence differs from selected page receipts | 50 |
| Edited sequence, alternate or repeated artwork | 42 |
| Kept for the geometry fit and internal validation split | **1,060** |

This screen is intentionally scoped to the historical comparison. It requires a retained bill with primary, same-document, consecutive page occurrences. It does not imply a discarded source is unusable elsewhere. The R38 split ledger is a source grouping and exclusion reference. It does not certify individual annotations. We admitted historical training documents with family-boundary flags where shipment and explicit layout-holdout checks passed. The experiment is therefore about transfer to different shipments with possible template familiarity.

I assigned whole isolation groups by SHA-256 order with seed 3741, protecting every bank family from internal validation. The first 106 covers outside these groups form the 10% geometry validation set. The remaining 954 covers include 738 multipage sources. Training has 1,043 continuation pages across 947 shipment groups and 129 isolation groups for the combined 954 bills. Validation has 69 continuation pages from 59 multipage bills, 106 shipment groups and 80 isolation groups. The train and validation selections have zero common shipment or isolation groups. Reassembly in a separate directory reproduced the full manifest and all four outputs byte for byte in 4.97 seconds with 250.6 MiB peak host memory.

All 2,172 selected page rasters are distinct by SHA-256. The R37 protected-raster census reported two distinct legal-term images appearing eight times in the old V4 corpus. None survived in the fit, internal validation or 200-parent bank. Both geometry splits and the runtime bank have zero exact PDF and zero shipment-group matches against the current 60 Val and 89 Ext examples. The broader family screen finds 789 geometry train sources in 13 isolation groups shared with 34 Val and 28 Ext examples. One large group alone contributes 693 of these training sources and 47 evaluation documents. Those IDs combine loose visual resemblance and historical links. They do not prove that the documents are duplicates. In the runtime bank, 148 sources share eight such groups with 34 Val and 22 Ext examples.

The 200-parent bank consists entirely of historical `gold_real` geometry. The seven runtime-only sources comprise three representative or related flags, two one-page V4 observations whose newer sequence retains an extra rider, and two repeated legal backs. Their nine V4 pages reproduce from the historical inputs. They should be interpreted only within their historical observed page scope.

### Which data actually taught the geometry models

| Source of historical tags | Train covers | Train continuations |
|---|---:|---:|
| Direct real targets | 332 | 341 |
| Standard R33 predictions | 535 | 595 |
| Relaxed R33 predictions | 84 | 105 |
| LLM anchors | 3 | 2 |
| Total | **954** | **1,043** |

All four source classes use historical unit weights. These are legacy geometry tags. They are separate from the current KIE labels and the later V7 or V8 supervision contracts. The six-dimensional categorical description spans 74 observed combinations, including 937 Egypt, 15 other and 2 UAE corridor labels. Validation has 106 Egypt corridor labels. These numbers characterize the form priors and limit any claim of learned UAE-specific geometry. They do not prescribe shipment destinations or establish live deployment accuracy.

I reproduced every training and internal validation blueprint from the original observations using the archived extractor at Git commit SHA `025db774f2198adfe4dc16183284370d706a1124`. For the 348 real-label bills, this used the historical direct label and OCR inputs and independently checked raster hashes. For the other 712, this used native OCR, raster hashes and the exact historical silver, relaxed or LLM overlays. All 694 direct-label and 1,478 other page blueprints matched, including every condition. The 200 runtime parents replayed separately with 392 of 392 pages matching using the **R33 direct real labels**. No R33 prediction was needed to reproduce any of those 392 pages. Direct labels already present in the R33 training file are a different input from labels inferred by a subsequently trained R33 model.

A current-code extraction of the same 348 direct bills changes every cover vector. The later extractor prunes caption outliers, changes slot ownership and projects geometry differently. Reading the archived V4 blueprints through the current model codec avoids that change. I checked the actual float32 arrays with both codecs. All four matrices agree byte for byte, with dimensions 1,060 × 258 and 1,060 × 20 for cover state and condition, and 1,112 × 162 and 1,112 × 57 for continuation state and condition. The empirical page-sequence table fitted on the 954 training sources also agrees across both codecs. The runtime sampler uses a separate prior fitted on the 200 eligible parents and supplies explicit continuation archetypes from the approved parent. It does not use any counts from the old unrestricted prior.

## What remains of the earlier teacher

The original R33 local run's inspected input hashes match 600 real train records, 11,052 synthetic train records and 60 validation records. The historical silver pipeline names the R33 final adapter, whose export points to checkpoint 1188. Individual historical silver records do not cryptographically attest to the model build. Attribution here is the documented pipeline and checked upstream run. I resolved all 600 real donors plus all 457 original parent IDs represented in synthetic training, using R30 migration metadata for 47 missing historical aliases.

* No R33 train parent directly matches an evaluation PDF. Six real parents share two broader shipment groups with evaluation. Four of those parents account for 48 synthetic teacher-training rows. Five real parents share purchase-order or part-code context with one Ext document across different equipment. The remaining source shares a raw container ID with one Val document. This shared raw ID is absent from both the anonymized R33 training OCR and its target.
* Across the R33 real train targets, no nonempty normalized bill, container or seal ID matches a current evaluation ID of the same class. The synthetic training file has one non-verbatim collision after normalization to a single digit in the bill field. The 619 R33-derived records retained for geometry training have zero such normalized ID matches. This check compares only supported fields and does not prove independence of every word, party or template.
* The R33 model's 60 validation source IDs match all 60 current Val source IDs. These were previously used for evaluation and potential adapter selection. No new geometry checkpoint is selected on those documents. The old model still informed semantic zone assignments on other bills. Neither geometry learner ingests shipment strings, OCR token IDs, historical KIE predictions as decoder targets, old model parameters, or current KIE evaluation scores. It ingests numerical slot geometry, typographic summary, layout conditions, and masks.

The practical consequence is that the baseline can answer a historical-recipe question with these dependencies disclosed. It cannot alone establish generalization to entirely unseen form families. The private register `sensitivity.jsonl` contains every current evaluation row and its group, with no answer text. Its SHA-256 is `93e1a0d5e767fb7e91959e1022f6a9c68c2d49c1f5ccb6f449137ab5dd8000cd`. Keep the full fixed metrics. Additionally, compare both arms with identical exclusions.

| Register field marking exclusions | Remaining Val | Remaining Ext |
|---|---:|---:|
| `exclude_teacher_linked` | 59 | 88 |
| `exclude_legacy_linked` for the older V4 pool | 58 | 88 |
| `exclude_teacher_val_and_links` | 0 | 88 |

These are exposure sensitivities. The last row is specific to the R33 teacher and cannot remove broader prior project familiarity with Ext.

## What happens if we strip the old target anchors

To measure the cost of discarding historical semantic inputs, I kept OCR, raster, document and archived extractor fixed and reran the extractor with an empty target. Counts are slot observations. The anchor-assisted geometry is a reproducible reference without human certification.

| Training covers | Delivery-agent slots before → after | B/L references | Freight terms | All present slots |
|---|---:|---:|---:|---:|
| 619 R33-predicted | 211 → 84 | 600 → 495 | 266 → 180 | 9,880 → 9,417 |
| 332 direct-label controls | 90 → 45 | 330 → 295 | 137 → 90 | 5,230 → 5,037 |

Every one of the 619 predicted covers changed numerically, including 240 changed categorical conditions. They lost 469 prior slots and gained six others. Among slots present in both outputs, 1,756 had rectangle IoU below .5. The corresponding 332 direct-label controls lost 194 slots and gained one, with 986 shared slots below .5 IoU. The directed losses argue against simply blanking all teacher inputs. They do not establish that the teacher was always correct. In the historical continuation encoder, removal of targets changed no flow-state coordinate over 702 training continuations from non-gold bills. It changed conditions on 679, including propagated information about the cover. Changing only the continuation targets would not remove the indirect dependency.

A direct-label-only variant can use 348 eligible sources without predictions. The existing split leaves only four multipage validation donors and five continuation pages. Regrouping within the 348 while protecting the same bank families leaves at most 29 held covers and 12 held continuation pages. Training would then have 319 covers, 334 continuations, 45 observed condition combinations and one UAE label. The data reduction and different validation strength would confound a direct attribution to teacher quality. No additional model was fitted for this sensitivity.

## The four-stage fit

I restored the historical XL base cover schedule, long continuation base schedule and two V4 inpaint configurations from the archived JSON reports. Both base stages begin with random initialization. The inpaint stages warm only from those two newly written files. No old checkpoint, precomputed optimizer state, learned embedding, external KIE score or historical unrestricted sequence counts enter the retrain. All phases use classifier-free conditioning with the corridor included, minibatch optimal transport and the original schedule-free AdamW configuration. Condition dropout is 0.15 and batch size is 64. Cover and continuation trainer seeds are 3741 and 3811. Cover and continuation models use 21 and 14 fixed slots respectively, 192-wide hidden states, six heads and four layers.

I first tested the complete four-stage path at six epochs per stage, totaling 11.82 trainer seconds. These outputs are kept separately and cannot pass the generation guard. I then ran every planned epoch of the four historical schedules. All four checkpoint decisions use minimum validation velocity MSE after the trainer's configured initial period. Overlap is diagnostic. The warm-start grid mixes masked and unmasked examples, so comparing rows across phases as if they were the same loss would be misleading.

| Stage | Epochs | Updates | Selected epoch | Internal velocity MSE | Overlap objective | Trainer seconds |
|---|---:|---:|---:|---:|---:|---:|
| Base cover | 1,500 | 22,500 | 933 | .08171 | .002822 | 582.02 |
| Base continuation | 600 | 10,200 | 333 | .09553 | .012999 | 534.85 |
| Mask-conditioned cover | 1,500 | 22,500 | 220 | .08250 | .007975 | 851.10 |
| Mask-conditioned continuation | 1,000 | 17,000 | 41 | .08939 | .025780 | 642.07 |

A new CPU process loaded all four saved weights and reconstructed the eight fixed validation time points, noise and masks using the independent validation membership. The 12 recorded values reproduced at the reports' precision, including the two additional breakdowns for each masked model. For the cover, empty-mask and inpaint MSE were .12296 and .06901. For continuation they were .12797 and .07653. These are specific to the fixed grid. The CPU replay took 2.31 seconds for the checks after import, with 647 MiB peak host memory.

Total reported trainer time was 2,610.04 seconds on a shared GPU. Peak PyTorch reserved memory was 200 MiB, excluding driver context, and peak process RSS 1,713 MiB. Other experiments shared the GPU for much of the run. These figures describe this rebuild and cannot establish a hardware throughput improvement.

The local guard in `scripts/r38_baseline/ancestry.py` checks a reviewed SHA-256 chain from the release receipt through both run scripts, five model-code files, historical configuration reports, exact source manifests, source data, membership, prior, four checkpoints and four reports. It runs once per build. Three complete checks took .420, .395 and .403 seconds with 15.8 MiB peak RSS. The dedicated tests passed 17/17 including replacing each base or inpaint weight, changing the bank, membership, prior, original report or training code, modifying adjacent receipt hashes and removing a file. Ruff and formatting checks passed.

| Private release file | SHA-256 |
|---|---|
| `dataset/manifest.json` | `c6fa4be9381ab377a4aa92e5e36400843cc75ba39f9ab8466a51f014de974507` |
| `dataset/page-sequence-prior-v4.json` | `799c69efb043b601740dc9b441293966c5eeb273608fa70e1914bffabcc0a2c2` |
| `trained/stage1-page0-dit/macro_layout_dit_flow.pt` | `42fd96449f86747ea8d65dd5e9a9849227e12309b605cd5df23828aea9ef52a9` |
| `trained/stage2-continuation-dit/continuation_page_dit_flow.pt` | `038221361007d85a847aa36d6d8e2bfbb7e352e57f179c8933801daa4377ff46` |
| `trained/fit.json` | `28b2b8355b2ebda623d6bd8bec695df42fa86593d6e98e4110d55c7f2cbb0a76` |
| `seal.json` | `9642aac7116d5f20f3bc79ec29687492c3763bccaadf55892ec13f52e1d8fdc8` |

## Same-request check against the older V4 model

This checks numerical behavior before the placement, approval, privacy and KIE stages. The original weights enter this diagnostic only. Both generators received the 200 parent conditions in register order, explicit parent continuation archetypes, the same rebuilt 200-parent sequence prior and novelty references, and the same sampling controls. The five operations each produced 200 bills with 392 pages. A separate 12-parent check covered 20 pages per operation. We used unmodified parent conditions for these controls. The earlier qualification experiment's newly sampled shipments can have different planned page counts.

Sampling used CPU, batch size 64, seeds 20261226 plus the starting offset in the panel, 24 steps for ordinary sampling and inpainting, guidance 1.45 for ordinary cover and continuation sampling, 1.35 for inpainting and edits, and start .45 for edits. Each candidate received the requested condition and sequence. Each model produced 1,000 distinct cover vectors across the five full-bank operations. All 1,000 paired cover vectors changed between models.

The distance is mean absolute difference over the 84 coordinates of the decoded 21 cover slots, four per slot. The metric includes the codec's representation of absent slots. It measures the extent of numerical change. It cannot certify physical or OCR quality.

| Operation | Original median distance to nearest bank cover | Refit median | Original median to request parent | Refit median |
|---|---:|---:|---:|---:|
| Fresh | .06050 | .06179 | .10544 | .09956 |
| Edit | .03574 | .04204 | .03976 | .04586 |
| Upper pinned | .04005 | .04581 | .04053 | .04665 |
| Lower pinned | .04247 | .04740 | .04819 | .05306 |
| Local pinned | .02342 | .03006 | .02370 | .03006 |

Two original fresh proposals and zero refit proposals fell below the .015 nearest-bank distance. Neither model produced an edit outside the historical .008–.16 parent distance interval on this panel. Across 4,772 present requested cover pins, the original and refit proposal-to-parent IoUs agree exactly. Means were .9906 upper, .9932 lower and .9913 local. None fell below .5. The comparison took 141 seconds for the original and 130 seconds for the refit, using one CPU thread with peak RSS under 670 MiB per process. Concurrent workloads varied.

This establishes that the new geometry models can produce diverse proposals with the intended control behavior. These distances cannot tell whether proposals place observations correctly. In particular, high pin IoU may come from the deterministic pinning mechanism. The usable movement of actual OCR boxes, evidence preservation, owner attribution and final training effects require their own checks. No KIE training or paid calls were used for this geometry rebuild.

## Local reproducibility

The private checkpoint folder `r38-baseline-build-20261226/ancestry` contains `README.md` with commands, `runtime.py` and `train.py` for assembly and the GPU fit, `certify.py` for the release, `validate_model.py` for independent CPU verification, the membership and sensitivity registers, and the diagnostic scripts and logs. In particular, `legacy_replay.py`, `r33_replay.py`, `bank_gold.py`, `silver_replay.py`, `vector.py` and `anchors.py` reproduce the label-dependency probes. `sensitivity.py`, `direct.py`, `exposure.py` and `repeated.py` reproduce the exposure checks. `comparison.py` runs the side-by-side proposal comparison. Only aggregated counts and file digests are recorded in this note.
