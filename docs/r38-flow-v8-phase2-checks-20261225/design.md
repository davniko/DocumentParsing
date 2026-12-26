# Independent check of Phase 2 comparison design

[Back to the independent review](../r38-flow-v8-phase2-independent-review-2026-12-25.md) · [Local replay guide](replay.md)

The released samples show a large, reproducible improvement over the archived V8 baseline. The experiment also shows that inserting compiled real covers into the new pipeline leaves a substantial distance from Real-149. It cannot determine the share of the remaining error caused by the generator. The two arms have measurable downstream differences even where their distances from Real-149 are nearly equal.

## Which observations are paired?

The external `flow_v8_unified_audit_and_remediation_plan.md` lines 110–119 calls this a 2 × 2 and lists three conditions. The implemented benchmark in `scratch/run_phase2_benchmark.py` lines 189–283, 988–1000 and 1068–1120 produces two paired upgraded conditions. The two archive references use different shipments. The old Flow manifest and the new panel have zero common seeds. The published experiment contains no old Clerk replay on these generated covers or on the real cover structures. The published OCR comparison therefore cannot isolate the Clerk effect, the layout source effect at the old settings or their interaction. The accompanying independent review adds a crossed replay up to the vector stage.

I joined both manifests to all raw OCR records and accepted files, verified unique indices, every page ordinal and dimension, exact accepted OCR content, all 168 raw target and rendering-option pairs, the scan profiles, DPI, typography profile, desired freight grid, planned riders and legal-page requests. The pass counts are 151 both, 9 A only, 5 B only and 3 neither. The acceptance difference of 2.38 percentage points has paired exact McNemar p=.424 under independent discordant pairs. Repeated forms limit that assumption. It gives little evidence of a stable yield advantage.

The 100% evidence result on accepted rows repeats a condition for admission (`run_phase2_benchmark.py:661–709,908–930`). Running the evidence function directly on all original manifest targets with raw OCR flags 5/168 A and 6/168 B. These counts exclude other gates and cannot establish the sensitivity of the evidence function. Of the 151 common survivors, 66 have different final canonical targets after OCR alignment. Of 90 differing string leaves, 78 agree after removing punctuation and uppercasing ASCII alphanumerics. Twelve across ten pairs differ even under that normalization. Free-text alignment is intentional (`direct_layout/post_ocr_align.py:467–534`). The differences deserve review before treating those final labels as interchangeable.

## What changes when the cover changes?

B uses the compiled validation split filtered by effective cover role. Replaying the freight-stratified cyclic choice and checking every resulting style, aspect ratio and grid flag against the manifest reconstructs 93 skeletons, 91 originally F and two originally R, used across 52 isolation groups. Seventy-five skeletons appear twice and the largest group supplies 33/168 requests. The script does not retain the chosen source key in the manifest. This is reconstruction from current code and ordered inputs.

Only 1,268 of 2,857 leaves across unique B covers have V2 role grants and 1,288 have complete V2 coordinates including allocated sides. The rest can use proposal evidence. Tracing `flow_v8/renderer.py:900–1034` over the 168 B uses finds 166 cargo plans including 37 using default cuts and 82 freight plans including 13 using default cuts. For the other plans the code used 450 cargo and 281 freight verified gap midpoints, 34 and 12 measured cuts, and seven and two proposal starts. This control retains the compiler, inference from sparse evidence, the renderer and synthetic content. It is not a measurement of a pristine source form.

Only 89/168 pairs have identical style and all 168 aspect ratios differ at four decimal places. A has 120 full-ruled covers against 86 for B. `flow_v8/packets.py:104–116` reapplies packet style and aspect to secondary pages. `flow_v8/clerk.py:3175–3315` also adapts content and pagination to actual space. Overflow riders were added in 15 A documents against 41 B. Page counts differ on 57 pairs, B longer on 46, A longer on 11. Across all pairs B minus A averaged +0.214 pages, +5.16 cover OCR regions and −0.02196 percentage points in per-document median box height. Approximate 95% percentile intervals from 9,999 resamples of the 52 B groups were [+0.060,+0.325], [+1.25,+9.02] and [−0.03089,−0.00923]. These describe this panel under group resampling.

Metadata distinguishes legal backs from riders and agrees with the script's legal detector here. Among 61 accepted A riders, 21 have a center between 40% and 80% of page height, 30 end before 40%, and ten with an empty middle also have OCR below 80%. For 94 accepted B riders the counts are 39, 35 and 20. Empty middle alone cannot establish where content ends.

## Independent AUC replay and direct separation

I reproduced all 20 published AUCs to four decimal places using the original five draws and estimator. The phase script's 17 features differ from `scratch/audit_flow_v8_capabilities.py:154–195`. Phase 2 adds total regions and the two height quantiles, dropping maximum x, minimum y and maximum y. On cover-only rows page count is constant and total regions equals page-zero regions. The spread is P90 minus P10. After centering, the nominal 17 have rank 14 on stacked Real-149 plus A and B. The 26 features include target-relative counts.

| All-page AUC | Old V8 | A | B | R37 Option B |
|---|---:|---:|---:|---:|
| Phase 2 features | .9739 | .9103 | .9060 | .8071 |
| Earlier 17 on identical draws | .9371 | .8537 | .8555 | .7948 |

The old accepted baseline has 737 learned layouts among 1,488, compared with A's 137 among 160. Reweighting the old pool to 128 learned and 21 composed per draw, 20 draws, gives .9734 cover size and .9926 cover spatial AUC. The mixture change alone is unlikely to explain the large improvement. Other simultaneous changes remain.

The phase script assigns synthetic folds independently, using placeholder IDs for real groups (`run_phase2_benchmark.py:893–905`). Replaying the exact draws shows only 133–134 common pairs among each 149 A and 149 B rows. For 84–94 of 149 B test rows, training folds contained another use of the same compiled cover. For 116–128 they contained the same isolation group. This affects the interpretation of form generalization. Its .5000 real reference expresses chance. It does not evaluate an independent real holdout. Passing the same 149 rows twice into that unpaired procedure yields .268–.311 cover spatial AUC from splitting duplicates between training and validation. Co-locating copies restores exactly .500. This identity test does not invalidate unpaired AUC for independent corpora.

For the direct A versus B test I kept each pair and every repeated B group in one fold, using the repository logistic scorer, five folds, seeds 100–119, and pooled out-of-fold AUC. For the common-real comparison I sampled the same 149 of 151 joint survivors in both arms each time and randomly mapped Real-149 to the same fold assignments, with identical mapping for both contrasts. These assignments keep class counts balanced. There is no semantic pairing with Real-149.

| Measurement | Cover size | Cover transitions | Cover spatial | All spatial |
|---|---:|---:|---:|---:|
| Direct A versus B, all 168 pairs | .5500 | .4759 | .6201 | .6118 |
| Direct A versus B, 151 common survivors | .5415 | .4641 | .6152 | .6026 |
| Real versus A, common support | .7516 | .8070 | .8780 | .9002 |
| Real versus B, common support | .7927 | .7810 | .8808 | .9003 |

Direct cover spatial AUC is .6587 on 77 style-matched survivors, .6176 on 129 with learned A, .5944 excluding the largest group. With CV seed 100, 999 within-group arm-label swaps and refitting, the exploratory upper-tail frequencies are .020 for all pairs and .022 on common survivors, assuming group-level exchangeability. Neither fold repeats nor subset checks constitute independent replications. B is closer on transitions, A on width and height. Similar scalar distances from real do not establish equivalence.

A decisive follow-up would cross both Clerk versions with both cover sources on the same frozen scenarios, store the exact source assignments and requested versus realized page plans, and separate same-page controls from free pagination. Report pre-filter yield and matched survivors, group-disjoint outcomes, and a predeclared equivalence margin before attributing the residual. Keep the final extractor transfer check separate.

## Reproduction

The external inputs are `scratch/phase2_benchmark/{arm_a_flow_v8_upgraded,arm_b_val91_upgraded}`, including each generated manifest, raw OCR and accepted OCR, and the published report. Baseline and real paths are those in `run_phase2_benchmark.py:40–55`. The private analysis runs from repository root with H pointing to the brain report directory and the training virtual environment active.

```bash
export H CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD:$PWD/src
D=/tmp/dec25v8new/design
for f in design probe validity support self swap folds; do
    python -Bu "$D/$f.py" || exit 1
done
```

The support probe traces line events in the reviewed renderer version. Recheck line numbers if that file changes. These were CPU-only checks of existing records. No new OCR, generation or training was performed.
