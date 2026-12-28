# Layer 1 qualification · Do vocabulary differences generalize to new populations?

**Yes. A classifier trained exclusively on earlier campaigns still separates new synthetic covers from separate real evaluation documents.** It uses only an allowlist of generic form words. Both the phrases surviving inside OCR boxes and the transitions between boxes carry information. Their signals overlap. Word count alone is weak.

This is a transfer test of an authenticity diagnostic. It does not measure a KIE model's learning or predict its F1. It also cannot replace the original [G4 decision](bars.md). That decision uses a broader vocabulary and a different evaluation protocol.

## What was held out

* Fit once per feature view on the historical 600 real R34 training records and the 126 plus 125 accepted synthetic records from the two earlier campaigns. The 851 examples determine token frequency, dictionary, IDF and classifier weights.
* Test against the 149 R35 real validation and extended-validation records and the independently seeded release, depth and local arms. The synthetic arms reuse the same fresh request panel. The paired comparison below uses the intersection accepted by all three. No rejected examples enter the classifier. Keep acceptance rates and other physical tests separate.
* I checked for overlap between fitting and evaluation inputs using document identifiers and hashes of the ordered first-page OCR regions. Neither check found an overlap. The real source-document identifiers were also disjoint. This does not prove unseen issuers, template families or unrelated shipments. Some stationery profiles are reused. I separately evaluated the subset with no prior use of the same profile ID in either accepted fitting set.
* I reproduced the [existing diagnostic's upper text selection](file:///C:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/scratch/certify_layer1c_full_audit.py#L463). Use the first page, center at most 45% of page height, stripped length at most 85 and the same legal-expression and bidirectional target-overlap exclusions. In native OCR order, keep lowercase ASCII alphabetic runs of at least two characters only when on the fixed 96-word caption allowlist. I checked the resulting word sequence against the original implementation on every document. All feature views, including the target-mask control, use only those generic words. Neither terms nor per-document scores are exported.

## Model and interpretation

Within-region pairs link consecutive retained words in the same OCR box. Cross-region pairs link the final retained word in one box to the first in the next caption-bearing box in native order. This can bridge excluded words or entire boxes. A stricter variant disallows crossing a removed alphabetic token. A further control requires two truly consecutive native OCR boxes and endpoints whose original alphabetic tokens survived. These tests are blind to absolute x, exact distance and visual cell boundaries. Two adjacent OCR boxes need not share a cell.

The main feature is the same flattened caption word plus adjacent pair representation as G4, constrained to that allowlist. The split variant gives distinct coordinates to within and cross pairs. For each feature set I used document frequency ≥3, at most 2,500 entries, a deterministic tie order, raw counts multiplied by log((1 + training size)/(1 + training document frequency)) + 1 and L2 normalization. The size-only control uses just the three unnormalized totals for words, within pairs and cross pairs. I fit unweighted logistic regression with unit L2 penalty on coefficients, free intercept and L-BFGS-B. Every fit converged. Empty transformed rows stay in the denominator with intercept-only scores.

AUC is the probability that a random accepted synthetic cover receives a higher synthetic score than a real evaluation cover, awarding half credit to ties. Reported 95% intervals are percentile intervals from 4,000 resamples of real and synthetic documents with replacement, paired across feature comparisons and shared IDs for the common-arm comparison. They condition on these trained classifiers and omit uncertainty due to retraining, recurring families and the small number of historical campaigns.

## Held-out performance

| Feature view | Fitted terms | Release (122) | Depth (116) | Local (115) |
|---|---:|---:|---:|---:|
| Totals only | 3 | 0.560 | 0.535 | 0.521 |
| Word presence only | 89 | 0.883 | 0.851 | 0.852 |
| Word counts | 89 | 0.902 | 0.874 | 0.878 |
| Within pairs | 268 | 0.977 | 0.972 | 0.974 |
| Cross pairs | 721 | 0.966 | 0.965 | 0.958 |
| Words + within | 357 | 0.976 | 0.964 | 0.969 |
| Words + cross | 810 | 0.962 | 0.954 | 0.956 |
| Words + all pairs | 1002 | 0.978 | 0.973 | 0.976 |
| Words + both pairs tagged by boundary | 1078 | 0.982 | 0.978 | 0.980 |
| Stricter within | 179 | 0.951 | 0.949 | 0.955 |
| Stricter cross | 403 | 0.956 | 0.953 | 0.944 |
| Strict endpoints on consecutive native regions | 254 | 0.934 | 0.927 | 0.918 |
| Words + all pairs without target exclusion | 1161 | 0.991 | 0.983 | 0.989 |

| Held-out cohort | Words + all pairs | Gain over words alone | Cross pairs minus within pairs |
|---|---:|---:|---:|
| Release | 0.978 [0.962, 0.990] | 0.076 [0.050, 0.105] | -0.010 [-0.030, 0.008] |
| Depth | 0.973 [0.956, 0.986] | 0.099 [0.068, 0.133] | -0.007 [-0.028, 0.013] |
| Local | 0.976 [0.960, 0.988] | 0.097 [0.065, 0.132] | -0.016 [-0.039, 0.006] |

## Same accepted requests and different profile IDs

| Arm | Common requests | All pairs + words | Difference from release | Unseen profiles, pages | Unseen profiles, AUC |
|---|---:|---:|---:|---:|---:|
| Release | 102 | 0.980 [0.966, 0.991] | Reference | 26 | 0.982 |
| Depth | 102 | 0.974 [0.957, 0.987] | -0.006 [-0.019, 0.006] | 26 | 0.966 |
| Local | 102 | 0.975 [0.957, 0.987] | -0.005 [-0.018, 0.006] | 27 | 0.972 |

The matched arm comparison uses identical request IDs and the same real reference. The unseen-profile columns instead use every qualifying page in each individual arm, and still compare to all 149 real pages. Different IDs can share similar phrases and conventions.

The 251 earlier synthetic examples use 235 distinct profile IDs. There are 72 repeat occurrences beyond the first of each flattened caption stream among the 851 fitting records. Eight evaluation real pages share a filtered sequence with at least one fitting page. None of the fresh synthetic pages does. Recomputing the combined AUC on the remaining 141 real evaluation pages gives .977 release, .972 depth and .974 local. Exact string repetition cannot account for this result.

## What survives perturbation

I held the old fitted weights fixed and shuffled both test populations independently within each document, averaging AUC across 24 permutations. One control permutes whole caption-bearing regions, preserving all internal pairs. Another permutes retained words within each region, preserving local word counts and changing some endpoints as well.

| Pairs | Test order | Release | Depth | Local |
|---|---:|---:|---:|---:|
| Within | Original | 0.977 | 0.972 | 0.974 |
| Within | Regions shuffled | 0.977 | 0.972 | 0.974 |
| Within | Words shuffled | 0.848 | 0.814 | 0.821 |
| Across | Original | 0.966 | 0.965 | 0.958 |
| Across | Regions shuffled | 0.703 | 0.678 | 0.676 |
| Across | Words shuffled | 0.851 | 0.843 | 0.836 |
| All with words | Original | 0.978 | 0.973 | 0.976 |
| All with words | Regions shuffled | 0.968 | 0.951 | 0.957 |
| All with words | Words shuffled | 0.931 | 0.911 | 0.919 |

For a location check I fitted a separate words-plus-pairs model within each of three vertical slices. Native order is preserved within each slice. The single-campaign controls refit on the same 600 real examples and only one of the earlier accepted synthetic panels.

| Alternative fit | Fitted terms | Release | Depth | Local |
|---|---:|---:|---:|---:|
| Top 0–15% | 289 | 0.880 | 0.877 | 0.858 |
| Middle 15–30% | 356 | 0.885 | 0.872 | 0.879 |
| Lower 30–45% | 558 | 0.913 | 0.913 | 0.906 |
| Earlier panel one alone | 917 | 0.978 | 0.972 | 0.973 |
| Earlier panel two alone | 915 | 0.973 | 0.965 | 0.968 |


## What the interventions distinguish

**Phrase conventions are an actionable source of separation.** The score from pairs inside a recognized region is high even without any pair crossing between regions. Within-region order shuffling lowers that score appreciably. Repeated combinations and how text ends up in one OCR region both warrant investigation. The stricter adjacent-word controls retain much of the difference. The lower band is the strongest of the individual slices, with substantial separation in each of the others too.

**The order in which caption-bearing regions meet is a second diagnostic.** The drop under region shuffling verifies sensitivity to the original sequence. However the consecutive-native-box control is weaker than linking the next selected caption-bearing region. Some of the G4 effect depends on how the measurement skips content. Neither statistic isolates physical adjacency from fragmentation, missing recognitions, the visible role inventory, or the choice of heading strings.

**The two signals cannot be added.** Combining all pairs adds relatively little over within pairs alone. The between-arm differences on shared accepted requests are small relative to their paired intervals. The samples do not demonstrate that changing cover topology or geometry alone resolves this lexical mismatch. Likewise they cannot establish which transformation would help an extractor. Removing the target-overlap exclusion keeps high separation under the same restricted vocabulary. This argues against a masking-only explanation, while leaving possible differences in content and schema mix.

A discriminating next comparison would keep the shipment, tree, region allocation, typography and scan draw fixed. Vary only the choice of coordinated captions from verified role-compatible families. Record which intended words survived inside one box and which crossed into others. Then hold wording fixed and vary wrap and segmentation conditions. Measure both phrase views with the frozen dictionary alongside heading-to-field accuracy, physical checks, diversity and full-page evidence survival. Randomizing word order would undermine the meaning of the forms and is useful only as a control.

## Reproduction

[Aggregate results](transfer.json) include empty-vector denominators, single-campaign fits, profile overlap and paired intervals. No raw captions or fitted terms are included. The local read-only analysis is in `~/.local/share/documentparsing/checkpoints/r38-layer1-qualification/transfer`. Under the same training interpreter and private qualification environment, run `ALL=1 python final.py`, followed by `ALL=1 python duplicates.py`. Use the project root as working directory and include the qualification directory on the import path. The selection helper is `substitution.py`, with no scoring arguments. I used one numerical thread, NumPy seed 20261228 and SciPy optimization. The main probe took 18.58 seconds at peak RSS 999,288 KiB. I verified the diagnostic's restricted text on each input, exact identity of the within-region result after permuting region order, complete accepted-set counts and optimization convergence. No model checkpoints, data or production code changed.
