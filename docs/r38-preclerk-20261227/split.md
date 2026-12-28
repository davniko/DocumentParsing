# What constitutes an unseen form?

I checked the V8.3 compiled train and validation files, replayed Mode B, joined the cover records back to the physical extraction index, and rescored saved topology checkpoints on CPU. No KIE evaluation documents enter the analysis. Counts concern the form generator's internal validation set.

## Distinct training units

The [compiler](../../src/document_ocr/synthesis/flow_v8/compiler.py) assigns each physical source PDF hash and page index a 16-character page key. I reconstructed that key and matched all 1,658 compiled staged covers to extraction-12823. For text comparisons I verified proposal digest, native reference and raster digest before reading the static-line owners. In the table, shipment denotes split_group_id. None of the observed non-null historical family IDs cross this boundary. Family IDs are missing for 422 training covers and six validation covers.

| Unit | Training | Validation | Shared |
|---|---:|---:|---:|
| All compiled pages | 3,214 | 175 | 0 |
| All shipment groups | 1,544 | 106 | 0 |
| Cover pages by staged F | 1,564 | 94 | 0 |
| Physical PDFs of those covers | 1,470 | 94 | 0 |
| Cover raster digests | 1,564 | 94 | 0 |
| Cover shipment groups | 1,413 | 92 | 0 |
| Cover isolation components | 296 | 54 | 0 |
| Cover canonical tree signatures with roles | 1,513 | 94 | 0 |
| Cover anonymized tree token sequences | 1,345 | 92 | 0 |

Anonymization replaces leaf roles with one unknown token and clears the six condition positions. Even searching the full domain training corpus, no validation **cover** has an identical anonymized sequence. Nine validation pages of other types do. The 2,434 distinct public pretraining sequences have two exact overlaps with domain training sequences and zero with any validation sequence. This test catches exact syntax replays. It cannot detect all similar forms or rule out source identity in a public dataset with no common source IDs.

Training includes 1,166 boundary-review and 398 development covers. All 94 validation covers are development cases. **The holdout cannot measure the quality of the excluded or boundary-review strata directly.** The largest isolation component alone contains 902 training covers across 843 shipment groups, including distinct major brands. Isolation components are conservative grouping links. Interpreting one as one issuer would collapse many firms. Conversely identical brand marks appear across multiple components.

The [training weights](../../src/document_ocr/synthesis/flow_v8/topo_lm.py) give the staged covers 39.0% of sampling mass. Conditional on a cover, inverse Simpson concentration (one divided by the sum of squared normalized masses) is 705 pages or 258 of 312 coarse visual clusters. At batch 64 under independent sampling with replacement, summing 1 − (1 − p)^(64 × steps) over cover probabilities gives expected unique cover exposure of 920 after 100 updates, 1,171 after 200 and 1,544 after 1,200. Training sees most examples. Repeated updates do not supply new families. The 46,085 leaf targets include 42,628 known and 3,457 unknown role tokens.

## How similar is the nearest training example?

I compared each validation cover with every training cover. Geometry uses the maximum one-to-one assignment of page-normalized rectangle intersections over unions, divided by the larger leaf count. Unmatched cells contribute zero. This ignores semantic labels and is an upper bound on the same assignment if role agreement is required. Static wording uses cosine on training-fit, within-word 4- and 5-character TF-IDF grams of all proposed static lines, uppercase letters only, with at least two training occurrences in distinct documents. The joint score maximizes the smaller of the two scores for the same candidate.

| Maximum over training | Median | ≥0.60 | ≥0.80 | ≥0.90 | ≥0.95 |
|---|---:|---:|---:|---:|---:|
| Compiler 16×16 edge cosine | .920 | 94 | 91 | 63 | 16 |
| Static wording | .853 | 83 | 57 | 41 | 30 |
| One-to-one geometry | .430 | 9 | 0 | 0 | 0 |
| Joint wording and geometry | .429 | 9 | 0 | 0 | 0 |

The densest coarse grids collapse distinctions. Of the 63 above .90 in that view, 60 have no geometric neighbor reaching .70. The strongest geometric match is .762. These results disfavor wholesale near-copying in validation at this resolution. OCR segmentation, shifting paper margins and uncertain labels can also lower scores for the same underlying template.

I took the first static brand-logo region with 3–64 letters after uppercasing and dropping nonletters, excluding six generic document labels. Of 82 validation marks extracted, **38 match 13 distinct training marks**. This detects repeat artwork, with incomplete recall for spelling variants. It cannot certify legal issuer identity. A conservative sensitivity slice removes any mark match, static score ≥.90 or geometric score ≥.60. It leaves 34 covers across 28 components. These are exploratory thresholds. Missing marks can survive the filter. The remaining 60 covers span 27 components, with one component present on both sides. Use this slice for diagnosis, never as a new independent test selected from the current validation set.

## Mode B and the meaning of novelty

I used the [four-band assembler](../../src/document_ocr/synthesis/flow_v8/compositional.py) unmodified on all 1,564 training covers. In 1,200 trials starting at seed 500, I cycled the three form styles by index modulo three, alternated freight grids and cycled sparse, medium and dense requests every two indices. These deterministic test requests are a stress panel, independent of production acceptance frequencies. I recorded the actual four source band entries at successful return. All requests returned, with 1,169 distinct whole-tree signatures and zero exact training signatures. Eighteen draws share an unordered role multiset with a training cover.

| Band | Entries | Distinct bank signatures | Signatures observed | Observed role sequences |
|---|---:|---:|---:|---:|
| Top | 118 | 117 | 89 | 51 |
| Route | 63 | 53 | 50 | 38 |
| Cargo | 40 | 7 | 6 | 1 |
| Footer including both grid states | 139 | 102 grid + 34 non-grid | 96 | 59 |

The raw product of 41,333,040 includes duplicates and incompatible combinations. Every component comes from training by design. Four distinct isolation components supplied 399 draws, three supplied 517 and two supplied 284. The largest contributing component provided a median 51.9% of leaves and at least 90% in 102 draws. Several bands can come from distinct pages in one component. This is **not** a same-document copy estimate. The cargo band does not include subsequent column generation, so one role sequence does not imply one table layout. Whole-signature novelty chiefly detects recombination.

## Does public syntax pretraining help on less familiar forms?

I rescored checkpoints for the first two seeds (41 and 42) using the actual validation tensors, teacher forcing and a CPU. I computed mean cross-entropy over scored tokens per page, then averaged pages within isolation component and gave components equal weight. The table shows public 400 syntax + 1,200 supervised steps minus the named comparator. Negative favors public pretraining. Each pair is seed 41 / 42.

| Comparator | All covers | 34 less familiar | 60 flagged |
|---|---:|---:|---:|
| Scratch 1,600 | −.0275 / +.0101 | −.0823 / −.0423 | +.0263 / +.0645 |
| Scratch 1,200 | −.0072 / +.0142 | −.0206 / +.0081 | +.0051 / +.0221 |
| Domain syntax 400 + supervised 1,200 | −.0286 / −.0140 | −.0268 / +.0058 | −.0317 / −.0328 |

The apparent advantage on less familiar forms against 1,600 scratch steps weakens against 1,200. Indeed, subtracting the first two rows shows scratch itself worsens on that slice between those checkpoints. A paired component bootstrap with 10,000 resamples (seed 772) puts the first row's less-familiar differences at approximate 95% intervals [−.127, −.036] and [−.098, +.009]. On that same slice and comparison, known-role loss alone changes by −.119 and −.001. This is worth testing with frozen stopping rules. These intervals describe sampling variation conditional on trained weights and chosen slice. They omit seed uncertainty and model selection. [Checkpoint selection](../../src/document_ocr/synthesis/flow_v8/trainer.py) already uses validation data. No independent improvement in generated layouts follows from teacher-forced loss.

## Coordinating the next evaluation

In the projected 260-document Clerk snapshot the 80 test documents share no PDF, shipment, historical family or isolation component with the other 180. Yet 19 of 80 repeat a brand mark from the Clerk training 120 alone. Of 80, 58 exact physical covers were in Flow training, 15 in Flow validation and seven in neither. This is legitimate for studying filling a known form. The [projector](../../src/document_ocr/synthesis/flow_v8/clerk_v2/real_projector.py) cannot by itself establish an unseen-carrier or end-to-end unseen-form test.

Before the next training comparison, freeze independently reviewed issuer and layout-family labels across both systems. Keep source and shipment groups intact, reserve entire issuers for one evaluation and unseen variants of known issuers for another, and report uncertain identities separately. Audit retrieved nearest pairs at several thresholds before locking the split. Hold out the same units from learned priors, compositional banks and prompt selection. Compare scratch and auxiliary arms at equal updates, equal downstream steps, and independently selected stopping points. Keep per-component results and weights alongside per-page scores, then verify actual generated layouts under identical requests and retry budgets.
