# Reading the punctuation and upper-caption differences

27 December 2026

**The first integrated builds genuinely changed the punctuation profile.** Most of the measurable movement came from the printed form. Quantity headings lost nearly all optional unit annotations. Abbreviated administrative labels were common even where there was space for complete wording. The remaining lexical difference involves many parts of the form, including how adjacent fields and table headings are organized. A good score on punctuation alone cannot establish that the generated documents match real stationery.

## Comparison and controls

I used the original `certify_layer1c_full_audit.py` functions for furniture extraction, ROC AUC, five-fold logistic regression and TF–IDF. I verified the upper strings and punctuation vectors against a separate reconstruction of the eligible OCR regions. Higher AUC here means **easier to distinguish from real**. These measurements do not measure key information extraction accuracy.

Every synthetic arm requested 150 cases. The earlier 500-profile pilot used a different seed. Reference, candidate and the intermediate build called `final` used the same scenario seed sequence. The last of these precedes the printed-caption revision. The real diagnostic set is the 149 R35 validation and extended-validation records. The 600 R34 training records supply independent estimates of visible conventions. No held-out wording was copied or used as an authoring dictionary.

| Build | Raw covers | Accepted | G3 punctuation | G4 masked text | Caption words only | Caption words + pairs |
|---|---:|---:|---:|---:|---:|---:|
| Earlier 500-profile pilot | 150 | 103 | .6027 | .9870 | .8750 | .9668 |
| Frozen reference | 149 | 104 | .5855 | .9886 | .8821 | .9773 |
| First integrated candidate | 148 | 113 | .6740 | .9917 | .8904 | .9730 |
| Intermediate `final` | 149 | 129 | .6620 | .9944 | .8953 | .9759 |

Scores in that table use the accepted cohorts. G3 counts ten punctuation patterns per 25 characters on qualifying upper cover regions, before the target mask. G4 retains the upper regions after removing likely target text by a bidirectional normalized substring test on strings at least four characters long. Both views exclude long regions, lower content and selected legal language. They do not measure the whole document. The caption vocabulary is a diagnostic subset of the masked text. The scorer concatenates surviving regions and filters the words before building pairs. Consequently a reported pair can bridge several words or fields.

The scorer selects the vocabulary and computes IDF on the pooled comparison before cross-validation. Scores are descriptive of this sample. The folds are document-level and allow related forms on both sides. A random size-150 draw from real training scored .7446 on full G4, .7132 on caption words and .6937 on caption words plus pairs against the 149 real diagnostic bills. Different cohorts and different target schemas can make even two real populations distinguishable.

## Checking the first G3 change

I matched by document ID and verified equal scenario seed, mode, form style and scan setting. Only 86 of 149 reference and intermediate covers had identical ordered roles and boxes. No matched cover kept the same stationery profile ID across those two builds. A same-seed comparison controls scenario mix but leaves multiple generator changes coupled.

| Paired comparison | Count | Reference G3 | Revised G3 | Mean change over 40 fold seeds | Change using training controls |
|---|---:|---:|---:|---:|---:|
| Reference to candidate, all paired | 148 | .6015 | .6374 | +.0494 | +.0390 |
| Both accepted | 96 | .5886 | .6543 | +.0907 | +.0521 |
| Reference to intermediate, all paired | 149 | .6189 | .6523 | +.0493 | +.0375 |
| Both accepted | 101 | .5891 | .6531 | +.0767 | +.0455 |

The first two score columns use the audit seed on the matched raw records. Each training-control repeat draws 149 of 600 training bills without replacement. Fold repeats use seeds starting at 20261227. Across 200 repeats drawing 80% of the paired records and 80% of the real comparison, the intermediate minus reference difference was positive on 200 of 200 all-paired draws and 199 of 200 both-accepted draws. The middle 90% ranges were +.0247 to +.0870 and +.0475 to +.1243 respectively. This is a sensitivity check on one generated panel. Independent generation seeds and carrier groups remain untested here.

### Separating form text from entered values

I checked that the blank text lines were an exact prefix of each filled vector cover. I then repeated the punctuation experiment on vector text selected by the same upper-region rules, using the form's region IDs to identify the source of each line. These are pre-OCR substitutions of feature inputs, with character denominators recomputed. There is no claim that a physically re-typeset hybrid would have exactly this score. The comparison to real OCR is held fixed across the substitutions. The results are means over 20 fold seeds.

| Source used for the 149 paired covers | vs real diagnostic | vs training controls | vs real diagnostic on 86 identical layouts |
|---|---:|---:|---:|
| Reference | .5714 | .6800 | .5575 |
| Intermediate | .6169 | .7114 | .5972 |
| Intermediate with reference entered lines | .6195 | .7091 | .6154 |
| Intermediate with reference blank lines | .5760 | .6881 | .5583 |
| Intermediate with reference blank cargo headings | .5983 | .6993 | .5638 |
| Intermediate with reference blank cargo headings, export and other references, B/L and booking fields | .5788 | .6879 | .5466 |

The direction also holds for the first candidate. Its all-paired scores were .5681 reference, .6147 candidate, .6137 replacing only entered lines and .5764 replacing only those five blank roles.

On the 149 covers, eligible blank periods rose from 742 to 855, while entered periods moved from 1,126 to 1,128. Blank opening parentheses fell from 260 to 203, including a loss of 69 in cargo headings alone. There were also changes in entered cargo, including 80 more colons and 56 fewer commas. In a separate OCR feature test, replacing only period density by the reference value reduced intermediate G3 by .0239 on average over ten seeds. Replacing only opening parentheses reduced it by .0101 and only commas by .0059. These contributions interact. They cannot be added to predict a new sample score.

## Why the caption difference persists

On the intermediate 129 accepted bills, the upper region screen retained 5,578 regions before target masking. I linked OCR strings to normalized vector text only where the matching candidates agreed on region ID, role and entered versus blank origin. Ambiguity stays unassigned. Of 2,381 unique-origin blank regions, 311 were removed by the target mask. Of 2,755 entered regions, 2,378 were removed. The other 442 were ambiguous or unmatched. Of 4,265 surviving caption-vocabulary words, 3,910 traced to blank text, 251 to entries and 104 were unassigned.

| Pair evidence added to caption words | First candidate | Intermediate |
|---|---:|---:|
| None | .8904 | .8953 |
| Adjacent words within one OCR region | .9688 | .9666 |
| Any consecutive filtered pair within one OCR region | .9722 | .9714 |
| Cross-region pairs only | .9483 | .9529 |
| All filtered pairs | .9730 | .9759 |

The ablation rebuilds the same counts, pooled vocabulary, IDF and logistic classifier after restricting pairs. Full G4 on the intermediate was .9914 using only within-region pairs and .9944 using every pair. The large difference already exists within individual regions. Pure reading-order changes could address some signals while leaving most of this test intact.

Of 4,136 filtered caption pairs, 1,253 were literal neighbors within one OCR region, 809 skipped words within a region, 993 spanned consecutive regions and 1,081 bridged nonconsecutive regions. A few diagnostic examples show why the correct intervention differs by origin.

* `voyage_port` occurred on 43 of 129 bills. Thirty came from adjoining vessel/voyage and loading-port regions, and the remaining 13 crossed omitted regions. Changing a string called “Voyage Port” would miss the source.
* `consignee_negotiable` occurred on 29 bills. All 29 bridged other words within a consignee caption. The vocabulary filter loses words needed to interpret the qualification. The legal meaning must survive any revision.
* `weight_measurement` occurred on 83 bills. Seventy-seven instances joined neighboring regions belonging to cargo headings. This measures a grid convention.
* `refs` occurred on 27 bills. Of 29 occurrences, 15 traced to export labels, nine to other reference fields and five could not be tied to a single origin. This one is an authored abbreviation.

I grouped the existing diagnostic vocabulary by topic, retained unigrams and pairs internal to each topic, and repeated the same classifier. Over ten draws with 149 real training controls, the intermediate scores were .9332 for cargo, .8816 for document and service terms, .8804 for routing, .8402 for party terms and .7603 for references. With every feature containing any reference or cargo word removed, the remaining caption features still reached .9651 compared with .9877 for all features. Topics overlap semantically and word labels are only proxies for physical regions. This control establishes a distributed gap.

## Training evidence for practical changes

These counts use unmasked, upper-45%, at-most-85-character first-page OCR regions. They normalize punctuation and case, collapse numeric prefixes and count **covers with at least one match**. The counts cover common variants. Role annotations are incomplete. A wrapped or fused heading may move between categories.

| Visible convention | Real train 600 | Reference 149 | Candidate 148 | Intermediate 149 |
|---|---:|---:|---:|---:|
| Export reference or references | 320 | 69 | 66 | 67 |
| REFS token | 0 | 24 | 44 | 45 |
| BOOKING NO | 247 | 41 | 46 | 46 |
| BKG variant | 6 | 16 | 19 | 20 |
| B/N | 0 | 6 | 8 | 8 |
| GROSS WEIGHT | 225 | 74 | 99 | 100 |
| WEIGHT by itself | 157 | 3 | 1 | 1 |
| Common weight and unit on one line | 72 | 32 | 7 | 7 |
| Common volume and unit on one line | 37 | 25 | 5 | 5 |
| Combined kind-of-packages and marks prompt | 136 | 0 | 0 | 0 |

**Use actual available space.** The [Clerk](../../src/document_ocr/synthesis/flow_v8/clerk.py) chooses compact captions based on box width below 118 points, height below 24 points, or beside placement. The profile supplies distinct long and short strings. On the first candidate, estimating text width at each original font and point size, from the printed left edge to the nearer of the cell boundary or next line overlapping vertically, reserving 2.4 points, an uncondensed expansion fit 15 of 15 abbreviated export headings, 25 of 37 other references and 19 of 26 abbreviated booking headings. The expansion test used REFS → REFERENCES, BKG → BOOKING and B/N → BOOKING NO. This is a feasibility screen. Any actual change must also check wrapping, owner, current punctuation, neighboring values and the renderer's exact padding. The [stationery bank](../../src/document_ocr/synthesis/flow_v8/stationery_bank.py) should retain distinct shipper, carrier, forwarding and generic meanings.

**Separate optional units from mandatory evidence.** On covers with upper cargo headings and a style other than bare-under-header, visible unit terms fell from 46 of 106 reference covers to zero of 106 intermediate covers. There were nine upper bare-under-header covers in each group and all nine retained at least one unit token. The revision to [table delivery](../../src/document_ocr/synthesis/flow_v8/table_delivery.py) can express optional units while leaving bare values dependent on what was actually typeset. Avoid adding a unit if the corresponding values are heterogeneous, unknown or incompatible.

**Use coherent form families.** Of 157 training bills showing WEIGHT by itself, only two had a separate GROSS line above at an overlapping horizontal position within 3.5 text heights. Of the 136 with a combined packages and marks prompt, 132 had WEIGHT, zero had standalone GROSS WEIGHT, 136 had BOOKING NO, 134 had EXPORT REFERENCES, 134 had MEASUREMENT and 136 had a separate KGS region. This is a correlated convention. A short WEIGHT label drawn independently on every type of grid would fail to reproduce the association. Preserve unambiguous gross versus net semantics. Use a spanning prompt only where the covered columns or common writing area have those functions.

That missing family is important but insufficient to explain G4. When removing all 136 matching training bills and still drawing 149 training controls per comparison, the intermediate caption score moved from .9912 to .9869 and full G4 from .9983 to .9981 over ten repeats. Against the 149 real diagnostic records, excluding the 14 matching covers and controlling both comparisons to 135 records moved the corresponding scores from .9753 to .9692 and .9944 to .9920.

## Revised production panel

The final comparison uses the subsequent `prod` build against the intermediate `final` build. All 149 generated IDs now match on **profile ID, ordered roles and boxes, seed, topology mode, scan and form style**. One fewer record passed the pipeline. All 128 that passed in production also passed in the intermediate build.

| Cohort | G3 | G4 full | Caption words | Caption words + pairs |
|---|---:|---:|---:|---:|
| Intermediate raw 149 | .6523 | .9932 | .9060 | .9739 |
| Production raw 149 | .6396 | .9917 | .8862 | .9700 |
| Intermediate on the same accepted 128 | .6604 | .9950 | .9033 | .9761 |
| Production accepted 128 | .6513 | .9934 | .8768 | .9723 |

On matched raw records the average G3 improvement was .0134 across 40 fold seeds, .0084 against repeated training controls. All 200 paired 80% subsamples moved in the same direction. On the common accepted records the corresponding means were .0116 and .0073. The direction is stable inside this panel. The improvement recovers only part of the change since the frozen reference.

The revised bank eliminated visible REFS from 45 of 149 to zero. Export reference headings rose from 67 to 81. Of 106 upper cargo-heading covers with the non-bare convention, 13 now visibly included unit terms. Single-region weight with a unit rose from seven to 17, volume with a unit from five to nine. All nine upper bare-under-header covers still had at least one unit token. The check counts occurrences, without judging every underlying dimension. The booking caveat remains. Twenty of 27 upper booking abbreviations could fit the tested expansion at the existing font size without horizontal compression.

Eligible blank line changes involved 15 covers for other reference fields, 15 for export references and 13 for cargo headings. Changed entered text included 17 service-contract cases and ten export reference cases, so the two builds are not a pure one-factor intervention. The pre-OCR punctuation score improved from .6169 to .6009. Restoring only the intermediate blank lines returned it to .6159. Restoring only the intermediate entries gave .6021. That agrees with the blank-line diagnosis.

The accepted-production score from adding only literal in-region pairs to caption words remained .9599. The corresponding full-text within-region score was .9899. Across ten draws of training controls, the cargo-only caption subset still scored .9287, routing .8841, document and service .8777, parties .8446, references .7199. Even with both reference and cargo features excluded the remaining words and pairs reached .9688. A future comparison should jointly vary form family, table spans, party qualifications, route-field grouping and actual writable space. Retain the train-only convention estimates and check new scenario seeds before making a general transfer claim.

### Reproduction

The private `r38-stationery-fixes-20261227/ancestry` workspace contains `lexload.py` for direct audit replay and line provenance, `lexpunct.py` and `pprod.py` for matched comparisons, `lexprov.py`, `lexswap.py` and `swapprod.py` for source substitutions, `pairprod.py` for case correspondence, `lexgrams.py` for OCR boundaries, `lexcal.py`, `lexweight.py` and `lexco.py` for training conventions, and `lexfamily.py`, `famprod.py` and `lexgroups.py` for sensitivity checks. Inputs were the saved manifests, first-page Paddle output, accepted records and original in-memory packet and renderer records. The checks involved no generation, weight updates or paid calls.
