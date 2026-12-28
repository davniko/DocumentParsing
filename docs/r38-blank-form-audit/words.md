# R38 blank covers • do equivalent fields sound alike?

The strongest remaining language distinction in this comparison is **how the form labels combined vessel and voyage information**. A second is how much information is printed beside the consignee and notify prompts. These survive fixing the set of fields, using each once in a fixed order, and discarding the spelling, punctuation and sequence of every word outside a 96-word generic caption vocabulary. The two port captions provide a useful negative control. The same test has almost no power there.

This is a test of static headings. There is no shipment target, answer removal, entered text, filled-page OCR, shipment acceptance gate or downstream extractor in the comparison. Prior [filled-page transfer results](../r38-layer1-qualification/transfer.md) use a different task and reference population. The AUCs cannot be subtracted to allocate credit across layers.

## Fixed-role experiment

An AUC of .80 means a score learned from earlier examples ranks a fresh synthetic heading set as more synthetic than a real set in 80% of cross-source comparisons, counting ties at half. These are separability diagnostics. No absolute realism threshold is implied.

| Exactly one of each heading | Eligible real | Fresh synthetic counts in arm order | Release | Depth | Local |
|---|---:|---|---:|---:|---:|
| Shipper | 53 | 150 / 150 / 150 | .590 | .581 | .597 |
| Consignee | 64 | 150 / 150 / 150 | .744 | .754 | .763 |
| Notify | 55 | 150 / 150 / 150 | .698 | .692 | .687 |
| All three parties | 45 | 150 / 150 / 150 | .762 | .758 | .763 |
| Loading and discharge ports | 47 | 150 / 150 / 149 | .500 | .497 | .503 |
| Receipt and delivery places | 42 | 117 / 98 / 100 | .591 | .590 | .566 |
| Combined vessel and voyage | 43 | 80 / 80 / 82 | .871 | .867 | .871 |
| All three parties and combined vessel and voyage | 31 | 80 / 80 / 82 | .934 | .931 | .934 |

The last row is a post hoc localization experiment. Its 31 real pages span only 16 isolation groups. Keeping those **same pages**, the release scores are .566 shipper, .850 consignee, .824 notify, .870 vessel and voyage, .879 parties together and .934 all four. That distinguishes the added signal from selection into a different population. For example, requiring both ports as well as all three parties raises release AUC to .846 on 33 real pages, but that comparison changes the cohort. There is no persuasive evidence for changing the port wording.

* The release party-triplet 95% resampling interval is .596–.882, the port pair .490–.510, combined vessel and voyage .762–.952 and all four .812–.998. The 2,000 replicates resample real isolation groups and synthetic edition IDs separately with replacement, leaving fitted scores fixed. Overlap between arms, training dependence and exploratory selection of the quartet prevent interpreting these as independent replications or formal discovery intervals.
* For every possible real and synthetic pair, I also scored just the intersection of legible single-occurrence roles, in canonical order. This includes up to 14 roles, with synthetic headings required to agree with blank OCR. Rank fractions are .853 / .844 / .847 over 10,714 / 10,716 / 10,713 pairs with 6.80 / 6.67 / 6.72 shared fields on average. These comparisons cover 72/94 real and all 150 synthetic pages per arm. The other 22 real pages supply no comparable pair under this screen. The pairs reuse pages. This statistic is a conditional win fraction. The comparisons use different subsets of fields.
* Restricting those pairs to the same broad instrument family gives .878 / .869 / .875 on 70 real pages. I grouped master, house and generic bills together, with sea waybills and multimodal documents separate. Unknown real types cannot enter this check. Carrier, geography and template family differences remain plausible contributors.
* A score using only the 14 marginal role-presence indicators on all pages gives .445 / .412 / .440. The earlier directions of marginal differences transfer poorly. That weak test says little about higher-order layout composition.

## What is actually different?

### Combined vessel and voyage

The static heading contains the three-letter voyage stem after concatenating alphabetic characters on **22/43 real validation** covers, **356/524 real training** covers, and **88/152** training observations independently matched to an exact PDF text sequence. The fresh counts are **72/80, 75/80 and 76/82**. The combined role never co-occurs with a separate vessel-only or voyage-only role on the 43 validation or 242 synthetic observations. The real role describes the function assigned to a compartment. A printed caption can name one concept without spelling out every concept associated with it. These observations cannot establish the exact ownership of any entered voyage.

An independent check counts headings whose retained vocabulary is exactly the two generic vessel and voyage words. This occurs on 7/43 validation and 14/152 PDF-confirmed examples, compared with 43/80, 48/80 and 52/82 synthetic ones. Even comparing only headings that mention the voyage stem on both sides gives .823 / .787 / .809. Restricting to the same number of distinct allowed words gives .766 / .781 / .784. Requiring exactly equal alphabetic length cuts these to .605 / .623 / .662 on a smaller subset of 21 real pages. Length, explicitness and phrasing all matter.

The skew is visible before printing. Of all 500 stationery editions, 471 full and 469 compact alternatives include the voyage stem. The generic two-word set accounts for 253 full and 399 compact choices. All 242 printed synthetic examples match one of their assigned edition's two alternatives after alphabetic normalization. The [compact selector](../../src/document_ocr/synthesis/flow_v8/clerk.py#L5233) predicts the observed text on 241/242. Hypothetically using full alternatives everywhere yields .860 / .863 / .860 for this role. Using compact alternatives gives .881 / .890 / .889. These replays score text only, disregarding fit and compatibility. Changing the compact threshold alone has little leverage.

**A stronger fixed-edition check** gives an exact limitation on that intervention. Of the 500 editions, 469 require the voyage stem under both alternatives, 29 omit it under both, and only two offer a genuine choice. Across the actual 242 combined fields there were **zero** such choices. Switching between full and compact text for any subset of these observations cannot change the measured explicit voyage rate. This proof assumes the same assigned editions and no further text rewrites.

### Party headings

The real validation triplets average 9.69 / 18.13 / 29.47 alphabetic characters for shipper, consignee and notify. The fresh averages range across arms from 9.29–10.15 / 21.45–23.09 / 15.52–16.75. The notify prompt is longer than consignee on 32/45 real pages and 67/150, 76/150 and 81/150 synthetic ones. The full bank already averages 11.39 / 27.55 / 16.93. All 450 printed notify headings agree with their edition's predicted full or compact alternative. Only seven invoke the compact size rule.

The 45 real pages exhibit 12 distinct alphabetically normalized notify strings. Each 150-page arm has six or seven. Mixed uppercase treatment across parties occurs on 7/45 validation, 75/154 PDF-confirmed training controls and zero of 450 fresh covers. The primary score ignores case. See also the [earlier print and casing investigation](../r38-layer1-qualification/stationery.md).

There is substantial real heterogeneity. The broader 970 training triplets have mean lengths 21.85 / 47.50 / 35.05. The narrower PDF-confirmed sample averages 9.12 / 14.50 / 38.72. A global instruction to shorten consignee captions would be unjustified. Exact alphabetic length alone gives .858 / .842 / .835 triplet AUC. Matching on exactly that length drops the single-role score to .485–.492 for consignee and .552–.565 for notify. Matching only the number of allowed terms still gives .685–.686 and .581–.583. Print length and optional instructions are material parts of this difference.

### Is the language even available to select?

I searched all 500 editions, permitting either full or compact text independently for each role. Matching means the same set of allowed words. The search ignores size, instrument, compatibility, style, feasibility and selection probability. The results describe raw offer coverage. Fitting or rewrites could introduce other variants.

| Real validation target | Matching any edition per role | All roles in one edition |
|---|---:|---:|
| Notify | 27/55 | 27/55 |
| Consignee | 42/64 | 42/64 |
| Vessel and voyage | 38/43 | 38/43 |
| Port pair | 47/47 | 47/47 |
| Party triplet | 21/45 | 20/45 |
| Party triplet and combined vessel and voyage | 9/31 | 8/31 |

There are two distinct problems. Many party variants are unavailable even independently. Combined vessel and voyage has considerable nominal coverage but markedly different frequencies. Simply recombining the current alternatives would improve triplet and quartet coverage by one case each. The stronger intervention is to learn a distribution over **which concepts and optional instructions are printed**, jointly across related headings for each form family, then realize compatible short and full alternatives that preserve those concepts. Include mixed treatment, punctuation and in-field qualifications in the realization objective. Protect instrument semantics and field ownership. Estimate frequencies using training isolation groups, keeping validation reserved for evaluation. An input role alone cannot dictate the caption's wording. No evidence here warrants retraining the geometry model to fix vocabulary.

## Independent checks and limits

1. **Fit and readout.** The fitting populations are 1,564 Stage C training covers and the earlier 150 replay plus 150 shipped2 blank vector covers. Validation contains 94 disjoint real covers and the fresh 150 release, 150 depth and 150 local blank covers. Every archived index entered, independent of downstream acceptance. These archives can still be selected by upstream packet production. Synthetic IDs are disjoint between earlier and fresh runs. Existing profile IDs recur on 135 / 138 / 136 fresh pages. Excluding them gives .736 / .790 / .742 on parties and .918 / .945 / .936 on the quartet, with only 11 / 7 / 10 synthetic quartets left.
2. **Real observation.** The private stationery join ties Stage C cover leaves to extraction-12823 and native OCR by source, page, raster and proposal provenance. Use only a unique role with a V2 grant, semantic agreement and no explicit reader conflict, no unresolved lines, alphabetic content and at least .95 confidence on each static line. Static IDs exclude mixed, entered and unresolved IDs. This uses the static subset of existing real forms. It cannot certify that every OCR line was correctly classified or every free-standing caption detected. No private strings are released.
3. **Synthetic observation.** Use only the blank first vector page and region IDs, checking the original and final cover role assignments agree. I joined all 450 page-zero blank OCR records to their render manifests by document, recorded PNG digest, dimensions and page index. A native OCR region contributes only if its center lies in precisely one compartment. Keep a field if its concatenated ASCII letters agree with the blank vector heading, ignoring case. Every party triplet and every combined vessel field survives. Running the word scorer on OCR itself gives .934 / .929 / .934 for the quartet. The small change arises because word boundaries can differ. Tightening all real confidence thresholds to .99 leaves 20 quartets with .948 / .943 / .947. All 45 real triplets here come from digital pages, limiting extrapolation to scanned forms.
4. **Scoring.** Lowercase and retain ASCII word runs of at least two letters in the existing 96-term caption vocabulary. Collapse duplicates and sort within each role. Fit each role separately. If a resulting set has empirical frequencies `s` and `r` on earlier synthetic and real fitting observations of that role, use `(s − r) / (s + r)`. Give unseen sets zero evidence. Sum equally across the compared fields. A tie receives half credit. This excludes geometry, order, repeated terms, capitalization and body text. The 14 roles are the three parties, four port and place roles, combined or separate vessel and voyage, pre-carriage, bill number, booking reference and export references. No generic residual compartment, issuer, title, legal text or cargo block is needed. The companion JSON includes the alternate sequence, length and normalized spelling controls.
5. **PDF check and replacement.** For a second scorer, remove all 39 training isolation groups contributing 154 five-role PDF controls, leaving 482 real fitting pages and the same earlier synthetic population. Each control requires an exact PDF sequence, measured print, certified box, caption-only classification and agreement with the entire normalized observed heading for the three party and two port roles. Those controls produce .745 / .740 / .742 for the triplet against fresh synthetic covers. Of these, 40 pages from 20 groups also have a PDF-confirmed combined vessel heading. I exhaustively replaced selected **score inputs** on the fresh quartet cohort with this independent pool, taking related fields from the same donor and keeping the scoring function fixed. This is purely a diagnostic. Nothing is copied into any form or training dataset.

| Input replaced under the second scorer | Release | Depth | Local |
|---|---:|---:|---:|
| None | .967 | .964 | .961 |
| Notify alone | .894 | .889 | .893 |
| Consignee alone | .893 | .883 | .891 |
| Combined vessel alone | .885 | .880 | .883 |
| All three parties | .735 | .732 | .733 |
| All four | .627 | .627 | .627 |

Swapping party scores among the synthetic covers instead yields .966 / .961 / .963. The .627 residual after replacing everything is the difference between two real populations. All three arms necessarily agree in that row. This is why the classifier cannot serve as a hard certification bar or predict extractor F1. The clean conclusion is narrower. Existing static alternatives alone carry substantial transferable evidence about document origin for a specific set of roles, with the strongest actionable defects already present in the wording bank.

[Aggregate observations and controls](words.json) contain only numerical results. The private CPU analyses are under the local checkpoint directory `r38-blank-form-audit/words`, in `gather.py`, `stats.py`, `common.py`, `bank.py`, `final.py`, `control.py` and `forced.py`. Inputs were read locally. Checks covered population disjointness, role consistency, rendering joins, bank identity, tie scoring, substitution invariance, and finite JSON output. No generator, production path, source data or certification rule changed.
