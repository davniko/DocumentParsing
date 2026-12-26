# V8.3 text separation away from legal pages

**The twelve largest whole-document coefficients cannot locate the entire gap.** A two-pattern diagnostic identifies 124/160 accepted V8.3 bills, 65/149 V8.2, 0/149 real references and 0/600 historical real training bills. It uses a consignee prompt or a family of generated administrative references. Neither requires legal prose. This exploratory result cannot establish population false-positive rates or extractor performance.

## Counting direct OCR evidence

I read the accepted `flow_v8_r35_train.jsonl` files in `artifacts/flow_v8/v8_3_clerk_v5_screen184` and `v8_2_clerk_v4_screen168`. The latter directory name is misleading. Both builds visited 184. The references were the 60 validation and 89 external R35 rows and a separate historical control from the 600 R34 real training rows. Counts are documents with at least one match.

| Observable | Real 149 | Historic 600 | V8.2 149 | V8.3 160 |
|---|---:|---:|---:|---:|
| Upper cover contains “IF ORDER SO INDICATE” | 0 | 0 | 65 | 86 |
| Cover has a formatted auxiliary reference below | 0 | 0 | 0 | 75 |
| Either of those | 0 | 0 | 65 | 124 |
| Standalone upper exporter caption, alone or paired with shipper via slash | 4 | 33 | 72 | 80 |
| Upper line contains period immediately followed by colon | 29 | 84 | 77 | 111 |
| Upper line contains an asterisk | 51 | 239 | 0 | 0 |
| Upper line contains a quotation mark | 56 | 246 | 13 | 11 |
| Upper line contains “BOOKING REF” | 11 | 31 | 34 | 52 |
| Matched party-value OCR subset contains “TRADING” | 22 | 71 | 102 | 107 |
| Target party name contains “TRADING” | 20 | 76 | 105 | 110 |

The auxiliary patterns mirror `src/document_ocr/synthesis/flow_v8/clerk.py` near lines 3382–3426. They are FILE NO. followed by a colon and seven digits, hyphen, two digits, DOC REF with six digits slash a year beginning 20, SC/TARIFF/FMC/SVC with hyphen and six digits slash two digits, ORD with hyphen and seven digits, or ATTACHED SHEETS followed by a count and RIDER. Fifty-six V8.3 covers had either the file or document pattern alone. These additions supply upper-right density but make the choices of label, punctuation, numeric format and repetition highly predictable. The fixed shipper and consignee caption menus are at lines 86–90, with variant use around 2163.

The text signal also predates rendering. The exact party-name check reads labels, independent of OCR. The linguistic prompt in `direct_layout/r35_llm_linguistics.py` near lines 647–656 and validation near 1717 explicitly support trading phrases. This does not isolate a particular prompt as the cause. The sample geography matters. Among cases with explicitly labelled Egyptian discharge, the consignee phrase appeared on 11/20 generated and 0/74 real bills, formatted auxiliary references on 11/20 and 0/74, and TRADING in a party name on 12/20 and 10/74. This small, nonrandom subset only checks direction.

## Independent discrimination test

I drew 103 documents per source without replacement using the common minimum per page-count bin (1, 2, 3+) crossed with equipment count (0, 1, 2+). The stratum counts in row order were 10, 6, 2, 5, 27, 20, 0, 14, 19. I used NumPy seed 20261226, shuffling each source within bins. I grouped labelled carriers by normalized name in each real-versus-candidate comparison. Missing names, including the historical control, were grouped by document. This reduces repeated-carrier overlap where labels exist. It does not isolate every layout family.

| Text view, mean held-out AUROC | Historical control | V8.2 | V8.3 |
|---|---:|---:|---:|
| Masked, all pages | .696 | 1.000 | 1.000 |
| Masked, cover only | .599 | 1.000 | 1.000 |
| Masked, short upper cover lines after legal exclusions | .630 | 1.000 | 1.000 |
| Same upper view, left half | .626 | 1.000 | .999 |
| Same upper view, right half | .462 | .947 | .983 |
| Upper view, punctuation counts alone | .540 | .946 | .947 |
| Masked, party-value lines alone | .723 | .974 | .978 |
| Party-value lines, punctuation counts alone | .512 | .824 | .805 |

The upper view uses OCR box centers above 43% page height, lines at most 80 characters, and removes lines with common legal terms including carrier, merchant, lading, liability, tariff, conditions, terms, claims, jurisdiction, general average, contract, charges, shall, witness, lien, furnished and particulars. This filter can miss short legal fragments and omit useful headings. The independent party view requires a whole normalized OCR line of at least five alphanumeric characters occurring within a single labelled party literal, center above 60% height, and the same legal exclusions. It measures matched spans, so label completeness, fillers, segmentation and unsuccessful matches can affect it. For the right and party views one real row had no usable lines. Punctuation features discard whitespace, letters and digits entirely.

I used the repository corridor and identifier mask from `scripts/screen_r35_realism.py`, followed by word unigrams and bigrams, minimum five training documents, at most 3,000 features by training frequency, smoothed IDF and L2-normalized raw-count TF-IDF. The same transform applied to punctuation counts. I fit L2 logistic regression with SciPy, unit regularization and an unpenalized intercept. The table averages within-fold AUC across three five-fold carrier-group shuffles with seeds 20261226–28. These separate diagnostic fits use different folds from the ungrouped scikit-learn screen. They measure source separation. Over all 149 versus 160 rows, upper masked AUROC remained 1.000 and upper punctuation .940.

As an exploratory deletion test I removed lines containing the administrative patterns or captions, booking reference, exporter, the consignee phrase, trading or SCAC from the matched upper view on both sides. V8.3 masked AUROC remained .9997. Removing only the obvious strings cannot close this gap. Geography, abbreviated references, value sources, presentation conventions and the OCR process all remain plausible contributors.

**Implication.** Check the joint frequency of each cue with the actual field it purports to identify. In particular vary the form caption independently of order status where the form permits, test the same shipment with and without auxiliary references, audit role-conditioned name, address and contact formats, and verify whether symbols such as asterisks link continuations or serve another function before generating them. Measure false booking and ownership assignments on those paired variants. The source classifier alone cannot show whether a particular difference hurts KIE.
