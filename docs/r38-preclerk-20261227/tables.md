# Table structure before the Clerk

The release preserves the intended cargo header on every generated front I inspected. It still underrepresents particular table families. Some losses occur before model training, some come from how a predicted partition is interpreted, and some arise during generation and acceptance. A heading can be internally consistent with its entries and still represent a convention absent from much of the source corpus.

## Population and method

I reconstructed the compiler's 3,760 eligible primary addresses and its existing split. The starting populations are 1,810 train and 114 validation fronts, 1,310 and 63 staged riders, and 439 and 24 staged legal sheets. Address joins use the source hash and physical page index. I verified the native JSONL record hash, source and logical indices and raster binding. I read the matched OCR by native line ID and compared each reader's ordered heading groups, checking region identity and proposal hash. The heading comparisons below require the two readers to agree, the group count to equal the raw proposed column list length, and on compiled records the reader region to match the compiler's owner. These machine agreements establish useful local controls. They do not prove every boundary or every economic interpretation. Counts in the first two tables are for staged fronts. The effective page role may differ.

I loaded the V8.3 splits, ran the [Stage 1 encoder](../../src/document_ocr/synthesis/flow_v8/grammar.py#L163) and [Stage 2 packer](../../src/document_ocr/synthesis/flow_v8/trainer.py#L177) with their actual control policies, then compared the saved original packets from both 150-request release panels, seeds 1743001 and 990001. One request did not reach a generated packet. These 299 fronts precede Clerk reallocations, OCR filtering and any additional pages allocated because text overflowed. They include 254 topology LM and 45 compositional requests. Counts use the returned packet, before consulting the Clerk's filled copy.

| Population | Cargo columns 2 / 3 / 4 / 5 / 6 / 7 | Freight columns 2 / 3 / 4 / 5 / 6 / 7 |
|---|---|---|
| Raw 1,810 training fronts, proposed slot list | 92 / 416 / 300 / 476 / 307 / 2 | 13 / 81 / 27 / 157 / 489 / 48 |
| Raw 114 validation fronts | 2 / 1 / 20 / 54 / 14 / 0 | 1 / 4 / 7 / 8 / 23 / 8 |
| Compiled 1,564 training fronts, same proposed list | 88 / 380 / 250 / 400 / 267 / 1 | 9 / 69 / 25 / 137 / 425 / 40 |
| Compiled 94 validation fronts, same proposed list | 2 / 0 / 16 / 44 / 10 / 0 | 1 / 4 / 7 / 6 / 15 / 8 |
| Training fronts, active model count | 94 / 380 / 256 / 405 / 243 / 1 | 12 / 71 / 28 / 164 / 390 / 39 |
| Validation fronts, active model count | 2 / 1 / 17 / 42 / 10 / 0 | 1 / 4 / 7 / 5 / 15 / 8 |
| Training fronts, complete width velocity target | 68 / 161 / 16 / 60 / 43 / 0 | 0 / 5 / 3 / 4 / 150 / 2 |
| Generated LM, 254 fronts | 8 / 82 / 32 / 123 / 9 / 0 | 0 / 13 / 3 / 19 / 88 / 2 |
| Generated compositional, 45 fronts | 0 / 12 / 13 / 15 / 5 / 0 | 0 / 2 / 0 / 2 / 22 / 0 |

Counts under two are excluded from these histograms. Unobserved and explicitly absent are different. Training fronts had 185 unknown cargo counts, 216 unknown freight counts and 644 freight zeros. The 348 complete cargo width vectors include 75 with separately verified terminal counts. For freight the figures are 164 and 71. Partial cut, inset and gap losses can still supply information. Validation has only three complete cargo vectors and two complete freight vectors. A validation loss for complete widths alone cannot establish broad coverage.

## A missing coordinate becomes a missing column

The [compiler](../../src/document_ocr/synthesis/flow_v8/compiler.py#L694) filters out every proposed slot with a null x start, then [records the number of remaining coordinates](../../src/document_ocr/synthesis/flow_v8/compiler.py#L775) as the proposed column count. This conflates confidence in a coordinate with the existence of its column. Missing interior starts can also shift the indices in the proposal-coordinate fallback used by [diagnostic reconstruction](../../src/document_ocr/synthesis/flow_v8/renderer.py#L1114).

| Two-reader control | With compatible ordered evidence | Count too small or unknown | Confirmed gaps before → after on those mismatches |
|---|---:|---:|---:|
| Train cover cargo | 1,165 | 41 | 109 → 171 |
| Train cover freight | 592 | 34 | 119 → 162 |
| Validation cover cargo | 55 | 2 | 5 → 8 |
| Validation cover freight | 36 | 1 | 0 → 4 |
| Train rider cargo | 233 | 13 | 30 → 55 |
| Train rider freight | 252 | 3 | 9 → 12 |

I reproduced every listed mismatch from the count of available starts alone. No conflicting certified count or censored lower bound was responsible in this subset. I replaced only the proposed count with the agreed number of ordered groups in a private copy and called the same packer. All 75 affected training front tracks recovered their count, adding 105 usable heading intervals. All 16 affected rider tracks added 28 between them. The 91 changes added zero complete width vectors. No coordinate was invented. The result supports storing a nullable start at each original index and an independently supported count. A censored count is still a lower bound and needs its own treatment, even though it did not cause these particular mismatches.

A separate ceiling occurs on 34 training fronts with eight agreed freight heading groups. Those records have no proposed freight slots or active count. The current representation stops at seven. Check if these are distinct economic columns, adjacent groups or a multi-level heading before extending the model. Simply changing the number of slots cannot recover the absent proposal structure.

## Six-column cargo and narrow HM columns

Of 52 compiled train fronts with the agreed normalized heading HM, all had six headings. The third was HM. Only 30 trained as six, 14 as five and eight as four. In contrast all 139 with a six-column TARE heading remained six. The HM examples came from three isolation groups. The seven validation examples came from one group. The measurements identify specific mechanisms. Estimating class prevalence requires a more representative sample.

Even if the count is right, the [plan builder](../../src/document_ocr/synthesis/flow_v8/renderer.py#L700) drops adjacent cuts less than 0.015 table widths apart before assigning functions. Passing the strictly increasing, owner-normalized proposed widths of 29 qualifying training HM examples to the actual constructor lost 17 narrow tracks. Six of seven validation examples lost one. Of the 348 complete training front width vectors, only one changed count on direct replay. More importantly the same path collapsed a complete HM training rider from six to five. Its two cuts were 0.308256 and 0.319785. This is a real contract issue, with limited evidence for how often it affects the current model. An earlier paired 256-LM, 256-compositional diagnostic draw retained every sampled count across geometry decoding. The 0.015 rule therefore cannot be assumed to explain the current distribution. Narrow tracks need a measured width budget and an explicit resolution decision preserving column identity, divider indices and downstream function order.

On the exact 254 released LM request prefixes, CPU forward passes of the pinned Stage 1 model gave an expected 32.68 six-column first draws at temperature 1, 31.12 at 0.92, and 30.48 at 0.92 with the production 0.95 nucleus. The latter removed the class entirely on 80 prompts but had only a small effect on the aggregate expectation. The final packet count was nine. For the 60 fully ruled, medium density, grid-negative requests the model retained 17.8% six-column mass on the first token and returned zero six-column packets. Across those 254 LM cases, 104 required more than one recorded topology attempt. On the 246 with a training prefix represented and a known active count the cluster-weighted prior implied 34.59 six-column cases. This places a substantial discrepancy downstream of the first-token probability. It does not identify a particular rejection test as its cause. Successful topology counts prior to geometry and discarded attempts were not stored for these exact runs. Record the sampled count at every internal attempt, acceptance reason, decoded count and final grid on the same row.

## Freight semantics and grid requests

On compiled train fronts with a unique standalone RATE in an agreed six-column grid, 279 placed it second, 33 third and 66 fourth. The validation distribution was 0, 6 and 7. A single training isolation group supplied 271 of the 279 second-position examples. Among these corroborated six-column examples, all 147 with complete width velocity targets put RATE second. The generated six-column median widths were 0.365, 0.132, 0.180, 0.055, 0.135 and 0.132 of owner width. This is close to the valid proposal medians on 350 corroborated training examples of 0.369, 0.132, 0.181, 0.053, 0.132 and 0.132.

However the [packet decoder](../../src/document_ocr/synthesis/flow_v8/packets.py#L817) independently samples a variant from three indices. The [six-column assignment](../../src/document_ocr/synthesis/flow_v8/physical_form.py#L1028) maps one to RATE second and two to RATE third. The actual generated split is 34 second, 76 third and zero fourth. All 31 matched seven-column training examples and all eight validation examples put RATE fifth. Both generated examples put it fourth, with a second-position charge description occupying about 7.3% and 2.5% of the table before the Clerk. The contract cannot express several observed orderings, regardless of training time. Learn or sample a joint ordered role sequence and its geometry using corroborated groups, retaining explicit uncertainty, then verify width appropriateness before drawing text. A different valid order is not intrinsically a wrong ledger.

There were 157 requested positive freight grids, 151 actual grids and six requests silently lost. All six survived the downstream KIE acceptance filter. Verified indices 42, 108 and 137 and regression indices 18 and 141 had only payment panels. Regression 122 had an unclassified freight region with width 0.276 against the 0.35 minimum. [Owner eligibility](../../src/document_ocr/synthesis/flow_v8/renderer.py#L331) correctly prevents using those owners as tables. The [conversion](../../src/document_ocr/synthesis/flow_v8/trainer.py#L1258) then clears the requested flag and the [hard gate](../../src/document_ocr/synthesis/flow_v8/packets.py#L548) only checks ownership when a plan exists. Preserve the request through the final gate and retry or explicitly log unmet demand. Keep valid payment panels as panels. Of the 151 nonempty freight plans, 140 selected a table owner, 11 a physically eligible unclassified owner and none a panel.

All 299 front cargo plans passed the current horizontal header check. The 185 planned rider pages included 14 unheaded grids and one headed grid failing the pre-Clerk width check. These numbers exclude overflow sheets. A legitimate headerless continuation needs an explicit relationship to its source, so a missing repeated header alone is not evidence of corruption.

The strongest immediate tests are the lossless count representation, an invariant for promised grids, and a trace of count retention at each attempt. A rich semantic table model can benefit from the existing ordered evidence. This review does not demonstrate a KIE performance gain or justify a particular training duration.

## Follow-up isolating where the six-column covers disappear

I found a reproducible veto on a real heading arrangement. [See the measured examples](routing.html). This clarifies the first-token observation above. A count can survive topology and geometry perfectly while the page is rejected because of an assumption about the positions of two other fields.

### Matched CPU panel and actual release traces

I recovered all 254 retained LM requests' original seeds and controls and ran the pinned topology model on CPU. This is a fresh panel. PyTorch's CPU and CUDA random generators do not promise identical categorical draws at the same seed. The archived packet disposition records contain outer attempts and geometry rejection reasons but do not retain discarded trees or their column counts.

The private replay logs every token and rejection. It keeps the production grammar, temperature 0.92, nucleus 0.95, inner validation loop of up to eight draws and required-compartment loop of up to 32 with the original 7,919 seed stride. I cached attention keys and values only within each growing request. The maximum absolute logit difference against full forward passes on the checked steps was below 0.000005. Eight sampled cases, including a retry, reproduced the stock CPU sampler's entire token sequence and inner attempt number. The replay produced 292 complete tree attempts, 265 syntactically and structurally accepted trees and 254 after required compartments. I then ran 24-step CPU Heun sampling with the V8.3 physical contract and fitted prior, batches of 24, seed 718143 plus batch offset. I tested the first geometry per selected tree, stopping before a rejected page could be replaced. The anatomy of this first pass is the point of comparison.

| Cargo columns | Initial LM draw | After topology retries | Same count after geometry | Pass current hard checks | Pass with narrow diagnostic exception |
|---|---:|---:|---:|---:|---:|
| 2 | 6 | 7 | 7 | 5 | 5 |
| 3 | 63 | 66 | 66 | 64 | 64 |
| 4 | 31 | 31 | 31 | 19 | 19 |
| 5 | 119 | 113 | 113 | 77 | 78 |
| 6 | 35 | 37 | 37 | 14 | 33 |
| Total | 254 | 254 | 254 | 179 | 199 |

As a second test I forced the first cargo token after consuming the normal first random draw and generated one tree per prompt without retries. Both topology checks passed on 215/254 forced six-column cases, 208/254 five-column cases and 228/254 three-column cases. This provides no evidence of a uniquely catastrophic six-column topology gate. It does show strong differential selection after physical placement.

### The real convention being suppressed

The [hard check](../../src/document_ocr/synthesis/flow_v8/packets.py#L585) treats freight payable and number of originals as footer material. It objects when either finishes more than 0.025 page heights above the start of cargo. In 20 of the 23 rejected six-column cases this was the only complaint. One example placed both captions together from y 0.248 to 0.271, a vessel and ports row from 0.271 to 0.296, then the cargo strip from 0.296 down. Values are rounded. The other three failures involved displaced B/L fields. They remain rejected.

On the real proposed regions I required the freight and originals headings to share a bottom boundary within 0.01 page heights, with freight to the left, above that cutoff. I checked for the vessel, loading port and discharge port between this pair and cargo, allowing 0.01 page height at either boundary. Finally I checked the native OCR on each prompt. The 168 qualifying training fronts all read FREIGHT TO BE PAID AT with either NUMBER OF ORIGINAL BILLS OF LADING or NUMBER OF ORIGINAL WAYBILLS, 84 each. They included 148/243 training fronts with six active cargo columns. One isolation group contributed 147 of those 148, and no validation front passed this test. This is strong evidence for the existence of the arrangement and weak evidence for its prevalence outside that family.

### Controlled exception and residual risk

I tested the following narrower exception on the same saved boxes, without changing any geometry.

* Require exactly one freight payable, originals, vessel, loading port, discharge port and cargo header. The vessel can be standalone or combined with voyage.
* Retain the paired rightward order and require both top and bottom alignment plus horizontal adjacency within one percent of the relevant page axis. Neither member may overlap the other beyond numerical tolerance. Each must occupy at least one percent of each axis.
* Require the vessel and both ports entirely between the lower boundary of the pair and the cargo header. I allowed 0.000001 page units for arithmetic precision. The one-percent allowances are diagnostic tolerances for matching the observed motif.
* Remove only those two positional objections on matched cases. Keep all other rejections unchanged.

The same strict pattern with the native heading check appears on 131 source fronts, 124 compiled training fronts and 119/243 active six-column training fronts. These strict examples come from one isolation group. On generated geometry the exception released 19 six-column and one five-column case. All 20 had exactly one shipper, consignee, notify, cargo canvas and B/L number. I found zero box overlaps even at the tighter 0.000001 threshold. Minimum party width and height were 0.340 and 0.064. Minimum cargo width and height were 0.915 and 0.203. The six-column case with stacked payment and originals fields remained blocked. The change retained all independent objections, including route intrusions, cramped party or cargo boxes, poorly positioned B/L fields and unprintable header coverage.

I drew a second geometry for each of the same 37 six-column trees with seed 934821 plus batch offset. The hard check accepted 13. The strict exception raised this to 32. Eighteen of the same trees benefited under both draws. No released case had a duplicate required role or a positive-area overlap. These are geometry checks, with no claims about filled content or OCR quality.

Finally the actual GPU logs across all 255 LM requests, including the one failed request, recorded 36 attempts rejected solely for the paired freight and originals objection, 20 on first geometry, affecting 26 distinct requests. The discarded boxes are unavailable, so those 36 are candidate signatures only. The controlled panel establishes the mechanism. An exact historical recovery count would require retaining the discarded proposals and applying the relational test to them. I would test the narrow exception on fresh families before changing the general production rule.
