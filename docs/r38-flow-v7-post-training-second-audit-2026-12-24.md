# R38 Flow V7 after training | Independent audit of the forms, supervision and experiments

24 December 2026 · Frozen checkpoint inference, data lineage, counterfactuals and renderer tests · No training or changes to released labels

**[V8 cross-check and local replay](r38-flow-v8-independent-cross-check-2026-12-24.md)** compares the proposed tree generator with Run 6 on the same field inventories, checks the training targets and follows the generated entries through OCR.

## Follow-up after the original audit

**[What the dataset can teach, a working layout experiment and its limits](r38-flow-v7-supervision-and-layout-experiments-2026-12-24.md)** extends this report with seven evidence appendices. The follow-up tests the proposed change on held-out allocations and synthetic pages using the existing renderer and local Paddle OCR. It also corrects the benchmark seed in §6 below.

The new evidence changes the order of work. Start by measuring how much text actual cells can accept. In a controlled replay of 300 real validation allocations containing a caption above a separate entry, the current capacity rule rejected 157 before typing one line. On the original 30 synthetic covers a constrained arrangement alone preserved 220 of 445 general field requests through OCR. Adding minimum space for one line brought that to **421 of 445**. With the same controls on 30 new covers the figure was **426 of 436**. These are selected local value matches on short fixtures. The remaining problems include design diversity, missing groups, realistic demand, clipping, longer entries, cargo semantics and continuation.

Use the current evidence to learn relationships, proportions and ranges. On 1,553 training covers, filling in missing type pairs from agreeing readers would raise typed coverage of eight reference fields from 413 to 1,353 covers. Requiring those fields to be positioned as well reduces the improvement to 280 → 282. There is a larger opportunity in changing the unit of supervision than in certifying whole pages by relaxing the type checks.

The strongest support for learning from this pool is the same-request breakdown. On 238 observed contacts among nine common roles, Run 6 scores .186 F1. A constrained statistical model using only issued placements scores .800 and one using original proposal statistics scores .887. On the 418 contacts between other fields the last method scores only .352. [Sections 5–7 of the follow-up](r38-flow-v7-supervision-and-layout-experiments-2026-12-24.md#6-do-we-need-more-bills) explain the sample-size test, the remaining attachment problem and the revised learning targets. [A paired overlay test](r38-flow-v7-supervision-and-layout-experiments-2026-12-24.md#can-we-explain-the-two-missed-ids) also isolates a failure that survived both the layout and writing checks.

## Decision in brief

**Stop scaling this version of the generator. Preserve the field evidence. Test whether a complete printable form can be reconstructed before training another generator.** A bill can have excellent individual labels and still lack a description of how the page fits together.

The most useful discovery is that **much of the missing structure is predictable from evidence we already have**. For example, among 45 dense validation covers where both boxes could be compared uniquely, the shipper area directly meets the consignee area on 40. Run 6 put them in contact on four. A count across training groups gives this particular relation a frequency of 84%. Across comparable pairs, a simple training-only frequency rule recovered contacts at F1 **0.603**, against **0.129** for Run 6. Forcing those likely contacts into its coordinates improved F1 to **0.581** while leaving **51 of 52** covers invalid. The field data contain real signal. We need a way to turn a *consistent set* of relationships into sufficient space for content.

There are three independently demonstrable failures.

1. **The examples reaching the model are incomplete scenes.** Of 1,553 training covers, 843 have coordinates for every token kept by the loader. Only 79 have at least ten released slots and coordinates for every slot before that filtering. Only four also have both semantic and structural types throughout. Even that check says nothing about missed regions in the original reading. A missing compartment still occupies real space.
2. **The model loses the arrangement even with the desired fields supplied.** Zero of 52 dense validation covers pass the raw geometry check, across six draws per cover. Most conflicts are between different identified fields. Perfect centers alone, perfect sizes alone and tying likely neighbors each fail as repairs. A shared ordering of edges can prevent collisions in an oracle test, yet still give the wrong proportions.
3. **The table and entry contract can invalidate an otherwise usable sheet.** A cargo score of 0.901 coexists with zero correct column counts on 17 fully observed positive tracks. On the fixed 30-cover generation suite, the entry renderer dropped parts of 29 of 60 synthetic equipment numbers before OCR. Post-processing made many more pages pass the geometry check and even fewer equipment numbers survive.

I agree with the prior diagnosis that independently moving edges are dangerous and that structure deserves priority. I disagree with the claimed certainty about cause shares, mathematical impossibility, effective family exposure, the strength of the older model, and the proposed yield of complete trees. **99.57% separability does not establish 99.57% reconstructability.** A cut can pass between two rectangles with an entire missing section in between. Under the original rectangle selection, no cover out of 1,384 tiles even its tight enclosing frame exactly using the observed rectangles alone. With explicitly unknown gap leaves, 1,112 can be represented exactly by one constructive method. That is a useful starting point for partial supervision.

### One actual validation example

![One validation cover, measured allocations versus Run 6 and the same draw after projection. Twenty overlaps disappear but only four of 35 measured contacts survive.](r38-flow-v7-geometry-comparison.svg)

This is the lower of the two middle cases sorted by raw contact F1 among the 52, zero-based validation position 36. Each panel shows the same 26 fully measured non-sidebar slots of 36 active slots in normalized coordinates. White means outside this comparison. It makes no claim that the original page was blank there. Colored roles follow slot identity. Red marks the intersecting area for failing pairs. The real cargo strip is shallow. The model expands it into space outside the measured strip. Projection removes 20 conflicts on this subset but leaves the route and footer broken apart. Slot IoU falls from 0.139 to 0.095. Only four of 12 projected contacts match. This plot contains no bill text.

## 1. What was tested

I followed the [intended synthesis design](r38-extraction-renderer-clerk-and-flow-v7-spec-2026-12-23.md), [supervision contract](r38-flow-v7-supervision-contract-and-gap-proofs-2026-12-23.md), [addendum](r38-flow-v7-supervision-contract-addendum-2026-12-23.md), [refinement design](r38-flow-v7-refinement-design-and-evidence-2026-12-24.md), [first V2 release](r38-flow-v7-refinement-v2-release-2026-12-24.md) and [actual refreshed V2](r38-flow-v7-v2-targeted-reprocessing-2026-12-24.md) through the consumer, training, sampler, projection, vector drawing and checks. The attached breakdown pointed to the external forensic report. The source register and reproduction notes are at the end.

The target is a previously unseen, coherent blank maritime form that a separate entry system can fill without corrupting the shipment. Eventually the extractor sees OCR and positions, so both appearance and information preservation matter. There are several different questions in these experiments.

| Test | Supplied information | What a success would establish |
|---|---|---|
| Held-out conditioning, Gate 1A | Active field requests and available controls from a real sheet | Conditional placement on an incomplete request. One real layout is only one possible answer |
| Sampled blueprints, Gate 1B | Sampled training-derived role lists, modifications and controls | Whether *this* request generator plus model produces plausible arrangements without copying donor coordinates |
| Paired controls, Gate 2 | Edited conditions, matched noise | Whether changing a control changes the designated output, subject to training support |
| Rendering and entry, Gate 3 | Generated form and synthetic scenario | Some physical checks. Content conservation requires additional tests |
| Older partition model | A tree, hierarchy, ordered siblings and other attributes | Ability to size that supplied structure |
| Extraction transfer | A trained extractor, fixed real validation and a protected final comparison | The eventual business objective. None of the preceding tests establishes this |

The implemented experiment is narrower than the proposed joint inventory, structure and geometry generator. It can condition on a supplied set and learn correlations with attention. **It has no shared variable enforcing that one region's closing edge is the next region's opening edge**, and no complete underlying page partition is supplied. Calling the predictions statistically independent would also be inaccurate. Run 6 has attention, pairwise features, self-conditioning and geometric losses.

### Frozen results

All seven archived best-sample reports use the same 127 validation pages. I authenticated the refreshed release, split and Run 6 weights, replayed the official 40-step CUDA path and recovered the reported Gate 1A values. Best sampled epoch is 300. The lowest validation-loss checkpoint is a different file at epoch 40. Repeated checkpoint and design selection on this fold makes it development evidence.

| Archived job | Raw valid | Conflicting pairs per page | Slot IoU | Core IoU | Raw valid on 40 blueprints |
|---|---:|---:|---:|---:|---:|
| 1A development geometry, independent noise | 13.39% | 9.126 | .1722 | .4877 | 7.5% |
| 1B development geometry, masked OT | 13.39% | 9.638 | .1686 | .4488 | 7.5% |
| 2 development, multiple heads | 10.24% | 10.528 | .1635 | .4735 | 0% |
| 3 full, group balanced | 9.45% | 10.221 | .1712 | .5454 | 0% |
| 4 full, revised kinds | 12.60% | 10.299 | .1758 | .5036 | 5% |
| 5 geometric features and feedback | 14.17% | 4.244 | .1463 | .4319 | 0% |
| 6 plus relative size objective | 14.17% | 8.591 | .1833 | .4983 | 2.5% |

IoU is intersection area divided by union area for corresponding slots. Core pools measured instances of shipper, consignee and cargo canvas. Mean overlap count uses the raw smaller-box test. Job 5's lower count comes with collapsed dimensions and lower IoU. Changing multiple training details, random samples and checkpoint selection prevents attributing causal shares to those differences. Job 3 even wins on the pooled core score. Run 6 has 3,069,659 parameters and stopped at epoch 340. Its sample selection uses 32 covers, including 22 of the 52 dense validation covers. The other validation pages still influence validation-loss monitoring.

Run 6 passes 18/127 real requests, 0/52 dense covers, 0/30 sampled covers, 0/6 riders and 1/4 legal sheets. Only small requests succeed in this draw, at most seven active slots. On the 40 generated sheets, 45% pass blank PDF geometry and 25% pass filled geometry. These checks test different things. They are insufficient acceptance criteria for training data.

### Denominators kept separate below

- **Dense validation** means logical page zero and at least 15 fully boxed named slots, 52 covers in 30 isolation groups. The loader's named count does not require kind. All active output slots are included when checking the whole request. Thirty-five of 52 have every active slot boxed and still give zero valid.
- **Measured geometry** restricts those 52 to the same 1,165 fully observed non-sidebar slots on both sides. **Unique-role relations** further restrict to 1,036 such slots with known, unique role among active slots. Neither restriction is a training approval.
- **Tree feasibility** reuses the supplied audit's 1,384 train plus validation cover rows meeting the ten-box threshold before sidebar removal. Its dense subset uses summed box area at least .65, giving 296. This is a separate definition. Of 83 area-dense development covers, 71 were in training and only 12 in validation. Development lane does not mean unseen.
- **Draws** use seed 7506 plus batch offset, batches of 32 for the official replay. Further seeds 7023, 4119, 5819, 7645 and 9513 produce mean slot IoU .1758–.1829 and zero valid dense covers each. They repeat the same pages. I also matched the separate one-batch draws 7501 and 20261224 used in earlier probes. A random seed for one large batch does not identify a batched sample.

## 2. Dataset audit from raw proposals to actual exposure

### What improved and what did not change

The 4,508-page index has 748 exclusions, 1,231 eligible holds and 2,529 pages with some released evidence from 1,746 bills. The refreshed version added 653 positioned fields carrying role and kind, reaching 31,824 on 1,729 bills, including 64 broad freight kinds. Four-coordinate observations total 34,759. These are valuable per-field gains. The [release decision](r38-flow-v7-v2-targeted-reprocessing-2026-12-24.md#decision-and-location) explicitly approves conditional observed-field experiments. Inventory approval and unrestricted training approval remain false. A form generator needs to know what occupies the rest of the sheet even where the *name* of the compartment is uncertain.

[dataset.py](../src/document_ocr/synthesis/flow_v7/dataset.py#L249) and [trainer.py](../src/document_ocr/synthesis/flow_v7/trainer.py#L335) exclude six types-only pages and one conditional page without a complete box. Run 6 consumed 2,522 pages linked to 1,740 distinct bill IDs. Training comprises 2,395 pages, 1,553 covers and 284 isolation groups. Validation comprises 127 pages, 90 covers and 52 groups. The training lanes contain 446 development and 1,949 known-form pages. Across these 2,395 pages, 924 have unknown page role, 1,388 unknown style and 1,045 unknown freight presence. Only 708 carry all three. Unknown controls are legitimate masked observations. They reduce the evidence for directing generation.

I found no exact cross-split match by isolation group, shipment group, bill ID, source file digest, raster digest, native OCR record, proposal digest or complete observed coordinate set. Nineteen validation pages share a prompt signature with training. Common requests are expected. Exact separation does not exclude every near-relative or protect the fold against repeated experiment selection.

### Where a field goes missing

I traced the **same 1,553 training covers** back to the first reader and the component decisions. A proposal may be duplicated, compound, poorly localized or wrong. Its presence is evidence of a candidate and of an unresolved decision.

| Stage | Slots | What changed |
|---|---:|---|
| First reader | 45,946 | Includes tentative and disputed regions |
| Released region order | 45,275 | 671 outside the published view on 24 allocation-only pages |
| Model input | 28,424 | 16,851 wholly masked slots with no usable bound removed |
| All four coordinates | 26,782 | 1,642 active slots lack at least one side |
| Box and named role | 25,504 | 1,278 complete boxes lack role |
| Box, role and kind | 24,929 | 811 complete boxes lack both types, 1,386 lack kind including those 811 |

For a median stored cover the progression is 29 issued, 20 active and 18 fully boxed. With actual sampling probabilities the medians are 29, 18 and 17. The sampled median sum of non-sidebar measured box areas is **29.8% of the page**. This differs from union coverage inside a tight frame. Neither is a blank-space measurement.

| Joint evidence on training covers | Covers out of 1,553 | Expected share of cover draws |
|---|---:|---:|
| Every active region boxed | 843 | 61.41% |
| No region removed from released order | 236 | 17.57% |
| Every released slot boxed, at least ten | 79 | 5.97% |
| Same plus both types throughout | 4 | 0.77% |
| Cargo canvas active | 553 | 33.63% |
| Cargo canvas boxed | 427 | 27.39% |
| Shipper, consignee and cargo canvas typed and boxed | 369 | 22.56% |
| Header and cargo canvas boxed plus positive track | 358 | 21.24% |
| Same plus observed occupancy and all used starts | 74 | 3.34% |
| Eight required roles boxed | 281 | 15.74% |
| Eight with both types and all three controls | 159 | 7.90% |
| Eight plus signature, freight charges, legal prose boxed and all controls | 33 | 1.26% |

The [eight blueprint requirements](../src/document_ocr/synthesis/flow_v7/blueprint.py#L78) are shipper, consignee, notify, bill number, both ports, cargo header and cargo canvas. The three learned controls here are page role, ruling style and freight presence. With independent 15% control dropout, the 7.90% becomes about 4.85% with all three retained. The final row is a stress case for a rich cover, never a requirement that every B/L supply those fields.

### Cargo is missing selectively

All 1,553 first reads proposed the core triple. 1,535 proposed the eight and 995 proposed those plus the three footer roles. Some proposals are wrong. Of 1,578 proposed cargo canvas instances, 427 have complete boxes, eight partial coordinates, three bounds only, 115 type without placement, 998 are wholly masked and 27 outside release. Cargo is unusually important because it determines the remaining heights above and below it.

The recorded first physical decisions on those 998 give 977 requested exclusions, 12 geometry interactions, eight center or overlap problems and **one** recorded alignment change. Among them 361 have only `dependent_role` as a cell objection, 301 on sheets with a compound table anchor objection. See [component scope](../scripts/r38_refine/component_scope.py#L33), [cargo components](../scripts/r38_refine/cargo_components.py#L105) and [local isolation](../scripts/r38_refine/local_isolation.py#L182).

This disproves a blanket attribution of the missing cargo evidence to subpixel wall checks. First failure is not a counterfactual pass. [Earlier requalification](r38-flow-v7-bill-accounting-and-training-readiness-2026-12-24.md#L67) did find physical failures on 89 of a selected 401. Neither 977 nor 361 is a safe recovery estimate. The actionable distinction is between an uncertain compound *name*, an uncertain *internal split*, and a reliable exterior extent. A confirmed outer cargo band can constrain the layout while its internal partitions remain unknown.

### Exposure is almost the opposite of the file histogram

No silver multiplier was found on the released observations. The [group sampler](../src/document_ocr/synthesis/flow_v7/dataset.py#L502) draws with replacement with per-page weight proportional to group size raised to −0.75. This strongly affects which combinations are seen together.

| Quantity | Observed |
|---|---:|
| Largest group on disk | 1,588 pages including 920 covers, 59.24% of covers |
| Expected share of all draws / cover draws | 1.874% / 1.37% |
| Replayed draws through epoch 300 | 13,540/720,000 pages and 7,934/571,600 covers |
| Its estimated batch-normalized coordinate mass | 1.82% before time, noise and loss factors |
| 153 singleton groups, combined expected draws | 45.42% |
| Median visits per singleton page / largest-group page | 2,135 / 8 |
| Distinct pages in first epoch / by epoch 300 | 674 / 2,395 |

The inverse sum of squared sampling probabilities is equivalent to approximately 495 equally likely pages. This measures concentration only. It is neither the number of independent forms nor measured gradient influence. The 59% statistic cannot explain collapse through majority exposure. Repeating the smallest groups heavily can emphasize distinctive but incomplete readings. A fair comparison would hold updates fixed and stratify **structural completeness within groups**, recording the resulting exposure. There is no evidence for simply removing group balancing.

## 3. What the model learns and what the tests actually measure

### Matched baselines

I repeated the original weighted role averages and nearest training cover by Jaccard similarity of boxed role sets. The prior headline compared 1,418 selected cover boxes with all 1,774 measured slots across all page types. Here are the results on identical queries.

| Support | Role mean | Nearest | Run 6 | Projected Run 6 |
|---|---:|---:|---:|---:|
| 1,418 named boxes on 80 covers, 46 groups | .1657 | .2358 | .2046 | .1775 |
| Same queries, give each group equal weight | .1763 | .2107 | .2111 | — |
| 170 pooled core boxes on 85 pages, 44 groups | .5014 | .5195 | .4983 | .4880 |
| 1,105 named boxes on the 52 dense covers | .1634 | .2489 | .2010 | .1759 |

Nearest uses training covers with at least eight boxed roles and validation covers with at least five. It takes the first occurrence of a role and backs off to its mean for 185 of 1,418 queries. It also uses the target availability mask for retrieval. Querying from all supplied positive roles instead gives .2339. Matching does not establish a usable new form. The adapted lookup passes only 2/52 dense whole-request checks, and the original evaluation did not supply a proper generative strategy for missing names.

A 10,000-resample paired isolation-group bootstrap, seed 1121, puts the 95% percentile interval for pooled Run 6 minus nearest IoU at **[−.0706, +.0242]**. Core versus role mean gives **[−.0952, +.0722]**. Fixed predictions, resampled groups, no checkpoint uncertainty. The conclusion is a failure to demonstrate convincing added placement value. A universal ranking below the baselines is unsupported. In particular, single-reference IoU penalizes a different valid layout. Hard collisions, missing table structure and corrupted entries do not depend on preferring a single reference.

### Geometric failure beyond an unforgiving metric

The [raw diagnostic](../src/document_ocr/synthesis/flow_v7/model.py#L1270) counts intersection area above 0.5% of the smaller box, with a .005 page bounds tolerance and separate degeneracy checks. A small penetration can fail a thin row. I therefore measured severity and tested independent errors against coherent ones.

On the 52 dense requests there are 873 conflicting pairs across active outputs using the dataset sidebar rule. Restricting to the 1,165 measurable non-sidebar slots leaves **809**, of which 674 are between different named roles, 24 between the same role and 111 involve an unknown. **341 exceed 25% of the smaller area, 187 exceed 50%, 45 covers have at least one above 50%, and 16 covers have near-total containment.** The corresponding measured references pass on all 52. This is a layout failure even with substantial tolerance.

I compared perturbations of those same reference boxes. Within each page I normalized coordinate RMS displacement to .002 of the corresponding axis. For independent errors I used Gaussian noise per edge. For coupled errors I used the same smooth monotone map per axis, fixing the frame and preserving tied edges. I checked the order-preserving result numerically. These are diagnostic controls using known answers.

| Measured subset | Valid / 52 | Conflicts | Above 50% | Slot IoU | Contact F1 |
|---|---:|---:|---:|---:|---:|
| Reference | 52 | 0 | 0 | 1 | 1 |
| Coupled .002 RMS | 52 | 0 | 0 | .8942 | .996 |
| Independent .002 RMS | 0 | 536 | 0 | .9025 | .676 |
| Run 6 | 0 | 809 | 187 | .1913 | .112 |
| Same draw after projection | 46 | 6 | 3 | .1673 | .276 |

The trained draw has RMS error .1592, vastly above the tiny-noise diagnostic. A high individual IoU can coexist with complete page failure. The real model exhibits both boundary sensitivity **and** gross misplacement. A separate matched-IoU test on the 16 training examples at .8806 obtained 16/16 valid with a common shrink versus 0/16 with independent noise. A stricter 20-group comparison gave the same contrast. These controls demonstrate the importance of *correlated error*. They do not prove that a neural network can never predict coordinated boxes.

### Contacts versus the advertised shared-wall score

Define a directed contact when one right edge meets a left edge, or a bottom meets a top, within .002 page units with more than .015 orthogonal overlap. Compare the exact ordered slot pair and axis. This measures geometry, without claiming physical ink or semantic ownership. Threshold sensitivity is important.

| Distance tolerance | Real links | Raw correct / predicted | Raw F1 | Projected correct / predicted | Projected F1 |
|---|---:|---:|---:|---:|---:|
| .002 | 1,298 | 82 / 165 | .112 | 266 / 629 | .276 |
| .008 | 1,423 | 348 / 637 | .338 | 306 / 671 | .292 |
| .015 | 1,477 | 538 / 1,070 | .422 | 351 / 755 | .315 |

The published .9028 [shared-wall consistency](../src/document_ocr/synthesis/flow_v7/evaluate.py#L76) compares *predicted* border states only where *predicted* walls touch. Two open sides agree too. It does not penalize disappearance of a true contact. On all validation pages at the scorer's .015 tolerance only 667 of 1,896 measured contacts are recovered among 1,341 predictions. Among 1,154 real contacts with corroborating opposed border labels, the model gets both labels right 986 times, but only 437 also meet. Local border prediction and page assembly are distinct skills.

## 4. Can we recover the arrangement from the existing data?

### Test A | Separate position, size and edge order

I substituted one piece of reference information at a time for the measured 1,165 slots. I did not fit a model to validation. These deliberately privileged results diagnose sensitivities. They are unavailable at generation.

| Intervention | Valid / 52 | Conflicts | Covers with a collision over 50% | IoU | Contact F1 |
|---|---:|---:|---:|---:|---:|
| Unchanged | 0 | 809 | 45 | .191 | .112 |
| Give the exact centers, keep predicted dimensions | 0 | 694 | 19 | .627 | .228 |
| Give exact dimensions, keep predicted centers | 0 | 1,018 | 48 | .217 | .103 |
| Give exact coordinate ordering and ties, fit gaps to Run 6 | 52 | 0 | 0 | .168 | .891 |
| Same order and ties, fit gaps to role means | 52 | 0 | 0 | .183 | .876 |

The last two rows take the unique sorted ranks of all observed edge coordinates on each axis. Equal edges share a variable. Unknown gaps are fitted by nonnegative least squares, penalizing deviation from proposed coordinates and relative extents, with a .02 denominator floor and .0002 numerical gap. I normalized only if the result exceeded the frame. The solver receives exact order and ties, no reference lengths. Seven fitted Run 6 boxes still have a dimension below .005. Reference contact at tolerance .002 includes near-equalities as well as exact ties.

Centers are a much larger source of *matched IoU* error than sizes here. Neither is sufficient to pack the form. Even the oracle order can produce a valid but badly proportioned page. Predicting a complete global edge order would be expensive and excessively restrictive for unrelated sections. The positive result motivates **local shared seams and explicit extent allocation with capacity checks**.

### Test B | Learnable relationships without requesting another label

For each pair of distinct, uniquely named, fully measured non-sidebar training cover roles I counted direct contacts in each direction and axis. I divided by the number of times both could be observed **within the same group**, then averaged those rates across supporting groups. Unobserved partners contribute no denominator. At evaluation the query consists of the supplied roles. The scoring mask is used to compare methods on identical observable pairs.

| Method on the 1,036 unique named slots | Correct / predicted of 1,080 reference contacts | Precision | Recall | F1 | Mean group F1 |
|---|---:|---:|---:|---:|---:|
| Run 6 | 78 / 130 | .600 | .072 | .129 | .111 |
| Projected draw | 259 / 515 | .503 | .240 | .325 | .297 |
| Role means | 81 / 146 | .555 | .075 | .132 | .135 |
| Nearest layout | 554 / 952 | .582 | .513 | .545 | .536 |
| Training frequency ≥ .75 | 242 / 269 | .900 | .224 | .359 | .341 |
| Training frequency ≥ .50 | 517 / 635 | .814 | .479 | .603 | .526 |
| Training frequency ≥ .25 | 690 / 1,134 | .608 | .639 | .623 | .575 |

Examples of directional frequencies and numbers of contacts, at .002 tolerance. The last columns count predictions, independently of whether a particular prediction is correct.

| Directed pair | Supporting training groups | Training rate | Observed validation | Raw | Projected |
|---|---:|---:|---:|---:|---:|
| Shipper above consignee | 204 | .836 | 40/45 | 4 | 25 |
| Consignee above notify | 206 | .800 | 41/47 | 10 | 32 |
| Discharge immediately left of delivery | 144 | .824 | 36/40 | 1 | 14 |
| Vessel/voyage left of loading | 124 | .593 | 32/40 | 2 | 11 |

These are frequencies on selected, jointly observable slots. The missingness is selective. We do not know that the same frequencies hold in every masked stratum. Do not hardwire the four examples. Include support counts and back off or leave relations unknown for poorly supported pairs. A direct contact also need not be a printed rule.

### Test C | Actually apply those links

I imposed equality on predicted edge pairs above each training frequency threshold, using every uniquely named active request, without the held-out coordinate mask for choosing links. For each axis I solved least squares for shared variables with coordinate and relative span residuals. Relative change uses a .02 denominator floor. No clipping, non-overlap constraint, frame rescue or content fit was added. With no links it reproduces the original predictions.

| Threshold | Requested links | Unique-slot F1 | Unique-slot IoU | Whole-request valid | Conflicts |
|---|---:|---:|---:|---:|---:|
| No ties | 0 | .129 | .210 | 0/52 | 873 |
| .75 | 294 | .390 | .208 | 0/52 | 768 |
| .50 | 680 | .581 | .194 | 1/52 | 705 |
| .25 | 1,205 | .594 | .165 | 0/52 | 548 |

Across six raw seeds at .50 the F1 range is .581–.595 with only 0–2 valid pages per draw. On already projected layouts, applying .50 reduces whole-request validity from 44 to 15. Independent pairwise votes can conflict with one another, with third fields or with the available frame. **Use these data as supervision and a baseline for selecting coherent structures. Do not ship the tying heuristic.**

## 5. Which explanations survive the side experiments?

### Projection and realism

I ran [the repository projector](../src/document_ocr/synthesis/flow_v7/projection.py) on the *same* raw outputs. It is an experimental geometric repair. The published [LACE work](https://proceedings.iclr.cc/paper_files/paper/2024/hash/25d61d11fcbbfb28d1fbcc217141e776-Abstract-Conference.html) is background for constraints, not evidence that the local implementation reproduces that method's results.

| Draw and scope | Raw | Projected |
|---|---:|---:|
| Official held-out sampler validity | 18/127 | 118/127 |
| Official full dense requests, dataset sidebar definition | 0/52 | 44/52 |
| Same 127, matched box IoU | .1833 | .1616 |
| Official blueprint sampler validity | 1/40 | 28/40 |
| Earlier projection script's separate held-out draw, sampler validity | 19/127 | 113/127 |
| Same separate draw, matched box IoU | .1779 | .1623 |

The external script changed seeds and batching. The forensic Markdown table lists approximately .182 projected IoU. Its own archived gallery JSON records .1779 → .1623. I verified the latter pair against all 1,774 measured positions. The script re-queries border states after projection without changing coordinates. [Dataset sidebar exclusion](../src/document_ocr/synthesis/flow_v7/dataset.py#L335) considers kind or role. [Generated diagnostics](../src/document_ocr/synthesis/flow_v7/model.py#L1614) use role. On the separate projected draw this alone changes the reported count from 113 to 114. Use the same mask on both sides.

There is also a negative-control problem in the [two-sample test](../src/document_ocr/synthesis/flow_v7/evaluate.py#L179). A row-random fold can put a real example in one fold and its paired counterpart with the opposite class in another. Giving the classifier **two identical copies of the real features** returned AUC .205 with seed 7806, median .184 in 50 runs. That should be chance. I kept each pair and its entire isolation group together, used training-fold scaling, the same logistic feature family and 30 five-fold assignments. The identical-copy control then gives median .500.

| Median grouped AUC on 78 matched covers, 44 groups | Raw | Projected |
|---|---:|---:|
| All 18 features | .963 | .863 |
| Only x and y alignment scores | .954 | .850 |
| Remaining 16 features | .699 | .772 |

Real, raw and projected x alignment means are .775, .391 and .764. The corresponding y values are .528, .315 and .285. Summed region area is .406, .372 and .349. Projection improves x while y and non-alignment discrimination deteriorate. The remaining realism gap persists after fixing the fold issue. These are geometric descriptors of matched visible subsets. The higher donor-free .9987 score also mixes different requested inventories and missingness. Neither is a validated surrogate for extractor F1.

### Symmetry and the 16-cover training probe

- The external repetition bucket contains **143 unknown-role slots and 64 actually repeated known roles**, of which 57 share their entire categorical token. On the replicated seed 7001 draw, optimal matching of these 57 changes .0593 IoU to .0722. Permuting only equivalent instances on the reference itself can drive the script's duplicate score down to .256 with the geometry unchanged. Report both set assignment and instance accuracy where identity is meaningful.
- Repetition is real and secondary. On the official draw, 797 of 1,087 all-page conflicting pairs under the dataset sidebar rule involve **two unique named roles**, versus 25 sharing a known role. A separate CPU replay retaining only unique named measured slots for scoring still gets 0/52 dense pages valid. Instance IDs alone will not solve the packing problem.
- The 16 selected covers came from 16 groups with 419 proposed slots, ten removed on five pages, 409 kept and 20 without role. Only 11 have every proposed box, only one has every proposed box and role. All 16 have distinct role multisets even before a page ID. The available toy results are informative about fitting a small seen set. They do not prove a specific symmetry ceiling.
- I inspected the external training probes and used their archived outcomes rather than rerunning toy training. Test3 A to B changes time scaling, time distribution, endpoint and noise consumption together. The experiments use a single training and sampling seed per arm. Later identity variants change semantic inputs and schedule length. The 800-step loop also differs from the production trainer in jitter and coupling. No unique causal percentage can be assigned.

### Time, noise, train loss and inference

In the so-called 90% start, each normalized observed coordinate becomes `0.90 x + 0.05 + 0.05 z` for standard Gaussian z. **Every edge is perturbed.** Before the first model call the 32 development training covers already have zero valid layouts, 13.81 collisions per page and .1643 IoU. The final result is zero valid, 13.63 and .3869. Validation moves from .1499 to .2793 IoU, also zero valid. Denoising recovers some placement and fails to restore physical coherence.

A matched frozen-weight replay under the same loss protocol gives box velocity MSE .36381 validation, .16174 all training, .04613 development training and .18801 known-form training. The apparent 12.8× ratio mixed online and validation protocols. A material generalization gap remains, approximately 2.25× against pooled training.

The [velocity conversion](../src/document_ocr/synthesis/flow_v7/model.py#L326) gives normalized endpoint error proportional to `(1−t)/2` times velocity error. From t=.50 to .97 validation velocity MSE rose from .206 to 1.833 while endpoint RMSE **fell** from .1135 to .0203. At .97, simply carrying the noisy observation forward scores .01533 RMSE in the matched residual check, better than .02058 for the learned estimate. This indicates weak incremental correction near that endpoint. It does not isolate time embedding scale. Raw sinusoid cosine for .90 versus .95 is .999913, learned embedding cosine .9611.

[Sampler lines 1478–1535](../src/document_ocr/synthesis/flow_v7/model.py#L1478) feed back a previous estimate while training uses a detached current-time prediction. At 40 steps and configured stop .92, the final clean read happens at .897. On a paired dense 32-case test, moving that read to .920 changed 15.66 conflicts/page to 16.00. Disabling feedback gave 15.81, current-time feedback 15.88, zero table flags 14.81 and zero caption flags 19.47. **Every variant gave zero valid.** The time scale, feedback schedule and readout deserve controlled ablations only after the structural contract works.

A separate confirmed issue is the [cross-edge alignment loss](../src/document_ocr/synthesis/flow_v7/model.py#L991). It can compare zero-filled unknown coordinates without requiring both specific endpoints. Of 38,679 cross-edge pairs, 195 are unsupported, including 97 with both compared ends missing. A jitter replay still gave 125/38,674. Also 659/32,985 complete training boxes violate at least one [minimum span preference](../src/document_ocr/synthesis/flow_v7/model.py#L1044). Fix endpoint masking and measure role-dependent physical fit. The observed incidence is too small to assign this the whole failure.

## 6. Confirmed failures outside the page geometry model

### The blueprint asks for a cargo arrangement it rarely saw in this form

**Reproduction correction.** The original CPU intervention below used a separate [blueprint sampler](../src/document_ocr/synthesis/flow_v7/blueprint.py#L228) suite with seed 7532. The [archived evaluation](../src/document_ocr/synthesis/flow_v7/evaluate.py#L609) used **7537**, base seed 7506 plus 31. The [paired replay and factorial checks](r38-flow-v7-probes-20261224/seedcheck.md) reproduce the published Gate 1B values, preserving CUDA batch composition, noise and all unaffected outputs.

Of 639 requested cover tokens, 81 lack kind and 62 on 22 of 30 covers have a role, family, kind and multiplicity combination unseen on training covers. Sixty on 21 covers remain unseen across training pages. Novel combinations can be desirable. [Adding required roles without supplying their defining kind](../src/document_ocr/synthesis/flow_v7/blueprint.py#L330) creates an avoidable mismatch. Both cargo kinds are missing on 16 covers, with just the canvas kind missing on one more. All 740 active training headers and 749 canvases have the corresponding kind across page types.

| Official CUDA replay, same 16 requests | Original | Supply both kinds |
|---|---:|---:|
| Direct heading/body collisions | 14 | 1 |
| Mean absolute separation of the facing y edges | .14969 | .01657 |
| Collisions involving cargo | 56 | 25 |
| All other collisions | 151 | 157 |
| Valid covers | 0 | 0 |

All 14 initial collisions disappeared and one new collision appeared. The 30 covers had 376 → 351 overlaps and zero valid in either arm. On 25 validation covers with unique, typed, measured cargo children, withholding and then restoring these inputs in the original CUDA batches gave 23 → 3 direct collisions, gap .12196 → .02132, canvas IoU .18355 → .45742 and heading IoU .00676 → .13687. Neither arm yielded a valid page. The earlier CPU suite's 18 affected requests across three draws gave 44/54 → 9/54 collisions. The repeated draws are a separate sensitivity check. The evidence supports representing cargo as a typed component with linked children and using the same input convention during training and generation.

A related pool problem affects later sheets. A legal column can override an explicit page function. Of 235 candidate legal entries, 102 are explicitly hybrid riders and 21 have unresolved page role. Eighty-nine contain a cargo canvas, about 8% selection probability under the weights. This did not account for the four official legal draws. Missing freight or ruling controls can also flow into pools named like explicit negatives or full ruling. Test observed negatives, positives and unknown separately. In serialization [unknown roles become other static boxes](../src/document_ocr/synthesis/flow_v7/model.py#L1612) on 152 validation slots and [18 later pages with missing function become covers](../src/document_ocr/synthesis/flow_v7/model.py#L1679). Preserve unknown and unresolved identities in diagnostic export.

### The table predictor can read whether its answer was observed

In [training](../src/document_ocr/synthesis/flow_v7/model.py#L828) the coordinate observation flag and masked coordinate enter the predictor. Among supervised occupancy targets, **3,894/3,894** with an observed starting coordinate were used. **0/2,322** confirmed unused slots had one. A further 985 positives lacked a coordinate. No training page flags all 14 coordinates available. [Sampling](../src/document_ocr/synthesis/flow_v7/model.py#L1360) turns them all on. The model can exploit an answer-dependent training signal unavailable at generation.

I reproduced the 16 paired freight tests with seed 7706. Before contiguous-prefix and spacing decoding, the average numbers of positive logits above the decision threshold are 6.4375 and 6.125 for yes and no. **Every pair decodes to equal counts**, mean 6.0625 on each side.

- With the same weights and noise, clearing observation flags throughout gives 4.00 versus 2.0625 above threshold but only .75 versus .50 after decoding. Only three of 16 positive requests have at least two columns. Clearing only coordinate values while leaving flags gives 6.00 versus 6.0625 decoded.
- On the fixed held-out trajectories, replacing just the final read with the true annotation masks raises freight used F1 from .659 to 1.000 and correct positive cargo counts from 0/17 to 10/17. **This is deliberately leaked information** used to identify dependence. A deployed model cannot look it up.
- The paired test itself is unusual. It masks the local grid kind while retaining a charges token. No training covers with a missing-kind charges token have positive freight control, only six have negative control. Yet the failure survives on naturally observed cover conditions. All 29 positives and all 28 negatives emit **six latent columns**. With both requests on 74 covers lacking a charges token, every pair also emits six on each side. The renderer can separately suppress an unwanted grid.
- The paired vertical-border effect of .4982 under a style change is genuine in the probe. It combines semi-ruling with positive freight, seen together on one training cover. Broad control reliability is unestablished.

The appropriate change is to condition on intended table presence when specified, predict its schema and count first, then divide the relevant frame. Use annotation availability to restrict the loss. For true editing, observed pins must be a separate input sampled with the same meaning and support during training. A partial five-column prefix with unresolved suffix is a lower bound. Only a verified empty track is a negative.

### Why apparently excellent local metrics mislead

| Measured output | Run 6 | Simple training reference or stricter test |
|---|---:|---|
| Printed chrome kind | 1,113/1,119 | Role mode 1,116/1,119 |
| Caption placement | 839/920 | Role mode 860/920 |
| Static line bucket | 1,174/1,455 | Role mode 1,187/1,455 |
| Orientation | .9988 | All 1,733 observed labels are horizontal |
| Binary border macro F1 | .8260 | Role, kind, style and side majority .7657. Removing border feedback gives .8160 |
| Cargo occupied-slot F1 | .9008 | 210 decisions on 35 pages. Exact nonempty count 0/17, exact empty 7/7 |
| Freight occupied-slot F1 | .6585 | Only 20 pages. Positive count 1/3 and empty 10/14. Six for positive control, otherwise zero, scores .931 on that mask |
| Cargo body divider F1 | .429 | 23 observed decisions |

There is genuine signal for border status. The remaining high local accuracies are mostly achievable from identity or imbalance. The freight rule is a diagnostic of the evaluation distribution. It would be a poor generator. On the 17 fully observed positive cargo tracks in ten groups, truth was one column twice, four once and five 14 times. Prediction was six throughout, including all 14 cover cases. Measure exact count, ordered semantics and matching dividers alongside per-slot scores.

### The bridge can corrupt a good table before OCR

I traced [column construction](../src/document_ocr/synthesis/flow_v7/render_bridge.py#L835), [content assignment](../src/document_ocr/synthesis/flow_v7/render_bridge.py#L940), [wrapping](../src/document_ocr/synthesis/flow_v7/render_bridge.py#L488) and [painted dividers](../src/document_ocr/synthesis/flow_v7/render_bridge.py#L1255). I tested the original 30 sampled covers with the exact synthetic entry scenarios and compared the projected versions one for one.

| Cover suite | Raw | Projected |
|---|---:|---:|
| Reported usable cargo columns | 30/30 | 30/30 |
| Raw geometry valid | 0/30 | 18/30 |
| Blank / filled geometry valid | 11 / 4 | 29 / 25 |
| Decoded, heading and body column counts agree | 15/30 | 9/30 |
| Heading wholly above body | 16/30 | 16/30 |
| Complete equipment IDs in the body | 31/60 | 27/60 |
| All IDs retained on the same cover | 17/30 | 15/30 |
| Raw and filled validity, correct order, equal counts and all IDs | 0/30 | 9/30 |

These last nine are an upper bound under limited checks. Correct transcription of all values, page identity, economic meaning, OCR and independent extraction have yet to be verified. Several mechanisms were separable.

1. The first start is a frame anchor. The cargo spans can use it as an interior cut if displaced inside the current box, unlike the physical divider and freight paths. On ten raw covers the heading and body have different counts. A synthetic three-column fixture produces four captions. Removing the first anchor **only** from the interior-cut computation in memory improves three-way agreement from 15 to 20 raw, 9 to 17 projected, and IDs from 31 to 35 raw, 27 to 31 projected. Joint passes remain zero raw and rise from nine to eleven projected.
2. The bridge truncates an overlong word to `max_chars`. All 60 raw IDs reached wrapping and parts of 29 disappeared on 13 covers. Twenty of those losses on nine covers had `truncated_cells=0` because that counter catches vertical overflow. One affected cover passed filled geometry. An atomic value must fit, be moved to an allowed continuation, or cause explicit rejection. A truncated prefix must never count as a successful disclosure.
3. [Header titles](../src/document_ocr/synthesis/flow_v7/render_bridge.py#L178) and body dispatch both bind description to the fourth column of a six-span template. In the 47 earlier six-visible-start cases the center of the recognized description heading fell in the third on 44, including all 16 with a known suffix. Forty-three of the 47 belong to one group. This is a lexical witness, insufficient to mandate “third” globally. Both the semantic heading and its values must refer to the **same generated column ID**. The seven-span path also prints a fixed equipment type at line 983 that conflicts with two test scenarios. Flipping all predicted static line buckets changed none of 40 vector pages or reports.
4. A separate two-location stress case puts a freight panel before a grid. [Projection](../src/document_ocr/synthesis/flow_v7/projection.py#L318) follows the first charges role, sending starts outside the grid and out of order. Zero such assignments among the official 30. This is a latent path, distinct from the failures counted above.

I then used **25 held-out covers from 16 groups**, each with one measured header and canvas. I crossed each with the three predefined synthetic scenarios. That yields 75 paired trials and 150 IDs per arm. No real shipment text was inserted. “Local pass” requires order, count agreement, geometry on both boxes, local filled geometry and ID survival.

| Frozen intervention | Counts agree /25 | Header above /25 | IDs kept /150 | Cut / omitted | Local pass /75 |
|---|---:|---:|---:|---:|---:|
| Original | 21 | 22 | 138 | 12 / 0 | 57 |
| Reference boxes only | 15 | 25 | 67 | 65 / 18 | 31 |
| Reference boxes and affine remap of starts to body | 23 | 25 | 120 | 12 / 18 | 57 |
| Original, correcting anchor consumption | 25 | 22 | 150 | 0 / 0 | 66 |
| Reference boxes, correcting anchor | 24 | 25 | 127 | 5 / 18 | 58 |
| Reference boxes, remap and anchor correction | 25 | 25 | 132 | 0 / 18 | 63 |

Absolute predicted starts can become meaningless when just the boxes move. A true shallow band can be too short for the unrelated fixture. These tests do not imply that real geometry harms quality. **All six arms still get 0/14 exact positive reference counts**, and all fail the whole-page joint check because of other conflicts. On the single held case with the two boxes, complete occupancy, starts and dividers, the counts were 6/7/6 raw, 6/6/6 with true positions, 5/5/5 with the true track but wrong ordering, and 5/5/5 in correct order with both. This is exactly why a table needs to own its children, coordinate frame, column roles and flow of entries.

The renderer findings apply to the **V7 evaluation bridge and its synthetic fixtures**. They do not measure error rates of a separately trained Clerk or Paddle OCR. They show that the present test can deliver wrong documents to either.

## 7. Are the R38 labels really complete guillotine trees?

A guillotine layout recursively splits a rectangular parent all the way across into children. A test that separates groups of boxes by cuts can succeed with large arbitrary gaps. Even at zero tolerance, two narrow strips with 90% empty space between them pass separation. A different counterexample is a gapless five-piece pinwheel that fails every full first cut. An exact leaf partition needs disjoint interiors, complete coverage and recursive separability.

I ran the supplied `_check_guillotine_partitionable` and an independent union, separation and constructive reconstruction audit. In the 1,384-cover analysis, the marginal counts for tolerant separation and raw validity are both 1,378. They differ on 12 rows and intersect at 1,372. The prior 99.57% is reproducible **as tolerant separation**, including cuts up to .010 into a cell.

| Boxes submitted | Sheets | Raw valid | No positive overlap | Separate at .010 | Strictly separable | Exact tiling with these leaves | Within ±.010, same leaves |
|---|---:|---:|---:|---:|---:|---:|---:|
| Issued cover rectangles | 1,384 | 1,378 | 1,351 | 1,378 | 1,112 | 0 | 7 |
| Area-dense subset | 296 | 294 | 287 | 292 | 217 | 0 | 6 |
| All released slots boxed, both folds | 85 | 85 | 83 | 82 | 62 | 0 | 5 |
| Original 16 training probe | 16 | 16 | 16 | 16 | 10 | 0 | 0 |
| Full canonical proposals on same covers | 1,384 | 802 | 605 | 1,213 | 472 | 0 | ≤155 |
| Raw reader proposals before canonicalization | 1,384 | 1,130 | 1,125 | — | 1,098 | 59 | ≤190 |

**Proof and limits.** I used the tight frame enclosing the submitted non-sidebar boxes. A hole inside that frame cannot be fixed by choosing a larger frame. For tolerance ε, the eroded original frame must still be covered, every allowed leaf lies inside its expanded rectangle and the compulsory interiors must be disjoint. Only 1, 3 and 8 candidates survive those necessary tests at .003, .005 and .010. Intersecting allowable seam intervals recursively and checking emitted rectangles produces 1, 3 and 7 witnesses respectively. The eighth .010 case has a mandatory middle slab between two spanning cells. At another compulsory x interval no rectangle can cover the slab's height. All seven witnesses belong to two known-form training groups. This distortion exercise permits moving even measured sides and does not authorize doing that to the labels.

**What if we explicitly represent the rest?** On every one of the 1,112 strictly separable sets, inserting unknown leaves for gutters and orthogonal padding reconstructs the known coordinates to within 1e−10 using unrestricted positive split fractions. The deterministic balanced construction adds a median **15** leaves and yields 52 nodes after flattening. It need not be minimal. Allowing .003 movement with extra leaves yields 1,357 geometrically feasible covers if every edge may move, 1,193 if explicitly drawn edges stay fixed, and 1,113 if only explicitly open edges may move. No semantic or printability credit is implied.

### Why the gaps matter

Median union coverage inside the tight frame is .43075 for issued boxes, .89890 on the area-dense subset and .90453 on the 16. Using original nonempty deskewed OCR, I counted **58,753 line rectangles wholly inside the tight frame but with no positive-area intersection with any issued rectangle, on 1,280 covers**. Even after expanding every box and eroding the frame by .010, 54,304 unrepresented line centers remain on 1,264. There are 1,738 whole lines on 201/296 dense sheets and 28 on five of the 16.

These include possible OCR errors, excluded overlays, headings, legal text and other material. A missing line need not be a new field. A gap without OCR could still be artwork, an empty cell or intended writing space. Treating every added leaf as blank, printable or negative supervision would bake a false distribution into the new model.

Restoring every canonical proposal raises median union coverage to .93289 and reduces whole missed lines to 244 on 177 covers. That is a strong reason to **retain the proposals as hypotheses**. It also introduces real conflicts. Compared with raw readings, 389 sheets lose raw validity, 61 regain it, 656 lose strict separability and 30 regain it. The canonicalization process serves field allocation and can alter the meaning of an open side. This paired test does not isolate a particular snapping transform. Audit the first geometry-changing operation per conflict before changing it.

### Geometry evidence is mixed

The [addendum](r38-flow-v7-supervision-contract-addendum-2026-12-23.md#L64) distinguishes physical stroke centers and open allocations. Of 26,891 fully boxed non-sidebar observations, 7,731 have four positive border labels, 18,400 have some masked border and 2,937 have an explicitly open edge. The latter two can overlap. Of 107,564 sides, 67,158 are drawn, 4,832 open and 35,574 unknown. I found 3,980 rectangles with four matching original PDF plus raster-dark witnesses within .003, and 3,267 matching a four-sided independent PDF plus dark rectangle. These are witness counts. Raster-only pages and alternative proof routes are real.

[Independent rule evidence](../scripts/r38_refine/rule_audit.py#L131) yields at least ten stable dark rectangles on 983 covers, and at least ten also corroborated on all PDF sides on 378. These detections can be nested, partial or incidental. Neither set tiles a whole tight frame at this threshold. PDFs remain useful. Embedded text and all-four-side vector proof cannot be compulsory for scans or semi-ruled forms.

**No measured yield of 1,200–1,600 complete trees follows from these data.** The analysis also cannot bound what a better reader could recover in the future. Preserve unobserved extent as a first-class state and measure how much can be independently resolved.

## 8. Why V6.1 looked better and what to borrow

### Give the same tree to three sizing methods

I replayed the older epoch-700 checkpoint on all 253 validation trees, 4,905 leaves, CPU seed 7101, 24 steps, guidance 1.15. [The validation path](../scripts/train_flow_v61_dit.py#L63) supplies topology, ordered siblings, roles, borders, demands and style. I compared equal splits on a median frame, and a training-only median frame plus median child log weights by parent kind, zone and ordered child kind/zone/role signature. The latter uses equal splits on the 255 of 7,202 child positions with unseen signatures.

| V6.1 supplied tree | Valid | Mean coordinate L1 | Leaf IoU | Corresponding leaves disjoint | x alignment |
|---|---:|---:|---:|---:|---:|
| Compiled reference | 253/253 | 0 | 1 | 0 | .669 |
| Equal splits | 253/253 | .05759 | .2447 | 981 | .731 |
| Training medians | 253/253 | .03169 | .4251 | 879 | .673 |
| Learned sizing | 253/253 | .03533 | .3806 | 759 | .632 |

Equal splits demonstrate what the representation guarantees. The median baseline is better on pooled IoU and L1 but worse on zero-IoU leaves and overfills the frame, .879 mean page coverage versus .801 reference and .809 learned. The [reported .70055](../src/document_ocr/synthesis/flow_v6/flow_dit_v61.py#L437) is **1 minus generalized IoU**, giving .29945 generalized IoU. The [track alignment field](../scripts/train_flow_v61_dit.py#L232) is set to literal zero. It cannot establish perfect alignment. These trees and provided inputs prevent a direct V6-versus-V7 quality ranking.

### Transferring the old tree can be impossible for a particular document

The [older compiler](../src/document_ocr/synthesis/flow_v6/corpus_compiler_v61.py#L696) initializes missing cut priors and [inserts absent route roles](../src/document_ocr/synthesis/flow_v6/corpus_compiler_v61.py#L908). All 2,831 compiled training and 253 compiled validation outputs meet the old partition invariants. This says what the compiler produced. Only 635/1,468 training and 42/169 validation covers flag PDF rules.

I matched 833 covers by source and raster digest in a common unskewed frame. For unique corresponding measured roles, old compiled cell versus R38 allocation IoU averages .822 for consignee, .706 shipper, .349 port of loading, .399 discharge and .114 bill number. The two definitions need not coincide. There is also a discrete obstruction.

If the [lowest common ancestor](../src/document_ocr/synthesis/flow_v6/guillotine_schema.py#L460) puts A before B on some axis, any split proportions require A.end ≤ B.start. Where the R38 pair violates this, at least one endpoint must change by half the positive difference. On 671 covers with at least two comparable route roles, **360 require a move above .01, 278 above .05 and 64 completely invert a pair**. Both ports alone invert on 33/474. Only 9/654 party comparisons require more than .01. An improved proportional model cannot restore the measured route order under those particular old trees. Reuse shared cuts and sizing controls. Recover topology from aligned evidence separately.

The existing [codec](../src/document_ocr/synthesis/flow_v6/guillotine_schema.py#L126) also caps nodes at 64, depth at 5 and siblings at eight, floors ratios at .02 and limits the generated frame to [.015,.985]. On the 1,112 exact constructions above, 369 fit the shape limits, 44 preserve observed positions through ratio encoding alone, 32 with the generated frame, and only 27 satisfy all three. Some 451/1,384 already have a side outside the old frame. These counts apply to one construction. They are a regression test for a new codec, not an upper bound on optimized trees.

### Recombination showed promise, with important qualifications

I reconstructed 120 archived plans and matched their cover role sequences to the stored HTML, separating the 20 extra equipment strips. All 81 compositional draws have distinct ordered tree signatures absent from training. The 39 whole draws have 35 signatures, all seen. Joint DOM, verbatim and policy passes are 63/81 and 24/39 respectively. The comparison is observational. [Planner](../src/document_ocr/synthesis/flow_v6/planner_6a_v61.py#L426) banks cover upper, route, cargo and footer subtrees plus a procedural freight band. They do not enforce different source families. Novel combinations establish recombination, without proving realistic joint choices or independent learned topology.

- **Split contamination in a possible comparator.** Of 90 V7 validation covers, 74 share a source PDF digest with V6.1 training and 80 with V6.2. Of 52 dense, the counts are 45 and 47. A shared file need not be the same page. Rebuild banks and comparators under a common exclusion split before claiming unseen performance.
- **Verifier negative control.** I changed only destination handover, changing CY to DOOR and other values to CY. On the 64 affected V6.1 interventions the pre-Flow plan, regenerated pre-Flow HTML and check outcomes on the frozen OCR remained unchanged. Of 87 otherwise DOM-clean dual passes, 48 accept both conflicting labels. Another 45/87 dual passes in V6.2 show the same issue. This establishes a blind spot, without estimating how many original labels were wrong. [Planner](../src/document_ocr/synthesis/flow_v6/planner_6a_v61.py#L216) and [renderer](../src/document_ocr/synthesis/flow_v6/renderer_6c_v61.py#L721) consume other movement fields. The [PDF overflow check](../scripts/certify_flow_v61.py#L434) counts pages after fitting.
- **Limits of prior realism evidence.** The earlier V6.2 .4773 footer comparison used pseudo-regions, with all 3,062 request homes reproducible from original tree and style within .0002. Of 2,793 reference bottom-quarter centers, 1,737 are absolute macro lines reused in that arm. This diagnostic cannot substitute for OCR on unseen generated forms. The V6.1 ceiling and certification runs share all 120 targets and scan profiles. V6.1 and V6.2 certification sets share zero exact targets. Do not rank them as paired arms.

## 9. Reformulate the problem around a blank form that can be used

**Keep the separation of carrier form and clerk.** A carrier may use exactly the same cover for two or twenty containers. It can provide a shallow summary cell, a standard rider with a row grid and a cross-reference. The clerk chooses how to use those options, including when to continue. Letting a model stretch the printed cover until every randomly selected shipment fits would destroy a real convention. Conversely, sampling a random page with no capacity description and slicing a value to fit invalidates the extraction target.

### Proposed minimum representation

| Layer | What it owns | Evidence and output |
|---|---|---|
| Form family and page functions | Compatible cover, rider, hybrid, terms and allowed repeats | Page function, pair evidence, repeated section and continuation links. Separate unknown, optional and prohibited |
| Physical structure | Frame, axes, shared seam segments, junctions and cell faces | Vector rules where trustworthy, raster runs and intersections, supported open sections. One shared edge object can belong to both neighbors |
| Logical regions | Group, role, kind, instance and parent | A party block may have several writable lines. A spanning heading may own several columns. Repeated roles have distinct structural addresses |
| Allocations and layers | Inner writable area, padding, reserved but unidentified space, overlays | A minimal open allocation is allowed inside a larger face. A stamp can overlap a face without granting a second writable cell the same area |
| Table | Grid, single panel or list, ordered column identities, spans, optional strokes and capacity | Infer count or a censored count from occupancy. Predict positive relative widths within the owning frame. Heading, rules and body use the same boundaries |
| Immutable print | Caption/category, position, font metrics and allowable variants | Use independently cleared strings or independently authored vocabulary. No private donor text in templates |
| Entry plan | Which facts go where and how they continue | Synthetic fact IDs, physical fit, legal alternative slots and repeat rules, distinct entity and row keys |
| Observation and supervision | What was actually transmitted | Trace fact → printed runs → observed OCR and positions → attributable target. Explicit ambiguity, omission and rejection dispositions |

For example, a freight payment panel can be present without a monetary grid. The negative label applies to the grid only. If money columns are specified, create one local coordinate interval and store the left boundary separately from ordered internal breaks. A header may span multiple child columns. The description column can be third or fourth because the schema binds content by identity. Every optional deletion or insertion must update spans, rule endpoints, headings and destinations together.

Use a rectangular slicing tree for groups where a roundtrip demonstrates it is appropriate. For a partially ruled grid, model a shared row/column system with local spans. For a non-slicing arrangement, allow a planar arrangement or a local constraint graph under a parent frame. Keep intentional overlays in a different layer. An unsupported structure must remain unresolved. Never turn it into a default carrier layout to satisfy a codec.

This proposal uses established ideas selectively. [LayoutFlow](https://arxiv.org/abs/2403.18187) supports the feasibility of generative flow for layouts generally. It does not settle this B/L task. [Graph2Plan](https://arxiv.org/abs/2004.13204) motivates explicit relational inputs. [HouseDiffusion](https://openaccess.thecvf.com/content/CVPR2023/papers/Shabani_HouseDiffusion_Vector_Floorplan_Generation_via_a_Diffusion_Model_With_Discrete_CVPR_2023_paper.pdf) is a useful analogy for learning vector geometry with incidence constraints. [PubTables-1M](https://arxiv.org/abs/2110.00061) motivates canonicalization of ambiguous table structure. The [Table Transformer evaluation tools](https://github.com/microsoft/table-transformer) separate topology, location and content. None supplies a ready-made maritime layout ontology or a guarantee of extraction transfer.

### How to recover supervision without invalidating V2

1. **Freeze roles, source identity and split before recovery.** Keep the current release immutable. Preserve source, page, rotation, registration, proposal, group and original witness IDs. Build a sidecar of structural observations. Keep existing protected examples outside fitting and bank construction. Derive new model splits once across all candidates, including old baselines.
2. **Reconcile three views together.** Compare reader estimates, canonical proposals and issued allocations against physical vector/raster evidence and deskewed OCR. Follow a lost cell through the first failing transform. Stratify the 389 validity losses and 61 recoveries by transform, page function, scan quality, ruling and group. Both directions matter. Match real walls to a shared segment before moving either incident face.
3. **Record unresolved extent without inventing fields.** Separate observed stroke, supported implied division, open allocation, blank gutter established by evidence, occupied but untyped, and unresolved. If only an outer parent is supported, keep its size and inside/outside constraints and mask child topology. Link every in-scope OCR region to a candidate, unresolved group or independently justified exclusion. Preserve content-bearing gaps.
4. **Recover cargo and route groups before style.** Revisit the 361 dependency-only cargo instances, especially the 301 compound-anchor cases. Seek the outer band, the separator between headings and body, relative column extents and continuation ownership independently. Recheck the 74 strong joint training examples and their contrasting partial cases, including empty and one-column examples. Do not equate complete starts with known divider ink. The held-out 25-pair experiment has only one case with every one of those properties.
5. **Use visual adjudication where it changes the structure.** Prioritize alternative outer boundaries, spans, non-slicing partitions, ambiguous cargo versus equipment grids and unexplained occupied regions. Give the reviewer the whole page, local crop, competing boundaries and adjacent sheet when relevant. Blind it to intended promotions and include held controls. Seek a contact, owner, span or unknown decision. Independent geometric evidence and disagreement review must remain distinct from model confidence. No general MPCI relabel of the historical 600 is required for this question.
6. **Certify per capability.** A partial sheet can teach typed extents, contact, order, local table layouts or borders without teaching a full inventory. A whole-form target additionally needs resolved mandatory functions, print versus writable extent, closed geometry, no unsupported clipping or coercion, and a valid page family. Keep the original label mask, the training query, and the optional editing mask separate. Report coverage lost at every operation, with intersections and group-balanced exposure.

### Run experiments in this order

| Decision | Paired test | Stop or advance rule |
|---|---|---|
| 1. Can the representation preserve a real sheet? | Compile and decode with **no learned model**. Test measured, proposal and reconstructed geometry separately. Re-render blank forms for diverse ruled, open, mixed, table and rider strata | Every accepted structure roundtrips to its own evidence tolerance. All changes to measured seams are explained. Unknown content has a disposition. Report success over all attempted groups and the clean subset. If the codec moves true seams or invents cells, fix it here |
| 2. Can the entry layer transmit the right facts? | Replay the 30 and 25 panels and new adversarial fixtures on known-good layouts. Move headings, change the first anchor, reorder columns, change one equipment digit, owner, unit, quantity or handover, exceed capacity, add a continuation | No lost or altered atomic value can pass undetected. Every required counterfactual changes the relevant evidence or is refused. No header/body disagreement. Require explicit continuation, reselection or rejection when necessary. Measure rejection and retry rates |
| 3. Is the bottleneck structure or proportions? | Cross reference versus proposed structure with measured versus generated sizes on compatible topology. Include equal split, conditional medians, retrieval and compositional controls, then learned sizing | Compare shared-contact precision/recall, exact table semantics, signed seam displacement, usable area, worst conflicts, per-group tails and fixture pass rates. Require improvements over simple controls on their intended dimensions without worsening content preservation |
| 4. Can a new form be generated without a donor? | Compare training-only compatible subtree recombination against a learned discrete plan with the same constrained decoder and entry fixtures | Measure novelty of ordered groups, role and relationship coverage, nearest source similarity, duplication, family diversity, conditional fit and raw acceptance before retries. Novel but broken layouts fail. Report training-derived recombination separately from generated topology |
| 5. Does OCR preserve the gain? | Render identical shipments across surviving variants with the same raster and scan profiles. Run actual Paddle, native order, tokenizer and spatial alignment | Compare balanced real-to-real neighborhoods, precision and coverage, contact and reading-order structure, field survivorship, unit and owner recovery, truncation and contamination. Report strata and group intervals alongside the pooled scores |
| 6. Does the extractor benefit? | Freeze common fields, labels, decoder, target geography, matched training budgets and grouped validation. Compare current synthetic baseline, constrained recombination and best learned arm with identical facts where possible | Require paired field and document results on the real task, rare groups, invalid outputs and leakage. Run a protected final test after development decisions. A better diagram or lower AUC cannot satisfy this gate |

“Measured sizes with proposed structure” is defined only for mapped components. For new topology, transfer compatible measured **relative capacities** or mark the cell unmatched and report coverage. Never quietly reuse absolute source positions or the original style/home assignments as a purported generated arm. Measure raw attempts, accepted attempts, retries and final diversity. Otherwise dropping every hard document can improve the published numbers.

### What should actually be learned?

My first comparison would use **one structural decoder shared by three suppliers of structure**. First feed it independently reconstructed trees and grids. Next supply compatible training-derived components with explicit interfaces and source accounting. Then test a learned conditional planner. The planner can predict page family, groups, discrete alternatives, row/column identities, spanning relations and table/continuation choices. It should condition on form conventions and supported services, with a distribution over compatible plans. It should never require a specific real donor at generation.

For sizes, compare empirical conditional distributions with Flow over parent-relative lengths, insets and seam positions. Resolve positive lengths with measured minima, distribute remaining capacity and reject infeasible parents explicitly. A shared segment is evaluated once. A missing annotation cannot determine whether a column exists. A neural sizing model earns its place by improving fit, variety and group-held-out fidelity over the median and simple sampling controls. The 253-tree comparison makes this a concrete hurdle. Keep the structural interface independent of whether the two learned parts are eventually trained jointly.

The **first high-value deliverable** would be a source-to-blank-to-filled-to-vector roundtrip panel with per-component losses, alternative structures and counterfactual evidence checks. Use the existing measured relationships immediately as development labels. Benchmark whole-sheet recovery separately. This isolates what is still missing before paying for another broad relabel, model training or large synthetic generation.

### What this means for R34v2

The experiments establish several reasons this pipeline cannot currently deliver reliable forms. They cannot say how many extractor F1 points each correction will recover. The [earlier paired audit](r37-independent-audit-2026-12-18.md#L176) found the common-task R37 minus R34 difference to be −.07011 on Val60, −.02820 on the low-similarity Val18 and −.01567 on Ext89, with the latter two intervals including zero. Val18 is a subset and the historical native schemas differ. Do not use a single historical number on those 18 documents as the sole gate. Keep the Egypt-heavy evaluation visible, separately test genuinely held UAE traffic when available, and follow the [actual model-input methodology](r37-model-input-realism-2026-12-19.md) with matched sampling and paired groups. No claim about surpassing R34v2 is warranted from the present replay.

## 10. Evidence register and reproducibility

### Source material

The local external report folder is `C:\Users\David\.gemini\antigravity\brain\57a01362-72e2-4a5c-9010-f553fe9b17a0`. Relevant materials reviewed include the following.

- `flow_v7_forensic_failure_audit.md`, especially sections 1, 2 and 4, and `flow_v7_r38_v2_benchmark_and_gallery.md`. These contain the earlier diagnosis, comparisons and recovery proposals. The attachment is a summary of that work.
- `flow_v7_first_principles_blueprint.md`, `flow_v7_unified_io_and_supervision_contract.md` and `flow_v61_guillotine_partition_spec.md`. These are design documents. The proposed joint discrete inventory and continuous generation system differs from the role-conditioned experiment implemented here.
- `scratch/forensic_audit_flow_v7.py` lines 58–138, 414–470 and 540–606, `probe_train_paradox.py`, `probe_bugs_and_ceiling.py`, `probe_test3_16cover.py`, `probe_symmetry_vs_flatbox.py`, `eval_run6_raw_vs_lace.py`, their archived results and `flow_v7_final_gallery/run6_raw_vs_lace_summary.json`. Toy training results are historical. The new measurements are replays and controlled inference or data probes.
- I inspected the raw and projected full-ruled freight cover 01, semi-ruled cover 05, the symmetry diagnostic and example historical real and older generated pages. In the projected examples, a cargo heading can sit below its body even when boxes have been separated. The historical `r38_12823_visual_gallery` cases predate the final V2 and illustrate the distinction between complete and masked observations. The quantitative conclusions use the pinned current rows.
- Repository runs are in `artifacts/flow_v7_r38_v2/run*/eval_best_sample/eval_report.json`, with training summaries and histories in the respective parent directories. [Run 6 configuration](../configs/training/flow_v7/exp6_geo_selfcond_relsize_v2_kinds.yaml). The older comparison uses `artifacts/flow-v61-models/stage6b-partition-dit-v2-1500ep`. The workspace includes untracked experiment files. The Git revision alone is insufficient to identify them.

| Identity | Value |
|---|---|
| Data | `data/corpora/r38-flow-v7-20261223/ml-release-12823-v2` |
| Release summary SHA-256 | `4381b27be98e0bd85b15d7271deefabf462e5f25d160cfceb85002350fb2d56e` |
| Selected weights | `artifacts/flow_v7_r38_v2/run6_geo_selfcond_relsize_v2_kinds/best_sample.pt` |
| Weights SHA-256 | `b8fb170ad148a4f2a2c40bf5cf0296ea092f0367a71406b4dc4999fd640748a0` |
| Validation group fingerprint | `6cb7158a1548eb7e` |
| Private WSL evidence directory | `/home/davidn/.local/share/documentparsing/checkpoints/r38-flow-v7-audit-20261224` |

### Probe index

The private directory contains scripts, numerical results, input digests, replay instructions and a SHA-256 manifest. It excludes original bills, crops, native OCR files, model weights and temporary serialized model objects. Use the existing local data and models to regenerate intermediate observations. Individual subdirectories have detailed methods and restrictions. The SVG in this report is derived purely from coordinates.

| Evidence | Files relative to the audit directory |
|---|---|
| Published checkpoint, seed sweeps, projection and cross-check | `replay.py`, `replay.log`, `check.py`, `check.log` |
| Matched score denominators, severity, perturbations, group bootstrap | `measure.py` and `measure.log` |
| Counterfactual positions, dimensions and edge ordering | `order.py` and `order.log` |
| Training-only adjacent-role counts and application to frozen outputs | `relations.py`, `tie.py` and corresponding logs |
| Realism controls and plot | `auc.py`, `draw.py`, logs and `comp25.svg` |
| Input supply, trace to first reading, support and paired cargo type interventions | `data/` |
| Loss, exposure, sampler, repeated-role matching and walls | `model/` and `ceiling/` |
| Table occupancy, controls, heading evidence, renderer, equipment checks and coordinate interventions | `table/`, especially `paired`, `atoms`, `proj`, `assignment` and `anchor` |
| Independent geometric feasibility, OCR occupancy, constructive witnesses and codec | `tree/` |
| Older partition model, shared source, planner, weighting and verifier counterexamples | `v6/` |

The audit used local PyTorch 2.13.0+cu130 on an RTX 4090, NumPy, SciPy, CPU geometry and OCR evidence already on disk. Repeated aggregate checks for the measured geometry, ordered fit, relationships, tying experiment, grouped AUC and plot gave identical outputs after deterministic sorting of tied example rows. Independent second runs took 4.94, 4.10, 4.49, 5.10, 10.65 and 4.09 seconds respectively including imports and checked data reads, with peak host RSS 774,000 KiB rounded up. The CPU V6.1 model replay took 3m04s and peaked at 954,240 KiB. One GPU probe series reserved up to 370 MiB in PyTorch. The existing 53 freight tests passed in 4.31 seconds. The counterexamples show additional behavior those tests do not cover. No before/after production speed claim applies here.

No source labels were promoted, no shipment data was sent to an external model, no paid inference was used, and no training or production pipeline was changed. The evidence supports a change to the problem formulation and test order. It does not certify a replacement generator.
