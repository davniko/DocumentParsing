# R37 · First generator dataset and an audit of automated supervision

20 December 2026 · [Development plan](r37-synthesis-development-plan-2026-12-19.md) · [Earlier relationship study](r37-relationship-recovery-2026-12-20.md) · [Structural inventory](r37-structural-reconstruction-2026-12-20.md) · [Design and acceptance criteria](r37-structural-supervision-research-2026-12-20.md#8-proposed-build-order-and-release-decisions)

## What is ready

**Follow-up.** The [scope and placement study](r37-scope-transfer-2026-12-20.md) adds a training-only supplement for the 73 expansion pages, a frozen comparison on 82 calibration pages and a first learned placement experiment through actual OCR. The dataset digest below is unchanged. The calibration group is now exposed to relationship development. Keep the reserved group separate.

**We have produced a generator research dataset.** The private build is in `artifacts/r37-generator-data-20261220/dataset`. Use the `train` split for fitting. It contains 547 bills from 422 proxy groups, 841 pages, 95,734 nonblank native regions, 10,892 paired PDF typography observations and positive structural annotations on a subset. The [counts](r37-generator-supervision-20261220/population.json) distinguish the training examples from four other splits. The [verification and reading instructions](#reproduction) include the dataset digest.

The first useful tasks are learning local geometry, studying how printed text becomes OCR regions, and measuring where a known relationship is expressed. **We still lack reliable targets for a full shipment-to-document planner.** Treating every proposed relation as correct would turn systematic extraction errors into synthesis rules. The evidence below measures the frequency and nature of those errors. No new Flow model, full planner or MPCI extractor was trained. The learned checks are small diagnostics.

### Why there was a delay

The [earlier ledger](r37-structural-reconstruction-2026-12-20.md) already recorded real documents, native addresses, physical observations, alternative historical matches and encoder exposure. A candidate match answers “where could this string be?” A generator needs to know which occurrence to place with which other occurrences. A valid container identifier beside a gross total, for instance, does not establish an equipment-level weight. Previous attempts to infer complete records from individual lines, table pools or the next ID boundary made measurable mistakes.

We separated the questions. A line with a measurable font can help calibrate appearance even when its business meaning is unresolved. A reviewed ID and weight can teach a relative position even when the last line of the entry is uncertain. Only a resolved set of members can supervise the entire local grouping. A page missing an answer can be unreviewed, ambiguous, blank, physically absent, lost by OCR, or truncated by the encoder. These states give very different evidence for learning omission.

This is why we use the original documents, including eligible historical real bills, without requiring full R35 relabeling. A declaration's exact text, final normalized MPCI value, party code and regulatory meaning are generally unnecessary for measuring font size or association geometry. They become necessary when a task actually predicts that fact or when the value changes how the form is written. Historical values remain candidate evidence in the ledger. We have made no claim that the source PDFs constitute 1,870 independent samples, that the historical real inventory is exactly 600, or that every staged PDF can safely be used for learning.

## The physical dataset

[Builder](../scripts/build_r37_generator_data.py) · [data contract and reader](../scripts/r37_generator_data.py) · [source remeasurement](../scripts/r37_generator_demand.py) · [previous reviews](../scripts/r37_generator_reviews.py) · [additional reviews](../scripts/r37_generator_expansion.py)

| Partition | Proxy groups | Documents | Selected pages | Documents linked to historical real rows | Use |
|---|---:|---:|---:|---:|---|
| Train | 422 | 547 | 841 | 140 | Fit measurements and task-specific positive relations |
| Calibration | 48 | 57 | 82 | 0 | Development checks, now used for the glyph comparison |
| Reserved | 48 | 58 | 95 | 0 | Reserve for a future frozen evaluation |
| Diagnostic | 48 | 49 | 67 | 13 | Whole components containing the 55 previously reviewed pilot pages |
| Regression | 73 | 150 | 289 | 44 | Earlier exposed study material |
| Protected | 34 | 914 | 2,010 | 282 | Excluded, no document payload |
| Repeated | 24 | 95 | 210 | 11 | Excluded, no document payload |

Source counts total 1,870 documents, 3,594 selected pages and 490 links to distinct staged documents with historical real-row exposure. The remaining historical records cannot simply be counted as additional independent inputs. The 861 published documents contain 1,374 pages, 154,753 native positions, 153,941 nonblank positions and 17,272 paired glyph anchors. The reserved files were built and checked for integrity. No reported fit, prompt selection or scoring used reserved outcomes.

**Protection.** The [source graph](../scripts/r37_structure_groups.py) links exact and approximate page and equipment evidence to known controls. A whole component connected to a protected control is ineligible. This conservative policy removed 914 sources across 34 components. It does not imply 914 exact duplicates. Common interior pages pose a different problem. We exclude any remaining bill with a quarantined page so that deletion cannot manufacture a false ending, even if the rest of that component remains eligible. Repeated-only groups can therefore overlap other group counts. Prior study components provide regression fixtures. The 54 previously reviewed development groups stay in training and the 48 previously evaluated groups stay together in the diagnostic partition.

For each remaining eligible component without an observed historical R34 role, rank the SHA-256 digest of `r37-generator-v1|` followed by its group key. Reserve the first 48 groups, use the next 48 for calibration, and allocate the rest to training. This matches the diagnostic group budget and makes no selection on measured accuracy. The designation of a fresh group is only as good as the existing graph. Approximate family independence, unrecorded structural seeds and generalization to UAE imports remain open. No attempt was made to relax the protection just to get a larger document count.

**Checks on exposure.** A synthetic graph reproduced a historical parent outside the Flow inventory connected to a retained member with zero direct R34 rows. The graph contains retained sources, protected controls and additional historical sources. Every unprotected edge crossing that boundary identifies historical exposure. The new group screen propagates it in either direction. A direct scan of this ledger found zero unprotected components with such a crossing. Correcting the screen changed no current assignments. Re-sealing inconsistent metadata also exposed that private inventory digests, known historical exposure, group-wide agreement, protected membership, explicit empty splits and page counts have to be checked independently of file presence. The new reader and tests exercise those cases. A recipe hash alone cannot make a false statement true.

### What one example actually contains

* A document is an ordered list of **observed** pages, each with raster width and height, native region order, normalized boxes and detected rules. `[left, top, right, bottom]` divides x by frame width and y by height. Retain the frame when comparing distances or computing line pitch. These are selected page sequences, with no supplied true end-of-bill flag.
* Each native position retains its blank flag and the exact encoder-completeness flag for nonblank text. `visible` means the full native region survived the recorded encoder budget. It does not prove that the underlying printed fact was recognized. Never drop positions and then reuse the old indices.
* Demand includes observed character, uppercase, digit and letter counts, nonspace runs and reference advances in em for three font faces. Measurements re-open the archived Paddle receipt and bind source document, native order, line digest, raster, index and character counts. Repeated words share work only inside a single page. Coverage is per face. Unknown glyphs stay missing. Do not infer the original font or available space from these reference widths.
* A matched embedded span supplies a glyph envelope, ink envelope, baseline, PDF em, width in em, font weight when known, and match overlap. Match overlap uses the OCR target and would leak the prediction if supplied as an input. An unmatched line lacks this target. It does not have a zero-sized font. Rules have an axis and a box. A ruling does not by itself establish the cell that owns a string.
* A role is a set of zero-based native indices scoped to its page. Only reviewed tasks appear. Equipment records retain separate ID, primary cargo mass and entire member positions. `id_mask` needs complete visible ID evidence. `weight_link_mask` also requires complete positive weight evidence. `fused` means the positions intersect. Do not count these as separate cells. `membership_mask` requires every member to be visible and **no** uncertainty anywhere in that page's equipment task. A single unresolved fragment could extend the boundary. An ambiguous member need not erase a separately validated positive ID or weight.
* Delivery retains a set of explicit destination release captions and the union of their contact details. `head_mask` asks for positive visible caption evidence. `body_union_mask` also needs complete visible positive body evidence with no delivery uncertainty. The union cannot teach individual caption-to-office links. Empty captions are useful observed regions. The masks do not license a general negative example for a missing party.

Every payload omits text, original source IDs and target JSON. The private join inventory, receipts, and original ledger are kept locally. Layout and count features can still be sensitive. This is no guarantee of anonymization. Always take a fresh shipment's **known** content demand as conditioning during generation. Ground-truth line segmentation, page count, OCR survival, measured geometry of the answer and realized typography can be outcomes or controlled interventions. Using them as if they were available at inference would overstate what the generator has learned.

## Training annotation and its impact

### One new batch on separate training documents

Replay the [original masks and review history](../scripts/r37_generator_reviews.py). The development input has 80 equipment pages and 54 delivery pages after resolving repeated schedule addresses. The diagnostic input has 55 pages for both tasks. For the new [batch](r37-generator-supervision-20261220/reviews/manifest.json), first freeze the split assignments. Remove all 102 previously reviewed components from eligibility. Rank the remaining 368 training groups by SHA-256 of `r37-generator-review-v1|` followed by group key. Take 48, choose the minimum under the same ranking of staged document keys in each group and take **every selected page** of those bills. The result is 73 pages with 9,005 native positions. The draw digest and every review file are pinned. No additional page was sent to the paid endpoint.

Two AI readers per task worked separately on the new native arrays. The second reader could also consult local images. Another AI compared the disagreements with original evidence including the local rasters. The [adjudication notes](r37-generator-supervision-20261220/adjudication.json) record the seven equipment disagreements by ordinal without document content. Delivery arrays agreed on all 73 pages. The [loader](../scripts/r37_generator_expansion.py) verifies the ledger and draw, rejects duplicate keys, requires exactly one answer per ordinal, checks all positions against the actual nonblank native inventory, verifies disjoint memberships and requires agreement on unchanged decisions. Reviewers can share errors and model priors. Agreement is a useful diagnostic with no human certification or measured upper bound on common error.

| Training quantity | Before | Added | After |
|---|---:|---:|---:|
| Equipment pages reviewed | 80 | 73 | 153 |
| Complete observed ID sets | 176 | 67 | 243 |
| Positive primary weight links | 148 | 45 | 193 |
| Links with overlapping ID and weight regions | 9 | 9 | 18 |
| Fully supported membership targets under the mask | 148 | 66 | 214 |
| Delivery pages reviewed | 54 | 73 | 127 |
| Positive caption sets | 22 | 31 | 53 |
| Supported positive contact unions | 20 | 25 | 45 |

The additional 67 entries occupy 35 pages and 373 member positions. Three equipment regions in three pages remain uncertain. There are 32 individual heading regions and 166 body regions. Eleven delivery positions on four pages remain uncertain. There are 31 pages with captions, including five empty captions. Twenty-seven pages have some body evidence, including one with only partial caption evidence. This yields 32 page-level positive sets under the research scorer. Twenty-five clear unions qualify for the stricter training mask. Reporting these counts separately avoids teaching an address without an attributable caption. All 153 reviewed training pages and 55 diagnostic pages remain distinct. All 48 changed payloads belong to the newly selected training bills. Comparing each new training page after removing its roles with the previous build found identical physical measurements and order.

### What more supervision actually changed

The [refit results](r37-generator-supervision-20261220/expansion.json) use the original [equipment](../scripts/r37_links_equipment.py) and [delivery](../scripts/r37_links_delivery.py) estimators. First fit on the previous development labels only. Predict on the new pages before opening the additional labels. Seal the predictions, add the new labels, and fit again. Evaluate both fits on the previously exposed 55-page diagnostic sample. Original predictions, including confidences, matched all 110 saved outputs. The four source-group sets were pairwise disjoint. No expanded learner was graded on the new examples it had just seen.

The original classifiers on the 73 fresh pages recovered 65 of 67 equipment ID sets from 68 proposals, 22 of 45 positive weight links from 31 proposals, and just **12 of 67 complete records** from 68 proposals. They recovered 28 of 31 caption sets from 33 proposals and 18 of 32 complete delivery sets from 33 proposals. These are agreements with AI review. A region crossing the reference uncertainty mask disqualifies an entire proposal, including its narrower scored roles. Extra, missed and uncertain proposals are retained in the attached metrics.

| Same diagnostic panel | Original | Expanded | Expanded with only the former weight rule restored |
|---|---:|---:|---:|
| Routine complete equipment, 39 | 17 | 15 | 19 |
| Challenge complete equipment, 50 | 27 | 26 | 27 |
| Routine positive weight links, 30 | 30 | 23 | 29 |
| Challenge positive weight links, 48 | 36 | 31 | 35 |
| Routine complete delivery, 15 | 9 of 16 proposals | 9 of 14 | Unchanged by equipment control |
| Challenge complete delivery, 8 | 4 of 8 | 4 of 8 | Unchanged by equipment control |

**A concrete failure mechanism.** The new batch includes a genuine split number. On ordinal 46 the ID and the beginning of a decimal mass occupy region 75. Its remaining digits and unit start region 76 on the next line. The correct ID set is `[75]` and the weight set is `[75,76]`. This is both a fused and a split case. The printed entry must remain intact.

The diagnostic [fit and decoding code](../scripts/r37_links_equipment.py) changes a global `_single_weight` flag if **any** matched training occurrence has a multi-region weight. This one observation switched off the single-winner rule across all documents. The expanded fit proposed multiple weight positions on seven routine and six challenge records. In a [controlled replay](r37-generator-supervision-20261220/weight-control.json), hold owner, member and weight forests fixed, change only that flag and verify every ID and member set stays identical. Restoring the previous cap moves 41 to 46 exact complete records and 54 to 64 exact weight links. This isolates an effect of decoding on these 55 pages. There are no split weight targets on these diagnostic pages. Restoring that cap globally would exclude the demonstrated legitimate split during future use. The old classifier remains a frozen experimental control. It has no authority to write the dataset.

The right unit of supervision here is **one mass mention per record with one or more supporting spans**. A candidate must cover a single printed number. Joined fragments must be consistent with lexical continuation, spatial order and the enclosing record. Two complete values aligned to competing headings remain separate candidates. Distinguish number fragments from unit-only fragments, gross from net, tare and totals, and preserve the original evidence coordinates. If a number cannot be attributed, abstain on that role. Evaluate split, fused, partially fused, separate and absent cases in new groups before adopting a decoder. One partially fused example demonstrates the need for this representation. It cannot estimate a general split policy.

## What the generator can learn already

### Printed text to native OCR

The [calibration probe](../scripts/probe_r37_generator_calibration.py) tests paired embedded text only. Recover raster pixels separately on each axis. Subtract the glyph box from the measured Paddle box, divide each difference by glyph **height** and fit a median for each of the four sides on 10,892 matches from 142 training bills. The learned coefficients in left, top, right, bottom order are −0.230769, −0.2, +0.095238 and +0.05. Apply them to glyph boxes on the calibration split, clipping to the frame. Count invalid predictions as zero overlap. There were no clips or invalid predictions.

| [Calibration results](r37-generator-supervision-20261220/calibration.json) | Raw glyph box | Corrected |
|---|---:|---:|
| Mean intersection over union, 758 matches | 0.73794 | 0.87790 |
| Mean absolute edge error, raster pixels | 3.04584 | 1.47237 |
| Equal-weight document mean intersection over union | 0.73260 | 0.87653 |
| Equal-weight document mean absolute edge error, pixels | 3.04995 | 1.43929 |
| First pages, 686 matches, mean overlap | 0.74027 | 0.87895 |
| Later pages, 72 matches, mean overlap | 0.71569 | 0.86789 |

Only 14 of 57 calibration bills had usable anchors, three with later-page support. The [upstream pairing](../src/document_ocr/synthesis/structure/physical.py) selects unique normalized matches with at least four alphanumeric characters, close baselines and existing glyph/OCR overlap of at least 0.5. This enriches the sample for successes. The fit shows a systematic difference between physical text extent and OCR extent. It cannot predict missing rows, mergers, recognition errors, raster-only forms or the direction of downstream F1. Retain the actual render → Paddle → bounded encoder comparison when assessing a generator.

### Within-page placement

The [conditional geometry experiment](r37-generator-supervision-20261220/placement.json) asks whether an equipment table should have a shared local geometry. Use only visible, separately located positive ID–weight pairs. Bound a split ID by its union envelope. Exclude all overlapping roles including the partially fused one. The final training data has 175 distinct pairs on 59 pages. The diagnostic data has 73 on 33 pages. Fifteen diagnostic weight boxes do not even contain the ID center's y coordinate, and seven lie wholly below the ID. A fixed horizontal displacement with unchanged y hits 32 of 73 weight boxes. A single median displacement in x and y hits 28.

Now consider only pages with at least two such pairs. Order by ID center from top to bottom then left to right. Provide the offset from the first ID center to its **correctly specified** weight center on that page. Predict the remaining centers from their ID positions. There are 116 later targets on 34 training pages and 40 later targets on 20 diagnostic pages. Use a half-open hit test in normalized coordinates.

| Predicting exactly the same 40 later positions | Hits inside the correct weight box |
|---|---:|
| Fixed training median x and same y | 20 |
| Fixed training median x and y | 17 |
| First pair x, same y | 30 |
| First pair x and y | 40 |
| Separate least squares per axis learning displacement from first pair | 40 |
| Expected hits assigning each page another diagnostic page's first pair uniformly | 11.58 |

The global median's mean absolute x/y errors are 5.642% of page width and 0.436% of page height. Transferring both local offsets gives 0.093% and 0.051%. Distance improves on all 40 targets and all 20 pages. The result is conditional on a correct first pair, known anchors, known role presence and a repeated convention. Thirty-eight of the 40 targets occur on first pages. Thirteen pages with one separate pair and all five fused diagnostic weights are outside this comparison. The first pair was supplied by the reference. This is an upper-bound style experiment for positioning a repeated column, with no automatic discovery of the table or decoding of its values.

**Removing the supplied answer.** The [prediction-only control](../scripts/probe_r37_generator_offsets.py) uses frozen classifier proposals on all 55 pages. For each separate predicted pair, translate its center displacement to a different predicted ID. Require unique containment in a nonblank native region, withholding collisions, other IDs and reuse of the source weight. Transfer only once. Two other predicted pairs can corroborate an offset if each also projects back to the other's weight. Exclude the target from its own supporting pair.

[Measured results](r37-generator-supervision-20261220/offsets.json) show why this is useful for proposing layouts and risky for labeling. Mutual alignment alone admits four wrong links among 51. A transfer from two corroborating sources yields 33 correct of 34 proposals. Permitting replacement of existing answers loses a correct link. Keeping the original links and filling gaps only raises 66 correct of 72 emitted to 70 of 76 against 78 targets. All four recoveries come from just two challenge groups. Three lie outside the originally selected membership. This is a link-only probe. It does not repair record boundaries. Restricting acceptance to existing assignments independently corroborated in this way gives 29/29 across only seven groups. Related rows can repeat the same wrong interpretation.

The design implication is to learn a **shared arrangement for a group** and a residual per member. Predict the group, roles and heading relationships first or jointly with the geometry. Condition on text demand and column type. Share alignment and pitch within that group while allowing a new group, wrap or interruption to change them. Score the first row separately, then later rows, singletons, fused cases and competing totals. A fixed median displacement, a fixed list of layouts, and copying a particular first row are diagnostic controls only.

## DeepSeek pilot and reasoning budget

### What was tested

Local Gemma 4 was available on the workstation, accepted the native arrays without disclosing any shipment to a remote service and established a repeatable comparison. It had no special status as a preferred teacher. Its [initial run](r37-relationship-recovery-2026-12-20.md#6-local-inference) matched 44 of 89 complete equipment records and 17 of 23 delivery sets. The local and remote prompts and runtimes differ. These trials compare annotation pipelines on a common sample.

The approved remote model was [DeepSeek V4.1 Flash 1214 on OpenRouter](https://openrouter.ai/deepseek/deepseek-v4.1-flash-1214). The public catalog did not supply the suggested 1208 identifier. [DeepSeek's release log](https://api-docs.deepseek.com/updates/) and [thinking mode documentation](https://api-docs.deepseek.com/guides/thinking_mode/) describe the December update and its native effort controls. We requested high reasoning in the routed API and checked returned reasoning-token counts. We did not assume the provider maps a requested level to an identical native implementation, or claim a native max-effort test. [OpenRouter's controls](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens) allow the reasoning to be excluded from saved answers. The budget must leave room for both the computation and the structured answer.

[Current pilot reader](../scripts/probe_r37_flash.py) · [offline scorer](../scripts/audit_r37_flash.py) · [paired changes and error categories](r37-generator-supervision-20261220/paired.json) · [one explicit repair and routing control](r37-generator-supervision-20261220/routing.json)

Run each task separately on the same 55 earlier diagnostic pages. The routine portion is 39 pages from 32 groups. The challenge portion selects 16 pages from 16 other groups using a prior structural criterion involving multiple checksum-valid candidates with positive spacing. This favors readable repeated IDs and is unsuitable for estimating natural prevalence. There are 39 and 50 reviewed equipment records, and 15 and 8 delivery sets respectively. The positive weight denominators are 30 and 48. A delivery set includes all designated captions and attributable body positions on a page. An equipment record needs **exact equality** of ID, weight and entire membership sets. A rejected request produces zero proposals and all its targets stay in the denominator. Whole-page success also requires no extras.

The only private payload sent was the approved 55 pages' original native text and integer pixel boxes with their native indices. No added training page, source PDF, page image, prior prediction, adjudication or target JSON was sent. The [JSON schema](https://openrouter.ai/docs/guides/features/structured-outputs) constrains field structure. Local validation additionally rejects repeated JSON fields, repeated or blank addresses, out-of-range positions, overlapping owners, weight evidence outside the record and assigned uncertainty. Neither a schema nor a valid region address establishes truth.

### Exact first responses

Each cell gives **exact / emitted** against the fixed eligible count at the top. An empty answer is never counted as a positive match. The scope experiment includes the protocol failure before its separate repair.

| Experiment | Routine equipment, 39 | Challenge equipment, 50 | Routine delivery, 15 | Challenge delivery, 8 | Complete records and sets |
|---|---:|---:|---:|---:|---|
| [No reasoning, 4,096](r37-generator-supervision-20261220/base.json) | 16/35 | 35/42 | 13/17 | 7/8 | 51/89 and 20/23 |
| [High, 4,096](r37-generator-supervision-20261220/short.json) | 10/20 | 36/38 | 13/17 | 8/8 | 46/89 and 21/23 |
| [High, 65,536](r37-generator-supervision-20261220/big.json) | 18/36 | 41/47 | 13/15 | 8/8 | 59/89 and 21/23 |
| [High, 65,536 with explicit printed scope](r37-generator-supervision-20261220/scope.json) | 26/42 | 47/48 | 14/16 | 7/7 | 73/89 and 21/23 |
| [Scope plus one manual protocol retry](r37-generator-supervision-20261220/routing.json) | 26/42 | 49/50 | 14/16 | 7/7 | 75/89 and 21/23 |

* Without reasoning, four equipment responses failed assignment validation. With high reasoning and 4,096 tokens, 18 equipment responses and one delivery response ran out of budget. Thirty-one eligible records were on those equipment pages. Rerunning the **entire** panel with 16 times the allowance recovered valid outputs on 14 of those 18 tasks and the one contact task. It recovered 13 exact equipment records, lost none relative to this shorter high run, and four equipment tasks still exhausted all 65,536 tokens. Relative to the non-reasoning run the larger high run gained 16 exact records and lost eight. More computation helped, with a clear limit.
* With the original wording, the high run recovered **0 of 19** sole-record entries and **59 of 70** records on multi-record pages. It missed two sole IDs through truncation. For each of the other 17, the predicted member set strictly contained the reviewed one. Seven also had a different weight set. Without reasoning there had been two exact sole records and 17 overextended records. Direct inspection of the saved address sets confirmed this pattern before the prompt change.
* The scope prompt asks for a **printed occurrence** with independent physical boundaries. It contrasts an isolated number and seal near general cargo prose with a row containing its own commodity and weight cells, explains where an embedded schedule starts and stops, and asks the reader to mark unresolved evidence. The examples describe synthetic situations without actual page addresses. It also clarifies explicit delivery designation. No template names or document-specific position rules enter the prompt. The high request now omits temperature, which DeepSeek documents as ineffective in its native thinking mode. We changed both wording and sampling request, and the degree of equivalence at the routed provider is unknown. This is a pipeline comparison after inspecting the failures, with no causal attribution to one word or parameter.
* The scope run yielded 109 valid task answers. All four earlier 65,536-token failures now had valid outputs with four exact records among five reviewed targets. A different equipment task on ordinal 50 consumed 987 completion tokens, all accounted as reasoning, and produced no valid structured answer. Retain the failure in the original comparison. One explicit retry with identical v4 payload and settings produced two correct records. No valid answer was replaced. With this protocol repair, complete equipment recall is **75/89** and precision **75/92**. There are 27 fully matching positive pages out of 42, of which 26 have no outstanding reference uncertainty. Positive weight links score 77/82 emitted against 78 targets. The corrected delivery result remains 21/23 emitted against 23 targets. The recovered records are still quarantined as model proposals.
* With that repair, multiple-record pages reach **69/70**, sole-record pages **6/19**. Of the 13 remaining sole-record misses, 12 add members, four of those also change the weight, and one omits members. The reader also emits two proposals on reviewed empty pages. The earlier high and scope first passes share six identical wrong equipment proposals. Their exact delivery counts are identical but two cases improved and two regressed. Neither repeated reasoning nor a vote among prompts from the same model supplies independent truth.

### How to use the result

**Proposed review priority, tested without using the true count at prediction time.** On the repaired run, keep a page in the repeated-entry queue only when the remote reader finds at least two records, the original independently fitted classifier predicts the identical unordered ID sets, and the reader reports no equipment uncertainty. No knowledge of the reference count, members or weights enters this gate. Return the remote candidate records as review proposals on selected pages. No empty page is certified.

| Panel | Selected pages | Complete records exact / emitted | Positive weight links exact / emitted | Eligible complete records across all pages |
|---|---:|---:|---:|---:|
| Routine | 6 | 16/16 | 13/13 | 39 |
| Challenge | 16 | 49/50 | 48/48 | 50 |
| Total | 22 | 65/66 | 61/61 | 89 |

Thirty-two pages had fewer than two remote candidates and one had divergent ID sets. These 33 require a separate route. In the proposed queue 21 positive pages match exactly, 20 are also free of outstanding reference ambiguity. There is one known wrong record. This control uses the already measured sample and is dominated by the purposive multiple-record panel. The gate cannot establish the reliability of automatic acceptance. Inspect the remaining positives individually, preserve separate weights and members, and sample supposed successes as well as disagreements in a fresh audit.

An important caution about model agreement emerged here. With the original non-reasoning prompt, whole-record agreement with the classifier supplied 37/37 correct equipment proposals and 12/12 delivery proposals. With high reasoning and 65,536 tokens these became 39/39 and 12/12. With the revised prompt **before the retry**, complete equipment agreement fell to 41/43 even though the reader alone improved substantially. Both mistaken joint emissions occurred on the routine panel. Narrow positive equipment link agreement on that run scored 63/64. A teacher that makes fewer mistakes overall can share more mistakes with a particular verifier. Re-evaluate the **combination** every time a component changes.

### Privacy and cost accounting

The user approved this panel only, raised the total test ceiling from USD 2 to USD 5, and confirmed that [workspace input/output logging and the separate data discount](https://learn.openrouter.ai/courses/what-is-openrouter/manage-your-data) were disabled for this key. The regional URL declined the plan before any real page was submitted. All real requests used the global OpenRouter API, the exact model and `doubleword/fp8/us` endpoint, provider-only routing, no fallback, `zdr: true`, `data_collection: deny`, no redirects, no environment proxy and parameter enforcement. Before each POST the reader checked the [ZDR endpoint registry](https://openrouter.ai/api/v1/endpoints/zdr) for the named endpoint including `safety_retention: false`, status, supported features, context and pricing. Responses had to name the expected provider and model with valid non-BYOK usage. These checks implement the published [ZDR policy](https://openrouter.ai/docs/guides/features/zdr). They do not independently audit infrastructure, rule out transient processing or override mandatory legal obligations. The workspace opt-outs were user-confirmed. No API key, input text, model reasoning or raw service response is in this report or in the pilot receipts.

| Logged responses | Requests | Input tokens | Completion tokens | Of which reasoning | USD |
|---|---:|---:|---:|---:|---:|
| Non-reasoning | 110 | 339,076 | 4,467 | Not reported | 0.0227815792 |
| Short high | 110 | 341,716 | 171,538 | 168,721 | 0.0767374128 |
| Full high | 110 | 341,716 | 472,274 | 468,501 | 0.1708480688 |
| Full high with revised scope | 110 | 354,036 | 304,001 | 300,082 | 0.1188213808 |
| Separate retry | 1 | 3,430 | 2,083 | 2,032 | 0.0008649960 |
| Two successful fictitious checks | 2 | — | — | — | 0.0003134200 |

**Confirmed charges total USD 0.3903668576. A conservative total including unobserved charges is under USD 1.34.** A process running the fourth comparison exited with status 143 after saving 30 validated responses. The cause of termination is unconfirmed. There was no terminal provider error saved. It had launched at most ten more requests in that batch. We preserved and verified the 30 files, resumed from the first missing task with the same reader and saved completions as they arrived. The 110 scored requests each correspond to a distinct ordinal and task. The cost in the fourth manifest includes the 30 saved answers and 80 resumed calls. Up to ten unreceipted attempts may have been billed as well. At the endpoint ceilings of USD 0.07 per million prompt tokens and USD 0.32 per million completion tokens, allowing the entire 1,048,576 context **plus** 65,536 output tokens gives an intentionally high per-request reserve of USD 0.09437184. Thus unobserved spend is at most USD 0.9437184 under the checked terms. The upper bound is USD 1.3340852576. The exact invoice total remains unverified.

The paid reader reserves worst-case costs for the active batch before starting it, checks the remaining budget after each batch, and does not retry POSTs automatically. The CLI ceiling applies to a single invocation. Aggregate headroom was managed across runs, including simultaneous calls, before submitting the next batch. On launching the fourth run, 24 or fewer full-high jobs remained, the first two runs and fictitious probes had used USD 0.099832412 and the full-high run had recorded USD 0.1285825616. Even allowing 24 full reserves and USD 2.45 for that fourth invocation remained inside USD 5. The manual continuation also reserved for all ten possibly lost responses and the remaining full-high work. The budget was a ceiling. No funds or permission were assumed for sending the additional training pages externally.

## Verification and cost of the local work

These are local measurements on this workspace. The builder is a separate offline program. It adds no calls to the serving path, verifier in production, synthesis sampling loop, trainer or extractor. The compact dataset uses one compressed document per file, maintains a bounded queue of two jobs per worker, emits in inventory order and validates each saved file against the sealed run. The reader accepts a single named split and checks the requested digest again when reading individual payloads. Treat the external digest as the trust anchor.

| Measurement | Before | After | Interpretation |
|---|---:|---:|---|
| Width measurement, 3,251 real lines | 1.128 s, 2,881 lines/s | 0.646 s, 5,033 lines/s | Cache repeated advances inside one page. Process peak 143,992 → 144,016 KiB, traced peak 3,498,118 → 3,628,373 bytes |
| Original review replay and materialization | 17.233 s, 178,136 KiB | 17.237 s, 178,720 KiB | Original readers vs. joined review map. Exact replay of all 244 earlier task rows |
| Six-worker 861-document build | 41.57 s, 176,628 KiB | 45.16 s, 180,228 KiB | Added 146 task reviews, 73 extra page checks, historical-parent check and stronger verification |
| Fit both diagnostic classifiers | 678.567 ms | 1,120.104 ms | Five-pass medians, traced peak 14,806,531 → 23,669,443 bytes |
| Predict both tasks on the same 55 pages | 636.986 ms | 668.147 ms | Five-pass medians with original and expanded diagnostic fits, traced peak 1,022,669 → 999,806 bytes |

The cache preserves full-string measurements. The original source probe matched 6,608 whole-region citations. Across the final 153,941 nonblank regions, 571 lack at least one of the three reference advances. They remain explicitly masked. With six workers the expanded build adds 3.59 seconds and 3,600 KiB of reported peak resident memory for a materially larger annotation and verification workload. The diagnostic expanded fit takes 441.537 ms more, and predicting all 55 pages takes 31.161 ms more. These are costs of the measured research variants. We did not adopt the slower expanded classifier as an automatic teacher. Timings are descriptive, without guaranteed machine-wide isolation. Traced Python memory excludes some native allocations. GNU time process maxima for multi-process jobs are not simultaneous total memory.

Additional end-to-end measurements follow. Four workers rebuilt the final dataset in 49.65 seconds at 176,312 KiB. The entire commit digest matched the six-worker run byte for byte. An independent verify took 6.87 seconds at 111,160 KiB. Calibration took 5.56 seconds at 117,336 KiB. The conditional placement calculation took 4.53 seconds at 116,152 KiB. Frozen prediction-only offsets took 18.60 seconds at 272,244 KiB, reproducing the earlier report digest. The expanded fit study including five timing passes and traced passes took 57.703 seconds at 816,956 KiB. The compact independent replay of the classifier fits, intervention, routing decisions and conditional placement took 30.21 seconds at 289,520 KiB.

Remote trial wall times including setup were 121.77 seconds sequentially, 273.83 seconds with six workers and 814.44 seconds with twelve workers for the first three runs. Client maximum RSS was 188,680, 239,168 and 300,120 KiB respectively. The interrupted fourth trial started with twenty workers. The continued portion alone used sixteen workers and took 284.32 seconds at 278,712 KiB. The full time and maximum memory for the abandoned process were unavailable. The separate retry with source verification took 23.67 seconds at 182,244 KiB. Offline scoring of the four frozen runs took 16.42, 15.99, 17.86 and 16.72 seconds respectively at 181,076, 181,668, 181,492 and 181,328 KiB. Concurrency, input sizes, truncation and server conditions differ. Treat these as run costs only.

**Testing.** The R37 suite passed 1,524 tests in 178.14 seconds. Four pre-existing fork deprecation warnings arose in the saved OCR replay test. Ruff formatting, Ruff checks and mypy passed for the 17 new Python source and test files. The [data tests](../tests/test_r37_generator_data.py) exercise alignment, incorrect source inventories, contradictory exposures, corrupted shards, empty splits and positive masks. The [demand](../tests/test_r37_generator_demand.py), [review](../tests/test_r37_generator_reviews.py), [expansion](../tests/test_r37_generator_expansion.py), [calibration](../tests/test_r37_generator_calibration.py) and [offset](../tests/test_r37_generator_offsets.py) controls exercise the observed-data contracts. The [reader](../tests/test_r37_generator_flash.py) and [scorer](../tests/test_r37_generator_flash_audit.py) tests use fictitious inputs and mocked transport. They cover price and usage rejection, identity, routing, concurrency, remaining budget, prompt contents, origin of receipts, answer structure, accounting and comparison against prior scores. Rejected, invalid and truncated results remain auditable.

## Reproduction

Use the repository root and the [pinned analysis environment and prior inputs](r37-relationship-recovery-2026-12-20.md#9-reproduction-and-limits). The ledger digest is `6c0595a521972992c827a0657a562df8344e9d93216e0b9c0fca140184e5c0e3`. The build used Python 3.12.13, zlib 1.3.1, Pillow 12.3.0 and the exact fonts and shaping versions recorded in the ledger and private recipe. The classifier replay used scikit-learn 1.9.1, SciPy 1.18.1, NumPy 2.5.2, joblib 1.6.0, narwhals 2.31.0, threadpoolctl 3.8.0 and cloudpickle 3.1.2. The HTTP client was httpx 0.28.1. Use the existing analysis and development dependencies alongside the source processing dependencies. This workspace used the synthesis virtual environment with the pinned analysis dependencies on the import path and the training environment for the full suite.

The [checksums](r37-generator-supervision-20261220/SHA256SUMS) cover review indices, notes and aggregate reports. The private source inventory, archival joins and reader receipts are under ignored local artifacts. A repository-only checkout can inspect the reviewed position sets and aggregate scores. Replay of a private build or bill requires the corresponding local assets. The paid reader is opt-in. The commands below are **offline**.

```bash
set -eu
umask 077
export PYTHONPATH=.:src:scripts PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
O=artifacts/r37-structure-20261220
K=artifacts/r37-generator-data-20261220
A=docs/r37-generator-supervision-20261220
J=docs/r37-relationship-recovery-20261220
H=543596fe7f69741ea47e940b9ff27421a2ab9c8c1bbbfa8e64e397d662bff1cd
R=$(mktemp -d)
(cd "$A" && sha256sum --check SHA256SUMS)
python -m scripts.build_r37_generator_data verify --out "$K/dataset" --sha256 "$H"
python -m scripts.probe_r37_generator_calibration --root "$K/dataset" --sha256 "$H" --out "$R/calibration.json"
cmp "$A/calibration.json" "$R/calibration.json"
python -m scripts.probe_r37_generator_offsets --root "$O" --folder "$J" --out "$R/offsets.json"
cmp "$A/offsets.json" "$R/offsets.json"
for pair in base:flash short:flash-high big:flash-65k scope:flash-scope
do
    run=${pair%:*}
    folder=${pair#*:}
    pin=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["manifest_sha256"])' "$A/$run.json")
    python -m scripts.audit_r37_flash --root "$O" --folder "$K/$folder" --sha256 "$pin" --out "$R/$run.json"
    cmp "$A/$run.json" "$R/$run.json"
done
```

To reconstruct a new copy from the original ledger, retained source observations and checked reviews, use a fresh destination with the same run name. Compare the digest before using the reconstructed data.

```bash
python -m scripts.build_r37_generator_data build --root "$O" --out "$R/dataset" --workers 6
python -m scripts.build_r37_generator_data verify --out "$R/dataset" --sha256 "$H"
```

The [offline comparison checks](r37-generator-supervision-20261220/offline-comparisons.md) reproduce the auxiliary diagnostics. The original request programs for versions 1 to 3 were saved privately next to their receipts as `flash-run-source.py`, `flash-high-run-source.py` and `flash-65k-run-source.py`. The current reader is version 4. The version-specific audit checks pinned reader hashes, settings, complete task inventory, response hashes, usage, frozen local and tree predictions, the same source draw and independently recorded review arrays. A future endpoint or model release should have a distinct version and a new authorization for any private requests beyond this pilot.

Minimal use of the training observations follows. This counts **links**, including fused cases. It never uses missing labels as negatives.

```python
from pathlib import Path
from scripts.r37_generator_data import Dataset

ds = Dataset(
    Path("artifacts/r37-generator-data-20261220/dataset"),
    "543596fe7f69741ea47e940b9ff27421a2ab9c8c1bbbfa8e64e397d662bff1cd",
)
links = 0
for bill in ds.documents("train"):
    for page in bill["pages"]:
        task = page["roles"].get("equipment")
        if task is None:
            continue
        links += sum(g["weight_link_mask"] for g in task["groups"])
assert links == 193
```

## Decision for the next stage

1. **Use the dataset now for local placement and observation experiments.** Model text demand, page-level conventions, group alignment, local residuals and split/fusion as separate outcomes. Measure independent calibration examples and report the fraction for which the observation can be checked. Retain the immutable geometry, encoder exposure and role masks through the physical renderer and Paddle round trip.
2. **Prioritize single-entry scope in the next annotation work.** The same extractor teacher handles repeated schedules well and often turns a whole shipment into one equipment entry when a rival ID is absent. Label the distinction between record-specific material, summary cells, shared commodity blocks, marks, independent declarations and surrounding contact material. Trace a number to its actual span even when it shares a box with a different role or continues across a line. Include genuine empty fields, repeats, interruptions and plausible rival owners. Keep separate evidence for uncertain boundaries. The training data should teach a physical distinction that remains meaningful across carriers.
3. **Establish selective reliability on fresh groups before expanding any automatic queue.** Freeze the prompt, decoder, abstention rules and error tolerances before review. Include both routine prevalence and specific hard cases. Audit a random sample of agreements, disagreements and presumed negatives with independent visual review. Count failures by source group and owner as well as by link. Separate AI agreement from external correctness. A reliable estimate for rare high-cost errors may require more independent groups than the reserve contains. Retain validated positives even when the full page is unsafe. The paid pilot did not authorize a wider upload.
4. **Keep the full communication planner separate from these local experiments.** It still needs intended groups and cell boundaries, owner-to-mention and heading-to-body edges, competing references, cross-page continuity, pagination demand, observed and omitted alternatives, and stronger coverage beyond equipment and delivery. A complete-document model cannot learn these semantics from the current measurements alone. Compare a modular planner plus conditional Flow with a joint structure/geometry generator on the same realizable demands. Use measured versus generated structures crossed with measured versus generated geometry. This identifies the component responsible for a loss before committing to a large retrain.
5. **Keep the actual objective visible.** Assess conditional coverage of the token, geometry, reading-order and encoder distributions on the resulting OCR. Verify surviving evidence and owner/quantity correctness independently of the generator. Then compare matched extractor training runs with common-schema R34v2, including held-out real data and separate UAE-relevant evidence where available. Neither the box improvement, repeated-row score, local agreement rate nor the pilot dollar cost estimates attainable extractor F1.
