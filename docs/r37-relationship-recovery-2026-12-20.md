# R37 · Recovering logical records and delivery contacts for synthesis

**Follow-up.** The [generator dataset and DeepSeek comparisons](r37-generator-supervision-2026-12-20.md) extend the training review by 73 pages, isolate the effect of a multi-region mass on the classifier, and repeat the 55-page comparison with more reasoning and explicit physical boundaries. The results below describe the original frozen controls.

20 December 2026 · [Development plan](r37-synthesis-development-plan-2026-12-19.md) · [A–D criteria](r37-structural-supervision-research-2026-12-20.md#8-proposed-build-order-and-release-decisions) · [Prior inventory and review](r37-structural-reconstruction-2026-12-20.md) · [Checksums](r37-relationship-recovery-20261220/SHA256SUMS)

## Decision

**There is enough evidence to develop a better annotation process. Automatic release of inferred structural labels remains unsafe.** We have the source pages. What we need to recover from each one is which pieces express the same fact, who owns them and where their scope stops. An equipment number surviving OCR tells us very little about that last decision.

The strongest result is a controlled comparison on the same 55 pages. Simple learned models found all 89 reviewed equipment ID region sets. They recovered 44 complete records. Two separate AI readers working only from native OCR agreed on 86 records, of which 85 agreed exactly with the raster-assisted reference. A stricter rule sending whole pages with any disagreement or reader uncertainty for review would send eight equipment pages and two contact pages. We found a real shared mistake even between the two stronger readers. See [the review comparison](#5-what-two-ocr-readers-can-recover) and [the separate local inference test](#6-local-inference).

This is a Step B experiment and a first Step C risk measurement. The numbers pool two deliberately different samples for bookkeeping only. They are **not** performance estimates for the full archive or live UAE imports. Each review used AI. Shared errors and the absence of independent expert calibration still matter. The original source documents, shipping labels, synthetic pipeline, production OCR, tokenizer, Flow weights, SFT and RL paths remain unchanged. I fitted small diagnostic classifiers. I did not fit a generator or fine-tune the extractor.

## 1. What changed and where to look

| Component | Responsibility and evidence |
|---|---|
| [Observation and sampling](../scripts/r37_links_data.py) | Verify the previous ledger and table stream, recover the original reviews, select fresh groups, check page inventories and native addresses. |
| [Equipment links](../scripts/r37_links_equipment.py) and [delivery contacts](../scripts/r37_links_delivery.py) | Fit associations from the prior review. Each outputs local region indices and a score. These are diagnostic models with deliberately visible limitations. |
| [Controls](../scripts/r37_links_controls.py) | Use the same input pages for the line, next-anchor, existing delivery, table-pool and changed-serial comparisons. |
| [Predict and evaluate](../scripts/probe_r37_links.py) | Keep the two commands separate. Seal [proposals](r37-relationship-recovery-20261220/predictions.json) before scoring against the [new visual review](r37-relationship-recovery-20261220/reviews/references.json). |
| [Scorer](../scripts/r37_links_metrics.py) and [measurements](r37-relationship-recovery-20261220/metrics.json) | Measure typed links, positive and negative pages, exposure groups, proposals, omissions, uncertainty, abstentions, extras, cutoffs and role projections. |
| [Boundary audit](../scripts/audit_r37_link_boundaries.py) and [counts](r37-relationship-recovery-20261220/boundaries.json) | Attribute extras to rival records or other material. Supply true headings and check whether correct contacts are even reachable. |
| [Reader comparison](../scripts/probe_r37_consensus.py), [input pins](r37-relationship-recovery-20261220/readers.json) and [results](r37-relationship-recovery-20261220/consensus.json) | Compare separate native-only readers to the image-assisted reference. Measure agreement per relation, per narrower role and per entire page. |
| [Offline reader](../scripts/probe_r37_local_reader.py) and [audit](../scripts/audit_r37_local_reader.py) | Run a fixed local instruction model from the same native regions. Evaluate alone and in agreement with the classifiers. Count invalid responses. |
| [Dependencies](../pyproject.toml) and [lock](../uv.lock) | Add scikit-learn 1.9.1 to the optional analysis group. New resolved packages are scikit-learn, joblib, narwhals and threadpoolctl. No serving dependency was added. |

Two design precedents are relevant. [Hwang et al.](https://arxiv.org/abs/2005.00642) represent document extraction as relationships among text units. [Geifman and El-Yaniv](https://proceedings.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html) study error versus coverage when a classifier may abstain. These motivate the questions. We use tree classifiers, explicit candidate masks and descriptive counts. We neither reproduce those systems nor claim their guarantees.

## 2. Source selection and review contract

I reverified the 1,870-document, 3,594-page ledger with 392,519 OCR regions. The [group filters](r37-structural-reconstruction-2026-12-20.md#2-source-integrity-and-selection) remove protected components, prior panel exposure and repeated-page risks. Relatedness uses evidence such as repeated equipment and face similarity. A template can link distinct shipments and one shipment can escape the match. These are conservative proxy groups, with incomplete knowledge of historical exposure. This comparison does not imply independence from every previous R34 process.

**Development.** The previous 32 routine groups and 24 schedule groups overlap in two groups. Take the 54 routine pages and the 28 schedule pages once each, preferring the full-bill review on the two repeated pages. Equipment uses 80 pages from 58 documents in 54 groups and 176 records. Delivery uses the 54 routine pages from 33 documents in 32 groups and 22 positive pages. Five-fold GroupKFold never splits a group. Feature development used these pages. Its out-of-fold figures are development checks. Fresh models fitted to the entire development panel then produced the test proposals. No test annotation is an input to fitting.

**New routine sample.** Remove all 54 exposed groups from the 566-group pool. Rank the other 512 groups by SHA-256 of `r37-links-1|routine|` followed by group key. Use the first 32 and every eligible document and page from those groups. This produced 32 documents and 39 pages. Under random ordering the design weight for totals is 512/32 = 16. Counts below are unexpanded. Do not treat rows within a bill as independent trials.

**New challenge sample.** Among remaining groups 29 contain a page with [positive median pitch](../scripts/r37_structure_proposals_tables.py) between at least two unique, checksum-valid single-region identifiers. Rank by the same construction using `challenge` and take 16 groups. Within each take one qualifying page ranked by `page` and its raster digest. This sample favors visible IDs and excludes prior schedule-tagged groups. It probes grouping with multiple rivals. It cannot certify malformed, missing, split or previously tagged schedule cases. There are 464 groups outside these two studies, before any future eligibility and leakage checks. Preserve fresh material for subsequent tests.

**Addresses and blinding.** Page ordinals 0–38 and 39–54 represent the routine and challenge samples. Each page keeps the native index, pixel box and text, including unused regions. There were 6,151 regions, 6,138 nonblank. The visual pass used the raster and native evidence. Separate AI readers A and B per task received these inputs without classifier output. Another AI adjudicated disagreements and marked unresolved evidence. A subsequent pair per task received only the native array, without the raster, reference or proposals. They could use their own inspection scripts. This was an exploratory follow-up after the classifier result. These were separate sessions with possible common model priors. Digests bind the saved arrays and draws. They cannot prove reader independence, expertise, chronology or identical future reasoning. The native pass saw OCR text and boxes. It did not receive serialized encoder tokens or hidden states.

| Task | Exact decision | Exclusions and ambiguity |
|---|---|---|
| Equipment | Per physical occurrence, the ID region set, primary cargo weight region set and **entire** member set must all match. Include aligned details, seal and attributable continuation. A repeated printed occurrence can create another group. | Gross before net. Exclude tare, shared totals, unrelated clauses and unit-only regions from the weight field. A fused region can carry both ID and weight. Require disjoint ownership for these local records. Unsupported sharing or partial OCR evidence stays uncertain. |
| Delivery | Per page, the complete set of explicit destination delivery or release captions and full associated company/contact body. Include empty captions and allow a combined heading and body region in both roles. | Generic agency, origin office, signature and unrelated desks do not establish designation. Multiple caption/body sets are compared as page unions. Individual caption-to-contact edges within such a union are **unmeasured**. |

Only indices of nonblank native regions can be assigned. Wrong page count, repeated page, duplicate region within a role, overlapping equipment groups, a missing anchor or weight outside its record, or assigned uncertainty fail validation. A valid coordinate does not establish semantic truth. ID and weight roles here are **addresses**. This experiment supplies no guarantee about the exact substring, punctuation, unit, conversion, checksum policy, economic interpretation or MPCI mapping. Suppressing all uncertain regions would also be unsafe for teaching absence.

Visual delivery reviews matched across all 55 pages including uncertainty. There are 25 heading regions on 23 pages, 116 body regions on 22 pages, two combined positions and ten uncertain regions on two pages. Equipment reviews agreed on 46 pages including uncertainty. Adjudication produced 89 groups on 42 pages with 78 supported primary weights, 521 member positions and ten uncertain regions on three pages. In one scan (ordinal 37), six printed identifier rows became four complete observed IDs, one suffix and one wholly missing row. Across both samples the visible review found 91 occurrences. Only the 89 supported occurrences enter the native record denominator. The missing rows remain losses on the image-to-OCR path. No assigned equipment or delivery position was lost to the measured encoder budget. Delivery uses 139 distinct positions after combining its two roles. That visibility result applies to this sample and these targets only.

## 3. What the local classifiers can do

**Equipment.** The classifier proposes candidate anchors from OCR shapes, including certain substitutions and adjacent split pieces. Competing spans sharing a region are excluded. Three deterministic ExtraTrees classifiers learn anchor selection, membership for each anchor and region, and primary weight conditional on membership. Inputs include text classes, geometry in local height units, physical line features, neighboring anchors, recurring patterns, relative pitch and cues for mass, volume, packages, boundaries and equipment. No literal ID, PDF identity, reference crop, target JSON or carrier-specific template is a learned input. The shipping vocabulary and candidate grammar remain hand-specified domain priors.

The models use scikit-learn defaults of 100 trees, a two-example minimum leaf, seed zero, one CPU worker, with balancing for the many negative membership pairs. Anchors are selected above half the tree support and retain their own regions. Other positions need a unique winning owner above half. Roles are selected within the surviving membership. Training with only single-region weight observations limits selection to one highest supported weight, with ties withheld. Confidence takes the weakest support across included decisions and exclusions. These are exploratory design choices and empirical cutoffs. They have no release authority.

**Delivery.** Two 64-tree classifiers use anonymized lexical classes for captions and relative layout and contact cues for membership. The model rotates a tall caption's local coordinate frame, searches below it within one local height of the left margin, considers adjacent contact fragments and stops at competing headings or prose. Inline text needs a delimiter and body cues. This finite search is a strong constraint. A margin of one can reflect a unanimous decision on a limited candidate list. No scorer can add a missing candidate.

**Controls.** One baseline takes the physical line of an observed anchor. Another extends to just before the next anchor line or page end. Both require one anchor on the starting line and select a weight only with a unique explicit mass cue. The delivery baseline runs the existing reader on the same isolated page. These are deployable decisions under the same evidence conditions. The previous all-crop table and physical-line pool is a different comparison, an optimistic availability ceiling with a perfect selector. The new learner can form sets outside that pool.

### Results by panel

The first pair in each cell below means exact decisions / emitted decisions. The eligible column is the recall denominator. The positive page count requires every reviewed group and no extras. It can include a page with unresolved evidence elsewhere. The scorer separately counts resolved pages. All records from all pages, including zero proposals, participate.

| Panel and decision | Eligible | Line or old reader | Through next ID | Learned | Exact positive pages with learner |
|---|---:|---:|---:|---:|---:|
| Routine equipment | 39 | 10/39 | 6/39 | 17/39 | 6/26 |
| Challenge equipment | 50 | 13/50 | 14/50 | 27/50 | 7/16, six fully resolved |
| Routine delivery | 15 | 6/11 | — | 9/16 | 9/15 |
| Challenge delivery | 8 | 3/7 | — | 4/8 | 4/8 |

Development cross-validation recovered 96 of 176 equipment records with 177 proposals and 19 of 22 positive delivery pages with 22 proposals. Scoring the held-out model separately against the two initial visual reviewers changes equipment matches to 18/39 versus 17/40 routine and 26/50 versus 27/50 challenge. Neither reference choice accounts for the large residual deficit. The delivery scores are identical under both readings.

| Equipment grouping ceiling | Routine | Challenge |
|---|---:|---:|
| Earlier distinct candidate sets summed over pages | 2,956 | 1,294 |
| Exact reviewed membership somewhere in that pool | 17/39 | 25/50 |
| Exact membership selected by the learned model | 17/39 | 32/50 |
| Correct selected memberships absent from the pool | 5 | 11 |
| Correct pool memberships missed by the model | 5 | 4 |
| Best possible membership from combining both | 22/39 | 36/50 |

Adding proposals helps. Even a perfect selector over this combination still lacks 17 routine and 14 challenge memberships. Of the 16 newly recovered sets, 15 also have exact typed roles. Increasing the number of near-duplicate crops alone does not give a learned generator a correct partition.

### Confidence, ambiguity and invariance

Each cutoff is inclusive. Numerators are exact emissions and denominators are retained emissions. The [full curves](r37-relationship-recovery-20261220/metrics.json) include 0.95 and 1, group counts, masks, rejected proposals, never-proposed positives, conditional risk and recall over all targets.

| Task | All | At 0.5 | At 0.7 | At 0.8 | At 0.9 | At 1 |
|---|---:|---:|---:|---:|---:|---:|
| Routine equipment | 17/39 | 13/31 | 6/8 | 4/4 | 0/0 | 0/0 |
| Challenge equipment | 27/50 | 26/44 | 12/14 | 5/5 | 0/0 | 0/0 |
| Routine delivery | 9/16 | 7/14 | 7/11 | 7/10 | 7/10 | 3/5 |
| Challenge delivery | 4/8 | 3/7 | 3/6 | 2/3 | 2/3 | 1/2 |

At 0.8 the nine matching equipment emissions come from only four proxy groups. They complete zero routine and one challenge positive page. At 0.9 the equipment model emits nothing. Precision is undefined without emissions. Maximum delivery score still admits three incorrect decisions in seven. No threshold was chosen.

The scorer marks a proposal touching any unresolved position as uncertain even for a narrower projection. It still counts as a nonexact emission. On routine page 14 the proposal also included three known extras. Thus 17/39 exact and 22 nonexact, one touching uncertainty, is clearer than interpreting `wrong` alone. The raw ID sets match on all 39 routine and 50 challenge records. The conservative projected score is 38/39 and 50/50. At the region level ownership is ignored. A pair of swapped weights can be perfect by region and wrong twice by link.

The serial control increments the six-digit serial modulo one million on complete single-region shapes and adjusts the check digit so that its previous residual is preserved. All 27 substitutions on 17 routine pages and 45 on 15 challenge pages left the selected typed sets and delivery sets unchanged. This tests that narrow dependence on literal serial values. Scores, owner-code changes, split spans and robustness to new templates are separate questions.

## 4. Where the decisions fail

The [boundary audit](r37-relationship-recovery-20261220/boundaries.json) pairs every predicted equipment record to the reference by its exact ID region set. All reference anchors are available in this draw. Use the same physical overlap grouping as the learner. Call a record interrupted when a physical line between its first and last member lines contains none of its members. Counts by line pattern and by page multiplicity are different partitions.

| Exact equipment records / eligible | Routine | Challenge |
|---|---:|---:|
| One physical line | 10/16 | 15/18 |
| Several consecutive lines | 7/22 | 12/31 |
| At least one intervening line | 0/1 | 0/1 |
| Only one reviewed record on the page | 3/19 | No cases |
| More than one on the page | 14/20 | 27/50 |

**Record endings deserve particular attention.** Routine exactness is much worse with a sole record than with rivals. The two samples also have different layouts, so the presence of a next ID is not a controlled causal explanation. Among 78 extra routine member assignments, three belong to another record, six touch uncertainty, 13 are other material on the record's physical lines and 56 are other material on different lines. Of 25 missing assignments, three went to another owner and 22 were left out. In challenge pages the corresponding extra counts are 4, 0, 16 and 9, with four reassigned and ten unassigned misses. A system needs both an explicit termination decision and the ability to exclude neighboring columns **on the same line**. The aggregate region-only totals are 186 true positives, 69 extra known positions and 22 missed routine positions, then 303, 25 and 10 on challenge. Reassignments and uncertain positions explain the difference from owned counts.

**Weight scope is separately measurable.** On routine pages all 30 actual primary weights are linked and two unweighted IDs acquire a spurious weight. On challenge pages 36 of 48 present weights are correct. For five misses the weight is already outside the selected member set. In seven more the correct evidence was inside and the role decision still failed. Five challenge records have exactly the right member set but an incorrect weight set. A correct boundary alone cannot resolve those cases. Of the 78 target links, five routine positions are fused ID and weight regions. The challenge set contains 48 distinct-region links.

**Delivery scope has a hard candidate ceiling.** All 16 routine and nine challenge caption positions were in the caption candidate list. The classifier missed one routine caption and added two on clean negative pages. It identified the full caption set on 14/15 and 8/8 positive pages, yet the complete body and heading score is only 9/15 and 4/8. Supply the actual captions to the search, admit every caption itself as a possible inline body and allow perfect selection of every other proposed member. Even then 16 of 75 routine and 13 of 41 challenge body positions remain unavailable. At best the current body search could cover 10/15 and 5/8 positive pages. With the predicted headings, 17 of 19 missed routine positions and all 13 challenge misses are outside the search. There were also six excess challenge body positions. One reviewed page combines an upper designation with continuation in a lower attachment. Another includes a second empty caption. A single aligned column and a hard stop can never express every such arrangement. This is measured in the diagnostic candidate builder. It does not prove that the production extractor uses the same rule.

## 5. What two OCR readers can recover

I tested whether the association problem is recoverable from the native regions without adding new table detections. Two new equipment readers and two new delivery readers each examined all 55 native-only pages. They were given the definitions in Section 2, the array format and the requirement to record uncertainty. They worked separately with no model suggestion and no review answers. Their methods were agent-driven and could use custom inspection. This is diagnostic work, with neither a frozen deployable teacher nor independent human certification.

I scored each alone, their intersection on **whole** records and a strict two-of-three majority adding the corresponding small classifier. Votes compare unordered sets of indices within roles. They never paste an ID from one reader onto a different reader's weight. A second analysis intersects positive roles alone, without requiring the same peripheral membership. It cannot certify any omitted weight or absent party.

| Exact / emitted | Routine equipment, 39 eligible | Challenge equipment, 50 | Routine delivery, 15 | Challenge delivery, 8 |
|---|---:|---:|---:|---:|
| Native reader A | 38/39 | 50/50 | 15/15 | 8/8 |
| Native reader B | 36/39 | 49/50 | 15/15 | 8/8 |
| Both readers agree | 36/37 | 49/49 | 15/15 | 8/8 |
| At least two including the classifier as a voter | 36/38 | 50/50 | 15/15 | 8/8 |

Narrowing the vote to the typed ID and positive weight sets recovered 30/30 and 48/48, including the five fused positions. All 23 positive caption sets matched as well. A physical box containing both roles needs additional span-level evidence before the weight **value** can be trusted. The complete contact arrays, including uncertain positions, matched between all five visual, adjudicated and native-only files after parsing. Shared priors may make these reviews agree too readily. File agreement is reproducible. The magnitude of common error remains unknown.

**Whole-page review simulation.** Send a page to review if either reader marks any uncertainty or if the two complete sets differ. Include empty-on-both in the unattended count. Never let a reference uncertainty become a certified negative. The reference is used only after deciding the route. Below, positives mean fully matching positive pages with no unresolved evidence. No unattended mismatches or unresolved pages were observed under this rule.

| Task | Agreed positive pages | Agreed empty pages | Pages sent to review | Eligible positive records or sets on agreed pages |
|---|---:|---:|---:|---:|
| Equipment routine | 20 | 12 | 7 | 29/39 |
| Equipment challenge | 15 | 0 | 1 | 48/50 |
| Delivery routine | 15 | 22 | 2 | 15/15 |
| Delivery challenge | 8 | 8 | 0 | 8/8 |

The shared error on routine ordinal 33 matters. Both readers assigned the same ID and primary weight, omitted four members of the sole detailed entry and thereby agreed on the wrong record. One had marked two of those positions uncertain. The page rule routed it to review. Two other routine differences occurred at ordinals 17 and 19. The challenge difference at ordinal 54 involved scope around a repeated commodity code. Retain the difference between group agreement, field agreement and fully resolved pages. The eight and two counts are workloads per task AFTER two full readings. They are neither total annotation cost nor a prediction of staff time at scale.

### Sampling uncertainty

The following are differences in **complete positive recall**, in percentage points, paired within the same proxy groups. Parentheses are descriptive 2.5th–97.5th percentile ranges from 20,000 group bootstrap draws within each panel. The classifier comparison uses line or old reader as applicable. The second comparison uses whole-record intersection of the native agent readers. The last uses the unmodified independent local model below. False positives are reported separately above and below. A recall gain with many extra proposals can be harmful.

| Panel | Classifier minus baseline | Two-reader intersection minus classifier | Local model minus classifier |
|---|---:|---:|---:|
| Routine equipment | +17.9 (−2.6 to +36.6) | +48.7 (+33.3 to +67.6) | −10.3 (−30.3 to +9.8) |
| Challenge equipment | +28.0 (+6.8 to +50.0) | +44.0 (+20.4 to +67.3) | +8.0 (−10.0 to +27.1) |
| Routine delivery | +20.0 (−14.3 to +53.3) | +40.0 (+15.4 to +66.7) | +13.3 (−18.2 to +45.5) |
| Challenge delivery | +12.5 (0 to +40.0) | +50.0 (+14.3 to +85.7) | +25.0 (−25.0 to +71.4) |

The two-reader result warrants further work. The small classifier result alone is less conclusive on routine data. With 32 and 16 proxy groups, repeated roles and possible shared annotation errors, these ranges do not establish population accuracy, causal effects on synthesis, or safety guarantees. Resampling cannot expose a systematic mistake that all reviewers share.

## 6. Local inference

### Can we reproduce those reviews with an unattended model?

I found a local Gemma 4 31B instruction GGUF and tested the installed Linux llama.cpp server on the same machine. The server used an owner-only Unix socket in an owner-only scratch directory, offline mode, no web UI, no slot monitoring and no visual projection. The client used the Unix transport, with environment proxies and redirect following disabled. There was no document upload. Only the native region arrays were inputs. The prompt, its example, JSON schema and parser are in [the frozen reader](../scripts/probe_r37_local_reader.py). One fictitious control with six regions recovered the intended ID, weight, membership, caption and body. I used the same role definitions throughout the first real run. It is an exploratory test on a panel already used for error analysis.

The output schema contains only integer address arrays and task keys. There is one page per call, no reference, no copy of model predictions, no history and no retries for semantic errors. The model was asked to mark uncertainty. It used neither uncertainty list in the initial run. Syntactically valid JSON alone would have admitted invalid assignments. Reject malformed, overlapping or out-of-range groups at task level. Keep the affected task on that page in the recall denominator with zero positive emissions. Never count that output as an agreed empty page. The other task is validated independently. Transport errors or a changed model identity abort the run. [Predictions](r37-relationship-recovery-20261220/local.json) and [audit including per-page routes](r37-relationship-recovery-20261220/local-audit.json) are sealed separately.

| Panel | Eligible | Local exact / emitted | Complete positive pages | Local and classifier exact / jointly emitted | Narrow positive role exact / jointly emitted |
|---|---:|---:|---:|---:|---:|
| Routine equipment | 39 | 13/42 | 6/26 | 10/11 | 24/25 weights |
| Challenge equipment | 50 | 31/45 | 10/16 | 22/23 | 35/35 weights |
| Routine delivery | 15 | 11/25 | 11/15 | 7/7 | 14/14 captions |
| Challenge delivery | 8 | 6/15 | 6/8 | 3/3 | 8/8 captions |

Two challenge equipment responses (49 and 52) failed the disjoint membership and anchor-containment check. This withheld five reviewed records. I repeated ordinals 0, 1, 39, 49, 52 and 54 through the same local server. All twelve task-level outcomes and validated answers matched, including the two rejections. Rejected raw text was not retained. These spot checks do not prove determinism on another build or device.

All five fused ID/weight regions failed the local model's weight link. Four had empty weights and one pointed elsewhere. The same model produced 43/44 correct emitted weight links on challenge pages with separate positions. This makes multi-role regions an explicit test requirement.

A classifier and this model agreeing on a whole page would still leave one wrong routine equipment page among four agreed positives. One challenge positive page and one routine empty contact page involve unresolved reference material. The two-machine rule routes 23/39 and 10/16 equipment pages plus 20/39 and 12/16 contact pages to review. This is very different from the agent-assisted workflow in Section 5. It is unsafe to import the latter's reliability into an unattended job.

### Controlled clarification of the delivery task

Inspection of the 17 extra proposed delivery blocks on pages without a confirmed contact revealed a repeated error. Fourteen heading strings contained both PLACE and DELIVERY and another two contained PLACE. The count includes one unresolved page. Among the 25 selected caption positions on known positive pages none used that cue. The model was confusing a routing destination with a party. This is an observed lexical diagnostic on the tested panel. It supplies no justification for a keyword blacklist.

I changed one part of the task description, distinguishing **who handles release** from **where cargo goes** while preserving empty designated contact fields. The [intervention](../scripts/probe_r37_scope_control.py) appends one paragraph before the original unmodified array. Same server process, weights, fields, greedy decoding, page order, validation, classifier predictions and references. All 55 pages are included, including those with no relevant field. This was designed **after** observing the original errors. It evaluates a within-panel response to a prompt change. It is not a new held-out test.

| [Same-panel intervention](r37-relationship-recovery-20261220/intervention.json) | Initial | Clarified |
|---|---:|---:|
| Confirmed caption sets, routine and challenge | 15/15 and 8/8 | 15/15 and 8/8 |
| False positive pages among 22 routine and 8 challenge clear negatives | 9 and 7 | 3 and 2 |
| Exact delivery blocks / emitted, routine | 11/25 | 10/19 |
| Exact delivery blocks / emitted, challenge | 6/15 | 8/10 |
| Complete equipment records / emitted, routine | 13/42 | 17/38 |
| Complete equipment records / emitted, challenge | 31/45 | 33/47 |
| Equipment pages rejected for inconsistent assignment | 2 | 3 |

All eleven cleared negative pages had a PLACE cue in the originally proposed heading. No new clear negative became positive. The two unresolved pages remain separate. The change kept sixteen correct contact sets, gained two and lost one. It reduced a real error without proving a general fix.

The more consequential warning is that 13 pages changed their equipment decisions even though **only** the delivery instruction changed. Compare the full unordered relation sets, treating rejected assignments as having no emissions for this count. There were 41 correct records in both runs, nine gained and three lost. Two previously valid routine assignments were rejected, one previously rejected challenge page became valid and one remained rejected. Do not select whichever answer is convenient after inspecting the reference. Freeze tasks separately, test cross-task sensitivity and always re-audit before substituting a prompt or model. The observed effect includes any execution variability. It does not isolate a particular neural mechanism.

## 7. What to do with this evidence

**A is adequate for these research tasks. B has measurable alternatives. C has a useful candidate review procedure and demonstrated failures. D is still gated.** The following order is my recommendation. I have not set a permissible error rate, exposed fresh source families, relabelled the historical 600 or promoted any inferred attribute for generator training.

1. **Start with verified relationships at the narrowest useful level.** Separate proposed observation, agreement, adjudication, eligible-for-loss and uncertainty per field. For an approved ID–weight observation store page, occurrence, both lists of native indices, character spans for fused regions, unit source and scope, and whether the same number is a subtotal, tare, net or gross declaration. Keep the rest of the membership masked if unresolved. For parties store each individual caption, designated entity, reference, contact components and alternative offices with distinct pointers. Require an explicit negative review before training absence. Never turn unassigned material into negative labels automatically.
2. **Use double reading for a calibration batch and an independent expert check.** The immediate candidate workflow is to review disagreements, uncertainty and malformed outputs, plus a random sample of agreements and empty decisions. Audit complete page sequences, including the unseen and OCR-damaged cases. Include fused positions, dense adjacent columns, repeated and missing IDs, sole/last records, rival offices, empty headings, spans repeated on the next page, shared totals and contacts inside attachments. These samples need independent subject-matter judgments before certifying reliability. Do not equate adding one more similar AI vote with that independence. Preserve original evidence and conflicting assignments. Time reviewer effort directly.
3. **Choose the error budget before the next held-out audit.** Select separately for high-impact ownership, numeric direction and units, optional style observations, and negative labels. Plan the number of fresh proxy groups from those limits. Under ideal independent trials with zero errors, the one-sided 95% upper error limit is `1 − 0.05^(1/n)`. Even 48 independent zero-error cases would still permit about 6.05%. At least 299 would be needed for 1% in that idealized calculation. There are far fewer than 48 known independent agreements for most positive roles here. No such numerical target is assumed approved. Keep untouched groups for a final generator test and avoid drawing all remaining groups for annotation tuning.
4. **Change the representation where the diagnostic model runs out of candidates.** For contacts, propose edges to off-column and merged fragments, through intervening material and to later pages, scoring competing roles including routing destination and issuer. Track caption, owner and body separately. For equipment, let the model stop, skip, resume and leave regions unassigned. Propose neighboring-column exclusions, permit one printed piece to support several *roles*, and distinguish true repeated physical rows from repeated mentions. Test weighted-role selection both with reviewed and proposed membership. Include explicitly unresolved shared membership. The single-record and same-line counts motivate these experiments. They do not dictate hand-coded trailing-line counts or a carrier layout.
5. **Use a fresh comparison to choose the economical annotation path.** A teacher worth scaling must improve exactness, surviving positives, complete-page scope and calibrated review load on routine and stress data under one fixed protocol. Evaluate task-isolated local inference against joint inference and the human-audited double-reading workflow. Compare two crops vs whole-page context, measured cells vs proposed cells and supported physical typography where useful. This experiment did not compare every table engine, re-run OCR, or verify cross-page continuation and entity ownership. The resource cost of a new table model is justified only by additional correct end decisions.
6. **Keep the generator decision separable.** After label release, map verified records into the shared printable representation. First run reviewed plans with measured placement through renderer, Paddle and bounded encoding. Compare measured versus generated geometry under the same plan. Where topology permits a mapping, compare reviewed versus proposed plans with controlled placement. Evaluate completion, scope, density, OCR splitting, model-input population coverage, duplicates, yield and excluded mappings. If measured plans fail under proposed geometry, test redesigned conditional Flow. If roles and repetitions fail before placement, test a planner. Test joint generation when interaction justifies it. The [original controlled matrix](r37-structural-supervision-research-2026-12-20.md#8-proposed-build-order-and-release-decisions) still applies.

The synthesis goal remains donor-free sampling at generation time. Structural learning from authorized real observations is compatible with that goal. The current evidence cannot establish how many extractor F1 points any of these changes would recover. An extraction comparison must control schema, initialization, training tokens and examples, decoding and selection, then report common fields against R34v2, expanded MPCI fields separately, complete-record errors and transfer on independent real data. Egypt-heavy evaluation is useful historical evidence. It cannot certify UAE service quality.

## 8. Verification, cost and side effects

The new work runs offline. It adds measurement costs and **does not replace a fast path** in generation or serving. To measure that cost directly, I loaded all 55 paired pages and the ledger once. I checked the in-memory outputs of each arm against the sealed predictions. I then timed five complete passes per arm on a Core i9-13900K and measured Python allocation peaks in separate `tracemalloc` passes. Fit uses the development reviews. Rows below exclude the common loading step. Peak traced bytes exclude untracked native arrays and include returned objects.

| Workload | Median ms | Range ms | Peak traced bytes |
|---|---:|---:|---:|
| All three established line, block and delivery controls, 55 pages | 63.65 | 62.47–68.78 | 149,036 |
| Two fitted models, 55 pages | 628.70 | 619.93–661.72 | 986,138 |
| Fit both diagnostic models | 734.18 | 703.62–763.86 | 14,743,612 |

The new inference experiment costs 11.43 ms/page versus 1.16 for controls, about 10.27 ms/page extra and 837,102 additional traced bytes per batch. These workloads solve different tasks. This would be a significant regression if used as a transparent production replacement. The benchmark process peaked at 301,744 KiB RSS including the data and imports. I retained the original paths unchanged. There is no earlier full logical-record learner or offline teacher in this study for an equivalent throughput comparison.

| End-to-end command | Wall seconds | Process maximum RSS KiB |
|---|---:|---:|
| Prior verified ledger readback | 13.54 | 178,028 |
| Cross-validation, full fits, controls and sealed predictions | 26.52 | 284,648 |
| Same with second Python hash seed | 26.26 | 284,988 |
| Blind evaluation and pool comparison | 23.05 | 268,528 |
| Native-only reader comparison | 16.97 | 178,076 |
| Boundary attribution | 18.34 | 267,484 |
| Initial local inference including input checks, excluding model startup | 253.79 | 184,108 client |
| Audit of frozen local answers | 16.85 | 179,100 |

The initial local run used 229,569 prompt tokens and 5,182 generated tokens. The largest prompt was 20,018 tokens within a 32,768 context. The first run averaged 4.61 seconds per page with the server already loaded. Client and server are separate processes. The GGUF was 18,767,225,056 bytes. Hardware was a 24 GiB RTX 4090 under WSL. The second launch used a new socket because the first process left a socket file after the fictitious test. I disabled context checkpoints before the source runs to limit host memory. Timing varied with other machine activity. This is measured pilot cost, with no speed or memory claim about staff review.

The clarification run took 256.67 seconds, with a client peak of 183,440 KiB, 232,979 prompt tokens and 5,207 generated tokens. This adds 2.88 seconds and reduces peak client RSS by 668 KiB on this run. These small timing differences do not establish an efficiency effect. The shared server reached a process high-water mark of 18,707,396 KiB, including memory-mapped weights. At roughly four-second sampling, whole-device usage reached 23,300 MiB, from 2,749 MiB in the first sample during loading. This includes other machine usage. It is not a measurement of private peak allocations. The test server was shut down after the two runs.

**Checks.** All 64 targeted tests passed. The larger R37 run passed 1,311 tests in 135.31 seconds with four existing fork deprecation warnings in the saved OCR replay. Counts overlap. Without the optional analysis dependencies, the new tests gave 50 passes and three explicitly skipped classifier-dependent modules. The 18 affected Python files passed Ruff lint, format checks and project mypy. The dependency lock passed `uv lock --check`. There was no change to the installed project environments. The measurements used project interpreters with isolated dependencies on the import path. The pin set is recorded in the proposal recipe.

| Tests | Key regression protections |
|---|---|
| [Study](../tests/test_r37_links_study.py) and [boundary attribution](../tests/test_r37_links_boundaries.py) | Exposure exclusion, de-duplication, bad references, serial residue, baselines, candidate pools, unassigned and rival members, off-column contacts. |
| [Equipment](../tests/test_r37_links_equipment.py) and [delivery](../tests/test_r37_links_delivery.py) | Fictitious shape, split, alignment, rotation, inline, negative and rival cases. |
| [Metrics](../tests/test_r37_links_metrics.py) and [reader votes](../tests/test_r37_links_consensus.py) | Wrong owners, accepted risk, no decisions, tied or missing links, wrong shared omissions, uncertainty, refusal to splice and abstention. |
| [Local protocol](../tests/test_r37_links_local.py) | Private socket permissions, exact input, instruction-like OCR, output structure, duplicate keys, stop conditions, invalid membership, mixed roles, per-task rejections and the isolated prompt difference. |

## 9. Reproduction and limits

Run from the repository root. The [checksums](r37-relationship-recovery-20261220/SHA256SUMS), [reference files](r37-relationship-recovery-20261220/reviews/references.json), [adjudication notes](r37-relationship-recovery-20261220/reviews/adjudication-notes.json), [native reader pins](r37-relationship-recovery-20261220/readers.json) and aggregate files are available without opening any private document. A page ordinal and local index do not identify a source file by themselves. The artifacts still disclose structural patterns. Treat them as project data. The report includes no raw bill text, rasters, customer identities or panel-to-PDF key. The source ledger, original inputs, temporary reviewer copies and any raw server logs belong outside the public measurement set.

The CPU commands require the [previous pinned private build](r37-structural-reconstruction-2026-12-20.md#8-reproduction) and its source files. The relevant analysis packages in this run were Python 3.12.13, NumPy 2.5.2, SciPy 1.18.1, scikit-learn 1.9.1, joblib 1.6.0, narwhals 2.31.0, threadpoolctl 3.8.0 and cloudpickle 3.1.2. The proposal reader enforces the recorded Python, version and implementation pins. Use the project environment with the analysis and dev groups and required source-processing dependencies, with the train group for full-suite coverage. The commands below assume that `python` is that interpreter. Checksum verification alone needs no Python.

```bash
set -eu
umask 077
export PYTHONPATH=.:src:scripts PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
J=docs/r37-relationship-recovery-20261220
O=artifacts/r37-structure-20261220
R=$(mktemp -d)
P=20472cfccc1664c3599ec27f900c6ea2ba4133e3cee19a2b8d0a14209f77f9b5
V=01e75767e9fa46a9890b89bb1d4b5f1a332ce738828ee1278b8b4dfb01bbf269
N=49a204e1a360510f663f012d9a2ad644bcbbdcd7851576f87ebf2b337788a48b
M=c2579ecf5f0eaa18dda06f55f854574c2f34eb74b6448529002f1784c855bf9a
(cd "$J" && sha256sum --check SHA256SUMS)
export PYTHONHASHSEED=0
python -m scripts.probe_r37_links --root "$O" --out "$R/predictions.json" predict
cmp "$J/predictions.json" "$R/predictions.json"
python -m scripts.probe_r37_links --root "$O" --out "$R/metrics.json" evaluate \
  --proposals "$R/predictions.json" --proposals-sha256 "$P" \
  --reviews "$J/reviews" --reviews-sha256 "$V"
python -m scripts.audit_r37_link_boundaries --root "$O" --folder "$J" \
  --out "$R/boundaries.json" --proposals-sha256 "$P" --reviews-sha256 "$V"
python -m scripts.probe_r37_consensus --root "$O" --folder "$J" \
  --out "$R/consensus.json" --readers-sha256 "$N"
python -m scripts.audit_r37_local_reader --root "$O" --folder "$J" \
  --out "$R/local-audit.json" --local-sha256 "$M" --proposals-sha256 "$P" --reviews-sha256 "$V"
for name in metrics boundaries consensus local-audit
do
  cmp "$J/$name.json" "$R/$name.json"
done
```

I replayed the five CPU outputs in a fresh directory. Queries against the private observations reproduced the predictions, main metrics, boundary diagnosis, two-reader comparison and local model audit byte for byte. All 20 checksums passed. I removed the temporary raster and OCR copies, draw key and local server logs after verification. The CPU prediction file was identical under `PYTHONHASHSEED=0` and `773`. The scorer reconstructs page addresses and validates files. It does not regenerate the AI reviews. The local model audit scores the saved baseline without a server. Fresh model inference needs the exact local assets and compatible GPU runtime. The tested Linux executable identified itself as build 8793, commit bc05a6803. Its SHA-256 was `5ace21c20de69f70cb91774440cbc0133258255982e60b9e4da04121efad5fce`. The model was `gemma-4-31B-it-UD-Q4_K_XL.gguf`, SHA-256 `434769f3608f2ea112e57fce44aaa252be6f487cbc794354aa4cdd6b91293fb9`. The client verifies the reported name and build. The operator must verify the model file separately. I checked the actual GGUF and runtime locally. The flags and response grammar came from this build's `--help` and `tools/server/README.md` and the fictitious request.

Run the server in a separate terminal with `BIN` set to its executable directory and `MODEL` to that GGUF path. Keep the newly created socket directory private. Supply the same `S` in the client terminal. Use a fresh directory for each server launch. Stop the foreground server after both tests.

```bash
set -eu
umask 077
S=$(mktemp -d)
echo "$S"
export LD_LIBRARY_PATH="$BIN:/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
sha256sum "$MODEL" "$BIN/llama-server"
"$BIN/llama-server" -m "$MODEL" --host "$S/local.sock" -c 32768 -np 1 \
  --offline --no-webui --no-slots --no-mmproj -fa on -ctk q8_0 -ctv q8_0 \
  --ctx-checkpoints 0 --cache-ram 0 --fit on --fit-target 2048 --reasoning off --jinja
```

Use the CPU command variables above and a scratch folder to keep the archived predictions unchanged. The intervention uses the original baseline pin. A changed baseline is a new experiment. Preserve and investigate it separately.

```bash
python -m scripts.probe_r37_local_reader --root "$O" --out "$R/local.json" \
  --socket "$S/local.sock" --model gemma-4-31B-it-UD-Q4_K_XL.gguf --build b8793-bc05a6803 \
  --model-sha256 434769f3608f2ea112e57fce44aaa252be6f487cbc794354aa4cdd6b91293fb9
cmp "$J/local.json" "$R/local.json"
python -m scripts.probe_r37_scope_control --socket "$S/local.sock" --root "$O" --folder "$J" \
  --out "$R/intervention.json" --local-sha256 "$M" --proposals-sha256 "$P" --reviews-sha256 "$V"
cmp "$J/intervention.json" "$R/intervention.json"
```

The tests ran with a training interpreter plus the pinned analysis dependencies. Test and linter commands for an equivalent environment are below.

```bash
python -m pytest -p no:cacheprovider -q --tb=short tests/test_r37_links*.py
CUDA_VISIBLE_DEVICES='' python -m pytest -p no:cacheprovider -q --tb=short \
  tests/test_r37_*.py tests/test_audit_r37*.py tests/test_review_r37_evidence.py \
  tests/test_replay_r37_baseline.py
files=(scripts/{probe_r37_links,probe_r37_consensus,probe_r37_local_reader,probe_r37_scope_control,audit_r37_local_reader,audit_r37_link_boundaries,r37_links*}.py tests/test_r37_links*.py)
ruff check "${files[@]}"
ruff format --check "${files[@]}"
MYPYPATH=src mypy --follow-imports=silent --explicit-package-bases "${files[@]}"
uv lock --check
```

### Reproducing the paired sampling calculation

This fragment uses only saved decisions. In the routine draw every group corresponds to one document. The sequence below is its anonymous group ordinal by page. Every challenge page has a different group. All 20,000 draws had a nonempty denominator for the reported comparisons. A match here requires exact equality of all roles. The target sets are disjoint from reference uncertainty.

```python
import json
from pathlib import Path
import numpy as np
from scripts.probe_r37_consensus import _vote

root = Path("docs/r37-relationship-recovery-20261220")
def rows(name):
    data = json.loads((root / (name + ".json")).read_text())
    pages = data["pages"] if isinstance(data, dict) else data
    assert sorted(p["i"] for p in pages) == list(range(55))
    return sorted(pages, key=lambda p: p["i"])

routine = [0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 10, 11, 12, 13, 14, 15, 16, 17,
           17, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 27, 28, 28, 28, 29, 30, 31]
model = rows("predictions")
local = rows("local")
for task, name, arm in (("equipment", "eq", "line"), ("delivery", "dl", "old")):
    gold, a, b = [rows("reviews/" + name + s) for s in ("Final", "ReadA", "ReadB")]
    for start, groups in ((0, routine), (39, list(range(16)))):
        n = len(set(groups))
        data = np.zeros((n, 5))
        for i, g in enumerate(groups, start):
            t = _vote(task, gold[i])
            learned = _vote(task, model[i][task])
            baseline = _vote(task, model[i]["baseline"][arm])
            agreement = _vote(task, a[i]) & _vote(task, b[i])
            x = local[i][task]
            offline = _vote(task, x["answer"]) if x["status"] == "valid" else set()
            data[g] += [len(t), len(t & baseline), len(t & learned),
                        len(t & agreement), len(t & offline)]
        rng = np.random.default_rng(20261220)
        counts = data[rng.integers(n, size=(20000, n))].sum(axis=1)
        valid = counts[counts[:, 0] > 0]
        print(task, start, data.sum(axis=0), len(valid))
        for new, old in ((2, 1), (3, 2), (4, 2)):
            d = 100 * (valid[:, new] - valid[:, old]) / valid[:, 0]
            print(new, old, np.quantile(d, [.025, .975]).round(1))
```
