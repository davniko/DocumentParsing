# R38 pre-scale review of visual realism and a current-schema R34v2 comparison

26 December 2026 · [Private comparison gallery](../artifacts/r38-private-visual-review-20261226/index.html) · [Visual guide](r38-realism-and-r34v2-checks-20261226/visual.md) · [Previous Phase 5 audit](r38-flow-v8-phase5-independent-review-2026-12-26.md) · [Reproduction and limits](r38-realism-and-r34v2-checks-20261226/replay.md)

## Decision

**Run the donor comparison before scaling. Keep Phase 5 C as the synthetic control.** The visual and model-input evidence both show real progress over Phase 4. A form's credibility at a glance now exceeds the realism of the extraction decisions it teaches. V8.1 D has some better individual layouts but no consistent downstream advantage over C. I would first measure the effect of replacing 200 slots in C with real-derived templates, alongside preparing the complete five-source comparison below.

A credible small R34v2-style control is possible. Its required inputs are **a bank of about 200 eligible originals, 1,488 training bills, 53 fully supervised real examples in those 1,488 and 1,435 newly supervised synthetic examples**. The bank size limits the source of the documents. It does not specify how frequently the extractor sees real labels. The historical mixture is recoverable. An updated, isolated, fully labeled rendition of it does not yet exist.

This is an audit and experimental design. I examined existing images, data, caches, predictions, source ledgers and code. I replayed sampling, scoring, old rendering and local model probes. No training, paid calls, changes to the generation or training code, or changes to corpus membership or targets were made. The counts below distinguish measured results from proposed trials.

## 1. See what changed

Open `D:\Projects\DocumentParsing\artifacts\r38-private-visual-review-20261226\index.html` locally. It contains original shipment data. Keep it private. Select **Four-way** to see a real bill beside Phase 4, Phase 5 C and V8.1 D. Select **Donors** to follow a real source through historical anonymization, template filling and Flow recombination. Use the OCR views for R34v2's edited inputs. The historical pipeline worked directly on OCR regions. Substitute historical-looking images would be misleading.

I reviewed all 11 shared, saved and accepted cover cases. The gallery includes their later pages. The [case notes](r38-realism-and-r34v2-checks-20261226/visual.md) describe the selection, individual differences and checks against entire datasets. The real comparators are different shipments. The synthetic triplets share scenario seeds. P to C changes what is written as well as how it is placed. C and D share the original enriched facts, though their final supervision can differ. The early gallery contains no single-page synthetic bill. I would especially inspect these cases.

* **00** shows the main success and limitation in one shipment. The earlier bill moves all four equipment records to the attachment. C places two on the face and two later. D divides them one and three. D has six headings but runs content across them. The seven marks are separate down the left in C and slash-joined in two OCR regions in D. C and D end with the same target. The extractor gets very different cues.
* **07 and 14** show the difference between space available on a believable form and the writer's use of that space. In D, narrow blocks and unused headings can dominate. Real documents can also be sparse. A universal occupancy minimum would erase useful examples.
* **15** is a convincing improvement in teaching how allocations continue. Inspect the space between the lines, the continuation header and the footer. The [additional page review](r38-realism-and-r34v2-checks-20261226/riders.md) checks row spacing and repeated clause subjects on the wider population.

### What the extractor learned

| Existing run, selected checkpoint | Val 60 | Ext 89 | Ext JSON parses | Ext schema passes |
|---|---:|---:|---:|---:|
| P, Phase 4 V8.0 | .6960 | .6160 | 64 | 31 |
| **C, Phase 5 V8.0** | **.7822** | **.7167** | **71** | **38** |
| D, Phase 5 V8.1 | .6890 | .6984 | 64 | 27 |
| R37 Option B | .7926 | .8056 | 77 | 41 |
| R37 v2, current references | .8357 | .7688 | 68 | 37 |

These are [previously replayed full R35 scores](r38-flow-v8-phase5-checks-20261226/score.md). C gained 10.07 composite points on Ext over P. The paired document interval was +1.55 to +19.60. On the six real Ext bills with equipment genuinely divided between pages, C recovered 57/59 placement quantities versus P's 19/59. C also got **zero of the four document package quantities** on those bills. The model learned how to recover rows more successfully than how to determine what those rows total. These six cases account for much of the observed cargo improvement. On 46 one-container Ext bills, C and D scored about .633 each and Option B .788. Keep these everyday bills prominent in the next evaluation. [Cargo denominators and counterfactuals](r38-flow-v8-phase5-checks-20261226/cargo.md)

### How far is the input distribution from real?

The first study matches **148 real and 148 candidate bills**, in 300 draws with equal page and container bins. For each real bill, measure whether any candidate is closer than its third-nearest other real reference, separately for several representations of the actual encoder input. The joint text view measures token shape together with position and region role. Positions and dimensions are separate components of geometry. Larger numbers mean more neighborhoods covered at this particular sample size. They are neither F1 nor percentages of documents that pass a realism test.

| Training source | Dimensions | Positions | Geometry | Order | Joint text | Joint text on cover |
|---|---:|---:|---:|---:|---:|---:|
| Historical real | 77.0 | 81.1 | 81.8 | 81.8 | 80.4 | 88.5 |
| R34 native templates | 71.6 | 78.4 | 73.0 | 75.7 | 69.6 | 71.6 |
| R34v2 sampled mixture | 77.7 | 77.0 | 77.0 | 78.4 | 66.9 | 67.6 |
| P | 70.9 | 36.5 | 48.0 | 59.5 | 25.0 | 21.6 |
| **C** | **76.4** | **38.5** | **54.7** | **60.8** | **31.8** | **28.4** |
| D | 73.0 | 37.8 | 54.1 | 60.1 | 29.1 | 25.7 |
| Option B | 62.2 | 54.7 | 60.8 | 62.2 | 43.9 | 36.5 |

The dimensions of C's OCR regions are already close on this measure. **Where the text occurs, what kind of text occupies each area and how the regions connect are much further away.** Against R34's mixture the shortfall for C is 1.3 points on dimensions, 38.5 on positions and 35.1 on joint text. Relative to P, C's joint text improves 6.8 points. Variation across draws and related forms precludes reading small differences as reliable rankings. [Input audit and calibration](r38-realism-and-r34v2-checks-20261226/inputs.md)

I repeated the study from the candidate side. In a separate draw sequence, 77.7% of R34 mixture candidates fell inside at least one real joint-text neighborhood, versus 42.6% P, 42.6% C and 39.2% D. Requiring at least three nearby candidates per real bill left 33.1%, 9.5%, 11.5% and 10.1% of reference bills covered, respectively. C reaches more of the real panel than P, with much of its own population still outside those neighborhoods. Novel, legitimate UAE cases can also fall outside them. Do not reject individual examples on this measure.

### Which layer to investigate

| Layer | Observation | Test with the other factors held fixed |
|---|---|---|
| Form and placement | Typical cover has 1,144 encoder tokens on the matched real panel, 943 in C, 941 in D and 1,278 in the R34 mixture. Upper-right and middle-lower body text have the clearest deficits. C's bottom-quarter letter count is already close to real. | Put the same facts and Clerk on verified donor blank forms and generated forms. Measure occupied bands, column use and competing cues before and after OCR. |
| Disclosure planning and Clerk | In compatible multi-unit cases the package amount precedes the first ID on 490/491 C versus 17/39 real. Of 1,815 substantive C marks, none occur only after the cover, versus 43/179 real. | Hold shipment and form constant. Vary where totals first become available, actual marks on a rider, row versus total competition and interruptions. Verify the resulting **OCR order** against the requested plan. |
| Local writing and pagination | On later pages with 5–9 detected IDs, median row pitch is 5.08% of page height in C, 5.13% D and 2.54% historical real. Duplicated legal topics recur on over half of C and D legal sheets. | Compare compact inline schedules, grids and repeated form continuations. Preserve blank areas. Check clipping, repeated subjects and row associations. |
| Wording and style | Cover five-word recurrence fell from 41.49% P to 9.33% C and 10.25% D, versus 2.49% real under the earlier metric. | Keep that gain. Control the placement and relevance of surrounding text before adding more stock sentences, background noise or stamps. |
| Label projection | Ten accepted bills per C and D have omitted descriptions visible verbatim in OCR. An omitted synthetic fact can be printed by the linguistic path. | Reconcile every emitted segment to a positive fact, an intentionally non-target mention or an explicit omission. Test both unsupported positives and omissions. Apply identical rules to donor and synthetic arms. |
| Decoder | 18 of 89 C outputs and 25 of 89 D outputs failed to parse. The six previously examined brace failures involve nesting. | Keep failed generations in the primary score. A separately matched decoding test can isolate syntax from extraction. |

The observations link to [content and omissions](r38-flow-v8-phase5-checks-20261226/samples.md), [paired layouts](r38-flow-v8-phase5-checks-20261226/pairing.md), [page and input measurements](r38-realism-and-r34v2-checks-20261226/visual.md), [geometry](r38-flow-v8-phase5-checks-20261226/geometry.md) and [decoding](r38-flow-v8-phase5-checks-20261226/decode.md). They localize what to test. No row in this table assigns a causal share of the F1 difference to a component.

## 2. Recovering the actual R34v2 comparison

The winning SFT checkpoint is step 1,500 in `artifacts/kie-training/r34-r64-local-e12-spatial2d-flow-inpaint-ipf12000-v2`. It reached **.947073** on its own Val task. That was epoch six at **72,000 presentations**. C had **8,928** at the same epoch. The first stored R34v2 evaluation was already at 36,000. The task, objective, spatial page encoding, warmup and generation length also changed. An equal number of epochs or a similar name cannot make this a matched baseline.

All 60 Val document and source IDs, page observations and actual cached encoder inputs agree between R34v2 and C. Every target token sequence changed. I rescored archived greedy predictions against the same current reference projected onto shared fields. R34v2 gets **.954253**, C **.823195** and D **.723676**. C minus R34v2 is −13.11 points with paired document interval −19.49 to −8.45. On 48 bills both systems parse, C still trails by 7.64 points. The restricted subset is diagnostic. There is no comparable original greedy Ext run in the archive. The older constrained result is a different experiment.

**Removing new fields at scoring time does not explain away the shortfall.** The old model still had 8.06 times the presentations and an easier output task during training and generation. This does not predict the result of a small updated donor arm. [Identity checks, protocol and score decomposition](r38-realism-and-r34v2-checks-20261226/score.md)

### Match what was sampled

| Branch | Stored R34 rows | Draws to the selected checkpoint | Proposed 1,488 |
|---|---:|---:|---:|
| Native OCR template reflow | 11,052 | 31,038 | **641** |
| Direct real, anonymized | 600 | 2,562 | **53** |
| Fresh Flow geometry with donor content | 2,957 | 17,479 | **361** |
| Inpaint existing geometry | 2,596 | 15,363 | **318** |
| FlowEdit | 940 | 5,558 | **115** |
| **Total** | **18,145** | **72,000** | **1,488** |

The sampler reconstruction matches the saved IPF plan and cumulative non-padding token counts at all four checkpoints. A proportional sample of the stored files would put 906 rows into native templates and only 533 into the three Flow branches. The extractor actually saw **53.33% Flow**, corresponding to 794 slots. Match the latter. The 318 inpaint slots should include approximately 158 pairs of distinct fills of a common geometry plus two singles. Preserve pair identities. These are rounded design targets. A reduced fixed set does not reproduce the turnover of 18,123 distinct rows seen across six historical epochs.

The [mix audit](r38-realism-and-r34v2-checks-20261226/mix.md) includes page, equipment, rare event, group and continuation margins. Direct reflow edited native OCR, measured line lengths and rearranged text. Historical Flow recombined two or three previously generated template records per bill, plus some distractor sheets. All 15,548 ordinary content slots resolve to 4,317 template records from 312 source templates. The whole archive has 18,145 distinct input strings but only 11,615 distinct populated B/L references. This was a real-derived, recombined population. Record effective source, content, form and family counts separately.

### What is available now

* [Source ledger](r38-realism-and-r34v2-checks-20261226/pool.md). Of 600 historical originals, 393 are current whole-bill training candidates. After alignment, historical key and shipment deduplication for this test there are 372 choices. A deterministic 200-source draw spans 200 shipment groups and 394 page occurrences. It contains 54 development and 146 known-form examples. No direct shipment or pixel duplicates with Val or Ext were found. **139 of the 200** share broader form or proximity components with evaluation. An all-development 200 cannot come from this historical subset. The 106 eligible development bills span 105 shipment groups.
* [Archive constraints](r38-realism-and-r34v2-checks-20261226/selection.md). The draw has 3,355 template descendants. It retains only 234 Flow descendants after checking declared donors and added distractors, with five intact inpaint pairs. Even taking all 372 yields only 78 pairs. The issue is the simultaneous requirement for several ancestors and two independent fills. Reusing the archived subset alone cannot reproduce the design.
* [Template probes](r38-realism-and-r34v2-checks-20261226/templates.md). Today's replay of 135 older controls recovered every intermediate target, but only 46 page arrays exactly. Pinning the older wrap calculation restored all 135. Changing the supplied answer alone to an unsupported bill number let 25/32 negative controls through with unchanged OCR. This proves an interface hazard. It does not establish historical contamination. Bind each replacement to all occurrences and validate the final observation.
* [Layout probes](r38-realism-and-r34v2-checks-20261226/flow.md). Both old layout networks still execute. Three branches × 48 current scenarios returned markup, yet the R35 HTML path chose its Jinja pool on 39/48 per branch. Pinning upper bands gave .989 mean raw IoU but only .630 after preparing both versions. The old filler recombines facts. It cannot be assumed to bind a prescribed current shipment. The probe stopped before new OCR. No new synthetic dataset was produced.
* **Upstream exposure matters.** The V4 layout bank contains 1,870 originals. Zero exact PDF matches with the evaluation files, but 12 parents share three current shipment groups. The reconstructed split places those parents in at least one training stage. Treat the old weights as a historical diagnostic. For a clean comparison build or verify a grouped, disjoint layout source, including warm starts, priors, placement templates and distractors. Record the equivalent audit for the V8 generator. A 200-donor runtime budget and a 200-original lifetime training budget answer different questions.

## 3. Upgrade the task before training

The [complete target audit and 49-token package crosswalk](r38-realism-and-r34v2-checks-20261226/fields.md) trace the [R34 model](../src/document_ocr/label_schemas/bill_of_lading_r34.py), [R35 model](../src/document_ocr/label_schemas/bill_of_lading_r35.py), [training task](../src/document_ocr/training/tasks.py) and [project policy section 17](../BILL_OF_LADING_LABELING_REFERENCE_V2.md#L470). The old reduced schema has 110 scalar paths. Current R35 uses 129 with 108 shared. The new scope includes type, carrier name and code, typed party identifiers for six roles, shipping marks, structured seals and attribution, and three package axes. Handling policy changed. Equipment vocabulary expanded from five permitted categories to 19. Several seemingly new fields, including service mode and booking, already existed.

A mechanical conversion gives structurally admissible seeds on all 18,145 training rows. **On identical Val OCR it gets 0/60 complete current answers.** It misses or changes 526 out of 3,460 indexed scalar leaves, 513 from the new type, carrier, IDs, marks and attribution scope. Even the label revision used as the starting point for the current Val build differs on shared fields. An old script replay reproduces 59 of today's 60. Keep the reviewed file fixed.

| Bills with populated field | Val / 60 | Ext / 89 | P / 1,488 | C / 1,488 | D / 1,488 |
|---|---:|---:|---:|---:|---:|
| Carrier name | 57 | 87 | 1,446 | 1,442 | 1,445 |
| Carrier code | 14 | 8 | 350 | 351 | 343 |
| Any party ID | 59 | 82 | 1,447 | 1,442 | 1,441 |
| Marks | 39 | 50 | 914 | 923 | 914 |
| Sealing party | 9 | 7 | 184 | 185 | 183 |
| Handling | 8 | 5 | 246 | 242 | 233 |
| Package material | 2 | 3 | 138 | 138 | 142 |
| Package qualifiers | 1 | 1 | 61 | 60 | 63 |
| Delivery agent | 29 | 62 | 737 | 721 | 732 |
| Booking number | 29 | 30 | 820 | 826 | 812 |

These are counts from final targets, counting each bill once for any nonempty occurrence. They show that label coverage alone can look quite good while the way those facts are presented remains narrow. Val and Ext differ even from each other. Treat these comparisons as diagnostics. Do not tune a generator to their precise frequencies or remove legitimate UAE-specific examples.

**The 53 direct examples need complete current annotations of the exact approved inputs.** Only one of 391 historical bill references in the 393-source join appears in the original OCR. None of the 374 equipment-bearing targets has one of its historical equipment IDs there. Historical anonymization breaks the join at the value level. Keep the anonymized observation and answer together or rebuild both from the same authorized original and verify the resulting observation. The remaining originals need structure, permitted reusable content, complete replacement and ownership maps, and any factual evidence they contribute. A blank form by itself does not require full real-shipment KIE labels. Every new training **output** still requires a complete R35 answer.

## 4. Experiments to run, in order

These are proposed runs. They have no measured new F1 yet.

### A. Smallest informative comparison

Build a locked set of 200 eligible **replacement slots** within the 1,488. Use the same current shipment and disclosure requirements where feasible. Match the slots by page count, equipment count and new field support before labels or evaluation scores are inspected. Reserve 53 of the slots for the optional real comparison. Preassign a deterministic reserve per stratum. Keep the other 1,288 identical between the three primary pilot arms.

| Arm | Composition | What it answers |
|---|---|---|
| C control | 1,488 current | Current recipe at the target budget |
| Template intervention | 1,288 C + 200 updated native templates | Does introducing real-derived presentation help without direct real KIE labels? |
| Real intervention | 1,288 C + 147 updated native templates + 53 verified real | Does direct real supervision add value at roughly the historical exposure? |
| Optional direct-only | 1,435 C + the same 53 real | Does the real subset alone explain the change? |

Use the same 147 template rows in the first two interventions. The direct real comparison necessarily changes facts. Compare closely matched slots and disclose differences. If a form cannot carry the requested facts, reserve the pair, record why, and report overall retention as well as the result on common support. A native OCR template tests the entire presentation channel. For a geometry-only test use the same Clerk, renderer and Paddle settings on donor forms and learned forms.

**Why prioritize this?** A 300-draw, fixed-size simulation using the actual 200-source register and archived inputs, matching the page × container histogram on every swap, produced the following. All 149 real bills are references here and all 1,488 candidates can supply neighbors. The earlier 148-by-148 percentages use a different budget.

| Population | C joint-text coverage | D joint-text coverage |
|---|---:|---:|
| Unchanged | 57.7% | 56.4% |
| Replace 53 by historical real | 79.2% | 79.2% |
| Replace 200 by template | 86.6% | 85.9% |
| Replace 147 by template and 53 by real | 87.9% | 87.2% |

With 35 development-only parents and 200 template replacements C still reached 72.5%, versus 79.9% with 35 known-form parents. This gives a reason to run the test under both familiarity conditions. These probes substitute **inputs only**. They neither certify old labels nor simulate optimizer behavior. This neighborhood measure saturates and can reward familiar forms. [Sampling, controls and sensitivity](r38-realism-and-r34v2-checks-20261226/selection.md)

### B. The requested updated R34v2-style benchmark

Build the **641 / 53 / 361 / 318 / 115** arm even if the quick comparison turns out neutral. A 200-row intervention cannot rule out the effect of the remaining historical methods. To keep the question explicit I would preserve the five presentation strategies and their **exposure proportions**, while modernizing policy, validity checks and shipment generation.

1. **Freeze the source register.** Start from the 200 dry candidates. Recheck permissions, shipment/revision groups, aliases, rescans, protected panels, repeated legal pages and family links. Select the direct 53 by joint strata and a fixed hash, independently of scores. Bind every source, record, seed, inserted page, background text, prior and learned checkpoint to a provenance ledger. Record the broader generator training population independently. Never silently replace a failed group with an easier family.
2. **Compile capacity before binding shipments.** Recover writable groups, continuation conventions, printed static content, measured lines, relationships and all replaceable spans. Require a safe disposition for every retained donor string. Map demands to compatible forms using constrained assignment over roles, number of identifiers, columns, units, text lengths, repeated mentions, packet structure and route. Balance parent use globally. Nearest-condition matching used only 22 parents in the 48-scenario probe. Preserve difficult combinations and measure unmet demand.
3. **Use today's canonical facts.** Keep current scenario distributions, including deployment corridors, rare categories and valid omissions. Apply current linguistic corrections and ownership to the fact graph before printing. For fixed real examples use their actual observed facts. Track how much of the historical distribution shifts due to modern policy, confidentiality, matching and eligibility. Use the same disclosure ledger on the paired synthetic arm. Do not condition form choice on the answer's JSON order.
4. **Produce the five channels deliberately.** Native reflow needs current R35-aware edits, repeated references, owner assignments and measured wrapping. Preserve the native OCR channel for the historical comparison. For fresh layouts, inpaint and edits, retain the distinct degree of real layout constraint and the upper/lower versus quadrant conventions. Bind every block to the intended current shipment. Verify pins and associations after placement. For a more literal recombination control, construct the final facts from the surviving blocks and evaluate it separately. Changing the observation method to HTML → Paddle on every branch is a different experimental treatment. Record native jitter, scan profiles and any other augmentation per channel. Avoid applying historical jitter a second time to already transformed observations.
5. **Validate the observation through the actual tokenizer.** Check printed versus declared facts, unsupported positives, omissions, owner and row associations, explicit totals, units, seals, negative prompts, duplicates, clipped suffixes and page order. Validate exact target serialization and current constraints. Store positive and negative evidence by field and page. Inspect independent blind samples across source, rare fields and accepted/held status. Reconcile every failure or replace its whole matched unit under the predeclared rule. Never fill unknowns with defaults.
6. **Freeze exactly 1,488 accepted rows after all filters.** Target the historical branch counts. Compare both pre- and post-filter demand. Report deviations from the historical margins and the current C mix. Example historical margins are 490/688/287/22/1 bills with one to five pages, versus 345/710/303/105/23/1/1 in C. Do not simultaneously claim exact historical page matching and exact C page matching. For attribution also compare a shipment-matched synthetic cohort on the common support. Recompute the historical 13 feature floors with current semantics as design diagnostics. Avoid applying the historical IPF weights again to an already exposure-matched fixed set.
7. **Separate what caused a win.** A version without direct real examples at the same branch ratios gives 665 template / 375 fresh / 329 inpaint / 119 edit. It still uses donors. For a clean direct-label ablation replace exactly the 53 slots instead and keep all other rows fixed. If use of entirely new forms is the binding requirement, repeat the comparison with a disjoint source bank or the smaller eligible development subset. If the requirement is a lifetime 200-original limit, train the upstream components and fit priors under that same limit on both sides. Do not credit either system for knowledge from a larger historical bank.

### C. Training and scale decision

Use [the Phase 5 experiment configuration](../configs/training/experiments/flow_v8_phase5_prescale_gate_1488_fg0_local.yaml) and its resolved artifact as the reference for **all** arms. Keep T5Gemma 270m/270m revision, tokenizer, current spatial features and page representation, R35 task and prompt, LoRA rank 64 / alpha 32, schedule-free AdamW, .0001 learning rate, 40 warmup steps, .01 smoothing, gamma zero, identical bucketing and effective batch 48. Keep the 6,140 page, 19,200 encoder, 5,500 target and 3,600 greedy generation limits. Use exactly 31 updates per epoch, 186 total, with snapshots at 62, 124 and 186. Verify actual post-filter lengths, unique rows, repeats, token exposures and adapter initialization. EVA can depend on the input batch even with the same seed. For the controlled comparison share a frozen initial adapter computed from common permitted data and verify its hash. If that changes initialization, rerun C alongside it. Keep the old scores as historical references.

* Predeclare step 186 as primary and report Val-selected results separately. Use the same training seed blocks in each arm, starting with 424 for continuity. I would use three paired seeds for screening and increase replication if ranking depends on the seed. Repeat the donor draw if conclusions hinge on one family. Matching record count leaves differing token budgets. Report that difference and add an equal-token sensitivity run if material.
* Primary metric is the production full R35 composite on all real documents, including malformed answers. Report Val and Ext separately, with the three micro components, parsing, schema validity, exact bills, field additions, one-unit cases, total versus row confusion, split rows, form familiarity and original-versus-continued marks. Use the common projection as a secondary diagnosis. Any constrained decode must apply identically to all arms.
* Both Val and Ext have informed development. Reserve an untouched, shipment-separated, full-R35 panel before a final decision, preferably with actual UAE traffic and both known and unfamiliar forms. For the existing comparison pair predictions by bill and resample shipment groups together, recomputing pooled metrics on each draw. Include variation across training seeds and show influential bills. Do not describe a tuned panel as an independent estimate of deployment performance.
* Decide in advance what deficit, if any, is acceptable for avoiding donors. With no tolerance specified, report the signed difference with uncertainty. A .80 versus .86 result means a six-point deficit. An interval spanning a material deficit and a gain is inconclusive, even if the point estimates are close. Scaling would be justified by competitive full-task results under that criterion, clean evidence audits and no material degradation in critical slices. A tie at one size does not establish better scaling. If the comparison is close, measure a second matched data size before the expensive expansion.

## Evidence map

| Question | Detail |
|---|---|
| Which pages and where do they differ? | [Gallery guide and cover measurements](r38-realism-and-r34v2-checks-20261226/visual.md) · [Riders, headers and legal repetition](r38-realism-and-r34v2-checks-20261226/riders.md) |
| What did the model see? | [Encoder features and coverage](r38-realism-and-r34v2-checks-20261226/inputs.md) · [Actual candidate restrictions and substitutions](r38-realism-and-r34v2-checks-20261226/selection.md) |
| Which historical run, mixture and donors? | [Score and controls](r38-realism-and-r34v2-checks-20261226/score.md) · [IPF replay](r38-realism-and-r34v2-checks-20261226/mix.md) · [Source ledger](r38-realism-and-r34v2-checks-20261226/pool.md) |
| What must be rebuilt? | [Schema and package crosswalk](r38-realism-and-r34v2-checks-20261226/fields.md) · [Native template behavior](r38-realism-and-r34v2-checks-20261226/templates.md) · [Flow feasibility and exposure](r38-realism-and-r34v2-checks-20261226/flow.md) |
| How can this be checked? | [Reproduction, input receipts and limitations](r38-realism-and-r34v2-checks-20261226/replay.md) |
