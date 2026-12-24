# R37 synthetic Bills of Lading development plan

## Current position on 20 December

**The first open requirement is Stage 2.** The operational path still uses the existing Flow, Jinja and fixed-form renderers with corrections. A new complete learned document planner has not been installed. [The current study](r37-production-transfer-2026-12-20.md) distinguishes those production-path changes from experimental generators and short extractor comparisons. The older dated updates below describe earlier states.

| Release requirement | What works | What remains to demonstrate |
|---|---|---|
| 1. Reproduce the baseline | Pinned inputs, captures, checkpoints and paired scoring can be replayed. | Keep these controls for each change. |
| 2. Trustworthy answers | The generator has explicit shipment facts, physical checks and evidence for individual claims. | Establish which mentions, attributes and omissions belong to each owner, even across interrupted records. |
| 3. Faithful rendering | Full bills go through print, real OCR and spatial tokenization. Nested clipping has been corrected on the tested schedule. | Preserve attributable evidence through the whole path and account for every rejected bill. |
| 4. Diversity and generalization | Experiments on local placement and repeated mentions can use verified pieces of Stage 2. | Generate coherent whole forms and continuations, with measured support beyond recurring forms. |
| 5. Transfer and scale | Short matched training runs test individual changes to the existing system. | Show improvement on real bills with a verified population before training at scale. |

For example, the same container can appear with a seal on one page and with a tare on another. First teach the planner from examples where those relationships are recoverable. Then print a fresh shipment in that arrangement and verify from the actual OCR that it describes one container with both facts. Count invented second containers and incorrect joins as errors. A positive result covers that relationship only. An experiment at a later stage never clears an earlier requirement.

## Earlier updates

**20 December placement and transfer update.** [The calibration and matched rendering study](r37-scope-transfer-2026-12-20.md) adds reviewed training addresses, a small fitted equipment planner and a comparison across 925 OCR pages. Preserve the ordinary Flow renderer as the reference for input realism. The next controlled comparison needs a consistent physical load per container, explicit owner and caption links on ordinary forms, and separate measurement of visibility and semantic recovery. Compact layouts and automatic whole-record labels failed the transfer checks. Larger generator and extractor runs remain open.

**20 December dataset update.** The [first generator dataset and teacher comparison](r37-generator-supervision-2026-12-20.md) supplies a verified 547-bill training partition, measured geometry, positive review masks and a separate high-reasoning pilot. Use the reviewed positives and physical observations for scoped experiments. Automatic assignment of complete single-entry records, cross-page plans and general ownership still require validation.

19 December 2026 · [Measured starting point and reproduction steps](r37-synthesis-baseline-20261219/README.md) · [Attempt ledger](r37-synthesis-baseline-20261219/attempts.csv) · [Baseline JSON](r37-synthesis-baseline-20261219/baseline.json) · [Root-cause investigation](r37-synthesis-root-causes-and-flow-2026-12-19.md)

**Stages 2 and 3 remain open.** The [full-bill study](r37-stage-3-full-bills-2026-12-19.md) supersedes the earlier next-step list. All 17 newly assigned equipment IDs survived on their intended pages. Full-bill controls exposed false supports and a sharp loss of realism in the two compact layouts. No complete bill passed independent verification. Keep ordinary output at candidate status and both compact arms experimental. See [the next controlled comparisons](r37-stage-3-full-bills-2026-12-19.md#6-next-decision-and-experiments) and [the replay guide](../tests/fixtures/r37_bills/README.md).

The [20 December follow-up](r37-structural-supervision-research-2026-12-20.md) measures the available supervision and identifies two related validation shipments. The [structural reconstruction and blind review](r37-structural-reconstruction-2026-12-20.md) cover the full source inventory and the first two review panels. The [next relationship experiment](r37-relationship-recovery-2026-12-20.md) tests learned grouping and separate OCR readers on 48 other groups. It shows where the search excludes correct contact lines and where equipment records collect unrelated material. Two agent readers agreed on 86 records, 85 of them exact against AI-assisted visual review. Their results did not carry over to unattended local inference. Keep inferred labels masked while validating each role separately on fresh groups. Generator and extractor retraining remain deferred.

The [first rendering report](r37-stage-3-rendering-2026-12-19.md) records the earlier nine-section cargo pilot and its [measurements](r37-stage-3-rendering-20261219/measurements.json).

**Prior milestones.** The [Stage 2 evidence report](r37-stage-2-evidence-2026-12-19.md) covers the common assembly decision, renderer fixes, two captured test families, archive interventions, the [129-path matrix](r37-stage-2-evidence-20261219/coverage.json) and the [review pilot](r37-stage-2-evidence-20261219/review.json). The diagnostic forms passed their designated checks. The archived boxed controls remain the negative comparison. The [implementation and verification report](r37-stage-1-reproducibility-2026-12-19.md) covers the new replay commands, production recipe and recovery behavior, measured results, tests and [remaining work](r37-stage-1-reproducibility-2026-12-19.md#where-stage-1-continues). The [Flow experiment design](r37-flow-architecture-and-reprocessing-2026-12-19.md#experimental-specification-before-implementation) keeps both separate and joint models available.

## Decision

**Build around the evidence the extractor actually receives.** A shipment can be described in several ways. For each one we need to know what was intended, what reached OCR, which facts the final tokens support and how confidently the owner or row can be identified. Sampling more layouts pays off only after that chain works.

**The first deliverable should be a repeatable comparison of the same shipments through the entire system.** The accompanying replay establishes the starting population and several failing controls. It does not complete the engineering work in stage 1. The initial replay preceded the generator changes described in the Stage 2 report. Production retraining remains deferred.

| Stage | What we build | Evidence required to advance |
|---|---|---|
| [1. Reproducible baseline](#1-reproducible-baseline) | One build contract, split inventory, replay, observation and scoring records | Same effective configuration, lineage, file membership, bounded model inputs and scores can be verified. Deliberate corruption is detected. |
| [2. Trustworthy answers](#2-trustworthy-answers) | Shipment facts, printable mentions and independent evidence checks | Known bad assignments are rejected, legitimate alternatives survive, and both omissions and unsupported assertions are explained. |
| [3. Faithful rendering](#3-faithful-rendering) | One content and placement model for first and continuation pages, actual typography, pagination and native OCR | Controlled edits change the intended evidence all the way to the encoder. Important hard cases survive without extra contradictions or unintended losses. |
| [4. Diversity and generalization](#4-diversity-and-generalization) | A conditional document planner, measured decision coverage and a targeted choice about Flow training | New families and combinations improve conditional coverage over the repaired baseline, with plausible observations, preserved correctness and acceptable yield. |
| [5. Transfer and scale](#5-transfer-and-scale) | Matched SFT trials, independent real evaluation and a repeatable release process | Gains on real decisions survive matched training, ordinary cases and new families. Compare R34v2 on shared fields separately from expanded MPCI quality. |

The ordering applies to **claims of readiness**. Develop the evidence checks and renderer together on a small end-to-end case. Run a small transfer comparison as soon as the corrected deterministic path is viable. Use its result to prioritize stage 4, before committing to a new learned generator. Keep intermediate experimental paths out of training releases.

### Target and constraints

- The target is high-quality MPCI extraction on UAE imports using OCR and spatial inputs. Use real observations for diagnosis and estimating structure. The proposed extractor training is synthetic-only and generation should need no per-document real donor. No full R35 relabeling of the historical 600 is required.
- Separate a representative stream from a deliberately challenging stream. The former estimates the natural mix for the population actually sampled. The latter establishes capability and supplies training contrasts. Report and retain both. Oversampling challenge cases changes the training prior.
- Treat observed real regularities as estimates with support and uncertainty. Hard constraints belong to the agreed semantics, physical feasibility and evidence contract. Neither a hand-set geometry histogram nor an arbitrary source-classifier score is a release criterion.
- Use development panels for diagnosis. Preserve an independent future confirmation set. The current Egypt-heavy panels are useful for measuring real transfer and do not establish production UAE accuracy.

### How to read each stage result

Use the same comparison sheet at each stage. Freeze the parent cohort, intended decisions, unaffected controls, sample budget, software versions and primary measure before generating the candidate. Keep a second, independent cohort for the first check after development. Call a deterministic check **failed** on any unexplained violation. For a sampled outcome report **improved**, **regressed** or **inconclusive** against a stated practical margin and uncertainty. A passing invariant does not count as a statistical improvement.

| Measure | Numerator and denominator | Failure it detects |
|---|---|---|
| Decision survival | At each step, requested decisions still correctly attributable / all requested decisions, and separately / those entering that step | Losing hard cases before final acceptance |
| Complete contrast | Parents for which every required variant meets its expected outcome / all assigned parents | A generator or validator that succeeds by always including or always omitting a field |
| Spillover | Pairs with any unintended change to a protected fact or relation / pairs attempted, with incomplete pairs shown separately | A locally successful edit that damages another field |
| Useful yield | Distinct verified parents meeting the intended challenge / all requested parents, plus verified parents per hour | Cosmetic variants, rejection bias or expensive retries |
| Coverage gain | Matched real references newly covered minus previously covered references lost, divided by the same reference count | Hiding a regression in established families behind gains in a new one |

Use actual decisions for positives and negatives. For instance, rejecting a corrupt sibling is a success for that test and contributes no training example. An intentionally absent quantity survives only if no competing print fabricates it and the answer still contains every required link. Report both per-decision and per-parent results. Resample complete parents or families, never individual fields as independent draws.

Size manual review by the error rate the team needs to rule out. For example, with zero observed defects in *n* independently and uniformly sampled parents, the one-sided 95% upper binomial bound is 1 − 0.05^(1/n), since the chance of no failures at rate *p* is (1 − *p*)^n. Zero in 30 leaves an upper bound of about 9.5%. Zero in 299 leaves about 1%. These examples are planning aids, not acceptance thresholds. Correlated variants, purposeful challenge samples and unequal selection probabilities need a grouped or stratified analysis. Report every known high-severity defect individually.

## 1. Reproducible baseline

**First engineering work.** Put the batch, assembly, acceptance and evaluation decisions under versioned control in the repository. The recent generator, external assembly script and production builder take different paths. Modify their common boundaries before modifying sampling rates. Preserve the historical files as immutable controls.

### Why it comes first

The [new replay](r37-synthesis-baseline-20261219/README.md) accounts for 760 attempts, 1,554 pages, 46 rejection returns, one exception, 624 train and 89 synthetic holdout outputs. All 713 accepted objects were reproduced from cached post-OCR rows. Starting from the pre-OCR manifest instead changes the accepted description in `P1_0289` and the eligibility of `P1_0724`. An aggregate clean count also conceals a disagreement on `P1_0598`. These are three distinct regression tests.

The [production dispatch probe](r37-synthesis-baseline-20261219/README.md#4-full-production-and-one-shard-execution-disagree) found the single-shard path passed a requested 0.5 large-carrier ratio, while full SFT and RL passed 0.0. Fix the shared configuration flow before trusting any extrapolation from pilot to production. The historical 624 really was balanced across the two pools.

### Build and test

**Keep future Flow training open.** Inventory the original PDFs, native OCR, page rasters and traceable labels before reducing them to the current slots. Preserve both observed geometry and estimated structure, assign the common family split and record the reliability of each mapping. Design a small offline round-trip test for new representations early. Full recuration and model training can wait for evidence that the representation survives rendering. See [Flow architecture and source availability](r37-flow-architecture-and-reprocessing-2026-12-19.md).

1. **One resolved recipe.** Include seed schedule, cohort assignment, batch order and size, sampler, phrase bank, templates by content, linguistic model and prompt, Flow weights and prior, fonts, browser, OCR configuration, task, policy, tokenizer, limits and scoring mode. Give each stage its own random stream identified by parent and purpose. Retain the actual sampled plan and cached linguistic response. Fresh model calls and joint Flow draws may vary even under the same seed. Test single-shard, full build and resume, including dropped options, changed file content at equal file count, corrupted outputs, interrupted writes, quota exhaustion and changed seeds. Only reuse verified artifacts with matching dependencies.
2. **One record for every attempt.** Key the shipment before any layout decision, then distinguish communication variant, layout draw, capture, attempt and revision. Log planned and actual pages and every stage disposition. Count generation failures, retries, rejection reasons, valid but unselected rows, duplicate exclusions, membership, length exclusions and actual presentations separately. Output audit and assembly reports from the same decision records. Require complete accounting even for the unvisited tail of a shard. Keep exception class and original context. A programming error must stop publication.
3. **One observation record.** Preserve native page and region identities, order, coordinate transforms, text and associated scores. Hash source and output pages, every target snapshot, ordered labels, token IDs, attention mask, spatial roles, page IDs and continuous features. Store every page cut, source overflow and target exclusion. The current [page budget](../src/document_ocr/spatial_inputs/page_budget.py#L34) runs before the [training length report](../src/document_ocr/training/data.py#L524). An unset source-truncation flag cannot certify page preservation. Reuse [Paddle spans](../src/document_ocr/spatial_inputs/paddle.py#L124) and [the actual aligner](../src/document_ocr/training/spatial_alignment.py#L336).
4. **Freeze evaluation before tuning.** Keep Val 60, Ext novel-layout 59 and stress 30 identifiable. Use historical 600 as an observational reference with shared fields. Record overlap by exact ID, normalized content, form lineage, carrier and near-duplicate clusters. Split before training the layout prior or planner. Keep all variants of a shipment together. Distinguish new shipments on known forms, unseen form families and unseen combinations of familiar parts. Trace existing pretrained components' exposure and label contaminated comparisons exploratory. The historical synthetic holdout shares training template IDs on 73/80 Jinja bills.
5. **Lock scoring and cost measurements.** Validate spatial adapter loading, exact task-specific serialization, fixed checkpoint and decode settings, malformed and incomplete outputs and raw stop causes. Preserve the [trainer's spatial module contract](../src/document_ocr/training/runtime.py#L291). The [standalone loader](../tools/evaluate_kie_checkpoint.py#L61) rejected the checked spatial adapters in the original baseline. The [first correction](r37-stage-1-reproducibility-2026-12-19.md#5-evaluator-contract) has passed adapter and short-prefix checks. Require trainer and independent replay parity on frozen examples. Record end-to-end elapsed time, documents and pages per second, peak host and device memory, retries, linguistic spend and cost per eligible and per selected unique shipment on the same hardware and workload. Profile before optimizing.

**Exit test.** Every baseline attempt is accounted for and the historical decisions above can be reproduced or versioned differences explicitly explained. All tested entry points convey exactly the same requested settings. A stale dependency, truncated page, orphan output, misplaced split or unmatched adapter fails its specific test. For a cached run in a pinned environment, inputs and targets match exactly. For fresh OCR or learned generation, retain actual outputs and measure repeated-run variability separately. Gold against gold scores 1.0 on both contracts. The historical negative controls below must be detectable by the test harness even while the old acceptance path still fails them.

Use [the existing change ledger](../src/document_ocr/synthesis/scenario_state.py#L346) and [staged publication](../src/document_ocr/synthesis/run_safety.py#L825) as design references. Their donor identity and filesystem assumptions require review. Keep full trace examples for regressions, disagreements and sampled successes. Hash and index the rest before cleanup. Never inject audit metadata into the input.

## 2. Trustworthy answers

**Current evidence.** The [bounded-input tests and results](r37-stage-2-evidence-2026-12-19.md#controlled-observations-and-interventions) now distinguish 107/183 historical count swaps on at least one changed path. The remaining 76 require review. The [coverage accounting](r37-stage-2-evidence-2026-12-19.md#full-coverage-accounting) shows why the exit criteria below remain open. Prioritize a shared printable representation for the failing controls, independent ownership and omission checks and blind human adjudication before scale.

**Separate four kinds of information.** A latent fact describes a shipment. A mention describes how an author communicates it. An observation records the surviving OCR and token spans. A decision applies the versioned extraction policy to those observations. Values, owners and repeated mentions need separate identities. The target JSON is the final serialization.

| Record | Minimum information needed |
|---|---|
| Shipment fact | Stable entity or row ID, role, normalized value, unit, package level, parent links and scope |
| Mention | Fact or distractor reference, printed surface and subtype, intended scope, heading, repeated occurrence, group and intended omissions |
| Observation | Printed fragment, page and region mapping, split or merge, native order, normalized geometry, surviving token span and clipping state |
| Decision | Target path, evidence spans, supported interpretation or permitted derivation, competing interpretation, reason for inclusion, omission or rejection, policy version |

Maintain two independent checks. First, trace whether the intended evidence survived. Second, recover the answer using only the bounded OCR, geometry and published task rules. This second check cannot rely on the intended answers, hidden IDs, template positions or the planner's role names. Compare after recovery. Keep ambiguous cases unresolved until reviewed or explicitly covered by policy. Audit false rejections as well as false acceptances.

### First end-to-end test family

Use one goods item, two distinct valid equipment IDs A and B, and quantities 8 and 13 of the same package level. The letters are shorthand in this plan. Print full valid IDs in the actual fixtures. Start with a simple unambiguous layout in the existing renderer and repeat with the new one. Vary one thing at a time.

| What is visible to the model | Required decision |
|---|---|
| A with 8, B with 13, shipment total 21 | Both placements and quantities, plus the total |
| Identical content with entire rows reversed or resumed on another page | Same owner-to-count mapping, respecting the task's output order |
| A with 13, B with 8, total still 21 | Both row assignments change. The total and unrelated facts stay fixed. |
| A and B visible with only the shipment total 21 | Both placement links, neither row quantity, total 21 |
| A with 8, B with 13, no declared total | Both row quantities, no computed 21. Preserve printed package family. |
| A with 8, B without a count, declared 21 | Keep both links, only A's count and the declared total. No inferred remainder. |
| Unchanged OCR with wrong assignment, dropped link or absent parent in proposed target | Reject for the exact discrepancy. Do not repair it from latent shipment data. |
| A repeated in a summary, another number in a volume column, header repeated after terms | Preserve one supported link per parent, distinguish count from volume, preserve repeat semantics |

The [R35 rules](../src/document_ocr/labeling_agents/r35_validation_gold.py#L1405) require links to all emitted equipment in this setting. Include separate controls for zero containers, one container with a declared total, invalid or obscured IDs, alternative valid evidence, nested packages and unequal units. Do not generalize the two-container inference rule to all cases.

**Measured starting failures.** The [full normalizer](r37-synthesis-baseline-20261219/README.md#3-negative-controls-on-the-full-assembly-path) rejected the absent parent on 276/276 trials but accepted a dropped placement on 276/276 and swapped unequal row counts on 183/183. Use the existing rows for forensic coverage. Build unambiguous positive and negative siblings to certify the new validator. An alignment that silently changes a deliberately wrong answer back to the intended one is a failed detection.

### Second independent test family

Use two party blocks, one long company name, an address, a competing office and identifiers that can be printed near either party. Cross owner, caption, line continuation, column interleaving and presentation order. Include all of the following.

- Move a declaration while keeping its explicit owner. Change its owner with the digits fixed. Repeat one ID, supply a genuine second ID, or substitute a booking reference.
- Give the same-looking next line three different functions, completing a name, starting its address, or continuing the neighboring company. Include a same-region name/address boundary and OCR splits. Check both fields together.
- Cross empty and populated delivery boxes with alternate headings, rival offices and unrelated legal clauses. Keep party country evidence distinct from a port country. Preserve justified same-value identifiers with different types.
- Use the correct full objects, exact list endings, expected absences, parent relations and unchanged fields as assertions. A substring hit or an isolated prediction flip is insufficient.

This second family prevents the new interface from collapsing into a table-specific solution. It also targets the [largest persistent R34 advantage](r37-synthesis-root-causes-and-flow-2026-12-19.md#which-answers-explain-the-persistent-advantage).

**Exit test.** Every unambiguous valid fixture passes and every known invalid fixture fails for the expected reason. Resolve or quarantine every ambiguity. Expand the same checks to each populated R35 field and each material omission, including [freight, setpoint, seals, VGM, package wording and marks](r37-v3plus-fix-audit-2026-12-18.md#where-the-rendered-evidence-still-disagrees-with-supervision). Keep an explicit coverage matrix of policy rule × observed cases × verifier × tests. Unsupported rules cannot be declared covered. Evaluate a blind, stratified sample of accepted and rejected bills with independent review. Report agreement, adjudications, estimated error rates and intervals by severity. Known contradictions block release. Zero discoveries in a small review do not certify a zero population error rate.

## 3. Faithful rendering

**Rework the boundary before HTML.** [The existing first-page bundle](../src/document_ocr/synthesis/direct_layout/engines/bundle.py#L46) already carries prepared HTML and per-column strings. [The continuation renderer](../src/document_ocr/synthesis/direct_layout/flow_continuation_renderer.py#L197) separately sees equipment and aggregate values. Once owner and cell structure have been flattened, a downstream layout model cannot reliably recover it.

1. Give both paths one printable representation of groups, rows, cells, captions, optional blocks, repeats and continuation edges. Renderers receive resolved printable content and styles. They must have no access to hidden totals or default business assertions. A table cannot fill a blank row count with a shipment total or an empty freight cell with PREPAID.
2. Use a single physical page specification with explicit units. Distinguish ink extent from writable bounds and edge coordinates from padding. Make the right and bottom coordinate conversion, page aspect, margins, signature slot and printable height consistent through DOM, print and OCR. Keep proposed, constrained and realized placements separately. Report displacement and infeasibility.
3. Fit text using actual glyph widths, available space, indentation and measured line height. Let overflow drive explicit reflow and page allocation. Preserve body, header and continuation ownership after any move. Recompute the subsequent page context from the realized preceding page. If a form cannot implement a requested change, report the constraint and choose a feasible design explicitly. No generic clause fill to disguise an empty cargo allocation.
4. Observe with the production Paddle path. Keep native order and original indices, coordinate frame and confidence attached through transforms. Verify page-by-page dimensions, printed fragments, OCR joins, splits, dropouts, order and actual encoder visibility. Deliberate difficult capture is allowed only with an explicit observation and answer policy. Measure natural OCR errors before considering an emulator.

### Controlled measurements

Hold the document plan, content, parent identity and all other random decisions fixed. For each requested change count requested, feasible, actually placed, printed, correctly recognized, retained after budgets, supported and accepted. Include unchanged neighbors and positive controls. Follow the intended relation to the final token spans. A CSS difference alone cannot pass.

| Existing symptom | What a successful change must demonstrate |
|---|---|
| 661/661 continuation frames have the same right edge. | Valid changes to writable bounds have the predicted physical effect. Calibrate OCR extents and actual body occupancy, independent of footer position. |
| Removing ten continuation slots plus other changes left 427/427 multipage HTML outputs unchanged. | For each supported control, a feasible intervention changes the intended printed relation. Discover intentionally fixed or unsupported controls explicitly. |
| Only 17/96 selected Jinja exchanges changed HTML. | Attribute each relation to the form or the sampled layout. Verify intended movement in OCR where allowed and preservation where fixed. |
| 40/576 training Jinja bills had some fully below-page text in browser replay. | No unreported overflow or lost required content. Track boilerplate displacement separately. Verify actual print and OCR. |
| 170/420 requested cargo-related continuations took a generic form without a matched equipment ID. | Compare requested function to fulfilled content. Permit a real description-only page with no equipment if the description is actually present and attributable. |
| Interrupted names of comparable length had a short first fragment on 8/103 v3+ versus 50/99 historical. | Improve the conditional distribution of breaks and field transitions while preserving both best-case and hard-case answers. Do not prescribe a break character. |

See the [continuation tests](r37-synthesis-root-causes-and-flow-2026-12-19.md#4-where-continuation-pages-lose-structure), [first-page interventions](r37-synthesis-root-causes-and-flow-2026-12-19.md#5-where-first-page-layout-control-is-lost) and [boundary measurements](r37-synthesis-root-causes-and-flow-2026-12-19.md#7-a-closer-check-on-names-interruptions-and-supervision) for definitions and sample limitations.

**Exit test.** Both stage 2 families pass through each applicable engine, page position and capture path. No supported relation is silently erased. Demonstrate both invariance under harmless changes and sensitivity to changed meaning. Report pass rates over all requested families including siblings, and failures at the first responsible stage. Repeat on independently drawn bills to detect collapse onto the small fixture set. Check the existing [component tests and known test failures](r37-v3plus-fix-audit-2026-12-18.md#executable-checks) alongside new full-pipeline tests. Resolve stale fixtures without weakening the product checks.

**Early transfer checkpoint.** Once full examples meet the above conditions, run the smallest informative comparison from stage 5 between a validated control and the deterministic rebuild. Do this before assigning a large budget to new models. The two test families by themselves are diagnostic fixtures and do not constitute a training dataset.

## 4. Diversity and generalization

**Invest first in generating different decisions for the extractor.** Generate a coherent shipment and then sample how a document author represents it. Keep the business scenario, form, language, physical layout and capture independently controllable while allowing their legitimate dependencies. One shipment may have repeated mentions, sparse references, dense cells or a continued table. Hold back entire combinations from the planner, layout model and extractor when measuring composition.

### When to learn a component

Planning and placement are separately testable responsibilities. They can share a model. Keep the document representation independent of the V5 codec and the Jinja pools. Compare a modular planner plus placement model with a joint structure-and-geometry generator if the data support both. A separate learned planner, fixed templates and the existing page prior are optional. Both designs must expose the same proposed relations and geometry to realization and independent validation. The [architecture note](r37-flow-architecture-and-reprocessing-2026-12-19.md) explains the comparison.

Start with frozen V5 weights and a simple statistical baseline for feasible relations, conditioned on content demand and verified form features. Separate the UAE trade destination from form design. [Only three first-page training records](r37-synthesis-root-causes-and-flow-2026-12-19.md#6-should-the-flow-models-be-retrained) carried the UAE code and none confirms UAE discharge. Do not substitute Egypt, fit unsupported geography-specific structure, or silently use an untrained mask.

| Result with the same verified renderer | Investment decision |
|---|---|
| Feasible reference structures lose their relations after layout or print. | Return to stage 3. Better Flow weights cannot force an ignored variable to reach the input. |
| Reference structures survive. Generated plans omit real combinations or roles. | Improve the planner. Compare a pooled conditional distribution with a variable-sized set or graph model of groups, caption scope, repeats, order and page links. |
| The same valid plans work with measured placements but fail with sampled geometry. | Test corrected conditions and then a conditional Flow model for variable nodes, measured content demand, shared boundaries, previous realized page state and local typography. Compare before and after projection. Train explicitly for masked completion only if needed. |
| Printed relations are correct but OCR changes them systematically. | Calibrate capture, segmentation and survival first. Only consider learned OCR emulation after it matches those conditional failures and gives a measured cost benefit. |
| Input diagnostics improve without better real decisions. | Inspect supervision ambiguity, sampling, output length, optimization and decoding. Re-evaluate the diagnostic before more generator training. |

Use real structural observations for diagnosis and estimating distributions. Hold real donor pages out of synthetic SFT. Apply one common lineage split across the page prior, planner, both Flow stages and evaluation. Use a learned component only when it improves held-out behavior over the simpler baseline at acceptable cost. Measure memorization and duplicate concentration. The [research and conditioning review](r37-synthesis-root-causes-and-flow-2026-12-19.md#decision-on-learned-components) gives the underlying design references.

### Score the resulting population

Keep four measurements separate. Always show denominators by ordinary and challenge stream, requested and realized function, form family, page count, equipment count, engine and capture regime. Flag sparse cells and their missing support.

| Question | Measurement |
|---|---|
| Are the answers defensible? | Known contradiction counts, blind-review precision, false rejection, ambiguity, complete row and party support, missing negatives and evidence surviving input limits. |
| Is the observation plausible? | Compare synthetic → real neighborhood membership and position, motion, token-shape, fragmentation and page-function distributions. Check natural combinations, within-class tails, nearest copies and repeated boilerplate. |
| Do we cover real decisions? | Compare real → synthetic coverage and the number of independent supporting parents and form families per case. Count both outcomes on ambiguous-looking inputs. Track actual learned distinctions on held-out families. |
| Does more data buy diversity? | Learning and coverage curves by independent parent count, family concentration, duplicate rate and marginal new supported cases per generation cost. Compare attempted, eligible, selected, tokenized and actually sampled distributions. |

Use the [previous 300-draw, 108-bill matched comparison](r37-model-input-realism-2026-12-19.md#balanced-comparison-against-historical-real-ocr) as a reproducible bridge. Add a natural-mixture comparison and family-disjoint real-vs-real calibration at the same sample size. Use several neighborhood sizes and a fixed encoder with an independent model check. The original 40.7% geometry, 42.6% reading, 35.6% shape-position and 29.2% encoder coverage on v3+ are historical observations. They are unsuitable as absolute gates. Report first pages and later pages separately. Test the screen with deliberately collapsed, shuffled, duplicated and semantically corrupted controls. A content histogram need not detect ownership swaps. The acceptance suite must.

**Exit test.** Before seeing the challenger, name the primary missing mechanisms and controls, intended direction, practically useful gain and tolerated cost. Calibrate measurement noise with repeated unchanged builds and real family splits. Require improvement beyond noise in the targeted distributions and valid alternatives, with no known correctness regression, no loss disguised by rejection and no collapse of unaffected families. When the evidence is too sparse, report the gap as unresolved. Preserve an unweighted reference stream and choose any SFT enrichment separately. [Existing constrained selection](../src/document_ocr/synthesis/selection.py#L91) offers feasibility and concentration controls that can be adapted to independent parent groups.

## 5. Transfer and scale

### Comparisons in order

| Comparison | Hold constant | What we learn |
|---|---|---|
| Historical replay | Stored predictions, panels and scoring | Reproduction only. No causal credit. |
| Validated control vs deterministic rebuild | Same valid shipment parents, intended observations where possible, fixed model recipe | Do better evidence transmission and realistic boundaries move the targeted real decisions? |
| Deterministic rebuild vs improved planner | Same facts, renderer, observation, acceptance, training budget | Does increased structural variety help beyond the repaired pipeline? |
| Planner with current vs revised Flow, only if justified | Same plans, form constraints and capture | Is learned geometry the remaining bottleneck? |
| Selected generator at increasing unique parent counts | Parent sampling law, reference panels and evaluation protocol | Is there an advantage from more distinct cases, and where does it saturate? |

Use the historical generator with corrected, independently supported labels as a control where it can express the intended scenario. Never train fresh arms on known contradictions. For a representation-only comparison use parents valid in both arms. Report unmatched attrition and a second comparison of the full independently accepted populations at equal budgets. Otherwise the intersection can hide gains from newly feasible difficult cases. Where newly printed evidence requires a different target, record the change and do not claim a pure layout effect.

### Control the training experiment

- Start from the [R37 pilot recipe](../configs/training/experiments/r37_v3plus_tier3_624_fg0_local.yaml) with new versioned pins. Use equal independent parent counts, matched sibling multiplicities and update schedules. Match ordered parent IDs, sampler, batch construction, focal loss, optimizer, warmup, precision and decode policy. Log actual exposure by source tokens, target tokens and decision class. Report both fixed-update and comparable-token results when lengths diverge.
- If exactly 624 distinct eligible examples per arm are available, 48 examples per update gives 13 updates per pass. The historical 65/130/195 schedule is a useful reproduction option. It is not a validated minimum sample size or a reason to require 15 passes. The old 1,488 vs 624 comparison changed repetition and coverage simultaneously.
- EVA is data-dependent. Use one verified initial adapter and spatial parameter state per paired seed with a fresh optimizer for each arm, or an explicitly identical non-EVA control followed by a production-EVA replication. Do not use a resume path that silently imports optimizer history or incompatible dataset identity. Measure run-to-run and generation-batch variation separately.
- Evaluate a predeclared checkpoint schedule on one primary decoding path. Preserve the served grammar and generation limits for the primary test if those are used live. Keep unconstrained results, parseability, schema validity, full list completion, stop cause and repeated-generation diagnostics separately. Resolve the 5,500 target-token budget versus the configured 3,600 evaluation length before declaring a truncation failure. Do not let best-on-Val checkpoint selection inspect a sealed confirmation set.
- Hold RL out of generator comparisons. Its later test should start from a frozen SFT winner, with separate parent groups and rewards audited for the same ownership, omission and completeness requirements.

### Decide what counts as success

1. **Pilot benefit.** Predeclare the native R35 expanded composite, critical accuracy requirements and one mechanism-specific prediction per intervention. For parties score exact name and address together, complete typed ID lists, foreign-owner transfers and both delivery-agent error directions. For cargo score full parent sets, exact owner/count relations, totals, units and resumption after interruption. Preserve ordinary cases. Count malformed responses in all-document results. For slices without positive examples report spurious emissions and abstention.
2. **Precision.** The [current 149-bill rescore](r37-synthesis-baseline-20261219/README.md#5-resolution-of-the-existing-transfer-comparison) gave an intermediate difference of −0.31 points with a 95% interval [−5.87, +5.65]. A small point gain on that panel is weak evidence. Decide the smallest worthwhile effect and acceptable error risks from product costs before evaluating a new run. Estimate uncertainty across matched runs and independent document families, resampling whole families and paired seeds. Recompute pooled counts and F1 each time. Use this pilot variance to size the next comparison. Add new families if panel uncertainty dominates, independent runs if training variance dominates. More resamples of the same bills do not supply new evidence.
3. **Scale decision.** Advance an arm when the intended real outcome improves reproducibly, the uncertainty supports the predeclared benefit criterion and required quality and performance checks hold. Stop the intervention if the target behavior worsens. If the interval permits useful gain and meaningful harm, classify it as inconclusive and collect the missing evidence. Do not buy a full training run on an improved realism score alone.
4. **R34v2 superiority.** Re-decode the frozen best R34v2 and selected candidate on the same untouched inputs and current references under matched serving conditions, with each task's own schema. Apply [the symmetric projection](../src/document_ocr/training/shared_projection.py#L141). Require the paired lower confidence bound on the candidate's shared advantage to exceed zero under the predeclared design. Separately require full R35 quality to beat the strongest matched synthetic baseline and meet product requirements on new fields. R34v2 cannot establish those requirements. A historical 0.94 is not a transferable threshold across schemas.
5. **Deployment.** Confirm on independent UAE families with appropriate adjudication before claiming UAE accuracy. Unlabeled target OCR can test representation coverage earlier. A release must include frozen inputs and lineage, policy, output hashes, failure inventory, budget and throughput results, scores and confidence limits. If runtime or memory regresses, profile and address the responsible stage before release. Preserve the ability to reproduce or roll back the dataset independently of extractor weights.

## First implementation sequence

1. Reproduce the [baseline ledger](r37-synthesis-baseline-20261219/attempts.csv) from a single in-repository entry point. Test effective configuration, stage hashes, resume invalidation, split identity and rejection agreement. Include 0289, 0598 and 0724 as regression cases.
2. Add the paired shipment and party fixtures, the policy matrix, independent checks and per-stage evidence trace. Demonstrate the old failures and that valid alternatives pass. This is the first acceptance milestone.
3. Carry the same test families through the shared renderer and actual bounded OCR. Fix verified physical and semantic losses before extending coverage. Re-run the paired diagnostic panel after every change, including the cases expected to stay unchanged.
4. Release a controlled experimental corpus only when the whole represented schema and observation path pass. Use the resulting transfer comparison to choose the next learned component. Keep the existing weights available as controls.

This plan makes a specific bet. Better attribution and more varied but interpretable relationships will improve extraction on unfamiliar forms. The stages are designed to expose where that prediction fails, including the possibility that synthesis improves while the extractor remains limited elsewhere.
