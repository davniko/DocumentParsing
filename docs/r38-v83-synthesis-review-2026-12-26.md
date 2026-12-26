# R38 | Flow V8.3, Clerk v5 and the remaining gap to real bills

Independent audit · 26 December 2026 · Training decision, paired evidence and implementation priorities

**Keep V8.3 as the working form generator. Proceed with Clerk development and correct the shipment and evidence defects before scaling.** The current renderer produces convincing individual covers. The combination of form selection, cell filling, back sheets and acceptance still produces a materially different extraction task from real bills. There is enough evidence to start a focused Clerk pilot. There is insufficient evidence to assign 95% of the gap to Clerk, declare the Flow geometry solved, or predict that this screen beats the donor recipe on real KIE.

[Open the local comparison gallery](../artifacts/r38-v83-review-20261226/index.html) · [Results and controls](r38-v83-review-20261226/inputs.md) · [How to build and test the next Clerk](r38-v83-review-20261226/clerk.md)

The local gallery contains 14 inspections, seven with a historical real example, the V8.2 page and its V8.3 counterpart. It links the original files and overlays their OCR rectangles. Toggle geometry only or the middle band. Real examples are different shipments and the images contain private data. Keep the gallery local. The report uses synthetic request suffixes, zero-based, unless an appendix specifies accepted order. The gallery numbers pages from one.

## Decision in brief

| Component | What the evidence supports | Decision |
|---|---|---|
| Supervision and topology | Compiled data reproduce exactly. The new topology checkpoint has lower observed loss even on fixed older targets. | Keep the weights. Check role disagreements and which real forms the runtime filter removes. |
| Flow geometry | Small differences between saved checkpoints. No reliable winner in the independent paired comparison. | Freeze for the next experiment. Compare usable capacity on real and generated forms. |
| Shipment generation | Some cargo, package, HS and equipment choices conflict before layout. Repeated locations are styled independently. | Repair and regression-test fact generation first. Refresh affected cached language. |
| Clerk and renderer | Clear gains in equipment presentation and reference hierarchy. Actual accepted bills still have inconsistent charges, lost characters, competing cues and unnecessary fragmentation. | Biggest implementation priority. Give Clerk a shared document convention, typed mentions, fit-aware placement, record grouping and final pagination. |
| OCR and certification | Strict training format and lengths pass. Ownership, field absence and material checks can miss semantically wrong answers. | Continue actual Paddle. Add independent evidence checks for scope, missing information and ambiguity. |
| Training comparison | Screen heavily reuses shipments seen in earlier KIE training. The donor arm is substantially closer on several views and worse on others. | Keep the benchmark frozen. Defer a long paired run until a fresh comparison clears the specific defects. |

## 1. What improved

I read both supplied work logs, the [V8.3 validation report](file:///C:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/flow_v8_3_clerk_v5_validation_report.md) and the [later readiness audit](file:///C:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/flow_v8_3_deep_realism_and_clerk_readiness_audit.md), which appeared during this review. I compared their claims with the [saved screen](../artifacts/flow_v8/v8_3_clerk_v5_screen184/build_summary.json), [repaired metrics](../artifacts/flow_v8/v8_3_clerk_v5_screen184/repaired_preflight_audit.json), [newer coverage data](../artifacts/flow_v8/v8_3_clerk_v5_screen184/deep_realism_and_clerk_audit.json), underlying files and code. I used the [earlier gap diagnosis](r38-where-synthesis-differs-and-donor-refresh-2026-12-26.md) and the [completed donor build](r38-r34v2-baseline-build-2026-12-26.md) as controls.

| Observed measurement | V8.2 + Clerk v4 | V8.3 + Clerk v5 |
|---|---:|---:|
| Identical requested seeds | 184 | 184 |
| Rendered OCR pages | 444 | 429 |
| Accepted packets | 149 (81.0%) | 160 (87.0%) |
| Accepted with multiple containers, out of 62 | 46 | 57 |
| Accepted with exactly one, out of 91 | 73 | 74 |
| Accepted without containers, out of 31 | 30 | 29 |
| Strict extractor preflight, accepted only | 149/149 | 160/160 |
| Largest page, spatial input tokens | 3,874 | 4,585 |
| Standalone fake TYPE cargo-header signature in the original screen | 20 | 0 |
| Singleton ID, package and gross in the same OCR band | 11.0% | 62.2% |
| Complete 36–64 character shipper/consignee address inside one region, matched requests | 7/136 | 21/136 |
| Equipment pitch, qualifying rider pages | 4.93% | 3.04% |

All 368 decisions replayed. 133 requests survived both screens, 27 only the new and 16 only the old. The net increase is entirely multi-container. The exact paired overall test gives p=.126, so retain the gain as a result on this panel. The net gain in the 62 multi-container cases is promising. The targeted comparison found **all 184 pre-alignment cargo and equipment targets identical**, with booking values changing in 22. Actual released targets match exactly in only 70/133 pairs after alignment and other edits. Keep this distinction in comparisons.

The singleton band figure measures proximity, with room for a different level or total to supply a number. The separate [cargo reconstruction](r38-v83-review-20261226/semantics.md) found row gross and declared totals in 87 accepted bills versus 31 before. Their planned sums checked out. The published address proxy used only the first 24 normalized characters and no upper target length. Of its 88 new hits, 60 fail complete containment. With the full 36–64 character definition the result is 28/162 new, 10/158 old, **22/142 real**. A real gain survives the correction. The close rates still say little about ownership. See [party checks](r38-v83-review-20261226/parties.md) and [input replay](r38-v83-review-20261226/decode.md).

### What the pages themselves show

* **01** has a better organized top band and a credible separation between party, reference and route areas. A blank booking caption beside a populated bill number is also a useful hard negative. The real comparison has long cross-column declarations and a different relationship between its populated and empty areas.
* **02** brings the number out of the cargo area into its own field. It still fails the voyage text test. **12** improves title visibility and moves the document number up, yet fails an equipment check in both versions. Both are informative visual comparisons. Neither is in the new accepted set. Only 16 of the 20 V8.3 showcase covers are accepted. [Gallery selection](../scripts/build_flow_v8_stage3_dataset.py#L291) prioritizes multipage packets at first and happens before OCR acceptance.
* **03** has impressively compact equipment rows on its rider. The entries occupy a narrow run underneath several separate column heads and the document-number cell looks empty. The historical comparison also has five containers but its continuation carries prose and freight terms. A compact manifest and a continuation of declarations are different tasks.
* **08** demonstrates the improved combined marks/packages/description area followed by mass and volume. The exporter reference still shows a duplicated invoice cue. **14** shows that a cover without a prominent title or primary reference can still be accepted with later evidence.

I also checked defects outside the showcase. The [rendering audit](r38-v83-review-20261226/placement.md) links those pages. Strong examples and real failure cases coexist.

## 2. Is the form model now good enough?

The [compiler and checkpoint audit](r38-v83-review-20261226/ancestry.md) reproduced the training and validation artifacts. The V8.3 compiler restores most common V8.0 trees and preserves additional forms. Recompilation round trips all 3,389 pages. The 0.94868 cover IoU measures a reconstruction of supplied boxes. Sampling geometry from a topology is a much harder task.

The Stage 1 NLL of .9449 reproduced. V8.3 still ranks first on each of three fixed target sets. The paired group uncertainty intervals include zero. The first report’s conclusion that every geometry checkpoint wins on all three measures on V8.3 trees is incorrect even in the supplied matrix. V8.3's core IoU there peaks on V8.2 trees. The independent fixed-tree CPU comparison on 91 common covers and three seeds could not separate the three geometry checkpoints reliably. The Mode B count of 53.86 million is a raw product. At most 13.43 million pass even the tested subset of compatibility checks. This is potential combinatorial support, without evidence of corresponding sampled diversity.

**The clearest form-layer issue is selection.** Applying the actual [coherence predicate](../src/document_ocr/synthesis/flow_v8/packets.py#L497) to compiled real covers rejects 683/1,564 training and 49/94 validation layouts. Some judgments may be sensible. One rule rejects the number of originals or freight payable field when its bottom is less than the cargo top plus 1% of page height. That includes exact adjacency. On 11 of 22 validation covers with a verified earliest cargo boundary, a verified field triggers this rule within 0.001 page height of that boundary. These 11 come from three groups. This is a concrete reason to revise the rule. It is not a measured generated rejection rate. Retry exhaustion is counted, yet the last candidate proceeds and those counters are absent from the screen summary.

Review the staged versus effective legal, continuation and cover labels before any further form training. Also log the first and final form and every rejection cause. A model can learn a viable convention and still rarely show it downstream.

## 3. Where the realism gap remains

I reproduced the broad donor advantage from the newer review. Here all sources use **103 bills per draw**, with the same page/equipment supply across eight populations. The values are median percentages of real reference neighborhoods reached. [Methods, complete tables and sensitivity](r38-v83-review-20261226/inputs.md) explain the estimator. These percentages are not F1.

| What the extractor receives | V8.2 | V8.3 | Refreshed donor | Other historical real |
|---|---:|---:|---:|---:|
| Cover region order and token transitions | 52.43 | **58.25** | 64.08 | 78.64 |
| Cover token positions | 25.24 | **26.21** | 66.99 | 81.55 |
| Token shape with location and region role | 15.53 | **16.50** | 56.31 | 80.58 |
| Cover region dimensions | 51.46 | **50.49** | 50.49 | 75.73 |
| Full packet geometry | 44.66 | **36.89** | 55.34 | 74.76 |

**There is a large gap in what appears where.** The donor arm still covers 54.37% on cover shape after all 53 real anchors are removed. A model that sees the right number of regions can still see the wrong combinations of headings, values, fragments and neighboring information. Four findings narrow the work.

1. **The middle needs different text and structure.** Matching 98 pairs on description length and broad packet and equipment groups leaves a mean gap of 274 letters and digits at 50–75% height, despite essentially equal region counts. Long OCR regions account for more than the net shortfall. Recurring language outside matched target strings contributes substantially. Look at declaration spans, neighboring form text and where wrapping occurs. The [density study](r38-v83-review-20261226/density.md) rules out a simple shortage of description characters as the explanation.
2. **Small print is concentrated elsewhere.** The short-height token bin really is elevated at 4.49% versus 1.84%. The largest excess lies at the bottom, followed by the top. In the third quarter V8.3 has fewer such tokens than real. Removing that bin from both representations in a diagnostic closes most of the dimensions gap to C. Inspect long small type in headers and footers first. These data cannot identify a font-shrink mechanism on their own.
3. **Plan versus fit is measurable.** Of 58 requests for one page, 36 acquired a second page. Of 30 accepted one-page plans that overflowed, 26 had either no equipment or cover-only equipment mode. Instrument the first displaced fact and feasible alternative. Raising a one-page sampling knob or tightening all equipment rows cannot address this alone.
4. **Later pages confound the conclusion.** With all 133 common IDs, cover order reaches 84→99 real references but packet geometry reaches 66→49. The audit misclassifies 15/72 V8.3 legal backs as riders. It detects only eight of 26 long apparent real terms sheets. In a sensitivity check excluding these pages from both descriptors and recalculating the real radii, geometry moves 58→56. The difference depends strongly on the treatment of reverse sheets. V8.3 prints more, shorter terms pages. Real Val and Ext differ sharply. Judge actual continuation functionality separately.

**The language gap extends beyond generic legal wording.** A consignee prompt or a recurring administrative reference pattern identifies 124/160 V8.3 bills, 65/149 V8.2, zero of 149 real references and zero of 600 historical real training bills. In a carrier-grouped comparison using only short upper-cover lines and excluding common legal vocabulary, punctuation alone achieves .947 AUROC against real, versus .540 for a historical real control. See [text diagnostics](r38-v83-review-20261226/donors.md). These are cue and source diagnostics. Their impact on extraction must be tested with role and distractor controls.

The [scenario audit](r38-v83-review-20261226/policy.md) finds repeated port/location objects agree exactly in **44/82** V8.3 pairs compared with **90/92** real. The sampler independently draws spelling and country disclosure, even for the same place. This persists in Egypt and UAE subsets. Booking shapes improved, but 43/75 bills with no booking have a top booking cue versus 3/90 real. All eight real standalone left-middle bookings in that study belong to one carrier. Learn conditional conventions. Avoid imposing the observed Egyptian carrier mix on UAE deployment.

## 4. Accepted defects that warrant action

| Layer | Confirmed example or count | Required behavior |
|---|---|---|
| Fact sampling | All 12 accepted dangerous-goods scenarios replace the original commodity description. Five retain HS lists drawn from the previous source. Other examples combine implausible packages, cargo or equipment. | Choose a coherent underlying commodity and admissible packaging, equipment, measures and disclosures. Validate again after enrichment. |
| Enrichment | 101 says steel drums in both OCR and description but omits the material field. | If enrichment changes a schema-relevant fact, reconcile the label or decline the enrichment. |
| Local placement | 127 prints charges for 20-foot units against 40-foot equipment. Eight of 12 readable size-specific ocean rows conflict. 119 multiplies a lump sum by four. | Bind each charge to its own eligible units, basis and amount. |
| Document consistency | 162 contains contrary original-surrender instructions. 183 says two riders with only one present. | Choose compatible clauses even in tiny cells. Resolve references after final pagination. |
| Rendering | Dividers cross continuation text on 11 of 33 identified admitted covers. Four address fields suffer eight WinAnsi question-mark substitutions on three bills. | Check ink and dividers after composition. Prove glyph support before measuring, rendering and OCR. |
| OCR alignment | Four party values on three accepted bills lose short initial tokens visible in OCR. A one-token controlled correction restores all four. | Retain full owned OCR spans. Distinguish OCR errors from accidental truncation by alignment. |
| Policy | Two of 44 carrier-code targets have no SCAC heading on any page. | Require the explicit [§17.4 evidence](../BILL_OF_LADING_LABELING_REFERENCE_V2.md#174-document-type-carrier-identity--sealing-party). |

These are lower bounds from targeted tests. They overlap and cannot be summed into an error rate. Some are contradictions in context even where the target is transcribed accurately. The [cargo](r38-v83-review-20261226/semantics.md), [rendering](r38-v83-review-20261226/placement.md), [party](r38-v83-review-20261226/parties.md) and [reference audits](r38-v83-review-20261226/reader.md) provide the exact cases.

### Passing Gate-0 has a narrower meaning than reported

The 16 existing mutation results reproduce. I then checked errors outside the original denominators. **These are deliberate corruptions. They do not measure naturally occurring error frequency.**

| Deliberate error | Incorrect cases still accepted |
|---|---:|
| Use B/L for absent booking, no cue | 0/28 |
| Same error, recognized cue present | 46/46 |
| Swap fully disjoint booking and B/L | 0/46 |
| Swap a nested pair | 29/29 |
| Exchange distinct issue and shipped-on-board dates | 61/61 |
| Assign a competing invoice date to shipped-on-board | 35/35 |
| Exchange distinct notify and consignee addresses | 41/41 |
| Change an ordinary package to CASK with no CASK witness | 90/90 |
| Remove the first container's seal list | 124/124 |

The four missed nested quantity swaps also have a different explanation than the supplied validation report. The alternative count sits in a **separate total** 3.9–4.6 equipment-line heights below. A broad numeric window crosses the record boundary. The original targets in those four cases are supported. Conversely the gate rejects 36/36 tested valid `B/N` captions. Improve both precision and retention by binding actual occurrences to captions, owners, row scope and page role. Require independent checks for unexpected or omitted answers. Preserve legitimate repeated and equal values.

## 5. What to do next

**I recommend a controlled Clerk pilot alongside the deterministic corrections.** The independent work supports the later review's general direction and changes its attribution, test design and sequencing.

* **Correct facts, printing and proof first.** Keep the same request bank for reproducible failures. Where shipment or language policy changes invalidate a cached answer, bind it to a new input digest and regenerate only affected entries. Add frozen positives and negative variants for the concrete errors above. Correct the overbroad form predicate and expose spill and retry traces. Keep physical fit and evidence checks separate from distributional targets.
* **Start Clerk supervision with the data already present.** I joined the actual proposal and review records back to the compiled pages. There are **39,687 candidate entered-line memberships on 1,317 training covers** with agreement on a granted field role. There are 1,031 covers with evidence of this kind for both main parties. Yet the two readers match a complete nonempty cargo grouping on only 129 of 1,470 reviewed covers. Covers and riders together have **7,823 individually matching record groups**, including 2,022 container rows. These warrant local verification for training. Neither reader agreement nor the layout grants amount to a certified shipment-to-cell dataset.
* **Teach related decisions together.** Establish shared document conventions, a cell and anchor chooser, and a cargo composer that understands package hierarchy, totals and continued records. Let physical measurement constrain each choice and trigger replanning. Preserve partial labels. Compare a lightweight conditional empirical baseline with a learned scorer. Keep Flow fixed in this comparison. The [Clerk plan and supervision inventory](r38-v83-review-20261226/clerk.md) lists inputs, outputs, validation and a controlled experiment.
* **Require a fresh confirmation before KIE.** All 184 request seeds already occur in both historical C and D manifests. Among the 160 accepted, 148 IDs and 79 identical targets overlap C training. This panel is excellent for regression checks. It is unsuitable as an unseen KIE test. Compare fixed facts on fixed forms first, then cross observed and generated forms with current and revised Clerk. Report actual training exposure, failures, retention and input realism on fresh groups before the 1,488-document comparison.

### Where I differ from the latest recommendations

* The [794-pair donor test](r38-baseline-build-20261226/observations.md) used [V4-guided displacement](r38-baseline-build-20261226/placement.md) while preserving printed dimensions, order, text and page assignment. Its small median effect cannot allocate 95% of the V8.3 gap to Clerk. Selection, available capacity, representation, facts and Clerk interact.
* The later report's 32 divider crossings count exact phrase detections. Its [audit code](file:///C:/Users/David/.gemini/antigravity/brain/57a01362-72e2-4a5c-9010-f553fe9b17a0/scratch/deep_audit_v83_vs_donor_and_real.py) does not test a divider there. The raster test confirms a real problem with a narrower denominator. Likewise the ten covers with a backslash warrant review. Four real covers also have one. A character alone cannot prove an escaping defect.
* Treat the proposed fixed thresholds as exploratory goals. The donor comparator itself misses the proposed .720 source AUC, 66% dimension coverage and 30% single-page floor. The page mix changes the score. Perfect cover presence is inappropriate for allowed omissions or defensible later disclosures. Strict requirements belong on supported answers, intact text, physical feasibility and unbiased evaluation. Demonstrate held-out gains in several informative views and no new high-impact semantic regressions before treating a change as progress.
* Use the refreshed R34v2 arm as a strong comparison with its own deficiencies. It overfills some bands and has a different package distribution. Neither its high position score nor V8.3's visual appeal predicts an F1 margin. Only controlled training and real evaluation can establish a win over prior versions.

## Scope and reproducibility

This is an audit of the 26 December screen artifacts. The saved code was checked locally against the original screen outputs. The probes used CPU checkpoint inference, proposal and review joins, original rasters, saved Paddle observations, tokenization, counterfactual checks and small diagnostic source classifiers. No new KIE, Clerk or Flow training, OCR farm, paid calls, or production changes. The review does not certify fresh generation yield, live UAE performance, or historical superiority.

Private checkpoint root is `~/.local/share/documentparsing/checkpoints/r38-v83-review-20261226/`. The probes and logs are organized by `ancestry`, `decode`, `reader`, `parties`, `placement`, `semantics`, `donors`, `policy` and `root`. The gallery uses only existing local images and rectangle coordinates. The linked local inspection files are excluded from Git. The Markdown appendices give aggregate methods, source paths and limitations so the main conclusions can be audited without publishing real documents.
