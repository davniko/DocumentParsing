# R38 Stage C · What the topology model can control and what transfers to Flow

27–28 December 2026 · [Interactive comparison](r38-stage-c/compare.html) · [Paired synthetic covers](../artifacts/flow_v8/r38_stage_c_20261227/index.html) · [Development weights and loader details](../artifacts/flow_v8/r38_stage_c_20261227/development/README.md)

**Keep the two models separate. Use explicit field counts and the open-group depth as the topology development baseline. Keep the existing v8.3 geometry weights as the comparison point.** Tracking unfilled roles is useful for the first attempt but has a measurable cost in repeated optional fields. Local geometry pretraining improved placement given a real structure. Public → local → supervised training produced the smallest error on observed edges. Neither curriculum demonstrated a clear gain over direct training in the number of usable generated packets.

The two verified corrections are already made. The corrected C data are a separate training view and the packet gate now accepts adjacent columns. No new weights have replaced the release. The experiments establish a substantial gain in following an instruction about form size. The [render and OCR test](r38-stage-c/ocr.md) shows why the gain cannot yet be called higher overall quality or extractor performance.

This investigation follows [the Stage A/B implementation](r38-flow-ab-2026-12-27.md) and its [pretraining design](r38-ab-20261227/curriculum.md). The reference uses the released v8.3 topology and geometry checkpoints. The main question is which changes earn their way into a **blank form generator**. The extractor sees a filled form through OCR. That last distinction matters when interpreting every score below.

## What was measured

| Stage | What we give it | What we check | Evidence |
|---|---|---|---|
| Data | The archived source readings and B records | Actual cover labels, unresolved cases, duplicate prompts, table and style support | [Audit and C release](r38-stage-c/data.md) |
| Family transfer | Real held layouts and strictly disjoint prior fits | Table order, heading conventions, selector retrieval and support under unseen layouts | [Holdouts](r38-stage-c/families.md) |
| Structure | A bill prompt and random seed | Splits, groups, owners, requested number of fields and duplication before physical placement | [Topology experiments](r38-stage-c/topology.md) |
| Count sampling | Cover requirements and training frequency estimates | Which field totals are feasible or predictive | [Prior experiment](r38-stage-c/support.md) |
| Role uncertainty | Deliberately hidden verified roles | Which identities can be recovered, and the cost of assigning them to unrelated fields | [Role tests](r38-stage-c/latent.md) |
| Freight | Requests for small forms with a monetary table | Real versus generated compositions, column count and redraw interventions | [Freight diagnosis](r38-stage-c/freight.md) |
| Physical placement | Generated trees, locked Flow, common scenarios | Usable space, owner survival, retries, original and extra sheets | [Placement and physical checks](r38-stage-c/placement.md) |
| Model sharing | The same training examples and fixed paired random streams | Effects of sharing weights and changing the gradient balance | [Shared model](r38-stage-c/joint.md) |
| Simultaneous generation | Unknown tree and proportions, known sequence length | Whether a mixed categorical and continuous process can generate coherent trees and proportions | [Simultaneous model](r38-stage-c/mixed.md) |
| Public transfer | Anonymous fields from other documents | Coverage of bill substructures and suitability for training | [Source, exclusions and support](r38-stage-c/public.md) |
| Geometry | Real trees, then generated forms | Pretraining, placement errors, core fields, width evidence, variance, convergence | [Training and measurement](r38-stage-c/geometry.md) |

One topology request is a choice of cover style, density and freight state. The same 255 archived Mode A requests run under different model seeds. Thus 765 attempts per comparison means **255 requests, each repeated under three fits**. They are paired. The 144 stress prompts oversample combinations and are a separate panel. The 94 real validation fronts support reconstruction and privileged-input controls. The 45 other requests in the two original 150-packet campaigns use a different mode and do not enter the 255-request experiment. These denominators should never be combined. The original noisy images, shipments, empirical index and transcripts remain private.

## Two concrete defects

The first was in the **training prompt**. Some continuation sheets looked like covers and the model was conditioned as though they were primary bills. The rare sparse group was disproportionately affected. There were 1,636 cover prompts for 1,564 training fronts. Of the 40 extra sparse prompts, 39 had pair evidence for continuation. The [new release](../artifacts/flow_v8/dataset_r38_stage_c/manifest.json) repairs supported *proposals*, records uncertainty independently of V2 grants and sets aside unresolved rows. Of 3,389 starting pages, 3,300 are unchanged, 61 receive a different proposal and 28 remain in the audit trail outside training and validation. All designated fronts are byte-identical. There are now 3,188 training and 173 validation pages. The original release remains available as a control.

The second was in the **decision after geometry**. A route field to the *right* of a notify address could be rejected because it shared some vertical span with it. These are independent columns in many actual bills. The old condition even applied across a wide empty gutter. The repaired [packet check](../src/document_ocr/synthesis/flow_v8/packets.py) tests intersection in both dimensions, retaining a tight numerical tolerance and checks against genuine incursions from either direction. On the fixed 255 requests the unchanged release goes from 166 to 190 physical successes at the first draw. With two attempts, conserved requests matching the requested density rise from 163 to 171. This change explains why some *legitimate* sparse forms disappeared downstream of the model.

Neither repair addresses the case of a physically disjoint but unusably small field. Inspecting 15,527 named route fields in 4,684 printable draws found 20 requested captions missing. Four had insufficient width, 14 insufficient height for the selected layout and two failed horizontal scaling. Some shorter labels fit by placing text beside an entry. The correct inputs for this check include actual type, width, placement mode and neighboring content. A single normalized height threshold would cause new false rejections. [Detailed measurements](r38-stage-c/placement.md)

## Which change to topology matters?

A sparse form has at most 22 occupied fields. A medium one has 23–32. A dense one has at least 33. These are counts of printable areas. A single cargo area may contain many containers. Counting the containers or counting fields in the extractor JSON would answer a different question.

With an ordinary density label the model must remember both an intended size and how much of that size it has used. With explicit control we draw a total K within the requested density from cluster-weighted local training counts. The decoder sees K and the remaining number of fields on each step. An occupied but unnamed field counts. A gap does not. A second version also receives how many groups are still open. Closing one nested group and finishing the whole document have different consequences. All these inputs are computable at generation time. The separate real count test supplies the correct K to identify where knowing it is insufficient.

The following comparison fixes the training duration at 1,200 updates, uses corrected C in each arm, holds the geometry model fixed, and applies the same current three-block legal-prose policy during decoding. It does not force the root open or append areas. The 1,200-step checkpoint comparison is exploratory. The [topology report](r38-stage-c/topology.md) separately retains validation-selected checkpoints and trials without the prose constraint. There are actual bills with four or more distinct legal blocks. Three is a downstream operating constraint, with no basis for censoring legitimate source supervision.

| Outcome across 765 paired trials | Direct density | Count | Count and depth |
|---|---:|---:|---:|
| Valid tree, first attempt | 675 | 632 | 665 |
| Valid and requested density, first attempt | 478 | 607 | 664 |
| Valid and requested density, up to two attempts | 530 | 714 | 743 |
| Conserved after placement and filling, up to two attempts | 706 | 696 | 692 |
| Conserved and requested density | 498 | 675 | 692 |
| Also no additional sheets beyond plan | 368 | 473 | 494 |

The case for count control is strong. The *incremental* evidence for depth is weaker. With independent requests as bootstrap units and all three repetitions kept together, count plus depth beats direct by 25.36 percentage points on the conserved-and-sized outcome, with a 95% resampling interval from +20.65 to +30.07. Against count only the gain is 2.22 points with an interval from −.78 to +5.23. If useful output means any conserved packet irrespective of requested density, the direct arm still finishes ahead. Request compliance and semantic preservation both matter. The [placement study](r38-stage-c/placement.md) also checks named fields with actual printing evidence, extra pages and repeated structures. Its printed-line proxy cannot prove the text or the associated value is correct.

A second question is whether the requested combination is sufficiently represented in the first place. Only seven real training fronts are sparse with a freight grid. Their wider neighbors supply useful evidence. The generated grid sometimes resembles a wide six-column monetary band from much denser forms. Among 84 challenged replay cases where cargo was present but a freight owner was missing, 60 still had at least three remaining slots. Under a matched second seed, a complete redraw at the original K recovered 42 valid correctly sized trees. Keeping the emitted prefix through cargo recovered only 22. These comparisons involve related versions of the same model. The observed error depends on the earlier choices about the form. It can persist even with sufficient room in the field budget. [Redraw evidence](r38-stage-c/freight.md)

## Can one Flow model take over both jobs?

In principle a generator can predict categories and geometry together. [LayoutFlow](https://arxiv.org/abs/2403.18187) and [Discrete Flow Matching](https://arxiv.org/abs/2407.15595) informed the experiments. The present geometry representation needs to know which children share a parent to interpret the relative widths and heights. On B, 3,198 of 3,214 pages share their node count with some other page that has a different parent map. Revealing just the length still leaves the parent assignment unresolved.

We tested two different meanings of a unified model.

1. **Share the network while retaining two steps.** The model first emits a tree, then solves its conditional geometry. In the small paired trials, naively sharing the transformer matrices reduced correct known-role decisions from 33.52% to 22.34%. On all 60 measured training batches the geometry gradient was larger on the shared matrices. Equalizing the two directions restored role accuracy to 32.46%. Under two attempts, separate, directly shared and balanced models yielded respectively 58, 16 and 53 physically accepted density matches out of 765. Balancing recovered much of the loss while using 37.1% fewer parameters. That makes sharing a credible size experiment. It did not establish a quality advantage. [Model and gradient test](r38-stage-c/joint.md)
2. **Generate tree events and relative sizes in the same process.** A compact mixed model received even the true sequence length. Neither unconstrained decoding method yielded a valid tree in 432 stress samples. Adding length-aware grammar constraints produced 432 parseable trees, of which only 12 passed semantic, compartment and density checks together. A random network under the same grammar yielded 427 parseable outputs. On supplied trees the compact learned variants both lost to equal splitting on the unit-frame test. This limits what one can infer about scale from their scores. [Full test and limitations](r38-stage-c/mixed.md)

The small model tests use different sizes, noise processes and budgets from the primary topology comparisons. The absolute counts are incomparable across those studies. The measured result supports retaining the explicit tree and dedicated geometry stages. Even if the parameters are eventually shared, preserving the intermediate structure is valuable for enforcing ownership and attributing errors.

## Where our evidence is weakest

The [source audit](r38-stage-c/data.md) also exposed a limit on the scope of this work. Among 1,624 training prompts for later sheets, 463 have a different nonempty role in a second comparative reading. In 361 the disagreement is between hybrid and continuation. A hybrid can retain the header of a full bill while carrying a continuation in the body. The two readers can thus agree on what is visible and disagree on the name. There is also evidence for at least two freight columns on 448 secondary sheets under the common resolver, including 252 with terminal or corroborated evidence. The current generator asks for zero such columns on secondary sheets. I preserved these observations. Calling them all absent would introduce inaccurate labels. Supporting them in generation requires deciding which secondary sheets may own monetary entries and testing how they are filled. All crossed placement trials freeze this part of the system, so their conclusions concern the cover.

The validation set contains 94 covers but only 54 isolation groups. The [family challenge](r38-stage-c/families.md) refitted empirical conventions from the fitting side after removing linked sources and repeated artwork. Component-average freight order agreement fell from 100% on ordinary validation to 73% across the artwork rotations. First-neighbor heading style agreement fell from 65.9% to 44.8%. These are empirical-prior tests conditional on observed layouts. Removing families also changes fit size and available styles. The shift cannot be interpreted as the causal effect of leakage or as a measured neural transfer penalty.

The concentration is material. A single 902-front isolation component accounts for 172 of 176 recognizable six-track cargo orders and 540 of 590 centered captions. No training fronts are labeled borderless. The two validation examples under that label cannot establish generalization across this class. Sampling more form variants cannot create new independent evidence for an unobserved convention. The strongest challenge is to hold back the entire linked population and measure what remains supported. Preserve an explicit unsupported category in addition to the overall average.

## The intervention after the freight test

We trained a fourth arm for 1,200 updates under each of the same three seeds. Alongside count and depth it sees an explicit record of **which required owners are still outstanding** in the prefix. For instance, a request with a monetary table starts with an outstanding freight owner. Emitting an arbitrary anonymous field consumes a slot without assigning a name to that owner. This is a learned input. The sampler does not insert a missing field. The [state implementation and ablation](r38-stage-c/owners.md) describe the checks for leakage from the future and the censored targets.

| Fixed cap, same requests and weights for placement | Count and depth | Also outstanding owners |
|---|---:|---:|
| Valid and correctly sized tree on first draw | 664 | 708 |
| Conserved packet matching density, one attempt | 549 | 588 |
| Same on sparse requests with a freight grid | 43/87 | 63/87 |
| Conserved packet matching density, two attempts | 692 | 705 |
| Same on sparse requests with a freight grid | 70/87 | 77/87 |
| Also no additional sheets, all requests | 494 | 494 |
| Selected packets with repeated page counts actually printed | 28 | 48 |
| Two attempts under the stricter print utility test | 650 | 648 |

The first-try effect is +5.10 percentage points, paired interval +.78 to +9.41. After a retry the gain is +1.70 points with an interval of −1.18 to +4.58. There are both wins and losses. In the first-try sparse-grid panel, zeroing the learned projection after fitting dropped the corresponding topology score from 71 to three of 87. This is evidence that the trained model depends on the state. Removing an input the model expects is a distribution shift. The causal comparison for adding that state is the paired training experiment.

The [physical follow-up](r38-stage-c/placement-owners.md) found the extra page counts were generally correct copies. Only one of 1,564 training fronts had more than one named page slot. Supplying the model a list of mandatory roles helped it finish its primary business, but it can still spend leftover slots repeating optional fields. Restricting page counters after selection and testing another candidate *before* selection answer different questions. The stricter last row allows reselection among the two original attempts. It tests repeated printed page counts, prompt and entry evidence, and exact standalone attachment pointers. It is a sensitivity test. It is possible for a real document to rely on continuation evidence.

## What the public and local curricula taught Flow

There are two questions here. If we give the model the correct tree of a real form, does it learn sensible dimensions for the individual fields? When we let the generator choose the tree, does the trained geometry make more of the resulting bills work? It is possible to improve on the first question without improving on the second.

I used the [CommonForms training split](https://huggingface.co/datasets/jbarrow/CommonForms). Across 435,698 pages the [public conversion](r38-stage-c/public.md) retained 19,434 distinct source documents with fitting anonymous partitions and distinct geometric components. These observations locate writable regions. They give no evidence that one region means “port of loading” or that a group has a printed heading. Their trees contain exact counterparts for 824 of 915 small subdivisions with two or three occupied fields on our validation covers. For subdivisions with at least nine occupied fields the count is zero of 115. That explains why the experiment uses this resource for relative sizes within a given structure.

In an anonymous phase, the model learns how a row divides its width or a column divides its height among the children. It sees spacers and nesting. Names, style, table information and shipper-specific text cannot give away the answer. Full supervision then restores the maritime objectives. [The training appendix](r38-stage-c/geometry.md) covers the 27 short fits, nine alternatives, shuffled-label control, five long fits, solver checks, uncertainty, throughput and memory.

In the longer fits each public phase saw 12,800 distinct public forms. Each local phase saw 12,800 weighted draws from C, including 2,373 distinct pages. All five models had 8,000 final supervised updates. Restart controls spent the additional updates on normal maritime targets. I also kept the original v8.3 checkpoint for an operating comparison. The first two numeric columns below use 12 fresh draws per real front. The last two use two attempts on each of the 255 requests with **three fixed tree sources**. Here each row is one geometry fit. The earlier 765-trial topology tables use three fits per topology intervention with fixed geometry.

| Geometry | Overlap with real boxes ↑ | Measured side error ↓ | Conserved with requested density / 765 | Also only planned sheets |
|---|---:|---:|---:|---:|
| v8.3 | .22570 | .04352 | 626 | 455 |
| Direct | .22342 | .04277 | 637 | 460 |
| One supervised restart | .23129 | .04289 | 634 | 462 |
| Local → supervised | **.24646** | .04156 | 634 | 464 |
| Two supervised restarts | .23084 | .04289 | 632 | 461 |
| Public → local → supervised | .24060 | **.04057** | **638** | **466** |

Local raised average overlap by .02304 over direct, with a paired group interval from .00390 to .03945. It beat the restart control by .01517. Adding public pretraining to local changed overlap by −.00586 with an interval spanning −.02559 to +.01814. The public curriculum produced six more usable density matches than its restart control and one more than direct. On these results I would keep local as the simplest auxiliary objective and the public-first model as an alternative for measured wall placement. The data do not establish that the public phase improves final packets over local alone.

A second caution concerns **variation**. On a given real structure, standard deviation of sampled coordinates was .02158 for direct and about .0181 for either auxiliary approach. Even across different requests, matching the same selected trees and attempts, both auxiliary models had lower spread in layout features than direct on all three tree sources. The observation matters because our objective is a plausible population, including uncommon forms. It does not show which individual forms, if any, are missing or prove that direct covers the real distribution better. There was no clear advantage in the distribution-sensitive coordinate score over the matched restart controls. Full-length fits use one training seed each and the same 94 development fronts contributed to checkpoint selection.

## Do the gains reach the OCR input?

I ran the [full rendering, Paddle and training-evidence checks](r38-stage-c/ocr.md) on two panels. First, the repaired column gate recovered previously rejected candidates on 43 distinct requests. Of those candidates 30 passed after OCR. Five passed where the original selection failed and seven failed where the original selection passed. The false rejection was real. The choice of which valid candidate to print still matters.

Second, I selected 85 requests by a fixed digest before examining OCR, used a single first attempt and held v8.3 Flow fixed. The same shipment, edition and scan settings apply across topology models. Failures before printing count as failures. There is one fitted seed per intervention. This experiment isolates topology and does not rank the geometry curricula.

| Requirement, cumulative | Release | Count and depth | Also outstanding owners |
|---|---:|---:|---:|
| Printed | 64 | 52 | 60 |
| Accepted after OCR and evidence checks | **52** | 45 | 47 |
| Also correct density | 37 | 45 | **47** |
| Also only the pages originally planned | 26 | **32** | 27 |

The release gives the most accepted packets if any form size will do. Of its 52 accepted packets, 15 missed the requested size. Both controlled arms respected the request in every accepted case. On common renderable examples, only three requests passed for depth alone and two for release alone. Much of the difference lies in which requests reach printing. The one-seed panel does not establish a reliable net increase in OCR yield, and no extractor was trained.

[One generated example](../artifacts/flow_v8/r38_stage_c_20261227/Depth_fv8_990001_00014.png) illustrates the remaining issue. The same routing heading appears three times. The three generic routing regions already exist in the blank specification. An entry elsewhere doubles an on-board cue supplied by the form. Structural repetition, selection of static captions and entry of a value can each produce a similar-looking defect. The [paired gallery](../artifacts/flow_v8/r38_stage_c_20261227/index.html) shows successes and failures at native resolution. It deliberately samples outcomes and is unsuitable for estimating their frequencies.

## What to retain and what still needs to be established

1. **Use C for development and retain the corrected placement check.** The data repair removes a concrete source of wrong prompts. Selection still matters. For example, the C count model at its validation-selected checkpoint scores 624 joint successes against 613 on B under the original decoder. Changes in early stopping and learned weights prevent attributing the large controlled result to the dataset repair.
2. **Use count and depth as the reference for controlled generation.** The clearest gain came from knowing the field budget. The strongest reason to include depth in the next comparison is the improved control of completion and the planned-page results. Keep count alone and v8.3 as controls. The original checkpoint with both decoding constraints already reaches 206 of 255 joint outcomes versus 171 under the original decoder. It deserves to remain a comparison if the operating policy changes.
3. **Account for optional fields, multiplicity and neighbors before promoting owner state.** On the same supplied validation prompts the owner version reduced correct ordered sibling intersections from 653 to 601 out of 2,793. In the [role challenge](r38-stage-c/latent.md), requiring coverage where both ports actually existed raised correct joint identification from 60 to 123 of 144. Applying that logic to a missing owner increased erroneous assignments to known unrelated cells from 14 to 68 of 213. Treat a withheld identity as unknown. Do not assign arbitrary leftovers to mandatory fields, ban all repeated roles or rename duplicate headings at random. A useful next test would compare occurrence-specific identities and neighboring groups against the current coarse generic labels, using independently observed captions and positions. It needs real paired evidence of when two slots serve different purposes.
4. **Keep the separate geometry stage and compare against real variation.** Match request mix and count, then check widths, group sizes, placement of repeated fields, caption capacity, OCR and yield on families excluded from fitting. Report sparse-grid and unsupported cases separately. A broader public set with equally small widgets would increase sample count without necessarily addressing the missing multi-field support. The present results give no reason to prioritize that over improving supervision for repeated fields.
5. **Keep the release weights available for synthesis.** The experiments support better control of individual design decisions. They do not certify near-indistinguishable blank forms, an improvement in unconstrained training yield, generalization to new issuers or a gain over R34v2 in real KIE. None of the development models substitutes for a matched extractor comparison.

## Verification and artifacts

* [The C build](r38-stage-c/data.md) reproduced its four files byte for byte. Historical training views and released weights remain intact. [Seventeen local development weights](../artifacts/flow_v8/r38_stage_c_20261227/development/manifest.json) were checked by hash and strict CPU loading. They comprise four topology alternatives under three seeds and five geometry fits. Experimental topology requires its own loader and state calculation. Copying a file over the production checkpoint would be incorrect.
* The only operational geometry acceptance change in this work is the [notify and route test](../src/document_ocr/synthesis/flow_v8/packets.py). Median gate time on the same 836 covers was 39.07 μs before and 37.88 μs after over 12 timed passes, with overlapping quartiles and shared process peak RSS of 609,336 KiB. The [trainer](../src/document_ocr/synthesis/flow_v8/trainer.py) accepts optional strictly matched initialization. The ordinary path reproduced all compared training tensors in the seeded CPU regression. The other model changes are experimental. The parallel Clerk implementation was left alone.
* The final CPU regression run passed **925 tests** in 94.89 s. Elapsed process time was 96.90 s and peak RSS 1,223,960 KiB. Scope includes both Flow v8 test locations, R35 bill and linguistic checks, the R37 policy, acceptance, language, evidence and quality checks, R38 baseline validation and large-carrier profiles. GPU fitting and actual OCR were separate live probes. Browser checks exercised all eight control combinations at two widths and decoded all 66 gallery images.
* Several jobs were restarted during contention. One Python process exited with a segmentation fault during the double-restart placement control. The underlying fault remains unexplained. I isolated that run, repeated the entire placement job twice from the same checkpoint and checked all three raw output files byte for byte between the successful jobs. The one completed raw file from the interrupted run also matched. Every parsed measurement agreed. Timing and memory logs naturally differ. An unordered set could vary the order of strata in the printed summary. [Sorting those groups](../scripts/flow_v8_stage_c_placement.py) made the serialized digest identical under two Python hash seeds. Both matched the original parsed results. Median summary and serialization times across 12 paired passes per process were 53.28 → 51.31 ms and 52.86 → 52.86 ms. Process peaks were 829,696 and 829,068 KiB including both modules and the reference.
* The linked JSON files are aggregate study evidence. The synthetic gallery and trained weights are local under the ignored artifact directory. The private archive at `~/.local/share/documentparsing/checkpoints/r38-stage-c` holds the run manifests, timing logs, intermediate weights and matched replay records. Reproduction commands, hashes, source references and limits of each pilot are in the individual appendices.
