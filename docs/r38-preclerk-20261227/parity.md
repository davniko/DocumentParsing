# What v8.3 learns before the Clerk

I traced one source page through both training interfaces and the production topology-to-geometry transition, then repeated the comparison for all 3,389 compiled pages. I also ran the frozen full multipage Flow model on the 94 held-out covers and compared the reported categorical accuracies against a simple lookup using only the supplied structural role. I used the compiled generator splits, CPU and local checkpoints. I did no training, OCR, API work or protected extractor evaluation.

**Two findings change how I would interpret the system.** The model benefits from learning geometry and borders. Its near-perfect static chrome score can already be achieved by looking up the role supplied to it. Separately, even an exact reconstruction of most training trees cannot pass the current production grammar. This limits the conclusions one can draw from novelty, reachability and oracle-tree accuracy before studying the Clerk.

## 1. Distinguish serialization, possible generation and usable fields

[Stage 1 training](../../src/document_ocr/synthesis/flow_v8/topo_lm.py#L146) masks the five prompt tokens, padding, unknown column counts and unknown leaf roles from target loss. Unknown tokens **remain in the input** for predicting the rest of the tree. The [training-time reachability proof](../../scripts/train_flow_v8_stage1.py#L158) checks [syntax](../../src/document_ocr/synthesis/flow_v8/grammar.py#L594). The [actual decoder](../../src/document_ocr/synthesis/flow_v8/topo_lm.py#L348) enables a [stricter policy](../../src/document_ocr/synthesis/flow_v8/grammar.py#L424). It disallows unknowns, requires 2–7 cargo columns on covers, bounds multiplicities and imposes freight and vessel constraints. The [packet generator](../../src/document_ocr/synthesis/flow_v8/packets.py#L493) also requires both ports, both main parties, a notify field, bill number and cargo canvas, and limits legal prose repetitions.

I replayed each exact encoded sequence using its own controls. Rows describe nested tests on the same sequences.

| Exact recorded sequence | Training covers | Validation covers |
|---|---:|---:|
| Serialized covers | 1,564 | 94 |
| No unknown role anywhere | 256 | 12 |
| No unknown role or unknown column count | 201 | 9 |
| Accepted by generation FSM | 166 | 8 |
| Also passes topology and packet field checks | 161 | 8 |

The first disallowed token on training covers was the cargo count on 185, freight count on 191, unknown role on 936 and a known leaf on 86. These are mutually exclusive first failures. Across the complete trees, 279 violate at least one generation multiplicity cap. The frequent cases include multiple logo regions on 121, multiple carrier header regions on 79, cargo headers on 38 and cargo canvases on 28. Some represent reader fragments or legitimate repetitions. Lifting caps blindly would preserve both. Where only an unknown count blocks the stream, allowing a legal positive count for that unknown in a diagnostic raises the final 161 to 185. This test never assigns that count to data. It establishes how little changing just count availability would recover.

All 1,564 training covers still provide supervision. A page with one uncertain cell still teaches most of the cuts and content relationships. The 3,457 unknown roles among 46,085 cover leaves touch 1,308 covers, or 84.4% of training probability conditional on staged covers under cluster weighting. Out of 116,920 unmasked target tokens on training covers, 50,687 follow an earlier unknown leaf and 65,313 follow an unknown leaf or count. The latter is 55.9%, rising to 5,383/7,856 on validation covers. The sequence model receives privileged information about uncertainty patterns it cannot reproduce when sampling. That is a measurable shift in training contexts. The effect on downstream KIE remains unmeasured.

[Novelty signatures](../../src/document_ocr/synthesis/flow_v8/grammar.py#L707) include leaf roles but omit the count header. There are 1,513 unique role-bearing cover signatures, only 242 with no unknown roles. Only 172 distinct signatures survived the packet test allowing replacement of unknown counts. Generated known-role pages cannot reproduce any signature containing an unknown. This mechanically limits comparison opportunities. However, the validation covers also had **zero** exact matches to training after replacing every role by the same marker and retaining split axes, child order and spacers. Real variety is substantial. Report exact, role-blind and uncertainty-aware nearest distances alongside motif frequencies, reuse and functional validity.

## 2. What the geometry model receives

The [training packer](../../src/document_ocr/synthesis/flow_v8/trainer.py#L305) and [sampling packer](../../src/document_ocr/synthesis/flow_v8/trainer.py#L554) agree exactly on every active tree input in the compiled-record round trip. After removing padding I observed **zero** page mismatches in node kind, structural role, parent, sibling position, depth, mask, pairwise relationship IDs, the 12 subtree features, effective page role and both active table slot masks. Maximum sibling index was 22 and maximum depth 7, within the learned 32 and 12 entry tables. There is no evidence here of a permuted leaf index or clipped training tree.

The [12 subtree features](../../src/document_ocr/synthesis/flow_v8/trainer.py#L107) describe log leaf count, fraction of page leaves, structural height, six role-family presence bits, split direction and spacer status. [Flow](../../src/document_ocr/synthesis/flow_v8/flow_model.py#L365) also sees role and positional embeddings, current and self-conditioned geometry, and structural pair bias. It does not receive shipment text, its measured width, amount of cargo, line-count targets, issuer identity, preceding-page geometry or a shared packet style latent. The density prompt reaches it through topology. The page request can depend on shipment facts upstream. [Packet assembly](../../src/document_ocr/synthesis/flow_v8/packets.py#L1054) replaces secondary page aspect with cover aspect after sampling. Visually coupled continuation design must therefore come from shared controls and downstream assembly, unless a new conditioning path is added.

### Controls differ even with the original tree held fixed

| Training record through Stage 1 codec then Stage 2 inference packer, compared with Stage 2 training | F | R | L | Validation F |
|---|---:|---:|---:|---:|
| Pages | 1,564 | 1,232 | 418 | 94 |
| Changed form style ID | 769 | 1,153 | 365 | 55 |
| Changed freight presence ID | 760 | 860 | 348 | 45 |
| Changed freight count ID | 782 | 723 | 364 | 53 |
| Changed cargo count ID | 0 | 16 | 91 | 0 |
| At least one change | 1,193 | 1,205 | 384 | 76 |

The two models use different evidence policies. The [Stage 1 encoder](../../src/document_ocr/synthesis/flow_v8/grammar.py#L222) fills missing style and presence controls from proposals. Flow training uses only V2 controls, assigning null elsewhere, then independently drops 10% of each during training. Sampling normally supplies explicit requests. Also, the inference packer maps missing freight count to absence while the trainer distinguishes missing from certified zero. For cargo it maps missing legal counts to absence, but an explicit zero on a nonlegal page to null. The exact slot masks match despite these embedding differences. The counts above isolate this boundary on teacher-supplied topologies. They do not measure error rates of actual generated pages.

On the 1,564 training covers, 768 have a certified full-ruled style, 27 semi-ruled and zero borderless. Of 601 covers with both controls, 348 were fully ruled with a grid and 230 fully ruled without, 22 semi-ruled without, **one** semi-ruled with. Even after including the additional 55 staged riders and 17 staged legal sheets whose effective role was cover, no certified borderless cover appears. Four have a Stage 1 borderless proposal. Staged and effective roles differ and must be reconciled separately. [Default cover requests](../../src/document_ocr/synthesis/flow_v8/packets.py#L378) draw 74%, 22% and 4% across the three styles. Other screens can supply different controls. Borderless behavior is partly forced by suppressing the region borders after prediction. A visually plausible output for this setting is extrapolation plus rendering policy.

Secondary sheets also have a support mismatch. Of 643 effective training continuations, 153 have certified freight present. Production [always requests no freight and sparse density](../../src/document_ocr/synthesis/flow_v8/packets.py#L758) on secondaries and the LM policy forces their freight count to zero. Only 11 continuations have the Stage 1 prompt full ruled, no grid and sparse. Among 787 effective hybrid riders, 245 use full ruled, no grid and dense, compared with 33 full ruled, no grid and sparse. Resolve what is true monetary continuation, a prompt panel or a role-label issue before altering that rule.

## 3. Where observations stop and assumptions enter the targets

[Role provenance](../../src/document_ocr/synthesis/flow_v8/schema.py#L179) on training cover leaves breaks down into 24,616 V2 grants, 15,662 corroborated proposal roles, 3,301 conflicts and 2,506 unverified. Missing roles and conflicts use the unknown category. The [loss](../../src/document_ocr/synthesis/flow_v8/flow_model.py#L657) supervises all 46,085 resolved training cover leaves geometrically. Only 24,219 have four V2 box coordinates. This is a legitimate dense partition objective if explicitly described as such. Contrary to the source comment, the direct leaf L1 term contains no per-side V2 mask or extra verified-side weight. It averages all four coordinates using a leaf mask and time weight. The [geometry evaluator](../../src/document_ocr/synthesis/flow_v8/trainer.py#L660) also compares against the resolved tree.

### Table count and geometry objectives disagree about uncertainty

| On 1,564 training covers | Cargo | Freight |
|---|---:|---:|
| Exact counts including known absence | 145 | 168 |
| Of which verified zeros | 0 | 78 |
| Lower bounds used as a single LM count target | 383 | 106 |
| Proposal count used as a single LM count target | 851 | 508 |
| Other zeros from freight presence policy | 0 | 566 |
| Unknown count masked by LM | 185 | 216 |
| Active column tracks for Flow | 1,379 | 704 |
| All interior cuts available at selected K | 348 | 164 |
| Above, but terminal count itself not exact | 273 | 93 |
| Partial tracks with zero CLR endpoint | 1,031 | 540 |
| Partial tracks lacking any point or interval dimension | 200 | 109 |
| Partial tracks whose equal widths violate a recorded point or interval | 804 | 399 |

The [LM count resolver](../../src/document_ocr/synthesis/flow_v8/grammar.py#L163) accepts any in-range proposal after exact, policy and lower-bound checks. It does not check the corroboration mentioned in its comment. A lower bound m becomes the supervised class m. The [Flow packer](../../src/document_ocr/synthesis/flow_v8/trainer.py#L177) likewise uses m as active K, including the case where every interior cut for that provisional K is supplied. The separate [Flow count loss](../../src/document_ocr/synthesis/flow_v8/table_codec.py#L145) correctly sums probability from m upwards. However it receives the count embedding selected from the answer and an active mask tied to K. In the [blueprint constructor](../../src/document_ocr/synthesis/flow_v8/trainer.py#L1150), K comes from the topology. Neither Flow count logit tensor selects K. A high count-head accuracy would not validate deployed count inference.

For partial tracks the loss masks direct CLR velocity. The [flow interpolant](../../src/document_ocr/synthesis/flow_v8/flow_model.py#L568) still heads toward an all-zero CLR vector, i.e. equal widths, because that is the packed state when a complete track is unavailable. The point and interval objectives are active on available entries. For example, as t approaches 1 the estimated endpoint is the interpolated state plus (1−t) times predicted velocity. An equal-width endpoint outside a witnessed interval requires a correction that grows like 1/(1−t). Times stop at 0.999. The 804/399 counts test the actual endpoint against active intervals or a point tolerance of 0.0001 of owner width. This identifies an inconsistent target path. Direct velocity MSE stays masked, and deployed tables can still have unequal widths. The inset state also defaults to zero on 851 active cargo and 508 active freight tracks without inset supervision. I found zero divider labels beyond the selected active slots.

Use a separately justified terminal-count target for Stage 1. Preserve censoring in the deployed predictor, sampling a legal completion given known constraints. For partially measured geometry, either sample feasible completions from a fitted distribution respecting every cut and interval or separate partial constraint prediction from the flow on complete tracks. Run held-out masking tests on fully known tables and artificially censor them before choosing between those designs. Require correct terminal count, observed cut preservation and plausible unseen width distribution. Do not assign new hard labels simply to fill endpoint tensors.

## 4. What the learned heads add beyond the supplied role

I counted each target by supplied structural role on **all training pages**, by role and side for borders, and used its most frequent value for each corresponding masked validation cover target. Ties use first-seen training order. No category needed a missing-key fallback. The validation counts match the full-run report where published.

| Held-out cover head | Labels | Global majority, by side for borders | Role majority | Frozen v8.3 report |
|---|---:|---:|---:|---:|
| Static chrome | 853 | 87.22% | 99.88% | 99.77% |
| Caption placement | 699 | 90.84% | 95.85% | 96.71% |
| Region kind | 1,267 | 29.36% | 93.84% | 96.37% |
| Borders | 3,285 | 71.45% | 73.00% | 87.85% |

The lookup misses one chrome target. There are only two chrome-none, two placement-none and three freight-table kind targets in these masks. The [validation implementation](../../src/document_ocr/synthesis/flow_v8/trainer.py#L823) uses the **first** seed for these discrete metrics, dividers and table cuts, averaging geometry over three. The reported table cut L1 of 0.07116 rests on 19 cargo and six freight point labels. The geometry result provides independent value over conditional medians (0.22849 vs 0.14271 all-leaf IoU and 0.52647 vs 0.36268 core IoU). In contrast, equal shares already obtain 0.84403 overall contact F1 vs 0.85746 learned, given the correct tree.

[Blueprint decoding](../../src/document_ocr/synthesis/flow_v8/trainer.py#L1065) uses the aspect, frame, resolved boxes, borders, region kind, caption placement, chrome, caption height, cut, inset, divider and sidebar predictions. Their effect varies.

- Physical boundary solving and vertical band repair intervene before constructing regions. Borderless mode forcibly removes region borders. The freight owner and plan depend on the predicted kind and topology controls.
- Region heads use threshold or argmax decisions. Rotated sidebar placement on a normal region is coerced to above and height clipped. In the [existing R35 field path](../../src/document_ocr/synthesis/flow_v8/clerk.py#L5213), static chrome predominantly gates caption presence, placement can request beside or suppress a caption, and typography, role, available space and stationery affect final delivery. The different nonempty chrome classes do not automatically generate distinct phrases. Table function assignment and [delivery](../../src/document_ocr/synthesis/flow_v8/table_delivery.py#L343) further modify the proposals.
- Training uses the first sidebar per page and a single side/span prediction. There are 371 training-cover sidebar overlays on 288 pages. That representation cannot reproduce all 371 independently. There is no separate predicted stamp overlay head.
- The [Stage 2 demonstration](../../scripts/train_flow_v8_stage2.py#L343) renders generated topologies using the demonstration shipment path. The current R35 builder is a separate consumer. A correct head, a delivered physical feature and a visible OCR feature deserve separate measurements.

## 5. Frozen paired control experiment

For all 94 validation covers I kept the original decoded tree, active column masks, frozen full multipage checkpoint and Gaussian seed fixed. I ran [the sampler](../../src/document_ocr/synthesis/flow_v8/flow_model.py#L820) for 24 steps with training controls, then with the corresponding controls from the Stage 1 codec and inference packer. Both tensors were padded to 98 nodes, using the same shape and CPU generator for each pair. The three seeds were 0, 1 and 2. Inputs differed on 76 pages. I measured raw boxes before physical repairs and compared against the same compiled target for each pair. CPU noise and batch padding differ from the historical GPU report, so the valid contrast is within each pair.

| Seed | All-leaf IoU training controls | Codec controls | Core IoU training controls | Codec controls | Mean absolute page IoU change on 76 | Pages improved on 76 |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.2304 | 0.2278 | 0.5256 | 0.5147 | 0.0690 | 38 |
| 1 | 0.2499 | 0.2396 | 0.5483 | 0.5341 | 0.0673 | 33 |
| 2 | 0.2287 | 0.2381 | 0.5145 | 0.5136 | 0.0595 | 37 |

On the 18 unchanged controls, maximum coordinate difference was zero. On the other 76, the mean absolute coordinate movement was 0.0250 on a unit page axis, averaged across seeds and weighted by leaf count. Mean all-leaf IoU over three seeds went from 0.2363 to 0.2352. Thus conditioning measurably moves individual layouts. The net effect on this metric is much smaller. This experiment changes multiple controls together and cannot isolate one causal embedding, establish that a random alternative form is worse, or quantify downstream performance.

On the same raw samples, cargo cuts fell within observed heading gaps 355/582 times with training controls and 349/582 with codec controls. Freight yielded 197/450 and 198/450. These are repeated measurements of 194 and 150 intervals. They provide a useful complement to the 25 exact cut measurements but are neither independent trials nor exact wall labels.

## 6. Implications for pretraining and the next comparison

The existing topology and geometry checkpoints are useful controls. Pretraining on generic page boxes would share at most the structural and continuously normalized geometry components unless it supplies the same ordered splits, spacers, sibling groups, page/frame normalization and conditioning semantics. Axis choice and sibling count define the meaning of the velocity itself. A text model checkpoint likewise does not bring the learned meaning of these DSL tokens or the tree attention bias. The eight-layer geometry model uses centered sibling and table velocities, relations and role-family features. One can transfer common structural blocks with a deliberate feature mapping. For unrelated role and table vocabularies, use separately initialized domain heads and embeddings. Do not equate compatible tensor shapes with transferable semantics.

A more direct experiment would pretrain on structurally verified partitions, withhold or perturb role observations, and learn to complete unresolved groups using the **same accessible inputs at deployment**. Evaluate reconstruction of withheld cells and exact role/geometry associations on document-family-held-out B/Ls. Keep uncertain material for observed structural losses. Teach uncertainty handling explicitly instead of treating a forbidden token as routinely available context. Compare current weights, random initialization and transferred structural weights at equal target training budget, also reporting total compute. Check raw and physically repaired cuts, unsupported prompt cells, per-role border and placement performance over the lookup, table gaps, diversity within each valid role and downstream capacity. Pretraining cannot by itself add a second sidebar output, change deployed K selection, or condition on a missing sequence of sibling pages. No transfer or extractor gain is established here.

### Reproduction notes

The private audit directory contains `parity.py` (two packers, active masks, production FSM, label counts), `support.py` (controls and teacher-forced histories), `signatures.py` (structural comparisons and count feasibility), `bases.py` (majorities) and `sim.py` (paired frozen replay) with aggregate logs. Run from repository root with root and src on PYTHONPATH and CPU torch. Inputs under artifacts/flow_v8 were dataset_r38_v8_3, stage1_topo_lm_v8_3 and stage2_flow_dit_v8_3. SHA-256 prefixes for the dataset manifest, topology checkpoint and full multipage checkpoint were `b3d3c8314c2b`, `facd32093902` and `547dfc4549ac`. All split counts use staged cover F unless labeled effective. Model evaluation numbers attributed to the report come from stage2_gate_report.json, full multipage evaluation, alongside equal-shares and conditional-median baselines. The replay uses the current source against those frozen inputs, with no assertion of historical byte-identical training code.
