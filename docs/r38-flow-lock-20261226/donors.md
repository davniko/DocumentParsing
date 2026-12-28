# Blank form diversity, source reuse and the selection process

## What the distributions actually show

The same opening recurs often in generated documents. It also recurs legitimately in the corpus. Two opposite mistakes would be to conclude that the model never reuses a training layout or that every recurrence of the same top strip represents copying a document. The relevant unit for a form generator is a combination of roles, structural relationships and geometry under the requested conditions. These measurements concern blank forms. They cannot establish whether the final OCR has realistic content or whether a particular recurrence will hurt extraction.

I compared the certification report and its two scratch programs, `audit_flow_v83_diversity_and_spacers.py` and `audit_flow_v83_blank_form_certification.py`, to the current compiler, packet sampler, Stage 1 gate, frozen network logits and follow-up samples. All counts below use covers. A training cover is a staged `F` unless explicitly called an effective cover. Each checkpoint is compared with its own training archive.

### Two corrections to the certification numbers

**The original equality test is nearly blind to copies.** Its full-page signature is a tuple of region roles in the order stored in a blueprint. [The compiled renderer](../../src/document_ocr/synthesis/flow_v8/renderer.py#L930) iterates original record leaves. [Flow reconstruction](../../src/document_ocr/synthesis/flow_v8/trainer.py#L1085) emits leaves in split-tree traversal order. The renderer can also display a proposed role where [the training grammar](../../src/document_ocr/synthesis/flow_v8/grammar.py#L262) uses a structurally unknown cell. I decoded each record through the actual token codec, verified every flattened leaf index was used exactly once and compared the two inventories in a common traversal order.

A positive control used all 1,564 V8.3 training covers against themselves. After changing order alone, only 5 still matched their own original tuple and only 19 matched any tuple in the original inventory. Using the structural roles in tree order as well dropped those counts to 0 and 2. Nearly every copied training form could evade the original statistic.

The first 100 controls of the report-seed replay reproduce 86 distinct full role sequences, zero hits under the original convention and 32 occurrences in the five most frequent upper signatures. With traversal aligned, 16/100 sequences match a training cover using displayed roles and 16/100 using structural roles. Twelve match the stronger whole-tree signature with every split, spacer and structural role. Fifteen have a matching split/spacer pattern if unknown training roles can match a generated role. These are counts of generated rows with at least one match. A match does not require the same size, table counts or coordinates.

**The reported 22% combines two different 11% signatures.** The top statistic uses cells whose upper edge is above 45% of page height, in tuple order. The two leaders tie at 11 each on those 100, comprising five and eight different full trees respectively. On the common structural traversal, they are also the two top training tuples, with 140 and 91 covers. Their combined real reference is 231/1,564 or 14.8%. They span nine and twenty compiler visual clusters respectively. The 140 alone span 118 split groups, one isolation group and 108 whole trees. An isolation group keeps related observations together. It does not by itself identify a single carrier.

Real Val has zero occurrences of either tuple among 94 covers. Its own most frequent and five most frequent structural tuples account for 4 and 12 rows, changing from 2 and 10 using the original inventory order. This evaluation population is intentionally separated by group. Its marginal maximum alone is a poor target for production traffic.

### Which layer concentrates the output

The following two signatures are fixed from the training inventory before reporting any generated cohort. A hit means either of those exact upper role sequences. The geometry check is [the current cover guard](../../src/document_ocr/synthesis/flow_v8/packets.py#L497). The first attempt here is already past topology validity and compartment selection. It is before geometry retries. The guard applied to compiled real covers is a diagnostic counterfactual.

| Cohort | Hits on initial panel | Hits among covers passing coherence on that attempt |
|---|---:|---:|
| V8.3 train | 231/1,564 (14.8%) | 231/863 (26.8%) |
| V8.0 train | 230/1,504 (15.3%) | 230/827 (27.8%) |
| Report seed, V8.3 A | 37/200 (18.5%) | 37/113 (32.7%) |
| Fresh V8.3 A | 37/256 (14.5%) | 37/147 (25.2%) |
| Fresh V8.3 A topology with V8.0 geometry | 36/256 | 36/146 |
| Fresh V8.0 A | 16/256 (6.3%) | 16/160 (10.0%) |
| Fresh V8.0 A topology with V8.3 geometry | 16/256 | 16/169 |
| Fresh V8.3 B | 11/256 (4.3%) | 9/232 (3.9%) |

A substantial portion of the disparity already exists in topology choices. Swapping geometry checkpoints on the same topologies barely moves these counts. On both real and synthetic Mode A pages the coherence check preferentially retains the two signatures. For example, 100% of the 231 real hits survive versus 632/1,333 of the other covers. Dropping every failed page from an audit would amplify the apparent difference. Actual retries keep the original style, density and grid request, so measuring them separately is essential.

[Production resamples both topology and geometry](../../src/document_ocr/synthesis/flow_v8/packets.py#L785). On the 200 report controls, the number still failing went from 87 through 43, 25, 14, 6, 3 and 3. The last three are included in the returned batch with an exhaustion counter. The two fixed upper signatures rose to 43/200 (24 + 19). Exactly 43/197 would remain if exhausted pages were held out. The most frequent **individual** upper signature went from 10% to 12%, while the five most frequent together fell from 28% to 26%.

### How much memorization is present

I ran the [Stage 1 evaluator](../../scripts/train_flow_v8_stage1.py#L46) against each checkpoint's own training trees. The distinct unseen count is the size of the set of whole generated trees absent from training, divided by all requested rows in these successful panels. A repeat among generated trees consumes another row of the budget. The last column requires at least one matching nontrivial subtree containing five or more leaves.

| Panel | Rows | Whole-tree hits in train | Distinct unseen trees | Pages with reused subtree |
|---|---:|---:|---:|---:|
| V8.0 A stored training report | 200 | 5 | 192 (96%) | 38.5% |
| V8.3 A stored training report | 200 | 9 | 190 (95%) | 48.5% |
| V8.3 A report controls, first attempt | 200 | 20 | 174 (87%) | 53% |
| V8.3 A report controls, after retries | 200 | 23 | 169 (84.5%) | 62% |
| Fresh V8.0 A | 256 | 4 | 251 (98.0%) | 40.6% |
| Fresh V8.3 A | 256 | 14 | 241 (94.1%) | 49.2% |
| Fresh V8.3 B | 256 | 0 | 255 (99.6%) | 94.1% |

This reconciles apparently conflicting pass and fail results. The [training-time audit](../../scripts/train_flow_v8_stage1.py#L235) cycles through styles at 50/25/25, grid on and off, and approximately equal density classes. It uses a different seed panel, defaults to temperature and nucleus probability 0.95/0.95, allows twelve inner attempts and does not apply the later packet checks. The report controls draw 74/22/4 styles and 24/52/24 density, grid with probability 0.48. [The packet sampler](../../src/document_ocr/synthesis/flow_v8/packets.py#L581) uses 0.92/0.95 and the topology-level compartment check before Flow. Its outer 32-try compartment loop can also terminate early if [one inner call fails after eight tries](../../src/document_ocr/synthesis/flow_v8/topo_lm.py#L408).

The [95% distinct-unseen threshold](../../scripts/train_flow_v8_stage1.py#L358) is sensitive to which 200 rows are measured. Fresh V8.3 A passed on the first 200 (192 distinct unseen). Among 1,000 random subsets of size 200 without replacement from that same 256, the median was 188, central 95% range 186–192, with 227 passes. Fresh V8.0 A had 1,000 passes. These are sensitivity checks on overlapping subsets of one panel. Independent replication needs additional fixed seeds.

**Did those tree hits copy the entire geometry?** Within exact whole-tree matches I paired cells by tree order. For each generated row I minimized mean absolute normalized edge error across matching training pages and separately minimized the largest edge discrepancy. On the 23 post-retry matches the median nearest mean error was 2.01% of page width or height. Even the closest maximum-error match differed on at least one edge by 4.09%. Fresh V8.3 A had 14 matches, median nearest mean 1.94%, minimum maximum error 3.00%. Exact reuse of a role tree is demonstrated. A literal clone of the measured coordinates was absent. Near-copy privacy, visually indistinguishable forms and text reuse each need a different test.

### A direct Stage 1 test independent of Flow

I selected an opening seen frequently in exploratory outputs. It begins with a vertical split containing a horizontal row of a logo, document title and a vertical stack starting with SCAC and B/L number. The seven tree tokens are `OPEN_V OPEN_H LEAF:brand_logo LEAF:document_title OPEN_V LEAF:scac_code LEAF:bl_number`. This is a prefix. It covers both dominant variants and additional forms, and some examples of the two dominant role sequences have a different split prefix.

I scored the opening by teacher forcing on CPU using the frozen models. For each of 18 style × grid × density requests I enumerated all legal pairs of column counts, yielding 378 complete prefixes. At every step I restricted logits to the actual legal token set and applied [the sampler's temperature, sorted nucleus cutoff and renormalization](../../src/document_ocr/synthesis/flow_v8/topo_lm.py#L364). The probability of each path includes the two count tokens. I verified the count-pair probabilities sum to one per request, then summed the opening probabilities under the report's request mixture. These probabilities are conditional on that mixture, before any completed-tree checking or Flow call. They describe the frozen checkpoints to numerical precision and do not require inferring a rare event from sample counts.

| Checkpoint | Opening probability at 0.92/0.95 | Temperature 1, no nucleus cutoff | Probability at 0.92/0.95 for full ruled, grid, medium only |
|---|---:|---:|---:|
| V8.0 | 7.35% | 5.46% | 25.27% |
| V8.1 | 3.43% | 2.6% | 12.41% |
| V8.2 | 5.58% | 4.2% | 17.69% |
| V8.3 | 13.76% | 10.76% | 40.49% |

The V8.3 model assigns more probability to this opening than the V8.0 model even before nucleus truncation. Temperature and truncation amplify the difference. Of the 13.76 points, 13.19 belong to three cargo columns with six freight columns. With the V8.3 weights unchanged, 1.2/0.99 would put the opening at 7.81%. That is a probe of one event. Effects on valid completions, diversity elsewhere and usable documents are unmeasured.

The corpus gives a reason **to retain the convention**. Among 1,636 effective training covers, 223 start this way (13.63% by row, 4.84% after [cluster sampling weights](../../src/document_ocr/synthesis/flow_v8/topo_lm.py#L180)). They span 22 visual clusters and 187 complete trees, all in one isolation group. In the full-ruled medium grid, three-plus-six-column stratum, 180/256 (70.31% by row, 51.89% weighted) use this opening. V8.0 has 222/1,573 effective covers with the opening and 180/255 in that same stratum. The two models assign different probabilities to an opening represented at nearly identical rates in these datasets. This narrows the cause to checkpoint behavior and sampling at inference. It does not isolate a training change that caused the checkpoint difference. Unweighted and weighted rates answer different questions, and neither is inherently the deployment prior.

### Two other constraints that affect both quality and novelty

**The available training contexts and legal generation contexts differ.** The Stage 1 reachability check permits honest unknowns. [The training loss](../../src/document_ocr/synthesis/flow_v8/topo_lm.py#L147) masks their targets but still conditions subsequent tokens on them. [Generation](../../src/document_ocr/synthesis/flow_v8/grammar.py#L424) forbids unknowns, enforces ranges of column counts and imposes role restrictions. I replayed both the legal-token test and the sampler's nucleus condition at every step of each observed sequence.

| Literal representation test | V8.3 staged train | V8.3 staged Val |
|---|---:|---:|
| Total | 1,564 | 94 |
| At least one unknown role | 1,308 | 82 |
| At least one unknown count | 376 | 27 |
| Entire exact sequence legal during generation | 166 | 8 |
| Also passes role and required-compartment checks | 161 | 8 |
| Also passes geometry guard on compiled real boxes | 116 | 6 |
| Legal and every step retained at 0.92/0.95 | 55 | 1 |
| Legal and every step retained at 0.92/0.99 | 106 | 3 |
| Legal and every step retained at 1.0/0.99 | 121 | 3 |
| Legal and every step retained at 1.2/0.99 | 159 | 7 |

The final four rows are parallel tests on the 166 and 8 legal sequences, excluding the geometry check. Among 116,920 nonmasked train target tokens, 65,313 (55.9%) occur after at least one forbidden unknown. V8.0 similarly has 163 legal sequences among 1,504 staged training covers and 55.2% of its nonmasked targets follow an unknown. This is a shared limitation. It inflates apparent novelty against a literal archive. It does **not** imply only 166 examples teach usable structure, that the other observations are invalid or that permitting unknown cells in rendered bills is safe. Alternative valid completions are the point of generation. An informative next test would compare uncertainty-aware completion with the current training representation while masking only disputed supervision and retaining hard generation safety.

**Actual density often diverges from the request.** I recomputed [the grammar's cover definition](../../src/document_ocr/synthesis/flow_v8/grammar.py#L128) from realized leaf counts, with boundaries at 22 and 32. Mode A decodes the original prompt bucket and does not check the realized bucket. [Mode B returns the realized bucket](../../src/document_ocr/synthesis/flow_v8/compositional.py#L452) and records a relaxation.

| Fresh 256 controls | Correct sparse out of 52 | Correct medium out of 134 | Correct dense out of 70 | Total correct |
|---|---:|---:|---:|---:|
| V8.0 A | 29 | 124 | 24 | 177 |
| V8.3 A | 25 | 129 | 27 | 181 |
| V8.3 B | 44 | 134 | 70 | 248 |

In V8.3 A, 42 of the requested dense covers and 27 of the requested sparse covers became medium. A mode mixture changes the density distribution even with identical requested controls. The number of leaves also says nothing directly about printable capacity. Record both measured capacity and structure. Among 1,564 V8.3 staged training covers, zero have a borderless style token. Only four of 1,636 effective covers do, all sparse without a freight grid. Other borderless requests are extrapolation.

### The case for and against changing the mode ratio

[Mode B](../../src/document_ocr/synthesis/flow_v8/compositional.py#L152) rejects an entire cover containing any unknown role before extracting bands. The current top bank contains 118 entries with 69 distinct role sequences from 37 isolation groups. One group supplies 77 entries. The grid footer bank has 127 entries, 103 from one group. The cargo bank has just two role sequences across 45 entries. The assembly check needs at least two groups among the four bands. It permits a top and footer from the same group.

I recorded the accepted bands from the actual sampler in memory and reproduced all 256 fresh Mode B trees exactly. Only 91/256 drew all four from different isolation groups. One isolation group supplied the top band on 157/256. On the 116 grid requests the top and footer shared a group on 66. A larger independent CPU run of 4,096 Mode B topologies yielded 3,931 distinct whole trees. The most frequent top role string appeared 907 times, one top isolation group supplied 2,311, 931/1,934 grid requests shared a top and footer group, and every selected cargo band had the same role sequence. This last result allows variation in counts, split patterns and dimensions. Recombination gives many whole trees with substantial local reuse. All measured five-leaf-or-larger subtree instances in the fresh B panel matched training motifs, as expected from the mechanism. Mode B also had one duplicated whole-tree occurrence among 256.

Using empirical distributions from the paired fresh A and B panels, the most frequent individual upper tuple would fall from 7.71% to 6.84% on moving from 85/15 to 70/30 **before geometry screening**. Yet the specific seven-token opening would rise from 12.13% to 12.54%. Restricting that mixture to first-pass geometrically coherent rows would give 12.27% to 9.97% for the upper tuple and 19.06% to 17.91% for the opening. The latter calculation is a diagnostic of selection bias. It does not simulate retries, clerking or OCR.

I also joined the 184 V8.3 generation-manifest rows to 160 training-output rows by document ID. Replaying [the actual Python request RNG](../../src/document_ocr/synthesis/flow_v8/packets.py#L353) with each manifest seed and target reproduced all 184 modes, styles and freight decisions. Freight grids require a freight target, unlike the independent draw in the report. Mode A supplied 141 accepted out of 159, Mode B 19 out of 25. Mode B therefore supplied 11.9% of accepted rows in this screen. The preceding V8.2 screen had 128/159 and 21/25. The small B counts make a stable quality ranking premature. The clerk metadata does not record enough information to assert that the exact audited blank-form tree rates are the final extractor training rates.

### Tests that would distinguish a sampling fix from a model change

1. **Keep the existing weights as controls.** Use a fixed set of eligible shipment requests, run A and B on each, vary the nucleus and temperature independently, and cross the same decoded trees with the two geometry checkpoints. Hold geometry noise, batch packing, step count and postprocessing constant when testing that layer. Treat a failed inner draw, an exhausted guard and a later OCR rejection as three distinct outcomes. Capture topology, counts, source band groups, pre/post geometry, retry lineage and realized density on each attempt.
2. **Measure several things independently.** For the same sample size report the repository distinct-unseen rate, coarse and complete role sequences, full split trees, recurrence of top and cargo bands, coordinate distances within matched trees, and coverage of held-out geometries. Use the same traversal, role projection and geometric thresholds across real and generated samples. Repeat with uncertain real roles treated as wildcards to report a sensitivity range. Add positive controls that reuse a real tree and geometry, rotate only record enumeration, then jitter coordinates without changing relationships. A duplicate detector should respond appropriately to each.
3. **Condition on observed structure and support.** Report by requested and realized density, style, commercial panel presence and column counts. Distinguish proportions in the source archive, normalized cluster sampling weights, group-held-out documents and likely deployment traffic. Compare more than one independent seed panel, retaining all requested cases. Use paired differences by request and resample real isolation groups for uncertainty. Fix the motif vocabulary on development data before inspecting fresh panels. Test family caps against other strata for unintended loss of valid forms and newly concentrated substitutes.
4. **Select by useful yield.** Compare 85/15 and 70/30 on valid, nonredundant completed documents per fixed request budget, including physical fit, role-local evidence, OCR survival, measured geometry coverage and the final distribution by shipment complexity. A favorable count of novel role tuples alone can come from breaking plausible arrangements. If a repeatable Stage 1 deficit remains under matched controls, test better handling of unknown contexts, support-aware conditioning and group-balanced sampling separately. This audit gives no basis to claim either that the weights are already sufficient or that a retrain will improve KIE.

### Replay scope

The report replay uses NumPy generator seed 20261226, topology seeds 960001 + 17 × index, 200 A requests, geometry seed 960001, 24 Heun steps, batches of 64, then production retry offsets 104729 and 31337. The N100 comparison is the first half of that panel. The separate original diversity probe had only 36 rows in the second batch, so geometry at a threshold can differ with padding. The ordering and tree comparisons do not depend on batch padding. The fresh panel uses generator seed 745313 and base 11957301 with the same stride and control probabilities. The large Mode B topology-only panel uses 745314 and 22211341. Subset sensitivity uses seed 9987. These analyses reuse frozen checkpoint outputs and local CPU scoring. They add no training, data changes or external calls. Frequencies of selected controls are descriptive diagnostics and cannot predict an F1 change.
