# Can pretraining teach our models to compose better bills?

**A controlled experiment with two distinct tasks.** The topology language model learns the order of partitions, their functions and table counts. Flow learns how space is divided for a given tree, along with table and style outputs. Knowing where someone can type in a public form is meaningful for some of this work. It gives little evidence about how a maritime carrier groups the contract, routing and cargo.

## Relevant research and where the analogy ends

* [OmniDocLayout](https://arxiv.org/abs/2510.26213) is particularly close to the proposed strategy. A 0.5B language model learns coarse layout categories on many pages and then adapts to finer domain categories. Its experiments support an actual coarse-to-fine transfer test. Our grammar is much smaller, the hierarchy has to be dimensionally consistent and we care about reserved writing space on a blank document. A pretraining win on that paper's benchmark cannot answer those questions.
* [READ](https://arxiv.org/abs/1909.00302) is relevant to learning compositional document structure, [LayoutTransformer](https://arxiv.org/abs/2006.14615) to sequential generation and completion, and [LayoutFlow](https://arxiv.org/abs/2403.18187) to learning continuous layout variation with conditions. These motivate separating tests of structure, conditional geometry and rendering. Our geometry model operates in sibling proportions inside an already supplied tree.
* [CommonForms](https://arxiv.org/abs/2509.16506) provides the closest inexpensive test of a generic form objective that I found. [The direct source review](corpus.md) explains the limitations of actual field annotations and two much smaller shipping sets. The [CommonForms card](https://huggingface.co/datasets/jbarrow/CommonForms) specifies 435,698 train pages, 18,195 valid and 33,061 test. Count pages, documents and distinct designs separately.
* For a **local table objective**, [Microsoft's PubTables-1M](https://github.com/microsoft/table-transformer) supplies 947,642 structured tables, including blank cells, spans and headers. Use subtrees for regular grids and explicit span graphs for merged headers. Keep physical cell extents separate from text extents. A scientific table's columns do not supply freight roles. [DocLayNet](https://github.com/DS4SD/DocLayNet) offers 80,863 pages with 11 classes across six groups. It is a useful possible source for page hierarchy or coarse grouping. Its regions are much less specific than our writable fields. I did not train on either dataset.

Before taking a corpus beyond a local diagnostic, check the exact version, its terms and provenance, and keep source domains, sites and near-duplicate designs together. Acquiring an image set, or a million academic tables, without a tested mapping to an observed deficit is a poor first investment.

## Actual data conversion

I read only the required Parquet metadata and column ranges for `width`, `height` and `objects` from [CommonForms revision 113eb31](https://huggingface.co/datasets/jbarrow/CommonForms/tree/113eb31af48b24fadb7cfc38a4b87c82eaebadba/data), train shards 00000 through 00011 of 322. Summed successful response payloads were 3,172,000 bytes including footer ranges. No page-image column was decoded. No private page went to an external service. The separate public metadata inspection in the source review checked other splits. Only these train rows entered auxiliary learning. A consecutive shard sample is a feasibility study with unknown ordering bias.

| Mutually exclusive result in order of screening | Pages |
|---|---:|
| No annotated widgets | 10,864 |
| Outside the experimental 4–100 widget range | 1,604 |
| Repeated sorted normalized widget rectangles | 226 |
| No recursive partition after the cascade | 42 |
| Exceeded tree or token budgets | 914 |
| Compiled | 2,598 |
| Total | 16,248 |

The minimum of four widgets asks for relational examples. The maximum bounds conversion work below the 128-node budget with room for internal nodes. These choices do not establish that the remaining forms are unusable. I checked the area against width times height before converting pixel xywh boxes, checked finite positive in-page extents, retained first occurrences and used the [existing compiler](../../src/document_ocr/synthesis/flow_v8/compiler.py). I used the 0.015 trim cap, the standard cascade of cut tolerances and minimum spacer sizes, initial depth cap 12, canonicalization, and final limits of 8 levels, 24 children, 128 nodes and 224 tokens. The outer frame was the envelope of widgets after the trim. I resolved every compiled tree and measured mean widget IoU against its original normalized coordinates.

| Input | Median widgets or fields | Median spacers | Median V splits | Median H splits |
|---|---:|---:|---:|---:|
| Public, compiled | 15 | 17 | 1 | 8 |
| Bills, training fronts | 29 | 6 | 6 | 11 |
| Bills, validation fronts | 31 | 10.5 | 7 | 13.5 |

The 10th, 50th and 90th percentiles of mean IoU were .7413, .9036 and .9865. The minimum was .2874. Partitionability alone cannot certify boundary fidelity. The syntax pilot kept the 2,434 distinct anonymous token sequences. Only two match the 2,447 distinct anonymized sequences from all in-domain training pages. The geometry pilot used the 1,336 compiled examples with mean IoU at least .90. That exploratory cutoff isolates the upper half of the sample by fidelity. It is not a production threshold or a guarantee on each individual widget. Geometry can vary at fixed syntax.

## Experiment 1 · Production topology architecture

I used the [actual topology model](../../src/document_ocr/synthesis/flow_v8/topo_lm.py) with default configuration, 256 dimensions, eight heads, six layers, dropout .12. I trained isolated replicas with seeds 41, 42 and 43, identical initial weights within a seed, and identical downstream sample arrays, training RNG resets and update schedules. Every arm saw the same 3,214-page training population with the original sampling probabilities. Evaluation used all 175 validation pages and the 94 staged fronts as a separate slice. No stopping point was selected from the best observed seed.

* Direct training ran for 1,600 updates with reports also at 1,200. The latter is the production model's chosen update and an equal supervised exposure control.
* Generic pretraining ran for 400 updates, either on unique public sequences uniformly or on the same in-domain training pages stripped to the same grammar with their regular sampling probabilities. The prefix after BOS was six neutral padding IDs. Only the two split directions, close, spacer, anonymous occupied leaf and EOS competed for the next structural token starting at position 7. The anonymous leaf used the existing unknown embedding. No fabricated commercial category or count was trained. Both arms then trained for 1,200 supervised steps after resetting optimizer and RNG. This distinguishes extra syntax practice from the value of the external source.
* Batch 64, fused AdamW with betas .9/.95, weight decay .02, maximum rate .0004, warmup 40 auxiliary or 150 supervised, cosine decay toward 8% over 400 or 3,200 steps, gradient norm cap 1, high float32 matmul precision. Trim only right padding to the next eight-token boundary. Use the actual masked supervised loss with smoothing .02. The 1,600 direct updates match total step count. Different sequence lengths and auxiliary objectives mean FLOPs and wall times differ. These replicas test initialization and do not claim bitwise reproduction of the selected checkpoint.

### Teacher-forced results

Lower negative log likelihood is better. Nats per live target, no label smoothing in evaluation. Scored roles use only known leaf labels, grammar uses splits, closes, spacers and EOS. Role top-1 uses the unrestricted model vocabulary. Columns average the three independently fitted checkpoints.

| Training | Cover NLL after 200 supervised steps | After 600 | End, all pages | End, covers | Cover syntax | Cover roles | Cover role top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct 1,200 | 1.5721 | 1.0899 | .9398 | .9471 | .6243 | 1.5683 | 57.84% |
| Direct 1,600 | 1.5721 | 1.0899 | .9643 | .9534 | .6114 | 1.6087 | 59.04% |
| Public 400 + 1,200 | 1.4808 | 1.0523 | .9446 | .9459 | .6184 | 1.5744 | 58.01% |
| Bill syntax 400 + 1,200 | 1.4529 | 1.0438 | .9639 | .9652 | .6232 | 1.6234 | 57.50% |

At 200 supervised updates, the respective cover syntax losses for direct, public and local pretraining were 1.0105, .8606 and .8223. The corresponding role losses were 2.6711, 2.6841 and 2.6736. The early advantage is learning the language of partitions. At 1,200 the public minus direct cover NLL differences per seed were −.0085, +.0128 and −.0077. The pooled difference is too small and unstable to select a better checkpoint.

The [component-balanced stress test](split.md) asks a different question about similarity to the training set. In its 34 less familiar covers, public minus direct 1,600 was −.0823, −.0423 and −.0623 including a third seed rerun. Against direct 1,200 the deltas were −.0206, +.0081 and −.0021. The conclusion depends on the stopping rule. This is compatible with later specialization of direct training. It is insufficient evidence of an advantage over properly stopped direct training.

### Free generation tests what likelihood can miss

I sampled the actual [constrained decoder](../../src/document_ocr/synthesis/flow_v8/topo_lm.py#L335) once per prompt, with temperature .92 and top-p .95 as in [packet generation](../../src/document_ocr/synthesis/flow_v8/packets.py#L736). Each replica faced 144 fixed requests, seeds 713919–714062. Cross full and semi-ruled, three densities and grid yes/no, 12 replicates each. This intentionally overexposes poorly supported combinations. The single-attempt limit isolates the LM from downstream selection. The resulting rates are not operational packet yield.

| Arm | Attempts | Valid decoded | Required compartments | Also requested density | Exact training body | Schedule band | Six cargo columns |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct 1,200 | 432 | 389 | 361 | 220 | 14 | 10 | 56 |
| Direct 1,600 | 432 | 383 | 353 | 210 | 9 | 27 | 62 |
| Public 400 + 1,200 | 432 | 376 | 334 | 181 | 18 | 36 | 67 |
| Bill syntax 400 + 1,200 | 432 | 393 | 325 | 182 | 16 | 21 | 65 |
| Current release, one checkpoint | 144 | 127 | 116 | 65 | 9 | 7 | 15 |

The two middle checks are nested. The last three count occurrences within valid decodes. Required compartments use the actual cover check including a freight role on positive requests. A valid role still needs an eligible physical owner after Flow. An exact training body includes roles, axes, order, spacing and EOS, excluding the seven control/count tokens. An exact topology cannot establish copying of shipment text.

Joint field and density success by seed was 81/68/71 direct at 1,200, 75/68/67 direct at 1,600, 63/62/56 public and 67/52/63 bill syntax. The public arm increases some scarce structures. It loses joint compliance in every seed. The 432 attempts reuse a common list across seeds. Treat each trained checkpoint as a replicate. There is no basis to promote a topology initialization from this test.

### Can we just fill the unknown roles?

I used the frozen release LM and all 94 validation covers. Their 277 unknown roles touch 82 pages. Keep the whole tree and both table counts, including their original unknowns. Move through each page in order. At each unknown leaf, use only its prefix to predict the most likely known role, restricted to leaf roles. Score the unchanged, known role targets after a replacement. No future context is used to infer the role. This is a prefix intervention, without global multiplicity checks. It is not a proposed relabeler.

| Later known role targets | N | NLL using original unknown | NLL using predicted role | Top-1 original → predicted | Changed top-1 |
|---|---:|---:|---:|---:|---:|
| All downstream | 1,470 | 1.677 | 1.862 | 56.6% → 54.4% | 14.1% |
| Within next five tokens | 334 | 2.094 | 2.630 | 46.1% → 38.0% | 30.2% |
| Later | 1,136 | 1.554 | 1.637 | 59.7% → 59.2% | 9.4% |

Drawing instead from the model's conditional role probabilities with three seeds gave downstream NLL 1.877, 1.904 and 1.874. In a separate positive control I hid one randomly selected known leaf with a subsequent known role on each page. The prefix prediction restored 64/94 original tokens. Over 1,446 later known role targets, leaving that artificial hole gave NLL 1.734, substituting the prediction 1.614 and restoring the original 1.554. Missingness on these real pages behaves differently from a random hole. The original unknown can itself be informative, and false replacements can change sequence consistency. We cannot infer from this test that the missing roles should be deleted, or that resolving them with independently checked evidence would hurt. It directly rules against automatic promotion by the same model on the strength of the random masking result.

## Experiment 2 · Conditional Flow geometry

The faster experiment used the actual [SubtreeGuillotineFlowDiT](../../src/document_ocr/synthesis/flow_v8/flow_model.py), reduced to dimension 128, four layers, four heads and feed-forward dimension 512. The downstream loss, control dropout, self-conditioning, all packed targets and all 3,214 pages came from the same implementation. I confirmed a zero maximum absolute difference between the sibling-logit targets regenerated by the auxiliary packer and those in the actual bill training tensors. Every run used batch 32, fused AdamW with betas .9/.95 and decay .01, a 40-step linear warmup to .0003 then constant rate, gradient cap 1 and high float32 matmul precision. I did not use a moving average or select the best step.

**Auxiliary objective.** Supply the actual tree, distances, sibling order, split axes and subtree descriptors with roles replaced by a single anonymous occupied leaf. Drop page, style, table and freight identities to neutral controls, no active columns, zero global and table inputs. For each sibling group, each child's proportion is positive. Take logs then subtract their group average. Let the resulting vector be y, and z be Gaussian noise centered in each sibling group. Draw time uniformly from .001 to .999. Train only the velocity at (1−t)z + t y toward y−z on live non-root nodes. This teaches the unitless allocation of space inside a parent. It grants no font, caption, aspect, margin, table or carrier labels. Real and auxiliary training phases use separate optimizers and matched downstream seeds and examples.

* The public arm used the 1,336 high-fidelity widget partitions uniformly. The local arm used training trees with all business roles hidden and their normal training sampling probabilities. The permutations arm took the same public trees, shuffled the target log proportions **only among siblings** with a fixed RNG seed 1285, and preserved the multiset exactly. This diagnostic, added after seeing an early benefit, retains the basic mathematical task while breaking which child deserves which share.
* Each auxiliary run used 200 updates then 600 normal supervised updates. Controls used 600 and 800 supervised updates. Seeds were 41, 42, 43 for network initialization and supervised learning, with seed plus 333 for the separate auxiliary stage. The first 600 updates of the direct runs were reused for the shorter control. No model or example from generator validation entered the input sampling of either phase.
* I supplied the actual 94 held-out cover trees with training-side packing, ran the 24-step Heun sampler with three matched noise draws (370–372) per checkpoint and compared corresponding leaf rectangles to their resolved tree targets. Mean intersection over union (IoU) is higher for closer matches. For each axis the error is the average absolute error of the two ends divided by page width or height. First average leaves within page, then draws, pages and training seeds. This measures early conditional learning with oracle trees, before repair and sensing. It cannot certify free-running visual quality.

| Arm | IoU at 200 supervised | At 400 | End IoU | End X error | End Y error | Less familiar, component IoU |
|---|---:|---:|---:|---:|---:|---:|
| Direct 600 | .0530 | .0720 | .0875 | .1021 | .0941 | .0861 |
| Direct 800 | .0530 | .0720 | .0982 | .0948 | .0850 | .0951 |
| Permuted public 200 + 600 | .0635 | .0784 | .0951 | .0946 | .0849 | .0924 |
| Public 200 + 600 | .0738 | .0878 | .1020 | .0922 | .0802 | .0996 |
| Local geometry 200 + 600 | .0815 | .0950 | .1106 | .0928 | .0751 | .1103 |

| Final IoU | Seed 41 | Seed 42 | Seed 43 |
|---|---:|---:|---:|
| Direct 600 | .0890 | .0857 | .0878 |
| Direct 800 | .0971 | .1024 | .0951 |
| Permuted public | .1037 | .0929 | .0889 |
| Public | .1014 | .1028 | .1018 |
| Local geometry | .1127 | .1108 | .1083 |

The **local geometry curriculum** wins mean IoU and vertical error. Its final IoU beats the same-update direct control and public pretraining for all three seeds. The public arm also beats direct 800 by a small amount on average. Shuffling shares still helps against the short direct baseline. The advantage over shuffled siblings is inconsistent across seeds. Extra optimization, the warmup reset, relative position learning and practicing the numerical noise-removal task all remain possible contributors. The local versus public comparison shares the auxiliary recipe but differs in source size, shape distribution and sampling weights. It cannot isolate domain similarity alone.

All these short runs are undertrained. The [full-size frozen model](parity.md) obtains about .236 on its corresponding 94-cover control. The pilots answer **which initialization deserves a longer test**, with no evidence that any short model should replace it. The next comparison needs time-to-quality and converged results at the same compute budget, multiple seeds, and free-running acceptance and diversity. Include a supervised warm restart control and the same corrupt-shares experiment on the in-domain trees. Retain the current production baseline throughout.

## What to do with public data

1. **Start local for Flow.** After correcting the table and measurement issues, compare the conventional schedule with a sibling-geometry warm start on precisely the same bill trees. Hold frame, geometry, controls, solver and selection fixed during comparison. The auxiliary stage can use structurally sound pages whose business roles are still unresolved. Keep eligible set and sampling constant for the first comparison.
2. **If adding external data, first improve the mapping.** Distinguish printed rule extents, writable widgets, labels and actual printed values. Learn cuts between contiguous groups, aligned sibling rows, nested groups, shared walls and cell spanning with independent masks. Use observed widgets as a writable-area objective. Use recovered ruled partitions only where intervention against visible lines validates them. Match coarse distributions of axes, spacers, depth and scale on training data with diversity checks by source. Re-measure unmatched public layouts separately. Include unfiltered and locally matched controls. Explicitly test whether auxiliary data helps the rare bills or mainly improves a common design.
3. **For topology, preserve the task.** Test continuation and masked-group completion on confirmed bill subtrees with an explicit unknown-input protocol. Retain coarse categories only when they really map across sources. A roleless grammar alone has already shown its limits. A multi-source task must beat a same-step bill-only arm and a properly early-stopped one on the actual joined requirements, including coverage of the underrepresented groups.

## Traceability

[Aggregate results by step and seed](results.json) contain the validation curves and fixed-tree Flow summaries, along with counts by checkpoint for the balanced free-generation test. Private reproducibility material is under `~/.local/share/documentparsing/checkpoints/r38-preclerk-20261227`. The root scripts `common.py`, `compile.py`, `transfer.py`, `free.py`, `stats.py`, `unknown.py`, `fl.py`, `negative.py`, `aggregate.py` and `confirm.py` correspond to the experiments above. The small topology weights and public metadata are isolated from the deployment artifacts. The Flow pilot stored metric arrays instead of publishing a checkpoint. To reproduce, use the repository training environment with source and scripts on the import path and `Q` set to that private root. Set `X` to `artifacts/flow_v8` and `L2` to the appendix directory. The CommonForms fetch runs with its working directory set to the private root and argument 12, the topology script takes 41 42 43, and the other root probes run from the project root. Retain the original results and use an empty private output directory for a fresh run. The split probes supply `split/panels.npz` for the similarity breakdown.

On the shared local GPU, topology auxiliary phases took 4.4–6.2 seconds, 1,200 supervised steps 13.8–19.1 seconds and 1,600 direct steps 18.5–24.1 seconds. Geometry auxiliary phases took 2.8–5.4 seconds, 600 supervised updates 23.7–34.2 and 800 direct updates 32.5–41.6. Times are phase logs, include intermediate evaluations and exclude data preparation and the final evaluation at the logged step. Peak framework allocation was 1,269 MiB and 2,019 MiB respectively. Wall times vary with concurrent work. No production speed or memory claim follows.
