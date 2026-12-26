# Which Flow V8 topologies are reachable?

[Back to the trained V8 review](../r38-flow-v8-trained-system-review-2026-12-25.md). Replay paths use the [local audit archive](replay.md).

The current implementation fixes the earlier prototype's syntax failures. Exact generation support and the variety of sampled forms require separate measurements.

## Cache replay

I verified the cached splits against `artifacts/flow_v8/dataset_r38_v8/manifest.json`, then replayed every encoded sequence through the syntax mask, the generation mask and the validator in `src/document_ocr/synthesis/flow_v8/grammar.py`. I checked the complete decode and exact ordered tree signature against the cached tree. A hit means an admissible sequence. A learned model with nucleus filtering may give it zero sampling probability.

| Cached population | Syntax and decode | Generation mask | Mask and validator |
|---|---:|---:|---:|
| All pages | 3,299 | 638 | 603 |
| Staged covers | 1,595 | 193 | 192 |
| Training covers | 1,504 | 185 | 184 |
| Validation covers | 91 | 8 | 8 |

Maximum sequence length is 157 including controls and termination, maximum depth seven and maximum fan-out 23. All fit the current 224, eight and 24 limits. The manifest excludes another 461 source pages from this syntax denominator, including 450 where the compiler could not make the cuts. Effective page roles differ from staged roles. In particular 71 additional pages acquire the cover role in conditioning. Secondary-page generation forces freight off and sparse density. The table tests their recorded prefixes.

The 192 covers under the full policy represent **12.0%** exact support. Holding roles and tree fixed while allowing legal column counts raises this to 227. Unknown roles account for most exclusions. Only 3,287 of 44,008 training cover leaves are unknown, but one such leaf rules out the entire exact signature. Of 1,595 covers, 1,337 contain an occupied but unknown role, 117 exceed role caps, 14 mix combined and split vessel fields, 198 fail the cargo-count rule and 207 lack the required freight count. Reasons overlap. Among the 258 covers with entirely known roles, 227 pass if counts can vary. Preserve uncertainty masks.

Training inputs also deserve scrutiny. Of 1,504 training covers, the cargo-count tokens come from 144 exact observations, 374 lower bounds, 808 proposals and 178 unknowns. The language model masks unknown count tokens in `topo_lm.py`. Lower bounds and proposals enter the same classification loss as exact counts. They need separate evidence and loss treatment.

## What the two modes produce

I joined all 1,488 retained documents to the generation manifest and regenerated their original request controls from local scenarios. The manifest stores metadata without the sampled trees. Mode names apply to the cover. All 818 additional pages use the learned arm, including those in compositional packets. The compositional arm is deterministic under the saved seeds and current banks. The learned arm uses device-dependent sampling, so I ran a **fresh single-thread CPU probe** on 200 of the 737 retained Mode A requests. These draws cannot verify the original GPU trees.

| Whole-cover measure | Real validation | Learned CPU | Compositional replay |
|---|---:|---:|---:|
| Covers | 91 | 200 | 751 |
| Distinct exact signatures | 91 | 200 | 750 |
| Exact signatures matching train, by cover | 0 | 1 | 0 |
| Matching train after removing spacers and collapsing unary nodes, keeping roles | 0 | 10 | 3 |
| Same comparison ignoring role labels | 1 | 14 | 6 |
| Reused proper subtrees with at least five leaves | 59/209 | 109/295 | 1,764/1,764 |
| Mean leaves | 30.95 | 26.80 | 29.30 |

Only **205 of 1,453 distinct training cover signatures** can pass generation policy even allowing different counts. The signature includes every unknown role and spacer and omits column counts, ratios, style and borders. Exact novelty is consequently easy to obtain. The whole-page diversity remains substantial after removing spacers and labels. It does not establish novel local structures or lack of memorization.

Mode B checks role counts and vessel conflicts after all four bands. It requires two or more groups. The 751 accepted tuples used two, three and four groups on 94, 297 and 360 covers respectively. Only 299 passed on the first tuple, with 1,879 attempted. Seven cargo-band signatures appeared, one on 539 covers. One source group supplied 403 top bands. The reported 226,078,920 combinations count raw donor tuples. Distinct band signatures alone bound the number of ordered structures by 157 × 94 × 8 × (130 + 72) = 23,848,928 before compatibility checks. Exhaustive ordered band matching, including spacer coalescing and the group rule, reconstructs 208 training covers and zero validation covers with freight status fixed, falling to 159 training covers with counts fixed. All 751 replayed Mode B cases match this check.

## Control failures and actionable checks

- **Freight.** In the retained set Mode A delivered 328 of 339 requested grids, Mode B 327 of 327. No off request became on. The validator checks freight columns without requiring a freight owner. In `trainer.py` a missing owner prevents constructing the table and switches the output flag off. The independent CPU sample accepted five ownerless grids among 97 on requests. Require an owner and verify the resulting plan against the request.
- **Density.** Mode B never receives the requested density and matches it on 361 of 751 covers. The CPU sample matches 134 of 200. Its first inner draw passed both generation and packet requirements on 178 requests, with 224 draws in total. Record attempts separately and cross controls independently. The Stage 1 benchmark cycles four fixed style, freight and density combinations. No staged training cover conditions on borderless style, though 55 retained documents request it.
- **Attachment and termination.** The attachment test accepts adjacent subtrees. In four cached training cases with one heading and body, a third leaf occupies part of the gap between them. None survived the full generation checks even allowing arbitrary counts. Check resolved footprints before claiming adjacency. The reachability helper accepts missing or repeated end tokens after a closed root, whereas the decoder rejects them. Interior padding has the reverse behavior. Use one strict sequence check.

## Reproduction

From the repository root run `bash /tmp/dec25v8/topology/replay.sh`. The scripts use one CPU thread and write only to their private scratch directory. The checkpoint is `artifacts/flow_v8/stage1_topo_lm/best_topo_lm.pt`. The stage 3 inputs are `flow_v8_r35_train.jsonl`, `build_summary.json` and `generated_manifest.jsonl` in `artifacts/flow_v8/stage3_r35_1488/`. The training file digest is checked against its summary. The probes follow `scripts/build_flow_v8_stage3_dataset.py`, `packets.py`, `compositional.py` and `scripts/train_flow_v8_stage1.py`. The CPU sample uses Python sampling seed 243 to select 200 retained learned requests from the manifest-ordered list, then uses the original request seeds.
