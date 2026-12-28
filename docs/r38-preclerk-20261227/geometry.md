# Separating tree structure, continuous geometry and inference repairs

27 December 2026

**Flow already carries useful information about the form. It can improve on the same tree. Some layouts cannot be made coherent by another geometry draw.** The most promising inference change is cheap screening of structural relationships before geometry, followed by selective geometry retries for true size problems. For a larger model change, measure how well it jointly places the boundaries of whole groups. Reusing average positions erases real variability.

## Experiment

I used the pinned V8.3 [packet generator](../../src/document_ocr/synthesis/flow_v8/packets.py), the current [physical solver](../../src/document_ocr/synthesis/flow_v8/physical_form.py), 24 Heun steps and CPU inference.

* The source control comprises 1,564 training and 94 validation cover trees. For 91 validation trees I reused three V8.3 predictions each, with their original node and role identities. This lets us change one axis while holding the other fixed.
* I generated 96 new topologies from the first 96 available production-panel request pickles in filename order, taking the initial cover request before geometry retries. I sampled three independent geometry draws per tree, in batches of 48, seeds 0–2 and 3–5. The production panel supplies only request conditions. These are fresh CPU samples. They do not reconstruct the earlier GPU stream.
* I also checked two separate 256-tree archives, the language model and compositional generator under previously matched artificial conditions. I used their pre-solver rectangles and thresholded border outputs to replay the current solver.
* Tests end at rectangles. The box gate invokes the current required-role, size, order and intersection checks without table plans. A pass cannot qualify freight ownership, printed captions, fill capacity or downstream performance. All comparisons are document-level means unless counts are specified. The three draws of a tree share an underlying form.

## What changes when the topology is fixed?

| On the same 273 predictions | Mean leaf IoU against resolved source | Shared-edge contact F1 | Shortest party under .062 | Box failures |
|---|---:|---:|---:|---:|
| Unrepaired | .2265 | .9237 | 101 | 70 |
| Current corrections | .2278 | .9373 | 100 | 56 |
| Retain corrected Y, substitute exact source X | .2849 | .9896 | 100 | 56 |
| Retain corrected X, substitute exact source Y | .7337 | .9473 | 30 | 90 |

Restoring Y improves overlap most, although mean X coordinate error is larger (.0524 against .0402 for Y). Many fields are short and wide. Even a modest vertical displacement can put a thin heading completely outside its source interval. X better explains changes in side contact. The source rectangles themselves can violate synthetic capacity requirements. This accounts for a risk of using source fidelity as the only target.

An independent draw need not duplicate its particular source. These are sensitivity tests that preserve topology and leaf correspondence. They do not show that low IoU alone implies an unrealistic form.

## A four-boundary intervention

For the 90 trees with the required anchors, I changed the raw Y coordinates by monotone piecewise linear interpolation, fixing page coordinates zero and one and remapping selected boundaries. Every cut uses the same mapping. I then ran the normal physical solver. The party interval runs from the first shipper top to the first notify bottom. The cargo interval runs from the largest body's top to its bottom.

| Intervention on 270 draws | IoU | Mean absolute Y error | Contact F1 | Short party | Box failures |
|---|---:|---:|---:|---:|---:|
| Current | .2294 | .0397 | .9371 | 100 | 53 |
| Source party interval | .3751 | .0229 | .9369 | 61 | 52 |
| Source cargo interval | .3698 | .0214 | .9371 | 78 | 69 |
| Both source intervals | .4545 | .0164 | .9369 | 61 | 69 |
| Both intervals from pooled training medians | .1988 | .0428 | .9372 | 95 | 49 |
| Only the cargo top from training median | .2514 | .0328 | .9373 | 94 | 53 |

The two source intervals together introduced 18 new failures, whereas the source party interval alone introduced zero. A matched negative control using another form's intervals within the same style gave .2368 IoU in one permutation. The median rule is particularly deceptive. Even when cargo-top IoU improves, the standard deviation of its normalized position falls from .062 to .001. The observed source spread was .043. On the independent generated panel the four-median rule increased short-party cases from 61 to 73 with no net reduction in gate failures.

I compared the alignment of the inferred boundaries with their own sources to 1,000 cyclic permutations of the source records within style. Each permutation reassigns all three draws together and forbids self-matches.

| Boundary | Correlation with matched source | Matched absolute error | Mean reassigned error |
|---|---:|---:|---:|
| Shipper top | .687 | .0210 | .0324 |
| Notify bottom | .331 | .0425 | .0483 |
| Cargo top | .334 | .0491 | .0580 |
| Cargo bottom | .742 | .0594 | .1106 |

This supports a real conditioning signal, especially at shipper top and cargo bottom. The weaker relative signal occurs where the party block ends and the route and cargo sections meet. A follow-up should compare a joint prediction of these group boundaries and local conditional cuts against the current checkpoint, including source variation and gate failures. The source interventions use information unavailable at free generation time.

## Stepped parties and isolated fields

A range above or equal to .032 across the right edges of the first shipper, consignee and notify boxes flags a stepped triple. I separately traced each pair to its first divergent tree split. A side-by-side pair occupies two nonoverlapping horizontal intervals. For two usable party fields at least .22 wide the right edges must then differ by at least .22. Moving a wall cannot turn that split into one vertical column.

| Tree source | Side-by-side or other non-stack among complete triples | Stepped triples | Of those, actual vertical stacks |
|---|---:|---:|---:|
| Training trees | 129/1,555 | 164 | 35 |
| Validation trees | 0/94 | 4 | 4 |
| Archived language-model trees | 37/256 | 71 | 34 |
| Archived compositional trees | 60/256 | 77 | 17 |
| Fresh 96, three draws each | 20/96 | 77/288 | 17/288 |

In the fresh panel, 19 trees put the consignee and notify side by side and one puts shipper and consignee side by side. These 20 explain 60 of 77 flags. Of the 77 trees with a box-valid draw, all 20 non-stack trees survived. Selection raises their share from 20.8% to 26.0%. The training set supports some split layouts. Its frequency differs from validation, so validating only on vertical stacks misses an important generation mode.

I also traced each active side to its owning guillotine cut. A cell with no opposite active side on any of its four cuts cannot gain exact side contact while all separating pieces retain strictly positive extent. I verified the observed exact contacts against this necessary condition. A separate practical diagnostic counts an isolated cell if no other active cell has an opposite edge within .0025 and a shared run longer than .0025. The latter is a geometric proxy, independent of strokes.

| Population | Isolated cells | Of those, no available opposing cut |
|---|---:|---:|
| Training, resolved source | 758/46,085 | 400 |
| Validation, resolved source | 50/2,918 | 18 |
| Held-out three draws, corrected | 116/8,448 | 48 |
| Archived language model, corrected | 122/6,962 | 79 |
| Archived composition, corrected | 138/7,423 | 105 |
| Fresh generated, corrected | 182/7,983 | 108 |

In the fresh panel 60 of the 108 structural cases are generic static boxes, 12 signatures and nine brand logos. These can be deliberately free-standing. In the archived compositional set 11 shippers and 11 notify cells were structurally isolated. Inspect the intended writing area, active neighbors and border policy before rejecting. Detached clusters can also contain several touching cells, beyond this single-cell test.

## What three geometry attempts buy

I compared the first passing draw, taking the first on exhaustion, to ranking by gate result, step on a genuine vertical stack, party height below .062, then mean distance to the other draws. I also tested averaging all three sets of raw coordinates and border probabilities before solving.

| Choice | Fresh box passes /96 | Short among passing | Held-out passes /91 | Short among passing | Held-out IoU across all |
|---|---:|---:|---:|---:|---:|
| First draw | 73 | 16 | 72 | 21 | .2277 |
| First passing of three | 77 | 18 | 74 | 22 | .2298 |
| Ranked draw | 77 | 9 | 74 | 12 | .2241 |
| Average then solve | 73 | 12 | 74 | 15 | .2443 |

Of 23 fresh initial failures, 19 failed on all three attempts with the same reason family. Seven had a footer above cargo, seven a displaced or cramped B/L field, five a route field inside the notify row. Three draws establish persistence here, without proving mathematical impossibility. Four initial failures were rescued. Averaging created two new failures while resolving two others. Ranking reduced the spread of shortest party height from .0158 for first passing to .0126. It did not recover isolated blocks reliably. Even an oracle selecting maximum source IoU among three held-out predictions reached only .2890.

**Decision.** First distinguish a legitimate change of columns from unintended drift. Predict whether the proposed tree admits the required contacts and ordering before spending further geometry samples. For structurally viable layouts, try additional geometry only for specific deficiencies and rank using measured writable area. Use case-matched comparisons of capacity, contact, family mix and diversity. The evidence supports an inference trial before retraining. The architecture question remains open for learning coordinated group boundaries and correctly distributed alternative topologies. Additional geometry samples alone cannot change that structural distribution.

Private scripts in `r38-preclerk-20261227/geometry` are `newdraws.py` and `panel2/newdraws.py` for sampling, `geom.py` for contacts and geometry, `cf.py`, `paired.py` and `fails.py` for matched comparisons, and `anchors.py` and `shuffle.py` for boundary tests. Source helpers and archived cases come from the earlier stationery-fixes workspace. The 48-tree panels took 78.5 and 112.2 seconds using two and one PyTorch CPU threads respectively. Peak resident memory was about 1 GiB per sampling process. No weights, production code or datasets were changed.
