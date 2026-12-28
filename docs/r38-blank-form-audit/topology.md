# Blank covers · Can the current topology weights do the job?

28 December 2026 · [Aggregate measurements](topology.json) · [Frozen request panel, arm digests and decoder details](../r38-layer1-qualification/panel.md) · [Earlier tree and grouping experiment](../r38-layer1-qualification/structure.md)

**Keep the count-and-depth weights as a development baseline.** The same checkpoint can produce diverse forms at the requested density and avoid most of the excess duplicate compartments. It does not yet allocate believable *purposes* to all that space. A controlled intervention removed the conspicuous repeats while retaining exact field count and columns. It also exposed where some of those fields went. More anonymous static boxes took their place. Suppressing repeats alone would move the problem.

## What was measured

I read the selected cover from each of 450 saved packets, verified its request, disposition, density, hard physical verdict and warnings against the recorded trace, then used the non-spacer region roles. I inspected only static print from the blank cover in the separate heading check. No shipment text, filled print or OCR entered this comparison. The systems share 150 prompts. There are 129 learned covers and 21 compositional covers per arm. Release uses v8.3, Depth uses the C depth checkpoint at seed 42, step 1200, and Local changes Depth's cover geometry. The [Stage C split](../r38-stage-c/data.md) provides 1,564 training and 94 validation fronts. I round-tripped real roles through the [grammar](../../src/document_ocr/synthesis/flow_v8/grammar.py) and counted occupied leaves, including unidentified compartments, as K.

The 1,161 latent choice streams for Depth and Local agree token for token. Each of the 129 learned requests has nine possible physical rounds. Each stream stops at its first categorical success in up to 32 tries. The selected role sequence and minimum-warning valid round reproduce on all 258 learned winners. The two arms chose identical sequences on 114/129. For compositional covers the sequences agree on 21/21 Release versus Depth and 20/21 Depth versus Local. These are paired comparisons. Counting each arm as independent evidence would overstate support.

## Diversity survived the new decoder

| Learned path, 129 each | Release | Depth | Local |
|---|---:|---:|---:|
| Requested count range met | 88 | 129 | 129 |
| Unique ordered lists of roles | 115 | 128 | 127 |
| Lists exactly seen in training | 15 | 4 | 4 |
| Unique inventories ignoring order | 111 | 128 | 127 |
| Inventories exactly seen in training | 17 | 5 | 6 |
| Effective inventory diversity | 80.4 | 127.0 | 125.1 |
| Any repeated page number, shipped-on-board stamp or carrier receipt | 14 | 28 | 31 |

Effective diversity is the reciprocal sum of squared empirical frequencies. Including compositional covers, ordered-list diversity is 136, 149 and 148 distinct out of 150. Validation has 93 distinct inventories in 94 fronts, two seen in training. Exact list equality ignores split structure and geometry. Real unresolved identities make exact matches harder. These are narrow tests for catalogue replay and collapse. A novel inventory can still be implausible.

## The imbalance concerns *which* roles repeat

I selected three roles for a diagnostic after inspecting the tails. The following are counts of fronts with at least two of that role. Disputed identities remain unknown in the structural view. A sensitivity check fills those identities with source proposals where available, without granting them as truth.

| Role | C training structural | With proposals | C validation structural | Release learned | Depth learned | Local learned |
|---|---:|---:|---:|---:|---:|---:|
| Page number | 1 | 2 | 0 | 8 | 7 | 7 |
| Shipped-on-board stamp | 20 | 24 | 0 | 2 | 14 | 16 |
| Carrier receipt | 14 | 35 | 3 | 4 | 11 | 12 |
| Signature, for context | 270 | 322 | 4 | 23 | 32 | 30 |

For each query I required training examples at exactly its realized K, form style and freight-grid state, normalizing training cluster weights within this set to one. Each matched query gets equal weight. The real expectations below sum those fractions. I excluded unmatched queries only from the conditional comparison. The additional right-hand comparison also requires the cargo column token to match.

| Any of the three repeats | Observed on matched subset | Structural expectation | With proposals | Also matching columns, observed vs structural expectation |
|---|---:|---:|---:|---:|
| C validation | 2/82 | 2.99 | 4.83 | 2/79 vs 3.03 |
| Release | 14/126 | 2.42 | 3.58 | 11/115 vs 0.79 |
| Depth | 25/119 | 2.72 | 4.18 | 23/106 vs 2.22 |
| Local | 28/120 | 2.56 | 3.96 | 25/107 vs 1.97 |

Giving each isolation group equal mass within each matched set gives 3.11 and 2.94 expected on Depth and Local. The excess survives both sensitivities. The affected identities occur before placement on 33/129 initial trees and 284/1,161 possible round trees. Geometry selection cannot be its sole cause. This does not isolate a training objective from token sampling, decoding constraints and structural acceptance. The validation distribution also warns against assuming marginal rates transfer for signatures. A broader set adding signature, route and reference catch-alls and freight payable produces 67/119 and 68/120 against 69.82 and 69.52 with proposals. Treating every repeat as a defect lacks support.

There is an asymmetry in the opposite direction. Restricting real counts to roles with V2 grants or reader agreement, 236/1,564 training fronts across 76 groups and 12/94 validation fronts across nine groups exceed at least one generation role cap. In training that includes 94 repeated logos, 62 repeated carrier information roles, 37 cargo headers and 22 cargo canvases. Including the three-prose packet cap gives 254 and 13 affected fronts. Singletons are the [decoder default](../../src/document_ocr/synthesis/flow_v8/grammar.py#L39). A fragmented logo or split table may be one logical object. Those counts prove a representational mismatch, without establishing how many additional independent objects should be allowed. Audit split fragments and panel identity before changing caps.

## Two interventions without retraining

**1. Select different trees from existing streams.** Require the same density, style and grid and avoid the three rare repeats. The first one, two, three and nine streams supply a candidate for 96, 116, 124 and 128 of 129 requests respectively. Only 101 Depth and 98 Local requests already had a placed option passing the hard contract with at most their original warning count. For the others I tested the earliest unused satisfying stream, moving on if its placement failed, using the corresponding cover weights and the original [physical checks](../../src/document_ocr/synthesis/flow_v8/packets.py). Additional CPU placement of 39 Depth and 43 Local candidates reached the full feasible **128/129 in both arms**. One dense request had no such tree. No candidate earned credit without placement.

The costs of this substitution are material. Among 27 and 30 actual replacements, only four each preserve exact K, five each preserve cargo columns, and **none preserve both**. Only four and five originally affected requests had any tree preserving both among all nine. Counting the unresolved original in the full panel, signatures repeat on 37 and 36 covers, up from 32 and 30. Delivery-agent provision falls from 44 and 46 to 41 and 42. A broader ban on the seven roles can satisfy at most 111/129 overall and 10/25 dense before placement. Prohibiting all repeats except legal, logo and bill number leaves 94 and 1. Such a veto would change which forms survive.

**2. Hold exact K, column choices and prefix fixed.** The affected winners across both arms represent 33 distinct streams. The [research decoder](../../scripts/flow_v8_count_sample.py) reproduced all 33 token streams exactly on CPU. For each one I retained every token up to but excluding its first repeat among the three names, temporarily capped just these roles at one and regenerated the suffix from the same prompt and prefix. The first replaced tokens were 14 stamps, 12 receipts and seven page numbers. All 33 alternatives decoded with no structural error and retained their original realized K. The prefix fixes the table controls. New suffixes can change the remaining partition.

| Affected learned covers | Depth | Local |
|---|---:|---:|
| Tested | 28 | 31 |
| Hard physical pass | 27 | 29 |
| Also no increase in warning count | 26 | 29 |
| Successful replacements increasing other_static_box count | 14 | 14 |
| Net change in other_static_box instances, retaining originals on failure | +15 | +13 |
| Any of the seven repeats in the resulting 129 | 66 | 65 |
| Any of the seven originally | 73 | 72 |

I replayed the grammar at all 37 generic static box emissions in the 33 modified suffixes. Each had 25–34 legal leaf choices before nucleus sampling. The emergency branch that forces a generic box when the grammar deadlocks never explains these substitutions.

This establishes feasibility under tighter controls and shows displacement. It does not validate singleton rules. Some genuine repetitions exist. Neither intervention rendered the alternatives or certified their wording. The physical probes use fresh CPU batches of 24 Heun steps, seed 20261228 plus zero-based placement round for selection and fixed 20261228 for suffixes. They use the common Stage B priors and original arm weights. They establish the existence of usable placements, without holding the original placement noise fixed. New selection placement took 23.9 and 25.4 seconds, peak RSS 998,744 KiB. Prefix replay and placement took about 65 seconds, peak RSS 1,059,464 KiB on one CPU thread. These are diagnostic costs.

## What the actual blank artwork still exposes

I concatenated the static lines per region, lowercased, kept ASCII letters and digits, required a letter and checked exact repeated strings within the same role. This deliberately misses different words serving the same purpose. Repetition flags are review cues.

| Learned covers | Release | Depth | Local |
|---|---:|---:|---:|
| Any such repeat | 59 | 69 | 67 |
| Includes one of the three rare roles | 10 | 23 | 25 |
| Confined to those three | 3 | 7 | 6 |
| On a cover without any of the three structural flags | 47 | 42 | 37 |

A perfect local text correction restricted to those three roles could clear at most seven Depth and six Local covers of this symptom. A blanket cap would also fail to teach the purpose of the remaining boxes. Delivery-agent provision on the matched Depth subset is 42 versus 59.93 expected and on Local 44 versus 61.24. Those joint deficits and the [earlier grouping results](../r38-layer1-qualification/structure.md) remain separate tests.

**Decision.** Preserve the development weights. First distinguish fragments of a single panel from independently functioning occurrences and teach the static writer separate responsibilities where the source supports them. Test a frequency-aware decoder or reranker on fresh group-held requests retaining exact count and column controls. Require that it avoids increasing anonymous space, signature duplication or missed services, and verify newly rendered blanks. If it cannot do so, use corrected occurrence and family supervision for the next topology training comparison. This audit supports that sequence. It provides no evidence for replacing geometry to fix these role frequencies.

### Reproduction

Private scratch is under `~/.local/share/documentparsing/checkpoints/r38-blank-form-audit/topology`. Run `pool.py`, `distribution.py`, `attribute.py`, `reselect.py`, `redraw.py`, `final.py`, `displacement.py`, `check_static.py` in order from the project root using the training environment plus synthesis dependencies. Set B to the scratch directory, L to its checkpoint sibling `r38-layer1-qualification`, C to `r38-stage-c/topology`, X to `artifacts/flow_v8`. The [JSON](topology.json) reports structural, trusted and proposal counts as s, t and p, and exact match comparisons as K and KCC. The three-role diagnostic was chosen on this panel. Test it on another panel before making it a release criterion.
