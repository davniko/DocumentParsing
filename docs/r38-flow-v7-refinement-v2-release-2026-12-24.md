# R38 blank-form supervision V2 | Release, recovery audit and first training experiment

> **Historical publication.** The current training path now holds [the targeted V2 reissue](r38-flow-v7-v2-targeted-reprocessing-2026-12-24.md). The measurements and old digest below describe the backup `ml-release-12823-v2-before-cad250b827cf`. Use the reissue instructions for the active dataset.

24 December 2026 · Corrected 12823 → `ml-release-12823-v2` · Local evidence replay · $0 new API spend

## Decision

**Use V2 for the first supplied-role placement experiment.** Give the model the requested field identities and ask it to place them. Score only the attributes that were actually observed. Run the simplest version before adding richer conditioning, changing the table representation or paying for an inventory pass. Keep the question of which fields should be on a new form separate in the experiment. A good answer to one question can coexist with a poor answer to the other.

The concrete improvement is **9,241 newly supported target values on 1,903 sheets from 1,455 bills across 305 isolation groups**, alongside five withdrawals. That sum includes partial labels and strongly correlated fields. It excludes 24,039 deterministic recodings of known print, implied families of exact types and the simplification of the style targets. The change to placement data is smaller. There are **31,171** usable role, kind and rectangle combinations, up 163. Every one of those extra rectangles is from the known-form lane. The development lane still has 6,641 such cover examples.

This is field-level certification. All 2,494 prior sheets retain their authorized scope. Another 35 covers provide named types only. There are still **zero certified complete page inventories**. The first experiment can start without them. An autonomous sampler of the number and mix of roles cannot learn reliable stopping or absence by treating omissions as empty slots. This release neither trains a generator nor measures extractor transfer.

See the [680-row coverage table](r38-flow-v7-refinement-v2-coverage-12823.csv), [previous investigation and example register](r38-flow-v7-refinement-design-and-evidence-2026-12-24.md), [baseline bill accounting](r38-flow-v7-bill-accounting-and-training-readiness-2026-12-24.md), [corrected V1 certificate](r38-flow-v7-certified-fields-and-eda-2026-12-24.md), [proposed architecture](r38-extraction-renderer-clerk-and-flow-v7-spec-2026-12-23.md), [draft contract](r38-flow-v7-supervision-contract-and-gap-proofs-2026-12-23.md) and [ownership and cardinality addendum](r38-flow-v7-supervision-contract-addendum-2026-12-23.md). This document specifies a narrower learning view for the experiment. The historical releases and their definitions remain recoverable.

## 1. What was delivered

The private dataset is in `data/corpora/r38-flow-v7-20261223/ml-release-12823-v2/`. On Windows the root is `D:\Projects\DocumentParsing\data\corpora\r38-flow-v7-20261223\ml-release-12823-v2`. No source documents, private strings or row-level identifiers are copied to the public coverage CSV.

| File | Purpose |
|---|---|
| `summary.json` | Protocol, authorized use, four file digests, code fingerprints and parent receipt pin. SHA-256 `cad250b827cf9fa080d27557c9f747a76cb8420c0fe2ed079473a426185e31db` |
| `index.jsonl` | One entry for each of 4,508 primary addresses, including excluded and withheld pages. Stable grouping, lane, parent scope and bound offsets. |
| `fields.jsonl` | 2,529 canonical records with field masks, target values, remaining bounds, allowed regional context, explicit limitations and unit weight. |
| `evidence.jsonl` | 2,529 matching records with parent digests, localized decision paths, before and after values, witness details and any retired bound. Keep this out of model features. |
| `coverage.csv` | Support by objective and lane, including the largest isolation group's contribution. SHA-256 `fe4688dad197eb8bca9f985a74206ab125f0b13dd4603b3a0623040693a66bcf`. The copy in docs was checked against the receipt. |

The independently stored V1 checkpoint at `/home/davidn/.local/share/documentparsing/checkpoints/r38-12823-960eeaa54679` still passes its checksum manifest. V1 ML summary SHA-256 is `960eeaa54679479d18ed7e94cea6b35ea34a66ace39005ebcb090738580e86e0`. The corrected postflight pin is `b95f3d773f0d21360ca98f8e2d9ffa37b10ac02ba06af30f0cab0c4192f3cd45`. The 19-entry receipt set is pinned at `3a7875f7e866ae9147b2fd0e952b6c2a6e62b597b94de6873ff388673cd2c0af`.

A separate read-only copy at `/home/davidn/.local/share/documentparsing/checkpoints/r38-12823-v2-cad250b827cf` contains the five output files, 19 V2 Python files and eight tests. All 32 files were copied independently, hashed and read back. Its `SHA256SUMS` digest is `fe6317ed8070e74272f3d3d51fcaafbe96d282ba0aaeb379ea3c9df2e674017b`. This is a rollback copy of the release and new implementation. Rebuilding also requires the parent archives and source dependencies. Select the corresponding release and reader to roll back. Never mix V1 field positions and V2 masks.

## 2. Denominators and permissions

A bill means one staged `pdf_id`. Each has a primary cover. A physical file may contain several bills. Multiple bills can share a shipment group, and an isolation group can encompass many shipments. The latter is the broader split guard. F, R and L are staging buckets for covers, riders and legal sheets. They are unsuitable as replacement page labels.

| Unit | Eligible | V1 contributing | V2 contributing | Remaining without evidence |
|---|---:|---:|---:|---:|
| Bills | 1,924 | 1,720 | **1,746** | 178 |
| Primary sheets | 3,760 | 2,494 | **2,529** | 1,231 |
| Covers | 1,924 | 1,614 | **1,649** | 275 |
| Riders | 1,373 | 704 | 704 | 669 |
| Legal sheets | 463 | 176 | 176 | 287 |
| Shipment groups | 1,741 | 1,558 | 1,584 | 157 |
| Isolation groups | 390 | 330 | 338 | 52 |

The other 748 primary addresses remain outside this population. There are 424 bounded references, 313 exclusions and 11 sparse-review pages without a grant. Repeated occurrences do not become independent training sheets. No protected split, source eligibility, identity or prior-reader restrictions were relaxed. The 1,231 holds mean the applicable evidence path did not establish a grant. They do not classify 1,231 source pages as bad scans.

| V2 bill coverage | Development | Known form | Total |
|---|---:|---:|---:|
| Some supervision on every primary sheet | 342 | 617 | 959 |
| Cover, with at least one later primary sheet withheld | 105 | 585 | 690 |
| Later sheets only | 33 | 64 | 97 |
| No released fields | 86 | 92 | 178 |
| Total | 566 | 1,358 | 1,924 |

The 35 added cover records comprise 18 development and 17 known-form. Nine bills had already contributed later sheets. The other 26 bills contribute for the first time, with 56 type pairs. There are **480 development bills on 576 sheets** and **1,266 known-form bills on 1,953 sheets**. These two lanes separate independent development from the larger population with known designs. Keep their results separate. In particular, a known-form result cannot establish transfer to unseen form families.

| Scope | Sheets | What can enter a loss |
|---|---:|---|
| `conditional` | 2,349 | Observed fields and explicitly supported local targets. Multiple fields being available does not establish joint approval of all page controls. |
| `localized` | 145 | Previously permitted local observations only. No expansion through new V2 decisions. |
| `types_only` | 35 | The selected regions' role and kind, with any deterministic family implications. No placements, table targets, page role or page completeness. |

The separate cover-context supplement still applies to exactly 1,621 named primary cells on 87 covers. Use its region ID list. Neither the remaining cells nor the entire page inherit that label. Every record has `field_supervision_approved=true`, `loss_weight=1` and eight broader permissions set false, including `training_approved`. Here the latter is the blanket approval. The supervised unit is an observed field. There are no silver weights, unsupported defaults, reissued strings, Clerk approvals, packet inheritance grants or extractor labels.

## 3. Objective-by-objective impact

| Observation | Corrected V1 or like-for-like projection | V2 | Interpretation |
|---|---:|---:|---|
| Regions with at least one observed field | 36,578 | 36,682 | +104 distinct regions |
| Exact role and kind | 32,983 | 33,087 | +80 held-cover cells and +24 cargo cells |
| Four coordinates | 34,430 | 34,593 | +163 |
| Exact role, kind and four coordinates | 31,008 | 31,171 | 2,459 sheets, 1,709 bills in both releases |
| Same on covers | 25,584 | 25,747 | 1,614 covers in both |
| Cover with shipper, consignee and cargo canvas typed | 470 | 480 | +10 covers |
| Same three with all coordinates | 337 | 337 | No increase |
| Disjoint within-page pairs of positioned regions with different roles | 251,593 | 254,769 | +3,176 possible comparisons, correlated within pages |
| Binary side observations | 92,264 | 92,264 | Retained, including supported open sides |
| All eleven non-border region attributes in reduced view | 15,275 | 16,352 | +1,077 |
| All eleven plus four binary sides | 6,040 | 6,511 | +471 across the same definition |
| Same reduced definition on covers | 5,656 | 5,896 | +240 |
| Coarse caption relation | 16,653 | 17,740 | +1,087 |

The original all-16 definition had 3,343 regions including 3,231 on covers. The change to 6,040 comes entirely from dropping fill and using binary sides. **Only the subsequent 471 are additional complete regions under this reduced definition.** V2's 6,511 span 1,450 sheets, 1,229 bills and 213 isolation groups. The optional family and print-presence encodings are excluded from this completeness test. No box has to satisfy it to contribute geometry.

A second pass through the published training reader counted what is jointly available when supplying both types and requiring all four coordinates. The following counts are intentionally smaller than marginal totals for several heads.

| Population | Sheets | Typed rectangles | Observed sides on them | All four sides | Print presence known | Placement known |
|---|---:|---:|---:|---:|---:|---:|
| Development covers | 429 | 6,641 | 18,084 | 2,334 | 5,741 | 3,895 |
| Known-form covers | 1,185 | 19,106 | 51,509 | 5,815 | 16,826 | 11,116 |
| All covers | 1,614 | 25,747 | 69,593 | 8,149 | 22,567 | 15,011 |
| Riders | 670 | 4,093 | 10,107 | 1,177 | 3,348 | 1,568 |
| Legal | 175 | 1,331 | 2,857 | 251 | 1,174 | 369 |

Of the 1,614 positioned covers, 43 supply one positioned region and 1,317 supply ten or more. A single rectangle can teach size and placement without teaching adjacency. The latter count measures observed subsets only. The largest isolation group supplies 19,412 of the 31,171 rectangles. Report both example-weighted and group-balanced metrics. Keep unit weight for each supported observation and avoid letting repeated designs dominate through the batching policy.

I also tested exact pairwise rectangle intersection in normalized coordinates. **28 pairs on 26 covers and one rider** intersect by a positive area. Each has a narrow dimension at most 0.000654 of its page axis. The largest fraction of the smaller rectangle is about 2.91% on review 6555, a bill number and booking reference. That page gained only cargo types in a different area. None involve a new box completion. Retain the measured individual extents. Exclude such intersections from strict disjoint-pair supervision and measure them explicitly when fitting shared boundaries. A generated form still has to resolve incompatible overlaps before use. A count of disjoint pairs never licenses treating every pair on a page as disjoint.

## 4. How the certification dependencies changed

The earlier dependency problem was real. For example, an uncertain title alignment could suppress the fact that there is a caption above the entry. A disputed cargo panel could prevent use of an unrelated, clearly named route box. The fix is to grant the smallest independently supported fact and keep every restriction on the disputed object. No approval in this pass can be used as evidence for another approval in the same pass.

| V2 provider | Added scalar targets | Evidence scope |
|---|---:|---|
| Held covers | 160 | 80 exact type pairs, 35 covers, 19 isolation groups |
| Cargo identities | 48 | 12 header/body pairs, 24 regions, three groups |
| Geometry | 163 | Single-coordinate completions on 163 covers, two groups |
| Printing and partial types | 7,582 | 6,100 print positives, 1,087 placement relations, 395 coarser types |
| Tables | 1,279 | 221 sheets with additions, 212 bills, 52 groups. Separately five withdrawals. |
| Freight condition | 9 | Seven covers and two riders, eight bills, five groups |
| **New observations** | **9,241** | 1,903 unique sheets. Counts for different providers overlap. |

[Source binding](../scripts/r38_v2/source.py) authenticates the pinned V1 metadata and referenced evidence, checks identity and scope across the local, allocation and ML layers, then loads the corresponding original witnesses. [Projection](../scripts/r38_v2/project.py) gives each provider a narrow list of permissible paths. Duplicate claims, unsupported overwrites, impossible bound revisions and unapproved erasures fail the build. [Readback](../scripts/r38_v2/readback.py) compares serialized values and proofs to the V1 grants independently of the projection writer. [Replay](../scripts/r38_v2/release.py) separately recomputes the original decisions and compares bytes. These mechanisms address different failure modes. Reproducing a decision cannot establish that the interpretation of a source image was correct.

### 4.1 Held covers and cargo identities

[Held-cover recovery](../scripts/r38_v2/held.py) requires an eligible ocean cover, a named primary request, directly attributable content, corresponding independent readings and a clean local history. A matching literal is a cross-check on a proposed role. A string search alone cannot supply the role. The procedure erases every other region and all tracks and recomputes physical and semantic dependency closure. That ordering prevents evidence from a disputed neighbor from surviving through an earlier alignment. The result carries no box coordinates or page authorization.

* Of 60 initially proposed pairs on 30 sheets, three pairs on two sheets failed the conflict-history check. A later empty missing-item report could not locate or clear an earlier objection. The remaining 57 pairs on 28 sheets survived.
* A separate path isolated a disputed second cargo canvas. Both cargo candidates, associated core disputes and dependent tables remain withheld. This admitted another 23 unrelated pairs from seven covers. Total mix is 59 route, 11 reference and ten party cells. The 80 admitted cells were also inspected visually by AI reviewers. This is diagnostic corroboration with possible common biases, not human sign-off.
* The [cargo type check](../scripts/r38_v2/cargo.py) looked specifically at dependent header/body disputes. Of 89 candidate pairs, seven had no physical contact despite overlapping expanded envelopes. Five resolved to a common stroke under a consistent wall reconstruction. Both assignments had to survive ownership, order and separation checks. The remaining disputes stay local. The 12 confirmed pairs give 48 exact type scalars, with one pair in development and 11 in known form. This rule supplies no walls or columns.

### 4.2 Four coordinates, one-sided evidence and borders

[Geometry](../scripts/r38_v2/geometry.py) targets a specific competing-compartment objection. It requires a shared physical PDF witness with an unchanged neighbor, matching native text and PDF glyph geometry, an unobstructed corridor and raster support. The limited allowance for detector overhang requires exact glyph evidence. The revised extent must preserve assignments and ordering and avoid both existing and proposed collisions. Any prior inequality must hold at the new point. Only that inequality is retired, with its previous value kept in the trace.

The 325-cover cohort yielded 162 bottom coordinates and one right coordinate. By role there were 113 booking references, 49 titles and one place/date. Of 163 additions, 162 occurred in a single isolation group. This corrects a repeated error without supplying many independent layout conventions. Reversing the changes and restoring retired bounds recovered the original cohort. There are still 3,294 bounds on 745 sheets. Left and top are upper bounds on the coordinate, right and bottom are lower bounds. Do not copy the bound into a point regression target.

A positioned edge and an inked rule serve different purposes. Binary borders retain 82,758 observed drawn and 9,506 observed open sides. A coordinate alone cannot resolve the binary state. Previous permissive dash detection admitted sloped solid strokes and textures. Its counts remain diagnostic. The [earlier wall examples and checks](r38-flow-v7-refinement-design-and-evidence-2026-12-24.md#coordinates-open-sides-and-patterns) explain why wholesale reuse of screen coordinates would be unsafe.

### 4.3 Print and type resolution

[Printing](../scripts/r38_v2/printing.py) and [geometric relations](../scripts/r38_v2/printing_geometry.py) separate the existence of fixed print, its function, its relation to the entry and its typography.

* **Print presence.** Known chrome supplies 24,039 direct recodings. The additional 6,100 positives need a supported nonzero fixed-line count, agreement with owned fixed or issuer lines and an actual shared citation. Of 6,149 candidates, 48 had an explicit contrary first reading and one lacked the shared citation. The result contains 30,091 positives and just 48 supported negatives. Use a known presence as evidence about that region. An always-positive classifier already scores 99.84% on these observed values. Treat this head as auxiliary or hold it out of the first fit. Absence of detected OCR cannot supply a negative.
* **Placement.** Top-left and top-center become `above`. Other relations are `beside`, `full_panel`, `rotated_sidebar` and explicit `none`. For the extra 963 above-entry relations, require a single fixed whole caption, separate entered lines, consistent ownership, agreement and containment in the alternative observation frames. The caption must lie above all entries. There are 874 from one group. Another 124 multiline blocks on 119 pages across 65 groups support the paragraph relation without requiring consensus on the commercial purpose of the paragraph. This supplies no caption text.
* **Challenge existing positives.** Of 16,576 existing placements considered comparable for the adversarial geometry check, the independent test corroborated 7,601, comprising 6,934 above, 290 beside and 377 full panels. It could not decide 8,975 and found zero supported reversals. Inconclusive checks preserve the previous grant. They do not measure error-free performance.
* **Coarser types.** In a localized disagreement with a confirmed companion type and both readings in the same family, emit only the parent. There are 77 partial roles comprising 50 destination, 13 reference, ten transport and four legal, plus 318 partial kinds of `field_box`. The broad screening estimates of 111 and 322 did not all survive the stricter identity, assignment and objection checks. The seven role families also include origin, notification and issue. The exact mapping is in [contract.py](../scripts/r38_v2/contract.py). A known child implies its mapped parent without adding independent evidence. For an optional classifier a partial target can use `−log(sum of probabilities of compatible children)`. Use exact loss once where the child is known. A one-class “field box” classifier would be trivial.

### 4.4 Tables and condition controls

[Table scope](../scripts/r38_v2/tables.py), [cargo headers](../scripts/r38_v2/tables_header.py) and [physical separators](../scripts/r38_v2/tables_physical.py) distinguish occupied slots, their starts, header strokes, body strokes and supported ends of lists. Printed headings can establish a prefix without establishing every downstream division. Suffix recovery requires two complete header inventories and agreement on the applicable actors, anchors and citations. Ambiguous strokes do not vote for a convenient alternative.

| Contribution | Detail | Added values |
|---|---|---:|
| Cargo cover prefixes | 71 prefixes across 24 groups. 273 occupied slots, 71 first text anchors, 140 interior starts and 140 header rules. | 624 |
| Cargo rider ticks | 74 start and header pairs on 20 sheets from one group. | 148 |
| Freight dividers | 153 header and 176 body states on covers, 49 header and nine body states on riders. | 387 |
| Supported suffixes | 67 explicit inactive slots across 38 covers and 53 across 42 riders. | 120 |
| **Total** | Before challenges to previously issued values. | **1,279** |

The initial estimate of 361 additional freight bits on covers became 329 on 52 covers. The rider estimate of 59 became 58. Mixed table actors, review conflicts and ambiguous physical rules can invalidate a proposed local grant. The 80 suffix decisions concern 15 cargo and 23 freight covers plus 14 cargo and 28 freight riders. Neither an unobserved suffix nor an unsupported table is a negative example.

A positive track has at least one known occupied slot. “Closed” in these counts means the last slot of the seven-position representation has known occupancy. “Starts” further requires every used start. “Binary” further requires every interior header and body divider state. Saturating all seven positions cannot, by itself, prove the source has no eighth column. One cargo and two freight tracks reach the seventh occupied slot. Exclude these from any inferred end-of-list test without explicit source verification. A closed track is never a full-page inventory.

| Sheet and table | Positive V1 → V2 | Closed V1 → V2 | All starts V1 → V2 | All binary V1 → V2 |
|---|---:|---:|---:|---:|
| Cover cargo | 429 → 500 | 152 → 167 | 73 → 80 | 25 → 26 |
| Cover freight | 134 → 134 | 80 → 103 | 60 → 81 | 30 → 59 |
| Rider cargo, V2 | 108 | 64 | 19 | 12 |
| Rider freight, V2 | 57 | 50 | 47 | 43 |

Of the 59 fully binary cover freight examples, 54 belong to one isolation group. There are three development covers. All 43 fully binary rider freight examples come from one group. A model can easily appear proficient by reproducing that design. Score observed segments separately from complete tracks. There are no supported open freight header dividers and only eight open freight body observations across the release. Resist estimating the probability of a stroke from this selected sample.

[Freight control](../scripts/r38_v2/controls.py) now admits a page-level positive when supported by a confirmed local printed charges grid, appropriately scoped independent citations, assignment, history and actor checks. Eight grants had ordered corroboration, one had a complete header without a clean split. Cover positives increased from 80 to 87, negatives stayed at 81. Two more riders qualified. V2 has 114 positives and 206 negatives overall. The 134 positive cover tracks and 87 positive page controls answer different questions. Do not infer the control by copying track state in the other 47 cases.

## 5. Rechecking concrete examples and the separate review

Examples use the internal cell review number unless another ID type is identified. I joined the manifest by source digest and physical page to the final field and evidence streams. The following table lets another reviewer reproduce the decision without redistributing any identifying text. Observations of the original pages, cropped physical evidence and the earlier AI reviews support these checks. This is a targeted inspection rather than an independent random accuracy estimate.

| Example | What survived, and why |
|---|---|
| 5939 / **9349** / 11905 | R15 vessel only, R16 voyage only, R19 port of loading. All three are route boxes. The cargo and signing dispute no longer vetoes these identities. None has a new rectangle. |
| **5505** | R17 has port of discharge and route box. The lower-caption fragmentation still blocks a broader grant. |
| 926 / **3638** / 10543 | R05 shipper, R07 consignee and R12 port of loading have exact paired types. A rule crosses the address in R07. A legible function is adequate here, a newly inferred writable allocation would be unsafe. |
| 366 / **8723** / 12373 | R20 cargo header and R21 cargo canvas admitted for both types. The heading extends 2.1 px above a wall, but x=582–928 cannot touch the unrelated neighbors ending by 557 and beginning at 1263. Testing whole envelopes had manufactured a collision. |
| 2445 / **5951** / 10410 | The adverse example does not get the same cargo grant. Genuine contact or unresolved ownership remains a reason to abstain. |
| **811** R22 and R23, **2951** R16, **6000** R02, **6028** R04 | The final changes include above on the cited single captions and full panel for 811/R23. 438/R02 and 657/R11 do not receive the above relation. Their horizontally separated spans were counterexamples to trusting a top-left name. |
| **9333** / 12570 and **9236** / 11756 | Two dark strokes compete in the same gap. The prior picker selected opposing strokes across the examples. Withdraw both cargo starts at zero-based index 2 and both corresponding header bits. No replacement coordinate is guessed. |
| **9474** | A freight rider has competing lines and a page-length blue streak through 2,129 of 2,339 raster rows. Withdraw freight start 3, withhold the disputed new header and suffix, retain independently supported body rules at 2, 4 and 5. This additional withdrawal came from challenging both families. |
| **9417** R29 and **9297** | A competing-bill warning blocks treating the first as a straightforward eight-column freight recovery. The second is worth revisiting for a wider equipment representation. Its current V2 change is an unrelated R28 caption. |

### Why a flat experiment is justified and what the gallery can establish

The separate review correctly identified a cheaper way to test placement. The local `r38_12823_visual_gallery.md` and `render_12823_gallery.py` in the Gemini work directory `57a01362-72e2-4a5c-9010-f553fe9b17a0` show that selected flat layouts can look convincing. I checked the rendering choices in the gallery script, particularly lines 370–380, 435–464 and 478–497. The gallery is a visualization of selected inputs plus drawing conventions. Across 157 boxes it depicts 182 unknown sides as faint lines, makes 75 placement and 14 height defaults and draws 31 interior lines of which 11 are supported, 18 unknown and two explicitly absent. S01 alone has 44 unknown sides out of 108. S06 is a hybrid and S07 is a development example. Keep the gallery for inspection, but show three states in future diagnostics and score the raw predicted structure separately from renderer repairs.

The earlier matched-drawing check had 27 disagreements among 2,802 selected matched lines. Its 0.96% is conditional on finding those correspondences. Missing components and unmatchable forms are outside that denominator. In particular the “Vessel” finding concerns 64 typed examples of 83 covers in one isolation group. Of the 64, 21 digit-free entries were all called vessel-only and 42 of 43 entries with digits were called combined. All 21 digit-free entries involved one shipment group. This supports a sensitivity test. It cannot certify an alternative exact label. V2 keeps the original child readings, with `transport` as a directly available coarser choice. In the first geometry run supply the family in place of these children for a paired comparison. There are 832 positioned vessel-only, 721 voyage-only and 689 combined examples, plus ten positioned transport-family observations without a settled child. The latter are excluded by the exact-type reader. Preserve multiplicity and distinguish dedicated boxes before handing requests to a Clerk. Never relabel a field from the presence of a digit.

Likewise the style intervention detected 297 of 303 required literals on the baseline, 296 after selected font substitution and 297–298 for rule interventions. Some OCR sequences changed. Keep font choice, text fit and wall width active in rendering and measure the resulting Paddle output. These small interventions support simplifying the first **learning** target. They do not prove style is irrelevant to extraction.

### Why the column limit stays at seven for this release

I compared the grouping candidates with the issued anchors and objections. The two sets of 61 freight covers are distinct. One set contains a potential single group count above seven across seven isolation groups. The other contains stacked six-plus-five bands across three groups. The sets have no overlap. Combining stacked tables into eleven columns would teach the wrong axis.

* Of 61 wide freight candidates, 56 lack a usable projected track and five have a mismatching seven-group reading. There are 38 matching eight-group inventories. All 38 lose the required anchors. The remaining objections split into 35 compound or dependent cases, two adverse attribute reviews and one competing-bill warning. Increasing the tensor width alone adds **zero supported wide freight tracks**.
* The screen also found seven matched wider container candidates and no analogous wide cargo gain. Current cover container positives have zero complete sets of starts. Leaving those proposals available in V1 is preferable to treating them as empty equipment tables.
* If the first draw tests show a material failure on this tail, label table instances locally. For each, bind its heading band, body extent, ordered leaf headings, spanning memberships, text anchors, ruling coordinates and explicit end observation. Recover one eight-column inventory through the entire reader, masks, loss, sampling, rendering and score path. Test missing suffix, missing interior start, duplicated band, fused text, seven, eight, more than eight and two vertically stacked tables. Extend the cap only once genuine instances and any overflow semantics can be preserved across those components.

## 6. Contract and training handoff

The [reader](../scripts/r38_v2/reader.py) works in the training environment without loading PDFs or importing the raster processing pipeline. The [contract](../scripts/r38_v2/contract.py) validates independently masked fields. It is a new schema. Existing V6 data loaders, losses and decoders cannot be pointed at it blindly.

| Area | Model-facing rule |
|---|---|
| Regions | Keep exact role, physical kind, orientation, normalized coordinates, sided inequalities, binary sides, chrome category, coarse relation, normalized caption height and fixed-line bucket. Family and print signals are optional. Region IDs are for joining. They must never be treated as semantic features. |
| Missing state | The value is null with mask false. A supported zero, false or `none` is observed. A missing side has no drawn/open target. `[UNLABELED]` has no loss. No `[EMPTY]` supervision is issued. |
| Indexing | Follow the record's `region_order` and preserve internal holes in the evidence join. There is no serialized 52-slot tail of negatives. A `types_only` record lists just the authorized IDs. Neither order nor count establishes actual page membership. Batch padding and attention masks must stay separate from the target masks. |
| Tables | Seven slots each for cargo and freight. `used=true` may have a missing start. `used=false` is a supported inactive slot. Unknown remains null. Interior header and body are separate Boolean targets. No divider for column zero or unused slots. A text anchor is not automatically a wall. |
| Controls | Retain aspect ratio, separately observed page role, form style and freight status. The latter three remain optional. Do not copy the staging code or create a synthetic triple from partial control evidence. |
| Excluded from V2 | Fill, base font family, fine side subweights, default weight, margins, carrier tier, document type, and the container track. Original observations survive in V1. Only 66 cover carrier labels in two groups and 61 document labels in eight groups had support. The latter include zero house bills. The carrier and document labels can conflate commercial identity and printed instrument. |
| Context | Use the explicit scoped supplement for eligible named cells only. Never input private strings, source references, proposal length, approval flags, lane IDs or filenames to the model. |

An example from the repository root in the training environment follows. Iterate the stream to exhaustion for the end-of-stream checks. The pin should come from this record or the independent checkpoint.

```python
from pathlib import Path
from scripts.r38_v2.reader import placement_pairs, records

root = Path("data/corpora/r38-flow-v7-20261223/ml-release-12823-v2")
pin = "cad250b827cf9fa080d27557c9f747a76cb8420c0fe2ed079473a426185e31db"
n_pages = n_boxes = 0
bills = set()
for row in records(root, pin, lanes=frozenset({"development"})):
    pairs = list(placement_pairs(row))
    if pairs:
        n_pages += 1
        bills.add(row["pdf_id"])
        n_boxes += len(pairs)
n_bills_with_xy = len(bills)
assert (n_pages, n_bills_with_xy, n_boxes) == (548, 464, 7208)
```

Adding `"known_form"` to the explicit selection yields 2,459 positioned sheets, 1,709 bills and 31,171 rectangles. `placement_pairs` is for the geometry experiment. To attach sides, print or tables, iterate the authorized tokens and their actual masks and IDs. Never zip the filtered list onto the full proposal. Hold out entire isolation groups and also check shipment separation. Preserve prior-reader and benchmark blocks. The wider training lane cannot be used to claim independent performance on familiar forms.

### A specific training failure tested before the experiment

The [existing V6 objective](../src/document_ocr/synthesis/flow_v6/blank_form_flow_model.py#L493) applies a row's mask to its noise and target before comparing every pair. When target rows have different observations, noise candidate i then carries the missingness pattern of an unrelated row i. Reordering the targets can alter the assignment even after undoing that permutation. This is a reason to avoid copying this calculation into the new trainer. The experiment does not diagnose the earlier R34–R37 transfer gap.

For a proposed noise draw i and target j, [matching.py](../scripts/r38_v2/matching.py) computes the mean squared difference over the coordinates observed **on target j**. It excludes hidden values before arithmetic, requires finite observed inputs and at least one observation per target, uses stable content order for ties and returns the selected noise index for each target via SciPy linear assignment. It pairs entire examples. It does not align region instances within a page, provide a categorical transition process or implement the V7 model.

On 1,614 heterogeneous V1 cover masks the row-masked diagnostic changed 1,318, 1,279 and 1,291 assignments under target permutation at seeds 42, 190 and 20261224. The new implementation agreed with the target-specific reference across all 4,842 and produced zero changed assignments in that check. The real V2 training-environment replay also found zero changes under permutation and zero dependence on hidden payloads. Statistically identical targets can have interchangeable assignments. Compare objective cost as well as indices.

A faster and simpler control is independent noise per target. Include that baseline before paying the cost of matching. Zero-fill for storage alone cannot protect a network that is allowed to see masked values as if they were real. Exercise both masking and conditioning in the actual future network, including gradients and the effect of padding on attention.

## 7. Verification, performance and reproducibility

I used Python, the project's authenticated stored native OCR and typed measurements, vector and glyph evidence, raster inspection with OpenCV and NumPy, SciPy assignment, PyTorch CPU autograd, pytest, Ruff, SHA-256 readback and GNU time. The previous visual checks include manual inspection of page images by AI reviewers and controlled Paddle interventions. This pass did not re-run OCR on all documents, send a document to an API or train a model.

| Check | Result |
|---|---|
| Parent and release integrity | Checked eligible source identity, protected groups, code pins, referenced payload digests, scope, field lineage, masks, canonical records, index offsets, absence of unindexed records and fingerprints. Reverified both independent checkpoint manifests. |
| Cross-worker determinism | The eight-worker rehearsal, eight-worker publication and five-worker verification produced the identical summary pin. Rebuilding in temporary storage and comparing the file set and bytes detected no drift. |
| Direct tests | All 273 V2 cases passed in 17.83 s in the checkout, including the SciPy tests. Elapsed process time 18.65 s, maximum RSS 245,000 KiB. |
| Complete R38 regression | 7,004 tests and 43 subtests passed in 102.64 s. Elapsed 103.85 s, maximum RSS 534,728 KiB. All 27 new Python files passed Ruff lint and format checks. |
| Consumer test | The separate training virtual environment streamed all 2,529 records. Across 77 batches of up to 32 positioned sheets, all 124,684 observed coordinate scalars were finite. All 386,788 hidden coordinates had zero gradient in the test loss. Changing hidden payloads and permuting targets produced zero assignment changes after restoring order. Elapsed 5.67 s including imports, maximum RSS 685,540 KiB. |
| Authenticated input access | In the full 3,760-page source probe, repeated reads took 92.07 s and 260,980 KiB. Bounded shard reuse with positional reads took 53.38 s and 262,616 KiB. It avoids shared seek offsets in the forked workers. |
| Geometry cost | On the 325-page cohort, the diagnostic path went from 11.41 to 16.71 s, about 16.3 ms more per tested page. Peak memory moved from 321.3 to 337.9 MiB. This added check is offline and conditional. |
| Publication | Rehearsal 28.51 s. Actual build 28.41 s with eight workers, maximum RSS 382,148 KiB. Replay 33.75 s with five workers, maximum RSS 381,344 KiB. RSS is a per-process high-water measurement, not summed pool memory. |
| Continuous assignment | In the 11-run CPU comparison at batch 32 the target-specific implementation and materialized reference took about 16.85 and 16.81 ms. At 64 the corresponding times were 21.05 and 48.12 ms, with about 0.41 versus 13.70 MB temporary allocation. Row premasking was faster at 5.14 and 9.56 ms but failed the permutation check. There is no change to deployed training speed. |

The focused tests include positive and adverse witnesses, illegal scope expansion, stale history, phantom end labels, missing coordinates, extension collisions, contradictory print, opposing strokes, malformed or duplicated changes, corrupted files, mixed identities, hidden nonfinite inputs and matching against an exhaustive small oracle. No timing here estimates GPU throughput or training quality.

For the full regression run I used a private Linux scratch root to avoid repeatedly hashing files across the Windows mount. Early staging attempts omitted the contract documents or resolved the schema through the wrong project root. Those runs failed fixture setup and are excluded. The clean run included both contract documents, repository `src` under the temporary root, the test configuration, all 184 R38 test modules, 231 R38 Python source modules and 15 R37 rebuild modules. I compared the staged files byte-for-byte with the working tree. SciPy from the training environment was on the path so the matching suite ran. The focused run used the actual checkout directly.

For replay on this workstation use the project root in WSL. The reader needs fewer dependencies than the build command. The publisher uses Linux process affinity, fork and positional reads. `check` creates a candidate in temporary storage. `verify` does the same and compares it with the existing release. `build` refuses an existing destination.

```bash
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
VENV_HOME="$HOME/.local/share/venvs"
SYNTH="$VENV_HOME/documentparsing-synth/lib/python3.12/site-packages"
TRAIN="$VENV_HOME/documentparsing-train/lib/python3.12/site-packages"
P=environments/paddle-ocr/.venv/bin/python
PYTHONPATH="$PWD:$PWD/src:$SYNTH" "$P" -m scripts.r38_v2.release verify --workers 5
PYTHONPATH="$PWD:$PWD/src:$SYNTH:$TRAIN" "$P" -m pytest -q tests/test_r38_v2_*.py
PYTHONPATH="$PWD:$PWD/src:$SYNTH:$TRAIN" "$P" -m pytest -q tests/test_r38_*.py
(cd "$HOME/.local/share/documentparsing/checkpoints/r38-12823-v2-cad250b827cf" && sha256sum --quiet -c SHA256SUMS)
```

To reconstruct the incremental headline, join the field and evidence streams by source digest and physical page. Check the corresponding record hashes against the index. Count each non-null `after` except `rule == "observed_chrome"`. Explicit false is a valid observation. Count null after-values separately as withdrawals. Group unique gaining pages by their `pdf_id`, shipment and isolation IDs. For the smoke test, retain original positions of the exact-type boxes in 52 × 4 arrays, leave every other position masked and set hidden targets to NaN. Use seed 20261224, fresh Gaussian noise, `match_noise`, then repeat with hidden values replaced and targets permuted. Index the active coordinates **before** computing squared error in PyTorch. Assert finite loss and gradients, a valid permutation and zero gradients outside observed coordinates. This isolates the reader and numerical operations. An actual model will require the same tests through its attention and loss implementation.

## 8. Next experiment and where more spending would help

**Run the placement comparison first.** A factored generator can take an externally supplied role multiset, then sample the layout given that set. That removes the requirement for empty-slot labels from this placement objective. It leaves an explicit upstream responsibility to propose feasible sets. During evaluation compare supplied, authorized requests against proposed requests and report the two separately. A list made from an incomplete training page is a legitimate partial request. It cannot establish that the real form has exactly those fields.

| Priority | Work and approximate scope | Expected value and criterion to continue |
|---|---|---|
| 1 | One supplied-role geometry baseline, development first. Use the same group split and random draws for a simple independent-noise control and the optional masked assignment. Compare V1 under the same reduced contract to V2. No API cost. | Establish size, position, relative placement and first-draw validity. Since development rectangles did not increase, geometry-only changes there cannot be attributed to extra boxes. Compare an additional known-form run separately. |
| 2 | Add binary sides, print relation and table segments one at a time. Compare fine transport prompts with the coarser transport family and retain separate repeated instances. Evaluate per group, per class and by capture type. No API cost. | Identify whether additional evidence improves connected walls, usable space, header placement and divider structure. Report the effect of removing a head, class imbalance and singleton-group concentration. |
| 3 | Run the proposed 20-form visual panel plus randomly sampled failures. Show raw structure, constrained realization, populated render, Paddle and final token-position stream. Hold shipment constant across layouts and layout constant across shipments. Local runs can use controlled payloads and the existing renderer without a paid Clerk. | Distinguish invalid layout from failure to allocate entry space or observe text. Measure repairs, overflows, crossed rules, truncation, missing facts, wrong ownership, reading order and joint content-position coverage against matched real-to-real variation. |
| 4 | If plausible layouts fail because requests omit or duplicate blocks, run a separate 50–80-cover development inventory experiment, sampling isolation groups, simple and disputed cases, repeated designs with different shipments and digital and scanned pages. Cost below. | Count visible writable requests, printed panels and genuine repeated instances. Compare omissions, additions, split/merge and terminal decisions to a separately adjudicated blinded subset. Stop extending the task if it cannot reliably distinguish missing from absent. |
| 5 | If table errors dominate, revisit the 38 eight-heading agreements and seven equipment cases before touching general capacity. For repeated stacked failures, sample the separate stacked groups. If role boundaries dominate, revisit just the implicated compound panels. | Require correct instance count, heading membership and starts on unseen groups, plus successful rendering. Introduce a parent or instance link only where a flat representation fails the controlled comparison. |
| 6 | If placement succeeds but end-to-end realism or extraction fails, repeat with fixed forms and alternate entry plans, then fixed entries and alternate OCR/render settings. Compare matched training budgets and seeds after the evidence checks. | Separate form design, Clerk behavior, OCR artifacts and extractor effects. Compare to R34v2 on aligned common fields, report new-schema fields separately, and distinguish Egypt validation from UAE deployment evidence. |

The proposed first test should measure raw before repaired geometry, first-draw feasibility, rejection and retry rates, control obedience, coverage and fidelity at matched sample counts, nearest-neighbor copying and diversity across held-out isolation groups. Test label and slot permutation invariance for repeated roles. The earlier paired study found 330 of 1,832 matched components changed index. Raw ID or serialized position is a poor proxy for a field's meaning. Compare relative geometry with simple empirical controls. Use the [five evaluation gates](r38-flow-v7-refinement-design-and-evidence-2026-12-24.md#revising-the-generators-five-gates) for form and downstream checks. No current evidence justifies a particular GPU run duration, F1 forecast or guarantee that the Clerk handles a new layout.

### Cost basis and deferred label tasks

**New OpenRouter calls and spend were both zero.** The useful changes here could be made from grounded local witnesses. A second answer about a disputed column cannot substitute for a physical separator. A fresh inventory answer is valuable when testing the sampler, but the current extraction protocol cannot consume it as proof of a complete inventory. Spending now would risk obtaining the wrong label again.

I used the prior local ledger for the same DeepSeek V4.1 Flash 1214 route. The historical development sample contains 566 full reads costing about $4.8851, 556 cell reviews costing $2.8708 and 450 attribute reviews costing $2.0702. The respective planning rates are $0.00863, $0.00516 and $0.00460 per page. The old 1,930 cover histories including six exposed cases cost about $19.33 for full reads. The development rate can therefore underestimate the cost of the wider mix. These are historical estimates, not current prices or a balance check.

| Future question | 50 pages | 80 pages | What the estimate buys |
|---|---:|---:|---|
| One blind inventory read at the full-read rate | $0.43 | $0.69 | One candidate inventory per page, no independent certification |
| Full read plus a cell review | $0.69 | $1.10 | An approximate second-reading budget |
| Full read, cell and attribute review | $0.90 | $1.43 | A broader challenge before adjudication, retries or changed prompt length |

Five thousand historical subsamples with seed 921871 gave indicative bands of $0.385–0.483 and $0.632–0.753 for single reads, $0.629–0.752 and $1.028–1.178 for paired work, and $0.837–0.957 and $1.358–1.508 for three steps. They describe prior tasks only. The separate audit's under-$1 claim is plausible for one read. It would be unsafe to promise a fully verified 80-page panel at that price.

* A 45-case wide-table test at the three-step development rate is roughly $0.83. Adjudicate structure first, especially compound actors, then recover starts using the physical checks. A narrow query averaged about $0.00262 on only 16 previous cases, or roughly $0.26 per 100 similarly small questions. Do not extrapolate that rate to complete pages.
* A 275-cover residual sweep at the same three-step mean would cost about $5.06 before retries. It contains many cases requiring separation, attribution or physical repairs. Rereading all of them is a weaker investment than isolating the failure in the pilot. For 1,924 covers the analogous rough cost is $35.39. Neither estimate includes human adjudication, redesign or a paid Clerk.
* The historical local ledger closed at $58.04933 including about $4.57138 of conservative reservations over 89 uncertain calls. Under the existing $63 accounting ceiling the nominal headroom is about $4.95 before a possible $0.196608 worst-case reservation. The user's approximate $6 account allowance is a separate constraint. I did not change the ledger, release reservations or query a live balance. Any subsequent paid run should check available credit and these bounds before reservation, retain the established zero-retention route and keep protected pages out.
* For a future inventory probe ask for what remains after filled entries are removed. Distinguish visible printed requests, graphic panels, writable space, entered marks, overlays and repetitions. Give each list a positive completeness or uncertainty judgment and require locations for disputed items. Blind the reviewer to previous labels. Evaluate the groups where both readers agree as well as disagreements, since agreement can reflect shared bias. No shipment-form relabeling is needed.

## 9. Decision boundary

V2 is ready for **masked supervised experiments on the stated targets**. It is intentionally a separate release. The new reader and matching utility have been exercised in the training environment. A V7 network, a learned role-set sampler, generation at scale, Clerk integration and extractor retraining are outside this release. The most useful next result is a controlled comparison showing whether a supplied list of fields can be placed and filled reliably on unfamiliar designs. That comparison will determine which of the remaining label tasks warrants another pass.
