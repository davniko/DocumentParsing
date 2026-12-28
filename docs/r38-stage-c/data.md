# Stage C data audit and page-role training view

## What changed in the data

**The topology model had been asked to learn a primary bill from some later sheets.** Stage B had 1,564 training fronts, yet it supplied 1,636 cover prompts. None of the 72 extra assignments had a V2 grant for the cover role. Of the 40 extras classed as sparse, 39 have an independent pair reading identifying a continuation and one has a different function. Some lack all three party areas. These examples matter disproportionately when measuring whether the model obeys a request for a sparse bill.

The [Stage C release](../../artifacts/flow_v8/dataset_r38_stage_c/manifest.json) is a new, reproducible training view of [Stage B](../../artifacts/flow_v8/dataset_r38_stage_b/manifest.json). Its [compiler](../../scripts/compile_flow_v8_stage_c.py) changes only the proposed page role on supported repairs. It records unresolved later sheets separately. All 1,564 training fronts and 94 validation fronts are byte-identical to their source rows, in the same relative order. No region, text, table, count, placement, border, hierarchy, cluster ID, sampling weight, grant or split assignment was changed on any retained page.

| Page accounting | Training | Validation | Total |
|---|---:|---:|---:|
| Stage B input | 3,214 | 175 | 3,389 |
| Retained byte for byte | 3,128 | 172 | 3,300 |
| Changed page-role proposal | 60 | 1 | 61 |
| Quarantined with reason and source position | 26 | 2 | 28 |
| **Stage C output** | **3,188** | **173** | **3,361** |
| Cover prompts before → after | 1,636 → 1,564 | 97 → 94 | 1,733 → 1,658 |
| Continuation prompts before → after | 643 → 661 | 31 → 32 | 674 → 693 |
| Hybrid prompts before → after | 787 → 815 | 27 → 27 | 814 → 842 |
| Legal prompts before → after | 148 → 148 | 20 → 20 | 168 → 168 |

This is a test of better role assignment while keeping the observed fronts fixed. The same 94 designated fronts support a direct comparison. An aggregate likelihood across all pages now uses different observations, so compare both models on one fixed evaluation view when attributing a score difference.

## How the contamination arose

There are three different fields in use.

* The staged role `F`, `R` or `L` records the page's original placement in the packet collection. A later sheet can retain a full title, routing block, repeated parties and a signature area. Its packet position alone does not determine the detailed function.
* The [Stage B compiler](../../src/document_ocr/synthesis/flow_v8/compiler.py) stores a V2 role when granted and a local page-reader proposal separately. The [effective role](../../src/document_ocr/synthesis/flow_v8/schema.py) takes the grant, then the proposal, then the staged default. The paired interpretation of the first and later pages was absent from this last selection. One actual later training sheet had neither a grant nor a proposal. It was being called a continuation by default even though its pair reading says another function and the inventory contains no confirmed body.
* The [topology encoder](../../src/document_ocr/synthesis/flow_v8/grammar.py) uses the effective role to choose its page prompt and density boundaries. The training scripts also report designated fronts by staged role. These counts can therefore disagree while every sequence remains syntactically valid.

In the complete input, all 1,658 staged fronts have a local cover proposal. Of these, 1,048 training and 57 validation fronts also have a cover grant. I found no staged front being sent to a different role prompt. The mismatch is in the reverse direction. Of 75 later sheets promoted to cover across both splits, the [paired reader](../../scripts/r38_supervision/sequence_reader.py) identifies 44 hybrid riders, 25 continuations, three legal sheets, two covers and one other function. A one-page reader may legitimately see a primary-looking form. The learning error comes from treating that appearance as evidence that the sheet should teach the primary function in a packet.

## Positive evidence and abstention

The compiler authenticates the fixed input manifest and both split files, the indexed release, the extraction page register, the sequence reads, the cell reads and the separate visual page reviews. It reconstructs the physical page key from source digest and physical page number, then checks logical position, original and staged role, group identifiers, document identity and proposal binding. The first page in a pair can be absent from the compiled set because its partition failed. Its original page register and native observations still permit a private comparison. It is never introduced as a training row through this route.

A later sheet with no grant can replace a cover proposal with a rider proposal under all of these conditions.

1. An answered pair observation says the later sheet continues the same shipment and specifies which rider function it serves. The first page is the staged front at logical position zero. The two raster bindings, logical packet, shipment and isolation groups match.
2. An exact shared reference is cited on both sheets. The native byte ranges and digests, physical pages, logical pages and document bindings are rechecked. The reference must occur uniquely at the recorded offsets in both cited OCR lines with the original token boundaries. The compiler checks the other cited line indices too. A repeated identifier alone cannot establish continuation.
3. The structural labels include a cargo body or container schedule. For a hybrid there must also be either all three core party roles, or both ports and a vessel or voyage role. For a continuation neither complete combination is present. The independent sequence decision must match this structural check. Unresolved cells cannot supply missing positive evidence. Incomplete observed structure is one reason the result remains a proposal.
4. An available cell-reader role or separate visual role and function cannot contradict the proposed repair. An independent cell reading is available and agrees on five of the 48 cover-to-rider repairs. The others have pair, reference and structural evidence without that additional vote.
5. For a change between two existing rider subtypes, require all of the above plus positive agreement of the independent cell role and both visual decisions. A subtype disagreement alone is weaker than a known later sheet occupying a primary prompt. Without full corroboration an existing secondary assignment stays in its original secondary training population, with the disagreement visible in the ledger.

The 61 repairs include exact overlaps on 58 bill references, two equipment references and one booking reference. All are still statistical structural supervision. No V2 grant, shared text permission, shipment label or Clerk target was added. The readers can share blind spots. The presence of an exact repeated value establishes an observable link, while the page-function judgment remains revisable.

| Repair | Training | Validation |
|---|---:|---:|
| Cover proposal → hybrid | 31 | 0 |
| Cover proposal → continuation | 16 | 1 |
| Hybrid proposal → continuation | 8 | 0 |
| Continuation proposal → hybrid | 5 | 0 |

| First reason for quarantine | Training | Validation |
|---|---:|---:|
| Pair does not support a rider | 6 | 0 |
| Shared exact reference unavailable | 5 | 0 |
| Other cell reading disagrees | 6 | 2 |
| Other visual reading disagrees | 1 | 0 |
| Body or retained structure does not agree | 7 | 0 |
| No observed page role | 1 | 0 |

The 28 quarantined sheets account for 523 training leaves and 41 validation leaves. Two of those training sheets have supported cargo counts. These observations remain in Stage B for independent reuse or review. One of the 28, training row 2,226, has 19 role grants and 19 complete boxes. Its later-page evidence conflicts with its two single-page visual decisions. None has a V2 page-role grant. All source and output ordinals appear in the [private disposition ledger](../../artifacts/flow_v8/dataset_r38_stage_c/page_roles.jsonl). No native OCR text or reference values are emitted.

## What the sparse-grid cases actually show

The nine sparse, grid-positive cover prompts in Stage B all carry a proposed grid. **Seven are designated fronts and all seven have additional positive evidence.** The stored attribute review found headings and a table, and the two later visual questions selected grid and columns in each case. The controls retain the original two granted and five proposed positives. The ledger deliberately separates the two other prompts.

The ordinals below are zero-based rows of the **original Stage B train split**, never row numbers in the new split. They are sufficient to reproduce the inspection without publishing identifying text.

| Ordinal | Fields | Check on observed structure | Decision |
|---:|---:|---|---|
| 471 | 19 | Three corroborated groups, including the two payment directions | Keep front |
| 1,023 | 22 | Four corroborated groups, including a rate and both payment directions | Keep front |
| 1,144 | 13 | Three freight headings on a later page. Pair says hybrid. Neither complete party nor routing structure survives | Quarantine |
| 1,238 | 22 | Prepaid and collect headings visible. The track is unresolved | Keep front, no new count |
| 1,619 | 6 | Five freight headings on a later sheet, pair says continuation. No cargo body or schedule owner in the recorded structure | Quarantine |
| 1,751 | 19 | Terminal three-column track with a complete monetary heading sequence | Keep front |
| 2,094 | 22 | Terminal three-column track. The control itself is granted | Keep front |
| 2,176 | 21 | Rate and payment headings visible. A grid grant exists but the track count is unresolved | Keep front, no new count |
| 2,456 | 22 | Three corroborated columns and a complete monetary heading sequence | Keep front |

I checked the cited heading groups against the indexed native OCR. A positive grid, its number of tracks, a usable owner and the semantic order are separate questions. For example, a clearly printed pair of payment headings cannot alone prove that the entire grid has only two columns. Two of the seven controls have no usable numerical count. The other five have terminal or corroborated counts. Among the 109 sparse negative training fronts, 105 have a negative attribute reading and four have no such reading. The blind visual pair called 104 of the 109 simple panels. None of these checks found an opposing positive reading in that stratum. The validation split has only three sparse fronts, all grid-negative. It cannot establish sparse-grid generalization.

## Exposure and comparison semantics

Cover density is the number of occupied non-spacer fields, including anonymous occupied slots. Up to 22 is sparse, 23 through 32 medium and 33 or more dense. For other sheet functions the boundaries are eight and 18. Training encodes the bucket of the observed structure. Generation requests a bucket before choosing the fields. Text amount, printed ink, container count and assigned space are separate quantities.

The visual clustering algorithm sorts training records partly by effective page role. Reclustering would therefore change the sequence in which otherwise identical layouts compete for a representative. This release keeps every Stage B cluster and per-record weight on surviving rows. The [sampler](../../src/document_ocr/synthesis/flow_v8/topo_lm.py) normalizes weights over the retained training population. The excluded pages account for 1.458% of original training probability mass. Surviving cluster IDs need not be consecutive.

| Training covers | Stage B count | Stage C count | B weighted share | C weighted share |
|---|---:|---:|---:|---:|
| Sparse, no freight grid | 147 | 109 | 10.87% | 6.15% |
| Sparse, grid | 9 | 7 | 1.35% | 1.27% |
| Medium, no grid | 492 | 470 | 32.55% | 33.12% |
| Medium, grid | 648 | 646 | 35.25% | 38.10% |
| Dense, no grid | 66 | 65 | 5.69% | 6.10% |
| Dense, grid | 274 | 267 | 14.29% | 15.26% |

Weighted shares are normalized within each effective cover population, using the existing visual-cluster weights. Almost 44% of the previous sparse cover training mass came from those 40 later sheets. Reassignment improves the meaning of the requested role and further exposes the limited supply of sparse faces. This can make count control *harder* on a fixed request prior.

In the [fixed-weight A/B replay](../r38-ab-20261227/replay.md) Mode A received 29 sparse grid requests among 255. Only six matched density. Across grid states 207 of 255 first placed candidates were already medium, rising to 213 selected. Only 14 of 51 sparse and 21 of 51 dense requests matched after selection, versus 146 of 153 medium. The request prior of 24%, 52%, 24% in [packets.py](../../src/document_ocr/synthesis/flow_v8/packets.py) differs from both training views. The grid choice also depends on the shipment. The observed request frequencies follow the experiment design. Market prevalence remains unmeasured.

## What remains uncertain

**A weak freight control is different from a missing grid count.** Among 920 grid-positive training fronts the shared resolver reports 90 terminal, 401 separately corroborated, 106 censored and 108 proposal-only counts of at least two. The remaining 215 have no available count (207 empty, eight unsupported). In 39 cases the candidate owner survives only as an unidentified occupied slot, including 24 with a numerical shape. Conversely 147 of 644 grid-negative training fronts still contain a freight-related region, as expected for payment panels. A standalone freight field is insufficient to infer a monetary grid. No grid-negative front in either split had a granted freight-table kind on a resolved freight owner.

I compared the proposal, separate attribute review and later visual questions on all fronts. Among positive training controls ten cases had both later answers indicating a panel. Three of these have corroborated two- or three-column groups, so automatic reversal of the ten would itself cause errors. Of the others, training rows 655 and 2,700 have a granted panel-only owner and a single payment heading. Rows 738, 2,810 and 3,023 cite equipment-size headings in their purported freight areas. Two other rows have only a single charge cue. These are credible sources of positive-control noise outside the sparse stratum. I did not convert uncertainty about a candidate region into a claim of whole-page grid absence. On the other side, eight negative training controls have an opposing positive attribute read. Both later visual questions support a panel on all eight. Two positive validation controls have opposing panel readings and one negative has an opposing positive attribute answer. These cases warrant whole-page ownership review before relabeling. The C view keeps every front control exactly as supplied for the matched comparison.

**Secondary sheets remain partially supported.** Of 1,624 training prompts for later sheets, 463 have a nonempty pair role different from the retained role. In 361 of these the current role is hybrid while the comparative read says continuation. Some full-page readers count retained headers as evidence for hybrid status. The pair reader can give more weight to the new body. One of those 361 has a granted hybrid role. Validation has 25 such nonempty discrepancies across all secondary roles. A pair prediction alone is insufficient to replace a granted role or reverse every ungranted subtype. These assignments remain visible in the disposition ledger and should be reported separately when scoring secondary generation. The 61 changes remove a specific conditioning problem. They do not independently certify every secondary assignment.

There are two further differences between observed later sheets and the current inference task.

* Of 1,476 training rider prompts, 323 have neither a resolved cargo canvas nor a resolved schedule band. Twenty-nine of these have a granted rider page role. A correct page role can coexist with missing structural evidence. Removing all such sheets would erase valid context.
* In the C training split 448 later sheets have a freight count of at least two under the common resolver. Of these 252 have terminal or corroborated evidence, including corroboration coexisting with a censored bound. There are also two validation examples. The [inference grammar](../../src/document_ocr/synthesis/flow_v8/grammar.py) currently forces the freight count to zero on all secondary roles, and the packet builder requests sparse, grid-negative secondary sheets. These restrictions define a narrower generated task. The source observations were kept. Resolving the mismatch requires an explicit secondary-generation policy and a consumer for retained freight regions. A blanket negative training label would contradict observed headings.

## Integrity, cost and reproduction

All page keys were unique. I verified the source file digests, independently compared every retained input and output row, and replayed all 3,361 outputs with the normal compiled loader, topology encoder, syntax state machine and decoder. Every canonical tree signature survived. Feature-level comparisons found zero changes beyond `page_role_proposal`. At token level the only changes were the page prompt alone on 27 training rows and the page plus the recomputed density prompt on 33 training and one validation row. The sequence body is unchanged. Syntactic reachability is separate from semantic generation policy, especially for unknown cells and unsupported secondary conditions.

| Group or data check | Stage B | Stage C |
|---|---:|---:|
| Training isolation groups | 309 | 309 |
| Validation isolation groups | 58 | 58 |
| Training shipment groups | 1,544 | 1,543 |
| Validation shipment groups | 106 | 106 |
| Cross-split isolation and shipment overlaps | 0 and 0 | 0 and 0 |
| Distinct retained training visual cluster IDs | 838 | 828 |
| Structural leaves across both splits | 69,596 | 69,032 |

The SHA-256 digest of the concatenated raw front lines in each split, in their original order, is unchanged. For training it is `237b4f7fec31f7c8b069cbb85fdf1935909d0cf44c83f49abc05def24ca70606`. For validation it is `2e3840a1d0c5444be2f53c3cfe2dfb08d29780fb042eb06902bd2c12f780a24f`.

| Local file | SHA-256 |
|---|---|
| Stage B manifest | `44adb7d14b8a774e3e9ebe19e35ad0b936290e0fb0c93d4eacd8dd34f1cc5a64` |
| Stage C manifest | `d64d9932b1b8ec94093a7122ec278f073f24bc38564a3919507b0d19c4e4a033` |
| Stage C train | `8e0369fe3437f77f6f762da418aca38a6ffcd772d2881e1b65945321e8a68852` |
| Stage C validation | `c3f7597b03216255a05b21ef306990896d915aaa07929805b5b5b4fca4cdd155` |
| Stage C ledger | `06cd63d2143ffc12dd621a66f404ea709a36b3fef72cc1460eac829e5ecf323e` |

The manifest embeds the five evidence file hashes and both parent split hashes. An initial build and a second independent build were byte-identical across all four files. The initial prototype loaded all cell decisions and used default file buffering. Keeping only role evidence from the cell review and batching sequential file reads reduced peak process RSS from 343,008 to 88,496 KiB. CPU time fell from 6.64 to 1.75 seconds, and elapsed time from 15.89 to 4.04 seconds. These are single runs with different destination filesystems and cache states. They indicate rebuild cost and are unsuitable for extrapolating training speed.

Run from repository root in the project environment with a new destination. The source manifest, evidence files and exact native observation ranges are required. No training, API call or network retrieval is part of this rebuild.

```bash
python -m scripts.compile_flow_v8_stage_c --output artifacts/flow_v8/stage_c_recheck
python -m pytest -q tests/test_flow_v8_stage_c.py tests/test_flow_v8_stage_b_conditions.py tests/test_flow_v8_compiler_evidence.py tests/test_flow_v8_band_ownership.py
```

The [new tests](../../tests/test_flow_v8_stage_c.py) include a complete small build, exact row preservation, determinism, output collision, altered evidence, missing body, changed shipment, broken reference and refusal to promote from insufficient evidence. The 20 new tests and 53 related tests passed together. Private supporting probes are in the local checkpoint `r38-stage-c-data`. `audit.py`, `classify.py`, `links.py` and `repair.py` examine source coverage. `unpack.py`, `detail.py`, `negative.py` and `owner.py` bind the cited freight groups to observations. `verify.py` independently checks row identity, dispositions and group counts. `runtime.py` compares actual tokens and round trips. `strict.py`, `after.py` and `expanded.py` audit control and rider support after correction.
