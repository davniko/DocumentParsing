# R38 Flow V7 field release and EDA

24 December 2026 · Private corpus `data/corpora/r38-flow-v7-20261223` · Ledger cutoff 12823

## Decision and scope

The certified product is **field-level supervision for learning bill layouts**. It contains positions, structure, printing and selected controls with explicit per-field masks. A shipment can contribute a proven shipper block even if its goods grid remains unresolved. It cannot then be counted as a complete template. The selection, source measurements, claims and disputed evidence stay private. The accompanying aggregate tables contain no source strings or page identifiers.

The dataset has **1,614 usable covers out of 1,924 eligible starts** (83.9%). Those covers represent 1,521 source PDFs, 1,457 of 1,741 shipment groups and 308 isolation groups. The unit counts differ for a reason. Multiple bills can share a PDF or shipment, a bill can have more than one sheet, and a chain of related forms can be a single isolation group.

Across covers, riders and legal pages, **2,494 primary pages** contribute at least one field. They touch **1,720 bill units** across 1,627 PDFs, 1,558 shipment groups and 330 isolation groups. Of those bill units, 106 have evidence only on later sheets. In 932 units every primary sheet has some evidence, including 404 multi-primary units. 788 of the 932 have no omitted alias. These are counts of coverage, without any guarantee of complete supervision for a page or a packet.

The release grants no complete inventory, page-wide conditioning, packet inheritance, private text reuse, Clerk training, MPCI targets, unseen-form evaluation, or proven transfer. The number of full joint V7 training pages certified here is **zero**. Existing Flow and extractor models have not been retrained. Results against R34v2 remain unknown.

The [detailed processing record](r38-flow-v7-supervision-refinement-and-coverage-2026-12-23.md) describes the source selection, experiments, audits of earlier refusals, controls and challenges. The first 12823 export has been superseded. The hashes in this report identify the corrected release. See also the [contract](r38-flow-v7-supervision-contract-and-gap-proofs-2026-12-23.md) and [addendum](r38-flow-v7-supervision-contract-addendum-2026-12-23.md).

## Reconciliation of every sheet

Of 2,395 selected document units with 4,700 occurrences, 192 are sequence-only occurrences. Of 4,508 primary addresses, 424 are bounded print references and 313 are excluded. There are 11 sparse-review pages without a training grant. The remaining 3,760 primaries are the eligible bill lanes. The overall reader reconciliation on the 3,771 bill primaries is 3,760 measured and 11 reader failures. Scope and reader outcome are separate classifications. All 11 sparse sheets were measured. Four development and seven known-form sheets comprise the 11 reader failures.

| Scope | Eligible | First route | Additional local | Issued | Held |
|---|---:|---:|---:|---:|---:|
| Development covers | 566 | 43 | 386 | 429 | 137 |
| Development riders | 202 | 12 | 64 | 76 | 126 |
| Development legal | 85 | 43 | 10 | 53 | 32 |
| Known-form covers | 1,358 | 65 | 1,120 | 1,185 | 173 |
| Known-form riders | 1,171 | 63 | 565 | 628 | 543 |
| Known-form legal | 378 | 29 | 94 | 123 | 255 |
| **Total** | **3,760** | **255** | **2,239** | **2,494** | **1,266** |

The 2,014 unissued primary addresses reconcile as 1,266 eligible holds plus the 11 sparse, 424 bounded and 313 excluded pages. The local index preserves the remaining reasons for each case. The first-route and additional-local columns are disjoint. Both routes require exactly the same boolean mask interpretation and unit loss weight.

### What stayed out and why

* **310 covers.** There were 245 unresolved-type-cap flags, 132 substantial overlap flags, 101 multiple table anchor flags, 91 compound instance flags, 87 compound table anchor flags, 78 direct compound objections, 70 unresolved cargo structures and 66 direct missing-region reports. These overlap. Only 11 covers had exactly one reason. Four failed the reader checks, four had omissions, one an extra region, one an artifact and one a page-role issue. Zero were held solely for exceeding the cap on unknown types.
* **669 riders.** There were 426 page-function evidence issues and 296 scope issues. An attachment with the same bill reference can be a schedule, another version or an unrelated kind of supporting document. A later page can contribute reliable local cells even where its exact subtype is withheld.
* **287 legal sheets.** There were 225 unresolved scope cases, 213 page-function issues and 211 staging conflicts. A dense later sheet cannot by itself prove a printed legal back.
* **Recovery without erasing disagreements.** The 10275 inspection had 1,700 covers. The corrected bound comparison retained 1,602 of those and added 12. Of the 98 withdrawals, 96 have a later attribute or attribute-history concern. An older, larger inspection should not be mixed into this version. Against the 12803 comparison, the corrected build adds 12 covers, four riders and one legal sheet and withdraws three covers and one legal sheet. The fresh additions were independent of the four historical withdrawals.

### Retry audit and changes made during certification

All 12,823 ledger entries were settled. No paid request was made for the local reissue. The sealed extraction stayed unchanged. The run ledger closed at $58.049330 including conservative reservations. The last observed provider key counter was $54.903602 with a different accounting scope.

A rejected comparison previously contributed objections only on an explicit third reading. The corrected reader also preserves the adverse evidence on 126 successful direct second readings and 105 reconciled repeated abstentions. It binds the original and effective answers separately. The negative evidence may restrict a claim and can never supply an alternative positive. The 20 third-reading outcomes retained their original evidence. The 3,540 other observation rows outside the second-attempt set were unchanged after rebinding 141 recovery references to their new parent receipt hashes.

All 231 second attempts were rechecked using the original proposals, native page and recorded evidence. Resolution of a placement dispute required the whole detector envelope to fit exactly one cell, with both usable readings placing the full native interval there. All 21 disputed whole-line placements affecting previously issued pages and one on a held page passed. One disputed subspan remained. Two independently grouped continuous table bands and five disjoint secondary links met the separate heading and physical tests. Their remaining cell disputes were preserved.

Of the 268 pages on the first route before the correction, 255 stayed on that route, 12 moved to conditional local supervision and one was withheld. Of the original 2,230 local pages, 2,227 remain issued. All 2,010 previously unissued addresses remain unissued. The four withdrawn pages were three known-form faces (review calls 8409, 9366 and 9424) and one development legal sheet (1068). All four have an explicit contrary page function in the earlier answer. The covers also have independent structural concerns. The paperwork and later evidence may favor the more recent answer. These are unresolved scope decisions, not a finding that the pages themselves are false or unusable for all purposes.

The failure of an initial build exposed a separate order-of-operations problem. A later-sheet rescue selected a cell on its current role and physical type before consulting an earlier type objection. Its final type mask was false and the component validator stopped the release. A sweep identified three affected riders. The corrected `component_scope` and `later_components` code excludes disputed types before testing independence and physical closure. `local_certificate_audit` checks the same objection directly from the response evidence. One independent primary remained on each rider, R02 at 8404 and R01 at 6711 and 8003. The invalid partial build was isolated and never became an input. An independent replay of all 251 historical comparisons found 189 issued and 62 held, with no bypass at local, allocation or learning level.

Additional adversarial tests injected an earlier kind dispute on a recovered extent and an orientation dispute on a rotated sidebar. The final guard already refused these synthetic contradictions, but candidate selection could abort the build. `independent_types` now vetoes only the pair of types and preserves the separately measured extent. `allocation_rotation` checks orientation before requesting raster assets. Seven real-record type challenges and one rotation challenge went from a late rejection to no invalid proposal. These were deliberately altered inputs. No historical answer was changed.

## What recovery actually added

The columns use the **same 1,614 issued covers**. The first column includes only local certified evidence. The second adds supported allocations, physical observations and other purpose-specific tests. The last column is the serialized learning view. This separates genuine gains in measured components from changes in which pages were retained. All figures below are support counts, without claiming external human annotation accuracy.

| Measure on covers | Local | With allocation | Learning view |
|---|---:|---:|---:|
| Proposed regions with any observed field | 28,846 | 28,846 | 29,838 |
| All four coordinates | 8,550 | 9,459 | 27,998 |
| Four coordinates and both role and kind | 8,211 | 8,985 | 25,584 |
| Median with four coordinates over all proposed cells | 12.90% | 15.38% | 62.07% |
| Same median over cells with some supervision | 27.27% | 30.77% | 100% |
| Median with both types and four coordinates over all proposals | 12.50% | 14.81% | 59.26% |
| Individual border presence observations | 40,073 | 74,687 | 76,486 |
| All 16 region fields | 2,652 | 3,134 | 3,231 |
| Complete allowing binary sides instead of fine weights | 2,652 | 4,280 | 4,435 |
| Observed caption placement | 14,729 | 15,026 | 15,061 |
| Observed static print kind | 20,405 | 20,405 | 20,411 |
| Unpainted / tinted / shaded | 13,714 / 63 / 27 | 14,485 / 129 / 32 | 14,485 / 130 / 37 |
| Cargo column starts | 982 | 982 | 1,362 |
| Closed positive cargo tracks | 25 | 131 | 152 |
| Freight track present / proven absent | 136 / 6 | 134 / 52 | 134 / 81 |
| Container track present / proven absent | 12 / 6 | 12 / 30 | 12 / 30 |
| Freight page control present / absent | 81 / 6 | 80 / 52 | 80 / 81 |
| Fully ruled / horizontal / borderless covers | 67 / 0 / 0 | 94 / 0 / 0 | 127 / 13 / 0 |
| SWB / MBL / MTD / HBL | 22 / 0 / 0 / 0 | 32 / 0 / 0 / 0 | 44 / 12 / 5 / 0 |
| Large carrier / forwarder / boutique | 4 / 0 / 0 | 8 / 0 / 0 | 65 / 1 / 0 |

See [all 1,056 coverage rows](r38-flow-v7-12823-coverage.csv) for 88 metrics at each stage across covers, riders, legal and all sheets. The [720 class support rows](r38-flow-v7-12823-classes.csv) include explicit zeros, isolation group counts and concentration for development and known-form, each for covers and all sheets.

### How to interpret geometry

On covers, 27,998 of 47,847 proposals have four observed coordinates, **58.52% pooled**. The median cover has **62.07%**. Each cover contributes equally to that median regardless of size. The median of isolation-group medians is 57.98%. Development is at 65.52%, known-form 61.54%. Of the 1,614 covers, 384 have at least 80% complete rectangles, 307 exceed 85%, and 80 have all four coordinates on every proposed cell. Only four also have both types on every cell. That still does not establish that the proposal inventory omitted nothing.

The coordinate-only upper bound is computable without guessing any box. For every cover, replace its count of complete boxes with the count of cells having any supported field and divide by its original number of proposals. The median becomes **66.67%**, and 404 covers would exceed 85%. There are 1,840 active cells without all four coordinates and **18,009 proposals with no surviving field**. That is why perfecting active geometry alone cannot produce an 85% median. The ceiling applies to this fixed inventory and active set. Correcting cell decomposition or gathering new ownership evidence can change it.

The allocation is an extent supported for a learning task. It need not be a visible physical stroke. Binary side coverage on covers includes 32,915 observations without a fine weight and 5,000 observed absent sides. Unknown sides must remain unknown. Of 39 overlapping pairs on 35 covers in the measured non-sidebar comparison, maximum intersection over the smaller area was 2.91% and maximum IoU 0.53%. No such pair exceeded 5% of the smaller area or 1% IoU. There are 40 pairs on 36 pages across the full issued population. This check is limited to pairs with both boxes known and excludes margin sidebars. It does not certify a collision-free complete layout. The strict physical and allocation claims remain separately traceable.

### How much can be learned together

Every issued cover has a complete rectangle with both semantic role and physical kind. Of them, 1,463 have at least one such rectangle with print kind and caption placement, 569 have a full 16-field region and 470 have the three core types. Only **337** have all three core types positioned, spread across 316 shipment groups and 91 isolation groups. Of those, 104 are development and 233 known-form. Just 75 also have observed page role, style and freight status.

Only 22 covers have all five controls. They all belong to **one** isolation group. Of these 22, 20 also have all three core regions typed and positioned, seven also have a closed positive cargo track and five also have every start and binary divider observation on that track. Two covers have all four margins. No cover has all seven page fields.

| Cover table | Present | Absent | Unknown | Closed positive width | Also all starts | Also binary dividers | Also fine dividers |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cargo | 429 | 0 | 1,185 | 152 | 73 | 25 | 16 |
| Freight | 134 | 81 | 1,399 | 80 | 60 | 30 | 30 |
| Container | 12 | 30 | 1,572 | 12 | 0 | 0 | 0 |

A freight track can contain locally supported columns without a page-wide conditioning claim. This accounts for 55 covers with a positive track and no freight control, and one with a positive control but unknown track. A separate earlier challenge confirmed all 52 fresh negative readings admitted by the absence rule. A withheld case at 11615 contained a demurrage tariff grid and a second rate schedule. Two readers agreeing on a missing semantic role can still miss a table. This is why a null track is not converted into seven negative examples.

Across 2,494 issued sheets the learning view includes 58,605 proposed regions, 36,578 with some observed field, 34,430 complete rectangles and **31,008 rectangles with both types**. There are 3,343 fully observed 16-field regions and 4,586 complete when binary sides suffice. The 92,264 observations of individual side presence include 38,603 binary-only observations. Some 2,459 sheets have at least one typed rectangle. These counts describe overlapping subsets.

### Selection and class bias

* The 558 development pages contain 429 covers across 231 isolation groups. The 1,936 known-form pages contain 1,185 covers across 77 groups. A single group has **910 covers**. The inverse Simpson effective group count for complete cover rectangles is 2.99, using the reciprocal sum of squared group shares. This measures concentration in the actual linkage graph. It does not count distinct visual templates.
* Development has only one carrier observation, a forwarder, and four document-type observations, all MTD. All 65 large-carrier observations in known-form come from one group. All 12 MBL belong to one group. Of 44 SWB, 40 are from the largest contributing group. HBL and boutique observations are absent. Lane and carrier class are confounded. A carrier control learned from these rows cannot demonstrate class generalization.
* One of the 130 tinted cover cells is in development. Of the 129 known-form tints, 124 come from one group. Of the 37 shaded headers, six are development across four groups, and 31 known-form across four groups. 27 of the latter come from one group. Treat a missing fill as unknown. Observed class proportions are unsuitable as estimates of corpus prevalence.
* Freight status on covers is nearly balanced in aggregate. It splits into 10 positive and 23 negative in development and 70 positive and 58 negative in known-form. One group contributes 67 of the latter positives, and the largest negative group contributes 52 negatives. Container tracks remain sparse. The 37 observed borderless styles are on later sheets.
* Zero issued shipment groups link to validation or the reserves in the checked membership graph. There are 19 broader isolation groups linked to protected forms covering 1,682 pages and 989 covers, all known-form. Shipment separation and form independence differ. No exhaustive family identity has been certified. The historical train and expansion categories share 21 shipment groups and 40 broader groups, so cannot serve as separate independent folds. There are 1,912 pages with a benchmark or prior-reader flag. Of the other 582, 84 have direct prior R34 exposure, five indirect, 314 none recorded and 179 unknown.

## Reading the certified product

The private dataset lives under `data/corpora/r38-flow-v7-20261223/`. The superseded first-pass archive is provenance only. Start from the corrected ML index. Reading multiple release indexes as separate datasets would duplicate examples.

| Artifact below the private root | Purpose |
|---|---|
| `ml-release-12823/index.jsonl` | All physical addresses with scope, immutable splits, groups and byte references. A null target is held. |
| `ml-release-12823/fields/` | Model-facing `r38_conditional_learning_v1` records. Read exactly the referenced bytes and verify the stored digest. |
| `ml-release-12823/evidence/` | Per-record derivation and projection evidence. Keep it separate from model inputs. |
| `ml-release-12823/richness_{local,allocation,ml}.jsonl` | Stage-wise coverage and class support for this fixed set of pages. |
| `ml-postflight-12823/summary.json` | Independent index, schema, membership, source and payload integrity receipt. |
| `component-context-12823/index.jsonl` | Separate role context for a bounded list of primary regions on each included page. |
| `local-release-12823/index.jsonl` | Remaining issues, first-route versus local versus held outcome and proof offsets. |
| `dataset-12823/manifest.jsonl` | Original measurement and observation links, scope restrictions and review IDs. |
| `checkpoint-12823/independent/` | Independent checks, aggregate EDA, initial rehearsal for comparison only, diagnostic scripts and checksums. |

### Supplemental page context

**87 covers across 27 isolation groups contribute 1,621 cells** with verified cover context, including 22 development covers with 391 cells and 65 known-form covers with 1,230. The supplement recovers the context of 947 cells on 51 covers whose earlier role control was lost after the 10275 inspection. These counts overlap the main release and must not be added as extra pages, rectangles or independent shipments.

The role `cover_bl` applies only to the region IDs listed on the same address and target hash. The required proof includes original source sequence, role and transport agreement, a surviving fixed title and route citation, both parties, a bill number, both ports and one vessel role. Eligibility is restricted to typed and positioned primaries. A disputed cargo or freight body remains disputed. The supplement must never be broadcast to the full page or concatenated with other controls as though their joint distribution had been observed.

The independent subset check started with a rehearsal on 88 covers and 1,650 cells. It removed all 24 listed cells at 9366 after page-function dissent, one at 6775, one at 8013 and three at 9378 after local disagreements. All other listed roles and positions survived. This is separate from the 319 globally observed cover-role masks.

### Consumer rules

1. Preserve `annotation_lane`, shipment and isolation groups and the measured logical and physical identities. Split on linked groups. Benchmark exclusions and reader exposure flags travel with the examples. Do not treat source bucket, group, receipt, sample identifier, review routing or confidence evidence as layout features.
2. Use `field_supervision_approved=true` only with the indexed scalar masks and `loss_weight=1`. There is no gold/silver weight. The general `training_approved` flag remains false. Unrestricted page generation and joint training permissions remain false. Provenance records explain how a surviving value was obtained. They supply no label for an unobserved scalar.
3. Preserve the 52 region slots, seven page fields, five conditioning fields, 16 fields per region and three seven-slot column tracks. An unobserved head is `null` with a false mask. An observed false or observed zero is a value. Retain all original slot indices, including positions after a hole. There are 1,359 covers with a wholly masked proposal before an active one, and **zero observed [EMPTY] labels**. Padding, sequence length and the first missing cell cannot teach occupancy. In a Flow implementation, remove missing targets from the clean inputs, corruption targets, matching or transport cost, and loss. Keep `[UNLABELED]`, deliberate training corruption and classifier-free null conditioning distinct.
4. Use `bounds` only as inequalities, with upper bounds on left and top and lower bounds on right and bottom. `drawn` provides positive evidence. `border_present` and `divider_present` retain their three states. A measured binary observation gives no stroke weight. Preserve the fine rule only when its own mask permits it. The first column boundary is structural and is excluded from interior-divider negatives. Never count multiple encodings of the same observation as independent labels.
5. The separate `used` mask can prove presence without a measured start. A verified absent track has explicit unused slots. A masked track has none of that authority. A prefix of measured columns need not exhaust the table. Model a null condition separately from the absence of a section. No inference of a carrier, form type, title string or document class from the source lane is authorized.
6. Treat the supplement as optional context only for the listed regional task. The ML payload and supplement both disallow text reuse and Clerk supervision. The record grants no shipment-fact labels or training of an extractor from real shipment data.

The current `scripts/train_blank_form_flow.py` reads V6 guillotine records. It cannot consume this contract directly. A training reader would need to demonstrate mask invariance and grouping on this format before a generator experiment. In particular, carrier tier, rare document types, container tracks, global occupancy and joint controls are not substantiated as standalone learnable targets here.

## Certification and reproducibility

The certification covers the stored evidence, selection, mask semantics, provenance, independent replay and integrity of the exported bytes. It is not a human ground-truth certificate. Multiple reader passes share a model family and can share mistakes. No claim follows about transfer to unseen real documents.

| Summary SHA-256 | Artifact |
|---|---|
| `e184f1f15373d08e43b5ddf90752a5893f4ed0613ea71361a94a97a78142f064` | Sealed extraction |
| `96c2dd8e7f343c4dfe590c8233991d4d51e68fd941c1ee667ee4693f4320f702` | Local certificate |
| `b878cc32c220e5c7cb642ef1da330076544646d8910c5a7930cabb373c23162c` | Allocation certificate |
| `960eeaa54679479d18ed7e94cea6b35ea34a66ace39005ebcb090738580e86e0` | ML release |
| `b95f3d773f0d21360ca98f8e2d9ffa37b10ac02ba06af30f0cab0c4192f3cd45` | ML postflight |
| `7c0d9e80e1118de3fa794b6961f627d0870ba0237a83704f94f1e146c39e0b1b` | Component context |

Run the following from the repository root on the processing machine with the pinned code. The postflight verifier takes the ML release digest. Component context takes the postflight digest. The independent context check takes the resulting context digest. These are local read-only verification commands.

```bash
set -euo pipefail
export PYTHONPATH="$PWD:$PWD/src:$PWD/scripts:$HOME/.local/share/venvs/documentparsing-synth/lib/python3.12/site-packages"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=environments/paddle-ocr/.venv/bin/python
checks=data/corpora/r38-flow-v7-20261223/checkpoint-12823/independent
ml=960eeaa54679479d18ed7e94cea6b35ea34a66ace39005ebcb090738580e86e0
post=b95f3d773f0d21360ca98f8e2d9ffa37b10ac02ba06af30f0cab0c4192f3cd45
context=7c0d9e80e1118de3fa794b6961f627d0870ba0237a83704f94f1e146c39e0b1b
(cd "$checks" && sha256sum --check SHA256SUMS)
"$py" -m scripts.r38_refine.ml_postflight verify --through 12823 --sha256 "$ml" --final
"$py" -m scripts.r38_refine.component_context verify --through 12823 --sha256 "$post"
"$py" -B "$checks/verify_context.py" --sha256 "$context" | cmp - "$checks/final_context.json"
```

The independent checksums file has SHA-256 `72cbecb7f766cb6b72ed4ef437a909a7dc4285f274d31c4abd42de8f28dd8ddc`. Its `RECEIPTS.txt` lists all 19 stage names and their exact summary digests. Source code files under the checkpoint are pinned by the individual stage summaries. The private evidence includes rejected and counterfactual examples. Only the indexed learning view and the explicitly bounded context have the permissions described above.

### What verification found

* The serializer and external readback accounted for all 4,508 addresses. Against the first 12823 publication, 2,417 issued payloads retained every value, permission, auxiliary observation and mask after removing only the parent trace digest. Seventy-seven other issued payloads changed. Four more lost permission, and 2,010 stayed held. No change of supervision occurred outside the 231 second attempts. The canonical evidence history for those 231 has aggregate SHA-256 `81aa659b8669e477ce7906c850d5545f840f942f006162502b9014ba5d800297`, matching the prepublication measurement.
* Compared with that first publication, the joint effect of audit and dependency closure is 1,849 ordinary observations and 425 auxiliary observations withheld. No surviving value was changed and no new positive value was introduced in that correction. The main release has **440,838 observed ordinary fields and 138,846 populated auxiliary entries**. Some encode related or overlapping physical facts, so summing the two is misleading. Separately, the component supplement recovers only the role context described above.
* An independent read of all 20 new clarifications against the earlier 12803 prefix matched every frozen forecast, including all three held pages. The 17 newly usable pages supplied 253 active cells, 187 typed rectangles, 2,632 ordinary observations and 1,043 populated auxiliary entries. Outside this panel, the earlier single caption correction and the retry withdrawals account for 1,850 ordinary and 425 auxiliary removals against 12803. Net changes against 12803 were **+13 pages, +782 ordinary observations and +618 auxiliary entries**.
* The separate replay of 2,519 attribute questions and 3,043 requests also passed. The first-route effect analysis measured 2,149 already held upstream, 122 vetoed and 248 retained. On those retained, 43,791 fields became 46,390 through 2,721 additions and 122 withdrawals. These numbers measure the first route only. They are separate from the totals for all released fields.
* The final R38 suite passed **6,731 tests plus 43 subtests**, including negative controls for missing history, changed response digests, incorrect context, restored disputed types and rotation, and later-sheet selection. Ruff passed on the R38 producers and tests. The six independent EDA tests passed. The archived scripts reproduced the observation changes, context subset, field comparison, geometric bounds, turnover and CSVs byte for byte. A final streaming check verified all **19** summary receipts and **707** distinct payload and pinned code files, covering 2,695,866,986 bytes. It checked the exact contents of each published directory and release-to-release digest links.

### Cost of the changes

The comparison uses identical extraction bytes. Timings are wall seconds for a single build and readback on the processing machine, with concurrent jobs and filesystem effects. They are descriptive. Summing individual task times does not give elapsed pipeline time.

| Step | First 12823 build / verify | Corrected build / verify | Corrected peak KiB |
|---|---:|---:|---:|
| Measurement audit | 531.63 / 491.05 | 457.77 / 464.50 | 3,455,540 |
| Observations | 409.47 / 390.06 | 414.51 / 401.56 | 3,621,584 |
| Dataset | 126.57 / 130.46 | 132.35 / 137.27 | 2,810,916 |
| Local projection | 180.52 / 177.64 | 189.82 / 183.17 | 2,869,140 |
| Local certification | 174.10 / 174.90 | 178.93 / 177.58 | 2,730,836 |
| Allocation | 345.36 / 343.34 | 349.41 / 353.34 | 2,783,448 |
| Allocation audit | 139.93 / 140.88 | 142.13 / 139.73 | 2,729,400 |
| Learning projection | 278.65 / 281.60 | 280.23 / 279.77 | 3,071,996 |
| Learning postflight | 16.09 / 16.03 | 16.01 / 15.76 | 99,828 |
| Regional context | New | 127.98 / 128.51 | 2,723,732 |

Across 30 like-for-like timed build and verification tasks, excluding the extra context product, unchanged extraction, distribution and separately timed attribute effect audit, summed task time was 5,337.12 → 5,324.03 s. Maximum single-process memory was 3,571,896 → 3,621,584 KiB. Source raster work, cache state and concurrency vary. There is no basis to claim a significant speedup. The isolated retry benchmark added about 2.36 s for 231 comparisons. The targeted later-sheet replay took 94.03 → 93.48 s and 2,701,952 → 2,700,660 KiB. The negative type challenge took 7.20 → 7.16 s and 694,456 → 693,552 KiB. The rotation challenge took 6.89 → 6.52 s and 693,616 → 695,056 KiB. The added context rehearsal took 127.84 s and 2,724,464 KiB. The shared R38 suite before this final pass took 852.30 s of test time for 6,471 tests and 43 subtests, versus 692.49 s for the final 6,731 and 43. The final timed process took 695.22 s and 452,000 KiB.

## Consequence for synthesis

The layout learner has substantial measured regional geometry, role, print and border information available for a masked component experiment. The corpus cannot establish the distribution of complete forms from these targets alone. The most consequential remaining missing facts are **which cells exist and how they decompose, which roles and content belong together, and which of those facts co-occur across independent form families**. The extreme concentration of jointly observed controls and absence of certified empty slots make a full-page promotion inappropriate. Replacing missing evidence with defaults, accepting a disputed cargo canvas to improve a median or treating a printed line as proof of a carrier would reintroduce the supervision problem this pass addressed.
